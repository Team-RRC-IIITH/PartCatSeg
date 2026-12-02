# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
MaskFormer Training Script.
This script is a simplified version of the training script in detectron2/tools.
"""
from functools import partial
import copy
import itertools
import logging
import os
import random
import time
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Set

import detectron2.utils.comm as comm
import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.benchmark import DataLoaderBenchmark
from detectron2.engine import (
    DefaultTrainer,
    HookBase,
    SimpleTrainer,
    default_argument_parser,
    default_setup,
    launch,
)
from detectron2.evaluation import (
    DatasetEvaluators,
    verify_results,
)
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.logger import setup_logger
from detectron2.utils.events import CommonMetricPrinter, JSONWriter

# MaskFormer
from baselines import add_mask_former_config, SemanticSegmentorWithTTA
from baselines.data import (
    SemanticObjPartDatasetMapper,
    SemanticObjPartMaterialDatasetMapper,
    PartImagenetMaterialDatasetMapper,
    PartImagenetDatasetMapper,
    PartImagenetOODDatasetMapper,
)
from baselines.data import (
    build_detection_test_loader,
    build_detection_train_loader,
)
from baselines.evaluation import (
    CATSegEvaluator,
    PartCATSegEvaluator,
    MaterialSemSegEvaluator,
    HopsEvaluator,
    # ObjCATSegEvaluator
)
from baselines.utils.post_process_utils import dense_crf_post_process
from baselines.utils.misc import random_seed


evaluator_classes = {
    "CATSeg": CATSegEvaluator,
    "PartCATSeg": PartCATSegEvaluator,
    "PartMaterialCATSeg": PartCATSegEvaluator,
    "Hops": HopsEvaluator,  # HOPS's own protocol, see baselines/evaluation/hops_evaluation.py
    "PartMaterialHops": PartCATSegEvaluator,  # parts scored oracle_obj, like PartMaterialCATSeg
    # "ObjCATSeg": ObjCATSegEvaluator,
    # "ObjPartCATSeg": ObjCATSegEvaluator,
}


class AccumTrainer(SimpleTrainer):
    """
    SimpleTrainer that accumulates gradients over `accum_steps` loader batches per optimizer step.
    One GPU with IMS_PER_BATCH 1 and SOLVER.ACCUM_STEPS 4 reproduces the paper's 4 GPUs x 1 image:
    DDP averages the per-GPU gradients, which is what dividing each loss by accum_steps does here.
    """
    accum_steps = 1

    def run_step(self):
        assert self.model.training, "[AccumTrainer] model was changed to eval mode!"
        self.optimizer.zero_grad()
        data_time, loss_dict = 0.0, {}
        for _ in range(self.accum_steps):
            start = time.perf_counter()
            data = next(self._data_loader_iter)
            data_time += time.perf_counter() - start
            losses = self.model(data)
            (sum(losses.values()) / self.accum_steps).backward()
            for k, v in losses.items():
                loss_dict[k] = loss_dict.get(k, 0) + v.detach() / self.accum_steps
        self.after_backward()
        self._write_metrics(loss_dict, data_time)
        self.optimizer.step()


class ValLossHook(HookBase):
    """
    Every `period` iterations (and at the last one), the training losses on a fixed set of held-out
    images, computed without gradients and logged as val_<loss> next to the training losses in
    metrics.json; plot both with plot_training.py to see over-fitting.
    The images go through the training mapper once, at start-up, so their random crop / flip /
    colour jitter is frozen and every evaluation sees exactly the same inputs.
    A loss only averages over its own task's images: loss_material over "material" records, the
    other losses over the rest (PartMaterialCATSeg reports 0 for the task a record lacks).
    """

    def __init__(self, cfg, period, dataset_names, images_per_dataset, mapper):
        self._period = period
        rng = random.Random(0)
        self._samples = []
        for name in dataset_names:
            records = DatasetCatalog.get(name)
            for record in rng.sample(records, min(images_per_dataset, len(records))):
                mapped = mapper(record)
                if mapped is not None:
                    self._samples.append(mapped)
        logging.getLogger("detectron2.trainer").info(
            f"[ValLossHook] {len(self._samples)} images from {list(dataset_names)}, every {period} iterations")

    def after_step(self):
        it = self.trainer.iter + 1
        if it % self._period and it != self.trainer.max_iter:
            return
        model = self.trainer.model
        sums, counts = defaultdict(float), defaultdict(int)
        with torch.no_grad():
            for sample in self._samples:
                material = sample.get("task") == "material"
                for k, v in model([sample]).items():
                    if (k == "loss_material") == material:
                        sums[k] += float(v)
                        counts[k] += 1
        self.trainer.storage.put_scalars(**{f"val_{k}": sums[k] / counts[k] for k in sums},
                                         smoothing_hint=False)


class ProgressBarHook(HookBase):
    """
    A tqdm bar over the optimizer steps (iteration / MAX_ITER, rate, ETA), starting at the resumed
    iteration, with the losses (median of the last 20 logged values) as its postfix.
    Detectron2's own 20-iteration log lines keep printing; the bar is redrawn below them.
    Off with PROGRESS_BAR False in the config.
    """

    def before_train(self):
        from tqdm import tqdm

        self._bar = tqdm(total=self.trainer.max_iter, initial=self.trainer.start_iter, desc="train",
                         unit="step", dynamic_ncols=True, mininterval=2.0, smoothing=0.05)

    def after_step(self):
        self._bar.update(1)
        if (self.trainer.iter + 1) % 20 == 0:
            storage = self.trainer.storage
            losses = {k: storage.history(k).median(20) for k in storage.histories()
                      if k.startswith("loss_") and not k.startswith("val_")}
            self._bar.set_postfix({k[len("loss_"):]: f"{v:.4f}" for k, v in sorted(losses.items())},
                                  refresh=False)

    def after_train(self):
        self._bar.close()


class Trainer(DefaultTrainer):
    """
    Extension of the Trainer class adapted to DETR.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        accum_steps = cfg.SOLVER.get("ACCUM_STEPS", 1)
        if accum_steps > 1:
            assert type(self._trainer) is SimpleTrainer, "SOLVER.ACCUM_STEPS is not supported with AMP"
            self._trainer.__class__ = AccumTrainer
            self._trainer.accum_steps = accum_steps

    def build_hooks(self):
        hooks = super().build_hooks()
        period = self.cfg.TEST.get("VAL_LOSS_PERIOD", 0)
        if period > 0 and comm.is_main_process():
            hook = ValLossHook(self.cfg, period, self.cfg.TEST.VAL_LOSS_DATASETS,
                               self.cfg.TEST.get("VAL_LOSS_IMAGES", 200), self.build_mapper(self.cfg, True))
            hooks.insert(len(hooks) - 1, hook)  # before the PeriodicWriter, so the values get written
        if self.cfg.get("PROGRESS_BAR", True) and comm.is_main_process():
            hooks.append(ProgressBarHook())
        return hooks

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator(s) for a given dataset.
        This uses the special metadata "evaluator_type" associated with each
        builtin dataset. For your own dataset, you can simply create an
        evaluator manually in your script and do not have to worry about the
        hacky if-else logic here.
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        if evaluator_type == "material_sem_seg":
            evaluator_list.append(MaterialSemSegEvaluator(dataset_name, distributed=True, output_dir=output_folder))
        elif evaluator_type in ["sem_seg", "ade20k_panoptic_seg"]:
            evaluator = evaluator_classes[cfg.MODEL.META_ARCHITECTURE]
            evaluator_list.append(
                evaluator(
                    dataset_name,
                    distributed=True,
                    output_dir=output_folder,
                    post_process_func=dense_crf_post_process if cfg.TEST.DENSE_CRF else None,
                    visualize=cfg.TEST.VISUALIZE if hasattr(cfg.TEST, "VISUALIZE") else False,
                )
            )

        if len(evaluator_list) == 0:
            raise NotImplementedError(
                "no Evaluator for the dataset {} with the type {}".format(
                    dataset_name, evaluator_type
                )
            )
        elif len(evaluator_list) == 1:
            return evaluator_list[0]
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def build_mapper(cls, cfg, is_train):
        if cfg.INPUT.DATASET_MAPPER_NAME == "obj_part_semantic":
            return SemanticObjPartDatasetMapper(cfg, is_train)
        if cfg.INPUT.DATASET_MAPPER_NAME == "obj_part_material_semantic":
            return SemanticObjPartMaterialDatasetMapper(cfg, is_train)
        if cfg.INPUT.DATASET_MAPPER_NAME == "partimagenet_material":
            return PartImagenetMaterialDatasetMapper(cfg, is_train)
        if cfg.INPUT.DATASET_MAPPER_NAME == "partimagenet":
            return PartImagenetDatasetMapper(cfg, is_train)
        if cfg.INPUT.DATASET_MAPPER_NAME == "partimagenet_ood":
            return PartImagenetOODDatasetMapper(cfg, is_train)
        raise NotImplementedError

    @classmethod
    def build_train_loader(cls, cfg):
        return build_detection_train_loader(cfg, mapper=cls.build_mapper(cfg, True), dataset=None)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        """
        Returns:
            iterable
        It now calls :func:`detectron2.data.build_detection_test_loader`.
        Overwrite it if you'd like a different data loader.
        """

        return build_detection_test_loader(cfg, dataset_name, mapper=cls.build_mapper(cfg, False))

    def build_writers(self):
        """
        Build a list of writers to be used. By default it contains
        writers that write metrics to the screen,
        a json file, and a tensorboard event file respectively.
        If you'd like a different list of writers, you can overwrite it in
        your trainer.
        Returns:
            list[EventWriter]: a list of :class:`EventWriter` objects.
        It is now implemented by:
        ::
            return [
                CommonMetricPrinter(self.max_iter),
                JSONWriter(os.path.join(self.cfg.OUTPUT_DIR, "metrics.json")),
                TensorboardXWriter(self.cfg.OUTPUT_DIR),
            ]
        """
        # Here the default print/log frequency of each writer is used.
        return [
            # It may not always print what you want to see, since it prints "common" metrics only.
            CommonMetricPrinter(self.max_iter),
            JSONWriter(os.path.join(self.cfg.OUTPUT_DIR, "metrics.json")),
            # WandbWriter(),
        ]

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.
        """
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {}
        defaults["lr"] = cfg.SOLVER.BASE_LR
        defaults["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:
                    continue
                # Avoid duplicating parameters
                if value in memo:
                    continue
                memo.add(value)

                hyperparams = copy.copy(defaults)
                if "backbone" in module_name:
                    hyperparams["lr"] = (
                        hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
                    )
                if (
                    "relative_position_bias_table" in module_param_name
                    or "absolute_pos_embed" in module_param_name
                ):
                    print(module_param_name)
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})

        def maybe_add_full_model_gradient_clipping(optim):
            # detectron2 doesn't have full model gradient clipping now
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(
                        *[x["params"] for x in self.param_groups]
                    )
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def test_with_TTA(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        # In the end of training, run an evaluation with TTA.
        logger.info("Running inference with test-time augmentation ...")
        model = SemanticSegmentorWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(
                    cfg.OUTPUT_DIR, "inference_TTA"
                )
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    # for poly lr schedule
    add_deeplab_config(cfg)
    add_mask_former_config(cfg)
    cfg.set_new_allowed(True)
    # declared here so `PROGRESS_BAR False` also works as a command-line override (merge_from_list
    # rejects keys that don't exist yet, even with set_new_allowed)
    cfg.PROGRESS_BAR = True

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)

    random_seed(cfg.SEED)
    print(f"cfg.SEED: {cfg.SEED}")

    if args.eval_only:
        cfg.update({'EVAL_ONLY': args.eval_only})
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )

        if cfg.TEST.AUG.ENABLED:
            res = Trainer.test_with_TTA(cfg, model)
        else:
            res = Trainer.test(cfg, model)
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()

    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
