"""PartMaterialCATSeg: PartCATSeg plus a per-pixel, open-vocabulary material branch.

Training mixes part images (PACO: object + part maps, no materials) with material images (DMS:
material map, no parts); the mapper tags each with task = "part" | "material".
- part images go through PartCATSeg.forward unchanged (its BCE + JSD losses);
- material images only run the material branch: BCE over the material classes on labelled pixels.
A material image must not reach PartCATSeg's loss: with no object labels, every pixel would be
supervised as background. Losses are reported as loss_sem_seg (parts) and loss_material.

Inference: a "material" record returns {"material_seg": (M, H, W) sigmoid scores}; any other record
gets PartCATSeg's object-conditioned part inference. Test batches must hold one task (size 1, as
PartCATSeg already requires).

The material branch is initialised from the loaded checkpoint's part/object pathway (see
load_state_dict), so fine-tuning from a PartCATSeg checkpoint starts from its trained aggregator.
"""
import logging

import torch
from torch.nn import functional as F
from detectron2.config import configurable
from detectron2.modeling import META_ARCH_REGISTRY
from detectron2.structures import ImageList

from .partcatseg import PartCATSeg

logger = logging.getLogger(__name__)

# material-branch module <- module it is initialised from, under sem_seg_head.predictor.transformer
MATERIAL_INIT = {
    "conv_material.": "conv1.",
    "layers_material.": "layers.",
    "material_decoder1.": "decoder1.",
    "material_decoder2.": "decoder2.",
    "material_head.": "head.",
}
TRANSFORMER = "sem_seg_head.predictor.transformer."
MATERIAL_IGNORE = 65535  # DMS labels (datasets/dms_material_preprocess.py)


@META_ARCH_REGISTRY.register()
class PartMaterialCATSeg(PartCATSeg):
    @configurable
    def __init__(self, *, material_loss_weight, **kwargs):
        super().__init__(**kwargs)
        self.material_loss_weight = material_loss_weight

    @classmethod
    def from_config(cls, cfg):
        ret = super().from_config(cfg)
        ret["material_loss_weight"] = cfg.MODEL.MATERIAL.get("LOSS_WEIGHT", 1.0)
        return ret

    def load_state_dict(self, state_dict, strict=True):
        """A checkpoint without a material branch (e.g. a PartCATSeg one) initialises it from its own
        part/object pathway; a PartMaterialCATSeg checkpoint loads as is."""
        if not any(k.startswith(TRANSFORMER + "layers_material.") for k in state_dict):
            state_dict = dict(state_dict)
            copied = 0
            for key in list(state_dict):
                for dst, src in MATERIAL_INIT.items():
                    if key.startswith(TRANSFORMER + src):
                        state_dict[TRANSFORMER + dst + key[len(TRANSFORMER + src):]] = state_dict[key]
                        copied += 1
            logger.info(f"[PartMaterialCATSeg] material branch initialised from the part pathway ({copied} tensors)")
        return super().load_state_dict(state_dict, strict)

    def encode(self, batched_inputs):
        """The same image preprocessing and encoders as PartCATSeg.forward."""
        images = [x["image"].to(self.device) for x in batched_inputs]
        clip_images = ImageList.from_tensors(
            [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images], self.size_divisibility)
        images = ImageList.from_tensors([(x - self.pixel_mean) / self.pixel_std for x in images],
                                        self.size_divisibility)
        clip_input = F.interpolate(clip_images.tensor, size=self.clip_resolution, mode="bilinear",
                                   align_corners=False)
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_input, dense=True)
        return images, clip_features, self.backbone(images)

    def material_logits(self, batched_inputs):
        images, clip_features, features = self.encode(batched_inputs)
        return images, self.sem_seg_head.forward_material(clip_features, features)

    def material_loss(self, batched_inputs):
        _, logits = self.material_logits(batched_inputs)
        targets = torch.stack([x["material_sem_seg"] for x in batched_inputs]).to(self.device).long()
        logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
        # DMS's ignore value (65535) is not the part head's on Pascal-Part (255): skip both
        valid = (targets != MATERIAL_IGNORE) & (targets != self.sem_seg_head.ignore_value)
        if not valid.any():
            return logits.sum() * 0.0
        logits = logits.permute(0, 2, 3, 1)[valid]  # (labelled pixels, M)
        return F.binary_cross_entropy_with_logits(logits, F.one_hot(targets[valid], logits.shape[-1]).float())

    @torch.no_grad()
    def material_inference(self, batched_inputs):
        images, logits = self.material_logits(batched_inputs)
        (ph, pw), (oh, ow) = images.tensor.shape[-2:], logits.shape[-2:]
        results = []
        for i, x in enumerate(batched_inputs):
            ih, iw = images.image_sizes[i]
            # drop the padded border before upsampling (sem_seg_postprocess can't: it crops with
            # input-pixel sizes on the low-resolution logit grid)
            crop = logits[i:i + 1, :, :round(oh * ih / ph), :round(ow * iw / pw)]
            size = (x.get("height", ih), x.get("width", iw))
            results.append({"material_seg": F.interpolate(
                crop.sigmoid(), size=size, mode="bilinear", align_corners=False)[0].cpu()})
        return results

    def forward(self, batched_inputs):
        material = [x for x in batched_inputs if x.get("task") == "material"]
        parts = [x for x in batched_inputs if x.get("task") != "material"]
        if not self.training:
            if material and parts:
                raise ValueError("a test batch must hold a single task; use batch size 1")
            return self.material_inference(material) if material else super().forward(parts)

        zero = torch.zeros((), device=self.device)
        return {
            "loss_sem_seg": super().forward(parts)["loss_sem_seg"] if parts else zero,
            "loss_material": self.material_loss_weight * self.material_loss(material) if material else zero,
        }
