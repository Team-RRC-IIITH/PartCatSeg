"""HopsPredictor with the material branch of PartMaterialCATSegPredictor (same modules, same
initialisation, same open vocabulary). The material forward and branch construction are the
functions of PartMaterialAggregator, reused on HOPS's Aggregator class: it has the same conv1 /
layers / decoder1 / decoder2 / head / guidance projections / correlation that they use."""
import torch
from detectron2.config import configurable
from detectron2.data import MetadataCatalog

from .hops_model import Aggregator as HopsAggregator
from .hops_predictor import HopsPredictor
from .part_material_cat_seg_predictor import PartMaterialAggregator, prompt_templates


class PartMaterialHopsAggregator(HopsAggregator):
    add_material_branch = PartMaterialAggregator.add_material_branch
    forward_material = PartMaterialAggregator.forward_material


class PartMaterialHopsPredictor(HopsPredictor):
    @configurable
    def __init__(self, *, material_classes, material_prompt_templates="", **kwargs):
        super().__init__(**kwargs)
        part_templates = prompt_templates(self.prompt_ensemble_type)
        self.material_templates = prompt_templates(material_prompt_templates or self.prompt_ensemble_type)
        if len(self.material_templates) != len(part_templates):
            # conv_material has one input channel per template and is initialised from conv1
            raise ValueError(f"material templates ({len(self.material_templates)}) must number as many as "
                             f"the part templates ({len(part_templates)})")
        self.transformer.__class__ = PartMaterialHopsAggregator
        self.transformer.add_material_branch()
        self.set_material_vocab(material_classes)

    @classmethod
    def from_config(cls, cfg):
        ret = super().from_config(cfg)
        dataset = cfg.MODEL.MATERIAL.DATASET
        meta = MetadataCatalog.get(dataset)
        if not hasattr(meta, "material_classes"):
            raise KeyError(f"MODEL.MATERIAL.DATASET {dataset!r} has no material_classes; "
                           "run datasets/dms_material_preprocess.py first")
        ret["material_classes"] = list(meta.material_classes)
        ret["material_prompt_templates"] = cfg.MODEL.MATERIAL.get("PROMPT_TEMPLATES", "")
        return ret

    @torch.no_grad()
    def set_material_vocab(self, names):
        """Material vocabulary (any names): computes their text embeddings (BG embedding dropped)."""
        self.material_classes = list(names)
        features = self.class_embeddings(self.material_classes, self.material_templates, self.clip_model)
        self.text_material_features = features.permute(1, 0, 2).float()[:len(self.material_classes)]

    def forward_material(self, x, vis_guidance):
        vis = [vis_guidance[k] for k in vis_guidance.keys()][::-1]
        text = self.text_material_features.to(x.device).repeat(x.shape[0], 1, 1, 1)
        return self.transformer.forward_material(x, text, vis)
