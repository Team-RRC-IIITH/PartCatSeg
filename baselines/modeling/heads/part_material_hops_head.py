from typing import Dict

import torch
from einops import rearrange
from detectron2.layers import ShapeSpec
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

from ..transformer.part_material_hops_predictor import PartMaterialHopsPredictor
from .hops_head import HopsHead


@SEM_SEG_HEADS_REGISTRY.register()
class PartMaterialHopsHead(HopsHead):
    """HopsHead with the material branch, and the AEM switch of PartMaterialHops.

    aem_on (set by PartMaterialHops from MODEL.HOPS.AEM_ON): forward_second runs AEM. HOPS's training
    call passes AEM=1 positionally into AEM_A (released behaviour: AEM off); with aem_on that int is
    replaced by the region's CLIP attention, which PartMaterialHops stores in self.region_attn."""
    aem_on = False
    region_attn = None

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        # not super().from_config: that would also build (and load CLIP for) a plain HopsPredictor
        return {
            "input_shape": {
                k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
            },
            "ignore_value": cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
            "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
            "feature_resolution": cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION,
            "transformer_predictor": PartMaterialHopsPredictor(cfg),
        }

    def forward_second(self, features, guidance_features, part_in_my_obj, AEM_A, AEM=False, test_text=None):
        if self.aem_on:
            if not torch.is_tensor(AEM_A):  # HOPS's training call: AEM_A is the int 1
                if self.region_attn is None:
                    raise RuntimeError("AEM_ON needs the region attention (set by PartMaterialHops.forward)")
                AEM_A = self.region_attn
            AEM = True
        return super().forward_second(features, guidance_features, part_in_my_obj, AEM_A, AEM, test_text)

    def forward_material(self, features, guidance_features):
        img_feat = rearrange(features[:, 1:, :], "b (h w) c->b c h w",
                             h=self.feature_resolution[0], w=self.feature_resolution[1])
        return self.predictor.forward_material(img_feat, guidance_features)
