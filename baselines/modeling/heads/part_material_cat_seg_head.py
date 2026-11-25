from typing import Dict

from einops import rearrange
from detectron2.layers import ShapeSpec
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

from ..transformer.part_material_cat_seg_predictor import PartMaterialCATSegPredictor
from .part_cat_seg_head import PartCATSegHead


@SEM_SEG_HEADS_REGISTRY.register()
class PartMaterialCATSegHead(PartCATSegHead):
    """PartCATSegHead whose predictor also has a material branch. Calling the head still returns
    (part_obj, specific_part, costs) exactly like PartCATSegHead; forward_material gives materials."""

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        # not super().from_config: that would also build (and load CLIP for) a PartCATSegPredictor
        return {
            "input_shape": {
                k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
            },
            "ignore_value": cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
            "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
            "feature_resolution": cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION,
            "transformer_predictor": PartMaterialCATSegPredictor(cfg),
        }

    def forward_material(self, features, guidance_features):
        img_feat = rearrange(features[:, 1:, :], "b (h w) c->b c h w",
                             h=self.feature_resolution[0], w=self.feature_resolution[1])
        return self.predictor.forward_material(img_feat, guidance_features)
