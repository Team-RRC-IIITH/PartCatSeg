"""C-RADIOv4 as the appearance-guidance backbone, in place of DINOv2 ViT-S/14 (DINOv2Backbone).

Why: a frozen C-RADIOv4-H plus a 3-layer conv head scores 51.5 part mIoU on PACO tabletop test at 384²
(53.6 at 768²), against 32.3 for PartMaterialCATSeg with DINOv2 guidance (results/samsung_part_material_radio/).

Same interface as DINOv2Backbone: returns {"res2", "res3", "res4"} at 96/48/24 px, made by bilinear
resizing of one patch-token map. Differences:
  * channels are RADIO's 1280 (set MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM and DECODER_GUIDANCE_DIMS to
    1280; the three guidance-projection convs then start untrained, everything else loads unchanged);
  * RADIO is FROZEN, kept in bf16 and run under no_grad: 653 M params are too many to fine-tune on one 24 GB
    GPU, and SOLVER.BACKBONE_MULTIPLIER is ignored;
  * RADIO is NOT a registered submodule, so its weights stay out of state_dict(), checkpoints (2.6 GB each
    otherwise) and the optimizer, and model.to() does not move it: it follows the input's device on the
    first forward. It is reloaded from torch.hub's cache ($TORCH_HOME/hub) every time the model is built.
  * RADIO expects RGB in [0, 1] and normalises internally; the meta-arch hands the backbone images
    normalised with MODEL.PIXEL_MEAN/STD, so that normalisation is undone here.

Needs timm >= 1.0 (RADIO's code imports timm.layers.AttentionPoolLatent); the env's timm 0.9.1 is too old.

Config (MODEL.RADIO): VERSION (default "c-radio_v4-h"), RESOLUTION (input side, default 512 -> 32x32
tokens, the same grid as DINOv2's 448/14).
"""
import torch
import torch.nn.functional as F
from detectron2.modeling import Backbone, ShapeSpec, BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register()
class RADIOBackbone(Backbone):
    def __init__(self, cfg, input_shape):
        super().__init__()
        rcfg = cfg.MODEL.get("RADIO", None)
        self.version = rcfg.get("VERSION", "c-radio_v4-h") if rcfg is not None else "c-radio_v4-h"
        self.resolution = int(rcfg.get("RESOLUTION", 512)) if rcfg is not None else 512
        model = torch.hub.load("NVlabs/RADIO", "radio_model", version=self.version, progress=False,
                               skip_validation=True, trust_repo=True)
        model.eval().to(torch.bfloat16)
        for p in model.parameters():
            p.requires_grad = False
        self.__dict__["radio"] = model  # deliberately not a submodule: see the module docstring
        self.embed_dim = model.embed_dim if hasattr(model, "embed_dim") else 1280
        if cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM != self.embed_dim:
            raise ValueError(f"RADIOBackbone gives {self.embed_dim} channels: set "
                             f"MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM {self.embed_dim} "
                             f"(and DECODER_GUIDANCE_DIMS [{self.embed_dim}, {self.embed_dim}])")
        self.register_buffer("pixel_mean", torch.tensor(cfg.MODEL.PIXEL_MEAN).view(1, -1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(cfg.MODEL.PIXEL_STD).view(1, -1, 1, 1), False)

        self._out_features = ["res2", "res3", "res4"]
        self._out_feature_channels = {k: self.embed_dim for k in self._out_features}
        self._out_feature_strides = {"res2": 4, "res3": 8, "res4": 16}

    def forward(self, images):
        x = images.tensor if hasattr(images, "tensor") else images
        x = ((x * self.pixel_std + self.pixel_mean) / 255.0).clamp(0, 1)  # back to RGB in [0, 1]
        x = F.interpolate(x, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False)
        radio = self.__dict__["radio"]
        if next(radio.parameters()).device != x.device:
            radio.to(x.device)
        with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                             enabled=x.device.type == "cuda"):
            out = radio(x.to(torch.bfloat16) if x.device.type != "cuda" else x, feature_fmt="NCHW")
        feats = out[1] if isinstance(out, (tuple, list)) else out["backbone"][1]
        feats = feats.float()
        sizes = {"res2": 96, "res3": 48, "res4": 24}
        return {k: F.interpolate(feats, size=(s, s), mode="bilinear", align_corners=False) for k, s in sizes.items()}

    def output_shape(self):
        return {name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
                for name in self._out_features}
