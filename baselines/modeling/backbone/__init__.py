# Copyright (c) Facebook, Inc. and its affiliates.
from .swintransformer import build_swintransformer_fpn_backbone
from .dinov2_backbone import DINOv2Backbone
from .radio_backbone import RADIOBackbone  # C-RADIOv4 guidance (needs timm >= 1.0 at build time only)
# 2025.01.19
from .dinov1_backbone import DINOv1Backbone