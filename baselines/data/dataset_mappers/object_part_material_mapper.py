"""Mapper for joint part + material training (INPUT.DATASET_MAPPER_NAME "obj_part_material_semantic").

Part datasets (e.g. PACO) and material datasets (DMS) are mixed in one training stream, and no
image has both kinds of labels. Every output therefore carries all three maps, with the ones the
image lacks filled with the ignore value:
    obj_part_sem_seg   object-specific part labels    (part images)
    sem_seg            object labels                  (part images)
    material_sem_seg   material labels                (material images)
plus "task" ("part" or "material"), which PartMaterialCATSeg uses to pick the losses.
"""
import copy

import numpy as np
import torch
from torch.nn import functional as F
from detectron2.data import detection_utils as utils

from baselines.data import transforms as T
from .object_part_mapper import SemanticObjPartDatasetMapper
from .partimagenet_mapper import PartImagenetDatasetMapper

__all__ = ["SemanticObjPartMaterialDatasetMapper", "PartImagenetMaterialDatasetMapper"]

# Material labels use DMS's ignore value, whatever the part dataset's is (Pascal-Part: 255).
MATERIAL_IGNORE = 65535


class SemanticObjPartMaterialDatasetMapper(SemanticObjPartDatasetMapper):

    def _part_call(self, dataset_dict):
        return SemanticObjPartDatasetMapper.__call__(self, dataset_dict)

    def __call__(self, dataset_dict):
        if dataset_dict.get("task") == "material":
            return self.map_material(dataset_dict)
        out = self._part_call(dataset_dict)
        if out is not None:
            out["task"] = "part"
            out["material_sem_seg"] = torch.full_like(out["sem_seg"], MATERIAL_IGNORE)
        return out

    def map_material(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)
        # uint16 labels: torch/PIL transforms don't take uint16, so go through double (as the parent does)
        material = utils.read_image(dataset_dict["material_sem_seg_file_name"]).astype("double")

        aug_input = T.AugInput2(image, sem_seg=material, part_sem_seg=np.full_like(material, MATERIAL_IGNORE))
        aug_input, _ = T.apply_transform_gens(self.tfm_gens, aug_input)
        image, material = aug_input.image, aug_input.sem_seg
        if self.is_train and (material == MATERIAL_IGNORE).all():
            return None  # the crop holds no labelled pixel

        image = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        material = torch.as_tensor(material.astype("long"))
        if self.size_divisibility > 0:
            image_size = (image.shape[-2], image.shape[-1])
            dataset_dict["ori_size"] = image_size
            padding_size = [0, self.size_divisibility - image_size[1], 0, self.size_divisibility - image_size[0]]
            image = F.pad(image, padding_size, value=128).contiguous()
            material = F.pad(material, padding_size, value=MATERIAL_IGNORE).contiguous()

        dataset_dict["image"] = image
        dataset_dict["material_sem_seg"] = material.long()
        dataset_dict["sem_seg"] = torch.full_like(material, self.ignore_label).long()
        dataset_dict["obj_part_sem_seg"] = torch.full_like(material, self.ignore_label).long()
        return dataset_dict


class PartImagenetMaterialDatasetMapper(PartImagenetDatasetMapper):
    """PartImageNet parts + DMS materials ("partimagenet_material"): the same routing as
    SemanticObjPartMaterialDatasetMapper on top of the PartImageNet part mapper."""

    __call__ = SemanticObjPartMaterialDatasetMapper.__call__
    map_material = SemanticObjPartMaterialDatasetMapper.map_material

    def _part_call(self, dataset_dict):
        return PartImagenetDatasetMapper.__call__(self, dataset_dict)
