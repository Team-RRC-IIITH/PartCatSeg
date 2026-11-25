"""Dense Material Segmentation (DMS), 52 material classes, for PartMaterialCATSeg's material branch.

Produced by datasets/dms_material_preprocess.py into $DETECTRON2_DATASETS/DMS_material.

Registered names:
    dms_material_{train,val,test}   DMS's original split
    dms_material_val_1k             fixed 1,000-image subset of val, for evaluation during training

Every record carries task="material", which tells the mapper and the model that it has a material
map and no part/object maps (and the reverse for records without it, e.g. PACO).
"""
import json
import os

from detectron2.data import DatasetCatalog, MetadataCatalog

IGNORE_LABEL = 65535
SPLITS = ("train", "val", "test", "val_1k")


def _load(root, split):
    return [dict(r, task="material") for r in json.load(open(os.path.join(root, f"{split}.json")))]


def register_dms_material(root):
    root = os.path.join(root, "DMS_material")
    classes_file = os.path.join(root, "classes.json")
    if not os.path.isfile(classes_file):
        return  # dataset not converted on this machine; keep every other dataset usable
    classes = json.load(open(classes_file))
    names = classes["MATERIAL_NAMES"]
    meta = {
        "material_classes": names,
        "stuff_classes": names,  # for detectron2's Visualizer
        "stuff_colors": [tuple(c) for c in classes["COLORS"]],
        "ignore_label": IGNORE_LABEL,
        "evaluator_type": "material_sem_seg",
        "image_root": root,
    }
    for split in SPLITS:
        name = f"dms_material_{split}"
        DatasetCatalog.register(name, lambda s=split: _load(root, s))
        MetadataCatalog.get(name).set(**meta)


_root = os.getenv("DETECTRON2_DATASETS", "datasets")
register_dms_material(_root)
