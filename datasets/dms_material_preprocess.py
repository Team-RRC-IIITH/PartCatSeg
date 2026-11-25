"""Convert Apple's Dense Material Segmentation (DMS) into the material format PartMaterialCATSeg reads.

    python datasets/dms_material_preprocess.py \
        --dms-root /scratch2/ennovatex.Rath/dataset/Dense-Material-Segmentation \
        --split-ids $DETECTRON2_DATASETS/DMS_material/split_ids.json \
        --out $DETECTRON2_DATASETS/DMS_material

--dms-root is a flat dump: images/<id>.jpg, labels/<id>.png (uint8 DMS ids 0..56), taxonomy.json.
A flat dump loses the train/validation/test split, so --split-ids gives it back:
{"train": [ids], "validation": [ids], "test": [ids]}, e.g. from
Material_Seg_AppleDMS/dataset_helpers/fetch_split_ids.py --repo_id AllanK24/apple-dms-materials
(DMS's original split: 22,492 / 9,412 / 9,492).

Writes, without touching --dms-root (images are referenced by absolute path, not copied):
    <out>/labels/<split>/<id>.png   uint16, pixel = index into MATERIAL_NAMES, 65535 = unlabelled
    <out>/<split>.json              file_name, height, width, material_sem_seg_file_name
    <out>/val_1k.json               fixed 1,000-image subset of validation, for evaluation during training
    <out>/classes.json              MATERIAL_NAMES (CLIP-friendly), DMS names and ids, colours

The classes are DMS's own `semantic_labels` (52). "No label", "I cannot tell", "Not on list",
"Bad polygon" and "Multiple materials" become 65535, so they are neither trained nor scored.
"""
import argparse
import json
import os
import random
from multiprocessing import Pool

import numpy as np
from PIL import Image

IGNORE = 65535
SPLITS = {"train": "train", "validation": "val", "test": "test"}  # DMS split name -> ours

# DMS names -> names for CLIP prompts. ", " separates synonyms, whose text embeddings are averaged
# (PartCATSegPredictor.class_embeddings), so DMS's "Plastic, clear" must not keep its comma.
RENAME = {
    "Liquid, non-water": "non-water liquid",
    "Plastic, clear": "clear plastic",
    "Plastic, non-clear": "opaque plastic",
    "Stone, natural": "natural stone",
    "Stone, polished": "polished stone",
    "Wood, tree": "tree bark",
}


def clip_name(dms_name):
    return RENAME.get(dms_name, dms_name.replace("/", ", ")).lower()


def convert(job):
    """Writes the uint16 label; returns (label h, w) and (image h, w), which can disagree in the dump."""
    src, dst, lut, img = job
    label = np.asarray(Image.open(src))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(lut[label]).save(dst)
    w, h = Image.open(img).size  # header only
    return label.shape, (h, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dms-root", required=True)
    ap.add_argument("--split-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    tax = json.load(open(os.path.join(args.dms_root, "taxonomy.json")))
    dms_ids = tax["semantic_labels"]
    names = [clip_name(tax["names"][i]) for i in dms_ids]
    assert len(set(names)) == len(names) and not any("'s" in n for n in names), names
    lut = np.full(256, IGNORE, dtype=np.uint16)
    lut[dms_ids] = np.arange(len(dms_ids))

    os.makedirs(args.out, exist_ok=True)
    json.dump({
        "MATERIAL_NAMES": names,
        "DMS_NAMES": [tax["names"][i] for i in dms_ids],
        "DMS_IDS": dms_ids,
        "COLORS": [tax["srgb_colormap"][i] for i in dms_ids],
    }, open(os.path.join(args.out, "classes.json"), "w"), indent=1)

    split_ids = json.load(open(args.split_ids))
    with Pool(args.workers) as pool:
        for dms_split, split in SPLITS.items():
            ids = split_ids[dms_split]
            jobs = [(os.path.join(args.dms_root, "labels", f"{i}.png"),
                     os.path.join(args.out, "labels", split, f"{i}.png"), lut,
                     os.path.join(args.dms_root, "images", f"{i}.jpg")) for i in ids]
            shapes = pool.map(convert, jobs, chunksize=64)
            # a few pairs in the dump have the label rotated against the image (train 25262: image
            # 768x1024, label 1024x768); detectron2 raises SizeMismatchError on them mid-training
            bad = [i for i, (lab, img) in zip(ids, shapes) if lab != img]
            records = [{
                "file_name": img,
                "height": h, "width": w,
                "material_sem_seg_file_name": dst,
                "image_id": i,
            } for i, (_, dst, _, img), ((h, w), img_hw) in zip(ids, jobs, shapes) if (h, w) == img_hw]
            json.dump(records, open(os.path.join(args.out, f"{split}.json"), "w"))
            print(f"{split}: {len(records)} images" + (f", dropped {len(bad)} with image/label size mismatch: {bad}" if bad else ""))
            if split == "val":
                subset = sorted(random.Random(0).sample(records, 1000), key=lambda r: r["image_id"])
                json.dump(subset, open(os.path.join(args.out, "val_1k.json"), "w"))
    print(f"{len(names)} material classes -> {args.out}")


if __name__ == "__main__":
    main()
