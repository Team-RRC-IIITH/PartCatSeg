#!/usr/bin/env python
"""Part + material segmentation with PartMaterialCATSeg on every image of a directory (or one image).

    pixi run python infer_part_material.py <image dir or image> [--weights X.pth] [--output-dir D]
    pixi run python infer_part_material.py photos/ --min-score 0.1 --objects mug bottle can box
    pixi run python infer_part_material.py photos/ --material-vocab metal "opaque plastic" glass cardboard wood

Per image <stem>, written to --output-dir (default results/part_material/<input dir name>/):
    <stem>_panel.png           2x2: input | parts | materials | parts labelled with their material
    <stem>_parts.png           part overlay              <stem>_parts_labels.png     uint16, 65535 = none
    <stem>_material.png        material overlay          <stem>_material_labels.png  uint16, 65535 = none
    <stem>_part_material.png   each part region named "<part>: <majority material>"
    <stem>.json                per part: pixel fraction, majority material and its share

Two modes:
  whole image (default): like infer_image.py without --obj-masks. The part head was trained
      conditioned on a given object, so it labels nearly every pixel (background too) unless
      --min-score / --objects restrict it; materials come from one pass over the whole image.
  per object (--sam3 or --masks-dir): one binary mask per object. Each object is cropped (square,
      --crop-margin context), resized to 384^2, and both heads run on the crop: parts conditioned on
      the object class (predicted, or given by --obj-classes / multi-prompt SAM 3), materials from the
      crop's own material map. Only pixels inside a mask are labelled, so nothing bleeds onto the
      bin or the table, and small objects get a material of their own instead of being swallowed by
      the coarse whole-image map. <stem>_objects.png shows the object class per mask.

    pixi run python infer_part_material.py photos/ --sam3                       # SAM 3 "item" masks
    pixi run python infer_part_material.py photos/ --sam3 --sam3-prompts pitcher=mug box can bottle
    pixi run python infer_part_material.py $S/rgb/000001.png --masks-dir $S/mask_visib   # GC6D GT

--sam3 runs export_sam3_masks.py in SegObjectMaterial's env (SAM 3 needs transformers 5) and caches
the masks in <output dir>/sam3_masks/<stem>_sam3_*.png; rerunning reuses them (--sam3-redo redoes).
--masks-dir DIR reads DIR/<stem>_*.png per image. Masks of one image may overlap: larger ones are
painted first, so a smaller object on top keeps its labels.
--material-vocab replaces the 52 DMS materials with any names (open vocabulary, no retraining).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from infer_image import (BACKGROUND, IMAGE_EXTS, REPO, crop_box, forward, label_map, label_map_per_object,
                         load_masks, load_obj_classes, load_model)
from detectron2.data import MetadataCatalog
from detectron2.data import transforms as T
from detectron2.utils.visualizer import ColorMode, Visualizer


def list_images(path, limit=None):
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        sys.exit(f"not found: {path}")
    images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        sys.exit(f"no images ({', '.join(sorted(IMAGE_EXTS))}) in {path}")
    return images[:limit] if limit else images


def material_meta(cfg, vocab):
    """Visualizer metadata for the material classes: DMS's own colours, or random ones for --material-vocab."""
    if not vocab:
        return MetadataCatalog.get(cfg.MODEL.MATERIAL.DATASET)
    meta = MetadataCatalog.get("material_vocab_" + "|".join(vocab))
    if not hasattr(meta, "stuff_classes"):
        rng = np.random.RandomState(0)
        meta.set(stuff_classes=list(vocab), stuff_colors=[tuple(int(c) for c in rng.randint(0, 255, 3)) for _ in vocab])
    return meta


@torch.no_grad()
def predict_material(cfg, model, image_rgb):
    """(M, H, W) material sigmoid scores at the image's resolution."""
    h, w = image_rgb.shape[:2]
    resize = T.ResizeShortestEdge(cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST, "choice")
    resized = resize.get_transform(image_rgb).apply_image(image_rgb)
    x = torch.as_tensor(np.ascontiguousarray(resized.transpose(2, 0, 1))).float()
    return model.material_inference([{"image": x, "height": h, "width": w, "task": "material"}])[0]["material_seg"]


SOM_PYTHON = "/scratch2/ennovatex.Soumo/SegObjectMaterial/.pixi/envs/default/bin/python"  # has SAM 3
SAM3_HF_HOME = "/scratch2/ennovatex.Soumo/.cache/huggingface"                           # holds facebook/sam3


def run_sam3(images, out, prompts, redo):
    """SAM 3 masks for the images that have none in `out` yet (all of them with redo)."""
    todo = [p for p in images if redo or not any(out.glob(f"{p.stem}_sam3_*.png"))]
    if not todo:
        print(f"SAM 3: reusing the masks in {out}")
        return
    print(f"SAM 3 ({' '.join(prompts)}) on {len(todo)} image(s) -> {out}")
    env = dict(os.environ, HF_HOME=SAM3_HF_HOME, HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    subprocess.run([SOM_PYTHON, str(REPO / "export_sam3_masks.py"), *map(str, todo), "--out", str(out),
                    "--prompt", *prompts], check=True, env=env)
    torch.cuda.empty_cache()


def object_masks(image_path, masks_dir, shape):
    """(path, bool mask) for every <masks_dir>/<stem>_*.png, and the SAM 3 class file if it names classes."""
    paths = sorted(p for p in Path(masks_dir).glob(f"{image_path.stem}_*.png"))
    classes = Path(masks_dir) / f"{image_path.stem}_sam3_classes.json"
    given = None
    if classes.exists() and set(json.loads(classes.read_text()).values()) - {"item"}:
        given = load_obj_classes(classes)  # multi-prompt SAM 3: each mask carries its prompt's class
    return load_masks(paths, shape), given


@torch.no_grad()
def material_per_object(model, image, masks, crop_size, margin, min_mask_area, min_score):
    """Material labels inside each mask, predicted on the same square crop the parts use.
    Outside every mask: BACKGROUND. Larger masks first, as in label_map_per_object."""
    labels = np.full(image.shape[:2], BACKGROUND, dtype=np.uint16)
    for _, mask in sorted(masks, key=lambda pm: -pm[1].sum()):
        if mask.sum() < min_mask_area:
            continue
        t, b, l, r = crop_box(mask, margin)
        crop = T.ResizeTransform(b - t, r - l, crop_size, crop_size).apply_image(image[t:b, l:r])
        x = torch.as_tensor(np.ascontiguousarray(crop.transpose(2, 0, 1))).float()
        scores = model.material_inference([{"image": x, "height": b - t, "width": r - l, "task": "material"}])
        lab = material_labels(scores[0]["material_seg"], min_score)
        m = mask[t:b, l:r]
        labels[t:b, l:r][m] = lab[m]
    return labels


def material_labels(scores, min_score):
    best, labels = scores.max(0)
    labels = labels.numpy().astype(np.uint16)
    labels[best.numpy() < min_score] = BACKGROUND
    return labels


def part_materials(part_lab, mat_lab, class_names, mat_names, min_area):
    """Per part class present: its pixel share of the image and the majority material inside it."""
    records = []
    for k, area in zip(*np.unique(part_lab, return_counts=True)):
        if k == BACKGROUND or area < min_area:
            continue
        mats = mat_lab[part_lab == k]
        mats = mats[mats != BACKGROUND]
        rec = {"part": class_names[k], "pixel_fraction": round(area / part_lab.size, 5),
               "material": None, "material_share": 0.0}
        if mats.size:
            ids, counts = np.unique(mats, return_counts=True)
            rec["material"] = mat_names[ids[counts.argmax()]]
            rec["material_share"] = round(counts.max() / mats.size, 3)
            rec["materials"] = {mat_names[i]: round(c / mats.size, 3) for i, c in zip(ids, counts)}
        records.append((k, rec))
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="directory of images, or one image")
    ap.add_argument("--weights", help="PartMaterialCATSeg checkpoint (default: output/partmaterialcatseg_paco_dms/model_final.pth)")
    ap.add_argument("--config", help="the checkpoint's config, if not partmaterialcatseg_paco_dms.yaml; e.g. "
                                     "configs/zero_shot/partmaterialcatseg_paco_dms_mattmpl.yaml (material templates)")
    ap.add_argument("--output-dir", help="default: results/part_material/<input name>")
    ap.add_argument("--limit", type=int, help="only the first N images (sorted by name)")
    ap.add_argument("--objects", nargs="+", help="only predict parts of these objects, e.g. mug bottle can box")
    ap.add_argument("--min-score", type=float, default=None,
                    help="pixels whose best part score is below this get no part "
                         "(default: 0.1 for whole images, which drops most background; 0 with object masks)")
    ap.add_argument("--sam3", action="store_true", help="per-object mode with SAM 3 masks (see above)")
    ap.add_argument("--sam3-prompts", nargs="+", default=["item"],
                    help="SAM 3 concepts, 'prompt' or 'prompt=class' (default: item = class predicted by the model)")
    ap.add_argument("--sam3-redo", action="store_true", help="recompute SAM 3 masks even if cached")
    ap.add_argument("--masks-dir", help="per-object mode with existing masks <masks-dir>/<stem>_*.png")
    ap.add_argument("--obj-classes", metavar="JSON",
                    help="object class per mask instead of predicting it (see infer_image.py --obj-classes)")
    ap.add_argument("--crop-size", type=int, default=384, help="per-object mode: crop side after resizing")
    ap.add_argument("--crop-margin", type=float, default=0.15,
                    help="per-object mode: context around the object, as a fraction of its size per side")
    ap.add_argument("--min-mask-area", type=int, default=100, help="per-object mode: skip smaller masks (px)")
    ap.add_argument("--material-vocab", nargs="+", help="material names to use instead of DMS's 52")
    ap.add_argument("--material-min-score", type=float, default=0.0,
                    help="pixels whose best material score is below this get no material")
    ap.add_argument("--alpha", type=float, default=0.55, help="overlay opacity")
    ap.add_argument("--min-area", type=float, default=0.0005,
                    help="skip drawing/reporting regions smaller than this fraction of the image")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("PartCATSeg needs a GPU (its CLIP text encoder is hard-wired to .cuda()).")
    if args.sam3 and args.masks_dir:
        sys.exit("--sam3 and --masks-dir are alternatives")
    images = list_images(args.input, args.limit)
    out_dir = Path(args.output_dir or REPO / "results" / "part_material" /
                   (Path(args.input).resolve().stem if Path(args.input).is_file() else Path(args.input).resolve().name))
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "sam3_masks" if args.sam3 else args.masks_dir
    per_object = masks_dir is not None
    if args.min_score is None:
        args.min_score = 0.0 if per_object else 0.1
    if args.sam3:  # before loading PartMaterialCATSeg, so the two models never share the GPU
        run_sam3(images, masks_dir, args.sam3_prompts, args.sam3_redo)
    tag = "_" + Path(masks_dir).name if per_object else ""   # e.g. _sam3_masks / _mask_visib

    cfg, model = load_model("paco_material", args.weights, config=args.config)
    predictor = model.sem_seg_head.predictor
    if args.material_vocab:
        predictor.set_material_vocab(args.material_vocab)
    part_meta = MetadataCatalog.get(cfg.DATASETS.TEST[0])
    class_names = list(part_meta.stuff_classes)
    mat_meta = material_meta(cfg, args.material_vocab)
    mat_names = list(predictor.material_classes)
    objects = None
    if args.objects:
        known = {c.split("'s")[0].strip() for c in class_names}
        objects = set(args.objects) & known
        if not objects:
            sys.exit(f"none of {args.objects} are objects of this model: {sorted(known)}")
    print(f"{len(images)} image(s) -> {out_dir}\nmaterials ({len(mat_names)}): {mat_names}")

    for n, path in enumerate(images, 1):
        image = np.asarray(Image.open(path).convert("RGB"))
        min_area = int(args.min_area * image.shape[0] * image.shape[1])

        prefix = out_dir / f"{path.stem}{tag}"
        object_records = None
        if per_object:
            masks, sam3_classes = object_masks(path, masks_dir, image.shape[:2])
            if not masks:
                print(f"[{n}/{len(images)}] {path.name}: no masks in {masks_dir}, skipped")
                continue
            obj_classes = load_obj_classes(args.obj_classes) if args.obj_classes else sam3_classes
            part_lab, _, object_records = label_map_per_object(
                cfg, model, image, masks, class_names, objects, args.min_score, args.crop_size,
                args.crop_margin, args.min_mask_area, obj_classes)
            mat_lab = material_per_object(model, image, masks, args.crop_size, args.crop_margin,
                                          args.min_mask_area, args.material_min_score)
            vis = Visualizer(image, metadata=part_meta, instance_mode=ColorMode.IMAGE)
            for (_, mask), rec in zip(sorted(masks, key=lambda pm: -pm[1].sum()), object_records):
                if "object" in rec:
                    m_ids, m_counts = np.unique(mat_lab[mask & (mat_lab != BACKGROUND)], return_counts=True)
                    rec["material"] = mat_names[m_ids[m_counts.argmax()]] if m_ids.size else None
                    vis.draw_binary_mask(mask, text=f"{rec['object']}: {rec['material'] or '?'}", alpha=args.alpha)
            Image.fromarray(vis.output.get_image()).save(f"{prefix}_objects.png")
        else:
            specific, _ = forward(cfg, model, image)
            part_lab, _ = label_map(specific.cpu().numpy(), class_names, predictor.bg_on, objects, args.min_score)
            del specific
            mat_lab = material_labels(predict_material(cfg, model, image), args.material_min_score)
        torch.cuda.empty_cache()
        parts_vis = Visualizer(image, metadata=part_meta, instance_mode=ColorMode.IMAGE).draw_sem_seg(
            part_lab, area_threshold=min_area, alpha=args.alpha).get_image()
        mat_vis = Visualizer(image, metadata=mat_meta, instance_mode=ColorMode.IMAGE).draw_sem_seg(
            mat_lab, area_threshold=min_area, alpha=args.alpha).get_image()
        records = part_materials(part_lab, mat_lab, class_names, mat_names, min_area)
        vis = Visualizer(image, metadata=part_meta, instance_mode=ColorMode.IMAGE)
        for k, rec in records:
            color = np.array(part_meta.stuff_colors[k]) / 255.0
            vis.draw_binary_mask(part_lab == k, color=color, text=f"{rec['part']}: {rec['material'] or '?'}",
                                 alpha=args.alpha, area_threshold=min_area)
        pm_vis = vis.output.get_image()

        Image.fromarray(parts_vis).save(f"{prefix}_parts.png")
        Image.fromarray(mat_vis).save(f"{prefix}_material.png")
        Image.fromarray(pm_vis).save(f"{prefix}_part_material.png")
        Image.fromarray(part_lab).save(f"{prefix}_parts_labels.png")
        Image.fromarray(mat_lab).save(f"{prefix}_material_labels.png")
        panel = np.concatenate([np.concatenate([image, parts_vis], 1), np.concatenate([mat_vis, pm_vis], 1)], 0)
        Image.fromarray(panel).save(f"{prefix}_panel.png")

        mats, counts = np.unique(mat_lab[mat_lab != BACKGROUND], return_counts=True)
        with open(f"{prefix}.json", "w") as f:
            json.dump({
                "image": str(path), "checkpoint": cfg.MODEL.WEIGHTS, "min_score": args.min_score,
                "masks_dir": str(masks_dir) if per_object else None, "objects": object_records,
                "objects_filter": sorted(objects or []), "material_classes": mat_names,
                "material_colors": [list(map(int, c)) for c in mat_meta.stuff_colors],
                "part_classes": class_names,
                "label_png_background_value": int(BACKGROUND),
                "materials": {mat_names[m]: round(c / mat_lab.size, 5) for m, c in
                              sorted(zip(mats, counts), key=lambda t: -t[1])},
                "parts": [rec for _, rec in sorted(records, key=lambda kr: -kr[1]["pixel_fraction"])],
            }, f, indent=2)
        top = ", ".join(f"{r['part']}: {r['material']}" for _, r in sorted(records, key=lambda kr: -kr[1]["pixel_fraction"])[:5])
        print(f"[{n}/{len(images)}] {path.name}  {top}")

    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
