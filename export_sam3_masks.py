#!/usr/bin/env python
"""Detect objects with SAM 3 and write one binary PNG per object, for infer_image.py --obj-masks.

SAM 3 needs transformers >= 5, which this repo's env doesn't have, so run it with
SegObjectMaterial's env (the weights are already cached under /scratch2/ennovatex.Soumo/.cache):

    SOM=/scratch2/ennovatex.Soumo/SegObjectMaterial
    HF_HOME=/scratch2/ennovatex.Soumo/.cache/huggingface HF_HUB_OFFLINE=1 \
        $SOM/.pixi/envs/default/bin/python export_sam3_masks.py <image> [--out DIR]

Writes <out>/<stem>_sam3_<k>.png (255 = object), default out = results/<scene>/sam3_masks/, and
<out>/<stem>_sam3_classes.json {mask file name: class}, for infer_image.py --obj-classes.

Several prompts give each mask a class: `--prompt pitcher=mug box can bottle` runs SAM 3 once per
prompt, labels its masks with the class after '=' (default: the prompt itself), and where masks of
different prompts overlap (IoU > --dedup-iou) keeps only the highest-scoring one. With the single
default prompt "item" the class is "item", which no model knows, so infer_image.py predicts it.
Detection settings follow SegObjectMaterial's detect_objects_sam3 (utils/part_common.py): prompt
"item" (abstract plurals such as "objects" score just under the threshold and return nothing),
threshold 0.5, masks under 2000 px dropped, and masks over 15 % of the image dropped (on GC6D that
is the tote, not an object).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
# this repo vendors an old, partial transformers/ that would shadow the env's transformers 5.x
sys.path = [p for p in sys.path if Path(p or ".").resolve() != REPO]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def scene_name_for(image_path):
    """GraspClutter6D-style scenes/<id>/rgb/<frame>.png -> <id>; otherwise the parent dir name."""
    return image_path.parent.parent.name if image_path.parent.name == "rgb" else image_path.parent.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="+", help="one or more images (SAM 3 is loaded once)")
    ap.add_argument("--out", help="output dir (default: results/<scene>/sam3_masks, per image)")
    ap.add_argument("--prompt", nargs="+", default=["item"],
                    help="SAM 3 concepts, each 'prompt' or 'prompt=class'; use concrete singular nouns")
    ap.add_argument("--dedup-iou", type=float, default=0.5,
                    help="with several prompts, overlapping masks above this IoU keep only the best score")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=2000, help="drop masks smaller than this (px)")
    ap.add_argument("--max-area-frac", type=float, default=0.15, help="drop masks larger than this")
    args = ap.parse_args()

    from transformers import Sam3Model, Sam3Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3").to(device).eval()
    for image in args.image:
        # absolute(), not resolve(): a symlinked image keeps its own name, so masks of several
        # symlinks to <scene>/rgb/000001.png don't overwrite each other
        image_path = Path(image).absolute()
        out = Path(args.out) if args.out else REPO / "results" / scene_name_for(image_path) / "sam3_masks"
        out.mkdir(parents=True, exist_ok=True)
        print(image_path)
        segment(args, processor, model, device, image_path, out)


def segment(args, processor, model, device, image_path, out):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    dets = []  # (score, mask, prompt, class)
    for entry in args.prompt:
        prompt, _, cls = entry.partition("=")
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        res = processor.post_process_instance_segmentation(
            outputs, threshold=args.threshold, mask_threshold=0.5, target_sizes=[(h, w)])[0]
        dets += [(s, m.cpu().numpy().astype(bool), prompt, cls or prompt)
                 for s, m in zip(res["scores"].tolist(), res["masks"])]
        print(f"  prompt '{prompt}' -> {len(res['scores'])} masks")

    # stale masks from an earlier run would otherwise be picked up by a *_sam3_*.png glob
    for old in out.glob(f"{image_path.stem}_sam3_*.png"):
        old.unlink()
    kept, small, big, dup = 0, 0, 0, 0
    written, classes = [], {}
    for score, mask, prompt, cls in sorted(dets, key=lambda t: -t[0]):
        if mask.sum() < args.min_area:
            small += 1
            continue
        if mask.sum() > args.max_area_frac * w * h:
            big += 1
            continue
        if any((mask & m).sum() / (mask | m).sum() > args.dedup_iou for m in written):
            dup += 1
            continue
        name = f"{image_path.stem}_sam3_{kept:03d}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(out / name)
        print(f"  {name}  {cls:<14} score {score:.3f}  {int(mask.sum())} px")
        written.append(mask)
        classes[name] = cls
        kept += 1
    (out / f"{image_path.stem}_sam3_classes.json").write_text(json.dumps(classes, indent=2))
    print(f"SAM 3 {args.prompt}: {len(dets)} masks -> {kept} objects "
          f"({big} too large, {small} too small, {dup} duplicates) in {out}")


if __name__ == "__main__":
    main()
