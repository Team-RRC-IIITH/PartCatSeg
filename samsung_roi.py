#!/usr/bin/env python
"""Crop each Samsung_dataset frame to the objects on the table, for part+material inference.

The camera frames show a whole room (chairs, cabinets, people) with the objects on a table, sometimes
in a tray. From SAM 3 stage-1 masks on the full frame (export_sam3_masks.py --prompt table / item /
tray), the region of interest is the box around every "item" whose centre lies on (the convex hull of) the table that
holds the most items, joined with the tray when one was found, plus a margin. Fallbacks: no table ->
items inside the tray; no tray either -> items in the central 70 % of the frame.

    python samsung_roi.py results/samsung_part_material      # CPU only, numpy + PIL

Reads <root>/inputs/*.png and <root>/{stage1/table,stage1/item,tray_masks}/<stem>_sam3_*.png.
Writes <root>/crops/<stem>.png (ROI resized by --scale, long side capped at --max-side) and
<root>/crops/roi.json {stem: {roi_xyxy, scale, size, source, n_items}}.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def masks(d, stem):
    return [np.asarray(Image.open(p)) > 127 for p in sorted(Path(d).glob(f"{stem}_sam3_*.png"))]


def hull(m):
    """Filled convex hull: SAM 3's table mask excludes the objects standing on it."""
    pts = cv2.findNonZero(m.astype(np.uint8))
    out = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out.astype(bool)


def centroid(m):
    ys, xs = np.nonzero(m)
    return int(ys.mean()), int(xs.mean())


def bbox(m):
    ys, xs = np.nonzero(m)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--margin", type=float, default=0.08, help="per side, fraction of the ROI's long side")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--max-side", type=int, default=1600)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "crops"
    out.mkdir(exist_ok=True)
    info = {}
    for img_path in sorted((root / "inputs").glob("*.png")):
        stem = img_path.stem
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        tables = [hull(t) for t in masks(root / "stage1/table", stem)]
        items = masks(root / "stage1/item", stem)
        trays = masks(root / "tray_masks", stem)
        tray = trays[0] if trays else None
        cents = [centroid(m) for m in items]
        if tables:
            counts = [sum(t[y, x] for y, x in cents) for t in tables]
            best = max(range(len(tables)), key=lambda i: (counts[i], tables[i].sum()))
            region, source = tables[best], "table"
        elif tray is not None:
            region, source = tray, "tray"
        else:
            region = np.zeros((H, W), bool)
            region[int(.15 * H):int(.85 * H), int(.15 * W):int(.85 * W)] = True
            source = "centre"
        # on the table, and not the tray itself (which SAM 3 also calls an "item")
        kept = [m for m, (y, x) in zip(items, cents) if region[y, x]
                and not (tray is not None and (m & tray).sum() > 0.5 * (m | tray).sum())]
        boxes = [bbox(m) for m in kept] + ([bbox(tray)] if tray is not None else [])
        if not boxes:
            boxes = [bbox(region)]
            source += "(no items)"
        b = np.array(boxes)
        x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        pad = args.margin * max(x1 - x0, y1 - y0)
        x0, y0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
        x1, y1 = min(W, int(x1 + pad)), min(H, int(y1 + pad))
        s = min(args.scale, args.max_side / max(x1 - x0, y1 - y0))
        size = (round((x1 - x0) * s), round((y1 - y0) * s))
        img.crop((x0, y0, x1, y1)).resize(size, Image.BICUBIC).save(out / f"{stem}.png")
        info[stem] = dict(image=str(img_path.resolve()), roi_xyxy=[x0, y0, x1, y1], scale=round(s, 4),
                          size=list(size), source=source, tray=tray is not None, n_items=len(kept))
        print(f"{stem}: {source:<6} tray={'y' if tray is not None else 'n'} items={len(kept):2d} "
              f"roi={[x0, y0, x1, y1]} -> {size}")
    (out / "roi.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
