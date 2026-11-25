#!/usr/bin/env python
"""Meeting-style figure per image from infer_part_material.py's per-object results (--sam3 / --masks-dir).

    pixi run python viz_part_material_report.py results/part_material/gc6d_meeting

One PNG per image, <result dir>/report/<stem>_report.png (3000x1688, 16:9):
  left : the scene with every part filled by its own material (part boundaries in thin dark
         lines, objects outlined in white and numbered)
  right: one card per object (same numbers): its crop with the parts coloured, the object class and
         material in the title, and below it "part - material (share of the part)" per part.
Material colours are shared by all images in the directory, so the same material keeps its colour
across slides. CPU only; reads <stem>_<masks tag>.json and the two label PNGs, never the model.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

NONE = 65535
# fixed-order categorical palettes (never cycled within one card: parts beyond 8 go to "+k more")
PART_COLORS = ["#2a78d6", "#eb6834", "#2e9e5b", "#c23b4a", "#8a5cc2", "#d9a514", "#1aa3a3", "#e06fa6"]
MATERIAL_COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1",
                   "#ff9da7", "#9c755f", "#86bcb6", "#d37295", "#8cd17d", "#a0cbe8", "#bab0ac"]
INK, MUTED = "#1f1f1f", "#5c5c5c"


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255


def load(json_path):
    rec = json.loads(json_path.read_text())
    base = str(json_path)[:-len(".json")]
    image = np.asarray(Image.open(rec["image"]).convert("RGB"))
    parts = np.asarray(Image.open(base + "_parts_labels.png")).astype(np.int64)
    mats = np.asarray(Image.open(base + "_material_labels.png")).astype(np.int64)
    objs = [o for o in rec["objects"] or [] if "object" in o]
    # ownership as painted by infer_part_material: larger masks first, smaller ones on top
    owner = np.full(image.shape[:2], -1, dtype=np.int64)
    for i, o in enumerate(objs):  # objs are already in painting order (area, descending)
        owner[np.asarray(Image.open(o["mask"])) > 0] = i
    return rec, image, parts, mats, objs, owner


def majority(values, names):
    values = values[values != NONE]
    if not values.size:
        return None, 0.0
    ids, counts = np.unique(values, return_counts=True)
    return names[ids[counts.argmax()]], counts.max() / values.size


def describe(rec, parts, mats, objs, owner):
    """Per object: pixels, material, and its parts (generic name, pixels, material, share)."""
    part_names, mat_names = rec["part_classes"], rec["material_classes"]
    out = []
    for i, o in enumerate(objs):
        px = owner == i
        if not px.any():
            continue
        material, share = majority(mats[px], mat_names)
        plist = []
        for k, n in zip(*np.unique(parts[px], return_counts=True)):
            if k == NONE:
                continue
            m, s = majority(mats[px & (parts == k)], mat_names)
            plist.append({"label": int(k), "name": part_names[k].split("'s", 1)[-1].strip(),
                          "pixels": int(n), "material": m, "share": s})
        plist.sort(key=lambda p: -p["pixels"])
        ys, xs = np.nonzero(px)
        out.append({"index": i, "object": o["object"], "source": o.get("object_source", "predicted"),
                    "material": material, "material_share": share, "pixels": int(px.sum()),
                    "parts": plist, "centroid": (ys.mean(), xs.mean())})
    # number objects in reading order: rows of the scene, then left to right
    if out:
        ys = np.array([d["centroid"][0] for d in out])
        band = max((ys.max() - ys.min()) / 3, 1)
        out.sort(key=lambda d: (int((d["centroid"][0] - ys.min()) // band), d["centroid"][1]))
    for n, d in enumerate(out, 1):
        d["id"] = n
    return out


def badge_point(mask):
    """The point deepest inside the mask, so the number sits on the object."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(dist.argmax(), dist.shape)
    return x, y


def bbox(mask, margin, shape, square=False):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if square:
        side = max(y1 - y0, x1 - x0)
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        y0, y1, x0, x1 = cy - side / 2, cy + side / 2, cx - side / 2, cx + side / 2
    my, mx = (y1 - y0) * margin, (x1 - x0) * margin
    h, w = shape
    return (int(max(0, y0 - my)), int(min(h, y1 + my)), int(max(0, x0 - mx)), int(min(w, x1 + mx)))


def tint(image, mask, color, alpha):
    out = image.copy()
    out[mask] = (1 - alpha) * image[mask] + alpha * color
    return out


def outline(canvas, mask, color, width):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, contours, -1, color, width)


def render(stem, rec, image, parts, mats, objs, owner, info, mat_color, out_path, alpha, title):
    img = image.astype(np.float32) / 255
    fig = plt.figure(figsize=(20, 11.25), dpi=150, facecolor="white")
    fig.text(0.012, 0.978, title or f"Scene {stem}", fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.012, 0.935, "PartMaterialCATSeg (PACO parts + DMS materials) on SAM 3 object masks. "
             "Object class and materials are predicted by the model; numbers match between the two sides.",
             fontsize=12, color=MUTED, va="top")

    # ---- left: overview, objects filled by material ------------------------------------------------
    all_obj = owner >= 0
    t, b, l, r = bbox(all_obj, 0.06, owner.shape)
    over = img * 0.55 + 0.45 * 0.92          # wash out everything that is not an object
    over[all_obj] = img[all_obj]
    # every part filled with its own majority material; pixels of an object with no part label take
    # the object's material
    part_regions = []
    for d in info:
        px = owner == d["index"]
        unlabelled = px.copy()
        for p in d["parts"]:
            region = px & (parts == p["label"])
            unlabelled &= ~region
            part_regions.append(region)
            if p["material"]:
                over = tint(over, region, hex_rgb(mat_color[p["material"]]), alpha)
        if d["material"]:
            over = tint(over, unlabelled, hex_rgb(mat_color[d["material"]]), alpha)
    canvas = (np.clip(over, 0, 1) * 255).astype(np.uint8).copy()
    plw = max(2, int(round((r - l) / 500)))
    for region in part_regions:   # part boundaries: thin and dark, under the white object outlines
        outline(canvas, region, (25, 25, 25), plw)
    lw = max(3, int(round((r - l) / 300)))
    for d in info:
        outline(canvas, owner == d["index"], (255, 255, 255), lw)
    fig_w, fig_h = fig.get_size_inches()
    ow = 0.44
    oh = min(ow * fig_w / fig_h * (b - t) / (r - l), 0.62)   # keep the crop's aspect, top-aligned
    ow = oh * fig_h / fig_w * (r - l) / (b - t)
    top = 0.84
    ax = fig.add_axes([0.012, top - oh, ow, oh])
    ax.imshow(canvas[t:b, l:r])
    ax.set_axis_off()
    for d in info:
        x, y = badge_point(owner == d["index"])
        ax.text(x - l, y - t, str(d["id"]), fontsize=11, weight="bold", color="white", ha="center",
                va="center", bbox=dict(boxstyle="circle,pad=0.25", fc=INK, ec="white", lw=1.2))
    fig.text(0.012, top + 0.028, "Scene: parts coloured by their material",
             fontsize=14, weight="bold", color=INK, va="bottom")

    # material legend under the overview
    present = sorted({d["material"] for d in info if d["material"]} |
                     {p["material"] for d in info for p in d["parts"] if p["material"]},
                     key=lambda m: list(mat_color).index(m))
    fig.text(0.012, top - oh - 0.012, "Dark lines: part boundaries.  White lines: objects, numbered as on the right.",
             fontsize=10.5, color=MUTED, va="top")
    ly = top - oh - 0.045
    fig.text(0.012, ly, "Material colours (left image only)", fontsize=12, weight="bold", color=INK, va="top")
    cols = 3
    for j, m in enumerate(present):
        x = 0.012 + (j % cols) * 0.148
        y = ly - 0.035 - (j // cols) * 0.028
        fig.patches.append(Rectangle((x, y - 0.007), 0.011, 0.018, transform=fig.transFigure,
                                     fc=mat_color[m], ec="none"))
        fig.text(x + 0.015, y + 0.002, m, fontsize=11, color=INK, va="center")

    # ---- right: one card per object --------------------------------------------------------------
    n = len(info)
    ncol = min(6, max(3, math.ceil(n / 3)))   # 3 rows up to 18 objects; 6 columns keep the text readable
    nrow = math.ceil(n / ncol)
    x0, y0, W, H = 0.475, 0.01, 0.515, 0.835
    fig.text(x0 + 0.006, 0.868, "Parts of each object: each card has its own part colours, listed as "
             "\"part - material\" under it", fontsize=14, weight="bold", color=INK, va="bottom")
    cw, ch = W / ncol, H / nrow
    max_lines, line = 4, 0.019
    for j, d in enumerate(info):
        cx, cy = x0 + (j % ncol) * cw, y0 + H - (j // ncol + 1) * ch
        px = owner == d["index"]
        bt, bb, bl, br = bbox(px, 0.12, owner.shape, square=True)
        crop = img[bt:bb, bl:br] * 0.35 + 0.65 * 0.92     # dim the surroundings
        crop[px[bt:bb, bl:br]] = img[bt:bb, bl:br][px[bt:bb, bl:br]]
        shown = d["parts"][:len(PART_COLORS)]
        for k, p in enumerate(shown):
            crop = tint(crop, px[bt:bb, bl:br] & (parts[bt:bb, bl:br] == p["label"]), hex_rgb(PART_COLORS[k]), alpha)
        crop = (np.clip(crop, 0, 1) * 255).astype(np.uint8).copy()
        outline(crop, px[bt:bb, bl:br], (255, 255, 255), max(1, int(round((br - bl) / 160))))

        text_h = line * max_lines
        img_h = ch - 0.045 - text_h
        side = min(img_h, cw * fig_w / fig_h * 0.9) # square in inches
        side_w = side * fig_h / fig_w
        iax = fig.add_axes([cx + 0.006, cy + text_h + 0.008, side_w, side])
        iax.imshow(crop)
        iax.set_xticks([]), iax.set_yticks([])
        for sp in iax.spines.values():
            sp.set_color("#cccccc")
        fig.text(cx + 0.006, cy + ch - 0.006, f"{d['id']}  {d['object']}", fontsize=11.5, weight="bold",
                 color=INK, va="top")
        fig.text(cx + 0.006, cy + ch - 0.026, f"material: {d['material'] or '?'}", fontsize=8.5,
                 color=MUTED, va="top")
        listed = d["parts"] if len(d["parts"]) <= max_lines else d["parts"][:max_lines - 1]
        for k, p in enumerate(listed):
            y = cy + text_h - 0.004 - k * line
            color = PART_COLORS[k] if k < len(PART_COLORS) else "#999999"
            fig.patches.append(Rectangle((cx + 0.006, y - 0.013), 0.007, 0.013, transform=fig.transFigure,
                                         fc=color, ec="none"))
            fig.text(cx + 0.016, y - 0.0065, f"{p['name']} - {p['material'] or '?'}", fontsize=8,
                     color=INK, va="center")
        if len(listed) < len(d["parts"]):
            fig.text(cx + 0.016, cy + text_h - 0.004 - len(listed) * line - 0.0065,
                     f"+{len(d['parts']) - len(listed)} more", fontsize=8.5, color=MUTED, va="center")

    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir", help="--output-dir of an infer_part_material.py per-object run")
    ap.add_argument("--tag", default="sam3_masks", help="masks tag in the result names (sam3_masks, mask_visib)")
    ap.add_argument("--out", help="default: <result_dir>/report")
    ap.add_argument("--alpha", type=float, default=0.7, help="fill opacity (higher = darker colours)")
    ap.add_argument("--title", default="GraspClutter6D scene {scene}, frame {frame}",
                    help="title; {stem}, {scene} and {frame} come from <scene>_<frame> image names")
    args = ap.parse_args()

    result_dir = Path(args.result_dir)
    jsons = sorted(result_dir.glob(f"*_{args.tag}.json"))
    if not jsons:
        raise SystemExit(f"no *_{args.tag}.json in {result_dir}; run infer_part_material.py --sam3 first")
    out = Path(args.out or result_dir / "report")
    out.mkdir(parents=True, exist_ok=True)

    scenes = []
    for jp in jsons:
        rec, image, parts, mats, objs, owner = load(jp)
        scenes.append((jp.name[:-len(f"_{args.tag}.json")], rec, image, parts, mats, objs, owner,
                       describe(rec, parts, mats, objs, owner)))
    # one colour per material for all images, most frequent first
    count = {}
    for *_, info in scenes:
        for d in info:
            for m in [d["material"]] + [p["material"] for p in d["parts"]]:
                if m:
                    count[m] = count.get(m, 0) + 1
    order = sorted(count, key=lambda m: -count[m])
    mat_color = {m: MATERIAL_COLORS[i] if i < len(MATERIAL_COLORS) else "#888888" for i, m in enumerate(order)}

    for stem, rec, image, parts, mats, objs, owner, info in scenes:
        scene, _, frame = stem.partition("_")
        title = args.title.format(stem=stem, scene=scene, frame=int(frame) if frame.isdigit() else frame)
        path = out / f"{stem}_report.png"
        render(stem, rec, image, parts, mats, objs, owner, info, mat_color, path, args.alpha, title)
        print(f"{path}  ({len(info)} objects)")
        for d in info:
            print(f"   {d['id']:>2} {d['object']:<16} {d['material'] or '?':<22} "
                  + ", ".join(f"{p['name']}: {p['material']}" for p in d["parts"][:4]))


if __name__ == "__main__":
    main()
