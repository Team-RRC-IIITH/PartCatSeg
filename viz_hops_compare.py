"""Meeting figure: HOPS vs ours on the same SAM 3 object masks (CPU only, reads saved label maps).

usage: .pixi/envs/default/bin/python viz_hops_compare.py [stems ...] \
           [--hops-dir results/hops_gc6d] [--ours-dir results/part_material/gc6d_meeting] \
           [--images .tmp/gc6d_meeting]

Inputs per <stem>:
  <hops-dir>/<stem>_hops_sam3.json + _hops_sam3_{hopsclass,ourclass}_labels.png   (infer_hops.py)
  <ours-dir>/<stem>_sam3_masks.json + _sam3_masks_parts_labels.png                (infer_part_material.py)
Writes <hops-dir>/report/<stem>_hops_vs_ours.png: a 2x2 grid cropped to the objects
(image with numbered masks | ours | HOPS with its own object class | HOPS with our object class) and a
per-object table. Parts are coloured by part TYPE ("body", "handle", ...), shared by all panels, so the
same colour means the same kind of part whatever the object.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

NONE = 65535
p = argparse.ArgumentParser()
p.add_argument("stems", nargs="*")
p.add_argument("--hops-dir", default="results/hops_gc6d")
p.add_argument("--ours-dir", default="results/part_material/gc6d_meeting")
p.add_argument("--images", default=".tmp/gc6d_meeting")
p.add_argument("--alpha", type=float, default=0.7)
a = p.parse_args()
hops_dir = Path(a.hops_dir)
stems = a.stems or sorted(f.name[:-len("_hops_sam3.json")] for f in hops_dir.glob("*_hops_sam3.json"))


def ptype(name):
    return name.split("'s", 1)[1].strip()


def load(stem):
    h = json.load(open(hops_dir / f"{stem}_hops_sam3.json"))
    o = json.load(open(Path(a.ours_dir) / f"{stem}_sam3_masks.json"))
    img = np.array(Image.open(h["image"]).convert("RGB"))
    names_h, names_o = h["part_classes"], o["part_classes"]

    def lab(path, names):  # label PNG -> array of part-type strings ('' = none)
        L = np.array(Image.open(path)).astype(np.int64)
        lut = np.array([ptype(n) for n in names] + [""], dtype=object)
        L[L == NONE] = len(names)
        return lut[L]

    labs = {"ours": lab(Path(a.ours_dir) / f"{stem}_sam3_masks_parts_labels.png", names_o),
            "hops": lab(hops_dir / f"{stem}_hops_sam3_hopsclass_labels.png", names_h),
            "hops_ours": lab(hops_dir / f"{stem}_hops_sam3_ourclass_labels.png", names_h)}
    masks = [np.array(Image.open(r["mask"]).convert("L").resize(img.shape[1::-1], Image.NEAREST)) > 127
             for r in h["objects_hops_class"]]
    ours_by_mask = {Path(r["mask"]).name: r for r in o["objects"]}
    return img, labs, masks, h, ours_by_mask


def top_parts(parts, k=3):
    return ", ".join(f"{ptype(n)} {v:.0%}" for n, v in list(parts.items())[:k] if v >= 0.01)


data = {s: load(s) for s in stems}
# one colour per part type, ordered by total area over all stems/panels (tab20 + tab20b)
area = {}
for img, labs, *_ in data.values():
    for L in labs.values():
        u, c = np.unique(L[L != ""], return_counts=True)
        for t, n in zip(u, c):
            area[t] = area.get(t, 0) + n
types = sorted(area, key=lambda t: -area[t])
cmap = [*plt.get_cmap("tab20").colors, *plt.get_cmap("tab20b").colors]
COL = {t: np.array(cmap[i % len(cmap)]) for i, t in enumerate(types)}

out_dir = hops_dir / "report"
out_dir.mkdir(exist_ok=True)
for stem, (img, labs, masks, h, ours_by_mask) in data.items():
    union = np.any(masks, 0)
    ys, xs = np.nonzero(union)
    pad = 40
    y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad)
    crop = lambda z: z[y0:y1, x0:x1]  # noqa: E731
    base = crop(img).astype(np.float32) / 255
    lw = max(2, (x1 - x0) // 350)
    order = sorted(range(len(masks)), key=lambda k: -masks[k].sum())  # number big objects first? no: reading order
    centers = []
    for k, m in enumerate(masks):
        d = cv2.distanceTransform(crop(m).astype(np.uint8), cv2.DIST_L2, 5)
        cy, cx = np.unravel_index(d.argmax(), d.shape)
        centers.append((cx, cy))
    # number objects in reading order (top-to-bottom, left-to-right in bands)
    band = (y1 - y0) / 4
    num = {k: i + 1 for i, k in enumerate(sorted(range(len(masks)), key=lambda k: (int(centers[k][1] // band), centers[k][0])))}

    def panel(L):
        out = base.copy()
        if L is not None:
            L = crop(L)
            for t in np.unique(L[L != ""]):
                m = L == t
                out[m] = (1 - a.alpha) * out[m] + a.alpha * COL[t]
            # part boundaries
            ids = np.zeros(L.shape, np.int32)
            for i, t in enumerate(np.unique(L), 1):
                ids[L == t] = i
            edge = (np.abs(np.diff(ids, axis=0, prepend=ids[:1])) + np.abs(np.diff(ids, axis=1, prepend=ids[:, :1]))) > 0
            edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
            out[edge] = out[edge] * 0.35
        canvas = (out * 255).astype(np.uint8).copy()
        for m in masks:
            cs, _ = cv2.findContours(crop(m).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas, cs, -1, (255, 255, 255), lw)
        return canvas

    rh = {r["mask_index"]: r for r in h["objects_hops_class"]}
    ro = {r["mask_index"]: r for r in h["objects_our_class"]}
    rows = []
    for k in sorted(range(len(masks)), key=lambda k: num[k]):
        mk = Path(rh[k]["mask"]).name
        ours = ours_by_mask.get(mk, {})
        rows.append([str(num[k]),
                     f"{ours.get('object', '-')}: {top_parts(ours.get('parts', {}))}",
                     f"{rh[k]['object']} (p={rh[k]['hops_object_top3'][0][1]:.2f}): {top_parts(rh[k]['parts'])}",
                     top_parts(ro[k]["parts"]) if k in ro else "-"])
    agree = sum(rh[k]["object"] == ours_by_mask.get(Path(rh[k]["mask"]).name, {}).get("object") for k in rh)

    ch, cw = y1 - y0, x1 - x0
    fig_w = 22
    img_h = fig_w / 2 * ch / cw
    tab_h = 0.32 * (len(rows) + 1) + 0.4
    leg_h = 0.9
    fig = plt.figure(figsize=(fig_w, 2 * img_h + 0.9 + leg_h + tab_h), dpi=110, facecolor="white")
    H = 2 * img_h + 0.9 + leg_h + tab_h
    gs = fig.add_gridspec(4, 2, height_ratios=[img_h, img_h, leg_h, tab_h], hspace=0.12, wspace=0.02,
                          left=0.01, right=0.99, top=1 - 0.8 / H, bottom=0.01)
    titles = [("image (white outlines = SAM 3 object masks)", None),
              ("ours (PartMaterialCATSeg), per object", labs["ours"]),
              ("HOPS on SAM 3 masks, HOPS chooses the object", labs["hops"]),
              ("HOPS on SAM 3 masks, given OUR object class", labs["hops_ours"])]
    for i, (t, L) in enumerate(titles):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.imshow(panel(L))
        for k, (cx, cy) in enumerate(centers):
            ax.text(cx, cy, str(num[k]), ha="center", va="center", fontsize=11, fontweight="bold", color="black",
                    bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec="black", lw=1))
        ax.set_title(t, fontsize=15)
        ax.axis("off")
    used = [t for t in types if any((L == t).any() for L in labs.values())]
    lax = fig.add_subplot(gs[2, :])
    lax.axis("off")
    lax.legend(handles=[Patch(color=COL[t], label=t) for t in used], loc="center", ncol=min(10, len(used)),
               fontsize=12, frameon=False, title="part type (same colour = same kind of part, any object)",
               title_fontsize=12)
    tax = fig.add_subplot(gs[3, :])
    tax.axis("off")
    tb = tax.table(cellText=rows, colLabels=["#", "ours: object: parts", "HOPS: its object (score): parts",
                                             "HOPS, our object: parts"],
                   loc="upper center", cellLoc="left", colLoc="left", colWidths=[0.03, 0.31, 0.36, 0.30])
    tb.auto_set_font_size(False)
    tb.set_fontsize(11)
    tb.scale(1, 1.35)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#eeeeee")
    fig.suptitle(f"GraspClutter6D {stem.replace('_', ' frame ')}: HOPS vs ours on the same SAM 3 masks  "
                 f"(HOPS's object choice matches ours on {agree}/{len(rh)})", fontsize=17, y=1 - 0.25 / H)
    path = out_dir / f"{stem}_hops_vs_ours.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)
