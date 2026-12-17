#!/usr/bin/env python
"""Readable, ID-tagged figures of PartMaterialCATSeg per-object results (CPU only, no model).

For every <pred>/<stem>_<masks dir>.json written by infer_part_material.py --masks-dir, draws

<out>/<stem>.png  (main figure) the camera image, untouched, next to the same image with every object part filled by its majority material's
    colour (fixed colours, see MATERIAL_COLORS), black lines between parts, white object outlines, the
    background dimmed, a big label per object ("O3 mug" + its main part: material), a smaller label per
    other part covering >= --part-min-share of its object ("handle: glass"), and a material legend;

<out>/<stem>_grid.png  (details) a 2x2 grid plus a full legend:

    input           | objects   (O<n>: one colour per object instance)
    parts (P<n>)    | materials (M<n>: DMS colours, the same material has the same colour everywhere)

Every region gets a numbered tag (white bold text on black, border in the region colour) at its most
interior point, and region outlines are drawn, so small parts stay findable. IDs are per image:
  O<n>  one object mask, numbered in reading order (top to bottom, then left to right);
  P<n>  one (object, part class) region;  M<n>  one (object, material) region.
The legend lists every ID with its object, part / material name and pixel share; parts also give the
majority material inside them. <out>/<stem>_ids.json holds the same table, plus pixel areas and
tag positions. Regions under --min-px pixels are left out of the figure (counted in a footnote)
but kept in the json.

    python samsung_render_labels.py results/samsung_part_material/pred --out results/samsung_part_material/figures
"""
import argparse
import colorsys
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = 65535
FONT_DIR = Path(cv2.__file__).parent / "qt" / "fonts"


def font(size, bold=True):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def palette(n, seed=0):
    """n well-separated saturated colours (golden-ratio hue walk)."""
    out, h = [], (seed * 0.137) % 1
    for i in range(n):
        h = (h + 0.61803398875) % 1
        s, v = (0.85, 0.95) if i % 2 == 0 else (0.65, 0.80)
        out.append(tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, s, v)))
    return out


def interior_point(mask):
    """(x, y) of the pixel farthest from the region boundary, inside its largest component."""
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    d = cv2.distanceTransform(np.pad(cc == big, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return int(x), int(y)


def overlay(image, regions, alpha):
    """image with each (mask, colour) blended in and white outlines around every region."""
    out = image.astype(np.float32).copy()
    edges = np.zeros(image.shape[:2], bool)
    for mask, color in regions:
        out[mask] = out[mask] * (1 - alpha) + np.array(color, np.float32) * alpha
        k = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        edges |= k
    out[edges] = (255, 255, 255)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


class TagPlacer:
    """Draws numbered tags, nudging a tag along a spiral when it would cover an earlier one."""

    def __init__(self, img, size):
        self.draw, self.font, self.boxes = ImageDraw.Draw(img), font(size), []
        self.W, self.H = img.size

    def place(self, text, xy, color):
        x, y = xy
        l, t, r, b = self.draw.textbbox((0, 0), text, font=self.font)
        w, h = r - l + 8, b - t + 6
        best = None
        for k in range(0, 60):
            ang, rad = k * 0.9, 3.0 * k
            cx, cy = x + rad * np.cos(ang), y + rad * np.sin(ang)
            box = [int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)]
            box[0], box[1] = max(0, min(self.W - w, box[0])), max(0, min(self.H - h, box[1]))
            box[2], box[3] = box[0] + w, box[1] + h
            if not any(box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3] for q in self.boxes):
                best = box
                break
        best = best or box
        bx, by = (best[0] + best[2]) // 2, (best[1] + best[3]) // 2
        if abs(bx - x) + abs(by - y) > 12:  # leader line back to the region
            self.draw.line([(x, y), (bx, by)], fill=(255, 255, 255), width=3)
            self.draw.line([(x, y), (bx, by)], fill=color, width=1)
            self.draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=color, outline=(255, 255, 255))
        self.draw.rounded_rectangle(best, radius=4, fill=(0, 0, 0), outline=color, width=2)
        self.draw.text((best[0] + 4 - l, best[1] + 3 - t), text, font=self.font, fill=(255, 255, 255))
        self.boxes.append(best)


def reading_order(masks):
    cents = []
    for m in masks:
        ys, xs = np.nonzero(m)
        cents.append((ys.mean(), xs.mean()))
    H = masks[0].shape[0] if masks else 1
    band = max(1.0, H / 6)
    return sorted(range(len(masks)), key=lambda i: (int(cents[i][0] // band), cents[i][1]))


def render(json_path, out_dir, args):
    rec = json.loads(json_path.read_text())
    stem = Path(rec["image"]).stem
    prefix = str(json_path)[:-len(".json")]
    image = np.asarray(Image.open(rec["image"]).convert("RGB"))
    part_lab = np.asarray(Image.open(prefix + "_parts_labels.png")).astype(np.int64)
    mat_lab = np.asarray(Image.open(prefix + "_material_labels.png")).astype(np.int64)
    parts_cls, mats_cls = rec["part_classes"], rec["material_classes"]
    mat_colors = [tuple(c) for c in rec["material_colors"]]
    H, W = image.shape[:2]

    # instance map, painted exactly like the pipeline (larger masks first, smaller on top)
    objs = [o for o in rec["objects"] if "object" in o]
    inst = np.full((H, W), -1, np.int64)
    for i, o in enumerate(objs):
        inst[np.asarray(Image.open(o["mask"])) > 127] = i
    vis_masks = [inst == i for i in range(len(objs))]
    keep = [i for i in range(len(objs)) if vis_masks[i].sum() > 0]
    order = [keep[j] for j in reading_order([vis_masks[i] for i in keep])]
    obj_cols = palette(len(order), seed=1)

    table = {"image": rec["image"], "objects": [], "parts": [], "materials": []}
    obj_regions, part_regions, mat_regions = [], [], []
    obj_tags, part_tags, mat_tags = [], [], []
    oid_of = {}
    for n, i in enumerate(order, 1):
        m, o = vis_masks[i], objs[i]
        oid_of[i] = f"O{n}"
        mats = mat_lab[m & (mat_lab != BG)]
        ids, cnt = np.unique(mats, return_counts=True)
        main_mat = (mats_cls[ids[cnt.argmax()]], round(cnt.max() / mats.size, 3)) if ids.size else (None, 0)
        table["objects"].append(dict(id=f"O{n}", object=o["object"], material=main_mat[0], material_share=main_mat[1],
                                     area_px=int(m.sum()), top3=o.get("object_top3"), mask=o["mask"]))
        obj_regions.append((m, obj_cols[n - 1]))
        obj_tags.append((f"O{n}", interior_point(m), obj_cols[n - 1], int(m.sum())))

    pid = mid = 0
    part_cols = palette(64, seed=7)
    for i in order:
        m, oid, oname = vis_masks[i], oid_of[i], objs[i]["object"]
        area_o = m.sum()
        for k, c in sorted(zip(*np.unique(part_lab[m], return_counts=True)), key=lambda t: -t[1]):
            if k == BG:
                continue
            pid += 1
            r = m & (part_lab == k)
            mats = mat_lab[r & (mat_lab != BG)]
            ids, cnt = np.unique(mats, return_counts=True)
            col = part_cols[(pid - 1) % len(part_cols)]
            pname = parts_cls[k].split("'s", 1)[-1].strip()
            table["parts"].append(dict(id=f"P{pid}", object_id=oid, object=oname, part=pname, area_px=int(c),
                                       share_of_object=round(c / area_o, 3),
                                       material=mats_cls[ids[cnt.argmax()]] if ids.size else None,
                                       material_share=round(cnt.max() / mats.size, 3) if ids.size else 0))
            part_regions.append((r, col))
            part_tags.append((f"P{pid}", interior_point(r), col, int(c)))
        for k, c in sorted(zip(*np.unique(mat_lab[m], return_counts=True)), key=lambda t: -t[1]):
            if k == BG:
                continue
            mid += 1
            r = m & (mat_lab == k)
            table["materials"].append(dict(id=f"M{mid}", object_id=oid, object=oname, material=mats_cls[k],
                                           area_px=int(c), share_of_object=round(c / area_o, 3)))
            mat_regions.append((r, mat_colors[k]))
            mat_tags.append((f"M{mid}", interior_point(r), mat_colors[k], int(c)))

    # panels
    fs = max(15, int(round(min(W, H) / 38)))
    panels = []
    for title, regions, tags in [("input", [], []), ("objects  (O#)", obj_regions, obj_tags),
                                 ("parts  (P#)", part_regions, part_tags),
                                 ("materials  (M#)", mat_regions, mat_tags)]:
        p = overlay(image, regions, args.alpha) if regions else Image.fromarray(image)
        placer = TagPlacer(p, fs)
        for text, xy, col, area in sorted(tags, key=lambda t: -t[3]):  # big regions claim their spot first
            if xy is not None and area >= args.min_px:
                placer.place(text, xy, col)
        bar = Image.new("RGB", (W, fs + 16), (30, 30, 30))
        ImageDraw.Draw(bar).text((8, 6), f"{stem}  -  {title}", font=font(fs), fill=(255, 255, 255))
        panel = Image.new("RGB", (W, H + bar.size[1]))
        panel.paste(bar, (0, 0))
        panel.paste(p, (0, bar.size[1]))
        panels.append(panel)
    pw, ph = panels[0].size
    grid = Image.new("RGB", (2 * pw + 6, 2 * ph + 6), (255, 255, 255))
    for j, p in enumerate(panels):
        grid.paste(p, ((j % 2) * (pw + 6), (j // 2) * (ph + 6)))

    # legend
    ls = args.legend_size or max(18, round(fs * 0.85))   # legend text follows the tag size
    lf, lfb = font(ls, bold=False), font(ls)
    lh = ls + 8
    lines = [("h", "OBJECTS   id  object  -  main material (share of object)")]
    lines += [("o", t) for t in table["objects"]]
    lines += [("s", ""), ("h", "PARTS   id  object id  object : part  -  material (share)  [part % of object]")]
    small = lambda t: t["area_px"] < args.min_px
    lines += [("p", t) for t in table["parts"] if not small(t)]
    lines += [("s", ""), ("h", "MATERIALS   id  object id  object : material  [% of object]")]
    lines += [("m", t) for t in table["materials"] if not small(t)]
    n_small = sum(small(t) for t in table["parts"] + table["materials"])
    if n_small:
        lines += [("s", ""), ("f", f"+ {n_small} region(s) under {args.min_px} px not shown (in {stem}_ids.json)")]
    col_w = args.legend_width or 42 * ls
    rows_per_col = max(1, (grid.size[1] - 20) // lh)
    ncols = (len(lines) + rows_per_col - 1) // rows_per_col
    legend = Image.new("RGB", (ncols * col_w, grid.size[1]), (250, 250, 250))
    d = ImageDraw.Draw(legend)
    obj_col = {t["id"]: c for t, (_, c) in zip(table["objects"], obj_regions)}
    for j, (kind, t) in enumerate(lines):
        x, y = (j // rows_per_col) * col_w + 10, (j % rows_per_col) * lh + 10
        if kind == "h":
            d.text((x, y), t, font=lfb, fill=(0, 0, 0))
            continue
        if kind == "s":
            continue
        if kind == "f":
            d.text((x, y), t, font=lf, fill=(90, 90, 90))
            continue
        if kind == "o":
            col, text = obj_col[t["id"]], f"{t['object']}  -  {t['material'] or '?'} ({t['material_share']:.0%})"
        elif kind == "p":
            col = part_regions[int(t["id"][1:]) - 1][1]
            text = (f"{t['object_id']}  {t['object']} : {t['part']}  -  {t['material'] or '?'} "
                    f"({t['material_share']:.0%})  [{t['share_of_object']:.0%}]")
        else:
            col = mat_regions[int(t["id"][1:]) - 1][1]
            text = f"{t['object_id']}  {t['object']} : {t['material']}  [{t['share_of_object']:.0%}]"
        d.rectangle([x, y + 2, x + lh - 8, y + lh - 6], fill=col, outline=(0, 0, 0))
        d.text((x + lh, y), t["id"], font=lfb, fill=(0, 0, 0))
        d.text((x + lh + 3.2 * ls, y), text, font=lf, fill=(20, 20, 20))
    fig = Image.new("RGB", (grid.size[0] + legend.size[0], grid.size[1]), (255, 255, 255))
    fig.paste(grid, (0, 0))
    fig.paste(legend, (grid.size[0], 0))
    fig.save(out_dir / f"{stem}_grid.png")
    render_onimage(image, stem, table, [vis_masks[i] for i in order], [r for r, _ in part_regions], out_dir, args)
    (out_dir / f"{stem}_ids.json").write_text(json.dumps(table, indent=1))
    return stem, len(table["objects"]), len(table["parts"]), len(table["materials"])


# fixed colours for the common DMS materials, so a colour means the same material in every figure
MATERIAL_COLORS = {
    "opaque plastic": (230, 25, 75), "clear plastic": (255, 150, 200), "metal": (67, 99, 216),
    "glass": (66, 212, 244), "ceramic": (255, 225, 25), "paint, plaster, enamel": (145, 30, 180),
    "fabric, cloth": (245, 130, 49), "wood": (154, 99, 36), "paper": (60, 180, 75), "cardboard": (170, 140, 90),
    "food": (191, 239, 69), "rubber, latex": (60, 60, 60), "styrofoam": (220, 220, 220),
    "polished stone": (0, 128, 128), "fiberglass wool": (220, 190, 255), "fur": (128, 0, 0),
    "hair": (0, 0, 117), "bone, teeth, horn": (255, 215, 180),
}
EXTRA = [(170, 255, 195), (128, 128, 0), (0, 130, 200), (250, 190, 212), (128, 128, 128)]


def mat_color(name):
    if name is None:
        return (200, 200, 200)
    return MATERIAL_COLORS.get(name) or EXTRA[sum(map(ord, name)) % len(EXTRA)]


def short(mat):
    """'paint, plaster, enamel' -> 'paint', 'opaque plastic' -> 'plastic'; None -> '?'"""
    if not mat:
        return "?"
    return "plastic" if mat == "opaque plastic" else mat.split(",")[0]


class LabelPlacer:
    """Multi-line label boxes (white, border in a given colour) at a region's interior point; a label that
    would cover an earlier one walks out along a spiral and gets a leader line back to its region."""

    def __init__(self, img):
        self.draw, self.boxes, self.items = ImageDraw.Draw(img), [], []
        self.W, self.H = img.size

    def place(self, lines, xy, border, bw=3, pad=4):
        sizes = [self.draw.textbbox((0, 0), t, font=f) for t, f in lines]
        w = max(r - l for l, _, r, _ in sizes) + 2 * pad
        hs = [b - t for _, t, _, b in sizes]
        h = sum(hs) + 3 * (len(lines) - 1) + 2 * pad
        x, y = xy
        box = None
        for k in range(90):
            ang, rad = k * 0.85, 4.0 * k
            bx0 = int(min(max(0, x + rad * np.cos(ang) - w / 2), self.W - w))
            by0 = int(min(max(0, y + rad * np.sin(ang) - h / 2), self.H - h))
            cand = [bx0, by0, bx0 + w, by0 + h]
            if not any(cand[0] < q[2] + 2 and q[0] < cand[2] + 2 and cand[1] < q[3] + 2 and q[1] < cand[3] + 2
                       for q in self.boxes):
                box = cand
                break
            box = box or cand
        self.boxes.append(box)
        self.items.append((box, xy, lines, sizes, hs, border, bw, pad, w))

    def finish(self):
        """Leader lines first, then every box on top, so no line crosses a label's text."""
        for box, (x, y), *_, border, bw, pad, w in self.items:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):  # anchor outside the box: leader line
                self.draw.line([(x, y), (cx, cy)], fill=(0, 0, 0), width=4)
                self.draw.line([(x, y), (cx, cy)], fill=border, width=2)
                self.draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=border, outline=(0, 0, 0), width=2)
        for box, _, lines, sizes, hs, border, bw, pad, w in self.items:
            self.draw.rounded_rectangle(box, radius=6, fill=(255, 255, 255), outline=border, width=bw)
            ty = box[1] + pad
            for (t, f), (l, top, r, b), hh in zip(lines, sizes, hs):
                self.draw.text((box[0] + (w - (r - l)) / 2 - l, ty - top), t, font=f, fill=(0, 0, 0))
                ty += hh + 3


def render_onimage(image, stem, table, obj_masks, part_masks, out_dir, args):
    """One picture: each part filled with its majority material's colour, black lines between parts,
    white object outlines, a big label per object ("O3 mug" / main part: material) and a smaller label
    per other part ("handle: glass"), background dimmed, legend of the materials present."""
    H, W = image.shape[:2]
    big = max(18, round(max(W, H) / 55))
    small_f, big_f, reg_f = font(round(big * 0.8), bold=False), font(big), font(round(big * 0.85), bold=False)
    any_obj = np.zeros((H, W), bool)
    for m in obj_masks:
        any_obj |= m
    img = image.astype(np.float32)
    gray = img.mean(2, keepdims=True)
    out = np.where(any_obj[..., None], img, (0.45 * img + 0.25 * gray) * 0.9)   # dim + desaturate background
    part_id = np.full((H, W), -1, np.int64)
    for j, (t, m) in enumerate(zip(table["parts"], part_masks)):
        out[m] = out[m] * (1 - args.alpha) + np.array(mat_color(t["material"]), np.float32) * args.alpha
        part_id[m] = j
    for t, m in zip(table["objects"], obj_masks):   # object pixels with no part: lighter, object material
        rest = m & (part_id < 0)
        out[rest] = out[rest] * 0.7 + np.array(mat_color(t["material"]), np.float32) * 0.3
    k3 = np.ones((3, 3), np.uint8)
    pb = np.zeros((H, W), bool)                       # part boundaries inside objects
    pb[:, 1:] |= (part_id[:, 1:] != part_id[:, :-1])
    pb[1:, :] |= (part_id[1:, :] != part_id[:-1, :])
    pb = cv2.dilate((pb & any_obj).astype(np.uint8), k3) > 0
    out[pb] = (0, 0, 0)
    for m in obj_masks:                                # white object outlines, drawn over part lines
        e = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
        out[e] = (255, 255, 255)
    pic = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    placer = LabelPlacer(pic)

    parts_of = {}
    for t, m in zip(table["parts"], part_masks):
        parts_of.setdefault(t["object_id"], []).append((t, m))
    later = []
    for t, m in zip(table["objects"], obj_masks):
        ps = sorted(parts_of.get(t["id"], []), key=lambda tm: -tm[0]["area_px"])
        lines = [(f"{t['id']}  {t['object']}", big_f), (short(t["material"]), reg_f)]
        if ps:   # the main part goes into the object label, the others get labels of their own
            lines[1] = (f"{ps[0][0]['part']}: {short(ps[0][0]['material'])}", reg_f)
        xy = interior_point(m)
        if xy:
            placer.place(lines, xy, mat_color(t["material"]), bw=4)
        for pt, pm in ps[1:]:
            if pt["area_px"] >= args.min_px and pt["share_of_object"] >= args.part_min_share:
                later.append((pt, pm))
    for pt, pm in sorted(later, key=lambda tm: -tm[0]["area_px"]):
        xy = interior_point(pm)
        if xy:
            placer.place([(f"{pt['part']}: {short(pt['material'])}", small_f)], xy, mat_color(pt["material"]))
    placer.finish()

    # legend of the materials present (by area), top-right
    area = {}
    for t in table["parts"]:
        area[t["material"]] = area.get(t["material"], 0) + t["area_px"]
    mats = [m for m, _ in sorted(area.items(), key=lambda kv: -kv[1]) if m]
    d = ImageDraw.Draw(pic)
    if mats:
        lh = big + 10
        lw = max(d.textbbox((0, 0), short(m), font=reg_f)[2] for m in mats) + lh + 30
        x0, y0 = W - lw - 10, 10
        d.rounded_rectangle([x0, y0, x0 + lw, y0 + lh * len(mats) + 12], radius=8, fill=(255, 255, 255),
                            outline=(0, 0, 0), width=2)
        for i, m in enumerate(mats):
            y = y0 + 8 + i * lh
            d.rectangle([x0 + 10, y + 4, x0 + 10 + lh - 12, y + lh - 8], fill=mat_color(m), outline=(0, 0, 0))
            d.text((x0 + lh + 8, y + 2), short(m), font=reg_f, fill=(0, 0, 0))

    title_f, sub_f = font(round(big * 1.1)), font(round(big * 0.75), bold=False)
    th = round(big * 1.1) + round(big * 0.75) + 26
    bar = Image.new("RGB", (W, th), (255, 255, 255))
    db = ImageDraw.Draw(bar)
    scene, cam = stem.rsplit("_cam", 1) if "_cam" in stem else (stem, None)
    where = f"{scene}  cam {cam}" if cam else scene
    n_obj = len(table["objects"])
    db.text((12, 6), f"{where}  -  parts + materials ({n_obj} objects)", font=title_f, fill=(0, 0, 0))
    db.text((12, 12 + round(big * 1.1)),
            "colour = material of each part  |  black lines = part boundaries  |  white = object outline  |  "
            "big label = object id, class, main part",
            font=sub_f, fill=(70, 70, 70))
    # left: the untouched camera image (same crop), for comparison; right: the prediction
    lbar = Image.new("RGB", (W, th), (255, 255, 255))
    dl = ImageDraw.Draw(lbar)
    dl.text((12, 6), f"{where}  -  input (camera image)", font=title_f, fill=(0, 0, 0))
    dl.text((12, 12 + round(big * 1.1)), "same crop as the prediction, no overlay", font=sub_f, fill=(70, 70, 70))
    gap = max(8, big // 2)
    fig = Image.new("RGB", (2 * W + gap, H + th), (255, 255, 255))
    fig.paste(lbar, (0, 0))
    fig.paste(Image.fromarray(image), (0, th))
    fig.paste(bar, (W + gap, 0))
    fig.paste(pic, (W + gap, th))
    fig.save(out_dir / f"{stem}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred", help="infer_part_material.py --output-dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--min-px", type=int, default=150, help="smaller regions are not drawn in the figure (still in the json)")
    ap.add_argument("--legend-size", type=int, help="legend font px (default: 0.85 x tag size, >= 18)")
    ap.add_argument("--legend-width", type=int, help="legend column px (default: 42 x legend font)")
    ap.add_argument("--part-min-share", type=float, default=0.05,
                    help="main figure: label a part only if it covers at least this share of its object")
    ap.add_argument("--only", nargs="+", help="only these stems")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jsons = sorted(p for p in Path(args.pred).glob("*.json") if "_part_material" not in p.name)
    for jp in jsons:
        if args.only and not any(jp.name.startswith(s) for s in args.only):
            continue
        stem, no, npart, nm = render(jp, out, args)
        print(f"{stem}: {no} objects, {npart} part regions, {nm} material regions")
    write_index(out)


def write_index(out):
    """index.html: one row per scene (stem <scene>_cam<c>), cameras side by side, click = full size."""
    figs = sorted(p.name for p in out.glob("*.png") if not p.stem.endswith("_grid"))
    scenes = {}
    for f in figs:
        scenes.setdefault(f.rsplit("_cam", 1)[0], []).append(f)
    rows = "\n".join(
        f'<h2 id="{s}">{s}</h2><div class="row">' +
        "".join(f'<div class="fig"><a href="{f}" target="_blank"><img src="{f}" title="{f}"></a>'
                f'<a class="det" href="{f[:-4]}_grid.png" target="_blank">details: all O# / P# / M# ids</a></div>'
                for f in fs) + "</div>"
        for s, fs in scenes.items())
    nav = " ".join(f'<a href="#{s}">{s[5:]}</a>' for s in scenes)
    (out / "index.html").write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>PartMaterialCATSeg on Samsung_dataset</title><style>
body{{font-family:sans-serif;margin:12px}} .row{{display:flex;flex-direction:column;gap:18px;max-width:1800px}} .row img{{width:100%}}
.fig{{flex:1}} .det{{font-size:13px}} nav{{position:sticky;top:0;background:#fff;padding:6px 0}}</style></head><body>
<h1>PartMaterialCATSeg on Samsung_dataset (first frame of cam 1/2/3)</h1>
<p>Colour = material of each part, black lines = part boundaries, white = object outline. Big label = object
id, class and its main part; small labels = the other parts. Click a figure for full size; "details" opens
the 2x2 view with every object (O#), part (P#) and material (M#) region numbered.</p>
<nav>scene: {nav}</nav>{rows}</body></html>""")


if __name__ == "__main__":
    main()
