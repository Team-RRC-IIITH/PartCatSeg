#!/usr/bin/env python3
"""Slider viewer for the Samsung_dataset part+material predictions.

One slide per scene. Top row: the raw camera photo from Samsung_dataset for cam 1/2/3 (the exact
file each prediction was made from, read from annotations_predicted/frames/<scene>/sources.json),
cropped to the same tray region the pipeline used ("full frame" toggle shows the whole shot).
Bottom row: annotations_predicted/final/<scene>/cam<c>/*_part_material_full.png.

    python3 viz_samsung_viewer.py            # (re)build results/samsung_viewer/index.html
    python3 viz_samsung_viewer.py --serve    # ... and serve it on http://127.0.0.1:8765

Rerun it whenever predictions change: it rescans the folders every time. Standard library only,
no GPU, writes nothing to the dataset. The output folder holds index.html plus a symlink `data` ->
the dataset root, so the same page works opened as a file on this machine or through --serve
(e.g. via VS Code's port forwarding when connected remotely).
Keys: Left/Right = previous/next scene, F = toggle full frame / tray crop.
"""
import argparse
import functools
import glob
import html
import http.server
import json
import os
import struct
import sys
import urllib.parse

DEFAULT_ROOT = "/media/ennovatex/Extreme SSD/Samsung_dataset"
CAMS = (1, 2, 3)


def png_size(path):
    """(width, height) from a PNG header, without PIL."""
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    return struct.unpack(">II", head[16:24])


def raw_image_for(root, scene, cam, sources):
    """(path, roi_xyxy or None, note) of the raw photo a prediction was made from."""
    rec = sources.get(f"cam{cam}_000")
    if rec and os.path.exists(rec["rgb"]):
        return rec["rgb"], rec.get("roi_xyxy"), f"frame {rec.get('frame_index', 0)}"
    # No sources.json entry: the pipeline uses frame index 0 = first image by name.
    imgs = sorted(glob.glob(os.path.join(root, scene, f"camera_{cam}", "images", "*.png")))
    if imgs:
        return imgs[0], None, "frame 0 (no sources.json: assumed, no tray crop)"
    return None, None, "no raw image"


def collect(root, pred_dir, frames_dir, kind):
    scenes = sorted(d for d in os.listdir(pred_dir) if os.path.isdir(os.path.join(pred_dir, d)))
    slides = []
    for scene in scenes:
        src_file = os.path.join(frames_dir, scene, "sources.json")
        sources = json.load(open(src_file)) if os.path.exists(src_file) else {}
        cams = []
        for c in CAMS:
            preds = sorted(glob.glob(os.path.join(pred_dir, scene, f"cam{c}", f"*_{kind}.png")))
            raw, roi, note = raw_image_for(root, scene, c, sources)
            cam = dict(cam=c, pred=preds[0] if preds else None, raw=raw, roi=roi, note=note,
                       pred_name=os.path.basename(preds[0]) if preds else None,
                       raw_name=os.path.basename(raw) if raw else None)
            if raw:
                cam["raw_wh"] = png_size(raw)
            cams.append(cam)
        slides.append(dict(scene=scene, cams=cams, n_pred=sum(c["pred"] is not None for c in cams)))
    return slides


def to_url(path, root):
    rel = os.path.relpath(path, root)
    if rel.startswith(".."):
        raise SystemExit(f"{path} is outside --root {root}; the page can only link files under it")
    return "data/" + urllib.parse.quote(rel)


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Samsung_dataset: part + material predictions</title>
<style>
  :root { --ink:#1f1f1f; --ink2:#6b6b6b; --line:#dcdcdc; --bg:#fafafa; --card:#fff; --accent:#257de0; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--ink); background:var(--bg); }
  header { position:sticky; top:0; z-index:2; background:var(--card); border-bottom:1px solid var(--line);
           padding:10px 18px; display:flex; flex-wrap:wrap; gap:14px; align-items:center; }
  h1 { font-size:16px; margin:0 8px 0 0; font-weight:600; }
  #scene { font-size:20px; font-weight:700; min-width:120px; }
  #slider { flex:1; min-width:220px; accent-color:var(--accent); }
  button { font:inherit; padding:5px 12px; border:1px solid var(--line); border-radius:6px; background:var(--card); cursor:pointer; }
  button:hover { border-color:var(--accent); }
  label { color:var(--ink2); user-select:none; cursor:pointer; }
  .meta { color:var(--ink2); font-size:13px; }
  main { padding:14px 18px 30px; }
  .grid { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:14px; }
  .cell { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px; }
  .cell h3 { margin:0 0 6px; font-size:13px; font-weight:600; }
  .cell .meta { margin-top:4px; word-break:break-all; }
  .rowlabel { grid-column:1 / -1; font-weight:600; margin:6px 0 -4px; color:var(--ink2); font-size:12px;
              text-transform:uppercase; letter-spacing:.04em; }
  .crop { position:relative; overflow:hidden; width:100%; background:#000; border-radius:4px; }
  .crop img { position:absolute; left:0; top:0; display:block; }
  img.pred { width:100%; display:block; border-radius:4px; cursor:zoom-in; }
  .missing { display:flex; align-items:center; justify-content:center; aspect-ratio:16/10; border-radius:4px;
             background:repeating-linear-gradient(45deg,#f0f0f0 0 10px,#e6e6e6 10px 20px); color:var(--ink2); }
</style></head><body>
<header>
  <h1>Samsung_dataset part + material</h1>
  <button id="prev" title="Left arrow">&larr; Prev</button>
  <span id="scene"></span>
  <button id="next" title="Right arrow">Next &rarr;</button>
  <input id="slider" type="range" min="0" step="1">
  <span id="pos" class="meta"></span>
  <label><input id="full" type="checkbox"> raw: full frame (F)</label>
</header>
<main><div class="grid" id="grid"></div>
<p class="meta">Top: raw camera photo from Samsung_dataset (the file each prediction was made from), cropped to the
tray region the pipeline used. Bottom: <code>*_KIND.png</code>. Click an image to open it at full size.
Generated by viz_samsung_viewer.py; rerun it to pick up new predictions.</p></main>
<script>
const SLIDES = DATA;
const grid = document.getElementById("grid"), slider = document.getElementById("slider");
const full = document.getElementById("full");
slider.max = SLIDES.length - 1;
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

function rawCell(c) {
  if (!c.raw) return `<div class="missing">no raw image</div>`;
  const [W, H] = c.raw_wh;
  if (full.checked || !c.roi)
    return `<a href="${c.raw}" target="_blank"><img class="pred" src="${c.raw}" alt="raw cam ${c.cam}"></a>`;
  const [x0, y0, x1, y1] = c.roi, w = x1 - x0, h = y1 - y0;
  // crop window = ROI: container has the ROI's aspect; the image is scaled so the ROI fills it
  return `<a href="${c.raw}" target="_blank"><div class="crop" style="aspect-ratio:${w}/${h}">
    <img src="${c.raw}" alt="raw cam ${c.cam}" style="width:${100 * W / w}%;
         transform:translate(${-100 * x0 / W}%, ${-100 * y0 / H}%)"></div></a>`;
}

function show(i) {
  i = Math.max(0, Math.min(SLIDES.length - 1, i));
  slider.value = i;
  const s = SLIDES[i];
  document.getElementById("scene").textContent = s.scene;
  document.getElementById("pos").textContent = `${i + 1} / ${SLIDES.length}  ·  ${s.n_pred}/3 cams predicted`;
  let h = `<div class="rowlabel">Raw image (ground truth)</div>`;
  for (const c of s.cams) h += `<div class="cell"><h3>cam ${c.cam}</h3>${rawCell(c)}
      <div class="meta">${esc(c.raw_name || "")} · ${esc(c.note)}</div></div>`;
  h += `<div class="rowlabel">Prediction (part + material)</div>`;
  for (const c of s.cams) h += `<div class="cell"><h3>cam ${c.cam}</h3>` + (c.pred
      ? `<a href="${c.pred}" target="_blank"><img class="pred" src="${c.pred}" alt="prediction cam ${c.cam}"></a>
         <div class="meta">${esc(c.pred_name)}</div>`
      : `<div class="missing">no prediction for this camera</div>`) + `</div>`;
  grid.innerHTML = h;
  history.replaceState(null, "", "#" + s.scene);
}

slider.oninput = () => show(+slider.value);
document.getElementById("prev").onclick = () => show(+slider.value - 1);
document.getElementById("next").onclick = () => show(+slider.value + 1);
full.onchange = () => show(+slider.value);
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" && e.target.type !== "checkbox" && e.target !== slider) return;
  if (e.key === "ArrowLeft") { show(+slider.value - 1); e.preventDefault(); }
  if (e.key === "ArrowRight") { show(+slider.value + 1); e.preventDefault(); }
  if (e.key === "f" || e.key === "F") { full.checked = !full.checked; show(+slider.value); }
});
const start = SLIDES.findIndex(s => "#" + s.scene === location.hash);
show(start >= 0 ? start : 0);
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="Samsung_dataset root")
    ap.add_argument("--pred-dir", help="default: <root>/annotations_predicted/final")
    ap.add_argument("--frames-dir", help="default: <root>/annotations_predicted/frames")
    ap.add_argument("--kind", default="part_material_full",
                    help="prediction image suffix: part_material_full (default) or part_material")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "results", "samsung_viewer"))
    ap.add_argument("--serve", action="store_true", help="serve the page on 127.0.0.1 after building it")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    pred_dir = args.pred_dir or os.path.join(root, "annotations_predicted", "final")
    frames_dir = args.frames_dir or os.path.join(root, "annotations_predicted", "frames")
    if not os.path.isdir(pred_dir):
        sys.exit(f"no prediction folder {pred_dir} (is the SSD mounted?)")

    slides = collect(root, pred_dir, frames_dir, args.kind)
    for s in slides:
        for c in s["cams"]:
            for k in ("pred", "raw"):
                if c[k]:
                    c[k] = to_url(c[k], root)

    os.makedirs(args.out, exist_ok=True)
    link = os.path.join(args.out, "data")
    if os.path.islink(link) and os.readlink(link) != root:
        os.remove(link)
    if not os.path.lexists(link):
        os.symlink(root, link)
    page = (PAGE.replace("KIND", html.escape(args.kind))         # before DATA: paths stay untouched
                .replace("const SLIDES = DATA;", "const SLIDES = " + json.dumps(slides).replace("</", "<\\/") + ";"))
    out_html = os.path.join(args.out, "index.html")
    with open(out_html, "w") as f:
        f.write(page)

    missing = [f"{s['scene']} ({s['n_pred']}/3)" for s in slides if s["n_pred"] < 3]
    print(f"{len(slides)} scenes -> {out_html}")
    if missing:
        print("scenes with missing camera predictions:", ", ".join(missing))

    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=args.out)
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as srv:
            print(f"serving on http://127.0.0.1:{args.port}/  (Ctrl+C to stop)", flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
    else:
        print(f"open file://{urllib.parse.quote(out_html)}   or rerun with --serve")


if __name__ == "__main__":
    main()
