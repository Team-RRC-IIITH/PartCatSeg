#!/usr/bin/env bash
# PartMaterialCATSeg on Samsung_dataset: the first (non-black) frame of each camera of each scene,
# cropped to the objects on the table, SAM 3 object masks, part + material prediction, and ID-tagged
# figures (O# objects, P# parts, M# materials). See results/samsung_part_material/README.md.
#
#   bash run_samsung_part_material.sh                       # all scenes -> results/samsung_part_material
#   SCENES="scene001 scene026" OUT=results/samsung_test bash run_samsung_part_material.sh
#   FRAME=3 OUT=results/samsung_frame3 bash run_samsung_part_material.sh   # another frame index
#   bash run_samsung_part_material.sh --serve               # ... then serve the figures over http
#   bash run_samsung_part_material.sh --serve-only          # only serve existing figures (PORT=8766)
#
# --serve binds 127.0.0.1:$PORT; from a remote VS Code session, forward that port (Ports tab) and open
# http://localhost:$PORT/ . Ctrl-C stops the server.
#
# Steps whose outputs already exist are skipped, so a rerun only redoes what is missing; delete a
# step's folder (or the whole OUT) to redo it. Only OUT is written; the dataset is read-only.
# GPU: SAM 3 (~4 GB) and PartMaterialCATSeg (~5 GB) run one after the other, never together.
set -euo pipefail
cd "$(dirname "$0")"
REPO=$PWD

DATA=${DATA:-"/media/ennovatex/Extreme SSD/Samsung_dataset"}
OUT=${OUT:-results/samsung_part_material}
FRAME=${FRAME:-0}                       # frame index per camera (sorted by name); black frames skip ahead
CAMS=${CAMS:-"1 2 3"}
SCENES=${SCENES:-$(cd "$DATA" && ls -d scene* | sort)}
WEIGHTS=${WEIGHTS:-output/partmaterialcatseg_paco_dms/model_final.pth}

PORT=${PORT:-8766}
MODE=${1:-}
case "$MODE" in ""|--serve|--serve-only) ;; *) echo "usage: $0 [--serve | --serve-only]"; exit 2;; esac

source ./pixi_setup.sh >/dev/null       # TMPDIR + caches on /scratch2, never on the full /
PY=$REPO/.pixi/envs/default/bin/python
SOM_PY=/scratch2/ennovatex.Soumo/SegObjectMaterial/.pixi/envs/default/bin/python   # has SAM 3
sam3() {  # SAM 3 needs transformers 5: SegObjectMaterial's env, offline, cached weights
  env -u PYTHONPATH HF_HOME=/scratch2/ennovatex.Soumo/.cache/huggingface HF_HUB_OFFLINE=1 \
      "$SOM_PY" export_sam3_masks.py "$@"
}
serve() {
  [ -f "$OUT/figures/index.html" ] || { echo "no $OUT/figures/index.html yet: run without --serve-only first"; exit 1; }
  echo "serving $OUT/figures on http://127.0.0.1:$PORT/  (Ctrl-C to stop)"
  exec "$PY" -m http.server "$PORT" --bind 127.0.0.1 --directory "$OUT/figures"
}
[ "$MODE" = --serve-only ] && serve

mkdir -p "$OUT"
echo "data:   $DATA"; echo "out:    $OUT"; echo "scenes: $(echo $SCENES | wc -w), cams: $CAMS, frame: $FRAME"

# 1. inputs/<scene>_cam<c>.png -> the chosen frame (first one from index FRAME that is not black)
if [ ! -f "$OUT/inputs/SOURCES.txt" ]; then
  echo "== 1/6 inputs"
  mkdir -p "$OUT/inputs"
  "$PY" - "$DATA" "$OUT/inputs" "$FRAME" "$CAMS" $SCENES <<'EOF'
import sys
from pathlib import Path
import numpy as np
from PIL import Image
data, out, frame, cams, scenes = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(), sys.argv[5:]
lines = []
for s in scenes:
    for c in cams:
        imgs = sorted((data / s / f"camera_{c}" / "images").glob("*.png"))
        pick = next((i for i in range(frame, len(imgs)) if np.asarray(Image.open(imgs[i])).mean() > 5), None)
        if pick is None:
            print(f"  {s} cam{c}: no usable frame, skipped"); continue
        (out / f"{s}_cam{c}.png").symlink_to(imgs[pick])
        note = "" if pick == frame else f"   (frame index {pick}: frame {frame} is black)"
        lines.append(f"{s}_cam{c} {imgs[pick].name}{note}")
        if note: print(f"  {s} cam{c}:{note}")
(out / "SOURCES.txt").write_text("\n".join(lines) + "\n")
print(f"  {len(lines)} images")
EOF
fi
INPUTS=("$OUT"/inputs/*.png)

# 2. stage 1 on the full frame: table, items, tray
if [ ! -d "$OUT/stage1/item" ]; then
  echo "== 2/6 SAM 3 table / item / tray on ${#INPUTS[@]} full frames"
  sam3 "${INPUTS[@]}" --out "$OUT/stage1/table" --prompt table --max-area-frac 0.95 --min-area 20000 > "$OUT/stage1_table.log" 2>&1
  sam3 "${INPUTS[@]}" --out "$OUT/tray_masks"   --prompt tray  --max-area-frac 0.9  --min-area 20000 > "$OUT/tray_masks.log" 2>&1
  sam3 "${INPUTS[@]}" --out "$OUT/stage1/item"  --prompt item  --max-area-frac 0.10 --min-area 300   > "$OUT/stage1_item.log" 2>&1
fi

# 3. crop to the objects on the table, upscaled 2x
if [ ! -f "$OUT/crops/roi.json" ]; then
  echo "== 3/6 crops"
  "$PY" samsung_roi.py "$OUT" > "$OUT/roi.log"
  echo "  $(wc -l < "$OUT/roi.log") crops"
fi

# 4. stage 2: SAM 3 item masks on the crops, then drop tray rims
if [ ! -d "$OUT/sam3_masks" ]; then
  echo "== 4/6 SAM 3 item on crops"
  sam3 "$OUT"/crops/*.png --out "$OUT/sam3_masks_raw" --prompt item --max-area-frac 0.35 --min-area 1500 > "$OUT/stage2_item.log" 2>&1
  "$PY" - "$OUT" <<'EOF'
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
R = Path(sys.argv[1]); out = R / "sam3_masks"; out.mkdir(); dropped = []
for p in sorted((R / "sam3_masks_raw").glob("*.png")):
    m = np.asarray(Image.open(p)) > 127; H, W = m.shape; ys, xs = np.nonzero(m)
    fill = m.sum() / ((xs.ptp() + 1) * (ys.ptp() + 1))
    if xs.ptp() / W > 0.6 and ys.ptp() / H > 0.6 and fill < 0.45:   # tray rim: huge box, mostly empty
        dropped.append(p.name); continue
    os.symlink(f"../sam3_masks_raw/{p.name}", out / p.name)
(R / "sam3_masks_dropped_as_tray.json").write_text(json.dumps(dropped, indent=1))
print(f"  {len(list(out.glob('*.png')))} object masks kept, {len(dropped)} tray rims dropped")
EOF
fi

# 5. PartMaterialCATSeg, one forward per object mask
if [ "$(ls "$OUT"/pred/*_sam3_masks.json 2>/dev/null | wc -l)" -lt "$(ls "$OUT"/crops/*.png | wc -l)" ]; then
  echo "== 5/6 PartMaterialCATSeg ($WEIGHTS)"
  pixi run python -u infer_part_material.py "$OUT/crops" --masks-dir "$OUT/sam3_masks" \
      --output-dir "$OUT/pred" --weights "$WEIGHTS" > "$OUT/infer.log" 2>&1
  tail -1 "$OUT/infer.log"
fi

# 6. figures with O# / P# / M# tags + legend, and figures/index.html (always redrawn; CPU only)
echo "== 6/6 figures"
"$PY" samsung_render_labels.py "$OUT/pred" --out "$OUT/figures" > "$OUT/render.log"
awk '{o+=$2; p+=$4; m+=$7} END {print "  " NR " figures: " o " objects, " p " part regions, " m " material regions"}' "$OUT/render.log"
echo "open $OUT/figures/index.html"
[ "$MODE" = --serve ] && serve
exit 0
