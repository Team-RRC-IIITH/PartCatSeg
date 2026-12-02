"""Visualise a trained HOPS model on Pascal-Part (VOC) val records, next to the ground truth.

usage: source ./pixi_setup.sh && .pixi/envs/default/bin/python viz_hops_voc.py \
           [--weights output/hops_voc/model_final.pth] [--n 8] [--out results/hops_voc_viz]

One PNG per record (image | GT parts | HOPS on the whole image | HOPS inside the GT parts), plus a
contact sheet `overview.png`. Records are one per object instance; one per object class is picked
(distinct images), in val order.

The two HOPS panels are what the evaluator scores: `sem_seg_all` argmax (parts of every predicted
object, last channel = background) on the whole image (`pred_without_gt`), and the same map kept only
on pixels that carry a GT part label (`pred_with_gt`). Neither is PartCATSeg's object-conditioned map.
"""
import argparse
import copy
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from detectron2.checkpoint import DetectionCheckpointer  # noqa: E402
from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import DatasetCatalog, MetadataCatalog  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402

from baselines import add_mask_former_config  # noqa: E402
import train_net  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/zero_shot/hops_voc.yaml")
p.add_argument("--weights", default="output/hops_voc/model_final.pth")
p.add_argument("--n", type=int, default=8, help="number of records (one per object class)")
p.add_argument("--out", default="results/hops_voc_viz")
p.add_argument("--alpha", type=float, default=0.6)
a = p.parse_args()

cfg = get_cfg()
add_deeplab_config(cfg)
add_mask_former_config(cfg)
cfg.set_new_allowed(True)
cfg.PROGRESS_BAR = False
cfg.merge_from_file(a.config)
cfg.merge_from_list(["MODEL.WEIGHTS", a.weights, "TEST.VISUALIZE", False, "OUTPUT_DIR", ".tmp/hops_viz"])
cfg.freeze()

model = train_net.Trainer.build_model(cfg)
DetectionCheckpointer(model).load(a.weights)
model.eval()

name = cfg.DATASETS.TEST[0]
meta = MetadataCatalog.get(name)
part_names = list(meta.stuff_classes)
obj_names = model.sem_seg_head.predictor.test_obj_classes
mapper = train_net.Trainer.build_mapper(cfg, False)

# one record per object class, distinct images, in val order
recs, seen_cls, seen_img = [], set(), set()
for r in DatasetCatalog.get(name):
    m = mapper(copy.deepcopy(r))
    if m is None or len(m["instances"]) == 0:
        continue
    c = int(m["instances"].gt_classes[0])
    if c in seen_cls or r["file_name"] in seen_img:
        continue
    seen_cls.add(c)
    seen_img.add(r["file_name"])
    recs.append(m)
    if len(recs) >= a.n:
        break

rng = np.random.RandomState(3)
PALETTE = (rng.rand(len(part_names) + 1, 3) * 0.75 + 0.2)
NONE = len(part_names)  # background / unlabelled


def overlay(img, lab, alpha):
    out = img.astype(np.float32) / 255.0
    m = lab != NONE
    out[m] = (1 - alpha) * out[m] + alpha * PALETTE[lab[m]]
    return out


os.makedirs(a.out, exist_ok=True)
rows = []
for m in recs:
    with torch.no_grad():
        res = model([m])[0]
    logits = res["sem_seg_all"]  # (C+1, H, W), last channel = background
    assert logits.shape[0] == len(part_names) + 1, (logits.shape, len(part_names))
    H, W = logits.shape[-2:]
    pred = logits.argmax(0).numpy()

    gt = np.full((H, W), NONE, dtype=np.int64)
    pi = m["obj_part_instances"]
    if len(pi) > 0:
        gm = pi.gt_masks; gm = getattr(gm, "tensor", gm)
        masks = F.interpolate(gm[None].float(), size=(H, W), mode="nearest")[0].bool().numpy()
        for k, c in enumerate(pi.gt_classes.tolist()):
            gt[masks[k]] = c
    pred_in = np.where(gt != NONE, pred, NONE)

    img = np.array(Image.open(m["file_name"]).convert("RGB").resize((W, H), Image.BILINEAR))
    obj = obj_names[int(m["instances"].gt_classes[0])]
    stem = os.path.splitext(os.path.basename(m["file_name"]))[0]
    valid = gt != NONE
    acc = float((pred_in[valid] == gt[valid]).mean()) if valid.any() else float("nan")
    rows.append((stem, obj, img, gt, pred, pred_in, acc))

    present = sorted(set(np.unique(gt)) | set(np.unique(pred_in)) | set(np.unique(pred)) - {NONE})
    present = [c for c in present if c != NONE]
    fig, ax = plt.subplots(1, 4, figsize=(20, 5.6))
    panels = [(img / 255.0, "image"), (overlay(img, gt, a.alpha), f"GT parts ({obj})"),
              (overlay(img, pred, a.alpha), "HOPS, whole image (no GT)"),
              (overlay(img, pred_in, a.alpha), f"HOPS inside GT parts  (pixel acc {acc:.0%})")]
    for x, (im, t) in zip(ax, panels):
        x.imshow(im)
        x.set_title(t, fontsize=13)
        x.axis("off")
    fig.legend(handles=[Patch(color=PALETTE[c], label=part_names[c]) for c in present],
               loc="lower center", ncol=min(6, max(1, len(present))), fontsize=11, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.04 + 0.045 * int(np.ceil(len(present) / 6)),
                        wspace=0.03)
    path = os.path.join(a.out, f"{stem}_{obj.replace(' ', '_')}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"{path}  object={obj}  pixel_acc_in_gt={acc:.3f}")

# contact sheet: GT vs HOPS-inside-GT, one row per record
fig, ax = plt.subplots(len(rows), 3, figsize=(13, 3.6 * len(rows)))
ax = np.atleast_2d(ax)
for i, (stem, obj, img, gt, pred, pred_in, acc) in enumerate(rows):
    for j, (im, t) in enumerate([(img / 255.0, f"{stem}  ({obj})"), (overlay(img, gt, a.alpha), "GT parts"),
                                 (overlay(img, pred, a.alpha), f"HOPS (acc in GT {acc:.0%})")]):
        ax[i, j].imshow(im)
        ax[i, j].set_title(t, fontsize=11)
        ax[i, j].axis("off")
fig.tight_layout()
fig.savefig(os.path.join(a.out, "overview.png"), dpi=90)
print("wrote", os.path.join(a.out, "overview.png"))
