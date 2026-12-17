#!/usr/bin/env python
"""Learned material -> object fusion (variant A): does a classifier on [object scores, material
scores] beat the object scores alone on GraspClutter6D?

Follow-up to check_material_object.py, whose hand-set fusion (log obj + lambda * material
log-likelihood) never helped. Here the fusion is learned, so it can use material only where it
separates classes (box vs mug, can vs box, spoon vs bowl) and ignore it elsewhere.

Stage 1 (GPU, cached in <out>/paco_vectors.npz): object (38) + material (52) score vectors, mean
  inside the region, for up to --per-class object regions per class from PACO tabletop **val + test**.
  Not train: the object head was trained there, so its scores on train are over-confident and would
  teach the fusion to trust them more than it should on unseen images.
Stage 2 (CPU): multinomial logistic regression, C chosen by image-grouped 5-fold CV on PACO,
  balanced class weights. Three classifiers are compared:
    raw        argmax of the model's object scores (what infer_image.py does)
    obj-only   LR on log object scores -> the fair baseline: any gain of 'fused' over it is
               material's, not a recalibration of the object scores
    fused      LR on [log object scores, log material scores]
  Scored on PACO (CV) and on the GC6D masks in <out>/vectors.npz from check_material_object.py.
  GC6D is never used for fitting or for choosing C.

    source ./pixi_setup.sh
    pixi run python check_material_object_fusion.py                  # needs results/material_object_check/vectors.npz
    pixi run python check_material_object_fusion.py --analyse-only
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from check_material_object import PACO_ROOT, REPO, mask_vectors, paco_samples

CS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def compute_paco(args, out_npz):
    import torch
    from PIL import Image
    from infer_image import load_model

    if not torch.cuda.is_available():
        sys.exit("needs a GPU")
    cfg, model = load_model("paco_material", args.weights, config=args.config)
    obj_names = list(model.sem_seg_head.predictor.test_obj_in_part_classes)
    paco_names = json.loads((Path(PACO_ROOT) / "classes.json").read_text())["OBJ_CLASS_NAMES"]
    paco_to_model = {i: obj_names.index(n) for i, n in enumerate(paco_names) if n in obj_names}

    per_class = paco_samples(args.splits, args.per_class, paco_names, args.seed)
    total = sum(min(len(v), args.per_class) for c, v in enumerate(per_class) if c in paco_to_model)
    print(f"PACO {'+'.join(args.splits)}: up to {args.per_class} regions per class, ~{total} crops")
    objs, mats, cls, groups = [], [], [], []
    done = 0
    for c, items in enumerate(per_class):
        if c not in paco_to_model:
            continue
        kept = 0
        for img_path, obj_path, _ in items:
            if kept == args.per_class:
                break
            mask = np.asarray(Image.open(obj_path)) == c
            if mask.sum() < args.min_mask_area:
                continue
            image = np.asarray(Image.open(img_path).convert("RGB"))
            o, m = mask_vectors(cfg, model, image, mask, args.crop_size, args.crop_margin)
            objs.append(o)
            mats.append(m)
            cls.append(paco_to_model[c])
            groups.append(img_path)
            kept += 1
            done += 1
            if done % 100 == 0:
                print(f"  {done}/~{total}", flush=True)
                torch.cuda.empty_cache()
    np.savez_compressed(out_npz, obj=np.array(objs), mat=np.array(mats), cls=np.array(cls),
                        groups=np.array(groups), obj_names=np.array(obj_names),
                        checkpoint=str(cfg.MODEL.WEIGHTS), args=json.dumps(vars(args)))
    print(f"saved {out_npz}")


def features(obj, mat, kind):
    lo = np.log(np.clip(obj, 1e-6, None))
    return lo if kind == "obj-only" else np.concatenate([lo, np.log(np.clip(mat, 1e-6, None))], 1)


def analyse(paco_npz, gc6d_npz, out_dir):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    p = np.load(paco_npz, allow_pickle=True)
    g = np.load(gc6d_npz, allow_pickle=True)
    obj_names = list(p["obj_names"])
    if list(g["obj_names"]) != obj_names:
        sys.exit("object order of the two caches differs")
    y, groups = p["cls"].astype(int), p["groups"]
    meta = g["gc6d_meta"]
    gy = np.array([int(m[4]) for m in meta])
    gscene = np.array([m[0] for m in meta])
    gobj = np.array([f"{m[0]}/{m[3]}" for m in meta])
    gfirst = np.array([int(m[1]) for m in meta]) == min(int(m[1]) for m in meta)

    lines = []
    say = lines.append
    say(f"checkpoint: {p['checkpoint']}")
    counts = np.bincount(y, minlength=len(obj_names))
    say(f"PACO fit set: {len(y)} regions from {len(set(groups))} images; "
        f"classes with < 10 regions: {[f'{obj_names[c]} {counts[c]}' for c in np.argsort(counts) if counts[c] < 10]}")
    say(f"GC6D test set: {len(gy)} masks, {len(set(gobj))} distinct objects")

    def model(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))

    cv = GroupKFold(n_splits=5)
    results, preds = {}, {}
    say("\nC chosen by image-grouped 5-fold CV on PACO (balanced accuracy):")
    for kind in ["obj-only", "fused"]:
        X = features(p["obj"], p["mat"], kind)
        scores = {}
        for C in CS:
            oof = np.empty_like(y)
            for tr, te in cv.split(X, y, groups):
                oof[te] = model(C).fit(X[tr], y[tr]).predict(X[te])
            scores[C] = (np.mean([(oof[y == c] == c).mean() for c in np.unique(y)]), (oof == y).mean())
        best = max(CS, key=lambda C: (round(scores[C][0], 4), -C))
        say(f"  {kind:<9} " + "  ".join(f"C={C}: {scores[C][0]:.3f}" for C in CS) + f"   -> C={best}")
        clf = model(best).fit(X, y)
        preds[kind] = clf.predict(features(g["gc6d_obj"], g["gc6d_mat"], kind))
        results[kind] = scores[best]
    raw_paco = p["obj"].argmax(1)
    results["raw"] = (np.mean([(raw_paco[y == c] == c).mean() for c in np.unique(y)]), (raw_paco == y).mean())
    preds["raw"] = g["gc6d_obj"].argmax(1)

    def acc(pred, sel):
        return (pred[sel] == gy[sel]).mean()

    def per_object(pred):
        return np.mean([acc(pred, gobj == o) for o in sorted(set(gobj))])

    say("\naccuracy                PACO (CV)            GC6D")
    say(f"  {'':<9} {'balanced':>9} {'overall':>8}   {'all':>6} {'frame 1':>8} {'per-object':>11} "
        + " ".join(f"{s:>7}" for s in sorted(set(gscene))))
    everything = np.ones_like(gy, dtype=bool)
    for kind in ["raw", "obj-only", "fused"]:
        bal, ov = results[kind]
        pr = preds[kind]
        say(f"  {kind:<9} {bal:9.3f} {ov:8.3f}   {acc(pr, everything):6.3f} {acc(pr, gfirst):8.3f} "
            f"{per_object(pr):11.3f} " + " ".join(f"{acc(pr, gscene == s):7.3f}" for s in sorted(set(gscene))))

    say("\nper distinct GC6D object (accuracy over its views): raw / obj-only / fused")
    for o in sorted(set(gobj)):
        sel = gobj == o
        say(f"  {o:<10} {obj_names[gy[sel][0]]:<8} n={sel.sum():<3} "
            + " / ".join(f"{acc(preds[k], sel):.2f}" for k in ["raw", "obj-only", "fused"])
            + "   fused picks: " + ", ".join(f"{obj_names[c]} {n}" for c, n in
                                             zip(*np.unique(preds['fused'][sel], return_counts=True))))

    say("\nGC6D masks whose outcome differs between obj-only and fused:")
    fixed = (preds["fused"] == gy) & (preds["obj-only"] != gy)
    broken = (preds["fused"] != gy) & (preds["obj-only"] == gy)
    say(f"  fixed by material {fixed.sum()}, broken by material {broken.sum()}")
    pairs = defaultdict(int)
    for i in np.nonzero(fixed | broken)[0]:
        pairs[("fixed" if fixed[i] else "broken", obj_names[gy[i]], obj_names[preds["obj-only"][i]],
               obj_names[preds["fused"][i]])] += 1
    for (what, t, a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        say(f"  {what:<6} true {t:<8} obj-only {a:<14} fused {b:<14} x{n}")
    say("\nViews of one object are not independent; 'per-object' averages each object's views first.")

    text = "\n".join(lines)
    (out_dir / "fusion_summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nwritten {out_dir / 'fusion_summary.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--weights")
    ap.add_argument("--config")
    ap.add_argument("--crop-size", type=int, default=384)
    ap.add_argument("--crop-margin", type=float, default=0.15)
    ap.add_argument("--min-mask-area", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "results" / "material_object_check"))
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    gc6d = out / "vectors.npz"
    if not gc6d.exists():
        sys.exit(f"{gc6d} not found: run check_material_object.py first")
    paco = out / "paco_vectors.npz"
    if not args.analyse_only:
        compute_paco(args, paco)
    elif not paco.exists():
        sys.exit(f"{paco} not found: run without --analyse-only first")
    analyse(paco, gc6d, out)


if __name__ == "__main__":
    main()
