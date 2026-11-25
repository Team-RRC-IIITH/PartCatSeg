# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

PartCATSeg (CVPR 2025): open-vocabulary **part** segmentation built on CAT-Seg's cost-aggregation
design, as a Detectron2 project. Upstream: `github.com/kaist-cvml/part-catseg`.

## Commands

There is no build step, linter, or test suite for the project code (`open_clip/tests` belongs to the
vendored library). Everything runs through the one entry point, `train_net.py`, a Detectron2
`DefaultTrainer` launcher. Run it from the repo root: dataset roots and weight paths in the configs are
relative.

```sh
# train
python train_net.py --num-gpus 4 --config-file configs/zero_shot/partcatseg_voc.yaml

# evaluate a checkpoint
python train_net.py --num-gpus 4 --config-file configs/zero_shot/partcatseg_voc.yaml \
    --eval-only MODEL.WEIGHTS ./weights/partcatseg_voc.pth

# any config key can be overridden as trailing KEY VALUE pairs, e.g. a quick 1-GPU smoke run
python train_net.py --num-gpus 1 --config-file configs/zero_shot/partcatseg_voc.yaml \
    SOLVER.IMS_PER_BATCH 1 SOLVER.MAX_ITER 10 OUTPUT_DIR output/smoke
```

Configs: `configs/zero_shot/{partcatseg,catseg}_{voc,ade,partimagenet,partimagenet_ood}.yaml`, which
inherit from `configs/base_{partcatseg,catseg}_config.yaml` through `_BASE_`. `setup()` calls
`cfg.set_new_allowed(True)`, so **a mistyped config key is silently accepted, not rejected**.

Dataset preprocessing (one-off, see README for downloads):
`baselines/data/datasets/mask_cls_collect.py` (PascalPart116 label counts) and
`datasets/partimagenet_preprocess.py` (needs `datasets/LOC_synset_mapping.txt`).

## Required files on disk

- `pretrain_weights/model_final_base.pth` (CAT-Seg weights). Every PartCATSeg config sets it as
  `MODEL.WEIGHTS`, and `DINOv2Backbone.__init__` also reads it directly to pull the `backbone.dinov2.*`
  tensors.
- Datasets under `datasets/` (`PascalPart116`, `ADE20KPart234`, `PartImageNet`, `PartImageNet_OOD`).
  The root can be overridden with `$DETECTRON2_DATASETS`.
- Internet access on first run: the DINOv2 backbone is fetched with
  `torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`, and the CLIP ViT-B/16 weights are
  downloaded by `baselines/third_party/clip.py`.

## Environment (pixi)

The env is defined in `pixi.toml` / `pixi.lock` and lives in `.pixi/envs/default`.
**Always `source ./pixi_setup.sh` before any `pixi` command.** pixi takes its cache location from
env vars, not from the manifest, and its default `~/.cache/rattler` is on `/`, which is ~100% full
and shared by every user of this server. `[activation.env]` additionally points the runtime caches
(`TORCH_HOME`, `HF_HOME`, `CLIP_CACHE_DIR`, `XDG_CACHE_HOME`, `TMPDIR`) into the project, so
`pixi run` / `pixi shell` never write to `~`.

```sh
source ./pixi_setup.sh && pixi install          # create / sync the env
pixi run python train_net.py --num-gpus 1 --config-file configs/zero_shot/partcatseg_voc.yaml ...
```

Never `pip install` into this env. Add packages with `pixi add` / `pixi add --pypi` so the lock
stays authoritative. torch 2.2.2+cu121 is a **conda** package (pytorch channel), and detectron2 is
compiled against it from a pinned git commit (`no-build-isolation`, using the env's `cuda-nvcc`
12.1; there is no system nvcc). A PyPI torch arriving by any route would break detectron2's
`_C` extension.

Deliberate deviations from the README, each explained in `pixi.toml`:
- Pillow is 9.4 (`<10`), not 9.5.
- `mmcv` is the ops-free version, not `mmcv-full`.
- mmsegmentation is omitted.
- **`open_clip_torch` is not installed.** With it installed, `import open_clip` imports the
  vendored `transformers/` and crashes, so ViT-H/ViT-G CLIP don't work (same as upstream).

`requirements.txt` is stale (it pins torch 1.12.1).

**Run `pixi run fetch-dinov2` once after `pixi install`.** `DINOv2Backbone` loads
`torch.hub.load('facebookresearch/dinov2', ...)` without a pinned version, so it fetches DINOv2's
latest `main`. Since 2025-06-11 that code uses `float | None` (Python >= 3.10) and fails with
`TypeError: unsupported operand type(s) for |`. `fetch_dinov2.py` fills torch.hub's cache dir
(`$TORCH_HOME/hub/facebookresearch_dinov2_main`) with commit `85a2460`, which was `main` when
PartCATSeg was released. torch.hub then reuses that copy ("Using cache found in ...").
**Never pass `force_reload=True`**: it would re-download the incompatible code.

## Single-image inference

`infer_image.py <image or dir> [--models paco|voc|ade] [--weights X.pth] [--vocab ...|--vocab-file F]
[--objects ...] [--min-score ...]` writes `results/<scene>/`. The default model is `paco`
(`output/partcatseg_paco_tabletop/model_final.pth`); `--weights` loads any checkpoint for a single model.
`--vocab`/`--vocab-file` give a zero-shot vocabulary of `"<object>'s <part>"` names. They are
registered as metadata-only and set as `DATASETS.TEST`, which is where the predictor builds its test
text embeddings, so nothing is retrained. Outputs:
- `*_parts.png`: overlay with part names;
- `*_labels.png`: uint16 label map, 65535 = no part;
- `*_parts.json`;
- `*_comparison.png`: the input next to each model's overlay.

It reproduces the inference branch of `PartCATSeg.forward` with one difference: there is **no
ground-truth object conditioning**. The benchmark masks every part channel that doesn't belong to
the GT object and scores only pixels inside the object, so the model never learned to reject
background. On whole images, the background channel (loss weight 0.05) almost never wins and
nearly every pixel gets a part label. Use `--objects` and/or `--min-score` to limit this.
On GC6D scene 000000 it takes ~5 GB of GPU and ~40 s once the weights are cached.

`--obj-masks <png ...>` (one binary mask per object, e.g. GraspClutter6D
`mask_visib/<frame>_*.png`) fixes this. It runs the model once per object: a square crop around the
mask (`--crop-margin` 0.15) resized to 384² (`--crop-size`; the training crop size), conditioned on the
object class with the highest mean object score inside the mask. The object class comes from the
object channels of the part+object head. Only pixels inside a mask are labelled, and `*_objects.png`
shows the predicted object per mask. On GC6D 000000 frame 1 (16 GT masks) it takes ~15 s, and its
boundaries follow the objects, unlike the whole-image mode, which yields ~80×45 px blobs because
CLIP sees the 16:9 image squashed to a 24×24 patch grid. Object classes there are right for the
mugs, cans and most boxes, but wrong for some boxes (book / carton / mug) and are inconsistent
across instances that share an obj_id. Output names carry a mode tag
(`_<mask dir name>`, e.g. `_mask_visib` / `_sam3_masks`, and `_ms<min-score>`) so runs don't overwrite each other.

`run_part_seg.sh` wraps both mask sources: set `MODE` (gt | sam3 | both), `SCENE_DIR`, `FRAME`
(or `IMAGE`), `WEIGHTS` and `EXTRA_ARGS` at the top, then run `bash run_part_seg.sh`.

SAM 3 masks: `export_sam3_masks.py <image>` writes `results/<scene>/sam3_masks/<stem>_sam3_*.png`.
SAM 3 needs transformers 5, so it runs with **SegObjectMaterial's** env, called directly, not via
`pixi run`. That repo's `pixi.toml` still sets `HF_HOME`/`TORCH_HOME` to the old
`/scratch2/soumo_roy/...` path, so `pixi run` would try to re-download the gated weights:
`HF_HOME=/scratch2/ennovatex.Soumo/.cache/huggingface HF_HUB_OFFLINE=1 /scratch2/ennovatex.Soumo/SegObjectMaterial/.pixi/envs/default/bin/python export_sam3_masks.py <img>`.
The script drops this repo from `sys.path` because the vendored `transformers/` would shadow 5.x.
On GC6D 000000 frame 1, prompt `item` returns 16 objects against 16 GT, with near-GT masks. The
per-object classes are about as good as with GT masks but flip on a few objects (pitcher
cup↔bottle, small bottle → cup). Object scores are often 0.06–0.2, so the object choice, not the
masks, is now the weak link.

`--obj-classes <json>` gives the class per mask instead (keys: mask file name, stem, or GC6D
obj_id; `_`-prefixed keys are comments; `null` / unknown names fall back to the model, with a
warning). Output names then carry `_given`, and each record has `object_source` given | predicted.
`datasets/gc6d_obj_classes.json` maps GC6D obj_ids to PACO names for scenes 000000 and 000003. GC6D
has **no object names anywhere** (`models_info.json` is geometry only), so they were named by eye.
`export_sam3_masks.py --prompt pitcher=mug box can bottle` runs one SAM 3 pass per prompt, dedups
overlapping masks (IoU > 0.5, best score wins) and writes `<stem>_sam3_classes.json`.
`run_part_seg.sh` exposes both (`OBJ_CLASSES`, `SAM3_PROMPTS`).
Measured 2026-11-04: on 000000 + 000003 the model's own object choice was wrong for 6 of 27 GT masks.
With the class given, parts look mostly right on both GT and SAM 3 masks.
**So the bottleneck for GC6D is object classification, not part quality.** That is why porting
HOPS (CVPR 2026, a PartCATSeg fork that improves object extent and part under-segmentation, still
evaluated with GT object classes, no released checkpoints) was judged not worth a retrain yet.

Fixed 2026-10-28: the model's logits cover the *padded* input (ImageList pads to a multiple of 32).
`sem_seg_postprocess` crops by input-pixel size on the low-res logit grid, i.e. not at all, so the
padded rows were stretched over the image, shifting predictions by up to ~4 % vertically.
`infer_image.forward` now crops the logits proportionally before upsampling. Upstream's evaluator
has the same issue and was left untouched.

`GraspClutter6D` now lives at `/scratch2/ennovatex.Rath/dataset/GraspClutter6D-2` (another user's
tree: read only).

`baselines/third_party/clip.py:_download` was changed to honour `CLIP_CACHE_DIR`. Its default
(`~/.cache/clip`) is unchanged.

## PACO tabletop dataset (added for GraspClutter6D part segmentation)

The goal is part segmentation of tabletop objects (GraspClutter6D scenes). Neither VOC's nor
ADE's vocabulary covers those objects, so the model is trained on **PACO-LVIS restricted to 39
tabletop objects / 197 object-part classes**. Examples: bottle, box, can, cup, mug, jar, bowl,
plate, knife, scissors, drill.

| stage | location |
|---|---|
| raw annotations | `/scratch2/ennovatex.Soumo/part_datasets/PACO/annotations/paco_lvis_v1_{train,val,test}.json` |
| images | `/scratch2/ennovatex.Soumo/part_datasets/coco/{train,val}2017/` — only the ~57.6k PACO images, fetched by `PACO/download_images.sh` |
| converted | `/scratch2/ennovatex.Soumo/part_datasets/PACO_tabletop/` (by `datasets/paco_tabletop_preprocess.py`) |
| registration | `baselines/data/datasets/register_paco_tabletop.py`; registers nothing if `classes.json` is absent |
| config | `configs/zero_shot/partcatseg_paco_tabletop.yaml` |
| train + test | `bash train_paco.sh [KEY VALUE ...]` (env: `OUT`, `NUM_GPUS`, `FORCE`); resumes, then scores `model_final.pth` on PACO test |

About the images:
- The script fetches them one at a time, 48 in parallel. A single connection to
  `images.cocodataset.org` runs at ~67 KB/s from this server, which would make the 20 GB COCO zips
  a multi-day download.
- The script is resumable: re-run it to fill gaps. All 57,643 present as of 2026-10-28.
- The data root was renamed from `/scratch2/soumo_roy` to `/scratch2/ennovatex.Soumo` (2026-10-28).
  The converter bakes **absolute** paths into `PACO_tabletop/*.json`, so after any move re-run it.

`DETECTRON2_DATASETS` is set to `/scratch2/ennovatex.Soumo/part_datasets` in `pixi.toml`, which the VOC
and ADE configs need too.

The tabletop object list is the `TABLETOP` dict in the converter. Change the list there and
re-run the converter (~30 s, CPU only).

Design decisions:
- **No zero-shot split:** every class is trained on. The evaluator reports `mIoU-base` over all
  classes and skips the `-unbase` metrics.
- Splits are PACO's own. Train on `train`, validate on `val` (`*_val_obj_condition`); `test` is
  the original LVIS val set.
- The object map is **pre-rendered** (`annotations_detectron2_obj/`) rather than drawn by the
  mapper from object polygons. Every part pixel overrides it with its own parent's class.
  Otherwise overlapping objects (a mug inside a bowl) leave mug parts inside the "bowl" region,
  and conditioning on "bowl" supervises and scores mug parts. This was caught by a check and
  fixed.
- Object display names are cleaned for CLIP ("drinking glass", "computer mouse", …). **No object
  name may be a substring of another.** Upstream's object-conditioned inference selects parts
  with `obj_class in class_name`, so "pen" would also admit "pencil" parts; PACO's pen is
  therefore named "ink pen". The converter asserts this.
- Training starts from `weights/partcatseg_ade.pth` (fine-tune). The paper instead starts from
  the CAT-Seg base checkpoint, which is not downloaded here.
- In COCO images the tabletop objects are usually small; parts cover ~6 % of pixels per image.
- **One 4090 cannot hold upstream's batch of 4** (22 GB at iter 0, OOM): upstream runs it as
  4 GPUs x 1 image. The PACO config therefore uses `IMS_PER_BATCH 1` + `SOLVER.ACCUM_STEPS 4`
  (`AccumTrainer` in `train_net.py`), which gives the same effective batch and LR schedule. Measured:
  16.1 GB peak, 1.23 s/step (about 6.8 h for 20k steps), and val eval about 11 min per pass (4.3 GB).

## Parts + materials: PartMaterialCATSeg (added 2026-11-24)

The model is `baselines/partmaterialcatseg.py`, a subclass of `PartCATSeg`; **`partcatseg.py` is not
edited**.

- **Head and predictor.** `PartMaterialCATSegHead` (`heads/part_material_cat_seg_head.py`) builds a
  `PartMaterialCATSegPredictor` (`transformer/part_material_cat_seg_predictor.py`). That predictor
  turns its `Aggregator` into a `PartMaterialAggregator` via `__class__` and adds:
  - `conv_material`;
  - `layers_material`;
  - `material_decoder{1,2}`;
  - `material_head`.
- **Calling the head is unchanged.** It still returns `(part_obj, specific, costs)`, so
  `infer_image.forward` works on the new model. `head.forward_material` gives the material logits.
- **Material initialisation.** `PartMaterialCATSeg.load_state_dict` fills missing material tensors
  from conv1 / layers / decoder1 / decoder2 / head of the *checkpoint being loaded*, not at
  construction. Checkpoints are loaded after `__init__`, so a copy made at construction would copy
  random weights. A smoke run showed no "not found in the checkpoint" warnings.
- **Material vocabulary.** It comes from the `material_classes` metadata of `MODEL.MATERIAL.DATASET`
  (`dms_material_train`). `predictor.set_material_vocab(names)` swaps it at test time.
  `class_embeddings` appends the learned BG embedding when `BG_ON`, and `set_material_vocab` drops it,
  because materials have no background class.
- **Tasks.** Records carry `task`: DMS records are `"material"`, everything else is `"part"`. The
  mapper `obj_part_material_semantic` (`object_part_material_mapper.py`) gives every output all three
  maps, filled with 65535 where absent.
- **Training.** Part records go to `PartCATSeg.forward` unchanged. Material records only run the
  material branch, with BCE on labelled pixels, reported as `loss_material`.
  **Never let a material image into PartCATSeg's loss.** With an all-ignore object map,
  `obj_mask` is all False, so BG_ON sets the background target to 1 everywhere and `obj_loss` is
  computed unmasked, which teaches "everything is background".
- **Evaluation.** A `"material"` record returns `material_seg` (M×H×W sigmoid, padding cropped
  correctly). `MaterialSemSegEvaluator` is chosen by `evaluator_type == "material_sem_seg"` in
  `train_net.build_evaluator`.
- **Dataset order.** `DATASETS.TRAIN[0]` and `TEST[0]` must be the PACO (part) datasets, because
  `init_metadata` parses `"<obj>'s <part>"` from them. DMS metadata has `stuff_classes` = material
  names only for the Visualizer.

DMS data:
- The source is a read-only flat dump in Rath's tree,
  `/scratch2/ennovatex.Rath/dataset/Dense-Material-Segmentation`: 41,396 `images/<id>.jpg` and
  `labels/<id>.png` (uint8 DMS ids), plus `taxonomy.json`. Its split was lost.
- `DMS_material/split_ids.json` restores DMS's original split (22,492 / 9,412 / 9,492). It was fetched
  from the `image_id` column of HF `AllanK24/apple-dms-materials` with
  `Material_Seg_AppleDMS/dataset_helpers/fetch_split_ids.py`, run from a throwaway pyarrow venv in
  `.tmp/pqvenv` (no env here has pyarrow; never pip into pixi).
- One train pair in Rath's dump, `25262`, has its label rotated against the image (image 768×1024,
  label 1024×768). It crashed the first full run at iteration 6467 with detectron2's
  `SizeMismatchError`. The preprocessor now drops any pair whose image and label sizes differ, so
  train holds 22,491. val / val_1k / test have no such pair and were unchanged byte for byte.
- `datasets/dms_material_preprocess.py` writes `$DETECTRON2_DATASETS/DMS_material/`: uint16 labels
  (65535 = ignore), `{train,val,test,val_1k}.json` (images by absolute path into Rath's tree) and
  `classes.json`.
- Classes are DMS's `semantic_labels` (52). No label / I cannot tell / Not on list / Bad polygon /
  Multiple materials are ignored.
- Names are rewritten for CLIP. `", "` means synonyms to `class_embeddings`, which averages them, so
  "Plastic, clear" → "clear plastic", "Wood, tree" → "tree bark", and "/" → ", ".

Measured (smoke run, 2026-11-24):
- 16.0 GB peak, ~0.73 s per optimizer step (4 images).
- PACO 21,126 + DMS 22,491 training images, so roughly a 50/50 mix by plain concatenation.
- The config's `EVAL_PERIOD` is 5000: PACO val takes ~12.5 min per pass (0.47 s/image).
- Detectron2 runs the final evaluation even with `TEST.EVAL_PERIOD 0`.

`ProgressBarHook` (`train_net.py`, main process only) is a tqdm bar over optimizer steps that starts at
the resumed iteration and shows the median of the last 20 losses; `PROGRESS_BAR False` disables it.
Detectron2's 20-iteration log lines still print, so the bar is redrawn below them.

Material prompt templates:
- `MODEL.MATERIAL.PROMPT_TEMPLATES`: `""` (default) = the part templates (ImageNet, 80);
  `"material"` = `baselines/third_party/material_templates.py` (80).
- The count must stay 80, because `conv_material` (80 → 128 channels) is initialised from `conv1`;
  the predictor raises otherwise.
- Ablation config: `partmaterialcatseg_paco_dms_mattmpl.yaml`. `train_partmaterial.sh` takes
  `CFG=`, and `OUT` defaults to `output/<config name>`. `infer_part_material.py --config` loads it.
- The default stayed ImageNet on purpose: runs and checkpoints made before the option existed must
  keep the text embeddings they were trained with.
- `docs/partmaterial/compare_templates.py` scores the raw, untrained cost volume zero-shot on DMS val
  (CPU) for both sets.

Over-fitting checks:
- `ValLossHook` in `train_net.py` (`TEST.VAL_LOSS_PERIOD` > 0) logs `val_<loss>` on a fixed held-out
  set, each loss averaged over its own task's images only.
- The held-out images are mapped once at start-up, so their random crops are frozen.
- `plot_training.py <run dir>` plots train vs held-out losses and the validation mIoU.
- The hook was added 2026-11-24 16:52. The first full run (`output/partmaterialcatseg_paco_dms`,
  started 16:48) predates it, so it has no `val_*` series.
- **Never use `FORCE=1` for a test while a training run may be live.** A smoke test OOM'd next to the
  user's 16.6 GB run, because the GPU only has ~7 GB of headroom then. It only crashed itself, but it
  could equally have been the other way round.

Run: `bash train_partmaterial.sh`, then `pixi run python infer_part_material.py <image dir>`. Both
are documented in the README.

`infer_part_material.py --sam3` (or `--masks-dir DIR`, masks `DIR/<stem>_*.png`) is the per-object
mode, and the one to use on GC6D. It reuses `infer_image.label_map_per_object` for parts, and predicts
materials on the same square crop, keeping only pixels inside the mask (`material_per_object`).
- Whole-image material maps are 96×96 before upsampling, so on a GC6D frame small objects took the
  bin's "opaque plastic".
- SAM 3 runs first in a subprocess with SegObjectMaterial's python, so the two models never share
  the GPU.
- `export_sam3_masks.py` takes several images and uses `Path.absolute()`, not `resolve()`: resolving
  a symlink to `scenes/<id>/rgb/000001.png` gave every scene the stem `000001`, so their masks
  overwrote each other.
- `viz_part_material_report.py` makes the meeting figure from a per-object run (CPU, label PNGs + JSON).
  It needs `part_classes` / `material_colors` in the JSON, which `infer_part_material.py` has written
  since 2026-11-25; rerun inference for older results.

**`/tmp` (this session's scratchpad) is on `/`, which has <1 GB free. Put any large temp files in
`.tmp/`, never the scratchpad.**

## HOPS (AFM + AEM), ported 2026-11-25, not yet trained

Port of HOPS (CVPR 2026, `github.com/TJU-IDVLab/HOPS`, a PartCATSeg fork; read-only clone in
`.tmp/hops_src/repo`, never run code from it). It is the meta-arch `Hops` (`baselines/hops.py`, standalone,
not a PartCATSeg subclass) with:
- head `HopsHead` (`heads/hops_head.py`);
- `transformer/hops_{predictor,model}.py`;
- evaluator `HopsEvaluator` (`evaluation/hops_evaluation.py`, mapped in `train_net.evaluator_classes`);
- configs `configs/base_hops_config.yaml` and `configs/zero_shot/hops_{voc,ade,partimagenet}.yaml`.

`transformer/AFM_module.py` is copied for reference but nothing imports it. HOPS's `baselines/tagclip/`
and top-level `clip/` were not ported: they are never imported, and `tagclip` would need a top-level
`clip` package.
Run: `python train_net.py --num-gpus 1 --config-file configs/zero_shot/hops_voc.yaml` (README "HOPS (AFM + AEM)").
It needs `pretrain_weights/model_final_base.pth` (CAT-Seg base, **not downloaded**:
`wget https://huggingface.co/hamacojr/CAT-Seg/resolve/main/model_final_base.pth -O pretrain_weights/model_final_base.pth`).

Shared files gained opt-in arguments only. With their defaults, outputs are bit-identical to before
(checked with `torch.equal` on CPU, scripts in `.tmp/hops_port/`):
- `third_party/model_vpt.py` (the file `clip.load` builds): `need_weights` returns 12 per-block attention
  maps of shape [B, 577, 577], averaged over heads. `hops_compat` reproduces HOPS's edit, which applies
  the **last block twice** for dense features: `forward_dense`, then the full block. Features differ by
  up to ~2.9 from the default. Only `Hops` passes `hops_compat=True`. `encode_image_with_attn` is new.
- `third_party/model.py`: `need_weights` (unused by `clip.load`).
- `backbone/dinov2_backbone.py`: `forward(images, need_weights=False)`. If True, it also returns the 12
  per-block DINOv2 attention maps of shape [B, 6, 1025, 1025]. They are recomputed by forward hooks
  because HOPS's modified local DINOv2 is not available and the torch.hub cache must not be edited.
  `Hops` asks for them only with `MODEL.HOPS.COMPUTE_AFM_A True`, because the released code never uses
  the fused attention.

HOPS's own `partcatseg.py` is a copy of `hops.py` under the class name PartCATSeg, and it is not even
imported there. **Ours is untouched.**

Released-code oddities, reproduced on purpose and commented at the top of `baselines/hops.py`:
- **AEM is off in training too**: `AEM=1` lands in the `AEM_A` argument.
- `AFM_A` is computed but never used.
- The aggregator layers are not chained, and `layers_part` starts from random init.
- The JSD loss is unused.
- The evaluator scores without GT object conditioning, with background in the mIoU, under the keys
  `pred_with_gt` / `pred_without_gt`, so its numbers are not comparable with PartCATSeg's `oracle_obj`.
- `osi-*` is meaningless on PartImageNet: the part-to-object table falls back to ADE's.

The port's only other changes are `"cuda"` → `"cuda" if available` and `.cuda()` → `.to(self.device)`.
These are identical on a GPU and let the model build on CPU.

Verified on CPU, without weights, using `.tmp/hops_port/build_hops.py` and the PartImageNet config.
- One real training sample: forward + backward, `loss_sem_seg` 1.31. Gradients reach `layers`,
  `layers_part`, the decoder and DINOv2.
- One test image through `HopsEvaluator`.
- Nothing has run on the GPU yet.

**Pre-existing bug, not HOPS-specific: VOC training is broken here.** `datasets/utils.py:19` builds
the object-map path with `sem_seg_file_name.replace('part','obj')`. That replaces every occurrence,
so the data root `part_datasets` also becomes `obj_datasets`, a directory that does not exist.

## Architecture

Registration happens at import time. `train_net.py` imports `baselines`, which registers:
- the meta-architectures `CATSeg`, `PartCATSeg`, `ObjCATSeg` and `ObjPartCATSeg` (`baselines/*.py`);
- the heads (`baselines/modeling/heads/`) and backbones such as `DINOv2Backbone` and the Swin variants;
- every dataset split, through the `register_*.py` modules in `baselines/data/datasets/`.

The config picks components by name: `MODEL.META_ARCHITECTURE`, `MODEL.BACKBONE.NAME`,
`MODEL.SEM_SEG_HEAD.NAME`. Only `CATSeg` and `PartCATSeg` have evaluators wired up in
`train_net.py:evaluator_classes`. The `Obj*` variants are present but commented out there.

**Data flow (`baselines/partcatseg.py: PartCATSeg.forward`)**
1. The image is normalised two ways. The CLIP copy is resized to 384² (ViT-B/16) and run through
   `clip_model.encode_image(dense=True)`, which gives the dense CLIP features. The pixel copy goes to
   `DINOv2Backbone`, which resizes it to 448² and produces ViT-S/14 patch tokens, interpolated to
   `res2/res3/res4` at 96/48/24 (the "appearance guidance").
2. `PartCATSegHead`, then `PartCATSegPredictor`, then `Aggregator`
   (`modeling/transformer/part_cat_seg_*.py`) build image–text cost volumes against two sets of
   text embeddings:
   - **part + object** text: the generic part names plus the object names, e.g. "wheel", "car";
   - **specific part** text: the original `"object's part"` class names.
   The Aggregator has three parallel layer stacks. `layers` and `layers_object` serve the
   part/object pathway, and `layers_specific_part` serves the object-specific parts. Two embedding
   convs, `conv1` and `conv2`, sit alongside them. In `PartCATSeg.__init__`, `layers_object` and
   `layers_specific_part` are **initialised as copies of `layers`**, and `conv2` as a copy of `conv1`.
   After that, `layers_object` is frozen.
3. The training loss is BCE on the specific-part output, plus BCE on the part and object outputs,
   plus a Jensen–Shannon divergence term. The JSD term compares the object cost with the
   specific-part cost scattered onto the objects. A learned "non-object" text embedding is appended
   when `BG_ON`, with a loss weight of 0.05.

**The class vocabulary is derived from strings.** Dataset metadata exposes `stuff_classes` in the
form `"object's part"`, plus `obj_classes`. `init_metadata`, which exists in both the meta-arch and
the predictor, splits on `'s` to build the part list, the object list and the index maps
(`text_to_part_map` and similar). New dataset class names must follow the `"<obj>'s <part>"` format.
Base/novel splits are defined by the `BASE_CLASS_NAMES` lists in each `register_*.py`.

**Evaluation is object-conditioned.** Test splits are the `*_obj_condition` variants, which yield one
record per object instance. At inference the model reads the ground-truth object class from
`instances` and sets every part channel not belonging to that object to -1. The code only reads
`batched_inputs[0]`, so test batch size must stay 1.
`baselines/evaluation/partcatseg_evaluation.py` reports `mIoU-base`, `mIoU-unbase` and `h-IoU`
(their harmonic mean). For **PartImageNet_OOD, use `mIoU-unbase`**: its val set has no base classes.

**Dataset mappers** are selected by `INPUT.DATASET_MAPPER_NAME`:
- `obj_part_semantic` for Pascal and ADE;
- `partimagenet`;
- `partimagenet_ood`.

These produce `obj_part_sem_seg` (part labels), `sem_seg` (object labels) and `instances`. The ignore
value is 255, except on PartImageNet, where it is 65535.

## Vendored code

- `baselines/third_party/clip.py` is a modified OpenAI CLIP. It supports `encode_image(dense=True)`
  and prompt-depth arguments. ViT-B/16 loads through it.
- `open_clip/` is the full open_clip repo, with the package under `open_clip/src/open_clip`. It is
  only used for `CLIP_PRETRAINED` set to `ViT-H` or `ViT-G`. It is not installed, so
  `import open_clip` resolves to this directory as an empty namespace package (see Environment).
- `transformers/` is a cut-down copy of HuggingFace `transformers` 4.29.0.dev0. Its `models/`
  holds only auto, clip, clipseg, partclipseg and vit. The project code never imports it, but it
  shadows any installed `transformers` for Python run from the repo root. Because it is
  incomplete, a failed import raises `RuntimeError` instead of `ImportError`, which defeats
  optional-import guards such as open_clip's.
