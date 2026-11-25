"""Per-pixel material segmentation metrics (mIoU, mAcc, pixel accuracy) for PartMaterialCATSeg.

Ground truth is read from each record's material_sem_seg_file_name at full resolution, and the
model's "material_seg" scores are already at that resolution. 65535 (ignore) pixels are skipped.
mIoU / mAcc average over the classes present in the evaluated ground truth.
"""
import itertools
import json
import os
from collections import OrderedDict

import numpy as np
from PIL import Image
import detectron2.utils.comm as comm
from detectron2.data import MetadataCatalog
from detectron2.evaluation import DatasetEvaluator
from detectron2.utils.file_io import PathManager


class MaterialSemSegEvaluator(DatasetEvaluator):
    def __init__(self, dataset_name, distributed=True, output_dir=None, **kwargs):
        meta = MetadataCatalog.get(dataset_name)
        self._dataset_name = dataset_name
        self._class_names = list(meta.material_classes)
        self._ignore = meta.ignore_label
        self._distributed = distributed
        self._output_dir = output_dir
        self._n = len(self._class_names)

    def reset(self):
        self._conf = np.zeros((self._n, self._n), dtype=np.int64)  # rows: gt, cols: prediction

    def process(self, inputs, outputs):
        for inp, out in zip(inputs, outputs):
            pred = out["material_seg"].argmax(0).numpy()
            gt = np.asarray(Image.open(inp["material_sem_seg_file_name"])).astype(np.int64)
            valid = gt != self._ignore
            self._conf += np.bincount(self._n * gt[valid] + pred[valid],
                                      minlength=self._n ** 2).reshape(self._n, self._n)

    def evaluate(self):
        conf = self._conf
        if self._distributed:
            comm.synchronize()
            confs = comm.gather(conf)
            if not comm.is_main_process():
                return
            conf = np.sum(confs, axis=0)
        tp = np.diag(conf).astype(np.float64)
        gt_pixels, pred_pixels = conf.sum(1), conf.sum(0)
        present = gt_pixels > 0
        iou = np.full(self._n, np.nan)
        acc = np.full(self._n, np.nan)
        iou[present] = tp[present] / (gt_pixels + pred_pixels - tp)[present]
        acc[present] = tp[present] / gt_pixels[present]
        res = {
            "mIoU": 100 * np.nanmean(iou),
            "mAcc": 100 * np.nanmean(acc),
            "pAcc": 100 * tp.sum() / max(conf.sum(), 1),
            "classes_present": int(present.sum()),
        }
        res.update({f"IoU-{name}": 100 * v for name, v in zip(self._class_names, iou) if not np.isnan(v)})
        if self._output_dir:
            PathManager.mkdirs(self._output_dir)
            with PathManager.open(os.path.join(self._output_dir, f"material_{self._dataset_name}.json"), "w") as f:
                json.dump(res, f, indent=1)
            np.save(os.path.join(self._output_dir, f"material_confusion_{self._dataset_name}.npy"), conf)
        return OrderedDict({"material_seg": res})
