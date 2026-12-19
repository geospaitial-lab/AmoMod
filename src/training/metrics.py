#  Copyright (C) 2026 Alexander Roß
#
#  This file is part of AmoMod.
#
#  AmoMod is free software: you can redistribute it and / or modify it under the terms of the
#  GNU General Public License as published by the Free Software Foundation, version 3.
#
#  AmoMod is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
#  without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
#  See the GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License along with AmoMod.
#  If not, see <https://www.gnu.org/licenses/>.

import torch
from omegaconf import OmegaConf
from torchmetrics import Metric, MetricCollection
from torchmetrics.functional import confusion_matrix

from src.validation.utils import remap_prediction


def get_metrics(cfg, prefix="", postfix=""):
    metrics = {}
    for i, metric_cfg in enumerate(cfg.values()):
        if metric_cfg.name == "ConfusionMatrixMetric":
            selection = metric_cfg.selection
            if selection is None:
                selection = ["accuracy", "precision", "recall", "f1", "iou"]
            for mode in selection:
                key = mode + metric_cfg.suffix
                if key in metrics:
                    metrics[f"{key}_0"] = metrics.pop(key)
                    key = f"{key}_{i}"
                metrics[key] = ConfusionMatrixMetric(metric_cfg, mode=mode)
        else:
            raise ValueError(f"Unknown metric: {metric_cfg.name}")
    return MetricCollection(metrics, prefix=prefix, postfix=postfix)


class ConfusionMatrixMetric(Metric):
    def __init__(self, cfg, mode="iou", **kwargs):
        super().__init__(**kwargs)
        self.num_classes = cfg.num_classes
        self.output_mapping = cfg.output_mapping
        if self.output_mapping is not None:
            assert all(isinstance(k, int) for k in self.output_mapping)
            self.num_classes = len(self.output_mapping)
        self.target_name = cfg.target_name
        self.pred_name = cfg.pred_name
        self.mode = mode
        self.output_type = cfg.output_type
        assert self.output_type in ["class", "mean"]
        self.background_classes = cfg.background_classes if cfg.background_classes is not None else []
        self.ignore_mask_key = cfg.ignore_mask_key
        self.add_state("_confusion_matrix",
                       default=torch.zeros(self.num_classes, self.num_classes),
                       dist_reduce_fx="sum")

    def update(self, prediction: dict[str, torch.Tensor], batch: dict[str, torch.Tensor],
               ignore_mask: torch.Tensor = None):
        pred = prediction[self.pred_name]
        target = batch[self.target_name]

        if self.output_mapping is not None:
            remapped_pred, _ = remap_prediction(pred, self.output_mapping)
            remapped_target, _ = remap_prediction(target, self.output_mapping)
            pred_idx = remapped_pred.argmax(dim=1)
            target_idx = remapped_target.argmax(dim=1)
        else:
            pred_idx = pred.argmax(dim=1)
            target_idx = target.argmax(dim=1)

        target_idx = torch.where(target.sum(dim=1) == 0, -1, target_idx)
        if ignore_mask is not None:
            target_idx = torch.where(ignore_mask, -1, target_idx)
        if self.ignore_mask_key is not None:
            target_idx = torch.where(batch[self.ignore_mask_key][:, 0, ...], -1, target_idx)

        self._confusion_matrix += confusion_matrix(pred_idx, target_idx,
                                                   task="multiclass",
                                                   num_classes=self.num_classes,
                                                   ignore_index=-1)
        
    def _get_accuracy(self, tp, tn, total):
        if self.output_type == "class":
            accuracy = torch.nan_to_num((tp + tn) / total)
        elif self.output_type == "mean":
            accuracy = torch.nan_to_num(torch.sum(tp) / total)
        else:
            raise ValueError(f"Unknown reduction: {self.output_type}")

        return accuracy

    def _get_precision(self, tp, tp_fp):
        precision = torch.nan_to_num(tp / tp_fp)
        if self.output_type == "class":
            output = precision
        elif self.output_type == "mean":
            output = torch.nan_to_num(torch.sum(precision) / torch.nonzero(tp_fp).shape[0])
        else:
            raise ValueError(f"Unknown reduction: {self.output_type}")

        return output

    def _get_recall(self, tp, tp_fn):
        recall = torch.nan_to_num(tp / tp_fn)
        if self.output_type == "class":
            output = recall
        elif self.output_type == "mean":
            output = torch.nan_to_num(torch.sum(recall) / torch.nonzero(tp_fn).shape[0])
        else:
            raise ValueError(f"Unknown reduction: {self.output_type}")

        return output

    def _get_f1(self, tp, tp_fp, tp_fn):
        f1 = torch.nan_to_num(2 * tp / (tp_fp + tp_fn))
        if self.output_type == "class":
            output = f1
        elif self.output_type == "mean":
            output = torch.nan_to_num(torch.sum(f1) / torch.nonzero(tp_fp + tp_fn).shape[0])
        else:
            raise ValueError(f"Unknown reduction: {self.output_type}")

        return output

    def _get_iou(self, tp, tp_fp, tp_fn):
        iou = torch.nan_to_num(tp / (tp_fp + tp_fn - tp))
        if self.output_type == "class":
            output = iou
        elif self.output_type == "mean":
            output = torch.nan_to_num(torch.sum(iou) / torch.nonzero(tp_fp + tp_fn - tp).shape[0])
        else:
            raise ValueError(f"Unknown reduction: {self.output_type}")

        return output

    def compute(self):

        tp = self._confusion_matrix.diag()
        tp_fp = self._confusion_matrix.sum(dim=0)
        tp_fn = self._confusion_matrix.sum(dim=1)
        total = self._confusion_matrix.sum()
        tn = total - tp_fp - tp_fn + tp

        if self.mode == "accuracy":
            return self._get_accuracy(tp, tn, total)

        if self.output_type == "mean":
            background_mask = torch.isin(torch.arange(self.num_classes), torch.tensor(self.background_classes))
            tp = tp[~background_mask]
            tp_fp = tp_fp[~background_mask]
            tp_fn = tp_fn[~background_mask]

        if self.mode == "precision":
            return self._get_precision(tp, tp_fp)
            
        if self.mode == "recall":
            return self._get_recall(tp, tp_fn)
                
        if self.mode == "f1":
            return self._get_f1(tp, tp_fp, tp_fn)
                
        if self.mode == "iou":
            return self._get_iou(tp, tp_fp, tp_fn)

        raise ValueError(f"Unknown mode: {self.mode}")