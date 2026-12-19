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

from src.data.datasets.utils import make_one_hot
from torchvision.transforms import v2 as transforms


def get_mappings_and_scale(train_cfg, val_cfg):
    if (
            val_cfg.evaluation.class_mapping is not None
            or
            val_cfg.evaluation.class_names is not None
            or
            val_cfg.evaluation.output_mapping is not None
    ):
        class_mapping = val_cfg.evaluation.class_mapping
        class_names = val_cfg.evaluation.class_names
        output_mapping = val_cfg.evaluation.output_mapping
        scale = val_cfg.preprocessor.test_scale
        return class_mapping, class_names, output_mapping, scale

    class_mapping, class_names, output_mapping, scale = _get_mappings_and_scale(train_cfg.dataset, val_cfg.dataset)
    if val_cfg.preprocessor.test_scale is not None:
        scale = val_cfg.preprocessor.test_scale

    return class_mapping, class_names, output_mapping, scale


def _get_mappings_and_scale(train_dataset_cfg, val_dataset_cfg):
    if train_dataset_cfg.name == val_dataset_cfg.name:
        class_mapping = val_dataset_cfg.class_mapping
        class_names = val_dataset_cfg.class_names
        output_mapping = None
        scale = None

        return class_mapping, class_names, output_mapping, scale

    print(f"No mappings found for train:{train_dataset_cfg.name} and val:{val_dataset_cfg.name}")
    return None, None, None, None


def resize_prediction(pred, target_size):
    pred = transforms.functional.resize(pred, target_size, interpolation=transforms.InterpolationMode.BICUBIC)
    return pred


def resize_prediction_dict(pred, target_size):
    out_dict = {}
    for key, value in pred.items():
        if len(value.shape) == 4:
            out_dict[key] = resize_prediction(value, target_size)
        else:
            out_dict[key] = value

    return out_dict


def remap_prediction(pred, output_mapping):
    if output_mapping is None:
        return pred, None

    _pred = pred.moveaxis(1, -1)
    _pred = torch.argmax(_pred, dim=-1)

    num_out_classes = len([i for i in output_mapping.keys() if isinstance(i, int)])

    out_pred = torch.ones_like(_pred, dtype=torch.int32) * -1

    for idx, classes in output_mapping.items():
        if not isinstance(idx, int):
            idx = -1
        for cls in classes:
            out_pred[_pred == cls] = idx

    ignore_mask = out_pred == -1
    out_pred = make_one_hot(out_pred, num_classes=num_out_classes)
    out_pred = out_pred.moveaxis(-1, 1)
    out_pred = out_pred.to(pred.dtype)

    return out_pred, ignore_mask