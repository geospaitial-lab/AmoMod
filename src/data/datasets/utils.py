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

from abc import ABC, abstractmethod

import numpy as np
import torch
from torch.utils.data import Dataset


class BaseDataset(Dataset, ABC):
    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __getitem__(self, index):
        pass

    @abstractmethod
    def get_channels(self):
        pass

    @staticmethod
    @abstractmethod
    def get_full_channels():
        pass


def get_class_mapping_num_classes(class_mapping):
    classes = [i for i in class_mapping.keys() if isinstance(i, int)]
    return len(classes)


def get_dataset_num_classes(cfg):
    return get_class_mapping_num_classes(cfg.class_mapping)


def make_one_hot(labels, num_classes=None):
    if num_classes is None:
        num_classes = labels.max() + 1

    one_hot_labels = torch.where(labels[..., None] >= 0,
                              torch.eye(num_classes, dtype=labels.dtype, device=labels.device)[labels],
                              torch.zeros([*labels.shape, num_classes], dtype=labels.dtype, device=labels.device)
                              )
    return one_hot_labels


def parse_labels(labels, class_mapping, num_classes=None, w=None, h=None):
    if w is None or h is None:
        if labels.dim() == 3:
            _, h, w = labels.shape
        elif labels.dim() == 2:
            h, w = labels.shape
        else:
            raise ValueError(f"Unexpected label shape: {labels.shape}")
    labels = labels.moveaxis(0, -1)
    out_labels = torch.ones([h, w], dtype=torch.int32) * -1

    for idx, class_labels in class_mapping.items():
        if not isinstance(idx, int):
            idx = -1
        for label in class_labels:
            out_labels[torch.all(labels == torch.tensor(label), dim=-1)] = idx

    out_labels = make_one_hot(out_labels, num_classes=num_classes)
    out_labels = out_labels.moveaxis(-1, 0)

    return out_labels
