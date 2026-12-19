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

from .amomod import AmoMod
from .utils import get_dataset_num_classes, get_class_mapping_num_classes


def get_dataset_class(name):
    if name == "amomod":
        return AmoMod
    else:
        raise NotImplementedError(f"Unknown dataset: {name}")


def get_dataset(cfg, transform):
    dataset_name = cfg.name
    dataset_class = get_dataset_class(dataset_name)
    return dataset_class(cfg, transform)


def get_dataset_num_channels(cfg):
    return len(get_dataset_channels(cfg))


def get_dataset_channels(cfg):
    dataset_name = cfg.name
    if cfg.channels_to_use is not None:
        return cfg.channels_to_use

    dataset_class = get_dataset_class(dataset_name)
    return dataset_class.get_full_channels()
