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
from torchvision.transforms import v2 as transforms
from functools import partial

from src.data.datasets import get_dataset_num_classes, get_class_mapping_num_classes
from src.data.datasets.utils import parse_labels

channel_id_mappings = {
    "r": 0,
    "g": 1,
    "b": 2,
    "nir": 3,
    "dsm": 4,
}


def resize(input_dict: dict,
           size: int,
           interpolation: transforms.InterpolationMode=transforms.InterpolationMode.BILINEAR):
    output_dict = {}

    new_gsd = None
    for key in input_dict:
        if key in ["r", "g", "b", "nir", "dsm"] or "label" in key or "aux" in key:
            if new_gsd is None:
                new_gsd = input_dict["gsd"] * (input_dict[key].shape[1] / size)
                output_dict["gsd"] = new_gsd

            if "label" in key or "aux_discrete" in key:
                interpolation_ = transforms.InterpolationMode.NEAREST
            else:
                interpolation_ = interpolation

            output_dict[key] = transforms.functional.resize(input_dict[key], [size, size], interpolation=interpolation_)

        elif key not in output_dict:
            output_dict[key] = input_dict[key]

    return output_dict


def rescale_test(input_dict: dict,
                 ratio: float,
                 interpolation: transforms.InterpolationMode=transforms.InterpolationMode.BILINEAR):
    """
    Scale input by a ratio. Does not scale labels. Only to be used in testing/evaluating models.

    :param input_dict:
    :param ratio:
    :param interpolation:
    :return:
    """
    output_dict = {}

    new_gsd = None
    for key in input_dict:
        if key in ["r", "g", "b", "nir", "dsm"] or "aux" in key:
            if new_gsd is None:
                new_gsd = input_dict["gsd"] / ratio
                output_dict["gsd"] = new_gsd

            output_dict[key] = transforms.functional.resize(input_dict[key],
                                                            [round(input_dict[key].shape[1] * ratio),
                                                             round(input_dict[key].shape[2] * ratio)],
                                                            interpolation=interpolation)

        elif key not in output_dict:
            output_dict[key] = input_dict[key]

    return output_dict


RGB_MEANS = [0.392, 0.423, 0.373]
RGB_STDS = [0.198, 0.173, 0.157]
NIR_MEANS = [0.593]
NIR_STDS = [0.186]
DSM_STDS = [22.694]


def normalize_with_distribution(input_dict, statistics=None):
    if statistics is None:
        statistics = {}
    output_dict = {}

    rgb_means = statistics.get("rgb_means", RGB_MEANS)
    rgb_stds = statistics.get("rgb_stds", RGB_STDS)
    nir_means = statistics.get("nir_means", NIR_MEANS)
    nir_stds = statistics.get("nir_stds", NIR_STDS)
    dsm_stds = statistics.get("dsm_stds", DSM_STDS)

    for key in input_dict:
        output_dict[key] = input_dict[key]

        if key in ["r"]:
            image = output_dict[key]
            image = image / 255.0
            image = transforms.functional.normalize(image, mean=rgb_means[0:1], std=rgb_stds[0:1])
            output_dict[key] = image
        elif key in ["g"]:
            image = output_dict[key]
            image = image / 255.0
            image = transforms.functional.normalize(image, mean=rgb_means[1:2], std=rgb_stds[1:2])
            output_dict[key] = image
        elif key in ["b"]:
            image = output_dict[key]
            image = image / 255.0
            image = transforms.functional.normalize(image, mean=rgb_means[2:3], std=rgb_stds[2:3])
            output_dict[key] = image
        elif key in ["nir"]:
            image = output_dict[key]
            image = image / 255.0
            image = transforms.functional.normalize(image, mean=nir_means, std=nir_stds)
            output_dict[key] = image
        elif key in ["dsm"]:
            image = output_dict[key]
            image = image - image.mean()
            image = transforms.functional.normalize(image, mean=[0.0], std=dsm_stds)
            output_dict[key] = image

    return output_dict


def normalize_simple(input_dict, max_dsm=30.0):
    output_dict = {}

    for key in input_dict:
        output_dict[key] = input_dict[key]

        if key in ["r", "g", "b", "nir"]:
            image = output_dict[key]
            image = image / 255.0
            output_dict[key] = image
        elif key in ["dsm"]:
            image = output_dict[key]
            image = image - image.min()
            image = image / max_dsm
            output_dict[key] = torch.clamp(image, 0.0, 1.0)

    return output_dict

def stack_channels(input_dict):
    channel_tensor_list = []
    channel_ids_list = []

    for channel in input_dict["channels"]:
        channel_tensor_list.append(input_dict[channel])
        channel_ids_list.append(channel_id_mappings[channel])

    channels_tensor = torch.cat(channel_tensor_list, dim=0)
    channel_ids = torch.tensor(channel_ids_list)
    gsd = torch.tensor(input_dict["gsd"])

    return channels_tensor, channel_ids, gsd


class Preprocessor:
    def __init__(self, cfg, dataset_cfg):
        self.image_size = cfg.image_size
        self.test_scale = cfg.test_scale
        self.interpolation = transforms.InterpolationMode(cfg.interpolation)
        self.class_mapping = OmegaConf.to_container(dataset_cfg.class_mapping)
        self.num_classes = get_dataset_num_classes(dataset_cfg)
        self.additional_labels = OmegaConf.to_container(dataset_cfg.additional_labels) if "additional_labels" in dataset_cfg else None

        if cfg.normalization == "distribution":
            self.normalize = partial(normalize_with_distribution, statistics=dataset_cfg.get("statistics"))
        elif cfg.normalization == "simple":
            self.normalize = normalize_simple
        else:
            raise ValueError(f"Unknown normalization: {cfg.normalization}")

    def __call__(self, sample_dict):
        if self.image_size is not None:
            sample_dict = resize(sample_dict, self.image_size, self.interpolation)
        elif self.test_scale is not None and self.test_scale != 1.0:
            sample_dict = rescale_test(sample_dict, self.test_scale, self.interpolation)
        sample_dict = self.normalize(sample_dict)
        tensor, ids, gsd = stack_channels(sample_dict)
        out = {"tensor": tensor,
               "ids": ids,
               "gsd": gsd}
        if "label" in sample_dict:
            labels = parse_labels(sample_dict["label"], self.class_mapping, num_classes=self.num_classes)
            out["target"] = labels

        if self.additional_labels is not None and "label" in sample_dict:
            for label_name, label_cfg in self.additional_labels.items():
                labels = parse_labels(sample_dict[label_name],
                                      label_cfg["class_mapping"],
                                      num_classes=get_class_mapping_num_classes(label_cfg["class_mapping"]))
                out[label_name] = labels

        for key, value in sample_dict.items():
            if "aux" in key:
                out[key] = value

        return out
