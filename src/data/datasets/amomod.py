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

import json
import os

import numpy as np
import rasterio
import torch

from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2.functional import resize

from .utils import BaseDataset


class AmoMod(BaseDataset):
    def __init__(self, cfg, transform):
        assert cfg.split in ["train", "val", "test"]
        self.base_path = cfg.path
        self.transform = transform
        self.split = cfg.split
        self.overlapping_vegetation_ignore = cfg.get("overlapping_vegetation_ignore")
        self.channels_to_use = cfg.channels_to_use
        if self.channels_to_use is None:
            self.channels_to_use = self.get_full_channels()
        for channel in self.channels_to_use:
            assert channel in self.get_full_channels()
        self.use_random_channels = cfg.use_random_channels
        self.rng = np.random.default_rng(0)

        with open(os.path.join(self.base_path, cfg.train_ids_path), "r") as f:
            train_ids = json.load(f)

        with open(os.path.join(self.base_path, "val_ids.json"), "r") as f:
            val_ids = json.load(f)

        with open(os.path.join(self.base_path, "test_ids.json"), "r") as f:
            test_ids = json.load(f)

        assert not set(tuple(i) for i in train_ids) & set(tuple(i) for i in val_ids), (
            f"train_ids and val_ids have overlap overlap: "
            f"{set(tuple(i) for i in train_ids) & set(tuple(i) for i in val_ids)}")

        if self.split == "train":
            self.ids = train_ids
        elif self.split == "val":
            self.ids = val_ids
        elif self.split == "test":
            self.ids = test_ids

    def get_channels(self):
        return self.channels_to_use

    @staticmethod
    def get_full_channels():
        return ["r", "g", "b", "nir", "dsm"]

    def __getitem__(self, item):
        idx, num_channels = item
        if self.use_random_channels:
            channels = self.rng.choice(self.channels_to_use, num_channels, replace=False)
        else:
            channels = self.channels_to_use

        tile_id = self.ids[idx]

        gsd = tile_id[2]

        rgb_path = os.path.join(self.base_path, f"{tile_id[0]}", "rgb", f"{tile_id[1]}_rgb.tiff")
        cir_path = os.path.join(self.base_path, f"{tile_id[0]}", "cir", f"{tile_id[1]}_cir.tiff")
        dsm_path = os.path.join(self.base_path, f"{tile_id[0]}", "dsm", f"{tile_id[1]}_dsm.tiff")

        label_land_cover_path = os.path.join(self.base_path, tile_id[0], "labels_land_cover",
                                            f"{tile_id[1]}_land_cover.tiff")
        label_solar_path = os.path.join(self.base_path, tile_id[0], "labels_solar",
                                        f"{tile_id[1]}_solar.tiff")
        label_bridges_path = os.path.join(self.base_path, tile_id[0], "labels_bridges",
                                            f"{tile_id[1]}_bridges.tiff")
        label_overlapping_vegetation_path = os.path.join(self.base_path, tile_id[0], "labels_overlapping_vegetation",
                                            f"{tile_id[1]}_overlapping_vegetation.tiff")

        sample = {"gsd": gsd,
                  "channels": channels}

        with rasterio.open(label_land_cover_path) as src:
            label_land_cover = src.read()

        label_land_cover = torch.from_numpy(label_land_cover)

        with rasterio.open(label_bridges_path) as src:
            label_bridges = src.read()

        label_bridges = torch.from_numpy(label_bridges)

        with rasterio.open(label_solar_path) as src:
            label_solar = src.read()

        label_solar = torch.from_numpy(label_solar)

        with rasterio.open(label_overlapping_vegetation_path) as src:
            label_overlapping_vegetation = src.read()

        if self.overlapping_vegetation_ignore is not None:
            label_overlapping_vegetation = np.where(
                np.isin(label_land_cover, self.overlapping_vegetation_ignore),
                0,
                label_overlapping_vegetation
            )
        label_overlapping_vegetation = torch.from_numpy(label_overlapping_vegetation)

        sample["label"] = label_land_cover
        sample["label_bridges"] = label_bridges
        sample["label_overlapping_vegetation"] = label_overlapping_vegetation
        sample["label_solar"] = label_solar
        sample["aux_discrete_non_overlap_mask"] = torch.logical_not(
            torch.logical_or(
            torch.logical_or(label_overlapping_vegetation, label_bridges),
            label_solar)
        )

        rgb = None
        cir = None
        dsm = None
        if "r" in channels or "g" in channels or "b" in channels:
            with rasterio.open(rgb_path) as src:
                rgb = src.read()
        if "nir" in channels:
            with rasterio.open(cir_path) as src:
                cir = src.read()
        if "dsm" in channels:
            with rasterio.open(dsm_path) as src:
                dsm = src.read()

        for channel in channels:
            if channel == "r":
                sample["r"] = torch.from_numpy(rgb[0:1])
            elif channel == "g":
                sample["g"] = torch.from_numpy(rgb[1:2])
            elif channel == "b":
                sample["b"] = torch.from_numpy(rgb[2:3])
            elif channel == "nir":
                sample["nir"] = resize(torch.from_numpy(cir[0:1]), rgb.shape[1:3],
                                       interpolation=InterpolationMode.BICUBIC)
            elif channel == "dsm":
                sample["dsm"] = resize(torch.from_numpy(dsm[0:1]), rgb.shape[1:3],
                                       interpolation=InterpolationMode.BICUBIC)

        return self.transform(sample)

    def __len__(self):
        return len(self.ids)
