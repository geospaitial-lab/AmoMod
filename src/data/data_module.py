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
from lightning import LightningDataModule
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler

from src.data.augmentation import Augmentation
from src.data.datasets import get_dataset
from src.data.preprocessing import Preprocessor


class ChannelBatchSampler(BatchSampler):
    def __init__(self, sampler, batch_size, drop_last, max_num_channels):
        super().__init__(sampler=sampler, batch_size=batch_size, drop_last=drop_last)
        self.max_num_channels = max_num_channels

    def __iter__(self):
        for batch in super().__iter__():
            num_channels = torch.randint(1, self.max_num_channels + 1, size=(1,)).item()
            yield list(zip(batch, [num_channels] * len(batch)))


class DataModule(LightningDataModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.augmentation = Augmentation(cfg.augmentation) if "augmentation" in cfg else lambda x: x
        self.train_preprocessor = Preprocessor(cfg.preprocessor, cfg.dataset)
        val_preprocessor_cfg = cfg.preprocessor.copy()
        val_preprocessor_cfg.image_size = None
        self.val_preprocessor = Preprocessor(val_preprocessor_cfg, cfg.dataset)

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage: str) -> None:
        if stage == "fit" or stage is None:
            train_dataset_cfg = self.cfg.dataset.copy()
            train_dataset_cfg.split = "train"
            self.train_dataset = get_dataset(train_dataset_cfg,
                                             transform=lambda x: self.train_preprocessor(self.augmentation(x)))
        if (stage == "fit" or stage == "validate" or stage is None) and self.val_dataset is None:
            val_dataset_cfg = self.cfg.dataset.copy()
            val_dataset_cfg.split = "val"
            val_dataset_cfg.use_random_channels = False
            self.val_dataset = get_dataset(val_dataset_cfg, transform=self.val_preprocessor)

        if stage == "test":
            test_dataset_cfg = self.cfg.dataset.copy()
            test_dataset_cfg.split = "test"
            test_dataset_cfg.use_random_channels = False
            self.test_dataset = get_dataset(test_dataset_cfg, transform=self.val_preprocessor)

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        loader_cfg = self.cfg.settings.dataloader
        steps_per_epoch = self.cfg.settings.steps_per_epoch
        if steps_per_epoch is not None:
            sampler = RandomSampler(self.train_dataset,
                                    replacement=True,
                                    num_samples=steps_per_epoch * loader_cfg.batch_size)
        else:
            sampler = RandomSampler(self.train_dataset)
        batch_sampler = ChannelBatchSampler(sampler=sampler,
                                            batch_size=loader_cfg.batch_size,
                                            drop_last=loader_cfg.drop_last,
                                            max_num_channels=len(self.train_dataset.get_channels()))
        return torch.utils.data.DataLoader(self.train_dataset,
                                           batch_sampler=batch_sampler,
                                           pin_memory=loader_cfg.pin_memory,
                                           num_workers=loader_cfg.num_workers,
                                           batch_size=1,
                                           prefetch_factor=loader_cfg.prefetch_factor,
                                           persistent_workers=loader_cfg.persistent_workers
                                           )

    def get_val_test_loader(self, dataset):
        loader_cfg = self.cfg.settings.dataloader
        sampler = SequentialSampler(dataset)
        batch_sampler = ChannelBatchSampler(sampler=sampler,
                                            batch_size=loader_cfg.val_batch_size,
                                            drop_last=False,
                                            max_num_channels=len(dataset.get_channels()))
        return torch.utils.data.DataLoader(dataset,
                                           batch_sampler=batch_sampler,
                                           pin_memory=loader_cfg.pin_memory,
                                           num_workers=loader_cfg.num_workers,
                                           persistent_workers=loader_cfg.persistent_workers
                                           )

    def val_dataloader(self) -> TRAIN_DATALOADERS:
        return self.get_val_test_loader(self.val_dataset)

    def test_dataloader(self) -> TRAIN_DATALOADERS:
        return self.get_val_test_loader(self.test_dataset)
