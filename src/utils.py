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

import os
import re
from pathlib import Path

from math import prod

from omegaconf import OmegaConf

from src.data.datasets import get_dataset_num_channels, get_dataset_num_classes


def fill_model_cfg_from_dataset(cfg):
    if cfg.model.num_input_channels is None:
        cfg.model.num_input_channels = get_dataset_num_channels(cfg.dataset)
    if cfg.model.num_classes is None:
        cfg.model.num_classes = get_dataset_num_classes(cfg.dataset)


def set_metric_cfg_num_classes(cfg, num_classes):
    for metric in cfg.metrics.values():
        if "num_classes" in metric:
            metric["num_classes"] = num_classes


def get_orig_config_path(checkpoint_path):
    orig_config_path = checkpoint_path.parent.parent / ".hydra" / "config.yaml"
    if not orig_config_path.exists():
        raise FileNotFoundError(f"Config file {orig_config_path} not found.")
    return orig_config_path


def get_run_dir(checkpoint_path):
    if "multirun_configs" in checkpoint_path:
        return checkpoint_path

    time_stamp = re.search(r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}', checkpoint_path).group()

    checkpoint_path = Path(checkpoint_path)

    config_path = checkpoint_path.parent.parent / ".hydra" / "config.yaml"
    hydra_config_path = checkpoint_path.parent.parent / ".hydra" / "hydra.yaml"
    cfg = OmegaConf.load(config_path)
    hydra_cfg = OmegaConf.load(hydra_config_path)

    run_dir = (Path(cfg.model.arch) / cfg.dataset.name / time_stamp /
               sanitize(hydra_cfg.hydra.job.override_dirname) / checkpoint_path.stem)

    return str(run_dir)


def sanitize(s):
    ignore_keys = ["save_dir"]
    key_value_pairs = re.findall(r'([a-zA-Z0-9._]+)=(.*?)(?=,[a-zA-Z0-9._]+=|$)', s)
    key_value_pairs = [pair for pair in key_value_pairs if pair[0] not in ignore_keys]
    s = ",".join([f"{k}={v}" for k, v in key_value_pairs])

    s = s.replace('"', '')
    s = s.replace("'", "")

    return s


def register_resolvers():
    OmegaConf.register_new_resolver("mul", lambda *nums: prod(nums), replace=True)
    OmegaConf.register_new_resolver("sanitize", lambda s: sanitize(s), replace=True)
    OmegaConf.register_new_resolver("join", lambda *args: os.path.join(*args), replace=True)
    OmegaConf.register_new_resolver("save_path", get_run_dir, replace=True)
