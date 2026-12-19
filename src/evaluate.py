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
from pathlib import Path

import hydra
from hydra.core.global_hydra import GlobalHydra
from lightning import Trainer
from omegaconf import DictConfig, OmegaConf, open_dict

from src.data import DataModule
from src.data.datasets import get_dataset_channels
from src.lightning_module import Module
from src.training.loggers import EvaluationLogger
from src.utils import fill_model_cfg_from_dataset, set_metric_cfg_num_classes, get_orig_config_path, register_resolvers
from src.validation.utils import get_mappings_and_scale


@hydra.main(config_path="../config", config_name="evaluate", version_base=None)
def main(val_cfg: DictConfig):
    checkpoint_path = Path(val_cfg.ckpt)
    orig_config_path = get_orig_config_path(checkpoint_path)

    train_cfg = OmegaConf.load(orig_config_path)
    train_cfg.metrics = val_cfg.metrics

    additional_outputs = [
        out.output_name for out in train_cfg.model.additional_outputs.values()
                          ] if train_cfg.model.additional_outputs is not None else []
    available_outputs = [train_cfg.model.output_name] + additional_outputs
    for metric, metric_cfg in train_cfg.metrics.items():
        if not metric_cfg.pred_name in available_outputs:
            del train_cfg.metrics[metric]

    fill_model_cfg_from_dataset(train_cfg)

    with open_dict(train_cfg):
        train_cfg.evaluation = val_cfg.evaluation
        train_cfg.settings.validation.update(val_cfg.settings.validation)

    trained_channels = get_dataset_channels(train_cfg.dataset)
    val_channels_available = get_dataset_channels(val_cfg.dataset)

    if not train_cfg.model.is_channel_adaptive:
        for channel in trained_channels:
            if channel not in val_channels_available:
                return None

    val_cfg.dataset.channels_to_use = trained_channels

    class_mapping, class_names, output_mapping, test_scale = get_mappings_and_scale(train_cfg, val_cfg)
    if class_mapping is None:
        return None

    set_metric_cfg_num_classes(train_cfg, num_classes=len([i for i in class_mapping.keys() if isinstance(i, int)]))

    val_cfg.dataset.class_mapping = class_mapping
    val_cfg.preprocessor.test_scale = test_scale
    train_cfg.model.output_mapping = output_mapping

    data = DataModule(val_cfg)
    module = Module(train_cfg)
    module.strict_loading = False

    precision = "16-mixed" if train_cfg.settings.mixed_precision else "32-true"

    eval_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

    trainer = Trainer(devices=1,
                      precision=precision,
                      logger=EvaluationLogger(save_dir=eval_dir,
                                              class_names=class_names,
                                              prefix=train_cfg.settings.get("test_prefix", "test_")))
    trainer.test(model=module, datamodule=data, ckpt_path=str(checkpoint_path))

    return None


if __name__ == "__main__":
    os.umask(0)
    register_resolvers()
    main()
