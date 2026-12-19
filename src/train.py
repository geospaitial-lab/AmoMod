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
import shutil
import sys

import hydra
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf

from src.data import DataModule
from src.data.datasets import get_dataset_num_classes
from src.lightning_module import Module
from src.training import get_logger
from src.utils import fill_model_cfg_from_dataset, set_metric_cfg_num_classes, register_resolvers


@hydra.main(config_path="../config", config_name="run", version_base=None)
def main(cfg: DictConfig):
    fill_model_cfg_from_dataset(cfg)
    set_metric_cfg_num_classes(cfg, num_classes=get_dataset_num_classes(cfg.dataset))

    run_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    checkpoint_dir = os.path.join(run_dir, "models")

    data = DataModule(cfg)
    module = Module(cfg)
    module.strict_loading = False

    precision = "16-mixed" if cfg.settings.mixed_precision else "32-true"

    callbacks = []
    for monitor, mode in zip(cfg.settings.checkpoint.monitor, cfg.settings.checkpoint.mode):
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dir,
            monitor=monitor,
            mode=mode,
            save_top_k=cfg.settings.checkpoint.top_k,
            filename=f"epoch={{epoch}}-step={{step}}-{monitor.replace('/', '_')}={{{monitor}:.3f}}",
            auto_insert_metric_name=False,
            save_last=False
        )
        callbacks.append(checkpoint_callback)

    if cfg.settings.checkpoint.save_last_epoch:
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=f"{{epoch}}-{{step}}"
        )
        callbacks.append(checkpoint_callback)

    if cfg.settings.early_stopping.use:
        early_stop_callback = EarlyStopping(
            monitor=cfg.settings.early_stopping.monitor,
            patience=cfg.settings.early_stopping.patience,
            mode=cfg.settings.early_stopping.mode,
            strict=True,
        )
        callbacks.append(early_stop_callback)

    if hasattr(sys, 'gettrace') and sys.gettrace() is not None:
        logger = False
    else:
        logger = get_logger(cfg)
        logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
        logger.log_hyperparams({"overrides": OmegaConf.to_container(
            hydra.core.hydra_config.HydraConfig.get().overrides, resolve=True
        )})

        lr_monitor_callback = LearningRateMonitor(log_momentum=True, log_weight_decay=True)
        callbacks.append(lr_monitor_callback)

    trainer = Trainer(devices="auto",
                      max_epochs=cfg.settings.epochs,
                      precision=precision,
                      logger=logger,
                      callbacks=callbacks,
                      use_distributed_sampler=cfg.settings.steps_per_epoch is None,
                      )
    trainer.fit(model=module, datamodule=data, ckpt_path=cfg.settings.resume_from)

    if cfg.settings.checkpoint.copy_best_model:
        @rank_zero_only
        def copy_best_model():
            best_model_path = checkpoint_callback.best_model_path
            shutil.copy(best_model_path, os.path.join(checkpoint_dir, "best.ckpt"))
        copy_best_model()

    if isinstance(logger, WandbLogger):
        logger.experiment.finish()


if __name__ == "__main__":
    os.umask(0)
    register_resolvers()
    main()