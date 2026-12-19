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

from lightning import LightningModule

from src.models import get_model
from src.training import get_losses, get_metrics
from src.training.loggers import EvaluationLogger
from src.training.utils import get_optimizer, get_scheduler
from src.validation.inference import SlidingWindowInference
from src.validation.utils import remap_prediction, resize_prediction, resize_prediction_dict


class Module(LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.optimizer_cfg = cfg.optimizer
        self.scheduler_cfg = cfg.scheduler
        self.epochs = cfg.settings.epochs
        self.model = get_model(cfg.model)
        self.loss = get_losses(cfg.losses)
        self.train_prefix = cfg.settings.get("train_prefix", "train_")
        self.val_prefix = cfg.settings.get("val_prefix", "val_")
        self.train_metric = get_metrics(cfg.metrics, prefix=self.train_prefix)
        self.val_metric = get_metrics(cfg.metrics, prefix=self.val_prefix)
        self.test_metric = get_metrics(cfg.metrics, prefix=cfg.settings.get("test_prefix", "test_"))
        self.output_mapping = cfg.model.output_mapping if "output_mapping" in cfg.model else None
        self.test_pred_name = cfg.evaluation.pred_name if "evaluation" in cfg else None

        self.inferencer = SlidingWindowInference(window_size=cfg.settings.validation.patch_size,
                                                 overlap=cfg.settings.validation.overlap,
                                                 downweight_edges=cfg.settings.validation.downweight_edges,
                                                 logit_blur_kernel_size=cfg.settings.validation.get("logit_blur_kernel_size"))

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        pred = self(batch)
        loss_dict = self.loss(pred, batch)
        loss = sum(loss_dict.values())

        self.log_dict(loss_dict, on_step=True, on_epoch=True, sync_dist=True)
        self.log(self.train_prefix + "loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)

        self.train_metric.update(pred, batch)
        self.log_dict(self.train_metric.compute(), on_step=True, on_epoch=True, prog_bar=True,  sync_dist=True)

        return loss

    def on_train_epoch_end(self) -> None:
        self.train_metric.reset()

    def validation_step(self, batch, batch_idx):
        pred = self.inferencer(self.model, batch)
        pred = resize_prediction_dict(pred, batch["target"].shape[2:])
        loss_dict = self.loss(pred, batch)
        loss = sum(loss_dict.values())

        self.log_dict(loss_dict, on_step=False, on_epoch=True, sync_dist=True)
        self.log(self.val_prefix + "loss", loss, on_step=False, on_epoch=True, sync_dist=True)

        self.val_metric.update(pred, batch)

        return loss

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metric.compute(), on_step=False, on_epoch=True, sync_dist=True)
        self.val_metric.reset()

    def test_step(self, batch, batch_idx):
        assert self.test_pred_name is not None
        target = batch.pop("target")
        pred = self.inferencer(self.model, batch)
        batch["target"] = target

        pred[self.test_pred_name] = resize_prediction(pred[self.test_pred_name], target.shape[2:])
        pred[self.test_pred_name], ignore_mask = remap_prediction(pred[self.test_pred_name], self.output_mapping)
        self.test_metric.update(pred, batch, ignore_mask=ignore_mask)

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_metric.compute(), on_step=False, on_epoch=True, sync_dist=True)
        if isinstance(self.logger, EvaluationLogger):
            for key, compute_group in self.test_metric.compute_groups.items():
                group_state = self.test_metric.metric_state[self.test_metric.prefix + compute_group[0] + self.test_metric.postfix]
                if "_confusion_matrix" in group_state:
                    self.logger.log_tensor(f"confusion_matrix_{key}", group_state["_confusion_matrix"])
        self.test_metric.reset()

    def configure_optimizers(self):
        optimizer = get_optimizer(self.model, self.optimizer_cfg)
        scheduler = get_scheduler(optimizer, self.scheduler_cfg)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}