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


def get_losses(cfg):
    losses = []
    for loss_cfg in cfg.values():
        loss = eval(loss_cfg.name)(loss_cfg)
        losses.append(loss)
    return CompositeLoss(losses)


class CompositeLoss(torch.nn.Module):
    def __init__(self, losses):
        super(CompositeLoss, self).__init__()
        self.losses = torch.nn.ModuleList(losses)

    def forward(self, prediction, batch):
        losses_dict = {}
        for loss in self.losses:
            loss_dict = loss(prediction, batch)
            losses_dict.update(loss_dict)

        return losses_dict


class BaseLoss(torch.nn.Module):
    def forward(self, prediction: dict, batch: dict) -> dict:
        raise NotImplementedError


class CrossEntropyLoss(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = cfg.weight
        self.from_logits = cfg.from_logits
        assert self.from_logits, "CrossEntropyLoss only supports logits"
        self.label_smoothing_strength = cfg.label_smoothing_strength
        self.reduction = cfg.reduction
        self.pred_name = cfg.pred_name
        self.target_name = cfg.target_name
        self.suffix = cfg.suffix
        self.train_only = cfg.train_only
        self.weight_key = cfg.get("weight_key")
        self.weight_mask_mapping = cfg.get("weight_mask_mapping")

    def forward(self, prediction, batch):
        if self.train_only and not self.training:
            return {}
        pred = prediction[self.pred_name]
        target = batch[self.target_name]
        target = torch.where(target.sum(1) == 0, -1, target.argmax(1))

        ce_loss = torch.nn.functional.cross_entropy(pred,
                                                    target,
                                                    reduction="none",
                                                    label_smoothing=self.label_smoothing_strength,
                                                    ignore_index=-1)
        if self.weight_key is not None:
            weight_mask = torch.where(batch[self.weight_key][:, 0, ...],
                                      self.weight_mask_mapping[0],
                                      self.weight_mask_mapping[1])
            ce_loss = ce_loss * weight_mask

        if self.reduction == "mean":
            ce_loss = ce_loss.mean()
        elif self.reduction == "sum":
            ce_loss = ce_loss.sum()
        elif self.reduction != "none":
            raise ValueError(f"Unknown reduction: {self.reduction}")

        loss = ce_loss * self.weight
        return {"cross_entropy_loss" + self.suffix: loss}


class DiceLoss(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = cfg.weight
        self.from_logits = cfg.from_logits

        self.smooth = cfg.smooth
        self.pred_name = cfg.pred_name
        self.target_name = cfg.target_name
        self.suffix = cfg.suffix
        self.train_only = cfg.train_only

    def forward(self, prediction, batch):
        if self.train_only and not self.training:
            return {}
        pred = prediction[self.pred_name]
        target = batch[self.target_name]

        if self.from_logits:
            pred = torch.softmax(pred, dim=1)

        pred = torch.where(target.sum(1, keepdims=True) == 0, target, pred)

        B, C = target.shape[:2]
        pred = pred.reshape(B, C, -1)
        target = target.reshape(B, C, -1)

        numerator = 2 * torch.sum(pred * target, dim=[0, -1]) + self.smooth
        denominator = torch.sum(pred, dim=[0, -1]) + torch.sum(target, dim=[0, -1]) + self.smooth

        dice_score = numerator / denominator

        loss = 1 - dice_score

        loss = torch.where(target.sum([0, -1]) == 0, 0, loss)

        loss = loss.mean() * self.weight

        return {"dice_loss" + self.suffix: loss}
