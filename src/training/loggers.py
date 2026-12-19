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
from argparse import Namespace
from pathlib import Path
from typing import Union, Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import wandb
from dotenv import load_dotenv
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.loggers.logger import Logger
from lightning.pytorch.utilities import rank_zero_only

load_dotenv()


def get_logger(cfg):
    logger_cfg = cfg.settings.logger
    if logger_cfg.name == "wandb":
        wandb.login()
        logger = WandbLogger(
            project=logger_cfg.project,
            log_model=False,
            notes=cfg.get("notes")
        )
    elif logger_cfg.name is None:
        logger = False
    else:
        raise ValueError(f"Unknown logger: {logger_cfg.name}")
    return logger


class EvaluationLogger(Logger):
    def __init__(self, save_dir: str | Path,
                 save_name: str = "results.json",
                 class_names=None,
                 prefix="test_"):
        super().__init__()
        self.save_path = Path(save_dir) if isinstance(save_dir, str) else save_dir
        self.save_name = save_name
        self.state = {}
        if class_names is not None:
            self.state["class_names"] = dict(class_names)
        self.prefix = prefix

    @property
    def name(self) -> Optional[str]:
        return "JSONTestLogger"

    @property
    def version(self) -> Optional[Union[int, str]]:
        return "0.1"

    @rank_zero_only
    def log_hyperparams(self, params: Union[dict[str, Any], Namespace], *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    def log_metrics(self, metrics: dict[str, float], step: Optional[int] = None) -> None:
        for k, v in metrics.items():
            if not k.startswith(self.prefix):
                continue
            self.state[k.removeprefix(self.prefix)] = v

    def log_tensor(self, name: str, tensor: torch.Tensor):
        array = tensor.detach().cpu().numpy().tolist()
        self.state[name] = array

    def save_confusion_matrix(self, save_path):
        plt.figure(figsize=(8, 6))
        sns.heatmap(np.array(self.state["confusion_matrix"]),
                    annot=True,
                    cmap="Blues",
                    xticklabels=[self.state["class_names"].get(idx, idx)
                                 for idx in range(len(self.state["confusion_matrix"]))],
                    yticklabels=[self.state["class_names"].get(idx, idx)
                                 for idx in range(len(self.state["confusion_matrix"]))])
        plt.title("Confusion Matrix")
        plt.xlabel("Predictions")
        plt.ylabel("Targets")
        plt.tight_layout()
        plt.savefig(save_path)

    def save(self) -> None:
        with (self.save_path / self.save_name).open("w") as f:
            json.dump(self.state, f)

        if "confusion_matrix" in self.state:
            self.save_confusion_matrix(self.save_path / "confusion_matrix.png")
