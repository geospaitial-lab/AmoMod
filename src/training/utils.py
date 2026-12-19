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

import re

import torch


def get_filtered_params(model, regex_kwargs_mapping: dict | None = None):
    if regex_kwargs_mapping is None:
        return model.parameters()
    out_list = []
    for name, params in model.named_parameters():
        param_kwargs = {}
        for regex, kwargs in regex_kwargs_mapping.items():
            if re.search(regex, name) is not None:
                for k, v in kwargs.items():
                    assert not isinstance(v, dict)
                param_kwargs.update(kwargs)

        out_list.append({"params": params, "name": name, **param_kwargs})

    return out_list


def get_optimizer(model, cfg):
    model_params = get_filtered_params(model, cfg.per_param_options)
    if cfg.type == "torch":
        optimizer_class = getattr(torch.optim, cfg.name)
    elif cfg.type == "custom":
        raise NotImplementedError("Custom optimizers not implemented yet")
    else:
        raise ValueError(f"Unknown optimizer type: {cfg.type}")

    return optimizer_class(model_params, **cfg.kwargs)


def get_scheduler(optimizer, cfg):
    if cfg.type == "torch":
        scheduler_class = getattr(torch.optim.lr_scheduler, cfg.name)
    elif cfg.type == "custom":
        raise NotImplementedError("Custom schedulers not implemented yet")
    else:
        raise ValueError(f"Unknown scheduler type: {cfg.type}")

    return scheduler_class(optimizer, **cfg.kwargs)