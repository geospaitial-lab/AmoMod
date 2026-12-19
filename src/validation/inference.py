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
from math import ceil

from torchvision.transforms.v2.functional import gaussian_blur


class SlidingWindowInference:
    def __init__(self,
                 window_size,
                 overlap=0.5,
                 downweight_edges=True,
                 logit_blur_kernel_size=None):
        self.window_size = window_size
        self.overlap = overlap
        self.downweight_edges = downweight_edges
        self.logit_blur_kernel_size = logit_blur_kernel_size

    @staticmethod
    def get_batch_stats(batch):
        B, _, H, W = batch["tensor"].shape
        device = batch["tensor"].device
        assert B is not None
        assert H is not None
        assert W is not None
        assert device is not None

        return B, H, W, device

    def get_sliding_window_params(self, device):
        kernel_size = self.window_size
        stride = round(self.window_size * self.overlap)
        patch_pixel_weights = torch.ones((kernel_size, kernel_size), device=device, dtype=torch.float32)
        if self.downweight_edges:
            indices = torch.stack(torch.meshgrid(torch.arange(kernel_size,
                                                              dtype=patch_pixel_weights.dtype,
                                                              device=patch_pixel_weights.device),
                                                 torch.arange(kernel_size,
                                                              dtype=patch_pixel_weights.dtype,
                                                              device=patch_pixel_weights.device), indexing='ij'))
            center_index = (kernel_size - 1) / 2
            distances = torch.maximum((indices[0] - center_index).abs(), (indices[1] - center_index).abs())
            patch_pixel_weights = (
                        1 - (distances - distances.min()) / (distances.max() - distances.min()) * (1 - 1e-6))

        return kernel_size, stride, patch_pixel_weights

    @staticmethod
    def align_sliding_window_params(H, W, kernel_size, init_stride):
        n_patches_y = max(ceil((H - kernel_size) / init_stride + 1), 1)
        n_patches_x = max(ceil((W - kernel_size) / init_stride + 1), 1)
        stride_y = ceil((H - kernel_size) / (n_patches_y - 1)) if n_patches_y > 1 else 1
        stride_x = ceil((W - kernel_size) / (n_patches_x - 1)) if n_patches_x > 1 else 1

        assert stride_y <= init_stride
        assert stride_x <= init_stride

        stride = (stride_y, stride_x)

        return stride, n_patches_y, n_patches_x

    def __call__(self, model, batch):
        B, H, W, device = self.get_batch_stats(batch)

        kernel_size, init_stride, patch_pixel_weights = self.get_sliding_window_params(device)

        stride, n_patches_y, n_patches_x = self.align_sliding_window_params(H, W, kernel_size, init_stride)

        preds = {}
        accumulated_pixel_weights = torch.zeros((H, W), dtype=patch_pixel_weights.dtype, device=device)

        for y in range(n_patches_y):
            for x in range(n_patches_x):
                start_y = y * stride[0]
                start_x = x * stride[1]
                end_y = start_y + kernel_size
                end_x = start_x + kernel_size

                patch = {}
                padding_x = None
                padding_y = None

                for key, value in batch.items():
                    if "label" in key:
                        continue
                    if value.dim() == 4:
                        patch_value = value[:, :, start_y:end_y, start_x:end_x]
                        if padding_x is None and padding_y is None:
                            padding_x = kernel_size - patch_value.shape[3]
                            padding_y = kernel_size - patch_value.shape[2]
                        patch_value = torch.nn.functional.pad(patch_value, (0, padding_x, 0, padding_y))
                        patch[key] = patch_value
                    else:
                        patch[key] = value

                pred = model(patch)

                for key, value in pred.items():
                    if key not in preds:
                        preds[key] = torch.zeros((B, value.shape[1], H, W), dtype=value.dtype, device=device)

                    patch_pred = value * patch_pixel_weights

                    preds[key][:, :, start_y:end_y, start_x:end_x] += (
                        patch_pred[:, :, :kernel_size-padding_y, :kernel_size-padding_x]
                    )
                    accumulated_pixel_weights[start_y:end_y, start_x:end_x] += (
                        patch_pixel_weights[:kernel_size-padding_y, :kernel_size-padding_x]
                    )

        for key, value in preds.items():
            pred_value = value / accumulated_pixel_weights
            if self.logit_blur_kernel_size is not None:
                pred_value = gaussian_blur(pred_value, kernel_size=self.logit_blur_kernel_size)

            preds[key] = pred_value

        return preds
