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
import math
import numpy as np
import torch
import random
import torchvision.transforms.v2 as transforms

from PIL.Image import Palette


def random_crop_rot_flip(input_dict,
                         crop_size=None,
                         crop_scale=(1.0, 1.0),
                         rotate=True,
                         flip=True):

    scaled_crop_size = None
    crop_left = None
    crop_top = None
    k_rot = random.randint(0, 3)
    do_flip = random.random() < 0.5 if flip else False

    output_dict = {}

    for key in input_dict:
        output_dict[key] = input_dict[key]

        if key not in ["r", "g", "b", "nir", "dsm"] and "label" not in key and "aux" not in key:
            continue

        crop = output_dict[key]
        if crop_size is not None:
            if scaled_crop_size is None:
                scaled_crop_size = round(crop_size / random.uniform(*crop_scale))
                image_shape = crop.shape
                crop_left = random.randint(0, image_shape[2] - scaled_crop_size)
                crop_top = random.randint(0, image_shape[1] - scaled_crop_size)
            crop = transforms.functional.crop(crop, crop_top, crop_left, scaled_crop_size, scaled_crop_size)

        crop = torch.rot90(crop, k_rot, [1, 2]) if rotate else crop
        crop = transforms.functional.hflip(crop) if do_flip else crop

        output_dict[key] = crop

    return output_dict


def color_jitter(x, brightness=None, contrast=None, saturation=None, hue=None):
    brightness_range = [max(0, 1 - brightness), 1 + brightness] if brightness is not None else None
    contrast_range = [max(0, 1 - contrast), 1 + contrast] if contrast is not None else None
    saturation_range = [max(0, 1 - saturation), 1 + saturation] if saturation is not None else None
    hue_range = [-hue, hue] if hue is not None else None
    function_order, brightness_param, contrast_param, saturation_param, hue_param = transforms.ColorJitter.get_params(
        brightness_range, contrast_range, saturation_range, hue_range
    )
    for func_id in function_order:
        if func_id == 0 and brightness_param is not None:
            x = transforms.functional.adjust_brightness(x, brightness_param)
        elif func_id == 1 and contrast_param is not None:
            x = transforms.functional.adjust_contrast(x, contrast_param)
        elif func_id == 2 and saturation_param is not None:
            x = transforms.functional.adjust_saturation(x, saturation_param)
        elif func_id == 3 and hue_param is not None:
            x = transforms.functional.adjust_hue(x, hue_param)
    return x


def random_color_jitter(input_dict, brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8):
    if random.random() >= p:
        return input_dict

    rgb = None
    if "r" in input_dict and "g" in input_dict and "b" in input_dict:
        rgb = torch.concatenate([input_dict["r"], input_dict["g"], input_dict["b"]], dim=0)

    output_dict = {}

    for key in input_dict:
        if key in ["r", "g", "b"] and rgb is not None:
            continue

        output_dict[key] = input_dict[key]

        if key in ["r", "g", "b", "nir"]:
            output_dict[key] = color_jitter(output_dict[key], brightness=brightness, contrast=contrast)

    if rgb is not None:
        rgb = color_jitter(rgb, brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)

        output_dict["r"] = rgb[0:1]
        output_dict["g"] = rgb[1:2]
        output_dict["b"] = rgb[2:3]

    return output_dict


def random_gaussian_blur(input_dict, p=0.5, kernel_size=9, sigma=(0.1, 2.0)):
    if random.random() >= p:
        return input_dict

    output_dict = {}

    rgb_sigma = None
    if "r" in input_dict and "g" in input_dict and "b" in input_dict:
        rgb_sigma = random.uniform(*sigma)

    for key in input_dict:
        output_dict[key] = input_dict[key]

        if key in ["r", "g", "b", "nir", "dsm"]:
            if rgb_sigma is not None and key in ["r", "g", "b"]:
                sampled_sigma = rgb_sigma
            else:
                sampled_sigma = random.uniform(*sigma)
            output_dict[key] = transforms.functional.gaussian_blur(output_dict[key],
                                                                   kernel_size=kernel_size,
                                                                   sigma=sampled_sigma)

    return output_dict


def random_gaussian_noise(input_dict, p=0.5, sigma=(0.0, 0.1)):
    if random.random() >= p:
        return input_dict

    output_dict = {}

    rgb_sigma = None
    if "r" in input_dict and "g" in input_dict and "b" in input_dict:
        rgb_sigma = random.uniform(*sigma)

    for key in input_dict:
        output_dict[key] = input_dict[key]

        if key in ["r", "g", "b", "nir", "dsm"]:
            if rgb_sigma is not None and key in ["r", "g", "b"]:
                sampled_sigma = rgb_sigma
            else:
                sampled_sigma = random.uniform(*sigma)

            image = output_dict[key]
            image_dtype = image.dtype
            image_min = image.min()
            image_max = image.max()
            image = (image - image_min) / (image_max - image_min) if image_max != image_min else image.to(float)
            transformed = transforms.functional.gaussian_noise(image, sigma=sampled_sigma, clip=True)
            out_image = (transformed * (image_max - image_min) + image_min) if image_max != image_min else transformed
            output_dict[key] = out_image.to(image_dtype)

    return output_dict


def random_palettize(input_dict, p=0.5, min_colors=256, max_colors=256):
    assert max_colors <= 256
    if random.random() >= p:
        return input_dict

    output_dict = {}

    rgb = None
    if "r" in input_dict and "g" in input_dict and "b" in input_dict:
        rgb = torch.concatenate([input_dict["r"], input_dict["g"], input_dict["b"]], dim=0)

    for key in input_dict:
        if key in ["r", "g", "b"] and rgb is not None:
            continue
        output_dict[key] = input_dict[key]

    if rgb is not None:
        n_colors = random.randint(min_colors, max_colors)
        pil_image = transforms.functional.to_pil_image(rgb)
        pil_image = pil_image.convert("P", palette=Palette.ADAPTIVE, colors=n_colors).convert("RGB")
        rgb = transforms.functional.pil_to_tensor(pil_image)

        output_dict["r"] = rgb[0:1]
        output_dict["g"] = rgb[1:2]
        output_dict["b"] = rgb[2:3]

    return output_dict


def random_jpeg_compression(input_dict, p=0.5, quality=(80, 100)):
    if random.random() >= p:
        return input_dict

    output_dict = {}

    rgb = None
    if "r" in input_dict and "g" in input_dict and "b" in input_dict:
        rgb = torch.concatenate([input_dict["r"], input_dict["g"], input_dict["b"]], dim=0)

    for key in input_dict:
        if key in ["r", "g", "b"] and rgb is not None:
            continue
        output_dict[key] = input_dict[key]

        if key in ["r", "g", "b", "nir"]:
            sampled_quality = random.randint(*quality)
            output_dict[key] = transforms.functional.jpeg(input_dict[key], quality=sampled_quality)

    if rgb is not None:
        sampled_quality = random.randint(*quality)
        rgb = transforms.functional.jpeg(rgb, quality=sampled_quality)

        output_dict["r"] = rgb[0:1]
        output_dict["g"] = rgb[1:2]
        output_dict["b"] = rgb[2:3]

    return output_dict


def get_mask(image_size, min_patch_size=4, max_patch_size=10000, min_num_patches=5, max_num_patches=10, max_aspect_ratio=0.5):
    num_patches = random.randint(min_num_patches, max_num_patches)
    mask = np.zeros(image_size, dtype=bool)
    for i in range(num_patches):
        patch_size = random.uniform(min_patch_size, max_patch_size)
        aspect_ratio = random.uniform(max_aspect_ratio, 1)
        if random.random() >= 0.5:
            aspect_ratio = 1 / aspect_ratio
        h = round(math.sqrt(patch_size) * aspect_ratio)
        w = round(math.sqrt(patch_size) / aspect_ratio)

        top = random.randint(0, image_size[0] - h)
        left = random.randint(0, image_size[1] - w)

        mask[top:min(top+h, image_size[0]), left:min(left+w, image_size[1])] = True

    return mask


def random_mask(input_dict,
                p=0.5,
                min_patch_size=4,
                max_patch_size_relative=10000,
                min_num_patches=5,
                max_num_patches=10,
                max_aspect_ratio=0.5,
                fill_value=0):

    if random.random() >= p:
        return input_dict

    output_dict = {}

    mask = None

    for key in input_dict:
        output_dict[key] = input_dict[key]

        if key in ["r", "g", "b", "nir", "dsm", "aux_discrete_non_overlap_mask"]:
            if mask is None:
                image_size = input_dict[key].shape[-2:]
                mask = get_mask(image_size,
                                min_patch_size=min_patch_size,
                                max_patch_size=max_patch_size_relative*image_size[0]*image_size[1],
                                min_num_patches=min_num_patches,
                                max_num_patches=max_num_patches,
                                max_aspect_ratio=max_aspect_ratio)

            image = output_dict[key]
            if fill_value == "random":
                if image.dtype == torch.bool:
                    fill_value = 0
                else:
                    fill_value = torch.tensor(random.random() * (image.max() - image.min()) + image.min(),
                                              device=image.device,
                                              dtype=image.dtype)
            image[:, mask] = fill_value
            output_dict[key] = image

    return output_dict


class Augmentation:
    def __init__(self, cfg):
        self.crop_size = cfg.crop_size
        self.crop_scale = cfg.crop_scale
        self.rotate = cfg.rotate
        self.flip = cfg.flip

        self.color_jitter_prob = cfg.color_jitter.probability
        self.color_jitter_brightness = cfg.color_jitter.brightness
        self.color_jitter_contrast = cfg.color_jitter.contrast
        self.color_jitter_saturation = cfg.color_jitter.saturation
        self.color_jitter_hue = cfg.color_jitter.hue

        self.gaussian_blur_prob = cfg.gaussian_blur.probability
        self.gaussian_blur_kernel_size = cfg.gaussian_blur.kernel_size
        self.gaussian_blur_sigma = cfg.gaussian_blur.sigma

        self.gaussian_noise_prob = cfg.gaussian_noise.probability
        self.gaussian_noise_sigma = cfg.gaussian_noise.sigma

        self.palettize_prob = cfg.palettize.probability
        self.palettize_min_colors = cfg.palettize.min_colors
        self.palettize_max_colors = cfg.palettize.max_colors

        self.jpeg_prob = cfg.jpeg.probability
        self.jpeg_quality = cfg.jpeg.quality

        self.mask_prob = cfg.mask.probability
        self.mask_min_patch_size = cfg.mask.min_patch_size
        self.mask_max_patch_size_relative = cfg.mask.max_patch_size_relative
        self.mask_min_num_patches = cfg.mask.min_num_patches
        self.mask_max_num_patches = cfg.mask.max_num_patches
        self.mask_max_aspect_ratio = cfg.mask.max_aspect_ratio
        self.mask_fill_value = cfg.mask.fill_value

    def __call__(self, sample_dict):
        out_dict = random_crop_rot_flip(sample_dict, self.crop_size, self.crop_scale, self.rotate, self.flip)
        out_dict = random_color_jitter(out_dict,
                                       brightness=self.color_jitter_brightness,
                                       contrast=self.color_jitter_contrast,
                                       saturation=self.color_jitter_saturation,
                                       hue=self.color_jitter_hue,
                                       p=self.color_jitter_prob)
        out_dict = random_gaussian_blur(out_dict,
                                        p=self.gaussian_blur_prob,
                                        kernel_size=self.gaussian_blur_kernel_size,
                                        sigma=self.gaussian_blur_sigma)
        out_dict = random_gaussian_noise(out_dict,
                                         p=self.gaussian_noise_prob,
                                         sigma=self.gaussian_noise_sigma)

        palette_not_jpeg = False
        if self.palettize_prob == 0 and self.jpeg_prob != 0:
            palette_not_jpeg = False
        elif self.palettize_prob != 0 and self.jpeg_prob == 0:
            palette_not_jpeg = True
        elif self.palettize_prob != 0 and self.jpeg_prob != 0:
            palette_not_jpeg = random.random() >= 0.5

        if palette_not_jpeg:
            out_dict = random_palettize(out_dict,
                                        p=self.palettize_prob,
                                        min_colors=self.palettize_min_colors,
                                        max_colors=self.palettize_max_colors)
        else:
            out_dict = random_jpeg_compression(out_dict,
                                               p=self.jpeg_prob,
                                               quality=self.jpeg_quality)

        out_dict = random_mask(out_dict,
                               p=self.mask_prob,
                               min_patch_size=self.mask_min_patch_size,
                               max_patch_size_relative=self.mask_max_patch_size_relative,
                               min_num_patches=self.mask_min_num_patches,
                               max_num_patches=self.mask_max_num_patches,
                               max_aspect_ratio=self.mask_max_aspect_ratio,
                               fill_value=self.mask_fill_value)

        return out_dict
