"""Fish re-identification augmentations and feature-level regularizers.

This version is a conservative update of the augmentation module that already
reaches about 98.3% trajectory Rank-1.  The goal is not to replace a successful
pipeline with aggressive augmentation, but to address the failure modes seen
between S03 and S04:

  * exposure / white-balance shift between sessions;
  * broad specular glare that hides spots;
  * inconsistent sharpness and resampling;
  * small viewpoint and body-shape changes;
  * harmful fixed ROI masks, hard black padding, and destructive half-crops.

Main design choices
-------------------
1. Geometry is deliberately mild and only one geometry transform is selected.
2. Photometric transforms are grouped so several strong transforms are not
   stacked on the same sample.
3. Specular glare is elongated and softly blended instead of drawing saturated
   circular blobs.
4. CLAHE is applied only to luminance.
5. Aspect ratio is preserved with reflection padding.
6. PolygonSoftROI and RandomHalfCrop are retained for backward compatibility,
   but are disabled by default because they can destroy identity cues.
7. FDA remains available but uses conservative defaults.  Do not point
   ``style_dir`` to validation or test images in a strictly supervised study.

All OpenCV-dependent augmentations fail safely: when cv2 is unavailable they
become no-ops instead of crashing a DataLoader worker.
"""

from __future__ import annotations

import io
import math
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    _HAS_CV2 = False


# -----------------------------------------------------------------------------
# Constants and helpers
# -----------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _as_rgb(img: Image.Image) -> Image.Image:
    if not isinstance(img, Image.Image):
        img = transforms.ToPILImage()(img)
    return img.convert("RGB")


def _odd(value: int, minimum: int = 3) -> int:
    value = max(minimum, int(value))
    return value if value % 2 == 1 else value + 1


def _normalize_hw(size: int | Sequence[int]) -> tuple[int, int]:
    """Return ``(height, width)``.

    A scalar creates a square canvas.  A two-value sequence follows torchvision
    convention: ``(height, width)``.
    """

    if isinstance(size, int):
        return int(size), int(size)
    if len(size) != 2:
        raise ValueError(f"size must be an int or (height, width), got {size!r}")
    return int(size[0]), int(size[1])


class EnsureRGB:
    def __call__(self, img: Image.Image) -> Image.Image:
        return _as_rgb(img)


class RandomChoiceApply:
    """Apply exactly one transform from a list with probability ``p``.

    This is useful for fish ReID because independently stacking gamma, CLAHE,
    white-balance shift, FDA, and contrast jitter can create unrealistic images.
    """

    def __init__(
        self,
        transforms_list: Sequence,
        p: float = 1.0,
        weights: Optional[Sequence[float]] = None,
    ):
        if not transforms_list:
            raise ValueError("transforms_list cannot be empty")
        self.transforms = list(transforms_list)
        self.p = float(p)
        self.weights = None if weights is None else list(weights)
        if self.weights is not None and len(self.weights) != len(self.transforms):
            raise ValueError("weights and transforms_list must have equal length")

    def __call__(self, img):
        if random.random() > self.p:
            return img
        transform = random.choices(self.transforms, weights=self.weights, k=1)[0]
        return transform(img)


class ResizePad:
    """Aspect-preserving resize to a fixed canvas with reflection padding.

    Args:
        size: output ``(height, width)``. Recommended: ``(112, 256)``.
        pad_mode: ``reflect`` is recommended. Other supported values are
            ``edge``, ``constant``, and ``mean``.
        constant_value: RGB value used for constant padding.
    """

    def __init__(
        self,
        size: int | Sequence[int] = (112, 256),
        interpolation: InterpolationMode = InterpolationMode.BICUBIC,
        pad_mode: str = "reflect",
        constant_value: tuple[int, int, int] = (127, 127, 127),
    ):
        self.out_h, self.out_w = _normalize_hw(size)
        self.interpolation = interpolation
        self.pad_mode = str(pad_mode).lower()
        self.constant_value = tuple(int(v) for v in constant_value)

    def __call__(self, img: Image.Image) -> Image.Image:
        img = _as_rgb(img)
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError(f"invalid input image size: {(w, h)}")

        scale = min(self.out_w / w, self.out_h / h)
        new_w = max(1, min(self.out_w, int(round(w * scale))))
        new_h = max(1, min(self.out_h, int(round(h * scale))))
        resized = transforms.functional.resize(
            img,
            [new_h, new_w],
            interpolation=self.interpolation,
            antialias=True,
        )

        arr = np.asarray(resized)
        top = (self.out_h - new_h) // 2
        bottom = self.out_h - new_h - top
        left = (self.out_w - new_w) // 2
        right = self.out_w - new_w - left

        if top == bottom == left == right == 0:
            return resized

        mode = self.pad_mode
        try:
            if mode == "reflect":
                # np.reflect requires the pad to be smaller than the image axis.
                # Fall back to edge padding for unusually narrow inputs.
                if (
                    top >= new_h
                    or bottom >= new_h
                    or left >= new_w
                    or right >= new_w
                ):
                    mode = "edge"
                padded = np.pad(
                    arr,
                    ((top, bottom), (left, right), (0, 0)),
                    mode=mode,
                )
            elif mode == "edge":
                padded = np.pad(
                    arr,
                    ((top, bottom), (left, right), (0, 0)),
                    mode="edge",
                )
            elif mode == "mean":
                value = np.asarray(arr, dtype=np.float32).mean(axis=(0, 1))
                padded = np.empty((self.out_h, self.out_w, 3), dtype=np.uint8)
                padded[...] = np.clip(value, 0, 255).astype(np.uint8)
                padded[top : top + new_h, left : left + new_w] = arr
            elif mode == "constant":
                padded = np.empty((self.out_h, self.out_w, 3), dtype=np.uint8)
                padded[...] = np.asarray(self.constant_value, dtype=np.uint8)
                padded[top : top + new_h, left : left + new_w] = arr
            else:
                raise ValueError(f"unsupported pad_mode: {self.pad_mode!r}")
        except Exception:
            padded = np.pad(
                arr,
                ((top, bottom), (left, right), (0, 0)),
                mode="edge",
            )

        return Image.fromarray(padded)


# -----------------------------------------------------------------------------
# Feature-level style mixing
# -----------------------------------------------------------------------------


class MixStyle(nn.Module):
    """Mix instance-wise mean/std across the batch during training.

    Conservative defaults are used because the input augmentation already
    contains session-style perturbations.
    """

    def __init__(self, p: float = 0.4, alpha: float = 0.3, eps: float = 1e-6):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or x.ndim != 4 or x.size(0) < 2:
            return x
        if torch.rand((), device=x.device).item() > self.p:
            return x

        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        sig = torch.sqrt(var + self.eps)
        x_norm = (x - mu) / sig

        perm = torch.randperm(x.size(0), device=x.device)
        beta = torch.distributions.Beta(self.alpha, self.alpha)
        lam = beta.sample((x.size(0), 1, 1, 1)).to(device=x.device, dtype=x.dtype)

        mu_mix = lam * mu + (1.0 - lam) * mu[perm]
        sig_mix = lam * sig + (1.0 - lam) * sig[perm]
        return x_norm * sig_mix + mu_mix


# -----------------------------------------------------------------------------
# Identity-safe geometry
# -----------------------------------------------------------------------------


class RandomProjectiveForeshorten:
    """Mild homography that simulates small yaw or pitch changes."""

    def __init__(
        self,
        p: float = 0.12,
        perspective_strength: tuple[float, float] = (0.008, 0.025),
        mode: str = "auto",
        border: Optional[int] = None,
    ):
        self.p = float(p)
        self.smin, self.smax = map(float, perspective_strength)
        self.mode = str(mode)
        if border is None:
            border = cv2.BORDER_REFLECT_101 if _HAS_CV2 else 0
        self.border = border

    def __call__(self, img: Image.Image) -> Image.Image:
        if not _HAS_CV2 or random.random() > self.p:
            return img

        arr = np.asarray(_as_rgb(img))
        h, w = arr.shape[:2]
        if min(h, w) < 4:
            return img

        s = random.uniform(self.smin, self.smax) * min(h, w)
        src = np.float32(
            [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
        )

        mode = self.mode
        if mode == "auto":
            mode = "yaw" if random.random() < 0.70 else "pitch"

        if mode == "yaw":
            if random.random() < 0.5:
                dst = np.float32(
                    [
                        [0, 0.15 * s],
                        [w - 1 - s, 0],
                        [w - 1 - s, h - 1],
                        [0, h - 1 - 0.15 * s],
                    ]
                )
            else:
                dst = np.float32(
                    [
                        [s, 0],
                        [w - 1, 0.15 * s],
                        [w - 1, h - 1 - 0.15 * s],
                        [s, h - 1],
                    ]
                )
        elif mode == "pitch":
            if random.random() < 0.5:
                dst = np.float32(
                    [
                        [0.15 * s, 0],
                        [w - 1 - 0.15 * s, 0],
                        [w - 1, h - 1 - s],
                        [0, h - 1 - s],
                    ]
                )
            else:
                dst = np.float32(
                    [
                        [0, s],
                        [w - 1, s],
                        [w - 1 - 0.15 * s, h - 1],
                        [0.15 * s, h - 1],
                    ]
                )
        else:
            raise ValueError(f"mode must be auto, yaw, or pitch; got {mode!r}")

        matrix = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            arr,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=self.border,
        )
        return Image.fromarray(warped)


class RandomDepthGradientForeshorten:
    """Smooth spatial scale gradient that approximates mild depth change."""

    def __init__(
        self,
        p: float = 0.10,
        strength: tuple[float, float] = (0.015, 0.045),
        axis: str = "auto",
        border: Optional[int] = None,
    ):
        self.p = float(p)
        self.smin, self.smax = map(float, strength)
        self.axis = str(axis)
        if border is None:
            border = cv2.BORDER_REFLECT_101 if _HAS_CV2 else 0
        self.border = border

    def __call__(self, img: Image.Image) -> Image.Image:
        if not _HAS_CV2 or random.random() > self.p:
            return img

        arr = np.asarray(_as_rgb(img))
        h, w = arr.shape[:2]
        strength = random.uniform(self.smin, self.smax)
        axis = self.axis
        if axis == "auto":
            axis = "x" if random.random() < 0.8 else "y"

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = xx / max(1, w - 1) if axis == "x" else yy / max(1, h - 1)
        if random.random() < 0.5:
            t = 1.0 - t

        scale = 1.0 + strength * (2.0 * t - 1.0)
        scale = np.clip(scale, 1.0 - strength, 1.0 + strength)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        map_x = cx + (xx - cx) / scale
        map_y = cy + (yy - cy) / scale

        warped = cv2.remap(
            arr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=self.border,
        )
        return Image.fromarray(warped)


class RandomUpperBodyBend:
    """Small smooth local bend without rearranging the complete spot pattern."""

    def __init__(
        self,
        p: float = 0.12,
        y0: tuple[float, float] = (0.08, 0.22),
        y1: tuple[float, float] = (0.50, 0.72),
        x0: tuple[float, float] = (0.00, 0.12),
        x1: tuple[float, float] = (0.88, 1.00),
        max_disp_frac: tuple[float, float] = (0.006, 0.018),
        wave_cycles: tuple[float, float] = (0.55, 0.90),
        feather_frac: float = 0.05,
    ):
        self.p = float(p)
        self.y0 = y0
        self.y1 = y1
        self.x0 = x0
        self.x1 = x1
        self.max_disp_frac = max_disp_frac
        self.wave_cycles = wave_cycles
        self.feather_frac = float(feather_frac)

    def __call__(self, img: Image.Image) -> Image.Image:
        if not _HAS_CV2 or random.random() > self.p:
            return img

        arr = np.asarray(_as_rgb(img))
        h, w = arr.shape[:2]
        minimum_axis = min(h, w)

        y0 = int(random.uniform(*self.y0) * h)
        y1 = int(random.uniform(*self.y1) * h)
        x0 = int(random.uniform(*self.x0) * w)
        x1 = int(random.uniform(*self.x1) * w)
        if y1 <= y0 + 2 or x1 <= x0 + 2:
            return img

        amplitude = random.uniform(*self.max_disp_frac) * minimum_axis
        cycles = random.uniform(*self.wave_cycles)
        sign = -1.0 if random.random() < 0.5 else 1.0

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx - x0) / max(1.0, float(x1 - x0))
        yn = (yy - y0) / max(1.0, float(y1 - y0))

        mask = np.zeros((h, w), dtype=np.float32)
        mask[y0:y1, x0:x1] = 1.0
        feather = _odd(int(self.feather_frac * minimum_axis))
        mask = cv2.GaussianBlur(mask, (feather, feather), 0)

        y_window = np.sin(np.clip(yn, 0.0, 1.0) * math.pi)
        x_curve = np.sin(2.0 * math.pi * cycles * np.clip(xn, 0.0, 1.0))
        dy = sign * amplitude * x_curve * y_window
        dx = 0.10 * sign * amplitude * x_curve * (y_window - 0.5)

        warped = cv2.remap(
            arr,
            xx + dx * mask,
            yy + dy * mask,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return Image.fromarray(warped)


class PolygonSoftROI:
    """Legacy fixed polygon attenuation.

    Disabled by default.  A fixed polygon can create a session-independent
    spatial cue and can hide useful spots when crop geometry changes.
    """

    def __init__(
        self,
        p: float = 0.0,
        alpha_min: float = 0.70,
        alpha_max: float = 0.90,
        blur_ksize: int = 21,
    ):
        self.p = float(p)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.blur_ksize = _odd(blur_ksize)

    def __call__(self, img: Image.Image) -> Image.Image:
        if not _HAS_CV2 or random.random() > self.p:
            return img

        arr = np.asarray(_as_rgb(img)).astype(np.float32)
        h, w = arr.shape[:2]
        polygon = np.array(
            [
                [0, int(h * 0.70)],
                [int(w * 0.50), int(h * 0.20)],
                [w - 1, int(h * 0.05)],
                [w - 1, h - 1],
                [0, h - 1],
            ],
            dtype=np.int32,
        )
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(mask, [polygon], 1.0)
        mask = cv2.GaussianBlur(mask, (self.blur_ksize, self.blur_ksize), 0)
        alpha = random.uniform(self.alpha_min, self.alpha_max)
        scale = alpha + (1.0 - alpha) * mask
        return Image.fromarray(np.clip(arr * scale[..., None], 0, 255).astype(np.uint8))


class RandomHalfCrop:
    """Legacy partial crop, disabled by default.

    If explicitly enabled, the new defaults retain at least 85% of the image,
    unlike the old 50-80% crop that could remove identity-defining spots.
    """

    def __init__(
        self,
        p: float = 0.0,
        min_keep: float = 0.85,
        max_keep: float = 0.98,
        resample=Image.Resampling.BICUBIC,
    ):
        self.p = float(p)
        self.min_keep = float(min_keep)
        self.max_keep = float(max_keep)
        self.resample = resample

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        img = _as_rgb(img)
        w, h = img.size
        keep = random.uniform(self.min_keep, self.max_keep)

        if random.random() < 0.75:  # fish is mainly horizontal
            new_w = max(1, int(w * keep))
            offset = random.randint(0, max(0, w - new_w))
            box = (offset, 0, offset + new_w, h)
        else:
            new_h = max(1, int(h * keep))
            offset = random.randint(0, max(0, h - new_h))
            box = (0, offset, w, offset + new_h)

        return img.crop(box).resize((w, h), self.resample)


# -----------------------------------------------------------------------------
# Photometric session shift
# -----------------------------------------------------------------------------


class RandomGamma:
    """Moderate gamma and gain perturbation."""

    def __init__(
        self,
        gamma_min: float = 0.80,
        gamma_max: float = 1.25,
        gain_min: float = 0.90,
        gain_max: float = 1.10,
        p: float = 1.0,
    ):
        self.gmin = float(gamma_min)
        self.gmax = float(gamma_max)
        self.kmin = float(gain_min)
        self.kmax = float(gain_max)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        img = _as_rgb(img)
        gamma = random.uniform(self.gmin, self.gmax)
        gain = random.uniform(self.kmin, self.kmax)
        inv_gamma = 1.0 / gamma
        lut = [
            int(np.clip(((i / 255.0) ** inv_gamma) * 255.0 * gain, 0, 255))
            for i in range(256)
        ]
        return img.point(lut * 3)


class RandomCLAHE:
    """Apply CLAHE only to luminance, preserving chromatic spot information."""

    def __init__(
        self,
        p: float = 1.0,
        clip_limit: tuple[float, float] = (1.2, 2.6),
        tile_grid_sizes: Sequence[int] = (6, 8, 10),
    ):
        self.p = float(p)
        self.clip_min, self.clip_max = map(float, clip_limit)
        self.tile_grid_sizes = tuple(int(v) for v in tile_grid_sizes)

    def __call__(self, img: Image.Image) -> Image.Image:
        if not _HAS_CV2 or random.random() > self.p:
            return img
        arr = np.asarray(_as_rgb(img))
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        grid = random.choice(self.tile_grid_sizes)
        clahe = cv2.createCLAHE(
            clipLimit=random.uniform(self.clip_min, self.clip_max),
            tileGridSize=(grid, grid),
        )
        l_channel = clahe.apply(l_channel)
        out = cv2.merge((l_channel, a_channel, b_channel))
        out = cv2.cvtColor(out, cv2.COLOR_LAB2RGB)
        return Image.fromarray(out)


class RandomWhiteBalance:
    """Mild channel-gain shift that simulates session white-balance changes."""

    def __init__(
        self,
        p: float = 1.0,
        red_gain: tuple[float, float] = (0.90, 1.10),
        green_gain: tuple[float, float] = (0.94, 1.08),
        blue_gain: tuple[float, float] = (0.90, 1.12),
        preserve_luminance: bool = True,
    ):
        self.p = float(p)
        self.red_gain = red_gain
        self.green_gain = green_gain
        self.blue_gain = blue_gain
        self.preserve_luminance = bool(preserve_luminance)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.asarray(_as_rgb(img)).astype(np.float32)
        gains = np.asarray(
            [
                random.uniform(*self.red_gain),
                random.uniform(*self.green_gain),
                random.uniform(*self.blue_gain),
            ],
            dtype=np.float32,
        )
        if self.preserve_luminance:
            gains /= float(np.mean(gains) + 1e-8)
        out = np.clip(arr * gains[None, None, :], 0, 255).astype(np.uint8)
        return Image.fromarray(out)


class RandomAquaticTint:
    """Simulate a mild green/blue water or tank color cast."""

    def __init__(self, p: float = 0.20, strength: float = 0.08):
        self.p = float(p)
        self.strength = float(strength)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.asarray(_as_rgb(img)).astype(np.float32)
        tint = np.asarray(
            [
                1.0 - random.uniform(0.0, self.strength),
                1.0 + random.uniform(0.0, self.strength * 0.7),
                1.0 + random.uniform(0.0, self.strength),
            ],
            dtype=np.float32,
        )
        tint /= float(np.mean(tint) + 1e-8)
        return Image.fromarray(np.clip(arr * tint, 0, 255).astype(np.uint8))


class RandomIlluminationGradient:
    """Apply a controlled smooth directional and radial illumination field."""

    def __init__(
        self,
        p: float = 0.22,
        strength: tuple[float, float] = (0.82, 1.20),
    ):
        self.p = float(p)
        self.smin, self.smax = map(float, strength)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        img = _as_rgb(img)
        w, h = img.size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx / max(1, w - 1)) - 0.5
        yn = (yy / max(1, h - 1)) - 0.5

        theta = random.uniform(0.0, 2.0 * math.pi)
        direction = xn * math.cos(theta) + yn * math.sin(theta)
        direction /= float(np.max(np.abs(direction)) + 1e-8)

        cx = random.uniform(-0.25, 0.25)
        cy = random.uniform(-0.25, 0.25)
        radius = np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)
        radius /= float(radius.max() + 1e-8)

        directional_amp = random.uniform(0.08, 0.22)
        radial_amp = random.uniform(-0.12, 0.12)
        global_gain = random.uniform(self.smin, self.smax)
        field = global_gain * (
            1.0 + directional_amp * direction + radial_amp * (1.0 - radius)
        )
        field = np.clip(field, 0.65, 1.45)

        arr = np.asarray(img).astype(np.float32)
        out = np.clip(arr * field[..., None], 0, 255).astype(np.uint8)
        return Image.fromarray(out)


# -----------------------------------------------------------------------------
# Tank and capture artifacts
# -----------------------------------------------------------------------------


class RandomSpecularHighlights:
    """Soft elongated glare patches that partially obscure the spot pattern.

    Unlike the original version, this transform uses relative dimensions and
    alpha blending.  It does not add fully saturated circular blobs.
    """

    def __init__(
        self,
        p: float = 0.20,
        n_min: int = 1,
        n_max: int = 2,
        major_axis_frac: tuple[float, float] = (0.10, 0.32),
        minor_axis_frac: tuple[float, float] = (0.025, 0.10),
        opacity: tuple[float, float] = (0.12, 0.42),
        blur_frac: tuple[float, float] = (0.015, 0.05),
        warm_probability: float = 0.18,
        # Backward-compatible aliases used by the previous data.py.
        # ``radius`` is interpreted in pixels. ``strength`` is mapped to a
        # conservative alpha-blending opacity rather than additive saturation.
        radius: Optional[tuple[float, float]] = None,
        strength: Optional[tuple[float, float]] = None,
    ):
        self.p = float(p)
        self.n_min = int(n_min)
        self.n_max = int(n_max)
        if self.n_min < 1:
            raise ValueError("n_min must be >= 1")
        if self.n_max < self.n_min:
            raise ValueError("n_max must be >= n_min")

        self.major_axis_frac = tuple(map(float, major_axis_frac))
        self.minor_axis_frac = tuple(map(float, minor_axis_frac))
        self.opacity = tuple(map(float, opacity))
        self.blur_frac = tuple(map(float, blur_frac))
        self.warm_probability = float(warm_probability)

        self.legacy_radius = None if radius is None else tuple(map(float, radius))
        self.legacy_strength = None if strength is None else tuple(map(float, strength))

        if self.legacy_radius is not None:
            if len(self.legacy_radius) != 2 or self.legacy_radius[0] <= 0:
                raise ValueError("radius must be a positive (min, max) tuple")
            if self.legacy_radius[1] < self.legacy_radius[0]:
                raise ValueError("radius maximum must be >= radius minimum")

        if self.legacy_strength is not None:
            if len(self.legacy_strength) != 2:
                raise ValueError("strength must be a (min, max) tuple")
            if self.legacy_strength[1] < self.legacy_strength[0]:
                raise ValueError("strength maximum must be >= strength minimum")

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        arr = np.asarray(_as_rgb(img)).astype(np.float32)
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        combined_mask = np.zeros((h, w), dtype=np.float32)

        count = random.randint(self.n_min, self.n_max)
        for _ in range(count):
            cx = random.uniform(0.05 * w, 0.95 * w)
            # Glare in the observed failures often appears around the lower half.
            cy = random.uniform(0.20 * h, 0.90 * h)
            if self.legacy_radius is not None:
                # Previous implementation used a pixel radius. Convert it to
                # an elongated glare footprint while preserving that API.
                legacy_radius = random.uniform(*self.legacy_radius)
                major = max(1.0, legacy_radius)
                minor = max(1.0, 0.35 * legacy_radius)
            else:
                major = random.uniform(*self.major_axis_frac) * w
                minor = random.uniform(*self.minor_axis_frac) * h

            angle = random.uniform(-35.0, 35.0) * math.pi / 180.0

            cos_a, sin_a = math.cos(angle), math.sin(angle)
            x_rot = (xx - cx) * cos_a + (yy - cy) * sin_a
            y_rot = -(xx - cx) * sin_a + (yy - cy) * cos_a
            gaussian = np.exp(
                -0.5
                * (
                    (x_rot / max(1.0, major)) ** 2
                    + (y_rot / max(1.0, minor)) ** 2
                )
            )
            combined_mask = np.maximum(combined_mask, gaussian)

        if _HAS_CV2:
            blur = _odd(int(random.uniform(*self.blur_frac) * min(h, w)))
            combined_mask = cv2.GaussianBlur(combined_mask, (blur, blur), 0)

        if self.legacy_strength is not None:
            # Legacy strength was an additive intensity factor, often 0.7-1.0.
            # Directly using it as alpha would erase the spot pattern. Map it
            # conservatively to approximately 0.10-0.40 opacity.
            legacy_strength = float(
                np.clip(random.uniform(*self.legacy_strength), 0.0, 1.0)
            )
            opacity = 0.10 + 0.30 * legacy_strength
        else:
            opacity = random.uniform(*self.opacity)

        alpha = opacity * combined_mask[..., None]
        if random.random() < self.warm_probability:
            highlight = np.asarray([255.0, 246.0, 225.0], dtype=np.float32)
        else:
            highlight = np.asarray([255.0, 255.0, 255.0], dtype=np.float32)

        out = arr * (1.0 - alpha) + highlight[None, None, :] * alpha
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


class RandomJPEGCompression:
    def __init__(
        self,
        min_quality: int = 78,
        max_quality: int = 98,
        p: float = 1.0,
    ):
        self.min_quality = int(min_quality)
        self.max_quality = int(max_quality)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        img = _as_rgb(img)
        quality = random.randint(self.min_quality, self.max_quality)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality, optimize=False)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB").copy()


class RandomDownUpScale:
    """Simulate moderate resolution loss without erasing the spot pattern."""

    def __init__(
        self,
        p: float = 1.0,
        min_scale: float = 0.72,
        max_scale: float = 0.94,
        resample_down=Image.Resampling.BICUBIC,
        resample_up=Image.Resampling.BICUBIC,
    ):
        self.p = float(p)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.resample_down = resample_down
        self.resample_up = resample_up

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        img = _as_rgb(img)
        w, h = img.size
        scale = random.uniform(self.min_scale, self.max_scale)
        down_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        small = img.resize(down_size, self.resample_down)
        return small.resize((w, h), self.resample_up)


class RandomMotionBlur:
    def __init__(
        self,
        p: float = 1.0,
        kernel_size: tuple[int, int] = (3, 5),
        max_angle_deg: int = 180,
    ):
        self.p = float(p)
        self.kmin, self.kmax = kernel_size
        self.max_angle = math.radians(max_angle_deg)

    @staticmethod
    def _anti_aliased_line_kernel(kernel_size: int, angle_rad: float) -> np.ndarray:
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = (kernel_size - 1) / 2.0
        vx, vy = math.cos(angle_rad), math.sin(angle_rad)

        for t in np.linspace(-center, center, num=kernel_size * 4):
            x = center + t * vx
            y = center + t * vy
            ix, iy = int(np.floor(x)), int(np.floor(y))
            dx, dy = x - ix, y - iy
            for ox in (0, 1):
                for oy in (0, 1):
                    xi, yi = ix + ox, iy + oy
                    if 0 <= xi < kernel_size and 0 <= yi < kernel_size:
                        weight = (1.0 - abs(dx - ox)) * (1.0 - abs(dy - oy))
                        if weight > 0:
                            kernel[yi, xi] += weight

        total = float(kernel.sum())
        if total <= 1e-8:
            kernel[kernel_size // 2, :] = 1.0
            total = float(kernel.sum())
        return kernel / total

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        img = _as_rgb(img)
        kmin, kmax = _odd(self.kmin), _odd(self.kmax)
        if kmax < kmin:
            kmax = kmin
        kernel_size = random.randrange(kmin, kmax + 1, 2)
        kernel = self._anti_aliased_line_kernel(
            kernel_size, random.uniform(0.0, self.max_angle)
        )
        flat = [float(v) for v in kernel.reshape(-1)]
        try:
            return img.filter(
                ImageFilter.Kernel(
                    size=(kernel_size, kernel_size),
                    kernel=flat,
                    scale=float(sum(flat)),
                )
            )
        except Exception:
            return img


class AddGaussianNoise:
    def __init__(
        self,
        sigma_min: float = 0.0,
        sigma_max: float = 0.018,
        p: float = 0.08,
    ):
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return tensor
        std = random.uniform(self.sigma_min, self.sigma_max)
        return torch.clamp(tensor + torch.randn_like(tensor) * std, 0.0, 1.0)


class UnsharpPIL:
    def __init__(
        self,
        radius: float = 1.0,
        percent: int = 105,
        threshold: int = 3,
        p: float = 1.0,
    ):
        self.radius = float(radius)
        self.percent = int(percent)
        self.threshold = int(threshold)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        return _as_rgb(img).filter(
            ImageFilter.UnsharpMask(
                radius=self.radius,
                percent=self.percent,
                threshold=self.threshold,
            )
        )


# -----------------------------------------------------------------------------
# Fourier Domain Adaptation
# -----------------------------------------------------------------------------


class RandomFDA:
    """Conservative Fourier Domain Adaptation.

    Important: in a strictly supervised evaluation, ``style_dir`` must contain
    only training-domain images.  Using S04 validation/test images as style
    donors changes the experimental protocol and may constitute leakage.
    """

    def __init__(
        self,
        p: float = 0.15,
        L_min: float = 0.01,
        L_max: float = 0.045,
        alpha_min: float = 0.30,
        alpha_max: float = 0.70,
        style_dir: Optional[str] = None,
        bank_size: int = 128,
        resample=Image.Resampling.BICUBIC,
    ):
        self.p = float(p)
        self.L_min = float(L_min)
        self.L_max = float(L_max)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.style_dir = style_dir
        self.resample = resample
        self.bank: deque[np.ndarray] = deque(maxlen=int(bank_size))

        if style_dir is not None and os.path.isdir(style_dir):
            self.style_paths = [
                os.path.join(style_dir, filename)
                for filename in os.listdir(style_dir)
                if filename.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
                )
            ]
        else:
            self.style_paths = None

    @staticmethod
    def _pil_to_np(img: Image.Image) -> np.ndarray:
        return np.asarray(_as_rgb(img)).astype(np.float32) / 255.0

    @staticmethod
    def _np_to_pil(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))

    @staticmethod
    def _fft(img_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        amplitudes, phases = [], []
        for channel in range(img_np.shape[2]):
            frequency = np.fft.fftshift(np.fft.fft2(img_np[..., channel]))
            amplitudes.append(np.abs(frequency))
            phases.append(np.angle(frequency))
        return np.stack(amplitudes, axis=-1), np.stack(phases, axis=-1)

    @staticmethod
    def _ifft(amplitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
        output = np.zeros_like(amplitude, dtype=np.float32)
        for channel in range(amplitude.shape[2]):
            shifted = amplitude[..., channel] * np.exp(1j * phase[..., channel])
            image_back = np.fft.ifft2(np.fft.ifftshift(shifted))
            output[..., channel] = np.real(image_back)
        return np.clip(output, 0.0, 1.0)

    def _choose_style_np(self, size_hw: tuple[int, int]) -> Optional[np.ndarray]:
        h, w = size_hw
        if self.style_paths:
            path = random.choice(self.style_paths)
            try:
                with Image.open(path) as style_image:
                    style = style_image.convert("RGB").resize((w, h), self.resample)
                    return self._pil_to_np(style)
            except Exception:
                pass

        if self.bank:
            amplitude = random.choice(self.bank).copy()
            amp_h, amp_w, channels = amplitude.shape
            if (amp_h, amp_w) != (h, w):
                resized = np.zeros((h, w, channels), dtype=np.float32)
                for channel in range(channels):
                    logged = Image.fromarray(np.log(amplitude[..., channel] + 1e-8))
                    logged = logged.resize((w, h), self.resample)
                    resized[..., channel] = np.exp(np.asarray(logged, dtype=np.float32))
                amplitude = resized
            random_phase = np.random.uniform(
                -math.pi, math.pi, size=amplitude.shape
            ).astype(np.float32)
            return self._ifft(amplitude, random_phase)

        return None

    def __call__(self, img: Image.Image) -> Image.Image:
        img = _as_rgb(img)
        if random.random() > self.p:
            self._maybe_store(img)
            return img

        h, w = img.size[1], img.size[0]
        style_np = self._choose_style_np((h, w))
        if style_np is None:
            self._maybe_store(img)
            return img

        source_np = self._pil_to_np(img)
        source_amp, source_phase = self._fft(source_np)
        target_amp, _ = self._fft(style_np)

        length = random.uniform(self.L_min, self.L_max)
        half_band = max(1, int(min(h, w) * length))
        center_h, center_w = h // 2, w // 2
        h1 = max(0, center_h - half_band)
        h2 = min(h, center_h + half_band + 1)
        w1 = max(0, center_w - half_band)
        w2 = min(w, center_w + half_band + 1)

        alpha = random.uniform(self.alpha_min, self.alpha_max)
        mixed_amp = source_amp.copy()
        mixed_amp[h1:h2, w1:w2, :] = (
            (1.0 - alpha) * source_amp[h1:h2, w1:w2, :]
            + alpha * target_amp[h1:h2, w1:w2, :]
        )

        output = self._np_to_pil(self._ifft(mixed_amp, source_phase))
        self._maybe_store(img)
        return output

    def _maybe_store(self, img: Image.Image) -> None:
        amplitude, _ = self._fft(self._pil_to_np(img))
        self.bank.append(amplitude)


# -----------------------------------------------------------------------------
# Legacy utility augmentation
# -----------------------------------------------------------------------------


class RandomRGBChannelSwap:
    """Legacy channel permutation, disabled by default.

    Full channel swapping is generally unrealistic for this dataset and can
    remove useful color information.
    """

    def __init__(self, p: float = 0.0, permutations=None):
        self.permutations = permutations or [
            (1, 0, 2),
            (2, 1, 0),
            (0, 2, 1),
            (1, 2, 0),
            (2, 0, 1),
        ]
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        img = _as_rgb(img)
        channels = list(img.split())
        i, j, k = random.choice(self.permutations)
        return Image.merge("RGB", (channels[i], channels[j], channels[k]))


# -----------------------------------------------------------------------------
# Recommended transform builders
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FishAugmentConfig:
    """Conservative defaults for the S03 -> future-session ReID setting."""

    image_size: tuple[int, int] = (112, 256)  # (height, width)
    use_fda: bool = True
    fda_style_dir: Optional[str] = None
    use_mixstyle: bool = True
    normalize: bool = True
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD


def build_train_transform(
    image_size: int | Sequence[int] = (112, 256),
    *,
    fda_style_dir: Optional[str] = None,
    use_fda: bool = True,
    normalize: bool = True,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build the recommended conservative training pipeline.

    ``image_size`` follows torchvision order: ``(height, width)``.

    The pipeline intentionally chooses only one transform from each strong
    family.  This preserves the successful baseline while targeting the visual
    failure modes rather than maximizing augmentation diversity.
    """

    geometry = RandomChoiceApply(
        [
            RandomProjectiveForeshorten(p=1.0),
            RandomDepthGradientForeshorten(p=1.0),
            RandomUpperBodyBend(p=1.0),
        ],
        p=0.22,
        weights=[0.45, 0.25, 0.30],
    )

    photometric = RandomChoiceApply(
        [
            RandomGamma(p=1.0),
            RandomCLAHE(p=1.0),
            RandomWhiteBalance(p=1.0),
            transforms.ColorJitter(
                brightness=0.22,
                contrast=0.25,
                saturation=0.16,
                hue=0.025,
            ),
        ],
        p=0.72,
        weights=[0.28, 0.26, 0.24, 0.22],
    )

    degradation = RandomChoiceApply(
        [
            RandomDownUpScale(p=1.0),
            RandomMotionBlur(p=1.0),
            RandomJPEGCompression(p=1.0),
        ],
        p=0.20,
        weights=[0.45, 0.20, 0.35],
    )

    pipeline = [
        EnsureRGB(),
        geometry,
        photometric,
        RandomIlluminationGradient(p=0.22),
        RandomAquaticTint(p=0.16, strength=0.07),
        RandomSpecularHighlights(p=0.20),
    ]

    if use_fda:
        pipeline.append(
            RandomFDA(
                p=0.12,
                style_dir=fda_style_dir,
                L_min=0.01,
                L_max=0.04,
                alpha_min=0.30,
                alpha_max=0.65,
            )
        )

    pipeline.extend(
        [
            degradation,
            ResizePad(size=image_size, pad_mode="reflect"),
            transforms.ToTensor(),
            AddGaussianNoise(p=0.07, sigma_max=0.015),
        ]
    )

    if normalize:
        pipeline.append(transforms.Normalize(mean=tuple(mean), std=tuple(std)))

    return transforms.Compose(pipeline)


def build_eval_transform(
    image_size: int | Sequence[int] = (112, 256),
    *,
    normalize: bool = True,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic validation/test transform."""

    pipeline = [
        EnsureRGB(),
        ResizePad(size=image_size, pad_mode="reflect"),
        transforms.ToTensor(),
    ]
    if normalize:
        pipeline.append(transforms.Normalize(mean=tuple(mean), std=tuple(std)))
    return transforms.Compose(pipeline)


def build_clahe_eval_transform(
    image_size: int | Sequence[int] = (112, 256),
    *,
    normalize: bool = True,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic CLAHE branch for optional raw + CLAHE embedding fusion."""

    pipeline = [
        EnsureRGB(),
        RandomCLAHE(p=1.0, clip_limit=(2.0, 2.0), tile_grid_sizes=(8,)),
        ResizePad(size=image_size, pad_mode="reflect"),
        transforms.ToTensor(),
    ]
    if normalize:
        pipeline.append(transforms.Normalize(mean=tuple(mean), std=tuple(std)))
    return transforms.Compose(pipeline)


def fuse_raw_clahe_embeddings(
    raw_embedding: torch.Tensor,
    clahe_embedding: torch.Tensor,
    raw_weight: float = 0.65,
) -> torch.Tensor:
    """Fuse raw and CLAHE embeddings and L2-normalize the result.

    A 0.65 / 0.35 weighting is safer than equal weighting because the original
    branch already performs strongly and CLAHE can exaggerate noise in a small
    number of images.
    """

    raw_weight = float(raw_weight)
    if not 0.0 <= raw_weight <= 1.0:
        raise ValueError("raw_weight must be between 0 and 1")
    fused = raw_weight * raw_embedding + (1.0 - raw_weight) * clahe_embedding
    return F.normalize(fused, p=2, dim=-1)


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "EnsureRGB",
    "RandomChoiceApply",
    "ResizePad",
    "MixStyle",
    "RandomProjectiveForeshorten",
    "RandomDepthGradientForeshorten",
    "RandomUpperBodyBend",
    "PolygonSoftROI",
    "RandomHalfCrop",
    "RandomGamma",
    "RandomCLAHE",
    "RandomWhiteBalance",
    "RandomAquaticTint",
    "RandomIlluminationGradient",
    "RandomSpecularHighlights",
    "RandomJPEGCompression",
    "RandomDownUpScale",
    "RandomMotionBlur",
    "AddGaussianNoise",
    "UnsharpPIL",
    "RandomFDA",
    "RandomRGBChannelSwap",
    "FishAugmentConfig",
    "build_train_transform",
    "build_eval_transform",
    "build_clahe_eval_transform",
    "fuse_raw_clahe_embeddings",
]