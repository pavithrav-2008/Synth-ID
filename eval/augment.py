"""Shape-preserving, differentiable EoT augmentations (Expectation over Transformation).

Every function takes and returns a (B, 3, H, W) tensor of the *same* shape, so the codec
layer keeps the locked interface. Random parameters are drawn once per call and shared by
the whole batch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ._ops import clamp_ste, coin, quantize_8bit, rand_int, rand_uniform


@dataclass
class AugmentConfig:
    p_resized_crop: float = 0.5
    crop_scale: Tuple[float, float] = (0.7, 1.0)        # kept side fraction, then resized back
    p_rescale: float = 0.5
    rescale_range: Tuple[float, float] = (0.5, 1.0)     # downscale factor, then upscaled back
    p_shift: float = 0.5
    max_shift: int = 8                                   # pixels; breaks 8x8 DCT grid alignment
    p_screenshot: float = 0.15
    screenshot_scale: Tuple[float, float] = (0.8, 1.25)  # display zoom of the screenshot
    p_blur: float = 0.15
    blur_sigma: Tuple[float, float] = (0.3, 1.0)
    p_noise: float = 0.3
    noise_std: Tuple[float, float] = (0.0, 0.02)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "AugmentConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown augment keys: {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def resize(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    h, w = x.shape[-2:]
    if (h, w) == tuple(size):
        return x
    down = size[0] < h or size[1] < w
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=down)


def resized_crop(x: torch.Tensor, top: int, left: int, height: int, width: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    return resize(x[..., top:top + height, left:left + width], (h, w))


def rescale(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Resize by ``factor`` (antialiased when shrinking) and back to the original size."""
    h, w = x.shape[-2:]
    small = (max(1, round(h * factor)), max(1, round(w * factor)))
    return resize(resize(x, small), (h, w))


def shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Translate content down by ``dy`` and right by ``dx`` pixels (edge-replicated)."""
    if dy == 0 and dx == 0:
        return x
    h, w = x.shape[-2:]
    m = max(abs(dy), abs(dx))
    p = F.pad(x, (m, m, m, m), mode="replicate")
    return p[..., m - dy:m - dy + h, m - dx:m - dx + w]


def gaussian_kernel1d(sigma: float, device=None, dtype=torch.float32, radius: Optional[int] = None):
    r = radius if radius is not None else max(1, int(math.ceil(3.0 * sigma)))
    t = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    c = x.shape[1]
    k = gaussian_kernel1d(sigma, x.device, x.dtype)
    r = (k.numel() - 1) // 2
    x = F.pad(x, (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def add_noise(x: torch.Tensor, std: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    if std <= 0:
        return x
    if generator is None:
        n = torch.randn_like(x)
    else:
        n = torch.randn(x.shape, generator=generator, device=generator.device).to(x)
    return x + std * n


def screenshot(x: torch.Tensor, scale: float, gamma: float = 1.0, brightness: float = 0.0,
               contrast: float = 1.0) -> torch.Tensor:
    """Display at ``scale`` zoom, capture, slight colour drift, save as 8-bit PNG."""
    h, w = x.shape[-2:]
    shown = (max(1, round(h * scale)), max(1, round(w * scale)))
    y = resize(resize(x, shown), (h, w))
    y = clamp_ste(y, 1e-4, 1.0) ** gamma
    y = (y - 0.5) * contrast + 0.5 + brightness
    return quantize_8bit(y)


def random_augment(x: torch.Tensor, cfg: Optional[AugmentConfig] = None,
                   generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Apply a random chain of the augmentations above (order: crop, rescale, shift,
    screenshot, blur, noise). Output shape == input shape."""
    cfg = cfg or AugmentConfig()
    g = generator
    h, w = x.shape[-2:]
    if coin(cfg.p_resized_crop, g):
        s = rand_uniform(*cfg.crop_scale, g)
        ch, cw = max(1, min(h, round(h * s))), max(1, min(w, round(w * s)))
        x = resized_crop(x, rand_int(0, h - ch, g), rand_int(0, w - cw, g), ch, cw)
    if coin(cfg.p_rescale, g):
        x = rescale(x, rand_uniform(*cfg.rescale_range, g))
    if cfg.max_shift > 0 and coin(cfg.p_shift, g):
        x = shift(x, rand_int(-cfg.max_shift, cfg.max_shift, g), rand_int(-cfg.max_shift, cfg.max_shift, g))
    if coin(cfg.p_screenshot, g):
        x = screenshot(x, rand_uniform(*cfg.screenshot_scale, g), gamma=rand_uniform(0.9, 1.1, g),
                       brightness=rand_uniform(-0.02, 0.02, g), contrast=rand_uniform(0.95, 1.05, g))
    if coin(cfg.p_blur, g):
        x = gaussian_blur(x, rand_uniform(*cfg.blur_sigma, g))
    if coin(cfg.p_noise, g):
        x = add_noise(x, rand_uniform(*cfg.noise_std, g), g)
    return x
