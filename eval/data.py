"""Datasets yielding (3, H, W) float tensors in [0, 1]."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .transforms import pil_to_tensor

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def resize_center_crop(img: Image.Image, size: int) -> Image.Image:
    """Resize the short side to ``size`` (bicubic) and centre-crop to ``size`` x ``size``."""
    w, h = img.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.Resampling.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    return img.crop((left, top, left + size, top + size))


class ImageFolder(Dataset):
    """All images under ``root`` (recursive, sorted by path). ``size=None`` keeps native size."""

    def __init__(self, root, size: Optional[int] = 512, max_images: Optional[int] = None):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"image folder not found: {self.root}")
        paths = sorted(p for p in self.root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            raise FileNotFoundError(f"no images ({', '.join(sorted(IMAGE_EXTS))}) under {self.root}")
        self.paths = paths[:max_images] if max_images else paths
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
        if self.size:
            img = resize_center_crop(img, self.size)
        return pil_to_tensor(img)


class SyntheticImages(Dataset):
    """Deterministic, download-free test images (smooth colour fields, stripes, edges, grain).
    For smoke tests only; real conclusions need real photos in ``data/images``."""

    def __init__(self, n: int = 4, size: int = 256, seed: int = 0):
        self.n, self.size, self.seed = n, size, seed

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        if not 0 <= i < self.n:
            raise IndexError(i)
        g = torch.Generator().manual_seed(self.seed * 100003 + i)
        s = self.size
        img = F.interpolate(torch.rand(1, 3, 6, 6, generator=g), size=(s, s), mode="bicubic",
                            align_corners=False)[0]
        yy, xx = torch.meshgrid(torch.linspace(0, 1, s), torch.linspace(0, 1, s), indexing="ij")
        theta = float(torch.rand((), generator=g)) * math.pi
        freq = 4 + 20 * float(torch.rand((), generator=g))
        stripes = torch.sin(2 * math.pi * freq * (xx * math.cos(theta) + yy * math.sin(theta)))
        img = img + 0.12 * stripes * torch.rand(3, 1, 1, generator=g)
        for _ in range(3):                                   # hard-edged rectangles
            y0, x0 = (torch.rand(2, generator=g) * s * 0.7).long().tolist()
            hh, ww = (torch.rand(2, generator=g) * s * 0.3 + 8).long().tolist()
            img[:, y0:y0 + hh, x0:x0 + ww] = torch.rand(3, 1, 1, generator=g)
        img = img + 0.02 * torch.randn(3, s, s, generator=g)  # sensor-like grain
        return (img.clamp(0, 1) * 255).round() / 255
