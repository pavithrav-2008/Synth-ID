"""Image load/save helpers (tensors are (1,3,H,W) in [0,1])."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _center_crop_resize(img: Image.Image, size: Tuple[int, int]) -> Image.Image:
    th, tw = size
    w, h = img.size
    scale = max(tw / w, th / h)
    nw, nh = max(tw, round(w * scale)), max(th, round(h * scale))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - tw) // 2, (nh - th) // 2
    return img.crop((left, top, left + tw, top + th))


def load_image(path: Union[str, Path], size: Optional[Union[int, Tuple[int, int]]] = 512) -> torch.Tensor:
    """Load RGB image. size=int -> square center crop; (h,w) -> that size; None -> keep,
    but snap down to a multiple of 8 (VAE requirement)."""
    img = Image.open(path).convert("RGB")
    if size is None:
        w, h = img.size
        size = (h - h % 8, w - w % 8)
    elif isinstance(size, int):
        size = (size, size)
    img = _center_crop_resize(img, size)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def to_pil(x: torch.Tensor) -> Image.Image:
    arr = (x.detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def save_image(x: torch.Tensor, path: Union[str, Path], **pil_kwargs) -> None:
    """Save losslessly as PNG unless the extension says otherwise (pil_kwargs e.g. quality=75)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    to_pil(x).save(path, **pil_kwargs)


def list_images(path: Union[str, Path]) -> List[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXTS)
