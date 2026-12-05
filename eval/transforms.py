"""Real (non-differentiable) attacks used for evaluation: codecs, geometry, re-upload chains, purifiers.

Every transform maps a CPU tensor (3, H, W) in [0, 1] to a CPU tensor in [0, 1]. Codec and
resampling steps go through Pillow (libjpeg / libwebp), i.e. the real encoders, not the proxy.
All outputs keep the original size except ``crop_*`` (centre crop to a multiple of 8) and the
diffusion purifier (which floors the size to a multiple of 8).
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

import numpy as np
import torch
from PIL import Image, ImageFilter, features

from .augment import gaussian_blur

BICUBIC = Image.Resampling.BICUBIC
HAS_WEBP = bool(features.check("webp"))


# ---------------------------------------------------------------- tensor <-> PIL / bytes
def to_pil(x: torch.Tensor) -> Image.Image:
    arr = (x.detach().float().clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(np.ascontiguousarray(arr))


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.array(img.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def encode(x: torch.Tensor, fmt: str, quality: Optional[int] = None) -> bytes:
    """Encode with Pillow. JPEG uses baseline 4:2:0 and the standard IJG tables."""
    img, buf, fmt = to_pil(x), io.BytesIO(), fmt.upper()
    if fmt == "JPEG":
        img.save(buf, "JPEG", quality=int(quality), subsampling=2)
    elif fmt == "WEBP":
        img.save(buf, "WEBP", quality=int(quality), method=4)
    elif fmt == "PNG":
        img.save(buf, "PNG")
    else:
        raise ValueError(f"unsupported format {fmt}")
    return buf.getvalue()


def decode(data: bytes) -> torch.Tensor:
    with Image.open(io.BytesIO(data)) as img:
        return pil_to_tensor(img)


def jpeg_roundtrip(x: torch.Tensor, quality: int) -> torch.Tensor:
    return decode(encode(x, "JPEG", quality))


def webp_roundtrip(x: torch.Tensor, quality: int) -> torch.Tensor:
    return decode(encode(x, "WEBP", quality))


def resize_to(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return pil_to_tensor(to_pil(x).resize((w, h), BICUBIC))


def rescale_roundtrip(x: torch.Tensor, factor: float) -> torch.Tensor:
    h, w = x.shape[-2:]
    small = resize_to(x, max(1, round(h * factor)), max(1, round(w * factor)))
    return resize_to(small, h, w)


def quantize(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(0, 1) * 255.0).round() / 255.0


# ---------------------------------------------------------------- registry
@dataclass(frozen=True)
class Transform:
    name: str
    family: str               # curves group transforms of one family by ``param``
    param: Optional[float]
    fn: Callable[[torch.Tensor], torch.Tensor]
    kind: str = "codec"       # identity | codec | geometric | chain | purifier

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


def identity() -> Transform:
    return Transform("identity", "identity", None, lambda x: x, "identity")


def jpeg(q: int) -> Transform:
    return Transform(f"jpeg_q{q}", "jpeg", float(q), lambda x: jpeg_roundtrip(x, q), "codec")


def webp(q: int) -> Transform:
    return Transform(f"webp_q{q}", "webp", float(q), lambda x: webp_roundtrip(x, q), "codec")


def rescale(f: float) -> Transform:
    return Transform(f"rescale_{f:g}", "rescale", float(f), lambda x: rescale_roundtrip(x, f), "geometric")


def crop(f: float) -> Transform:
    def fn(x):
        h, w = x.shape[-2:]
        ch, cw = max(8, int(h * f) // 8 * 8), max(8, int(w * f) // 8 * 8)
        top, left = (h - ch) // 2, (w - cw) // 2
        return x[:, top:top + ch, left:left + cw].clone()
    return Transform(f"crop_{f:g}", "crop", float(f), fn, "geometric")


def blur(sigma: float) -> Transform:
    return Transform(f"blur_s{sigma:g}", "blur", float(sigma),
                     lambda x: quantize(gaussian_blur(x[None], sigma)[0]), "purifier")


def jpeg_blur(q: int = 75, sigma: float = 1.0) -> Transform:
    return Transform(f"jpeg{q}_blur_s{sigma:g}", "jpeg_blur", None,
                     lambda x: quantize(gaussian_blur(jpeg_roundtrip(x, q)[None], sigma)[0]), "purifier")


def median3() -> Transform:
    return Transform("median3", "median", None,
                     lambda x: pil_to_tensor(to_pil(x).filter(ImageFilter.MedianFilter(3))), "purifier")


def _social_upload(x):      # platform downsizes to 75 %, JPEG Q80; viewer/attacker upsizes back
    h, w = x.shape[-2:]
    small = jpeg_roundtrip(resize_to(x, round(h * 0.75), round(w * 0.75)), 80)
    return resize_to(small, h, w)


def _reupload_chain(x):     # JPEG Q90 -> halve -> JPEG Q75 -> upsize back (two platforms)
    h, w = x.shape[-2:]
    y = resize_to(jpeg_roundtrip(x, 90), round(h * 0.5), round(w * 0.5))
    return resize_to(jpeg_roundtrip(y, 75), h, w)


def _screenshot(x):         # shown at 125 % zoom, captured, scaled back, saved as PNG
    h, w = x.shape[-2:]
    return resize_to(resize_to(x, round(h * 1.25), round(w * 1.25)), h, w)


def chains() -> List[Transform]:
    return [
        Transform("double_jpeg_90_70", "chain", None, lambda x: jpeg_roundtrip(jpeg_roundtrip(x, 90), 70), "chain"),
        Transform("social_upload", "chain", None, _social_upload, "chain"),
        Transform("reupload_chain", "chain", None, _reupload_chain, "chain"),
        Transform("screenshot", "chain", None, _screenshot, "chain"),
    ]


def diffusion(purifier: Callable[[torch.Tensor], torch.Tensor], strength: float) -> Transform:
    """Wrap a batched [0,1] image->image model (e.g. ``models.Img2Img``) as a purifier attack."""
    def fn(x):
        with torch.no_grad():
            return quantize(purifier(x[None], strength=strength)[0].float().cpu())
    return Transform(f"diffusion_s{strength:g}", "diffusion", float(strength), fn, "purifier")


def default_suite(jpeg_qualities: Iterable[int] = (30, 40, 50, 60, 70, 75, 80, 90, 95),
                  webp_qualities: Iterable[int] = (50, 75, 90),
                  rescale_factors: Iterable[float] = (0.5, 0.75),
                  crop_fractions: Iterable[float] = (0.5, 0.75, 0.9),
                  blur_sigmas: Iterable[float] = (0.5, 1.0, 2.0),
                  include_chains: bool = True, include_purifiers: bool = True,
                  diffusion_purifier: Optional[Callable] = None,
                  diffusion_strengths: Iterable[float] = (0.1, 0.2), **_ignored) -> List[Transform]:
    """The standard attack list. Extra keyword arguments (other ``eval:`` config keys) are ignored."""
    ts = [identity()] + [jpeg(int(q)) for q in jpeg_qualities]
    if HAS_WEBP:
        ts += [webp(int(q)) for q in webp_qualities]
    ts += [rescale(float(f)) for f in rescale_factors] + [crop(float(f)) for f in crop_fractions]
    if include_chains:
        ts += chains()
    if include_purifiers:
        ts += [blur(float(s)) for s in blur_sigmas] + [jpeg_blur(), median3()]
        if diffusion_purifier is not None:
            ts += [diffusion(diffusion_purifier, float(s)) for s in diffusion_strengths]
    return ts
