"""Differentiable compression layer: Person B's half of the shared interface.

Locked interface (SRS 2.1, overview section 13)::

    codec_layer(x: Tensor, quality: Optional[float] = None) -> Tensor

``x`` is a float tensor in [0, 1] with shape (B, 3, H, W), any H and W. The result has the
same shape, dtype and device, lies in [0, 1], and gradients flow through it.

* ``quality=None``: training mode (Expectation over Transformation). Each sample gets a random
  JPEG quality in [30, 95], and random shape-preserving augmentations run first (crop, rescale,
  8x8-grid shift, screenshot resave, blur, noise, and sometimes an earlier JPEG pass to mimic
  chained re-uploads).
* ``quality=q``: deterministic JPEG at quality ``q`` (scalar or one value per sample), no
  augmentation.

Optional keyword-only extras: ``augment=`` forces augmentation on/off, ``generator=`` makes the
randomness reproducible. ``identity_codec`` is the no-compression stub for baselines.

The JPEG simulation follows libjpeg (what Pillow and OpenCV use) step by step: 8-bit input,
JFIF RGB->YCbCr, 4:2:0 box downsampling, edge-replicated padding to whole MCUs, 8x8
orthonormal DCT, IJG quality scaling of the Annex K tables, quantisation, IDCT, clipping,
"fancy" (bilinear) chroma upsampling and 8-bit output. Every rounding/clipping step is exact in
the forward pass and straight-through in the backward pass (``rounding="cubic"`` switches the
coefficient rounding to the Shin & Song polynomial instead).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ops import clamp_ste, no_autocast, quantize_8bit, round_cubic, round_ste
from .augment import AugmentConfig, random_augment

Quality = Optional[Union[float, int, Sequence[float], torch.Tensor]]

Q_MIN, Q_MAX = 30.0, 95.0

# ITU-T T.81 Annex K tables, natural (row-major) order; row = vertical frequency.
LUMA_QTABLE = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
CHROMA_QTABLE = torch.tensor([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99]] + [[99] * 8] * 4, dtype=torch.float32)


def _dct_matrix(n: int = 8) -> torch.Tensor:
    k = torch.arange(n, dtype=torch.float64)
    m = torch.cos((2 * k[None, :] + 1) * k[:, None] * math.pi / (2 * n)) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m.float()


_DCT = _dct_matrix()
_RGB2YCC = torch.tensor([[0.299, 0.587, 0.114],
                         [-0.168736, -0.331264, 0.5],
                         [0.5, -0.418688, -0.081312]])
_YCC2RGB = torch.tensor([[1.0, 0.0, 1.402],
                         [1.0, -0.344136, -0.714136],
                         [1.0, 1.772, 0.0]])
_YCC_OFFSET = torch.tensor([0.0, 128.0, 128.0])
_ROUNDERS = {"ste": round_ste, "cubic": round_cubic}


def quality_to_qtables(quality: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """IJG quality scaling (libjpeg ``jpeg_set_quality``, baseline-forced): (B,) -> 2 x (B, 8, 8)."""
    q = quality.to(torch.float32).clamp(1.0, 100.0)
    scale = torch.where(q < 50, torch.floor(5000.0 / q), 200.0 - 2.0 * q)[:, None, None]
    luma = torch.floor((LUMA_QTABLE.to(q.device)[None] * scale + 50.0) / 100.0).clamp(1.0, 255.0)
    chroma = torch.floor((CHROMA_QTABLE.to(q.device)[None] * scale + 50.0) / 100.0).clamp(1.0, 255.0)
    return luma, chroma


def _quality_tensor(quality: Quality, batch: int, device) -> torch.Tensor:
    if isinstance(quality, torch.Tensor):
        q = quality.detach().to(device=device, dtype=torch.float32).flatten()
    elif isinstance(quality, (int, float)):
        q = torch.full((batch,), float(quality), device=device)
    else:
        q = torch.tensor([float(v) for v in quality], device=device)
    if q.numel() == 1:
        q = q.expand(batch)
    if q.numel() != batch:
        raise ValueError(f"got {q.numel()} quality values for a batch of {batch}")
    if not bool(((q >= 1) & (q <= 100)).all()):
        raise ValueError("JPEG quality must be in [1, 100]")
    return q


def _blockify(x: torch.Tensor) -> torch.Tensor:  # (B, H, W) -> (B, H/8, W/8, 8, 8)
    b, h, w = x.shape
    return x.reshape(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)


def _unblockify(x: torch.Tensor) -> torch.Tensor:  # (B, H/8, W/8, 8, 8) -> (B, H, W)
    b, hb, wb = x.shape[:3]
    return x.permute(0, 1, 3, 2, 4).reshape(b, hb * 8, wb * 8)


def _pixels(x: torch.Tensor) -> torch.Tensor:  # clip + round to 8-bit sample values (0..255)
    return round_ste(clamp_ste(x, 0.0, 255.0))


def _code_plane(plane: torch.Tensor, qtable: torch.Tensor, rnd) -> torch.Tensor:
    """Encode + decode one component plane (B, H, W) in 0..255, H and W multiples of 8."""
    d = _DCT.to(plane)
    coef = d @ _blockify(plane - 128.0) @ d.T
    qt = qtable[:, None, None]                        # (B, 1, 1, 8, 8)
    coef = rnd(coef / qt) * qt
    return _pixels(_unblockify(d.T @ coef @ d) + 128.0)


def diff_jpeg(x: torch.Tensor, quality: Quality, subsampling: str = "420",
              rounding: str = "ste") -> torch.Tensor:
    """Differentiable JPEG encode+decode round trip of a (B, 3, H, W) tensor in [0, 1]."""
    if x.dim() != 4 or x.shape[1] != 3:
        raise ValueError(f"expected a (B, 3, H, W) tensor, got shape {tuple(x.shape)}")
    if subsampling not in ("420", "444"):
        raise ValueError("subsampling must be '420' or '444'")
    if rounding not in _ROUNDERS:
        raise ValueError(f"rounding must be one of {sorted(_ROUNDERS)}")
    rnd = _ROUNDERS[rounding]
    in_dtype = x.dtype
    b, _, h, w = x.shape
    luma_q, chroma_q = quality_to_qtables(_quality_tensor(quality, b, x.device))

    with no_autocast(x.device.type):
        px = quantize_8bit(x.float()) * 255.0           # the 8-bit image that gets saved
        mcu = 16 if subsampling == "420" else 8
        ph, pw = (-h) % mcu, (-w) % mcu
        if ph or pw:
            px = F.pad(px, (0, pw, 0, ph), mode="replicate")
        off = _YCC_OFFSET.to(px)[None, :, None, None]
        ycc = _pixels(torch.einsum("ij,bjhw->bihw", _RGB2YCC.to(px), px) + off)

        chroma = ycc[:, 1:]
        if subsampling == "420":
            chroma = round_ste(F.avg_pool2d(chroma, 2))
        y = _code_plane(ycc[:, 0], luma_q, rnd)
        cb = _code_plane(chroma[:, 0], chroma_q, rnd)
        cr = _code_plane(chroma[:, 1], chroma_q, rnd)
        chroma = torch.stack([cb, cr], 1)
        if subsampling == "420":
            chroma = _pixels(F.interpolate(chroma, scale_factor=2, mode="bilinear", align_corners=False))

        ycc = torch.cat([y[:, None], chroma], 1)
        rgb = torch.einsum("ij,bjhw->bihw", _YCC2RGB.to(px), ycc - off)[:, :, :h, :w]
        out = _pixels(rgb) / 255.0
    return out.to(in_dtype)


@dataclass
class CodecConfig:
    quality_range: Tuple[float, float] = (Q_MIN, Q_MAX)
    subsampling: str = "420"
    rounding: str = "ste"
    p_double_jpeg: float = 0.25          # earlier JPEG pass before augmentations (re-upload chain)
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "CodecConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown codec keys: {sorted(unknown)}")
        if "quality_range" in d:
            d["quality_range"] = tuple(float(v) for v in d["quality_range"])
        d["augment"] = AugmentConfig.from_dict(d.get("augment"))
        return cls(**d)


class CodecLayer(nn.Module):
    """Configurable version of :func:`codec_layer` (same call signature).

    Example for Person A's ablations: ``protect(x, eps, codec=CodecLayer(CodecConfig(quality_range=(50, 95))))``.
    """

    def __init__(self, config: Optional[CodecConfig] = None, generator: Optional[torch.Generator] = None):
        super().__init__()
        self.config = config or CodecConfig()
        lo, hi = self.config.quality_range
        if not 1 <= lo <= hi <= 100:
            raise ValueError("quality_range must satisfy 1 <= low <= high <= 100")
        self.generator = generator

    def _random_quality(self, n: int, g: Optional[torch.Generator]) -> torch.Tensor:
        lo, hi = self.config.quality_range
        dev = g.device if g is not None else torch.device("cpu")
        return lo + (hi - lo) * torch.rand(n, generator=g, device=dev)

    def forward(self, x: torch.Tensor, quality: Quality = None, *, augment: Optional[bool] = None,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
        cfg = self.config
        g = generator if generator is not None else self.generator
        do_augment = (quality is None) if augment is None else augment
        if quality is None:
            quality = self._random_quality(x.shape[0], g)
        if do_augment:
            if torch.rand((), generator=g, device=g.device if g is not None else "cpu") < cfg.p_double_jpeg:
                x = diff_jpeg(x, self._random_quality(x.shape[0], g), cfg.subsampling, cfg.rounding)
            x = random_augment(x, cfg.augment, g)
        return diff_jpeg(x, quality, cfg.subsampling, cfg.rounding)


_DEFAULT_LAYER = CodecLayer()


def codec_layer(x: torch.Tensor, quality: Quality = None, *, augment: Optional[bool] = None,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Locked interface. See the module docstring."""
    return _DEFAULT_LAYER(x, quality, augment=augment, generator=generator)


def identity_codec(x: torch.Tensor, quality: Quality = None, **_) -> torch.Tensor:
    """No-compression stub with the same signature (isolates attack problems from codec problems)."""
    return x
