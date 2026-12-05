"""Small differentiable helpers shared by the codec, augmentations and metrics."""
from __future__ import annotations

import contextlib
from typing import Optional

import torch


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Exact rounding in the forward pass, identity gradient in the backward pass."""
    return x + (torch.round(x) - x).detach()


def round_cubic(x: torch.Tensor) -> torch.Tensor:
    """Shin & Song (2017) DiffJPEG rounding: round(x) + (x - round(x))^3 (approximate forward)."""
    r = torch.round(x)
    return r + (x - r) ** 3


def clamp_ste(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Exact clamp in the forward pass, identity gradient in the backward pass."""
    return x + (x.clamp(lo, hi) - x).detach()


def quantize_8bit(x: torch.Tensor) -> torch.Tensor:
    """Snap [0, 1] values to the nearest 8-bit level (what saving a PNG does), STE gradient."""
    return round_ste(clamp_ste(x, 0.0, 1.0) * 255.0) / 255.0


def no_autocast(device_type: str):
    """Disable autocast so DCT/quantisation run in fp32 even inside an fp16 autocast region."""
    try:
        return torch.autocast(device_type=device_type, enabled=False)
    except (RuntimeError, ValueError):
        return contextlib.nullcontext()


def _rng_device(generator: Optional[torch.Generator]):
    return generator.device if generator is not None else torch.device("cpu")


def rand_uniform(lo: float, hi: float, generator: Optional[torch.Generator] = None) -> float:
    u = float(torch.rand((), generator=generator, device=_rng_device(generator)))
    return lo + (hi - lo) * u


def rand_int(lo: int, hi: int, generator: Optional[torch.Generator] = None) -> int:
    """Uniform integer in [lo, hi] (both inclusive)."""
    return int(torch.randint(lo, hi + 1, (1,), generator=generator, device=_rng_device(generator)))


def coin(p: float, generator: Optional[torch.Generator] = None) -> bool:
    if p <= 0:
        return False
    if p >= 1:
        return True
    return rand_uniform(0.0, 1.0, generator) < p


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
