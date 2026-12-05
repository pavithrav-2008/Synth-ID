"""Stand-ins so Person B can work before Person A's ``protect()`` exists (overview section 13)."""
from __future__ import annotations

from typing import Callable, Optional

import torch


def fake_protect(media: torch.Tensor, eps: float = 8 / 255, codec: Optional[Callable] = None, *,
                 seed: int = 0) -> torch.Tensor:
    """Same signature as ``protect(media, eps, codec=codec_layer)``: adds i.i.d. uniform noise in
    [-eps, eps] (fixed seed). ``codec`` is accepted and ignored. Also the random-noise baseline:
    a real protector must beat it at the same eps."""
    g = torch.Generator().manual_seed(seed)
    delta = (torch.rand(media.shape, generator=g) * 2 - 1) * eps
    return (media + delta.to(media)).clamp(0, 1)
