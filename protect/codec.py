"""Codec hook between the perturbed image and the encoder.

Shared interface (locked with Person B):
    codec_layer(x: Tensor, quality: Optional[float] = None) -> Tensor
    x is (B, 3, H, W) in [0, 1]; output is in [0, 1] and differentiable w.r.t. x.

Until Person B delivers `codec_layer`, `identity_codec` is the stub.
"""
from __future__ import annotations

import importlib
from typing import Callable, Optional

import torch

CodecFn = Callable[..., torch.Tensor]


def identity_codec(x: torch.Tensor, quality: Optional[float] = None) -> torch.Tensor:
    """No-compression stub with the same signature as Person B's codec_layer."""
    return x


def load_codec(spec: str | None) -> CodecFn:
    """Resolve a codec from a string.

    "identity" / None / ""  -> identity_codec
    "package.module:attr"   -> imported callable, e.g. "eval.codec:codec_layer"
    """
    if spec in (None, "", "identity"):
        return identity_codec
    if ":" not in spec:
        raise ValueError(f"Codec spec must be 'identity' or 'module:attr', got {spec!r}")
    mod_name, attr = spec.split(":", 1)
    fn = getattr(importlib.import_module(mod_name), attr)
    if not callable(fn):
        raise TypeError(f"{spec} is not callable")
    return fn
