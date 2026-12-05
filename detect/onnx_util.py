"""Shared helpers for ONNX classifiers."""

from __future__ import annotations

import numpy as np


def to_prob(out: np.ndarray, fake_index: int = 1, activation: str = "auto") -> np.ndarray:
    """Turn model output of shape (N, C) or (N,) into P(fake) per row."""
    out = np.asarray(out, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.shape[-1] == 1:
        v = out[:, 0]
        if activation == "prob" or (activation == "auto" and v.min() >= 0 and v.max() <= 1):
            p = v
        else:
            p = 1.0 / (1.0 + np.exp(-v))
        return p if fake_index == 1 else 1.0 - p
    if activation == "prob" or (
        activation == "auto" and out.min() >= 0 and np.allclose(out.sum(-1), 1.0, atol=1e-3)
    ):
        probs = out
    else:
        z = out - out.max(-1, keepdims=True)
        e = np.exp(z)
        probs = e / e.sum(-1, keepdims=True)
    return probs[:, fake_index]


def make_session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    providers = [p for p in ("CoreMLExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
                 if p in ort.get_available_providers()]
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)
