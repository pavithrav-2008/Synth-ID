"""Perceptual masks (workflow step 2): where the signal can hide.

Image / video: texture (local luma contrast) plus a chroma term, normalised to [floor, 1].
Flat sky and skin get a fraction of the budget, edges and foliage get all of it.
Audio: a smoothed spectral envelope of the host, so the watermark sits a fixed number of dB
below the music/speech in every time-frequency cell (simultaneous masking).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def luma(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8/float in 0..255 -> (H, W) float32 luma."""
    return rgb.astype(np.float32) @ LUMA


def image_mask(rgb: np.ndarray, floor: float = 0.35, sigma: float = 3.0) -> np.ndarray:
    """(H, W) float32 in [floor, 1]. 1 = fully textured, floor = perfectly flat region."""
    rgb = rgb.astype(np.float32)
    y = luma(rgb)
    mean = ndimage.gaussian_filter(y, sigma)
    std = np.sqrt(np.maximum(ndimage.gaussian_filter(y * y, sigma) - mean ** 2, 0.0))
    # chroma variation also hides luma-preserving changes (eyes are less sensitive there)
    cb = rgb[..., 2] - y
    cr = rgb[..., 0] - y
    cstd = np.sqrt(np.maximum(ndimage.gaussian_filter(cb * cb + cr * cr, sigma)
                              - ndimage.gaussian_filter(cb, sigma) ** 2
                              - ndimage.gaussian_filter(cr, sigma) ** 2, 0.0))
    t = std + 0.25 * cstd
    # Weber-style: changes are less visible in very dark / very bright areas too
    t = t + 0.05 * np.abs(mean - 128.0)
    m = np.clip(t / 12.0, 0.0, 1.0)              # ~12/255 local contrast saturates the mask
    m = ndimage.gaussian_filter(m, 2.0)          # no hard mask edges
    return (floor + (1.0 - floor) * m).astype(np.float32)


def audio_envelope(x: np.ndarray, n_fft: int = 512, hop: int = 128, t_smooth: int = 5,
                   f_smooth: int = 5):
    """Smoothed STFT magnitude of a mono signal. Returns (stft, envelope) with matching shapes."""
    _, _, z = signal.stft(x, nperseg=n_fft, noverlap=n_fft - hop, boundary="even", padded=True)
    env = ndimage.uniform_filter(np.abs(z), size=(f_smooth, t_smooth), mode="nearest")
    return z, env
