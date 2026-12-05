"""Voice / audio owner-ID watermark: spread spectrum in the 1-3.5 kHz band, shaped by the host.

The workflow asks for 1-4 kHz; the top is set to 3.5 kHz so the mark also survives the
300-3400 Hz telephone band (8 kHz resampling, narrowband codecs, over-the-air calls).

Embedding (all signal design happens at a canonical 16 kHz, so any later resampling is undone
by resampling back to 16 kHz before detection):
    block  = sync PN + sum_i (+-1)_i * PN_i,  i = 0..107 coded bits, 8192 samples (0.51 s)
    tile the block over the whole clip (redundancy; a cut just shifts the phase)
    shape  : STFT(tile) * envelope(host) * 10^(snr_db/20)  -> the mark sits ``snr_db`` below the
             host in every time-frequency cell of the band (simultaneous masking; silence gets
             nothing), back to time domain, upsampled to the native rate, added to every channel.

Detection: 16 kHz mono -> divide the STFT by the received envelope (whitening undoes the host
shaping) -> fold modulo the block -> FFT correlation with the sync PN gives the offset ->
correlate with each bit PN -> Viterbi + CRC.
"""
from __future__ import annotations

from functools import lru_cache
from math import gcd
from typing import Dict

import numpy as np
from scipy import signal

from . import payload
from .masks import audio_envelope

SR = 16000
BLOCK = 8192
F_LO, F_HI = 1000.0, 3500.0
N_FFT, HOP = 512, 128
SYNC_SHARE = 0.25          # fraction of mark energy in the sync PN


def _rng(key: bytes, label: str) -> np.random.Generator:
    import hashlib
    seed = int.from_bytes(hashlib.sha256(key + b"|" + label.encode()).digest()[:16], "big")
    return np.random.Generator(np.random.PCG64(seed))


def _band(x: np.ndarray, lo: float = F_LO, hi: float = F_HI, sr: int = SR) -> np.ndarray:
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], 1 / sr)
    w = np.clip((f - lo + 100) / 200, 0, 1) * np.clip((hi + 100 - f) / 200, 0, 1)
    return np.fft.irfft(X * w, n=x.shape[-1], axis=-1)


@lru_cache(maxsize=4)
def carriers(key: bytes) -> np.ndarray:
    """(1 + N_CODED, BLOCK) unit-RMS band-limited PN sequences; row 0 is sync."""
    g = _rng(key, "audio-carriers")
    pn = _band(g.standard_normal((1 + payload.N_CODED, BLOCK)))
    return pn / pn.std(axis=1, keepdims=True)


@lru_cache(maxsize=16)
def block(key: bytes, tag: int) -> np.ndarray:
    pn = carriers(key)
    code = 2.0 * payload.encode_owner(tag) - 1.0
    data = (code[:, None] * pn[1:]).sum(0) / np.sqrt(payload.N_CODED)
    b = np.sqrt(SYNC_SHARE) * pn[0] + np.sqrt(1 - SYNC_SHARE) * data
    return b / b.std()


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return x
    g = gcd(src, dst)
    return signal.resample_poly(x, dst // g, src // g, axis=0)


def _to_mono16(x: np.ndarray, sr: int) -> np.ndarray:
    m = x.mean(axis=1) if x.ndim == 2 else x
    return _resample(m.astype(np.float64), sr, SR)


def watermark_signal(x: np.ndarray, sr: int, tag: int, key: bytes, snr_db: float = -18.0) -> np.ndarray:
    """Mark (n,) at the native rate for a host ``x`` of shape (n, channels) or (n,)."""
    host = _to_mono16(x, sr)
    n16 = len(host)
    tile = np.tile(block(key, tag), -(-n16 // BLOCK))[:n16]
    _, env = audio_envelope(host, N_FFT, HOP)
    _, _, zt = signal.stft(tile, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary="even", padded=True)
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    inband = (f >= F_LO) & (f <= F_HI)
    k = np.sqrt(np.mean(np.abs(zt[inband]) ** 2))            # typical |STFT| of the unit-RMS tile
    gain = 10.0 ** (snr_db / 20.0)
    _, w16 = signal.istft(zt * env[:, : zt.shape[1]] * (gain / k), nperseg=N_FFT, noverlap=N_FFT - HOP,
                          boundary=True)
    w16 = _band(np.pad(w16, (0, max(0, n16 - len(w16))))[:n16])
    w = _resample(w16, SR, sr)
    n = x.shape[0]
    return np.pad(w, (0, max(0, n - len(w))))[:n].astype(np.float32)


def embed(x: np.ndarray, sr: int, tag: int, key: bytes, snr_db: float = -18.0) -> np.ndarray:
    x2 = x if x.ndim == 2 else x[:, None]
    w = watermark_signal(x2, sr, tag, key, snr_db)
    out = np.clip(x2 + w[:, None], -1.0, 1.0).astype(np.float32)
    return out if x.ndim == 2 else out[:, 0]


def _whiten(y16: np.ndarray) -> np.ndarray:
    z, env = audio_envelope(y16, N_FFT, HOP)
    floor = 1e-3 * (np.median(env) + 1e-12)
    _, r = signal.istft(z / (env + floor), nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=True)
    r = _band(r[: len(y16)])
    # mute whitened silence (no mark there, only amplified noise)
    level = np.convolve(np.abs(y16), np.ones(HOP) / HOP, mode="same")
    r[level < 0.02 * np.percentile(level, 95)] = 0.0
    return r


def detect(x: np.ndarray, sr: int, key: bytes) -> Dict:
    y = _to_mono16(x, sr)
    if len(y) < BLOCK:
        return {"detected": False, "owner_tag": None, "sync_z": 0.0, "bit_error_rate": 0.5,
                "reason": f"clip shorter than {BLOCK / SR:.2f} s"}
    r = _whiten(y)
    r = np.pad(r, (0, (-len(r)) % BLOCK)).reshape(-1, BLOCK).sum(0)
    pn = carriers(key)
    c = np.fft.irfft(np.fft.rfft(r) * np.conj(np.fft.rfft(pn[0])), n=BLOCK)
    tau = int(np.argmax(c))
    z = float((c[tau] - np.median(c)) / (c.std() + 1e-12))
    soft = pn[1:] @ np.roll(r, -tau)
    tag, ber = payload.decode_owner(soft / (soft.std() + 1e-12))
    return {"detected": tag is not None, "owner_tag": tag, "sync_z": round(z, 2),
            "bit_error_rate": round(ber, 4), "offset_s": round(tau / SR, 4),
            "seconds_used": round(len(y) / SR, 2)}
