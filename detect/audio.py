"""Cloned-voice detection on a rolling audio window.

Two stages: an optional fast model screens every window, and only windows above
`gate` go to the accurate (heavier) model. Without a fast model, an energy VAD is
the only gate and the accurate model scores every speech window.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .onnx_util import make_session, to_prob

ScoreFn = Callable[[np.ndarray], float]


def speech_ratio(x: np.ndarray, sample_rate: int, frame_s: float = 0.03, thr_db: float = -45) -> float:
    """Fraction of 30 ms frames whose RMS is above thr_db (dBFS). Cheap VAD."""
    n = max(1, int(sample_rate * frame_s))
    k = len(x) // n
    if k == 0:
        return 0.0
    frames = x[: k * n].reshape(k, n)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(1) + 1e-12)
    return float((20 * np.log10(rms) > thr_db).mean())


class OnnxAudioModel:
    """Raw-waveform classifier (wav2vec2-style). Input is normalised to zero mean, unit variance."""

    def __init__(self, path, fake_index: int = 1, activation: str = "auto", normalize: bool = True):
        self.sess = make_session(path)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.rank = len(inp.shape)
        last = inp.shape[-1]
        self.fixed_len = last if isinstance(last, int) and last > 0 else None
        self.fake_index, self.activation, self.normalize = fake_index, activation, normalize

    def __call__(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float32)
        if self.fixed_len:
            x = x[-self.fixed_len:] if len(x) >= self.fixed_len else np.pad(x, (self.fixed_len - len(x), 0))
        if self.normalize:
            x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
        feed = x[None, :] if self.rank == 2 else x[None, None, :]
        out = self.sess.run(None, {self.input_name: feed.astype(np.float32)})[0]
        return float(to_prob(out, self.fake_index, self.activation)[0])


class AudioDetector:
    def __init__(self, fast: ScoreFn | None = None, accurate: ScoreFn | None = None,
                 sample_rate: int = 16000, gate: float = 0.4, min_speech_ratio: float = 0.2,
                 vad_db: float = -45):
        self.fast, self.accurate = fast, accurate
        self.sample_rate, self.gate = sample_rate, gate
        self.min_speech_ratio, self.vad_db = min_speech_ratio, vad_db

    @property
    def available(self) -> bool:
        return self.fast is not None or self.accurate is not None

    def score(self, window: np.ndarray) -> dict | None:
        """Returns {"p": P(fake), "stage": "fast"|"accurate"} or None if not scorable."""
        if not self.available or len(window) == 0:
            return None
        if speech_ratio(window, self.sample_rate, thr_db=self.vad_db) < self.min_speech_ratio:
            return None
        if self.fast is not None:
            pf = float(self.fast(window))
            if pf < self.gate or self.accurate is None:
                return {"p": pf, "stage": "fast"}
            pa = float(self.accurate(window))
            return {"p": 0.3 * pf + 0.7 * pa, "stage": "accurate"}
        return {"p": float(self.accurate(window)), "stage": "accurate"}
