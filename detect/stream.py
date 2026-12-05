"""In-memory buffers. Old media is overwritten, never persisted."""

from __future__ import annotations

from collections import deque

import numpy as np


class AudioRing:
    """Fixed-size float32 ring holding the last `seconds` of mono audio."""

    def __init__(self, sample_rate: int = 16000, seconds: float = 3.0):
        self.sample_rate = sample_rate
        self.size = int(sample_rate * seconds)
        self._buf = np.zeros(self.size, dtype=np.float32)
        self.filled = 0

    def push(self, pcm) -> None:
        x = np.asarray(pcm, dtype=np.float32).ravel()
        n = x.size
        if n == 0:
            return
        if n >= self.size:
            self._buf[:] = x[-self.size:]
            self.filled = self.size
            return
        self._buf[:-n] = self._buf[n:]
        self._buf[-n:] = x
        self.filled = min(self.size, self.filled + n)

    @property
    def seconds(self) -> float:
        return self.filled / self.sample_rate

    def window(self) -> np.ndarray:
        return self._buf[self.size - self.filled:].copy()

    def clear(self) -> None:
        self._buf[:] = 0.0
        self.filled = 0


class FrameQueue:
    """Holds at most `maxlen` recent frames; drained (and so dropped) every tick."""

    def __init__(self, maxlen: int = 5):
        self._q: deque = deque(maxlen=maxlen)

    def push(self, frame) -> None:
        self._q.append(frame)

    def drain(self) -> list:
        frames = list(self._q)
        self._q.clear()
        return frames

    def clear(self) -> None:
        self._q.clear()

    def __len__(self) -> int:
        return len(self._q)
