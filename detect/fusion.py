"""Combine audio and video scores, smooth over time, and decide the alert level.

Levels: "green" (likely real), "amber" (suspicious), "red" (likely fake).
Hysteresis stops a single noisy second from flipping the alert.
"""

from __future__ import annotations

from dataclasses import dataclass, field

LEVELS = ("green", "amber", "red")


@dataclass
class Fuser:
    w_audio: float = 0.5
    w_video: float = 0.5
    alpha: float = 0.5
    amber: float = 0.5
    red: float = 0.7
    hold_ticks: int = 2
    clear_ticks: int = 3
    ema: float | None = field(default=None, init=False)
    level: str = field(default="green", init=False)
    _above: dict = field(default_factory=lambda: {"amber": 0, "red": 0}, init=False)
    _below: int = field(default=0, init=False)

    @classmethod
    def from_config(cls, cfg: dict) -> "Fuser":
        return cls(**{k: cfg[k] for k in
                      ("w_audio", "w_video", "alpha", "amber", "red", "hold_ticks", "clear_ticks")
                      if k in cfg})

    def combine(self, audio_p: float | None, video_p: float | None) -> float | None:
        """Weighted mean blended with the max, so one strongly fake modality
        (e.g. only the voice is cloned) still raises the score."""
        parts = [(p, w) for p, w in ((audio_p, self.w_audio), (video_p, self.w_video)) if p is not None]
        if not parts:
            return None
        wsum = sum(w for _, w in parts) or 1.0
        mean = sum(p * w for p, w in parts) / wsum
        return 0.5 * mean + 0.5 * max(p for p, _ in parts)

    def update(self, audio_p: float | None, video_p: float | None) -> tuple[float | None, str]:
        raw = self.combine(audio_p, video_p)
        if raw is None:  # nothing to score this second (silence, no face): hold state
            return self.ema, self.level
        self.ema = raw if self.ema is None else self.alpha * raw + (1 - self.alpha) * self.ema

        # Escalate on the raw score held for `hold_ticks` (fast, yet one spike is ignored);
        # the EMA is what we display and what has to fall before we step back down.
        for name in ("amber", "red"):
            thr = getattr(self, name)
            self._above[name] = self._above[name] + 1 if raw >= thr else 0

        target = "green"
        if self._above["red"] >= self.hold_ticks:
            target = "red"
        elif self._above["amber"] >= self.hold_ticks:
            target = "amber"

        if LEVELS.index(target) > LEVELS.index(self.level):
            self.level, self._below = target, 0
        elif LEVELS.index(target) < LEVELS.index(self.level):
            self._below += 1
            if self._below >= self.clear_ticks:
                # step down to whatever the current score supports
                self.level = "amber" if self.ema >= self.amber else "green"
                self._below = 0
        else:
            self._below = 0
        return self.ema, self.level

    def reset(self) -> None:
        self.ema, self.level, self._below = None, "green", 0
        self._above = {"amber": 0, "red": 0}
