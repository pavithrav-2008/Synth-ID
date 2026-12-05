"""Load configs/detect.yaml, filling in defaults for anything missing."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "configs" / "detect.yaml"

DEFAULTS = {
    "server": {"host": "127.0.0.1", "port": 8765, "tick_seconds": 1.0},
    "audio": {
        "sample_rate": 16000, "window_seconds": 3.0, "min_seconds": 1.0,
        "min_speech_ratio": 0.2, "vad_db": -45, "fast_model": None,
        "accurate_model": None, "fake_index": 1, "activation": "auto", "gate": 0.4,
    },
    "video": {
        "model": None, "input_size": None, "normalize": "0_1", "fake_index": 1,
        "activation": "auto", "margin": 0.2, "min_face": 48, "max_faces": 4,
        "heatmap_threshold": 0.6, "heatmap_grid": 4, "frames_per_tick": 2,
        "heatmap_every_seconds": 5,
    },
    "fusion": {
        "w_audio": 0.5, "w_video": 0.5, "alpha": 0.5, "amber": 0.5, "red": 0.7,
        "hold_ticks": 2, "clear_ticks": 3,
    },
    "timeline_max_seconds": 7200,
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def resolve(path: str | None) -> Path | None:
    """Model paths in the config are relative to the repo root."""
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_PATH
    data = yaml.safe_load(p.read_text()) if p.exists() else {}
    return _merge(DEFAULTS, data or {})
