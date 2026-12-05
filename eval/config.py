"""Load ``configs/default.yaml`` (shared with Person A) on top of built-in defaults."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "default.yaml"

DEFAULTS: Dict[str, Any] = {
    "seed": 0,
    "image_size": 512,
    "eps_255": 8,
    "data_dir": "data/images",
    "models": {
        "vae": "stabilityai/sd-vae-ft-mse",
        "vae_subfolder": None,
        "clip": "openai/clip-vit-base-patch32",
        "sd": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    },
    "codec": {},            # empty -> eval.codec.CodecConfig defaults
    "eval": {
        "jpeg_qualities": [30, 40, 50, 60, 70, 75, 80, 90, 95],
        "webp_qualities": [50, 75, 90],
        "rescale_factors": [0.5, 0.75],
        "crop_fractions": [0.5, 0.75, 0.9],
        "blur_sigmas": [0.5, 1.0, 2.0],
        "size_qualities": [75, 90, 95],
        "diffusion_strengths": [0.1, 0.2],
        "editor_prompt": "a photo, oil painting style",
        "editor_strength": 0.5,
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if not p.is_file():
        if path:
            raise FileNotFoundError(p)
        return copy.deepcopy(DEFAULTS)
    with open(p, encoding="utf-8") as f:
        return _merge(DEFAULTS, yaml.safe_load(f) or {})
