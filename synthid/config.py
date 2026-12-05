"""Shared config: configs/default.yaml (Person A + B keys plus the ``synthid:`` section)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load(path: Optional[str] = None) -> Dict:
    try:
        from eval.config import load_config          # Person B's loader (needs pyyaml only)
        return load_config(path)
    except ImportError:
        import yaml
        p = Path(path) if path else ROOT / "configs" / "default.yaml"
        return yaml.safe_load(p.read_text()) or {}
