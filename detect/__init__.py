"""Live deepfake detection for video calls (Scenario 2).

Audio + face scores every second, fused and smoothed, streamed to a browser overlay.
Media is held only in RAM ring buffers and dropped after scoring; nothing is written to disk.
"""

from .config import load_config
from .engine import Session, build_detectors
from .fusion import Fuser

__all__ = ["load_config", "Session", "build_detectors", "Fuser"]
