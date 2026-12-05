"""Workflow step 1: detect modality and container/codec, route to the matching protector."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

from PIL import Image

from . import media_io

IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "MPO"}


def detect_modality(path) -> Tuple[str, str]:
    """Return (modality, detail), modality in {"image", "video", "audio"}.
    Content is sniffed (magic bytes / stream probing); the extension is not trusted."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        with Image.open(path) as im:
            fmt = im.format
            frames = getattr(im, "n_frames", 1)
        if fmt in IMAGE_FORMATS and (frames == 1 or fmt in ("JPEG", "MPO")):
            return "image", fmt
    except Exception:
        pass
    if not media_io.have_ffmpeg():
        raise RuntimeError("video/audio input needs ffmpeg and ffprobe on PATH")
    meta = media_io.probe(path)
    streams = meta.get("streams", [])

    def is_motion(s) -> bool:
        if s.get("codec_type") != "video" or s.get("disposition", {}).get("attached_pic"):
            return False
        if s.get("codec_name") in ("mjpeg", "png", "bmp", "webp", "tiff"):   # still image codecs
            return str(s.get("nb_frames", "")).isdigit() and int(s["nb_frames"]) > 1
        return True

    vids = [s for s in streams if is_motion(s)]
    auds = [s for s in streams if s.get("codec_type") == "audio"]
    container = meta.get("format", {}).get("format_name", "?")
    if vids:
        return "video", f"{container}/{vids[0].get('codec_name')}" + (f"+{auds[0].get('codec_name')}" if auds else "")
    if auds:
        return "audio", f"{container}/{auds[0].get('codec_name')}"
    raise ValueError(f"{path.name}: no image, video or audio content found")
