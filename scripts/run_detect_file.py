"""Offline check: run the live detector over a recorded clip, second by second.

    python scripts/run_detect_file.py clip.mp4               # timeline JSON to stdout
    python scripts/run_detect_file.py clip.mp4 --fps 3 --raw # also print raw audio score per second

Use it to confirm the models work (and that fake_index is right) before going live:
on a known-real clip the scores should be low; on a known-fake clip, high.
Needs ffmpeg on PATH for audio. The clip is only read, nothing is written unless you pass --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detect import Session, build_detectors, load_config  # noqa: E402


def load_audio(path: str, sr: int) -> np.ndarray:
    try:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
            capture_output=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(out, dtype="<f4")


def iter_frames(path: str, fps: float):
    """Yield (second_index, bgr) at roughly `fps` frames per second."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(src_fps / fps))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield int(i / src_fps), frame
        i += 1
    cap.release()


def run(path: str, cfg: dict, fps: float, raw: bool) -> dict:
    audio_det, video_det = build_detectors(cfg)
    sr = cfg["audio"]["sample_rate"]
    pcm = load_audio(path, sr)

    frames_by_sec: dict[int, list] = {}
    for s, f in iter_frames(path, fps):
        frames_by_sec.setdefault(s, []).append(f)

    seconds = max(int(np.ceil(len(pcm) / sr)), max(frames_by_sec, default=-1) + 1)
    clock_t = [0.0]
    session = Session(cfg, audio_det, video_det, clock=lambda: clock_t[0])
    ticks = []
    for s in range(seconds):
        session.push_audio(pcm[s * sr:(s + 1) * sr])
        for f in frames_by_sec.pop(s, []):
            session.push_frame(f)
        clock_t[0] = s + 1
        ev = session.tick()
        row = {k: ev[k] for k in ("t", "audio_p", "video_p", "fused", "level")}
        row["faces"] = [{"box": f["box"], "p": f["p"]} for f in ev["faces"]]
        if raw and audio_det.accurate is not None and session.ring.seconds > 0:
            row["audio_raw"] = round(float(audio_det.accurate(session.ring.window())), 4)
        ticks.append(row)
    result = {"file": Path(path).name, "seconds": seconds, "timeline": ticks,
              "segments": session.segments(),
              "models": {"audio": audio_det.available, "video": video_det.available}}
    session.close()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--config", default=None)
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--raw", action="store_true", help="also report the unsmoothed audio score")
    ap.add_argument("--out", default=None, help="write JSON here instead of stdout")
    args = ap.parse_args()
    res = run(args.clip, load_config(args.config), args.fps, args.raw)
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
