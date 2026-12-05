"""ffmpeg / Pillow I/O. Everything streams: images are decoded once, video one GOP at a time
through raw pipes, audio as float32 PCM. Nothing is written next to the output (no sidecars);
scratch files live in a TemporaryDirectory that is removed when the call returns."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

def _find_tool(name: str) -> Optional[str]:
    """ffmpeg/ffprobe on PATH, else a winget install (shells opened before the install lack the PATH entry)."""
    found = shutil.which(name)
    if found:
        return found
    pkgs = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if os.name == "nt" and pkgs.is_dir():
        for exe in sorted(pkgs.glob(f"*FFmpeg*/*/bin/{name}.exe"), reverse=True):
            return str(exe)
    return None


FFMPEG = _find_tool("ffmpeg") or "ffmpeg"
FFPROBE = _find_tool("ffprobe") or "ffprobe"


def have_ffmpeg() -> bool:
    return _find_tool("ffmpeg") is not None and _find_tool("ffprobe") is not None


def run(cmd: List[str], input: Optional[bytes] = None) -> bytes:
    p = subprocess.run(cmd, input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({p.returncode}): {p.stderr.decode(errors='replace')[-800:]}")
    return p.stdout


def probe(path) -> Dict:
    out = run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)])
    return json.loads(out)


# ----------------------------------------------------------------------------- images

@dataclass
class ImageInfo:
    format: str                       # "JPEG", "PNG", "WEBP", ...
    size: Tuple[int, int]
    qtables: Optional[Dict] = None    # JPEG quantisation tables of the source
    subsampling: Optional[int] = None
    icc: Optional[bytes] = None


def read_image(path) -> Tuple[np.ndarray, ImageInfo]:
    with Image.open(path) as im:
        fmt = im.format or "PNG"
        info = ImageInfo(fmt, im.size, icc=im.info.get("icc_profile"))
        if fmt == "JPEG":
            info.qtables = getattr(im, "quantization", None)
            try:
                from PIL import JpegImagePlugin
                info.subsampling = JpegImagePlugin.get_sampling(im)
            except Exception:
                info.subsampling = None
        im = ImageOps.exif_transpose(im)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    return rgb, info


def encode_image(rgb: np.ndarray, info: ImageInfo, fmt: Optional[str] = None, quality: Optional[int] = None) -> bytes:
    """Codec-aware output: a JPEG source is re-encoded with *its own* quantisation tables and
    chroma subsampling, so the protected file is quantised on the same grid as the original
    (no double-quantisation drift, file size stays within a few percent). Lossless sources
    stay lossless. EXIF is dropped (orientation is already applied to the pixels)."""
    fmt = (fmt or info.format or "PNG").upper()
    im = Image.fromarray(rgb)
    buf = io.BytesIO()
    kw = {"icc_profile": info.icc} if info.icc else {}
    if fmt in ("JPEG", "JPG", "MPO"):
        if quality is None and info.qtables:
            kw.update(qtables=info.qtables)
            if info.subsampling is not None and info.subsampling >= 0:
                kw.update(subsampling=info.subsampling)
        else:
            kw.update(quality=int(quality or 95), subsampling=2)
        im.save(buf, "JPEG", optimize=True, **kw)
    elif fmt == "WEBP":
        im.save(buf, "WEBP", lossless=quality is None, quality=int(quality or 100), **kw)
    elif fmt in ("TIFF", "BMP"):
        im.save(buf, fmt, **kw)
    else:
        im.save(buf, "PNG", optimize=True, **kw)
    return buf.getvalue()


# ----------------------------------------------------------------------------- audio

def audio_params(meta: Dict) -> Optional[Dict]:
    for s in meta.get("streams", []):
        if s.get("codec_type") == "audio":
            return {"sr": int(s.get("sample_rate", 44100)), "channels": int(s.get("channels", 1)),
                    "codec": s.get("codec_name"), "bit_rate": int(s.get("bit_rate") or meta.get("format", {}).get("bit_rate") or 0)}
    return None


def read_audio(path, sr: Optional[int] = None, mono: bool = False) -> Tuple[np.ndarray, int]:
    """Decode the first audio stream to float32 (n, channels). ``sr`` resamples (ffmpeg soxr)."""
    meta = probe(path)
    p = audio_params(meta)
    if p is None:
        raise ValueError(f"{path} has no audio stream")
    ch = 1 if mono else p["channels"]
    rate = sr or p["sr"]
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", str(ch), "-ar", str(rate),
           "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    data = np.frombuffer(run(cmd), dtype=np.float32).reshape(-1, ch)
    return data.copy(), rate


AUDIO_CODECS = {  # container -> (ffmpeg encoder, default bitrate or None for lossless)
    ".wav": ("pcm_s16le", None), ".flac": ("flac", None), ".mp3": ("libmp3lame", 192000),
    ".m4a": ("aac", 192000), ".aac": ("aac", 192000), ".ogg": ("libvorbis", 192000),
    ".opus": ("libopus", 128000), ".webm": ("libopus", 128000),
}


def write_audio(path, x: np.ndarray, sr: int, codec: Optional[str] = None, bit_rate: int = 0) -> None:
    """Encode float32 (n, ch) to ``path``; format from the extension, bitrate matched to the
    source when given (never above the source, so the file does not grow)."""
    ext = Path(path).suffix.lower()
    enc, default_br = AUDIO_CODECS.get(ext, ("pcm_s16le", None))
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(x.shape[1]), "-i", "-",
           "-c:a", enc]
    if default_br:
        br = bit_rate or default_br
        cmd += ["-b:a", str(int(br))]
    if enc == "libopus" and sr not in (8000, 12000, 16000, 24000, 48000):
        cmd += ["-ar", "48000"]
    cmd += [str(path)]
    run(cmd, input=np.ascontiguousarray(x, dtype=np.float32).tobytes())


# ----------------------------------------------------------------------------- video

@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    fps_str: str
    n_frames: Optional[int]
    has_audio: bool
    audio: Optional[Dict] = None
    codec: str = "h264"
    bit_rate: int = 0
    meta: Dict = field(default_factory=dict)
    rotation: int = 0                  # display rotation of the source; width/height are already upright

    def total_frames(self) -> int:
        """Frame count for progress reporting (estimated from the duration when not in the header)."""
        if self.n_frames:
            return self.n_frames
        dur = float(self.meta.get("format", {}).get("duration") or 0)
        return max(1, round(dur * self.fps))


def stream_rotation(v: Dict) -> int:
    """Display rotation in degrees (0/90/180/270) from a stream's Display Matrix or legacy rotate tag."""
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = sd["rotation"]
            break
    else:
        rot = (v.get("tags") or {}).get("rotate", 0)
    try:
        return int(round(float(rot))) % 360
    except (TypeError, ValueError):
        return 0


def video_info(path) -> VideoInfo:
    meta = probe(path)
    v = next(s for s in meta["streams"] if s.get("codec_type") == "video"
             and not s.get("disposition", {}).get("attached_pic"))
    num, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "25/1").split("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 25.0
    nf = int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None
    a = audio_params(meta)
    w, h, rot = int(v["width"]), int(v["height"]), stream_rotation(v)
    if rot in (90, 270):               # ffmpeg autorotates on decode: frames arrive upright, i.e. h x w
        w, h = h, w
    return VideoInfo(w, h, fps, f"{num}/{den}", nf, a is not None, a,
                     v.get("codec_name", "h264"), int(v.get("bit_rate") or 0), meta, rot)


PIPE_BYTES = 16 << 20   # raw-frame pipe buffer. subprocess's default Windows pipe moves ~50 MB/s
                        # (2 min just to read 30 s of 1080p); a 16 MB pipe moves >1 GB/s


def _pipe(size: int = PIPE_BYTES) -> Tuple[int, int]:
    """(read_fd, write_fd) of an OS pipe with a large buffer on Windows; plain os.pipe elsewhere."""
    if os.name == "nt":
        import _winapi
        import msvcrt
        r, w = _winapi.CreatePipe(None, size)
        return msvcrt.open_osfhandle(r, os.O_RDONLY), msvcrt.open_osfhandle(w, 0)
    return os.pipe()


def _read_full(f, mv: memoryview) -> int:
    got = 0
    while got < len(mv):
        k = f.readinto(mv[got:])
        if not k:
            break
        got += k
    return got


def iter_frames(path, info: VideoInfo, chunk: int) -> Iterator[np.ndarray]:
    """Yield (n<=chunk, H, W, 3) uint8 arrays: one GOP at a time, constant memory."""
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    rfd, wfd = _pipe()
    try:
        p = subprocess.Popen(cmd, stdout=wfd, stderr=subprocess.DEVNULL)
    finally:
        os.close(wfd)                  # the child holds its own copy; EOF arrives when it exits
    f = os.fdopen(rfd, "rb", buffering=0)
    fsize = info.width * info.height * 3
    try:
        while True:
            buf = np.empty((chunk, info.height, info.width, 3), np.uint8)
            n = _read_full(f, memoryview(buf).cast("B")) // fsize
            if n == 0:
                break
            yield buf[:n]
    finally:
        f.close()
        p.wait()


def sample_frames(path, n: int = 24, max_side: int = 0) -> List[np.ndarray]:
    """Up to ``n`` evenly spaced frames (for detection)."""
    info = video_info(path)
    dur = float(info.meta.get("format", {}).get("duration") or 0) or (info.n_frames or 50) / info.fps
    rate = max(n / max(dur, 1e-3), 0.05)
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", f"fps={rate:.6f}",
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = run(cmd)
    fs = info.width * info.height * 3
    k = len(raw) // fs
    return [np.frombuffer(raw[i * fs:(i + 1) * fs], dtype=np.uint8).reshape(info.height, info.width, 3)
            for i in range(k)]


class VideoWriter:
    """Raw RGB frames in, H.264/H.265 out, with a fixed GOP so we know which frames are I-frames."""

    def __init__(self, path, info: VideoInfo, gop: int, crf: int = 18, preset: str = "medium",
                 codec: str = "libx264", audio_path: Optional[str] = None, maxrate: Optional[int] = None):
        cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{info.width}x{info.height}", "-r", info.fps_str, "-i", "-"]
        if audio_path:
            cmd += ["-i", str(audio_path)]
        cmd += ["-map", "0:v:0"] + (["-map", "1:a:0", "-c:a", "copy"] if audio_path else [])
        if info.width % 2 or info.height % 2:   # yuv420p needs even sizes: pad one edge pixel
            cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        cmd += ["-c:v", codec, "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p",
                "-g", str(gop), "-keyint_min", str(gop)]
        if maxrate:   # constrained CRF: quality-driven, but never far above the source bitrate
            cmd += ["-maxrate", str(maxrate), "-bufsize", str(2 * maxrate)]
        if codec == "libx264":
            cmd += ["-sc_threshold", "0"]
        else:
            cmd += ["-x265-params", f"scenecut=0:keyint={gop}:min-keyint={gop}:log-level=error"]
        if str(path).lower().endswith((".mp4", ".mov", ".m4v")):
            cmd += ["-movflags", "+faststart"]
        cmd += [str(path)]
        rfd, wfd = _pipe()
        try:
            self.p = subprocess.Popen(cmd, stdin=rfd, stderr=subprocess.PIPE)
        finally:
            os.close(rfd)
        self.stdin = os.fdopen(wfd, "wb", buffering=0)

    def write(self, frames: np.ndarray) -> None:
        mv = memoryview(np.ascontiguousarray(frames, dtype=np.uint8)).cast("B")
        while len(mv):
            mv = mv[self.stdin.write(mv):]

    def close(self) -> None:
        self.stdin.close()
        err = self.p.stderr.read().decode(errors="replace")
        self.p.stderr.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed: {err[-800:]}")
