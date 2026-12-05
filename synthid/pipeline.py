"""End-to-end pipeline (the System Workflow Summary, steps 1-5).

    protect_file(path, owner)  ->  protected file + encrypted record (+ original deleted on request)
    verify_file(path)          ->  who owns it, how sure we are, cross-modal binding check

Per file:
  1. route        router.detect_modality -> image | video | audio
  2. preprocess   decode (image whole / video one GOP at a time / audio whole, windowed PGD)
                  + perceptual mask (masks.py)
  3. protect      disruption (disrupt.py: Person A's PGD + Person B's codec-in-the-loop)
                  + redundancy layer: owner-ID watermark with ECC (wm_image / wm_audio)
  4. embed        watermark first, PGD second on the watermarked media, so the PGD is
                  optimised for the exact pixels that ship. Hard total cap:
                  |out - original| <= eps (image/video); audio capped below the host envelope.
                  JPEG sources are re-encoded on their own quantisation tables (codec-aware).
                  Video: same owner ID in frames and audio track (cross-modal binding).
  5. output       write only the protected file (no sidecar), self-verify it, store the
                  encrypted record, delete the original if asked. Scratch data lives in a
                  TemporaryDirectory that is always removed.
"""
from __future__ import annotations

import math
import os
import secrets
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

Progress = Optional[Callable[[float, str], None]]   # progress(fraction 0..1, short text)

import numpy as np

from . import media_io, wm_audio, wm_image
from .masks import LUMA, image_mask
from .router import detect_modality
from .vault import Vault, sha256_file


@dataclass
class Settings:
    eps_255: float = 10.0              # total L-inf budget for image/video (PRD: 8-12 /255)
    wm_strength_255: float = 3.0       # part of eps used by the owner-ID watermark
    disrupt: str = "auto"              # auto | on | off   (auto: images if torch, video if CUDA)
    preset: str = "pipeline"           # configs/protect/<preset>.json (fast | pipeline | ...)
    use_codec: bool = True             # Person B's codec layer in the PGD loop
    ensemble: Optional[Any] = None     # encoders attacked jointly, e.g. "sd_vae_ft_mse=1,sdxl_vae=1,clip_laion_b32=0.5"
                                       # (protect/ensemble.py REGISTRY); None = the single SD VAE
    tile: int = 512                    # PGD tile size (constant memory for large images)
    audio_wm_snr_db: float = -18.0     # audio mark level relative to the host, per band cell
    audio_disrupt_snr_db: float = -20.0
    voice_disrupt: str = "auto"        # auto | on | off  (needs speechbrain)
    gop_seconds: float = 2.0
    video_mask_floor: float = 0.6      # flatter mask than stills: x264/x265 adaptive quantisation
                                       # spends fewest bits on texture, where the mask peaks
    video_crf: int = 18
    video_pgd_preset: str = "video"    # PGD preset for video keyframes (configs/protect/<preset>.json)
    video_pgd_side: int = 512          # PGD on keyframes downscaled to this short side, then upsampled
                                       # (0 = full resolution: ~12x slower at 1080p)
    video_preset: str = "medium"
    match_bitrate: bool = True         # cap video bitrate near the source (small file-size delta) ...
    video_size_allowance: float = 0.0  # ... at source bitrate * (1 + allowance) (a peak cap: average lands a bit above)...
    video_min_bpp: float = 0.03        # ... but never below this many bits/pixel/frame (survival first)
    retention_days: Optional[float] = 365
    delete_original: bool = False
    self_verify: bool = True
    device: Optional[str] = None

    @classmethod
    def from_config(cls, cfg: Dict, **overrides) -> "Settings":
        s = dict(cfg.get("synthid", {}) or {})
        s.update({k: v for k, v in overrides.items() if v is not None})
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in s.items() if k in known})


def _load_cfg() -> Dict:
    from .config import load
    return load()


# ----------------------------------------------------------------------------- disruptor cache

_DISRUPTORS: Dict = {}


def _want_disrupt(st: Settings, modality: str) -> bool:
    from .disrupt import cuda_available, torch_available
    if st.disrupt == "off":
        return False
    if not torch_available():
        if st.disrupt == "on":
            raise RuntimeError("--disrupt on needs PyTorch (see requirements.txt)")
        warnings.warn("PyTorch not installed: running watermark-only (no AI-disruption layer)")
        return False
    if st.disrupt == "on":
        return True
    return modality == "image" or cuda_available()   # auto: per-GOP PGD on CPU is too slow


def get_image_disruptor(st: Settings, cfg: Dict, protector=None):
    from .disrupt import ImageDisruptor, parse_ensemble
    ens = parse_ensemble(st.ensemble)
    key = ("img", st.preset, st.use_codec, st.tile, st.device, id(protector), tuple(sorted(ens.items())))
    if key not in _DISRUPTORS:
        _DISRUPTORS[key] = ImageDisruptor(cfg, st.preset, st.device, st.use_codec, st.tile, protector,
                                          ensemble=ens)
    return _DISRUPTORS[key]


def _voice_disruptor(st: Settings):
    if st.voice_disrupt == "off":
        return None
    from .disrupt import torch_available, try_voice_disruptor
    if not torch_available():
        return None
    key = ("voice", st.device)
    if key not in _DISRUPTORS:
        _DISRUPTORS[key] = try_voice_disruptor(st.device)
    if _DISRUPTORS[key] is None and st.voice_disrupt == "on":
        raise RuntimeError("--voice-disrupt on needs torch + speechbrain")
    return _DISRUPTORS[key]


# ----------------------------------------------------------------------------- metrics

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import ndimage
    x, y = a.astype(np.float64) @ LUMA, b.astype(np.float64) @ LUMA
    f = lambda t: ndimage.gaussian_filter(t, 1.5)  # noqa: E731
    mx, my = f(x), f(y)
    vx, vy, cxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean(((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))))


# ----------------------------------------------------------------------------- image

def protect_image_array(rgb: np.ndarray, tag: int, key: bytes, st: Settings, disruptor=None,
                        seed: int = 0) -> Dict:
    """Core image protection on an (H, W, 3) uint8 array. Returns {"rgb": out, ...metrics}."""
    t0 = time.perf_counter()
    mask = image_mask(rgb)
    wm = wm_image.watermark_delta(rgb, tag, key, st.wm_strength_255, mask)
    x_wm = np.clip(np.rint(rgb.astype(np.float32) + wm[..., None]), 0, 255).astype(np.uint8)
    eps_adv = max(0.0, math.floor(st.eps_255 - math.ceil(st.wm_strength_255)))
    adv = None
    if disruptor is not None and eps_adv > 0:
        adv = disruptor.perturbation(x_wm, eps_adv, mask, seed)
        out = np.clip(np.rint(x_wm.astype(np.float32) + adv), 0, 255)
    else:
        out = x_wm.astype(np.float32)
    # hard total cap around the original
    lo = np.maximum(rgb.astype(np.float32) - st.eps_255, 0)
    hi = np.minimum(rgb.astype(np.float32) + st.eps_255, 255)
    out = np.clip(out, lo, hi).astype(np.uint8)
    return {"rgb": out, "disrupted": adv is not None, "eps_255": st.eps_255,
            "eps_disrupt_255": eps_adv if adv is not None else 0, "wm_strength_255": st.wm_strength_255,
            "linf_255": int(np.abs(out.astype(int) - rgb.astype(int)).max()),
            "psnr_db": round(psnr(rgb, out), 2), "ssim": round(ssim_luma(rgb, out), 4),
            "seconds": round(time.perf_counter() - t0, 2)}


def _protect_image(src: Path, dst: Path, tag: int, key: bytes, st: Settings, cfg: Dict, seed: int,
                   progress: Progress = None) -> Dict:
    rgb, info = media_io.read_image(src)
    dis = get_image_disruptor(st, cfg) if _want_disrupt(st, "image") else None
    if dis is not None and progress is not None:
        dis.on_tile = lambda k, n: progress(0.95 * k / n, f"Protecting… {k}/{n}")
    try:
        res = protect_image_array(rgb, tag, key, st, dis, seed)
    finally:
        if dis is not None:
            dis.on_tile = None
    data = media_io.encode_image(res.pop("rgb"), info)
    dst.write_bytes(data)
    baseline = len(media_io.encode_image(rgb, info))       # same encoder settings, unprotected
    res.update({"format": info.format, "size": list(info.size), "bytes": len(data),
                "size_delta_pct": round(100.0 * (len(data) - baseline) / baseline, 2),
                "codec_aware": bool(info.format == "JPEG" and info.qtables)})
    return res


# ----------------------------------------------------------------------------- audio

def _protect_audio_array(x: np.ndarray, sr: int, tag: int, key: bytes, st: Settings) -> Dict:
    """x: (n, ch) float32. Watermark + (optional) speaker-encoder disruption."""
    out = x.copy()
    disrupted = False
    vd = _voice_disruptor(st)
    if vd is not None:
        from scipy import ndimage
        host16 = wm_audio._to_mono16(x, sr)
        env = np.sqrt(ndimage.uniform_filter1d(wm_audio._band(host16, 1000, 4000) ** 2, 400))
        bound = 10 ** (st.audio_disrupt_snr_db / 20) * env * np.sqrt(2)
        d16 = vd.perturbation(host16, bound)
        d = wm_audio._resample(d16, wm_audio.SR, sr)[: len(x)]
        out = out + np.pad(d, (0, len(x) - len(d)))[:, None].astype(np.float32)
        disrupted = True
    out = wm_audio.embed(out, sr, tag, key, st.audio_wm_snr_db)
    d = out - x
    snr = 10 * np.log10((x.astype(np.float64) ** 2).sum() / max((d.astype(np.float64) ** 2).sum(), 1e-20))
    return {"audio": out, "snr_db": round(float(snr), 1), "voice_disrupted": disrupted,
            "watermark_snr_db_in_band": st.audio_wm_snr_db}


def _protect_audio(src: Path, dst: Path, tag: int, key: bytes, st: Settings) -> Dict:
    meta = media_io.probe(src)
    p = media_io.audio_params(meta)
    x, sr = media_io.read_audio(src)
    res = _protect_audio_array(x, sr, tag, key, st)
    media_io.write_audio(dst, res.pop("audio"), sr, bit_rate=p["bit_rate"] if p else 0)
    res.update({"sample_rate": sr, "channels": x.shape[1], "seconds": round(len(x) / sr, 2),
                "bytes": dst.stat().st_size, "size_delta_pct": round(100.0 * (dst.stat().st_size / src.stat().st_size - 1), 2)})
    return res


# ----------------------------------------------------------------------------- video

def _protect_video(src: Path, dst: Path, tag: int, key: bytes, st: Settings, cfg: Dict, seed: int,
                   progress: Progress = None) -> Dict:
    from .disrupt import luma_only
    report_progress = progress or (lambda f, t: None)
    info = media_io.video_info(src)
    gop = max(1, round(info.fps * st.gop_seconds))
    total = info.total_frames()
    dis = get_image_disruptor(replace(st, preset=st.video_pgd_preset), cfg) if _want_disrupt(st, "video") else None
    eps_adv = max(0.0, math.floor(st.eps_255 - math.ceil(st.wm_strength_255)))
    k = wm_image.embed_scale(info.height, info.width, video=True)
    pattern = wm_image.tiled(wm_image.tile_pattern(key, tag, k), info.height, info.width)
    report: Dict = {"width": info.width, "height": info.height, "fps": round(info.fps, 3), "gop": gop,
                    "rotation": info.rotation, "wm_grid_scale": k,
                    "disrupted": dis is not None, "frames": 0}
    if dis is not None:
        report["pgd"] = {"preset": st.video_pgd_preset, "short_side": st.video_pgd_side or None}
    with tempfile.TemporaryDirectory(prefix="synthid_") as tmp:
        audio_path = None
        if info.has_audio:
            report_progress(0.0, "Watermarking audio…")
            x, sr = media_io.read_audio(src)
            ares = _protect_audio_array(x, sr, tag, key, st)          # cross-modal binding
            ext = ".opus" if dst.suffix.lower() == ".webm" else ".m4a"
            audio_path = os.path.join(tmp, "audio" + ext)
            media_io.write_audio(audio_path, ares.pop("audio"), sr, bit_rate=info.audio.get("bit_rate", 0))
            report["audio"] = ares
        codec = "libx265" if info.codec in ("hevc", "h265") else "libx264"
        maxrate = None
        if st.match_bitrate and info.bit_rate:
            floor = st.video_min_bpp * info.width * info.height * info.fps
            maxrate = int(max(info.bit_rate * (1 + st.video_size_allowance), floor))
            report["bitrate_cap_kbps"] = round(maxrate / 1000)
            report["bitrate_floor_applied"] = maxrate > info.bit_rate * (1 + st.video_size_allowance)
        w = media_io.VideoWriter(dst, info, gop, st.video_crf, st.video_preset, codec, audio_path, maxrate)
        psnrs: List[float] = []
        try:
            for g_i, frames in enumerate(media_io.iter_frames(src, info, gop)):
                key_frame = frames[0]
                mask = image_mask(key_frame, floor=st.video_mask_floor)  # one mask per GOP: no flicker
                wm = st.wm_strength_255 * mask * pattern
                adv = np.zeros((info.height, info.width, 3), np.float32)
                if dis is not None and eps_adv > 0:
                    kf_wm = np.clip(np.rint(key_frame + wm[..., None]), 0, 255).astype(np.uint8)
                    if st.video_pgd_side:
                        adv = luma_only(dis.perturbation_lowres(kf_wm, eps_adv, mask, seed + g_i, st.video_pgd_side))
                    else:
                        adv = luma_only(dis.perturbation(kf_wm, eps_adv, mask, seed + g_i))
                # The same delta goes on every frame of the GOP, strongest on the I-frame. Frames are
                # integers, so rint(f + d) == f + rint(d): one int16 delta per weight, then one add.
                delta = wm[..., None] + adv
                dq_i = np.rint(np.clip(delta, -st.eps_255, st.eps_255)).astype(np.int16)
                dq_p = np.rint(np.clip(0.85 * delta, -st.eps_255, st.eps_255)).astype(np.int16)
                out = np.empty_like(frames)
                for a in range(0, len(frames), 8):                   # 8-frame slabs bound the int16 copy
                    b = min(a + 8, len(frames))
                    slab = frames[a:b].astype(np.int16)
                    slab[1 if a == 0 else 0:] += dq_p
                    if a == 0:
                        slab[0] += dq_i
                    np.clip(slab, 0, 255, out=slab)
                    out[a:b] = slab
                if g_i < 4:
                    psnrs.append(psnr(frames[0], out[0]))
                w.write(out)
                report["frames"] += len(frames)
                done = min(report["frames"], total)
                report_progress(0.95 * done / total, f"Protecting… frame {done}/{total}")
        finally:
            report_progress(0.96, "Encoding…")
            w.close()
    report["psnr_db_keyframes"] = round(float(np.mean(psnrs)), 2) if psnrs else None
    report["bytes"] = dst.stat().st_size
    report["size_delta_pct_vs_source"] = round(100.0 * (dst.stat().st_size / src.stat().st_size - 1), 2)
    return report


# ----------------------------------------------------------------------------- public API

def default_output(src: Path, modality: str) -> Path:
    ext = src.suffix.lower()
    if modality == "video" and ext not in (".mp4", ".mov", ".mkv", ".m4v"):
        ext = ".mp4"
    if modality == "audio" and ext not in media_io.AUDIO_CODECS:
        ext = ".wav"
    if modality == "image" and ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"):
        ext = ".png"
    return src.with_name(f"{src.stem}.protected{ext}")


def protect_file(src, owner: str, out=None, settings: Optional[Settings] = None,
                 vault: Optional[Vault] = None, cfg: Optional[Dict] = None, progress: Progress = None) -> Dict:
    """Protect one file. ``progress(fraction, text)``, if given, is called as the work advances."""
    cfg = cfg if cfg is not None else _load_cfg()
    st = settings or Settings.from_config(cfg)
    vault = vault or Vault()
    src = Path(src)
    modality, detail = detect_modality(src)
    dst = Path(out) if out else default_output(src, modality)
    if dst.resolve() == src.resolve():
        raise ValueError("output path must differ from the input")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tag, key, seed = vault.owner_tag(owner), vault.wm_key, secrets.randbelow(2 ** 31)
    t0 = time.perf_counter()
    tmp_dst = dst.with_name(dst.stem + ".partial" + dst.suffix)
    try:
        if modality == "image":
            rep = _protect_image(src, tmp_dst, tag, key, st, cfg, seed, progress)
        elif modality == "audio":
            rep = _protect_audio(src, tmp_dst, tag, key, st)
        else:
            rep = _protect_video(src, tmp_dst, tag, key, st, cfg, seed, progress)
        os.replace(tmp_dst, dst)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink()
    report = {"input": str(src), "output": str(dst), "modality": modality, "format": detail,
              "owner": owner, "owner_tag": tag, **rep, "total_seconds": round(time.perf_counter() - t0, 2)}
    if st.self_verify:
        if progress is not None:
            progress(0.98, "Verifying…")
        v = verify_file(dst, vault=vault, cfg=cfg)
        report["self_verify"] = {k: v.get(k) for k in ("detected", "owner_tag", "sync_z", "bit_error_rate", "binding")}
        if v.get("owner_tag") != tag:
            warnings.warn(f"self-verification did not recover the owner ID from {dst}")
    rec = vault.add(owner, modality, sha256_file(dst), seed, st.retention_days,
                    extra={"settings": {k: v for k, v in asdict(st).items() if k in ("eps_255", "wm_strength_255", "preset")}})
    report["record_id"], report["record_bytes"] = rec["id"], rec["_stored_bytes"]
    if st.delete_original:
        src.unlink()
        report["original_deleted"] = True
    return report


SCHEMES = ("python", "browser", "browser-demo")


def frame_keys(vault: Vault) -> List:
    """Keys tried on images and video frames, in order: the vault key (Python pipeline), the same
    key as the browser page uses it (``python -m synthid key``), and the page's public demo key."""
    return [vault.wm_key, wm_image.WebKey(vault.wm_key.hex()), wm_image.DEMO_WEB_KEY]


def _attribute(res: Dict, vault: Vault, path: Path) -> Dict:
    """Map a recovered owner tag to owner names and records, according to the scheme that found it."""
    tag, scheme = res.get("owner_tag"), res.get("scheme", "python")
    if tag is None:
        return res
    if scheme == "python":
        recs = vault.find(owner_tag=tag)
        res["owners"] = sorted({r["owner"] for r in recs})
        h = sha256_file(path)
        exact = [r["id"] for r in recs if r["sha256"] == h]
        res["exact_file_record"] = exact[0] if exact else None
        res["note"] = ("unmodified protected file" if exact else
                       "owner ID recovered from a modified / re-encoded copy") if recs else \
            "valid owner ID, but no record in this vault (other key holder, or record deleted)"
        return res
    key = frame_keys(vault)[SCHEMES.index(scheme)]
    names = {r["owner"] for r in vault.records(include_expired=True)} | {""}
    res["owners"] = sorted(n or "(no name given)" for n in names if wm_image.web_owner_tag(key, n) == tag)
    res["exact_file_record"] = None
    res["note"] = ("marked in the browser page with this vault's key" if scheme == "browser" else
                   "marked in the browser page with its public demo key: shows the file passed through "
                   "Synth-ID, but anyone can make this mark, so it is not proof of ownership")
    if not res["owners"]:
        res["note"] += "; the owner name is not one this vault knows"
    return res


def verify_file(path, vault: Optional[Vault] = None, cfg: Optional[Dict] = None) -> Dict:
    vault = vault or Vault()
    path = Path(path)
    modality, detail = detect_modality(path)
    key = vault.wm_key
    if modality == "image":
        rgb, _ = media_io.read_image(path)
        res = wm_image.detect(rgb, frame_keys(vault))
        res["scheme"] = SCHEMES[res.pop("key_index")]
    elif modality == "audio":
        x, sr = media_io.read_audio(path, sr=wm_audio.SR, mono=True)
        res = wm_audio.detect(x, sr, key)
        res["scheme"] = "python"
    else:
        info = media_io.video_info(path)
        n = int(np.clip(96 * (640 * 480) / (info.width * info.height), 12, 96))   # ~90 MB of frames max
        frames = media_io.sample_frames(path, n=n)
        res = wm_image.detect_frames(frames, frame_keys(vault))
        res["scheme"] = SCHEMES[res.pop("key_index")]
        if info.has_audio:
            x, sr = media_io.read_audio(path, sr=wm_audio.SR, mono=True)
            a = wm_audio.detect(x, sr, key)
            res["audio"] = a
            if res["detected"] and a["detected"]:
                res["binding"] = "match" if a["owner_tag"] == res["owner_tag"] else "MISMATCH (possible audio/video swap)"
            elif res["detected"] and res["scheme"] != "python":
                res["binding"] = "frames marked in the browser page (it does not mark audio)"
            elif res["detected"]:
                res["binding"] = "only the video track carries the mark: audio replaced (possible voice swap)"
            elif a["detected"]:
                res["binding"] = ("only the audio track carries the mark: video replaced (possible face swap) "
                                  "or re-encoded too heavily for the frame mark")
            else:
                res["binding"] = "no mark in either track"
            if not res["detected"] and a["detected"]:
                res["owner_tag"] = a["owner_tag"]
                res["detected"] = True
                res["scheme"] = "python"
        else:
            res["binding"] = "no audio track"
    res = {"file": str(path), "modality": modality, "format": detail, **res}
    return _attribute(res, vault, path)
