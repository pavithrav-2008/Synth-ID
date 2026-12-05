"""Disruption: the part that makes AI editors / cloners produce junk (workflow step 3).

Image / video frames: Person A's ``protect()`` (PGD toward a junk VAE latent) with Person B's
``CodecLayer`` in the loop, so the loss is computed on codec(aug(x + delta)): random JPEG
quality 30-95, double-JPEG re-upload chains, crop / rescale / shift / screenshot / blur /
noise. The per-pixel budget is eps * perceptual mask. Large images are processed in tiles.

Video: PGD runs on the I-frame of each GOP; its perturbation is projected onto luma and reused
for every frame of the GOP (temporally consistent, so inter-frame coding keeps it and it does
not flicker).

Voice: optional PGD against a speaker encoder (SpeechBrain ECAPA-TDNN) in short windows,
band-limited to 1-4 kHz and capped below the host envelope, through a differentiable
phone-band / mu-law / noise codec proxy. Needs ``pip install speechbrain``; skipped otherwise.

Everything here needs torch; ``pipeline.py`` falls back to watermark-only when it is missing.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def load_protect_config(preset: str):
    from protect import ProtectConfig
    p = Path(preset)
    if not p.is_file():
        p = ROOT / "configs" / "protect" / f"{preset}.json"
    return ProtectConfig.from_dict(json.loads(p.read_text()))


def parse_ensemble(spec) -> Dict[str, float]:
    """``{"sd_vae_ft_mse": 1, "clip_laion_b32": 0.5}`` or ``"sd_vae_ft_mse=1,clip_laion_b32=0.5"``
    (a bare name means weight 1) -> dict. Empty / None -> {} (single SD VAE, the default)."""
    if not spec:
        return {}
    if isinstance(spec, dict):
        return {str(k): float(v) for k, v in spec.items()}
    out = {}
    for part in str(spec).split(","):
        name, _, w = part.strip().partition("=")
        if name:
            out[name.strip()] = float(w) if w else 1.0
    return out


class ImageDisruptor:
    """Callable that returns a perturbation for an (H, W, 3) uint8 image.

    ``protector`` defaults to Person A's ``protect``; anything with the locked signature
    ``protector(x, eps, codec=...)`` works (the demo passes Person B's random-noise stub)."""

    def __init__(self, cfg: Dict, preset: str = "pipeline", device=None, use_codec: bool = True,
                 tile: int = 512, protector: Optional[Callable] = None, encoder=None,
                 ensemble=None):
        import torch
        from eval.codec import CodecConfig, CodecLayer, identity_codec

        self.torch = torch
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tile = int(tile) // 8 * 8
        self.on_tile: Optional[Callable[[int, int], None]] = None   # progress hook: (tiles done, total)
        self.codec = CodecLayer(CodecConfig.from_dict(cfg.get("codec", {}))) if use_codec else identity_codec
        if protector is None:
            from protect import protect
            from protect.encoder import load_vae_encoder
            self.protector = protect
            self.pcfg = load_protect_config(preset)
            m = cfg.get("models", {})
            spec = parse_ensemble(ensemble)
            if encoder is None and spec:
                from protect.ensemble import EncoderEnsemble
                encoder = EncoderEnsemble.from_spec(spec, device=self.device)
                if encoder.skipped:
                    warnings.warn(f"ensemble members skipped: {sorted(encoder.skipped)}")
            self.encoder = encoder or load_vae_encoder(
                m.get("vae", "stabilityai/sd-vae-ft-mse"), m.get("vae_subfolder"), self.device,
                torch.float16 if self.device.type == "cuda" else torch.float32)
            self.is_pgd = True
        else:
            self.protector, self.pcfg, self.encoder, self.is_pgd = protector, None, encoder, False

    def _one(self, x, eps: float, mask, seed: int):
        if self.is_pgd:
            kw = dict(config=self.pcfg, encoder=self.encoder, mask=mask, seed=seed)
            return self.protector(x, eps, self.codec, **kw)
        out = self.protector(x, eps, codec=self.codec)
        if mask is not None:                       # stubs ignore masks: enforce the budget here
            d = (out - x).clamp(-1, 1)
            out = x + self.torch.maximum(self.torch.minimum(d, eps * mask), -eps * mask)
        return out

    def perturbation(self, rgb: np.ndarray, eps_255: float, mask: Optional[np.ndarray] = None,
                     seed: int = 0) -> np.ndarray:
        """(H, W, 3) float32 perturbation in /255 units with |d| <= eps_255 * mask."""
        torch = self.torch
        h, w = rgb.shape[:2]
        if eps_255 <= 0:
            return np.zeros((h, w, 3), np.float32)
        ph, pw = (-h) % 8, (-w) % 8
        img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else rgb
        msk = None
        if mask is not None:
            msk = np.pad(mask, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else mask
            msk = np.clip(msk, 0, 1).astype(np.float32)
        H, W = img.shape[:2]
        x_all = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        out = torch.zeros_like(x_all)
        t = self.tile or max(H, W)
        n_tiles = -(-H // t) * -(-W // t)
        k = 0
        for y0 in range(0, H, t):
            for x0 in range(0, W, t):
                y1, x1 = min(y0 + t, H), min(x0 + t, W)
                x = x_all[..., y0:y1, x0:x1].to(self.device)
                m = None if msk is None else torch.from_numpy(msk[y0:y1, x0:x1]).to(self.device)[None, None]
                xa = self._one(x, eps_255 / 255.0, m, seed + k)
                out[..., y0:y1, x0:x1] = (xa.detach().float() - x).cpu()
                k += 1
                if self.on_tile is not None:
                    self.on_tile(k, n_tiles)
        d = out[0].permute(1, 2, 0).numpy()[:h, :w] * 255.0
        cap = eps_255 * (msk[:h, :w, None] if msk is not None else 1.0)
        return np.clip(d, -cap, cap).astype(np.float32)

    def perturbation_lowres(self, rgb: np.ndarray, eps_255: float, mask: Optional[np.ndarray] = None,
                            seed: int = 0, short_side: int = 512) -> np.ndarray:
        """Like ``perturbation`` but optimised on a copy downscaled to ``short_side`` and upsampled.

        Used for video keyframes: 1080p costs ~1 PGD tile instead of 12. The upsampled delta is
        smooth (low frequency), which suits video codecs, and generative editors / face-swappers
        look at the frame at <= 512-1024 px anyway. Same contract: |d| <= eps_255 * mask."""
        from PIL import Image
        torch = self.torch
        h, w = rgb.shape[:2]
        if short_side <= 0 or min(h, w) <= short_side or eps_255 <= 0:
            return self.perturbation(rgb, eps_255, mask, seed)
        f = short_side / min(h, w)
        lh, lw = max(8, round(h * f / 8) * 8), max(8, round(w * f / 8) * 8)
        small = np.asarray(Image.fromarray(np.ascontiguousarray(rgb)).resize((lw, lh), Image.BOX))
        m_small = None
        if mask is not None:
            m = np.clip(mask, 0, 1).astype(np.float32)
            m_small = np.asarray(Image.fromarray(m, mode="F").resize((lw, lh), Image.BOX))
        old_tile = self.tile
        if lh * lw <= 1024 * 576:      # one tile (no seams) unless the aspect ratio is extreme
            self.tile = 0
        try:
            d = self.perturbation(small, eps_255, m_small, seed)
        finally:
            self.tile = old_tile
        up = torch.nn.functional.interpolate(torch.from_numpy(d).permute(2, 0, 1)[None], size=(h, w),
                                             mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
        cap = eps_255 * (np.clip(mask, 0, 1)[..., None] if mask is not None else 1.0)
        return np.clip(up, -cap, cap).astype(np.float32)


def luma_only(d: np.ndarray) -> np.ndarray:
    """Project an RGB perturbation onto luma (same offset on R, G, B): what survives 4:2:0
    video coding and stays temporally consistent when reused across a GOP."""
    return (d @ LUMA)[..., None].repeat(3, axis=2)


# ----------------------------------------------------------------------------- voice

def _band_mask(n: int, sr: int, lo: float = 1000.0, hi: float = 4000.0):
    import torch
    f = torch.fft.rfftfreq(n, 1 / sr)
    return ((f >= lo) & (f <= hi)).float()


def audio_codec_proxy(x, generator=None):
    """Differentiable stand-in for MP3/Opus/phone codecs: random low-pass (3.4-7 kHz),
    8-bit mu-law quantisation (straight-through) and additive noise, at 16 kHz."""
    import torch
    g = generator
    r = torch.rand(3, generator=g)
    X = torch.fft.rfft(x)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / 16000).to(x.device)
    cut = 3400 + float(r[0]) * 3600
    X = X * torch.sigmoid((cut - f) / 100.0)
    y = torch.fft.irfft(X, n=x.shape[-1])
    if float(r[1]) < 0.5:
        mu = 255.0
        c = torch.sign(y) * torch.log1p(mu * y.abs().clamp(max=1)) / torch.log1p(torch.tensor(mu))
        q = torch.round((c + 1) * 127.5) / 127.5 - 1
        c = c + (q - c).detach()
        y = torch.sign(c) * ((1 + mu) ** c.abs() - 1) / mu
    if float(r[2]) < 0.5:
        y = y + 10 ** (-35 / 20) * y.std() * torch.randn(y.shape, generator=g).to(y)
    return y


def load_speaker_encoder(device):
    """SpeechBrain ECAPA-TDNN as a differentiable (B, N) @16 kHz -> (B, D) module."""
    import torch
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier  # older speechbrain
    clf = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": str(device)})
    clf.eval()

    def encode(w):
        lens = torch.ones(w.shape[0], device=w.device)
        feats = clf.mods.compute_features(w)
        feats = clf.mods.mean_var_norm(feats, lens)
        return clf.mods.embedding_model(feats, lens).flatten(1)

    return encode


class VoiceDisruptor:
    """PGD that pushes the speaker embedding of codec(x + delta) away from the true speaker."""

    def __init__(self, device=None, encoder: Optional[Callable] = None, iters: int = 60,
                 window_s: float = 3.0, seed: int = 0):
        import torch
        self.torch = torch
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = encoder or load_speaker_encoder(self.device)
        self.iters, self.window, self.seed = iters, int(window_s * 16000), seed

    def perturbation(self, x16: np.ndarray, bound: np.ndarray) -> np.ndarray:
        """x16: mono 16 kHz float; bound: per-sample cap (same length). Returns delta (float64)."""
        torch = self.torch
        out = np.zeros_like(x16, dtype=np.float64)
        g = torch.Generator().manual_seed(self.seed)
        for s in range(0, len(x16), self.window):
            seg = x16[s:s + self.window]
            if len(seg) < 4000:                    # < 0.25 s: nothing for the encoder to latch onto
                continue
            x = torch.from_numpy(seg.astype(np.float32))[None].to(self.device)
            b = torch.from_numpy(bound[s:s + self.window].astype(np.float32))[None].to(self.device)
            band = _band_mask(x.shape[-1], 16000).to(self.device)
            with torch.no_grad():
                e0 = self.encoder(x)
            delta = torch.zeros_like(x)
            step = b * 0.1
            for i in range(self.iters):
                delta.requires_grad_(True)
                y = audio_codec_proxy(x + delta, g)
                loss = torch.nn.functional.cosine_similarity(self.encoder(y), e0).sum()
                grad, = torch.autograd.grad(loss, delta)
                with torch.no_grad():
                    delta = delta - step * grad.sign()
                    delta = torch.fft.irfft(torch.fft.rfft(delta) * band, n=x.shape[-1])   # stay in band
                    delta = torch.maximum(torch.minimum(delta, b), -b)
            out[s:s + len(seg)] = delta.detach().cpu().numpy()[0]
        return out


def try_voice_disruptor(device=None, **kw) -> Optional[VoiceDisruptor]:
    try:
        return VoiceDisruptor(device, **kw)
    except Exception as e:
        warnings.warn(f"voice disruption disabled (needs torch + speechbrain): {type(e).__name__}: {e}")
        return None
