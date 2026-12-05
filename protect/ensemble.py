"""Weighted ensemble of vision encoders attacked jointly, for cross-model transferability.

A perturbation tuned against one encoder often does nothing to another. Attacking several
encoders at once (different VAEs, CLIP-style image encoders) is the standard way to make it
transfer to models that were never seen during optimisation.

    from protect.ensemble import EncoderEnsemble
    ens = EncoderEnsemble.from_spec({"sd15_vae": 1.0, "sdxl_vae": 1.0, "clip_laion_b32": 0.5}, device="cuda")
    x_prot = protect(x, 6/255, codec=codec_layer, encoder=ens)

Each member turns its encoder distance into a *normalised* loss so members with very different
embedding scales can share one objective:

    target : d(f(y), f(t)) / d(f(x), f(t))          1 at the start, 0 = reached the junk target t
    shift  : -d(f(y), f(x)) / d(f(x), f(t))         -1 = moved as far from x as the junk target is
    hybrid : target - w * d(f(y), f(x)) / d(f(x), f(t))

Combined objective:  sum_i w_i * L_i / sum_i w_i.  With ``grad="balanced"`` (default) each
member's gradient is rescaled to the same mean magnitude before weighting, so one encoder with a
large raw gradient cannot dictate the sign of every PGD step (helps transfer, as in ensemble
attacks such as SVRE / MI-FGSM-ensemble).

Members load lazily from the Hugging Face cache (local first, download once). Any member that
cannot load is skipped with a warning; ``ens.members`` lists what was actually loaded.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

LOSS_KINDS = ("target", "shift", "hybrid")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class MemberSpec:
    kind: str                         # "vae" | "clip" | "openclip"
    model_id: str
    subfolder: Optional[str] = None
    loss: str = "target"              # see LOSS_KINDS
    dist: str = "l2"                  # "l2" | "cosine"
    fp16_ok: bool = True              # safe to run under CUDA fp16 autocast
    pretrained: Optional[str] = None  # open_clip only
    note: str = ""


# Encoders an attacker's editing pipeline is likely to run on an uploaded photo.
REGISTRY: Dict[str, MemberSpec] = {
    "sd15_vae": MemberSpec("vae", "stable-diffusion-v1-5/stable-diffusion-v1-5", "vae",
                           note="SD 1.x / 2.x img2img and inpainting latent space"),
    "sd_vae_ft_mse": MemberSpec("vae", "stabilityai/sd-vae-ft-mse",
                                note="same encoder as SD 1.x; the synthid pipeline's default VAE"),
    "sdxl_vae": MemberSpec("vae", "madebyollin/sdxl-vae-fp16-fix",
                           note="SDXL-family editors (SDXL, Playground, Kolors, AuraFlow ...)"),
    "flux_vae": MemberSpec("vae", "ostris/Flex.1-alpha", "vae",
                           note="FLUX-family 16-channel VAE (same weights as FLUX.1)"),
    "clip_laion_b32": MemberSpec("clip", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K", loss="shift", dist="cosine",
                                 note="OpenCLIP ViT-B/32 (LAION-2B): image conditioning, captioning, retrieval"),
    "clip_openai_l14": MemberSpec("clip", "openai/clip-vit-large-patch14", loss="shift", dist="cosine",
                                  note="OpenAI CLIP ViT-L/14: SD 1.x conditioning family, IP-Adapter-style encoders"),
    "openclip_vit_h14": MemberSpec("openclip", "ViT-H-14", pretrained="laion2b_s32b_b79k", loss="shift",
                                   dist="cosine", note="needs `pip install open_clip_torch`; SD 2.x / unCLIP"),
}


def _dist(a: torch.Tensor, b: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-sample distance, shape (B,)."""
    if kind == "l2":
        return (a - b).pow(2).flatten(1).mean(1)
    return 1.0 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)


def _rep(t: torch.Tensor, n: int) -> torch.Tensor:
    """Repeat a per-image tensor (B, ...) to a batch of n = k*B copies (or broadcast a single one)."""
    if t.shape[0] == n:
        return t
    if t.shape[0] == 1:
        return t.expand(n, *t.shape[1:])
    if n % t.shape[0]:
        raise ValueError(f"batch {n} is not a whole number of copies of {t.shape[0]} images")
    return t.repeat(n // t.shape[0], *([1] * (t.dim() - 1)))


def _match(ref: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Resize a spatial reference latent to z (if a codec/augmentation changed H, W) and repeat it."""
    if ref.dim() == 4 and ref.shape[-2:] != z.shape[-2:]:
        ref = F.interpolate(ref, size=z.shape[-2:], mode="bilinear", align_corners=False)
    return _rep(ref, z.shape[0])


# ----------------------------------------------------------------------------- encoders
class CLIPImageEncoder(nn.Module):
    """Differentiable CLIP image embedding (transformers checkpoint), input (B,3,H,W) in [0,1].
    Preprocessing mirrors CLIPImageProcessor (shortest side -> size, centre crop, normalise)."""

    def __init__(self, model_id: str, device="cpu", dtype=torch.float32):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()   # the unused text-tower keys are expected, not an error
        try:
            m = CLIPVisionModelWithProjection.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True)
        except (OSError, ValueError):
            m = CLIPVisionModelWithProjection.from_pretrained(model_id, torch_dtype=dtype)
        self.model = m.eval().requires_grad_(False).to(device)
        self.size = int(m.config.image_size)
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)
        self.to(device)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        s = self.size / min(h, w)
        nh, nw = max(self.size, round(h * s)), max(self.size, round(w * s))
        x = F.interpolate(x.float(), size=(nh, nw), mode="bicubic", align_corners=False, antialias=s < 1)
        top, left = (nh - self.size) // 2, (nw - self.size) // 2
        x = x[..., top:top + self.size, left:left + self.size]
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pv = self.preprocess(x).to(next(self.model.parameters()).dtype)
        return self.model(pixel_values=pv).image_embeds.float()


class OpenCLIPImageEncoder(nn.Module):
    """Differentiable open_clip image embedding (optional dependency)."""

    def __init__(self, arch: str, pretrained: str, device="cpu"):
        super().__init__()
        import open_clip  # noqa: F401  (ImportError -> member skipped)
        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.model = model.eval().requires_grad_(False).to(device)
        size = model.visual.image_size
        self.size = size[0] if isinstance(size, (tuple, list)) else int(size)
        mean = getattr(model.visual, "image_mean", None) or CLIP_MEAN
        std = getattr(model.visual, "image_std", None) or CLIP_STD
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self.to(device)

    preprocess = CLIPImageEncoder.preprocess

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(self.preprocess(x)).float()


_CACHE: Dict[Tuple, nn.Module] = {}


def load_member(name: str, device: Union[str, torch.device] = "cpu", dtype: torch.dtype = torch.float32) -> nn.Module:
    """Build (and cache) the encoder for a registry name."""
    spec = REGISTRY[name]
    key = (name, str(device), dtype)
    if key not in _CACHE:
        if spec.kind == "vae":
            from .encoder import load_vae_encoder
            enc = load_vae_encoder(spec.model_id, spec.subfolder, device=device, dtype=dtype)
        elif spec.kind == "clip":
            enc = CLIPImageEncoder(spec.model_id, device=device, dtype=dtype)
        elif spec.kind == "openclip":
            enc = OpenCLIPImageEncoder(spec.model_id, spec.pretrained, device=device)
        else:
            raise ValueError(f"unknown member kind {spec.kind!r}")
        _CACHE[key] = enc
    return _CACHE[key]


# ----------------------------------------------------------------------------- members
class Member:
    """One ensemble member: an encoder plus its normalised loss."""

    def __init__(self, name: str, encoder: Callable[[torch.Tensor], torch.Tensor], weight: float = 1.0,
                 loss: str = "target", dist: str = "l2", hybrid_weight: float = 0.5, fp16_ok: bool = True):
        if loss not in LOSS_KINDS:
            raise ValueError(f"loss must be one of {LOSS_KINDS}")
        if dist not in ("l2", "cosine"):
            raise ValueError("dist must be l2 or cosine")
        if weight < 0:
            raise ValueError("weights must be >= 0")
        self.name, self.encoder, self.weight = name, encoder, float(weight)
        self.loss, self.dist, self.hybrid_weight, self.fp16_ok = loss, dist, hybrid_weight, fp16_ok
        self.e_orig: Optional[torch.Tensor] = None
        self.e_target: Optional[torch.Tensor] = None
        self.scale: Optional[torch.Tensor] = None
        self.seconds = 0.0          # time spent in this member (forward + backward), for profiling

    @torch.no_grad()
    def setup(self, x: torch.Tensor, target_img: torch.Tensor) -> None:
        self.e_orig = self.encoder(x).float()
        self.e_target = self.encoder(target_img).float()
        self.scale = _dist(self.e_orig, _match(self.e_target, self.e_orig), self.dist).clamp_min(1e-8)

    def per_sample(self, e: torch.Tensor, e_ref: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Normalised loss (B,) for embeddings e of a batch made of repeated copies of the image batch."""
        scale = _rep(self.scale, e.shape[0])
        ref = _match(self.e_orig if e_ref is None else e_ref, e)
        if self.loss == "target":
            return _dist(e, _match(self.e_target, e), self.dist) / scale
        if self.loss == "shift":
            return -_dist(e, ref, self.dist) / scale
        return (_dist(e, _match(self.e_target, e), self.dist) - self.hybrid_weight * _dist(e, ref, self.dist)) / scale

    @torch.no_grad()
    def measure(self, y: torch.Tensor) -> Dict[str, List[float]]:
        """Deviation of images y (same batch as setup) from the clean image, for reports."""
        e = self.encoder(y).float()
        shift = _dist(e, _match(self.e_orig, e), self.dist)
        to_t = _dist(e, _match(self.e_target, e), self.dist)
        t0 = _dist(_match(self.e_orig, e), _match(self.e_target, e), self.dist)
        return {"shift": shift.tolist(), "rel_shift": (shift / t0.clamp_min(1e-8)).tolist(),
                "toward_target_pct": (100 * (1 - to_t / t0.clamp_min(1e-8))).tolist()}


class EncoderEnsemble:
    """Weighted ensemble objective used by :func:`protect.protect` (pass it as ``encoder=``)."""

    def __init__(self, members: Iterable[Member], grad: str = "balanced", amp: str = "auto"):
        self.members: List[Member] = [m for m in members if m.weight > 0]
        if not self.members:
            raise ValueError("ensemble needs at least one member with weight > 0")
        if grad not in ("balanced", "sum"):
            raise ValueError("grad must be 'balanced' or 'sum'")
        if amp not in ("auto", "on", "off"):
            raise ValueError("amp must be auto|on|off")
        self.grad, self.amp = grad, amp
        self.skipped: Dict[str, str] = {}

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def from_spec(cls, weights: Mapping[str, float], device: Union[str, torch.device] = "cpu",
                  grad: str = "balanced", amp: str = "auto", strict: bool = False,
                  loader: Callable[[str, Union[str, torch.device]], nn.Module] = None) -> "EncoderEnsemble":
        """Build from {registry name: weight}. Members that fail to load are skipped (unless strict)."""
        loader = loader or (lambda n, d: load_member(n, d))
        members, skipped = [], {}
        for name, w in weights.items():
            if name not in REGISTRY:
                raise KeyError(f"unknown ensemble member {name!r}; known: {sorted(REGISTRY)}")
            spec = REGISTRY[name]
            try:
                enc = loader(name, device)
            except Exception as e:  # offline, gated repo, missing optional package ...
                if strict:
                    raise
                skipped[name] = f"{type(e).__name__}: {e}"[:300]
                warnings.warn(f"ensemble: skipping {name}: {skipped[name]}")
                continue
            members.append(Member(name, enc, w, spec.loss, spec.dist, fp16_ok=spec.fp16_ok))
        ens = cls(members, grad=grad, amp=amp)
        ens.skipped = skipped
        return ens

    @property
    def names(self) -> List[str]:
        return [m.name for m in self.members]

    def weights(self) -> Dict[str, float]:
        total = sum(m.weight for m in self.members)
        return {m.name: m.weight / total for m in self.members}

    # -- autocast -----------------------------------------------------------------------------
    def _autocast(self, device: torch.device, member: Member):
        on = self.amp == "on" or (self.amp == "auto" and device.type == "cuda")
        if not on or not member.fp16_ok:
            return torch.autocast(device_type=device.type, enabled=False)
        dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        return torch.autocast(device_type=device.type, dtype=dtype)

    # -- protect() hooks ----------------------------------------------------------------------
    def setup(self, x: torch.Tensor, target_img: torch.Tensor) -> None:
        for m in self.members:
            with self._autocast(x.device, m):
                m.setup(x, target_img)

    def loss_and_grad(self, y: torch.Tensor, e_ref_imgs: Optional[torch.Tensor] = None
                      ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Gradient of the combined objective w.r.t. the codec output y (any batch of copies of the
        image batch), one member graph at a time (peak memory = one encoder's graph).

        Returns (dL/dy, {member: mean normalised loss}).
        """
        y_leaf = y.detach().requires_grad_(True)
        total = torch.zeros_like(y_leaf)
        losses: Dict[str, float] = {}
        w = self.weights()
        for m in self.members:
            t0 = time.perf_counter()
            e_ref = None
            if e_ref_imgs is not None and m.loss != "target":
                with torch.no_grad(), self._autocast(y.device, m):
                    e_ref = m.encoder(e_ref_imgs).float()
            with self._autocast(y.device, m):
                per = m.per_sample(m.encoder(y_leaf).float(), e_ref)
            g, = torch.autograd.grad(per.sum(), y_leaf)
            g = g.float()
            if self.grad == "balanced":
                g = g / g.abs().flatten(1).mean(1).clamp_min(1e-12).view(-1, 1, 1, 1)
            total += w[m.name] * g
            losses[m.name] = per.detach().mean().item()
            m.seconds += time.perf_counter() - t0
        return total, losses

    @torch.no_grad()
    def measure(self, y: torch.Tensor) -> Dict[str, Dict[str, List[float]]]:
        out = {}
        for m in self.members:
            with self._autocast(y.device, m):
                out[m.name] = m.measure(y)
        return out
