"""PGD protector: push the VAE latent of codec(aug(x + delta)) toward a junk target.

    minimise  L(E(codec(aug(x + delta))))   s.t.  ||delta||_inf <= eps,  0 <= x + delta <= 1

Loss modes
    target : dist(z, z_target)                      (junk target latent, default)
    shift  : -dist(z, z_orig)                       (push away from the original)
    hybrid : dist(z, z_target) - w * dist(z, z_orig)
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .codec import identity_codec

LOSS_MODES = ("target", "shift", "hybrid")
DIST_FNS = ("l2", "cosine")


@dataclass
class ProtectConfig:
    eps: float = 8 / 255
    iters: int = 200
    step_size: Optional[float] = None       # None -> eps / 10
    step_schedule: str = "cosine"            # "cosine" | "linear" | "constant"
    min_step_frac: float = 0.1               # final step = step_size * min_step_frac
    mode: str = "target"                     # see LOSS_MODES
    dist: str = "l2"                         # see DIST_FNS
    target: str = "gray"                     # "gray" | "pattern" | "noise" | image path
    hybrid_weight: float = 0.5
    random_start: bool = True
    quality_range: Optional[Tuple[float, float]] = None  # sampled per iter, passed as codec(x, quality=q)
    eot_samples: int = 1                     # gradient samples averaged per step
    resize_range: Optional[Tuple[float, float]] = None   # EoT random rescale, e.g. (0.75, 1.0)
    max_shift: int = 0                       # EoT random translation (px, circular), 0 = off
    grad_smooth: int = 0                     # odd box-blur kernel on the gradient (low-freq bias), 0 = off
    rate_weight: float = 0.0                 # weight of the bitrate proxy (total variation of delta), 0 = off
    seed: int = 0
    log_every: int = 0                       # print every N iters, 0 = silent

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ProtectConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"Unknown ProtectConfig keys: {sorted(unknown)}")
        d = dict(d)
        for k in ("quality_range", "resize_range"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(**d)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if not (0 < self.eps <= 1):
            raise ValueError("eps must be in (0, 1] (pixel scale [0,1]; e.g. 8/255)")
        if self.iters < 1 or self.eot_samples < 1:
            raise ValueError("iters and eot_samples must be >= 1")
        if self.mode not in LOSS_MODES:
            raise ValueError(f"mode must be one of {LOSS_MODES}")
        if self.dist not in DIST_FNS:
            raise ValueError(f"dist must be one of {DIST_FNS}")
        if self.step_schedule not in ("cosine", "linear", "constant"):
            raise ValueError("step_schedule must be cosine|linear|constant")
        if self.grad_smooth and self.grad_smooth % 2 == 0:
            raise ValueError("grad_smooth must be odd (or 0)")
        if self.rate_weight < 0:
            raise ValueError("rate_weight must be >= 0")


# ----------------------------------------------------------------------------- helpers

def _dist(z: torch.Tensor, ref: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-sample distance, shape (B,)."""
    if kind == "l2":
        return (z - ref).pow(2).flatten(1).mean(1)
    return 1.0 - F.cosine_similarity(z.flatten(1), ref.flatten(1), dim=1)


def _match(ref: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Resize/expand a reference latent to z's shape (needed if codec/aug changed H, W)."""
    if ref.shape[-2:] != z.shape[-2:]:
        ref = F.interpolate(ref, size=z.shape[-2:], mode="bilinear", align_corners=False)
    if ref.shape[0] != z.shape[0]:
        ref = ref.expand(z.shape[0], *ref.shape[1:])
    return ref


def _step_at(cfg: ProtectConfig, base: float, i: int) -> float:
    if cfg.step_schedule == "constant" or cfg.iters == 1:
        return base
    t = i / (cfg.iters - 1)
    lo = base * cfg.min_step_frac
    if cfg.step_schedule == "linear":
        return base + (lo - base) * t
    return lo + 0.5 * (base - lo) * (1 + math.cos(math.pi * t))


def _sample_aug(cfg: ProtectConfig, h: int, w: int, gen: torch.Generator) -> Callable[[torch.Tensor], torch.Tensor]:
    """Sample one differentiable geometric transform (same params usable on x and x_adv)."""
    ops = []
    if cfg.resize_range is not None:
        lo, hi = cfg.resize_range
        s = lo + (hi - lo) * torch.rand(1, generator=gen).item()
        nh, nw = max(8, int(round(h * s / 8)) * 8), max(8, int(round(w * s / 8)) * 8)
        if (nh, nw) != (h, w):
            ops.append(lambda x, nh=nh, nw=nw: F.interpolate(x, size=(nh, nw), mode="bilinear",
                                                              align_corners=False, antialias=True))
    if cfg.max_shift > 0:
        dy, dx = torch.randint(-cfg.max_shift, cfg.max_shift + 1, (2,), generator=gen).tolist()
        if dy or dx:
            ops.append(lambda x, dy=dy, dx=dx: torch.roll(x, shifts=(dy, dx), dims=(2, 3)))

    def apply(x: torch.Tensor) -> torch.Tensor:
        for op in ops:
            x = op(x)
        return x

    return apply


def _call_codec(codec, x: torch.Tensor, quality: Optional[float]) -> torch.Tensor:
    return codec(x) if quality is None else codec(x, quality=quality)


def _rate_proxy(delta: torch.Tensor) -> torch.Tensor:
    """Differentiable bitrate proxy: mean absolute neighbour difference (total variation) of delta.
    High-frequency perturbation energy is what costs bits after JPEG/H.264, so penalising TV keeps
    the file-size delta small. Summed over the batch like the disruption loss."""
    tv_h = (delta[..., 1:, :] - delta[..., :-1, :]).abs().flatten(1).mean(1)
    tv_w = (delta[..., :, 1:] - delta[..., :, :-1]).abs().flatten(1).mean(1)
    return (tv_h + tv_w).sum()


# ----------------------------------------------------------------------------- main API

def protect(
    image: torch.Tensor,
    eps: Optional[float] = None,
    codec: Callable[..., torch.Tensor] = identity_codec,
    *,
    config: Optional[ProtectConfig] = None,
    encoder: Optional[torch.nn.Module] = None,
    target_latent: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    return_info: bool = False,
    **overrides: Any,
):
    """Return a protected copy of `image`.

    Args:
        image: (B,3,H,W) or (3,H,W) tensor in [0,1]. H, W should be multiples of 8.
        eps: L-inf budget in [0,1] pixel units (8/255 default). Overrides config.eps.
        codec: differentiable compression layer, `codec(x, quality=None)`; identity stub by default.
        config: ProtectConfig; keyword `overrides` (e.g. iters=100) are applied on top.
        encoder: module mapping [0,1] images -> latents. Default: SD 1.5 VAE encoder on image.device.
        target_latent: precomputed junk latent (1,C,h,w); default built from config.target.
        mask: optional perceptual budget map in [0,1], broadcastable to (B,1,H,W) or (B,3,H,W).
            The per-pixel cap becomes eps * mask (textured regions get the full budget, flat
            regions less). Without it the cap is the plain scalar eps.
        return_info: also return a dict with loss history, timings and final distances.

    Returns:
        protected tensor (same shape as input, detached), or (protected, info).
    """
    cfg = ProtectConfig(**{**(config.to_dict() if config else {}), **overrides})
    if eps is not None:
        cfg.eps = float(eps)
    cfg.validate()

    squeeze = image.dim() == 3
    x = (image.unsqueeze(0) if squeeze else image).detach().float()
    if x.dim() != 4 or x.shape[1] != 3:
        raise ValueError(f"image must be (B,3,H,W) or (3,H,W), got {tuple(image.shape)}")
    if x.min() < 0 or x.max() > 1:
        raise ValueError("image values must be in [0,1]")
    device = x.device
    B, _, H, W = x.shape

    if encoder is None:
        from .encoder import load_vae_encoder
        encoder = load_vae_encoder(device=device)

    if mask is not None:
        mask = mask.to(device).float()
        if mask.dim() == 2:
            mask = mask[None, None]
        elif mask.dim() == 3:
            mask = mask[None]
        if mask.min() < 0 or mask.max() > 1:
            raise ValueError("mask values must be in [0,1]")
        bound = (cfg.eps * mask).expand_as(x)
    else:
        bound = torch.full_like(x, cfg.eps)
    if hasattr(encoder, "loss_and_grad"):                  # protect.ensemble.EncoderEnsemble
        return _protect_ensemble(x, codec, cfg, encoder, bound, return_info, squeeze)

    gen = torch.Generator().manual_seed(cfg.seed)
    t0 = time.perf_counter()

    with torch.no_grad():
        z_orig = encoder(x)
        if cfg.mode in ("target", "hybrid") and target_latent is None:
            from .targets import make_target_latent
            target_latent = make_target_latent(encoder, cfg.target, H, W, device=device, seed=cfg.seed)
        if target_latent is not None:
            target_latent = target_latent.to(device).float()

    def loss_fn(z: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
        if cfg.mode == "target":
            per = _dist(z, _match(target_latent, z), cfg.dist)
        elif cfg.mode == "shift":
            per = -_dist(z, _match(z_ref, z), cfg.dist)
        else:
            per = _dist(z, _match(target_latent, z), cfg.dist) - cfg.hybrid_weight * _dist(z, _match(z_ref, z), cfg.dist)
        return per.sum()  # sum keeps per-sample gradients independent of batch size

    base_step = cfg.step_size if cfg.step_size is not None else cfg.eps / 10
    if cfg.random_start:
        delta = (torch.rand(x.shape, generator=gen) * 2 - 1).to(device) * bound * 0.5
    else:
        delta = torch.zeros_like(x)
    delta = (x + delta).clamp(0, 1) - x

    use_aug = cfg.resize_range is not None or cfg.max_shift > 0
    history = []
    for i in range(cfg.iters):
        delta.requires_grad_(True)
        grad = torch.zeros_like(x)
        loss_val = 0.0
        for _ in range(cfg.eot_samples):
            q = None
            if cfg.quality_range is not None:
                lo, hi = cfg.quality_range
                q = lo + (hi - lo) * torch.rand(1, generator=gen).item()
            aug = _sample_aug(cfg, H, W, gen) if use_aug else (lambda t: t)
            z = encoder(_call_codec(codec, aug(x + delta), q))
            z_ref = None
            if cfg.mode != "target":
                with torch.no_grad():
                    z_ref = encoder(aug(x)) if use_aug else z_orig
            loss = loss_fn(z, z_ref)
            if cfg.rate_weight > 0:
                loss = loss + cfg.rate_weight * _rate_proxy(delta)
            g, = torch.autograd.grad(loss, delta)
            grad += g
            loss_val += loss.item() / (B * cfg.eot_samples)

        with torch.no_grad():
            if cfg.grad_smooth:
                k = cfg.grad_smooth
                grad = F.avg_pool2d(grad, k, stride=1, padding=k // 2, count_include_pad=False)
            delta = delta.detach() - _step_at(cfg, base_step, i) * grad.sign()
            delta = torch.maximum(torch.minimum(delta, bound), -bound)
            delta = (x + delta).clamp(0, 1) - x

        history.append(loss_val)
        if cfg.log_every and (i % cfg.log_every == 0 or i == cfg.iters - 1):
            print(f"[protect] iter {i + 1}/{cfg.iters} loss {loss_val:.5f}")

    x_adv = (x + delta).clamp(0, 1).detach()
    out = x_adv.squeeze(0) if squeeze else x_adv
    if not return_info:
        return out

    with torch.no_grad():
        z_adv = encoder(x_adv)
        info: Dict[str, Any] = {
            "config": cfg.to_dict(),
            "loss_history": history,
            "seconds": time.perf_counter() - t0,
            "linf": delta.abs().max().item(),
            "latent_shift_l2": _dist(z_adv, z_orig, "l2").tolist(),
        }
        if target_latent is not None:
            info["target_dist_l2_before"] = _dist(z_orig, _match(target_latent, z_orig), "l2").tolist()
            info["target_dist_l2_after"] = _dist(z_adv, _match(target_latent, z_adv), "l2").tolist()
    return out, info


def _protect_ensemble(x: torch.Tensor, codec, cfg: ProtectConfig, ens, bound: torch.Tensor,
                      return_info: bool, squeeze: bool):
    """PGD against several encoders at once (``protect.ensemble.EncoderEnsemble``).

    Same loop as the single-encoder path (budget, mask, EoT, codec, step schedule, gradient
    smoothing, rate penalty); the loss is the ensemble's normalised, per-member balanced
    objective (each member's mode / distance comes from the ensemble, not from ``cfg.mode``).
    The ensemble gives dL/dy at the codec output y; it is pulled back through codec and
    augmentation to delta with one extra backward pass."""
    from .targets import make_target_image

    device = x.device
    B, _, H, W = x.shape
    gen = torch.Generator().manual_seed(cfg.seed)
    t0 = time.perf_counter()
    ens.setup(x, make_target_image(cfg.target, H, W, device=device, seed=cfg.seed))

    base_step = cfg.step_size if cfg.step_size is not None else cfg.eps / 10
    delta = (torch.rand(x.shape, generator=gen) * 2 - 1).to(device) * bound * 0.5 if cfg.random_start \
        else torch.zeros_like(x)
    delta = (x + delta).clamp(0, 1) - x
    use_aug = cfg.resize_range is not None or cfg.max_shift > 0
    history, member_hist = [], {n: [] for n in ens.names}
    for i in range(cfg.iters):
        delta.requires_grad_(True)
        grad = torch.zeros_like(x)
        sums = {n: 0.0 for n in ens.names}
        for _ in range(cfg.eot_samples):
            q = None
            if cfg.quality_range is not None:
                lo, hi = cfg.quality_range
                q = lo + (hi - lo) * torch.rand(1, generator=gen).item()
            aug = _sample_aug(cfg, H, W, gen) if use_aug else (lambda t: t)
            y = _call_codec(codec, aug(x + delta), q)
            with torch.no_grad():
                ref = aug(x) if use_aug else None
            g_y, losses = ens.loss_and_grad(y, ref)
            g, = torch.autograd.grad(y, delta, grad_outputs=g_y.to(y.dtype),
                                     retain_graph=cfg.rate_weight > 0)
            if cfg.rate_weight > 0:
                g = g + torch.autograd.grad(cfg.rate_weight * _rate_proxy(delta), delta)[0]
            grad += g
            for n, v in losses.items():
                sums[n] += v / cfg.eot_samples

        with torch.no_grad():
            if cfg.grad_smooth:
                k = cfg.grad_smooth
                grad = F.avg_pool2d(grad, k, stride=1, padding=k // 2, count_include_pad=False)
            delta = delta.detach() - _step_at(cfg, base_step, i) * grad.sign()
            delta = torch.maximum(torch.minimum(delta, bound), -bound)
            delta = (x + delta).clamp(0, 1) - x
        w = ens.weights()
        history.append(sum(w[n] * v for n, v in sums.items()))
        for n, v in sums.items():
            member_hist[n].append(v)
        if cfg.log_every and (i % cfg.log_every == 0 or i == cfg.iters - 1):
            print(f"[protect] iter {i + 1}/{cfg.iters} " + " ".join(f"{n} {v:.4f}" for n, v in sums.items()))

    x_adv = (x + delta).clamp(0, 1).detach()
    out = x_adv.squeeze(0) if squeeze else x_adv
    if not return_info:
        return out
    info: Dict[str, Any] = {
        "config": cfg.to_dict(), "loss_history": history, "member_loss_history": member_hist,
        "weights": ens.weights(), "members": ens.measure(x_adv), "skipped": dict(ens.skipped),
        "seconds": time.perf_counter() - t0, "linf": delta.abs().max().item(),
    }
    return out, info
