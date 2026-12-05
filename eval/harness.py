"""Evaluation harness: ``evaluate(protect_fn, dataset) -> Dict[str, Any]`` (SRS 2.3).

For every image: protect it, store both versions as 8-bit (as they would be shared), then measure

* imperceptibility: PSNR, SSIM, LPIPS, L-inf and RMS change (in 1/255 units);
* file-size delta of the protected vs. original image under real JPEG / WebP / PNG encoders;
* survival: for every attack ``T`` (real codecs, resizes, crops, re-upload chains, purifiers),
  compare ``T(original)`` with ``T(protected)`` through each target encoder:
  ``<enc>_dist`` (RMS embedding distance), ``<enc>_cos`` (cosine similarity, lower = more
  disrupted) and ``<enc>_retention`` = dist under T / dist with no attack (1.0 = the attack
  removed none of the protection, 0 = all of it). ``residual_rms_255`` / ``residual_retention``
  do the same in pixel space and need no model;
* optional: an ``editor`` (e.g. SD img2img) run on both images for selected attacks.
"""
from __future__ import annotations

import math
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

import torch
import torch.nn.functional as F
from PIL import Image

from ._ops import default_device
from .metrics import LPIPS, linf_255, psnr, rms_255, ssim
from .transforms import HAS_WEBP, Transform, default_suite, encode, identity, pil_to_tensor, quantize

ProtectFn = Callable[[torch.Tensor], torch.Tensor]


def bind_protect(protect: Callable, eps: float, codec: Optional[Callable] = None, **kwargs) -> ProtectFn:
    """Turn ``protect(media, eps, codec=...)`` into the ``protect_fn(x) -> x_protected`` that
    :func:`evaluate` expects. ``eps`` is in [0, 1] units (8/255, not 8)."""
    if codec is None:
        return lambda x: protect(x, eps, **kwargs)
    return lambda x: protect(x, eps, codec=codec, **kwargs)


def _as_image(item) -> torch.Tensor:
    if isinstance(item, (tuple, list)):
        item = item[0]
    if isinstance(item, Image.Image):
        return pil_to_tensor(item)
    if not isinstance(item, torch.Tensor):
        raise TypeError(f"dataset items must be tensors or PIL images, got {type(item).__name__}")
    t = item[0] if item.dim() == 4 and item.shape[0] == 1 else item
    if t.dim() != 3 or t.shape[0] != 3:
        raise ValueError(f"expected a (3, H, W) image, got {tuple(item.shape)}")
    return t.float() / 255.0 if t.dtype == torch.uint8 else t.float()


def _items(dataset, max_images: Optional[int]):
    if hasattr(dataset, "__len__") and hasattr(dataset, "__getitem__"):
        n = len(dataset) if max_images is None else min(len(dataset), max_images)
        return (dataset[i] for i in range(n)), n
    if max_images is None:
        data = list(dataset)
    else:
        data = []
        for item in dataset:
            if len(data) >= max_images:
                break
            data.append(item)
    return iter(data), len(data)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _stats(values: List[float]) -> Dict[str, float]:
    t = torch.tensor(values, dtype=torch.float64)
    t = t[~torch.isnan(t)]
    if t.numel() == 0:
        return {"mean": math.nan, "std": math.nan, "median": math.nan, "min": math.nan, "max": math.nan, "n": 0}
    return {"mean": t.mean().item(), "std": t.std(unbiased=False).item() if t.numel() > 1 else 0.0,
            "median": t.median().item(), "min": t.min().item(), "max": t.max().item(), "n": int(t.numel())}


def _aggregate(dicts: List[Mapping[str, float]]) -> Dict[str, Dict[str, float]]:
    keys: List[str] = []
    for d in dicts:
        keys += [k for k in d if k not in keys]
    return {k: _stats([d[k] for d in dicts if k in d]) for k in keys}


def _ratio(a: float, b: float) -> float:
    return a / b if b > 1e-12 else math.nan


def _file_sizes(x: torch.Tensor, xa: torch.Tensor, qualities: Iterable[int]) -> Dict[str, float]:
    h, w = x.shape[-2:]
    out: Dict[str, float] = {}
    codecs = [("jpeg", "JPEG", int(q)) for q in qualities] + [("png", "PNG", None)]
    if HAS_WEBP:
        codecs.append(("webp", "WEBP", 80))
    for tag, fmt, q in codecs:
        name = f"{tag}_q{q}" if q is not None else tag
        s0, s1 = len(encode(x, fmt, q)), len(encode(xa, fmt, q))
        out[f"{name}_size_pct"] = 100.0 * (s1 - s0) / s0
        out[f"{name}_bpp_delta"] = 8.0 * (s1 - s0) / (h * w)
    return out


def evaluate(protect_fn: ProtectFn, dataset, *, transforms: Optional[List[Transform]] = None,
             encoders: Optional[Mapping[str, Callable]] = None, device=None, use_lpips: bool = True,
             size_qualities: Iterable[int] = (75, 90, 95), editor: Optional[Callable] = None,
             editor_transforms: Iterable[str] = ("identity", "jpeg_q75"), max_images: Optional[int] = None,
             keep_per_image: bool = False, progress: bool = True) -> Dict[str, Any]:
    """Run the full benchmark. ``protect_fn`` maps a (1, 3, H, W) tensor in [0, 1] (on ``device``)
    to its protected version; wrap Person A's ``protect`` with :func:`bind_protect`.
    ``dataset`` yields (3, H, W) tensors / PIL images (or tuples whose first item is one)."""
    device = torch.device(device) if device is not None else default_device()
    given = list(transforms) if transforms is not None else default_suite()
    names = [t.name for t in given]
    if len(set(names)) != len(names):
        raise ValueError("transform names must be unique")
    # identity runs first: it is the reference for every retention ratio
    suite = ([t for t in given if t.name == "identity"][:1] or [identity()]) + [t for t in given if t.name != "identity"]
    encoders = dict(encoders or {})
    editor_set = set(editor_transforms) if editor is not None else set()
    size_qualities = [int(q) for q in size_qualities]

    lp = None
    if use_lpips:
        try:
            lp = LPIPS(device=device)
        except Exception as e:  # optional dependency / weights download
            print(f"[evaluate] LPIPS disabled: {type(e).__name__}: {e}", file=sys.stderr)

    items, n = _items(dataset, max_images)
    records: List[Dict[str, Any]] = []
    for i, item in enumerate(items):
        x = quantize(_as_image(item))                        # stored originals are 8-bit
        xd = x[None].to(device)
        _sync(device)
        t0 = time.perf_counter()
        xa = protect_fn(xd)
        _sync(device)
        elapsed = time.perf_counter() - t0
        if not isinstance(xa, torch.Tensor) or tuple(xa.shape) != tuple(xd.shape):
            raise ValueError(f"protect_fn must return a tensor of shape {tuple(xd.shape)}")
        xa = quantize(xa.detach().float()[0].cpu())          # the protected file is 8-bit too

        rec: Dict[str, Any] = {"index": i, "protect_s": elapsed}
        imp = {"psnr": psnr(x, xa).item(), "ssim": ssim(x, xa).item(),
               "linf_255": linf_255(x, xa).item(), "l2_rms_255": rms_255(x, xa).item()}
        if lp is not None:
            imp["lpips"] = lp(x, xa).item()
        rec["imperceptibility"] = imp
        rec["file_size"] = _file_sizes(x, xa, size_qualities)

        surv: Dict[str, Dict[str, float]] = {}
        edits: Dict[str, Dict[str, float]] = {}
        ref: Dict[str, float] = {}
        for T in suite:
            tc, ta = T(x), T(xa)
            res = rms_255(tc, ta).item()
            m = {"residual_rms_255": res}
            if T.name == "identity":
                ref["residual"] = res
            m["residual_retention"] = _ratio(res, ref["residual"])
            if encoders:
                pair = torch.stack([tc, ta]).to(device)
                for name, enc in encoders.items():
                    with torch.no_grad():
                        e = enc(pair).float().flatten(1)
                    d = (e[1] - e[0]).pow(2).mean().sqrt().item()
                    if T.name == "identity":
                        ref[name] = d
                    m[f"{name}_dist"] = d
                    m[f"{name}_cos"] = F.cosine_similarity(e[0], e[1], dim=0).item()
                    m[f"{name}_retention"] = _ratio(d, ref[name])
            surv[T.name] = m
            if T.name in editor_set:
                edits[T.name] = _edit_metrics(editor, tc, ta, encoders, lp, device)
        rec["survival"] = surv
        if edits:
            rec["edits"] = edits
        records.append(rec)
        if progress:
            print(f"[evaluate] {i + 1}/{n}  protect {elapsed:.2f}s  PSNR {imp['psnr']:.2f} dB  "
                  f"L-inf {imp['linf_255']:.1f}/255", file=sys.stderr, flush=True)

    if not records:
        raise ValueError("dataset is empty")
    out: Dict[str, Any] = {
        "n_images": len(records),
        "imperceptibility": _aggregate([r["imperceptibility"] for r in records]),
        "file_size": _aggregate([r["file_size"] for r in records]),
        "survival": {T.name: {"family": T.family, "param": T.param, "kind": T.kind,
                              "metrics": _aggregate([r["survival"][T.name] for r in records])} for T in suite},
        "timing": {"protect_s": _stats([r["protect_s"] for r in records])},
        "encoders": list(encoders),
        "transforms": [T.name for T in suite],
    }
    if editor_set:
        out["edits"] = {name: _aggregate([r["edits"][name] for r in records if name in r.get("edits", {})])
                        for name in [T.name for T in suite if T.name in editor_set]}
    if keep_per_image:
        out["per_image"] = records
    return out


def _edit_metrics(editor: Callable, tc: torch.Tensor, ta: torch.Tensor, encoders: Mapping[str, Callable],
                  lp: Optional[LPIPS], device: torch.device) -> Dict[str, float]:
    """Edit both versions with the same seed; a protected image should edit *differently*
    (low PSNR / high LPIPS / low cosine between the two edits)."""
    with torch.no_grad():
        ed = editor(torch.stack([tc, ta]).to(device)).float().clamp(0, 1)
    ec, ea = ed[0].cpu(), ed[1].cpu()
    m = {"edit_psnr": psnr(ec, ea).item(), "edit_ssim": ssim(ec, ea).item()}
    if lp is not None:
        m["edit_lpips"] = lp(ec, ea).item()
    for name, enc in encoders.items():
        with torch.no_grad():
            e = enc(ed).float().flatten(1)
        m[f"edit_{name}_cos"] = F.cosine_similarity(e[0], e[1], dim=0).item()
    return m
