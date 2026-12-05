"""Command-line benchmark: ``python -m eval.run --help``.

Examples::

    python -m eval.run --synthetic 4 --encoders toy                 # smoke test, no downloads
    python -m eval.run --data data/images --protect protect:protect # Person A's protector
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import torch

from ._ops import default_device
from .codec import CodecConfig, CodecLayer, identity_codec
from .config import load_config
from .data import ImageFolder, SyntheticImages
from .harness import bind_protect, evaluate
from .plots import available_metrics, plot_attacks, plot_survival
from .stubs import fake_protect
from .transforms import default_suite

PLOT_METRICS = ("vae_retention", "vae_dist", "clip_cos", "toy_retention", "residual_retention", "residual_rms_255")


def _jsonable(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else str(o)          # NaN / inf are not valid JSON
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def _load_protect(spec: str) -> Callable:
    if spec == "stub":
        return fake_protect
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr or "protect")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m eval.run", description="Protection survival benchmark")
    p.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    p.add_argument("--data", help="image folder (default: data_dir from the config)")
    p.add_argument("--synthetic", type=int, default=0, help="use N synthetic images instead (smoke test)")
    p.add_argument("--protect", default="stub", help="'stub' (random noise) or 'module:function'")
    p.add_argument("--eps", type=float, help="L-inf budget in 1/255 units (default: eps_255 from config)")
    p.add_argument("--codec", choices=["layer", "identity"], default="layer", help="codec handed to protect()")
    p.add_argument("--encoders", default="vae,clip", help="comma list from vae,clip,toy ('' = none)")
    p.add_argument("--editor", action="store_true", help="also run SD img2img edits (downloads SD)")
    p.add_argument("--diffusion-purifier", action="store_true", help="add SD img2img purifier attacks")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--no-baseline", action="store_true", help="skip the random-noise baseline run")
    p.add_argument("--max-images", type=int)
    p.add_argument("--device")
    p.add_argument("--out", default="results/latest")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    torch.manual_seed(int(cfg["seed"]))
    device = torch.device(a.device) if a.device else default_device()
    eps = (a.eps if a.eps is not None else float(cfg["eps_255"])) / 255.0
    size = int(cfg["image_size"])
    dataset = (SyntheticImages(a.synthetic, size=min(size, 256), seed=int(cfg["seed"])) if a.synthetic
               else ImageFolder(a.data or cfg["data_dir"], size=size))

    from .models import Img2Img, build_encoders  # heavy imports only when needed
    names = [n.strip() for n in a.encoders.split(",") if n.strip()]
    encoders = build_encoders(cfg["models"], names, device=device)
    purifier = editor = None
    if a.diffusion_purifier or a.editor:
        sd = Img2Img(cfg["models"]["sd"], device=device)
        if a.diffusion_purifier:
            purifier = lambda x, strength: sd(x, prompt="", strength=strength, guidance=1.0)  # noqa: E731
        if a.editor:
            editor = lambda x: sd(x, prompt=cfg["eval"]["editor_prompt"],  # noqa: E731
                                  strength=float(cfg["eval"]["editor_strength"]))
    suite = default_suite(**cfg["eval"], diffusion_purifier=purifier)

    codec = CodecLayer(CodecConfig.from_dict(cfg["codec"])) if a.codec == "layer" else identity_codec
    methods = {a.protect: bind_protect(_load_protect(a.protect), eps, codec)}
    if not a.no_baseline and a.protect != "stub":
        methods["random noise (same eps)"] = bind_protect(fake_protect, eps)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, fn in methods.items():
        print(f"== {label}  eps={eps * 255:g}/255  images={len(dataset)}  device={device}")
        results[label] = evaluate(fn, dataset, transforms=suite, encoders=encoders, device=device,
                                  use_lpips=not a.no_lpips, size_qualities=cfg["eval"]["size_qualities"],
                                  editor=editor, max_images=a.max_images)

    meta = {"eps_255": eps * 255, "protect": a.protect, "codec": a.codec, "config": cfg,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__}
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable({"meta": meta, "results": results}), f, indent=2)

    first = next(iter(results.values()))
    for metric in [m for m in PLOT_METRICS if m in available_metrics(first)]:
        plot_survival(results, metric, title=f"{metric} vs. attack strength").savefig(out_dir / f"survival_{metric}.png", dpi=130)
        plot_attacks(results, metric).savefig(out_dir / f"attacks_{metric}.png", dpi=130)

    for label, r in results.items():
        imp, fs = r["imperceptibility"], r["file_size"]
        line = f"[{label}] PSNR {imp['psnr']['mean']:.2f} dB, SSIM {imp['ssim']['mean']:.4f}"
        if "lpips" in imp:
            line += f", LPIPS {imp['lpips']['mean']:.4f}"
        line += f", JPEG-Q75 size {fs['jpeg_q75_size_pct']['mean']:+.2f}%" if "jpeg_q75_size_pct" in fs else ""
        print(line)
    print(f"wrote {out_dir / 'results.json'} and plots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
