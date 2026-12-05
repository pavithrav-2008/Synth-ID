"""Protect a folder of images and log the eps vs disruption vs visibility table.

Examples
  python scripts/run_protect.py --input data/images --out runs/baseline --config configs/protect/baseline.json
  python scripts/run_protect.py --input data/images --out runs/sweep --eps 4 8 12 --iters 100 --size 256
  python scripts/run_protect.py --input data/images --out runs/codec --config configs/protect/codec_eot.json \
         --codec eval.codec:codec_layer

eps on the command line is in /255 units. Outputs per run dir:
  eps{E}/<name>.png       protected images (lossless)
  results.jsonl           one row per (image, eps)
  summary.csv             mean per eps
  run_config.json         exact config + args used
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root (protect/ + eval/)

from protect import ProtectConfig, load_codec, protect  # noqa: E402
from protect.encoder import DEFAULT_MODEL_ID, DEFAULT_SUBFOLDER, load_vae_encoder  # noqa: E402
from protect.io import list_images, load_image, save_image  # noqa: E402
from protect.metrics import lpips_dist, psnr, real_jpeg, ssim  # noqa: E402
from protect.targets import make_target_latent  # noqa: E402


def l2(a, b):
    return (a - b).pow(2).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="JSON ProtectConfig")
    ap.add_argument("--eps", type=float, nargs="*", help="eps values in /255 (sweep); overrides config")
    ap.add_argument("--iters", type=int)
    ap.add_argument("--target", help="gray | pattern | noise | image path")
    ap.add_argument("--codec", default="identity", help="'identity' or 'module:attr'")
    ap.add_argument("--size", type=int, default=512, help="square crop size (multiple of 8); 0 = keep")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jpeg", type=int, nargs="*", default=[90, 75, 50],
                    help="real JPEG qualities for survival spot check")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--subfolder", default=DEFAULT_SUBFOLDER)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp16", action="store_true", help="fp16 VAE (CUDA only)")
    args = ap.parse_args()

    if args.size and args.size % 8:
        ap.error("--size must be a multiple of 8")
    if args.fp16 and args.device == "cpu":
        ap.error("--fp16 requires CUDA")

    cfg = ProtectConfig.from_dict(json.loads(Path(args.config).read_text())) if args.config else ProtectConfig()
    if args.iters:
        cfg.iters = args.iters
    if args.target:
        cfg.target = args.target
    eps_list = [e / 255 for e in args.eps] if args.eps else [cfg.eps]
    cfg.validate()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    codec = load_codec(args.codec)
    torch.manual_seed(cfg.seed)
    enc = load_vae_encoder(args.model, args.subfolder or None, args.device,
                           torch.float16 if args.fp16 else torch.float32)

    paths = list_images(args.input)
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        sys.exit(f"No images found in {args.input}")

    (out / "run_config.json").write_text(json.dumps({
        "config": cfg.to_dict(), "eps_list_255": [e * 255 for e in eps_list], "args": vars(args),
        "torch": torch.__version__, "python": platform.python_version(),
    }, indent=2))

    rows = []
    with open(out / "results.jsonl", "w") as f:
        for p in paths:
            x = load_image(p, size=args.size or None).to(args.device)
            H, W = x.shape[-2:]
            zt = make_target_latent(enc, cfg.target, H, W, device=args.device, seed=cfg.seed) \
                if cfg.mode != "shift" else None
            with torch.no_grad():
                z0 = enc(x)
            for eps in eps_list:
                xp, info = protect(x, eps, codec, config=cfg, encoder=enc, target_latent=zt, return_info=True)
                save_image(xp, out / f"eps{round(eps * 255)}" / f"{p.stem}.png")
                row = {
                    "image": p.name, "eps_255": round(eps * 255, 3), "seconds": round(info["seconds"], 2),
                    "linf_255": round(info["linf"] * 255, 3),
                    "psnr": round(psnr(x, xp), 3), "ssim": round(ssim(x, xp), 5),
                    "lpips": lpips_dist(x, xp),
                    "latent_shift_l2": info["latent_shift_l2"][0],
                    "final_loss": info["loss_history"][-1],
                }
                with torch.no_grad():
                    if zt is not None:
                        row["target_l2_orig"] = l2(z0, zt)
                        row["target_l2_prot"] = l2(enc(xp), zt)
                    for q in args.jpeg:
                        # survival spot check: does the latent effect persist after real JPEG?
                        zj = enc(real_jpeg(xp, q))
                        zj0 = enc(real_jpeg(x, q))
                        row[f"jpeg{q}_shift_l2"] = l2(zj, zj0)
                        if zt is not None:
                            row[f"jpeg{q}_target_l2"] = l2(zj, zt)
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(json.dumps(row))

    keys = [k for k in rows[0] if k not in ("image",)]
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eps_255", "n"] + [k for k in keys if k != "eps_255"])
        for eps in sorted({r["eps_255"] for r in rows}):
            rs = [r for r in rows if r["eps_255"] == eps]
            means = []
            for k in keys:
                if k == "eps_255":
                    continue
                vals = [r[k] for r in rs if isinstance(r.get(k), (int, float)) and r[k] != float("inf")]
                means.append(round(sum(vals) / len(vals), 5) if vals else "")
            w.writerow([eps, len(rs)] + means)
    print(f"\nWrote {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
