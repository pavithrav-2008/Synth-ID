"""Ground-truth check: run SD 1.5 img2img on original vs protected images with identical
prompt/seed. Originals should edit cleanly; protected ones should come out distorted.

  python scripts/edit_check.py --orig data/images --prot runs/baseline/eps8 --out runs/baseline/edits

Heavy: downloads SD 1.5 (~4 GB) and needs `transformers`. On CPU expect minutes per image;
use --steps 20 --size 512 or run on a GPU machine.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protect.encoder import DEFAULT_MODEL_ID  # noqa: E402
from protect.io import list_images, load_image, to_pil  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--prot", required=True, help="folder of protected PNGs (same stems as --orig)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="a photo of a person on the beach, high quality")
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from diffusers import StableDiffusionImg2ImgPipeline
    from PIL import Image

    dtype = torch.float16 if args.device != "cpu" else torch.float32
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        args.model, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False
    ).to(args.device)
    pipe.set_progress_bar_config(disable=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prot_dir = Path(args.prot)
    paths = list_images(args.orig)
    if args.limit:
        paths = paths[: args.limit]

    for p in paths:
        pp = prot_dir / f"{p.stem}.png"
        if not pp.exists():
            print(f"skip {p.name}: no protected file {pp}")
            continue
        pair = []
        for src in (load_image(p, args.size), load_image(pp, args.size)):
            g = torch.Generator(device="cpu").manual_seed(args.seed)
            img = pipe(prompt=args.prompt, image=to_pil(src), strength=args.strength,
                       num_inference_steps=args.steps, guidance_scale=args.guidance, generator=g).images[0]
            pair.append((to_pil(src), img))
        # grid: [orig | orig edit | protected | protected edit]
        s = args.size
        grid = Image.new("RGB", (4 * s, s))
        for i, im in enumerate([pair[0][0], pair[0][1], pair[1][0], pair[1][1]]):
            grid.paste(im.resize((s, s)), (i * s, 0))
        grid.save(out / f"{p.stem}_grid.png")
        print(f"wrote {out / (p.stem + '_grid.png')}")


if __name__ == "__main__":
    main()
