# Person B module: compression layer, evaluation, demo

Implements Person B's deliverables from `project_overview_no_mvp.md` section 13 and SRS section 2:
`codec_layer`, `evaluate(protect_fn, dataset)`, survival plots, purifier tests and the Gradio demo.
Person A's code goes in `protect/`; nothing here depends on it.

```
eval/
  codec.py       codec_layer (locked interface), CodecLayer/CodecConfig, diff_jpeg, identity_codec
  augment.py     differentiable, shape-preserving EoT augmentations (crop, rescale, shift, screenshot, blur, noise)
  transforms.py  real attacks for evaluation: Pillow JPEG/WebP, resize, crop, re-upload chains, purifiers
  metrics.py     PSNR, SSIM, LPIPS, L-inf, RMS
  models.py      target models: SD VAE encoder, CLIP image encoder, SD img2img (editor + diffusion purifier)
  harness.py     evaluate(), bind_protect()
  plots.py       survival curves and attack bar charts
  data.py        ImageFolder (shared image set), SyntheticImages (smoke tests)
  stubs.py       fake_protect: random-noise stand-in for protect() and the noise baseline
  run.py         CLI benchmark: python -m eval.run
demo/app.py      Gradio demo
configs/default.yaml  shared config (seed, eps, model ids, codec and eval settings)
tests/           pytest suite
```

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
```

## The interface for Person A

```python
from eval import codec_layer, identity_codec, CodecLayer, CodecConfig

y = codec_layer(x)          # x: (B,3,H,W) in [0,1]. Random JPEG Q30-95 per sample + random EoT augmentations
y = codec_layer(x, 75)      # deterministic JPEG Q75, no augmentation (also accepts one quality per sample)
y = identity_codec(x)       # no-compression stub, same signature
```

* Output has the same shape, dtype and device as the input and lies in [0, 1]. Gradients flow to `x`.
* Augmentations never change the shape, so a fixed-shape junk-target latent still lines up.
* Reproducible randomness: `codec_layer(x, generator=torch.Generator().manual_seed(0))`.
* Ablations (e.g. "quality range sampled during optimisation"): pass
  `codec=CodecLayer(CodecConfig(quality_range=(50, 95)))` to `protect`, or build it from the
  `codec:` block of the YAML with `CodecConfig.from_dict(cfg["codec"])`.
* The codec always runs in fp32 internally (autocast is disabled inside it) and casts back.

### How faithful the JPEG proxy is

The forward pass follows libjpeg (what Pillow, OpenCV and most platforms use): 8-bit input,
JFIF YCbCr, 4:2:0 box downsampling, edge-replicated MCU padding, 8x8 orthonormal DCT, IJG
quality scaling of the Annex K tables (bit-exact with Pillow's tables, tested for Q1-100),
quantisation, IDCT, clipping, "fancy" (bilinear) chroma upsampling and 8-bit output. Each
rounding/clipping is exact forward and straight-through backward. `tests/test_codec.py` checks the
proxy against real Pillow JPEG output at Q30/50/75/95 (see the numbers in the test run).
`rounding: cubic` switches coefficient rounding to the Shin & Song polynomial if STE gradients
turn out too coarse for PGD.

## Evaluation

```python
from eval import evaluate, bind_protect, ImageFolder, default_suite
from eval.models import build_encoders
from protect import protect                      # Person A

results = evaluate(bind_protect(protect, eps=8/255, codec=codec_layer),
                   ImageFolder("data/images", size=512),
                   encoders=build_encoders(cfg["models"], ["vae", "clip"]))
```

or from the command line (writes `results.json` and plots to `--out`):

```
python -m eval.run --synthetic 4 --encoders toy                    # smoke test, no downloads
python -m eval.run --data data/images --protect protect:protect    # real run, + random-noise baseline
python -m eval.run --data data/images --protect protect:protect --diffusion-purifier --editor
```

What `evaluate` reports (mean, std, median, min, max, n for each):

| Group | Metrics |
|---|---|
| `imperceptibility` | `psnr`, `ssim`, `lpips`, `linf_255`, `l2_rms_255` (protected vs. original, both 8-bit) |
| `file_size` | `jpeg_q{75,90,95}_size_pct`, `png_size_pct`, `webp_q80_size_pct` and matching `_bpp_delta` |
| `survival[attack]` | per encoder: `<enc>_dist`, `<enc>_cos`, `<enc>_retention`; model-free: `residual_rms_255`, `residual_retention` |
| `edits[attack]` | with an `editor`: `edit_psnr`, `edit_ssim`, `edit_lpips`, `edit_<enc>_cos` between the two edits |
| `timing` | `protect_s` per image |

`retention` = distance under the attack / distance with no attack: 1.0 means the attack removed
none of the protection's effect on that encoder, 0 means it removed all of it. A protector is only
useful where it stays above the random-noise baseline at the same eps, which `eval.run` plots on
the same axes.

Attacks (`default_suite`, all through real encoders, not the proxy): JPEG Q30-95, WebP Q50/75/90,
downscale 0.5/0.75 and back, centre crops 0.5/0.75/0.9, re-upload chains (double JPEG 90->70,
"social upload" 75 % + Q80, two-platform chain, 125 % screenshot), purifiers (Gaussian blur
sigma 0.5/1/2, JPEG Q75 + blur, 3x3 median) and, with `--diffusion-purifier`, SD img2img at
strength 0.1/0.2 with an empty prompt. The re-upload chains are simulations; real Instagram /
WhatsApp round trips still have to be done by hand before the final report.

## Demo

```
.venv\Scripts\python demo\app.py          # http://127.0.0.1:7860
```

Upload an image, protect it (Person A's `protect()` if importable, else the noise stub), download
the protected PNG, apply any attack, plot survival curves for that image, and run the same SD
img2img edit on the original and the protected image.

## Known limits of this module

* Images only. Video (H.264/H.265 proxy, ffmpeg validation) and audio (MP3/Opus/EnCodec proxy)
  are later phases in the build order; ffmpeg is not installed yet.
* EoT augmentation parameters are drawn once per call and shared across the batch.
* Survival numbers from `SyntheticImages` are only smoke tests; use the shared photo set.
