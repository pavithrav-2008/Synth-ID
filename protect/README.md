# protect/: Person A, Protection Engine

PGD protector that pushes Stable Diffusion 1.5's VAE latent of an image toward a junk target
under a hard L∞ cap, with Person B's differentiable codec optionally in the loop.

## Interface (locked with Person B)

```python
from protect import protect, ProtectConfig

x_prot = protect(x, eps=8/255, codec=codec_layer)          # x: (B,3,H,W) or (3,H,W), [0,1]
x_prot, info = protect(x, 8/255, codec_layer, config=cfg, return_info=True, iters=100)
```

- `codec(x, quality=None) -> Tensor` in [0,1], differentiable. Default is `identity_codec` (stub).
  If `quality_range` is set, `protect` samples q per iteration and calls `codec(x, quality=q)`;
  otherwise it calls `codec(x)`, leaving B's codec to randomize.
- If the codec crops or resizes, the target latent is resized to match (bilinear).
- Output: detached tensor with the same shape, `|x_prot - x|∞ ≤ eps`, values in [0,1].
- H and W should be multiples of 8 (`protect.io.load_image` handles this).
- For B's `evaluate(protect_fn, dataset)`:
  `functools.partial(protect, eps=8/255, codec=identity_codec, config=cfg)`.

## Config (`ProtectConfig`, JSON in `configs/`)

| key | default | meaning |
|---|---|---|
| eps | 8/255 | L∞ budget |
| iters | 200 | PGD iterations |
| step_size | eps/10 | initial step; decays per `step_schedule` (cosine) to `min_step_frac`×step |
| mode | target | `target` (junk latent), `shift` (away from original), `hybrid` |
| dist | l2 | `l2` or `cosine` |
| target | gray | `gray`, `pattern` (checkerboard), `noise` (structured), or an image path |
| quality_range | null | e.g. [30, 95]: sampled per iteration and passed to codec |
| eot_samples | 1 | gradient samples averaged per step (EoT) |
| resize_range / max_shift | null / 0 | A-side EoT: random rescale and circular shift |
| grad_smooth | 0 | odd box-blur on the gradient (low-frequency bias, helps JPEG survival) |

- `configs/protect/baseline.json`: no codec, the no-compression baseline.
- `configs/protect/codec_eot.json`: codec in the loop with quality 30-95, resize, shift and gradient smoothing.
- `configs/protect/pipeline.json` / `fast.json`: used by the integrated pipeline (`synthid/`). Quality is
  left to B's codec (so its double-JPEG / crop / screenshot EoT runs), plus `rate_weight` and `grad_smooth`.

Integration additions (backwards compatible): `protect(..., mask=M)` makes the cap `eps * M` per pixel
(perceptual mask in [0,1]); `rate_weight` adds a total-variation bitrate proxy to the loss.

## Running

```bash
python -m pytest tests/test_protect.py -q                   # fast, mock encoder, no download
python scripts/run_protect.py --input data/images --out runs/baseline --config configs/protect/baseline.json --eps 4 8 12
python scripts/run_protect.py --input data/images --out runs/codec --config configs/protect/codec_eot.json \
       --codec eval.codec:codec_layer
python scripts/edit_check.py --orig data/images --prot runs/baseline/eps8 --out runs/baseline/edits
```

`run_protect.py` writes protected PNGs, `results.jsonl`, `summary.csv` (ε vs. disruption vs. PSNR/SSIM/LPIPS)
and a real-JPEG survival spot check (`jpeg{q}_shift_l2`, `jpeg{q}_target_l2`).
`edit_check.py` writes `[orig | orig edit | protected | protected edit]` grids, which give ground truth
because latent distance alone is not proof of disruption.

## Timing (CPU, measured)
On CPU the SD VAE runs at about 1.3 s per PGD iteration at 256×256, and roughly 4× that at 512×512.
200 iterations at 512 takes about 15-20 min per image on CPU, so use a GPU for sweeps.
The first VAE load downloads about 330 MB.
