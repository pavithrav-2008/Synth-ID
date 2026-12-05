# Person A: Experiment Log

One row per run. Keep `runs/<name>/run_config.json` and `summary.csv` for every row.

| date | run | config / change | eps | iters | codec | PSNR | SSIM | LPIPS | target_l2 orig→prot | jpeg75 target_l2 | edit result | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-04 | smoke | baseline, synthetic 256px | 8 | 10 | identity | | | | 1.270 → 0.709 | | n/a | pipeline check only (CPU, 1.3 s/iter) |
| 2026-12-04 | smoke-eot | codec_eot.json, synthetic 256px | 4 / 8 | 5 | identity | 42.95 / 39.46 | 0.964 / 0.912 | 0.016 / 0.036 | 1.270 → 1.204 / 1.235 | 1.258 / 1.249 | n/a | script check only; 5 iters is far too few to judge strength |

## Planned ablations (Step 6)
- [ ] target: gray vs pattern vs noise (judge by edit_check grids, not latent distance)
- [ ] dist: l2 vs cosine; mode: target vs hybrid
- [ ] eps sweep 4/8/12 → visibility table (baseline checkpoint for B)
- [ ] quality_range: none vs [50,95] vs [30,95]
- [ ] iters 100 / 200 / 300 vs disruption
- [ ] grad_smooth 0 / 3 / 5 (low-frequency constraint)
- [ ] transfer: attack SD 1.5 VAE, test on a second editor (e.g. SD 2.1 / SDXL VAE)

## What worked / failed / notes for the generator phase
_(fill in)_
