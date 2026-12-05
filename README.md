<div align="center">

# Synth-ID

**Proactive Deepfake Shield — Adversarial image poisoning engineered to survive social-media compression.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Target](https://img.shields.io/badge/target-SD%201.5%20VAE-8A2BE2)
![Interface](https://img.shields.io/badge/interface-Gradio-F97316?logo=gradio&logoColor=white)

</div>

---

## Executive Summary

With just a 10-second voice note or a handful of public photos from social media, bad actors can synthesize convincing deepfakes to defraud families, impersonate executives on live video calls, or spread disinformation. Waiting to verify manipulated media *after* it has gone viral is too late.

**Synth-ID** is the **proactive image-shielding engine** for a **Deepfake Shield & Live Fake-Media Detector** platform. Before a creator publishes a photo online, Synth-ID injects a bounded adversarial perturbation that steers generative models' internal representation (the Stable Diffusion 1.5 VAE latent space) toward a meaningless "junk" target—causing downstream AI editors and face-swappers to output broken, unusable artifacts.

Unlike naive perturbations that are stripped away the moment an image is uploaded, Synth-ID optimizes **through a differentiable JPEG codec with random resizes, crops, shifts, and blur (Expectation over Transformation)** so the protection persists through real-world social-media re-compression pipelines.

---

## Contents

1. [Problem Statement Alignment & Dual-Defense Scope](#1-problem-statement-alignment--dual-defense-scope)
2. [Evaluation Focus Alignment](#2-evaluation-focus-alignment)
3. [How It Works](#3-how-it-works)
4. [System Architecture & Code Quality](#4-system-architecture--code-quality)
5. [The Protection Engine](#5-the-protection-engine)
6. [Shield Studio — Accessibility & Efficiency](#6-shield-studio--accessibility--efficiency)
7. [Testing & Evaluation Harness](#7-testing--evaluation-harness)
8. [Visibility vs. Protection Trade-Off](#8-visibility-vs-protection-trade-off)
9. [Security & Responsible Implementation](#9-security--responsible-implementation)
10. [Setup & Hardware Benchmarks](#10-setup--hardware-benchmarks)
11. [Commands](#11-commands)
12. [Known Limitations & Roadmap](#12-known-limitations--roadmap)

---

## 1. Problem Statement Alignment & Dual-Defense Scope

Defending against modern deepfake impersonation requires a two-way architecture: **proactive poisoning before publication** and **real-time detection during live communication**.

```mermaid
flowchart TB
    subgraph L1["Layer 1: Proactive Shield Studio (Pre-Publication)"]
        direction LR
        P1["Image Shielding<br/>(Synth-ID PGD + EoT)<br/>Status: Implemented"]
        P2["Compression Survival<br/>Benchmark Harness<br/>Status: Implemented"]
        P3["Voice/Video Poisoning &<br/>Tamper-Proof Stamp<br/>Status: Roadmap"]
    end

    subgraph L2["Layer 2: Live Fake-Media Detector (Real-Time Call Defense)"]
        direction LR
        D1["Browser Extension Overlay<br/>Per-Second Face & Voice Alerts<br/>Status: Implemented (MVP)"]
    end

    U1["Creator publishes media"] --> L1
    L1 --> M["Protected Media Online<br/>AI cloners output junk"]
    U2["Live Video Call"] --> L2
    L2 --> A["Real-Time Alert +<br/>Suspicious Region/Timestamp"]

    style P1 fill:#1e40af,color:#fff,stroke:#1e3a8a
    style P2 fill:#1e40af,color:#fff,stroke:#1e3a8a
    style P3 fill:#475569,color:#fff,stroke:#334155
    style D1 fill:#1e40af,color:#fff,stroke:#1e3a8a
```

| Platform Component | Role in Dual-Defense Scenario | Current Status |
|---|---|---|
| **Proactive Image Shield** | Poisons creator photos before posting so AI editors produce distorted junk, even after platform re-compression. | **Implemented** (`protect/`, `eval/`, `demo/app.py`) |
| **Compression Survival Benchmark** | Proves the shield outperforms random noise after JPEG, WebP, rescaling, cropping, blur, and re-upload chains. | **Implemented** (`eval/`, `scripts/edit_check.py`) |
| **Voice/Video Shield & Tamper-Proof Stamp** | Extends adversarial poisoning to 10-second voice clips, video frames, and cryptographic provenance stamps. | **Roadmap** |
| **Live Call Deepfake Detector** | Chrome extension + local service that scores face and voice every second during browser calls, alerts green/amber/red, and highlights suspicious timestamps and face regions. Nothing is recorded. | **Implemented (MVP)** (`detect/`, `extension/`; see [detect/README.md](detect/README.md)) |

---

## 2. Evaluation Focus Alignment

| Focus Area | Impact Tier | Implementation in Synth-ID |
|---|---|---|
| **Problem Statement Alignment** | **High Impact** | Directly delivers the proactive "Shield before posting" defense against AI photo editing and cloning, engineered to survive social-media JPEG/resize pipelines, with a clear architectural path to audio/video and live detection. |
| **Code Quality** | **High Impact** | Strict modular separation (`protect/`, `eval/`, `demo/`, `scripts/`, `configs/`, `tests/`), locked tensor interfaces, config-driven experiments (`YAML`/`JSON`), and graceful fallback logic (`identity_codec`). |
| **Testing** | **High Impact** | Offline `pytest` unit suite using mock/toy encoders (zero downloads), automated survival benchmark (`eval.run`) against a random-noise baseline, and Stable Diffusion 1.5 `img2img` ground-truth verification (`edit_check.py`). |
| **Efficiency** | **Medium Impact** | Optimizes perturbations at working resolution ($\le 512\text{ px}$) and bicubically transfers them to full-resolution originals (1080p/4K), keeping GPU runtime to ~15–60s on an RTX 5050 without sacrificing photo sharpness. |
| **Security** | **Medium Impact** | 100% local execution (user photos never leave the device), strictly clamped $L_\infty$ pixel budgets, defensive-only design, and transparent disclosure of visibility/strength trade-offs. |
| **Accessibility** | **Low Impact** | No-code **Shield Studio** (Gradio) with two plain-language presets (**Invisible** vs. **Maximum**), automatic EXIF rotation handling, live iteration progress bar, and one-click lossless PNG download. |

---

## 3. How It Works

```mermaid
flowchart LR
    A["Creator's Photo"] --> B["Synth-ID Shield<br/>protect()"]
    B --> C["Protected Photo<br/>(Normal to Human Eyes)"]
    C --> D["Social Media Upload<br/>JPEG · Resize · Crop"]
    D --> E["Scammer's AI Editor<br/>(SD 1.5 img2img)"]
    E --> F["Broken, Distorted Output<br/>(Design Goal)"]

    A -.-> G["Unprotected Upload"] -.-> H["Scammer's AI Editor"] -.-> I["Convincing Deepfake"]

    style B fill:#1d4ed8,color:#fff,stroke:#1e3a8a
    style F fill:#b91c1c,color:#fff,stroke:#7f1d1d
    style I fill:#15803d,color:#fff,stroke:#14532d
```

> **Note:** "Normal to Human Eyes" applies to the **Invisible** mode. See [Section 8: Visibility vs. Protection Trade-Off](#8-visibility-vs-protection-trade-off) for measured PSNR/SSIM metrics.

---

## 4. System Architecture & Code Quality

The repository is organized into decoupled modules with locked interfaces so the protection engine, differentiable codec, evaluation harness, and UI can be tested, swapped, or extended independently.

```mermaid
flowchart TB
    subgraph A["protect/ — Proactive Shield Engine"]
        direction TB
        A1["attack.py<br/>PGD Loop · ProtectConfig"]
        A2["encoder.py<br/>SD 1.5 VAE Encoder"]
        A3["targets.py<br/>Junk Target Latents"]
        A4["perceptual.py<br/>Texture Masking"]
        A5["codec.py<br/>load_codec()"]
    end

    subgraph B["eval/ — Codec & Survival Benchmark"]
        direction TB
        B1["codec.py<br/>Differentiable JPEG codec_layer"]
        B2["augment.py<br/>EoT Augmentations"]
        B3["harness.py<br/>evaluate() · bind_protect()"]
        B4["transforms.py<br/>Real-World Attack Suite"]
        B5["models.py · metrics.py · plots.py"]
    end

    subgraph C["Entry Points"]
        direction TB
        C1["demo/app.py<br/>Shield Studio (Gradio)"]
        C2["scripts/run_protect.py<br/>Batch Shield + Metrics"]
        C3["scripts/edit_check.py<br/>SD img2img Ground Truth"]
        C4["python -m eval.run<br/>Survival Benchmark"]
    end

    CFG[("configs/<br/>default.yaml<br/>baseline.json · codec_eot.json")]

    A5 -- "default: eval.codec:codec_layer" --> B1
    B1 --> B2
    A1 --> A2 & A3 & A4
    C1 --> A1 & B1
    C2 --> A1 & A5
    C4 --> B3 --> A1
    B3 --> B4 & B5
    CFG -.-> C2 & C4 & C1
```

### Repository Layout

```text
protect/   PGD shield engine (SD 1.5 VAE encoder, junk targets, EoT loop, perceptual shaping)
eval/      Differentiable JPEG codec_layer + EoT augmentations, evaluation harness, plots
demo/      Shield Studio (Gradio): Photo / Video / Verify tabs -> Protect -> download
scripts/   run_protect.py (batch shield + metrics), edit_check.py (SD img2img ground truth)
configs/   default.yaml (shared eval config), baseline.json + codec_eot.json (ProtectConfig)
tests/     pytest suite for all modules (mock/toy encoders, zero downloads required)
```

### Locked Interfaces

```python
from protect import protect            # x: (B,3,H,W) or (3,H,W) float in [0,1]; H, W multiples of 8
from eval import codec_layer, bind_protect, evaluate

x_prot = protect(x, eps=8/255, codec=codec_layer)   # same shape/device, |x_prot - x|_inf <= eps
y = codec_layer(x, quality=None)                    # None: random JPEG q in [30, 95] + EoT; q: deterministic JPEG
results = evaluate(bind_protect(protect, 8/255, codec_layer), dataset)
```

- **Graceful Decoupling:** `protect.load_codec()` defaults to `eval.codec:codec_layer` and falls back to `identity_codec` if `eval` is not importable. `protect()` itself defaults to `identity_codec`.
- **Device Transparency:** Execution automatically follows `x.device` (CUDA or CPU), loading the SD 1.5 VAE onto the matching device.

---

## 5. The Protection Engine

`protect()` runs Projected Gradient Descent (PGD). Each iteration nudges pixels within an $L_\infty$ budget so the VAE latent of the **compressed and augmented** image converges toward a flat-gray junk target latent.

```mermaid
flowchart LR
    X["Photo x"] --> ADD(("x + δ"))
    D0["δ: Random Start<br/>Within Budget"] --> ADD
    ADD --> COD["codec_layer<br/>Crop · Rescale · Shift · Blur · Noise<br/>+ Differentiable JPEG q ∈ [30, 95]"]
    COD --> ENC["SD 1.5 VAE Encoder"]
    ENC --> Z["Latent z"]
    T["Junk Target Latent<br/>(Flat Gray)"] --> L
    Z --> L["Loss = ‖z − z_target‖²"]
    L --> G["∇δ Loss<br/>(Averaged Over EoT Samples)"]
    G --> S["Step: δ ← δ − α·sign(∇)<br/>luma_only → Uniform R, G, B Step"]
    S --> P["Project: |δ| ≤ Per-Pixel Budget<br/>texture_mask → Low Budget on Smooth Skin/Sky"]
    P -- "Repeat 200×<br/>(Cosine Step Decay)" --> ADD
    P --> OUT["Protected x + δ"]

    style COD fill:#d97706,color:#fff,stroke:#b45309
    style ENC fill:#6d28d9,color:#fff,stroke:#5b21b6
    style OUT fill:#1d4ed8,color:#fff,stroke:#1e3a8a
```

### Key `ProtectConfig` Parameters

Full parameter reference is available in [protect/README.md](protect/README.md).

| Option | Default | Function |
|---|---|---|
| `eps` | `8/255` | Maximum per-pixel perturbation ($L_\infty$ budget). |
| `iters` | `200` | Number of PGD optimization iterations. |
| `mode` | `target` | `target` (pull toward junk latent), `shift` (push away from original), or `hybrid`. |
| `quality_range` | `null` | `null` delegates all EoT to `codec_layer`; a range applies fixed-quality JPEG per step. |
| `texture_mask` | `0` | Concentrates perturbation in high-texture regions, keeping smooth skin and sky clean. |
| `luma_only` | `false` | Perturbs luminance only, eliminating visible chroma blotches. |

> When `codec_layer` is active and `quality_range` is unset, `codec_layer` owns all augmentation and `protect()` disables its internal `resize_range`/`max_shift` to prevent double-warping gradients.

---

## 6. Shield Studio — Accessibility & Efficiency

Real creators upload high-resolution photos, not $512\text{ px}$ thumbnails. **Shield Studio** (`demo/app.py`) pairs resource efficiency with straightforward usability:

- **Resolution-Decoupled Efficiency:** Optimizes $\delta$ at the working resolution used by generative editors ($\le 512\text{ px}$), then bicubically upscales and clamps $\delta$ onto the full-resolution original—minimizing VRAM usage and compute time while preserving 1080p/4K sharpness.
- **Video:** the Video tab runs the same resolution-decoupled PGD on each GOP keyframe (512 px short side, preset `video`, 30 iters), projected to luma and reused across the GOP, plus the owner-ID watermark in frames and audio. A 30 s 1080p clip takes ~3 min on an RTX 5050; phone rotation is applied so output is upright. Settings: `video_pgd_preset`, `video_pgd_side` in `configs/default.yaml`.
- **Verify tab:** reads the owner ID from any photo, video or audio file and flags face/voice swaps (frame and audio marks that disagree).
- **Accessible Design:** Two plain-language presets (**Invisible** vs. **Maximum**), automatic EXIF orientation correction, live progress bar updates per iteration, and one-click lossless PNG download.

```mermaid
sequenceDiagram
    autonumber
    actor U as Creator
    participant UI as Shield Studio (Gradio)
    participant D as demo/app.py
    participant P as protect() on GPU

    U->>UI: Upload photo (e.g. 1920x1080), select mode, click Protect
    UI->>D: protect_image(photo, mode)
    D->>D: Correct EXIF rotation, downscale to working size (<= 512 px)
    D->>P: protect(x_small, eps, codec_layer, mode options)
    loop 200 iterations
        P-->>UI: Progress callback updates bar
    end
    P->>D: Return x_small + δ
    D->>D: Bicubically upscale δ to 1920x1080, clamp to ±eps
    D->>D: Add δ to original photo, round to 8-bit
    D->>UI: Render preview + lossless PNG download
    UI->>U: Display preview and download button
```

| Mode | Budget ($\epsilon$) | Perceptual Shaping | Visual Appearance |
|---|---|---|---|
| **Invisible** (default) | `4/255` | Luminance only + texture mask `0.8` | No visible artifacts at 100% zoom. |
| **Maximum** | `8/255` | None | Strongest disruption; visible camouflage-like texture. |

---

## 7. Testing & Evaluation Harness

Validation is structured across three tiers:

1. **Unit & Contract Tests (`pytest tests -q`):** Fast, offline verification of tensor shapes, $L_\infty$ bounds, codec gradients, and harness wiring using mock/toy encoders (no model downloads).
2. **Compression Survival Benchmark (`python -m eval.run`):** Shields a dataset, writes real 8-bit files, subjects both originals and protected copies to real-world social-media degradations, and compares retention against a random-noise baseline at the same $\epsilon$.
3. **Ground-Truth Edit Check (`scripts/edit_check.py`):** Runs actual Stable Diffusion 1.5 `img2img` edits on originals versus protected images.

```mermaid
flowchart LR
    DS[("Dataset<br/>data/images or Synthetic")] --> PF["protect_fn<br/>bind_protect(protect, eps, codec)"]
    DS --> Q0["8-bit Original"]
    PF --> Q1["8-bit Protected"]

    Q0 & Q1 --> IMP["Imperceptibility<br/>PSNR · SSIM · LPIPS · L∞ · File Size"]

    Q0 & Q1 --> ATK{"Real-World Attack Suite T"}
    ATK --> J["JPEG q30–95"]
    ATK --> W["WebP"]
    ATK --> R["Rescale · Crop"]
    ATK --> BL["Blur"]
    ATK --> RU["Re-Upload Chains"]
    ATK --> DP["Diffusion Purifier<br/>(Optional)"]

    J & W & R & BL & RU & DP --> EN["Encoders<br/>SD-VAE · CLIP · Toy"]
    EN --> RET["Retention =<br/>dist(after T) / dist(no attack)"]
    RET --> OUT["results.json<br/>+ Survival Plots"]
    IMP --> OUT

    BASE["Random-Noise Baseline<br/>(Same eps)"] -.-> PF
```

A valid shield must outperform the random-noise baseline at the same $\epsilon$. In the smoke test (`--synthetic 2 --encoders toy`), retention after JPEG q30–95 is **~1.0** for `protect` compared to **0.67–0.96** for random noise.

---

## 8. Visibility vs. Protection Trade-Off

Measured on a $1920 \times 1080$ portrait (200 iterations, `codec_layer` in the loop). *Pull toward junk* measures how far the editor's view of the photo (downscaled to $512\text{ px}$, then compressed at JPEG-75) shifts toward the junk target latent.

| Setting | PSNR ($\uparrow$) | SSIM ($\uparrow$) | Pull Toward Junk ($\uparrow$) | Visible at 100% Zoom? |
|---|---|---|---|---|
| `eps 8` (Maximum) | ~32 dB | ~0.80 | ~36% | Yes — camouflage-like pattern |
| `eps 8` + luma + texture mask | 37.9 dB | 0.971 | 18.5% | Slight — faint patches on smooth skin |
| **`eps 4` + luma + texture mask (Invisible)** | **43.8 dB** | **0.991** | **12.2%** | **No** |

```mermaid
quadrantChart
    title Visibility vs. Protection Trade-Off
    x-axis Less Visible --> More Visible
    y-axis Weaker Protection --> Stronger Protection
    quadrant-1 Strong but Visible
    quadrant-2 Ideal Target Zone
    quadrant-3 Invisible but Weaker
    quadrant-4 Ineffective
    Maximum (eps 8): [0.85, 0.85]
    eps 8 + Luma + Mask: [0.45, 0.45]
    Invisible (eps 4): [0.12, 0.30]
```

The pull metric serves as a fast optimization proxy; ground truth is whether a real Stable Diffusion `img2img` edit fails (`scripts/edit_check.py`).

---

## 9. Security & Responsible Implementation

- **Local-First Privacy:** All perturbation and evaluation runs locally on the user's GPU or CPU. Personal photos are never transmitted to external APIs or stored on third-party servers.
- **Strictly Bounded Modifications:** Perturbations are hard-clamped to $[-\epsilon, +\epsilon]$ in $L_\infty$ norm and quantized to valid 8-bit image ranges prior to export.
- **Transparent Security Boundaries:** Synth-ID is a defensive disruption layer, not an absolute cryptographic guarantee. Trade-offs between invisibility and protection strength, along with known codec precision discrepancies, are documented openly so users can make informed decisions.

---

## 10. Setup & Hardware Benchmarks

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 1) Install PyTorch + torchvision for your platform (RTX 50xx requires CUDA 12.8+)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # CUDA 13.0
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU only

# 2) Install remaining dependencies
pip install -r requirements.txt

# 3) Verify GPU availability (otherwise runs on CPU)
python -c "import torch; print(torch.cuda.is_available())"
```

Model weights download automatically from Hugging Face on first use: SD 1.5 VAE (~335 MB) for `protect`, and optionally `sd-vae-ft-mse`/CLIP for evaluation and full SD 1.5 (~4 GB) for `img2img` ground-truth checks.

| Hardware | $256 \times 256$, 200 Iters | $512 \times 512$, 200 Iters |
|---|---|---|
| RTX 5050 Laptop GPU | ~15 s | ~60 s |
| CPU | ~4 min | ~15–20 min |

---

## 11. Commands

```bash
# Shield Studio: Photo / Video / Verify tabs -> http://127.0.0.1:7860
python demo/app.py [--port 7860] [--share]

# Unit tests (fast, offline, no model downloads)
python -m pytest tests -q

# Batch protect a folder of images + log eps vs. disruption vs. visibility (outputs in runs/)
python scripts/run_protect.py --input data/images --out runs/baseline --config configs/baseline.json --codec identity --eps 4 8 12
python scripts/run_protect.py --input data/images --out runs/codec --config configs/codec_eot.json

# Survival benchmark: protect -> real attacks -> retention metrics + plots (outputs in results/latest/)
python -m eval.run --synthetic 2 --protect protect:protect --encoders toy   # end-to-end smoke test
python -m eval.run --data data/images --protect protect:protect             # real run (+ random-noise baseline)
python -m eval.run --data data/images --protect protect:protect --diffusion-purifier --editor

# Ground truth: SD 1.5 img2img on originals vs. protected images (GPU recommended)
python scripts/edit_check.py --orig data/images --prot runs/codec/eps8 --out runs/codec/edits
```

Place test images in `data/images/` (see `data/images/README.txt`).

```bash
# Live Fake-Media Detector (full setup and model downloads: detect/README.md)
python -m detect                                              # local service on ws://127.0.0.1:8765/ws
python scripts/run_detect_file.py clip.mp4 --raw              # offline per-second timeline for a recorded clip
python scripts/stream_clip_to_detector.py clip.mp4            # stream a clip to the service like a live call
python -m pytest tests/test_detect.py -q                      # detector tests (stub models, no downloads)
# then load extension/ in chrome://extensions (Developer mode -> Load unpacked) and click it on a call tab
```

---

## 12. Known Limitations & Roadmap

### Current Limitations

- **Visibility vs. Strength Trade-Off:** The **Invisible** mode offers noticeably lower latent disruption than **Maximum**; whether it consistently breaks real SD `img2img` edits across diverse prompts is still under verification.
- **Codec Precision Tests:** `test_forward_matches_real_jpeg[30|50|75]`, `test_cuda_matches_cpu`, and `test_evaluate_structure` currently fail on PyTorch 2.14/2.15 (the differentiable JPEG differs from Pillow's real JPEG by up to ~23/255 on a few pixels, and CUDA vs. CPU outputs differ by up to 2/255). All other tests pass.
- **Toy Encoder Scope:** Toy encoder runs validate pipeline wiring only; use `vae`/`clip` encoders and `edit_check.py` for empirical protection claims.

### Roadmap (Full Dual-Defense Platform)

- **Tamper-Proof Provenance Stamp:** Embed an invisible cryptographic watermark alongside the adversarial perturbation to verify authentic creator media.
- **Voice & Video Shielding:** Extend EoT-based adversarial poisoning to 10-second voice clips (disrupting zero-shot voice cloners) and video frames.
- **Live Detector Hardening:** The MVP (`detect/`, `extension/`) alerts within ~2-3 s of a face swap in tests. Next: fine-tune both models on call-compressed audio/video, a stronger face detector than Haar, a faster first-stage voice model, and verify the cloned-voice branch end to end.

Further documentation: [protect/README.md](protect/README.md) | [eval/README.md](eval/README.md) | [detect/README.md](detect/README.md)
