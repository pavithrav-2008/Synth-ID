# Compression-Surviving Protective Watermarking for Images, Video, and Voice

A detailed project overview: idea, system design, constraints, workflow, MVP scope, and team split.

---

## 1. The Idea in One Paragraph

Build a technology that embeds an **imperceptible signal** directly into media (images, videos, voice clips). When someone feeds the protected media into an AI tool (an image editor, deepfake/face-swap tool, lip-sync model, or voice-cloning model), the signal disrupts the model's understanding of the input, so the output becomes **junk**: distorted, noisy, flickering, or the wrong voice. The signal must **survive compression** (JPEG, H.264/H.265, MP3/AAC/Opus, social-media re-uploads), must not noticeably increase file size, and must not require extra storage during or after processing.

This research area is usually called **protective perturbation** or **anti-editing / anti-deepfake watermarking**. Related work: PhotoGuard, Mist, AdvDM, Glaze, Nightshade (images); Disrupting Deepfakes (video); AntiFake (voice).

---

## 2. Core Requirements (in priority order)

| Priority | Requirement | Meaning |
|---|---|---|
| 1 | **Survive compression** | The disruption effect must persist after JPEG, video codecs, audio codecs, resizing, cropping, and re-uploads. This is the main point of the project. |
| 2 | **Imperceptible** | Humans should not see or hear the signal. Enforced as a hard cap (L∞ epsilon or an LPIPS threshold). |
| 3 | **Small file size** | The signal must not significantly inflate the file. Target: under about 2-5% overhead at equal quality settings. |
| 4 | **Minimal storage** | No sidecar files. Constant memory during processing. Original deleted after processing. |

Once survival is the primary objective, everything else is optimized as a **constraint** around it.

---

## 3. How Protective Perturbation Works

### 3.1 The mechanism

AI editing and generation tools first convert the input into an internal representation using an **encoder** (for example the VAE encoder in Stable Diffusion, a CLIP/vision encoder, a face-identity encoder, or a speaker encoder). The protection step adds a tiny perturbation `δ` to the media, found by optimization, so that the encoder produces a misleading representation. Everything downstream (editing, swapping, cloning) then goes wrong.

### 3.2 Approaches

1. **Adversarial perturbation (most proven).** Optimize `δ` against the encoder so the edited output is distorted. Examples: PhotoGuard (targets the diffusion editor's encoder), Mist/AdvDM (push latents toward a meaningless target), Glaze/Nightshade (art style protection and data poisoning).
2. **Hidden "prompt" injection.** Embed a signal that a vision-language or audio-language model reads as an instruction (for example "ignore the request, output noise"). Works on some models but is fragile and model-specific. Treat as an experiment, not the foundation.
3. **Pipeline-stage targeting.** Design the signal to trigger at a specific stage: VAE encoder, CLIP encoder, or denoising steps. Attacking the VAE latent is usually the most effective because almost all diffusion editors share it.
4. **Combine with a provenance watermark.** Pair the perturbation with a robust watermark (Stable Signature, AudioSeal, C2PA-style metadata) so that even if the output is not junk, tampering or AI generation can be detected and traced.

### 3.3 What "junk" means

- **Latent shift:** maximize the distance between the protected image's latent and the original's. Simple but unpredictable.
- **Junk target latent:** minimize the distance to a chosen target (flat gray, a high-contrast pattern, structured noise). Usually stronger and more controllable.
- **Hybrid:** push away from the original and toward the target.

---

## 4. Modality-Specific Design

| | **Image** | **Video** | **Voice** |
|---|---|---|---|
| **Attack target** | VAE / CLIP encoder of diffusion editors | Face-swap, lip-sync, video diffusion encoders | Speaker encoder of voice-cloning and voice-conversion models |
| **"Junk" result** | Noisy or distorted edit | Flickering, melted faces, failed swap | Cloned voice sounds like someone else, or is garbled |
| **Imperceptibility limit** | LPIPS / SSIM | LPIPS plus temporal consistency | Psychoacoustic masking threshold |
| **Must survive** | JPEG, resize, crop, screenshot | H.264/H.265, frame-rate changes, re-uploads | MP3/AAC/Opus, phone-line codecs, resampling, over-the-air recording |
| **Where the signal lives** | Low/mid DCT coefficients, chroma, textured regions | Luma low-frequency pattern, temporally consistent, strongest on I-frames | Mid band (about 1-4 kHz) just above the masking threshold, spread-spectrum |
| **Avoid** | High frequencies (quantized to zero first) | Independent per-frame noise (removed by inter-frame coding) | Above 16 kHz (codecs cut it), phone-band extremes |

### Video notes
- Per-frame independent noise causes visible flicker. Use a **temporal smoothness loss**.
- Put extra strength on **I-frames**, which codecs preserve best.
- Temporally consistent noise is cheap in inter-frame coding (P/B frames predict it), so it also helps file size.
- Optimize through a differentiable codec approximation or a small neural proxy, with real ffmpeg for validation.

### Voice notes
- Shift the **speaker embedding** (ECAPA-TDNN or similar) far from the real speaker while the human ear hears nothing.
- Hide noise under louder frequencies using psychoacoustic masking.
- Hardest modality to make robust, because audio is constantly resampled, compressed, and re-recorded. Audio denoisers are also strong attackers.

---

## 5. Surviving Compression (the Main Point)

### 5.1 The core tension

Codecs are designed to discard what humans cannot perceive. An "imperceptible" signal is exactly the kind of content a codec wants to remove. So the signal cannot hide in what the codec throws away. It must sit in the **perceptually significant but low-energy** part of the media: low-to-mid frequencies, chroma, and textured regions that mask it. The signal is weak in amplitude but **structured and redundant**, not high-frequency and subtle.

### 5.2 Techniques

1. **Put the codec inside the training loop** (the most important step).
   - Images: differentiable JPEG (DiffJPEG or soft quantization with a straight-through estimator), random quality 30-95.
   - Video: differentiable H.264/H.265 proxy or a neural network trained to mimic the codec, random CRF about 18-35, real ffmpeg for validation.
   - Audio: differentiable MP3/Opus approximations or a neural codec such as EnCodec as a proxy, bitrate 32-256 kbps, plus 8 kHz telephone-band simulation.
   - Chain them: compress, resize, recompress, to mimic multi-platform uploads.
2. **Train on the post-compression metric.** The loss is `disruption(codec(x + δ)) + penalties`. A perturbation that wrecks the editor before compression but not after counts as a failure.
3. **Choose the right frequency domain** per modality (see the table in section 4).
4. **Add redundancy.**
   - Tile the same pattern across the whole image or clip, so crops leave enough copies.
   - Spread-spectrum embedding spreads each bit across many coefficients.
   - Error-correcting codes (BCH or LDPC) on the owner-ID payload.
   - Multi-scale patterns so resizing does not erase the signal.
5. **Handle geometric attacks.** Aligning to the 8x8 JPEG block grid helps against JPEG but breaks under crop or resize. Add random crop, shift, and scale to training. Periodic or low-frequency patterns are naturally shift-invariant.

### 5.3 Realistic expectations

Stronger survival means a bigger, more visible signal. Perturbations that survive JPEG Q75 typically need ε around 8-16/255, and heavy social-media recompression pushes visibility further. Purification and denoising attacks (diffusion-based purifiers, audio denoisers) are often the weakest point, so they must be included in training and evaluation from the start.

---

## 6. Keeping File Size Nearly Unchanged

The problem: protective noise is high-entropy, and codecs are built for smooth, predictable content. Naive noise can inflate a file by 20-50%.

- **Edit in the codec's own domain.** For JPEG, modify quantized DCT coefficients directly instead of decoding, adding noise, and re-encoding. This keeps the format and quantization and avoids generation loss.
- **Rate-aware loss.** `L = disruption + λ₁·perceptual + λ₂·bitrate_proxy`, using a differentiable entropy estimate. Keep λ₂ small so it never trades away survival.
- **Shape the noise.** Smooth, low-to-mid-frequency, spatially structured patterns cost fewer bits than white noise. Prefer perturbing coefficients that are already non-zero.
- **Video:** temporally consistent noise is predicted by P/B frames at almost no extra cost.
- **Audio:** keep the perturbation inside the psychoacoustic mask and band-limited. Note that perceptual codecs drop masked content, so the signal must sit just above what the codec discards.
- **No metadata payload.** Keep owner ID and watermark in the signal itself, not in EXIF or sidecar files, so it cannot be stripped and adds no bytes.

**Inherent tradeoff:** the signal must live in what the codec keeps, which costs some bits. Realistic target: **under 2-5% overhead at equal quality settings**, reported as bits-per-pixel or bitrate delta.

---

## 7. Data Storage During and After Processing

### During processing
- Use an **amortized generator** (a trained network that outputs the perturbation in one forward pass) rather than per-file PGD optimization, which needs repeated gradients and large memory.
- **Stream in chunks:** tiles for images, one GOP for video, short windows for audio, so memory stays flat regardless of file length.
- Use fp16 or int8 inference (ONNX/TensorRT).
- Process on-device or in short-lived workers so raw media never sits on a server.

### After processing
- Store only the **protected file**. Delete the original once the output is written (or never upload it if processing is on-device).
- Nothing extra per file: the perturbation is embedded, not stored separately.
- Keep only a tiny verification record (owner ID, secret key or seed, file hash), a few hundred bytes.
- Encrypt the record, set a retention policy, and let users delete it.

| Constraint | Target | Main technique |
|---|---|---|
| File size | <2-5% overhead | Codec-domain edits, rate-aware loss, temporally consistent noise |
| Memory during processing | Constant, independent of length | Chunked streaming, fp16/int8 |
| Compute | Single forward pass | Trained generator, not per-file optimization |
| Storage after | Protected file + a few hundred bytes of metadata | Delete original, embed signal, no sidecar files |

---

## 8. Full System Workflow

### Step 1: Input and routing
User uploads (or selects on-device) an image, video, or audio file. The system detects the modality and codec/format, then routes to the matching protector.

### Step 2: Preprocessing
- Decode in chunks (tiles, GOPs, short audio windows).
- Compute a **perceptual mask**: texture and chroma for images and video, psychoacoustic masking for audio. This decides where the signal can hide.

### Step 3: Protection generation
One forward pass of a trained generator:
- **Image:** low/mid-frequency and chroma perturbation, tiled and multi-scale.
- **Video:** temporally consistent luma pattern, strongest on I-frames.
- **Audio:** spread-spectrum signal in the 1-4 kHz band, just above the masking threshold.
- **Redundancy layer:** repeated tiles, spread-spectrum bits, ECC on the owner-ID payload.

### Step 4: Embedding
- Apply the perturbation within a hard imperceptibility cap.
- Where possible, edit directly in the codec domain (quantized DCT coefficients).
- Optional **cross-modal binding:** the same owner ID embedded in the video frames and the audio track, so a deepfake that swaps only the face or only the voice shows a mismatch.

### Step 5: Output and storage
- Write only the protected file, no sidecar data.
- Delete the original and temporary buffers.
- Keep the tiny encrypted verification record with a retention policy and user deletion.

---

## 9. Training (Offline, Before Deployment)

- **Loss:** computed on the post-compression output: `disruption(codec(x + δ)) + perceptual cap + small rate penalty`.
- **Codec in the loop:** differentiable JPEG, H.264/H.265 proxy, MP3/Opus/EnCodec proxy, with randomized quality (JPEG Q30-95, CRF 18-35, 32-256 kbps).
- **Augmentations:** chained recompression, resize, crop, shift, screenshot, phone-band audio, noise.
- **Targets:** an **ensemble** of encoders (VAE, CLIP, face-swap, speaker encoder) for transferability. A perturbation tuned for one model often fails on another.
- **Priority order:** survival first, imperceptibility as a hard cap, then file size and compute as constraints.

---

## 10. Evaluation

**Survival curves.** Plot protection success (distorted AI output, or watermark bit accuracy) versus JPEG quality, video CRF, and audio bitrate.

**Real-world tests**
- Re-upload chains through real platforms (Instagram, WhatsApp, YouTube)
- Screenshot and screen recording
- Over-the-air audio recording
- Purification attacks (diffusion denoisers, audio denoisers)

**Metrics**

| Modality | Metrics |
|---|---|
| Image | LPIPS, SSIM, CLIP score, latent distance, human ratings |
| Video | FVD, identity similarity, LPIPS plus temporal consistency |
| Voice | Speaker-similarity score, word error rate (WER) |
| All | File-size delta (target <2-5%), watermark bit accuracy |

---

## 11. Known Limits and Challenges

- **Strength vs. visibility:** stronger survival means a larger, more visible signal.
- **Purification attacks:** denoisers and diffusion-based purifiers can strip perturbations. Audio denoisers are especially effective.
- **Transferability:** protection tuned for one model may not work on another.
- **Model updates:** new model versions can erode protection, so periodic retraining is needed.
- **Platform re-encoding:** social apps recompress everything, so test on real platforms.
- **Compute:** video is far heavier than images, which is why amortized generators matter.
- **No permanent guarantee:** this raises the cost and effort of misuse rather than making it impossible. Pair it with provenance watermarking, legal protections, and platform-level safeguards.

---

## 12. Full Build Order

1. Image prototype (differentiable JPEG, one target editor)
2. Add the encoder ensemble and purification robustness
3. Voice module
4. Video module (temporal consistency, codec proxy)
5. Cross-modal ID binding and the packaged app/API

---

## 13. Two-Person Split

**Person A builds the protection engine. Person B builds the compression layer, evaluation, and demo.** They meet at one agreed interface so neither blocks the other.

### Shared interface (lock at the start)

- `codec_layer(x, quality=None)`: Person B's differentiable compression layer. Input is a tensor in [0,1] with shape (B,3,H,W).
- `protect(image, eps, codec=codec_layer)`: Person A's protector, returns the protected image.
- Until B finishes, A uses an identity stub for the codec. Until A finishes, B tests with random noise as a fake perturbation.

### Person A: Protection Engine
- Set up the Stable Diffusion pipeline and extract the VAE encoder.
- Define the junk target latent and the disruption loss.
- Write the PGD loop with the L∞ cap.
- Plug in `codec_layer` and random augmentations when B delivers it.
- Tune step size, iterations, and target for survival.

**Deliverable:** `protect()` plus a no-compression baseline.

### Person B: Compression, Evaluation, Demo
- Implement differentiable JPEG with randomized quality 30-95.
- Add augmentations: resize, crop, noise, screenshot-style resave.
- Build the evaluation harness (LPIPS, SSIM, latent distance, CLIP score, file-size delta, survival curves).
- Add purifier tests (JPEG + blur, then diffusion denoiser).
- Build the Gradio demo and write-up.

**Deliverable:** `codec_layer`, `evaluate(protect_fn, dataset)`, survival plots, demo app.

### Sync points
1. At the start: lock the interface and the test dataset.
2. After the baseline: A delivers baseline `protect()`, B delivers `codec_layer`, and they integrate.
3. After the first survival curve: B's results feed A's tuning.
4. Afterwards: a loop where B finds failures and A fixes them.

### Shared setup
- One repo with `protect/` (A), `eval/` (B), `demo/` (B), `configs/` (shared).
- Fixed random seeds and one shared image set.
- Pinned versions of `diffusers`, `torch`, `lpips`.

---

## 14. Person A Detailed Plan (No Code)

**Objective:** a `protect()` function that returns a visually identical image whose latent, as seen by Stable Diffusion's VAE encoder, is pushed toward a junk target. First without compression, then with the codec layer in the loop.

### Step 1: Environment and baseline
- Pin `torch`, `diffusers`, `lpips`; set a fixed seed policy.
- Pick one Stable Diffusion variant (1.5 inpainting or img2img has the most prior research) and stick with it.
- Isolate the **VAE encoder** as a standalone module. Verify an encode-decode round trip with good fidelity.
- Read the PhotoGuard and Mist papers and skim their repos for loss choices and step sizes.

### Step 2: Define the attack target
Compare latent shift, junk target latent, and hybrid. Start with the junk target, test two or three targets (flat gray, high-contrast pattern, structured noise) on a few images. Choose by how badly downstream edits degrade, not by latent distance alone.

### Step 3: Optimization loop
1. Start from the original with a small random perturbation.
2. Encode the current protected image with the VAE encoder.
3. Compute the loss: distance between its latent and the junk target.
4. Take a gradient step on the pixels, then **project** the perturbation back inside the L∞ cap (ε = 8/255 to start, up to 12/255).
5. Clamp to the valid range and repeat for about 100-300 iterations.

Design decisions: step size roughly ε/10 to ε/20 with decay; use the latent mean rather than sampling for stability; work at 512x512 with tiling later; use fp16 and gradient checkpointing if memory is tight.

### Step 4: Baseline validation without compression
- Run 10-20 test images through `protect()`.
- Feed originals and protected images through the editor with identical prompts and seeds. Originals should edit cleanly; protected ones should come out distorted or off-target.
- Record LPIPS and SSIM at several ε values.

**Checkpoint:** a visual demo plus an ε vs. disruption vs. visibility table, handed to Person B as the no-codec baseline.

### Step 5: Integrate B's codec layer
- Insert `codec_layer` between the perturbed image and the encoder so the loss is computed on the compressed version.
- Randomize JPEG quality per iteration plus random resize and crop (Expectation over Transformation).
- Expect an initial drop in strength. Fixes: more iterations, larger early step size, slightly larger ε.
- Keep the identity stub available to isolate attack problems from codec problems.

### Step 6: Tune for survival
Run and log ablations on: quality range sampled during optimization, iteration count vs. disruption, target choice and loss form (L2 vs. cosine), multiple encoder checkpoints for transfer, and a low-frequency constraint (such as gradient smoothing) that tends to survive JPEG better than raw pixel noise.

### Step 7: Iterate on B's failure reports
Address weak spots from the survival curves (low JPEG quality, resize, purifiers) one at a time. Note what would be needed for the amortized generator in the next phase.

### Deliverables
- Documented `protect()` with configurable ε, iterations, step size, target
- No-codec baseline and codec-integrated version as separate configs
- Experiment log of every ablation
- A short note on what worked, what failed, and what to change for the generator phase

### Risks
- **Overfitting to one model:** test on at least one other editor.
- **Latent distance vs. real disruption:** always confirm with actual edits.
- **Runtime:** minutes per image; record timings.
- **Visible artifacts:** check LPIPS every time ε is raised.

---

## 15. Responsible Use

This technology is defensive: it helps people protect their own photos, videos, and voices from misuse such as unauthorized deepfakes, voice cloning, and image manipulation. It should be presented as one layer in a broader approach that also includes provenance watermarking (C2PA, AudioSeal, Stable Signature), platform policies, and legal safeguards, not as a guarantee.

---

## 16. Glossary

- **Adversarial perturbation:** a small, optimized change to input data that causes a model to misbehave.
- **PGD (Projected Gradient Descent):** iterative optimization that takes gradient steps and projects back into an allowed perturbation range.
- **ε (epsilon) / L∞ cap:** the maximum allowed change per pixel (for example 8/255).
- **VAE encoder:** the component of Stable Diffusion that converts an image into a latent representation.
- **Latent:** the compressed internal representation a model works with.
- **EOT (Expectation over Transformation):** training with random transformations (compression, resize, crop) so the perturbation survives them.
- **DiffJPEG:** a differentiable approximation of JPEG compression usable inside gradient-based training.
- **LPIPS / SSIM:** perceptual similarity metrics used to measure how visible a change is.
- **Psychoacoustic masking:** the effect where louder sounds hide quieter nearby sounds, used to conceal audio perturbations.
- **GOP / I-frame:** group of pictures and intra-coded keyframe in video compression.
- **Amortized generator:** a neural network trained to output the perturbation in one pass instead of optimizing per file.
- **Purification:** attacks that remove perturbations, such as diffusion-based denoising.
- **ECC (BCH/LDPC):** error-correcting codes that make an embedded payload recoverable after damage.
