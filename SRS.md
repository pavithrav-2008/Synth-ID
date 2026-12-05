# Software Requirements Specification (SRS)

## 1. System Architecture & Data Pipeline
The system operates as a five-stage streaming pipeline:

1. **Input & Routing:** Inspects media headers/streams to identify modality (`image`, `video`, `audio`) and native codec parameters.
2. **Chunked Preprocessing & Perceptual Masking:**
   * Splits media into memory-bounded chunks: spatial tiles for images, single Group of Pictures (GOP) units for video, and short time windows for audio.
   * Computes perceptual masks (spatial texture/chroma sensitivity for visual media; frequency masking curves for audio) to localize perturbation energy.
3. **Perturbation Generation:**
   * *Prototype Mode:* Iterative Projected Gradient Descent (PGD) optimization (100–300 iterations, step size $\varepsilon/10$ to $\varepsilon/20$ with decay) minimizing distance between encoded latents and a preselected junk target latent.
   * *Production Mode:* Single-forward-pass amortized neural generator quantized to fp16/int8 (ONNX/TensorRT).
4. **Codec-Domain Embedding:**
   * Applies perturbations within strict perceptual bounds, modifying quantized DCT coefficients directly where supported (e.g., JPEG) to eliminate re-encoding generation loss and bit inflation.
5. **Cleanup & Verification Persistence:**
   * Writes the standalone protected file, purges original inputs and memory buffers, and writes an encrypted metadata record (~hundreds of bytes) containing `{owner_id, seed_or_key, file_hash}`.

---

## 2. Core Interfaces & Module Specifications
To decouple protection engine development from compression/evaluation tooling, modules adhere to locked tensor interfaces:

### 2.1 Differentiable Codec Proxy (`codec_layer`)
* **Signature:** `codec_layer(x: Tensor, quality: Optional[float] = None) -> Tensor`
* **Input/Output:** Normalized media tensor in $[0, 1]$ (e.g., shape `(B, 3, H, W)` for images).
* **Behavior:** Simulates lossy compression inside the gradient graph using DiffJPEG / straight-through quantization (Q30–95), differentiable H.264/H.265 proxies (CRF 18–35), or EnCodec/MP3/Opus approximations (32–256 kbps + 8 kHz narrowband filtering), chained with Expectation over Transformation (EoT) geometric augmentations (random crop, resize, shift, noise).

### 2.2 Protection Function (`protect`)
* **Signature:** `protect(media: Tensor, eps: float, codec: Callable = codec_layer) -> Tensor`
* **Behavior:** Computes perturbation $\delta$ under $L_\infty$ projection $\|\delta\|_\infty \le \varepsilon$, clamps output to valid dynamic range, and supports an identity codec stub for baseline isolation.

### 2.3 Evaluation Harness (`evaluate`)
* **Signature:** `evaluate(protect_fn: Callable, dataset: Dataset) -> Dict[str, Any]`
* **Behavior:** Executes real-world codec validation (e.g., `ffmpeg`), purifier stress tests (Gaussian blur, diffusion denoisers, audio denoisers), and target AI inference (Stable Diffusion inpainting/img2img, face-swap, speaker verification).

---

## 3. Training & Optimization Specifications
* **Composite Loss Function:**
  $$\mathcal{L} = \mathcal{L}_{\text{disruption}}(\text{codec}(x + \delta)) + \lambda_1 \mathcal{L}_{\text{perceptual}}(x, x + \delta) + \lambda_2 \mathcal{L}_{\text{rate}}(x + \delta)$$
  where $\lambda_2$ is weighted conservatively so bitrate control never compromises compression survival.
* **Disruption Objective:** Hybrid or junk-target latent loss ($L_2$ or cosine distance pushing VAE/CLIP/face/speaker encoder embeddings away from original representations and toward a high-contrast, flat-gray, or structured-noise target).
* **Temporal & Spectral Constraints:**
  * *Video:* Temporal smoothness loss across consecutive frames plus boosted perturbation weighting on I-frames.
  * *Image/Video:* Low-frequency gradient smoothing and shift-invariant periodic tiling to resist $8 \times 8$ DCT grid misalignment under cropping.

---

## 4. Verification & Acceptance Criteria

| Modality | Quality / Imperceptibility Gate | Robustness / Disruption Gate | Efficiency Gate |
|---|---|---|---|
| **Image** | LPIPS & SSIM within target bounds at $\varepsilon \in [8/255, 12/255]$ | Distorted diffusion edits, high latent distance, degraded CLIP score across JPEG Q30–95 + crops/resizes | File size delta $< 2\text{--}5\%$; constant tile memory |
| **Video** | LPIPS + temporal consistency (no visible frame-to-frame flicker) | Failed face-swap/lip-sync, low identity similarity, degraded FVD across H.264/H.265 CRF 18–35 | File size delta $< 2\text{--}5\%$; single-GOP streaming memory |
| **Voice** | Perturbation confined to 1–4 kHz just above psychoacoustic masking threshold | Low speaker-similarity score (ECAPA-TDNN) and high WER on cloned speech across 32–256 kbps & 8 kHz phone band | File size delta $< 2\text{--}5\%$; windowed streaming memory |
| **All** | Human perceptual blind test pass | ECC payload bit-accuracy survival across platform re-upload chains & purifiers | Zero sidecar files; original purged post-write |