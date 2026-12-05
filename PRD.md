# Product Requirements Document (PRD)

## 1. Product Overview
* **Product Name:** Compression-Surviving Protective Watermarking System
* **Core Objective:** Embed an imperceptible defensive perturbation directly into images, videos, and voice clips so that unauthorized generative AI editing, deepfake/face-swap, lip-sync, or voice-cloning tools produce degraded, unusable ("junk") outputs—even after the media undergoes lossy compression and social-media re-uploads.
* **Strategic Priority Order:**
  1. **Compression Survival:** Disruption must persist after JPEG, H.264/H.265, MP3/AAC/Opus, resizing, cropping, and platform re-encoding.
  2. **Imperceptibility:** No visible or audible degradation to human perception.
  3. **Minimal File Size Overhead:** Under 2–5% file size increase at equivalent quality settings.
  4. **Zero Sidecar / Minimal Storage:** Self-contained perturbation inside the media stream, constant processing memory, and automatic deletion of originals post-processing.

---

## 2. Target Users & Use Cases
* **Individual Creators & Public Figures:** Protect personal photos, videos, and voice recordings against non-consensual deepfakes, face-swapping, and voice cloning before sharing on social platforms.
* **Visual Artists & Media Publishers:** Prevent unauthorized AI style mimicry, inpainting, and image manipulation while keeping file sizes compatible with web delivery.
* **Platform & Enterprise Trust Teams:** Integrate defensive media protection alongside provenance standards (e.g., C2PA, AudioSeal, Stable Signature) to raise the computational cost of malicious media synthesis.

---

## 3. Functional Requirements

| ID | Feature / Capability | Description | Priority |
|---|---|---|---|
| **FR-1** | **Modality Detection & Routing** | Automatically detect input media type (image, video, audio) and container/codec format, routing to the corresponding protection pipeline. | P0 |
| **FR-2** | **Image Protection Engine** | Embed multi-scale, tiled perturbations targeting diffusion VAE and CLIP encoders in low/mid DCT frequencies and chroma channels. | P0 |
| **FR-3** | **Video Protection Engine** | Embed temporally consistent luma perturbations with higher weighting on I-frames to disrupt face-swap, lip-sync, and video diffusion models without flicker. | P1 |
| **FR-4** | **Voice Protection Engine** | Embed spread-spectrum perturbations in the 1–4 kHz band just above psychoacoustic masking thresholds to shift speaker embeddings (e.g., ECAPA-TDNN). | P1 |
| **FR-5** | **Payload Redundancy & ECC** | Encode owner ID via spread-spectrum embedding and error-correcting codes (BCH/LDPC) across spatial tiles/temporal windows to survive crops and rescaling. | P1 |
| **FR-6** | **Cross-Modal ID Binding** | Embed matching owner IDs across video frames and audio tracks so single-modality swaps (face-only or voice-only deepfakes) trigger mismatch detection. | P2 |
| **FR-7** | **Verification Record Management** | Store an encrypted, sub-kilobyte verification record (owner ID, key/seed, file hash) with configurable retention policies and user-initiated deletion. | P1 |
| **FR-8** | **Evaluation & Demo Harness** | Provide a batch benchmarking suite and interactive demo interface (Gradio) to test protection survival across compression levels and purifier attacks. | P0 |

---

## 4. Non-Functional Requirements
* **Perceptual Quality:** Image/video perturbations bounded by hard $L_\infty$ caps ($\varepsilon \approx 8/255$ to $12/255$) and LPIPS/SSIM thresholds; audio bounded by psychoacoustic masking thresholds.
* **Storage & Privacy:** No sidecar files; raw source files and temporary buffers deleted immediately after protected output generation; support for on-device or ephemeral worker execution.
* **Latency & Memory:** Production inference via single-forward-pass amortized generators (fp16/int8 ONNX/TensorRT) using chunked streaming (tiles, single GOPs, short audio windows) for constant memory usage.

---

## 5. Success Metrics & Milestones
* **Build Roadmap:**
  1. **Phase 1:** Image prototype with differentiable JPEG and single target diffusion editor.
  2. **Phase 2:** Multi-encoder ensemble and purifier robustness.
  3. **Phase 3:** Voice protection module.
  4. **Phase 4:** Video protection module with temporal consistency and codec proxy.
  5. **Phase 5:** Cross-modal ID binding and packaged API/application.
* **Key Performance Indicators (KPIs):**
  * **File Size Delta:** Under 2–5% overhead (bits-per-pixel or bitrate delta).
  * **Survival Curves:** High AI output degradation (measured via latent distance, CLIP score, identity similarity, WER) across JPEG Q30–95, video CRF 18–35, audio 32–256 kbps, and social-platform re-upload chains.
  * **Watermark Recovery:** High bit accuracy after cropping, resizing, and recompression.

---

## 6. Risks, Constraints & Responsible Use
* **Technical Tradeoffs:** Higher compression survival requires larger perturbation amplitudes, approaching perceptual visibility limits. Purification attacks (diffusion denoisers, audio denoisers) and unseen model architectures can erode effectiveness.
* **Responsible Use Positioning:** The system is a defensive friction layer, not an absolute cryptographic guarantee, and must be paired with provenance watermarking (C2PA), platform policies, and legal safeguards.