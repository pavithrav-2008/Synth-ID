# Live detector (Scenario 2)

Flags cloned voices and swapped faces during browser video calls (Google Meet, Zoom web,
WhatsApp Web, Discord web). A Chrome extension streams the call tab to a **local** Python
service, which returns a verdict every second: an alert level, a per-second timeline, the
suspicious time ranges, and face outlines with a heatmap of the suspicious regions.

**Privacy:** the call is analysed on this machine and never recorded. Audio and frames live
only in RAM ring buffers and are dropped after scoring. The server binds to `127.0.0.1`,
access logging is off, and `tests/test_detect.py` fails if the detector writes any file.
The overlay keeps only numbers (scores, times, box coordinates), cleared when you close it.
"Export report" is opt-in and saves scores only.

```
Chrome tab ──tabCapture──► offscreen.js ──ws://127.0.0.1:8765/ws──► detect.server
  16 kHz PCM (250 ms chunks) + 640px JPEG frames @ 3 fps            │
                                                                    ▼
          Session.tick() every 1 s:  VAD → audio model  |  Haar faces → tracker → face model
                                     fusion (mean+max) → EMA → hysteresis → green/amber/red
                                                                    │ JSON event
  overlay.js ◄──────────────────────────────────────────────────────┘
  badge · timeline bars · "00:42–00:51" ranges · face outlines · occlusion heatmap
```

## 1. Install

```bash
pip install onnxruntime fastapi "uvicorn[standard]" "opencv-python-headless>=4.8,<5" pyyaml
# optional, for the ONNX unit tests: pip install onnx httpx pytest
```

Keep OpenCV on 4.x: OpenCV 5 no longer ships the face-detector file the service uses.

## 2. Get the models (run on your own machine)

**Voice: FTIMSDeepFake/deepfake-audio-detector, wav2vec2 ONNX (~1.3 GB)**

```bash
pip install -U huggingface_hub
huggingface-cli download FTIMSDeepFake/deepfake-audio-detector --include "w2v2/*" --local-dir models/audio
# -> models/audio/w2v2/w2v2.onnx (+ w2v2.onnx.data, keep both side by side)
```

Its weights are licensed for research and education only, not commercial use.

**Face: DFDC-winner EfficientNet-B7 (default) → `models/face/dfdc_b7.onnx` (~255 MB)**

aaronchong888/DeepFake-Detect publishes training scripts but no trained weights, so the default
is the winning model of Facebook's DeepFake Detection Challenge (selimsef/dfdc_deepfake_challenge,
MIT licence), converted to ONNX:

```bash
pip install torch timm onnx
mkdir -p models/face
curl -L -o models/face/b7.pt https://github.com/selimsef/dfdc_deepfake_challenge/releases/download/0.0.1/final_111_DeepFakeClassifier_tf_efficientnet_b7_ns_0_36
python scripts/export_dfdc_b7.py models/face/b7.pt models/face/dfdc_b7.onnx
```

`configs/detect.yaml` is already set for it (ImageNet normalisation, sigmoid output, 0.33 margin).
Any other ONNX face real/fake classifier works too: change `video.normalize`, `activation` and
`margin` to match how it was trained. The input size and NHWC/NCHW layout are read from the model.
Add `models/` to `.gitignore`.

## 3. Check the models offline first

```bash
python scripts/run_detect_file.py known_real.mp4 --raw
python scripts/run_detect_file.py known_fake.mp4 --raw
```

Real clips should score low and fake ones high. If they come out reversed, flip `fake_index`
(0 ↔ 1) for that model in `configs/detect.yaml`. This is the most important check: if the
models can't separate recorded clips, streaming won't help.

## 4. Run live

```bash
python -m detect            # ws://127.0.0.1:8765/ws, health at http://127.0.0.1:8765/health
```

1. In Chrome, open `chrome://extensions`, turn on Developer mode, then **Load unpacked** and select `extension/`.
2. Join a call in the browser and click the **Synth-ID Live Shield** toolbar icon. The panel appears top right.
3. Click the icon again to stop. The panel's × button clears everything.

## Tuning (`configs/detect.yaml`)

| Key | Effect |
|---|---|
| `fusion.red` / `fusion.amber` | Thresholds for the alert levels |
| `fusion.hold_ticks` | Seconds above a threshold before alerting (2 = alert by the 2nd second; a single spike is ignored) |
| `fusion.alpha` | Smoothing of the displayed score |
| `audio.fast_model`, `audio.gate` | Optional cheap first-stage model; only windows above `gate` reach the 1.3 GB model |
| `video.heatmap_threshold` | Faces above this get an occlusion heatmap (16 extra inferences) |

## Measured so far (2-core cloud CPU, face model only)

| Check | Result |
|---|---|
| 5 labelled DFDC sample clips (4 fake, 1 real), offline | 5/5 correct: fakes scored 0.98–0.99 and went red, real scored 0.01 and stayed green |
| Live stream of a 20 s clip that switches from real to fake at 0:10 | Green until the switch, **red at 0:12.4**, range marked 0:11.7 onward |
| Face detection / face scoring / 4×4 heatmap (default is now 3×3) | 14 ms / ~360 ms per face / ~8 s (now runs in the background) |
| Tick interval while live | 1.4–1.7 s on 2 cores (target 1 s; expect faster on a laptop) |

The sample clips come from the DFDC training set, which this model was trained on, so this
proves the pipeline works end to end, **not** how accurate it is on new fakes. Measure that
on clips you make yourself.

## Known limits

- Both models were trained on clean data (ASVspoof 2019; FaceForensics++/DFDC-style crops). Call
  compression lowers accuracy. Next step: fine-tune on clips re-encoded with `eval/codec.py`
  (Opus 16–24 kbps, low-bitrate H.264, 360p), then calibrate the scores.
- The wav2vec2 model is heavy. On CPU, one 3 s window can take a few hundred ms. If ticks fall
  behind, export the repo's fast mel model to ONNX and set `audio.fast_model`.
- The heatmap uses occlusion, not Grad-CAM, so it works with any ONNX model without gradients.
- Haar face detection misses turned and small faces (it skipped about half the frames in the
  live test). Swap in OpenCV's YuNet (`cv2.FaceDetectorYN`), MediaPipe or RetinaFace if needed.
- The B7 face model is heavy. If ticks lag, set `video.frames_per_tick: 1`.
- Desktop WhatsApp/Discord apps are not covered; use their web versions.
