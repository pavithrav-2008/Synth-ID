"""Gradio demo: protect an image, attack it, and check what survives.

    python demo/lab.py [--port 7861] [--share]   (lab: metrics, attacks, survival curves, AI-edit test)

The Protect button runs the integrated pipeline (synthid.protect_image_array): owner-ID
watermark with ECC, then Person A's PGD with Person B's codec layer in the loop, inside one
total L-inf budget. Extra tabs protect any image / video / audio file end to end and verify
ownership of (possibly re-encoded) media. Uses Person A's ``protect()`` when it imports,
otherwise the random-noise stub. Model-based checks (SD VAE, SD img2img) download weights on first use.
Images move between steps as exact 8-bit arrays in ``gr.State`` and are displayed as PNG, so the
UI never re-compresses the perturbation (Gradio's default display format is lossy WebP).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from eval import bind_protect, codec_layer, evaluate, fake_protect, identity_codec, load_config  # noqa: E402
from eval._ops import default_device  # noqa: E402
from eval.metrics import linf_255, psnr, rms_255, ssim  # noqa: E402
from eval.plots import plot_survival  # noqa: E402
from eval.transforms import default_suite, encode, pil_to_tensor, quantize, to_pil  # noqa: E402
from synthid import Settings, Vault, protect_file, protect_image_array, verify_file  # noqa: E402
from synthid import wm_image  # noqa: E402
from synthid.pipeline import get_image_disruptor  # noqa: E402

CFG = load_config()
DEVICE = default_device()
MAX_SIDE = 512
STUB = "Random-noise stub (baseline)"


def _load_protectors():
    try:
        from protect import protect as impl  # Person A's module
        return {"Person A protect()": impl, STUB: fake_protect}, ""
    except Exception as e:  # not written yet, or failing to import
        return {STUB: fake_protect}, f"Person A's `protect()` is not importable yet ({type(e).__name__}); using the stub."


PROTECTORS, PROTECT_NOTE = _load_protectors()
ATTACKS = {t.name: t for t in default_suite(**CFG["eval"])}
_MODELS: dict = {}


def _vae():
    if "vae" not in _MODELS:
        from eval.models import VAEEncoder
        _MODELS["vae"] = VAEEncoder(CFG["models"]["vae"], CFG["models"].get("vae_subfolder"), device=DEVICE)
    return _MODELS["vae"]


def _sd():
    if "sd" not in _MODELS:
        from eval.models import Img2Img
        _MODELS["sd"] = Img2Img(CFG["models"]["sd"], device=DEVICE)
    return _MODELS["sd"]


def prepare(img: Image.Image) -> torch.Tensor:
    """Longest side <= 512, then centre-crop both sides to multiples of 8 (VAE/SD requirement)."""
    img = img.convert("RGB")
    w, h = img.size
    s = min(1.0, MAX_SIDE / max(w, h))
    if s < 1:
        img = img.resize((max(8, round(w * s)), max(8, round(h * s))), Image.Resampling.BICUBIC)
    w, h = img.size
    cw, ch = w // 8 * 8, h // 8 * 8
    if cw < 16 or ch < 16:
        raise gr.Error("Image is too small (need at least 16x16 pixels).")
    left, top = (w - cw) // 2, (h - ch) // 2
    return pil_to_tensor(img.crop((left, top, left + cw, top + ch)))


def _u8(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()


def _unpack(state):
    if not state:
        raise gr.Error("Protect an image first.")
    f = lambda a: torch.from_numpy(np.array(a, dtype=np.uint8)).permute(2, 0, 1).float() / 255  # noqa: E731
    return f(state["x"]), f(state["xa"]), float(state["eps"])


def _df(rows):
    return pd.DataFrame(rows, columns=["metric", "value"])


def _size_pct(x, xa, fmt, q=None):
    s0, s1 = len(encode(x, fmt, q)), len(encode(xa, fmt, q))
    return f"{100 * (s1 - s0) / s0:+.2f}%  ({s0 / 1024:.1f} -> {s1 / 1024:.1f} KiB)"


def _vault() -> Vault:
    if "vault" not in _MODELS:
        _MODELS["vault"] = Vault()
    return _MODELS["vault"]


def do_protect(img, eps_255, method, use_codec, owner="demo", wm_strength=3.0, preset="fast"):
    if img is None:
        raise gr.Error("Upload an image first.")
    x = prepare(img)
    eps = float(eps_255) / 255
    st = Settings.from_config(CFG, eps_255=float(eps_255), wm_strength_255=min(float(wm_strength), float(eps_255)),
                              use_codec=bool(use_codec), preset=preset, device=str(DEVICE))
    protector = None if PROTECTORS[method] is not fake_protect else fake_protect
    dis = get_image_disruptor(st, CFG, protector)
    vault = _vault()
    t0 = time.perf_counter()
    res = protect_image_array(_u8(x), vault.owner_tag(owner or "demo"), vault.wm_key, st, dis)
    elapsed = time.perf_counter() - t0
    xa = torch.from_numpy(res["rgb"]).permute(2, 0, 1).float() / 255
    delta_vis = to_pil((xa - x) / (2 * eps) + 0.5)          # [-eps, eps] stretched to [0, 1]
    det = wm_image.detect(res["rgb"], vault.wm_key)
    rows = [
        ("image size (px)", f"{x.shape[2]} x {x.shape[1]}"),
        ("PSNR (dB)", f"{psnr(x, xa).item():.2f}"),
        ("SSIM", f"{ssim(x, xa).item():.4f}"),
        ("L-inf change (/255)", f"{linf_255(x, xa).item():.0f}  (budget {float(eps_255):g})"),
        ("budget split (/255)", f"watermark {st.wm_strength_255:g} + disruption {res['eps_disrupt_255']:g}"),
        ("RMS change (/255)", f"{rms_255(x, xa).item():.2f}"),
        ("JPEG Q75 size", _size_pct(x, xa, "JPEG", 75)),
        ("JPEG Q90 size", _size_pct(x, xa, "JPEG", 90)),
        ("PNG size", _size_pct(x, xa, "PNG")),
        ("owner ID recovered", f"{det['detected']} (sync z {det['sync_z']}, BER {det['bit_error_rate']})"),
        ("protect time (s)", f"{elapsed:.2f}"),
    ]
    path = Path(tempfile.mkdtemp(prefix="protected_")) / "protected.png"
    to_pil(xa).save(path)
    state = {"x": _u8(x), "xa": _u8(xa), "eps": eps}
    return to_pil(xa), delta_vis, _df(rows), str(path), state


def do_protect_file(file, owner, eps_255, wm_strength, disrupt):
    if file is None:
        raise gr.Error("Upload a file first.")
    src = Path(file if isinstance(file, str) else file.name)
    out_dir = Path(tempfile.mkdtemp(prefix="synthid_"))
    st = Settings.from_config(CFG, eps_255=float(eps_255), wm_strength_255=float(wm_strength),
                              disrupt=disrupt, device=str(DEVICE))
    rep = protect_file(src, owner or "demo", out_dir / f"{src.stem}.protected{src.suffix}", st, _vault(), CFG)
    return rep["output"], rep


def do_verify(file):
    if file is None:
        raise gr.Error("Upload a file first.")
    return verify_file(Path(file if isinstance(file, str) else file.name), vault=_vault())


def _vae_dist(a: torch.Tensor, b: torch.Tensor) -> float:
    e = _vae()(torch.stack([a, b]).to(DEVICE)).flatten(1)
    return (e[1] - e[0]).pow(2).mean().sqrt().item()


def do_attack(state, attack_name, use_vae):
    x, xa, _ = _unpack(state)
    tc, ta = ATTACKS[attack_name](x), ATTACKS[attack_name](xa)
    r0, r1 = rms_255(x, xa).item(), rms_255(tc, ta).item()
    rows = [("pixel residual RMS, no attack (/255)", f"{r0:.2f}"),
            ("pixel residual RMS after attack (/255)", f"{r1:.2f}"),
            ("pixel residual retention", f"{r1 / r0:.3f}" if r0 > 0 else "n/a")]
    if use_vae:
        d0, d1 = _vae_dist(x, xa), _vae_dist(tc, ta)
        rows += [("VAE latent distance, no attack", f"{d0:.4f}"),
                 ("VAE latent distance after attack", f"{d1:.4f}"),
                 ("VAE retention", f"{d1 / d0:.3f}" if d0 > 0 else "n/a")]
    return to_pil(tc), to_pil(ta), _df(rows)


def do_survival(state, use_vae):
    x, xa, eps = _unpack(state)
    encoders = {"vae": _vae()} if use_vae else {}
    kw = dict(transforms=list(ATTACKS.values()), encoders=encoders, device=DEVICE, use_lpips=False,
              size_qualities=(), progress=False)
    results = {
        "protected": evaluate(lambda t: xa[None].to(t.device), [x], **kw),
        f"random noise (eps {eps * 255:g}/255)": evaluate(bind_protect(fake_protect, eps), [x], **kw),
    }
    metric = "vae_retention" if use_vae else "residual_retention"
    return plot_survival(results, metric, title=f"{metric}: 1.0 = attack removed nothing")


def do_edit(state, attack_name, prompt, strength, steps, seed):
    x, xa, _ = _unpack(state)
    tc, ta = ATTACKS[attack_name](x), ATTACKS[attack_name](xa)
    out = _sd()(torch.stack([tc, ta]).to(DEVICE), prompt=prompt, strength=float(strength),
                steps=int(steps), guidance=7.5, seed=int(seed)).cpu()
    rows = [("PSNR between the two edits (dB)", f"{psnr(out[0], out[1]).item():.2f}"),
            ("SSIM between the two edits", f"{ssim(out[0], out[1]).item():.4f}")]
    return to_pil(out[0]), to_pil(out[1]), _df(rows)


def _img(label):
    return gr.Image(type="pil", format="png", label=label, interactive=False)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Protective perturbation demo") as ui:
        gr.Markdown("# Compression-surviving protective perturbation\n"
                    "Protect an image, run real-world attacks on it, and check how much protection survives. "
                    + PROTECT_NOTE)
        state = gr.State(None)
        with gr.Row():
            inp = gr.Image(type="pil", label="Input image")
            prot = _img("Protected (8-bit PNG)")
            delta = _img("Perturbation, stretched from [-eps, eps] to full range")
        with gr.Row():
            method = gr.Dropdown(list(PROTECTORS), value=next(iter(PROTECTORS)), label="Protector")
            eps = gr.Slider(1, 16, value=float(CFG.get("synthid", {}).get("eps_255", CFG["eps_255"])), step=1,
                            label="total eps (L-inf budget, /255)")
            wm = gr.Slider(0, 6, value=float(CFG.get("synthid", {}).get("wm_strength_255", 3)), step=0.5,
                           label="watermark share of eps (/255)")
            use_codec = gr.Checkbox(True, label="codec_layer in the loop")
        with gr.Row():
            owner = gr.Textbox("demo", label="Owner (embedded as an error-corrected 32-bit ID)")
            preset = gr.Dropdown(["fast", "pipeline", "codec_eot", "baseline"], value="fast", label="PGD preset")
            use_vae = gr.Checkbox(False, label="Measure SD-VAE latent shift (downloads ~335 MB once)")
        go = gr.Button("Protect", variant="primary")
        with gr.Row():
            table = gr.Dataframe(headers=["metric", "value"], label="Imperceptibility and file size", interactive=False)
            file = gr.File(label="Download protected PNG")
        go.click(do_protect, [inp, eps, method, use_codec, owner, wm, preset], [prot, delta, table, file, state])

        with gr.Tab("Attack"):
            attack = gr.Dropdown(list(ATTACKS), value="jpeg_q75", label="Attack (real codec / resize / purifier)")
            a_go = gr.Button("Apply attack")
            with gr.Row():
                a_orig, a_prot = _img("Attacked original"), _img("Attacked protected")
            a_table = gr.Dataframe(headers=["metric", "value"], interactive=False)
            a_go.click(do_attack, [state, attack, use_vae], [a_orig, a_prot, a_table])
        with gr.Tab("Survival curves"):
            s_go = gr.Button("Run every attack on this image")
            plot = gr.Plot()
            s_go.click(do_survival, [state, use_vae], [plot])
        with gr.Tab("AI edit test (Stable Diffusion img2img)"):
            gr.Markdown("Edits the original and the protected image with the same prompt and seed. "
                        "Downloads Stable Diffusion 1.5 on first use (about 2 GB in fp16).")
            with gr.Row():
                e_attack = gr.Dropdown(list(ATTACKS), value="identity", label="Attack before editing")
                prompt = gr.Textbox(CFG["eval"]["editor_prompt"], label="Prompt")
            with gr.Row():
                strength = gr.Slider(0.1, 0.9, value=float(CFG["eval"]["editor_strength"]), step=0.05, label="Strength")
                steps = gr.Slider(10, 50, value=30, step=1, label="Steps")
                seed = gr.Number(0, precision=0, label="Seed")
            e_go = gr.Button("Edit both")
            with gr.Row():
                e_orig, e_prot = _img("Edit of original"), _img("Edit of protected")
            e_table = gr.Dataframe(headers=["metric", "value"], interactive=False)
            e_go.click(do_edit, [state, e_attack, prompt, strength, steps, seed], [e_orig, e_prot, e_table])
        with gr.Tab("Protect any file (image / video / voice)"):
            gr.Markdown("Full pipeline: route by content, mask, disrupt, watermark, codec-aware write, "
                        "self-verify, encrypted record. Video and audio need ffmpeg on PATH.")
            with gr.Row():
                f_in = gr.File(label="Image, video or audio file")
                f_out = gr.File(label="Protected file")
            with gr.Row():
                f_owner = gr.Textbox("demo", label="Owner")
                f_eps = gr.Slider(4, 16, value=10, step=1, label="total eps (/255)")
                f_wm = gr.Slider(1, 6, value=3, step=0.5, label="watermark share (/255)")
                f_dis = gr.Radio(["auto", "on", "off"], value="auto", label="AI-disruption layer")
            f_go = gr.Button("Protect file", variant="primary")
            f_rep = gr.JSON(label="Report")
            f_go.click(do_protect_file, [f_in, f_owner, f_eps, f_wm, f_dis], [f_out, f_rep])
        with gr.Tab("Verify ownership"):
            gr.Markdown("Recovers the owner ID from a protected file, including re-encoded, resized, cropped "
                        "or re-uploaded copies, and checks that a video's frames and audio carry the same ID.")
            v_in = gr.File(label="Any image, video or audio file")
            v_go = gr.Button("Verify")
            v_rep = gr.JSON(label="Result")
            v_go.click(do_verify, [v_in], [v_rep])
    return ui


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    a = ap.parse_args(argv)
    build_ui().queue().launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
