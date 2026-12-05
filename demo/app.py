"""Synth-ID Protect: protect a photo or video, or check who owns a file.

    python demo/app.py [--port 7860] [--share] [--preset fast|pipeline]

Photo and Video tabs run the full pipeline (synthid.protect_file): owner-ID watermark + AI
disruption; video also carries the owner ID in its audio track. The Verify tab reads the owner
back from any photo, video or audio file (synthid.verify_file). ``--preset`` picks the photo PGD
preset (default ``fast``); video uses ``synthid.video_pgd_preset`` from configs/default.yaml.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

from synthid import Settings, Vault, protect_file, verify_file  # noqa: E402
from synthid.config import load  # noqa: E402
from synthid.router import detect_modality  # noqa: E402

CFG = load()
STATE = {"preset": "fast"}
_VAULT = {}
KINDS = {"image": "photo", "video": "video", "audio": "audio file"}


def _vault() -> Vault:
    if "v" not in _VAULT:
        _VAULT["v"] = Vault()
    return _VAULT["v"]


def _modality(path) -> str | None:
    try:
        return detect_modality(path)[0]
    except Exception:
        return None


def _elapsed(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{int(s // 60)}m {int(s % 60):02d}s"


def _run(path, owner, expected: str, progress) -> tuple[str, str]:
    """Protect one file of the ``expected`` modality; returns (output path, status line)."""
    if not path:
        raise gr.Error(f"Add a {KINDS[expected]} first.")
    src = Path(path)
    got = _modality(src)
    if got != expected:
        hint = f" — use the {KINDS[got].split()[0].title()} tab" if got in ("image", "video") else ""
        raise gr.Error(f"That isn't a supported {KINDS[expected]}{hint}.")

    st = Settings.from_config(CFG, preset=STATE["preset"])
    progress(0, desc="Starting…")
    work = Path(tempfile.mkdtemp(prefix="synthid_")) / src.name     # output keeps the user's file name
    shutil.copy(src, work)
    t0 = time.time()
    try:
        rep = protect_file(work, (owner or "").strip() or "Synth-ID user", settings=st, vault=_vault(),
                           cfg=CFG, progress=lambda f, text: progress(f, desc=text))
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"Protection failed: {type(e).__name__}: {e}")
    finally:
        work.unlink(missing_ok=True)

    sv = rep.get("self_verify") or {}
    if not sv.get("detected"):
        status = "⚠ Protected, but the owner ID did not verify"
    elif expected == "video" and sv.get("binding") == "match":
        status = "✓ Protected · owner ID in frames + audio"
    else:
        status = "✓ Protected · owner ID verified"
    return rep["output"], f"{status} · {_elapsed(time.time() - t0)}"


def protect_photo(path, owner, progress=gr.Progress()):
    return _run(path, owner, "image", progress)


def protect_video(path, owner, progress=gr.Progress()):
    return _run(path, owner, "video", progress)


def verify(path) -> str:
    if not path:
        raise gr.Error("Add a file to check.")
    if _modality(path) is None:
        raise gr.Error("That isn't a photo, video or audio file.")
    try:
        r = verify_file(path, vault=_vault())
    except Exception as e:
        raise gr.Error(f"Check failed: {type(e).__name__}: {e}")
    if not r.get("detected"):
        return "No Synth-ID mark found."
    owners = ", ".join(r.get("owners") or []) or "unknown owner (not in this vault)"
    line = f"✓ Owner: **{owners}**"
    binding = r.get("binding") or ""
    if binding == "match":
        line += " · frames + audio match"
    elif binding and binding != "no audio track":
        line += f" · ⚠ {binding}"
    if r.get("scheme") == "browser-demo":
        line += " · browser demo key (not proof of ownership)"
    return line


def _protect_tab(kind: str, fn):
    big = dict(height=440)
    with gr.Row(equal_height=True):
        if kind == "image":
            inp = gr.Image(label="Original", type="filepath", image_mode=None, sources=["upload", "clipboard"], **big)
            out = gr.Image(label="Protected", type="filepath", interactive=False,
                           buttons=["download", "fullscreen"], **big)
        else:
            inp = gr.Video(label="Original", sources=["upload"], format=None, **big)
            out = gr.Video(label="Protected", format=None, interactive=False, buttons=["download"], **big)
    with gr.Row():
        owner = gr.Textbox(show_label=False, placeholder="Owner name (optional)", scale=3, container=False)
        go = gr.Button("Protect", variant="primary", scale=1)
    status = gr.Markdown()
    go.click(fn, [inp, owner], [out, status])
    inp.clear(lambda: (None, ""), None, [out, status])


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Synth-ID Protect") as ui:
        gr.Markdown("## Synth-ID Protect")
        with gr.Tabs():
            with gr.Tab("Photo"):
                _protect_tab("image", protect_photo)
            with gr.Tab("Video"):
                _protect_tab("video", protect_video)
            with gr.Tab("Verify"):
                with gr.Row():
                    f = gr.File(label="Photo, video or audio", file_types=["image", "video", "audio"], scale=3)
                    with gr.Column(scale=1):
                        go = gr.Button("Check owner", variant="primary")
                        result = gr.Markdown()
                go.click(verify, f, result)
                f.clear(lambda: "", None, result)
    return ui


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--preset", default="fast", help="photo PGD preset: configs/protect/<preset>.json (default: fast)")
    a = ap.parse_args(argv)
    STATE["preset"] = a.preset
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name=a.host, server_port=a.port, share=a.share, show_error=True)


if __name__ == "__main__":
    main()
