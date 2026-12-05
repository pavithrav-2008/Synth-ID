import json
import math

import pytest
import torch

from eval import bind_protect, default_suite, evaluate, fake_protect
from eval.data import ImageFolder, SyntheticImages
from eval.metrics import psnr, ssim
from eval.models import ToyEncoder
from eval.plots import available_metrics, plot_attacks, plot_survival
from eval.transforms import to_pil

EPS = 8 / 255


def test_metrics_basics():
    x = torch.rand(3, 32, 32)
    assert math.isinf(psnr(x, x).item())
    assert ssim(x, x).item() == pytest.approx(1.0, abs=1e-5)
    noisy = (x + 0.1 * torch.randn_like(x)).clamp(0, 1)
    assert ssim(x, noisy).item() < 0.95
    assert ssim(torch.rand(3, 6, 7), torch.rand(3, 6, 7)).numel() == 1  # window shrinks for tiny images


def test_fake_protect_respects_eps():
    x = torch.rand(1, 3, 16, 16)
    y = fake_protect(x, EPS)
    assert (y - x).abs().max() <= EPS + 1e-6 and y.min() >= 0 and y.max() <= 1
    assert torch.equal(y, fake_protect(x, EPS))


def test_suite_shapes():
    x = SyntheticImages(1, 64)[0]
    for t in default_suite():
        y = t(x)
        assert y.dim() == 3 and y.shape[0] == 3 and 0 <= y.min() and y.max() <= 1, t.name
        if t.family == "crop":
            assert y.shape[1] % 8 == 0 and y.shape[2] % 8 == 0
        else:
            assert y.shape == x.shape, t.name


@pytest.fixture(scope="module")
def results():
    ds = SyntheticImages(2, 64)
    enc = {"toy": ToyEncoder(device="cpu")}
    kw = dict(encoders=enc, device="cpu", use_lpips=False, progress=False)
    return {
        "noise": evaluate(bind_protect(fake_protect, EPS), ds, keep_per_image=True, **kw),
        "none": evaluate(lambda x: x, ds, **kw),
    }


def test_evaluate_structure(results):
    r = results["noise"]
    assert r["n_images"] == 2 and r["transforms"][0] == "identity"
    assert r["imperceptibility"]["linf_255"]["max"] <= 8 + 1e-4
    assert 30 < r["imperceptibility"]["psnr"]["mean"] < 60
    assert math.isfinite(r["file_size"]["jpeg_q75_size_pct"]["mean"])
    ident = r["survival"]["identity"]["metrics"]
    assert ident["toy_retention"]["mean"] == pytest.approx(1.0)
    assert ident["residual_retention"]["mean"] == pytest.approx(1.0)
    # random noise is mostly removed by strong JPEG and blur
    assert r["survival"]["jpeg_q30"]["metrics"]["residual_retention"]["mean"] < 1.0
    assert r["survival"]["blur_s2"]["metrics"]["residual_retention"]["mean"] < 0.5
    assert len(r["per_image"]) == 2


def test_evaluate_identity_protector(results):
    r = results["none"]
    assert math.isinf(r["imperceptibility"]["psnr"]["mean"])
    assert r["file_size"]["png_size_pct"]["mean"] == 0
    assert math.isnan(r["survival"]["jpeg_q75"]["metrics"]["toy_retention"]["mean"])  # 0/0 -> NaN


def test_evaluate_rejects_bad_protector():
    with pytest.raises(ValueError):
        evaluate(lambda x: x[..., :8, :8], SyntheticImages(1, 32), use_lpips=False, progress=False, device="cpu")


def test_editor_hook():
    calls = []

    def editor(x):
        calls.append(x.shape)
        return x.flip(-1)

    r = evaluate(bind_protect(fake_protect, EPS), SyntheticImages(1, 32), device="cpu", use_lpips=False,
                 progress=False, editor=editor, editor_transforms=("identity",))
    assert list(r["edits"]) == ["identity"] and calls == [(2, 3, 32, 32)]


def test_plots_and_json(results, tmp_path):
    assert "toy_retention" in available_metrics(results["noise"])
    plot_survival(results, "toy_retention").savefig(tmp_path / "s.png")
    plot_attacks(results, "residual_rms_255").savefig(tmp_path / "a.png")
    assert (tmp_path / "s.png").stat().st_size > 0 and (tmp_path / "a.png").stat().st_size > 0


def test_image_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    to_pil(torch.rand(3, 40, 60)).save(tmp_path / "a.png")
    to_pil(torch.rand(3, 50, 30)).save(tmp_path / "sub" / "b.jpg")
    ds = ImageFolder(tmp_path, size=32)
    assert len(ds) == 2 and all(ds[i].shape == (3, 32, 32) for i in range(2))
    with pytest.raises(FileNotFoundError):
        ImageFolder(tmp_path / "missing")


def test_cli_smoke(tmp_path):
    from eval.run import main

    out = tmp_path / "run"
    assert main(["--synthetic", "2", "--encoders", "toy", "--no-lpips", "--device", "cpu", "--out", str(out)]) == 0
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert data["results"]["stub"]["n_images"] == 2
    assert (out / "survival_toy_retention.png").exists()
