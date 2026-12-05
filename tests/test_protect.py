"""Fast tests with a tiny mock encoder (no model download). Run: python -m pytest tests -q"""
import torch
import torch.nn as nn
import pytest

from protect import ProtectConfig, identity_codec, load_codec, protect
from protect.metrics import psnr, ssim, real_jpeg


class MockEncoder(nn.Module):
    """Stride-8 conv stack, 3 -> 4 channels, like the SD VAE's shape contract."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(8, 8, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(8, 4, 3, 2, 1),
        )
        self.requires_grad_(False)

    def forward(self, x):
        return self.net(x * 2 - 1)


@pytest.fixture
def enc():
    return MockEncoder()


@pytest.fixture
def img():
    g = torch.Generator().manual_seed(1)
    return torch.rand(2, 3, 64, 64, generator=g)


def _loss_to_target(enc, x, kind="gray"):
    from protect.targets import make_target_latent
    zt = make_target_latent(enc, kind, x.shape[2], x.shape[3])
    return (enc(x) - zt).pow(2).mean().item()


@pytest.mark.parametrize("eps", [4 / 255, 8 / 255, 16 / 255])
def test_linf_and_range(enc, img, eps):
    out = protect(img, eps, encoder=enc, iters=10)
    assert out.shape == img.shape
    assert (out - img).abs().max().item() <= eps + 1e-6
    assert out.min() >= 0 and out.max() <= 1
    assert not out.requires_grad


def test_moves_toward_target(enc, img):
    out, info = protect(img, 8 / 255, encoder=enc, iters=30, return_info=True)
    assert _loss_to_target(enc, out) < _loss_to_target(enc, img)
    assert all(a < b for a, b in zip(info["target_dist_l2_after"], info["target_dist_l2_before"]))
    assert len(info["loss_history"]) == 30


@pytest.mark.parametrize("mode", ["shift", "hybrid"])
@pytest.mark.parametrize("dist", ["l2", "cosine"])
def test_modes(enc, img, mode, dist):
    out, info = protect(img, 8 / 255, encoder=enc, iters=10, mode=mode, dist=dist, return_info=True)
    assert (out - img).abs().max() <= 8 / 255 + 1e-6
    assert min(info["latent_shift_l2"]) > 0


def test_codec_called_with_quality(enc, img):
    seen = []

    def codec(x, quality=None):
        seen.append(quality)
        return x

    protect(img, 8 / 255, codec, encoder=enc, iters=5, quality_range=(30, 95), eot_samples=2)
    assert len(seen) == 10 and all(30 <= q <= 95 for q in seen)


def test_codec_without_quality_gets_plain_call(enc, img):
    calls = []
    protect(img, 8 / 255, lambda x: calls.append(1) or x, encoder=enc, iters=3)
    assert len(calls) == 3


def test_codec_that_changes_size(enc, img):
    """B's codec may crop/resize; target latent must be re-matched, not crash."""
    def crop_codec(x, quality=None):
        return x[:, :, 8:56, 8:56]

    out = protect(img, 8 / 255, crop_codec, encoder=enc, iters=5)
    assert out.shape == img.shape


def test_eot_aug_and_grad_smooth(enc, img):
    out = protect(img, 8 / 255, encoder=enc, iters=5, resize_range=(0.5, 1.0), max_shift=4,
                  grad_smooth=5, mode="hybrid")
    assert (out - img).abs().max() <= 8 / 255 + 1e-6


def test_deterministic(enc, img):
    a = protect(img, 8 / 255, encoder=enc, iters=5, seed=3)
    b = protect(img, 8 / 255, encoder=enc, iters=5, seed=3)
    assert torch.equal(a, b)


def test_single_image_3d(enc, img):
    out = protect(img[0], 8 / 255, encoder=enc, iters=3)
    assert out.shape == img[0].shape


def test_config_roundtrip_and_validation():
    cfg = ProtectConfig.from_dict({"eps": 0.03, "quality_range": [30, 95]})
    assert cfg.quality_range == (30, 95)
    assert ProtectConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        ProtectConfig.from_dict({"bogus": 1})
    with pytest.raises(ValueError):
        ProtectConfig(eps=8).validate()


def test_bad_input(enc):
    with pytest.raises(ValueError):
        protect(torch.rand(1, 3, 32, 32) * 2, 8 / 255, encoder=enc, iters=1)


def test_load_codec():
    assert load_codec("identity") is identity_codec
    assert load_codec(None) is identity_codec
    assert load_codec("protect.codec:identity_codec") is identity_codec
    with pytest.raises(ValueError):
        load_codec("nocolon")


def test_metrics(img):
    x = img[:1]
    assert ssim(x, x) == pytest.approx(1.0, abs=1e-5)
    assert psnr(x, x) == float("inf")
    y = real_jpeg(x, 75)
    assert y.shape == x.shape and 0 < ssim(x, y) < 1


# ---------------------------------------------------------------- integration additions
def test_mask_gives_per_pixel_budget(enc, img):
    mask = torch.ones(1, 1, 64, 64)
    mask[..., :32, :] = 0.25                                       # "flat" top half
    out = protect(img, 8 / 255, encoder=enc, iters=10, mask=mask)
    d = (out - img).abs()
    assert d[..., :32, :].max() <= 2 / 255 + 1e-6
    assert d[..., 32:, :].max() <= 8 / 255 + 1e-6
    assert d[..., 32:, :].max() > 2 / 255                           # bottom half uses its full budget


def test_rate_penalty_reduces_total_variation(enc, img):
    def tv(d):
        return ((d[..., 1:, :] - d[..., :-1, :]).abs().mean() + (d[..., :, 1:] - d[..., :, :-1]).abs().mean()).item()
    a = protect(img, 8 / 255, encoder=enc, iters=20, seed=1)
    b = protect(img, 8 / 255, encoder=enc, iters=20, seed=1, rate_weight=50.0)
    assert tv(b - img) < tv(a - img)


def test_with_person_b_codec_layer(enc, img):
    from eval.codec import codec_layer
    out = protect(img, 8 / 255, codec_layer, encoder=enc, iters=5)
    assert (out - img).abs().max() <= 8 / 255 + 1e-6


def test_pipeline_presets_load():
    from synthid.disrupt import load_protect_config
    for name in ("pipeline", "fast", "codec_eot", "baseline"):
        load_protect_config(name).validate()
