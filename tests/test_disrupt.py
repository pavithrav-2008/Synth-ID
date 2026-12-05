"""Torch side of the integration, with tiny mock encoders (no downloads).
Run: python -m pytest tests/test_disrupt.py -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))  # tests/ helpers (test_synthid)
torch = pytest.importorskip("torch")
nn = torch.nn

from synthid import wm_image  # noqa: E402
from synthid.disrupt import ImageDisruptor, VoiceDisruptor, audio_codec_proxy, luma_only  # noqa: E402
from synthid.pipeline import Settings, protect_image_array  # noqa: E402
from test_synthid import KEY, TAG, jpeg, natural_image  # noqa: E402


class MockVAE(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.SiLU(), nn.Conv2d(8, 8, 3, 2, 1), nn.SiLU(),
                                 nn.Conv2d(8, 4, 3, 2, 1))
        self.requires_grad_(False)

    def forward(self, x):
        return self.net(x * 2 - 1)


@pytest.fixture(scope="module")
def disruptor():
    return ImageDisruptor({"codec": {}}, preset="fast", device="cpu", encoder=MockVAE(), tile=64)


def test_image_disruptor_budget_tiling_odd_size(disruptor):
    disruptor.pcfg.iters = 3
    rgb = natural_image(70, 90)                                   # not a multiple of 8 or of the tile
    mask = np.full((70, 90), 0.5, np.float32)
    d = disruptor.perturbation(rgb, 7, mask, seed=1)
    assert d.shape == (70, 90, 3) and np.abs(d).max() <= 3.5 + 1e-4 and np.abs(d).max() > 0.5


def test_pipeline_with_pgd_keeps_budget_and_watermark(disruptor):
    disruptor.pcfg.iters = 3
    x = natural_image(256, 256, seed=7)
    res = protect_image_array(x, TAG, KEY, Settings(eps_255=10, wm_strength_255=3), disruptor, seed=2)
    assert res["disrupted"] and res["linf_255"] <= 10
    r = wm_image.detect(jpeg(res["rgb"], 75), KEY)
    assert r["detected"] and r["owner_tag"] == TAG


def test_stub_protector_through_disruptor():
    from eval.stubs import fake_protect
    dis = ImageDisruptor({"codec": {}}, device="cpu", protector=fake_protect, tile=64)
    d = dis.perturbation(natural_image(64, 64), 5, np.full((64, 64), 0.4, np.float32))
    assert np.abs(d).max() <= 2.0 + 1e-4


def test_luma_only_projection():
    d = np.random.default_rng(0).uniform(-5, 5, (8, 8, 3)).astype(np.float32)
    l = luma_only(d)
    assert np.allclose(l[..., 0], l[..., 1]) and np.abs(l).max() <= 5 + 1e-5


def test_audio_codec_proxy_differentiable():
    x = torch.randn(1, 16000, requires_grad=True) * 0.1
    y = audio_codec_proxy(x, torch.Generator().manual_seed(0))
    y.sum().backward()
    assert y.shape == x.shape


def test_voice_disruptor_with_mock_encoder():
    enc = nn.Sequential(nn.Conv1d(1, 4, 400, 160), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
    enc.requires_grad_(False)
    vd = VoiceDisruptor(device="cpu", encoder=lambda w: enc(w[:, None]), iters=3, window_s=1.0)
    t = np.arange(32000) / 16000
    x = 0.3 * np.sin(2 * np.pi * 200 * t) * np.sin(2 * np.pi * 3 * t) ** 2
    bound = np.full_like(x, 0.01)
    d = vd.perturbation(x, bound)
    assert d.shape == x.shape and np.abs(d).max() <= 0.01 + 1e-6 and np.abs(d).max() > 0


def test_parse_ensemble():
    from synthid.disrupt import parse_ensemble
    assert parse_ensemble(None) == {} and parse_ensemble("") == {}
    assert parse_ensemble("sd_vae_ft_mse=1, clip_laion_b32=0.5,sdxl_vae") == \
        {"sd_vae_ft_mse": 1.0, "clip_laion_b32": 0.5, "sdxl_vae": 1.0}
    assert parse_ensemble({"a": 2}) == {"a": 2.0}


def test_image_disruptor_with_ensemble_and_mask():
    from protect.ensemble import EncoderEnsemble, Member
    ens = EncoderEnsemble([Member("a", MockVAE(), 1.0), Member("b", MockVAE(), 0.5, "shift", "cosine")])
    d = ImageDisruptor({"codec": {}}, preset="fast", device="cpu", encoder=ens, tile=64)
    d.pcfg.iters = 3
    rgb = natural_image(70, 90)
    mask = np.full((70, 90), 0.5, np.float32)
    out = d.perturbation(rgb, 7, mask, seed=1)
    assert out.shape == (70, 90, 3) and np.abs(out).max() <= 3.5 + 1e-4 and np.abs(out).max() > 0.5


def test_perturbation_lowres_budget_and_single_tile(disruptor):
    disruptor.pcfg.iters = 3
    rgb = natural_image(270, 480, seed=4)                         # 16:9, short side above the PGD side
    mask = np.clip(np.random.default_rng(0).random((270, 480)), 0.2, 1).astype(np.float32)
    tiles = []
    disruptor.on_tile = lambda k, n: tiles.append((k, n))
    try:
        d = disruptor.perturbation_lowres(rgb, 7, mask, seed=1, short_side=64)
    finally:
        disruptor.on_tile = None
    assert d.shape == (270, 480, 3)
    assert np.all(np.abs(d) <= 7 * mask[..., None] + 1e-4) and np.abs(d).max() > 0.5
    assert tiles == [(1, 1)]                                      # one low-res tile, not 5x8 full-res tiles
    assert disruptor.tile == 64                                   # tile size restored afterwards
    small = disruptor.perturbation_lowres(natural_image(48, 60), 7, None, seed=1, short_side=64)
    assert small.shape == (48, 60, 3)                             # at/below the side: plain path
