"""Ensemble attack tests with tiny mock encoders (no downloads). Run: python -m pytest tests -q"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from protect import protect
from protect.ensemble import EncoderEnsemble, Member


class ConvEnc(nn.Module):
    """Spatial latent, like a VAE (stride 8, 4 channels)."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = [torch.randn(c_out, c_in, 3, 3, generator=g) * 0.3 for c_in, c_out in ((3, 8), (8, 8), (8, 4))]

    def forward(self, x):
        x = x * 2 - 1
        for i, w in enumerate(self.w):
            x = F.conv2d(x, w.to(x), stride=2, padding=1)
            if i < 2:
                x = F.silu(x)
        return x


class VecEnc(nn.Module):
    """Global embedding vector, like CLIP (resizes its input to a fixed size)."""

    def __init__(self, seed):
        super().__init__()
        self.conv = ConvEnc(seed)
        self.proj = torch.randn(4 * 4 * 4, 16, generator=torch.Generator().manual_seed(seed + 100))

    def forward(self, x):
        z = self.conv(F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False))
        return z.flatten(1) @ self.proj.to(z)


def ens(grad="balanced", **kw):
    return EncoderEnsemble([Member("vae_a", ConvEnc(0), 1.0, "target", "l2"),
                            Member("vae_b", ConvEnc(1), 1.0, "target", "l2"),
                            Member("clip", VecEnc(2), 0.5, "shift", "cosine")], grad=grad, **kw)


@pytest.fixture
def img():
    return torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(1))


def test_ensemble_moves_every_member(img):
    e = ens()
    out, info = protect(img, 8 / 255, encoder=e, iters=25, return_info=True)
    assert (out - img).abs().max() <= 8 / 255 + 1e-6 and out.min() >= 0 and out.max() <= 1
    m = info["members"]
    for name in ("vae_a", "vae_b"):                     # target members: closer to the junk target
        assert all(p > 0 for p in m[name]["toward_target_pct"]), (name, m[name])
    assert all(s > 0 for s in m["clip"]["shift"])         # shift member: moved away from the original
    for name, hist in info["member_loss_history"].items():
        assert hist[-1] < hist[0], name                   # every normalised loss went down
    assert pytest.approx(sum(info["weights"].values())) == 1.0


def test_ensemble_beats_single_member_on_the_other_models(img):
    """Transfer: optimising against A alone moves B less than optimising against A+B."""
    single = EncoderEnsemble([Member("vae_a", ConvEnc(0), 1.0)])
    both = EncoderEnsemble([Member("vae_a", ConvEnc(0), 1.0), Member("vae_b", ConvEnc(1), 1.0)])
    probe = EncoderEnsemble([Member("vae_b", ConvEnc(1), 1.0)])
    probe.setup(img, torch.full((1, 3, 64, 64), 0.5))
    res = {}
    for name, e in (("single", single), ("both", both)):
        out = protect(img, 8 / 255, encoder=e, iters=25)
        res[name] = sum(probe.measure(out)["vae_b"]["toward_target_pct"])
    assert res["both"] > res["single"]


def test_balanced_gradient_is_scale_free(img):
    """Balanced mode: each member contributes a gradient of mean magnitude 1 times its weight."""
    e = EncoderEnsemble([Member("a", ConvEnc(0), 3.0)], grad="balanced")
    e.setup(img, torch.full((1, 3, 64, 64), 0.5))
    g, losses = e.loss_and_grad(img.clone())
    assert torch.allclose(g.abs().flatten(1).mean(1), torch.ones(2), atol=1e-4)
    assert set(losses) == {"a"}
    e2 = EncoderEnsemble([Member("a", ConvEnc(0), 1.0), Member("b", ConvEnc(0), 1.0)])  # same model twice
    e2.setup(img, torch.full((1, 3, 64, 64), 0.5))
    g2, _ = e2.loss_and_grad(img.clone())
    assert torch.allclose(g, g2, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_ensemble(img):
    x = img.cuda()
    e = EncoderEnsemble([Member("a", ConvEnc(0), 1.0)])   # ConvEnc moves its weights to the input device
    out = protect(x, 8 / 255, encoder=e, iters=3, eot_samples=2)
    assert out.is_cuda and (out - x).abs().max() <= 8 / 255 + 1e-6


def test_from_spec_skips_members_that_fail_to_load():
    def loader(name, device):
        if name == "sdxl_vae":
            raise OSError("offline")
        return ConvEnc(0)
    e = EncoderEnsemble.from_spec({"sd15_vae": 1.0, "sdxl_vae": 1.0}, loader=loader)
    assert e.names == ["sd15_vae"] and "offline" in e.skipped["sdxl_vae"]
    with pytest.raises(ValueError):
        EncoderEnsemble.from_spec({"sdxl_vae": 1.0}, loader=loader)
    with pytest.raises(KeyError):
        EncoderEnsemble.from_spec({"nope": 1.0}, loader=loader)
