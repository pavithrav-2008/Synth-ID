import io

import pytest
import torch
from PIL import Image

from eval.augment import AugmentConfig, random_augment, rescale, resized_crop, shift
from eval.codec import CodecConfig, CodecLayer, codec_layer, diff_jpeg, identity_codec, quality_to_qtables
from eval.data import SyntheticImages
from eval.metrics import psnr
from eval.transforms import encode, jpeg_roundtrip

QUALITIES = [30, 50, 75, 95]


@pytest.fixture(scope="module")
def img():
    # odd size exercises MCU padding and cropping
    return SyntheticImages(1, size=144, seed=3)[0][:, :131, :137].contiguous()


@pytest.mark.parametrize("q", [1, 10, 30, 49, 50, 51, 75, 90, 95, 100])
def test_qtables_match_libjpeg(q):
    with Image.open(io.BytesIO(encode(torch.zeros(3, 16, 16), "JPEG", q))) as im:
        tables = im.quantization
    luma, chroma = quality_to_qtables(torch.tensor([float(q)]))
    assert luma[0].flatten().int().tolist() == list(tables[0])
    assert chroma[0].flatten().int().tolist() == list(tables[1])


@pytest.mark.parametrize("q", QUALITIES)
def test_forward_matches_real_jpeg(img, q):
    sim = diff_jpeg(img[None], q)[0]
    real = jpeg_roundtrip(img, q)
    gap = psnr(sim, real).item()
    distortion = psnr(img, real).item()
    # the proxy must sit much closer to real libjpeg output than JPEG sits to the input
    assert gap > 40.0, f"q={q}: proxy vs real {gap:.2f} dB"
    assert gap > distortion + 8.0
    assert (sim - real).abs().max().item() * 255 <= 12


def test_shape_dtype_range_and_identity_stub(img):
    x = img[None].repeat(2, 1, 1, 1)
    for out in (codec_layer(x), codec_layer(x, 75), codec_layer(x.half().float(), [40, 90])):
        assert out.shape == x.shape and out.dtype == x.dtype
        assert out.min() >= 0 and out.max() <= 1
    assert identity_codec(x) is x
    assert codec_layer(x.double(), 75).dtype == torch.float64


def test_quality_monotonic(img):
    errs = [torch.mean((diff_jpeg(img[None], q) - img[None]) ** 2).item() for q in (30, 60, 95)]
    assert errs[0] > errs[1] > errs[2]


def test_per_sample_quality(img):
    x = img[None].repeat(2, 1, 1, 1)
    out = diff_jpeg(x, torch.tensor([30.0, 95.0]))
    # batched vs. single matmuls may differ in the last float bit; allow rare rounding flips
    assert psnr(out[0], diff_jpeg(img[None], 30)[0]).item() > 50
    assert psnr(out[1], diff_jpeg(img[None], 95)[0]).item() > 50
    assert psnr(out[0], out[1]).item() < 45  # the two qualities really differ
    with pytest.raises(ValueError):
        diff_jpeg(x, [30, 50, 70])
    with pytest.raises(ValueError):
        diff_jpeg(x, 0)


@pytest.mark.parametrize("rounding", ["ste", "cubic"])
def test_gradients_flow(img, rounding):
    layer = CodecLayer(CodecConfig(rounding=rounding), generator=torch.Generator().manual_seed(0))
    x = img[None].clone().requires_grad_(True)
    for q in (None, 50):
        x.grad = None
        layer(x, q).pow(2).sum().backward()
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_random_mode_reproducible_and_random(img):
    x = img[None]
    a = codec_layer(x, generator=torch.Generator().manual_seed(7))
    b = codec_layer(x, generator=torch.Generator().manual_seed(7))
    c = codec_layer(x, generator=torch.Generator().manual_seed(8))
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert torch.equal(codec_layer(x, 75), codec_layer(x, 75))  # fixed quality = deterministic


def test_augmentations_preserve_shape_and_shift_direction():
    x = torch.rand(2, 3, 40, 48)
    assert rescale(x, 0.5).shape == x.shape
    assert resized_crop(x, 3, 4, 20, 30).shape == x.shape
    s = shift(x, 2, 3)
    assert s.shape == x.shape and torch.equal(s[..., 2:, 3:], x[..., :-2, :-3])
    g = torch.Generator().manual_seed(0)
    always = AugmentConfig(**{k: 1.0 for k in AugmentConfig.__dataclass_fields__ if k.startswith("p_")})
    for _ in range(5):
        assert random_augment(x, always, g).shape == x.shape


def test_config_from_dict_rejects_typos():
    cfg = CodecConfig.from_dict({"quality_range": [50, 90], "augment": {"p_shift": 0.0}})
    assert cfg.quality_range == (50.0, 90.0) and cfg.augment.p_shift == 0.0
    with pytest.raises(KeyError):
        CodecConfig.from_dict({"quality": 50})
    with pytest.raises(KeyError):
        CodecConfig.from_dict({"augment": {"p_shfit": 0.1}})


def test_fp16_autocast_input(img):
    x = img[None].half()
    out = codec_layer(x, 75)
    assert out.dtype == torch.float16
    assert psnr(out.float(), diff_jpeg(img[None], 75)).item() > 45


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_cuda_matches_cpu(img):
    cpu = diff_jpeg(img[None], 60)
    gpu = diff_jpeg(img[None].cuda(), 60).cpu()
    assert (cpu - gpu).abs().max().item() <= 1 / 255 + 1e-6
    with torch.autocast("cuda", dtype=torch.float16):
        amp = codec_layer(img[None].cuda(), 60).float().cpu()
    assert (cpu - amp).abs().max().item() <= 1 / 255 + 1e-6
