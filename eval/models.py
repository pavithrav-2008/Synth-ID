"""Target models used to *measure* disruption (lazy-loaded; weights download on first use).

Encoders map a (B, 3, H, W) tensor in [0, 1] to embeddings. ``Img2Img`` is the Stable Diffusion
img2img pipeline used both as the editing attack and (at low strength) as a diffusion purifier.
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._ops import default_device

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class VAEEncoder(nn.Module):
    """Stable Diffusion VAE encoder; returns the scaled latent mean (what PhotoGuard/Mist attack)."""

    def __init__(self, model_id: str = "stabilityai/sd-vae-ft-mse", subfolder: Optional[str] = None,
                 device=None, dtype: torch.dtype = torch.float32):
        super().__init__()
        from diffusers import AutoencoderKL

        self.device_ = torch.device(device) if device is not None else default_device()
        self.dtype_ = dtype
        kwargs = {"subfolder": subfolder} if subfolder else {}
        self.vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=dtype, **kwargs).to(self.device_).eval()
        self.vae.requires_grad_(False)
        self.scaling = float(getattr(self.vae.config, "scaling_factor", 0.18215))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x = x[..., : h // 8 * 8, : w // 8 * 8].to(self.device_, self.dtype_)
        return self.vae.encode(x * 2 - 1).latent_dist.mean.float() * self.scaling


class CLIPImageEncoder(nn.Module):
    """CLIP image embedding (L2-normalised). Preprocessing mirrors CLIPImageProcessor in torch."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device=None):
        super().__init__()
        from transformers import CLIPModel, CLIPTokenizer

        self.device_ = torch.device(device) if device is not None else default_device()
        self.model = CLIPModel.from_pretrained(model_id).to(self.device_).eval()
        self.model.requires_grad_(False)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.size = int(self.model.config.vision_config.image_size)
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        s = self.size / min(h, w)
        nh, nw = max(self.size, round(h * s)), max(self.size, round(w * s))
        x = F.interpolate(x.float(), size=(nh, nw), mode="bicubic", align_corners=False,
                          antialias=s < 1).clamp(0, 1)
        top, left = (nh - self.size) // 2, (nw - self.size) // 2
        x = x[..., top:top + self.size, left:left + self.size]
        return (x - self.mean.to(x)) / self.std.to(x)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pv = self.preprocess(x.to(self.device_))
        pooled = self.model.vision_model(pixel_values=pv).pooler_output
        return F.normalize(self.model.visual_projection(pooled).float(), dim=-1)

    @torch.no_grad()
    def encode_text(self, texts) -> torch.Tensor:
        tok = self.tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt").to(self.device_)
        pooled = self.model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"]).pooler_output
        return F.normalize(self.model.text_projection(pooled).float(), dim=-1)


class ToyEncoder(nn.Module):
    """Fixed random conv net. Test-only stand-in when no pretrained weights are available."""

    def __init__(self, seed: int = 0, device=None):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.convs = nn.ModuleList([nn.Conv2d(3, 16, 4, 2, 1), nn.Conv2d(16, 32, 4, 2, 1), nn.Conv2d(32, 4, 4, 2, 1)])
        with torch.no_grad():
            for c in self.convs:
                c.weight.copy_(torch.randn(c.weight.shape, generator=g) * 0.2)
                c.bias.zero_()
        self.requires_grad_(False)
        self.to(torch.device(device) if device is not None else torch.device("cpu"))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.convs[0].weight) * 2 - 1
        for i, c in enumerate(self.convs):
            x = c(x)
            if i < len(self.convs) - 1:
                x = F.leaky_relu(x, 0.2)
        return x


class Img2Img:
    """Stable Diffusion img2img, deterministic (same seed/noise for every image in a batch).

    ``editor = Img2Img(model_id, prompt="...", strength=0.5)`` is the editing attack;
    ``Img2Img(model_id, prompt="", strength=0.15, guidance=1.0)`` is a DiffPure-style purifier.
    Inputs/outputs are (B, 3, H, W) in [0, 1]; H and W are floored to multiples of 8.
    """

    def __init__(self, model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5", prompt: str = "",
                 strength: float = 0.5, steps: int = 30, guidance: float = 7.5, seed: int = 0,
                 device=None, dtype: Optional[torch.dtype] = None):
        from diffusers import StableDiffusionImg2ImgPipeline

        self.device = torch.device(device) if device is not None else default_device()
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        kw = dict(torch_dtype=self.dtype, safety_checker=None, requires_safety_checker=False)
        pipe = None
        if self.dtype == torch.float16:
            try:
                pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id, variant="fp16", **kw)
            except Exception:  # repo without an fp16 variant -> load full weights and cast
                pipe = None
        if pipe is None:
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(model_id, **kw)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to(self.device)
        self.prompt, self.strength, self.steps, self.guidance, self.seed = prompt, strength, steps, guidance, seed

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, prompt: Optional[str] = None, strength: Optional[float] = None,
                 steps: Optional[int] = None, guidance: Optional[float] = None,
                 seed: Optional[int] = None) -> torch.Tensor:
        b, _, h, w = x.shape
        x = x[..., : h // 8 * 8, : w // 8 * 8].float().clamp(0, 1).to(self.device)
        s = self.seed if seed is None else seed
        gens = [torch.Generator(device=self.device).manual_seed(s) for _ in range(b)]
        out = self.pipe(prompt=[self.prompt if prompt is None else prompt] * b, image=x,
                        strength=self.strength if strength is None else strength,
                        num_inference_steps=self.steps if steps is None else steps,
                        guidance_scale=self.guidance if guidance is None else guidance,
                        generator=gens, output_type="pt").images
        return out.float().clamp(0, 1)


def build_encoders(models_cfg: dict, names: Iterable[str] = ("vae", "clip"), device=None,
                   strict: bool = False) -> Dict[str, Callable]:
    """Instantiate the named encoders; failures (no network, missing package) warn and skip."""
    encoders: Dict[str, Callable] = {}
    for name in names:
        try:
            if name == "vae":
                encoders[name] = VAEEncoder(models_cfg["vae"], models_cfg.get("vae_subfolder"), device=device)
            elif name == "clip":
                encoders[name] = CLIPImageEncoder(models_cfg["clip"], device=device)
            elif name == "toy":
                encoders[name] = ToyEncoder(device=device)
            else:
                raise KeyError(f"unknown encoder '{name}' (use vae, clip, toy)")
        except Exception as e:
            if strict:
                raise
            warnings.warn(f"skipping encoder '{name}': {type(e).__name__}: {e}")
    return encoders
