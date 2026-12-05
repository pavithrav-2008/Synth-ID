"""Lightweight visibility metrics for Person A's tuning tables.
(Person B's eval/ harness is the source of truth for reported numbers.)"""
from __future__ import annotations

import io as _io

import torch
import torch.nn.functional as F


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a.float(), b.float()).item()
    return float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(1.0 / mse)).item()


def ssim(a: torch.Tensor, b: torch.Tensor, win: int = 11, sigma: float = 1.5) -> float:
    """Mean SSIM over channels with a Gaussian window (Wang et al. 2004), inputs in [0,1]."""
    a, b = a.float(), b.float()
    c = a.shape[1]
    g = torch.arange(win, dtype=torch.float32, device=a.device) - win // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = (g / g.sum())
    k = (g[:, None] * g[None, :]).expand(c, 1, win, win).contiguous()

    def filt(t):
        return F.conv2d(t, k, groups=c)

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = filt(a), filt(b)
    saa = filt(a * a) - mu_a ** 2
    sbb = filt(b * b) - mu_b ** 2
    sab = filt(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return m.mean().item()


_LPIPS = {}


def lpips_dist(a: torch.Tensor, b: torch.Tensor, net: str = "alex") -> float | None:
    """LPIPS (lower = more similar). Returns None if the `lpips` package is not installed."""
    try:
        import lpips
    except ImportError:
        return None
    key = (net, str(a.device))
    if key not in _LPIPS:
        _LPIPS[key] = lpips.LPIPS(net=net, verbose=False).to(a.device).eval()
    with torch.no_grad():
        return _LPIPS[key](a.float() * 2 - 1, b.float() * 2 - 1).mean().item()


def real_jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    """Non-differentiable round trip through PIL JPEG (for quick survival spot checks)."""
    import numpy as np
    from PIL import Image

    from .io import to_pil

    buf = _io.BytesIO()
    to_pil(x).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    arr = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(x.device)
