"""Image quality / imperceptibility metrics. Inputs are (B, 3, H, W) or (3, H, W) tensors in [0, 1]."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .augment import gaussian_kernel1d


def _4d(x: torch.Tensor) -> torch.Tensor:
    return x[None] if x.dim() == 3 else x


def mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = _4d(a).float(), _4d(b).float()
    return ((a - b) ** 2).flatten(1).mean(1)


def psnr(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Per-image PSNR in dB (inf for identical images)."""
    return 10.0 * torch.log10(data_range ** 2 / mse(a, b))


def ssim(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0, win: int = 11,
         sigma: float = 1.5) -> torch.Tensor:
    """Per-image SSIM (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5, valid region,
    averaged over RGB channels. Images smaller than the window use a shrunk odd window."""
    a, b = _4d(a).float(), _4d(b).float()
    c, h, w = a.shape[1:]
    win = min(win, h - (1 - h % 2), w - (1 - w % 2))
    k = gaussian_kernel1d(sigma, a.device, a.dtype, radius=(win - 1) // 2)
    k2 = (k[:, None] * k[None, :]).expand(c, 1, win, win)

    def filt(t):
        return F.conv2d(t, k2, groups=c)

    mu_a, mu_b = filt(a), filt(b)
    var_a = filt(a * a) - mu_a ** 2
    var_b = filt(b * b) - mu_b ** 2
    cov = filt(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return s.flatten(1).mean(1)


def linf_255(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = _4d(a).float(), _4d(b).float()
    return (a - b).abs().flatten(1).amax(1) * 255.0


def rms_255(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return mse(a, b).sqrt() * 255.0


class LPIPS:
    """Wrapper around the ``lpips`` package (AlexNet by default). Lower = more similar."""

    def __init__(self, net: str = "alex", device=None):
        import lpips  # optional dependency, imported lazily

        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a, b = _4d(a).float().to(self.device), _4d(b).float().to(self.device)
        return self.model(a * 2 - 1, b * 2 - 1).flatten()
