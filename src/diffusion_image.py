"""Forward diffusion for the image (MNIST) branch + sinusoidal timestep embedding."""

import math
import torch
import torch.nn as nn


class Diffusion:
    """Standard DDPM forward process:
        x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps
    `T` must be passed explicitly and match the T used by training/eval."""

    def __init__(self, T: int, device: str = "cpu"):
        self.T = T
        self.beta = torch.linspace(1e-4, 0.02, T).to(device)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, 0)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        a = torch.sqrt(self.alpha_bar[t])[:, None, None, None]
        b = torch.sqrt(1 - self.alpha_bar[t])[:, None, None, None]
        return a * x0 + b * noise


class TimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], -1)
