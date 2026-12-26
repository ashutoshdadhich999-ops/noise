"""Audio corruption processes used in the noise-type ablation.

All expose `.corrupt(x0, t, device) -> (noisy, residual_target)` so the training and
evaluation code is agnostic to the process. NOTE: the three processes are NOT calibrated
to equal severity (their mean noisy-input SNR differs); the ablation therefore reports
the noisy-input SNR next to every result and compares with that caveat in mind."""

import torch
from src.diffusion_audio_poisson import PoissonDiffusion


class GaussianAudioDiffusion:
    """Additive-Gaussian DDPM-style corruption on a [0,1] waveform."""

    def __init__(self, T: int, device: str = "cpu"):
        self.T = T
        beta = torch.linspace(1e-4, 0.02, T).to(device)
        self.alpha_bar = torch.cumprod(1.0 - beta, 0)

    def q_sample(self, x0, t):
        ab = self.alpha_bar[t].view(-1, 1)
        xt = torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * torch.randn_like(x0)
        return xt.clamp(0, 1)

    def corrupt(self, x0, t, device=None):
        xt = self.q_sample(x0, t)
        return xt, xt - x0


class BernoulliAudioDiffusion:
    """Rate-coded Bernoulli spike corruption (at most one event per bin)."""

    def __init__(self, T: int, device: str = "cpu", decay: float = 0.06, max_rate: float = 0.9):
        self.T, self.decay, self.max_rate, self.device = T, decay, max_rate, device

    def q_sample(self, x0, t):
        tt = t.view(-1, 1).float().to(x0.device)
        gamma = torch.exp(-self.decay * tt * 6 / self.T)
        p = (x0 * gamma * self.max_rate).clamp(1e-4, self.max_rate)
        spikes = torch.bernoulli(p)
        jitter = torch.randn_like(spikes) * 0.05 * (1 - gamma)
        return (spikes + jitter).clamp(0, 1)

    def corrupt(self, x0, t, device=None):
        xt = self.q_sample(x0, t)
        return xt, xt - x0


CORRUPTION_TYPES = ("poisson", "gaussian", "bernoulli")


def build_corruption(name: str, cfg, device: str):
    name = name.lower()
    if name == "poisson":
        return PoissonDiffusion(T=cfg.aud_T, scale=cfg.poisson_scale,
                                noise_floor_rate=cfg.noise_floor_rate, device=device)
    if name == "gaussian":
        return GaussianAudioDiffusion(T=cfg.aud_T, device=device)
    if name == "bernoulli":
        return BernoulliAudioDiffusion(T=cfg.aud_T, device=device, max_rate=cfg.bernoulli_max_rate)
    raise ValueError(f"unknown corruption '{name}', choose from {CORRUPTION_TYPES}")
