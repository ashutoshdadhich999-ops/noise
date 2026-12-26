"""Audio metrics (computed per clip, then averaged)."""

import numpy as np
import torch


def si_sdr(est, ref, eps=1e-8):
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    proj = (torch.sum(est * ref, -1, keepdim=True) / (torch.sum(ref ** 2, -1, keepdim=True) + eps)) * ref
    noise = est - proj
    ratio = torch.sum(proj ** 2, -1) / (torch.sum(noise ** 2, -1) + eps)
    return 10 * torch.log10(ratio + eps)


def snr_fn(est, ref, eps=1e-8):
    noise = est - ref
    return 10 * torch.log10((torch.sum(ref ** 2, -1) + eps) / (torch.sum(noise ** 2, -1) + eps))


def safe_mean(values) -> float:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")
