"""Empirical check of the reverse sampler with a TRAINED network.

For held-out clips, corrupt to a fixed (heavy) timestep, then restore with
  (a) the network's single-step estimate x0_hat,
  (b) the full reverse chain using the EXACT posterior kernel,
  (c) the full reverse chain using the LEGACY approximate kernel (ignores N_t).
Whatever the outcome it is reported as-is: the exact kernel is mathematically exact given lam0,
but the learned x0-estimate is only as good as the network, so a multi-step chain is not
guaranteed to beat single-step denoising."""

import torch

from src.diffusion_audio_poisson import PoissonDiffusion
from src.jobs import Job, load_job_model, paths
import os
from src.metrics import safe_mean, si_sdr, snr_fn


def _m(est, ref):
    return {"SI-SDR": round(safe_mean(si_sdr(est, ref).cpu().tolist()), 3),
            "SNR": round(safe_mean(snr_fn(est, ref).cpu().tolist()), 3),
            "MSE": round(float(((est - ref) ** 2).mean().item()), 6)}


@torch.no_grad()
def run_sampler_check(out_root, cfg, ctx, device, seed, n_clips=48):
    job = Job("audio", "spiking", "poisson", seed)
    if not os.path.exists(paths(out_root, job)["model"]):
        return None
    model = load_job_model(job, cfg, out_root, device)
    _, test_x = ctx.audio
    x0 = test_x[: min(n_clips, test_x.shape[0])].to(device)
    d = PoissonDiffusion(cfg.aud_T, cfg.poisson_scale, cfg.noise_floor_rate, device)
    T = cfg.aud_T
    out = {"model": job.name, "n_clips": int(x0.shape[0])}
    for label, s in (("t=T-1 (heaviest noise)", T - 1), ("t=T//2", T // 2)):
        torch.manual_seed(seed)
        t = torch.full((x0.shape[0],), s, device=device, dtype=torch.long)
        N = d.q_sample_counts(x0, t)
        xt = (N / d.scale).clamp(0, 1)
        single = (xt - model(xt, t)).clamp(0, 1)
        torch.manual_seed(seed + 1)
        exact = d.reverse_chain(model, N.clone(), s, "exact")
        torch.manual_seed(seed + 1)
        approx = d.reverse_chain(model, N.clone(), s, "approx")
        out[label] = {"noisy_input": _m(xt, x0), "single_step": _m(single, x0),
                      "reverse_exact": _m(exact, x0), "reverse_legacy_approx": _m(approx, x0)}
    return out
