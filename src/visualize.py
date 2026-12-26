"""Figures. Qualitative figures use the saved FINAL WEIGHTS of the canonical seed (so they work
after any number of resumes); aggregate figures use all finished seeds. Every figure is wrapped
so that a plotting problem can never abort the experiment pipeline."""

import os
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.aggregate import Results, _col
from src.diffusion_audio_poisson import PoissonDiffusion
from src.corruptions import build_corruption
from src.diffusion_image import Diffusion
from src.jobs import Job, load_job_model, paths

C_SPK, C_ANN, C_CLEAN, C_NOISY = "#7F77DD", "#1D9E75", "#4C72B0", "#DD8452"


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _have(out_root, job):
    return os.path.exists(paths(out_root, job)["model"])


@torch.no_grad()
def fig_image_samples(out_root, cfg, ctx, device, seed):
    js, jn = Job("image", "spiking", "ddpm", seed), Job("image", "nonspiking", "ddpm", seed)
    if not (_have(out_root, js) and _have(out_root, jn)):
        return None
    ms, mn = load_job_model(js, cfg, out_root, device), load_job_model(jn, cfg, out_root, device)
    diff = Diffusion(cfg.img_T, device)
    x = ctx.image[1][:8].to(device)
    torch.manual_seed(seed)
    t = torch.full((8,), cfg.img_T // 2, device=device, dtype=torch.long)
    xt = diff.q_sample(x, t, torch.randn_like(x))
    a = torch.sqrt(diff.alpha_bar[t])[:, None, None, None]
    b = torch.sqrt(1 - diff.alpha_bar[t])[:, None, None, None]
    rec = lambda m: ((xt - b * m(xt, t)) / a.clamp(min=1e-8)).clamp(0, 1)
    rows = [("Clean", x), ("Noisy", xt), ("Spiking", rec(ms)), ("Non-spiking", rec(mn))]
    fig, ax = plt.subplots(4, 8, figsize=(12, 6.4))
    for r, (lab, im) in enumerate(rows):
        for c in range(8):
            ax[r, c].imshow(im[c, 0].cpu(), cmap="gray", vmin=0, vmax=1)
            ax[r, c].axis("off")
        ax[r, 0].set_title(lab, loc="left", fontsize=10)
    fig.suptitle(f"Image denoising at t={cfg.img_T // 2} (seed {seed})")
    return _save(fig, os.path.join(out_root, "figures", "image_samples.png"))


@torch.no_grad()
def fig_audio_examples(out_root, cfg, ctx, device, seed):
    js, jm = Job("audio", "spiking", "poisson", seed), Job("audio", "matched", "poisson", seed)
    if not (_have(out_root, js) and _have(out_root, jm)):
        return None
    ms, mm = load_job_model(js, cfg, out_root, device), load_job_model(jm, cfg, out_root, device)
    cor = build_corruption("poisson", cfg, device)
    x0 = ctx.audio[1][:3].to(device)
    torch.manual_seed(seed)
    t = torch.full((3,), int(cfg.aud_T * 0.7), device=device, dtype=torch.long)
    noisy, _ = cor.corrupt(x0, t, device)
    fig, ax = plt.subplots(3, 2, figsize=(13, 7), sharey=True)
    for i in range(3):
        for j, (lab, m) in enumerate((("Spiking", ms), ("Non-spiking (matched)", mm))):
            den = (noisy - m(noisy, t)).clamp(0, 1)
            ax[i, j].plot(x0[i].cpu(), color=C_CLEAN, lw=1.1, label="clean")
            ax[i, j].plot(noisy[i].cpu(), color=C_NOISY, lw=0.6, alpha=0.6, label="noisy")
            ax[i, j].plot(den[i].cpu(), color=C_ANN if j else C_SPK, lw=1.1, label="denoised")
            if i == 0:
                ax[i, j].set_title(lab)
                ax[i, j].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Audio denoising (Poisson, t={int(cfg.aud_T * 0.7)}, seed {seed})")
    return _save(fig, os.path.join(out_root, "figures", "audio_examples.png"))


@torch.no_grad()
def fig_temporal(out_root, cfg, ctx, device, seed):
    j = Job("audio", "spiking", "poisson", seed)
    if not _have(out_root, j):
        return None
    m = load_job_model(j, cfg, out_root, device)
    cor = build_corruption("poisson", cfg, device)
    T = cfg.aud_T
    ts = sorted({0, T // 8, T // 4, T // 2, (3 * T) // 4, T - 1})
    x0 = ctx.audio[1][:1].to(device)
    torch.manual_seed(seed)
    fig, ax = plt.subplots(2, len(ts), figsize=(3 * len(ts), 5), sharey=True)
    for c, s in enumerate(ts):
        t = torch.full((1,), s, device=device, dtype=torch.long)
        noisy, _ = cor.corrupt(x0, t, device)
        den = (noisy - m(noisy, t)).clamp(0, 1)
        ax[0, c].plot(x0[0].cpu(), color=C_CLEAN, alpha=0.5, lw=1)
        ax[0, c].plot(noisy[0].cpu(), color=C_NOISY, lw=0.7)
        ax[0, c].set_title(f"t = {s}")
        ax[1, c].plot(x0[0].cpu(), color=C_CLEAN, alpha=0.5, lw=1)
        ax[1, c].plot(den[0].cpu(), color=C_SPK, lw=1)
    ax[0, 0].set_ylabel("noisy")
    ax[1, 0].set_ylabel("denoised")
    fig.suptitle("Timestep conditioning: denoising across the noise schedule (blue = clean)")
    return _save(fig, os.path.join(out_root, "figures", "temporal_denoising.png"))


@torch.no_grad()
def fig_generated(out_root, cfg, ctx, device, seed):
    j = Job("audio", "spiking", "poisson", seed)
    if not _have(out_root, j):
        return None
    m = load_job_model(j, cfg, out_root, device)
    d = PoissonDiffusion(cfg.aud_T, cfg.poisson_scale, cfg.noise_floor_rate, device)
    torch.manual_seed(seed)
    gen = d.sample(m, (4, cfg.aud_len), device, mode="exact").cpu()
    real = ctx.audio[1][:4]
    fig, ax = plt.subplots(4, 2, figsize=(12, 7), sharey=True)
    for i in range(4):
        ax[i, 0].plot(real[i], color=C_CLEAN, lw=0.9)
        ax[i, 1].plot(gen[i], color=C_SPK, lw=0.9)
    ax[0, 0].set_title("real test clips")
    ax[0, 1].set_title("generated from noise (exact reverse kernel)")
    fig.suptitle("Unconditional generation — qualitative only; no generative-quality metric is claimed")
    torch.save(gen, os.path.join(out_root, "results", "generated_samples.pt"))
    return _save(fig, os.path.join(out_root, "figures", "generated_samples.png"))


def fig_loss_curves(out_root, cfg=None):
    """Training-loss curves read from results/loss/*.csv, so jobs that are still running (or were
    interrupted) appear too. One thin line per seed."""
    from src.progress import read_all_losses
    rows = read_all_losses(out_root)
    panels = [("Image (MNIST, Gaussian DDPM)", lambda r: r["domain"] == "image", "arch"),
              ("Audio, Poisson corruption: all architectures",
               lambda r: r["domain"] == "audio" and r["corruption"] == "poisson", "arch"),
              ("Audio, spiking model: corruption type",
               lambda r: r["domain"] == "audio" and r["arch"] == "spiking", "corruption")]
    fixed = {"spiking": "#7F77DD", "nonspiking": "#1D9E75", "matched": "#1D9E75", "unet": "#4C72B0",
             "unet_matched": "#5BB7D9", "dilated": "#DD8452", "tcn": "#C44E52",
             "poisson": "#7F77DD", "gaussian": "#DD8452", "bernoulli": "#4C72B0"}
    palette = ["#937860", "#8172B3", "#CCB974"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
    for a, (title, sel, key) in zip(ax, panels):
        keys = sorted({r[key] for r in rows if sel(r)})
        for i, k in enumerate(keys):
            col = fixed.get(k, palette[i % len(palette)])     # same model = same colour in every panel
            first = True
            for r in rows:
                if sel(r) and r[key] == k and r["losses"]:
                    a.plot(range(1, len(r["losses"]) + 1), r["losses"], color=col, alpha=0.75,
                           lw=1.2, label=k if first else None)
                    first = False
        a.set_title(title, fontsize=10)
        a.set_xlabel("epoch")
        a.set_ylabel("training loss (MSE)")
        if keys:
            a.set_yscale("log")
            a.legend(fontsize=8)
        else:
            a.text(0.5, 0.5, "no data yet", ha="center", va="center", transform=a.transAxes)
    fig.suptitle("Training loss (each line = one seed; updated every epoch)", y=1.03)
    return _save(fig, os.path.join(out_root, "figures", "loss_curves.png"))


def fig_summary_bars(out_root, cfg):
    R = Results(out_root, cfg)
    i_s, i_n = R.get("image", "spiking", "ddpm"), R.get("image", "nonspiking", "ddpm")
    a_s, a_m = R.get("audio", "spiking", "poisson"), R.get("audio", "matched", "poisson")
    if not (i_s or i_n or a_s or a_m):
        return None
    panels = [("Image: MSE improvement (%)", _col(i_s, "metrics", "Improvement %"), _col(i_n, "metrics", "Improvement %")),
              ("Audio: SI-SDR improvement (dB)", _col(a_s, "metrics", "SI-SDR Imp"), _col(a_m, "metrics", "SI-SDR Imp")),
              ("Audio: est. energy (µJ/sample)", _col(a_s, "efficiency", "energy_uj"), _col(a_m, "efficiency", "energy_uj"))]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, (title, v1, v2) in zip(ax, panels):
        means = [np.mean(v) if v else 0 for v in (v1, v2)]
        sds = [np.std(v, ddof=1) if len(v) > 1 else 0 for v in (v1, v2)]
        a.bar(["Spiking", "Non-spiking"], means, yerr=sds, color=[C_SPK, C_ANN], capsize=6)
        for x, v in enumerate((v1, v2)):
            a.scatter([x] * len(v), v, color="k", s=14, zorder=3)
        a.set_title(title)
    fig.suptitle("Mean ± sd across seeds (dots = individual seeds)", y=1.04)
    return _save(fig, os.path.join(out_root, "figures", "summary_bars.png"))


def make_all_figures(out_root, cfg, ctx, device, seed):
    made = []
    jobs = [("image_samples", lambda: fig_image_samples(out_root, cfg, ctx, device, seed)),
            ("audio_examples", lambda: fig_audio_examples(out_root, cfg, ctx, device, seed)),
            ("temporal", lambda: fig_temporal(out_root, cfg, ctx, device, seed)),
            ("generated", lambda: fig_generated(out_root, cfg, ctx, device, seed)),
            ("loss_curves", lambda: fig_loss_curves(out_root)),
            ("summary_bars", lambda: fig_summary_bars(out_root, cfg))]
    for name, fn in jobs:
        try:
            p = fn()
            if p:
                made.append(p)
        except Exception:
            print(f"[figures] {name} failed (non-fatal):\n{traceback.format_exc()}")
    return made
