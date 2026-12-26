"""Job graph.

One *job* = one (domain, architecture, corruption, seed) training+evaluation. Jobs are
cached by name under <out>/results/jobs/ with a config fingerprint, and each experiment
(main comparison / baselines / noise ablation) simply *requests* jobs. A model needed by two
experiments (e.g. the spiking+Poisson model is both the main-comparison model and the
Poisson row of the noise ablation) is therefore trained exactly ONCE per seed.

Per job: train (resumable, per-epoch checkpoint) -> evaluate -> efficiency probes -> save
final weights to <out>/models/ -> write the result JSON atomically."""

import json
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.corruptions import build_corruption
from src.data import make_loader
from src.diffusion_image import Diffusion
from src.energy import count_params, estimate_energy, has_lif
from src.evaluate import (eval_audio, eval_image, make_probe_batches, measure_latency,
                          measure_spike_rate)
from src.models_audio import NonSpikeAudioNet, StrongAudioNet
from src.models_audio_baselines import BASELINES
from src.models_image import NonSpikeImgNet, StrongImgNet
from src.progress import loss_path, write_loss_csv
from src.train import audio_loss, image_loss, train

IMAGE_CORR = "ddpm"
AUDIO_ARCHS = ("spiking", "matched", "unet", "unet_matched", "dilated", "tcn")
PHASES = ("main", "baselines", "noise")


@dataclass(frozen=True)
class Job:
    domain: str       # 'image' | 'audio'
    arch: str
    corruption: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.domain}__{self.arch}__{self.corruption}__seed{self.seed}"

    @property
    def kind(self) -> str:       # used for ETA averaging
        return f"{self.domain}:{self.arch}"


def plan_by_phase(cfg, phases=PHASES, skip_image=False):
    """[(phase, [jobs...]), ...] in priority order (seed-major inside a phase)."""
    out = []
    for phase in phases:
        jobs = []
        for seed in cfg.seeds:
            if phase == "main":
                if not skip_image:
                    jobs += [Job("image", "spiking", IMAGE_CORR, seed),
                             Job("image", "nonspiking", IMAGE_CORR, seed)]
                jobs += [Job("audio", "spiking", "poisson", seed),
                         Job("audio", "matched", "poisson", seed)]
            elif phase == "baselines":
                jobs += [Job("audio", a, "poisson", seed) for a in ("unet", "unet_matched", "dilated", "tcn")]
            elif phase == "noise":
                jobs += [Job("audio", "spiking", c, seed) for c in ("gaussian", "bernoulli")]
            else:
                raise ValueError(f"unknown phase {phase}")
        out.append((phase, jobs))
    return out


def plan_jobs(cfg, phases=PHASES, skip_image=False):
    seen, uniq = set(), []
    for _, jobs in plan_by_phase(cfg, phases, skip_image):
        for j in jobs:                 # de-duplicate, keep order
            if j not in seen:
                seen.add(j)
                uniq.append(j)
    return uniq


# --------------------------------------------------------------- paths ----

def paths(out_root, job):
    return {
        "result": os.path.join(out_root, "results", "jobs", f"{job.name}.json"),
        "ckpt": os.path.join(out_root, "checkpoints", f"{job.name}.pt"),
        "model": os.path.join(out_root, "models", f"{job.name}.pt"),
    }


def build_model(job, cfg, device):
    if job.domain == "image":
        if job.arch == "spiking":
            m = StrongImgNet(cfg.img_base_ch, cfg.img_num_steps)
        elif job.arch == "nonspiking":
            m = NonSpikeImgNet(cfg.img_base_ch)
        else:
            raise ValueError(job.arch)
    else:
        if job.arch == "spiking":
            m = StrongAudioNet(cfg.aud_channels, cfg.aud_time_dim, cfg.aud_num_steps, cfg.aud_T)
        elif job.arch == "matched":
            m = NonSpikeAudioNet(cfg.aud_channels, cfg.aud_time_dim, cfg.aud_T)
        elif job.arch in BASELINES:
            m = BASELINES[job.arch](cfg.aud_T)
        else:
            raise ValueError(job.arch)
    return m.to(device)


def load_job_model(job, cfg, out_root, device):
    """Rebuild a finished job's model from its saved final weights (used by figures)."""
    m = build_model(job, cfg, device)
    m.load_state_dict(torch.load(paths(out_root, job)["model"], map_location=device))
    return m.eval()


def load_result(out_root, job, cfg, verbose=False):
    p = paths(out_root, job)["result"]
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            r = json.load(f)
    except Exception:
        return None
    if r.get("fingerprint") != cfg.fingerprint(job.domain):
        if verbose:
            print(f"[cache] {job.name}: config changed since this result was produced -> recomputing")
        return None
    return r


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _efficiency(model, probes, cfg, device):
    x, t = probes[0]
    e = estimate_energy(model, x[: cfg.energy_batch], t[: cfg.energy_batch])
    eff = {
        "params": count_params(model),
        "macs": e.total_macs,
        "macs_spike_fed": e.spike_fed_macs,
        "acs": e.total_acs,
        "energy_uj": e.energy_uj,
        "energy_dense_uj": e.dense_pj / 1e6,
        "energy_spike_uj": e.spike_pj / 1e6,
    }
    if has_lif(model):
        eff["spike_rate"] = measure_spike_rate(model, probes[: cfg.sparsity_batches])
    lat, lat_sd = measure_latency(model, probes, device, cfg.lat_warmup, cfg.lat_batches)
    eff["latency_ms"], eff["latency_std_ms"] = lat, lat_sd
    return eff


# ----------------------------------------------------------------- run ----

def run_job(job, cfg, ctx, out_root, device, progress_cb=None):
    cached = load_result(out_root, job, cfg, verbose=True)
    if cached is not None:
        print(f"[skip]  {job.name} (cached)")
        lp = loss_path(out_root, job.name)
        if not os.path.exists(lp):                     # result produced before CSV logging existed
            write_loss_csv(lp, cached["train"]["history"], cached["train"]["epochs"])
        return cached, True

    p = paths(out_root, job)
    fp = cfg.fingerprint(job.domain)
    lcsv = loss_path(out_root, job.name)
    seed_everything(job.seed)
    model = build_model(job, cfg, device)
    print(f"\n[job]   {job.name} | params {count_params(model):,}")

    if job.domain == "image":
        train_x, test_x = ctx.image
        diff = Diffusion(cfg.img_T, device)
        loader = make_loader(train_x, cfg.img_batch, True, job.seed)
        hist, secs = train(model, loader, image_loss(diff, cfg.img_T), cfg.img_epochs, cfg.img_lr,
                           device, job.name, p["ckpt"], fp, loss_csv=lcsv, on_epoch=progress_cb)
        metrics = eval_image(model, test_x, diff, cfg.img_T, device, cfg.img_batch, job.seed)
        n_probe = max(cfg.lat_warmup + cfg.lat_batches, cfg.sparsity_batches)
        probes = make_probe_batches("image", test_x, diff, cfg, device, n_probe, job.seed)
        epochs = cfg.img_epochs
    else:
        train_x, test_x = ctx.audio
        corruption = build_corruption(job.corruption, cfg, device)
        loader = make_loader(train_x, cfg.aud_batch, True, job.seed)
        hist, secs = train(model, loader, audio_loss(corruption, cfg.aud_T), cfg.aud_epochs, cfg.aud_lr,
                           device, job.name, p["ckpt"], fp, loss_csv=lcsv, on_epoch=progress_cb)
        metrics = eval_audio(model, test_x, corruption, cfg.aud_T, device, cfg.aud_batch, job.seed)
        n_probe = max(cfg.lat_warmup + cfg.lat_batches, cfg.sparsity_batches)
        probes = make_probe_batches("audio", test_x, corruption, cfg, device, n_probe, job.seed)
        epochs = cfg.aud_epochs

    eff = _efficiency(model, probes, cfg, device)

    os.makedirs(os.path.dirname(p["model"]), exist_ok=True)
    torch.save(model.state_dict(), p["model"])

    result = {
        "job": job.name, "domain": job.domain, "arch": job.arch,
        "corruption": job.corruption, "seed": job.seed,
        "fingerprint": fp, "metrics": metrics, "efficiency": eff,
        "train": {"epochs": epochs, "seconds": secs, "history": hist},
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    _write_json(p["result"], result)
    short = {k: round(v, 4) for k, v in metrics.items()}
    print(f"[done]  {job.name} | {short} | train {secs / 60:.1f} min")
    return result, False
