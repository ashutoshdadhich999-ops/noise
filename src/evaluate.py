"""Evaluation helpers.

Fairness guarantees:
  * every model of a given (seed, corruption) is evaluated on the SAME test clips with the SAME
    noise draw (the global RNG is re-seeded with the job seed immediately before evaluation);
  * spike rate / latency / energy are measured on CORRUPTED inputs (what the model really
    denoises), never on clean data."""

import itertools
import time
import torch
import torch.nn.functional as F
import snntorch as snn

from src.data import make_loader
from src.metrics import si_sdr, snr_fn, safe_mean


@torch.no_grad()
def eval_image(model, test_x, diff, T, device, batch, seed):
    torch.manual_seed(seed)
    model.eval()
    n_mse = d_mse = 0.0
    n = 0
    for x in make_loader(test_x, batch, False):
        x = x.to(device)
        t = torch.randint(0, T, (x.size(0),), device=device)
        noise = torch.randn_like(x)
        xt = diff.q_sample(x, t, noise)
        pred = model(xt, t)
        a = torch.sqrt(diff.alpha_bar[t])[:, None, None, None]
        b = torch.sqrt(1 - diff.alpha_bar[t])[:, None, None, None]
        x0 = ((xt - b * pred) / a.clamp(min=1e-8)).clamp(0, 1)
        bs = x.size(0)
        n_mse += F.mse_loss(xt, x).item() * bs
        d_mse += F.mse_loss(x0, x).item() * bs
        n += bs
    noisy, den = n_mse / n, d_mse / n
    return {"Noisy MSE": noisy, "Denoised MSE": den, "Improvement %": 100.0 * (noisy - den) / noisy}


@torch.no_grad()
def eval_audio(model, test_x, corruption, T, device, batch, seed):
    """Evaluation noise levels t ~ U[T//3, T): medium-to-heavy corruption."""
    torch.manual_seed(seed)
    model.eval()
    mse, sdr_n, sdr_d, snr_n, snr_d = [], [], [], [], []
    for x0 in make_loader(test_x, batch, False):
        x0 = x0.to(device)
        t = torch.randint(T // 3, T, (x0.size(0),), device=device)
        noisy, _ = corruption.corrupt(x0, t, device)
        den = (noisy - model(noisy, t)).clamp(0, 1)
        mse.append(F.mse_loss(den, x0).item())
        sdr_n += si_sdr(noisy, x0).cpu().tolist()
        sdr_d += si_sdr(den, x0).cpu().tolist()
        snr_n += snr_fn(noisy, x0).cpu().tolist()
        snr_d += snr_fn(den, x0).cpu().tolist()
    out = {"MSE": safe_mean(mse),
           "SI-SDR Noisy": safe_mean(sdr_n), "SI-SDR Den": safe_mean(sdr_d),
           "SNR Noisy": safe_mean(snr_n), "SNR Den": safe_mean(snr_d)}
    out["SI-SDR Imp"] = out["SI-SDR Den"] - out["SI-SDR Noisy"]
    out["SNR Imp"] = out["SNR Den"] - out["SNR Noisy"]
    return out


# ---- realistic (corrupted) probe batches shared by sparsity / latency / energy ----

@torch.no_grad()
def make_probe_batches(domain, test_x, corruption, cfg, device, n_batches, seed):
    torch.manual_seed(seed + 1)
    batch = cfg.img_batch if domain == "image" else cfg.aud_batch
    T = cfg.img_T if domain == "image" else cfg.aud_T
    loader = make_loader(test_x, batch, False)
    out = []
    for x in itertools.islice(itertools.cycle(loader), n_batches):
        x = x.to(device)
        t = torch.randint(0, T, (x.size(0),), device=device)
        if domain == "image":
            xt = corruption.q_sample(x, t, torch.randn_like(x))
        else:
            xt, _ = corruption.corrupt(x, t, device)
        out.append((xt, t))
    return out


@torch.no_grad()
def measure_spike_rate(model, batches):
    """Overall fraction of LIF outputs that are 1, over every neuron and every unrolled step."""
    model.eval()
    spikes = elems = 0.0

    def hook(_m, _i, out):
        nonlocal spikes, elems
        if isinstance(out, tuple):
            spikes += float(out[0].sum().item())
            elems += out[0].numel()

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, snn.Leaky)]
    for x, t in batches:
        model(x, t)
    for h in hs:
        h.remove()
    return spikes / max(elems, 1.0)


@torch.no_grad()
def measure_latency(model, batches, device, warmup, n_timed):
    """ms per sample (forward only). GPU-model dependent: compare within one session/GPU."""
    model.eval()
    times = []
    for i, (x, t) in enumerate(itertools.islice(itertools.cycle(batches), warmup + n_timed)):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x, t)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0 / x.size(0))
    m = sum(times) / len(times)
    sd = (sum((v - m) ** 2 for v in times) / len(times)) ** 0.5
    return m, sd
