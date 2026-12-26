"""Self-checks of the Poisson-thinning diffusion mathematics. Every check returns a dict with a
boolean `pass`. Run standalone with `python scripts/verify_math.py`.

 A. forward   : chained Binomial-thinning transitions reproduce the closed-form marginal.
 B. posterior : Monte-Carlo law of N_{t-1} | N_t = k  equals  Bin(k, p_t) + Poisson((1-rho_t)Lambda_{t-1})
                (numpy, independent of the torch code); the legacy approximate step does not.
 C. torch     : the repo's own PoissonDiffusion.posterior_step + index convention, started from the TRUE
                prior with a fixed clean rate, reproduce Poisson(Lambda_s)  (mean == var == Lambda_s).
"""

from math import exp, lgamma, log
import numpy as np
import torch

from src.diffusion_audio_poisson import PoissonDiffusion


def check_forward_chain(device="cpu", n=20000):
    torch.manual_seed(0)
    T = 40
    d = PoissonDiffusion(T=T, scale=15.0, noise_floor_rate=0.05, device=device)
    x0 = torch.rand(n, 1, device=device)
    t_last = torch.full((n,), T - 1, dtype=torch.long, device=device)
    closed = d.q_sample_counts(x0, t_last)
    rate0 = d.alpha_bar[0] * (x0 * d.scale) + (1 - d.alpha_bar[0]) * d.mu
    c = torch.poisson(rate0.clamp(min=1e-6))
    for s in range(1, T):
        c = d.q_step_counts(c, torch.full((n,), s, dtype=torch.long, device=device))
    m1, m2 = closed.mean().item(), c.mean().item()
    s1, s2 = closed.std().item(), c.std().item()
    rel = abs(m1 - m2) / max(m1, 1e-6)
    return {"pass": bool(rel < 0.05 and abs(s1 - s2) / s1 < 0.05),
            "mean_closed": round(m1, 4), "mean_chained": round(m2, 4),
            "std_closed": round(s1, 4), "std_chained": round(s2, 4), "rel_mean_diff": round(rel, 5)}


def check_exact_posterior_numpy(M=1_500_000, seed=0):
    rng = np.random.default_rng(seed)
    T = 5
    ab = np.array([1.0, 0.85, 0.6, 0.4, 0.22, 0.10])
    mu, lam0 = 0.8, 4.0
    rho = ab[1:] / ab[:-1]
    Lam = ab * lam0 + (1 - ab) * mu
    N = np.zeros((T + 1, M), dtype=np.int64)
    N[1] = rng.poisson(Lam[1], size=M)
    for t in range(2, T + 1):
        N[t] = rng.binomial(N[t - 1], rho[t - 1]) + rng.poisson((1 - rho[t - 1]) * mu, size=M)

    def pois(k, lam):
        return np.exp(-lam + k * np.log(lam) - np.array([lgamma(x + 1) for x in k]))

    def binom(k, n, p):
        return np.array([exp(lgamma(n + 1) - lgamma(x + 1) - lgamma(n - x + 1) + x * log(p) + (n - x) * log(1 - p))
                         if 0 <= x <= n else 0.0 for x in k])

    S, worst_exact, worst_old = 40, 0.0, 1.0
    for t in (2, 3, 4, 5):
        for k in (0, 1, 3, 5):
            mask = N[t] == k
            cnt = int(mask.sum())
            if cnt < 10000:
                continue
            emp = np.bincount(N[t - 1][mask], minlength=S)[:S] / cnt
            p = rho[t - 1] * Lam[t - 1] / Lam[t]
            ex = np.convolve(binom(np.arange(k + 1), k, p), pois(np.arange(S), (1 - rho[t - 1]) * Lam[t - 1]))[:S]
            old = pois(np.arange(S), Lam[t - 1])
            worst_exact = max(worst_exact, 0.5 * np.abs(emp - ex).sum())
            worst_old = min(worst_old, 0.5 * np.abs(emp - old).sum())
    return {"pass": bool(worst_exact < 0.015 and worst_old > 0.05),
            "worst_TV_exact_formula": round(float(worst_exact), 5),
            "smallest_TV_legacy_approx": round(float(worst_old), 5)}


def check_torch_reverse_kernel(device="cpu", M=200_000, lam_fixed=6.0):
    """Uses the real PoissonDiffusion code path (posterior_step, abar indexing)."""
    torch.manual_seed(1)
    T = 40
    d = PoissonDiffusion(T=T, scale=15.0, noise_floor_rate=0.05, device=device)
    ab = d._abar_full()
    lam0 = torch.full((M, 1), lam_fixed, device=device)
    LamT = ab[T] * lam_fixed + (1 - ab[T]) * d.mu
    N = torch.poisson(torch.full((M, 1), float(LamT), device=device))        # TRUE prior at s+1 = T
    worst = 0.0
    for s in range(T - 1, 0, -1):
        N = d.posterior_step(N, lam0, s)                                     # -> N_s
        L = float(ab[s] * lam_fixed + (1 - ab[s]) * d.mu)
        if s in (30, 20, 10, 1):
            worst = max(worst, abs(N.mean().item() - L), abs(N.var().item() - L))
    return {"pass": bool(worst < 0.08), "worst_abs_err_mean_or_var_vs_Lambda_s": round(float(worst), 4)}


def run_all_checks(device="cpu", quick=False):
    out = {}
    out["A_forward_chain"] = check_forward_chain(device, 4000 if quick else 20000)
    out["B_exact_posterior_numpy"] = check_exact_posterior_numpy(300_000 if quick else 1_500_000)
    out["C_torch_reverse_kernel"] = check_torch_reverse_kernel(device, 50_000 if quick else 200_000)
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out
