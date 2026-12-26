"""
Poisson thinning diffusion for audio (spike-count) signals.

NOTATION (math time t = 1..T, abar_0 = 1)
    rho_t     = abar_t / abar_{t-1}                      per-step retain probability
    mu        = noise_floor_rate * scale                  background ("dark count") rate
    lam0      = x0 * scale                                clean RATE (deterministic)
    Lambda_t  = abar_t * lam0 + (1 - abar_t) * mu         marginal rate at time t

FORWARD CHAIN  (thinning + superposition theorems, Kingman 1993)
    N_1       ~ Poisson(Lambda_1)                         drawn directly from the clean rate
    N_t | N_{t-1} = Bin(N_{t-1}, rho_t) + Poisson((1 - rho_t) mu)       t >= 2
    marginal:  N_t | lam0 ~ Poisson(Lambda_t)             (closed form, used for training)

EXACT REVERSE POSTERIOR  (derivation: REPORT.md section 3.4; numerically verified
in src/verification.py)
    q(N_{t-1} | N_t, lam0) = Bin(N_t, p_t) + Poisson((1 - rho_t) Lambda_{t-1})   (independent sum)
    p_t = rho_t Lambda_{t-1} / Lambda_t
  Sketch: split the prior N_{t-1} ~ Poisson(Lambda_{t-1}) into kept part B ~ Poisson(rho_t
  Lambda_{t-1}) and discarded part D ~ Poisson((1-rho_t) Lambda_{t-1}) (independent, by the
  thinning theorem). N_t = B + P depends only on B, so B | N_t is Binomial(N_t, p_t) and D
  is untouched by the observation.

INDEX CONVENTION OF THIS CODE
    self.alpha_bar[s] = abar_{s+1},  s = 0..T-1   (the network's timestep input is s).
    Loop index s  <->  math t = s + 1.  s = 0 is the first forward step, whose predecessor
    is the deterministic rate lam0, so the reverse chain ends by returning x0_hat.

WHAT IS STILL APPROXIMATE (stated honestly)
    * lam0 is replaced by the network's estimate (same parameterisation as DDPM's x0-prediction).
    * the prior N_T ~ Poisson(mu) ignores the residual signal because abar_T ~ 0.04, not 0.
    * the network sees x_t = clamp(N_t/scale, 0, 1) (as in training); the chain itself keeps
      raw, unclamped counts.
"""

import torch


class PoissonDiffusion:
    def __init__(self, T: int, scale: float = 15.0, noise_floor_rate: float = 0.05,
                 device: str = "cpu"):
        self.T = T
        self.scale = scale
        self.mu = noise_floor_rate * scale
        beta = torch.linspace(1e-3, 0.15, T).to(device)
        self.alpha_bar = torch.cumprod(1.0 - beta, 0)        # abar_1 .. abar_T

    # ------------------------------------------------------------ forward --
    def _abar_full(self):
        """abar_0 .. abar_T (length T + 1, abar_0 = 1)."""
        return torch.cat([torch.ones(1, device=self.alpha_bar.device), self.alpha_bar])

    def q_sample_counts(self, x0, t):
        """Raw counts N_t ~ Poisson(Lambda_t), t given as the network index s."""
        ab = self.alpha_bar[t].view(-1, 1)
        rate = ab * (x0 * self.scale) + (1 - ab) * self.mu
        return torch.poisson(rate.clamp(min=1e-6))

    def q_sample(self, x0, t):
        return (self.q_sample_counts(x0, t) / self.scale).clamp(0, 1)

    def q_step_counts(self, counts_prev, t):
        """One chained forward transition (used only for verification):
        Binomial thinning of the REALISED count + fresh Poisson noise."""
        ab_t = self.alpha_bar[t].view(-1, 1)
        ab_prev = torch.where(t > 0, self.alpha_bar[(t - 1).clamp(min=0)],
                              torch.ones_like(self.alpha_bar[0])).view(-1, 1)
        rho = (ab_t / ab_prev.clamp(min=1e-8)).clamp(0, 1)
        n = counts_prev.round().clamp(min=0)
        thinned = torch.distributions.Binomial(
            total_count=n, probs=rho.expand_as(n).clamp(1e-6, 1 - 1e-6)).sample()
        noise = torch.poisson(((1 - rho) * self.mu).clamp(min=1e-6).expand_as(n).contiguous())
        return thinned + noise

    def corrupt(self, x0, t, device=None):
        """(noisy, residual target) for residual-prediction training."""
        xt = self.q_sample(x0, t)
        return xt, xt - x0

    # ------------------------------------------------------------ reverse --
    def posterior_step(self, N_t, lam0, s):
        """Exact sample of N_{t-1} ~ q(N_{t-1} | N_t, lam0), t = s + 1, requires s >= 1."""
        assert s >= 1, "s = 0 is handled by reverse_chain (N_0 is the deterministic rate)"
        ab = self._abar_full()
        ab_t, ab_prev = ab[s + 1], ab[s]
        rho_t = ab_t / ab_prev
        Lam_t = ab_t * lam0 + (1 - ab_t) * self.mu
        Lam_prev = ab_prev * lam0 + (1 - ab_prev) * self.mu
        p_t = (rho_t * Lam_prev / Lam_t).clamp(1e-6, 1 - 1e-6)
        kept = torch.distributions.Binomial(
            total_count=N_t.round().clamp(min=0), probs=p_t).sample()
        discarded = torch.poisson(((1 - rho_t) * Lam_prev).clamp(min=1e-8))
        return kept + discarded

    def approx_step(self, lam0, s):
        """LEGACY approximate step: draws from Poisson(Lambda_{t-1}(lam0)) and ignores N_t.
        Kept only so the exact kernel can be compared against it empirically."""
        ab_prev = self._abar_full()[s]
        return torch.poisson((ab_prev * lam0 + (1 - ab_prev) * self.mu).clamp(min=1e-6))

    @torch.no_grad()
    def reverse_chain(self, model, N, s_start, mode="exact"):
        """Run the reverse chain from raw counts N (= N_{s_start+1}) down to x0_hat.
        mode: 'exact' (Bin + Poisson posterior) or 'approx' (legacy)."""
        model.eval()
        n = N.shape[0]
        for s in range(s_start, -1, -1):
            t_idx = torch.full((n,), s, device=N.device, dtype=torch.long)
            x_t = (N / self.scale).clamp(0, 1)
            x0_hat = (x_t - model(x_t, t_idx)).clamp(0, 1)
            if s == 0:
                return x0_hat
            lam0 = x0_hat * self.scale
            N = self.posterior_step(N, lam0, s) if mode == "exact" else self.approx_step(lam0, s)

    @torch.no_grad()
    def sample(self, model, shape, device, mode="exact"):
        """Unconditional generation from the noise-floor prior."""
        N = torch.poisson(torch.full(shape, self.mu, device=device))
        return self.reverse_chain(model, N, self.T - 1, mode=mode)
