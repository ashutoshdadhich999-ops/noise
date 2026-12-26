# Spiking vs Non-Spiking Residual Denoising — Technical Report

**Domain:** neuromorphic computing · spiking neural networks · diffusion models

---

## 1. Motivation

Spiking neural networks are motivated by energy efficiency (sparse, event-driven computation)
and by a natural fit to temporal signals. This project tests both claims in a controlled
setting: matched-topology spiking (LIF) and non-spiking (SiLU) residual denoisers on image and
audio, with three design choices that are usually left unexamined made into experiments:
*is the ANN baseline strong enough*, *does the noise model matter*, and *where does the energy
actually go*. The audio branch uses a Poisson-thinning diffusion process whose forward chain,
marginal and **exact reverse posterior** are derived and numerically verified here.

## 2. Models

* **Spiking residual block** – Conv → GroupNorm → LIF → Conv → GroupNorm → LIF, residual add;
  the LIF membrane is unrolled for `num_steps` (image 5, audio 8) and the output is the mean over
  steps. `conv1` runs once (dense input); `conv2` runs `num_steps` times (input = spikes).
* **Non-spiking twin** – identical block with SiLU, single pass. Same channels, same time
  conditioning, same parameter count (audio: 158,209; image: 170,145).
* **Strong audio baselines (deliberately different topology)** – 1-D U-Net, Dilated (WaveNet-style)
  CNN, Residual TCN, plus a **capacity-matched U-Net** (§5).
* Time conditioning: sinusoidal embedding + MLP (image), scalar MLP (audio), projected and added in
  every block.
* An ACT-style adaptive spiking block exists in `src/models_audio_adaptive.py` as an exploratory
  module; it is **not** used by any reported experiment.

## 3. Poisson thinning diffusion (audio)

### 3.1 Why the algebra differs from Gaussian DDPM
Gaussian diffusion combines *variances* (hence `sqrt(abar_t)`). For counts, two classical facts
(Kingman 1993) make the **rate** the additive quantity: *superposition* (`A~Pois(a), B~Pois(b)`
independent ⇒ `A+B ~ Pois(a+b)`) and *thinning* (keep each event of `N~Pois(λ)` with prob. `p`
⇒ kept `~Pois(pλ)`, discarded `~Pois((1−p)λ)`, independent). No square root appears.

### 3.2 Forward chain
Notation: `abar_0 = 1`, `ρ_t = abar_t/abar_{t−1}`, `λ_0 = x_0·scale` (clean *rate*, deterministic),
`μ = noise_floor·scale`, `Λ_t = abar_t λ_0 + (1−abar_t) μ`.

```
N_1       ~ Poisson(Λ_1)
N_t | N_{t-1} = Bin(N_{t-1}, ρ_t) + Poisson((1-ρ_t) μ)          (t ≥ 2)
marginal:  N_t | λ_0 ~ Poisson(Λ_t)                              (closed form → training)
```
The thinning step **must be Binomial on the realised count**. An early implementation used
`Poisson(ρ_t N_{t-1})`, i.e. a Poisson of a Poisson outcome, whose variance
`ρλ + ρ²λ` exceeds the correct `ρλ`; chained simulation then disagreed with the closed form
(18.6 % off in the mean, std 0.120 vs 0.069) and was caught only by the numerical check
(`src/verification.py::check_forward_chain`).

### 3.3 Index convention
`alpha_bar[s] = abar_{s+1}`, `s = 0..T−1`; the network's timestep input is `s`. Loop index
`s` ↔ math `t = s+1`; `s = 0` is the first forward step, whose predecessor is the deterministic
rate `λ_0`, so the reverse chain ends by returning the clean estimate.

### 3.4 Exact reverse posterior
**Claim.** For `t ≥ 2`
```
q(N_{t-1} | N_t, λ_0) = Bin(N_t, p_t) + Poisson((1 − ρ_t) Λ_{t-1})     (independent sum)
p_t = ρ_t Λ_{t-1} / Λ_t
```
**Proof.** By the Markov property `q(N_{t-1}|N_t,λ_0) ∝ q(N_t|N_{t-1}) q(N_{t-1}|λ_0)` with prior
`N_{t-1} ~ Pois(Λ_{t-1})`. Thin the prior: `N_{t-1} = B + D` with `B ~ Pois(ρ_t Λ_{t-1})` (kept)
and `D ~ Pois((1−ρ_t)Λ_{t-1})` (discarded), independent. The forward step gives
`N_t = B + P`, `P ~ Pois((1−ρ_t)μ)` independent of `(B, D)`; `N_t` therefore depends on `B` but not on `D`.
(i) `B` and `P` are independent Poissons with sum `N_t`, so `B | N_t ~ Bin(N_t, p_t)` with
`p_t = ρ_tΛ_{t-1} / (ρ_tΛ_{t-1} + (1−ρ_t)μ) = ρ_tΛ_{t-1}/Λ_t` (using
`ρ_tΛ_{t-1} + (1−ρ_t)μ = Λ_t`). (ii) `D` is independent of `(B,P)` hence of `N_t`, so
`D | N_t ~ Pois((1−ρ_t)Λ_{t-1})`. Since `N_{t-1} = B + D`, the claim follows. ∎

Moments: `E = p_t N_t + (1−ρ_t)Λ_{t-1}`, `Var = N_t p_t(1−p_t) + (1−ρ_t)Λ_{t-1}`. Sampling is two
independent draws (Binomial + Poisson), implemented in `PoissonDiffusion.posterior_step`.

**Sampler.** Replace `λ_0` by the network's estimate `λ̂_0 = scale · clamp(x_t − r̂_θ, 0, 1)` (the same
x_0-parameterisation DDPM uses), start from `N_T ~ Poisson(μ)`, iterate `posterior_step`, return
`x̂_0` at `s = 0`.

**Verification** (`python scripts/verify_math.py`, also run by `run_all.py`):
A. chained forward chain vs closed form (relative mean difference 0.24 %);
B. numpy Monte-Carlo of `N_{t-1} | N_t = k` vs the formula: total-variation distance ≈ 0.003–0.005 (Monte-Carlo noise level),
   versus ≥ 0.10 for the legacy approximate step that ignored `N_t`;
C. the repository's own torch code path (`posterior_step`, index convention), started from the
   true prior at a fixed clean rate, reproduces `Poisson(Λ_s)` (mean = variance = `Λ_s`) at the checked steps.

**Still approximate (stated, not hidden):** (1) `λ_0` is replaced by a learned estimate; (2) the prior
`N_T ~ Poisson(μ)` ignores the residual signal because `abar_T ≈ 0.04 ≠ 0` — measured as a small
mean offset that shrinks along the chain; (3) the network sees `clamp(N_t/scale, 0, 1)` as in
training, while the chain keeps raw counts; (4) training minimises MSE on the residual, **not**
the ELBO. Whether a multi-step chain beats single-step denoising for the trained network is an
empirical question answered in `results/sampler_check.json` (exact vs legacy vs single-step).

## 4. Energy methodology and deterministic design facts

Counts are per sample from forward hooks on every Conv/Linear call (a layer called `k` times is
counted `k` times). **Pricing is decided per layer from its real input:** if the input is a genuine
0/1 spike tensor, only *active* inputs cost anything (`MACs × active_fraction × E_AC`, silent
inputs are free, as on event-driven hardware); otherwise the layer is dense (`MACs × E_MAC`).
`E_MAC = 4.6 pJ`, `E_AC = 0.9 pJ` (32-bit, 45 nm, Horowitz 2014) — literature values for *relative*
comparison, not a hardware measurement. Only `conv2` of every spiking block reads spikes; the input
stem, every `conv1` and the output head are always dense.

Facts verified in this repository (CPU, full-size models, audio length 8000):

| model | params | × spiking | MACs (G) | of which spike-fed (G) |
|---|---|---|---|---|
| spiking (audio) | 158,209 | 1.00 | 4.431 | 3.932 |
| matched non-spiking | 158,209 | 1.00 | 0.990 | – |
| U-Net (standard) | 400,577 | **2.53** | 0.921 | – |
| U-Net (capacity-matched) | 171,929 | 1.09 | 0.361 | – |
| Dilated CNN | 182,977 | 1.16 | 0.990 | – |
| Residual TCN | 207,937 | 1.31 | 1.187 | – |
| spiking / non-spiking (image) | 170,145 each | 1.00 | 0.378 / 0.118 | – |

**Amdahl bound.** For the audio spiking model the always-dense layers cost 498.7 M MACs
(11.3 % of 4.431 G raw) = 2294 µJ; spike-fed layers cost 3.932 G · 0.9 pJ · `r` = 3539 µJ · `r`
for spike rate `r`; the matched model costs 4555 µJ. Hence

```
savings(r) = 1 − (2294 + 3539 r) / 4555
r = 0     → 49.6 %  (hard ceiling: even with ZERO spikes)
r = 0.275 → 28.3 %
r = 0.639 → 0 %     (break-even)
```
So a ≈ 72 % sparse network saves ≈ 28 %, not 72 %: the dense remainder is 70 % of the spiking
model's energy, and the 8× unrolling inflates raw compute 4.5×. To save more, the input stem /
`conv1` / output head must become spike-driven, or `num_steps` reduced. This is an architectural
consequence, not a measurement artefact; the run reports the *measured* `r` and the split.

## 5. Experimental protocol

* **Jobs & caching** (`src/jobs.py`): one job per (domain, arch, corruption, seed); results,
  checkpoints and final weights are keyed by job name and guarded by a config fingerprint.
  The spiking+Poisson model is shared by the main comparison and the noise ablation.
* **Fixed split**, independent of training seeds (all seeds/architectures see the same test
  clips); seeds vary initialisation, data order and noise. Audio: random 6000-clip subset
  (fixed generator) of SpeechCommands, first 0.5 s, per-clip min-max to [0,1], 85/15 split.
* **Paired evaluation**: same test clips and noise draw for every model of a (seed, corruption).
  Audio evaluation timesteps `t ~ U[T/3, T)`.
* **Statistics**: mean ± sample sd (ddof = 1) over 3 seeds; paired per-seed differences with sign
  consistency. No significance test is attempted at n = 3.
* **Multi-seed where quantitative claims are made**; single seed only for math checks, the
  reverse-sampler check and qualitative figures.
* **Capacity-matched U-Net.** The standard U-Net has 2.53× the spiking model's parameters, so a win
  would conflate "U-shape helps" with "more capacity helps". `unet_matched` (`base_ch=20`,
  GroupNorm(4)) keeps the identical topology at 1.09× parameters; the matched model, not the
  U-Net/Dilated/TCN, is the like-for-like comparison.
* **Noise severity confound.** Poisson, Gaussian and Bernoulli corruptions are not calibrated to
  equal severity; each row reports its input SNR, and improvement-in-dB across corruptions must not
  be read as a clean ranking of the processes.

## 6. Results

*Generated by `python run_all.py`; paste `results/SUMMARY.md` here.* (Intentionally not
hand-typed.) Interpretation guide: a gap smaller than the across-seed sd is not evidence of an
effect; compare `unet` with `unet_matched` before concluding anything about U-shape vs capacity;
read energy together with the Amdahl split.

## 7. Limitations

* Energy is an estimate from literature per-op costs, not measured on neuromorphic hardware;
  one global per-layer rule, no memory-access or leakage cost.
* The three corruptions are not equal-severity; the noise ablation is therefore descriptive.
* The exact kernel does not make the trained network exact (§3.4 list); generation is qualitative.
* Audio is a 0.5 s, min-max-scaled, rate-coded representation of a 6000-clip subset.
* n = 3 seeds; latency depends on the GPU of the session.
* Image branch is MNIST only; no natural-image or real noisy-audio evaluation.

## 8. Development log (bugs found and fixed)

| # | Problem | How it was found | Fix |
|---|---|---|---|
| 1 | Spiking vs ANN evaluated on different noise draws | code audit | same seed/noise for paired models |
| 2 | Sparsity/latency measured on clean input | code audit | measure on corrupted inputs |
| 3 | Thinning implemented as Poisson-of-Poisson (variance inflation) | verification script | Binomial thinning of the realised count |
| 4 | Energy: uniform spike-rate discount on every layer, silent inputs charged at MAC price → −247 % "savings" | first real Colab run | per-layer pricing from the real input; silent = free |
| 5 | NaN latency when test split < warm-up+timed batches | first real Colab run | cycle the loader; error on empty |
| 6 | Reverse step ignored `N_t` (TV 0.10–0.67 from the truth) | challenge to derive the exact form | exact Binomial + Poisson posterior (§3.4) |
| 7 | Standard U-Net had 2.53× the parameters | review of the baseline design | capacity-matched U-Net, params reported |
| 8 | Train/test split depended on RNG state consumed earlier, so a resumed run could evaluate on a different split | design review for resumability | dedicated split generator, fixed split |
| 9 | "First N files" subset covered only the first words alphabetically | design review | random subset with a fixed generator |
| 10 | Stale cache could be reused after changing hyper-parameters | design review | config fingerprint on results and checkpoints |

## Appendix A — preliminary results under the earlier protocol (provenance only)

Obtained before items 6–10 above (split depended on RNG state; subset = first 6000 files;
ablations single-seed; population sd). **Not comparable to the final run; kept for provenance.**
Main, 3 seeds: image MSE-improvement 94.75 ± 0.03 % (spiking) vs 95.11 ± 0.02 % (non-spiking);
audio SI-SDR improvement 7.28 ± 0.20 vs 8.19 ± 0.20 dB; spike rate 0.275; estimated energy saving
27.0 ± 0.35 %. Single-seed ablations: SI-SDR improvement Poisson 7.20 / Gaussian 7.26 / Bernoulli
5.99 dB (input SNR 3.30 / 3.97 / 0.11 dB); baselines spiking 7.19, matched 8.10, U-Net 9.54,
Dilated 8.37, TCN 6.01 dB.

## References

Ho, Jain & Abbeel (2020) *DDPM*, NeurIPS · Kingman (1993) *Poisson Processes* · Horowitz (2014)
*Computing's energy problem*, ISSCC · Eshraghian et al. (2021) snnTorch, arXiv:2109.12894 ·
Graves (2016) ACT, arXiv:1603.08983 · Bai, Kolter & Koltun (2018) TCN, arXiv:1803.01271 ·
van den Oord et al. (2016) WaveNet, arXiv:1609.03499 · Le Roux et al. (2019) SI-SDR, ICASSP.
