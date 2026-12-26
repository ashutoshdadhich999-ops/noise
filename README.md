# Spiking vs Non-Spiking Residual Denoising

A controlled comparison of a **spiking (LIF) neural network** and topology-matched
**non-spiking** residual denoisers, on two modalities:

* **Image** – MNIST digits, Gaussian DDPM forward process, epsilon-prediction.
* **Audio** – SpeechCommands clips, a **Poisson-thinning diffusion process** with a real
  forward Markov chain, a closed-form training marginal and an **exact reverse posterior**
  (derived in [`REPORT.md`](REPORT.md) §3, verified numerically by `src/verification.py`).

Beyond a single head-to-head, the project asks the questions a reviewer would ask:
*is the baseline strong enough? does the noise model matter? where does the energy actually go?*

| Question | Experiment |
|---|---|
| Does swapping LIF for SiLU (same topology) change quality / energy? | **main** – spiking vs matched, image + audio |
| Was the ANN baseline simply weak? | **baselines** – U-Net, *capacity-matched* U-Net, Dilated CNN, Residual TCN |
| Does the Poisson corruption matter? | **noise** – Poisson vs Gaussian vs Bernoulli, same architecture |
| Why is energy saving much smaller than the sparsity? | per-layer MAC/AC accounting + Amdahl breakdown |
| Is the reverse sampler right? | `verification.py` + empirical exact-vs-approximate chain |

## Run everything (one command, resumable)

```bash
pip install -r requirements.txt
python run_all.py --out ./outputs          # on Colab: --out /content/drive/MyDrive/spiking_final
python run_all.py --smoke                  # 1-minute synthetic self-test, no downloads
```

Re-running the **same command** after a crash / disconnect continues exactly where it stopped:
finished jobs are skipped, a half-trained job resumes from its last completed epoch, and
`results/SUMMARY.md` is rewritten after every job. Final weights of every model are saved
automatically to `models/`.

Useful flags: `--phases main baselines noise` (subset / order), `--seeds 42 123 2024`,
`--skip-image`, `--skip-figures`, `--epochs-img N`, `--epochs-audio N`.

## Experimental design

*One job* = one (domain, architecture, corruption, seed) train → evaluate → efficiency probe.
Jobs are cached by name, so a model needed by two experiments is trained **once**
(the spiking+Poisson model is both the main-comparison model and the Poisson row of the ablation).

| Phase | Jobs per seed | Seeds |
|---|---|---|
| main | image spiking, image non-spiking, audio spiking, audio matched | 3 |
| baselines | audio U-Net, U-Net (capacity-matched), Dilated, TCN | 3 |
| noise | audio spiking under Gaussian, Bernoulli (Poisson reused from main) | 3 |

* **Multi-seed (3) everywhere a quantitative comparison is claimed** – differences between
  models are often smaller than seed-to-seed variation, so single runs would be meaningless.
* **Single seed only where no training randomness is involved**: math self-checks, the
  reverse-sampler check and qualitative figures (canonical seed = first seed).
* The **train/test split is fixed** (`split_seed`), independent of the training seed: all seeds,
  architectures and corruptions are tested on the same held-out clips, and resuming can never
  change the split. Seeds vary initialisation, data order and noise draws.
* Paired evaluation: models of the same (seed, corruption) see the same test clips and the same
  noise draw. Spike rate, latency and energy are measured on **corrupted** inputs.

## Outputs (`--out`)

```
results/SUMMARY.md           paste-ready tables: mean ± sd over seeds, paired per-seed differences
results/summary.json         same numbers, machine-readable
results/jobs/*.json          one file per job (metrics, efficiency, loss history, timing)
results/loss/<job>.csv       training loss, rewritten after EVERY epoch (survives disconnects)
results/loss_history_all.csv all loss data in one table (job, domain, arch, corruption, seed, epoch, loss)
results/run_info.json        one line per (re)launch: GPU, torch/snntorch versions, config, args
results/verification.json    math self-checks      results/sampler_check.json  reverse-sampler check
models/*.pt                  final weights of every job (state_dict)
checkpoints/*.pt             per-epoch resume points          cache/  decoded audio (skips re-download)
figures/*.png                loss curves, summary bars, image/audio samples, temporal denoising, generation
logs/run_*.log               full console log of each launch (written by the Colab cell)
```

**When files appear (nothing waits for the end):** loss CSVs after every epoch; `loss_curves.png`
at most once a minute while training; `SUMMARY.md`, `summary_bars.png` and the combined loss CSV after
every finished job; the complete figure set again at the end of every phase; sampler check + final
figures at the very end.

## Repository layout

```
run_all.py                      master entry point
src/config.py                   all hyper-parameters + config fingerprint (stale-cache guard)
src/data.py                     in-memory MNIST / SpeechCommands, fixed split, synthetic smoke data
src/diffusion_image.py          DDPM forward process, time embedding
src/diffusion_audio_poisson.py  Poisson thinning diffusion, exact reverse kernel
src/corruptions.py              Gaussian / Bernoulli audio corruption + registry
src/models_image.py             spiking + matched image nets
src/models_audio.py             spiking + matched audio nets
src/models_audio_baselines.py   U-Net, capacity-matched U-Net, Dilated CNN, Residual TCN
src/models_audio_adaptive.py    exploratory ACT-style adaptive block (not in any result)
src/train.py  checkpoint.py     resumable training
src/evaluate.py  metrics.py     quality metrics, spike rate, latency
src/energy.py                   per-layer MAC/AC energy estimate
src/jobs.py  aggregate.py       job graph + aggregation
src/verification.py  sampler_check.py  visualize.py
scripts/verify_math.py          run the math self-checks stand-alone
REPORT.md                       full technical report
```

## Results

Generated by the run, not hand-typed: see `results/SUMMARY.md` (paste its tables into
[`REPORT.md`](REPORT.md) §6). Deterministic design facts that do not depend on training
(verified in this repository) are listed in REPORT §4.

## Honest limitations

* Energy numbers are an **operation-count estimate** from literature per-op costs
  (Horowitz 2014, 45 nm), not a hardware measurement; they are meaningful for *relative*
  comparison between the models here.
* The three audio corruptions are **not calibrated to equal severity**; the report shows the
  input SNR of each so improvement-in-dB is read with that confound in mind.
* The reverse kernel is exact *given* the clean rate; the network's estimate of it, the
  `N_T ~ Poisson(mu)` prior (abar_T ≈ 0.04, not 0) and the MSE training loss (not the ELBO)
  remain approximations. Generation quality is shown qualitatively only.
* Audio = first 0.5 s (8000 samples) of each clip, per-clip min-max scaled to [0, 1] and read
  as a firing-rate/intensity. A 6000-clip random subset, not full SpeechCommands.
* With n = 3 seeds no significance test is attempted; per-seed values are reported.
* Colab GPUs differ: compare latency only within one table.

## References

Ho et al. 2020 (DDPM) · Kingman 1993, *Poisson Processes* · Horowitz 2014, ISSCC ·
Eshraghian et al. 2021 (snnTorch) · Graves 2016 (ACT) · Bai et al. 2018 (TCN) ·
van den Oord et al. 2016 (WaveNet) · Le Roux et al. 2019 (SI-SDR)

MIT License.
