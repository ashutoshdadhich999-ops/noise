"""Aggregate cached job results into results/summary.json and results/SUMMARY.md.

Conventions: mean +/- sample standard deviation (ddof=1) across seeds; "paired" differences
use the SAME seed for both models (same init seed, shuffling, test clips and noise draw), so
they are the right way to compare two architectures. With n=3 seeds no significance test is
attempted -- per-seed values and sign consistency are shown instead."""

import json
import os
import numpy as np

from src.jobs import Job, load_result, plan_jobs

ARCH_LABEL = {"spiking": "Spiking", "nonspiking": "Non-spiking (matched)", "matched": "Non-spiking (matched)",
              "unet": "U-Net (standard)", "unet_matched": "U-Net (capacity-matched)",
              "dilated": "Dilated CNN", "tcn": "Residual TCN"}


def _stat(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return {"n": 0, "mean": float("nan"), "sd": float("nan")}
    return {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}


def _fmt(v, nd=2, scale=1.0):
    s = _stat([x * scale for x in v])
    if s["n"] == 0:
        return "n/a"
    return f"{s['mean']:.{nd}f} ± {s['sd']:.{nd}f}" if s["n"] > 1 else f"{s['mean']:.{nd}f} (n=1)"


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


class Results:
    def __init__(self, out_root, cfg):
        self.out_root, self.cfg = out_root, cfg

    def get(self, domain, arch, corr):
        """{seed: result} for finished jobs."""
        d = {}
        for s in self.cfg.seeds:
            r = load_result(self.out_root, Job(domain, arch, corr, s), self.cfg)
            if r is not None:
                d[s] = r
        return d


def _col(rs, section, key):
    return [r[section][key] for r in rs.values() if key in r.get(section, {})]


def _paired(ra, rb, f):
    """per-seed f(ra[s], rb[s]) over seeds present in both."""
    return [f(ra[s], rb[s]) for s in sorted(set(ra) & set(rb))]


def _paired_line(label, diffs, nd=2, lower_is_bad_text="spiking lower"):
    if not diffs:
        return f"- {label}: n/a"
    neg = sum(1 for d in diffs if d < 0)
    vals = ", ".join(f"{d:+.{nd}f}" for d in diffs)
    return (f"- {label}: per-seed [{vals}] → mean {np.mean(diffs):+.{nd}f}; "
            f"negative in {neg}/{len(diffs)} seeds")


def build_summary(out_root, cfg, phases=("main", "baselines", "noise"), skip_image=False):
    R = Results(out_root, cfg)
    summary, md = {"seeds": list(cfg.seeds)}, []

    # ------------------------------------------------------------ progress
    jobs = plan_jobs(cfg, phases, skip_image)
    done = [j for j in jobs if load_result(out_root, j, cfg) is not None]
    md.append("# Results summary (auto-generated)\n")
    md.append(f"Seeds: {list(cfg.seeds)}  |  jobs finished: **{len(done)}/{len(jobs)}**  |  "
              f"std = sample std (ddof=1)\n")
    missing = [j.name for j in jobs if j not in set(done)]
    if missing:
        md.append(f"_Incomplete – missing {len(missing)} job(s); tables below use finished seeds only "
                  f"(see `n`)._\n")

    # ------------------------------------------------------------ image main
    img_s, img_n = R.get("image", "spiking", "ddpm"), R.get("image", "nonspiking", "ddpm")
    if img_s or img_n:
        md.append("\n## 1. Main comparison — image (MNIST, Gaussian DDPM)\n")
        rows = []
        for lab, rs in (("Spiking", img_s), ("Non-spiking (matched)", img_n)):
            rows.append([lab, len(rs), _fmt(_col(rs, "metrics", "Noisy MSE"), 5),
                         _fmt(_col(rs, "metrics", "Denoised MSE"), 5),
                         _fmt(_col(rs, "metrics", "Improvement %"), 2),
                         f"{int(np.mean(_col(rs, 'efficiency', 'params'))):,}" if rs else "n/a",
                         _fmt(_col(rs, "efficiency", "energy_uj"), 1),
                         _fmt(_col(rs, "efficiency", "spike_rate"), 3) if lab == "Spiking" else "–"])
        md.append(_table(["Model", "n", "Noisy MSE", "Denoised MSE", "MSE improvement %",
                          "Params", "Energy (µJ/sample)", "Spike rate"], rows))
        md.append("")
        md.append(_paired_line("Improvement % (spiking − non-spiking)",
                               _paired(img_s, img_n, lambda a, b: a["metrics"]["Improvement %"] - b["metrics"]["Improvement %"]), 3))
        md.append(_paired_line("Energy savings % (1 − E_spiking/E_nonspiking; negative = spiking costs MORE)",
                               _paired(img_s, img_n, lambda a, b: 100 * (1 - a["efficiency"]["energy_uj"] / b["efficiency"]["energy_uj"])), 1))
        summary["image"] = {"spiking": img_s and {k: _stat(_col(img_s, "metrics", k)) for k in ("Improvement %",)},
                            "nonspiking": img_n and {k: _stat(_col(img_n, "metrics", k)) for k in ("Improvement %",)}}

    # ------------------------------------------------------------ audio main
    a_s, a_m = R.get("audio", "spiking", "poisson"), R.get("audio", "matched", "poisson")
    if a_s or a_m:
        md.append("\n## 2. Main comparison — audio (SpeechCommands, Poisson diffusion)\n")
        rows = []
        for lab, rs in (("Spiking", a_s), ("Non-spiking (matched)", a_m)):
            rows.append([lab, len(rs), _fmt(_col(rs, "metrics", "MSE"), 5),
                         _fmt(_col(rs, "metrics", "SI-SDR Imp"), 2), _fmt(_col(rs, "metrics", "SNR Imp"), 2),
                         _fmt(_col(rs, "metrics", "SI-SDR Den"), 2)])
        md.append(_table(["Model", "n", "MSE", "SI-SDR improvement (dB)", "SNR improvement (dB)",
                          "SI-SDR after denoising (dB)"], rows))
        md.append("")
        md.append(_paired_line("SI-SDR improvement dB (spiking − matched)",
                               _paired(a_s, a_m, lambda a, b: a["metrics"]["SI-SDR Imp"] - b["metrics"]["SI-SDR Imp"])))
        md.append(_paired_line("SNR improvement dB (spiking − matched)",
                               _paired(a_s, a_m, lambda a, b: a["metrics"]["SNR Imp"] - b["metrics"]["SNR Imp"])))

        md.append("\n### 2b. Efficiency (audio)\n")
        rows = []
        for lab, rs in (("Spiking", a_s), ("Non-spiking (matched)", a_m)):
            rows.append([lab, f"{int(np.mean(_col(rs, 'efficiency', 'params'))):,}" if rs else "n/a",
                         _fmt(_col(rs, "efficiency", "macs"), 2, 1e-9), _fmt(_col(rs, "efficiency", "acs"), 2, 1e-9),
                         _fmt(_col(rs, "efficiency", "energy_uj"), 0),
                         _fmt(_col(rs, "efficiency", "spike_rate"), 3) if lab == "Spiking" else "–",
                         _fmt(_col(rs, "efficiency", "latency_ms"), 2)])
        md.append(_table(["Model", "Params", "MACs (G, dense-equiv.)", "ACs (G, spike-gated)",
                          "Energy est. (µJ/sample)", "Spike rate", "Latency (ms/sample)"], rows))
        md.append("")
        md.append(_paired_line("Energy savings % (1 − E_spiking/E_matched)",
                               _paired(a_s, a_m, lambda a, b: 100 * (1 - a["efficiency"]["energy_uj"] / b["efficiency"]["energy_uj"])), 1))
        if a_s:
            raw = [r["efficiency"]["macs_spike_fed"] / r["efficiency"]["macs"] for r in a_s.values()]
            dense_e = [r["efficiency"]["energy_dense_uj"] / r["efficiency"]["energy_uj"] for r in a_s.values()]
            sr = _col(a_s, "efficiency", "spike_rate")
            md.append("")
            md.append("**Amdahl effect (spiking model):** "
                      f"spike-fed layers hold {100 * np.mean(raw):.1f}% of raw MACs, and the measured spike rate is "
                      f"{100 * np.mean(sr):.1f}% (sparsity {100 * (1 - np.mean(sr)):.1f}%), yet the always-dense layers "
                      f"(input stem, conv1 of every block, output head) account for **{100 * np.mean(dense_e):.1f}%** of the "
                      "spiking model's estimated energy. Sparsity alone cannot deliver savings bigger than what the dense "
                      "remainder allows.")
        md.append("\n_Latency is wall-clock on whatever GPU the session had; compare only within this table._")
        summary["audio_main"] = {"spiking": {k: _stat(_col(a_s, "metrics", k)) for k in ("SI-SDR Imp", "SNR Imp", "MSE")},
                                 "matched": {k: _stat(_col(a_m, "metrics", k)) for k in ("SI-SDR Imp", "SNR Imp", "MSE")}}

    # ------------------------------------------------------------ noise ablation
    nz = {c: (R.get("audio", "spiking", c)) for c in ("poisson", "gaussian", "bernoulli")}
    if any(nz.values()):
        md.append("\n## 3. Noise-process ablation (spiking audio model, same architecture)\n")
        rows = []
        for c, rs in nz.items():
            rows.append([c, len(rs), _fmt(_col(rs, "metrics", "SNR Noisy"), 2), _fmt(_col(rs, "metrics", "SI-SDR Noisy"), 2),
                         _fmt(_col(rs, "metrics", "SI-SDR Den"), 2), _fmt(_col(rs, "metrics", "SI-SDR Imp"), 2),
                         _fmt(_col(rs, "metrics", "SNR Imp"), 2), _fmt(_col(rs, "metrics", "MSE"), 5)])
        md.append(_table(["Corruption", "n", "Input SNR (dB)", "Input SI-SDR (dB)", "SI-SDR after (dB)",
                          "SI-SDR improvement (dB)", "SNR improvement (dB)", "MSE"], rows))
        md.append("\n**Read with care:** the three corruptions are *not calibrated to equal severity* (see the input-SNR "
                  "column), so improvement-in-dB is confounded by how noisy each process makes the input. A difference "
                  "smaller than the across-seed std is not evidence of a real effect.")
        md.append("")
        md.append(_paired_line("SI-SDR improvement dB (poisson − gaussian)",
                               _paired(nz["poisson"], nz["gaussian"], lambda a, b: a["metrics"]["SI-SDR Imp"] - b["metrics"]["SI-SDR Imp"])))
        summary["noise"] = {c: {k: _stat(_col(rs, "metrics", k)) for k in ("SI-SDR Imp", "SNR Imp", "SNR Noisy")}
                            for c, rs in nz.items() if rs}

    # ------------------------------------------------------------ baselines
    archs = ["spiking", "matched", "unet", "unet_matched", "dilated", "tcn"]
    bl = {a: R.get("audio", a, "poisson") for a in archs}
    if sum(1 for a in archs if bl[a]) > 2:
        md.append("\n## 4. Baseline strength (audio, Poisson diffusion)\n")
        rows = []
        for a in archs:
            rs = bl[a]
            rows.append([ARCH_LABEL.get(a, a), f"{int(np.mean(_col(rs, 'efficiency', 'params'))):,}" if rs else "n/a",
                         len(rs), _fmt(_col(rs, "metrics", "MSE"), 5), _fmt(_col(rs, "metrics", "SI-SDR Imp"), 2),
                         _fmt(_col(rs, "metrics", "SNR Imp"), 2), _fmt(_col(rs, "efficiency", "macs"), 2, 1e-9),
                         _fmt(_col(rs, "efficiency", "energy_uj"), 0)])
        md.append(_table(["Model", "Params", "n", "MSE", "SI-SDR imp. (dB)", "SNR imp. (dB)", "MACs (G)", "Energy (µJ)"], rows))
        md.append("\nThe *matched* model shares the spiking model's topology; U-Net/Dilated/TCN are deliberately "
                  "different, established designs. **U-Net (standard) has ~2.5× the parameters** — compare it with "
                  "**U-Net (capacity-matched)** to separate the U-shape effect from the capacity effect.\n")
        for a in ("matched", "unet", "unet_matched", "dilated", "tcn"):
            md.append(_paired_line(f"SI-SDR improvement dB ({a} − spiking)",
                                   _paired(bl[a], bl["spiking"], lambda x, y: x["metrics"]["SI-SDR Imp"] - y["metrics"]["SI-SDR Imp"])))
        summary["baselines"] = {a: {k: _stat(_col(bl[a], "metrics", k)) for k in ("SI-SDR Imp", "SNR Imp", "MSE")}
                                for a in archs if bl[a]}

    # ------------------------------------------------------------ extra json sections
    for fname, title in (("sampler_check.json", "5. Reverse-sampler check (spiking+Poisson, seed-canonical model)"),
                         ("verification.json", "6. Mathematical self-checks")):
        p = os.path.join(out_root, "results", fname)
        if os.path.exists(p):
            with open(p) as f:
                d = json.load(f)
            md.append(f"\n## {title}\n")
            md.append("```json\n" + json.dumps(d, indent=2) + "\n```")
            summary[fname.replace(".json", "")] = d

    text = "\n".join(md) + "\n"
    os.makedirs(os.path.join(out_root, "results"), exist_ok=True)
    with open(os.path.join(out_root, "results", "SUMMARY.md"), "w") as f:
        f.write(text)
    with open(os.path.join(out_root, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return text
