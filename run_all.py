"""Run the WHOLE project, resumably.

    python run_all.py --out /content/drive/MyDrive/spiking_final        # real experiment
    python run_all.py --smoke                                           # 2-5 min synthetic self-test

Re-running the same command after a crash/disconnect continues where it stopped:
  * finished jobs are skipped (cached result JSON, config-fingerprint checked),
  * a half-trained job resumes from its last completed epoch,
  * results/SUMMARY.md is rewritten after every job, so a partial summary always exists.

Stages (priority order, so the most important results finish first):
  0. mathematical self-checks of the Poisson diffusion          (seconds)
  1. phase "main"      image + audio, spiking vs matched, every seed
  2. phase "baselines" U-Net / capacity-matched U-Net / Dilated / TCN, every seed
  3. phase "noise"     spiking audio under Gaussian / Bernoulli corruption, every seed
     (the Poisson row of the ablation is the main-comparison model: trained once, reused)
  4. reverse-sampler check + figures from the canonical seed     (minutes)
Multi-seed is used for every quantitative comparison; single-seed only for qualitative
figures, the reverse-sampler check and the math checks (no training randomness involved).
"""

import argparse
import dataclasses
import json
import os
import shutil
import sys
import time
import traceback

import torch

from src.aggregate import build_summary
from src.config import Config, DEFAULT_SEEDS
from src.data import DataContext
from src.jobs import PHASES, load_result, plan_by_phase, plan_jobs, run_job
from src.progress import export_combined_csv
from src.sampler_check import run_sampler_check
from src.verification import run_all_checks
from src.visualize import fig_loss_curves, fig_summary_bars, make_all_figures


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None, help="output root (use a Google Drive path on Colab)")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--phases", nargs="+", default=list(PHASES), choices=list(PHASES))
    p.add_argument("--skip-image", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny synthetic run, no downloads")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--epochs-img", type=int, default=None)
    p.add_argument("--epochs-audio", type=int, default=None)
    p.add_argument("--audio-subset", type=int, default=None)
    return p.parse_args()


def fmt_hms(sec):
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def eta_text(jobs_left, cfg, out_root, all_jobs):
    """Remaining-time estimate from the training time of finished jobs of the same kind."""
    by_kind = {}
    for j in all_jobs:
        r = load_result(out_root, j, cfg)
        if r is not None:
            by_kind.setdefault(j.kind, []).append(r["train"]["seconds"])
    total, unknown = 0.0, 0
    for j in jobs_left:
        if j.kind in by_kind:
            total += sum(by_kind[j.kind]) / len(by_kind[j.kind])
        else:
            unknown += 1
    if not by_kind:
        return "ETA: (after the first job)"
    suffix = f" (+{unknown} job(s) of not-yet-timed kinds)" if unknown else ""
    return f"ETA remaining ≈ {fmt_hms(total)}{suffix}"


def main():
    args = parse_args()
    base = Config.smoke(args.seeds or (1, 2)) if args.smoke else Config()
    cfg = base.with_overrides(
        seeds=tuple(args.seeds) if args.seeds else None,
        img_epochs=args.epochs_img, aud_epochs=args.epochs_audio, aud_subset=args.audio_subset,
        data_dir=args.data_dir)

    out_root = args.out or ("/tmp/spiking_smoke_out" if args.smoke else "./outputs")
    if args.smoke and args.out is None and os.path.exists(out_root):
        shutil.rmtree(out_root)                # smoke runs always start clean
    os.makedirs(out_root, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print("=" * 72)
    print(f"device: {device}  |  out: {out_root}  |  seeds: {list(cfg.seeds)}  |  smoke: {args.smoke}")
    print(f"phases: {args.phases}  |  img epochs {cfg.img_epochs}, audio epochs {cfg.aud_epochs}")
    print("=" * 72)

    t_start = time.time()
    res_dir = os.path.join(out_root, "results")
    os.makedirs(res_dir, exist_ok=True)

    try:                                        # provenance of this launch
        import snntorch
        info = {"started": time.strftime("%F %T"), "device": str(device),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "torch": torch.__version__, "snntorch": snntorch.__version__,
                "args": vars(args), "config": dataclasses.asdict(cfg)}
        with open(os.path.join(res_dir, "run_info.json"), "a") as f:
            f.write(json.dumps(info) + "\n")       # append: one line per (re)launch
    except Exception:
        pass

    last_fig = [0.0]

    def progress_cb():
        """After every epoch: loss CSVs always, loss figure at most once a minute."""
        try:
            export_combined_csv(out_root)
            if time.time() - last_fig[0] > 60:
                fig_loss_curves(out_root)
                last_fig[0] = time.time()
        except Exception as e:
            print(f"[progress] (non-fatal) {e}")

    def refresh_light():
        for fn in (lambda: export_combined_csv(out_root), lambda: fig_loss_curves(out_root),
                   lambda: fig_summary_bars(out_root, cfg)):
            try:
                fn()
            except Exception as e:
                print(f"[progress] (non-fatal) {e}")

    # ---------------------------------------------------------------- 0. math
    if not args.skip_verify:
        vpath = os.path.join(res_dir, "verification.json")
        if os.path.exists(vpath) and not args.smoke:
            print("[verify] already done (results/verification.json) -- skipping")
        else:
            print("[verify] Poisson-diffusion self-checks ...")
            v = run_all_checks(str(device), quick=args.smoke)
            with open(vpath, "w") as f:
                json.dump(v, f, indent=2)
            print(json.dumps(v, indent=2))
            if not v["all_pass"]:
                print("!! WARNING: a mathematical self-check FAILED -- inspect before trusting results !!")

    # ---------------------------------------------------------------- jobs
    ctx = DataContext(cfg, out_root)
    all_jobs = plan_jobs(cfg, tuple(args.phases), args.skip_image)
    todo = [j for j in all_jobs if load_result(out_root, j, cfg) is None]
    print(f"\n[plan] {len(all_jobs)} jobs total, {len(all_jobs) - len(todo)} already finished, {len(todo)} to run")

    by_phase = plan_by_phase(cfg, tuple(args.phases), args.skip_image)
    phase_of = {j: ph for ph, js in by_phase for j in js}
    phase_jobs = dict(by_phase)
    ran_in_phase, figs_done = set(), set()

    failures = []
    for k, job in enumerate(all_jobs, 1):
        remaining = [j for j in all_jobs[k - 1:] if load_result(out_root, j, cfg) is None]
        print(f"\n--- job {k}/{len(all_jobs)} | elapsed this session {fmt_hms(time.time() - t_start)} | "
              f"{eta_text(remaining, cfg, out_root, all_jobs)}")
        try:
            _, was_cached = run_job(job, cfg, ctx, out_root, device, progress_cb=progress_cb)
        except KeyboardInterrupt:
            raise
        except Exception:
            tb = traceback.format_exc()
            print(f"!! job {job.name} FAILED (continuing with the rest):\n{tb}")
            failures.append(job.name)
            with open(os.path.join(res_dir, "failures.log"), "a") as f:
                f.write(f"{time.strftime('%F %T')} {job.name}\n{tb}\n")
            continue
        if not was_cached:
            ran_in_phase.add(phase_of[job])
            build_summary(out_root, cfg, tuple(args.phases), args.skip_image)      # keep SUMMARY.md fresh
            refresh_light()                                                         # loss CSV + curves + bars
        ph = phase_of[job]
        if (ph in ran_in_phase and ph not in figs_done
                and all(load_result(out_root, j, cfg) is not None for j in phase_jobs[ph])):
            figs_done.add(ph)
            print(f"\n[figures] phase '{ph}' complete -> refreshing all figures")
            for fp_ in make_all_figures(out_root, cfg, ctx, device, cfg.seeds[0]):
                print("   saved", fp_)

    # ---------------------------------------------------------------- sampler + figures
    canon = cfg.seeds[0]
    if not args.skip_figures:
        try:
            print("\n[sampler] exact vs legacy reverse chain with the trained network ...")
            sc = run_sampler_check(out_root, cfg, ctx, device, canon)
            if sc:
                with open(os.path.join(res_dir, "sampler_check.json"), "w") as f:
                    json.dump(sc, f, indent=2)
                print(json.dumps(sc, indent=2))
        except Exception:
            print(f"[sampler] failed (non-fatal):\n{traceback.format_exc()}")
        print("\n[figures] ...")
        for p in make_all_figures(out_root, cfg, ctx, device, canon):
            print("   saved", p)

    text = build_summary(out_root, cfg, tuple(args.phases), args.skip_image)
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)
    done = [j for j in all_jobs if load_result(out_root, j, cfg) is not None]
    if failures or len(done) < len(all_jobs):
        print(f"INCOMPLETE: {len(done)}/{len(all_jobs)} jobs finished. Failed: {failures or 'none (interrupted?)'}")
        print("Re-run the same command to continue.")
        sys.exit(1)
    print(f"ALL DONE — {len(all_jobs)}/{len(all_jobs)} jobs finished in this session's {fmt_hms(time.time() - t_start)}.")
    print(f"Results : {res_dir}/SUMMARY.md   (+ summary.json, jobs/*.json)")
    print(f"Models  : {os.path.join(out_root, 'models')}/")
    print(f"Figures : {os.path.join(out_root, 'figures')}/")


if __name__ == "__main__":
    main()
