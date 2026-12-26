"""Persistence of training-loss data.

Every job writes <out>/results/loss/<job>.csv after EVERY epoch (atomic), so loss data of a job
that is still running -- or that was cut off by a disconnect -- is never lost. A combined table
<out>/results/loss_history_all.csv is rebuilt from those files after every job."""

import csv
import glob
import os


def loss_dir(out_root):
    return os.path.join(out_root, "results", "loss")


def loss_path(out_root, job_name):
    return os.path.join(loss_dir(out_root), f"{job_name}.csv")


def write_loss_csv(path, history, epochs_total=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["epoch", "loss", "epochs_total"])
        for i, l in enumerate(history, 1):
            w.writerow([i, f"{l:.8f}", epochs_total if epochs_total is not None else ""])
    os.replace(tmp, path)


def read_all_losses(out_root):
    """-> list of dicts {job, domain, arch, corruption, seed, losses}"""
    rows = []
    for p in sorted(glob.glob(os.path.join(loss_dir(out_root), "*.csv"))):
        name = os.path.splitext(os.path.basename(p))[0]
        parts = name.split("__")
        if len(parts) != 4:
            continue
        domain, arch, corr, seed = parts
        with open(p) as f:
            r = csv.DictReader(f)
            losses = [float(x["loss"]) for x in r]
        rows.append({"job": name, "domain": domain, "arch": arch, "corruption": corr,
                     "seed": int(seed.replace("seed", "")), "losses": losses})
    return rows


def export_combined_csv(out_root):
    rows = read_all_losses(out_root)
    path = os.path.join(out_root, "results", "loss_history_all.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["job", "domain", "arch", "corruption", "seed", "epoch", "loss"])
        for r in rows:
            for e, l in enumerate(r["losses"], 1):
                w.writerow([r["job"], r["domain"], r["arch"], r["corruption"], r["seed"], e, f"{l:.8f}"])
    os.replace(tmp, path)
    return path
