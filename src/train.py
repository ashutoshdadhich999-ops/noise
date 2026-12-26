"""Resumable trainer. One checkpoint per job is written after EVERY epoch (atomically);
re-running the same job resumes at the next epoch. Resumed runs are statistically equivalent
to uninterrupted ones, not bit-identical (RNG streams are not restored)."""

import time
import torch
import torch.nn.functional as F

from src.checkpoint import save_checkpoint, load_checkpoint
from src.progress import write_loss_csv


def image_loss(diff, T):
    def fn(model, x):
        t = torch.randint(0, T, (x.size(0),), device=x.device)
        noise = torch.randn_like(x)
        return F.mse_loss(model(diff.q_sample(x, t, noise), t), noise)
    return fn


def audio_loss(corruption, T):
    def fn(model, x0):
        t = torch.randint(0, T, (x0.size(0),), device=x0.device)
        noisy, target = corruption.corrupt(x0, t, x0.device)
        return F.mse_loss(model(noisy, t), target)
    return fn


def train(model, loader, loss_fn, epochs, lr, device, name, ckpt_path=None, fingerprint=None,
          loss_csv=None, on_epoch=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    start, history, elapsed_prev = 0, [], 0.0
    if ckpt_path is not None:
        res = load_checkpoint(ckpt_path, model, opt, sched, device=device, fingerprint=fingerprint)
        if res is not None:
            last, extra = res
            start = last + 1
            history = list(extra.get("history", []))
            elapsed_prev = float(extra.get("elapsed_s", 0.0))
            print(f"[resume] {name}: checkpoint at epoch {start}/{epochs}")

    if loss_csv is not None and history:
        write_loss_csv(loss_csv, history, epochs)          # keep the CSV in sync with a resumed history

    if start >= epochs:
        print(f"[resume] {name}: training already complete ({epochs} epochs)")
        return history, elapsed_prev

    t0 = time.time()
    for ep in range(start, epochs):
        e0 = time.time()
        model.train()
        total, n = torch.zeros((), device=device), 0
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            loss = loss_fn(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach()
            n += 1
        sched.step()
        mean_loss = float(total.item() / max(n, 1))
        history.append(mean_loss)
        elapsed = elapsed_prev + (time.time() - t0)
        print(f"[train] {name} | epoch {ep + 1}/{epochs} | loss {mean_loss:.5f} | "
              f"{time.time() - e0:.0f}s/epoch")
        if ckpt_path is not None:
            save_checkpoint(ckpt_path, model, opt, sched, epoch=ep,
                            extra={"history": history, "fingerprint": fingerprint, "elapsed_s": elapsed})
        if loss_csv is not None:
            write_loss_csv(loss_csv, history, epochs)      # loss data survives any disconnect
        if on_epoch is not None:
            on_epoch()
    return history, elapsed_prev + (time.time() - t0)
