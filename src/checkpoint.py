"""Atomic checkpointing. A checkpoint is only honoured if its fingerprint matches the
current configuration, so changing hyper-parameters never resumes from stale weights."""

import os
import torch


def save_checkpoint(path, model, optimizer, scheduler, epoch, extra=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "extra": extra or {},
    }, tmp)
    os.replace(tmp, path)          # a crash mid-save can never corrupt the previous checkpoint


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cpu", fingerprint=None):
    """Returns (last_completed_epoch, extra) or None if absent / stale / unreadable."""
    if not os.path.exists(path):
        return None
    try:
        ck = torch.load(path, map_location=device, weights_only=False)
    except Exception as e:           # truncated file etc.
        print(f"[ckpt] unreadable checkpoint {path} ({e}); starting fresh")
        return None
    extra = ck.get("extra", {})
    if fingerprint is not None and extra.get("fingerprint") != fingerprint:
        print(f"[ckpt] {os.path.basename(path)}: config fingerprint changed -> ignoring old checkpoint")
        return None
    model.load_state_dict(ck["model_state"])
    if optimizer is not None and ck.get("optimizer_state") is not None:
        optimizer.load_state_dict(ck["optimizer_state"])
    if scheduler is not None and ck.get("scheduler_state") is not None:
        scheduler.load_state_dict(ck["scheduler_state"])
    return ck.get("epoch", -1), extra
