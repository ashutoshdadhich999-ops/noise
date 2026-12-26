"""Central experiment configuration.

Every cached artefact (job result, checkpoint) stores a *fingerprint* of the
hyper-parameters that produced it. If you change a setting (e.g. epochs) the
fingerprint changes and stale results/checkpoints are ignored instead of being
silently reused.
"""

import hashlib
import json
from dataclasses import dataclass, asdict, replace

# Bump when model / corruption / training code changes in a way that
# invalidates previously cached results.
CODE_VERSION = "final-1"

DEFAULT_SEEDS = (42, 123, 2024)


@dataclass(frozen=True)
class Config:
    seeds: tuple = DEFAULT_SEEDS
    split_seed: int = 0              # fixed train/test split, independent of training seeds
    synthetic: bool = False          # True only for --smoke (random data, no downloads)
    data_dir: str = "./data"

    # ---------------- image branch (MNIST) ----------------
    img_epochs: int = 12
    img_batch: int = 64
    img_T: int = 20
    img_num_steps: int = 5
    img_base_ch: int = 32
    img_lr: float = 2e-4
    img_synth_train: int = 256       # smoke only
    img_synth_test: int = 128

    # ---------------- audio branch (SpeechCommands) ----------------
    aud_epochs: int = 20
    aud_batch: int = 32
    aud_len: int = 8000              # samples (0.5 s @ 16 kHz)
    aud_sr: int = 16000
    aud_T: int = 40
    aud_num_steps: int = 8
    aud_lr: float = 3e-4
    aud_subset: int = 6000
    aud_train_frac: float = 0.85
    aud_channels: int = 64
    aud_time_dim: int = 128
    aud_synth_subset: int = 96       # smoke only

    # ---------------- corruption processes ----------------
    poisson_scale: float = 15.0
    noise_floor_rate: float = 0.05
    bernoulli_max_rate: float = 0.9

    # ---------------- evaluation ----------------
    lat_warmup: int = 3
    lat_batches: int = 10
    energy_batch: int = 16
    sparsity_batches: int = 8

    def fingerprint(self, domain: str) -> str:
        d = asdict(self)
        if domain == "image":
            keys = ["img_epochs", "img_batch", "img_T", "img_num_steps", "img_base_ch",
                    "img_lr", "synthetic", "img_synth_train", "img_synth_test"]
        else:
            keys = ["aud_epochs", "aud_batch", "aud_len", "aud_sr", "aud_T", "aud_num_steps",
                    "aud_lr", "aud_subset", "aud_train_frac", "aud_channels", "aud_time_dim",
                    "split_seed", "poisson_scale", "noise_floor_rate", "bernoulli_max_rate",
                    "synthetic", "aud_synth_subset"]
        payload = {k: d[k] for k in keys}
        payload["code_version"] = CODE_VERSION
        return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]

    @staticmethod
    def smoke(seeds=(1, 2)) -> "Config":
        """Tiny synthetic profile: exercises the WHOLE pipeline in a few minutes
        on CPU with no dataset download. Not for scientific use."""
        return Config(
            seeds=tuple(seeds), synthetic=True,
            img_epochs=1, img_batch=32, img_T=10, img_num_steps=2, img_base_ch=8,
            aud_epochs=1, aud_batch=16, aud_len=256, aud_T=10, aud_num_steps=2,
            aud_channels=16, aud_time_dim=32,
            lat_warmup=1, lat_batches=2, energy_batch=4, sparsity_batches=2,
        )

    def with_overrides(self, **kw) -> "Config":
        kw = {k: v for k, v in kw.items() if v is not None}
        return replace(self, **kw)
