"""Data loading.

Design decisions (all deliberate):
  * The train/test split is produced by a dedicated generator seeded with
    `cfg.split_seed`, NOT by the training seed. All seeds, architectures and
    corruption types are therefore evaluated on exactly the same test clips,
    and resuming after a disconnect can never change the split.
  * Audio is decoded ONCE into an in-memory tensor and cached on disk (put
    the cache dir on Google Drive and a new Colab session skips the 2.3 GB
    download and the decoding entirely).
  * Audio subset = random sample over ALL SpeechCommands clips (fixed
    generator), not "the first N files" (which would only cover the first few
    words alphabetically).
"""

import os
import torch
from torch.utils.data import DataLoader, Dataset


class TensorOnly(Dataset):
    """Dataset over a single tensor; yields the sample itself (no label)."""

    def __init__(self, x: torch.Tensor):
        self.x = x

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, i):
        return self.x[i]


def make_loader(x: torch.Tensor, batch: int, shuffle: bool, seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorOnly(x), batch_size=batch, shuffle=shuffle, generator=g,
                      num_workers=0, drop_last=False)


# ------------------------------------------------------------------ image --

def load_image_data(cfg):
    """Returns (train_x, test_x): float tensors in [0,1], shape (N, 1, 28, 28)."""
    if cfg.synthetic:
        g = torch.Generator().manual_seed(123)

        def blobs(n):
            x = torch.rand(n, 1, 28, 28, generator=g)
            x = torch.nn.functional.avg_pool2d(x, 5, stride=1, padding=2)
            lo = x.amin(dim=(1, 2, 3), keepdim=True)
            hi = x.amax(dim=(1, 2, 3), keepdim=True)
            return (x - lo) / (hi - lo + 1e-8)

        return blobs(cfg.img_synth_train), blobs(cfg.img_synth_test)

    from torchvision import datasets  # lazy: not needed for smoke tests
    tr = datasets.MNIST(cfg.data_dir, train=True, download=True)
    te = datasets.MNIST(cfg.data_dir, train=False, download=True)
    return (tr.data.float().div(255).unsqueeze(1), te.data.float().div(255).unsqueeze(1))


# ------------------------------------------------------------------ audio --

def _minmax(wav: torch.Tensor) -> torch.Tensor:
    return (wav - wav.min()) / (wav.max() - wav.min() + 1e-8)


def _synthetic_audio(n: int, L: int, seed: int = 321) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, L)
    f = 2 + 20 * torch.rand(n, 3, generator=g)
    ph = 6.283 * torch.rand(n, 3, generator=g)
    c = 0.3 + 0.4 * torch.rand(n, 1, generator=g)
    env = torch.exp(-((t[None] - c) / 0.25) ** 2)
    x = sum(torch.sin(6.283 * f[:, k:k + 1] * t[None] + ph[:, k:k + 1]) / (k + 1) for k in range(3))
    x = x * env
    lo = x.amin(dim=1, keepdim=True)
    hi = x.amax(dim=1, keepdim=True)
    return (x - lo) / (hi - lo + 1e-8)


def load_audio_data(cfg, cache_dir: str):
    """Returns (train_x, test_x): float tensors in [0,1], shape (N, L)."""
    if cfg.synthetic:
        x = _synthetic_audio(cfg.aud_synth_subset, cfg.aud_len)
    else:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(
            cache_dir,
            f"audio_n{cfg.aud_subset}_L{cfg.aud_len}_sr{cfg.aud_sr}_s{cfg.split_seed}.pt")
        if os.path.exists(cache):
            x = torch.load(cache)
            print(f"[data] loaded cached audio {tuple(x.shape)} from {cache}")
        else:
            import torchaudio  # lazy
            print("[data] building audio cache (one-off; downloads SpeechCommands ~2.3 GB) ...")
            base = torchaudio.datasets.SPEECHCOMMANDS(cfg.data_dir, download=True)
            g = torch.Generator().manual_seed(cfg.split_seed)
            idx = torch.randperm(len(base), generator=g)[: cfg.aud_subset]
            clips = []
            for k, i in enumerate(idx.tolist()):
                wav, sr0, *_ = base[i]
                if sr0 != cfg.aud_sr:
                    wav = torchaudio.functional.resample(wav, sr0, cfg.aud_sr)
                wav = wav.mean(0)
                if wav.shape[0] < cfg.aud_len:
                    wav = torch.nn.functional.pad(wav, (0, cfg.aud_len - wav.shape[0]))
                else:
                    wav = wav[: cfg.aud_len]
                clips.append(_minmax(wav))
                if (k + 1) % 1000 == 0:
                    print(f"[data]   decoded {k + 1}/{len(idx)}")
            x = torch.stack(clips)
            torch.save(x, cache)
            print(f"[data] cached to {cache}")

    n_train = int(cfg.aud_train_frac * x.shape[0])
    g = torch.Generator().manual_seed(cfg.split_seed + 1)
    perm = torch.randperm(x.shape[0], generator=g)
    x = x[perm]
    return x[:n_train].contiguous(), x[n_train:].contiguous()


class DataContext:
    """Lazy holder so image/audio data are only built when a job needs them."""

    def __init__(self, cfg, out_root: str):
        self.cfg = cfg
        self.cache_dir = os.path.join(out_root, "cache")
        self._img = None
        self._aud = None

    @property
    def image(self):
        if self._img is None:
            self._img = load_image_data(self.cfg)
        return self._img

    @property
    def audio(self):
        if self._aud is None:
            self._aud = load_audio_data(self.cfg, self.cache_dir)
        return self._aud
