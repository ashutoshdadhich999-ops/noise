"""Audio branch: spiking (LIF) 1-D residual denoiser and its topology-matched non-spiking twin.
Both predict the residual (noisy - clean) given the corrupted waveform and the timestep."""

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class ConvResBlock1D(nn.Module):
    """Spiking block: conv1 once (dense input), conv2 `num_steps` times (spike-fed)."""

    def __init__(self, ch, time_dim, num_steps):
        super().__init__()
        self.num_steps = num_steps
        self.time_proj = nn.Linear(time_dim, ch)
        self.conv1 = nn.Conv1d(ch, ch, 5, padding=2)
        self.norm1 = nn.GroupNorm(8, ch)
        self.lif1 = snn.Leaky(beta=0.92, spike_grad=surrogate.fast_sigmoid())
        self.conv2 = nn.Conv1d(ch, ch, 5, padding=2)
        self.norm2 = nn.GroupNorm(8, ch)
        self.lif2 = snn.Leaky(beta=0.92, spike_grad=surrogate.fast_sigmoid())

    def forward(self, x, temb):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        h = self.norm1(self.conv1(x))
        tp = self.time_proj(temb)[:, :, None]
        outs = []
        for _ in range(self.num_steps):
            spk, mem1 = self.lif1(h + tp, mem1)
            spk2, mem2 = self.lif2(self.norm2(self.conv2(spk)), mem2)
            outs.append(spk2 + x)
        return torch.stack(outs).mean(0)


class NonSpikeConvRes1D(nn.Module):
    def __init__(self, ch, time_dim):
        super().__init__()
        self.time_proj = nn.Linear(time_dim, ch)
        self.conv1 = nn.Conv1d(ch, ch, 5, padding=2)
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, 5, padding=2)
        self.norm2 = nn.GroupNorm(8, ch)
        self.act = nn.SiLU()

    def forward(self, x, temb):
        h = self.act(self.norm1(self.conv1(x)) + self.time_proj(temb)[:, :, None])
        h = self.act(self.norm2(self.conv2(h)))
        return h + x


def _tmlp(time_dim):
    return nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, time_dim), nn.SiLU())


class StrongAudioNet(nn.Module):
    def __init__(self, channels=64, time_dim=128, num_steps=8, T_audio=40):
        super().__init__()
        self.T_audio = T_audio
        self.time_mlp = _tmlp(time_dim)
        self.input = nn.Conv1d(1, channels, 7, padding=3)
        self.b1 = ConvResBlock1D(channels, time_dim, num_steps)
        self.b2 = ConvResBlock1D(channels, time_dim, num_steps)
        self.b3 = ConvResBlock1D(channels, time_dim, num_steps)
        self.out = nn.Conv1d(channels, 1, 7, padding=3)

    def forward(self, x, t):
        te = self.time_mlp((t.float() / self.T_audio).unsqueeze(-1))
        h = self.input(x.unsqueeze(1))
        h = self.b3(self.b2(self.b1(h, te), te), te)
        return self.out(h).squeeze(1)


class NonSpikeAudioNet(nn.Module):
    def __init__(self, channels=64, time_dim=128, T_audio=40):
        super().__init__()
        self.T_audio = T_audio
        self.time_mlp = _tmlp(time_dim)
        self.input = nn.Conv1d(1, channels, 7, padding=3)
        self.b1 = NonSpikeConvRes1D(channels, time_dim)
        self.b2 = NonSpikeConvRes1D(channels, time_dim)
        self.b3 = NonSpikeConvRes1D(channels, time_dim)
        self.out = nn.Conv1d(channels, 1, 7, padding=3)

    def forward(self, x, t):
        te = self.time_mlp((t.float() / self.T_audio).unsqueeze(-1))
        h = self.input(x.unsqueeze(1))
        h = self.b3(self.b2(self.b1(h, te), te), te)
        return self.out(h).squeeze(1)
