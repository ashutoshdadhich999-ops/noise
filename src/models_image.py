"""Image branch: spiking (LIF) residual denoiser and a topology-matched non-spiking (SiLU)
twin. The only intended difference is the neuron model inside each residual block."""

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

from src.diffusion_image import TimeEmb


class ResBlock(nn.Module):
    """Spiking residual block. conv1 runs once (dense input); conv2 runs `num_steps` times
    because the LIF membrane state is unrolled in time (rate-coded output = mean over steps)."""

    def __init__(self, in_ch, out_ch, time_dim, num_steps):
        super().__init__()
        self.num_steps = num_steps
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.lif1 = snn.Leaky(beta=0.95, spike_grad=surrogate.fast_sigmoid())
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.lif2 = snn.Leaky(beta=0.95, spike_grad=surrogate.fast_sigmoid())
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        res = self.skip(x)
        h = self.norm1(self.conv1(x))
        temb = self.time_proj(t_emb)[:, :, None, None]
        outs = []
        for _ in range(self.num_steps):
            spk, mem1 = self.lif1(h + temb, mem1)
            spk2, mem2 = self.lif2(self.norm2(self.conv2(spk)), mem2)
            outs.append(spk2 + res)
        return torch.stack(outs).mean(0)


class NonSpikeResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x, t_emb):
        res = self.skip(x)
        h = self.norm1(self.conv1(x)) + self.time_proj(t_emb)[:, :, None, None]
        h = self.act(h)
        h = self.act(self.norm2(self.conv2(h)))
        return h + res


def _time_mlp(td):
    return nn.Sequential(TimeEmb(td), nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))


class StrongImgNet(nn.Module):
    def __init__(self, base_channels=32, num_steps=5, time_dim=64):
        super().__init__()
        c = base_channels
        self.time_mlp = _time_mlp(time_dim)
        self.enc = nn.Conv2d(1, c, 3, padding=1)
        self.b1 = ResBlock(c, c, time_dim, num_steps)
        self.b2 = ResBlock(c, 2 * c, time_dim, num_steps)
        self.b3 = ResBlock(2 * c, 2 * c, time_dim, num_steps)
        self.out = nn.Conv2d(2 * c, 1, 3, padding=1)

    def forward(self, x, t):
        te = self.time_mlp(t)
        x = self.enc(x)
        x = self.b3(self.b2(self.b1(x, te), te), te)
        return self.out(x)


class NonSpikeImgNet(nn.Module):
    def __init__(self, base_channels=32, time_dim=64):
        super().__init__()
        c = base_channels
        self.time_mlp = _time_mlp(time_dim)
        self.enc = nn.Conv2d(1, c, 3, padding=1)
        self.b1 = NonSpikeResBlock(c, c, time_dim)
        self.b2 = NonSpikeResBlock(c, 2 * c, time_dim)
        self.b3 = NonSpikeResBlock(2 * c, 2 * c, time_dim)
        self.out = nn.Conv2d(2 * c, 1, 3, padding=1)

    def forward(self, x, t):
        te = self.time_mlp(t)
        x = self.enc(x)
        x = self.b3(self.b2(self.b1(x, te), te), te)
        return self.out(x)
