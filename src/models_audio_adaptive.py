"""EXPLORATORY, not used by run_all.py and not part of any reported result.

Adaptive-Computation-Time (ACT, Graves 2016) style spiking block: a learned halting unit lets
each sample use fewer internal LIF steps. This is a discrete, input-dependent step budget, NOT
a continuous-time / event-driven ODE solver. Only forward/backward smoke tests were run."""

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class AdaptiveConvResBlock1D(nn.Module):
    def __init__(self, ch, time_dim, max_steps=8, halt_threshold=0.99):
        super().__init__()
        self.max_steps, self.halt_threshold = max_steps, halt_threshold
        self.time_proj = nn.Linear(time_dim, ch)
        self.conv1 = nn.Conv1d(ch, ch, 5, padding=2)
        self.norm1 = nn.GroupNorm(8, ch)
        self.lif1 = snn.Leaky(beta=0.92, spike_grad=surrogate.fast_sigmoid())
        self.conv2 = nn.Conv1d(ch, ch, 5, padding=2)
        self.norm2 = nn.GroupNorm(8, ch)
        self.lif2 = snn.Leaky(beta=0.92, spike_grad=surrogate.fast_sigmoid())
        self.halt_proj = nn.Linear(ch, 1)
        self.last_mean_steps = None

    def forward(self, x, temb):
        mem1, mem2 = self.lif1.init_leaky(), self.lif2.init_leaky()
        h = self.norm1(self.conv1(x))
        tp = self.time_proj(temb)[:, :, None]
        B = x.shape[0]
        halting = torch.zeros(B, device=x.device)
        remainder = torch.ones(B, device=x.device)
        n_updates = torch.zeros(B, device=x.device)
        out = torch.zeros_like(x)
        for step in range(self.max_steps):
            spk, mem1 = self.lif1(h + tp, mem1)
            spk2, mem2 = self.lif2(self.norm2(self.conv2(spk)), mem2)
            step_out = spk2 + x
            p = torch.sigmoid(self.halt_proj(mem2.mean(dim=-1))).squeeze(-1)
            running = (halting < self.halt_threshold).float()
            last = float(step == self.max_steps - 1)
            newly_halted = running * (1 - last) * ((halting + p) >= self.halt_threshold).float()
            still = running * (1 - newly_halted) * (1 - last)
            w = p * still + remainder * (newly_halted + last * running)
            halting = halting + p * still
            remainder = remainder - p * still
            n_updates = n_updates + running
            out = out + w.view(B, 1, 1) * step_out
        self.last_mean_steps = n_updates.mean().item()
        return out


class AdaptiveStrongAudioNet(nn.Module):
    def __init__(self, channels=64, time_dim=128, max_steps=8, T_audio=40):
        super().__init__()
        self.T_audio = T_audio
        self.time_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, time_dim), nn.SiLU())
        self.input = nn.Conv1d(1, channels, 7, padding=3)
        self.b1 = AdaptiveConvResBlock1D(channels, time_dim, max_steps)
        self.b2 = AdaptiveConvResBlock1D(channels, time_dim, max_steps)
        self.b3 = AdaptiveConvResBlock1D(channels, time_dim, max_steps)
        self.out = nn.Conv1d(channels, 1, 7, padding=3)

    def forward(self, x, t):
        te = self.time_mlp((t.float() / self.T_audio).unsqueeze(-1))
        h = self.input(x.unsqueeze(1))
        h = self.b3(self.b2(self.b1(h, te), te), te)
        return self.out(h).squeeze(1)
