"""Non-spiking audio baselines, deliberately of DIFFERENT topology from the spiking model.

Why two U-Nets: the standard U-Net (base_ch=32) has ~2.5x the parameters of the spiking /
matched model (400,577 vs 158,209), so beating it would conflate "U-shape helps" with "more
capacity helps". `unet_matched` keeps the identical U-shaped encoder-decoder + skip topology
but is sized (base_ch=20, GroupNorm(4,.)) to 171,929 parameters (1.09x). Reporting both
separates the architectural effect from the capacity effect.
Parameter counts of every model are recorded in the results."""

import torch
import torch.nn as nn


def _tmlp(time_dim):
    return nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, time_dim), nn.SiLU())


# ----------------------------------------------------------------- U-Net ---

class UNet1DBlock(nn.Module):
    def __init__(self, ch, time_dim, groups=8):
        super().__init__()
        self.time_proj = nn.Linear(time_dim, ch)
        self.conv1 = nn.Conv1d(ch, ch, 5, padding=2)
        self.norm1 = nn.GroupNorm(groups, ch)
        self.conv2 = nn.Conv1d(ch, ch, 5, padding=2)
        self.norm2 = nn.GroupNorm(groups, ch)
        self.act = nn.SiLU()

    def forward(self, x, temb):
        h = self.act(self.norm1(self.conv1(x)))
        h = h + self.time_proj(temb)[:, :, None]
        h = self.act(self.norm2(self.conv2(h)))
        return h + x


class UNet1D(nn.Module):
    """Encoder (x2 downsample) -> bottleneck -> decoder (x2 upsample) with additive skips.
    Input length must be divisible by 4."""

    def __init__(self, base_ch=32, time_dim=128, T_audio=40, groups=8):
        super().__init__()
        B = base_ch
        self.T_audio = T_audio
        self.time_mlp = _tmlp(time_dim)
        self.stem = nn.Conv1d(1, B, 7, padding=3)
        self.down1 = UNet1DBlock(B, time_dim, groups)
        self.pool1 = nn.Conv1d(B, 2 * B, 4, stride=2, padding=1)
        self.down2 = UNet1DBlock(2 * B, time_dim, groups)
        self.pool2 = nn.Conv1d(2 * B, 4 * B, 4, stride=2, padding=1)
        self.mid = UNet1DBlock(4 * B, time_dim, groups)
        self.up2 = nn.ConvTranspose1d(4 * B, 2 * B, 4, stride=2, padding=1)
        self.dec2 = UNet1DBlock(2 * B, time_dim, groups)
        self.up1 = nn.ConvTranspose1d(2 * B, B, 4, stride=2, padding=1)
        self.dec1 = UNet1DBlock(B, time_dim, groups)
        self.out = nn.Conv1d(B, 1, 7, padding=3)

    def forward(self, x, t):
        te = self.time_mlp((t.float() / self.T_audio).unsqueeze(-1))
        h0 = self.stem(x.unsqueeze(1))
        h1 = self.down1(h0, te)
        h2 = self.down2(self.pool1(h1), te)
        h3 = self.mid(self.pool2(h2), te)
        u2 = self.dec2(self.up2(h3) + h2, te)
        u1 = self.dec1(self.up1(u2) + h1, te)
        return self.out(u1).squeeze(1)


def UNet1DMatched(time_dim=128, T_audio=40):
    return UNet1D(base_ch=20, time_dim=time_dim, T_audio=T_audio, groups=4)


# ----------------------------------------------------------- Dilated CNN ---

class DilatedResBlock(nn.Module):
    def __init__(self, ch, time_dim, dilation):
        super().__init__()
        self.time_proj = nn.Linear(time_dim, ch)
        self.conv = nn.Conv1d(ch, ch, 5, padding=2 * dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, ch)
        self.act = nn.SiLU()

    def forward(self, x, temb):
        h = self.conv(x) + self.time_proj(temb)[:, :, None]
        return self.act(self.norm(h)) + x


class DilatedCNN(nn.Module):
    """WaveNet-style exponentially dilated stack (dilations 1..32)."""

    def __init__(self, ch=64, time_dim=128, T_audio=40, num_blocks=6):
        super().__init__()
        self.T_audio = T_audio
        self.time_mlp = _tmlp(time_dim)
        self.input = nn.Conv1d(1, ch, 7, padding=3)
        self.blocks = nn.ModuleList([DilatedResBlock(ch, time_dim, 2 ** i) for i in range(num_blocks)])
        self.out = nn.Conv1d(ch, 1, 7, padding=3)

    def forward(self, x, t):
        te = self.time_mlp((t.float() / self.T_audio).unsqueeze(-1))
        h = self.input(x.unsqueeze(1))
        for b in self.blocks:
            h = b(h, te)
        return self.out(h).squeeze(1)


# ------------------------------------------------------------------- TCN ---

class TCNBlock(nn.Module):
    def __init__(self, ch, time_dim, dilation, kernel_size=3):
        super().__init__()
        self.time_proj = nn.Linear(time_dim, ch)
        pad = dilation * (kernel_size - 1) // 2
        wn = nn.utils.parametrizations.weight_norm
        self.conv1 = wn(nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation))
        self.conv2 = wn(nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation))
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, temb):
        h = self.act(self.conv1(x)) + self.time_proj(temb)[:, :, None]
        h = self.dropout(h)
        return self.act(self.conv2(h)) + x


class ResidualTCN(nn.Module):
    def __init__(self, ch=64, time_dim=128, T_audio=40, num_blocks=6):
        super().__init__()
        self.T_audio = T_audio
        self.time_mlp = _tmlp(time_dim)
        self.input = nn.Conv1d(1, ch, 7, padding=3)
        self.blocks = nn.ModuleList([TCNBlock(ch, time_dim, 2 ** i) for i in range(num_blocks)])
        self.out = nn.Conv1d(ch, 1, 7, padding=3)

    def forward(self, x, t):
        te = self.time_mlp((t.float() / self.T_audio).unsqueeze(-1))
        h = self.input(x.unsqueeze(1))
        for b in self.blocks:
            h = b(h, te)
        return self.out(h).squeeze(1)


BASELINES = {
    "unet": lambda T: UNet1D(T_audio=T),
    "unet_matched": lambda T: UNet1DMatched(T_audio=T),
    "dilated": lambda T: DilatedCNN(T_audio=T),
    "tcn": lambda T: ResidualTCN(T_audio=T),
}
