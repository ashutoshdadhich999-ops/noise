"""Operation-count based energy ESTIMATE (not a hardware measurement).

Per Conv/Linear layer, MACs = output_elements * kernel_elements * in_channels / groups
(exact, per sample, counted once for EVERY call -- so the num_steps unrolling of a spiking
block's conv2 is counted num_steps times).

Per-layer pricing, decided from the layer's REAL input on the forward pass:
  * input is a genuine 0/1 spike tensor  -> event-driven: only ACTIVE inputs cost anything,
        energy = MACs * active_fraction * E_AC            (silent inputs are free)
  * otherwise (dense/continuous input)    -> energy = MACs * E_MAC     (no discount ever)
So only layers that really receive spikes (conv2 in every spiking block) are discounted;
the input stem, conv1 of every block and the output head always pay full MAC price.

E_MAC = 4.6 pJ, E_AC = 0.9 pJ : 32-bit float, 45 nm CMOS, Horowitz (2014) ISSCC. These are
literature figures used for RELATIVE comparison between the models here, not absolute power.

Amdahl effect: the always-dense layers are a small share of raw MACs but, because everything
else becomes cheap, a large share of the final energy; the report exposes that split."""

from dataclasses import dataclass, field
import torch
import torch.nn as nn
import snntorch as snn

E_MAC_PJ = 4.6
E_AC_PJ = 0.9


@dataclass
class LayerOps:
    name: str
    macs: int
    spike_fed: bool
    active_frac: float = 1.0


@dataclass
class EnergyReport:
    total_macs: int
    total_acs: int
    energy_pj: float
    dense_pj: float
    spike_pj: float
    spike_fed_macs: int = 0
    per_layer: list = field(default_factory=list)

    @property
    def energy_uj(self):
        return self.energy_pj / 1e6


def _macs(module, output):
    if isinstance(module, (nn.Conv1d, nn.Conv2d)):
        k = 1
        for s in module.kernel_size:
            k *= s
        return int(output.shape[2:].numel() * output.shape[1] * k * (module.in_channels // module.groups))
    if isinstance(module, nn.Linear):
        return int(output.shape[-1] * module.in_features)
    return 0


def _is_spike_tensor(x):
    return x.numel() > 0 and bool(torch.all((x == 0) | (x == 1)).item())


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def has_lif(model) -> bool:
    return any(isinstance(m, snn.Leaky) for m in model.modules())


@torch.no_grad()
def estimate_energy(model, sample_input, sample_t) -> EnergyReport:
    layers, hooks = [], []
    detect_spikes = has_lif(model)

    def make_hook(name):
        def hook(module, inp, out):
            x = inp[0]
            sf = detect_spikes and _is_spike_tensor(x)
            frac = float((x != 0).float().mean().item()) if sf else 1.0
            layers.append(LayerOps(name, _macs(module, out), sf, frac))
        return hook

    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    model(sample_input, sample_t)
    model.train(was_training)
    for h in hooks:
        h.remove()

    dense_pj = spike_pj = 0.0
    total_macs = total_acs = spike_fed_macs = 0
    for l in layers:
        total_macs += l.macs
        if l.spike_fed:
            spike_fed_macs += l.macs
            acs = int(l.macs * l.active_frac)
            total_acs += acs
            spike_pj += acs * E_AC_PJ
        else:
            dense_pj += l.macs * E_MAC_PJ
    return EnergyReport(total_macs, total_acs, dense_pj + spike_pj, dense_pj, spike_pj,
                        spike_fed_macs, layers)
