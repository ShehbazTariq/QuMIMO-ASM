"""Optimize the transmit and receive modes for the channel statistics (Section 5.3).

    python scripts/simulate.py training
    uv run --no-sync --with torch python scripts/optimize_modes.py

Modes that are optimized for the statistics of the turbulence are described in
A. Belmonte and J. M. Kahn, Opt. Express 29, 43556 (2021),
https://doi.org/10.1364/OE.442797.

The modes depend on the Rytov variance, but not on the channel realization. They
are superpositions of the first 28 LG modes of each station and are optimized for
the realizations 201 to 600, which are not used for the rates in the paper:

- ASM: highest mean number of photons in Bob's four modes, which is the mean rate
  with perfect CSI. For given transmit modes, the best receive modes are
  eigenvectors, and vice versa.
- Tx precoding and Rx combining: highest mean rate with imperfect CSI and devices.
  For a gradient method, the photons are treated as distinguishable, and a photon
  from another mode has a random polarization.

The result is written to artifacts/statistical_modes.csv. The modes of the paper are
stored in data/statistical_modes.csv.
"""

import argparse

import numpy as np
import torch
from common import ROOT, STRENGTHS, load, parallel
from statistical_modes import COLUMNS

from qumimo_asm.link import CSI_RX, CSI_TX, PHOTONS
from qumimo_asm.optics import mode_indices
from qumimo_asm.strategies import MODE_SETS, Devices
from qumimo_asm.tables import write_table

STEPS, LEARNING_RATE = 250, 0.01


# ASM


def strongest(matrices):
    """Four eigenvectors of the mean of M M^dagger with the largest eigenvalues."""
    mean = np.mean(matrices @ matrices.conj().swapaxes(1, 2), axis=0)
    return np.linalg.eigh(mean)[1][:, ::-1][:, :4].copy()


def most_photons(matrices):
    """Transmit and receive modes with the highest mean number of photons in Bob's modes."""
    reverse = matrices.conj().swapaxes(1, 2)
    transmit = strongest(reverse)
    for _ in range(50):
        receive = strongest(matrices @ transmit)
        transmit = strongest(reverse @ receive)
    return transmit, receive


# Tx precoding and Rx combining


def approximate_rate(matrices):
    """Two-way rate of distinguishable photons for end-to-end matrices (output mode, photon)."""
    p = (abs(matrices) ** 2).clamp(1e-9, 1 - 1e-9)
    lost = torch.log1p(-p)
    single = p * torch.exp(lost.sum(-1, keepdim=True) - lost)
    kept = single.sum(-1)
    correct = torch.diagonal(single, dim1=-2, dim2=-1)
    fidelity = ((correct + (kept - correct) / 4) / kept).clamp(1e-9, 1 - 1e-9)
    error = 1 - fidelity
    entropy = -fidelity * torch.log2(fidelity) - error * torch.log2(error / 3)
    return (kept * torch.relu(1 - entropy)).sum(-1)


def closest_isometry(matrices):
    left, _, right = torch.linalg.svd(matrices, full_matrices=False)
    return left @ right


class MeanRate:
    """Mean approximate rate if a station chooses the best set of modes in each realization."""

    def __init__(self, matrices, devices: Devices):
        self.matrices = torch.tensor(matrices, dtype=torch.complex128)
        names = ("phases", "tx_pilots", "tx_photons", "rx_photons")
        self.phases, self.tx_pilots, self.tx_photons, self.rx_photons = (
            torch.tensor(getattr(devices, name), dtype=torch.complex128) for name in names
        )

    def _channel(self, time, transmit, receive):
        return receive.mH @ self.matrices[:, time] @ transmit

    def tx(self, transmit, receive):
        estimate = self._channel(CSI_TX, transmit, receive) @ self.tx_pilots
        estimate = estimate * self.phases[:, 0, None, :]
        channel = self._channel(PHOTONS, transmit, receive)
        beam = torch.linalg.svd(estimate)[2].mH[..., :1]
        rates = [(abs(channel @ beam) ** 2).sum((-2, -1))]
        for n in (2, 3, 4):
            for modes in MODE_SETS[n]:
                transformation = (
                    closest_isometry(estimate[:, modes]).mH @ self.tx_photons[:, :n, :n]
                )
                rates.append(approximate_rate(channel[:, modes] @ transformation))
        return torch.stack(rates).amax(0).mean()

    def rx(self, transmit, receive):
        estimate = self._channel(CSI_RX, transmit, receive) * self.phases[:, 1, None, :]
        channel = self._channel(PHOTONS, transmit, receive)
        rates = [(abs(channel) ** 2).sum(-2).amax(-1)]
        for n in (2, 3, 4):
            for modes in MODE_SETS[n]:
                transformation = closest_isometry(estimate[..., modes]) @ self.rx_photons[:, :n, :n]
                rates.append(approximate_rate(transformation.mH @ channel[..., modes]))
        return torch.stack(rates).amax(0).mean()


def ascend(rate, start):
    """Gradient ascent (Adam) from the given transmit and receive modes."""
    parameters = [
        torch.view_as_real(torch.tensor(modes, dtype=torch.complex128)).clone().requires_grad_()
        for modes in start
    ]
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS)
    for _ in range(STEPS):
        modes = [torch.linalg.qr(torch.view_as_complex(p))[0] for p in parameters]
        value = rate(*modes)
        optimizer.zero_grad()
        (-value).backward()
        optimizer.step()
        schedule.step()
    return value.item(), [m.detach().numpy() for m in modes]


def optimize(task):
    strategy, rytov = task
    torch.set_num_threads(2)
    channels = load("training", rytov)
    matrices = channels.matrices.astype(complex)
    modes = most_photons(matrices[:, CSI_TX])
    if strategy == "asm":
        return modes
    rate = getattr(MeanRate(matrices, Devices(channels.seeds, draws=1)), strategy)
    lg_modes = np.eye(matrices.shape[-1], 4), np.eye(matrices.shape[-2], 4)
    return max((ascend(rate, start) for start in (modes, lg_modes)), key=lambda x: x[0])[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=6)
    tasks = [(strategy, rytov) for rytov in STRENGTHS for strategy in ("tx", "rx", "asm")]
    rows = []
    for (strategy, rytov), result in zip(
        tasks, parallel(optimize, tasks, parser.parse_args().workers), strict=True
    ):
        for station, modes in zip(("tx", "rx"), result, strict=True):
            for (p, order), values in zip(mode_indices(6), modes, strict=True):
                parts = [part for value in values for part in (value.real, value.imag)]
                rows.append([rytov, strategy, station, p, order, *parts])
    path = ROOT / "artifacts" / "statistical_modes.csv"
    write_table(path, ["rytov_variance", "strategy", "station", "p", "l", *COLUMNS], rows)
    print(path.relative_to(ROOT))
