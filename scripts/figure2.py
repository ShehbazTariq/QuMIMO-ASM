"""Figure 2: crosstalk, loss and transmissivities of four spatial modes.

    python scripts/simulate.py turbulence
    python scripts/figure2.py

Panels a and b: data/figure2ab_fixed_modes.csv. Panel c: data/figure2c_matched_modes.csv.
"""

import numpy as np
from common import load, write_table

from qumimo_asm.intervals import mean_interval
from qumimo_asm.link import PHOTONS
from qumimo_asm.optics import mode_indices
from qumimo_asm.parameters import RYTOV_SWEEP


def fixed_modes(h):
    """Probabilities [realization, mode, outcome] of the correct mode, crosstalk and loss."""
    power = abs(h) ** 2
    correct = np.diagonal(power, axis1=1, axis2=2)
    arrived = power.sum(axis=1)
    return np.stack([correct, arrived - correct, 1 - arrived], axis=-1)


def matched_modes(h):
    """Transmissivities tau_1 >= ... >= tau_4 of the matched modes for each realization."""
    return np.linalg.svd(h, compute_uv=False) ** 2


if __name__ == "__main__":
    outcomes, transmissivities = [], []
    for rytov in RYTOV_SWEEP:
        channels = load("turbulence", rytov)
        h = channels.matrices[:, PHOTONS, :4]
        for k, values in enumerate(matched_modes(h).T, start=1):
            transmissivities.append([rytov, k, *mean_interval(values)])
        if rytov in (0.0, 2.5):
            for seed, realization in zip(channels.seeds, fixed_modes(h), strict=True):
                for mode, row in zip(mode_indices(2)[:4], realization, strict=True):
                    outcomes.append([rytov, seed, *mode, *row])
    write_table(
        "figure2ab_fixed_modes.csv",
        ["rytov_variance", "seed", "p", "l", "correct_mode", "crosstalk", "loss"],
        outcomes,
    )
    write_table(
        "figure2c_matched_modes.csv",
        ["rytov_variance", "k", "transmissivity", "low", "high"],
        transmissivities,
    )
