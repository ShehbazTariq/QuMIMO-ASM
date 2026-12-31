"""Figure 3: fidelity and reliability of the Bell pairs.

    python scripts/simulate.py turbulence
    python scripts/figure3.py

Panels a and b: data/figure3ab_fidelity.csv with the mean Bell-state fidelity and the
non-outage probability. All strategies send four photons in every channel use.

Panel c: data/figure3c_entanglement_fidelity.csv with the entanglement fidelity of two
Bell pairs for perfect CSI and ideal mode devices. The [[4,2,2]] code sends four photons,
and all other strategies send two. The values for the general CPTP maps and for the upper
bound are means of data/figure3c_general_maps.csv, see scripts/general_maps.py.
"""

import numpy as np
from common import compare, load, parallel, read_table, write_table
from figure2 import matched_modes

from qumimo_asm.intervals import bootstrap, mean_interval
from qumimo_asm.link import PHOTONS
from qumimo_asm.measures import bell_state_fidelity
from qumimo_asm.parameters import RYTOV_SWEEP, Parameters
from qumimo_asm.strategies import Comparison, Devices
from qumimo_asm.tables import column, select

STRATEGIES = ("asm", "rx", "tx", "fixed", "code")
MINIMUM_FIDELITY = 0.9
IDEAL_DEVICES = Parameters(phase_error_rad=0.0, crosstalk_db=-np.inf)


def delivered(kept, correct):
    """Mean fidelity of the pairs that Bob keeps and non-outage probability, with intervals."""
    fidelity = bootstrap(lambda q, k: q / k, correct.sum(axis=1), kept.sum(axis=1))
    supported = bell_state_fidelity(kept, correct) >= MINIMUM_FIDELITY
    return *fidelity, *bootstrap(lambda x: x, supported.mean(axis=1))


def four_photons(rytov):
    """Panels a and b."""
    comparison = compare("turbulence", rytov, draws=1)
    return [[rytov, name, *delivered(*comparison.delivered_pairs(name))] for name in STRATEGIES]


def general_maps(rytov, h):
    """Entanglement fidelity of the optimized general maps and upper bound for each realization."""
    rows = select(read_table("figure3c_general_maps.csv"), rytov_variance=rytov)
    tau = np.stack([column(rows, f"tau_{k}") for k in range(1, 5)], axis=1)
    if len(tau) != len(h) or abs(tau - matched_modes(h)).max() > 1e-4:
        raise SystemExit("data/figure3c_general_maps.csv belongs to other channel realizations.")
    return {"general": column(rows, "fidelity"), "upper_bound": column(rows, "upper_bound")}


def two_bell_pairs(rytov):
    """Panel c. The estimates are equal to the channel, and the devices have no errors."""
    channels = load("turbulence", rytov)
    h = channels.matrices[:, PHOTONS, :4]
    devices = Devices(channels.seeds, IDEAL_DEVICES, draws=1)
    comparison = Comparison(np.stack([h] * 3, axis=1), channels.siso, devices)
    values = {name: comparison.entanglement_fidelity(name) for name in STRATEGIES}
    values |= general_maps(rytov, h)
    return [[rytov, name, *mean_interval(value)] for name, value in values.items()]


if __name__ == "__main__":
    write_table(
        "figure3ab_fidelity.csv",
        ["rytov_variance", "strategy"]
        + ["fidelity", "fidelity_low", "fidelity_high"]
        + ["non_outage", "non_outage_low", "non_outage_high"],
        sum(parallel(four_photons, RYTOV_SWEEP), []),
    )
    write_table(
        "figure3c_entanglement_fidelity.csv",
        ["rytov_variance", "strategy", "entanglement_fidelity", "low", "high"],
        sum(parallel(two_bell_pairs, RYTOV_SWEEP), []),
    )
