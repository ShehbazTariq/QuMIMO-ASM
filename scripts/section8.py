"""Numbers of Section 8.3 that show how much the results depend on two choices.

    python scripts/simulate.py turbulence
    python scripts/section8.py

- The transformation of the modes is the unitary matrix that is closest to the
  estimated channel. Here it is only the start of a numerical optimization in each
  channel realization, for the predicted aggregate rate or for the predicted mean
  Bell-state fidelity.
- Bob assigns the same flag to empty modes and to modes with several photons. Here he
  uses separate flags.

Table: data/section8_numbers.csv
"""

import numpy as np
from common import STRENGTHS, load, parallel, write_table
from scipy.linalg import expm
from scipy.optimize import minimize

from qumimo_asm import photons
from qumimo_asm.intervals import mean_interval, relative_gain
from qumimo_asm.link import PHOTONS
from qumimo_asm.measures import (
    bell_state_fidelity,
    non_outage,
    pair_statistics,
    two_way_rate,
    weighted_entropy,
)
from qumimo_asm.photons import dagger, pair_probabilities
from qumimo_asm.strategies import NAMES, AdaptiveLink, Comparison, Devices

ROWS, COLUMNS = np.tril_indices(4, -1)
STEP = 1e-6


def rotation(x):
    """Unitary matrices for the last axis of x with 12 real parameters."""
    generator = np.zeros((*x.shape[:-1], 4, 4), dtype=complex)
    generator[..., ROWS, COLUMNS] = x[..., :6] + 1j * x[..., 6:]
    return expm(generator - dagger(generator))


def mean_bell_state_fidelity(probabilities):
    return bell_state_fidelity(*pair_statistics(probabilities)).mean(axis=-1)


class OptimizedLink(AdaptiveLink):
    """The stations optimize their transformations for the end-to-end matrix that they expect."""

    objective = staticmethod(two_way_rate)

    def _transformation(self, estimate, station):
        start = super()._transformation(estimate, station)
        result = np.empty_like(start)
        for index in np.ndindex(start.shape[:-2]):
            result[index] = self._optimize(start[index], estimate[index], station)
        return result

    def _optimize(self, start, estimate, station):
        steps = np.vstack([np.zeros(12), STEP * np.eye(12)])

        def loss(x):
            modes = (start @ rotation(x + steps))[..., : estimate.shape[-1]]
            expected = dagger(modes) @ estimate
            expected = dagger(expected) if station == "tx" else expected
            values = -self.objective(pair_probabilities(expected))
            return values[0], (values[1:] - values[0]) / STEP

        options = {"maxiter": 20, "gtol": 1e-3}
        best = minimize(loss, np.zeros(12), jac=True, method="BFGS", options=options)
        return start @ rotation(best.x)


class OptimizedFidelity(OptimizedLink):
    objective = staticmethod(mean_bell_state_fidelity)


def optimized(task):
    """One strategy at one Rytov variance, with the closest and with the optimized matrices."""
    strategy, rytov, link = task
    channels = load("turbulence", rytov)
    devices = Devices(channels.seeds, draws=1)
    closest = Comparison(channels.matrices[:, :, :4], channels.siso, devices)
    result = Comparison(channels.matrices[:, :, :4], channels.siso, devices)
    result.adaptive = link(result.matrices, devices)
    if link is OptimizedFidelity:
        name = f"{NAMES[strategy]} optimized for the Bell-state fidelity: non-outage probability"
        return [name, rytov, non_outage(*result.delivered_pairs(strategy))]
    rates = result.performance(strategy).rate, closest.performance(strategy).rate
    name = f"{NAMES[strategy]} optimized for the rate: change of the rate"
    return [name, rytov, *relative_gain(*rates), "%"]


def rate_with_separate_flags(h):
    """Two-way rate if Bob uses separate flags for empty modes and modes with several photons."""
    h = photons.contraction(h)
    n = h.shape[-1]
    order, lost_light = photons._photon_orders(n), photons._lost_light(h, n)
    rate = 0
    for kept in photons.kept_sets(n)[:-1]:
        weights = {}
        for lost, (modes, factors) in photons._arrivals(n, kept).items():
            for slots, factor in zip(modes, factors, strict=True):
                amplitude = h[..., slots, order[:, : n - lost]].prod(axis=-1)
                pairs = factor * amplitude[..., :, None] * amplitude[..., None, :].conj()
                several = frozenset(slots[len(kept) :])
                weights[several] = weights.get(several, 0) + pairs * lost_light[lost]
        for value in weights.values():
            table = photons._pair_table(n, kept)
            p = np.maximum(value.real.reshape(*h.shape[:-2], -1) @ table, 0)
            rate = rate + np.maximum(0, len(kept) * p.sum(axis=-1) - weighted_entropy(p))
    return rate


def separate_flags(rytov):
    channels = load("turbulence", rytov)
    matrices = channels.matrices[:, :, :4]
    link = AdaptiveLink(matrices, Devices(channels.seeds, draws=1))
    rows = []
    for strategy in ("fixed", "tx", "rx", "asm"):
        if strategy == "fixed":
            h = matrices[:, PHOTONS]
        else:
            h = link.transmission(strategy, 4).matrices[0]
        change = rate_with_separate_flags(h) - two_way_rate(pair_probabilities(h))
        name = f"{NAMES[strategy]} with four photons: change of the rate with separate flags"
        rows.append([name, rytov, *mean_interval(change), "ebits per channel use"])
    return rows


if __name__ == "__main__":
    tasks = [
        (strategy, rytov, link)
        for link in (OptimizedLink, OptimizedFidelity)
        for strategy in ("tx", "rx", "asm")
        for rytov in STRENGTHS
    ]
    rows = parallel(optimized, tasks)
    flags = sum(parallel(separate_flags, STRENGTHS), [])
    rows += sorted(flags, key=lambda row: row[0])
    rows = [["8.3", *row, *[None] * (6 - len(row))] for row in rows]
    write_table(
        "section8_numbers.csv",
        ["section", "quantity", "rytov_variance", "value", "low", "high", "unit"],
        rows,
    )
