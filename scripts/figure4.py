"""Figure 4: aggregate rate for different turbulence strengths and photon budgets.

    python scripts/simulate.py turbulence
    python scripts/figure4.py

Panel a: data/figure4a_rates.csv with the highest mean rate of each strategy. The column
photons contains the mean number of photons at this rate, and the column setting contains
the threshold tau_min or the LG modes (numbered from 0). The file
data/figure4a_realizations.csv contains the rate in each channel realization for three
Rytov variances, and the number of photons of the strategies with CSI.

Panel b: data/figure4b_photon_budget.csv with the highest mean rate of each strategy at a
Rytov variance of 2.5 for different photon budgets, i.e., upper limits on the mean number
of photons per channel use. A strategy can alternate between two settings, or between a
setting and channel uses without photons.
"""

import numpy as np
from common import STRENGTHS, compare, parallel, write_table

from qumimo_asm.intervals import mean_interval, resampled_rows
from qumimo_asm.parameters import RYTOV_SWEEP
from qumimo_asm.strategies import STRATEGIES, rate_for_budget

WITH_CSI = ("tx", "rx", "asm")
BUDGETS = np.arange(81) / 20
BUDGET_RYTOV = 2.5
"""Rytov variance of panel b."""


def describe(performance):
    """Setting of a strategy, for example "tau_min 0.17" or "modes 0 1 2"."""
    if performance.threshold is not None:
        return f"tau_min {performance.threshold:.2f}"
    if performance.modes is not None:
        return "modes " + " ".join(map(str, performance.modes))
    return ""


def evaluate(rytov):
    """Panel a."""
    comparison = compare("turbulence", rytov)
    best = comparison.all()
    rows = []
    for strategy, chosen in best.items():
        rate = [*mean_interval(chosen.rate), chosen.photons.mean()]
        rows.append([rytov, strategy, *rate, describe(chosen)])
    realizations = []
    if rytov in STRENGTHS:
        for index in range(len(comparison.matrices)):
            rates = [best[strategy].rate[index] for strategy in STRATEGIES]
            photons = [int(best[strategy].photons[index]) for strategy in WITH_CSI]
            realizations.append([rytov, index + 1, *rates, *photons])
    return rows, realizations


def photon_budgets(strategy):
    """Panel b. The settings are chosen again for each bootstrap sample."""
    settings = compare("turbulence", BUDGET_RYTOV).settings(strategy)
    rates = np.array([setting.rate for setting in settings])
    photons = np.array([setting.photons for setting in settings])
    realizations = rates.shape[1]
    values = rate_for_budget(rates.mean(axis=1), photons.mean(axis=1), BUDGETS)
    samples = []
    for rows in resampled_rows(realizations):
        weights = np.bincount(rows, minlength=realizations) / realizations
        samples.append(rate_for_budget(rates @ weights, photons @ weights, BUDGETS))
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return [[strategy, *row] for row in zip(BUDGETS, values, low, high, strict=True)]


if __name__ == "__main__":
    rows, realizations = zip(*parallel(evaluate, RYTOV_SWEEP), strict=True)
    write_table(
        "figure4a_rates.csv",
        ["rytov_variance", "strategy", "rate", "rate_low", "rate_high", "photons", "setting"],
        sum(rows, []),
    )
    write_table(
        "figure4a_realizations.csv",
        ["rytov_variance", "seed", *STRATEGIES, *(f"photons_{s}" for s in WITH_CSI)],
        sum(realizations, []),
    )
    write_table(
        "figure4b_photon_budget.csv",
        ["strategy", "photon_budget", "rate", "rate_low", "rate_high"],
        sum(parallel(photon_budgets, STRATEGIES), []),
    )
