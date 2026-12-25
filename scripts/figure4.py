"""Figure 4: aggregate rate and rate per photon of the transmission strategies.

    python scripts/simulate.py turbulence
    python scripts/figure4.py

Table: data/figure4_rates.csv. The columns photons and fewest_photons contain the
mean number of photons at the highest rate (panel a) and the smallest mean number
for a rate within 5% of it (panel b). The column setting contains the threshold
tau_min or the LG modes (numbered from 0) with the highest mean rate.

data/figure4_realizations.csv contains the rate in each channel realization for
three Rytov variances, and the number of photons of the strategies with CSI.
"""

import numpy as np
from common import STRENGTHS, compare, parallel, write_table

from qumimo_asm.intervals import mean_interval, resampled_rows
from qumimo_asm.parameters import RYTOV_SWEEP
from qumimo_asm.strategies import STRATEGIES, fewest_photons, highest_rate

WITH_CSI = ("tx", "rx", "asm")


def rate_per_photon(options):
    """Rate per photon with its interval, and the mean number of photons, for the fewest photons."""
    if len(options) == 1:
        photons = options[0].photons.mean()
        return *(x / photons for x in mean_interval(options[0].rate)), photons
    rates = np.array([option.rate for option in options])
    photons = np.array([option.photons for option in options])
    rate, number = fewest_photons(rates.mean(axis=1), photons.mean(axis=1))
    samples = []
    for rows in resampled_rows(rates.shape[1]):
        weights = np.bincount(rows, minlength=rates.shape[1]) / len(rows)
        sample = fewest_photons(rates @ weights, photons @ weights)
        samples.append(sample[0] / sample[1])
    return rate / number, *np.percentile(samples, [2.5, 97.5]), number


def describe(performance):
    """Setting of a strategy, for example "tau_min 0.17" or "modes 0 1 2"."""
    if performance.threshold is not None:
        return f"tau_min {performance.threshold:.2f}"
    if performance.modes is not None:
        return "modes " + " ".join(map(str, performance.modes))
    return ""


def evaluate(rytov):
    comparison = compare("turbulence", rytov)
    rows, best = [], {}
    for strategy in STRATEGIES:
        options = comparison.settings(strategy)
        chosen = best[strategy] = highest_rate(options)
        *efficiency, fewest = rate_per_photon(options)
        rate = [*mean_interval(chosen.rate), chosen.photons.mean()]
        rows.append([rytov, strategy, *rate, describe(chosen), *efficiency, fewest])
    realizations = []
    if rytov in STRENGTHS:
        for index in range(len(comparison.matrices)):
            rates = [best[strategy].rate[index] for strategy in STRATEGIES]
            photons = [int(best[strategy].photons[index]) for strategy in WITH_CSI]
            realizations.append([rytov, index + 1, *rates, *photons])
    return rows, realizations


if __name__ == "__main__":
    rows, realizations = zip(*parallel(evaluate, RYTOV_SWEEP), strict=True)
    write_table(
        "figure4_rates.csv",
        ["rytov_variance", "strategy", "rate", "rate_low", "rate_high", "photons", "setting"]
        + ["rate_per_photon", "rate_per_photon_low", "rate_per_photon_high", "fewest_photons"],
        sum(rows, []),
    )
    write_table(
        "figure4_realizations.csv",
        ["rytov_variance", "seed", *STRATEGIES, *(f"photons_{s}" for s in WITH_CSI)],
        sum(realizations, []),
    )
