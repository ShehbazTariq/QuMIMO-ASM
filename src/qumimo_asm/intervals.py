"""Confidence intervals of means and gains over channel realizations.

All intervals have a level of 95%, which corresponds to about two standard
errors. Strategies are compared for the same realizations, so that gains are
resampled in pairs.
"""

from functools import lru_cache

import numpy as np
from scipy.stats import t as student

LEVEL = 0.95
RESAMPLES = 4000


def mean_interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean and Student confidence interval."""
    values = np.asarray(values, dtype=float)
    half = student.ppf((1 + LEVEL) / 2, len(values) - 1) * values.std(ddof=1) / len(values) ** 0.5
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)


@lru_cache
def resampled_rows(realizations: int, samples: int = RESAMPLES, seed: int = 1) -> np.ndarray:
    """Realizations drawn with replacement, one row for each bootstrap sample."""
    return np.random.default_rng(seed).integers(0, realizations, (samples, realizations))


def bootstrap(statistic, *values: np.ndarray) -> tuple[float, float, float]:
    """Statistic of the means of several quantities with its bootstrap interval.

    The realization is the first axis of each quantity. statistic receives the
    means over the realizations. For the interval, the means have the bootstrap
    sample as an additional first axis.
    """
    values = [np.asarray(value, dtype=float) for value in values]
    rows = resampled_rows(len(values[0]))
    center = float(statistic(*(value.mean(axis=0) for value in values)))
    samples = statistic(*(value[rows].mean(axis=1) for value in values))
    tail = 100 * (1 - LEVEL) / 2
    low, high = np.percentile(samples, [tail, 100 - tail])
    return center, float(low), float(high)


def relative_gain(rate: np.ndarray, reference: np.ndarray) -> tuple[float, float, float]:
    """Relative difference of two mean rates in percent with its confidence interval."""
    return bootstrap(lambda a, b: 100 * (a / b - 1), rate, reference)
