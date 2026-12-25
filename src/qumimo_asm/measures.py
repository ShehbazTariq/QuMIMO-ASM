"""Performance measures: stream entanglement fidelity, non-outage probability and aggregate rate.

The functions use the joint probabilities of the erasure flags and the Bell
states from qumimo_asm.photons.pair_probabilities.
"""

import numpy as np
from scipy.special import xlogy


def _flat(p: np.ndarray, kept: tuple[int, ...]) -> np.ndarray:
    return p.reshape(*p.shape[: p.ndim - len(kept)], -1)


def weighted_entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    """Probability of an event times the entropy in bits of the conditional distribution."""
    total = p.sum(axis=axis)
    return (xlogy(total, total) - xlogy(p, p).sum(axis=axis)) / np.log(2)


def two_way_rate(probabilities: dict) -> np.ndarray:
    """Aggregate rate R in ebits per channel use with two-way classical communication.

    Bob returns the erasure flags f. Both stations keep the m_f remaining pairs
    and distill them together by hashing, so that R is the sum over f of
    Pr(f) max(m_f - h_f, 0), where h_f is the entropy of their Bell states.
    """
    rate = 0
    for kept, p in probabilities.items():
        p = _flat(p, kept)
        rate = rate + np.maximum(0, len(kept) * p.sum(axis=-1) - weighted_entropy(p))
    return rate


def one_way_rate(probabilities: dict) -> np.ndarray:
    """Aggregate rate in ebits per channel use if Bob cannot report the erasures to Alice.

    Each flagged pair counts as a random Bell state with an entropy of two
    bits. Hashing of all pairs together is compared with hashing of the pairs
    that occupy the same mode in different channel uses. The larger rate is used.
    """
    n = max(map(len, probabilities))
    together = n
    separate = np.zeros((*_batch_shape(probabilities), n)) + 1.0
    missing = 1.0
    for kept, p in probabilities.items():
        total = _flat(p, kept).sum(axis=-1)
        missing = missing - total
        together = together - weighted_entropy(_flat(p, kept)) - 2 * (n - len(kept)) * total
        for k in range(n):
            if k in kept:
                separate[..., k] -= weighted_entropy(_marginal(p, kept, k))
            else:
                separate[..., k] -= 2 * total
    # No pair is kept with the remaining probability.
    together = together - 2 * n * missing
    separate -= 2 * np.asarray(missing)[..., None]
    return np.maximum(np.maximum(0, together), np.maximum(0, separate).sum(axis=-1))


def _batch_shape(probabilities):
    kept, p = next(iter(probabilities.items()))
    return p.shape[: p.ndim - len(kept)]


def _marginal(p, kept, pair):
    """Bell-state probabilities of one kept pair."""
    first = p.ndim - len(kept)
    others = tuple(first + i for i, k in enumerate(kept) if k != pair)
    return p.sum(axis=others)


def stream_statistics(probabilities: dict) -> tuple[np.ndarray, np.ndarray]:
    """Probability that Bob keeps pair k, and that he keeps it in the state Phi+ (last axis k)."""
    n = max(map(len, probabilities))
    kept_pairs = np.zeros((*_batch_shape(probabilities), n))
    correct = np.zeros_like(kept_pairs)
    for kept, p in probabilities.items():
        for k in kept:
            bell = _marginal(p, kept, k)
            kept_pairs[..., k] += bell.sum(axis=-1)
            correct[..., k] += bell[..., 0]
    return kept_pairs, correct


def stream_fidelity(kept_pairs: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """Stream entanglement fidelity F_k of a pair that Bob does not flag."""
    return np.divide(correct, kept_pairs, out=np.zeros_like(correct), where=kept_pairs > 0)


def mean_fidelity(kept_pairs: np.ndarray, correct: np.ndarray) -> float:
    """Fidelity averaged over all pairs that Bob keeps in all streams and channel realizations."""
    return float(correct.sum() / kept_pairs.sum())


def non_outage(kept_pairs: np.ndarray, correct: np.ndarray, minimum: float = 0.9) -> float:
    """Non-outage probability: fraction of streams and realizations with F_k >= F_min."""
    return float(np.mean(stream_fidelity(kept_pairs, correct) >= minimum))
