"""Exact statistics of indistinguishable photons behind the QuMIMO channel and Bob's check.

Alice sends n photons in n different modes. The n by n end-to-end channel
matrix h (output mode by transmit mode) includes the transformations at both
stations. Bob keeps the output modes that contain exactly one photon and flags
all others. A flagged mode contains no photon or at least two photons.

Photons cannot be distinguished, so that all orders in which they arrive
interfere. A photon order assigns one photon to each slot: the first slots are
the kept modes, followed by the flagged modes and the lost light. For every set
of kept modes, the probability of an outcome is a sum over pairs of photon
orders. Each term is the product of a weight that depends only on the channel
(exchange_weights) and a factor that depends only on the polarization state and
the measurement (_outcome_table).
"""

from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod

import numpy as np

BELL_STATES = ("Phi+", "Phi-", "Psi+", "Psi-")
"""Order of the Bell states: no error, phase flip Z, bit flip X, and both flips."""

_BELL = np.array(
    [[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, 1], [-1, 0]]]
) / np.sqrt(2)


def dagger(matrix: np.ndarray) -> np.ndarray:
    return matrix.conj().swapaxes(-1, -2)


def kept_sets(n: int) -> list[tuple[int, ...]]:
    """All sets of kept output modes, from all modes to none."""
    return [kept for size in range(n, -1, -1) for kept in combinations(range(n), size)]


def contraction(h: np.ndarray, tolerance: float = 1e-4) -> np.ndarray:
    """Return h with singular values of at most one, so that only rounding errors are corrected."""
    h = np.asarray(h, dtype=complex)
    if h.ndim < 2 or h.shape[-1] != h.shape[-2] or not np.isfinite(h).all():
        raise ValueError("The channel matrices must be square and finite.")
    norm = np.linalg.norm(h, 2, axis=(-2, -1))[..., None, None]
    if np.any(norm > 1 + tolerance):
        raise ValueError("A lossy channel has no singular value larger than one.")
    return h / np.maximum(norm, 1)


@lru_cache
def _photon_orders(n: int) -> np.ndarray:
    """Photon in each slot for all n! orders."""
    return np.array(list(permutations(range(n))), dtype=int).reshape(factorial(n), n)


@lru_cache
def _arrivals(n: int, kept: tuple[int, ...]) -> dict:
    """All distributions of the photons over the output modes in which exactly these modes are kept.

    The result maps the number of lost photons to the output modes of the first
    slots (one row per distribution) and to the weights 1/(m_1! m_2! ...) for m_i
    photons in the same flagged mode or in the lost light. The last slots are the
    lost photons.
    """
    flagged = [mode for mode in range(n) if mode not in kept]
    photons = n - len(kept)
    result = {}
    for counts in product(range(photons + 1), repeat=len(flagged)):
        lost = photons - sum(counts)
        if lost < 0 or 1 in counts:
            continue
        modes, weights = result.setdefault(lost, ([], []))
        arrived = [mode for mode, count in zip(flagged, counts, strict=True) for _ in range(count)]
        modes.append(list(kept) + arrived)
        weights.append(1 / (factorial(lost) * prod(map(factorial, counts))))
    return {lost: (np.array(m, dtype=int), np.array(w)) for lost, (m, w) in result.items()}


def _lost_light(h: np.ndarray, photons: int) -> list[np.ndarray]:
    """Overlaps [..., n!, n!] of the lost light of two photon orders if 0, 1, ... photons are lost."""
    n = h.shape[-1]
    overlap = np.eye(n) - dagger(h) @ h
    result = [np.ones((1, 1))]
    for slot in range(n - 1, n - 1 - photons, -1):
        photon = _photon_orders(n)[:, slot]
        result.append(result[-1] * overlap[..., photon[None, :], photon[:, None]])
    return result


def exchange_weights(h: np.ndarray, kept: tuple[int, ...], lost_light=None) -> np.ndarray:
    """Weights of all pairs of photon orders for the event that Bob keeps exactly these modes.

    The result has the shape [..., n!, n!] for channel matrices of the shape
    [..., n, n]. It is Hermitian and positive semidefinite in its last two axes.
    """
    n = h.shape[-1]
    order = _photon_orders(n)
    lost_light = _lost_light(h, n - len(kept)) if lost_light is None else lost_light
    total = 0
    for lost, (modes, weights) in _arrivals(n, kept).items():
        elements = h[..., modes[:, None, :], order[None, :, : n - lost]]
        amplitudes = elements.prod(axis=-1) * np.sqrt(weights)[:, None]
        total = total + (amplitudes.swapaxes(-1, -2) @ amplitudes.conj()) * lost_light[lost]
    return total


def _ordered_states(encoder: np.ndarray, kept: tuple[int, ...]) -> np.ndarray:
    """Polarization state for each photon order.

    encoder is the isometry from Alice's qubits to the polarization of n
    photons. The axes of the result are the photon order, the reference qubits
    with the kept modes, and the slots that Bob does not keep.
    """
    n = int(np.log2(len(encoder)))
    references = encoder.shape[1]
    state = (encoder.T / np.sqrt(references)).reshape(references, *[2] * n)
    ordered = np.array([state.transpose(0, *(1 + order)) for order in _photon_orders(n)])
    return ordered.reshape(len(ordered), references * 2 ** len(kept), 2 ** (n - len(kept)))


def shared_states(h: np.ndarray, encoder: np.ndarray | None = None) -> dict:
    """State of Alice's reference qubits and the kept photons for each set of kept modes.

    Without an encoder, each photon belongs to one Bell pair. The states are not
    normalized: their traces are the probabilities of the sets. The reference
    qubits come first in the index, and the first qubit is the most significant.
    """
    h = contraction(h)
    encoder = np.eye(2 ** len(h)) if encoder is None else np.asarray(encoder)
    lost_light = _lost_light(h, len(h))
    result = {}
    for kept in kept_sets(len(h)):
        states = _ordered_states(encoder, kept)
        weights = exchange_weights(h, kept, lost_light)
        result[kept] = np.einsum("pq,pai,qbi->ab", weights, states, states.conj(), optimize=True)
    return result


def _outcome_table(encoder, kept, vectors):
    """Channel-independent factor for each pair of photon orders and each outcome.

    vectors has the axes outcome, unobserved result, and reference qubits with
    kept modes. The probabilities are summed over the unobserved results.
    """
    states = _ordered_states(encoder, kept)
    amplitudes = np.einsum("ora,pai->pori", vectors.conj(), states, optimize=True)
    table = np.einsum("pori,qori->pqo", amplitudes, amplitudes.conj(), optimize=True)
    if np.abs(table.imag).max() > 1e-12:
        raise ValueError("Only real polarization states and measurements are supported.")
    return np.ascontiguousarray(table.real.reshape(len(states) ** 2, -1))


@lru_cache
def _pair_table(n: int, kept: tuple[int, ...]) -> np.ndarray:
    """Table for the Bell states of the kept pairs. The references of flagged pairs are traced out."""
    size = len(kept)
    vectors = np.zeros((4**size, 2 ** (n - size), *[2] * n, *[2] * size))
    flagged = [mode for mode in range(n) if mode not in kept]
    for outcome, bells in enumerate(product(range(4), repeat=size)):
        for unobserved, bits in enumerate(product(range(2), repeat=n - size)):
            for reference in product(range(2), repeat=size):
                index = [0] * n
                for mode, bit in zip(flagged, bits, strict=True):
                    index[mode] = bit
                for mode, bit in zip(kept, reference, strict=True):
                    index[mode] = bit
                for photon in product(range(2), repeat=size):
                    value = prod(
                        _BELL[b, r, a] for b, r, a in zip(bells, reference, photon, strict=True)
                    )
                    vectors[(outcome, unobserved, *index, *photon)] = value
    vectors = vectors.reshape(4**size, 2 ** (n - size), -1)
    return _outcome_table(np.eye(2**n), kept, vectors)


def outcome_probabilities(h: np.ndarray, tables: dict) -> dict:
    """Probabilities [..., outcome] for each set of kept modes, computed from its outcome table."""
    n = h.shape[-1]
    lost_light = _lost_light(h, n - min(map(len, tables)))
    result = {}
    for kept, table in tables.items():
        weights = exchange_weights(h, kept, lost_light).real.reshape(*h.shape[:-2], -1)
        result[kept] = np.maximum(np.ascontiguousarray(weights) @ table, 0)
    return result


def pair_probabilities(h: np.ndarray) -> dict:
    """Joint probabilities of the flags and of the Bell states of the kept pairs.

    Photon k and output mode k belong to pair k. For channel matrices of the
    shape [..., n, n], the value for each nonempty set of kept modes has the
    shape [..., 4, ..., 4] with one axis per kept pair in the order of
    BELL_STATES.
    """
    h = contraction(h)
    n = h.shape[-1]
    values = outcome_probabilities(h, {kept: _pair_table(n, kept) for kept in kept_sets(n) if kept})
    return {kept: p.reshape(*h.shape[:-2], *[4] * len(kept)) for kept, p in values.items()}


def arrival_probabilities(gram: np.ndarray) -> np.ndarray:
    """Probabilities that 0, ..., n of n photons with symmetric polarization arrive.

    gram is h†h for the n transmit modes, where h contains all receive modes in
    which Bob counts photons. The generating function of the number of photons is
    the permanent of I + (x - 1) h†h. Ryser's formula with all subsets of columns
    gives the permanent at n + 1 points x.
    """
    gram = np.asarray(gram, dtype=complex)
    n = gram.shape[-1]
    x = np.linspace(0, 1, n + 1)
    subsets = np.array(list(product((0, 1), repeat=n)), dtype=float)[1:]
    signs = (-1.0) ** (n - subsets.sum(axis=1))
    matrices = np.eye(n) + (x - 1)[:, None, None] * gram[..., None, :, :]
    row_sums = np.einsum("sj,...ij->...si", subsets, matrices)
    permanents = np.einsum("s,...s->...", signs, row_sums.prod(axis=-1)).real
    powers = np.linalg.inv(np.vander(x, n + 1, increasing=True))
    result = np.maximum(permanents @ powers.T, 0)
    return result / result.sum(axis=-1, keepdims=True)
