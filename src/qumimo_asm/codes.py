"""Strategies with redundancy: the [[4,2,2]] code and symmetric polarization states."""

from functools import lru_cache
from itertools import product

import numpy as np

from qumimo_asm.measures import weighted_entropy
from qumimo_asm.photons import (
    _BELL,
    _outcome_table,
    arrival_probabilities,
    contraction,
    kept_sets,
    outcome_probabilities,
)

# The [[4,2,2]] code with the stabilizers XXXX and ZZZZ


def code_encoder() -> np.ndarray:
    """Isometry (16 by 4) from two qubits to the polarization of four photons.

    The logical operators are X1 = XXII, Z1 = ZIZI, X2 = XIXI and Z2 = ZZII.
    """
    encoder = np.zeros((16, 4))
    for logical, codeword in enumerate((0b0000, 0b1010, 0b1100, 0b0110)):
        encoder[[codeword, 0b1111 - codeword], logical] = 1 / np.sqrt(2)
    return encoder


@lru_cache
def _correction_table(kept: tuple[int, ...]) -> np.ndarray:
    """Table for the Bell states of the two logical pairs after Bob has corrected at most one erasure."""
    encoder = code_encoder()
    bell = np.einsum("ars,bct->abrcst", _BELL, _BELL).reshape(16, 4, 4)
    if len(kept) == 4:
        # Four photons are accepted if the syndrome is trivial.
        vectors = np.einsum("olk,yk->oly", bell, encoder)[:, None]
    else:
        # A random photon replaces the erased one, and the syndrome gives its Pauli error.
        (erased,) = set(range(4)) - set(kept)
        flip, sign = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
        vectors = []
        for error in (np.eye(2), sign, flip, flip @ sign):
            operator = np.eye(1)
            for mode in range(4):
                operator = np.kron(operator, error if mode == erased else np.eye(2))
            decoder = np.einsum("olk,yk->oly", bell, operator.T @ encoder) / np.sqrt(2)
            decoder = np.moveaxis(decoder.reshape(16, 4, 2, 2, 2, 2), 2 + erased, 1)
            vectors.append(decoder.reshape(16, 2, 4, 8))
        vectors = np.concatenate(vectors, axis=1)
    return _outcome_table(encoder, kept, vectors.reshape(16, vectors.shape[1], -1))


def logical_probabilities(h: np.ndarray) -> np.ndarray:
    """Joint probabilities [..., 4, 4] of the Bell states of the two pairs that the code delivers.

    Bob flags both pairs if he keeps fewer than three photons, or if he keeps
    four photons with a syndrome that is not trivial. The sum of the
    probabilities is therefore smaller than one.
    """
    h = contraction(h)
    tables = {kept: _correction_table(kept) for kept in kept_sets(4) if len(kept) >= 3}
    return sum(outcome_probabilities(h, tables).values()).reshape(*h.shape[:-2], 4, 4)


def _reduce(bits: list[int]) -> tuple[int, int]:
    """Syndrome bit and logical error of the X (or Z) errors of four photons.

    Applying all four errors at once is a stabilizer, so that the first bit can
    be set to zero. The parity is the syndrome.
    """
    bits = [bit ^ bits[0] for bit in bits]
    return sum(bits) % 2, 2 * bits[1] + bits[2]


@lru_cache
def _error_classes(kept: tuple[int, ...]) -> np.ndarray:
    """Matrix from the Bell states of the kept photons to 4 syndromes times 16 logical errors.

    An erased photon has a uniformly random error.
    """
    result = np.zeros((4 ** len(kept), 64))
    for errors in product(range(4), repeat=4):
        x_syndrome, x_error = _reduce([error >> 1 for error in errors])
        z_syndrome, z_error = _reduce([error & 1 for error in errors])
        index = 0
        for mode in kept:
            index = 4 * index + errors[mode]
        column = 16 * (2 * x_syndrome + z_syndrome) + 4 * x_error + z_error
        result[index, column] += 0.25 ** (4 - len(kept))
    return result


def _logical_errors(probabilities):
    for kept, p in probabilities.items():
        values = p.reshape(*p.shape[: p.ndim - len(kept)], -1) @ _error_classes(kept)
        yield values.reshape(*values.shape[:-1], 4, 16)


def code_two_way_rate(probabilities: dict) -> np.ndarray:
    """Aggregate rate of the [[4,2,2]] code if Bob returns the erasure flags and the syndrome.

    The argument contains the joint probabilities of the flags and of the Bell
    states of the four photons, which random Pauli operations at both stations
    make diagonal.
    """
    rate = 0
    for q in _logical_errors(probabilities):
        rate = rate + np.maximum(0, 2 * q.sum(axis=-1) - weighted_entropy(q)).sum(axis=-1)
    return rate


def code_one_way_rate(probabilities: dict) -> np.ndarray:
    """Aggregate rate of the [[4,2,2]] code without a message from Bob to Alice."""
    entropy, total = 0, 0
    for q in _logical_errors(probabilities):
        entropy = entropy + weighted_entropy(q).sum(axis=-1)
        total = total + q.sum(axis=(-2, -1))
    # Without any photon, both logical pairs are random, with an entropy of four bits.
    return np.maximum(0, 2 - entropy - 4 * (1 - total))


# Symmetric subspace strategy


def symmetric_two_way_rate(arrived: np.ndarray) -> np.ndarray:
    """Rate of n photons in symmetric polarization states: log2[(n + 1)/(s + 1)] if s are lost.

    arrived contains the probabilities that 0, ..., n photons arrive (last axis).
    """
    n = arrived.shape[-1] - 1
    lost = n - np.arange(n + 1)
    return arrived @ np.log2((n + 1) / (lost + 1))


def symmetric_one_way_rate(arrived: np.ndarray) -> np.ndarray:
    """Rate of symmetric states without a message from Bob to Alice."""
    n = arrived.shape[-1] - 1
    lost = n - np.arange(n + 1)
    return np.maximum(0, arrived @ np.log2((n - lost + 1) / (lost + 1)))


def symmetric_arrivals(h: np.ndarray) -> np.ndarray:
    """Probabilities that 0, ..., n symmetric photons arrive (channel matrix: receive by transmit)."""
    return arrival_probabilities(h.conj().swapaxes(-1, -2) @ h)
