"""Choi operator of the end-to-end channel and its factorization into erasure channels.

The end-to-end channel maps Alice's m qubits to m outputs at Bob. Each output has
three levels, the two polarizations 0 and 1 and the erasure flag e. Operators act
on the reference qubits R_1, ..., R_m followed by the outputs A'_1, ..., A'_m, and
the first subsystem is the most significant in the index.
"""

import numpy as np

from qumimo_asm.photons import contraction, dagger, shared_states

FLAG = 2
"""Level of an output that Bob flags."""


def isometry(h: np.ndarray) -> np.ndarray:
    """Extension W of the channel matrix by the modes of the lost light, with W†W = I."""
    h = contraction(h)
    values, vectors = np.linalg.eigh(np.eye(h.shape[-1]) - dagger(h) @ h)
    loss = vectors * np.sqrt(np.maximum(values, 0)) @ dagger(vectors)
    return np.concatenate([h, loss], axis=-2)


def assemble(states: dict, pairs: int) -> np.ndarray:
    """Choi operator J = 2^m rho_RA' from the states of the pairs that Bob keeps.

    The keys of states are the sets of kept pairs. The values are the states of
    all reference qubits and of the kept outputs, normalized to the probability
    of this set.
    """
    references = 2**pairs
    result = np.zeros((references, 3**pairs) * 2, dtype=complex)
    for kept, state in states.items():
        levels = np.zeros((1,), dtype=int)
        for pair in range(pairs):
            options = np.array([0, 1]) if pair in kept else np.array([FLAG])
            levels = (3 * levels[:, None] + options).ravel()
        block = state.reshape(references, len(levels), references, len(levels))
        result[np.ix_(range(references), levels, range(references), levels)] += block
    return references * result.reshape(references * 3**pairs, -1)


def choi_operator(h: np.ndarray) -> np.ndarray:
    """Choi operator of D∘N_H∘E for one photon per Bell pair.

    h is the n by n end-to-end channel matrix that includes the transformations
    at both stations. Bob checks each output mode for a single photon.
    """
    return assemble(shared_states(h), len(h))


def erasure_choi(transmissivity: float) -> np.ndarray:
    """Choi operator of the erasure channel Lambda_tau for one pair."""
    bell = np.zeros(6)
    bell[[0, 4]] = 1 / np.sqrt(2)  # (|0>|0> + |1>|1>)/sqrt(2) with three output levels
    flagged = np.diag([0, 0, 0.5, 0, 0, 0.5])
    return 2 * (transmissivity * np.outer(bell, bell) + (1 - transmissivity) * flagged)


def product_choi(operators: list[np.ndarray]) -> np.ndarray:
    """Choi operator of independent channels, one for each pair."""
    m = len(operators)
    result = np.ones((1, 1))
    for operator in operators:
        result = np.kron(result, operator)
    # From (R_1 A'_1)(R_2 A'_2)... to R_1 R_2 ... A'_1 A'_2 ...
    order = [2 * k for k in range(m)] + [2 * k + 1 for k in range(m)]
    result = result.reshape([2, 3] * (2 * m))
    return result.transpose(order + [2 * m + axis for axis in order]).reshape(6**m, 6**m)


def smallest_eigenvalue(choi: np.ndarray) -> float:
    """Smallest eigenvalue, which is not negative for a completely positive map."""
    return float(np.linalg.eigvalsh((choi + dagger(choi)) / 2)[0])


def trace_condition_error(choi: np.ndarray, pairs: int) -> float:
    """Largest deviation of the partial trace over the outputs from the identity."""
    outputs = len(choi) // 2**pairs
    reduced = np.trace(choi.reshape(2**pairs, outputs, 2**pairs, outputs), axis1=1, axis2=3)
    return float(np.abs(reduced - np.eye(2**pairs)).max())


def bell_state_fidelity(choi: np.ndarray, pairs: int, pair: int) -> tuple[float, float]:
    """Probability that Bob keeps a pair, and the Bell-state fidelity of the pair in this case."""
    state = choi / 2**pairs
    shape = [2] * pairs + [3] * pairs
    state = np.moveaxis(state.reshape(shape * 2), [pair, pairs + pair], [0, 1])
    offset = 2 * pairs
    state = np.moveaxis(state, [offset + pair, offset + pairs + pair], [2, 3])
    rest = int(np.prod(shape)) // 6
    reduced = np.trace(state.reshape(6, 6, rest, rest), axis1=2, axis2=3).reshape(2, 3, 2, 3)
    kept = reduced[:, :FLAG, :, :FLAG].reshape(4, 4)
    probability = float(np.trace(kept).real)
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    return probability, float((bell @ kept @ bell).real / probability)
