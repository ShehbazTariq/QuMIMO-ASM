"""General CPTP maps at both stations, optimized for the entanglement fidelity (Figure 3c).

Alice encodes m qubits in the polarization and the spatial modes of two photons,
and Bob applies any CPTP map to the photons that arrive. With perfect CSI, both
use the matched modes. A photon in mode k then arrives with the probability
tau_k, so that the result depends only on the transmissivities.

The encoder and the decoder are optimized in turn (Reimpell and Werner, Phys.
Rev. Lett. 94, 080501, 2005). For a fixed decoder, the entanglement fidelity is
a convex function of the Kraus operators of the encoder, and vice versa. Each
update maximizes a linear lower bound of this function, so that no update
decreases the fidelity. The result can depend on the random initialization, so
that several runs are compared. The highest fidelity is a lower bound on the
optimum. The package qumimo_asm.upper_bound calculates an upper bound.
"""

from dataclasses import dataclass

import numpy as np

from qumimo_asm.strategies import closest_isometry

MODES = 4
STATES = 2 * MODES
"""States of one photon. The photon in mode k with polarization b has the index 2k + b."""
PAIRS = np.array([(i, j) for i in range(STATES) for j in range(i, STATES)])
"""States of two photons, one in the state i and one in the state j >= i."""
KRAUS_RANKS = (1, 2, 4)
"""Numbers of Kraus operators of the encoder that are compared. With one Kraus operator,
the encoder is an isometry."""


def _pair_index() -> np.ndarray:
    """Position in PAIRS of the state with photons in the states i and j, in any order."""
    index = np.zeros((STATES, STATES), dtype=int)
    index[PAIRS[:, 0], PAIRS[:, 1]] = np.arange(len(PAIRS))
    return np.maximum(index, index.T)


_PAIR_INDEX = _pair_index()


@dataclass(frozen=True)
class OptimizedMaps:
    """Encoder and decoder after the alternating optimization."""

    fidelity: float
    """Entanglement fidelity of all m qubits."""
    encoder: np.ndarray
    """Kraus operators with the axes two-photon state, input state, Kraus operator."""
    decoders: tuple[np.ndarray, np.ndarray, np.ndarray]
    """Kraus operators for no, one and two arriving photons with the axes Kraus operator,
    output state, received state. They are complete for all states that can arrive for this
    encoder. They can leave out other states, for which Bob can prepare any state."""
    probabilities: np.ndarray
    """Probabilities that no, one and two photons arrive."""
    fidelities: np.ndarray
    """Entanglement fidelities if no, one and two photons arrive."""
    rounds: int
    """Number of rounds until the optimization stopped."""


def loss_amplitudes(transmissivities) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Amplitudes with which no, one and two photons arrive.

    The first and the last array have one element for each two-photon state. The
    rows of the second array are the states of the lost photon, and its columns
    are the states of the photon that arrives.
    """
    t = np.repeat(np.clip(transmissivities, 1e-12, 1 - 1e-12), 2)
    first, second = PAIRS.T
    none = np.sqrt((1 - t[first]) * (1 - t[second]))
    one = np.sqrt(np.outer(1 - t, t))
    one[np.diag_indices(STATES)] *= np.sqrt(2)  # both photons in the same state
    both = np.sqrt(t[first] * t[second])
    return none, one, both


def _transmit(encoder, amplitudes):
    """Kraus operators of the encoder and the channel for no, one and two arriving photons.

    The axes of each array are the environment, the input state and the received
    state. The environment consists of the lost photons and the Kraus operators
    of the encoder.
    """
    none, one, both = amplitudes
    dimension = encoder.shape[1]
    vacuum = (none[:, None, None] * encoder).transpose(0, 2, 1)
    single = (one[:, :, None, None] * encoder[_PAIR_INDEX]).transpose(0, 3, 2, 1)
    double = (both[:, None, None] * encoder).transpose(2, 1, 0)
    return (
        vacuum.reshape(-1, dimension, 1),
        single.reshape(-1, dimension, STATES),
        double,
    )


def _traces(decoder, channel):
    """Tr(D_q V_e) for all Kraus operators D_q of the decoder and V_e of encoder and channel.

    The sum of their squared magnitudes, divided by the squared number of input
    states, is the entanglement fidelity.
    """
    return decoder.reshape(len(decoder), -1) @ channel.reshape(len(channel), -1).T


def _normalize_decoder(operators):
    """Kraus operators of the decoder that is closest to the given operators."""
    kraus, dimension, received = operators.shape
    isometry = closest_isometry(operators.reshape(kraus * dimension, received))
    return isometry.reshape(kraus, dimension, received)


def _normalize_encoder(operators):
    """Kraus operators of the encoder that is closest to the given operators."""
    states, dimension, kraus = operators.shape
    isometry = closest_isometry(operators.transpose(0, 2, 1).reshape(states * kraus, dimension))
    return isometry.reshape(states, kraus, dimension).transpose(0, 2, 1)


def _update_decoder(decoder, channel):
    gradient = _traces(decoder, channel) @ channel.reshape(len(channel), -1).conj()
    return _normalize_decoder(gradient.reshape(-1, *channel.shape[1:]))


def _best_state(channel):
    """Best decoder if no photon arrives: Bob prepares a fixed state of the qubits."""
    states = channel[:, :, 0]
    _, vectors = np.linalg.eigh(states.T @ states.conj())
    return vectors[:, -1].conj()[None, :, None]


def _update(encoder, decoders, amplitudes):
    """Update both maps once.

    Returns three results: the fidelity of the given encoder with the updated decoder,
    the updated encoder, and the updated decoder.
    """
    channels = _transmit(encoder, amplitudes)
    if decoders is None:
        decoders = [_normalize_decoder(channel.conj()) for channel in channels]
    decoders = (
        _best_state(channels[0]),
        _update_decoder(decoders[1], channels[1]),
        _update_decoder(decoders[2], channels[2]),
    )
    states, dimension, kraus = encoder.shape
    fidelity, gradients = 0.0, []
    for decoder, channel in zip(decoders, channels, strict=True):
        traces = _traces(decoder, channel)
        fidelity += float(np.sum(abs(traces) ** 2)) / dimension**2
        gradients.append(traces.T @ decoder.conj().reshape(len(decoder), -1))
    none, one, both = amplitudes
    vacuum = gradients[0].reshape(states, kraus, dimension)
    single = gradients[1].reshape(STATES, kraus, dimension, STATES)
    double = gradients[2].reshape(kraus, dimension, states)
    gradient = none[:, None, None] * vacuum.transpose(0, 2, 1)
    np.add.at(gradient, _PAIR_INDEX, one[:, :, None, None] * single.transpose(0, 3, 2, 1))
    gradient += both[:, None, None] * double.transpose(2, 1, 0)
    return fidelity, _normalize_encoder(gradient), decoders


def optimize(
    transmissivities,
    qubits: int = 2,
    kraus: int = 1,
    seed: int = 0,
    rounds: int = 6000,
    tolerance: float = 1e-9,
) -> OptimizedMaps:
    """One run of the alternating optimization from a random encoder.

    kraus is the number of Kraus operators of the encoder. The run stops when 40
    rounds increase the fidelity by less than the tolerance, or after the given
    number of rounds.
    """
    rng = np.random.default_rng(seed)
    shape = len(PAIRS), 2**qubits, kraus
    encoder = _normalize_encoder(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    amplitudes = loss_amplitudes(transmissivities)
    fidelity, updated, decoders = _update(encoder, None, amplitudes)
    history, step = [fidelity], 1.0
    while len(history) < rounds:
        # Going beyond the updated encoder speeds up the convergence. This step is only used if
        # it does not decrease the fidelity.
        trial = _normalize_encoder(updated + step * (updated - encoder))
        result = _update(trial, decoders, amplitudes)
        if result[0] >= fidelity:
            encoder, step = trial, min(1.3 * step, 60)
        else:
            encoder, step = updated, max(step / 3, 0.3)
            result = _update(encoder, decoders, amplitudes)
        fidelity, updated, decoders = result
        history.append(fidelity)
        if len(history) > 40 and history[-1] - history[-41] < tolerance:
            break
    dimension = 2**qubits
    channels = _transmit(encoder, amplitudes)
    probabilities = np.array([np.sum(abs(channel) ** 2) / dimension for channel in channels])
    parts = np.array(
        [
            np.sum(abs(_traces(decoder, channel)) ** 2) / dimension**2
            for decoder, channel in zip(decoders, channels, strict=True)
        ]
    )
    return OptimizedMaps(
        fidelity, encoder, decoders, probabilities, parts / probabilities, len(history)
    )


def best_maps(
    transmissivities, qubits: int = 2, starts: int = 16, kraus_ranks=KRAUS_RANKS
) -> OptimizedMaps:
    """Best result of several random initializations for each number of Kraus operators."""
    runs = (
        optimize(transmissivities, qubits, kraus, seed)
        for kraus in kraus_ranks
        for seed in range(starts)
    )
    return max(runs, key=lambda maps: maps.fidelity)


def mode_weights(encoder: np.ndarray) -> np.ndarray:
    """Probability that at least one of Alice's photons is in mode k, for each mode."""
    weight = np.sum(abs(encoder) ** 2, axis=(1, 2)) / encoder.shape[1]
    return np.array([weight[np.any(PAIRS // 2 == mode, axis=1)].sum() for mode in range(MODES)])
