"""The QuMIMO channel written out in Fock space.

This module follows the definition of the channel step by step: creation
operators, the isometry W for each polarization, the trace over the lost light
and Bob's check. It is slow and confirms the fast statistics in
qumimo_asm.photons, with which it shares no formula.
"""

from itertools import product

import numpy as np

from qumimo_asm.choi import isometry


def transmit(w: np.ndarray, polarizations: tuple[int, ...]) -> dict:
    """State Gamma(W ⊗ I_2) |psi> for one photon per transmit mode.

    Photon i has the given polarization 0 or 1. The result maps occupation
    numbers, ordered as (mode 0, polarization 0), (mode 0, polarization 1),
    (mode 1, polarization 0), ..., to amplitudes.
    """
    state = {(0,) * (2 * len(w)): 1.0 + 0j}
    for photon, polarization in enumerate(polarizations):
        created = {}
        for occupation, amplitude in state.items():
            for mode, element in enumerate(w[:, photon]):
                if element == 0:
                    continue
                numbers = list(occupation)
                numbers[2 * mode + polarization] += 1
                factor = np.sqrt(numbers[2 * mode + polarization])
                numbers = tuple(numbers)
                created[numbers] = created.get(numbers, 0) + amplitude * element * factor
        state = created
    return state


def shared_states(h: np.ndarray, encoder: np.ndarray | None = None) -> dict:
    """The same states as qumimo_asm.photons.shared_states, calculated in Fock space."""
    n = len(h)
    encoder = np.eye(2**n) if encoder is None else np.asarray(encoder)
    references = encoder.shape[1]
    w = isometry(h)
    # For each set of kept modes and each state of the light that is traced out, the
    # vector of the reference qubits and the kept photons
    branches = {}
    for index, polarizations in enumerate(product((0, 1), repeat=n)):
        for occupation, amplitude in transmit(w, polarizations).items():
            modes = [occupation[2 * mode : 2 * mode + 2] for mode in range(len(w))]
            kept = tuple(mode for mode in range(n) if sum(modes[mode]) == 1)
            rest = tuple(modes[mode] for mode in range(len(w)) if mode not in kept)
            received = 0
            for mode in kept:
                received = 2 * received + modes[mode][1]
            empty = np.zeros((references, 2 ** len(kept)), complex)
            vector = branches.setdefault((kept, rest), empty)
            vector[:, received] += encoder[index] * amplitude / np.sqrt(references)
    states = {}
    for (kept, _), vector in branches.items():
        vector = vector.ravel()
        states[kept] = states.get(kept, 0) + np.outer(vector, vector.conj())
    return states
