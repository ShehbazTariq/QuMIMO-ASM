"""General CPTP maps: alternating optimization, stored values and upper bound."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qumimo_asm.general_maps import (
    PAIRS,
    _transmit,
    _update,
    best_maps,
    loss_amplitudes,
    mode_weights,
    optimize,
)
from qumimo_asm.tables import read_table, select
from qumimo_asm.upper_bound import UpperBound

DATA = Path(__file__).resolve().parents[1] / "data"
TAU = np.array([0.8, 0.5, 0.3, 0.1])


@pytest.mark.parametrize("rytov, seed", [(0, 2), (1.25, 50), (2.5, 1), (2.5, 200)])
def test_stored_values_of_figure_3(rytov, seed):
    """One random encoder for each number of Kraus operators is enough for these realizations."""
    table = read_table(DATA / "figure3c_general_maps.csv")
    (row,) = select(table, rytov_variance=rytov, seed=seed)
    maps = best_maps([row[f"tau_{k}"] for k in range(1, 5)], starts=1)
    assert_allclose(maps.fidelity, row["fidelity"], atol=2e-5)
    assert_allclose(maps.fidelities[1], row["fidelity_one_lost"], atol=2e-4)


@pytest.mark.parametrize("kraus", [1, 2, 4])
def test_encoder_and_decoder_are_trace_preserving(kraus):
    """The Kraus operators of the decoder are complete for all states that can arrive."""
    maps = optimize(TAU, kraus=kraus, rounds=100)
    assert maps.encoder.shape == (len(PAIRS), 4, kraus)
    assert_allclose(
        np.einsum("sik,sjk->ij", maps.encoder.conj(), maps.encoder), np.eye(4), atol=1e-12
    )
    channels = _transmit(maps.encoder, loss_amplitudes(TAU))
    for decoder, channel in zip(maps.decoders, channels, strict=True):
        projector = np.einsum("qai,qaj->ij", decoder.conj(), decoder)
        assert_allclose(projector @ projector, projector, atol=1e-12)
        assert_allclose(channel @ projector.T, channel, atol=1e-10)
    assert_allclose(maps.probabilities.sum(), 1)
    assert_allclose(maps.probabilities @ maps.fidelities, maps.fidelity)
    # The two photons can occupy one or two modes.
    assert 1 <= mode_weights(maps.encoder).sum() <= 2


def test_no_round_decreases_the_fidelity():
    fidelities = [optimize(TAU, seed=3, rounds=n).fidelity for n in range(1, 51)]
    assert np.all(np.diff(fidelities) >= 0)


def test_best_decoder_for_the_encoder_of_asm():
    """One photon per qubit in the matched modes 1 and 2: product of tau_k + (1 - tau_k) / 4."""
    encoder = np.zeros((len(PAIRS), 4, 1))
    for first, second in product(range(2), repeat=2):
        photons = np.all(PAIRS == (first, 2 + second), axis=1)
        encoder[photons, 2 * first + second] = 1
    decoders = None
    for _ in range(50):
        fidelity, _, decoders = _update(encoder, decoders, loss_amplitudes(TAU))
    assert_allclose(fidelity, np.prod((1 + 3 * TAU[:2]) / 4))
    assert optimize(TAU).fidelity > fidelity + 0.1


@pytest.mark.parametrize("qubits, kraus, difference", [(1, 2, 1e-5), (2, 4, 2e-3)])
def test_upper_bound_for_equal_transmissivities(qubits, kraus, difference):
    """The four modes form one group with eight states, so that the relaxation is small."""
    bound = UpperBound(qubits, kraus, groups=(8,))
    for tau in (0.8, 0.6, 0.3):
        upper = bound.solve([tau]).upper
        fidelity = best_maps([tau] * 4, qubits, starts=1, kraus_ranks=(1, 2)).fidelity
        assert fidelity - 1e-6 < upper < fidelity + difference
        if qubits == 1:
            # Fidelities of 1, 3/4 and 1/4 if two, one and no photons arrive
            assert_allclose(fidelity, tau**2 + 1.5 * tau * (1 - tau) + (1 - tau) ** 2 / 4)


def test_upper_bound_for_two_groups_of_modes():
    """Two modes with different transmissivities. All photons in the other two modes are lost."""
    upper = UpperBound(1, 2, groups=(2, 2)).solve([0.9, 0.3], tolerance=1e-3).upper
    fidelity = best_maps([0.9, 0.3, 0, 0], 1, starts=1, kraus_ranks=(1, 2)).fidelity
    assert fidelity < upper < fidelity + 2e-3
