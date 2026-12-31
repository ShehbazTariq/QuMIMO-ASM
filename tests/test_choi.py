"""Choi operator of the end-to-end channel: positivity, trace condition and factorization."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import unitary_group

from qumimo_asm import fock, photons
from qumimo_asm.choi import (
    bell_state_fidelity,
    choi_operator,
    erasure_choi,
    isometry,
    product_choi,
    smallest_eigenvalue,
    trace_condition_error,
)
from qumimo_asm.codes import code_encoder
from qumimo_asm.measures import entanglement_fidelity, pair_statistics


def random_channel(n, seed):
    """Channel matrix U Sigma V† with random transmissivities."""
    rng = np.random.default_rng(seed)
    u, v = (unitary_group.rvs(n, random_state=rng) for _ in range(2)) if n > 1 else [np.eye(1)] * 2
    tau = np.sort(rng.uniform(0.05, 1, n))[::-1]
    return u * np.sqrt(tau) @ v.conj().T, u, tau, v


@pytest.mark.parametrize("n", [1, 2, 3])
def test_end_to_end_channel_is_completely_positive_and_trace_preserving(n):
    choi = choi_operator(random_channel(n, seed=n)[0])
    assert smallest_eigenvalue(choi) > -1e-12
    assert trace_condition_error(choi, n) < 1e-12


@pytest.mark.parametrize("n", [1, 2, 3])
def test_matched_modes_are_independent_erasure_channels(n):
    """Proposition 1: the end-to-end channel is the product of erasure channels Lambda_tau."""
    h, u, tau, v = random_channel(n, seed=10 + n)
    choi = choi_operator(u.conj().T @ h @ v)
    assert_allclose(choi, product_choi([erasure_choi(t) for t in tau]), atol=1e-12)
    # Without the transformations, the same channel does not factorize.
    if n > 1:
        assert np.abs(choi_operator(h) - choi).max() > 1e-2


def test_factorization_holds_for_a_subset_of_the_matched_modes():
    h, u, tau, v = random_channel(4, seed=3)
    selected = [0, 2]
    choi = choi_operator((u.conj().T @ h @ v)[np.ix_(selected, selected)])
    assert_allclose(choi, product_choi([erasure_choi(tau[k]) for k in selected]), atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_fast_statistics_agree_with_the_calculation_in_fock_space(n):
    h = random_channel(n, seed=20 + n)[0]
    fast, slow = photons.shared_states(h), fock.shared_states(h)
    assert fast.keys() == slow.keys()
    for kept, state in fast.items():
        assert_allclose(state, slow[kept], atol=1e-13)


def test_code_agrees_with_the_calculation_in_fock_space():
    h = random_channel(4, seed=5)[0]
    fast, slow = photons.shared_states(h, code_encoder()), fock.shared_states(h, code_encoder())
    for kept in ((0, 1, 2, 3), (0, 1, 3), (2,), ()):
        assert_allclose(fast[kept], slow[kept], atol=1e-13)


def test_fidelity_from_the_choi_operator():
    h = random_channel(3, seed=7)[0]
    choi = choi_operator(h)
    kept, correct = pair_statistics(photons.pair_probabilities(h))
    for pair in range(3):
        probability, fidelity = bell_state_fidelity(choi, 3, pair)
        assert_allclose([probability, probability * fidelity], [kept[pair], correct[pair]])


def test_entanglement_fidelity_from_the_choi_operator():
    """Bob replaces each flagged qubit by one with random polarization."""
    h = random_channel(2, seed=8)[0]
    state = choi_operator(h).reshape(2, 2, 3, 3, 2, 2, 3, 3) / 4
    for axes in ((2, 6), (3, 7)):
        blocks = np.moveaxis(state, axes, (0, 1))
        replaced = blocks[:2, :2] + np.multiply.outer(np.eye(2) / 2, blocks[2, 2])
        state = np.moveaxis(replaced, (0, 1), axes)
    pairs = np.eye(4).ravel() / 2  # two Bell pairs in the order R_1, R_2, A'_1, A'_2
    fidelity = (pairs @ state.reshape(16, 16) @ pairs).real
    assert_allclose(entanglement_fidelity(photons.pair_probabilities(h)), fidelity)


def test_isometry_describes_the_lost_light():
    h = random_channel(4, seed=9)[0]
    w = isometry(h)
    assert_allclose(w.conj().T @ w, np.eye(4), atol=1e-12)
    assert_allclose(w[:4], h)
