"""Statistics of indistinguishable photons behind the channel and Bob's check."""

from math import comb

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import unitary_group

from qumimo_asm.photons import arrival_probabilities, contraction, kept_sets, pair_probabilities


def test_two_photons_on_a_balanced_beam_splitter():
    """The coincidences come only from the antisymmetric Bell state of the two photons (HOM effect)."""
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    p = pair_probabilities(h)
    # Half of the inputs have the same polarization and always leave together. The
    # antisymmetric half of the others gives one photon in each output.
    assert_allclose(p[0, 1].sum(), 1 / 4)
    assert_allclose(p[(0,)].sum() + p[(1,)].sum(), 0, atol=1e-14)


def test_exchanged_photons_are_not_flagged():
    """If all photons arrive in other modes, Bob keeps every pair with a fidelity of 1/4."""
    p = pair_probabilities(np.roll(np.eye(3), 1, axis=0))
    assert_allclose(p[0, 1, 2].sum(), 1)
    assert_allclose(p[0, 1, 2].sum(axis=(1, 2)), 1 / 4)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_probabilities_are_complete(n):
    rng = np.random.default_rng(n)
    u = unitary_group.rvs(n + 1, random_state=rng)
    p = pair_probabilities(u[:n, :n])
    assert all(np.all(values >= 0) for values in p.values())
    assert set(p) == set(kept_sets(n)) - {()}
    assert sum(values.sum() for values in p.values()) <= 1 + 1e-12


def test_batches_and_single_matrices_agree():
    u = unitary_group.rvs(4, size=5, random_state=1)[:, :3, :3]
    batch = pair_probabilities(u)
    for index, h in enumerate(u):
        for kept, p in pair_probabilities(h).items():
            assert_allclose(batch[kept][index], p, atol=1e-14)


def test_arrivals_of_symmetric_states():
    """Photons in modes that do not couple are lost independently of each other."""
    t = 0.3
    expected = [comb(3, k) * t**k * (1 - t) ** (3 - k) for k in range(4)]
    assert_allclose(arrival_probabilities(t * np.eye(3)), expected, atol=1e-12)
    # A unitary transformation before the detection of all photons changes nothing.
    u = unitary_group.rvs(3, random_state=2)
    tau = np.diag([0.9, 0.5, 0.2])
    mean = arrival_probabilities(u.conj().T @ tau @ u) @ np.arange(4)
    assert_allclose(mean, 1.6)


def test_channel_with_gain_is_rejected():
    with pytest.raises(ValueError, match="lossy"):
        contraction(1.1 * np.eye(2))
    with pytest.raises(ValueError, match="square"):
        contraction(np.ones((2, 3)) / 9)
    assert np.linalg.norm(contraction((1 + 1e-6) * np.eye(2)), 2) <= 1
