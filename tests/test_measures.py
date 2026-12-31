"""Rates, fidelities, non-outage probability and statistical uncertainty."""

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import unitary_group

from qumimo_asm.codes import (
    code_encoder,
    code_one_way_rate,
    code_two_way_rate,
    logical_probabilities,
    symmetric_arrivals,
    symmetric_one_way_rate,
    symmetric_two_way_rate,
)
from qumimo_asm.intervals import bootstrap, mean_interval, relative_gain
from qumimo_asm.measures import (
    bell_state_fidelity,
    entanglement_fidelity,
    mean_fidelity,
    non_outage,
    one_way_rate,
    pair_statistics,
    two_way_rate,
    weighted_entropy,
)
from qumimo_asm.photons import pair_probabilities

TAU = np.array([0.9, 0.6, 0.45, 0.2])
MATCHED = np.diag(np.sqrt(TAU))


def test_rates_of_independent_erasure_channels():
    """Two-way: sum of tau_k. One-way: sum of [2 tau_k - 1]_+."""
    p = pair_probabilities(MATCHED)
    assert_allclose(two_way_rate(p), TAU.sum())
    assert_allclose(one_way_rate(p), 0.8 + 0.2)


def test_matched_modes_give_the_highest_rate():
    """No unitary matrices V and U exceed the sum of the transmissivities."""
    rng = np.random.default_rng(4)
    u, v = (unitary_group.rvs(4, size=50, random_state=rng) for _ in range(2))
    assert two_way_rate(pair_probabilities(u @ MATCHED @ v)).max() < TAU.sum()


def test_entanglement_fidelity_includes_the_loss():
    """Matched modes: product of tau_k + (1 - tau_k) / 4."""
    assert_allclose(
        entanglement_fidelity(pair_probabilities(MATCHED)), np.prod(TAU + (1 - TAU) / 4)
    )
    # If two photons exchange their modes, no pair is flagged, but both have a fidelity of 1/4.
    exchange = np.eye(2)[::-1]
    assert_allclose(entanglement_fidelity(pair_probabilities(exchange)), 1 / 4)


def test_bell_state_fidelity_and_non_outage_probability():
    kept, correct = pair_statistics(pair_probabilities(MATCHED))
    assert_allclose(kept, TAU)
    assert_allclose(bell_state_fidelity(kept, correct), 1)
    # Crosstalk of 20% between two modes without loss
    c, s = np.sqrt(0.8), np.sqrt(0.2)
    kept, correct = pair_statistics(pair_probabilities(np.array([[c, s], [-s, c]])))
    fidelity = bell_state_fidelity(kept, correct)
    assert 0.8 < fidelity[0] < 1
    assert_allclose(mean_fidelity(kept, correct), fidelity[0])
    assert non_outage(np.ones((2, 2)), np.array([[0.95, 0.85], [0.9, 0.2]])) == 0.5


def test_entropy_is_weighted_with_the_probability():
    assert_allclose(weighted_entropy(np.array([0.25, 0.25, 0, 0])), 0.5)
    assert_allclose(weighted_entropy(np.zeros(4)), 0)


def test_code_corrects_one_erasure():
    encoder = code_encoder()
    assert_allclose(encoder.T @ encoder, np.eye(4), atol=1e-15)
    tau = np.array([1, 1, 0.3, 1.0])
    p = pair_probabilities(np.diag(np.sqrt(tau)))
    assert_allclose(code_two_way_rate(p), 2)
    assert_allclose(code_one_way_rate(p), 2)
    # Two erasures cannot be corrected, and Bob then flags both pairs.
    tau = np.array([0.7, 1, 0.3, 1.0])
    corrected = 1 - 0.3 * 0.7
    logical = logical_probabilities(np.diag(np.sqrt(tau)))
    assert_allclose(logical[0, 0], corrected)
    assert_allclose(logical.sum(), corrected)


def test_code_does_not_detect_exchanged_photons():
    """The stabilizers do not change if two photons exchange their modes."""
    exchange = np.eye(4)[[1, 0, 2, 3]]
    logical = logical_probabilities(exchange)
    assert_allclose(logical.sum(), 1)
    assert logical[0, 0] < 0.5


def test_symmetric_states_tolerate_crosstalk():
    u = unitary_group.rvs(4, random_state=6)
    assert_allclose(symmetric_two_way_rate(symmetric_arrivals(u[:, :3])), 2)
    assert_allclose(symmetric_one_way_rate(symmetric_arrivals(u[:, :3])), 2)
    # One of three photons is always lost: log2(4/2) = 1 ebit, and log2(3/2) without Bob's report
    h = np.diag([1, 1, 0.0])
    assert_allclose(symmetric_two_way_rate(symmetric_arrivals(h)), 1)
    assert_allclose(symmetric_one_way_rate(symmetric_arrivals(h)), np.log2(3 / 2))


def test_statistical_uncertainty():
    rng = np.random.default_rng(1)
    values = rng.normal(2, 1, 400)
    center, low, high = mean_interval(values)
    assert_allclose(high - low, 2 * 1.966 * values.std(ddof=1) / 20, rtol=1e-3)
    resampled = bootstrap(lambda x: x, values)
    assert_allclose(resampled, (center, low, high), atol=0.02)
    # Paired comparison: a common factor has no uncertainty.
    assert_allclose(relative_gain(1.2 * values, values), 20)
