"""Transmission strategies with exact and with imperfect CSI."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import unitary_group

from qumimo_asm.parameters import Parameters
from qumimo_asm.photons import dagger
from qumimo_asm.strategies import (
    AdaptiveLink,
    Comparison,
    Devices,
    Performance,
    closest_isometry,
    complete,
    fewest_photons,
    gain,
    highest_rate,
    select_photons,
)

IDEAL = Parameters(phase_error_rad=0.0, crosstalk_db=-np.inf)


def channels(realizations, equal=False):
    """Random channel matrices that do not change between the estimation and the transmission."""
    rng = np.random.default_rng(8)
    u, v = (unitary_group.rvs(4, size=realizations, random_state=rng) for _ in range(2))
    tau = np.sort(rng.uniform(0.02, 1, (realizations, 4)))[:, ::-1]
    if equal:
        tau = np.repeat(tau[:, :1], 4, axis=1)
    h = u * np.sqrt(tau)[:, None, :] @ dagger(v)
    return np.repeat(h[:, None], 3, axis=1), tau, u, v


def test_asm_with_exact_csi_uses_the_matched_modes():
    h, tau, _, _ = channels(6)
    link = AdaptiveLink(h, Devices(range(6), IDEAL, draws=1))
    for n in range(2, 5):
        transmission = link.asm(n)
        expected = np.sqrt(tau[:, :n])[..., None] * np.eye(n)
        assert_allclose(transmission.matrices[0], expected, atol=1e-10)
        assert_allclose(transmission.predicted, tau[:, :n].sum(axis=1))
    assert_allclose(link.asm(1).matrices[0, :, 0, 0] ** 2, tau[:, 0])


def test_adaptation_at_one_station_with_exact_csi():
    """End-to-end matrices V Sigma V† for Rx combining and U Sigma U† for Tx precoding."""
    h, tau, u, v = channels(6)
    link = AdaptiveLink(h, Devices(range(6), IDEAL, draws=1))
    sigma = np.sqrt(tau)[:, None, :]
    assert_allclose(link.rx_combining(4).matrices[0], v * sigma @ dagger(v), atol=1e-10)
    assert_allclose(link.tx_precoding(4).matrices[0], u * sigma @ dagger(u), atol=1e-10)


def test_one_station_is_sufficient_for_equal_transmissivities():
    h, tau, _, _ = channels(4, equal=True)
    link = AdaptiveLink(h, Devices(range(4), IDEAL, draws=1))
    for transmission in (link.rx_combining(4), link.tx_precoding(4), link.asm(4)):
        assert_allclose(transmission.predicted, tau.sum(axis=1), rtol=1e-6)


def test_asm_has_the_highest_rate_with_exact_csi():
    h, tau, _, _ = channels(20)
    performance = Comparison(h, tau[:, 0], Devices(range(20), IDEAL, draws=1)).all()
    assert_allclose(performance["asm"].rate, tau.sum(axis=1), rtol=1e-6)
    for strategy, result in performance.items():
        assert np.all(result.rate <= performance["asm"].rate + 1e-9), strategy


def test_device_loss_reduces_every_adaptive_strategy():
    h = channels(3)[0]
    lossy = Devices(range(3), replace(IDEAL, device_loss_db=1.0), draws=1)
    ideal = Devices(range(3), IDEAL, draws=1)
    for strategy, passes in (("tx", 1), ("rx", 1), ("asm", 2)):
        a = AdaptiveLink(h, ideal).transmission(strategy, 4).matrices
        b = AdaptiveLink(h, lossy).transmission(strategy, 4).matrices
        assert_allclose(b, a * 10 ** (-passes / 20), atol=1e-10)


def test_device_crosstalk_has_the_given_power():
    devices = Devices(range(400), Parameters(), draws=1)
    power = np.mean(abs(devices.rx_photons) ** 2, axis=0)
    assert_allclose(power[~np.eye(4, dtype=bool)], 10**-2.25, rtol=0.25)
    unitary = devices.tx_pilots @ dagger(devices.tx_pilots)
    assert_allclose(unitary, np.broadcast_to(np.eye(4), unitary.shape), atol=1e-12)


def test_more_receive_modes_never_change_the_photons_that_arrive():
    """With 6 receive modes, Bob maps the light to four outputs without loss."""
    rng = np.random.default_rng(2)
    w = unitary_group.rvs(8, size=5, random_state=rng)[:, :6, :4]
    h = np.repeat(w[:, None], 3, axis=1)
    link = AdaptiveLink(h, Devices(range(5), IDEAL, draws=1))
    for transmission in (link.rx_combining(4), link.asm(4)):
        assert_allclose(
            np.sum(abs(transmission.matrices[0]) ** 2, axis=(1, 2)),
            np.sum(abs(w) ** 2, axis=(1, 2)),
            rtol=1e-8,
        )


def test_selection_rule():
    """Alice sends a photon in every mode whose estimated transmissivity is at least tau_min."""
    tau = np.array([[0.9, 0.8, 0.3, 0.1], [0.3, 0.2, 0.1, 0.05]])
    predicted = np.cumsum(tau, axis=1).T
    assert_allclose(select_photons(predicted, 0.25), [3, 1])
    assert_allclose(select_photons(predicted, 0.0), [4, 4])
    # At least the strongest mode is always used.
    assert_allclose(select_photons(predicted, 0.95), [1, 1])


def test_setting_with_the_highest_rate_and_gain():
    one = np.ones(4)
    options = [Performance(x * one, n * one) for x, n in ((1.0, 1), (1.5, 2), (1.5, 3))]
    assert highest_rate(options) is options[1]
    best, (value, low, high) = gain({"tx": options[0], "rx": options[1], "asm": options[1]})
    assert best == "rx"
    assert_allclose((value, low, high), 0, atol=1e-12)


def test_fewest_photons_with_two_alternating_settings():
    rate, photons = fewest_photons([1.0, 2.0], [1.0, 3.0])
    # 95% of the maximum: 90% of the channel uses with three photons and 10% with one
    assert_allclose([rate, photons], [1.9, 0.9 * 3 + 0.1])
    assert fewest_photons([1.96, 2.0], [1.0, 3.0]) == (1.96, 1.0)


def test_closest_isometry():
    rng = np.random.default_rng(3)
    m = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))
    q = closest_isometry(m)
    assert_allclose(dagger(q) @ q, np.eye(2), atol=1e-12)
    for other in unitary_group.rvs(4, size=20, random_state=rng)[..., :2]:
        assert np.linalg.norm(m - q) < np.linalg.norm(m - other)
    full = complete(q)
    assert_allclose(dagger(full) @ full, np.eye(4), atol=1e-12)
    assert_allclose(full[:, :2], q)


@pytest.mark.parametrize("photons", [2, 3])
def test_unused_modes_do_not_depend_on_rounding_errors(photons):
    rng = np.random.default_rng(5)
    estimate = rng.standard_normal((500, 4, photons, 2)) @ (1, 1j)
    unitary = complete(closest_isometry(estimate))
    assert_allclose(dagger(unitary) @ unitary, np.tile(np.eye(4), (500, 1, 1)), atol=1e-11)
    changed = complete(closest_isometry(estimate * (1 + 1e-10)))
    assert_allclose(changed, unitary, atol=1e-8)
