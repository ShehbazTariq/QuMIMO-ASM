"""Channel matrices of the free-space link, compared with the stored tables of the paper."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qumimo_asm.ensemble import Channels, Setting, simulate
from qumimo_asm.link import CSI_RX, CSI_TX, PHOTONS, FreeSpaceLink
from qumimo_asm.parameters import Parameters
from qumimo_asm.strategies import STRATEGIES, Comparison, Devices
from qumimo_asm.tables import column, read_table, select

DATA = Path(__file__).resolve().parents[1] / "data"
SEEDS = (1, 2, 3)


@pytest.fixture(scope="module")
def link():
    return FreeSpaceLink()


@pytest.fixture(scope="module")
def realizations(link):
    """Channel matrices and SISO transmissivities for each Rytov variance."""
    result = {}
    for rytov in (0.0, 2.5):
        matrices, siso = zip(*(link.realization(seed, rytov) for seed in SEEDS), strict=True)
        result[rytov] = np.array(matrices), np.array(siso)
    return result


def test_modes_couple_only_weakly_in_vacuum_without_pointing_error(link):
    """Only LG00 and LG10 overlap slightly, since the telescopes cut off the outer part."""
    vacuum = [link._transmission(0.0)] * link.number_of_screens
    h = link.receive.conj().T @ link.propagate(link.transmit, vacuum)
    crosstalk = abs(h) ** 2 * (1 - np.eye(4))
    assert crosstalk[0, 3] < 0.01
    crosstalk[0, 3] = 0
    assert crosstalk.max() < 1e-8
    power = np.diag(abs(h) ** 2)
    assert 0.95 < power[0] < 1
    assert power[3] < power[1] < power[0]


def test_transmit_and_receive_modes_are_orthonormal(link):
    for modes in (link.transmit, link.receive):
        assert_allclose(modes.conj().T @ modes, np.eye(4), atol=1e-5)


def test_channel_is_lossy_and_changes_with_time(realizations):
    for matrices, siso in realizations.values():
        assert np.linalg.norm(matrices, 2, axis=(-2, -1)).max() <= 1 + 1e-4
        assert np.all((siso > 0) & (siso <= 1))
        change = [np.linalg.norm(matrices[:, t] - matrices[:, PHOTONS]) for t in (CSI_TX, CSI_RX)]
        assert 0 < change[1] < change[0]


@pytest.mark.parametrize("rytov", [0.0, 2.5])
def test_probabilities_of_figure_2(realizations, rytov):
    rows = select(read_table(DATA / "figure2ab_fixed_modes.csv"), rytov_variance=rytov)
    power = abs(realizations[rytov][0][:, PHOTONS]) ** 2
    for index, seed in enumerate(SEEDS):
        chosen = select(rows, seed=float(seed))
        assert_allclose(np.diag(power[index]), column(chosen, "correct_mode"), atol=1e-4)
        assert_allclose(1 - power[index].sum(axis=0), column(chosen, "loss"), atol=1e-4)


def test_diffraction_alone_in_figure_6():
    """Without pointing errors and turbulence, nothing is random and one seed is enough."""
    link = FreeSpaceLink(Parameters(pointing_rad=0.0))
    power = abs(link.realization(7, 0.0)[0][PHOTONS]) ** 2
    rows = read_table(DATA / "figure6_impairments.csv")
    (row,) = select(rows, impairment="turbulence", rytov_variance=0)
    assert_allclose(np.trace(power) / 4, row["correct_mode"], atol=1e-4)
    assert_allclose(1 - power.sum() / 4, row["loss"], atol=1e-4)


@pytest.mark.parametrize("rytov", [0.0, 2.5])
def test_rates_of_figure_4(realizations, rytov):
    """The rates of three realizations from a new simulation agree with the stored table."""
    matrices, siso = realizations[rytov]
    comparison = Comparison(matrices, siso, Devices(SEEDS))
    table = select(read_table(DATA / "figure4a_realizations.csv"), rytov_variance=rytov)
    rows = [row for row in table if row["seed"] in SEEDS]
    settings = select(read_table(DATA / "figure4a_rates.csv"), rytov_variance=rytov)
    for strategy in STRATEGIES:
        if strategy in ("tx", "rx", "asm"):
            photons = column(rows, f"photons_{strategy}").astype(int)
            rate = comparison.candidates(strategy)[1][photons - 1, np.arange(len(SEEDS))]
        else:
            (row,) = select(settings, strategy=strategy)
            modes = tuple(map(int, row["setting"].split()[1:])) or None
            (option,) = [x for x in comparison.settings(strategy) if x.modes == modes]
            rate = option.rate
        assert_allclose(rate, column(rows, strategy), atol=2e-3, err_msg=strategy)


def test_one_setting_changes_only_its_own_random_numbers(link):
    """The pointing errors do not depend on the turbulence and scale with their standard deviation."""
    weaker = FreeSpaceLink.pointing
    half = Parameters(pointing_rad=0.5 * link.parameters.pointing_rad)

    class Half:
        parameters = half

    for full_station, half_station in zip(link.pointing(5), weaker(Half, 5), strict=True):
        assert_allclose(half_station, 0.5 * full_station)


def test_results_do_not_depend_on_the_number_of_workers(tmp_path):
    settings = [Setting(1.25, Parameters(length_m=1000.0), screens=6)]
    (one,) = simulate(settings, seeds=(4, 5), workers=1)
    (two,) = simulate(settings, seeds=(4, 5), workers=2)
    assert_allclose(one.matrices, two.matrices, atol=1e-6)
    one.save(tmp_path / "channels.npz", settings[0])
    stored = Channels.load(tmp_path / "channels.npz")
    assert_allclose(stored.matrices, one.matrices)
    assert_allclose(stored.first(1).seeds, [4])
