"""Laguerre-Gaussian modes, telescopes, phase screens and vacuum propagation."""

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import j0

from qumimo_asm.link import GRID, MAP_GRID, MAP_SCREENS
from qumimo_asm.optics import Aperture, Grid, PhaseScreens, laguerre_gauss, mode_indices
from qumimo_asm.parameters import Parameters, screens_needed

PAPER = Parameters()


def test_parameters_of_the_paper():
    assert round(1e3 * PAPER.beam_radius_m, 1) == 24.7
    assert_allclose(PAPER.structure_parameter(2.5), 7.86e-15, rtol=1e-3)
    assert round(1e3 * PAPER.round_trip_s, 2) == 0.02
    assert PAPER.fried_parameter(0) == np.inf
    # Rytov variance of each slab of at most 0.1
    assert screens_needed(2.5) == 6
    assert screens_needed(10) == MAP_SCREENS == 13
    assert 0.64 < GRID.width_m < MAP_GRID.width_m < 1.42


def test_modes_are_orthonormal():
    grid = Grid(2e-3, 128)
    x, y = np.meshgrid(grid.axis_m, grid.axis_m)
    assert mode_indices(2) == [(0, 0), (0, -1), (0, 1), (1, 0), (0, -2), (0, 2)]
    fields = laguerre_gauss(x, y, mode_indices(3), 0.03, 3000, 810e-9).reshape(10, -1)
    assert_allclose(fields.conj() @ fields.T * grid.spacing_m**2, np.eye(10), atol=1e-8)


def test_telescope_area():
    aperture = Aperture.circular(GRID, 0.09)
    area = aperture.coverage.sum() * GRID.spacing_m**2
    assert_allclose(area, np.pi * 0.045**2, rtol=1e-3)


def structure_function(distance, outer, inner):
    """Integral over the modified von Karman spectrum for a Fried parameter of 1 m."""

    def density(f):
        spectrum = 0.0229 * (f**2 + outer**-2) ** (-11 / 6)
        return spectrum * np.exp(-((2 * np.pi * inner / 5.92 * f) ** 2)) * f

    edges = np.r_[0, np.geomspace(1e-3, 600, 60)]
    integrals = [
        quad(lambda f: density(f) * (1 - j0(2 * np.pi * f * distance)), a, b, limit=200)[0]
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    ]
    return 4 * np.pi * sum(integrals)


def test_phase_screens_have_the_structure_function_of_the_turbulence():
    """Within 3% up to the diameter of the telescopes, as stated in Section 8.4."""
    outer, inner = PAPER.outer_scale_m, PAPER.inner_scale_m
    screens = PhaseScreens(GRID, outer, inner)
    distances = np.array([4, 8, 16, 32, 48, 64]) * GRID.spacing_m
    theory = [structure_function(d, outer, inner) for d in distances]
    for x, y in ((distances, 0), (0, distances), (distances / np.sqrt(2),) * 2):
        assert_allclose(screens.structure_function(x, y), theory, rtol=0.03)


def test_random_screens_have_the_expected_structure_function():
    grid = Grid(5.6e-3, 116)
    screens = PhaseScreens(grid, 16, 0.005)
    squares = []
    for seed in range(60):
        screen = screens.draw(np.random.SeedSequence(seed))[0].astype(float)
        squares.append([np.mean((screen[:, 8:] - screen[:, :-8]) ** 2)])
    expected = screens.structure_function(8 * grid.spacing_m, 0)
    assert_allclose(np.mean(squares, axis=0), expected, rtol=0.08)


def test_screens_move_with_the_wind():
    grid = Grid(2e-3, 64)
    screens = PhaseScreens(grid, 16, 0.005)
    start, moved = screens.draw(np.random.SeedSequence(3), (0.0, 4 * grid.spacing_m))
    assert_allclose(moved[:, 4:], start[:, :-4], atol=2e-4 * abs(start).max())
