"""Laguerre-Gaussian modes, apertures, phase screens and Fresnel propagation on a square grid."""

from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq
from scipy.special import eval_genlaguerre


@dataclass(frozen=True)
class Grid:
    """Square grid with an even number of points per axis, centered on the optical axis."""

    spacing_m: float
    points: int

    def __post_init__(self):
        if self.points % 2 or self.points < 8 or not self.spacing_m > 0:
            raise ValueError("The grid needs a positive spacing and an even number of points.")

    @property
    def width_m(self) -> float:
        return self.spacing_m * self.points

    @property
    def axis_m(self) -> np.ndarray:
        return (np.arange(self.points) - (self.points - 1) / 2) * self.spacing_m


def mode_indices(max_order: int) -> list[tuple[int, int]]:
    """Radial and azimuthal indices (p, ell) of all modes with 2p + |ell| <= max_order.

    The first four are (0, 0), (0, -1), (0, 1) and (1, 0). Orders 0 to q
    contain (q + 1)(q + 2)/2 modes.
    """
    return [
        ((order - abs(ell)) // 2, ell)
        for order in range(max_order + 1)
        for ell in sorted(range(-order, order + 1, 2), key=lambda ell: (abs(ell), ell))
    ]


def laguerre_gauss(x, y, indices, radius_m: float, focus_m: float, wavelength_m: float):
    """Fields of LG_{p,ell} beams in the plane of the transmit telescope, one row per mode.

    radius_m is the beam radius (1/e^2 of the intensity) in this plane, and the
    beam is focused at the distance focus_m. The phase is measured from the
    beam waist, so that it includes the Gouy phase of the mode.
    """
    r2 = x**2 + y**2
    t = 2 * r2 / radius_m**2
    angle = np.arctan2(y, x)
    gouy = np.arctan(np.pi * radius_m**2 / (wavelength_m * focus_m))
    common = np.exp(-r2 / radius_m**2 - 1j * np.pi * r2 / (wavelength_m * focus_m))
    fields = np.empty((len(indices), *np.shape(x)), dtype=complex)
    for field, (p, ell) in zip(fields, indices, strict=True):
        norm = np.sqrt(2 * factorial(p) / (np.pi * factorial(p + abs(ell)))) / radius_m
        radial = norm * t ** (abs(ell) / 2) * eval_genlaguerre(p, abs(ell), t)
        phase = ell * angle + (2 * p + abs(ell) + 1) * gouy
        field[...] = radial * common * np.exp(1j * phase)
    return fields


@dataclass(frozen=True)
class Aperture:
    """Grid points inside a circular telescope, as flat indices with coordinates and coverage.

    coverage is the fraction of the square cell around each point that lies
    inside the telescope.
    """

    index: np.ndarray
    x: np.ndarray
    y: np.ndarray
    coverage: np.ndarray

    @classmethod
    def circular(cls, grid: Grid, diameter_m: float) -> "Aperture":
        axis, cell, radius = grid.axis_m, grid.spacing_m, diameter_m / 2
        # Exact overlap along x for 16 horizontal lines through each cell.
        lines = axis[:, None] + cell * ((np.arange(16) + 0.5) / 16 - 0.5)
        chord = np.sqrt(np.clip(radius**2 - lines**2, 0, None))[..., None]
        overlap = np.minimum(axis + cell / 2, chord) - np.maximum(axis - cell / 2, -chord)
        fraction = np.clip(overlap, 0, None).mean(axis=1) / cell
        index = np.flatnonzero(fraction)
        row, column = np.divmod(index, grid.points)
        return cls(index, axis[column], axis[row], fraction.ravel()[index])

    @property
    def center(self) -> int:
        """Position in the arrays of a point next to the optical axis."""
        return int(np.argmin(self.x**2 + self.y**2))

    def image(self, values: np.ndarray, spacing_m: float) -> np.ndarray:
        """Values on a square around the telescope with rows along y, and zero outside of it."""
        column = np.rint((self.x - self.x.min()) / spacing_m).astype(int)
        row = np.rint((self.y - self.y.min()) / spacing_m).astype(int)
        image = np.zeros((row.max() + 1, column.max() + 1), np.asarray(values).dtype)
        image[row, column] = values
        return image


def _cell_power(fx, fy, spacing, outer_m, inner_m):
    """Phase variance in rad^2 of square spectral cells for a Fried parameter of 1 m.

    The modified von Karman spectrum times f^2, i.e., the variance of the phase
    gradient, is integrated over each cell and divided by f^2 at its center.
    This reproduces the structure function for distances below the period.
    """
    nodes, weights = np.polynomial.legendre.leggauss(4)
    total = np.zeros(np.broadcast_shapes(fx.shape, fy.shape))
    for dx, wx in zip(nodes * spacing / 2, weights, strict=True):
        for dy, wy in zip(nodes * spacing / 2, weights, strict=True):
            f2 = (fx + dx) ** 2 + (fy + dy) ** 2
            density = np.exp(-f2 * (2 * np.pi * inner_m / 5.92) ** 2)
            total += wx * wy * density * f2 * (f2 + outer_m**-2) ** (-11 / 6)
    center = fx**2 + fy**2
    total *= np.divide(1, center, out=np.zeros_like(center), where=center > 0)
    return 0.0229 * total * spacing**2 / 4


class PhaseScreens:
    """Gaussian phase screens with the modified von Karman spectrum.

    The screens are normalized to a Fried parameter of 1 m. For a slab with
    the Fried parameter r_0, multiply them by r_0^(-5/6).

    The Fourier grid supplies all spatial frequencies except the central block
    of 3 by 3 cells. Each of the subharmonic levels divides this block into 9 by
    9 cells and leaves its center to the next level.
    """

    def __init__(self, grid: Grid, outer_m: float, inner_m: float, levels: int = 3):
        n, spacing = grid.points, 1 / grid.width_m
        self.shape = n, n
        self.fy, self.fx = fftfreq(n, grid.spacing_m)[:, None], rfftfreq(n, grid.spacing_m)
        power = _cell_power(self.fx, self.fy, spacing, outer_m, inner_m)
        power[(abs(self.fx) < 1.5 * spacing) & (abs(self.fy) < 1.5 * spacing)] = 0
        # Single precision is sufficient and halves the memory.
        self.amplitude = (n * np.sqrt(power)).astype(np.float32)
        self.low = []
        for level in range(levels):
            spacing /= 3
            f = np.arange(-4, 5) * spacing
            power = _cell_power(f, f[:, None], spacing, outer_m, inner_m)
            if level < levels - 1:
                power[3:6, 3:6] = 0
            waves = np.exp(2j * np.pi * np.outer(grid.axis_m, f))
            self.low.append((np.sqrt(power), waves, f))

    def draw(self, stream, shifts_m=(0.0,)) -> list[np.ndarray]:
        """One random screen in rad, moved along x by each of the given distances."""
        rng = np.random.Generator(np.random.PCG64(stream))
        spectrum = rfft2(rng.standard_normal(self.shape)) * self.amplitude
        low = []
        for amplitude, waves, f in self.low:
            real, imaginary = rng.standard_normal((2, *amplitude.shape))
            low.append((amplitude * (real + 1j * imaginary), waves, f))
        screens = []
        for shift in shifts_m:
            phase = irfft2(spectrum * np.exp(-2j * np.pi * self.fx * shift), self.shape)
            for coefficients, waves, f in low:
                moved = coefficients * np.exp(-2j * np.pi * f * shift)
                phase += ((waves @ moved) @ waves.T).real
            screens.append(phase.astype(np.float32))
        return screens

    def structure_function(self, x_m, y_m) -> np.ndarray:
        """Expected mean square phase difference in rad^2 between points at a distance (x, y)."""
        power = 2 * (self.amplitude.astype(float) / self.shape[0]) ** 2
        # All columns except the zero and the highest frequency represent two cells.
        power[:, [0, -1]] /= 2
        result = []
        for x, y in np.broadcast(x_m, y_m):
            total = 2 * np.sum(power * (1 - np.cos(2 * np.pi * (self.fx * x + self.fy * y))))
            for amplitude, _, f in self.low:
                wave = 1 - np.cos(2 * np.pi * (f * x + f[:, None] * y))
                total += 2 * np.sum(amplitude**2 * wave)
            result.append(total)
        return np.array(result)


def fresnel_factor(grid: Grid, distance_m: float, wavelength_m: float) -> np.ndarray:
    """Transfer function of vacuum propagation for one transverse axis.

    Frequencies at which the phase is undersampled are removed. This light
    would cross half of the grid in one step.
    """
    f = fftfreq(grid.points, grid.spacing_m)
    response = np.exp(-1j * np.pi * wavelength_m * distance_m * f**2)
    response[2 * wavelength_m * distance_m * abs(f) > grid.width_m] = 0
    return response


def absorbing_edge(grid: Grid) -> np.ndarray:
    """Attenuation for one axis that prevents light from re-entering at the opposite edge."""
    edge = np.clip((grid.width_m / 2 - abs(grid.axis_m)) / (grid.width_m / 8), 0, 1)
    return np.sin(np.pi / 2 * edge) ** 2
