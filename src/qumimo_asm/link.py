"""Channel matrices of a free-space optical link with turbulence and tracked telescopes.

Every realization gives the channel matrix at three times: when Alice's CSI is
measured, when Bob's CSI is measured, and when the photons arrive. Between two
times the phase screens move with the wind and the pointing errors drift.
"""

import numpy as np
from scipy.fft import fft2, ifft2

from qumimo_asm.optics import (
    Aperture,
    Grid,
    PhaseScreens,
    absorbing_edge,
    fresnel_factor,
    laguerre_gauss,
    mode_indices,
)
from qumimo_asm.parameters import Parameters

CSI_TX, CSI_RX, PHOTONS = 0, 1, 2
"""Position of the three times in all arrays of channel matrices."""

GRID = Grid(spacing_m=0.09 / 64, points=462)
"""Grid of the 3 km link up to a Rytov variance of 2.5, for six phase screens."""

MAP_GRID = Grid(spacing_m=1.35e-3, points=1050)
MAP_SCREENS = 13
"""Grid and phase screens for links of 1 to 5 km up to a Rytov variance of 10."""

# Every random quantity of a realization has its own stream of random numbers.
# Changing one setting therefore leaves all other random numbers unchanged.
POINTING_TX, POINTING_RX, SECOND_DRIFT = 11, 13, 78

BASIS_ORDER = 14
BASIS_RADIUS = 0.236
"""Highest order and beam radius in telescope diameters of the modes that span Alice's fields."""


SIGNS_TX = np.array([-1, 1, -1, -1])
SIGNS_RX = np.array([1, 1, -1, 1])
"""Signs of the four modes relative to the Gram-Schmidt method.

They have no physical meaning. They are fixed only because the random crosstalk of
the mode devices depends on them, so that the seeds reproduce the values of the paper.
"""


def _direction(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def gram_schmidt(vectors: np.ndarray) -> np.ndarray:
    """Orthonormalize the columns one after the other, starting with the first column."""
    q, r = np.linalg.qr(vectors)
    diagonal = np.diag(r)
    return q * (diagonal / abs(diagonal))


class FreeSpaceLink:
    """Propagation operator K of the paper and its matrix elements between spatial modes.

    Fields are vectors with one element per grid point inside the telescope.
    Their squared norm is the power relative to one transmitted photon.
    """

    def __init__(
        self,
        parameters: Parameters = Parameters(),
        *,
        grid: Grid = GRID,
        screens: int = 6,
        receive_modes: int = 4,
    ):
        self.parameters, self.grid, self.number_of_screens = parameters, grid, screens
        wavelength, length = parameters.wavelength_m, parameters.length_m
        diameter = parameters.telescope_m
        if grid.width_m * 0.75 < diameter:
            raise ValueError("The telescope must fit inside the absorbing edge of the grid.")
        self.aperture = Aperture.circular(grid, diameter)
        slab = length / screens
        edge = absorbing_edge(grid).astype(np.float32)
        self._absorber = edge[:, None] * edge
        # Alice to the first screen, between the centers of the slabs, last screen to Bob
        self._steps = []
        for distance in (slab / 2, slab, slab / 2):
            factor = fresnel_factor(grid, distance, wavelength)
            self._steps.append((factor[:, None] * factor).astype(np.complex64))
        self._screens = PhaseScreens(grid, parameters.outer_scale_m, parameters.inner_scale_m)
        self._last_draw = None

        index = self.aperture.index
        n = grid.points
        position = np.full(n * n, -1)
        position[index] = np.arange(len(index))
        self._neighbors = []
        for offset in (1, n):
            second = position[index + offset]
            first = np.flatnonzero(second >= 0)
            self._neighbors.append((first, second[first]))
        self._curvature = np.exp(
            0.5j * parameters.wavenumber / length * (self.aperture.x**2 + self.aperture.y**2)
        )

        basis = self._modes(BASIS_ORDER, BASIS_RADIUS * diameter) * self.aperture.coverage
        self.basis = np.linalg.qr(basis.T)[0]
        vacuum = [self._transmission(0.0)] * screens
        modes = self.transmit_modes(max(receive_modes, 4))
        self.transmit = modes[:, :4]
        self.receive = gram_schmidt(self.propagate(modes, vacuum))
        self.receive[:, :4] *= SIGNS_TX * SIGNS_RX
        self.siso = self._siso_beam(vacuum)
        self._vacuum_tilts = 0.0, 0.0
        self._vacuum_tilts = self._arrival_tilt_tx(vacuum), self._arrival_tilt_rx(vacuum)

    # Spatial modes

    def _modes(self, order, radius):
        a, p = self.aperture, self.parameters
        indices = mode_indices(order)
        return laguerre_gauss(a.x, a.y, indices, radius, p.length_m, p.wavelength_m)

    def _orthonormal(self, order):
        """LG modes up to an order in Alice's basis, orthonormalized one after the other."""
        fields = self._modes(order, self.parameters.beam_radius_m) * self.grid.spacing_m
        return gram_schmidt(self.basis.conj().T @ fields.T)

    def transmit_modes(self, count: int) -> np.ndarray:
        """The first LG modes, focused on Bob and orthonormal in Alice's telescope (columns)."""
        order = next(q for q in range(BASIS_ORDER) if (q + 1) * (q + 2) // 2 >= count)
        modes = self.basis @ self._orthonormal(order)[:, :count]
        modes[:, :4] *= SIGNS_TX
        return modes

    def _siso_beam(self, vacuum):
        """Superposition of the six lowest LG modes that has the highest transmissivity in vacuum."""
        modes = self.basis @ self._orthonormal(2)
        right = np.linalg.svd(self.propagate(modes, vacuum), full_matrices=False)[2]
        return modes @ right[:1].conj().T

    # Propagation

    def _transmission(self, phase):
        """Phase screen and absorbing edge as one factor."""
        return (np.exp(1j * phase) * self._absorber).astype(np.complex64)

    def _step(self, field, factor):
        return ifft2(fft2(field, overwrite_x=True) * factor, overwrite_x=True)

    def propagate(self, fields: np.ndarray, screens: list) -> np.ndarray:
        """Propagate the columns from Alice's to Bob's telescope and truncate them there."""
        n, index = self.grid.points, self.aperture.index
        first, between, last = self._steps
        received = np.empty((len(index), fields.shape[1]), dtype=complex)
        for column, source in zip(received.T, fields.T, strict=True):
            field = np.zeros(n * n, np.complex64)
            field[index] = source
            field = self._step(field.reshape(n, n), first)
            for q, screen in enumerate(screens, start=1):
                field = self._step(field * screen, between if q < len(screens) else last)
            column[:] = field.ravel()[index]
        return received * np.sqrt(self.aperture.coverage)[:, None]

    def _beacon_from_rx(self, screens):
        """Field at Alice's telescope of a point source at the center of Bob's telescope."""
        n, index, center = self.grid.points, self.aperture.index, self.aperture.center
        first, between, last = self._steps
        field = np.zeros(n * n, np.complex64)
        field[index[center]] = np.sqrt(self.aperture.coverage[center])
        field = field.reshape(n, n)
        for q, screen in enumerate(reversed(screens)):
            field = self._step(field, last if q == 0 else between) * screen
        return self._step(field, first).ravel()[index]

    # Tracking with a beacon from the other station

    def _mean_tilt(self, field):
        """Mean slope of the phase front in rad along x and y."""
        slopes = [np.angle(np.sum(field[b] * field[a].conj())) for a, b in self._neighbors]
        return np.array(slopes) / (self.grid.spacing_m * self.parameters.wavenumber)

    def _arrival_tilt_tx(self, screens):
        """Direction in which Alice sends her beam, i.e., against the arriving beacon light."""
        beacon = self._beacon_from_rx(screens).conj()
        smooth = self.basis @ (self.basis.conj().T @ beacon)
        return self._mean_tilt(smooth * self._curvature) - self._vacuum_tilts[0]

    def _arrival_tilt_rx(self, screens):
        """Direction from which the light of Alice's beacon arrives at Bob."""
        source = self.basis @ self.basis[self.aperture.center].conj()
        beacon = self.propagate(source[:, None], screens)[:, 0]
        return self._mean_tilt(beacon * self._curvature.conj()) - self._vacuum_tilts[1]

    def _tilt(self, angles):
        x, y = self.aperture.x, self.aperture.y
        phase = self.parameters.wavenumber * (angles[0] * x + angles[1] * y)
        return np.exp(1j * phase)[:, None]

    # Realizations

    def phase_screens(self, seed: int) -> list:
        """Normalized phase screens [time][slab] of one realization, moved by the wind."""
        step = self.parameters.wind_m_s * self.parameters.csi_age_s
        if self._last_draw is None or self._last_draw[0] != seed:
            streams = np.random.SeedSequence(seed).spawn(self.number_of_screens)
            draws = [self._screens.draw(stream, (0.0, step, 2 * step)) for stream in streams]
            self._last_draw = seed, list(zip(*draws, strict=True))
        return self._last_draw[1]

    def pointing(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Pointing errors in rad of Alice and of Bob, with the axes time and direction."""
        errors = []
        last = np.random.default_rng([seed, SECOND_DRIFT]).uniform(0, 2 * np.pi, 2)
        for stream, second in zip((POINTING_TX, POINTING_RX), last, strict=True):
            rng = np.random.default_rng([seed, stream])
            start = self.parameters.pointing_rad * rng.standard_normal(2)
            drift = self.parameters.drift_rad * _direction(rng.uniform(0, 2 * np.pi))
            end = drift + self.parameters.drift_rad * _direction(second)
            errors.append(start + np.array([np.zeros(2), drift, end]))
        return tuple(errors)

    def received_light(self, seed: int, rytov: float, transmit: np.ndarray | None = None) -> list:
        """Fields in Bob's telescope at the times CSI_TX, CSI_RX and PHOTONS.

        Every field has one column for each transmit mode, by default the four LG
        modes. At the time PHOTONS, the SISO beam follows as the last column.
        """
        transmit = self.transmit if transmit is None else transmit
        fried = self.parameters.fried_parameter(rytov, self.number_of_screens)
        strength = np.float32(fried ** (-5 / 6))
        tilt_tx, tilt_rx = self.pointing(seed)
        fields = []
        for time, normalized in enumerate(self.phase_screens(seed)):
            screens = [self._transmission(strength * phase) for phase in normalized]
            if time == CSI_TX:
                # Both stations track the beacon with the information of this time.
                tilt_tx = tilt_tx + self._arrival_tilt_tx(screens)
                tilt_rx = tilt_rx - self._arrival_tilt_rx(screens)
            beams = np.c_[transmit, self.siso] if time == PHOTONS else transmit
            received = self.propagate(self._tilt(tilt_tx[time]) * beams, screens)
            fields.append(self._tilt(tilt_rx[time]) * received)
        return fields

    def realization(self, seed: int, rytov: float, transmit: np.ndarray | None = None):
        """Channel matrices of one realization and the transmissivity of the SISO beam.

        The matrices have the axes time (CSI_TX, CSI_RX, PHOTONS), receive mode
        and transmit mode. By default the transmit modes are the four LG modes.
        Other transmit modes are given as columns of transmit. All light in Bob's
        telescope counts for the SISO beam.
        """
        fields = self.received_light(seed, rytov, transmit)
        siso = min(float(np.sum(abs(fields[PHOTONS][:, -1]) ** 2)), 1.0)
        fields[PHOTONS] = fields[PHOTONS][:, :-1]
        return np.array([self.receive.conj().T @ field for field in fields]), siso
