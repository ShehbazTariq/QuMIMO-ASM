"""Parameters of the simulated urban free-space optical link (Table 2 of the paper).

The numerical grids and the numbers of phase screens are defined in link.py.
"""

from dataclasses import dataclass

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0

RYTOV_SWEEP = tuple(float(x) for x in np.arange(0, 2.51, 0.25))
"""Rytov variances of Figures 2c, 3, 4a, 5b and 6c."""

REALIZATIONS = 200
"""Channel realizations per point. Their seeds are 1 to 200."""


@dataclass(frozen=True)
class Parameters:
    """Link, spatial modes, channel state information (CSI) and mode devices.

    The turbulence strength is not a parameter of the link. It is given by the
    plane-wave Rytov variance wherever channel matrices are simulated.
    """

    # Free-space optical link
    wavelength_m: float = 810e-9
    length_m: float = 3000.0
    telescope_m: float = 0.09
    outer_scale_m: float = 16.0
    inner_scale_m: float = 0.005
    wind_m_s: float = 10.0
    pointing_rad: float = 3.5e-6
    """Standard deviation of the pointing error per axis and station."""

    # Spatial modes and CSI
    beam_radius_m: float = 0.274 * 0.09
    csi_age_s: float = 0.05e-3
    """Age of the CSI at Bob. The CSI at Alice is twice as old."""
    drift_age_s: float | None = None
    """Time over which the pointing error drifts. By default the age of the CSI."""
    phase_error_rad: float = 0.05
    """Standard deviation of the phase error of each pilot."""
    crosstalk_db: float = -22.5
    """Power that a mode device couples from one mode into another mode."""
    device_loss_db: float = 0.0
    """Loss of each device that transforms the modes."""

    @property
    def wavenumber(self) -> float:
        return 2 * np.pi / self.wavelength_m

    @property
    def drift_rad(self) -> float:
        """Drift of the pointing error per step, one fifteenth of its standard deviation in 0.05 ms."""
        age = self.csi_age_s if self.drift_age_s is None else self.drift_age_s
        return self.pointing_rad / 15 * age / 0.05e-3

    @property
    def round_trip_s(self) -> float:
        """Minimum time for which Alice stores her photons if Bob reports the erasures."""
        return 2 * self.length_m / SPEED_OF_LIGHT

    def structure_parameter(self, rytov: float) -> float:
        """C_n^2 in m^(-2/3) of a uniform path with the given plane-wave Rytov variance."""
        return rytov / (1.23 * self.wavenumber ** (7 / 6) * self.length_m ** (11 / 6))

    def fried_parameter(self, rytov: float, slabs: int = 1) -> float:
        """Plane-wave Fried parameter in m of the path, or of one of several equal slabs."""
        if rytov == 0:
            return np.inf
        strength = self.structure_parameter(rytov) * self.length_m / slabs
        return (0.423 * self.wavenumber**2 * strength) ** (-3 / 5)

    def coherence_time(self, rytov: float) -> float:
        """Plane-wave coherence time 0.314 r_0 / v in s under frozen flow."""
        return 0.314 * self.fried_parameter(rytov) / self.wind_m_s


def screens_needed(rytov: float, per_slab: float = 0.1, minimum: int = 6) -> int:
    """Number of equal slabs for which the Rytov variance of each slab is at most per_slab."""
    return max(minimum, int(np.ceil((rytov / per_slab) ** (6 / 11) - 1e-3)))
