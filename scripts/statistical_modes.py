"""Transmit and receive modes that are optimized for the channel statistics (Section 5.5).

data/statistical_modes.csv contains four transmit and four receive modes for Tx
precoding, Rx combining and ASM, as superpositions of the first 28 LG modes of each
station. They depend on the Rytov variance, but not on the channel realization.
The script optimize_modes.py describes the optimization.
"""

import numpy as np
from common import read_table

from qumimo_asm.link import PHOTONS, gram_schmidt

COLUMNS = [f"{part}_{mode}" for mode in range(1, 5) for part in ("re", "im")]


def load_modes(strategy: str, rytov: float) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (LG mode by optimized mode) of the transmit modes and of the receive modes."""
    result = []
    for station in ("tx", "rx"):
        rows = [
            [row[column] for column in COLUMNS]
            for row in read_table("statistical_modes.csv")
            if (row["strategy"], row["station"], row["rytov_variance"])
            == (strategy, station, rytov)
        ]
        values = np.array(rows)
        # The rounded coefficients of the table are made orthonormal again.
        result.append(gram_schmidt(values[:, ::2] + 1j * values[:, 1::2]))
    return tuple(result)


def receive(matrices: np.ndarray, strategy: str, rytov: float) -> np.ndarray:
    """Channel matrices for Bob's four optimized modes instead of his LG modes."""
    modes = load_modes(strategy, rytov)[1]
    return modes.conj().T @ matrices[..., : len(modes), :]


def photons_in_modes(matrices: np.ndarray) -> float:
    """Mean number of photons in Bob's modes if Alice sends one photon in each transmit mode."""
    return float(np.sum(abs(matrices[:, PHOTONS]) ** 2, axis=(1, 2)).mean())
