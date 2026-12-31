"""Channel matrices for many realizations: parallel simulation and storage."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from qumimo_asm.link import GRID, FreeSpaceLink
from qumimo_asm.optics import Grid
from qumimo_asm.parameters import REALIZATIONS, Parameters


@dataclass(frozen=True)
class Setting:
    """One link and one turbulence strength, i.e., one point of a figure."""

    rytov: float
    parameters: Parameters = Parameters()
    grid: Grid = GRID
    screens: int = 6
    receive_modes: int = 4


@dataclass(frozen=True)
class Channels:
    """Channel matrices [realization, time, receive mode, transmit mode] and SISO transmissivities."""

    matrices: np.ndarray
    siso: np.ndarray
    seeds: np.ndarray

    def save(self, path: Path, setting: Setting) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            matrices=self.matrices,
            siso=self.siso,
            seeds=self.seeds,
            setting=json.dumps(asdict(setting)),
        )

    @classmethod
    def load(cls, path: Path) -> "Channels":
        with np.load(path) as data:
            return cls(data["matrices"], data["siso"], data["seeds"])

    def first(self, realizations: int) -> "Channels":
        """The first realizations only."""
        return Channels(*(x[:realizations] for x in (self.matrices, self.siso, self.seeds)))


_links = {}


def _link(setting: Setting) -> FreeSpaceLink:
    """Link of this process. The turbulence strength is not part of the link."""
    key = setting.parameters, setting.grid, setting.screens, setting.receive_modes
    if key not in _links:
        _links.clear()
        _links[key] = FreeSpaceLink(
            setting.parameters,
            grid=setting.grid,
            screens=setting.screens,
            receive_modes=setting.receive_modes,
        )
    return _links[key]


def _start_worker():
    """One thread for each worker, since the realizations already run in parallel."""
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)


def _run(task):
    settings, transmit_modes, seed = task
    # The settings of one task differ only in the turbulence strength and share the phase screens.
    results = []
    for setting, coefficients in zip(settings, transmit_modes, strict=True):
        link = _link(setting)
        transmit = (
            None if coefficients is None else link.transmit_modes(len(coefficients)) @ coefficients
        )
        matrices, siso = link.realization(seed, setting.rytov, transmit)
        results.append((matrices.astype(np.complex64), siso))
    return results


def simulate(
    settings,
    seeds=range(1, REALIZATIONS + 1),
    workers: int | None = None,
    transmit_modes: list[np.ndarray] | None = None,
) -> list[Channels]:
    """Simulate the same realizations for settings that differ only in the Rytov variance.

    transmit_modes contains one matrix per setting, whose columns are Alice's
    modes in the basis of LG modes. By default she uses the four LG modes. The
    results depend only on the settings and the seeds, not on the number of
    workers.
    """
    settings, seeds = list(settings), [int(seed) for seed in seeds]
    if len({(s.parameters, s.grid, s.screens, s.receive_modes) for s in settings}) != 1:
        raise ValueError("The settings may differ only in the Rytov variance.")
    modes = [None] * len(settings) if transmit_modes is None else list(transmit_modes)
    tasks = [(settings, modes, seed) for seed in seeds]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    if workers == 1 or len(tasks) == 1:
        rows = [_run(task) for task in tasks]
    else:
        with ProcessPoolExecutor(min(workers, len(tasks)), initializer=_start_worker) as pool:
            rows = list(pool.map(_run, tasks))
    return [
        Channels(
            np.array([row[i][0] for row in rows]),
            np.array([row[i][1] for row in rows]),
            np.array(seeds),
        )
        for i in range(len(settings))
    ]
