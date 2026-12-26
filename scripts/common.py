"""Simulations of the paper and helpers that the scripts share."""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from qumimo_asm import tables
from qumimo_asm.ensemble import Channels, Setting, simulate
from qumimo_asm.link import MAP_GRID, MAP_SCREENS
from qumimo_asm.optics import Grid
from qumimo_asm.parameters import REALIZATIONS, Parameters
from qumimo_asm.strategies import Comparison, Devices

# Each worker process uses one thread. On Windows, OpenBLAS would otherwise reserve memory for
# all threads of the computer in each process.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHANNELS = ROOT / "artifacts" / "channels"

STRENGTHS = (0.0, 1.25, 2.5)
"""Rytov variances for which the paper states most numbers."""
ALL_LIGHT = 66
"""Receive modes that contain approximately all light in Bob's telescope on the 3 km link."""
SEEDS = range(1, REALIZATIONS + 1)

# Figures 5b and 5c. The other points of these panels come from the turbulence sweep.
POINTING_URAD = (0.0, 1.75, 5.0, 7.0, 10.0)
AGES_MS = (0.0, 0.1, 0.15, 0.25, 0.35, 0.5)

# Figure 6. The pointing error of 3.5 urad is part of the turbulence sweep.
DIFFRACTION_LENGTHS_KM = tuple(float(z) for z in np.arange(1, 5.01, 0.5))
IMPAIRMENT_POINTING_URAD = tuple(float(x) for x in range(11))

# Figure 7: one numerical setting is changed at a time, for other realizations than in the results.
CHECK_SEEDS = range(201, 601)
_paper = Setting(0.0)
CHECKS = {
    "reference": _paper,
    "finer grid": replace(_paper, grid=Grid(0.09 / 96, 692)),
    "wider grid": replace(_paper, grid=Grid(0.09 / 64, 692)),
    "more screens": replace(_paper, screens=12),
    "outer scale 5 m": replace(_paper, parameters=Parameters(outer_scale_m=5.0)),
    "outer scale 80 m": replace(_paper, parameters=Parameters(outer_scale_m=80.0)),
}

# Figure 5a, and the points for which its numerical accuracy is tested (Section 8.4)
MAP_LENGTHS_KM = tuple(float(z) for z in np.arange(1, 5.01, 0.25))
MAP_RYTOV = tuple(float(x) for x in np.arange(0, 10.01, 0.5))
MAP_CHECKS = {
    "finer grid": {"grid": Grid(MAP_GRID.spacing_m / 1.5, 1576)},
    "wider grid": {"grid": Grid(MAP_GRID.spacing_m, 1576)},
    "more screens": {"screens": 2 * MAP_SCREENS},
}
MAP_CHECK_POINTS = tuple((z, rytov) for z in (1.0, 3.0, 5.0) for rytov in (2.5, 5.0, 10.0))


# Simulation and storage of channel matrices


def map_setting(length_km: float, check: str | None = None) -> Setting:
    """The stored matrices contain 66 receive modes, so that Section 5.6 can also use more light.

    The map uses the first four. The tests of its accuracy store only these.
    """
    parameters = Parameters(length_m=1000 * length_km)
    setting = Setting(0.0, parameters, MAP_GRID, MAP_SCREENS, ALL_LIGHT)
    return replace(setting, receive_modes=4, **MAP_CHECKS[check]) if check else setting


def map_name(length_km: float, check: str | None = None) -> str:
    return f"map-{length_km:.2f}km" + (f"-{check.replace(' ', '-')}" if check else "")


def diffraction_name(length_km: float) -> str:
    return f"diffraction-{length_km:.2f}km"


def pointing_name(urad: float) -> str:
    return "turbulence" if urad == 3.5 else f"pointing-{urad:.2f}urad"


def age_name(ms: float, constant_drift: bool = False) -> str:
    if ms == 0.05:
        return "turbulence"
    return f"csi-age-{ms:.2f}ms" + ("-constant-drift" if constant_drift else "")


def check_name(check: str) -> str:
    return "accuracy-" + check.replace(" ", "-")


def channel_file(name: str, rytov: float) -> Path:
    return CHANNELS / f"{name}_rytov-{rytov:.2f}.npz"


def load(name: str, rytov: float) -> Channels:
    """Channel matrices that scripts/simulate.py has stored."""
    path = channel_file(name, rytov)
    if not path.is_file():
        raise SystemExit(f"Missing {path.relative_to(ROOT)}. Run scripts/simulate.py first.")
    return Channels.load(path)


def run(name: str, setting: Setting, strengths, seeds=SEEDS, workers=None, transmit_modes=None):
    """Simulate one link for several Rytov variances and store the channel matrices."""
    missing = [rytov for rytov in strengths if not channel_file(name, rytov).is_file()]
    if not missing:
        return
    settings = [replace(setting, rytov=rytov) for rytov in missing]
    modes = None if transmit_modes is None else [transmit_modes[rytov] for rytov in missing]
    results = simulate(settings, seeds, workers, modes)
    for current, channels in zip(settings, results, strict=True):
        channels.save(channel_file(name, current.rytov), current)


# Evaluation


def compare(name, rytov, parameters=Parameters(), *, receive_modes=4, draws=4, one_way=False):
    """Comparison of the strategies for stored channel matrices."""
    channels = load(name, rytov)
    devices = Devices(channels.seeds, parameters, draws)
    matrices = channels.matrices[:, :, :receive_modes]
    return Comparison(matrices, channels.siso, devices, one_way=one_way)


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) * 2 // 3)


def _single_thread():
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)


def parallel(function, tasks, workers: int | None = None) -> list:
    """Results of a function for several tasks, in the order of the tasks."""
    tasks = list(tasks)
    workers = min(workers or default_workers(), len(tasks))
    with ProcessPoolExecutor(workers, initializer=_single_thread) as pool:
        return list(pool.map(function, tasks))


# Tables


def read_table(name: str) -> list[dict]:
    return tables.read_table(DATA / name)


def write_table(name: str, columns: list[str], rows: list) -> None:
    tables.write_table(DATA / name, columns, rows)
    print(f"data/{name}: {len(rows)} rows")
