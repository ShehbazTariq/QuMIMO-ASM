"""Simulate the channel matrices of the paper from their seeds and store them in artifacts/channels.

    python scripts/simulate.py turbulence pointing csi-age impairments accuracy
    python scripts/simulate.py map --points 1,2.5 3,9.5 5,10

The files for all Rytov variances of one link are written together when its
simulation is complete. Files that exist are kept, so that an interrupted run
continues with the first incomplete link.
docs/reproduction.md lists the computing times.
"""

import argparse
import time
from dataclasses import replace

import numpy as np
from common import (
    AGES_MS,
    ALL_LIGHT,
    CHECK_SEEDS,
    CHECKS,
    DIFFRACTION_LENGTHS_KM,
    IMPAIRMENT_POINTING_URAD,
    MAP_CHECK_POINTS,
    MAP_CHECKS,
    MAP_LENGTHS_KM,
    MAP_RYTOV,
    POINTING_URAD,
    STRENGTHS,
    age_name,
    check_name,
    default_workers,
    diffraction_name,
    map_name,
    map_setting,
    parallel,
    pointing_name,
    run,
)

from qumimo_asm.ensemble import Setting
from qumimo_asm.link import MAP_GRID, MAP_SCREENS
from qumimo_asm.parameters import RYTOV_SWEEP, Parameters


def turbulence(workers):
    """Figures 2 to 4, 5b to 5e and 6b, and Sections 5 and 8.3."""
    run("turbulence", Setting(0.0, receive_modes=ALL_LIGHT), RYTOV_SWEEP, workers=workers)


def pointing(workers):
    """Figure 5e."""
    for urad in POINTING_URAD:
        parameters = Parameters(pointing_rad=urad * 1e-6)
        run(pointing_name(urad), Setting(0.0, parameters), STRENGTHS, workers=workers)


def csi_age(workers):
    """Figure 5c."""
    for ms in AGES_MS:
        parameters = Parameters(csi_age_s=ms * 1e-3)
        run(age_name(ms), Setting(0.0, parameters), STRENGTHS, workers=workers)
        if ms > 0.05:
            constant = replace(parameters, drift_age_s=0.05e-3)
            run(age_name(ms, True), Setting(0.0, constant), STRENGTHS[1:], workers=workers)


def diffraction(length):
    """Diffraction alone. Since nothing is random, one seed is enough."""
    parameters = Parameters(length_m=1000 * length, pointing_rad=0.0)
    setting = Setting(0.0, parameters, MAP_GRID, MAP_SCREENS)
    run(diffraction_name(length), setting, (0.0,), seeds=(1,))


def impairments(workers):
    """Figure 6: diffraction, pointing errors and turbulence, one at a time."""
    parallel(diffraction, DIFFRACTION_LENGTHS_KM, workers)
    for urad in IMPAIRMENT_POINTING_URAD:
        parameters = Parameters(pointing_rad=urad * 1e-6)
        run(pointing_name(urad), Setting(0.0, parameters), (0.0,), workers=workers)
    without_errors = Setting(0.0, Parameters(pointing_rad=0.0))
    run(pointing_name(0.0), without_errors, RYTOV_SWEEP, workers=workers)


def accuracy(workers):
    """Figure 7."""
    for name, setting in CHECKS.items():
        run(check_name(name), setting, STRENGTHS[1:], CHECK_SEEDS, workers)


def statistical_modes(workers):
    """Section 5.3: transmit modes that are optimized for the channel statistics."""
    from statistical_modes import load_modes

    for strategy in ("tx", "rx", "asm"):
        modes = {rytov: load_modes(strategy, rytov)[0] for rytov in STRENGTHS}
        run(
            f"statistical-modes-{strategy}",
            Setting(0.0, receive_modes=ALL_LIGHT),
            STRENGTHS,
            workers=workers,
            transmit_modes=modes,
        )


def training(workers):
    """Section 5.3: realizations for the optimization of the modes, with 28 modes per station."""
    modes = {rytov: np.eye(28) for rytov in STRENGTHS}
    setting = Setting(0.0, receive_modes=28)
    run("training", setting, STRENGTHS, CHECK_SEEDS, workers, transmit_modes=modes)


def link_map(workers, points=None, check=None):
    """Figure 5a. All 357 points take about 400 core hours."""
    points = points or [(z, rytov) for z in MAP_LENGTHS_KM for rytov in MAP_RYTOV]
    for length in sorted({z for z, _ in points}):
        strengths = sorted(rytov for z, rytov in points if z == length)
        run(map_name(length, check), map_setting(length, check), strengths, workers=workers)


def map_accuracy(workers, points=None):
    """Section 8.4: nine points of the map with one numerical setting changed at a time."""
    for check in (None, *MAP_CHECKS):
        link_map(workers, points or MAP_CHECK_POINTS, check)


SETS = {
    "turbulence": turbulence,
    "pointing": pointing,
    "csi-age": csi_age,
    "impairments": impairments,
    "accuracy": accuracy,
    "statistical-modes": statistical_modes,
    "training": training,
    "map": link_map,
    "map-accuracy": map_accuracy,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sets", nargs="+", choices=SETS)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument(
        "--points", nargs="*", help="points of the map: length in km,Rytov variance"
    )
    arguments = parser.parse_args()
    for name in arguments.sets:
        start = time.perf_counter()
        if name.startswith("map") and arguments.points:
            points = [tuple(map(float, point.split(","))) for point in arguments.points]
            SETS[name](arguments.workers, points)
        else:
            SETS[name](arguments.workers)
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
