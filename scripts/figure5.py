"""Figure 5: gain of ASM for different links, devices and classical communication.

    python scripts/simulate.py turbulence pointing csi-age
    python scripts/figure5.py

Tables: data/figure5b_communication.csv, figure5c_csi_age.csv, figure5d_device_loss.csv
and figure5e_pointing.csv. Each row contains the mean aggregate rates of all strategies
and the gain G of ASM over the best other strategy in percent.

The map in panel a (data/figure5a_map.csv) needs about 400 core hours. Therefore
only the points whose channel matrices exist are calculated again. The same holds
for the test of its numerical accuracy (Section 8.4, data/figure5a_accuracy.csv):

    python scripts/simulate.py map --points 1,2.5 3,9.5
    python scripts/figure5.py map
    python scripts/simulate.py map-accuracy --points 1,2.5
    python scripts/figure5.py map-accuracy
"""

import argparse

import numpy as np
from common import (
    AGES_MS,
    MAP_CHECK_POINTS,
    MAP_CHECKS,
    MAP_LENGTHS_KM,
    MAP_RYTOV,
    POINTING_URAD,
    STRENGTHS,
    age_name,
    channel_file,
    compare,
    map_name,
    parallel,
    pointing_name,
    read_table,
    write_table,
)

from qumimo_asm.intervals import resampled_rows
from qumimo_asm.parameters import RYTOV_SWEEP, Parameters
from qumimo_asm.strategies import OTHER_STRATEGIES, STRATEGIES, gain

RATES = [*STRATEGIES, "best_other", "gain", "gain_low", "gain_high"]
LOSSES_DB = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def evaluate(task):
    """Mean rates and gain for one point. The first entries of the task are copied to the table."""
    labels, name, rytov, parameters, one_way = task
    performance = compare(name, rytov, parameters, one_way=one_way).all()
    best, interval = gain(performance)
    return [*labels, *(performance[s].mean for s in STRATEGIES), best, *interval]


def communication():
    tasks = [
        ([kind, rytov], "turbulence", rytov, Parameters(), kind == "one-way")
        for kind in ("two-way", "one-way")
        for rytov in RYTOV_SWEEP
    ]
    columns = ["communication", "rytov_variance", *RATES]
    write_table("figure5b_communication.csv", columns, parallel(evaluate, tasks))


def csi_age():
    tasks = []
    for rytov in STRENGTHS:
        for constant in (False, True) if rytov else (False,):
            for ms in sorted((*AGES_MS, 0.05)):
                if not constant or ms >= 0.05:
                    labels = [ms, "constant" if constant else "with age", rytov]
                    tasks.append((labels, age_name(ms, constant), rytov, Parameters(), False))
    columns = ["csi_age_rx_ms", "pointing_drift", "rytov_variance", *RATES]
    write_table("figure5c_csi_age.csv", columns, parallel(evaluate, tasks))


def device_loss():
    tasks = [
        ([loss, rytov], "turbulence", rytov, Parameters(device_loss_db=loss), False)
        for rytov in STRENGTHS
        for loss in LOSSES_DB
    ]
    columns = ["device_loss_db", "rytov_variance", *RATES]
    write_table("figure5d_device_loss.csv", columns, parallel(evaluate, tasks))


def pointing():
    tasks = [
        ([urad, rytov], pointing_name(urad), rytov, Parameters(), False)
        for rytov in STRENGTHS
        for urad in sorted((*POINTING_URAD, 3.5))
    ]
    columns = ["pointing_error_urad", "rytov_variance", *RATES]
    write_table("figure5e_pointing.csv", columns, parallel(evaluate, tasks))


def link_map():
    """Calculate again the points of the map for which channel matrices exist."""
    points = [
        (z, rytov)
        for z in MAP_LENGTHS_KM
        for rytov in MAP_RYTOV
        if channel_file(map_name(z), rytov).is_file()
    ]
    tasks = [([z, rytov], map_name(z), rytov, Parameters(), False) for z, rytov in points]
    update_table("figure5a_map.csv", 2, evaluate, tasks, ("asm", "gain"))


def change(task):
    """Changes of the rate of ASM and of its gain for one numerical setting."""
    check, length, rytov = task
    names = map_name(length, check), map_name(length)
    new, reference = (compare(name, rytov).all() for name in names)
    best = max(OTHER_STRATEGIES, key=lambda strategy: reference[strategy].mean)

    def changes(rows, reference_rows):
        rates = [new[s].rate[rows].mean(axis=-1) for s in ("asm", best)]
        rates += [reference[s].rate[reference_rows].mean(axis=-1) for s in ("asm", best)]
        return 100 * (rates[0] / rates[2] - 1), 100 * (rates[0] / rates[1] - rates[2] / rates[3])

    # The realizations of both calculations are only partly correlated. Resampling them
    # independently gives intervals that are wider than necessary.
    number = len(new["asm"].rate)
    values = changes(np.arange(number), np.arange(number))
    samples = changes(resampled_rows(number, seed=2), resampled_rows(number, seed=1))
    rate, gains = (
        [v, *np.percentile(s, [2.5, 97.5])] for v, s in zip(values, samples, strict=True)
    )
    return [*task, *rate, best, *gains]


def map_accuracy():
    tasks = [
        (check, *point)
        for check in MAP_CHECKS
        for point in MAP_CHECK_POINTS
        if all(channel_file(map_name(point[0], c), point[1]).is_file() for c in (check, None))
    ]
    update_table("figure5a_accuracy.csv", 3, change, tasks, ("rate_change", "gain_change"))


def update_table(name, labels, function, tasks, shown):
    """Replace the rows that are calculated again, and print their old and new values."""
    if not tasks:
        raise SystemExit("The channel matrices are missing. Run scripts/simulate.py first.")
    old = read_table(name)
    columns = list(old[0])
    table = {tuple(row.values())[:labels]: list(row.values()) for row in old}
    for row in parallel(function, tasks):
        key = tuple(row[:labels])
        for column in map(columns.index, shown):
            before, after = table[key][column], row[column]
            print(*key, f"{columns[column]}: {after:.4f} (table: {before:.4f})")
        table[key] = row
    write_table(name, columns, list(table.values()))


PANELS = {
    "map": link_map,
    "map-accuracy": map_accuracy,
    "communication": communication,
    "csi-age": csi_age,
    "device-loss": device_loss,
    "pointing": pointing,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    text = f"{', '.join(PANELS)} (default: panels b to e)"
    parser.add_argument("panels", nargs="*", choices=[[], *PANELS], metavar="panel", help=text)
    for panel in parser.parse_args().panels or list(PANELS)[2:]:
        PANELS[panel]()
