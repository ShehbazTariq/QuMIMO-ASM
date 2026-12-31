"""General CPTP maps: highest entanglement fidelity found, and an upper bound (Figure 3c).

    python scripts/general_maps.py 2.5,1
    python scripts/general_maps.py 0,1 1.25,50 2.5,200 --starts 4 --without-bound

Each argument is a Rytov variance and the seed of a channel realization. Without a seed,
all 200 realizations are used. With perfect CSI, a realization is described by the
transmissivities of its matched modes, so that the channel matrices are not needed.

The script prints the new values and those of the table data/figure3c_general_maps.csv.
With --save, the new values replace those of the table:

- fidelity: highest entanglement fidelity of two Bell pairs with two photons. The encoder
  and the decoder are optimized in turn, starting from several random encoders (--starts)
  for each number of Kraus operators (one, two and four).
- fidelity_one_lost: entanglement fidelity of the same maps if one of the photons is lost.
- upper_bound: upper bound for any encoder that sends two photons and any decoder.

One realization takes a few minutes, and all 2200 need about 120 core hours.
"""

import argparse
from functools import lru_cache

from common import default_workers, parallel, read_table, write_table

from qumimo_asm.general_maps import best_maps
from qumimo_asm.upper_bound import UpperBound

TABLE = "figure3c_general_maps.csv"
TRANSMISSIVITIES = [f"tau_{k}" for k in range(1, 5)]
RESULTS = ["fidelity", "fidelity_one_lost", "upper_bound"]


@lru_cache
def upper_bound() -> UpperBound:
    """The conditions of the relaxation are the same for all channel realizations."""
    return UpperBound()


def evaluate(task):
    transmissivities, starts, with_bound = task
    maps = best_maps(transmissivities, starts=starts)
    results = [maps.fidelity, maps.fidelities[1]]
    if with_bound:
        results.append(upper_bound().solve(transmissivities[:2]).upper)
    return results


def point(text):
    """(Rytov variance,) or (Rytov variance, seed)."""
    return tuple(map(float, text.split(",")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("points", nargs="+", type=point, help="Rytov variance or variance,seed")
    parser.add_argument(
        "--starts",
        type=int,
        default=16,
        help="random encoders for each number of Kraus operators (default: 16)",
    )
    parser.add_argument("--without-bound", action="store_true", help="only optimize the maps")
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="parallel processes (default: two thirds of the logical processors)",
    )
    parser.add_argument("--save", action="store_true", help="write the new values to the table")
    arguments = parser.parse_args()

    rows = read_table(TABLE)
    chosen = [
        row
        for row in rows
        if any((row["rytov_variance"], row["seed"])[: len(p)] == p for p in arguments.points)
    ]
    for p in arguments.points:
        if not any((row["rytov_variance"], row["seed"])[: len(p)] == p for row in chosen):
            point = ",".join(f"{x:g}" for x in p)
            parser.error(f"data/{TABLE} does not contain the point {point}.")
    tasks = [
        ([row[name] for name in TRANSMISSIVITIES], arguments.starts, not arguments.without_bound)
        for row in chosen
    ]
    for row, results in zip(chosen, parallel(evaluate, tasks, arguments.workers), strict=True):
        print(f"Rytov variance {row['rytov_variance']:g}, seed {row['seed']:g}")
        for name, value in zip(RESULTS, results, strict=False):
            print(f"  {name}: {value:.5f} (table: {row[name]:.5f})")
            row[name] = value
    if arguments.save:
        # The transmissivities keep more digits than the results.
        lines = [
            [f"{row[name]:.7f}" if name in TRANSMISSIVITIES else row[name] for name in row]
            for row in rows
        ]
        write_table(TABLE, list(rows[0]), lines)
