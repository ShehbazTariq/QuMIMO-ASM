"""Figure 6: numerical accuracy of the simulation.

    python scripts/simulate.py accuracy
    python scripts/figure6.py

One numerical setting is changed at a time, for 400 channel realizations that are
not used for the results. Table: data/figure6_accuracy.csv with the rates in ebits
per channel use, the relative change of the rate of ASM in percent and the change
of its gains in percentage points.
"""

from common import CHECKS, STRENGTHS, check_name, compare, parallel, write_table

from qumimo_asm.intervals import bootstrap


def rates(task):
    check, rytov = task
    performance = compare(check_name(check), rytov).all(("asm", "tx", "rx"))
    return {strategy: result.rate for strategy, result in performance.items()}


def changes(new, reference):
    """Changes with paired intervals, since the seeds of the realizations are the same."""
    rate = bootstrap(lambda a, b: 100 * (a / b - 1), new["asm"], reference["asm"])
    gains = []
    for other in ("rx", "tx"):
        gains += bootstrap(
            lambda a, b, c, d: 100 * (a / b - c / d),
            *(new["asm"], new[other], reference["asm"], reference[other]),
        )
    return *rate, *gains


if __name__ == "__main__":
    tasks = [(check, rytov) for rytov in STRENGTHS[1:] for check in CHECKS]
    results = dict(zip(tasks, parallel(rates, tasks), strict=True))
    rows = []
    for (check, rytov), result in results.items():
        means = [result[strategy].mean() for strategy in ("asm", "tx", "rx")]
        rows.append([rytov, check, *means, *changes(result, results["reference", rytov])])
    write_table(
        "figure6_accuracy.csv",
        ["rytov_variance", "setting", "asm", "tx", "rx"]
        + ["rate_change", "rate_change_low", "rate_change_high"]
        + ["gain_over_rx_change", "gain_over_rx_change_low", "gain_over_rx_change_high"]
        + ["gain_over_tx_change", "gain_over_tx_change_low", "gain_over_tx_change_high"],
        rows,
    )
