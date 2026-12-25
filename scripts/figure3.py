"""Figure 3: fidelity and non-outage probability of the delivered Bell pairs.

    python scripts/simulate.py turbulence
    python scripts/figure3.py

All strategies send four photons in every channel use. Table: data/figure3_fidelity.csv.
"""

from common import compare, parallel, write_table

from qumimo_asm.intervals import bootstrap
from qumimo_asm.measures import stream_fidelity
from qumimo_asm.parameters import RYTOV_SWEEP

STRATEGIES = ("asm", "rx", "tx", "fixed", "code")
MINIMUM_FIDELITY = 0.9


def delivered(kept, correct):
    """Mean fidelity of the pairs that Bob keeps and non-outage probability, with intervals."""
    fidelity = bootstrap(lambda q, k: q / k, correct.sum(axis=1), kept.sum(axis=1))
    supported = stream_fidelity(kept, correct) >= MINIMUM_FIDELITY
    return *fidelity, *bootstrap(lambda x: x, supported.mean(axis=1))


def evaluate(rytov):
    comparison = compare("turbulence", rytov, draws=1)
    return [[rytov, name, *delivered(*comparison.streams(name))] for name in STRATEGIES]


if __name__ == "__main__":
    write_table(
        "figure3_fidelity.csv",
        ["rytov_variance", "strategy"]
        + ["fidelity", "fidelity_low", "fidelity_high"]
        + ["non_outage", "non_outage_low", "non_outage_high"],
        sum(parallel(evaluate, RYTOV_SWEEP), []),
    )
