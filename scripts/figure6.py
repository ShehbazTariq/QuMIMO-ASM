"""Figure 6: effect of diffraction, pointing errors and turbulence on fixed modes.

    python scripts/simulate.py turbulence impairments
    python scripts/figure6.py

One impairment is varied at a time, and Alice sends one photon in each of the four LG
modes. Table: data/figure6_impairments.csv with the probabilities that a photon arrives
in the correct receive mode, in another of the four receive modes (crosstalk) or in
none of them (loss), averaged over the modes, and with the mean Bell-state fidelity of
the pairs that Bob does not flag. Diffraction alone is not random, so that its intervals
have zero width.
"""

from common import (
    DIFFRACTION_LENGTHS_KM,
    IMPAIRMENT_POINTING_URAD,
    diffraction_name,
    load,
    pointing_name,
    write_table,
)
from figure2 import fixed_modes
from figure3 import delivered

from qumimo_asm.intervals import bootstrap
from qumimo_asm.link import PHOTONS
from qumimo_asm.measures import pair_statistics
from qumimo_asm.parameters import RYTOV_SWEEP, Parameters
from qumimo_asm.photons import pair_probabilities

LENGTH_KM = Parameters().length_m / 1000
OUTCOMES = ("correct_mode", "crosstalk", "loss")


def evaluate(name, rytov):
    """Mean probabilities of the three outcomes and mean fidelity, with their intervals."""
    h = load(name, rytov).matrices[:, PHOTONS, :4]
    values = []
    for outcome in fixed_modes(h).mean(axis=1).T:
        values += bootstrap(lambda x: x, outcome)
    fidelity = delivered(*pair_statistics(pair_probabilities(h)))[:3]
    return [*values, *fidelity]


if __name__ == "__main__":
    # Link length in km, pointing error in urad, Rytov variance and stored channel matrices
    points = [("diffraction", z, 0.0, 0.0, diffraction_name(z)) for z in DIFFRACTION_LENGTHS_KM]
    for urad in sorted((*IMPAIRMENT_POINTING_URAD, 3.5)):
        points.append(("pointing error", LENGTH_KM, urad, 0.0, pointing_name(urad)))
    for rytov in RYTOV_SWEEP:
        points.append(("turbulence", LENGTH_KM, 0.0, rytov, pointing_name(0.0)))
    write_table(
        "figure6_impairments.csv",
        ["impairment", "link_length_km", "pointing_error_urad", "rytov_variance"]
        + [f"{name}{end}" for name in (*OUTCOMES, "fidelity") for end in ("", "_low", "_high")],
        [[*labels, *evaluate(name, labels[-1])] for *labels, name in points],
    )
