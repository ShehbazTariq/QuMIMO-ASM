"""Values and confidence intervals that support the statements in Section 5.

    python scripts/simulate.py turbulence pointing csi-age statistical-modes
    python scripts/simulate.py map --points 1,3.5 1,4.5 3,7.5 3,9.5 5,9 5,10
    python scripts/figure4.py
    python scripts/figure5.py
    python scripts/section5.py

Table: data/section5_numbers.csv with the section of the paper, the quantity, the
Rytov variance, the value and its confidence interval.
"""

import numpy as np
from common import (
    ALL_LIGHT,
    STRENGTHS,
    compare,
    load,
    map_name,
    parallel,
    read_table,
    write_table,
)
from statistical_modes import receive

from qumimo_asm.codes import code_two_way_rate, symmetric_two_way_rate
from qumimo_asm.intervals import bootstrap, mean_interval, relative_gain
from qumimo_asm.link import PHOTONS
from qumimo_asm.measures import stream_fidelity
from qumimo_asm.parameters import Parameters
from qumimo_asm.photons import pair_probabilities
from qumimo_asm.strategies import NAMES, STRATEGIES, Comparison, Devices, gain
from qumimo_asm.tables import column, select

EBITS, PERCENT = "ebits per channel use", "%"
MAP_POINTS = ((1.0, 3.5), (1.0, 4.5), (3.0, 7.5), (3.0, 9.5), (5.0, 9.0), (5.0, 10.0))
"""Points of Figure 5a near the dotted line or above it for which Bob also uses 66 modes."""


def share(values):
    """Mean of a probability with its interval in percent."""
    return tuple(100 * x for x in mean_interval(values))


# Sections 5.1 to 5.5, one Rytov variance at a time


def crosstalk_and_loss(comparison):
    """Section 5.1: fate of a photon, averaged over the four modes."""
    fixed = abs(comparison.matrices[:, PHOTONS]) ** 2
    asm = np.mean(abs(comparison.adaptive.asm(4).matrices) ** 2, axis=0)
    wrong = {}
    for name, power in (("Fixed modes", fixed), ("ASM with four photons", asm)):
        correct = np.trace(power, axis1=1, axis2=2) / 4
        arrived = power.sum(axis=(1, 2)) / 4
        wrong[name] = arrived - correct
        yield f"{name}: photon in the correct mode", *share(correct), PERCENT
        yield f"{name}: photon in a wrong mode (crosstalk)", *share(wrong[name]), PERCENT
        yield f"{name}: photon lost", *share(1 - arrived), PERCENT
    removed = bootstrap(lambda a, b: 100 * (1 - a / b), *reversed(wrong.values()))
    yield "Crosstalk that ASM removes", *removed, PERCENT
    tau = np.linalg.svd(comparison.matrices[:, PHOTONS], compute_uv=False) ** 2
    for k in range(4):
        yield f"Mean transmissivity of the matched mode k = {k + 1}", *mean_interval(tau[:, k]), ""
    below = np.mean(tau <= 0.5, axis=1)
    yield "Matched modes with a transmissivity of at most 1/2 (Section 5.6)", *share(below), PERCENT


def fidelity(comparison):
    """Section 5.2: ASM with four photons and with an empty weakest mode."""
    for photons in (4, 3):
        kept, correct = comparison.streams("asm", photons)
        supported = stream_fidelity(kept, correct) >= 0.9
        name = f"ASM with {'four' if photons == 4 else 'three'} photons"
        interval = bootstrap(lambda x: x, supported.mean(axis=1))
        yield f"{name}: non-outage probability", *interval, ""
        interval = mean_interval(kept.sum(axis=1))
        yield f"{name}: Bell pairs that Bob keeps", *interval, "pairs per channel use"
        if photons == 4:
            outages = ~supported
            value = 100 * outages[:, 3].sum() / outages.sum()
            yield "ASM with four photons: outages in the weakest mode", value, None, None, PERCENT


def aggregate_rate(comparison, performance):
    """Section 5.3."""
    for strategy in STRATEGIES:
        interval = mean_interval(performance[strategy].rate)
        yield f"{NAMES[strategy]}: aggregate rate", *interval, EBITS
    second, interval = gain(performance)
    yield f"Gain of ASM over {NAMES[second]}, the second-best strategy", *interval, PERCENT
    asm, siso = performance["asm"].rate, performance["siso"].rate
    yield "Rate of ASM relative to SISO", *bootstrap(lambda a, b: a / b, asm, siso), ""
    four = next(p for p in comparison.settings("fixed") if len(p.modes) == 4)
    yield "Fixed modes with four photons: aggregate rate", *mean_interval(four.rate), EBITS
    matched = pair_probabilities(comparison.adaptive.asm(4).matrices)
    matched = code_two_way_rate(matched).mean(axis=0)
    yield "[[4,2,2]] code on the matched modes of ASM", *mean_interval(matched), EBITS
    ratio = bootstrap(lambda a, b: a / b, matched, performance["code"].rate)
    yield "[[4,2,2]] code: rate on matched modes relative to fixed modes", *ratio, ""


def photon_efficiency(comparison, performance, rytov):
    """Section 5.4: ASM with four photons in every channel use."""
    four = next(p for p in comparison.settings("asm") if p.threshold is None and p.photons[0] == 4)
    change = relative_gain(four.rate, performance["asm"].rate)
    yield "ASM with four photons in every channel use: change of the rate", *change, PERCENT
    selected = next(
        row["rate_per_photon"]
        for row in read_table("figure4_rates.csv")
        if (row["strategy"], row["rytov_variance"]) == ("asm", rytov)
    )
    value = four.mean / 4
    yield "ASM with four photons: rate per photon", value, None, None, "ebits per photon"
    value = 100 * (selected / value - 1)
    yield "Selection of the modes: increase of the rate per photon", value, None, None, PERCENT


def receive_modes(performance, rytov):
    """Section 5.5: more receive modes, optimized modes and symmetric states."""
    comparison = compare("turbulence", rytov, receive_modes=ALL_LIGHT)
    light = comparison.all(("symmetric", "rx", "asm"))
    for strategy, result in light.items():
        yield f"{NAMES[strategy]} with all light: rate", *mean_interval(result.rate), EBITS
    asm, symmetric = performance["asm"].rate, performance["symmetric"].rate
    interval = relative_gain(light["asm"].rate, light["rx"].rate)
    yield "All light: gain of ASM over Rx combining", *interval, PERCENT
    interval = relative_gain(asm, symmetric)
    yield "Four receive modes: gain of ASM over the symmetric subspace strategy", *interval, PERCENT
    interval = relative_gain(light["asm"].rate, light["symmetric"].rate)
    yield "All light: gain of ASM over the symmetric subspace strategy", *interval, PERCENT
    interval = relative_gain(asm, light["symmetric"].rate)
    yield (
        "ASM with four receive modes relative to the symmetric subspace strategy with all light",
        *interval,
        PERCENT,
    )
    # Four photons in the single beam of SISO: the number of lost photons is binomial.
    t = performance["siso"].rate[:, None]
    arrived = np.array([1, 4, 6, 4, 1]) * t ** np.arange(5) * (1 - t) ** np.arange(4, -1, -1)
    beam = symmetric_two_way_rate(arrived)
    yield "Four symmetric photons in the single beam of SISO: rate", *mean_interval(beam), EBITS
    interval = relative_gain(beam, asm)
    yield "Four symmetric photons in the single beam relative to ASM", *interval, PERCENT
    # Modes that are optimized for the channel statistics, for each strategy separately
    optimized = {}
    for strategy in ("tx", "rx", "asm"):
        channels = load(f"statistical-modes-{strategy}", rytov)
        matrices = receive(channels.matrices, strategy, rytov)
        comparison = Comparison(matrices, channels.siso, Devices(channels.seeds))
        optimized[strategy] = comparison.performance(strategy)
        interval = mean_interval(optimized[strategy].rate)
        yield f"Modes optimized for the statistics: rate of {NAMES[strategy]}", *interval, EBITS
    second, interval = gain(optimized)
    yield (
        f"Modes optimized for the statistics: gain of ASM over {NAMES[second]}",
        *interval,
        PERCENT,
    )


def one_strength(rytov):
    comparison = compare("turbulence", rytov)
    performance = comparison.all()
    parts = {
        "5.1": crosstalk_and_loss(comparison),
        "5.2": fidelity(comparison),
        "5.3": aggregate_rate(comparison, performance),
        "5.4": photon_efficiency(comparison, performance, rytov),
        "5.5": receive_modes(performance, rytov),
    }
    return [
        [section, quantity, rytov, *values]
        for section, rows in parts.items()
        for quantity, *values in rows
    ]


# Section 5.6, mostly from the tables of Figure 5


def zero(x, y):
    """Position at which a gain falls below zero, by linear interpolation between the points."""
    last = np.flatnonzero(y > 0)[-1]
    return float(x[last] + y[last] * (x[last + 1] - x[last]) / (y[last] - y[last + 1]))


def beyond_the_line(point):
    """Rates for 66 receive modes, and the share of their light that lies in Bob's four modes."""
    length, rytov = point
    comparison = compare(map_name(length), rytov, receive_modes=ALL_LIGHT)
    rates = {s: comparison.performance(s).rate for s in ("siso", "asm")}
    power = np.sum(abs(comparison.matrices[:, PHOTONS]) ** 2, axis=-1)
    inside = bootstrap(lambda a, b: 100 * a / b, power[:, :4].sum(axis=1), power.sum(axis=1))
    place = f"Link of {length:g} km"
    return [
        [
            f"{place}: light in Bob's 66 receive modes that lies in his four modes",
            rytov,
            *inside,
            PERCENT,
        ],
        [f"{place}: SISO", rytov, *mean_interval(rates["siso"]), EBITS],
        [f"{place}: ASM with 66 receive modes", rytov, *mean_interval(rates["asm"]), EBITS],
    ]


def link_conditions():
    table = read_table("figure5a_map.csv")
    lengths = np.unique(column(table, "link_length_km"))
    by_length = {z: select(table, link_length_km=z) for z in lengths}
    for z in (lengths[0], lengths[-1]):
        row = by_length[z][0]
        interval = [row[name] for name in ("gain", "gain_low", "gain_high")]
        yield [f"Gain without turbulence at z = {z:g} km", 0.0, *interval, PERCENT]
    peaks = [max(rows, key=lambda row: row["gain"]) for rows in by_length.values()]
    for text, row in (
        ("Smallest", min(peaks, key=lambda row: row["gain"])),
        ("Largest", max(peaks, key=lambda row: row["gain"])),
    ):
        quantity = (
            f"{text} maximum of the gain over the link lengths (z = {row['link_length_km']:g} km)"
        )
        interval = [row[name] for name in ("gain", "gain_low", "gain_high")]
        yield [quantity, row["rytov_variance"], *interval, PERCENT]
    for z in (1.0, 3.0, 5.0):
        limit = zero(column(by_length[z], "rytov_variance"), column(by_length[z], "gain"))
        yield [f"Rytov variance with zero gain at z = {z:g} km", None, limit, None, None, ""]

    yield from sum(parallel(beyond_the_line, MAP_POINTS), [])

    table = read_table("figure5b_pointing.csv")
    row = select(table, pointing_error_urad=0.0, rytov_variance=0.0)[0]
    interval = [row[name] for name in ("gain", "gain_low", "gain_high")]
    best = NAMES[row["best_other"]]
    yield [f"Gain over {best}, the best strategy without pointing error", 0.0, *interval, PERCENT]

    table = read_table("figure5c_csi_age.csv")
    for rytov in STRENGTHS[1:]:
        rows = select(table, rytov_variance=rytov, pointing_drift="with age")
        limit = zero(column(rows, "csi_age_rx_ms"), column(rows, "gain"))
        yield ["Age of the CSI at Rx with zero gain", rytov, limit, None, None, "ms"]
        rows = select(table, rytov_variance=rytov, pointing_drift="constant", csi_age_rx_ms=0.5)
        interval = [rows[0][name] for name in ("gain", "gain_low", "gain_high")]
        yield ["Gain for an age of 0.5 ms without a further drift", rytov, *interval, PERCENT]

    table = read_table("figure5d_device_loss.csv")
    for rytov in STRENGTHS:
        rows = select(table, rytov_variance=rytov)
        limit = zero(column(rows, "device_loss_db"), column(rows, "gain"))
        yield ["Loss per mode device with zero gain", rytov, limit, None, None, "dB"]

    rows = select(read_table("figure5e_communication.csv"), communication="one-way")
    row = max(rows, key=lambda row: row["gain"])
    interval = [row[name] for name in ("gain", "gain_low", "gain_high")]
    yield ["Largest gain with one-way communication", row["rytov_variance"], *interval, PERCENT]
    limit = zero(column(rows, "rytov_variance"), column(rows, "gain"))
    yield ["Rytov variance with zero gain for one-way communication", None, limit, None, None, ""]
    yield [
        "Round trip of the light over 3 km",
        None,
        1e3 * Parameters().round_trip_s,
        None,
        None,
        "ms",
    ]


if __name__ == "__main__":
    rows = sum(parallel(one_strength, STRENGTHS), [])
    # The same quantity for all Rytov variances in consecutive rows
    order = {(row[0], row[1]): i for i, row in reversed(list(enumerate(rows)))}
    rows.sort(key=lambda row: (order[row[0], row[1]], row[2]))
    rows += [["5.6", *row] for row in link_conditions()]
    write_table(
        "section5_numbers.csv",
        ["section", "quantity", "rytov_variance", "value", "low", "high", "unit"],
        rows,
    )
