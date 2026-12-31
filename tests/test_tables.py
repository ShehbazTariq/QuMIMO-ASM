"""Stored tables and documentation: completeness, consistency and agreement with the paper."""

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qumimo_asm.intervals import mean_interval
from qumimo_asm.parameters import RYTOV_SWEEP
from qumimo_asm.plotting import gain_map, paper_data
from qumimo_asm.strategies import STRATEGIES
from qumimo_asm.tables import column, read_table, select, write_table

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STRENGTHS = (0.0, 1.25, 2.5)


def rates(name):
    return {(row["strategy"], row["rytov_variance"]): row for row in read_table(DATA / name)}


def test_aggregate_rates_of_figure_4():
    table = rates("figure4a_rates.csv")
    paper = {
        "asm": (2.011, 1.469, 1.103),
        "tx": (1.842, 1.231, 0.863),
        "rx": (1.786, 1.197, 0.832),
        "siso": (0.960, 0.846, 0.743),
        "symmetric": (1.160, 0.805, 0.578),
        "fixed": (0.866, 0.662, 0.504),
        "code": (0.122, 0.029, 0.010),
    }
    for strategy, values in paper.items():
        stored = [table[strategy, rytov]["rate"] for rytov in STRENGTHS]
        assert_allclose(stored, values, atol=0.003, err_msg=strategy)


def test_fidelity_of_figure_3():
    table = rates("figure3ab_fidelity.csv")
    fidelity = [table["asm", rytov]["fidelity"] for rytov in STRENGTHS]
    non_outage = [table["asm", rytov]["non_outage"] for rytov in STRENGTHS]
    assert_allclose(fidelity, (0.985, 0.980, 0.974), atol=0.001)
    assert_allclose(non_outage, (0.92, 0.84, 0.77), atol=0.006)
    # Requirement of 0.9: met on average with adapted modes only
    for (strategy, _), row in table.items():
        assert (row["fidelity"] > 0.9) == (strategy in ("asm", "tx", "rx"))


def test_entanglement_fidelity_of_figure_3():
    """Section 5.2: only the general maps outperform ASM, and they are close to the upper bound."""
    means = rates("figure3c_entanglement_fidelity.csv")
    table = read_table(DATA / "figure3c_general_maps.csv")
    assert len(table) == 200 * len(RYTOV_SWEEP)
    for rytov in RYTOV_SWEEP:
        rows = select(table, rytov_variance=rytov)
        assert_allclose(column(rows, "seed"), np.arange(1, 201))
        fidelity, upper = column(rows, "fidelity"), column(rows, "upper_bound")
        # ASM with perfect CSI in the same channel realizations
        asm = np.prod([(1 + 3 * column(rows, name)) / 4 for name in ("tau_1", "tau_2")], axis=0)
        assert np.all(asm < fidelity) and np.all(fidelity < upper)
        for name, values in (("asm", asm), ("general", fidelity), ("upper_bound", upper)):
            stored = [means[name, rytov][x] for x in ("entanglement_fidelity", "low", "high")]
            assert_allclose(mean_interval(values), stored, atol=2e-5)
        assert 0.17 < np.mean(fidelity - asm) < 0.2
        assert np.mean(upper - fidelity) < 0.01
        assert_allclose(column(rows, "fidelity_one_lost").mean(), 0.7, atol=0.035)
        for name in ("rx", "tx", "fixed", "code"):
            assert means[name, rytov]["entanglement_fidelity"] < asm.mean()


def test_photon_budgets_of_figure_4():
    """The rate never decreases with the budget and reaches the highest rate in Figure 4a."""
    table = read_table(DATA / "figure4b_photon_budget.csv")
    highest = rates("figure4a_rates.csv")
    for strategy in STRATEGIES:
        rows = select(table, strategy=strategy)
        budget, rate = column(rows, "photon_budget"), column(rows, "rate")
        assert_allclose(budget, np.arange(81) / 20)
        assert rate[0] == 0
        assert np.all(np.diff(rate) >= 0) and np.all(np.diff(rate, 2) < 2e-5)
        assert_allclose(rate[-1], highest[strategy, 2.5]["rate"], atol=2e-5)
        assert np.all(column(rows, "rate_low") <= rate)
        assert np.all(rate <= column(rows, "rate_high"))


def number(quantity, rytov):
    rows = select(read_table(DATA / "section5_numbers.csv"), rytov_variance=rytov)
    (row,) = [row for row in rows if row["quantity"].startswith(quantity)]
    return row["value"]


def test_numbers_of_section_5():
    """Values for the statements in Section 5. The text rounds them or gives them in words."""
    values = {
        "Fixed modes: photon in the correct mode": (36, None, 16),
        "Fixed modes: photon in a wrong mode": (23, None, 17),
        "Crosstalk that ASM removes": (89, 90, 91),
        "Gain of ASM over Tx precoding": (9, 19, 28),
        "ASM with four photons in every channel use: change of the rate": (0, -1, -2),
        "All light: gain of ASM over Rx combining": (8, 11, 13),
        "Modes optimized for the statistics: gain": (10, 17, 24),
        "Four symmetric photons in the single beam: rate increase": (8, 21, 33),
    }
    for quantity, expected in values.items():
        for rytov, value in zip(STRENGTHS, expected, strict=True):
            if value is not None:
                assert abs(number(quantity, rytov) - value) < 1.5, (quantity, rytov)


def test_photon_efficiency_in_section_5():
    """Section 5.3: values in strong turbulence."""
    values = {
        "Photon budget of two photons: rate of ASM": 0.98,
        "Photon budget of two photons: rate of Tx precoding": 0.85,
        "Photon budget of two photons: rate of SISO": 0.74,
        "Photon budget of three photons: rate of ASM": 1.10,
        "Photon budget of three photons: rate per photon of ASM": 0.37,
        "ASM with four photons in every channel use: aggregate rate": 1.08,
        "ASM with four photons in every channel use: rate per photon": 0.27,
    }
    for quantity, value in values.items():
        assert_allclose(number(quantity, 2.5), value, atol=0.005, err_msg=quantity)
    assert_allclose(number("Photon budget above which ASM", 2.5), 1.2, atol=0.05)


def test_map_is_complete():
    rows = read_table(DATA / "figure5a_map.csv")
    assert len(rows) == 17 * 21
    z, _, gain, line = gain_map(rows)
    assert 30 < gain.max() < 32
    # Limit of ASM: Rytov variance of about 3.5 at 1 km and 9 at 5 km
    assert_allclose(line[[0, -1]], (3.56, 8.83), atol=0.1)
    assert np.all(np.diff(z) > 0)
    for row in rows:
        others = {strategy: row[strategy] for strategy in STRATEGIES[:-1]}
        best = max(others, key=others.get)
        assert row["best_other"] == best or others[row["best_other"]] == others[best]
        if others[best] > 0.1:
            assert_allclose(row["gain"], 100 * (row["asm"] / others[best] - 1), atol=0.02)


def test_realizations_agree_with_the_means():
    realizations = read_table(DATA / "figure4a_realizations.csv")
    means = rates("figure4a_rates.csv")
    for rytov in STRENGTHS:
        rows = select(realizations, rytov_variance=rytov)
        assert_allclose(column(rows, "seed"), np.arange(1, 201))
        for strategy in STRATEGIES:
            row = means[strategy, rytov]
            stored = [row[name] for name in ("rate", "rate_low", "rate_high")]
            assert_allclose(mean_interval(column(rows, strategy)), stored, atol=2e-5)


@pytest.mark.parametrize("figure", range(2, 8))
def test_data_of_the_figures_are_finite(figure):
    for columns in paper_data(DATA, figure).values():
        lengths = {len(values) for values in columns.values()}
        assert len(lengths) == 1
        assert all(np.isfinite(values).all() for values in columns.values())


def test_limits_of_asm_in_figure_5():
    """Section 5.4: age of the CSI, loss of the mode devices and one-way communication."""
    age = read_table(DATA / "figure5c_csi_age.csv")
    loss = read_table(DATA / "figure5d_device_loss.csv")
    for rytov, limit in ((1.25, 0.45), (2.5, 0.34)):
        for row in select(age, rytov_variance=rytov, pointing_drift="with age"):
            assert (row["gain"] > 0) == (row["csi_age_rx_ms"] < limit)
        for row in select(age, rytov_variance=rytov, pointing_drift="constant"):
            assert row["gain"] > 10
    assert max(row["gain"] for row in loss if row["device_loss_db"] == 1) < 0
    one_way = select(read_table(DATA / "figure5b_communication.csv"), communication="one-way")
    assert 5 < max(row["gain"] for row in one_way) < 10


def test_impairments_in_figure_6():
    """Section 8.1: diffraction, pointing errors and turbulence, one at a time."""
    rows = read_table(DATA / "figure6_impairments.csv")
    outcomes = ("correct_mode", "crosstalk", "loss")
    assert_allclose(sum(column(rows, name) for name in outcomes), 1, atol=2e-5)
    diffraction = select(rows, impairment="diffraction")
    assert_allclose(column(diffraction, "link_length_km"), np.arange(1, 5.1, 0.5))
    assert np.all(np.diff(column(diffraction, "loss")) > 0)
    assert column(diffraction, "loss").max() > 0.5
    assert column(diffraction, "crosstalk").max() < 0.04
    assert column(diffraction, "fidelity").min() > 0.98
    # The fidelity decreases with the fraction of the arriving photons that are in a wrong mode.
    for impairment, points in (("pointing error", 12), ("turbulence", 11)):
        chosen = select(rows, impairment=impairment)
        assert len(chosen) == points
        wrong = column(chosen, "crosstalk") / (1 - column(chosen, "loss"))
        assert np.all(np.diff(wrong) > 0)
        assert np.all(np.diff(column(chosen, "fidelity")) < 0)
    # All panels contain the link of 3 km without pointing errors and turbulence.
    same = select(rows, link_length_km=3, pointing_error_urad=0, rytov_variance=0)
    assert len(same) == 3
    for name in (*outcomes, "fidelity"):
        assert np.ptp(column(same, name)) < 2e-3
    # The point with the pointing error of the paper agrees with Figures 2a and 3a.
    (default,) = select(rows, pointing_error_urad=3.5)
    fixed = select(read_table(DATA / "figure2ab_fixed_modes.csv"), rytov_variance=0)
    for name in outcomes:
        assert_allclose(default[name], column(fixed, name).mean(), atol=1e-5)
    assert default["fidelity"] == rates("figure3ab_fidelity.csv")["fixed", 0.0]["fidelity"]


def test_more_receive_modes_move_the_limit_of_asm():
    """Section 5.4: six points near the dotted line in Figure 5a or above it."""
    rows = select(read_table(DATA / "section5_numbers.csv"), section=5.4)
    values = {(row["quantity"], row["rytov_variance"]): row["value"] for row in rows}
    for length, *strengths in ((1, 3.5, 4.5), (3, 7.5, 9.5), (5, 9, 10)):
        for rytov in strengths:
            link = f"Link of {length} km: "
            light = values[
                f"{link}light in Bob's 66 receive modes that lies in his four modes", rytov
            ]
            assert light < 50
            assert values[f"{link}ASM with 66 receive modes", rytov] > values[f"{link}SISO", rytov]


@pytest.mark.parametrize(
    "name, columns, rate, gain",
    [
        ("figure7_accuracy", ("gain_over_rx_change", "gain_over_tx_change"), 2, 2),
        ("figure5a_accuracy", ("gain_change",), 4.05, 5),
    ],
)
def test_numerical_accuracy(name, columns, rate, gain):
    """Section 8.4: largest changes for another grid, more phase screens or another outer scale."""
    rows = read_table(DATA / f"{name}.csv")
    assert max(abs(column(rows, "rate_change"))) < rate
    assert max(abs(column(rows, name)).max() for name in columns) < gain


def links(text):
    """Relative links in a Markdown text."""
    return {
        link
        for link in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
        if not link.startswith(("http:", "https:"))
    }


def test_links_in_the_documentation():
    for path in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
        for link in links(path.read_text(encoding="utf-8")):
            assert (path.parent / link).exists(), (path.name, link)
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "markdown":
                for link in links("".join(cell["source"])):
                    assert (path.parent / link).exists(), (path.name, link)


def test_readme_lists_every_figure_script_and_table():
    listed = links((ROOT / "README.md").read_text(encoding="utf-8"))
    for path in [*DATA.glob("*.csv"), *(ROOT / "scripts").glob("figure*.py")]:
        assert path.relative_to(ROOT).as_posix() in listed, path.name


def test_number_format(tmp_path):
    path = tmp_path / "table.csv"
    write_table(path, ["a", "b"], [[1 / 3, -1e-9], [1234.5678, "x"], [None, 2]])
    with path.open(encoding="utf-8") as file:
        assert list(csv.reader(file))[1:] == [["0.33333", "0"], ["1234.57", "x"], ["", "2"]]
    assert read_table(path)[0] == {"a": 0.33333, "b": 0.0}


def test_example_in_the_readme():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    (example,) = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    exec(compile(example, "README.md", "exec"), {})
