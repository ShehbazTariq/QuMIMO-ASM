"""Figures of the paper and of the notebooks with PGFPlots.

The TeX sources are in figures/. Every figure is compiled together with its
numerical data in artifacts/figures/<name>/. LuaLaTeX with PGFPlots and Poppler
(pdftocairo) are needed.
"""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import RectBivariateSpline

from qumimo_asm.strategies import OTHER_STRATEGIES, STRATEGIES
from qumimo_asm.tables import column, read_table, select


def _run(command, directory):
    if shutil.which(command[0]) is None:
        raise RuntimeError(f"{command[0]} is missing. See docs/reproduction.md.")
    result = subprocess.run(
        command,
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=300,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed.\n{result.stdout[-1800:]}")


def _data_file(columns: dict) -> str:
    """Text of a PGFPlots table with one named column per entry."""
    values = np.column_stack([np.asarray(value, dtype=float) for value in columns.values()])
    if not np.isfinite(values).all():
        raise ValueError("The data of a figure must be finite.")
    lines = [" ".join(columns)] + [" ".join(f"{x:.6g}" for x in row) for row in values]
    return "\n".join(lines) + "\n"


class Figures:
    """Compile figures and show them in a notebook. root is the folder of the repository."""

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.sources = self.root / "figures"
        self.output = self.root / "artifacts" / "figures"

    def draw(self, name: str, tables: dict[str, dict]) -> Path:
        """Compile figures/<name>.tex with its data files and return the folder with the results.

        tables contains the columns of each data file. A figure is not compiled
        again if neither its source nor its data have changed.
        """
        files = {
            "figure.tex": (self.sources / f"{name}.tex").read_text(encoding="utf-8"),
            "style.tex": (self.sources / "style.tex").read_text(encoding="utf-8"),
            **{f"{table}.dat": _data_file(columns) for table, columns in tables.items()},
        }
        folder = self.output / name
        if (folder / "figure.png").is_file() and all(
            (folder / file).is_file() and (folder / file).read_text(encoding="utf-8") == text
            for file, text in files.items()
        ):
            return folder
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            for file, text in files.items():
                (work / file).write_text(text, encoding="utf-8", newline="\n")
            options = ["-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error"]
            _run(["lualatex", *options, "figure.tex"], work)
            if "legend to name" in files["figure.tex"]:
                _run(["lualatex", *options, "figure.tex"], work)
            _run(["pdftocairo", "-png", "-singlefile", "-r", "165", "figure.pdf", "figure"], work)
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            for file in ("figure.pdf", "figure.png", *files):
                shutil.copyfile(work / file, folder / file)
        return folder

    def show(self, name: str, tables: dict[str, dict]) -> None:
        """Embed a figure in a notebook, so that it can also be read without TeX."""
        from IPython.display import Image, display

        display(Image(filename=str(self.draw(name, tables) / "figure.png")))

    def show_paper(self, number: int) -> None:
        self.show(f"figure{number}", paper_data(self.root / "data", number))


# Data of the figures of the paper


def paper_data(data: Path, number: int) -> dict[str, dict]:
    """Data files of one of Figures 2 to 7 from the tables in data/."""
    figures = _figure2, _figure3, _figure4, _figure5, _figure6, _figure7
    return dict(enumerate(figures, start=2))[number](Path(data))


def _with_interval(rows, name, prefix, low=None, high=None):
    """Columns <prefix>, <prefix>L and <prefix>U of a value and the limits of its uncertainty."""
    low, high = low or f"{name}_low", high or f"{name}_high"
    names = {prefix: name, f"{prefix}L": low, f"{prefix}U": high}
    return {key: column(rows, value) for key, value in names.items()}


def _figure2(data):
    rows = read_table(data / "figure2ab_fixed_modes.csv")
    files = {}
    for panel, rytov in (("a", 0.0), ("b", 2.5)):
        means = []
        for group, (p, azimuthal) in enumerate(((0, (0,)), (0, (-1, 1)), (1, (0,)))):
            chosen = [
                row for row in select(rows, rytov_variance=rytov, p=p) if row["l"] in azimuthal
            ]
            points = {name: column(chosen, name) for name in ("correct_mode", "crosstalk", "loss")}
            # Rounding errors of the simulation must not leave the triangle.
            files[f"{panel}{group}"] = {
                key.split("_")[0]: np.clip(value, 0, 1) for key, value in points.items()
            }
            means.append([group, *(value.mean() for value in points.values())])
        names = ("group", "correct", "crosstalk", "loss")
        files[f"{panel}mean"] = dict(zip(names, np.array(means).T, strict=True))
    rows = read_table(data / "figure2c_matched_modes.csv")
    files["c"] = {"x": column(select(rows, k=1), "rytov_variance")}
    for k in range(1, 5):
        chosen = select(rows, k=k)
        files["c"] |= _with_interval(chosen, "transmissivity", f"t{k}", "low", "high")
    return files


def _figure3(data):
    rows = read_table(data / "figure3ab_fidelity.csv")
    pairs = read_table(data / "figure3c_entanglement_fidelity.csv")
    x = {"x": column(select(rows, strategy="asm"), "rytov_variance")}
    fidelity, non_outage, entanglement = dict(x), dict(x), dict(x)
    for strategy in ("asm", "rx", "tx", "fixed", "code"):
        chosen = select(rows, strategy=strategy)
        fidelity |= _with_interval(chosen, "fidelity", strategy)
        non_outage |= _with_interval(chosen, "non_outage", strategy)
    name = "entanglement_fidelity"
    for strategy in ("asm", "rx", "tx", "fixed", "code", "general"):
        chosen = select(pairs, strategy=strategy)
        entanglement |= _with_interval(chosen, name, strategy, "low", "high")
    entanglement["bound"] = column(select(pairs, strategy="upper_bound"), name)
    return {"a": fidelity, "b": non_outage, "c": entanglement}


def _figure4(data):
    files = {}
    for panel, name, x in (
        ("a", "figure4a_rates.csv", "rytov_variance"),
        ("b", "figure4b_photon_budget.csv", "photon_budget"),
    ):
        rows = read_table(data / name)
        files[panel] = {"x": column(select(rows, strategy="asm"), x)}
        for strategy in STRATEGIES:
            files[panel] |= _with_interval(select(rows, strategy=strategy), "rate", strategy)
    return files


def gain_map(rows: list[dict], lengths: int = 65, strengths: int = 81):
    """Gain G in percent on a fine grid for Figure 5a, and the line with G = 0.

    The mean rate of each strategy is interpolated with cubic splines through all
    simulated points. Returns the link lengths in km, the Rytov variances, the
    gain [Rytov variance, length] and the Rytov variance with zero gain for each
    length.
    """
    z = np.unique(column(rows, "link_length_km"))
    x = np.unique(column(rows, "rytov_variance"))
    fine_z, fine_x = np.linspace(z[0], z[-1], lengths), np.linspace(x[0], x[-1], strengths)
    rates = {}
    for strategy in STRATEGIES:
        values = column(rows, strategy).reshape(len(z), len(x))
        rates[strategy] = RectBivariateSpline(z, x, values, s=0)(fine_z, fine_x).T
    best = np.max([rates[strategy] for strategy in OTHER_STRATEGIES], axis=0)
    gain = 100 * (rates["asm"] / best - 1)
    line = []
    for profile in gain.T:
        last = np.flatnonzero(profile > 0)[-1]
        step = profile[last] / (profile[last] - profile[last + 1])
        line.append(fine_x[last] + step * (fine_x[last + 1] - fine_x[last]))
    return fine_z, fine_x, gain, np.array(line)


def _figure5(data):
    z, x, gain, line = gain_map(read_table(data / "figure5a_map.csv"))
    grid_z, grid_x = np.meshgrid(z, x)
    files = {
        "map": {"z": grid_z.ravel(), "x": grid_x.ravel(), "gain": gain.ravel()},
        "line": {"z": z, "x": line},
    }

    def sweep(rows, name):
        rows = sorted(rows, key=lambda row: row[name])
        return {"x": column(rows, name)} | _with_interval(rows, "gain", "g")

    communication = read_table(data / "figure5b_communication.csv")
    for kind in ("two-way", "one-way"):
        rows = select(communication, communication=kind)
        files[kind] = sweep(rows, "rytov_variance")
    age = read_table(data / "figure5c_csi_age.csv")
    loss = read_table(data / "figure5d_device_loss.csv")
    pointing = read_table(data / "figure5e_pointing.csv")
    for index, rytov in enumerate((0.0, 1.25, 2.5)):
        files[f"loss{index}"] = sweep(select(loss, rytov_variance=rytov), "device_loss_db")
        files[f"pointing{index}"] = sweep(
            select(pointing, rytov_variance=rytov), "pointing_error_urad"
        )
        rows = select(age, rytov_variance=rytov, pointing_drift="with age")
        files[f"age{index}"] = sweep(rows, "csi_age_rx_ms")
        if rytov:
            constant = select(age, rytov_variance=rytov, pointing_drift="constant")
            start = [row for row in rows if row["csi_age_rx_ms"] == 0]
            files[f"drift{index}"] = sweep(start + constant, "csi_age_rx_ms")
    return files


def _figure6(data):
    rows = read_table(data / "figure6_impairments.csv")
    files = {}
    for panel, impairment, name in (
        ("a", "diffraction", "link_length_km"),
        ("b", "pointing error", "pointing_error_urad"),
        ("c", "turbulence", "rytov_variance"),
    ):
        chosen = select(rows, impairment=impairment)
        files[panel] = {"x": column(chosen, name)}
        for quantity in ("correct_mode", "crosstalk", "loss", "fidelity"):
            files[panel] |= _with_interval(chosen, quantity, quantity.split("_")[0])
    return files


def _figure7(data):
    rows = read_table(data / "figure7_accuracy.csv")
    files = {}
    for index, rytov in enumerate((1.25, 2.5)):
        chosen = select(rows, rytov_variance=rytov)[1:]
        columns = {"x": np.arange(1, len(chosen) + 1)}
        for key, name in (("rate", "rate"), ("rx", "gain_over_rx"), ("tx", "gain_over_tx")):
            value = column(chosen, f"{name}_change")
            columns[key] = value
            columns[f"{key}plus"] = column(chosen, f"{name}_change_high") - value
            columns[f"{key}minus"] = value - column(chosen, f"{name}_change_low")
        files[f"accuracy{index}"] = columns
    return files
