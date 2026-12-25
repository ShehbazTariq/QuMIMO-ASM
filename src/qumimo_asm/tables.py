"""Tables with the numerical results of the paper (CSV files in data/)."""

import csv
from pathlib import Path

import numpy as np


def _text(value) -> str:
    """Fixed number format with five decimals or six digits, so that changes are easy to compare."""
    if not isinstance(value, (float, np.floating)):
        return "" if value is None else str(value)
    if abs(value) >= 1:
        return f"{value:.6g}"
    return f"{round(float(value), 5) + 0.0:.5f}".rstrip("0").rstrip(".")


def _value(text: str):
    try:
        return float(text)
    except ValueError:
        return text


def write_table(path: Path, columns: list[str], rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([[_text(value) for value in row] for row in rows])


def read_table(path: Path) -> list[dict]:
    """Rows of a table. Numbers are returned as floats."""
    with Path(path).open(encoding="utf-8", newline="") as file:
        return [{key: _value(text) for key, text in row.items()} for row in csv.DictReader(file)]


def select(rows: list[dict], **values) -> list[dict]:
    """Rows in which the columns have the given values."""
    return [row for row in rows if all(row[key] == value for key, value in values.items())]


def column(rows: list[dict], name: str) -> np.ndarray:
    return np.array([row[name] for row in rows])
