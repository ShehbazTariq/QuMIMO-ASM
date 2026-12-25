"""Draw Figures 2 to 6 of the paper from the tables in data/.

    python scripts/draw_figures.py        # all figures
    python scripts/draw_figures.py 3 4

The PDF files are written to artifacts/figures/. LuaLaTeX and Poppler are needed.
"""

import argparse

from common import DATA, ROOT

from qumimo_asm.plotting import Figures, paper_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    numbers = [[], *range(2, 7)]
    text = "2 to 6 (default: all)"
    parser.add_argument(
        "figures", nargs="*", type=int, choices=numbers, metavar="number", help=text
    )
    for number in parser.parse_args().figures or range(2, 7):
        folder = Figures(ROOT).draw(f"figure{number}", paper_data(DATA, number))
        print((folder / "figure.pdf").relative_to(ROOT))
