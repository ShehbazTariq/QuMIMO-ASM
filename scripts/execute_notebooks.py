"""Run the notebooks in fresh kernels.

    python scripts/execute_notebooks.py
    python scripts/execute_notebooks.py 2 3 --save

By default, all four notebooks are run, and copies with the results are written to
artifacts/executed. With --save, the results are stored in notebooks/.
"""

import argparse
from pathlib import Path

import nbformat
from common import ROOT
from nbclient import NotebookClient

SOURCE = ROOT / "notebooks"


def execute(source: Path, folder: Path) -> None:
    notebook = nbformat.read(source, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(source.parent)}},
        record_timing=False,
    )
    client.execute()
    # Only the results are stored, without details of the computer.
    notebook.metadata = nbformat.from_dict(
        {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        }
    )
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
        for output in cell.get("outputs", []):
            if output.output_type == "stream" and output.name == "stderr":
                raise RuntimeError(f"Unexpected message in {source.name}: {output.text[:500]}")
    nbformat.validate(notebook)
    folder.mkdir(parents=True, exist_ok=True)
    text = nbformat.writes(notebook) + "\n"
    (folder / source.name).write_text(text, encoding="utf-8", newline="\n")
    print(f"Executed {source.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebooks", nargs="*", type=int, metavar="number")
    parser.add_argument("--save", action="store_true", help="write the results to notebooks/")
    arguments = parser.parse_args()
    for number in arguments.notebooks or range(1, 5):
        (path,) = SOURCE.glob(f"{number:02d}_*.ipynb")
        execute(path, SOURCE if arguments.save else ROOT / "artifacts" / "executed")
