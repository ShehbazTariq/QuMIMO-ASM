# Contributing

Questions and bug reports are welcome as [GitHub issues](https://github.com/ShehbazTariq/QuMIMO-ASM/issues). For a bug report, please include the version or commit, the operating system, the Python version and the smallest example that shows the problem, together with the expected and the observed result. Use a synthetic channel matrix or a random seed if your calculation depends on unpublished data.

For a new transmission strategy, define the encoder and the decoder, the number of photons and the channel state information that each station needs. Compare the strategy with the existing ones for the same channel realizations, and add a test with a known result.

## Before submitting a change

Install the environment as described in the [reproduction guide](docs/reproduction.md) and run

```bash
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
uv run --no-sync python -m pytest -q
uv run --no-sync python scripts/execute_notebooks.py
```

The last command writes copies of the notebooks to `artifacts/executed`. If a change affects a table in `data`, explain the reason and run the script of this table again. If it also affects the channel matrices, first delete their files in `artifacts/channels` and simulate them again, since `simulate.py` keeps existing files. Channel matrices, settings of your computer and passwords do not belong in the repository.
