# Reproducing the results

All results follow from seeds. The simulation first calculates the channel matrices of the link and stores them in `artifacts/channels`, which is not part of the repository. The scripts for the figures read these matrices and write their results to `data`. The figures are drawn only from these tables. The notebooks use the same tables and also simulate a few realizations. The [model page](model.md#symbols) explains the symbols and abbreviations.

## Environment

The results were calculated with Python 3.11, NumPy 2.2.6 and SciPy 1.16.3. The [lock file](../uv.lock) contains the versions of all packages.

```bash
uv sync --locked --extra notebooks --extra test --python 3.11
uv run --no-sync python -m pytest -q
```

Alternatively, install the package with pip in a new virtual environment and omit `uv run --no-sync` in all commands.

```bash
python -m pip install -e ".[notebooks,test]"
```

## Commands

Run the commands in the folder of the repository. With uv, put `uv run --no-sync` in front of the commands in the tables. The times are approximate values for a laptop processor with 16 cores and 13 parallel processes, while other programs are running. The option `--workers` of `simulate.py`, `general_maps.py` and `optimize_modes.py` changes the number of processes. By default, `simulate.py` and `general_maps.py` use two thirds of the logical processors. Each process of `simulate.py` needs about 0.3 GB of memory, 0.6 GB for the map and for Figure 6a, and 1.1 GB for the test of the accuracy of the map. Each process of `general_maps.py` needs about 0.7 GB for the upper bound.

The files for all Rytov variances of one link are written together when its simulation is complete. Existing files are kept, so that an interrupted simulation continues with the first incomplete link. If you change a parameter of the simulation, delete the old files first.

| Simulation | Used for | Time |
|---|---|---:|
| `python scripts/simulate.py turbulence` | Figures 2 to 4, 5b to 5e and 6b, Sections 5 and 8.3 | 4&nbsp;min |
| `python scripts/simulate.py pointing` | Figure 5e | 7&nbsp;min |
| `python scripts/simulate.py csi-age` | Figure 5c | 14&nbsp;min |
| `python scripts/simulate.py impairments` | Figure 6 | 12&nbsp;min |
| `python scripts/simulate.py accuracy` | Figure 7 | 27&nbsp;min |
| `python scripts/simulate.py statistical-modes` | Section 5.3 | 5&nbsp;min |
| `python scripts/simulate.py training` | Optimization of the modes in Section 5.3 | 23&nbsp;min |
| `python scripts/simulate.py map --points 1,3.5 1,4.5 3,7.5 3,9.5 5,9 5,10` | Section 5.4, six points of Figure 5a | 42&nbsp;min |

| Evaluation | Table in `data` | Time |
|---|---|---:|
| `python scripts/figure2.py` | `figure2ab_fixed_modes.csv`, `figure2c_matched_modes.csv` | 10&nbsp;s |
| `python scripts/figure3.py` | `figure3ab_fidelity.csv`, `figure3c_entanglement_fidelity.csv` | 30&nbsp;s |
| `python scripts/figure4.py` | `figure4a_rates.csv`, `figure4a_realizations.csv`, `figure4b_photon_budget.csv` | 40&nbsp;s |
| `python scripts/figure5.py` | `figure5b_communication.csv` to `figure5e_pointing.csv` | 2&nbsp;min |
| `python scripts/figure6.py` | `figure6_impairments.csv` | 20&nbsp;s |
| `python scripts/figure7.py` | `figure7_accuracy.csv` | 30&nbsp;s |
| `python scripts/section5.py` | `section5_numbers.csv` | 45&nbsp;s |
| `python scripts/section8.py` | `section8_numbers.csv` | 4&nbsp;min |

The script `figure3.py` uses the table of the [general CPTP maps](#general-cptp-maps), and `section5.py` uses the tables of Figures 3 to 5. For a quick test, calculate one figure from the beginning, for example with

```bash
uv run --no-sync python scripts/simulate.py turbulence
uv run --no-sync python scripts/figure4.py
uv run --no-sync python scripts/draw_figures.py 4
```

## Figures

The script [draw_figures.py](../scripts/draw_figures.py) draws Figures 2 to 7 from the tables. The TeX sources are in [figures](../figures), and the PDF and PNG files are written to `artifacts/figures`.

```bash
uv run --no-sync python scripts/draw_figures.py
```

This step needs LuaLaTeX with the `standalone` class and PGFPlots 1.18 or later, and `pdftocairo` from Poppler. On Debian or Ubuntu, install them with

```bash
sudo apt-get install texlive-luatex texlive-pictures texlive-latex-extra poppler-utils
```

On Windows, MiKTeX contains the same packages.

## Random numbers

A channel realization is identified by its seed. The seeds 201 to 600 are used for Figure 7 and for the optimization of the modes, and the seeds 1 to 200 for all other results. Diffraction alone (Figure 6a) is not random, so that one realization is enough. All random numbers of a realization, i.e., the phase screens, the pointing errors, the pilot phases and the crosstalk of the devices that transform the modes, follow from its seed. All strategies are therefore compared for the same realizations, and the statistical uncertainty of the gains is estimated from paired samples. With another grid or number of phase screens, as in Figures 5a and 7, the same seeds give other channel realizations.

The simulation uses single precision for the fields. Other processors or library versions can change the last digits. Between a laptop with Windows and a cluster with Linux, the elements of the channel matrices differed by less than $10^{-6}$.

## General CPTP maps

The table [figure3c_general_maps.csv](../data/figure3c_general_maps.csv) contains the entanglement fidelity of the optimized general maps and its upper bound for 200 channel realizations at each of the 11 Rytov variances. With perfect CSI, both depend only on the transmissivities of the matched modes, which are part of the table. The channel matrices are therefore not needed. The following commands calculate some of the values again.

```bash
uv run --no-sync python scripts/general_maps.py 2.5,1
uv run --no-sync python scripts/general_maps.py 0,1 1.25,50 2.5,200 --starts 4 --without-bound
```

Each argument is a Rytov variance and the seed of a channel realization. The script prints the new values and those of the table. The first command takes about 3 minutes, most of it for the upper bound. The second command uses fewer random encoders, omits the upper bound and takes less than one minute.

The complete table needs about 120 core hours and was calculated on a computer cluster. Without a seed, an argument stands for all realizations at this Rytov variance, and the option `--save` writes the new values to the table. Then run `figure3.py`, which averages them over the channel realizations. This script also needs the channel matrices from `simulate.py turbulence`.

## Map of the gain

The map in Figure 5a has 357 points, i.e., 17 link lengths and 21 Rytov variances, with 200 realizations each. It uses a wider grid and 13 phase screens and needs about 400 core hours. The table [figure5a_map.csv](../data/figure5a_map.csv) was therefore calculated on a computer cluster. The following commands calculate two of its points again.

```bash
uv run --no-sync python scripts/simulate.py map --points 1,2.5 3,9.5
uv run --no-sync python scripts/figure5.py map
```

The second command prints the old and the new values and replaces the points in the table. Without `--points`, `simulate.py` calculates the complete map.

The table [figure5a_accuracy.csv](../data/figure5a_accuracy.csv) belongs to Section 8.4 and was also calculated on a cluster. For nine points of the map, it contains the change of the rate of ASM and of its gain for a grid with a 1.5 times smaller spacing, a 1.5 times wider grid and twice as many phase screens. The gain refers to the best other strategy in the map (column `best_other`), even if another strategy has a higher rate with the changed setting. Since the channel realizations differ from those of the map, the changes also contain a statistical uncertainty. Single points can be calculated again and need about ten core hours each.

```bash
uv run --no-sync python scripts/simulate.py map-accuracy --points 1,2.5
uv run --no-sync python scripts/figure5.py map-accuracy
```

## Modes that are optimized for the channel statistics

Section 5.3 also considers transmit and receive modes that are optimized for the channel statistics ([Belmonte and Kahn, Opt. Express 29, 43556, 2021](https://doi.org/10.1364/OE.442797)). They depend on the turbulence strength, but not on the channel realization. The table [statistical_modes.csv](../data/statistical_modes.csv) contains their coefficients for the first 28 LG modes. The columns `re_1`, `im_1` to `re_4`, `im_4` are the real and imaginary parts of the coefficients for the four modes of one station. For ASM, the modes maximize the mean number of photons in Bob's four modes. For Tx precoding and Rx combining, they maximize an approximate rate in which the photons are treated as distinguishable.

The script [optimize_modes.py](../scripts/optimize_modes.py) calculates these modes. It needs PyTorch, which is not part of the environment. The option `--with torch` in the second command installs it temporarily. With pip, first run `python -m pip install torch` and omit this option.

```bash
uv run --no-sync python scripts/simulate.py training
uv run --no-sync --with torch python scripts/optimize_modes.py
```

The optimization takes about 4 minutes and writes the modes to `artifacts/statistical_modes.csv`. On another computer, the coefficients can differ from those in `data`, since several sets of modes have approximately the same rate.

To evaluate other modes, copy their file to `data`, delete the files `statistical-modes-*` in `artifacts/channels`, and run `simulate.py statistical-modes` and `section5.py` again.

## Channel matrices

Each file in `artifacts/channels` contains the matrices of one point.

| Array | Axes |
|---|---|
| `matrices` | Realization, time (CSI at Alice, CSI at Bob, photons), receive mode, transmit mode |
| `siso` | Transmissivity of the SISO beam for each realization |
| `seeds` | Seed of each realization |
| `setting` | Parameters of the simulation as JSON text |

The files of all simulations in the first table above have a size of about 60 MB, and those of the complete map about 450 MB.

## Notebooks and tests

```bash
uv run --no-sync python scripts/execute_notebooks.py
```

This command runs all notebooks and writes copies with the results to `artifacts/executed`. With `--save`, the results are stored in the notebooks.

The tests check the following parts of the model.

- The Choi operator of the end-to-end channel is positive and satisfies the trace condition. For matched modes, it is a product of erasure channels.
- The photon statistics agree with an independent calculation in Fock space.
- The rates and the entanglement fidelity have the known values for erasure channels, and the rates also for the $[[4,2,2]]$ code and for symmetric states.
- The alternating optimization of the general maps never decreases the entanglement fidelity and agrees with the stored values. With equal transmissivities, its result is equal to the upper bound for one qubit and close to it for two qubits.
- The structure function of the phase screens agrees with the theory within 3% for distances up to the telescope diameter.
- New simulations of several realizations agree with the stored tables, and the tables agree with the numbers in the paper.
