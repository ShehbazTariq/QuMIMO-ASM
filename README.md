# QuMIMO-ASM

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25653829.svg)](https://doi.org/10.5281/zenodo.25653829)

Code and data of the paper **Adaptive Spatial Multiplexing for Entanglement Distribution through Atmospheric Turbulence**.

Alice and Bob share Bell pairs over a free-space optical link. Alice sends several photons at the same time in different spatial modes, but diffraction, turbulence and pointing errors result in photon loss and in crosstalk between the modes. The paper describes the transmission as an error recovery problem with an encoder at Alice, a quantum multiple-input multiple-output (QuMIMO) channel and a decoder at Bob. With perfect channel state information (CSI), ideal devices and at most one photon per mode, matching the spatial modes at both stations factorizes the channel for several indistinguishable photons into independent erasure channels, one for each Bell pair. Adaptive spatial multiplexing (ASM) uses this result. It adapts the spatial modes at both stations and the number of Bell pairs to the estimated channel.

This repository simulates the link and calculates the aggregate rate of ASM and of six other transmission strategies. It also calculates the fidelity of the strategies that distribute several Bell pairs and, as a benchmark, optimizes general completely positive and trace-preserving (CPTP) maps at both stations. The repository contains the data of all figures.

![Aggregate rate of seven transmission strategies as a function of the Rytov variance and of the photon budget](docs/figures/transmission_strategies.png)

**Aggregate rate for different turbulence strengths and photon budgets (Figure 4 of the paper).** (a) Aggregate rate as a function of the Rytov variance. (b) Highest mean aggregate rate of each strategy at a Rytov variance of 2.5 as a function of the photon budget, i.e., of the upper limit on the mean number of photons per channel use. ASM adapts the modes at both stations, Tx precoding only at the transmitter and Rx combining only at the receiver. With single-input single-output (SISO) transmission, Alice sends one photon in a single beam. Shaded bands show the statistical uncertainty.

## Figures and data

The script [simulate.py](scripts/simulate.py) calculates the channel matrices. One script for each of Figures 2 to 7 then evaluates them and writes the numerical results to `data`, and [draw_figures.py](scripts/draw_figures.py) draws the figures from these tables. The [reproduction guide](docs/reproduction.md) lists the commands and the computing times.

| Result | Content | Script | Data |
|---|---|---|---|
| Figure 2a, b | Crosstalk and loss of the fixed modes | [figure2.py](scripts/figure2.py) | [figure2ab_fixed_modes.csv](data/figure2ab_fixed_modes.csv) |
| Figure 2c | Transmissivities of the matched modes | [figure2.py](scripts/figure2.py) | [figure2c_matched_modes.csv](data/figure2c_matched_modes.csv) |
| Figure 3a, b | Bell-state fidelity and non-outage probability | [figure3.py](scripts/figure3.py) | [figure3ab_fidelity.csv](data/figure3ab_fidelity.csv) |
| Figure 3c | Entanglement fidelity of two Bell pairs with perfect CSI | [figure3.py](scripts/figure3.py) | [figure3c_entanglement_fidelity.csv](data/figure3c_entanglement_fidelity.csv) |
| Figure 3c | General CPTP maps and upper bound for each channel realization | [general_maps.py](scripts/general_maps.py) | [figure3c_general_maps.csv](data/figure3c_general_maps.csv) |
| Figure 4a | Aggregate rate for different turbulence strengths | [figure4.py](scripts/figure4.py) | [figure4a_rates.csv](data/figure4a_rates.csv), [figure4a_realizations.csv](data/figure4a_realizations.csv) |
| Figure 4b | Aggregate rate for different photon budgets | [figure4.py](scripts/figure4.py) | [figure4b_photon_budget.csv](data/figure4b_photon_budget.csv) |
| Figure 5a | Gain for different link lengths and turbulence strengths | [figure5.py](scripts/figure5.py) | [figure5a_map.csv](data/figure5a_map.csv), [figure5a_accuracy.csv](data/figure5a_accuracy.csv) |
| Figure 5b | Gain with two-way and one-way classical communication | [figure5.py](scripts/figure5.py) | [figure5b_communication.csv](data/figure5b_communication.csv) |
| Figure 5c | Gain for different ages of the CSI | [figure5.py](scripts/figure5.py) | [figure5c_csi_age.csv](data/figure5c_csi_age.csv) |
| Figure 5d | Gain for different losses of the devices that transform the modes (mode devices) | [figure5.py](scripts/figure5.py) | [figure5d_device_loss.csv](data/figure5d_device_loss.csv) |
| Figure 5e | Gain for different pointing errors | [figure5.py](scripts/figure5.py) | [figure5e_pointing.csv](data/figure5e_pointing.csv) |
| Figure 6 | Effect of diffraction, pointing errors and turbulence on the fixed modes | [figure6.py](scripts/figure6.py) | [figure6_impairments.csv](data/figure6_impairments.csv) |
| Figure 7 | Numerical accuracy | [figure7.py](scripts/figure7.py) | [figure7_accuracy.csv](data/figure7_accuracy.csv) |
| Numbers in Section 5 | Values that support the statements in the text | [section5.py](scripts/section5.py) | [section5_numbers.csv](data/section5_numbers.csv) |
| Section 5.3 | Spatial modes that are optimized for the channel statistics | [optimize_modes.py](scripts/optimize_modes.py) | [statistical_modes.csv](data/statistical_modes.csv) |
| Section 8.3 | Numerical optimization of the transformations, separate flags for empty modes and for modes with several photons | [section8.py](scripts/section8.py) | [section8_numbers.csv](data/section8_numbers.csv) |

The columns of the tables have the following meaning.

- `correct_mode`, `crosstalk` and `loss` are the probabilities that a photon sent in a fixed mode arrives in the correct receive mode, in another of Bob's four receive modes or in none of them. In the table of Figure 6, they are averaged over the four modes.
- In the tables of Figures 3a, 3b and 6, `fidelity` is the Bell-state fidelity, averaged over the Bell pairs that Bob does not flag, and `non_outage` is the non-outage probability.
- `entanglement_fidelity` is the mean entanglement fidelity of two Bell pairs, which includes the loss. The rows `general` contain the values of the optimized general CPTP maps, and the rows `upper_bound` contain the upper bound for all such maps.
- In [figure3c_general_maps.csv](data/figure3c_general_maps.csv), `tau_1` to `tau_4` are the transmissivities of the matched modes in one channel realization. The other columns contain the entanglement fidelity of the best general maps (`fidelity`), its value if one photon is lost (`fidelity_one_lost`) and the upper bound (`upper_bound`).
- `rate` and the columns named after a strategy, for example `asm`, contain the aggregate rate in ebits per channel use, where one ebit is the entanglement of one Bell pair.
- `gain` is the relative difference between the aggregate rate of ASM and the highest rate among the other strategies, and `best_other` is the strategy with this highest rate.
- `photons` in [figure4a_rates.csv](data/figure4a_rates.csv) is the mean number of photons per channel use, and `photon_budget` in [figure4b_photon_budget.csv](data/figure4b_photon_budget.csv) is the upper limit on this number. In [figure4a_realizations.csv](data/figure4a_realizations.csv), `photons_tx`, `photons_rx` and `photons_asm` are the numbers of photons in each channel realization.
- `setting` in [figure4a_rates.csv](data/figure4a_rates.csv) is the threshold for the selection of the modes (`tau_min`) or the set of Laguerre–Gaussian (LG) modes (`modes`, see the [conventions](docs/model.md#conventions-in-the-code)) with the highest mean rate. In [figure5a_accuracy.csv](data/figure5a_accuracy.csv) and [figure7_accuracy.csv](data/figure7_accuracy.csv), it is the setting of the simulation that is changed. In the table of Figure 7, `reference` is the simulation without changes.
- `pointing_drift` in [figure5c_csi_age.csv](data/figure5c_csi_age.csv) shows whether the drift of the pointing error increases with the age of the CSI (`with age`) or not (`constant`).
- `low`, `high` and the endings `_low` and `_high` show the statistical uncertainty. These limits are about two standard errors below and above the value.
- Gains and relative changes of a rate are in percent, and changes of a gain are in percentage points. Other units are part of the column name or listed in the column `unit`.

Table 1 (transmission strategies) is implemented in [strategies.py](src/qumimo_asm/strategies.py) and [general_maps.py](src/qumimo_asm/general_maps.py), and Table 2 (simulation parameters) in [parameters.py](src/qumimo_asm/parameters.py) and [link.py](src/qumimo_asm/link.py). Figure 1 is a sketch without numerical results.

## Installation

The code needs Python 3.11 to 3.13. The following commands use [uv](https://docs.astral.sh/uv/) and are run in the folder of the repository. The [reproduction guide](docs/reproduction.md#environment) also describes the installation with pip.

```bash
uv sync --locked --extra notebooks --extra test --python 3.11
uv run --no-sync python -m pytest -q
uv run --no-sync jupyter lab
```

[Drawing the figures](docs/reproduction.md#figures) also needs LuaLaTeX with PGFPlots and Poppler. The notebooks need these programs as well, since they draw figures.

## Notebooks

The notebooks explain the model step by step. They contain their results and can be read without running them. Each one runs independently within about one minute.

| Notebook | Content |
|---|---|
| [1. Channel matrix](notebooks/01_Channel_Matrix.ipynb) | Simulate the free-space link and calculate crosstalk, loss and matched modes |
| [2. Error recovery](notebooks/02_Error_Recovery.ipynb) | Encoder, QuMIMO channel and decoder, the Choi operator and its factorization into erasure channels |
| [3. Transmission strategies](notebooks/03_Transmission_Strategies.ipynb) | Compare ASM with six other strategies for imperfect CSI and different photon budgets, and with general CPTP maps for perfect CSI |
| [4. Link conditions](notebooks/04_Link_Conditions.ipynb) | Find the links and devices for which ASM is useful, and simulate another link |

## Package

| Module | Content |
|---|---|
| [parameters.py](src/qumimo_asm/parameters.py) | Parameters of the link, the modes, the CSI and the mode devices |
| [optics.py](src/qumimo_asm/optics.py), [link.py](src/qumimo_asm/link.py) | Laguerre–Gaussian modes, phase screens, propagation and the channel matrix |
| [ensemble.py](src/qumimo_asm/ensemble.py) | Channel matrices for many realizations |
| [photons.py](src/qumimo_asm/photons.py) | Joint probabilities of erasure flags and Bell states for interfering photons |
| [codes.py](src/qumimo_asm/codes.py) | The [[4,2,2]] code and the symmetric subspace strategy |
| [measures.py](src/qumimo_asm/measures.py) | Entanglement fidelity, Bell-state fidelity, non-outage probability and aggregate rate |
| [strategies.py](src/qumimo_asm/strategies.py) | ASM and the six other transmission strategies with imperfect CSI, and their rates for a photon budget |
| [general_maps.py](src/qumimo_asm/general_maps.py), [upper_bound](src/qumimo_asm/upper_bound) | General CPTP maps that are optimized for the entanglement fidelity, and an upper bound |
| [choi.py](src/qumimo_asm/choi.py), [fock.py](src/qumimo_asm/fock.py) | Choi operator of the end-to-end channel and an independent calculation in Fock space |
| [intervals.py](src/qumimo_asm/intervals.py), [tables.py](src/qumimo_asm/tables.py), [plotting.py](src/qumimo_asm/plotting.py) | Statistical uncertainty, tables and figures |

The [model page](docs/model.md) lists the symbols of the paper and their names in the code. The following example compares fixed modes with matched modes for a small channel matrix.

```python
import numpy as np

from qumimo_asm.choi import choi_operator, erasure_choi, product_choi
from qumimo_asm.measures import two_way_rate
from qumimo_asm.photons import pair_probabilities

h = np.array([[0.8, 0.3], [-0.2, 0.6]])  # channel matrix of two modes with crosstalk
u, s, vh = np.linalg.svd(h)
matched = u.conj().T @ h @ vh.conj().T

rate_fixed = two_way_rate(pair_probabilities(h))
rate_matched = two_way_rate(pair_probabilities(matched))
assert rate_fixed < rate_matched
np.testing.assert_allclose(rate_matched, np.sum(s**2))

# With matched modes, the channel is a product of erasure channels.
product = product_choi([erasure_choi(tau) for tau in s**2])
np.testing.assert_allclose(choi_operator(matched), product, atol=1e-12)
```

## Citation and license

Please cite the paper, S. Tariq and S. Chatzinotas, "Adaptive Spatial Multiplexing for Entanglement Distribution through Atmospheric Turbulence", and the version of the [software](CITATION.cff) that you used. Version 1.0.0 is archived on Zenodo, [doi:10.5281/zenodo.25653829](https://doi.org/10.5281/zenodo.25653829). The code is distributed under the [MIT license](LICENSE). Questions and bug reports are welcome as [GitHub issues](https://github.com/ShehbazTariq/QuMIMO-ASM/issues), see the [contribution guide](CONTRIBUTING.md).
