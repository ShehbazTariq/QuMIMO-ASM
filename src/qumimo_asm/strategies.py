"""Transmission strategies of Table 1 for a set of channel realizations.

Channel matrices have the axes realization, time (Alice's CSI, Bob's CSI,
photons), receive mode and transmit mode. Every strategy is described by its
end-to-end channel matrices, which contain the transformations at both stations.
Output mode k then belongs to photon k. A single photon is accepted in each of
Bob's modes, so that its matrix has one element, the square root of its
transmissivity.

The general CPTP maps in the last row of the table are optimized in
qumimo_asm.general_maps.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from qumimo_asm.codes import (
    code_one_way_rate,
    code_two_way_rate,
    logical_probabilities,
    symmetric_arrivals,
    symmetric_one_way_rate,
    symmetric_two_way_rate,
)
from qumimo_asm.intervals import relative_gain
from qumimo_asm.link import CSI_RX, CSI_TX, PHOTONS
from qumimo_asm.measures import (
    entanglement_fidelity,
    one_way_rate,
    pair_statistics,
    two_way_rate,
)
from qumimo_asm.parameters import Parameters
from qumimo_asm.photons import dagger, pair_probabilities

STRATEGIES = ("siso", "fixed", "code", "symmetric", "tx", "rx", "asm")
NAMES = {
    "siso": "SISO",
    "fixed": "Fixed modes",
    "code": "[[4,2,2]] code",
    "symmetric": "Symmetric subspace",
    "tx": "Tx precoding",
    "rx": "Rx combining",
    "asm": "ASM",
    "general": "General CPTP maps",
}
OTHER_STRATEGIES = STRATEGIES[:-1]

MODE_SETS = {n: np.array(list(combinations(range(4), n))) for n in range(1, 5)}
"""Sets of n of the four LG modes."""

THRESHOLDS = np.arange(101) / 100
"""Values of the threshold tau_min that are compared."""


# Matrices


def closest_isometry(matrix: np.ndarray) -> np.ndarray:
    """Matrix with orthonormal columns (or rows) that is closest to the given matrix."""
    left, _, right = np.linalg.svd(matrix, full_matrices=False)
    return left @ right


_FIXED_VECTORS = np.exp(1j * np.arange(16).reshape(4, 4) ** 2)
"""Arbitrary vectors for the output modes that are not in use."""


def complete(isometry: np.ndarray) -> np.ndarray:
    """Unitary matrix whose first columns are the columns of the isometry.

    The other columns are not unique. They are derived from fixed vectors, so that
    rounding errors do not change to which modes the random crosstalk belongs.
    """
    rows, columns = isometry.shape[-2:]
    if rows == columns:
        return isometry
    rest = _FIXED_VECTORS[:, columns:]
    rest = rest - isometry @ (dagger(isometry) @ rest)
    return np.concatenate([isometry, closest_isometry(rest)], axis=-1)


def device_crosstalk(rng: np.random.Generator, power_db: float, modes: int = 4) -> np.ndarray:
    """Random unitary matrix close to the identity that couples the given power between two modes."""
    real, imaginary = rng.standard_normal((2, modes, modes))
    generator = real + 1j * imaginary
    values, vectors = np.linalg.eigh((generator + dagger(generator)) / 2)
    return vectors * np.exp(1j * 10 ** (power_db / 20) * values) @ dagger(vectors)


class Devices:
    """Pilot phase errors and crosstalk of the mode devices for each channel realization.

    The crosstalk of a device changes with every new setting of the device.
    The new pilots of ASM pass Alice's device in the same setting as the
    photons, so that Bob's estimate includes its crosstalk. Results are
    averaged over several draws of Bob's device during the estimation. All
    random numbers follow from the seed of the realization.
    """

    PHASES, TX_PHOTONS, RX_PHOTONS, TX_PILOTS, RX_PILOTS = 31, 32, 33, 34, 35

    def __init__(self, seeds, parameters: Parameters = Parameters(), draws: int = 4):
        def unitary(*key):
            rng = np.random.default_rng(key)
            return device_crosstalk(rng, parameters.crosstalk_db)

        seeds = [int(seed) for seed in seeds]
        phases = [
            np.random.default_rng([seed, self.PHASES]).standard_normal((3, 15)) for seed in seeds
        ]
        self.phases = np.exp(1j * parameters.phase_error_rad * np.array(phases)[..., :4])
        """Pilot phases of the estimates at the times CSI_TX (0) and CSI_RX (1) and of the
        new pilots of ASM (2)."""
        self.tx_pilots = np.array([unitary(seed, self.TX_PILOTS, 4) for seed in seeds])
        self.tx_photons = np.array([unitary(seed, self.TX_PHOTONS, 4) for seed in seeds])
        self.rx_photons = np.array([unitary(seed, self.RX_PHOTONS, 4) for seed in seeds])
        self.rx_pilots = np.array(
            [
                [unitary(seed, self.RX_PILOTS, 4, *([draw] if draw else [])) for seed in seeds]
                for draw in range(draws)
            ]
        )
        self.transmission = 10 ** (-parameters.device_loss_db / 20)
        """Amplitude transmission of one device."""


# Strategies with CSI


@dataclass(frozen=True)
class Transmission:
    """n photons of a strategy with CSI in the modes with the highest predicted rate."""

    predicted: np.ndarray
    """Rate that the stations predict from their estimates, for each realization."""
    matrices: np.ndarray
    """End-to-end channel matrices with the axes draw, realization, output mode, photon."""


def _collected(field: np.ndarray) -> np.ndarray:
    """Amplitude (as 1 by 1 matrix) of a photon that Bob accepts in any of his modes."""
    return np.sqrt(np.sum(abs(field) ** 2, axis=-2, keepdims=True))


def _select(matrices: np.ndarray, sets: np.ndarray, axis: int) -> np.ndarray:
    """Different columns (axis -1) or rows (axis -2) for each realization."""
    index = sets[..., None, :] if axis == -1 else sets[..., :, None]
    return np.take_along_axis(matrices, index, axis=axis)


class AdaptiveLink:
    """End-to-end channel matrices of Tx precoding, Rx combining and ASM.

    If Bob has more than four receive modes, his transformation maps the light
    of the estimated transmit modes to four outputs. Tx precoding, for which he
    receives in his LG modes, is defined for four receive modes only.
    """

    def __init__(self, matrices, devices: Devices, rate=two_way_rate):
        matrices = np.asarray(matrices, dtype=complex)
        self.csi_tx = matrices[:, CSI_TX]
        self.csi_rx = matrices[:, CSI_RX]
        self.photons = matrices[:, PHOTONS]
        self.devices = devices
        self.rate = rate

    def transmission(self, strategy: str, n: int) -> Transmission:
        """n photons with Tx precoding ("tx"), Rx combining ("rx") or ASM ("asm")."""
        method = {"tx": self.tx_precoding, "rx": self.rx_combining, "asm": self.asm}[strategy]
        return method(n)

    def _predict(self, matrices):
        """Rate that follows from the expected end-to-end matrices."""
        return self.rate(pair_probabilities(matrices))

    def _best_set(self, expected, sets):
        """Highest predicted rate and the corresponding set of modes for each realization."""
        predicted = self._predict(expected)
        best = predicted.argmax(axis=-1)
        return np.take_along_axis(predicted, best[:, None], axis=-1)[:, 0], sets[best]

    def _transformation(self, estimate, station):
        """Unitary matrix for the modes at one station ("tx" or "rx").

        Its first columns form the isometry that is closest to the estimate, whose
        columns belong to the photons.
        """
        return complete(closest_isometry(estimate))

    def _receive(self, estimate, channel):
        """Bob applies the inverse of the transformation that follows from his estimate.

        The columns of both matrices belong to the photons. The crosstalk of the
        device mixes Bob's four outputs, of which one is used for each photon.
        """
        devices, n = self.devices, channel.shape[-1]
        if estimate.shape[-2] > 4:
            raise ValueError("Reduce the receive modes to four outputs first.")
        transformation = self._transformation(devices.rx_pilots @ estimate, "rx")
        transformation = transformation @ devices.rx_photons
        return dagger(transformation[..., :n]) @ channel

    @staticmethod
    def _four_outputs(estimate, channel):
        """Map the receive modes to the four modes that contain the light of the estimated modes."""
        if estimate.shape[-2] == 4:
            return estimate, channel
        modes = np.linalg.svd(estimate, full_matrices=False)[0]
        return dagger(modes) @ estimate, dagger(modes) @ channel

    def rx_combining(self, n: int) -> Transmission:
        """Alice uses n of her LG modes, and Bob compensates for the crosstalk."""
        d, loss = self.devices, self.devices.transmission
        old_estimate = loss * self.csi_tx * d.phases[:, 0, None, :]
        sets = np.moveaxis(old_estimate[..., MODE_SETS[n]], -2, 1)
        expected = _collected(sets) if n == 1 else dagger(closest_isometry(sets)) @ sets
        predicted, modes = self._best_set(expected, MODE_SETS[n])
        channel = loss * self.photons
        if n == 1:
            return Transmission(predicted, _collected(_select(channel, modes, -1))[None])
        estimate = loss * self.csi_rx * d.phases[:, 1, None, :]
        estimate, channel = self._four_outputs(estimate, channel)
        matrices = self._receive(_select(estimate, modes, -1), _select(channel, modes, -1))
        return Transmission(predicted, matrices)

    def tx_precoding(self, n: int) -> Transmission:
        """Bob uses n of his LG modes, and Alice compensates for the crosstalk in advance."""
        d, loss = self.devices, self.devices.transmission
        if self.photons.shape[-2] != 4:
            raise ValueError("Tx precoding is defined for four receive modes.")
        estimate = loss * (self.csi_tx @ d.tx_pilots) * d.phases[:, 0, None, :]
        channel = loss * self.photons
        if n == 1:
            # Alice sends the photon in the strongest matched mode, and Bob accepts it in any mode.
            _, values, right = np.linalg.svd(estimate)
            beam = (dagger(right) @ d.tx_photons)[..., :1]
            predicted = self._predict(values[:, :1, None])
            return Transmission(predicted, _collected(channel @ beam)[None])
        sets = estimate[:, MODE_SETS[n], :]
        predicted, modes = self._best_set(sets @ dagger(closest_isometry(sets)), MODE_SETS[n])
        transformation = self._transformation(dagger(_select(estimate, modes, -2)), "tx")
        transformation = transformation @ d.tx_photons
        matrices = _select(channel, modes, -2) @ transformation[..., :n]
        return Transmission(predicted, matrices[None])

    def asm(self, n: int) -> Transmission:
        """The photons occupy the n strongest matched modes, and both stations transform the modes."""
        d, loss = self.devices, self.devices.transmission**2
        estimate = loss * (self.csi_tx @ d.tx_pilots) * d.phases[:, 0, None, :]
        _, values, right = np.linalg.svd(estimate, full_matrices=False)
        # Each matched mode is an independent erasure channel with the transmissivity tau_k.
        predicted = self._predict(values[:, :n, None, None]).sum(axis=-1)
        transformation = dagger(right) @ d.tx_photons
        channel = loss * self.photons @ transformation
        if n == 1:
            return Transmission(predicted, _collected(channel[..., :1])[None])
        new_estimate = loss * (self.csi_rx @ transformation) * d.phases[:, 2, None, :]
        new_estimate, channel = self._four_outputs(new_estimate, channel)
        return Transmission(predicted, self._receive(new_estimate[..., :n], channel[..., :n]))


# Rates


@dataclass(frozen=True)
class Performance:
    """Rate and number of photons of a strategy in each channel realization."""

    rate: np.ndarray
    photons: np.ndarray
    threshold: float | None = None
    """tau_min with the highest mean rate, for strategies with CSI."""
    modes: tuple[int, ...] | None = None
    """LG modes in use, for strategies without CSI."""

    @property
    def mean(self) -> float:
        return float(self.rate.mean())


def select_photons(predicted: np.ndarray, threshold: float) -> np.ndarray:
    """Number of photons that maximizes the predicted rate if each photon costs tau_min ebits.

    The first axis of predicted contains n = 1, 2, 3, 4 photons.
    """
    cost = threshold * np.arange(1, len(predicted) + 1)[:, None]
    return (predicted - cost).argmax(axis=0) + 1


def highest_rate(options: list[Performance]) -> Performance:
    """Setting with the highest mean rate, and the first one if several are equal."""
    best = options[0]
    for option in options[1:]:
        if option.mean > best.mean + 1e-12:
            best = option
    return best


def rate_for_budget(rates, photons, budgets) -> np.ndarray:
    """Highest mean rate for each photon budget.

    A photon budget is an upper limit on the mean number of photons per channel
    use. rates and photons contain the mean values of all settings of one
    strategy. The stations can alternate between two settings, or between a
    setting and channel uses without photons, independently of the channel
    realization. The result is therefore the upper concave envelope of the
    settings and of the point without photons.
    """
    rates, photons = np.asarray(rates, dtype=float), np.asarray(photons, dtype=float)
    x, y = [0.0], [0.0]
    for index in np.lexsort((-rates, photons)):
        if rates[index] <= y[-1] + 1e-12:
            continue  # more photons without a higher rate
        while len(x) > 1 and (rates[index] - y[-1]) * (x[-1] - x[-2]) >= (y[-1] - y[-2]) * (
            photons[index] - x[-1]
        ):
            x.pop()
            y.pop()
        x.append(photons[index])
        y.append(rates[index])
    return np.interp(budgets, x, y)


def gain(performance: dict[str, Performance]) -> tuple[str, tuple[float, float, float]]:
    """Best strategy besides ASM, and the gain G of ASM over it in percent with its interval."""
    others = [strategy for strategy in performance if strategy != "asm"]
    best = max(others, key=lambda strategy: performance[strategy].mean)
    return best, relative_gain(performance["asm"].rate, performance[best].rate)


class Comparison:
    """Rates of all strategies for the same channel realizations.

    siso contains the transmissivities of the SISO beam. The strategies without
    a transformation (SISO, fixed modes, code and symmetric subspace) are not
    affected by the devices. With one_way=True, Bob cannot report the erasures.
    """

    def __init__(self, matrices, siso, devices: Devices, *, one_way: bool = False):
        self.matrices = np.asarray(matrices, dtype=complex)
        self.siso_transmissivity = np.minimum(siso, 1)
        self.one_way = one_way
        self.rate = one_way_rate if one_way else two_way_rate
        self.adaptive = AdaptiveLink(self.matrices, devices, self.rate)
        self._candidates = {}

    def candidates(self, strategy: str) -> tuple[np.ndarray, np.ndarray]:
        """Predicted and achieved rates of a strategy with CSI with the axes n - 1, realization."""
        if strategy not in self._candidates:
            predicted, achieved = [], []
            for n in range(1, 5):
                transmission = self.adaptive.transmission(strategy, n)
                predicted.append(transmission.predicted)
                rates = self.rate(pair_probabilities(transmission.matrices))
                achieved.append(rates.mean(axis=0))
            self._candidates[strategy] = np.array(predicted), np.array(achieved)
        return self._candidates[strategy]

    def settings(self, strategy: str) -> list[Performance]:
        """Performance of a strategy for all values of the parameters that it can choose.

        With CSI, these are the thresholds tau_min, followed by a fixed number of
        1, 2, 3 or 4 photons. Without CSI, they are the sets of LG modes.
        """
        ones = np.ones(len(self.matrices))
        channel = self.matrices[:, PHOTONS]
        if strategy == "siso":
            t = self.siso_transmissivity
            return [Performance(np.maximum(0, 2 * t - 1) if self.one_way else t, ones)]
        if strategy == "code":
            code_rate = code_one_way_rate if self.one_way else code_two_way_rate
            return [Performance(code_rate(pair_probabilities(channel[:, :4])), 4 * ones)]
        if strategy in ("fixed", "symmetric"):
            symmetric = symmetric_one_way_rate if self.one_way else symmetric_two_way_rate
            result = []
            for n, sets in MODE_SETS.items():
                for modes in sets:
                    if n == 1 or strategy == "symmetric":
                        # Bob counts the photons in all his modes together.
                        rate = symmetric(symmetric_arrivals(channel[..., modes]))
                    else:
                        rate = self.rate(pair_probabilities(channel[:, modes[:, None], modes]))
                    result.append(Performance(rate, n * ones, modes=tuple(map(int, modes))))
            return result
        predicted, achieved = self.candidates(strategy)
        result = []
        for threshold in THRESHOLDS:
            n = select_photons(predicted, threshold)
            rate = np.take_along_axis(achieved, n[None] - 1, axis=0)[0]
            result.append(Performance(rate, n.astype(float), float(threshold)))
        return result + [Performance(rate, n * ones) for n, rate in enumerate(achieved, start=1)]

    def performance(self, strategy: str) -> Performance:
        """Performance for the setting with the highest mean rate."""
        return highest_rate(self.settings(strategy))

    def all(self, strategies=STRATEGIES) -> dict[str, Performance]:
        return {strategy: self.performance(strategy) for strategy in strategies}

    def delivered_pairs(self, strategy: str, photons: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Bell pairs that a strategy delivers with a fixed number of photons.

        Returns, for each realization and each pair, the probability that Bob
        does not flag the pair, and the probability that he keeps it in the state
        Phi+. Bob's device has its first random crosstalk during the estimation.
        """
        if strategy == "code":
            p = logical_probabilities(self.matrices[:, PHOTONS, :4])
            kept = np.repeat(p.sum(axis=(-2, -1))[:, None], 2, axis=1)
            return kept, np.stack([p[:, 0].sum(axis=-1), p[..., 0].sum(axis=-1)], axis=1)
        if strategy == "fixed":
            matrices = self.matrices[:, PHOTONS, :photons, :photons]
        else:
            matrices = self.adaptive.transmission(strategy, photons).matrices[0]
        return pair_statistics(pair_probabilities(matrices))

    def entanglement_fidelity(self, strategy: str) -> np.ndarray:
        """Entanglement fidelity F_e of two Bell pairs for each realization.

        The [[4,2,2]] code sends four photons, and the other strategies send one
        photon per pair. The fixed modes are the two LG modes with the highest
        mean fidelity. The strategies with CSI use the modes with the highest
        predicted rate.
        """
        channel = self.matrices[:, PHOTONS, :4]
        if strategy == "code":
            return entanglement_fidelity({(0, 1): logical_probabilities(channel)})
        if strategy == "fixed":
            options = [channel[:, modes[:, None], modes] for modes in MODE_SETS[2]]
            values = [entanglement_fidelity(pair_probabilities(h)) for h in options]
            return max(values, key=np.mean)
        matrices = self.adaptive.transmission(strategy, 2).matrices
        return entanglement_fidelity(pair_probabilities(matrices)).mean(axis=0)
