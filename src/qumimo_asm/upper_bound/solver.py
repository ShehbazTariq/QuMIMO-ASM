"""Interior-point method for the semidefinite relaxation of relaxation.py.

The linear equations are eliminated once, and y contains the remaining free variables. The
primal problem is to maximize c.y so that all matrices S = h + H y are positive semidefinite.
The dual problem is to minimize h.Z so that H^T Z = -c and all matrices Z are positive
semidefinite. Since h.Z - c.y = S.Z >= 0, the value of the dual problem is an upper bound.

Only c and a constant that is added to both values depend on the transmissivities. Therefore,
h and H are used again for all channel realizations. The method improves y, S and Z together
with Nesterov-Todd scaling and a predictor and a corrector step.
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from qumimo_asm.upper_bound.relaxation import Relaxation


@dataclass(frozen=True)
class Bound:
    """Result for one channel realization."""

    upper: float
    """Upper bound on the entanglement fidelity, i.e., the value of the dual problem. It holds up
    to a numerical error that is small if the residual is small."""
    primal: float
    """Value of the primal problem, which approaches the maximum of the relaxation. It is not the
    fidelity of an encoder and a decoder."""
    residual: float
    """Largest violation of the conditions of the primal and the dual problem. If it is not small,
    the method has not converged."""
    iterations: int


@dataclass(frozen=True)
class _Matrices:
    """All matrices S = h + H y of the same size."""

    size: int
    number: int
    slopes: np.ndarray
    """H with the axes matrix, row, column, variable."""
    offsets: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    factors: np.ndarray


def _transpose(matrices):
    return np.swapaxes(matrices, 1, 2)


def _symmetric(matrices):
    return (matrices + _transpose(matrices)) / 2


def _diagonal(values):
    return np.einsum("bi,ij->bij", values, np.eye(values.shape[1]))


def _cholesky(matrices):
    """Cholesky factors. Matrices that are singular within rounding are shifted slightly."""
    try:
        return np.linalg.cholesky(matrices)
    except np.linalg.LinAlgError:
        values = np.linalg.eigvalsh(matrices)
        shift = np.maximum(0, -values[:, 0]) + 1e-14 * abs(values[:, -1]) + 1e-300
        identity = np.eye(matrices.shape[1])
        return np.linalg.cholesky(matrices + 1.01 * shift[:, None, None] * identity)


class UpperBound:
    """Upper bound for m qubits and an encoder that sends two photons.

    kraus is the largest number of Kraus operators of the encoder. The value 2^m is sufficient
    for any encoder, since the entanglement fidelity is linear in the encoder and every extreme
    CPTP map with m input qubits has at most 2^m Kraus operators.

    groups contains the number of single-photon states of each group of modes with equal
    transmissivity. The default (2, 6) is the matched mode with the largest transmissivity and
    three modes with the second largest one, i.e., the two smallest transmissivities are
    increased. This cannot decrease the highest fidelity, because Bob can add loss. The result
    is therefore an upper bound for all four transmissivities.
    """

    def __init__(self, qubits: int = 2, kraus: int = 4, groups: tuple[int, ...] = (2, 6)):
        self.relaxation = relaxation = Relaxation(qubits, kraus, groups)
        equations = relaxation.equations.toarray()
        q, r, order = linalg.qr(equations.T, mode="full", pivoting=True)
        diagonal = abs(np.diag(r))
        rank = np.count_nonzero(diagonal > 1e-9 * diagonal[0])
        right_side = relaxation.right_side[order[:rank]]
        solution = linalg.solve_triangular(r[:rank, :rank].T, right_side, lower=True)
        self._particular, self._free = q[:, :rank] @ solution, q[:, rank:]
        if abs(equations @ self._particular - relaxation.right_side).max() > 1e-9:
            raise ValueError("The equations contradict each other.")
        self._matrices = self._by_size(relaxation)

    def _by_size(self, relaxation):
        starts, first = {}, 0
        for size in relaxation.sizes:
            starts.setdefault(size, []).append(first)
            first += size * (size + 1) // 2
        result = []
        for size, positions in sorted(starts.items()):
            columns, rows = np.tril_indices(size)
            length, number = len(rows), len(positions)
            selected = np.concatenate([np.arange(p, p + length) for p in positions])
            cones = relaxation.cones[selected]
            factors = np.where(rows == columns, 1.0, np.sqrt(2))
            slopes = np.zeros((number, size, size, self._free.shape[1]))
            offsets = np.zeros((number, size, size))
            for target, values in (
                (slopes, (cones @ self._free).reshape(number, length, -1) / factors[:, None]),
                (offsets, (cones @ self._particular).reshape(number, length) / factors),
            ):
                target[:, rows, columns] = target[:, columns, rows] = values
            result.append(_Matrices(size, number, slopes, offsets, rows, columns, factors))
        return result

    def solve(self, transmissivities, tolerance: float = 3e-6, iterations: int = 50) -> Bound:
        """Upper bound for one transmissivity of each group.

        For the default groups, these are the two largest transmissivities of the matched modes.
        The method stops if the residual is below the tolerance and the values of the primal and
        the dual problem differ by less than about three times the tolerance. Otherwise, it
        returns the result with the smallest error after the given number of iterations.
        """
        objective = self.relaxation.objective(transmissivities)
        c, constant = objective @ self._free, objective @ self._particular
        groups, free = self._matrices, len(c)
        dimension = sum(g.size * g.number for g in groups)
        y = np.zeros(free)
        primal = [np.tile(np.eye(g.size), (g.number, 1, 1)) for g in groups]
        dual = [0.1 * matrices for matrices in primal]
        best, best_error = None, np.inf
        for iteration in range(iterations):
            # Violations of the conditions S = h + H y (gaps) and H^T Z = -c (rest)
            gaps = [
                g.offsets + (g.slopes.reshape(-1, free) @ y).reshape(s.shape) - s
                for g, s in zip(groups, primal, strict=True)
            ]
            rest = -c - sum(
                g.slopes.reshape(-1, free).T @ z.ravel() for g, z in zip(groups, dual, strict=True)
            )
            mu = sum((s * z).sum() for s, z in zip(primal, dual, strict=True)) / dimension
            value = float(c @ y + constant)
            upper = sum((g.offsets * z).sum() for g, z in zip(groups, dual, strict=True))
            upper = float(upper + constant)
            residual = float(max(max(abs(gap).max() for gap in gaps), abs(rest).max()))
            if max(residual, abs(upper - value)) < best_error:
                best_error = max(residual, abs(upper - value))
                best = Bound(upper, value, residual, iteration)
            if residual < tolerance and dimension * mu < 3 * tolerance:
                break
            try:
                y, primal, dual = self._step(y, primal, dual, gaps, rest, mu, dimension)
            except np.linalg.LinAlgError:  # rounding errors close to the solution
                break
        return best

    def _step(self, y, primal, dual, gaps, rest, mu, dimension):
        """One predictor and corrector step.

        The Nesterov-Todd scaling transforms S and Z into the same diagonal matrix. Its elements
        (eigenvalues) are the square roots of the eigenvalues of S Z. The changes of y, S and Z
        follow from linear equations with the matrix normal. The predictor step aims at S Z = 0.
        Its result determines by how much the corrector step reduces mu, the mean eigenvalue of
        S Z.
        """
        groups, free = self._matrices, len(y)
        scalings, inverses, eigenvalues, slopes = [], [], [], []
        normal = np.zeros((free, free), order="F")
        for g, s, z in zip(groups, primal, dual, strict=True):
            lower = _cholesky(s)
            _, values, right = np.linalg.svd(_transpose(_cholesky(z)) @ lower)
            inverse = np.sqrt(values)[:, :, None] * (right @ np.linalg.inv(lower))
            scaled = np.empty((g.number, len(g.rows), free))
            for index in range(g.number):
                matrix = np.ascontiguousarray(inverse[index])
                part = matrix @ g.slopes[index].reshape(g.size, -1)
                part = part.reshape(g.size, g.size, free).transpose(1, 0, 2)
                part = matrix @ np.ascontiguousarray(part).reshape(g.size, -1)
                part = part.reshape(g.size, g.size, free)
                scaled[index] = part[g.rows, g.columns] * g.factors[:, None]
            scaled = scaled.reshape(-1, free)
            normal = linalg.blas.dsyrk(1.0, scaled.T, beta=1.0, c=normal, overwrite_c=1, lower=0)
            scalings.append(lower @ _transpose(right) / np.sqrt(values)[:, None])
            inverses.append(inverse)
            eigenvalues.append(values)
            slopes.append(scaled)
        normal[np.diag_indices(free)] += 1e-13 * np.trace(normal) / free
        factor = linalg.cho_factor(normal, lower=False, check_finite=False)
        gaps = [
            _symmetric(inverse @ gap @ _transpose(inverse))
            for inverse, gap in zip(inverses, gaps, strict=True)
        ]

        def direction(targets):
            """Changes of y, S and Z that remove the violations.

            The scaled changes of S (first) and Z (second) add up to the targets.
            """
            right_side = -rest
            for g, slope, target, gap in zip(groups, slopes, targets, gaps, strict=True):
                values = (target - gap)[:, g.rows, g.columns] * g.factors
                right_side = right_side + slope.T @ values.ravel()
            change = linalg.cho_solve(factor, right_side, check_finite=False)
            first, second = [], []
            for g, slope, target, gap in zip(groups, slopes, targets, gaps, strict=True):
                matrices = np.zeros_like(target)
                values = (slope @ change).reshape(g.number, -1) / g.factors
                matrices[:, g.rows, g.columns] = matrices[:, g.columns, g.rows] = values
                first.append(matrices + gap)
                second.append(target - first[-1])
            return change, first, second

        def longest(changes):
            """Longest step up to one for which the matrices stay positive semidefinite."""
            length = 1.0
            for values, change in zip(eigenvalues, changes, strict=True):
                root = 1 / np.sqrt(values)
                scaled = root[:, :, None] * _symmetric(change) * root[:, None]
                smallest = np.linalg.eigvalsh(scaled)[:, 0].min()
                if smallest < 0:
                    length = min(length, -1 / smallest)
            return length

        _, first, second = direction([-_diagonal(values) for values in eigenvalues])
        a, b = min(1, longest(first)), min(1, longest(second))
        expected = sum(
            ((_diagonal(v) + a * s) * (_diagonal(v) + b * z)).sum()
            for v, s, z in zip(eigenvalues, first, second, strict=True)
        )
        center = min(1, max(expected / dimension / mu, 0)) ** 3 * mu
        targets = []
        for v, s, z in zip(eigenvalues, first, second, strict=True):
            right_side = _diagonal(center - v * v) - _symmetric(s @ z)
            targets.append(2 * right_side / (v[:, :, None] + v[:, None]))
        change, first, second = direction(targets)
        margin = 0.9 if mu > 1e-3 else 0.97
        a, b = min(1, margin * longest(first)), min(1, margin * longest(second))
        primal = [
            _symmetric(s + a * (scaling @ d @ _transpose(scaling)))
            for s, scaling, d in zip(primal, scalings, first, strict=True)
        ]
        dual = [
            _symmetric(z + b * (_transpose(inverse) @ d @ inverse))
            for z, inverse, d in zip(dual, inverses, second, strict=True)
        ]
        return y + a * change, primal, dual
