"""Semidefinite relaxation for the best encoder with two photons and the best decoder.

The entanglement fidelity is linear in the Choi operator E of the encoder and in
the Choi operators D_0, D_1 and D_2 of the decoder for zero, one and two received
photons. The relaxation replaces their products by operators for which only necessary
conditions are required (Berta, Borderi, Fawzi and Scholz, Math. Program. 194, 781,
2022; Leung and Matthews, IEEE Trans. Inf. Theory 61, 4486, 2015):

    E x D_s          for s = 0, 1, 2
    E x E x D_s      for s = 0, 1, 2
    E x D_1 x D_1

Here, x denotes the tensor product. The entanglement fidelity stays the same for the
following changes of the encoder and the decoder:

- A unitary matrix transforms Alice's qubits, and its inverse transforms Bob's qubits.
- A unitary matrix transforms the transmitted photons in a group of modes with equal
  transmissivity, and its inverse transforms the received photons.
- Both maps are replaced by their complex conjugates.

All operators are averages over these changes, so that real numbers are sufficient. An
operator on qubits and photons is stored as a vector with the index [entry of the qubit
part, entry of the photon part], see qubit_operators.py and photon_operators.py.
"""

from dataclasses import dataclass
from functools import cache
from itertools import product
from math import prod

import numpy as np
from scipy import sparse

from qumimo_asm.upper_bound import photon_operators
from qumimo_asm.upper_bound.qubit_operators import QubitOperators

PHOTONS = 2
"""Number of photons that the encoder sends."""
MAX_VARIABLES = 60_000
"""Number of columns of the sparse matrices until all variables are known."""
ROUNDING = 1e-11

PLAIN, DUAL = False, True


# Photons in all groups of modes


@dataclass(frozen=True)
class Block:
    """One matrix of a symmetric operator, for one irreducible part of each group of modes."""

    offset: int
    size: int
    rows: dict
    """Position of each row. Its label contains (photons in each factor, copy) for each group."""

    @property
    def entries(self) -> np.ndarray:
        """Positions of the matrix elements in the vector of all entries."""
        return self.offset + np.arange(self.size**2).reshape(self.size, self.size)


@cache
def _distributions(photons: int, groups: int) -> list[tuple[int, ...]]:
    """All ways to distribute photons over the groups of modes."""
    return [n for n in product(range(photons + 1), repeat=groups) if sum(n) == photons]


@cache
def photon_blocks(photons, dual, groups) -> tuple[dict[tuple, Block], int]:
    """Blocks of symmetric operators on several factors, and their number of entries.

    photons contains the number of photons in each factor. groups contains the number of
    single-photon states of each group of modes. The keys are the highest weights.
    """
    rows = {}
    for distributions in product(*(_distributions(n, len(groups)) for n in photons)):
        options = []
        for group, d in enumerate(groups):
            numbers = tuple(distribution[group] for distribution in distributions)
            parts = photon_operators.highest_weight_vectors(numbers, dual, d)
            options.append(
                [(weight, (numbers, i)) for weight, v in parts.items() for i in range(len(v))]
            )
        for choice in product(*options):
            weights, label = zip(*choice, strict=True)
            rows.setdefault(weights, []).append(label)
    blocks, offset = {}, 0
    for weights, labels in rows.items():
        blocks[weights] = Block(offset, len(labels), {label: i for i, label in enumerate(labels)})
        offset += len(labels) ** 2
    return blocks, offset


@cache
def photon_map(kind, arguments, photons, dual, groups):
    """Matrix of a partial transposition, a partial trace or a product with the identity.

    kind and arguments are those of photon_operators.MAPS. The other results are the
    photon numbers and the dual factors after the map.
    """
    if kind == "transpose":
        (factors,) = arguments
        new_photons = photons
        new_dual = tuple(is_dual != (f in factors) for f, is_dual in enumerate(dual))
        choices = [(arguments,) * len(groups)]
    elif kind == "trace":
        (factor,) = arguments
        new_photons = photons[:factor] + photons[factor + 1 :]
        new_dual = dual[:factor] + dual[factor + 1 :]
        choices = [(arguments,) * len(groups)]
    else:
        position, number, is_dual = arguments
        new_photons = (*photons[:position], number, *photons[position:])
        new_dual = (*dual[:position], is_dual, *dual[position:])
        # The identity on all photons is a sum over their distributions.
        choices = [
            tuple((position, n, is_dual) for n in distribution)
            for distribution in _distributions(number, len(groups))
        ]
    blocks, length = photon_blocks(photons, dual, groups)
    new_blocks, new_length = photon_blocks(new_photons, new_dual, groups)
    rows, columns, values = [], [], []
    for weights, block in blocks.items():
        for (left, a), (right, b), choice in product(
            block.rows.items(), block.rows.items(), choices
        ):
            images = [
                photon_operators.image(
                    kind,
                    choice[k],
                    left[k][0],
                    right[k][0],
                    dual,
                    d,
                    weights[k],
                    left[k][1],
                    right[k][1],
                )
                for k, d in enumerate(groups)
            ]
            for terms in product(*images):
                target = new_blocks[tuple(term[4] for term in terms)]
                row = target.rows[tuple((term[0], term[1]) for term in terms)]
                column = target.rows[tuple((term[2], term[3]) for term in terms)]
                rows.append(target.offset + row * target.size + column)
                columns.append(block.offset + a * block.size + b)
                values.append(prod(term[5] for term in terms))
    matrix = sparse.csr_matrix((values, (rows, columns)), shape=(new_length, length))
    return _without_rounding_errors(matrix), new_photons, new_dual


@cache
def photon_exchange(photons, dual, groups, first, second) -> dict:
    """Matrix of the exchange of two factors for each block."""
    result = {}
    for weights, block in photon_blocks(photons, dual, groups)[0].items():
        matrix = np.zeros((block.size, block.size))
        for label, column in block.rows.items():
            options = []
            for k, d in enumerate(groups):
                numbers, i = label[k]
                exchanged, matrices = photon_operators.exchange(numbers, dual, first, second, d)
                options.append(
                    [((exchanged, j), value) for j, value in enumerate(matrices[weights[k]][:, i])]
                )
            for choice in product(*options):
                labels, values = zip(*choice, strict=True)
                matrix[block.rows[labels], column] += prod(values)
        result[weights] = matrix
    return result


def _without_rounding_errors(matrix):
    matrix.data[abs(matrix.data) < ROUNDING] = 0
    matrix.eliminate_zeros()
    return matrix


def _identity_entries(photons, dual, groups) -> np.ndarray:
    """Entries of the identity on the photons."""
    blocks, length = photon_blocks(photons, dual, groups)
    result = np.zeros(length)
    for block in blocks.values():
        result[np.diag(block.entries)] = 1
    return result


# Relaxation


class Relaxation:
    """Variables, linear equations and positive semidefinite matrices of the relaxation.

    qubits is the number m of qubits. The encoder has at most the given number of Kraus
    operators. groups contains the number of single-photon states in each group of
    modes with equal transmissivity, i.e., two for each spatial mode.

    All expressions are sparse matrices that act on the vector of the variables. A
    positive semidefinite matrix is given by its upper triangle, whose off-diagonal
    elements are multiplied by sqrt(2).
    """

    def __init__(self, qubits: int = 2, kraus: int = 4, groups: tuple[int, ...] = (2, 6)):
        self.states, self.kraus, self.groups = 2**qubits, kraus, tuple(groups)
        self.qubits = QubitOperators(self.states)
        self.variables = 0
        self._equations, self._right_sides = [], []
        self._cones, self.sizes = [], []
        self._bell, self._rest = {}, {}
        self._products_of_two_maps()
        for received in range(PHOTONS + 1):
            self._products_with_two_encoders(received)
        self._products_with_two_decoders()

        def used(matrices):
            stacked = sparse.vstack(matrices).tocsc()[:, : self.variables]
            return _without_rounding_errors(stacked).tocsr()

        self.equations, self.right_side = used(self._equations), np.concatenate(self._right_sides)
        self.cones = used(self._cones)
        self._terms = self._fidelity_terms()

    # Variables and conditions

    def _add_variables(self, number):
        first = self.variables
        self.variables += number
        if self.variables > MAX_VARIABLES:
            raise ValueError("The relaxation has too many variables.")
        return np.arange(first, self.variables)

    @staticmethod
    def _triangle(size):
        """Upper triangle of a symmetric matrix, column by column, and the factors 1 or sqrt(2)."""
        columns, rows = np.tril_indices(size)
        return rows, columns, np.where(rows == columns, 1.0, np.sqrt(2))

    def _positive_operator(self, blocks, length):
        """New operator with positive semidefinite blocks.

        blocks contains the positions of the matrix elements of each block, and either None or
        a symmetric matrix with the eigenvalues +1 and -1. In the latter case, the block is
        restricted to the eigenvalue +1.
        """
        rows, columns, values = [], [], []
        for entries, symmetry in blocks:
            basis = np.eye(len(entries)) if symmetry is None else _positive_space(symmetry)
            size = basis.shape[1]
            if size == 0:
                continue
            first, second, factors = self._triangle(size)
            variables = self._add_variables(len(first))
            for variable, i, j in zip(variables, first, second, strict=True):
                element = np.outer(basis[:, i], basis[:, j])
                if i != j:
                    element = element + element.T
                a, b = np.nonzero(abs(element) > 1e-12)
                rows.append(entries[a, b])
                columns.append(np.full(len(a), variable))
                values.append(element[a, b])
            position = np.arange(len(first)), variables
            shape = len(first), MAX_VARIABLES
            self._cones.append(sparse.csr_matrix((factors, position), shape=shape))
            self.sizes.append(size)
        position = np.concatenate(rows), np.concatenate(columns)
        return sparse.csr_matrix((np.concatenate(values), position), shape=(length, MAX_VARIABLES))

    def _require_equal(self, expression, value):
        """Linear equations. Zero rows and multiples of other rows are omitted."""
        expression = _without_rounding_errors(sparse.csr_matrix(expression))
        expression.sort_indices()
        value = np.broadcast_to(np.asarray(value, dtype=float), expression.shape[:1])
        known, chosen = set(), []
        for row in range(expression.shape[0]):
            part = slice(expression.indptr[row], expression.indptr[row + 1])
            coefficients = expression.data[part]
            if len(coefficients) == 0:
                if abs(value[row]) > ROUNDING:
                    raise ValueError("The equations contradict each other.")
                continue
            ratios = np.round(coefficients / coefficients[0], 9)
            key = expression.indices[part].tobytes(), ratios.tobytes()
            if key not in known:
                known.add(key)
                chosen.append(row)
        self._equations.append(expression[chosen])
        self._right_sides.append(value[chosen])

    def _require_positive(self, expression, entries, basis=None):
        """Positive semidefinite block of an operator, projected onto the columns of basis."""
        basis = np.eye(len(entries)) if basis is None else basis
        size = basis.shape[1]
        if size == 0:
            return
        first, second, factors = self._triangle(size)
        weights = np.einsum("t,at,bt->tab", factors, basis[:, first], basis[:, second])
        weights = (weights + weights.transpose(0, 2, 1)) / 2
        element, a, b = np.nonzero(abs(weights) > 1e-12)
        shape = len(first), expression.shape[0]
        selection = sparse.csr_matrix((weights[element, a, b], (element, entries[a, b])), shape)
        matrix = _without_rounding_errors(sparse.csr_matrix(selection @ expression))
        if matrix.nnz:
            self._cones.append(matrix)
            self.sizes.append(size)

    # Operators on qubits and photons

    def _photon_map(self, kind, arguments, photons, dual):
        return photon_map(kind, arguments, photons, dual, self.groups)

    def _joint_blocks(self, qubit_dual, photons, dual):
        """Blocks of an operator on qubits and photons: part of the qubits, weights, positions."""
        blocks, length = photon_blocks(photons, dual, self.groups)
        position = {entry: i for i, entry in enumerate(self.qubits.entries(qubit_dual))}
        for part, vectors in self.qubits.vectors[qubit_dual].items():
            copies = range(vectors.shape[2])
            for weights, block in blocks.items():
                rows = [
                    [position[part, i, j] * length + block.entries for j in copies] for i in copies
                ]
                yield part, weights, np.block(rows)

    def _products_of_two_maps(self):
        """Averages of E x D_s, which determine the entanglement fidelity.

        They have the form Phi x P_s + (1 - Phi) x Q_s, where Phi is the projector onto the
        maximally entangled state of Alice's input and Bob's output. The variables bell and
        rest contain the operators P_s and Q_s on the photons, and size is the number K of
        states of the qubits.
        """
        size = self.states
        blocks, length = photon_blocks((PHOTONS,), (DUAL,), self.groups)
        # Mean state of the transmitted photons, which has the trace one
        position = np.arange(length), self._add_variables(length)
        state = sparse.csr_matrix((np.ones(length), position), shape=(length, MAX_VARIABLES))
        trace = np.zeros(length)
        for weights, block in blocks.items():
            trace[np.diag(block.entries)] = prod(map(photon_operators.dimension, weights))
        for received in range(PHOTONS + 1):
            factors = (PHOTONS, received), (DUAL, PLAIN)
            blocks, length = photon_blocks(*factors, self.groups)
            bell = self._positive_operator([(b.entries, None) for b in blocks.values()], length)
            # The trace over Bob's output gives E and the identity on the received photons, i.e.,
            # P_s / K + (K - 1 / K) Q_s = state x 1.
            identity = self._photon_map("extend", (1, received, PLAIN), (PHOTONS,), (DUAL,))[0]
            rest = (identity @ state - bell / size) / (size - 1 / size)
            for block in blocks.values():
                self._require_positive(rest, block.entries)
            # Positive partial transpose with respect to Bob: Phi becomes the exchange of the two
            # qubit factors, divided by K. It has the eigenvalue 1 / K for symmetric states and
            # -1 / K for antisymmetric states.
            transposition, *transposed = self._photon_map("transpose", ((1,),), *factors)
            symmetric = transposition @ (bell / size + (1 - 1 / size) * rest)
            antisymmetric = transposition @ ((1 + 1 / size) * rest - bell / size)
            for operator in (symmetric, antisymmetric):
                for block in photon_blocks(*transposed, self.groups)[0].values():
                    self._require_positive(operator, block.entries)
            # The trace over the transmitted photons gives the identity on Alice's qubits, and the
            # average of D_s is the identity divided by K.
            partial_trace, *remaining = self._photon_map("trace", (0,), *factors)
            self._require_equal(
                partial_trace @ bell, _identity_entries(*remaining, self.groups) / size
            )
            self._bell[received], self._rest[received] = bell, rest
        self._require_equal(sparse.csr_matrix(trace) @ state, [1.0])

    def _products_with_two_encoders(self, received):
        """Averages of E x E x D_s.

        The exchange of both copies of E has the eigenvalues +1 and -1 and commutes with
        E x E x D_s. The average is therefore a sum of two parts, X+ and X-. With a single
        Kraus operator, only the first part exists.
        """
        size, qubits = self.states, self.qubits
        signs = (1,) if self.kraus == 1 else (1, -1)
        if received == 0:
            self._two_encoders = self._products_of_encoders(signs)
        qubit_dual = DUAL, DUAL, PLAIN
        factors = (PHOTONS, PHOTONS, received), (DUAL, DUAL, PLAIN)
        length = photon_blocks(*factors, self.groups)[1]
        entries = qubits.entries(qubit_dual)
        exchange = photon_exchange(*factors, self.groups, 0, 1)
        parts = {}
        for sign in signs:
            blocks = [
                (positions, sign * np.kron(_EXCHANGE_OF_EQUAL_FACTORS[part], exchange[weights]))
                for part, weights, positions in self._joint_blocks(qubit_dual, *factors)
            ]
            parts[sign] = self._positive_operator(blocks, len(entries) * length)
        total = sum(parts.values())
        photon_identity = sparse.identity(length)

        # The trace over Bob's output gives E x E and the identity on the received photons.
        partial_trace, remaining = qubits.trace(qubit_dual, 2)
        arguments = (2, received, PLAIN), (PHOTONS, PHOTONS), (DUAL, DUAL)
        identity = self._photon_map("extend", *arguments)[0]
        for sign in signs:
            expected = [
                identity @ self._two_encoders[part, sign] for part, *_ in qubits.entries(remaining)
            ]
            traced = sparse.kron(partial_trace, photon_identity) @ parts[sign]
            self._require_equal(traced - sparse.vstack(expected), 0)

        # The trace over the photons of the first encoder gives the identity on its qubits and
        # the average of E x D_s.
        partial_trace = self._photon_map("trace", (0,), *factors)[0]
        traced = sparse.csr_matrix(
            sparse.kron(sparse.identity(len(entries)), partial_trace) @ total
        )
        vector = np.eye(size).reshape(-1) / np.sqrt(size)
        projector = np.kron(np.eye(size), np.outer(vector, vector))
        bell_entries = qubits.elements(qubit_dual, projector)
        rest_entries = qubits.elements(qubit_dual, np.eye(size**3) - projector)
        rows = partial_trace.shape[0]
        for index, (bell, rest) in enumerate(zip(bell_entries, rest_entries, strict=True)):
            expected = bell * self._bell[received] + rest * self._rest[received]
            self._require_equal(traced[index * rows : (index + 1) * rows] - expected, 0)

        self._transpose_decoder(parts, qubit_dual, factors)
        self._transpose_encoder(parts, qubit_dual, factors)

    def _products_of_encoders(self, signs):
        """Averages of E x E for the symmetric and antisymmetric states of both inputs."""
        factors = (PHOTONS, PHOTONS), (DUAL, DUAL)
        blocks, length = photon_blocks(*factors, self.groups)
        exchange = photon_exchange(*factors, self.groups, 0, 1)
        result = {}
        for sign in signs:
            for part, qubit_sign in (("symmetric", 1), ("antisymmetric", -1)):
                if part in self.qubits.vectors[DUAL, DUAL]:
                    result[part, sign] = self._positive_operator(
                        [
                            (block.entries, sign * qubit_sign * exchange[weights])
                            for weights, block in blocks.items()
                        ],
                        length,
                    )
        return result

    def _transpose_decoder(self, parts, qubit_dual, factors):
        """Positive partial transpose of E x E x D_s with respect to Bob."""
        size, qubits = self.states, self.qubits
        qubit_map, new_qubit_dual = qubits.transpose(qubit_dual, (2,))
        transposition, *transposed = self._photon_map("transpose", ((2,),), *factors)
        both = sparse.kron(qubit_map, transposition)
        exchange = photon_exchange(*transposed, self.groups, 0, 1)
        one = np.eye(size)
        operator = np.einsum("il,jk,mn->ijmkln", one, one, one).reshape(size**3, size**3)
        entries = qubits.entries(new_qubit_dual)
        qubit_exchange = {}
        for (part, i, j), value in zip(
            entries, qubits.elements(new_qubit_dual, operator), strict=True
        ):
            copies = qubits.vectors[new_qubit_dual][part].shape[2]
            qubit_exchange.setdefault(part, np.zeros((copies, copies)))[i, j] = value
        for sign, operator in parts.items():
            expression = sparse.csr_matrix(both @ operator)
            for part, weights, positions in self._joint_blocks(new_qubit_dual, *transposed):
                symmetry = sign * np.kron(qubit_exchange[part], exchange[weights])
                self._require_positive(expression, positions, _positive_space(symmetry))

    def _transpose_encoder(self, parts, qubit_dual, factors):
        """Conditions from the partial transpose of one encoder and its number of Kraus operators.

        Let |A_k> be the r Kraus operators of the encoder, written as vectors, so that E is the
        sum of |A_k><A_k|. The difference X+ - X- is E x E x D_s multiplied by the exchange of
        both copies of E. Its partial transpose with respect to one encoder is |w><w| x D_s,
        where |w> is the sum of |A_k>|A_k*>, and is therefore positive semidefinite. Since |w>
        has r terms, the Cauchy-Schwarz inequality gives the same for r (X+ + X-) - (X+ - X-).
        """
        qubit_map, new_qubit_dual = self.qubits.transpose(qubit_dual, (1,))
        transposition, *transposed = self._photon_map("transpose", ((1,),), *factors)
        both = sparse.kron(qubit_map, transposition)
        if self.kraus == 1:
            operators = [both @ parts[1]]
        else:
            r = self.kraus
            operators = [
                both @ (parts[1] - parts[-1]),
                both @ ((r - 1) * parts[1] + (r + 1) * parts[-1]) / (2 * r),
            ]
        for operator in operators:
            expression = sparse.csr_matrix(operator)
            for _, _, positions in self._joint_blocks(new_qubit_dual, *transposed):
                self._require_positive(expression, positions)

    def _products_with_two_decoders(self):
        """Average of E x D_1 x D_1."""
        qubits = self.qubits
        qubit_dual = DUAL, PLAIN, PLAIN
        factors = (PHOTONS, 1, 1), (DUAL, PLAIN, PLAIN)
        length = photon_blocks(*factors, self.groups)[1]
        entries = qubits.entries(qubit_dual)
        exchange = photon_exchange(*factors, self.groups, 1, 2)
        total = 0
        for sign in (1, -1):
            blocks = [
                (positions, sign * np.kron(_EXCHANGE_OF_EQUAL_FACTORS[part], exchange[weights]))
                for part, weights, positions in self._joint_blocks(qubit_dual, *factors)
            ]
            total = total + self._positive_operator(blocks, len(entries) * length)

        # The trace over one output of Bob gives E x D_1 and the identity on the photon.
        partial_trace, remaining = qubits.trace(qubit_dual, 2)
        arguments = (2, 1, PLAIN), (PHOTONS, 1), (DUAL, PLAIN)
        identity = self._photon_map("extend", *arguments)[0]
        operators = {"bell": self._bell[1], "rest": self._rest[1]}
        expected = [identity @ operators[part] for part, *_ in qubits.entries(remaining)]
        traced = sparse.kron(partial_trace, sparse.identity(length)) @ total
        self._require_equal(traced - sparse.vstack(expected), 0)

        # The trace over the transmitted photons gives the identity on Alice's qubits. The result
        # is thus the same for all states of the qubits with the same symmetry of Bob's outputs.
        partial_trace = self._photon_map("trace", (0,), *factors)[0]
        traced = sparse.csr_matrix(
            sparse.kron(sparse.identity(len(entries)), partial_trace) @ total
        )
        rows = partial_trace.shape[0]

        def entry(*key):
            index = entries.index(key)
            return traced[index * rows : (index + 1) * rows]

        self._require_equal(entry("entangled", 0, 0) - entry("symmetric", 0, 0), 0)
        self._require_equal(entry("entangled", 0, 1), 0)
        if self.states > 2:
            self._require_equal(entry("entangled", 1, 1) - entry("antisymmetric", 0, 0), 0)

    # Entanglement fidelity

    def _fidelity_terms(self):
        """Contributions to the fidelity with the same powers of the transmissivities.

        The keys contain the number of received photons and, for each group of modes, the
        exponents of sqrt(tau) and of 1 - tau.
        """
        terms = {}
        for received, bell in self._bell.items():
            blocks, length = photon_blocks((PHOTONS, received), (DUAL, PLAIN), self.groups)
            for weights, block in blocks.items():
                for (left, a), (right, b) in product(block.rows.items(), repeat=2):
                    elements, powers = [], []
                    for k, d in enumerate(self.groups):
                        (rows, i), (columns, j) = left[k], right[k]
                        elements.append(
                            photon_operators.loss_element(rows, i, columns, j, weights[k], d)
                        )
                        powers.append((rows[1] + columns[1], rows[0] - rows[1]))
                    if prod(elements):
                        vector = terms.setdefault((received, tuple(powers)), np.zeros(length))
                        vector[block.entries[a, b]] = prod(elements)
        return {
            key: self._bell[key[0]][:, : self.variables].T @ vector / self.states
            for key, vector in terms.items()
        }

    def objective(self, transmissivities) -> np.ndarray:
        """Coefficients of the entanglement fidelity for one transmissivity of each group."""
        tau = np.clip(np.asarray(transmissivities, dtype=float), 1e-9, 1 - 1e-9)
        result = np.zeros(self.variables)
        for (_, powers), vector in self._terms.items():
            factors = (
                t ** (root / 2) * (1 - t) ** lost
                for t, (root, lost) in zip(tau, powers, strict=True)
            )
            result += prod(factors) * vector
        return result


_EXCHANGE_OF_EQUAL_FACTORS = {
    "entangled": np.diag([1.0, -1.0]),
    "symmetric": np.eye(1),
    "antisymmetric": -np.eye(1),
}
"""Exchange of the two factors of the same kind for the parts of three factors."""


def _positive_space(symmetry: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the space in which a matrix has the eigenvalue +1."""
    values, vectors = np.linalg.eigh(symmetry)
    return vectors[:, values > 0.5]
