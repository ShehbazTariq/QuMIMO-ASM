"""Operators on photons that are symmetric in modes with the same transmissivity.

A group of modes with equal transmissivity has d single-photon states, two for
each spatial mode. The channel commutes with the transformations of these states by
a unitary matrix of U(d). It is therefore sufficient to consider operators that also
commute with these transformations.

Such an operator acts on several factors. A factor is the space of n photons in the
group of modes, on which the unitary matrix acts, or its dual space, on which the
complex conjugate matrix acts. The encoder and the decoder are transformed in opposite
directions. In their products, the transmitted photons are therefore dual factors, and
the received photons are not (the opposite choice is equivalent). A partial transposition
turns a factor into its dual.

By Schur's lemma, the operator is given by the entries (mu, i, j) of one small matrix
for each irreducible part mu of U(d), labeled by its highest weight. The row i and the
column j count the copies of this part. The same operator is also a sum of contractions,
i.e., of products of Kronecker deltas that connect its indices in pairs. A partial
transposition keeps these connections, a partial trace joins some of them, and a product
with the identity adds new ones. Therefore, these maps are exact and need no operators in
the full space.

In all functions, rows and columns contain the numbers of photons in each factor for the
rows and the columns of the operator, dual marks the dual factors, and d is the number of
single-photon states.
"""

from functools import cache
from itertools import combinations_with_replacement, permutations, product
from math import comb, prod, sqrt

import numpy as np

TOLERANCE = 1e-9


def _partitions(number: int, parts: int) -> list[tuple[int, ...]]:
    """Partitions of a number into at most the given number of parts, in decreasing order."""
    if number == 0:
        return [()]
    if parts == 0:
        return []
    return [
        (first, *rest)
        for first in range(number, 0, -1)
        for rest in _partitions(number - first, parts - 1)
        if not rest or rest[0] <= first
    ]


def dimension(weight: tuple[int, ...]) -> int:
    """Dimension of the irreducible part with this highest weight (Weyl's formula)."""
    d = len(weight)
    ratio = prod(
        (weight[i] - weight[j] + j - i) / (j - i) for i in range(d) for j in range(i + 1, d)
    )
    return round(ratio)


@cache
def _states(photons: int, d: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Occupation numbers of all states of n photons, and the states as symmetric tensors.

    The last axis of the tensors is the state. The other n axes belong to the photons.
    """
    occupations = []
    selections = list(combinations_with_replacement(range(d), photons))
    tensors = np.zeros((*[d] * photons, len(selections)))
    for state, selection in enumerate(selections):
        occupations.append(tuple(selection.count(level) for level in range(d)))
        orders = set(permutations(selection))
        for order in orders:
            tensors[(*order, state)] = 1 / sqrt(len(orders))
    return occupations, tensors


def _raising_operator(level, weights, weight, occupations, dual):
    """Matrix that moves one photon from single-photon state level + 1 to level.

    It maps the product states with the given weight to those with the next higher
    weight. Dual factors are transformed by the complex conjugate matrix. In these factors,
    the photon therefore moves in the opposite direction, and the matrix elements are negative.
    """
    raised = list(weight)
    raised[level] += 1
    raised[level + 1] -= 1
    targets = {state: row for row, state in enumerate(weights.get(tuple(raised), []))}
    matrix = np.zeros((len(targets), len(weights[weight])))
    for column, state in enumerate(weights[weight]):
        for factor, is_dual in enumerate(dual):
            occupation = list(occupations[factor][state[factor]])
            source, target = (level, level + 1) if is_dual else (level + 1, level)
            if occupation[source] == 0:
                continue
            amplitude = sqrt(occupation[source] * (occupation[target] + 1))
            occupation[source] -= 1
            occupation[target] += 1
            new_state = list(state)
            new_state[factor] = occupations[factor].index(tuple(occupation))
            matrix[targets[tuple(new_state)], column] += -amplitude if is_dual else amplitude
    return matrix


def _null_space(matrix):
    """Orthonormal basis of the null space that does not depend on the rounding of the SVD."""
    if matrix.size:
        _, values, rows = np.linalg.svd(matrix)
        rows = rows[np.count_nonzero(values > TOLERANCE) :]
    else:
        rows = np.eye(matrix.shape[1])
    basis = []
    for vector in (rows.T @ rows).T:
        vector = vector.copy()
        for previous in basis:
            vector -= previous * (previous @ vector)
        norm = np.linalg.norm(vector)
        if norm > 10 * TOLERANCE:
            basis.append(vector / norm)
    return np.array(basis[: len(rows)])


@cache
def highest_weight_vectors(photons: tuple[int, ...], dual: tuple[bool, ...], d: int) -> dict:
    """Orthonormal highest-weight vectors of all irreducible parts of a product of factors.

    The weight of a state contains its number of photons in each of the d single-photon
    states, where the photons in dual factors count negatively. All raising operators map a
    highest-weight vector to zero, as for the state of a spin with the largest magnetic
    quantum number. This vector determines all other states of its irreducible part.

    The keys are the highest weights. Each value has the vectors as its first
    axis, followed by one axis for each photon.
    """
    occupations = [_states(n, d)[0] for n in photons]
    weights = {}
    for state in product(*(range(len(levels)) for levels in occupations)):
        weight = np.zeros(d, dtype=int)
        for factor, is_dual in enumerate(dual):
            weight += (-1 if is_dual else 1) * np.array(occupations[factor][state[factor]])
        weights.setdefault(tuple(weight.tolist()), []).append(state)
    dual_photons = [n for n, is_dual in zip(photons, dual, strict=True) if is_dual]
    plain_photons = [n for n, is_dual in zip(photons, dual, strict=True) if not is_dual]
    result = {}
    for contracted in range(min(sum(dual_photons), sum(plain_photons)) + 1):
        for positive in _partitions(
            sum(plain_photons) - contracted, np.count_nonzero(plain_photons)
        ):
            for negative in _partitions(
                sum(dual_photons) - contracted, np.count_nonzero(dual_photons)
            ):
                zeros = d - len(positive) - len(negative)
                if zeros < 0:
                    continue
                weight = (*positive, *[0] * zeros, *(-x for x in reversed(negative)))
                raising = [
                    _raising_operator(level, weights, weight, occupations, dual)
                    for level in range(d - 1)
                ]
                vectors = _null_space(np.vstack(raising))
                if len(vectors):
                    result[weight] = _as_tensors(vectors, weights[weight], photons, d)
    return result


def _as_tensors(vectors, states, photons, d):
    """Vectors on product states as tensors with one axis for each photon."""
    tensors = np.zeros((len(vectors), *(len(_states(n, d)[0]) for n in photons)))
    for column, state in enumerate(states):
        tensors[(slice(None), *state)] = vectors[:, column]
    for n in photons:
        # The first remaining axis of states is replaced by n axes at the end.
        tensors = np.tensordot(tensors, _states(n, d)[1], axes=(1, n))
    return tensors


@cache
def _contractions(rows: tuple[int, ...], columns: tuple[int, ...], dual: tuple[bool, ...]) -> list:
    """All ways to connect the upper with the lower indices of an operator.

    For a plain factor, the upper indices are those of the rows and the lower
    indices those of the columns. For a dual factor, it is the other way around.
    The indices within one factor are symmetric. A contraction is thus given by the
    numbers of connections between the factors [upper][lower].
    """
    upper = [columns[f] if is_dual else rows[f] for f, is_dual in enumerate(dual)]
    lower = [rows[f] if is_dual else columns[f] for f, is_dual in enumerate(dual)]

    def fill(upper, lower):
        if not upper:
            return [] if any(lower) else [()]
        result = []
        for row in product(*(range(min(upper[0], n) + 1) for n in lower)):
            if sum(row) == upper[0]:
                rest = [n - used for n, used in zip(lower, row, strict=True)]
                result.extend((row, *others) for others in fill(upper[1:], rest))
        return result

    return fill(upper, lower) if sum(upper) == sum(lower) else []


def _labels(contraction, dual):
    """Labels of the indices of each factor in the rows and in the columns of a contraction."""
    rows, columns = [[] for _ in dual], [[] for _ in dual]
    label = 0
    for upper, connections in enumerate(contraction):
        for lower, number in enumerate(connections):
            for _ in range(number):
                (columns if dual[upper] else rows)[upper].append(label)
                (rows if dual[lower] else columns)[lower].append(label)
                label += 1
    return rows, columns


def _matrix_elements(left: dict, right: dict, row_labels, column_labels) -> np.ndarray:
    """Entries (mu, i, j) of the contraction with the given index labels."""
    first, second = 50, 51  # labels of i and j
    entries = [
        np.einsum(
            left[weight],
            [first, *row_labels],
            right[weight],
            [second, *column_labels],
            [first, second],
        ).ravel()
        for weight in left
        if weight in right
    ]
    return np.concatenate(entries) if entries else np.zeros(0)


@cache
def _entry_list(rows, columns, dual, d) -> list[tuple]:
    """Entries (mu, i, j) of the matrices that describe a symmetric operator."""
    left = highest_weight_vectors(rows, dual, d)
    right = highest_weight_vectors(columns, dual, d)
    return [
        (weight, i, j)
        for weight in left
        if weight in right
        for i in range(len(left[weight]))
        for j in range(len(right[weight]))
    ]


@cache
def _entries_of_contractions(rows, columns, dual, d) -> tuple[np.ndarray, np.ndarray]:
    """Matrix from the coefficients of the contractions to the entries, and its pseudoinverse."""
    left = highest_weight_vectors(rows, dual, d)
    right = highest_weight_vectors(columns, dual, d)
    contractions = _contractions(rows, columns, dual)
    matrix = np.zeros((len(_entry_list(rows, columns, dual, d)), len(contractions)))
    for index, contraction in enumerate(contractions):
        row_labels, column_labels = _labels(contraction, dual)
        matrix[:, index] = _matrix_elements(
            left, right, sum(row_labels, []), sum(column_labels, [])
        )
    if not matrix.size:
        return matrix, matrix.T
    inverse = np.linalg.pinv(matrix, rcond=1e-10)
    if abs(matrix @ inverse - np.eye(len(matrix))).max() > 1e-8:
        raise ValueError("The contractions must span all symmetric operators.")
    return matrix, inverse


# Maps between symmetric operators


@cache
def _transposed(rows, columns, dual, d, factors):
    new_rows = tuple(columns[f] if f in factors else n for f, n in enumerate(rows))
    new_columns = tuple(rows[f] if f in factors else n for f, n in enumerate(columns))
    new_dual = tuple(is_dual != (f in factors) for f, is_dual in enumerate(dual))
    # The contractions stay the same.
    matrix = _entries_of_contractions(new_rows, new_columns, new_dual, d)[0]
    inverse = _entries_of_contractions(rows, columns, dual, d)[1]
    return new_rows, new_columns, new_dual, matrix @ inverse


@cache
def _extended(rows, columns, dual, d, position, photons, is_dual):
    def insert(values, value):
        return (*values[:position], value, *values[position:])

    new_rows, new_columns = insert(rows, photons), insert(columns, photons)
    new_dual = insert(dual, is_dual)
    matrix = _entries_of_contractions(new_rows, new_columns, new_dual, d)[0]
    inverse = _entries_of_contractions(rows, columns, dual, d)[1]
    order = {c: i for i, c in enumerate(_contractions(new_rows, new_columns, new_dual))}
    selection = np.zeros((len(order), len(inverse)))
    identity = tuple(photons if f == position else 0 for f in range(len(rows) + 1))
    for column, contraction in enumerate(_contractions(rows, columns, dual)):
        extended = insert(tuple(insert(connections, 0) for connections in contraction), identity)
        selection[order[extended], column] = 1
    return new_rows, new_columns, new_dual, matrix @ selection @ inverse


@cache
def _traced(rows, columns, dual, d, factor):
    if rows[factor] != columns[factor]:
        return None

    def remove(values):
        return values[:factor] + values[factor + 1 :]

    new_rows, new_columns, new_dual = remove(rows), remove(columns), remove(dual)
    left = highest_weight_vectors(new_rows, new_dual, d)
    right = highest_weight_vectors(new_columns, new_dual, d)
    inverse = _entries_of_contractions(rows, columns, dual, d)[1]
    matrix = np.zeros((len(_entry_list(new_rows, new_columns, new_dual, d)), len(inverse)))
    for column, contraction in enumerate(_contractions(rows, columns, dual)):
        row_labels, column_labels = _labels(contraction, dual)
        # The photons of one factor are symmetric. The trace is the mean over all orders in
        # which its row indices are connected with its column indices.
        orders = list(permutations(column_labels[factor]))
        for order in orders:
            joined = _join(row_labels[factor], order)
            remaining = [
                [joined(label) for label in sum(remove(tuple(labels)), [])]
                for labels in (row_labels, column_labels)
            ]
            labels = {joined(label) for label in sum(row_labels + column_labels, [])}
            loops = len(labels - set(remaining[0]) - set(remaining[1]))
            matrix[:, column] += _matrix_elements(left, right, *remaining) * d**loops / len(orders)
    return new_rows, new_columns, new_dual, matrix @ inverse


def _join(first, second):
    """Function that gives the common label of all indices that are connected with each other."""
    parents = {}

    def find(label):
        while label in parents:
            label = parents[label]
        return label

    for a, b in zip(first, second, strict=True):
        a, b = find(a), find(b)
        if a != b:
            parents[a] = b
    return find


MAPS = {"transpose": _transposed, "extend": _extended, "trace": _traced}
"""Partial transposition (factors), product with the identity (position, photons, dual) and
partial trace (factor)."""


@cache
def image(kind, arguments, rows, columns, dual, d, weight, i, j) -> list[tuple]:
    """Image of the operator with a single nonzero entry (weight, i, j) under one of the MAPS.

    The result contains (rows, i, columns, j, weight, value) for each nonzero entry.
    """
    result = MAPS[kind](rows, columns, dual, d, *arguments)
    if result is None:
        return []
    new_rows, new_columns, new_dual, matrix = result
    values = matrix[:, _entry_list(rows, columns, dual, d).index((weight, i, j))]
    return [
        (new_rows, a, new_columns, b, new_weight, value)
        for (new_weight, a, b), value in zip(
            _entry_list(new_rows, new_columns, new_dual, d), values, strict=True
        )
        if abs(value) > 1e-11
    ]


@cache
def exchange(photons, dual, first, second, d) -> tuple[tuple[int, ...], dict]:
    """Exchange of two factors: photon numbers afterward, and one matrix for each weight."""
    order = list(range(len(photons)))
    order[first], order[second] = second, first
    exchanged = tuple(photons[f] for f in order)
    starts = np.cumsum((1, *photons))
    axes = [axis for f in order for axis in range(starts[f], starts[f] + photons[f])]
    before = highest_weight_vectors(photons, dual, d)
    after = highest_weight_vectors(exchanged, dual, d)
    matrices = {}
    for weight, vectors in before.items():
        size = len(vectors)
        moved = vectors.transpose(0, *axes).reshape(size, -1)
        matrices[weight] = after[weight].reshape(len(after[weight]), -1) @ moved.T
    return exchanged, matrices


@cache
def loss_element(rows, i, columns, j, weight, d) -> float:
    """Tr(X L) for the Choi operator L of the loss and an operator X with one nonzero entry.

    The entry (weight, i, j) of X is one. The factors are the transmitted photons (dual) and
    the received photons. The powers of the transmissivity are not included.
    """
    (sent, received), (sent_column, received_column) = rows, columns
    lost = sent - received
    if lost < 0 or lost != sent_column - received_column:
        return 0.0
    dual = (True, False)
    matrix = _entries_of_contractions(rows, columns, dual, d)[0]
    contraction = ((lost, received_column), (received, 0))
    entry = _entry_list(rows, columns, dual, d).index((weight, i, j))
    value = matrix[entry, _contractions(rows, columns, dual).index(contraction)]
    return dimension(weight) * sqrt(comb(sent, lost) * comb(sent_column, lost)) * value
