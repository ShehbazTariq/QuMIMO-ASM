"""Operators on Alice's and Bob's qubits that commute with the same unitary transformation.

A factor has K = 2^m states, those of m qubits. The entanglement fidelity does not
change if a unitary matrix of U(K) transforms Alice's input and its inverse transforms
Bob's output. Operators on two or three factors are therefore described by a few entries
(part, i, j), where part is an irreducible part of U(K), and i and j count its copies.
Dual factors belong to Alice's input or to an operator after a partial transposition.
"""

from functools import cache

import numpy as np
from scipy import sparse


def _eigenspace(projector: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(projector)
    return vectors[:, values > 0.5]


class QubitOperators:
    """Irreducible parts of two or three factors with K states and the maps between them.

    vectors[dual] contains an array [state, vector within the part, copy i] for
    each part.
    """

    def __init__(self, states: int):
        self.states = states
        one = np.eye(states)
        self._identity = np.eye(states**3)
        cube = (states**3, states**3)
        self._exchange_12 = np.einsum("il,jk,mn->ijmkln", one, one, one).reshape(cube)
        self._exchange_23 = np.einsum("il,jn,mk->ijmlkn", one, one, one).reshape(cube)
        self._exchange_13 = self._exchange_12 @ self._exchange_23 @ self._exchange_12
        exchanges = self._exchange_23, self._exchange_13, self._exchange_12
        self.vectors = {}
        for odd in range(3):
            parts = self._one_unlike_factor(odd, exchanges[odd])
            # The parts stay the same if all factors are replaced by their duals.
            self.vectors[tuple(factor == odd for factor in range(3))] = parts
            self.vectors[tuple(factor != odd for factor in range(3))] = parts
        self.vectors[False, False, False] = self.vectors[True, True, True] = self._alike_factors()
        flip = np.einsum("il,jk->ijkl", one, one).reshape(states**2, states**2)
        symmetric = {"symmetric": _eigenspace(flip)[:, :, None]}
        if states > 1:
            symmetric["antisymmetric"] = _eigenspace(-flip)[:, :, None]
        self.vectors[False, False] = self.vectors[True, True] = symmetric
        bell = one.reshape(-1) / np.sqrt(states)
        rest = _eigenspace(np.eye(states**2) - np.outer(bell, bell))
        self.vectors[True, False] = {"bell": bell[:, None, None], "rest": rest[:, :, None]}

    def _one_unlike_factor(self, odd, exchange):
        """Two factors of the same kind and one factor of the other kind at the position odd.

        The part "entangled" is spanned by the states in which the factor odd is maximally
        entangled with one of the two others. Its copies 0 and 1 are symmetric and antisymmetric
        under the exchange of the two factors of the same kind. All other states belong to the
        parts "symmetric" and "antisymmetric", which have one copy each.
        """
        size = self.states
        first, second = (factor for factor in range(3) if factor != odd)

        def pair(other, single):
            """Maximally entangled state of odd and other, with the third factor in state i."""
            tensor = np.zeros([size] * 4)
            for i in range(size):
                for x in range(size):
                    position = [0, 0, 0, i]
                    position[odd] = position[other] = x
                    position[single] = i
                    tensor[tuple(position)] = 1
            return tensor.reshape(size**3, size)

        u, v = pair(first, second), pair(second, first)
        plus, minus = (u + v) / np.sqrt(2 * size + 2), (u - v) / np.sqrt(2 * size - 2)
        parts = {"entangled": np.stack([plus, minus], axis=2)}
        rest = self._identity - plus @ plus.T - minus @ minus.T
        for name, sign in (("symmetric", 1), ("antisymmetric", -1)):
            space = _eigenspace(rest @ (self._identity + sign * exchange) @ rest / 2)
            if space.shape[1]:
                parts[name] = space[:, :, None]
        return parts

    def _alike_factors(self):
        """Three factors of the same kind."""
        one, p12, p23 = self._identity, self._exchange_12, self._exchange_23
        cycles = p12 @ p23 + p23 @ p12
        transpositions = p12 + p23 + self._exchange_13
        symmetric = (one + transpositions + cycles) / 6
        antisymmetric = (one - transpositions + cycles) / 6
        parts = {}
        for name, projector in (("symmetric", symmetric), ("antisymmetric", antisymmetric)):
            space = _eigenspace(projector)
            if space.shape[1]:
                parts[name] = space[:, :, None]
        mixed = one - symmetric - antisymmetric
        first = _eigenspace(mixed @ (one + p23) @ mixed / 2)
        second = (one - p23) / 2 @ p12 @ first
        second /= np.linalg.norm(second[:, 0])
        parts["mixed"] = np.stack([first, second], axis=2)
        return parts

    def entries(self, dual: tuple[bool, ...]) -> list[tuple[str, int, int]]:
        """Entries (part, i, j) of an operator."""
        return [
            (part, i, j)
            for part, vectors in self.vectors[dual].items()
            for i in range(vectors.shape[2])
            for j in range(vectors.shape[2])
        ]

    def elements(self, dual: tuple[bool, ...], operator: np.ndarray) -> list[float]:
        """Entries of the average of an operator, given as a matrix, over all transformations."""
        result = []
        for part, i, j in self.entries(dual):
            vectors = self.vectors[dual][part]
            value = np.einsum("av,ab,bv->", vectors[:, :, i], operator, vectors[:, :, j])
            result.append(value / vectors.shape[1])
        return result

    @cache
    def _map(self, dual, kind, factors):
        size, number = self.states, len(dual)
        columns = []
        for part, i, j in self.entries(dual):
            vectors = self.vectors[dual][part]
            operator = (vectors[:, :, i] @ vectors[:, :, j].T).reshape([size] * (2 * number))
            if kind == "transpose":
                axes = list(range(2 * number))
                for factor in factors:
                    axes[factor], axes[number + factor] = number + factor, factor
                operator = operator.transpose(axes)
                new_dual = tuple(is_dual != (f in factors) for f, is_dual in enumerate(dual))
            else:
                (factor,) = factors
                operator = np.trace(operator, axis1=factor, axis2=number + factor)
                new_dual = dual[:factor] + dual[factor + 1 :]
            operator = operator.reshape(size ** len(new_dual), -1)
            columns.append(self.elements(new_dual, operator))
        matrix = np.array(columns).T
        matrix[abs(matrix) < 1e-12] = 0
        return sparse.csr_matrix(matrix), new_dual

    def transpose(self, dual, factors: tuple[int, ...]):
        """Partial transposition: matrix that acts on the entries, and the new dual factors."""
        return self._map(dual, "transpose", factors)

    def trace(self, dual, factor: int):
        """Partial trace: matrix that acts on the entries, and the remaining dual factors."""
        return self._map(dual, "trace", (factor,))
