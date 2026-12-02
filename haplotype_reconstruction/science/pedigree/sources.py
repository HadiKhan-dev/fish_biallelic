"""Shared pieces of every sample's source chain (science.pedigree.read_sources).

The chain moves over ordered diplotypes (S^2 states, S = classes + BACKGROUND) with the painting's label-level
copying transition (science.painting.transitions): each track resets with probability rho and then copies a label
drawn from the destination law pi, so one track's transition is keep I + 1 move^T with keep = 1 - rho and
move = rho pi, and the ordered pair's is the product of two. reset_backward and reset_forward apply it to an S x S
array in O(S^2) through weighted row and column sums (never an S^4 transition). SourceInferenceError reports a sample
whose chain lost all supported mass.

Method: docs/methods/pedigree.md#ps05
"""

from __future__ import annotations

import copyreg

from ...core.errors import InvariantError
from ...core.kernels import kernel
from .kernels.preparation import OVERLOADS


class SourceInferenceError(InvariantError):
    """Supported source mass was lost; boundary -1 denotes the initial-bin law."""

    def __init__(self, message: str, sample: int, component: int, boundary: int):
        self.sample, self.component, self.boundary = sample, component, boundary
        super().__init__(f"{message}; sample={sample}, component={component}, boundary={boundary}")

    def __reduce__(self):
        # Raised in graph workers: unpickle without __init__ (the default calls cls(message), a TypeError).
        return copyreg.__newobj__, (type(self), *self.args), self.__dict__


@kernel(overloads=OVERLOADS["sources.reset_backward"], cache=True, inline="always", nogil=True)
def reset_backward(matrix, move, keep, output, row_weighted, column_weighted):
    """output[u1, u2] = sum_v T(u1 -> v1) T(u2 -> v2) matrix[v1, v2], T = keep I + 1 move^T, in O(S^2):
    keep^2 m[u1, u2] + keep (a[u1] + b[u2]) + c with a[v1] = sum_v2 move[v2] m[v1, v2], b[v2] = sum_v1 move[v1]
    m[v1, v2] and c = sum_v1 move[v1] a[v1] (every term non-negative)."""
    states = matrix.shape[0]
    total = 0.0
    for first in range(states):
        row_weighted[first] = 0.0
        column_weighted[first] = 0.0
    for first in range(states):
        for second in range(states):
            value = matrix[first, second]
            row_weighted[first] += move[second] * value
            column_weighted[second] += move[first] * value
    for first in range(states):
        total += move[first] * row_weighted[first]
    keep2 = keep * keep
    for first in range(states):
        for second in range(states):
            output[first, second] = (
                keep2 * matrix[first, second] + keep * (row_weighted[first] + column_weighted[second]) + total
            )


@kernel(overloads=OVERLOADS["sources.reset_forward"], cache=True, inline="always", nogil=True)
def reset_forward(matrix, move, keep, output, rows, columns):
    """output[v1, v2] = sum_u matrix[u1, u2] T(u1 -> v1) T(u2 -> v2), T = keep I + 1 move^T, in O(S^2):
    keep^2 m[v1, v2] + keep (move[v2] rows[v1] + move[v1] columns[v2]) + move[v1] move[v2] total."""
    states = matrix.shape[0]
    total = 0.0
    for first in range(states):
        rows[first] = 0.0
        columns[first] = 0.0
    for first in range(states):
        for second in range(states):
            value = matrix[first, second]
            rows[first] += value
            columns[second] += value
            total += value
    keep2 = keep * keep
    for first in range(states):
        for second in range(states):
            output[first, second] = (
                keep2 * matrix[first, second]
                + keep * (move[second] * rows[first] + move[first] * columns[second])
                + move[first] * move[second] * total
            )
