"""Linear grouping of fixed-width integer keys in lexicographic order."""

import numpy as np


def integer_groups(*columns):
    """Return first row of each group and group index per row, for one or more nonempty int64 keys.

    NumPy's stable sort of integer arrays uses radix sort. Stable least-significant-column
    passes keep the previous lexicographic order and the original representative for ties.
    """
    order = np.argsort(columns[-1], kind="stable")
    for column in reversed(columns[:-1]):
        order = order[np.argsort(column[order], kind="stable")]
    start = np.zeros(len(order), dtype=bool)
    start[0] = True
    for column in columns:
        values = column[order]
        start[1:] |= values[1:] != values[:-1]
    inverse = np.empty_like(order)
    inverse[order] = np.cumsum(start) - 1
    return order[start], inverse
