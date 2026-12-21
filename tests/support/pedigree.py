"""Construct the fully informative limit of the SNP model for abstract ancestry fixtures."""

import numpy as np


def identical_evidence(raw, local=None):
    """Every observed label has full support. Unequal local classes conflict with certainty."""
    raw = np.asarray(raw)
    bins = raw.shape[1]
    width = int(raw.max(initial=-1)) + 1
    assert width <= 256, "map arbitrary identifiers to the component-local founder axis"
    widths = np.full(bins, width, np.int64)
    offsets = np.arange(bins + 1, dtype=np.int64) * (width * width)
    mapping = np.broadcast_to(np.arange(width), (bins, width)).copy()
    if local is not None:
        observed = np.nonzero(raw >= 0)
        positions = observed[1], raw[observed]
        mapping[positions] = np.asarray(local)[observed]
        np.testing.assert_array_equal(mapping[positions], np.asarray(local)[observed])
    conflicts = (mapping[:, :, None] != mapping[:, None, :]).astype(np.float64).ravel()
    return offsets, widths, conflicts, np.ones_like(conflicts)
