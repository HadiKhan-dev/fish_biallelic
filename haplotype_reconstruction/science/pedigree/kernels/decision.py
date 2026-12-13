"""Kernel declarations for pedigree local class pooling."""

from numba import types

OVERLOADS = {
    "junctions._local_classes": (
        (
            types.Array(types.int8, 2, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
        (
            types.Array(types.int8, 2, "C", readonly=True, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
    ),
    "junctions._pooled_labels": (
        (
            types.Array(types.int16, 3, "C", readonly=False, aligned=True),
            types.Array(types.int16, 2, "C", readonly=False, aligned=True),
        ),
        (
            types.Array(types.int16, 3, "C", readonly=True, aligned=True),
            types.Array(types.int16, 2, "C", readonly=False, aligned=True),
        ),
    ),
}
