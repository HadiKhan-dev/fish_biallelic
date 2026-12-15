"""Kernel declarations for pedigree local class pooling."""

from ....core.kernels import overload_table

OVERLOADS = overload_table(
    {
        "junctions._local_classes": "i8[2]:?, i64[1]*2",
        "junctions._pooled_labels": "i16[3]:?, i16[2]",
    }
)
