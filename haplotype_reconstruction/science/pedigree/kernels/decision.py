"""Kernel declarations for pedigree founder comparisons."""

from ....core.kernels import overload_table

OVERLOADS = overload_table({"junctions._local_evidence": "i8[2]:?, i64[1]"})
