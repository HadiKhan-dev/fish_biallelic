"""Declare observations and consumed-source fields independently of their reader (EC01/03).

Owns ContigReads. No file, storage, engine or science calls belong here. Sample
identifiers name rows only. Positions are 1-based bp; missing AD contributes zero
counts. Payload identity binds positions, REF/ALT, AD, record-level AD availability,
fallback GT only where AD is unusable, header length and loader drops (schema 2);
it never binds input FILTER. Method: docs/methods/evidence.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .roles import frozen_array, record_field

__all__ = [
    "ContigReads",
    "DROPPED_NOT_SNP",
    "DROPPED_MULTIALLELIC",
    "DROPPED_DUPLICATE_POSITION",
    "DROPPED_REASONS",
]

# Loader omissions, counted before site-quality filtering.
DROPPED_NOT_SNP = "not_snp"
DROPPED_MULTIALLELIC = "multiallelic"
DROPPED_DUPLICATE_POSITION = "duplicate_position"
DROPPED_REASONS = (DROPPED_NOT_SNP, DROPPED_MULTIALLELIC, DROPPED_DUPLICATE_POSITION)


@dataclass(frozen=True)
class ContigReads:
    """Read counts int32[N,L,2] at strictly increasing int64[L] input SNP positions.

    sample_ids gives the counts' current sample order (canonical after the source
    adapter). dropped counts loader omissions, never site-quality decisions.
    Arrays are read-only, sharing already compatible buffers; caller flags are unchanged.
    """

    contig: str = record_field("obs")
    sample_ids: tuple[str, ...] = record_field("obs")
    positions: NDArray[np.int64] = record_field("obs", units="bp")
    counts: NDArray[np.int32] = record_field("obs", units="reads")
    dropped: Mapping[str, int] = record_field("obs", units="count", default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_ids", tuple(map(str, self.sample_ids)))
        object.__setattr__(self, "positions", frozen_array(self.positions, np.int64))
        object.__setattr__(self, "counts", frozen_array(self.counts, np.int32))
        object.__setattr__(self, "dropped", MappingProxyType({str(k): int(v) for k, v in self.dropped.items()}))

    def __reduce__(self) -> tuple[Any, ...]:
        return (ContigReads, (self.contig, self.sample_ids, self.positions, self.counts, dict(self.dropped)))

    @property
    def n_samples(self) -> int:
        """Number N of observed sample identifiers."""
        return len(self.sample_ids)

    @property
    def n_sites(self) -> int:
        """Number L of retained input SNP records."""
        return len(self.positions)

    def select_sites(self, keep: NDArray[np.bool_]) -> ContigReads:
        """Copy only sites where keep bool[L] is true, retaining sample/drop provenance."""
        keep = np.asarray(keep, bool)
        return replace(self, positions=self.positions[keep], counts=self.counts[:, keep])
