"""Pure breakpoint haplotypes; coordinates are bp and flips are marker indices."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from ..contracts.roles import freeze_record_arrays, record_field


def keyed_stream(name: str, seed: int, *key) -> np.random.Generator:
    """Independent PCG64 stream keyed by realised seed and SHA-256 JSON key words."""
    digest = hashlib.sha256(
        json.dumps([name, *key], ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, len(digest), 4)]
    return np.random.default_rng(np.random.SeedSequence([int(seed), *words]))


@dataclass(frozen=True)
class Extent:
    """Inclusive physical extent on which crossovers fall, in bp."""

    start_bp: float = record_field("obs", units="bp", dtype="float")
    end_bp: float = record_field("obs", units="bp", dtype="float")


@dataclass(frozen=True)
class Mosaic:
    """Right-continuous source and cross-founder segments plus inherited allele flips.

    The final segment includes the extent end. Equal adjacent label pairs are merged
    by transmission. Arrays are immutable and independent of the source allele panel.
    """

    starts: np.ndarray = record_field("obs", axes=("segments",), units="bp", dtype="float64")
    source: np.ndarray = record_field("obs", axes=("segments",), units="index", dtype="int32")
    founder: np.ndarray = record_field("obs", axes=("segments",), units="index", dtype="int32")
    flips: np.ndarray = record_field("obs", axes=("flips",), units="index", dtype="int64")

    def __post_init__(self):
        for name, dtype in (("starts", np.float64), ("source", np.int32), ("founder", np.int32), ("flips", np.int64)):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=dtype))
        if (
            self.starts.ndim != 1
            or not len(self.starts)
            or np.any(~np.isfinite(self.starts))
            or np.any(np.diff(self.starts) <= 0)
            or self.source.shape != self.starts.shape
            or self.founder.shape != self.starts.shape
        ):
            raise ValueError("mosaic segments must have matching, increasing axes")
        if self.flips.ndim != 1 or np.any(self.flips < 0) or np.any(np.diff(self.flips) <= 0):
            raise ValueError("mosaic flips must be sorted unique marker indices")
        keep = np.r_[True, (self.source[1:] != self.source[:-1]) | (self.founder[1:] != self.founder[:-1])]
        if not np.all(keep):
            for name in ("starts", "source", "founder"):
                object.__setattr__(self, name, getattr(self, name)[keep])
        freeze_record_arrays(self)


def source_at(mosaic: Mosaic, x_bp: np.ndarray) -> np.ndarray:
    """Stable source IDs at physical positions (a boundary belongs to its right)."""
    from ..core.positions import insertion_indices

    return mosaic.source[insertion_indices(mosaic.starts, x_bp, right=True) - 1]


def alleles(mosaic: Mosaic, source_alleles: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Gather a haplotype from a source-ID-indexed panel and apply inherited flips."""
    result = np.asarray(source_alleles[source_at(mosaic, positions), np.arange(len(positions))], dtype=np.int8)
    result[mosaic.flips] ^= 1
    return result


def inherited_flips(inherited, new_flips):
    """Keep inherited marker flips and cancel each hit by a new flip."""
    from ..core.positions import coordinate_order, merge_unique

    extra = np.asarray(new_flips, dtype=np.int64)
    if len(extra) > 1 and np.any(extra[1:] <= extra[:-1]):
        extra = extra[coordinate_order(extra)]
        extra = extra[np.r_[True, extra[1:] != extra[:-1]]]
    if not inherited:
        return extra.copy()
    carried = inherited[0] if len(inherited) == 1 else merge_unique(inherited[0], inherited[1])
    return merge_unique(carried, extra, exclusive=True) if len(extra) else carried


def transmit(parent, first: int, crossovers, new_flips, positions) -> Mosaic:
    """Copy parental intervals and their flips, then toggle unique new marker flips.

    No alleles or random values are needed. Repeated crossover events toggle twice;
    a terminal crossover can introduce a one-marker final segment.
    """
    from ..core.positions import insertion_indices, merge_unique

    events = np.asarray(crossovers, dtype=np.float64)
    if not len(events):
        copied = parent[first]
        if not len(new_flips):
            return copied
        flips = inherited_flips([copied.flips], new_flips)
        return Mosaic(copied.starts, copied.source, copied.founder, flips)
    boundaries = merge_unique(parent[0].starts, parent[1].starts)
    if len(events):
        boundaries = merge_unique(boundaries, events)
    owner = (first + insertion_indices(events, boundaries, right=True)) % 2
    sources = np.empty(len(boundaries), dtype=np.int32)
    founders = np.empty(len(boundaries), dtype=np.int32)
    inherited = []
    for h, mosaic in enumerate(parent):
        keep = owner == h
        index = insertion_indices(mosaic.starts, boundaries[keep], right=True) - 1
        sources[keep], founders[keep] = mosaic.source[index], mosaic.founder[index]
        if len(mosaic.flips):
            if positions is None:
                raise ValueError("marker positions are required to transmit flips")
            flip_owner = (first + insertion_indices(events, positions[mosaic.flips], right=True)) % 2
            inherited.append(mosaic.flips[flip_owner == h])
    keep = np.r_[True, (sources[1:] != sources[:-1]) | (founders[1:] != founders[:-1])]
    flips = inherited_flips(inherited, new_flips)
    return Mosaic(boundaries[keep], sources[keep], founders[keep], flips)


def founder_mosaic(start_bp: float, source: int, founder: int) -> Mosaic:
    """One source chromosome entering the cross with its cross-founder ID."""
    return Mosaic([start_bp], [source], [founder], [])
