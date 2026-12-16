"""Structural rearrangements of simulated genomes: polymorphic inversions, deletions and duplications, and a reference
whose order is wrong for every haplotype (a reversed, moved or unlinked segment).

Every coordinate is a reference bp coordinate (the axis of the VCF the pipeline reads); intervals are half-open
[start, end). Variant kinds:

* ``inversion``: carriers hold [start, end) in the orientation opposite to the reference;
* ``deletion``: carriers lack [start, end) (hemizygous or absent cells; no reads from that homologue);
* ``duplication``: carriers hold an extra copy of [start, end) at ``target`` (``target == end``: tandem). The copy is
  absent from the reference, so its reads align to [start, end): copy number raises the depth there, and the copy's
  paralogous differences appear as extra alleles;
* ``reversed`` / ``moved`` / ``unlinked`` (reference misorder, every haplotype): [start, end) truly lies reversed in
  place, between reference positions ``target - 1`` and ``target``, or on another chromosome.

Who carries a polymorphic variant is a property of stable source haplotypes (the cross founders' ancestors), looked up
at the variant's anchor (``start``; ``target`` for a duplication, the copy's location). With a coalescent source the
variant is a mutation on the source genealogy at its anchor (branch chosen with probability proportional to its
length, the reference leaf included, coded relative to the reference); with a file source each source haplotype
carries it independently with probability ``carrier_frequency``; explicit variants may list their carriers.

Meiosis (the released crossover draws are unchanged; structure only filters them and orders the products):

* a deletion carried by either homologue removes the crossovers inside it (no pairing partner, or no sequence);
* an inversion carried by exactly one homologue (a heterokaryotype) keeps the crossovers inside it only when they
  are even in number: a chromatid with an odd number of exchanges inside the loop is dicentric or acentric and gives
  no viable gamete, so the viable product is the one without them; a chromatid with an even number is balanced
  (two exchanges restore the orientation) and keeps them;
* the transmitted chromatid follows the physical order of the parent's chromosomes: a homokaryotypic inversion and a
  reversed segment are traversed backwards, a moved segment sits at its target, and an unlinked segment starts from
  its own independent homologue choice (a stream of its own, so no released draw moves). A single crossover inside a
  homokaryotypic inversion therefore switches the reference-axis haplotype three times (at start, at the crossover and
  at end), exactly as the reference-coordinate data show it.

Random streams (PCG64, SHA-256 keyed by stable identifiers after the realised seed): ``simulation.sv`` (seed, contig)
for the variants, carriers and paralogous differences; ``simulation.sv.gamete`` (seed, key...) for unlinked segments'
homologue choices; ``simulation.sv.reads`` (read seed, sample index) for the copy reads and deletion thinning. With the
model off nothing here runs and no stream is created.

Collapsed paralogs (``collapsed_fraction`` > 0, structure enabled): segmental duplications that the reference assembly
collapsed into one segment, so the reads of every copy align to it. Segments are disjoint half-open intervals: a
Poisson number with mean collapsed_fraction x extent / collapsed_mean_bp, uniform starts, exponential lengths, a
segment overlapping an earlier one dropped. Each stable source haplotype carries a segment's copy with probability
``collapsed_carrier_frequency`` (1: fixed; below 1 a copy-number polymorphism, inherited through the pedigree by the
source haplotype at the segment's start, as the duplications above). A share ``collapsed_psv_share`` of the written
sites inside a segment are paralogous sequence variants (PSVs): the cohort is reference-only there (the panel's
alleles are set to REF and the site is marked spurious, so the truth calls it monomorphic) and the copy carries ALT.
At every other site inside a segment the copy carries the ancestral base (REF, or ALT where the reference genome holds
the derived allele): the cohort's own SNPs arose at the other locus. Each carried copy adds one homologue's depth of
reads, simulated as reads inside the segment by the sample's sampler (simulation/reads.py). Stream
``simulation.sv.collapsed``: (seed, contig) for segments and carriers, (seed, contig, "psv") for the PSVs, (read seed,
"reads", sample index) for the copy reads; nothing is drawn when collapsed_fraction is 0.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..contracts.roles import freeze_record_arrays, record_field, schema_field
from ..core.errors import InputError, SettingsError
from . import parameters as p
from .haplotypes import Mosaic, keyed_stream, source_at

__all__ = [
    "KINDS", "StructuralVariant", "StructureModel", "ContigStructure", "StructureTruth", "sv_stream",
    "draw_structure", "homologue_carriers", "filter_crossovers", "structured_transmit", "haplotype_carriers",
    "copy_alleles", "structural_counts", "StructureReads", "paralog_sites", "CollapsedParalogs", "draw_collapsed",
    "collapsed_psv_sites", "collapsed_copies",
]

KINDS = ("inversion", "deletion", "duplication", "reversed", "moved", "unlinked")
INVERSION, DELETION, DUPLICATION, REVERSED, MOVED, UNLINKED = range(6)
POLYMORPHIC = (INVERSION, DELETION, DUPLICATION)
ORDER = (INVERSION, REVERSED, MOVED, UNLINKED)
STREAMS = ("simulation.sv", "simulation.sv.gamete", "simulation.sv.reads", "simulation.sv.collapsed")


def sv_stream(name: str, seed: int, *key) -> np.random.Generator:
    """PCG64 stream keyed by the realised seed and a JSON key (SHA-256 entropy words), never by row order."""
    if name not in STREAMS:
        raise ValueError(f"unknown structure stream {name!r}")
    return keyed_stream(name, seed, *key)


@dataclass(frozen=True)
class StructuralVariant:
    """One explicit variant: kind (KINDS), contig, half-open reference bp [start, end), target bp (duplication copy
    or moved segment location; ignored otherwise) and carriers (source haplotype indices; empty: drawn)."""

    kind: str = record_field("obs", dtype="str")
    contig: str = record_field("obs", dtype="str")
    start: int = record_field("obs", units="bp", dtype="int64")
    end: int = record_field("obs", units="bp", dtype="int64")
    target: int = record_field("obs", units="bp", dtype="int64", default=0)
    carriers: tuple[int, ...] = record_field("obs", dtype="tuple[int, ...]", default=())
    schema: int = schema_field(1)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise SettingsError(f"structural variant kind must be one of {', '.join(KINDS)}")
        if not isinstance(self.contig, str) or not self.contig:
            raise SettingsError("structural variant contig must be a nonempty identifier")
        for name in ("start", "end", "target"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise SettingsError(f"structural variant {name} must be a nonnegative integer bp coordinate")
        if not self.start < self.end:
            raise SettingsError("structural variant needs start < end")
        kind = KINDS.index(self.kind)
        if kind in (DUPLICATION, MOVED) and self.start < self.target < self.end:
            raise SettingsError("a duplication or moved segment's target must lie outside (start, end)")
        if kind in (MOVED,) and self.target in (self.start, self.end):
            raise SettingsError("a moved segment's target must differ from its own boundaries")
        carriers = tuple(int(c) for c in self.carriers)
        if any(c < 0 for c in carriers) or len(set(carriers)) != len(carriers):
            raise SettingsError("structural variant carriers must be distinct nonnegative source haplotype indices")
        if carriers and kind not in POLYMORPHIC:
            raise SettingsError("reference-misorder variants are carried by every haplotype; give no carriers")
        object.__setattr__(self, "carriers", carriers)


@dataclass(frozen=True)
class StructureModel:
    """Generating structural-variant parameters; numerical defaults are the ``cichlid`` preset (simulation/parameters.py
    states their sources). Disabled by default. Rates are expected counts (per contig, or per Mb of contig); lengths are
    means of exponential laws in bp, except large inversions, whose span is a uniform fraction of the contig."""

    enabled: bool = record_field("obs", dtype="bool", default=p.STRUCTURE_ENABLED)
    inversion_rate: float = record_field("obs", units="1/contig", dtype="float64", default=p.STRUCTURE_INVERSION_RATE)
    inversion_span_lo: float = record_field("obs", dtype="float64", default=p.STRUCTURE_INVERSION_SPAN_LO)
    inversion_span_hi: float = record_field("obs", dtype="float64", default=p.STRUCTURE_INVERSION_SPAN_HI)
    small_inversion_rate_per_mb: float = record_field(
        "obs", units="1/Mb", dtype="float64", default=p.STRUCTURE_SMALL_INVERSION_RATE_PER_MB
    )
    small_inversion_mean_bp: float = record_field(
        "obs", units="bp", dtype="float64", default=p.STRUCTURE_SMALL_INVERSION_MEAN_BP
    )
    deletion_rate_per_mb: float = record_field(
        "obs", units="1/Mb", dtype="float64", default=p.STRUCTURE_DELETION_RATE_PER_MB
    )
    deletion_mean_bp: float = record_field("obs", units="bp", dtype="float64", default=p.STRUCTURE_DELETION_MEAN_BP)
    duplication_rate_per_mb: float = record_field(
        "obs", units="1/Mb", dtype="float64", default=p.STRUCTURE_DUPLICATION_RATE_PER_MB
    )
    duplication_mean_bp: float = record_field(
        "obs", units="bp", dtype="float64", default=p.STRUCTURE_DUPLICATION_MEAN_BP
    )
    dispersed_fraction: float = record_field("obs", dtype="float64", default=p.STRUCTURE_DISPERSED_FRACTION)
    paralog_divergence: float = record_field("obs", dtype="float64", default=p.STRUCTURE_PARALOG_DIVERGENCE)
    misorder_rate_per_mb: float = record_field(
        "obs", units="1/Mb", dtype="float64", default=p.STRUCTURE_MISORDER_RATE_PER_MB
    )
    misorder_mean_bp: float = record_field("obs", units="bp", dtype="float64", default=p.STRUCTURE_MISORDER_MEAN_BP)
    carrier_frequency: float = record_field("obs", dtype="float64", default=p.STRUCTURE_CARRIER_FREQUENCY)
    collapsed_fraction: float = record_field("obs", dtype="float64", default=p.STRUCTURE_COLLAPSED_FRACTION)
    collapsed_mean_bp: float = record_field(
        "obs", units="bp", dtype="float64", default=p.STRUCTURE_COLLAPSED_MEAN_BP
    )
    collapsed_psv_share: float = record_field("obs", dtype="float64", default=p.STRUCTURE_COLLAPSED_PSV_SHARE)
    collapsed_carrier_frequency: float = record_field(
        "obs", dtype="float64", default=p.STRUCTURE_COLLAPSED_CARRIER_FREQUENCY
    )
    variants: tuple[StructuralVariant, ...] = record_field("obs", dtype="tuple[StructuralVariant, ...]", default=())
    schema: int = schema_field(1)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise SettingsError("structure enabled must be a boolean")
        for name in ("inversion_rate", "small_inversion_rate_per_mb", "deletion_rate_per_mb", "duplication_rate_per_mb",
                     "misorder_rate_per_mb"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise SettingsError(f"structure {name} must be finite and nonnegative")
        for name in ("small_inversion_mean_bp", "deletion_mean_bp", "duplication_mean_bp", "misorder_mean_bp",
                     "collapsed_mean_bp"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 1:
                raise SettingsError(f"structure {name} must be a finite length of at least 1 bp")
        for name in ("inversion_span_lo", "inversion_span_hi", "dispersed_fraction", "paralog_divergence",
                     "carrier_frequency", "collapsed_psv_share", "collapsed_carrier_frequency"):
            if not 0 <= getattr(self, name) <= 1:
                raise SettingsError(f"structure {name} must be between zero and one")
        if not 0 <= self.collapsed_fraction < 1:
            raise SettingsError("structure collapsed_fraction must be in [0, 1)")
        if not 0 < self.inversion_span_lo <= self.inversion_span_hi < 1:
            raise SettingsError("structure inversion spans need 0 < inversion_span_lo <= inversion_span_hi < 1")
        variants = tuple(v if isinstance(v, StructuralVariant) else StructuralVariant(*v) for v in self.variants)
        object.__setattr__(self, "variants", variants)
        kind_index = {name: i for i, name in enumerate(KINDS)}
        by_contig: dict[str, tuple[list[int], list[int], list[int], list[int]]] = {}
        for v in variants:
            bucket = by_contig.get(v.contig)
            if bucket is None:
                bucket = ([], [], [], [])
                by_contig[v.contig] = bucket
            bucket[0].append(kind_index[v.kind])
            bucket[1].append(v.start)
            bucket[2].append(v.end)
            bucket[3].append(v.target)
        for contig, (ks, ss, es, ts) in by_contig.items():
            _check_layout(ks, ss, es, ts, contig)

    @classmethod
    def preset(cls, name: str = p.STRUCTURE_PRESET) -> StructureModel:
        if name != p.STRUCTURE_PRESET:
            raise SettingsError(f"unknown structure preset {name!r}")
        return cls(enabled=True)


def _check_layout(kinds, starts, ends, targets, contig) -> None:
    """Order variants never overlap one another, content variants (deletion, duplication) never overlap one another;
    a duplication's copy never lands inside itself or a deletion, a moved segment's target never inside itself or
    another order variant, and content variants never straddle an order-variant breakpoint. Content variants may lie
    wholly inside order variants."""
    order = sorted((s, e) for k, s, e in zip(kinds, starts, ends) if k in ORDER)
    content = sorted((s, e) for k, s, e in zip(kinds, starts, ends) if k not in ORDER)
    for group, label in ((order, "inversions and misordered segments"), (content, "deletions and duplications")):
        if any(a[1] > b[0] for a, b in zip(group, group[1:])):
            raise SettingsError(f"{contig}: structural {label} must not overlap one another")
    deletions = sorted((s, e) for k, s, e in zip(kinds, starts, ends) if k == DELETION)
    del_starts = [a for a, _ in deletions]
    order_starts = [a for a, _ in order]
    order_bps = sorted({p for s, e in order for p in (s, e)} | {t for k, t in zip(kinds, targets) if k == MOVED})
    for k, s, e, t in zip(kinds, starts, ends, targets):
        if k == DUPLICATION:
            if s < t < e:
                raise SettingsError(f"{contig}: a duplication's copy cannot lie inside (start, end)")
            if deletions:
                idx = bisect_right(del_starts, t) - 1
                if idx >= 0 and t < deletions[idx][1]:
                    raise SettingsError(f"{contig}: a duplication's copy cannot lie inside a deletion")
        if k == MOVED:
            if s <= t <= e:
                raise SettingsError(f"{contig}: a moved segment's target must lie outside [start, end]")
            if order:
                idx = bisect_left(order_starts, t) - 1
                if idx >= 0 and t < order[idx][1]:
                    raise SettingsError(f"{contig}: a moved segment's target cannot lie inside an order variant")
        if k not in ORDER and order_bps:
            bp_idx = bisect_right(order_bps, s)
            if bp_idx < len(order_bps) and order_bps[bp_idx] < e:
                raise SettingsError(
                    f"{contig}: deletions and duplications must not straddle an order-variant breakpoint"
                )


@dataclass(frozen=True)
class ContigStructure:
    """Realised variants of one contig (sorted by start) and their carriers by stable source haplotype ID."""

    contig: str = record_field("obs", dtype="str")
    kind: NDArray[np.int8] = record_field("obs", axes=("V",), dtype="int8")
    start: NDArray[np.int64] = record_field("obs", axes=("V",), units="bp", dtype="int64")
    end: NDArray[np.int64] = record_field("obs", axes=("V",), units="bp", dtype="int64")
    target: NDArray[np.int64] = record_field("obs", axes=("V",), units="bp", dtype="int64")
    carriers: NDArray[np.bool_] = record_field("obs", axes=("S", "V"), dtype="bool")
    seed: int = record_field("obs", dtype="int")
    paralog_divergence: float = record_field("obs", dtype="float64")
    schema: int = schema_field(1)
    last_bp: int | None = field(default=None, repr=False, compare=False)
    _anchor: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _del_idx: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _del_starts: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _del_ends: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _inv_idx: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _inv_starts: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _inv_ends: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _ord_idx: NDArray[np.int64] = field(init=False, repr=False, compare=False)
    _unlinked_idx: NDArray[np.int64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name, dtype in (("kind", np.int8), ("start", np.int64), ("end", np.int64), ("target", np.int64)):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=dtype))
        object.__setattr__(self, "carriers", np.asarray(self.carriers, dtype=bool))
        V = len(self.kind)
        if any(a.shape != (V,) for a in (self.start, self.end, self.target)) or self.carriers.ndim != 2 or (
            self.carriers.shape[1] != V
        ):
            raise InputError("contig structure axes do not agree")
        # Tandem duplications (target == end) anchor at end - 1 so they stay inside an enclosing
        # order variant [S, end) and within [first_bp, last_bp] even when end == last_bp + 1.
        dup_anchor = np.where(self.target == self.end, self.end - 1, self.target)
        anchor = np.where(self.kind == DUPLICATION, dup_anchor, self.start).astype(np.int64)
        del_idx = np.flatnonzero(self.kind == DELETION).astype(np.int64)
        del_starts = self.start[del_idx].copy()
        if len(del_idx) > 1 and not bool(np.all(del_starts[1:] >= del_starts[:-1])):
            del_order = np.argsort(del_starts, kind="stable")
            del_idx = del_idx[del_order]
            del_starts = del_starts[del_order]
        inv_idx = np.flatnonzero(self.kind == INVERSION).astype(np.int64)
        inv_starts = self.start[inv_idx].copy()
        if len(inv_idx) > 1 and not bool(np.all(inv_starts[1:] >= inv_starts[:-1])):
            inv_order = np.argsort(inv_starts, kind="stable")
            inv_idx = inv_idx[inv_order]
            inv_starts = inv_starts[inv_order]
        ord_idx = np.flatnonzero(np.isin(self.kind, ORDER)).astype(np.int64)
        unlinked_idx = np.flatnonzero(self.kind == UNLINKED).astype(np.int64)
        for name, arr in (
            ("_anchor", anchor),
            ("_del_idx", del_idx),
            ("_del_starts", del_starts),
            ("_del_ends", self.end[del_idx].copy()),
            ("_inv_idx", inv_idx),
            ("_inv_starts", inv_starts),
            ("_inv_ends", self.end[inv_idx].copy()),
            ("_ord_idx", ord_idx),
            ("_unlinked_idx", unlinked_idx),
        ):
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        freeze_record_arrays(self)

    def __len__(self) -> int:
        return len(self.kind)

    @property
    def anchor(self) -> NDArray[np.int64]:
        """The reference bp whose source haplotype says who carries each variant."""
        return self._anchor

    @property
    def unlinked(self) -> NDArray[np.int64]:
        return self._unlinked_idx


@dataclass(frozen=True)
class StructureTruth:
    """Structure of one contig on the analysed axes (truth only).

    kind/start/end/target as ContigStructure; founder_carries bool [F2, V] (cross-founder haplotypes);
    sample_carries bool [N, 2, V] (analysed haplotypes; misorder variants are True for everyone);
    switch_offsets/switch_positions: per gamete of TruthCrossovers (same order), the reference-axis points where the
    transmitted haplotype changes parental homologue (bp); they equal the crossovers except around rearrangements;
    paralog_offsets/paralog_sites: per variant, the marker indices where a duplication's copy differs from its source.
    collapsed_start/collapsed_end/collapsed_copies/collapsed_psv_sites: collapsed-paralog segments (half-open bp), each
    analysed sample's copies of them int8 [N, P] and the marker indices of their PSV sites (empty when the mode is off;
    PSV sites are also marked spurious, but a spurious site inside a segment need not be a PSV).
    """

    kind: np.ndarray = record_field("obs", axes=("V",), units="1", dtype="int8")
    start: np.ndarray = record_field("obs", axes=("V",), units="bp", dtype="int64")
    end: np.ndarray = record_field("obs", axes=("V",), units="bp", dtype="int64")
    target: np.ndarray = record_field("obs", axes=("V",), units="bp", dtype="int64")
    founder_carries: np.ndarray = record_field("obs", axes=("F2", "V"), units="1", dtype="bool")
    sample_carries: np.ndarray = record_field("obs", axes=("N", "2", "V"), units="1", dtype="bool")
    switch_offsets: np.ndarray = record_field("obs", axes=("gametes+1",), units="index", dtype="int64")
    switch_positions: np.ndarray = record_field("obs", axes=("switches",), units="bp", dtype="float64")
    paralog_offsets: np.ndarray = record_field("obs", axes=("V+1",), units="index", dtype="int64")
    paralog_sites: np.ndarray = record_field("obs", axes=("paralog",), units="index", dtype="int64")
    collapsed_start: np.ndarray = record_field(
        "obs", axes=("P",), units="bp", dtype="int64", default_factory=lambda: np.empty(0, np.int64)
    )
    collapsed_end: np.ndarray = record_field(
        "obs", axes=("P",), units="bp", dtype="int64", default_factory=lambda: np.empty(0, np.int64)
    )
    collapsed_copies: np.ndarray = record_field(
        "obs", axes=("N", "P"), units="1", dtype="int8", default_factory=lambda: np.empty((0, 0), np.int8)
    )
    collapsed_psv_sites: np.ndarray = record_field(
        "obs", axes=("psv",), units="index", dtype="int64", default_factory=lambda: np.empty(0, np.int64)
    )
    schema: int = schema_field(1)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def absent(self, positions: NDArray[np.int64]) -> NDArray[np.bool_]:
        """bool [N, L, 2]: analysed haplotype cells inside a deletion the haplotype carries."""
        positions = np.asarray(positions)
        out = np.zeros((self.sample_carries.shape[0], len(positions), 2), dtype=bool)
        for v in np.flatnonzero(self.kind == DELETION):
            lo, hi = np.searchsorted(positions, [self.start[v], self.end[v]])
            out[:, lo:hi, :] |= self.sample_carries[:, None, :, v]
        return out

    def deletion_intervals(
        self, positions: NDArray[np.int64]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
        """Compact (starts, ends, sample_carries_any [N, D]) for deletions on ``positions`` (no dense [N, L, 2])."""
        positions = np.asarray(positions)
        del_idx = np.flatnonzero(self.kind == DELETION)
        if not len(del_idx):
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.zeros((self.sample_carries.shape[0], 0), dtype=np.bool_),
            )
        starts = np.searchsorted(positions, self.start[del_idx]).astype(np.int64)
        ends = np.searchsorted(positions, self.end[del_idx]).astype(np.int64)
        carries = np.asarray(self.sample_carries[:, :, del_idx].any(axis=1), dtype=np.bool_)
        return starts, ends, carries

    def founder_absent(self, positions: NDArray[np.int64]) -> NDArray[np.bool_]:
        """bool [F2, L]: cross-founder haplotype cells inside a deletion that founder haplotype carries."""
        positions = np.asarray(positions)
        out = np.zeros((self.founder_carries.shape[0], len(positions)), dtype=bool)
        for v in np.flatnonzero(self.kind == DELETION):
            lo, hi = np.searchsorted(positions, [self.start[v], self.end[v]])
            out[:, lo:hi] |= self.founder_carries[:, v][:, None]
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Drawing a contig's variants and carriers
# ---------------------------------------------------------------------------------------------------------------------


def _fenwick_chmax(tree: list[int], idx: int, val: int) -> None:
    """Monotonic point max-update on a 1-indexed prefix-max Fenwick tree."""
    i = idx + 1
    n = len(tree)
    while i < n and val > tree[i]:
        tree[i] = val
        i += i & -i


def _fenwick_pmax(tree: list[int], idx: int) -> int:
    """Prefix maximum over ``[0, idx]`` (0 when ``idx < 0`` or unset)."""
    res = 0
    i = idx + 1
    while i > 0:
        v = tree[i]
        if v > res:
            res = v
        i -= i & -i
    return res


def _random_variants(model: StructureModel, rng, first_bp: int, last_bp: int):
    """Candidate variants in a fixed order (large inversions, misorders, small inversions, deletions, duplications);
    a candidate overlapping an accepted one is rejected, so the accepted set is a deterministic function of the
    stream."""
    length = last_bp - first_bp + 1
    mb = length / 1e6
    bound_hi = last_bp + 1
    # Draw every candidate first in the exact fixed RNG order (draws never depend on acceptance),
    # then filter via coordinate-compressed prefix-max Fenwick trees in O(V log V).
    order_cands: list[tuple[int, int, int, int]] = []
    del_cands: list[tuple[int, int]] = []
    dup_cands: list[tuple[int, int, int]] = []
    for _ in range(int(rng.poisson(model.inversion_rate))):
        span = int(round(length * rng.uniform(model.inversion_span_lo, model.inversion_span_hi)))
        start = first_bp + int(rng.integers(0, max(1, length - span)))
        end = start + span
        if first_bp <= start < end <= bound_hi:
            order_cands.append((INVERSION, start, end, 0))
    for _ in range(int(rng.poisson(model.misorder_rate_per_mb * mb))):
        size = max(1, int(math.ceil(rng.exponential(model.misorder_mean_bp))))
        start = first_bp + int(rng.integers(0, max(1, length - size)))
        kind = (REVERSED, MOVED, UNLINKED)[int(rng.integers(0, 3))]
        target = first_bp + int(rng.integers(0, length))
        end = start + size
        if first_bp <= start < end <= bound_hi:
            order_cands.append((kind, start, end, target if kind == MOVED else 0))
    for _ in range(int(rng.poisson(model.small_inversion_rate_per_mb * mb))):
        size = max(1, int(math.ceil(rng.exponential(model.small_inversion_mean_bp))))
        start = first_bp + int(rng.integers(0, max(1, length - size)))
        end = start + size
        if first_bp <= start < end <= bound_hi:
            order_cands.append((INVERSION, start, end, 0))
    for _ in range(int(rng.poisson(model.deletion_rate_per_mb * mb))):
        size = max(1, int(math.ceil(rng.exponential(model.deletion_mean_bp))))
        start = first_bp + int(rng.integers(0, max(1, length - size)))
        end = start + size
        if first_bp <= start < end <= bound_hi:
            del_cands.append((start, end))
    for _ in range(int(rng.poisson(model.duplication_rate_per_mb * mb))):
        size = max(1, int(math.ceil(rng.exponential(model.duplication_mean_bp))))
        start = first_bp + int(rng.integers(0, max(1, length - size)))
        dispersed = rng.random() < model.dispersed_fraction
        target = first_bp + int(rng.integers(0, length)) if dispersed else start + size
        end = start + size
        if first_bp <= start < end <= bound_hi:
            dup_cands.append((start, end, target))

    kinds: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    targets: list[int] = []
    order_bps_set: set[int] = set()
    if order_cands:
        o_coords_set: set[int] = set()
        for kind, start, end, target in order_cands:
            o_coords_set.add(start)
            o_coords_set.add(end)
            if kind == MOVED:
                o_coords_set.add(target)
        o_rank = {v: i for i, v in enumerate(sorted(o_coords_set))}
        order_max = [0] * (len(o_rank) + 1)
        moved_max = [0] * (len(o_rank) + 1)
        for kind, start, end, target in order_cands:
            lo = o_rank[start]
            hi = o_rank[end]
            # Overlap with any accepted [s, e) holds iff max_{s <= hi - 1} e > lo.
            if _fenwick_pmax(order_max, hi - 1) > lo:
                continue
            # Strictly enclosed moved target t (lo < t < hi) holds iff max_{t <= hi - 1} (t + 1) > lo + 1.
            if _fenwick_pmax(moved_max, hi - 1) > lo + 1:
                continue
            if kind == MOVED:
                if start <= target <= end:
                    continue
                t_rank = o_rank[target]
                if _fenwick_pmax(order_max, t_rank - 1) > t_rank:
                    continue
                _fenwick_chmax(moved_max, t_rank, t_rank + 1)
                order_bps_set.add(target)
            _fenwick_chmax(order_max, lo, hi)
            order_bps_set.add(start)
            order_bps_set.add(end)
            kinds.append(kind)
            starts.append(start)
            ends.append(end)
            targets.append(target)
    order_bps = sorted(order_bps_set)
    if del_cands or dup_cands:
        c_coords_set: set[int] = set()
        for start, end in del_cands:
            c_coords_set.add(start)
            c_coords_set.add(end)
        for start, end, _ in dup_cands:
            c_coords_set.add(start)
            c_coords_set.add(end)
        c_rank = {v: i for i, v in enumerate(sorted(c_coords_set))}
        content_max = [0] * (len(c_rank) + 1)
        del_pairs: list[tuple[int, int]] = []
        for start, end in del_cands:
            if order_bps:
                bp_idx = bisect_right(order_bps, start)
                if bp_idx < len(order_bps) and order_bps[bp_idx] < end:
                    continue
            lo = c_rank[start]
            hi = c_rank[end]
            if _fenwick_pmax(content_max, hi - 1) > lo:
                continue
            _fenwick_chmax(content_max, lo, hi)
            del_pairs.append((start, end))
            kinds.append(DELETION)
            starts.append(start)
            ends.append(end)
            targets.append(0)
        del_pairs.sort()
        del_starts = [s for s, _ in del_pairs]
        del_ends = [e for _, e in del_pairs]
        for start, end, target in dup_cands:
            if start < target < end:
                continue
            if order_bps:
                bp_idx = bisect_right(order_bps, start)
                if bp_idx < len(order_bps) and order_bps[bp_idx] < end:
                    continue
            lo = c_rank[start]
            hi = c_rank[end]
            if _fenwick_pmax(content_max, hi - 1) > lo:
                continue
            if del_starts:
                d_idx = bisect_right(del_starts, target) - 1
                if d_idx >= 0 and target < del_ends[d_idx]:
                    continue
            _fenwick_chmax(content_max, lo, hi)
            kinds.append(DUPLICATION)
            starts.append(start)
            ends.append(end)
            targets.append(target)
    return kinds, starts, ends, targets


_SV_DRAW_CHUNK = 65_536  # float64 draws per chunk (~512 KiB) when streaming carrier indicators


def _draw_bernoulli_columns(
    rng: np.random.Generator,
    total_sources: int,
    total_cols: int,
    selected_cols: np.ndarray,
    probability: float,
    *,
    chunk: int = _SV_DRAW_CHUNK,
) -> NDArray[np.bool_]:
    """bool[total_sources, len(selected_cols)] bit-identical to
    ``rng.random((total_sources, total_cols))[:, selected_cols] < probability`` in O(chunk) scratch."""
    m = len(selected_cols)
    if m == 0 or total_sources == 0 or probability <= 0.0:
        return np.zeros((total_sources, m), dtype=bool)
    if probability >= 1.0:
        return np.ones((total_sources, m), dtype=bool)
    out = np.empty((total_sources, m), dtype=bool)
    step = max(1, int(chunk))
    if m == total_cols and bool(
        selected_cols[0] == 0 and (m == 1 or np.all(selected_cols[1:] == selected_cols[:-1] + 1))
    ):
        for s in range(total_sources):
            for c0 in range(0, total_cols, step):
                c1 = min(total_cols, c0 + step)
                out[s, c0:c1] = rng.random(c1 - c0) < probability
        return out
    order = np.argsort(selected_cols, kind="stable")
    sorted_cols = selected_cols[order]
    chunks: list[tuple[int, np.ndarray | None, np.ndarray | None]] = []
    pos = 0
    for c0 in range(0, total_cols, step):
        c1 = min(total_cols, c0 + step)
        width = c1 - c0
        end = int(np.searchsorted(sorted_cols, c1, side="left"))
        if end > pos:
            chunks.append((width, sorted_cols[pos:end] - c0, order[pos:end]))
            pos = end
        else:
            chunks.append((width, None, None))
    last_active = max(idx for idx, (_w, src, _dst) in enumerate(chunks) if src is not None)
    for s in range(total_sources):
        row_chunks = chunks[: last_active + 1] if s == total_sources - 1 else chunks
        for width, src, dst in row_chunks:
            vals = rng.random(width)
            if src is not None:
                out[s, dst] = vals[src] < probability
    return out


def draw_structure(model: StructureModel, seed: int, contig: str, first_bp: int, last_bp: int, total_sources: int,
                   genealogy=None, *, copy_genealogy=None) -> ContigStructure:
    """Realise a contig's variants on the extent [first_bp, last_bp] and their carriers among ``total_sources`` stable
    source haplotypes. ``genealogy(anchors_bp, uniforms) -> bool [total_sources + 1, V]`` (the reference leaf last)
    gives derived states on the source genealogy; optional ``copy_genealogy`` places deletion/duplication mutations
    on non-reference branches; None: independent carriers with ``carrier_frequency``."""
    rng = sv_stream("simulation.sv", seed, contig)
    explicit = [v for v in model.variants if v.contig == contig]
    kinds = [KINDS.index(v.kind) for v in explicit]
    starts = [int(v.start) for v in explicit]
    ends = [int(v.end) for v in explicit]
    targets = [int(v.target) for v in explicit]
    for v in explicit:
        if not first_bp <= v.start < v.end <= last_bp + 1 or (KINDS.index(v.kind) in (DUPLICATION, MOVED) and not (
            first_bp <= v.target <= last_bp + 1
        )):
            raise SettingsError(f"{contig}: structural variant {v.kind} [{v.start}, {v.end}) lies outside the contig")
        if any(c >= total_sources for c in v.carriers):
            raise SettingsError(f"{contig}: structural variant carriers exceed the {total_sources} source haplotypes")
    if not explicit:
        kinds, starts, ends, targets = _random_variants(model, rng, first_bp, last_bp)
    order = np.argsort(np.asarray(starts, np.int64), kind="stable")
    kind = np.asarray(kinds, np.int8)[order] if kinds else np.empty(0, np.int8)
    start = np.asarray(starts, np.int64)[order] if starts else np.empty(0, np.int64)
    end = np.asarray(ends, np.int64)[order] if ends else np.empty(0, np.int64)
    target = np.asarray(targets, np.int64)[order] if targets else np.empty(0, np.int64)
    listed = [explicit[i].carriers for i in order] if explicit else [()] * len(kind)
    carriers = np.zeros((total_sources, len(kind)), dtype=bool)
    dup_anchor = np.where(target == end, end - 1, target)
    anchors = np.where(kind == DUPLICATION, dup_anchor, start).astype(np.int64)
    drawn = [v for v in range(len(kind)) if kind[v] in POLYMORPHIC and not listed[v]]
    # ``rng`` is strictly local and unused after this block, so skipping the unused (total_sources, V)
    # draw when ``genealogy is not None`` (or ``not drawn``) preserves every output bit-for-bit.
    if genealogy is not None and drawn:
        uniforms = rng.random(len(kind))
        if copy_genealogy is not None:
            inv_drawn = [v for v in drawn if kind[v] == INVERSION]
            cn_drawn = [v for v in drawn if kind[v] != INVERSION]
            if inv_drawn:
                derived = np.asarray(genealogy(anchors[inv_drawn], uniforms[inv_drawn]), dtype=bool)
                reference = derived[-1]
                for column, v in enumerate(inv_drawn):
                    carriers[:, v] = derived[:-1, column] ^ reference[column]
            if cn_drawn:
                derived = np.asarray(copy_genealogy(anchors[cn_drawn], uniforms[cn_drawn]), dtype=bool)
                reference = derived[-1]
                for column, v in enumerate(cn_drawn):
                    carriers[:, v] = derived[:-1, column] & ~reference[column]
        else:
            derived = np.asarray(genealogy(anchors[drawn], uniforms[drawn]), dtype=bool)
            reference = derived[-1]
            for column, v in enumerate(drawn):
                if kind[v] == INVERSION:
                    carriers[:, v] = derived[:-1, column] ^ reference[column]
                else:
                    # A deletion or duplication carried by the reference is sequence the other haplotypes lack or the
                    # reference holds: neither changes reference-axis calls, so only non-reference carriers count.
                    carriers[:, v] = derived[:-1, column] & ~reference[column]
    elif drawn:
        if 0.0 < model.carrier_frequency < 1.0:
            # Advance past the ``uniforms`` draws in bounded chunks to stay bit-identical to the genealogy draw offset.
            for c0 in range(0, len(kind), _SV_DRAW_CHUNK):
                rng.random(min(_SV_DRAW_CHUNK, len(kind) - c0))
        drawn_arr = np.asarray(drawn, dtype=np.int64)
        drawn_carriers = _draw_bernoulli_columns(rng, total_sources, len(kind), drawn_arr, model.carrier_frequency)
        if len(drawn) == len(kind):
            carriers = drawn_carriers
        else:
            carriers[:, drawn_arr] = drawn_carriers
    for v, listed_carriers in enumerate(listed):
        if listed_carriers:
            carriers[list(listed_carriers), v] = True
        if kind[v] not in POLYMORPHIC:
            carriers[:, v] = True
    return ContigStructure(
        contig, kind, start, end, target, carriers, int(seed), float(model.paralog_divergence), last_bp=int(last_bp)
    )


# ---------------------------------------------------------------------------------------------------------------------
# Meiosis
# ---------------------------------------------------------------------------------------------------------------------


def homologue_carriers(mosaic: Mosaic, structure: ContigStructure) -> NDArray[np.bool_]:
    """bool [V]: whether one haplotype (a Mosaic of stable source IDs) carries each variant, read at the anchors."""
    if not len(structure):
        return np.zeros(0, dtype=bool)
    sources = source_at(mosaic, structure.anchor.astype(np.float64))
    if np.any(sources < 0) or np.any(sources >= structure.carriers.shape[0]):
        raise InputError("a haplotype names a source outside the structure's carrier table")
    return structure.carriers[sources, np.arange(len(structure))]


def filter_crossovers(events, structure: ContigStructure, states: NDArray[np.bool_]) -> NDArray[np.float64]:
    """The released crossovers a viable gamete keeps, given both homologues' carriers ``states`` bool [2, V].

    A crossover at c lies inside [start, end) when start < c < end (c switches positions >= c). Deletions carried by
    either homologue drop every crossover inside; heterokaryotypic inversions drop an odd number of inside crossovers.
    """
    events = np.asarray(events, dtype=np.float64)
    if not len(events) or not len(structure):
        return events
    keep = np.ones(len(events), dtype=bool)
    del_idx = structure._del_idx
    if len(del_idx):
        # Deletions are sorted and pairwise disjoint, so one binary search locates the unique enclosing deletion.
        pos = np.searchsorted(structure._del_starts, events, side="left") - 1
        in_del = (pos >= 0) & (events < structure._del_ends[np.maximum(pos, 0)])
        if in_del.any():
            v = del_idx[pos[in_del]]
            carried = states[0, v] | states[1, v]
            keep[np.flatnonzero(in_del)[carried]] = False
    inv_idx = structure._inv_idx
    if len(inv_idx) and keep.any():
        # Inversions are sorted and pairwise disjoint; locate each kept event's unique enclosing inversion in O(log V).
        kept_pos = np.flatnonzero(keep)
        kept_ev = events[kept_pos]
        pos = np.searchsorted(structure._inv_starts, kept_ev, side="left") - 1
        in_inv = (pos >= 0) & (kept_ev < structure._inv_ends[np.maximum(pos, 0)])
        if in_inv.any():
            hit_i = pos[in_inv]
            hit_v = inv_idx[hit_i]
            het = states[0, hit_v] != states[1, hit_v]
            if het.any():
                _, inv_map, counts = np.unique(hit_i[het], return_inverse=True, return_counts=True)
                odd = (counts & 1)[inv_map].astype(bool)
                if odd.any():
                    keep[kept_pos[np.flatnonzero(in_inv)[np.flatnonzero(het)[odd]]]] = False
    return events[keep]


def _blocks(structure: ContigStructure, states: NDArray[np.bool_]):
    """Physical layout of the parent's chromosomes as blocks of the reference axis.

    Returns (lo float64[B] sorted, component int64[B], rank int64[B], reversed bool[B]); block b covers
    [lo[b], lo[b + 1]) and the first block starts at -inf. Component 0 is the contig; unlinked segment k is component
    k + 1 (its own chromosome)."""
    ord_idx = structure._ord_idx
    if not len(ord_idx):
        return (
            np.array([-np.inf], dtype=np.float64),
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.zeros(1, dtype=bool),
        )
    ord_kinds = structure.kind[ord_idx]
    ord_starts = structure.start[ord_idx].astype(np.float64)
    ord_ends = structure.end[ord_idx].astype(np.float64)
    moved_mask = ord_kinds == MOVED
    parts = [np.array([-np.inf], dtype=np.float64), ord_starts, ord_ends]
    if moved_mask.any():
        parts.append(structure.target[ord_idx[moved_mask]].astype(np.float64))
    lo = np.unique(np.concatenate(parts))
    ord_a = np.searchsorted(lo, ord_starts, side="left")
    ord_b = np.searchsorted(lo, ord_ends, side="left")
    component = np.zeros(len(lo), np.int64)
    reverse = np.zeros(len(lo), bool)
    anchor = lo.copy()
    unlinked = 0
    for k, a, b, v in zip(ord_kinds.tolist(), ord_a.tolist(), ord_b.tolist(), ord_idx.tolist(), strict=True):
        if k == INVERSION:
            if states[0, v] and states[1, v]:
                reverse[a:b] = True
        elif k == REVERSED:
            reverse[a:b] = True
        elif k == MOVED:
            anchor[a:b] = structure.target[v] - 0.5
        else:
            unlinked += 1
            component[a:b] = unlinked
    rank = np.empty(len(lo), np.int64)
    order = np.lexsort((lo, anchor, component))
    sorted_c = component[order]
    changes = np.flatnonzero(sorted_c[1:] != sorted_c[:-1]) + 1
    starts_c = np.r_[0, changes]
    stops_c = np.r_[changes, len(sorted_c)]
    rank[order] = np.arange(len(sorted_c), dtype=np.int64) - np.repeat(starts_c, stops_c - starts_c)
    return lo, component, rank, reverse


def _owners(points, cuts, layout, first, coins):
    """Homologue (0/1) of each reference point: the component's starting homologue plus the number of crossover cuts
    physically before the point, mod 2. Within a forward block a cut at c precedes points >= c; within a reversed block
    it precedes points < c (the chromosome is traversed backwards there)."""
    lo, component, rank, reverse = layout
    points = np.asarray(points, np.float64)
    cuts = np.asarray(cuts, np.float64)
    bp = np.searchsorted(lo, points, side="right") - 1
    comp_p = component[bp]
    start = np.where(comp_p == 0, first, np.asarray(coins, np.int64)[np.maximum(comp_p - 1, 0)]
                     if len(coins) else first)
    if not len(cuts) or not len(points):
        return start % 2
    bc = np.searchsorted(lo, cuts, side="right") - 1
    off_p = np.where(reverse[bp], -points, points)
    off_c = np.where(reverse[bc], -cuts, cuts)
    tie_c = np.where(reverse[bc], 2, 0)
    key_dtype = np.dtype([("c", np.int64), ("r", np.int64), ("o", np.float64), ("t", np.int8)])
    cut_keys = np.empty(len(cuts), dtype=key_dtype)
    cut_keys["c"] = component[bc]
    cut_keys["r"] = rank[bc]
    cut_keys["o"] = off_c
    cut_keys["t"] = tie_c
    cut_keys.sort()
    pt_keys = np.empty(len(points), dtype=key_dtype)
    pt_keys["c"] = comp_p
    pt_keys["r"] = rank[bp]
    pt_keys["o"] = off_p
    pt_keys["t"] = 1
    before_count = np.searchsorted(cut_keys, pt_keys, side="left") - np.searchsorted(cut_keys["c"], comp_p, side="left")
    return (start + before_count) % 2


def structured_transmit(parent, first: int, crossovers, new_flips, positions, structure: ContigStructure, coins=()):
    """transmit() under structure: returns (Mosaic, kept crossovers float64, reference-axis switches float64).

    ``crossovers``: the released draw (bp, sorted); ``coins``: one starting homologue per unlinked variant."""
    states = np.stack([homologue_carriers(parent[0], structure), homologue_carriers(parent[1], structure)])
    kept = filter_crossovers(crossovers, structure, states)
    layout = _blocks(structure, states)
    extent_start = float(min(parent[0].starts[0], parent[1].starts[0]))
    extent_end = (
        float(structure.last_bp)
        if structure.last_bp is not None
        else (float(positions[-1]) if positions is not None and len(positions) else None)
    )
    interior = layout[0][(layout[0] > extent_start) & np.isfinite(layout[0])]
    if extent_end is not None:
        interior = interior[interior <= extent_end]
    boundaries = np.unique(np.concatenate((parent[0].starts, parent[1].starts, kept, interior)))
    boundaries = boundaries[boundaries >= extent_start]
    if extent_end is not None:
        boundaries = boundaries[boundaries <= extent_end]
    owner = _owners(boundaries, kept, layout, first, coins)
    sources = np.empty(len(boundaries), dtype=np.int32)
    founders = np.empty(len(boundaries), dtype=np.int32)
    inherited = []
    for h, mosaic in enumerate(parent):
        mask = owner == h
        index = np.searchsorted(mosaic.starts, boundaries[mask], side="right") - 1
        sources[mask], founders[mask] = mosaic.source[index], mosaic.founder[index]
        if len(mosaic.flips):
            if positions is None:
                raise ValueError("marker positions are required to transmit flips")
            marker = np.asarray(positions)[mosaic.flips].astype(np.float64, copy=False)
            inherited.append(mosaic.flips[_owners(marker, kept, layout, first, coins) == h])
    switches = boundaries[1:][owner[1:] != owner[:-1]]
    keep = np.r_[True, (sources[1:] != sources[:-1]) | (founders[1:] != founders[:-1])]
    flips = np.concatenate(inherited) if inherited else np.empty(0, dtype=np.int64)
    flips = np.setxor1d(flips, np.asarray(new_flips, dtype=np.int64))
    return Mosaic(boundaries[keep], sources[keep], founders[keep], flips), kept, switches.astype(np.float64)


# ---------------------------------------------------------------------------------------------------------------------
# Reads and truth
# ---------------------------------------------------------------------------------------------------------------------


def haplotype_carriers(haplotypes, structure: ContigStructure) -> NDArray[np.bool_]:
    """bool [N, 2, V] for [N][2] Mosaic pairs."""
    return np.asarray([[homologue_carriers(h, structure) for h in pair] for pair in haplotypes], dtype=bool).reshape(
        len(haplotypes), 2, len(structure)
    )


def paralog_sites(structure: ContigStructure, positions: NDArray[np.int64]):
    """Per duplication, the marker indices inside [start, end) where the copy differs from its source (paralogous
    sequence variants), each site independently with probability paralog_divergence. Returns (offsets [V+1],
    sites)."""
    rng = sv_stream("simulation.sv", structure.seed, structure.contig, "paralog")
    offsets, parts = [0], []
    for v in range(len(structure)):
        if structure.kind[v] == DUPLICATION:
            lo, hi = np.searchsorted(positions, [structure.start[v], structure.end[v]])
            flip = rng.random(hi - lo) < structure.paralog_divergence
            parts.append(lo + np.flatnonzero(flip))
        else:
            parts.append(np.empty(0, np.int64))
        offsets.append(offsets[-1] + len(parts[-1]))
    return np.asarray(offsets, np.int64), (np.concatenate(parts).astype(np.int64) if parts else np.empty(0, np.int64))


def copy_alleles(offspring, structure: ContigStructure, positions, panel_alleles, panel_ids, paralog):
    """(present bool [N, 2, L], copies int8 [N, 2, L]) of the analysed haplotypes.

    present: False inside a deletion the haplotype carries. copies: -1, or the allele (REF/ALT coding) of the extra copy
    the haplotype carries at that marker: the source haplotype at the copy's location, read at [start, end), with the
    paralogous sites complemented."""
    N, L = len(offspring), len(positions)
    present = np.ones((N, 2, L), dtype=bool)
    copies = np.full((N, 2, L), -1, dtype=np.int8)
    if not len(structure) or N == 0 or L == 0:
        return present, copies
    offsets, sites = paralog
    anchors_f = structure.anchor.astype(np.float64)
    n_sources = structure.carriers.shape[0]
    cols = np.arange(len(structure))
    anchor_sources = np.empty((N, 2, len(structure)), dtype=np.int32)
    carries = np.empty((N, 2, len(structure)), dtype=bool)
    for i, pair in enumerate(offspring):
        for h, mosaic in enumerate(pair):
            sources = source_at(mosaic, anchors_f)
            if np.any(sources < 0) or np.any(sources >= n_sources):
                raise InputError("a haplotype names a source outside the structure's carrier table")
            anchor_sources[i, h] = sources
            carries[i, h] = structure.carriers[sources, cols]
    for v in range(len(structure)):
        lo, hi = np.searchsorted(positions, [structure.start[v], structure.end[v]])
        if hi <= lo:
            continue
        if structure.kind[v] == DELETION:
            present[:, :, lo:hi] &= ~carries[:, :, v, None]
        elif structure.kind[v] == DUPLICATION:
            flips = np.zeros(hi - lo, dtype=np.int8)
            flips[sites[offsets[v]:offsets[v + 1]] - lo] = 1
            for i, h in np.argwhere(carries[:, :, v]).tolist():
                source = int(anchor_sources[i, h, v])
                row = int(np.searchsorted(panel_ids, source))
                if row >= len(panel_ids) or panel_ids[row] != source:
                    # A source carried only between markers has no panel row: the copy then takes the source the
                    # homologue carries at the segment's first marker (always a panel row).
                    source = int(source_at(offspring[i][h], np.array([float(positions[lo])]))[0])
                    row = int(np.searchsorted(panel_ids, source))
                    if row >= len(panel_ids) or panel_ids[row] != source:
                        raise InputError("a duplication's copy names a source absent from the panel")
                copies[i, h, lo:hi] = panel_alleles[row, lo:hi] ^ flips
    return present, copies


@dataclass(frozen=True)
class StructureReads:
    """What the read samplers need: present bool [N, 2, L], copies int8 [N, 2, L] (copy_alleles) and the paralogous
    sites (paralog_sites)."""

    present: np.ndarray = record_field("obs", axes=("N", "2", "L"), dtype="bool")
    copies: np.ndarray = record_field("obs", axes=("N", "2", "L"), dtype="int8")
    paralog_offsets: np.ndarray = record_field("obs", axes=("V+1",), dtype="int64")
    paralog_sites: np.ndarray = record_field("obs", axes=("paralog",), dtype="int64")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


def _add_copy_reads(out, cells, rate, p_alt, error, rng, duplicate):
    """Add Poisson(rate) extra-copy reads (and their PCR duplicates when duplicate > 0) at ``cells``."""
    extra = rng.poisson(rate)
    alt = rng.binomial(extra, p_alt)
    out[cells, 0] += extra - alt
    out[cells, 1] += alt
    if duplicate:
        # Duplicates of the ALT-read and REF-read parents (Poisson splitting), each then with its own error.
        ratio = duplicate / (1.0 - duplicate)
        dup_alt, dup_ref = rng.poisson(ratio * alt), rng.poisson(ratio * (extra - alt))
        to_ref, to_alt = rng.binomial(dup_alt, error), rng.binomial(dup_ref, error)
        out[cells, 1] += dup_alt - to_ref + to_alt
        out[cells, 0] += dup_ref - to_alt + to_ref


def structural_counts(
    counts,
    alleles,
    present,
    copies,
    lam,
    error,
    rng,
    thin,
    duplicate=0.0,
    *,
    foreign_copies=None,
    foreign_lam=None,
    donor_copies=None,
    donor_lam=None,
):
    """Apply deletions and extra copies to one sample's sampled counts int64 [L, 2] (returned new).

    alleles int8 [2, L] (the homologues' sequence alleles), present bool [2, L], copies int8 [2, L], lam float64 [L]
    (expected reads of one own homologue copy at each marker), error (probability that a read reports the other allele).
    thin: the sampler did not know about deletions, so each sampled read is assigned to a homologue (1/2 each) and
    reads of an absent homologue are removed, the kept reads redrawn per homologue; otherwise the counts already
    exclude absent homologues. Each carried copy adds Poisson(lam) reads of its allele at error ``error``. duplicate:
    the library's PCR duplicate rate d; each copy read then has Poisson(d / (1 - d)) duplicates repeating its read
    (allele and error), plus their own independent errors (drawn after the copy reads, only when d > 0). Optional
    keyword arguments ``foreign_copies`` = (ref_copy_counts [L], alt_copy_counts [L]) with ``foreign_lam`` [L] and
    ``donor_copies`` [2, L] with ``donor_lam`` [L] add extra-copy reads from uniform foreign samples and a sequenced
    contamination donor respectively."""
    out = np.array(counts, dtype=np.int64, copy=True)
    if thin:
        cells = np.flatnonzero(~present.all(axis=0))
        if len(cells):
            total = out[cells].sum(axis=1)
            first = rng.binomial(total, 0.5)
            reads = np.stack((first, total - first))
            reads = np.where(present[:, cells], reads, 0)
            p_alt = np.where(alleles[:, cells] == 1, 1 - error, error)
            alt = rng.binomial(reads, p_alt).sum(axis=0)
            kept = reads.sum(axis=0)
            out[cells, 0], out[cells, 1] = kept - alt, alt
    for h in range(2):
        cells = np.flatnonzero((copies[h] >= 0) & (lam > 0))
        if len(cells):
            _add_copy_reads(
                out,
                cells,
                lam[cells],
                np.where(copies[h, cells] == 1, 1 - error, error),
                error,
                rng,
                duplicate,
            )
    if foreign_copies is not None and foreign_lam is not None:
        for allele_val, copy_counts in enumerate(foreign_copies):
            cells = np.flatnonzero((copy_counts > 0) & (foreign_lam > 0))
            if len(cells):
                p_alt = (1.0 - error) if allele_val == 1 else error
                _add_copy_reads(out, cells, foreign_lam[cells] * copy_counts[cells], p_alt, error, rng, duplicate)
    if donor_copies is not None and donor_lam is not None:
        for h in range(2):
            cells = np.flatnonzero((donor_copies[h] >= 0) & (donor_lam > 0))
            if len(cells):
                _add_copy_reads(
                    out,
                    cells,
                    donor_lam[cells],
                    np.where(donor_copies[h, cells] == 1, 1 - error, error),
                    error,
                    rng,
                    duplicate,
                )
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Collapsed paralogs (module docstring)
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CollapsedParalogs:
    """Collapsed segments of one contig: sorted disjoint half-open [start, end) and the stable source haplotypes that
    carry each segment's copy."""

    contig: str = record_field("obs", dtype="str")
    start: NDArray[np.int64] = record_field("obs", axes=("P",), units="bp", dtype="int64")
    end: NDArray[np.int64] = record_field("obs", axes=("P",), units="bp", dtype="int64")
    carriers: NDArray[np.bool_] = record_field("obs", axes=("S", "P"), dtype="bool")
    seed: int = record_field("obs", dtype="int")
    psv_share: float = record_field("obs", dtype="float64")
    schema: int = schema_field(1)

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", np.asarray(self.start, dtype=np.int64))
        object.__setattr__(self, "end", np.asarray(self.end, dtype=np.int64))
        object.__setattr__(self, "carriers", np.asarray(self.carriers, dtype=bool))
        P = len(self.start)
        if self.end.shape != (P,) or self.carriers.ndim != 2 or self.carriers.shape[1] != P:
            raise InputError("collapsed-paralog axes do not agree")
        if np.any(self.end <= self.start) or np.any(self.start[1:] < self.end[:-1]):
            raise InputError("collapsed segments must be sorted, disjoint and non-empty")
        freeze_record_arrays(self)

    def __len__(self) -> int:
        return len(self.start)

    def index(self, positions: NDArray[np.int64]) -> NDArray[np.int64]:
        """int64 [L]: the segment holding each position, -1 outside every segment."""
        positions = np.asarray(positions, dtype=np.int64)
        j = np.searchsorted(self.start, positions, side="right") - 1
        inside = (j >= 0) & (positions < self.end[np.maximum(j, 0)]) if len(self) else np.zeros(len(positions), bool)
        return np.where(inside, j, -1).astype(np.int64)


def draw_collapsed(model: StructureModel, seed: int, contig: str, first_bp: int, last_bp: int,
                   total_sources: int) -> CollapsedParalogs | None:
    """The contig's collapsed segments and their carriers (module docstring); None when the model or the mode is off,
    without creating a stream."""
    if not model.enabled or not model.collapsed_fraction:
        return None
    rng = sv_stream("simulation.sv.collapsed", seed, contig)
    extent = last_bp - first_bp + 1
    n = int(rng.poisson(model.collapsed_fraction * extent / model.collapsed_mean_bp))
    starts = first_bp + rng.integers(0, extent, size=n)
    lengths = np.maximum(1, np.rint(rng.exponential(model.collapsed_mean_bp, size=n))).astype(np.int64)
    kept, kept_end, last_end = [], [], first_bp
    for i in np.argsort(starts, kind="stable"):
        a, b = int(starts[i]), min(int(starts[i] + lengths[i]), last_bp + 1)
        if a >= last_end and b > a:
            kept.append(int(i))
            kept_end.append(b)
            last_end = b
    kept = np.asarray(kept, np.int64)
    # Filter overlaps before drawing carriers; stream ``rng.random`` in bounded chunks matching the
    # original C-order ``(total_sources, n)`` draw layout so outputs stay bit-identical without the float64 tensor.
    carriers = _draw_bernoulli_columns(rng, total_sources, n, kept, model.collapsed_carrier_frequency)
    return CollapsedParalogs(contig, starts[kept].astype(np.int64), np.asarray(kept_end, np.int64), carriers,
                             int(seed), float(model.collapsed_psv_share))


def collapsed_psv_sites(collapsed: CollapsedParalogs, positions: NDArray[np.int64]) -> NDArray[np.bool_]:
    """bool [L]: the written sites that are paralogous sequence variants (each site inside a segment with probability
    psv_share, from the contig's own PSV stream)."""
    rng = sv_stream("simulation.sv.collapsed", collapsed.seed, collapsed.contig, "psv")
    draws = rng.random(len(positions))
    return (collapsed.index(positions) >= 0) & (draws < collapsed.psv_share)


def collapsed_copies(offspring, collapsed: CollapsedParalogs) -> NDArray[np.int8]:
    """int8 [N, P]: copies of each segment a sample carries (0-2), read from each homologue's source haplotype at the
    segment's start."""
    copies = np.zeros((len(offspring), len(collapsed)), dtype=np.int8)
    if not len(collapsed):
        return copies
    anchors = collapsed.start.astype(np.float64)
    columns = np.arange(len(collapsed))
    for i, pair in enumerate(offspring):
        for mosaic in pair:
            sources = source_at(mosaic, anchors)
            if np.any(sources < 0) or np.any(sources >= collapsed.carriers.shape[0]):
                raise InputError("a haplotype names a source outside the collapsed-paralog carrier table")
            copies[i] += collapsed.carriers[sources, columns]
    return copies
