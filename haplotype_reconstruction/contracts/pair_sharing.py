"""Pairwise founder sharing: a pure view of released paintings (PR20), and its product view.

Per pair of samples and painting bin, the founder rows the two samples' released tracks share: 0, 1 or 2, the
multiset intersection of their two named rows, counted only where all four tracks are SINGLETON_NAMED. Every other
bin of the pair is classified by why it is not counted. Lengths are the bins' Morgans on the working map. Rows are
component-local, and both samples of a pair share the component's bins and panel, so no row identity across
components or label-continuity links is needed. Pure NumPy views: no I/O, storage or scheduling; nothing here feeds
back into any stage.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
from typing import Any, ClassVar

from numba import prange
import numpy as np
from numpy.typing import NDArray

from ..core.errors import InvariantError
from ..core.kernels import bounded_team, kernel, ro_view
from .genetic_map import ChromosomeGeneticMap
from .painting import ComponentPainting, Painting, TrackStatus
from .roles import freeze_record_arrays, record_field

__all__ = [
    "NAMED",
    "CANDIDATES",
    "UNIDENTIFIED",
    "ABSTAINED",
    "TRACK_CATEGORY",
    "LENGTHS",
    "PairSharing",
    "bin_morgans",
    "component_pair_lengths",
    "contig_pair_lengths",
    "pair_index",
]

# Why a track does or does not name one founder row; a pair-bin takes the largest code of its four tracks.
NAMED = 0  # SINGLETON_NAMED: one founder row
CANDIDATES = 1  # pooled or local allele equivalence, or a switch inside the bin: a set of candidate rows
UNIDENTIFIED = 2  # background (outside the panel) or a class with no called allele
ABSTAINED = 3  # no evidence or low posterior: the painting makes no call

TRACK_CATEGORY = np.zeros(len(TrackStatus), dtype=np.uint8)
TRACK_CATEGORY[TrackStatus.INELIGIBLE_NO_EVIDENCE] = ABSTAINED
TRACK_CATEGORY[TrackStatus.LOW_POSTERIOR_ABSTENTION] = ABSTAINED
TRACK_CATEGORY[TrackStatus.SINGLETON_NAMED] = NAMED
TRACK_CATEGORY[TrackStatus.POOLED_EQUIVALENCE] = CANDIDATES
TRACK_CATEGORY[TrackStatus.BACKGROUND] = UNIDENTIFIED
TRACK_CATEGORY[TrackStatus.UNANCHORED_TRAJECTORY] = UNIDENTIFIED
TRACK_CATEGORY[TrackStatus.LOCAL_ALLELE_EQUIVALENCE] = CANDIDATES
TRACK_CATEGORY[TrackStatus.SWITCH_INTERVAL] = CANDIDATES
TRACK_CATEGORY.flags.writeable = False

# Columns of the per-pair length arrays (Morgans): jointly named length sharing 0, 1 and 2 founder rows, then the
# painted length not counted, by the pair-bin's category.
LENGTHS = ("shared0", "shared1", "shared2", "candidates", "unidentified", "abstained")


def pair_index(n_samples: int) -> NDArray[np.int64]:
    """int64[P, 2] the pairs (i, j), i < j, in the row-major order of every per-pair array; P = N(N-1)/2."""
    first, second = np.triu_indices(n_samples, 1)
    return np.stack((first, second), axis=1).astype(np.int64)


def bin_morgans(edges: NDArray[np.int64], genetic_map: ChromosomeGeneticMap) -> NDArray[np.float64]:
    """float64[B] the working-map length of each bin [edges[b], edges[b + 1]) (Morgans; fallback rate off-map)."""
    return np.diff(np.asarray(genetic_map.cumulative_morgans(np.asarray(edges, dtype=np.float64)), dtype=np.float64))


_PAIR_WORKSPACE_BYTES = 64 << 20  # bin-tile cap for (cat, low, high) per sample-bin


@kernel(overloads="u8[2]:ro, i32[2]:ro, i32[2]:ro, f64[1]:ro, f64[2]", cache=True, parallel=True, nogil=True)
def _component_pair_lengths_kernel(cat: Any, low: Any, high: Any, weights: Any, out: Any) -> None:
    """Accumulate per-pair sharing lengths directly into 6 float64 accumulators per pair without pair-bin scratch."""
    n_samples = cat.shape[0]
    n_bins = cat.shape[1]
    n_pairs = (n_samples * (n_samples - 1)) // 2
    b_lin = 2 * n_samples - 1
    for p in prange(n_pairs):
        # Exact inverse of row_start(i) = i * (2*n_samples - 1 - i) // 2.
        disc = float(b_lin) * float(b_lin) - 8.0 * float(p)
        if disc < 0.0:
            disc = 0.0
        i = int(0.5 * (float(b_lin) - math.sqrt(disc)))
        if i < 0:
            i = 0
        elif i >= n_samples - 1:
            i = n_samples - 2
        while i > 0 and (i * (b_lin - i)) // 2 > p:
            i -= 1
        while i + 1 < n_samples - 1 and ((i + 1) * (b_lin - (i + 1))) // 2 <= p:
            i += 1
        j = i + 1 + (p - (i * (b_lin - i)) // 2)
        cat_i = cat[i]
        low_i = low[i]
        high_i = high[i]
        cat_j = cat[j]
        low_j = low[j]
        high_j = high[j]
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        a4 = 0.0
        a5 = 0.0
        for b in range(n_bins):
            ci = cat_i[b]
            cj = cat_j[b]
            pc = ci if ci >= cj else cj
            w = weights[b]
            if pc == 0:
                li = low_i[b]
                hi = high_i[b]
                lj = low_j[b]
                hj = high_j[b]
                straight = (li == lj) + (hi == hj)
                crossed = (hi == lj) + (li == hj)
                idx = straight if straight >= crossed else crossed
                if idx == 0:
                    a0 += w
                elif idx == 1:
                    a1 += w
                else:
                    a2 += w
            elif pc == 1:
                a3 += w
            elif pc == 2:
                a4 += w
            else:
                a5 += w
        out[p, 0] += a0
        out[p, 1] += a1
        out[p, 2] += a2
        out[p, 3] += a3
        out[p, 4] += a4
        out[p, 5] += a5


def component_pair_lengths(
    component: ComponentPainting, weights: NDArray[np.float64], out: NDArray[np.float64]
) -> None:
    """Add one component's per-pair lengths (``weights`` float64[B] per bin) to ``out`` float64[P, 6].

    Bin-tiled single-pass parallel kernel over all pairs (i, j > i): O(N^2 B) work with zero pair-bin scratch
    and bounded bin-tile workspace (<= ``_PAIR_WORKSPACE_BYTES``). Each pair accumulates directly into 6 float64
    scalar registers (shared 0/1/2 when all four tracks are named, else the pair's worst non-named category).
    """
    n_samples, _, n_bins = component.labels.shape
    if n_bins == 0 or n_samples < 2:
        return
    n_pairs = n_samples * (n_samples - 1) // 2
    if weights.shape != (n_bins,) or out.shape != (n_pairs, len(LENGTHS)):
        raise InvariantError("pair-sharing weights or output do not match the component")
    w_arr = np.asarray(weights, dtype=np.float64)
    budget = max(1, int(_PAIR_WORKSPACE_BYTES))
    # Bin tile holds category (uint8, 1 B) + low/high (int32, 8 B) per sample-bin.
    tile_cell_bytes = 9
    bin_chunk = max(1, min(n_bins, budget // max(1, n_samples * tile_cell_bytes)))
    direct_out = out.dtype == np.float64 and out.flags.c_contiguous and out.flags.writeable
    target = out if direct_out else np.zeros(out.shape, dtype=np.float64)
    for b0 in range(0, n_bins, bin_chunk):
        b1 = min(n_bins, b0 + bin_chunk)
        bw = b1 - b0
        status_b0 = component.status[:, 0, b0:b1]
        status_b1 = component.status[:, 1, b0:b1]
        cat_b = np.ascontiguousarray(np.maximum(TRACK_CATEGORY[status_b0], TRACK_CATEGORY[status_b1]), dtype=np.uint8)
        lbl_b0 = component.labels[:, 0, b0:b1]
        lbl_b1 = component.labels[:, 1, b0:b1]
        low_b = np.ascontiguousarray(np.minimum(lbl_b0, lbl_b1), dtype=np.int32)
        high_b = np.ascontiguousarray(np.maximum(lbl_b0, lbl_b1), dtype=np.int32)
        w_b = np.ascontiguousarray(w_arr[b0:b1], dtype=np.float64)
        with bounded_team(max(1, min(n_pairs, (n_pairs * bw) // 4096))):
            _component_pair_lengths_kernel(ro_view(cat_b), ro_view(low_b), ro_view(high_b), ro_view(w_b), target)
    if not direct_out:
        out += target


def contig_pair_lengths(painting: Painting, genetic_map: ChromosomeGeneticMap) -> NDArray[np.float64]:
    """float64[P, 6] per-pair lengths (Morgans, columns LENGTHS) of one painted contig, summed over its components."""
    n_samples = len(painting.sample_ids)
    out = np.zeros((n_samples * (n_samples - 1) // 2, len(LENGTHS)), dtype=np.float64)
    for component in painting.components:
        component_pair_lengths(component, bin_morgans(component.bins.edges, genetic_map), out)
    return out


@dataclass(frozen=True)
class PairSharing:
    """Founder sharing of every sample pair over ``contigs`` (a view computed from released paintings; never stored).

    lengths: float64[P, 6] Morgans per pair (i, j), i < j in ``sample_ids`` order (:func:`pair_index`), columns
        LENGTHS: jointly named length on which the pair shares 0, 1 and 2 founder rows; painted length not counted
        because a track names candidate rows, is unidentified, or abstains (the pair's worst track).
    """

    __payload_view__: ClassVar[bool] = True
    sample_ids: tuple[str, ...] = record_field("obs", stored=False)
    contigs: tuple[str, ...] = record_field("obs", stored=False)
    lengths: NDArray[np.float64] = record_field("report", units="Morgans", stored=False)

    def __post_init__(self) -> None:
        n_samples = len(self.sample_ids)
        if self.lengths.shape != (n_samples * (n_samples - 1) // 2, len(LENGTHS)):
            raise InvariantError("pair-sharing lengths do not match the sample axis")
        freeze_record_arrays(self)

    @classmethod
    def total(cls, parts: Iterable[PairSharing]) -> PairSharing | None:
        """The sum over parts (in their order) with one sample axis and distinct contigs; None for no parts.

        Parts are consumed one at a time, so a generator keeps one contig's arrays alive besides the running sum.
        """
        sample_ids: tuple[str, ...] | None = None
        contigs: list[str] = []
        lengths = None
        for part in parts:
            if sample_ids is None:
                sample_ids, lengths = part.sample_ids, np.array(part.lengths, dtype=np.float64)
            elif part.sample_ids != sample_ids:
                raise InvariantError("pair-sharing parts have different sample axes")
            else:
                lengths += part.lengths
            contigs.extend(part.contigs)
        if sample_ids is None or lengths is None:
            return None
        if len(set(contigs)) != len(contigs):
            raise InvariantError("pair-sharing parts repeat a contig")
        return cls(sample_ids, tuple(contigs), lengths)

    def pairs(self) -> NDArray[np.int64]:
        """int64[P, 2] sample indices (i, j), i < j, of each row."""
        return pair_index(len(self.sample_ids))

    def named_morgans(self) -> NDArray[np.float64]:
        """float64[P] jointly named length (Morgans): the denominator of the shares."""
        return self.lengths[:, :3].sum(axis=1)

    def painted_morgans(self) -> NDArray[np.float64]:
        """float64[P] painted length (Morgans); the same for every pair of one painting."""
        return self.lengths.sum(axis=1)

    def shares(self) -> NDArray[np.float64]:
        """float64[P, 3] IBD0, IBD1 and IBD2 shares of the jointly named length; NaN where it is zero."""
        named = self.named_morgans()
        out = np.full((len(named), 3), np.nan)
        np.divide(self.lengths[:, :3], named[:, None], out=out, where=named[:, None] > 0)
        return out

    def coverage(self) -> NDArray[np.float64]:
        """float64[P, 4] shares of the painted length: jointly named, candidates, unidentified, abstained (sum 1;
        NaN where nothing is painted)."""
        painted = self.painted_morgans()
        out = np.full((len(painted), 4), np.nan)
        counted = np.column_stack((self.named_morgans(), self.lengths[:, 3:]))
        np.divide(counted, painted[:, None], out=out, where=painted[:, None] > 0)
        return out
