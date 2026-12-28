"""Structural variation of experimental crosses in half-open reference bp.

Carriers are inherited from the source at an anchor, even between markers.
An exchange is a physical crossover. A switch is a change of parental
homologue in reference order. A gamete records both, including exchanges
that leave no change at adjacent markers.
"""

from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np

from .stocks import draw_crossovers, inherit

_FIXED = ("reversed", "moved", "unlinked")
_ORDER = ("inversion", *_FIXED)
_CONTENT = ("deletion", "duplication")

# Cichlid generating assumptions. The large inversion rate is per contig
# (five across 22 chromosomes), with spans as fractions of its bp extent.
# Smaller changes have Poisson intensities per Mb and mean lengths in bp.
_DEFAULTS = dict(
    inversion_rate=5 / 22, inversion_span_lo=0.45, inversion_span_hi=0.65,
    small_inversion_rate_per_mb=0, small_inversion_mean_bp=10_000,
    deletion_rate_per_mb=40, deletion_mean_bp=3_000,
    duplication_rate_per_mb=5, duplication_mean_bp=2_000,
    misorder_rate_per_mb=0.012, misorder_mean_bp=500_000,
    dispersed_fraction=0.5, paralog_divergence=0.02, carrier_frequency=0.5,
    collapsed_fraction=0, collapsed_mean_bp=5_000,
    collapsed_psv_share=0.02, collapsed_carrier_frequency=1,
)


def _settings(options):
    if not isinstance(options, dict) or options.keys() - _DEFAULTS.keys() - {"enabled", "preset", "variants"}:
        raise ValueError("expected a dictionary of known structure options")
    preset = options.get("preset", "")
    enabled = options.get("enabled", bool(preset))
    if preset not in ("", "cichlid") or not isinstance(enabled, bool):
        raise ValueError("structure needs a boolean enabled flag or the cichlid preset")
    params = {}
    for name, default in _DEFAULTS.items():
        x = options.get(name, default)
        if not isinstance(x, Real) or isinstance(x, bool) or not isfinite(x):
            raise ValueError(f"structure {name} must be finite")
        if name.endswith("_mean_bp"):
            valid = x >= 1
        elif "_rate" in name:
            valid = x >= 0
        else:
            valid = 0 <= x <= 1 and not (name == "collapsed_fraction" and x == 1)
        if not valid:
            raise ValueError(f"structure {name} out of range")
        params[name] = float(x)
    if not 0 < params["inversion_span_lo"] <= params["inversion_span_hi"] < 1:
        raise ValueError("expected 0 < inversion_span_lo <= inversion_span_hi < 1")
    return enabled, params


def _records(options):
    rows = options.get("variants", ())
    if not isinstance(rows, (list, tuple)):
        raise ValueError("structure variants must be a list of records")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("contig"), str) or not row["contig"]:
            raise ValueError("each structural variant needs a contig")
        yield row


def split_structure(options, contigs):
    """Group explicit variants once before dispatching independent contigs."""
    _settings(options)
    groups = {name: dict(options, variants=[]) for name in contigs}
    for row in _records(options):
        if row["contig"] not in groups:
            raise ValueError("structural variant names an unknown contig")
        groups[row["contig"]]["variants"].append(row)
    return groups


@dataclass(frozen=True, slots=True)
class Variant:
    """One half-open [start, end) interval. A moved piece precedes target."""

    kind: str
    start: int
    end: int
    target: int = 0

    @property
    def anchor(self):
        if self.kind == "duplication":
            return self.end - 1 if self.target == self.end else self.target
        return self.start


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _explicit(row, axis, sources):
    kind = row.get("kind")
    if row.keys() - {"contig", "kind", "start", "end", "target", "carriers"} or kind not in _ORDER + _CONTENT:
        raise ValueError("unknown structural variant field or kind")
    start, end, target = row.get("start"), row.get("end"), row.get("target", 0)
    if not all(_integer(x) and x >= 0 for x in (start, end, target)):
        raise ValueError("use nonnegative integer bp for structural variants")
    if not axis.first <= start < end <= axis.last + 1:
        raise ValueError(f"{kind} outside contig or empty")
    if kind in ("moved", "duplication") and not axis.first <= target <= axis.last + 1:
        raise ValueError(f"{kind} requires a target on the contig")
    listed = row.get("carriers", ())
    if (not isinstance(listed, (tuple, list)) or any(not _integer(i) or not 0 <= i < sources for i in listed)
            or len(set(listed)) != len(listed)):
        raise ValueError("carriers must be distinct source haplotype indices")
    if listed and kind in _FIXED:
        raise ValueError("reference misorder applies to all copies, omit carriers")
    return Variant(kind, int(start), int(end), int(target)), tuple(listed)


def _candidates(axis, p, rng):
    """Independent candidate draws. Later acceptance cannot alter these laws."""
    length = axis.last - axis.first + 1
    for family in ("inversion", "misorder", "small_inversion", *_CONTENT):
        if family == "inversion":
            n = rng.poisson(p["inversion_rate"])
            spans = rng.uniform(p["inversion_span_lo"], p["inversion_span_hi"], n)
            sizes = np.rint(length * spans)
        else:
            n = rng.poisson(length / 1e6 * p[family + "_rate_per_mb"])
            sizes = np.maximum(1, np.ceil(rng.exponential(p[family + "_mean_bp"], n)))
        sizes = sizes[(sizes > 0) & (sizes <= length)].astype(np.int64)
        if not sizes.size:
            continue
        # High is exclusive. An end at last+1 covers the final base.
        starts = rng.integers(axis.first, axis.last - sizes + 2)
        for start, size in zip(starts.tolist(), sizes.tolist(), strict=True):
            end = start + size
            kind = "inversion" if family == "small_inversion" else family
            target = 0
            if kind == "misorder":
                kind = _FIXED[rng.integers(3)]
                if kind == "moved":
                    target = int(rng.integers(axis.first, axis.last + 1))
            elif kind == "duplication":
                target = end
                if rng.random() < p["dispersed_fraction"]:
                    target = int(rng.integers(axis.first, axis.last + 1))
            yield Variant(kind, start, end, target)


class _Intervals:
    """Fenwick prefix maxima over candidate coordinates, O(V) space.

    An interval overlaps [a,b) iff some start < b has end > a.
    The same query at a=b tests strict containment of a point.
    """

    def __init__(self, coordinates):
        self.bp = coordinates
        self.ends = [-1] * (len(coordinates) + 1)

    def add(self, start, end):
        i = bisect_left(self.bp, start) + 1
        while i < len(self.ends):
            self.ends[i] = max(self.ends[i], end)
            i += i & -i

    def overlaps(self, start, end):
        i = bisect_left(self.bp, end)
        while i:
            if self.ends[i] > start:
                return True
            i -= i & -i
        return False


def _layout(candidates, explicit):
    """Keep candidates in draw priority, or reject a conflicting explicit set."""
    coordinates = sorted({x for v in candidates for x in (v.start, v.end, v.target)})
    order, breaks, content, deletions = (_Intervals(coordinates) for _ in range(4))
    accepted = []
    # Acceptance depends on prior survivors. Resolve order before content,
    # and all deletions before testing the location of any extra copy.
    for v in sorted(candidates, key=lambda v: (v.kind in _CONTENT, v.kind == "duplication")):
        s, e, t = v.start, v.end, v.target
        intervals = order if v.kind in _ORDER else content
        if intervals.overlaps(s, e):
            error = "overlapping order or content variants"
        elif breaks.overlaps(s, e):
            error = "variant straddles an order breakpoint"
        elif v.kind == "moved" and (s <= t <= e or order.overlaps(t, t)):
            error = "moved target inside an order variant or at its own boundary"
        elif v.kind == "duplication" and (s < t < e or deletions.overlaps(v.anchor, v.anchor + 1)):
            error = "duplication target inside itself or a deletion"
        else:
            accepted.append(v)
            intervals.add(s, e)
            if v.kind in _ORDER:
                breaks.add(s, s)
                breaks.add(e, e)
                if v.kind == "moved":
                    breaks.add(t, t)
            elif v.kind == "deletion":
                deletions.add(s, e)
            continue
        if explicit:
            raise ValueError(error)
    return tuple(sorted(accepted, key=lambda v: v.start))


def _bernoulli(sources, n, probability, rng):
    """Draw a source-by-variant table with one row of float scratch."""
    if probability in (0, 1):
        return np.full((sources, n), bool(probability))
    result = np.empty((sources, n), bool)
    for row in result:
        row[:] = rng.random(n) < probability
    return result


def explicit_layout(options, axis, sources):
    """Validate deterministic layout constraints before drawing carriers."""
    rows = [_explicit(row, axis, sources) for row in _records(options) if row["contig"] == axis.contig]
    return (_layout([v for v, _ in rows], True) if rows else ()), dict(rows)


def make_structure(axis, sources, options, rng, *, carriers=None):
    """Realize one contig, returning None when disabled.

    sources counts stable haploid copies, excluding the reference. A caller
    with a genealogy supplies carriers(sorted_anchor_bp, exclude_reference)
    returning bool[sources, anchors] already relative to the reference.
    For copy changes it must exclude all branches ancestral to the reference.
    Otherwise each source carries each polymorphism independently.
    """
    if not _integer(sources) or not 0 < sources <= np.iinfo(np.int32).max:
        raise ValueError("expected a positive number of source haplotypes fitting int32")
    enabled, p = _settings(options)
    variants, listed = explicit_layout(options, axis, sources)
    if not enabled:
        return None
    if not listed:
        variants = _layout(list(_candidates(axis, p, rng)), False)

    anchor = np.array([v.anchor for v in variants], np.int64)
    table = np.zeros((sources, len(variants)), bool)
    drawn = {False: [], True: []}
    for j, v in enumerate(variants):
        if v.kind in _FIXED:
            table[:, j] = True
        elif listed.get(v):
            table[list(listed[v]), j] = True
        else:
            drawn[v.kind in _CONTENT].append(j)
    for exclude, ids in drawn.items():
        if not ids:
            continue
        if carriers is None:
            table[:, ids] = _bernoulli(sources, len(ids), p["carrier_frequency"], rng)
        else:
            # A dispersed insertion after the final base inherits the
            # terminal tree. Preserve the actual target in the record.
            order = np.asarray(ids)[np.argsort(anchor[ids], kind="stable")]
            result = np.asarray(carriers(np.minimum(anchor[order], axis.last), exclude))
            if result.dtype != bool or result.shape != (sources, len(ids)):
                raise ValueError("expected boolean carrier states per source and anchor")
            table[:, order] = result
    return Structure(axis, variants, anchor, table, p)


def _source(path, anchors, n):
    starts, labels = path
    source = labels[starts.searchsorted(anchors, side="right") - 1]
    if np.any(source < 0) or np.any(source >= n):
        raise ValueError("source outside the structural carrier table")
    return source


def _odd_switches(first_bp, initial, boundaries, events):
    # Each switch toggles. A cut on a structural boundary can cancel
    # another toggle. At first_bp absorb the net toggle into the initial.
    positions, counts = np.unique(np.concatenate((boundaries, events)), return_counts=True)
    switches = positions[counts % 2 == 1]
    if switches.size and switches[0] == first_bp:
        initial ^= 1
        switches = switches[1:]
    return int(initial), events, switches


class Structure:
    """One contig's variants, int64 anchors and bool[source, variant] carrier states.

    Treat the realized structure and parental paths as read-only. A path has
    float64 segment starts in reference bp and int32 source labels active
    from each start, including the first bp. All meioses use fresh streams.
    """

    def __init__(self, axis, variants, anchor, table, params):
        self.variants = variants
        self.anchor = anchor
        self.carriers = table
        self._params = params
        self._start = np.array([v.start for v in variants], np.int64)
        self._end = np.array([v.end for v in variants], np.int64)
        self._deletions, self._duplications, self._inversions = (
            np.array([j for j, v in enumerate(variants) if v.kind == kind], np.int64)
            for kind in (*_CONTENT, "inversion")
        )
        self._del_starts = self._start[self._deletions]
        self._inv_starts = self._start[self._inversions]
        # No order breakpoint is interior to another order interval.
        # Consequently every rearranged interval occupies exactly one block.
        pieces = {v.start: v for v in variants if v.kind in _ORDER}
        edges = {axis.first, *pieces, *(v.end for v in pieces.values())}
        edges.update(v.target for v in pieces.values() if v.kind == "moved")
        starts = sorted(edges - {axis.last + 1})
        self._blocks = np.array(starts, np.float64)
        self._reversed = np.zeros(len(starts), bool)
        linked, unlinked = [], []
        for i, bp in enumerate(starts):
            v = pieces.get(bp)
            if v and v.kind == "unlinked":
                unlinked.append(i)
            elif v and v.kind == "moved":
                linked.append((v.target, 0, i))
            else:
                linked.append((bp, 1, i))
                self._reversed[i] = v is not None and v.kind == "reversed"
        self._linked = np.array([i for _, _, i in sorted(linked)], np.int64)
        self._unlinked = np.array(unlinked, np.int64)
        self._inv_blocks = self._blocks.searchsorted(self._inv_starts)

    def carries(self, path):
        """Carriage bool[V] for one homologue on the full variant axis."""
        sources = _source(path, self.anchor, len(self.carriers))
        return self.carriers[sources, np.arange(len(self.variants))]

    def copy_sources(self, path):
        """Duplication donors int32[V], -1 elsewhere. Retain these in a compact panel."""
        ids = self._duplications
        sources = _source(path, self.anchor[ids], len(self.carriers))
        result = np.full(len(self.variants), -1, np.int32)
        result[ids] = np.where(self.carriers[sources, ids], sources, -1)
        return result

    def _states(self, pair, ids):
        anchors = self.anchor[ids]
        return tuple(self.carriers[_source(path, anchors, len(self.carriers)), ids] for path in pair)

    def _viable(self, pair, events):
        """Deletions act before the odd-exchange rule for an inversion loop."""
        for ids, starts in ((self._deletions, self._del_starts), (self._inversions, self._inv_starts)):
            if not events.size or not ids.size:
                continue
            # A cut exactly at either boundary survives the interior filter.
            index = starts.searchsorted(events) - 1
            hit = np.flatnonzero((index >= 0) & (events < self._end[ids[index]]))
            if not hit.size:
                continue
            # Inspect only hit intervals, even on deletion-rich chromosomes.
            touched, group, count = np.unique(ids[index[hit]], return_inverse=True, return_counts=True)
            a, b = self._states(pair, touched)
            reject = a | b if ids is self._deletions else (a != b) & (count % 2 == 1)
            events = np.delete(events, hit[reject[group]])
        return events

    def _track(self, pair, first, events, coins):
        """Walk linked blocks in physical order, then emit changes in reference order."""
        kept = self._viable(pair, events)
        if not kept.size and not len(coins):
            return first, kept, kept
        if self._blocks.size == 1 and not len(coins) and not self._reversed[0] and not self._inversions.size:
            if kept[0] > self._blocks[0] and np.all(kept[1:] > kept[:-1]):
                return first, kept, kept
        # Each block toggles its outgoing copy iff it contains an odd number
        # of retained cuts. Independent chromosomes have their own initial.
        parity = np.diff(kept.searchsorted(self._blocks), append=kept.size) % 2
        incoming = np.empty(len(parity), np.int64)
        linked = self._linked
        if linked.size:
            incoming[linked[0]] = first
            incoming[linked[1:]] = first ^ np.bitwise_xor.accumulate(parity[linked[:-1]])
        incoming[self._unlinked] = coins
        # For a backwards block, physical exit is the reference entry.
        # Interior cuts still toggle at the same reference coordinates.
        reverse = self._reversed
        if self._inversions.size:
            a, b = self._states(pair, self._inversions)
            reverse = reverse.copy()
            reverse[self._inv_blocks] = a & b
        entering = incoming ^ (parity * reverse)
        leaving = entering ^ parity
        boundaries = self._blocks[1:][leaving[:-1] != entering[1:]]
        return _odd_switches(self._blocks[0], entering[0], boundaries, kept)

    def transmission(self, pair, axis, rng):
        """Return first reference copy, retained exchanges and reference switches.

        Both sorted event arrays are in continuous reference bp. A switch at
        x applies to x and above. Only exchanges count physical crossovers.
        """
        first, events = draw_crossovers(axis, rng)
        coins = rng.integers(2, size=len(self._unlinked))
        return self._track(pair, first, events, coins)

    def gamete(self, pair, axis, rng):
        """Mutation-free stock gamete on the stable source-copy axis."""
        first, _, changes = self.transmission(pair, axis, rng)
        return inherit(pair, first, changes)

    def _markers(self, positions_bp, ids):
        """Flatten disjoint content intervals to marker indices and counts."""
        lo = np.searchsorted(positions_bp, self._start[ids])
        counts = np.searchsorted(positions_bp, self._end[ids]) - lo
        # Each range starts at lo[i] instead of the preceding cumulative
        # marker count. Concatenation visits just the markers in the ranges.
        shifts = np.repeat(lo - (counts.cumsum() - counts), counts)
        return np.arange(len(shifts), dtype=np.int64) + shifts, counts

    def paralog_sites(self, positions_bp, rng):
        """Shared divergence at duplicated markers. Return offsets[V+1], sites in marker indices."""
        sites, counts = self._markers(positions_bp, self._duplications)
        hits = np.flatnonzero(rng.random(len(sites)) < self._params["paralog_divergence"])
        offsets = np.zeros(len(self.variants) + 1, np.int64)
        offsets[1 + self._duplications] = counts
        return hits.searchsorted(offsets.cumsum()), sites[hits]

    def copies(self, path, positions_bp, alleles, paralog, *, source_ids=None, out=None):
        """Return primary presence bool[L] and extra alleles int8[L], -1 if absent.

        Supply increasing marker bp, the binary source panel [H,L] and
        paralog_sites for these markers. For a compact panel, source_ids
        identifies each retained row in the original source table. For
        many copies, pass output views initialized to True and -1.
        """
        if out is None:
            out = np.ones(len(positions_bp), bool), np.full(len(positions_bp), -1, np.int8)
        present, extra = out
        sources = _source(path, self.anchor, len(self.carriers))
        carries = self.carriers[sources, np.arange(len(self.variants))]
        deleted = self._deletions[carries[self._deletions]]
        if deleted.size:
            sites, _ = self._markers(positions_bp, deleted)
            present[sites] = False
        copied = self._duplications[carries[self._duplications]]
        if copied.size:
            sites, counts = self._markers(positions_bp, copied)
            rows = sources[copied]
            if source_ids is not None:
                row = np.full(len(self.carriers), -1, np.int32)
                row[source_ids] = np.arange(len(source_ids))
                rows = row[rows]
            if np.any(((rows < 0) | (rows >= len(alleles))) & (counts > 0)):
                raise ValueError("a duplication anchor source is missing from the panel")
            extra[sites] = alleles[np.repeat(rows, counts), sites]
            _, flips = paralog
            extra[flips[extra[flips] >= 0]] ^= 1
        return present, extra

    def collapsed(self, axis, rng):
        """Draw independently carried collapsed segments, or None for a zero fraction."""
        p = self._params
        fraction = p["collapsed_fraction"]
        if not fraction:
            return None
        mean = p["collapsed_mean_bp"]
        n = rng.poisson(fraction * (axis.last - axis.first + 1) / mean)
        starts = np.sort(rng.integers(axis.first, axis.last + 1, size=n))
        sizes = np.maximum(1, np.rint(rng.exponential(mean, n)))
        # Lengths are iid independent of sorted starts. Greedy acceptance
        # depends on the end of the most recent accepted segment.
        kept, stops = [], []
        limit = axis.first
        for bp, size in zip(starts.tolist(), sizes.tolist(), strict=True):
            if bp >= limit:
                limit = bp + int(min(size, axis.last + 1 - bp))
                kept.append(bp)
                stops.append(limit)
        table = _bernoulli(len(self.carriers), len(kept), p["collapsed_carrier_frequency"], rng)
        return Collapsed(np.asarray(kept, np.int64), np.asarray(stops, np.int64), table, p["collapsed_psv_share"])


@dataclass(frozen=True)
class Collapsed:
    """Disjoint collapsed intervals [start, end) and bool[source, segment] carriage.

    Copy number follows the source at each segment start. The caller sets
    every source to REF and marks the site spurious wherever psv_sites is
    true. Only the extra locus carries ALT there. Else it carries the
    ancestral allele, which may differ from the reference.
    """

    start: np.ndarray
    end: np.ndarray
    carriers: np.ndarray
    _psv_share: float

    def index(self, positions_bp):
        """Segment index by marker, -1 outside collapsed intervals."""
        index = self.start.searchsorted(positions_bp, side="right") - 1
        if len(self.end):
            index[positions_bp >= self.end[index]] = -1
        return index

    def psv_sites(self, positions_bp, rng):
        """Paralogous sequence variant flags bool[L] on the marker grid."""
        return (self.index(positions_bp) >= 0) & (rng.random(len(positions_bp)) < self._psv_share)

    def copies(self, pair):
        """Inherited extra copies int8[P] (0, 1 or 2) for one diploid."""
        result = np.zeros(len(self.start), np.int8)
        ids = np.arange(len(self.start))
        for path in pair:
            result += self.carriers[_source(path, self.start, len(self.carriers)), ids]
        return result
