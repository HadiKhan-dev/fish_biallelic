"""Inputs the family-phase stage reads from the painting product: bins, tie boundaries and coverage.

tie_boundaries finds the marker boundaries where the painting's track order was set by a tie rather than data: a
sample whose order is not anchored by a linked parent or by enough children
releases its phase sets broken there. Inside an abstention gap whose cross-gap orientation is supported (both flanks
released and distinguishable, a strict ordered continuation, both phase solves agreeing; guarded_gaps) the scan reads
the painting's decoded classes instead of the abstention. paint_parity gives the painting's allele order at phased
heterozygotes from its label posterior (local-phase withholding, 4.36). Coverage is the span of every component in
which a sample was painted (eligible); recombination decodes meioses inside coverage only. A component without painted
sites uses EMPTY_COMPONENT_BIN_SITES-site bins over its panel positions.
"""

from __future__ import annotations

import numpy as np

from ...contracts.painting import PaintedChunk, TrackStatus, coalesce_chunks
from ...core.errors import InvariantError
from ...core.positions import coordinate_order, insertion_indices
from .parameters import EMPTY_COMPONENT_BIN_SITES


def component_bin_edges(painted, panel_positions):
    """Half-open bp bin edges of a component: its painting bins, or the empty-component fallback."""
    if len(painted.bins.edges) > 1:
        return np.asarray(painted.bins.edges, dtype=np.int64)
    source = np.asarray(panel_positions, dtype=np.int64)
    return np.r_[source[::EMPTY_COMPONENT_BIN_SITES], source[-1] + 1]


def _track_changes(before, after, local_keys, bin_index, n_classes, class_of):
    """(label changes, allele-visible changes) of one track across a chunk boundary.

    ``before``/``after`` are released candidate row sets (() = unknown). A track keeps a row iff the sets
    intersect; it keeps its alleles iff some members' classes share a local key below ``n_classes`` in the bin
    before or after the boundary. O(K).
    """
    if not before or not after:
        changed = int(bool(before) != bool(after))
        return changed, changed
    if set(before).intersection(after):
        return 0, 0
    marked = set()
    for row in before:
        for shared_bin in (bin_index - 1, bin_index):
            key = int(local_keys[shared_bin, class_of[row]])
            if key < n_classes:
                marked.add((shared_bin, key))
    for row in after:
        for shared_bin in (bin_index - 1, bin_index):
            key = int(local_keys[shared_bin, class_of[row]])
            if key < n_classes and (shared_bin, key) in marked:
                return 1, 0
    return 1, 1


def _decoded_releases(painted):
    """(member sets extended by every anchored class's rows, per-state status, label and member id) of the painting's
    decoded classes: an anchored singleton class is SINGLETON_NAMED, a larger one POOLED_EQUIVALENCE, an unanchored
    class UNANCHORED_TRAJECTORY and BACKGROUND (state C) BACKGROUND, the last two with no candidate rows."""
    classes = painted.states.classes
    anchored = np.any(np.asarray(painted.states.named_alleles) >= 0, axis=1)
    sets = list(painted.member_sets)
    index = {rows: i for i, rows in enumerate(sets)}
    n_states = len(classes) + 1
    status = np.full(n_states, TrackStatus.BACKGROUND, dtype=np.uint8)
    labels = np.full(n_states, -1, dtype=np.int32)
    members = np.zeros(n_states, dtype=np.int32)
    for state, rows in enumerate(classes):
        if not anchored[state]:
            status[state] = TrackStatus.UNANCHORED_TRAJECTORY
            continue
        rows = tuple(int(row) for row in rows)
        if rows not in index:
            index[rows] = len(sets)
            sets.append(rows)
        members[state] = index[rows]
        status[state] = TrackStatus.SINGLETON_NAMED if len(rows) == 1 else TrackStatus.POOLED_EQUIVALENCE
        labels[state] = rows[0] if len(rows) == 1 else -1
    return tuple(sets), status, labels, members


def paint_parity(painted, sample, calls, undetermined, site_bin, panel_cols, state_alleles):
    """int8 [L_r]: at each phased heterozygote of ``calls`` (int8 [L_r, 2]; ``undetermined`` bool [L_r]) the allele
    order the painting gives it relative to the call, 1 where the painting's track 0 carries the call's second allele,
    0 where it carries the first, -1 where the painting gives no order (local-phase withholding, FP20; 4.36).

    The painting's label posterior instead of its release: each stored top faithful pair {x, y} of the site's bin
    (pair_states / pair_masses) is placed on the decoded tracks (``paths``) by the order that keeps more of the decoded
    pair (an equal count leaves it unplaced), and is comparable where its two placed states' alleles (``state_alleles``
    int8 [S, L_c], the common allele of a state's rows, -1 unknown; columns ``panel_cols``) are known and differ. The
    site takes the order that carries a strict majority of the bin's whole posterior mass; unplaced and incomparable
    pairs and the remainder (1 - the stored top masses) carry no order and count against both. Products without the
    pair masses read the released singleton tracks. O(L_r P).
    """
    g0, g1 = np.asarray(calls).T
    phased = (g0 >= 0) & (g1 >= 0) & (g0 != g1) & ~np.asarray(undetermined)
    out = np.full(len(site_bin), -1, dtype=np.int8)
    idx = np.flatnonzero(phased)
    if not len(idx):
        return out
    if getattr(painted, "paths", None) is None or getattr(painted, "pair_masses", None) is None:
        singleton = np.asarray([rows[0] if len(rows) == 1 else -1 for rows in painted.member_sets], dtype=np.intp)
        a, b = singleton[np.asarray(painted.member_ids[sample])][:, site_bin[idx]]
        cols = np.asarray(panel_cols, dtype=np.int64)[idx]
        a0, a1 = painted.panel_inference[a, cols], painted.panel_inference[b, cols]
        comparable = (a >= 0) & (b >= 0) & (a0 >= 0) & (a1 >= 0) & (a0 != a1)
        out[idx] = np.where(comparable, (a0 != g0[idx]).astype(np.int8), np.int8(-1))
        return out
    # Place top pairs once per bin [B, P], then gather only phased heterozygote sites (A29-P07: ~7x faster, bit-identical).
    d0 = np.asarray(painted.paths[sample, 0], dtype=np.int64)[:, None]
    d1 = np.asarray(painted.paths[sample, 1], dtype=np.int64)[:, None]
    pairs = np.asarray(painted.pair_states[sample], dtype=np.int64)
    x, y = pairs[..., 0], pairs[..., 1]
    direct = (x == d0).astype(np.int8) + (y == d1)
    swapped = (y == d0).astype(np.int8) + (x == d1)
    first_b = np.where(direct > swapped, x, y)
    second_b = np.where(direct > swapped, y, x)
    placed_b = direct != swapped
    sb = np.asarray(site_bin, dtype=np.int64)[idx]
    first = first_b[sb]
    second = second_b[sb]
    placed = placed_b[sb]
    masses = np.asarray(painted.pair_masses[sample], dtype=np.float64)[sb]
    columns = np.asarray(panel_cols, dtype=np.int64)[idx, None]
    a0, a1 = state_alleles[first, columns], state_alleles[second, columns]
    comparable = placed & (a0 >= 0) & (a1 >= 0) & (a0 != a1)
    g0_s = g0[idx, None]
    second_first = np.where(comparable & (a0 != g0_s), masses, 0.0).sum(axis=1)
    first_first = np.where(comparable & (a0 == g0_s), masses, 0.0).sum(axis=1)
    out[idx] = np.where(second_first > 0.5, np.int8(1), np.where(first_first > 0.5, np.int8(0), np.int8(-1)))
    return out


def paint_parity_scores(painted, sample, calls, undetermined, site_bin, panel_cols, state_probs):
    """(w_same, w_swap) float64 [L_r]: continuous painting-posterior parity masses at phased heterozygotes (D10-25).

    Eliminates the site-level ``> 0.5`` majority cliff and uses continuous per-class allele probabilities
    ``state_probs = (p_ref, p_alt)`` (``_state_allele_probs``, D10-06) so pooled classes with mixed rows and
    partial posterior masses contribute smoothly to bin-level parity evidence. Exact mirror, REF/ALT, and call-swap
    symmetries; ``O(L_r P)``. Products without ``paths``/``pair_masses`` fall back cleanly to released singletons.
    """
    n_sites = len(site_bin)
    w_same = np.zeros(n_sites, dtype=np.float64)
    w_swap = np.zeros(n_sites, dtype=np.float64)
    g0, g1 = np.asarray(calls).T
    phased = (g0 >= 0) & (g1 >= 0) & (g0 != g1) & ~np.asarray(undetermined)
    idx = np.flatnonzero(phased)
    if not len(idx):
        return w_same, w_swap
    if getattr(painted, "paths", None) is None or getattr(painted, "pair_masses", None) is None:
        singleton = np.asarray([rows[0] if len(rows) == 1 else -1 for rows in painted.member_sets], dtype=np.intp)
        a, b = singleton[np.asarray(painted.member_ids[sample])][:, site_bin[idx]]
        cols = np.asarray(panel_cols, dtype=np.int64)[idx]
        a0, a1 = painted.panel_inference[a, cols], painted.panel_inference[b, cols]
        comparable = (a >= 0) & (b >= 0) & (a0 >= 0) & (a1 >= 0) & (a0 != a1)
        w_same[idx] = np.where(comparable & (a0 == g0[idx]), 1.0, 0.0)
        w_swap[idx] = np.where(comparable & (a0 != g0[idx]), 1.0, 0.0)
        return w_same, w_swap
    p_ref, p_alt = state_probs
    d0 = np.asarray(painted.paths[sample, 0], dtype=np.int64)[:, None]
    d1 = np.asarray(painted.paths[sample, 1], dtype=np.int64)[:, None]
    pairs = np.asarray(painted.pair_states[sample], dtype=np.int64)
    x, y = pairs[..., 0], pairs[..., 1]
    direct = (x == d0).astype(np.int8) + (y == d1)
    swapped = (y == d0).astype(np.int8) + (x == d1)
    first_b = np.where(direct > swapped, x, y)
    second_b = np.where(direct > swapped, y, x)
    placed_b = direct != swapped
    sb = np.asarray(site_bin, dtype=np.int64)[idx]
    first = first_b[sb]
    second = second_b[sb]
    placed = placed_b[sb]
    masses = np.where(placed, np.asarray(painted.pair_masses[sample], dtype=np.float64)[sb], 0.0)
    columns = np.asarray(panel_cols, dtype=np.int64)[idx, None]
    r0 = p_ref[first, columns]
    a0 = p_alt[first, columns]
    r1 = p_ref[second, columns]
    a1 = p_alt[second, columns]
    p_01 = r0 * a1
    p_10 = a0 * r1
    is_01 = g0[idx, None] == 0
    w_same[idx] = (masses * np.where(is_01, p_01, p_10)).sum(axis=1)
    w_swap[idx] = (masses * np.where(is_01, p_10, p_01)).sum(axis=1)
    return w_same, w_swap


def _require_solves(painted, solves):
    """Refuse anything but the component's two phase solves (default and mirror), each a label path [N, 2, B]: an
    omitted or extra solve would change which gaps both solves support (4.34 review B #2)."""
    if solves is None or len(solves) != 2:
        raise InvariantError("guarded tie boundaries need exactly the default and the mirror phase solves")
    shape = np.asarray(painted.status).shape
    for labels in solves:
        if np.shape(labels) != shape:
            raise InvariantError(f"a phase solve's label paths {np.shape(labels)} differ from the painting's {shape}")


def guarded_gaps(painted, sample, solves):
    """bool[B]: the bins of ``sample`` where the tie scan reads the decoded classes (FP11, 4.34 / H14).

    A gap is a maximal run of bins where either track is locally unresolved or in a switch interval
    (LOW_POSTERIOR_ABSTENTION, LOCAL_ALLELE_EQUIVALENCE, or SWITCH_INTERVAL) and neither track is BACKGROUND,
    UNANCHORED_TRAJECTORY, or INELIGIBLE_NO_EVIDENCE (homozygous SINGLETON_NAMED bins are also never included). Its decoded classes replace the released ambiguity only when the gap's cross-gap orientation
    is strictly supported: it is inside the component (a non-gap bin on each side); both tracks of both flank bins
    are released with candidate rows and the two tracks of each flank share no row (the copies are distinguishable);
    the flank-to-flank ordered continuation is strict (the direct track pairing keeps a different number of
    candidate-row continuities than the swapped one); and every phase solve in ``solves`` (default and mirror label
    paths X int [N, 2, B]; for linked samples their family chains) continues the flank tracks in that same
    orientation, its homologue labels carrying the flank tracks' rows one way and not the other. Every other gap
    keeps its released tracks, so its boundaries are scanned as before. Even inside a bridged gap, replacing the
    run with ``painted.paths`` still passes through ``coalesce_chunks`` and ``tie_boundaries``, so any genuine
    switch or homozygous tie inside the decoded path still emits a forced break.
    """
    _require_solves(painted, solves)
    status = np.asarray(painted.status[sample])
    unresolved0 = (
        (status[0] == TrackStatus.LOW_POSTERIOR_ABSTENTION)
        | (status[0] == TrackStatus.LOCAL_ALLELE_EQUIVALENCE)
        | (status[0] == TrackStatus.SWITCH_INTERVAL)
    )
    unresolved1 = (
        (status[1] == TrackStatus.LOW_POSTERIOR_ABSTENTION)
        | (status[1] == TrackStatus.LOCAL_ALLELE_EQUIVALENCE)
        | (status[1] == TrackStatus.SWITCH_INTERVAL)
    )
    # Never bridge over bins carrying BACKGROUND, UNANCHORED_TRAJECTORY, or INELIGIBLE_NO_EVIDENCE on either track.
    blocked = (
        (status[0] == TrackStatus.BACKGROUND)
        | (status[1] == TrackStatus.BACKGROUND)
        | (status[0] == TrackStatus.UNANCHORED_TRAJECTORY)
        | (status[1] == TrackStatus.UNANCHORED_TRAJECTORY)
        | (status[0] == TrackStatus.INELIGIBLE_NO_EVIDENCE)
        | (status[1] == TrackStatus.INELIGIBLE_NO_EVIDENCE)
    )
    low = (unresolved0 | unresolved1) & ~blocked
    n_bins = len(low)
    fill = np.zeros(n_bins, dtype=bool)
    if not low.any() or not painted.eligible[sample]:
        return fill
    sets = painted.member_sets
    ids = np.asarray(painted.member_ids[sample])
    state_rows = [frozenset(int(row) for row in rows) for rows in painted.states.classes] + [frozenset()]
    starts = np.flatnonzero(low & ~np.r_[False, low[:-1]])
    stops = np.flatnonzero(low & ~np.r_[low[1:], False]) + 1
    for g0, g1 in zip(starts.tolist(), stops.tolist(), strict=True):
        if g0 == 0 or g1 >= n_bins:
            continue
        left = [frozenset(sets[int(ids[track, g0 - 1])]) for track in (0, 1)]
        right = [frozenset(sets[int(ids[track, g1])]) for track in (0, 1)]
        if not all(left) or not all(right) or left[0] & left[1] or right[0] & right[1]:
            continue
        direct = int(not left[0] & right[0]) + int(not left[1] & right[1])
        swapped = int(not left[0] & right[1]) + int(not left[1] & right[0])
        if direct == swapped:
            continue
        preferred = direct < swapped
        supported = True
        for labels in solves:
            path = np.asarray(labels[sample])
            at_left = [[bool(state_rows[int(path[h, g0 - 1])] & left[t]) for t in (0, 1)] for h in (0, 1)]
            at_right = [[bool(state_rows[int(path[h, g1])] & right[t]) for t in (0, 1)] for h in (0, 1)]
            keeps = (at_left[0][0] and at_right[0][0] and at_left[1][1] and at_right[1][1]) or (
                at_left[0][1] and at_right[0][1] and at_left[1][0] and at_right[1][0]
            )
            crosses = (at_left[0][0] and at_right[0][1] and at_left[1][1] and at_right[1][0]) or (
                at_left[0][1] and at_right[0][0] and at_left[1][0] and at_right[1][1]
            )
            if keeps == crosses or keeps != preferred:
                supported = False
                break
        if supported:
            fill[g0:g1] = True
    return fill


def tie_boundaries(painting, positions, samples, *, map_work=map, solves=None):
    """{sample: int64 marker boundaries (i = between sites i and i + 1) where a painting tie set the track order}.

    Diploid painting emissions are symmetric in track order and the label transitions after a boundary are
    invariant to swapping both tracks, so the track order after a released chunk boundary (painting
    ComponentPainting.chunks) is a tie whenever the ordered and the swapped continuation change equally: tracks
    are compared by their released candidate rows and, among equal label changes, by allele-visible changes
    (local allele-class keys); a boundary is a tie unless the scaffold's continuation is lexicographically
    strictly better than the swapped one.

    ``solves``: the component's two phase solves' label paths (default and mirror, X int [N, 2, B]; exactly two, one
    painted component only; InvariantError otherwise). With them and the painting's decoded pair path (PhasePainting.paths), the tracks inside each guarded
    abstention gap (guarded_gaps) are the decoded classes before the scan; the candidates, the direct-versus-swapped
    criterion and every other boundary are unchanged.
    """
    pos = np.asarray(positions, dtype=np.int64)
    found = {int(sample): [] for sample in samples}
    if solves is not None and len(painting) != 1:
        raise InvariantError("guarded tie boundaries read the solves of one painted component")
    if solves is not None and not len(solves) == 2:
        _require_solves(painting[0], solves)
    active = [c for c in painting if len(c.bins.edges) > 1]
    all_edges = np.concatenate([c.bins.edges for c in active]) if active else np.empty(0, dtype=np.int64)
    marker_index = insertion_indices(pos, all_edges)
    base = 0
    for painted in active:
        edges = np.asarray(painted.bins.edges, dtype=np.int64)
        edge_index = {int(bp): i for i, bp in enumerate(edges)}
        edge_markers = marker_index[base:base + len(edges)]
        base += len(edges)
        local_keys = np.asarray(painted.local_keys)
        classes = painted.states.classes
        n_classes = len(classes)
        class_of = {int(row): index for index, members in enumerate(classes) for row in members}
        decoded = getattr(painted, "paths", None)
        if solves is not None:
            _require_solves(painted, solves)
        guarded = solves is not None and decoded is not None
        if guarded:
            member_sets, state_status, state_labels, state_members = _decoded_releases(painted)
        else:
            member_sets = painted.member_sets

        def sample_tracks(sample):
            """(labels, classes, status, member ids) [2, B] of the sample, guarded gaps decoded."""
            tracks = (painted.labels[sample], painted.classes[sample], painted.status[sample],
                      painted.member_ids[sample])
            if not guarded:
                return tracks
            fill = guarded_gaps(painted, sample, solves)
            if not fill.any():
                return tracks
            path = np.asarray(decoded[sample], dtype=np.int64)[:, fill]
            labels, classes_, status, members = (np.array(grid, copy=True) for grid in tracks)
            labels[:, fill] = state_labels[path]
            classes_[:, fill] = path
            status[:, fill] = state_status[path]
            members[:, fill] = state_members[path]
            return labels, classes_, status, members

        def sample_boundaries(sample):
            boundaries = []
            chunks = (
                coalesce_chunks(painted.bins.edges, *sample_tracks(sample), member_sets)
                if painted.eligible[sample]
                else []
            )
            for left, right in zip(chunks[:-1], chunks[1:], strict=False):
                b = edge_index[right.start]
                direct, crossed = (
                    tuple(
                        map(
                            sum,
                            zip(
                                *(
                                    _track_changes(
                                        left.members[track],
                                        right.members[1 - track if swapped else track],
                                        local_keys,
                                        b,
                                        n_classes,
                                        class_of,
                                    )
                                    for track in (0, 1)
                                ),
                                strict=False,
                            ),
                        )
                    )
                    for swapped in (False, True)
                )
                if direct < crossed:
                    continue
                index = int(edge_markers[b])
                if 0 < index < len(pos):
                    boundaries.append(index - 1)
            return boundaries

        for sample, boundaries in zip(found, map_work(sample_boundaries, found), strict=True):
            found[sample].extend(boundaries)
    result = {}
    for sample, values in found.items():
        ordered = np.sort(np.asarray(values, dtype=np.int64), kind="stable")
        result[sample] = ordered[np.r_[True, ordered[1:] != ordered[:-1]]] if values else ordered
    return result


def tie_break_bins(
    painting, positions: np.ndarray, parents: np.ndarray, bin_edges: np.ndarray, *, boundaries=None
) -> tuple[set[int], ...]:
    """Internal phase bins at painting ties, only for samples without a linked parent."""
    if boundaries is None:
        boundaries = tie_boundaries(painting, positions, range(len(parents)))
    n_bins = len(bin_edges) - 1
    result = []
    for sample in range(len(parents)):
        starts = np.asarray(positions)[np.asarray(boundaries[sample], dtype=np.int64) + 1]
        bins = insertion_indices(bin_edges, starts, right=True) - 1
        result.append({int(b) for b in bins if 0 < b < n_bins} if np.all(parents[sample] < 0) else set())
    return tuple(result)


def coverage(painting, positions, samples):
    """(coverage int64 [R, 2] site ranges [start, stop), offsets int64 [N + 1]): each sample's painted spans."""
    pos = np.asarray(positions, dtype=np.int64)
    spans = [[] for _ in range(samples)]
    for painted in painting:
        edges = np.asarray(painted.bins.edges, dtype=np.int64)
        if len(edges) <= 1:
            continue
        for sample in np.flatnonzero(np.asarray(painted.eligible, dtype=bool)):
            spans[sample].append((int(edges[0]), int(edges[-1])))
    ranges, offsets = [], [0]
    for sample_spans in spans:
        merged = []
        starts = np.asarray([s[0] for s in sample_spans], dtype=np.int64)
        for slot in coordinate_order(starts):
            left, right = sample_spans[slot]
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        span = insertion_indices(pos, np.asarray(merged, dtype=np.int64).ravel())
        for a, b in span.reshape(-1, 2):
            if b > a:
                ranges.append((int(a), int(b)))
        offsets.append(len(ranges))
    return np.asarray(ranges, dtype=np.int64).reshape(-1, 2), np.asarray(offsets, dtype=np.int64)


__all__ = [
    "PaintedChunk", "component_bin_edges", "guarded_gaps", "paint_parity", "paint_parity_scores", "tie_boundaries",
    "tie_break_bins", "coverage",
]
