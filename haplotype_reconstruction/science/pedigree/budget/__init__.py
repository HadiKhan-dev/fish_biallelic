"""Calibrated pedigree release from allele support along painted founder trajectories."""

import numpy as np

from ....core.kernels import bounded_team
from .cluster import EDGE_NAMES as EDGE_NAMES  # re-exported for stages.pedigree.model_data
from .cluster import NAMES as SIB_NAMES  # noqa: F401
from .cluster import signatures
from .directional import NAMES as DIRECTIONAL_NAMES  # noqa: F401
from .directional import error_rates
from .graph_release import (
    RELEASE_ERROR,
    _competing_risk,
    _incompatible_pair_risk,
    _raw_zero_risks,
    _risk_to_edge_prob,
    decide,
    exposure_from_tables,
    paths,
)
from .lineage import refine
from .mapped import ranks
from .nonpair_scoring import COLUMNS as SECONDARY_COLUMNS  # noqa: F401
from .nonpair_scoring import PREDICTOR_NAMES as TRANSMIT_NAMES  # noqa: F401
from .pair_scoring import NAMES as PAIR_NAMES  # noqa: F401
from .parameters import (
    ER_COVERAGE,
    KIND_PAIR,
    KIND_PARTIAL,
    KIND_SINGLE,
    KIND_UNRESOLVED,
    KIND_ZERO,
    TRIO_SCAN_CANDIDATE_CAP,
    X_SINGLE_DONOR,
)
from .parameters import MODEL_SCHEMA_VERSION as MODEL_SCHEMA_VERSION
from .preprocessing import occupancy
from .preprocessing import reduced as reduced  # re-exported for legacy direct callers
from .scan import BOUNDS, TYPES, Claims, direction_conflicts, observed
from .scan import scan as _scan_panel
from .second_set import JOINT_NAMES as JOINT_NAMES
from .second_set import release as release_sets
from .similarity import validate_evidence

__all__ = ["BOUNDS", "TYPES", "Claims", "predict", "RELEASE_ERROR"]


def _resolve_directions(raw, ends, evidence, kind, edges, second):
    """Weaken conflicting marginal claims only after scoring the entire graph.

    A positive exact configuration or a joint set supplies additional count evidence.
    A zero call can depend on excluding the very reverse edge being challenged.
    Evaluate all conflicts on the same fitted graph before changing any output.
    """
    partial = np.flatnonzero(kind == KIND_PARTIAL)
    if not len(partial):
        return ()
    has_set = np.any(second, axis=1)
    open_count = (kind == KIND_PARTIAL) & ~has_set
    eligible = open_count | (kind == KIND_UNRESOLVED) | (kind == KIND_ZERO)
    children = partial[open_count[partial] & eligible[edges[partial, 0]]]
    if not len(children):
        return ()
    donors = edges[children, 0].astype(np.int64)
    with bounded_team(len(children)):
        conflict = direction_conflicts(raw, ends, evidence, children, donors)
    withheld = children[conflict]
    partners = donors[conflict]
    kind[withheld] = KIND_UNRESOLVED
    edges[withheld] = -1
    kind[partners[kind[partners] == KIND_ZERO]] = KIND_UNRESOLVED
    # Canonical indices carry no role. An affected child now has no incoming link.
    return tuple(sorted((min(c, p), max(c, p)) for c, p in zip(withheld.tolist(), partners.tolist(), strict=True)))


def predict(raw, sizes, n_contigs, evidence, *, curves, model, interval_morgans=None, chromosome_ends=None):
    """Release calibrated assertions from unphased copy tracks and pairwise SNP evidence.

    A label indexes its component's founder sequences. Conflict and support are local to each bin.
    A nonempty second-parent set on a partial confirms two parents and covers the whole assertion.
    """
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[-1] != 2:
        raise ValueError("raw trajectories must have shape [N, B, 2]")
    if raw.dtype.kind not in "iu":
        raise ValueError("raw trajectories must be an integer array")
    n, b, _ = raw.shape
    n_contigs = int(n_contigs)
    if n_contigs < 0:
        raise ValueError("n_contigs must be non-negative")
    sizes_arr = np.asarray(sizes, dtype=np.int64)
    if sizes_arr.ndim != 1 or int(sizes_arr.sum()) != b or (len(sizes_arr) and int(sizes_arr.min()) < 0):
        raise ValueError("raw trajectories and component partition must agree")
    if raw.size and (int(raw.min()) < -1 or int(raw.max()) > 32767):
        raise ValueError("raw trajectories require -1 for missing or nonnegative int16 labels")
    raw = np.require(raw, dtype=np.int16, requirements=("C", "W", "A"))
    validate_evidence(raw, evidence)
    if b == 0 or n < 4 or n_contigs == 0:
        return Claims(
            np.full(n, KIND_UNRESOLVED, np.int32),
            np.full((n, 2), -1, np.int32),
            np.zeros((n, 4)),
            np.ones((n, 4)),
            np.zeros((n, 8)),
            np.zeros((n, n), np.bool_),
            np.ones(n),
            bins=b,
        )
    sizes = np.ascontiguousarray(sizes_arr[sizes_arr > 0], dtype=np.int64)
    ends = np.cumsum(sizes, dtype=np.int64)
    # Comparing a pair across adjacent bins uses both component-local founder axes.
    changes = np.flatnonzero(np.diff(evidence[1])) + 1
    if len(changes) and np.any(ends[np.searchsorted(ends, changes)] != changes):
        raise ValueError("founder evidence width changed within a component")
    with bounded_team(max(1, n)):
        flat, reuse = occupancy(raw, ends, evidence)
    counts = np.zeros((n, 3), dtype=np.int64)
    stats = _scan_panel(evidence, raw, ends, TRIO_SCAN_CANDIDATE_CAP, counts)
    with bounded_team(max(1, n)):
        er = error_rates(raw, ends, evidence)
        x = observed(*stats[:7], b, n_contigs, np.ascontiguousarray(er[:, ER_COVERAGE]))
    row = np.arange(n)
    donor = x[:, X_SINGLE_DONOR].astype(int)
    co = np.column_stack([a[row, donor] for a in stats[7:]]) / b
    co[donor < 0] = 0.0
    with bounded_team(max(1, min(16, max(1, b // 16)))):
        sig = signatures(raw, evidence)
    lp = paths(x, stats[0])
    exp = exposure_from_tables(x, stats[0], stats[1], b, lp, er, sig)
    # No map or incomplete rival search leaves the fitted decisions alone.
    transmission = np.empty((0, 0), dtype=np.float64)
    if interval_morgans is not None and n - 1 <= TRIO_SCAN_CANDIDATE_CAP:
        intervals = np.ascontiguousarray(interval_morgans, dtype=np.float64)
        if intervals.shape != (b,) or not np.isfinite(intervals).all() or np.any(intervals < 0):
            raise ValueError("expected a nonnegative finite Morgan span following each bin")
        if np.any(intervals[ends - 1] != 0.0):
            raise ValueError("genetic distance cannot span separate painting components")
        if np.any(intervals > 0):
            if chromosome_ends is None:
                chromosome_ends = ends
            chromosome_ends = np.ascontiguousarray(chromosome_ends, dtype=np.int64)
            if (chromosome_ends.shape != (n_contigs,) or chromosome_ends[-1] != b
                    or not np.all(np.diff(chromosome_ends) > 0)
                    or not np.isin(chromosome_ends, ends).all()):
                raise ValueError("chromosomes must partition the complete painting components")
            # The ordinary scan already restarts at each component boundary.
            # Recheck switches only if there are extra zero-distance intervals.
            cuts = np.flatnonzero(intervals == 0.0) + 1
            if len(cuts) == len(ends):
                cuts = np.empty(0, dtype=np.int64)
            with bounded_team(max(1, n)):
                transmission = ranks(raw, intervals, x, *stats[:7], evidence, cuts, chromosome_ends)
    result = decide(
        x, stats[0], stats[1], n_contigs, b, flat, reuse, co, raw, ends, evidence, curves, model,
        (lp, er, sig, exp), transmission=transmission, include_cycles=True,
    )
    res_kind, res_edges, res_scores, res_risk, _res_amb, (pair_broken, single_broken, part_broken) = result
    p_edge_final = np.zeros((n, n), dtype=np.float64)
    pair_probs = np.zeros(n, dtype=np.float64)
    pair_prop = stats[0]
    _comp_py = _competing_risk.py_func
    _prob_py = _risk_to_edge_prob.py_func
    raw_zero = _raw_zero_risks(res_scores, res_risk, curves[6])
    for j in range(n):
        kj = int(res_kind[j])
        r_p = float(res_risk[j, KIND_PAIR])
        r_z = float(raw_zero[j])
        r_s = float(res_risk[j, KIND_SINGLE])
        r_pt = float(res_risk[j, KIND_PARTIAL])
        sd = int(donor[j])
        conflict = _incompatible_pair_risk.py_func
        p0, p1 = int(pair_prop[j, 0]), int(pair_prop[j, 1])
        if kj == KIND_PAIR:
            pair_probs[j] = 1.0
        elif kj == KIND_UNRESOLVED and not pair_broken[j]:
            r_pair_c = float(_comp_py(r_p, min(r_z, r_s, conflict(sd, p0, p1, r_pt))))
            if RELEASE_ERROR < r_pair_c < 1.0:
                pair_probs[j] = float(_prob_py(r_pair_c))
        if res_edges[j, 0] >= 0:
            p_edge_final[j, res_edges[j, 0]] = 1.0
            if res_edges[j, 1] >= 0:
                p_edge_final[j, res_edges[j, 1]] = 1.0
        elif kj == KIND_UNRESOLVED:
            if pair_prop[j, 0] >= 0 and res_scores[j, KIND_PAIR] > 0.0 and pair_probs[j] > 0.0:
                if res_edges[p0, 0] != j and res_edges[p0, 1] != j:
                    p_edge_final[j, p0] = pair_probs[j]
                if p1 >= 0 and res_edges[p1, 0] != j and res_edges[p1, 1] != j:
                    p_edge_final[j, p1] = pair_probs[j]
            if sd >= 0 and res_edges[sd, 0] != j and res_edges[sd, 1] != j:
                r_s_c = float(_comp_py(r_s, min(r_z, r_p)))
                r_p_c = float(_comp_py(r_pt, min(r_z, conflict(sd, p0, p1, r_p))))
                ws_s = float(_prob_py(r_s_c)) if not single_broken[j] and r_s_c > RELEASE_ERROR else 0.0
                ws_p = float(_prob_py(r_p_c)) if not part_broken[j] and r_p_c > RELEASE_ERROR else 0.0
                ws = ws_s if ws_s > ws_p else ws_p
                if ws > p_edge_final[j, sd]:
                    p_edge_final[j, sd] = ws
    second, risk = release_sets(
        x,
        stats[0],
        stats[1],
        b,
        raw,
        ends,
        evidence,
        res_kind,
        res_edges,
        curves[7],
        res_scores,
        res_risk,
        model[3][6],
        model[3][7],
        exp,
        (p_edge_final, pair_probs),
    )
    pairs = _resolve_directions(raw, ends, evidence, res_kind, res_edges, second)
    refine(
        x, stats[0], transmission, (pair_broken, single_broken, part_broken),
        res_kind, res_edges, res_risk, second, pairs,
    )
    return Claims(*result[:5], second, risk, bins=b, search_counts=counts, undirected_pairs=pairs)
