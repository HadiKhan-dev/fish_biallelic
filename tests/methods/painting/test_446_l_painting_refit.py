"""Exact-parity and linear-scaling regression tests for v4.46 painting/refit/shared fixes.

Covers:
- L3 / N11: label_continuity parameter validation, ahead_leftmost memo, prefix/suffix capability_unchanged,
  compact rejected_cap mask, O(N S^2 sum m_b) prefix/suffix _add_link_transposition_gains (incl. -inf),
  guarded census_sink top-8, winner_directions O(winners) batch indexing, and label_continuity_max_moves.
- L4: O(B + n_links) two-pointer bin-to-link splitting.
- L8: O(W_0) 3-layer _symmetric_coalesce_spans exact parity vs reference, mirror invariance, and W_0 = 20,000 ramp.
- L10 / L-CHR-1: shared empty float64[0] and window-local miss vectors in science.shared.yield_loss.
- L12 / L-CHR-8 / N2-1: PaintingCohort.gather span indexing (disjoint & overlapping), gather_laws slice-first
  fallback, and _fit_window hash dedup + degree-6 pivoted 2D Taylor LOO with exact fallback.
- L14: HiddenObserved sorted int64 column query (O(F L) instead of O(F C_comp L)).
- L15 / L16 / L17: hoisted median_site_dp, sorted searchsorted skip_ev_sites, and _founder_yield_core [b_min, b_max].
- N3 / N-01: pooled_donor_cell_rows, donor_cell_rows_for, stages.painting.contamination lazy flagged donor scan
  (F_flag = 0 and F_flag > 0 parity with legacy dense donor_alt/donor_ref), and donor_idx dict lookup.
- N4: ReadEmissionBuilder SHA-256 digest keys and budget-gated O(log C_sites) other-site LRU eviction.
- N8: SharedEmissions dict keyed by digest, no key-array copies, full entry byte accounting, mutation safety.
- Refit cleanup: unused STABLE_SORT_COMPARISON_LIMIT removed and mergesort docstring updated.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.science.painting import (
    calibration,
    contamination,
    emissions,
    label_continuity,
    read_inputs,
    states,
)
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.refit import (
    parameters as refit_parameters,
    refit as refit_mod,
    yield_loss as refit_yl,
)
from haplotype_reconstruction.science.shared import cohort, yield_loss as shared_yl
from tests.methods.painting import _builders as pb

RTOL = 1e-9
ATOL = 1e-10


def _ref_coalesce(
    spans: list[tuple[int, int]],
    positions: np.ndarray,
    morgans: np.ndarray,
    *,
    has_map: bool,
    fallback_rate: float,
    min_sites: int,
    max_sites: int,
    min_bp: int,
    max_bp: int,
    max_merge_morgans: float,
    coord_scale: float | None = None,
) -> list[tuple[int, int]]:
    """Direct O(W_0^2) reference matching the original round-based _symmetric_coalesce_spans specification."""
    if len(spans) <= 1 or (min_sites <= 1 and min_bp <= 0):
        return list(spans)
    scale = (
        (max(1.0, float(morgans[-1] - morgans[0])) if has_map and len(morgans) else 0.0)
        if coord_scale is None
        else float(coord_scale)
    )
    dm_tol = max(states._CEIL_SNAP_TOLERANCE * max(max_merge_morgans, 1e-6), states._COORD_ULP_SCALE * scale)

    def can_merge(s_lo: int, e_hi: int, *, ns: bool, nb: bool) -> tuple[bool, float, int, int]:
        cnt = e_hi - s_lo
        if max_sites > 0 and cnt > max_sites:
            return False, math.inf, 0, 0
        dm = (
            float((positions[e_hi - 1] - positions[s_lo]) * fallback_rate)
            if not has_map
            else max(0.0, float(morgans[e_hi - 1] - morgans[s_lo]))
        )
        if dm > max_merge_morgans + dm_tol:
            return False, math.inf, 0, 0
        bp = int(positions[e_hi - 1] - positions[s_lo])
        if (not ns) and nb and max_bp > 0 and bp > max_bp:
            return False, math.inf, 0, 0
        return True, dm, cnt, bp

    current = list(spans)
    while len(current) > 1:
        m_win = len(current)
        us = [(e - s) < min_sites for s, e in current]
        ub = [min_bp > 0 and int(positions[e - 1] - positions[s]) < min_bp for s, e in current]
        if not (any(us) or any(ub)):
            break
        n_edges = m_win - 1
        elig = [False] * n_edges
        edm = [0.0] * n_edges
        ecnt = [0] * n_edges
        ebp = [0] * n_edges
        for i in range(n_edges):
            ns, nb = us[i] or us[i + 1], ub[i] or ub[i + 1]
            if ns or nb:
                ok, dm, cnt, bp = can_merge(current[i][0], current[i + 1][1], ns=ns, nb=nb)
                if ok:
                    elig[i], edm[i], ecnt[i], ebp[i] = True, dm, cnt, bp
        if not any(elig):
            break

        def edge_less(a: int, b: int) -> bool:
            if edm[a] < edm[b] - dm_tol:
                return True
            if abs(edm[a] - edm[b]) <= dm_tol:
                return (ecnt[a], ebp[a]) < (ecnt[b], ebp[b])
            return False

        blocked = [False] * n_edges
        merged = False
        while True:
            act = [elig[i] and not blocked[i] for i in range(n_edges)]
            if not any(act):
                break
            lb = [
                act[i]
                and not (i > 0 and act[i - 1] and edge_less(i - 1, i))
                and not (i + 1 < n_edges and act[i + 1] and edge_less(i + 1, i))
                for i in range(n_edges)
            ]
            merges: dict[int, int] = {}
            newly_blocked = False
            idx = 0
            while idx < n_edges:
                if lb[idx]:
                    lo = idx
                    while idx + 1 < n_edges and lb[idx + 1]:
                        idx += 1
                    hi = idx
                    length = hi - lo + 2
                    if length % 2 == 0:
                        for w in range(lo, hi + 1, 2):
                            merges[w] = w + 1
                    elif length % 4 == 3:
                        c = lo + length // 2
                        for w in range(lo, c - 1, 2):
                            merges[w] = w + 1
                        ok3 = can_merge(
                            current[c - 1][0],
                            current[c + 1][1],
                            ns=us[c - 1] or us[c] or us[c + 1],
                            nb=ub[c - 1] or ub[c] or ub[c + 1],
                        )[0]
                        if ok3:
                            merges[c - 1] = c + 1
                        elif length == 3:
                            blocked[lo] = blocked[hi] = True
                            newly_blocked = True
                        for w in range(c + 2, hi + 1, 2):
                            merges[w] = w + 1
                    else:
                        c = lo + length // 2
                        for w in range(lo, c, 2):
                            merges[w] = w + 1
                        for w in range(c + 1, hi + 1, 2):
                            merges[w] = w + 1
                idx += 1
            if merges:
                nxt = []
                w = 0
                while w < m_win:
                    if w in merges:
                        nxt.append((current[w][0], current[merges[w]][1]))
                        w = merges[w] + 1
                    else:
                        nxt.append(current[w])
                        w += 1
                current = nxt
                merged = True
                break
            if not newly_blocked:
                break
        if not merged:
            break
    return current


def _planted_panel(cuts: tuple[int, ...], n_sites: int = 80, *, n_samples: int = 8, fixed_homologue: bool = False):
    rng = np.random.default_rng(44601)
    alleles = rng.integers(0, 2, size=(3 if fixed_homologue else 2, n_sites), dtype=np.int8)
    # Keep first two founders strongly distinct everywhere so exchanges are unambiguous.
    alleles[1] = 1 - alleles[0]
    scrambled = alleles.copy()
    for cut in cuts:
        scrambled[:2, cut:] = scrambled[1::-1, cut:]
    carrier = np.arange(n_samples) % 2
    dosage = alleles[carrier] + (alleles[2] if fixed_homologue else alleles[carrier])
    gl = np.full((*dosage.shape, 3), 0.0005, dtype=np.float64)
    np.put_along_axis(gl, dosage[..., None], 0.999, axis=2)
    seen = np.ones_like(dosage, dtype=bool)
    ev_cohort = pb.flat_cohort(*dosage.shape)
    offsets = (0, *sorted(cuts))
    panel = pb.make_panel(scrambled, positions=100_000 * np.arange(1, n_sites + 1, dtype=np.int64), offsets=offsets)
    params = pb.config(
        max_bin_morgans=1.0,
        max_bin_sites=5,
        reference_window_morgans=1.0,
        reference_window_max_bp=10_000_000,
        reference_window_max_sites=10,
        reference_window_min_sites=1,
        reference_window_merge_max_morgans=2.0,
    )
    # v4.53.0 D08-15: size model edges to center-anchored build_bins output.
    n_bins = states.build_bins(panel.positions, pb.genetic_map(), params).n_bins
    model = pb.chain_model(np.full(max(0, n_bins - 1), 0.08), 0.001, 0.5, alleles.shape[0] + 1, rate=4.0)
    return panel, pb.evidence(gl, seen, ev_cohort), alleles, params, model


# --------------------------------------------------------------------------- L3, L4, N11


def test_l3_parameter_validation_and_max_moves_default():
    cfg = PaintingParameters()
    assert cfg.label_continuity_minimum_switch_gain == 2.0  # exact: declared default
    assert cfg.label_continuity_max_moves == 256
    for bad in (0, 0.0, -1.0, -1e-12, float("nan"), float("inf"), float("-inf"), True, np.bool_(True), "2"):
        with pytest.raises(SettingsError, match="label_continuity_minimum_switch_gain"):
            PaintingParameters(label_continuity_minimum_switch_gain=bad)  # type: ignore[arg-type]
    for bad in (-1, True, 1.5, float("nan")):
        with pytest.raises(SettingsError, match="label_continuity_max_moves"):
            PaintingParameters(label_continuity_max_moves=bad)  # type: ignore[arg-type]
    assert PaintingParameters(label_continuity_max_moves=0).label_continuity_max_moves == 0


def test_l3_add_link_transposition_gains_prefix_suffix_parity_and_scaling():
    rng = np.random.default_rng(44602)
    n_samples, n_states, m_b = 5, 4, 140
    n_dip = n_states * n_states
    n_parts = m_b + 1
    pe = rng.normal(-1.5, 0.7, size=(n_samples, n_dip, n_parts))
    pe[0, 2, 7] = -np.inf
    pe[2, 5, 130] = -np.inf
    ps = np.arange(n_parts, dtype=np.int64)
    perms = np.tile(np.arange(n_states, dtype=np.int64), (n_parts + 1, 1))
    perms[12:, [0, 1]] = perms[12:, [1, 0]]
    perms[90:, [1, 2]] = perms[90:, [2, 1]]
    smaps = label_continuity._state_maps(perms, n_states)
    lslot = np.zeros(m_b, dtype=np.int64)
    lseg = np.arange(1, m_b + 1, dtype=np.int64)
    lfirst = np.zeros(m_b, dtype=np.int64)
    lstop = np.full(m_b, n_parts, dtype=np.int64)
    fwd = rng.normal(-1.0, 0.6, size=(n_samples, 1, n_dip))
    bwd = rng.normal(-1.0, 0.6, size=(n_samples, 1, n_dip))
    elig = np.array([True, False, True, True, True], dtype=np.bool_)
    pairs = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)

    got = np.zeros((m_b, len(pairs)), dtype=np.float64)
    label_continuity._add_link_transposition_gains(
        got, pe, ps, smaps, lslot, lseg, lfirst, lstop, fwd, bwd, elig, pairs, n_states,
    )
    ref = np.zeros_like(got)
    for lk in range(m_b):
        ls = int(lseg[lk])
        left = fwd[:, 0, :].copy()
        right = bwd[:, 0, :].copy()
        for p in range(n_parts):
            seg = int(ps[p])
            if seg < ls:
                left += pe[:, smaps[seg], p]
            else:
                right += pe[:, smaps[seg], p]
        base = np.max(left[elig] + right[elig], axis=-1)
        for pi, (a, b) in enumerate(pairs):
            order = np.arange(n_states)
            order[[a, b]] = order[[b, a]]
            dip = (n_states * order[:, None] + order).ravel()
            ref[lk, pi] = (np.max(left[elig] + right[elig][:, dip], axis=-1) - base).sum()
    # Suffix sums add the exact same terms in reverse order; well within float64 rounding tolerance.
    assert_allclose(got, ref, rtol=RTOL, atol=ATOL)

    # Unsorted part_segment fallback and empty links / empty parts are exact.
    ps_unsorted = np.array([2, 0, 1], dtype=np.int64)
    pe_u = rng.normal(-1.0, 0.5, size=(2, n_dip, 3))
    got_u = np.zeros((2, 1), dtype=np.float64)
    label_continuity._add_link_transposition_gains(
        got_u, pe_u, ps_unsorted, smaps, np.zeros(2, dtype=np.int64), np.array([1, 2], dtype=np.int64),
        np.zeros(2, dtype=np.int64), np.full(2, 3, dtype=np.int64),
        fwd[:2], bwd[:2], np.array([True, True]), np.array([[0, 1]], dtype=np.int64), n_states,
    )
    for lk, ls in enumerate((1, 2)):
        left = fwd[:2, 0] + sum(pe_u[:, smaps[s], p] for p, s in enumerate(ps_unsorted) if s < ls)
        right = bwd[:2, 0] + sum(pe_u[:, smaps[s], p] for p, s in enumerate(ps_unsorted) if s >= ls)
        o = np.array([1, 0, 2, 3])
        dip = (n_states * o[:, None] + o).ravel()
        want = float((np.max(left + right[:, dip], axis=-1) - np.max(left + right, axis=-1)).sum())
        assert_allclose(got_u[lk, 0], want, rtol=RTOL, atol=ATOL)

    empty_tot = np.zeros((0, 1), dtype=np.float64)
    label_continuity._add_link_transposition_gains(
        empty_tot, pe[:1, :, :0], np.zeros(0, dtype=np.int64), smaps,
        np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
        fwd[:1, :0], bwd[:1, :0], np.array([True]), np.array([[0, 1]], dtype=np.int64), n_states,
    )

    # Scaling: m_b = 4,000 links in one bin runs in milliseconds once compiled (O(N S^2 m_b)).
    m_big = 4000
    pe_b = rng.normal(-1.0, 0.5, size=(2, n_dip, m_big + 1))
    smaps_b = np.broadcast_to(np.arange(n_dip, dtype=np.int64)[None, :], (m_big + 1, n_dip)).copy()
    tot_b = np.zeros((m_big, 1), dtype=np.float64)
    t0 = time.perf_counter()
    label_continuity._add_link_transposition_gains(
        tot_b, pe_b, np.arange(m_big + 1, dtype=np.int64), smaps_b,
        np.zeros(m_big, dtype=np.int64), np.arange(1, m_big + 1, dtype=np.int64),
        np.zeros(m_big, dtype=np.int64), np.full(m_big, m_big + 1, dtype=np.int64),
        fwd[:2], bwd[:2], np.array([True, True]), np.array([[0, 1]], dtype=np.int64), n_states,
    )
    assert time.perf_counter() - t0 < 1.0


def test_l3_ahead_leftmost_memo_capability_guard_census_and_max_moves(monkeypatch):
    # 1. Two planted exchanges (mask 2 samples after site 45 so cut 25 beats cut 55 strictly without tying):
    # default fixes both, max_moves=1 caps at 1, max_moves=0 performs 0.
    panel, source, alleles, params, model = _planted_panel((25, 55), n_sites=80)
    obs2 = np.array(source.observed, dtype=bool, copy=True)
    obs2[:2, 45:] = False
    repaired_all, out_all = label_continuity.relabel_component(
        panel, source.likelihoods, obs2, np.arange(80), params, pb.genetic_map(),
        model=model, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=4, reverse=False,
        emission_builder=pb.builder(source.loo_frequencies), emission_cache_bytes=1 << 20,
    )
    assert out_all.accepted and len(out_all.moves) == 2
    assert_array_equal(repaired_all.released, alleles)

    census_events = []
    _, out_one = label_continuity.relabel_component(
        panel, source.likelihoods, obs2, np.arange(80),
        replace(params, label_continuity_max_moves=1), pb.genetic_map(),
        model=model, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=4, reverse=False,
        census_sink=census_events.append,
        emission_builder=pb.builder(source.loo_frequencies), emission_cache_bytes=1 << 20,
    )
    assert out_one.accepted and len(out_one.moves) == 1
    assert any(e.kind == "painting.relabel_move_budget" for e in out_one.tie_events.entries)
    assert len(census_events) == 1 and len(census_events[0].values) <= 8
    assert list(census_events[0].values) == sorted(census_events[0].values, reverse=True)

    unchanged, out_zero = label_continuity.relabel_component(
        panel, source.likelihoods, obs2, np.arange(80),
        replace(params, label_continuity_max_moves=0), pb.genetic_map(),
        model=model, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=4, reverse=False,
        emission_builder=pb.builder(source.loo_frequencies), emission_cache_bytes=1 << 20,
    )
    assert unchanged is panel and out_zero.reason == "no_move" and len(out_zero.moves) == 0

    # 2. Skip census np.sort when census_sink is None (exact output parity) and verify N11 batch_samples=1 parity.
    p1, s1, _, pr1, m1 = _planted_panel((30,), n_sites=60, fixed_homologue=True)
    _, o_no_sink = label_continuity.relabel_component(
        p1, s1.likelihoods, s1.observed, np.arange(60), pr1, pb.genetic_map(),
        model=m1, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=1, reverse=False,
        emission_builder=pb.builder(s1.loo_frequencies), emission_cache_bytes=0,
    )
    _, o_batch_all = label_continuity.relabel_component(
        p1, s1.likelihoods, s1.observed, np.arange(60), pr1, pb.genetic_map(),
        model=m1, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=8, reverse=False,
        emission_builder=pb.builder(s1.loo_frequencies), emission_cache_bytes=1 << 20,
    )
    assert o_no_sink.accepted and o_batch_all.accepted
    assert (o_no_sink.moves[0].winners_forward, o_no_sink.moves[0].winners_reverse) == (
        o_batch_all.moves[0].winners_forward,
        o_batch_all.moves[0].winners_reverse,
    )
    assert (o_no_sink.moves[0].winners_forward, o_no_sink.moves[0].winners_reverse) == (4, 4)

    # 3. ahead_leftmost memoizes look-ahead walks when not all_kept, without touching _leftmost_equivalent_link.
    n_sites = 60
    cuts = tuple(range(5, 55, 2))  # 25 links across an identical middle stretch
    rng = np.random.default_rng(44603)
    al = rng.integers(0, 2, size=(2, n_sites), dtype=np.int8)
    al[1] = al[0]
    al[1, :5] = 1 - al[0, :5]
    al[1, 55:] = 1 - al[0, 55:]
    # Swap only at the end so all links in [6..54] are equivalent for (0, 1) and never yield an acceptable move
    # when loser ratio rejects; check each link is walked at most once by _lookahead_equivalent_link.
    scr = al.copy()
    dos = np.vstack([al[i % 2] * 2 for i in range(6)])
    dos[0, 30:] = al[1, 30:] * 2
    gl = np.full((*dos.shape, 3), 0.0005)
    np.put_along_axis(gl, dos[..., None], 0.999, axis=2)
    seen = np.ones_like(dos, dtype=bool)
    pan = pb.make_panel(scr, positions=100_000 * np.arange(1, n_sites + 1, dtype=np.int64), offsets=(0, *cuts))
    mod_edges = max(0, states.build_bins(pan.positions, pb.genetic_map(), pr1).n_bins - 1)
    mod = pb.chain_model(np.full(mod_edges, 0.08), 0.001, 0.5, 3, rate=4.0)
    look_calls: list[tuple[int, int, int]] = []
    orig_look = label_continuity._lookahead_equivalent_link

    def spy_look(panel_, offsets_, links_, perms_, row_of_class_, first_, second_, link_, steps=None):
        look_calls.append((first_, second_, link_))
        return orig_look(panel_, offsets_, links_, perms_, row_of_class_, first_, second_, link_, steps=steps)

    monkeypatch.setattr(label_continuity, "_lookahead_equivalent_link", spy_look)
    label_continuity.relabel_component(
        pan, gl, seen, np.arange(n_sites),
        replace(pr1, label_continuity_minimum_switch_gain=0.1, label_continuity_check_budget=32),
        pb.genetic_map(), model=mod, robustness_epsilon=0.001, site_correlation=0.0,
        batch_samples=1, reverse=False,
        emission_builder=pb.builder(pb.flat_cohort(*dos.shape)), emission_cache_bytes=0,
    )
    # With no accepted move, each (first, second, link) is queried at most once in the single iteration.
    assert len(look_calls) == len(set(look_calls))

    # 4. Capability-change rejection: swapping row 0 (called only on left) with row 1 (called only on right)
    # is rejected without decoding and logs painting.relabel_capability_change.
    cap_al = np.full((3, 40), -1, dtype=np.int8)
    cap_al[0, :20] = 0
    cap_al[1, 20:] = 1
    cap_al[2, :] = np.tile([0, 1], 20)
    cap_panel = pb.make_panel(cap_al, positions=100_000 * np.arange(1, 41, dtype=np.int64), offsets=(0, 20))
    cap_dos = np.tile(cap_al[2] * 2, (4, 1))
    cap_gl = np.full((*cap_dos.shape, 3), 0.0005)
    np.put_along_axis(cap_gl, cap_dos[..., None], 0.999, axis=2)
    cap_mod_edges = max(0, states.build_bins(cap_panel.positions, pb.genetic_map(), pr1).n_bins - 1)
    cap_mod = pb.chain_model(np.full(cap_mod_edges, 0.08), 0.001, 0.5, 4, rate=4.0)
    cap_out_panel, cap_out = label_continuity.relabel_component(
        cap_panel, cap_gl, np.ones_like(cap_dos, dtype=bool), np.arange(40),
        replace(pr1, label_continuity_minimum_switch_gain=1e-6), pb.genetic_map(),
        model=cap_mod, robustness_epsilon=0.001, site_correlation=0.0,
        batch_samples=4, reverse=False, emission_builder=pb.builder(pb.flat_cohort(*cap_dos.shape)),
        emission_cache_bytes=1 << 20,
    )
    assert cap_out_panel is cap_panel and not cap_out.accepted


def test_l4_two_pointer_bin_link_split_exact():
    # Links at 2, 4, 5, 13 across center-anchored bins (v4.53.0 D08-15); verify exact two-pointer split.
    panel, source, _, params, model = _planted_panel((2, 4, 5, 13), n_sites=20)
    seen_parts = []
    base = pb.builder(source.loo_frequencies)

    def spy(*args, parts=None, **kwargs):
        if parts is not None and not seen_parts:
            seen_parts.append(tuple(np.asarray(x, dtype=np.int64).copy() for x in parts))
        return base(*args, parts=parts, **kwargs)

    label_continuity.relabel_component(
        panel, source.likelihoods, source.observed, np.arange(20), params, pb.genetic_map(),
        model=model, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=8, reverse=False,
        emission_builder=spy, emission_cache_bytes=1 << 20,
    )
    assert len(seen_parts) == 1
    p_start, p_stop, p_bin = seen_parts[0]
    exp_bins = states.build_bins(panel.positions, pb.genetic_map(), params)
    exp_s, exp_e, exp_b = [], [], []
    cuts = (2, 4, 5, 13)
    for bi, (bs, be) in enumerate(zip(exp_bins.starts.tolist(), exp_bins.stops.tolist(), strict=True)):
        pts = [bs, *(c for c in cuts if bs < c < be), be]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            exp_s.append(a)
            exp_e.append(b)
            exp_b.append(bi)
    assert_array_equal(p_start, exp_s)
    assert_array_equal(p_stop, exp_e)
    assert_array_equal(p_bin, exp_b)


# --------------------------------------------------------------------------- L8


def test_l8_symmetric_coalesce_spans_parity_mirror_and_large_ramp():
    rng = np.random.default_rng(44608)
    for trial in range(500):
        m = int(rng.integers(0, 35))
        if m == 0:
            spans, pos, mor = [], np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        else:
            sizes = rng.integers(1, 5, size=m)
            edges = np.r_[0, np.cumsum(sizes)]
            spans = [(int(edges[i]), int(edges[i + 1])) for i in range(m)]
            n = int(edges[-1])
            gaps = rng.choice([0, 1, 1, 2, 2, 3, 5, 10], size=n) if trial % 2 == 0 else rng.integers(0, 40, size=n)
            pos = np.cumsum(gaps).astype(np.int64)
            has_map = bool(rng.integers(0, 2))
            mor = np.cumsum(rng.choice([0.0, 1e-4, 1e-4, 2e-4, 3e-4], size=n)) if has_map else np.empty(0)
        kw = dict(
            has_map=len(mor) > 0,
            fallback_rate=1e-4,
            min_sites=int(rng.integers(1, 7)),
            max_sites=int(rng.choice([0, 2, 3, 4, 5, 8])),
            min_bp=int(rng.choice([0, 2, 5, 15])),
            max_bp=int(rng.choice([0, 4, 12, 30])),
            max_merge_morgans=float(rng.choice([1e-4, 3e-4, 5e-4, 1e-3, 1.0])),
        )
        got = states._symmetric_coalesce_spans(spans, pos, mor, **kw)
        want = _ref_coalesce(spans, pos, mor, **kw)
        assert got == want, f"trial={trial} kw={kw}"
        # Mirror-reversal invariance (with matching coord_scale).
        if len(pos) > 1:
            n_tot = len(pos)
            rev_spans = [(n_tot - e, n_tot - s) for s, e in reversed(spans)]
            rev_pos = pos[-1] - pos[::-1]
            rev_mor = (mor[-1] - mor[::-1]) if len(mor) else mor
            got_rev = states._symmetric_coalesce_spans(rev_spans, rev_pos, rev_mor, **kw)
            assert [(n_tot - e, n_tot - s) for s, e in reversed(got_rev)] == got

    # Adversarial multi-layer blocked triad & counterexample patterns (e=[5,5,10,2,1] tests non-sticky blocking).
    for gaps in ([1, 1, 2, 2, 1, 1], [1, 1, 2, 2, 3, 3], [5, 5, 10, 2, 1], [10, 5, 5, 10, 1, 2, 3, 4, 5]):
        pos = np.r_[0, np.cumsum(gaps)].astype(np.int64)
        mor = pos.astype(np.float64) * 1e-3
        spans = [(i, i + 1) for i in range(len(pos))]
        for max_s in (0, 2, 3, 4):
            for min_s in (2, 3, 4):
                for mmm in (0.002, 0.005, 0.010, 0.025, 1.0):
                    kw = dict(has_map=True, fallback_rate=1e-3, min_sites=min_s, max_sites=max_s,
                              min_bp=0, max_bp=0, max_merge_morgans=mmm)
                    assert states._symmetric_coalesce_spans(spans, pos, mor, **kw) == _ref_coalesce(spans, pos, mor, **kw)

    # W_0 = 20,000 monotone ramp: O(W_0) completes well below 2 s.
    w0 = 20_000
    pos_r = np.cumsum(np.arange(1, w0 + 1, dtype=np.int64))
    mor_r = pos_r.astype(np.float64) * 1e-10
    spans_r = [(i, i + 1) for i in range(w0)]
    t0 = time.perf_counter()
    out_r = states._symmetric_coalesce_spans(
        spans_r, pos_r, mor_r, has_map=True, fallback_rate=1e-10,
        min_sites=25, max_sites=1024, min_bp=0, max_bp=0, max_merge_morgans=10.0,
    )
    assert time.perf_counter() - t0 < 2.0
    assert out_r[0][0] == 0 and out_r[-1][1] == w0
    assert all(a[1] == b[0] for a, b in zip(out_r, out_r[1:], strict=False))


# --------------------------------------------------------------------------- L10 / L-CHR-1


def test_l10_active_miss_vectors_empty_singleton_and_window_local_parity():
    slot = np.array([-1, 50_000, -1, 999_999], dtype=np.int32)
    m0, m2 = shared_yl._active_miss_vectors(None, None, slot, 1_000_000)
    assert m0 is shared_yl._EMPTY_F64 and m2 is shared_yl._EMPTY_F64
    assert m0.shape == (0,) and not m0.flags.writeable

    sm_win = np.array([0.5, 0.3, -0.4, -0.2], dtype=np.float64)
    m0_w, m2_w = shared_yl._active_miss_vectors(sm_win, None, slot, 1_000_000)
    assert m0_w.shape == (4,) and m2_w.shape == (4,)
    assert_allclose(m0_w[[1, 3]], [0.3, 0.0], rtol=RTOL, atol=ATOL)
    assert_allclose(m2_w[[1, 3]], [0.0, 0.2], rtol=RTOL, atol=ATOL)

    n_act = 200_000
    sm_act = np.zeros(n_act, dtype=np.float64)
    sm_act[50_000] = 0.3
    sm_act[123_456] = -0.2
    slot2 = np.array([-1, 50_000, -1, 123_456], dtype=np.int32)
    m0_a, m2_a = shared_yl._active_miss_vectors(None, sm_act, slot2, n_act)
    assert m0_a.shape == (4,) and m2_a.shape == (4,)
    assert_allclose(m0_a, [0.0, 0.3, 0.0, 0.0], rtol=RTOL, atol=ATOL)
    assert_allclose(m2_a, [0.0, 0.0, 0.0, 0.2], rtol=RTOL, atol=ATOL)

    # End-to-end parity across sample_yield_carrier_terms & patch_site_posteriors_yield.
    rng = np.random.default_rng(44610)
    state_rho = np.ones((3, n_act), dtype=np.float64)
    state_rho[0, [50_000, 123_456]] = 0.25
    counts_act = np.zeros((n_act, 2), dtype=np.int32)
    counts_act[50_000] = [6, 1]
    counts_act[123_456] = [2, 8]
    labels = np.array([[0, 0, 1, 0], [1, 1, 2, 1]], dtype=np.int64)
    alleles = np.array([[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1]], dtype=np.int8)
    laws = np.full((4, 3), 1.0 / 3.0, dtype=np.float64)

    e0_n, e1_n = np.zeros(4), np.zeros(4)
    e0_z, e1_z = np.zeros(4), np.zeros(4)
    shared_yl.sample_yield_carrier_terms(e0_n, e1_n, labels, alleles, counts_act, laws, slot2, state_rho, 0.01, 0.5, 0.02, 0.01)
    shared_yl.sample_yield_carrier_terms(e0_z, e1_z, labels, alleles, counts_act, laws, slot2, state_rho, 0.01, 0.5, 0.02, 0.01, site_miss=np.zeros(4))
    assert_allclose(e0_n, e0_z, rtol=RTOL, atol=ATOL)
    assert_allclose(e1_n, e1_z, rtol=RTOL, atol=ATOL)

    e0_w, e1_w = np.zeros(4), np.zeros(4)
    e0_a, e1_a = np.zeros(4), np.zeros(4)
    shared_yl.sample_yield_carrier_terms(e0_w, e1_w, labels, alleles, counts_act, laws, slot2, state_rho, 0.01, 0.5, 0.02, 0.01, site_miss=sm_win)
    shared_yl.sample_yield_carrier_terms(e0_a, e1_a, labels, alleles, counts_act, laws, slot2, state_rho, 0.01, 0.5, 0.02, 0.01, site_miss_active=sm_act)
    assert_allclose(e0_w, e0_a, rtol=RTOL, atol=ATOL)
    assert_allclose(e1_w, e1_a, rtol=RTOL, atol=ATOL)

    post = rng.dirichlet(np.ones(9), size=1).reshape(1, 3, 3)
    local_bin = np.zeros(4, dtype=np.int64)
    gl = rng.uniform(0.1, 1.0, size=(4, 3))
    flips = (np.zeros((3, 4)), np.full((2, 4), -1, dtype=np.int64), np.zeros((2, 4)))
    out_n, out_z, out_w, out_a = (np.full((4, 4), 0.25) for _ in range(4))
    shared_yl.patch_site_posteriors_yield(out_n, post, local_bin, alleles, gl, laws, 0.01, flips, 0.0, slot2, state_rho, counts_act, 0.01, 0.5, 0.02)
    shared_yl.patch_site_posteriors_yield(out_z, post, local_bin, alleles, gl, laws, 0.01, flips, 0.0, slot2, state_rho, counts_act, 0.01, 0.5, 0.02, site_miss=np.zeros(4))
    shared_yl.patch_site_posteriors_yield(out_w, post, local_bin, alleles, gl, laws, 0.01, flips, 0.0, slot2, state_rho, counts_act, 0.01, 0.5, 0.02, site_miss=sm_win)
    shared_yl.patch_site_posteriors_yield(out_a, post, local_bin, alleles, gl, laws, 0.01, flips, 0.0, slot2, state_rho, counts_act, 0.01, 0.5, 0.02, site_miss_active=sm_act)
    assert_allclose(out_n, out_z, rtol=RTOL, atol=ATOL)
    assert_allclose(out_w, out_a, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- L12, L-CHR-8, N2-1


def _ref_painting_gather(ev, preds, samples, cols):
    # Last-piece-wins overlap semantics (BH01-01): later covering pieces override earlier ones.
    result = None
    for i, piece in enumerate(preds):
        idx = np.searchsorted(piece.sites, cols)
        found = idx < len(piece.sites)
        found[found] = piece.sites[idx[found]] == cols[found]
        if not np.any(found) or len(piece.own) <= 1:
            continue
        pred = (piece.sums[idx[found]] - piece.own[samples][:, idx[found]].astype(np.float64)) / (len(piece.own) - 1)
        if i == len(preds) - 1 and np.all(found):
            return pred
        if result is None:
            result = ev[samples][:, cols].astype(np.float64, copy=True)
        result[:, found] = pred
    return ev[samples][:, cols].astype(np.float64) if result is None else result


def test_l12_painting_cohort_gather_parity_and_scaling():
    rng = np.random.default_rng(44612)
    n, length = 6, 120
    ev = rng.uniform(0.1, 0.9, size=(n, length, 2))
    # Unsorted disjoint pieces + empty piece + N=1 piece + gaps.
    def mk(sites, rows=n):
        own = rng.uniform(0.05, 0.95, size=(rows, len(sites), 2)).astype(np.float32)
        return cohort.GenotypePredictions(np.asarray(sites, dtype=np.int64), own, own.sum(axis=0, dtype=np.float64))

    disjoint_preds = (mk([60, 62, 65]), mk([]), mk([5, 6], rows=1), mk([10, 12, 15, 20]), mk([100, 110]))
    pc_d = cohort.PaintingCohort(ev, disjoint_preds)
    # Overlapping pieces to verify overwrite & early-exit parity.
    overlap_preds = (mk([10, 12, 15]), mk([12, 14, 15, 18]), mk([15, 18, 25]))
    pc_o = cohort.PaintingCohort(ev, overlap_preds)

    queries = [
        np.array([], dtype=np.int64),
        np.array([0, 3, 99], dtype=np.int64),
        np.array([12, 15], dtype=np.int64),
        np.array([15, 12, 12], dtype=np.int64),
        np.array([10, 62, 7, 110, 12], dtype=np.int64),
        np.array([-10, -1, 10], dtype=np.int64),
        np.arange(10, 20, dtype=np.int64),
    ]
    for pc in (pc_d, pc_o):
        for q in queries:
            q_norm = np.where(q < 0, q + length, q)
            for s_idx in (slice(None), slice(1, 5)):
                got = pc.gather(s_idx, q)
                want = _ref_painting_gather(ev, pc.predictions, s_idx, q_norm)
                assert_allclose(got, want, rtol=RTOL, atol=ATOL)
        assert_allclose(pc.gather(slice(None), slice(10, 22)), _ref_painting_gather(ev, pc.predictions, slice(None), np.arange(10, 22)), rtol=RTOL, atol=ATOL)
        mask = np.zeros(length, dtype=bool)
        mask[[10, 15, 62]] = True
        assert_allclose(pc.gather(slice(None), mask), _ref_painting_gather(ev, pc.predictions, slice(None), np.flatnonzero(mask)), rtol=RTOL, atol=ATOL)

    # Scaling: 2,000 disjoint components, 500 chunk gathers stays fast.
    c_comp = 2000
    ev_big = np.zeros((4, c_comp * 10, 2), dtype=np.float32)
    own_small = np.full((4, 5, 2), 0.25, dtype=np.float32)
    sums_small = own_small.sum(axis=0, dtype=np.float64)
    preds_big = tuple(
        cohort.GenotypePredictions(np.arange(c * 10, c * 10 + 5, dtype=np.int64), own_small, sums_small)
        for c in range(c_comp)
    )
    pc_big = cohort.PaintingCohort(ev_big, preds_big)
    t0 = time.perf_counter()
    for c in range(0, c_comp, 4):
        pc_big.gather(slice(None), np.arange(c * 10, c * 10 + 8, dtype=np.int64))
    assert time.perf_counter() - t0 < 1.0


def test_l_chr_8_gather_laws_fallback_slice_first():
    rng = np.random.default_rng(44618)
    # Non-contiguous view bypasses _gather_into and exercises the column-first fallback.
    base = rng.uniform(0.0, 1.0, size=(20, 500, 2))
    src = base[:, ::2, :]  # (20, 250, 2) non-contiguous
    rows_fancy = np.array([0, 3, 7, 15, 19])
    rows_bool = np.zeros(20, dtype=bool)
    rows_bool[rows_fancy] = True
    cols_slice = slice(10, 22)
    cols_fancy = np.array([2, 11, 240])
    cols_bool = np.zeros(250, dtype=bool)
    cols_bool[cols_fancy] = True
    for r in (rows_fancy, rows_bool):
        assert_array_equal(cohort.gather_laws(src, cols_slice, r), src[r][:, cols_slice])  # exact: unchanged copy
        assert_array_equal(cohort.gather_laws(src, cols_fancy, r), src[r][:, cols_fancy])  # exact: unchanged copy
        assert_array_equal(cohort.gather_laws(src, cols_bool, r), src[r][:, cols_bool])  # exact: unchanged copy


def test_n2_1_fit_window_hash_dedup_and_taylor_loo_parity():
    rng = np.random.default_rng(44621)
    for n in (5, 25, 200):
        for mode in ("unique", "dedup_small", "dedup_big", "skew_ref", "skew_het", "skew_alt", "subnormal", "neg_zero"):
            if mode == "unique":
                gl = rng.dirichlet([0.5, 0.5, 0.5], size=(n, 6))
            elif mode == "dedup_small":
                pool = rng.dirichlet([1.0, 1.0, 1.0], size=(5, 6))
                gl = pool[rng.integers(0, 5, size=n)]
            elif mode == "dedup_big":
                k = max(2, min(n // 2 - 1, 35))
                pool = rng.dirichlet([0.5, 0.5, 0.5], size=(k, 6))
                gl = pool[rng.integers(0, k, size=n)]
            elif mode == "skew_ref":
                gl = np.tile([0.99, 0.009, 0.001], (n, 6, 1)) + rng.uniform(0, 1e-4, size=(n, 6, 3))
                gl[0] = [0.001, 0.99, 0.009]
            elif mode == "skew_het":
                gl = np.tile([0.001, 0.998, 0.001], (n, 6, 1)) + rng.uniform(0, 1e-4, size=(n, 6, 3))
                gl[0] = [0.99, 0.005, 0.005]
            elif mode == "skew_alt":
                gl = np.tile([0.001, 0.009, 0.99], (n, 6, 1)) + rng.uniform(0, 1e-4, size=(n, 6, 3))
                gl[0] = [0.99, 0.005, 0.005]
            elif mode == "subnormal":
                gl = rng.dirichlet([1.0, 1.0, 1.0], size=(n, 6)) * 1e-250
            else:
                gl = np.tile([0.5, 0.5, 0.0], (n, 6, 1))
                gl[1::2, :, 2] = -0.0
            obs = rng.random((n, 6)) > 0.1
            full, loo = cohort.leave_one_out_frequencies(gl, obs, 6, full_cohort=True)
            rows = np.empty((n, 3))
            idx = np.empty(n, dtype=np.int64)
            cnt = cohort._observed_rows(np.ascontiguousarray(gl), np.ascontiguousarray(obs), 0, rows, idx)
            for s in (range(n) if n <= 25 else list(range(0, n, 12)) + [0, 1, n - 1]):
                if idx[s] < 0:
                    ref0, ref2 = full[0, 0], full[0, 2]
                else:
                    ref0, _, ref2, _ = cohort._fit_site(rows.copy(), cnt, int(idx[s]), 0.5, 500, 1e-10, 1 / 3, 1 / 3, 1 / 3)
                # loo is stored in float32 (eps ~ 1.19e-7); Taylor remainder is bounded by 1e-10 before rounding.
                assert_allclose([float(loo[s, 0, 0]), float(loo[s, 0, 1])], [float(np.float32(ref0)), float(np.float32(ref2))], rtol=0, atol=2e-7)


# --------------------------------------------------------------------------- L14


def test_l14_hidden_observed_sorted_columns_and_fold_view():
    rng = np.random.default_rng(44614)
    src = rng.random((4, 100)) > 0.3
    hidden_cols = np.array([2, 17, 18, 55, 99], dtype=np.int64)
    mask = np.zeros(100, dtype=np.bool_)
    mask[hidden_cols] = True
    ho_idx = calibration.HiddenObserved(src, hidden_cols)
    ho_bool = calibration.HiddenObserved(src, mask)
    for cols in (slice(10, 30), np.array([0, 2, 17, 99]), np.array([-1, -45, 2]), np.array([], dtype=np.int64)):
        assert_array_equal(ho_idx.gather(slice(None), cols), ho_bool.gather(slice(None), cols))
    bmask = np.zeros(100, dtype=bool)
    bmask[[2, 17, 20]] = True
    assert_array_equal(ho_idx.gather(slice(1, 3), bmask), ho_bool.gather(slice(1, 3), bmask))
    assert_array_equal(calibration.HiddenObserved(src, np.zeros(0, dtype=np.int64)).gather(slice(None), slice(0, 10)), src[:, :10])

    # _fold_view does not materialize a full-contig bool mask of length L = 500_000.
    class _LazyObs:
        shape = (2, 500_000)

    ev = SimpleNamespace(observed=_LazyObs())
    st = SimpleNamespace(site_indices=np.arange(12, dtype=np.int64))
    bins = SimpleNamespace(n_bins=2, starts=np.array([0, 6]), stops=np.array([6, 12]))
    sites = np.arange(400_000, 400_012, dtype=np.int64)
    view = calibration._fold_view(st, bins, sites, ev, 0, 3, 2, lambda *a, **k: None, collect_scores=False)
    masked, _, _, _, hcols, _ = view
    assert masked.hidden.dtype == np.int64 and len(masked.hidden) == len(hcols) == 4


# --------------------------------------------------------------------------- L15, L16, L17


def test_l15_l16_l17_refit_yield_loss_exact_and_scaling():
    rng = np.random.default_rng(44615)
    # L17: _founder_yield_core restricted to [b_min, b_max] matches dense 5-bin slice bit-identically and is fast.
    n_samples, K, m = 12, 4, 24
    n_bins_big = 100_000
    x0_small = rng.integers(0, K, size=(n_samples, 5), dtype=np.int64)
    x1_small = rng.integers(0, K, size=(n_samples, 5), dtype=np.int64)
    x0_big = np.zeros((n_samples, n_bins_big), dtype=np.int64)
    x1_big = np.zeros((n_samples, n_bins_big), dtype=np.int64)
    x0_big[:, 50_000:50_005] = x0_small
    x1_big[:, 50_000:50_005] = x1_small
    mu = rng.uniform(0.5, 2.0, size=n_samples)
    W_O = rng.uniform(0.0, 20.0, size=(n_samples, m))
    W_C = np.full(m, 10.0)
    W_C[0] = 0.0
    excl = np.zeros(n_samples, dtype=np.bool_)
    sb_small = np.linspace(0, 4, m, dtype=np.int64)
    sb_small[-1] = -1
    sb_big = np.where(sb_small >= 0, sb_small + 50_000, -1).astype(np.int64)
    ro = lambda a, dt: shared_yl._frozen(a, dt)
    ref_res = refit_yl._founder_yield_core(ro(W_O, np.float64), ro(mu, np.float64), ro(W_C, np.float64),
                                           ro(x0_small, np.int64), ro(x1_small, np.int64), ro(sb_small, np.int64),
                                           ro(excl, np.bool_), K, 6, 1.0, True)
    t0 = time.perf_counter()
    got_res = refit_yl._founder_yield_core(ro(W_O, np.float64), ro(mu, np.float64), ro(W_C, np.float64),
                                           ro(x0_big, np.int64), ro(x1_big, np.int64), ro(sb_big, np.int64),
                                           ro(excl, np.bool_), K, 6, 1.0, True)
    assert time.perf_counter() - t0 < 2.0
    for g, r in zip(got_res, ref_res, strict=True):
        if np.issubdtype(g.dtype, np.floating):
            assert_allclose(g, r, rtol=RTOL, atol=ATOL)
        else:
            assert_array_equal(g, r)
    # All-inactive returns empty cleanly.
    zero_res = refit_yl._founder_yield_core(ro(W_O, np.float64), ro(mu, np.float64), ro(np.zeros(m), np.float64),
                                            ro(x0_big, np.int64), ro(x1_big, np.int64), ro(sb_big, np.int64),
                                            ro(excl, np.bool_), K, 6, 1.0, False)
    assert_array_equal(zero_res[2], np.zeros(m, dtype=np.int32))
    # n_used >= 64 branch parity.
    m64 = 70
    x0_70 = rng.integers(0, K, size=(n_samples, 70), dtype=np.int64)
    x1_70 = rng.integers(0, K, size=(n_samples, 70), dtype=np.int64)
    x0_big[:, 70_000:70_070] = x0_70
    x1_big[:, 70_000:70_070] = x1_70
    wo70 = rng.uniform(0.0, 20.0, size=(n_samples, m64))
    wc70 = np.full(m64, 10.0)
    r70 = refit_yl._founder_yield_core(ro(wo70, np.float64), ro(mu, np.float64), ro(wc70, np.float64),
                                       ro(x0_70, np.int64), ro(x1_70, np.int64), ro(np.arange(m64, dtype=np.int64), np.int64),
                                       ro(excl, np.bool_), K, 6, 1.0, False)
    g70 = refit_yl._founder_yield_core(ro(wo70, np.float64), ro(mu, np.float64), ro(wc70, np.float64),
                                       ro(x0_big, np.int64), ro(x1_big, np.int64), ro(np.arange(70_000, 70_070, dtype=np.int64), np.int64),
                                       ro(excl, np.bool_), K, 6, 1.0, False)
    assert_allclose(g70[1], r70[1], rtol=RTOL, atol=ATOL)
    assert_array_equal(g70[2], r70[2])

    # L15: median_site_dp matches unhoisted computation.
    counts = rng.integers(0, 12, size=(n_samples, 100, 2), dtype=np.int32)
    counts[x0_small[:, 0] == 0, 10:20, :] = 0  # induce strong loss on founder 0
    mu_c, site_dp, denom = refit_yl.contig_depth_profile(counts, excl)
    med = float(np.median(site_dp[site_dp > 0]))
    pos = np.arange(1, 21, dtype=np.int64) * 100
    sidx = np.arange(10, 30, dtype=np.int64)
    edges = np.array([0, 10_000], dtype=np.int64)
    e_none = refit_yl.estimate_component_yields(counts, sidx, pos, x0_small[:, :1], x1_small[:, :1], edges, excl, K, mu_c, site_dp, denom)
    e_hoist = refit_yl.estimate_component_yields(counts, sidx, pos, x0_small[:, :1], x1_small[:, :1], edges, excl, K, mu_c, site_dp, denom, median_site_dp=med)
    assert_array_equal(e_none.active_sites, e_hoist.active_sites)
    assert_allclose(e_none.rho_loss, e_hoist.rho_loss, rtol=RTOL, atol=ATOL)

    # L16: refit_yield_loss skip_ev_sites (unsorted, sorted with duplicates, skip_sorted=True).
    rel = np.zeros((2, 4), dtype=np.int8)
    inf = np.zeros((2, 4), dtype=np.int8)
    kept = np.ones(4, dtype=np.bool_)
    labs = np.zeros((4, 2, 4), dtype=np.int64)
    labs[:, 1, :] = 1
    pm = np.ones((4, 4), dtype=np.float64)
    obs = np.ones((4, 4), dtype=np.bool_)
    cnt = np.zeros((4, 50, 2), dtype=np.int32)
    cnt[:, :, 1] = 20
    ev_cols = np.array([10, 20, 30, 40], dtype=np.int64)
    y_sites = np.array([0, 1, 2, 3], dtype=np.int64)
    y_rho = np.array([[0.1, 0.1, 0.1, 0.1], [1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    coh = np.full((4, 50, 2), 0.25, dtype=np.float64)
    err = np.full(4, 0.005)
    het = np.full(4, 0.5)
    r_unsorted, _ = refit_yl.refit_yield_loss(rel, inf, kept, labs, pm, obs, cnt, ev_cols, coh, y_sites, y_rho, err, het, 0.0, 0.01, 0.0, 2, skip_ev_sites=[40, 10, 40])
    r_sorted, _ = refit_yl.refit_yield_loss(rel, inf, kept, labs, pm, obs, cnt, ev_cols, coh, y_sites, y_rho, err, het, 0.0, 0.01, 0.0, 2, skip_ev_sites=np.array([10, 40]), skip_sorted=True)
    assert_array_equal(r_unsorted, r_sorted)
    assert_array_equal(r_sorted[:, [0, 3]], rel[:, [0, 3]])  # skipped columns stay untouched


# --------------------------------------------------------------------------- N3 / N-01


def test_n3_pooled_and_selected_donor_cells_parity():
    rng = np.random.default_rng(44630)
    n, length = 15, 200
    laws = rng.dirichlet(np.ones(4), (n, length))[..., :3]
    depth = rng.integers(0, 12, size=(n, length), dtype=np.int32)
    alt = rng.binomial(depth, 0.35).astype(np.int32)
    comps = contamination.law_components(laws)
    full_alt, full_ref = contamination.donor_cell_rows(alt, depth, comps, 0, n)

    law_sums = contamination.law_component_sums(comps)
    p_alt, p_ref = contamination.pooled_donor_cell_rows(alt, depth, comps, law_sums, 2, 11)
    # Different reduction order (sum over donors before vs after dot product over sites).
    assert_allclose(p_alt, full_alt[2:11].sum(axis=1), rtol=RTOL, atol=ATOL)
    assert_allclose(p_ref, full_ref[2:11].sum(axis=1), rtol=RTOL, atol=ATOL)

    sel = np.array([1, 7, 14], dtype=np.int64)
    s_alt, s_ref = contamination.donor_cell_rows_for(alt[sel], depth[sel], comps, sel)
    assert_allclose(s_alt, full_alt[sel], rtol=RTOL, atol=ATOL)
    assert_allclose(s_ref, full_ref[sel], rtol=RTOL, atol=ATOL)


def test_n3_stage_contamination_zero_flagged_never_reloads_painting(tmp_path, monkeypatch):
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.painting import (
        contamination as contam_stage,
        contamination_records as contam_records,
        records as painting_records,
    )
    from haplotype_reconstruction.store.protocol import resume
    from tests.methods.painting.test_w5_painting_refit_scientific import _build_two_contig_store

    rng = np.random.default_rng(44631)
    n, length = 10, 400
    named = rng.integers(0, 2, size=(4, length), dtype=np.int8)
    pairs = [(i % 4, (i + 1) % 4) for i in range(n)]
    ps = np.zeros((n, 1, 4, 2), dtype=np.uint8)
    pm = np.zeros((n, 1, 4), dtype=np.float32)
    for i, (a, b) in enumerate(pairs):
        ps[i, 0, 0] = [a, b]
        pm[i, 0, 0] = 1.0
    dos = np.array([named[a] + named[b] for a, b in pairs])
    p = np.where(dos == 0, 0.002, np.where(dos == 1, 0.5, 0.998))
    depth = rng.integers(8, 16, size=(n, length))
    alt = rng.binomial(depth, p)
    counts = np.stack((depth - alt, alt), axis=-1).astype(np.int32)
    store_dir, store, manifest, ev_ids, pt_ids, _ = _build_two_contig_store(
        tmp_path, counts=counts, named_alleles=named, pair_states=ps, pair_masses=pm,
        heterozygote=np.full(n, 0.5), error=np.full(n, 0.002), c2_reversed=False, swap_all_alleles=False,
    )
    monkeypatch.setattr(evidence_records, "expected", lambda _s, _m, *, product, contig, **_kw: evidence_records.Reader(ev_ids[contig], product))
    monkeypatch.setattr(evidence_records, "result_reader", lambda _s, _m, *, product, contig, **_kw: evidence_records.Reader(ev_ids[contig], product))
    monkeypatch.setattr(painting_records, "expected", lambda _s, _m, *, product, contig, **_kw: painting_records.Reader(pt_ids[contig], product))
    monkeypatch.setattr(painting_records, "result_reader", lambda _s, _m, *, product, contig, **_kw: painting_records.Reader(pt_ids[contig], product))
    contam_records._EXPECTED.clear()

    id1 = contam_stage.cells_run(str(store_dir), "c1", resolved=None)
    contam_stage.cells_run(str(store_dir), "c2", resolved=None)
    c1_payload = resume(store.contig("c1"), contam_records.CELLS, id1).payload
    assert "pooled_donor_alt" in c1_payload and "donor_alt" not in c1_payload
    assert c1_payload["pooled_donor_alt"].shape == (n, 3, 3)

    # With 0 flagged samples, run() must not reload painting or evidence.
    monkeypatch.setattr(painting_records, "expected", lambda *a, **kw: pytest.fail("run() reloaded painting with 0 flagged"))
    monkeypatch.setattr(evidence_records, "open_arrays", lambda *a, **kw: pytest.fail("run() reloaded counts with 0 flagged"))
    dec_id = contam_stage.run(str(store_dir), resolved=None)
    dec = resume(store.run, contam_records.CONTAMINATION, dec_id).payload
    assert not dec["flagged"].any()
    assert np.isfinite(dec["same_homozygote_baseline"])


# --------------------------------------------------------------------------- N4


def test_n4_read_emission_builder_digest_keys_and_lru_eviction():
    from haplotype_reconstruction.core.digest import array_digest

    # Lightweight stub holding only the cache fields exercised by _store / _touch_site_entry / _cached_parts.
    b = object.__new__(read_inputs.ReadEmissionBuilder)
    b.cache_bytes = 240  # fits 3 entries of 80 bytes
    b._parts = OrderedDict()
    b._parts_bytes = 0
    b._part_seq = 0
    b._site_entries = {}
    b._site_heap = []
    b._statistics = dict(hits=0, misses=0, stored=0, evicted=0, uncached=0)

    def mk_parts(tag: int):
        return (np.full(10, tag, dtype=np.float64),)

    sA = array_digest(np.arange(0, 100, dtype=np.int64))
    sB = array_digest(np.arange(100, 200, dtype=np.int64))
    sC = array_digest(np.arange(200, 300, dtype=np.int64))
    assert isinstance(sA, str) and len(sA) == 64

    ref_lru: OrderedDict[tuple[str, str], tuple[np.ndarray]] = OrderedDict()
    rng = np.random.default_rng(44604)
    sites_pool = (sA, sB, sC)
    for step in range(200):
        sd = sites_pool[int(rng.integers(0, 3))]
        rd = f"r{int(rng.integers(0, 6))}"
        key = (rd, sd)
        if key in b._parts:
            b._parts.move_to_end(key)
            b._touch_site_entry(key)
            ref_lru.move_to_end(key)
        else:
            parts = mk_parts(step)
            size = 80
            b._store(key, parts)
            if size <= b.cache_bytes:
                for old in [k for k in ref_lru if k[1] != sd]:
                    if len(ref_lru) * 80 + size <= b.cache_bytes:
                        break
                    ref_lru.pop(old)
            if len(ref_lru) * 80 + size <= b.cache_bytes:
                ref_lru[key] = parts
        assert list(b._parts.keys()) == list(ref_lru.keys())
        assert b._parts_bytes == len(ref_lru) * 80

    # Scaling: 2,000 inserts on a full same-site span stay strictly O(1) each.
    b2 = object.__new__(read_inputs.ReadEmissionBuilder)
    b2.cache_bytes = 500 * 80
    b2._parts = OrderedDict()
    b2._parts_bytes = 0
    b2._part_seq = 0
    b2._site_entries = {}
    b2._site_heap = []
    b2._statistics = dict(hits=0, misses=0, stored=0, evicted=0, uncached=0)
    t0 = time.perf_counter()
    for i in range(2000):
        b2._store((f"r{i}", sA), mk_parts(i))
    assert time.perf_counter() - t0 < 0.5
    assert b2._statistics["stored"] == 500 and b2._statistics["uncached"] == 1500 and b2._statistics["evicted"] == 0


# --------------------------------------------------------------------------- N8


def test_n8_shared_emissions_dict_digest_mutation_safety_and_accounting():
    rng = np.random.default_rng(44608)
    gl = rng.uniform(0.1, 1.0, size=(4, 6, 3))
    obs = np.ones((4, 6), dtype=np.bool_)
    coh = np.full((4, 6, 2), 0.25, dtype=np.float32)
    alt = np.array([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]], dtype=np.float64)
    bg = np.full(6, 0.3, dtype=np.float64)
    starts, stops = np.array([0, 3], dtype=np.int64), np.array([3, 6], dtype=np.int64)
    cfg = PaintingParameters()
    builder = partial(emissions.tempered_emissions, cohort=coh)

    se = emissions.SharedEmissions(builder, max_bytes=1 << 20)
    assert isinstance(se.kept, dict)
    e1, _, _ = se(gl, obs, np.arange(6), slice(0, 2), alt, bg, starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0)
    e1_hit, _, _ = se(gl, obs, np.arange(6), slice(0, 2), alt, bg, starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.2)
    assert se.builds == 1 and se.served == 2
    assert len(se.kept) == 1
    # Verify remaining deducted sums + flags + informative + extra, and no key arrays live in the value.
    val = next(iter(se.kept.values()))
    assert len(val) == 4
    expected_bytes = sum(int(a.nbytes) for a in val)
    assert se.remaining == (1 << 20) - expected_bytes
    del e1_hit

    # In-place mutation of writeable alt_probability must NOT produce a stale cache hit.
    alt[0, 0] = 1.0
    e2, _, _ = se(gl, obs, np.arange(6), slice(0, 2), alt, bg, starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0)
    assert se.builds == 2 and not np.allclose(e1, e2)

    # Owned read-only alt_probability hits cleanly across repeated calls.
    alt_ro = alt.copy()
    alt_ro.flags.writeable = False
    se(gl, obs, np.arange(6), slice(2, 4), alt_ro, bg, starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0)
    se(gl, obs, np.arange(6), slice(2, 4), alt_ro, bg, starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.1)
    assert se.builds == 3

    # max_bytes=0 caches nothing and skips storing.
    se0 = emissions.SharedEmissions(builder, max_bytes=0)
    se0(gl, obs, np.arange(6), slice(0, 2), alt, bg, starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0)
    assert se0.builds == 1 and len(se0.kept) == 0 and se0.remaining == 0

    # Budget too small for sums+flags+informative+extra does not cache.
    se_tight = emissions.SharedEmissions(builder, max_bytes=expected_bytes - 1)
    se_tight(gl, obs, np.arange(6), slice(0, 2), alt, bg, starts, stops, cfg, robustness_epsilon=0.01, site_correlation=0.0)
    assert len(se_tight.kept) == 0 and se_tight.remaining == expected_bytes - 1


# --------------------------------------------------------------------------- Refit cleanup & overload guard


def test_refit_cleanup_and_new_kernel_overloads():
    assert not hasattr(refit_parameters, "STABLE_SORT_COMPARISON_LIMIT")
    assert "STABLE_SORT_COMPARISON_LIMIT" not in refit_parameters.__all__
    assert "radix" not in (refit_mod._decision_order.__doc__ or "").lower()
    assert "mergesort" in (refit_mod._decision_order.__doc__ or "").lower()

    install_signature_guard()
    target_mods = {label_continuity.__name__, cohort.__name__, shared_yl.__name__, refit_yl.__name__}
    for decl in declarations():
        if decl.module not in target_mods:
            continue
        assert decl.cache is True
        assert len(decl.overloads) == len(set(decl.overloads)) >= 1
        compiled = set(getattr(decl.dispatcher, "signatures", ()))
        assert compiled <= set(decl.overloads), (decl.module, decl.function, compiled - set(decl.overloads))
