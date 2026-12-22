"""Regression, parity, symmetry, and scaling tests for CR-1, CR-2, CR-B1, REL-1, and gap_refit P_fam guard."""

from __future__ import annotations

import heapq
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import ReleaseAxes, ReleaseFamily
from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.science.assembly.count_rule import geometry, shadow_family
from haplotype_reconstruction.science.assembly.count_rule.criterion import CountCost
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.count_rule.shadow_family import (
    MAX_COMBINATIONS,
    _bounded_combinations,
    shadow_family_decision,
)
from haplotype_reconstruction.science.assembly.release import (
    CONTINUATION_UNVERIFIED,
    FINAL_CORRESPONDENCE_NOT_ESTABLISHED,
    _overflow_content,
    _overflow_prior_family,
    continuity,
    release_founders,
)
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.stages.assembly import gap_refit
from haplotype_reconstruction.stages.assembly.gap_refit import (
    _rebind_family,
    _rebind_panel_cap,
    _rebind_release_alternatives,
)
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure


@dataclass(frozen=True)
class _Seq:
    margin: float
    loso_margin: float


@dataclass(frozen=True)
class _Dec:
    accept_larger: bool
    margin: float
    sequence: _Seq
    path: tuple[int, ...]


_COST = CountCost(3, 1.0, 0.5)
_PASS_L = np.full(20, 2.0)
_PASS_S = np.zeros(20)
_TOTAL_MARGIN = float((_PASS_L - _PASS_S).sum() - 20 * 0.5 - 1.0)


def _make_additive_eval(base: float, terms: list[list[float]], *, quantize: bool = False, bias_accept: dict | None = None):
    def _eval(paths, _multi):
        out = []
        for path in paths:
            pt = tuple(path)
            if bias_accept is not None and pt in bias_accept:
                seq_m = bias_accept[pt]
            else:
                seq_m = base + sum(terms[i][pt[i]] for i in range(len(pt)))
                if quantize:
                    seq_m = round(seq_m * 4.0) / 4.0
            m = min(_TOTAL_MARGIN, seq_m)
            out.append(_Dec(m > 0.0, m, _Seq(seq_m, seq_m - 0.05), pt))
        return out

    return _eval


def _ref_overflow_content(family, lo, hi, panel, prepared_alleles, nominal_component):
    """Verbatim pre-REL-1 reference implementation for exact parity checks."""
    start = int(family["start"])
    eligible, prior = _overflow_prior_family(family)
    canonical = sorted(tuple(sorted(tuple(map(int, row)) for row in value)) for value in eligible)
    paths = tuple(np.asarray(value, dtype=np.int32)[:, lo - start : hi - start] for value in canonical)
    diagnostic = dict(
        status="observed_source_content_meet",
        prior_evaluation=prior,
        basis="exact immutable prepared-row IDs; agreeing source-path anchors when available",
        residual_scope="unperformed continuations outside observed local disagreements remain unverified",
        local_groups=[],
        unmapped_local_ids=[],
    )
    if prepared_alleles is None:
        diagnostic["status"] = "prepared_alleles_unavailable"
        return (), diagnostic
    if len(paths) < 2:
        diagnostic["status"] = prior["status"]
        return (), diagnostic
    source_cuts, intervals, bad = continuity(paths)
    nominal_paths = np.asarray(nominal_component.rows)[:, lo - panel.start : hi - panel.start]
    final_key = sorted(map(tuple, nominal_paths.tolist()))
    direct = any(final_key == sorted(map(tuple, path.tolist())) for path in paths)
    diagnostic["continuity_cuts"] = [lo + cut for cut in source_cuts] if direct else []
    diagnostic["continuity_intervals"] = [[lo + a, lo + b] for a, b in intervals] if direct else []
    bad_set = set(bad)
    anchors = [block for block in range(hi - lo) if block not in bad_set]
    groups = {}
    for index, path in enumerate(paths):
        for row in path:
            key = tuple(map(int, row[anchors]))
            groups.setdefault(key, [[] for _ in paths])[index].append(row)
    nominal = np.asarray(panel.rows)[:, lo - panel.start : hi - panel.start]
    updates = []
    for local in bad:
        block = lo + local
        observed_ids = {int(row) for path in paths for row in path[:, local]}
        variants = []
        alleles = np.asarray(prepared_alleles[block], dtype=np.int8)
        for anchor, values in sorted(groups.items()):
            counts = [Counter(int(row[local]) for row in value) for value in values]
            ids = sorted({row for count in counts for row in count if len({other[row] for other in counts}) > 1})
            if not ids:
                continue
            missing = len({len(value) for value in values}) > 1
            data = alleles[ids]
            disagree = np.ones(alleles.shape[1], dtype=bool) if missing else np.any(data != data[0], axis=0)
            variants.append((anchor, frozenset(ids), disagree))
            diagnostic["local_groups"].append(
                dict(
                    block=block,
                    source_anchor=list(anchor),
                    varying_prepared_ids=ids,
                    source_multiplicities=[len(value) for value in values],
                    evaluated_absence=missing,
                    disagreeing_sites=int(np.count_nonzero(disagree)),
                )
            )
        mask = np.zeros((len(nominal), alleles.shape[1]), dtype=bool)
        for row, path in enumerate(nominal):
            identity, anchor = int(path[local]), tuple(map(int, path[anchors]))
            if identity not in observed_ids:
                diagnostic["unmapped_local_ids"].append(dict(block=block, prepared_id=identity))
                continue
            exact = [entry for entry in variants if entry[0] == anchor and identity in entry[1]]
            anchored = anchor in groups and any(
                int(source[local]) == identity for value in groups[anchor] for source in value
            )
            elig = exact if anchored else [entry for entry in variants if identity in entry[1]]
            for _, _, disagree in elig:
                mask[row] |= disagree
        if np.any(mask):
            updates.append((block, mask))
    diagnostic["unmapped_local_ids"] = [
        dict(block=block, prepared_id=identity)
        for block, identity in sorted(
            {(item["block"], item["prepared_id"]) for item in diagnostic["unmapped_local_ids"]}
        )
    ]
    if diagnostic["unmapped_local_ids"]:
        diagnostic["status"] = "observed_content_meet_with_unmapped_residual"
    return tuple(updates), diagnostic


# ---------------------------------------------------------------------------
# CR-1: _bnb_shadow_family FP drift, bounded heap, parity, symmetry
# ---------------------------------------------------------------------------


def test_cr1_bnb_exact_parity_and_loose_hi_bound():
    """Lossless B&B matches brute-force Cartesian across ties, fixed slots, and loose hi bounds."""
    rng = np.random.default_rng(44601)
    for trial in range(25):
        n_slots = int(rng.integers(2, 6))
        choices = tuple(tuple(range(int(rng.integers(1, 4)))) for _ in range(n_slots))
        base = float(rng.uniform(-2.0, 2.0))
        terms = [[float(rng.uniform(-1.0, 1.0)) for _ in opts] for opts in choices]
        slack = 0.0 if trial % 4 == 0 else float(rng.uniform(0.05, 0.6))
        quantize = trial % 3 == 0
        q_pad = 0.13 if quantize else 0.0
        slot_bounds = [[(v - slack - q_pad, v + slack + q_pad) for v in row] for row in terms]
        ev = _make_additive_eval(base, terms, quantize=quantize)
        for rev in (False, True):
            d_ref, det_ref = shadow_family_decision(
                choices, _PASS_L, _PASS_S, _COST, CountRuleParameters(shadow_combinations=4096), ev, reverse=rev
            )
            d_bnb, det_bnb = shadow_family_decision(
                choices,
                _PASS_L,
                _PASS_S,
                _COST,
                CountRuleParameters(shadow_combinations=4096),
                ev,
                reverse=rev,
                slot_bounds=slot_bounds,
                base_margin=base,
            )
            assert det_bnb["complete"]
            assert d_bnb.accept_larger == d_ref.accept_larger
            assert d_bnb.path == d_ref.path
            assert_allclose(d_bnb.margin, d_ref.margin, rtol=1e-9, atol=1e-10)
            assert det_bnb["unresolved"] == det_ref["unresolved"]
            assert det_bnb["combinations"] == det_ref["combinations"]

    # Loose hi bound where max_pick (1, 0) actually rejects, while (1, 1) accepts: must still find (1, 1)!
    choices = ((0, 1), (0, 1))
    slot_bounds = [((0.0, 0.1), (1.0, 2.0)), ((0.0, 0.0), (0.0, 0.0))]
    ev_loose = _make_additive_eval(
        -0.5, [[0.0, 1.0], [0.0, 0.0]], bias_accept={(0, 0): -0.5, (0, 1): -0.4, (1, 0): -0.1, (1, 1): 0.8}
    )
    d, det = shadow_family_decision(
        choices,
        _PASS_L,
        _PASS_S,
        _COST,
        CountRuleParameters(shadow_combinations=16),
        ev_loose,
        reverse=False,
        slot_bounds=slot_bounds,
        base_margin=-0.5,
    )
    assert det["complete"] and det["unresolved"] and not d.accept_larger
    assert d.path == (0, 0)


def test_cr1_bnb_fp_drift_and_bounded_heap(monkeypatch):
    """IEEE-754 drift cannot trigger exponential expansion; heap stays O(budget + m), not O(budget * m * K)."""
    orig_push = heapq.heappush
    stats = {"pushes": 0, "peak": 0}

    def tracked_push(h, item):
        orig_push(h, item)
        stats["pushes"] += 1
        if len(h) > stats["peak"]:
            stats["peak"] = len(h)

    monkeypatch.setattr(shadow_family.heapq, "heappush", tracked_push)

    # 1. Mixed-magnitude cancellation where left-to-right vs right-to-left sums drift by >= 1 ULP.
    m_drift = 60
    choices_d = ((0, 1),) * m_drift
    vals = [1.0] + [1e-16] * (m_drift - 2) + [-1.0]
    terms_d = [[v, v + 0.0] for v in vals]
    bounds_d = [[(v, v + 0.0), (v + 0.0, v + 0.0)] for v in vals]
    ev_d = _make_additive_eval(2.0, terms_d)

    t0 = time.perf_counter()
    d, det = shadow_family_decision(
        choices_d,
        _PASS_L,
        _PASS_S,
        _COST,
        CountRuleParameters(shadow_combinations=16),
        ev_d,
        reverse=False,
        slot_bounds=bounds_d,
        base_margin=2.0,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert not det["complete"] and det["count_unverified"]
    assert det["evaluated"] == 16
    assert d.path == (0,) * m_drift
    assert stats["peak"] <= m_drift + 32

    # 2. Wide K=30 (29 options/slot), m=100, all-tied delta_lo=0: lazy sibling keeps heap O(m), not O(budget*m*K).
    stats["pushes"] = stats["peak"] = 0
    m_wide, d_wide, budget = 100, 29, 20
    choices_w = (tuple(range(d_wide)),) * m_wide
    bounds_w = [[(0.0, 0.0) for _ in range(d_wide)] for _ in range(m_wide)]
    terms_w = [[0.0] * d_wide for _ in range(m_wide)]
    ev_w = _make_additive_eval(3.0, terms_w)

    t0 = time.perf_counter()
    _, det_w = shadow_family_decision(
        choices_w,
        _PASS_L,
        _PASS_S,
        _COST,
        CountRuleParameters(shadow_combinations=budget),
        ev_w,
        reverse=True,
        slot_bounds=bounds_w,
        base_margin=3.0,
    )
    elapsed_w = time.perf_counter() - t0
    assert elapsed_w < 0.5
    assert not det_w["complete"] and det_w["evaluated"] == budget
    assert det_w["combinations"] == MAX_COMBINATIONS and det_w["combinations_capped"]
    assert stats["peak"] <= m_wide + budget + 16
    assert stats["pushes"] < 4 * (m_wide + budget)


def test_cr1_bnb_reversal_symmetry_under_budget_exhaustion():
    """Reversing option lists and flipping ``reverse`` produces exact mirrored results even when truncated."""
    rng = np.random.default_rng(44602)
    choices = tuple(tuple(range(4)) for _ in range(6))
    terms = [[float(rng.choice([-0.2, 0.0, 0.0, 0.3])) for _ in range(4)] for _ in range(6)]
    bounds = [[(v - 0.1, v + 0.1) for v in row] for row in terms]

    r_choices = tuple(tuple(reversed(opts)) for opts in choices)
    r_bounds = [list(reversed(row)) for row in bounds]

    def eval_labeled(paths, _multi):
        out = []
        for p in paths:
            pt = tuple(p)
            seq_m = 1.0 + sum(terms[i][pt[i]] for i in range(len(pt)))
            out.append(_Dec(seq_m > 0.0, seq_m, _Seq(seq_m, seq_m), pt))
        return out

    d_fwd, det_fwd = shadow_family_decision(
        choices, _PASS_L, _PASS_S, _COST, CountRuleParameters(shadow_combinations=15), eval_labeled,
        reverse=False, slot_bounds=bounds, base_margin=1.0,
    )
    d_rev, det_rev = shadow_family_decision(
        r_choices, _PASS_L, _PASS_S, _COST, CountRuleParameters(shadow_combinations=15), eval_labeled,
        reverse=True, slot_bounds=r_bounds, base_margin=1.0,
    )
    assert not det_fwd["complete"] and not det_rev["complete"]
    assert det_fwd["evaluated"] == det_rev["evaluated"] == 15
    assert det_fwd["unresolved"] == det_rev["unresolved"]
    assert d_fwd.accept_larger == d_rev.accept_larger
    assert d_fwd.path == d_rev.path
    assert_allclose(d_fwd.margin, d_rev.margin, rtol=1e-9, atol=1e-10)


def test_cr1_bnb_nonfinite_bounds_and_expansion_cap(monkeypatch):
    """Non-finite bounds stay conservative, and hitting _MAX_BNB_EXPANSIONS fails safe as count_unverified."""
    choices = ((0, 1),) * 12
    bounds = [((-np.inf, np.inf), (-np.inf, np.inf))] * 12
    terms = [[0.0, 0.0]] * 12
    d, det = shadow_family_decision(
        choices, _PASS_L, _PASS_S, _COST, CountRuleParameters(shadow_combinations=8),
        _make_additive_eval(2.0, terms), reverse=False, slot_bounds=bounds, base_margin=2.0,
    )
    assert not det["complete"] and det["count_unverified"] and det["evaluated"] == 8
    assert d.path == (0,) * 12

    monkeypatch.setattr(shadow_family, "_MAX_BNB_EXPANSIONS", 500)
    m_big = 200
    c_big = ((0, 1),) * m_big
    b_big = [[(0.0, 0.0), (0.0, 0.0)]] * m_big
    t_big = [[0.0, 0.0]] * m_big
    _, det_cap = shadow_family_decision(
        c_big, _PASS_L, _PASS_S, _COST, CountRuleParameters(shadow_combinations=2048),
        _make_additive_eval(2.0, t_big), reverse=False, slot_bounds=b_big, base_margin=2.0,
    )
    assert not det_cap["complete"] and det_cap["count_unverified"]


# ---------------------------------------------------------------------------
# CR-B1: bounded combinations at K=30, B=1000 & JSON-serializable
# ---------------------------------------------------------------------------


def test_cr_b1_combinations_capped_and_json_serializable():
    """29**30000 (43,872 digits) is capped to signed int64 and serializes under default int_max_str_digits."""
    choices = (tuple(range(29)),) * 30_000
    seen = []

    def ev(paths, multiple):
        pts = list(paths)
        seen.append((len(pts), multiple))
        return [_Dec(True, 1.0, _Seq(1.0, 1.0), pts[0])]

    t0 = time.perf_counter()
    _, details = shadow_family_decision(
        choices, _PASS_L, _PASS_S, _COST, CountRuleParameters(shadow_combinations=2048), ev, reverse=False
    )
    assert time.perf_counter() - t0 < 1.0
    # 4.52 D06-06: an overflowing family is evaluated on a bounded symmetric subset of shadow_combinations paths
    # (still count_unverified), no longer on the incumbent alone.
    assert seen == [(2048, False)]
    assert details["combinations"] == MAX_COMBINATIONS
    assert details["combinations_capped"] is True
    assert details["count_unverified"] is True
    assert details["complete"] is False
    assert len(str(int(details["combinations"]))) <= sys.get_int_max_str_digits()
    encoded = json.dumps(details, sort_keys=True)
    assert json.loads(encoded)["combinations"] == MAX_COMBINATIONS

    # Exact up to MAX_COMBINATIONS and handles empty slot cleanly.
    assert _bounded_combinations(((0, 1),) * 20, MAX_COMBINATIONS) == (1 << 20, False)
    assert _bounded_combinations(((0, 1),) * 62, MAX_COMBINATIONS) == (1 << 62, False)
    assert _bounded_combinations(((0, 1),) * 63, MAX_COMBINATIONS) == (MAX_COMBINATIONS, True)
    assert _bounded_combinations((tuple(range(29)),) * 1000 + ((),), MAX_COMBINATIONS) == (0, False)


# ---------------------------------------------------------------------------
# CR-2: RowGeometry bounded LRU cache, parity, thread safety
# ---------------------------------------------------------------------------


def test_cr2_row_geometry_bounded_cache_and_parity(monkeypatch):
    """RowGeometry matches a brute-force Laplace mismatch rate and strictly bounds both subset and row-distance caches."""
    rng = np.random.default_rng(44603)
    calls = rng.integers(0, 2, size=(30, 80)).astype(np.int8)
    calls[rng.random(calls.shape) < 0.15] = -1
    calls[29, :] = -1  # all uncalled
    geom = RowGeometry([calls])
    geom_swap = RowGeometry([complement_calls(calls)])

    def brute(row, covered):
        # 4.52 D06-27: nearest rows minimise the Laplace-regularised mismatch rate (mismatches + 1/2) / (overlap + 1)
        # over jointly called sites; a row with no overlap sits at 1/2. Rates are compared as exact fractions.
        target = calls[row]
        rates = []
        for c in covered:
            both = (target >= 0) & (calls[c] >= 0)
            mismatches = int(np.count_nonzero((target != calls[c]) & both))
            rates.append(Fraction(2 * mismatches + 1, 2 * (int(np.count_nonzero(both)) + 1)))
        best = min(rates)
        return tuple(c for c, rate in zip(covered, rates, strict=True) if rate == best)

    # 12,000 distinct 4-subsets of {1..29} (C(29,4) = 23,751) exceed _NEAREST_CACHE_ENTRIES = 4096.
    subsets = [sub for _, sub in zip(range(12_000), combinations(range(1, 30), 4), strict=False)]
    t0 = time.perf_counter()
    for i, sub in enumerate(subsets):
        got = geom.nearest_options(0, 0, sub)
        if i % 200 == 0:
            assert got == brute(0, sub)
            assert geom_swap.nearest_options(0, 0, sub) == got
    assert time.perf_counter() - t0 < 2.0
    assert len(geom._nearest_options) == geometry._NEAREST_CACHE_ENTRIES
    assert geom._distance_slots == sum(len(v) for v in geom._row_distances.values()) == 30

    # Zero-overlap fallback & unsorted covered preservation.
    assert geom.nearest_options(0, 0, (29,)) == (29,)
    assert geom.nearest_options(0, 0, (29, 1)) == (1,)
    assert geom.nearest_options(0, 29, (3, 1)) == (3, 1)

    # Smooth full-row (<= 2048) and lazy (> 2048) caching across the former 512 cliff (F055).
    big = rng.integers(0, 2, size=(552, 16)).astype(np.int8)
    big_cov = tuple(range(1, big.shape[0]))
    d_big = (big[1:] != big[0:1]).sum(axis=1)
    expected_big = tuple(int(i + 1) for i in np.flatnonzero(d_big == d_big.min()))
    smooth_geom = RowGeometry([big])
    assert smooth_geom.nearest_options(0, 0, big_cov) == expected_big
    assert len(smooth_geom._row_distances) == 1
    assert smooth_geom._distance_slots == big.shape[0]

    lazy_calls = rng.integers(0, 2, size=(2100, 16)).astype(np.int8)
    lazy_cov = (1, 50, 500, 1500, 2099)
    d_lazy = (lazy_calls[list(lazy_cov)] != lazy_calls[0:1]).sum(axis=1)
    expected_lazy = tuple(lazy_cov[int(i)] for i in np.flatnonzero(d_lazy == d_lazy.min()))
    lazy_geom = RowGeometry([lazy_calls])
    assert lazy_geom.nearest_options(0, 0, lazy_cov) == expected_lazy
    assert len(lazy_geom._row_distances) == 1
    assert np.count_nonzero(~np.isnan(lazy_geom._row_distances[(0, 0)])) == len(lazy_cov)

    # Large R_b > _DISTANCE_CACHE_SLOTS direct fallback and no oversized subset retention (> _NEAREST_CACHE_SLOTS).
    with monkeypatch.context() as mp:
        mp.setattr(geometry, "_DISTANCE_CACHE_SLOTS", 512)
        mp.setattr(geometry, "_NEAREST_CACHE_SLOTS", 512)
        big_geom = RowGeometry([big])
        assert big_geom.nearest_options(0, 0, big_cov) == expected_big
        assert len(big_geom._row_distances) == 0
        assert len(big_geom._nearest_options) == 0

    # Distance-slot LRU eviction under tight cap and concurrent access.
    monkeypatch.setattr(geometry, "_NEAREST_CACHE_ENTRIES", 64)
    monkeypatch.setattr(geometry, "_DISTANCE_CACHE_SLOTS", 150)
    conc_geom = RowGeometry([calls])
    expected = {(r, sub): brute(r, sub) for r in range(12) for sub in subsets[:80]}

    def worker(r):
        for sub in subsets[:80]:
            assert conc_geom.nearest_options(0, r, sub) == expected[(r, sub)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(12)))
    assert len(conc_geom._nearest_options) <= 64
    assert conc_geom._distance_slots <= 150
    assert conc_geom._distance_slots == sum(len(v) for v in conc_geom._row_distances.values())


# ---------------------------------------------------------------------------
# REL-1: _overflow_content exact parity, invariances, large P_fam speed
# ---------------------------------------------------------------------------


def _assert_updates_equal(got, ref):
    assert len(got) == len(ref)
    for (gb, gm), (rb, rm) in zip(got, ref, strict=True):
        assert gb == rb
        assert gm.dtype == rm.dtype == np.bool_
        assert_array_equal(gm, rm)


def test_rel1_overflow_content_exact_parity_and_invariances():
    """New _overflow_content matches the pre-REL-1 implementation and preserves 0/1, perm, and mirror symmetry."""
    rng = np.random.default_rng(44604)
    for trial in range(25):
        src_start = int(rng.integers(0, 3))
        src_len = int(rng.integers(3, 8))
        p_start = src_start + int(rng.integers(0, 2))
        p_len = src_len + int(rng.integers(0, 2))
        lo, hi = max(src_start, p_start), min(src_start + src_len, p_start + p_len)
        k = int(rng.integers(0, 6)) if trial % 6 == 0 else int(rng.integers(2, 6))
        n_panels = int(rng.integers(1, 9))
        n_rows_cat = 6

        base = rng.integers(0, 3, size=(k, src_len), dtype=np.int32)
        panels = []
        for pi in range(n_panels):
            arr = base.copy()
            if k > 0 and pi > 0:
                if trial % 4 == 1:
                    # Vary only 1-2 columns (shared anchors).
                    for col in rng.choice(src_len, size=min(2, src_len), replace=False):
                        r = int(rng.integers(0, k))
                        arr[r, col] = int(rng.integers(0, n_rows_cat - 1))
                else:
                    # Mix anchor swaps/changes and duplicates (creates missing=True groups).
                    mask = rng.random(arr.shape) < 0.25
                    arr[mask] = rng.integers(0, n_rows_cat - 1, size=int(mask.sum()), dtype=np.int32)
            if trial % 5 == 2 and pi == n_panels - 1 and k >= 2:
                arr = np.vstack([arr, rng.integers(0, 3, size=(1, src_len), dtype=np.int32)])
            panels.append(arr)

        nominal_rows = rng.integers(0, n_rows_cat, size=(max(k, 1), p_len), dtype=np.int32)
        if trial % 3 == 0 and k > 0 and panels[0].shape[0] == k:
            nominal_rows[:k, lo - p_start : hi - p_start] = panels[0][:, lo - src_start : hi - src_start]
            nominal_rows = nominal_rows[:k]
        if k == 0 and trial % 2 == 0:
            nominal_rows = np.empty((0, p_len), dtype=np.int32)

        n_blocks = max(src_start + src_len, p_start + p_len)
        sites = 0 if trial == 7 else 6
        prepared = None if trial == 11 else tuple(
            rng.integers(-1, 2, size=(n_rows_cat, sites), dtype=np.int8) for _ in range(n_blocks)
        )
        prior_name = ("", "smaller_k", "minimum_switches")[trial % 3]
        family = dict(start=src_start, stop=src_start + src_len, panels=tuple(panels), representative_prior=prior_name)
        if prior_name == "minimum_switches" and trial % 2 == 0:
            family["minimum_switches"] = tuple(int(rng.integers(1, 3)) for _ in range(n_panels))

        offsets = np.arange(0, p_len * max(sites, 1), max(sites, 1), dtype=np.int64)
        axes = ReleaseAxes(p_start, p_start + p_len, nominal_rows, offsets)
        comp = FounderComponent(p_start, p_start + p_len, nominal_rows)

        got_u, got_d = _overflow_content(family, lo, hi, axes, prepared, comp)
        if k == 0 and prepared is not None and got_d["prior_evaluation"]["eligible_panels"] >= 2:
            # Pre-REL-1 reference crashed on empty (0, B) panels due to 1D np.asarray(()) indexing.
            assert got_u == ()
            assert got_d["continuity_cuts"] == []
            assert got_d["continuity_intervals"] == []
            continue
        ref_u, ref_d = _ref_overflow_content(family, lo, hi, axes, prepared, comp)
        _assert_updates_equal(got_u, ref_u)
        assert got_d == ref_d

    # Explicit 0/1 swap, panel/row permutation, and mirror invariance.
    p0 = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [1, 2, 1, 1]], dtype=np.int32)
    p1 = np.array([[0, 0, 0, 0], [0, 2, 0, 0], [1, 3, 1, 1]], dtype=np.int32)
    p2 = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [1, 2, 1, 1]], dtype=np.int32)
    nom = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [0, 5, 0, 0]], dtype=np.int32)
    cat = np.array([[0, 0, -1, 1], [0, 1, -1, 1], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]], np.int8)
    prep = (cat, cat, cat, cat)
    fam = dict(start=0, stop=4, panels=(p0, p1, p2), representative_prior="smaller_k")
    axes = ReleaseAxes(0, 4, nom, np.arange(0, 16, 4, dtype=np.int64))
    comp = FounderComponent(0, 4, p0)

    base_u, base_d = _overflow_content(fam, 0, 4, axes, prep, comp)
    ref_u, ref_d = _ref_overflow_content(fam, 0, 4, axes, prep, comp)
    _assert_updates_equal(base_u, ref_u)
    assert base_d == ref_d

    # 0/1 allele swap (preserving -1).
    swap_prep = tuple(complement_calls(a) for a in prep)
    swap_u, swap_d = _overflow_content(fam, 0, 4, axes, swap_prep, comp)
    _assert_updates_equal(swap_u, base_u)
    assert swap_d == base_d

    # Panel-order & within-panel row permutation invariance.
    perm_fam = dict(start=0, stop=4, panels=(p2[[2, 0, 1]], p0[[1, 2, 0]], p1[[2, 1, 0]]), representative_prior="smaller_k")
    perm_u, perm_d = _overflow_content(perm_fam, 0, 4, axes, prep, FounderComponent(0, 4, p0[[2, 1, 0]]))
    _assert_updates_equal(perm_u, base_u)
    assert perm_d == base_d

    # Nominal row permutation equivariance.
    rperm = np.array([3, 1, 0, 2])
    r_axes = ReleaseAxes(0, 4, nom[rperm], np.arange(0, 16, 4, dtype=np.int64))
    ru, _ = _overflow_content(fam, 0, 4, r_axes, prep, comp)
    assert [(b, m.shape) for b, m in ru] == [(b, m.shape) for b, m in base_u]
    for (_, gm), (_, bm) in zip(ru, base_u, strict=True):
        assert_array_equal(gm, bm[rperm])

    # Mirror (block reversal) equivariance.
    mir_fam = dict(start=0, stop=4, panels=(p0[:, ::-1], p1[:, ::-1], p2[:, ::-1]), representative_prior="smaller_k")
    mir_axes = ReleaseAxes(0, 4, nom[:, ::-1], np.arange(0, 16, 4, dtype=np.int64))
    mir_u, mir_d = _overflow_content(mir_fam, 0, 4, mir_axes, prep[::-1], FounderComponent(0, 4, p0[:, ::-1]))
    base_map = dict(base_u)
    mir_map = dict(mir_u)
    assert set(mir_map) == {3 - b for b in base_map}
    for b, m in base_map.items():
        assert_array_equal(mir_map[3 - b], m)
    assert mir_d["continuity_cuts"] == sorted(4 - c for c in base_d["continuity_cuts"])
    assert sorted((4 - b, 4 - a) for a, b in base_d["continuity_intervals"]) == sorted(
        tuple(iv) for iv in mir_d["continuity_intervals"]
    )
    assert {(3 - x["block"], x["prepared_id"]) for x in base_d["unmapped_local_ids"]} == {
        (x["block"], x["prepared_id"]) for x in mir_d["unmapped_local_ids"]
    }


def test_rel1_overflow_content_fast_at_large_pfam():
    """_overflow_content handles A=2000, K=30, B_f=10 overflow families without quadratic blowup."""
    rng = np.random.default_rng(44605)
    k, b_f, n_sites, a_count = 30, 10, 128, 2000
    base = np.tile(np.arange(k, dtype=np.int32)[:, None], (1, b_f))
    panels = []
    for i in range(a_count):
        arr = base.copy()
        arr[i % k, 3] = k + (i % 7)
        arr[(i + 5) % k, 7] = k + ((i // 7) % 5)
        panels.append(arr)
    cat = rng.integers(0, 2, size=(k + 10, n_sites), dtype=np.int8)
    prepared = (cat,) * b_f
    nom = base.copy()
    nom[0, 3] = k + 1
    nom[1, :] = 999  # unmapped on bad blocks
    axes = ReleaseAxes(0, b_f, nom, np.arange(0, b_f * n_sites, n_sites, dtype=np.int64))
    comp = FounderComponent(0, b_f, base)
    fam = dict(start=0, stop=b_f, panels=tuple(panels))

    t0 = time.perf_counter()
    updates, diag = _overflow_content(fam, 0, b_f, axes, prepared, comp)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    assert [b for b, _ in updates] == [3, 7]
    assert diag["status"] == "observed_content_meet_with_unmapped_residual"
    assert len(diag["local_groups"]) == 2 * k


# ---------------------------------------------------------------------------
# gap_refit.py P_fam guard
# ---------------------------------------------------------------------------


class _UntouchedHugePanels(Sequence):
    """Sequence claiming 2.1e7 panels that fails loudly if indexed or iterated."""

    def __init__(self, size: int):
        self._size = size

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index):
        raise AssertionError(f"gap_refit touched panel index {index} of oversized family")

    def __iter__(self):
        raise AssertionError("gap_refit iterated oversized family panels")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(reason="assembly.join_tier2", status="unresolved_replay_budget", unresolved_search=False),
        dict(reason="unresolved_replay_budget", status="", unresolved_search=False),
        dict(reason="unresolved_branch_budget", status="unresolved_branch_budget", unresolved_search=True),
        dict(reason="unresolved_joint_budget", status="unresolved_joint_budget", unresolved_search=True),
        dict(reason="terminal_join_continuations", status="unresolved_join_continuation", unresolved_search=True),
        dict(reason="count", status="count_unverified", unresolved_search=False),
        dict(reason="count", status="unperformed_budget", unresolved_search=False),
        dict(reason="same_k_equal_F", status="ambiguous", unresolved_search=True),
    ],
)
def test_gap_refit_skips_unresolved_and_overflow_families(monkeypatch, kwargs):
    """Unresolved, budget-overflow, and diagnostic families are left untouched without calling _rebind_family."""
    comp = FounderComponent(0, 3, np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32))
    old_rows = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)
    new_rows = np.array([[0, 2, 0], [1, 1, 1]], dtype=np.int32)
    alt = np.array([[0, 0, 1], [1, 1, 0]], dtype=np.int32)
    fam = ReleaseFamily.from_mapping(dict(start=0, stop=3, panels=(old_rows, alt), **kwargs))

    def _boom(*a, **k):
        raise AssertionError("_rebind_family should not be called on unresolved/overflow family")

    monkeypatch.setattr(gap_refit, "_rebind_family", _boom)
    (out,) = _rebind_release_alternatives((fam,), comp, old_rows, new_rows, None)
    assert out is fam
    assert out.panels[0][0, 1] == 0


def test_gap_refit_pfam_cap_blocks_huge_and_preserves_resolved(monkeypatch):
    """Oversized families skip _rebind_family in O(1); resolved families up to cap rebind identically."""
    k, w = 4, 3
    old_rows = np.tile(np.arange(k, dtype=np.int32)[:, None], (1, w))
    new_rows = old_rows.copy()
    new_rows[0, 1] = k + 100
    comp = FounderComponent(0, w, old_rows)
    cap = _rebind_panel_cap(k)
    assert cap == 16
    assert _rebind_panel_cap(30) == 60

    # 1. Resolved family with 4 panels (join MAX_BRANCHES) and 16 panels (refinement BRANCH_LIMIT) rebind cleanly.
    resolved_panels = [old_rows.copy()]
    for i in range(1, cap):
        arr = old_rows.copy()
        arr[1, 2] = k + i
        resolved_panels.append(arr)
    fam4 = ReleaseFamily.from_mapping(
        dict(start=0, stop=w, reason="terminal_join_continuations", status="same_k_equal_LL",
             unresolved_search=False, panels=tuple(resolved_panels[:4]))
    )
    fam16 = ReleaseFamily.from_mapping(
        dict(start=0, stop=w, reason="same_k_equal_F", status="", unresolved_search=False, panels=tuple(resolved_panels))
    )
    out4, out16 = _rebind_release_alternatives((fam4, fam16), comp, old_rows, new_rows, None)
    assert all(p[0, 1] == k + 100 for p in out4.panels)
    assert all(p[0, 1] == k + 100 for p in out16.panels)

    # 2. Family with 2.1e7 panels is never indexed or iterated, finishing in O(1).
    called = []
    monkeypatch.setattr(gap_refit, "_rebind_family", lambda *a, **kw: called.append(1))
    huge_fam = dict(
        start=0, stop=w, reason="same_k_equal_F", status="", unresolved_search=False,
        panels=_UntouchedHugePanels(21_000_000),
    )
    t0 = time.perf_counter()
    (out_huge,) = _rebind_release_alternatives((huge_fam,), comp, old_rows, new_rows, None)  # type: ignore[arg-type]
    assert time.perf_counter() - t0 < 0.05
    assert out_huge is huge_fam and not called

    # 3. Real ReleaseFamily just over cap (cap + 1) stays unmodified and triggers UNRESOLVED_FINAL_CORRESPONDENCE.
    over_panels = [*resolved_panels, resolved_panels[-1].copy()]
    over_panels[-1][1, 2] = k + cap + 5
    fam_over = ReleaseFamily.from_mapping(
        dict(start=0, stop=w, reason="same_k_equal_F", status="", unresolved_search=False, panels=tuple(over_panels))
    )
    (out_over,) = _rebind_release_alternatives((fam_over,), comp, old_rows, new_rows, None)
    assert out_over is fam_over and not called

    axes = ReleaseAxes(0, w, new_rows, np.array([0, 2, 4], dtype=np.int64))
    rel = release_founders(
        (axes,),
        ((np.arange(6, dtype=np.int64), np.zeros((k, 6), dtype=np.int8)),),
        (out_over,),
        nominal_components=(FounderComponent(0, w, new_rows),),
    )
    assert rel.assembly_continuation_unverified_records == 1
    rec = rel.segments[0].continuation_unverified[0]
    assert rec["status"] == CONTINUATION_UNVERIFIED
    assert rec["cause"] == FINAL_CORRESPONDENCE_NOT_ESTABLISHED
    assert rec["unresolved_search"] is True

    # 4. Direct call to _rebind_family with > cap panels returns None immediately.
    monkeypatch.undo()
    assert (
        _rebind_family(
            _UntouchedHugePanels(cap + 1), (), old_rows, new_rows, [], [0], {0: np.array([1])},
            0, 0, (), (), (), same_k=True,
        )
        is None
    )


def test_join_code_roots_excludes_release_gap_refit_and_framework():
    """CR/REL/gap_refit edits add zero unexpected modules to JOIN_CODE_ROOTS."""
    closure = set(dependency_closure(JOIN_CODE_ROOTS))
    assert "haplotype_reconstruction.science.assembly.count_rule.shadow_family" in closure
    assert "haplotype_reconstruction.science.assembly.count_rule.geometry" in closure
    assert "haplotype_reconstruction.science.assembly.release" not in closure
    assert "haplotype_reconstruction.stages.assembly.gap_refit" not in closure
    assert "haplotype_reconstruction.stages.framework" not in closure
