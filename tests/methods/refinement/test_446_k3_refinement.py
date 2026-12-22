"""Batch B (v4.46 K^3 refinement) unit, invariance, and scale tests.

Covers:
- R-1: unrefitted F0 deletion screening, shared score-ledger reuse, whole-cut tie-class retention,
  and 0/1 swap / row-permutation / chromosome-mirror invariance.
- R-1g: read-only cached self-gate evidence lookup (argmin G_free + tie class, or prescreen-rejected
  row) with zero extra Viterbi or prescreen calls.
- R-3b: refitted galloping and binary search on K (30 -> 15 in <= 9 rounds incl. direct 15 -> 14 check,
  re-linking redundant rows, single-step unimodal overshoot guard, fast-path equivalence for
  K_drop in {0, 1}, 3-way symmetry, _RootStart batch-drop tuples, and CountDecisionRecord
  encode/decode compatibility).
- R-4: exact factored dominance precomputation (A_{p,j}, B_j, C_{j,l}) parity vs fallback
  _check_kept_dominance, binary-search _canonical_restricted parity with bounded fixing count,
  and K = 12..30 adversarial windows finishing under the default work_budget (incl. b = 1 and b = 4)
  with clean seeded_search hand-off on frontier overflow.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import (
    ComponentRefinement,
    FitAcceptanceTotals,
    FitSummary,
    FitWorkCounters,
)
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule.criterion import founder_code
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import founder_gate
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import count, fit, proposals
from haplotype_reconstruction.science.assembly.refinement.emissions import pair_index
from haplotype_reconstruction.science.assembly.refinement.fit import Fit, FitLedger, SweepEngine
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DEFAULT_DELETION_GALLOP_START,
    DEFAULT_DELETION_SCREEN_CAP,
    DOMINANCE_CACHE_BYTES,
    HYBRID_FRONTIER,
    RefinementParameters,
)
from haplotype_reconstruction.stages.assembly.records import decode_refinement, encode_refinement
from tests.methods.refinement import _builders as B
from tests.methods.refinement.test_count_replays import count_fixture
from tests.methods.refinement.test_w3d2_beam_search_proposals_perf import _assert_zero_undeclared

pytestmark = pytest.mark.method_unit("rc09", "rc11", "rc12", "rc13", "rs05", "rs06", "rs07")


# ---------------------------------------------------------------------------------------------- helpers
def _make_panels(blocks: int, rows_per_block: int, sites: int = 6, seed: int = 446) -> tuple[PreparedPanel, ...]:
    rng = np.random.default_rng(seed)
    panels = []
    for b in range(blocks):
        seen: set[bytes] = set()
        picked = []
        while len(picked) < rows_per_block:
            row = rng.integers(0, 2, size=sites, dtype=np.int8)
            raw = row.tobytes()
            if raw not in seen:
                seen.add(raw)
                picked.append(row)
        local = np.stack(picked, axis=0)
        positions = (np.arange(b * sites, (b + 1) * sites, dtype=np.int64) + 1) * B.SITE_SPACING
        panels.append(
            PreparedPanel(
                b,
                b * sites,
                positions,
                np.ones(sites, np.bool_),
                local.copy(),
                local.copy(),
                local.astype(np.float64),
                np.ones(local.shape, np.float64),
            )
        )
    return tuple(panels)


def _canonical_rows(panel: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(panel, dtype=np.int64)
    order = sorted(range(len(arr)), key=lambda i: tie_rules.path_key(arr[i]))
    return np.ascontiguousarray(arr[order], dtype=np.int64)


class _StubEngine:
    """Minimal deterministic SweepEngine stand-in for fast K <= 30 count-rule tests."""

    def __init__(
        self,
        score_fn,
        *,
        samples: int = 16,
        blocks: int = 2,
        rows_per_block: int = 16,
        converge_fn=None,
        screen_cap: int = DEFAULT_DELETION_SCREEN_CAP,
        gallop_start: int = DEFAULT_DELETION_GALLOP_START,
        reverse: bool = False,
    ):
        self._score_fn = score_fn
        self._converge_fn = converge_fn
        self.samples = int(samples)
        self.blocks = int(blocks)
        self.config = RefinementParameters(
            polish=False,
            deletion_screen_cap=screen_cap,
            deletion_gallop_start=gallop_start,
            alternative_branches=4,
        )
        self.reverse = bool(reverse)
        self.census = None
        self.census_prefix = None
        self.reused_fits = 0
        self.branch_key = "nominal"
        self.ledger = FitLedger()
        self.score_calls = 0
        self.converge_calls: list[tuple[str, tuple]] = []
        offsets = np.arange(0, (blocks + 1) * 6, 6, dtype=np.int64)
        self.workspace = SimpleNamespace(
            samples=self.samples,
            blocks=self.blocks,
            sites=int(offsets[-1]),
            offsets=offsets,
            leaves=np.zeros((blocks * rows_per_block, 6), dtype=np.int16),
            count_samples=np.arange(self.samples, dtype=np.int64),
            evidence=np.zeros((self.samples, int(offsets[-1]), 3), dtype=np.float32),
            windows=SimpleNamespace(view=lambda k: None),
        )

    def normalisers(self, founders: int, budget) -> np.ndarray:
        return np.zeros(self.samples, dtype=np.float64)

    def per_sample(self, panel, budget) -> np.ndarray:
        arr = _canonical_rows(np.asarray(panel, dtype=np.int64))
        key = tie_rules.panel_key(arr)
        cached = self.ledger.scores.get(key)
        if cached is not None:
            return cached
        self.score_calls += 1
        vec = np.asarray(self._score_fn(arr), dtype=np.float64)
        assert vec.shape == (self.samples,)
        self.ledger.remember_score(key, vec)
        return vec

    def fit_scores(self, label: str, panel, budget) -> np.ndarray:
        key = tie_rules.panel_key(panel)
        vec = self.ledger.fit_scores.pop(label, None)
        if vec is None:
            vec = self.per_sample(panel, budget)
        self.ledger.publish_score(key, vec)
        return vec

    def branch(self, choices, input_key=None):
        child = copy.copy(self)
        child.ledger = self.ledger.branch(choices)
        child.reused_fits = 0
        child.branch_key = f"branch_{len(choices)}_{abs(hash(repr(input_key))) % 100000}"
        return child

    def bind_fits(self, n: int, specs) -> list[int]:
        return list(range(int(n)))

    def converge(self, start, label: str, budget, initial_scores=None, ordinal=None) -> Fit:
        arr = _canonical_rows(np.asarray(start, dtype=np.int64))
        s0 = self.per_sample(arr, budget) if initial_scores is None else np.asarray(initial_scores, np.float64)
        out = arr if self._converge_fn is None else _canonical_rows(self._converge_fn(arr))
        assert out.shape == arr.shape
        s1 = self.per_sample(out, budget)
        f0, f1 = float(np.sum(s0)), float(np.sum(s1))
        self.converge_calls.append((str(label), tie_rules.panel_key(arr)))
        self.ledger.fit_scores[str(label)] = s1
        summary = FitSummary(
            label=str(label),
            founders=int(len(out)),
            F0=f0,
            F=f1,
            converged=True,
            sweeps=1,
            first="forward",
            F_fwd=f1,
            F_rev=f1,
            max_frontier=1,
            frontier_fallbacks=0,
            accepted=FitAcceptanceTotals(**{f.name: 0 for f in dataclasses.fields(FitAcceptanceTotals)}),
            max_deviation=0.0,
            work_counters=FitWorkCounters(),
        )
        return Fit(rows=out, summary=summary, weak_junctions=())

    def minimum_switches(self, panel, budget) -> int:
        return 0


def _disable_option_bounds(monkeypatch, samples: int):
    def fake_opt(leaves, offsets, win, target):
        blocks = len(offsets) - 1
        # Keep the bound strictly loose so every count round executes against _StubEngine.
        return np.full((blocks, samples), 1e12, dtype=np.float64), np.arange(blocks + 1, dtype=np.int64)

    monkeypatch.setattr(count, "option_scores", fake_opt)
    monkeypatch.setattr(count, "_coupled_deletion_bound_excludes", lambda *a, **kw: (False, None, None))
    # _StubEngine supplies an arbitrary scoring law, with no allele
    # windows. Both grouped Viterbi routes must use its per_sample oracle.
    monkeypatch.setattr(count, "_family_scores", lambda *a, **kw: None)
    monkeypatch.setattr(count, "_bounded_family_scores", lambda *a, **kw: None)


def _swap_synthetic(syn: B.Synthetic) -> B.Synthetic:
    panels = []
    for p in syn.panels:
        rel = np.where(p.released >= 0, 1 - p.released, p.released)
        inf = np.where(p.inference >= 0, 1 - p.inference, p.inference)
        panels.append(
            PreparedPanel(
                p.block,
                p.site_start,
                p.positions.copy(),
                p.kept.copy(),
                rel,
                inf,
                1.0 - p.alt_probability,
                p.support.copy(),
            )
        )
    ev = np.ascontiguousarray(syn.evidence[..., [2, 1, 0]])
    return replace(syn, panels=tuple(panels), evidence=ev)


def _mirror_synthetic(syn: B.Synthetic) -> B.Synthetic:
    blocks = len(syn.panels)
    sites_total = int(syn.evidence.shape[1])
    panels = []
    start = 0
    for new_b, p in enumerate(reversed(syn.panels)):
        m = len(p.positions)
        positions = (np.arange(start, start + m, dtype=np.int64) + 1) * B.SITE_SPACING
        panels.append(
            PreparedPanel(
                new_b,
                start,
                positions,
                p.kept[::-1].copy(),
                p.released[:, ::-1].copy(),
                p.inference[:, ::-1].copy(),
                p.alt_probability[:, ::-1].copy(),
                p.support[:, ::-1].copy(),
            )
        )
        start += m
    ev = np.ascontiguousarray(syn.evidence[:, ::-1, :])
    comp = FounderComponent(0, blocks, np.ascontiguousarray(syn.component.rows[:, ::-1], np.int32))
    positions_all = (np.arange(sites_total, dtype=np.int64) + 1) * B.SITE_SPACING
    return replace(syn, panels=tuple(panels), evidence=ev, component=comp, positions=positions_all)


def _permute_rows_synthetic(syn: B.Synthetic, perm: list[int]) -> B.Synthetic:
    comp = FounderComponent(0, len(syn.panels), np.ascontiguousarray(syn.component.rows[perm], np.int32))
    return replace(syn, component=comp)


def _build_window_fixture(seed: int, k: int, r: int, bin_counts: list[int], samples: int, *, penalty: float = 2.0):
    rng = np.random.default_rng(seed)
    q = k * (k + 1) // 2
    qr = r * (r + 1) // 2
    units = len(bin_counts)
    arrays = [rng.normal(scale=0.8, size=(samples, qr, bu)).astype(np.float64) for bu in bin_counts]
    em = List(arrays)
    cols = rng.integers(0, r, size=(units, k), dtype=np.int64)
    sizes = np.full(units, r, dtype=np.int64)
    start = rng.normal(scale=0.3, size=(samples, q))
    end = rng.normal(scale=0.3, size=(samples, q))
    return em, arrays, cols, sizes, start, end, penalty


# ---------------------------------------------------------------------------------------------- parameters
def test_refinement_parameters_k3_defaults_and_validation():
    assert DEFAULT_DELETION_SCREEN_CAP == 6
    assert DEFAULT_DELETION_GALLOP_START == 2
    assert DOMINANCE_CACHE_BYTES == 128 << 20
    cfg = RefinementParameters()
    assert cfg.deletion_screen_cap == 6
    assert cfg.deletion_gallop_start == 2
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            RefinementParameters(deletion_screen_cap=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            RefinementParameters(deletion_gallop_start=bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------- R-1
def test_r1_screen_top_c_short_circuit_and_full_cut_tie_class():
    X = np.array([[i, i] for i in range(8)], dtype=np.int64)
    # Dropping founder i leaves total score drop_val[i]; larger is better (cheaper to drop).
    drop_val = {0: 100.0, 1: 990.0, 2: 400.0, 3: 950.0, 4: 900.0, 5: 300.0, 6: 200.0, 7: 850.0}

    def score_distinct(panel):
        present = {int(r[0]) for r in panel}
        missing = set(range(8)) - present
        total = 1000.0 if not missing else drop_val[next(iter(missing))]
        return np.full(8, total / 8.0)

    eng = _StubEngine(score_distinct, samples=8)
    team = B.team(1)
    # Short-circuit when len(chosen) <= screen_cap: zero scoring calls.
    assert count._screen_deletion_candidates(eng, X, 1000.0, [0, 3, 5], 3, team) == [0, 3, 5]
    assert eng.score_calls == 0

    # Top-3 distinct: indices 1 (990), 3 (950), 4 (900), returned in `chosen` order.
    kept = count._screen_deletion_candidates(eng, X, 1000.0, list(range(8)), 3, team)
    assert kept == [1, 3, 4]
    assert eng.score_calls == 8

    # Whole-cut tie class: 3rd (900.0), 4th, and 5th sit within 0.1 * refine_F quantum of 900.0;
    # all three must be kept (5 total > c = 3), while clearly lower 6th..8th are excluded.
    q = float(tie_rules.quantum("refine_F", 1000.0))
    eps = 0.05 * q
    drop_tie = {0: 990.0, 1: 950.0, 2: 900.0 + eps, 3: 900.0, 4: 900.0 - eps, 5: 800.0, 6: 700.0, 7: 600.0}
    eng_tie = _StubEngine(
        lambda p: np.full(8, drop_tie[next(iter(set(range(8)) - {int(r[0]) for r in p}))] / 8.0), samples=8
    )
    assert count._screen_deletion_candidates(eng_tie, X, 1000.0, list(range(8)), 3, team) == [0, 1, 2, 3, 4]

    # Exact 8-way tie at c = 3 is capped to 2 * c = 6 in deterministic canonical order (R-NEW-2);
    # an exact 6-way tie (== 2 * c) retains all 6.
    eng_all = _StubEngine(lambda p: np.full(8, 500.0 / 8.0), samples=8)
    assert count._screen_deletion_candidates(eng_all, X, 1000.0, list(range(8)), 3, team) == list(range(6))
    assert count._screen_deletion_candidates(eng_all, X, 1000.0, list(range(6)), 3, team) == list(range(6))


@pytest.mark.parametrize("founders", [7, 30])
def test_nearly_exhaustive_screen_refits_last_eligible_row_in_proposal_order(founders):
    # A private path can make the eligible subset smaller than the panel.
    X = np.column_stack((np.arange(founders), np.arange(founders)[::-1]))
    eligible = [2, 5, 4, 1, 6, 0, 3]
    for mirrored in (False, True):
        panel = X[:, ::-1].copy() if mirrored else X
        for order in (eligible, eligible[::-1]):
            def score(rows):
                missing, = set(range(founders)) - set(rows[:, int(mirrored)])
                return np.full(8, (1000 - missing) / 8)

            engine = _StubEngine(score, samples=8, rows_per_block=founders, reverse=mirrored)
            chosen = count._screen_deletion_candidates(engine, panel, 1000.0, order, 6, B.team(1))
            assert chosen == order
            assert engine.score_calls == 7
            short = count._screen_deletion_candidates(engine, panel, 1000.0, order, 5, B.team(1))
            assert short == [d for d in order if d < 5]
            extra = count._screen_deletion_candidates(
                engine, panel, 1000.0, order, 5, B.team(1), extra_candidates=(5,),
            )
            assert extra == order
            assert engine.score_calls == 7  # Reuse the score ledger across the three screens.


@pytest.mark.parametrize("mode", ["ordinary", "tie", "guard"])
@pytest.mark.parametrize("reverse", [False, True])
def test_last_deletion_refit_reaches_count_and_adjacent_guard(monkeypatch, mode, reverse):
    # Seven distinct rows. Deleting row 6 ranks last before refitting, but
    # enables a path change that rescues the six-row fit. In the batch case
    # the good six-row fit must veto a plausible jump from seven to five.
    samples = 20
    _disable_option_bounds(monkeypatch, samples)
    panels = _make_panels(2, 12, sites=12, seed=457)
    cost = founder_code([12, 12])
    c6 = cost.at(6, include_start=False).threshold
    c7 = cost.at(7, include_start=False).threshold
    extra = 2 if mode == "guard" else 0
    original = [(i, i + 1) for i in range(7 + extra)]
    rescued = [(i, i + 1) for i in range(5)] + [(5, 10)]
    alternative = [(i, i + 1) for i in range(5)] + [(5, 11)]

    def orient(rows):
        arr = np.asarray(rows, dtype=np.int64)
        return arr[:, ::-1].copy() if reverse else arr

    def converge(rows):
        if len(rows) == 6:
            ids = set(orient(rows)[:, 0])
            if ids == set(range(6)):
                return orient(rescued)
            if mode == "tie" and ids == set(range(1, 7)):
                return orient(alternative)
        return rows

    def score(rows):
        k = len(rows)
        paths = orient(rows)
        ids = set(paths[:, 0])
        if len(ids) != k or len(set(paths[:, 1])) != k:
            # A shadow replaces the private cells by rows already present.
            # Penalise that lost sequence independently of the panel size.
            loss = 4000.0
        elif k >= 7:
            # The first two rounds discard the surplus rows.
            loss = 100.0 * len(set(range(7)) - ids) + (8 in ids)
        elif k == 6 and np.max(paths[:, 1]) >= 10:
            loss = 1.5 * c7 if mode == "tie" else 0.0
        elif k == 6:
            loss = 4 * c7 + min(set(range(7)) - ids)
        elif k == 5 and mode == "guard":
            loss = 1.4 * c6
        else:
            loss = (7 - k) * 200.0
        return np.full(samples, (10000.0 - loss) / samples)

    class DistinctEvidence:
        # Equal objective scores need not give equal carrier evidence for
        # the seventh row after the other six have been relinked.
        def bound_skips(self, larger, threshold):
            return False

        def admits(self, larger, row, stage, threshold, smaller):
            return len(larger) != 7 or 10 not in orient(smaller)[:, 1]

    engine = _StubEngine(score, samples=samples, rows_per_block=12, converge_fn=converge, reverse=reverse)
    geom = RowGeometry.from_panels(panels[::-1] if reverse else panels)
    rows = orient(original[::-1] if reverse else original)
    result = count.count_pass(
        engine, geom, rows, cost, CountRuleParameters(shadow_combinations=8), B.team(1), ("last-refit", 457),
        gate=DistinctEvidence() if mode == "tie" else None,
    )
    assert tie_rules.panel_key(result.rows) == tie_rules.panel_key(orient(rescued))
    if mode == "guard":
        assert any(
            sa.get("overshoot_guarded") for d in result.decisions if d.founders == 7
            for sa in (d.shadow_alternatives or ())
        )
    if mode == "tie":
        first = result.decisions[0]
        assert first.ambiguous and not first.tie_decisions_agree
        assert set(first.unresolved_panels) == {tie_rules.panel_key(rows), tie_rules.panel_key(orient(rescued))}
    else:
        assert not result.ambiguous


def test_last_candidate_cannot_expand_a_truncated_tie_class():
    X = np.repeat(np.arange(7)[:, None], 2, axis=1)
    engine = _StubEngine(lambda rows: np.ones(8), samples=8)
    kept = count._screen_deletion_candidates(engine, X, 8.0, list(range(7)), 3, B.team(1))
    assert len(kept) == 6


def test_r1_screen_reuses_score_ledger_on_real_engine(monkeypatch):
    syn = B.make_component(44601, founders=7, blocks=2, sites=5, samples=12)
    ws = B.workspace(syn)
    engine = SweepEngine(ws, None, RefinementParameters(polish=False, deletion_screen_cap=3), None)
    team = B.team(1)
    X = np.ascontiguousarray(syn.component.rows, np.int64)
    F = float(np.sum(engine.per_sample(X, team)))

    calls = 0
    orig = fit.score_panel

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(fit, "score_panel", spy)
    kept = count._screen_deletion_candidates(engine, X, F, list(range(7)), 3, team)
    assert len(kept) >= 3 and calls == 7

    # Subsequent _death_class and _scores_many on screened deletions must hit the shared ledger.
    calls = 0
    _ = count._death_class(engine, X, team)
    _ = count._scores_many(engine, [np.delete(X, d, axis=0) for d in kept], team, "reuse")
    assert calls == 0


def test_r1_screen_invariance_swap_row_perm_and_mirror():
    # Separated real-engine component with 7 distinct founders and unequal carrier counts.
    copies = [1, 1, 2, 3, 4, 5, 6]
    carriers = np.repeat(np.arange(7), copies)
    labels = np.broadcast_to(carriers[:, None, None], (len(carriers), 2, 3)).copy()
    syn = B.make_component(44602, founders=7, blocks=3, sites=6, samples=len(carriers), labels=labels)
    team = B.team(1)

    def kept_paths(s: B.Synthetic, *, reverse: bool = False):
        eng = SweepEngine(B.workspace(s), None, RefinementParameters(polish=False), None, reverse=reverse)
        X = np.ascontiguousarray(s.component.rows, np.int64)
        F = float(np.sum(eng.per_sample(X, team)))
        kept = count._screen_deletion_candidates(eng, X, F, list(range(len(X))), 3, team)
        return {tie_rules.path_key(X[d]) for d in kept}

    base = kept_paths(syn)
    assert len(base) == 3
    assert kept_paths(_swap_synthetic(syn)) == base
    perm = [5, 2, 6, 0, 4, 1, 3]
    assert kept_paths(_permute_rows_synthetic(syn, perm)) == base
    mirrored = kept_paths(_mirror_synthetic(syn))
    assert {tuple(reversed(p)) for p in mirrored} == base

    # Tied cut-class invariance under row permutation and mirror reversal on _StubEngine.
    X = np.array([[i, (i * 3 + 1) % 8, (i * 5 + 2) % 8] for i in range(8)], dtype=np.int64)
    vals = {0: 990.0, 1: 950.0, 2: 900.0, 3: 900.0, 4: 900.0, 5: 700.0, 6: 600.0, 7: 500.0}
    by_path = {tie_rules.path_key(X[i]): vals[i] for i in range(8)}
    p_perm = [4, 7, 1, 0, 6, 3, 5, 2]
    for X_t, reverse_keys in ((X, False), (X[p_perm], False), (X[:, ::-1], True)):
        key_set = {tie_rules.path_key(r) for r in X_t}
        map_t = {(tuple(reversed(k)) if reverse_keys else k): v for k, v in by_path.items()}
        eng = _StubEngine(
            lambda p, ks=key_set, mt=map_t: np.full(
                4, mt[next(iter(ks - {tie_rules.path_key(r) for r in p}))] / 4.0
            ),
            samples=4,
            blocks=3,
        )
        got = count._screen_deletion_candidates(eng, X_t, 1000.0, list(range(8)), 3, team)
        got_orig = {tuple(reversed(tie_rules.path_key(X_t[d]))) if reverse_keys else tie_rules.path_key(X_t[d]) for d in got}
        assert got_orig == {tie_rules.path_key(X[i]) for i in range(5)}


# ---------------------------------------------------------------------------------------------- R-1g
def test_r1g_cached_self_evidence_and_zero_extra_viterbi(monkeypatch):
    syn = B.make_component(44603, founders=7, blocks=2, sites=5, samples=8)
    ws = B.workspace(syn)
    gate = founder_gate(
        syn.panels,
        syn.genetic_map,
        ws.evidence,
        np.arange(int(ws.offsets[-1]), dtype=np.int64),
        reset_rate=RefinementParameters().reset_rate,
        map_probability_floor=RefinementParameters().map_probability_floor,
        leaves=ws.leaves,
    )
    # Any live Viterbi or prescreen execution must fail the test immediately.
    for attr in ("panel_evidence", "bound_skips", "_mosaic_evidence_components", "_prescreen_row"):
        monkeypatch.setattr(gate, attr, lambda *a, _a=attr, **kw: (_ for _ in ()).throw(AssertionError(f"called {_a}")))

    X = np.ascontiguousarray(syn.component.rows, np.int64)
    raw = X.tobytes()
    pkey = (X.shape, raw)
    thr = 100.0
    drop_f0 = {0: 990.0, 1: 980.0, 2: 970.0, 3: 500.0, 4: 400.0, 5: 300.0, 6: 200.0}
    eng = _StubEngine(
        lambda p: np.full(8, drop_f0[next(iter(set(range(7)) - {int(r[0]) for r in p}))] / 8.0), samples=8
    )
    team = B.team(1)

    # Empty cache: nothing returned, no extra slot.
    g_arr, rej = gate.cached_self_evidence(X, thr)
    assert g_arr is None and rej == {}
    assert count._screen_deletion_candidates(
        eng, X, 1000.0, list(range(7)), 3, team, gate_evidence=(g_arr, rej), threshold=thr
    ) == [0, 1, 2]

    # Explicit _panel_evidence payload with tied argmin G_free <= thr outside top-3 (rows 5 and 6).
    q = float(tie_rules.quantum("refine_F", thr))
    g_vec = np.array([250.0, 220.0, 210.0, 180.0, 90.0, 25.0, 25.0 + 0.05 * q], dtype=np.float64)
    gate._panel_evidence[pkey] = (g_vec, np.zeros(7, dtype=np.float64))
    assert count._screen_deletion_candidates(
        eng, X, 1000.0, list(range(7)), 3, team, gate_evidence=gate.cached_self_evidence(X, thr), threshold=thr
    ) == [0, 1, 2, 5, 6]
    # Returned vector is a copy (mutating it does not corrupt the cache).
    g_copy, _ = gate.cached_self_evidence(X, thr)
    assert g_copy is not None
    g_copy[5] = -999.0
    # 25.0 was stored directly into the cache and must be read back unchanged.
    assert gate._panel_evidence[pkey][0][5] == 25.0

    # Explicit argmin already inside top-3 (row 1): deduplicated, still length 3.
    gate._panel_evidence[pkey] = (np.array([200.0, 10.0, 200.0, 200.0, 200.0, 200.0, 200.0]), np.zeros(7))
    assert count._screen_deletion_candidates(
        eng, X, 1000.0, list(range(7)), 3, team, gate_evidence=gate.cached_self_evidence(X, thr), threshold=thr
    ) == [0, 1, 2]

    # Explicit min(G_free) strictly above threshold: no extra slot.
    gate._panel_evidence[pkey] = (np.full(7, 150.0), np.zeros(7))
    assert count._screen_deletion_candidates(
        eng, X, 1000.0, list(range(7)), 3, team, gate_evidence=gate.cached_self_evidence(X, thr), threshold=thr
    ) == [0, 1, 2]

    # Explicit _panel_prescreen (atomic prescreen scan): row 4 <= margin_thr kept; row 5 > margin_thr ignored.
    # Bare _pruned_upper entries without a complete _panel_prescreen scan are ignored (ADV47-03-08).
    gate._panel_evidence.clear()
    margin_thr = gate._prescreen_margin(thr)
    gate._pruned_upper[(X.shape, raw, 4, None)] = margin_thr - 1.0
    assert gate.cached_self_evidence(X, thr) == (None, {})
    gate._panel_prescreen[pkey] = (margin_thr, {4: margin_thr - 1.0, 5: margin_thr + 1.0})
    assert count._screen_deletion_candidates(
        eng, X, 1000.0, list(range(7)), 3, team, gate_evidence=gate.cached_self_evidence(X, thr), threshold=thr
    ) == [0, 1, 2, 4]


# ---------------------------------------------------------------------------------------------- R-3b
def test_r3b_gallop_and_binary_search_30_to_15_and_serialization(monkeypatch):
    _disable_option_bounds(monkeypatch, 16)
    panels = _make_panels(blocks=2, rows_per_block=15, sites=6, seed=44610)
    geom = RowGeometry.from_panels(panels)
    true_paths = [(i, i) for i in range(15)]
    spurious_paths = [(i, (i + 1) % 15) for i in range(15)]
    X = np.array(true_paths + spurious_paths, dtype=np.int64)
    # Give each true founder a distinct large weight so there are no score ties and all 15 survive.
    weights = {p: 1000.0 + i * 10.0 for i, p in enumerate(true_paths)}
    # Small distinct zero-threshold offsets for spurious rows so drop order is unambiguous.
    samples = 16

    def score_fn(panel):
        present = {tie_rules.path_key(r) for r in panel}
        total = sum(w for p, w in weights.items() if p in present)
        return np.full(samples, total / samples)

    eng = _StubEngine(score_fn, samples=samples, blocks=2, rows_per_block=15, screen_cap=4, gallop_start=2)
    cost = founder_code([15, 15])
    rule = CountRuleParameters(shadow_combinations=8)
    res = count.count_pass(eng, geom, X, cost, rule, B.team(1), ("r3b-30-15", 1))

    assert len(res.rows) == 15
    assert {tie_rules.path_key(r) for r in res.rows} == set(true_paths)
    # 8 gallop/binary-search probes plus 1 direct step-1 confirmation round (15 -> 14) per ADV_REF_REST P1 #4b.
    assert len(res.decisions) <= 9
    batch_decs = [
        d for d in res.decisions if any("dropped_founders" in sa for sa in (d.shadow_alternatives or ()))
    ]
    assert batch_decs, "Expected at least one batch-drop decision during galloping/binary search"
    assert all(d.schema == 4 for d in res.decisions)

    # Round-trip through contracts/stages encode_refinement / decode_refinement.
    ref_rec = ComponentRefinement(
        component=0,
        start=0,
        stop=2,
        changed=True,
        reason="refined",
        founders_before=30,
        founders=15,
        F0=float(np.sum(score_fn(X))),
        F=float(res.F),
        changed_local_rows=0,
        bin_size=6,
        coarse_units=None,
        path_code=float(cost.at(15).threshold),
        decisions=tuple(res.decisions),
        fits=tuple(res.fits),
        ambiguous=bool(res.ambiguous),
        final_fit=res.final_fit,
        weak_label_junctions=(),
        elapsed_seconds=0.1,
        tie_events=None,
    )
    decoded = decode_refinement(encode_refinement(ref_rec))
    assert len(decoded.decisions) == len(res.decisions)
    assert decoded.decisions[0].schema == 4
    for orig_d, dec_d in zip(res.decisions, decoded.decisions, strict=True):
        assert dec_d.smaller_fit == orig_d.smaller_fit
        assert dec_d.refitted == orig_d.refitted
        assert dec_d.selected == orig_d.selected


def test_r3b_twin_proof_25_to_15(monkeypatch):
    _disable_option_bounds(monkeypatch, 16)
    panels = _make_panels(blocks=2, rows_per_block=15, sites=6, seed=44611)
    geom = RowGeometry.from_panels(panels)
    twins = [(i, i) for i in range(10)]
    singletons = [(i, i) for i in range(10, 15)]
    X = np.array(twins + twins + singletons, dtype=np.int64)
    all_true = set(twins + singletons)

    # Direct check on _batch_deletion_starts: dropping 4 or 10 rows never drops both copies of any twin pair,
    # and the leading greedy-private / twin-safe start preserves all 15 unique founders (10 twins + 5 singletons).
    f0 = [15000.0] * 20 + [14000.0] * 5
    twin_set = set(twins)
    for step in (4, 10):
        starts = count._batch_deletion_starts(X, step, 6, f0, 15000.0, None, reverse=False)
        assert 1 <= len(starts) <= 6
        assert all_true.issubset({tie_rules.path_key(r) for r in np.delete(X, starts[0], axis=0)})
        for dropped in starts:
            assert len(dropped) == step
            kept = {tie_rules.path_key(r) for r in np.delete(X, dropped, axis=0)}
            assert twin_set.issubset(kept), f"step={step} dropped both copies of a twin: {twin_set - kept}"

    samples = 16

    def score_fn(panel):
        present = {tie_rules.path_key(r) for r in panel}
        return np.full(samples, 1000.0 * len(present & all_true) / samples)

    eng = _StubEngine(score_fn, samples=samples, blocks=2, rows_per_block=15, screen_cap=6, gallop_start=2)
    cost = founder_code([15, 15])
    rule = CountRuleParameters(shadow_combinations=8)
    res = count.count_pass(eng, geom, X, cost, rule, B.team(1), ("r3b-25-15", 2))
    assert len(res.rows) == 15
    assert {tie_rules.path_key(r) for r in res.rows} == all_true
    assert len(res.decisions) <= 8


def test_r3b_relinking_and_overshoot_guard(monkeypatch):
    _disable_option_bounds(monkeypatch, 20)
    panels = _make_panels(blocks=2, rows_per_block=12, sites=6, seed=44612)
    geom = RowGeometry.from_panels(panels)
    cost = founder_code([12, 12])
    rule = CountRuleParameters(shadow_combinations=8)
    samples = 20
    team = B.team(1)

    # (a) Re-linking: founder (0, 0) is split across chimeric pair (0, 10) and (10, 0), so dropping
    # either before refit loses 5000 >> C_K; refit (converge) re-links the lone remaining piece to (0, 0).
    true4 = {(0, 0), (1, 1), (2, 2), (3, 3)}
    split_a, split_b = (0, 10), (10, 0)
    spurious = [(1, 2), (2, 3), (3, 1)]
    X_relink = np.array([(1, 1), (2, 2), (3, 3), split_a, split_b, *spurious], dtype=np.int64)

    def relink_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        has_f0 = (0, 0) in present or (split_a in present and split_b in present)
        other = len(present & {(1, 1), (2, 2), (3, 3)})
        return np.full(samples, (5000.0 * (int(has_f0) + other)) / samples)

    def relink_converge(panel):
        rows = [tie_rules.path_key(r) for r in panel]
        if (0, 0) not in rows and ((split_a in rows) ^ (split_b in rows)):
            target = split_a if split_a in rows else split_b
            rows[rows.index(target)] = (0, 0)
        return np.array(rows, dtype=np.int64)

    # Verify F0 drops by 5000 before refit when removing split_a.
    assert float(np.sum(relink_score(X_relink)) - np.sum(relink_score(np.delete(X_relink, 3, axis=0)))) == 5000.0
    eng_rel = _StubEngine(
        relink_score, samples=samples, blocks=2, rows_per_block=12, converge_fn=relink_converge, gallop_start=2
    )
    res_rel = count.count_pass(eng_rel, geom, X_relink, cost, rule, team, ("r3b-relink", 3))
    assert len(res_rel.rows) == 4
    assert {tie_rules.path_key(r) for r in res_rel.rows} == true4

    # (b) Unimodal overshoot guard: 4 strong true founders + 1 weak-but-real founder #4 whose gain sits
    # strictly between C_5 (clearing LOSO too) and C_{6, 2} = C_5 + C_6, plus 5 zero-gain chimeras.
    # Starting at K = 10: 10->9 (r0), 9->8 (r1), 8->6 (r2), 6->2 (r3, rej), 6->4 (r4, 1.6*C_5 < C_{6,2},
    # must be caught by overshoot guard against K = 5!), then 6->5 (r5, acc) -> K* = 5.
    c5 = float(cost.at(5, include_start=False).threshold)
    c62 = float(count._CumulativeCode(cost, 2).at(6, include_start=False).threshold)
    weak_gain = 0.5 * (1.25 * c5 + c62)
    assert (samples - 1) / samples * weak_gain > c5 + 0.1 and weak_gain < c62 - 0.1
    strong = {(i, i): 2000.0 for i in range(4)}
    weak = (4, 4)
    chimeras = [(i, (i + 1) % 5) for i in range(5)]
    X_ov = np.array(list(strong) + [weak] + chimeras, dtype=np.int64)

    def ov_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        total = sum(w for p, w in strong.items() if p in present) + (weak_gain if weak in present else 0.0)
        return np.full(samples, total / samples)

    eng_ov = _StubEngine(ov_score, samples=samples, blocks=2, rows_per_block=12, gallop_start=2)
    res_ov = count.count_pass(eng_ov, geom, X_ov, cost, rule, team, ("r3b-overshoot", 4))
    assert len(res_ov.rows) == 5
    assert {tie_rules.path_key(r) for r in res_ov.rows} == set(strong) | {weak}
    assert any(
        sa.get("overshoot_guarded") for d in res_ov.decisions for sa in (d.shadow_alternatives or ())
    ), "Expected unimodal overshoot guard to fire on batch probe crossing the weak true founder"


def test_r3b_symmetry_fast_path_and_stepped_replay():
    # (a) _batch_deletion_starts row-perm & mirror invariance with distinct scores.
    X = np.array(
        [[i, i, i] for i in range(4)] + [[0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1]], dtype=np.int64
    )
    f0 = [100.0, 120.0, 140.0, 160.0, 990.0, 980.0, 970.0, 960.0]
    g_free = np.array([500.0, 480.0, 460.0, 440.0, 10.0, 20.0, 30.0, 40.0])

    def retained_keys(arr, scores, gf, *, flip_cols: bool = False):
        starts = count._batch_deletion_starts(arr, 3, 4, scores, 1000.0, gf, reverse=False)
        out = []
        for dropped in starts:
            kept = np.delete(arr, dropped, axis=0)
            out.append(tuple(sorted(tie_rules.path_key(r[::-1] if flip_cols else r) for r in kept)))
        return out

    base = retained_keys(X, f0, g_free)
    perm = [6, 1, 4, 7, 0, 3, 5, 2]
    assert retained_keys(X[perm], [f0[i] for i in perm], g_free[perm]) == base
    assert retained_keys(X[:, ::-1], f0, g_free, flip_cols=True) == base

    # (b) Fast path (K_drop in {0, 1}) is identical for gallop_start = 2 vs 100.
    team = B.team(1)
    for redundant in (False, True):
        fx = count_fixture(redundant=redundant, copies=6)
        geom = RowGeometry.from_panels(fx.panels)
        rows = np.ascontiguousarray(fx.component.rows, np.int64)
        rule = CountRuleParameters()
        outs = []
        for gs in (2, 100):
            eng = SweepEngine(B.workspace(fx), None, RefinementParameters(polish=False, deletion_gallop_start=gs), None)
            outs.append(count.count_pass(eng, geom, rows, founder_code([3, 3]), rule, team, ("fp", int(redundant))))
        assert_array_equal(outs[0].rows, outs[1].rows)
        assert outs[0].decisions == outs[1].decisions

    # (c) _RootStart with batch-drop tuple step: unambiguous correspondence vs ambiguous tie.
    ref0 = np.array(
        [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]], dtype=np.int64
    )
    ref_after = np.delete(ref0, (1, 3), axis=0)
    # Tied root differs in 1 cell on surviving row 0 ([9, 0, 0] vs [0, 0, 0]), preserving unique nearest rows.
    alt_ok = ref0.copy()
    alt_ok[0, 0] = 9
    eng = _StubEngine(lambda p: np.full(4, float(len(p))), samples=4, blocks=3)
    path = count._DeletionPath(start=ref0, steps=[("r2", (1, 3), ref_after)])
    # Even unique correspondences cannot prove a count decision on another panel.
    assert not count._RootStart(eng, alt_ok, path).merges(team)
    assert [lbl for lbl, _ in eng.converge_calls] == ["start"]
    assert count._RootStart(eng, ref0, path).merges(team)
    # Ambiguous root (duplicate rows 1 and 3) cannot merge.
    alt_amb = ref0.copy()
    alt_amb[3] = alt_amb[1]
    eng_amb = _StubEngine(lambda p: np.full(4, float(len(p))), samples=4, blocks=3)
    assert not count._RootStart(eng_amb, alt_amb, path).merges(team)

    # (d) Real SweepEngine K = 6 -> 3 with 0/1 swap, row-perm, and mirror invariance.
    sites = 6
    truth = np.tile(
        np.array(
            [
                [0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1],
                [0, 1, 0, 1, 0, 1],
            ],
            dtype=np.int8,
        ),
        (1, 2),
    )
    carriers = np.repeat(np.arange(3), 5)
    labels = np.broadcast_to(carriers[:, None, None], (len(carriers), 2, 2)).copy()
    start_rows = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [1, 2], [2, 0]], dtype=np.int32)
    syn6 = B.make_component(
        44613, founders=3, blocks=2, sites=sites, samples=len(carriers), truth=truth, labels=labels, start_rows=start_rows
    )

    def run_real(s: B.Synthetic):
        eng_r = SweepEngine(
            B.workspace(s),
            None,
            RefinementParameters(polish=False, deletion_screen_cap=4, deletion_gallop_start=2),
            None,
        )
        res = count.count_pass(
            eng_r,
            RowGeometry.from_panels(s.panels),
            np.ascontiguousarray(s.component.rows, np.int64),
            founder_code([3, 3]),
            CountRuleParameters(),
            team,
            ("real-6-3", 1),
        )
        return {tie_rules.path_key(r) for r in res.rows}, res.decisions

    base_rows, base_decs = run_real(syn6)
    assert base_rows == {(0, 0), (1, 1), (2, 2)}
    assert len(base_decs) <= 5
    assert run_real(_swap_synthetic(syn6))[0] == base_rows
    assert run_real(_permute_rows_synthetic(syn6, [4, 2, 5, 0, 3, 1]))[0] == base_rows
    assert {tuple(reversed(p)) for p in run_real(_mirror_synthetic(syn6))[0]} == base_rows


# ---------------------------------------------------------------------------------------------- R-4
@pytest.mark.parametrize("bin_counts", [[1, 1, 1, 1], [1, 3, 2, 1]])
def test_r4_factored_dominance_matches_fallback_and_reference(bin_counts: list[int]):
    k, r, samples = 4, 5, 5
    em, arrays, cols, sizes, start, end, penalty = _build_window_fixture(
        44620 + sum(bin_counts), k, r, bin_counts, samples, penalty=1.4
    )
    first, second = unordered_pairs(k)
    st_n, st_c = proposals._closed_start(start, penalty)
    en_c = proposals._closed_end(end, penalty)
    offs = np.zeros(len(bin_counts) + 1, dtype=np.int64)
    offs[1:] = np.cumsum(sizes)
    cands = np.concatenate([np.arange(r, dtype=np.int64) for _ in bin_counts])
    tabs = List()
    for u in range(len(bin_counts)):
        tabs.append(proposals._state_tables(em[u], cols[u], first, second))
    fz, bg = proposals._focal_layout(0, first, second)
    prefs, suffs, segs = List(), List(), List()
    for u in range(len(bin_counts)):
        pr, su, sg = proposals._unit_tables(*tabs[u], 0, bg)
        prefs.append(pr)
        suffs.append(su)
        segs.append(sg)
    upper = proposals.window_box(em, cols, cands, offs, 0, first, second, penalty, en_c, fz, bg, prefs, suffs, segs)
    inc = np.ascontiguousarray(cols[:, 0])
    lower = float(proposals.path_value(em, cols, 0, inc, first, second, penalty, st_n, st_c, en_c)) - 0.5
    no_work = np.zeros(0, dtype=np.int64)

    # ACT-55: factored (A, B, C) dominance is unconditional; window_dp rejects backstop > HYBRID_FRONTIER.
    st_f, val_f, path_f, fr_f, _ = proposals.window_dp(
        em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
        upper, lower, 0.0, 1e-6, HYBRID_FRONTIER, 1, fz, bg, prefs, suffs, segs, no_work,
    )
    with pytest.raises(ValueError):
        proposals.window_dp(
            em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
            upper, lower, 0.0, 1e-6, HYBRID_FRONTIER + 1, 1, fz, bg, prefs, suffs, segs, no_work,
        )
    assert st_f == proposals.OK
    assert fr_f >= 2
    ref_val = float(proposals.path_value(em, cols, 0, path_f, first, second, penalty, st_n, st_c, en_c))
    # Factored background maxima re-order float64 additions/maxes vs direct path_value; well inside 1e-9.
    assert_allclose(val_f, ref_val, rtol=1e-9, atol=1e-10)
    import itertools

    best_exact = -np.inf
    for cand in itertools.product(range(r), repeat=len(bin_counts)):
        v = float(proposals.path_value(em, cols, 0, np.asarray(cand, np.int64), first, second, penalty, st_n, st_c, en_c))
        if v > best_exact:
            best_exact = v
    # Optimum must match exact exhaustive enumeration over all r^units = 625 paths.
    assert_allclose(val_f, best_exact, rtol=1e-9, atol=1e-10)


def test_r4_canonical_restricted_binary_search_exact_on_ties():
    # Construct a 3-unit window with R = 8 rows where multiple non-incumbent paths achieve the exact optimum.
    k, r, units, samples = 3, 8, 3, 4
    q = k * (k + 1) // 2
    qr = r * (r + 1) // 2
    # Rows {2, 5, 7} on unit 0, {1, 4, 6} on unit 1, and {3, 6} on unit 2 all give identical optimal emission +2.0;
    # with suboptimal incumbent (0, 0, 0), canonicalization returns (2, 1, 3) for reverse=False and (7, 6, 6) for True.
    opt_sets = [{2, 5, 7}, {1, 4, 6}, {3, 6}]
    arrays = []
    for u in range(units):
        arr = np.full((samples, qr, 1), -1.0, dtype=np.float64)
        for row in opt_sets[u]:
            for other in range(r):
                arr[:, int(pair_index(row, other)), 0] = 0.0
        for row in opt_sets[u]:
            arr[:, int(pair_index(row, 0)), 0] = 2.0
        arrays.append(arr)
    em = List(arrays)
    cols = np.zeros((units, k), dtype=np.int64)
    sizes = np.full(units, r, dtype=np.int64)
    start = np.zeros((samples, q))
    end = np.zeros((samples, q))

    best_val = max(
        B.h_reference(arrays, cols, 0, np.array(p), 0.0, start, end)
        for p in itertools.product(range(r), repeat=units)
    )
    opt_paths = [
        p
        for p in itertools.product(range(r), repeat=units)
        if B.h_reference(arrays, cols, 0, np.array(p), 0.0, start, end) >= best_val - 1e-12
    ]
    assert len(opt_paths) == 3 * 3 * 2

    # Incumbent (0, 0, 0) is strictly suboptimal; binary-search canonicalization picks the lexicographic extremum.
    for reverse, expected in ((False, min(opt_paths)), (True, max(opt_paths))):
        work = proposals._new_work(10**12, samples, units, k, r, 1, HYBRID_FRONTIER)
        st, rows, _, dp, _, fx, td = proposals.solve_template(
            em, cols, sizes, np.array([0], dtype=np.int64), 0.0, start, end, 64, reverse, work
        )
        assert st[0] == proposals.CHANGED and bool(dp[0]) and int(td[0]) == 0
        assert tuple(int(x) for x in rows[0]) == expected
        assert int(fx[0]) <= units * (1 + math.ceil(math.log2(r)))
    _assert_zero_undeclared(proposals)


@pytest.mark.parametrize(
    ("k", "r", "w", "b", "samples"),
    [
        (12, 12, 12, 1, 2),
        (18, 18, 12, 1, 2),
        (24, 24, 12, 1, 2),
        (30, 30, 12, 1, 2),
        (30, 30, 12, 4, 2),
        (30, 30, 6, 1, 6),  # heterogeneous 6-sample window pushing frontier toward seeded_search hand-off
    ],
)
def test_r4_adversarial_k12_to_k30_within_work_budget(k: int, r: int, w: int, b: int, samples: int):
    rng = np.random.default_rng(44650 + k * 10 + b + samples)
    q = k * (k + 1) // 2
    qr = r * (r + 1) // 2
    em = List([rng.normal(scale=2.2, size=(samples, qr, b)).astype(np.float64) for _ in range(w)])
    cols = rng.integers(0, r, size=(w, k), dtype=np.int64)
    sizes = np.full(w, r, dtype=np.int64)
    focals = np.arange(k, dtype=np.int64)
    start = rng.normal(scale=0.3, size=(samples, q))
    end = rng.normal(scale=0.3, size=(samples, q))
    coeff = int(RefinementParameters().window_work_coefficient)
    budget = coeff * samples * w * b * b * (max(k, r) ** 3)
    work = proposals._new_work(budget, samples, w, k, r, b, HYBRID_FRONTIER)
    slim = proposals._store_limit(samples, k)
    st, rows, _, _, fr, _, _ = proposals.solve_template(em, cols, sizes, focals, 3.5, start, end, slim, False, work)
    assert int(work[2]) != proposals.WORK_LIMIT
    assert int(work[1]) < budget
    assert rows.shape == (k, w)
    assert len(st) == k
    if samples == 6:
        assert int(fr.max()) > HYBRID_FRONTIER
