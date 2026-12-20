"""Wave 5 refinement scientific correctness & mirror symmetry regression tests.

Covers:
- B-051: refinement `_gate_admits` signed `G_free` summation across all absent rows & normalized `mean_sw1`.
- B-052: `transition_intervals` double-uncalled `< 0` handling & `removed_events_raw` unshifted sites in guard.
- B-054: `refinement.run` passes `leaves=view.gate_leaves` into `founder_gate`.
- B-177: `long_repair` & `bridge_search` founder canonicalization, `convention` tie-breaks, and `> TOL` pre-filter.
- B-188: `seeded_search.best_intervals` excludes whole wishes agreeing with incumbent at endpoints.
- B-189: `beam._beam_forward_loop` transitive 2-pass selection & preservation of `> incumbent + quantum` offers.
- B-190: `symmetric_window_starts` palindromic window grids wired into fine, coarse, long, correction, and store bytes.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.refinement import (
    acceptance as acceptance_mod,
    beam as beam_mod,
    count as count_mod,
    gains as gains_mod,
    guard as guard_mod,
    polish_cache,
    proposals as proposals_mod,
    run as refinement_run,
    seeded_search,
)
from haplotype_reconstruction.science.assembly.refinement.acceptance import TOL
from haplotype_reconstruction.science.assembly.refinement.beam import (
    _beam_state_tables,
    _beam_template_shared,
    beam_template,
)
from haplotype_reconstruction.science.assembly.refinement.count import _gate_admits
from haplotype_reconstruction.science.assembly.refinement.guard import (
    canonical_sites,
    removed_events_raw,
    shared_savings,
    transition_intervals,
)
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.polish_cache import PolishStores, search_store_bytes, store_bytes
from haplotype_reconstruction.science.assembly.refinement.proposals import (
    RefinementWindows,
    symmetric_window_starts,
    window_templates,
)
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc08", "rs04", "rs06", "rs15", "rs16", "rs17")


def _assert_zero_undeclared(module, *, exclude: Collection[str] = ()) -> None:
    for decl in core_kernels.declarations():
        if decl.module != module.__name__ or not decl.overloads or decl.function in exclude:
            continue
        compiled = set(decl.dispatcher.overloads)
        undeclared = compiled - set(decl.overloads)
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"


# ---------------------------------------------------------------------------
# B-051: signed G_free accumulation & normalized mean_sw1 in _gate_admits
# ---------------------------------------------------------------------------


def test_b051_gate_admits_signed_sum_no_early_return_and_normalized_mean_sw1():
    """Negative dropout-shadow rows offset positive absent rows (no early exit), and mean_sw1 is
    dimensionally normalized against single-founder C_K so large K does not inflate switch credit."""

    class RecordingStubGate:
        def __init__(self, g_free, g_exact, self_ok):
            self._g_free = dict(g_free)
            self._g_exact = dict(g_exact)
            self._self_ok = bool(self_ok)
            self.queried = []
            self.switch_calls = 0
            self.bound_calls = 0

        def admits(self, rows, founder, decision, threshold, alternative=None):
            return self._g_free[int(founder)] > float(threshold)

        def carrier_evidence(self, rows, founder, alternative=None):
            self.queried.append(int(founder))
            return float(self._g_free[int(founder)])

        def carrier_evidence_with_switches(self, rows, founder, alternative=None):
            self.switch_calls += 1
            return float(self._g_exact[int(founder)])

        def bound_skips(self, rows, threshold):
            self.bound_calls += 1
            return self._self_ok

    larger = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int64)
    relinked = np.array([[0, 0], [1, 2], [2, 3]], dtype=np.int64)  # absent: (1, 2, 3)

    # First absent row exceeds thr=100 alone, but row 3 is a strong negative dropout shadow (-80):
    # signed sum = 150 + 0 - 80 = 70 <= 100 -> MUST evaluate all rows and reject!
    gate_neg = RecordingStubGate({1: 150.0, 2: 0.0, 3: -80.0}, {1: 150.0, 2: 0.0, 3: -80.0}, self_ok=True)
    assert _gate_admits(gate_neg, larger, 3, 100.0, relinked) == (False, (1, 2, 3))
    assert gate_neg.queried == [1, 2, 3]
    assert gate_neg.bound_calls == 0

    # K = 20 with 15 re-linked absent rows, each sw1 = 12, G_free = 0, C_K = 100:
    # mean_sw1 = 12 <= 100 -> rejected (whereas unnormalized sum would be 180 > 100).
    k20_larger = np.column_stack([np.arange(20, dtype=np.int64), np.arange(20, dtype=np.int64)])
    k20_smaller = np.vstack([
        k20_larger[:5],
        np.column_stack([np.arange(5, 19, dtype=np.int64), np.arange(6, 20, dtype=np.int64)]),
    ])
    absent_15 = tuple(range(5, 20))
    gate_k20 = RecordingStubGate({r: 0.0 for r in absent_15}, {r: 12.0 for r in absent_15}, self_ok=True)
    assert _gate_admits(gate_k20, k20_larger, 19, 100.0, k20_smaller, preserve_self_gate=False) == (False, absent_15)
    assert len(gate_k20.queried) == 15
    assert gate_k20.bound_calls == 0

    # preserve_self_gate=True stays intact for intermediate L1 IBD-chimera protection and skips wasted
    # carrier_evidence_with_switches calls (NIT #10).
    sw_before = gate_k20.switch_calls
    assert _gate_admits(gate_k20, k20_larger, 19, 100.0, k20_smaller, preserve_self_gate=True) == (True, absent_15)
    assert gate_k20.bound_calls == 1
    assert gate_k20.switch_calls == sw_before

    # len(absent) == 1 also skips carrier_evidence_with_switches (NIT #10).
    one_smaller = larger[:3]
    gate_one = RecordingStubGate({3: 50.0}, {3: 150.0}, self_ok=True)
    assert _gate_admits(gate_one, larger, 3, 100.0, one_smaller, preserve_self_gate=False) == (False, (3,))
    assert gate_one.switch_calls == 0

    # Negative switch delta (exact < g_free) is clamped to 0.0, and +inf does not produce NaN.
    gate_clamp = RecordingStubGate({1: 80.0, 2: 10.0, 3: 0.0}, {1: 50.0, 2: 40.0, 3: 0.0}, self_ok=True)
    # sw_vals = [0, 30, 0] -> mean_sw1 = 10 -> total_g + mean_sw1 = 100.0 (not > 100.0).
    assert _gate_admits(gate_clamp, larger, 3, 100.0, relinked) == (False, (1, 2, 3))
    gate_inf = RecordingStubGate({1: float("inf"), 2: 0.0, 3: 0.0}, {1: float("inf"), 2: 0.0, 3: 0.0}, self_ok=False)
    assert _gate_admits(gate_inf, larger, 3, 100.0, relinked) == (True, (1, 2, 3))


# ---------------------------------------------------------------------------
# B-052: transition_intervals double-uncalled & removed_events_raw in guard
# ---------------------------------------------------------------------------


def test_b052_transition_intervals_ignores_double_uncalled_and_detects_called_vs_uncalled():
    """Two distinct negative uncalled codes (< 0) at a site must NOT falsely terminate a transition's
    evidence interval, whereas called-vs-uncalled and called-vs-called still do."""
    syn = B.make_component(5201, founders=3, blocks=2, sites=5, samples=2)  # 10 informative sites
    ws = B.workspace(syn)
    win = ws.windows.view(3)

    # Founder 0 and 1 agree at called sites except sites 1 and 8; at sites 3 and 6 BOTH are uncalled
    # with distinct negative owner IDs (-1 vs -2 and -3 vs -4).
    haps = np.zeros((3, 10), dtype=np.int16)
    haps[1, [1, 8]] = 1
    haps[0, 3], haps[1, 3] = -1, -2
    haps[0, 6], haps[1, 6] = -3, -4
    # Founder 2 is called 0 everywhere except site 4 where founder 0 is uncalled (-1) and founder 2 is called (0).
    haps[0, 4] = -1
    haps[1, 4] = -1

    # Direct py_func check on interval endpoints:
    iv = transition_intervals.py_func(
        haps,
        win,
        np.array([0, 0], dtype=np.int64),
        np.array([0, 0], dtype=np.int64),
        np.array([1, 2], dtype=np.int64),
        np.array([5, 5], dtype=np.int64),
        0,
        10,
    )
    # For 0 -> 1 placed at site 5: sites 3, 4, 6 are all double-uncalled so ignored -> interval (1, 8].
    assert_array_equal(iv[0], [1, 8])
    # For 0 -> 2 placed at site 5: site 4 has (-1, 0) called vs uncalled -> lo = 4; site 6 has (-3, 0) -> hi = 6.
    assert_array_equal(iv[1], [4, 6])

    # Compiled kernel path via shared_savings (dispatches transition_intervals with its declared literal(0) overload):
    # Sample 0 switches 0 -> 1 at site 2, sample 1 switches 0 -> 1 at site 7. Because double-uncalled sites 3, 4, 6
    # are ignored, both intervals are (1, 8] (overlapping -> charged 15.0); under the old bug sites 3 & 6 split them
    # into disjoint (1, 3] and (6, 8] (0.0).
    first, second = unordered_pairs(3)
    charged = shared_savings(
        np.array([0, 1], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        np.array([[2, 2, 4], [7, 2, 4]], dtype=np.int64),
        np.array([8.0, 7.0], dtype=np.float64),
        np.array([20.0, 20.0], dtype=np.float64),
        0,
        first,
        second,
        haps,
        win,
        10,
    )
    assert_allclose(charged, 15.0, rtol=1e-9, atol=1e-10)
    # Exclude transition_intervals only when an earlier test (e.g. test_w3d1_refinement_perf) invoked it directly from Python.
    _assert_zero_undeclared(guard_mod, exclude={"transition_intervals"})


def test_b052_removed_events_raw_and_acceptance_uncredited_switches():
    """removed_events_raw performs set difference on canonical events while outputting unshifted raw
    sites, avoiding interval misplacement when canonical_sites shifts across a het-equivalent site."""
    old_c = np.array([[2, 1, 4], [7, 0, 2], [2, 1, 4], [5, 2, 3]], dtype=np.int64)
    old_r = np.array([[6, 1, 4], [9, 0, 2], [6, 1, 4], [5, 2, 3]], dtype=np.int64)
    new_c = np.array([[5, 2, 3], [8, 0, 1]], dtype=np.int64)
    costs = np.array([3.5, 2.0, 3.5, 1.0], dtype=np.float64)

    # removed_events_raw deduplicates/subtracts on old_c/new_c but emits unshifted sites from old_r.
    out_r, costs_r = removed_events_raw(old_c, old_r, len(old_c), new_c, len(new_c), costs)
    assert_array_equal(out_r, [[6, 1, 4], [9, 0, 2]])
    assert_array_equal(costs_r, [3.5, 2.0])

    # Demonstrate why raw site matters for shared_savings on a double-homologue switch {0,2} -> {1,3}:
    # Sites 0..9: at site 4, (h0, h2) = (0, 1) and (h1, h3) = (1, 0) are BOTH heterozygous (d1 == d2 == 1),
    # while h0 != h1 at site 4! So canonical_sites shifts a switch at site 6 LEFT PAST site 4 to site 0,
    # putting canonical site 0 in (-1, 4] instead of the true 0 -> 1 interval (4, 10]!
    syn = B.make_component(5202, founders=4, blocks=2, sites=5, samples=2)
    ws = B.workspace(syn)
    win = ws.windows.view(4)
    first, second = unordered_pairs(4)
    # States for K=4: (0,0)=0, (0,1)=1, (0,2)=2, (0,3)=3, (1,1)=4, (1,2)=5, (1,3)=6, (2,2)=7, (2,3)=8, (3,3)=9.
    haps = np.zeros((4, 10), dtype=np.int16)
    haps[0, 4], haps[2, 4] = 0, 1  # state 2 = {0,2} -> het
    haps[1, 4], haps[3, 4] = 1, 0  # state 6 = {1,3} -> het (equal diplotype genotype!)
    # Sample 0 switches {0,2} -> {1,3} at raw site 6; sample 1 switches {0,0} -> {0,1} (0->1) at raw site 7.
    leaves = List([np.zeros((1, 5), np.int16), np.zeros((1, 5), np.int16)])
    raw_s0 = np.array([[6, 2, 6]], dtype=np.int64)
    canon_s0 = canonical_sites(raw_s0, 1, 0, haps, leaves, win, ws.offsets, first, second, -1, 0, 0, np.zeros(0, np.int64), 0)
    assert int(canon_s0[0, 0]) == 0  # shifted left past site 4 because {0,2} and {1,3} are both het at site 4!

    empty = np.empty((0, 3), dtype=np.int64)
    s0_canon, _ = removed_events_raw(canon_s0, canon_s0, 1, empty, 0, np.array([10.0]))
    s0_raw, _ = removed_events_raw(canon_s0, raw_s0, 1, empty, 0, np.array([10.0]))
    s1_raw = np.array([[7, 0, 1]], dtype=np.int64)

    # With canonical site 0, sample 0's 0->1 interval is (-1, 4], DISJOINT from sample 1's (4, 10] -> misses sharing!
    missed = shared_savings(
        np.array([0, 1], np.int64),
        np.array([0, 1, 2], np.int64),
        np.vstack([s0_canon, s1_raw]),
        np.array([10.0, 6.0]),
        np.array([20.0, 20.0]),
        0,
        first,
        second,
        haps,
        win,
        10,
    )
    assert missed == 0.0

    # With removed_events_raw site 6, sample 0's 0->1 interval is (4, 10], overlapping sample 1's (4, 10] -> charged!
    charged = shared_savings(
        np.array([0, 1], np.int64),
        np.array([0, 1, 2], np.int64),
        np.vstack([s0_raw, s1_raw]),
        np.array([10.0, 6.0]),
        np.array([20.0, 20.0]),
        0,
        first,
        second,
        haps,
        win,
        10,
    )
    assert_allclose(charged, 11.0, rtol=1e-9, atol=1e-10)  # 0.5 * 10 (1 shared of double switch) + 6

    # Exercise acceptance._uncredited_switches end-to-end via accept_pass with a coarse proposal to confirm
    # removed_events_raw compiles with zero undeclared overloads inside acceptance!
    syn_acc = B.make_component(5203, founders=3, blocks=4, sites=4, samples=8, switch_rate=0.1, extra_rows=1)
    ws_acc = B.workspace(syn_acc)
    eng = B.engine(ws_acc)
    budget = B.team(1)
    X_acc = syn_acc.component.rows.astype(np.int64).copy()
    fwd, bwd, fcnt, bcnt, _, bscale = eng._full_messages(X_acc, True, budget)
    win_acc = eng.window(eng.forward, len(X_acc), budget)
    # Offer a coarse edit that changes founder 0 across [0, 4) to exercise guarded evaluation.
    props = {0: [(acceptance_mod.MOVE_COARSE, 4, 0, np.array([1, 1, 1, 1], dtype=np.int64))]}
    acceptance_mod.accept_pass(
        eng.forward,
        X_acc.copy(),
        bwd,
        bcnt,
        bscale,
        props,
        win_acc,
        True,
        budget,
        start_fwd=fwd,
        start_fcnt=fcnt,
        scale=1.0,
        reverse=False,
    )
    _assert_zero_undeclared(guard_mod, exclude={"transition_intervals"})
    _assert_zero_undeclared(acceptance_mod)


# ---------------------------------------------------------------------------
# B-054: refinement.run passes leaves=view.gate_leaves to founder_gate
# ---------------------------------------------------------------------------


def test_b054_refinement_run_passes_workspace_leaves_to_founder_gate(monkeypatch):
    """The gate reads the structural leaves and preserves the owners of uncalled alleles."""
    fixture = B.make_component(5401, founders=2, blocks=3, sites=4, samples=6, uncalled=0.2)
    captured = {}

    def spy_founder_gate(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = dict(kwargs)
        return None

    monkeypatch.setattr(refinement_run, "founder_gate", spy_founder_gate)
    ws = B.workspace(fixture)
    settings = B.settings(fixture, polish=False)
    refinement_run.refine_component(
        0, fixture.component, fixture.panels, None, settings, B.team(1), None, workspace=ws
    )
    assert "leaves" in captured["kwargs"]
    assert captured["kwargs"]["leaves"] is ws.gate_leaves
    for gate, scoring in zip(ws.gate_leaves, ws.leaves, strict=True):
        # A structural input needs no recoding or duplicate storage.
        assert_array_equal(gate, scoring)
        assert np.shares_memory(gate, scoring)

    # A graded input keeps the binary mutation test separate. Build the
    # expected uncalled owner codes independently from the prepared rows.
    from dataclasses import replace

    panels = []
    for panel in fixture.panels:
        alt = np.where(panel.inference < 0, 0.5, np.where(panel.inference == 1, 0.86, 0.14))
        panels.append(replace(panel, reading_level=0.85, alt_probability=alt))
    fixture.panels = tuple(panels)
    graded = B.workspace(fixture)
    refinement_run.refine_component(
        0, fixture.component, fixture.panels, None, settings, B.team(1), None, workspace=graded
    )
    assert captured["kwargs"]["leaves"] is graded.gate_leaves
    assert any(np.any(leaf > 1) for leaf in graded.leaves)
    for panel, leaf in zip(fixture.panels, graded.gate_leaves, strict=True):
        owner = np.arange(panel.rows)[:, None]
        assert_array_equal(leaf, np.where(panel.inference < 0, -2 - owner, panel.inference))


# ---------------------------------------------------------------------------
# B-177: long_repair & bridge_search canonicalization, convention, >TOL filter
# ---------------------------------------------------------------------------


def _make_known_panel(seed: int, founders: int, blocks: int, sites: int, start_rows):
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=(founders, blocks * sites), dtype=np.int8)
    # Ensure every founder pair differs clearly in every block.
    for b in range(blocks):
        for f in range(founders):
            truth[f, b * sites + (f % sites)] = 1 - truth[(f + 1) % founders, b * sites + (f % sites)]
    carriers = np.repeat(np.arange(founders), 3)
    labels = np.broadcast_to(carriers[:, None, None], (len(carriers), 2, blocks)).copy()
    return B.make_component(
        seed,
        founders=founders,
        blocks=blocks,
        sites=sites,
        samples=len(carriers),
        labels=labels,
        truth=truth,
        start_rows=start_rows,
        extra_rows=1,
    )


def test_b177_long_repair_founder_permutation_invariance_and_convention_ties(monkeypatch):
    """long_repair is invariant to input founder row permutations and respects `convention` in both
    donor screening ties (line 1116) and variant selection ties (line 1200)."""
    fixture = _make_known_panel(1771, founders=4, blocks=4, sites=4, start_rows=[
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 0, 0, 2],  # corrupted interior on founder 2
        [3, 3, 3, 3],
    ])
    ws = B.workspace(fixture)
    eng = B.engine(ws, polish=True)
    budget = B.team(1)
    X0 = fixture.component.rows.astype(np.int64)
    F0 = float(eng.per_sample(X0, budget).sum())

    # 1. Permutation invariance across multiple input founder permutations and both conventions.
    for conv in (False, True):
        Y_ref, sc_ref, gain_ref, _ = eng.long_repair(X0, F0, budget, conv)
        assert Y_ref is not None and gain_ref > 1.0
        for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
            perm_arr = np.asarray(perm, dtype=np.int64)
            Xp = X0[perm_arr]
            Yp, sc_p, gain_p, _ = eng.long_repair(Xp, F0, budget, conv)
            assert Yp is not None
            assert_array_equal(Yp, Y_ref[perm_arr])
            assert_allclose(gain_p, gain_ref, rtol=1e-9, atol=1e-10)
            assert_allclose(sc_p, sc_ref, rtol=1e-9, atol=1e-10)

    # 2. Convention tie-break on donor screening (3 equally agreeing non-focal donors -> LONG_DONORS=2 picks
    #    smallest indices for rev=False and largest indices for rev=True) and on tied candidate gains.
    # Build a 4-founder canonical panel where founders 1, 2, 3 all have 0 agreement with base=[4,4,4,4] on [0,4).
    X_tie = np.array(
        [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [2, 2, 2, 2],
            [3, 3, 3, 3],
        ],
        dtype=np.int64,
    )
    # Offer base = [4, 4, 4, 4] for focal 0 on [0, 4).
    monkeypatch.setattr(
        eng.beam,
        "generate",
        lambda X, b, conv, **kw: (
            [("fine", 0, 4, 0, np.array([4, 4, 4, 4], dtype=np.int64))],
            {"windows": 1, "beam_cut": 0, "beam_binding": 0},
        ),
    )
    seen_cands = {}

    def fake_candidate_gains(haps, leaves, win, offsets, f_fb, b_fb, focal, fb, eb, rows, ro, b_eb, sums):
        # Record every candidate row sequence built from donors, and return identical >TOL gain for all.
        n_c = len(focal)
        seen_cands[current_conv] = [tuple(rows[ro[i] : ro[i + 1]].tolist()) for i in range(n_c)]
        out = np.zeros((n_c, sums.shape[1]), dtype=np.float64)
        out[:, 0] = 1.0  # all tied strictly above TOL
        return out

    chosen_props = {}

    def fake_accept_pass(orient, Xo, bwd, bcnt, bscale, props, win, guarded, b, **kw):
        chosen_props[current_conv] = [tuple(r.tolist()) for _, _, _, r in props[0]]
        acc = {k: 0 for k in acceptance_mod.ACC_KEYS}
        return acc, None, None

    monkeypatch.setattr(gains_mod, "candidate_gains", fake_candidate_gains)
    monkeypatch.setattr("haplotype_reconstruction.science.assembly.refinement.fit.accept_pass", fake_accept_pass)

    for current_conv in (False, True):
        eng.long_repair(X_tie, 0.0, budget, current_conv)

    # With LONG_DONORS = 2 among equally-agreeing donors {1, 2, 3}:
    # rev=False screens donors [1, 2] (row 1, row 2) -> variant (1,1,1,1) present, (3,3,3,3) absent!
    # rev=True screens donors [3, 2] (row 3, row 2) -> variant (3,3,3,3) present, (1,1,1,1) absent!
    assert (1, 1, 1, 1) in seen_cands[False] and (3, 3, 3, 3) not in seen_cands[False]
    assert (3, 3, 3, 3) in seen_cands[True] and (1, 1, 1, 1) not in seen_cands[True]
    # All candidates tied at gain=1.0 -> rev=False chooses lex-min (1,1,1,1), rev=True chooses lex-max (4,4,4,4).
    assert chosen_props[False] == [(1, 1, 1, 1)]
    assert chosen_props[True] == [(4, 4, 4, 4)]


def test_b177_bridge_search_permutation_invariance_convention_and_valid_tol_filter(monkeypatch):
    """bridge_search canonicalizes input founder order, maps returned panel & record back to input
    labels, respects `convention` in all 3 tie-breaks (and cache key), and filters `> TOL` BEFORE
    selecting from `_top_class(swap)` so a valid bridge is never dropped."""
    fixture = _make_known_panel(1772, founders=3, blocks=4, sites=4, start_rows=[
        [0, 0, 1, 1],
        [1, 0, 0, 0],
        [2, 2, 2, 2],
    ])
    ws = B.workspace(fixture)
    eng = B.engine(ws, polish=True)
    budget = B.team(1)
    X0 = fixture.component.rows.astype(np.int64)
    precursor0 = (0, 4, 1, np.array([1, 1, 0, 0], dtype=np.int64))

    # 1. Permutation invariance of bridge_search output, gain, founder, and sorted pair.
    Y_ref, gain_ref, rec_ref = eng.bridge_search(X0, [precursor0], budget, convention=False)
    assert rec_ref["founder"] == 1 and rec_ref["pair"] == [0, 1] and rec_ref["cut"] == 2
    for perm in ([2, 0, 1], [1, 2, 0], [2, 1, 0]):
        perm_arr = np.asarray(perm, dtype=np.int64)
        inv = {orig: idx for idx, orig in enumerate(perm)}
        Xp = X0[perm_arr]
        pp = [(0, 4, inv[1], precursor0[3])]
        Yp, gain_p, rec_p = eng.bridge_search(Xp, pp, budget, convention=False)
        assert_array_equal(Yp, Y_ref[perm_arr])
        assert_allclose(gain_p, gain_ref, rtol=1e-9, atol=1e-10)
        assert rec_p["founder"] == inv[rec_ref["founder"]]
        assert rec_p["pair"] == sorted([inv[rec_ref["pair"][0]], inv[rec_ref["pair"][1]]])
        assert rec_p["cut"] == rec_ref["cut"]

    # 2. Near-TOL pre-filtering (fit.py:1411-1413): pair 0 is inside _top_class(swap) with
    #    content[m] + swap[0] = TOL - 1e-4 <= TOL, while pair 1 has TOL + 1e-4 > TOL!
    #    Old code picked pair 0 and returned None; fixed code filters valid=[1] and returns pair 1.
    q_ref = float(tie_rules.quantum("refine_F", 0.0))
    assert 2e-4 < q_ref, "Gap between pair 0 and pair 1 must sit inside refine_F quantum"

    def fake_cand_gains(haps, leaves, win, offsets, f_fb, b_fb, focal, fb, eb, rows, ro, b_eb, sums):
        out = np.zeros((len(focal), sums.shape[1]), dtype=np.float64)
        out[:, 0] = 0.0  # content[m] == 0.0
        return out

    def fake_exchange_gains_near_tol(lf, lb, parallel):
        # 3 pairs for K=3: (0,1), (0,2), (1,2). Pair 0 just below TOL, pair 1 just above TOL, pair 2 far below.
        return np.array([TOL - 1e-4, TOL + 1e-4, -5.0], dtype=np.float64)

    monkeypatch.setattr(gains_mod, "candidate_gains", fake_cand_gains)
    monkeypatch.setattr(gains_mod, "exchange_gains", fake_exchange_gains_near_tol)
    for conv in (False, True):
        found = eng.bridge_search(X0, [precursor0], budget, convention=conv)
        assert found is not None, f"Valid > TOL bridge was wrongly dropped under convention={conv}"
        _, pred_gain, rec = found
        assert rec["pair"] == [0, 2]  # pair index 1 = (0, 2)
        assert_allclose(pred_gain, TOL + 1e-4, rtol=1e-9, atol=1e-10)

    # 3. Convention reversal across all 3 bridge_search tie-breaks + PolishStores bridge cache key isolation!
    def fake_exchange_gains_all_tied(lf, lb, parallel):
        # All 3 pairs tied well above TOL -> rev=False chooses pair (0,1) at cut 1; rev=True chooses (1,2) at cut 3.
        return np.array([2.0, 2.0, 2.0], dtype=np.float64)

    monkeypatch.setattr(gains_mod, "exchange_gains", fake_exchange_gains_all_tied)
    tied_props = [
        (0, 4, 0, np.array([0, 1, 1, 1], dtype=np.int64)),
        (0, 4, 2, np.array([2, 1, 2, 2], dtype=np.int64)),
    ]
    stores = PolishStores()
    _, _, rec_fwd = eng.bridge_search(X0, tied_props, budget, convention=False, stores=stores)
    _, _, rec_rev = eng.bridge_search(X0, tied_props, budget, convention=True, stores=stores)
    assert rec_fwd["founder"] == 0 and rec_fwd["cut"] == 1 and rec_fwd["pair"] == [0, 1]
    assert rec_rev["founder"] == 2 and rec_rev["cut"] == 3 and rec_rev["pair"] == [1, 2]


# ---------------------------------------------------------------------------
# B-188: seeded_search.best_intervals excludes whole wishes agreeing at ends
# ---------------------------------------------------------------------------


def test_b188_best_intervals_excludes_whole_wishes_agreeing_at_endpoints():
    """A wish that agrees with incumbent at unit 0 or width - 1 is already a whole seed; its
    minimal spanning restriction [first_diff, last_diff + 1) must be excluded by best_intervals."""
    incumbent = np.array([0, 0, 0, 0, 0], dtype=np.int64)
    # seed 0 agrees with incumbent at 0 and 4 (first_diff=1, last_diff=3)
    # seed 1 differs only at unit 2 (first_diff=2, last_diff=2 -> NO proper restrictions exist!)
    # seed 2 differs everywhere (first_diff=0, last_diff=4)
    seeds = np.array(
        [
            [0, 1, 2, 1, 0],
            [0, 0, 3, 0, 0],
            [2, 2, 2, 2, 2],
        ],
        dtype=np.int64,
    )
    total, width = seeds.shape
    scores = np.full((total, width, width + 1), -np.inf, dtype=np.float64)
    valid = np.zeros((total, width, width + 1), dtype=np.bool_)

    # Mark whole-wish intervals with HUGE scores that MUST be ignored:
    # seed 0: (1, 4), (0, 4), (1, 5), (0, 5) all reproduce seeds[0]
    for a, c in ((1, 4), (0, 4), (1, 5), (0, 5)):
        valid[0, a, c] = True
        scores[0, a, c] = 500.0
    # seed 1: (2, 3) reproduces seeds[1]
    valid[1, 2, 3] = True
    scores[1, 2, 3] = 400.0
    # seed 2: (0, 5) reproduces seeds[2]
    valid[2, 0, 5] = True
    scores[2, 0, 5] = 300.0

    # Strict proper restrictions with lower scores that MUST be selected:
    valid[0, 1, 3] = True
    scores[0, 1, 3] = 50.0  # -> [0, 1, 2, 0, 0]
    valid[0, 2, 4] = True
    scores[0, 2, 4] = 40.0  # -> [0, 0, 2, 1, 0]
    valid[2, 0, 2] = True
    scores[2, 0, 2] = 30.0  # -> [2, 2, 0, 0, 0]

    # Exercise py_func directly (avoiding compiling an undeclared non-literal count=int64 overload on best_intervals;
    # the compiled literal(6) overload is exercised by seeded_search.search in test_w3d2 and below).
    selected = seeded_search.best_intervals.py_func(seeds, scores, valid, 6, incumbent, False, 1e-6)
    expected = np.array(
        [
            [0, 1, 2, 0, 0],
            [0, 0, 2, 1, 0],
            [2, 2, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert_array_equal(selected, expected)
    # Confirm none of the whole seeds appeared.
    for row in selected:
        for whole_seed in seeds:
            assert not np.array_equal(row, whole_seed)
    _assert_zero_undeclared(seeded_search)


@pytest.mark.parametrize("reverse", [False, True])
def test_b188_compiled_search_and_search_emissions_with_endpoint_agreeing_wishes(reverse: bool):
    """End-to-end compiled seeded_search.search & search_emissions regression: six endpoint-agreeing
    whole wishes (scoring +9.88) must NOT consume INTERVAL_SEED_STARTS slots and evict a proper
    interval restriction [0, 7, 7, 0, 0] (+6.86) of wish [9, 7, 7, 9, 9] that ascends in one step
    to the true optimum [0, 7, 7, 8, 0] (+26.79)."""
    from haplotype_reconstruction.science.assembly.refinement.emissions import pair_index

    units, rmax, k_founders, n_samples = 5, 11, 2, 8
    first, second = unordered_pairs(k_founders)
    states = len(first)
    focal = 0
    fz, bg = proposals_mod._focal_layout(focal, first, second)
    cols = np.zeros((units, k_founders), dtype=np.int64)
    cols[:, 1] = 10  # non-focal founder on row 10 -> background state (10, 10) cleanly isolated
    incumbent = np.zeros(units, dtype=np.int64)
    offsets = np.arange(0, (units + 1) * rmax, rmax, dtype=np.int64)
    cands = np.tile(np.arange(rmax, dtype=np.int64), units)
    if reverse:
        for u in range(units):
            cands[offsets[u] : offsets[u + 1]] = np.arange(rmax - 1, -1, -1, dtype=np.int64)

    emissions = List()
    n_pairs = rmax * (rmax + 1) // 2
    bg_p = int(pair_index(10, 10))
    for u in range(units):
        arr = np.full((n_samples, n_pairs, 1), -1e4, dtype=np.float64)
        arr[:, bg_p, 0] = 0.0
        for r in range(10):
            arr[:, int(pair_index(r, r)), 0] = 0.0 if r == 0 else -0.01
        # Samples 0..5: six endpoint-agreeing wishes [0, s+1, s+1, 0, 0] (agree at u=0,3,4).
        if u in (1, 2):
            for s in range(6):
                arr[s, int(pair_index(s + 1, s + 1)), 0] = 5.0
        # Sample 6 (target): wishes [9, 7, 7, 9, 9]; proper restriction [1, 3) -> [0, 7, 7, 0, 0]
        # scores +6.86 (> proper sub-intervals +4.94, < whole endpoint wishes +9.88) and ascends
        # in 1 step (u=3 -> 8) to [0, 7, 7, 8, 0] (+26.79).
        arr[6, :, 0] = -1e4
        arr[6, bg_p, 0] = 0.0
        for r in range(10):
            arr[6, int(pair_index(r, r)), 0] = 0.0
        if u in (0, 3, 4):
            arr[6, int(pair_index(9, 9)), 0] = 100.0
        if u in (1, 2):
            arr[6, int(pair_index(7, 7)), 0] = 16.0
        if u == 3:
            arr[6, int(pair_index(8, 8)), 0] = 20.0
        # Sample 7 (blocker): penalizes row 9 at u=0,3,4 so whole wish [9, 7, 7, 9, 9] is terrible.
        if u in (0, 3, 4):
            arr[7, int(pair_index(9, 9)), 0] = -500.0
        emissions.append(arr)

    start = np.full((n_samples, states), -1e6, dtype=np.float64)
    end = np.full((n_samples, states), -1e6, dtype=np.float64)
    start[:6, 0] = 0.0
    end[:6, 0] = 0.0
    start[7, 0] = 0.0
    end[7, 0] = 0.0
    start[6, 0] = -12.5
    end[6, 0] = -12.5
    start[6, 2] = 0.0
    end[6, 2] = 0.0

    penalty = 1e4
    tol = 1e-6
    prefixes, suffixes, segs = List(), List(), List()
    for u in range(units):
        t_u = proposals_mod._state_tables(emissions[u], cols[u], first, second)
        pr, su, sg = proposals_mod._unit_tables(*t_u, focal, bg)
        prefixes.append(pr)
        suffixes.append(su)
        segs.append(sg)
    upper = proposals_mod.window_box(
        emissions, cols, cands, offsets, focal, first, second, penalty, end, fz, bg, prefixes, suffixes, segs
    )

    best_e, gain_e, stats_e = seeded_search.search_emissions(
        emissions, cols, cands, offsets, focal, incumbent, first, second, fz, bg, penalty, start, end, upper, tol, reverse
    )

    expected_best = np.array([0, 7, 7, 8, 0], dtype=np.int64)
    assert_array_equal(best_e, expected_best)
    assert_allclose(gain_e, 26.79, rtol=1e-9, atol=1e-10)
    assert int(stats_e[1]) > 0
    _assert_zero_undeclared(seeded_search)


# ---------------------------------------------------------------------------
# B-189: beam._beam_forward_loop 2-pass transitive selection
# ---------------------------------------------------------------------------


def _run_1unit_beam(sample_row_values: list[list[float]], quantum: float):
    """Build a 1-unit, 1-bin, K=2 beam problem where sample s on candidate row r has exact score
    sample_row_values[s][r] (row 0 is incumbent). Returns results of both beam_template and
    _beam_template_shared."""
    n = len(sample_row_values)
    rmax = len(sample_row_values[0])
    k = 2
    first, second = unordered_pairs(k)  # (0,0), (0,1), (1,1)
    states = len(first)
    # Force every sample into homozygous focal state (0,0) via fwd/bwd flanks; background state (1,1) = -1e6.
    fwd = np.full((2, n, states), -1e6, dtype=np.float64)
    bwd = np.full((2, n, states), -1e6, dtype=np.float64)
    fwd[:, :, 0] = 0.0
    bwd[:, :, 0] = 0.0
    max_pair = int(beam_mod.pair(rmax - 1, rmax - 1)) + 1
    log_u = np.zeros((n, 1, 1 + max_pair), dtype=np.float64)
    log_u[:, 0, 0] = 1.0  # informative bin
    log_u[:, 0, 1:] = -1e6
    for s in range(n):
        for r, val in enumerate(sample_row_values[s]):
            log_u[s, 0, 1 + int(beam_mod.pair(r, r))] = float(val)

    logs = List([log_u])
    costs = List([np.full((n, 1), 0.05, dtype=np.float64)])
    cols = List([np.array([[0], [0]], dtype=np.int64)])
    cands = List([np.arange(rmax, dtype=np.int64)[:, None]])
    groups = np.array([[0, 1]], dtype=np.int64)
    current = np.array([[0, 0]], dtype=np.int64)

    res_direct = beam_template(
        logs, costs, states, cols, cands, first, second, 0, groups, fwd, bwd, 0, 1, 16, current, quantum
    )
    st_list = List.empty_list(beam_mod._BEAM_TABLE)
    st_list.append(_beam_state_tables(log_u, cols[0], first, second))
    res_shared = _beam_template_shared(
        logs, costs, states, cols, cands, first, second, 0, groups, fwd, bwd, 0, 1, 16, current, quantum, st_list
    )
    return res_direct, res_shared


def test_b189_beam_forward_loop_transitive_and_preserves_valid_offers():
    """2-pass selection against global_best never drops an above-quantum offer behind a sub-quantum
    near-tie and satisfies independence of irrelevant alternatives (transitivity)."""
    q = 1.0
    inc = 10.0

    # 1. Near-threshold offer preservation:
    #    row 1 = inc + 0.8*q (below offer threshold), row 2 = inc + 1.2*q (above offer threshold).
    #    Gap = 0.4*q < 0.5*q: old greedy stayed on row 1 (gain 0.8q <= q -> dropped!);
    #    2-pass selection enforces must_offer and picks row 2 (gain 1.2q > q)!
    res_d, res_s = _run_1unit_beam([[inc, inc + 0.8 * q, inc + 1.2 * q]], q)
    for chosen, gain, _, _ in (res_d, res_s):
        assert_array_equal(chosen, [2])
        assert_allclose(gain, 1.2 * q, rtol=1e-9, atol=1e-10)

    # 2. Transitivity / IIA:
    #    3-candidate staircase: [inc, inc+1.5q, inc+1.9q, inc+2.3q] vs subset [inc, inc+1.9q, inc+2.3q].
    #    Old greedy picked row 3 (2.3q) with row 1 present (1.5 -> skips 1.9 -> jumps to 2.3)
    #    but picked row 1 (1.9q) without it! New 2-pass picks the 1.9q candidate in BOTH!
    res3_d, res3_s = _run_1unit_beam([[inc, inc + 1.5 * q, inc + 1.9 * q, inc + 2.3 * q]], q)
    res2_d, res2_s = _run_1unit_beam([[inc, inc + 1.9 * q, inc + 2.3 * q]], q)
    for chosen, gain, _, _ in (res3_d, res3_s):
        assert_array_equal(chosen, [2])
        assert_allclose(gain, 1.9 * q, rtol=1e-9, atol=1e-10)
    for chosen, gain, _, _ in (res2_d, res2_s):
        assert_array_equal(chosen, [1])
        assert_allclose(gain, 1.9 * q, rtol=1e-9, atol=1e-10)

    # 3. When NO candidate exceeds inc + q (while box bound > inc + q so _beam_forward_loop runs),
    #    must_offer is False and first canonical distinct path within 0.5q of global_best wins:
    #    2 samples: inc total = 20, box bound = (10+1.5q) + (10+2.0q) = 20+3.5q > 20+q,
    #    row 1 total = 20 + 0.4q, row 2 total = 20 + 0.7q (gap 0.3q < 0.5q -> row 1 wins).
    res_sub_d, res_sub_s = _run_1unit_beam(
        [
            [inc, inc + 1.5 * q, inc - 1.3 * q],
            [inc, inc - 1.1 * q, inc + 2.0 * q],
        ],
        q,
    )
    for chosen, gain, _, _ in (res_sub_d, res_sub_s):
        assert_array_equal(chosen, [1])
        assert_allclose(gain, 0.4 * q, rtol=1e-9, atol=1e-10)

    _assert_zero_undeclared(beam_mod)


# ---------------------------------------------------------------------------
# B-190: symmetric_window_starts palindromic grid across all 4 call sites
# ---------------------------------------------------------------------------


def test_b190_symmetric_window_starts_exhaustive_invariants():
    """symmetric_window_starts produces an exact palindrome with gap <= stride and at most +1 window
    vs the left-anchored grid for every (total, width, stride)."""
    for total in range(1, 75):
        for width in range(1, 25):
            for stride in range(1, 13):
                starts = symmetric_window_starts(total, width, stride)
                if width >= total:
                    assert starts == [0]
                    continue
                last = total - width
                # Endpoints & strictly increasing
                assert starts[0] == 0 and starts[-1] == last
                gaps = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)]
                assert all(1 <= g <= stride for g in gaps), (total, width, stride, starts)
                # Exact palindrome under mirror reversal x -> last - x
                assert [last - a for a in reversed(starts)] == starts, (total, width, stride, starts)
                # Window count at most +1 over left-anchored grid
                left_grid = sorted(set(range(0, last + 1, stride)) | {last})
                assert len(starts) <= len(left_grid) + 1, (total, width, stride, starts, left_grid)
                # Exact match when stride divides last
                if last % stride == 0:
                    assert starts == left_grid


def test_b190_all_four_call_sites_use_symmetric_window_starts(monkeypatch):
    """Fine templates, coarse templates, long_repair outer & correction windows, and
    polish_cache.search_store_bytes all use symmetric_window_starts."""
    # 1 & 2. proposals.window_templates (fine and coarse) are exact mirror palindromes.
    rw = RefinementWindows(fine_window=6, fine_stride=3, coarse_window=4, coarse_stride=2,
                           long_window=16, long_stride=4, long_correction=4)
    groups = [(2 * u, 2 * u + 2) for u in range(7)]  # 7 coarse units, 14 blocks (neither multiple of stride!)
    templates = window_templates(14, groups, windows=rw)
    fine = [(a, c) for kind, a, c in templates if kind == "fine"]
    coarse = [(a, c) for kind, a, c in templates if kind == "coarse"]
    assert fine == [(14 - c, 14 - a) for a, c in reversed(fine)]
    assert coarse == [(7 - c, 7 - a) for a, c in reversed(coarse)]
    assert fine == [(a, a + 6) for a in symmetric_window_starts(14, 6, 3)]
    assert coarse == [(a, a + 4) for a in symmetric_window_starts(7, 4, 2)]

    # 3. polish_cache.search_store_bytes uses symmetric_window_starts for long windows.
    blocks = 23  # last = 23 - 16 = 7, stride = 4 -> ceil(7/4)=2 even, last=7 odd -> +1 symmetric window!
    expected_long = [min(blocks, a + 16) - a for a in symmetric_window_starts(blocks, 16, 4)]
    assert len(expected_long) == 4  # [0, 2, 5, 7] vs left-anchored [0, 4, 7] (3)
    got_bytes = search_store_bytes(4, blocks, templates, long_window=16, long_stride=4, long_correction=4)
    ref_bytes = store_bytes(
        4,
        [c - a for _, a, c in templates] + expected_long,
        expected_long,
        [c - a for kind, a, c in templates if kind == "fine"],
        long_correction=4,
    )
    assert got_bytes == ref_bytes

    # 4. fit.long_repair outer windows AND private correction sub-windows are mirror symmetric.
    syn = B.make_component(1904, founders=3, blocks=23, sites=2, samples=6, extra_rows=1)
    ws = B.workspace(syn)
    eng = B.engine(ws, polish=True)
    eng.refinement_windows = rw
    X = syn.component.rows.astype(np.int64).copy()
    budget = B.team(1)

    seen_outer = []

    def fake_beam_generate(X_in, b, conv, *, templates=None, **kw):
        seen_outer.append(list(templates))
        # Offer a long edit on window (0, 16) changing blocks [2, 11) (length 9, correction=4, step=2 ->
        # last = 9 - 4 = 5 odd, steps = ceil(5/2) = 3 odd -> symmetric starts [0, 2, 3, 5] -> u in [2, 4, 5, 7]!).
        base = X_in[0, 0:16].copy()
        base[2:11] = 3  # extra decoy row 3 differs from X_in[0] on [2, 11)
        return [("fine", 0, 16, 0, base)], {"windows": len(templates), "beam_cut": 0, "beam_binding": 0}

    seen_cand_rows = []

    def fake_cand_gains(haps, leaves, win, offsets, f_fb, b_fb, focal, fb, eb, rows, ro, b_eb, sums):
        for i in range(len(focal)):
            seen_cand_rows.append(rows[ro[i] : ro[i + 1]].copy())
        return np.zeros((len(focal), sums.shape[1]), dtype=np.float64)

    monkeypatch.setattr(eng.beam, "generate", fake_beam_generate)
    monkeypatch.setattr(gains_mod, "candidate_gains", fake_cand_gains)
    eng.long_repair(X, 0.0, budget, False)

    # Verify outer long windows match symmetric_window_starts(23, 16, 4).
    assert seen_outer == [[("fine", a, min(23, a + 16)) for a in symmetric_window_starts(23, 16, 4)]]
    outer_spans = [(a, c) for _, a, c in seen_outer[0]]
    assert outer_spans == [(23 - c, 23 - a) for a, c in reversed(outer_spans)]

    # Verify private correction sub-windows for donor k=0 (restoring X[0] over [u, u+4)) form a palindrome inside [2, 11).
    restored_spans = []
    for r in seen_cand_rows:
        # Where r equals X[0, :16] inside [2, 11) identifies the correction window [u, v) for donor k=0.
        restored = np.flatnonzero(r[2:11] == X[0, 2:11])
        if len(restored) == 4 and int(restored[-1] - restored[0]) == 3:
            u = 2 + int(restored[0])
            restored_spans.append((u, u + 4))
    expected_corr = [(2 + off, 2 + off + 4) for off in symmetric_window_starts(9, 4, 2)]
    assert sorted(set(restored_spans)) == expected_corr
    assert expected_corr == [(13 - v, 13 - u) for u, v in reversed(expected_corr)]


def test_b190_long_repair_short_changed_span_private_correction_is_mirror_symmetric(monkeypatch):
    """MUST-FIX #3 regression: when 0 < c1 - c0 < long_correction and c1 < c, private correction
    must clamp v = min(c1, u + long_correction) (not min(c, ...)) so donor replacements never
    spill onto unchanged flanking blocks asymmetrically under chromosome mirror reversal."""
    rw = RefinementWindows(
        fine_window=6, fine_stride=3, coarse_window=4, coarse_stride=2,
        long_window=16, long_stride=4, long_correction=4,
    )
    syn = B.make_component(1905, founders=3, blocks=16, sites=2, samples=6, extra_rows=1)
    ws = B.workspace(syn)
    eng = B.engine(ws, polish=True)
    eng.refinement_windows = rw
    X_fwd = syn.component.rows.astype(np.int64).copy()
    # Give every founder distinct block IDs across [0, 16) so any spill onto unchanged blocks is observable.
    X_fwd[0] = 0
    X_fwd[1] = 1
    X_fwd[2] = 2
    X_rev = np.ascontiguousarray(X_fwd[:, ::-1])
    budget = B.team(1)

    def collect_variants(X_panel: np.ndarray, ch_lo: int, ch_hi: int) -> set[tuple[int, ...]]:
        seen: list[tuple[int, ...]] = []

        def fake_beam_generate(X_in, b, conv, *, templates=None, **kw):
            base = X_in[0, 0:16].copy()
            base[ch_lo:ch_hi] = 3  # differs from X_in[0] ONLY on [ch_lo, ch_hi), width 2 < long_correction=4
            return [("fine", 0, 16, 0, base)], {"windows": len(templates), "beam_cut": 0, "beam_binding": 0}

        def fake_cand_gains(haps, leaves, win, offsets, f_fb, b_fb, focal, fb, eb, rows, ro, b_eb, sums):
            for i in range(len(focal)):
                seen.append(tuple(rows[ro[i] : ro[i + 1]].tolist()))
            return np.zeros((len(focal), sums.shape[1]), dtype=np.float64)

        monkeypatch.setattr(eng.beam, "generate", fake_beam_generate)
        monkeypatch.setattr(gains_mod, "candidate_gains", fake_cand_gains)
        eng.long_repair(X_panel, 0.0, budget, False)
        return set(seen)

    # Forward changed span [2, 4) (c1 - c0 = 2 < long_correction = 4, c1 = 4 < c = 16).
    # Mirror-reversed changed span is [12, 14) on the 16-block chromosome.
    fwd_cands = collect_variants(X_fwd, 2, 4)
    rev_cands_raw = collect_variants(X_rev, 12, 14)
    rev_cands_mirrored = {tuple(reversed(r)) for r in rev_cands_raw}

    # Exact mirror symmetry of generated private-correction candidates!
    assert fwd_cands == rev_cands_mirrored
    # No candidate may overwrite unchanged flanking blocks outside [2, 4) (specifically [0, 2) or [4, 16)).
    for cand in fwd_cands:
        assert cand[:2] == (0, 0)
        assert cand[4:] == (0,) * 12
    # Expect base (3,3) plus donor-1 (1,1) and donor-2 (2,2) on [2, 4).
    assert {(c[2], c[3]) for c in fwd_cands} == {(3, 3), (1, 1), (2, 2)}
