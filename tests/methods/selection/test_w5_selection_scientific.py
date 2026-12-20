"""Wave 5 scientific fixes for local selection: B-030, B-031, B-032, and B-152."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import selection_ls_builders as B
from haplotype_reconstruction.contracts.selection import PathFit, PathRelease, SearchOutcome
from haplotype_reconstruction.core.ties import BlockQuanta, WIDE_CLASS_QUANTA
from haplotype_reconstruction.science.assembly.api import GapRefitParameters
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.selection import bank, context_refit, fit, rounds
from haplotype_reconstruction.science.selection.parameters import (
    FLIP_TIE,
    RACE_KEEP,
    RACE_MIN_STARTS,
    ContextRefitParameters,
    PathReleaseParameters,
    SelectionParameters,
    race_keep,
    race_min_starts,
)
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE


def _outcome(rows, score: float = 0.0, probability=None) -> SearchOutcome:
    panel = np.asarray(rows, dtype=np.int64)
    frequencies = np.full(len(panel), 1.0 / len(panel), dtype=np.float64)
    if probability is None:
        probability = np.where(panel == 0, 0.05, 0.95)
    fit_obj = PathFit(panel, frequencies, np.asarray(probability, dtype=np.float64), None, score, score, True, "conditional_fixed_point")
    return SearchOutcome(
        fit=fit_obj,
        selection_objective=score,
        trace=(),
        search_start="start",
        round_backstop=False,
        context_founders=None,
        free_rows=len(panel),
        input_key="",
        work=(),
    )


def _task(panel, *, kept=None) -> rounds.BlockTask:
    n_kept = panel.shape[1]
    if kept is None:
        kept_mask = np.ones(n_kept, dtype=bool)
        length = n_kept
    else:
        kept_mask = np.asarray(kept, dtype=bool)
        length = len(kept_mask)
        assert int(kept_mask.sum()) == n_kept
    return rounds.BlockTask(
        index=0,
        block=11,
        site_start=0,
        positions=np.arange(length, dtype=np.int64) * 1000 + 1,
        kept=kept_mask,
        columns=np.flatnonzero(kept_mask),
        intervals=np.full(max(0, n_kept - 1), 0.005, dtype=np.float64),
        latent=np.asarray(panel, dtype=np.int64),
        proposals=(),
        founders=None,
        incumbent=None,
        incumbent_release=None,
        memo=None,
        keep_memo=True,
    )


def _make_release(calls, support=None, slots=None) -> PathRelease:
    calls_arr = np.asarray(calls, dtype=np.int8)
    sup_arr = np.full(calls_arr.shape, 4.0, dtype=np.float64) if support is None else np.asarray(support, dtype=np.float64)
    slots_arr = np.zeros(2, dtype=np.int8) if slots is None else np.asarray(slots, dtype=np.int8)
    return PathRelease(
        calls=calls_arr,
        probability=np.full(calls_arr.shape, 0.96, dtype=np.float64),
        supporters=sup_arr,
        unknown_copy_fraction=0.0,
        has_depth=np.ones(len(slots_arr), dtype=bool),
        unknown_slots=slots_arr,
        unknown_mass=float(slots_arr.sum()) / float(2 * len(slots_arr)),
    )


# ---------------------------------------------------------------------------
# B-030: Per-site optimal-matching tied-panel consensus + incumbent_panel preservation
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls24")
def test_b030_consensus_panel_z2_single_site_tie_preserves_685_of_686_sites(monkeypatch):
    """A 686-site Z_2 single-site tie preserves 685/686 agreed sites and withholds only the 1 tied site."""
    rng = np.random.default_rng(50301)
    n_sites = 686
    row0 = rng.integers(0, 2, size=n_sites, dtype=np.int64)
    row1 = 1 - row0
    tie_site = 343

    # Case 1: Z_2 bit swap between row 0 and row 1 at a single site out of 686.
    panel_a = np.vstack([row0, row1])
    panel_b = panel_a.copy()
    panel_b[0, tie_site] ^= 1
    panel_b[1, tie_site] ^= 1

    out_a = _outcome(panel_a)
    out_b = _outcome(panel_b)
    rel_a = _make_release(panel_a)
    rel_b = _make_release(panel_b)

    rel_map = {out_a.fit.panel.tobytes(): rel_a, out_b.fit.panel.tobytes(): rel_b}
    monkeypatch.setattr(rounds, "release", lambda f, *args, **kwargs: rel_map[f.panel.tobytes()])

    # Include non-kept sites to verify kept-site indexing in _consensus_panel.
    kept = np.ones(n_sites + 4, dtype=bool)
    kept[[0, 100, 500, n_sites + 3]] = False
    task = _task(panel_a, kept=kept)

    res_ab, withheld_ab = rounds._consensus_panel(task, out_a, rel_a, [out_a, out_b], None, PathReleaseParameters())
    res_ba, withheld_ba = rounds._consensus_panel(task, out_b, rel_b, [out_b, out_a], None, PathReleaseParameters())

    assert withheld_ab == 2
    assert withheld_ba == 2
    # Order- and representative-independent consensus.
    assert_array_equal(res_ab.calls, res_ba.calls)
    assert_allclose(res_ab.alt_probability, res_ba.alt_probability, rtol=1e-9, atol=1e-10)
    assert_allclose(res_ab.support, res_ba.support, rtol=1e-9, atol=1e-10)

    # On kept sites, each row retains exactly 685/686 called sites; only tie_site is withheld.
    kept_calls = res_ab.calls[:, kept]
    kept_prob = res_ab.alt_probability[:, kept]
    kept_sup = res_ab.support[:, kept]
    for r in range(2):
        assert int(np.count_nonzero(kept_calls[r] >= 0)) == 685
        assert int(kept_calls[r, tie_site]) == -1
        assert kept_prob[r, tie_site] == 0.5  # exact constant on latent disagreement
        assert kept_sup[r, tie_site] == 0.0  # exact constant on latent disagreement
    # Non-kept sites stay uncalled/neutral.
    assert np.all(res_ab.calls[:, ~kept] == -1)
    assert np.all(res_ab.alt_probability[:, ~kept] == 0.5)
    assert np.all(res_ab.support[:, ~kept] == 0.0)

    # Case 2: Only one row differs at tie_site -> 1 row withheld_by_ties, 686/686 on shared row, 685/686 on tied row.
    panel_c = panel_a.copy()
    panel_c[1, tie_site] ^= 1
    out_c = _outcome(panel_c)
    rel_c = _make_release(panel_c)
    rel_map[out_c.fit.panel.tobytes()] = rel_c
    res_ac, withheld_ac = rounds._consensus_panel(_task(panel_a), out_a, rel_a, [out_a, out_c], None, PathReleaseParameters())
    assert withheld_ac == 1
    counts = sorted(int(np.count_nonzero(res_ac.calls[r] >= 0)) for r in range(2))
    assert counts == [685, 686]


@pytest.mark.method_unit("ls24")
def test_b030_consensus_panel_symmetric_phase_switch_tie_withholds_all_ambiguous(monkeypatch):
    """A symmetric phase-switch tie has multiple optimal matchings covering every row pair, withholding all sites."""
    panel_a = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    panel_b = np.array([[0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=np.int64)
    out_a = _outcome(panel_a)
    out_b = _outcome(panel_b)
    rel_a = _make_release(panel_a)
    rel_b = _make_release(panel_b)
    monkeypatch.setattr(rounds, "release", lambda *args, **kwargs: rel_b)

    res, withheld = rounds._consensus_panel(_task(panel_a), out_a, rel_a, [out_a, out_b], None, PathReleaseParameters())
    assert withheld == 2
    assert_array_equal(res.calls, np.full((2, 6), -1, dtype=np.int8))
    assert_array_equal(res.alt_probability, np.full((2, 6), 0.5, dtype=np.float64))
    assert_array_equal(res.support, np.zeros((2, 6), dtype=np.float64))


@pytest.mark.method_unit("ls15", "ls24")
def test_b030_retained_incumbent_preserves_withheld_consensus_panel_when_reuse_false():
    """When incumbent is retained with witness != None (reuse=False), a tie-withheld incumbent_panel is preserved."""
    gl = np.broadcast_to([0.995, 0.004, 0.001], (4, 8, 3)).copy()
    observed = np.ones((4, 8), dtype=bool)
    base_task = _task(np.zeros((1, 8), dtype=np.int64))
    settings = (SelectionParameters(), DiscoveryParameters(), 3.0, 0.01)

    first = rounds.select_block(base_task, gl, observed, settings, reverse=False)
    # Build a consensus incumbent_panel that withholds site 2 due to a prior tie.
    consensus_calls = first.panel.calls.copy()
    consensus_prob = first.panel.alt_probability.copy()
    consensus_sup = first.panel.support.copy()
    consensus_calls[0, 2] = -1
    consensus_prob[0, 2] = 0.5
    consensus_sup[0, 2] = 0.0
    tied_panel = replace(
        first.panel,
        calls=consensus_calls,
        alt_probability=consensus_prob,
        support=consensus_sup,
    )

    # Supply context witness: v4.45 P3 reuses direct incumbent_release (context_cells == 0) via
    # release_with_witness while still preserving the tie-withheld incumbent_panel.
    follow = replace(
        base_task,
        incumbent=first.outcome,
        incumbent_release=first.release,
        incumbent_panel=tied_panel,
        incumbent_withheld_by_ties=1,
        founders=np.zeros((1, 8), dtype=np.int8),
        witness=np.ones((1, 8), dtype=bool),
        memo=first.memo,
    )
    next_round = rounds.select_block(follow, gl, observed, settings, reverse=False)
    assert next_round.summary.incumbent_retained is True
    assert next_round.summary.release_reused is True
    assert next_round.summary.withheld_by_ties == 1
    assert next_round.summary.context_witnessed == 0
    assert_array_equal(next_round.panel.calls, tied_panel.calls)
    assert_allclose(next_round.panel.alt_probability, tied_panel.alt_probability, rtol=1e-9, atol=1e-10)
    assert_allclose(next_round.panel.support, tied_panel.support, rtol=1e-9, atol=1e-10)
    assert int(next_round.panel.calls[0, 2]) == -1

    # Also verify genuine release_reused=False (incumbent_release=None) preserves the tie-withheld panel.
    no_rel_round = rounds.select_block(
        replace(follow, incumbent_release=None), gl, observed, settings, reverse=False
    )
    assert no_rel_round.summary.incumbent_retained is True
    assert no_rel_round.summary.release_reused is False
    assert no_rel_round.summary.withheld_by_ties == 1
    assert no_rel_round.summary.context_witnessed == 0
    assert_array_equal(no_rel_round.panel.calls, tied_panel.calls)
    assert_allclose(no_rel_round.panel.alt_probability, tied_panel.alt_probability, rtol=1e-9, atol=1e-10)
    assert_allclose(no_rel_round.panel.support, tied_panel.support, rtol=1e-9, atol=1e-10)

    # REF/ALT swap equivariance via select_task with search_alleles_reversed=True (same cohort=None model).
    rev_round = rounds.select_task(
        follow,
        gl,
        observed,
        settings,
        cohort=None,
        outlier_rate=0.0,
        reverse=False,
        search_alleles_reversed=True,
    )
    assert rev_round.summary.incumbent_retained is True
    assert rev_round.summary.release_reused is True
    assert rev_round.summary.withheld_by_ties == 1
    assert rev_round.summary.context_witnessed == 0
    assert_array_equal(rev_round.panel.calls, tied_panel.calls)
    assert_allclose(rev_round.panel.alt_probability, tied_panel.alt_probability, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("ls24")
def test_b030_consensus_panel_connected_components_symmetries(monkeypatch):
    """Connected-component consensus in _consensus_panel is invariant to panel order, row permutation,
    and reverse=True, and equivariant under 0<->1 REF/ALT swap and chromosome mirror reversal on both
    the 2-panel K=3 2x2 tie and the 3-panel K=2 tie."""
    import itertools

    def _run_consensus(panels, *, reverse_flag=False):
        outs = [_outcome(p, score=-5.0) for p in panels]
        rels = {_o.fit.panel.tobytes(): _make_release(_o.fit.panel) for _o in outs}
        monkeypatch.setattr(rounds, "release", lambda f, *args, **kwargs: rels[f.panel.tobytes()])
        # Exercise _best_outcome with reverse=reverse_flag to verify representative-choice invariance too.
        from haplotype_reconstruction.core.ties import TieCounter

        winner, alts = rounds._best_outcome(outs, 0.01, TieCounter(), reverse=reverse_flag)
        assert len(alts) == len(panels)
        panel, withheld = rounds._consensus_panel(
            _task(winner.fit.panel), winner, rels[winner.fit.panel.tobytes()], alts, None, PathReleaseParameters()
        )
        return panel, withheld

    def _row_multiset(panel):
        return sorted(
            (
                tuple(panel.calls[i].tolist()),
                tuple(round(float(x), 12) for x in panel.alt_probability[i]),
                tuple(round(float(x), 12) for x in panel.support[i]),
            )
            for i in range(len(panel.calls))
        )

    # 1. 2-panel K=3 2x2 tie (star alignment broke under A<->B swap / 0<->1 swap / mirror).
    panel_a = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    panel_b = np.array([[0, 1, 0, 0, 0, 1], [0, 1, 0, 0, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    p_ab, w_ab = _run_consensus([panel_a, panel_b], reverse_flag=False)
    p_ba, w_ba = _run_consensus([panel_b, panel_a], reverse_flag=False)
    p_rev, w_rev = _run_consensus([panel_a, panel_b], reverse_flag=True)
    p_perm, w_perm = _run_consensus([panel_a[[2, 0, 1]], panel_b[[1, 2, 0]]], reverse_flag=False)
    assert w_ab == w_ba == w_rev == w_perm == 2
    expected_calls = np.array([[-1, -1, 0, 0, -1, -1], [-1, -1, 0, 0, -1, -1], [1, 1, 1, 1, 1, 1]], dtype=np.int8)
    for p in (p_ab, p_ba, p_rev, p_perm):
        assert_array_equal(p.calls, expected_calls)
        assert_allclose(p.alt_probability, p_ab.alt_probability, rtol=1e-9, atol=1e-10)
        assert_allclose(p.support, p_ab.support, rtol=1e-9, atol=1e-10)

    # 0 <-> 1 REF/ALT swap equivariance:
    p_sw, w_sw = _run_consensus([1 - panel_a, 1 - panel_b], reverse_flag=False)
    assert w_sw == w_ab
    base_ms = _row_multiset(p_ab)
    sw_expected = sorted(
        (
            tuple(-1 if c < 0 else 1 - c for c in r[0]),
            tuple(round(1.0 - x, 12) for x in r[1]),
            r[2],
        )
        for r in base_ms
    )
    assert _row_multiset(p_sw) == sw_expected

    # Chromosome mirror reversal equivariance:
    p_mir, w_mir = _run_consensus([panel_a[:, ::-1].copy(), panel_b[:, ::-1].copy()], reverse_flag=False)
    assert w_mir == w_ab
    mir_expected = sorted((r[0][::-1], r[1][::-1], r[2][::-1]) for r in base_ms)
    assert _row_multiset(p_mir) == mir_expected

    # 2. 3-panel K=2 tie: all 6 panel permutations, reverse=True, 0<->1 swap, and mirror give identical consensus.
    q0 = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64)
    q1 = np.array([[0, 0, 0, 1], [1, 1, 1, 0]], dtype=np.int64)
    q2 = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=np.int64)
    base_3, w_3 = _run_consensus([q0, q1, q2], reverse_flag=False)
    assert w_3 == 2
    assert_array_equal(base_3.calls, np.full((2, 4), -1, dtype=np.int8))
    for perm in itertools.permutations([q0, q1, q2]):
        for rev_flag in (False, True):
            p_cur, w_cur = _run_consensus(list(perm), reverse_flag=rev_flag)
            assert w_cur == 2
            assert_array_equal(p_cur.calls, base_3.calls)
            assert_allclose(p_cur.alt_probability, base_3.alt_probability, rtol=1e-9, atol=1e-10)
    p_3sw, w_3sw = _run_consensus([1 - q1, 1 - q0, 1 - q2], reverse_flag=False)
    p_3mir, w_3mir = _run_consensus([q1[:, ::-1].copy(), q2[:, ::-1].copy(), q0[:, ::-1].copy()], reverse_flag=False)
    assert w_3sw == w_3mir == 2
    assert_array_equal(p_3sw.calls, base_3.calls)
    assert_array_equal(p_3mir.calls, base_3.calls)


@pytest.mark.method_unit("ls15", "ls22", "ls24")
def test_b030_retained_not_reuse_witness_and_tie_mask_consistency():
    """When retained and reuse=False with a tie-withheld incumbent_panel:
    1) stale context-witnessed calls from a prior round never leak when witness=None;
    2) fresh context witnesses on non-tied sites are preserved with accurate context_witnessed;
    3) fresh context witnesses on tie-withheld sites stay masked with context_witnessed decremented;
    4) permuted K=2 incumbent_panel aligns to outcome.fit before masking."""
    # Single-sample hom-REF evidence: direct support=1 < min_supporters=2 -> needs witness rescue to call!
    gl = np.broadcast_to([0.995, 0.004, 0.001], (1, 8, 3)).copy()
    observed = np.ones((1, 8), dtype=bool)
    base_task = _task(np.zeros((1, 8), dtype=np.int64))
    settings = (
        SelectionParameters(release=PathReleaseParameters(min_supporters=2)),
        DiscoveryParameters(),
        3.0,
        0.01,
    )
    # Round 0 (no witness): direct support=1 -> calls are all -1, alt_probability ~ 0.005 != 0.5, support=1.0!
    first = rounds.select_block(base_task, gl, observed, settings, reverse=False)
    assert_array_equal(first.panel.calls, np.full((1, 8), -1, dtype=np.int8))
    assert np.all(first.panel.alt_probability < 0.1)

    # Mark site 2 as tie-withheld (-1, 0.5, 0.0); site 5 remains low-support uncalled (-1, prob<0.1, sup=1.0).
    tie_calls = first.panel.calls.copy()
    tie_prob = first.panel.alt_probability.copy()
    tie_sup = first.panel.support.copy()
    tie_calls[0, 2] = -1
    tie_prob[0, 2] = 0.5
    tie_sup[0, 2] = 0.0
    tied_r0 = replace(first.panel, calls=tie_calls, alt_probability=tie_prob, support=tie_sup)

    # Subcase A: Fresh witness rescues non-tied site 5 -> site 5 IS called, site 2 stays (-1, 0.5, 0.0), context_witnessed == 1.
    wit_5 = np.zeros((1, 8), dtype=bool)
    wit_5[0, 5] = True
    follow_a = replace(
        base_task,
        incumbent=first.outcome,
        incumbent_release=first.release,
        incumbent_panel=tied_r0,
        incumbent_withheld_by_ties=1,
        founders=np.zeros((1, 8), dtype=np.int8),
        witness=wit_5,
        memo=first.memo,
    )
    res_a = rounds.select_block(follow_a, gl, observed, settings, reverse=False)
    assert res_a.summary.incumbent_retained is True
    assert res_a.summary.release_reused is True
    assert res_a.summary.withheld_by_ties == 1
    assert res_a.summary.context_witnessed == 1
    assert int(res_a.panel.calls[0, 5]) == 0
    assert int(res_a.panel.calls[0, 2]) == -1 and res_a.panel.alt_probability[0, 2] == 0.5 and res_a.panel.support[0, 2] == 0.0

    # Subcase B: Next round has witness=None (reuse=False because prior release had context_cells=1):
    # stale rescued call at site 5 must NOT leak from res_a.panel; site 2 stays tie-withheld; context_witnessed == 0!
    follow_b = replace(
        base_task,
        incumbent=res_a.outcome,
        incumbent_release=res_a.release,
        incumbent_panel=res_a.panel,
        incumbent_withheld_by_ties=res_a.summary.withheld_by_ties,
        founders=None,
        witness=None,
        memo=res_a.memo,
    )
    res_b = rounds.select_block(follow_b, gl, observed, settings, reverse=False)
    assert res_b.summary.incumbent_retained is True
    assert res_b.summary.release_reused is False
    assert res_b.summary.withheld_by_ties == 1
    assert res_b.summary.context_witnessed == 0
    assert int(res_b.panel.calls[0, 5]) == -1  # stale witness dropped!
    assert int(res_b.panel.calls[0, 2]) == -1 and res_b.panel.alt_probability[0, 2] == 0.5 and res_b.panel.support[0, 2] == 0.0

    # Subcase C: Fresh witness targets tie-withheld site 2 AND non-tied site 5 -> site 2 stays masked, site 5 rescued,
    # and summary.context_witnessed reports 1 (NOT 2)!
    wit_25 = np.zeros((1, 8), dtype=bool)
    wit_25[0, [2, 5]] = True
    follow_c = replace(follow_a, witness=wit_25)
    res_c = rounds.select_block(follow_c, gl, observed, settings, reverse=False)
    assert res_c.summary.incumbent_retained is True
    assert res_c.summary.withheld_by_ties == 1
    assert res_c.summary.context_witnessed == 1
    assert int(res_c.panel.calls[0, 2]) == -1
    assert int(res_c.panel.calls[0, 5]) == 0

    # Subcase D: Permuted K=2 incumbent_panel aligns by row content rather than raw index before applying tie mask.
    gl2 = np.vstack(
        [
            np.broadcast_to([0.995, 0.004, 0.001], (3, 8, 3)),
            np.broadcast_to([0.001, 0.004, 0.995], (3, 8, 3)),
        ]
    ).copy()
    obs2 = np.ones((6, 8), dtype=bool)
    p2 = np.array([[0] * 8, [1] * 8], dtype=np.int64)
    task2 = _task(p2)
    settings2 = (SelectionParameters(), DiscoveryParameters(), 3.0, 0.01)
    first2 = rounds.select_block(task2, gl2, obs2, settings2, reverse=False)
    assert first2.outcome.fit.panel.shape == (2, 8)
    # Reverse the row order in incumbent_panel and withhold site 3 ONLY on the all-1 row!
    idx_one = int(np.flatnonzero(np.all(first2.outcome.fit.panel == 1, axis=1))[0])
    idx_zero = 1 - idx_one
    perm_calls = first2.panel.calls[[idx_one, idx_zero]].copy()
    perm_prob = first2.panel.alt_probability[[idx_one, idx_zero]].copy()
    perm_sup = first2.panel.support[[idx_one, idx_zero]].copy()
    perm_calls[0, 3] = -1  # row 0 of perm_panel is the all-1 row
    perm_prob[0, 3] = 0.5
    perm_sup[0, 3] = 0.0
    perm_inc_panel = replace(first2.panel, calls=perm_calls, alt_probability=perm_prob, support=perm_sup)
    follow2 = replace(
        task2,
        incumbent=first2.outcome,
        incumbent_release=first2.release,
        incumbent_panel=perm_inc_panel,
        incumbent_withheld_by_ties=1,
        founders=first2.outcome.fit.panel.astype(np.int8),
        witness=np.ones((2, 8), dtype=bool),
        memo=first2.memo,
    )
    res2 = rounds.select_block(follow2, gl2, obs2, settings2, reverse=False)
    assert res2.summary.incumbent_retained is True
    assert res2.summary.withheld_by_ties == 1
    assert int(res2.panel.calls[idx_one, 3]) == -1
    assert int(res2.panel.calls[idx_zero, 3]) == 0

    # Subcase E (5-T2-3 MUST-FIX #1 & SHOULD-FIX #2): Low-support K=2 block (all direct calls == -1) with
    # an unobserved site 0 and ONLY row 1 site 5 tie-withheld. MAP alignment from (calls, alt_probability)
    # must disambiguate row 0 vs row 1 without smearing row 1's tie mask onto row 0, must allow a fresh
    # witness rescue on row 0 site 5, and must not count unobserved site 0 toward withheld_by_ties!
    gl_low = np.vstack(
        [
            np.broadcast_to([0.999, 0.0005, 0.0005], (1, 6, 3)),
            np.broadcast_to([0.0005, 0.0005, 0.999], (1, 6, 3)),
        ]
    ).copy()
    obs_low = np.ones((2, 6), dtype=bool)
    obs_low[:, 0] = False  # unobserved everywhere -> (-1, 0.5, 0.0) in both rows natively
    task_low = _task(np.array([[0] * 6, [1] * 6], dtype=np.int64))
    settings_low = (SelectionParameters(release=PathReleaseParameters(min_supporters=2)), DiscoveryParameters(), 3.0, 0.01)
    first_low = rounds.select_block(task_low, gl_low, obs_low, settings_low, reverse=False)
    assert_array_equal(first_low.panel.calls, np.full((2, 6), -1, dtype=np.int8))
    r0_idx = int(np.flatnonzero(np.all(first_low.outcome.fit.panel[:, 1:] == 0, axis=1))[0])
    r1_idx = 1 - r0_idx
    low_calls = first_low.panel.calls.copy()
    low_prob = first_low.panel.alt_probability.copy()
    low_sup = first_low.panel.support.copy()
    low_calls[r1_idx, 5] = -1
    low_prob[r1_idx, 5] = 0.5
    low_sup[r1_idx, 5] = 0.0
    # Also simulate consensus conservatism on latent-agreed row 0 site 2 (slightly less confident prob).
    low_prob[r0_idx, 2] = 0.12
    low_sup[r0_idx, 2] = 0.5
    tied_low = replace(first_low.panel, calls=low_calls, alt_probability=low_prob, support=low_sup)
    wit_low = np.zeros((2, 6), dtype=bool)
    wit_low[r0_idx, 5] = True  # witness rescues non-tied row 0 at site 5
    follow_low = replace(
        task_low,
        incumbent=first_low.outcome,
        incumbent_release=first_low.release,
        incumbent_panel=tied_low,
        incumbent_withheld_by_ties=1,
        founders=first_low.outcome.fit.panel.astype(np.int8),
        witness=wit_low,
        memo=first_low.memo,
    )
    res_low = rounds.select_block(follow_low, gl_low, obs_low, settings_low, reverse=False)
    assert res_low.summary.incumbent_retained is True
    assert res_low.summary.release_reused is True
    assert res_low.summary.withheld_by_ties == 1
    assert res_low.summary.context_witnessed == 1
    assert int(res_low.panel.calls[r0_idx, 5]) == 0
    assert res_low.panel.alt_probability[r0_idx, 5] < 0.05
    assert int(res_low.panel.calls[r1_idx, 5]) == -1 and res_low.panel.alt_probability[r1_idx, 5] == 0.5
    # Consensus posterior/support conservatism preserved on row 0 site 2 (exact stored copy -> rtol=1e-9, atol=1e-10).
    assert_allclose(res_low.panel.alt_probability[r0_idx, 2], 0.12, rtol=1e-9, atol=1e-10)
    assert_allclose(res_low.panel.support[r0_idx, 2], 0.5, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# B-031: Context refit preserves multi-carrier (_refit_sites) calls when car_mass <= 1.5
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls28")
def test_b031_context_refit_preserves_two_carrier_low_mass_and_withholds_single_carrier_shadow(monkeypatch):
    """On an unmasked block with car_mass_sub <= single_carrier_max_mass (1.5):
    - count=2 carriers (each 0.65 -> mass=1.30) keep valid _refit_sites calls (supporters >= 2.0),
      while unobserved sites stay -1 without chimeric template fallback;
    - a 1-carrier deletion shadow (count=1, mass=0.95) stays withheld (-1)."""
    from tests.methods.assembly_u.test_gap_refit import _gl_from_dosage

    rng = np.random.default_rng(50311)
    k, n_blk, blk_sites, n_samples = 4, 3, 16, 10
    total_sites = n_blk * blk_sites
    starts = np.arange(0, total_sites, blk_sites, dtype=np.int64)
    stops = starts + blk_sites
    intervals = np.full(n_blk - 1, 0.005, dtype=np.float64)

    h_true = rng.integers(0, 2, size=(k, total_sites), dtype=np.int8)
    # Make founders clearly distinct on every block, and ensure founder 3 differs from founder 1 on block 1.
    for b in range(n_blk):
        lo = int(starts[b])
        for f in range(k):
            h_true[f, lo : lo + 4] = (f >> np.arange(4)) & 1
    h_true[3, starts[1] : stops[1]] = 1 - h_true[1, starts[1] : stops[1]]

    # Chimeric duplicate input: founder 3 duplicated from founder 1 on block 1.
    h_inf = h_true.copy()
    h_inf[3, starts[1] : stops[1]] = h_true[1, starts[1] : stops[1]]

    # --- Subcase A: count=2 carriers, mass=1.30 <= 1.5 on unmasked block 1 ---
    dosage_2c = np.zeros((n_samples, total_sites), dtype=np.int64)
    for s in (0, 1):
        dosage_2c[s] = h_true[0] + h_true[3]
    for s in range(2, n_samples):
        f1 = s % 3
        f2 = (s + 1) % 3
        dosage_2c[s] = h_true[f1] + h_true[f2]
    gl_2c, obs_2c, cohort_2c = _gl_from_dosage(rng, dosage_2c, depth=14.0)
    # Force one unobserved site across both carriers of founder 3 in block 1 so _refit_sites must withhold it.
    withheld_site = int(starts[1]) + 7
    obs_2c[:2, withheld_site] = False
    gl_2c[:2, withheld_site, :] = 1.0 / 3.0

    # Construct cavity array giving samples 0 and 1 each 0.65 mass on (0, 3) and 0.35 on (0, 1) on block 1:
    # count[3] = 2 (two samples with carrier prob 0.65 > 0.5), mass[3] = 1.30 <= 1.5.
    s_dim = k + 1
    cavity_2c = np.zeros((n_samples, n_blk, s_dim, s_dim), dtype=np.float64)
    for b in range(n_blk):
        for s in (0, 1):
            w3 = 0.65 if b == 1 else 0.98
            w1 = 1.0 - w3
            cavity_2c[s, b, 0, 3] = 0.5 * w3
            cavity_2c[s, b, 3, 0] = 0.5 * w3
            cavity_2c[s, b, 0, 1] = 0.5 * w1
            cavity_2c[s, b, 1, 0] = 0.5 * w1
        for s in range(2, n_samples):
            f1 = s % 3
            f2 = (s + 1) % 3
            cavity_2c[s, b, f1, f2] += 0.5
            cavity_2c[s, b, f2, f1] += 0.5
    car_mass_2c = np.zeros((k, n_blk), dtype=np.float64)
    for b in range(n_blk):
        carried = (
            cavity_2c[:, b, :k, :].sum(axis=2)
            + cavity_2c[:, b, :, :k].sum(axis=1)
            - np.diagonal(cavity_2c[:, b], axis1=1, axis2=2)[:, :k]
        )
        car_mass_2c[:, b] = carried.sum(axis=0)
    assert_allclose(car_mass_2c[3, 1], 1.30, rtol=1e-9, atol=1e-10)

    unmasked_2c = np.zeros((k, n_blk), dtype=np.bool_)
    unmasked_2c[3, 1] = True
    stub_2c = SimpleNamespace(
        unmasked=unmasked_2c,
        carrier_mass=car_mass_2c,
        cavity=cavity_2c,
        slots=np.zeros((n_samples, n_blk), dtype=np.int8),
        expected_bg_copies=np.zeros((n_samples, n_blk)),
        subbins=None,
        sub_carrier_mass=car_mass_2c,
    )
    monkeypatch.setattr(context_refit, "cavity_zipper_unmask", lambda *args, **kwargs: stub_2c)

    cfg = ContextRefitParameters(posterior_threshold=0.99, min_support=2.0)
    task_2c = context_refit.ContextRefitTask(
        index=0,
        members=tuple(range(n_blk)),
        h=h_inf,
        columns=np.arange(total_sites, dtype=np.int64),
        starts=starts,
        stops=stops,
        intervals_morgans=intervals,
        rate=COPYING_RATE,
        config=cfg,
        unknown_mass=0.01,
        census_key=None,
        template=h_inf.copy(),
        block_ids=tuple(range(n_blk)),
        carriers=np.ones(k, dtype=np.float64),
    )
    outputs_2c = context_refit.refit_component(
        task_2c.h, gl_2c, obs_2c, starts, stops, intervals, COPYING_RATE, cfg, 0.01,
        cohort=cohort_2c, reverse=False, gap_parameters=GapRefitParameters(),
    )
    res_2c, _q_2c, sup_2c, _slots_2c, rep_2c, rel_2c = outputs_2c
    lo1, hi1 = int(starts[1]), int(stops[1])
    called_2c = res_2c[3, lo1:hi1] >= 0
    # Valid multi-carrier calls (count=2, supporters=2.0, mass=1.30 <= 1.5) must be preserved, not wiped!
    assert int(called_2c.sum()) >= 14
    assert int(np.count_nonzero(called_2c & (res_2c[3, lo1:hi1] != h_true[3, lo1:hi1]))) == 0
    assert np.all(sup_2c[3, lo1:hi1][called_2c] >= 2.0)
    assert int(res_2c[3, withheld_site]) == -1
    assert not bool(rel_2c[3, withheld_site])
    assert rep_2c["gap_refit_recovered_cells"] == 0

    _, props_2c, *_ = context_refit.finish_component(task_2c, outputs_2c, obs_2c)
    # Founder 3 stays a distinct row on block 1 with withheld_site still -1 (no chimeric template fallback).
    prop1 = props_2c[1]
    assert prop1.calls.shape[0] == 4
    matched_rows = [
        ri for ri in range(len(prop1.calls))
        if int((prop1.calls[ri] >= 0).sum()) >= 14
        and int(np.count_nonzero((prop1.calls[ri] >= 0) & (prop1.calls[ri] != h_true[3, lo1:hi1]))) == 0
    ]
    assert len(matched_rows) == 1
    assert int(prop1.calls[matched_rows[0], withheld_site - lo1]) == -1

    # --- Subcase B: 1-carrier deletion shadow (count=1, mass=0.95 <= 1.5) stays withheld ---
    dosage_1c = np.zeros((n_samples, total_sites), dtype=np.int64)
    # Sample 0 carries (0, 3) on flanks 0 and 2, but has a deletion shadow (homozygous for founder 0) on block 1.
    dosage_1c[0] = h_true[0] + h_true[3]
    dosage_1c[0, lo1:hi1] = 2 * h_true[0, lo1:hi1]
    for s in range(1, n_samples):
        f1 = s % 3
        f2 = (s + 1) % 3
        dosage_1c[s] = h_true[f1] + h_true[f2]
    gl_1c, obs_1c, cohort_1c = _gl_from_dosage(rng, dosage_1c, depth=14.0)

    cavity_1c = np.zeros((n_samples, n_blk, s_dim, s_dim), dtype=np.float64)
    for b in range(n_blk):
        w3 = 0.95 if b == 1 else 0.98
        w1 = 1.0 - w3
        cavity_1c[0, b, 0, 3] = 0.5 * w3
        cavity_1c[0, b, 3, 0] = 0.5 * w3
        cavity_1c[0, b, 0, 1] = 0.5 * w1
        cavity_1c[0, b, 1, 0] = 0.5 * w1
        for s in range(1, n_samples):
            f1 = s % 3
            f2 = (s + 1) % 3
            cavity_1c[s, b, f1, f2] += 0.5
            cavity_1c[s, b, f2, f1] += 0.5
    car_mass_1c = np.zeros((k, n_blk), dtype=np.float64)
    for b in range(n_blk):
        carried = (
            cavity_1c[:, b, :k, :].sum(axis=2)
            + cavity_1c[:, b, :, :k].sum(axis=1)
            - np.diagonal(cavity_1c[:, b], axis1=1, axis2=2)[:, :k]
        )
        car_mass_1c[:, b] = carried.sum(axis=0)
    assert_allclose(car_mass_1c[3, 1], 0.95, rtol=1e-9, atol=1e-10)

    stub_1c = SimpleNamespace(
        unmasked=unmasked_2c,
        carrier_mass=car_mass_1c,
        cavity=cavity_1c,
        slots=np.zeros((n_samples, n_blk), dtype=np.int8),
        expected_bg_copies=np.zeros((n_samples, n_blk)),
        subbins=None,
        sub_carrier_mass=car_mass_1c,
    )
    monkeypatch.setattr(context_refit, "cavity_zipper_unmask", lambda *args, **kwargs: stub_1c)

    outputs_1c = context_refit.refit_component(
        task_2c.h, gl_1c, obs_1c, starts, stops, intervals, COPYING_RATE, cfg, 0.01,
        cohort=cohort_1c, reverse=False, gap_parameters=GapRefitParameters(),
    )
    res_1c, _q_1c, _sup_1c, _slots_1c, _rep_1c, rel_1c = outputs_1c
    assert np.all(res_1c[3, lo1:hi1] == -1)
    assert not np.any(rel_1c[3, lo1:hi1])

    # Even with looser min_support=1.0, max(2.0, config.min_support) keeps the 1-carrier deletion shadow withheld.
    cfg_lo = ContextRefitParameters(posterior_threshold=0.99, min_support=1.0)
    res_1c_lo, *_ = context_refit.refit_component(
        task_2c.h, gl_1c, obs_1c, starts, stops, intervals, COPYING_RATE, cfg_lo, 0.01,
        cohort=cohort_1c, reverse=False, gap_parameters=GapRefitParameters(),
    )
    assert np.all(res_1c_lo[3, lo1:hi1] == -1)


# ---------------------------------------------------------------------------
# B-032: Candidate-bank _race K-scaling and tie-class cut + wide-class guard
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls19")
def test_b032_race_scaling_and_k30_deletions_never_truncated(monkeypatch):
    """race_keep/race_min_starts preserve small-K floors and scale linearly so all 30 K=30 deletions survive."""
    assert race_keep(1) == RACE_KEEP == 16
    assert race_keep(8) == 16
    assert race_keep(12) == 24
    assert race_keep(30) == 60
    assert race_min_starts(1) == RACE_MIN_STARTS == 24
    assert race_min_starts(8) == 24
    assert race_min_starts(12) == 32
    assert race_min_starts(30) == 68

    rng = np.random.default_rng(50321)
    panel30 = B.distinct_rows(rng, 30, 16)
    deletions = [np.delete(panel30, i, axis=0) for i in range(30)]
    assert len(deletions) == 30 <= race_min_starts(30)

    # 30 deletions alone: len(starts) <= race_keep(30) -> kept whole without truncation.
    ws = SimpleNamespace(quanta=BlockQuanta.floors())
    kept_del = bank._race(ws, deletions, lambda e: 0.0, keep=race_keep(30), quantum=ws.quanta.nll, reverse=False)
    assert len(kept_del) == 30
    # keep <= 0 guard: returns [] rather than indexing order[-1].
    assert bank._race(ws, deletions, lambda e: 0.0, keep=0, quantum=ws.quanta.nll, reverse=False) == []
    assert bank._race(ws, deletions, lambda e: 0.0, keep=-3, quantum=ws.quanta.nll, reverse=False) == []

    # 30 deletions + 50 lower-scoring replacement starts: racing with keep=race_keep(30)=60 preserves all 30 deletions.
    replacements = [B.distinct_rows(rng, 30, 16) for _ in range(50)]
    starts = deletions + replacements
    score_by_key: dict[bytes, float] = {}
    sols = []
    fams = []
    for idx, st in enumerate(starts):
        key = st.astype(np.int8).tobytes()
        score_by_key[key] = -10.0 - 0.01 * idx if idx < 30 else -50.0 - 0.1 * idx
        sols.append(SimpleNamespace(key=key))
        fams.append((key,))

    monkeypatch.setattr(bank, "fit_panels", lambda _ws, _st, _it, with_families=True, omissions=None: (sols, [], fams))
    raced = bank._race(
        ws,
        starts,
        lambda entry: score_by_key[entry.solution.key],
        keep=race_keep(30),
        quantum=ws.quanta.nll,
        reverse=False,
    )
    raced_keys = {st.astype(np.int8).tobytes() for st in raced}
    assert len(raced) >= 60
    for d in deletions:
        assert d.astype(np.int8).tobytes() in raced_keys


@pytest.mark.method_unit("ls19")
def test_b032_race_keeps_one_ulp_tie_at_cut_whole_and_guards_wide_class(monkeypatch):
    """_race keeps a 1-ULP tie at the cut whole (invariant to order and reverse) and guards wide chains."""
    rng = np.random.default_rng(50322)
    quantum = BlockQuanta.floors().nll  # 2^-10
    ws = SimpleNamespace(quanta=BlockQuanta.floors())

    # 20 distinct starts: 0..14 at -10.0, 15 at -12.0, 16 at -12.0 - 1e-12 (within quantum), 17..19 at -20.0.
    starts = [B.distinct_rows(rng, 2, 12) for _ in range(20)]
    scores_list = [-10.0] * 15 + [-12.0, -12.0 - 1e-12] + [-20.0] * 3
    score_map = {st.astype(np.int8).tobytes(): sc for st, sc in zip(starts, scores_list, strict=True)}
    assert len(score_map) == 20

    def fake_fit(_ws, cur_starts, _iters, with_families=True, omissions=None):
        sols = [SimpleNamespace(key=st.astype(np.int8).tobytes()) for st in cur_starts]
        return sols, [], [(s.key,) for s in sols]

    monkeypatch.setattr(bank, "fit_panels", fake_fit)

    kept_fwd = bank._race(
        ws, starts, lambda e: score_map[e.solution.key], keep=16, quantum=quantum, reverse=False
    )
    kept_rev = bank._race(
        ws, starts[::-1], lambda e: score_map[e.solution.key], keep=16, quantum=quantum, reverse=True
    )
    keys_fwd = {st.astype(np.int8).tobytes() for st in kept_fwd}
    keys_rev = {st.astype(np.int8).tobytes() for st in kept_rev}
    expected_keys = {starts[i].astype(np.int8).tobytes() for i in range(17)}
    assert len(kept_fwd) == 17
    assert keys_fwd == expected_keys
    assert keys_rev == expected_keys

    # Wide-class guard: 40 starts chained by 0.5 * quantum (span 19.5 * quantum > WIDE_CLASS_QUANTA * quantum).
    wide_starts = [B.distinct_rows(rng, 2, 12) for _ in range(40)]
    wide_scores = {
        st.astype(np.int8).tobytes(): -10.0 - 0.5 * quantum * i for i, st in enumerate(wide_starts)
    }
    assert len(wide_scores) == 40
    assert 39 * 0.5 * quantum > WIDE_CLASS_QUANTA * quantum

    kept_wide = bank._race(
        ws, wide_starts, lambda e: wide_scores[e.solution.key], keep=16, quantum=quantum, reverse=False
    )
    # Anchored band around the 16th score (-10 - 7.5q): keeps indices 0..17 (18 starts), NOT all 40.
    assert len(kept_wide) == 18
    assert {st.astype(np.int8).tobytes() for st in kept_wide} == {
        wide_starts[i].astype(np.int8).tobytes() for i in range(18)
    }


# ---------------------------------------------------------------------------
# B-152: _batch_escape and _batch_snaps tie-class halving & mirror invariance
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls05", "ls07")
def test_b152_batch_halve_size_respects_tie_classes():
    """_batch_halve_size never cuts inside a tied gain class and always strictly shrinks or returns 0."""
    # All 4 tied -> cannot shrink without splitting the class -> 0 (break).
    assert fit._batch_halve_size(np.array([10.0, 10.0, 10.0, 10.0]), relative=FLIP_TIE) == 0
    assert fit._batch_halve_size(np.array([4.0, 4.0, 4.0, 4.0]), absolute=1e-3) == 0
    # Clean boundary between [10, 10] and [5, 5] -> 2.
    assert fit._batch_halve_size(np.array([10.0, 10.0, 5.0, 5.0]), relative=FLIP_TIE) == 2
    # Head tie [10, 10, 10, 1] -> c_lo=0 < 2, c_hi=3 < 4 -> 3 (keeps whole class).
    assert fit._batch_halve_size(np.array([10.0, 10.0, 10.0, 1.0]), relative=FLIP_TIE) == 3
    # Tail tie [10, 5, 5, 5] -> c_lo=1 < 2, c_hi=4 == 4 -> 0 (break).
    assert fit._batch_halve_size(np.array([10.0, 5.0, 5.0, 5.0]), relative=FLIP_TIE) == 0
    # Interior tie [10, 9, 5, 5, 5, 1] -> half=3 in [2, 5), c_lo=2 >= 2 -> 2.
    assert fit._batch_halve_size(np.array([10.0, 9.0, 5.0, 5.0, 5.0, 1.0]), absolute=1e-3) == 2


@pytest.mark.method_unit("ls05")
def test_b152_batch_escape_mirror_reversal_and_tie_class_invariance():
    """_batch_escape is invariant to genomic mirror reversal when gains tie across sites."""
    panel = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int64)
    freq = np.array([0.5, 0.5], dtype=np.float64)
    site_freq = np.full(8, 0.5, dtype=np.float64)
    reg = fit.regularizer(panel, freq, site_frequency=site_freq)
    objective = reg  # baseline log_likelihood = 0.0

    # Workspace stub: rejects 4-site flip (gain < target), accepts any 2-site flip (gain > target).
    class _StubWorkspace:
        def __init__(self, base_panel):
            self.base = base_panel
            self.prepared = SimpleNamespace(site_frequency=site_freq)

        def state(self, trial, _freq, _level):
            n_flips = int(np.count_nonzero(trial != self.base))
            ll = 20.0 if n_flips == 2 else 1.0
            return {"log_likelihood": ll}

    # Case A: 4 tied sites [1, 2, 5, 6] with equal gain 5.0 (within FLIP_TIE).
    # Halving MUST NOT split the 4-site tie class into [1, 2] (forward) vs [5, 6] (mirrored): returns None in both!
    exact_tied = np.zeros((2, 8), dtype=np.float64)
    exact_tied[0, [1, 2, 5, 6]] = 5.0
    exact_tied[0, 6] = 5.0 * (1.0 - 0.5 * FLIP_TIE)  # sub-FLIP_TIE perturbation inside the tie class
    ws_fwd = _StubWorkspace(panel)
    ws_rev = _StubWorkspace(panel[:, ::-1])
    assert fit._batch_escape(panel, freq, exact_tied, 1e-6, ws_fwd, objective) is None
    assert fit._batch_escape(panel[:, ::-1], freq, exact_tied[:, ::-1], 1e-6, ws_rev, objective) is None

    # Case B: 2 high-gain tied sites [2, 6] (10.0) + 2 low-gain tied sites [1, 5] (4.0).
    # Full 4-flip fails, halving cuts cleanly between classes and accepts the exact same 2 sites in both orientations!
    exact_two_class = np.zeros((2, 8), dtype=np.float64)
    exact_two_class[0, [2, 6]] = 10.0
    exact_two_class[0, [1, 5]] = 4.0
    res_fwd = fit._batch_escape(panel, freq, exact_two_class, 1e-6, ws_fwd, objective)
    res_rev = fit._batch_escape(panel[:, ::-1], freq, exact_two_class[:, ::-1], 1e-6, ws_rev, objective)
    assert res_fwd is not None and res_rev is not None
    trial_fwd, _ = res_fwd
    trial_rev, _ = res_rev
    assert_array_equal(trial_rev[:, ::-1], trial_fwd)
    assert_array_equal(np.flatnonzero(trial_fwd[0] != panel[0]), [2, 6])


@pytest.mark.method_unit("ls07")
def test_b152_batch_snaps_mirror_reversal_and_tie_class_invariance():
    """_batch_snaps is invariant to genomic mirror reversal when snap bounds tie across sites."""
    panel = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int64)
    freq = np.array([0.5, 0.5], dtype=np.float64)
    tol = 2.0**-10

    class _SnapWorkspace:
        def __init__(self, base_panel, accept_counts):
            self.base = base_panel
            self.accept_counts = set(accept_counts)

        def state(self, trial, _freq, _level):
            n_flips = int(np.count_nonzero(trial != self.base))
            return {"log_likelihood": 20.0 if n_flips in self.accept_counts else 0.5}

    selection = lambda _p, _f, ll: ll

    # Case A: 4 tied snap bounds (within tol) where full 4-snap fails and 2-snap would accept -> must return None!
    props_tied = [(3.0, 0, 1), (3.0 - 0.25 * tol, 0, 2), (3.0 - 0.5 * tol, 0, 5), (3.0, 0, 6)]
    props_tied_rev = [(b, k, 7 - s) for b, k, s in props_tied]
    ws_a_fwd = _SnapWorkspace(panel, {2})
    ws_a_rev = _SnapWorkspace(panel[:, ::-1], {2})
    assert fit._batch_snaps(panel, freq, props_tied, 3.0, 0.0, tol, ws_a_fwd, selection) is None
    assert fit._batch_snaps(panel[:, ::-1], freq, props_tied_rev, 3.0, 0.0, tol, ws_a_rev, selection) is None

    # Case B: 3 tied high-bound snaps (sites 1, 4, 6) + 1 low-bound snap (site 2); 4-snap fails, 3-snap succeeds.
    props_3_1 = [(4.0, 0, 1), (4.0 - 0.2 * tol, 0, 4), (4.0, 0, 6), (1.0, 0, 2)]
    props_3_1_rev = [(b, k, 7 - s) for b, k, s in props_3_1]
    ws_b_fwd = _SnapWorkspace(panel, {3})
    ws_b_rev = _SnapWorkspace(panel[:, ::-1], {3})
    out_fwd = fit._batch_snaps(panel, freq, props_3_1, 4.0, 0.0, tol, ws_b_fwd, selection)
    out_rev = fit._batch_snaps(panel[:, ::-1], freq, props_3_1_rev, 4.0, 0.0, tol, ws_b_rev, selection)
    assert out_fwd is not None and out_rev is not None
    trial_fwd, _, _, n_fwd = out_fwd
    trial_rev, _, _, n_rev = out_rev
    assert n_fwd == n_rev == 3
    assert_array_equal(trial_rev[:, ::-1], trial_fwd)
    assert_array_equal(np.flatnonzero(trial_fwd[0] != panel[0]), [1, 4, 6])
