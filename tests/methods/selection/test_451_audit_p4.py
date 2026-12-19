"""v4.51.0 Fresh-Eyes Codebase Audit regression tests for Selection (P4-01, P4-04, P4-05, P4-06, P4-07, P4-09, P4-10)."""

from __future__ import annotations

import inspect

import numpy as np
import selection_ls_builders as B
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.selection import bank, context_refit, fit, objective, rounds, search
from haplotype_reconstruction.science.selection.parameters import (
    BACKGROUND_COUNT_BAND,
    ContextRefitParameters,
    PathSearchParameters,
    SelectionParameters,
)
from haplotype_reconstruction.science.selection.rounds import BlockTask, _proposal_set_digest, select_block
from haplotype_reconstruction.science.shared.copying_model import PreparedBlock
from haplotype_reconstruction.stages.selection import tasks as sel_tasks

# Continuous float tolerance well above ULP drift and well below scientific scale (AGENTS.md §2.6).
TOL = dict(rtol=1e-9, atol=1e-10)


def test_p4_01_lazy_merges_preserve_scientific_outputs_and_bound_materializations(monkeypatch):
    """P4-01: lazy_merges=True matches eager proposals on _merge_bounds_key sensitivity, merge_bounds,
    _merge_panel_ranks, and full search_panel outcomes while materializing O(K) instead of O(K^2) merge panels."""
    rng = np.random.default_rng(45101)
    k, n, length = 14, 36, 12
    d = B.simulate_block(rng, n=n, length=length, k=k, depth=3.0)
    prepared = B.prepared(d["gl"], d["observed"], B.intervals(rng, length))
    cfg = PathSearchParameters()
    base = fit.fit_fixed(d["founders"], None, prepared, cfg)
    assert len(base.panel) >= 6

    # 1. Compare eager vs lazy proposals, merge_bounds, and _merge_panel_ranks directly.
    eager_props = search.proposals(base, np.empty((0, length), np.int64), reverse=False, lazy_merges=False)
    lazy_props = search.proposals(base, np.empty((0, length), np.int64), reverse=False, lazy_merges=True)
    eager_drops = {o: (p, q) for kind, p, q, o in eager_props if kind == "drop"}
    eager_merges = [(p, q, o) for kind, p, q, o in eager_props if kind == "merge"]
    lazy_drops = {o: (p, q) for kind, p, q, o in lazy_props if kind == "drop"}
    lazy_merges = [(p, q, o) for kind, p, q, o in lazy_props if kind == "merge"]
    assert len(lazy_merges) == len(eager_merges)
    assert all(isinstance(m[0], search._LazyMerge) for m in lazy_merges)

    b_eager, p_eager = search.merge_bounds(base.panel, eager_drops, eager_merges, prepared)
    b_lazy, p_lazy = search.merge_bounds(base.panel, lazy_drops, lazy_merges, prepared)
    assert p_lazy == p_eager
    assert_allclose(b_lazy, b_eager, **TOL)

    # _merge_bounds_key must distinguish consensus changes without materializing panels.
    key1 = search._merge_bounds_key(base.panel, base.frequencies, lazy_merges)
    key2 = search._merge_bounds_key(base.panel, base.frequencies, eager_merges)
    assert isinstance(key1, bytes) and len(key1) > 0 and isinstance(key2, bytes)
    if lazy_merges:
        m0 = lazy_merges[0][0]
        flipped = search._LazyMerge(
            i=m0.i,
            j=m0.j,
            k_out=m0.k_out,
            consensus=(m0.consensus ^ 1).copy(),
            merged_frequency=m0.merged_frequency,
        )
        alt_merges = [(flipped, lazy_merges[0][1], lazy_merges[0][2]), *lazy_merges[1:]]
        assert search._merge_bounds_key(base.panel, base.frequencies, alt_merges) != key1

    # _merge_panel_ranks parity between eager panels and _LazyMerge descriptors.
    ctx_rows = base.panel[: max(2, len(base.panel) // 2)].copy()
    ctx = objective.ContextFounders(ctx_rows, site_frequency=prepared.site_frequency)
    r_eager = search._merge_panel_ranks(base.panel, eager_merges)
    r_lazy = search._merge_panel_ranks(base.panel, lazy_merges)
    assert r_lazy == r_eager

    # 2. Full search_panel (with context) materializes far fewer panels than total K(K-1)/2 merges.
    mat_calls = [0]
    orig_mat = search._materialize_merge_panel

    def spy_mat(*args, **kwargs):
        mat_calls[0] += 1
        return orig_mat(*args, **kwargs)

    monkeypatch.setattr(search, "_materialize_merge_panel", spy_mat)
    k_big = 18
    p_big = B.distinct_rows(np.random.default_rng(451011), k_big, length)
    d_big = B.simulate_block(np.random.default_rng(451012), n=24, length=length, k=6, depth=2.0)
    prep_big = B.prepared(d_big["gl"], d_big["observed"], B.intervals(np.random.default_rng(451012), length))
    ctx_big = objective.ContextFounders(p_big[:4], site_frequency=prep_big.site_frequency)
    cfg_1 = PathSearchParameters(round_backstop_base=1, round_backstop_per_founder=0)
    mat_calls[0] = 0
    out_ctx = search.search_panel(
        p_big, np.empty((0, length), np.int64), prep_big, cfg_1, founders=ctx_big, reverse=False
    )
    assert out_ctx.fit is not None
    # Total pairs = 18 * 17 / 2 = 153; lazy mode only materializes shortlisted/exact merges (<< 153).
    assert mat_calls[0] < (k_big * (k_big - 1)) // 2

    # Verify exact parity between lazy and eager search_panel on a moderate block (with and without context).
    orig_props = search.proposals
    for use_ctx in (None, ctx):
        monkeypatch.setattr(
            search, "proposals", lambda *a, **kw: orig_props(*a, **{**kw, "lazy_merges": False})
        )
        res_eager = search.search_panel(
            base.panel, np.empty((0, length), np.int64), prepared, cfg, founders=use_ctx, reverse=False
        )
        monkeypatch.undo()
        res_lazy = search.search_panel(
            base.panel, np.empty((0, length), np.int64), prepared, cfg, founders=use_ctx, reverse=False
        )
        assert_array_equal(res_lazy.fit.panel, res_eager.fit.panel)
        assert_allclose(res_lazy.fit.frequencies, res_eager.fit.frequencies, **TOL)
        assert_allclose(res_lazy.fit.objective, res_eager.fit.objective, **TOL)


def test_p4_04_block_reuse_guards_and_proposal_dedup_consistency(monkeypatch):
    """P4-04: (a) complete_proposals strips empty/all-uncalled proposals and deduplicates matching _proposal_set_digest;
    (b) select_block withholds next_block_key when len(bank) > l2_bank_cap or TRAJECTORY_SELECTION_CAP fires."""
    rng = np.random.default_rng(45104)
    d = B.simulate_block(rng, n=18, length=10, k=3, depth=3.0)
    gl, obs, iv = d["gl"], d["observed"], B.intervals(rng, 10)
    p_a = np.array([[0, 1, 0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]], dtype=np.int8)
    p_a_perm = p_a[[1, 0]].copy()
    p_empty = np.empty((0, 10), dtype=np.int8)
    p_all_unc = np.full((2, 10), -1, dtype=np.int8)

    # 1. complete_proposals strips empty/all-uncalled and deduplicates identical / row-permuted proposals.
    sources_out, _bank_panel, total_missing, _overflow = bank.complete_proposals(
        d["founders"], (p_empty, p_all_unc, p_a, p_a_perm), reverse=False
    )
    # sources_out = (original, unique_proposal_a) -> length 2 (not 5!).
    assert len(sources_out) == 2
    assert total_missing == 0

    # All-uncalled / empty proposals digest to () (same as empty tuple).
    assert _proposal_set_digest((p_empty, p_all_unc)) == ()

    # 2. select_block withholds next_block_key when trajectory_cap_backstop triggers (TRAJECTORY_SELECTION_CAP = 0).
    sel_cfg = SelectionParameters()
    disc_cfg = DiscoveryParameters()
    settings = (sel_cfg, disc_cfg, 1.0, 0.01)
    task0 = BlockTask(
        index=0,
        block=0,
        site_start=0,
        positions=np.arange(10, dtype=np.int64) * 100,
        kept=np.ones(10, dtype=np.bool_),
        columns=np.arange(10, dtype=np.int64),
        intervals=iv,
        latent=d["founders"],
        proposals=(),
        founders=None,
        incumbent=None,
        incumbent_release=None,
        memo=None,
        keep_memo=False,
        label="p4_04_traj",
    )
    monkeypatch.setattr(fit, "TRAJECTORY_SELECTION_CAP", 0)
    res_traj = select_block(task0, gl, obs, settings, reverse=False)
    monkeypatch.undo()
    if dict(res_traj.outcome.work).get("trajectory_cap_backstop", 0) > 0:
        assert rounds._BLOCK_KEY_SEP not in res_traj.outcome.input_key

    # 3. select_block withholds next_block_key when len(bank) > l2_bank_cap (l2 k_ref shrinks below bank cap).
    monkeypatch.setattr(rounds, "BANK_MAX_ROWS_FLOOR", 1)
    monkeypatch.setattr(rounds, "BANK_MAX_ROWS_FACTOR", 1)
    monkeypatch.setattr(bank, "BANK_MAX_ROWS_FLOOR", 64)
    monkeypatch.setattr(bank, "BANK_MAX_ROWS_FACTOR", 8)
    extra_rows = B.distinct_rows(np.random.default_rng(451042), 6, 10).astype(np.int8)
    task_big_bank = BlockTask(
        index=0,
        block=0,
        site_start=0,
        positions=np.arange(10, dtype=np.int64) * 100,
        kept=np.ones(10, dtype=np.bool_),
        columns=np.arange(10, dtype=np.int64),
        intervals=iv,
        latent=d["founders"][:2],
        proposals=(extra_rows,),
        founders=d["founders"][:2],
        incumbent=None,
        incumbent_release=None,
        memo=None,
        keep_memo=False,
        label="p4_04_cap",
    )
    res_cap = select_block(task_big_bank, gl, obs, settings, reverse=False)
    l2_cap = max(1, max(len(task_big_bank.latent), len(res_cap.outcome.fit.panel)))
    assert res_cap.summary.bank is not None
    assert res_cap.summary.bank.bank_rows > l2_cap
    assert rounds._BLOCK_KEY_SEP not in res_cap.outcome.input_key


def test_p4_05_matching_sensitivities_sparse_inf_costs_and_incomplete_matching():
    """P4-05: _matching_sensitivities on sparse (+inf) cost matrices matches exact brute-force matching_costs
    for totals, drop_delta, add_rho, and add_sigma — including when filled < min(F, K)."""
    inf = np.inf
    # Case 1: disconnected sparse bipartite graph where min(F, K) = 4 but max finite matching has filled = 2 < 4.
    sparse_cost = np.array(
        [
            [1.0, 4.0, inf, inf],
            [2.0, 3.0, inf, inf],
            [inf, inf, inf, inf],
            [inf, inf, inf, inf],
        ],
        dtype=np.float64,
    )
    # Case 2: partially sparse rectangular F=4, K=5 where some columns are unreachable (dist == inf in Johnson step).
    rect_cost = np.array(
        [
            [1.5, inf, 3.2, inf, 5.0],
            [inf, 2.0, inf, 4.1, inf],
            [2.5, inf, 1.0, inf, inf],
            [inf, inf, inf, inf, 0.8],
        ],
        dtype=np.float64,
    )
    for cost in (sparse_cost, rect_cost):
        n_f, n_k = cost.shape
        base_chain = objective.matching_costs(cost)
        totals, drop_delta, add_rho, add_sigma = objective._matching_sensitivities(cost)
        filled = len(totals) - 1
        assert len(base_chain) == filled + 1
        for m in range(filled + 1):
            assert_allclose(totals[m], base_chain[m][0], **TOL)

        # Verify drop_delta[m, r] against exact matching_costs with column r removed.
        for r in range(n_k):
            sub = np.delete(cost, r, axis=1)
            sub_chain = objective.matching_costs(sub)
            for m in range(1, filled + 1):
                exp_val = sub_chain[m][0] if m < len(sub_chain) else inf
                exp_d = exp_val - totals[m]
                if np.isinf(exp_d):
                    assert np.isinf(drop_delta[m, r])
                else:
                    assert_allclose(drop_delta[m, r], exp_d, **TOL)

        # Verify add_rho[m, f] and add_sigma[f] by appending a 0-cost column attached ONLY to founder f.
        for f in range(n_f):
            extra = np.full((n_f, 1), inf, dtype=np.float64)
            extra[f, 0] = 0.0
            aug = np.hstack([cost, extra])
            aug_chain = objective.matching_costs(aug)
            # For 1 <= m <= filled: best m-matching on aug equals min(totals[m], totals[m] + add_rho[m, f]).
            for m in range(1, filled + 1):
                pred_m = min(totals[m], totals[m] + add_rho[m, f])
                assert_allclose(pred_m, aug_chain[m][0], **TOL)
            # For m = filled + 1 (even when filled < min(F, K)!): best (filled+1)-matching on aug equals
            # totals[filled] + add_sigma[f]!
            exp_next = aug_chain[filled + 1][0] if filled + 1 < len(aug_chain) else inf
            pred_next = totals[filled] + add_sigma[f]
            if np.isinf(exp_next):
                assert np.isinf(pred_next)
            else:
                assert_allclose(pred_next, exp_next, **TOL)


def test_p4_06_selection_degenerate_empty_inputs_do_not_crash():
    """P4-06: fit.py and context_refit.py guard N == 0, L == 0, K == 0, and empty ComponentPanel cleanly."""
    assert_array_equal(fit.tied_within(np.empty(0, dtype=np.float64), 1e-6), np.empty(0, dtype=np.bool_))
    empty_p = np.empty((0, 5), dtype=np.int64)
    p_can, f_can = fit.canonical(empty_p, np.empty(0, dtype=np.float64))
    assert p_can.shape == (0, 5) and f_can.shape == (0,)

    # fit_fixed on N == 0, L == 0, K == 0
    for n, length, k in [(0, 6, 2), (4, 0, 2), (4, 6, 0)]:
        gl = np.ones((n, length, 3), dtype=np.float64) / 3.0
        obs = np.ones((n, length), dtype=np.bool_)
        iv = np.zeros(max(0, length - 1), dtype=np.float64)
        prep = PreparedBlock(gl, obs, iv, 1.0, 0.01)
        panel = np.zeros((k, length), dtype=np.int64)
        res = fit.fit_fixed(panel, None, prep, PathSearchParameters())
        assert res.panel.shape[1] == length

    # context_refit.refit_component on N == 0, L == 0, K == 0
    for n, length, k in [(0, 6, 2), (4, 0, 2), (4, 6, 0)]:
        h = np.zeros((k, length), dtype=np.int8)
        gl = np.ones((n, length, 3), dtype=np.float64) / 3.0
        obs = np.ones((n, length), dtype=np.bool_)
        starts = np.array([0], dtype=np.int64) if length > 0 else np.empty(0, dtype=np.int64)
        stops = np.array([length], dtype=np.int64) if length > 0 else np.empty(0, dtype=np.int64)
        out = context_refit.refit_component(
            h, gl, obs, starts, stops, np.empty(0, dtype=np.float64), 1.0, ContextRefitParameters(), 0.01,
            reverse=False,
        )
        assert out[0].shape == (k, length)

    # context_refit.refit_tasks on empty panels / empty ComponentPanel
    gmap = ChromosomeGeneticMap("c1", np.array([0.0, 1000.0]), np.array([0.0, 1.0]))
    empty_comp = ComponentPanel(
        index=0,
        start=0,
        stop=0,
        positions=np.empty(0, dtype=np.int64),
        released=np.empty((0, 0), dtype=np.int8),
        inference=np.empty((0, 0), dtype=np.int8),
        kept=np.empty(0, dtype=np.bool_),
        alt_probability=np.empty((0, 0), dtype=np.float64),
        support=np.empty((0, 0), dtype=np.float64),
        atomic_offsets=np.zeros(1, dtype=np.int64),
        atomic_site_starts=np.empty(0, dtype=np.int64),
        rows=np.empty((0, 0), dtype=np.int32),
    )
    tasks_out, skipped = context_refit.refit_tasks(
        (),
        (empty_comp,),
        np.empty((4, 0), dtype=np.bool_),
        np.empty(0, dtype=np.int64),
        gmap,
        SelectionParameters(),
        unknown_mass=0.01,
    )
    assert tasks_out == () and skipped == 0


def test_p4_07_mix_refit_gl_in_place_short_circuits_zero_rates(monkeypatch):
    """P4-07: _mix_refit_gl_in_place skips background_likelihoods and mix_likelihoods when both
    outlier_rate and allele_misread are zero, while still reversing homozygotes for reverse_alleles=True."""
    def boom(*_a, **_kw):
        raise AssertionError("should not be called when outlier_rate == 0 and allele_misread == 0")

    monkeypatch.setattr(sel_tasks, "background_likelihoods", boom)
    monkeypatch.setattr(sel_tasks, "mix_likelihoods", boom)

    gl_orig = np.array([[[0.7, 0.2, 0.1], [0.15, 0.5, 0.35]]], dtype=np.float64)
    law = np.full((1, 2, 2), 0.25, dtype=np.float64)

    gl_fwd = gl_orig.copy()
    sel_tasks._mix_refit_gl_in_place(gl_fwd, law, 0.0, 0.0, reverse_alleles=False)
    assert_array_equal(gl_fwd, gl_orig)

    gl_rev = gl_orig.copy()
    sel_tasks._mix_refit_gl_in_place(gl_rev, law, 0.0, 0.0, reverse_alleles=True)
    assert_array_equal(gl_rev, gl_orig[..., ::-1])


def test_p4_09_squarem_nonfinite_alpha_does_not_hang(monkeypatch):
    """P4-09: refit_frequencies guards alpha = -inf / non-finite r_norm so SQUAREM backtracking never loops forever."""
    panel = np.array([[0, 1], [1, 0]], dtype=np.int64)
    freqs = np.array([0.5, 0.5], dtype=np.float64)
    step_calls = [0]

    # Craft _frequency_step so r = first - freqs = [+0.1, -0.1] (r_norm ~ 0.1414) and
    # v = second - 2*first + freqs = [1e-320, -1e-320] (v_norm ~ 1.4e-320 > 0) -> -r_norm / v_norm == -inf!
    def fake_step(_panel, q, _ws):
        step_calls[0] += 1
        if step_calls[0] == 1:
            return np.array([0.6, 0.4], dtype=np.float64)
        # second = 2 * first - freqs + tiny perturbation -> v_norm > 0 but r_norm / v_norm overflows to +inf!
        return np.array([0.7 + 1e-320, 0.3 - 1e-320], dtype=np.float64)

    class _FakeWorkspace:
        def state(self, _panel, q, _kind):
            return {"log_likelihood": -10.0 + float(q[0])}

    monkeypatch.setattr(fit, "_frequency_step", fake_step)
    out_q, out_ll, out_val, accepted = fit.refit_frequencies(
        panel, freqs, -10.0, lambda _q, ll: ll, _FakeWorkspace(), tolerance=1e-9, backstop=2
    )
    assert np.all(np.isfinite(out_q))
    assert np.isfinite(out_ll) and np.isfinite(out_val)
    assert accepted >= 1


def test_p4_10_context_refit_has_dup_count_band_and_dynamic_round_expansion(monkeypatch):
    """P4-10: (a) context_refit passes count_band_override=BACKGROUND_COUNT_BAND on the has_dup branch;
    (b) stages/selection/tasks.py derives round names dynamically from context_levels instead of ROUNDS[:2]."""
    seen_overrides: list[float | None] = []
    orig_unmask = context_refit.cavity_zipper_unmask

    def spy_unmask(*args, **kwargs):
        seen_overrides.append(kwargs.get("count_band_override"))
        return orig_unmask(*args, **kwargs)

    monkeypatch.setattr(context_refit, "cavity_zipper_unmask", spy_unmask)
    h = np.array(
        [
            [0, 1, 0, 1, 0, 0, 1, 1],
            [0, 1, 0, 1, 1, 1, 0, 0],
            [1, 0, 1, 0, 0, 1, 0, 1],
        ],
        dtype=np.int8,
    )
    n, length = 8, 8
    gl = np.full((n, length, 3), 1.0 / 3.0, dtype=np.float64)
    obs = np.ones((n, length), dtype=np.bool_)
    starts = np.array([0, 4], dtype=np.int64)
    stops = np.array([4, 8], dtype=np.int64)
    intervals = np.array([1e-3], dtype=np.float64)
    context_refit.refit_component(
        h, gl, obs, starts, stops, intervals, 1.0, ContextRefitParameters(), 0.01, reverse=False
    )
    assert seen_overrides == [BACKGROUND_COUNT_BAND]

    src = inspect.getsource(sel_tasks)
    assert "ROUNDS[:2]" not in src
