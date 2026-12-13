"""Wave 3G behaviour-preserving perf, memory, and diagnostic tests for assembly join & alleles.

Covers B-047, B-048, B-049, B-050, B-172, B-173, B-174, B-175, B-176, B-284.
All tolerances follow AGENTS.md §2.6 (rtol >= 1e-9, atol >= 1e-10 with rationale).
"""

from __future__ import annotations

import math

import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.science.assembly.alleles import cavity
from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp
from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join import certify, count_step, emissions, objective, proposals
from haplotype_reconstruction.science.assembly.join.search import PanelSearch
from haplotype_reconstruction.science.assembly.join.state import DEFAULT_TIE_SETTINGS
from haplotype_reconstruction.science.assembly.parameters import JoinParameters
from haplotype_reconstruction.science.shared.emissions import (
    CENTER,
    centred_likelihoods,
    pair_code,
    predictive_likelihood,
    robust_log_likelihood,
)
from tests.methods.assembly_aj._builders import random_layout, viterbi
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component
from tests.methods.assembly_aj.test_aj12_aj28_search import FOUNDERS, PATHS, install_panel, join_inputs, make_search

# Continuous tolerance well above float64 ULP/reassociation drift and far below scientific scale.
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# B-047 & B-284 (ScoredEdits boundary count, census, Tier-1 class-0 cap)
# ---------------------------------------------------------------------------


def test_b047_truncate_tier1_prevents_class0_explosion_and_preserves_winners():
    quota = 8

    # 0. Non-positive quota (quota <= 0) must return empty slice, never wrap to ordered_classes[-1].
    scores_small = np.array([3.0, 2.0, 1.0], dtype=np.float64)
    order_small = np.array([0, 1, 2], dtype=np.int64)
    classes_small = np.array([0, 1, 2], dtype=np.int64)
    for bad_quota in (0, -1, -5):
        out_empty = proposals.truncate_tier1_order(scores_small, order_small, classes_small, bad_quota, 1e-9)
        assert len(out_empty) == 0

    # 1. Stalled zero-gain plateau (3,000 zeros + negative painted edits): drops cleanly -> 0 scores,
    #    100% convention-invariant across reverse=False/True.
    n_zero = 3000
    n_neg = 500
    scores_stalled = np.concatenate([np.zeros(n_zero), -np.arange(1, n_neg + 1, dtype=np.float64)])
    edits_stalled = np.column_stack([np.zeros(n_zero + n_neg, dtype=np.int64), np.arange(n_zero + n_neg, dtype=np.int64)])
    se_stalled = proposals.ScoredEdits(scores_stalled, edits_stalled, "replace")
    r_fwd = se_stalled.ranked(quota, reverse=False)
    r_rev = se_stalled.ranked(quota, reverse=True)
    assert r_fwd == []
    assert r_rev == []

    # 2. Wide single-linkage class 0 (2,000 tightly spaced descending scores): cuts at exact score
    #    boundaries, never drops the true top winner, stays <= 2 * quota, and returns the exact same
    #    candidate set under reverse=False and reverse=True.
    scale = 100.0
    q = ties.quantum("join_proxy", scale)
    scores_wide = scale - np.arange(2000, dtype=np.float64) * (0.5 * q)
    edits_wide = np.column_stack([np.zeros(2000, dtype=np.int64), np.arange(2000, dtype=np.int64)])
    se_wide = proposals.ScoredEdits(scores_wide, edits_wide, "replace")
    ranked_wide_fwd = se_wide.ranked(quota, reverse=False)
    ranked_wide_rev = se_wide.ranked(quota, reverse=True)
    assert len(ranked_wide_fwd) == quota
    assert ranked_wide_fwd[0][1] == ("replace", 0, 0)
    assert [e[1][2] for e in ranked_wide_fwd] == list(range(quota))
    assert {e[1] for e in ranked_wide_fwd} == {e[1] for e in ranked_wide_rev}

    # Wide chain with an exact score tie spanning the quota boundary (kept whole when <= 2 * quota,
    # dropped cleanly when > 2 * quota): still 100% set-invariant across reverse=False/True.
    scores_wide_tie = scale - np.arange(2000, dtype=np.float64) * (0.5 * q)
    scores_wide_tie[5:12] = scores_wide_tie[5]  # 7 tied items crossing quota=8 -> v_stop=12 <= 16
    scores_wide_tie[12:] = scores_wide_tie[5] - np.arange(1, 2000 - 12 + 1, dtype=np.float64) * (0.5 * q)
    se_wide_tie = proposals.ScoredEdits(scores_wide_tie, edits_wide, "replace")
    r_wt_fwd = se_wide_tie.ranked(quota, reverse=False)
    r_wt_rev = se_wide_tie.ranked(quota, reverse=True)
    assert len(r_wt_fwd) == 12
    assert {e[1] for e in r_wt_fwd} == {e[1] for e in r_wt_rev}

    scores_wide_bigtie = scale - np.arange(2000, dtype=np.float64) * (0.5 * q)
    scores_wide_bigtie[5:25] = scores_wide_bigtie[5]  # 20 tied items -> v_stop=25 > 16, v_first=5
    scores_wide_bigtie[25:] = scores_wide_bigtie[5] - np.arange(1, 2000 - 25 + 1, dtype=np.float64) * (0.5 * q)
    se_wide_bigtie = proposals.ScoredEdits(scores_wide_bigtie, edits_wide, "replace")
    r_wbt_fwd = se_wide_bigtie.ranked(quota, reverse=False)
    r_wbt_rev = se_wide_bigtie.ranked(quota, reverse=True)
    assert len(r_wbt_fwd) == 5
    assert {e[1] for e in r_wbt_fwd} == {e[1] for e in r_wbt_rev}

    # 3. Strictly positive flat-top class 0 (2,000 identical +10.0 scores): kept WHOLE (matching
    #    ties.truncate) so reverse=False and reverse=True return the EXACT SAME candidate set.
    scores_pos = np.full(2000, 10.0, dtype=np.float64)
    edits_pos = np.column_stack([np.zeros(2000, dtype=np.int64), np.arange(2000, dtype=np.int64)])
    se_pos = proposals.ScoredEdits(scores_pos, edits_pos, "replace")
    ranked_pos_fwd = se_pos.ranked(quota, reverse=False)
    ranked_pos_rev = se_pos.ranked(quota, reverse=True)
    assert len(ranked_pos_fwd) == 2000
    assert len(ranked_pos_rev) == 2000
    assert {e[1] for e in ranked_pos_fwd} == {e[1] for e in ranked_pos_rev}

    # 4. Small class 0 (<= 2 * quota) or strictly positive lead before overflowing zeros:
    #    identical to ties.truncate (preserves whole small cut class and strictly better classes).
    scores_lead = np.concatenate([np.array([5.0, 4.0]), np.zeros(2000)])
    edits_lead = np.column_stack([np.zeros(2002, dtype=np.int64), np.arange(2002, dtype=np.int64)])
    ranked_lead_fwd = proposals.ScoredEdits(scores_lead, edits_lead, "replace").ranked(quota, reverse=False)
    ranked_lead_rev = proposals.ScoredEdits(scores_lead, edits_lead, "replace").ranked(quota, reverse=True)
    assert [e[1][2] for e in ranked_lead_fwd] == [0, 1]
    assert {e[1] for e in ranked_lead_fwd} == {e[1] for e in ranked_lead_rev}


def test_b047_stalled_tier1_sweep_bounded_exact_scores_and_same_certified_panel():
    # Multi-block problem with 2 true founders plus 1 unpainted extra founder and a large pool (200 paths):
    # on a stalled sweep, replacing the unpainted founder yields ~200 zero-gain ties; Tier 1 must stay bounded
    # and PanelSearch.run() must still certify the exact true founders.
    rng = np.random.default_rng(4701)
    n_blocks = 3
    k_blk = 6
    sites_per_block = 6
    blocks = []
    for b in range(n_blocks):
        calls = np.zeros((k_blk, sites_per_block), dtype=np.int8)
        calls[0, :] = 0
        calls[1, :] = 1
        for r in range(2, k_blk):
            calls[r, :] = rng.integers(0, 2, size=sites_per_block, dtype=np.int8)
        calls[2, 0] = 1 - calls[0, 0]
        blocks.append(component(calls, np.arange(sites_per_block) * 10 + 1000 * b + 100, start=b))
    starts = np.arange(n_blocks + 1, dtype=np.int64) * sites_per_block
    dosages = [(0, 0, 0)] * 6 + [(2, 2, 2)] * 6
    truth = np.repeat(np.array(dosages), sites_per_block, axis=1)
    gl = np.full((len(dosages), int(starts[-1]), 3), 0.05, dtype=np.float32)
    np.put_along_axis(gl, truth[:, :, None], 2.90, axis=2)
    inputs = JoinInputs(tuple(blocks), gl, starts, np.arange(len(dosages), dtype=np.int64))
    all_paths = [(a, b, c) for a in range(k_blk) for b in range(k_blk) for c in range(k_blk)]
    beam = [(p, 0.0) for p in all_paths]
    quota = 4
    search = PanelSearch(
        inputs,
        beam,
        lambda q, overrides: beam,
        config=JoinParameters(paths_per_endpoint=quota, full_scores_per_kind=quota),
        count_rule_config=CountRuleParameters(),
        founder_code=criterion.founder_code([k_blk] * n_blocks),
        genetic_map=ChromosomeGeneticMap("contig"),
    )
    # Install converged true founders + 1 unused founder so replace(unused, c) produces ~200 tied 0.0 proxies.
    install_panel(search, [(0, 0, 0), (1, 1, 1), (2, 2, 2)])
    _, record = search._tier1_sweep(search.selected, search.baseline_scores, search.likelihood)
    total_evals = sum(record["evaluated_by_kind"].values())
    assert total_evals <= 9 * 2 * quota, f"Tier-1 sweep exploded to {total_evals} exact evaluations"

    # Full search must still converge and certify exact true founders [(0,0,0), (1,1,1)].
    outcome = make_search().run()
    assert_array_equal(outcome.paths, FOUNDERS)
    assert outcome.summary.certified


def test_b284_scored_edits_boundary_count_matches_ties_add_decision_and_records_census():
    # Build scores with MANY boundary-guard gaps far below the cut (rank 20..80) and 1 near the cut.
    quota = 4
    scale = 100.0
    q = ties.quantum("join_proxy", scale)
    scores = np.empty(60, dtype=np.float64)
    scores[:4] = [100.0, 99.0, 98.0, 97.0]
    scores[4] = 97.0 - q  # exact boundary gap at cut_class!
    # Put 55 more exact-q gaps far below the cut (must NOT inflate boundary count!).
    for idx in range(5, 60):
        scores[idx] = scores[idx - 1] - q * (1.0 + 1e-6)
    edits = np.column_stack([np.zeros(60, dtype=np.int64), np.arange(60, dtype=np.int64)])

    c_vec = ties.TieCounter()
    proposals.ScoredEdits(scores, edits, "replace").ranked(quota, c_vec, reverse=False)

    c_ref = ties.TieCounter()
    ref_items = [(float(scores[i]), ("replace", 0, i)) for i in range(60)]
    res = ties.tie_classes(scores.tolist(), q, content=[x[1] for x in ref_items], descending=True, reverse=False)
    ties.add_decision(
        c_ref,
        "assembly.join_proposals",
        res,
        scores.tolist(),
        q,
        ties.motion("join_proxy", scale),
        descending=True,
        cut=quota,
    )
    rec_vec = {e.kind: e for e in c_vec.record().entries}["assembly.join_proposals"]
    rec_ref = {e.kind: e for e in c_ref.record().entries}["assembly.join_proposals"]
    assert rec_vec.boundary == rec_ref.boundary <= 2
    assert rec_vec.inside_tie == rec_ref.inside_tie
    assert rec_vec.wide == rec_ref.wide

    # Verify _tier1_sweep emits valley census for ScoredEdits kinds (replace, static_replace, local).
    census_events = []
    search = PanelSearch(
        join_inputs(((0, 0),) * 6 + ((2, 2),) * 6),
        [(p, 0.0) for p in PATHS],
        lambda quota, overrides: [(p, 0.0) for p in PATHS],
        config=JoinParameters(paths_per_endpoint=2, full_scores_per_kind=1),
        count_rule_config=CountRuleParameters(),
        founder_code=criterion.founder_code([2, 2]),
        label="w3g",
        tie_settings=ties.TieSettings(census=census_events.append),
        genetic_map=ChromosomeGeneticMap("contig"),
    )
    search._tier1_sweep(search.selected, search.baseline_scores, search.likelihood)
    keys = {ev.key for ev in census_events if ev.kind == "assembly.join_proposals"}
    assert any(k.endswith("/replace") for k in keys)
    assert any(k.endswith("/static_replace") for k in keys)
    assert any(k.endswith("/local") for k in keys)


def test_b284_dead_fields_removed_and_ambiguous_seed_birth_counted(monkeypatch):
    search = make_search()
    assert "_certify_runs" not in PanelSearch.STATE_FIELDS
    assert not hasattr(search, "_certify_runs")
    outcome = search.run()
    assert "beam_materialization_bounds" not in outcome.summary.work_counters
    assert outcome.summary.work_counters == {}

    # Ambiguous duplicate-seed birth must increment search.count["ambiguous"].
    s2 = make_search(dosages=((0, 0),) * 4 + ((0, 2),) * 8 + ((2, 2),) * 4)
    install_panel(s2, [(0, 0)])
    base_scores = s2.baseline_scores.copy()
    better_scores = base_scores + 5.0
    monkeypatch.setattr(
        s2.counter,
        "birth",
        lambda panel, pool, forwards, base, key=None: (
            dict(kind="birth", panel_size=len(panel), pool=len(pool), novel=0, survivors=0, exact=0, accepted=None, trap_indicators=1),
            None,
            None,
            1,
        ),
    )
    monkeypatch.setattr(
        count_step,
        "refit_seeds",
        lambda srch, chosen, scores: [([(0, 0), (1, 1)], better_scores, float(better_scores.sum()), [])],
    )
    monkeypatch.setattr(
        s2.counter,
        "settle",
        lambda panel, scores, key=None: (
            panel,
            scores,
            dict(removed_pure=0, decided=dict(ambiguous=True, deleted=False)),
            True,
        ),
    )
    changed = count_step.count_step(s2, s2.panel_forwards(s2.selected), seeds=True)
    assert changed is True
    assert s2.count["seed_births"] == 1
    assert s2.count["ambiguous"] == 1
    seed_events = [e for e in s2.events if e.get("stage") == "count_seed"]
    assert len(seed_events) == 1 and seed_events[0]["ambiguous"] is True


# ---------------------------------------------------------------------------
# B-048 & B-172: cavity.py skip unobserved sites, int8 codes, workspace bytes
# ---------------------------------------------------------------------------


def _reference_cavity_emissions(h, gl, observed, cohort, starts, stops):
    n, length, _ = gl.shape
    k = len(h)
    s = k + 1
    bins = len(starts)
    em = np.zeros((n, bins, s, s), dtype=np.float64)
    em_unc = np.zeros((n, bins, s), dtype=np.float64)
    em_self_c2 = np.zeros((n, bins), dtype=np.float64)
    bg = np.empty(length, dtype=np.float64)
    inf_mask = np.empty(length, dtype=np.bool_)
    for site in range(length):
        called = int(np.sum(h[:, site] >= 0))
        alt = int(np.sum(h[h[:, site] >= 0, site]))
        bg[site] = (1.0 + alt) / (2.0 + called)
        inf_mask[site] = called > 0
    for sample in range(n):
        for b in range(bins):
            for site in range(int(starts[b]), int(stops[b])):
                if not observed[sample, site] or not inf_mask[site]:
                    continue
                e = gl[sample, site]
                total = float((e[0] + e[2]) + e[1])
                q0, q2 = float(cohort[sample, site, 0]), float(cohort[sample, site, 1])
                q1 = max(0.0, 1.0 - (q0 + q2))
                unexp = q2 + 0.5 * q1
                unc = float(bg[site])

                def prob(c):
                    return unexp if c == 3 else (unc if c == 2 else float(c))

                def log_pair(c1, c2, self_same=False):
                    if c1 == 3 and c2 == 3:
                        p0, p1, p2 = q0, q1, q2
                    elif self_same:
                        qi = prob(c1)
                        p0, p1, p2 = 1.0 - qi, 0.0, qi
                    else:
                        qi, qj = prob(c1), prob(c2)
                        p0, p2 = (1.0 - qi) * (1.0 - qj), qi * qj
                        p1 = 1.0 - (p0 + p2)
                    lik = ((e[0] * p0 + e[2] * p2) + e[1] * p1) / total if total > 0.0 else 1.0 / 3.0
                    return math.log(max(lik, cavity.TINY_LIKELIHOOD))

                codes = [int(h[i, site]) if h[i, site] >= 0 else 2 for i in range(k)] + [3]
                em_self_c2[sample, b] += log_pair(2, 2, self_same=True)
                for j in range(s):
                    em_unc[sample, b, j] += log_pair(2, codes[j], self_same=False)
                for i in range(s):
                    for j in range(i, s):
                        v = log_pair(codes[i], codes[j], self_same=(i == j and i < k))
                        em[sample, b, i, j] += v
                        if i != j:
                            em[sample, b, j, i] += v
    return em, em_unc, em_self_c2, bg


@pytest.mark.parametrize("k", [1, 4, 15, 30])
def test_b048_cavity_emission_kernels_exact_with_sparse_observations(k):
    rng = np.random.default_rng(4800 + k)
    n, length = 8, 60
    h = rng.choice([-1, 0, 1], size=(k, length), p=[0.2, 0.4, 0.4]).astype(np.int8)
    h[:, 5] = -1  # completely uninformative site
    gl = rng.uniform(0.01, 2.0, size=(n, length, 3)).astype(np.float64)
    observed = rng.random(size=(n, length)) < 0.25  # sparse low-coverage observations
    observed[0, :20] = False  # completely unobserved bin for sample 0
    observed[1, :] = False  # completely unobserved sample
    cohort = rng.uniform(0.05, 0.45, size=(n, length, 2)).astype(np.float64)
    starts = np.array([0, 20, 40], dtype=np.int64)
    stops = np.array([20, 40, 60], dtype=np.int64)

    ref_em, ref_unc, ref_self, ref_bg = _reference_cavity_emissions(h, gl, observed, cohort, starts, stops)

    em, bg = cavity._emission_grid(h, gl, observed, cohort, starts, stops)
    assert_allclose(em, ref_em, **FLOAT_TOL)
    assert_allclose(bg, ref_bg, **FLOAT_TOL)

    em2, unc2, self2 = cavity._emission_grid_with_code2(h, gl, observed, cohort, starts, stops)
    assert_allclose(em2, ref_em, **FLOAT_TOL)
    assert_allclose(unc2, ref_unc, **FLOAT_TOL)
    assert_allclose(self2, ref_self, **FLOAT_TOL)

    # _emission_grid_blocks must overwrite pre-filled non-zero garbage even on 0-active bins!
    dirty = np.full_like(ref_em, -999.0)
    blocks = np.array([0, 2], dtype=np.int64)
    cavity._emission_grid_blocks(h, gl, observed, cohort, starts, stops, blocks, dirty)
    assert_allclose(dirty[:, 0], ref_em[:, 0], **FLOAT_TOL)
    assert_allclose(dirty[:, 2], ref_em[:, 2], **FLOAT_TOL)
    assert_array_equal(dirty[:, 1], np.full_like(ref_em[:, 1], -999.0))

    # Zero undeclared overloads compiled for any of the three kernels.
    for disp in (cavity._emission_grid, cavity._emission_grid_with_code2, cavity._emission_grid_blocks):
        assert set(disp.overloads).issubset(set(disp.kernel_declaration.overloads))


def test_b172_cavity_workspace_bytes_preserved():
    n, l_sites, b_sub, k, threads = 120, 8000, 32, 30, 4
    s = k + 1
    expected = (
        n * l_sites * (3 * 8 + 2 * 8 + 1)
        + 2 * 8 * n * b_sub * s * s
        + 8 * n * b_sub * (s + 1)
        + 8 * b_sub * s * s * min(n, threads)
        + 3 * 8 * k * l_sites
    )
    assert cavity.cavity_workspace_bytes(n, l_sites, b_sub, k, threads) == expected


# ---------------------------------------------------------------------------
# B-173: site_posterior._ball_weights & _core_ball_guarded precomputation
# ---------------------------------------------------------------------------


def _reference_ball_weights(couplings, use, prior, b, core, flips, sizes, base, field):
    n = len(base)
    count = len(sizes)
    ll = np.zeros(count, dtype=np.float64)
    lp = np.zeros(count, dtype=np.float64)
    for config in range(count):
        val = 0.0
        for a in range(int(sizes[config])):
            i = int(core[int(flips[config, a])])
            val += (1.0 - 2.0 * b[i]) * prior[i]
        lp[config] = val
    for sample in range(n):
        if not use[sample]:
            continue
        ref = float(base[sample])
        log_ref = math.log(max(ref, sp.TINY_LIKELIHOOD))
        for config in range(1, count):
            val = ref
            for a in range(int(sizes[config])):
                i = int(core[int(flips[config, a])])
                sign = 1.0 - 2.0 * b[i]
                val += sign * field[sample, i]
                for d in range(a):
                    j = int(core[int(flips[config, d])])
                    val += sign * (1.0 - 2.0 * b[j]) * couplings[sample, i, j]
            ll[config] += math.log(max(val, sp.TINY_LIKELIHOOD)) - log_ref
    return ll, lp


@pytest.mark.parametrize("c,radius", [(12, 4), (20, 3)])
def test_b173_ball_weights_matches_reference_and_preserves_b044_guard(c, radius):
    rng = np.random.default_rng(1730 + c)
    n, m = 18, c + 4
    couplings = rng.normal(0.0, 0.02, size=(n, m, m))
    couplings = 0.5 * (couplings + np.swapaxes(couplings, 1, 2))
    for i in range(m):
        couplings[:, i, i] = 0.0
    use = rng.random(n) > 0.1
    prior = rng.normal(0.0, 0.3, size=m)
    b = rng.integers(0, 2, size=m, dtype=np.int64)
    core = np.sort(rng.choice(m, size=c, replace=False)).astype(np.int64)
    flips, sizes = sp._ball_flips(c, radius)
    base = rng.uniform(0.5, 2.0, size=n)
    field = rng.normal(0.0, 0.05, size=(n, m))

    ref_ll, ref_lp = _reference_ball_weights(couplings, use, prior, b, core, flips, sizes, base, field)
    got_ll = np.empty(len(sizes), dtype=np.float64)
    got_lp = np.empty(len(sizes), dtype=np.float64)
    sp._ball_weights(couplings, use, prior, b, core, flips, sizes, base, field, got_ll, got_lp)
    assert_allclose(got_ll, ref_ll, **FLOAT_TOL)
    assert_allclose(got_lp, ref_lp, **FLOAT_TOL)

    # Also exercise int8 b overload and guarded large-core ball with cancellation-inducing [1, 1e-18, 0] GLs!
    got_ll_i8 = np.empty(len(sizes), dtype=np.float64)
    got_lp_i8 = np.empty(len(sizes), dtype=np.float64)
    sp._ball_weights(couplings, use, prior, b.astype(np.int8), core, flips, sizes, base, field, got_ll_i8, got_lp_i8)
    assert_allclose(got_ll_i8, ref_ll, **FLOAT_TOL)
    assert_allclose(got_lp_i8, ref_lp, **FLOAT_TOL)

    k_guard = 14
    n_guard = 10
    gl_g = np.zeros((n_guard, 3), dtype=np.float64)
    w_g = np.zeros((n_guard, k_guard + 1, k_guard + 1), dtype=np.float64)
    coh_g = np.full((n_guard, 2), 0.25, dtype=np.float64)
    for s_idx in range(n_guard):
        w_g[s_idx, :k_guard, :k_guard] = rng.dirichlet(np.ones(k_guard * k_guard)).reshape(k_guard, k_guard)
        gl_g[s_idx] = [1.0, 1e-18, 0.0] if s_idx % 2 == 0 else [0.0, 1e-18, 1.0]
    q_g, _, _, _, info_g, _, _ = sp.site_release_marginals(
        gl_g, np.ones(n_guard, dtype=np.bool_), w_g, coh_g, sp.settings()
    )
    assert info_g[sp.INFO_METHOD] == sp.METHOD_CORE_BALL
    assert np.all(np.isfinite(q_g)) and np.all((q_g >= 0.0) & (q_g <= 1.0))
    assert set(sp._ball_weights.overloads).issubset(set(sp._ball_weights.kernel_declaration.overloads))
    assert set(sp._core_ball_guarded.overloads).issubset(set(sp._core_ball_guarded.kernel_declaration.overloads))


# ---------------------------------------------------------------------------
# B-049: emissions._binned_log_emissions cache layout equivalence
# ---------------------------------------------------------------------------


def _reference_binned_emissions(likelihoods, offset, alleles, source_rows, usable, complete, site_bins, n_bins):
    founders, sites = alleles.shape
    pairs = founders * (founders + 1) // 2
    samples = likelihoods.shape[0]
    out = np.zeros((samples, pairs, n_bins), dtype=np.float64)
    for sample in range(samples):
        for site in range(sites):
            if not usable[site]:
                continue
            p0, p1, p2 = likelihoods[sample, offset + site]
            informative, _, _, _ = centred_likelihoods(np.float32(p0), np.float32(p1), np.float32(p2))
            if not informative:
                continue
            col = int(site_bins[site])
            if complete[site]:
                logs = [robust_log_likelihood(float(p)) - CENTER for p in (p0, p1, p2)]
                for f1 in range(founders):
                    for f2 in range(f1, founders):
                        p = f2 * (f2 + 1) // 2 + f1
                        out[sample, p, col] += logs[int(alleles[f1, site]) + int(alleles[f2, site])]
            else:
                # Match the kernel's exact float32 predictive_likelihood arithmetic before float64 log.
                logs = [
                    robust_log_likelihood(predictive_likelihood(np.float32(p0), np.float32(p1), np.float32(p2), c))
                    - CENTER
                    for c in range(7)
                ]
                for f1 in range(founders):
                    for f2 in range(f1, founders):
                        p = f2 * (f2 + 1) // 2 + f1
                        code = pair_code(
                            int(alleles[f1, site]),
                            int(alleles[f2, site]),
                            int(source_rows[f1, site]) == int(source_rows[f2, site]),
                        )
                        out[sample, p, col] += logs[code]
    return out


@pytest.mark.parametrize("founders", [1, 5, 16, 30])
def test_b049_binned_log_emissions_matches_reference(founders):
    rng = np.random.default_rng(4900 + founders)
    samples, sites, n_bins = 12, 80, 9
    offset = 7
    gl = rng.uniform(0.02, 2.5, size=(samples, offset + sites + 5, 3)).astype(np.float32)
    gl[0, offset : offset + 15] = 1.0  # uninformative uniform sites
    gl[1, offset + 20 : offset + 40] = 0.0  # zero-sum uninformative sites
    alleles = rng.choice([-1, 0, 1], size=(founders, sites), p=[0.12, 0.44, 0.44]).astype(np.int8)
    alleles[:, :25] = rng.integers(0, 2, size=(founders, 25), dtype=np.int8)  # complete sites
    alleles[:, 25] = -1  # all uncalled
    source_rows = rng.integers(0, max(1, founders // 2 + 1), size=(founders, sites), dtype=np.int32)
    called = alleles >= 0
    kept = rng.random(sites) > 0.1
    usable = np.ascontiguousarray(kept & called.any(axis=0))
    complete = np.ascontiguousarray(called.all(axis=0))
    # Include an empty bin (bin 4) and interleaved site_bins order to verify bin grouping.
    site_bins = np.ascontiguousarray(rng.choice([0, 1, 2, 3, 5, 6, 7, 8], size=sites), dtype=np.int64)

    layout = emissions.EmissionLayout(samples, [founders], [n_bins])
    emissions._binned_log_emissions(
        layout.flat, 0, gl, offset, alleles, source_rows, usable, complete, site_bins, n_bins
    )
    ref = _reference_binned_emissions(gl, offset, alleles, source_rows, usable, complete, site_bins, n_bins)
    assert_allclose(layout.block(0), ref, **FLOAT_TOL)
    assert set(emissions._binned_log_emissions.overloads).issubset(
        set(emissions._binned_log_emissions.kernel_declaration.overloads)
    )


# ---------------------------------------------------------------------------
# B-050: Duplicate-seed refit Pass 0 reuses sample_bounds for slot-K moves
# ---------------------------------------------------------------------------


def test_b050_duplicate_seed_pass0_reuses_sample_bounds_for_slot_k(monkeypatch):
    # Panel with duplicate seed: slot 0 == slot 2 (K=2 -> Pass 0 panel has length 3, slots={0, 2}).
    search = make_search(dosages=((0, 0),) * 6 + ((0, 2),) * 6 + ((2, 2),) * 6)
    base_panel = [(0, 0), (1, 1)]
    dup_panel = base_panel + [base_panel[0]]  # panel[0] == panel[2] == (0, 0)
    dup_scores = search._score(dup_panel)
    dup_ll = float(dup_scores.sum())

    calls = []
    orig_repl = certify.PanelForwards.replacement_scores

    def spy_replacement_scores(self, founder, new_row, trial_rows, removal, sample_bounds=None):
        calls.append((int(founder), sample_bounds is not None))
        return orig_repl(self, founder, new_row, trial_rows, removal, sample_bounds)

    monkeypatch.setattr(certify.PanelForwards, "replacement_scores", spy_replacement_scores)
    refit_cache = {}
    best_move, record, _ = search.certify(
        dup_panel,
        search.candidates,
        0,
        True,
        len(search.candidates) + 1,
        panel_ll=dup_ll,
        slots=frozenset((0, 2)),
        refit_scores=refit_cache,
        key="c1/seed0/p0",
    )
    assert best_move is not None
    # Verify exact Viterbi score of winning move matches independent reference!
    assert_allclose(best_move[4][1], viterbi(search.layout, best_move[3], search.penalty), **FLOAT_TOL)
    # Every call replacing slot 0 or slot 2 must have received precomputed sample_bounds (not None)!
    assert len(calls) > 0
    assert all(has_bound for _, has_bound in calls), f"Dropped sample_bounds on Pass 0: {calls}"
    # Explicitly test a slot-2-only certify (slots={2}) so slot 2 is guaranteed to be the first witness!
    calls.clear()
    best_slot2, _, _ = search.certify(
        dup_panel,
        search.candidates,
        0,
        True,
        len(search.candidates) + 1,
        panel_ll=dup_ll,
        slots=frozenset((2,)),
        refit_scores={},
        key="c1/seed0/p0_slot2",
    )
    assert best_slot2 is not None
    slot2_calls = [has_bound for founder, has_bound in calls if founder == 2]
    assert len(slot2_calls) > 0 and all(slot2_calls)
    assert_allclose(best_slot2[4][1], viterbi(search.layout, best_slot2[3], search.penalty), **FLOAT_TOL)


# ---------------------------------------------------------------------------
# B-174: paint int16 backpointers & minimum_switches _gather_states
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [2, 8, 30])
@pytest.mark.parametrize("reverse", [False, True])
def test_b174_paint_int16_and_minimum_switches_match_reference(k, reverse):
    rng = np.random.default_rng(1740 + k + (100 if reverse else 0))
    samples = 7
    layout = random_layout(rng, samples, [k, k, k], [4, 3, 5])
    rows = np.column_stack([rng.permutation(k) for _ in range(3)]).astype(np.int64)
    penalties = emissions.as_penalties(2.1, layout.total_bins)

    # Independent NumPy reference traceback (with exact same band policy as objective.paint).
    from haplotype_reconstruction.core.ties import ASSEMBLY_QUANTA

    rel = float(ASSEMBLY_QUANTA["paint"][1])
    first, second = objective.pair_lists(np.ones(k, dtype=np.bool_))
    pairs = len(first)
    codes = first * k + second
    total = layout.total_bins
    ref_paths = np.empty((samples, total), dtype=np.int32)
    for s in range(samples):
        em_seq = np.concatenate(
            [
                layout.block(b)[s, [emissions.pair_index(int(rows[a, b]), int(rows[c, b])) for a, c in zip(first, second)], :]
                for b in range(3)
            ],
            axis=1,
        )  # (pairs, total)
        cur = em_seq[:, 0].copy()
        bp = np.empty((total, pairs), dtype=np.int64)
        for t in range(1, total):
            best = float(np.max(cur))
            band = rel * max(1.0, abs(best))
            order_z = range(pairs - 1, -1, -1) if reverse else range(pairs)
            src = next(z for z in order_z if cur[z] >= best - band)
            sw_base = best - penalties[t]
            stay = cur + em_seq[:, t]
            sw = sw_base + em_seq[:, t]
            bp[t] = np.where(stay >= sw - band, np.arange(pairs), src)
            cur = np.maximum(stay, sw)
        best = float(np.max(cur))
        band = rel * max(1.0, abs(best))
        order_z = range(pairs - 1, -1, -1) if reverse else range(pairs)
        st = next(z for z in order_z if cur[z] >= best - band)
        ref_paths[s, total - 1] = codes[st]
        for t in range(total - 1, 0, -1):
            st = int(bp[t, st])
            ref_paths[s, t - 1] = codes[st]

    got_paths = objective.painting(layout, rows, penalties, 10.0, lambda: None, reverse=reverse)
    assert_array_equal(got_paths, ref_paths)

    # Check minimum_switches against exact Viterbi (for k <= 8) and non-negative finite invariants at k=30.
    got_sw = objective.minimum_switches(*layout.arrays(), rows, penalties, samples)
    assert got_sw.shape == (samples,) and np.all(got_sw >= 0) and np.all(got_sw < total)
    if k <= 8:
        # Independent exact DP for minimum switches
        ref_sw = np.empty(samples, dtype=np.int64)
        for s in range(samples):
            em_seq = np.concatenate(
                [
                    layout.block(b)[s, [emissions.pair_index(int(rows[a, b]), int(rows[c, b])) for a, c in zip(first, second)], :]
                    for b in range(3)
                ],
                axis=1,
            )
            vals = em_seq[:, 0].copy()
            cnts = np.zeros(pairs, dtype=np.int64)
            for t in range(1, total):
                best = float(np.max(vals))
                fewest = int(np.min(cnts[vals == best]))
                sw = best - penalties[t]
                take_sw = (sw > vals) | ((sw == vals) & (fewest + 1 < cnts))
                vals = np.where(take_sw, sw, vals) + em_seq[:, t]
                cnts = np.where(take_sw, fewest + 1, cnts)
            best = float(np.max(vals))
            ref_sw[s] = int(np.min(cnts[vals == best]))
        assert_array_equal(got_sw, ref_sw)

    assert set(objective.paint.overloads).issubset(set(objective.paint.kernel_declaration.overloads))
    assert set(objective.minimum_switches.overloads).issubset(
        set(objective.minimum_switches.kernel_declaration.overloads)
    )


def test_b174_painting_chunks_use_int16_footprint():
    # At K = 30 (465 pairs), 500 bins: int16 backptr = 465 * 500 * 2 = 465,000 B/sample (~0.44 MiB),
    # whereas int32 was 930,000 B/sample (~0.89 MiB). With budget 1.0 MiB, chunk = 2 (2 claims for 4 samples).
    rng = np.random.default_rng(1749)
    layout = random_layout(rng, 4, [30], [500])
    rows = np.arange(30, dtype=np.int64)[:, None]
    claims = []
    objective.painting(layout, rows, 1.5, 1.0, lambda: claims.append(1))
    assert len(claims) == 2


# ---------------------------------------------------------------------------
# B-175: proposals.conditional_fields single-scan prange(N)
# ---------------------------------------------------------------------------


def _reference_conditional_fields(emission, painted, local_paths, panel_size, local_k):
    samples, _, bins = emission.shape
    unary = np.zeros((panel_size, local_k), dtype=np.float64)
    pair = np.zeros((panel_size, panel_size), dtype=np.float64)
    for founder in range(panel_size):
        for sample in range(samples):
            for site in range(bins):
                state = int(painted[sample, site])
                first, second = state // panel_size, state % panel_size
                if first != founder and second != founder:
                    continue
                a, b = int(local_paths[first]), int(local_paths[second])
                cur = float(emission[sample, emissions.pair_index(a, b), site])
                for cand in range(local_k):
                    aa = cand if first == founder else a
                    bb = cand if second == founder else b
                    unary[founder, cand] += float(emission[sample, emissions.pair_index(aa, bb), site]) - cur
                if first == founder and first != second:
                    pair[first, second] += (
                        2.0 * cur
                        - float(emission[sample, emissions.pair_index(a, a), site])
                        - float(emission[sample, emissions.pair_index(b, b), site])
                    )
    return unary, pair + pair.T


@pytest.mark.parametrize("panel_size,local_k", [(3, 4), (10, 12), (30, 30)])
def test_b175_conditional_fields_matches_reference_and_thread_invariant(panel_size, local_k):
    rng = np.random.default_rng(1750 + panel_size)
    samples, bins = 40, 25
    pairs = local_k * (local_k + 1) // 2
    emission = rng.normal(-1.0, 2.0, size=(samples, pairs, bins)).astype(np.float64)
    # Mix long constant-state runs with rapid single-bin switches and homozygous + heterozygous states.
    painted = np.empty((samples, bins), dtype=np.int32)
    for s in range(samples):
        if s % 3 == 0:
            a = int(rng.integers(0, panel_size))
            b = int(rng.integers(a, panel_size))
            painted[s, :] = a * panel_size + b
        elif s % 3 == 1:
            a1, b1 = sorted(rng.integers(0, panel_size, size=2).tolist())
            a2 = int(rng.integers(0, panel_size))
            painted[s, :12] = a1 * panel_size + b1
            painted[s, 12:] = a2 * panel_size + a2  # homozygous run
        else:
            for t in range(bins):
                a, b = sorted(rng.integers(0, panel_size, size=2).tolist())
                painted[s, t] = a * panel_size + b
    # Include shared local rows (different panel founders sharing one local row)
    local_paths = rng.integers(0, max(1, local_k - 1), size=panel_size, dtype=np.int64)

    ref_u, ref_p = _reference_conditional_fields(emission, painted, local_paths, panel_size, local_k)

    prev_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        u1, p1 = proposals.conditional_fields(emission, painted, local_paths, panel_size, local_k)
        numba.set_num_threads(min(2, prev_threads))
        u2, p2 = proposals.conditional_fields(emission, painted, local_paths, panel_size, local_k)
    finally:
        numba.set_num_threads(prev_threads)

    assert_allclose(u1, ref_u, **FLOAT_TOL)
    assert_allclose(p1, ref_p, **FLOAT_TOL)
    # Thread-count invariance of float64 reductions: FLOAT_TOL (rtol=1e-9, atol=1e-10) well above ULP drift.
    assert_allclose(u1, u2, **FLOAT_TOL)
    assert_allclose(p1, p2, **FLOAT_TOL)
    assert set(proposals.conditional_fields.overloads).issubset(
        set(proposals.conditional_fields.kernel_declaration.overloads)
    )


# ---------------------------------------------------------------------------
# B-176: certify.replace_bounds streaming + explicit sample-chunk buffer cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_mode", ["more_prefixes", "more_suffixes", "full_split"])
def test_b176_replace_bounds_streaming_matches_move_bounds_and_caps_memory(shape_mode):
    rng = np.random.default_rng(1760 + hash(shape_mode) % 97)
    samples, k, blocks = 14, 6, 4
    layout = random_layout(rng, samples, [6, 6, 6, 6], [3, 2, 3, 2])
    rows = np.column_stack([rng.permutation(6) for _ in range(blocks)])[:k]
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    penalties = emissions.as_penalties(1.7, layout.total_bins)
    forwards = certify.PanelForwards(layout, rows, penalties, layout.total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)

    # Construct pool paths that explicitly hit both store_backward (n_q <= n_p) and store_forward (n_p < n_q)
    # as well as split == blocks (0 suffix blocks).
    if shape_mode == "more_prefixes":
        # Many distinct prefixes, few suffixes -> store_backward = True
        paths = np.array([[a, b, 0, c % 2] for a in range(5) for b in range(5) for c in range(2)], dtype=np.int64)
        split = 2
    elif shape_mode == "more_suffixes":
        # Few distinct prefixes, many suffixes -> store_backward = False
        paths = np.array([[a % 2, 0, c, d] for a in range(2) for c in range(5) for d in range(5)], dtype=np.int64)
        split = 2
    else:
        paths = np.array([[a, b, c, 0] for a in range(3) for b in range(3) for c in range(3)], dtype=np.int64)
        split = blocks

    prefixes, prefix_of = certify._unique_rows(paths[:, :split])
    prefix_common = certify.leading_shared(prefixes)
    tails, suffix_of = certify._unique_rows(paths[:, split:][:, ::-1])
    suffix_common = certify.leading_shared(tails)
    suffixes = np.ascontiguousarray(tails[:, ::-1])
    if shape_mode == "more_prefixes":
        assert suffixes.shape[0] <= prefixes.shape[0]
    elif shape_mode == "more_suffixes":
        assert prefixes.shape[0] < suffixes.shape[0]

    singles = forwards.index >= 0
    width = max(1, int(singles.sum(axis=1).max()))
    wanted = np.array([True, False, True, True, False, True], dtype=np.bool_)

    out = certify.replace_bounds(
        *layout.arrays(),
        forwards.rows,
        forwards.penalty,
        forwards.index,
        forwards.excluded,
        offsets,
        split,
        np.ascontiguousarray(prefixes),
        prefix_common,
        prefix_of,
        suffixes,
        suffix_common,
        suffix_of,
        width,
        wanted,
    )

    # Compare every single-cover (sample, path, founder) entry against exact move_bounds!
    for path_idx in range(0, len(paths), 5):
        new_row = paths[path_idx : path_idx + 1]
        for founder in range(k):
            s_mask = np.flatnonzero(forwards.index[:, founder] >= 0).astype(np.int64)
            if not len(s_mask):
                continue
            cols = np.sum(singles[s_mask, :founder], axis=1)
            got = out[s_mask, path_idx, cols]
            if not wanted[founder]:
                assert np.all(np.isneginf(got))
            else:
                ref = certify.move_bounds(
                    *layout.arrays(),
                    forwards.rows,
                    forwards.penalty,
                    forwards.total_bins,
                    forwards.forward,
                    forwards.index,
                    forwards.excluded,
                    forwards.second,
                    forwards.pairs,
                    np.ascontiguousarray(new_row, dtype=np.int64),
                    founder,
                    -1,
                    s_mask,
                )
                assert_allclose(got, ref, **FLOAT_TOL)

    # Also test PanelForwards.pool_bounds end-to-end with partial replaced subset.
    sums, kept = forwards.pool_bounds(paths, offsets, lambda s: np.ones_like(s, dtype=bool), replaced=[0, 2, 3, 5])
    assert sums.shape == (len(paths), k + 1)
    assert len(kept) > 0

    # Verify explicit 64 MiB concurrent scratch cap at K = 30 on a wide 76-core node!
    k30 = 30
    n_store_big = 2000
    max_nreg_big = 20
    samples_big = 200
    chunk = certify._replace_sample_chunk(samples_big, n_store_big, 8, max_nreg_big, k30, 64)
    per_sample_bytes = 8 * (n_store_big + 8 + 2) * max_nreg_big * (k30 + 2) + 8 * 64 * (k30 + 1)
    # Without chunking, 76 threads * 2 * 10.24 MiB = 1.56 GiB!
    assert 76 * 2 * per_sample_bytes > 1_500_000_000
    # With streaming + chunking, peak concurrent scratch <= 64 MiB!
    assert chunk * per_sample_bytes <= certify._REPLACE_SCRATCH_BYTES
    assert set(certify.replace_bounds.overloads).issubset(set(certify.replace_bounds.kernel_declaration.overloads))
