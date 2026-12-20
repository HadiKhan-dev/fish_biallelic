"""Non-budget B-122 tests: K=30 (S=31, P=496) and 0-cM flat-map safety across selection.

Covers fixed_k (selection GEM and discovery fixed-K workspaces), bank._race, context_refit,
and search/select_block: verifying zero NaNs, zero overflows, and zero small-K cap truncation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import selection_ls_builders as B
from haplotype_reconstruction.science.discovery.api import (
    DiscoveryParameters,
    ScoreWorkspace,
    bin_reset,
    fit_panels,
    prepare_workspace,
    score_solutions,
)
from haplotype_reconstruction.science.selection import bank, context_refit, fit, release, rounds, search
from haplotype_reconstruction.science.selection.parameters import (
    CandidateBankParameters,
    ContextRefitParameters,
    PathReleaseParameters,
    PathSearchParameters,
    SelectionParameters,
    race_keep,
    race_min_starts,
)
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.misfit import cohort_law, site_frequency
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE


def _k30_block(seed: int = 12201, *, n: int = 16, length: int = 12):
    """Build a compact K=30 (S=31, P=496) block with distinct founder rows."""
    rng = np.random.default_rng(seed)
    founders = B.distinct_rows(rng, 30, length)
    data = B.simulate_block(rng, n=n, length=length, k=30, depth=4.0, founders=founders)
    return data


@pytest.mark.method_unit("ls05")
@pytest.mark.parametrize("flat_zero_cm", [False, True], ids=["positive_cm", "zero_cm"])
def test_fixed_k_k30_and_zero_cm_no_nan_or_overflow(flat_zero_cm: bool):
    """K=30 (S=31, P=496) and 0-cM flat map stay finite, valid, and NaN-free in both fixed-K fitters."""
    data = _k30_block(seed=12202)
    founders = data["founders"]
    gl, observed = data["gl"], data["observed"]
    length = founders.shape[1]
    intervals = np.zeros(length - 1, dtype=np.float64) if flat_zero_cm else np.full(length - 1, 0.005, dtype=np.float64)

    # 1. Selection fixed-K GEM fit at K=30 (S = 31).
    prepared = B.prepared(gl, observed, intervals)
    if flat_zero_cm:
        assert_array_equal(prepared.rates, np.zeros(length - 1, dtype=np.float64))
    cfg = PathSearchParameters(update_backstop_base=4, update_backstop_per_founder=0, update_backstop_per_site=0)
    res = fit.fit_fixed(founders, None, prepared, cfg)
    assert len(res.panel) == 30
    assert math.isfinite(res.log_likelihood)
    assert math.isfinite(res.objective)
    assert np.all(np.isfinite(res.frequencies)) and np.all(res.frequencies > 0.0)
    assert_allclose(res.frequencies.sum(), 1.0, rtol=1e-9, atol=1e-10)
    assert res.allele_probability is not None and np.all(np.isfinite(res.allele_probability))
    assert np.all((res.allele_probability >= 0.0) & (res.allele_probability <= 1.0))
    assert res.occupancy is not None and np.all(np.isfinite(res.occupancy)) and np.all(res.occupancy >= 0.0)

    # 2. Discovery fixed-K workspace (used by candidate bank) at K=30 (S=31, P=496 unordered diploid states).
    dcfg = DiscoveryParameters()
    morgans = np.concatenate(([0.0], np.cumsum(intervals)))
    reset = bin_reset(morgans, dcfg)
    assert math.isfinite(reset) and reset > 0.0
    ws = prepare_workspace(
        gl,
        observed,
        dcfg.model,
        bin_reset=reset,
        intervals=intervals,
        reverse=False,
        unknown_copy_mass=0.01,
    )
    synchronized, refitted, families = fit_panels(ws, [founders], 2, with_families=True)
    solutions = (*synchronized, *refitted)
    assert len(solutions) >= 1 and len(families) == 1
    for sol in solutions:
        assert sol.k == 30
        assert math.isfinite(sol.nll)
        assert np.all((sol.assignments >= 0) & (sol.assignments < 496))


@pytest.mark.method_unit("ls19")
@pytest.mark.parametrize("flat_zero_cm", [False, True], ids=["positive_cm", "zero_cm"])
def test_bank_race_k30_and_zero_cm_no_small_k_truncation_or_nan(flat_zero_cm: bool):
    """bank._race at K=30 (S=31, P=496) and 0-cM produces finite scores and never truncates the 30 deletions."""
    data = _k30_block(seed=12203, n=12, length=12)
    founders = data["founders"]
    gl, observed = data["gl"], data["observed"]
    length = founders.shape[1]
    intervals = np.zeros(length - 1, dtype=np.float64) if flat_zero_cm else np.full(length - 1, 0.005, dtype=np.float64)
    dcfg = DiscoveryParameters()
    bcfg = CandidateBankParameters()
    assert bcfg.start_backstop(30) >= 512 + 64 * 30
    assert bcfg.score_backstop(30) >= 1024 + 128 * 30
    assert race_keep(30) == 60
    assert race_min_starts(30) == 68

    morgans = np.concatenate(([0.0], np.cumsum(intervals)))
    reset = bin_reset(morgans, dcfg)
    ws = prepare_workspace(
        gl,
        observed,
        dcfg.model,
        bin_reset=reset,
        intervals=intervals,
        reverse=False,
        unknown_copy_mass=0.01,
    )
    active = observed.any(axis=1)
    scorer = ScoreWorkspace(
        gl[active],
        observed[active],
        intervals,
        0.01,
        site_frequency=site_frequency(cohort_law(None, gl.shape[:2])),
    )
    marginal: dict[bytes, float] = {}

    def ensure_scored(sols):
        unscored = [s for s in sols if s.key not in marginal]
        if unscored:
            for s, sc in zip(unscored, score_solutions(scorer, unscored, active), strict=True):
                assert math.isfinite(sc.log_score)
                marginal[s.key] = sc.log_score

    def sel_score(entry) -> float:
        s = entry.solution
        if s.key not in marginal:
            ensure_scored([s])
        return marginal[s.key]

    # Build 70 novel starts: all 30 deletions plus 40 single-bit-perturbed 30-row starts.
    deletions = [np.delete(founders, i, axis=0) for i in range(30)]
    extra = []
    rng = np.random.default_rng(12204)
    seen = {d.astype(np.int8).tobytes() for d in deletions}
    while len(extra) < 40:
        cand = founders.copy()
        r = int(rng.integers(0, 30))
        s_idx = int(rng.integers(0, length))
        cand[r, s_idx] ^= 1
        cand = np.unique(cand, axis=0)
        key = cand.astype(np.int8).tobytes()
        if len(cand) == 30 and key not in seen:
            seen.add(key)
            extra.append(cand)

    # All 30 deletions alone are never truncated.
    kept_del = bank._race(ws, deletions, sel_score, ensure_scored=ensure_scored, keep=race_keep(30), quantum=ws.quanta.nll, reverse=False)
    assert len(kept_del) == 30

    # Racing 70 starts (> race_min_starts(30) = 68) keeps at least race_keep(30) = 60 with finite scores.
    starts70 = deletions + extra
    kept70 = bank._race(ws, starts70, sel_score, ensure_scored=ensure_scored, keep=race_keep(30), quantum=ws.quanta.nll, reverse=False)
    assert 60 <= len(kept70) <= 70
    assert all(math.isfinite(v) for v in marginal.values())


@pytest.mark.method_unit("ls28")
@pytest.mark.parametrize("flat_zero_cm", [False, True], ids=["positive_cm", "zero_cm"])
def test_context_refit_k30_and_zero_cm_no_nan_or_overflow(flat_zero_cm: bool):
    """context_refit handles K=30 (S=31) and 0-cM flat maps cleanly with zero NaNs or overflows."""
    rng = np.random.default_rng(12205)
    k, n_blk, blk_sites, n_samples = 30, 3, 6, 12
    total_sites = n_blk * blk_sites
    starts = np.arange(0, total_sites, blk_sites, dtype=np.int64)
    stops = starts + blk_sites
    intervals = np.zeros(n_blk - 1, dtype=np.float64) if flat_zero_cm else np.full(n_blk - 1, 0.005, dtype=np.float64)
    site_morgans = np.zeros(total_sites, dtype=np.float64) if flat_zero_cm else np.linspace(0.0, 0.015, total_sites)

    h = B.distinct_rows(rng, k, total_sites).astype(np.int8)
    data = B.simulate_block(rng, n=n_samples, length=total_sites, k=k, depth=4.0, founders=h.astype(np.int64))
    gl, obs = data["gl"], data["observed"]
    cohort = np.broadcast_to([0.25, 0.25], (n_samples, total_sites, 2)).copy()

    est_bytes = context_refit.refit_task_bytes(n_samples, total_sites, n_blk, k)
    assert est_bytes > 0 and math.isfinite(est_bytes)

    cfg = ContextRefitParameters()
    task = context_refit.ContextRefitTask(
        index=0,
        members=tuple(range(n_blk)),
        h=h,
        columns=np.arange(total_sites, dtype=np.int64),
        starts=starts,
        stops=stops,
        intervals_morgans=intervals,
        rate=COPYING_RATE,
        config=cfg,
        unknown_mass=0.01,
        census_key=None,
        template=h.copy(),
        block_ids=tuple(range(n_blk)),
        carriers=np.ones(k, dtype=np.float64),
        site_morgans=site_morgans,
    )
    outputs = context_refit.refit_component(
        task.h,
        gl,
        obs,
        starts,
        stops,
        intervals,
        COPYING_RATE,
        cfg,
        0.01,
        cohort=cohort,
        reverse=False,
        site_morgans=site_morgans,
    )
    result, probabilities, supporters, slots, report, released = outputs
    assert result.shape == (k, total_sites)
    assert np.all(np.isin(result, (-1, 0, 1)))
    assert np.all(np.isfinite(probabilities)) and np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    assert np.all(np.isfinite(supporters)) and np.all(supporters >= 0.0)
    # Posterior means are fractional, allowing roundoff at the two-copy limit.
    assert np.all((slots >= 0) & (slots <= 2 + 1e-10))
    assert released.shape == (k, total_sites) and released.dtype == np.bool_

    _, proposals, *_ = context_refit.finish_component(task, outputs, obs)
    assert len(proposals) == n_blk
    for prop in proposals:
        assert np.all(np.isin(prop.calls, (-1, 0, 1)))
        assert prop.posterior_alt is not None and np.all(np.isfinite(prop.posterior_alt))
        assert prop.support is not None and np.all(np.isfinite(prop.support))


@pytest.mark.method_unit("ls08", "ls09", "ls14")
def test_search_k30_and_zero_cm_proposals_bounds_and_select_block():
    """Search proposals/merge_bounds/double_removal_merges at K=30 and full select_block on 0-cM flat maps."""
    # 1. K=30 proposals, merge bounds, double-removal merges, and bounded search_panel on 0-cM flat map.
    data30 = _k30_block(seed=12206, n=12, length=12)
    founders30 = data30["founders"]
    gl30, obs30 = data30["gl"], data30["observed"]
    intervals30 = np.zeros(founders30.shape[1] - 1, dtype=np.float64)
    prepared30 = B.prepared(gl30, obs30, intervals30)
    fit_cfg30 = PathSearchParameters(
        round_backstop_base=1,
        round_backstop_per_founder=0,
        update_backstop_base=2,
        update_backstop_per_founder=0,
        update_backstop_per_site=0,
    )
    fit30 = fit.fit_fixed(founders30, None, prepared30, fit_cfg30)
    assert len(fit30.panel) == 30

    props = list(search.proposals(fit30, founders30, reverse=False))
    drops = {origin: (p, q) for kind, p, q, origin in props if kind == "drop"}
    merges = [(p, q, origin) for kind, p, q, origin in props if kind == "merge"]
    # All 30 drops and all C(30, 2) = 435 merges are generated (no small-K cap truncation).
    assert len(drops) == 30
    assert len(merges) == 30 * 29 // 2

    bounds, passes = search.merge_bounds(fit30.panel, drops, merges, prepared30)
    assert len(bounds) == len(merges) and passes == 30
    assert all(math.isfinite(b) for b in bounds)

    reps = search.double_removal_merges(fit30.panel, merges, bounds, fit_cfg30.decision_tolerance, reverse=False)
    assert 0 < len(reps) <= 2 * 30
    assert all(0 <= idx < len(merges) for idx in reps)

    outcome30 = search.search_panel(founders30, founders30, prepared30, fit_cfg30, reverse=False)
    assert math.isfinite(outcome30.selection_objective)
    assert math.isfinite(outcome30.fit.log_likelihood)
    assert np.all(np.isfinite(outcome30.fit.frequencies))
    rel30 = release.release(outcome30.fit, prepared30, PathReleaseParameters())
    assert np.all(np.isfinite(rel30.probability))
    assert np.all(np.isfinite(rel30.supporters))

    # 2. Full converged select_block on a 0-cM flat map (with REF/ALT swap equivariance check).
    rng = np.random.default_rng(12207)
    data_small = B.simulate_block(rng, n=16, length=12, k=3, depth=4.0)
    gl_s, obs_s, f_s = data_small["gl"], data_small["observed"], data_small["founders"]
    task_zero = rounds.BlockTask(
        index=0,
        block=0,
        site_start=0,
        positions=np.arange(12, dtype=np.int64) * 500 + 1,
        kept=np.ones(12, dtype=bool),
        columns=np.arange(12, dtype=np.int64),
        intervals=np.zeros(11, dtype=np.float64),
        latent=f_s,
        proposals=(),
        founders=None,
        incumbent=None,
        incumbent_release=None,
        memo=None,
        keep_memo=True,
    )
    settings = (SelectionParameters(), DiscoveryParameters(), COPYING_RATE, 0.01)
    sel_fwd = rounds.select_block(task_zero, gl_s, obs_s, settings, reverse=False)
    assert math.isfinite(sel_fwd.summary.selection_objective)
    assert np.all(np.isin(sel_fwd.panel.calls, (-1, 0, 1)))
    assert np.all(np.isfinite(sel_fwd.panel.alt_probability))
    assert np.all((sel_fwd.panel.alt_probability >= 0.0) & (sel_fwd.panel.alt_probability <= 1.0))

    sel_rev = rounds.select_task(
        task_zero,
        gl_s,
        obs_s,
        settings,
        cohort=None,
        outlier_rate=0.0,
        reverse=False,
        search_alleles_reversed=True,
    )
    # Complementing inside select_task reverses canonical row order; the row sets match identically.
    assert_array_equal(
        np.sort(sel_rev.panel.calls.view(f"S{sel_rev.panel.calls.shape[1]}").ravel()),
        np.sort(sel_fwd.panel.calls.view(f"S{sel_fwd.panel.calls.shape[1]}").ravel()),
    )
    assert_allclose(sel_rev.summary.selection_objective, sel_fwd.summary.selection_objective, rtol=1e-9, atol=1e-10)
    # Complementing inputs directly yields complemented calls.
    sel_comp = rounds.select_block(
        rounds.BlockTask(**{**task_zero.__dict__, "latent": 1 - f_s}),
        np.ascontiguousarray(gl_s[..., ::-1]),
        obs_s,
        settings,
        reverse=False,
    )
    assert_array_equal(
        np.sort(complement_calls(sel_comp.panel.calls).view(f"S{sel_comp.panel.calls.shape[1]}").ravel()),
        np.sort(sel_fwd.panel.calls.view(f"S{sel_fwd.panel.calls.shape[1]}").ravel()),
    )
