"""v4.45.0 SWEEP-2 upstream regression & completeness tests.

Covers:
- ADV-FINAL F5 (_optimal_matching_support finite scale with +inf forbidden edges)
- ADV-FINAL F6 (_chain_loglik rho=0 guard for ell=0 and ell=inf)
- A10-B10 (exact 3-state IBD Markov lumping in relatedness/rate.py)
- A39-06 (discovery zero-GL observed cell masking + select_scores all-nonfinite guard)
- A09-09 (palindromic mirror- and translation-symmetric read-model calibration folds)
- A10-B07 (acyclic member-parent offer placement in relatedness/search.py)
- A10-B11 (even-length odd-target parity snap in select_family_sites)
- A11-07 (publish_observation 0.5/cells capped by grid[-1])
- A12-08 (_best_cycle_state canonical + swap-equivariant tie break; replacements skip parent.key)
- A37-14 (sample_quality exact alt_total==ref_total tie REF/ALT swap symmetry with reverse=False)
- Tier B (A07-13, A13-S1, A35-06, A35-11, A20-09)
- Tier D & E Table 3 dead-code retirement + 0 undeclared Numba overloads.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from support import rate_reference

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.contracts.selection import ContextProposal
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.discovery import moves
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k.workspace import FixedKWorkspace
from haplotype_reconstruction.science.discovery.marginal import PanelScore
from haplotype_reconstruction.science.discovery.panel import canonical_solution, panel_key
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters, FixedKModelParameters
from haplotype_reconstruction.science.discovery.run import BlockEvidence, discover_block, search_block
from haplotype_reconstruction.science.discovery.search import select_scores
from haplotype_reconstruction.science.evidence import read_sharing as rs
from haplotype_reconstruction.science.evidence.quality import sample_quality as sqc
from haplotype_reconstruction.science.evidence.quality import site_quality
from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters
from haplotype_reconstruction.science.evidence.read_model import calibrate as rm_cal
from haplotype_reconstruction.science.evidence.read_model import emission as rm_em
from haplotype_reconstruction.science.evidence.read_model import fit as rm_fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.relatedness import parameters as rel_params
from haplotype_reconstruction.science.relatedness import run as rel_run
from haplotype_reconstruction.science.relatedness import search as rel_search
from haplotype_reconstruction.science.selection import objective as sel_obj
from haplotype_reconstruction.science.shared import calibration as shared_cal
from haplotype_reconstruction.science.shared import observation as shared_obs
from haplotype_reconstruction.science.shared import reads as shared_reads
from haplotype_reconstruction.science.shared import yield_loss as shared_yl
from haplotype_reconstruction.stages.discovery import tasks as disc_tasks
from haplotype_reconstruction.stages.evidence import records as ev_records
from haplotype_reconstruction.stages.evidence import tasks as ev_tasks
from haplotype_reconstruction.stages.framework import TaskKey
from haplotype_reconstruction.stages.observation import records as obs_records
from haplotype_reconstruction.stages.observation import tasks as obs_tasks
from haplotype_reconstruction.stages.selection import records as sel_records
from haplotype_reconstruction.stages.selection import tasks as sel_tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import bind_payload_identity, publish
from haplotype_reconstruction.store.store import CheckpointStore

# Standard AGENTS.md §2.6 continuous comparison tolerances (above float ULP drift, below biological scale).
TOL = dict(rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------------------------
# ADV-FINAL F5 & F6
# ---------------------------------------------------------------------------------------------


def test_adv_final_f5_optimal_matching_support_finite_scale_with_inf_edges():
    """F5: +inf forbidden edges in matching cost must never poison tol to inf."""
    # 2x3 matching with unique optimum (f0->r0, f1->r1) cost=2.0 vs (f0->r1, f1->r0) cost=6.0,
    # and forbidden column r2 with +inf costs.
    cost = np.array(
        [
            [1.0, 3.0, math.inf],
            [3.0, 1.0, math.inf],
        ],
        dtype=np.float64,
    )
    opt_total, assignment = sel_obj.matching_costs(cost)[2]
    always_claimed, claimers = sel_obj._optimal_matching_support(cost, assignment, opt_total)
    assert_array_equal(always_claimed, [True, True, False])
    assert claimers == ((0,), (1,), ())

    # Tied finite optima alongside +inf forbidden edge: both optimal pairs appear, +inf excluded.
    cost_tie = np.array(
        [
            [1.0, 1.0, math.inf],
            [1.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    opt_tie, asgn_tie = sel_obj.matching_costs(cost_tie)[2]
    always_tie, claimers_tie = sel_obj._optimal_matching_support(cost_tie, asgn_tie, opt_tie)
    assert_array_equal(always_tie, [True, True, False])
    assert claimers_tie == ((0, 1), (0, 1), ())


def test_adv_final_f6_rate_chain_loglik_rho_zero_ell_edge_cases():
    """F6: the rate chain oracle guards rho == 0.0 as the shipped pair tables do, avoiding ZeroDivisionError at
    ell=0 or inf (the shipped kernel at these values: relatedness/test_450_rate_window_oracle.py)."""
    rng = np.random.default_rng(44506)
    n = 25
    em = rng.uniform(0.1, 1.0, size=(n, 4))
    pos = np.sort(rng.uniform(1e3, 1e7, size=n))
    unit = np.repeat(np.arange(5, dtype=np.int64), 5)
    for xor in (False, True):
        out_ref = np.zeros(5, dtype=np.float64)
        ll_ref = rate_reference.chain_loglik(em, pos, unit, n, 1e-8, 0.0, 10_000.0, xor, 0.01, out_ref)
        for ell in (0.0, math.inf):
            out = np.zeros(5, dtype=np.float64)
            ll = rate_reference.chain_loglik(em, pos, unit, n, 1e-8, 0.0, ell, xor, 0.01, out)
            assert math.isfinite(ll)
            assert_allclose(ll, ll_ref, **TOL)
            assert_allclose(out, out_ref, **TOL)


# ---------------------------------------------------------------------------------------------
# Tier E Table 2: A10-B10 (exact 3-state IBD Markov lumping)
# ---------------------------------------------------------------------------------------------


def test_a10_b10_three_state_ibd_lumping_exactness_mirror_and_pair_tables():
    """A10-B10: 3-state IBD lumping matches 4-state exactly when em4[:, 1] == em4[:, 2], satisfies strong
    lumpability, preserves exact mirror symmetry, and agrees with pair_tables."""
    # 1. Algebraic strong lumpability check on transition matrix: T4 @ L == L @ T3.
    L = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    for rate_c, dist in ((1e-8, 1e5), (2.5e-8, 1e7), (5e-8, 0.0)):
        f = 0.5 * (1.0 - math.exp(-4.0 * rate_c * dist))
        g = 1.0 - f
        P1 = np.array([[g, f], [f, g]])
        T4 = np.kron(P1, P1)
        gg, ff, fg = g * g, f * f, f * g
        T3 = np.array([[gg, 2.0 * fg, ff], [fg, ff + gg, fg], [ff, 2.0 * fg, gg]])
        assert_allclose(T4 @ L, L @ T3, **TOL)
        # Stationary distribution pi3 = (1/4, 1/2, 1/4)
        pi3 = np.array([0.25, 0.5, 0.25])
        assert_allclose(pi3 @ T3, pi3, **TOL)

    # 2. Exact equality between 3-state (xor=True) and 4-state (xor=False) whenever em4[:, 1] == em4[:, 2].
    rng = np.random.default_rng(44510)
    n, n_units = 48, 4
    pos = np.sort(rng.uniform(1e4, 5e7, size=n))
    pos_rev = np.ascontiguousarray(pos[-1] + pos[0] - pos[::-1])
    unit = np.repeat(np.arange(n_units, dtype=np.int64), n // n_units)
    unit_rev = np.ascontiguousarray((n_units - 1) - unit[::-1])
    e0 = rng.uniform(0.05, 1.0, size=n)
    e1 = rng.uniform(0.05, 1.0, size=n)
    e2 = rng.uniform(0.05, 1.0, size=n)
    em4 = np.ascontiguousarray(np.column_stack([e0, e1, e1, e2]), dtype=np.float64)
    em3 = np.ascontiguousarray(np.column_stack([e0, e1, e2, np.zeros(n)]), dtype=np.float64)
    em3_rev = np.ascontiguousarray(em3[::-1])

    for rho, ell in ((0.0, 20_000.0), (1e-6, 150_000.0)):
        for eps in (0.0, 0.02):
            out4 = np.zeros(n_units, dtype=np.float64)
            out3 = np.zeros(n_units, dtype=np.float64)
            out3_rev = np.zeros(n_units, dtype=np.float64)
            ll4 = rate_reference.chain_loglik(em4, pos, unit, n, 2e-8, rho, ell, False, eps, out4)
            ll3 = rate_reference.chain_loglik(em3, pos, unit, n, 2e-8, rho, ell, True, eps, out3)
            ll3_rev = rate_reference.chain_loglik(em3_rev, pos_rev, unit_rev, n, 2e-8, rho, ell, True, eps, out3_rev)
            assert_allclose(ll3, ll4, **TOL)
            assert_allclose(out3, out4, **TOL)
            assert_allclose(ll3, ll3_rev, **TOL)
            assert_allclose(out3, out3_rev[::-1], **TOL)

    # 3. The shipped pair tables (rate._pair_tables_window) are mirror-symmetric (label-free xor=True).
    n_m = 40
    pos_m = np.sort(rng.uniform(1e4, 5e7, size=n_m))
    pos_mr = np.ascontiguousarray(pos_m[-1] + pos_m[0] - pos_m[::-1])
    unit_m = np.repeat(np.arange(n_units, dtype=np.int64), n_m // n_units)
    unit_mr = np.ascontiguousarray((n_units - 1) - unit_m[::-1])
    base = np.full((n_m, 9), 1.0 / 9.0, dtype=np.float64)
    C_arr = np.ascontiguousarray(rng.uniform(0.1, 1.0, size=(2, n_m, 9)), dtype=np.float64)
    g_arr = np.ascontiguousarray(rng.uniform(0.1, 1.0, size=(2, n_m, 3)), dtype=np.float64)
    obs_arr = np.ones((2, n_m), dtype=np.bool_)
    pairs = np.array([[0, 1]], dtype=np.int64)
    rates = np.array([1e-8, 3e-8], dtype=np.float64)
    rhos = np.array([0.0, 1e-6], dtype=np.float64)
    ells = np.array([50_000.0, 200_000.0], dtype=np.float64)
    epss = np.array([0.0, 0.01], dtype=np.float64)
    ll_f, ns_f = rate_reference.production_tables(
        True, base, base, C_arr, g_arr, obs_arr, pos_m, unit_m, pairs, rates, rhos, ells, epss, 0.0, 0.0, n_units
    )
    ll_r, ns_r = rate_reference.production_tables(
        True,
        np.ascontiguousarray(base[::-1]),
        np.ascontiguousarray(base[::-1]),
        np.ascontiguousarray(C_arr[:, ::-1, :]),
        np.ascontiguousarray(g_arr[:, ::-1, :]),
        np.ascontiguousarray(obs_arr[:, ::-1]),
        pos_mr,
        unit_mr,
        pairs,
        rates,
        rhos,
        ells,
        epss,
        0.0,
        0.0,
        n_units,
    )
    assert ns_f[0] == ns_r[0] and ns_f[0] > 0
    assert_allclose(ll_f, ll_r[..., ::-1], **TOL)


# ---------------------------------------------------------------------------------------------
# Tier A Bugs: A39-06, A09-09, A10-B07, A10-B11, A11-07, A12-08, A37-14
# ---------------------------------------------------------------------------------------------


def test_a39_06_discovery_zero_gl_cell_and_select_scores_nonfinite_guard():
    """A39-06: observed zero-GL cell must be masked as unobserved (never collapsing K=2 -> K=1 with -inf/NaN);
    select_scores must reject all-nonfinite scores."""
    rows = np.array(
        [
            [0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0],
            [1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1],
        ],
        dtype=np.int64,
    )
    dosage = np.vstack([np.tile(2 * rows[0], (4, 1)), np.tile(2 * rows[1], (4, 1)), np.tile(rows[0] + rows[1], (4, 1))])
    gl = np.where(dosage[..., None] == np.arange(3), 0.998, 0.001).astype(np.float64)
    obs = np.ones(dosage.shape, dtype=np.bool_)
    # Poison one observed cell with zero GL sum!
    gl[0, 0] = [0.0, 0.0, 0.0]

    cfg = DiscoveryParameters()
    ev = BlockEvidence(
        block=0,
        site_start=0,
        positions=np.arange(12, dtype=np.int64) * 1_000,
        kept=np.ones(12, dtype=np.bool_),
        likelihoods=gl,
        observed=obs,
        sample_ids=tuple(f"s{i}" for i in range(len(gl))),
        search_alleles_reversed=False,
        cohort=np.full((len(gl), 12, 2), 0.25, dtype=np.float64),
    )
    block = discover_block(ev, cfg, outlier_rate=0.0, bin_reset=0.001)
    assert block is not None
    assert block.calls.shape[0] == 2
    assert np.all(np.isfinite(block.search.k_log_scores))
    assert not math.isnan(block.search.score_margin)
    assert block.search.score_margin > 0.0

    # All-zero-GL observed block returns None (uninformative).
    ev_empty = replace(ev, likelihoods=np.zeros_like(gl))
    assert discover_block(ev_empty, cfg, outlier_rate=0.0, bin_reset=0.001) is None

    # FixedKWorkspace direct call masks invalid observed cell cleanly.
    ws = FixedKWorkspace(gl, obs, FixedKModelParameters(), bin_reset=0.001, unknown_copy_mass=0.1)
    assert not ws.observed[0, 0]
    assert np.all(np.isfinite(ws.log_probs))
    assert_allclose(ws.log_probs[0, 0], [0.0, 0.0, 0.0], **TOL)

    # search_block direct call with zero-GL cell recovers K=2 cleanly.
    sb = search_block(gl, obs, cfg, bin_reset=0.001)
    assert sb.selected is not None and sb.selected.k == 2
    assert np.all(np.isfinite(sb.summary.k_log_scores))

    # select_scores rejects all-nonfinite PanelScore list instead of silently picking K=1 / NaN margin.
    fit1 = fk_fit.fit_starts(ws, [rows[:1]], 4)[0]
    sol1 = canonical_solution(fit1, ws)
    fit2 = fk_fit.fit_starts(ws, [rows], 4)[0]
    sol2 = canonical_solution(fit2, ws)
    bad = [
        PanelScore(
            solution=sol1,
            log_likelihood=-math.inf,
            log_k_prior=0.0,
            log_set_code=0.0,
            log_score=-math.inf,
        ),
        PanelScore(
            solution=sol2,
            log_likelihood=-math.inf,
            log_k_prior=0.0,
            log_set_code=0.0,
            log_score=-math.inf,
        ),
    ]
    with pytest.raises(ValueError, match="no finite"):
        select_scores(bad, 1e-6, lambda s: s.key, reverse=False)


def test_a09_09_read_model_fold_assignment_mirror_translation_and_balance():
    """A09-09: _fold_assignment is exact under chromosome mirroring & translation and ~50/50 balanced on all spans."""
    cfg = ReadModelParameters(fold_window_bp=1_000_000)
    rng = np.random.default_rng(44509)
    for span_mb in (1.5, 2.0, 5.0, 8.0, 20.0, 40.0):
        pos = np.sort(rng.integers(50_000, int(span_mb * 1_000_000) + 50_000, size=2_000, dtype=np.int64))
        train, stretch = rm_cal._fold_assignment(pos, cfg)
        assert train.any() and (~train).any()
        # v4.53.0 D03-22: fixed physical fold_window_bp (no span-rescaling jumps across (4k+2)*window) has exact
        # analytical training share in [3/7, 3/5] = [0.429, 0.600] across all spans >= 4*window (0.600 at 5*window).
        assert 0.38 <= float(train.mean()) <= 0.62
        # Exact translation invariance
        train_sh, stretch_sh = rm_cal._fold_assignment(pos + 7_654_321, cfg)
        assert_array_equal(train_sh, train)
        assert_array_equal(stretch_sh, stretch)
        # Exact chromosome-mirror symmetry
        mirror = int(pos[0] + pos[-1]) + 123_456 - pos[::-1]
        train_m, stretch_m = rm_cal._fold_assignment(mirror, cfg)
        assert_array_equal(train_m, train[::-1])
        max_stretch = int(stretch[~train].max())
        assert_array_equal(stretch_m[~train_m], max_stretch - stretch[~train][::-1])


def test_a10_b07_member_parent_offer_acyclic_3gen_recovery():
    """A10-B07: _offer_gain(member=True) excludes families descending from members[f] \\ {p} so placement is acyclic."""
    from haplotype_reconstruction.science.relatedness.partition import _Partition
    from tests.methods.relatedness import _builders as RB

    rng = np.random.default_rng(105)
    # 3-gen cross: (0, 1) -> {2, 3, 4}, (2, 5) -> {6, 7, 8}
    pedigree = [None, None, (0, 1), (0, 1), (0, 1), None, (2, 5), (2, 5), (2, 5)]
    _, gl, observed, p = RB.simulate(pedigree, 600, rng, error=0.02, missing=0.1)
    C, logpi, logpost = RB.terms(gl, observed, p)
    part = _Partition(C, logpi, logpost, rel_params.FamilyParameters())
    part.singletons()
    # Put 0 inside family f={0, 2, 3, 4}, and family g={6, 7, 8} with parent slot 2 (descendant of member 2 of f).
    f = part.of[2]
    part.move(0, f)
    part.move(3, f)
    part.move(4, f)
    g = part.of[6]
    part.move(7, g)
    part.move(8, g)
    part.slots[g][0] = 2
    part.ll[g] = part.score(g)
    part.touch(g)
    part.sync_estimates(part.live())
    part.sync_leave([0])
    # Offering member 0 as parent of f must exclude descendant family g (which descends from 2 in f \ {0}).
    offer = rel_search._offer_gain(part, f, 0, 0, True)
    assert offer is not None
    _gain, target = offer
    assert target != g
    part.move(0, target)
    part.slots[f][0] = 0
    assert part.acyclic_with_parent(f, 0)


def test_a10_b11_select_family_sites_even_len_odd_target_mirror_symmetry():
    """A10-B11 / v4.53.0 D03-29: select_family_sites preserves exact mirror symmetry on even len(indep)
    and odd nominal target via center-anchored cell quotas without global re-indexing."""
    gm = ChromosomeGeneticMap("c", default_rate_cm_per_mb=1.0)
    # 100 evenly spaced sites over 850 kb -> nominal target 17 (odd); center-anchored cell quotas yield 18 (even).
    pos = np.linspace(0, 850_000, 100, dtype=np.int64)
    params = rel_params.FamilyParameters(sites_per_morgan=2000.0, map_free_bp_step=1_000_000.0, coldspot_plateau_cap=4)
    fwd = rel_run.select_family_sites(np.ones(100, bool), pos, gm, 0, params)
    pos_rev = int(pos[-1]) - pos[::-1]
    rev = rel_run.select_family_sites(np.ones(100, bool), pos_rev, gm, 0, params)
    assert 16 <= len(fwd) <= 20
    assert_array_equal(fwd, 99 - rev[::-1])


def test_a11_07_publish_observation_caps_floor_by_grid_high(tmp_path):
    """A11-07: publish_observation caps 0.5 / cells by float(grid[-1]) matching science/observation/estimate.py."""
    from haplotype_reconstruction.contracts.payload import to_payload
    from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
    from haplotype_reconstruction.science.observation.estimate import rate_grid
    from haplotype_reconstruction.science.observation.parameters import ObservationParameters
    from haplotype_reconstruction.store.protocol import NumericalPolicy

    store = CheckpointStore(tmp_path)
    store.bind_layout()
    obs_p = ObservationParameters()
    grid = rate_grid(obs_p.grid_low, obs_p.grid_high, obs_p.grid_points)
    assert 0.5 > float(grid[-1])
    manifest = {
        "schema": 1,
        "contigs": ["c1"],
        "analysis_contigs": ["c1"],
        "map_identities": {"c1": "map-id"},
        "sample_ids": ["s0", "s1"],
        "parameters": {
            "evidence": to_payload(EvidenceParameters()),
            "discovery": to_payload(DiscoveryParameters()),
        },
        "ties": {"reverse": False, "keep": []},
        "numerical_policy": to_payload(NumericalPolicy.current()),
    }
    store.bind_manifest("run", manifest)
    bind_payload_identity(store.contig("c1"), "pid-1")
    fits_req = obs_records.expected(store, manifest, product="fits", contig="c1")
    assert fits_req is not None
    # Single cell -> 0.5 / 1 = 0.5 > grid_high; must be capped at float(grid[-1])!
    scores = -np.arange(1, len(grid) + 1, dtype=np.float64)
    publish(
        store.contig("c1"),
        fits_req.key,
        fits_req.identity,
        dict(
            schema=obs_records.SCHEMA,
            contig="c1",
            cells=1,
            grid_total=scores,
            # One cell contributes to the pooled fit but cannot pass the 16-cell unit floor.
            unit_cells=0,
            units=np.empty((0, len(grid)), dtype=np.float64),
            blocks=(0,),
        ),
    )
    obs_tasks.publish_observation(tmp_path)
    obs_req = obs_records.expected(store, manifest, product="observation")
    assert obs_req is not None
    from haplotype_reconstruction.store.protocol import resume

    saved_pub = resume(store.run, obs_req.key, obs_req.identity)
    assert saved_pub is not None
    saved = saved_pub.payload
    assert saved["outlier_rate_blocks"] <= float(grid[-1]) + 1e-12
    assert_allclose(saved["outlier_rate_blocks"], float(grid[-1]), **TOL)
    assert saved["two_level"]["cells"] == saved["two_level"]["units"] == 0
    assert_allclose(saved["two_level"]["rate"], float(grid[0]), **TOL)


def test_a12_08_cycle_tie_break_and_replacements_skip_parent():
    """A12-08: _best_cycle_state is row-permutation invariant & swap-equivariant; replacements skips parent.key."""
    rng = np.random.default_rng(44512)
    raw = rng.uniform(0.05, 1.0, size=(8, 6, 3))
    gl = raw / raw.sum(axis=-1, keepdims=True)
    obs = np.ones((8, 6), dtype=bool)
    p1 = np.array([[0, 0, 0, 1, 0, 1], [0, 1, 1, 0, 1, 0]], dtype=np.int64)
    p2 = np.array([[0, 0, 1, 0, 0, 1], [0, 1, 0, 1, 1, 0]], dtype=np.int64)

    def _pick(panels, reverse: bool):
        ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=0.001, reverse=reverse)
        keys = [ws.state_key(p) for p in panels]
        dummy = (
            np.zeros((8, 2), np.int64),
            np.zeros(8),
            np.zeros(8, np.int64),
            10.0,
            np.zeros(9, np.int64),
            np.zeros(0, np.int64),
            None,
        )
        for k_item in keys:
            ws.remember_assignment(k_item, dummy)
        w_key, _ = fk_fit._best_cycle_state(ws, keys)
        return ws.state_from_key(w_key)

    w_fwd = _pick([p1, p2], reverse=False)
    w_perm = _pick([p1[::-1], p2[::-1]], reverse=False)
    w_swap_rev = _pick([1 - p1, 1 - p2], reverse=True)
    assert panel_key(w_perm) == panel_key(w_fwd)
    assert panel_key(w_swap_rev) == panel_key(1 - w_fwd)

    # replacements skips parent.key (both as a start and in its returned children)
    rows3 = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1]], dtype=np.int64)
    dosage = np.vstack([np.tile(2 * rows3[0], (4, 1)), np.tile(2 * rows3[1], (4, 1)), 2 * rows3[2][None, :]])
    gl3 = np.where(dosage[..., None] == np.arange(3), 0.998, 0.001)
    ws3 = fk_fit.prepare_workspace(gl3, np.ones(dosage.shape, bool), FixedKModelParameters(), bin_reset=0.001)
    parent = canonical_solution(fk_fit.fit_starts(ws3, [rows3[:2]], 10)[0], ws3)
    birth = canonical_solution(fk_fit.fit_starts(ws3, [rows3], 10)[0], ws3)
    children, _ = moves.replacements(ws3, parent, [birth], DiscoveryParameters())
    assert all(child.key != parent.key for child in children)


def test_a37_14_sample_quality_exact_tie_swap_invariance_reverse_false():
    """A37-14: direct assess_counts(reverse=False) is swap-invariant even on alt_total==ref_total ties."""
    rng = np.random.default_rng(44514)
    n_samples, n_sites = 8, 120
    pos = np.arange(n_sites, dtype=np.int64) * 1_000 + 1
    depth = np.full((n_samples, n_sites), 20, dtype=np.int32)
    alt = rng.binomial(depth, 0.01).astype(np.int32)
    alt[0, :40] = rng.binomial(depth[0, :40], 0.14)
    # Plant exact alt_total == ref_total == 80 ties with asymmetric per-sample reads (1 carrier vs 7 zero-carriers)!
    for site in (5, 15, 25, 50, 75, 100):
        depth[:, site] = 10
        alt[:, site] = 0
        alt[0, site] = 10
        alt[1, site] = 10
        alt[2, site] = 10
        alt[3, site] = 10
        # alt_total = 40 == ref_total = 40, with samples 0..3 all-ALT and 4..7 all-REF!
    counts = np.ascontiguousarray(np.stack((depth - alt, alt), axis=-1), dtype=np.int32)
    counts_sw = np.ascontiguousarray(counts[..., ::-1], dtype=np.int32)
    params = SampleQualityParameters(minimum_samples=n_samples, artefact_regions=4)
    sh = rs.read_sharing(np.zeros((n_samples, n_sites), dtype=np.int32), pos)

    passing = np.ones(n_sites, bool)
    res_fwd = sqc.assess_counts(counts, pos, passing, 0.5, 0.01, params, read_sharing=sh, reverse=False)
    res_sw = sqc.assess_counts(counts_sw, pos, passing, 0.5, 0.01, params, read_sharing=sh, reverse=False)
    assert_array_equal(res_fwd.eligible_cells, res_sw.eligible_cells)
    assert_array_equal(res_fwd.minor_cells, res_sw.minor_cells)
    assert_array_equal(res_fwd.flagged, res_sw.flagged)
    assert_allclose(res_fwd.lrt, res_sw.lrt, **TOL)
    for entry in res_fwd.tie_events.entries:
        assert entry.inside_tie <= entry.decisions


# ---------------------------------------------------------------------------------------------
# Tier B: A07-13, A13-S1, A35-06, A35-11, A20-09
# ---------------------------------------------------------------------------------------------


def test_tier_b_wiring_a07_13_a13_s1_a35_06_a35_11_a20_09(tmp_path, monkeypatch):
    """Verify A07-13, A13-S1, A35-06, A35-11, and A20-09 contracts without changing scientific outputs."""
    # A07-13: SelectionInputs calls _chain_evidence(..., include_source=False).
    seen_kwargs: list[dict] = []

    def fake_chain_evidence(_reader, _store, _contig, **kwargs):
        seen_kwargs.append(kwargs)
        return None, None, "FOUNDER", None

    monkeypatch.setattr(sel_tasks, "_chain_evidence", fake_chain_evidence)
    monkeypatch.setattr(sel_tasks, "_chain_input", lambda _k, fn: "DISC")
    monkeypatch.setattr(sel_tasks, "task_inputs", lambda _r: (SimpleNamespace(manifest={}), SimpleNamespace()))
    from haplotype_reconstruction.stages.discovery import records as disc_records

    monkeypatch.setattr(disc_records, "result_reader", lambda *a, **kw: SimpleNamespace(identity="id"))
    assert sel_tasks.SelectionInputs("root", "c1")() == ("DISC", "FOUNDER")
    assert seen_kwargs == [{"include_source": False}]

    # A13-S1: save_refit & _refit_publish_entry strip the 3 unread diagnostic arrays on disk.
    prop = ContextProposal(
        block=0,
        covered=True,
        calls=np.zeros((2, 4), dtype=np.int8),
        posterior_alt=np.full((2, 4), 0.5, dtype=np.float64),
        support=np.ones((2, 4), dtype=np.float64),
        unknown_slots=np.zeros((2, 4), dtype=np.int8),
    )
    cfile = CheckpointFile(tmp_path / "sel.ckpt", kind="contig", name="c1")
    scope = sel_records.SelectionRecords(cfile, "c1", "l1", "id_l1", "final")
    res = (0, [prop], 0, 0, 4, 2, {})
    scope.save_refit(res)
    loaded = scope.load_refit(0)
    assert loaded is not None
    assert loaded[1][0].posterior_alt is None
    assert loaded[1][0].support is None
    assert loaded[1][0].unknown_slots is None
    _, _, entry_payload = sel_tasks._refit_publish_entry(scope, res)
    assert entry_payload["proposals"][0]["posterior_alt"] is None

    # A35-06: evidence task caps max_cores at <= 4; observation_counts scales max_cores to n_contigs.
    ev_ctx = SimpleNamespace(
        root=str(tmp_path),
        source=object(),
        resolved=SimpleNamespace(parameters=SimpleNamespace(evidence=object())),
        cores=32,
    )
    ev_task = ev_tasks.task(TaskKey("evidence", "contig", "c1"), ev_ctx)
    assert ev_task.resources.max_cores == 4

    obs_ctx = SimpleNamespace(
        root=str(tmp_path),
        resolved=object(),
        maps=GeneticMapSet(default_rate_cm_per_mb=1.0),
        ties=object(),
        manifest={"contigs": ["c1", "c2", "c3", "c4", "c5"], "analysis_contigs": ["c1", "c2", "c3", "c4", "c5"]},
        cores=32,
    )
    cnt_task = obs_tasks.task(TaskKey("observation_counts", "run", "run"), obs_ctx)
    assert cnt_task.resources.max_cores == 5
    fit_task = obs_tasks.task(TaskKey("observation_fits", "contig", "c1"), obs_ctx)
    assert fit_task.resources.max_cores == 1

    # A35-11: discovery_tasks passes return_result=False / return_results=False to skip IPC DiscoveredBlock pickling.
    ev_blocks = [
        BlockEvidence(
            block=i,
            site_start=i * 6,
            positions=np.arange(6, dtype=np.int64) * 1000 + i * 10000,
            kept=np.ones(6, bool),
            likelihoods=np.full((4, 6, 3), 1.0 / 3.0),
            observed=np.ones((4, 6), bool),
            sample_ids=("s0", "s1", "s2", "s3"),
            search_alleles_reversed=False,
        )
        for i in range(2)
    ]
    d_file = CheckpointFile(tmp_path / "disc.ckpt", kind="contig", name="c1")
    d_tasks = disc_tasks.discovery_tasks(
        "c1",
        ev_blocks,
        DiscoveryParameters(),
        file=d_file,
        identities={disc_tasks.PLAN: "p", disc_tasks.block_key(0): "b0", disc_tasks.block_key(1): "b1"},
        outlier_rate=0.0,
        bin_resets=(0.001, 0.001),
        intervals=(np.full(5, 1e-4), np.full(5, 1e-4)),
    )
    block_t = [t for t in d_tasks if t.function in (disc_tasks.execute_block, disc_tasks.execute_block_batch)]
    assert len(block_t) == 2
    assert all(t.kwargs.get("return_result") is False for t in block_t)

    # A20-09: ContextScreen fast reachability & chunked BLAS _masked_distances match exact merge codes up to K=30.
    rng = np.random.default_rng(44520)
    k_big, f_big, l_big = 30, 36, 48
    ctx_calls = rng.integers(-1, 2, size=(f_big, l_big), dtype=np.int8)
    ctx_calls[:, 0] = 0  # ensure >= 1 called site per context founder
    cand = rng.integers(0, 2, size=(k_big, l_big), dtype=np.int64)
    freq = rng.uniform(0.1, 0.9, size=l_big)
    ctx = sel_obj.ContextFounders(ctx_calls, site_frequency=freq)
    scr_big = sel_obj.ContextScreen(cand, ctx)
    dist_blas = scr_big._masked_distances(cand)
    valid = ctx_calls >= 0
    expected_dist = np.sum(valid[None, :, :] & (cand[:, None, :] != ctx_calls[None, :, :]), axis=2, dtype=np.int64)
    assert_array_equal(dist_blas, expected_dist)
    # Verify merge_batch certified descriptions equal exact solve() across randomized panels up to K=12.
    for _ in range(12):
        k_t = int(rng.integers(3, 12))
        f_t = int(rng.integers(k_t, k_t + 6))
        l_t = 24
        c_calls = rng.integers(-1, 2, size=(f_t, l_t), dtype=np.int8)
        c_calls[:, 0] = 0
        c_freq = rng.uniform(0.1, 0.9, size=l_t)
        p_t = rng.integers(0, 2, size=(k_t, l_t), dtype=np.int64)
        c_obj = sel_obj.ContextFounders(c_calls, site_frequency=c_freq)
        scr = sel_obj.ContextScreen(p_t, c_obj)
        pairs_i, pairs_j = np.triu_indices(k_t, k=1)
        new_rows = rng.integers(0, 2, size=(len(pairs_i), l_t), dtype=np.int64)
        _, certified, free, desc, lower, solve = scr.merge_batch(new_rows, pairs_i, pairs_j)
        all_idx = np.arange(len(pairs_i), dtype=np.int64)
        ex_free, ex_desc = solve(all_idx)
        assert np.all(lower <= ex_desc + 1e-9)
        if certified.any():
            assert_array_equal(free[certified], ex_free[certified])
            assert_allclose(desc[certified], ex_desc[certified], **TOL)


# ---------------------------------------------------------------------------------------------
# Tier D & E Table 3: Dead-code retirement + 0 undeclared Numba overloads
# ---------------------------------------------------------------------------------------------


def test_tier_d_dead_code_retired_and_zero_undeclared_overloads():
    """Verify every retired SWEEP-2 dead symbol is deleted and all modified modules have 0 undeclared overloads."""
    for name in (
        "offset_posteriors",
        "offset_posteriors_fast",
        "class_operators",
        "class_operators_fast",
        "compose_operators",
        "class_likelihoods",
        "class_likelihoods_sitewise",
        "_class_likelihoods_kernel",
        "_conditional_kernel",
        "_operator_kernel",
        "_stabilised_product",
        "_conditional_offsets",
        "_arrival_table",
        "_likelihood_inputs",
        "_normalise_or_uniform",
        "survivor_rows",
    ):
        assert not hasattr(shared_reads, name), f"retired reads.{name} still present"

    assert not hasattr(shared_cal, "_cal_transition_cost")
    assert not hasattr(moves, "_bin_resolving_samples_at_site")
    assert not hasattr(moves, "_bin_resolving_samples_at_site_kernel")
    assert not hasattr(fk_assign, "viterbi_12_forward_backward")
    assert not hasattr(ev_records, "load_dense")
    assert not hasattr(sel_obj, "_minimum_edges_saturate")
    assert not hasattr(shared_yl, "ordered_yield_gl")
    assert not hasattr(shared_obs, "ordered_class_likelihoods")
    assert not hasattr(site_quality, "_site_genotype_fit")
    assert not hasattr(site_quality, "_leakage_terms")
    assert not hasattr(rel_params.FamilyParameters(), "source_seed")
    assert not hasattr(rm_em, "_logsum3")

    # Exercise emission kernels (A38-K08) and check 0 undeclared overloads across all SWEEP-2 modified modules.
    d = np.array([2, 4, 6], dtype=np.int64)
    a = np.array([0, 2, 5], dtype=np.int64)
    hist = np.array([[10.0, 5.0, 8.0], [4.0, 7.0, 3.0]], dtype=np.float64)
    rm_em.sample_objective(np.array([-4.0, 0.0, 0.0, 0.0]), 0.05, hist[0], d, a, np.zeros(2), np.zeros(2))
    rm_em.sample_objective_sym(np.array([-4.0, 0.0, 0.0, 0.0]), 0.05, hist[0], d, a, np.zeros(2), np.zeros(2))
    rm_fit.fit_shared(hist, d, a, ReadModelParameters())

    watched = {
        "haplotype_reconstruction.science.relatedness.rate",
        "haplotype_reconstruction.science.evidence.read_model.emission",
        "haplotype_reconstruction.science.shared.calibration",
        "haplotype_reconstruction.science.shared.reads",
        "haplotype_reconstruction.science.shared.observation",
        "haplotype_reconstruction.science.shared.yield_loss",
        "haplotype_reconstruction.science.discovery.moves",
        "haplotype_reconstruction.science.discovery.residual_births",
        "haplotype_reconstruction.science.discovery.fixed_k.assign",
        "haplotype_reconstruction.science.discovery.fixed_k.workspace",
        "haplotype_reconstruction.science.selection.objective",
    }
    undeclared = []
    for decl in declarations():
        if decl.module not in watched:
            continue
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared:
                undeclared.append((decl.module, decl.function, sig))
    assert not undeclared, f"Undeclared compiled Numba overloads: {undeclared}"
