"""Regression tests for v4.45.0 discovery bug fixes, hdbscan retirement, RLE speedups, and publish batching."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from pathlib import Path

import _discovery_builders as B
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse.csgraph import minimum_spanning_tree

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.discovery import (
    _cliques,
    landmarks,
    moves,
    panel,
    release,
    residual_births,
    shadows,
)
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k import update as fk_update
from haplotype_reconstruction.science.discovery.parameters import (
    DiscoveryParameters,
    FixedKModelParameters,
    ReleaseRuleParameters,
    ResidualBirthParameters,
    SearchParameters,
)
from haplotype_reconstruction.science.discovery.run import search_block
from haplotype_reconstruction.science.discovery.search import SearchState, _search
from haplotype_reconstruction.stages.discovery import records as disc_records
from haplotype_reconstruction.stages.discovery import tasks as disc_tasks
from haplotype_reconstruction.store.container import CheckpointFile

# Generous float comparison tolerance (AGENTS.md §2.6): well above ULP / reduction-order drift
# and well below any biologically or statistically meaningful difference in NLL or probability.
_FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# 1. hdbscan retirement (Prim's MST) & A12-01 (min_cluster_size <= 1)
# ---------------------------------------------------------------------------
def test_prim_mst_matches_scipy_mutual_reachability_mst_and_edge_cases():
    rng = np.random.default_rng(44501)
    for n, min_samples in ((12, 1), (18, 3), (25, 5)):
        pts = rng.normal(size=(n, 4))
        dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(dist, 0.0)
        if min_samples == 1:
            core = np.full(n, -np.inf, dtype=np.float64)
            mreach = dist.copy()
        else:
            core = np.partition(dist, min_samples - 1, axis=1)[:, min_samples - 1]
            mreach = np.maximum(dist, np.maximum(core[:, None], core[None, :]))
            np.fill_diagonal(mreach, 0.0)

        left, right, got_w = residual_births._prim_mst(
            np.ascontiguousarray(dist, dtype=np.float64),
            np.ascontiguousarray(core, dtype=np.float64),
        )
        assert left.shape == (n - 1,) and right.shape == (n - 1,) and got_w.shape == (n - 1,)
        # SciPy csgraph treats 0.0 as missing edge, so shift strictly positive by +1.0 for comparison.
        ref_mst = minimum_spanning_tree(mreach + 1.0)
        ref_weights = np.sort(ref_mst.data - 1.0)
        got_weights = np.sort(got_w)
        assert_allclose(got_weights, ref_weights, **_FLOAT_TOL)

    # Disconnected components (inf weights) must still produce a finite spanning forest + inf bridges.
    d_inf = np.full((6, 6), np.inf, dtype=np.float64)
    np.fill_diagonal(d_inf, 0.0)
    d_inf[:3, :3] = np.where(np.eye(3, dtype=bool), 0.0, 0.1)
    d_inf[3:, 3:] = np.where(np.eye(3, dtype=bool), 0.0, 0.2)
    labels = residual_births.exact_density_labels(d_inf, min_cluster_size=2, min_samples=2, allow_single_cluster=False)
    assert len(set(labels.tolist()) - {-1}) == 2
    assert len(set(labels[:3].tolist())) == 1 and len(set(labels[3:].tolist())) == 1
    assert labels[0] != labels[3]

    # Empty, singleton, and all-identical distance matrices.
    assert_array_equal(residual_births.exact_density_labels(np.zeros((0, 0)), 2, 1, False), np.empty(0, dtype=np.int64))
    assert_array_equal(residual_births.exact_density_labels(np.zeros((1, 1)), 2, 1, False), np.array([-1]))
    ident_labels = residual_births.exact_density_labels(np.zeros((5, 5)), 2, 2, True)
    assert_array_equal(ident_labels, np.zeros(5, dtype=np.int64))


def test_a12_01_min_cluster_size_le_1_rejected_cleanly():
    dist = np.array([[0.0, 0.2, 0.8], [0.2, 0.0, 0.7], [0.8, 0.7, 0.0]], dtype=np.float64)
    for bad in (1, 0, -3):
        with pytest.raises(ValueError, match="min_cluster_size"):
            residual_births.level_density_cluster(dist, bad, 1, False)
        with pytest.raises(ValueError, match="min_cluster_size"):
            residual_births.exact_density_labels(dist, bad, 1, False)
        with pytest.raises(ValueError, match="seed_min_cluster_size"):
            SearchParameters(seed_min_cluster_size=bad)


def test_zero_hdbscan_references_in_science_discovery():
    disc_dir = Path(residual_births.__file__).resolve().parent
    hits = []
    for path in disc_dir.rglob("*.py"):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "hdbscan" in line:
                hits.append(f"{path.name}:{lineno}: {line.strip()}")
    assert hits == [], f"Unexpected hdbscan references remain: {hits}"


# ---------------------------------------------------------------------------
# 2. A11-02 (expansion_backstop flags), A11-03 (_cliques), A11-04 (shadows),
#    A11-05 (_Archive.science), A11-09 (agreement landmark backstop), A11-11 (0 warnings)
# ---------------------------------------------------------------------------
def test_a11_02_expansion_backstop_marks_incomplete_and_uncertified():
    sim = B.simulate_block(44502, n=20, length=24, k=3, depth=5.0)
    base = DiscoveryParameters()
    cfg = replace(base, search=replace(base.search, expansion_backstop_base=1, expansion_backstop_per_founder=0))
    searched = _search(sim.likelihoods, sim.observed, cfg, bin_reset=B.BIN_RESET)
    summary = searched.summary
    assert summary.stop_reason == "expansion_backstop"
    assert summary.certified is False
    assert summary.search_incomplete is True
    assert "expansion_ranked_truncation" in summary.limits
    assert any(o["cause"] == "expansion_ranked_truncation" and o["kind"] == "backstop" for o in summary.omissions)


def test_a11_03_edge_clique_cover_handles_singletons_self_loops_and_external_edges():
    # n = 0 and n = 1 must never emit bogus cliques.
    v0, c0, e0 = _cliques.edge_clique_cover([], {}, [])
    assert v0 == () and c0.shape[0] == 0 and e0 == 0
    v1, c1, e1 = _cliques.edge_clique_cover([0], {0: []}, [b"\x00"])
    assert v1 == (0,) and c1.shape[0] == 0 and e1 == 0
    # Self-loops and external neighbors (not in vertices) must not inflate edge counts or emit bogus cliques.
    v1e, c1e, e1e = _cliques.edge_clique_cover([0], {0: [0, 5]}, [b"\x00"])
    assert v1e == (0,) and c1e.shape[0] == 0 and e1e == 0
    # Valid 3-clique plus self-loop and external neighbor 99 -> covers exactly 3 undirected edges in 1 clique.
    adj = {0: [0, 1, 2, 99], 1: [0, 2, 1], 2: [0, 1, 99]}
    keys = [b"\x00", b"\x01", b"\x02"]
    verts, cliques, edges = _cliques.edge_clique_cover([0, 1, 2], adj, keys)
    assert verts == (0, 1, 2) and edges == 3 and cliques.shape[0] == 1
    assert int(cliques[0, 0]) == 0b111

    # _unique_lifted compacts rows in-place and matches np.unique(..., axis=0) exactly.
    rng = np.random.default_rng(44503)
    rows = rng.integers(0, 1 << 20, size=(40, 3), dtype=np.uint64)
    rows = np.ascontiguousarray(np.vstack([rows, rows[:15]]))
    ref = np.unique(rows, axis=0)
    count, _sizes, _hist = _cliques._unique_lifted(rows, 192, 128)
    got = rows[:count]
    assert count == len(ref)
    assert {r.tobytes() for r in got} == {r.tobytes() for r in ref}


def test_a11_04_shadow_drop_does_not_drop_zero_observed_diff_cells():
    n, length, k = 6, 8, 2
    hap = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 1]], dtype=np.int64)
    # Every carrier of founder 1 is unobserved at sites 6 and 7 (the only differing sites!).
    obs = np.ones((n, length), dtype=np.bool_)
    obs[3:, 6:] = False
    gl = np.full((n, length, 3), 0.01, dtype=np.float64)
    for s in range(n):
        for l in range(length):
            gl[s, l, 0] = 0.98
    ll = np.where(obs[:, :, None], np.log(gl), 0.0)
    active = np.ones(n, dtype=np.bool_)
    asg = np.array([[0, 0], [0, 0], [0, 0], [1, 1], [1, 1], [1, 1]], dtype=np.int64)

    # Whole-block path: 0 observed differing cells -> MUST NOT drop founder 1.
    assert shadows.shadow_drop_candidates(hap, asg, active, ll, obs) == ()
    # Binned RLE path: same 0 observed differing cells -> MUST NOT drop founder 1.
    rle = panel.whole_block_bin_assignments(k, length, asg)
    assert shadows.shadow_drop_candidates(hap, asg, active, ll, obs, bin_assignments=rle) == ()


def test_a11_05_archive_recomputes_science_key_on_nll_replacement():
    obs = np.ones((4, 4), dtype=np.bool_)
    obs[2:, 3] = False
    ws = fk_fit.prepare_workspace(np.full((4, 4, 3), 1.0 / 3.0), obs, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    h = np.array([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=np.int64)
    # First solution: founder 1 only carried by samples 2,3 (unobserved at site 3 -> site 3 unknown).
    s1 = panel.FixedKSolution(
        haplotypes=h,
        assignments=np.array([[0, 0], [0, 0], [1, 1], [1, 1]], dtype=np.int64),
        per_sample_cost=np.full(4, 2.5),
        unknown_slots=np.zeros(4, dtype=np.int64),
        iterations=1,
        nll=10.0,
        fixed_point=True,
        key=panel.panel_key(h),
        quanta=ws.quanta,
    )
    # Better solution for same key: founder 1 carried by sample 0 (observed at site 3 -> site 3 known!).
    s2 = panel.FixedKSolution(
        haplotypes=h,
        assignments=np.array([[1, 1], [0, 0], [0, 0], [0, 0]], dtype=np.int64),
        per_sample_cost=np.full(4, 1.0),
        unknown_slots=np.zeros(4, dtype=np.int64),
        iterations=1,
        nll=4.0,
        fixed_point=True,
        key=panel.panel_key(h),
        quanta=ws.quanta,
    )
    state = SearchState(np.full((4, 4, 3), 1.0 / 3.0), obs, DiscoveryParameters(), bin_reset=B.BIN_RESET)
    state.archive.add([s1])
    k1 = state.archive.science[s1.key]
    state.archive.add([s2])
    k2 = state.archive.science[s2.key]
    assert k1 != k2


def test_a11_09_agreement_landmark_backstop_nonempty_and_swap_equivariant():
    # 12 symmetric rows (6 pairs of 0/1 complements) with identical distance to uniform prototype, budget=4.
    rng = np.random.default_rng(44509)
    half = rng.dirichlet([0.5, 0.5, 0.5], size=(6, 10))
    rows = np.concatenate([half, half[:, :, ::-1]], axis=0)
    omissions_fwd: list[dict] = []
    omissions_swp: list[dict] = []
    ls_fwd = landmarks.select(rows, budget=4, kind="agreement", omissions=omissions_fwd)
    ls_swp = landmarks.select(rows[:, :, ::-1].copy(), budget=4, kind="agreement", omissions=omissions_swp)
    assert len(ls_fwd.anchors) >= 2
    assert len(ls_fwd.anchors) == len(ls_swp.anchors)
    # Selected anchor sets must be exact 0/1-swap images of each other!
    fwd_set = {ls_fwd.rows[a].tobytes() for a in ls_fwd.anchors}
    swp_set = {ls_swp.rows[a][:, ::-1].copy().tobytes() for a in ls_swp.anchors}
    assert fwd_set == swp_set


def test_a11_11_all_missing_and_empty_blocks_emit_zero_warnings():
    for n, length in ((6, 12), (6, 0)):
        gl = np.full((n, length, 3), 1.0 / 3.0, dtype=np.float64)
        obs = np.zeros((n, length), dtype=np.bool_)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            res = search_block(gl, obs, DiscoveryParameters(), bin_reset=B.BIN_RESET)
        assert res.selected is None and res.summary.unresolved
        assert res.summary.stop_reason == "no_incumbent_search_limited"
        assert caught == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"


# ---------------------------------------------------------------------------
# 3. A12-02 (fixed_point certification), A12-03 (0/1 swap at exact defaults),
#    A12-04 (soft_candidates overflow), A12-05 (release bin_assignments + tie_mask)
# ---------------------------------------------------------------------------
def test_a12_02_unsorted_fixed_point_and_deduplicate_preserve_certification():
    # Construct 3 founders with strictly distinct usages (6, 4, 2 samples) so no usage tie occurs,
    # and start with row 0 = [0,0,0,...] (smallest!) whose samples actually carry [1,0,0,...] (largest!)
    # so the converged H-step fixed point has UNSORTED rows!
    founders = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
        ],
        dtype=np.int64,
    )
    gl = np.full((12, 8, 3), 0.005, dtype=np.float64)
    for idx, f in enumerate([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]):
        for l in range(8):
            gl[idx, l, 2 * founders[f, l]] = 0.99
    obs = np.ones((12, 8), dtype=np.bool_)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    start = founders.copy()
    start[0, 0] = 0  # now row 0 < row 1 < row 2, so start is sorted; H-step flips row 0 site 0 -> 1!
    (fam,) = fk_fit.fit_families(ws, [start], max_iterations=20)
    fit_res = fam[0]
    assert not np.array_equal(panel.lexicographic_row_order(fit_res[0]), np.arange(3))
    sol = panel.canonical_solution(fit_res, ws)
    assert sol.fixed_point is True
    assert ws.certifies_fixed_point(sol.haplotypes) is True

    # deduplicate must prefer fixed_point=True over fixed_point=False on NLL ties regardless of input order.
    unfp = replace(sol, fixed_point=False)
    (kept_a,) = panel.deduplicate((unfp, sol), reverse=False)
    (kept_b,) = panel.deduplicate((sol, unfp), reverse=False)
    assert kept_a.fixed_point is True and kept_b.fixed_point is True


def test_a12_03_exact_default_threshold_01_swap_symmetry():
    # 1) _residual_records at exact default residual_call_probability = 0.80 (1 - 0.80 = 0.19999999999999996 < 0.2!)
    h = np.array([[0, 0]], dtype=np.int64)
    gl = np.array([[[0.2, 0.8, 1e-300], [0.8, 0.2, 1e-300]]], dtype=np.float64)
    obs = np.ones((1, 2), dtype=np.bool_)
    resp = np.ones((1, 1), dtype=np.float64)
    pi = np.array([0], dtype=np.int64)
    pj = np.array([0], dtype=np.int64)
    _, _, _, _, calls_fwd, _, _, _ = residual_births._residual_records(
        resp, pi, pj, 1, gl, obs, h, 0.80, 0.0, 0.0, 0.0
    )
    _, _, _, _, calls_swp, _, _, _ = residual_births._residual_records(
        resp, pi, pj, 1, np.ascontiguousarray(gl[:, :, ::-1]), obs, 1 - h, 0.80, 0.0, 0.0, 0.0
    )
    assert_array_equal(calls_fwd[0], np.array([1, 0], dtype=np.int8))
    assert_array_equal(calls_swp[0], 1 - calls_fwd[0])

    # 2) _consensus at exact default candidate_call_probability = 0.90:
    # At nextafter(log(0.90 / 0.10), +inf), 1 / (1 + exp(-ev)) == 0.90 while the old
    # asymmetric formula 1 - exp(-ev) / (1 + exp(-ev)) gave 0.8999999999999999 < 0.90.
    ev = math.nextafter(math.log(0.90 / 0.10), math.inf)
    members = np.array([0], dtype=np.int64)
    sample_indices = np.array([0], dtype=np.int64)
    weights = np.array([1.0], dtype=np.float64)
    compatible = np.ones((1, 2), dtype=np.bool_)
    c_fwd, frac_fwd = residual_births._consensus(
        members, sample_indices, weights, compatible, np.array([[ev, -ev]], dtype=np.float64), 0.90
    )
    c_swp, frac_swp = residual_births._consensus(
        members, sample_indices, weights, compatible, np.array([[-ev, ev]], dtype=np.float64), 0.90
    )
    assert frac_fwd == 1.0 and frac_swp == 1.0
    assert c_fwd[0] > 0.5 and c_fwd[1] < 0.5
    assert_allclose(c_swp, 1.0 - c_fwd, **_FLOAT_TOL)

    # 3) release_alleles at exact default min_call_probability = 0.85
    gl_rel = np.array([[[0.15, 0.01, 0.85], [0.85, 0.01, 0.15]]], dtype=np.float64)
    obs_rel = np.ones((1, 2), dtype=np.bool_)
    hap_rel = np.array([[1, 0]], dtype=np.int64)
    asg_rel = np.array([[0, 0]], dtype=np.int64)
    rule = ReleaseRuleParameters(min_call_probability=0.85, min_supporters=1)
    p_f, s_f, calls_f = release.release_alleles(gl_rel, hap_rel, asg_rel, obs_rel, None, rule)
    p_s, s_s, calls_s = release.release_alleles(gl_rel[:, :, ::-1].copy(), 1 - hap_rel, asg_rel, obs_rel, None, rule)
    assert_array_equal(calls_f, np.array([[1, 0]], dtype=np.int8))
    assert_array_equal(calls_s, np.array([[0, 1]], dtype=np.int8))
    assert_array_equal(s_f, s_s)
    assert_allclose(p_s, 1.0 - p_f, **_FLOAT_TOL)


def test_a12_04_soft_candidates_leading_class_overflow_admits_canonical_prefix():
    # 6 distinct equal-support residual clusters with limit=2 (2 * limit = 4 < 6).
    n_sites = 12
    n_samples = 12
    h = np.zeros((1, n_sites), dtype=np.int64)
    gl = np.full((n_samples, n_sites, 3), 0.01, dtype=np.float64)
    for g in range(6):
        pat = np.zeros(n_sites, dtype=np.int64)
        pat[2 * g : 2 * g + 2] = 1
        for s in (2 * g, 2 * g + 1):
            for l in range(n_sites):
                gl[s, l, 1 if pat[l] == 1 else 0] = 0.98
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    inp = residual_births.ResidualInputs(gl, obs)
    cfg = ResidualBirthParameters(
        min_soft_responsibility=0.1,
        residual_call_probability=0.80,
        candidate_call_probability=0.80,
        min_candidate_known_fraction=0.5,
        min_unique_sample_support=2,
        min_effective_sample_support=1.0,
        dedup_hamming_fraction=0.05,
        min_dedup_bidirectional_coverage=0.5,
    )
    omissions: list[dict] = []
    out = residual_births.soft_candidates(h, inp, cfg, limit=2, omissions=omissions)
    # Must admit canonical 2 * limit = 4 candidates instead of returning empty!
    assert len(out) == 4
    assert any(o["cause"] == "soft_residual_proposal_tie_class_at_budget" and o["count"] == 2 for o in omissions)


def test_a12_05_release_alleles_preserves_bin_assignments_when_tie_mask_passed():
    # Sample 0 switches from founder 0 (sites 0..3) to founder 1 (sites 4..7); whole-block asg says (0, 0).
    hap = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int64)
    gl = np.full((2, 8, 3), 0.01, dtype=np.float64)
    gl[:, :4, 0] = 0.98
    gl[:, 4:, 2] = 0.98
    obs = np.ones((2, 8), dtype=np.bool_)
    asg = np.array([[0, 0], [0, 0]], dtype=np.int64)
    mask = panel.assignment_tie_mask(asg, 2)

    bin_starts = np.array([0, 4], dtype=np.int64)
    bin_stops = np.array([4, 8], dtype=np.int64)
    seg_offsets = np.array([0, 2, 4], dtype=np.int32)
    seg_bstart = np.array([0, 1, 0, 1], dtype=np.int32)
    seg_bstop = np.array([1, 2, 1, 2], dtype=np.int32)
    seg_a = np.array([0, 1, 0, 1], dtype=np.int16)
    seg_b = np.array([0, 1, 0, 1], dtype=np.int16)
    seg_cat = np.zeros(4, dtype=np.int8)
    tie_offsets = np.zeros(5, dtype=np.int32)
    tie_states = np.empty(0, dtype=np.int32)
    unk = np.zeros(2, dtype=np.float64)
    for arr in (
        bin_starts,
        bin_stops,
        seg_offsets,
        seg_bstart,
        seg_bstop,
        seg_a,
        seg_b,
        seg_cat,
        tie_offsets,
        tie_states,
        unk,
    ):
        arr.setflags(write=False)
    rle = panel.BinAssignments(
        k=2,
        n_samples=2,
        n_bins=2,
        bin_starts=bin_starts,
        bin_stops=bin_stops,
        seg_offsets=seg_offsets,
        seg_bstart=seg_bstart,
        seg_bstop=seg_bstop,
        seg_a=seg_a,
        seg_b=seg_b,
        seg_cat=seg_cat,
        tie_offsets=tie_offsets,
        tie_states=tie_states,
        unknown_float=unk,
    )
    rule = ReleaseRuleParameters(min_call_probability=0.85, min_supporters=2)
    p_none, s_none, c_none = release.release_alleles(gl, hap, asg, obs, None, rule, tie_mask=None, bin_assignments=rle)
    p_both, s_both, c_both = release.release_alleles(gl, hap, asg, obs, None, rule, tie_mask=mask, bin_assignments=rle)
    assert_array_equal(s_both, s_none)
    assert_array_equal(c_both, c_none)
    assert_allclose(p_both, p_none, **_FLOAT_TOL)
    # Founder 1 must receive support on sites 4..7 (would have been 0 if bin_assignments was dropped!).
    assert_array_equal(s_both[1, 4:], np.full(4, 2))


# ---------------------------------------------------------------------------
# 4. A12-06, A12-07, A12-08, A12-13, A12-14 (canonical starts, tie=0, caches)
# ---------------------------------------------------------------------------
def test_a12_06_07_08_13_14_invariants_and_cache_hygiene():
    # A12-07: tie=0.0 on exact nll0 == nll1 keeps current allele (both 0 and 1) in RLE singleton & fractional!
    gl_eq = np.full((2, 4, 3), 1.0 / 3.0, dtype=np.float64)
    obs_eq = np.ones((2, 4), dtype=np.bool_)
    ws_eq = fk_fit.prepare_workspace(gl_eq, obs_eq, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    for current in (0, 1):
        h_s = np.full((1, 4), current, dtype=np.int64)
        rle_s = panel.whole_block_bin_assignments(1, 4, np.zeros((2, 2), dtype=np.int64))
        uninf = np.zeros(2, dtype=np.bool_)
        uninf.setflags(write=False)
        ch, _, _ = fk_update.rle_singleton_step(
            h_s,
            rle_s.bin_starts,
            rle_s.bin_stops,
            rle_s.seg_offsets,
            rle_s.seg_bstart,
            rle_s.seg_bstop,
            rle_s.seg_a,
            rle_s.seg_b,
            uninf,
            ws_eq.genotype_cost_by_sample,
            ws_eq.unknown_cost_by_sample,
            0.0,
            False,
        )
        assert ch == 0 and np.all(h_s == current)

        h_f = np.full((2, 4), current, dtype=np.int64)
        mask_f = np.zeros((2, 6), dtype=np.uint8)
        mask_f[:, 0] = 1
        mask_f[:, 1] = 1
        rle_f = panel.whole_block_bin_assignments(2, 4, np.zeros((2, 2), dtype=np.int64), mask_f)
        first, second = fk_assign.pair_indices(2)
        ch_f, _, _ = fk_update.rle_fractional_step(
            h_f,
            rle_f.bin_starts,
            rle_f.bin_stops,
            rle_f.seg_offsets,
            rle_f.seg_bstart,
            rle_f.seg_bstop,
            rle_f.seg_a,
            rle_f.seg_b,
            rle_f.tie_offsets,
            rle_f.tie_states,
            first,
            second,
            uninf,
            ws_eq.genotype_cost_by_sample,
            ws_eq.unknown_cost_by_sample,
            0.0,
            False,
            ws_eq.h_term_bound,
        )
        assert ch_f == 0 and np.all(h_f == current)

    # A12-07: tie=0.0 in A-step Viterbi FB never spuriously falls back to (U, U) when a real pair is optimal!
    sim = B.simulate_block(44517, n=12, length=24, k=3, depth=8.0)
    iv = np.full(23, 0.002 / 23, dtype=np.float64)
    ws_z = fk_fit.prepare_workspace(
        sim.likelihoods, sim.observed, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=iv
    )
    first3, second3 = fk_assign.pair_indices(3)
    rp, pp = fk_assign.chunk_patterns(sim.founders, first3, second3, ws_z.chunk_starts, ws_z.chunk_stops)
    rsl = np.ascontiguousarray(ws_z.patterns.slots(rp).T, dtype=np.int32)
    psl = np.ascontiguousarray(ws_z.patterns.slots(pp).T, dtype=np.int32)
    out_z = fk_assign.assign_serial(
        fk_assign._emission_mode(ws_z),
        ws_z.log_probs,
        ws_z.unknown_cost_by_sample,
        ws_z.c0b,
        ws_z.kw_cb,
        ws_z.ww_bin_emissions,
        ws_z.patterns.diff1_table,
        ws_z.patterns.w_table,
        ws_z.patterns.kw_diff_table,
        rsl,
        psl,
        ws_z.bin_starts,
        ws_z.bin_stops,
        ws_z.bin_chunk_starts,
        ws_z.bin_chunk_stops,
        sim.founders.copy(),
        first3,
        second3,
        ws_z.edge_penalties(3),
        ws_z.unknown_entry(3),
        3,
        0.0,
        ws_z.uninformative,
        ws_z.obs_bin_counts,
    )
    assert np.all(out_z[2] == 0)  # zero spurious (U, U) fallbacks!

    # A12-08b: _frontier_fits with cached_final and with_initial=True does not run a wasted H-sweep.
    ws_f = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    start_f = sim.founders.copy()
    fk_fit.fit_starts(ws_f, [start_f], max_iterations=10, with_initial=False)
    h_before = ws_f.fit_schedule_counts["h_sweeps"]
    fk_fit.fit_starts(ws_f, [start_f], max_iterations=10, with_initial=True)
    assert ws_f.fit_schedule_counts["h_sweeps"] == h_before

    # A12-13: stationary tied fixed point does not branch in fit_families AND certifies both schedules!
    gl_tie = np.full((2, 2, 3), 0.01, dtype=np.float64)
    gl_tie[0, :, 1] = 0.98
    gl_tie[1, :, 1] = 0.98
    ws_t = fk_fit.prepare_workspace(
        gl_tie, np.ones((2, 2), dtype=np.bool_), FixedKModelParameters(), bin_reset=B.BIN_RESET
    )
    h_fp = np.array([[0, 0], [1, 1]], dtype=np.int64)
    (fam,) = fk_fit.fit_families(ws_t, [h_fp], max_iterations=10)
    assert ws_t.fit_schedule_counts["branched_starts"] == 0
    assert panel.canonical_solution(fam[0], ws_t).fixed_point is True

    # A12-14a: MaximumCuts.partitions caches by canonical permutation, not full labels bytes.
    cuts = moves.MaximumCuts(max_ties=4)
    weights = np.array([[0, 3, 1], [3, 0, 2], [1, 2, 0]], dtype=np.int64)
    rng = np.random.default_rng(44514)
    for _ in range(5):
        lbl = np.sort(rng.integers(0, 2, size=(3, 16), dtype=np.int64), axis=0)
        order = panel.lexicographic_row_order(lbl)
        cuts.partitions(weights, labels=lbl[order])
    assert len(cuts._cache) == 1


# ---------------------------------------------------------------------------
# 5. A12-09 / A12-10 / A12-12 / A12-15 / A12-17 / A12-18 (RLE speedups & unified kernels)
# ---------------------------------------------------------------------------
def test_unified_assign_serial_parallel_frontier_and_overflow_equivalence():
    rng = np.random.default_rng(44520)
    n, length, k = 48, 72, 4
    # Distinct random founders where one homologue stays founder 0 and the other switches
    # 0 -> 1 -> 2 -> 3 every 18 sites, forcing 4 segments/sample (> cap_segs = 2 * n)!
    founders = panel.unique_rows(rng.integers(0, 2, size=(k, length), dtype=np.int64))
    gl = np.full((n, length, 3), 1e-6, dtype=np.float64)
    for s in range(n):
        for l in range(length):
            seg = (l // 18) % k
            g = founders[0, l] + founders[seg, l]
            gl[s, l, g] = 1.0 - 2e-6
    obs = np.ones((n, length), dtype=np.bool_)
    iv = np.full(length - 1, 0.02, dtype=np.float64)
    model = FixedKModelParameters(max_bin_morgans=0.12, pattern_chunk_sites=6)

    ws1 = fk_fit.prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, intervals=iv, threads=1)
    ws4 = fk_fit.prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, intervals=iv, threads=4)

    a1, c1, u1, m1, rle1 = fk_assign.assign(ws1, founders, with_ties=True, with_bins=True)
    a4, c4, u4, m4, rle4 = fk_assign.assign(ws4, founders, with_ties=True, with_bins=True)
    assert len(rle1.seg_a) > 2 * n  # confirms overflow path was exercised (cap_segs = 2 * n)!
    assert_array_equal(a1, a4)
    assert_array_equal(u1, u4)
    assert_array_equal(m1, m4)
    assert_allclose(c1, c4, **_FLOAT_TOL)
    assert_array_equal(rle1.seg_offsets, rle4.seg_offsets)
    assert_array_equal(rle1.seg_bstart, rle4.seg_bstart)
    assert_array_equal(rle1.seg_bstop, rle4.seg_bstop)
    assert_array_equal(rle1.seg_a, rle4.seg_a)
    assert_array_equal(rle1.seg_b, rle4.seg_b)
    assert_array_equal(rle1.tie_offsets, rle4.tie_offsets)
    assert_array_equal(rle1.tie_states, rle4.tie_states)

    # Frontier batch (P=6 panels, threads=1 vs threads=4) must match panel-by-panel!
    starts = [founders] + [B.distinct_rows(rng, k, length) for _ in range(5)]
    res1 = fk_fit.fit_starts(ws1, starts, max_iterations=0)
    res4 = fk_fit.fit_starts(ws4, starts, max_iterations=0)
    for r1, r4 in zip(res1, res4, strict=True):
        assert_array_equal(r1[1], r4[1])
        assert_allclose(r1[2], r4[2], **_FLOAT_TOL)
        assert_array_equal(r1[8].seg_a, r4[8].seg_a)
        assert_array_equal(r1[8].tie_states, r4[8].tie_states)

    # Unified RLE H-step: threads=1 vs threads=4 exact bit identity!
    h1 = founders.copy()
    h4 = founders.copy()
    ch1 = fk_update.update_founders(ws1, h1, a1, bin_assignments=rle1, with_transition_certificate=True)
    ch4 = fk_update.update_founders(ws4, h4, a4, bin_assignments=rle4, with_transition_certificate=True)
    assert ch1 == ch4
    assert_array_equal(h1, h4)


def test_a12_12_diplotype_responsibility_workspace_matches_reference():
    sim = B.simulate_block(44522, n=40, length=48, k=5, depth=4.0)
    pair_i, pair_j = np.triu_indices(5)
    for chunk_sites in (1, 6):
        model = FixedKModelParameters(pattern_chunk_sites=chunk_sites)
        ws = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, model, bin_reset=B.BIN_RESET)
        inp_ref = residual_births.ResidualInputs(sim.likelihoods, sim.observed)
        resp_ref = residual_births._diplotype_responsibility(inp_ref.log_likelihood, sim.founders, pair_i, pair_j)
        resp_ws = residual_births._diplotype_responsibility(
            inp_ref.log_likelihood, sim.founders, pair_i, pair_j, workspace=ws
        )
        assert_allclose(resp_ws, resp_ref, **_FLOAT_TOL)


# ---------------------------------------------------------------------------
# 6. M-P05 (batched discovery publishes) & A12-11 (cost + width straggler widening)
# ---------------------------------------------------------------------------
def test_mp05_and_a12_11_batched_publishes_and_straggler_widening(tmp_path, monkeypatch):
    sim = B.simulate_block(44530, n=12, length=16, k=2, depth=5.0)
    ev0 = B.block_evidence(sim.likelihoods, sim.observed, block=0)
    cfg = DiscoveryParameters()
    chk = CheckpointFile(str(tmp_path / "disc.h5"), kind="contig")

    # 1) execute_block must publish via ONE publish_many call, zero standalone publish calls!
    pub_calls = []
    pub_many_calls = []
    from haplotype_reconstruction.stages import framework as stage_framework

    orig_pub = disc_tasks.publish
    orig_pub_many = disc_tasks.publish_many
    orig_fw_pub_many = stage_framework.publish_many
    monkeypatch.setattr(disc_tasks, "publish", lambda *a, **kw: (pub_calls.append(a), orig_pub(*a, **kw))[1])
    monkeypatch.setattr(
        disc_tasks, "publish_many", lambda *a, **kw: (pub_many_calls.append((a[0], list(a[1]))), orig_pub_many(*a, **kw))[1]
    )
    monkeypatch.setattr(
        stage_framework,
        "publish_many",
        lambda *a, **kw: (pub_many_calls.append((a[0], list(a[1]))), orig_fw_pub_many(*a, **kw))[1],
    )

    disc_tasks.execute_block(chk, "id-b0", ev0, cfg, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    assert len(pub_calls) == 0
    assert len(pub_many_calls) == 1
    assert len(pub_many_calls[0][1]) == 2  # (diagnostic, block) published together!

    # 2) discovery_tasks sets cost > 0 and width == planned_threads, and batches large block counts.
    n_blocks = 24
    blocks = [B.block_evidence(sim.likelihoods, sim.observed, block=i) for i in range(n_blocks)]
    identities = {disc_records.PLAN: "id-plan"}
    for i in range(n_blocks):
        identities[disc_records.block_key(i)] = f"id-b{i}"
    tasks = disc_tasks.discovery_tasks(
        "chr1",
        blocks,
        cfg,
        file=chk,
        identities=identities,
        outlier_rate=0.0,
        bin_resets=[B.BIN_RESET] * n_blocks,
        intervals=[np.full(15, 0.001)] * n_blocks,
        max_cores=2,
    )
    block_tasks = [t for t in tasks if t.key.unit == "block"]
    assert 0 < len(block_tasks) < n_blocks  # batched (> 16 blocks with max_cores=2 -> chunk_size >= 2)!
    for t in block_tasks:
        assert t.resources.cost > 0.0
        assert t.resources.width == 2
        assert t.function is disc_tasks.execute_block_batch

    # Execute first batched task: block 0 already published (resumed), rest published in ONE publish_many!
    # A35-11: discovery_tasks sets return_results=False so coordinator IPC avoids bulky DiscoveredBlock returns.
    pub_many_calls.clear()
    first_task = block_tasks[0]
    chunk_len = len(first_task.args[1])
    assert chunk_len >= 2
    assert first_task.kwargs.get("return_results") is False
    results = first_task.function(*first_task.args, **first_task.kwargs)
    assert results == ()
    assert len(pub_many_calls) == 1
    assert len(pub_many_calls[0][1]) == 2 * (chunk_len - 1)  # block 0 resumed, others published together!


# ---------------------------------------------------------------------------
# 7. Zero undeclared Numba overloads across all discovery modules
# ---------------------------------------------------------------------------
def test_445_all_new_discovery_kernel_overloads_declared():
    watched_prefix = "haplotype_reconstruction.science.discovery"
    undeclared = []
    for decl in declarations():
        if not decl.module.startswith(watched_prefix):
            continue
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared:
                undeclared.append((decl.module, decl.function, sig))
    assert not undeclared, f"Undeclared Numba overloads: {undeclared}"
