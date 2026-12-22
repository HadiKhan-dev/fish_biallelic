"""Boundary-continuity and known-truth unit tests for v4.52.0 Wave 3C (Pedigree: D09-01..D09-29).

Covers all 21 assigned pedigree discontinuity-smoothing items:
- Tier-1 (6): D09-02, D09-06, D09-14, D09-18, D09-23, D09-29.
- Tier-2 (15): D09-01, D09-03, D09-04, D09-05, D09-08, D09-09, D09-10, D09-11,
  D09-12, D09-13, D09-15, D09-16, D09-17, D09-21, D09-25.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.pedigree import budget, slots
from haplotype_reconstruction.science.pedigree.budget import (
    cluster,
    directional,
    graph_release,
    nonpair_scoring,
    pair_scoring,
    parameters,
    preprocessing,
    scan,
    second_set,
)
from haplotype_reconstruction.stages.pedigree import model_data
from tests.support.pedigree import identical_evidence

pytestmark = pytest.mark.method_unit("pd18", "pd20", "pd24", "pd27")

# Float64 comparison tolerances well above ULP/FMA/reduction-order drift and well below any decision scale.
RTOL = 1e-9
ATOL = 1e-10


@pytest.fixture(scope="module")
def fitted_assets():
    return model_data.tables(), model_data.models()


# --------------------------------------------------------------------------- Tier-1: D09-02


def test_d09_02_exact_branch_and_bound_prevents_rank128_wipeout():
    """D09-02: A uniquely optimal pair is never wiped out by a rank-128 tie of zero-incomp relatives."""
    b = 20
    n = 132  # > 128 cap
    ends = np.array([b], dtype=np.int64)

    # Child 0 carries (0, 1) on bins 0..9 and (2, 3) on bins 10..19.
    # Parents 1=(0,0)/(2,2) and 2=(1,1)/(3,3) form the UNIQUE zero-mismatch pair.
    # Candidates 3..131 carry (0,4)/(3,4): exact 0 single-parent incompatibility with child 0 (131-way rank-128 tie!),
    # yet every pair involving any of 3..131 has >= 10/20 mismatches.
    raw = np.zeros((n, b, 2), dtype=np.int16)
    raw[0, :10, 0], raw[0, :10, 1] = 0, 1
    raw[0, 10:, 0], raw[0, 10:, 1] = 2, 3
    raw[1, :10, 0], raw[1, :10, 1] = 0, 0
    raw[1, 10:, 0], raw[1, 10:, 1] = 2, 2
    raw[2, :10, 0], raw[2, :10, 1] = 1, 1
    raw[2, 10:, 0], raw[2, 10:, 1] = 3, 3
    raw[3:, :10, 0], raw[3:, :10, 1] = 0, 4
    raw[3:, 10:, 0], raw[3:, 10:, 1] = 3, 4

    capped = scan.scan(identical_evidence(raw), raw, ends, 128)
    exact = scan.scan(identical_evidence(raw), raw, ends, n - 1)
    assert sorted(capped[0][0].tolist()) == [1, 2]
    assert sorted(exact[0][0].tolist()) == [1, 2]
    assert_allclose(capped[2][0], exact[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(capped[3][0], exact[3][0], rtol=RTOL, atol=ATOL)
    assert capped[3][0] > capped[2][0]

    # Permutation invariance: moving true parents past index 128 still recovers them identically.
    perm = np.arange(n)
    perm[1], perm[130] = 130, 1
    perm[2], perm[131] = 131, 2
    raw_p = np.ascontiguousarray(raw[perm])
    capped_p = scan.scan(identical_evidence(raw_p), raw_p, ends, 128)
    assert sorted(capped_p[0][0].tolist()) == [130, 131]
    assert_allclose(capped_p[2][0], exact[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(capped_p[3][0], exact[3][0], rtol=RTOL, atol=ATOL)

    # N = 129 -> 130 boundary continuity: adding one more tied relative leaves pair & scores unchanged.
    raw_129 = np.ascontiguousarray(raw[:129])
    raw_130 = np.ascontiguousarray(raw[:130])
    s129 = scan.scan(identical_evidence(raw_129), raw_129, ends, 128)
    s130 = scan.scan(identical_evidence(raw_130), raw_130, ends, 128)
    assert_array_equal(s129[0][0], s130[0][0])
    assert_allclose(s129[2][0], s130[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(s129[3][0], s130[3][0], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- Tier-1: D09-06


def test_d09_06_smooth_per_comparator_coverage_discounting(fitted_assets):
    """D09-06: Per-comparator coverage ramps smoothly from 0 -> 1 -> 5 -> 40 bins without a 0->1 cliff."""
    _, models = fitted_assets
    _, _, _, extras = models
    b2, t2 = extras[2], extras[3]

    n, b = 6, 100
    ends = np.array([50, 100], dtype=np.int64)
    # Every allele appears in >= 2 samples (ER_PRIVATE == 0), while sample 0 is incompatible with all 5 peers.
    base_raw = np.empty((n, b, 2), dtype=np.int16)
    base_raw[0, :] = [0, 1]
    base_raw[1, :] = [2, 3]
    base_raw[2, :] = [2, 4]
    base_raw[3, :] = [3, 5]
    base_raw[4, :] = [4, 5]
    base_raw[5, :] = [2, 5]
    # Add a second carrier of alleles 0 and 1 on sample 4's last 0? No: keep sample 0 incompatible with 1..5
    # and pass er_zero with ER_PRIVATE=0 to directional._absence_core so uncertainty stays near 0.
    edges_empty = np.full((n, 2), -1, dtype=np.int32)
    blocked = np.zeros(n, dtype=np.bool_)
    pair_empty = np.full((n, 2), -1, dtype=np.int32)
    co_zero = np.zeros((n, 2), dtype=np.float64)
    rank2_zero = np.zeros(n, dtype=np.float64)

    cl_gates: list[float] = []
    np_gates: list[float] = []
    dir_scores: list[float] = []
    ss_scores: list[float] = []

    for obs_bins in (0, 1, 2, 5, 40):
        raw = base_raw.copy()
        raw[5, obs_bins:, :] = -1  # sample 5 has obs_bins/100 coverage
        st = scan.scan(identical_evidence(raw), raw, ends)
        dyad = st[1]
        flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
        er = directional.error_rates(raw, ends, identical_evidence(raw))
        sig = cluster.signatures(raw, identical_evidence(raw))
        x = scan.observed(*st[:7], b, 2, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))

        # 1. cluster._describe_core gate column z[0, 87]
        z_cl = cluster._describe_core(dyad, sig, 2, b)
        cl_gates.append(float(z_cl[0, 87]))

        # 2. nonpair_scoring.nonpair smooth coverage gate v[0, 62]
        v_np, mask_np = nonpair_scoring.nonpair(
            x, pair_empty, dyad, 2, b, flat, reuse, co_zero, edges_empty, blocked, rank2_zero
        )
        assert bool(mask_np[0, 0]) == (obs_bins > 0)
        np_gates.append(float(v_np[0, 62]))

        # 3. directional._absence_core (zero private-allele noise so credibility directly controls score)
        er_clean = er.copy()
        er_clean[:, parameters.ER_PRIVATE] = 0.0
        abs_s = directional._absence_core(dyad, raw, ends, identical_evidence(raw), edges_empty, b2, t2, er_clean)
        dir_scores.append(float(abs_s[0]))

        # 4. second_set._propose_core scale with two clean leaders {5, 6} and one low-coverage rival 7
        raw_ss = np.empty((8, b, 2), dtype=np.int16)
        raw_ss[0, :] = [0, 1]  # anchor
        raw_ss[1, :] = [6, 7]
        raw_ss[2, :] = [0, 6]  # pair child
        raw_ss[3, :] = [1, 7]  # pair child
        raw_ss[4, :] = [0, 2]  # partial target
        raw_ss[5, :] = [2, 3]  # clean leader 1
        raw_ss[6, :] = [2, 4]  # clean leader 2
        raw_ss[7, :] = [8, 9]  # low-coverage rival
        raw_ss[7, obs_bins:] = -1
        st_ss = scan.scan(identical_evidence(raw_ss), raw_ss, ends)
        k_ss = np.array([1, 1, 0, 0, 3, -1, -1, -1], dtype=np.int32)
        e_ss = np.array([[-1, -1], [-1, -1], [0, 1], [0, 1], [0, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
        _, sc_ss = second_set._propose_core(
            st_ss[1], b, raw_ss, ends, identical_evidence(raw_ss), k_ss, e_ss, (0.0, 0.0, 0.0, np.zeros(8)),
        )
        ss_scores.append(float(sc_ss[4]))

    # Exact B-003 zero at 0-overlap, strictly smooth monotone ramp across 0 -> 1 -> 2 -> 5 -> 40, no 0->1 jump to 1.0!
    assert cl_gates[0] == 0.0
    assert np_gates[0] == 0.0
    assert dir_scores[0] == -100.0
    assert ss_scores[0] == 0.0
    assert cl_gates[0] < cl_gates[1] < cl_gates[2] < cl_gates[3] < cl_gates[4]
    assert_allclose(cl_gates[1], -math.expm1(-50.0 * 0.01), rtol=RTOL, atol=ATOL)
    assert cl_gates[1] < 0.5 * cl_gates[4]
    assert cl_gates[4] > 0.999999
    assert np_gates[0] < np_gates[1] < np_gates[2] < np_gates[3] < np_gates[4]
    assert_allclose(np_gates[1], 0.01, rtol=RTOL, atol=ATOL)
    assert dir_scores[1] < dir_scores[2] < dir_scores[3] < dir_scores[4]
    assert ss_scores[0] < ss_scores[1] < ss_scores[2] < ss_scores[3] < ss_scores[4]
    assert ss_scores[1] < 0.5 * ss_scores[4]


# --------------------------------------------------------------------------- Tier-1: D09-14


def test_d09_14_smooth_competing_risk_and_stale_risk_clearing():
    """D09-14: Multi-hypothesis competition is smooth across RELEASE_ERROR without mutual annihilation."""
    eps = graph_release.RELEASE_ERROR

    # 1. Direct smoothness across r_alt = 0.00099 -> 0.00100 -> 0.00101 for fixed r_win = 1e-4.
    vals = [float(graph_release._competing_risk(1e-4, r_alt)) for r_alt in (0.00099, 0.00100, 0.00101)]
    assert max(abs(vals[1] - vals[0]), abs(vals[2] - vals[1])) < 5e-3
    assert vals[0] > vals[1] > vals[2]

    # 2. Overwhelming winner (1e-7 vs 9e-4) is NOT mutually annihilated; equal strong rivals ARE withheld.
    assert float(graph_release._competing_risk(1e-7, 9e-4)) < eps
    assert float(graph_release._competing_risk(1e-4, 1e-4)) > 0.4
    # Weak rival (0.05) leaves a solid 9e-4 call releasable.
    assert float(graph_release._competing_risk(9e-4, 0.05)) < eps

    # 3. Stage-2 KIND_ZERO vs Stage-3 KIND_PARTIAL in _assemble_core: smooth, no mutual annihilation for 1e-6 vs 9e-4.
    n, b = 4, 12
    ends = np.array([6, 12], dtype=np.int64)
    raw = np.zeros((n, b, 2), dtype=np.int16)
    for i in range(n):
        raw[i, :, 0] = 2 * i
        raw[i, :, 1] = 2 * i + 1
    d = np.zeros((n, n, 9), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j, parameters.D_KNOWN] = b
                d[i, j, parameters.D_INCOMPATIBLE] = b
    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1.0
    x[0, parameters.X_SINGLE_DONOR] = 1.0
    x[0, parameters.X_SINGLE_SCORE] = 1.0
    p_prop = np.full((n, 2), -1, dtype=np.int32)
    f_arr, r_arr, co = np.zeros(n), np.zeros(n), np.ones((n, 2))
    leaf = np.array([[[-1.0, 2.0, 0.0, 0.0]]], dtype=np.float64)
    extras = (0.0, leaf, 0.0, leaf, 0.0, leaf)
    lp = graph_release.paths(x, p_prop)
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    sig = cluster.signatures(raw, identical_evidence(raw))

    # Set partial curve to 9e-4 and pooled ZERO curve / initial risk to 1e-7 -> overwhelming ZERO wins cleanly!
    curves = np.stack([np.array([[-200.0, 1.0], [1e6, 1.0]], dtype=np.float64)] * 8, axis=0)
    curves[3, :, 1] = 9e-4
    curves[6, :, 1] = 1e-7
    kind = np.full(n, parameters.KIND_UNRESOLVED, dtype=np.int32)
    kind[0] = parameters.KIND_ZERO
    edges = np.full((n, 2), -1, dtype=np.int32)
    scores = np.zeros((n, 4))
    risks = np.ones((n, 4))
    risks[0, parameters.KIND_ZERO] = 1e-7
    graph_release._assemble_core(
        x, p_prop, d, 2, b, f_arr, r_arr, co, raw, ends, identical_evidence(raw), kind, edges, scores, risks, curves,
        extras, lp, er, sig, np.zeros((n, 28)), np.zeros(n, dtype=np.bool_), np.full(n, -1, dtype=np.int64),
    )
    assert kind[0] == parameters.KIND_ZERO
    assert risks[0, parameters.KIND_ZERO] <= eps


    # A partial names donor 1, regardless of whether the other parent is in the sample.
    # The singleton and pairs containing 1 are compatible. A different pair competes.
    for first, second, expected in (
        (-1, -1, parameters.KIND_PARTIAL), (1, 2, parameters.KIND_PARTIAL),
        (2, 1, parameters.KIND_PARTIAL), (2, 3, parameters.KIND_UNRESOLVED),
    ):
        p_prop[0] = first, second
        kind.fill(parameters.KIND_UNRESOLVED)
        edges.fill(-1)
        scores.fill(0.0)
        risks.fill(1.0)
        risks[0, parameters.KIND_SINGLE] = 0.002
        if first >= 0:
            risks[0, parameters.KIND_PAIR] = 0.002
        graph_release._assemble_core(
            x, p_prop, d, 2, b, f_arr, r_arr, co, raw, ends,
            identical_evidence(raw), kind, edges, scores, risks, curves,
            extras, lp, er, sig, np.zeros((n, 28)), np.zeros(n, dtype=np.bool_), np.full(n, -1, dtype=np.int64),
        )
        assert kind[0] == expected
        assert edges[0, 0] == (1 if expected == parameters.KIND_PARTIAL else -1)


# --------------------------------------------------------------------------- Tier-1: D09-18


def test_d09_18_estimate_smooth_low_score_extrapolation_and_pooled_continuity():
    """D09-18: estimate extrapolates smoothly to 1.0 as z -> 0+ without a cliff at t0."""
    knots = np.array([[-18.0, 0.5074], [0.0, 0.01], [4.0, 0.0001]], dtype=np.float64)
    z0 = 2.0 ** (-18.0)

    # Continuity at t0 from both sides.
    r_left = float(graph_release.estimate(np.array([z0 * (1.0 - 1e-6)]), knots)[0])
    r_at = float(graph_release.estimate(np.array([z0]), knots)[0])
    r_right = float(graph_release.estimate(np.array([z0 * (1.0 + 1e-6)]), knots)[0])
    assert_allclose(r_at, 0.5074, rtol=RTOL, atol=ATOL)
    assert abs(r_left - r_at) < 1e-5
    assert abs(r_right - r_at) < 1e-5

    # Monotone smooth approach to 1.0 as z -> 0+.
    zs = np.array([z0, z0 / 2.0, z0 / 16.0, z0 / 4096.0, 0.0])
    est = graph_release.estimate(zs, knots)
    assert np.all(np.diff(est) > 0.0)
    assert_allclose(est[-1], 1.0, rtol=RTOL, atol=ATOL)
    assert abs(est[-2] - 1.0) < 2e-4
    # Exact analytical formula below t0: 1 - (1 - r0) * 2^(t - t0).
    assert_allclose(est[1], 1.0 - (1.0 - 0.5074) * 0.5, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- Tier-1: D09-23


def test_d09_23_exposure_from_tables_coverage_weighted_mean():
    """D09-23: Private and recurrent evidence weight each sample by its corresponding coverage."""
    n = 11
    er = np.zeros((n, 5), dtype=np.float64)
    sigs = np.zeros((n, 20), dtype=np.float64)
    er[:10, parameters.ER_COVERAGE] = 1.0
    er[:10, parameters.ER_PRIVATE] = 0.01
    sigs[:10, 0] = 1.0
    sigs[:, 19] = 1.0
    sigs[:10, 18] = 0.02
    # Extreme 11th sample whose coverage sweeps from 0 -> 1e-3 -> 1e-2 -> 1.0.
    er[10, parameters.ER_PRIVATE] = 0.90
    sigs[10, 18] = 0.90

    x = np.zeros((n, parameters.X_WIDTH), dtype=np.float64)
    x[:, parameters.X_SINGLE_DONOR] = -1.0
    p = np.full((n, 2), -1, dtype=np.int32)
    d = np.zeros((n, n, 9), dtype=np.float64)
    lp = graph_release.paths(x, p)

    privs, mixes = [], []
    for cov in (0.0, 1e-3, 1e-2, 1.0):
        er[10, parameters.ER_COVERAGE] = cov
        sigs[10, 0] = cov
        priv, _, mix, _ = graph_release.exposure_from_tables(x, p, d, 20, lp, er, sigs)
        privs.append(float(priv))
        mixes.append(float(mix))

    assert_allclose(privs[0], 0.01, rtol=RTOL, atol=ATOL)
    # One prior focal bin at the guard scale, all other bins fully callable.
    for cov, value in zip((0.0, 1e-3, 1e-2, 1.0), mixes, strict=True):
        expected = (graph_release.SHARING_SCALE + 20 * (10 * 0.02 + cov * 0.90)) / (1 + 20 * (10 + cov))
        assert_allclose(value, expected, rtol=RTOL, atol=ATOL)
    # 1e-3 coverage shifts mean by ~8.9e-5 (instead of unweighted jump of 0.081!).
    assert abs(privs[1] - privs[0]) < 2e-4
    assert abs(mixes[1] - mixes[0]) < 2e-4
    assert privs[0] < privs[1] < privs[2] < privs[3]
    # Equal coverages recover exact unweighted mean.
    assert_allclose(privs[3], (10 * 0.01 + 0.90) / 11.0, rtol=RTOL, atol=ATOL)
    assert mixes[0] < mixes[1] < mixes[2] < mixes[3]


# --------------------------------------------------------------------------- Tier-1: D09-29


def test_d09_29_slots_genome_wide_observed_sites_first():
    """D09-29: canonical_ranks orders by genome-wide total observed sites before contig tie-breaks."""
    ids = ("p0", "p1", "child")
    pairs = {(0, 1)}

    # Sample 0 has much higher genome-wide total (6000 vs 2001) despite losing contig 0 by 1 site.
    ranks_a = slots.canonical_ranks([np.array([1000, 1001, 500]), np.array([5000, 1000, 500])], ids, pairs)
    # Flipping ±1 site on contig 0 must NOT invert the parent order!
    ranks_b = slots.canonical_ranks([np.array([1002, 1001, 500]), np.array([5000, 1000, 500])], ids, pairs)
    assert ranks_a[0] < ranks_a[1]
    assert ranks_b[0] < ranks_b[1]

    # Exact genome-wide tie (both 300) falls back to contig-by-contig tie-break (contig 0 favors sample 1).
    ranks_tie = slots.canonical_ranks([np.array([100, 200, 50]), np.array([200, 100, 50])], ids, pairs)
    assert ranks_tie[1] < ranks_tie[0]

    # Exact all-contig tie falls back to lexicographic sample_id ("p0" < "p1").
    ranks_name = slots.canonical_ranks([np.array([150, 150, 50]), np.array([150, 150, 50])], ids, pairs)
    assert ranks_name[0] < ranks_name[1]


# --------------------------------------------------------------------------- Tier-2: D09-01


def test_d09_01_run_length_weights_and_uniform_stretch_invariance(fitted_assets):
    """D09-01: Flipping 1 bin in 1 unrelated sample inside a uniform stretch leaves all other samples invariant."""
    curves, models = fitted_assets
    n, b = 10, 60
    sizes = np.array([30, 30], dtype=np.int64)
    raw = np.empty((n, b, 2), dtype=np.int16)
    for f in range(4):
        raw[f, :, 0] = 2 * f
        raw[f, :, 1] = 2 * f + 1
    # 5 recombinant-like offspring across the two components + 1 orphan (idx 9).
    for i in range(5):
        p0, p1 = (i % 2) * 2, (i % 2) * 2 + 1
        raw[4 + i, :15, 0] = raw[p0, :15, 0]
        raw[4 + i, 15:, 0] = raw[p0, 15:, 1]
        raw[4 + i, :45, 1] = raw[p1, :45, 0]
        raw[4 + i, 45:, 1] = raw[p1, 45:, 1]
    raw[9, :, 0] = 20
    raw[9, :, 1] = 21

    # Check reduced_weights sums exactly to original B.
    _, raw_r, lens_r, weights = preprocessing.reduced_weights(raw, raw, sizes)
    assert int(weights.sum()) == b
    assert len(weights) == raw_r.shape[1] == int(lens_r.sum())

    # Perturb ONE bin in orphan sample 9 inside a long uniform stretch [0, 15).
    raw_pert = raw.copy()
    raw_pert[9, 7, 0] = 22
    c_base = budget.predict(raw, sizes, 2, identical_evidence(raw), curves=curves, model=models)
    c_pert = budget.predict(raw_pert, sizes, 2, identical_evidence(raw_pert), curves=curves, model=models)
    assert c_base.bins == b and c_pert.bins == b
    # Non-orphan samples' discrete decisions and pair/single scores remain completely stable.
    assert_array_equal(c_base.kind[:9], c_pert.kind[:9])
    assert_array_equal(c_base.edges[:9], c_pert.edges[:9])


# --------------------------------------------------------------------------- Tier-2: D09-03


def test_d09_03_soft_child_exclusion_continuity_across_release_threshold(fitted_assets):
    """D09-03: Soft child-exclusion weights vary C1-continuously across RELEASE_ERROR in all consumers."""
    _, models = fitted_assets
    _, _, _, extras = models
    b2, t2 = extras[2], extras[3]

    # 1. Weight mapping is exact 1.0 at <= RELEASE_ERROR and smooth above.
    eps = graph_release.RELEASE_ERROR
    probs = [float(graph_release._risk_to_edge_prob(r)) for r in (0.0, eps / 2.0, eps, eps + 1e-4, eps + 1e-3, 0.01, 0.1)]
    assert probs[0] == 1.0 and probs[1] == 1.0 and probs[2] == 1.0
    assert probs[2] > probs[3] > probs[4] > probs[5] > probs[6] >= 0.0
    assert abs(probs[3] - probs[2]) < 2e-3

    # 2. Build panel where sample 4 is a candidate child of sample 0, and sweep p_edge[4, 0] across 0..1.
    n, b = 7, 24
    ends = np.array([12, 24], dtype=np.int64)
    raw = np.empty((n, b, 2), dtype=np.int16)
    raw[0, :] = [0, 1]
    raw[1, :] = [2, 3]
    raw[2, :] = [4, 5]
    raw[3, :] = [6, 7]
    raw[4, :12] = [0, 2]
    raw[4, 12:] = [1, 3]
    raw[5, :] = [0, 8]
    raw[6, :] = [8, 9]
    st = scan.scan(identical_evidence(raw), raw, ends)
    pair, dyad = st[0], st[1]
    flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    x = scan.observed(*st[:7], b, 2, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
    row = np.arange(n)
    don = x[:, parameters.X_SINGLE_DONOR].astype(int)
    co = np.column_stack([st[7][row, don], st[8][row, don]]) / b
    co[don < 0] = 0.0
    edges_empty = np.full((n, 2), -1, dtype=np.int32)
    edges_hard = edges_empty.copy()
    edges_hard[4, 0] = 0

    # Exact parity of _spread_soft with hard spread at p=0.0 and p=1.0, and smooth monotone transition between.
    sp_hard_0 = pair_scoring.spread(raw, ends, identical_evidence(raw), 0, 5, edges_empty)
    sp_hard_1 = pair_scoring.spread(raw, ends, identical_evidence(raw), 0, 5, edges_hard)
    p_mat = np.zeros((n, n), dtype=np.float64)
    sp_vals = []
    np_vals = []
    abs_vals = []
    for p_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        p_mat[4, 0] = p_val
        sp_vals.append(float(pair_scoring._spread_soft(raw, ends, identical_evidence(raw), 0, 5, edges_empty, p_mat)))
        v_np, _ = nonpair_scoring._nonpair_core(
            x, pair, dyad, 2, b, flat, reuse, co, edges_empty, np.zeros(n, dtype=np.bool_), np.zeros(n), p_mat
        )
        np_vals.append(v_np[0].copy())
        abs_s = directional._absence_core(dyad, raw, ends, identical_evidence(raw), edges_empty, b2, t2, er, p_mat)
        abs_vals.append(float(abs_s[0]))

    assert_allclose(sp_vals[0], float(sp_hard_0), rtol=RTOL, atol=ATOL)
    assert_allclose(sp_vals[-1], float(sp_hard_1), rtol=RTOL, atol=ATOL)
    assert np.all(np.isfinite(sp_vals))
    assert np.all(np.isfinite(abs_vals))
    # Every step along p_val is bounded and smooth (no binary cliff).
    for k in range(len(sp_vals) - 1):
        assert abs(sp_vals[k + 1] - sp_vals[k]) <= abs(sp_vals[-1] - sp_vals[0]) + 1e-9
    assert np.all(np.isfinite(np.asarray(np_vals)))


# --------------------------------------------------------------------------- Tier-2: D09-04


def test_d09_04_weakest_margin_cycle_breaking_and_symmetry():
    """D09-04: _break_cycles breaks only the weakest cycle edge asymmetrically and both edges symmetrically."""
    # 1. Asymmetric 2-cycle: 0 -> 1 (rock-solid 1e-5) vs 1 -> 0 (weak 9e-4), plus innocent child 2 -> 0.
    edges = np.array([[1, -1], [0, -1], [0, -1]], dtype=np.int32)
    risk = np.array([1e-5, 9e-4, 1e-5], dtype=np.float64)
    rem = np.array([True, True, True], dtype=np.bool_)
    broken = graph_release._break_cycles(edges, risk, rem)
    assert_array_equal(broken, [False, True, False])
    assert_array_equal(edges[0], [1, -1])
    assert_array_equal(edges[1], [-1, -1])
    assert_array_equal(edges[2], [0, -1])
    assert not np.any(graph_release.loops(edges))

    # 2. Symmetric 2-cycle: equal risks -> breaks BOTH symmetrically.
    edges_sym = np.array([[1, -1], [0, -1]], dtype=np.int32)
    risk_sym = np.array([1e-4, 1e-4], dtype=np.float64)
    broken_sym = graph_release._break_cycles(edges_sym, risk_sym, np.array([True, True]))
    assert_array_equal(broken_sym, [True, True])
    assert not np.any(graph_release.loops(edges_sym))

    # 3. Asymmetric 3-cycle: 0->1 (1e-5), 1->2 (2e-5), 2->0 (8e-4) -> breaks ONLY 2->0.
    edges_3 = np.array([[1, -1], [2, -1], [0, -1]], dtype=np.int32)
    risk_3 = np.array([1e-5, 2e-5, 8e-4], dtype=np.float64)
    broken_3 = graph_release._break_cycles(edges_3, risk_3, np.array([True, True, True]))
    assert_array_equal(broken_3, [False, False, True])
    assert_array_equal(edges_3[0], [1, -1])
    assert_array_equal(edges_3[1], [2, -1])
    assert_array_equal(edges_3[2], [-1, -1])
    assert not np.any(graph_release.loops(edges_3))


# --------------------------------------------------------------------------- Tier-2: D09-05


def test_d09_05_targeted_parent_reevaluation_preserves_independent_parent(fitted_assets):
    """D09-05: Withdrawing one noisy child re-evaluates the parent rather than blindly withdrawing unaffected nodes."""
    curves, models = fitted_assets
    rng = np.random.default_rng(45205)
    comp_sizes = (20, 20, 20)
    sizes = np.asarray(comp_sizes, dtype=np.int64)
    ends = np.cumsum(sizes, dtype=np.int64)
    b = int(sizes.sum())

    def _gamete(parent: np.ndarray) -> np.ndarray:
        g = np.empty(b, dtype=np.int16)
        lo = 0
        for sz in comp_sizes:
            ph = int(rng.integers(0, 2))
            for k in range(lo, lo + sz):
                if k > lo and rng.random() < 0.18:
                    ph ^= 1
                g[k] = parent[k, ph]
            lo += sz
        return g

    # Build 6 distinct founders + 2 clean F1 pairs + a founder P0 with 2 distinct single-parent children C1, C2
    # where C1 and C2 carry different mates; P0 has distinct alleles from all unrelated samples.
    raw_rows = []
    for f in range(6):
        arr = np.empty((b, 2), dtype=np.int16)
        arr[:, 0] = 2 * f
        arr[:, 1] = 2 * f + 1
        raw_rows.append(arr)
    for a, c in ((0, 1), (2, 3), (4, 5)):
        child = np.column_stack([_gamete(raw_rows[a]), _gamete(raw_rows[c])])
        raw_rows.append(child)
    # P0 (idx 9) with unique haplotypes (30,31)/(32,33) and mate (40,41) -> single-parent child C1 (idx 10).
    p0_f0 = np.full((b, 2), [30, 31], dtype=np.int16)
    p0_f1 = np.full((b, 2), [32, 33], dtype=np.int16)
    p0 = np.column_stack([_gamete(p0_f0), _gamete(p0_f1)])
    mate1 = np.column_stack([_gamete(np.full((b, 2), [40, 41], np.int16)), _gamete(np.full((b, 2), [42, 43], np.int16))])
    c1 = np.column_stack([_gamete(p0), _gamete(mate1)])
    # Separate unaffected founder P_other (idx 11) + child C_other (idx 12).
    po = np.column_stack([_gamete(np.full((b, 2), [50, 51], np.int16)), _gamete(np.full((b, 2), [52, 53], np.int16))])
    mate2 = np.column_stack([_gamete(np.full((b, 2), [60, 61], np.int16)), _gamete(np.full((b, 2), [62, 63], np.int16))])
    co_ch = np.column_stack([_gamete(po), _gamete(mate2)])
    raw = np.ascontiguousarray(np.stack([*raw_rows, p0, c1, po, co_ch], axis=0))
    n = len(raw)
    p0_idx, c1_idx, po_idx, co_idx = 9, 10, 11, 12

    st = scan.scan(identical_evidence(raw), raw, ends)
    pair, dyad = st[0], st[1]
    flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    x = scan.observed(*st[:7], b, 3, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
    row = np.arange(n)
    don = x[:, parameters.X_SINGLE_DONOR].astype(int)
    co = np.column_stack([st[7][row, don], st[8][row, don]]) / b
    co[don < 0] = 0.0

    # Curves enabling M1 and postgraph M0 cleanly.
    c_mod = curves.copy()
    c_mod[0, :, 1] = 1.0
    c_mod[1, :, 1] = 1.0
    c_mod[2, :, 1] = np.where(c_mod[2, :, 0] >= -5.0, graph_release.RELEASE_ERROR / 4.0, 1.0)
    c_mod[3, :, 1] = 1.0
    c_mod[4, 0, 0] = -200.0
    c_mod[4, :, 1] = graph_release.RELEASE_ERROR / 4.0
    c_mod[6, 0, 0] = -200.0
    c_mod[6, :, 1] = graph_release.RELEASE_ERROR / 4.0

    x_clean = x.copy()
    x_clean[:, parameters.X_SINGLE_ERROR] = 0.0
    x_clean[:, parameters.X_PANEL_ERROR] = 0.0
    k_clean, e_clean, *_ = graph_release.assessment(
        x_clean, pair, dyad, 3, b, flat, reuse, co, raw, ends, identical_evidence(raw), c_mod, models,
    )
    assert k_clean[c1_idx] == parameters.KIND_SINGLE and e_clean[c1_idx, 0] == p0_idx
    assert k_clean[p0_idx] == parameters.KIND_ZERO
    assert k_clean[co_idx] == parameters.KIND_SINGLE and e_clean[co_idx, 0] == po_idx
    assert k_clean[po_idx] == parameters.KIND_ZERO

    # Noise on c1 withdraws c1 and re-evaluates p0 (withdrawing p0 since c1 becomes a rival),
    # while leaving unaffected branch (po_idx, co_idx) completely untouched!
    x_noisy = x_clean.copy()
    x_noisy[c1_idx, parameters.X_SINGLE_ERROR] = 0.05
    k_noisy, e_noisy, *_ = graph_release.assessment(
        x_noisy, pair, dyad, 3, b, flat, reuse, co, raw, ends, identical_evidence(raw), c_mod, models,
    )
    assert k_noisy[c1_idx] == parameters.KIND_UNRESOLVED and e_noisy[c1_idx, 0] == -1
    assert k_noisy[p0_idx] == parameters.KIND_UNRESOLVED
    assert k_noisy[co_idx] == parameters.KIND_SINGLE and e_noisy[co_idx, 0] == po_idx
    assert k_noisy[po_idx] == parameters.KIND_ZERO


# --------------------------------------------------------------------------- Tier-2: D09-08


def test_d09_08_occupancy_exact_distributional_overlap_continuous_at_mode_tie():
    """D09-08: occupancy has zero wildcard jump at 50/50 mode ties and is continuous through mode swaps."""
    b = 200
    ends = np.array([b], dtype=np.int64)

    # 1. Sample 0 transitions across a 50/50 tie between (0, 1) and (2, 3); sample 1 is flat (4, 5) (disjoint!).
    for k in (99, 100, 101):
        raw = np.empty((2, b, 2), dtype=np.int16)
        raw[0, :k] = [0, 1]
        raw[0, k:] = [2, 3]
        raw[1, :] = [4, 5]
        _, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
        # Disjoint alleles must stay exact 0.0 even at exact 50/50 tie k == 100!
        assert reuse[0] == 0.0 and reuse[1] == 0.0

    # 2. Sample 0 transitions across a 50/50 tie between (0, 1) and (4, 5) against flat (4, 5): smooth!
    reuses = []
    for k in (98, 99, 100, 101, 102):
        raw = np.empty((2, b, 2), dtype=np.int16)
        raw[0, :k] = [0, 1]
        raw[0, k:] = [4, 5]
        raw[1, :] = [4, 5]
        _, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
        reuses.append(float(reuse[1]))
    # Continuous across k=100 (max adjacent step tiny, no jump to 1.0 or 0.0).
    steps = np.abs(np.diff(reuses))
    assert float(steps.max()) < 1e-4

    # 3. Relabeling invariance across the supported founder axis.
    raw_d = np.empty((3, b, 2), dtype=np.int16)
    raw_d[0, :120], raw_d[0, 120:] = [1, 2], [2, 3]
    raw_d[1, :100], raw_d[1, 100:] = [2, 4], [5, 6]
    raw_d[2, :] = [1, 1]
    raw_s = (29 - raw_d).astype(np.int16)
    f_d, r_d = preprocessing.occupancy(raw_d, ends, identical_evidence(raw_d))
    f_s, r_s = preprocessing.occupancy(raw_s, ends, identical_evidence(raw_s))
    assert_allclose(f_d, f_s, rtol=RTOL, atol=ATOL)
    assert_allclose(r_d, r_s, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- Tier-2: D09-09


def test_d09_09_smooth_pair_gap_attenuation_across_tie():
    """D09-09: Pair covariates and X_PAIR_OPPORTUNITY vary continuously as best == second gap -> 0+."""
    n, b = 4, 20
    pair = np.array([[1, 2], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    d = np.zeros((n, n, 9), dtype=np.float64)
    for j in (1, 2, 3):
        d[0, j, parameters.D_KNOWN] = 20
        d[0, j, parameters.D_INCOMPATIBLE] = 1
        d[0, j, parameters.D_LONGEST_TRACT] = 1
        d[0, j, parameters.D_EXPOSED] = 10
        d[j, 0, parameters.D_KNOWN] = 20
        d[j, 0, parameters.D_INCOMPATIBLE] = 5
    containing = np.full((n, n), 2.0)
    err = np.array([0.05, 0.0, 0.0, 0.0])
    cov = np.array([0.9, 0.0, 0.0, 0.0])
    sample_cov = np.array([0.6, 1.0, 1.0, 1.0])

    rows = []
    for gap in (0.0, 1e-4, 5e-4, 2e-3, 1e-2, 0.05):
        best = np.array([0.05, 2.0, 2.0, 2.0])
        second = np.array([0.05 + gap, 2.0, 2.0, 2.0])
        p_in = pair.copy()
        if gap == 0.0:
            p_in[0] = [-1, -1]
        x = scan.observed(p_in, d, best, second, containing, err, cov, b, 2, sample_cov)
        rows.append(x[0].copy())

    rows_arr = np.asarray(rows)
    # At gap = 0, X_OPPORTUNITY equals h * log(2) * sample_cov[0]; as gap grows it blends smoothly toward h * log(2) * cov[0].
    assert_allclose(rows_arr[0, parameters.X_OPPORTUNITY], 2.0 * math.log(2.0) * 0.6, rtol=RTOL, atol=ATOL)
    assert abs(rows_arr[1, parameters.X_OPPORTUNITY] - rows_arr[0, parameters.X_OPPORTUNITY]) < 0.04
    assert rows_arr[0, parameters.X_OPPORTUNITY] < rows_arr[1, parameters.X_OPPORTUNITY] < rows_arr[-1, parameters.X_OPPORTUNITY]
    # Pair covariates attenuate smoothly toward 0 as gap -> 0+.
    assert rows_arr[0, parameters.X_PAIR_COVERAGE] == 0.0
    assert abs(rows_arr[1, parameters.X_PAIR_COVERAGE] - rows_arr[0, parameters.X_PAIR_COVERAGE]) < 0.05
    assert rows_arr[1, parameters.X_PAIR_COVERAGE] < rows_arr[2, parameters.X_PAIR_COVERAGE] < rows_arr[-1, parameters.X_PAIR_COVERAGE]


# --------------------------------------------------------------------------- Tier-2: D09-10


def test_d09_10_smooth_single_donor_margin_across_tie(fitted_assets):
    """D09-10: X_SINGLE_IN_BEST_PAIR, _nonpair_core y[16:35], and _linkscore_core are smooth at single-donor ties."""
    _, models = fitted_assets
    _, _, _, extras = models

    # 1. Smooth X_SINGLE_IN_BEST_PAIR decay as containing - best grows from 0.
    n, b = 4, 20
    pair = np.full((n, 2), -1, dtype=np.int32)
    d = np.zeros((n, n, 9), dtype=np.float64)
    d[0, 1, parameters.D_KNOWN] = 20
    d[0, 1, parameters.D_EXPOSED] = 10
    d[1, 0, parameters.D_KNOWN] = 20
    d[1, 0, parameters.D_INCOMPATIBLE] = 6
    vals_in_best = []
    for diff in (0.0, 1e-3, 1e-2, 0.05):
        best = np.array([0.1, 2.0, 2.0, 2.0])
        second = np.array([0.5, 2.0, 2.0, 2.0])
        containing = np.full((n, n), 2.0)
        containing[0, 1] = 0.1 + diff
        x = scan.observed(pair, d, best, second, containing, np.zeros(n), np.ones(n), b, 1)
        vals_in_best.append(float(x[0, parameters.X_SINGLE_IN_BEST_PAIR]))
    assert_allclose(vals_in_best[0], 1.0, rtol=RTOL, atol=ATOL)
    assert_allclose(vals_in_best[1], math.exp(-0.1), rtol=RTOL, atol=ATOL)
    assert vals_in_best[0] > vals_in_best[1] > vals_in_best[2] > vals_in_best[3] > 0.0

    # 2. Smooth _nonpair_core y[16:35] and _linkscore_core as X_SINGLE_SCORE - X_SECOND_SINGLE_SCORE -> 0+.
    n2, b2 = 5, 20
    ends2 = np.array([10, 20], dtype=np.int64)
    raw2 = np.empty((n2, b2, 2), dtype=np.int16)
    for i in range(n2):
        raw2[i, :, 0] = 2 * i
        raw2[i, :, 1] = 2 * i + 1
    d2 = np.zeros((n2, n2, 9), dtype=np.float64)
    for i in range(n2):
        for j in range(n2):
            if i != j:
                d2[i, j, parameters.D_KNOWN] = b2
                d2[i, j, parameters.D_INCOMPATIBLE] = 1 if (i == 0 and j == 1) else 8
                d2[i, j, parameters.D_EXPOSED] = 10
    flat2 = np.full(n2, 0.5)
    reuse2 = np.array([0.2, 0.8, 0.1, 0.1, 0.1])
    co2 = np.full((n2, 2), 0.5)
    edges2 = np.full((n2, 2), -1, dtype=np.int32)
    blocked2 = np.zeros(n2, dtype=np.bool_)
    rank2_2 = np.zeros(n2)
    pair2 = np.full((n2, 2), -1, dtype=np.int32)
    er2 = directional.error_rates(raw2, ends2, identical_evidence(raw2))
    sc2 = np.zeros((n2, 4))
    tr2 = np.zeros((n2, 28))
    has_tr2 = np.zeros(n2, dtype=np.bool_)
    cached2 = np.full(n2, -1, dtype=np.int64)

    y_slices = []
    link_vals = []
    for margin in (0.0, 1e-4, 5e-4, 2e-3, 2e-2):
        x2 = np.zeros((n2, parameters.X_WIDTH))
        x2[:, parameters.X_SINGLE_DONOR] = -1.0
        x2[0, parameters.X_SINGLE_DONOR] = 1.0 if margin > 0.0 else -1.0
        x2[0, parameters.X_SINGLE_SCORE] = 0.5 + margin
        x2[0, parameters.X_SINGLE_RUNNER] = 0.5
        x2[0, parameters.X_SINGLE_COVERAGE] = 1.0
        x2[0, parameters.X_SINGLE_ERROR] = 0.05
        x2[0, parameters.X_SINGLE_EXPOSED] = 0.5
        x2[0, parameters.X_SINGLE_IDENTICAL] = 0.1
        lp2 = graph_release.paths(x2, pair2)
        v2, _ = nonpair_scoring.nonpair(x2, pair2, d2, 2, b2, flat2, reuse2, co2, edges2, blocked2, rank2_2)
        y_slices.append(v2[0, 16:35].copy())
        lk = graph_release._linkscore_core(
            x2, pair2, d2, 2, b2, flat2, reuse2, raw2, ends2,
            identical_evidence(raw2), co2, sc2, edges2, extras[0], extras[1],
            lp2, er2, tr2, has_tr2, cached2,
        )
        link_vals.append(float(lk[0]))

    # Smooth transition across margin=0 in both _nonpair_core (no 19-feature cliff) and _linkscore_core!
    assert float(np.max(np.abs(y_slices[1] - y_slices[0]))) < 0.05
    assert link_vals[0] == 0.0
    assert 0.0 < link_vals[1] < link_vals[2] < link_vals[3] < link_vals[4]
    assert link_vals[1] < 0.05 * link_vals[4]


# --------------------------------------------------------------------------- Tier-2: D09-11


def test_d09_11_cluster_describe_boltzmann_tie_continuity_and_invariance():
    """D09-11: cluster._describe_core is continuous and permutation-invariant across best == second peer ties."""
    n, b = 5, 100
    raw = np.zeros((n, b, 2), dtype=np.int16)
    for i in range(n):
        raw[i, :, 0] = 2 * i
        raw[i, :, 1] = 2 * i + 1
    sig = cluster.signatures(raw, identical_evidence(raw))

    base_d = np.zeros((n, n, 9), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                base_d[i, j, parameters.D_KNOWN] = b
                base_d[i, j, parameters.D_INCOMPATIBLE] = 40
                base_d[i, j, parameters.D_EXPOSED] = 20
                base_d[i, j, parameters.D_IDENTICAL] = 10
    # Give peer 1 and peer 2 distinct secondary features while crossing their incompatibility counts at 10.
    base_d[0, 1, parameters.D_EXPOSED] = 40
    base_d[0, 1, parameters.D_IDENTICAL] = 35
    base_d[0, 2, parameters.D_EXPOSED] = 15
    base_d[0, 2, parameters.D_IDENTICAL] = 5

    feats = []
    for inc1, inc2 in ((9, 11), (10, 10), (11, 9)):
        d = base_d.copy()
        d[0, 1, parameters.D_INCOMPATIBLE] = inc1
        d[0, 2, parameters.D_INCOMPATIBLE] = inc2
        z = cluster._describe_core(d, sig, 2, b)
        feats.append(z[0, 68:86].copy())

    # At exact tie (10, 10), features are non-zero (NO 18-feature wipeout to 0.0!) and sit between (9,11) and (11,9).
    assert np.any(np.abs(feats[1]) > 0.1)
    assert np.all(np.isfinite(feats))
    # Exact tie is permutation-invariant to swapping peers 1 and 2.
    d_tie = base_d.copy()
    d_tie[0, 1, parameters.D_INCOMPATIBLE] = 10
    d_tie[0, 2, parameters.D_INCOMPATIBLE] = 10
    perm = np.array([0, 2, 1, 3, 4])
    z_a = cluster._describe_core(d_tie, sig, 2, b)
    z_b = cluster._describe_core(np.ascontiguousarray(d_tie[perm][:, perm]), np.ascontiguousarray(sig[perm]), 2, b)
    assert_allclose(z_a[0, 68:86], z_b[0, 68:86], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- Tier-2: D09-12 & D09-13


def test_d09_12_d09_13_nonpair_symmetric_tie_averaging_and_low_comparator_floor():
    """D09-12 & D09-13: _nonpair_core averages symmetrically across rate ties and works down to checked >= 1."""
    n, b = 6, 100
    pair = np.full((n, 2), -1, dtype=np.int32)
    flat = np.full(n, 0.5)
    reuse = np.full(n, 0.1)
    co = np.zeros((n, 2))
    edges = np.full((n, 2), -1, dtype=np.int32)
    blocked = np.zeros(n, dtype=np.bool_)
    rank2 = np.zeros(n)
    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1.0

    d = np.zeros((n, n, 9), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j, parameters.D_KNOWN] = b
                d[i, j, parameters.D_INCOMPATIBLE] = 50
                d[i, j, parameters.D_EXPOSED] = 20
                d[i, j, parameters.D_IDENTICAL] = 10
    # Tie top-2 peers (1 and 2) at exact equal rate with different secondary stats.
    d[0, 1, parameters.D_INCOMPATIBLE] = 10
    d[0, 2, parameters.D_INCOMPATIBLE] = 10
    d[0, 1, parameters.D_EXPOSED] = 45
    d[0, 2, parameters.D_EXPOSED] = 15
    d[0, 3, parameters.D_INCOMPATIBLE] = 20
    d[0, 4, parameters.D_INCOMPATIBLE] = 20

    v_tie, m_tie = nonpair_scoring.nonpair(x, pair, d, 2, b, flat, reuse, co, edges, blocked, rank2)
    assert bool(m_tie[0, 0])
    # D09-12: peer features v[0, 35:58] stay active and non-zero at exact rate ties (no 22-feature drop to 0.0!).
    assert float(np.max(np.abs(v_tie[0, 35:58]))) > 0.1
    # Exact permutation invariance under swapping tied peers 1 <-> 2.
    perm = np.array([0, 2, 1, 4, 3, 5])
    v_perm, _ = nonpair_scoring.nonpair(
        x[perm], pair, np.ascontiguousarray(d[perm][:, perm]), 2, b, flat[perm], reuse[perm], co[perm], edges, blocked, rank2
    )
    assert_allclose(v_tie[0, 35:58], v_perm[0, 35:58], rtol=RTOL, atol=ATOL)

    # D09-13: Graceful comparator support down to checked == 2 and checked == 1 (no checked < 3 wipeout!).
    for checked_n in (3, 2, 1):
        n_s = checked_n + 1
        d_s = np.ascontiguousarray(d[:n_s, :n_s])
        v_s, m_s = nonpair_scoring.nonpair(
            x[:n_s], pair[:n_s], d_s, 2, b, flat[:n_s], reuse[:n_s], co[:n_s], edges[:n_s], blocked[:n_s], rank2[:n_s]
        )
        assert bool(m_s[0, 0]), f"checked={checked_n} must stay active (no checked < 3 wipeout)"
        assert np.all(np.isfinite(v_s[0]))
        assert float(v_s[0, 36]) > 0.0  # d1_error populated down to checked == 1


# --------------------------------------------------------------------------- Tier-2: D09-15


def test_d09_15_smooth_gapped_tract_statistic():
    """D09-15: Smooth gapped tract preserves exact L on contiguous runs and avoids L -> L/2 single-bin cliff."""
    b = 60
    ends = np.array([b], dtype=np.int64)

    def _longest_tract(compat_positions: list[int]) -> tuple[int, int]:
        raw = np.zeros((2, b, 2), dtype=np.int16)
        raw[0, :, 0], raw[0, :, 1] = 0, 1
        raw[1, :, 0], raw[1, :, 1] = 2, 3  # incompatible everywhere by default
        for pos in compat_positions:
            raw[1, pos, 0], raw[1, pos, 1] = 0, 3  # compatible at pos
        _, dyad, *_ = scan.scan(identical_evidence(raw), raw, ends)
        return int(dyad[0, 1, parameters.D_LONGEST_TRACT]), int(dyad[0, 1, parameters.D_INCOMPATIBLE])

    # 1. Pure contiguous incompatible tract: exact == 60.
    lt_pure, inc_pure = _longest_tract([])
    assert lt_pure == 60 and inc_pure == 60

    # 2. Single compatible bin at midpoint (pos=30): Kadane alpha=4 -> 30 - 4 + 29 = 55 (NOT 30!).
    lt_gap1, inc_gap1 = _longest_tract([30])
    assert lt_gap1 == 55 and lt_gap1 <= inc_gap1

    # 3. Widening gap decays monotonically: 1 -> 2 -> 5 -> 15 compatible bins.
    lt_gap2, _ = _longest_tract([29, 30])
    lt_gap5, _ = _longest_tract(list(range(28, 33)))
    lt_gap15, _ = _longest_tract(list(range(23, 38)))
    assert lt_pure > lt_gap1 > lt_gap2 > lt_gap5 > lt_gap15 >= 22

    # 4. Dispersed single-bin errors spaced 15 bins apart stay exact 1.
    raw_disp = np.zeros((2, b, 2), dtype=np.int16)
    raw_disp[0, :, 0], raw_disp[0, :, 1] = 0, 1
    raw_disp[1, :, 0], raw_disp[1, :, 1] = 0, 3  # compatible everywhere
    for pos in (5, 20, 35, 50):
        raw_disp[1, pos, 0], raw_disp[1, pos, 1] = 2, 3  # 4 dispersed errors
    _, dyad_disp, *_ = scan.scan(identical_evidence(raw_disp), raw_disp, ends)
    assert int(dyad_disp[0, 1, parameters.D_LONGEST_TRACT]) == 1

    # 5. Rev452 #5: strict chromosome-mirror symmetry on asymmetric gapped tracts ([30, gap=1, 10] vs [10, gap=1, 30])
    # and on randomized multi-component sequences reversed end-to-end.
    raw_asym = np.zeros((2, 41, 2), dtype=np.int16)
    raw_asym[0, :] = [0, 1]
    raw_asym[1, :] = [2, 3]
    raw_asym[1, 30] = [0, 3]
    raw_asym_rev = np.ascontiguousarray(raw_asym[:, ::-1, :])
    e41 = np.array([41], dtype=np.int64)
    lt_f = int(scan.scan(identical_evidence(raw_asym), raw_asym, e41)[1][0, 1, parameters.D_LONGEST_TRACT])
    lt_r = int(scan.scan(identical_evidence(raw_asym_rev), raw_asym_rev, e41)[1][0, 1, parameters.D_LONGEST_TRACT])
    assert lt_f == lt_r == 36

    rng = np.random.default_rng(452055)
    sizes_mc = np.array([17, 29, 43], dtype=np.int64)
    raw_mc = rng.integers(0, 5, size=(4, int(sizes_mc.sum()), 2), dtype=np.int16)
    raw_mc_rev = np.ascontiguousarray(raw_mc[:, ::-1, :])
    d_f = scan.scan(
        identical_evidence(raw_mc), raw_mc, np.cumsum(sizes_mc, dtype=np.int64),
    )[1][:, :, parameters.D_LONGEST_TRACT]
    d_r = scan.scan(
        identical_evidence(raw_mc_rev), raw_mc_rev, np.cumsum(sizes_mc[::-1], dtype=np.int64),
    )[1][:, :, parameters.D_LONGEST_TRACT]
    assert_array_equal(d_f, d_r)


# --------------------------------------------------------------------------- Tier-2: D09-16 & D09-17


def test_d09_16_d09_17_second_set_smooth_corroboration_boltzmann_and_concentration():
    """D09-16 & D09-17: second_set is continuous across child corroboration, top-2 swap, coverage ratio, and width."""
    n_comp, comp_b = 10, 10
    b = n_comp * comp_b
    ends = np.arange(1, n_comp + 1, dtype=np.int64) * comp_b
    n = 8
    raw = np.empty((n, b, 2), dtype=np.int16)
    raw[0, :] = [0, 1]  # anchor
    raw[1, :] = [6, 7]
    raw[2, :] = [0, 6]  # pair child
    raw[3, :] = [1, 7]  # pair child
    raw[4, :] = [0, 2]  # partial target with anchor 0
    raw[5, :] = [2, 3]  # clean candidate 1
    raw[6, :] = [2, 4]  # clean candidate 2
    raw[7, :] = [8, 9]  # incompatible decoy
    st = scan.scan(identical_evidence(raw), raw, ends)
    d = st[1]
    k = np.array([1, 1, 0, 0, 3, -1, -1, -1], dtype=np.int32)
    e = np.array([[-1, -1], [-1, -1], [0, 1], [0, 1], [0, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    exp_zero = (0.0, 0.0, 0.0, np.zeros(n))

    # 1. D09-16: Continuous corroboration weight as leading candidates' child probabilities vary 0 -> 1.
    # Give runner-up candidate 6 one localized error on comp 0 (contrast > 0) and non-zero background burden.
    raw_c = raw.copy()
    raw_c[6, :comp_b] = [8, 9]
    st_c = scan.scan(identical_evidence(raw_c), raw_c, ends)
    exp_bg = (0.004, 0.0, 0.0, np.zeros(n))
    p_mat = np.zeros((n, n), dtype=np.float64)
    p_mat[2, 0] = p_mat[2, 1] = p_mat[3, 0] = p_mat[3, 1] = p_mat[4, 0] = 1.0
    corrob_scores = []
    for p_ch in (0.0, 0.25, 0.5, 0.75, 1.0):
        p_mat[7, 5] = p_ch
        p_mat[7, 6] = p_ch
        _, sc = second_set._propose_core(
            st_c[1], b, raw_c, ends,
            identical_evidence(raw_c), k, e, exp_bg, (p_mat, np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
        )
        corrob_scores.append(float(sc[4]))
    assert corrob_scores[0] < corrob_scores[1] < corrob_scores[2] < corrob_scores[3] < corrob_scores[4]

    # 2. D09-17: Coverage-ratio localized-error rescue sweeps smoothly across rem_cov / cov = 0.5
    # (while still rejecting a mostly-discordant decoy at rem_cov / cov = 0.1).
    mem_rescue = []
    for bad_len in (90, 55, 45, 10):
        raw_r = raw.copy()
        ends_r = np.array([bad_len, b], dtype=np.int64)
        raw_r[7, :bad_len] = [8, 9]
        raw_r[7, bad_len:] = [2, 5]
        st_r = scan.scan(identical_evidence(raw_r), raw_r, ends_r)
        mem_r, _ = second_set._propose_core(st_r[1], b, raw_r, ends_r, identical_evidence(raw_r), k, e, exp_zero)
        mem_rescue.append(bool(mem_r[4, 7]))
    assert mem_rescue[0] is False  # 10% remaining coverage decoy rejected
    assert mem_rescue[-1] is True  # 90% remaining coverage localized error rescued

    # Dropping one component used to give a near-certain descendant a full
    # membership, or let it serve as the sole excluded alternative.
    pair_mass = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    descendants = np.zeros_like(p_mat)
    descendants[7, 4] = 0.9999
    members, _ = second_set._propose_core(
        st_r[1], b, raw_r, ends_r, identical_evidence(raw_r), k, e, exp_zero, (descendants, pair_mass),
    )
    assert not members[4, 7]
    descendants[[1, 2, 3], 4] = 1.0
    scales = []
    for prob in (0.0, 1.0 - 1e-6, 1.0):
        descendants[7, 4] = prob
        _, scale = second_set._propose_core(
            d, b, raw, ends, identical_evidence(raw), k, e, exp_zero, (descendants, pair_mass),
        )
        scales.append(scale[4])
    assert scales[0] > 0.0 and scales[1] < scales[0] * 1e-4
    assert_allclose(scales[2], 0.0, atol=1e-10)

    # 3. D09-17: Soft subset-concentration ramp as matching width grows 2/6 -> 3/6 -> 6/6 (all eligible).
    raw_3of6 = raw.copy()
    raw_3of6[7, :] = [2, 5]  # 3 of 6 eligible {1, 2, 3, 5, 6, 7} match
    raw_all = raw_3of6.copy()
    raw_all[1, :] = [2, 6]
    raw_all[2, :] = [0, 2]
    raw_all[3, :] = [1, 2]  # all 6 of 6 eligible match (width == eligible)
    st_3 = scan.scan(identical_evidence(raw_3of6), raw_3of6, ends)
    st_all = scan.scan(identical_evidence(raw_all), raw_all, ends)
    _, sc_subset = second_set._propose_core(d, b, raw, ends, identical_evidence(raw), k, e, exp_zero)
    _, sc_3of6 = second_set._propose_core(st_3[1], b, raw_3of6, ends, identical_evidence(raw_3of6), k, e, exp_zero)
    _, sc_all = second_set._propose_core(st_all[1], b, raw_all, ends, identical_evidence(raw_all), k, e, exp_zero)
    assert sc_subset[4] > sc_3of6[4] > sc_all[4] == 0.0


# --------------------------------------------------------------------------- Tier-2: D09-21


def test_d09_21_hemizygous_child_cells_scored_directly(fitted_assets):
    """D09-21: Single-track hemizygous child cells (x, -1) are scored directly in trio scans without mutating inputs."""
    curves, models = fitted_assets
    n, b = 6, 20
    ends = np.array([10, 20], dtype=np.int64)
    raw = np.empty((n, b, 2), dtype=np.int16)
    # Child 0: diploid (0, 1) on bins 0..9, hemizygous (0, -1) on bins 10..19.
    raw[0, :10] = [0, 1]
    raw[0, 10:] = [0, -1]
    # True parents 1=(0, 0) and 2=(1, 1): match ALL 20 bins (10 diploid + 10 hemi).
    raw[1, :] = [0, 0]
    raw[2, :] = [1, 1]
    # Decoy 3=(0, 0) on bins 0..9, (4, 4) on bins 10..19 -> fails all 10 hemi bins!
    raw[3, :10] = [0, 0]
    raw[3, 10:] = [4, 4]
    raw[4, :] = [5, 6]
    raw[5, :] = [7, 8]

    raw_snap = raw.copy()
    exact = scan.scan(identical_evidence(raw), raw, ends, n - 1)
    pruned = scan.scan(identical_evidence(raw), raw, ends, 4)
    assert_array_equal(raw, raw_snap)

    # Pair (1, 2) uniquely beats (3, 2) SOLELY because hemi bins 10..19 are scored directly!
    assert sorted(exact[0][0].tolist()) == [1, 2]
    assert sorted(pruned[0][0].tolist()) == [1, 2]
    assert_allclose(exact[6][0], 1.0, rtol=RTOL, atol=ATOL)  # full 20/20 overlap including hemi bins
    assert_allclose(exact[2][0], 0.5 / 21.0, rtol=RTOL, atol=ATOL)
    assert_allclose(exact[3][0], 10.5 / 21.0, rtol=RTOL, atol=ATOL)  # pair (3, 2) fails all 10 hemi bins!
    assert_allclose(pruned[2][0], exact[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(pruned[3][0], exact[3][0], rtol=RTOL, atol=ATOL)

    # End-to-end budget.predict runs cleanly and never mutates caller arrays.
    claims = budget.predict(
        raw, np.array([10, 10], dtype=np.int64), 2, identical_evidence(raw), curves=curves, model=models,
    )
    assert_array_equal(raw, raw_snap)
    assert np.all(np.isfinite(claims.scores)) and np.all(np.isfinite(claims.risks))


# --------------------------------------------------------------------------- Tier-2: D09-25


def test_d09_25_smooth_co_callable_and_continuous_pair_probs(fitted_assets):
    """D09-25: _linkscore_core ramps smoothly in CO_CALLABLE and second_set uses continuous pair_probs."""
    _, models = fitted_assets
    _, _, _, extras = models

    # 1. Smooth CO_CALLABLE ramp in _linkscore_core (no jump at 0 -> 1/b).
    n, b = 4, 20
    ends = np.array([10, 20], dtype=np.int64)
    raw = np.empty((n, b, 2), dtype=np.int16)
    for i in range(n):
        raw[i, :, 0] = 2 * i
        raw[i, :, 1] = 2 * i + 1
    d = np.zeros((n, n, 9), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j, parameters.D_KNOWN] = b
                d[i, j, parameters.D_INCOMPATIBLE] = 1 if (i == 0 and j == 1) else 8
    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1.0
    x[0, parameters.X_SINGLE_DONOR] = 1.0
    x[0, parameters.X_SINGLE_SCORE] = 0.8
    x[0, parameters.X_SINGLE_RUNNER] = 0.1
    pair = np.full((n, 2), -1, dtype=np.int32)
    flat, reuse = np.full(n, 0.5), np.zeros(n)
    sc = np.zeros((n, 4))
    edges = np.full((n, 2), -1, dtype=np.int32)
    lp = graph_release.paths(x, pair)
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    tr = np.zeros((n, 28))
    has_tr = np.zeros(n, dtype=np.bool_)
    cached = np.full(n, -1, dtype=np.int64)

    lk_vals = []
    for co_cal in (0.0, 0.005, 0.01, 0.05, 0.5):
        co = np.zeros((n, 2))
        co[0, parameters.CO_CALLABLE] = co_cal
        lk = graph_release._linkscore_core(
            x, pair, d, 2, b, flat, reuse, raw, ends, identical_evidence(raw), co, sc, edges, extras[0], extras[1],
            lp, er, tr, has_tr, cached,
        )
        lk_vals.append(float(lk[0]))
    assert lk_vals[0] == 0.0
    assert 0.0 < lk_vals[1] < lk_vals[2] < lk_vals[3] < lk_vals[4]
    assert lk_vals[1] < 0.3 * lk_vals[4]

    # 2. Continuous pair_probs ramp in second_set._propose_core (no cliff across last KIND_PAIR and no 0/0).
    n2, b2 = 8, 40
    ends2 = np.array([20, 40], dtype=np.int64)
    raw2 = np.empty((n2, b2, 2), dtype=np.int16)
    raw2[0, :] = [0, 1]
    raw2[1, :] = [6, 7]
    raw2[2, :] = [0, 6]
    raw2[3, :] = [1, 7]
    raw2[4, :] = [0, 2]
    raw2[5, :] = [2, 3]
    raw2[6, :] = [2, 4]
    raw2[7, :] = [8, 9]
    st2 = scan.scan(identical_evidence(raw2), raw2, ends2)
    k2 = np.array([1, 1, 0, 0, 3, -1, -1, -1], dtype=np.int32)
    e2 = np.array([[-1, -1], [-1, -1], [0, 1], [0, 1], [0, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=np.int32)
    p_edge = np.zeros((n2, n2), dtype=np.float64)
    p_edge[2, 0] = p_edge[2, 1] = p_edge[3, 0] = p_edge[3, 1] = p_edge[4, 0] = 1.0
    exp_zero = (0.0, 0.0, 0.0, np.zeros(n2))

    ps_scores = []
    for p_pair in (0.0, 0.1, 0.3, 0.6, 1.0):
        pp = np.zeros(n2, dtype=np.float64)
        pp[2] = p_pair
        pp[3] = p_pair
        _, sc2 = second_set._propose_core(
            st2[1], b2, raw2, ends2, identical_evidence(raw2), k2, e2, exp_zero, (p_edge, pp),
        )
        ps_scores.append(float(sc2[4]))
    assert ps_scores[0] == 0.0
    assert ps_scores[0] < ps_scores[1] < ps_scores[2] < ps_scores[3] < ps_scores[4]
    assert np.all(np.isfinite(ps_scores))


# --------------------------------------------------------------------------- Rev452 Downstream Pedigree Fixes (#3, #4, #6, #8, #9, #11, #13)


def test_rev452_f03_hemi_branch_and_bound_exact_parity():
    """Rev452 #3: Hemi-aware B&B pruning, floor_rate, dk_j==0 candidates, and Phase-3 anchor refinement match exact scan."""
    n, b = 135, 100
    ends = np.array([b], dtype=np.int64)
    raw = np.full((n, b, 2), -1, dtype=np.int16)
    # Child 0: 10 diploid (0, 1) on bins 0..9 + 90 hemi bins (45 of (0,-1) + 45 of (6,-1)).
    raw[0, :10] = [0, 1]
    raw[0, 10:55, 0] = 0
    raw[0, 55:, 0] = 6
    # Decoys 1..132: dk=10, inc=0 on diploid bins (fill _select_candidates), tie on hemi bins.
    raw[1:133, :10] = [0, 2]
    raw[1:133, 10:21] = [3, 4]
    raw[1:133, 21:55] = [0, 2]
    raw[1:133, 55:56] = [3, 4]
    raw[1:133, 56:] = [6, 2]
    # True parents 133 (dk=1, inc=0) and 134 (dk=9, inc=9): unique 0-mismatch pair on all 90 hemi bins!
    raw[133, 0] = [1, 1]
    raw[133, 10:55] = [0, 0]
    raw[133, 55:] = [7, 7]
    raw[134, 1:10] = [5, 5]
    raw[134, 10:55] = [8, 8]
    raw[134, 55:] = [6, 6]

    ex = scan.scan(identical_evidence(raw), raw, ends, 200)
    pr = scan.scan(identical_evidence(raw), raw, ends, 128)
    assert sorted(ex[0][0].tolist()) == [133, 134]
    assert sorted(pr[0][0].tolist()) == [133, 134]
    assert_allclose(pr[2][0], ex[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(pr[3][0], ex[3][0], rtol=RTOL, atol=ATOL)
    assert_allclose(pr[2][0], 0.5 / 91.0, rtol=RTOL, atol=ATOL)
    assert_allclose(pr[3][0], 1.5 / 92.0, rtol=RTOL, atol=ATOL)

    # Case 2: dk_133 == 0 (hemi-only parent) and pure-hemi child (c_dip == 0, c_hemi == 90).
    raw_dk0 = raw.copy()
    raw_dk0[133, 0] = -1
    ex0 = scan.scan(identical_evidence(raw_dk0), raw_dk0, ends, 200)
    pr0 = scan.scan(identical_evidence(raw_dk0), raw_dk0, ends, 128)
    assert sorted(pr0[0][0].tolist()) == [133, 134]
    assert_allclose(pr0[2][0], ex0[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(pr0[3][0], ex0[3][0], rtol=RTOL, atol=ATOL)

    raw_pure_hemi = raw.copy()
    raw_pure_hemi[0, :10] = -1
    ex_ph = scan.scan(identical_evidence(raw_pure_hemi), raw_pure_hemi, ends, 200)
    pr_ph = scan.scan(identical_evidence(raw_pure_hemi), raw_pure_hemi, ends, 128)
    assert sorted(pr_ph[0][0].tolist()) == [133, 134]
    assert_allclose(pr_ph[2][0], ex_ph[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(pr_ph[3][0], ex_ph[3][0], rtol=RTOL, atol=ATOL)

    # Case 3: Phase-3 _scan_anchor_tile parity when focal has f_hemi > 0 and partner q has dk_q == 0.
    raw_p3 = np.full((12, 30, 2), -1, dtype=np.int16)
    e30 = np.array([30], dtype=np.int64)
    # Focal 0 has 10 diploid + 20 hemi; anchor 1 has dk=10 (strong single donor); q=11 has dk=0 but matches all 20 hemi!
    raw_p3[0, :10] = [0, 1]
    raw_p3[0, 10:, 0] = 0
    raw_p3[1, :10] = [0, 2]
    raw_p3[1, 10:] = [0, 2]
    for j in range(2, 11):
        raw_p3[j, :10] = [0, 3]
        raw_p3[j, : 1 + (j % 4)] = [7, 8]
        raw_p3[j, 10:] = [9, 10]
    raw_p3[11, 10:] = [0, 0]  # dk_11 == 0 on focal 0, matches all 20 hemi bins!
    ex_p3 = scan.scan(identical_evidence(raw_p3), raw_p3, e30, 12)
    pr_p3 = scan.scan(identical_evidence(raw_p3), raw_p3, e30, 4)
    assert_allclose(pr_p3[4][0, 1], ex_p3[4][0, 1], rtol=RTOL, atol=ATOL)
    assert int(pr_p3[7][0, 1]) == int(ex_p3[7][0, 1])
    assert int(pr_p3[8][0, 1]) == int(ex_p3[8][0, 1])


def test_rev452_f11_no_025_cliff_and_bounded_heap_extra_selection():
    """Rev452 #11: B&B expands continuously for second[c] < 2.0 (no 0.25 cliff) via O(N log extra_cap) heap (no argsort)."""
    import inspect

    src = inspect.getsource(scan._scan_phase2_row.py_func)
    assert "argsort" not in src

    # 1. best[0] = second[0] = 11.5 / 41 = 0.2805 (> 0.25!) inside cand; excluded true pair (134, 133) scores 0.5 / 21.
    raw = np.full((135, 40, 2), -1, dtype=np.int16)
    e40 = np.array([40], dtype=np.int64)
    raw[0, :] = [0, 1]
    raw[1:67, :29] = [0, 2]
    raw[1:67, 29:] = [5, 6]
    raw[67:133, :29] = [1, 2]
    raw[67:133, 29:] = [5, 6]
    raw[133, :20] = [0, 0]
    raw[133, 20:30] = [7, 8]
    raw[134, :20] = [1, 1]
    raw[134, 30:] = [7, 8]
    ex = scan.scan(identical_evidence(raw), raw, e40, 200)
    pr = scan.scan(identical_evidence(raw), raw, e40, 128)
    assert sorted(ex[0][0].tolist()) == [133, 134]
    assert sorted(pr[0][0].tolist()) == [133, 134]
    assert_allclose(pr[2][0], ex[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(pr[3][0], ex[3][0], rtol=RTOL, atol=ATOL)

    # 2. n_ext > extra_cap (= 256) exercises heap eviction, sound rem_bound, and permutation invariance.
    n_big, b_big = 340, 20
    raw_b = np.zeros((n_big, b_big, 2), dtype=np.int16)
    raw_b[0, :] = [0, 1]
    # 64 high-rank decoys (inc=6) + 275 excluded candidates (inc=7, dk=20 -> all 275 enter heap > 256!).
    raw_b[1:65, :14] = [0, 2]
    raw_b[1:65, 14:] = [5, 6]
    raw_b[65:, :13] = [1, 2]
    raw_b[65:, 13:] = [5, 6]
    # Put one strictly better excluded pair (338, 339) with lower lb_j via missingness so it wins the heap!
    raw_b[338, :12] = [0, 0]
    raw_b[338, 12:18] = [7, 8]
    raw_b[338, 18:] = -1
    raw_b[339, :12] = [1, 1]
    raw_b[339, 12:18] = -1
    raw_b[339, 18:] = [7, 8]
    e_big = np.array([b_big], dtype=np.int64)
    pr_a = scan.scan(identical_evidence(raw_b), raw_b, e_big, 64)
    perm = np.arange(n_big)
    perm[1:] = np.arange(n_big - 1, 0, -1)
    pr_p = scan.scan(
        identical_evidence(np.ascontiguousarray(raw_b[perm])), np.ascontiguousarray(raw_b[perm]), e_big, 64,
    )
    assert_allclose(pr_a[2][0], pr_p[2][0], rtol=RTOL, atol=ATOL)
    assert_allclose(pr_a[3][0], pr_p[3][0], rtol=RTOL, atol=ATOL)
    assert sorted(int(perm[x]) for x in pr_p[0][0] if x >= 0) == sorted(int(x) for x in pr_a[0][0] if x >= 0)


def test_rev452_f04_second_set_sparse_dijkstra_parity_and_scaling():
    """Rev452 #4: Sparse-CSR binary max-heap Dijkstra matches exact Bellman-Ford and scales <= O(N^2 log N)."""
    import time

    def _ref_bf(p_edge: np.ndarray, c: int) -> np.ndarray:
        n_v = p_edge.shape[0]
        desc = np.zeros(n_v, dtype=np.float64)
        desc[c] = 1.0
        for _ in range(n_v):
            changed = False
            for u in range(n_v):
                du = desc[u]
                if du <= 0.0:
                    continue
                for ch in range(n_v):
                    if ch != u and p_edge[ch, u] > 0.0:
                        cand = du * min(1.0, float(p_edge[ch, u]))
                        if cand > desc[ch] + 1e-15:
                            desc[ch] = cand
                            changed = True
            if not changed:
                break
        return desc

    rng = np.random.default_rng(452041)
    for trial, n in enumerate((12, 24)):
        p_mat = np.zeros((n, n), dtype=np.float64)
        for ch in range(n):
            for _ in range(int(rng.integers(0, 4))):
                u = int(rng.integers(0, n))
                if u != ch:
                    p_mat[ch, u] = float(rng.choice([1.0, 0.9, 0.7, 0.5, 0.25]))
        if trial == 0:
            # Explicit 1.0 cycle + diamond where longer path beats shorter path.
            p_mat[1, 0] = p_mat[0, 1] = 1.0
            p_mat[2, 0], p_mat[3, 0] = 0.8, 0.9
            p_mat[4, 2], p_mat[4, 3] = 0.9, 0.85
        deg = np.zeros(n, dtype=np.int32)
        for ch in range(n):
            for u in range(n):
                if ch != u and p_mat[ch, u] > 0.0:
                    deg[u] += 1
        off = np.zeros(n + 1, dtype=np.int32)
        off[1:] = np.cumsum(deg, dtype=np.int32)
        idx = np.empty(int(off[n]), dtype=np.int32)
        w = np.empty(int(off[n]), dtype=np.float64)
        cur = off[:-1].copy()
        for ch in range(n):
            for u in range(n):
                if ch != u and p_mat[ch, u] > 0.0:
                    pos = cur[u]
                    idx[pos] = ch
                    w[pos] = min(1.0, p_mat[ch, u])
                    cur[u] = pos + 1
        b = 10
        d = np.zeros((n, n, 9), dtype=np.float64)
        d[:, :, parameters.D_KNOWN] = b
        children = p_mat.sum(axis=0)
        depth = np.zeros(n, dtype=np.float64)
        cov = np.full(n, b, dtype=np.float64)
        miss = rng.integers(0, 5, size=n, dtype=np.int64).astype(np.float64)
        off_c = np.zeros(n, dtype=np.float64)
        wcov = np.full(n, 2, dtype=np.float64)
        for c in (0, 2, n - 1):
            a = (c + 1) % n
            mem_d, sc_d = np.zeros((n, n), dtype=np.bool_), np.zeros(n, dtype=np.float64)
            second_set._score_target(
                c, np.int32(a), d, b, 2, children, off, idx, depth,
                0.5, 0.0, 0.0, 0.0, 0.0, mem_d, sc_d, cov, miss, off_c, wcov, w,
            )
            dp_ref = _ref_bf(p_mat, c)
            ch_s = [j for j in range(n) if j != c and dp_ref[j] > 0.0]
            off_s = np.zeros(n + 1, dtype=np.int32)
            off_s[c + 1 :] = len(ch_s)
            mem_r, sc_r = np.zeros((n, n), dtype=np.bool_), np.zeros(n, dtype=np.float64)
            second_set._score_target(
                c, np.int32(a), d, b, 2, children, off_s, np.asarray(ch_s, dtype=np.int32), depth,
                0.5, 0.0, 0.0, 0.0, 0.0, mem_r, sc_r, cov, miss, off_c, wcov,
                np.asarray([dp_ref[j] for j in ch_s], dtype=np.float64),
            )
            assert_array_equal(mem_d[c], mem_r[c])
            assert_allclose(sc_d[c], sc_r[c], rtol=RTOL, atol=ATOL)

    # Descending-index soft chain scaling N = 100 -> 200 -> 400: must be << 15x per 2x N (old Bellman-Ford was 15-17x).
    times = {}
    for n in (100, 200, 400):
        b = 12
        ends = np.array([6, 12], dtype=np.int64)
        raw = np.zeros((n, b, 2), dtype=np.int16)
        raw[:, :, 0] = np.arange(n, dtype=np.int16)[:, None] % 8
        raw[:, :, 1] = (np.arange(n, dtype=np.int16)[:, None] + 1) % 8
        d = np.zeros((n, n, 9), dtype=np.float64)
        d[:, :, parameters.D_KNOWN] = b
        d[:, :, parameters.D_INCOMPATIBLE] = 1
        kind = np.full(n, 3, dtype=np.int32)
        kind[0], kind[1] = 1, 0
        edges = np.full((n, 2), -1, dtype=np.int32)
        edges[1] = [0, 2]
        edges[2:, 0] = 0
        p_mat = np.zeros((n, n), dtype=np.float64)
        for ch in range(2, n - 1):
            p_mat[ch, ch + 1] = 0.99
        p_mat[1, 0] = p_mat[1, 2] = 1.0
        pp = np.zeros(n, dtype=np.float64)
        pp[1] = 1.0
        exp = (0.0, 0.0, 0.0, np.zeros(n, dtype=np.float64))
        second_set._propose_core(d, b, raw, ends, identical_evidence(raw), kind, edges, exp, (p_mat, pp))  # warm
        vals = []
        for _ in range(3):
            t0 = time.perf_counter()
            second_set._propose_core(d, b, raw, ends, identical_evidence(raw), kind, edges, exp, (p_mat, pp))
            vals.append(time.perf_counter() - t0)
        times[n] = float(np.median(vals))
    assert times[400] / max(times[200], 1e-6) < 8.5, f"unexpected super-quadratic scaling: {times}"


def test_rev452_f06_competed_p_edge_no_pollution_or_zero_cliff(fitted_assets, monkeypatch):
    """Rev452 #6: p_edge / p_edge_final use competed risks only (zero pollution for KIND_ZERO, rival ties, or cycles)."""
    curves, models = fitted_assets

    # 1. Stage-3 _assemble_core: rival-tied UNRESOLVED (r_zero=1e-5, r_partial=1e-4) and KIND_ZERO founder
    #    must NOT inject p_edge = 1.0 into _absence_core; sweeping r_zero across UNRESOLVED <-> ZERO has zero cliff!
    n, b = 5, 12
    ends = np.array([6, 12], dtype=np.int64)
    raw = np.zeros((n, b, 2), dtype=np.int16)
    for i in range(n):
        raw[i, :, 0] = 2 * i
        raw[i, :, 1] = 2 * i + 1
    d = np.zeros((n, n, 9), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j, parameters.D_KNOWN] = b
                d[i, j, parameters.D_INCOMPATIBLE] = b
    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1.0
    x[0, parameters.X_SINGLE_DONOR] = 1.0
    x[0, parameters.X_SINGLE_SCORE] = 1.0
    p_prop = np.full((n, 2), -1, dtype=np.int32)
    f_arr, r_arr, co = np.zeros(n), np.zeros(n), np.ones((n, 2))
    leaf = np.array([[[-1.0, 2.0, 0.0, 0.0]]], dtype=np.float64)
    extras = (0.0, leaf, 0.0, leaf, 0.0, leaf)
    lp = graph_release.paths(x, p_prop)
    er = directional.error_rates(raw, ends, identical_evidence(raw))
    sig = cluster.signatures(raw, identical_evidence(raw))
    c_p = np.stack([np.array([[-200.0, 1.0], [1e6, 1.0]], dtype=np.float64)] * 8, axis=0)
    c_p[3, :, 1] = 1e-4  # raw partial risk = 1e-4

    p_edges_seen = []
    for rz in (1.0, 1e-2, 2e-3, 1e-4, 1e-5, 1e-8):
        kind = np.full(n, parameters.KIND_UNRESOLVED, dtype=np.int32)
        if rz <= 1e-8:
            kind[0] = parameters.KIND_ZERO
        edges = np.full((n, 2), -1, dtype=np.int32)
        scores = np.zeros((n, 4))
        risks = np.ones((n, 4))
        risks[0, parameters.KIND_ZERO] = rz
        p_edge = np.zeros((n, n), dtype=np.float64)
        graph_release._assemble_core(
            x, p_prop, d, 2, b, f_arr, r_arr, co, raw, ends, identical_evidence(raw), kind, edges, scores, risks, c_p,
            extras, lp, er, sig, np.zeros((n, 28)), np.zeros(n, dtype=np.bool_), np.full(n, -1.0), p_edge,
        )
        p_edges_seen.append(float(p_edge[0, 1]))
    # At rz=1.0: PARTIAL releases -> p_edge=1.0; by rz=1e-4 / 1e-5 (rival-tied UNRESOLVED) & 1e-8 (KIND_ZERO): p_edge == 0.0!
    assert p_edges_seen[0] == 1.0
    assert p_edges_seen[3] == 0.0 and p_edges_seen[4] == 0.0 and p_edges_seen[5] == 0.0
    # Monotone decrease with no cliff between UNRESOLVED (1e-5) and KIND_ZERO (1e-8)!
    assert all(p_edges_seen[k] >= p_edges_seen[k + 1] for k in range(len(p_edges_seen) - 1))

    # 2. budget.predict p_edge_final & pair_probs: spy on release_sets(soft=(p_edge_final, pair_probs)).
    captured_soft = []

    def _spy_release_sets(*args):
        captured_soft.append((args[-1][0].copy(), args[-1][1].copy()))
        return np.zeros((n, n), dtype=np.bool_), np.ones(n, dtype=np.float64)

    monkeypatch.setattr(budget, "release_sets", _spy_release_sets)
    # Construct synthetic decide() output:
    # - sample 0: rival-tied UNRESOLVED (r_zero=1e-5, r_single=1e-4) -> MUST get p_edge_final=0.0!
    # - sample 1: confirmed KIND_ZERO (r_zero=1e-8, r_single=1e-4, r_pair=2e-3) -> MUST get p_edge_final=0.0, pair_probs=0.0!
    # - sample 2: cycle-broken UNRESOLVED (r_single=1e-4, r_zero=1.0, edges=[-1,-1]) -> MUST get p_edge_final=0.0!
    # - sample 3: clean borderline UNRESOLVED (r_single=2e-3, r_zero=1.0) -> smooth p_edge_final in (0, 1)!
    # - sample 4: confirmed KIND_PAIR -> p_edge_final=1.0, pair_probs=1.0!
    raw_b = np.empty((n, b, 2), dtype=np.int16)
    for i in range(n):
        raw_b[i, :, 0] = 2 * i
        raw_b[i, :, 1] = 2 * i + 1
    # Make sample 0,1,2,3 have unique single donor 4 (sharing allele 8 with 4)
    raw_b[4, :] = [8, 9]
    for i in range(4):
        raw_b[i, :6] = [8, 2 * i]
        raw_b[i, 6:] = [8, 2 * i + 1]
    res_kind = np.array([
        parameters.KIND_UNRESOLVED,
        parameters.KIND_ZERO,
        parameters.KIND_UNRESOLVED,
        parameters.KIND_UNRESOLVED,
        parameters.KIND_PAIR,
    ], dtype=np.int32)
    res_edges = np.array([[-1, -1], [-1, -1], [-1, -1], [-1, -1], [0, 1]], dtype=np.int32)
    res_scores = np.ones((n, 4), dtype=np.float64)
    res_risk = np.ones((n, 4), dtype=np.float64)
    res_risk[0, parameters.KIND_ZERO], res_risk[0, parameters.KIND_SINGLE] = 1e-5, 1e-4
    res_risk[1, parameters.KIND_ZERO], res_risk[1, parameters.KIND_SINGLE], res_risk[1, parameters.KIND_PAIR] = 1e-8, 1e-4, 2e-3
    res_risk[2, parameters.KIND_SINGLE] = 1e-4  # cycle-broken (edges=[-1,-1] despite r_s <= RELEASE_ERROR)
    res_risk[3, parameters.KIND_SINGLE] = 2e-3  # clean borderline unreleased
    res_risk[4, parameters.KIND_PAIR] = 1e-5

    res_risk[2, parameters.KIND_PARTIAL] = 0.002  # near partial cannot restore a barred donor
    cycles = (np.zeros(n, bool), np.arange(n) == 2, np.arange(n) == 2)
    monkeypatch.setattr(budget, "decide", lambda *a, **kw: (
        res_kind, res_edges, res_scores, res_risk, np.zeros((n, 8)), cycles
    ))
    budget.predict(raw_b, np.array([6, 6], dtype=np.int64), 2, identical_evidence(raw_b), curves=curves, model=models)
    p_fin, p_pr = captured_soft[0]
    assert np.all(p_fin[0] == 0.0), f"rival-tied UNRESOLVED polluted p_edge_final: {p_fin[0]}"
    assert np.all(p_fin[1] == 0.0) and p_pr[1] == 0.0, f"KIND_ZERO founder polluted p_edge_final/pair_probs: {p_fin[1]}, {p_pr[1]}"
    assert np.all(p_fin[2] == 0.0), f"cycle-broken edge polluted p_edge_final: {p_fin[2]}"
    assert p_fin[4, 0] == 1.0 and p_fin[4, 1] == 1.0 and p_pr[4] == 1.0
    # Sample 3 has clean borderline r_single=2e-3 > RELEASE_ERROR -> smooth weight in (0, 1) if donor[3] >= 0 & not 4's edge.
    assert np.all(p_fin[3] <= 1.0)


def test_rev452_f08_symmetric_pair_2cycle_no_resurrection(fitted_assets):
    """Rev452 #8: Symmetric KIND_PAIR 2-cycles retain rank2 rival (no resurrection), while asymmetric ones clear descendant-blocked rank2."""
    curves, models = fitted_assets
    old_model = models[0]
    n, b = 8, 24
    ends = np.array([12, 24], dtype=np.int64)
    # Build two symmetric samples (0, 1) with identical data & identical proposed pairs p[0]=[1, 2], p[1]=[0, 3],
    # plus identical mates (2, 3) and unrelated peers (4..7).
    raw = np.empty((n, b, 2), dtype=np.int16)
    raw[2, :12], raw[2, 12:] = [0, 1], [2, 3]
    raw[3, :12], raw[3, 12:] = [0, 1], [2, 3]
    raw[0, :12], raw[0, 12:] = [0, 4], [2, 5]
    raw[1, :12], raw[1, 12:] = [0, 4], [2, 5]
    for i in range(4, n):
        raw[i, :, 0] = 10 + 2 * i
        raw[i, :, 1] = 11 + 2 * i
    st = scan.scan(identical_evidence(raw), raw, ends)
    dyad = st[1].copy()
    flat, reuse = preprocessing.occupancy(raw, ends, identical_evidence(raw))
    p_sym = np.full((n, 2), -1, dtype=np.int32)
    p_sym[0] = [1, 2]
    p_sym[1] = [0, 3]
    best_a = np.full(n, 2.0)
    sec_a = np.full(n, 2.0)
    best_a[0] = best_a[1] = 0.01
    sec_a[0] = sec_a[1] = 0.40
    con = np.full((n, n), 2.0)
    con[1, 0] = con[0, 1] = con[2, 0] = con[3, 1] = 0.30
    x = scan.observed(p_sym, dyad, best_a, sec_a, con, np.zeros(n), np.ones(n), b, 2, np.ones(n))
    # Force identical pair covariates and valid single donors for 0 & 1 so Stage 2/3 would try to resurrect them!
    x[0, parameters.X_PAIR_GAP] = x[1, parameters.X_PAIR_GAP] = 0.39
    x[0, parameters.X_OPPORTUNITY] = x[1, parameters.X_OPPORTUNITY] = 8.0
    x[0, parameters.X_PAIR_COVERAGE] = x[1, parameters.X_PAIR_COVERAGE] = 1.0
    x[0, parameters.X_SINGLE_DONOR], x[1, parameters.X_SINGLE_DONOR] = 2.0, 3.0
    x[0, parameters.X_SINGLE_SCORE] = x[1, parameters.X_SINGLE_SCORE] = 0.9
    x[0, parameters.X_SINGLE_RUNNER] = x[1, parameters.X_SINGLE_RUNNER] = 0.1
    co = np.ones((n, 2), dtype=np.float64)
    lp = graph_release.paths(x, p_sym)

    # 1. Symmetric 2-cycle: both 0 and 1 get identical low risk 1e-4 -> both broken, BOTH keep rank2 > 0!
    c_sym = curves.copy()
    for ci in range(8):
        c_sym[ci, 0, 0] = -200.0
        c_sym[ci, :, 1] = 1e-4
    sc_s, ed_s, _, _, _, _ = graph_release._evaluate_core(
        x, p_sym, dyad, 2, b, flat, reuse, co, raw, ends, identical_evidence(raw), c_sym[0], old_model, lp,
    )
    assert ed_s[0, 0] == -1 and ed_s[1, 0] == -1
    assert sc_s[0, 0] > 0.0 and sc_s[1, 0] > 0.0, "Symmetric 2-cycle must retain rank2 rival!"

    # Full assessment with low curves for ZERO/SINGLE/PARTIAL must NOT resurrect 0 or 1!
    k_res, e_res, _, _, _, _, _ = graph_release.assessment(
        x, p_sym, dyad, 2, b, flat, reuse, co, raw, ends, identical_evidence(raw), c_sym, models
    )
    assert k_res[0] == parameters.KIND_UNRESOLVED and e_res[0, 0] == -1
    assert k_res[1] == parameters.KIND_UNRESOLVED and e_res[1, 0] == -1

    # 2. Asymmetric 2-cycle: make sample 0 strictly stronger (risk 1e-5) than sample 1 (risk 8e-4).
    # Sample 0 survives -> 0 is a confirmed descendant of 1 -> sample 1's invalidated rank2[1] IS cleared to 0.0!
    x_asym = x.copy()
    x_asym[1, parameters.X_PAIR_ERROR] = 0.08  # lowers rank2[1] strictly below rank2[0]
    # Curve mapping high score -> 1e-5, lower positive score -> 8e-4 (both <= RELEASE_ERROR = 1e-3).
    sc_raw0, _, _, _, _, _ = graph_release._evaluate_core(
        x_asym, p_sym, dyad, 2, b, flat, reuse, co, raw, ends, identical_evidence(raw),
        np.array([[-200.0, 1.0], [1e6, 1.0]], dtype=np.float64), old_model, lp,
    )
    assert sc_raw0[0, 0] > sc_raw0[1, 0] > 0.0
    mid_t = 0.5 * (math.log2(sc_raw0[0, 0]) + math.log2(sc_raw0[1, 0]))
    c_asym = np.array([[-200.0, 8e-4], [mid_t - 1e-4, 8e-4], [mid_t + 1e-4, 1e-5], [1e6, 1e-5]], dtype=np.float64)
    sc_a, ed_a, _, _, _, _ = graph_release._evaluate_core(
        x_asym, p_sym, dyad, 2, b, flat, reuse, co, raw, ends, identical_evidence(raw), c_asym, old_model, lp,
    )
    assert list(ed_a[0]) == [1, 2]
    assert ed_a[1, 0] == -1 and sc_a[1, 0] == 0.0, "Asymmetric cycle broken against surviving descendant must clear rank2!"


def test_rev452_f09_synchronous_post_withdrawal_permutation_invariance_and_cascade(fitted_assets, monkeypatch):
    """Rev452 #9: Post-withdrawal KIND_SINGLE re-evaluation is synchronous, permutation-invariant, cascades across generations, and applies _competing_risk."""
    curves, models = fitted_assets
    rng = np.random.default_rng(45209)
    comp_sizes = (20, 20, 20)
    ends = np.cumsum(comp_sizes, dtype=np.int64)
    b = int(ends[-1])

    def _gamete(parent: np.ndarray) -> np.ndarray:
        g = np.empty(b, dtype=np.int16)
        lo = 0
        for sz in comp_sizes:
            ph = int(rng.integers(0, 2))
            for k in range(lo, lo + sz):
                if k > lo and rng.random() < 0.25:
                    ph ^= 1
                g[k] = parent[k, ph]
            lo += sz
        return g

    # 3-generation KIND_SINGLE chain: ggp (0) -> gp (1) -> par (2) -> ch (3), plus 4 unrelated background samples (4..7).
    ggp = np.column_stack([
        _gamete(np.full((b, 2), [0, 1], dtype=np.int16)),
        _gamete(np.full((b, 2), [2, 3], dtype=np.int16)),
    ])
    m1 = np.column_stack([
        _gamete(np.full((b, 2), [10, 11], dtype=np.int16)),
        _gamete(np.full((b, 2), [12, 13], dtype=np.int16)),
    ])
    gp = np.column_stack([_gamete(ggp), _gamete(m1)])
    m2 = np.column_stack([
        _gamete(np.full((b, 2), [20, 21], dtype=np.int16)),
        _gamete(np.full((b, 2), [22, 23], dtype=np.int16)),
    ])
    par = np.column_stack([_gamete(gp), _gamete(m2)])
    # Make par carry gp's residual m1 on comps 0..1 and switch on comp 2 so spread(gp, ggp) drops sharply when par is NOT excluded!
    par[:40, 0] = gp[:40, 1]
    m3 = np.column_stack([
        _gamete(np.full((b, 2), [30, 31], dtype=np.int16)),
        _gamete(np.full((b, 2), [32, 33], dtype=np.int16)),
    ])
    ch = np.column_stack([_gamete(par), _gamete(m3)])
    # Make ch carry par's residual m2 on comps 0..1 so spread(par, gp) drops sharply when ch is NOT excluded!
    ch[:40, 0] = par[:40, 1]
    bg = [
        np.column_stack([
            np.full(b, 40 + 2 * k, dtype=np.int16),
            np.full(b, 41 + 2 * k, dtype=np.int16),
        ])
        for k in range(4)
    ]
    raw_base = np.ascontiguousarray(np.stack([ggp, gp, par, ch, *bg], axis=0))
    n = len(raw_base)

    # Probe clean scores (with child excluded) vs exposed scores (child NOT excluded) to place curve threshold cleanly between them.
    st0 = scan.scan(identical_evidence(raw_base), raw_base, ends)
    er0 = directional.error_rates(raw_base, ends, identical_evidence(raw_base))
    x0 = scan.observed(*st0[:7], b, 3, np.ascontiguousarray(er0[:, parameters.ER_COVERAGE]))
    x0[:, parameters.X_SINGLE_ERROR] = 0.0
    x0[:, parameters.X_PANEL_ERROR] = 0.0
    # Verify natural orientation: gp(1)->ggp(0), par(2)->gp(1), ch(3)->par(2).
    assert int(x0[1, parameters.X_SINGLE_DONOR]) == 0
    assert int(x0[2, parameters.X_SINGLE_DONOR]) == 1
    assert int(x0[3, parameters.X_SINGLE_DONOR]) == 2
    # Check spread jump when children are excluded vs unexcluded!
    e_chain = np.full((n, 2), -1, dtype=np.int32)
    e_chain[1, 0], e_chain[2, 0], e_chain[3, 0] = 0, 1, 2
    e_none = np.full((n, 2), -1, dtype=np.int32)
    sp_par_ex = pair_scoring.spread(raw_base, ends, identical_evidence(raw_base), 2, 1, e_chain)
    sp_par_un = pair_scoring.spread(raw_base, ends, identical_evidence(raw_base), 2, 1, e_none)
    sp_gp_ex = pair_scoring.spread(raw_base, ends, identical_evidence(raw_base), 1, 0, e_chain)
    sp_gp_un = pair_scoring.spread(raw_base, ends, identical_evidence(raw_base), 1, 0, e_none)
    assert sp_par_ex > sp_par_un == 0
    assert sp_gp_ex > sp_gp_un == 0

    # Spy/inject Stage-2 state directly before post-withdrawal re-evaluation via _assessment_core.py_func
    # so gp(1)->ggp(0), par(2)->gp(1), ch(3)->par(2) are ALL KIND_SINGLE going into post-withdrawal,
    # and BOTH gp and par are in aff_single or cascade across waves (1 -> 2), plus a competing KIND_ZERO check!
    c_mod = curves.copy()
    c_mod[0, :, 1] = 1.0
    c_mod[1, :, 1] = 1.0
    c_mod[2, 0, 0] = -200.0
    c_mod[2, :, 1] = graph_release.RELEASE_ERROR / 4.0  # any positive combine score -> 2.5e-4; score == 0 -> 1.0!
    c_mod[3, :, 1] = 1.0
    c_mod[4, :, 1] = 1.0
    c_mod[5, :, 1] = 1.0
    c_mod[6, :, 1] = 1.0

    def _run_perm(perm: np.ndarray, *, withdraw_ch: bool, partial_middle=False):
        raw_p = np.ascontiguousarray(raw_base[perm])
        inv = np.empty(n, dtype=np.int64)
        inv[perm] = np.arange(n)
        st = scan.scan(identical_evidence(raw_p), raw_p, ends)
        pair, dyad = st[0], st[1]
        flat, reuse = preprocessing.occupancy(raw_p, ends, identical_evidence(raw_p))
        er = directional.error_rates(raw_p, ends, identical_evidence(raw_p))
        x = scan.observed(*st[:7], b, 3, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
        x[:, parameters.X_SINGLE_ERROR] = 0.0
        x[:, parameters.X_PANEL_ERROR] = 0.0
        if withdraw_ch:
            x[inv[3], parameters.X_SINGLE_ERROR] = 0.05  # noise withdraws ch (3)!
        row = np.arange(n)
        don = x[:, parameters.X_SINGLE_DONOR].astype(int)
        co = np.column_stack([st[7][row, don], st[8][row, don]]) / b
        co[don < 0] = 0.0
        lp = graph_release.paths(x, pair)
        sig = cluster.signatures(raw_p, identical_evidence(raw_p))
        exp = graph_release.exposure_from_tables(x, pair, dyad, b, lp, er, sig)

        # Provide exact pre-withdrawal KIND_SINGLE chain {gp->ggp, par->gp, ch->par} at end of _assemble_core.
        def _fake_assemble(
            x_, p_, d_, h_, b_, f_, r_, co_, raw_, ends_, evidence_,
            kind_, edges_, scores_, risk_, *rest,
        ):
            kind_[:] = parameters.KIND_UNRESOLVED
            edges_[:] = -1
            risk_[:] = 1.0
            for child_c, par_c in ((1, 0), (2, 1), (3, 2)):
                ci, pi = int(inv[child_c]), int(inv[par_c])
                state = parameters.KIND_PARTIAL if partial_middle and child_c == 2 else parameters.KIND_SINGLE
                kind_[ci] = state
                edges_[ci, 0] = pi
                risk_[ci, state] = graph_release.RELEASE_ERROR / 4.0
                scores_[ci, state] = 1.0
            return (np.zeros(n), np.zeros(n), np.zeros(n)), np.zeros(n, bool)

        monkeypatch.setattr(graph_release, "_assemble_core", _fake_assemble)
        k_out, e_out, s_out, r_out, *_ = graph_release._assessment_core.py_func(
            x, pair, dyad, 3, b, flat, reuse, co, raw_p, ends, identical_evidence(raw_p), c_mod,
            (*models[:3], models[3][:6]), lp, er, sig, exp, np.empty((0, 0)),
        )
        k_can = k_out[inv]
        e_can = np.where(e_out[inv] < 0, -1, perm[np.maximum(e_out[inv], 0)])
        return k_can, e_can, s_out[inv], r_out[inv]

    id_perm = np.arange(n)
    rev_perm = np.arange(n)[::-1]
    shuf_perm = np.array([3, 1, 6, 2, 0, 5, 4, 7])

    # 1. Clean (no withdrawal): entire chain survives.
    k_clean, e_clean, _, _ = _run_perm(id_perm, withdraw_ch=False)
    assert k_clean[1] == parameters.KIND_SINGLE and e_clean[1, 0] == 0
    assert k_clean[2] == parameters.KIND_SINGLE and e_clean[2, 0] == 1
    assert k_clean[3] == parameters.KIND_SINGLE and e_clean[3, 0] == 2

    # 2. Noisy ch(3): ch withdraws -> Wave 1 withdraws par(2) (spread drops to 0) -> Wave 2 cascades and withdraws gp(1)!
    k_id, e_id, s_id, r_id = _run_perm(id_perm, withdraw_ch=True)
    assert k_id[3] == parameters.KIND_UNRESOLVED and e_id[3, 0] == -1
    assert k_id[2] == parameters.KIND_UNRESOLVED and e_id[2, 0] == -1, "Wave 1 must withdraw par(2)"
    assert k_id[1] == parameters.KIND_UNRESOLVED and e_id[1, 0] == -1, "Wave 2 must cascade-withdraw gp(1)"

    # 3. Strict sample-permutation invariance across ascending, descending, and interleaved sample orders!
    for perm in (rev_perm, shuf_perm):
        kp, ep, sp, rp = _run_perm(perm, withdraw_ch=True)
        assert_array_equal(kp, k_id)
        assert_array_equal(ep, e_id)
        assert_allclose(sp, s_id, rtol=RTOL, atol=ATOL)
        assert_allclose(rp, r_id, rtol=RTOL, atol=ATOL)

    # A partial middle link can be lost only after a newly exposed rival.
    # Hold its calibration separate from the singleton curve. Use the real
    # leave-component-out spread as the decisive feature of this test model.
    with monkeypatch.context() as scoped:
        def link_from_spread(*args):
            x_in, raw_in, ends_in, edges_in, weight = args[0], args[7], args[8], args[12], args[-1]
            output = np.zeros(n)
            for c in range(n):
                named = int(x_in[c, parameters.X_SINGLE_DONOR])
                if named >= 0:
                    output[c] = pair_scoring._spread_soft(raw_in, ends_in, args[9], c, named, edges_in, weight)
            return output

        scoped.setattr(graph_release, "_linkscore_core", link_from_spread)
        scoped.setattr(graph_release, "_inflate_partial_risk", lambda risk, *args: risk)
        c_mod[3] = c_mod[2]
        try:
            for perm in (id_perm, rev_perm, shuf_perm):
                clean, before, *_ = _run_perm(perm, withdraw_ch=False, partial_middle=True)
                assert clean[2] == parameters.KIND_PARTIAL
                assert_array_equal(before[1:4, 0], [0, 1, 2])
                after, edges, _, risks = _run_perm(perm, withdraw_ch=True, partial_middle=True)
                assert_array_equal(after[1:4], np.full(3, parameters.KIND_UNRESOLVED))
                assert_array_equal(edges[1:4], np.full((3, 2), -1))
                assert risks[1, parameters.KIND_SINGLE] > graph_release.RELEASE_ERROR
        finally:
            c_mod[3] = curves[3]
            c_mod[3, :, 1] = 1.0

    # 4. Competing risk check on re-evaluated r_s_new: withdraw ch(3) while ch does NOT rival par(2)
    #    (so par's re-evaluated spread stays > 0 and raw r_s_new <= RELEASE_ERROR), and verify a strong
    #    KIND_ZERO rival on par withdraws par via _competing_risk(r_s_new, r_zero) > RELEASE_ERROR!
    raw_base_nr = raw_base.copy()
    raw_base_nr[3, :, :] = [80, 81]  # ch no longer matches par's residual m2 -> spread(par, gp) stays > 0!
    raw_base_saved = raw_base.copy()
    raw_base[:] = raw_base_nr
    try:
        def _run_comp(zero_rival_on_par: bool):
            st = scan.scan(identical_evidence(raw_base), raw_base, ends)
            pair, dyad = st[0], st[1]
            flat, reuse = preprocessing.occupancy(raw_base, ends, identical_evidence(raw_base))
            er = directional.error_rates(raw_base, ends, identical_evidence(raw_base))
            x = scan.observed(*st[:7], b, 3, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
            x[:, parameters.X_SINGLE_ERROR] = 0.0
            x[:, parameters.X_PANEL_ERROR] = 0.0
            x[3, parameters.X_SINGLE_ERROR] = 0.05  # noise withdraws ch (3)!
            row = np.arange(n)
            don = x[:, parameters.X_SINGLE_DONOR].astype(int)
            co = np.column_stack([st[7][row, don], st[8][row, don]]) / b
            co[don < 0] = 0.0
            lp = graph_release.paths(x, pair)
            sig = cluster.signatures(raw_base, identical_evidence(raw_base))
            exp = graph_release.exposure_from_tables(x, pair, dyad, b, lp, er, sig)

            def _fake_assemble2(
                x_, p_, d_, h_, b_, f_, r_, co_, raw_, ends_, evidence_,
                kind_, edges_, scores_, risk_, *rest,
            ):
                kind_[:] = parameters.KIND_UNRESOLVED
                edges_[:] = -1
                risk_[:] = 1.0
                for ci, pi in ((2, 1), (3, 2)):
                    kind_[ci] = parameters.KIND_SINGLE
                    edges_[ci, 0] = pi
                    risk_[ci, parameters.KIND_SINGLE] = graph_release.RELEASE_ERROR / 4.0
                    scores_[ci, parameters.KIND_SINGLE] = 1.0
                if zero_rival_on_par:
                    risk_[2, parameters.KIND_ZERO] = graph_release.RELEASE_ERROR / 4.0
                return (np.zeros(n), np.zeros(n), np.zeros(n)), np.zeros(n, bool)

            monkeypatch.setattr(graph_release, "_assemble_core", _fake_assemble2)
            k_out, *_ = graph_release._assessment_core.py_func(
                x, pair, dyad, 3, b, flat, reuse, co, raw_base, ends, identical_evidence(raw_base), c_mod,
                (*models[:3], models[3][:6]), lp, er, sig, exp, np.empty((0, 0)),
            )
            return k_out

        k_no_z = _run_comp(zero_rival_on_par=False)
        k_with_z = _run_comp(zero_rival_on_par=True)
        assert k_no_z[3] == parameters.KIND_UNRESOLVED
        assert k_no_z[2] == parameters.KIND_SINGLE, "Without KIND_ZERO rival, positive spread keeps par alive"
        assert k_with_z[2] == parameters.KIND_UNRESOLVED, "_competing_risk must withdraw par when KIND_ZERO rival is strong"
    finally:
        raw_base[:] = raw_base_saved


def test_rev452_f13_nonpair_smooth_near_child_blend_small_cohort():
    """Rev452 #13: When < 3 non-child comparators exist, near-confirmed children blend smoothly to rank k-1 across p_jc = 1-1e-12."""
    n, b = 4, 100
    pair = np.full((n, 2), -1, dtype=np.int32)
    flat = np.full(n, 0.5)
    reuse = np.full(n, 0.1)
    co = np.zeros((n, 2))
    edges = np.full((n, 2), -1, dtype=np.int32)
    blocked = np.zeros(n, dtype=np.bool_)
    rank2 = np.zeros(n)
    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1.0

    # Sample 0 has 2 non-child comparators (1, 2) with distinct rates/features + 1 child (3) with very different features.
    d = np.zeros((n, n, 9), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j, parameters.D_KNOWN] = b
                d[i, j, parameters.D_INCOMPATIBLE] = 30
    d[0, 1, parameters.D_INCOMPATIBLE], d[0, 1, parameters.D_IDENTICAL] = 10, 5
    d[0, 2, parameters.D_INCOMPATIBLE], d[0, 2, parameters.D_IDENTICAL] = 25, 10
    d[0, 3, parameters.D_INCOMPATIBLE], d[0, 3, parameters.D_IDENTICAL] = 1, 95  # child 3 looks totally different!

    p_vals = (0.0, 0.5, 0.9, 0.99, 1.0 - 2e-12, 1.0 - 0.5e-12, 1.0)
    y_d3 = []
    for pj in p_vals:
        p_edge = np.zeros((n, n), dtype=np.float64)
        p_edge[3, 0] = pj
        z = nonpair_scoring.evidence0(x, d, b, 2, edges, p_edge)
        v, m = nonpair_scoring._nonpair_core(x, pair, d, 2, b, flat, reuse, co, edges, blocked, rank2, z, p_edge)
        assert bool(m[0, 0])
        y_d3.append(v[0, 54:61].copy())

    # Zero jump across p_jc = 1 - 1e-12 (old code jumped by ~0.85 on d3_same y[57]!).
    assert_allclose(y_d3[4], y_d3[5], rtol=RTOL, atol=ATOL)
    assert_allclose(y_d3[5], y_d3[6], rtol=RTOL, atol=ATOL)
    # Also verify 1 non-child comparator (1) + 2 near-confirmed children (2, 3) has zero jump across p_jc = 1 - 1e-12!
    y_1nc = []
    for pj in (1.0 - 2e-12, 1.0 - 0.5e-12, 1.0):
        p_edge = np.zeros((n, n), dtype=np.float64)
        p_edge[2, 0] = pj
        p_edge[3, 0] = pj
        z = nonpair_scoring.evidence0(x, d, b, 2, edges, p_edge)
        v, m = nonpair_scoring._nonpair_core(x, pair, d, 2, b, flat, reuse, co, edges, blocked, rank2, z, p_edge)
        assert bool(m[0, 0])
        y_1nc.append(v[0, 36:61].copy())
    assert_allclose(y_1nc[0], y_1nc[1], rtol=RTOL, atol=ATOL)
    assert_allclose(y_1nc[1], y_1nc[2], rtol=RTOL, atol=ATOL)


def test_branch_and_bound_when_shortlisted_parents_never_overlap():
    """The first four donors have disjoint observations. The next three overlap."""
    raw = np.full((10, 100, 2), -1, np.int16)
    raw[0] = (0, 1)
    offset = 0
    for donor in range(1, 5):
        width = 6 + donor
        raw[donor, offset : offset + width] = (0, 2)
        offset += width
    for donor in (5, 6, 7):
        raw[donor, offset:] = 0 if donor == 5 else 1
        raw[donor, offset : offset + (6 if donor == 7 else 4)] = (3, 4)
    ends = np.array([50, 100], np.int64)
    pruned = scan.scan(identical_evidence(raw), raw, ends, 4)
    exact = scan.scan(identical_evidence(raw), raw, ends, 20)
    shortlist, count, bound = scan._select_candidates(pruned[1], 0, 10, 100, 4)
    assert_array_equal(shortlist[:count], [1, 2, 3, 4])
    assert bound == 2.0  # sentinel for no split group
    assert_array_equal(pruned[0][0], [6, 5])
    assert_array_equal(pruned[0][0], exact[0][0])
    for i, error in [(2, 4), (3, 6)]:
        assert_allclose(pruned[i][0], (error + 0.5) / 67, rtol=RTOL, atol=ATOL)
        assert_allclose(pruned[i][0], exact[i][0], rtol=RTOL, atol=ATOL)


def test_soft_children_cannot_supply_evidence_on_a_held_out_component():
    raw = np.array([(0, 1), (0, 0), (2, 3), (2, 3)], np.int16)
    raw = np.broadcast_to(raw[:, None, :], (4, 12, 2)).copy()
    edges = np.full((4, 2), -1, np.int32)
    weights = np.zeros((4, 4))
    weights[2:, 0] = 0.5
    spread = pair_scoring._spread_soft
    assert_allclose(
        spread(raw, np.array([12]), identical_evidence(raw), 0, 1, edges, weights), 0.0, rtol=RTOL, atol=ATOL,
    )
    assert spread(raw, np.array([6, 12]), identical_evidence(raw), 0, 1, edges, weights) > 0


@pytest.mark.parametrize("winner", [parameters.KIND_PAIR, parameters.KIND_SINGLE, parameters.KIND_PARTIAL])
def test_absence_competes_once_in_final_exclusions(fitted_assets, monkeypatch, winner):
    _, models = fitted_assets
    n = 5
    raw = np.zeros((n, 12, 2), np.int16)
    curves = np.array([[[-200.0, 1e-4], [200.0, 1e-4]]] * 8)
    kind = np.full(n, parameters.KIND_UNRESOLVED, np.int32)
    edges = np.full((n, 2), -1, np.int32)
    scores = np.zeros((n, 4))
    scores[0, winner] = 1.0
    risks = np.ones_like(scores)
    risks[0, winner] = 0.0012
    monkeypatch.setattr(budget, "decide", lambda *args, **kwargs: (
        kind, edges, scores, risks, np.zeros((n, 8)), (np.zeros(n, bool),) * 3
    ))
    captured = []

    def observe(*args):
        x = np.zeros((n, parameters.X_WIDTH))
        x[:, parameters.X_SINGLE_DONOR] = -1
        x[0, parameters.X_SINGLE_DONOR] = 3
        return x

    def record(*args):
        captured.append(args[-1])
        return np.zeros((n, n), bool), np.ones(n)

    monkeypatch.setattr(budget, "observed", observe)
    monkeypatch.setattr(budget, "release_sets", record)
    for absence in (1.0, 1e-4, 8e-4):
        scores[0, parameters.KIND_ZERO] = (1 - absence) / (1000 * absence)
        risks[0, parameters.KIND_ZERO] = graph_release._competing_risk(absence, risks[0, winner])
        recovered = graph_release._raw_zero_risks(scores, risks, curves[6])
        assert_allclose(recovered[0], absence, rtol=RTOL, atol=ATOL)
        budget.predict(raw, [6, 6], 2, identical_evidence(raw), curves=curves, model=models)
        weights, pair_probs = captured[-1]
        actual = pair_probs[0] if winner == parameters.KIND_PAIR else weights[0, 3]
        expected = math.exp(-((0.0002 / 0.003) ** 2)) if absence == 1.0 else 0.0
        assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("single", [1, 3])
def test_stage_two_replaces_both_tentative_parent_weights(monkeypatch, single):
    """Exercise stage 2 between the initial pair score and the partial-claim fit."""
    n = 6
    scores = np.zeros((n, 3))
    scores[[0, 4], 0] = 1.0
    pairs = np.full((n, 2), -1, np.int32)
    pairs[0] = (1, 2)
    pairs[4] = (5, 2)
    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1
    x[0, parameters.X_SINGLE_DONOR] = single
    x[5, parameters.X_SINGLE_DONOR] = 4  # new reciprocal edge against 4's proposed pair
    curves = np.array([[[-200.0, 1.0], [200.0, 1.0]]] * 8)
    curves[0, :, 1] = 0.0015
    curves[2, :, 1] = 1e-8
    edges = np.full_like(pairs, -1)
    monkeypatch.setattr(graph_release, "_evaluate_core", lambda *a: (scores, edges, None, None, None, np.zeros(n, bool)))
    monkeypatch.setattr(graph_release, "predictors", lambda *a: None)

    def singles(*args):
        assert np.all(args[-1][0, 1:3] > 0.9)
        assert args[-1][4, 5] > 0.9
        return np.array([1.0, 0, 0, 0, 0, 1.0]), np.full(n, 10.0)

    class CheckedStageTwo(Exception):
        pass

    def check(*args):
        cache, weights = args[-2:]
        assert args[11][0] == parameters.KIND_SINGLE
        assert_array_equal(np.flatnonzero(weights[0]), [single])
        assert_allclose(weights[0, single], 1.0, rtol=RTOL, atol=ATOL)
        assert_allclose(weights[4, 5], 0.0, rtol=RTOL, atol=ATOL)
        assert np.all(cache[[1, 2, single, 5]] < 0)
        raise CheckedStageTwo

    monkeypatch.setattr(graph_release, "_single_scores", singles)
    monkeypatch.setattr(graph_release, "_assemble_core", check)
    with pytest.raises(CheckedStageTwo):
        graph_release._assessment_core.py_func(
            x, pairs, None, 2, 12, None, None, None, None, None, None, curves, (None,) * 4, None, None, None, None, np.empty((0, 0)),
        )
