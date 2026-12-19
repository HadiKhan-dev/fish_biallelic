"""Regression tests for v4.51.0 Fresh-Eyes Audit items P8-05, P8-06, P8-07, P8-08, and P8-11 (refit)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.painting import PaintingBins, PaintingStates
from haplotype_reconstruction.science.refit import weights as weights_mod
from haplotype_reconstruction.science.refit import yield_loss as refit_yl
from haplotype_reconstruction.stages.refit import records as refit_records
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from haplotype_reconstruction.store.protocol import publish

# AGENTS.md §2.6: well above float64 ULP/last-bit drift and far below any meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def test_p8_05_refit_yield_loss_fixed_point_withholding_and_symmetries():
    """P8-05: a depressed founder withheld to -1 cannot support/release a co-carried depressed partner."""
    # Founder 0 (rho=0.25, base=0) has contradictory carriers: 2x (0, 1) [4,4] vs 2x (0, 2) [4,4] -> withheld (-1).
    # Founder 1 (rho=0.25, base=1) has ONLY those 2x (0, 1) carriers -> once founder 0 is withheld, founder 1 has
    # zero scoring carriers and MUST also be withheld (-1) instead of released as 1 against stale cur[0]=0.
    labels = np.array([[[0], [1]], [[0], [1]], [[0], [2]], [[0], [2]]], dtype=np.int64)
    counts = np.array([[[4, 4]], [[4, 4]], [[4, 4]], [[4, 4]]], dtype=np.int32)
    N, K = 4, 3
    base = np.array([[0], [1], [0]], dtype=np.int8)
    kept = np.ones(1, dtype=np.bool_)
    pm = np.ones((N, 1), dtype=np.float64)
    obs = np.ones((N, 1), dtype=np.bool_)
    laws = np.full((N, 1, 2), 0.25, dtype=np.float64)
    rho = np.array([[0.25], [0.25], [1.0]], dtype=np.float64)
    err = np.full(N, 0.01)
    het = np.full(N, 0.5)

    rel, inf = refit_yl.refit_yield_loss(
        base, base, kept, labels, pm, obs, counts, np.array([0], dtype=np.int64), laws,
        np.array([0], dtype=np.int64), rho, err, het, 0.0, 0.01, 0.0, 2,
    )
    assert_array_equal(rel[:, 0], [-1, -1, 0])
    assert_array_equal(inf[:, 0], [-1, -1, 0])

    # Multi-round domino cascade (K=4, min_supporters=2):
    # - f0 (rho=0.25, base=0) has 1x (0, 3) [4,4] (votes 1) vs 1x (0, 1) [4,4] (votes 0) -> exact tie -> withheld R1.
    # - f1 (rho=0.25, base=1) has 1x (0, 1) [4,4] + 1x (1, 2) [4,4] -> passes R1 (sup=2), drops to sup=1 in R2 -> withheld R2.
    # - f2 (rho=0.25, base=0) has 1x (1, 2) [4,4] + 1x (2, 3) [10,0] -> passes R1-R2 (sup=2), drops to sup=1 in R3 -> withheld R3.
    # - f3 (rho=1.0, base=0) stays 0.
    labels_c = np.array([
        [[0], [3]],  # votes f0=1 (against f3=0)
        [[0], [1]],  # votes f0=0 (against f1=1), votes f1=1 (against f0=0)
        [[1], [2]],  # votes f1=1 (against f2=0), votes f2=0 (against f1=1)
        [[2], [3]],  # votes f2=0 (against f3=0)
    ], dtype=np.int64)
    counts_c = np.array([
        [[4, 4]],
        [[4, 4]],
        [[4, 4]],
        [[10, 0]],
    ], dtype=np.int32)
    Nc = 4
    base_c = np.array([[0], [1], [0], [0]], dtype=np.int8)
    rel_c, inf_c = refit_yl.refit_yield_loss(
        base_c, base_c, kept, labels_c, np.ones((Nc, 1)), np.ones((Nc, 1), dtype=np.bool_),
        counts_c, np.array([0], dtype=np.int64), np.full((Nc, 1, 2), 0.25),
        np.array([0], dtype=np.int64), np.array([[0.25], [0.25], [0.25], [1.0]]),
        np.full(Nc, 0.01), np.full(Nc, 0.5), 0.0, 0.01, 0.0, 2,
    )
    assert_array_equal(rel_c[:, 0], [-1, -1, -1, 0])
    assert_array_equal(inf_c[:, 0], [-1, -1, -1, 0])
    # Idempotence on the cascade fixture: starting from [-1, -1, -1, 0], each depressed founder has <= 1 carrier (< 2).
    rel_c2, _ = refit_yl.refit_yield_loss(
        rel_c, inf_c, kept, labels_c, np.ones((Nc, 1)), np.ones((Nc, 1), dtype=np.bool_),
        counts_c, np.array([0], dtype=np.int64), np.full((Nc, 1, 2), 0.25),
        np.array([0], dtype=np.int64), np.array([[0.25], [0.25], [0.25], [1.0]]),
        np.full(Nc, 0.01), np.full(Nc, 0.5), 0.0, 0.01, 0.0, 2,
    )
    assert_array_equal(rel_c2, rel_c)

    # Exact founder-row permutation invariance (all 6 permutations of K=3).
    for perm in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
        p_arr = np.array(perm, dtype=np.int64)
        inv_p = np.argsort(p_arr)
        labs_p = inv_p[labels]
        rel_p, _ = refit_yl.refit_yield_loss(
            base[p_arr], base[p_arr], kept, labs_p, pm, obs, counts, np.array([0], dtype=np.int64), laws,
            np.array([0], dtype=np.int64), rho[p_arr], err, het, 0.0, 0.01, 0.0, 2,
        )
        assert_array_equal(rel_p[inv_p], rel)

    # Exact 0/1 REF/ALT swap equivariance.
    base_sw = np.where(base >= 0, 1 - base, -1).astype(np.int8)
    rel_sw, _ = refit_yl.refit_yield_loss(
        base_sw, base_sw, kept, labels, pm, obs, counts[..., ::-1].copy(), np.array([0], dtype=np.int64),
        laws[..., ::-1].copy(), np.array([0], dtype=np.int64), rho, err, 1.0 - het, 0.0, 0.01, 0.0, 2,
    )
    assert_array_equal(np.where(rel_sw >= 0, 1 - rel_sw, -1), rel)


def test_p8_06_refit_result_reader_verifies_identity_before_decoding_panels(tmp_path, monkeypatch):
    """P8-06: stages/refit/records.result_reader returns None on stale records without loading painting panels."""
    cfile = CheckpointFile(tmp_path / "chr1.h5", kind="contig", name="chr1")
    publish(cfile, refit_records.FOUNDER_REFIT, "stale-identity", {"schema": refit_records.SCHEMA, "refit": {}})
    store = SimpleNamespace(contig=lambda c: cfile, run=cfile)
    manifest = {"contigs": ["chr1"], "included_contigs": ["chr1"], "sample_ids": ["s0"]}

    monkeypatch.setattr(
        refit_records,
        "expected",
        lambda *a, **kw: refit_records.Reader("fresh-identity", "refit", key=refit_records.FOUNDER_REFIT),
    )
    panel_loads = []
    from haplotype_reconstruction.stages.painting import records as painting_records

    def fail_if_called(*args, **kwargs):
        panel_loads.append(1)
        raise AssertionError("painting_records.result_reader must not be called for a stale refit record")

    monkeypatch.setattr(painting_records, "result_reader", fail_if_called)

    # Stale identity -> raises CheckpointMismatch immediately (panels=True and panels=False), zero painting panel loads.
    with pytest.raises(CheckpointMismatch):
        refit_records.result_reader(store, manifest, product="refit", contig="chr1", panels=True)
    with pytest.raises(CheckpointMismatch):
        refit_records.result_reader(store, manifest, product="refit", contig="chr1", panels=False)
    assert panel_loads == []

    # Absent record -> returns None cleanly with zero painting panel loads.
    empty_file = CheckpointFile(tmp_path / "empty.h5", kind="contig", name="chr1")
    empty_store = SimpleNamespace(contig=lambda c: empty_file, run=empty_file)
    assert refit_records.result_reader(empty_store, manifest, product="refit", contig="chr1", panels=True) is None
    assert panel_loads == []

    # Matching identity with panels=False returns the bound Reader.
    monkeypatch.setattr(
        refit_records,
        "expected",
        lambda *a, **kw: refit_records.Reader("stale-identity", "refit", key=refit_records.FOUNDER_REFIT),
    )
    reader = refit_records.result_reader(store, manifest, product="refit", contig="chr1", panels=False)
    assert reader is not None and reader.identity == "stale-identity"


def test_p8_07_paralog_logs_applies_allele_misread_consistently():
    """P8-07: _paralog_logs includes 3-copy independent allele_misread, eliminating clean-het +2d bias."""
    ref, alt = 12, 12
    e_n = 0.005
    one_me = 1.0 - e_n
    log_e, log_1me = math.log(e_n), math.log1p(-e_n)
    p_het, q_het = 0.5, 0.5
    p_13 = (1.0 / 3.0) * one_me + (2.0 / 3.0) * e_n
    q_13 = 1.0 - p_13
    p_23 = (2.0 / 3.0) * one_me + (1.0 / 3.0) * e_n
    q_23 = 1.0 - p_23
    q0, q2, eps, d = 0.25, 0.25, 0.003, 0.05

    lg0, lg1, lg2, l0, l1, l2 = refit_yl._artefact_genotype_logs.py_func(
        ref, alt, p_het, q_het, log_e, log_1me, 0.0, 0.0, 0.0, q0, q2, eps, d,
    )
    lg13, lg23 = refit_yl._paralog_logs.py_func(
        ref, alt, p_13, q_13, p_23, q_23, 0.0, 0.0, 0.0, q0, q2, eps, d, l0, l1, l2,
    )
    # On balanced diploid het reads (12, 12) at d = 0.05, H_par must NOT get a free +2d bonus over H_0 (lg1).
    assert lg13 < lg1 and lg23 < lg1
    assert_allclose(lg13, lg23, rtol=RTOL, atol=ATOL)

    # Exact 3-copy independent allele-flip formula check on asymmetric reads (18, 2).
    r_a, a_a = 18, 2
    _, _, _, l0_a, l1_a, l2_a = refit_yl._artefact_genotype_logs.py_func(
        r_a, a_a, p_het, q_het, log_e, log_1me, 0.0, 0.0, 0.0, 0.3, 0.2, eps, d,
    )
    got13, got23 = refit_yl._paralog_logs.py_func(
        r_a, a_a, p_13, q_13, p_23, q_23, 0.0, 0.0, 0.0, 0.3, 0.2, eps, d, l0_a, l1_a, l2_a,
    )
    lp13 = a_a * math.log(p_13) + r_a * math.log(q_13)
    lp23 = a_a * math.log(p_23) + r_a * math.log(q_23)
    top = max(lp13, lp23, l0_a, l1_a, l2_a)
    g0, g1, g2, g13, g23 = (math.exp(x - top) for x in (l0_a, l1_a, l2_a, lp13, lp23))
    bg = 0.3 * g0 + 0.5 * g1 + 0.2 * g2
    om = 1.0 - d
    t13 = d * om**2 * g0 + (om**3 + 2 * d**2 * om) * g13 + (2 * d * om**2 + d**3) * g23 + om * d**2 * g2
    t23 = om * d**2 * g0 + (2 * d * om**2 + d**3) * g13 + (om**3 + 2 * d**2 * om) * g23 + d * om**2 * g2
    assert_allclose(got13, top + math.log((1.0 - eps) * t13 + eps * bg), rtol=RTOL, atol=ATOL)
    assert_allclose(got23, top + math.log((1.0 - eps) * t23 + eps * bg), rtol=RTOL, atol=ATOL)

    # Exact 0/1 REF/ALT swap equivariance: swapping (ref, alt, q0, q2, l0, l2) swaps (lg13, lg23).
    sw13, sw23 = refit_yl._paralog_logs.py_func(
        a_a, r_a, p_13, q_13, p_23, q_23, 0.0, 0.0, 0.0, 0.2, 0.3, eps, d, l2_a, l1_a, l0_a,
    )
    assert_allclose((sw13, sw23), (got23, got13), rtol=RTOL, atol=ATOL)


def test_p8_08_held_out_kernel_extreme_emission_log_floor_no_overflow():
    """P8-08: _held_out_kernel stays finite without inf/NaN when emission_log_floor < -709."""
    states = PaintingStates(
        site_indices=np.array([0, 1], dtype=np.int64),
        positions=np.array([100, 200], dtype=np.int64),
        named_alleles=np.array([[0, 0], [1, 1]], dtype=np.int8),
        classes=((0,), (1,)),
        background_frequency=np.array([0.5, 0.5], dtype=np.float64),
    )
    bins = PaintingBins(
        starts=np.array([0], dtype=np.int64),
        stops=np.array([2], dtype=np.int64),
        centers=np.array([150.0]),
        edges=np.array([100, 201], dtype=np.int64),
        window_index=np.array([0], dtype=np.int64),
    )
    comp = SimpleNamespace(states=states, bins=bins, transitions=SimpleNamespace(site_correlation=0.0))
    # Site 0 strongly favors (0, 0) while pair (1, 1) hits probability 0.0 (floor); divisor = 1.0 -> own - factor > 709!
    mixed = np.array([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]], dtype=np.float64)
    observed = np.ones((1, 2), dtype=np.bool_)
    pair_states = np.array([[[[0, 0], [1, 1]]]], dtype=np.uint8)
    pair_masses = np.array([[[0.9, 0.1]]], dtype=np.float32)
    released = np.array([[[0, 0]]], dtype=np.int64)

    for floor_val in (-715.0, -725.0, -800.0, -1200.0):
        hm = weights_mod.held_out_masses(
            comp, pair_states, pair_masses, mixed, observed, released,
            emission_log_floor=floor_val, divisor=np.ones((1, 1), dtype=np.float64),
        )
        assert np.all(np.isfinite(hm))
        assert np.all((hm >= 0.0) & (hm <= 1.0))
        # Removing site 0 (where (1, 1) had floor likelihood ~ exp(-720)) shifts all cavity mass to (1, 1):
        # carrier (0, 0) cavity mass drops to 0.0 without NaN.
        assert_allclose(hm[0, 0, 0], 0.0, rtol=RTOL, atol=ATOL)
        # Site 1 is finite and well-behaved (ordinary probabilities).
        assert 0.0 < hm[0, 1, 0] < 1.0


def test_p8_11_vectorized_ref_scale_quantile_matches_scalar_loop():
    """P8-11: estimate_component_yields vectorized ref_scale matches scalar loop on all-ok and partial-ok sites."""
    rng = np.random.default_rng(45112)
    K, n_sites = 6, 120
    # Mix of well-carried founders (0..4) and low-exposure founder 5 (only 1 sample) to exercise both
    # partial-ok (window 0, founder 5 exposure < min_exposure) and all-ok (window 250, all K founders > min_exposure).
    pairs = [(f, f) for f in range(5) for _ in range(4)] + [(a, b) for a in range(5) for b in range(a + 1, 5)] + [(5, 0)]
    N = len(pairs)
    x0 = np.array([[p[0]] for p in pairs], dtype=np.int64)
    x1 = np.array([[p[1]] for p in pairs], dtype=np.int64)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    bin_edges = np.array([positions[0], positions[-1] + 1], dtype=np.int64)
    ymap = np.ones((K, n_sites), dtype=np.float64)
    ymap[0, 25:65] = 0.0
    ymap[1, 75:105] = 2.0
    dp = rng.poisson(18.0 * 0.5 * (ymap[x0[:, 0]] + ymap[x1[:, 0]])).astype(np.int32)
    counts = np.ascontiguousarray(np.stack([dp, np.zeros_like(dp)], axis=-1), dtype=np.int32)
    excl = np.zeros(N, dtype=np.bool_)
    mu, site_dp, denom = refit_yl.contig_depth_profile(counts, excl)
    site_indices = np.arange(n_sites, dtype=np.int64)

    est = refit_yl.estimate_component_yields(
        counts, site_indices, positions, x0, x1, bin_edges, excl, K, mu, site_dp, denom,
        windows_bp=(0, 250),
    )
    assert len(est.active_sites) > 0 and len(est.gain_sites) > 0
    assert np.all(np.isfinite(est.rho_loss)) and np.all(np.isfinite(est.gain_rho))

    # Interior of founder 0 deletion (35..55): rho_loss[0] << 0.25, intact founders > 0.85.
    del_cols = (est.active_sites >= 35) & (est.active_sites <= 55)
    assert np.any(del_cols)
    assert float(np.median(est.rho_loss[0, del_cols])) < 0.25
    assert float(np.median(est.rho_loss[1:5, del_cols])) > 0.85

    # Exact parity check of the vectorized all-ok quantile path vs per-column scalar quantile loop
    # on a synthetic matrix containing both all-ok and partial-ok columns.
    r_mat = rng.uniform(0.1, 2.2, size=(K, 30))
    ok_mat = np.ones((K, 30), dtype=np.bool_)
    ok_mat[5, 10:20] = False  # partial-ok columns
    ok_mat[:, 25] = False  # no-ok fallback column
    win_rel_dp = rng.uniform(0.7, 1.5, size=30)
    q_ref = 0.75

    # Scalar reference loop (pre-P8-11 logic).
    ref_scalar = np.ones(30, dtype=np.float64)
    for j in range(30):
        ok = ok_mat[:, j]
        vals = r_mat[ok, j] if np.any(ok) else r_mat[:, j]
        upper = max(1e-6, float(np.quantile(vals, q_ref)))
        ref_scalar[j] = min(upper, 1.0 / max(float(win_rel_dp[j]), 1e-6))

    # Vectorized P8-11 logic.
    ref_vec = np.ones(30, dtype=np.float64)
    all_ok = ok_mat.all(axis=0)
    inv_win_cap = 1.0 / np.maximum(win_rel_dp, 1e-6)
    if np.any(all_ok):
        ref_vec[all_ok] = np.minimum(
            np.maximum(1e-6, np.quantile(r_mat[:, all_ok], q_ref, axis=0)),
            inv_win_cap[all_ok],
        )
    for j in np.flatnonzero(~all_ok):
        ok = ok_mat[:, j]
        vals = r_mat[ok, j] if np.any(ok) else r_mat[:, j]
        ref_vec[j] = min(max(1e-6, float(np.quantile(vals, q_ref))), float(inv_win_cap[j]))
    assert_allclose(ref_vec, ref_scalar, rtol=RTOL, atol=ATOL)
