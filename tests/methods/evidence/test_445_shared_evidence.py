"""Release v4.45.0 regression tests for science/shared/, science/evidence/, and stages/evidence/.

Covers audit findings from A08, A09, A37 (A37-09, A37-14), and A39 (A39-03, A39-05, A39-07, A39-16, A39-18).
Continuous comparisons use rtol >= 1e-9, atol >= 1e-10 per AGENTS.md §2.6 (well above float rounding/FMA/SIMD drift
and well below any model decision scale); discrete decisions compare exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats

from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.science.evidence import compact, likelihoods
from haplotype_reconstruction.science.evidence import read_sharing as rs
from haplotype_reconstruction.science.evidence import read_sharing_tail as rst
from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
from haplotype_reconstruction.science.evidence.quality import sample_quality as sqc
from haplotype_reconstruction.science.evidence.quality import site_quality as sq
from haplotype_reconstruction.science.evidence.quality.parameters import (
    SampleQualityParameters,
    SiteQualityParameters,
)
from haplotype_reconstruction.science.evidence.read_model import calibrate as cal
from haplotype_reconstruction.science.evidence.read_model import fit as rm_fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.evidence.run import prepare_contig
from haplotype_reconstruction.science.shared import (
    calibration as shared_cal,
)
from haplotype_reconstruction.science.shared import (
    cohort as shared_cohort,
)
from haplotype_reconstruction.science.shared import (
    copying_model,
    material,
    misfit,
    observation,
    yield_loss,
)
from haplotype_reconstruction.science.shared import (
    emissions as shared_emissions,
)
from haplotype_reconstruction.science.shared import (
    reads as shared_reads,
)
from haplotype_reconstruction.stages.evidence import records as ev_records
from haplotype_reconstruction.stages.evidence import tasks as ev_tasks
from haplotype_reconstruction.store.store import CheckpointStore

# Standard float tolerance well above ULP/FMA/SIMD drift and well below scientific decision scales.
_TOL = dict(rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------------------------
# 1. science/shared/ — A08-B01..12, A08-P01..05, A39-03, A39-05, A39-16, A39-18
# ---------------------------------------------------------------------------------------------


def _ordered_yield_gl_test(ref, alt, error, het, inverse, rx, ry, m0, m2):
    """Local scalar wrapper around live ordered_yield_gl_hoisted (A38-D09 retired unused ordered_yield_gl)."""
    dp = ref + alt
    if dp <= 0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    e_c = min(max(error, 1e-12), 1.0 - 1e-12)
    l00 = alt * math.log(e_c) + ref * math.log1p(-e_c)
    l11 = ref * math.log(e_c) + alt * math.log1p(-e_c)
    b_alt, b_ref = yield_loss.library_allele_balance(e_c, het)
    conc = (1.0 / inverse) if inverse > 1e-12 else 0.0
    bb_d = (math.lgamma(conc) - math.lgamma(dp + conc)) if inverse > 1e-12 else 0.0
    return yield_loss.ordered_yield_gl_hoisted(ref, alt, e_c, b_alt, b_ref, inverse, conc, l00, l11, bb_d, rx, ry, m0, m2)


def test_a08_b01_yield_loss_betabinom_hemizygous_continuity_and_swap():
    """Beta-binomial hemizygous limit ry -> 0 must match binomial homozygote continuously (zero jump)
    and preserve exact 0/1 REF/ALT swap equivariance even with b_alt != 0.5."""
    err = 0.01
    inv = 0.04
    for het in (0.5, 0.45, 0.57):
        for ref, alt in ((8, 2), (15, 0), (0, 12), (6, 9)):
            # At ry = 0: homologue 2 contributes zero reads -> g10 == g11 and g01 == g00 exactly.
            g00, g01, g10, g11 = _ordered_yield_gl_test(ref, alt, err, het, inv, 1.0, 0.0, 0.0, 0.0)
            assert_allclose(g10, g11, **_TOL)
            assert_allclose(g01, g00, **_TOL)

            # Continuity as ry -> 0+: tiny ry = 1e-11 must agree closely with ry = 0.
            t00, t01, t10, t11 = _ordered_yield_gl_test(ref, alt, err, het, inv, 1.0, 1e-11, 0.0, 0.0)
            assert_allclose([t00, t01, t10, t11], [g00, g01, g10, g11], rtol=1e-8, atol=1e-9)

            # At rx == ry == 1.0: h_mix = 1.0 so inv_eff == inv identically (even for het != 0.5).
            e00, e01, e10, e11 = _ordered_yield_gl_test(ref, alt, err, het, inv, 1.0, 1.0, 0.0, 0.0)
            assert_allclose(e01, e10, **_TOL)
            dp = ref + alt
            conc = 1.0 / inv
            bb_d = math.lgamma(conc) - math.lgamma(dp + conc)
            l00 = alt * math.log(err) + ref * math.log1p(-err)
            l11 = ref * math.log(err) + alt * math.log1p(-err)
            l_het = yield_loss.betabinom_log_pq(alt, ref, het, 1.0 - het, inv, conc, bb_d)
            top = max(l00, l11, l_het)
            raw = np.array([math.exp(l00 - top), math.exp(l_het - top), math.exp(l_het - top), math.exp(l11 - top)])
            raw /= raw[0] + raw[3] + 0.5 * (raw[1] + raw[2])
            assert_allclose([e00, e01, e10, e11], raw, **_TOL)

            # 0/1 REF/ALT swap equivariance: (ref, alt, het) -> (alt, ref, 1 - het) swaps g00<->g11, g01<->g10.
            for rx, ry in ((1.0, 0.0), (1.0, 0.3), (1.0, 1.0)):
                f00, f01, f10, f11 = _ordered_yield_gl_test(ref, alt, err, het, inv, rx, ry, 0.0, 0.0)
                s00, s01, s10, s11 = _ordered_yield_gl_test(alt, ref, err, 1.0 - het, inv, rx, ry, 0.0, 0.0)
                assert_allclose([s00, s01, s10, s11], [f11, f10, f01, f00], **_TOL)

    # Cancellation-free small-inv branch matches exact Binomial log-kernel.
    ll_small_inv = yield_loss.betabinom_log_pq(7, 13, 0.45, 0.55, 1e-12, 1e12, 0.0)
    ll_binom = 7 * math.log(0.45) + 13 * math.log(0.55)
    assert_allclose(ll_small_inv, ll_binom, **_TOL)


def test_a08_b02_calibration_k30_negative_entry_mirror_invariance_and_uncalled():
    """Calibration H4 Viterbi DP must be chromosome-mirror invariant at K=30 and entry < 0,
    and BLAS emission precomputation must handle uncalled (-1) founder entries identically."""
    rng = np.random.default_rng(44502)
    k, n_samples, n_bins, spb = 30, 6, 4, 3
    length = n_bins * spb
    rows = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    rows[0, 1] = -1  # exercise uncalled allele path in _state_emissions_blas
    rows[k - 1, length - 2] = -1
    gl = rng.uniform(0.05, 1.0, size=(n_samples, length, 3))
    gl /= gl.sum(axis=-1, keepdims=True)
    logl = np.ascontiguousarray(np.log(gl), dtype=np.float64)
    q0 = np.full((n_samples, length), 0.25)
    q2 = np.full((n_samples, length), 0.25)
    q1 = 1.0 - (q0 + q2)
    coh_ll = np.ascontiguousarray(np.log((q0 * gl[..., 0] + q2 * gl[..., 2]) + q1 * gl[..., 1]))
    oref = np.ascontiguousarray(np.logaddexp(math.log(0.5) + logl[..., 0], math.log(0.5) + logl[..., 1]))
    oalt = np.ascontiguousarray(np.logaddexp(math.log(0.5) + logl[..., 1], math.log(0.5) + logl[..., 2]))

    bin_starts = np.arange(0, length, spb, dtype=np.int64)
    bin_stops = bin_starts + spb
    first_idx, second_idx = np.triu_indices(k)
    first_idx = np.ascontiguousarray(first_idx, dtype=np.int64)
    second_idx = np.ascontiguousarray(second_idx, dtype=np.int64)
    penalties = np.array([1.2, 0.8, 2.5], dtype=np.float64)

    for entry in (-4.2, -1.5, 0.0, 3.5):
        dom_f, dom_s, panel, car_a, car_b = shared_cal._cal_assign_binned_kernel(
            logl,
            coh_ll,
            oref,
            oalt,
            rows,
            bin_starts,
            bin_stops,
            first_idx,
            second_idx,
            penalties,
            entry,
            2.0**-13,
        )
        # Chromosome mirror: reverse site axis and penalty order.
        dom_f_m, dom_s_m, panel_m, car_a_m, car_b_m = shared_cal._cal_assign_binned_kernel(
            np.ascontiguousarray(logl[:, ::-1, :]),
            np.ascontiguousarray(coh_ll[:, ::-1]),
            np.ascontiguousarray(oref[:, ::-1]),
            np.ascontiguousarray(oalt[:, ::-1]),
            np.ascontiguousarray(rows[:, ::-1]),
            bin_starts,
            bin_stops,
            first_idx,
            second_idx,
            np.ascontiguousarray(penalties[::-1]),
            entry,
            2.0**-13,
        )
        assert_allclose(panel_m, panel[:, ::-1], **_TOL)
        assert_array_equal(dom_f_m, dom_f)
        assert_array_equal(dom_s_m, dom_s)
        assert_array_equal(car_a_m, car_a[:, ::-1])
        assert_array_equal(car_b_m, car_b[:, ::-1])


def test_a08_b03_a39_03_cohort_gather_negative_bool_n1_subnormal_and_dedup():
    """PaintingCohort.gather handles negative/bool/slice/list indices and N=1 without NaN;
    _fit_window rescales subnormals and deduplicated path matches direct EM."""
    rng = np.random.default_rng(44503)
    n, length = 12, 20
    ev_loo = rng.uniform(0.1, 0.9, size=(n, length, 2))
    ev_loo /= ev_loo.sum(axis=-1, keepdims=True)
    own_full = rng.uniform(0.1, 0.9, size=(n, length, 2))
    own_full /= own_full.sum(axis=-1, keepdims=True)
    own_full = own_full.astype(np.float32)

    # Full-component PaintingCohort: check negative, boolean, slice, and list column indexing.
    piece = shared_cohort.GenotypePredictions(
        sites=np.arange(length, dtype=np.int64),
        own=own_full,
        sums=own_full.sum(axis=0, dtype=np.float64),
    )
    pc = shared_cohort.PaintingCohort(evidence=ev_loo, predictions=(piece,))
    neg_idx = np.array([-1, -5, 2], dtype=np.int64)
    bool_mask = np.zeros(length, dtype=bool)
    bool_mask[[1, 4, 19]] = True

    got_neg = pc.gather(slice(None), neg_idx)
    got_pos = pc.gather(slice(None), np.array([length - 1, length - 5, 2], dtype=np.int64))
    assert got_neg.dtype == np.float64
    assert_allclose(got_neg, got_pos, **_TOL)

    got_bool = pc.gather(slice(1, 5), bool_mask)
    got_list = pc.gather(slice(1, 5), [1, 4, 19])
    assert got_bool.dtype == np.float64 and got_list.dtype == np.float64
    assert_allclose(got_bool, got_list, **_TOL)

    # N = 1 sample must never produce NaN in painting_leave_one_out or PaintingCohort.gather.
    single_own = np.array([[[0.7, 0.3], [0.2, 0.8]]], dtype=np.float32)
    loo_1 = shared_cohort.painting_leave_one_out(single_own, single_own.sum(axis=0, dtype=np.float64), 1)
    assert np.all(np.isfinite(loo_1))
    assert_allclose(loo_1, 0.25, **_TOL)

    pc_1 = shared_cohort.PaintingCohort(
        evidence=ev_loo[:1, :2],
        predictions=(
            shared_cohort.GenotypePredictions(
                sites=np.array([0, 1], dtype=np.int64),
                own=single_own,
                sums=single_own.sum(axis=0, dtype=np.float64),
            ),
        ),
    )
    g1 = pc_1.gather(slice(None), np.array([0, 1]))
    assert np.all(np.isfinite(g1)) and g1.dtype == np.float64
    assert_allclose(g1, ev_loo[:1, :2], **_TOL)

    # gather_laws handles mixed sample/column index types without numpy broadcast crash.
    src = rng.uniform(0.1, 0.9, size=(6, 10, 2))
    got_gl = shared_cohort.gather_laws(src, np.array([1, 3, 7, 9]), np.array([0, 2, 5]))
    assert_allclose(got_gl, src[np.array([0, 2, 5])][:, np.array([1, 3, 7, 9])], **_TOL)

    # Subnormal GLs (1e-315) and huge GLs (1e200) must produce finite cohort frequencies.
    gl_sub = np.full((8, 6, 3), 1e-315, dtype=np.float64)
    gl_sub[:, :, 0] *= 10.0
    gl_sub[:, 3:, :] = 1e200
    obs_sub = np.ones((8, 6), dtype=bool)
    q_sub, loo_sub = shared_cohort.leave_one_out_frequencies(gl_sub, obs_sub, 6, full_cohort=True)
    assert np.all(np.isfinite(q_sub)) and np.all(np.isfinite(loo_sub))
    assert_allclose(q_sub.sum(axis=-1), 1.0, **_TOL)

    # Deduplicated _fit_window (repeated GL triples across N=40 samples) matches direct Newton path.
    base_triples = np.array([[0.9, 0.08, 0.02], [0.05, 0.9, 0.05], [0.01, 0.04, 0.95]])
    choices = rng.integers(0, 3, size=(40, 12))
    gl_rep = base_triples[choices]
    obs_rep = np.ones((40, 12), dtype=bool)
    q_fast, loo_fast = shared_cohort.leave_one_out_frequencies(gl_rep, obs_rep, 12, full_cohort=True)
    # Perturb slightly by unique tiny values to force non-deduped path (U == N) and verify agreement.
    eps = np.linspace(0.0, 1e-12, 40)[:, None, None]
    gl_uniq = np.clip(gl_rep + eps, 1e-15, None)
    gl_uniq /= gl_uniq.sum(axis=-1, keepdims=True)
    q_ref, loo_ref = shared_cohort.leave_one_out_frequencies(gl_uniq, obs_rep, 12, full_cohort=True)
    assert_allclose(q_fast, q_ref, rtol=1e-7, atol=1e-8)
    assert_allclose(loo_fast, loo_ref, rtol=1e-5, atol=1e-6)


def test_a08_b04_b06_b12_p01_copying_model_edges_and_release_batching():
    """copying_model handles L=0, K=0, negative intervals, and bounded-batch release_statistics."""
    rng = np.random.default_rng(44504)
    empty_gl = np.empty((2, 0, 3), dtype=np.float64)
    empty_obs = np.empty((2, 0), dtype=bool)
    empty_cohort = np.empty((2, 0, 2), dtype=np.float64)
    empty_int = np.empty(0, dtype=np.float64)
    block0 = copying_model.PreparedBlock(empty_gl, empty_obs, empty_int, 1.0, 0.1, cohort=empty_cohort)
    assert block0.state_prior(np.empty(0, dtype=np.float64)).tolist() == [1.0]

    # Negative intervals_morgans clamped to 0.0 (no NaN transitions).
    gl = rng.uniform(0.05, 1.0, size=(6, 10, 3))
    gl /= gl.sum(axis=-1, keepdims=True)
    obs = np.ones((6, 10), dtype=bool)
    coh = np.full((6, 10, 2), 0.25, dtype=np.float64)
    neg_intervals = np.full(9, -1e-4, dtype=np.float64)
    block1 = copying_model.PreparedBlock(gl, obs, neg_intervals, 1.0, 0.1, cohort=coh, threads=1)
    block4 = copying_model.PreparedBlock(gl, obs, neg_intervals, 1.0, 0.1, cohort=coh, threads=4)
    assert np.all(block1.rates >= 0.0)
    panel = rng.integers(0, 2, size=(4, 10), dtype=np.int64)
    freqs = np.full(4, 0.25, dtype=np.float64)
    stats1 = copying_model.release_statistics(panel, freqs, block1, 1.0, 1e-4)
    stats4 = copying_model.release_statistics(panel, freqs, block4, 1.0, 1e-4)
    assert np.all(np.isfinite(stats1["conditional_flip_gains"]))
    assert_allclose(stats1["conditional_flip_gains"], stats4["conditional_flip_gains"], **_TOL)
    assert_allclose(stats1["occupancy"], stats4["occupancy"], **_TOL)
    assert_array_equal(stats1["supporters"], stats4["supporters"])


def test_a08_b05_b07_b08_b09_b10_shared_helpers():
    """Observation, material, misfit, emissions, and reads edge cases."""
    # observation.miss_rates bool mask + count_log_likelihoods L=0 & error=0 & high depth + centred_log_likelihood(0,0)
    gl_dummy = np.ones((2, 4, 3), dtype=np.float64) / 3.0
    mask = np.array([True, False, True, False], dtype=bool)
    rates, hom_f = observation.miss_rates(gl_dummy, columns=mask)
    assert rates.shape == (2,) and np.all(rates == 0.0) and hom_f == observation.HOMOZYGOTE_MISS_FACTOR
    assert math.isfinite(observation.centred_log_likelihood(0.0, 0.0))

    empty_ll = observation.count_log_likelihoods(
        np.empty((2, 0), dtype=np.int32),
        np.empty((2, 0), dtype=np.int32),
        np.array([0.01, 0.01]),
        np.array([0.5, 0.5]),
        0.0,
    )
    assert empty_ll.shape == (2, 0, 3)

    ref_c = np.array([[10, 0, 5, 5000]], dtype=np.int32)
    alt_c = np.array([[0, 10, 5, 0]], dtype=np.int32)
    ll_e0 = observation.count_log_likelihoods(
        ref_c[:, :3],
        alt_c[:, :3],
        np.array([0.0]),
        np.array([0.5]),
        0.0,
    )
    assert not np.any(np.isnan(ll_e0))
    ll_spike = observation.count_log_likelihoods(
        ref_c,
        alt_c,
        np.array([0.01]),
        np.array([0.48]),
        0.05,
    )
    assert np.all(np.isfinite(ll_spike))
    # Hom log-likelihood omits binomial coeff C(5000, 0) = 1 (log C = 0), so matches binom.logpmf exactly.
    assert_allclose(ll_spike[0, 3, 0], stats.binom.logpmf(0, 5000, 0.01), **_TOL)

    # material.unit_count floating boundaries and non-positive total
    assert material.unit_count(0.0, 0.1, 0.05) == 1
    assert material.unit_count(-5.0, 0.1, 0.05) == 1
    assert material.unit_count(0.3, 0.1, 0.05) == 3
    assert material.unit_count(1.2, 0.4, 0.2) == 3

    # misfit: site_frequency empty / monomorphic; row_code uncalled -1 swap symmetry
    assert_allclose(misfit.site_frequency(np.empty((0, 3, 2), dtype=np.float64)), [0.5, 0.5, 0.5], **_TOL)
    mono = np.tile(np.array([[[1.0, 0.0]]]), (5, 2, 1))
    f_mono = misfit.site_frequency(mono)
    assert np.all((f_mono > 0.0) & (f_mono < 1.0))
    rows_a = np.array([[0, 1, -1]], dtype=np.int8)
    rows_b = np.array([[1, 0, -1]], dtype=np.int8)
    assert_allclose(
        misfit.row_code(rows_a, np.array([0.2, 0.3, 0.25])), misfit.row_code(rows_b, np.array([0.8, 0.7, 0.75])), **_TOL
    )

    # emissions.robust_log_likelihood non-positive likelihood
    assert math.isfinite(shared_emissions.robust_log_likelihood(0.0))
    assert math.isfinite(shared_emissions.robust_log_likelihood(-1.0))

    # reads: deep_depth(<=0) raises ValueError, offset_posteriors_fast L=0, class_likelihoods_fast error=0
    with pytest.raises(ValueError):
        shared_reads.deep_depth(0, 0.0)
    with pytest.raises(ValueError):
        shared_reads.deep_depth(0, -1e-6)

    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters

    rp = ReadStateParameters(offsets=3)
    surv = shared_reads.no_survival(rp)
    tables_0 = shared_reads.build_tables(np.empty(0, dtype=np.int64), surv, np.array([2.0]), 8, 0, rp)
    post0, ops0, cov0 = shared_reads.offset_operators_fast(
        np.empty((1, 0), dtype=np.int64),
        np.array([2.0]),
        0.0,
        tables_0,
    )
    assert post0.shape == (0, 1, 3) and ops0.shape == (0, 1, 3, 3) and cov0.shape == (1, 0, 3)

    gaps_r = np.array([0, 200, 300], dtype=np.int64)
    tables_r = shared_reads.build_tables(gaps_r, surv, np.array([3.0, 4.0]), 12, 0, rp)
    ref_r = np.array([[4, 0, 2], [0, 5, 3]], dtype=np.int64)
    alt_r = np.array([[0, 4, 2], [3, 0, 1]], dtype=np.int64)
    post_r, _, _ = shared_reads.offset_operators_fast(ref_r + alt_r, np.array([3.0, 4.0]), 0.05, tables_r)
    cl_fast = shared_reads.class_likelihoods_fast(ref_r, alt_r, np.array([0.0, 0.01]), post_r, tables_r)
    cl_lim = shared_reads.class_likelihoods_fast(ref_r, alt_r, np.array([1e-12, 0.01]), post_r, tables_r)
    assert np.all(np.isfinite(cl_fast))
    assert_allclose(cl_fast, cl_lim, rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------------------------
# 2. science/evidence/ & stages/evidence/ — A09-02..17, A37-09, A37-14, A39-07
# ---------------------------------------------------------------------------------------------


def test_a09_02_a09_09_a09_11_read_sharing_and_tail():
    """Sub-Poisson depths must not inject false tail sharing; apply_tail is mirror-invariant on
    arbitrary chromosome spans; int32 and int64 depth give identical read_sharing results."""
    rng = np.random.default_rng(99)
    n, length = 30, 8_000
    pos = np.arange(length, dtype=np.int64) * 400 + 1  # ~3.2 Mb span
    depth_sub = np.zeros((n, length), dtype=np.int32)
    for i, sc in enumerate(np.linspace(0.7, 1.3, n)):
        nt = max(8, int(round(24 * sc)))
        sp = rng.poisson(1.5 * sc, size=length - 1)
        d = rng.binomial(nt, 0.25, size=length)  # sub-Poisson Fano ~ 0.75
        d[:-1] += sp
        d[1:] += sp
        depth_sub[i] = d

    sh_i32 = rs.read_sharing(depth_sub, pos)
    sh_i64 = rs.read_sharing(depth_sub.astype(np.int64), pos)
    assert_allclose(sh_i32.excess, sh_i64.excess, **_TOL)
    assert sh_i32.range_bp == sh_i64.range_bp
    assert sh_i32.dispersion < 1.0

    # A09-02: sub-Poisson depths inject zero false tail sharing.
    sh_tail = rst.apply_tail(sh_i32, depth_sub, pos)
    assert sh_tail.applied_tail is None
    assert sh_tail.neighbour_weight == sh_i32.neighbour_weight

    # A09-09: apply_tail is mirror-invariant on an arbitrary non-1-Mb-aligned span P!
    rng2 = np.random.default_rng(7123)
    pair_starts = np.concatenate([b * 1_000_000 + np.arange(60, dtype=np.int64) * 10_000 + 37_000 for b in range(4)])
    pos_t = np.ascontiguousarray(np.column_stack((pair_starts, pair_starts + 150)).ravel(), dtype=np.int64)
    base_d = rng2.poisson(4.0, size=(16, len(pos_t))).astype(np.int64)
    sh_base = rs.read_sharing(base_d, pos_t)
    from dataclasses import replace

    sh_stop = replace(sh_base, status="resolved_within", range_bp=100, dispersion=max(1.05, sh_base.dispersion))
    shared_m = rng2.poisson(4.0, size=(16, len(pair_starts)))
    indep_m = rng2.poisson(1.0, size=(16, len(pair_starts), 2))
    tail_d = np.ascontiguousarray((shared_m[..., None] + indep_m).reshape(16, -1), dtype=np.int32)
    res_fwd = rst.apply_tail(sh_stop, tail_d, pos_t)
    assert res_fwd.applied_tail is not None

    span_p = int(pos_t[0] + pos_t[-1]) + 123_456  # arbitrary non-1Mb-aligned chromosome length
    pos_mir = np.ascontiguousarray(span_p - pos_t[::-1], dtype=np.int64)
    tail_d_mir = np.ascontiguousarray(tail_d[:, ::-1], dtype=np.int32)
    res_mir = rst.apply_tail(sh_stop, tail_d_mir, pos_mir)
    assert res_mir.applied_tail is not None
    assert_allclose(res_mir.applied_tail, res_fwd.applied_tail, **_TOL)


def test_a09_03_a09_04_a39_07_site_quality_peak_core_guards():
    """_peak_core must never produce negative SD, exploding valley SD, reverse flip on lo==hi,
    or np.histogram crash on sub-50-ULP spans."""
    # A09-03 (1): smooth=1 bimodal depth -> sd_left must be >= 0 (was -13.16 causing 100% wipeout).
    d_neg = np.concatenate(
        [
            np.full(400, 10.0),
            np.full(260, 11.0),
            np.full(250, 12.0),
            np.full(350, 13.0),
            np.full(450, 14.0),
            np.full(350, 15.0),
            np.full(150, 16.0),
            np.full(50, 17.0),
            np.full(20, 18.0),
        ]
    )
    core_neg = sq._peak_core(d_neg, smooth=1, integer=True, reverse=False)
    assert core_neg["sd_left"] >= 0.0 and core_neg["sd_right"] >= 0.0
    lo_n, hi_n = sq._bounds(core_neg, 0.5)
    assert np.mean((d_neg < lo_n) | (d_neg > hi_n)) < 0.05

    # A09-03 (2): smooth=5 right valley c=1 vs c=0 must not explode sd_right or let repeats escape r1.
    d_rexp = np.concatenate(
        [
            np.full(50, 10.0),
            np.full(200, 11.0),
            np.full(600, 12.0),
            np.full(600, 13.0),
            np.full(600, 14.0),
            np.full(600, 15.0),
            np.full(600, 16.0),
            np.full(1, 17.0),
            np.full(500, 18.0),
            np.full(500, 19.0),
            np.full(510, 20.0),
            np.full(15, 100.0),
        ]
    )
    core_r = sq._peak_core(d_rexp, smooth=5, integer=True, reverse=False)
    assert core_r["sd_right"] < 15.0
    _, hi_r = sq._bounds(core_r, 0.5)
    assert int(np.sum((d_rexp == 100.0) & (d_rexp > hi_r))) == 15

    # A09-04: degenerate lo == hi for integer=False must return sd=0 and agree under reverse=False/True.
    x_deg = np.concatenate([np.zeros(996), np.full(4, 0.25)])
    c_fwd = sq._peak_core(x_deg, smooth=5, integer=False, reverse=False)
    c_rev = sq._peak_core(x_deg, smooth=5, integer=False, reverse=True)
    assert c_fwd["sd_left"] == 0.0 and c_fwd["sd_right"] == 0.0
    assert c_rev["sd_left"] == 0.0 and c_rev["sd_right"] == 0.0
    assert sq._bounds(c_fwd, 0.5) == (-np.inf, np.inf)
    assert sq._bounds(c_rev, 0.5) == (-np.inf, np.inf)

    # A39-07: sub-50-ULP positive span must not crash np.histogram.
    eps = np.spacing(1.0)
    x_ulp = np.concatenate([np.ones(500), np.full(500, 1.0 + 10.0 * eps)])
    c_ulp = sq._peak_core(x_ulp, smooth=5, integer=False, reverse=False)
    assert c_ulp["sd_left"] == 0.0 and c_ulp["sd_right"] == 0.0
    assert sq._bounds(c_ulp, 0.5) == (-np.inf, np.inf)


def test_a37_09_a09_06_sample_quality_mirror_bounds_and_tie_invariant():
    """_region_anchors / _region_weights must be exact under chromosome mirror without 16 <-> 17 parity jumps
    (v4.53.0 D03-41); ev.qc.minor_allele must satisfy inside_tie <= decisions."""
    for n, r in ((103, 10), (104, 10), (101, 9), (1000, 16), (17, 4)):
        pos = np.arange(n, dtype=np.int64) * 500 + 100
        span = int(pos[0] + pos[-1]) + 777
        pos_mir = np.ascontiguousarray(span - pos[::-1], dtype=np.int64)
        anc_fwd = sqc._region_anchors(pos, r)
        anc_mir = sqc._region_anchors(pos_mir, r)
        assert len(anc_fwd) == len(anc_mir) == min(r, n)
        r0f, w0f, r1f, w1f = sqc._region_weights(anc_fwd, pos)
        r0m, w0m, r1m, w1m = sqc._region_weights(anc_mir, pos_mir)
        k = len(anc_fwd)
        mat_f = np.zeros((n, k), dtype=np.float64)
        mat_f[np.arange(n), r0f] += w0f
        mat_f[np.arange(n), r1f] += w1f
        mat_m = np.zeros((n, k), dtype=np.float64)
        mat_m[np.arange(n), r0m] += w0m
        mat_m[np.arange(n), r1m] += w1m
        assert_allclose(mat_m, mat_f[::-1, ::-1], rtol=1e-9, atol=1e-10)

    # End-to-end mirror invariance of sample_quality.assess_counts on n=103, R=10.
    rng = np.random.default_rng(44509)
    n_samples, n_sites = 8, 103
    pos = np.arange(n_sites, dtype=np.int64) * 1_000 + 1
    depth = rng.poisson(20, size=(n_samples, n_sites))
    alt = rng.binomial(depth, 0.01)
    alt[0, :40] = rng.binomial(depth[0, :40], 0.14)
    counts = np.stack((depth - alt, alt), axis=-1).astype(np.int32)
    params = SampleQualityParameters(minimum_samples=n_samples, artefact_regions=10)
    sh = rs.read_sharing(np.zeros((n_samples, n_sites), dtype=np.int32), pos)
    res_fwd = sqc.assess_counts(
        counts,
        pos,
        np.ones(n_sites, bool),
        0.5,
        0.01,
        params,
        read_sharing=sh,
    )
    pos_mir = np.ascontiguousarray(int(pos[0] + pos[-1]) + 999 - pos[::-1], dtype=np.int64)
    counts_mir = np.ascontiguousarray(counts[:, ::-1, :])
    res_mir = sqc.assess_counts(
        counts_mir,
        pos_mir,
        np.ones(n_sites, bool),
        0.5,
        0.01,
        params,
        read_sharing=sh,
    )
    assert_array_equal(res_fwd.flagged, res_mir.flagged)
    assert_allclose(res_fwd.lrt, res_mir.lrt, **_TOL)

    # A09-06: inside_tie <= decisions even when many common polymorphic sites have exact alt_total == ref_total.
    counts_tie = np.full((8, 60, 2), 10, dtype=np.int32)  # every site has alt_total == ref_total == 80, >2 carriers
    res_tie = sqc.assess_counts(
        counts_tie,
        np.arange(60, dtype=np.int64) * 1000 + 1,
        np.ones(60, bool),
        0.5,
        0.01,
        SampleQualityParameters(minimum_samples=8, artefact_regions=4),
        read_sharing=sh,
    )
    for entry in res_tie.tie_events.entries:
        assert entry.inside_tie <= entry.decisions


def test_a09_05_a09_07_a09_10_read_model_and_likelihoods_and_compact():
    """_polish_step rejects uphill steps; fit_shared converges on 100%-het F1 cohorts;
    select returns None on zero exposure; likelihoods handles depth=50,000 spikes; the compact pair scanner masks int32."""

    # A09-05: _polish_step must reject non-descent (predicted <= 0) uphill step.
    def quad(x):
        return float(x[0] ** 2), np.array([2.0 * x[0]])

    x0 = np.array([1.0])
    f0, g0 = quad(x0)
    assert (
        rm_fit._polish_step(quad, x0, f0, g0, np.array([5.0]), np.array([0]), np.array([-10.0]), np.array([10.0]))
        is None
    )

    # A09-07: fit_shared converges on 100%-het F1 cohort (no SharedStationarityError fallback).
    rng = np.random.default_rng(44507)
    n, length = 12, 2_000
    pos = np.arange(1, length + 1, dtype=np.int64) * 2_000
    d = rng.poisson(6.0, size=(n, length))
    a = rng.binomial(d, 0.48)
    counts_f1 = np.ascontiguousarray(np.stack((d - a, a), axis=-1), dtype=np.int32)
    cfg = ReadModelParameters()
    tr, _, dc, ac, _, _ = cal.histograms(counts_f1, pos, cfg)
    shared = rm_fit.fit_shared(tr, dc, ac, cfg)
    assert shared.success
    _, het = shared.error_and_heterozygote()
    assert_allclose(np.mean(het), 0.48, rtol=0.0, atol=0.03)

    # A09-10: calibrate.select with zero exposure returns (None, []).
    sel, steps = cal.select(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        ["binomial", "sample_binomial"],
        cfg,
        exposure=np.array([0, 0]),
    )
    assert sel is None and steps == []

    # A09-15: likelihoods_by_sample handles depth=50,000 spikes accurately (binomial & beta-binomial).
    counts_sp = np.array([[[50_000, 0], [25_000, 25_000], [10, 5]]], dtype=np.int32)
    err = np.array([0.01])
    het = np.array([0.48])
    for het_inv in (0.0, 0.05, 1e-6):
        got = likelihoods.likelihoods_by_sample(counts_sp, err, het, het_inv, 64)
        assert np.all(np.isfinite(got))
        assert_allclose(got.sum(axis=-1), 1.0, **_TOL)
        # Verify depth=15 cell against scipy reference.
        if het_inv == 0.0:
            l0 = stats.binom.logpmf(5, 15, 0.01)
            l1 = stats.binom.logpmf(5, 15, 0.48)
            l2 = stats.binom.logpmf(5, 15, 0.99)
        else:
            k_c = 1.0 / het_inv
            l0 = stats.binom.logpmf(5, 15, 0.01)
            l1 = stats.betabinom.logpmf(5, 15, 0.48 * k_c, 0.52 * k_c)
            l2 = stats.binom.logpmf(5, 15, 0.99)
        lv = np.array([l0, l1, l2])
        exp_p = np.exp(lv - lv.max())
        exp_p /= exp_p.sum()
        assert_allclose(got[0, 2], exp_p, **_TOL)

    # A09-10: sign extension of a negative ALT depth must not collapse distinct tail keys.
    neg_pairs = np.array([[5, -1], [0, -1], [5, 1]], dtype=np.int32)
    neg_pairs.flags.writeable = False
    distinct, _, _, keys, _ = compact._scan_one_sample(neg_pairs)
    assert distinct == 3 and len(keys) == 2


def test_a09_08_a09_09_a09_15_records_slices_and_mirror_search_alleles(tmp_path):
    """LikelihoodWindows/PairWindows clamp inverted empty slices and reject strided slices;
    _search_alleles_reversed is mirror-invariant and toggles on REF/ALT swap."""
    # A09-09 / A37-14: _search_alleles_reversed mirror invariance & swap toggle.
    ref = ["A", "T"]
    alt = ["C", "G"]
    fwd = ev_tasks._search_alleles_reversed(ref, alt)
    mir = ev_tasks._search_alleles_reversed(ref[::-1], alt[::-1])
    swp = ev_tasks._search_alleles_reversed(alt, ref)
    assert fwd == mir
    assert swp == (not fwd)

    # Balanced outer pair skips inward to first asymmetric pair.
    ref2 = ["A", "T", "C"]
    alt2 = ["C", "G", "A"]
    assert ev_tasks._search_alleles_reversed(ref2, alt2) == ev_tasks._search_alleles_reversed(ref2[::-1], alt2[::-1])
    assert ev_tasks._search_alleles_reversed(alt2, ref2) == (not ev_tasks._search_alleles_reversed(ref2, alt2))

    # A09-08: LikelihoodWindows & PairWindows empty inverted slice & strided slice rejection.
    rng = np.random.default_rng(44508)
    n_samples, n_sites = 6, 80
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 1_000
    counts = rng.integers(0, 6, size=(n_samples, n_sites, 2), dtype=np.int32)
    reads = ContigReads("c1", tuple(f"s{i}" for i in range(n_samples)), positions, counts)
    ev_cfg = EvidenceParameters(
        site_quality=SiteQualityParameters(enabled=False),
        sample_quality=SampleQualityParameters(enabled=False),
        read_model=ReadModelParameters(enabled=False),
    )
    prepared = prepare_contig(reads, ev_cfg, team=1)
    store = CheckpointStore(tmp_path / "run", nthreads=1)
    cfile = store.scatter_view("c1").contig
    ev_records.write(cfile, prepared, "id_test", payload_identity="p_test")

    with ev_records.open_arrays(cfile, ("likelihoods", "counts", "observed"), expected_identity="id_test") as win:
        lw = win["likelihoods"]
        cw = win["counts"]
        cols = np.array([0, 5, 10], dtype=np.int64)
        # Inverted empty slice: 0 bytes and empty CodedLikelihoods/PairArray (no negative bytes or IndexError).
        assert lw.resident_bytes(len(cols), slice(5, 2)) == 0
        assert cw.resident_bytes(len(cols), slice(5, 2)) == 0
        res_empty = lw.resident_columns(cols, slice(5, 2))
        assert len(res_empty.widths) == 0 and res_empty.sites == len(cols)
        obs_empty = cw.resident_columns(cols, res_empty, slice(5, 2))
        assert obs_empty.shape == (0, len(cols), 2)
        # Strided slice: raises ValueError instead of silently ignoring step.
        with pytest.raises(ValueError, match="strided"):
            lw.resident_bytes(len(cols), slice(0, 6, 2))
        with pytest.raises(ValueError, match="strided"):
            lw.resident_columns(cols, slice(0, 6, 2))
        with pytest.raises(ValueError, match="strided"):
            cw.resident_bytes(len(cols), slice(0, 6, 2))
        with pytest.raises(ValueError, match="strided"):
            cw.resident_columns(cols, res_empty, slice(0, 6, 2))

    # A09-15 / A38-D09: load roundtrips cleanly via consolidated _layout/header reads (retired dead load_dense).
    loaded = ev_records.load(cfile, expected_identity="id_test", counts=True)
    assert loaded.contig == "c1" and loaded.counts.shape == (n_samples, n_sites, 2)
    assert not hasattr(ev_records, "load_dense")


def test_adv2_f3_f4_count_log_likelihoods_and_degenerate_het_balance():
    """ADV-2 F3/F4: count_log_likelihoods avoids gammaln cancellation at small inverse and NaN at balance in {0,1};
    likelihoods_into / checked kernels handle h_s in {0.0, 1.0} with het_inv >= 1e-5 and depth > lookup_depth."""
    # F3a: small inverse -> rising-product / binomial limit matches exact binomial without cancellation.
    ref = np.array([[25]], dtype=np.int64)
    alt = np.array([[25]], dtype=np.int64)
    err = np.array([0.01])
    bal = np.array([0.5])
    exact_het = 25 * math.log(0.5) + 25 * math.log(0.5)
    for inv in (1e-12, 1e-16):
        got = observation.count_log_likelihoods(ref, alt, err, bal, inv)[0, 0]
        assert np.all(np.isfinite(got))
        assert_allclose(got[1], exact_het, rtol=1e-9, atol=1e-9)

    # F3b: balance in {0.0, 1.0} with inverse > 0 never produces NaN (gammaln(0) - gammaln(0)).
    for r_val, a_val, b_val in ((0, 25, 1.0), (25, 0, 0.0), (5, 25, 1.0), (25, 5, 0.0)):
        for inv in (0.05, 1e-8):
            got = observation.count_log_likelihoods(
                np.array([[r_val]], dtype=np.int64),
                np.array([[a_val]], dtype=np.int64),
                err,
                np.array([b_val]),
                inv,
            )[0, 0]
            assert not np.isnan(got).any()

    # F4: likelihoods_into and checked pair/dense kernels with h_s in {0.0, 1.0}, het_inv >= 1e-5, depth > lookup.
    for counts_cell, h_val in (([0, 300], 1.0), ([300, 0], 0.0), ([5, 300], 1.0)):
        counts = np.array([[counts_cell]], dtype=np.int32)
        out = np.empty((1, 1, 3), dtype=np.float64)
        likelihoods.likelihoods_into(counts, np.array([0.01]), np.array([h_val]), 0.05, 256, out)
        assert np.all(np.isfinite(out))
        assert_allclose(out[0, 0].sum(), 1.0, **_TOL)
        # Matches binomial het_inv == 0.0 identically for degenerate h_s.
        ref_out = np.empty((1, 1, 3), dtype=np.float64)
        likelihoods.likelihoods_into(counts, np.array([0.01]), np.array([h_val]), 0.0, 256, ref_out)
        assert_allclose(out, ref_out, **_TOL)
        # Checked pair and dense kernels also agree cleanly with zero bad cells.
        pair_out = np.empty((1, 3), dtype=np.float64)
        bad_pair = likelihoods._sample_pair_likelihoods_checked(
            np.array([counts_cell], dtype=np.int32), 0.01, h_val, 0.05, 305, pair_out, 1e-9
        )
        assert bad_pair == 0 and np.all(np.isfinite(pair_out))
        assert_allclose(pair_out[0], ref_out[0, 0], **_TOL)
        row_ro = np.array([counts_cell], dtype=np.int32)
        row_ro.flags.writeable = False
        dense_out = np.empty((1, 3), dtype=np.float64)
        bad_dense = likelihoods._sample_dense_likelihoods_checked(
            row_ro, 0.01, h_val, 0.05, 256, dense_out, 1e-9
        )
        assert bad_dense == 0 and np.all(np.isfinite(dense_out))
        assert_allclose(dense_out[0], ref_out[0, 0], **_TOL)
