"""Release 4.46.0 tests for A38-K04 (shared diploid redraw primitives) and A38-B06 (alleles unification)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly.alleles import cavity, gap_refit, site_posterior as sp
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.shared import copying_model as cm
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure

pytestmark = pytest.mark.method_unit("u09")


def _dense_transition(pi: np.ndarray, rate: float) -> np.ndarray:
    """Single-homologue redraw matrix T = (1 - r) I + r 1 pi^T."""
    return (1.0 - rate) * np.eye(len(pi)) + rate * np.outer(np.ones(len(pi)), pi)


def test_a38_k04_shared_redraw_primitives_wiring_and_closure():
    """cavity delegates dense 2D redraws to copying_model without bloating JOIN_CODE_ROOTS or stage closures."""
    assert cavity._redraw_forward_inplace is cm.redraw_forward_2d_inplace
    assert cavity._redraw_backward_inplace is cm.redraw_backward_2d_inplace
    assert cavity._redraw_coeffs is cm.redraw_coefficients
    assert cavity._redraw_backward_cell is cm.redraw_backward_cell

    # copying_model remains a lightweight leaf without importing alleles, and JOIN_CODE_ROOTS excludes both.
    cm_closure = set(dependency_closure(("science.shared.copying_model",)))
    assert not any(".assembly." in mod for mod in cm_closure)
    join_closure = set(dependency_closure(JOIN_CODE_ROOTS))
    assert cm.__name__ not in join_closure
    assert cavity.__name__ not in join_closure

    # Dead single-path wrappers removed in A38-B06 stay absent.
    for dead in ("_feedback_needs_guard", "_local_fields", "_flip_gains", "_flip_gains_guarded", "_core_cube", "_core_ball"):
        assert not hasattr(sp, dead)
    for dead in ("_redraw_forward_into", "_redraw_backward_into", "_wb_forward_linear_sample", "_wb_backward_step_linear", "_wb_accum_lr_excess", "_wb_cavity_rescue_lanes"):
        assert not hasattr(gap_refit, dead)


@pytest.mark.parametrize("s", [1, 2, 5, 13, 31])
@pytest.mark.parametrize("rate", [0.0, 1e-6, 0.08, 0.73, 1.0])
def test_a38_k04_redraw_primitives_match_dense_matrix_and_packed_triangle(s: int, rate: float):
    """Shared redraw primitives match exact T^T X T / T X T^T, cavity wrappers, and packed-triangle steps."""
    rng = np.random.default_rng(44601 + 100 * s + int(round(rate * 1e6)))
    raw_pi = rng.uniform(0.05, 1.5, size=s)
    pi = raw_pi / raw_pi.sum()
    t_mat = _dense_transition(pi, rate)

    # Asymmetric and symmetric 2D matrices (unnormalized for asymmetric, normalized for symmetric).
    x_asym = rng.uniform(0.01, 2.0, size=(s, s))
    x_sym = 0.5 * (x_asym + x_asym.T)
    x_sym_norm = x_sym / x_sym.sum()

    ss, sr, rr = cm.redraw_coefficients(rate)
    # Exact algebraic weights within float64 rounding above ULP drift.
    assert_allclose((ss, sr, rr), ((1.0 - rate) ** 2, (1.0 - rate) * rate, rate**2), rtol=1e-12, atol=1e-14)
    assert_allclose(cm.redraw_forward_cell(0.5, 0.3, 0.4, 0.2, 0.7, ss, sr, rr * 0.14), ss * 0.5 + sr * (0.3 * 0.7 + 0.2 * 0.4) + rr * 0.14, rtol=1e-12, atol=1e-14)
    assert_allclose(cm.redraw_backward_cell(0.5, 0.3, 0.4, ss, sr, rr * 0.9), ss * 0.5 + sr * 0.7 + rr * 0.9, rtol=1e-12, atol=1e-14)

    row = np.empty(s, dtype=np.float64)
    col = np.empty(s, dtype=np.float64)
    out = np.empty((s, s), dtype=np.float64)

    for mat, sym in ((x_asym, False), (x_sym_norm, True)):
        ref_f = t_mat.T @ mat @ t_mat
        ref_b = t_mat @ mat @ t_mat.T
        cm.redraw_forward_2d_inplace(mat, pi, rate, row, col, sym, out)
        # Tolerance 1e-10 well above float64 ULP/FMA drift and far below any decision threshold.
        assert_allclose(out, ref_f, rtol=1e-10, atol=1e-12)
        assert_allclose(cavity._redraw_forward(mat, pi, rate), ref_f, rtol=1e-10, atol=1e-12)

        cm.redraw_backward_2d_inplace(mat, pi, rate, row, col, sym, out)
        assert_allclose(out, ref_b, rtol=1e-10, atol=1e-12)
        assert_allclose(cavity._redraw_backward(mat, pi, rate), ref_b, rtol=1e-10, atol=1e-12)

    # Packed upper-triangle _predict_sym_into / _backward_sym_into agree with dense 2D redraws on x_sym_norm.
    iu = np.triu_indices(s)
    packed = np.ascontiguousarray(x_sym_norm[iu], dtype=np.float64)
    p_out = np.empty_like(packed)
    cm._predict_sym_into(packed, pi, rate, row, p_out)
    ref_f_sym = t_mat.T @ x_sym_norm @ t_mat
    assert_allclose(p_out, ref_f_sym[iu], rtol=1e-10, atol=1e-12)

    cm._backward_sym_into(packed, pi, rate, row, p_out)
    ref_b_sym = t_mat @ x_sym_norm @ t_mat.T
    assert_allclose(p_out, ref_b_sym[iu] / ref_b_sym.max(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("k", [3, 8])
def test_a38_k04_cavity_and_unified_rescue_mirror_and_swap_symmetry(k: int):
    """Unified rescue engine and gap_refit_component preserve 0/1 REF/ALT swap and chromosome-mirror symmetry."""
    rng = np.random.default_rng(44620 + k)
    blocks = 6
    spb = 18
    length = blocks * spb
    n_samples = 16
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    # Symmetric site map with wide middle blocks (2 and 3) to exercise multi-subbin internal Morgan propagation.
    step_half = np.concatenate([np.full(spb, 0.0002), np.full(spb, 0.0002), np.full(spb, 0.0012)])
    gaps = np.concatenate([step_half, step_half[::-1]])
    site_morgans = np.cumsum(gaps) - gaps[0]
    intervals = cavity.endpoint_midpoint_intervals(site_morgans, starts, stops)

    h_true = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    h_inf = h_true.copy()
    # Mirror-symmetric duplicate on blocks 2 and 3 (copy row 0 onto row 1, keeping row 0 distinct on flanks).
    h_inf[1, starts[2] : stops[3]] = h_true[0, starts[2] : stops[3]]
    h_rel = h_inf.copy()

    # Carriers covering every founder, with steady row-1 carriers and a slight mismatch on block 2/3.
    dosage = np.zeros((n_samples, length), dtype=np.int64)
    for smp in range(n_samples):
        a = smp % k
        b = (smp + 1) % k
        dosage[smp] = h_true[a] + h_true[b]
    reads = np.maximum(rng.poisson(10.0, size=dosage.shape), 3)
    alt = rng.binomial(reads, np.where(dosage == 0, 0.005, np.where(dosage == 2, 0.995, 0.5)))
    ref = reads - alt
    gl = np.empty((n_samples, length, 3), dtype=np.float64)
    for d, p in enumerate((0.005, 0.5, 0.995)):
        gl[:, :, d] = (p**alt) * ((1.0 - p) ** ref)
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((n_samples, length), dtype=np.bool_)
    cohort = np.full((n_samples, length, 2), 0.25, dtype=np.float64)
    mult = gap_refit.local_row_multiplicity(h_inf, starts, stops)

    params = GapRefitParameters()
    res = gap_refit.gap_refit_component(
        h_inf, h_rel, mult, gl, obs, cohort, starts, stops, intervals, COPYING_RATE, 0.01, params, site_morgans=site_morgans
    )
    # 0/1 REF/ALT swap equivariance.
    res_swap = gap_refit.gap_refit_component(
        complement_calls(h_inf), complement_calls(h_rel), mult, gl[..., ::-1], obs, cohort[..., ::-1],
        starts, stops, intervals, COPYING_RATE, 0.01, params, site_morgans=site_morgans,
    )
    assert_array_equal(res_swap.unmasked, res.unmasked)
    assert_array_equal(res_swap.nondrop_passed, res.nondrop_passed)
    assert_array_equal(res_swap.calls, complement_calls(res.calls))
    assert_allclose(res_swap.delta_own, res.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(res_swap.carrier_mass, res.carrier_mass, rtol=1e-9, atol=1e-10)

    # Chromosome-mirror symmetry on symmetric genetic map.
    m_rev = np.ascontiguousarray(site_morgans[-1] - site_morgans[::-1])
    res_rev = gap_refit.gap_refit_component(
        h_inf[:, ::-1], h_rel[:, ::-1], mult[:, ::-1], gl[:, ::-1, :], obs[:, ::-1], cohort[:, ::-1, :],
        starts, stops, intervals[::-1], COPYING_RATE, 0.01, params, site_morgans=m_rev,
    )
    assert_array_equal(res_rev.unmasked[:, ::-1], res.unmasked)
    assert_array_equal(res_rev.nondrop_passed[:, ::-1], res.nondrop_passed)
    assert_array_equal(res_rev.calls[:, ::-1], res.calls)
    assert_allclose(res_rev.delta_own[:, ::-1], res.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(res_rev.carrier_mass[:, ::-1], res.carrier_mass, rtol=1e-9, atol=1e-10)

    # Direct unified rescue engine mirror symmetry (both linear and 0 cM log-space fallback, with site-flip mask).
    sub = cavity.build_cavity_subbins(starts, stops, site_morgans)
    em_full, em_unc, em_self, em_c2 = cavity._emission_grid_with_code2_pair(h_inf, gl, obs, cohort, sub.starts, sub.stops)
    sr = cavity.block_recombination_probability(sub.intervals_morgans, COPYING_RATE, len(sub.starts), spans_morgans=sub.spans_morgans)
    act = np.array([False, False, True, True, False, False], dtype=np.bool_)
    cid = gap_refit._allele_class_ids(h_inf, starts, stops, act)
    fmask = np.zeros((k, blocks), dtype=np.bool_)
    fmask[1, 2] = fmask[1, 3] = True
    pm = np.zeros((k, len(sub.starts)), dtype=np.bool_)
    pm[k - 1, :] = True
    sw = (sub.stops - sub.starts).astype(np.float64)
    for iv_use in (sub.intervals_morgans, np.zeros_like(sub.intervals_morgans)):
        l1, r1, c1, do1, dm1, pf1 = gap_refit._cavity_block_rescue(
            em_full, em_full, em_unc, em_self, sr, iv_use, COPYING_RATE, 0.01,
            sub.block_sub_starts, sub.block_sub_stops, act, cid,
            em_c2_c2=em_c2, partner_unmasked_sub=pm, sub_weights=sw,
            h_inf=h_inf, gl=gl, observed=obs, law=cohort,
            sub_starts=sub.starts, sub_stops=sub.stops, eval_flip_mask=fmask,
        )
        # Swap left<->right on reversed sub-bins (symmetric subbin layout).
        n_sub = len(sub.starts)
        bs_rev = np.ascontiguousarray(n_sub - sub.block_sub_stops[::-1], dtype=np.int64)
        be_rev = np.ascontiguousarray(n_sub - sub.block_sub_starts[::-1], dtype=np.int64)
        ss_rev = np.ascontiguousarray(length - sub.stops[::-1], dtype=np.int64)
        se_rev = np.ascontiguousarray(length - sub.starts[::-1], dtype=np.int64)
        l2, r2, c2, do2, dm2, pf2 = gap_refit._cavity_block_rescue(
            np.ascontiguousarray(em_full[:, ::-1]), np.ascontiguousarray(em_full[:, ::-1]),
            np.ascontiguousarray(em_unc[:, ::-1]), np.ascontiguousarray(em_self[:, ::-1]),
            np.ascontiguousarray(sr[::-1]), np.ascontiguousarray(iv_use[::-1]), COPYING_RATE, 0.01,
            bs_rev, be_rev, np.ascontiguousarray(act[::-1]), np.ascontiguousarray(cid[:, ::-1]),
            em_c2_c2=np.ascontiguousarray(em_c2[:, ::-1]), partner_unmasked_sub=np.ascontiguousarray(pm[:, ::-1]),
            sub_weights=np.ascontiguousarray(sw[::-1]),
            h_inf=np.ascontiguousarray(h_inf[:, ::-1]), gl=np.ascontiguousarray(gl[:, ::-1, :]),
            observed=np.ascontiguousarray(obs[:, ::-1]), law=np.ascontiguousarray(cohort[:, ::-1, :]),
            sub_starts=ss_rev, sub_stops=se_rev, eval_flip_mask=np.ascontiguousarray(fmask[:, ::-1]),
        )
        assert_allclose(r2[:, ::-1], l1, rtol=1e-9, atol=1e-10)
        assert_allclose(l2[:, ::-1], r1, rtol=1e-9, atol=1e-10)
        assert_allclose(c2[:, ::-1], c1, rtol=1e-9, atol=1e-10)
        assert_allclose(do2[:, ::-1], do1, rtol=1e-9, atol=1e-10)
        assert_allclose(dm2[:, ::-1], dm1, rtol=1e-9, atol=1e-10)
        assert_allclose(pf2[:, ::-1], pf1, rtol=1e-9, atol=1e-10)


def test_a38_k04_copying_model_and_cavity_posterior_equivalence_and_single_subbin_rescue():
    """64-lane copying_model forward-backward agrees with cavity._carrier_weights_lanes on a 1-site/bin block,
    and cavity vs gap_refit rescue engines match identically when every block has one sub-bin."""
    rng = np.random.default_rng(44699)
    n, length, k = 12, 16, 4
    bg = 0.05
    panel = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    # Keep at least one called site per column and strictly positive GLs.
    gl = rng.uniform(0.05, 1.0, size=(n, length, 3)).astype(np.float64)
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((n, length), dtype=np.bool_)
    cohort = np.full((n, length, 2), 0.25, dtype=np.float64)
    iv = rng.uniform(0.002, 0.02, size=length - 1).astype(np.float64)
    freqs = np.ones(k, dtype=np.float64)

    prepared = cm.PreparedBlock(gl, obs, iv, COPYING_RATE, bg, cohort=cohort, threads=2)
    ws = cm.PathWorkspace(k, prepared)
    st = ws.state(panel, freqs, cm.EXACT)
    rel = cm.release_statistics(panel, freqs, prepared, favourable_margin=0.0, unknown_count_band=0.01)
    assert_allclose(st["occupancy"], rel["occupancy"], rtol=1e-10, atol=1e-12)

    # Compare occupancy against cavity._carrier_weights_lanes (posterior = norm(cavity * exp(log_em))).
    starts = np.arange(length, dtype=np.int64)
    stops = starts + 1
    log_em, _ = cavity._emission_grid(panel.astype(np.int8), gl, obs, cohort, starts, stops)
    cav = log_em.copy()
    cavity._carrier_weights_lanes(cav, iv, COPYING_RATE, bg, 0.01, 2)
    em_lin = np.exp(log_em - log_em.max(axis=(2, 3), keepdims=True))
    post = cav * em_lin
    post /= post.sum(axis=(2, 3), keepdims=True)
    occ_cav = (post.sum(axis=3) + post.sum(axis=2)).sum(axis=0).T  # (S, L)
    assert_allclose(occ_cav, st["occupancy"], rtol=1e-10, atol=1e-12)

    # On single-subbin blocks, midpoint_c=True (cavity) and midpoint_c=False (gap_refit) match identically.
    h_dup = panel.astype(np.int8).copy()
    h_dup[1, 5] = h_dup[0, 5]
    h_dup[2, 5] = h_dup[0, 5]
    ef, eu, es, ec2 = cavity._emission_grid_with_code2_pair(h_dup, gl, obs, cohort, starts, stops)
    sr = cavity.block_recombination_probability(iv, COPYING_RATE, length)
    act = np.zeros(length, dtype=np.bool_)
    act[5] = True
    cid = gap_refit._allele_class_ids(h_dup, starts, stops, act)
    pm = np.zeros((k, length), dtype=np.bool_)
    pm[3, 5] = True
    out_cav = cavity._cavity_block_rescue(ef, ef, eu, es, sr, iv, COPYING_RATE, bg, starts, stops, act, cid, pm, ec2)
    out_gr = gap_refit._cavity_block_rescue(
        ef, ef, eu, es, sr, iv, COPYING_RATE, bg, starts, stops, act, cid, em_c2_c2=ec2, partner_unmasked_sub=pm
    )
    for a, b in zip(out_cav, out_gr, strict=True):
        assert_allclose(a, b, rtol=1e-12, atol=1e-13)


def test_a38_k04_zero_undeclared_overloads_across_shared_and_alleles():
    """Every compiled overload in copying_model, cavity, gap_refit, and site_posterior is explicitly declared."""
    watched = {cm.__name__, cavity.__name__, gap_refit.__name__, sp.__name__}
    undeclared = []
    for decl in declarations():
        if decl.module not in watched:
            continue
        assert decl.cache is True, f"{decl.module}.{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads)), f"duplicate overloads on {decl.module}.{decl.function}"
        if decl.overloads or decl.module != gap_refit.__name__:
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            if extra:
                undeclared.append((decl.module, decl.function, [str(s) for s in extra]))
    assert undeclared == []
