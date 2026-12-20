"""Regression tests for v4.51.0 science/phase fixes (BH06-01, BH06-02, BH06-03, BH06-04, BH06-05)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.painting import PaintingBins, PaintingStates, PaintingTransitions
from haplotype_reconstruction.science.painting.emissions import background_likelihoods, design_effect, mix_window
from haplotype_reconstruction.science.phase import component as phase_component_mod
from haplotype_reconstruction.science.phase import gauge_fb, site_error, transmission_passages
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.shared import yield_loss

# AGENTS 2.6: well above float64 ULP/last-bit drift and far below any meaningful log-likelihood / ratio scale.
RTOL, ATOL = 1e-9, 1e-10


def _make_gauge_site_inputs(alleles_col, rho_col, ref, alt, gl_row, *, err=0.01, b_alt=0.5, inv=0.05):
    S = len(alleles_col)
    scr = gauge_fb._alloc_em_scratch(S)
    ev = gauge_fb.SiteEvidence(
        alleles=np.ascontiguousarray(np.asarray(alleles_col, dtype=np.int8)[:, None]),
        flips=np.zeros((S, 1), dtype=np.float64),
        own_state=np.full((2, 1), -1, dtype=np.int64),
        own_flip=np.zeros((2, 1), dtype=np.float64),
        gl=np.ascontiguousarray(np.asarray(gl_row, dtype=np.float32)[None, :]),
        cohort=np.ascontiguousarray(np.array([[0.25, 0.5, 0.25]], dtype=np.float64)),
        temper=np.ones(1, dtype=np.float64),
    )
    slot = np.array([0], dtype=np.int32)
    rho = np.ascontiguousarray(np.asarray(rho_col, dtype=np.float64)[:, None])
    counts = np.ascontiguousarray(np.array([[ref, alt]], dtype=np.int32))
    for arr in (slot, rho, counts):
        arr.setflags(write=False)
    yld = gauge_fb.YieldData(
        slot=slot,
        rho=rho,
        counts=counts,
        err=float(err),
        log_e=math.log(err),
        log_1me=math.log1p(-err),
        b_alt=float(b_alt),
        b_ref=float(1.0 - b_alt),
        inv=float(inv),
    )
    return scr, ev, yld


@pytest.mark.parametrize("ref,alt", [(0, 20), (1, 19), (3, 27), (0, 2500)])
def test_bh06_01_gauge_fb_hmix_hemizygous_continuity_and_parity(ref, alt):
    """BH06-01: _site_em_ratios scales het BB overdispersion by h_mix and matches ordered_yield_gl_hoisted."""
    # States: 0=(allele=0, rho=0.0), 1=(allele=1, rho=1.0), 2=(allele=0, rho=0.05), 3=(allele=0, rho=1.0)
    alleles_col = [0, 1, 0, 0]
    rho_col = [0.0, 1.0, 0.05, 1.0]
    err, b_alt, b_ref, inv = 0.01, 0.5, 0.5, 0.05
    scr, ev, yld = _make_gauge_site_inputs(
        alleles_col, rho_col, ref, alt, gl_row=[0.1, 0.2, 0.7], err=err, b_alt=b_alt, inv=inv
    )
    flat, use_yield, _, _, _ = gauge_fb._site_em_ratios(scr, 0, ev, 1.0, 0.0, 0.0, yld)
    assert not flat and use_yield

    # Hemizygous continuity: (state 0 [a=0, rho=0], state 1 [a=1, rho=1]) has zero yield on REF allele ->
    # must equal hom-ALT (state 1, state 1) identically!
    assert_allclose(scr.rat[0, 1], scr.rat[1, 1], rtol=RTOL, atol=ATOL)
    assert_allclose(scr.rat[1, 0], scr.rat[1, 1], rtol=RTOL, atol=ATOL)

    # Exact parity against canonical ordered_yield_gl_hoisted for unequal (rx=0.05, ry=1.0) too.
    dp = ref + alt
    conc = 1.0 / inv
    bb_d = math.lgamma(conc) - math.lgamma(dp + conc)
    l00 = alt * math.log(err) + ref * math.log1p(-err)
    l11 = ref * math.log(err) + alt * math.log1p(-err)
    g00_21, g01_21, g10_21, g11_21 = yield_loss.ordered_yield_gl_hoisted(
        ref, alt, err, b_alt, b_ref, inv, conc, l00, l11, bb_d, 0.05, 1.0, 0.0, 0.0
    )
    # Ratio of state pair (2 [a=0, rho=0.05], 1 [a=1, rho=1.0]) to hom-ALT (1, 1) must equal g01 / g11.
    assert_allclose(scr.rat[2, 1] / scr.rat[1, 1], g01_21 / g11_21, rtol=RTOL, atol=ATOL)
    if g00_21 > 0.0:
        assert_allclose(scr.rat[2, 1] / scr.rat[3, 3], g01_21 / g00_21, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("ref,alt,inv", [(0, 20, 0.05), (1, 19, 0.05), (3, 27, 0.05), (0, 2500, 2e-12)])
def test_bh06_02_transmission_passages_hmix_continuity_and_parity(ref, alt, inv):
    """BH06-02: _bin_evidence_yield scales het BB overdispersion by h_mix and matches ordered_yield_gl_hoisted."""
    # parent0 = (state 0 [a=0, rho=0], state 1 [a=1, rho=1]); parent1 = (state 1 [a=1, rho=1], state 2 [a=0, rho=0.05])
    # h=0: (0, 1) -> hemizygous het (a=0,rho=0; a=1,rho=1) -> must equal h=2: (1, 1) hom-ALT!
    # h=1: (0, 2) -> hom-REF (a=0, a=0)
    # h=2: (1, 1) -> hom-ALT (a=1, a=1)
    # h=3: (1, 2) -> depressed het (a=1,rho=1; a=0,rho=0.05) -> must match ordered_yield_gl_hoisted!
    labels = np.array([[[0, 1], [1, 2]]], dtype=np.int64)
    bins = np.array([0], dtype=np.int64)
    alleles = np.array([[0], [1], [0]], dtype=np.int8)
    gl = np.array([[0.1, 0.2, 0.7]], dtype=np.float32)
    cohort = np.array([[0.25, 0.5, 0.25]], dtype=np.float64)
    flips = np.zeros((3, 1), dtype=np.float64)
    own_state = np.full((2, 1), -1, dtype=np.int64)
    own_flip = np.zeros((2, 1), dtype=np.float64)
    site_slot = np.array([0], dtype=np.int32)
    state_rho = np.array([[0.0], [1.0], [0.05]], dtype=np.float64)
    counts_active = np.array([[ref, alt]], dtype=np.int32)
    err, b_alt, b_ref = 0.01, 0.5, 0.5
    em = transmission_passages._bin_evidence_yield(
        labels, bins, alleles, gl, cohort, 0.0, flips, own_state, own_flip, 0.0,
        site_slot, state_rho, counts_active,
        err, math.log(err), math.log1p(-err), b_alt, b_ref, inv, 1.0,
    )
    assert np.all(np.isfinite(em))
    # Exact hemizygous continuity: h=0 (rx=0, a=0; ry=1, a=1) == h=2 (hom-ALT)
    assert_allclose(em[0, 0], em[0, 2], rtol=RTOL, atol=ATOL)

    # Exact log-odds parity with ordered_yield_gl_hoisted for h=3 (rx=1.0, a=1; ry=0.05, a=0) vs h=2 (hom-ALT)
    dp = ref + alt
    use_lg = inv >= 1e-5
    conc = (1.0 / inv) if use_lg else 0.0
    bb_d = (math.lgamma(conc) - math.lgamma(dp + conc)) if use_lg else 0.0
    l00 = alt * math.log(err) + ref * math.log1p(-err)
    l11 = ref * math.log(err) + alt * math.log1p(-err)
    g00, _, g10, g11 = yield_loss.ordered_yield_gl_hoisted(
        ref, alt, err, b_alt, b_ref, inv, conc, l00, l11, bb_d, 1.0, 0.05, 0.0, 0.0
    )
    assert_allclose(em[0, 3] - em[0, 2], math.log(g10 / g11), rtol=RTOL, atol=ATOL)
    if g00 > 0.0:
        assert_allclose(em[0, 3] - em[0, 1], math.log(g10 / g00), rtol=RTOL, atol=ATOL)


def test_bh06_03_site_error_zero_error_no_nan_and_inv_tol(monkeypatch):
    """BH06-03: _score skips non-finite null likelihoods, guards NaN prevalence/gain, and applies _INV_TOL."""
    ref = np.array([[0, 5]], dtype=np.int64)
    alt = np.array([[5, 0]], dtype=np.int64)
    error = np.array([0.0], dtype=np.float64)
    balance = np.array([0.5], dtype=np.float64)
    cohort = np.array([[[0.25, 0.5, 0.25], [0.25, 0.5, 0.25]]], dtype=np.float64)
    eligible = np.array([True])
    rates = np.array([0.05, 0.2], dtype=np.float64)

    # Pure homozygote weights (w0=1, w2=1) with incompatible error=0 reads -> null base = -inf -> skipped (0.0, no NaN).
    w_pure = np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    for miss in (None, np.array([0.1, -0.1])):
        sc = site_error._score(
            ref, alt, error, balance, 0.0, w_pure, 0.0, cohort, eligible, rates,
            allele_misread=0.0, miss=miss,
        )
        assert np.all(np.isfinite(sc))
        assert_allclose(sc, 0.0, rtol=RTOL, atol=ATOL)

    # Mixed homozygote weights (w0=0.6, w2=0.4) with ref=2, alt=3 -> both r0=-inf and r2=-inf -> null_v=-inf -> skipped.
    w_mix = np.array([[[0.6, 0.0, 0.4], [0.4, 0.0, 0.6]]])
    ref_het = np.array([[2, 3]], dtype=np.int64)
    alt_het = np.array([[3, 2]], dtype=np.int64)
    for miss in (None, np.array([0.1, -0.1])):
        sc_mix = site_error._score(
            ref_het, alt_het, error, balance, 0.0, w_mix, 0.0, cohort, eligible, rates,
            allele_misread=0.0, miss=miss,
        )
        assert np.all(np.isfinite(sc_mix))
        assert_allclose(sc_mix, 0.0, rtol=RTOL, atol=ATOL)

    # Subnormal inverse <= 1e-12 matches Binomial (inverse=0.0) without 1/inv overflow.
    err_pos = np.array([0.02], dtype=np.float64)
    w_hom = np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    sc_bin = site_error._score(ref, alt, err_pos, balance, 0.0, w_hom, 0.01, cohort, eligible, rates)
    sc_tiny = site_error._score(ref, alt, err_pos, balance, 1e-300, w_hom, 0.01, cohort, eligible, rates)
    assert np.all(np.isfinite(sc_tiny))
    assert_allclose(sc_tiny, sc_bin, rtol=RTOL, atol=ATOL)

    # fit_site_error must never leak NaN prevalence or gain when _prevalence_and_lbf returns (nan, nan).
    monkeypatch.setattr(site_error, "_prevalence_and_lbf", lambda _lb: (float("nan"), float("nan")))
    painting = SimpleNamespace(
        components=(),
        sample_ids=("s0",),
        robustness_epsilon=0.01,
        allele_misread=0.0,
    )
    read_model = SimpleNamespace(
        error_and_heterozygote=lambda: (err_pos, balance),
        heterozygote_inverse_concentration=0.0,
    )
    counts = np.stack((ref, alt), axis=-1).astype(np.int32)
    fit = site_error.fit_site_error(
        painting,
        np.array([100, 200], dtype=np.int64),
        counts,
        cohort[..., (0, 2)],
        eligible,
        read_model,
        PhaseParameters(),
        map,
    )
    assert math.isfinite(fit.prevalence) and fit.prevalence == 0.0
    assert math.isfinite(fit.gain) and fit.gain == 0.0
    assert np.all(fit.direction == -1)


def test_bh06_04_site_em_ratios_respects_yield_diff_tolerance():
    """BH06-04: _site_em_ratios disables count-derived yield branch when rho spread <= YIELD_DIFF_TOLERANCE."""
    # Yields differ by 5e-7 <= 1e-6 (YIELD_DIFF_TOLERANCE), counts strongly hom-REF, GLs flat or hom-ALT.
    scr, ev, yld = _make_gauge_site_inputs(
        alleles_col=[0, 1, 0],
        rho_col=[1.0, 1.0 - 5e-7, 1.0 - 2e-7],
        ref=20,
        alt=0,
        gl_row=[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    )
    flat, use_yield, _, _, _ = gauge_fb._site_em_ratios(scr, 0, ev, 1.0, 0.0, 0.0, yld)
    assert flat and not use_yield

    # Non-flat GL contradicting counts: must use gl_z[i] (favoring hom-ALT), NOT count-derived (hom-REF).
    scr2, ev2, yld2 = _make_gauge_site_inputs(
        alleles_col=[0, 1],
        rho_col=[1.0, 1.0 - 5e-7],
        ref=20,
        alt=0,
        gl_row=[1e-4, 1e-2, 1.0],
    )
    flat2, use_yield2, _, _, _ = gauge_fb._site_em_ratios(scr2, 0, ev2, 1.0, 0.0, 0.0, yld2)
    assert not flat2 and not use_yield2
    assert scr2.rat[1, 1] > scr2.rat[0, 0]


def test_bh06_05_component_bin_design_effect_respects_bin_stops():
    """BH06-05: component_bin_design_effect and _LazySampleDesignEffect pass bin_stops on gapped PaintingBins."""
    # 8 sites; bin 0 = [0, 3), gap = [3, 5) (strongly informative!), bin 1 = [5, 8); separate reference windows.
    positions = np.arange(1, 9, dtype=np.int64) * 100
    gl = np.tile(np.array([0.98, 0.01, 0.01], dtype=np.float64), (2, 8, 1))
    observed = np.ones((2, 8), dtype=np.bool_)
    # Make gap sites 3, 4 informative and bin 0 site 2 uninformative so folding the gap changes bin 0 count 2 -> 4.
    observed[:, 2] = False
    loo = np.tile(np.array([0.25, 0.25], dtype=np.float64), (2, 8, 1))

    starts = np.array([0, 5], dtype=np.int64)
    stops = np.array([3, 8], dtype=np.int64)
    bins = PaintingBins(
        starts=starts,
        stops=stops,
        centers=np.array([200.0, 700.0]),
        edges=np.array([100, 400, 900], dtype=np.int64),
        window_index=np.array([0, 1], dtype=np.int64),
    )
    states = PaintingStates(
        site_indices=np.arange(8, dtype=np.int64),
        positions=positions,
        named_alleles=np.zeros((2, 8), dtype=np.int8),
        classes=((0,), (1,)),
        background_frequency=np.full(8, 0.5),
    )
    corr = 0.25
    painting = SimpleNamespace(
        bins=bins,
        states=states,
        window_index=bins.window_index,
        transitions=PaintingTransitions(
            n_states=3,
            reset=np.array([0.01], dtype=np.float64),
            destination=np.array([0.45, 0.45, 0.10], dtype=np.float64),
            switch_rate=0.01,
            error_share=0.01,
            error_rate=0.01,
            site_correlation=corr,
        ),
        robustness_epsilon=0.01,
        allele_misread=0.0,
    )
    observations = SimpleNamespace(
        sample_ids=("s0", "s1"),
        positions=positions,
        likelihoods=gl,
        observed=observed,
        loo_frequencies=loo,
    )
    inputs = SimpleNamespace(painting=painting, observations=observations)

    redraw = background_likelihoods(gl, loo)
    mixed = mix_window(gl, redraw, 0.01, 0.0)
    expected = design_effect(mixed, observed, starts, corr, bins.window_index, bin_stops=stops)
    # Bin 0 has 2 informative sites ([0, 1], since site 2 is unobserved; gap sites 3, 4 must NOT be folded in).
    assert_allclose(expected[:, 0], 1.0 + 1.0 * corr, rtol=RTOL, atol=ATOL)
    # Bin 1 has 3 informative sites ([5, 6, 7]).
    assert_allclose(expected[:, 1], 1.0 + 2.0 * corr, rtol=RTOL, atol=ATOL)

    eager = phase_component_mod.component_bin_design_effect(inputs)
    lazy = phase_component_mod._lazy_component_bin_design_effect(inputs)
    assert_allclose(eager, expected, rtol=RTOL, atol=ATOL)
    for n in range(2):
        assert_allclose(lazy[n][np.array([0, 1])], expected[n], rtol=RTOL, atol=ATOL)
