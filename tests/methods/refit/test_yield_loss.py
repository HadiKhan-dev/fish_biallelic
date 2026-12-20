"""Per-founder read-yield channel and loss-only refit tests (fr10, 4.38).

Covers:
- Ordered read-yield likelihoods (binomial and beta-binomial), continuity at equal yields with the
  deployed evidence read model, exact 0/1 REF/ALT swap equivariance (including extreme depths, boundary
  error/het, and near-zero/large inverse concentration inv = exp(-16), 100.0).
- Shared sparse state-yield table (including exclude_cols / exclude_mask model-mixing guards) and phase
  hooks (patch_allele_evidence_yield with dense, PairArray, and CohortColumns; windowed
  sample_yield_carrier_terms on non-zero-offset windows [left, right); patch_site_posteriors_yield) with
  independent brute-force Python numerical parity, release_kernels.site_posteriors uniform-rho parity,
  inactive-site bit preservation, and swap equivariance.
- Simultaneous full-K Quasi-Poisson EM across multi-scale windows: bit-identical 0/1 swap invariance,
  synthetic deletion & haplotype-local bias recovery, uncarried/low-exposure founder preservation,
  out-of-bin flanking site skipping, clean Poisson / overdispersed NB / multi-library null FPR control,
  K = 30 linear scaling, thread-count invariance, and edge cases (N=0, K=0, K=1, m=0, N<=K, all-zero counts).
- Loss-only founder refit: steepest-gain coordinate ascent with co-painted tie withholding (A24-01, 4.45; founder-row
  permutation & 0/1 swap invariance with >= 2 simultaneously depressed founders), 0-carrier preservation (A24-05),
  one-sided -1 partner bounds guard, posterior-mass expected supporter
  counts with REFIT_TIE_QUANTUM gating, intact-founder preservation in released & inference, strict Front-1A
  gated site_miss skipping & filtering from persisted ComponentRefit.yield_sites/yield_rho, PairArray counts
  in refit_chromosome, and QC-A corrected_rows exclusion.
- Checkpoint round-trip (with and without yields, plus legacy 4.37 payload compatibility), transitive
  code_dependency_identity & kernel catalog coverage, and declared-overload compliance under
  install_signature_guard().

Continuous values compare at rtol=1e-9 / atol=1e-10 (AGENTS 2.6); discrete calls, bit-identical depth
statistics, and untouched copies compare exact (annotated with their construction rationale).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import f as f_dist

from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods
from haplotype_reconstruction.contracts.observations import PairArray
from haplotype_reconstruction.contracts.refit import (
    MOVE_SOURCE_NAMES,
    ComponentRefit,
    FounderRefit,
    RefitMoveSource,
    SiteMiss,
)
from haplotype_reconstruction.core.errors import InputError, InvariantError
from haplotype_reconstruction.core.kernels import bounded_team, install_signature_guard
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.science.evidence.likelihoods import likelihoods_by_sample
from haplotype_reconstruction.science.phase.release_kernels import site_posteriors as ref_site_posteriors
from haplotype_reconstruction.science.refit import run as refit_run
from haplotype_reconstruction.science.refit import yield_loss as refit_yl
from haplotype_reconstruction.science.refit.refit import AcceptancePriors
from haplotype_reconstruction.science.refit.parameters import (
    REFIT_TIE_QUANTUM,
    RefitParameters,
    YIELD_DEPTH_FLOOR,
    YIELD_EM_ITERS,
    YIELD_F_ALPHA,
    YIELD_LOSS_THRESHOLD,
    YIELD_PRIOR_ALPHA,
    YIELD_RHO_FLOOR,
    YIELD_WINDOWS_BP,
)
from haplotype_reconstruction.science.refit.run import refit_chromosome, summary
from haplotype_reconstruction.science.refit.yield_loss import (
    contig_depth_profile,
    estimate_component_yields,
    refit_yield_loss,
)
from haplotype_reconstruction.science.shared import yield_loss as shared_yl
from haplotype_reconstruction.science.shared.cohort import CohortColumns
from haplotype_reconstruction.science.shared.observation import misread_ordered, misread_unordered
from haplotype_reconstruction.science.shared.parameters import YIELD_DIFF_TOLERANCE, YIELD_LOG_FLOOR
from haplotype_reconstruction.science.shared.yield_loss import (
    build_state_yield_table,
    patch_allele_evidence_yield,
    patch_site_posteriors_yield,
    sample_yield_carrier_terms,
)


def ordered_yield_gl(ref, alt, error, het, inverse, rx, ry, m0, m2):
    """Local scalar wrapper around live ordered_yield_gl_hoisted (A38-D09 retired unused ordered_yield_gl)."""
    dp = ref + alt
    if dp <= 0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    e_c = min(max(error, 1e-12), 1.0 - 1e-12)
    l00 = alt * math.log(e_c) + ref * math.log1p(-e_c)
    l11 = ref * math.log(e_c) + alt * math.log1p(-e_c)
    b_alt, b_ref = shared_yl.library_allele_balance(e_c, het)
    conc = (1.0 / inverse) if inverse > 1e-12 else 0.0
    bb_d = (math.lgamma(conc) - math.lgamma(dp + conc)) if inverse > 1e-12 else 0.0
    return shared_yl.ordered_yield_gl_hoisted(ref, alt, e_c, b_alt, b_ref, inverse, conc, l00, l11, bb_d, rx, ry, m0, m2)
from haplotype_reconstruction.stages.graph import stage_kernel_modules
from haplotype_reconstruction.stages.refit import records as refit_records
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.identity import code_dependency_identity
from haplotype_reconstruction.store.protocol import resume as resume_record

pytestmark = pytest.mark.method_unit("fr10")

# AGENTS 2.6: well above last-bit rounding drift and well below any meaningful scientific scale.
RTOL, ATOL = 1e-9, 1e-10
# The panel's kept-site mask of the one-site loss-only refit fixtures (every site kept).
KEPT1 = np.ones(1, dtype=np.bool_)


def _synthetic_cross(
    seed: int,
    *,
    n_samples: int = 80,
    n_founders: int = 6,
    n_sites: int = 240,
    mean_depth: float = 10.0,
    spacing_bp: int = 50,
    n_bins: int = 6,
    yield_map: np.ndarray | None = None,
    overdispersion: float = 0.0,
    block_corr: int = 1,
    sample_scales: np.ndarray | None = None,
    error_rate: float = 0.005,
    balance_bias: float = 0.48,
):
    """Build a synthetic diploid cross with known founder haplotypes, labels, and per-founder read yields."""
    rng = np.random.default_rng(seed)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * int(spacing_bp)
    bin_edges = np.linspace(positions[0], positions[-1] + 1, n_bins + 1, dtype=np.int64)
    bin_edges[-1] = positions[-1] + 1
    site_bin = np.clip(np.searchsorted(bin_edges, positions, side="right") - 1, 0, n_bins - 1)

    alleles = rng.integers(0, 2, size=(n_founders, n_sites), dtype=np.int8)
    # Ensure polymorphic sites so refit has informative het carriers
    mono = (alleles.sum(axis=0) == 0) | (alleles.sum(axis=0) == n_founders)
    alleles[0, mono] = 1 - alleles[0, mono]

    # Balanced founder carrier assignment across bins (every founder well carried)
    x0 = np.empty((n_samples, n_bins), dtype=np.int64)
    x1 = np.empty((n_samples, n_bins), dtype=np.int64)
    for b in range(n_bins):
        for n in range(n_samples):
            x0[n, b] = n % n_founders if n < 2 * n_founders else int(rng.integers(0, n_founders))
            x1[n, b] = (
                (n + 1 + (n // n_founders)) % n_founders
                if n < 2 * n_founders
                else int(rng.integers(0, n_founders))
            )

    if yield_map is None:
        yield_map = np.ones((n_founders, n_sites), dtype=np.float64)
    if sample_scales is None:
        sample_scales = rng.uniform(0.7, 1.3, size=n_samples)

    a0 = alleles[x0[:, site_bin], np.arange(n_sites)[None, :]]
    a1 = alleles[x1[:, site_bin], np.arange(n_sites)[None, :]]
    r0 = yield_map[x0[:, site_bin], np.arange(n_sites)[None, :]]
    r1 = yield_map[x1[:, site_bin], np.arange(n_sites)[None, :]]

    lam_site = mean_depth * sample_scales[:, None] * 0.5 * (r0 + r1)
    if overdispersion > 0.0:
        n_blocks = (n_sites + block_corr - 1) // block_corr
        shape = 1.0 / overdispersion
        gamma_blk = rng.gamma(shape, overdispersion, size=(n_samples, n_blocks))
        gamma_site = np.repeat(gamma_blk, block_corr, axis=1)[:, :n_sites]
        dp = rng.poisson(np.maximum(0.0, lam_site * gamma_site)).astype(np.int32)
    else:
        dp = rng.poisson(np.maximum(0.0, lam_site)).astype(np.int32)

    error = np.full(n_samples, float(error_rate), dtype=np.float64)
    het = error + (1.0 - 2.0 * error) * float(balance_bias)

    w_alt = np.where(
        a0 == a1,
        a0.astype(np.float64),
        np.where(
            a0 == 1,
            (r0 * balance_bias) / np.maximum(1e-30, r0 * balance_bias + r1 * (1.0 - balance_bias)),
            (r1 * balance_bias) / np.maximum(1e-30, r1 * balance_bias + r0 * (1.0 - balance_bias)),
        ),
    )
    p_alt = w_alt * (1.0 - 2.0 * error[:, None]) + error[:, None]
    alt = rng.binomial(dp, np.clip(p_alt, 0.0, 1.0)).astype(np.int32)
    ref = (dp - alt).astype(np.int32)
    counts = np.ascontiguousarray(np.stack([ref, alt], axis=-1), dtype=np.int32)

    dosage = a0 + a1
    freq = np.clip(dosage.mean(axis=0) / 2.0, 0.01, 0.99)
    laws = np.ascontiguousarray(
        np.stack([(1.0 - freq) ** 2, freq**2], axis=-1)[None].repeat(n_samples, axis=0),
        dtype=np.float64,
    )
    return dict(
        positions=positions,
        bin_edges=bin_edges,
        site_bin=site_bin,
        alleles=alleles,
        x0=x0,
        x1=x1,
        counts=counts,
        laws=laws,
        error=error,
        het=het,
    )


def _py_ordered_yield_gl(
    ref: int,
    alt: int,
    err: float,
    het: float,
    inv: float,
    rx: float,
    ry: float,
    m0: float,
    m2: float,
    *,
    return_eq: bool = False,
):
    """Independent pure-Python reference for normalized ordered read-yield GLs (g00, g01, g10, g11)."""
    dp = ref + alt
    if dp <= 0:
        return (1.0 / 3.0,) * 4
    e = min(max(err, 1e-12), 1.0 - 1e-12)
    span = 1.0 - 2.0 * e
    if span <= 1e-12:
        b_alt, b_ref = 0.5, 0.5
    else:
        b_alt = (het - e) / span
        b_ref = ((1.0 - het) - e) / span
        if b_alt <= 0.0:
            b_alt, b_ref = 0.0, 1.0
        elif b_ref <= 0.0:
            b_alt, b_ref = 1.0, 0.0

    # A08-B01 (v4.45.0): heterozygote Beta-Binomial overdispersion scales by the haplotype-mixing variance factor
    # 4 * rx * ry / (rx + ry)^2 (1 at equal yields, 0 at a hemizygous deletion); the pre-4.45 reference used inv.
    r_sum = rx + ry
    inv_eff = (4.0 * rx * ry / (r_sum * r_sum)) * inv if r_sum > 1e-30 else 0.0

    def _log_pmf(p, q, inv_local=inv_eff):
        if p < 1e-12:
            p, q = 1e-12, 1.0 - 1e-12
        elif q < 1e-12:
            q, p = 1e-12, 1.0 - 1e-12
        if inv_local <= 1e-12:
            return alt * math.log(p) + ref * math.log(q)
        conc = 1.0 / inv_local
        a, b = p * conc, q * conc
        return (
            (math.lgamma(alt + a) - math.lgamma(a))
            + (math.lgamma(ref + b) - math.lgamma(b))
            + (math.lgamma(conc) - math.lgamma(dp + conc))
        )

    l00 = alt * math.log(e) + ref * math.log1p(-e)
    l11 = ref * math.log(e) + alt * math.log1p(-e)
    den10 = rx * b_alt + ry * b_ref
    w10, v10 = (rx * b_alt / den10, ry * b_ref / den10) if den10 > 1e-30 else (b_alt, b_ref)
    den01 = ry * b_alt + rx * b_ref
    w01, v01 = (ry * b_alt / den01, rx * b_ref / den01) if den01 > 1e-30 else (b_alt, b_ref)
    l10 = _log_pmf(w10 * (1.0 - e) + v10 * e, v10 * (1.0 - e) + w10 * e)
    l01 = _log_pmf(w01 * (1.0 - e) + v01 * e, v01 * (1.0 - e) + w01 * e)
    if return_eq:
        # P3-02: intact equal-yield heterozygote likelihood for outlier background bg.
        l_eq = _log_pmf(b_alt * (1.0 - e) + b_ref * e, b_ref * (1.0 - e) + b_alt * e, inv)
        top = max(l00, l01, l10, l11, l_eq)
        g00, g01, g10, g11, g_eq = (math.exp(v - top) for v in (l00, l01, l10, l11, l_eq))
        norm = (g00 + g11) + max(g_eq, 0.5 * (g01 + g10))
        g00, g01, g10, g11, g_eq = g00 / norm, g01 / norm, g10 / norm, g11 / norm, g_eq / norm
        if m0 > 0.0 or m2 > 0.0:
            keep_m = 1.0 - (m0 + m2)
            loss_term = m0 * g00 + m2 * g11
            g10 = keep_m * g10 + loss_term
            g01 = keep_m * g01 + loss_term
            g_eq = keep_m * g_eq + loss_term
        return g00, g01, g10, g11, g_eq
    top = max(l00, l01, l10, l11)
    g00, g01, g10, g11 = (math.exp(v - top) for v in (l00, l01, l10, l11))
    norm = (g00 + g11) + 0.5 * (g01 + g10)
    g00, g01, g10, g11 = g00 / norm, g01 / norm, g10 / norm, g11 / norm
    if m0 > 0.0 or m2 > 0.0:
        keep_m = 1.0 - (m0 + m2)
        loss_term = m0 * g00 + m2 * g11
        g10 = keep_m * g10 + loss_term
        g01 = keep_m * g01 + loss_term
    return g00, g01, g10, g11


def _make_pair_array(counts: np.ndarray, *, forbidden_materialise: bool = False) -> PairArray:
    """Wrap a dense int32[N, L, 2] array in a real PairArray backed by CodedLikelihoods (fallback dense rows)."""
    n_samples, n_sites, _ = counts.shape
    coded = CodedLikelihoods(
        sites=n_sites,
        widths=np.zeros(n_samples, dtype=np.uint8),
        rows=np.arange(n_samples, dtype=np.int64),
        offsets=np.zeros(n_samples + 1, dtype=np.int64),
        pairs=np.zeros((0, 2), dtype=np.int32),
        values=np.zeros((0, 3), dtype=np.float64),
        codes8=np.zeros((0, n_sites), dtype=np.uint8),
        codes16=np.zeros((0, n_sites), dtype=np.uint16),
        codes32=np.zeros((0, n_sites), dtype=np.uint32),
        dense=np.zeros((n_samples, n_sites, 3), dtype=np.float64),
    )
    if forbidden_materialise:
        class _NoMaterialisePairArray(PairArray):
            def materialise(self):
                raise AssertionError("PairArray.materialise() must not be called by sparse phase hooks")

        return _NoMaterialisePairArray(source=coded, dense=np.ascontiguousarray(counts, dtype=np.int32), kind="counts")
    return PairArray(source=coded, dense=np.ascontiguousarray(counts, dtype=np.int32), kind="counts")


def test_ordered_yield_gl_continuity_swap_and_extremes():
    """At equal yields (rx == ry), ordered_yield_gl matches evidence likelihoods; under 0/1 swap it swaps
    (g00 <-> g11, g01 <-> g10) across Binomial, Beta-Binomial, extreme depths, and boundary error/het/inv."""
    rng = np.random.default_rng(101)
    for inv in (0.0, 0.05, 0.25):
        n = 40
        ref = rng.integers(0, 25, size=n, dtype=np.int64)
        alt = rng.integers(0, 25, size=n, dtype=np.int64)
        err = rng.uniform(0.002, 0.04, size=n)
        bal = rng.uniform(0.35, 0.65, size=n)
        het = err + (1.0 - 2.0 * err) * bal

        counts_pair = np.ascontiguousarray(np.stack([ref, alt], axis=-1)[:, None, :], dtype=np.int32)
        ev_gl = likelihoods_by_sample(counts_pair, err, het, inv, 64)[:, 0, :]
        for i in range(n):
            g00, g01, g10, g11 = ordered_yield_gl(
                int(ref[i]), int(alt[i]), float(err[i]), float(het[i]), inv, 1.0, 1.0, 0.0, 0.0
            )
            assert_allclose(g01, g10, rtol=RTOL, atol=ATOL)
            assert_allclose([g00, g01, g11], ev_gl[i], rtol=RTOL, atol=ATOL)

        rx = rng.uniform(0.02, 1.0, size=n)
        ry = rng.uniform(0.02, 1.0, size=n)
        m0 = np.where(rng.random(n) < 0.3, rng.uniform(0.0, 0.4, size=n), 0.0)
        m2 = np.where(m0 == 0.0, np.where(rng.random(n) < 0.3, rng.uniform(0.0, 0.4, size=n), 0.0), 0.0)
        for i in range(n):
            g00, g01, g10, g11 = ordered_yield_gl(
                int(ref[i]), int(alt[i]), float(err[i]), float(het[i]), inv,
                float(rx[i]), float(ry[i]), float(m0[i]), float(m2[i]),
            )
            s00, s01, s10, s11 = ordered_yield_gl(
                int(alt[i]), int(ref[i]), float(err[i]), float(1.0 - het[i]), inv,
                float(rx[i]), float(ry[i]), float(m2[i]), float(m0[i]),
            )
            assert_allclose([g00, g01, g10, g11], [s11, s10, s01, s00], rtol=RTOL, atol=ATOL)
            r00, r01, r10, r11 = ordered_yield_gl(
                int(ref[i]), int(alt[i]), float(err[i]), float(het[i]), inv,
                float(ry[i]), float(rx[i]), float(m0[i]), float(m2[i]),
            )
            assert_allclose([g00, g01, g10, g11], [r00, r10, r01, r11], rtol=RTOL, atol=ATOL)

    # Zero-depth cell returns exact uniform (1/3, 1/3, 1/3, 1/3) by construction (explicit dp <= 0 branch).
    assert ordered_yield_gl(0, 0, 0.01, 0.5, 0.1, 0.05, 1.0, 0.0, 0.0) == (1.0 / 3.0,) * 4

    # Extreme numerical corners: deep cells, boundary error/het, near-zero inv=exp(-16) and large inv=100.0.
    extreme_cases = [
        (1200, 0, 0.01, 0.48, 0.0, 0.1, 1.0),
        (600, 600, 0.01, 0.48, 0.05, 0.15, 0.9),
        (1200, 0, 0.01, 0.48, math.exp(-16.0), 0.1, 1.0),
        (600, 600, 0.01, 0.48, math.exp(-16.0), 0.15, 0.9),
        (15, 12, 0.01, 0.45, math.exp(-16.0), 0.05, 0.85),
        (1200, 0, 0.01, 0.48, 100.0, 0.1, 1.0),
        (600, 600, 0.01, 0.48, 100.0, 0.15, 0.9),
        (10, 8, 0.0, 0.5, 0.05, 0.2, 1.0),
        (10, 8, 0.5, 0.5, 0.05, 0.2, 1.0),
        (10, 8, 0.01, 0.0, 0.05, 0.2, 1.0),
        (10, 8, 0.01, 1.0, 0.05, 0.2, 1.0),
    ]
    for r_c, a_c, e_c, h_c, iv, rx_c, ry_c in extreme_cases:
        g = ordered_yield_gl(r_c, a_c, e_c, h_c, iv, rx_c, ry_c, 0.0, 0.0)
        s = ordered_yield_gl(a_c, r_c, e_c, 1.0 - h_c, iv, rx_c, ry_c, 0.0, 0.0)
        assert all(math.isfinite(v) and v >= 0.0 for v in g)
        assert_allclose((g[0] + g[3]) + 0.5 * (g[1] + g[2]), 1.0, rtol=RTOL, atol=ATOL)
        assert_allclose(g, (s[3], s[2], s[1], s[0]), rtol=RTOL, atol=ATOL)


def test_em_and_refit_exact_swap_equivariance_and_deletion_recovery():
    """EM yields/p-values/phi are bit-identical under 0/1 swap; deletion and local bias are recovered;
    loss-only refit fixes/withholds depressed founders, preserves intact founders in released & inference,
    skips Front-1A gated site_miss sites, excludes corrected_rows, and is 0/1-swap equivariant (0 call diffs)."""
    n_samples, K, n_sites = 80, 6, 260
    yield_map = np.ones((K, n_sites), dtype=np.float64)
    yield_map[0, 40:100] = 0.0
    yield_map[1, 150:200] = 0.35

    syn = _synthetic_cross(202, n_samples=n_samples, n_founders=K, n_sites=n_sites, mean_depth=10.0, yield_map=yield_map)
    counts = syn["counts"]
    counts_swap = counts[..., ::-1].copy()
    excluded = np.zeros(n_samples, dtype=np.bool_)
    excluded[0] = True
    corrected_rows = (1, 2)
    yield_excl = excluded.copy()
    yield_excl[list(corrected_rows)] = True

    site_indices = np.arange(n_sites, dtype=np.int64)
    mu, site_dp, denom = contig_depth_profile(counts, yield_excl)
    mu_s, site_dp_s, denom_s = contig_depth_profile(counts_swap, yield_excl)
    # Exact bit identity by construction: ref + alt == alt + ref in int64.
    assert_array_equal(mu, mu_s)
    assert_array_equal(site_dp, site_dp_s)
    assert denom == denom_s

    est = estimate_component_yields(
        counts, site_indices, syn["positions"], syn["x0"], syn["x1"], syn["bin_edges"], yield_excl, K, mu, site_dp, denom
    )
    est_s = estimate_component_yields(
        counts_swap, site_indices, syn["positions"], syn["x0"], syn["x1"], syn["bin_edges"], yield_excl, K, mu_s, site_dp_s, denom_s
    )
    # Exact bit identity by construction: EM reads only int64 total depth and painting labels.
    assert_array_equal(est.active_sites, est_s.active_sites)
    assert_array_equal(est.rho_loss, est_s.rho_loss)
    assert_array_equal(est.pval, est_s.pval)
    assert_array_equal(est.phi, est_s.phi)
    assert_array_equal(est.f_stat, est_s.f_stat)

    del_hits = (est.active_sites >= 55) & (est.active_sites < 85)
    assert np.count_nonzero(del_hits) >= 25
    assert np.median(est.rho_loss[0, del_hits]) < 0.25
    assert np.median(est.rho_loss[2:, del_hits]) > 0.85

    bias_hits = (est.active_sites >= 160) & (est.active_sites < 190)
    assert np.count_nonzero(bias_hits) >= 15
    assert np.median(est.rho_loss[1, bias_hits]) < 0.65
    assert np.median(est.rho_loss[2:, bias_hits]) > 0.85

    truth = syn["alleles"]
    released_base = truth.copy()
    inference_base = truth.copy()
    panel_kept = np.ones(n_sites, dtype=np.bool_)
    released_base[0, 55:85] = 1 - truth[0, 55:85]
    inference_base[0, 55:85] = 1 - truth[0, 55:85]
    released_base[2, 60] = -1
    inference_base[2, 60] = truth[2, 60]
    skip_sites = np.array([65], dtype=np.int64)

    labels = np.stack([syn["x0"][:, syn["site_bin"]], syn["x1"][:, syn["site_bin"]]], axis=1).astype(np.int16)
    pair_mass = np.ones((n_samples, n_sites), dtype=np.float64)
    observed = (counts.sum(axis=2) > 0) & (~excluded[:, None])
    cohort = syn["laws"]

    new_rel, new_inf = refit_yield_loss(
        released_base, inference_base, panel_kept, labels, pair_mass, observed,
        counts, site_indices, cohort, est.active_sites, est.rho_loss,
        syn["error"], syn["het"], 0.02, 0.005, 0.001, 2,
        excluded_rows=corrected_rows, skip_ev_sites=skip_sites,
    )

    unskipped_del = np.array([s for s in range(55, 85) if s != 65 and s in set(est.active_sites.tolist())])
    assert len(unskipped_del) >= 25
    assert np.count_nonzero(new_rel[0, unskipped_del] == -1) >= int(0.5 * len(unskipped_del))
    wrong_after = int(np.count_nonzero((new_rel[0, unskipped_del] >= 0) & (new_rel[0, unskipped_del] != truth[0, unskipped_del])))
    assert wrong_after < len(unskipped_del) // 3
    assert_array_equal(new_rel[:, 65], released_base[:, 65])
    assert_array_equal(new_inf[:, 65], inference_base[:, 65])
    assert_array_equal(new_rel[2:, :], released_base[2:, :])
    # M-B12 (4.45): at every re-evaluated column the inference is the released call at the kept sites (a withheld
    # cell such as [2, 60] leaves the inference there); other columns keep the inference input untouched.
    flagged = sorted(
        int(s) for s, low in zip(est.active_sites, est.rho_loss.min(axis=0), strict=True)
        if low < YIELD_LOSS_THRESHOLD and s != 65
    )
    expected_inf = inference_base.copy()
    expected_inf[:, flagged] = new_rel[:, flagged]
    assert_array_equal(new_inf, expected_inf)
    assert new_rel[2, 60] == -1 and new_inf[2, 60] == (-1 if 60 in flagged else truth[2, 60])

    def _flip(arr):
        return np.where(arr >= 0, 1 - arr, -1).astype(np.int8)

    new_rel_s, new_inf_s = refit_yield_loss(
        _flip(released_base), _flip(inference_base), panel_kept, labels, pair_mass, observed,
        counts_swap, site_indices, cohort[..., ::-1].copy(), est_s.active_sites, est_s.rho_loss,
        syn["error"], 1.0 - syn["het"], 0.02, 0.005, 0.001, 2,
        excluded_rows=corrected_rows, skip_ev_sites=skip_sites,
    )
    assert_array_equal(new_rel, _flip(new_rel_s))
    assert_array_equal(new_inf, _flip(new_inf_s))

    # QC-A corrected_rows exclusion: extreme counts on corrected_rows must not alter EM or refit
    counts_corrupt = counts.copy()
    counts_corrupt[list(corrected_rows), :, 0] = 500
    counts_corrupt[list(corrected_rows), :, 1] = 0
    mu_c, dp_c, den_c = contig_depth_profile(counts_corrupt, yield_excl)
    # Exact bit identity by construction: excluded rows never enter site_dp or denom.
    assert_array_equal(dp_c, site_dp)
    assert den_c == denom
    est_c = estimate_component_yields(
        counts_corrupt, site_indices, syn["positions"], syn["x0"], syn["x1"], syn["bin_edges"], yield_excl, K, mu_c, dp_c, den_c
    )
    assert_array_equal(est_c.active_sites, est.active_sites)
    assert_array_equal(est_c.rho_loss, est.rho_loss)
    rel_c, inf_c = refit_yield_loss(
        released_base, inference_base, panel_kept, labels, pair_mass, observed,
        counts_corrupt, site_indices, cohort, est_c.active_sites, est_c.rho_loss,
        syn["error"], syn["het"], 0.02, 0.005, 0.001, 2,
        excluded_rows=corrected_rows, skip_ev_sites=skip_sites,
    )
    assert_array_equal(rel_c, new_rel)
    assert_array_equal(inf_c, new_inf)


def test_uncarried_founder_keeps_unit_yield_and_untouched_alleles():
    """BLOCKER-1 regression: with K=3, high-frequency deleted founder 0 (rho~0), intact founder 1 (r_act~2,
    so ref_scale > 1 / 0.70), and uncarried founder 2 (H=0), founder 2 keeps rho == 1.0 and is NOT wiped."""
    rng = np.random.default_rng(209)
    n_samples, K, n_sites = 60, 3, 100
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    bin_edges = np.array([positions[0], positions[-1] + 1], dtype=np.int64)
    # Only founders 0 and 1 are carried (founder 2 has H == 0 everywhere!)
    x0 = np.zeros((n_samples, 1), dtype=np.int64)
    x1 = np.ones((n_samples, 1), dtype=np.int64)
    x0[:15, 0] = 0
    x1[:15, 0] = 0
    x0[15:30, 0] = 1
    x1[15:30, 0] = 1
    # Remaining 30 samples are (0, 1) hets -> 50% founder 0, 50% founder 1, 0% founder 2

    yield_map = np.ones((K, n_sites), dtype=np.float64)
    yield_map[0, 20:80] = 0.0  # founder 0 deleted -> intact founder 1 has raw relative rate ~ 2.0
    lam = 12.0 * 0.5 * (yield_map[x0[:, 0]] + yield_map[x1[:, 0]])
    dp = rng.poisson(lam).astype(np.int32)
    counts = np.ascontiguousarray(np.stack([dp, np.zeros_like(dp)], axis=-1), dtype=np.int32)
    excluded = np.zeros(n_samples, dtype=np.bool_)
    site_indices = np.arange(n_sites, dtype=np.int64)

    mu, site_dp, denom = contig_depth_profile(counts, excluded)
    est = estimate_component_yields(
        counts, site_indices, positions, x0, x1, bin_edges, excluded, K, mu, site_dp, denom
    )
    interior = (est.active_sites >= 30) & (est.active_sites < 70)
    assert np.count_nonzero(interior) >= 35
    assert np.median(est.rho_loss[0, interior]) < 0.20
    # Exact 1.0 by construction: uncarried founder (H <= min_exposure) is pinned to 1.0 after normalization.
    assert_array_equal(est.rho_loss[2, :], np.ones(len(est.active_sites), dtype=np.float64))

    # Loss-only refit must NOT wipe uncarried founder 2's pre-existing alleles
    base = np.ones((K, n_sites), dtype=np.int8)
    base[2, :] = np.arange(n_sites, dtype=np.int8) % 2
    labels = np.stack([np.repeat(x0, n_sites, axis=1), np.repeat(x1, n_sites, axis=1)], axis=1).astype(np.int16)
    pair_mass = np.ones((n_samples, n_sites), dtype=np.float64)
    observed = counts.sum(axis=2) > 0
    laws = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64)
    new_rel, new_inf = refit_yield_loss(
        base, base, np.ones(n_sites, dtype=np.bool_), labels, pair_mass, observed, counts, site_indices, laws,
        est.active_sites, est.rho_loss, np.full(n_samples, 0.005), np.full(n_samples, 0.5),
        0.0, 0.01, 0.0, 2,
    )
    assert_array_equal(new_rel[2, :], base[2, :])
    assert_array_equal(new_inf[2, :], base[2, :])


def test_refit_jacobi_permutation_invariance_partner_bounds_and_supporter_masses():
    """BLOCKER-2 regression: >=2 simultaneously depressed founders are strictly invariant to founder-row
    permutations and 0/1 swap (coordinate ascent, A24-01), one-sided -1 partner cells are safely skipped,
    and supporters use REFIT_TIE_QUANTUM + rounded posterior-mass expected counts."""
    K = 4
    n_sites = 1
    # Founders 0 and 1 are BOTH depressed (0.35 and 0.45); founders 2 and 3 are intact (1.0).
    # Samples pair (0, 1) together AND each with intact founders 2, 3, PLUS one-sided -1 and OOB cells!
    pairs = [
        (0, 1), (0, 1), (0, 1),  # co-painted depressed pair: order-sensitive under Gauss-Seidel!
        (0, 2), (0, 2), (0, 3),  # depressed 0 with intact partners
        (1, 2), (1, 3), (1, 3),  # depressed 1 with intact partners
        (0, -1), (-1, 1), (0, K),  # one-sided -1 and out-of-range partner cells (must be skipped!)
    ]
    N = len(pairs)
    labels = np.array([[a, b] for a, b in pairs], dtype=np.int16)[:, :, None]
    counts = np.array([
        [2, 8], [1, 7], [2, 6],
        [10, 0], [8, 0], [3, 6],
        [9, 1], [1, 8], [2, 7],
        [0, 50], [0, 50], [0, 50],  # huge bogus counts on one-sided -1 / OOB rows that must be ignored
    ], dtype=np.int32)[:, None, :]
    base = np.array([[0], [1], [0], [1]], dtype=np.int8)
    rho = np.array([[0.35], [0.45], [1.0], [1.0]], dtype=np.float64)
    pm = np.ones((N, 1), dtype=np.float64)
    mf = np.full((N, 1), 0.9, dtype=np.float64)
    ms = np.full((N, 1), 0.85, dtype=np.float64)
    obs = np.ones((N, 1), dtype=np.bool_)
    laws = np.full((N, 1, 2), 0.25, dtype=np.float64)
    err = np.full(N, 0.005, dtype=np.float64)
    het = np.full(N, 0.48, dtype=np.float64)
    sidx = np.array([0], dtype=np.int64)
    ys = np.array([0], dtype=np.int64)

    rel_ref, inf_ref = refit_yield_loss(
        base, base, KEPT1, labels, pm, obs, counts, sidx, laws, ys, rho,
        err, het, 0.02, 0.01, 0.001, 2, mass_first=mf, mass_second=ms,
    )

    # 1. Exact permutation invariance across all 24 permutations of the 4 founder rows!
    for perm in itertools.permutations(range(K)):
        p = np.array(perm, dtype=np.int64)
        inv_p = np.empty(K, dtype=np.int64)
        inv_p[p] = np.arange(K)
        lab_p = labels.copy()
        for idx_n in range(N):
            for t in range(2):
                v = int(lab_p[idx_n, t, 0])
                if 0 <= v < K:
                    lab_p[idx_n, t, 0] = int(inv_p[v])
        rel_p, inf_p = refit_yield_loss(
            base[p], base[p], KEPT1, lab_p, pm, obs, counts, sidx, laws, ys, rho[p],
            err, het, 0.02, 0.01, 0.001, 2, mass_first=mf, mass_second=ms,
        )
        assert_array_equal(rel_p[inv_p], rel_ref)
        assert_array_equal(inf_p[inv_p], inf_ref)

    # 2. Exact 0/1 swap equivariance with >= 2 depressed founders
    flip_base = np.where(base >= 0, 1 - base, -1).astype(np.int8)
    rel_s, inf_s = refit_yield_loss(
        flip_base, flip_base, KEPT1, labels, pm, obs, counts[..., ::-1].copy(), sidx,
        laws[..., ::-1].copy(), ys, rho, err, 1.0 - het, 0.02, 0.01, 0.001, 2,
        mass_first=mf, mass_second=ms,
    )
    assert_array_equal(np.where(rel_s >= 0, 1 - rel_s, -1), rel_ref)
    assert_array_equal(np.where(inf_s >= 0, 1 - inf_s, -1), inf_ref)

    # 3. One-sided -1 partner cell MUST NOT read cur[-1] == cur[K-1]
    base_alt_last = base.copy()
    base_alt_last[K - 1, 0] = -1  # if (0, -1) had indexed cur[-1], changing cur[K-1] would change founder 0!
    labels_only_onesided = np.array([[[0], [-1]], [[0], [-1]], [[0], [-1]]], dtype=np.int16)
    counts_huge = np.array([[[0, 40]], [[0, 40]], [[0, 40]]], dtype=np.int32)
    rel_os, _ = refit_yield_loss(
        base, base, KEPT1, labels_only_onesided, np.ones((3, 1)), np.ones((3, 1), dtype=np.bool_),
        counts_huge, sidx, np.full((3, 1, 2), 0.25), ys, rho,
        np.full(3, 0.005), np.full(3, 0.5), 0.0, 0.01, 0.0, 2,
    )
    # A24-05 (4.45): every carrier has a -1 partner, so depressed founder 0 has no observed carrier at the site and
    # keeps its upstream call (4.44 wiped it to -1); the bogus counts never enter.
    assert rel_os[0, 0] == base[0, 0]

    # 4. Posterior-mass expected supporter counts + REFIT_TIE_QUANTUM gating
    # Two strong homozygous carriers of depressed founder 0 (each gives ev1 >> RELEASE_LOG_ODDS)
    lab_2 = np.array([[[0], [0]], [[0], [0]], [[0], [0]]], dtype=np.int16)
    cnt_2 = np.array([[[0, 15]], [[0, 15]], [[0, 0]]], dtype=np.int32)  # 3rd sample has 0 depth -> diff=0 <= tie_quantum
    pm_2 = np.ones((3, 1), dtype=np.float64)
    obs_2 = np.ones((3, 1), dtype=np.bool_)
    laws_2 = np.full((3, 1, 2), 0.25)
    base_2 = np.array([[0], [0]], dtype=np.int8)
    rho_2 = np.array([[0.3], [1.0]], dtype=np.float64)
    # Row masses [1.0, 0.3, 1.0]: 3rd sample has diff=0 (not counted!), active mass = 1.3 -> floor(1.8)=1 < 2 -> -1
    mf_low = np.array([[1.0], [0.3], [1.0]], dtype=np.float64)
    rel_low, _ = refit_yield_loss(
        base_2, base_2, KEPT1, lab_2, pm_2, obs_2, cnt_2, sidx, laws_2, ys, rho_2,
        np.full(3, 0.005), np.full(3, 0.5), 0.0, 0.01, 0.0, 2, mass_first=mf_low, mass_second=mf_low,
    )
    assert rel_low[0, 0] == -1
    # Row masses [1.0, 0.7, 1.0]: active mass = 1.7 -> floor(2.2)=2 >= 2 -> called 1!
    mf_hi = np.array([[1.0], [0.7], [1.0]], dtype=np.float64)
    rel_hi, _ = refit_yield_loss(
        base_2, base_2, KEPT1, lab_2, pm_2, obs_2, cnt_2, sidx, laws_2, ys, rho_2,
        np.full(3, 0.005), np.full(3, 0.5), 0.0, 0.01, 0.0, 2, mass_first=mf_hi, mass_second=mf_hi,
    )
    assert rel_hi[0, 0] == 1
    # Sub-quantum carrier check: a carrier with pair_mass=1e-10 gives |diff| < REFIT_TIE_QUANTUM and cannot support
    pm_tiny = np.array([[1.0], [1e-10], [0.0]], dtype=np.float64)
    rel_q, _ = refit_yield_loss(
        base_2, base_2, KEPT1, lab_2, pm_tiny, obs_2, cnt_2, sidx, laws_2, ys, rho_2,
        np.full(3, 0.005), np.full(3, 0.5), 0.0, 0.01, 0.0, 2, mass_first=np.ones((3, 1)), mass_second=np.ones((3, 1)),
    )
    assert rel_q[0, 0] == -1


def test_null_controls_poisson_overdispersed_nb_and_split_libraries():
    """Clean Poisson, block-correlated overdispersed NB, and split-depth multi-library nulls keep FPR < 0.5%,
    with phi_resid automatically calibrating > 1.5 under overdispersion."""
    n_samples, K, n_sites = 80, 6, 2000
    excluded = np.zeros(n_samples, dtype=np.bool_)
    site_indices = np.arange(n_sites, dtype=np.int64)

    syn_pois = _synthetic_cross(301, n_samples=n_samples, n_founders=K, n_sites=n_sites, mean_depth=8.0)
    mu, sdp, den = contig_depth_profile(syn_pois["counts"], excluded)
    est_p = estimate_component_yields(
        syn_pois["counts"], site_indices, syn_pois["positions"], syn_pois["x0"], syn_pois["x1"],
        syn_pois["bin_edges"], excluded, K, mu, sdp, den,
    )
    assert len(est_p.active_sites) / n_sites < 0.005

    syn_nb = _synthetic_cross(
        302, n_samples=n_samples, n_founders=K, n_sites=n_sites, mean_depth=10.0, overdispersion=0.35, block_corr=6
    )
    mu_nb, sdp_nb, den_nb = contig_depth_profile(syn_nb["counts"], excluded)
    est_nb = estimate_component_yields(
        syn_nb["counts"], site_indices, syn_nb["positions"], syn_nb["x0"], syn_nb["x1"],
        syn_nb["bin_edges"], excluded, K, mu_nb, sdp_nb, den_nb,
    )
    assert float(np.median(est_nb.phi)) > 1.5
    assert len(est_nb.active_sites) / n_sites < 0.005

    scales = np.concatenate([np.full(75, 1.2), np.full(5, 0.2)])
    syn_ml = _synthetic_cross(
        303, n_samples=n_samples, n_founders=K, n_sites=n_sites, mean_depth=10.0, sample_scales=scales
    )
    mu_ml, sdp_ml, den_ml = contig_depth_profile(syn_ml["counts"], excluded)
    est_ml = estimate_component_yields(
        syn_ml["counts"], site_indices, syn_ml["positions"], syn_ml["x0"], syn_ml["x1"],
        syn_ml["bin_edges"], excluded, K, mu_ml, sdp_ml, den_ml,
    )
    assert len(est_ml.active_sites) / n_sites < 0.005


def test_k30_linear_scaling_and_detection():
    """AGENTS 2.5: full-K Quasi-Poisson EM works cleanly at K = 30 with no small-K caps and detects a deleted
    founder in O(N * em_iters + K) per site."""
    K, n_samples, n_sites = 30, 120, 1500
    yield_map = np.ones((K, n_sites), dtype=np.float64)
    yield_map[29, 500:560] = 0.0
    syn = _synthetic_cross(404, n_samples=n_samples, n_founders=K, n_sites=n_sites, mean_depth=10.0, yield_map=yield_map)
    excluded = np.zeros(n_samples, dtype=np.bool_)
    site_indices = np.arange(n_sites, dtype=np.int64)
    mu, sdp, den = contig_depth_profile(syn["counts"], excluded)
    est = estimate_component_yields(
        syn["counts"], site_indices, syn["positions"], syn["x0"], syn["x1"],
        syn["bin_edges"], excluded, K, mu, sdp, den,
    )
    hits = (est.active_sites >= 505) & (est.active_sites < 555)
    assert np.count_nonzero(hits) >= 40
    assert float(np.median(est.rho_loss[29, hits])) < 0.30
    assert float(np.median(est.rho_loss[:29, hits])) > 0.85


def test_phase_hooks_brute_force_parity_windowed_lazy_and_swap():
    """MAJOR-1/2/3: Shared phase hooks match independent brute-force Python ordered GLs (rtol=1e-9, atol=1e-10),
    match release_kernels.site_posteriors at uniform rho, support lazy PairArray + CohortColumns without
    materialization, support exclude_cols/exclude_mask, work on non-zero-offset windows [left, right), preserve
    inactive sites bit-identically, and satisfy exact 0/1 REF/ALT swap equivariance."""
    rng = np.random.default_rng(505)
    N, S, B, m = 10, 5, 2, 12
    state_classes = ((0,), (1,), (2,), (0, 1))
    panel_cols = np.arange(10, 10 + m, dtype=np.int64)
    yield_sites = np.array([12, 16, 19], dtype=np.int64)
    yield_rho = np.array([
        [0.10, 0.25, 0.05],
        [1.00, 0.60, 1.00],
        [1.00, 1.00, 0.50],
    ], dtype=np.float64)
    table = build_state_yield_table(yield_sites, yield_rho, panel_cols, state_classes, S)
    assert table is not None
    assert_array_equal(table.active_cols, [2, 6, 9])
    assert_array_equal(table.site_slot, [-1, -1, 0, -1, -1, -1, 1, -1, -1, 2, -1, -1])
    assert_allclose(table.state_rho[3], [0.55, 0.425, 0.525], rtol=RTOL, atol=ATOL)
    # Exact 1.0 by construction: BACKGROUND state is initialized to 1.0 and never overwritten.
    assert_array_equal(table.state_rho[4], [1.0, 1.0, 1.0])

    # MAJOR-2: exclude_cols & exclude_mask drop site_error-adjusted sites cleanly
    t_ex_cols = build_state_yield_table(
        yield_sites, yield_rho, panel_cols, state_classes, S, exclude_cols=np.array([6], dtype=np.int64)
    )
    assert t_ex_cols is not None
    assert_array_equal(t_ex_cols.active_cols, [2, 9])
    assert t_ex_cols.site_slot[6] == -1
    ex_mask = np.zeros(m, dtype=np.bool_)
    ex_mask[[2, 9]] = True
    t_ex_mask = build_state_yield_table(yield_sites, yield_rho, panel_cols, state_classes, S, exclude_mask=ex_mask)
    assert t_ex_mask is not None
    assert_array_equal(t_ex_mask.active_cols, [6])
    assert build_state_yield_table(
        yield_sites, yield_rho, panel_cols, state_classes, S, exclude_cols=np.array([2, 6, 9])
    ) is None
    with pytest.raises(ValueError, match="exclude_mask shape"):
        build_state_yield_table(yield_sites, yield_rho, panel_cols, state_classes, S, exclude_mask=np.zeros(3, dtype=bool))
    assert build_state_yield_table(None, None, panel_cols, state_classes, S) is None
    assert build_state_yield_table(np.array([99], dtype=np.int64), yield_rho[:, :1], panel_cols, state_classes, S) is None

    X = rng.integers(0, S, size=(N, 2, B), dtype=np.int64)
    # Ensure test sample n_test=3 carries unequal-yield pair (0, 1) in both bins so active sites exercise ordered GLs
    n_test = 3
    X[n_test, 0, :] = 0
    X[n_test, 1, :] = 1
    site_bin = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    alleles = rng.integers(0, 2, size=(S, m), dtype=np.int8)
    alleles[4, :] = -1
    counts = rng.integers(0, 15, size=(N, m, 2), dtype=np.int32)
    counts[n_test, [2, 6, 9], :] = [[4, 9], [7, 3], [5, 5]]
    err = rng.uniform(0.005, 0.02, size=N)
    het = err + (1.0 - 2.0 * err) * rng.uniform(0.42, 0.56, size=N)
    inv = 0.04
    eps = 0.01
    d_mis = 0.002
    gl = likelihoods_by_sample(counts, err, het, inv, 64).astype(np.float32)
    laws3 = rng.dirichlet(np.ones(3), size=(N, m))
    laws2 = np.ascontiguousarray(laws3[..., [0, 2]])
    excluded = np.zeros(N, dtype=np.bool_)
    excluded[0] = True
    corrected = np.zeros(N, dtype=np.bool_)
    corrected[1] = True
    site_miss = np.zeros(m, dtype=np.float64)
    site_miss[6] = 0.2

    # --- 1. Brute-force Python parity for patch_allele_evidence_yield ---
    E_base = rng.normal(size=(S, m))
    E_got = E_base.copy()
    patch_allele_evidence_yield(
        E_got, X, site_bin, alleles, gl, counts, laws2, excluded, corrected,
        table, err, het, inv, eps, allele_misread=d_mis, site_miss=site_miss,
    )
    inactive = table.site_slot < 0
    # Exact bit identity by construction: inactive columns are never written by the kernel.
    assert_array_equal(E_got[:, inactive], E_base[:, inactive])

    E_bf = E_base.copy()
    for idx, s in enumerate(table.active_cols):
        E_bf[:, s] = 0.0
        b = int(site_bin[s])
        m0s, m2s = max(site_miss[s], 0.0), max(-site_miss[s], 0.0)
        for n in range(N):
            if excluded[n]:
                continue
            l0, l1 = int(X[n, 0, b]), int(X[n, 1, b])
            a0, a1 = int(alleles[l0, s]), int(alleles[l1, s])
            same = l0 == l1
            v0 = (a0 >= 0) and (same or a1 >= 0)
            v1 = (a1 >= 0) and (a0 >= 0) and (not same)
            if not v0 and not v1:
                continue
            q0, q2 = float(laws2[n, s, 0]), float(laws2[n, s, 1])
            q1 = max(0.0, 1.0 - (q0 + q2))
            rx, ry = float(table.state_rho[l0, idx]), float(table.state_rho[l1, idx])
            if (not corrected[n]) and abs(rx - ry) > YIELD_DIFF_TOLERANCE:
                g00, g01, g10, g11, g_eq = _py_ordered_yield_gl(
                    int(counts[n, s, 0]), int(counts[n, s, 1]), float(err[n]), float(het[n]), inv, rx, ry, m0s, m2s,
                    return_eq=True,
                )
                bg = (q0 * g00 + q2 * g11) + q1 * g_eq
                c00, c01, c10, c11 = misread_ordered(g00, g01, g10, g11, d_mis)
                lg = [math.log(max((1.0 - eps) * c + eps * bg, YIELD_LOG_FLOOR)) for c in (c00, c01, c10, c11)]
                e0_v = (lg[3] - lg[0]) if same else ((lg[3] - lg[1]) if a1 >= 1 else (lg[2] - lg[0]))
                e1_v = (lg[3] - lg[2]) if a0 >= 1 else (lg[1] - lg[0])
            else:
                g0, g1, g2 = (float(gl[n, s, k]) for k in range(3))
                bg = (q0 * g0 + q2 * g2) + q1 * g1
                t0, t1, t2 = misread_unordered(g0, g1, g2, d_mis)
                lg = [math.log(max((1.0 - eps) * t + eps * bg, YIELD_LOG_FLOOR)) for t in (t0, t1, t2)]
                e0_v = (lg[2] - lg[0]) if same else ((lg[2] - lg[1]) if a1 >= 1 else (lg[1] - lg[0]))
                e1_v = (lg[2] - lg[1]) if a0 >= 1 else (lg[1] - lg[0])
            if v0:
                E_bf[l0, s] += e0_v
            if v1:
                E_bf[l1, s] += e1_v
    assert_allclose(E_got, E_bf, rtol=RTOL, atol=ATOL)

    # MAJOR-1(a): lazy PairArray counts + CohortColumns laws (with contig offset mapping) match dense bit-for-bit
    pad = 7
    counts_contig = np.zeros((N, pad + m, 2), dtype=np.int32)
    counts_contig[:, pad:] = counts
    laws_contig = np.zeros((N, pad + m, 2), dtype=np.float64)
    laws_contig[:, pad:] = laws2
    abs_cols = np.arange(pad, pad + m, dtype=np.int64)
    pair_counts = _make_pair_array(counts_contig, forbidden_materialise=True)
    cohort_cols = CohortColumns(source=laws_contig, columns=abs_cols)
    E_lazy = E_base.copy()
    patch_allele_evidence_yield(
        E_lazy, X, site_bin, alleles, gl, pair_counts, cohort_cols, excluded, corrected,
        table, err, het, inv, eps, allele_misread=d_mis, site_miss=site_miss,
        count_columns=abs_cols,
    )
    assert_allclose(E_lazy, E_got, rtol=RTOL, atol=ATOL)

    # Swap equivariance for patch_allele_evidence_yield
    alleles_s = np.where(alleles >= 0, 1 - alleles, -1).astype(np.int8)
    E_swap = (-E_base).copy()
    patch_allele_evidence_yield(
        E_swap, X, site_bin, alleles_s, gl[..., ::-1].copy(), counts[..., ::-1].copy(),
        laws2[..., ::-1].copy(), excluded, corrected,
        table, err, 1.0 - het, inv, eps, allele_misread=d_mis, site_miss=-site_miss,
    )
    assert_allclose(E_got[:, table.active_cols], -E_swap[:, table.active_cols], rtol=RTOL, atol=ATOL)

    # --- 2. sample_yield_carrier_terms: exact delta parity against patch_allele_evidence_yield + non-zero windows ---
    excl_without_test = excluded.copy()
    excl_without_test[n_test] = True
    E_without = E_base.copy()
    patch_allele_evidence_yield(
        E_without, X, site_bin, alleles, gl, counts, laws2, excl_without_test, corrected,
        table, err, het, inv, eps, allele_misread=d_mis, site_miss=site_miss,
    )
    delta_E = E_got - E_without

    labels_n = np.stack([X[n_test, 0, site_bin], X[n_test, 1, site_bin]], axis=0)
    counts_n_act = np.ascontiguousarray(counts[n_test, table.active_cols], dtype=np.int32)
    e0_full = np.full(m, -99.0, dtype=np.float64)
    e1_full = np.full(m, -99.0, dtype=np.float64)
    sample_yield_carrier_terms(
        e0_full, e1_full, labels_n, alleles, counts_n_act, laws3[n_test],
        table.site_slot, table.state_rho, float(err[n_test]), float(het[n_test]), inv, eps,
        allele_misread=d_mis, site_miss=site_miss,
    )
    # Inactive sites stay untouched (-99.0 by construction); active sites match sample n_test's exact delta in E!
    assert_array_equal(e0_full[inactive], np.full(int(inactive.sum()), -99.0))
    assert_array_equal(e1_full[inactive], np.full(int(inactive.sum()), -99.0))
    for s in table.active_cols:
        l0, l1 = int(labels_n[0, s]), int(labels_n[1, s])
        assert_allclose(e0_full[s], delta_E[l0, s], rtol=RTOL, atol=ATOL)
        assert_allclose(e1_full[s], delta_E[l1, s], rtol=RTOL, atol=ATOL)

    # MAJOR-1(b) + Part-2 MAJOR-1 regression: non-zero-offset windows INCLUDING w == n_active (= 3) with
    # slot != offset! Window (4, 7) has width 3 == n_active, site_slot = [-1, -1, 1], site_miss[6] = 0.2 ->
    # must map window offset 2 to slot 1 (never mis-indexing by shape sniffing!), and match site_miss_active!
    e0_win = np.full(m, -99.0, dtype=np.float64)
    e1_win = np.full(m, -99.0, dtype=np.float64)
    for left, right in ((0, 4), (4, 7), (7, 12)):
        sample_yield_carrier_terms(
            e0_win[left:right], e1_win[left:right], labels_n[:, left:right], alleles[:, left:right],
            counts_n_act, laws3[n_test, left:right],
            table.site_slot[left:right], table.state_rho, float(err[n_test]), float(het[n_test]), inv, eps,
            allele_misread=d_mis, site_miss=site_miss[left:right],
        )
    assert_allclose(e0_win, e0_full, rtol=RTOL, atol=ATOL)
    assert_allclose(e1_win, e1_full, rtol=RTOL, atol=ATOL)

    # Explicit site_miss_active [A_m] matches window-length site_miss on window (4, 7), and invalid combinations raise!
    e0_act, e1_act = np.full(3, -99.0), np.full(3, -99.0)
    sample_yield_carrier_terms(
        e0_act, e1_act, labels_n[:, 4:7], alleles[:, 4:7], counts_n_act, laws3[n_test, 4:7],
        table.site_slot[4:7], table.state_rho, float(err[n_test]), float(het[n_test]), inv, eps,
        allele_misread=d_mis, site_miss_active=site_miss[table.active_cols],
    )
    assert_allclose(e0_act, e0_full[4:7], rtol=RTOL, atol=ATOL)
    assert_allclose(e1_act, e1_full[4:7], rtol=RTOL, atol=ATOL)
    with pytest.raises(ValueError, match="at most one"):
        sample_yield_carrier_terms(
            e0_act.copy(), e1_act.copy(), labels_n[:, 4:7], alleles[:, 4:7], counts_n_act, laws3[n_test, 4:7],
            table.site_slot[4:7], table.state_rho, float(err[n_test]), float(het[n_test]), inv, eps,
            site_miss=site_miss[4:7], site_miss_active=site_miss[table.active_cols],
        )
    with pytest.raises(ValueError, match="site_miss shape"):
        sample_yield_carrier_terms(
            e0_act.copy(), e1_act.copy(), labels_n[:, 4:7], alleles[:, 4:7], counts_n_act, laws3[n_test, 4:7],
            table.site_slot[4:7], table.state_rho, float(err[n_test]), float(het[n_test]), inv, eps,
            site_miss=np.zeros(2, dtype=np.float64),
        )
    with pytest.raises(ValueError, match="site_miss_active shape"):
        sample_yield_carrier_terms(
            e0_act.copy(), e1_act.copy(), labels_n[:, 4:7], alleles[:, 4:7], counts_n_act, laws3[n_test, 4:7],
            table.site_slot[4:7], table.state_rho, float(err[n_test]), float(het[n_test]), inv, eps,
            site_miss_active=np.zeros(2, dtype=np.float64),
        )

    # Swap equivariance for sample_yield_carrier_terms
    e0_s = np.zeros(m, dtype=np.float64)
    e1_s = np.zeros(m, dtype=np.float64)
    sample_yield_carrier_terms(
        e0_s, e1_s, labels_n, alleles_s, counts_n_act[:, ::-1].copy(), laws3[n_test, :, ::-1].copy(),
        table.site_slot, table.state_rho, float(err[n_test]), float(1.0 - het[n_test]), inv, eps,
        allele_misread=d_mis, site_miss=-site_miss,
    )
    assert_allclose(e0_full[table.active_cols], -e0_s[table.active_cols], rtol=RTOL, atol=ATOL)
    assert_allclose(e1_full[table.active_cols], -e1_s[table.active_cols], rtol=RTOL, atol=ATOL)

    # --- 3. patch_site_posteriors_yield: brute-force Python parity + uniform-rho parity with release_kernels ---
    post = rng.dirichlet(np.ones(S * S), size=B).reshape(B, S, S)
    flips = rng.uniform(0.0, 0.15, size=(S, m))
    own_state = np.full((2, m), -1, dtype=np.int64)
    own_state[0] = X[n_test, 0, site_bin]
    own_flip = rng.uniform(0.0, 0.15, size=(2, m))
    out_base = rng.uniform(0.1, 0.4, size=(4, m))
    out_got = out_base.copy()
    patch_site_posteriors_yield(
        out_got, post, site_bin, alleles, gl[n_test], laws3[n_test], eps,
        (flips, own_state, own_flip), d_mis, table.site_slot, table.state_rho,
        counts_n_act, float(err[n_test]), float(het[n_test]), inv, site_miss=site_miss,
    )
    # Exact bit identity by construction: inactive sites are skipped before modifying out.
    assert_array_equal(out_got[:, inactive], out_base[:, inactive])

    # Independent brute-force Python reference for patch_site_posteriors_yield
    e_hom = 1.0 - math.sqrt(1.0 - eps)
    a_stay = 1.0 - e_hom
    out_bf = out_base.copy()
    for i in range(m):
        slot = int(table.site_slot[i])
        if slot < 0:
            continue
        out_bf[:, i] = 0.0
        b = int(site_bin[i])
        q0, q1, q2 = (float(laws3[n_test, i, k]) for k in range(3))
        pi1 = q2 + 0.5 * q1
        pi0 = 1.0 - pi1
        fl_i = flips[:, i].copy()
        for t in range(2):
            st = int(own_state[t, i])
            if st >= 0:
                fl_i[st] = own_flip[t, i]
        g0_u, g1_u, g2_u = (float(gl[n_test, i, k]) for k in range(3))
        t0_u, t1_u, t2_u = misread_unordered(g0_u, g1_u, g2_u, d_mis)
        m0s, m2s = max(site_miss[i], 0.0), max(-site_miss[i], 0.0)
        for x in range(S):
            ax = int(alleles[x, i])
            if ax < 0:
                continue
            f1x = fl_i[x] if ax == 0 else (1.0 - fl_i[x])
            f0x = 1.0 - f1x
            h00, h01 = a_stay * f0x + e_hom * pi0, a_stay * f1x + e_hom * pi1
            rx = float(table.state_rho[x, slot])
            for y in range(S):
                ay = int(alleles[y, i])
                if ay < 0:
                    continue
                p_xy = float(post[b, x, y])
                if p_xy <= 0.0:
                    continue
                f1y = fl_i[y] if ay == 0 else (1.0 - fl_i[y])
                f0y = 1.0 - f1y
                h10, h11 = a_stay * f0y + e_hom * pi0, a_stay * f1y + e_hom * pi1
                ry = float(table.state_rho[y, slot])
                if abs(rx - ry) > YIELD_DIFF_TOLERANCE:
                    g00, g01, g10, g11 = _py_ordered_yield_gl(
                        int(counts[n_test, i, 0]), int(counts[n_test, i, 1]),
                        float(err[n_test]), float(het[n_test]), inv, rx, ry, m0s, m2s,
                    )
                    c00, c01, c10, c11 = misread_ordered(g00, g01, g10, g11, d_mis)
                    lp = [a_stay * a_stay * f0x * f0y, a_stay * a_stay * f0x * f1y, a_stay * a_stay * f1x * f0y, a_stay * a_stay * f1x * f1y]
                    hs = [h00 * h10, h00 * h11, h01 * h10, h01 * h11]
                    gs = [g00, g01, g10, g11]
                    cs = [c00, c01, c10, c11]
                    ws = [lp[k] * cs[k] + (hs[k] - lp[k]) * gs[k] for k in range(4)]
                else:
                    lp = [a_stay * a_stay * f0x * f0y, a_stay * a_stay * f0x * f1y, a_stay * a_stay * f1x * f0y, a_stay * a_stay * f1x * f1y]
                    hs = [h00 * h10, h00 * h11, h01 * h10, h01 * h11]
                    gs = [g0_u, g1_u, g1_u, g2_u]
                    ts = [t0_u, t1_u, t1_u, t2_u]
                    ws = [lp[k] * ts[k] + (hs[k] - lp[k]) * gs[k] for k in range(4)]
                z = sum(ws)
                if z > 0.0:
                    for k in range(4):
                        out_bf[k, i] += p_xy * ws[k] / z
    assert_allclose(out_got, out_bf, rtol=RTOL, atol=ATOL)

    # Part-2 MAJOR-1 regression on patch_site_posteriors_yield: window (4, 7) has width 3 == n_active with
    # site_slot = [-1, -1, 1] and site_miss[6] = 0.2 -> matches full-array out_got[:, 4:7] for both window-length
    # site_miss and active-length site_miss_active!
    out_w = out_base[:, 4:7].copy()
    patch_site_posteriors_yield(
        out_w, post, site_bin[4:7], alleles[:, 4:7], gl[n_test, 4:7], laws3[n_test, 4:7], eps,
        (flips[:, 4:7], own_state[:, 4:7], own_flip[:, 4:7]), d_mis, table.site_slot[4:7], table.state_rho,
        counts_n_act, float(err[n_test]), float(het[n_test]), inv, site_miss=site_miss[4:7],
    )
    assert_allclose(out_w, out_got[:, 4:7], rtol=RTOL, atol=ATOL)
    out_wa = out_base[:, 4:7].copy()
    patch_site_posteriors_yield(
        out_wa, post, site_bin[4:7], alleles[:, 4:7], gl[n_test, 4:7], laws3[n_test, 4:7], eps,
        (flips[:, 4:7], own_state[:, 4:7], own_flip[:, 4:7]), d_mis, table.site_slot[4:7], table.state_rho,
        counts_n_act, float(err[n_test]), float(het[n_test]), inv, site_miss_active=site_miss[table.active_cols],
    )
    assert_allclose(out_wa, out_got[:, 4:7], rtol=RTOL, atol=ATOL)

    # Parity with release_kernels.site_posteriors when yields are equal across states (including site_miss=0)
    # Test both exact uniform (n_uniq==1 fast path) AND near-equal within YIELD_DIFF_TOLERANCE (forcing full loop!)
    ref_out = ref_site_posteriors(post, site_bin, alleles, gl[n_test], laws3[n_test], eps, flips, own_state, own_flip, d_mis)
    near_eq_rho = np.ones_like(table.state_rho)
    near_eq_rho[0, :] = 1.0 - 0.1 * YIELD_DIFF_TOLERANCE  # distinct float so n_uniq == 2, but |rx - ry| <= tol
    out_unif = ref_out.copy()
    patch_site_posteriors_yield(
        out_unif, post, site_bin, alleles, gl[n_test], laws3[n_test], eps,
        (flips, own_state, own_flip), d_mis, table.site_slot, near_eq_rho,
        counts_n_act, float(err[n_test]), float(het[n_test]), inv,
    )
    assert_allclose(out_unif, ref_out, rtol=RTOL, atol=ATOL)

    # Swap equivariance for patch_site_posteriors_yield (also exercises float64 GL overload)
    out_swap = out_base[::-1].copy()
    patch_site_posteriors_yield(
        out_swap, post, site_bin, alleles_s, gl[n_test, :, ::-1].astype(np.float64),
        laws3[n_test, :, ::-1].copy(), eps, (flips, own_state, own_flip), d_mis,
        table.site_slot, table.state_rho, counts_n_act[:, ::-1].copy(),
        float(err[n_test]), float(1.0 - het[n_test]), inv, site_miss=-site_miss,
    )
    assert_allclose(out_got[:, table.active_cols], out_swap[::-1, table.active_cols], rtol=RTOL, atol=ATOL)


def test_refit_chromosome_pair_array_and_site_miss_persistence_filter():
    """MAJOR-2 & MINOR-1: refit_chromosome handles PairArray counts without error and filters Front-1A
    gated site_miss (sites + class_sites) OUT of persisted ComponentRefit.yield_sites / yield_rho."""
    n_samples, K, n_sites = 48, 4, 80
    ym = np.ones((K, n_sites), dtype=np.float64)
    ym[0, 15:65] = 0.0
    syn = _synthetic_cross(555, n_samples=n_samples, n_founders=K, n_sites=n_sites, mean_depth=12.0, yield_map=ym)
    counts = syn["counts"]
    pair_counts = _make_pair_array(counts)
    err = syn["error"]
    het = syn["het"]
    gl = likelihoods_by_sample(counts, err, het, 0.0, 64).astype(np.float32)
    observed = counts.sum(axis=2) > 0
    excluded = np.zeros(n_samples, dtype=np.bool_)
    positions = syn["positions"]
    bin_edges = syn["bin_edges"]
    n_bins = len(bin_edges) - 1

    # Build minimal Painting + Component + Panel objects matching refit_chromosome's contract
    paths = np.stack([syn["x0"], syn["x1"]], axis=1).astype(np.int64)
    pair_states = np.zeros((n_samples, n_bins, 1, 2), dtype=np.uint8)
    pair_states[:, :, 0, 0] = np.minimum(syn["x0"], syn["x1"]).astype(np.uint8)
    pair_states[:, :, 0, 1] = np.maximum(syn["x0"], syn["x1"]).astype(np.uint8)
    pair_masses = np.ones((n_samples, n_bins, 1), dtype=np.float32)
    states = SimpleNamespace(
        n_states=K + 1,
        classes=tuple((r,) for r in range(K)),
        anchored=np.ones(K, dtype=np.bool_),
        positions=positions,
        site_indices=np.arange(n_sites, dtype=np.int64),
    )
    bins = SimpleNamespace(n_bins=n_bins, edges=bin_edges, starts=np.arange(n_bins, dtype=np.int64),
                           window_index=np.arange(n_bins, dtype=np.int64))
    @dataclass(frozen=True)
    class _Panel:
        released: np.ndarray
        inference: np.ndarray
        positions: np.ndarray
        kept: np.ndarray

        def site_indices(self) -> np.ndarray:
            return np.arange(n_sites, dtype=np.int64)

    panel = _Panel(released=syn["alleles"].copy(), inference=syn["alleles"].copy(), positions=positions,
                   kept=np.ones(n_sites, dtype=np.bool_))
    comp = SimpleNamespace(
        panel=panel,
        labels=paths,
        paths=paths,
        states=states,
        bins=bins,
        eligible=np.ones(n_samples, dtype=np.bool_),
        pair_states=pair_states,
        pair_masses=pair_masses,
        genotype_laws=None,
        transitions=SimpleNamespace(site_correlation=0.0),
    )
    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    painting = SimpleNamespace(
        contig="c1",
        sample_ids=sample_ids,
        components=(comp,),
        robustness_epsilon=0.01,
        allele_misread=0.0,
        parameters=SimpleNamespace(read_classes=2, emission_log_floor=1e-12),
    )
    ev = SimpleNamespace(
        contig="c1",
        sample_ids=sample_ids,
        positions=positions,
        likelihoods=gl,
        observed=observed,
        loo_frequencies=syn["laws"],
        founder_excluded=excluded,
        founder_weights=1.0 - excluded,
        counts=pair_counts,
        n_sites=n_sites,
        founder_view=lambda: ev,
    )
    read_model = SimpleNamespace(
        error_and_heterozygote=lambda: (err, het),
        heterozygote_inverse_concentration=0.0,
    )

    # First run without site_miss to find naturally active interior sites
    rf_clean = refit_chromosome(painting, ev, RefitParameters(), read_model=read_model)
    c_clean = rf_clean.components[0]
    assert c_clean.yield_sites is not None and len(c_clean.yield_sites) >= 20
    loss_site = int(c_clean.yield_sites[5])
    class_site = int(c_clean.yield_sites[10])

    # Now supply a SiteMiss gating loss_site (in .sites) and class_site (in .class_sites + .override_sites)
    override_gl = np.full((n_samples, 1, 3), 1.0 / 3.0, dtype=np.float64)
    sm = SiteMiss(
        sites=np.array([loss_site], dtype=np.int64),
        rates=np.array([0.7], dtype=np.float64),
        class_sites=np.array([class_site], dtype=np.int64),
        class_weights=np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
        override_sites=np.array([class_site], dtype=np.int64),
        override_gl=override_gl,
    )
    rf_gated = refit_chromosome(painting, ev, RefitParameters(), site_miss=sm, read_model=read_model)
    c_gated = rf_gated.components[0]
    assert c_gated.yield_sites is not None
    persisted = set(c_gated.yield_sites.tolist())
    assert loss_site not in persisted
    assert class_site not in persisted
    assert c_gated.yield_rho is not None and c_gated.yield_rho.shape == (K, len(c_gated.yield_sites))


def test_edge_cases_out_of_bin_and_core_count_determinism():
    """Handles N=0, K=0, K=1, m=0, N_used<=K_used, all-zero counts, out-of-bin flanking sites,
    counts=None/read_model=None, and is bit-identical across 1 vs 4 Numba threads."""
    # N = 0 (exact 0.0 by construction)
    mu0, dp0, den0 = contig_depth_profile(np.zeros((0, 5, 2), dtype=np.int32), np.zeros(0, dtype=np.bool_))
    assert mu0.shape == (0,) and dp0.shape == (5,) and den0 == 0.0
    # m = 0 (exact 0.0 by construction)
    mu_m0, dp_m0, den_m0 = contig_depth_profile(np.zeros((4, 0, 2), dtype=np.int32), np.zeros(4, dtype=np.bool_))
    assert mu_m0.shape == (4,) and dp_m0.shape == (0,) and den_m0 == 0.0
    # K = 0
    syn1 = _synthetic_cross(601, n_samples=20, n_founders=1, n_sites=30)
    excl1 = np.zeros(20, dtype=np.bool_)
    mu1, dp1, den1 = contig_depth_profile(syn1["counts"], excl1)
    est0 = estimate_component_yields(
        syn1["counts"], np.arange(30, dtype=np.int64), syn1["positions"], syn1["x0"], syn1["x1"],
        syn1["bin_edges"], excl1, 0, mu1, dp1, den1,
    )
    assert len(est0.active_sites) == 0 and est0.rho_loss.shape == (0, 0)
    # K = 1
    est1 = estimate_component_yields(
        syn1["counts"], np.arange(30, dtype=np.int64), syn1["positions"], syn1["x0"], syn1["x1"],
        syn1["bin_edges"], excl1, 1, mu1, dp1, den1,
    )
    assert len(est1.active_sites) == 0 and est1.rho_loss.shape == (1, 0)
    # All excluded
    est_all_ex = estimate_component_yields(
        syn1["counts"], np.arange(30, dtype=np.int64), syn1["positions"], syn1["x0"], syn1["x1"],
        syn1["bin_edges"], np.ones(20, dtype=np.bool_), 2, mu1, dp1, 0.0,
    )
    assert len(est_all_ex.active_sites) == 0
    # All counts == 0
    zero_cnt = np.zeros((10, 20, 2), dtype=np.int32)
    mu_z, dp_z, den_z = contig_depth_profile(zero_cnt, np.zeros(10, dtype=np.bool_))
    # Exact YIELD_DEPTH_FLOOR by construction (floored mean depth for all-zero samples).
    assert_array_equal(mu_z, np.full(10, YIELD_DEPTH_FLOOR))
    assert_array_equal(dp_z, np.zeros(20, dtype=np.int64))
    est_z = estimate_component_yields(
        zero_cnt, np.arange(20, dtype=np.int64), np.arange(1, 21, dtype=np.int64) * 50,
        np.zeros((10, 1), dtype=np.int64), np.ones((10, 1), dtype=np.int64),
        np.array([50, 1050], dtype=np.int64), np.zeros(10, dtype=np.bool_), 2, mu_z, dp_z, den_z,
    )
    assert len(est_z.active_sites) == 0
    # N_used <= K_used (e.g. N=4, K=6 -> df2 <= 0 -> safely untested)
    syn_small = _synthetic_cross(603, n_samples=4, n_founders=6, n_sites=30)
    excl_sm = np.zeros(4, dtype=np.bool_)
    mu_sm, dp_sm, den_sm = contig_depth_profile(syn_small["counts"], excl_sm)
    est_sm = estimate_component_yields(
        syn_small["counts"], np.arange(30, dtype=np.int64), syn_small["positions"],
        syn_small["x0"], syn_small["x1"], syn_small["bin_edges"], excl_sm, 6, mu_sm, dp_sm, den_sm,
    )
    assert len(est_sm.active_sites) == 0
    assert_array_equal(est_sm.pval, np.ones(30, dtype=np.float64))

    # MINOR-2: Out-of-bin flanking sites (pos < bin_edges[0] or pos >= bin_edges[-1]) are skipped cleanly!
    # Put a strong deletion across sites 5..54 (with intact sites 55..119 anchoring sample mean depth mu),
    # and restrict bin_edges to sites 10..49 so deleted flanking sites 5..9 & 50..54 sit outside the painted bin!
    ym_oob = np.ones((4, 120), dtype=np.float64)
    ym_oob[0, 5:55] = 0.0
    syn_oob = _synthetic_cross(604, n_samples=40, n_founders=4, n_sites=120, n_bins=1, mean_depth=12.0, yield_map=ym_oob)
    mu_o, dp_o, den_o = contig_depth_profile(syn_oob["counts"], np.zeros(40, dtype=np.bool_))
    pos_o = syn_oob["positions"]
    narrow_edges = np.array([pos_o[10], pos_o[50]], dtype=np.int64)
    est_o = estimate_component_yields(
        syn_oob["counts"], np.arange(120, dtype=np.int64), pos_o,
        syn_oob["x0"][:, :1], syn_oob["x1"][:, :1], narrow_edges, np.zeros(40, dtype=np.bool_), 4, mu_o, dp_o, den_o,
    )
    # Out-of-bin sites keep untouched defaults (f_stat == 0.0, pval == 1.0 by construction) and never activate!
    oob_idx = np.concatenate([np.arange(0, 10), np.arange(50, 120)])
    assert_array_equal(est_o.f_stat[oob_idx], np.zeros(len(oob_idx), dtype=np.float64))
    assert_array_equal(est_o.pval[oob_idx], np.ones(len(oob_idx), dtype=np.float64))
    assert np.all((est_o.active_sites >= 10) & (est_o.active_sites < 50))
    assert len(est_o.active_sites) >= 30

    # Core-count determinism: 1 thread vs 4 threads -> bit-identical EM (fixed 0..N-1 summation order)
    ym = np.ones((6, 120), dtype=np.float64)
    ym[0, 30:60] = 0.0
    syn = _synthetic_cross(602, n_samples=50, n_founders=6, n_sites=120, yield_map=ym)
    excl = np.zeros(50, dtype=np.bool_)
    sidx = np.arange(120, dtype=np.int64)
    with bounded_team(1):
        mu_a, dp_a, den_a = contig_depth_profile(syn["counts"], excl)
        est_a = estimate_component_yields(
            syn["counts"], sidx, syn["positions"], syn["x0"], syn["x1"], syn["bin_edges"], excl, 6, mu_a, dp_a, den_a
        )
    with bounded_team(4):
        mu_b, dp_b, den_b = contig_depth_profile(syn["counts"], excl)
        est_b = estimate_component_yields(
            syn["counts"], sidx, syn["positions"], syn["x0"], syn["x1"], syn["bin_edges"], excl, 6, mu_b, dp_b, den_b
        )
    # Core-count invariance: discrete active_sites exact; continuous EM outputs agree above float ULP/FMA/SIMD drift.
    assert_allclose(mu_a, mu_b, rtol=RTOL, atol=ATOL)
    assert_allclose(dp_a, dp_b, rtol=RTOL, atol=ATOL)
    assert_array_equal(est_a.active_sites, est_b.active_sites)
    assert_allclose(est_a.rho_loss, est_b.rho_loss, rtol=RTOL, atol=ATOL)
    assert_allclose(est_a.f_stat, est_b.f_stat, rtol=RTOL, atol=ATOL)

    # Graceful skip when counts is None or read_model is None in refit_chromosome
    ev_empty = SimpleNamespace(
        contig="c1",
        sample_ids=("a", "b"),
        positions=np.zeros(0, dtype=np.int64),
        likelihoods=np.zeros((2, 0, 3), dtype=np.float64),
        observed=np.zeros((2, 0), dtype=np.bool_),
        loo_frequencies=np.zeros((2, 0, 2), dtype=np.float64),
        founder_excluded=np.zeros(2, dtype=np.bool_),
        counts=None,
        n_sites=0,
        founder_view=lambda: ev_empty,
    )
    painting_empty = SimpleNamespace(
        contig="c1",
        sample_ids=("a", "b"),
        components=(),
        robustness_epsilon=0.01,
        allele_misread=0.0,
    )
    rf_none = refit_chromosome(painting_empty, ev_empty, RefitParameters(), read_model=None)
    assert rf_none.components == ()


def test_checkpoint_round_trip_legacy_decode_and_code_identity(tmp_path):
    """ComponentRefit round-trips with and without yield_sites/yield_rho, decodes legacy 4.37 payloads
    missing yield keys as None, rejects malformed yield shapes, binds contamination_identity, and covers
    science.refit.yield_loss + science.shared.yield_loss in code_dependency_identity & stage_kernel_modules."""
    names = ("s0", "s1")
    params = RefitParameters()
    base_up = dict(
        contig="c1", sample_ids=names, painting_identity="p", evidence_identity="e",
        payload_identity="pl", priors_identity="pr", miss_identity="m", contamination_identity="cA",
    )
    id_a = refit_records.derivation(params, **base_up)
    id_b = refit_records.derivation(params, **(base_up | {"contamination_identity": "cB"}))
    assert id_a != id_b

    y_sites = np.array([1, 4], dtype=np.int64)
    y_rho = np.array([[0.15, 0.40], [1.0, 1.0]], dtype=np.float64)
    comp_with = ComponentRefit(
        released=np.zeros((2, 6), dtype=np.int8),
        inference=np.zeros((2, 6), dtype=np.int8),
        changed_rows=np.zeros(0, dtype=np.int64),
        changed_sites=np.zeros(0, dtype=np.int64),
        gain_nats=np.zeros(0, dtype=np.float64),
        filled=np.zeros(0, dtype=np.bool_),
        yield_sites=y_sites,
        yield_rho=y_rho,
    )
    comp_none = ComponentRefit(
        released=np.ones((2, 3), dtype=np.int8),
        inference=np.ones((2, 3), dtype=np.int8),
        changed_rows=np.zeros(0, dtype=np.int64),
        changed_sites=np.zeros(0, dtype=np.int64),
        gain_nats=np.zeros(0, dtype=np.float64),
        filled=np.zeros(0, dtype=np.bool_),
    )
    rf = FounderRefit(contig="c1", sample_ids=names, components=(comp_with, comp_none), excluded_samples=())
    ck = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    refit_records.write(ck, id_a, rf, summary(rf))
    loaded = refit_records.load(ck, id_a)
    assert loaded is not None and len(loaded.components) == 2
    # Exact bit identity by construction: arrays stored to checkpoint and read back without arithmetic.
    assert_array_equal(loaded.components[0].yield_sites, y_sites)
    assert_array_equal(loaded.components[0].yield_rho, y_rho)
    assert loaded.components[1].yield_sites is None and loaded.components[1].yield_rho is None

    adapter = refit_records.Adapter()
    enc = adapter.encode(rf)
    legacy_comps = [
        {k: v for k, v in c.items() if k not in ("yield_sites", "yield_rho")}
        for c in enc["refit"]["components"]
    ]
    legacy_payload = {"schema": enc["schema"], "refit": {**enc["refit"], "components": legacy_comps}}
    decoded_legacy = adapter.decode(legacy_payload)
    assert all(c.yield_sites is None and c.yield_rho is None for c in decoded_legacy.components)

    bad_comp = {**enc["refit"]["components"][0], "yield_rho": np.ones((3, 2), dtype=np.float64)}
    with pytest.raises(InvariantError, match="yield_sites and yield_rho"):
        adapter.decode({"schema": enc["schema"], "refit": {**enc["refit"], "components": [bad_comp]}})

    cid = code_dependency_identity(("science.refit", "stages.refit.tasks", "stages.refit.records"))
    assert "haplotype_reconstruction.science.refit.yield_loss" in cid.modules
    assert "haplotype_reconstruction.science.shared.yield_loss" in cid.modules
    kmods = stage_kernel_modules(SimpleNamespace(key=TaskKey("refit", "contig", "c1")))
    assert "haplotype_reconstruction.science.refit.yield_loss" in kmods
    assert "haplotype_reconstruction.science.shared.yield_loss" in kmods


def test_yield_kernels_compile_only_declared_overloads():
    """Under install_signature_guard(), every @kernel in science.shared.yield_loss and
    science.refit.yield_loss compiles strictly a subset of its declared overloads on writable & frozen inputs."""
    install_signature_guard()
    ym = np.repeat(np.where(np.arange(4)[:, None] == 0, 0.1, 1.0), 40, axis=1)
    syn = _synthetic_cross(707, n_samples=16, n_founders=4, n_sites=40, yield_map=ym)
    counts = syn["counts"]
    excl = np.zeros(16, dtype=np.bool_)
    sidx = np.arange(40, dtype=np.int64)
    mu, sdp, den = contig_depth_profile(counts, excl)
    est = estimate_component_yields(counts, sidx, syn["positions"], syn["x0"], syn["x1"], syn["bin_edges"], excl, 4, mu, sdp, den)
    counts_ro = counts.copy()
    counts_ro.flags.writeable = False
    excl_ro = excl.copy()
    excl_ro.flags.writeable = False
    mu2, sdp2, den2 = contig_depth_profile(counts_ro, excl_ro)
    est2 = estimate_component_yields(counts_ro, sidx, syn["positions"], syn["x0"], syn["x1"], syn["bin_edges"], excl_ro, 4, mu2, sdp2, den2)
    assert_array_equal(est.active_sites, est2.active_sites)

    labels = np.stack([syn["x0"][:, syn["site_bin"]], syn["x1"][:, syn["site_bin"]]], axis=1).astype(np.int16)
    obs = counts.sum(axis=2) > 0
    explicit_sites = np.array([2, 5, 10], dtype=np.int64)
    explicit_rho = np.array([[0.1, 0.2, 0.05], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    refit_yield_loss(
        syn["alleles"], syn["alleles"], np.ones(40, dtype=np.bool_), labels, np.ones((16, 40)), obs,
        counts_ro, sidx, syn["laws"], explicit_sites, explicit_rho,
        syn["error"], syn["het"], 0.0, 0.01, 0.001, 2,
    )

    S = 5
    table = build_state_yield_table(
        np.array([2, 5], dtype=np.int64), np.array([[0.1, 0.2], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]),
        np.arange(10, dtype=np.int64), ((0,), (1,), (2,), (3,)), S,
    )
    assert table is not None
    X = np.zeros((16, 2, 2), dtype=np.int64)
    X[:, 1, :] = 1
    sbin = np.zeros(10, dtype=np.int64)
    alleles = np.zeros((S, 10), dtype=np.int8)
    alleles[1, :] = 1
    laws3 = np.full((16, 10, 3), 1.0 / 3.0)
    laws2 = np.ascontiguousarray(laws3[..., [0, 2]])
    gl32 = np.full((16, 10, 3), 1.0 / 3.0, dtype=np.float32)
    gl64 = gl32.astype(np.float64)
    counts_act_0 = np.ascontiguousarray(counts[0, table.active_cols], dtype=np.int32)
    for gl_arr in (gl32, gl64):
        E = np.zeros((S, 10))
        patch_allele_evidence_yield(E, X, sbin, alleles, gl_arr, counts[:, :10], laws2, excl, excl, table, syn["error"], syn["het"], 0.05, 0.01)
        out = np.zeros((4, 10))
        post = np.full((2, S, S), 1.0 / (S * S))
        fl = (np.zeros((S, 10)), np.full((2, 10), -1, dtype=np.int64), np.zeros((2, 10)))
        patch_site_posteriors_yield(out, post, sbin, alleles, gl_arr[0], laws3[0], 0.01, fl, 0.001, table.site_slot, table.state_rho, counts_act_0, 0.01, 0.5, 0.05)
    e0, e1 = np.zeros(10), np.zeros(10)
    sample_yield_carrier_terms(
        e0, e1, np.vstack([np.zeros(10, dtype=np.int64), np.ones(10, dtype=np.int64)]),
        alleles, counts_act_0, laws3[0], table.site_slot, table.state_rho, 0.01, 0.5, 0.05, 0.01,
    )
    shared_yl.library_allele_balance(0.01, 0.5)
    shared_yl.betabinom_log_pq(3, 5, 0.4, 0.6, 0.05, 20.0, -1.0)
    shared_yl.ordered_yield_gl_hoisted(5, 3, 0.01, 0.5, 0.5, 0.05, 20.0, -10.0, -12.0, -1.0, 0.2, 1.0, 0.0, 0.0)
    shared_yl.ordered_yield_mixed_logs(5, 3, 0.01, 0.5, 0.5, 0.05, 20.0, -10.0, -12.0, -1.0, 0.2, 1.0, 0.0, 0.0, 0.25, 0.25, 0.01, 0.001, 1.0)

    for kern in (
        refit_yl._sample_site_depths,
        refit_yl._laplace_site_stats,
        refit_yl._laplace_dp_from_counts,
        refit_yl._founder_yield_core,
        refit_yl._refit_yield_loss_kernel,
        shared_yl.library_allele_balance,
        shared_yl.betabinom_log_pq,
        shared_yl.ordered_yield_gl_hoisted,
        shared_yl.ordered_yield_mixed_logs,
        shared_yl._patch_allele_evidence_yield,
        shared_yl._sample_yield_carrier_terms,
        shared_yl._patch_site_posteriors_yield,
    ):
        declared = set(kern.kernel_declaration.overloads)
        compiled = {tuple(sig) for sig in kern.signatures}
        assert compiled, f"{kern.kernel_declaration.function} was not exercised"
        assert compiled <= declared, (kern.kernel_declaration.function, compiled - declared)


def _reference_graph_rank_and_iso_pairs(K: int, pairs: list[tuple[int, int]]):
    """Independent matrix-rank and BFS reference for unsigned incidence rank and unidentifiable bipartite components (size >= 2)."""
    active = sorted({v for a, c in pairs for v in (a, c)})
    if not active:
        return 0, np.zeros(K, dtype=np.bool_)
    idx_map = {v: i for i, v in enumerate(active)}
    X = np.zeros((len(pairs), len(active)), dtype=np.float64)
    adj: dict[int, set[int]] = {v: set() for v in active}
    self_loop: set[int] = set()
    for row, (a, c) in enumerate(pairs):
        if a == c:
            X[row, idx_map[a]] = 1.0
            self_loop.add(a)
        else:
            X[row, idx_map[a]] = 0.5
            X[row, idx_map[c]] = 0.5
            adj[a].add(c)
            adj[c].add(a)
    rank = int(np.linalg.matrix_rank(X))

    color: dict[int, int] = {}
    iso_pair = np.zeros(K, dtype=np.bool_)
    for v in active:
        if v in color:
            continue
        comp: list[int] = []
        is_bip = True
        color[v] = 0
        q = deque([v])
        while q:
            u = q.popleft()
            comp.append(u)
            if u in self_loop:
                is_bip = False
            for w in adj[u]:
                if w not in color:
                    color[w] = 1 - color[u]
                    q.append(w)
                elif color[w] == color[u]:
                    is_bip = False
        if is_bip and len(comp) >= 2:
            for u in comp:
                iso_pair[u] = True
    return rank, iso_pair


def test_c11_parity_dsu_rank_matches_matrix_rank_across_120_random_graphs():
    """C11: Parity-DSU rank df and iso_bip_pair match np.linalg.matrix_rank and BFS across 120+
    random and structured carrier graphs spanning K = 2..30."""
    rng = np.random.default_rng(44120)
    cases: list[tuple[int, list[tuple[int, int]]]] = [
        # Structured corner graphs: isolated size-2 pairs, K_{2,2}, odd cycles, self-loops, mixtures.
        (4, [(0, 1)] * 10 + [(2, 3)] * 10),
        (4, [(0, 2)] * 5 + [(0, 3)] * 5 + [(1, 2)] * 5 + [(1, 3)] * 5),
        (3, [(0, 1)] * 4 + [(1, 2)] * 4 + [(2, 0)] * 4),
        (5, [(0, 1)] * 4 + [(1, 2)] * 4 + [(2, 3)] * 4 + [(3, 4)] * 4 + [(4, 0)] * 4),
        (6, [(0, 1)] * 6 + [(2, 3)] * 6 + [(3, 4)] * 6 + [(4, 5)] * 6 + [(5, 2)] * 6),
        (6, [(0, 1)] * 6 + [(2, 2)] * 4 + [(2, 3)] * 4 + [(4, 5)] * 6),
        (2, [(0, 1)] * 12),
        (2, [(0, 0)] * 6 + [(1, 1)] * 6),
        (30, [(2 * i, 2 * i + 1) for i in range(15) for _ in range(4)]),
    ]
    # Add 120 random graphs spanning K = 2..30 (trees, bipartite, general, disconnected, uncarried founders).
    for t in range(120):
        K = int(rng.integers(2, 31))
        mode = t % 4
        n_edges = int(rng.integers(max(3, K), max(6, 3 * K + 10)))
        pairs: list[tuple[int, int]] = []
        if mode == 0:
            # Pure random bipartite graph over random active subset
            part = rng.integers(0, 2, size=K)
            left = np.flatnonzero(part == 0)
            right = np.flatnonzero(part == 1)
            if len(left) == 0 or len(right) == 0:
                left, right = np.array([0]), np.array([1])
            for _ in range(n_edges):
                a = int(rng.choice(left))
                c = int(rng.choice(right))
                pairs.append((a, c) if rng.random() < 0.5 else (c, a))
        elif mode == 1:
            # Sparse random graph (mix of trees, isolated pairs, cycles, uncarried vertices)
            active_k = int(rng.integers(2, K + 1))
            verts = rng.choice(K, size=active_k, replace=False)
            n_distinct = int(rng.integers(1, max(2, active_k + 2)))
            edge_pool = [(int(rng.choice(verts)), int(rng.choice(verts))) for _ in range(n_distinct)]
            for _ in range(n_edges):
                pairs.append(edge_pool[int(rng.integers(0, len(edge_pool)))])
        elif mode == 2:
            # Disjoint union of isolated pairs + small odd/even cycles
            v_perm = rng.permutation(K).tolist()
            pos = 0
            edge_pool = []
            while pos + 1 < K:
                sz = int(rng.choice([2, 3, 4]))
                if pos + sz > K:
                    sz = 2
                block = v_perm[pos : pos + sz]
                pos += sz
                if sz == 2:
                    edge_pool.append((block[0], block[1]))
                else:
                    for i in range(sz):
                        edge_pool.append((block[i], block[(i + 1) % sz]))
            for _ in range(n_edges):
                pairs.append(edge_pool[int(rng.integers(0, len(edge_pool)))])
        else:
            # Dense random graph including self-loops
            for _ in range(n_edges):
                pairs.append((int(rng.integers(0, K)), int(rng.integers(0, K))))
        cases.append((K, pairs))

    for K, pairs in cases:
        n_samples = len(pairs)
        x0 = np.array([[a] for a, _ in pairs], dtype=np.int64)
        x1 = np.array([[c] for _, c in pairs], dtype=np.int64)
        W_O = rng.integers(2, 18, size=(n_samples, 1)).astype(np.float64)
        mu = np.ones(n_samples, dtype=np.float64)
        W_C = np.array([10.0], dtype=np.float64)
        site_bin = np.array([0], dtype=np.int64)
        excluded = np.zeros(n_samples, dtype=np.bool_)

        _rho, _fs, df1, df2, _phi, _exp, iso = refit_yl._founder_yield_em(
            refit_yl._frozen(W_O, np.float64),
            refit_yl._frozen(mu, np.float64),
            refit_yl._frozen(W_C, np.float64),
            refit_yl._frozen(x0, np.int64),
            refit_yl._frozen(x1, np.int64),
            refit_yl._frozen(site_bin, np.int64),
            refit_yl._frozen(excluded, np.bool_),
            K,
            4,
            1.0,
        )
        expected_rank, expected_iso = _reference_graph_rank_and_iso_pairs(K, pairs)
        assert_array_equal(iso[:, 0], expected_iso)
        if expected_rank >= 2 and n_samples > expected_rank:
            assert int(df1[0]) == expected_rank - 1
            assert int(df2[0]) == n_samples - expected_rank
        else:
            assert int(df1[0]) == 0 and int(df2[0]) == 0


def test_c11_astra_isolated_pair_fixture_and_k22_paired_controls():
    """C11 / B-074: Astra's 80-sample (0,1)/(2,3) fixture yields exact df=(1, 78), p=1.3638e-4, and pins
    isolated size-2 bipartite pairs to rho_loss=1.0 (active_sites==[]); pure F1 K_{2,2} is also bipartite
    (gauge-unidentifiable) so iso_bip_pair == True and active_sites == []; an identifiable non-bipartite
    4-founder graph retains partial-loss detection (r0=0.15) and remains safe under 4x duplication ([1,4,1,1])."""
    # 1. Astra's 80-sample (0,1)/(2,3) fixture: 40 samples (0,1) depth 4, 40 samples (2,3) depth 6.
    N, K = 80, 4
    x0 = np.array([[0]] * 40 + [[2]] * 40, dtype=np.int64)
    x1 = np.array([[1]] * 40 + [[3]] * 40, dtype=np.int64)
    counts = np.zeros((N, 1, 2), dtype=np.int32)
    counts[:40, 0, :] = [2, 2]  # DP = 4
    counts[40:, 0, :] = [3, 3]  # DP = 6
    positions = np.array([1000], dtype=np.int64)
    bin_edges = np.array([1000, 1001], dtype=np.int64)
    excluded = np.zeros(N, dtype=np.bool_)
    mu = np.ones(N, dtype=np.float64)
    site_dp = np.array([40 * 4 + 40 * 6], dtype=np.int64)
    denom = float(N)

    W_O = np.array([[4.0]] * 40 + [[6.0]] * 40, dtype=np.float64)
    W_C = np.array([5.0], dtype=np.float64)
    _rho, f_stat, df1, df2, phi, _exp, iso = refit_yl._founder_yield_em(
        refit_yl._frozen(W_O, np.float64),
        refit_yl._frozen(mu, np.float64),
        refit_yl._frozen(W_C, np.float64),
        refit_yl._frozen(x0, np.int64),
        refit_yl._frozen(x1, np.int64),
        refit_yl._frozen(np.array([0], dtype=np.int64), np.int64),
        refit_yl._frozen(excluded, np.bool_),
        K,
        YIELD_EM_ITERS,
        YIELD_PRIOR_ALPHA,
    )
    assert int(df1[0]) == 1 and int(df2[0]) == 78
    assert_array_equal(iso[:, 0], np.ones(K, dtype=np.bool_))
    expected_dev = 2.0 * (40.0 * (4.0 * math.log(4.0 / 5.0) + 1.0) + 40.0 * (6.0 * math.log(6.0 / 5.0) - 1.0))
    expected_p = float(f_dist.sf(expected_dev, 1, 78))
    assert_allclose(f_stat[0], expected_dev, rtol=RTOL, atol=ATOL)
    assert_allclose(phi[0], 1.0, rtol=RTOL, atol=ATOL)

    est_astra = estimate_component_yields(
        counts, np.array([0], dtype=np.int64), positions, x0, x1, bin_edges, excluded, K, mu, site_dp, denom,
        windows_bp=(0,),
    )
    assert_allclose(est_astra.pval[0], expected_p, rtol=RTOL, atol=ATOL)
    assert abs(est_astra.pval[0] - 1.3638e-4) < 1e-7
    # Isolated size-2 bipartite pairs pin rho_loss to 1.0, so active_sites is empty!
    assert len(est_astra.active_sites) == 0
    assert est_astra.rho_loss.shape == (K, 0)

    # 2. Pure F1 K_{2,2} is bipartite (size 4 >= 2) and therefore gauge-unidentifiable: iso_bip_pair == True
    # and estimate_component_yields pins all founders to rho_loss == 1.0 (active_sites == []).
    rng = np.random.default_rng(44121)
    n_sites = 260
    pos_f1 = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    edges_f1 = np.array([pos_f1[0], pos_f1[-1] + 1], dtype=np.int64)
    pairs_f1 = [(0, 2)] * 20 + [(0, 3)] * 20 + [(1, 2)] * 20 + [(1, 3)] * 20
    x0_f1 = np.array([[a] for a, _ in pairs_f1], dtype=np.int64)
    x1_f1 = np.array([[c] for _, c in pairs_f1], dtype=np.int64)
    truth_f1 = rng.integers(0, 2, size=(4, n_sites), dtype=np.int8)
    truth_f1[0, :] = 1 - truth_f1[2, :]

    for rvec in ((0.15, 1.0, 1.0, 1.0), (1.0, 4.0, 1.0, 1.0)):
        ym = np.ones((4, n_sites), dtype=np.float64)
        for f_idx in range(4):
            ym[f_idx, 100:140] = rvec[f_idx]
        a0 = truth_f1[x0_f1[:, 0]]
        a1 = truth_f1[x1_f1[:, 0]]
        r0 = ym[x0_f1[:, 0]]
        r1 = ym[x1_f1[:, 0]]
        dp = rng.poisson(12.0 * 0.5 * (r0 + r1)).astype(np.int32)
        w_alt = np.where(a0 == a1, a0.astype(np.float64), np.where(a0 == 1, r0 / (r0 + r1), r1 / (r0 + r1)))
        alt = rng.binomial(dp, w_alt * 0.99 + 0.005).astype(np.int32)
        cnt_f1 = np.ascontiguousarray(np.stack([dp - alt, alt], axis=-1), dtype=np.int32)
        mu_f1, sdp_f1, den_f1 = contig_depth_profile(cnt_f1, excluded)

        idx_f1_ro = refit_yl._frozen(np.arange(n_sites, dtype=np.int64), np.int64)
        pos_f1_ro = refit_yl._frozen(pos_f1, np.int64)
        W_C_f1, kish_f1, _ = refit_yl._laplace_site_stats(
            idx_f1_ro, refit_yl._frozen(sdp_f1, np.int64), float(den_f1), pos_f1_ro, 150
        )
        W_O_f1 = refit_yl._laplace_dp_from_counts(
            refit_yl._frozen(cnt_f1, np.int32), idx_f1_ro, refit_yl._frozen(kish_f1, np.float64), pos_f1_ro, 150
        )
        _r, _fs, d1, d2, _ph, _ex, iso_f1 = refit_yl._founder_yield_em(
            refit_yl._frozen(W_O_f1, np.float64),
            refit_yl._frozen(mu_f1, np.float64),
            refit_yl._frozen(W_C_f1, np.float64),
            refit_yl._frozen(x0_f1, np.int64),
            refit_yl._frozen(x1_f1, np.int64),
            refit_yl._frozen(np.zeros(n_sites, dtype=np.int64), np.int64),
            refit_yl._frozen(excluded, np.bool_),
            4,
            YIELD_EM_ITERS,
            YIELD_PRIOR_ALPHA,
        )
        assert_array_equal(d1, np.full(n_sites, 2, dtype=np.int32))
        assert_array_equal(d2, np.full(n_sites, 77, dtype=np.int32))
        assert np.all(iso_f1)
        est_f1 = estimate_component_yields(
            cnt_f1, np.arange(n_sites, dtype=np.int64), pos_f1, x0_f1, x1_f1, edges_f1,
            excluded, 4, mu_f1, sdp_f1, den_f1,
        )
        assert len(est_f1.active_sites) == 0
        assert est_f1.rho_loss.shape == (4, 0)

    # 3. Identifiable non-bipartite 4-founder graph (adding edge (2, 3) closes odd cycles):
    # partial loss [0.15, 1, 1, 1] vs 4x duplication [1, 4, 1, 1].
    pairs_id = [(0, 2)] * 16 + [(0, 3)] * 16 + [(1, 2)] * 16 + [(1, 3)] * 16 + [(2, 3)] * 16
    x0_id = np.array([[a] for a, _ in pairs_id], dtype=np.int64)
    x1_id = np.array([[c] for _, c in pairs_id], dtype=np.int64)

    for label, rvec in (("partial_loss", (0.15, 1.0, 1.0, 1.0)), ("dup_4x", (1.0, 4.0, 1.0, 1.0))):
        ym = np.ones((4, n_sites), dtype=np.float64)
        for f_idx in range(4):
            ym[f_idx, 100:140] = rvec[f_idx]
        a0 = truth_f1[x0_id[:, 0]]
        a1 = truth_f1[x1_id[:, 0]]
        r0 = ym[x0_id[:, 0]]
        r1 = ym[x1_id[:, 0]]
        dp = rng.poisson(12.0 * 0.5 * (r0 + r1)).astype(np.int32)
        w_alt = np.where(a0 == a1, a0.astype(np.float64), np.where(a0 == 1, r0 / (r0 + r1), r1 / (r0 + r1)))
        alt = rng.binomial(dp, w_alt * 0.99 + 0.005).astype(np.int32)
        cnt_id = np.ascontiguousarray(np.stack([dp - alt, alt], axis=-1), dtype=np.int32)
        mu_id, sdp_id, den_id = contig_depth_profile(cnt_id, excluded)

        # Verify full rank df = (3, 76) and iso_bip_pair == False!
        idx_id_ro = refit_yl._frozen(np.arange(n_sites, dtype=np.int64), np.int64)
        pos_id_ro = refit_yl._frozen(pos_f1, np.int64)
        W_C_id, kish_id, _ = refit_yl._laplace_site_stats(
            idx_id_ro, refit_yl._frozen(sdp_id, np.int64), float(den_id), pos_id_ro, 150
        )
        W_O_id = refit_yl._laplace_dp_from_counts(
            refit_yl._frozen(cnt_id, np.int32), idx_id_ro, refit_yl._frozen(kish_id, np.float64), pos_id_ro, 150
        )
        _r, _fs, d1, d2, _ph, _ex, iso_id = refit_yl._founder_yield_em(
            refit_yl._frozen(W_O_id, np.float64),
            refit_yl._frozen(mu_id, np.float64),
            refit_yl._frozen(W_C_id, np.float64),
            refit_yl._frozen(x0_id, np.int64),
            refit_yl._frozen(x1_id, np.int64),
            refit_yl._frozen(np.zeros(n_sites, dtype=np.int64), np.int64),
            refit_yl._frozen(excluded, np.bool_),
            4,
            YIELD_EM_ITERS,
            YIELD_PRIOR_ALPHA,
        )
        assert_array_equal(d1, np.full(n_sites, 3, dtype=np.int32))
        assert_array_equal(d2, np.full(n_sites, 76, dtype=np.int32))
        assert not np.any(iso_id)

        est_id = estimate_component_yields(
            cnt_id, np.arange(n_sites, dtype=np.int64), pos_f1, x0_id, x1_id, edges_f1,
            excluded, 4, mu_id, sdp_id, den_id,
        )
        hits = (est_id.active_sites >= 105) & (est_id.active_sites < 135)
        region_rho = est_id.rho_loss[:, hits]
        if label == "partial_loss":
            assert int(np.count_nonzero(hits)) >= 25
        else:
            # A24-06 (4.45): the window-depth cap on the reference scale keeps intact founders at unit yield under a
            # 4x duplication, so the loss channel no longer flags the region (4.44 flagged it with depressed intact
            # founders); the duplication is reported by the copy-gain channel instead.
            assert est_id.gain_sites is not None and est_id.gain_rho is not None
            gain_hits = (est_id.gain_sites >= 105) & (est_id.gain_sites < 135)
            assert int(np.count_nonzero(gain_hits)) >= 25
            assert float(np.median(est_id.gain_rho[1, gain_hits])) >= 1.40
        # Intact founders 1..3 remain above YIELD_LOSS_THRESHOLD under both partial loss and 4x duplication.
        assert region_rho.size == 0 or float(np.median(region_rho[1:])) >= YIELD_LOSS_THRESHOLD

        labels_id = np.stack([np.repeat(x0_id, n_sites, axis=1), np.repeat(x1_id, n_sites, axis=1)], axis=1).astype(np.int16)
        act_cols = est_id.active_sites[hits]
        if label == "partial_loss":
            # Founder 0 is detected as depressed; wrong primary alleles on founder 0 are rescued/withheld.
            assert float(np.median(est_id.rho_loss[0, hits])) < YIELD_LOSS_THRESHOLD
            base_wrong = truth_f1.copy()
            base_wrong[0, 105:135] = 1 - truth_f1[0, 105:135]
            rel_pl, _ = refit_yield_loss(
                base_wrong, base_wrong, np.ones(n_sites, dtype=np.bool_), labels_id, np.ones((N, n_sites)), cnt_id.sum(2) > 0,
                cnt_id, np.arange(n_sites, dtype=np.int64), np.full((N, n_sites, 2), 0.25),
                est_id.active_sites, est_id.rho_loss, np.full(N, 0.005), np.full(N, 0.5),
                0.0, 0.01, 0.0, 2,
            )
            still_wrong = int(np.count_nonzero((rel_pl[0, act_cols] >= 0) & (rel_pl[0, act_cols] != truth_f1[0, act_cols])))
            assert still_wrong < len(act_cols) // 4
            assert_array_equal(rel_pl[1:, :], base_wrong[1:, :])
        else:
            # 4x duplication control: intact founder alleles suffer zero false flips on any founder!
            rel_dup, _ = refit_yield_loss(
                truth_f1, truth_f1, np.ones(n_sites, dtype=np.bool_), labels_id, np.ones((N, n_sites)), cnt_id.sum(2) > 0,
                cnt_id, np.arange(n_sites, dtype=np.int64), np.full((N, n_sites, 2), 0.25),
                est_id.active_sites, est_id.rho_loss, np.full(N, 0.005), np.full(N, 0.5),
                0.0, 0.01, 0.0, 2,
            )
            wrong_dup = int(np.count_nonzero((rel_dup[:, act_cols] >= 0) & (rel_dup[:, act_cols] != truth_f1[:, act_cols])))
            assert wrong_dup == 0
            assert_array_equal(rel_dup[1:, :], truth_f1[1:, :])


def test_c11_swap_founder_permutation_and_sample_reordering_invariance():
    """C11: Parity-DSU df, iso_bip_pair, and isolated-pair pinning are invariant under 0/1 swap,
    founder permutation, and sample reordering on a mixed isolated-pair + odd-cycle graph."""
    rng = np.random.default_rng(44122)
    K, n_sites = 5, 240
    # Founders (0, 1) form an isolated bipartite pair; founders (2, 3, 4) form an odd-cycle triangle with founder 2 deleted.
    pairs = [(0, 1)] * 16 + [(2, 3)] * 16 + [(3, 4)] * 16 + [(4, 2)] * 16
    N = len(pairs)
    x0 = np.array([[a] for a, _ in pairs], dtype=np.int64)
    x1 = np.array([[c] for _, c in pairs], dtype=np.int64)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    bin_edges = np.array([positions[0], positions[-1] + 1], dtype=np.int64)
    excluded = np.zeros(N, dtype=np.bool_)
    sidx = np.arange(n_sites, dtype=np.int64)

    ym = np.ones((K, n_sites), dtype=np.float64)
    ym[0, 80:160] = 0.2  # inside isolated pair (0,1) -> MUST stay pinned to 1.0!
    ym[2, 80:160] = 0.05  # inside non-bipartite triangle (2,3,4) -> MUST be detected!
    dp = rng.poisson(12.0 * 0.5 * (ym[x0[:, 0]] + ym[x1[:, 0]])).astype(np.int32)
    alt = rng.binomial(dp, 0.4).astype(np.int32)
    counts = np.ascontiguousarray(np.stack([dp - alt, alt], axis=-1), dtype=np.int32)

    mu, sdp, den = contig_depth_profile(counts, excluded)
    est = estimate_component_yields(counts, sidx, positions, x0, x1, bin_edges, excluded, K, mu, sdp, den)
    interior = (est.active_sites >= 105) & (est.active_sites < 135)
    assert int(np.count_nonzero(interior)) >= 25
    # Exact 1.0 by construction: isolated bipartite pair (0, 1) is pinned to 1.0 everywhere.
    assert_array_equal(est.rho_loss[0], np.ones(len(est.active_sites)))
    assert_array_equal(est.rho_loss[1], np.ones(len(est.active_sites)))
    # Non-bipartite triangle founder 2 is clearly depressed (<< YIELD_LOSS_THRESHOLD) while intact 3, 4 stay > 0.85.
    assert float(np.median(est.rho_loss[2, interior])) < 0.45
    assert float(np.median(est.rho_loss[3:, interior])) > 0.85

    # 1. Exact bit identity under 0/1 REF/ALT swap.
    mu_s, sdp_s, den_s = contig_depth_profile(counts[..., ::-1].copy(), excluded)
    est_s = estimate_component_yields(counts[..., ::-1].copy(), sidx, positions, x0, x1, bin_edges, excluded, K, mu_s, sdp_s, den_s)
    assert_array_equal(est_s.active_sites, est.active_sites)
    assert_array_equal(est_s.rho_loss, est.rho_loss)
    assert_array_equal(est_s.pval, est.pval)
    assert_array_equal(est_s.f_stat, est.f_stat)

    # 2. Founder permutation invariance.
    f_perm = np.array([3, 0, 4, 2, 1], dtype=np.int64)
    f_inv = np.argsort(f_perm)
    est_fp = estimate_component_yields(
        counts, sidx, positions, f_inv[x0], f_inv[x1], bin_edges, excluded, K, mu, sdp, den
    )
    assert_array_equal(est_fp.active_sites, est.active_sites)
    assert_allclose(est_fp.rho_loss[f_inv], est.rho_loss, rtol=RTOL, atol=ATOL)
    assert_allclose(est_fp.pval, est.pval, rtol=RTOL, atol=ATOL)
    assert_allclose(est_fp.f_stat, est.f_stat, rtol=RTOL, atol=ATOL)

    # 3. Sample reordering invariance.
    s_perm = rng.permutation(N)
    mu_sp, sdp_sp, den_sp = contig_depth_profile(counts[s_perm], excluded[s_perm])
    est_sp = estimate_component_yields(
        counts[s_perm], sidx, positions, x0[s_perm], x1[s_perm], bin_edges, excluded[s_perm], K, mu_sp, sdp_sp, den_sp
    )
    assert_array_equal(est_sp.active_sites, est.active_sites)
    assert_allclose(est_sp.rho_loss, est.rho_loss, rtol=RTOL, atol=ATOL)
    assert_allclose(est_sp.pval, est.pval, rtol=RTOL, atol=ATOL)
    assert_allclose(est_sp.f_stat, est.f_stat, rtol=RTOL, atol=ATOL)


def test_c11_inactive_founder_cannot_bridge_active_bipartite_pairs():
    """C11 regression: ultra-low-exposure samples (1e-12 < e <= 1e-9) touching an inactive founder
    (H[f] <= 1e-9) must never bridge two active isolated size-2 bipartite pairs in the Parity-DSU."""
    K = 5
    # 40 samples (0,1) depth 4, 40 samples (2,3) depth 6, plus 2 tiny-exposure bridge samples (0,4) and (2,4)
    # whose founder 4 accumulates H[4] = 1e-10 <= 1e-9 (inactive in EM!).
    x0 = np.array([[0]] * 40 + [[2]] * 40 + [[0], [2]], dtype=np.int64)
    x1 = np.array([[1]] * 40 + [[3]] * 40 + [[4], [4]], dtype=np.int64)
    N = len(x0)
    mu = np.ones(N, dtype=np.float64)
    mu[80:] = 2e-11  # e = mu * W_C = 1e-10 in (1e-12, 1e-9], so H[4] = 2 * 0.5 * 1e-10 = 1e-10 <= 1e-9
    W_O = np.array([[4.0]] * 40 + [[6.0]] * 40 + [[0.0], [0.0]], dtype=np.float64)
    W_C = np.array([5.0], dtype=np.float64)
    excluded = np.zeros(N, dtype=np.bool_)

    _rho, _fs, df1, df2, _phi, exp_hap, iso = refit_yl._founder_yield_em(
        refit_yl._frozen(W_O, np.float64),
        refit_yl._frozen(mu, np.float64),
        refit_yl._frozen(W_C, np.float64),
        refit_yl._frozen(x0, np.int64),
        refit_yl._frozen(x1, np.int64),
        refit_yl._frozen(np.array([0], dtype=np.int64), np.int64),
        refit_yl._frozen(excluded, np.bool_),
        K,
        YIELD_EM_ITERS,
        YIELD_PRIOR_ALPHA,
    )
    assert exp_hap[4, 0] <= 1e-9 and np.all(exp_hap[:4, 0] > 1e-9)
    # Inactive founder 4 must NOT merge {0,1} and {2,3}: rank stays 2 (df1=1, df2=82-2=80) and iso stays True!
    assert int(df1[0]) == 1
    assert int(df2[0]) == N - 2
    assert_array_equal(iso[:, 0], [True, True, True, True, False])

    # End-to-end estimate_component_yields still pins both isolated pairs to rho_loss == 1.0 (active_sites == []).
    counts = np.zeros((N, 1, 2), dtype=np.int32)
    counts[:40, 0, :] = [2, 2]
    counts[40:80, 0, :] = [3, 3]
    site_dp = np.array([40 * 4 + 40 * 6], dtype=np.int64)
    denom = float(mu.sum())
    est = estimate_component_yields(
        counts, np.array([0], dtype=np.int64), np.array([1000], dtype=np.int64),
        x0, x1, np.array([1000, 1001], dtype=np.int64), excluded, K, mu, site_dp, denom, windows_bp=(0,),
    )
    assert len(est.active_sites) == 0
    expected_dev = 2.0 * (40.0 * (4.0 * math.log(4.0 / 5.0) + 1.0) + 40.0 * (6.0 * math.log(6.0 / 5.0) - 1.0))
    assert_allclose(est.pval[0], float(f_dist.sf(expected_dev, 1, N - 2)), rtol=RTOL, atol=ATOL)


def test_c14b_all_five_move_regimes_provenance_and_summary(monkeypatch):
    """C14b: refit_chromosome and summary accurately track all 5 move regimes (PRIMARY, YIELD_ONLY,
    PRIMARY_OVERRIDDEN_BY_YIELD, yield_reversed, withheld/unchanged) with NaN yield gains and
    primary-only median_changed_gain_nats."""
    assert MOVE_SOURCE_NAMES == ("primary", "yield_only", "primary_overridden_by_yield", "artefact_withheld")
    for member in RefitMoveSource:
        assert MOVE_SOURCE_NAMES[int(member)] == member.name.lower()

    N, K, L = 8, 2, 6
    positions = np.arange(1, L + 1, dtype=np.int64) * 100
    bin_edges = np.array([positions[0], positions[-1] + 1], dtype=np.int64)
    base_rel = np.array([[0, 0, 0, 0, 0, 1], [1, 1, 1, 1, 1, 0]], dtype=np.int8)
    counts = np.full((N, L, 2), 6, dtype=np.int32)
    gl = np.full((N, L, 3), 1.0 / 3.0, dtype=np.float32)
    observed = np.ones((N, L), dtype=np.bool_)
    excluded = np.zeros(N, dtype=np.bool_)
    laws = np.full((N, L, 2), 0.25, dtype=np.float64)
    paths = np.zeros((N, 2, 1), dtype=np.int64)
    paths[:, 1, 0] = 1
    pair_states = np.zeros((N, 1, 1, 2), dtype=np.uint8)
    pair_states[:, 0, 0, 1] = 1
    pair_masses = np.ones((N, 1, 1), dtype=np.float32)

    @dataclass(frozen=True)
    class _Panel:
        released: np.ndarray
        inference: np.ndarray
        positions: np.ndarray
        kept: np.ndarray

        def site_indices(self) -> np.ndarray:
            return np.arange(L, dtype=np.int64)

    panel = _Panel(released=base_rel.copy(), inference=base_rel.copy(), positions=positions,
                   kept=np.ones(L, dtype=np.bool_))
    comp = SimpleNamespace(
        panel=panel,
        labels=paths,
        paths=paths,
        states=SimpleNamespace(
            n_states=K + 1, classes=((0,), (1,)), anchored=np.ones(K, dtype=np.bool_),
            positions=positions, site_indices=np.arange(L, dtype=np.int64),
        ),
        bins=SimpleNamespace(n_bins=1, edges=bin_edges, starts=np.array([0]), window_index=np.array([0])),
        eligible=np.ones(N, dtype=np.bool_),
        pair_states=pair_states,
        pair_masses=pair_masses,
        genotype_laws=None,
        transitions=SimpleNamespace(site_correlation=0.0),
    )
    sample_ids = tuple(f"s{i}" for i in range(N))
    painting = SimpleNamespace(
        contig="chrT", sample_ids=sample_ids, components=(comp,), robustness_epsilon=0.01, allele_misread=0.0,
        parameters=SimpleNamespace(read_classes=2, emission_log_floor=1e-12),
    )
    ev = SimpleNamespace(
        contig="chrT", sample_ids=sample_ids, positions=positions, likelihoods=gl, observed=observed,
        loo_frequencies=laws, founder_excluded=excluded, counts=counts, n_sites=L, founder_view=lambda: ev,
        founder_weights=1.0 - excluded,
    )
    read_model = SimpleNamespace(
        error_and_heterozygote=lambda: (np.full(N, 0.005), np.full(N, 0.5)),
        heterozygote_inverse_concentration=0.0,
    )
    priors = AcceptancePriors(
        classes=(-1, 0, 0, 1, 1, 1, 1),
        cells=np.full(7, 100, dtype=np.int64),
        positive=np.full(7, 5, dtype=np.int64),
        coefficient=np.array([np.nan, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]),
        penalty=np.array([np.inf, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]),
        bound=np.zeros(7, dtype=np.bool_),
        floor=0.01,
    )

    def _fake_refit_alleles(*args, **kwargs):
        # Regimes on row 0:
        # site 0: PRIMARY (0 -> 1, gain=12.5)
        # site 1: YIELD_ONLY (stays 0 in primary, gain=0.0; FR10 changes 0 -> -1)
        # site 2: PRIMARY_OVERRIDDEN_BY_YIELD (0 -> 1, gain=9.0; FR10 changes 1 -> -1)
        # site 3: yield_reversed (0 -> 1, gain=8.0; FR10 flips back 1 -> 0 == panel.released)
        # site 4: withheld_unidentified / unchanged (cell_class=0 -> published=-1, refit_calls=0, FR10 keeps -1)
        # site 5: PRIMARY (1 -> 0, gain=16.5)
        calls = base_rel.copy()
        calls[0, 0] = 1
        calls[0, 2] = 1
        calls[0, 3] = 1
        calls[0, 5] = 0
        gains = np.zeros((K, L), dtype=np.float64)
        gains[0, 0] = 12.5
        gains[0, 2] = 9.0
        gains[0, 3] = 8.0
        gains[0, 5] = 16.5
        guard = np.array([False, True, False, False, False, False], dtype=np.bool_)
        cclass = np.full((K, L), 2, dtype=np.int8)
        cclass[0, 4] = 0  # single-carrier -> withheld by withhold_unidentified
        residual = np.zeros((3, L), dtype=np.int64)
        return calls, gains, guard, cclass, residual

    def _fake_estimate_yields(*args, **kwargs):
        return refit_yl.ComponentYieldEstimate(
            active_sites=np.array([1, 2, 3, 4], dtype=np.int64),
            rho_loss=np.array([[0.2, 0.2, 0.2, 0.2], [1.0, 1.0, 1.0, 1.0]], dtype=np.float64),
            pval=np.ones(L, dtype=np.float64),
            phi=np.ones(L, dtype=np.float64),
            f_stat=np.zeros(L, dtype=np.float64),
        )

    def _fake_refit_yield_loss(published, inference, *args, **kwargs):
        new_pub = published.copy()
        new_inf = inference.copy()
        new_pub[0, 1] = -1  # YIELD_ONLY (0 -> -1)
        new_pub[0, 2] = -1  # PRIMARY_OVERRIDDEN_BY_YIELD (1 -> -1)
        new_pub[0, 3] = 0   # yield_reversed (1 -> 0 == input panel.released)
        # site 4 stays -1 (withheld_unidentified, unchanged by FR10)
        new_inf[0, 1:4] = new_pub[0, 1:4]
        return new_pub, new_inf

    monkeypatch.setattr(refit_run, "refit_alleles", _fake_refit_alleles)
    monkeypatch.setattr(refit_run, "estimate_component_yields", _fake_estimate_yields)
    monkeypatch.setattr(refit_run, "refit_yield_loss", _fake_refit_yield_loss)

    def _no_artefacts(released, panel_kept, *args, **kwargs):
        # The provenance regimes are FR10's; the M-B16 artefact withholding is exercised in test_artefact_withholding.
        rel = np.asarray(released, dtype=np.int8)
        return rel, np.where(np.asarray(panel_kept)[None, :], rel, -1).astype(np.int8), np.zeros(rel.shape, bool)

    monkeypatch.setattr(refit_run, "withhold_artefact_alleles", _no_artefacts)

    rf = refit_chromosome(painting, ev, RefitParameters(), priors=priors, read_model=read_model)
    assert rf.schema == 7
    assert rf.guard_sites == 1
    (c0,) = rf.components
    assert_array_equal(c0.changed_rows, [0, 0, 0, 0])
    assert_array_equal(c0.changed_sites, [0, 1, 2, 5])
    assert c0.move_source is not None and c0.move_source.dtype == np.uint8
    assert_array_equal(
        c0.move_source,
        [
            int(RefitMoveSource.PRIMARY),
            int(RefitMoveSource.YIELD_ONLY),
            int(RefitMoveSource.PRIMARY_OVERRIDDEN_BY_YIELD),
            int(RefitMoveSource.PRIMARY),
        ],
    )
    assert_allclose(c0.gain_nats[[0, 3]], [12.5, 16.5], rtol=RTOL, atol=ATOL)
    assert np.isnan(c0.gain_nats[1]) and np.isnan(c0.gain_nats[2])
    assert c0.yield_reversed_alleles == 1
    assert c0.released[0, 4] == -1  # withheld_unidentified preserved

    s = summary(rf)
    assert s.changed_alleles == 4
    assert s.yield_changed_alleles == 2
    assert s.yield_reversed_alleles == 1
    assert s.guard_sites == 1
    assert s.median_changed_gain_nats is not None
    assert_allclose(s.median_changed_gain_nats, 14.5, rtol=RTOL, atol=ATOL)

    # Yield-only contig (zero primary moves): median_changed_gain_nats must be None (never NaN or 0.0)!
    comp_yo = ComponentRefit(
        released=np.array([[-1, 1]], dtype=np.int8),
        inference=np.array([[-1, 1]], dtype=np.int8),
        changed_rows=np.array([0], dtype=np.int64),
        changed_sites=np.array([0], dtype=np.int64),
        gain_nats=np.array([np.nan], dtype=np.float64),
        filled=np.array([False]),
        move_source=np.array([int(RefitMoveSource.YIELD_ONLY)], dtype=np.uint8),
        yield_reversed_alleles=2,
    )
    s_yo = summary(FounderRefit(contig="chrYO", sample_ids=sample_ids, components=(comp_yo,), excluded_samples=()))
    assert s_yo.changed_alleles == 1
    assert s_yo.yield_changed_alleles == 1
    assert s_yo.yield_reversed_alleles == 2
    assert s_yo.median_changed_gain_nats is None


def test_c14b_schema_7_round_trip_schema_6_rejection_and_validation_errors(tmp_path):
    """C14b: SCHEMA=7 and FounderRefit.schema=7 round-trip move_source/NaN gains/yield_reversed_alleles,
    normalize legacy 4.42 inner schema=2, reject schema=6/schema=1 and malformed payloads, and keep legacy component key normalization."""
    assert refit_records.SCHEMA == 7
    assert FounderRefit.schema == 7

    names = ("s0", "s1")
    identity = refit_records.derivation(
        RefitParameters(),
        contig="c1", sample_ids=names, painting_identity="p", evidence_identity="e",
        payload_identity="pl", priors_identity="pr", miss_identity="m",
    )
    comp = ComponentRefit(
        released=np.array([[1, -1, -1, 0], [0, 1, 0, 1]], dtype=np.int8),
        inference=np.array([[1, -1, -1, 0], [0, 1, 0, 1]], dtype=np.int8),
        changed_rows=np.array([0, 0, 0], dtype=np.int64),
        changed_sites=np.array([0, 1, 2], dtype=np.int64),
        gain_nats=np.array([11.0, np.nan, np.nan], dtype=np.float64),
        filled=np.array([False, False, False]),
        yield_sites=np.array([1, 2], dtype=np.int64),
        yield_rho=np.array([[0.15, 0.25], [1.0, 1.0]], dtype=np.float64),
        move_source=np.array(
            [
                int(RefitMoveSource.PRIMARY),
                int(RefitMoveSource.YIELD_ONLY),
                int(RefitMoveSource.PRIMARY_OVERRIDDEN_BY_YIELD),
            ],
            dtype=np.uint8,
        ),
        yield_reversed_alleles=3,
    )
    rf = FounderRefit(contig="c1", sample_ids=names, components=(comp,), excluded_samples=(), guard_sites=2)
    rf_sum = summary(rf)
    ck = CheckpointFile(tmp_path / "c1_v7.ckpt", kind="contig", name="c1")
    refit_records.write(ck, identity, rf, rf_sum)

    loaded = refit_records.load(ck, identity)
    assert loaded is not None and loaded.schema == 7
    (lc,) = loaded.components
    assert lc.move_source is not None
    # Exact bit identity by construction: checkpoint write/read without arithmetic.
    assert_array_equal(lc.move_source, comp.move_source)
    assert lc.gain_nats[0] == 11.0
    assert np.isnan(lc.gain_nats[1]) and np.isnan(lc.gain_nats[2])
    assert lc.yield_reversed_alleles == 3

    # Summary record round-trip via Reader.
    sum_reader = refit_records.Reader(identity, "summary", key=refit_records.SUMMARY)
    raw_sum = resume_record(ck, refit_records.SUMMARY, identity)
    assert raw_sum is not None
    dec_sum = sum_reader.decode(raw_sum.payload)
    assert dec_sum == rf_sum
    assert dec_sum.yield_changed_alleles == 2
    assert dec_sum.yield_reversed_alleles == 3
    assert dec_sum.median_changed_gain_nats == 11.0

    adapter = refit_records.Adapter()
    enc = adapter.encode(rf)
    assert enc["schema"] == 7 and enc["refit"]["schema"] == 7

    # Retired 4.42.0 inner schema=2 shim is removed (A24-20): both int 2 and float 2.0 are rejected.
    with pytest.raises(InputError, match="schema"):
        adapter.decode({"schema": 7, "refit": {**enc["refit"], "schema": 2}})
    with pytest.raises(InputError, match="schema"):
        adapter.decode({"schema": 7, "refit": {**enc["refit"], "schema": 2.0}})

    # 1. Reject schema=6 envelope and FounderRefit schema=1.
    with pytest.raises(InputError, match="schema 6"):
        adapter.decode({**enc, "schema": 6})
    with pytest.raises(InputError, match="schema 1"):
        adapter.decode({"schema": 7, "refit": {**enc["refit"], "schema": 1}})

    # 2. Legacy component normalization defaults when move_source / yield_reversed_alleles are absent.
    stripped = {
        k: v
        for k, v in enc["refit"]["components"][0].items()
        if k not in ("yield_sites", "yield_rho", "move_source", "yield_reversed_alleles")
    }
    dec_norm = adapter.decode({"schema": 7, "refit": {**enc["refit"], "components": [stripped]}})
    assert dec_norm.components[0].move_source is None
    assert dec_norm.components[0].yield_reversed_alleles == 0

    # 3. Validation errors: move_source wrong length, wrong ndim, wrong dtype, out-of-range code, negative yield_reversed.
    base_c = enc["refit"]["components"][0]
    with pytest.raises(InvariantError, match="move_source"):
        adapter.decode({"schema": 7, "refit": {**enc["refit"], "components": [{**base_c, "move_source": np.zeros(2, dtype=np.uint8)}]}})
    with pytest.raises(InvariantError, match="move_source"):
        adapter.decode({"schema": 7, "refit": {**enc["refit"], "components": [{**base_c, "move_source": np.zeros((3, 1), dtype=np.uint8)}]}})
    with pytest.raises(InvariantError, match="move_source"):
        adapter.decode({"schema": 7, "refit": {**enc["refit"], "components": [{**base_c, "move_source": np.zeros(3, dtype=np.int64)}]}})
    with pytest.raises(InvariantError, match="invalid code"):
        adapter.decode({"schema": 7, "refit": {**enc["refit"], "components": [{**base_c, "move_source": np.array([0, 1, len(MOVE_SOURCE_NAMES)], dtype=np.uint8)}]}})
    with pytest.raises(InvariantError, match="yield_reversed_alleles"):
        adapter.decode({"schema": 7, "refit": {**enc["refit"], "components": [{**base_c, "yield_reversed_alleles": -1}]}})


def test_a24_01_asymmetric_depressed_pair_converges():
    """A24-01: asymmetric identifiable depressed pair (rho=[0.25, 0.60, 1.0], 8 (0,1) carriers with 6R/14A, start
    [0,0,0]) converges cleanly to [0, 1, 0] instead of 2-cycling, and is equivariant under 0/1 swap and 0<->1 swap."""
    K, N = 3, 8
    base = np.array([[0], [0], [0]], dtype=np.int8)
    labels = np.zeros((N, 2, 1), dtype=np.int16)
    labels[:, 0, 0] = 0
    labels[:, 1, 0] = 1
    pm = np.ones((N, 1), dtype=np.float64)
    obs = np.ones((N, 1), dtype=np.bool_)
    counts = np.tile(np.array([6, 14], dtype=np.int32), (N, 1, 1))
    laws = np.full((N, 1, 2), 0.25, dtype=np.float64)
    rho = np.array([[0.25], [0.60], [1.0]], dtype=np.float64)
    err = np.full(N, 0.005)
    het = np.full(N, 0.5)

    rel, inf = refit_yield_loss(
        base, base, KEPT1, labels, pm, obs, counts, np.array([0], dtype=np.int64), laws,
        np.array([0], dtype=np.int64), rho, err, het, 0.0, 0.005, 0.0, 2,
    )
    assert_array_equal(rel[:, 0], [0, 1, 0])
    assert_array_equal(inf[:, 0], [0, 1, 0])

    # 0/1 REF/ALT swap equivariance -> [1, 0, 1]
    base_sw = (1 - base).astype(np.int8)
    rel_sw, _ = refit_yield_loss(
        base_sw, base_sw, KEPT1, labels, pm, obs, counts[..., ::-1].copy(), np.array([0], dtype=np.int64),
        laws[..., ::-1].copy(), np.array([0], dtype=np.int64), rho, err, 1.0 - het, 0.0, 0.005, 0.0, 2,
    )
    assert_array_equal(rel_sw[:, 0], [1, 0, 1])

    # Row-swap 0 <-> 1 equivariance -> [1, 0, 0]
    perm = np.array([1, 0, 2], dtype=np.int64)
    labels_p = labels.copy()
    labels_p[:, 0, 0] = 1
    labels_p[:, 1, 0] = 0
    rel_p, _ = refit_yield_loss(
        base[perm], base[perm], KEPT1, labels_p, pm, obs, counts, np.array([0], dtype=np.int64), laws,
        np.array([0], dtype=np.int64), rho[perm], err, het, 0.0, 0.005, 0.0, 2,
    )
    assert_array_equal(rel_p[:, 0], [1, 0, 0])


def test_a24_01_symmetric_depressed_pair_withholds():
    """A24-01: symmetric unidentifiable depressed pair (rho=[0.40, 0.40, 1.0], 8 (0,1) carriers with 10R/10A, start
    [0,0,0]) withholds both depressed rows [-1, -1, 0] rather than releasing a false homozygote."""
    N = 8
    base = np.array([[0], [0], [0]], dtype=np.int8)
    labels = np.zeros((N, 2, 1), dtype=np.int16)
    labels[:, 0, 0] = 0
    labels[:, 1, 0] = 1
    pm = np.ones((N, 1), dtype=np.float64)
    obs = np.ones((N, 1), dtype=np.bool_)
    counts = np.tile(np.array([10, 10], dtype=np.int32), (N, 1, 1))
    laws = np.full((N, 1, 2), 0.25, dtype=np.float64)
    rho = np.array([[0.40], [0.40], [1.0]], dtype=np.float64)
    err = np.full(N, 0.005)
    het = np.full(N, 0.5)

    rel, inf = refit_yield_loss(
        base, base, KEPT1, labels, pm, obs, counts, np.array([0], dtype=np.int64), laws,
        np.array([0], dtype=np.int64), rho, err, het, 0.0, 0.005, 0.0, 2,
    )
    assert_array_equal(rel[:, 0], [-1, -1, 0])
    assert_array_equal(inf[:, 0], [-1, -1, 0])


def test_a24_05_zero_carrier_depressed_preserved():
    """A24-05 + A24-11: depressed founder with 0 observed focal carriers (either uncarried or excluded via bool mask)
    preserves upstream released and inference calls instead of wiping to -1."""
    N = 6
    base = np.array([[1], [0]], dtype=np.int8)
    labels = np.ones((N, 2, 1), dtype=np.int16)  # all samples carry (1, 1), 0 carriers of depressed row 0
    pm = np.ones((N, 1), dtype=np.float64)
    obs = np.ones((N, 1), dtype=np.bool_)
    counts = np.tile(np.array([12, 0], dtype=np.int32), (N, 1, 1))
    laws = np.full((N, 1, 2), 0.25, dtype=np.float64)
    rho = np.array([[0.20], [1.0]], dtype=np.float64)
    err = np.full(N, 0.005)
    het = np.full(N, 0.5)

    rel, inf = refit_yield_loss(
        base, base, KEPT1, labels, pm, obs, counts, np.array([0], dtype=np.int64), laws,
        np.array([0], dtype=np.int64), rho, err, het, 0.0, 0.005, 0.0, 2,
    )
    assert_array_equal(rel[:, 0], [1, 0])
    assert_array_equal(inf[:, 0], [1, 0])

    # Also when row 0's sole carrier is masked by a boolean excluded_rows mask (A24-11).
    labels2 = labels.copy()
    labels2[0, 0, 0] = 0
    excl_bool = np.array([True, False, False, False, False, False], dtype=np.bool_)
    rel2, inf2 = refit_yield_loss(
        base, base, KEPT1, labels2, pm, obs, counts, np.array([0], dtype=np.int64), laws,
        np.array([0], dtype=np.int64), rho, err, het, 0.0, 0.005, 0.0, 2,
        excluded_rows=excl_bool,
    )
    assert_array_equal(rel2[:, 0], [1, 0])
    assert_array_equal(inf2[:, 0], [1, 0])


def test_a24_06_duplication_does_not_trigger_false_deletion():
    """A24-06: window-depth anchored ref_scale prevents false deletion calls on intact founders at small K
    (K=2 [2.0, 1.0], K=3 [3.0, 1.0, 1.0]) and high-frequency collapsed paralogs (K=6 [1.0, 1.6x5]) while preserving
    true deletion detection (K=6 [0.0, 1.0x5]) and capturing copy gains in gain_sites/gain_rho."""
    # Realistic locus fraction (~8% of contig) so contig-wide sample mean depth mu[n] reflects baseline diploid depth.
    n_sites = 600
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    bin_edges = np.array([positions[0], positions[-1] + 1], dtype=np.int64)
    site_indices = np.arange(n_sites, dtype=np.int64)
    reg = slice(250, 300)

    def _run_regime(seed: int, K: int, true_rho: list[float]):
        rng = np.random.default_rng(seed)
        # Balanced homozygote + heterozygote panel across all K founders
        pairs = [(f, f) for f in range(K) for _ in range(4)]
        pairs += [(a, b) for a in range(K) for b in range(a + 1, K) for _ in range(2)]
        N = len(pairs)
        x0 = np.array([[p[0]] for p in pairs], dtype=np.int64)
        x1 = np.array([[p[1]] for p in pairs], dtype=np.int64)
        ymap = np.ones((K, n_sites), dtype=np.float64)
        for f, rv in enumerate(true_rho):
            ymap[f, reg] = rv
        r0 = ymap[x0[:, 0]]
        r1 = ymap[x1[:, 0]]
        dp = rng.poisson(16.0 * 0.5 * (r0 + r1)).astype(np.int32)
        counts = np.ascontiguousarray(np.stack([dp, np.zeros_like(dp)], axis=-1), dtype=np.int32)
        excl = np.zeros(N, dtype=np.bool_)
        mu, site_dp, denom = contig_depth_profile(counts, excl)
        return estimate_component_yields(
            counts, site_indices, positions, x0, x1, bin_edges, excl, K, mu, site_dp, denom,
        )

    # 1. Duplication regimes: intact founders stay >= 0.85 in rho_loss (never false deletion < 0.70); gained >= 1.40.
    # Evaluate inside [260, 290) (>= 500 bp inside the 2500 bp locus, clear of 1000 bp window boundary flanks).
    for seed, K, true_rho, intact_rows, dup_rows in (
        (101, 2, [2.0, 1.0], [1], [0]),
        (102, 3, [3.0, 1.0, 1.0], [1, 2], [0]),
        (103, 6, [1.0, 1.6, 1.6, 1.6, 1.6, 1.6], [0], [1, 2, 3, 4, 5]),
    ):
        est = _run_regime(seed, K, true_rho)
        act_reg = (est.active_sites >= 260) & (est.active_sites < 290)
        if np.any(act_reg):
            assert float(np.median(est.rho_loss[intact_rows][:, act_reg])) >= 0.85
            assert float(est.rho_loss[intact_rows][:, act_reg].min()) >= YIELD_LOSS_THRESHOLD
        assert est.gain_sites is not None and est.gain_rho is not None
        g_reg = (est.gain_sites >= 260) & (est.gain_sites < 290)
        assert int(np.count_nonzero(g_reg)) >= 25
        assert float(np.median(est.gain_rho[dup_rows][:, g_reg])) >= 1.40

    # 2. Deletion regime (K=6, founder 0 deleted): rho_loss[0] <= 0.25, intact >= 0.85.
    est_del = _run_regime(104, 6, [0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    del_reg = (est_del.active_sites >= 260) & (est_del.active_sites < 290)
    assert int(np.count_nonzero(del_reg)) >= 25
    assert float(np.median(est_del.rho_loss[0, del_reg])) <= 0.25
    assert float(np.median(est_del.rho_loss[1:, del_reg])) >= 0.85


def test_adv3_02_three_way_tie_freezes_only_copainted_rows():
    """ADV3-02: in a >=3-way gain tie, only rows sharing an observed carrier with another tied row are frozen;
    an innocent disjoint tied founder still flips cleanly and matches solving its component alone."""
    K, M, N = 4, 1, 11
    base = np.zeros((K, M), dtype=np.int8)
    kept = np.ones(M, dtype=np.bool_)
    # Founders 0 & 1 co-painted in 3 het samples (5,5) -> exact tie;
    # Founder 2 co-painted ONLY with founder 3 in 3 het samples (5,5);
    # Founder 3 pinned to 0 by 5 hom (3,3) samples (10,0) -> gain(0) == gain(1) == gain(2), gain(3) == 0.
    labels = np.array(
        [
            [[0], [1]],
            [[0], [1]],
            [[0], [1]],
            [[2], [3]],
            [[2], [3]],
            [[2], [3]],
            [[3], [3]],
            [[3], [3]],
            [[3], [3]],
            [[3], [3]],
            [[3], [3]],
        ],
        dtype=np.int64,
    )
    pm = np.ones((N, M), dtype=np.float64)
    obs = np.ones((N, M), dtype=np.bool_)
    counts = np.zeros((N, M, 2), dtype=np.int32)
    counts[:6, 0, :] = [5, 5]
    counts[6:, 0, :] = [10, 0]
    laws = np.full((N, M, 2), 0.25, dtype=np.float64)
    rho = np.full((K, M), 0.25, dtype=np.float64)
    err = np.full(N, 0.01, dtype=np.float64)
    het = np.full(N, 0.5, dtype=np.float64)

    rel, inf = refit_yield_loss(
        base, base, kept, labels, pm, obs, counts, np.array([0], dtype=np.int64), laws,
        np.array([0], dtype=np.int64), rho, err, het, 0.0, 0.01, 0.0, 2,
    )
    rel_alone, _ = refit_yield_loss(
        base[2:], base[2:], kept, labels[3:] - 2, pm[3:], obs[3:], counts[3:], np.array([0], dtype=np.int64),
        laws[3:], np.array([0], dtype=np.int64), rho[2:], err[3:], het[3:], 0.0, 0.01, 0.0, 2,
    )
    assert_array_equal(rel[:, 0], [-1, -1, 1, 0])
    assert_array_equal(inf[:, 0], [-1, -1, 1, 0])
    assert int(rel[2, 0]) == int(rel_alone[0, 0]) == 1

    # Chain conflict: (0, 1) co-painted and (1, 2) co-painted, (0, 2) never co-painted, with equal gain on {0, 1, 2}:
    # all three tied founders must be frozen regardless of founder ordering (no early break on pair (0, 1)).
    K3 = 4
    labels_c = np.array(
        [
            [[0], [1]], [[0], [1]], [[0], [1]],
            [[1], [2]], [[1], [2]], [[1], [2]],
            [[0], [3]], [[0], [3]], [[0], [3]],
            [[2], [3]], [[2], [3]], [[2], [3]],
            [[3], [3]], [[3], [3]], [[3], [3]], [[3], [3]], [[3], [3]], [[3], [3]],
        ],
        dtype=np.int64,
    )
    N3 = len(labels_c)
    counts_c = np.zeros((N3, 1, 2), dtype=np.int32)
    counts_c[:12, 0, :] = [5, 5]
    counts_c[12:, 0, :] = [10, 0]
    rel_c, _ = refit_yield_loss(
        np.zeros((K3, 1), dtype=np.int8), np.zeros((K3, 1), dtype=np.int8), kept, labels_c,
        np.ones((N3, 1)), np.ones((N3, 1), dtype=np.bool_), counts_c, np.array([0], dtype=np.int64),
        np.full((N3, 1, 2), 0.25), np.array([0], dtype=np.int64), np.full((K3, 1), 0.25),
        np.full(N3, 0.01), np.full(N3, 0.5), 0.0, 0.01, 0.0, 2,
    )
    # 0 has 6 het carriers (3 w/1, 3 w/3), 1 has 6 het carriers (3 w/0, 3 w/2), 2 has 6 het carriers (3 w/1, 3 w/3)
    # -> exact 3-way gain tie among {0, 1, 2} with chain edges (0,1) and (1,2) -> all three frozen!
    assert_array_equal(rel_c[:, 0], [-1, -1, -1, 0])


def test_fractional_founder_exposure_applies_to_depth_and_normalizer():
    counts = np.arange(42, dtype=np.int32).reshape(3, 7, 2)
    weight = np.array([0.0, 0.23, 1.0])
    for cached in (False, True):
        mu, dp, total, *_ = contig_depth_profile(counts, weight == 0, return_depth=cached, sample_weights=weight)
        np.testing.assert_allclose(dp, weight @ counts.sum(axis=2), rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(total, weight @ mu, rtol=1e-9, atol=1e-10)
