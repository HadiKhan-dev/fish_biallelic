"""Gated conversion and misfit site-class overrides (fr09, 4.38): sparse posterior-marginalized likelihoods
(`site_class_likelihoods`), `RELEASE_POSTERIOR` gating (`gated_site_classes`), `MissedLikelihoods` sparse overrides
(including QC-A `corrected_rows` preservation and `resident_columns`), and founder-refit integration (`_components`).

Continuous values compare at rtol=1e-9 / atol=1e-10 (AGENTS 2.6); discrete calls and untouched copies compare exact.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.refit import SiteMiss
from haplotype_reconstruction.science.evidence.likelihoods import likelihoods_by_sample
from haplotype_reconstruction.science.refit import run as refit_run
from haplotype_reconstruction.science.refit.miss import (
    SiteProfiles,
    _count_profiles,
    _het_tables,
    fit_site_classes,
    gated_site_classes,
    site_class_likelihoods,
    site_rates,
)
from haplotype_reconstruction.science.refit.parameters import (
    MISS_ALLELE_SWEEPS,
    MISS_BALANCE_GRID,
    MISS_CONVERSION_GRID,
    MISS_MISFIT_GRID,
    MISS_RATE_GRID,
    RefitParameters,
)
from haplotype_reconstruction.science.shared.observation import (
    MissedLikelihoods,
    background_likelihoods,
    coded_source,
    miss_likelihoods,
    miss_rates,
    missed_view,
    mix_likelihoods,
)
from haplotype_reconstruction.science.shared.parameters import HOMOZYGOTE_MISS_FACTOR, RELEASE_POSTERIOR

# AGENTS 2.6: well above floating-point rounding drift and well below any scientifically meaningful scale.
RTOL, ATOL = 1e-9, 1e-10
GRIDS = [
    np.asarray(g, dtype=np.float64)
    for g in (MISS_RATE_GRID, MISS_CONVERSION_GRID, MISS_MISFIT_GRID, MISS_BALANCE_GRID)
]


def _mirror_class_weights(weights: np.ndarray, g_conv: int) -> np.ndarray:
    """Mirror [ordinary, ref_to_alt..., alt_to_ref..., misfit...] under REF <-> ALT swap."""
    mirrored = weights.copy()
    mirrored[:, 1 : 1 + g_conv] = weights[:, 1 + g_conv : 1 + 2 * g_conv]
    mirrored[:, 1 + g_conv : 1 + 2 * g_conv] = weights[:, 1 : 1 + g_conv]
    return mirrored


def _profile_from_counts(counts, laws, scored, first, second, start, error, het, inverse=0.0):
    sites = counts.shape[1]
    means = np.vstack(
        [het[None]]
        + [(het + (1 - het) * c)[None] for c in GRIDS[1]]
        + [(het * (1 - c))[None] for c in GRIDS[1]]
        + [np.full((1, len(het)), b) for b in GRIDS[3]]
        + [np.full((1, len(het)), 1 - b) for b in GRIDS[3]]
    )
    tables = np.empty((means.shape[0], means.shape[1], 3, int(counts.sum(2).max(initial=0)) + 1))
    _het_tables(np.ascontiguousarray(means), float(inverse), tables)
    widths = [1, len(GRIDS[0]), len(GRIDS[0]), len(GRIDS[1]), len(GRIDS[1]), len(GRIDS[2]), len(GRIDS[3]),
              len(GRIDS[3])]
    out = [np.empty(sites) if i == 0 else np.empty((sites, w)) for i, w in enumerate(widths)]
    _count_profiles(
        counts, laws, scored, np.ones(scored.shape), first, second, start, start,
        np.zeros(sites, dtype=np.bool_), error, het, tables, float(inverse), 0.01, 0.001, 0.0,
        *GRIDS, MISS_ALLELE_SWEEPS, *out,
    )
    return SiteProfiles(np.arange(sites, dtype=np.int64), scored.sum(0).astype(np.int64), *out, *GRIDS)


def _synthetic_5class(seed, hard_sites=10, conv_sites=10, misfit_sites=10, balance_sites=10,
                      samples=120, sites=200, rows=4, depth=12):
    rng = np.random.default_rng(seed)
    error = rng.uniform(0.003, 0.015, samples)
    het = error + (1.0 - 2.0 * error) * rng.uniform(0.45, 0.52, samples)
    alleles = (rng.random((rows, sites)) < 0.45).astype(np.int64)
    alleles[0, alleles.sum(0) == 0] = 1
    first = rng.integers(0, rows, (samples, 1)).repeat(sites, axis=1)
    second = rng.integers(0, rows, (samples, 1)).repeat(sites, axis=1)
    dosage = alleles[first, np.arange(sites)] + alleles[second, np.arange(sites)]
    total = rng.poisson(depth, (samples, sites)) + 2
    order = rng.permutation(sites)
    a = hard_sites
    b = a + conv_sites
    c = b + misfit_sites
    d = c + balance_sites
    hard = np.zeros(sites, bool)
    hard[order[:a]] = True
    conv = np.zeros(sites, bool)
    conv[order[a:b]] = True
    misfit = np.zeros(sites, bool)
    misfit[order[b:c]] = True
    balance = np.zeros(sites, bool)
    balance[order[c:d]] = True

    shown = np.where(misfit[None, :] & (rng.random((samples, sites)) < 0.35), rng.integers(0, 3, (samples, sites)), dosage)
    p = np.stack([error, het, 1.0 - error], 1)[np.arange(samples)[:, None], shown]
    p = np.where(conv[None, :], p + (1.0 - p) * 0.2, p)
    p = np.where(balance[None, :] & (shown == 1), 0.2, p)
    alt = rng.binomial(total, p)
    missed = hard[None, :] & (shown == 1) & (rng.random((samples, sites)) < 0.9)
    alt[missed] = rng.binomial(total[missed], error[np.nonzero(missed)[0]])
    counts = np.ascontiguousarray(np.stack([total - alt, alt], 2), dtype=np.int32)
    freq = dosage.mean(0) / 2.0
    laws = np.ascontiguousarray(np.stack([(1.0 - freq) ** 2, freq**2], -1)[None].repeat(samples, 0))
    start = np.ascontiguousarray(alleles.astype(np.int8))
    return dict(
        counts=counts, laws=laws, scored=np.ones((samples, sites), bool),
        first=np.ascontiguousarray(first), second=np.ascontiguousarray(second),
        start=start, error=error, het=het,
        hard=hard, conv=conv, misfit=misfit, balance=balance,
    )


@pytest.mark.method_unit("fr09")
@pytest.mark.parametrize("inverse", [0.0, 0.05])
def test_site_class_likelihoods_swap_equivariance_and_ordinary_match(inverse):
    """site_class_likelihoods is equivariant under swapping REF and ALT (0 <-> 2), matches the deployed read model
    at pure-ordinary weight, gives flat 1/3 at zero depth, and marks excluded rows as NaN."""
    rng = np.random.default_rng(101)
    n_samples, n_sites = 14, 24
    conv_grid = GRIDS[1]
    mis_grid = GRIDS[2]
    g_conv, g_mis = len(conv_grid), len(mis_grid)
    width = 1 + 2 * g_conv + g_mis

    error = rng.uniform(0.002, 0.025, n_samples)
    het = rng.uniform(0.42, 0.56, n_samples)
    counts = rng.integers(0, 18, size=(n_samples, n_sites, 2), dtype=np.int32)
    counts[0, 3] = [0, 0]
    counts[4, 7] = [0, 0]
    laws_full = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    laws = np.ascontiguousarray(laws_full[..., [0, 2]], dtype=np.float64)

    # Pure ordinary matches deployed likelihoods_by_sample (same count model up to per-cell normalization).
    w_ord = np.zeros((n_sites, width), dtype=np.float64)
    w_ord[:, 0] = 1.0
    got_ord = site_class_likelihoods(counts, laws, w_ord, error, het, inverse, conv_grid, mis_grid)
    deployed = likelihoods_by_sample(counts, error, het, inverse, 64)
    assert_allclose(got_ord, deployed, rtol=RTOL, atol=ATOL)

    # Mixed conversion and misfit weights across sites, with excluded rows (QC-A corrected rows).
    weights = rng.dirichlet(np.ones(width), size=n_sites)
    weights[:8, 1 + 2 * g_conv :] = 0.0
    weights[8:16, 1 : 1 + 2 * g_conv] = 0.0
    weights /= weights.sum(axis=1, keepdims=True)
    excluded = (2, 9)

    out_orig = site_class_likelihoods(
        counts, laws, weights, error, het, inverse, conv_grid, mis_grid, excluded_rows=excluded,
    )
    out_swap = site_class_likelihoods(
        counts[..., ::-1], laws[..., ::-1], _mirror_class_weights(weights, g_conv),
        error, 1.0 - het, inverse, conv_grid, mis_grid, excluded_rows=excluded,
    )
    # Bool-mask form of excluded_rows gives identical results.
    mask = np.zeros(n_samples, dtype=np.bool_)
    mask[list(excluded)] = True
    out_mask = site_class_likelihoods(
        counts, laws, weights, error, het, inverse, conv_grid, mis_grid, excluded_rows=mask,
    )

    assert np.all(np.isnan(out_orig[list(excluded)]))
    assert np.all(np.isnan(out_swap[list(excluded)]))
    assert np.all(np.isnan(out_mask[list(excluded)]))
    keep = ~mask
    assert_allclose(out_mask[keep], out_orig[keep], rtol=RTOL, atol=ATOL)
    # Zero-depth cells are exact 1/3 by construction.
    assert_allclose(out_orig[0, 3], np.full(3, 1.0 / 3.0), rtol=RTOL, atol=ATOL)
    assert_allclose(out_orig[4, 7], np.full(3, 1.0 / 3.0), rtol=RTOL, atol=ATOL)
    # Normalized probabilities sum to 1.
    assert_allclose(out_orig[keep].sum(axis=2), 1.0, rtol=RTOL, atol=ATOL)
    # Swap equivariance: continuous values match within tolerance and discrete MAP calls match on covered cells.
    assert_allclose(out_orig[keep], out_swap[keep][..., ::-1], rtol=RTOL, atol=ATOL)
    covered = counts[keep].sum(axis=2) > 0
    assert_array_equal(
        np.argmax(out_orig[keep][covered], axis=1),
        2 - np.argmax(out_swap[keep][covered], axis=1),
    )


@pytest.mark.method_unit("fr09")
def test_gated_site_classes_recovers_conv_and_misfit_and_is_swap_equivariant():
    """gated_site_classes selects conversion and misfit sites at >= RELEASE_POSTERIOR, keeps loss and balance sites
    out, and is equivariant under swapping REF and ALT."""
    data = _synthetic_5class(202, hard_sites=10, conv_sites=10, misfit_sites=10, balance_sites=10)
    profile = _profile_from_counts(
        data["counts"], data["laws"], data["scored"], data["first"], data["second"],
        data["start"], data["error"], data["het"],
    )
    fit, (loss_w,) = fit_site_classes([profile])
    loss_sites, _ = site_rates(profile, loss_w)
    class_sites, class_weights = gated_site_classes(profile, fit)

    assert len(class_sites) > 0
    # Strict disjointness with hard allele-loss sites and balance-shifted sites.
    assert len(np.intersect1d(class_sites, loss_sites)) == 0
    assert not np.any(data["balance"][class_sites])
    assert not np.any(data["hard"][class_sites])
    # Recovers most true conversion and misfit sites with zero false positives on ordinary/balance/loss sites.
    is_conv_or_mis = data["conv"] | data["misfit"]
    assert np.all(is_conv_or_mis[class_sites])
    assert np.count_nonzero(data["conv"][class_sites]) >= 8
    assert np.count_nonzero(data["misfit"][class_sites]) >= 7
    assert_allclose(class_weights.sum(axis=1), 1.0, rtol=RTOL, atol=ATOL)

    # REF <-> ALT swap equivariance of gated_site_classes.
    mirror = _profile_from_counts(
        np.ascontiguousarray(data["counts"][..., ::-1]),
        np.ascontiguousarray(data["laws"][..., ::-1]),
        data["scored"], data["first"], data["second"],
        np.ascontiguousarray(1 - data["start"]).astype(np.int8),
        data["error"], 1.0 - data["het"],
    )
    fit_m, _ = fit_site_classes([mirror])
    sites_m, weights_m = gated_site_classes(mirror, fit_m)
    assert_array_equal(sites_m, class_sites)
    assert_allclose(weights_m, _mirror_class_weights(class_weights, len(GRIDS[1])), rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fr09")
def test_conversion_site_flips_poisoned_homozygote_back_to_true_genotype():
    """At a REF->ALT conversion site (c = 0.2), a 0/0 carrier with counts (2, 1) looks like a het under the ordinary
    law (L(1) > L(0)), whereas the conversion likelihood flips it back to favoring 0/0 (L(0) > L(1)); symmetrically
    for ALT->REF and (1, 2)."""
    conv_grid = GRIDS[1]
    mis_grid = GRIDS[2]
    g_conv, g_mis = len(conv_grid), len(mis_grid)
    c_idx = int(np.argmin(np.abs(conv_grid - 0.2)))
    error = np.array([0.01])
    het = np.array([0.5])
    laws = np.array([[[0.25, 0.25]]])

    # REF -> ALT conversion with (ref=2, alt=1)
    counts_r2a = np.array([[[2, 1]]], dtype=np.int32)
    ord_gl = likelihoods_by_sample(counts_r2a, error, het, 0.0, 64)[0, 0]
    assert ord_gl[1] > ord_gl[0]  # poisoned under ordinary law

    w_r2a = np.zeros((1, 1 + 2 * g_conv + g_mis), dtype=np.float64)
    w_r2a[0, 1 + c_idx] = 1.0
    conv_gl = site_class_likelihoods(counts_r2a, laws, w_r2a, error, het, 0.0, conv_grid, mis_grid)[0, 0]
    assert conv_gl[0] > conv_gl[1]  # restored to favoring hom-REF 0/0

    # Mirror: ALT -> REF conversion with (ref=1, alt=2)
    counts_a2r = np.array([[[1, 2]]], dtype=np.int32)
    w_a2r = np.zeros((1, 1 + 2 * g_conv + g_mis), dtype=np.float64)
    w_a2r[0, 1 + g_conv + c_idx] = 1.0
    conv_gl_m = site_class_likelihoods(counts_a2r, laws, w_a2r, error, het, 0.0, conv_grid, mis_grid)[0, 0]
    assert conv_gl_m[2] > conv_gl_m[1]
    assert_allclose(conv_gl_m, conv_gl[::-1], rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fr09")
def test_misfit_site_flattens_outlier_cell_toward_cohort_background():
    """At a misfit site with redraw rate d', an extreme outlier cell (0, 12) is lifted toward the cohort background B
    matching the exact closed-form ((1 - d') L(g) + d' B) normalized."""
    conv_grid = GRIDS[1]
    mis_grid = GRIDS[2]
    g_conv, g_mis = len(conv_grid), len(mis_grid)
    m_idx = int(np.argmin(np.abs(mis_grid - 0.4)))
    rate = float(mis_grid[m_idx])
    error = np.array([0.01])
    het = np.array([0.5])
    counts = np.array([[[0, 12]]], dtype=np.int32)
    q = np.array([0.6, 0.3, 0.1])
    laws = np.array([[[q[0], q[2]]]])

    base = likelihoods_by_sample(counts, error, het, 0.0, 64)[0, 0]
    assert base[0] < 1e-12  # crushed under ordinary law

    w_mis = np.zeros((1, 1 + 2 * g_conv + g_mis), dtype=np.float64)
    w_mis[0, 1 + 2 * g_conv + m_idx] = 1.0
    got = site_class_likelihoods(counts, laws, w_mis, error, het, 0.0, conv_grid, mis_grid)[0, 0]

    drawn = float(q @ base)
    expected = (1.0 - rate) * base + rate * drawn
    expected /= expected.sum()
    assert_allclose(got, expected, rtol=RTOL, atol=ATOL)
    assert got[0] > 0.05  # outlier genotype lifted toward cohort background


@pytest.mark.method_unit("fr09")
def test_clean_sites_below_gate_produce_zero_overrides_and_untouched_view():
    """Sites with w_conv < RELEASE_POSTERIOR and w_mis < RELEASE_POSTERIOR produce empty class_sites, and
    missed_view returns the original likelihoods object untouched."""
    data = _synthetic_5class(303, hard_sites=0, conv_sites=0, misfit_sites=0, balance_sites=0, sites=120)
    profile = _profile_from_counts(
        data["counts"], data["laws"], data["scored"], data["first"], data["second"],
        data["start"], data["error"], data["het"],
    )
    fit, (loss_w,) = fit_site_classes([profile])
    loss_sites, _ = site_rates(profile, loss_w)
    class_sites, class_weights = gated_site_classes(profile, fit)
    assert len(loss_sites) == 0
    assert len(class_sites) == 0
    assert class_weights.shape == (0, 1 + 2 * len(GRIDS[1]) + len(GRIDS[2]))

    gl = np.full((5, 120, 3), 1.0 / 3.0, dtype=np.float64)
    empty_gl = np.empty((5, 0, 3), dtype=np.float64)
    assert missed_view(gl, np.zeros(120), override_sites=class_sites, override_gl=empty_gl) is gl
    assert missed_view(gl, None, override_sites=class_sites, override_gl=empty_gl) is gl
    assert not SiteMiss(loss_sites, np.zeros(0)).has_classes
    assert not SiteMiss(loss_sites, np.zeros(0)).has_overrides


@pytest.mark.method_unit("fr09")
def test_missed_likelihoods_overrides_gather_resident_rates_and_corrected_rows():
    """MissedLikelihoods applies sparse override_gl before miss_likelihoods, skips NaN rows (QC-A corrected_rows),
    handles slice/array/bool columns without mutating read-only sources, preserves miss_rates, and slices
    resident_columns cleanly."""
    rng = np.random.default_rng(404)
    n_samples, n_sites = 5, 10
    raw = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    raw.flags.writeable = False  # frozen source must never be mutated or raise on gather
    rates = np.array([0.0, 0.8, 0.0, 0.0, -0.6, 0.0, 0.0, 0.0, 0.7, 0.0])
    override_sites = np.array([2, 5, 7], dtype=np.int64)
    override_gl = rng.dirichlet(np.ones(3), size=(n_samples, len(override_sites)))
    override_gl[3, :, :] = np.nan  # row 3 simulates a QC-A contamination-corrected sample

    expected_dense = raw.copy()
    for row in range(n_samples):
        if row != 3:
            expected_dense[row, override_sites] = override_gl[row]
    expected_dense = miss_likelihoods(expected_dense, rates, HOMOZYGOTE_MISS_FACTOR)

    view = MissedLikelihoods(raw, rates, override_sites=override_sites, override_gl=override_gl)
    # Full slice, unit sub-slice, empty slice, strided slice, unsorted/duplicate integer array, bool mask, negative idx
    for samples in (slice(None), slice(1, 4)):
        for cols in (
            slice(None),
            slice(1, 7),
            slice(3, 5),  # no overrides hit
            slice(4, 4),  # empty
            slice(0, 10, 2),
            np.array([7, 1, 2, 7, 4], dtype=np.int64),
            np.array([False, True, True, False, False, True, False, True, True, False]),
            np.array([-3, -8], dtype=np.int64),
        ):
            got = view.gather(samples, cols)
            ref = expected_dense[samples][:, cols]
            assert_allclose(got, ref, rtol=RTOL, atol=ATOL)
    # Row 3 (QC-A corrected) kept raw source on override sites.
    assert_allclose(view.gather(slice(3, 4), override_sites), raw[3:4][:, override_sites], rtol=RTOL, atol=ATOL)
    # miss_rates reports only allele-loss rates (zeros at override-only sites).
    got_rates, factor = miss_rates(view, override_sites)
    assert_array_equal(got_rates, np.zeros(len(override_sites)))
    assert factor == HOMOZYGOTE_MISS_FACTOR
    assert_array_equal(miss_rates(view, slice(None))[0], rates)

    # Override-only view (rates=None) still wraps via missed_view and reports zero miss_rates.
    ov_only = missed_view(raw, None, override_sites=override_sites, override_gl=override_gl)
    assert isinstance(ov_only, MissedLikelihoods)
    assert_array_equal(miss_rates(ov_only, slice(None))[0], np.zeros(n_sites))
    assert_allclose(ov_only.gather(slice(0, 2), override_sites), override_gl[:2], rtol=RTOL, atol=ATOL)

    # resident_columns sub-selects override_sites and override_gl onto the resident column and sample axes.
    class _ResidentSource:
        def __init__(self, array):
            self.array = array
            self.shape = array.shape
            self.nbytes = array.nbytes

        def gather(self, samples, columns):
            return np.ascontiguousarray(self.array[samples][:, columns], dtype=np.float64)

        def resident_bytes(self, n_columns, samples=slice(None)):
            rows = len(range(*samples.indices(self.shape[0])))
            return rows * int(n_columns) * 24

        def resident_columns(self, columns, samples=slice(None)):
            return _ResidentSource(np.ascontiguousarray(self.array[samples][:, columns], dtype=np.float64))

    res_src = _ResidentSource(raw)
    res_view = MissedLikelihoods(res_src, rates, override_sites=override_sites, override_gl=override_gl)
    assert res_view.resident_bytes(6, slice(1, 5)) == res_src.resident_bytes(6, slice(1, 5)) + 4 * 3 * 24
    assert res_view.resident_bytes(2, slice(1, 5)) == res_src.resident_bytes(2, slice(1, 5)) + 4 * 2 * 24
    sub_cols = np.array([1, 2, 4, 7, 9], dtype=np.int64)
    resident = res_view.resident_columns(sub_cols, slice(1, 5))
    assert isinstance(coded_source(resident), _ResidentSource)
    assert_array_equal(resident.override_sites, np.array([1, 3], dtype=np.int64))
    assert_allclose(resident.gather(slice(None), slice(None)), expected_dense[1:5][:, sub_cols], rtol=RTOL, atol=ATOL)
    assert_allclose(resident.gather(slice(2, 3), np.array([1, 3])), raw[3:4][:, [2, 7]], rtol=RTOL, atol=ATOL)

    # Unsorted and negative columns in resident_columns align overrides onto the resident axis.
    unsorted_neg = np.array([7, -8, 1, -3, 4], dtype=np.int64)  # resolves to [7, 2, 1, 7, 4]
    res_un = res_view.resident_columns(unsorted_neg, slice(0, 4))
    assert_array_equal(res_un.override_sites, np.array([0, 1, 3], dtype=np.int64))
    assert_allclose(res_un.gather(slice(None), slice(None)), expected_dense[:4][:, unsorted_neg], rtol=RTOL, atol=ATOL)

    # A NaN in any channel (not just channel 0) preserves the source cell.
    ch2_nan = override_gl.copy()
    ch2_nan[3] = 1.0 / 3.0
    ch2_nan[1, 0, 2] = np.nan
    view_nan = MissedLikelihoods(raw, rates, override_sites=override_sites, override_gl=ch2_nan)
    assert_allclose(view_nan.gather(slice(1, 2), np.array([2])), raw[1:2, 2:3], rtol=RTOL, atol=ATOL)
    assert_allclose(view_nan.gather(slice(1, 2), np.array([5])), ch2_nan[1:2, 1:2], rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fr09")
def test_refit_components_applies_overrides_while_carrier_masses_read_raw(monkeypatch):
    """science.refit.run._components applies override_gl and miss_likelihoods to the scored cell likelihoods while
    passing untouched raw GLs to carrier_masses, even when founder_excluded has True entries, and rejects
    unmaterialized class_sites."""
    from haplotype_reconstruction.core.errors import InvariantError

    rng = np.random.default_rng(505)
    samples, sites = 6, 8
    raw = rng.dirichlet(np.ones(3), size=(samples, sites))
    laws = rng.dirichlet(np.ones(3), size=(samples, sites))[..., [0, 2]].astype(np.float32)
    rates = np.array([0.0, 0.8, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0])
    override_sites = np.array([2, 6], dtype=np.int64)
    override_gl = rng.dirichlet(np.ones(3), size=(samples, len(override_sites)))
    seen = {}

    def fake_masses(painting, component, panel, gl, observed, columns, cohort):
        seen["gl"] = np.array(gl)
        return np.linspace(0.2, 1.0, samples * sites).reshape(samples, sites)[:, :, None].repeat(3, axis=2)

    monkeypatch.setattr(refit_run, "carrier_masses", fake_masses)
    monkeypatch.setattr(
        refit_run, "carrier_labels", lambda component, positions: np.zeros((samples, 2, sites), np.int16)
    )
    panel = SimpleNamespace(site_indices=lambda: np.arange(sites), positions=np.arange(sites) * 10 + 1)
    component = SimpleNamespace(panel=panel, genotype_laws=None)
    painting = SimpleNamespace(components=[component], robustness_epsilon=0.02, allele_misread=0.003)
    excluded = np.array([False, True, False, False, False, False], dtype=np.bool_)
    observed = np.ones((samples, sites), dtype=np.bool_)
    founder_obs = observed.copy()
    founder_obs[excluded] = False
    evidence = SimpleNamespace(
        likelihoods=raw, observed=observed, loo_frequencies=laws, positions=panel.positions,
        n_sites=sites, founder_excluded=excluded,
    )
    founder = SimpleNamespace(**{**vars(evidence), "observed": founder_obs})
    evidence.founder_view = lambda: founder

    # Direct callers cannot silently omit override materialization when class_sites is present.
    unmaterialized = SiteMiss(
        np.flatnonzero(rates).astype(np.int64), rates[rates != 0],
        class_sites=override_sites, class_weights=np.ones((2, 1)),
    )
    with pytest.raises(InvariantError, match="materialized"):
        refit_run._components(painting, evidence, RefitParameters(), unmaterialized, emission_cohort=laws)

    site_miss = SiteMiss(
        np.flatnonzero(rates).astype(np.int64), rates[rates != 0],
        override_sites=override_sites, override_gl=override_gl,
    )
    _, inputs = refit_run._components(painting, evidence, RefitParameters(), site_miss, emission_cohort=laws)
    _, cell, got_obs, _ = inputs(component, panel, np.arange(sites))

    assert_array_equal(seen["gl"], raw)  # exact by construction: carrier_masses reads untouched raw GLs
    assert_array_equal(got_obs, founder_obs)
    gl_expected = raw.copy()
    gl_expected[:, override_sites] = override_gl
    gl_expected = miss_likelihoods(gl_expected, rates)
    bg = background_likelihoods(gl_expected, laws)
    w = np.linspace(0.2, 1.0, samples * sites).reshape(samples, sites)
    expected = w[..., None] * mix_likelihoods(gl_expected, bg, 0.02, 0.003) + ((1.0 - w) * bg)[..., None]
    assert_allclose(cell, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fr09")
@pytest.mark.parametrize("inverse", [0.0, 0.05])
def test_site_class_likelihoods_high_depth_no_underflow_and_swap_equivariant(inverse):
    """At depths > MISS_COUNT_TABLE_DEPTH (e.g. ref=1200, alt=0) with zero ordinary weight and c=0.5 conversion,
    active-component log-weighted scaling prevents underflow to (1/3, 1/3, 1/3), matches an independent logsumexp
    reference, and preserves REF/ALT swap equivariance."""
    from scipy.special import logsumexp

    from haplotype_reconstruction.science.refit.parameters import MISS_COUNT_TABLE_DEPTH

    assert 1200 > MISS_COUNT_TABLE_DEPTH
    conv_grid = GRIDS[1]
    mis_grid = GRIDS[2]
    g_conv, g_mis = len(conv_grid), len(mis_grid)
    width = 1 + 2 * g_conv + g_mis
    c50 = int(np.argmin(np.abs(conv_grid - 0.5)))
    c40 = int(np.argmin(np.abs(conv_grid - 0.4)))
    error = np.array([0.01, 0.02])
    het = np.array([0.48, 0.53])
    # Site 0: extreme ref=1200, alt=0 with pure conversion (w_ord=0.0, w_r2a[0.5]=1.0)
    # Site 1: competing genotypes at depth 1200 (ref=600, alt=600) with mixed conversion weights
    counts = np.array([[[1200, 0], [600, 600]], [[1100, 100], [500, 700]]], dtype=np.int32)
    laws = np.array([[[0.3, 0.2], [0.25, 0.35]], [[0.4, 0.1], [0.2, 0.3]]], dtype=np.float64)
    weights = np.zeros((2, width), dtype=np.float64)
    weights[0, 1 + c50] = 1.0
    weights[1, 1 + c50] = 0.7
    weights[1, 1 + c40] = 0.3

    got = site_class_likelihoods(counts, laws, weights, error, het, inverse, conv_grid, mis_grid)
    got_swap = site_class_likelihoods(
        counts[..., ::-1], laws[..., ::-1], _mirror_class_weights(weights, g_conv),
        error, 1.0 - het, inverse, conv_grid, mis_grid,
    )

    # Independent high-precision log-space reference (beta-binomial rising products in float64)
    def bb_log(alt_c, ref_c, mean):
        if inverse == 0.0:
            return alt_c * np.log(mean) + ref_c * np.log1p(-mean)
        k_alt = np.arange(alt_c, dtype=np.float64) * inverse
        k_ref = np.arange(ref_c, dtype=np.float64) * inverse
        k_tot = np.arange(alt_c + ref_c, dtype=np.float64) * inverse
        return float(np.log(mean + k_alt).sum() + np.log(1.0 - mean + k_ref).sum() - np.log1p(k_tot).sum())

    expected = np.empty_like(got)
    for n in range(2):
        e, h = float(error[n]), float(het[n])
        for s in range(2):
            ref_c, alt_c = int(counts[n, s, 0]), int(counts[n, s, 1])
            log_g = [[] for _ in range(3)]
            for ci, w_val in enumerate(weights[s, 1 : 1 + g_conv]):
                if w_val <= 0.0:
                    continue
                rate = float(conv_grid[ci])
                up = e + (1.0 - e) * rate
                down = e * (1.0 - rate)
                lw = np.log(w_val)
                log_g[0].append(lw + alt_c * np.log(up) + ref_c * np.log1p(-up))
                log_g[1].append(lw + bb_log(alt_c, ref_c, h + (1.0 - h) * rate))
                log_g[2].append(lw + ref_c * np.log(down) + alt_c * np.log1p(-down))
            totals = np.array([logsumexp(terms) for terms in log_g])
            expected[n, s] = np.exp(totals - logsumexp(totals))

    assert_allclose(got, expected, rtol=RTOL, atol=ATOL)
    # Site 0, sample 0 (ref=1200, alt=0): Binomial hom-REF wins at inverse=0, heavy-tailed Beta-Binomial het wins at
    # inverse=0.05; in neither case does high depth underflow to flat (1/3, 1/3, 1/3).
    assert got[0, 0, 0 if inverse == 0.0 else 1] > 0.999999
    assert_allclose(got, got_swap[..., ::-1], rtol=RTOL, atol=ATOL)
    assert_array_equal(np.argmax(got, axis=2), 2 - np.argmax(got_swap, axis=2))


@pytest.mark.method_unit("fr09")
def test_site_class_likelihoods_compiles_only_declared_overloads():
    """Calling site_class_likelihoods on both writable and frozen arrays compiles only declared overloads."""
    from haplotype_reconstruction.science.refit import miss as refit_miss

    rng = np.random.default_rng(606)
    n, m = 4, 5
    conv_grid, mis_grid = GRIDS[1], GRIDS[2]
    width = 1 + 2 * len(conv_grid) + len(mis_grid)
    counts = rng.integers(0, 10, (n, m, 2), dtype=np.int32)
    laws = rng.dirichlet(np.ones(3), (n, m))[..., [0, 2]]
    weights = rng.dirichlet(np.ones(width), m)
    error = np.full(n, 0.01)
    het = np.full(n, 0.5)
    site_class_likelihoods(counts, laws, weights, error, het, 0.0, conv_grid, mis_grid)
    # Also call with frozen (read-only) inputs
    for arr in (counts, laws, weights, error, het):
        arr.flags.writeable = False
    site_class_likelihoods(counts, laws, weights, error, het, 0.05, conv_grid, mis_grid, excluded_rows=(1,))

    kernel = refit_miss._site_class_likelihoods
    declared = set(kernel.kernel_declaration.overloads)
    compiled = {tuple(sig) for sig in kernel.signatures}
    assert compiled and compiled <= declared, (kernel.kernel_declaration.function, compiled - declared)


@pytest.mark.method_unit("fr09")
def test_gated_site_classes_raises_on_empty_loss_grid():
    """gated_site_classes checks empty loss_grid before argmin and raises InvariantError."""
    from haplotype_reconstruction.core.errors import InvariantError
    from haplotype_reconstruction.science.refit.miss import SiteClasses

    empty_lg = np.zeros(0, dtype=np.float64)
    profile = SiteProfiles(
        sites=np.array([0], dtype=np.int64),
        cells=np.array([5], dtype=np.int64),
        ordinary=np.zeros(1),
        alt_loss=np.zeros((1, 0)),
        ref_loss=np.zeros((1, 0)),
        ref_to_alt=np.zeros((1, 1)),
        alt_to_ref=np.zeros((1, 1)),
        misfit=np.zeros((1, 1)),
        alt_deficit=np.zeros((1, 1)),
        ref_deficit=np.zeros((1, 1)),
        loss_grid=empty_lg,
        conversion_grid=np.array([0.2]),
        misfit_grid=np.array([0.2]),
        balance_grid=np.array([0.2]),
    )
    fit = SiteClasses(0.5, (1.0, 0.0, 0.0, 0.0, 0.0), 0.0, 1, 0, (1, 0, 0, 0, 0), 1, component_shares=(1.0,) * 8)
    with pytest.raises(InvariantError, match="loss_grid"):
        gated_site_classes(profile, fit)


@pytest.mark.method_unit("fr09")
def test_stage_records_round_trip_window_counts_fallbacks_and_legacy_payload(monkeypatch):
    """stages.refit.records.{site_miss, site_class_overrides, missed_evidence} handle modern payloads (WindowEvidence
    without counts/positions via open_arrays, painting=None fine-painting fallback, read_model=None applied and fixed
    fallbacks, QC-A corrected_rows), legacy payloads without class_sites, and clean contigs with zero extra reads."""
    from contextlib import contextmanager
    from dataclasses import dataclass

    from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.painting import records as painting_records
    from haplotype_reconstruction.stages.refit import records as refit_records

    rng = np.random.default_rng(707)
    n_samples, n_sites = 4, 12
    positions = np.arange(n_sites, dtype=np.int64) * 100 + 10
    counts = rng.integers(0, 12, (n_samples, n_sites, 2), dtype=np.int32)
    raw_gl = rng.dirichlet(np.ones(3), (n_samples, n_sites))
    loo = rng.dirichlet(np.ones(3), (n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    conv_grid = np.array([0.1, 0.2], dtype=np.float64)
    mis_grid = np.array([0.2], dtype=np.float64)
    class_sites = np.array([3, 8], dtype=np.int64)
    class_weights = np.array([[0.01, 0.0, 0.99, 0.0, 0.0, 0.0], [0.02, 0.0, 0.0, 0.0, 0.0, 0.98]], dtype=np.float64)
    loss_sites = np.array([1], dtype=np.int64)
    loss_rates = np.array([0.8], dtype=np.float64)

    @dataclass
    class _FakeEvidence:
        contig: str
        sample_ids: tuple[str, ...]
        likelihoods: object
        observed: np.ndarray
        payload_identity: str
        loo_frequencies: np.ndarray
        positions: np.ndarray | None = None
        counts: np.ndarray | None = None

    @dataclass
    class _FakeWindowEvidence:
        contig: str
        sample_ids: tuple[str, ...]
        likelihoods: object
        observed: np.ndarray
        payload_identity: str
        loo_frequencies: np.ndarray

    class _CountsWindow:
        def gather(self, samples, columns):
            return np.ascontiguousarray(counts[samples][:, columns], dtype=np.int32)

    class _FakeStore:
        run = object()

        def contig(self, name):
            return SimpleNamespace(name=name)

    fake_painting = SimpleNamespace(components=())
    deployed_model = fixed_model(0.015, n_samples)
    read_model_applied = {"flag": True}
    calls = {"open_arrays": 0, "load_arrays": 0, "painting_load": 0, "summary_read": 0}
    miss_payload_box = {}

    manifest = {"parameters": {"evidence": {"read_model": {"fixed_error": 0.02}}}}
    store = _FakeStore()

    monkeypatch.setattr(refit_records, "expected", lambda st, mf, product, contig=None: SimpleNamespace(key=product, identity="id"))
    monkeypatch.setattr(refit_records, "resume", lambda file, key, identity: SimpleNamespace(payload=miss_payload_box["payload"]))
    monkeypatch.setattr(
        evidence_records, "expected",
        lambda st, mf, product, contig=None, counts=False: SimpleNamespace(
            key="evidence", identity="ev_id", items=("schema", "decisions"),
            decode=lambda p: SimpleNamespace(
                read_model=SimpleNamespace(
                    applied=read_model_applied["flag"],
                    selected="m0",
                    candidates={"m0": deployed_model},
                )
            ),
        ),
    )

    @contextmanager
    def fake_open_arrays(file, names, *, expected_identity):
        calls["open_arrays"] += 1
        assert names == ("counts",)
        yield {"counts": _CountsWindow()}

    def fake_load_arrays(file, names, *, expected_identity):
        calls["load_arrays"] += 1
        assert names == ("positions",)
        return {"positions": positions}

    def fake_painting_reader(st, mf, *, product, contig, panels=False, emissions=False):
        assert product == "painting" and not panels and not emissions
        return SimpleNamespace(key="painting", identity="p_id", items=("schema",), decode=lambda p: fake_painting)

    def fake_read_items(file, key, identity, items):
        if key == "painting":
            calls["painting_load"] += 1
            return SimpleNamespace(payload={"schema": 1})
        if key == "evidence":
            calls["summary_read"] += 1
            return SimpleNamespace(payload={"schema": 1})
        raise AssertionError(f"unexpected read_items key={key}")

    monkeypatch.setattr(evidence_records, "open_arrays", fake_open_arrays)
    monkeypatch.setattr(evidence_records, "load_arrays", fake_load_arrays)
    monkeypatch.setattr(painting_records, "result_reader", fake_painting_reader)
    monkeypatch.setattr(refit_records, "read_items", fake_read_items)

    # 1. Clean contig (neither loss nor class sites): zero disk reads, returns same evidence object.
    miss_payload_box["payload"] = dict(
        schema=refit_records.SCHEMA, homozygote_factor=0.0,
        conversion_grid=conv_grid, misfit_grid=mis_grid,
        contigs={"c1": dict(sites=np.zeros(0, np.int64), rates=np.zeros(0), class_sites=np.zeros(0, np.int64),
                            class_weights=np.zeros((0, 6)))},
    )
    win_ev = _FakeWindowEvidence("c1", tuple("abcd"), raw_gl, np.ones((n_samples, n_sites), bool), "p", loo)
    assert refit_records.site_miss(store, manifest, "c1") is None
    assert refit_records.missed_evidence(store, manifest, "c1", win_ev) is win_ev
    assert all(v == 0 for v in calls.values())

    # 2. Legacy payload without class_sites: loads loss rates only, zero override I/O.
    miss_payload_box["payload"] = dict(
        schema=refit_records.SCHEMA, homozygote_factor=0.0,
        contigs={"c1": dict(sites=loss_sites, rates=loss_rates)},
    )
    legacy_sm = refit_records.site_miss(store, manifest, "c1")
    assert legacy_sm is not None and not legacy_sm.has_classes
    assert refit_records.site_class_overrides(store, manifest, "c1", win_ev, legacy_sm) is None
    legacy_ev = refit_records.missed_evidence(store, manifest, "c1", win_ev)
    assert isinstance(legacy_ev.likelihoods, MissedLikelihoods) and legacy_ev.likelihoods.override_sites is None
    assert all(v == 0 for v in calls.values())

    # 3. Modern payload with WindowEvidence (no counts/positions), painting=None, read_model=None, corrected_rows=(2,).
    miss_payload_box["payload"] = dict(
        schema=refit_records.SCHEMA, homozygote_factor=0.0,
        conversion_grid=conv_grid, misfit_grid=mis_grid,
        contigs={"c1": dict(sites=np.zeros(0, np.int64), rates=np.zeros(0),
                            class_sites=class_sites, class_weights=class_weights)},
    )
    wrapped_win = refit_records.missed_evidence(store, manifest, "c1", win_ev, corrected_rows=(2,))
    assert calls == {"open_arrays": 1, "load_arrays": 1, "painting_load": 1, "summary_read": 1}
    assert isinstance(wrapped_win.likelihoods, MissedLikelihoods)
    assert_array_equal(wrapped_win.likelihoods.override_sites, class_sites)
    # Row 2 (QC-A corrected) kept raw source; non-corrected rows match direct site_class_likelihoods.
    err_d, het_d = deployed_model.error_and_heterozygote()
    direct = site_class_likelihoods(
        counts[:, class_sites], loo[:, class_sites].astype(np.float64), class_weights,
        err_d, het_d, deployed_model.heterozygote_inverse_concentration, conv_grid, mis_grid, excluded_rows=(2,),
    )
    assert_allclose(wrapped_win.likelihoods.gather(slice(0, 2), class_sites), direct[:2], rtol=RTOL, atol=ATOL)
    assert_allclose(wrapped_win.likelihoods.gather(slice(2, 3), class_sites), raw_gl[2:3][:, class_sites], rtol=RTOL, atol=ATOL)

    # 4. ContigEvidence with counts=None (positions present) + fixed read-model fallback (applied=False).
    read_model_applied["flag"] = False
    ev_no_counts = _FakeEvidence("c1", tuple("abcd"), raw_gl, np.ones((n_samples, n_sites), bool), "p", loo, positions, None)
    wrapped_fixed = refit_records.missed_evidence(store, manifest, "c1", ev_no_counts)
    assert calls["open_arrays"] == 2 and calls["load_arrays"] == 1  # positions reused, counts opened via open_arrays
    fb_model = fixed_model(0.02, n_samples)
    err_f, het_f = fb_model.error_and_heterozygote()
    direct_fb = site_class_likelihoods(
        counts[:, class_sites], loo[:, class_sites].astype(np.float64), class_weights,
        err_f, het_f, fb_model.heterozygote_inverse_concentration, conv_grid, mis_grid,
    )
    assert_allclose(wrapped_fixed.likelihoods.gather(slice(None), class_sites), direct_fb, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("fr09")
def test_swap_negate_site_miss_mirrors_class_weights_without_mutating_input():
    """tests/support/swap.py:_negate_site_miss mirrors class_weights columns 1..Gc <-> 1+Gc..2*Gc on every contig,
    negates rates, swaps direction_sites, and does not mutate the input document."""
    import copy
    import sys
    from pathlib import Path

    tests_dir = str(Path(__file__).resolve().parents[2])
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from support.swap import _negate_site_miss

    doc = {
        "conversion_grid": [0.1, 0.2, 0.3],
        "misfit_grid": [0.1, 0.2],
        "direction_sites": [7, 2],
        "contigs": {
            "c1": {
                "sites": [10, 20],
                "rates": [0.8, -0.6],
                "class_sites": [5, 15],
                "class_weights": [
                    [0.01, 0.10, 0.20, 0.30, 0.04, 0.05, 0.06, 0.11, 0.13],
                    [0.02, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.40, 0.58],
                ],
            },
            "c2": {
                "sites": [],
                "rates": [],
                "class_sites": [],
                "class_weights": [],
            },
        },
    }
    before = copy.deepcopy(doc)
    swapped = _negate_site_miss(doc)
    assert doc == before  # input untouched
    assert swapped["direction_sites"] == [2, 7]
    assert swapped["contigs"]["c1"]["rates"] == [-0.8, 0.6]
    assert swapped["contigs"]["c1"]["class_weights"][0] == [0.01, 0.04, 0.05, 0.06, 0.10, 0.20, 0.30, 0.11, 0.13]
    assert swapped["contigs"]["c1"]["class_weights"][1] == [0.02, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.40, 0.58]
    assert swapped["contigs"]["c2"]["class_weights"] == []
    # Involution: negating twice restores the original document.
    assert _negate_site_miss(swapped) == before

