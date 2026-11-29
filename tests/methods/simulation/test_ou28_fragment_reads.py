"""OU28: the paired-end fragment read sampler (docs/methods/simulation.md#ou28).

Statistical checks of the documented law over many cells: conditional Poisson-gamma depth under envelope thinning,
fragment sharing of homologues, the homozygous error mask, and the read-level reference mapping loss
1 - exp(-reference_bias k^power) with a lost first mate leaving the overlap to the second.
"""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.simulation.design import ReadModel
from haplotype_reconstruction.simulation.reads import read_inputs, read_rows
from tests.methods.simulation._builders import conditional_residuals, constant_haplotypes, sample_counts

pytestmark = pytest.mark.method_unit("ou28")


@pytest.mark.parametrize(
    "site_cv,window,alpha",
    [(0.0, 0, 0.0), (0.5, 0, 0.0), (0.0, 0, 0.5), (0.5, 400, 0.3)],
)
def test_conditional_depth_is_poisson_gamma_under_thinning(site_cv, window, alpha):
    # Conditional depth at site i is Poisson(mu_i G_si), mu_i = d A_s B_i, whichever window a covering fragment
    # started in: the same negative-binomial marginal as OU27.
    samples, sites, depth = 100, 3000, 4.0
    h0, h1 = constant_haplotypes(samples, sites, 0, 1)
    positions = 1 + 37 * np.arange(sites, dtype=np.int64)
    model = ReadModel(read_length_bp=150, depth_cv=0.2, site_depth_cv=site_cv, site_depth_window_bp=window,
                      count_dispersion=alpha)
    inputs, counts = sample_counts(h0, h1, positions, depth, model, seed=21)
    site = np.ones(sites) if inputs.site_factor is None else inputs.site_factor
    mu = depth * inputs.factor[:, None] * site[None, :]
    mean, variance = conditional_residuals(counts.sum(axis=2), mu, alpha)
    # Each fragment covers ~8 sites, inflating the sd of the residuals ~3x over independent cells: mean residual
    # sd ~0.003, variance residual sd ~0.01. A thinning error (envelope not bounding the target, a lost factor) moves
    # them by >= 0.1.
    assert abs(mean) < 0.015
    assert abs(variance) < 0.05


def test_neighbouring_sites_share_fragments_and_homologues():
    # A fragment comes from one homologue and is read at every site it covers: at a heterozygote with haplotypes
    # 0 / 1 everywhere, the signed count ALT - REF of adjacent sites is strongly correlated; beyond the longest
    # fragment it is not. The independent-site sampler has no such dependence.
    samples, sites = 400, 120
    h0, h1 = constant_haplotypes(samples, sites, 0, 1)
    positions = np.r_[1 + 7 * np.arange(sites // 2), 100_000 + 2000 * np.arange(sites // 2)].astype(np.int64)
    model = ReadModel(read_length_bp=150, error_rate=1e-6)
    signed = np.diff(sample_counts(h0, h1, positions, 2.0, model, seed=5)[1], axis=2)[:, :, 0].astype(float)
    near = np.mean([np.corrcoef(signed[:, i], signed[:, i + 1])[0, 1] for i in range(sites // 2 - 1)])
    far = np.mean([np.corrcoef(signed[:, i], signed[:, i + 1])[0, 1] for i in range(sites // 2, sites - 1)])
    # Most fragments covering a site cover the next one 7 bp away: correlation ~0.9; far pairs: 0 +- 0.01.
    assert near > 0.7
    assert abs(far) < 0.03
    independent = np.diff(sample_counts(h0, h1, positions, 2.0, ReadModel(error_rate=1e-6), seed=5)[1], axis=2)
    independent = independent[:, :, 0].astype(float)
    assert abs(np.mean([np.corrcoef(independent[:, i], independent[:, i + 1])[0, 1] for i in range(59)])) < 0.03


def test_errors_act_on_homozygous_cells_only():
    samples, sites, error = 60, 2000, 0.1
    positions = 1 + 53 * np.arange(sites, dtype=np.int64)
    model = ReadModel(read_length_bp=150, error_rate=error)
    shares = []
    for v0, v1 in ((0, 0), (0, 1), (1, 1)):
        counts = sample_counts(*constant_haplotypes(samples, sites, v0, v1), positions, 3.0, model, seed=2)[1]
        shares.append(counts[:, :, 1].sum() / counts.sum())
    # ~360k reads per genotype; with fragment sharing the ALT share's sd is ~0.002.
    np.testing.assert_allclose(shares, [error, 0.5, 1 - error], atol=0.01)


def _mapping_loss_depths(model, positions, samples=80, depth=5.0, seed=3):
    """Mean depth of hom-REF and hom-ALT samples under the same model."""
    ref = sample_counts(*constant_haplotypes(samples, len(positions), 0, 0), positions, depth, model, seed)[1]
    alt = sample_counts(*constant_haplotypes(samples, len(positions), 1, 1), positions, depth, model, seed + 1)[1]
    return ref.sum(axis=2).mean(), alt.sum(axis=2).mean()


def test_mate_mapping_loss_law_single_alt_per_mate():
    # Fragments of exactly 600 bp with 150 bp mates and sites 2 kb apart: every covered site lies under exactly one
    # mate, whose k is 1 for a hom-ALT sample and 0 for hom-REF. A mate is lost with 1 - exp(-b k^p).
    b, depth = 0.5, 5.0
    positions = 1 + 2000 * np.arange(300, dtype=np.int64)
    model = ReadModel(read_length_bp=150, fragment_mean_bp=600, fragment_sd_bp=0, reference_bias=b,
                      reference_bias_power=3.0, error_rate=1e-6)
    ref, alt = _mapping_loss_depths(model, positions, depth=depth)
    # 120k expected reads per genotype: sd of each mean ~0.3 %.
    assert ref == pytest.approx(depth, rel=0.02)  # a read with no ALT allele is never lost
    assert alt / ref == pytest.approx(np.exp(-b), rel=0.03)


def test_mate_mapping_loss_power_counts_alt_alleles_under_the_mate():
    # Pairs of adjacent sites (1 bp apart) lie under one mate together except at its last base: k = 2 for all but
    # 1 of the 150 covering starts, so the hom-ALT retention is (149 exp(-b 2^p) + exp(-b)) / 150.
    b, p = 0.2, 2.0
    base = 1 + 2000 * np.arange(200, dtype=np.int64)
    positions = np.sort(np.r_[base, base + 1])
    model = ReadModel(read_length_bp=150, fragment_mean_bp=600, fragment_sd_bp=0, reference_bias=b,
                      reference_bias_power=p, error_rate=1e-6)
    ref, alt = _mapping_loss_depths(model, positions)
    expected = (149 * np.exp(-b * 2**p) + np.exp(-b)) / 150
    # Power 1 would give ~0.67 and power 2 gives ~0.45: the 3 % band separates them by > 10 sd.
    assert alt / ref == pytest.approx(expected, rel=0.03)


def test_lost_first_mate_leaves_the_overlap_to_the_second():
    # 200 bp fragments, 150 bp mates: the middle 100 bp are read by both mates but counted once (by the first, or by
    # the second when the first is lost). A hom-ALT site is kept with 1 - q in the single-mate parts and 1 - q^2 in
    # the overlap, q = 1 - exp(-b): ratio 0.5 (1 - q) + 0.5 (1 - q^2).
    b, depth = 0.5, 5.0
    positions = 1 + 2000 * np.arange(300, dtype=np.int64)
    model = ReadModel(read_length_bp=150, fragment_mean_bp=200, fragment_sd_bp=0, reference_bias=b, error_rate=1e-6)
    ref, alt = _mapping_loss_depths(model, positions, depth=depth)
    q = 1 - np.exp(-b)
    # No double counting of the overlap: hom-REF depth is d, not 1.5 d.
    assert ref == pytest.approx(depth, rel=0.02)
    # Dropping the overlap with a lost first mate would give 1 - q = 0.61 instead of 0.73.
    assert alt / ref == pytest.approx(0.5 * (1 - q) + 0.5 * (1 - q**2), rel=0.03)


def test_mapping_loss_depends_on_the_homologue_alt_density():
    # A heterozygote whose ALT homologue differs densely from the reference loses most ALT reads; at isolated sites
    # (one ALT allele per mate) the ALT share is exp(-b) / (1 + exp(-b)).
    b, p = 0.05, 2.0
    sparse = 1 + 2000 * np.arange(300, dtype=np.int64)
    dense = 1_000_000 + 5 * np.arange(300, dtype=np.int64)
    positions = np.r_[sparse, dense]
    h0, h1 = constant_haplotypes(80, len(positions), 0, 1)
    model = ReadModel(read_length_bp=150, fragment_mean_bp=600, fragment_sd_bp=0, reference_bias=b,
                      reference_bias_power=p, error_rate=1e-6)
    counts = sample_counts(h0, h1, positions, 5.0, model, seed=8)[1]
    share = counts[:, :, 1].sum(axis=0) / counts.sum(axis=(0, 2))
    # ~60k reads at the sparse sites: sd of the share ~0.004.
    assert share[:300].mean() == pytest.approx(np.exp(-b) / (1 + np.exp(-b)), abs=0.012)
    # 30 ALT alleles under a mate: hazard 0.05 x 900, every ALT read lost.
    assert share[300:].mean() < 0.02


def test_shared_hit_intensity_follows_min_target_not_an_unrelated_factor():
    # Thinning keeps a hit when the fragment's mark U < T_i / M_k: the intensity of hits shared by sites i and j is
    # the ordinary rate times min(T_i, T_j), whatever larger factor lies between them, and each site keeps mean d T_i.
    # Independent motifs (i, middle, j) 20 bp apart, 3 kb between motifs (beyond the longest fragment), of three
    # kinds: A (1, 8, 1) with a spike between i and j, B (1, 1, 1) and C (0.5, 1, 1).
    samples, motifs, depth = 20, 3600, 2.0
    base = 1 + 3000 * np.arange(motifs, dtype=np.int64)
    positions = np.sort(np.r_[base, base + 20, base + 40])
    kind = np.arange(motifs) % 3
    target = np.ones((motifs, 3))
    target[kind == 0, 1] = 8.0
    target[kind == 2, 0] = 0.5
    h0, h1 = constant_haplotypes(samples, len(positions), 0, 0)
    model = ReadModel(read_length_bp=150, site_depth_cv=0.3)  # turns the envelope path on; factors replaced below
    inputs = read_inputs(h0, h1, positions, depth, model, np.random.default_rng(13))
    counts = read_rows(replace(inputs, site_factor=target.reshape(-1)), 0, samples).sum(axis=2)
    counts = counts.reshape(samples, motifs, 3).astype(float)

    def pooled(k):
        return counts[:, kind == k, :].reshape(-1, 3)

    a, b, c = pooled(0), pooled(1), pooled(2)
    # 24k independent motif replicates per kind: sd of a mean at d = 2 ~0.009, of a covariance ~0.013.
    np.testing.assert_allclose([a[:, 0].mean(), b[:, 1].mean(), c[:, 2].mean()], depth, rtol=0.03)
    assert a[:, 1].mean() == pytest.approx(8 * depth, rel=0.03)
    assert c[:, 0].mean() == pytest.approx(0.5 * depth, rel=0.04)
    shared_b = np.cov(b[:, 0], b[:, 2])[0, 1]
    assert shared_b > 0.5 * depth  # most fragments covering i also cover j 40 bp away
    assert np.cov(a[:, 0], a[:, 2])[0, 1] == pytest.approx(shared_b, abs=0.1)
    assert np.cov(c[:, 0], c[:, 2])[0, 1] == pytest.approx(0.5 * shared_b, abs=0.1)


@pytest.mark.parametrize(
    "off",
    [
        dict(site_depth_cv=0.0, site_depth_window_bp=500, count_dispersion=0.0),
        dict(reference_bias=0.0, reference_bias_power=3.0),
        dict(duplicate_rate=0.0, foreign_read_share=0.0),
    ],
)
def test_effects_off_draw_nothing(off):
    # With site variation, dispersion, mapping bias, duplicates and foreign reads off, no gamma, envelope, retention,
    # loss or donor draws are made: the counts equal the plain sampler's.
    rng = np.random.default_rng(1)
    h0 = rng.integers(0, 2, (10, 400)).astype(np.int8)
    h1 = rng.integers(0, 2, (10, 400)).astype(np.int8)
    positions = 1 + 29 * np.arange(400, dtype=np.int64)
    base = ReadModel(read_length_bp=150, depth_cv=0.2)
    np.testing.assert_array_equal(
        sample_counts(h0, h1, positions, 3.0, base, seed=6)[1],
        sample_counts(h0, h1, positions, 3.0, replace(base, **off), seed=6)[1],
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(read_length_bp=150, reference_bias=0.1, reference_bias_window_bp=100),
        dict(read_length_bp=150, long_read_mean_bp=3000.0),
        dict(duplicate_rate=0.1),
        dict(long_read_mean_bp=3000.0, duplicate_rate=0.1),
        dict(read_length_bp=150, chimera_share=0.1),
        dict(read_length_bp=150, fragment_mean_bp=0.0),
        dict(read_length_bp=150.5),
        dict(read_length_bp=150, reference_bias_power=0.0, reference_bias=0.1),
    ],
)
def test_refused_fragment_models(kwargs):
    with pytest.raises(SettingsError):
        ReadModel(**kwargs)
