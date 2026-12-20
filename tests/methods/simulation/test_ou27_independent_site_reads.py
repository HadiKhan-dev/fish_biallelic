"""OU27: the independent-site read sampler (docs/methods/simulation.md#ou27).

The documented law, checked by statistics over many cells with stated tolerances (moments, conditional on the drawn
shared factors), by exact draw-order references built from the documented streams, and by the structural
statements (block invariance, zero rates draw nothing, losses at the end of each sample's stream).
"""

import tomllib
from dataclasses import replace
from importlib import resources

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.random import stream
from haplotype_reconstruction.simulation.design import ReadModel
from haplotype_reconstruction.simulation.reads import read_inputs, read_rows
from tests.methods.simulation._builders import conditional_residuals, constant_haplotypes, sample_counts

pytestmark = pytest.mark.method_unit("ou27")


def _random_haplotypes(seed, samples, sites):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, (samples, sites)).astype(np.int8), rng.integers(0, 2, (samples, sites)).astype(np.int8))


LAWS = [
    # (depth_cv, site_depth_cv, site_depth_window_bp, count_dispersion, site_loss_fraction)
    (0.0, 0.0, 0, 0.0, 0.0),
    (0.0, 0.0, 0, 1.0, 0.0),
    (0.3, 0.5, 0, 0.4, 0.0),
    (0.3, 0.5, 1000, 0.0, 0.3),
]


@pytest.mark.parametrize("depth_cv,site_cv,window,alpha,loss", LAWS)
def test_conditional_depth_is_poisson_gamma_at_d_a_b(depth_cv, site_cv, window, alpha, loss):
    # mu_si = d A_s B_i with the drawn sample and site factors (no dropout): E[D] = mu, Var(D) = mu + alpha mu^2.
    samples, sites, depth = 200, 2000, 4.0
    h0, h1 = _random_haplotypes(5, samples, sites)
    positions = 1 + 101 * np.arange(sites, dtype=np.int64)
    model = ReadModel(
        depth_cv=depth_cv, site_depth_cv=site_cv, site_depth_window_bp=window, count_dispersion=alpha,
        site_loss_fraction=loss,
    )
    inputs, counts = sample_counts(h0, h1, positions, depth, model, seed=31)
    site = np.ones(sites) if inputs.site_factor is None else inputs.site_factor
    mu = depth * inputs.factor[:, None] * site[None, :]
    mean, variance = conditional_residuals(counts.sum(axis=2), mu, alpha)
    # 400k cells: the mean residual's sd is ~0.002 and the variance residual's ~0.006 at alpha = 1; the bounds are
    # several sd wide and far below a wrong law (a missing factor or a wrong dispersion moves them by >= 0.1).
    assert abs(mean) < 0.012
    assert abs(variance) < 0.04


def test_gamma_poisson_zero_probability_and_marginal_moments():
    # Integrating G gives the negative binomial: P(D = 0) = (1 + alpha mu)^(-1/alpha), Var = mu + alpha mu^2.
    samples, sites, depth, alpha = 200, 2000, 3.0, 0.5
    h0, h1 = constant_haplotypes(samples, sites, 0, 0)
    positions = 1 + 13 * np.arange(sites, dtype=np.int64)
    _, counts = sample_counts(h0, h1, positions, depth, ReadModel(count_dispersion=alpha), seed=7)
    d = counts.sum(axis=2)
    # 400k independent cells: sd of the zero share ~0.0005, of the mean ~0.004, of the variance ~0.3 %.
    assert np.mean(d == 0) == pytest.approx((1 + alpha * depth) ** (-1 / alpha), abs=0.003)
    assert d.mean() == pytest.approx(depth, abs=0.02)
    assert d.var() == pytest.approx(depth + alpha * depth**2, rel=0.03)


def test_shared_site_factor_law_windows_and_order():
    # B = exp(Z - s^2/2), Z ~ N(0, s^2), s^2 = log(1 + cv^2): mean one, CV = cv; one draw per occupied window
    # keyed by floor(position / width), shared by every sample.
    cv, width = 0.5, 1000
    positions = np.sort(np.random.default_rng(3).choice(200_000_000, size=200_000, replace=False)).astype(np.int64)
    model = ReadModel(site_depth_cv=cv, site_depth_window_bp=width)
    h = np.zeros((1, len(positions)), np.int8)
    inputs = read_inputs(h, h, positions, 1.0, model, np.random.default_rng(17))
    windows, inverse = np.unique(positions // width, return_inverse=True)
    reference_rng = np.random.default_rng(17)
    # Exactly one parent-stream draw. Repeating on one site per physical
    # window must give the same factors, regardless of window occupancy.
    reference_rng.integers(0, 2**63)
    sparse = np.zeros((1, len(windows)), np.int8)
    reference = read_inputs(sparse, sparse, windows * width, 1.0, model, np.random.default_rng(17))
    np.testing.assert_allclose(inputs.site_factor, reference.site_factor[inverse], rtol=1e-9, atol=1e-10)
    # The seed of the per-sample streams is the next draw of the contig stream.
    assert inputs.seed == int(reference_rng.integers(0, 2**63))
    per_window = inputs.site_factor[np.r_[True, np.diff(inverse) != 0]]
    # ~180k windows: sd of the mean ~0.0012, of the CV estimate ~0.003.
    assert per_window.mean() == pytest.approx(1.0, abs=0.006)
    assert per_window.std() / per_window.mean() == pytest.approx(cv, abs=0.015)
    # Windows are anchored at bp zero: 999 and 1000 lie in different windows, 1000 and 1999 in the same one.
    edge = read_inputs(
        np.zeros((1, 4), np.int8), np.zeros((1, 4), np.int8), np.array([999, 1000, 1999, 2000], np.int64), 1.0,
        model, np.random.default_rng(1),
    ).site_factor
    assert edge[0] != edge[1] and edge[1] == edge[2] and edge[2] != edge[3]


def test_sample_factors_are_normalised_lognormal_drawn_first():
    cv, samples = 0.3, 20_000
    h = np.zeros((samples, 1), np.int8)
    inputs = read_inputs(h, h, np.array([10], np.int64), 1.0, ReadModel(depth_cv=cv), np.random.default_rng(23))
    # Normalised to sample mean one by construction (division by the mean): only rounding remains.
    assert inputs.factor.mean() == pytest.approx(1.0, rel=1e-9)
    # sd of the CV estimate over 20k lognormal draws ~0.002.
    assert inputs.factor.std() == pytest.approx(cv, abs=0.01)
    sigma = np.sqrt(np.log1p(cv**2))
    reference_rng = np.random.default_rng(23)
    reference = reference_rng.lognormal(-sigma**2 / 2, sigma, size=samples)
    np.testing.assert_allclose(inputs.factor, reference / reference.mean(), rtol=1e-9)
    assert inputs.seed == int(reference_rng.integers(0, 2**63))


@pytest.mark.parametrize(
    "off",
    [
        dict(site_depth_cv=0.0, site_depth_window_bp=1000),
        dict(count_dispersion=0.0),
        dict(region_depth_cv=0.0, region_depth_window_bp=4000),
        dict(site_loss_fine_fraction=0.0, site_loss_fine_window_bp=300),
        dict(uncalled_base_probability=0.0),
    ],
)
def test_zero_settings_consume_no_draws(off):
    # Site CV zero (whatever the window), alpha zero, regional CV zero and a zero uncalled rate draw nothing:
    # the counts equal those of the default model on the same streams.
    h0, h1 = _random_haplotypes(2, 12, 300)
    positions = 1 + 97 * np.arange(300, dtype=np.int64)
    base = ReadModel(depth_cv=0.2)
    a = sample_counts(h0, h1, positions, 3.0, base, seed=4)[1]
    b = sample_counts(h0, h1, positions, 3.0, replace(base, **off), seed=4)[1]
    np.testing.assert_array_equal(a, b)


def test_allele_counts_are_binomial_in_the_genotype_classes():
    # ALT ~ Binomial(D, p_g), p = (error_rate, heterozygote_alt_probability, 1 - error_rate).
    samples, sites, error, het = 150, 3000, 0.03, 0.4
    h0, h1 = _random_haplotypes(8, samples, sites)
    positions = 1 + 7 * np.arange(sites, dtype=np.int64)
    model = ReadModel(error_rate=error, heterozygote_alt_probability=het)
    _, counts = sample_counts(h0, h1, positions, 5.0, model, seed=12)
    dosage = h0.astype(int) + h1
    depth, alt = counts.sum(axis=2), counts[:, :, 1]
    for genotype, p in enumerate((error, het, 1 - error)):
        mask = dosage == genotype
        n, a = depth[mask].sum(), alt[mask].sum()
        # >= 0.5M reads per class: sd of the ALT share <= 0.0007.
        assert a / n == pytest.approx(p, abs=0.004)
        # Binomial dispersion given depth: sum (a - D p)^2 / sum D p (1 - p) ~ 1 (sd ~0.004).
        dispersion = ((alt[mask] - depth[mask] * p) ** 2).sum() / (depth[mask] * p * (1 - p)).sum()
        assert dispersion == pytest.approx(1.0, abs=0.03)


def test_dropout_tract_and_depth_in_expectation():
    # w = floor(L dropout_fraction) adjacent sites per sample have no reads; mu = d A B / (1 - w/L) elsewhere, so the
    # depth stays d in expectation over the contig.
    samples, sites, depth, fraction = 200, 2000, 4.0, 0.1
    width = int(sites * fraction)
    h0, h1 = constant_haplotypes(samples, sites, 0, 1)
    positions = 1 + 11 * np.arange(sites, dtype=np.int64)
    _, counts = sample_counts(h0, h1, positions, depth, ReadModel(dropout_fraction=fraction), seed=3)
    d = counts.sum(axis=2)
    zero = np.cumsum(np.c_[np.zeros(samples), d == 0], axis=1)
    runs = zero[:, width:] - zero[:, :-width]
    assert np.all(runs.max(axis=1) == width)
    # 400k cells: sd of the mean ~0.005.
    assert d.mean() == pytest.approx(depth, abs=0.03)
    outside_zero_share = (np.mean(d == 0) - fraction) / (1 - fraction)
    assert outside_zero_share == pytest.approx(np.exp(-depth / (1 - fraction)), abs=0.002)


@pytest.mark.parametrize("read_length", [0, 150])
def test_uncalled_bases_thin_counts_at_the_end_of_each_stream(read_length):
    # Binomial losses come last in each sample's stream: the counts at p > 0 thin exactly the counts at p = 0, with
    # called depth (1 - p) times covering depth and unchanged allele probabilities given a call.
    p = 0.3
    h0, h1 = _random_haplotypes(4, 80, 1500)
    positions = 1 + 23 * np.arange(1500, dtype=np.int64)
    base = ReadModel(read_length_bp=read_length, error_rate=0.05)
    full = sample_counts(h0, h1, positions, 4.0, base, seed=9)[1]
    thinned = sample_counts(h0, h1, positions, 4.0, replace(base, uncalled_base_probability=p), seed=9)[1]
    assert np.all(thinned <= full)
    # ~480k reads: sd of the called share ~0.0007; of the ALT share difference ~0.001.
    assert thinned.sum() / full.sum() == pytest.approx(1 - p, abs=0.005)
    assert thinned[:, :, 1].sum() / thinned.sum() == pytest.approx(full[:, :, 1].sum() / full.sum(), abs=0.005)


@pytest.mark.parametrize(
    "model",
    [
        ReadModel(depth_cv=0.3, site_depth_cv=0.4, count_dispersion=0.3, dropout_fraction=0.05),
        ReadModel(read_length_bp=150, depth_cv=0.3, site_depth_cv=0.4, count_dispersion=0.3, reference_bias=0.2),
        ReadModel(read_length_bp=150, region_depth_cv=0.2, region_depth_window_bp=2000, uncalled_base_probability=0.1),
    ],
    ids=["sites", "fragments", "fragments-regional"],
)
def test_sample_blocks_give_the_same_counts(model):
    # Each sample draws from its own stream, so any partition of the samples into blocks gives the same counts.
    h0, h1 = _random_haplotypes(6, 11, 400)
    positions = 1 + 41 * np.arange(400, dtype=np.int64)
    inputs = read_inputs(h0, h1, positions, 3.0, model, np.random.default_rng(5))
    whole = read_rows(inputs, 0, 11)
    blocks = np.concatenate([read_rows(inputs, a, b) for a, b in ((0, 3), (3, 4), (4, 11))])
    np.testing.assert_array_equal(whole, blocks)
    np.testing.assert_array_equal(read_rows(inputs, 7, 9), whole[7:9])


def test_per_sample_draw_order_follows_the_documented_stream():
    # Each sample draws, from simulation.sample_reads(seed, index): gamma factors over its sites, Poisson depths,
    # then the class binomials in class order (an empty class draws nothing); the dropout tract start comes from
    # the isolated dropout stream simulation.read_batch(seed, index, key=0) so width 0->1 never shifts rng.
    samples, sites, depth = 4, 120, 3.0
    alpha, fraction, error, het = 0.4, 0.1, 0.02, 0.5
    h0, h1 = _random_haplotypes(1, samples, sites)
    h0[2], h1[2] = 0, 0  # a sample whose heterozygote and hom-ALT classes are empty
    positions = 1 + 50 * np.arange(sites, dtype=np.int64)
    model = ReadModel(count_dispersion=alpha, dropout_fraction=fraction, error_rate=error)
    inputs, counts = sample_counts(h0, h1, positions, depth, model, seed=77)
    width = int(sites * fraction)
    for i in range(samples):
        g = stream("simulation.sample_reads", seed=inputs.seed, index=i)
        lam = np.full(sites, depth * inputs.factor[i] / (1 - width / sites))
        lam = lam * g.gamma(1 / alpha, alpha, size=sites)
        d = g.poisson(lam)
        drop_rng = stream("simulation.read_batch", seed=inputs.seed, index=i, key=0)
        start = int(drop_rng.integers(0, sites - width + 1))
        d[start : start + width] = 0
        dosage = h0[i].astype(int) + h1[i]
        alt = np.zeros(sites, np.int64)
        for genotype, p in enumerate((error, het, 1 - error)):
            mask = dosage == genotype
            if mask.any():
                alt[mask] = g.binomial(d[mask], p)
        np.testing.assert_array_equal(counts[i], np.stack((d - alt, alt), axis=-1))


def test_site_loss_mean_and_impaired_share():
    # An impaired window (probability f1) keeps a Uniform(0, 1) share of its reads; fine windows act independently,
    # multiplying: E[B] = (1 - f1 / 2)(1 - f2 / 2) with no renormalisation.
    f1, f2 = 0.3, 0.2
    positions = np.sort(np.random.default_rng(4).choice(400_000_000, size=300_000, replace=False)).astype(np.int64)
    h = np.zeros((1, len(positions)), np.int8)
    coarse = ReadModel(site_loss_fraction=f1, site_depth_window_bp=1000)
    factor = read_inputs(h, h, positions, 1.0, coarse, np.random.default_rng(8)).site_factor
    per_window = factor[np.r_[True, np.diff(positions // 1000) != 0]]
    impaired = per_window < 1
    # ~260k windows: sd of the impaired share ~0.0009, of the retained mean ~0.001.
    assert impaired.mean() == pytest.approx(f1, abs=0.005)
    assert per_window[impaired].mean() == pytest.approx(0.5, abs=0.005)
    assert np.all((per_window > 0) & (per_window <= 1))
    both = replace(coarse, site_loss_fine_fraction=f2, site_loss_fine_window_bp=300)
    factor = read_inputs(h, h, positions, 1.0, both, np.random.default_rng(8)).site_factor
    assert factor.mean() == pytest.approx((1 - f1 / 2) * (1 - f2 / 2), abs=0.006)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(read_length_bp=150, heterozygote_alt_probability=0.6),
        dict(long_read_mean_bp=3000.0, heterozygote_alt_probability=0.45),
        dict(heterozygote_alt_probability=0.0),
        dict(uncalled_base_probability=1.5),
        dict(long_read_mean_bp=3000.0, uncalled_base_probability=0.1),
        dict(site_loss_fine_fraction=0.1),
        dict(region_depth_cv=0.1),
        dict(count_dispersion=-0.1),
        dict(site_depth_cv=float("nan")),
        dict(dropout_fraction=1.0),
        dict(foreign_read_share=0.1),
        dict(reference_bias=0.1),
        dict(error_rate=0.0),
    ],
)
def test_refused_read_models(kwargs):
    with pytest.raises(SettingsError):
        ReadModel(**kwargs)


def test_heterozygote_balance_belongs_to_the_independent_site_sampler():
    assert ReadModel(heterozygote_alt_probability=0.45).heterozygote_alt_probability == 0.45


def _preset(name):
    text = resources.files("haplotype_reconstruction.interface.settings").joinpath("presets", name).read_text()
    return tomllib.loads(text)["simulation"]["reads"]


def test_realistic_preset_expands_with_explicit_keys_winning(tmp_path):
    # The preset is expanded by the settings loader before mapping to ReadModel; explicit keys win, including
    # explicit zeros, and the resolved configuration records the expanded values.
    from haplotype_reconstruction.interface.settings.load import load_settings, settings_text
    from haplotype_reconstruction.stages.configure import simulation

    def configured(reads):
        return load_settings(
            options={
                "input": {"kind": "simulation", "contigs": ["tiny"]},
                "simulation": {"source": {"kind": "file", "file": str(tmp_path)}, "reads": reads},
            }
        )

    preset = _preset("realistic_reads.toml")
    config = configured({"preset": "realistic"})
    model = simulation(config).reads
    for key, value in preset.items():
        assert getattr(model, key) == value, key
    path = tmp_path / "resolved.toml"
    path.write_text(settings_text(config))
    assert simulation(load_settings(path)).reads == model
    explicit = simulation(configured({"preset": "realistic", "site_depth_cv": 0.0, "reference_bias": 0.0})).reads
    assert explicit.site_depth_cv == 0 and explicit.reference_bias == 0
    assert explicit.site_depth_window_bp == preset["site_depth_window_bp"]
