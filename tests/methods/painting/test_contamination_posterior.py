"""QC A reads the painted genotype from the label pair posterior (4.36): genotype laws, soft abstention, the mixture."""

from types import SimpleNamespace

import numpy as np

from haplotype_reconstruction.science.painting import contamination as model
from haplotype_reconstruction.science.painting.parameters import CONTAMINATION_ALPHA_FLOOR

# Continuous comparisons: rtol 1e-9 sits far above float64 rounding of these sums and far below any meaningful scale.
RTOL = 1e-9


def _painting(named, pair_states, pair_masses, bin_sizes, positions):
    """Duck-typed painting with one component: classes' named alleles int8 [C, L], BACKGROUND = C."""
    starts = np.concatenate(([0], np.cumsum(bin_sizes)[:-1]))
    component = SimpleNamespace(
        bins=SimpleNamespace(n_bins=len(bin_sizes), starts=starts, stops=starts + np.asarray(bin_sizes)),
        states=SimpleNamespace(positions=np.asarray(positions), named_alleles=np.asarray(named, dtype=np.int8)),
        pair_states=np.asarray(pair_states, dtype=np.uint8),
        pair_masses=np.asarray(pair_masses, dtype=np.float32),
    )
    return SimpleNamespace(sample_ids=[f"s{i}" for i in range(len(pair_states))], components=[component])


def _two_class_painting():
    # classes 0 and 1 (BACKGROUND = 2) over four sites in two bins; class 0 uncalled at site 3
    named = [[0, 1, 1, -1], [1, 1, 0, 0]]
    pair_states = [[[[0, 1], [0, 0], [2, 1], [1, 1]], [[0, 1], [1, 1], [0, 2], [0, 0]]]]
    pair_masses = [[[0.6, 0.25, 0.1, 0.03], [0.5, 0.3, 0.15, 0.04]]]
    return _painting(named, pair_states, pair_masses, (2, 2), positions=[100, 200, 300, 400])


def test_laws_sum_named_pairs_and_leave_the_rest_unnamed():
    painting = _two_class_painting()
    positions = np.array([50, 100, 200, 300, 400])  # 50 lies outside the painting
    laws = model.painted_genotype_laws(painting, positions)
    expected = np.zeros((1, 5, 3))
    # bin 0, site 100: (0,1) -> 0+1 = 1 (0.6); (0,0) -> 0 (0.25); BACKGROUND pair unnamed; (1,1) -> 2 (0.03)
    expected[0, 1] = [0.25, 0.6, 0.03]
    # site 200: (0,1) -> 2; (0,0) -> 2; (1,1) -> 2
    expected[0, 2] = [0.0, 0.0, 0.88]
    # bin 1, site 300: (0,1) -> 1 (0.5); (1,1) -> 0 (0.3); BACKGROUND unnamed; (0,0) -> 2 (0.04)
    expected[0, 3] = [0.3, 0.5, 0.04]
    # site 400: class 0 uncalled, so only (1,1) names a genotype
    expected[0, 4] = [0.3, 0.0, 0.0]
    np.testing.assert_allclose(laws, expected, rtol=1e-6, atol=1e-7)  # float32 masses
    assert (laws.sum(axis=2) <= 1.0 + 1e-6).all()


def test_laws_are_equivariant_under_the_allele_swap():
    painting = _two_class_painting()
    positions = np.array([100, 200, 300, 400])
    laws = model.painted_genotype_laws(painting, positions)
    reversed_laws = model.painted_genotype_laws(painting, positions, search_alleles_reversed=True)
    np.testing.assert_array_equal(reversed_laws, laws[..., ::-1])  # the same float32 values, permuted


def test_law_entries_below_the_float32_resolution_of_the_named_mass_name_nothing():
    # v4.52.0 D08-10: float64 accumulation preserves small positive minor masses without float32 ULP zeroing,
    # while genuinely zero minor mass leaves a one-dosage site.
    named = [[0], [1]]
    for minor, kept in ((0.0, False), (1e-10, True), (1e-6, True)):
        painting = _painting(named, [[[[0, 0], [0, 1], [2, 2], [2, 2]]]], [[[1.0 - minor, minor, 0.0, 0.0]]], (1,),
                             positions=[100])
        law = model.painted_genotype_laws(painting, np.array([100]))[0, 0]
        assert law[0] > 0.999
        assert (law[1] > 0) == kept
        _, _, soft = model.population_cells(np.array([3]), np.array([6]), law[None, :], np.array([0.4]))
        assert len(soft.bins) == int(kept)


def _reference_laws(painting, positions):
    """The law by array operations, pair slot by pair slot (the reference for the law kernel)."""
    out = np.zeros((len(painting.sample_ids), len(positions), 3), dtype=np.float32)
    for component in painting.components:
        named = np.asarray(component.states.named_alleles)
        alleles = np.vstack([named, np.full((1, named.shape[1]), -1, dtype=np.int8)])
        site_bin = np.repeat(np.arange(component.bins.n_bins), component.bins.stops - component.bins.starts)
        columns = np.searchsorted(positions, component.states.positions)
        hit = (columns < len(positions)) & (positions[np.minimum(columns, len(positions) - 1)]
                                            == component.states.positions)
        sites = np.arange(len(site_bin))
        for row in range(len(painting.sample_ids)):
            law = np.zeros((len(site_bin), 3), dtype=np.float32)
            for p in range(component.pair_masses.shape[2]):
                a = alleles[component.pair_states[row, site_bin, p, 0], sites]
                b = alleles[component.pair_states[row, site_bin, p, 1], sites]
                mass = component.pair_masses[row, site_bin, p]
                for g in range(3):
                    law[:, g] += np.where((a >= 0) & (b >= 0) & (a + b == g), mass, np.float32(0.0))
            weight = law[:, 0] + law[:, 1] + law[:, 2]
            law[(weight[:, None] + law) == weight[:, None]] = 0.0
            out[row, columns[hit]] = law[hit]
    return out


def test_law_kernel_matches_the_array_reference():
    rng = np.random.default_rng(11)
    n_samples, n_classes, bin_sizes = 5, 6, (3, 1, 4, 2)
    n_sites = sum(bin_sizes)
    named = rng.choice([-1, 0, 1], (n_classes, n_sites), p=[0.1, 0.45, 0.45])
    pair_states = rng.integers(0, n_classes + 1, (n_samples, len(bin_sizes), 4, 2))  # BACKGROUND = n_classes
    masses = rng.dirichlet(np.ones(5), (n_samples, len(bin_sizes)))[..., :4]  # the fifth share is the remainder
    masses[0, 0] = [1.0 - 1e-10, 1e-10, 0.0, 0.0]  # an unresolved entry
    positions = np.arange(n_sites) * 10 + 100
    painting = _painting(named, pair_states, masses, bin_sizes, positions)
    query = np.concatenate(([5], positions[::2], [10_000]))  # with positions outside the painting
    # float32 probability sums: rtol=1e-6, atol=1e-7 is above float32 rounding and far below any meaningful law shift.
    np.testing.assert_allclose(model.painted_genotype_laws(painting, query), _reference_laws(painting, query), rtol=1e-6, atol=1e-7)


def test_mixture_matches_the_direct_site_sum():
    # read cells shared by several sites, and one deep site whose named genotypes underflow against the unnamed one
    rng = np.random.default_rng(13)
    m = 300
    bins = rng.integers(0, 4, m)
    depth = rng.integers(1, 4, m).astype(float)
    alt = rng.binomial(depth.astype(int), 0.4).astype(float)
    law = rng.dirichlet(np.ones(3), m) * rng.uniform(0.3, 1.0, (m, 1))
    law[rng.random((m, 3)) < 0.3] = 0.0
    law[law.sum(axis=1) == 0, 1] = 0.5
    bins[0], alt[0], depth[0], law[0] = 1, 1200.0, 1200.0, [0.7, 0.3, 0.0]  # all ALT: genotype 2 unnamed
    p = np.clip(rng.uniform(0, 1, (3, model.Q_BINS)) ** 2, 1e-12, 1 - 1e-12)
    p[:, 1] = [1e-3, 0.5, 1 - 1e-3]
    log_f = alt[:, None] * np.log(p[:, bins].T) + (depth - alt)[:, None] * np.log1p(-p[:, bins].T)  # [m, 3]
    weight = law.sum(axis=1)
    top = np.where(law > 0, log_f, -np.inf).max(axis=1)
    terms = law * np.exp(np.minimum(log_f - top[:, None], 0.0))
    direct = (weight * (np.log(terms.sum(axis=1) / weight) + top)).sum()
    shares = terms * (weight / terms.sum(axis=1))[:, None]
    soft = model.SoftSites(bins, alt, depth, law)
    value, alt_cells, ref_cells = soft.posterior(p)
    np.testing.assert_allclose(value, direct, rtol=RTOL)
    for g in range(3):
        np.testing.assert_allclose(alt_cells[g], np.bincount(bins, shares[:, g] * alt, model.Q_BINS), rtol=RTOL,
                                   atol=1e-10)
        np.testing.assert_allclose(ref_cells[g], np.bincount(bins, shares[:, g] * (depth - alt), model.Q_BINS),
                                   rtol=RTOL, atol=1e-10)
    theta = np.array([2e-3, 0.45, 1 - 2e-3])
    log_f0 = alt[:, None] * np.log(theta) + (depth - alt)[:, None] * np.log1p(-theta)
    top0 = np.where(law > 0, log_f0, -np.inf).max(axis=1)
    terms0 = law * np.exp(np.minimum(log_f0 - top0[:, None], 0.0))
    np.testing.assert_allclose(soft.null_log_likelihood(theta),
                               (weight * (np.log(terms0.sum(axis=1) / weight) + top0)).sum(), rtol=RTOL)


def test_laws_for_selected_rows():
    painting = _two_class_painting()
    positions = np.array([100, 200, 300, 400])
    np.testing.assert_array_equal(model.painted_genotype_laws(painting, positions, rows=[0]),
                                  model.painted_genotype_laws(painting, positions))


def test_one_dosage_sites_are_weighted_cells():
    rng = np.random.default_rng(3)
    n_sites = 400
    genotype = rng.integers(0, 3, n_sites)
    weight = rng.choice([1.0, 0.5, 0.0], n_sites)
    law = np.zeros((n_sites, 3))
    law[np.arange(n_sites), genotype] = weight
    depth = rng.integers(0, 8, n_sites)
    alt = rng.binomial(depth, np.array([0.01, 0.5, 0.99])[genotype])
    q = rng.uniform(0, 1, n_sites)
    q[:5] = np.nan
    alt_cells, ref_cells, soft = model.population_cells(alt, depth, law, q)
    assert len(soft.bins) == 0
    use = (weight > 0) & (depth > 0) & np.isfinite(q)
    cell = genotype[use] * model.Q_BINS + model.q_bin(q[use])
    w = weight[use]
    np.testing.assert_allclose(alt_cells.ravel(), np.bincount(cell, w * alt[use], 3 * model.Q_BINS), rtol=RTOL)
    np.testing.assert_allclose(ref_cells.ravel(), np.bincount(cell, w * (depth - alt)[use], 3 * model.Q_BINS),
                               rtol=RTOL)


def test_mixture_of_a_one_dosage_law_is_the_cell_likelihood():
    rng = np.random.default_rng(5)
    m = 50
    genotype = rng.integers(0, 3, m)
    weight = rng.uniform(0.2, 1.0, m)
    law = np.zeros((m, 3))
    law[np.arange(m), genotype] = weight
    bins = rng.integers(0, model.Q_BINS, m)
    depth = rng.integers(1, 10, m).astype(float)
    alt = rng.binomial(depth.astype(int), 0.3).astype(float)
    p = rng.uniform(0.01, 0.99, (3, model.Q_BINS))
    soft = model.SoftSites(bins, alt, depth, law)
    site_p = p[genotype, bins]
    cells = (weight * (alt * np.log(site_p) + (depth - alt) * np.log1p(-site_p))).sum()
    np.testing.assert_allclose(soft.log_likelihood(p), cells, rtol=RTOL)


def _clean_split_library(rng, alpha, n_sites=6000, depth=12):
    """A library whose painted law splits every site between hom-REF and het (0.5 each); reads from the true genotype
    (drawn from the law) with own error 0.002 and a share alpha from the cohort frequency q."""
    q = rng.uniform(0.05, 0.95, n_sites)
    genotype = rng.integers(0, 2, n_sites)
    theta = np.array([0.002, 0.5, 0.998])[genotype]
    alt = rng.binomial(depth, (1 - alpha) * theta + alpha * q)
    law = np.tile([0.5, 0.5, 0.0], (n_sites, 1))
    return alt, np.full(n_sites, depth), law, q


def _plug_in_cells(alt, depth, law, q):
    b = model.q_bin(q)
    alt_cells = np.stack([np.bincount(b, law[:, g] * alt, model.Q_BINS) for g in range(3)])
    ref_cells = np.stack([np.bincount(b, law[:, g] * (depth - alt), model.Q_BINS) for g in range(3)])
    return alt_cells, ref_cells


def test_split_law_does_not_look_like_contamination():
    """The mixture is the marginal likelihood over the painted genotype: a clean library with uncertain genotypes fits
    alpha below the floor, where the plug-in (each site's reads split over its law's cells) reads het reads in the
    hom-REF cell as foreign."""
    alt, depth, law, q = _clean_split_library(np.random.default_rng(11), alpha=0.0)
    cells_alt, cells_ref, soft = model.population_cells(alt, depth, law, q)
    assert len(soft.bins) == len(alt) and not cells_alt.any()
    mixture = model.fit_population(cells_alt, cells_ref, 0.5, soft)
    plug = model.fit_population(*_plug_in_cells(alt, depth, law, q), 0.5)
    assert mixture.alpha < CONTAMINATION_ALPHA_FLOOR / 2
    # The plug-in's hom-REF cell holds the het sites' ALT reads: half the reads of half its sites. With the own
    # error continuous (4.50) that reads as an own error of a quarter (4.49, own error capped at 2 %: as more than
    # 10 % foreign reads); either way the plug-in misreads a clean library.
    assert max(plug.alpha, plug.error) > 0.1


def test_em_reaches_the_maximum_of_the_marginal_likelihood():
    """EM over the soft sites' genotypes ends at the maximum of the marginal likelihood: no point of a dense own-error
    grid crossed with a fine alpha grid around the fit beats it."""
    rng = np.random.default_rng(23)
    alt, depth, law, q = _clean_split_library(rng, alpha=0.03, n_sites=3000)
    law[:1000] = [0.9, 0.1, 0.0]  # mix concentrated and even laws
    alt_cells, ref_cells, soft = model.population_cells(alt, depth, law, q)
    centres = model.Q_CENTRES

    def marginal(alpha, error):
        theta = model.own_probabilities(error, 0.5)[:, None]
        p = np.clip((1 - alpha) * theta + alpha * centres[None, :], 1e-12, 1 - 1e-12)
        return float((alt_cells * np.log(p) + ref_cells * np.log1p(-p)).sum()) + soft.log_likelihood(p)

    em = model.fit_population(alt_cells, ref_cells, 0.5, soft)
    assert em.alpha > 0.01
    # the fit reports the marginal likelihood at its own alpha and error (rtol 1e-9: the same sums, another order)
    np.testing.assert_allclose(em.log_likelihood, marginal(em.alpha, em.error), rtol=1e-9)
    alphas = np.union1d(np.linspace(*model.ALPHA_BOUNDS, 26), np.linspace(max(0.0, em.alpha - 0.005), em.alpha + 0.005, 41))
    errors = np.union1d(np.geomspace(*model.ERROR_BOUNDS, 40), em.error * np.linspace(0.8, 1.25, 31))
    best = max(marginal(a, e) for e in errors for a in alphas)
    # no grid point beats the EM fit beyond its convergence (1e-3 log-likelihood units, an iterative fit)
    assert best <= em.log_likelihood + 1e-3
    # the alpha = 0 reference is the maximum over the own error: at least every point of a 0.5 %-spaced grid, and
    # within that grid's resolution of its best point (1e-3 log-likelihood units, far above the curvature x step^2)
    dense = max(marginal(0.0, e) for e in np.geomspace(*model.ERROR_BOUNDS, 2001))
    assert dense <= em.log_likelihood_null + 1e-6
    assert em.log_likelihood_null <= dense + 1e-3


def test_split_law_still_detects_contamination():
    alt, depth, law, q = _clean_split_library(np.random.default_rng(13), alpha=0.1)
    cells_alt, cells_ref, soft = model.population_cells(alt, depth, law, q)
    fit = model.fit_population(cells_alt, cells_ref, 0.5, soft)
    assert abs(fit.alpha - 0.1) < 0.02
    assert fit.zero_alpha_support > 100.0


def test_zero_alpha_reference_only_where_the_flag_reads_it():
    floor = CONTAMINATION_ALPHA_FLOOR
    for alpha in (0.002, 0.1):  # below and above the alpha floor, from which the zero-spread fallback reads it
        alt, depth, law, q = _clean_split_library(np.random.default_rng(17), alpha=alpha, n_sites=3000)
        cells_alt, cells_ref, soft = model.population_cells(alt, depth, law, q)
        full = model.fit_population(cells_alt, cells_ref, 0.5, soft)
        skipped = model.fit_population(cells_alt, cells_ref, 0.5, soft, support_from=floor)
        # the same arithmetic up to the reference, so the fitted values agree exactly
        assert (skipped.alpha, skipped.error, skipped.log_likelihood, skipped.log_likelihood_null) == (
            full.alpha, full.error, full.log_likelihood, full.log_likelihood_null)
        assert skipped.zero_alpha_support == (full.zero_alpha_support if full.alpha >= floor else 0.0)


def test_donor_frequency_mixes_the_named_law_and_the_posterior():
    rng = np.random.default_rng(17)
    n_sites = 30
    gl = rng.dirichlet(np.ones(3), n_sites)
    background = rng.uniform(0.0, 1.0, n_sites)
    leave_one_out = rng.uniform(0.05, 0.95, n_sites)
    law = rng.dirichlet(np.ones(3), n_sites)
    weight = rng.uniform(0.0, 1.0, n_sites)

    def frequency(law_d):
        return model.donor_frequency(law_d, 0.003, gl, leave_one_out, background, epsilon=0.01, allele_misread=0.0)

    phi = model.donor_probabilities(0.003)
    np.testing.assert_allclose(frequency(law), law @ phi, rtol=RTOL)  # fully named: no posterior term
    unnamed = frequency(np.zeros((n_sites, 3)))
    np.testing.assert_allclose(frequency(law * weight[:, None]), weight * (law @ phi) + (1 - weight) * unnamed,
                               rtol=RTOL)


def test_donor_cells_are_expected_products_of_the_two_laws():
    rng = np.random.default_rng(19)
    n, n_sites = 5, 40
    laws = rng.dirichlet(np.ones(4), (n, n_sites))[..., :3]  # each law leaves some mass unnamed
    depth = rng.integers(0, 9, (n, n_sites))
    alt = rng.binomial(depth, 0.4)
    components = model.law_components(laws)
    alt_cells, ref_cells = model.donor_cell_rows(alt, depth, components, 1, 4)
    expected_alt = np.einsum("il,ilg,jlh->ijgh", alt[1:4], laws[1:4], laws)
    expected_ref = np.einsum("il,ilg,jlh->ijgh", depth[1:4] - alt[1:4], laws[1:4], laws)
    # Contraction over 40 sites: well above float64 ULP/FMA drift and far below any meaningful read count.
    np.testing.assert_allclose(alt_cells, expected_alt, rtol=RTOL, atol=1e-10)
    np.testing.assert_allclose(ref_cells, expected_ref, rtol=RTOL, atol=1e-10)


def test_soft_sites_round_trip_through_the_cells_record(tmp_path):
    from haplotype_reconstruction.stages.painting.contamination import _soft_sites
    from haplotype_reconstruction.store.container import CheckpointFile
    from haplotype_reconstruction.store.protocol import publish, resume

    rng = np.random.default_rng(23)
    parts = []
    for n_sites in (40, 0, 25):  # a library with no split sites in between
        law = rng.dirichlet(np.ones(3), n_sites).astype(np.float32).astype(np.float64)
        depth = rng.integers(1, 30, n_sites).astype(np.float64)
        parts.append(model.SoftSites(rng.integers(0, model.Q_BINS, n_sites), rng.binomial(depth.astype(int), 0.3)
                                     .astype(np.float64), depth, law))
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    publish(file, "cells", "a" * 64, dict(
        soft_sites=np.asarray([len(s.bins) for s in parts], dtype=np.int64),
        soft_bins=np.concatenate([s.bins for s in parts]).astype(np.int16),
        soft_alt=np.concatenate([s.alt for s in parts]).astype(np.int32),
        soft_depth=np.concatenate([s.depth for s in parts]).astype(np.int32),
        soft_law=np.concatenate([s.law for s in parts]).astype(np.float32),
    ))
    restored = _soft_sites(resume(file, "cells", "a" * 64).payload)
    p = np.stack([np.full(model.Q_BINS, 0.01), np.full(model.Q_BINS, 0.45), np.full(model.Q_BINS, 0.98)])
    for before, after in zip(parts, restored, strict=True):
        assert len(after.bins) == len(before.bins)
        if not len(before.bins):
            continue
        # stored counts are integers and the law float32 values: the restored sites are the same numbers
        value, alt_cells, ref_cells = after.posterior(p)
        expected = before.posterior(p)
        assert value == expected[0]  # the same float64 inputs and operations
        np.testing.assert_array_equal(alt_cells, expected[1])
        np.testing.assert_array_equal(ref_cells, expected[2])
