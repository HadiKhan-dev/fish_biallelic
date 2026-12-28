"""Check injected genotypes, emitting alleles and the post-mixture reports separately."""

import numpy as np
import pytest

from haploom.artefacts import Artefacts, inject, misread, validate_outliers


def _rng(*keys):
    return np.random.default_rng(list(repr(keys).encode()))


def _unexpected(*keys):
    pytest.fail(f"unexpected RNG call {keys}")


def test_off_preserves_inputs_and_consumes_no_draws():
    pair = np.array([[1, 0], [0, 1]], dtype=np.int8)
    batch = pair[None]
    unchanged, mask = inject(batch, 0, "uniform", ("child",), "x", _unexpected)
    assert mask is None and unchanged is batch
    assert misread(pair, None, 0, None) is pair
    counts = np.array([[4, 2], [0, 2]])
    for model in (Artefacts(), Artefacts(preset="reference_blocks", enabled=False)):
        assert not model.balance_dispersion
        shared = model.prepare("x", np.array([4, 6]), _unexpected)
        assert shared.systematic is None
        assert shared.apply(counts, pair, None, "person", 1, _unexpected) is None
        np.testing.assert_array_equal(counts, [[4, 2], [0, 2]])
    # Supplied/default setting, with tolerance far below meaningful dispersion.
    assert Artefacts(preset="reference_blocks").balance_dispersion == pytest.approx(.05, abs=1e-10, rel=1e-9)


def test_ordered_cohort_law_includes_unchanged_draws_and_ignores_row_order():
    # All original heterozygotes are 1|0. Half of the replacement
    # heterozygotes must nevertheless be 0|1.
    ids = ("a", "b", "c", "d")
    original = np.repeat(np.array([[0, 0], [0, 0], [1, 0], [1, 1]], np.int8)[:, None], 50_000, axis=1)
    original.flags.writeable = False
    result, mask = inject(original, .3, "uniform", ids, "x", _rng)
    assert result.dtype == np.int8 and mask.dtype == bool
    np.testing.assert_array_equal(result[~mask], original[~mask])
    assert np.any(mask & (result == original).all(axis=2))
    state = result[mask] @ np.array([2, 1])
    # Over 55k replacements. Max binomial SE about .0022.
    assert .29 < mask.mean() < .31
    assert np.max(np.abs(np.bincount(state) / len(state) - np.array([.5, .125, .125, .25]))) < .012
    reverse, hits = inject(original[::-1], .3, "uniform", ids[::-1], "x", _rng)
    np.testing.assert_array_equal(reverse[::-1], result)
    np.testing.assert_array_equal(hits[::-1], mask)


def test_misspecified_forces_half_of_monomorphic_draws_into_unbiased_heterozygotes():
    alleles = np.zeros((1, 80_000, 2), np.int8)
    result, mask = inject(alleles, .4, "misspecified", ("a",), "x", _rng)
    # ~32k marked cells, SE below .003. Half forced, equal orientations.
    state = result[mask] @ np.array([2, 1])
    assert state.max() == 2
    assert np.max(np.abs(np.bincount(state) / len(state) - np.array([.5, .25, .25]))) < .018


def test_heterogeneous_membership_persists_and_clustered_runs_overlap():
    ids = tuple(f"sample_{i}" for i in range(100))
    alleles = np.zeros((len(ids), 1024, 2), np.int8)
    _, first = inject(alleles, .19, "heterogeneous", ids, "x", _rng)
    _, second = inject(alleles, .19, "heterogeneous", ids, "y", _rng)
    heavy = first.all(axis=1)  # The upper setting makes the heavy rate one.
    assert 2 < heavy.sum() < 25
    np.testing.assert_array_equal(heavy, second.all(axis=1))
    assert .09 < first[~heavy].mean() < .11
    # Same independent starts, expanded by a literal union of five-site slices.
    _, clusters = inject(alleles[:1], .45, "clustered", ids[:1], "x", _rng)
    starts = np.flatnonzero(_rng("inject", "x", ids[0]).random(1024) < .09)
    assert np.any(np.diff(starts) < 5)
    expected = np.zeros(1024, bool)
    for start in starts:
        expected[start:start + 5] = True
    np.testing.assert_array_equal(clusters[0], expected)


def test_stationary_independent_tracts_reach_the_left_boundary():
    n = 2048
    # ALT frequency .5, fixed orientation, then a monomorphic terminal site.
    alleles = np.tile(np.array([0, 1], np.int8), (n, 202, 1))
    alleles[:, -1] = 1
    result, marked = inject(alleles, .36, "stretch", tuple(map(str, range(n))), "x", _rng)
    np.testing.assert_array_equal(result[~marked], alleles[~marked])
    assert result[:, -1].all()
    # With independent homologues, per-copy coverage is .2. Its allele
    # changes half the time. Binomial SE at a single site is at most .011.
    assert np.max(np.abs(marked[:, [0, 200]].mean(axis=0) - .36)) < .05
    changed = result[:, 0] != alleles[:, 0]
    assert np.max(np.abs(changed.mean(axis=0) - .1)) < .04
    assert .001 < changed.all(axis=1).mean() < .03
    # Given both copies uncovered at zero, only later starts can cover
    # site 200. Sum their geometric survival probabilities analytically.
    expected = 1 - .64 ** (1 - (199 / 200) ** 200)
    assert abs(marked[~marked[:, 0], 200].mean() - expected) < .06


def test_misreads_affect_only_unprotected_own_alleles():
    pair = np.tile(np.array([1, 0], np.int8), (24_000, 1))
    pair.flags.writeable = False
    protected = np.arange(len(pair)) % 3 == 0
    own = misread(pair, protected, .2, _rng("own"))
    assert own.dtype == np.int8
    np.testing.assert_array_equal(own[protected], pair[protected])
    changed = own[~protected] != pair[~protected]
    assert np.max(np.abs(changed.mean(axis=0) - .2)) < .02
    assert .03 < changed.all(axis=1).mean() < .05
    np.testing.assert_array_equal(own[~protected], misread(pair, None, .2, _rng("own"))[~protected])


def test_systematic_conversion_then_blocks_only_for_missed_variant_cells():
    model = Artefacts(preset="reference_blocks", miss=1, hard_sites=0, stretch_cover=0,
                      miss_sample_cv=0, hom_alt_miss_factor=0, block_band=1,
                      systematic_sites=1, systematic_lo=1, systematic_hi=1,
                      regions=[dict(contig="x", start=10, end=11, factor=0), ("x", 11, 13, 2)])
    shared = model.prepare("x", np.arange(1, 14), _rng)
    pair = np.tile(np.array([1, 0], np.int8), (13, 1))
    pair[0] = 0
    pair[5] = 1
    present = np.ones_like(pair, bool)
    present[6, 1] = present[7, 0] = False
    present[8] = False
    # Conversion preserves even donor reads at the deleted and REF cells.
    # Only 14/10 and 7/4 are adjacent misses in the same power-of-two band.
    depth = np.array([6, 14, 10, 7, 4, 10, 11, 8, 9, 9, 14, 0, 10])
    ad = np.column_stack((depth - depth // 3, depth // 3))
    missed = shared.apply(ad, pair, present, "child", 2., _rng)
    assert shared.systematic.all()
    np.testing.assert_array_equal(np.flatnonzero(missed), [1, 2, 3, 4, 10, 11, 12])
    np.testing.assert_array_equal(ad[:, 0], [0, 10, 10, 4, 4, 0, 0, 0, 0, 0, 14, 0, 10])
    np.testing.assert_array_equal(ad[:, 1], [6, 0, 0, 0, 0, 10, 11, 8, 9, 9, 0, 0, 0])


def test_independent_miss_causes_clipped_before_union_then_hemizygote_factor():
    bp = np.arange(1, 40_001)
    model = Artefacts(enabled=True, hard_sites=1, hard_miss=.25, stretch_cover=.5,
                      stretch_sites=1, stretch_miss=.5, miss=.125, miss_sample_cv=0,
                      hom_alt_miss_factor=.25, systematic_sites=0,
                      regions=[("x", 20_001, 40_001, 2), ("other", 1, 40_001, 0)])
    shared = model.prepare("x", bp, _rng)
    pair = np.tile(np.array([1, 0], np.int8), (len(bp), 1))
    # Alternating deterministic stretches begin with a gap. Doubling all
    # three causes makes the stretch term certain. SE per bin <= .005.
    expected = np.array([[.34375, .671875], [.625, 1]])
    for present, scale in ((None, 1), (pair.astype(bool), .25)):
        ad = np.ones(pair.shape, np.int64)
        missed = shared.apply(ad, pair, present, "library", None, _rng)
        rates = missed.reshape(2, -1, 2).mean(axis=1)
        assert np.max(np.abs(rates - scale * expected)) < .027


def test_shared_error_sites_and_rates_scale_only_ref_reads_without_second_balance_draw():
    model = Artefacts(enabled=True, hard_sites=0, stretch_cover=0, miss=0, systematic_sites=.4)
    bp = np.arange(1, 10_001)
    shared = model.prepare("x", bp, _rng)
    pair = np.tile(np.array([0, 1], np.int8), (len(bp), 1))
    original = np.tile(np.array([10_000, 120], np.int64), (len(bp), 1))

    def changes(sample, factor):
        ad = original.copy()
        assert not shared.apply(ad, pair, None, sample, factor, _rng).any()
        np.testing.assert_array_equal(ad.sum(axis=1), original.sum(axis=1))
        np.testing.assert_array_equal(ad[~shared.systematic], original[~shared.systematic])
        return ad[shared.systematic, 1] - 120

    assert .37 < shared.systematic.mean() < .43
    assert not changes("a", 0).any()
    baseline = changes("b", 1)
    boosted = changes("c", 10)
    np.testing.assert_array_equal(changes("b", 1), baseline)
    # Uniform rates .1 to .4, with binomial noise around .005 per site.
    assert .24 < baseline.mean() / 10_000 < .26
    assert .08 < baseline.std() / 10_000 < .095
    assert np.mean(np.abs(boosted - np.maximum(2500, baseline))) < 90


def test_library_miss_propensity_persists_but_local_miss_draws_change():
    model = Artefacts(enabled=True, hard_sites=0, stretch_cover=0, miss=.2,
                      miss_sample_cv=.6, systematic_sites=0)
    bp = np.arange(1, 4097)
    pair = np.tile(np.array([0, 1], np.int8), (len(bp), 1))
    tables = []
    for contig in ("x", "y"):
        shared = model.prepare(contig, bp, _rng)
        tables.append(np.stack([shared.apply(np.ones_like(pair, np.int64), pair, None, str(i), 1, _rng)
                                for i in range(64)]))
    means = np.stack(tables).mean(axis=2)
    assert .12 < means.mean() < .28 and means.std() > .06
    assert np.corrcoef(means)[0, 1] > .95
    assert np.any(tables[0] != tables[1])


def test_narrow_depth_bands_large_counts_and_no_merging_across_real_reference():
    pair = np.array([[0, 1], [0, 1], [0, 0], [0, 1]], np.int8)
    counts = np.array([[2**36, 7], [2**36, 2], [4, 1], [2**36, 1]], np.int64)
    for width, expected in [(1e-30, [7, 2, 1]), (1., [2, 2, 1])]:
        model = Artefacts(enabled=True, hard_sites=0, stretch_cover=0, miss=1,
                          miss_sample_cv=0, systematic_sites=0, block_band=width)
        ad = counts.copy()
        missed = model.prepare("x", np.arange(1, 5), _rng).apply(ad, pair, None, "a", 1, _rng)
        np.testing.assert_array_equal(ad[missed, 0] - 2**36, expected)
        np.testing.assert_array_equal(ad[2], [4, 1])


@pytest.mark.parametrize("options", [
    dict(preset="unknown"), dict(enabled=1), dict(bad=1), dict(systematic_lo=.5, systematic_hi=.1),
    dict(miss=-1), dict(hard_sites=2), dict(stretch_cover=.6, stretch_sites=1), dict(block_band=0),
    dict(balance_dispersion=1), dict(miss_sample_cv=np.inf), dict(regions=[("x", 1, 4, 1), ("x", 3, 8, .2)]),
])
def test_invalid_caller_settings(options):
    with pytest.raises(ValueError):
        Artefacts(**options)


@pytest.mark.parametrize("args", [(.191, "heterogeneous", 0), (.5, "uniform", 0), (0, "x", 0), (0, "stretch", .5)])
def test_invalid_presampling_settings(args):
    with pytest.raises(ValueError):
        validate_outliers(*args)


def test_exact_geometric_gap_and_integer_reporting_boundary():
    # Four missed markers per one-marker gap permits exactly 80% coverage.
    Artefacts(enabled=True, stretch_cover=.8, stretch_sites=4)
    with pytest.raises(ValueError):
        Artefacts(enabled=True, stretch_cover=.8001, stretch_sites=4)
    controls = Artefacts(enabled=True, miss=1, miss_sample_cv=0, stretch_cover=0,
                         hard_sites=0, systematic_sites=0, block_band=9)
    state = controls.prepare("x", np.arange(1, 4), _rng)
    ad = np.array([[100, 0], [999, 0], [1000, 0]], np.int64)
    pair = np.tile(np.array([0, 1], np.int8), (3, 1))
    assert state.apply(ad, pair, None, "sample", None, _rng).all()
    np.testing.assert_array_equal(ad[:, 0], [100, 100, 1000])
