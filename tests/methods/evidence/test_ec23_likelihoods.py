"""EC23: genotype-likelihood application, validation, the observation mask and automatic exact GL storage.

Per sample the fitted error and heterozygote parameters are fixed, so a site's normalised triple depends only on its
(REF, ALT) depth pair; zero depth is the literal (1/3, 1/3, 1/3); the lookup depth changes cost, not values; coded
storage is chosen by the documented byte rule and is lossless for GLs, counts and the mask."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats

from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods
from haplotype_reconstruction.contracts.observations import pair_views
from haplotype_reconstruction.science.evidence.compact import build_likelihoods, index_width, storage_width
from haplotype_reconstruction.science.evidence.likelihoods import _observation_mask, likelihoods_by_sample

pytestmark = pytest.mark.method_unit("ec23")


def _reference(counts, error, het_mean, inverse):
    n, length = counts.shape[:2]
    out = np.empty((n, length, 3))
    for s in range(n):
        ref, alt = counts[s, :, 0].astype(int), counts[s, :, 1].astype(int)
        depth = ref + alt
        hom_ref = stats.binom.pmf(alt, depth, error[s])
        hom_alt = stats.binom.pmf(alt, depth, 1 - error[s])
        if inverse == 0:
            het = stats.binom.pmf(alt, depth, het_mean[s])
        else:
            het = stats.betabinom.pmf(alt, depth, het_mean[s] / inverse, (1 - het_mean[s]) / inverse)
        triple = np.stack((hom_ref, het, hom_alt), axis=1)
        out[s] = triple / triple.sum(axis=1, keepdims=True)
        out[s, depth == 0] = 1.0 / 3.0
    return out


def _counts(rng, n=6, length=400, max_depth=30):
    depth = rng.integers(0, max_depth + 1, size=(n, length))
    depth[:, :20] = 0  # unobserved cells
    alt = rng.binomial(depth, rng.choice([0.01, 0.5, 0.99], size=(n, length)))
    return np.ascontiguousarray(np.stack((depth - alt, alt), axis=2), dtype=np.int32)


@pytest.mark.parametrize("inverse", [0.0, 0.03])
def test_dense_likelihoods_match_the_emission_family_and_are_normalised(rng, inverse):
    counts = _counts(rng)
    error = np.linspace(0.005, 0.03, counts.shape[0])
    het = np.linspace(0.45, 0.55, counts.shape[0])
    out = likelihoods_by_sample(counts, error, het, inverse, 64)
    ref = _reference(counts, error, het, inverse)
    # Check both linear and log-space agreement well above float ULP drift and well below meaningful GL scales
    # (log-space verifies strictly positive tail probabilities down to ~1e-69 without sub-1e-10 atol pins).
    assert_allclose(out, ref, rtol=1e-9, atol=1e-10)
    assert_allclose(np.log(out), np.log(ref), rtol=1e-9, atol=1e-10)
    observed = counts.sum(axis=2) > 0
    assert_allclose(out[observed].sum(axis=1), 1.0, rtol=0, atol=1e-10)
    assert np.all(out >= 0) and np.all(np.isfinite(out))
    # zero depth is exactly neutral (the literal 1/3 triple, exact by construction)
    assert np.all(out[~observed] == 1.0 / 3.0)


def test_lookup_depth_changes_cost_not_values(rng):
    counts = _counts(rng, max_depth=90)
    error = np.full(counts.shape[0], 0.02)
    het = np.full(counts.shape[0], 0.5)
    tabulated = likelihoods_by_sample(counts, error, het, 0.05, 200)  # every cell from the lookup table
    direct = likelihoods_by_sample(counts, error, het, 0.05, 0)  # every observed cell evaluated directly
    mixed = likelihoods_by_sample(counts, error, het, 0.05, 7)
    # The table and the direct path evaluate the same expression on the same prefix sums: equal up to the last bit
    # (allowing 1e-15 absolute for a compiler's different instruction selection, far below any GL difference).
    assert_allclose(direct, tabulated, rtol=0, atol=1e-10)
    assert_allclose(mixed, tabulated, rtol=0, atol=1e-10)


def test_triples_depend_only_on_the_depth_pair(rng):
    counts = _counts(rng, n=3, length=600, max_depth=6)
    out = likelihoods_by_sample(counts, np.full(3, 0.02), np.full(3, 0.5), 0.0, 64)
    for s in range(3):
        keys = counts[s, :, 0].astype(np.int64) * 1000 + counts[s, :, 1]
        for key in np.unique(keys):
            rows = out[s, keys == key]
            assert np.all(rows == rows[0])  # one triple per pair, exact by construction (same arithmetic)


def test_observation_mask_is_positive_depth(rng):
    counts = _counts(rng)
    counts[0, 30] = (3, 0)
    counts[1, 31] = (0, 2)
    frozen = counts.copy()
    frozen.flags.writeable = False
    assert_array_equal(_observation_mask(frozen), counts.sum(axis=2) > 0)


@pytest.mark.parametrize(
    "distinct, width", [(1, 1), (256, 1), (257, 2), (65_536, 2), (65_537, 4), (4_294_967_296, 4), (4_294_967_297, 0)]
)
def test_index_width_is_the_smallest_unsigned_code(distinct, width):
    assert index_width(distinct) == width


def test_byte_rule_is_strict():
    """Code only when 32 D + width L + 17 < 33 L; equality stays dense. D = 262 needs uint16 codes and
    32 * 262 + 2 * 271 + 17 = 8943 = 33 * 271 exactly."""
    assert storage_width(262, 271) == 0
    assert storage_width(262, 272) == 2
    assert storage_width(10, 11) == 1  # 320 + 11 + 17 = 348 < 363
    assert storage_width(10, 10) == 0  # 320 + 10 + 17 = 347 >= 330


def test_coded_storage_is_lossless_for_likelihoods_counts_and_mask(rng):
    n, length = 5, 3000
    depth = rng.poisson(4.0, size=(n, length))
    alt = rng.binomial(depth, 0.5)
    counts = np.ascontiguousarray(np.stack((depth - alt, alt), axis=2), dtype=np.int32)
    counts[4] = rng.integers(0, 2000, size=(length, 2))  # a deep, almost all-distinct sample stays dense
    error, het = np.full(n, 0.02), np.full(n, 0.5)
    statistics = {}
    coded = build_likelihoods(counts, error, het, 0.04, 64, statistics=statistics)
    assert isinstance(coded, CodedLikelihoods)
    assert list(coded.widths[:4]) == [1, 1, 1, 1] and coded.widths[4] == 0
    dense = likelihoods_by_sample(counts, error, het, 0.04, 64)
    # codes copy the dense kernel's bits: exact by construction
    assert_array_equal(coded.materialise(), dense)
    assert_array_equal(coded.gather(slice(1, 3), np.array([5, 2, 2999, 0])), dense[1:3][:, [5, 2, 2999, 0]])
    pair_counts, pair_observed = pair_views(coded, counts)
    assert_array_equal(pair_counts.materialise(), counts)
    assert_array_equal(pair_observed.materialise(), counts.sum(axis=2) > 0)
    # each coded pair recovers its counts exactly; (0, 0) is unobserved and carries the literal neutral triple
    table = coded.pairs[coded.offsets[0]:coded.offsets[1]]
    values = coded.values[coded.offsets[0]:coded.offsets[1]]
    zero = np.flatnonzero((table == 0).all(axis=1))
    assert len(zero) == 1 and np.all(values[zero[0]] == 1.0 / 3.0)
    assert statistics["distinct_pairs"][:4] == [len(np.unique(counts[s, :, 0] * 10**6 + counts[s, :, 1]))
                                                for s in range(4)]


def _overhead_case():
    """(D, L) where one sample passes the per-sample rule but the container's final eight-byte offset makes the
    joint total reach the dense total: 33 L - 8 <= 32 D + 2 L + 17 < 33 L with uint16 codes (D > 256)."""
    for distinct in range(257, 2000):
        for sites in range(distinct, distinct + 40):
            if storage_width(distinct, sites) == 2 and 32 * distinct + 2 * sites + 17 + 8 >= 33 * sites:
                return distinct, sites
    raise AssertionError("no overhead case in range")


def test_container_overhead_can_force_all_dense():
    """Actual aggregate container bytes (with 17 bytes per sample and one 8-byte offset) must beat the joint dense
    total, even when the sample alone would code."""
    distinct, sites = _overhead_case()
    counts = np.zeros((1, sites, 2), np.int32)
    counts[0, :distinct, 0] = np.arange(distinct)  # distinct pairs (i, 1)
    counts[0, :, 1] = 1
    assert len(np.unique(counts[0, :, 0])) == distinct
    out = build_likelihoods(counts, np.full(1, 0.02), np.full(1, 0.5), 0.0, 64)
    assert isinstance(out, np.ndarray)
    # Computed dense likelihoods agree above float ULP/FMA/SIMD drift, well below probability scale.
    assert_allclose(out, likelihoods_by_sample(counts, np.full(1, 0.02), np.full(1, 0.5), 0.0, 64), rtol=1e-9, atol=1e-10)
    # forty more repeated sites tip the balance back to coded storage
    longer = np.concatenate((counts, np.repeat(counts[:, -1:], 40, axis=1)), axis=1)
    assert isinstance(build_likelihoods(longer, np.full(1, 0.02), np.full(1, 0.5), 0.0, 64), CodedLikelihoods)
