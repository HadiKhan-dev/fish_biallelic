"""Skipped dense pairing rows must not look like observed negative evidence."""

import numpy as np
import pytest

from haplotype_reconstruction.science.recombination.junctions import _best_pairing_scores

pytestmark = pytest.mark.method_unit("rc06")


@pytest.mark.parametrize("size", [512, 513])
@pytest.mark.parametrize("reverse", [False, True])
def test_equal_mixing_dense_limit_is_visible(size, reverse):
    decidable = np.ones((size, 8), bool)
    odd = np.tile(np.array([1] * 4 + [0] * 4, np.uint8), (size, 1))
    loci = [dict(decidable=seen, odd=row) for seen, row in zip(decidable, odd, strict=True)]
    # v4.53.0 D10-34: default pairing uses exact deduplicated branch-and-bound with no 512-locus cliff;
    # all 513 loci receive full exact pairing.
    status_full = np.full(size, "inactive", dtype="U8")
    best_full, score_full = _best_pairing_scores(
        decidable, loci, np.array([0, 8]), np.arange(8), np.ones(size, int),
        reverse=reverse, mixing_scores=np.ones(size), search_status=status_full,
    )
    assert (best_full >= 0).sum() == size
    assert (score_full > 0).sum() == size
    assert np.all(status_full == "full")
    # Explicit max_pairing_loci=512 still honors caller cap and marks omitted rows visibly.
    status = np.full(size, "inactive", dtype="U8")
    best, score = _best_pairing_scores(
        decidable, loci, np.array([0, 8]), np.arange(8), np.ones(size, int),
        reverse=reverse, mixing_scores=np.ones(size), max_pairing_loci=512, search_status=status,
    )
    assert (best >= 0).sum() == 512
    assert (score > 0).sum() == 512
    if size == 513:
        assert status[0 if reverse else -1] == "omitted"
        assert (status == "capped").sum() == 512
    else:
        assert np.all(status == "full")


def test_fractional_map_interval_mass_and_union_on_disordered_edges():
    from haplotype_reconstruction.science.recombination.map import aggregate_map

    bins = np.arange(41, dtype=float)
    knots = bins[::4]
    genetic = np.cumsum([0., .2, 0., .1, .4, 0., 0., .9, .6, 0., .1])
    rng = np.random.default_rng(448)
    lr = np.sort(rng.uniform(0, 40, (1240, 2)), axis=1)
    calls = np.column_stack((lr, np.ones((len(lr), 3))))
    spans = np.column_stack((lr, np.zeros(len(lr))))
    mapped = aggregate_map(bins, calls, spans, np.zeros((1, 40)), np.zeros((1, 40)), knots, genetic)
    x0, x1 = lr.T[:, :, None]
    lo = np.maximum(x0, bins[:-1])
    hi = np.minimum(x1, bins[1:])
    width = np.maximum(0, hi-lo)
    mass = np.maximum(0, np.interp(hi, knots, genetic) - np.interp(lo, knots, genetic))
    weights = np.where(mass.sum(axis=1, keepdims=True) > 0, mass, width)
    reference = (weights / weights.sum(axis=1, keepdims=True)).sum(axis=0)
    np.testing.assert_allclose(mapped.crossover_count, reference, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(mapped.called_exposure_meiosis_bp, width.sum(axis=0), rtol=1e-9, atol=1e-10)
