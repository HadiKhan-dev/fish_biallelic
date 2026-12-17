"""Linear tail coding, deep count reconstruction and lag-geometry scratch."""

from dataclasses import fields, is_dataclass

import numpy as np
import pytest

from haplotype_reconstruction.contracts.observations import pair_views
from haplotype_reconstruction.science.evidence.compact import build_likelihoods
from haplotype_reconstruction.science.evidence import read_sharing as sharing
from haplotype_reconstruction.science.evidence.likelihoods import likelihoods_by_sample


@pytest.mark.parametrize("distinct,width", [(800, 2), (66_000, 4)])
def test_repeated_unsorted_tail_pairs_recover_all_codes_and_masks(distinct, width, rng):
    t = np.arange(distinct, dtype=np.int32)
    pairs = np.column_stack((70 + t // 300, t % 300))
    counts = np.repeat(pairs, 2, axis=0)[rng.permutation(2 * distinct)]
    mixed = counts.copy()
    mixed[:4] = [[0, 0], [0, 100], [65, 33], [64, 64]]
    counts = np.stack([counts, mixed])
    error, het = np.array([0.02, 0.01]), np.array([0.5, 0.43])
    coded = build_likelihoods(counts, error, het, 0.03, 64)
    np.testing.assert_array_equal(coded.widths, [width, width])
    dense = likelihoods_by_sample(counts, error, het, 0.03, 64)
    # Compare probability values well above log-sum and exp rounding drift.
    np.testing.assert_allclose(coded.materialise(), dense, rtol=1e-9, atol=1e-10)
    ad, obs = pair_views(coded, counts)
    np.testing.assert_array_equal(ad.materialise(), counts)
    np.testing.assert_array_equal(obs.materialise(), counts.sum(axis=2) > 0)
    np.testing.assert_array_equal(coded.pairs[:distinct], pairs)


def test_all_lag_estimates_and_flags_survive_grouping_tiles(monkeypatch, rng):
    def compare(old, new):
        for field in fields(old):
            a, b = getattr(old, field.name), getattr(new, field.name)
            if is_dataclass(a):
                compare(a, b)
            elif np.asarray(a).dtype.kind == "f":
                # Grouping neighbouring tiles changes summation order well below estimation error.
                np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10, err_msg=field.name)
            else:
                np.testing.assert_array_equal(a, b, err_msg=field.name)

    positions = np.cumsum(rng.integers(1, 100, size=5_000))
    depth = rng.poisson(np.arange(1, 6)[:, None], size=(5, len(positions))).astype(np.int32)
    depth[:, 1:] += depth[:, :-1]
    baseline = sharing.read_sharing(depth, positions)
    # Exercise both caps without constructing a million-site fixture. Use the uncompiled
    # kernel body for the variable stripe count (a compile-time constant in production).
    monkeypatch.setattr(sharing, "_REDUCTION_STRIPES", 1)
    monkeypatch.setattr(sharing, "_pair_sums", sharing._pair_sums.py_func)
    compare(baseline, sharing.read_sharing(depth, positions))
