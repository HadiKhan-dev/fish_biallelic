"""Noncopy support propagates through pedigree chains and affects only local phase."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.phase import AgreedRelease
from haplotype_reconstruction.science.phase.agreement import high_noncopy, withhold_local_phase


def test_support_requires_both_solves_and_reaches_a_grandchild_on_the_matching_track():
    model = SimpleNamespace(N=3, B=5, order=(0, 1, 2), par=np.array([[-1, -1], [0, -1], [1, -1]]))
    normal = [SimpleNamespace(chain=np.zeros((2, 2, 5), dtype=float)) for _ in range(3)]
    mirror = [SimpleNamespace(chain=np.zeros((2, 2, 5), dtype=float)) for _ in range(3)]
    for view, bins in ((normal, slice(1, 4)), (mirror, slice(2, 5))):
        view[1].chain[0, 0] = 0.99
        view[1].chain[0, 0, bins] = 0.13
        view[2].chain[0, 0] = 0.99
        # This bin copies the unaffected parent track, despite noncopy support on the other track.
        view[2].chain[0, :, 3] = [0.0, 0.99]
    report = high_noncopy((model, model), (normal, mirror), 0.70)
    assert_array_equal(report, [[False] * 5, [False, False, True, True, False], [False, False, True, False, False]])


@pytest.mark.parametrize("break_inside", [False, True])
def test_bounded_opposite_phase_is_withheld_only_within_one_supported_frame(break_inside):
    bins = np.repeat(np.arange(6), 2)
    out = np.repeat([[0, 1]], len(bins), axis=0).astype(np.int8)
    out[4:6] = [1, 0]
    calls = out.copy()
    agreed = AgreedRelease(calls, np.zeros(len(bins), dtype=bool), np.array([0]),
                           np.ones((2, len(bins)), dtype=np.float32))
    paint_rows = np.repeat([[0], [1]], 6, axis=1)
    painting = np.repeat([[0], [1]], len(bins), axis=1)
    high = np.array([False, False, True, True, False, False])
    cuts = np.array([4], dtype=np.int64) if break_inside else np.empty(0, dtype=np.int64)
    withhold_local_phase(agreed, high, bins, cuts, paint_rows, painting, np.arange(len(bins)))
    mask = (not break_inside) & (bins == 2)
    assert_array_equal(agreed.undetermined, mask)
    assert_array_equal(agreed.calls, out)
    assert_array_equal(agreed.scores[0], np.ones(len(bins)))  # genotype score is unchanged
    assert_array_equal(agreed.scores[1], np.where(mask, -1.0, 1.0))
