"""ec32: exact decision helpers: the strict improvement test against the incumbent plus quantum (equality is not
improvement), the inclusive threshold band, and exact inverse permutations."""

import numpy as np
import pytest

from haplotype_reconstruction.core import ties

pytestmark = pytest.mark.method_unit("ec32")

Q = 2.0**-10  # exact: old + Q and threshold +- Q are representable below


@pytest.mark.parametrize("old", [0.0, 1.5, -7.25])
def test_improvement_is_strictly_beyond_the_quantum(old):
    edge = old + Q
    assert not ties.improves(edge, old, Q)  # equality with the incumbent plus quantum is not improvement
    assert ties.improves(edge + Q / 2, old, Q)
    assert not ties.improves(old, old, Q)
    low = old - Q
    assert not ties.improves(low, old, Q, higher_is_better=False)
    assert ties.improves(low - Q / 2, old, Q, higher_is_better=False)


@pytest.mark.parametrize("threshold", [0.0, 0.5, -3.0])
def test_threshold_band_is_inclusive_at_both_edges(threshold):
    low, high = threshold - Q, threshold + Q
    assert ties.threshold_band(low, threshold, Q) == 0
    assert ties.threshold_band(high, threshold, Q) == 0
    assert ties.threshold_band(threshold, threshold, Q) == 0
    assert ties.threshold_band(low - Q / 2, threshold, Q) == -1
    assert ties.threshold_band(high + Q / 2, threshold, Q) == 1


def test_the_helpers_express_different_decisions():
    # a value inside the band above the threshold is not an improvement over it, and an improvement lies above the
    # band: the two rules cannot stand in for each other at the band's edge
    assert ties.threshold_band(0.5 + Q, 0.5, Q) == 0 and not ties.improves(0.5 + Q, 0.5, Q)
    above = 0.5 + 1.5 * Q
    assert ties.threshold_band(above, 0.5, Q) == 1 and ties.improves(above, 0.5, Q)


@pytest.mark.parametrize("n", [0, 1, 7, 100])
def test_inverse_permutation_is_exact(rng, n):
    order = rng.permutation(n)
    inverse = ties.inverse_permutation(order)
    assert inverse.dtype == np.int64
    want = np.empty(n, dtype=np.int64)
    for i, o in enumerate(order):
        want[o] = i
    np.testing.assert_array_equal(inverse, want)
    np.testing.assert_array_equal(order[inverse], np.arange(n))
    np.testing.assert_array_equal(ties.inverse_permutation(inverse), order)


def test_inverse_permutation_refuses_out_of_range_indices():
    with pytest.raises(IndexError):
        ties.inverse_permutation(np.array([0, 3, 1]))


def test_canonical_sample_order_is_by_name_and_refuses_duplicates():
    names = ["s10", "s2", "a", "s1"]
    order = ties.run_sample_order(names)
    assert [names[i] for i in order] == ["a", "s1", "s10", "s2"]
    assert [names[i] for i in ties.run_sample_order(names, reverse=True)] == ["s2", "s10", "s1", "a"]
    with pytest.raises(ValueError):
        ties.run_sample_order(["a", "b", "a"])
