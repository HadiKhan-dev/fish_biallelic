"""New 4.48 checks for prior-only laws, switch-interval masks and integer grouping."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import contamination, hmm
from haplotype_reconstruction.science.painting.grouping import integer_groups

pytestmark = pytest.mark.method_unit("pr11", "pr13")


def test_fragmented_laws_suppress_ineligible_donors():
    pos = np.arange(512)
    components = tuple(
        SimpleNamespace(
            bins=SimpleNamespace(n_bins=1, starts=np.array([0]), stops=np.array([2])),
            states=SimpleNamespace(positions=pos[i:i + 2], named_alleles=np.full((30, 2), (i // 4) % 2, np.int8)),
            pair_states=np.zeros((2, 1, 1, 2), np.uint8), pair_masses=np.ones((2, 1, 1), np.float32),
            eligible=np.array([i == 0, True]),
        )
        for i in range(0, 512, 4)
    )
    painting = SimpleNamespace(components=components, sample_ids=["a", "b"])
    index = contamination.PaintedLawIndex(painting, pos)
    law = np.concatenate([index.slice([1, 0], i, i + 19) for i in range(0, 512, 19)], axis=1)
    np.testing.assert_array_equal(law[0, :, 0], (pos % 8) < 2)
    np.testing.assert_array_equal(law[0, :, 2], ((pos % 8) >= 4) & ((pos % 8) < 6))
    np.testing.assert_array_equal(law[1, :, 0], pos < 2)
    np.testing.assert_array_equal(law[1, :, 2], 0)


@pytest.mark.parametrize("distinct", [True, False])
def test_background_switch_uses_actual_allele_law(distinct):
    calls = np.array([[0, -1, 0], [0, 0, 0]], np.int8)
    paths = np.array([[[0, 0, 2], [1, 1, 1]]], np.int32)
    mask = hmm.switch_interval_masks(paths, calls, np.ones((1, 3), bool), np.arange(3),
                                     np.arange(1, 4), 2, np.array([False, distinct, False]))
    assert mask[0, 0, 1] == (1 if distinct else 5)


def test_integer_groups_match_lexicographic_unique():
    keys = np.random.default_rng(448).integers(-1, 31, size=(3000, 3))
    keys[11, 1] = 1 << 60
    for width in (1, 2, 3):
        matrix = keys[:, :width]
        first, inverse = integer_groups(*matrix.T)
        expected, labels = np.unique(matrix, axis=0, return_inverse=True)
        np.testing.assert_array_equal(matrix[first], expected)
        np.testing.assert_array_equal(inverse, labels.ravel())
