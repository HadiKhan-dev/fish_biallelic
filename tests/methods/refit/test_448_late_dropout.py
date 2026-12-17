"""Pooled founder dropout must see two independent supporting samples (FR10)."""

import numpy as np
import pytest

from haplotype_reconstruction.science.refit.yield_loss import withhold_artefact_alleles

pytestmark = pytest.mark.method_unit("fr10")


@pytest.mark.parametrize("shared", [True, False])
def test_distinct_dropouts_at_k30(shared):
    # A and B have a single common aberrant library, or separate surviving heterozygotes.
    # Keep the partner rows intact by adding their own deep, matching carriers.
    pairs = [(0, 1)] if shared else [(0, 2), (1, 3)]
    n_balanced = len(pairs)
    pairs += [(0, 2), (0, 2), (1, 3), (1, 3)] + [(2, 2), (3, 3)] * 8
    n = len(pairs)
    counts = np.zeros((n, 1, 2), dtype=np.int32)
    counts[:, 0, 0] = 32
    counts[:n_balanced, 0] = (6, 6)
    labels = np.asarray(pairs)
    rel, inf, withheld, stats = withhold_artefact_alleles(
        np.zeros((30, 1), np.int8), np.ones(1, bool), labels[:, :1], labels[:, 1:], np.zeros(1, np.int64),
        np.ones((n, 1)), counts, np.zeros(1, np.int64), np.full((n, 1, 2), .475),
        np.zeros(0, np.int64), np.ones((30, 0)), np.full(n, .01), np.full(n, .5), 0., .001, .00005,
        2, return_stats=True,
    )
    assert np.all((stats["llr_a1"][:2] > 6) & (stats["llr_a1"][:2] < 9))
    np.testing.assert_array_equal(stats["sup_a1"][:2], 1)
    np.testing.assert_array_equal(withheld[:2], not shared)
    np.testing.assert_array_equal(rel, inf)
    np.testing.assert_array_equal(rel[:2], 0 if shared else -1)
