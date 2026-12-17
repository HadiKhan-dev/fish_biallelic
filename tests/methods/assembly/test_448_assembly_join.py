"""Streaming stable pattern grouping and honest count-search reports."""

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.join.emissions import _mask_order
from haplotype_reconstruction.science.assembly.join.search import _saw_count_cap
from tests.methods.assembly_aj.test_aj12_aj28_search import make_search


@pytest.mark.method_unit("aj01")
@pytest.mark.parametrize("k", [3, 8, 17, 30, 64])
def test_stable_mask_order_matches_full_unsigned_sort(k):
    rng = np.random.default_rng(44812)
    masks = rng.integers(0, 1 << k, 4097, dtype=np.uint64)
    masks[::9] = masks[3]
    assert np.array_equal(_mask_order(masks, k), np.argsort(masks, kind="stable"))


@pytest.mark.method_unit("aj25")
def test_count_backstop_is_sticky_across_later_stalls():
    search = make_search()
    search.count_backstop = 0
    result = search.run()
    summary = result.summary
    assert summary.count.count_backstop_reached
    assert _saw_count_cap(summary.events, 0, summary.final_likelihood)
    assert summary.backstop_reached and not summary.certified
    assert not _saw_count_cap([dict(stage="count_death", cycle_undecided=True)], 0, 0.)


@pytest.mark.method_unit("aj21")
def test_skipped_pure_mosaic_bootstrap_does_not_claim_an_interval():
    counter = make_search(dosages=((0, 0), (2, 2))).counter
    record, _, _ = counter.pure_deletion_outcome(
        [(0, 0), (1, 1), (0, 1)], 2, np.array([0., 1.]), np.zeros(2),
    )
    assert record["deleted"] and not record["ambiguous"]
    assert record["band"] is None and record["bootstrap_status"] == "skipped_pure_mosaic"
    assert record["margin"] < 0
