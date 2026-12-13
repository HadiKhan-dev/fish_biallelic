"""Released slot order, budget-release views and the checked product boundary."""

from dataclasses import replace

import numpy as np
import pedigree_pd_builders as builders
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import budget_release, slots
from haplotype_reconstruction.stages.framework import load_product, publish_product
from haplotype_reconstruction.stages.pedigree.codec import PedigreeAdapter
from haplotype_reconstruction.stages.pedigree.records import PRODUCT
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch


def _edges(pairs, sample_ids, orientation):
    parents_mat = np.asarray(pairs, dtype=np.int64)
    children, slot_index = np.nonzero(parents_mat >= 0)
    parents = parents_mat[children, slot_index].astype(np.int64)
    slot_index = slots.orient_edges(parents, children.astype(np.int64), slot_index.astype(np.int64), orientation)
    order = np.lexsort((slot_index, children))
    children, parents, slot_index = children[order].astype(np.int64), parents[order], slot_index[order]
    minimum = np.sum(parents_mat >= 0, axis=1, dtype=np.int64)
    return ParentEdges(tuple(sample_ids), parents, children, slot_index, minimum, np.full(len(sample_ids), 2, dtype=np.int64))


@pytest.mark.method_unit("pd24")
def test_parent_slots_consume_configured_contigs_until_ties_break_and_bind_the_edges():
    sample_ids = ("zeta", "alpha", "child", "other")
    pairs = np.array([[-1, -1], [-1, -1], [0, 1], [-1, 0]])

    def counts():
        yield np.array([10, 10, 20, 15])
        yield np.array([12, 18, 20, 15])
        pytest.fail("the released pair was already distinguished by two contigs")

    orientation = budget_release.released_order(counts(), sample_ids, (pairs,))
    mirror = budget_release.released_order(counts(), sample_ids, (pairs,), reverse=True)
    assert orientation.order(0, 1) == ((1, 0), "unordered")
    assert orientation.order(-1, 0) == ((0, -1), "single")
    names_only = slots.canonical_ranks((np.full(4, 10),), sample_ids)
    assert names_only[1] < names_only[0]
    first, second = (_edges(pairs, sample_ids, item) for item in (orientation, mirror))
    assert_array_equal(first.children, [2, 2, 3])
    assert_array_equal(first.slots, [0, 1, 0])
    assert_array_equal(first.parents, [1, 0, 0])
    assert_array_equal(second.parents, [0, 1, 0])
    assert first.identity != second.identity
    assert replace(first, observed_parent_maximum=np.array([1, 1, 2, 1])).identity == first.identity
    assert replace(first, sample_ids=("z", *sample_ids[1:])).identity != first.identity


@pytest.mark.method_unit("pd19", "pd25")
def test_final_state_view_requires_a_count_consistent_released_row():
    product = builders.published_budget()
    rendered = product.views.relationships
    complete = product.views.complete_relationships
    partial = product.views.partial_relationships
    states = product.views.parent_state_calls
    assert rendered == complete
    # Sample 0: exact zero; sample 1: unresolved; sample 2: exact pair (1, 0); sample 3: exact single (0, -1);
    # sample 4: partial (1, -1) with unresolved count -> withheld from exact/complete views.
    assert rendered[0].parent_state == 0 and rendered[0].parent1 == -1 and rendered[0].parent2 == -1
    assert rendered[1].parent_state == -1 and np.isnan(rendered[1].observed_parent_count)
    assert rendered[2].parent_state == 2 and rendered[2].parent1 == 1 and rendered[2].parent2 == 0
    assert rendered[3].parent_state == 1 and rendered[3].parent1 == 0 and rendered[3].parent2 == -1
    assert rendered[4].parent_state == -1 and rendered[4].parent1 == -1 and rendered[4].parent2 == -1
    assert np.isnan(rendered[4].observed_parent_count)
    assert partial[4].parent1 == 1 and partial[4].parent2 == -1 and not partial[4].exact_configuration_resolved
    assert [row.final_state_call for row in states] == [True, False, True, True, False]


@pytest.mark.method_unit("pd17", "pd27")
def test_pedigree_publication_requires_composed_views_and_checks_expected_identity(tmp_path):
    product = builders.published_budget()
    assert product.reach.regime == "budget" and product.reach.assessable is True
    assert product.reach.assessable_morgans is None and product.reach.standard_morgans is None
    adapter = PedigreeAdapter()
    file = CheckpointFile(tmp_path / "run.ckpt", kind="run")
    with pytest.raises(InputError, match="report inputs are incomplete"):
        publish_product(file, PRODUCT, "pedigree-source", replace(product, reports_complete=False), adapter)
    assert not file.has(PRODUCT)
    missing = replace(product, views=replace(product.views, search_diagnostics=()))
    with pytest.raises(InputError, match="view rows differ"):
        publish_product(file, PRODUCT, "pedigree-source", missing, adapter)
    publish_product(file, PRODUCT, "pedigree-source", product, adapter)
    restored = load_product(file, PRODUCT, "pedigree-source", adapter)
    assert restored.sample_ids == product.sample_ids
    assert restored.edges.identity == product.edges.identity
    assert_array_equal(restored.calls.parents, product.calls.parents)
    assert restored.reports_complete
    with pytest.raises(CheckpointMismatch):
        load_product(file, PRODUCT, "different-pedigree-source", adapter)
