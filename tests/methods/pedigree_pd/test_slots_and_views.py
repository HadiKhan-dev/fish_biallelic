"""Released slot order, diagnostic-only views and the checked product boundary."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import ConfigurationCalls, PartialEdges
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import api, relatives, run, slots, views
from haplotype_reconstruction.stages.framework import load_product, publish_product
from haplotype_reconstruction.stages.pedigree.codec import PedigreeAdapter
from haplotype_reconstruction.stages.pedigree.records import PRODUCT
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from tests.methods.export import _builders as outputs


def _partial(pairs):
    parents = np.asarray(pairs, dtype=np.int64)
    supported = parents >= 0
    minimum = supported.sum(axis=1)
    return PartialEdges(parents, supported, minimum == 2, minimum, np.full(len(parents), 2),
                        minimum.astype(np.int8), ("released",) * len(parents), ("unit_resampling",) * len(parents))


def _calls(alternatives, selected):
    rows = np.full(alternatives.n_samples, -1, dtype=np.int64)
    states = np.full(len(rows), -1, dtype=np.int8)
    for child, pair in selected.items():
        rows[child] = builders.row_of(alternatives, child, pair)
        states[child] = len(pair)
    return ConfigurationCalls(states, rows, ("released",) * len(rows))


@pytest.mark.method_unit("pd24")
def test_parent_slots_consume_configured_contigs_until_ties_break_and_bind_the_edges():
    sample_ids = ("zeta", "alpha", "child", "other")
    pairs = np.array([[-1, -1], [-1, -1], [0, 1], [-1, 0]])

    def counts():
        yield np.array([10, 10, 20, 15])
        yield np.array([12, 18, 20, 15])
        pytest.fail("the released pair was already distinguished by two contigs")

    orientation = api.released_order(counts(), sample_ids, (pairs,))
    mirror = api.released_order(counts(), sample_ids, (pairs,), reverse=True)
    assert orientation.order(0, 1) == ((1, 0), "unordered")
    assert orientation.order(-1, 0) == ((0, -1), "single")
    names_only = slots.canonical_ranks((np.full(4, 10),), sample_ids)
    assert names_only[1] < names_only[0]
    first, second = (api.edges(_partial(pairs), sample_ids, item) for item in (orientation, mirror))
    assert_array_equal(first.children, [2, 2, 3])
    assert_array_equal(first.slots, [0, 1, 0])
    assert_array_equal(first.parents, [1, 0, 0])
    assert_array_equal(second.parents, [0, 1, 0])
    assert first.identity != second.identity
    assert replace(first, observed_parent_maximum=np.array([1, 1, 2, 1])).identity == first.identity
    assert replace(first, sample_ids=("z", *sample_ids[1:])).identity != first.identity


@pytest.mark.method_unit("pd25")
def test_final_state_view_requires_a_count_consistent_released_row():
    alternatives = builders.small_alternatives(4)
    rows = np.array([builders.row_of(alternatives, 0, (1, 2)), -1, -1,
                     builders.row_of(alternatives, 3, ())])
    states = np.array([2, 1, -1, 0], dtype=np.int8)
    pre_release = np.array([True, True, False, True])
    exact = ConfigurationCalls(states, rows, ("ok", "withheld_identity", "unresolved", "ok"), state_pass=pre_release)
    release = SimpleNamespace(calls=exact)
    assert_array_equal(views.final_state_calls(release, alternatives.rows), [True, False, False, True])
    rendered = views.relationships(exact, alternatives.rows)
    assert rendered[0].parent1 == 1 and rendered[0].parent2 == 2
    assert rendered[1].parent1 == -1 and rendered[1].parent2 == -1
    assert np.isnan(rendered[2].observed_parent_count)
    assert_array_equal(exact.state_pass, pre_release)


@pytest.mark.method_unit("pd26")
def test_relative_proxy_memberships_preserve_pre_guard_views_and_only_use_usable_chromosomes():
    alternatives = builders.small_alternatives(4)
    pre_guard = _calls(alternatives, {2: (0, 1)})
    complete = _calls(alternatives, {2: (0, 3)})
    partial = _partial([[-1, -1], [-1, -1], [0, 1], [-1, -1]])
    released = SimpleNamespace(
        decision=SimpleNamespace(inputs=SimpleNamespace(alternatives=alternatives), complete=complete),
        count_release=SimpleNamespace(calls=pre_guard, partial=partial),
        calls=SimpleNamespace(parents=np.full((4, 2), -1)),
    )
    requested = run.relative_request(released)
    assert_array_equal(requested.pairs, [[2, 0], [2, 1], [2, 3]])
    assert requested.views == (("released", "partial", "complete"), ("released", "partial"), ("complete",))
    second = np.array([[-1.0, 5.0, 2.0], [3.5, 9.5, 8.0]])
    full = np.array([[0.0, -1.0, -1.0], [-2.0, -3.0, 7.0]])
    usable = np.array([[True, False, True], [True, False, False]])
    result = relatives.aggregate(requested.pairs, requested.views, second, full, usable)
    assert result.views == requested.views
    assert_array_equal(result.usable_chromosomes, [2, 0, 1])
    assert_array_equal(result.negative_second, [1, 0, 0])
    assert_array_equal(result.negative_full, [1, 0, 1])
    # Only usable chromosomes contribute to these report-only sums.
    assert_allclose(result.second_degree, [2.5, np.nan, 2.0], rtol=0, atol=1e-10)
    assert_allclose(result.minimum_second, [-1.0, np.nan, 2.0], rtol=0, atol=1e-10)


@pytest.mark.method_unit("pd27")
def test_pedigree_publication_requires_composed_views_and_checks_expected_identity(tmp_path):
    product = outputs.make_pedigree()
    adapter = PedigreeAdapter()
    file = CheckpointFile(tmp_path / "run.ckpt", kind="run")
    with pytest.raises(InputError, match="report inputs are incomplete"):
        publish_product(file, PRODUCT, "pedigree-source", replace(product, reports_complete=False), adapter)
    assert not file.has(PRODUCT)
    missing = replace(product, views=replace(product.views, search_diagnostics=()))
    with pytest.raises(InputError, match="search row for every sample"):
        publish_product(file, PRODUCT, "pedigree-source", missing, adapter)
    publish_product(file, PRODUCT, "pedigree-source", product, adapter)
    restored = load_product(file, PRODUCT, "pedigree-source", adapter)
    assert restored.sample_ids == product.sample_ids
    assert restored.edges.identity == product.edges.identity
    assert_array_equal(restored.calls.parents, product.calls.parents)
    assert restored.reports_complete
    with pytest.raises(CheckpointMismatch):
        load_product(file, PRODUCT, "different-pedigree-source", adapter)
