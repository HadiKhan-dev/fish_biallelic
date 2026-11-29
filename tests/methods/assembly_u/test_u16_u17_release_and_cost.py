"""Assembly export decisions and dimension-only resource estimates."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.assembly import ReleaseAxes
from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.science.assembly.completion.parameters import CompletionParameters
from haplotype_reconstruction.science.assembly.completion.run import block_memory_bytes
from haplotype_reconstruction.science.assembly.hierarchy.costs import batch_memory_bytes, batch_team_width, batch_threads, batch_work
from haplotype_reconstruction.science.assembly.release import continuity, release_founders, withhold_unobserved
from tests.methods.assembly_u._builders import join_task, prepared_chain


@pytest.mark.method_unit("u16")
def test_complete_family_cuts_unsupported_continuity_but_allows_one_global_permutation():
    nominal = np.array([[0, 0], [1, 1]], dtype=np.int32)
    swapped_suffix = np.array([[0, 1], [1, 0]], dtype=np.int32)
    assert continuity([nominal, nominal[::-1]]) == ((), (), ())
    assert continuity([nominal, swapped_suffix]) == ((1,), ((1, 1),), ())


@pytest.mark.method_unit("u16")
def test_release_preserves_agreeing_alleles_and_separate_unverified_diagnostics():
    positions = np.array([11, 12, 21, 22, 31, 32], dtype=np.int64)
    calls = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int8)
    carrier_seen = np.ones_like(calls, dtype=np.bool_)
    carrier_seen[1, -1] = False
    panels, counts, masks = withhold_unobserved([(positions, calls)], [carrier_seen])
    assert counts == (1,)
    assert_array_equal(masks[0], ~carrier_seen)

    nominal = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)
    changed = nominal.copy()
    changed[0, 1] = 2
    axes = ReleaseAxes(0, 3, nominal, np.array([0, 2, 4], dtype=np.int64))
    family = dict(start=0, stop=3, reason="terminal_family", source_level=1)
    families = [
        dict(family, panels=(nominal, changed), status="equal_F", source_decision="evaluated"),
        dict(family, panels=(), status="count_unverified", source_decision="count"),
        dict(family, panels=(nominal, changed), status="unresolved_search", unresolved_search=True,
             source_decision="continuation"),
    ]
    prepared = (
        np.array([[0, 0], [1, 1]], dtype=np.int8),
        np.array([[0, 0], [1, 1], [1, 0]], dtype=np.int8),
        np.array([[0, 0], [1, 1]], dtype=np.int8),
    )
    release = release_founders([axes], panels, families, unobserved_masks=masks, prepared_alleles=prepared)
    first, middle, last = release.segments
    assert [(s.block_start, s.block_stop) for s in release.segments] == [(0, 1), (1, 2), (2, 3)]
    assert middle.source_founder_rows == (1, 0) and middle.r5_withheld_rows == (1,)
    assert_array_equal(middle.calls, [[1, 1], [-1, 0]])
    assert last.withheld_unobserved_alleles == 1 and first.withheld_unobserved_alleles == 0
    assert_array_equal(last.calls, [[0, 0], [1, -1]])
    assert release.founder_continuity_breaks == 2
    assert release.assembly_ambiguous_alleles == release.unobserved_founder_alleles == 1
    assert release.assembly_count_unverified_records == release.assembly_continuation_unverified_records == 1
    assert all(s.count_unverified[0]["source_decision"] == "count" for s in release.segments)
    assert all(s.continuation_unverified[0]["source_decision"] == "continuation" for s in release.segments)
    assert_array_equal(calls, np.repeat([[0], [1]], len(positions), axis=1))


@pytest.mark.method_unit("u17")
def test_completion_memory_counts_shared_evidence_and_peak_pair_arrays():
    config = CompletionParameters()
    samples, founders, sites = 19, 3, 2 * config.cavity.snps_per_bin + 1
    pairs = 6
    expected_bytes = (
        samples * sites * (3 * 8 + 1)
        + 5 * samples * founders**2 * config.cavity.snps_per_bin * 8
        + 3 * 3 * samples * pairs * 8
        + 8 * samples * pairs * 8
    )
    assert block_memory_bytes(samples, founders, sites, config) == expected_bytes
    assert block_memory_bytes(2 * samples, founders, sites, config) == 2 * expected_bytes


@pytest.mark.method_unit("u17")
def test_batch_plans_reserve_peak_branch_memory_and_count_all_branch_work():
    prepared = prepared_chain([[[0, 0], [1, 1], [1, 0]], [[0, 0], [1, 1], [1, 0]]])
    two = (FounderComponent(0, 2, np.array([[0, 0], [1, 1]], dtype=np.int32)),)
    three = (FounderComponent(0, 2, np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int32)),)
    task = join_task(two, prepared, np.arange(130))
    larger = replace(task, components=three)
    branched = replace(task, branches=(two, three))
    assert batch_memory_bytes(larger) > batch_memory_bytes(task)
    assert batch_memory_bytes(branched) == batch_memory_bytes(larger)
    assert batch_work(branched) == 130 * 4 * (2**3 + 3**3)
    assert batch_threads(branched) == batch_threads(larger)
    assert 1 <= batch_team_width(branched) <= min(3, batch_threads(branched))
