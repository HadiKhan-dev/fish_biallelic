"""When an assembly search ends early, evaluated evidence still governs release."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.assembly import ReleaseAxes
from haplotype_reconstruction.science.assembly.release import release_founders


@pytest.mark.parametrize("reason", ["unresolved_joint_budget", "unresolved_branch_budget", "unresolved_replay_budget"])
def test_budget_limited_alternatives_withhold_only_the_measured_disagreement(reason):
    positions = np.array([11, 12, 21, 22, 31, 32])
    calls = np.repeat([[0], [1]], len(positions), axis=1).astype(np.int8)
    nominal = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)
    alternative = np.array([[0, 2, 0], [1, 1, 1]], dtype=np.int32)
    axes = ReleaseAxes(0, 3, nominal, np.array([0, 2, 4]))
    family = dict(start=0, stop=3, reason=reason, panels=(nominal, alternative), unresolved_search=True)
    prepared = (
        np.array([[0, 0], [1, 1]], dtype=np.int8),
        np.array([[0, 0], [1, 1], [1, 0]], dtype=np.int8),
        np.array([[0, 0], [1, 1]], dtype=np.int8),
    )

    release = release_founders([axes], [(positions, calls)], [family], prepared_alleles=prepared)
    assert [(segment.block_start, segment.block_stop) for segment in release.segments] == [(0, 1), (1, 2), (2, 3)]
    assert release.assembly_ambiguous_alleles == 1
    assert release.assembly_continuation_unverified_records == 1
    first, middle, last = release.segments
    by_source = np.argsort(middle.source_founder_rows)
    assert_array_equal(middle.calls[by_source], [[-1, 0], [1, 1]])
    assert_array_equal(first.calls, calls[:, :2])
    assert_array_equal(last.calls, calls[:, -2:])
    info = middle.continuation_unverified[0]["overflow_release"]
    assert info["local_groups"][0]["disagreeing_sites"] == 1
    assert info["local_groups"][0]["varying_prepared_ids"] == [0, 2]
    assert info["unmapped_local_ids"] == []


def test_budget_limit_with_an_exact_smaller_count_prior_keeps_the_unique_evaluated_panel():
    positions = np.arange(10, 50, 10)
    calls = np.repeat([[0], [1]], len(positions), axis=1).astype(np.int8)
    nominal = np.array([[0, 0], [1, 1]], dtype=np.int32)
    alternative = np.array([[0, 1], [1, 0], [2, 2]], dtype=np.int32)
    family = dict(
        start=0, stop=2, reason="unresolved_joint_budget", panels=(nominal, alternative),
        unresolved_search=True, representative_prior="smaller_k",
    )
    axes = ReleaseAxes(0, 2, nominal, np.array([0, 2]))
    prepared = (np.array([[0, 0], [1, 1], [0, 1]], dtype=np.int8),) * 2
    release = release_founders([axes], [(positions, calls)], [family], prepared_alleles=prepared)
    (segment,) = release.segments
    assert_array_equal(segment.calls, calls)
    assert release.assembly_ambiguous_alleles == 0 and release.assembly_continuation_unverified_records == 1
    verification = segment.continuation_unverified[0]["overflow_release"]["prior_evaluation"]
    assert verification["evaluated_panels"] == 2
    assert verification["eligible_panels"] == 1
