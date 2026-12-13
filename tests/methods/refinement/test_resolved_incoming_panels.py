"""Refinement continues evaluated incoming alternatives to their final founder rows."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tests.methods.refinement import _builders as builders

pytestmark = pytest.mark.method_unit("rc22")


@pytest.mark.parametrize("crossed_middle", [1, 2])
def test_equal_join_starts_reconverge_to_the_observed_founder_rows(crossed_middle):
    true_rows = np.repeat(np.arange(3, dtype=np.int32)[:, None], 3, axis=1)
    labels = np.broadcast_to(np.repeat(np.arange(3), 8)[:, None, None], (24, 2, 3)).copy()
    fixture = builders.make_component(
        182, founders=3, blocks=3, sites=7, samples=24, labels=labels, start_rows=true_rows
    )
    crossed = true_rows.copy()
    crossed[[0, crossed_middle], 1] = crossed[[crossed_middle, 0], 1]
    incoming = (dict(
        start=0, stop=3, source_level=1, reason="equal_join_scores",
        panels=(true_rows, crossed), unresolved_search=False,
    ),)
    fixture.component = replace(fixture.component, rows=crossed)
    chosen, result = builders.refine(fixture, branches=10, incoming=incoming)
    assert_array_equal(chosen.rows, true_rows)
    assert result.founders_before == result.founders == 3
    assert result.branch_evaluations + result.branch_replays >= 2
    assert result.branch_status == "resolved"
    assert result.release_alternatives == ()
