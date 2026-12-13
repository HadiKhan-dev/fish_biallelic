"""Supported incoming founder panels continue through the count rule."""

import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement.count import count_pass
from tests.methods.refinement.test_count_replays import code, count_fixture, count_inputs

pytestmark = pytest.mark.method_unit("rc22")


def test_equal_support_roots_with_a_redundant_founder_return_the_same_two_founders():
    fixture = count_fixture(redundant=True, copies=5)
    engine, geometry, larger, team = count_inputs(fixture)
    nominal = larger[:2].copy()
    # The three-founder start recombines the two true founder rows without adding data support.
    # Its count comparison must reach the supported two-founder result.
    result = count_pass(
        engine, geometry, nominal, code(fixture), CountRuleParameters(bootstrap_resamples=40), team,
        ("incoming-counts", 71), alternative_starts=(larger,),
    )
    assert_array_equal(result.rows, [[0, 0], [1, 1]])
    assert result.branch_evaluations >= 2
    assert result.branch_status == "resolved"
    assert not result.unresolved_alternatives
