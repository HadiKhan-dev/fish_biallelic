"""PD01: the unrestricted candidate universe (every sequenced sample a child target and every other sample a parent
candidate; full eligible multiplicities for the state priors; unique IDs; no label enters)."""

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import ParentEligibility
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import alternatives as alternatives_module
from haplotype_reconstruction.science.pedigree import run

pytestmark = pytest.mark.method_unit("pd01")


@pytest.mark.parametrize("n", [3, 4, 7, 30])
def test_every_sample_is_a_target_and_every_other_sample_a_candidate(n):
    ids = tuple(f"x{(7 * i) % 101}" for i in range(n))
    eligibility = ParentEligibility.unrestricted(ids)
    assert eligibility.sample_ids == ids
    assert eligibility.children.all()
    # [child, parent]: every ordered pair of distinct samples, never a sample as its own parent
    np.testing.assert_array_equal(eligibility.parents, ~np.eye(n, dtype=bool))
    np.testing.assert_array_equal(eligibility.parent_counts(), np.full(n, n - 1))
    np.testing.assert_array_equal(eligibility.pair_counts(), np.full(n, (n - 1) * (n - 2) // 2))
    assert eligibility.pair_allowed(0, 1, 2)
    assert not eligibility.pair_allowed(0, 0, 1)
    assert not eligibility.pair_allowed(0, 1, 1)


def test_duplicate_sample_ids_are_refused():
    with pytest.raises(InputError, match="unique"):
        ParentEligibility.unrestricted(("a", "b", "a"))


@pytest.mark.parametrize("n", [0, 1, 2])
def test_fewer_than_three_samples_are_refused(n):
    with pytest.raises(InputError, match="at least 3 samples"):
        run.precheck(n)


def test_three_samples_are_enough():
    assert run.precheck(3).samples == 3


def test_universe_ignores_sample_names():
    """Names are identifiers only: renaming changes no mask, and the summary states that no metadata and no
    individual-level truth enter."""
    a = ParentEligibility.unrestricted(("G0_female", "F1_male", "F2_x", "y"))
    b = ParentEligibility.unrestricted(("p", "q", "r", "s"))
    np.testing.assert_array_equal(a.children, b.children)
    np.testing.assert_array_equal(a.parents, b.parents)
    summary = a.summary()
    assert summary.individual_parentage_ground_truth is False
    assert summary.sample_metadata is False
    assert summary.policy == "every_sequenced_sample"
    assert summary.eligible_child_count == summary.sample_count == 4
    assert summary.candidate_parent_sample_count == 4
    assert summary.minimum_parent_candidates_per_target == summary.maximum_parent_candidates_per_target == 3
    assert summary.minimum_parent_pairs_per_target == summary.maximum_parent_pairs_per_target == 3


def test_state_multiplicities_are_the_full_universe_not_the_bounded_panel():
    """The identity-prior denominators are the full eligible counts (1, N - 1, C(N - 1, 2)) whatever the M2 panel
    holds; the scored counts follow the panel."""
    n = 6
    eligibility = ParentEligibility.unrestricted(builders.names(n))
    full = builders.pedigree_scores(n=n)
    # a bounded panel: only one pair per child
    bounded_rows = builders.full_panel(n)
    keep = np.r_[True, bounded_rows[1:, 0] != bounded_rows[:-1, 0]]
    bounded = builders.pedigree_scores(n=n, panel=bounded_rows[keep])
    for scores, scored_pairs in ((full, (n - 1) * (n - 2) // 2), (bounded, 1)):
        alternatives = alternatives_module.build(scores, eligibility)
        np.testing.assert_array_equal(alternatives.full_counts, np.tile([1, n - 1, (n - 1) * (n - 2) // 2], (n, 1)))
        np.testing.assert_array_equal(alternatives.scored_counts, np.tile([1, n - 1, scored_pairs], (n, 1)))


def test_eligibility_identity_binds_the_sample_axis():
    a = ParentEligibility.unrestricted(("a", "b", "c"))
    assert a.identity() == ParentEligibility.unrestricted(("a", "b", "c")).identity()
    assert a.identity() != ParentEligibility.unrestricted(("a", "c", "b")).identity()
