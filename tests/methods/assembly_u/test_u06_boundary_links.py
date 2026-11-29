"""u06: completion boundary class links.

Spec (docs/methods/assembly.md#u06 and the links module): exact allele classes on both sides; enough pooled and
per-fold informative samples; reciprocal unique minima of the mean copy/presence discrepancy, withdrawn when a margin
is insufficient; pooled copy, cost, separation and fold checks; only singleton classes are reported; an exact
best/runner-up tie is never resolved by row number.
"""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.completion.crossfit import CarrierProfiles
from haplotype_reconstruction.science.assembly.completion.links import link_boundary
from haplotype_reconstruction.science.assembly.completion.parameters import LinkParameters
from tests.methods.assembly_u._builders import all_unordered_pairs, profiles_from_pairs

pytestmark = pytest.mark.method_unit("u06")

CONFIG = LinkParameters()
LEFT = np.array([[0, 1, 0, 1, 1], [1, 0, 0, 1, 0], [0, 0, 1, 0, 1]], np.int8)
RIGHT = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]], np.int8)
PERMUTATION = [2, 0, 1]  # left founder i continues as right founder PERMUTATION[i]


def boundary(n_per_fold=6):
    pairs = [all_unordered_pairs(3)[i % 6] for i in range(2 * n_per_fold)]
    right_pairs = [(PERMUTATION[a], PERMUTATION[b]) for a, b in pairs]
    folds = np.repeat([0, 1], n_per_fold).astype(np.int8)
    return profiles_from_pairs(pairs, 3), profiles_from_pairs(right_pairs, 3), folds


def accepted(result):
    return sorted(map(tuple, result.pairs.tolist()))


def test_reciprocal_unique_matches_are_linked():
    left, right, folds = boundary()
    result = link_boundary(LEFT, RIGHT, left, right, folds, CONFIG)
    assert accepted(result) == [(i, PERMUTATION[i]) for i in range(3)]
    assert result.informative.all()


def test_links_follow_founder_and_sample_relabelling(rng):
    left, right, folds = boundary()
    order = rng.permutation(len(folds))
    shuffled = link_boundary(LEFT, RIGHT, _rows(left, order), _rows(right, order), folds[order], CONFIG)
    assert accepted(shuffled) == [(i, PERMUTATION[i]) for i in range(3)]
    relabel = np.array([1, 2, 0])  # new right row r holds old right row relabel[r]
    inverse = np.argsort(relabel)
    renamed = CarrierProfiles(right.expected_copies[:, relabel], right.carrier_probability[:, relabel],
                              right.informative_samples, right.informative_site_count)
    result = link_boundary(LEFT, RIGHT[relabel], left, renamed, folds, CONFIG)
    assert accepted(result) == [(i, int(inverse[PERMUTATION[i]])) for i in range(3)]


def _rows(profiles, order):
    return CarrierProfiles(profiles.expected_copies[order], profiles.carrier_probability[order],
                           profiles.informative_samples[order], profiles.informative_site_count[order])


def test_a_single_class_side_is_not_identifiable():
    left, right, folds = boundary()
    one_class = np.repeat(RIGHT[:1], 3, axis=0)
    assert accepted(link_boundary(LEFT, one_class, left, right, folds, CONFIG)) == []


def test_too_few_pooled_informative_samples():
    left, right, folds = boundary()
    informative = np.zeros(len(folds), bool)
    informative[[0, 1, 2, 6, 7]] = True  # 5 < 6 pooled
    left = replace(left, informative_samples=informative, informative_site_count=np.where(informative, 5, 0))
    result = link_boundary(LEFT, RIGHT, left, right, folds, CONFIG)
    assert accepted(result) == [] and result.informative.tolist() == informative.tolist()


def test_every_fold_needs_enough_informative_samples():
    left, right, folds = boundary(n_per_fold=6)
    informative = np.ones(len(folds), bool)
    informative[8:] = False  # fold 1 keeps 2 < 3 informative samples; pooled 8 >= 6
    left = replace(left, informative_samples=informative, informative_site_count=np.where(informative, 5, 0))
    assert accepted(link_boundary(LEFT, RIGHT, left, right, folds, CONFIG)) == []


def test_sites_per_sample_threshold_defines_informative_samples():
    left, right, folds = boundary()
    left = replace(left, informative_site_count=np.full(len(folds), 2))
    strict = replace(CONFIG, minimum_informative_sites_per_sample=3)
    result = link_boundary(LEFT, RIGHT, left, right, folds, strict)
    assert not result.informative.any() and accepted(result) == []
    equal = replace(CONFIG, minimum_informative_sites_per_sample=2)  # "at least": equality qualifies
    assert link_boundary(LEFT, RIGHT, left, right, folds, equal).informative.all()


def test_exact_runner_up_tie_is_not_resolved_by_row_number():
    left, right, folds = boundary()
    copies = right.expected_copies.copy()
    carriers = right.carrier_probability.copy()
    copies[:, 2] = copies[:, 1]  # right rows 1 and 2 (distinct alleles) carry identical profiles
    carriers[:, 2] = carriers[:, 1]
    tied = CarrierProfiles(copies, carriers, right.informative_samples, right.informative_site_count)
    result = link_boundary(LEFT, RIGHT, left, tied, folds, CONFIG)
    # only the link into right row 0 is untouched by the tie
    assert accepted(result) == [(PERMUTATION.index(0), 0)]


def test_classes_without_hard_anchor_sites_are_not_linked():
    left_alleles = LEFT.copy()
    left_alleles[1] = left_alleles[0]
    left_alleles[1, [0, 1]] = -1  # rows 0 and 1 differ only where row 1 is unresolved
    left, right, folds = boundary()
    result = link_boundary(left_alleles, RIGHT, left, right, folds, CONFIG)
    assert accepted(result) == [(2, PERMUTATION[2])]


def test_only_singleton_classes_are_reported():
    left_alleles = LEFT.copy()
    left_alleles[1] = left_alleles[0]  # rows 0 and 1 form one class of two
    pairs = [all_unordered_pairs(3)[i % 6] for i in range(12)]
    mapping = [0, 0, 1]  # the class {0, 1} continues as right row 0, left row 2 as right row 1
    left = profiles_from_pairs(pairs, 3)
    right = profiles_from_pairs([(mapping[a], mapping[b]) for a, b in pairs], 3)
    folds = np.repeat([0, 1], 6).astype(np.int8)
    result = link_boundary(left_alleles, RIGHT, left, right, folds, CONFIG)
    # the class {0, 1} matches right row 0 exactly but is not a singleton: only (2, 1) is reported
    assert accepted(result) == [(2, 1)]


def test_mean_cost_bound_is_inclusive():
    left, right, folds = boundary()
    exact = replace(CONFIG, maximum_mean_cost=0.0)
    # exact profiles give a matched cost of exactly 0 (differences of equal numbers): accepted at a zero bound
    assert accepted(link_boundary(LEFT, RIGHT, left, right, folds, exact)) == [(i, PERMUTATION[i]) for i in range(3)]
    noisy = replace(right, expected_copies=right.expected_copies + 0.01)
    assert accepted(link_boundary(LEFT, RIGHT, left, noisy, folds, exact)) == []


def test_insufficient_pooled_margin_withdraws_the_match():
    left, right, folds = boundary()
    wide = replace(CONFIG, minimum_pooled_margin=10.0)  # no cost difference can exceed this
    assert accepted(link_boundary(LEFT, RIGHT, left, right, folds, wide)) == []
