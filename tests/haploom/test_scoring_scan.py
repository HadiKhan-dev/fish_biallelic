"""Exhaust the orientations and set partitions of five scored heterozygotes."""

from dataclasses import asdict
from itertools import pairwise, product

import numpy as np
import pytest

from haploom.scoring import score_diploids


def _chromosome(flips, cuts):
    # Scored positions 0, 2, 4, 10, 11. Site 1 is homozygous, 3 is
    # unphased, 5 and 6 are wrong, 7–9 are partial or fully missing.
    truth = np.array([[(0, 1)] * 12], dtype=np.uint8)
    truth[0, [1, 2, 5]] = [(1, 1), (1, 0), (0, 0)]
    calls = truth.astype(np.int8)
    calls[0, [0, 2, 4, 10, 11]] ^= np.asarray(flips, dtype=np.int8)[:, None]
    calls[0, 5:10] = [(0, 1), (1, 1), (-1, 0), (1, -1), (-1, -1)]
    phased = np.array([[1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1]], dtype=bool)
    breaks = np.zeros((1, 11), dtype=bool)
    breaks[0, [0, 3, 7, 10]] = cuts

    weights = np.tile([1.0, 2.0, 3.0], (1, 12, 1))
    weights[0, [5, 8]] = (0, 3, 3)
    return truth, calls, weights, phased, breaks


def _check(inputs, flips, cuts):
    # Index links by the left endpoint's position in the five-site list.
    # Only the first and last links are consecutive on the truth grid.
    links = {i for i, cut in enumerate(cuts) if not cut}
    direct = links & {0, 3}
    changes = {i for i, (a, b) in enumerate(pairwise(flips)) if a != b}
    edges = [0, *(i + 1 for i, cut in enumerate(cuts) if cut), 5]
    sets = [flips[a:b] for a, b in pairwise(edges)]
    expected = dict(
        genotypes=12, called_genotypes=9, missing_genotypes=3, genotype_errors=2,
        truth_hets=10, correct_hets=6, phased_hets=5, scored_sets=len(sets),
        phase_site_errors=sum(min(s.count(0), s.count(1)) for s in sets),
        truth_pairs=9, covered_pairs=len(direct), pair_switches=len(direct & changes),
        comparisons=len(links), switches=len(links & changes),
    )
    rows = len(inputs[0])
    result = asdict(score_diploids(*inputs))
    loss = result.pop("genotype_brier_sum")
    assert result == {name: rows * count for name, count in expected.items()}, (flips, cuts)
    # Squared errors in units of 1/36. Nine ordinary hets, one ALT homozygote,
    # wrong site 5 and withheld site 8. Allow rounding far below one unit.
    exact = rows * (9 * 26 + 14 + 54 + 18) / 36
    assert loss == pytest.approx(exact, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("cuts", tuple(product((False, True), repeat=4)))
def test_direct_and_bridged_links_in_each_partition(cuts):
    for flips in product((0, 1), repeat=5):
        _check(_chromosome(flips, cuts), flips, cuts)


def test_pooled_recoded_chromosomes_in_read_only_strided_views():
    flips, cuts = (0, 1, 0, 1, 1), (False, True, False, False)
    arrays = [np.repeat(a, 37, axis=0) for a in _chromosome(flips, cuts)]
    truth, calls, weights, _, breaks = arrays
    # Exchange the second set on alternate rows and isolate the unscored site 3.
    calls[1::2, 4:] = calls[1::2, 4:, ::-1]
    breaks[1::2, 2] = True
    recode = [0, 1, 7, 9]
    truth[:, recode] = 1 - truth[:, recode]
    calls[:, recode] = np.where(calls[:, recode] < 0, -1, 1 - calls[:, recode])
    weights[:, recode] = weights[:, recode, ::-1]
    # Exact powers of two preserve the ratios. Odd triples overflow if summed raw.
    weights[:, ::2] *= 2.0**-1074
    weights[:, 1::2] *= 2.0**1022
    views = [a[::-1, ::-1] for a in arrays]  # Reverse markers and their gaps together.
    for view in views:
        view.setflags(write=False)
    _check(views, flips, cuts)


@pytest.mark.parametrize("field, dtype, bad", [
    (0, np.int64, 2**32), (1, np.uint64, 2**64 - 1), (1, np.int64, -257), (1, np.uint8, 255),
    (3, np.uint64, 257), (4, np.int64, -256),
])
def test_wide_values_cannot_wrap_to_alleles_missing_or_binary_flags(field, dtype, bad):
    args = list(_chromosome((0,) * 5, (False,) * 4))
    args[1] = args[0].copy()  # Supply complete calls even in unsigned storage.
    args[field] = args[field].astype(dtype)
    score_diploids(*args)
    args[field].flat[-1] = bad
    with pytest.raises(ValueError):
        score_diploids(*args)
