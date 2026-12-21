"""Screen-boundary ties must not become evidence for an apparently unique pair."""

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree.budget import scan
from haplotype_reconstruction.science.pedigree.budget.parameters import X_PAIR_GAP
from tests.support.pedigree import identical_evidence

pytestmark = pytest.mark.method_unit("pd18")


@pytest.mark.parametrize("swapped", [False, True])
def test_unsplit_candidate_boundaries(swapped):
    # 126 static candidates tied over the oriented cutoff. X, Y, Z then tie across the final cap.
    labels = np.zeros((130, 2, 2), dtype=np.int16)
    labels[0, :, 1] = 1
    labels[127, 0] = 1
    labels[128:, 1] = 1
    if swapped:
        labels[[127, 129]] = labels[[129, 127]]
    counts = np.zeros((130, 3), np.int64)
    ends = np.array([2], dtype=np.int64)
    exact = scan.scan(identical_evidence(labels), labels, ends, 129)
    capped = scan.scan(identical_evidence(labels), labels, ends, 128, counts)
    # D09-02: boundary-tie expansion retains all 129 tied candidates (instead of dropping X, Y, Z),
    # scores via exact branch-and-bound (<= C(129, 2) = 8256 pairs), and remains permutation-invariant.
    assert counts[0, 0] == 129
    assert 7875 < counts[0, 1] <= 8256
    assert counts[0, 2] == 1
    for stats in [exact, capped]:
        np.testing.assert_array_equal(stats[0][0], [-1, -1])
        assert scan.observed(*stats[:7], 2, 1)[0, X_PAIR_GAP] == 0  # no pair feature populated
    np.testing.assert_allclose(capped[2][0], exact[2][0], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(capped[3][0], exact[3][0], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("cap", [4, 128])
def test_pair_counts_exclude_silent_and_disjoint_candidates(cap):
    labels = np.zeros((6, 2, 2), dtype=np.int16)
    labels[1, 0] = -1
    labels[2, 1] = -1
    labels[-1] = -1
    counts = np.zeros((6, 3), np.int64)
    scan.scan(identical_evidence(labels), labels, np.array([2]), cap, counts)
    assert tuple(counts[0]) == (4, 5, 0)
    assert tuple(counts[-1]) == (0, 0, 0)


def test_selected_marker_support_requires_informative_observed_likelihoods():
    from types import SimpleNamespace

    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
    from haplotype_reconstruction.science.pedigree.prepare import PreparationParameters, _prepare_component

    pos = np.arange(1, 5)
    paint = SimpleNamespace(
        states=SimpleNamespace(positions=pos, named_alleles=np.zeros((2, 4), np.int8)),
        bins=SimpleNamespace(edges=np.array([1, 5]), centers=np.array([2.5])),
        status=np.ones((4, 2, 1), np.uint8), classes=np.zeros((4, 2, 1), np.int16),
    )
    ev = SimpleNamespace(positions=pos, likelihoods=np.full((4, 4, 3), 1/3), observed=np.ones((4, 4), bool))

    def component():
        return _prepare_component(
            paint, ev, .01, ChromosomeGeneticMap("1", default_rate_cm_per_mb=1.),
            PreparationParameters(markers_per_bin=4), lambda: None, cohort=np.full((4, 4, 2), .25),
            allele_misread=.0001,
        )

    assert component() is None
    ev.likelihoods[0, 0] = [.8, .1, .1]
    ev.observed[0, 0] = False
    assert component() is None
    ev.observed[0, 0] = True
    assert component() is not None


@pytest.mark.parametrize("reverse", [False, True])
def test_singleton_must_compete_with_the_unscored_boundary_group(reverse):
    from haplotype_reconstruction.science.pedigree.budget.parameters import X_SINGLE_DONOR, X_SINGLE_IN_BEST_PAIR

    # One single donor is favoured by orientation for child 2. Its best containing pair
    # scores .3, while the omitted group can attain (and exhaustive search finds) .1.
    dosage = np.array([
        [2, 2, 2, 2], [1, 2, 0, 0], [1, 1, 1, 2], [2, 1, 1, 0],
        [1, 2, 1, 1], [2, 1, 2, 2], [0, 2, 1, 1], [1, 1, 2, 1],
    ])
    labels = np.stack([dosage == 2, dosage > 0], axis=2).astype(np.int16)
    perm = np.arange(8)[::-1] if reverse else np.arange(8)
    labels = labels[perm]
    child = int(np.flatnonzero(perm == 2)[0])
    stats = scan.scan(identical_evidence(labels), labels, np.array([4]), 4)
    exact = scan.scan(identical_evidence(labels), labels, np.array([4]), 8)
    x = scan.observed(*stats[:7], 4, 1)
    donor = int(x[child, X_SINGLE_DONOR])
    assert donor >= 0 and perm[donor] == 0
    assert stats[4][child, donor] > exact[2][child]
    # D09-10: smooth exp(-100 * (containing - best)) decays near zero when a better pair exists outside the singleton.
    expected = float(np.exp(-100.0 * (stats[4][child, donor] - exact[2][child])))
    np.testing.assert_allclose(x[child, X_SINGLE_IN_BEST_PAIR], expected, rtol=1e-9, atol=1e-10)
    assert x[child, X_SINGLE_IN_BEST_PAIR] < 1e-6
