"""ps19 (4.36): the junction schedules read the released classes with the label posterior's errors.

The labels are the released classes (BACKGROUND, unanchored and unreleased tracks unknown); (u, v_0, v_1) come from
the release chain's stored label pair masses, comparing labels by bin-local class at the selected markers, a
BACKGROUND or unanchored label carrying no class and the remainder outside the stored masses counting as error mass; a
product without pair masses keeps the painting's statistic. Exchanging REF and ALT changes nothing.

Tolerances: u and v are sums of at most four float32 masses subtracted from one, compared at rtol 1e-6 / atol 1e-7
against float64 hand sums of the same float32 values (float32 storage of the result, 2^-24 relative, is the limiting
precision; far below any probability that matters); labels and masks compare exactly."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree.prepare import posterior_labels

pytestmark = pytest.mark.method_unit("ps19")

BACKGROUND = 3


def _fixture(anchored=None):
    # three classes over two bins of two selected markers; classes 0 and 1 share their alleles in bin 1
    named = np.array([[0, 0, 1, 1], [1, 0, 1, 1], [1, 1, 0, 0]], dtype=np.int8)
    sizes = np.array([2, 2])
    # released classes [N, 2 tracks, B]: sample 0 (0, 1) in both bins; sample 1 (2, 2) in bin 0 and only track 0 in
    # bin 1 (track 1 BACKGROUND); sample 2 is ineligible
    classes = np.array([[[0, 0], [1, 1]], [[2, 0], [2, 2]], [[-1, -1], [-1, -1]]], dtype=np.int32)
    status = np.where(classes >= 0, 2, 5).astype(np.uint8)
    status[1, 1, 1] = 4                                   # BACKGROUND: the class below is ignored
    states = np.zeros((3, 2, 4, 2), dtype=np.uint8)
    masses = np.full((3, 2, 4), np.nan, dtype=np.float32)
    states[0, 0] = [(0, 1), (0, 2), (1, 1), (2, 2)]
    masses[0, 0] = [0.7, 0.2, 0.05, 0.01]                 # remainder 0.04
    states[0, 1] = [(0, 1), (0, 0), (1, 2), (2, 2)]
    masses[0, 1] = [0.5, 0.3, 0.1, 0.05]                  # 0 and 1 are one local class in bin 1
    states[1, 0] = [(2, BACKGROUND), (0, 2), (2, 2), (1, 2)]
    masses[1, 0] = [0.5, 0.3, 0.1, 0.05]
    states[1, 1] = [(2, 2), (0, 2), (2, BACKGROUND), (0, 0)]
    masses[1, 1] = [0.6, 0.2, 0.1, 0.05]
    painted = SimpleNamespace(
        states=SimpleNamespace(n_classes=3, anchored=np.any(named >= 0, axis=1) if anchored is None else
                               np.asarray(anchored)),
        status=status, classes=classes, label_error=None, pair_states=states, pair_masses=masses)
    return named, sizes, painted


def test_the_labels_are_the_released_classes():
    named, sizes, painted = _fixture()
    classes, _ = posterior_labels(painted, named, sizes)
    # [N, B, 2]: BACKGROUND, unreleased and ineligible tracks unknown (exact: labels)
    np.testing.assert_array_equal(classes, [[[0, 1], [0, 1]], [[2, 2], [0, -1]], [[-1, -1], [-1, -1]]])


def test_unanchored_classes_carry_no_class():
    named, sizes, painted = _fixture(anchored=[True, False, True])
    _, error = posterior_labels(painted, named, sizes)
    # sample 0 bin 0, labels (0, 1) with class 1 unanchored: label 1 names no founder class (no error, no pair error);
    # label 0 is carried by the pairs (0, 1) and (0, 2)
    m = painted.pair_masses.astype(np.float64)
    assert np.isnan(error[0, 0, [0, 2]]).all()
    np.testing.assert_allclose(error[0, 0, 1], 1 - m[0, 0, 0] - m[0, 0, 1], rtol=1e-6, atol=1e-7)


def test_the_errors_are_the_posterior_mass_off_the_released_local_classes_with_the_remainder_as_error():
    named, sizes, painted = _fixture()
    _, error = posterior_labels(painted, named, sizes)
    m = painted.pair_masses.astype(np.float64)
    # bin 0, labels (0, 1), all classes distinct: u = 1 - 0.7; v_0 = 1 - (0.7 + 0.2); v_1 = 1 - (0.7 + 0.05)
    np.testing.assert_allclose(error[0, 0], [1 - m[0, 0, 0], 1 - m[0, 0, 0] - m[0, 0, 1], 1 - m[0, 0, 0] - m[0, 0, 2]],
                               rtol=1e-6, atol=1e-7)
    # bin 1, labels (0, 1) are one local class c: every pair of two copies of c is right, dosage-aware v
    dose = 2 * m[0, 1, 0] + 2 * m[0, 1, 1] + m[0, 1, 2]
    np.testing.assert_allclose(error[0, 1], [1 - m[0, 1, 0] - m[0, 1, 1], 1 - dose / 2, 1 - dose / 2],
                               rtol=1e-6, atol=1e-7)
    # sample 1, bin 0, labels (2, 2): a BACKGROUND label in a stored pair carries no class
    dose = m[1, 0, 0] + m[1, 0, 1] + 2 * m[1, 0, 2] + m[1, 0, 3]
    np.testing.assert_allclose(error[1, 0], [1 - m[1, 0, 2], 1 - dose / 2, 1 - dose / 2], rtol=1e-6, atol=1e-7)
    # half-known and unknown pairs carry no pair error; an unknown label no label error
    assert np.isnan(error[1, 1, [0, 2]]).all() and np.isfinite(error[1, 1, 1]) and np.isnan(error[2]).all()


def test_exchanging_ref_and_alt_changes_nothing():
    named, sizes, painted = _fixture()
    plain = posterior_labels(painted, named, sizes)
    swapped = posterior_labels(painted, 1 - named, sizes)
    np.testing.assert_array_equal(plain[0], swapped[0])                     # labels: exact
    np.testing.assert_array_equal(plain[1], swapped[1])                     # the same arithmetic on the same masses


def test_a_product_without_the_posterior_keeps_the_painting_statistic():
    named, sizes, painted = _fixture()
    stored = np.full((3, 2, 3), 0.01, dtype=np.float32)
    bare = SimpleNamespace(**{**vars(painted), "pair_states": None, "pair_masses": None, "label_error": stored})
    classes, error = posterior_labels(bare, named, sizes)
    np.testing.assert_array_equal(classes, [[[0, 1], [0, 1]], [[2, 2], [0, -1]], [[-1, -1], [-1, -1]]])
    np.testing.assert_array_equal(error, stored)                          # an unchanged copy: exact
