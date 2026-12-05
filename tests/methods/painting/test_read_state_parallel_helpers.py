"""The read-state build's parallel helpers (4.34) compute what their NumPy forms compute.

Each helper parallelises a step that ran as serial NumPy inside every painting decode's emission build (cohort
likelihood projection, leave-one-out cohort gather, array cohort gather, count gather, deep-row test, allele coding,
the copy into the fit buffer, the GL gather of a consecutive run). Unchanged copies, integer-valued conversions and
discrete outputs compare exactly by construction; computed floating-point quantities compare within a scientific
tolerance well above last-bit rounding drift (AGENTS 2.6).
"""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import emissions, read_decode, read_inputs, read_operator
from haplotype_reconstruction.science.shared import cohort, observation, reads

pytestmark = pytest.mark.method_unit("pr04")

# AGENTS 2.6: well above float last-bit drift of a few products/sums/divisions, well below any meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def _frozen(array):
    array = np.array(array)
    array.setflags(write=False)
    return array


@pytest.mark.parametrize("law_dtype", [np.float32, np.float64])
def test_background_projection_matches_the_numpy_form(law_dtype):
    rng = np.random.default_rng(1)
    gl = rng.random((3, 5000, 3))
    laws = rng.dirichlet(np.ones(3), size=(3, 5000))[..., [0, 2]].astype(law_dtype)
    laws[0, :2] = [[0.7, 0.6], [1.0, 0.0]]              # q1 below zero is clipped
    for g, q in ((gl, laws), (_frozen(gl), _frozen(laws))):
        np.testing.assert_allclose(observation.background_likelihoods(g, q), observation._background_reference(g, q),
                                   rtol=RTOL, atol=ATOL)
    # a broadcast law takes the NumPy form itself
    np.testing.assert_allclose(observation.background_likelihoods(gl, laws[0]),
                               observation._background_reference(gl, laws[0]), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("samples", [slice(2, 6), slice(None), np.array([4, 0, 7])])
def test_cohort_gathers_match_numpy_indexing(samples):
    rng = np.random.default_rng(2)
    own = _frozen(rng.random((9, 300, 2)).astype(np.float32))
    sums = own.sum(axis=0, dtype=np.float64)
    columns = np.sort(rng.choice(300, size=120, replace=False))
    picked = own[samples, columns] if isinstance(samples, slice) else own[samples[:, None], columns[None, :]]
    # exact: unchanged copy of the stored values
    assert np.array_equal(cohort.gather_laws(own, columns, samples), picked)
    np.testing.assert_allclose(cohort._leave_one_out_rows(own, sums, samples, columns),
                               cohort.painting_leave_one_out(picked, sums[columns], len(own)),
                               rtol=RTOL, atol=ATOL)
    # indices outside the gathers' range take NumPy indexing: a negative one wraps, one past the end raises
    assert np.array_equal(cohort.gather_laws(own, np.array([-1, 3]), samples),
                          own[samples, [-1, 3]] if isinstance(samples, slice) else own[samples[:, None], [[-1, 3]]])
    with pytest.raises(IndexError):
        cohort.gather_laws(own, np.array([0, 300]), samples)


def test_count_gather_and_deep_rows_match_numpy():
    rng = np.random.default_rng(3)
    counts = rng.integers(0, 50, size=(6, 400, 2)).astype(np.int32)
    counts[1] += 30                                      # one sample deep at every site
    rows, sites = np.array([0, 1, 3, 5]), np.sort(rng.choice(400, size=150, replace=False))
    out = np.empty((len(rows), len(sites), 2))
    read_inputs._gather_counts(_frozen(counts), rows, sites, out)
    # exact: integer-valued int32-to-float64 conversion
    assert np.array_equal(out, np.ascontiguousarray(counts[np.ix_(rows, sites)], dtype=np.float64))
    for first, last in ((0, 400), (10, 11), (100, 390)):
        expected = reads.deep_rows(counts[rows, first:last].sum(axis=2), 0, 1e-12)
        assert np.array_equal(reads.deep_count_rows(counts, rows, first, last, 0, 1e-12), expected)
    assert reads.deep_count_rows(counts, rows, 0, 400, 0, 1e-12).tolist() == [False, True, False, False]


def _codes_reference(alt):
    by_site = alt.T
    codes = np.where(by_site == 0.0, 0, np.where(by_site == 1.0, 1, 2)).astype(np.int64)
    codes[:, -1] = np.where(by_site[:, -1] == 0.0, 0, np.where(by_site[:, -1] == 1.0, 1, 3))
    if len(alt) > 1:
        fractional = codes[:, :-1] == 2
        reference = by_site[np.arange(len(by_site)), np.argmax(fractional, axis=1)]
        if np.any(fractional & (by_site[:, :-1] != reference[:, None])):
            return np.empty((0, 0), dtype=np.int64)
    return codes


def test_allele_codes_match_the_numpy_form():
    rng = np.random.default_rng(4)
    alt = rng.choice([0.0, 1.0], size=(6, 500))
    fill = rng.random(500)
    alt = np.where(rng.random((6, 500)) < 0.2, fill[None, :], alt)
    alt[-1] = rng.random(500) * (rng.random(500) < 0.5)
    assert np.array_equal(read_operator._compact_codes(alt), _codes_reference(alt))
    for unshared in (0.3, np.nan):                        # fractional named alleles of one site that differ
        bad = alt.copy()
        bad[0, 7], bad[1, 7] = unshared, 0.4
        assert read_operator._compact_codes(bad).shape == _codes_reference(bad).shape == (0, 0)


def test_fit_buffer_copy_and_consecutive_gather():
    rng = np.random.default_rng(5)
    for dtype in (np.float32, np.float64):
        source = rng.random((3, 4, 70_000)).astype(dtype)
        target = np.zeros((5, 4, 70_000), dtype=dtype)
        read_decode._copy_into(target[1:4], _frozen(source))
        # exact: unchanged copy
        assert np.array_equal(target[1:4], source) and not target[0].any() and not target[4].any()
    gl, observed = rng.random((5, 50, 3)), rng.random((5, 50)) < 0.8
    values, flags = emissions.gather_sites(gl, observed, np.arange(10, 30), slice(1, 4))
    # exact: unchanged copy of gl and discrete observation flags
    assert np.array_equal(values, gl[1:4, 10:30]) and np.array_equal(flags, observed[1:4, 10:30])
