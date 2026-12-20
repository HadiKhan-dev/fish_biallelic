"""Independent site, mixture and read-offset checks for calibration."""
import numpy as np
import pytest
from scipy.stats import binom

from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared import calibration as cal, reads


def test_failure_mle_weak_and_flat_terms():
    assert cal._failure_rate(np.full(100, 0.01)) == cal._FAILURE_BOUNDS[1]  # constrained endpoint
    assert cal._failure_rate(np.zeros(20)) == cal._FAILURE_BOUNDS[0]  # continuous lower-bound limit (D03-64)
    # At a perfect indicator, m failed sites of n give the binomial MLE. Tolerance exceeds solver error.
    assert cal._failure_rate(np.array([np.inf] + [-np.inf] * 7)) == pytest.approx(0.125, abs=1e-9)
    rng = np.random.default_rng(448)
    truth = rng.random(20000) < 0.08
    # N(+1,1) vs N(-1,1) measurements have log odds 2x. Sampling uncertainty dominates roundoff.
    llr = rng.normal(np.where(truth, 2.0, -2.0), 2.0)
    assert abs(cal._failure_rate(llr) - truth.mean()) < 0.01


@pytest.mark.parametrize("mapped", [False, True])
def test_one_unresolved_row_inherited_twice(mapped):
    gl = np.array([[[0.98, 0.01, 0.01], [0.01, 0.98, 0.01]]])
    cohort = np.full((1, 2, 2), 0.25)
    m = np.array([0.0, 0.005]) if mapped else None
    first, second, panel, background = cal.assign_states(
        np.log(gl), cohort, np.array([[0, -1]]), 10.0, morgans=m
    )
    assert first[0] == second[0] == 0
    # Exact marginal over the two equally likely homozygotes. Allow log-space summation noise.
    assert np.exp(panel[0, 1]) == pytest.approx(0.01, abs=1e-9)
    assert np.exp(background[0, 1]) == pytest.approx(0.495, abs=1e-9)


@pytest.mark.parametrize("budget", [1, 1 << 28])
def test_independent_offset_law_and_spike(budget):
    p = ReadStateParameters()
    coverage = np.array([0.36, 0.62])
    tables = reads.build_tables(
        np.array([0, 5000]), reads.no_survival(p), coverage, 16, 1, p, max_table_bytes=budget
    )
    posterior, _, _ = reads.offset_operators_fast(np.zeros((2, 2), np.int64), coverage, 0.2, tables)
    # A complete refresh has the same arrival distribution as entry. Allow normalisation noise.
    np.testing.assert_allclose(posterior[0], posterior[1], atol=1e-9, rtol=1e-9)
    spike = 2_000_000
    _, called, _ = reads._offset_inputs(np.array([[1, spike], [3, 0]]), 0.2, tables)
    offset = np.arange(tables.offsets)
    logp = binom.logpmf(offset, offset + spike, 0.2)
    np.testing.assert_allclose(called[0, 1], np.exp(logp - logp.max()), atol=1e-9, rtol=1e-9)
