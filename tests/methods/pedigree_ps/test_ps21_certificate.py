"""ps21: the completed-window exclusion certificate.

For a certifiable dyad the scan may stop once a completed window's lower bound plus the contig's log weight proves the
genome threshold (log w_k + log E_k >= log(2N / alpha)); the record then carries that certified lower endpoint and an
unbounded upper endpoint. Otherwise the scan finishes and reduces in the reference order (a point interval). The
observed count always covers the whole contig."""

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import exclusion, exclusion_bound
from tests.methods.pedigree_ps import _exclusion as X

pytestmark = pytest.mark.method_unit("ps21")

ATOL = 1e-9  # as in test_ps20_exclusion


def _score(gl, observed, background, positions, dyads, rates, certifiable, log_weight, n):
    return exclusion_bound.score_contig(
        "c1", gl, observed, positions, np.asarray(dyads, np.int64), X.PARAMETERS, log_weight, n,
        background=background, sample_rates=rates, certifiable=np.asarray(certifiable, bool))


@pytest.mark.parametrize("log_weight", [np.log(1.0), np.log(0.2)])
def test_certificates_prove_the_threshold_and_bound_the_exact_score(log_weight):
    gl, observed, background, positions, rates = X.inputs(11, sites=120)
    gl, observed = X.opposite_homozygotes(gl, observed, 0, 1, np.arange(0, 120, 3))
    dyads = np.array([[0, 1], [1, 0], [2, 3], [4, 5], [3, 0]])
    n = 6
    threshold = exclusion.log_threshold(n, X.PARAMETERS.alpha)
    assert threshold == pytest.approx(np.log(2 * n / X.PARAMETERS.alpha), rel=1e-9)
    ev, work = _score(gl, observed, background, positions, dyads, rates, np.ones(5, bool), log_weight, n)
    exact = np.array([X.log_e(gl, observed, background, positions, a, b, rates) for a, b in dyads])
    certified = np.isinf(ev.log_e_upper)
    assert certified[0] and certified[1]  # the excluded pair certifies
    assert np.all(ev.log_e[certified] + log_weight >= threshold)
    assert np.all(ev.log_e[certified] <= exact[certified] + ATOL)  # a lower endpoint of the exact score
    np.testing.assert_allclose(ev.log_e[~certified], exact[~certified], rtol=0, atol=ATOL)
    np.testing.assert_array_equal(ev.log_e_upper[~certified], ev.log_e[~certified])
    # the count covers the whole contig even when the scan stopped early
    assert ev.observed_sites.tolist() == [int(np.sum(observed[a] & observed[b])) for a, b in dyads]
    assert work["certificate_visited_sites"] < work["full_dyad_sites"]
    assert work["dyads"] == 4  # (0, 1) and (1, 0) are one unordered dyad


def test_certification_changes_no_threshold_decision():
    """The certified and the exact (uncertifiable) runs agree on which dyads reach the threshold."""
    gl, observed, background, positions, rates = X.inputs(12, sites=120)
    for a, b in ((0, 1), (2, 4)):
        gl, observed = X.opposite_homozygotes(gl, observed, a, b, np.arange(a, 120, 4))
    dyads = np.array([(c, p) for c in range(6) for p in range(6) if c < p])
    n, log_weight = 6, np.log(0.5)
    threshold = exclusion.log_threshold(n, X.PARAMETERS.alpha)
    fast, _ = _score(gl, observed, background, positions, dyads, rates, np.ones(len(dyads), bool), log_weight, n)
    slow, _ = _score(gl, observed, background, positions, dyads, rates, np.zeros(len(dyads), bool), log_weight, n)
    reached = slow.log_e + log_weight >= threshold
    margin = np.abs(slow.log_e + log_weight - threshold)
    assert np.all(margin > 1e-6)  # no fixture decision sits at the threshold
    assert np.array_equal(fast.log_e + log_weight >= threshold, reached)
    assert reached.sum() >= 2
    np.testing.assert_array_equal(np.isinf(slow.log_e_upper), np.zeros(len(dyads), bool))


def test_uncertifiable_dyads_never_stop_early():
    """A dyad withheld from certification scans the whole contig even when its score clears the threshold."""
    gl, observed, background, positions, rates = X.inputs(13, sites=60)
    gl, observed = X.opposite_homozygotes(gl, observed, 0, 1, np.arange(60))
    ev, work = _score(gl, observed, background, positions, [[0, 1]], rates, [False], 0.0, 6)
    assert work["certified"] == 0 and work["certificate_visited_sites"] == 60
    np.testing.assert_allclose(ev.log_e[0], X.log_e(gl, observed, background, positions, 0, 1, rates), rtol=0,
                               atol=ATOL)
