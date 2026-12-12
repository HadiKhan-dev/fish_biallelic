"""ps20: the full-marker exclusion e-value.

Per contig, E_k averages over fixed bets and the deduplicated whole-contig and half-overlapping windows the products of
(1 - bet + bet r) over jointly observed sites; r compares the averaged opposite-homozygote joint likelihood with the
best of the seven Mendelian-compatible pairs, each cell mixed at its sample's outlier rate (and the shared allele
misread rate) against its redraw law. The genome e-value is the weighted mean sum_k w_k E_k with w_k each contig's
configured material over the total. Eligible dyads score the sitewise lower envelope over both samples' rate ranges.
The reference is _exclusion.log_e (NumPy, written from the formulas above)."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.pedigree import ExclusionEvidence
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import exclusion, exclusion_bound
from haplotype_reconstruction.stages.pedigree import exclusion as exclusion_stage
from tests.methods.pedigree_ps import _exclusion as X

pytestmark = pytest.mark.method_unit("ps20")

# Log e-values of ~100 sites: two exact evaluations agree to ~1e-12; 1e-9 nats is far above rounding.
ATOL = 1e-9


def _score(gl, observed, background, positions, dyads, rates, *, certifiable=None, log_weight=np.log(0.5), n=None,
           **kwargs):
    evidence, _ = exclusion_bound.score_contig(
        "c1", gl, observed, positions, np.asarray(dyads, dtype=np.int64), X.PARAMETERS, log_weight,
        len(gl) if n is None else n, background=background, sample_rates=rates,
        certifiable=None if certifiable is None else np.asarray(certifiable, bool), **kwargs)
    return evidence


@pytest.mark.parametrize("seed,misread", [(1, 0.0), (2, 0.0), (3, 0.01)])
def test_exact_scores_match_the_reference(seed, misread):
    gl, observed, background, positions, rates = X.inputs(seed)
    dyads = np.array([(c, p) for c in range(4) for p in range(6) if c != p])
    ev = _score(gl, observed, background, positions, dyads, rates, certifiable=np.zeros(len(dyads), bool),
                allele_misread=misread)
    expected = [X.log_e(gl, observed, background, positions, a, b, rates, d=misread) for a, b in dyads]
    np.testing.assert_allclose(ev.log_e, expected, rtol=0, atol=ATOL)
    np.testing.assert_array_equal(ev.log_e_upper, ev.log_e)  # exact evidence: both endpoints are the score
    assert ev.observed_sites.tolist() == [int(np.sum(observed[a] & observed[b])) for a, b in dyads]
    assert not np.any(ev.certifiable)


def test_symmetric_dyads_are_scored_once_in_request_order():
    """Swapping the two samples changes nothing; each request row gets its unordered dyad's values in order."""
    gl, observed, background, positions, rates = X.inputs(4)
    requests = np.array([[0, 1], [2, 3], [1, 0], [0, 1], [3, 2], [4, 0]])
    ev = _score(gl, observed, background, positions, requests, rates, certifiable=np.zeros(6, bool))
    np.testing.assert_array_equal(ev.dyads, requests)
    np.testing.assert_allclose(ev.log_e[[2, 3]], ev.log_e[0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(ev.log_e[4], ev.log_e[1], rtol=0, atol=1e-10)
    alone = _score(gl, observed, background, positions, [[1, 0]], rates, certifiable=[False])
    np.testing.assert_allclose(alone.log_e[0], ev.log_e[0], rtol=0, atol=1e-10)
    assert ev.observed_sites[0] == ev.observed_sites[2]


def test_genome_e_value_is_the_material_weighted_mean():
    """log sum_k w_k E_k with w_k = m_k / sum m; a contig without material has weight zero (-inf); uninformative
    contigs keep their weight (E = 1 contributes w_k)."""
    morgans = [1.5, 0.0, 2.5, 1.0]
    weights = exclusion.contig_log_weights(morgans)
    np.testing.assert_allclose(np.exp(weights), np.array(morgans) / 5.0, rtol=1e-9, atol=0)
    assert weights[1] == -np.inf
    rng = np.random.default_rng(5)
    dyads = np.array([[0, 1], [1, 2], [2, 0]])
    finite = [w for w in weights if np.isfinite(w)]
    values = [rng.normal(scale=3, size=3) for _ in finite]
    values[1] = np.zeros(3)  # an uninformative contig: E = 1
    evidence = [ExclusionEvidence(f"c{k}", dyads, v, np.full(3, 10), 50, None, log_weight=w)
                for k, (v, w) in enumerate(zip(values, finite))]
    lower, upper, observed = exclusion.combine(evidence)
    expected = np.log(sum(np.exp(w) * np.exp(v) for v, w in zip(values, finite)))
    np.testing.assert_allclose(lower, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(upper, expected, rtol=0, atol=1e-10)
    assert observed.tolist() == [30, 30, 30]


def test_certified_lower_endpoints_keep_their_unbounded_upper_endpoint():
    dyads = np.array([[0, 1]])
    evidence = [ExclusionEvidence("a", dyads, np.array([12.0]), np.array([5]), 9, np.array([np.inf]),
                                  log_weight=np.log(0.25)),
                ExclusionEvidence("b", dyads, np.array([1.0]), np.array([5]), 9, None, log_weight=np.log(0.75))]
    lower, upper, _ = exclusion.combine(evidence)
    np.testing.assert_allclose(lower, np.log(0.25 * np.exp(12.0) + 0.75 * np.exp(1.0)), rtol=0, atol=1e-10)
    assert upper[0] == np.inf


@pytest.mark.parametrize("morgans", [[1.0, -0.5], [1.0, np.inf], [0.0, 0.0], [[1.0, 2.0]]])
def test_invalid_weights_are_refused(morgans):
    with pytest.raises(InputError):
        exclusion.contig_log_weights(morgans)


@pytest.mark.parametrize("seed", [6, 7])
def test_rate_range_envelope_bounds_every_rate_pair(seed):
    """For eligible dyads the score uses the smallest corner ratio of the two samples' rate ranges at every site, so
    it lies below the score at any fixed pair of rates inside the ranges (corners, fitted rates, interior)."""
    gl, observed, background, positions, rates = X.inputs(seed)
    ranges = np.column_stack((rates * 0.2, rates * 4.0))
    dyads = np.array([[0, 1], [2, 3], [4, 5], [1, 4]])
    ev = _score(gl, observed, background, positions, dyads, rates, n=1000,  # a high threshold: no early stop
                sample_rate_profile=tuple(map(tuple, ranges)))
    rng = np.random.default_rng(seed)
    for row, (a, b) in enumerate(dyads):
        trials = [(rates[a], rates[b])] + [(ranges[a, i], ranges[b, j]) for i in (0, 1) for j in (0, 1)]
        trials += [tuple(rng.uniform(ranges[[a, b], 0], ranges[[a, b], 1])) for _ in range(3)]
        for ea, eb in trials:
            r = rates.copy()
            r[a], r[b] = ea, eb
            assert ev.log_e[row] <= X.log_e(gl, observed, background, positions, a, b, r) + ATOL


def test_painting_predictions_leave_both_dyad_members_out_of_the_redraw_law():
    """At a site with repaint predictions the redraw law is (site sum - both members' predictions) / (N - 2)."""
    gl, observed, background, positions, rates = X.inputs(8, n=5)
    rng = np.random.default_rng(8)
    sites = len(positions)
    columns = np.full(sites, -1, dtype=np.int64)
    predicted = np.arange(0, sites, 3)
    columns[predicted] = np.arange(len(predicted))
    own = rng.dirichlet((1, 1, 1), size=(5, len(predicted)))[:, :, ::2].astype(np.float32)
    sums = own.astype(np.float64).sum(axis=0)
    dyads = np.array([[0, 1], [3, 2]])
    ev = _score(gl, observed, background, positions, dyads, rates, certifiable=[False, False],
                painting_predictions=(columns, own, sums))
    for row, (a, b) in enumerate(dyads):
        redraw = [None] * sites
        for k, site in enumerate(predicted):
            redraw[site] = (sums[k] - own[a, k].astype(np.float64) - own[b, k].astype(np.float64)) / 3.0
        expected = X.log_e(gl, observed, background, positions, a, b, rates, redraw=redraw)
        np.testing.assert_allclose(ev.log_e[row], expected, rtol=0, atol=ATOL)


def test_flagged_samples_keep_a_working_score_without_certification():
    """A sample in a fitted sharing library, or with an unresolved rate, withholds certification from its dyads: they
    keep the full scalar working score (exact, finite upper endpoint) and stay compatible for the count decision."""
    gl, observed, background, positions, rates = X.inputs(9, n=5)
    gl, observed = X.opposite_homozygotes(gl, observed, 0, 1, np.arange(0, 80, 2))
    gl, observed = X.opposite_homozygotes(gl, observed, 2, 3, np.arange(0, 80, 2))
    law = np.full((5, len(positions), 2), 1.0 / 3, dtype=np.float32)
    evidence = ContigEvidence(payload_identity="ps20", contig="c1", sample_ids=tuple("abcde"),
                              positions=positions, counts=None, likelihoods=gl, observed=observed,
                              discovery_sites=np.ones(len(positions), bool), founder_excluded=np.zeros(5, bool),
                              site_information=np.zeros(len(positions), dtype=np.float64), loo_frequencies=law)
    dyads = np.array([[0, 1], [2, 3], [4, 0]])
    sharing = (False, True, False, False, False)  # sample b
    top = (False, False, False, False, True)  # sample e
    ev = exclusion_stage.run("c1", evidence, dyads, X.PARAMETERS, np.log(0.5), 5, sample_rates=tuple(rates),
                             sharing=sharing, rate_at_top=top)
    assert ev.certifiable.tolist() == [False, True, False]
    assert np.isfinite(ev.log_e_upper[0]) and ev.log_e_upper[0] == ev.log_e[0]
    assert ev.log_e_upper[1] == np.inf  # the unflagged excluded pair certifies
    # The stored uniform redraw law is float32. Form the same dot product in the reference.
    q = float(law[0, 0, 0])
    background = gl @ np.array([q, 1 - 2 * q, q])
    expected = X.log_e(gl, observed, background, positions, 0, 1, rates)
    np.testing.assert_allclose(ev.log_e[0], expected, rtol=0, atol=ATOL)


def test_invalid_inputs_are_refused():
    gl, observed, background, positions, rates = X.inputs(10)
    dyads = np.array([[0, 1]])
    for kwargs in (dict(log_weight=0.1), dict(log_weight=np.nan)):
        with pytest.raises(InputError):
            _score(gl, observed, background, positions, dyads, rates, **kwargs)
    with pytest.raises(InputError):
        _score(gl, observed, background, positions, dyads, np.append(rates[:-1], 1.0))
    with pytest.raises(InputError):
        _score(gl, observed, background, positions, dyads, rates[:-1])
    with pytest.raises(InputError):
        _score(gl, observed, background[:, :-1], positions, dyads, rates)
    bad_ranges = tuple((r * 2, r * 3) for r in rates)  # does not contain the fitted rate
    with pytest.raises(InputError):
        _score(gl, observed, background, positions, dyads, rates, sample_rate_profile=bad_ranges)
