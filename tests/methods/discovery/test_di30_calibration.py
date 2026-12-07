"""DI30 calibration of the search posterior: the held-out carrier map recovers a planted carrier error rate and is the
isotonic maximum-likelihood fit (a flat bin does not move its informative neighbours), the site term recovers a
planted share of failed sites, the calibration is equivariant under exchanging REF and ALT, and its work is linear in
carriers at K = 30 (docs/methods/discovery.md#di30)."""

import time

import numpy as np
import pytest

from haplotype_reconstruction.science.shared.calibration import (
    CalibrationFit,
    assign_states,
    block_terms,
    calibrate,
    calibrate_rows,
    fit_calibration,
    map_rows,
    pooled_terms,
    unknown_entry_cost,
)
from haplotype_reconstruction.science.shared.parameters import CALIBRATION_EVIDENCE_EDGES, CALIBRATION_TERM_EDGES

pytestmark = pytest.mark.method_unit("di30")

TIE = 2.0 ** -14
ERROR = 0.01  # read error of the synthetic reads
# Probabilities and log-likelihood ratios recomputed after exchanging REF and ALT: the same sums in another order, so
# 1e-9 is far above last-bit drift and far below any decision scale.
TOL = dict(rtol=1e-9, atol=1e-9)


def _reads(genotype, depth, rng):
    """Genotype likelihoods float64[N, L, 3] of `depth` reads per cell with read error ERROR."""
    alt_share = np.array([ERROR, 0.5, 1.0 - ERROR])
    alt = rng.binomial(depth, alt_share[genotype])
    return alt_share ** alt[..., None] * (1.0 - alt_share) ** (depth - alt)[..., None]


def _block(seed, *, samples=400, rows=3, sites=200, contamination=0.0, failed_share=0.0, depth=3):
    """One row and one unexplained copy per sample: the row's allele (flipped with probability `contamination`, the
    carrier error) and a cohort draw at frequency 1/2. At a failed site every sample's first copy is a cohort draw too.
    Returns likelihoods, observed, cohort, stored P(ALT) of the true rows, and the failed sites."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, (rows, sites))
    founder = rng.integers(0, rows, samples)
    first = truth[founder] ^ (rng.random((samples, sites)) < contamination)
    failed = rng.random(sites) < failed_share
    first[:, failed] = rng.random((samples, int(failed.sum()))) < 0.5
    second = (rng.random((samples, sites)) < 0.5).astype(np.int64)
    likelihoods = _reads(first + second, depth, rng)
    cohort = np.full((samples, sites, 2), 0.25)  # ALT frequency 1/2 at every cell
    stored = np.where(truth == 1, 0.999, 0.001)
    return likelihoods, np.ones((samples, sites), dtype=bool), cohort, stored, failed


@pytest.mark.parametrize("contamination", [0.01, 0.05])
def test_heldout_map_recovers_a_planted_carrier_error_rate(contamination):
    # Every cell's evidence is far from zero, so the rest of a cell's carriers always favours the true allele, and a
    # held-out carrier disagrees beyond its likelihood ratio only through the planted carrier errors: the map states
    # P(wrong) = the planted rate. (A bin identifies only the agreement q = h (1 - r) + (1 - h) r, so the map is
    # conservative here: these cells are all right; docs/methods/discovery.md#di30.) The carriers' ratios are exact
    # (the unexplained partner is a cohort draw), so the estimate is unbiased; 0.005 covers its sampling noise over
    # 80,000 carriers and the logit grid's step.
    likelihoods, observed, cohort, stored, _ = _block(7, contamination=contamination)
    terms = block_terms(likelihoods, observed, cohort, stored, 0.3, TIE)
    fit = fit_calibration(*pooled_terms([terms]))
    counts = terms.heldout.sum(axis=1)
    wrong = 1.0 / (1.0 + np.exp(fit.map_logit))
    assert counts.sum() == 80_000  # one carrier per sample and site
    assert abs(float(wrong @ counts / counts.sum()) - contamination) < 0.005
    assert np.all(np.diff(fit.map_logit) >= 0.0)


def test_map_without_carrier_errors_is_confident():
    likelihoods, observed, cohort, stored, _ = _block(3)
    heldout, site_llr = pooled_terms([block_terms(likelihoods, observed, cohort, stored, 0.3, TIE)])
    fit = fit_calibration(heldout, site_llr)
    counts = heldout.sum(axis=1)
    assert float((1.0 / (1.0 + np.exp(fit.map_logit))) @ counts / counts.sum()) < 1e-3


def test_site_term_recovers_a_planted_share_of_failed_sites():
    likelihoods, observed, cohort, stored, failed = _block(11, sites=400, failed_share=0.05)
    # A kept cell's evidence is hundreds of nats, so all its held-out carriers sit in the top |E| bin, and the bins
    # below hold only failed-site carriers (h about 1/2). The stored posterior is read in the bin of its own |logit|,
    # so it is stored as selection stores most cells, exactly 0 or 1 (the top bin), where its evidence is.
    stored = np.round(stored)
    terms = block_terms(likelihoods, observed, cohort, stored, 0.3, TIE)
    fit = fit_calibration(*pooled_terms([terms]))
    # 400 samples per site separate the classes completely, so s is the planted share of these sites
    assert abs(fit.failure_rate - failed.mean()) < 0.005
    calibrated = calibrate(stored, terms.site_llr, terms.site_frequency, fit)
    # a failed site's allele is the cohort's draw (1/2 here); a kept site keeps its mapped confidence
    np.testing.assert_allclose(calibrated[:, failed], 0.5, atol=1e-6)
    assert np.all(np.abs(calibrated[:, ~failed] - 0.5) > 0.4)


def test_fit_maximises_the_two_point_likelihood():
    # One |E| bin of aligned ratios +-a with expected counts of a rest that is right with probability h: the grid value
    # nearest logit h maximises the criterion (no sampling noise).
    edges = CALIBRATION_TERM_EDGES
    plus = int(np.searchsorted(edges, 3.05, side="right") - 1)
    minus = int(np.searchsorted(edges, -3.05, side="right") - 1)
    a = 0.5 * (edges[plus] + edges[plus + 1])
    for h in (0.9, 0.999, 0.99999):
        counts = np.zeros((len(CALIBRATION_EVIDENCE_EDGES) - 1, len(edges) - 1))
        right = 1.0 / (1.0 + np.exp(-a))
        counts[60, plus] = 1e7 * (h * right + (1.0 - h) * (1.0 - right))
        counts[60, minus] = 1e7 * (h * (1.0 - right) + (1.0 - h) * right)
        fit = fit_calibration(counts, np.zeros(0))
        assert abs(fit.map_logit[60] - np.log(h / (1.0 - h))) <= 0.05  # the grid's step
        assert fit.failure_rate == 0.0 and fit.bins == 1
        np.testing.assert_array_equal(fit.map_logit, np.full(len(fit.map_logit), fit.map_logit[60]))  # filled


def test_a_flat_bin_between_informative_bins_does_not_move_them():
    # Bins 10 and 30 are informative (1e5 carriers at aligned ratios +-8, logit h = 3 and 6). Bin 20 between them has
    # as many carriers, all at aligned ratios +-0.05 (60:40): they say almost nothing about h, its profile rises by
    # about 2 nats over logit 6-30 and its own argmax is the grid's end, above bin 30's. The isotonic
    # maximum-likelihood fit pools bins 20 and 30 and re-maximises their summed profile, which bin 30's curvature
    # dominates; a pool of the bins' argmaxes weighted by carrier counts would put both near 18.
    edges = CALIBRATION_TERM_EDGES
    shape = (len(CALIBRATION_EVIDENCE_EDGES) - 1, len(edges) - 1)
    plus = int(np.searchsorted(edges, 8.05, side="right") - 1)
    minus = int(np.searchsorted(edges, -8.05, side="right") - 1)
    right = 1.0 / (1.0 + np.exp(-0.5 * (edges[plus] + edges[plus + 1])))

    def informative(counts, row, logit_h):
        h = 1.0 / (1.0 + np.exp(-logit_h))
        counts[row, plus] = 1e5 * (h * right + (1.0 - h) * (1.0 - right))
        counts[row, minus] = 1e5 * (h * (1.0 - right) + (1.0 - h) * right)
        return counts

    def flat(counts):
        counts[20, int(np.searchsorted(edges, 0.05, side="right") - 1)] = 6e4
        counts[20, int(np.searchsorted(edges, -0.05, side="right") - 1)] = 4e4
        return counts

    alone = {row: fit_calibration(informative(np.zeros(shape), row, logit_h), np.zeros(0)).map_logit[row]
             for row, logit_h in ((10, 3.0), (30, 6.0))}
    assert fit_calibration(flat(np.zeros(shape)), np.zeros(0)).map_logit[20] > 25.0  # alone: near the grid's end
    fit = fit_calibration(flat(informative(informative(np.zeros(shape), 10, 3.0), 30, 6.0)), np.zeros(0))
    # Grid values compared within 1e-12 (far below the grid's 0.05 step); bin 10 stays its own block.
    assert abs(fit.map_logit[10] - alone[10]) <= 1e-12
    assert abs(fit.map_logit[30] - alone[30]) <= 0.05 + 1e-12  # at most one grid step
    assert fit.map_logit[20] == fit.map_logit[30]  # one pooled block: the same grid value by construction
    assert np.all(np.diff(fit.map_logit) >= 0.0)


def test_calibration_is_equivariant_under_exchanging_ref_and_alt():
    likelihoods, observed, cohort, stored, _ = _block(5, samples=120, sites=150, contamination=0.03,
                                                      failed_share=0.05)
    rng = np.random.default_rng(1)
    stored = np.clip(stored + rng.normal(0.0, 0.2, stored.shape), 0.0, 1.0)  # stored posteriors of every size
    stored[0, :5] = 0.5  # undetermined alleles
    observed[rng.random(observed.shape) < 0.2] = False
    cohort = np.stack([rng.uniform(0.05, 0.5, observed.shape), rng.uniform(0.05, 0.45, observed.shape)], axis=-1)
    terms = block_terms(likelihoods, observed, cohort, stored, 0.02, TIE)
    swapped = block_terms(likelihoods[..., ::-1], observed, cohort[..., ::-1], 1.0 - stored, 0.02, TIE)
    # A carrier lands in the same bins after the exchange unless its ratio sits within rounding of a bin edge.
    assert np.abs(terms.heldout - swapped.heldout).sum() <= 2
    np.testing.assert_allclose(swapped.site_llr, terms.site_llr, **TOL)
    np.testing.assert_allclose(swapped.site_frequency, 1.0 - terms.site_frequency, **TOL)
    fit = fit_calibration(*pooled_terms([terms]))
    np.testing.assert_allclose(
        calibrate(1.0 - stored, terms.site_llr, 1.0 - terms.site_frequency, fit),
        1.0 - calibrate(stored, terms.site_llr, terms.site_frequency, fit), **TOL,
    )
    rows, informative = map_rows(stored, terms.site_frequency)
    rows_swapped, informative_swapped = map_rows(1.0 - stored, 1.0 - terms.site_frequency)
    np.testing.assert_array_equal(rows_swapped, 1 - rows)
    np.testing.assert_array_equal(informative_swapped, informative)


def test_work_is_linear_in_carriers_at_thirty_rows():
    # A sample is a carrier of at most two rows whatever K is: the held-out counts are bounded by 2 N L at K = 30 as at
    # K = 3, and the pair scores are K (K + 1) / 2 per sample (quadratic in K, below the O(K^3) bound).
    rng = np.random.default_rng(2)
    samples, sites = 300, 120
    for k in (3, 30):
        truth = rng.integers(0, 2, (k, sites))
        pair = rng.integers(0, k, (samples, 2))
        genotype = truth[pair[:, 0]] + truth[pair[:, 1]]
        likelihoods = _reads(genotype, 4, rng)
        stored = np.where(truth == 1, 0.999, 0.001)
        cohort = np.full((samples, sites, 2), 0.25)
        start = time.perf_counter()
        terms = block_terms(likelihoods, np.ones((samples, sites), bool), cohort, stored, 1.0 / (2 * samples), TIE)
        elapsed = time.perf_counter() - start
        assert terms.heldout.sum() <= 2 * samples * sites
        assert elapsed < 5.0
        first, second, _, _ = assign_states(np.log(likelihoods), cohort, truth, unknown_entry_cost(k, 1.0 / (2 * samples)))
        # read depth 4 over 120 sites identifies the true pair
        assert np.mean((first == pair.min(axis=1)) & (second == pair.max(axis=1))) > 0.95


def test_without_carriers_or_sites_the_stored_posterior_is_kept():
    fit = fit_calibration(np.zeros((len(CALIBRATION_EVIDENCE_EDGES) - 1, len(CALIBRATION_TERM_EDGES) - 1)), np.zeros(0))
    assert fit.map_logit.size == 0 and fit.failure_rate == 0.0
    stored = np.array([[0.2, 0.5, 0.97]])
    np.testing.assert_array_equal(calibrate(stored, np.zeros(3), np.full(3, 0.4), fit), stored)
    kept = np.array([True, False, True, False])
    full = np.array([[0.2, 0.7, 0.97, 0.5]])
    terms = type("Terms", (), dict(site_llr=np.zeros(2), site_frequency=np.full(2, 0.4)))()
    np.testing.assert_array_equal(calibrate_rows(full, kept, terms, fit), full)
    assert isinstance(fit, CalibrationFit) and fit.summary()["sites"] == 0
