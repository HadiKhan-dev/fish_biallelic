"""DI30 calibration of the search posterior: the held-out carrier map recovers a planted carrier error rate and is the
isotonic maximum-likelihood fit (a flat bin does not move its informative neighbours), the site term recovers a
planted share of failed sites, the calibration is equivariant under exchanging REF and ALT, and its work is linear in
carriers at K = 30 (docs/methods/discovery.md#di30)."""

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
from haplotype_reconstruction.science.shared.parameters import (
    CALIBRATION_EVIDENCE_EDGES,
    CALIBRATION_LOGIT_MAX,
    CALIBRATION_TERM_EDGES,
    RELEASE_POSTERIOR,
)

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
    # 80,000 carriers.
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
    # One |E| bin of aligned ratios +-a with expected counts of a rest that is right with probability h: continuous
    # PAVA recovers the exact analytic maximiser logit h (no sampling noise and no 0.05 grid rounding).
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
        # Bisection accuracy is < 1e-14; 1e-9 is far above float drift and far below any probability scale.
        assert abs(fit.map_logit[60] - np.log(h / (1.0 - h))) <= 1e-9
        assert fit.failure_rate == 0.0 and fit.bins == 1
        np.testing.assert_array_equal(fit.map_logit, np.full(len(fit.map_logit), fit.map_logit[60]))  # filled


def test_a_flat_bin_between_informative_bins_does_not_move_them():
    # Bins 10 and 30 are informative (1e5 carriers at aligned ratios +-8, logit h = 3 and 6). Bin 20 between them has
    # as many carriers, all at aligned ratios +-0.05 (60:40): they say almost nothing about h, its profile rises by
    # about 2 nats over logit 6-30 and its own argmax is the upper bound, above bin 30's. The isotonic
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
    assert fit_calibration(flat(np.zeros(shape)), np.zeros(0)).map_logit[20] > 25.0  # alone: at the upper bound
    fit = fit_calibration(flat(informative(informative(np.zeros(shape), 10, 3.0), 30, 6.0)), np.zeros(0))
    # Bin 10 stays its own unpooled block (identical row solved by the same bisection, so equal within 1e-9).
    assert abs(fit.map_logit[10] - alone[10]) <= 1e-9
    assert abs(fit.map_logit[30] - alone[30]) <= 0.02  # bin 30's curvature dominates the pooled block
    assert fit.map_logit[20] == fit.map_logit[30]  # one pooled block: the same block value by construction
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
    # Swap-symmetric arithmetic yields identical integer bin counts across every carrier.
    np.testing.assert_array_equal(swapped.heldout, terms.heldout)
    np.testing.assert_allclose(swapped.site_llr, terms.site_llr, **TOL)
    np.testing.assert_allclose(swapped.site_frequency, 1.0 - terms.site_frequency, **TOL)
    fit = fit_calibration(*pooled_terms([terms]))
    np.testing.assert_allclose(
        calibrate(1.0 - stored, terms.site_llr, 1.0 - terms.site_frequency, fit),
        1.0 - calibrate(stored, terms.site_llr, terms.site_frequency, fit), **TOL,
    )
    rows, informative = map_rows(stored, terms.site_frequency)
    rows_swapped, informative_swapped = map_rows(1.0 - stored, 1.0 - terms.site_frequency)
    assert np.all(rows[0, :5] == -1) and np.all(rows_swapped[0, :5] == -1)
    np.testing.assert_array_equal(rows_swapped, np.where(rows >= 0, 1 - rows, -1))
    np.testing.assert_array_equal(informative_swapped, informative)


def test_work_is_linear_in_carriers_at_thirty_rows():
    # A sample is a carrier of at most two rows whatever K is: the held-out counts are bounded by 2 N L at K = 30 as at
    # K = 3, and the pair scores are K (K + 1) / 2 per sample (quadratic in K, below the O(K^3) bound).
    rng = np.random.default_rng(2)
    samples, sites = 300, 120
    observed = np.ones((samples, sites), bool)
    for k in (3, 30):
        truth = rng.integers(0, 2, (k, sites))
        pair = rng.integers(0, k, (samples, 2))
        genotype = truth[pair[:, 0]] + truth[pair[:, 1]]
        likelihoods = _reads(genotype, 4, rng)
        stored = np.where(truth == 1, 0.999, 0.001)
        cohort = np.full((samples, sites, 2), 0.25)
        unknown_rate = 1.0 / (2 * samples)
        terms = block_terms(likelihoods, observed, cohort, stored, unknown_rate, TIE)
        first, second, _, _ = assign_states(np.log(likelihoods), cohort, truth, unknown_entry_cost(k, unknown_rate))
        # Exact carrier-count bound: homozygous assignments contribute <= 1 carrier/site, heterozygous <= 2,
        # never scaling with K (even at K = 30).
        max_carriers = int(np.sum(np.where(first == second, 1, 2))) * sites
        assert 0 < terms.heldout.sum() <= max_carriers <= 2 * samples * sites
        assert terms.site_llr.shape == (sites,) and np.all(np.isfinite(terms.site_llr))
        assert terms.site_frequency.shape == (sites,) and np.all(np.isfinite(terms.site_frequency))
        fit = fit_calibration(*pooled_terms([terms]))
        assert fit.carriers == terms.heldout.sum()  # exact copy of pooled integer carrier total
        assert np.all(np.diff(fit.map_logit) >= 0.0)
        # read depth 4 over 120 sites identifies the true pair at both K = 3 and K = 30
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


def test_undetermined_cells_at_half_frequency_are_swap_equivariant():
    # P == 0.5 cells become -1 regardless of site frequency (including f = 1/2), and rows with only -1 are
    # uninformative; both map_rows(p) and map_rows(p, f) agree and are strictly 0/1-swap-equivariant.
    p = np.array([[0.5, 0.5, 0.5], [0.9, 0.1, 0.5]])
    f = np.array([0.5, 0.3, 0.7])
    rows, inf = map_rows(p)
    rows_f, inf_f = map_rows(p, f)
    rows_sw, inf_sw = map_rows(1.0 - p, 1.0 - f)
    np.testing.assert_array_equal(rows, rows_f)
    np.testing.assert_array_equal(inf, inf_f)
    np.testing.assert_array_equal(rows, np.array([[-1, -1, -1], [1, 0, -1]]))
    np.testing.assert_array_equal(inf, np.array([False, True]))
    np.testing.assert_array_equal(rows_sw, np.where(rows >= 0, 1 - rows, -1))
    np.testing.assert_array_equal(inf_sw, inf)

    # Full block_terms with P = 0.5 cells at f = 0.5 (uniform cohort), including homozygous, heterozygous, and
    # single-row carriers plus an uninformative all-0.5 row: exact swap equivariance.
    rng = np.random.default_rng(123)
    samples, sites, k = 60, 40, 3
    truth = rng.integers(0, 2, (k, sites))
    pairs = rng.integers(0, k + 1, (samples, 2))
    a1 = np.where(pairs[:, 0:1] < k, truth[np.minimum(pairs[:, 0], k - 1)], rng.integers(0, 2, (samples, sites)))
    a2 = np.where(pairs[:, 1:2] < k, truth[np.minimum(pairs[:, 1], k - 1)], rng.integers(0, 2, (samples, sites)))
    likelihoods = _reads(a1 + a2, 4, rng)
    observed = np.ones((samples, sites), dtype=bool)
    cohort = np.full((samples, sites, 2), 0.25)  # f = 0.5 at every cell
    stored = np.vstack([np.where(truth == 1, 0.99, 0.01), np.full((1, sites), 0.5)])
    stored[0, :12] = 0.5
    stored[1, 6:18] = 0.5  # overlaps with row 0's -1 cells (tests both-undet and one-undet pair cells)
    t_orig = block_terms(likelihoods, observed, cohort, stored, 0.05, TIE)
    t_swap = block_terms(likelihoods[..., ::-1], observed, cohort[..., ::-1], 1.0 - stored, 0.05, TIE)
    np.testing.assert_array_equal(t_swap.heldout, t_orig.heldout)
    np.testing.assert_allclose(t_swap.site_llr, t_orig.site_llr, **TOL)
    np.testing.assert_allclose(t_swap.site_frequency, 1.0 - t_orig.site_frequency, **TOL)

    # Direct assign_states with -1 entries: swap-equivariant assignments and consistent panel/cohort log-likelihoods.
    logl = np.log(np.clip(likelihoods, 1e-300, None))
    rows_kept, inf_kept = map_rows(stored)
    rows_kept = rows_kept[inf_kept]
    entry = unknown_entry_cost(rows_kept.shape[0], 0.05)
    f1, s1, panel1, coh1 = assign_states(logl, cohort, rows_kept, entry)
    f2, s2, panel2, coh2 = assign_states(
        logl[..., ::-1], cohort[..., ::-1], np.where(rows_kept >= 0, 1 - rows_kept, -1), entry
    )
    np.testing.assert_array_equal(f2, f1)
    np.testing.assert_array_equal(s2, s1)
    np.testing.assert_allclose(panel2, panel1, **TOL)
    np.testing.assert_allclose(coh2, coh1, **TOL)


def test_assign_states_near_ties_are_swap_equivariant_under_perturbation():
    # Pairs (0, 1) and (2, 3) agree on sites 5..L-1 and carry distinct dosages on unobserved sites 0..4 (equal GLs
    # 1/3, 1/3, 1/3), so their exact scores tie while their per-genotype sums read different columns of logl. Under
    # 1e-9 log-likelihood perturbation + REF/ALT swap, sample_tie=0.0 flips ~half the samples on float noise, whereas
    # the default sample tie quantum (2^-13) keeps every assignment invariant.
    rng = np.random.default_rng(77)
    samples, sites = 160, 120
    rows = rng.integers(0, 2, (4, sites))
    mask = rng.random(sites) < 0.5
    rows[2] = np.where(mask, rows[0], rows[1])
    rows[3] = np.where(mask, rows[1], rows[0])
    # Distinct dosages on sites 0..4: pair (0, 1) is dosage 0, pair (2, 3) is dosage 2.
    rows[0, :5] = 0
    rows[1, :5] = 0
    rows[2, :5] = 1
    rows[3, :5] = 1
    likelihoods = np.stack([_reads(rows[0] + rows[1], 4, rng) for _ in range(samples)], axis=0)
    likelihoods[:, :5, :] = 1.0 / 3.0  # unobserved sites: pair (0, 1) and pair (2, 3) tie exactly in score
    cohort = np.stack([rng.uniform(0.05, 0.45, (samples, sites)), rng.uniform(0.05, 0.45, (samples, sites))], axis=-1)
    logl = np.log(np.clip(likelihoods, 1e-300, None))
    logl_sw = logl[..., ::-1]
    logl_pert = logl_sw + rng.uniform(-1e-9, 1e-9, logl_sw.shape)
    entry = 5.0

    fa, sa, _, _ = assign_states(logl, cohort, rows, entry)
    fb, sb, _, _ = assign_states(logl_sw, cohort[..., ::-1], 1 - rows, entry)
    fp, sp, _, _ = assign_states(logl_pert, cohort[..., ::-1], 1 - rows, entry)
    np.testing.assert_array_equal(fb, fa)
    np.testing.assert_array_equal(sb, sa)
    np.testing.assert_array_equal(fp, fa)
    np.testing.assert_array_equal(sp, sa)

    # Confirm the tie quantum was genuinely exercised (zero quantum flips on the same 1e-9 perturbation).
    fa0, sa0, _, _ = assign_states(logl, cohort, rows, entry, sample_tie=0.0)
    fp0, sp0, _, _ = assign_states(logl_pert, cohort[..., ::-1], 1 - rows, entry, sample_tie=0.0)
    assert np.any((fa0 != fp0) | (sa0 != sp0))


def test_rest_cancellation_within_cell_tie_is_excluded():
    # Four homozygous carriers of founder 0 at site 0 with ratios d = [0.1, 0.2, -0.3, 1.7]: holding out carrier 3
    # leaves rest = 0.1 + 0.2 - 0.3, which cancels to ~5.55e-17 in float64 (non-zero, but well below cell_tie).
    # The cancellation guard |rest| > cell_tie excludes carrier 3 so arbitrary ULP sign noise is never binned.
    d_vals = np.array([0.1, 0.2, -0.3, 1.7], dtype=np.float64)
    # Use 12 anchor sites where founder 0 is all-0 and all 4 samples are clearly homozygous 0 so they stay assigned
    # to state (0, 0), plus site 0 carrying the exact d_vals via L(2)/L(0) = exp(d_vals).
    sites = 13
    likelihoods = np.full((4, sites, 3), 1e-4, dtype=np.float64)
    likelihoods[:, 1:, 0] = 0.9998  # anchor sites strongly favour genotype 0
    likelihoods[:, 0, 0] = 1.0 / (1.0 + np.exp(d_vals))
    likelihoods[:, 0, 1] = 1e-4
    likelihoods[:, 0, 2] = np.exp(d_vals) / (1.0 + np.exp(d_vals))
    observed = np.ones((4, sites), dtype=bool)
    cohort = np.full((4, sites, 2), 0.25)
    stored = np.full((1, sites), 0.01)
    # Compare site 0 observed vs unobserved while keeping anchor sites observed for identical state assignments.
    terms_all = block_terms(likelihoods, observed, cohort, stored, 0.01, TIE)
    obs_no0 = observed.copy()
    obs_no0[:, 0] = False
    terms_no0 = block_terms(likelihoods, obs_no0, cohort, stored, 0.01, TIE)
    # Site 0 adds exactly 3 held-out carriers (carriers 0, 1, 2 whose |rest| >= 1.4 > TIE), never carrier 3!
    assert terms_all.heldout.sum() - terms_no0.heldout.sum() == 3.0
    terms_sw = block_terms(likelihoods[..., ::-1], observed, cohort[..., ::-1], 1.0 - stored, 0.01, TIE)
    np.testing.assert_array_equal(terms_sw.heldout, terms_all.heldout)


def test_continuous_pava_avoids_grid_rounding_and_hits_bounds():
    edges = CALIBRATION_TERM_EDGES
    shape = (len(CALIBRATION_EVIDENCE_EDGES) - 1, len(edges) - 1)
    plus = int(np.searchsorted(edges, 3.05, side="right") - 1)
    minus = int(np.searchsorted(edges, -3.05, side="right") - 1)
    a = 0.5 * (edges[plus] + edges[plus + 1])
    right = 1.0 / (1.0 + np.exp(-a))

    # h = 0.8495 has logit ~1.73069 < logit(0.85) ~1.73460; a 0.05 grid rounded this up to 1.75 (p ~0.852 >= 0.85),
    # whereas exact continuous PAVA recovers logit(0.8495) and stays strictly below 0.85.
    h_sub = 0.8495
    counts = np.zeros(shape)
    counts[10, plus] = 1e6 * (h_sub * right + (1.0 - h_sub) * (1.0 - right))
    counts[10, minus] = 1e6 * (h_sub * (1.0 - right) + (1.0 - h_sub) * right)
    fit = fit_calibration(counts, np.zeros(0))
    expected_u = float(np.log(h_sub / (1.0 - h_sub)))
    assert abs(fit.map_logit[10] - expected_u) <= 1e-9  # far above 1e-14 bisection error, far below 0.05 grid step
    assert 1.0 / (1.0 + np.exp(-fit.map_logit[10])) < 0.85

    # Lower boundary: carriers disagree >= 50% -> exact 0.0 by construction.
    counts_lo = np.zeros(shape)
    counts_lo[5, plus] = 400.0
    counts_lo[5, minus] = 600.0
    fit_lo = fit_calibration(counts_lo, np.zeros(0))
    assert fit_lo.map_logit[5] == 0.0  # exact by construction (g(0) <= 0 boundary branch)

    # Upper boundary: 100% agreeing carriers -> exact CALIBRATION_LOGIT_MAX by construction.
    counts_hi = np.zeros(shape)
    counts_hi[5, plus] = 1000.0
    fit_hi = fit_calibration(counts_hi, np.zeros(0))
    assert fit_hi.map_logit[5] == CALIBRATION_LOGIT_MAX  # exact by construction (g(u_max) >= 0 boundary branch)

    # Multi-bin PAVA pooling: bin 5 has higher logit (4.0) than bin 10 (2.0), so PAVA pools them and finds the exact
    # continuous root of their summed profile derivative g(u) = 0.
    counts_pool = np.zeros(shape)
    for row, u_val, weight in ((5, 4.0, 2e5), (10, 2.0, 3e5)):
        h = 1.0 / (1.0 + np.exp(-u_val))
        counts_pool[row, plus] = weight * (h * right + (1.0 - h) * (1.0 - right))
        counts_pool[row, minus] = weight * (h * (1.0 - right) + (1.0 - h) * right)
    fit_pool = fit_calibration(counts_pool, np.zeros(0))
    assert fit_pool.map_logit[5] == fit_pool.map_logit[10]  # exact by construction: same pooled block
    u_hat = float(fit_pool.map_logit[5])
    pooled_plus = counts_pool[5, plus] + counts_pool[10, plus]
    pooled_minus = counts_pool[5, minus] + counts_pool[10, minus]
    grad = (
        pooled_plus * np.expm1(a) / (np.exp(a) + np.exp(-u_hat))
        + pooled_minus * np.expm1(-a) / (np.exp(-a) + np.exp(-u_hat))
    )
    # Normalised derivative at the exact continuous optimum vanishes well below 1e-9.
    assert abs(grad) / (pooled_plus + pooled_minus) <= 1e-9


def test_calibrate_preserves_polarity_prevents_inflation_and_is_swap_equivariant():
    # Cover zero-logit bin, intermediate bin, confident bin, and both clean and strongly failed sites across extreme
    # cohort frequencies opposing and agreeing with raw_p.
    n_e = len(CALIBRATION_EVIDENCE_EDGES) - 1
    map_logit = np.linspace(0.0, 10.0, n_e)
    map_logit[:2] = 0.0  # lowest |E| bins have uninformative h = 0.5
    fit = CalibrationFit(map_logit=map_logit, failure_rate=0.1, carriers=10_000.0, sites=15, bins=n_e)

    raw_vals = np.array([0.0, 0.001, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9, 0.999, 1.0], dtype=np.float64)
    freqs = np.array([0.01, 0.25, 0.5, 0.75, 0.99], dtype=np.float64)
    llrs = np.array([-50.0, 0.0, 50.0], dtype=np.float64)
    site_freq = np.tile(freqs, len(llrs))
    site_llr = np.repeat(llrs, len(freqs))
    raw = np.repeat(raw_vals[:, None], len(site_freq), axis=1)

    cal = calibrate(raw, site_llr, site_freq, fit)
    cal_no_site = calibrate(raw, site_llr, site_freq, CalibrationFit(map_logit, 0.0, 10_000.0, 15, n_e))

    # Zero polarity flips: calibrated posterior never crosses 0.5, and raw == 0.5 stays 0.5 exactly.
    assert np.all(cal[raw > 0.5] >= 0.5)
    assert np.all(cal[raw < 0.5] <= 0.5)
    assert np.all(cal[raw == 0.5] == 0.5)  # exact by construction

    # Failed-site mixture never inflates confidence above P_map (nor invents a call when P_map == 0.5).
    assert np.all(cal[cal_no_site > 0.5] <= cal_no_site[cal_no_site > 0.5])
    assert np.all(cal[cal_no_site < 0.5] >= cal_no_site[cal_no_site < 0.5])
    assert np.all(cal[cal_no_site == 0.5] == 0.5)  # exact by construction

    # Specific extreme checks at strongly failed site (llr = +50, phi ~ 1):
    # - Confident ALT (raw=0.999) with low cohort f=0.01 stops at 0.5 (never flips to REF < 0.5).
    idx_alt_hi = int(np.where(raw_vals == 0.999)[0][0])
    idx_failed_low_f = 2 * len(freqs) + 0  # llr=+50, f=0.01
    assert cal[idx_alt_hi, idx_failed_low_f] == 0.5  # clipped to 0.5 by construction
    # - Uninformative bin (raw=0.6 -> map_logit=0 -> P_map=0.5) with high cohort f=0.99 stays 0.5 (no call invention).
    idx_alt_zero = int(np.where(raw_vals == 0.6)[0][0])
    idx_failed_hi_f = 2 * len(freqs) + 4  # llr=+50, f=0.99
    assert cal_no_site[idx_alt_zero, idx_failed_hi_f] == 0.5  # exact by construction (map_logit == 0)
    assert cal[idx_alt_zero, idx_failed_hi_f] == 0.5  # exact by construction
    # - Weak ALT (raw=0.7 -> 0.5 < P_map < 0.99) with high cohort f=0.99 stays capped at P_map.
    idx_alt_wk = int(np.where(raw_vals == 0.7)[0][0])
    assert 0.5 < cal_no_site[idx_alt_wk, idx_failed_hi_f] < 0.99
    assert abs(cal[idx_alt_wk, idx_failed_hi_f] - cal_no_site[idx_alt_wk, idx_failed_hi_f]) <= 1e-9

    # Strict 0/1 REF/ALT swap equivariance (both probabilities and discrete calls at 0.85 and 0.999).
    cal_sw = calibrate(1.0 - raw, site_llr, 1.0 - site_freq, fit)
    np.testing.assert_allclose(1.0 - cal_sw, cal, **TOL)
    for level in (0.85, RELEASE_POSTERIOR):
        calls = np.where(cal >= level, 1, np.where(1.0 - cal >= level, 0, -1))
        calls_sw = np.where(1.0 - cal_sw >= level, 1, np.where(cal_sw >= level, 0, -1))
        np.testing.assert_array_equal(calls_sw, calls)


@pytest.mark.parametrize("binned", [False, True])
def test_six_row_permutation_invariance_and_swap_equivariance_with_ties(binned):
    """Whole-block AND binned calibration (assign_states -> block_terms -> fit_calibration -> calibrate)
    are strictly row-permutation invariant and 0/1 REF/ALT swap equivariant on a 6-row panel containing
    complementary rows, tied diploid pairs, undetermined cells, contamination, and failed sites."""
    rng = np.random.default_rng(44060 if binned else 44061)
    k, samples, sites = 6, 80, 60
    base_rows = rng.integers(0, 2, size=(k, sites), dtype=np.int64)
    # Build exact ties:
    # - Rows 0 & 1 are complements (0/1 swap == row swap!),
    # - Rows 2 & 3 agree on sites 12..sites-1 and form tied pairs (2, 4) vs (3, 5) on shared genotypes,
    # - Rows 4 & 5 agree on sites 0..35 (creating multi-bin ties on the first half and switches on the second half).
    base_rows[1] = 1 - base_rows[0]
    base_rows[3, 12:] = base_rows[2, 12:]
    base_rows[5, :36] = base_rows[4, :36]
    # Ensure rows 2/3 & 4/5 also create exact pair ties on whole-block genotypes for a subset of samples.
    base_rows[3, :12] = base_rows[2, :12]

    genotypes = np.empty((samples, sites), dtype=np.int64)
    for s in range(samples):
        if s < 20:
            # Exact pair tie between (2, 4) and (3, 4) (plus (2, 5)/(3, 5) on first half)
            a, b = 2, 4
            genotypes[s] = base_rows[a] + base_rows[b]
        elif s < 35:
            # Complementary symmetry pair (0, 1) -> always het!
            genotypes[s] = base_rows[0] + base_rows[1]
        elif s < 50:
            # Recombinant sample switching at midpoint from (0, 2) to (0, 4)
            mid = sites // 2
            genotypes[s, :mid] = base_rows[0, :mid] + base_rows[2, :mid]
            genotypes[s, mid:] = base_rows[0, mid:] + base_rows[4, mid:]
        elif s < 65:
            # Single known + cohort copy (exercises single-row category ties between 2 & 3)
            genotypes[s] = base_rows[2] + (rng.random(sites) < 0.5).astype(np.int64)
        else:
            # General pairs across all 6 rows
            a, b = s % k, (s + 2) % k
            genotypes[s] = base_rows[a] + base_rows[b]

    # Inject 4% carrier contamination and 5% failed sites plus 10% missingness.
    contam = rng.random((samples, sites)) < 0.04
    genotypes = np.where(contam, (genotypes + rng.integers(1, 3, size=(samples, sites))) % 3, genotypes)
    failed = rng.random(sites) < 0.05
    genotypes[:, failed] = rng.integers(0, 3, size=(samples, int(failed.sum())))

    likelihoods = _reads(genotypes, 6, rng)
    observed = rng.random((samples, sites)) >= 0.10
    likelihoods[~observed] = 1.0 / 3.0
    cohort = np.stack(
        [rng.uniform(0.10, 0.45, (samples, sites)), rng.uniform(0.10, 0.45, (samples, sites))],
        axis=-1,
    )
    stored = np.where(base_rows == 1, 0.99, 0.01)
    # Add undetermined P == 0.5 cells to exercise both-known, one-known, and both-undet branches.
    stored[0, 3:7] = 0.5
    stored[1, 3:7] = 0.5
    stored[4, 20:24] = 0.5

    morgans = np.linspace(0.0, 0.008, sites, dtype=np.float64) if binned else None
    logl = np.log(np.clip(likelihoods, 1e-300, None))
    rows_map, _ = map_rows(stored)
    entry = unknown_entry_cost(k, 0.03)

    f_ref, s_ref, p_ref, _ = assign_states(logl, cohort, rows_map, entry, morgans=morgans)
    terms_ref = block_terms(likelihoods, observed, cohort, stored, 0.03, TIE, morgans=morgans)
    fit_ref = fit_calibration(*pooled_terms([terms_ref]))
    cal_ref = calibrate(stored, terms_ref.site_llr, terms_ref.site_frequency, fit_ref)
    assert terms_ref.heldout.sum() > 0.0

    # Verify across 10 diverse permutations of the 6 rows (including full reversal).
    perms = [np.arange(k - 1, -1, -1, dtype=np.int64)] + [rng.permutation(k).astype(np.int64) for _ in range(9)]
    for perm in perms:
        inv_perm = np.argsort(perm)
        inv_ext = np.append(inv_perm, k)
        fp, sp, pp, _ = assign_states(logl, cohort, rows_map[perm], entry, morgans=morgans)
        mapped_a = np.minimum(inv_ext[f_ref], inv_ext[s_ref])
        mapped_b = np.maximum(inv_ext[f_ref], inv_ext[s_ref])
        np.testing.assert_array_equal(fp, mapped_a)
        np.testing.assert_array_equal(sp, mapped_b)
        np.testing.assert_allclose(pp, p_ref, rtol=1e-9, atol=1e-10)

        terms_p = block_terms(likelihoods, observed, cohort, stored[perm], 0.03, TIE, morgans=morgans)
        # Integer held-out bin counts must be exact under any row permutation.
        np.testing.assert_array_equal(terms_p.heldout, terms_ref.heldout)
        np.testing.assert_allclose(terms_p.site_llr, terms_ref.site_llr, rtol=1e-9, atol=1e-10)
        fit_p = fit_calibration(*pooled_terms([terms_p]))
        np.testing.assert_allclose(fit_p.map_logit, fit_ref.map_logit, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(fit_p.failure_rate, fit_ref.failure_rate, rtol=1e-9, atol=1e-10)
        cal_p = calibrate(stored[perm], terms_p.site_llr, terms_p.site_frequency, fit_p)
        np.testing.assert_allclose(cal_p[inv_perm], cal_ref, rtol=1e-9, atol=1e-10)

    # Strict 0/1 REF/ALT swap equivariance on the exact same tied 6-row fixture.
    rows_sw, _ = map_rows(1.0 - stored)
    f_sw, s_sw, p_sw, _ = assign_states(
        np.ascontiguousarray(logl[..., ::-1]),
        np.ascontiguousarray(cohort[..., ::-1]),
        rows_sw,
        entry,
        morgans=morgans,
    )
    np.testing.assert_array_equal(f_sw, f_ref)
    np.testing.assert_array_equal(s_sw, s_ref)
    np.testing.assert_allclose(p_sw, p_ref, rtol=1e-9, atol=1e-10)

    terms_sw = block_terms(
        np.ascontiguousarray(likelihoods[..., ::-1]),
        observed,
        np.ascontiguousarray(cohort[..., ::-1]),
        1.0 - stored,
        0.03,
        TIE,
        morgans=morgans,
    )
    np.testing.assert_array_equal(terms_sw.heldout, terms_ref.heldout)
    np.testing.assert_allclose(terms_sw.site_llr, terms_ref.site_llr, rtol=1e-9, atol=1e-10)
    fit_sw = fit_calibration(*pooled_terms([terms_sw]))
    cal_sw = calibrate(1.0 - stored, terms_sw.site_llr, terms_sw.site_frequency, fit_sw)
    np.testing.assert_allclose(1.0 - cal_sw, cal_ref, rtol=1e-9, atol=1e-10)
