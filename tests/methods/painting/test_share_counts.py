"""Short-read foreign-read share count fit (share_counts): kernels, the count table, the alternation of library count
fits and contig site mixtures, censoring, the settle rule, the pooled count share, the run-level count fit task, and
the scored reference-bin runs with the P9 windows placed in them."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel, materialise
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.painting import share_counts
from haplotype_reconstruction.science.painting import share_estimator as p9
from haplotype_reconstruction.science.painting.parameters import PaintingParameters

# Same arithmetic in another evaluation order: far above SIMD/FMA/reduction drift, far below any decision scale.
RTOL = 1e-9
ATOL = 1e-10
# Central finite differences with a relative step of 1e-6 on log likelihoods of O(1e3) nats: truncation and roundoff
# stay below 1e-7 of the derivative, so 1e-5 relative checks the analytic derivative without step-size flakes.
FD_RTOL = 1e-5
TOP = p9.SHARE_GRID[-1]
PLANTED_RATE = 2.0 ** -3          # a grid rate of share_site_error_rates
# Foreign ALT probabilities of the synthetic sites: mostly near 0 or 1, as for founder alleles averaged over donors.
DONOR_VALUES = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
DONOR_WEIGHTS = np.array([0.4, 0.1, 0.1, 0.1, 0.3])
# Libraries (own error e0, foreign share f) of the recovery fixture; the 0.2 library lies far above the grid ceiling.
LIBRARIES = ((0.002, 0.0), (0.001, 0.001), (0.003, 0.003), (0.0015, 0.01), (0.0025, 0.002), (0.001, 0.005))
CONTAMINATED = (0.002, 0.2)


def _logsumexp(*terms):
    stack = np.stack(terms)
    top = stack.max(axis=0)
    safe = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        return np.where(np.isfinite(top), safe + np.log(np.exp(stack - safe).sum(axis=0)), -np.inf)


def _log_ratio(right, wrong, anchor, risk):
    """Log binomial ratio of the called reads at ``risk`` against the anchor error (coefficients cancel)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.where(right > 0, right * (np.log1p(-risk) - np.log1p(-anchor)), 0.0)
                + np.where(wrong > 0, wrong * (np.log(risk) - np.log(anchor)), 0.0))


def _cell_terms(cells, ref_rate, alt_rate, error, share, rows=slice(None)):
    """NumPy reference of one cell's three terms at own error ``error`` and share ``share`` (scalars or per cell)."""
    c = SimpleNamespace(**{k: getattr(cells, k)[rows] for k in
                           ("log_other", "log_ref", "log_alt", "ref", "alt", "donor", "anchor")})
    ref_risk = (1 - share) * (error + ref_rate[rows]) + share * c.donor
    alt_risk = (1 - share) * (error + alt_rate[rows]) + share * (1 - c.donor)
    ref_term = c.log_ref + _log_ratio(c.ref, c.alt, c.anchor, ref_risk)
    alt_term = c.log_alt + _log_ratio(c.alt, c.ref, c.anchor, alt_risk)
    return c, ref_term, alt_term, _logsumexp(c.log_other, ref_term, alt_term)


def _random_table(seed, n_samples=4, sites=(30, 20), depth=12):
    """Cells with all three terms present or absent at random, read counts and donors drawn freely."""
    rng = np.random.default_rng(seed)
    contigs = []
    for n_sites in sites:
        blocks = {}
        for n in range(n_samples):
            chosen = np.sort(rng.choice(n_sites, n_sites - 3, replace=False))
            weights = rng.dirichlet(np.ones(3), size=len(chosen))
            weights[rng.uniform(size=weights.shape) < 0.2] = 0.0
            weights[weights.sum(axis=1) == 0, 1] = 1.0
            weights /= weights.sum(axis=1, keepdims=True)
            alt = rng.integers(0, depth + 1, size=len(chosen))
            blocks[n] = np.column_stack((weights, depth - alt, alt, rng.uniform(0, 1, len(chosen)),
                                         chosen)).astype(np.float64)
        contigs.append((blocks, rng.uniform(0.001, 0.004, n_samples), n_sites))
    return share_counts.table(contigs, n_samples), rng


def test_count_score_matches_the_numpy_count_likelihood_and_its_derivatives():
    cells, rng = _random_table(4301)
    ref_rate = np.where(rng.uniform(size=len(cells.ref)) < 0.3, rng.uniform(0, 0.05, len(cells.ref)), 0.0)
    alt_rate = np.where(rng.uniform(size=len(cells.ref)) < 0.3, rng.uniform(0, 0.05, len(cells.ref)), 0.0)
    n, error, share = 2, 0.0021, 0.0063
    starts, stops = np.ascontiguousarray(cells.offsets[:, n]), np.ascontiguousarray(cells.offsets[:, n + 1])
    rows = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops, strict=True)])

    def kernel(e, f):
        return share_counts.count_score(starts, stops, cells.log_other, cells.log_ref, cells.log_alt, cells.ref,
                                        cells.alt, cells.donor, cells.anchor, ref_rate, alt_rate, float(e), float(f))

    def reference(e, f):
        return _cell_terms(cells, ref_rate, alt_rate, e, f, rows)[3].sum()

    value, d_error, d_share, exposure = kernel(error, share)
    np.testing.assert_allclose(value, reference(error, share), rtol=RTOL, atol=ATOL)
    h_e, h_f = 1e-6 * error, 1e-6 * share
    np.testing.assert_allclose(d_error, (reference(error + h_e, share) - reference(error - h_e, share)) / (2 * h_e),
                               rtol=FD_RTOL)
    np.testing.assert_allclose(d_share, (reference(error, share + h_f) - reference(error, share - h_f)) / (2 * h_f),
                               rtol=FD_RTOL)
    c, ref_term, alt_term, total = _cell_terms(cells, ref_rate, alt_rate, error, share, rows)
    expected = ((np.exp(ref_term - total) + np.exp(alt_term - total)) * (c.ref + c.alt) * (1 - share)).sum()
    np.testing.assert_allclose(exposure, expected, rtol=RTOL, atol=ATOL)
    # Contig ranges are honoured: the second contig alone is the sum of its own cells.
    alone = share_counts.count_score(starts[1:], stops[1:], cells.log_other, cells.log_ref, cells.log_alt, cells.ref,
                                     cells.alt, cells.donor, cells.anchor, ref_rate, alt_rate, error, share)[0]
    np.testing.assert_allclose(alone, _cell_terms(cells, ref_rate, alt_rate, error, share,
                                                  slice(starts[1], stops[1]))[3].sum(), rtol=RTOL, atol=ATOL)


def test_count_cell_sums_assignments_with_multiple_foreign_reads():
    """A held homozygote's reads are each foreign with probability f, so a cell can hold several foreign reads: its
    binomial count term at p = (1 - f)(e0 + s) + f q equals the sum over every read-origin assignment."""
    error, rate, share, donor, anchor = 0.002, 0.013, 0.07, 0.62, 0.004
    ref, alt = 5, 3                                  # a held REF homozygote: the 3 ALT reads are wrong
    retained = multiple = 0.0
    for marks in product((False, True), repeat=ref + alt):
        probability = 1.0
        for read, foreign in enumerate(marks):
            wrong = donor if foreign else error + rate
            probability *= (share if foreign else 1 - share) * (wrong if read < alt else 1 - wrong)
        retained += probability
        if sum(marks[:alt]) >= 2:
            multiple += probability
    assert multiple > retained / 2
    block = np.array([[0.0, 1.0, 0.0, ref, alt, donor, 0.0]])
    cells = share_counts.table([({0: block}, np.array([anchor]), 1)], 1)
    value = share_counts.count_score(np.array([0]), np.array([1]), cells.log_other, cells.log_ref, cells.log_alt,
                                     cells.ref, cells.alt, cells.donor, cells.anchor, np.array([rate]), np.zeros(1),
                                     error, share)[0]
    np.testing.assert_allclose(value, np.log(retained) - np.log(anchor ** alt * (1 - anchor) ** ref),
                               rtol=RTOL, atol=ATOL)


def test_count_fit_can_reach_the_error_floor_with_the_foreign_share_identified():
    """1,000 REF reads at a site where foreign reads show REF and 990 REF / 10 ALT where they show ALT: every wrong
    read is foreign, so the own error sits on its floor and the share is 10 / 1,000."""
    block = np.array([[0, 1, 0, 1000, 0, 0, 0], [0, 1, 0, 990, 10, 1, 1]], dtype=float)
    config = PaintingParameters()
    fitted = share_counts.fit(share_counts.table([({0: block}, np.array([0.002]), 2)], 1), config)
    fit = fitted["counts"][0]
    assert fit["at_floor"] and not (fitted["sites"][0].rate > 0).any()
    # On the floor (at_floor is the exact flag); the optimiser's scaled units leave the value within rounding of it.
    np.testing.assert_allclose(fit["own_error"], config.share_site_error_e0_floor, rtol=RTOL, atol=0)
    np.testing.assert_allclose(fit["count_share"], 0.01, rtol=1e-6, atol=ATOL)
    np.testing.assert_allclose(fit["own_read_exposure"], 1980.0, rtol=1e-6, atol=ATOL)


def test_site_factors_match_the_numpy_directional_bayes_factors():
    cells, rng = _random_table(4302)
    n_samples = cells.offsets.shape[1] - 1
    error = rng.uniform(0.001, 0.003, n_samples)
    share = rng.uniform(0, 0.01, n_samples)
    train = np.array([True, False, True, True])
    rates = np.asarray(PaintingParameters().share_site_error_rates, dtype=np.float64)
    for c in range(len(cells.sites)):
        order, bounds = cells.groups[c]
        out, used = share_counts.site_factors(order, bounds, cells.log_other, cells.log_ref, cells.log_alt,
                                              cells.ref, cells.alt, cells.donor, cells.anchor, cells.sample, error,
                                              share, train, rates)
        expected = np.zeros((cells.sites[c], 2, len(rates)))
        covered = np.zeros(cells.sites[c], dtype=bool)
        first, stop = cells.offsets[c, 0], cells.offsets[c, -1]
        for t in range(first, stop):
            n = cells.sample[t]
            if not train[n]:
                continue
            e, f, q, a = error[n], share[n], cells.donor[t], cells.anchor[t]
            ref, alt = cells.ref[t], cells.alt[t]
            base_ref, base_alt = (1 - f) * e + f * q, (1 - f) * e + f * (1 - q)
            ref_term = cells.log_ref[t] + _log_ratio(ref, alt, a, base_ref)
            alt_term = cells.log_alt[t] + _log_ratio(alt, ref, a, base_alt)
            spike = _logsumexp(cells.log_other[t], ref_term, alt_term)
            shifted_ref = cells.log_ref[t] + _log_ratio(ref, alt, a, base_ref + (1 - f) * rates)
            shifted_alt = cells.log_alt[t] + _log_ratio(alt, ref, a, base_alt + (1 - f) * rates)
            s = cells.site[t]
            expected[s, 0] += _logsumexp(np.full_like(rates, cells.log_other[t]), np.full_like(rates, alt_term),
                                         shifted_ref) - spike
            expected[s, 1] += _logsumexp(np.full_like(rates, cells.log_other[t]), np.full_like(rates, ref_term),
                                         shifted_alt) - spike
            covered[s] = True
        np.testing.assert_array_equal(used, covered)
        np.testing.assert_allclose(out, expected, rtol=RTOL, atol=ATOL)


def test_pooled_scores_sum_the_training_libraries_at_one_share():
    cells, rng = _random_table(4303)
    n_samples = cells.offsets.shape[1] - 1
    ref_rate = np.where(rng.uniform(size=len(cells.ref)) < 0.3, 0.03, 0.0)
    alt_rate = np.zeros(len(cells.ref))
    error = rng.uniform(0.001, 0.003, n_samples)
    train = np.array([True, True, False, True])
    chunks = np.array([0, 7, 40, 41, len(cells.ref)], dtype=np.int64)
    share = 0.004
    out = share_counts.pooled_scores(chunks, cells.log_other, cells.log_ref, cells.log_alt, cells.ref, cells.alt,
                                     cells.donor, cells.anchor, ref_rate, alt_rate, cells.sample, error, train, share)
    _, _, _, total = _cell_terms(cells, ref_rate, alt_rate, error[cells.sample], share)
    total = np.where(train[cells.sample], total, 0.0)
    np.testing.assert_allclose(out, np.add.reduceat(total, chunks[:-1]), rtol=RTOL, atol=ATOL)
    # The pool is the training libraries' count likelihoods with their own errors held.
    by_library = sum(share_counts.count_score(
        np.ascontiguousarray(cells.offsets[:, n]), np.ascontiguousarray(cells.offsets[:, n + 1]), cells.log_other,
        cells.log_ref, cells.log_alt, cells.ref, cells.alt, cells.donor, cells.anchor, ref_rate, alt_rate, error[n],
        share)[0] for n in np.flatnonzero(train))
    np.testing.assert_allclose(out.sum(), by_library, rtol=RTOL, atol=ATOL)


def test_table_is_contig_major_sample_major_and_groups_each_site_in_sample_order():
    def block(sites, reads, weights=(0.1, 0.9, 0.0)):
        rows = [(*weights, 10 - r, r, 0.25, s) for s, r in zip(sites, reads, strict=True)]
        return np.array(rows, dtype=np.float64)

    contigs = [
        ({2: block([3, 0, 3], [1, 2, 3]), 0: block([1, 3], [4, 5])}, np.array([0.001, 0.009, 0.003]), 4),
        ({1: block([0, 1], [6, 7], (0.0, 0.5, 0.5))}, np.array([0.002, 0.004, 0.006]), 2),
    ]
    cells = share_counts.table(contigs, 3)
    np.testing.assert_array_equal(cells.offsets, [[0, 2, 2, 5], [5, 5, 7, 7]])
    np.testing.assert_array_equal(cells.cells, [2, 2, 3])
    np.testing.assert_array_equal(cells.sample, [0, 0, 2, 2, 2, 1, 1])
    np.testing.assert_array_equal(cells.site, [1, 3, 3, 0, 3, 0, 1])
    np.testing.assert_array_equal(cells.alt, [4, 5, 1, 2, 3, 6, 7])
    np.testing.assert_array_equal(cells.ref, 10 - cells.alt)
    # Each cell carries its library's evidence own error on its contig (stored values, compared exactly).
    np.testing.assert_array_equal(cells.anchor, [0.001, 0.001, 0.003, 0.003, 0.003, 0.004, 0.004])
    assert cells.sites == (4, 2)
    np.testing.assert_allclose(np.exp(cells.log_ref[:5]), 0.9, rtol=RTOL)
    assert np.all(cells.log_alt[:5] == -np.inf) and np.all(cells.log_other[5:] == -np.inf)
    order, bounds = cells.groups[0]
    np.testing.assert_array_equal(bounds, [0, 1, 2, 2, 5])
    # site 0: sample 2; site 1: sample 0; site 3: sample 0, then sample 2's two cells in their stored order.
    np.testing.assert_array_equal(order, [3, 0, 1, 2, 4])
    order, bounds = cells.groups[1]
    np.testing.assert_array_equal(bounds, [0, 1, 2])
    np.testing.assert_array_equal(order, [5, 6])


def _synthetic(seed, libraries, sites=(600, 600), depth=40, planted=0.04, anchor=0.002):
    """Clean count cells from p = (1 - f)(e0 + s) + f q: one held homozygote (weight one) per (library, site), held
    ALT at 30 % of sites, PLANTED_RATE directional errors on the held direction at a ``planted`` share of the sites.
    Each library's reads come from their own stream, so dropping a library leaves the others' cells unchanged."""
    contigs, design = [], []
    for c, n_sites in enumerate(sites):
        rng = np.random.default_rng([seed, c])
        q = rng.choice(DONOR_VALUES, size=n_sites, p=DONOR_WEIGHTS)
        held = (rng.uniform(size=n_sites) < 0.3).astype(np.int64)
        rate = np.zeros(n_sites)
        rate[rng.choice(n_sites, int(round(planted * n_sites)), replace=False)] = PLANTED_RATE
        other = np.where(held == 0, q, 1 - q)
        blocks = {}
        for n, (e0, f) in enumerate(libraries):
            wrong = np.random.default_rng([seed, c, n]).binomial(depth, (1 - f) * (e0 + rate) + f * other)
            ref = np.where(held == 0, depth - wrong, wrong)
            blocks[n] = np.column_stack((np.zeros(n_sites), held == 0, held == 1, ref, depth - ref, q,
                                         np.arange(n_sites))).astype(np.float64)
        contigs.append((blocks, np.full(len(libraries), anchor), n_sites))
        design.append((other, held, rate))
    return contigs, design


def _information(design, e0, f, depth=40):
    """Expected information matrix in (own error, share) of one library's cells at its true values."""
    info = np.zeros((2, 2))
    for other, _, rate in design:
        p = (1 - f) * (e0 + rate) + f * other
        gradient = np.stack((np.full_like(p, 1 - f), other - e0 - rate))
        info += depth * (gradient / (p * (1 - p))) @ gradient.T
    return info


@pytest.fixture(scope="module")
def recovery():
    contigs, design = _synthetic(4310, LIBRARIES)
    cells = share_counts.table(contigs, len(LIBRARIES))
    return cells, design, share_counts.fit(cells, PaintingParameters())


def test_fit_recovers_planted_library_shares_own_errors_and_directional_sites(recovery):
    cells, design, fitted = recovery
    assert fitted["settled"] and fitted["passes"] <= PaintingParameters().share_count_passes
    assert fitted["have"].all() and not fitted["censored"].any()
    np.testing.assert_array_equal(fitted["cells"], [1200] * len(LIBRARIES))
    for n, (e0, f) in enumerate(LIBRARIES):
        # Five standard errors of the expected information: a correct maximum-likelihood fit lies outside with
        # probability below 1e-6 per parameter, while a wrong own-error/share split moves it by tens of SEs.
        se = np.sqrt(np.diag(np.linalg.inv(_information(design, e0, f))))
        count = fitted["counts"][n]
        assert abs(count["own_error"] - e0) <= 5 * se[0], (n, count["own_error"], e0, se[0])
        assert abs(count["count_share"] - f) <= 5 * se[1], (n, count["count_share"], f, se[1])
    for (_, held, rate), sites in zip(design, fitted["sites"], strict=True):
        # A planted site carries about 25 extra wrong reads over 240 reads; a null site expects about one, and its
        # directional posterior stays far below one half: the selection is exact.
        planted = np.flatnonzero(rate > 0)
        np.testing.assert_array_equal(np.flatnonzero(sites.rate > 0), planted)
        np.testing.assert_array_equal(sites.direction[planted], held[planted])
        rates = np.asarray(PaintingParameters().share_site_error_rates)
        assert np.all((sites.rate[planted] > rates[-2]) & (sites.rate[planted] <= rates[-1]))


def test_pooled_share_lies_within_the_library_shares_and_has_a_contig_jackknife(recovery):
    _, _, fitted = recovery
    shares = [fitted["counts"][n]["count_share"] for n in range(len(LIBRARIES))]
    assert min(shares) <= fitted["pooled"] <= max(shares)
    assert fitted["pooled_se"] > 0
    one_contig, _ = _synthetic(4310, LIBRARIES, sites=(600,))
    alone = share_counts.fit(share_counts.table(one_contig, len(LIBRARIES)), PaintingParameters())
    # With one contig there is no contig to delete: the jackknife SE is zero by construction.
    assert alone["pooled_se"] == 0.0


def test_pooled_share_recovers_a_common_planted_share():
    common, libraries = 0.004, tuple((e0, 0.004) for e0, _ in LIBRARIES)
    contigs, design = _synthetic(4311, libraries)
    fitted = share_counts.fit(share_counts.table(contigs, len(libraries)), PaintingParameters())
    # The pool solves sum_n score_f,n(e0_hat_n, f) = 0 with each library's own error held at its estimate. To first
    # order its error is sum_n c_n' S_n / sum_n I_ff,n with c_n = (-I_fe (I^-1)_ee, 1 - I_fe (I^-1)_ef), so its
    # variance is sum_n c_n' I_n c_n / (sum_n I_ff,n)^2; five such SEs bound sampling noise.
    variance, weight = 0.0, 0.0
    for e0, f in libraries:
        info = _information(design, e0, f)
        inverse = np.linalg.inv(info)
        c = np.array([-info[1, 0] * inverse[0, 0], 1 - info[1, 0] * inverse[0, 1]])
        variance += c @ info @ c
        weight += info[1, 1]
    se = np.sqrt(variance) / weight
    assert abs(fitted["pooled"] - common) <= 5 * se, (fitted["pooled"], se)


def test_library_above_the_ceiling_is_censored_and_left_out_of_the_pool():
    libraries = LIBRARIES + (CONTAMINATED,)
    contigs, _ = _synthetic(4310, libraries)
    cells = share_counts.table(contigs, len(libraries))
    fitted = share_counts.fit(cells, PaintingParameters())
    np.testing.assert_array_equal(fitted["censored"], [False] * len(LIBRARIES) + [True])
    # The count share is clipped to the grid ceiling by the box bound, so it equals it exactly.
    assert fitted["counts"][len(LIBRARIES)]["count_share"] == TOP
    assert all(row["censored"] == 1 for row in fitted["history"])
    shares = [fitted["counts"][n]["count_share"] for n in range(len(LIBRARIES))]
    assert min(shares) <= fitted["pooled"] <= max(shares) < TOP


def test_library_above_the_ceiling_does_not_change_the_other_libraries_fit(recovery):
    """Libraries first: the first site fit enters at the uncorrected count shares, with the contaminated library
    already censored. (A site fit at share zero trained on it, absorbed its foreign reads as site errors at every
    site and put every other library's own error at the floor and its share at zero.)"""
    _, design, clean = recovery
    contigs, _ = _synthetic(4310, LIBRARIES + (CONTAMINATED,))
    fitted = share_counts.fit(share_counts.table(contigs, len(LIBRARIES) + 1), PaintingParameters())
    for clean_sites, sites in zip(clean["sites"], fitted["sites"], strict=True):
        np.testing.assert_array_equal(np.flatnonzero(sites.rate > 0), np.flatnonzero(clean_sites.rate > 0))
    for n, (e0, f) in enumerate(LIBRARIES):
        # Each fit settles within 1e-6 + 1 % of its shares; both runs share the same fixed point, so they agree
        # within a tenth of a standard error.
        se = np.sqrt(np.diag(np.linalg.inv(_information(design, e0, f))))
        assert abs(fitted["counts"][n]["count_share"] - clean["counts"][n]["count_share"]) <= 0.1 * se[1]
        assert abs(fitted["counts"][n]["own_error"] - clean["counts"][n]["own_error"]) <= 0.1 * se[0]


def test_fit_settles_on_the_site_selection_and_training_set_not_on_the_shares():
    """A pass settles when at most 1 % of the selected (site, direction) entries changed and no library entered or
    left the training set; the count shares are reported, not tested."""
    config = PaintingParameters()
    clean, _ = _synthetic(4312, LIBRARIES, planted=0.0)
    fitted = share_counts.fit(share_counts.table(clean, len(LIBRARIES)), config)
    # No site is selected and no library is censored: the first pass settles although every share moved from zero.
    assert fitted["settled"] and fitted["passes"] == 1
    assert fitted["history"][0]["selected_sites"] == 0 and fitted["history"][0]["largest_share_change"] > 1e-4
    contaminated, _ = _synthetic(4312, LIBRARIES + (CONTAMINATED,), planted=0.0)
    fitted = share_counts.fit(share_counts.table(contaminated, len(LIBRARIES) + 1), config)
    # The first pass censors the contaminated library, so the training set changed; the second pass repeats it.
    assert fitted["settled"] and fitted["passes"] == 2
    assert [row["censored"] for row in fitted["history"]] == [1, 1]
    planted, _ = _synthetic(4310, LIBRARIES)
    cells = share_counts.table(planted, len(LIBRARIES))
    # The first pass's selection is all new against an empty one, so a one-pass cap cannot settle.
    capped = share_counts.fit(cells, replace(config, share_count_passes=1))
    assert capped["passes"] == 1 and not capped["settled"]
    assert capped["history"][0]["selection_changed"] == capped["history"][0]["selected_sites"] > 0
    full = share_counts.fit(cells, config)
    last, before = full["history"][-1], full["history"][-2]
    assert full["settled"] and last["selection_changed"] <= 0.01 * before["selected_sites"]
    assert last["censored"] == before["censored"]


def test_count_fit_task_reports_errors_sites_and_fits_on_the_sample_axis():
    """The run-level count fit (calibration_tasks._count_fit) on synthetic contig share records: own errors on the
    sample axis (NaN without cells), each contig's site fit at its positions, the per-library fits and the summary."""
    from haplotype_reconstruction.stages.painting import calibration_tasks

    libraries = LIBRARIES + (CONTAMINATED,)
    contigs, _ = _synthetic(4310, libraries, sites=(300, 300))
    n_samples = len(libraries) + 1                      # the last sample has no cells (exponential-carry library)
    shards = [dict(contig=f"chr{c}", short_read_support=True, count_samples=tuple(sorted(blocks)),
                   count_positions=np.arange(n_sites) * 100 + 1, anchors=np.r_[anchors, 0.003],
                   **{f"sample_{i}": block for i, block in blocks.items()})
              for c, (blocks, anchors, n_sites) in enumerate(contigs)]
    shards.append(dict(contig="chrX", short_read_support=False, count_samples=(), count_positions=np.empty(0),
                       anchors=np.full(n_samples, 0.002)))
    config = PaintingParameters()
    errors, sites, fits, summary = calibration_tasks._count_fit(shards, config, n_samples)
    fitted = share_counts.fit(share_counts.table(
        [({i: s[f"sample_{i}"] for i in s["count_samples"]}, s["anchors"], len(s["count_positions"]))
         for s in shards[:2]], n_samples), config)
    assert np.isnan(errors[-1]) and fits[-1] is None
    np.testing.assert_allclose(errors[:-1], [fitted["counts"][n]["own_error"] for n in range(len(libraries))],
                               rtol=RTOL, atol=ATOL)
    assert set(sites) == {"chr0", "chr1"}
    for c, name in enumerate(("chr0", "chr1")):
        selected = fitted["sites"][c].rate > 0
        np.testing.assert_array_equal(sites[name]["position"], shards[c]["count_positions"][selected])
        np.testing.assert_array_equal(sites[name]["direction"], 2 * fitted["sites"][c].direction[selected])
    assert set(fits[0]) == {"own_error", "count_share", "own_read_exposure", "at_floor", "iterations",
                            "log_likelihood_gain", "censored", "cells"}
    assert [fit["censored"] for fit in fits[:-1]] == [False] * len(LIBRARIES) + [True]
    assert all(fit["cells"] == 600 for fit in fits[:-1])
    assert summary["passes"] == fitted["passes"] and summary["settled"] == fitted["settled"]
    assert summary["cells"] == 600 * len(libraries) and summary["scored_bins"] == config.share_count_bins
    assert len(summary["history"]) == summary["passes"]
    np.testing.assert_allclose([summary["pooled_count_share"], summary["pooled_count_jackknife_se"]],
                               [fitted["pooled"], fitted["pooled_se"]], rtol=RTOL, atol=ATOL)


def test_fit_does_not_depend_on_the_work_map_and_is_reproducible(recovery):
    cells, _, serial = recovery
    with ThreadPoolExecutor(4) as pool:
        threaded = share_counts.fit(cells, PaintingParameters(), map_work=pool.map)
    again = share_counts.fit(cells, PaintingParameters())
    for other in (threaded, again):
        assert other["passes"] == serial["passes"] and other["settled"] == serial["settled"]
        np.testing.assert_array_equal(other["censored"], serial["censored"])
        np.testing.assert_allclose([other["pooled"], other["pooled_se"]], [serial["pooled"], serial["pooled_se"]],
                                   rtol=RTOL, atol=ATOL)
        for n in serial["counts"]:
            for name in ("own_error", "count_share", "own_read_exposure", "log_likelihood_gain"):
                np.testing.assert_allclose(other["counts"][n][name], serial["counts"][n][name], rtol=RTOL, atol=ATOL)
        for mine, reference in zip(other["sites"], serial["sites"], strict=True):
            np.testing.assert_array_equal(mine.direction, reference.direction)
            np.testing.assert_allclose(mine.rate, reference.rate, rtol=RTOL, atol=ATOL)


def test_scored_runs_cover_the_panel_or_spread_fixed_runs_from_first_to_last():
    length = p9.COUNT_RUN_BINS
    # The whole panel as one run when there is no budget or the budget covers it.
    assert p9.scored_runs(10, None) == [(0, 10)]
    assert p9.scored_runs(10, 10) == p9.scored_runs(10, 50) == [(0, 10)]
    assert p9.scored_runs(0, None) == p9.scored_runs(0, 5) == []
    # A budget below two runs scores one run, at the panel's middle.
    assert p9.scored_runs(300, 5) == [(147, 152)]
    assert p9.scored_runs(300, 2 * length - 1) == [((300 - length) // 2, (300 - length) // 2 + length)]
    for n_bins, budget in ((1000, 100), (1000, 64), (517, 40), (300, 2 * length), (40, 33)):
        runs = p9.scored_runs(n_bins, budget)
        width = min(length, budget)
        assert all(stop - start == width for start, stop in runs)
        assert runs[0][0] == 0 and runs[-1][1] == n_bins
        assert all(left[1] <= right[0] for left, right in zip(runs[:-1], runs[1:], strict=True))
        assert sum(stop - start for start, stop in runs) <= budget
        assert len(runs) == max(1, budget // width)


def test_panel_runs_share_the_contig_budget_in_proportion_to_panel_bins():
    assert p9.panel_runs([100, 300, 0], 40) == [p9.scored_runs(100, 10), p9.scored_runs(300, 30), []]
    assert p9.panel_runs([100, 300], None) == [[(0, 100)], [(0, 300)]]
    # A panel's share is rounded up, so a small panel keeps at least one bin.
    assert p9.panel_runs([2, 1000], 16) == [p9.scored_runs(2, 1), p9.scored_runs(1000, 16)]


def _inside_runs(bin_counts, scored_bins, targets, width, flank):
    """Whether every target window with its flanks lies inside one scored run (contig bin coordinates)."""
    runs, offset = [], 0
    for n_bins, panel in zip(bin_counts, p9.panel_runs(bin_counts, scored_bins), strict=True):
        runs.extend((offset + first, offset + stop) for first, stop in panel)
        offset += n_bins
    return all(any(first <= b - flank and b + width + flank <= stop for first, stop in runs) for b in targets)


def test_run_targets_place_flanked_windows_side_by_side_inside_the_scored_runs():
    flank, per_run = 2, p9.SHARE_WINDOWS_PER_RUN
    bin_counts, budget = [400, 600], 128            # sampled panels: 3 and 4 runs of 16 bins
    single = p9._run_targets(bin_counts, budget, 1, flank)
    # A 16-bin run holds three one-bin windows side by side with their flanks; a sampled panel's run keeps the first
    # and the last. Two three-bin windows (exponential carry) fit, and both are kept.
    assert per_run == 2
    assert len(single) == per_run * 7 and _inside_runs(bin_counts, budget, single, 1, flank)
    first_run = p9.panel_runs(bin_counts, budget)[0][0][0]
    assert single[:2] == [first_run + 2, first_run + 12]
    carry = p9._run_targets(bin_counts, budget, 3, flank)
    assert len(carry) == 2 * 7 and _inside_runs(bin_counts, budget, carry, 3, flank)
    assert carry[:2] == [first_run + 2, first_run + 9]
    # A run too short for one flanked window gets one window at its middle.
    assert p9._run_targets([4], None, 1, flank) == [1]
    assert p9._run_targets([4], None, 3, flank) == [0]
    # A covered panel is one run with every placement, at most SHARE_WINDOWS_PER_CONTIG, thinned evenly.
    assert p9._run_targets([16], None, 1, flank) == [2, 7, 12]
    many = p9._run_targets([5000], None, 1, flank)
    placed = list(range(flank, 5000 - flank - 1 + 1, 1 + 2 * flank))
    assert len(many) == p9.SHARE_WINDOWS_PER_CONTIG and set(many) <= set(placed)
    assert many == sorted(many) and many[0] < placed[len(placed) // 48] and many[-1] > placed[-len(placed) // 48 - 1]


def test_run_placed_windows_are_the_scored_windows_with_their_flanks():
    sites, per_bin = 400, 8
    config = replace(PaintingParameters(), reference_snps_per_bin=per_bin, snps_per_bin=1)
    positions = np.arange(sites, dtype=np.int64) * 90 + 1
    haplotypes = np.random.default_rng(4330).integers(0, 2, size=(2, sites)).astype(np.int8)
    panel = PreparedPanel(0, 0, positions, np.ones(sites, dtype=bool), haplotypes, haplotypes,
                          haplotypes.astype(float), np.ones((2, sites)))
    panels = materialise((FounderComponent(0, 1, np.array([[0], [1]], dtype=np.int32)),), (panel,))
    _, bins = p9.decoding_grid(panels[0], replace(config, snps_per_bin=per_bin))
    assert bins.n_bins == 50
    flank = config.share_flank_windows
    for width in (1, config.share_long_read_windows):
        windows = list(p9._windows(panels, config, width, scored_bins=32, run_placed=True))
        targets = p9._run_targets([50], 32, width, flank)
        assert len(windows) == len(targets) > 0
        for (columns, alleles, (lo, hi)), b in zip(windows, targets, strict=True):
            first, last = int(bins.starts[b - flank]), int(bins.stops[b + width - 1 + flank])
            np.testing.assert_array_equal(columns, np.arange(first, last))
            assert (lo, hi) == (int(bins.starts[b]) - first, int(bins.stops[b + width - 1]) - first)
            assert alleles.shape == (3, last - first)


def test_share_count_parameters_are_positive_integers():
    defaults = PaintingParameters()
    assert defaults.share_count_bins == 2048 and defaults.share_count_passes == 20
    assert replace(defaults, share_count_bins=1, share_count_passes=1).share_count_passes == 1
    for name in ("share_count_bins", "share_count_passes"):
        for bad in (0, -3, 2.5, float("nan")):
            with pytest.raises(SettingsError, match=name):
                replace(defaults, **{name: bad})
