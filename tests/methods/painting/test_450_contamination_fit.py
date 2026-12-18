"""The contamination fit's own read error is continuous (4.50): alpha no longer absorbs own error that lies between
the points of a grid or above its top, in the population fit, its alpha = 0 reference, the donor ranking and the
donor fit."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import contamination as model
from haplotype_reconstruction.science.painting.parameters import (
    CONTAMINATION_ALPHA_FLOOR,
    CONTAMINATION_DONOR_RESIDUAL,
    CONTAMINATION_Z_FLOOR,
)

# Continuous comparisons of fitted values: the solver stops at 1e-12 (absolute in alpha, relative in the own error),
# so 1e-8 sits far above its resolution and float64 rounding and far below any alpha or error of interest.
TOLERANCE = 1e-8


def _expected_cells(alpha, error, heterozygote=0.5, reads=300_000.0, bins=(13, 51, 90, 128, 166, 205, 243)):
    """Noise-free (g, q-bin) cells of a library: expected ALT and REF read sums at seven q bins, the genotypes in
    Hardy-Weinberg proportion at the bin centre."""
    centres = model.Q_CENTRES[list(bins)]
    depth = np.zeros((3, model.Q_BINS))
    depth[:, list(bins)] = np.stack(((1 - centres) ** 2, 2 * centres * (1 - centres), centres**2)) * reads / len(bins)
    theta = model.own_probabilities(error, heterozygote)[:, None]
    p = (1 - alpha) * theta + alpha * model.Q_CENTRES[None, :]
    return depth * p, depth * (1 - p)


@pytest.mark.parametrize("error", [0.00115, 0.0145, 0.0155, 0.03, 0.04])
def test_clean_library_has_no_alpha_at_any_own_error(error):
    """A clean library's own error between two points of the 4.49 grid (1.45 %, 1.55 %) or above its top (3 %, 4 %) is
    fitted as own error: no foreign share, no likelihood gain (4.49: 0.96 % and 1.27 % foreign reads at 1.45 % and
    1.55 %, both corrected)."""
    fit = model.fit_population(*_expected_cells(0.0, error), heterozygote=0.5)
    assert fit.alpha <= TOLERANCE
    np.testing.assert_allclose(fit.error, error, rtol=TOLERANCE)
    assert fit.statistic <= 1e-6  # log-likelihood units: rounding of sums of 3e5 reads, against a flag line of 16


@pytest.mark.parametrize(("alpha", "error"), [(0.02, 0.0145), (0.08, 0.004), (0.005, 0.03), (0.3, 0.0002)])
def test_noise_free_mixture_is_recovered(alpha, error):
    fit = model.fit_population(*_expected_cells(alpha, error), heterozygote=0.5)
    np.testing.assert_allclose(fit.alpha, alpha, atol=TOLERANCE)
    np.testing.assert_allclose(fit.error, error, rtol=1e-6)  # the own error is less sharply determined than alpha
    # Whether the mixture clears the flag line is a matter of signal, not of the solver: 0.5 % foreign reads
    # against a 3 % own error gain 6.8 nats on this fixture's reads, the other three far more than 16.
    assert fit.statistic > (CONTAMINATION_Z_FLOOR**2 if alpha >= 0.02 else 1.0)


def _dense_maximum(alt, ref, heterozygote, foreign):
    """(log likelihood, alpha, error) at the maximum over a two-level dense own-error grid, alpha by bisection of its
    score at each error: an independent reference for the solver."""
    slope = np.repeat([1.0, 0.0, -1.0], len(foreign))
    base = np.repeat([0.0, heterozygote, 1.0], len(foreign))
    f = np.tile(foreign, 3)
    a, r = alt.ravel(), ref.ravel()

    def level(errors):
        theta = slope * errors[:, None] + base
        low, high = np.zeros(len(errors)), np.full(len(errors), model.ALPHA_BOUNDS[1])

        def score(alpha):
            p = (1 - alpha)[:, None] * theta + alpha[:, None] * f
            return ((f - theta) / p) @ a - ((f - theta) / (1 - p)) @ r

        rises, still = score(low) > 0, score(high) > 0
        for _ in range(60):
            middle = 0.5 * (low + high)
            up = score(middle) > 0
            low, high = np.where(up, middle, low), np.where(up, high, middle)
        alpha = np.where(~rises, 0.0, np.where(still, model.ALPHA_BOUNDS[1], 0.5 * (low + high)))
        p = (1 - alpha)[:, None] * theta + alpha[:, None] * f
        return np.log(p) @ a + np.log1p(-p) @ r, alpha

    grid = np.geomspace(*model.ERROR_BOUNDS, 400)
    values, _ = level(grid)
    best = int(np.argmax(values))
    fine = np.geomspace(grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)], 400)
    values, alphas = level(fine)
    best = int(np.argmax(values))
    return float(values[best]), float(alphas[best]), float(fine[best])


@pytest.mark.parametrize("seed", range(6))
def test_fit_is_the_maximum_of_the_cells_likelihood(seed):
    """Sampled cells at random alpha, own error (0.02 % to 8 %, on no grid) and heterozygote mean: the fit's log
    likelihood is not below a dense independent scan's, and its alpha and own error agree with the scan's."""
    rng = np.random.default_rng(4500 + seed)
    error = float(np.exp(rng.uniform(np.log(2e-4), np.log(0.08))))
    alpha = float(rng.choice([0.0, rng.uniform(0.0, 0.02), rng.uniform(0.02, 0.3)]))
    heterozygote = float(rng.uniform(0.44, 0.56))
    centres = model.Q_CENTRES
    weight = rng.random(model.Q_BINS)
    depth = np.stack((weight * (1 - centres) ** 2, 2 * weight * centres * (1 - centres), weight * centres**2))
    depth = rng.poisson(depth / depth.sum() * 200_000)
    p = (1 - alpha) * model.own_probabilities(error, heterozygote)[:, None] + alpha * centres[None, :]
    alt = rng.binomial(depth, p).astype(float)
    ref = depth - alt
    fit = model.fit_population(alt, ref, heterozygote)
    value, dense_alpha, dense_error = _dense_maximum(alt, ref, heterozygote, centres)
    # 1e-6 log-likelihood units: the scan's own resolution (its second level resolves the error to 1e-4 relative)
    assert fit.log_likelihood >= value - 1e-6
    np.testing.assert_allclose(fit.alpha, dense_alpha, atol=1e-5)
    np.testing.assert_allclose(fit.error, dense_error, rtol=1e-3)
    assert model.ERROR_BOUNDS[0] <= fit.error <= model.ERROR_BOUNDS[1]
    assert model.ALPHA_BOUNDS[0] <= fit.alpha <= model.ALPHA_BOUNDS[1]


def test_alpha_zero_reference_is_the_binomial_maximum():
    """The alpha = 0 reference of a cells fit uses the same continuous own error: the homozygous cells' minor-read
    fraction, wherever it lies (here about 2.5 %, above the 4.49 grid's top)."""
    alt, ref = _expected_cells(0.06, 0.012)
    fit = model.fit_population(alt, ref, heterozygote=0.5)
    minor = alt[0].sum() + ref[2].sum()
    major = ref[0].sum() + alt[2].sum()
    error = minor / (minor + major)
    assert 0.02 < error < 0.05
    expected = (minor * np.log(error) + major * np.log1p(-error) + (alt[1].sum() + ref[1].sum()) * np.log(0.5))
    np.testing.assert_allclose(fit.log_likelihood_null, expected, rtol=1e-9)  # the same sums in another order


def test_own_error_stays_inside_its_bounds():
    alt = np.zeros((3, model.Q_BINS))
    ref = np.zeros_like(alt)
    ref[0, 40] = 5_000.0  # a homozygote without one minor read
    low = model.fit_population(alt, ref, heterozygote=0.5)
    # exact: the bound itself is returned
    assert (low.alpha, low.error) == (0.0, model.ERROR_BOUNDS[0])
    empty = model.fit_population(np.zeros_like(alt), np.zeros_like(alt), heterozygote=0.5)
    assert (empty.alpha, empty.error, empty.log_likelihood, empty.log_likelihood_null) == (
        0.0, model.ERROR_BOUNDS[0], 0.0, 0.0)


def _donor_cells(rng, alpha, error, donor_error, reads=80_000):
    depth = rng.poisson(rng.dirichlet(np.full(9, 2.0)).reshape(3, 3) * reads)
    p = (1 - alpha) * model.own_probabilities(error, 0.5)[:, None] + alpha * model.donor_probabilities(donor_error)
    alt = rng.binomial(depth, p).astype(float)
    return alt, depth - alt


def test_donor_ranking_is_each_candidates_donor_fit():
    """donor_statistics solves every candidate with the solver of fit_donor: one statistic, not a grid's and a
    refined one."""
    rng = np.random.default_rng(31)
    donor_errors = np.array([0.0007, 0.0145, 0.003, 0.03, 0.0052])
    cells = [_donor_cells(rng, alpha, 0.0145, e_d)
             for alpha, e_d in zip((0.0, 0.12, 0.01, 0.3, 0.05), donor_errors, strict=True)]
    alt = np.stack([c[0] for c in cells])
    ref = np.stack([c[1] for c in cells])
    ranking = model.donor_statistics(alt, ref, 0.5, donor_errors)
    fits = [model.fit_donor(alt[j], ref[j], 0.5, float(donor_errors[j])) for j in range(len(donor_errors))]
    # rtol 1e-9 (atol 1e-7 log-likelihood units for statistics near 0): the same solve, batched
    np.testing.assert_allclose(ranking, [fit.statistic for fit in fits], rtol=1e-9, atol=1e-7)
    assert int(np.argmax(ranking)) == 3
    # the recipient's own error is recovered off the old grid under the donor law too (1.45 %; sampling error ~2 %)
    np.testing.assert_allclose(fits[3].error, 0.0145, rtol=0.1)
    np.testing.assert_allclose(fits[3].alpha, 0.3, atol=0.01)


def test_clean_library_with_high_own_error_is_not_flagged():
    """The reproduced decision error of 4.49: among sixteen clean controls at 0.115-0.155 % own error, a clean library
    at 1.45 % was fitted at 0.96 % foreign reads and corrected. Now its alpha is zero and nothing is flagged."""
    controls = [model.fit_population(*_expected_cells(0.0, e), heterozygote=0.5)
                for e in np.linspace(0.00115, 0.00155, 16)]
    for error in (0.0145, 0.0155, 0.03):
        library = model.fit_population(*_expected_cells(0.0, error), heterozygote=0.5)
        result = model.decide(
            [*controls, library], [None] * 17, alpha_floor=CONTAMINATION_ALPHA_FLOOR, z_floor=CONTAMINATION_Z_FLOOR,
            donor_residual=CONTAMINATION_DONOR_RESIDUAL, baseline=0.0,
        )
        assert not result.flagged.any()
        assert result.alpha[-1] <= TOLERANCE


@pytest.mark.parametrize(('alt', 'ref', 'qbin', 'alpha', 'error'), [(2, 4, 0, 0.0, 1/3), (6, 4, 256, 0.2, 0.5)])
def test_unidentified_share_uses_smallest_maximizer_in_both_codings(alt, ref, qbin, alpha, error):
    # The two reads out of six admit an error-only explanation. Six out of ten requires mixing at
    # least 20% q=1 with the largest allowed error 0.5. Either allele coding gives the same solution.
    a = np.zeros((3, model.Q_BINS))
    r = np.zeros_like(a)
    a[0, qbin], r[0, qbin] = alt, ref
    for left, right in ((a, r), (r[::-1, ::-1], a[::-1, ::-1])):
        fit = model.fit_population(left, right, 0.5)
        np.testing.assert_allclose([fit.alpha, fit.error], [alpha, error], atol=TOLERANCE)


def test_matching_donor_cells_cannot_identify_a_foreign_share():
    # Both pairs of homozygotes have the same mismatch probability after reflection, and the
    # heterozygous match has no dependence on alpha or e. An error-only fit suffices.
    alt = np.diag([2.0, 3.0, 7.0])
    ref = np.diag([4.0, 5.0, 1.0])
    donor = model.fit_donor(alt, ref, 0.5, donor_error=0.013)
    np.testing.assert_allclose([donor.alpha, donor.error], [0.0, 3 / 14], atol=TOLERANCE)
    # A second informative donor with the same recipient must not inherit the first donor's tie.
    tests = np.stack([alt, alt])
    refs = np.stack([ref, ref])
    tests[1, 0] = alt[0, ::-1]
    refs[1, 0] = ref[0, ::-1]
    ranking = model.donor_statistics(tests, refs, 0.5, np.array([0.013, 0.013]))
    assert ranking[0] <= TOLERANCE < ranking[1]
