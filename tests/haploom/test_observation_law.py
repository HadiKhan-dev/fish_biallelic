"""Conditional checks. Founder predictions are supplied, never inferred here."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logit

from haploom.ancestry import paint
from haploom import local
from haploom.observation_law import (
    UNCALLED,
    UNEXPLAINED,
    CopySupport,
    copy_dosage,
    copy_support,
    estimate_outliers,
    independent_background,
    observation_law,
    pilot_blocks,
    pilot_scores,
    starting_copy_mass,
)


def _check(actual, expected):
    # Permit log-space roundoff well below the signal in these small cases.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _enumerate(gl, cohort, redraw, flip, loss):
    """Enumerate physical alleles, two flips and the surviving allele."""
    def read(g):
        if g != 1:
            return gl[g]
        return (1 - abs(loss)) * gl[g] + abs(loss) * gl[0 if loss > 0 else 2]

    background = sum(q * read(i) for i, q in enumerate(cohort))
    answer = []
    for a, b in ((0, 0), (1, 0), (1, 1)):
        total = redraw * background
        for i, j in product(range(2), repeat=2):
            probability = flip**(i + j) * (1 - flip)**(2 - i - j)
            total += (1 - redraw) * probability * read((a ^ i) + (b ^ j))
        answer.append(total)
    return answer, background


def test_order_of_channels_and_actual_conditional_paint_consumer():
    gl = np.array([[.25, 1., .03], [1., .3, .02], [1., 1., 1.]])
    q = np.array([.82, .04, .14])
    loss = np.array([.6, -.3, 1.])
    result = observation_law(np.log(gl)[None], q, outlier=.08, misread=.1, loss=loss)
    exact, background = zip(*[_enumerate(row, q, .08, .1, m) for row, m in zip(gl, loss, strict=True)], strict=True)
    _check(result.log_likelihood[0], np.log(exact))
    _check(result.log_background[0], np.log(background))
    # One plateau. Uniform independent rows give dosage prior 1/4, 1/2, 1/4.
    expected = np.prod(exact, axis=0) * [.25, .5, .25]
    ancestry = paint([[0, 0, 0], [1, 1, 1]], [0., 0.], result.log_likelihood, [1., 1.], 2.)
    _check(ancestry.log_likelihood, [np.log(expected.sum())])
    _check(ancestry.genotype_probability[0, 1], expected / expected.sum())
    swapped = observation_law(np.log(gl[:, ::-1]), q[::-1], outlier=.08, misread=.1, loss=-loss)
    _check(swapped.log_likelihood[:, ::-1], result.log_likelihood[0])
    _check(swapped.log_background, result.log_background[0])


def test_raw_scale_through_extreme_or_impossible_dosages():
    raw = [[-2000., -1000., 0.], [-np.inf, -50., 0.], [-9., -9., -9.]]
    law = observation_law(raw, [1., 0., 0.])
    _check(law.log_likelihood, raw)
    _check(law.log_background, [-2000., -np.inf, -9.])
    # One apparent allele per homologue, shared by both reads if they
    # came from it. Raising the per-base error would miss the covariance.
    e, d = .02, .1
    both_alt = np.array([e**2, .25, (1 - e)**2])
    corrected = observation_law(np.log(both_alt), [.6, .1, .3], misread=d)
    _check(np.exp(corrected.log_likelihood[0]), (1 - d)**2 * e**2 + 2*d*(1-d)*.25 + d**2*(1-e)**2)
    assert np.exp(corrected.log_likelihood[0]) > (e + (1 - 2*e)*d)**2


def test_independent_background_cohort_and_uncalled_alleles():
    absent, unknown = UNEXPLAINED, UNCALLED
    q = [.82, .04, .14]  # ALT marginal .16, strong excess homozygosity.
    _check(copy_dosage(0, absent, q), [.84, .16, 0.])
    _check(copy_dosage(absent, 1, q), [0., .84, .16])
    _check(copy_dosage(absent, absent, q), q)
    _check(copy_dosage(absent, absent, independent_background(.16)), [.7056, .2688, .0256])
    _check(copy_dosage(0, unknown, q), [.5, .5, 0.])
    _check(copy_dosage(unknown, absent, q), [.42, .5, .08])
    _check(copy_dosage(unknown, unknown, q), [.25, .5, .25])
    _check(copy_dosage(unknown, unknown, q, same_row=True), [.5, 0., .5])
    with pytest.raises(ValueError, match="copy alleles"):
        copy_dosage(absent, absent, q, same_row=True)
    # Two absent copies retain the cohort law even when the readout for
    # that state differs from the raw cell redraw at positive misread.
    law = observation_law(np.log([1., .5, .04]), q, outlier=.02, misread=.12)
    assert np.exp(law.log_likelihood) @ q < np.exp(law.log_background)


def test_copy_support_excludes_unobserved_samples_and_keeps_fractions():
    a = copy_support([[.2, 1., 2.], [1., 2., 2.]], [[True, True, False], [False, False, False]])
    b = copy_support([[1.8]], [[True]])
    _check(a.unexplained, .6)
    assert a.copies == 2
    pooled = CopySupport.pool([b, a])
    assert pooled.copies == 4
    _check(pooled.mass, (2.4 + .5) / 5)
    _check(CopySupport.pool([]).mass, .5)
    _check(starting_copy_mass(2500), 1 / 5000)


def test_block_choice_respects_one_run_budget_and_physical_keys():
    mids = {"b": [1, 5, 8, 20, 40, 70], "a": [2], "c": [40, 60], "empty": []}
    chosen = pilot_blocks(mids, budget=6)
    # Tied fractional remainders at b and c. Contig name breaks the tie.
    assert {c: len(ids) for c, ids in chosen.items()} == {"a": 1, "b": 4, "c": 1, "empty": 0}
    assert chosen == pilot_blocks(dict(reversed(tuple(mids.items()))), budget=6)
    assert sum(map(len, pilot_blocks(mids, minimum=4, budget=2).values())) == 2
    assert pilot_blocks(mids, budget=20) == {c: tuple(range(len(s))) for c, s in mids.items()}
    # Removing an unselected midpoint cannot change the identities selected.
    start = pilot_blocks({"b": mids["b"]}, budget=3)["b"]
    removed = next(i for i in range(6) if i not in start)
    edited = mids["b"][:removed] + mids["b"][removed + 1:]
    repeat = pilot_blocks({"b": edited}, budget=3)["b"]
    assert [mids["b"][i] for i in start] == [edited[i] for i in repeat]


def test_pilot_sums_joint_predictions_inside_log_and_excludes_neutral_cells():
    gl = np.array([[[1., .5, .1], [.25, 1., .05], [1., 1., 1.], [.1, .2, 1.]]])
    q = np.array([.82, .04, .14])
    k = np.array([.05, .6, .05])
    u = np.array([0., .252, .048])
    mask = np.array([[True, True, True, False]])
    out = estimate_outliers([pilot_scores(np.log(gl), q, mask, k, u)])
    assert out.observed == 3 and out.informative == 2
    _check(out.known_mass, 1.4)
    expected = np.array([np.log(.5 * (np.prod(gl[mask] @ ((1-e)*(k+u) + e*q))
                                      + np.prod(gl[mask] @ q))) for e in out.grid])
    _check(out.relative_log_likelihood, expected - np.max(expected))
    with pytest.raises(ValueError, match="jointly normalized"):
        pilot_scores(np.log(gl), q, mask, k, [0., 0., 0.])


def test_one_named_partner_predicts_dosage_under_the_same_cell_redraw_as_discovery():
    q = np.array([.25, .5, .25])
    one = copy_dosage(0, UNEXPLAINED, q)
    logs = np.log(np.array([[[1., .2, .04], [.1, .3, 1.], [.1, 1., .2]]]))
    part = pilot_scores(logs, q, np.ones((1, 3), bool), np.zeros(3), one)
    result = estimate_outliers([part])
    assert result.informative == 3 and result.diagnostic is not None
    _check(result.known_mass, 0.)
    # The half-count resolution is retained as a diagnostic.
    _check(result.floor, .5/3)
    _check(result.diagnostic.floor, result.floor)
    joint = [np.log(np.exp(observation_law(logs, q, outlier=e).log_likelihood) @ one).sum()
             for e in result.grid]
    pooled = np.logaddexp(joint, np.log(np.exp(logs) @ q).sum())
    _check(result.relative_log_likelihood, pooled - pooled.max())
    # The background alternative counts once for this entire unit.
    a = np.exp(logs) @ one
    b = np.exp(logs) @ q
    r = result.grid[-1]
    value = (1-r)*a + r*b
    weight = value.prod() / (value.prod() + b.prod())
    _check(part.slope[-1], weight * ((b-a)/value).sum())


def test_joint_path_mass_is_normalized_once_on_wide_plateaus():
    from haploom.local import LocalBlock
    from haploom.local_copy import copying

    gl = np.broadcast_to([0., -10., -20.], (1, 100, 3)).copy()
    bg = np.broadcast_to([.25, .5, .25], gl.shape)
    seen = np.ones((1, 100), bool)
    seen[0, -2:] = False
    block = LocalBlock(gl, bg, seen, np.zeros(99))
    panel = np.zeros((2, 100), np.int8)
    panel[1, -1] = 1
    fit = copying(block, panel, [.62, .38], .5/16, details=True, bit_log_odds=logit(panel))
    # Only the two held cells enter the pilot. The three named pairs
    # all predict REF at the penultimate position.
    part = pilot_scores(gl, bg, ~seen, fit.soft_known, fit.soft_unexplained)
    assert part.observed == 2 and part.informative == 2
    _check(part.known_mass, 2.)

    # Averages over tied dictionaries also accumulate rounding.
    mass = sum(np.array([1., 0., 0.])/9 for _ in range(9))
    baseline = pilot_scores(gl, bg, ~seen, [1., 0., 0.], [0., 0., 0.])
    pooled = pilot_scores(gl, bg, ~seen, mass, [0., 0., 0.])
    _check(pooled.profile, baseline.profile)
    with pytest.raises(ValueError, match="nonnegative"):
        pilot_scores(gl, bg, ~seen, [1.01, 0., 0.], [-.01, 0., 0.])
    with pytest.raises(ValueError, match="jointly normalized"):
        pilot_scores(gl, bg, ~seen, [1.01, 0., 0.], [0., 0., 0.])


def test_empty_absent_or_rate_invariant_mass_is_unidentified():
    gl = np.array([[[0., -1., -2.]]])
    q, zero = [.6, .2, .2], [0., 0., 0.]
    # A rounded but valid cohort is still the identical law when
    # both copies are absent. Neither normalization residual is data.
    for rounded in ([.25 + 1e-11, .5, .25], [.25 - 1e-11, .5, .25],
                    np.array([1., 1.e-11, 0.], np.float32)):
        part = pilot_scores(gl, rounded, [[True]], zero, rounded)
        assert part.informative == 0 and not estimate_outliers([part]).estimated
    for parts in ([], [pilot_scores(gl, q, [[True]], zero, q)],
                  [pilot_scores(gl, q, [[True]], q, zero)],
                  [pilot_scores(np.zeros_like(gl), q, [[True]], [1., 0., 0.], zero)],
                  [pilot_scores(gl, q, [[False]], [1., 0., 0.], zero)]):
        out = estimate_outliers(parts)
        assert not out.estimated and not out.censored and not out.at_lower_bound
        assert out.raw_rate is None and out.diagnostic is None and out.grid_maximum is None
        odds = np.sqrt(np.prod([p/(1.-p) for p in (out.grid[0], out.grid[-1])]))
        _check(out.rate, odds/(1.+odds))


def _bernoulli(counts, length):
    # Disjoint supports identify discordance exactly. Some counts
    # above the ceiling exercise upper censoring.
    discordant = np.arange(length) < np.asarray(counts)[:, None]
    gl = np.where(discordant[..., None], [-np.inf, -np.inf, 0.], [0., -np.inf, -np.inf])
    return pilot_scores(gl, [0, 0, 1], np.ones_like(discordant), [1, 0, 0], [0, 0, 0])


def test_regularized_rate_responds_continuously_from_no_information():
    low = estimate_outliers([_bernoulli([0] * 100, 1)])
    assert low.estimated and low.at_lower_bound and not low.censored
    assert low.diagnostic is None
    empty = estimate_outliers([])
    match = estimate_outliers([_bernoulli([0], 1)])
    miss = estimate_outliers([_bernoulli([1], 1)])
    odds = np.sqrt(np.prod([p/(1.-p) for p in (low.grid[0], low.grid[-1])]))
    _check(empty.rate, odds/(1.+odds))
    assert 0 < low.rate < match.rate < empty.rate < miss.rate < 2*empty.rate
    _check(low.raw_rate, low.grid[0])
    # One cell cannot identify both representation and redraw.
    # With equal origin odds, P(discordance) = (1+r)/2.
    high = estimate_outliers([_bernoulli([1, 1, 1, 0], 1)])
    assert high.censored and not high.at_lower_bound
    assert empty.rate < high.rate < high.grid[-1]
    _check(high.raw_rate, high.grid[-1])


def _check_prior_mode(fit, score):

    # The continuous optimum must beat the discrete posterior grid.
    x = logit(fit.grid)
    center = (x[0]+x[-1])/2
    distance = x[-1]-x[0]
    def penalty(z):
        return 6*((z-center)/distance)**2
    r = fit.rate
    actual = 3*(np.log(r)+49*np.log1p(-r))+np.log1p(r**50)
    assert actual-penalty(logit(r)) >= np.max(score-penalty(x))-1.e-6
    assert estimate_outliers([]).rate < fit.rate < fit.raw_rate


@pytest.mark.parametrize("miss", [0, 1])
def test_one_pilot_rate_across_production_and_standalone_callers(miss):
    # Five matches put the working rate below the half-cell diagnostic.
    # One observed discordance raises it above, using the same estimate.
    parts = [_bernoulli([0], 2), _bernoulli([miss], 3)]
    standalone = estimate_outliers(parts)
    managed = local.estimate_outliers(iter(parts))
    assert (standalone.rate > standalone.floor) == bool(miss)
    assert abs(standalone.rate-standalone.floor) > .01
    _check(managed.rate, standalone.rate)
    _check(managed.raw_rate, standalone.raw_rate)
    _check(local.estimate_outliers([]).rate, estimate_outliers([]).rate)


def test_missing_stretch_cannot_set_a_whole_studys_redraw_rate():
    # The first three blocks each have one supported match-breaking
    # cell in 50. A fourth has no support anywhere. Marginalize the
    # latter once, giving likelihood proportional to 1+r**50.
    fit = estimate_outliers([_bernoulli([1, 1, 1, 50], 50)])
    r = np.array(fit.grid)
    score = 3*(np.log(r) + 49*np.log1p(-r)) + np.log1p(r**50)
    _check(fit.relative_log_likelihood, score-score.max())
    # The .02 optimum is between grid points. Check within .01 percentage point.
    np.testing.assert_allclose(fit.raw_rate, .02, atol=1.e-4, rtol=1.e-9)
    _check_prior_mode(fit, score)
    assert not fit.censored


def test_discordant_stretches_and_exact_upper_boundary_stay_censored():
    # Beyond ~32 discordant sites per stretch, retaining background offset
    # would absorb log1p(exp(panel - background)) in float64; beyond ~619 sites
    # exp() underflows completely. Both remain strictly increasing to grid[-1].
    for length in (32, 50, 700):
        out = estimate_outliers([_bernoulli([length], length)])
        assert out.estimated and out.censored and not out.at_lower_bound
        _check(out.rate, estimate_outliers([]).rate)
        _check(out.raw_rate, out.grid[-1])
        _check(out.grid_maximum, out.grid[-1])
        assert out.diagnostic is not None
        _check(out.diagnostic.low, out.grid[-1])
        _check(out.diagnostic.high, out.grid[-1])
        _check(out.diagnostic.gain_nats, 0.)
    # Finite-GL unrepresented stretches (10x depth, L=115, large |background|).
    q = np.array([.25, .5, .25])
    e = .02
    alt_hom = np.log([e**10, .5**10, (1 - e)**10])
    gl = np.broadcast_to(alt_hom, (100, 115, 3)).copy()
    fin = estimate_outliers([pilot_scores(gl, q, np.ones((100, 115), bool), [1., 0., 0.], [0., 0., 0.])])
    assert fin.estimated and fin.censored and not fin.at_lower_bound
    _check(fin.rate, estimate_outliers([]).rate)
    # Exact stationary point at the upper boundary (slope[-1] == 0) must still
    # report censored=True rather than duplicating the boundary as interior.
    edge = estimate_outliers([_bernoulli([3], 10)])
    assert edge.estimated and edge.censored and not edge.at_lower_bound
    _check(edge.raw_rate, edge.grid[-1])
    assert estimate_outliers([]).rate < edge.rate < edge.grid[-1]


def test_scored_two_rate_diagnostic_keeps_primary_estimate():
    counts = np.array([0, 0, 0, 0, 0, 60, 60])
    parts = [_bernoulli(counts[:4], 300), _bernoulli(counts[4:], 300)]
    out = estimate_outliers(parts)
    scheduled = []

    def reverse(price, jobs):
        scheduled.extend(jobs)
        return map(price, reversed(jobs))

    repeated = estimate_outliers(parts, map_work=reverse)
    assert len(scheduled) == len(out.grid)*(len(out.grid)-1)//2
    _check(repeated.rate, out.rate)
    _check(repeated.diagnostic.gain_nats, out.diagnostic.gain_nats)
    _check(repeated.diagnostic.high_share, out.diagnostic.high_share)
    # Check the grid exactly against its likelihood below. Allow
    # interpolation error of less than a quarter redraw in 2,100 cells.
    np.testing.assert_allclose(out.raw_rate, counts.mean()/300, atol=.25/2100, rtol=1.e-9)
    pair = out.diagnostic
    assert pair.units == 7 and pair.low < pair.high and pair.gain_nats > 100.
    assert pair.low in out.grid and pair.high in out.grid
    _check(pair.high_share, 2 / 7)

    def score(p):
        return counts * np.log(p) + (300 - counts) * np.log1p(-p)

    grid = np.array([score(r).sum() for r in out.grid])
    _check(out.relative_log_likelihood, grid-grid.max())
    expected = np.logaddexp(np.log1p(-pair.high_share) + score(pair.low),
                            np.log(pair.high_share) + score(pair.high)).sum()
    _check(pair.gain_nats, expected - max(score(p).sum() for p in out.grid))
    changed = estimate_outliers([_bernoulli(counts[::-1], 300)])
    _check(changed.relative_log_likelihood, out.relative_log_likelihood)
    _check(changed.rate, out.rate)
    _check(changed.diagnostic.gain_nats, pair.gain_nats)


def test_recode_selected_sites_and_reorder_samples_before_pooling():
    rng = np.random.default_rng(901)
    raw = np.log(rng.random((9, 24, 3)))
    q = rng.dirichlet([.5, 1., .5], (9, 24))
    k = rng.dirichlet([.2, .2, .2], (9, 24)) * .8
    u = q * .2
    seen = rng.random((9, 24)) < .8
    regular = estimate_outliers([pilot_scores(raw, q, seen, k, u)])
    for values in (raw, q, k, u):
        values[:, ::2] = values[:, ::2, ::-1].copy()
    order = rng.permutation(len(raw))
    changed = estimate_outliers([pilot_scores(raw[o], q[o], seen[o], k[o], u[o]) for o in np.split(order, 3)])
    assert (regular.observed, regular.informative) == (changed.observed, changed.informative)
    _check(regular.rate, changed.rate)
    _check(regular.relative_log_likelihood, changed.relative_log_likelihood)


def test_real_fixed_emissions_leave_out_recipient_and_preserve_partial_mask():
    from haploom.dosages import cohort
    from haploom.emissions import emissions

    ad = np.array([[[3, 0], [8, -1], [0, 0]], [[0, 3], [1, 1], [0, 0]],
                   [[5, 0], [0, 1], [0, -1]], [[2, 1], [0, 2], [-1, -1]]], np.int32)
    gl, seen = emissions(ad)
    _, q = cohort(gl, seen, leave_one_out=True)
    altered = ad.copy()
    altered[0] = [[0, 4], [0, 5], [0, 3]]
    _, changed = cohort(*emissions(altered), leave_one_out=True)
    _check(q[0], changed[0])
    assert not seen[0, 1] and not seen[0, 2]
    _check(observation_law(gl, q, outlier=.1).log_likelihood[0, 1:], 0.)
    p = pilot_scores(gl, q, seen, [1, 0, 0], [0, 0, 0])
    assert p.observed == 7 and p.informative == 7
    assert estimate_outliers([p]).estimated


def test_shared_sign_changes_posterior_using_other_person_only():
    from haploom.emissions import ReadFit, ReadLaw, emissions

    ad = np.array([[[0, 3], [0, 3]], [[4, 0], [0, 4]]], np.int32)
    law = ReadLaw("supplied", np.full(2, .02), np.full(2, .3), 0., np.array([.85, 1.]))
    fit = ReadFit((law,), np.ones(1), np.ones(1), {})
    with np.errstate(divide="ignore"):  # helper known heterozygous in this exact example
        shared, _ = emissions(ad, fit)
    folded, _ = emissions(ad, fit, independent=True)
    # The focal 3/3 ALT cell has prior het/ALT-homozygote odds .85/.15.
    # Marginalize the common sign with equal prior via the helper's
    # 0/4 or 4/4 reads, without using the focal 3/3 twice.
    signs = np.array([.3, .7])
    helper = np.column_stack(((1 - signs)**4, signs**4))
    het = (signs**3 @ helper) / helper.sum(axis=0)
    prior = .85 / .15
    _check(prior * np.exp(shared[0, :, 1] - shared[0, :, 2]), prior * het / .98**3)
    _check(prior * np.exp(folded[0, :, 1] - folded[0, :, 2]), prior * np.mean(signs**3) / .98**3)
