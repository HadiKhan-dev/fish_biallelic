"""Direct conditional checks for local evidence, supplied contexts and calibration."""

from scipy.special import logit
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from haploom.dosages import cohort
from haploom.local import LargerPanel, LocalBlock, discover
from haploom.local_copy import copying
from haploom.local_release import LocalContext, calibrate, fit_calibration, forecasts, heldout, predictions, release
from haploom.local_search import (
    LocalCandidate,
    PanelSearch,
    _CohortPrior,
    prior_odds,
    search_panel,
    sequence_prior,
)


def _check(observed, expected):
    # Independent probability products vs log reductions. Well above
    # rounding drift and well below any meaningful confidence difference.
    np.testing.assert_allclose(observed, expected, rtol=1.e-9, atol=1.e-9, equal_nan=False)


def _block(dosage, error=.01, gaps=None):
    g = np.asarray(dosage)
    gl = np.where(np.arange(3) == g[..., None], 1., error)
    background = np.broadcast_to([.25, .5, .25], gl.shape)
    gaps = np.zeros(g.shape[1] - 1) if gaps is None else gaps
    return LocalBlock(np.log(gl), background, g >= 0, gaps)


def _tied(*panels):
    # Force the chosen alternative set independently of proposal search.
    alternatives = []
    by_count = np.full(max(map(len, panels)) + 1, -np.inf)
    for panel in panels:
        f = np.full(len(panel), 1. / len(panel))
        alternatives.append(LocalCandidate(np.asarray(panel, np.int8), f, 0., 0., 0., 0., 0., True, "test"))
        by_count[len(panel)] = 0.
    return PanelSearch(tuple(alternatives), by_count, len(alternatives), (), len(alternatives), "fixed")


def test_supported_conditional_bit_and_exposure_have_different_denominators():
    block = _block([[0, 2, -1], [0, 2, -1], [2, 0, -1], [-1, -1, -1]])
    search = _tied([[0, 1, 1]])
    own = release(block, search, 0.)
    np.testing.assert_array_equal(own.calls, [[0, 1, -1]])
    # Two supporting libraries and one contradictory observation leave
    # odds 100:1. The equal cohort frequencies contribute no orientation
    # information. Missing cells and the other locus add no vote.
    error = .01/1.01
    _check(own.alt_probability, [[error, 1.-error, .5]])
    np.testing.assert_array_equal(own.supporters, [[2, 2, 0]])
    _check(own.carrier_mass, [[2, 2, 0]])
    np.testing.assert_array_equal(own.unseen, [[False, False, True]])
    np.testing.assert_array_equal(own.unknown_slots, [0, 0, 0, 2])
    np.testing.assert_array_equal(own.has_depth, [True, True, True, False])
    assert own.copies == 6
    _check(own.unknown_copies, 0.)

    absent = release(block, search, 1.)
    assert absent.copies == 6
    _check(absent.unknown_copies, 6.)
    assert np.all(absent.unknown_slots == 2)
    assert np.all(absent.calls == -1)
    assert np.all(absent.unseen)
    _check(absent.alt_probability, .5)

    empty = release(block, replace(search, candidates=(), tied=0), .3)
    assert empty.calls.shape == (0, 3) and empty.copies == 0


def test_tied_rows_share_supported_consensus_and_one_diagnostic_fit_each(monkeypatch):
    from haploom import local_release

    fitted = []

    def record(*args, **kwargs):
        if kwargs.get("tree") is None:
            fitted.append(args[1])
        return copying(*args, **kwargs)

    monkeypatch.setattr(local_release, "copying", record)
    a, b = [[0, 0, 0], [1, 0, 0]], [[1, 0, 1], [0, 0, 0]]
    block = _block([[0, 0, -1], [2, 0, -1]] * 8, error=.001)
    x = release(block, _tied(a, b), .01)
    y = release(block, _tied(b, a), .01)
    assert x.tied == 2 and not x.agreement[1, 2]
    np.testing.assert_array_equal(x.calls, [[0, 0, -1], [1, 0, -1]])
    np.testing.assert_array_equal(x.calls, y.calls[::-1])
    _check(x.alt_probability, y.alt_probability[::-1])
    _check(x.unknown_copies, y.unknown_copies)

    np.testing.assert_array_equal(fitted, [a, b, b, a])
    for first, reverse in zip(x.search.candidates, reversed(y.search.candidates), strict=True):
        assert first.loss_ambiguous.shape == first.panel.shape
        np.testing.assert_array_equal(first.loss_ambiguous, reverse.loss_ambiguous)


def test_phase_ties_retain_conditional_dosage_and_heldout_support_in_either_order():
    a = np.array([[0]*4, [1]*4], np.int8)
    b = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.int8)
    train = _block(np.ones((18, 4)), error=.001/.998)
    test = _block(np.ones((4, 4)), error=.001/.998)
    # On a plateau the other three observations multiply the odds of
    # the different-row pair by (.998/.001)^3. Both phases imply that
    # same dosage. Candidate labels need not agree for it to be known.
    expected = .998**3 / (.998**3 + .001**3)
    contrasts = []
    for starts in ((a,), (a, b), (b, a)):
        search = search_panel(train, max_founders=2, mass=.01, starts=starts)
        result = release(train, search, .01)
        # Supplied phases are compulsory. The same search may nominate
        # others. Check every phase's dosage and the number integrated.
        tied = list(predictions(result))
        assert len(tied) == result.tied
        assert {p.tobytes() for p in starts} <= {c.panel.tobytes() for c, *_ in tied}
        assert np.all(result.calls == -1)
        _check(result.marginal_alt(), .5)
        for candidate, p, keep, groups in tied:
            np.testing.assert_array_equal(candidate.panel.sum(axis=0), np.ones(4, int))
            fit = copying(test, candidate.panel, candidate.frequency, .01, details=True,
                          bit_log_odds=logit(p), orientation_log_odds=logit(keep), groups=groups)
            _check(fit.soft_known[..., 1] / fit.soft_known.sum(axis=2), expected)
        terms = heldout(forecasts(result), test, .01)
        contrasts.append(terms.failure_log_ratio)
        assert np.all(terms.failure_log_ratio < -.5)
    _check(contrasts[1], contrasts[0])
    _check(contrasts[2], contrasts[0])


def test_tied_prediction_storage_enlarges_the_grant_without_dropping_a_leader():
    a, b = [[0]*8, [1]*8], [[0, 1]*4, [1, 0]*4]
    block = _block(np.ones((6, 8)))
    search = _tied(a, b)
    # The fixed release is already charged. Competing words, masks
    # and the two tied predictions need 736 bytes. Six and seven archive
    # slots reserve 576 and 784, without changing the two live rows.
    with pytest.raises(LargerPanel) as ask:
        release(replace(block, row_room=2, archive_room=6), search, .01)
    assert ask.value.args == (7,)
    resumed = release(replace(block, row_room=2, archive_room=7), search, .01)
    direct = release(block, search, .01)
    np.testing.assert_array_equal(resumed.calls, direct.calls)
    assert resumed.tied == 2
    for saved, plain in zip(predictions(resumed), predictions(direct), strict=True):
        _check(saved[1], plain[1])
        _check(saved[2], plain[2])
        np.testing.assert_array_equal(saved[3], plain[3])


def test_normalized_context_including_repeats_plateau_missing_witness_and_gap():
    rows = np.array(list(product(range(2), repeat=3)), np.int8)
    h = rows[[0, 5]]
    p = np.array([[.04, .1, .03], [.9, .2, .95]])
    mask = np.array([[True, True, False], [True, False, True]])
    weights = np.array([.3, .7])
    # Redraw hazard two per Morgan. A change can draw a fair row that
    # happens to match a supplied donor.
    context = LocalContext(h, p, mask, weights, np.log(2.) / 2.)
    fair = np.where(mask, p, .5)
    probability = np.where(rows[:, None], fair, 1 - fair).prod(axis=-1)
    expected = .5 * (probability @ weights + 1 / 8)
    _check(np.exp(context.log_mass(rows)), expected)
    _check(expected.sum(), 1.)
    _check(np.exp(replace(context, gap=0.).log_mass(rows)), probability @ weights)
    _check(np.exp(replace(context, gap=None).log_mass(rows)), 1 / 8)

    ids = [1, 0, 1]
    repeated = LocalContext(h[ids], p[ids], mask[ids], np.array([.5, .3, .2]), context.gap)
    _check(repeated.log_mass(rows), context.log_mass(rows))
    _check(repeated.support(rows), context.support(rows))
    _check(repeated.flip_log_mass(rows), context.flip_log_mass(rows))
    odds = prior_odds(h, context)
    for i, j in np.ndindex(h.shape):
        other = h.copy()
        other[i, j] ^= 1
        _check(context.flip_log_mass(h)[i, j], context.log_mass(other)[i])
        _check(odds[i, j], (sequence_prior(other, context) - sequence_prior(h, context)) * (1 - 2*h[i, j]))


def test_marker_association_is_scored_only_once_in_the_block():
    # Homozygotes agree at the first two markers. Holding the cohort
    # marginals fixed, only the read likelihood can use that agreement.
    g = np.array([[0, 0, 0], [0, 0, -1], [2, 2, 1], [-1, -1, -1]])
    block = _block(g, error=.02)
    words = np.array(list(product(range(2), repeat=3)), np.int8)
    base = np.full(len(words), 1./len(words))
    _check(np.exp(_CohortPrior(block).log_mass(words)), base)

    # An independent external prediction can still link the markers.
    probs = np.array([[.12, .83, .35], [.85, .94, .61]])
    ctx = LocalContext((probs > .5).astype(np.int8), probs, np.ones_like(probs, bool),
                       np.array([.7, .3]), 0.)
    outside = np.where(words[:, None], probs, 1.-probs).prod(2) @ ctx.weights
    joint = base * outside
    expected = joint / joint.sum()
    prior = _CohortPrior(block, ctx)
    _check(np.exp(prior.log_mass(words)), expected)
    flipped = np.arange(len(words))[:, None] ^ [4, 2, 1]
    _check(np.exp(prior.flip_log_mass(words)), expected[flipped])


def test_whole_row_external_evidence_is_normalized_against_a_skew_cohort():
    rows = np.array(list(product(range(2), repeat=3)), np.int8)
    # Enumerate all backgrounds, donors and row outcomes independently.
    b = np.array([.15, .8, .3])
    bg = np.stack(((1. - b)**2, 2*b*(1. - b), b**2), axis=-1)
    block = replace(_block([[0, 1, 2]]), background=bg)
    q = np.array([[.02, .95, .5], [.96, .97, .5]])
    context = LocalContext((q > .5).astype(np.int8), q, q != .5,
                           np.array([.3, .7]), np.log(2.)/2)
    # The complete word receives one draw from the empirical product
    # or one draw from the uniform law. Mix once across all three sites.
    base = .5 * (np.where(rows, b, 1. - b).prod(axis=1) + 1./len(rows))
    empirical = _CohortPrior(block)
    _check(np.exp(empirical.log_mass(rows)), base)
    given = np.where(rows[:, None], q, 1. - q).prod(axis=-1)
    outside = .5 * (given @ context.weights) + .5/8
    tilted = outside * np.where(rows, b, 1.-b).prod(1)
    expected = .5*(outside + tilted/tilted.sum())
    law = _CohortPrior(block, context)
    _check(np.exp(law.log_mass(rows)), expected)
    index = np.arange(len(rows))[:, None] ^ np.array([4, 2, 1])
    _check(np.exp(law.flip_log_mass(rows)), expected[index])
    # A skewed empirical distribution cannot price out the independent
    # outside law, even if only one of its templates agrees with it.
    assert (expected >= .5*outside).all()
    _check(expected.sum(), 1.)


def test_a_common_allele_can_win_the_search_without_enough_reads_to_release():
    gl = np.broadcast_to([0., -3., -14.], (12, 4, 3)).copy()
    gl[:, -1] = [0., -.02, -.16]
    seen = np.ones(gl.shape[:2], bool)
    _, bg = cohort(gl, seen, leave_one_out=True)
    block = LocalBlock(gl, bg, seen, np.zeros(3))
    ref, alt = np.array([[0, 0, 0, 0]]), np.array([[0, 0, 0, 1]])
    search = search_panel(block, max_founders=1, mass=.01, starts=(ref, alt))
    fit = release(block, search, .01)
    best, other = search.candidates
    # The whole-word prior ranks alternatives. Only independent evidence
    # can turn a weak within-cohort contrast into a confident call.
    expected = 1. / (1. + np.exp(best.log_likelihood - other.log_likelihood))
    _check(fit.alt_probability[0, -1], expected)
    assert 1. / (1. + np.exp(best.objective - other.objective)) < .09
    assert expected > .11 and fit.calls[0, -1] == -1
    assert fit.supporters[0, -1] == 12 and not fit.witness.any()


@pytest.mark.parametrize("carriers", [2, 3])
def test_vanishing_external_weight_preserves_private_row_and_count_contrast(carriers):
    width = 60
    d = np.zeros((24, width), int)
    d[:carriers, -1] = 1
    gl = np.where(d[..., None] == np.arange(3), 0., -8.)
    seen = np.ones_like(d, bool)
    _, bg = cohort(gl, seen, leave_one_out=True)
    h = np.zeros((2, width), np.int8)
    mask = np.zeros_like(h, bool)
    mask[0, 0] = True
    ctx = LocalContext(h, np.where(mask, .01, .5), mask, np.array([0., 1.]), .001)

    def select(context):
        return discover(gl, bg, seen, np.zeros(width - 1), np.ones(width, bool), np.ones(width),
                        outlier=.001, depth=np.full_like(d, 10), bp=np.arange(1, width + 1),
                        swapped=np.zeros(width, bool), contexts={0: context}).blocks[0].selected

    base = select(ctx)
    tiny = select(replace(ctx, weights=np.array([1.e-12, 1.])))
    assert len(base.calls) == 2 and not tiny.witness.any()
    np.testing.assert_array_equal(np.sort(base.calls[:, -1]), [0, 1])
    np.testing.assert_array_equal(tiny.calls, base.calls)
    _check(tiny.count_margin, base.count_margin)


def test_one_local_sample_cannot_supply_its_own_witness():
    block = _block([[0]])
    search = _tied([[0]])
    context = LocalContext(np.array([[0]]), np.array([[.02]]), np.array([[True]]), np.ones(1), 0.)
    baseline = release(block, search, 0.)
    assert baseline.calls[0, 0] == -1 and baseline.supporters[0, 0] == 1
    rescued = release(block, search, 0., context=context)
    assert rescued.calls[0, 0] == 0 and rescued.witness[0, 0]
    # One likelihood factor from the local observation and one prior.
    _check(rescued.alt_probability, .01 * .02 / (.98 + .01 * .02))
    conflict = LocalContext(np.array([[0], [1]]), np.array([[.02], [.98]]),
                            np.ones((2, 1), bool), np.ones(2), 0.)
    _check(conflict.support(np.array([[0]])), .5)
    for c in (conflict, replace(context, witness=np.array([[False]])), replace(context, gap=None)):
        other = release(block, search, 0., context=c)
        assert not other.witness.any()
        _check(other.alt_probability, baseline.alt_probability)
        np.testing.assert_array_equal(other.calls, baseline.calls)


def test_search_on_identical_reads_with_and_without_outside_evidence():
    context = LocalContext(np.array([[1], [1]]), np.full((2, 1), .98),
                           np.ones((2, 1), bool), np.ones(2), 0.)
    ambiguous = _block([[1], [1]])
    competing = _block([[0]] * 8)

    def solve(block, c):
        search = search_panel(block, max_founders=1, mass=.01, context=c)
        return release(block, search, .01, context=c, unoriented=np.array([block is ambiguous]))

    no_context = solve(ambiguous, None)
    omitted = solve(ambiguous, replace(context, gap=None))
    assert no_context.calls[0, 0] == -1
    _check(omitted.alt_probability, no_context.alt_probability)
    supplied = solve(ambiguous, context)
    assert supplied.calls[0, 0] == 1
    _check(supplied.alt_probability, .98)
    assert solve(competing, context).calls[0, 0] == 0


def test_shared_bit_prediction_uses_one_draw_across_opposing_observations():
    train = release(_block([[0], [0]], error=.5), _tied([[0]]), 0.)
    _check(train.alt_probability, .2)
    test = _block([[0], [2]], error=.005 / .99)
    # Whichever bit is chosen, both populations of carriers together
    # have likelihood .99*.005. Fresh per-carrier draws would differ.
    _check(heldout(forecasts(train), test, 0.).failure_log_ratio, 0.)
    same = _block([[2], [2]], error=.005/.99)
    law = .2*.99**2 + .8*.005**2
    fair = .5*(.99**2+.005**2)
    _check(heldout(forecasts(train), same, 0.).failure_log_ratio, np.log(fair/law))


def test_heldout_wrong_cells_shrink_confidence_without_changing_calls_or_row_count():
    sites = 25
    h = np.zeros((1, sites), np.int8)
    # Binary training odds give 94% confidence. Seven incorrect cells
    # among 25 give an interior fit with one clean pseudo-observation.
    raw = release(_block(np.zeros((2, sites)), error=np.sqrt(.06/.94)), _tied(h), 0.)
    damaged = np.zeros((12, sites), int)
    damaged[:, :7] = 2
    terms = (heldout(forecasts(raw), _block(damaged, error=.0001), 0.),)
    fit = fit_calibration([terms])
    r = fit.failure_rate
    # Independent derivative of the log posterior for seven failures.
    assert 0. < r < .5
    _check(7*.44/(.06+.44*r)-18*.44/(.94-.44*r), 1./(1.-r))
    assert fit.observed == damaged.size and fit.sites == sites
    result = calibrate(raw, terms, fit)
    np.testing.assert_array_equal(result.calls, h)
    _check(result.alt_probability, .06)
    # The shared redraw is a posterior event at each marker, even
    # though its fitted incidence was estimated over the full contig.
    failure = .5*r/np.where(damaged[0] == 2, .06+.44*r, .94-.44*r)
    _check(result.failure_probability, failure)
    _check(result.calibrated_alt_probability, (.06 + .44*failure)[None])
    _check(result.calibrated_alt_probability.mean(), .06+.44*r*(sites+1)/sites)
    # Transfer to a two-row panel without guessing which row was at risk.
    full = release(_block(np.vstack([h, h, 2-h, 2-h])), _tied(np.vstack([h, 1-h])), .01)
    other = calibrate(full, terms, fit)
    _check(other.calibrated_alt_probability, .25*failure + (1.-.5*failure)*full.alt_probability)


def test_real_crossover_does_not_mimic_a_high_support_failed_site():
    gaps = np.zeros(11)
    gaps[5] = np.log(2) / 2
    h = np.array([[0]*12, [1]*12], np.int8)
    train = _block(np.tile(2*h, (12, 1)), gaps=gaps)
    validation = np.tile([0]*6 + [2]*6, (16, 1))
    validation[:, 2] = 2

    def estimate(training, panel, test):
        raw = release(training, _tied(panel), .001)
        terms = (heldout(forecasts(raw), test, .001),)
        fit = fit_calibration([terms])
        return calibrate(raw, terms, fit), fit

    intact = validation.copy()
    intact[:, 2] = 0
    _check(estimate(train, h, _block(intact, gaps=gaps))[1].failure_rate, 0.)
    out, fit = estimate(train, h, _block(validation, gaps=gaps))
    assert np.all(out.supporters[:, 2] >= 10)
    assert out.failure_probability[2] > .99
    assert np.max(np.delete(out.failure_probability, 2)) < .5
    # Enumerate both plateaus, excluding the failed site. Every test
    # sample has five REF observations on the left and six ALT on the
    # right. The redraw probability at the intervening gap is one half.
    pi = np.array([.4995, .4995, .001])
    path = pi[:, None] * (.5 * np.eye(3) + .5 * pi)
    pairs = np.kron(path, path)

    def emission(f):
        return .01 + .99 * np.outer(f, f).ravel()

    f = np.array([0., 1., .5])
    cavity = emission(1-f)**5 * (pairs @ emission(f)**6)
    cavity /= cavity.sum()
    # Sixteen held carriers agree on ALT. Redraw either named bit once.
    baseline = (cavity @ emission(f))**16
    first = (cavity @ emission(np.array([1., 1., .5])))**16
    second = (cavity @ emission(np.array([0., 0., .5])))**16
    fair = (2*baseline + first + second)/4
    posterior = fair * fit.failure_rate
    posterior /= baseline*(1-fit.failure_rate) + posterior
    _check(out.failure_probability[2], posterior)
    _check(out.calibrated_alt_probability[:, 2], (1-.5*posterior)*out.alt_probability[:, 2] + .25*posterior)
    # At the interior optimum the clean pseudo-observation adds one
    # trial with zero posterior weight for a redraw.
    _check(fit.failure_rate, out.failure_probability.sum()/(len(out.failure_probability)+1))
    swapped = _block(np.tile(2 - 2*h, (12, 1))[::-1], gaps=gaps)
    again, other = estimate(swapped, 1 - h[::-1], _block(2 - validation[::-1], gaps=gaps))
    _check(again.failure_probability, out.failure_probability)
    _check(again.calibrated_alt_probability, 1 - out.calibrated_alt_probability[::-1])
    _check(fit.failure_rate, other.failure_rate)


def test_weak_held_evidence_cannot_erase_all_other_forecasts():
    from haploom.local_release import CalibrationTerms

    def fit(bayes):
        return fit_calibration([(CalibrationTerms(np.log(bayes), 2),), ()])

    _check(fit([1.01, 1.02]).failure_rate, 0.)
    assert 0. < fit([10., 12.]).failure_rate < 1.


def test_uninformative_folds_supply_no_calibration_evidence():
    raw = release(_block([[0], [0]]), _tied([[0]]), .02)
    terms = (heldout(forecasts(raw), _block([[-1]]), .02),)
    fit = fit_calibration([terms, ()])
    assert fit.observed == fit.sites == 0
    _check(calibrate(raw, terms, fit).calibrated_alt_probability, raw.alt_probability)


def test_no_independent_depth_split_retains_the_chromosome_incidence():
    from haploom.local import Projected, _Validation
    from haploom.local_release import CalibrationTerms

    # Independent contrasts in the first block support nonzero incidence.
    first = (CalibrationTerms(np.log([9., 1./9.]), 10),)
    block = _block([[0], [0], [2], [2]])
    flat = Projected(replace(block, depth=np.ones((4, 1), int)), np.array([1]), None)
    _, none = _Validation(flat).validate(None, .002)
    assert not none
    law = fit_calibration([first, none])
    # Differentiate (1 + 8r)(1 - 8r/9)(1 - r) directly.
    rate = (256 - np.sqrt(256**2 - 4*192*55))/(2*192)
    _check(law.failure_rate, rate)
    raw = release(block, _tied([[0], [1]]), .02)
    second = calibrate(raw, none, law)
    neutral = calibrate(raw, (CalibrationTerms(np.zeros(1), 0),), law)
    _check(second.failure_probability, [rate])
    _check(second.marginal_alt(), neutral.marginal_alt())
    np.testing.assert_array_equal(second.calls, raw.calls)


def test_validation_uses_measured_outlier_rate_without_retraining():
    from haploom import local

    # Training is held fixed. A high-support validation discrepancy
    # can come from the observation channel instead of a shared founder bit.
    base = _block(np.repeat([[0]*4, [2]*4], 12, axis=0), error=.0001)
    depth = np.broadcast_to(np.arange(1, 25)[:, None], (24, 4))
    held = local._holdout(depth, base.observed)[1]
    base.log_gl[held[0], 1] = np.log([.0001, .0001, 1.] if held[0] < 12 else [1., .0001, .0001])
    data = local.Projected(replace(base, depth=depth), np.arange(4), None)
    fold = local._Validation(data)
    saved = fold.nominations()
    _, strict = fold.validate(saved, local.STRICT_RATE)
    _, observed = fold.validate(saved, .05)
    check = heldout(forecasts(fold.training), local._mixed(fold.split[1], .05), fold.mass)
    _check(observed[0].failure_log_ratio, check.failure_log_ratio)
    assert abs(strict[0].failure_log_ratio[1] - observed[0].failure_log_ratio[1]) > .01


def test_phase_partners_share_a_sign_across_distinct_local_groups():
    # Confident single-site signs conflict with an unresolved exchange
    # of two named founders. Their dosage still has both alleles.
    from haploom.local_release import _orient_disputes
    from haploom.local_search import _join_veto

    labels = np.arange(3, dtype=np.int32)[:, None]
    peers = np.zeros_like(labels)
    _join_veto(peers, 0, 2, np.array([True]))
    odds, g = _orient_disputes(np.full((3, 1), np.inf), labels, peers)
    assert g[0, 0] == g[2, 0] and g[1, 0] != g[0, 0]
    _check(odds[[0, 2]], 0.)
    assert np.isposinf(odds[1, 0])
    _join_veto(peers, 1, 2, np.array([True]))
    odds, g = _orient_disputes(np.full((3, 1), np.inf), labels, peers)
    _check(odds, 0.)
    assert len(np.unique(g)) == 3


def test_one_linked_pair_cannot_anchor_the_next_unlinked_pair():
    # Four equivalent orderings of reads across two disjoint molecules.
    # Flipping one bit destroys local linkage. Reversing the pair need
    # not change any probability, so the join remains unresolved.
    n = 18
    gl = np.broadcast_to(np.log([.001, .998, .001]), (n, 4, 3)).copy()
    u = np.where(np.arange(n) % 2, .9, -.9)
    v = np.where(np.arange(n)//2 % 2, .9, -.9)
    b = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape), np.ones((n, 4), bool), np.zeros(3),
                   heterozygote_skew=np.stack([u, u, v, v], axis=1),
                   persistence=np.tile([0., 1., 0., 1.], (n, 1)))
    a = np.array([[0]*4, [1]*4], np.int8)
    other = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], np.int8)
    _check(copying(b, a, [.5, .5], .01).log_likelihood,
           copying(b, other, [.5, .5], .01).log_likelihood)
    for starts in ((a,), (other,), (a, other), ()):
        found = search_panel(b, max_founders=2, mass=.01, starts=starts)
        out = release(b, found, .01)
        assert len(out.calls) == 2
        assert (out.calls == -1).all()
        _check(out.marginal_alt(), .5)
    # Homozygous carriers spanning both molecules establish phase.
    # The block caches its emissions. A new observation needs a
    # new block so every comparison sees the same anchored evidence.
    gl = gl.copy()
    gl[:5] = np.log([.998, .001, .001])
    b = replace(b, log_gl=gl)
    anchored = release(b, search_panel(b, max_founders=2, mass=.01, starts=(a,)), .01)
    np.testing.assert_array_equal(anchored.calls, a)


def test_shared_orientation_preserves_heterozygosity_but_cannot_name_both_rows():
    # An all-heterozygote design. Ordinary read imbalance can give every
    # sample different homozygote likelihoods without identifying phase.
    h = np.array([[0]*8, [1]*8], np.int8)
    b = _block(np.ones((18, 8)))
    b.log_gl[:, :, 0] += .2
    raw = release(b, _tied(h), 0.)
    assert np.all(np.abs(raw.alt_probability - .5) > .49)
    _check(raw.orientation_probability, .5)
    _check(raw.marginal_alt(), .5)
    assert np.all(raw.calls == -1)
    # A fair *joint* reversal predicts a heterozygote in either direction.
    # Independent fair bits would predict heterozygosity only half the time.
    terms = heldout(forecasts(raw), _block(np.ones((5, 8))), 0.)
    assert np.all(terms.failure_log_ratio < -.5)
    _check(fit_calibration([(terms,)]).failure_rate, 0.)

    # Either real homozygous observations or outside-only information
    # can resolve a direction. Do not let a context fill resolve it.
    anchor = _block(np.vstack((np.ones((18, 8)), np.zeros((4, 8)))))
    named = release(anchor, _tied(h), 0.)
    np.testing.assert_array_equal(named.calls, h)
    mask = np.ones_like(h, bool)
    mask[:, 2] = False
    ctx = LocalContext(h, np.where(h, .98, .02), mask, np.ones(2), 0.)
    out = release(b, _tied(h), 0., context=ctx)
    assert np.all(out.calls[:, 2] == -1)
    np.testing.assert_array_equal(out.calls[mask], h[mask])
    for j in range(8):
        other = h.copy()
        other[:, j] ^= 1
        # Only outside evidence can orient an otherwise ambiguous group.
        # Integrate each row over the same two equally weighted donors.
        q = np.where(mask, ctx.alt_probability, .5)
        def external(rows, q=q):
            return np.log(np.where(rows[:, None], q, 1 - q).prod(axis=2).mean(axis=1)).sum()
        difference = external(other) - external(h)
        _check(out.orientation_probability[j], 1. / (1. + np.exp(difference)))


def test_distinguishable_phase_requires_two_differences_on_exposed_columns():
    h = [[0, 0], [1, 1]]
    # One exposed difference permits only a reordering of the same two
    # rows. A second exposes two genuinely different continuations.
    single = release(_block([[1, -1]] * 10), _tied(h), 0.)
    paired = release(_block([[1, 1]] * 10), _tied(h), 0.)
    _check(single.orientation_probability[0], 1.)
    _check(paired.orientation_probability, .5)
    assert np.all(paired.calls == -1)


def test_disconnected_homozygote_does_not_orient_a_heterozygous_pair():
    from haploom.local import discover

    a = np.zeros(16, np.int8)
    b = a.copy()
    b[:8] = 1
    c = np.ones_like(a)
    c[:8:2] = 0

    def infer(anchors):
        d = np.repeat([a+b, c+c, a+a], [30, 15, anchors], axis=0)
        x = _block(d, error=.00001)
        result = discover(x.log_gl, x.background, x.observed, x.gaps,
                          np.ones(16, bool), np.ones(16), outlier=.001,
                          depth=np.ones_like(d), bp=np.arange(1, 17), swapped=np.zeros(16, bool))
        fit = result.blocks[0].selected
        rows = fit.search.candidates[0].panel
        assert len(rows) == 3
        which = np.flatnonzero(rows[:, -1] == 1)
        assert len(which) == 1
        np.testing.assert_array_equal(fit.calls[which[0]], c)
        return fit, np.flatnonzero(rows[:, -1] == 0)

    unanchored, pair = infer(0)
    assert np.all(unanchored.calls[pair, :8] == -1)
    assert np.all(np.abs(unanchored.marginal_alt()[pair, :8] - .5) < .01)
    first, second = unanchored.orientation_groups[pair, :8]
    np.testing.assert_array_equal(first, second)
    anchored, pair = infer(6)
    rows = anchored.calls[pair]
    np.testing.assert_array_equal(rows[np.argsort(rows[:, 0])], [a, b])


@pytest.mark.parametrize("gap, partial", [(1.e-6, False), (.0001, True), (.005, False)])
def test_weak_links_to_a_homozygote_do_not_resolve_the_pair(gap, partial):
    from haploom.local import _mixed, discover

    a = np.zeros(16, np.int8)
    b, c = a.copy(), 1-a
    b[:8], c[:8:2] = 1, 0
    d = np.repeat([a+b, c+c], [30, 15], axis=0)
    if partial:
        d[0, 1:] = -1
    x = _block(d, .00001, np.full(15, gap))
    result = discover(x.log_gl, x.background, x.observed, x.gaps,
                      np.ones(16, bool), np.ones(16), outlier=.001,
                      depth=x.observed.astype(int), bp=np.arange(1,17), swapped=np.zeros(16,bool))
    fit = result.blocks[0].selected
    winner = fit.search.candidates[0]
    pair = winner.panel[:, -1] == 0
    assert pair.sum() == 2
    assert np.all(fit.calls[pair, 0] == -1)
    np.testing.assert_array_equal(fit.calls[~pair, 0], [0])
    # Refit no frequencies. Directly score the two assignments under
    # the same all-path law including the tiny connections to C.
    changed = winner.panel.copy()
    changed[pair, 0] ^= 1
    alternative = copying(_mixed(x,.001), changed, winner.frequency, result.mass)
    expected = 1. / (1. + np.exp(alternative.log_likelihood - winner.log_likelihood))
    _check(fit.row_orientation[pair, 0], expected)


@pytest.mark.parametrize("reads", [0, 1, 2])
def test_nested_reversal_cannot_orient_other_rows_without_evidence(reads):
    from haploom.local import discover

    # The unlinked heterozygotes inform the dosage, but complementing
    # the whole column preserves their likelihood at any row frequencies.
    flank = np.array([[0,0,0,1], [1,1,1,0], [0,0,1,0], [1,1,0,1]])
    anchors = np.repeat(np.tile(2*flank, (1, 4)), [19, 12, 13, 18], axis=0)
    dose = np.vstack((np.insert(anchors, 8, -1, axis=1), np.full((32, 17), -1)))
    dose[len(anchors):, 8] = 1
    seen = dose >= 0
    depth = seen.astype(int)*14
    gl = np.log(np.where(dose[..., None] == np.arange(3), .998, .001))
    gl[~seen] = 0.
    # Each weak link contributes at most log(.745/.255) in either
    # direction. Even two fall short of log(9) under any copying path.
    linked = slice(19, 19+reads)
    gl[linked, 8] = np.log([.745, .5, .255])
    depth[linked, 8] = 1
    seen[linked, 8] = True
    result = discover(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen, np.zeros(16),
                      np.ones(17, bool), np.ones(17), outlier=.001, depth=depth,
                      bp=np.arange(1, 18), swapped=np.zeros(17, bool))
    fit = result.blocks[0].selected
    assert len(fit.calls) == 4
    assert np.all(fit.calls[:, 8] == -1)
    p = fit.marginal_alt(calibrated=False)[:, 8]
    if not reads:
        _check(p, .5)
    else:
        # Bound applies before averaging over uncertain row identities.
        assert np.all(np.maximum(p, 1-p) <= 1/(1+(.255/.745)**reads) + 1.e-9)


@pytest.mark.parametrize("link, expected", [(1.2, -1), (3., 1)])
def test_one_anchor_cannot_lend_its_certainty_to_a_branch(link, expected):
    # A is anchored by AA. B is observed with A, C and D. Neither
    # leaf has an independent anchor. Only AB can name the direction
    # of BCD. At equal strength the old tree merged A into BCD first.
    h = np.random.default_rng(5656).integers(2, size=(4, 60), dtype=np.int8)
    h[:, 0] = 0, 1, 0, 0
    i, j = np.array([(0, 0)]*4 + [(0, 1), (1, 2), (1, 3)]).T
    dosage = h[i] + h[j]
    x = _block(dosage, .001)
    strength = np.array([8.]*4 + [link, 1.2, 1.2])
    x.log_gl[:, 0] = np.where(dosage[:, :1] == np.arange(3), 0., -strength[:, None])
    for order in ([0, 1, 2, 3], [3, 0, 2, 1]):
        fit = release(x, _tied(h[order]), 0.)
        np.testing.assert_array_equal(fit.calls[np.argsort(order), 0], [0, expected, -1, -1])
        # With known pair identities the exact posterior is expit(link).
        # The joint-sign approximation retains conditional bit uncertainty.
        p = fit.marginal_alt()[order.index(1), 0]
        assert abs(p - 1./(1.+np.exp(-link))) < .02


def test_conflicting_bridges_share_only_their_net_orientation_support():
    from haploom.local import _mixed

    a = np.zeros(16, np.int8)
    b, c = a.copy(), 1-a
    b[:8], c[:8:2] = 1, 0
    h = np.stack([a, b, c])
    d = np.repeat([a+b, c+c, a+c], [30, 15, 256], axis=0)
    d[-256::2, 0] = 1
    x = _block(d,.00001)
    x.log_gl[-256:,0] = np.log(np.where(d[-256:,0,None] == np.arange(3), 1., 1./3))
    for order in ([0,1,2], [2,1,0], [1,2,0]):
        fit = release(_mixed(x,.001), _tied(h[order]), .005)
        back = np.argsort(order)
        np.testing.assert_array_equal(fit.calls[back,0], [-1,-1,0])
        assert np.all(np.abs(fit.row_orientation[back[:2],0] - .5) < .02)


def test_overlapping_pair_chain_reverses_together_until_one_end_is_anchored():
    h = np.array([[0]*16, [1]*8 + [0]*8, [1]*16], np.int8)
    dosage = np.repeat([h[0]+h[1], h[0]+h[2]], 12, axis=0)
    raw = release(_block(dosage, .0001), _tied(h), 0.)
    assert np.all(raw.calls[:, :8] == -1)
    assert np.all(raw.orientation_groups[:, :8] == 0)
    seen = np.vstack((dosage, np.tile(2*h[2], (6, 1))))
    anchored = release(_block(seen, .0001), _tied(h), 0.)
    np.testing.assert_array_equal(anchored.calls[:, :8], h[:, :8])


def test_diffuse_partners_jointly_identify_dosage_but_cannot_orient_the_column():
    # Every sample with complete flanks is missing the focal site. A
    # separate set of heterozygotes there cannot distinguish a joint
    # reversal even though its fractional carrier support is substantial.
    left = np.eye(4, dtype=np.int8)
    h = np.column_stack((left, [0, 1, 0, 1], left))
    anchors = np.repeat(2*h, 12, axis=0)
    partial = np.full((32, h.shape[1]), -1)
    partial[:, 4] = 1
    for fixed in (False, True):
        data = np.vstack((anchors, partial))
        if not fixed:
            data[:len(anchors), 4] = -1
        out = release(_block(data, .001), _tied(h), .01)
        if fixed:
            np.testing.assert_array_equal(out.calls[:, 4], h[:, 4])
        else:
            assert np.all(out.carrier_mass[:, 4] > 2)
            assert np.all(out.supporters[:, 4] == 0)
            assert np.all(out.calls[:, 4] == -1)
            _check(out.marginal_alt()[:, 4], .5)
            assert len(np.unique(out.orientation_groups[:, 4])) == 1


def test_tied_different_counts_mix_likelihoods_and_transfer_to_each_own_row_count():
    training = _block([[0, 2], [0, 2], [2, 2], [0, 2]], error=.12)
    test = _block([[0, -1], [2, -1], [2, -1]], error=.07)
    raw = release(training, _tied([[0, 1]], [[0, 1], [1, 1]]), .03)
    assert raw.tied == 2
    panel = fair = 0.
    for c, p, keep, group in predictions(raw):
        data = copying(test, c.panel, c.frequency, .03, details=True, bit_log_odds=logit(p),
                       orientation_log_odds=logit(keep), groups=group, calibration=True)
        # Average likelihoods over rows within a leader. Both leaders
        # contribute equal weight despite having different counts.
        for i, sign, bit in product(range(len(p)), (0, 1), (0, 1)):
            sign_weight = (1-keep[i, 0] if sign else keep[i, 0])/len(p)
            value = np.exp(data.row_log_likelihood[0, i, sign, bit]) * sign_weight
            panel += value * (p[i, 0] if bit != sign else 1-p[i, 0])
            fair += value * .5
    terms = heldout(forecasts(raw), test, .03)
    _check(terms.failure_log_ratio, [np.log(fair/panel), 0.])
    fit = fit_calibration([(terms,)])
    adjusted = calibrate(raw, (terms,), fit)
    for before, after in zip(predictions(raw), predictions(adjusted, calibration=fit), strict=True):
        k = len(before[0].panel)
        share = adjusted.failure_probability/k
        _check(after[1], before[1]*(1-share)+.5*share)


def test_a_fair_training_bit_contributes_no_evidence_for_a_further_redraw():
    for k in (2, 4):
        h = np.column_stack((np.zeros(k), np.repeat(np.eye(k), 8, axis=1))).astype(np.int8)
        dosage = np.repeat(2*h, 3, axis=0)
        train = _block(dosage)
        train.observed[:, 0] = False
        raw = release(train, _tied(h), 0.)
        _check(raw.alt_probability[:, 0], .5)
        dosage[::3, 0] = 2
        result = heldout(forecasts(raw), _block(dosage, .001), 0.)
        _check(result.failure_log_ratio[0], 0.)


def test_recoding_donor_probabilities_preserves_the_prior_and_explored_rows():
    from haploom.dosages import cohort
    from haploom.local import discover
    from haploom.local_search import _CohortPrior

    gl = np.broadcast_to([0., -3., -10.], (12, 4, 3)).copy()
    gl[:, -1] = [-2., -1., 0.]
    seen = np.ones(gl.shape[:2], bool)
    _, bg = cohort(gl, seen, leave_one_out=True)
    block = LocalBlock(gl, bg, seen, np.zeros(3))
    mask = np.array([[False, False, False, True]])

    def run(ctx):
        result = discover(gl, bg, seen, block.gaps, np.ones(4, bool), np.ones(4),
                          depth=seen.astype(int)*4, bp=np.arange(1, 5), outlier=.001,
                          swapped=np.zeros(4, bool), contexts={0: ctx})
        selected = result.blocks[0].selected
        original = _CohortPrior(block, ctx)
        for c in selected.search.candidates:
            _check(c.sequence_prior, sequence_prior(c.panel, original))
        return selected.calls

    # 1-p in the input dtype can round to one. Even in double precision
    # taking a second complement can lose most of the smallest tail.
    for q in (1.e-8, 1.6e-16):
        p = np.where(mask, q, .5).astype(np.float32)
        ctx = LocalContext(np.zeros((1, 4)), p, mask, np.ones(1), 0.)
        got = run(ctx)
        np.testing.assert_array_equal(run(replace(ctx, alt_probability=p.astype(float))), got)
        extra = LocalContext(np.array([[0,0,0,0], [0,0,0,1]]), np.vstack((p, 1-p)),
                             np.tile(mask, (2,1)), np.array([1., 0.]), 0.)
        np.testing.assert_array_equal(run(extra), got)


def test_actual_discovery_context_is_target_excluded_and_omission_is_reversible():
    from haploom.local import discover

    h = np.array([[1, 0, 1, 1, 0, 0, 0, 1]], np.int8)
    g = np.tile(2*h, (8, 1))
    g[1:, 2] = -1
    block = _block(g)
    ctx = LocalContext(h, np.where(h, .98, .02), np.ones_like(h, bool), np.ones(1), 0.)

    def run(context):
        panels = discover(block.log_gl, block.background, block.observed,
                          block.gaps, np.ones(8, bool), np.ones(8), outlier=.001,
                          depth=block.observed.astype(int), bp=np.arange(1, 9),
                          contexts={0: context})
        assert len(panels.blocks) == 1
        return panels.blocks[0].selected

    base = run(None)
    assert base.supporters[0, 2] == 1 and base.calls[0, 2] == -1
    active = run(ctx)
    np.testing.assert_array_equal(active.calls, h)
    assert active.witness[0, 2]
    duplicate = run(LocalContext(np.tile(h, (2, 1)), np.tile(ctx.alt_probability, (2, 1)),
                                 np.ones((2, 8), bool), np.array([.4, .6]), 0.))
    _check(duplicate.marginal_alt(), active.marginal_alt())
    _check(duplicate.search.candidates[0].objective, active.search.candidates[0].objective)
    # Float32 outside posterior tables can store a certain bit. Round
    # endpoints inward on the actual arithmetic scale before logging.
    endpoint = run(replace(ctx, alt_probability=h.astype(np.float32)))
    np.testing.assert_array_equal(endpoint.calls, h)
    assert np.isfinite(endpoint.search.candidates[0].objective)
    assert np.isfinite(endpoint.marginal_alt()).all()
    skipped = run(replace(ctx, gap=None))
    _check(skipped.marginal_alt(), base.marginal_alt())
    np.testing.assert_array_equal(skipped.calls, base.calls)

@pytest.mark.parametrize("bridge", ["none", "balanced", "supported", "partial"])
@pytest.mark.parametrize("gap", [0., 5.e-6])
def test_phase_needs_a_connection_between_supported_stretches(bridge, gap):
    from haploom.emissions import cell_log_likelihood

    # Two disjoint groups. An all-heterozygous library knows the
    # dosage but cannot choose between the two possible connections.
    a, b, x = [10, 0], [0, 10], [-1, -1]
    ad = [[a, a, x, x], [b, b, x, x], [x, x, a, a], [x, x, b, b]] * 3
    if bridge == "balanced":
        ad.append([[5, 5]]*4)
    if bridge in ("supported", "partial"):
        ad.extend([[a]*4, [b]*4])
    if bridge == "partial":
        ad = [row+[x, x] for row in ad] + [[x]*4+[a, a], [x]*4+[b, b]]*3
    ad = np.asarray(ad, np.int32)
    length = ad.shape[1]
    valid = (ad >= 0).all(2)
    depth = np.where(valid, ad.sum(2), -1)
    for step in (1, -1):
        order = np.arange(length)[::step]
        swap = np.arange(length)%2 > 0
        reads = ad[::-1, order].copy()
        reads[:, swap] = reads[:, swap, ::-1]
        gl = cell_log_likelihood(reads)
        q = cohort(gl, valid[::-1, order], leave_one_out=True)[1]
        record = discover(gl, q, valid[::-1, order], np.full(length-1, gap),
                          np.ones(length, bool), np.ones(length), outlier=.001,
                          depth=depth[::-1, order], bp=np.arange(1, length+1)*100, swapped=swap)
        block, = record.blocks
        for result in (block.initial, block.selected):
            assert len(result.calls) == 2
            calls = np.where(result.calls < 0, -1, result.calls ^ swap)[:, order]
            if bridge == "supported":
                np.testing.assert_array_equal(np.sort(calls, axis=0), [[0]*4, [1]*4])
                assert (calls == calls[:, :1]).all()
                continue
            split = length - 2
            if bridge == "partial":
                # Both assignments join the first four sites identically.
                assert (calls[:, :split] == calls[:, :1]).all()
                assert set(calls[:, 0]) == {0, 1}
            else:
                assert np.all(calls[:, :split] < 0)
            assert np.all(calls[:, split:] < 0)
            # Initial exposure uses only training nominations. It may
            # have no pair of distinct words on the held-out stretch.
            # The full selection must compare both actual connections.
            if result is block.initial:
                continue
            assert result.tied >= 2
            _check(result.margin, 0.)
            # Preserve the supported relative phase inside both stretches
            # for later conditioning, with neither connection preferred.
            links = set()
            for c, *_ in predictions(result):
                h = (c.panel ^ swap)[:, order]
                assert np.all(h[:, :split] == h[:, :1])
                assert np.all(h[:, split:] == h[:, split:split+1])
                links.add(int(h[0, 0] ^ h[0, -1]))
            assert links == {0, 1}

@pytest.mark.parametrize("witness", ["uninvolved", "balanced", "weak", "ordered"])
def test_relative_identity_uses_the_carriers_and_preserves_the_read_order(witness):
    from haploom.emissions import cell_log_likelihood
    from haploom.local import _release

    # Two candidate founders each have independent homozygous witnesses
    # on both halves. The third word covers both but cannot phase either.
    length = 8
    first = np.array([[0]*length, [1]*length], np.int8)
    ad = []
    for end in (0, 4):
        for row in first:
            cells = np.full((length, 2), -1)
            cells[end:end+4] = (10, 0) if row[0] == 0 else (0, 10)
            ad.extend([cells]*8)
    if witness == "uninvolved":
        third = np.arange(length, dtype=np.int8)%2
        first = np.vstack((first, third))
        ad.extend([np.column_stack((10-10*third, 10*third))]*8)
    else:
        ad.append(np.full((length, 2), (6, 5) if witness == "weak" else (5, 5)))
    ad = np.asarray(ad, np.int32)
    gl = cell_log_likelihood(ad)
    seen = (ad >= 0).all(2)
    sign, persistence = np.zeros(seen.shape), np.zeros(seen.shape)
    if witness == "ordered":
        sign[-1] = .98
        persistence[-1, 1:] = .94
    block = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen, np.zeros(length-1),
                       heterozygote_skew=sign, persistence=persistence,
                       depth=np.where(seen, ad.sum(2), -1))
    answer = _release(block, None, .001, .01, starts=[first])
    assert len(answer.calls) == len(first)
    if witness == "ordered":
        assert answer.tied == 1
        assert sorted(map(tuple, answer.calls)) == sorted(map(tuple, first))
    else:
        assert answer.tied >= 2
        if witness == "uninvolved":
            assert sum(np.array_equal(row, third) for row in answer.calls) == 1
        assert np.count_nonzero(answer.calls < 0) == 2*length


def test_storage_uses_the_granted_bytes_before_repeating_a_completed_fit():
    from haploom import local_stage
    from haploom.local import PanelRoom
    from haploom.local_release import _archive_room
    from haploom.local_store import _array_bytes, _metadata

    # The reported K=20 case has three tied leaders and 37 more
    # alternatives. A separate quota for each array would lose the
    # whole search although the actual block fits its total byte grant.
    rng = np.random.default_rng(715)
    candidates = _tied(*rng.integers(2, size=(40, 20, 400), dtype=np.int8))
    ranked = tuple(replace(c, objective=0. if i < 3 else -10.) for i, c in enumerate(candidates.candidates))
    search = replace(candidates, tied=3, candidates=ranked)
    block = _block(rng.integers(3, size=(20, 400)))
    assert _archive_room(search, 400) == 33
    seen = []

    def fit(*, rows):
        seen.append(rows)
        limits = replace(block, row_room=rows.rows, archive_room=rows.archive)
        return release(limits, search, .01)

    result = local_stage._sized(fit)
    assert seen == [PanelRoom(32, 32)]
    assert result.tied == 3 and len(result.search.candidates) == 40
    assert _array_bytes(_metadata(result, writing=True)) <= seen[0].retained_site()*400
    # Bytes for the archive cannot stand in for a larger live HMM.
    assert not PanelRoom(19, 99).covers(20, 33)
    assert not PanelRoom(20, 32).covers(20, 33)
    assert PanelRoom(20, 33).covers(20, 33)
