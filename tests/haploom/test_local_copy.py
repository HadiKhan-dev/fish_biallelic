"""Small independent path and parameter checks for local copying."""

from scipy.special import logit
from itertools import product
from math import log
from types import SimpleNamespace

import numpy as np
import pytest

from haploom.local import LocalBlock
from haploom.local_copy import _LANES, PSEUDOCOUNT, _component_gains, _run_slice, copying, fit_frequency


def _check(actual, expected):
    # Independent paths sum in a different order. This allows roundoff
    # well below any of the probabilities or log contrasts tested here.
    np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-10, equal_nan=False)


def test_log_mass_sums_cover_knot_boundaries_and_impossible_paths():
    from haploom.local_sweep import _add

    # Straddle every midpoint, including the far-tail cutoff.
    boundaries = np.r_[np.arange(0, 37, 1/16), -np.log(np.finfo(float).eps)]
    distances = (boundaries[:, None] + [-1.e-7, 0., 1.e-7]).ravel()
    left = np.r_[np.zeros(len(distances)), -np.inf, -np.inf, -4000.]
    right = np.r_[-distances, -np.inf, -4., -4001.]
    expected = np.logaddexp(left, right)
    for a, b in ((left, right), (right, left)):
        _check([_add(x, y, False) for x, y in zip(a, b, strict=True)], expected)


def _data():
    panel = np.array([[0, 0, 1], [1, 0, 0]])
    gl = np.array([[[.1, .6, .3], [.3, .2, .9], [.9, .8, .1]],
                   [[.9, .1, .5], [.2, .5, .1], [.1, .7, .6]]])
    bg = np.array([[[.04, .94, .02], [.01, .08, .91], [.75, .15, .10]],
                   [[.29, .64, .07], [.81, .02, .17], [.04, .88, .08]]])
    seen = np.array([[True, True, True], [False, True, True]])
    gaps = np.array([log(4/3), log(2)]) / 2
    return LocalBlock(np.log(gl), bg, seen, gaps), panel


def _histories(redraws):
    # State 2 is absent. At the second and third sites an event of
    # -1 is a retention. A redraw to the old label counts as a draw.
    pi = np.array([.3, .5, .2])
    events = np.array(list(product(range(3), range(-1, 3), range(-1, 3))))
    paths = events.copy()
    mass = pi[paths[:, 0]]
    for t, redraw in enumerate(redraws, 1):
        a = events[:, t]
        paths[:, t] = np.where(a == -1, paths[:, t-1], a)
        mass *= np.where(a == -1, 1 - redraw, redraw * pi[a])
    draws = (events[..., None] == np.arange(2)).sum(axis=1)
    i, j = np.indices((len(mass), len(mass))).reshape(2, -1)
    return paths[i], paths[j], mass[i] * mass[j], draws[i] + draws[j]


def _oracle(panel, gl, bg, seen, redraws=(.25, .5)):
    """Sum explicit ordered pair trajectories under all local hypotheses."""
    a, b, prior, draws = _histories(redraws)
    site = np.arange(3)
    absent = (a == 2).astype(int) + (b == 2)
    gl = np.where(seen[:, None], gl, 1.)
    f = (bg[:, 1] + 2 * bg[:, 2]) / 2

    def law(bits):
        row = np.vstack((bits, f))
        x, y = row[a, site], row[b, site]
        q = np.stack(((1-x)*(1-y), x*(1-y)+y*(1-x), x*y), axis=-1)
        return np.where((absent == 2)[..., None], bg, q)

    q = law(panel)
    emission = (q * gl).sum(axis=-1)
    full = prior * emission.prod(axis=1)
    total = full.sum()
    leave = prior[:, None] * np.stack([np.prod(np.delete(emission, t, axis=1), axis=1) for t in site], axis=1)
    weights = leave / leave.sum(axis=0)
    post = full / total
    allele = np.vstack((panel, f))
    odds, deletion, counts, carriers = [], [], [], []
    for k in range(3):
        copies = (a == k).astype(int) + (b == k)
        counts.append(post @ copies)
        if k == 2:
            break
        carriers.append(post @ (copies > 0))
        hypotheses = []
        for bit in (0, 1):
            new = panel.copy()
            new[k] = bit  # Only the focal emission is used in each contrast.
            hypotheses.append((leave * (law(new) * gl).sum(axis=-1)).sum(axis=0))
        odds.append(np.log(hypotheses[1] / hypotheses[0]))
        partner = np.where(a == k, b, a)
        p = allele[partner, site]
        doubled = gl[:, 0] * (1-p) + gl[:, 2] * p
        lost = np.where(copies == 0, emission, np.where(copies == 1, doubled, 0.))
        deletion.append(np.where(seen, np.log((leave * lost).sum(axis=0) / total), 0.))

    return dict(sample_log_likelihood=log(total), draws=post @ draws,
                copies=np.array(counts).T, carrier=np.array(carriers).T,
                unknown_probability=np.stack([post @ (absent == u) for u in range(3)], axis=1),
                known=(q * (weights * (absent == 0))[..., None]).sum(axis=0),
                unexplained=(q * (weights * (absent > 0))[..., None]).sum(axis=0),
                log_odds=np.array(odds).T, loss=np.array(deletion).T)


def test_ordered_histories_include_repeat_draws_and_joint_absent_background():
    block, panel = _data()
    result = copying(block, panel, [.375, .625], .2, details=True)
    draws = np.zeros(2)
    for n in range(2):
        expected = _oracle(panel, np.exp(block.log_gl[n]), block.background[n], block.observed[n])
        draws += expected.pop("draws")
        for key, values in expected.items():
            _check(getattr(result, key)[n], values)
    _check(result.draws, draws)
    _check(result.log_likelihood, result.sample_log_likelihood.sum())
    _check(result.copies.sum(axis=-1), 2.)
    _check(result.unknown_probability.sum(axis=-1), 1.)
    _check((result.known + result.unexplained).sum(axis=-1), 1.)
    _check(result.copies[:, :, -1], result.unknown_probability @ [0., 1., 2.])
    summary = copying(block, panel, [.375, .625], .2)
    _check(summary.draws, draws)
    _check(summary.sample_log_likelihood, result.sample_log_likelihood)
    assert summary.known is None


@pytest.mark.parametrize("redraws", [(.25, .5), (0., .5), (0., 0.)])
def test_detail_lanes_and_plateau_exclusions_match_ordered_paths(redraws):
    from haploom.local_copy import _inspect

    # Distinct emissions in every lane. The partial last vector contains
    # an incompatible background on one site, requiring log arithmetic.
    rng = np.random.default_rng(751)
    n = _LANES + 3
    panel = np.array([[0, 0, 1], [1, 1, 0]], np.int8)
    gl = rng.uniform(.02, 1., (n, 3, 3))
    bg = rng.dirichlet(np.ones(3), size=(n, 3))
    seen = np.ones((n, 3), bool)
    seen[::3, 1] = False
    gl[-1, 0] = [1., 0., 1.e-250]
    bg[-1, 0] = [0., 1., 0.]
    with np.errstate(divide="ignore"):
        block = LocalBlock(np.log(gl), bg, seen, -.5*np.log1p(-np.asarray(redraws)))
    fit = copying(block, panel, [.375, .625], .2, details=True)
    proposal = _inspect(block, panel, [.375, .625], .2)
    draws = np.zeros(2)
    for i in range(n):
        reference = _oracle(panel, gl[i], bg[i], seen[i], redraws)
        draws += reference.pop("draws")
        for key, value in reference.items():
            _check(getattr(fit, key)[i], value)
        for key in ("sample_log_likelihood", "copies", "carrier", "log_odds"):
            _check(getattr(proposal, key)[i], reference[key])
    _check(fit.draws, draws)
    assert proposal.draws is None


def test_both_homologues_change_and_a_same_row_redraw_counts():
    gl = np.eye(3)[[[0, 2], [0, 0]]]
    with np.errstate(divide="ignore"):
        block = LocalBlock(np.log(gl), np.full_like(gl, 1/3), np.ones((2, 2), bool), np.array([log(1.25)/2]))
    result = copying(block, [[0, 0], [1, 1]], [.5, .5], 0., details=True)
    _check(result.sample_log_likelihood, np.log([.25 * .1**2, .25 * .9**2]))
    _check(result.copies[:, 1], [[0., 2., 0.], [2., 0., 0.]])
    _check(result.draws, [4 + 2/9, 2])
    _check(result.known[0, 1], [.81, .18, .01])
    _check(result.unexplained, 0.)
    with pytest.raises(ValueError, match="impossible"):
        copying(LocalBlock(block.log_gl, block.background, block.observed, np.zeros(1)),
                [[0, 0], [1, 1]], [.5, .5], 0.)

def test_shared_allele_alternatives_must_be_compared_across_samples():
    gl = np.array([[[.99, .005, .005]], [[.005, .005, .99]]])
    block = LocalBlock(np.log(gl), np.full_like(gl, 1/3), np.ones((2, 1), bool), np.empty(0))
    result = copying(block, [[0]], [1.], 0., details=True)
    _check(result.log_odds.ravel(), [log(.005/.99), log(.99/.005)])
    _check(result.log_odds.sum(), 0.)
    _check(result.carrier, 1.)
    _check(result.copies[..., 0], 2.)
    assert np.all(np.isneginf(result.loss))
    # One shared unknown. Independent integrations would inflate this
    # likelihood fifty-fold by fitting two incompatible alleles.
    alt = copying(block, [[1]], [1.], 0.)
    _check(.5 * (np.exp(result.log_likelihood) + np.exp(alt.log_likelihood)), .99 * .005)
    with pytest.raises(ValueError, match="concrete"):
        copying(block, [[-1]], [1.], 0.)


def test_neutral_cells_and_absent_only_fit_supply_no_named_evidence():
    block, panel = _data()
    empty = LocalBlock(block.log_gl, block.background, np.zeros((2, 3), bool), block.gaps)
    result = fit_frequency(empty, panel, .3, frequency=[.25, .75], details=True)
    _check(result.frequency, [.5, .5])
    _check(result.draws, 0.)
    _check(result.copies, np.broadcast_to([.7, .7, .6], (2, 3, 3)))
    _check(result.log_likelihood, 0.)
    _check(result.log_odds, 0.)
    _check(result.loss, 0.)
    result = copying(block, panel, [.5, .5], 1., details=True)
    _check(result.draws, 0.)
    _check(result.carrier, 0.)
    _check(result.known, 0.)
    _check(result.unexplained, block.background)
    _check(result.log_odds, 0.)


def test_all_labels_and_site_order_can_change_together():
    block, panel = _data()
    f = np.array([.23, .77])
    reference = copying(block, panel, f, .04, details=True)
    reverse = LocalBlock(block.log_gl[::-1, ::-1, ::-1], block.background[::-1, ::-1, ::-1],
                         block.observed[::-1, ::-1], block.gaps[::-1])
    result = copying(reverse, 1 - panel[::-1, ::-1], f[::-1], .04, details=True)
    _check(result.sample_log_likelihood[::-1], reference.sample_log_likelihood)
    # Draw *destinations* include an initial draw, so reversing the
    # trajectory preserves the multiset of each run's generating labels.
    _check(result.draws[::-1], reference.draws)
    _check(result.log_odds[::-1, ::-1, ::-1], -reference.log_odds)
    _check(result.copies[::-1, ::-1, [1, 0, 2]], reference.copies)
    _check(result.carrier[::-1, ::-1, ::-1], reference.carrier)
    _check(result.loss[::-1, ::-1, ::-1], reference.loss)
    _check(result.known[::-1, ::-1, ::-1], reference.known)
    _check(result.unexplained[::-1, ::-1, ::-1], reference.unexplained)


def test_em_matches_closed_form_when_named_draws_known():
    # Two flat-map columns give each sample exactly two draws. Counts
    # of REF and ALT are 6 and 2. Adding unexposed samples cannot bias f.
    dose = np.array([0, 0, 1, 1, 0, 0])
    gl = np.repeat(np.eye(3)[dose, None], 2, axis=1)
    seen = np.ones((6, 2), bool)
    seen[4:] = False
    with np.errstate(divide="ignore"):
        block = LocalBlock(np.log(gl), np.full_like(gl, 1/3), seen, np.zeros(1))
    result = fit_frequency(block, [[0, 0], [1, 1]], 0., details=True)
    assert result.converged
    _check(result.draws, [6., 2.])
    _check(result.frequency, np.array([6.5, 2.5]) / 9.)
    _check(result.copies[4:, :, 0], 2 * 6.5 / 9)


def test_plateau_does_not_lose_a_suppressed_trajectory_to_underflow():
    # On two constant rows the opposite flanks cancel, including for
    # a true heterozygote. Filtering in ordinary units loses the ALT pair.
    gl = np.array([[[0., -500., -1000.], [-1000., -500., 0.]]])
    block = LocalBlock(gl, np.full_like(gl, 1/3), np.ones((1, 2), bool), np.zeros(1))
    result = copying(block, [[0, 0], [1, 1]], [.75, .25], 0., details=True)
    _check(result.log_likelihood, -1000.)
    _check(result.copies[0, :, 0], 1.5)
    _check(result.copies[0, :, 1], .5)
    _check(result.known[0], [[0., 0., 1.], [1., 0., 0.]])


def test_inserting_a_masked_marker_preserves_likelihood_and_matched_posteriors():
    block, panel = _data()
    result = copying(block, panel, [.375, .625], .2, details=True)
    seen = np.insert(block.observed, 1, False, axis=1)
    intermediate = LocalBlock(np.insert(block.log_gl, 1, -10., axis=1),
                              np.insert(block.background, 1, 1/3, axis=1), seen,
                              np.r_[.25 * block.gaps[0], .75 * block.gaps[0], block.gaps[1]])
    split = copying(intermediate, np.insert(panel, 1, 1, axis=1), [.375, .625], .2, details=True)
    _check(split.log_likelihood, result.log_likelihood)
    _check(split.copies[:, [0, 2, 3]], result.copies)
    _check(split.known[:, [0, 2, 3]], result.known)
    _check(split.unexplained[:, [0, 2, 3]], result.unexplained)
    _check(split.log_odds[:, 1], 0.)


def _row_oracle(block, panel, f, mass, p, keep, groups):
    """Integrate nonfocal bits explicitly before sharing the focal bit and sign."""
    k, length = panel.shape
    expected = np.empty((length, k, 2, 2))
    choices = np.array(list(product((0, 1), repeat=k)))
    for t in range(length):
        omitted = block.observed.copy()
        omitted[:, t] = False
        cavity = LocalBlock(block.log_gl, block.background, omitted, block.gaps)
        normalizer = copying(cavity, panel, f, mass).sample_log_likelihood
        offset = block.observed[:, t] * block.log_gl[:, t].max(axis=1)
        likelihood = []
        for bits in choices:
            changed = panel.copy()
            changed[:, t] = bits
            logs = copying(block, changed, f, mass).sample_log_likelihood
            likelihood.append(np.exp(logs-normalizer-offset))
        for i, sign, value in product(range(k), (0, 1), (0, 1)):
            weights = (choices[:, i] == value).astype(float)
            for group in np.unique(groups[:, t]):
                at = np.flatnonzero((groups[:, t] == group) & (np.arange(k) != i))
                if not len(at):
                    continue
                chance = 1-sign if groups[i, t] == group else keep[at[0], t]
                bits = np.where(choices[:, at], p[at, t], 1-p[at, t])
                weights *= chance * bits.prod(1) + (1-chance) * (1-bits).prod(1)
            expected[t, i, sign, value] = np.log(weights @ likelihood).sum()
    return expected


def test_calibration_matches_explicit_shared_bit_completions():
    block, panel = _data()
    p = np.array([[.1, .38, .93], [.8, .2, .12]])
    f, mass = [.375, .625], .2
    scored = copying(block, panel, f, mass, details=True, bit_log_odds=logit(p), calibration=True)
    baseline = copying(block, panel, f, mass, details=True)
    _check(scored.known, baseline.known)
    _check(scored.unexplained, baseline.unexplained)
    _check(scored.log_likelihood, baseline.log_likelihood)
    groups = np.broadcast_to(np.arange(2)[:, None], panel.shape)
    _check(scored.row_log_likelihood, _row_oracle(block, panel, f, mass, p, np.ones_like(p), groups))


def test_calibration_retains_structural_zeros_and_log_scale():
    gl = np.array([[[-np.inf, -np.inf, 0.]], [[0., -2000., -1000.]]])
    block = LocalBlock(gl, np.full_like(gl, 1/3), np.ones((2, 1), bool), np.empty(0))
    # One bit must serve both samples, even if a fair redraw restores
    # support to an allele which the training distribution excluded.
    for p in (0., 1.):
        scored = copying(block, [[1]], [1.], 0., details=True, bit_log_odds=logit([[p]]), calibration=True)
        assert np.isneginf(scored.row_log_likelihood[0, 0, :, 0]).all()
        _check(scored.row_log_likelihood[0, 0, :, 1], -1000.)


def test_soft_predictions_integrate_joint_orientation_and_shared_homozygous_bits():
    block, panel = _data()
    p = np.array([[.75, .25, .90], [.05, .99, .4]])
    m = np.array([.4, 1., 0.])
    f, mass = [.375, .625], .2
    groups = np.zeros_like(panel)
    scored = copying(block, panel, f, mass, details=True, bit_log_odds=logit(p),
                     orientation_log_odds=logit(np.broadcast_to(m, panel.shape)), groups=groups)
    tree = np.tile([0, 1], (3, 1, 1))
    alternatives = copying(block, panel, f, mass, details=True, tree=tree)
    hard = copying(block, panel, f, mass, details=True)
    _check(scored.known, hard.known)
    _check(scored.unexplained, hard.unexplained)
    assert hard.soft_known is hard.soft_unexplained is hard.row_log_likelihood is None
    for t in range(3):
        flipped = panel.copy()
        flipped[:, t] ^= 1
        difference = copying(block, flipped, f, mass).sample_log_likelihood - hard.sample_log_likelihood
        _check(alternatives.component_gain[:, t, 0], difference)
        known = np.zeros((2, 3))
        absent = np.zeros_like(known)
        for bits in product((0, 1), repeat=2):
            bits = np.asarray(bits, bool)
            changed = panel.copy()
            changed[:, t] = bits
            # One flip for both names, even in a heterozygous cell.
            q = np.where(bits, p[:, t], 1 - p[:, t])
            weight = m[t] * q.prod() + (1 - m[t]) * (1 - q).prod()
            conditional = copying(block, changed, f, mass, details=True)
            known += weight * conditional.known[:, t]
            absent += weight * conditional.unexplained[:, t]
        _check(scored.soft_known[:, t], known)
        _check(scored.soft_unexplained[:, t], absent)


def test_a_neutral_structural_zero_in_a_plateau_preserves_the_law():
    block, panel = _data()
    p = np.array([[.7, .8, .4], [.2, .1, .55]])
    ordinary = copying(block, panel, [.3, .7], .15, details=True, bit_log_odds=logit(p), calibration=True)
    # The new column forms a plateau. Only REF can occur under
    # any occupied pair, so it has exactly unit likelihood for all paths.
    log_gl = np.insert(block.log_gl, 0, [0., -np.inf, -np.inf], axis=1)
    bg = np.insert(block.background, 0, [1., 0., 0.], axis=1)
    seen = np.insert(block.observed, 0, True, axis=1)
    expanded = LocalBlock(log_gl, bg, seen, np.r_[0., block.gaps])
    shifted = copying(expanded, np.insert(panel, 0, 0, axis=1), [.3, .7], .15, details=True,
                      bit_log_odds=logit(np.insert(p, 0, 0., axis=1)), calibration=True)
    _check(shifted.sample_log_likelihood, ordinary.sample_log_likelihood)
    _check(shifted.draws, ordinary.draws)
    for field in ("copies", "carrier", "log_odds", "loss", "unknown_probability", "known", "unexplained",
                  "soft_known", "soft_unexplained"):
        _check(getattr(shifted, field)[:, 1:], getattr(ordinary, field))
    _check(shifted.row_log_likelihood[1:], ordinary.row_log_likelihood)


def test_mixed_numerical_range_and_partial_last_batch_match_independent_slices():
    block, panel = _data()
    # Use several full and partial native groups. Both samples are
    # represented in each numerical coordinate system.
    sample = np.arange(39) % 2
    gl = block.log_gl[sample].copy()
    gl[::3, 1, 1] = -np.inf
    gl[5::8, 2] += 7.
    seen = block.observed[sample]
    seen[19] = False
    bg = block.background[sample]
    full = LocalBlock(gl, bg, seen, block.gaps)
    f, mass = [.22, .78], .01
    p = np.array([[.1, .38, .93], [.8, .2, .12]])
    result = copying(full, panel, f, mass, details=True, bit_log_odds=logit(p), calibration=True)
    reverse = np.arange(len(sample))[::-1]
    reversed_block = LocalBlock(gl[reverse], bg[reverse], seen[reverse], block.gaps)
    backward = copying(reversed_block, panel, f, mass, details=True, bit_log_odds=logit(p), calibration=True)
    _check(result.draws, backward.draws)
    _check(result.log_likelihood, backward.log_likelihood)
    # Each slice starts at a different lane alignment. The recurrence,
    # marginal, and conditional statistics must all retain sample order.
    cuts = (slice(0, 5), slice(5, 24), slice(24, None))
    pieces = [copying(LocalBlock(gl[i], bg[i], seen[i], block.gaps), panel, f, mass,
                      details=True, bit_log_odds=logit(p), calibration=True) for i in cuts]
    _check(result.draws, sum(piece.draws for piece in pieces))
    _check(result.row_log_likelihood, backward.row_log_likelihood)
    _check(result.row_log_likelihood, sum(piece.row_log_likelihood for piece in pieces))
    for field in ("sample_log_likelihood", "copies", "carrier", "log_odds", "loss", "unknown_probability",
                  "known", "unexplained", "soft_known", "soft_unexplained"):
        _check(getattr(result, field), np.concatenate([getattr(piece, field) for piece in pieces]))
        _check(getattr(result, field), getattr(backward, field)[reverse])


@pytest.mark.parametrize("strength", [240., 600.])
def test_opposed_deep_plateau_with_supported_flanks_and_missing_cell(strength):
    # A single plateau spends 2*strength nats. Opposing evidence must
    # survive a change of order, also when the first singleton has structural
    # zeros for dosages that no supported pair can generate.
    gl = np.array([[0., 0., 0.], [-.5, -.7, -.3], [0., -strength/2, -strength],
                   [0., -1.e4, -2.e4], [-strength, -strength/2, 0.], [-.1, -.5, -.3]])
    both = np.stack((gl, gl))
    both[1, 0, 1:] = -np.inf
    bg = np.broadcast_to([.15, .35, .5], both.shape).copy()
    bg[:, 0] = [1., 0., 0.]
    bg[:, 2:5] = [0., 0., 1.]
    panel = np.array([[0, 0, 0, 0, 0, 1], [0, 1, 1, 1, 1, 0]])
    seen = np.ones((2, 6), bool)
    seen[:, 3] = False
    block = LocalBlock(both, bg, seen, np.array([.1, .1, 0., 0., .05]))
    result = copying(block, panel, [.7, .3], .1, details=True, bit_log_odds=logit(.1+.8*panel), calibration=True)
    _check(result.sample_log_likelihood[0], result.sample_log_likelihood[1])
    _check(result.copies.sum(axis=2), 2.)
    _check(result.unknown_probability.sum(axis=2), 1.)
    for field in ("copies", "carrier", "log_odds", "loss", "known", "unexplained",
                  "soft_known", "soft_unexplained"):
        values = getattr(result, field)
        assert np.isfinite(values[:, 1:]).all()
        _check(values[0, 1:], values[1, 1:])
    assert np.isfinite(result.row_log_likelihood[1:]).all()
    # Opposing flank evidence cancels exactly across the constant pair.
    neutral = gl[None].copy()
    neutral[:, 2:5] = 0.
    reference = copying(LocalBlock(neutral, bg[:1], seen[:1], block.gaps), panel, [.7, .3], .1, details=True)
    _check(result.log_likelihood, 2 * (reference.log_likelihood - strength))
    _check(result.copies[0], reference.copies[0])
    _check(result.draws, 2 * reference.draws)


@pytest.mark.parametrize("mass", [0., .2])
def test_component_gains_rescore_exactly_under_disconnected_support(mass):
    block, _ = _data()
    panel = np.array([[0, 0, 1], [1, 0, 0], [1, 1, 1], [0, 1, 0], [1, 1, 0]])
    # Include noncontiguous groups, both merge orders, singletons,
    # nested and disconnected comparisons and a whole-site reversal.
    tree = np.array([[[0, 2], [1, 3], [5, 4], [6, 7]],
                     [[1, 4], [5, 3], [6, 2], [0, 7]],
                     [[0, 1], [4, 5], [2, 3], [6, 7]]])
    f = np.array([.35, .05, .10, .22, .28])
    result = copying(block, panel, f, mass, details=True, tree=tree)
    _check(_component_gains(block, panel, f, mass, tree), result.component_gain)
    for t, merges in enumerate(tree):
        members = [[i] for i in range(len(panel))]
        for r, (left, right) in enumerate(merges):
            members.append(members[left] + members[right])
            changed = panel.copy()
            changed[members[-1], t] ^= 1
            alternative = copying(block, changed, f, mass)
            _check(result.component_gain[:, t, r], alternative.sample_log_likelihood - result.sample_log_likelihood)


def test_two_row_projection_keeps_structural_zeros_and_the_mixed_pair():
    block = LocalBlock(np.array([[[0., -np.inf, -np.inf]]]), np.full((1, 1, 3), 1/3),
                       np.ones((1, 1), bool), np.empty(0))
    # Reversing both bits removes all support. Each restored bit permits
    # the self-pair of that row with mass .5². No ∞ minus ∞.
    result = copying(block, [[0], [0]], [.5, .5], 0., details=True, tree=[[[0, 1]]])
    assert np.isneginf(result.component_gain).all()
    scored = copying(block, [[0], [0]], [.5, .5], 0., details=True, bit_log_odds=logit([[.5], [.5]]), calibration=True)
    # A fair partner makes the likelihood a half-sum over its two states.
    _check(np.exp(scored.row_log_likelihood), np.broadcast_to([.625, .125], (1, 2, 2, 2)))


def test_unrelated_homozygotes_cannot_resolve_a_heterozygous_groups_phase():
    a = np.zeros(16, np.int8)
    b = a.copy()
    b[:8] = 1
    c = np.ones(16, np.int8)
    c[:8:2] = 0
    panel = np.stack((a, b, c))
    dose = np.repeat([a+b, c+c, a+a], [30, 15, 6], axis=0)
    gl = np.log(np.where(dose[..., None] == np.arange(3), .999, .001))
    block = LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape), np.ones_like(dose, bool),
                       np.zeros(15))
    tree = np.tile([[0, 1], [3, 2]], (16, 1, 1))
    result = copying(block, panel, [.3, .3, .4], .1, details=True, tree=tree)
    against = result.component_gain[:, :8]
    _check(against[:45, :, 0].sum(axis=0), 0.)
    assert (against[:45, :, 1].sum(axis=0) < -25).all()
    assert (against[:, :, 0].sum(axis=0) < -25).all()


def test_shared_and_independent_signs_use_each_observation_once():
    block, _ = _data()
    panel = np.array([[0, 0, 1], [1, 0, 0], [1, 1, 1]])
    groups = np.array([[0, 1, 2], [0, 2, 0], [2, 2, 2]])
    keep = np.array([[.35, .1, .5], [.35, .8, 1.], [.6, .8, .5]])
    p = np.array([[.02, .2, .9], [.95, .44, .02], [.75, .66, .5]])
    f, mass = [.27, .51, .22], .12
    result = copying(block, panel, f, mass, details=True, bit_log_odds=logit(p),
                     groups=groups, orientation_log_odds=logit(keep), calibration=True)
    _check(result.row_log_likelihood, _row_oracle(block, panel, f, mass, p, keep, groups))


def test_diffuse_carriers_are_projected_without_an_arbitrary_anchor():
    block, _ = _data()
    panel = np.array([[0, 0, 1], [1, 0, 0], [1, 1, 1], [0, 1, 1]])
    groups = np.tile([[0], [1], [0], [1]], (1, 3))
    keep = np.tile([[.38], [.77], [.38], [.77]], (1, 3))
    p = np.tile([[0.], [.41], [1.], [.68]], (1, 3))
    f = np.full(4, .25)
    expected = _row_oracle(block, panel, f, .25, p, keep, groups)
    for order in (np.arange(4), np.array([3, 0, 2, 1])):
        result = copying(block, panel[order], f, .25, details=True, bit_log_odds=logit(p[order]),
                         groups=groups[order], orientation_log_odds=logit(keep[order]), calibration=True)
        _check(result.row_log_likelihood, expected[:, order])


def _site_by_site_reference(block, panel, frequency, mass, **options):
    """Force the log-coordinate sweep. Independent enumeration above
    also checks the recurrence, including exact zero-distance steps.
    """
    prepared = block.copying
    view = SimpleNamespace(observed=block.observed, map_work=map,
                           copying=(*prepared[:-1], np.full_like(prepared[-1], -np.inf)))
    return copying(view, panel, frequency, mass, **options)


def _synthetic_block(seed, n, length, k, gaps, *, depth=4., near_dup=False):
    rng = np.random.default_rng(seed)
    panel = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    if near_dup and k >= 4:
        # Create correlated/near-duplicate founders to exercise slow EM convergence.
        panel[1] = panel[0].copy()
        panel[1, ::11] ^= 1
        panel[3] = panel[2].copy()
        panel[3, ::9] ^= 1
    f_true = rng.dirichlet(np.full(k, 1.5))
    h1 = rng.choice(k, size=n, p=f_true)
    h2 = rng.choice(k, size=n, p=f_true)
    # Introduce one switch near the middle for half the samples.
    sw = np.arange(n) % 2 == 0
    h1_t = np.repeat(h1[:, None], length, axis=1)
    h2_t = np.repeat(h2[:, None], length, axis=1)
    h1_t[sw, length // 2:] = rng.choice(k, size=int(sw.sum()), p=f_true)[:, None]
    dosage = panel[h1_t, np.arange(length)] + panel[h2_t, np.arange(length)]
    # Binomial sequencing-like log-GLs around the true dosage.
    n_reads = rng.poisson(depth, size=(n, length))
    p_alt = np.where(dosage == 0, 0.01, np.where(dosage == 1, 0.5, 0.99))
    alt_reads = rng.binomial(n_reads, p_alt)
    ref_reads = n_reads - alt_reads
    eps = 0.01
    log_gl = np.empty((n, length, 3), dtype=float)
    log_gl[..., 0] = ref_reads * np.log(1. - eps) + alt_reads * np.log(eps)
    log_gl[..., 1] = n_reads * np.log(0.5)
    log_gl[..., 2] = ref_reads * np.log(eps) + alt_reads * np.log(1. - eps)
    seen = n_reads > 0
    seen[-1, :] = False  # flat/unobserved sample must supply zero draws
    af = np.clip(panel.mean(axis=0), 0.05, 0.95)
    bg1 = np.stack(((1. - af) ** 2, 2. * af * (1. - af), af ** 2), axis=-1)
    bg = np.broadcast_to(bg1, (n, length, 3)).copy()
    return LocalBlock(log_gl, bg, seen, gaps), panel, f_true


def test_plateau_matches_log_coordinates_and_invariances():
    # A 101-site plateau leaves enough range for a positive-coordinate
    # sweep, independently checked against forced log arithmetic.
    length = 120
    gaps = np.full(length - 1, 0.004, dtype=float)
    gaps[10:110] = 0.0
    gaps[3:5] = 0.0
    block, panel, f = _synthetic_block(202601, 20, length, 5, gaps, depth=6.)
    mass = 0.05

    prior = np.r_[(1.-mass)*f, mass]
    assert (block.copying[-1] + 8*np.log(prior).min() > 0.).all()
    # Compare summaries with the log-coordinate calculation.
    fast = copying(block, panel, f, mass, details=False)
    ref = _site_by_site_reference(block, panel, f, mass, details=False)
    _check(fast.log_likelihood, ref.log_likelihood)
    _check(fast.sample_log_likelihood, ref.sample_log_likelihood)
    _check(fast.draws, ref.draws)

    # Check cavities, odds, loss, soft predictions, shared bits and the phase tree.
    rng = np.random.default_rng(202602)
    prob = np.where(panel == 1, rng.uniform(0.75, 0.95, panel.shape), rng.uniform(0.05, 0.25, panel.shape))
    grp = np.tile(np.array([0, 0, 2, 3, 3])[:, None], (1, length))
    ori = np.tile(np.array([0.8, 0.8, 1.0, 0.65, 0.65])[:, None], (1, length))
    fast_d = copying(block, panel, f, mass, details=True, bit_log_odds=logit(prob), orientation_log_odds=logit(ori),
                     groups=grp, calibration=True)
    ref_d = _site_by_site_reference(block, panel, f, mass, details=True, bit_log_odds=logit(prob),
                                    orientation_log_odds=logit(ori), groups=grp, calibration=True)
    _check(fast_d.log_likelihood, ref_d.log_likelihood)
    for field in ("sample_log_likelihood", "draws", "copies", "carrier", "unknown_probability",
                  "log_odds", "known", "unexplained", "loss",
                  "soft_known", "soft_unexplained", "row_log_likelihood"):
        _check(getattr(fast_d, field), getattr(ref_d, field))

    tree = np.tile(np.array([[0, 1], [5, 2], [6, 3], [7, 4]]), (length, 1, 1))
    fast_t = copying(block, panel, f, mass, details=True, tree=tree)
    ref_t = _site_by_site_reference(block, panel, f, mass, details=True, tree=tree)
    _check(fast_t.component_gain, ref_t.component_gain)

    # Exercise frequency updates on the plateau.
    fitted = fit_frequency(block, panel, mass, details=False)
    fitted_det = fit_frequency(block, panel, mass, details=True)
    assert fitted.converged and fitted_det.converged
    _check(fitted.frequency, fitted_det.frequency)
    _check(fitted.log_likelihood, fitted_det.log_likelihood)
    check_f = _site_by_site_reference(block, panel, fitted.frequency, mass, details=False)
    _check(fitted.log_likelihood, check_f.log_likelihood)
    _check(fitted.draws, check_f.draws)

    # Transform REF/ALT labels, samples, founders and chromosome direction together.
    s_perm = rng.permutation(20)
    k_perm = rng.permutation(5)
    trans = LocalBlock(block.log_gl[s_perm][:, ::-1, ::-1], block.background[s_perm][:, ::-1, ::-1],
                       block.observed[s_perm][:, ::-1], block.gaps[::-1])
    res_t = copying(trans, 1 - panel[k_perm][:, ::-1], f[k_perm], mass, details=True)
    _check(res_t.sample_log_likelihood, fast_d.sample_log_likelihood[s_perm])
    _check(res_t.draws, fast_d.draws[k_perm])
    _check(res_t.log_odds, -fast_d.log_odds[s_perm][:, ::-1, :][:, :, k_perm])
    _check(res_t.copies[..., :5], fast_d.copies[s_perm][:, ::-1, :][:, :, k_perm])
    _check(res_t.copies[..., 5], fast_d.copies[s_perm][:, ::-1, 5])
    _check(res_t.known, fast_d.known[s_perm][:, ::-1, ::-1])
    _check(res_t.unexplained, fast_d.unexplained[s_perm][:, ::-1, ::-1])
    _check(res_t.loss, fast_d.loss[s_perm][:, ::-1, :][:, :, k_perm])

    # Extreme positive gaps require logs in both runs. Confirm finite
    # behavior and equivalence to the explicitly requested coordinates.
    tiny_gaps = np.array([0., 0., 1.e-150, 0., 0., 1.e-150, 0.])
    tiny_blk, tiny_panel, tiny_f = _synthetic_block(202603, 6, 8, 3, tiny_gaps, depth=4.)
    for m_val in (0., 0.1, 1.):
        p_new = copying(tiny_blk, tiny_panel, tiny_f, m_val, details=True)
        p_ref = _site_by_site_reference(tiny_blk, tiny_panel, tiny_f, m_val, details=True)
        _check(p_new.sample_log_likelihood, p_ref.sample_log_likelihood)
        _check(p_new.draws, p_ref.draws)
        _check(p_new.copies, p_ref.copies)
        _check(p_new.known, p_ref.known)
        _check(p_new.unexplained, p_ref.unexplained)
        _check(p_new.log_odds, p_ref.log_odds)
        if m_val > 0.:
            _check(p_new.loss, p_ref.loss)


@pytest.mark.parametrize("flat,mass", [(True, .03), (False, .03), (False, 0.)])
def test_proposal_counts_are_the_last_pair_but_finalists_fit_all_redraws(flat, mass):
    from dataclasses import replace
    from haploom.local_copy import _endpoint

    # Include one fully unobserved row and a partial final lane vector.
    width = 11
    gaps = np.zeros(width-1) if flat else np.full(width-1, .15)
    data, rows, _ = _synthetic_block(44318, _LANES+1, width, 4, gaps)
    signed = np.tanh(data.log_gl[..., 0]-data.log_gl[..., 2]) * .9
    block = replace(data, heterozygote_skew=signed,
                    persistence=np.broadcast_to(np.r_[0., np.full(width-1, .76)], signed.shape))
    per_sample, end = _endpoint(block, rows, mass)
    score = per_sample.sum()
    complete = copying(block, rows, np.full(4, .25), mass, details=True)
    brief = fit_frequency(block, rows, mass, separation=True)
    full = fit_frequency(block, rows, mass, details=True)
    _check(brief.row_loss, full.loss.sum(axis=0).T)
    _check(brief.bit_odds, full.log_odds.sum(axis=0).T)
    _check(brief.draws, full.draws)
    _check(brief.frequency, full.frequency)
    _check(brief.log_likelihood, full.log_likelihood)
    assert brief.copies is None and brief.loss is None and full.row_loss is None
    _check(score, complete.log_likelihood)
    _check(end, complete.copies[block.observed.any(1), -1, :-1].sum(0))
    if flat:
        _check(end, complete.draws)
    else:
        assert complete.draws.sum() > end.sum() + 1.


def test_squarem_matches_plain_em_on_weak_panel_and_checks_each_accepted_step():
    # Low-depth (1x) block with near-duplicate founders so plain EM converges slowly.
    gaps = np.full(79, 0.002, dtype=float)
    block, panel, _ = _synthetic_block(202604, 40, 80, 6, gaps, depth=1.0, near_dup=True)
    mass = 0.04
    k = len(panel)

    # Plain EM reference run to tight tolerance.
    f_plain = np.full(k, 1. / k)
    plain_steps = 0
    for _ in range(512):
        plain_steps += 1
        r = copying(block, panel, f_plain, mass, details=False)
        upd = r.draws + PSEUDOCOUNT
        upd /= upd.sum()
        if float(np.max(np.abs(upd - f_plain))) <= 1.e-9:
            f_plain = upd
            break
        f_plain = upd
    ref = copying(block, panel, f_plain, mass, details=False)
    ref_obj = ref.log_likelihood + PSEUDOCOUNT * float(np.log(f_plain).sum())

    # Inspect the sequence of fixed-frequency evaluations during the fit.
    trace = []

    def trace_map(worker, starts):
        out = list(map(worker, starts))
        # Preparation now uses the same slots as frequency sweeps.
        if getattr(worker, "func", None) is not _run_slice:
            return out
        prior, scores, draws = worker.args[2:5]
        f_arg = prior[:-1] / (1. - mass)
        q = scores.sum() + PSEUDOCOUNT*np.log(f_arg).sum()
        update = draws.sum(axis=0) + PSEUDOCOUNT
        trace.append((f_arg, q, update/update.sum()))
        return out

    traced_block = LocalBlock(block.log_gl, block.background, block.observed, block.gaps, map_work=trace_map)
    fit = fit_frequency(traced_block, panel, mass, details=False)
    assert fit.converged
    assert fit.iterations < plain_steps
    assert len(trace) == fit.iterations
    # A trial that decreases the penalized objective must be rejected.
    # The next evaluation must use the preceding EM update in that case.
    # Allow roundoff from summing independent scores on a different path.
    incumbent = trace[0]
    for i, trial in enumerate(trace[1:], 1):
        if trial[1] < incumbent[1] - 1.e-9:
            assert i+1 < len(trace)
            _check(trace[i+1][0], incumbent[2])
        else:
            incumbent = trial
    _check(incumbent[0], fit.frequency)
    fit_obj = fit.log_likelihood + PSEUDOCOUNT * float(np.log(fit.frequency).sum())

    # On this particular weak panel, both trajectories approach the same
    # stationary point. Allow ten times the production EM update tolerance.
    np.testing.assert_allclose(fit.frequency, f_plain, rtol=1.e-6, atol=1.e-6)
    assert abs(fit_obj - ref_obj) <= 1.e-6
    start_res = copying(block, panel, np.full(k, 1. / k), mass, details=False)
    start_obj = start_res.log_likelihood + PSEUDOCOUNT * float(np.log(np.full(k, 1. / k)).sum())
    assert fit_obj >= start_obj - 1.e-9

    # The final summary must describe the reported frequency.
    recheck = copying(block, panel, fit.frequency, mass, details=False)
    _check(fit.log_likelihood, recheck.log_likelihood)
    _check(fit.sample_log_likelihood, recheck.sample_log_likelihood)
    _check(fit.draws, recheck.draws)

    # Also verify SQUAREM fixed-point agreement on a plateau block (gaps == 0.0).
    p_gaps = gaps.copy()
    p_gaps[15:65] = 0.0
    p_block = LocalBlock(block.log_gl, block.background, block.observed, p_gaps)
    f_p = np.full(k, 1. / k)
    for _ in range(512):
        rp = copying(p_block, panel, f_p, mass, details=False)
        upd = rp.draws + PSEUDOCOUNT
        upd /= upd.sum()
        if float(np.max(np.abs(upd - f_p))) <= 1.e-9:
            f_p = upd
            break
        f_p = upd
    p_fit = fit_frequency(p_block, panel, mass, details=False)
    assert p_fit.converged
    np.testing.assert_allclose(p_fit.frequency, f_p, rtol=1.e-6, atol=1.e-6)


def test_pretransposed_ordinary_emissions_match_sitewise_log_arithmetic():
    # Two complete vectors and a five-sample tail, including a flat sample.
    n = 2*_LANES + 5
    gaps = np.full(63, 0.005, dtype=float)
    block, panel, f = _synthetic_block(202605, n, 64, 6, gaps, depth=5.)
    mass = 0.06

    # Compare the pretransposed singleton sweep with direct log arithmetic.
    fast = copying(block, panel, f, mass, details=False)
    ref = _site_by_site_reference(block, panel, f, mass, details=False)
    _check(fast.log_likelihood, ref.log_likelihood)
    _check(fast.sample_log_likelihood, ref.sample_log_likelihood)
    _check(fast.draws, ref.draws)

    # Force log arithmetic in the first and last vectors. The middle
    # vector stays in ordinary coordinates. Compare against an
    # all-log pass, then move the partial tail into the first vector.
    gl_mix = block.log_gl.copy()
    bg_mix = block.background.copy()
    observed = block.observed.copy()
    for sample in (2, _LANES+2, n-2):
        observed[sample, 5] = True
        gl_mix[sample, 5] = [0., -np.inf, -4000.]
    # Only the middle vector has background support for the deep call.
    bg_mix[[2, n-2], 5] = [0., 1., 0.]
    mix_blk = LocalBlock(gl_mix, bg_mix, observed, gaps)
    np.testing.assert_array_equal(mix_blk.copying[-1] > 0., [False, True, False])
    fast_m = copying(mix_blk, panel, f, mass, details=True)
    ref_m = _site_by_site_reference(mix_blk, panel, f, mass, details=True)
    _check(fast_m.log_likelihood, ref_m.log_likelihood)
    _check(fast_m.draws, ref_m.draws)
    order = np.arange(n)[::-1]
    reversed_block = LocalBlock(gl_mix[order], bg_mix[order], observed[order], gaps)
    shifted = copying(reversed_block, panel, f, mass, details=True)
    for field in ("sample_log_likelihood", "copies", "log_odds", "loss"):
        _check(getattr(fast_m, field), getattr(ref_m, field))
        _check(getattr(fast_m, field)[order], getattr(shifted, field))
    _check(fast_m.draws, shifted.draws)

    # Check relabelling and reversal on pretransposed singleton likelihoods.
    rng = np.random.default_rng(202606)
    s_perm = rng.permutation(n)
    k_perm = rng.permutation(6)
    inv_blk = LocalBlock(block.log_gl[s_perm][:, ::-1, ::-1], block.background[s_perm][:, ::-1, ::-1],
                         block.observed[s_perm][:, ::-1], gaps[::-1])
    inv_res = copying(inv_blk, 1 - panel[k_perm][:, ::-1], f[k_perm], mass, details=False)
    _check(inv_res.sample_log_likelihood, fast.sample_log_likelihood[s_perm])
    _check(inv_res.draws, fast.draws[k_perm])
    _check(inv_res.log_likelihood, fast.log_likelihood)


def test_fitted_frequency_can_select_a_different_diplotype_mode():
    # Within a plateau, a double heterozygote can be 00/11 or 01/10.
    # Asymmetric single-marker observations distinguish the two modes.
    # This is case 1462 from the independent ordered-pair experiment.
    from haploom.dosages import cohort
    from haploom.local import _mixed

    panel = np.array(list(product((0, 1), repeat=2)), np.int8)
    counts = [1, 1, 0, 9, 2, 51, 2, 3, 1, 0, 0, 0, 9, 4, 2]
    dose = np.repeat(list(product((0, 1, 2, -1), repeat=2))[:-1], counts, axis=0)
    seen = dose >= 0
    alt = 4*dose.clip(0)[..., None]
    p = np.array([.01, .5, .99])
    gl = alt*np.log(p)+(8-alt)*np.log1p(-p)
    gl[~seen] = 0.
    gl -= gl.max(axis=2, keepdims=True)
    _, bg = cohort(gl, seen, leave_one_out=True)
    block = _mixed(LocalBlock(gl, bg, seen, np.zeros(1)), .001)
    mass = .5/len(dose)
    fit = fit_frequency(block, panel, mass)
    # Rescore a feasible point in the opposite basin. Its rounded
    # frequencies and the >1 nat margin are well separated from ties.
    other = copying(block, panel, [.0600, .4702, .4535, .0163], mass)
    assert fit.converged
    assert fit.frequency[0]*fit.frequency[3] > 100*fit.frequency[1]*fit.frequency[2]
    assert (fit.log_likelihood-other.log_likelihood
            + PSEUDOCOUNT*np.log(fit.frequency/other.frequency).sum()) > 1.


@pytest.mark.parametrize("limit", range(1, 7))
def test_frequency_exhaustion_reports_the_returned_point(monkeypatch, limit):
    from haploom import local_copy as model

    block, panel, _ = _synthetic_block(1468, 25, 32, 4, np.zeros(31), depth=1., near_dup=True)
    monkeypatch.setattr(model, "_STEPS", limit)
    for details in (True, False):
        fit = fit_frequency(block, panel, .015, details=details)
        exact = copying(block, panel, fit.frequency, .015, details=details)
        assert fit.iterations <= limit
        _check(fit.draws, exact.draws)
        _check(fit.log_likelihood, exact.log_likelihood)
        weights = exact.draws + PSEUDOCOUNT
        assert fit.converged == (np.max(np.abs(weights/weights.sum()-fit.frequency)) <= model._TOL)


@pytest.mark.parametrize("mass", [0., .015])
@pytest.mark.parametrize("flat", [True, False])
def test_frequency_updates_reuse_only_a_fixed_label_product(monkeypatch, mass, flat):
    from dataclasses import replace
    from haploom import local_copy

    n, length = _LANES+3, 54
    gaps = np.zeros(length-1)
    if not flat:
        gaps[-1] = .0002
    block, panel, _ = _synthetic_block(1281, n, length, 5, gaps, depth=1.2)
    # The first batch keeps a read order, the last has no persistence.
    # A positive gap at the final step still affects the redraw counts.
    rho = np.zeros((n, length))
    rho[:_LANES, 1:] = .87
    rho[:, 12] = 0.
    block = replace(block, persistence=rho, heterozygote_skew=np.full_like(rho, .71))
    fit = fit_frequency(block, panel, mass, separation=True)
    assert fit.iterations > 1
    run = local_copy._run_slice
    touched = []
    passes = []

    def forget(*args):
        passes.append((bool(args[4].size), any(field.size for field in args[5])))
        cache, code = args[-3]  # before the mode mapping and sample offset
        if code.size:
            assert flat
            touched.append(code[args[-1]//_LANES] != 0)
            code[args[-1]//_LANES] = 0
        return run(*args)

    monkeypatch.setattr(local_copy, "_run_slice", forget)
    reference = fit_frequency(block, panel, mass, separation=True)
    assert any(touched) == flat
    assert passes[-1][1]
    # No extra draw tally is needed when materializing a converged
    # fit. On a plateau the endpoint memo keeps the draws separate.
    assert reference.converged
    assert sum(draws for draws, _ in passes) == 2*reference.iterations
    if flat:
        assert not any(draws and details for draws, details in passes)
    assert fit.converged == reference.converged
    for name in ("frequency", "draws", "sample_log_likelihood", "row_loss", "bit_odds"):
        _check(getattr(fit, name), getattr(reference, name))


@pytest.mark.parametrize("n,mass", [(4, 0.), (_LANES+3, .015)])
@pytest.mark.parametrize("limit", [2, 128])
def test_last_frequency_draws_and_details_describe_the_same_iterate(monkeypatch, n, mass, limit):
    from haploom import local_copy

    # The words agree at all observed sites. The named draws thus
    # divide in proportion to the current frequencies. A half count
    # each shrinks the initial offset by approximately 1/(2N+1) per
    # step. The second pass collects details before convergence.
    panel = np.array([[0, 1, 0], [0, 1, 1]], dtype=np.int8)
    gl = np.log(np.tile([[.9, .5, .1], [.1, .5, .9], [1., 1., 1.]], (n, 1, 1)))
    depth = np.tile([2, 2, 0], (n, 1))
    block = LocalBlock(gl, np.full_like(gl, 1/3), depth > 0, np.array([.0002, .0003]), depth=depth)
    change = 2.e-7 * (2*n+1)
    frequency = np.array([.5 + change, .5 - change])
    if mass:
        # The smallest prior is the unnamed copy. Both sample
        # vectors have headroom for ordinary probability arithmetic.
        assert np.all(block.copying[-1] + 8*np.log(mass) > 0.)
    passes = []
    run = local_copy._run_slice

    def record(*args):
        if args[-1] == 0:
            passes.append((bool(args[4].size), bool(args[5][12].size)))
        run(*args)

    monkeypatch.setattr(local_copy, "_run_slice", record)
    monkeypatch.setattr(local_copy, "_STEPS", limit)
    fit = fit_frequency(block, panel, mass, frequency=frequency, separation=True)
    assert passes[1] == (True, True)
    assert fit.converged == (limit > 2)
    exact = copying(block, panel, fit.frequency, mass, separation=True)
    for field in ("draws", "sample_log_likelihood", "row_loss", "retained_depth", "bit_odds"):
        _check(getattr(fit, field), getattr(exact, field))


def test_one_named_word_collects_evidence_at_its_fixed_frequency():
    # Positive map intervals and an unassigned state still leave the
    # conditional frequency of the single named row fixed at one.
    block, panel = _data()
    fit = fit_frequency(block, panel[:1], .15, details=True, separation=True)
    fixed = copying(block, panel[:1], [1.], .15, details=True, separation=True)
    assert fit.iterations == 1 and fit.converged
    for field in ("draws", "sample_log_likelihood", "row_loss", "log_odds", "unknown_probability"):
        _check(getattr(fit, field), getattr(fixed, field))


def test_long_plateau_is_log_only_and_remains_finite_after_reversal():
    length = 620
    gaps = np.full(length - 1, .004)
    gaps[10:610] = 0.
    block, panel, f = _synthetic_block(202601, 20, length, 5, gaps, depth=6.)
    assert (block.copying[-1] < 0.).all()
    a = copying(block, panel, f, .05, details=True)
    reflected = LocalBlock(block.log_gl[:, ::-1], block.background[:, ::-1],
                           block.observed[:, ::-1], gaps[::-1])
    b = copying(reflected, panel[:, ::-1], f, .05, details=True)
    _check(a.sample_log_likelihood, b.sample_log_likelihood)
    _check(a.log_odds, b.log_odds[:, ::-1])
    assert np.isfinite(a.loss).all()


def test_plateau_deletion_preserves_a_tiny_but_nonzero_competing_pair():
    # This is a log-only stress case. The all-REF pair dominates.
    # Deleting its row must
    # retain the very small likelihood of the strongest surviving pair.
    length = 100
    rows = np.array([[0]*length, [1]*length])
    x = np.broadcast_to([0., -14., -60.], (2, length, 3)).copy()
    bg = np.broadcast_to([0., 0., 1.], x.shape)
    gaps = np.zeros(length-1)
    gaps[-3] = .001
    block = LocalBlock(x, bg, np.ones(x.shape[:2], bool), gaps)
    for m in (.05, 0.):
        result = copying(block, rows, [.6, .4], m, details=True)
        reference = _site_by_site_reference(block, rows, [.6, .4], m, details=True)
        assert np.isfinite(result.loss).all()
        assert np.all(result.loss[:, 0, 0] < -1000.)
        _check(result.loss, reference.loss)
        _check(result.copies, reference.copies)

@pytest.mark.parametrize("mass", [.2, 0.])
def test_single_survivor_at_depths_beyond_the_normal_range(mass):
    from haploom.emissions import cell_log_likelihood

    # At balanced depths, either survivor emits the same homozygote
    # likelihood h relative to a heterozygote. Only the absent pair
    # draws from the uniform dosage background.
    depth = np.array([400, 584, 586, 1000, 10000])
    ad = np.repeat(depth[:, None, None]//2, 2, axis=2).astype(np.int32)
    gl = cell_log_likelihood(ad)
    block = LocalBlock(gl, np.full_like(gl, 1/3), np.ones(gl.shape[:2], bool), np.empty(0))
    h = .5 * depth * log(.02*.98/.25)
    heterozygote = .5*(1.-mass**2) + mass**2/3
    expected = h - np.log(heterozygote + (1.-heterozygote)*np.exp(h))
    result = copying(block, [[0], [1]], [.5, .5], mass, details=True)
    _check(result.library_loss[:, 0], expected)
    _check(result.log_likelihood, copying(block, [[0], [1]], [.5, .5], mass).log_likelihood)
