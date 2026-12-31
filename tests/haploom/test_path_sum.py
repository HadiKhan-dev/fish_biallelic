"""Independent diploid histories, cut rescoring and limiting cases."""

from tests.haploom.bit_fixtures import ProbabilityRows
from itertools import product

import numpy as np
import pytest

from haploom.path_sum import analyze, fit_cache, score


def _check(actual, expected):
    # Enumeration and the recurrence sum in different orders. Allow
    # accumulated roundoff well below the probability contrasts tested.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _independent(pair):
    """A scalar log likelihood with a fresh read chosen in each bin."""
    return np.repeat(pair[..., None] - np.log(2.), 2, axis=-1)


def _fixture():
    matrices = (
        [[.83, .24, .18], [.24, .12, .26], [.18, .26, .41]],
        [[.71, .18], [.18, .56]],
        [[.91, .14, .17], [.14, .08, .25], [.17, .25, .22]],
        [[.14, .17, .43], [.17, .74, .35], [.43, .35, .28]],
    )
    packed = np.hstack([np.ravel(x) for x in matrices])
    offsets = np.r_[0, np.cumsum([np.size(x) for x in matrices])]
    aliases = np.array([[0, 1, 2], [0, 0, 1], [0, 1, 2], [1, 0, 2]])
    pair = np.log(np.stack([packed, 1 - packed, np.ones_like(packed)]))
    return pair, offsets, aliases, np.array([.13, .76, .11]), np.array([0., .38, .17])


def _enumerate(pair, offsets, aliases, p, reset, spans):
    """Integrate every ordered label sequence. Condition redraws on endpoints."""
    bins, m = aliases.shape
    paths = np.array(list(product(range(m), repeat=bins)))
    i, j = np.indices((len(paths), len(paths))).reshape(2, -1)
    chance = p[paths[:, 0]]
    count = np.eye(m)[paths[:, 0]]
    for b, r in enumerate(reset, 1):
        old, new = paths[:, b - 1], paths[:, b]
        transition = r * p[new] + (1 - r) * (new == old)
        chance *= transition
        redraw = np.divide(r * p[new], transition, out=np.zeros_like(chance), where=transition > 0)
        count += redraw[:, None] * np.eye(m)[new]
    prior = chance[i] * chance[j]
    labels = aliases[np.arange(bins), paths]
    width = np.sqrt(np.diff(offsets)).astype(int)
    # For each fixed physical pair history sum out a third latent state,
    # the identity of the copy carrying the representative read.
    a, b = labels[i], labels[j]
    kernel = np.exp(np.stack((pair[offsets[:-1] + width*a + b],
                              pair[offsets[:-1] + width*b + a][..., ::-1]), axis=2))
    left = np.empty((bins+1, len(prior), 2))
    right = np.empty_like(left)
    left[0], right[-1] = .5, 1.
    for t in range(bins):
        left[t+1] = np.einsum("ni,nij->nj", left[t], kernel[:, t])
    for t in reversed(range(bins)):
        right[t] = np.einsum("nij,nj->ni", kernel[:, t], right[t+1])
    complete = prior * left[-1].sum(axis=1)
    mass = complete.sum()
    draws = (complete[:, None] * (count[i] + count[j])).sum(axis=0) / mass

    def project(t, weight):
        index = m * paths[i, t] + paths[j, t]
        return np.bincount(index, weights=weight).reshape(m, m)

    posterior = np.empty((bins, m, m))
    for t in range(bins):
        joint = (prior / mass)[:, None] * left[t] * right[t]
        posterior[t] = project(t, joint[:, 0]) + project(t, joint[:, 1]).T
    cavity = np.empty_like(posterior)
    for start, stop in spans:
        outside = prior * left[start].sum(axis=1) * right[stop].mean(axis=1)
        for t in range(start, stop):
            cavity[t] = project(t, outside / outside.sum())
    return np.log(mass), draws, posterior, cavity


@pytest.mark.parametrize("linked", [False, True])
def test_ordered_paths_draws_and_span_cavities(linked):
    pair, offsets, aliases, p, reset = _fixture()
    pair = _independent(pair)
    if linked:
        pair += np.random.default_rng(884).normal(size=pair.shape)
    spans = [(0, 1), (1, 3), (3, 4)]
    messages = analyze(pair, offsets, aliases, p, reset, spans=spans, posterior=True, flanks=True)
    draws = np.zeros_like(p)
    for n, log_e in enumerate(pair):
        value, count, post, cavity = _enumerate(log_e, offsets, aliases, p, reset, spans)
        _check(messages.log_likelihood[n], value)
        _check(messages.posterior[n], post)
        _check(messages.cavity[n], cavity)
        draws += count
    _check(messages.draws, draws)
    _check(messages.log_likelihood, score(pair, offsets, aliases, p, reset))
    _check(np.exp(messages.left).sum(axis=(-1, -2)), 1)
    _check((np.exp(messages.right) * np.outer(p, p)).sum(axis=(-1, -2)), 1)
    if linked:
        assert np.max(abs(messages.posterior - messages.posterior.swapaxes(2, 3))) > .01
    # The target cannot leak through the forward state of a later bin.
    changed = pair.copy()
    changed[:, offsets[1]:offsets[3]] *= 30
    new = analyze(changed, offsets, aliases, p, reset, spans=spans)
    _check(new.cavity[:, 1:3], messages.cavity[:, 1:3])
    assert np.max(np.abs(messages.cavity[:, 1] - messages.cavity[:, 2])) > .01
    assert np.max(np.abs(new.log_likelihood - messages.log_likelihood)) > 1


@pytest.mark.parametrize("deep", [False, True])
def test_fixed_proposals_reuse_only_the_unchanged_exterior(deep):
    pair, offsets, ids, p, reset = _fixture()
    pair = _independent(pair)
    pair[..., 1] -= np.linspace(.1, 1., pair.shape[1])
    if deep:
        pair *= 4500.
        p = np.array([.3, .7, 0.])
        reset[1] = 1.e-120
    base = analyze(pair, offsets, ids, p, reset, swaps=True, flanks=True)
    for start in range(len(ids)):
        for stop in range(start, len(ids)+1):
            proposed = ids.copy()
            proposed[start:stop, :2] = proposed[start:stop, 1::-1]
            args = pair, offsets, proposed, p, reset
            _check(score(*args, reference=(ids[:, :-1], base)), score(*args))
    _check(base.log_likelihood, score(pair, offsets, ids, p, reset))


def test_search_center_works_when_the_strongest_local_pair_is_absent():
    from haploom.path_sum import centered

    pair, offsets, aliases, p, reset = _fixture()
    terms = _independent(pair)
    # Local row 0 at the last bin is absent from this candidate.
    aliases[-1, :-1] = 1
    terms[:, offsets[-2], 0] += 50.
    reset[0] = .01
    basis = centered(terms, offsets, map)
    assert basis is not None
    args = terms, offsets, aliases, p, reset
    expected = analyze(*args, swaps=True, flanks=True)
    actual = analyze(*args, swaps=True, flanks=True, basis=basis)
    for name in ("log_likelihood", "draws", "swaps", "left", "right"):
        _check(getattr(actual, name), getattr(expected, name))
    cache = fit_cache(len(pair), len(aliases), len(p)-1)
    for q in (p, p[[1, 0, 2]]):
        fitted = analyze(terms, offsets, aliases, q, reset, basis=basis, packed=cache)
        ordinary = analyze(terms, offsets, aliases, q, reset)
        _check(fitted.log_likelihood, ordinary.log_likelihood)
        _check(fitted.draws, ordinary.draws)
    reset[0] = 0.  # This joint operator needs the original logs before scaling.
    _check(score(*args, basis=basis), score(*args))
    reset[0] = .01
    # A much larger unused coefficient would exhaust the common scale.
    terms[:, offsets[-2], 0] += 4500.
    mixed = centered(terms, offsets, map)
    assert np.isneginf(mixed[1][:, -1]).all()
    _check(score(*args, basis=mixed), expected.log_likelihood)
    _check(score(*args), expected.log_likelihood)


@pytest.mark.parametrize("plateau", [False, True])
def test_centered_signed_aliases_keep_both_messages_and_all_subintervals(plateau):
    from haploom.path_sum import centered

    raw, offsets, rows, p, reset = _fixture()
    if not plateau:
        reset[0] = .01
    # The order channels and the transposed pair differ. Every bin
    # participates in the direct operator except the last, where an
    # unused local row dominates and requires centering on active names.
    terms = _independent(raw)
    terms += np.random.default_rng(760).normal(size=terms.shape)
    rows[-1, :-1] = 1
    terms[:, offsets[-2], 0] += 2000.
    basis = centered(terms, offsets, map)
    assert np.isfinite(basis[1][:, :-1]).all()
    assert np.isneginf(basis[1][:, -1]).all()
    spans = np.column_stack((np.arange(len(rows)), np.arange(1, len(rows)+1)))
    args = terms, offsets, rows, p, reset
    full = analyze(*args, swaps=True, flanks=True, spans=spans, posterior=True)
    # Reuse the same projected cache across layouts. The direct layout
    # leaves already centered cells out of that cache.
    cache = fit_cache(len(terms), len(rows), len(p)-1)
    for layout in (basis, None, basis):
        fitted = analyze(*args, packed=cache, basis=layout)
        _check(fitted.log_likelihood, full.log_likelihood)
        _check(fitted.draws, full.draws)
    for erased in (None, spans):
        trial = analyze(*args, swaps=True, flanks=True, spans=erased, posterior=True, basis=basis)
        for name in ("log_likelihood", "draws", "left", "right", "posterior", "swaps", "scales"):
            _check(getattr(trial, name), getattr(full, name))
        if erased is not None:
            _check(trial.cavity, full.cavity)
    for start in range(len(rows)):
        for stop in range(start+1, len(rows)+1):
            proposal = rows.copy()
            proposal[start:stop, :2] = rows[start:stop, 1::-1]
            inputs = terms, offsets, proposal, p, reset
            _check(score(*inputs, reference=(rows[:, :-1], trial), basis=basis), score(*inputs))


def _mesh():
    rng = np.random.default_rng(341)
    bins, m = 5, 6
    x = rng.normal(size=(11, bins, m, m))
    symmetric = (x + x.transpose(0, 1, 3, 2)).reshape(len(x), -1)
    rows = np.tile(np.arange(m), (bins, 1))
    rows[2, 2:4] = 0
    p = np.array([.19] * 5 + [.05])
    return symmetric, np.arange(bins + 1) * m*m, rows, p, np.array([0., .2, 1., .03])


@pytest.mark.parametrize("linked", [False, True])
def test_all_cuts_against_full_scores_after_acceptance_and_rejection(linked):
    pair, offsets, rows, p, reset = _mesh()
    pair = _independent(pair)
    if linked:
        pair += np.random.default_rng(759).normal(size=pair.shape)
    bins, m = rows.shape
    baseline = score(pair, offsets, rows, p, reset)
    for cut in range(bins - 1):
        sweep = analyze(pair, offsets, rows, p, reset, swaps=True)
        _check(sweep.log_likelihood, baseline)
        for i, j in zip(*np.triu_indices(m - 1, 1), strict=True):
            proposal = rows.copy()
            proposal[cut + 1:, [i, j]] = rows[cut + 1:, [j, i]]
            value = score(pair, offsets, proposal, p, reset)
            _check(sweep.swaps[cut, i, j], (value - baseline).sum())
        # The other proposals were rejected. Continue on this one.
        rows, baseline = proposal, value
        _check(sweep.swaps[cut], sweep.swaps[cut].T)
        _check(sweep.swaps[cut].diagonal(), 0)
        if cut == 2:  # Perfect reset disconnects both copies.
            _check(sweep.swaps[cut], 0)


def _junction_joint(p, reset, i, j, law):
    """Independent one-copy joint law at the two observed ends."""
    order = np.arange(len(p))
    order[i], order[j] = j, i
    if law == "mid":
        weights = np.sqrt(p)*np.sqrt(p[order])
        weights[:-1] *= p[:-1].sum()/weights[:-1].sum()
        weights[-1] = p[-1]
    else:
        weights = p if law == "left" else p[order]
    joint = weights[:, None]*np.eye(len(p))[order]
    stay = np.sqrt(1.-reset)
    half = stay*np.eye(len(p)) + (1.-stay)*p
    return half.T @ joint @ half


def _dense_junction(terms, rows, p, reset, cut=None, i=0, j=1, law=None):
    # Propagate both copies independently with directed read roles.
    # At the nominated cut divide out the incoming stationary prior.
    # The row totals of this reweighted transition can differ from one.
    state = np.outer(p, p)
    for b, labels in enumerate(rows):
        if b:
            r = reset[b-1]
            t = (1.-r)*np.eye(len(p)) + r*p
            if cut == b-1:
                joint = _junction_joint(p, r, i, j, law)
                t = np.divide(joint, p[:, None], out=np.eye(len(p)), where=p[:, None] > 0.)
            state = t.T @ state @ t
        table = np.exp(terms[:, b][:, labels[:, None], labels])
        state = state*table[..., 0] + (state*table[..., 1]).swapaxes(1, 2)
    return np.log(state.sum(axis=(1, 2)))


def _dense_gain(terms, rows, p, reset, base, cut, i, j):
    # The ordered flanks are densities on the supported labels. An
    # endpoint transport cannot assign mass outside that support.
    laws = ("mid", "left", "right") if (p[i] > 0.) == (p[j] > 0.) else ("mid",)
    return max((_dense_junction(terms, rows, p, reset, cut, i, j, law)-base).sum() for law in laws)


@pytest.mark.parametrize("absent", [False, True])
def test_transport_swaps_against_dense_signed_transitions(absent):
    _, offsets, rows, _, reset = _mesh()
    p = np.array([.09, .16, .19, .26, .25, .05])
    if absent:
        p[0], p[1] = 0., .25
    bins, m = rows.shape
    terms = np.random.default_rng(811).normal(size=(5, bins, m, m, 2))
    message = analyze(terms.reshape(len(terms), -1, 2), offsets, rows, p, reset, swaps=True)
    base = _dense_junction(terms, rows, p, reset)
    _check(message.log_likelihood, base)
    for cut in range(bins-1):
        for i, j in zip(*np.triu_indices(m-1, 1), strict=True):
            _check(message.swaps[cut, i, j], _dense_gain(terms, rows, p, reset, base, cut, i, j))
    # Reversal transposes the role-changing channel.
    reflected = terms[:, ::-1].copy()
    reflected[..., 1] = reflected[..., 1].swapaxes(2, 3)
    reverse = analyze(reflected.reshape(len(terms), -1, 2), offsets, rows[::-1], p, reset[::-1], swaps=True)
    _check(reverse.swaps[::-1], message.swaps)
    _check(message.swaps[reset == 1.], 0.)


def test_long_plateau_retains_every_junction_and_both_roles():
    bins, m = 257, 5
    rows = np.tile(np.arange(m), (bins, 1))
    p = np.array([.06, .21, .42, .23, .08])
    offsets = np.arange(bins+1)*m*m
    reset = np.zeros(bins-1)
    terms = np.random.default_rng(1209).normal(-np.log(2.), .35, (2, bins, m, m, 2))
    result = analyze(terms.reshape(2, -1, 2), offsets, rows, p, reset, swaps=True)
    base = _dense_junction(terms, rows, p, reset)
    _check(result.log_likelihood, base)
    for cut in (0, bins//2, bins-2):
        _check(result.swaps[cut, 0, 2], _dense_gain(terms, rows, p, reset, base, cut, 0, 2))


def test_transport_choice_is_shared_across_opposing_sample_tiles():
    # Two 16-library tiles independently favor opposite transports.
    # With 16 tagged homozygotes of each kind the common law is instead
    # the balanced normalized geometric mean. Each gains one emission nat.
    p = np.array([.8, .2, 0.])
    i = np.repeat([0, 1], 16)
    a = np.arange(len(i))
    left = np.full((len(i), 3, 3), -100.)
    right = left.copy()
    left[a, i, i] = 0.
    right[a, i, i] = -1.
    right[a, 1-i, 1-i] = 0.
    rows = np.tile(np.arange(3), (2, 1))
    expected = len(i) + 2.*np.log(.5/p[i]).sum()
    per_tile = len(i) + 2.*np.maximum(0., np.log(p[1-i]/p[i])).sum()
    assert per_tile > expected + 20.
    for order in (a, a.reshape(2, -1).T.ravel()):
        raw = np.stack((left[order], right[order]), axis=1).reshape(len(i), -1)
        result = analyze(_independent(raw), [0, 9, 18], rows, p, [0.], swaps=True)
        _check(result.swaps[0, 0, 1], expected)


def test_disjoint_and_vanishing_named_overlap():
    # Swapping 0 and 1 leaves only row 2 in common. It carries all
    # normalized mass despite a prior below sqrt(tiny).
    rows = np.tile(np.arange(4), (2, 1))
    x = np.full((2, 4, 4), -4500.)
    x[:, 2, 2] = 0.
    pair = _independent(x.reshape(1, -1))
    p = np.array([1., 0., 1.e-240, 0.])
    result = analyze(pair, [0, 16, 32], rows, p, [0.], swaps=True)
    _check(result.swaps[0, 0, 1], -2*np.log(p[2]))
    p = np.array([.75, 0., 0., .25])
    result = analyze(pair, [0, 16, 32], rows, p, [0.], swaps=True)
    assert np.isneginf(result.swaps[0, 0, 1])
    disconnected = analyze(pair, [0, 16, 32], rows, p, [1.], swaps=True)
    _check(disconnected.swaps, 0.)
    unknown = analyze(pair, [0, 16, 32], rows, [0., 0., 0., 1.], [0.], swaps=True)
    _check(unknown.swaps, 0.)


@pytest.mark.parametrize("unknown", [0., .02])
def test_deep_plateau_and_both_copies_redrawing_at_tiny_rate(unknown):
    p = np.array([.2, .7, .1-unknown, unknown])
    rows = np.tile(np.arange(4), (2, 1))
    offsets = np.array([0, 16, 32])
    x = np.full((2, 4, 4), -4500.)
    x[0, 0, 0] = x[1, 1, 1] = 0
    pair = _independent(x.reshape(1, -1))
    # With minimum mass .02, 1e-17 and 1e-18 straddle the
    # reciprocal guard. Much smaller rates challenge the log calculation.
    for r in (0., 1.e-17, 1.e-18, 1.e-152, 1.e-180):
        reset = np.array([r])
        out = analyze(pair, offsets, rows, p, reset, posterior=True, swaps=True)
        if r:
            # Any path except (0,0) → (1,1) pays at least 4500 nats.
            expected = 2 * (np.log(p[0]) + np.log(r) + np.log(p[1]))
            _check(out.draws, [2, 2, 0, 0])
        else:
            expected = -4500 + np.log(p[0]**2 + p[1]**2)
            _check(out.posterior[0, 0], out.posterior[0, 1])
        _check(out.log_likelihood, expected)
        _check(score(pair, offsets, rows, p, reset), expected)
        fitted = analyze(pair, offsets, rows, p, reset, packed=fit_cache(1, 2, 3))
        _check(fitted.log_likelihood, expected)
        _check(fitted.draws, out.draws)
        peak = max(_junction_joint(p, r, 0, 1, law)[0, 1] for law in ("mid", "left", "right"))
        _check(out.swaps[0, 0, 1], 2 * np.log(peak) - expected)


def test_labels_neutral_data_and_single_bin():
    pair, offsets, rows, p, reset = _mesh()
    pair = _independent(pair)
    out = analyze(pair, offsets, rows, p, reset, swaps=True)
    perm = [2, 3, 0, 1, 4, 5]
    other = analyze(pair[::-1].copy(), offsets, rows[:, perm], p[perm], reset, swaps=True)
    _check(other.log_likelihood[::-1], out.log_likelihood)
    _check(other.draws, out.draws[perm])
    _check(other.swaps, out.swaps[:, perm[:-1]][:, :, perm[:-1]])
    neutral = analyze(np.full_like(pair, -np.log(2.)), offsets, rows, p, reset, swaps=True)
    _check(neutral.log_likelihood, 0)
    _check(neutral.draws, 2 * len(pair) * p * (1 + reset.sum()))
    _check(neutral.swaps, 0)
    one = analyze(pair[:, :offsets[1]].copy(), offsets[:2], rows[:1], p, reset[:0], spans=[[0, 1]], swaps=True)
    _check(one.cavity[0, 0], np.outer(p, p))
    assert one.swaps.shape == (0, 5, 5)
    with pytest.raises(ValueError, match="partition"):
        analyze(pair, offsets, rows, p, reset, spans=[[0, 3], [2, 5]])


@pytest.mark.parametrize("unknown", [.04, 0.])
def test_scaled_and_log_arithmetic_against_dense_transitions(unknown):
    pair, offsets, aliases, p, reset = _mesh()
    p = np.r_[np.full(5, (1 - unknown) / 5), unknown]
    reset[:] = [0, 1.e-170, .2, 1.]
    # The first cut has more than 700 nats of spread on both sides.
    # Later cuts admit ordinary scaled arithmetic even for deep emissions.
    pair[:, :offsets[2]] *= 2000
    result = analyze(_independent(pair), offsets, aliases, p, reset, swaps=True)
    with np.errstate(divide="ignore"):
        lp = np.log(p)
        transition = np.log([(1-r)*np.eye(len(p)) + r*p for r in reset])

    def dense(labels):
        state = lp[:, None] + lp
        for b, index in enumerate(labels):
            if b:
                t = transition[b-1]
                second = np.logaddexp.reduce(state[:, :, :, None] + t[None, None], axis=2)
                state = np.logaddexp.reduce(second[:, :, None, :] + t[None, :, :, None], axis=1)
            state = state + pair[:, offsets[b] + index[:, None]*len(p) + index]
        return np.logaddexp.reduce(state.reshape(len(pair), -1), axis=1)

    baseline = dense(aliases)
    _check(result.log_likelihood, baseline)
    for b in range(len(reset)):
        moved = aliases.copy()
        moved[b+1:, [0, 3]] = aliases[b+1:, [3, 0]]
        _check(result.swaps[b, 0, 3], (dense(moved) - baseline).sum())


def test_read_reach_omissions_against_erasing_individual_intervals():
    pair, offsets, rows, p, reset = _mesh()
    # Repeated right endpoints at the contig end, overlapping intervals,
    # and single-bin windows even after a full reset and a very tiny gap.
    reset[:] = [1., 1e-170, .25, 0.]
    spans = np.column_stack((np.arange(5), np.arange(1, 6)))
    reach = np.arange(len(pair))[:, None] % 5
    guards = np.stack([np.maximum(0, spans[:, 0]-reach), np.minimum(5, spans[:, 1]+reach)], axis=2)
    out = analyze(_independent(pair), offsets, rows, p, reset, spans=spans, guards=guards)
    for b in range(5):
        erased = pair.copy()
        for n, (a, z) in enumerate(guards[:, b]):
            erased[n, offsets[a]:offsets[z]] = 0.
        ref = analyze(_independent(erased), offsets, rows, p, reset, posterior=True)
        _check(out.cavity[:, b], ref.posterior[:, b])
    bad = guards.copy()
    bad[0, 2, 0] = 0
    with pytest.raises(ValueError, match="guards"):
        analyze(_independent(pair), offsets, rows, p, reset, spans=spans, guards=bad)


def test_repeated_fit_keeps_directed_messages_and_uses_only_active_aliases():
    pair, offsets, rows, _, reset = _fixture()
    # An unused local label dominates every channel by 2000
    # nats. Centering on it would erase all active paths. Include one
    # impossible orientation and repeated aliases at the second bin.
    packed = fit_cache(len(pair), len(rows), rows.shape[1]-1)
    bins = len(rows)
    extra = np.full((len(pair), bins, 4, 4, 2), 2000.)
    for b, (a, z) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        width = int(np.sqrt(z-a))
        active = np.r_[np.arange(width-1), 3]
        base = pair[:, a:z].reshape(len(pair), width, width, 1)
        extra[:, b, active[:, None], active] = base + np.cos(np.arange(2*base.size).reshape(*base.shape[:-1], 2))
        rows[b, -1] = 3
    extra[:, 2, 0, 1, 1] = -np.inf
    terms = extra.reshape(len(pair), -1, 2)
    offsets = np.arange(bins+1)*16
    # Each fit starts with the same data and map. Repeated frequencies
    # can cross the ordinary/log bound and must refresh packed units.
    reset[0] = .006
    for masses in ([.33, .62, .05], [.65, .3, .05], [.32, .68, 0.], [.49, .46, .05]):
        p = np.array(masses)
        args = terms, offsets, rows, p, reset
        spans = [(0, 1), (1, 3), (3, 4)]
        ref = [_enumerate(x, offsets, rows, p, reset, spans) for x in terms]
        fitted = analyze(*args, packed=packed)
        full = analyze(*args, spans=spans, swaps=True, posterior=True, flanks=True)
        _check(fitted.log_likelihood, [x[0] for x in ref])
        _check(fitted.draws, np.sum([x[1] for x in ref], axis=0))
        _check(fitted.draws, full.draws)
        _check(full.posterior, [x[2] for x in ref])
        _check(full.cavity, [x[3] for x in ref])
        _check(np.exp(full.left).sum(axis=(-1, -2)), 1.)
        _check((np.exp(full.right)*np.outer(p, p)).sum(axis=(-1, -2)), 1.)


def test_plateau_product_keeps_aliases_and_role_between_dictionaries():
    logs, offsets, rows, p, reset = _fixture()
    reset[:2] = 0.
    # The middle dictionary has a different width and repeated aliases.
    # All directions differ. Cross-bin dependence must survive both seams.
    x = np.arange(logs.size*2).reshape(*logs.shape, 2)
    pair = logs[..., None] + np.sin(.7*x)
    packed = fit_cache(len(pair), len(rows), len(p)-1)
    args = pair, offsets, rows, p, reset
    spans = [(0, 1), (1, 3), (3, 4)]
    ref = [_enumerate(t, offsets, rows, p, reset, spans) for t in pair]
    _check(score(*args), [v[0] for v in ref])
    for full in (False, True, False):
        state = analyze(*args, packed=packed, posterior=full, flanks=full, swaps=full,
                        spans=spans if full else None)
        _check(state.log_likelihood, [v[0] for v in ref])
        _check(state.draws, np.sum([v[1] for v in ref], axis=0))
        if full:
            _check(state.posterior, [v[2] for v in ref])
            _check(state.cavity, [v[3] for v in ref])


def test_consecutive_plateau_edges_with_impossible_exchange():
    logs, offsets, rows, p, reset = _fixture()
    reset[:] = 0.
    # A diagonal transfer still has both role sums positive. Central
    # bins occur in both directions of the zero-distance run.
    terms = np.stack((logs, np.full_like(logs, -np.inf)), axis=2)
    cache = fit_cache(len(logs), len(rows), len(p)-1)
    full = analyze(terms, offsets, rows, p, reset, packed=cache, posterior=True)
    assert cache.linear
    for n, x in enumerate(terms):
        value, _, post, _ = _enumerate(x, offsets, rows, p, reset, [(0, len(rows))])
        _check(full.log_likelihood[n], value)
        _check(full.posterior[n], post)


@pytest.mark.parametrize("share, rho", [(.8, 20/21), (.5, 2/3), (0., 0.)])
def test_read_role_crosses_missing_bin_on_a_plateau(share, rho):
    from types import SimpleNamespace
    from haploom.path_data import block_scores, prepare_data

    # One observation at each end of a gap. A homozygote contributes
    # g². A heterozygote picks up 1+rho*s² when both observations favor
    # the same copy. Marginalizing the read separately in every bin loses it.
    q = np.broadcast_to([.25, .5, .25], (1, 3, 3))
    gl = np.broadcast_to([.95, .50, .05], q.shape)
    seen = np.array([[True, False, True]])
    # Conditional on depth one at each end, shared and distinct molecules
    # have relative Poisson weights share and (1-share)². No tag in the
    # middle supplies a new observation or breaks that physical edge.
    sharing = SimpleNamespace(upper_bp=np.array([10]), weights=np.array([[share]]),
                              reach_bp=np.array([10]))
    data = prepare_data(np.log(gl), q, seen, [1, 5, 10], depth=seen.astype(np.int64),
                        sharing=sharing, heterozygote_skew=np.full(seen.shape, .9), outlier=0.)
    alleles = np.tile([[0.], [1.]], (1, 3))
    release = ProbabilityRows(alt_probability=alleles, row_orientation=np.ones_like(alleles),
                              orientation_groups=alleles.astype(np.int64), failure_probability=np.zeros(3))
    p = np.array([.5, .5, 0.])
    expected = (.25*(.95**2 + .05**2) + .5*.5**2*(1 + rho*.9**2)) / .5**2
    for cuts in ([0, 3], [0, 1, 2, 3]):
        bins = len(cuts)-1
        pair = block_scores(data, release, np.arange(3), cuts).reshape(1, -1, 2)
        rows = np.tile(np.arange(3), (bins, 1))
        answer = analyze(pair, np.arange(bins+1)*9, rows, p, np.zeros(bins-1))
        _check(answer.log_likelihood, np.log(expected))


def test_compressing_a_plateau_preserves_guarded_cavities():
    pair, offsets, rows, p, reset = _mesh()
    spans = np.array([[0, 2], [2, 3], [3, 5]])
    guards = np.tile([[0, 3], [0, 5], [2, 5]], (len(pair), 1, 1))
    direct = analyze(_independent(pair), offsets, rows, p, reset, spans=spans, guards=guards)
    # Bins 0 and 1 name the same rows and no redraw can occur between them.
    packed = pair[:, offsets[1]:].copy()
    packed[:, :offsets[1]] += pair[:, :offsets[1]]
    compressed = analyze(_independent(packed), offsets[:-1], rows[1:], p, reset[1:],
                         spans=np.maximum(spans-1, 0), guards=np.maximum(guards-1, 0))
    _check(compressed.log_likelihood, direct.log_likelihood)
    _check(compressed.draws, direct.draws)
    _check(compressed.cavity, direct.cavity[:, 1:])
    _check(direct.cavity[:, 0], direct.cavity[:, 1])
