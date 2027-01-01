"""Ancestry checks from ordered source copies and hidden read mechanisms."""

from itertools import combinations_with_replacement, product

import numpy as np
import pytest

from haploom.family_model import FamilyModel, one_source
from haploom.family_sources import _laws, fit_sources


def close(actual, expected):
    # Above reduction drift in log evidence, far below meaningful genotype or support changes.
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)


def hidden_panel():
    rng = np.random.default_rng(32691)
    n, m = 48, 150
    kind = np.repeat([0, 1, 2], n//3)
    a = rng.choice([.04, .96], m)
    b = 1.-a
    first = np.where(kind[:, None] == 2, b, a)
    second = np.where(kind[:, None] == 0, a, b)
    dosage = rng.binomial(1, first) + rng.binomial(1, second)
    reads = rng.poisson(5., (n, m))
    alt = rng.binomial(reads, .01 + .49*dosage)
    rates = np.array([.01, .5, .99])
    raw = alt[..., None]*np.log(rates) + (reads-alt)[..., None]*np.log1p(-rates)
    raw -= raw.max(axis=2, keepdims=True)
    return raw, a, kind


def test_blind_fit_order_and_selected_allele_exchange():
    raw, source, kind = hidden_panel()
    n, m = raw.shape[:2]
    pooled = np.full(m, .5)
    intervals = np.full(m, .01)
    intervals[[0, m//2]] = np.inf
    unit = [(0, m//2), (m//2, m)]
    sizes = []

    def ordered(fn, jobs, *, scratch):
        sizes.append(scratch)
        return map(fn, jobs)

    fit = fit_sources(raw, pooled, intervals, unit, populations=2, map_jobs=ordered)
    assert min(sizes) > 0 and fit.differentiation > .75
    assert len(fit.start_logliks) >= 2
    assert fit.excess_mismatch > fit.within_mismatch
    assert fit.refinement_iterations > 0
    close(fit.shares, fit.local.mean(axis=1))
    close(fit.stationary.sum(axis=1), 1.)
    reference = fit.frequencies[:, 0]
    reverse = np.mean(abs(reference - source)) > .5
    assert np.mean(abs(fit.frequencies[:, int(reverse)] - source)) < .1
    called = np.argmax(fit.shares, axis=1)
    np.testing.assert_array_equal(2-called if reverse else called, kind)
    shuffled = np.random.default_rng(3214).permutation(n)
    swap = np.arange(m) % 3 == 0
    transformed = raw[shuffled]
    transformed[:, swap] = transformed[:, swap, ::-1]
    other = fit_sources(transformed, pooled, intervals, unit, populations=2)
    unflip = np.where(swap[:, None], 1.-other.frequencies, other.frequencies)
    order = slice(None) if np.mean(abs(unflip[:, 0]-reference)) < .5 else slice(None, None, -1)
    close(unflip[:, order], fit.frequencies)
    close(other.local[:, :, order], fit.local[shuffled])
    close(other.shares[:, order], fit.shares[shuffled])
    close(other.laws.composition[:, :, order, order], fit.laws.composition[shuffled])
    original = FamilyModel(fit.laws, unit)
    changed = FamilyModel(other.laws, unit)
    close(original.score(shuffled[1], shuffled[4], slots=(shuffled[2], -1)),
          changed.score(1, 4, slots=(2, -1)))


def path_oracle(gl, freq, intervals):
    """Exhaustively sum two ordered binary paths and six equally likely classes."""
    m = len(freq)
    paths = np.array(list(product((0, 1), repeat=2*m))).reshape(-1, m, 2)
    state = paths.sum(axis=2)
    marginal = np.zeros(len(paths))
    profile = np.zeros((5, 5))
    a, b = freq[np.arange(m), paths[:, :, 0]], freq[np.arange(m), paths[:, :, 1]]
    data = (gl[:, 0]*(1-a)*(1-b) + gl[:, 1]*(a*(1-b)+b*(1-a)) + gl[:, 2]*a*b).prod(axis=1)
    for left, right in combinations_with_replacement(range(5), 2):
        q = np.array([left, right])/4
        fresh = np.where(paths == 1, q, 1-q)
        keep = np.exp(-2*intervals[None, :, None])
        same = (paths == np.roll(paths, 1, axis=1))
        probability = ((1-keep)*fresh + keep*same).prod(axis=(1, 2))
        evidence = probability*data
        profile[left, right] = profile[right, left] = evidence.sum()
        if left % 2 == right % 2 == 0:
            marginal += evidence/6
    joint = np.einsum("pms,p->ms", np.eye(3)[state], marginal)
    return joint/marginal.sum(), np.log(profile/marginal.sum())


def fixture():
    gl = np.array([[1., .6, .04], [.2, 1., .2], [.04, .5, 1.], [.8, 1., .15]])
    f = np.array([[.17, .7], [.88, .25], [.45, .23], [.12, .98]])
    gaps = np.array([np.inf, 0., .19, np.inf])
    return gl, f, gaps


def test_full_and_support_composition_against_exact_paths():
    gl, f, gaps = fixture()
    spans = np.array([[0, 2], [2, 4]])
    laws, _ = _laws(np.log(gl[None]), f.mean(axis=1), f, gaps, spans, None)
    local, ll = path_oracle(gl, f, gaps)
    close(np.exp(laws.sampled[0]), local)
    close(local[1], local[0])
    close(laws.composition[0, 0], ll)
    # A support unit restarts at its own boundary, including within a contig.
    for k, (lo, hi) in enumerate(spans, 1):
        _, expected = path_oracle(gl[lo:hi], f[lo:hi], np.r_[np.inf, gaps[lo+1:hi]])
        close(laws.composition[0, k], expected)
    swapped, _ = _laws(np.log(gl[None]), f.mean(axis=1), f[:, ::-1].copy(), gaps, spans, None)
    close(swapped.composition[:, :, ::-1, ::-1], laws.composition)
    close(swapped.sampled[:, :, ::-1], laws.sampled)
    close(FamilyModel(laws, spans).score(0), FamilyModel(swapped, spans).score(0))


def test_message_excludes_focal_read_and_uncertain_slot_alleles():
    gl, f, gaps = fixture()
    p = f.mean(axis=1)
    empty = np.empty((0, 2), dtype=np.int64)
    observed = np.log(gl[None])
    laws, _ = _laws(observed, p, f, gaps, empty, None)
    child, sampled = laws.expand(observed, laws.sampled, laws.config, 0, len(f), np.array([0]), np.array([0]))
    close(np.exp(sampled).sum(axis=-1), 1.)
    close(np.exp(laws.latent).sum(axis=-1), 1.)
    # Haplotypes coded by (source, ALT), sorted in each parental pair.
    homologues = list(product((0, 1), repeat=2))
    parents = list(combinations_with_replacement(homologues, 2))
    # A heterozygous hybrid's two possible allele orders have unequal
    # probability. Its focal dosage likelihood cancels in the odds.
    h = parents.index(((0, 0), (1, 1)))
    k = parents.index(((0, 1), (1, 0)))
    close(np.exp(sampled[0, :, h]-sampled[0, :, k]),
          (1-f[:, 0])*f[:, 1]/(f[:, 0]*(1-f[:, 1])))
    j = 1
    held = gl.copy()
    held[j] = 1.
    messages = path_oracle(held, f, gaps)[0][j]
    base = path_oracle(np.ones_like(gl), f, gaps)[0][j]
    def fresh(a, b):
        return gl[j, 0]*(1-a)*(1-b) + gl[j, 1]*(a*(1-b)+b*(1-a)) + gl[j, 2]*a*b
    fresh_state = np.array([fresh(f[j, s], f[j, t]) for s, t in ((0,0), (0,1), (1,1))])
    # Form posterior independently by appending the held-out read.
    posterior = messages * fresh_state
    posterior /= posterior.sum()
    common = min(posterior / base)
    expected = []
    for first, second in combinations_with_replacement(parents, 2):
        ratio = 0.
        for state, mass in enumerate(posterior - common*base):
            allowed = [gl[j, x+y] for (s, x), (t, y) in product(first, second) if s+t == state]
            if allowed:
                mass += common*len(allowed)/4
                ratio += mass * np.mean(allowed)/fresh_state[state]
            else:
                ratio += mass
        expected.append(fresh(p[j], p[j]) * ratio)
    close(np.exp(child[0, j]), expected)


def test_neutrality_of_fixed_difference_and_missing_read():
    gl, f, gaps = fixture()
    f[:] = [0., 1.]
    gl[1] = 1.
    raw, pooled = np.log(gl[None]), f.mean(axis=1)
    laws, _ = _laws(raw, pooled, f, gaps, np.empty((0, 2), np.int64), None)
    terms, _ = laws.expand(raw, laws.sampled, laws.config, 0, len(f), np.array([0]), np.array([0]))
    # Every parental pair with nonzero probability has only ancestry
    # information. Identical values remain after centering on pooled GL.
    possible = np.isfinite(laws.latent).any(axis=(0, 1))
    pairs = np.logical_and.outer(possible, possible)[np.triu_indices(len(possible))]
    baseline = gl @ np.array([.25, .5, .25])
    close(np.exp(terms[0][:, pairs])/baseline[:, None], 1.)
    close(terms[0, 1], 0.)


def test_one_source_reduction_includes_slots_half_links_and_rate_law():
    rng = np.random.default_rng(574)
    raw = -rng.exponential(1., (6, 9, 3))
    raw -= raw.max(axis=2, keepdims=True)
    p = rng.uniform(.05, .95, raw.shape[1])
    intervals = np.r_[np.inf, np.full(8, .12)]
    empty = np.empty((0, 2), np.int64)
    pooled = fit_sources(raw, p, intervals, empty)
    standard = FamilyModel(one_source(raw, p))
    laws, _ = _laws(raw, p, np.stack((p, p), axis=1), intervals, empty, None)
    linked = FamilyModel(laws)
    for slots in ((-1, -1), (2, -1), (2, 3)):
        answer = standard.score(0, 1, slots=slots)
        close(FamilyModel(pooled.laws).score(0, 1, slots=slots), answer)
        close(linked.score(0, 1, slots=slots), answer)
        close(linked.slot_law(0, slots, 1, 4), standard.slot_law(0, slots, 1, 4))
    close(linked.half(0, 1), standard.half(0, 1))


def test_unsupported_data_cannot_select_a_parent_or_a_source():
    raw = np.zeros((4, 8, 3))
    f = fit_sources(raw, np.full(8, .5), np.r_[np.inf, np.zeros(7)], (), populations=2)
    assert len(f.warnings) >= 2
    close(f.frequencies, .5)
    close(f.laws.composition, 0.)
    model = FamilyModel(f.laws)
    close(model.score(0, slots=(1, 2)), 0.)
    close(model.class_probabilities(0), 1./36)


@pytest.mark.parametrize("bad", [0, 3, True])
def test_source_count_is_supplied_not_inferred(bad):
    with pytest.raises(ValueError, match="source populations"):
        fit_sources(np.zeros((1, 1, 3)), [.5], [np.inf], (), populations=bad)


def test_empty_selected_axis_and_empty_support_remain_uninformative():
    fit = fit_sources(np.zeros((5, 0, 3)), [], [], [], populations=2)
    assert fit.frequencies.shape == (0, 2)
    assert fit.local.shape == (5, 0, 3)
    assert fit.iterations == 0 and fit.start_logliks == ()
    assert any("No selected sites" in text for text in fit.warnings)
    close(fit.shares.sum(axis=1), 1.)
    close(fit.laws.composition, 0.)
    close(FamilyModel(fit.laws).score(0, 1), 0.)


def test_uncertain_sampled_class_enters_as_a_conditional_distribution():
    # At a deterministic difference the child's GL is also the emission
    # on its received sources. Compare two sampled relatives while each
    # already contributes once to its own family.
    gl = np.array([[.03, .18, 1.], [1., .45, .2], [.08, 1., .12], [1., 1., 1.]])
    empty = np.empty((0, 2), np.int64)
    laws, _ = _laws(np.log(gl[:, None]), [.5], np.array([[0., 1.]]), np.array([np.inf]), empty, None)
    model = FamilyModel(laws)
    classes = list(combinations_with_replacement((0., .5, 1.), 2))
    def likelihood(row, a, b):
        return row[0]*(1-a)*(1-b) + row[1]*(a*(1-b)+b*(1-a)) + row[2]*a*b
    # Integrate one parent's unknown class once for all its child's reads.
    mate = np.array([sum(c)/2 for c in classes])
    predictive = np.array([likelihood(gl[0], t, mate).mean() for t in mate])
    post = np.array([[likelihood(row, *c) for c in classes] for row in gl[1:3]])
    means = (post @ predictive)/post.sum(axis=1)
    named = model.score(0, slots=[(1, -1), (2, -1)])
    close(named[0]-named[1], np.log(means[0]/means[1]))
    close(model.score(0, slots=(3, -1)), model.score(0))


def test_very_deep_focal_observation_never_underflows():
    raw = np.zeros((3, 4, 3))
    raw[0] = [-3000., -2000., 0.]
    raw[1:] = [0., -2000., -3000.]
    fit = fit_sources(raw, [.5]*4, [np.inf, 0., 0., .1], (), populations=2)
    close(fit.local.sum(axis=2), 1.)
    close(np.exp(fit.laws.latent).sum(axis=2), 1.)
    assert np.isfinite(FamilyModel(fit.laws).score(0, slots=(1, 2)))


def test_unreachable_parental_state_cannot_amplify_a_shared_rare_allele():
    # Two strong B tracts. AA parents both homozygous ALT would predict
    # the focal reads but can only generate ancestry with vanishing support.
    n, m = 2, 12
    gl = np.tile([.0001, .0001, 1.], (n, m, 1))
    raw, p = np.log(gl), np.full(m, .5)
    f = np.tile([.005, .995], (m, 1))
    laws, _ = _laws(raw, p, f, np.r_[np.inf, np.zeros(m-1)], np.empty((0,2), np.int64), None)
    terms, _ = laws.expand(raw, laws.sampled, laws.config, 0, m, np.arange(n), np.arange(n))
    parents = list(combinations_with_replacement(range(4), 2))
    pairs = list(combinations_with_replacement(parents, 2))
    ratio = np.exp(terms) / (gl @ np.array([.25, .5, .25]))[..., None]
    close(ratio[..., pairs.index(((1,1), (1,1)))], 1.)
    assert np.all(ratio[..., pairs.index(((3,3), (3,3)))] > 1.005)
    # A shared tract can support similar parental classes. It must not
    # supply hundreds of nats by repeatedly rewarding unsupported AA.
    model = FamilyModel(laws)
    assert model.score(0, 1) - model.score(0) - model.score(1) < 4.


def test_state_averaging_and_transmission_beyond_exponential_range():
    raw = np.array([[[-3200., -1650., 0.]]])
    f = np.array([[.5,.5]])
    laws, _ = _laws(raw, f[:, 0], f, np.array([np.inf]), np.empty((0, 2), int), None)
    terms, _ = laws.expand(raw, laws.sampled, laws.config, 0, 1, np.array([0]), np.empty(0, int))
    # Two AB parents, both with REF on each homologue, can supply every
    # ancestry. Invariant support implies the original dosage-zero log GL.
    ab = list(combinations_with_replacement(range(4), 2)).index((0,2))
    k = list(combinations_with_replacement(range(10), 2)).index((ab, ab))
    close(terms[0, 0, k], -3200.)


def test_weak_contrast_warns_without_switching_models():
    raw = np.tile([-3., 0., -3.], (8, 15, 1))
    fit = fit_sources(raw, [.5]*15, [np.inf]+[.01]*14, (), populations=2)
    assert any("Weak separation" in msg for msg in fit.warnings)
    assert fit.laws.latent.shape == (6, 15, 10)
    assert fit.excess_mismatch <= fit.within_mismatch


def test_family_evidence_neutralizes_roundoff_but_keeps_weak_heterozygote_support():
    from types import SimpleNamespace

    from haploom.family_sources import _contrast, frequency_weight
    from haploom.relatedness import _evidence

    # Two sites strongly favour ALT in all but the last cell. The first
    # sample at site zero has equal homozygote support in both controls.
    logs = np.log(np.tile([.25, .25, 1.], (3, 3, 1)))
    logs[2, 2] = np.log([.8, .8, 1.])
    axis = np.arange(3)
    fit = SimpleNamespace(samples=("a", "b", "c"), contig="x", kept=axis, sharing=None, precision=None,
                          positions_bp=axis+1, observed_samples=np.full(3, 3),
                          frequencies=np.tile([.25, .5, .25], (3, 1)),
                          intervals_morgans=np.zeros(2), fallback_bp=np.zeros(2, np.int64))

    def tiles(_, indices, project):
        for at in (indices[:1], indices[1:]):
            yield project(SimpleNamespace(original=at, log_likelihoods=logs[:, at], background=[.25,.5,.25]))

    # At the flat boundary the normalized pair correlations are 1 and
    # the following two cosines, computed over shared coordinates only.
    t = (1/17) / (3/7)
    cosines = [1., (1+t)/np.sqrt(2*(1+t*t)), (2+t)/np.sqrt(3*(2+t*t))]
    expected = np.median(cosines) / np.mean(cosines)
    for gap, exposed in ((0., False), (4*np.finfo(float).eps, False), (1.e-11, True)):
        logs[0, 0] = [-gap, 0., -gap]
        _, _, _, raw, _ = _evidence(iter([fit]), tiles, 5., 0., 0.)
        assert bool(_contrast(raw)[1][0, 0]) is exposed
        model = FamilyModel(one_source(raw, [.5]*3), [(0, 1)])
        np.testing.assert_array_equal(model._slot_ids([0, 1, 2], 1), [0 if exposed else -1, 1, 2])
        if not exposed:
            # The canonical missing-cell representation is exactly zero.
            assert not raw[0, 0].any()
            close(frequency_weight(raw), expected)
        else:
            close(frequency_weight(raw), 1.)
