"""Exact checks of conditional family evidence, independent of the search."""

from itertools import product

import numpy as np
import pytest

from haploom.family_model import FamilyModel, _compact, one_source


def close(actual, expected):
    # Above reassociation noise in sums of log evidence, far below a support decision.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def test_sparse_tile_uses_requested_ids_only(monkeypatch):
    # Noncontiguous columns, repeated IDs, named parents and absent slots.
    # A large sparse roster must not be materialized for every tile.
    storage = np.array([[7, -1, 21], [7, 200001, 14], [7, 21, -1]])
    original = np.full

    def bounded(size, *args, **kwargs):
        assert np.prod(size) <= storage.size
        return original(size, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(np, "full", bounded)
        ids = _compact(storage[:, 1:], 200002, start=6)
    np.testing.assert_array_equal(ids, [14, 21, 200001])
    np.testing.assert_array_equal(storage, [[7, -1, 7], [7, 8, 6], [7, 7, -1]])
    assert not len(_compact(storage[:0], 10))
    with pytest.raises(IndexError):
        _compact(storage, 8)


def panel():
    rng = np.random.default_rng(910)
    gl = -rng.exponential(2., (7, 5, 3))
    gl -= gl.max(axis=2, keepdims=True)
    gl[2, 1] = gl[5] = gl[:, 4] = 0.
    return gl, np.array([.24, .8, .55, .71, .3])


def ordered_likelihood(gl, p, groups, slots):
    """Sum ordered founder haplotypes. Each child draws two copy indices.

    The observed parents' read marginal divides the complete joint. For
    a second sibship the first parent is the only one drawn just once.
    """
    homologues = np.array(list(product((0, 1), repeat=2*len(slots))))
    mass = np.prod(np.where(homologues[:, :, None], p, 1-p), axis=1)
    for i, s in enumerate(slots):
        if s >= 0:
            mass *= np.exp(gl[s].T[homologues[:, 2*i:2*i+2].sum(axis=1)])
    baseline = mass.sum(axis=0)
    for f, children in enumerate(groups):
        for child in children:
            copies = [homologues[:, a] + homologues[:, 2*(f+1)+b] for a, b in product(range(2), repeat=2)]
            mass *= np.exp(gl[child].T[copies]).mean(axis=0)
    return np.log(mass.sum(axis=0)/baseline).sum()


@pytest.mark.parametrize("slots", [(-1, -1), (3, -1), (-1, 3), (3, 4), (4, 3), (5, 4)])
def test_exact_joint_conditioning_and_support(slots):
    gl, p = panel()
    model = FamilyModel(one_source(gl, p), ((0, 2), (2, 5)))
    n = model.samples
    model.set_family(0, (0, 1))
    for unit, (lo, hi) in enumerate(model.ranges):
        expected = ordered_likelihood(gl[:, lo:hi], p[lo:hi], ((0, 1, 2),), slots)
        close(model.score(n, 2, slots=slots, unit=unit), expected)
        close(model.score(n, 2, slots=slots[::-1], unit=unit), expected)
    model.set_family(0, (0, 1, 2))
    before = model.score(n, slots=slots)
    close(before, ordered_likelihood(gl, p, ((0, 1, 2),), slots))
    # A declined removal or rejected reassignment leaves the old score intact.
    close(model.score(n, 2, -1, slots), ordered_likelihood(gl, p, ((0, 1),), slots))
    close(model.score(n, slots=slots), before)
    model.set_family(0, (0, 1))
    close(model.score(n, slots=slots), ordered_likelihood(gl, p, ((0, 1),), slots))
    model.set_family(0, ())
    close(model.score(n, slots=slots), 0.)


@pytest.mark.parametrize("depth", [7., 2000.])
def test_joint_scaling_survives_cancelled_child_evidence(depth):
    # Removing an extremely confident singleton can underflow every
    # separately scaled product. The unsimplified joint answer is neutral.
    gl = np.array([[[0., -depth, -2*depth]], [[-4., 0., -4.]], [[-2., -1., 0.]]])
    p = np.array([.44])
    model = FamilyModel(one_source(gl, p))
    model.set_family(0, [0])
    slots = (2, -1)
    actual = model.score([3, 3, 3], [0, 1, -1], [-1, 1, 0], slots)
    close(actual, [0., ordered_likelihood(gl, p, ((0, 1),), slots),
                   ordered_likelihood(gl, p, ((0,),), slots)])


def test_full_and_half_alternatives_and_no_information():
    gl, p = panel()
    model = FamilyModel(one_source(gl, p))
    n = model.samples
    model.set_family(0, (0, 1))
    model.set_family(1, (2, 3))
    close(model.half(n, n+1), ordered_likelihood(gl, p, ((0, 1), (2, 3)), (-1, -1, -1)))
    close(model.half(n, n+1, shared=4), ordered_likelihood(gl, p, ((0, 1), (2, 3)), (4, -1, -1)))
    close(model.half(n, n+1, shared=5), model.half(n, n+1))
    close(model.half(n, 5), model.score(n))
    close(model.score(n, slots=(5, -1)), model.score(n))
    close(model.score(n, 5), model.score(n))
    merged = model.score(n, n+1)
    close(merged, ordered_likelihood(gl, p, ((0, 1, 2, 3),), (-1, -1)))
    model.set_family(0, (0, 1, 2, 3))
    model.set_family(1, ())
    close(model.score(n), merged)


def test_singleton_role_reversal_and_vector_queries():
    gl, p = panel()
    model = FamilyModel(one_source(gl, p))
    i, j = np.array([0, 3, 1]), np.array([4, 2, 0])
    forward = model.score(i, slots=np.column_stack([j, [-1]*3])) + model.score(j)
    reverse = model.score(j, slots=np.column_stack([i, [-1]*3])) + model.score(i)
    close(forward, reverse)
    close(model.half(i, j), model.half(j, i))
    close(model.score(i, j), model.score(j, i))
    assert model.score(np.empty(0, np.int64)).shape == (0,)


def test_tail_and_relabeling():
    gl, p = panel()
    gl[:2, 0] = [-1200., -600., 0.]
    gl[2:4, 0] = [0., -2800., -5600.]
    model = FamilyModel(one_source(gl, p))
    model.set_family(0, [0, 1])
    value = model.score(model.samples, slots=(2, 3))
    assert np.isfinite(value) and value < -2000
    # The original fit retains a view of its evidence.
    gl = gl.copy()
    gl[:, 0] = gl[:, 0, ::-1]
    p[0] = 1-p[0]
    shuffled = np.array([3, 4, 1, 6, 2, 5, 0])
    permuted = FamilyModel(one_source(gl[shuffled], p))
    close(permuted.score(6, 2, slots=(0, 4)), value)
    close(permuted.half(6, 2), model.half(0, 1))
    fixed = FamilyModel(one_source(gl[:, :1], [1.]))
    close(fixed.score(0, 1), -2400.)


def test_extreme_likelihood_ratio_for_homozygous_children():
    raw = np.full((3, 1, 3), -1000.)
    raw[[0, 1, 2], 0, [0, 0, 2]] = 0.
    model = FamilyModel(one_source(raw, [.5]))
    independent = model.score(0) + model.score([1, 2])
    close(np.exp(model.score(0, [1, 2])-independent), [9/4, 1/4])
    close(np.exp(model.half(0, [1, 2])-independent), [3/2, 1/2])


def source_panel():
    """Two-source laws at known, non-degenerate supplied frequencies."""
    from haploom.family_sources import _laws

    gl, p = panel()
    gl[6, 2:] = 0.
    source = np.column_stack([np.full(len(p), .04), np.full(len(p), .92)])
    units = np.array([[0, 2], [2, 5]], np.int64)
    laws, _ = _laws(gl, p, source, np.array([np.inf, .1, np.inf, 0., .4]), units, None)
    return FamilyModel(laws, units)


def by_class(model, members, parents, *, others=(), unit=0):
    """Explicit states over the same child and type likelihoods, in linear space."""
    lo, hi = model.ranges[unit]
    laws = model.laws
    people = np.arange(model.samples)
    child, slots = laws.expand(laws.child, laws.sampled, laws.config, lo, hi, people, people)

    def evidence(group):
        selected = list(group)
        n = slots.shape[-1]
        local = np.empty((hi-lo, n, n))
        i, j = np.triu_indices(n)
        local[:, i, j] = local[:, j, i] = np.prod(np.exp(child[selected]), axis=0)
        type_pair = np.prod(np.exp(laws.composition[selected, unit]), axis=0)
        return local, type_pair

    configs = [np.exp(laws.latent[:, lo:hi] if s == -1 else slots[s:s+1]) for s in parents]
    transmitted = [laws.latent_type if s == -1 else np.exp(laws.log_sampled_type[s:s+1]) for s in parents]
    local, types = evidence(members)
    if others:
        more, linked = evidence(others)
        probability = np.einsum("ami,bmj,cmk,mij,mik->abcm", *configs, local, more)
        block = np.einsum("ai,bj,ck,ij,ik->abc", *transmitted, types, linked)
    else:
        probability = np.einsum("ami,bmj,mij->abm", *configs, local)
        block = np.einsum("ai,bj,ij->ab", *transmitted, types)
    return probability.prod(axis=-1) * block


def test_class_and_type_uncertainty():
    model = source_panel()
    n = model.samples
    model.set_family(0, [0, 1])
    model.set_family(1, [2, 3])
    for pair in ((-1, -1), (3, -1), (4, 3)):
        for unit in range(3):
            mass = by_class(model, (0, 1), pair, unit=unit)
            close(model.score(n, slots=pair, unit=unit), np.log(mass.mean()))
            if not unit:
                close(model.class_probabilities(n, pair), mass/mass.sum())
    for shared in (-1, 4):
        mass = by_class(model, (0, 1), (shared, -1, -1), others=(2, 3))
        close(model.half(n, n+1, shared=shared), np.log(mass.mean()))
    # Contributions must be removed from both site and block evidence.
    close(model.score(n, 1, -1, (1, 4)), model.score(0, slots=(1, 4)))
    close(model.score(n, 2), np.log(by_class(model, (0, 1, 2), (-1, -1)).mean()))
    close(model.score(n, slots=(5, 4)), model.score(n, slots=(-1, 4)))
    close(model.score(n, slots=(6, 4), unit=2), model.score(n, slots=(-1, 4), unit=2))
    close(model.half(n, n+1, shared=5), model.half(n, n+1))


def test_joint_class_mixture_reuse_and_invalidation():
    model = source_panel()
    row = model.samples
    model.set_family(0, (0, 1))
    mass = by_class(model, (0, 1), (-1, -1))
    axis = model.laws.dosage
    expected = np.zeros((model.sites, 3, 3))
    local = np.exp(model.laws.latent)
    # Each unordered pair has one orientation over the entire genome.
    # Integrate all 36 alternatives after aligning their parental labels.
    ranks = model.laws.role_axis
    ordered = np.zeros_like(mass)
    for i, j in np.ndindex(mass.shape):
        pair = (i, j) if ranks[i] <= ranks[j] else (j, i)
        ordered[pair] += mass[i, j]
    joint = np.einsum("ab,ami,bmj->mij", ordered/mass.sum(), local, local)
    for i, j in product(range(len(axis)), repeat=2):
        expected[:, axis[i], axis[j]] += joint[:, i, j]
    latent = (-1, -1)
    close(np.exp(model.slot_law(row, latent, 0, 2)), expected[:2])
    close(np.exp(model.slot_law(row, latent, 2, 5)), expected[2:])
    close(np.exp(model.slot_law(row, (5, -1), 0, 5)), expected)
    mixed = model.slot_law(row, (3, -1), 0, 5)
    close(np.exp(mixed).sum(axis=(1, 2)), np.ones(5))
    close(mixed, model.slot_law(row, (-1, 3), 0, 5).transpose(0, 2, 1))
    model.set_family(0, (0, 1, 2))
    revised = by_class(model, (0, 1, 2), latent)
    close(model.class_probabilities(row, latent), revised/revised.sum())
    model.set_family(0, (0,))
    replaced = by_class(model, (0,), latent)
    close(model.class_probabilities(row, latent), replaced/replaced.sum())


def test_tiles_merge_before_class_marginalization(monkeypatch):
    model = source_panel()
    expected = model.half(0, [1, 2, 3])
    seen = []

    def ordered(fn, items, *, scratch):
        assert scratch > 0
        for start in items:
            seen.append(start)
            yield fn(start)

    # A one-site working allowance forces every possible split.
    monkeypatch.setattr("haploom.family_model._CLASS_BYTES", 1)
    model.map_jobs = ordered
    close(model.half(0, [1, 2, 3]), expected)
    assert seen == list(range(model.sites))


def test_tiny_attainable_shared_event_when_dominant_pair_is_impossible():
    # The shared parent is essentially dosage 0. The two private gametes
    # must be ALT to explain both children. This gives log 1/4 minus twice
    # the penalty for a heterozygote. The shared parent could instead be
    # heterozygous (posterior proportional to 2 exp(-4000)), immaterial here.
    gl = np.array([[[-1200., -600., 0.]], [[-1200., -600., 0.]], [[0., -4000., -8000.]]])
    model = FamilyModel(one_source(gl, [.5]))
    close(model.half(0, 1, shared=2), -1200. + np.log(.25))
    close(model.score(0, slots=(-1, 2)), -600. + np.log(.5))
    close(model.score(1, slots=(2, -1)), -600. + np.log(.5))


@pytest.mark.parametrize("stored", [1, 2, 5])
def test_retained_terms_follow_the_same_partition_changes(stored):
    expected = source_panel()
    cache = 8*expected.samples*stored*(55+10)
    seen = []

    def ordered(fn, items, *, scratch):
        for lo in items:
            seen.append((lo, scratch))
            yield fn(lo)

    other = FamilyModel(expected.laws, expected.ranges[1:], cache_bytes=cache, map_jobs=ordered)
    n = other.samples
    for model in (expected, other):
        model.set_family(0, [0, 1])
        model.set_family(0, [0, 2])
    for unit in range(3):
        pair = (1, 4)
        close(other.score(n, slots=pair, unit=unit), expected.score(n, slots=pair, unit=unit))
        close(other.half(n, 6, unit), expected.half(n, 6, unit))
    assert seen and all(size > 0 for _, size in seen)


def test_unreachable_ancestry_cannot_create_sibling_evidence():
    """Reference homozygotes on a single confidently A/A ancestry tract.

    B transmits REF only once in 100. Conditioning separately within an
    incompatible B/B pair of parental states would yield a false ratio
    ((1+.01)/(2*.01))**2 per site for *two* unrelated observations.
    """
    from haploom.family_sources import _laws

    m = 8
    f = np.tile([.01, .99], (m, 1))
    gl = np.tile([0., -60., -120.], (2, m, 1))
    gaps = np.r_[np.inf, np.zeros(m-1)]
    laws, _ = _laws(gl, np.full(m, .5), f, gaps, np.empty((0, 2), np.int64), None)
    model = FamilyModel(laws)
    assert np.max(laws.sampled[..., 1:]) < -30.
    # A type contributes at most 36-fold composition gain (two uniform
    # six-class priors). Each observed REF/REF residual is bounded by
    # 1/.99**2 within A. The unobserved-state contribution is negligible.
    gain = model.score(0, 1) - model.score([0, 1]).sum()
    assert gain <= np.log(36.) - 4*m*np.log(.99) + 1e-6


def test_equal_source_frequencies_reduce_to_mendelian_law():
    from haploom.family_sources import _laws

    gl, p = panel()
    units = np.array([[0, 2], [2, 5]], np.int64)
    gaps = np.array([np.inf, .1, np.inf, 0., .4])
    laws, _ = _laws(gl, p, np.column_stack([p, p]), gaps, units, None)
    plain = FamilyModel(one_source(gl, p), units)
    mixed = FamilyModel(laws, units)
    row = plain.samples
    for model in (plain, mixed):
        model.set_family(0, [0, 1])
    for pair in ((-1, -1), (2, -1), (3, 4)):
        for unit in range(3):
            close(mixed.score(row, slots=pair, unit=unit), plain.score(row, slots=pair, unit=unit))
        close(mixed.slot_law(row, pair, 0, 5), plain.slot_law(row, pair, 0, 5))
    close(mixed.half(row, 3), plain.half(row, 3))
    close(mixed.half(row, 2, shared=4), plain.half(row, 2, shared=4))


def test_running_product_crosses_scale_without_an_impossible_marker():
    # A supported but improbable parent pair. Every site has an ordinary
    # finite likelihood, but their product underflows several times.
    raw = np.array([[[-65., -31., 0.]], [[-61., -29., 0.]],
                    [[0., -97., -192.]], [[0., -102., -206.]]])
    one = FamilyModel(one_source(raw, [.5]))
    length = 57
    many = FamilyModel(one_source(np.repeat(raw, length, axis=1), np.full(length, .5)))
    close(many.score(0, 1, slots=(2, 3)), length*one.score(0, 1, slots=(2, 3)))
    close(many.half(0, 1, shared=2), length*one.half(0, 1, shared=2))


@pytest.mark.parametrize("sites", [1, 2, 23])
def test_indistinguishable_sources_cannot_rescue_impossible_transmission(sites):
    from haploom.emissions import emissions
    from haploom.family_sources import fit_sources

    ad = np.full((4, sites, 2), 500, dtype=np.int32)
    ad[0, -1], ad[1, -1] = [1000, 0], [0, 1000]
    gl = emissions(ad, independent=True)[0]
    p = np.full(sites, .5)
    found = fit_sources(gl, p, np.r_[np.inf, np.full(sites-1, .01)], [(0, sites)], populations=2)
    close(found.frequencies, .5)

    def margin(laws):
        model = FamilyModel(laws)
        return model.score(0, slots=(1, -1)) - model.score(0)

    expected = margin(one_source(gl, p))
    assert expected < -600.
    close(margin(found.laws), expected)


def test_sampled_parent_evidence_keeps_rare_type_until_family_is_scored():
    from scipy.special import logsumexp

    from haploom.family_sources import _laws

    # One A-like relative competes for a B-like family. The atom at B
    # looks impossible before conditioning on the children.
    sites = 384
    gl = np.full((9, sites, 3), -18.)
    gl[0, :, 0] = 0.
    gl[1:, :, 2] = 0.
    gaps = np.full(sites, np.inf)
    laws, _ = _laws(gl, np.full(sites, .5), np.tile([.001, .999], (sites, 1)), gaps,
                    np.empty((0, 2), np.int64), None)
    i, j = np.triu_indices(3)
    scores = laws.composition[0, 0, 2*i, 2*j]
    scores -= logsumexp(scores)
    expected = [logsumexp(scores[i+j == k]) for k in range(5)]
    close(laws.log_sampled_type[0], expected)
    assert expected[-1] < -750.


def test_class_pair_probability_is_unordered_even_without_an_orientation():
    from haploom.emissions import emissions
    from haploom.family_sources import _laws
    from haploom.kinship import fit_families

    # Complementary samples balance local A and B evidence. Hybrid and
    # later crosses have the same mean ancestry but different classes.
    one = np.array([0, 0, 0, 1, 1, 1])
    two = np.array([0, 1, 1, 1, 1, 2])
    cols = [one, 2-one]*2 + [two]*8
    dosage = np.stack([np.roll(column, k//2) for k, column in enumerate(cols)], 1)
    ad = np.stack((2 - dosage, dosage), 2).astype(np.int32)*12
    raw = emissions(np.concatenate((ad, ad[:, :, ::-1])), independent=True)[0]
    laws, _ = _laws(raw, np.full(12, .5), np.tile([.05, .95], (12, 1)),
                    np.r_[np.inf, np.full(11, .08)], np.empty((0, 2), int), None)
    model = FamilyModel(laws)
    fit = fit_families(model)
    assert np.any((fit.parents < 0).all(axis=1))
    for f in np.flatnonzero((fit.parents < 0).all(axis=1)):
        probabilities = model.class_probabilities(model.samples + f)
        unordered = np.triu(probabilities) + np.tril(probabilities, -1).T
        close(fit.slot_class_probability[f], unordered.max())
