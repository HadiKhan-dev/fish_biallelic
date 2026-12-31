"""Likelihood search on matched, exchangeable observation axes."""

from itertools import permutations

import numpy as np
import pytest

from haploom.dosages import cohort
from haploom.emissions import emissions
from haploom.family_model import FamilyModel, one_source
from haploom.family_stage import family_jobs
from haploom.kinship import _ancestors, _Partition, fit_families
from haploom.observation_law import observation_law
from haploom.resources import NodeBudget, _workload


def test_pair_disagreement_matches_explicit_pairs():
    from haploom.kinship import _disagreement

    x = np.array([1, 0, 1, 2, 3, 1, 0])
    for y in (3-x, np.arange(len(x)), np.zeros_like(x), x[::-1]):
        same = x[:, None] == x
        other = y[:, None] == y
        assert _disagreement(x, y) == np.count_nonzero(same != other)//2


def _mates(fit, order):
    return {frozenset(order[g]) for g in fit.members}


@pytest.mark.parametrize("depth", [6, 7])
@pytest.mark.parametrize("markers", [3, 4, 5])
@pytest.mark.parametrize("extra", [0, 8])
def test_balanced_alleles_do_not_let_input_order_choose_a_sibling(depth, markers, extra):
    balanced = markers != 5
    ad = np.zeros((4, markers, 2), np.int32)
    ad[:3, :, 0] = 6
    ad[3, :, 1] = 6
    ad[1, -1] = ad[2, -2] = [0, 6]
    if balanced:
        ad = np.concatenate((ad[:3], ad[:3, :, ::-1]))
    ad[1, 0, 0] = depth
    # The original tiny panel alone no longer pays the prior price
    # of a family. Add independent concordant markers to exercise a
    # positive placement with the same permutation and encoding ties.
    ad = np.concatenate((ad, np.repeat(ad[:, :1], extra, axis=1)), axis=1)
    markers += extra
    raw, seen = emissions(ad, independent=True)
    freq, base = cohort(raw, seen, leave_one_out=True)
    p = freq[:, 2] + .5 * freq[:, 1]
    gl = observation_law(raw, base, outlier=.001).log_likelihood
    gl -= gl.max(axis=2, keepdims=True)
    expected = None
    for i, sequence in enumerate(permutations(range(4))):
        order = np.array(sequence)
        if balanced:
            order = np.roll(np.r_[order, 4, 5], i % 6)
        flip = np.arange(markers) % 2 == i % 2
        v = gl[order]
        v[:, flip] = v[:, flip, ::-1]
        q = np.where(flip, 1 - p, p)
        axis = slice(None, None, 1 if i % 3 else -1)
        fit = fit_families(FamilyModel(one_source(v[:, axis], q[axis])), allele_flip=flip[axis])
        pairs = _mates(fit, order)
        if expected is None:
            expected = pairs
        assert pairs == expected
    assert (max(map(len, expected)) >= 2) == bool(extra)


def test_empty_panel_stays_unassigned_with_no_directional_evidence():
    fit = fit_families(FamilyModel(one_source(np.empty((4, 0, 3)), np.empty(0))))
    assert len(fit.members) == 4 and fit.converged
    assert np.all(fit.parents == -1) and np.isnan(fit.parent_support).all()
    assert not len(fit.half_sib) and not np.any(fit.support)


def test_support_compares_only_distinct_placements():
    # Opposite homozygotes favor separate families. With just one
    # sample there is no competing placement and no vote to cast.
    calls = np.repeat([[0], [2]], 40, axis=1)
    gl = np.log(np.maximum(np.eye(3)[calls], .001))
    for n, expected in ((2, [1., 1.]), (1, [0.])):
        laws = one_source(gl[:n], np.full(40, .5))
        result = fit_families(FamilyModel(laws, [(0, 40)]))
        assert len(result.members) == n and (result.parents < 0).all()
        # A whole-unit vote is well separated from rounding error.
        np.testing.assert_allclose(result.support, expected, rtol=1e-8, atol=1e-9)


def test_unrelated_families_and_no_parent_cycles():
    calls = np.array([[0, 0, 1, 0, 1, 2], [0, 0, 0, 0, 1, 2],
                      [2, 2, 1, 1, 0, 1], [2, 2, 1, 1, 0, 2]])
    gl = np.log(np.maximum(np.eye(3)[calls], .001))
    laws = one_source(gl, np.full(6, .5))
    models = []
    for cache in (0, 1 << 20):
        model = FamilyModel(laws, [(0, 3), (3, 6)], cache_bytes=cache)
        fit = fit_families(model, weights=[1.25, .75])
        assert _mates(fit, np.arange(4)) == {frozenset((0, 1)), frozenset((2, 3))}
        for f, members in enumerate(fit.members):
            assert not set(members).intersection(_ancestors(fit.family_of, fit.parents, f))
        # Rebuild the selected rows. Tolerance dwarfs reduction rounding.
        score = sum(model.score(4 + f, slots=p) for f, p in enumerate(fit.parents))
        assert fit.score == pytest.approx(score, abs=1e-9)
        models.append(fit)
    np.testing.assert_array_equal(models[0].parents, models[1].parents)
    np.testing.assert_allclose(models[0].support, models[1].support, rtol=1e-9, atol=1e-10)


def test_transfers_rescore_changed_destinations_and_recheck_ancestry():
    # A remote slot change can make a previously legal join cyclic even
    # though neither the destination members nor their own slots changed.
    calls = np.array([[0, 0, 0, 1], [0, 1, 1, 2], [0, 0, 2, 2],
                      [2, 2, 2, 0], [-1, -1, 2, 2], [0, 2, 0, 2]])
    gl = np.where((calls[..., None] == np.arange(3)) | (calls[..., None] < 0), 0., -7.)
    model = FamilyModel(one_source(gl, np.full(4, .5)), ((0, 2), (2, 4)))
    groups = np.array([0, 0, 1, 1, 2, 2])
    swapped = np.array([0, 1, 1, 0, 2, 2])
    previous = {}
    for labels, slot, blocked in ((groups, 4, False), (groups, 4, True), (groups, 4, False),
                                  (swapped, 4, False), (swapped, 5, False), (swapped+3, 5, False)):
        parents = np.full((6, 2), -1)
        parents[labels[0], 0] = slot
        if blocked:
            parents[labels[4], 0] = 2
        part = _Partition(model, np.arange(6), np.ones(6, bool), labels, parents)
        reuse = list(part.transfers(previous))
        direct = list(part.transfers({}))
        assert len(previous) == len(part.live)
        assert len(reuse) == len(direct)
        for a, b in zip(reuse, direct, strict=True):
            assert (a.family, a.slots, a.target, a.sample, a.keep) == (b.family, b.slots, b.target, b.sample, b.keep)
            # Each uses the same fitted evidence up to tile summation.
            assert a.gain == pytest.approx(b.gain, rel=1.e-9, abs=1.e-9)
        assert part._descendants([2], individuals=True)[0, part.position[labels[0]]] == blocked
        key = (tuple(np.flatnonzero(labels == labels[0])), slot, -1)
        if not blocked:
            # Three children contribute the log partition weight
            # log(6) + log(2!), with one sampled-slot cost log(6).
            expected = model.score(6+labels[0], 2, slots=(slot, -1)) + np.log(2)
            column, score = previous[key]
            assert score[column[2]] == pytest.approx(expected, rel=1.e-9, abs=1.e-9)


def test_budgeted_generator_does_not_get_materialized():
    budget = NodeBudget(2, 64 << 20, resident_bytes=1 << 20)
    seen = []

    def jobs():
        for i in range(9):
            seen.append(i)
            yield -i

    with _workload(budget, 2, budget.capacity, 10) as client:
        with family_jobs(client, resident=1 << 20, scratch=1 << 20) as ordered:
            for i, result in enumerate(ordered(abs, jobs(), scratch=1 << 20)):
                assert i == result and len(seen) <= i + 2
            with pytest.raises(MemoryError, match="one task"):
                list(ordered(abs, [0], scratch=2 << 20))
        assert client.cpus == client.held == 0


def test_no_class_label_for_unresolved_latent_pair():
    from haploom.family_sources import fit_sources

    source = fit_sources(np.empty((3, 0, 3)), np.empty(0), [], [], populations=2)
    fit = fit_families(FamilyModel(source.laws))
    assert np.all(fit.slot_class == -1)
    # An unordered off-diagonal event has two of the 36 prior orders.
    np.testing.assert_allclose(fit.slot_class_probability, 2/36, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("width", [1, 7, 1024])
def test_tiled_median_finds_both_ranks_across_zero_and_repeated_buckets(width):
    from haploom.family_sources import _middle

    rng = np.random.default_rng(71486)
    for values in (np.full(201, .5), np.repeat([-.99, .1], 17), np.repeat([-.0, 0., .25], 31),
                   np.linspace(-1., 1., 112), rng.uniform(-1, 1, 113), .68+rng.normal(0, 1e-5, 1024)):
        rng.shuffle(values)
        def pieces():
            for start in range(0, len(values), 13):
                yield values[start:start+13]
        # Permit the different tiling of the mean well below a meaningful
        # change in frequency. The median uses both actual central values.
        np.testing.assert_allclose(_middle(pieces, 8*width), [np.median(values), values.mean()],
                                   rtol=1e-9, atol=1e-10)


def test_batched_reachability_is_exact_for_samples_and_whole_groups():
    n = 12
    family = np.repeat([8, 1, 4, 10, 0, 9], 2)
    slots = np.full((n, 2), -1)
    slots[[1, 4, 10, 0, 9]] = [[0, -1], [1, 3], [4, 2], [2, 5], [6, 8]]
    data = FamilyModel(one_source(np.zeros((n, 2, 3)), np.full(2, .5)))
    part = _Partition(data, np.arange(n), np.ones(n, bool), family, slots)
    expanded = [_ancestors(family, slots, f) for f in part.live]
    per_sample = np.array([[s in above for above in expanded] for s in range(n)])
    per_group = np.array([[g in family[above] for above in expanded] for g in part.live])
    np.testing.assert_array_equal(part._descendants(np.arange(n), individuals=True), per_sample)
    np.testing.assert_array_equal(part._descendants(part.live), per_group)
    np.testing.assert_array_equal(part._descendants(part.live, both=True), per_group | per_group.T)


def test_frequency_agreement_only_compares_jointly_informative_cells():
    from haploom.family_sources import frequency_weight

    # The fourth sample sees a disjoint panel, so carries no comparisons.
    # Among the others two pairs agree in sign at three of five loci
    # and one pair agrees throughout. Scaling a complete row cancels.
    signs = np.array([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0],
                      [1, 1, 1, -1, -1, 0], [0, 0, 0, 0, 0, 1]])
    x = signs * np.array([.2, .3, .4, .1])[:, None]
    logs = np.log(np.stack([1.-2*x, np.ones_like(x), 1.+2*x], axis=-1))
    logs -= logs.max(axis=2, keepdims=True)
    # Cosines are 1, 1/5, 1/5. Allow for the exponential round trip.
    assert frequency_weight(logs) == pytest.approx(3/7, abs=1e-9)
    assert frequency_weight(logs[::-1, ::-1, ::-1]) == pytest.approx(3/7, abs=1e-9)
    assert frequency_weight(logs[[0, 3]]) == 1.  # no shared site, identity by construction


@pytest.mark.parametrize("markers,depth,pilot", [(3, 6, .001), (11, 8, 0.)])
def test_gain_ties_do_not_change_partition_or_slot_orientation(markers, depth, pilot):
    # Mirrored read patterns offer near-identical conflicting moves.
    ad = np.zeros((3 if markers == 3 else 2, markers, 2), np.int32)
    ad[:, :, 0] = depth
    if markers == 3:
        ad[0, :, 0] -= 2
        ad[1, -1] = ad[2, -2] = [0, depth]
    else:
        ad[1, 4:] = depth // 2
    gl, mask = emissions(np.concatenate((ad, ad[:, :, ::-1])), independent=True)
    q, bg = cohort(gl, mask, leave_one_out=True)
    p = q[:, 2] + .5*q[:, 1]
    mixed = observation_law(gl, bg, outlier=pilot).log_likelihood
    mixed -= mixed.max(axis=-1, keepdims=True)

    def evaluate(flip):
        raw = mixed.copy()
        raw[:, flip] = raw[:, flip, ::-1]
        model = FamilyModel(one_source(raw, np.where(flip, 1.-p, p)), [(0, markers)])
        return fit_families(model, allele_flip=flip)

    expected = evaluate(np.zeros(markers, bool))
    for flip in (np.arange(markers) == 1, np.ones(markers, bool)):
        result = evaluate(flip)
        for field in ("family_of", "parents", "support", "parent_support"):
            # Support is a discrete vote on the only unit, or missing.
            np.testing.assert_array_equal(getattr(result, field), getattr(expected, field))


@pytest.mark.parametrize("depth", [1, 6, 10])
def test_orthogonal_agreements_are_numerical_zero(depth):
    from haploom.family_sources import frequency_weight

    ad = np.zeros((4, 2, 2), np.int32)
    ad[:, :, 0] = depth
    ad[2:, 1, :] = (0, depth)
    raw = emissions(ad, independent=True)[0]
    # Four exact orthogonal and two identical pairs give a zero median.
    for x in (raw, raw[:, ::-1]):
        assert frequency_weight(x) == 1.  # unavailable, identity by construction


def test_offer_tiles_share_one_score_and_keep_transfer_order():
    from concurrent.futures import ThreadPoolExecutor
    from haploom.family_sources import fit_sources
    from haploom.kinship import offer_space

    # Two-source ties, sample replacement and ordered support votes all
    # pass through the same numerical law with and without queueing.
    rng = np.random.default_rng(983)
    n, markers = 48, 32
    frequency = rng.uniform(.05, .95, markers)
    dosage = rng.binomial(2, frequency, size=(n, markers))
    dosage[1::4, :-4] = dosage[::4, :-4]
    raw = np.where(dosage[..., None] == np.arange(3), 0., -6.)
    raw[::11, ::3] = 0.
    units = [(0, 16), (16, 32)]
    laws = fit_sources(raw, frequency, np.r_[np.inf, np.full(markers-1, .001)],
                       units, populations=2).laws
    ref = fit_families(FamilyModel(laws, units))
    seen = []
    with ThreadPoolExecutor(3) as pool:
        def jobs(work, items, *, scratch):
            if getattr(work, 'func', work).__name__ == 'evaluate':
                seen.append(scratch)
            return pool.map(work, items, timeout=30)
        jobs.workers = 3
        actual = fit_families(FamilyModel(laws, units, map_jobs=jobs))
    assert seen and 0 < max(seen) < offer_space(n, 10, 6)
    for field in ("family_of", "parents", "half_sib", "slot_class", "sweeps", "converged"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(ref, field))
    # The site and whole-offer reductions can have different groupings.
    for field in ("support", "parent_support", "score", "half_sib_gain", "slot_class_probability"):
        np.testing.assert_allclose(getattr(actual, field), getattr(ref, field), rtol=1.e-8, atol=1.e-9)


def test_family_pair_jobs_renew_only_their_own_progress():
    from time import sleep
    from threading import Event

    # The test durations are kept well apart. The full job lasts
    # longer than its silence limit. Each contraction finishes in time.
    node = NodeBudget(2, 64 << 20, resident_bytes=0)
    model = FamilyModel(one_source(np.zeros((2, 3, 3)), np.full(3, .5)))
    idx = np.arange(2)
    fit = _Partition(model, idx, np.ones(2, bool), idx.copy(), np.full((2, 2), -1))
    finished = Event()

    def attempt(stalled=None):
        with _workload(node, 2, node.capacity, .2) as client, family_jobs(
                client, resident=1 << 20, scratch=8 << 20) as jobs:
            model.map_jobs = jobs
            lanes, distribute = fit._schedule(4, 2)
            assert lanes == 2

            def step(part, i):
                def contract(j):
                    if i == stalled and not j:
                        finished.wait(.55)
                    else:
                        sleep(.045)
                    return j*j
                return sum(part.model._map(contract, range(7), 1 << 20))

            return list(distribute(step, [0, 1], 2))

    assert attempt() == [91, 91]
    for slow in (0, 1):
        finished.clear()
        try:
            with pytest.raises(TimeoutError, match="ordered task"):
                attempt(slow)
        finally:
            finished.set()
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0


def test_offers_reuse_only_unrestricted_negative_comparisons(monkeypatch):
    # Compare a fresh calculation at each step. Whole-family renumbering
    # preserves members. A transfer, a sampled parent and removal of the
    # corresponding ancestry constraint each need their own evaluation.
    calls = np.array([[0, 0, 0, 1], [0, 0, 0, 2], [2, 2, 1, 2],
                      [1, 1, 0, 1], [1, 1, 0, 2], [0, 2, 2, 1]])
    labels = np.repeat(np.arange(3), 2)
    swap = np.array([0, 1, 1, 0, 2, 2])
    order = np.arange(6)
    prior = {}
    unique = np.ones(6, bool)
    raw = np.where(calls[..., None] == np.arange(3), 0., -8.)
    model = FamilyModel(one_source(raw, np.full(4, .5)))

    def offers(of, parents, cache):
        part = _Partition(model, order, unique, of, parents, prior=cache)
        moves = [*part.merges(), *part.assignments()]
        if cache is not None:
            cache.clear()
            cache.update(part.rejections())
        return [(m.family, m.slots, m.target) for m in moves], [m.gain for m in moves]

    for of, parent in [(labels, -1), (labels+3, -1), (labels, 3), (labels, -1),
                       (swap, -1), (swap, 4), (swap, -1)]:
        parents = np.full((6, 2), -1)
        parents[of[0], 0] = parent
        a, x = offers(of, parents, prior)
        b, y = offers(of, parents, None)
        assert a == b
        np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-9)  # Same offers up to reduction order.

    # Completely flat information makes the penalty decisive. No
    # previous comparison needs re-scoring after renumbering.
    blank = FamilyModel(one_source(np.zeros_like(raw), np.full(4, .5)))
    prior.clear()
    parents = np.full((6, 2), -1)
    # Merging two size-two groups at N=6 is exactly tied under
    # the partition prior. Singletons have a strict negative margin.
    first = _Partition(blank, order, unique, order, parents, prior=prior)
    assert not list(first.merges()) and not list(first.assignments())
    assert first.closed.all()
    prior = first.rejections()
    second = _Partition(blank, order, unique, order[::-1], parents, prior=prior)
    monkeypatch.setattr(blank, "score", lambda *a, **kw: pytest.fail("repeated losing offer"))
    assert not list(second.merges()) and not list(second.assignments())
