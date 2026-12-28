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


def _mates(fit, order):
    return {frozenset(order[g]) for g in fit.members}


@pytest.mark.parametrize("depth", [6, 7])
@pytest.mark.parametrize("markers", [3, 4, 5])
def test_balanced_alleles_do_not_let_input_order_choose_a_sibling(depth, markers):
    balanced = markers != 5
    ad = np.zeros((4, markers, 2), np.int32)
    ad[:3, :, 0] = 6
    ad[3, :, 1] = 6
    ad[1, -1] = ad[2, -2] = [0, 6]
    if balanced:
        ad = np.concatenate((ad[:3], ad[:3, :, ::-1]))
    ad[1, 0, 0] = depth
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
    assert max(map(len, expected)) >= 2


def test_empty_panel_stays_unassigned_with_no_directional_evidence():
    fit = fit_families(FamilyModel(one_source(np.empty((4, 0, 3)), np.empty(0))))
    assert len(fit.members) == 4 and fit.converged
    assert np.all(fit.parents == -1) and np.isnan(fit.parent_support).all()
    assert not len(fit.half_sib) and not np.any(fit.support)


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
        assert part.blocked[labels[0], 2] == blocked
        key = (tuple(np.flatnonzero(labels == labels[0])), slot, -1)
        if not blocked:
            expected = model.score(6+labels[0], 2, slots=(slot, -1)) - np.log(6)
            assert previous[key][2] == pytest.approx(expected, rel=1.e-9, abs=1.e-9)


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
