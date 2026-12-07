"""PD06 / PD28 / PD29 (4.35): the run's own label allowances (science.pedigree.allowances). Each is the posterior
mode of its rate under the prior m^(1/2) exp(-m / (2 d)) centred on the declared value d: the direction kernel's
mismatch allowance is the grid value with the largest profile log likelihood of the pairs the neutral fit links (each
pair in its better orientation) plus the log prior; the relationship model's pair allowance is
(x + 1/2) / (sum(1 - q) + 1 / (2 d)); little linked material leaves both at the declared values and a run that links
no pair keeps them; the decision's start selects the transmission blocks at the estimate; the relationship request
freezes both values, the pair units read theirs and the trio units keep the declared isolated error; the family
transmission request carries the mismatch as its delta.

Tolerances: computed floats compare at rtol 1e-9 (a few arithmetic operations: far above rounding, far below any
difference that matters); grid values, counts and unchanged copies compare exactly, which holds by construction."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import ParentEligibility, RelationshipRequest, TransmissionRequest
from haplotype_reconstruction.science.pedigree import allowances, block_scoring, decision, guard
from haplotype_reconstruction.science.pedigree import relationship as relationship_science
from haplotype_reconstruction.science.pedigree.junctions import ComponentSchedule
from haplotype_reconstruction.science.pedigree.numerical_parameters import DIRECTION_MISMATCH_GRID
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters
from haplotype_reconstruction.stages.pedigree import relationship as relationship_stage

pytestmark = pytest.mark.method_unit("pd06")

GRID = np.asarray(DIRECTION_MISMATCH_GRID)
DECLARED_MISMATCH = PedigreeParameters().direction.mismatch_probability
DECLARED_PAIR = PedigreeParameters().relationship.isolated_error


def _log_prior(declared):
    """float64 [G]: the log prior of the allowance at each grid value, up to a constant."""
    return 0.5 * np.log(GRID) - GRID / (2.0 * declared)


def _bernoulli(mismatches, bins):
    """float64 [P, G]: log likelihood of k mismatching bins among n at each grid value (the kernel's shape in m)."""
    k, n = np.asarray(mismatches, float)[:, None], np.asarray(bins, float)[:, None]
    return k * np.log(GRID)[None, :] + (n - k) * np.log1p(-GRID)[None, :]


def test_the_mismatch_is_the_grid_maximum_of_the_profile_and_the_pair_error_the_smoothed_rate():
    forward = _bernoulli([4, 0, 3, 1], [1000, 1000, 1000, 1000])  # 8 mismatches in 4,000 bins: 2e-3
    reverse = forward - 40.0
    found, index = allowances.estimate(forward, reverse, incompatible=6.0, chance_exposure=1600.0, pair_bins=4000.0,
                                       declared_mismatch=DECLARED_MISMATCH, declared_pair_error=DECLARED_PAIR)
    profile = forward.sum(axis=0)
    # a grid value, chosen by a comparison with a margin of 1.2 nats here: exact by construction
    assert index == int(np.argmax(profile + _log_prior(DECLARED_MISMATCH))) and found.mismatch == GRID[index]
    assert found.mismatch in (1e-3, 3e-3) and found.estimated and found.linked_pairs == 4
    # the parabola through three half-decade values of a Bernoulli log likelihood: within a third of a grid step
    assert abs(math.log(found.refined_mismatch / 2e-3)) < math.log(10.0) / 6.0
    np.testing.assert_allclose(found.pair_error, 6.5 / (1600.0 + 0.5 / DECLARED_PAIR), rtol=1e-9)
    np.testing.assert_allclose(found.resolution_floor, 0.5 / 4000.0, rtol=1e-9)
    assert found.profile_log_likelihood[index] == 0.0  # a value minus itself: exact by construction


def test_each_pair_counts_in_its_better_orientation():
    """No orientation is known before the decision: exchanging a pair's two orientations changes nothing."""
    good = _bernoulli([2, 5, 0], [800, 900, 700])
    bad = good - np.array([[30.0], [3.0], [80.0]])
    one, i = allowances.estimate(good, bad, 3.0, 900.0, 2400.0, DECLARED_MISMATCH, DECLARED_PAIR)
    mixed_forward = np.where(np.array([[True], [False], [True]]), good, bad)
    mixed_reverse = np.where(np.array([[True], [False], [True]]), bad, good)
    two, j = allowances.estimate(mixed_forward, mixed_reverse, 3.0, 900.0, 2400.0, DECLARED_MISMATCH, DECLARED_PAIR)
    assert i == j and one == two


def test_no_mismatch_gives_the_rate_the_material_can_resolve():
    """Pairs that show no event in exposure E give 1 / (2 E + 1 / d): the half count over the exposure and the
    prior's, never zero."""
    forward = _bernoulli([0, 0], [500, 500])  # the likelihood alone increases towards m = 0
    found, index = allowances.estimate(forward, forward - 5.0, 0.0, 400.0, 1000.0, DECLARED_MISMATCH, DECLARED_PAIR)
    mode = 1.0 / (2.0 * 1000.0 + 1.0 / DECLARED_MISMATCH)  # 4.8e-4: between the grid values 3e-4 and 1e-3
    assert found.mismatch == 3e-4 and index == list(GRID).index(3e-4)  # the better of the two (by 0.13 nats)
    assert abs(math.log(found.refined_mismatch / mode)) < math.log(10.0) / 6.0  # within a third of a grid step
    np.testing.assert_allclose(found.pair_error, 0.5 / (400.0 + 0.5 / DECLARED_PAIR), rtol=1e-9)


@pytest.mark.parametrize("bins", [3, 40])
def test_little_linked_material_does_not_move_the_allowances_above_the_declared_values(bins):
    """An estimate the data cannot resolve does not replace the declared value (review A5): one linked pair with a
    few known bins and no event stays at the declared values, where the half count alone gave 1 / (2 n) = 0.17 and
    0.0125 for the kernel and 0.42 and 0.031 for the pair unit."""
    forward = _bernoulli([0], [bins])
    exposure = 0.4 * bins
    found, _ = allowances.estimate(forward, forward - 1.0, 0.0, exposure, float(bins), DECLARED_MISMATCH, DECLARED_PAIR)
    assert found.estimated
    assert found.mismatch <= DECLARED_MISMATCH and found.pair_error <= DECLARED_PAIR
    np.testing.assert_allclose(found.pair_error, 0.5 / (exposure + 0.5 / DECLARED_PAIR), rtol=1e-9)
    if bins == 3:  # hardly any material: the declared values themselves, the pair unit's within 0.3 %
        assert found.mismatch == DECLARED_MISMATCH and abs(found.pair_error / DECLARED_PAIR - 1.0) < 3e-3


def test_much_material_makes_the_prior_immaterial():
    """With the exposure of a real run the prior moves the pair allowance by less than 0.5 %."""
    forward = _bernoulli([30] * 100, [4000] * 100)
    found, _ = allowances.estimate(forward, forward - 9.0, 45.0, 160000.0, 400000.0, DECLARED_MISMATCH, DECLARED_PAIR)
    assert abs(found.pair_error / (45.5 / 160000.0) - 1.0) < 5e-3
    assert found.mismatch == 1e-2  # 3,000 mismatches in 400,000 bins: 7.5e-3, the better grid value by 800 nats


@pytest.mark.parametrize("pairs", [0, 2])
def test_a_run_without_linked_material_keeps_the_declared_values(pairs):
    forward = np.zeros((pairs, len(GRID)))
    found, index = allowances.estimate(forward, forward, 0.0, 0.0, 0.0, DECLARED_MISMATCH, DECLARED_PAIR)
    assert not found.estimated and found.mismatch == DECLARED_MISMATCH and found.pair_error == DECLARED_PAIR
    assert GRID[index] == DECLARED_MISMATCH  # the declared value is on the grid


def _with_grid(scores, mismatches_true, mismatches_other, bins=200.0):
    """The builder's scores with a transmission grid: per unit and dyad a Bernoulli log likelihood with
    ``mismatches_true`` mismatching bins for a true parent -> child dyad and ``mismatches_other`` for every other
    orientation or pair, and the pair counts 1 incompatible bin of ``bins`` (exposure 0.4 per bin) per unit."""
    h, d = scores.transmission_log_likelihood.shape
    true = np.array([p in builders.FAMILY.get(c, ()) for c, p in scores.junction_dyads.tolist()])
    k = np.where(true, mismatches_true, mismatches_other).astype(float)
    grid = np.broadcast_to((k[:, None] * np.log(GRID)[None, :] + (bins - k[:, None]) * np.log1p(-GRID)[None, :])[None],
                           (h, d, len(GRID))).copy()
    return replace(scores, transmission_grid=grid, pair_incompatible=np.ones((h, d)),
                   pair_chance_exposure=np.full((h, d), 0.4 * bins), pair_bins=np.full((h, d), bins))


def test_the_decision_start_estimates_on_the_linked_pairs_and_selects_the_blocks(family_parameters):
    scores = _with_grid(builders.pedigree_scores(), mismatches_true=2, mismatches_other=20)
    start = decision.start_inputs(scores, ParentEligibility.unrestricted(scores.sample_ids), family_parameters)
    found = start.scores.label_allowances
    # the neutral fit links the six parent-child pairs of the constructed family (s0, s1 with s2, s3, s4)
    assert found is not None and found.estimated and found.linked_pairs == 6
    h = len(scores.contigs)
    # true orientation: 2 mismatches in 200 bins per unit (1e-2 exactly on the grid; the better orientation counts)
    assert found.mismatch == 1e-2
    np.testing.assert_allclose(found.incompatible_bins, 6 * h, rtol=0, atol=0)  # integer counts: exact
    np.testing.assert_allclose(found.pair_error, (6 * h + 0.5) / (6 * h * 80.0 + 0.5 / DECLARED_PAIR), rtol=1e-9)
    index = list(GRID).index(found.mismatch)
    # an unchanged copy of the stored slice: exact by construction
    np.testing.assert_array_equal(start.scores.transmission_log_likelihood, scores.transmission_grid[:, :, index])
    assert start.scores.transmission_grid is None and start.scores.pair_bins is None  # only the selected blocks travel on
    # fixtures without the grid keep their table and carry no allowances (every consumer reads its declared value)
    plain = decision.start_inputs(builders.pedigree_scores(), ParentEligibility.unrestricted(scores.sample_ids),
                                  family_parameters)
    assert plain.scores.label_allowances is None


def test_the_relationship_request_freezes_the_estimated_values_only():
    families = []
    estimated = SimpleNamespace(estimated=True, pair_error=2e-4, mismatch=3e-3)
    declared = SimpleNamespace(estimated=False, pair_error=DECLARED_PAIR, mismatch=DECLARED_MISMATCH)
    ids = builders.names(4)
    with_values = guard.relationship_request(families, ids, ("chr1",), allowances=estimated)
    assert with_values.pair_error == 2e-4 and with_values.label_mismatch == 3e-3
    for none in (guard.relationship_request(families, ids, ("chr1",)),
                 guard.relationship_request(families, ids, ("chr1",), allowances=declared)):
        assert none.pair_error is None and none.label_mismatch is None
    base = dict(sample_ids=ids, contigs=("chr1",), parents=np.array([0], dtype=np.int64),
                children=np.array([2], dtype=np.int64), offsets=np.array([0, 1], dtype=np.int64),
                members=np.array([3], dtype=np.int64))
    plain = TransmissionRequest(**base)
    assert plain.delta is None and TransmissionRequest(**base, delta=3e-3).digest != plain.digest


def _schedule(rng, n=5, bins=40, classes=4):
    table = rng.integers(0, classes, size=(6, bins))
    pairs = rng.integers(0, 6, size=(n, bins, 2))
    local = table[pairs, np.arange(bins)[None, :, None]]
    known = rng.random((n, bins)) > 0.1
    return ComponentSchedule(pairs, local, known, 6, np.zeros(n, np.int64), np.zeros(n, np.int64),
                             trajectory_classes=table, homologue_error=None, pair_error=np.zeros((n, bins)))


def test_pair_counts_are_the_bins_without_a_shared_class_and_their_chance_exposure():
    rng = np.random.default_rng(71)
    part = _schedule(rng)
    dyads = np.array([(c, p) for c in range(5) for p in range(5) if c != p], dtype=np.int64)
    pieces = [SimpleNamespace(first_bin=0, stop_bin=15), SimpleNamespace(first_bin=15, stop_bin=40)]
    x, exposure, bins = block_scoring._pair_counts(part, dyads, pieces, lambda: None)
    q = relationship_science.pair_chance(part.classes, part.known)
    for d, (c, p) in enumerate(dyads.tolist()):
        for row, piece in enumerate(pieces):
            span = range(piece.first_bin, piece.stop_bin)
            seen = [t for t in span if part.known[c, t] and part.known[p, t]]
            apart = [t for t in seen if not set(part.classes[c, t]) & set(part.classes[p, t])]
            assert x[row, d] == len(apart) and bins[row, d] == len(seen)  # counts: exact
            # a sum of at most 25 terms below one, in another order: 1e-9 is far above rounding
            np.testing.assert_allclose(exposure[row, d], sum(1.0 - q[t] for t in seen), rtol=1e-9, atol=1e-9)
    # both orientations of a pair carry the same counts (integers: exact)
    reverse = {(c, p): d for d, (c, p) in enumerate(dyads.tolist())}
    order = [reverse[(p, c)] for c, p in dyads.tolist()]
    np.testing.assert_array_equal(x, x[:, order])


def test_pair_units_read_the_requested_allowance_and_trio_units_the_declared_one():
    rng = np.random.default_rng(72)
    part = _schedule(rng)
    ids = builders.names(5)
    theta = rng.uniform(0.001, 0.02, size=part.classes.shape[1] - 1)
    dyads = np.array([[0, 1], [2, 4]], dtype=np.int64)
    trios = np.array([[0, 1, 2], [1, 3, 4]], dtype=np.int64)
    parameters = PedigreeParameters()

    def score(pair_error, isolated=None):
        p = parameters if isolated is None else replace(parameters, relationship=replace(parameters.relationship,
                                                                                         isolated_error=isolated))
        request = RelationshipRequest(ids, ("chr1",), dyads, trios, pair_error=pair_error)
        return relationship_stage.score_schedules("chr1", ids, [part], [theta], [0], request, p, 0)

    declared, estimated = score(None), score(1e-5)
    everywhere = score(None, isolated=1e-5)
    # the same kernel on the same sequences: equal numbers up to the order of a parallel sum
    np.testing.assert_allclose(estimated.pair_log_likelihoods, everywhere.pair_log_likelihoods, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(estimated.trio_log_likelihoods, declared.trio_log_likelihoods, rtol=1e-9, atol=1e-9)
    assert not np.allclose(estimated.pair_log_likelihoods, declared.pair_log_likelihoods)
    assert relationship_stage.derivation(parameters, "prepared", RelationshipRequest(ids, ("chr1",), dyads, trios), 0) \
        != relationship_stage.derivation(parameters, "prepared",
                                         RelationshipRequest(ids, ("chr1",), dyads, trios, pair_error=1e-5), 0)


def test_pair_counts_weigh_each_bin_by_the_posterior_probability_that_both_pairs_are_right():
    rng = np.random.default_rng(73)
    plain = _schedule(rng)
    error = rng.uniform(0.0, 0.7, size=plain.known.shape)
    part = replace(plain, pair_error=error)
    dyads = np.array([(c, p) for c in range(5) for p in range(5) if c != p], dtype=np.int64)
    pieces = [SimpleNamespace(first_bin=0, stop_bin=15), SimpleNamespace(first_bin=15, stop_bin=40)]
    x, exposure, bins = block_scoring._pair_counts(part, dyads, pieces, lambda: None)
    q = relationship_science.pair_chance(part.classes, part.known)
    for d, (c, p) in enumerate(dyads.tolist()):
        for row, piece in enumerate(pieces):
            span = range(piece.first_bin, piece.stop_bin)
            seen = [t for t in span if part.known[c, t] and part.known[p, t]]
            w = {t: max(0.0, 1.0 - error[c, t] - error[p, t]) for t in seen}
            apart = [t for t in seen if not set(part.classes[c, t]) & set(part.classes[p, t])]
            # sums of at most 25 weights below one, in another order: 1e-9 is far above rounding
            np.testing.assert_allclose(x[row, d], sum(w[t] for t in apart), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(bins[row, d], sum(w.values()), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(exposure[row, d], sum(w[t] * (1.0 - q[t]) for t in seen), rtol=1e-9, atol=1e-9)
