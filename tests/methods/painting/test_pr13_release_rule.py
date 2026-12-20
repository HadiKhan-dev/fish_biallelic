"""PR13: release rule (staged gate, statuses, member sets, direct support, released switch counts)."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.painting import PaintingBins, TrackStatus as T
from haplotype_reconstruction.science.painting import hmm
from haplotype_reconstruction.science.painting.release import release_tracks, track_members
from haplotype_reconstruction.science.painting.run import release_component
from haplotype_reconstruction.science.painting.states import build_bins, build_states, local_allele_keys
from haplotype_reconstruction.science.shared.parameters import RELEASE_POSTERIOR
from haplotype_reconstruction.stages.painting.compute import decode_component
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr13")

TAU = 0.9  # the rule's threshold argument in the unit cases below (any tau >= 1/2; the run's levels at the end)


def _states():
    """Classes: 0 = row 0 (singleton), 1 = rows 1, 2 (pooled duplicates), 2 = row 3 (unanchored), 3 = row 4
    (singleton, locally identical to row 0 in bin 1); BACKGROUND = 4. Two bins of 10 sites."""
    rng = np.random.default_rng(0)
    inference = rng.integers(0, 2, size=(5, 20)).astype(np.int8)
    inference[2] = inference[1]
    inference[3] = -1
    inference[4, :10] = 1 - inference[0, :10]
    inference[4, 10:] = inference[0, 10:]
    states = build_states(np.arange(20) + 1, inference, np.ones(20, dtype=bool))
    assert states.classes == ((0,), (1, 2), (3,), (4,))
    # v4.53.0 D08-15: explicit two-bin fixture [0, 10), [10, 20) decoupled from center-anchored build_bins.
    bins = PaintingBins(
        starts=np.array([0, 10], dtype=np.int64),
        stops=np.array([10, 20], dtype=np.int64),
        centers=np.array([5.5, 15.5], dtype=np.float64),
        edges=np.array([1, 11, 21], dtype=np.int64),
        window_index=np.zeros(2, dtype=np.int64),
    )
    keys = local_allele_keys(states.named_alleles, bins)
    assert keys[1, 3] == 0 and keys[0, 3] == 3
    return states, keys


def _release(paths, qf, qaf, support=None, eligible=None, masks=None):
    states, keys = _states()
    paths = np.asarray(paths, dtype=np.int32)
    n_samples = paths.shape[0]
    support = np.ones(paths.shape, dtype=bool) if support is None else np.asarray(support)
    eligible = np.ones(n_samples, dtype=bool) if eligible is None else np.asarray(eligible)
    labels, classes, status = release_tracks(
        states, paths, eligible, np.asarray(qf, float), np.asarray(qaf, float), keys, support, TAU, masks=masks
    )
    return labels, classes, status, states, keys


def test_stage_one_releases_classes_with_their_status():
    paths = [[[0, 2], [1, 4]]]  # bin 0: (row 0, pooled 1|2); bin 1: (unanchored, BACKGROUND)
    labels, classes, status, _, _ = _release(paths, [[0.95, TAU]], [[0.99, 0.99]])
    np.testing.assert_array_equal(status[0], [[T.SINGLETON_NAMED, T.UNANCHORED_TRAJECTORY],
                                              [T.POOLED_EQUIVALENCE, T.BACKGROUND]])
    np.testing.assert_array_equal(labels[0], [[0, -1], [-1, -1]])  # only a singleton anchored class names its row
    np.testing.assert_array_equal(classes[0], [[0, 2], [1, 4]])


def test_thresholds_are_inclusive_without_a_tie_band():
    paths = [[[0, 0], [1, 1]]]
    below = TAU - 0.025
    _, _, status, _, _ = _release(paths, [[TAU, below]], [[below, below]])
    assert status[0, 0, 0] == T.SINGLETON_NAMED  # qF == tau releases
    assert status[0, 0, 1] == T.LOW_POSTERIOR_ABSTENTION
    # Stage 2 uses the same inclusive comparison (bin 1: class 3 is locally pooled with class 0).
    _, _, status, _, _ = _release([[[0, 3], [1, 1]]], [[0.5, 0.5]], [[below, TAU]])
    np.testing.assert_array_equal(status[0, :, 0], [T.LOW_POSTERIOR_ABSTENTION] * 2)
    np.testing.assert_array_equal(status[0, :, 1], [T.LOCAL_ALLELE_EQUIVALENCE, T.POOLED_EQUIVALENCE])


def test_stage_two_needs_direct_support_of_every_multi_member_track():
    paths = [[[3, 3], [1, 1]]] * 2
    support = np.ones((2, 2, 2), dtype=bool)
    support[1, 0, 1] = False  # sample 1: the multi-member track (class 3 in bin 1) is not read-supported
    labels, classes, status, _, keys = _release(paths, [[0.5, 0.5]] * 2, [[0.95, 0.95]] * 2, support=support)
    # Bin 1, sample 0: class 3 shares key 0 with class 0 -> released as its local key; the other track keeps its
    # stage-1 release.
    assert status[0, 0, 1] == T.LOCAL_ALLELE_EQUIVALENCE and classes[0, 0, 1] == keys[1, 3] == 0
    assert labels[0, 0, 1] == -1
    assert status[0, 1, 1] == T.POOLED_EQUIVALENCE and classes[0, 1, 1] == 1
    # Without direct support both tracks abstain.
    np.testing.assert_array_equal(status[1, :, 1], [T.LOW_POSTERIOR_ABSTENTION] * 2)
    np.testing.assert_array_equal(classes[1, :, 1], [-1, -1])
    # Bin 0: no multi-member state, stage 2 releases both tracks as at stage 1.
    np.testing.assert_array_equal(status[0, :, 0], [T.SINGLETON_NAMED, T.POOLED_EQUIVALENCE])


def test_precedence_of_abstention_and_ineligibility():
    paths = [[[0, 0], [1, 1]]] * 2
    _, classes, status, _, _ = _release(paths, [[0.2, 0.95]] * 2, [[0.3, 0.95]] * 2, eligible=[True, False])
    np.testing.assert_array_equal(status[0, :, 0], [T.LOW_POSTERIOR_ABSTENTION] * 2)
    assert np.all(status[1] == T.INELIGIBLE_NO_EVIDENCE) and np.all(classes[1] == -1)


def test_an_interval_cannot_release_a_failed_bin():
    paths = np.array([[[0, 0], [1, 1]]], dtype=np.int32)
    masks = np.left_shift(np.int64(1), paths.astype(np.int64))
    masks[0, 0, :] |= 1 << 3  # track 0 is a switch interval {0, 3} in both bins
    labels, classes, status, states, keys = _release(paths, [[0.95, 0.1]], [[0.95, 0.1]], masks=masks)
    assert status[0, 0, 0] == T.SWITCH_INTERVAL and classes[0, 0, 0] == -1 and labels[0, 0, 0] == -1
    assert status[0, 1, 0] == T.POOLED_EQUIVALENCE
    np.testing.assert_array_equal(status[0, :, 1], [T.LOW_POSTERIOR_ABSTENTION] * 2)
    ids, sets = track_members(status, classes, keys, states.classes, masks=masks,
                              stage_two=np.array([[False, True]]), anchored=states.anchored)
    assert sets[ids[0, 0, 0]] == (0, 4)  # the union of the candidate classes' rows
    assert sets[ids[0, 1, 0]] == (1, 2)
    assert sets[ids[0, 0, 1]] == ()


def test_member_sets():
    states, keys = _states()
    status = np.array([[[T.SINGLETON_NAMED, T.LOCAL_ALLELE_EQUIVALENCE], [T.POOLED_EQUIVALENCE, T.BACKGROUND]],
                       [[T.SWITCH_INTERVAL, T.SWITCH_INTERVAL], [T.UNANCHORED_TRAJECTORY,
                                                                 T.LOW_POSTERIOR_ABSTENTION]]], dtype=np.uint8)
    classes = np.array([[[0, 0], [1, 4]], [[-1, -1], [2, -1]]], dtype=np.int32)
    masks = np.zeros((2, 2, 2), dtype=np.int64)
    masks[1, 0, 0] = (1 << 0) | (1 << 4)  # an interval with a BACKGROUND candidate names no row
    masks[1, 0, 1] = (1 << 1) | (1 << 3)  # a stage-2 interval: every class sharing a candidate's local key
    ids, sets = track_members(status, classes, keys, states.classes, masks=masks,
                              stage_two=np.array([[False, False], [False, True]]), anchored=states.anchored)
    assert sets[0] == ()
    assert sets[ids[0, 0, 0]] == (0,)
    assert sets[ids[0, 0, 1]] == (0, 4)  # local key 0 in bin 1 pools classes 0 and 3
    assert sets[ids[0, 1, 0]] == (1, 2)
    assert sets[ids[0, 1, 1]] == ()
    assert sets[ids[1, 0, 0]] == ()
    assert sets[ids[1, 0, 1]] == (0, 1, 2, 4)
    assert sets[ids[1, 1, 0]] == () and sets[ids[1, 1, 1]] == ()
    with pytest.raises(ValueError):
        track_members(status, classes, keys, states.classes)


def test_direct_support_reference(rng):
    states, _ = _states()
    bins = build_bins(states.positions, B.genetic_map(),
                      B.config(max_bin_sites=10, reference_window_max_sites=20, reference_window_min_sites=1))
    paths = rng.integers(0, states.n_states, size=(4, 2, bins.n_bins)).astype(np.int32)
    informative = rng.random((4, states.n_sites)) < 0.3
    support = hmm.direct_support(paths, states.named_alleles, informative, bins.starts, bins.stops,
                                 states.n_classes)
    for n, t, b in np.ndindex(paths.shape):
        state = paths[n, t, b]
        sites = slice(bins.starts[b], bins.stops[b])
        expected = state < states.n_classes and bool(np.any((states.named_alleles[state, sites] >= 0)
                                                            & informative[n, sites]))
        assert support[n, t, b] == expected


def test_released_component_keeps_the_rule_and_zeroes_ineligible_switches():
    case = B.simulated_component(31, n_founders=3, n_samples=6, n_sites=120, depth=2.0, switches=2)
    observed = case.observed.copy()
    observed[5] = False  # a sample without evidence
    config = B.config(max_bin_morgans=0.005, max_bin_sites=10, reference_window_morgans=0.01,
                      reference_window_max_sites=20, reference_window_min_sites=1)
    model = B.fitted_model(case, config, observed=observed)
    decoding = decode_component(case.panel, case.likelihoods, observed, case.evidence_sites, config, B.genetic_map(),
                                model=model, robustness_epsilon=0.01, site_correlation=0.1, batch_samples=6,
                                reverse=False, emission_builder=B.builder(case.cohort), copy_mass=B.COPY_MASS)
    component = release_component(case.panel, decoding, config)
    assert not component.eligible[5] and component.switch_counts[5] == 0
    assert np.all(component.status[5] == T.INELIGIBLE_NO_EVIDENCE)
    # The evidence release at minimum_release_posterior and the published calls at the shared release posterior: a
    # pair below a level at both stages abstains there, one at or above it at stage 1 is released there.
    eligible = component.eligible[:, None]
    for tau, status in ((config.minimum_release_posterior, component.status),
                        (RELEASE_POSTERIOR, component.published_status)):
        status = status.transpose(0, 2, 1)
        failed = (decoding.qf < tau) & (decoding.qaf < tau) & eligible
        assert np.all(status[failed] == T.LOW_POSTERIOR_ABSTENTION)
        passed = (decoding.qf >= tau) & eligible
        assert np.any(passed) and not np.any(status[passed] == T.LOW_POSTERIOR_ABSTENTION)
    # Every published call is an evidence call.
    published = component.published_status != T.LOW_POSTERIOR_ABSTENTION
    assert not np.any(published & (component.status == T.LOW_POSTERIOR_ABSTENTION))
    np.testing.assert_array_equal(component.direct, decoding.support & (component.classes >= 0))
    named = component.status == T.SINGLETON_NAMED
    for n, t, b in zip(*np.nonzero(named)):
        assert component.member_sets[component.member_ids[n, t, b]] == (component.labels[n, t, b],)
