"""PR13 (4.36): the published calls, the release rule at the shared release posterior beside the evidence release."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.painting import ComponentPainting, Painting, TrackStatus as T
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.release import release_tracks, track_members
from haplotype_reconstruction.science.painting.run import _published_release
from haplotype_reconstruction.science.painting.states import build_bins
from haplotype_reconstruction.science.painting.transitions import PaintingTransitions
from haplotype_reconstruction.science.shared.parameters import RELEASE_POSTERIOR
from tests.methods.painting import _builders as B
from tests.methods.painting.test_pr13_release_rule import _states

pytestmark = pytest.mark.method_unit("pr13")

EVIDENCE = 0.9


def _decoding():
    """Four samples, two bins (classes as in test_pr13_release_rule._states: class 3 shares local key 0 with class 0 in
    bin 1). Posteriors are chosen with clear margins around both levels."""
    states, keys = _states()
    paths = np.array([[[0, 0], [1, 1]],     # s0: bin 0 between the levels, bin 1 above both
                      [[3, 3], [1, 1]],     # s1: bin 1 stage 1 at the evidence level, stage 2 at the budget
                      [[0, 0], [1, 1]],     # s2: ineligible
                      [[0, 0], [1, 1]]],    # s3: track 0 a switch interval {0, 3}
                     dtype=np.int32)
    masks = np.left_shift(np.int64(1), paths.astype(np.int64))
    masks[3, 0, :] |= 1 << 3
    qf = np.array([[0.95, 0.9995], [0.5, 0.95], [0.5, 0.5], [0.9995, 0.95]])
    qaf = np.array([[0.95, 0.9995], [0.5, 0.9995], [0.5, 0.5], [0.9995, 0.95]])
    decoding = SimpleNamespace(paths=paths, eligible=np.array([True, True, False, True]), qf=qf, qaf=qaf,
                               local_keys=keys, support=np.ones(paths.shape, dtype=bool), masks=masks)
    return states, decoding


def _release(states, decoding, tau):
    labels, classes, status = release_tracks(states, decoding.paths, decoding.eligible, decoding.qf, decoding.qaf,
                                             decoding.local_keys, decoding.support, tau, masks=decoding.masks)
    ids, sets = track_members(status, classes, decoding.local_keys, states.classes, masks=decoding.masks,
                              stage_two=decoding.qf < tau, anchored=states.anchored)
    return labels, classes, status, ids, sets


def _component(states, decoding):
    labels, classes, status, ids, sets = _release(states, decoding, EVIDENCE)
    published, published_ids, merged = _published_release(states, decoding, sets)
    bins = build_bins(states.positions, B.genetic_map(),
                      B.config(max_bin_sites=10, reference_window_max_sites=20, reference_window_min_sites=1))
    return ComponentPainting(
        states=states, bins=bins,
        transitions=PaintingTransitions(states.n_states, np.full(1, 0.1), np.full(states.n_states, 0.2),
                                        site_correlation=0.0),
        local_keys=decoding.local_keys, eligible=decoding.eligible, labels=labels, classes=classes, status=status,
        direct=decoding.support & (classes >= 0), member_ids=ids, member_sets=merged,
        switch_counts=np.zeros(4, dtype=np.int64), paths=decoding.paths.astype(np.int8),
        published_status=published, published_member_ids=published_ids,
    ), (labels, classes, status, ids, sets)


def test_published_view_is_the_release_rule_at_the_shared_posterior():
    states, decoding = _decoding()
    component, evidence = _component(states, decoding)
    labels, classes, status, ids, sets = _release(states, decoding, RELEASE_POSTERIOR)
    view = component.published_view()
    np.testing.assert_array_equal(view.status, status)
    np.testing.assert_array_equal(view.labels, labels)
    np.testing.assert_array_equal(view.classes, classes)
    np.testing.assert_array_equal(view.direct, decoding.support & (classes >= 0))
    for n, t, b in np.ndindex(status.shape):
        assert view.member_sets[view.member_ids[n, t, b]] == sets[ids[n, t, b]]
    # The cases: s0 bin 0 abstains only at the budget; s1 bin 1 track 0 is demoted to its local key (stage 2) and
    # track 1 keeps its stage-1 class; s3 track 0 is an interval at both levels in bin 0 and at the evidence level
    # alone in bin 1.
    assert evidence[2][0, 0, 0] == T.SINGLETON_NAMED and view.status[0, 0, 0] == T.LOW_POSTERIOR_ABSTENTION
    assert evidence[2][1, 0, 1] == T.SINGLETON_NAMED and view.status[1, 0, 1] == T.LOCAL_ALLELE_EQUIVALENCE
    assert view.classes[1, 0, 1] == decoding.local_keys[1, 3] and view.labels[1, 0, 1] == -1
    assert view.member_sets[view.member_ids[1, 0, 1]] == (0, 4)
    assert view.status[1, 1, 1] == T.POOLED_EQUIVALENCE and view.classes[1, 1, 1] == 1
    assert view.status[3, 0, 0] == T.SWITCH_INTERVAL and view.status[3, 0, 1] == T.LOW_POSTERIOR_ABSTENTION
    assert evidence[2][3, 0, 1] == T.SWITCH_INTERVAL
    assert np.all(view.status[2] == T.INELIGIBLE_NO_EVIDENCE)


def test_the_evidence_release_and_its_member_ids_are_unchanged():
    states, decoding = _decoding()
    component, (labels, classes, status, ids, sets) = _component(states, decoding)
    np.testing.assert_array_equal(component.status, status)
    np.testing.assert_array_equal(component.member_ids, ids)
    assert component.member_sets[: len(sets)] == sets  # published-only sets are appended
    painting = Painting(contig="c", sample_ids=("a", "b", "c", "d"), components=(component,), label_continuity=(),
                        parameters=PaintingParameters(), robustness_epsilon=0.01, emission_divisor=1.0,
                        path_divisor=4.0)
    published = painting.published()
    assert published.components[0].published_status is None
    np.testing.assert_array_equal(published.components[0].status, component.published_view().status)


def test_a_product_without_published_calls_publishes_its_release():
    states, decoding = _decoding()
    component, _ = _component(states, decoding)
    from dataclasses import replace

    bare = replace(component, published_status=None, published_member_ids=None)
    assert bare.published_view() is bare


def test_the_evidence_level_is_at_most_the_shared_posterior():
    assert PaintingParameters().minimum_release_posterior == EVIDENCE  # exact: the declared default
    with pytest.raises(SettingsError):
        PaintingParameters(minimum_release_posterior=0.9999)
    with pytest.raises(SettingsError):
        PaintingParameters(minimum_release_posterior=0.4)
    PaintingParameters(minimum_release_posterior=RELEASE_POSTERIOR)
