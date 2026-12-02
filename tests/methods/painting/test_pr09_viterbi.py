"""PR09: chain Viterbi with the stated tie rule under both traceback conventions (scalar and read-state search)."""

import itertools
import math

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import fidelity, read_decode
from haplotype_reconstruction.science.painting.read_chain import read_viterbi_kernel, track_pair_maps
from haplotype_reconstruction.science.painting.read_factor import swap_classes
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr09")

# Path scores are sums of ~10 log terms: 1e-8 nats is far above rounding and far below the tie quantum's scale of
# meaningful score differences.
SCORE_ATOL = 1e-8


def _inputs(seed, capable, n_samples=3, n_bins=8, spread=4.0):
    rng = np.random.default_rng(seed)
    n_labels = len(capable)
    raw = rng.normal(0.0, spread, size=(n_samples, n_labels * n_labels, n_bins))
    raw = 0.5 * (raw + raw.reshape(n_samples, n_labels, n_labels, n_bins).swapaxes(1, 2).reshape(raw.shape))
    theta = B.random_transition(rng, n_labels, n_bins - 1, low=0.02)  # reset process, random destination law
    return raw, theta


CAPABLE = [np.array([1, 1, 0]), np.array([1, 0, 1, 0]), np.array([0, 0, 0])]


@pytest.mark.parametrize("capable", CAPABLE, ids=lambda c: "".join(map(str, c)))
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_both_conventions_reach_the_exact_maximum(capable, seed):
    raw, theta = _inputs(seed, capable)
    a, b = 0.04, 0.3
    tracks = fidelity.track_states(capable)
    states = fidelity.viterbi_track_states(fidelity.structured_emissions(raw, tracks), tracks, capable, *B.chain_args(theta, a, b, len(capable)), B.destination_of(theta, len(capable)))
    model = B.chain_model(theta, a, b, len(capable))
    for sample in range(raw.shape[0]):
        best = B.dense_viterbi_score(raw[sample], capable, theta, a, b)
        # The default convention's track-state path is an exact maximum of the path score.
        np.testing.assert_allclose(B.dense_path_score(raw[sample], capable, theta, a, b, states[sample]), best,
                                   rtol=0, atol=SCORE_ATOL)
        for reverse in (False, True):
            labels = fidelity.label_paths(raw[sample : sample + 1], model, capable, reverse=reverse)[0]
            np.testing.assert_allclose(B.label_path_score_max(raw[sample], capable, theta, a, b, labels), best,
                                       rtol=0, atol=SCORE_ATOL)


def _ambiguous_stretch(n_bins=8, low=-20.0):
    """One sample: one track on BACKGROUND (label 2) throughout, the other on label 0 in bins 0-1 and label 1 in
    bins 6-7; bins 2-5 cannot tell 0 from 1, so the switch can sit at any of edges 1|2 .. 5|6 with equal score."""
    n_labels = 3
    raw = np.full((1, n_labels * n_labels, n_bins), low)
    for bin_index in range(n_bins):
        good = [0] if bin_index < 2 else [1] if bin_index >= 6 else [0, 1]
        for label in good:
            raw[0, label * n_labels + 2, bin_index] = 0.0
            raw[0, 2 * n_labels + label, bin_index] = 0.0
    return raw


def test_equal_score_switch_placements_follow_the_traceback_convention():
    raw = _ambiguous_stretch()
    capable = np.zeros(3, dtype=np.int64)
    model = B.chain_model(np.full(7, 0.05), 0.05, 0.3, len(capable))
    switch_edges = {}
    for reverse in (False, True):
        labels = fidelity.label_paths(raw, model, capable, reverse=reverse)[0]
        moving = 0 if np.any(labels[0] != 2) else 1
        assert np.all(labels[1 - moving] == 2)
        changes = np.flatnonzero(np.diff(labels[moving]) != 0)
        # Ties prefer fewer track changes: one switch, never extra ones.
        assert len(changes) == 1
        switch_edges[reverse] = int(changes[0])
    # The default traceback keeps the later label as far left as the tie allows; the mirrored convention the
    # earlier label as far right: the two conventions mark the ends of the stretch (edges 1|2 and 5|6).
    assert switch_edges == {False: 1, True: 5}


def test_flat_evidence_ties_take_the_declared_final_state():
    # No evidence and no error states: every path that never switches ties. The default convention takes the
    # smallest final index, the mirrored convention the largest.
    capable = np.zeros(4, dtype=np.int64)
    raw = np.zeros((1, 16, 6))
    model = B.chain_model(np.full(5, 0.1), 0.05, 0.3, len(capable))
    forward = fidelity.label_paths(raw, model, capable, reverse=False)[0]
    mirrored = fidelity.label_paths(raw, model, capable, reverse=True)[0]
    np.testing.assert_array_equal(forward, np.zeros((2, 6), dtype=np.int32))
    np.testing.assert_array_equal(mirrored, np.full((2, 6), 3, dtype=np.int32))


# ------------------------------------------------------------------------------------------------ read-state search


def _identity_read_batch(raw, minor=0):
    n_samples, n_pairs, n_bins = raw.shape
    n_labels = int(round(math.sqrt(n_pairs)))
    classes = 2 * minor + 3
    unordered = n_labels * (n_labels + 1) // 2
    read = np.broadcast_to(np.eye(classes, dtype=np.float32), (n_samples, unordered, n_bins, classes, classes))
    return read_decode.ReadEmissions(
        raw=raw,
        read=np.ascontiguousarray(read),
        read_log=np.zeros((n_samples, unordered, n_bins)),
        initial=np.full((n_samples, classes), 1.0 / classes),
        minor=minor,
    )


@pytest.mark.parametrize("capable", CAPABLE[:2], ids=lambda c: "".join(map(str, c)))
@pytest.mark.parametrize("seed", [4, 5])
def test_read_state_without_read_evidence_is_the_scalar_chain(capable, seed):
    # Identity read operators carry no information: the read-state forward-backward is the scalar chain, and its
    # path search returns an exact maximum of the scalar path score in both conventions.
    raw, theta = _inputs(seed, capable, n_samples=2, n_bins=6)
    a, b = 0.04, 0.3
    batch = _identity_read_batch(raw)
    tracks = fidelity.track_states(capable)
    eligible = np.ones(raw.shape[0], bool)
    scalar = fidelity.chain_statistics(fidelity.structured_emissions(raw, tracks), tracks, capable,
                                       *B.chain_args(theta, a, b, len(capable)), eligible, B.destination_of(theta, len(capable)), want_masses=True)
    carried = read_decode.chain_statistics(batch, tracks, capable, *B.chain_args(theta, a, b, len(capable)), eligible, B.destination_of(theta, len(capable)), want_masses=True)
    np.testing.assert_allclose(carried[9], scalar[9], rtol=1e-9, atol=1e-7)  # float32 operators: 1e-7 nats
    np.testing.assert_allclose(carried[10], scalar[10], rtol=0, atol=1e-6)
    model = B.chain_model(theta, a, b, len(capable))
    for reverse in (False, True):
        labels = read_decode.label_paths(batch, model, capable, reverse=reverse)
        for sample in range(raw.shape[0]):
            best = B.dense_viterbi_score(raw[sample], capable, theta, a, b)
            np.testing.assert_allclose(B.label_path_score_max(raw[sample], capable, theta, a, b, labels[sample]),
                                       best, rtol=0, atol=1e-6)


def _two_bin_operands(seed, n_labels=3, classes=3):
    rng = np.random.default_rng(seed)
    capable = np.zeros(n_labels, dtype=np.int64)
    tracks = fidelity.track_states(capable)
    pairs, swap = track_pair_maps(tracks.labels, tracks.labels, n_labels)
    unordered = n_labels * (n_labels + 1) // 2
    emissions = rng.normal(0.0, 1.5, size=(1, n_labels * n_labels, 2))
    emissions = 0.5 * (emissions + emissions.reshape(1, n_labels, n_labels, 2).swapaxes(1, 2).reshape(emissions.shape))
    read = rng.uniform(0.01, 1.0, size=(1, unordered, 2, classes, classes)).astype(np.float32)
    logs = rng.normal(0.0, 0.5, size=(1, unordered, 2))
    initial = rng.dirichlet(np.ones(classes))[None, :]
    table, fid, share = B.chain_args(np.array([0.3]), 0.05, 0.3, n_labels)
    operands = (emissions, read, logs, pairs, swap, swap_classes((classes - 3) // 2), initial, tracks.labels,
                tracks.fidelity, tracks.error_of, capable, fidelity.initial_log(tracks, capable, share, B.destination_of(table, n_labels)), table,
                fid, share, 1e-8)
    return operands


def _exact_scores(operands, n_labels):
    emissions, read, logs, pairs, swap, perm, initial = operands[:7]
    stay, move = operands[12][0, 0, 0], operands[12][0, 1, 0]  # the uniform destination law's stay and move
    scores = {}
    n_pairs = n_labels * n_labels
    for source, target in itertools.product(range(n_pairs), repeat=2):
        matrices = []
        for bin_index, state in enumerate((source, target)):
            matrix = read[0, pairs[state], bin_index].astype(float)
            matrices.append(matrix[np.ix_(perm, perm)] if swap[state] else matrix)
        mass = float(initial[0] @ matrices[0] @ matrices[1] @ np.ones(len(perm)))
        transition = (stay if source // n_labels == target // n_labels else move) * (
            stay if source % n_labels == target % n_labels else move
        )
        scores[(source, target)] = (emissions[0, source, 0] + emissions[0, target, 1] + logs[0, pairs[source], 0]
                                    + logs[0, pairs[target], 1] + math.log(mass * transition))
    return scores


@pytest.mark.parametrize("seed", range(6))
def test_read_state_search_offers_at_least_one_class_share_of_the_peak(seed):
    # Over two bins the traceback scores every retained prefix exactly, and each destination's offered prefix
    # carries at least 1/D of the best prefix mass (D read classes): the decoded path's marginal score is within
    # log D of the global marginal optimum (the search is conditional and need not reach it).
    n_labels, classes = 3, 3
    operands = _two_bin_operands(seed, n_labels, classes)
    scores = _exact_scores(operands, n_labels)
    path = read_viterbi_kernel(*operands, False)[0]
    decoded = (int(path[0, 0]) * n_labels + int(path[1, 0]), int(path[0, 1]) * n_labels + int(path[1, 1]))
    assert scores[decoded] >= max(scores.values()) - math.log(classes) - 1e-6
