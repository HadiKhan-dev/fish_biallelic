"""PR06: class x fidelity copying chain; PR07: exact scaled forward-backward (statistics, label-pair masses).

The chain is checked against a dense reference written from the documented model (tests.methods.painting._builders:
explicit S' x S' track transitions, their Kronecker product for the ordered pair, the stationary initial law)."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import fidelity
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr06", "pr07")

# Log-likelihoods are sums over ~10 bins of scaled logs: 1e-10 relative / 1e-9 nats absolute is far above rounding
# and far below any meaningful likelihood difference; posterior masses compare at 1e-10 absolute.
LL_RTOL, LL_ATOL, MASS_ATOL = 1e-10, 1e-9, 1e-10


def _inputs(seed, capable, n_samples=3, n_bins=9, spread=3.0):
    rng = np.random.default_rng(seed)
    n_labels = len(capable)
    raw = rng.normal(0.0, spread, size=(n_samples, n_labels * n_labels, n_bins))
    raw = 0.5 * (raw + raw.reshape(n_samples, n_labels, n_labels, n_bins).swapaxes(1, 2).reshape(raw.shape))
    theta = B.random_transition(rng, n_labels, n_bins - 1)  # reset process with a random destination law
    return raw, theta


CAPABLE = [
    np.array([1, 1, 0]),  # two anchored classes and BACKGROUND
    np.array([1, 0, 1, 0]),  # an unanchored class (no error state)
    np.array([0, 0, 0]),  # no error states at all
    np.array([1, 1, 1, 1, 0]),
]


def test_track_state_layout():
    capable = np.array([1, 0, 1, 0])
    tracks = fidelity.track_states(capable)
    # The S faithful states (index = label), then one error state per anchored class in label order.
    np.testing.assert_array_equal(tracks.labels, [0, 1, 2, 3, 0, 2])
    np.testing.assert_array_equal(tracks.fidelity, [0, 0, 0, 0, 1, 1])
    # An error track emits as BACKGROUND (the last label): panel mismatch, not an extra founder.
    np.testing.assert_array_equal(tracks.emission, [0, 1, 2, 3, 3, 3])
    np.testing.assert_array_equal(tracks.error_of, [4, -1, 5, -1])


def test_initial_law_is_the_stationary_fidelity_law():
    capable = np.array([1, 0, 1, 0])
    tracks = fidelity.track_states(capable)
    error = 0.02 / (0.02 + 0.3)  # the stationary error share
    destination = np.array([0.3, 0.25, 0.4, 0.05])  # BACKGROUND last
    initial = fidelity.initial_log(tracks, capable, error, destination)
    np.testing.assert_allclose(
        initial, np.log([1 - error, 1.0, 1 - error, 1.0, error, error]) + np.log(destination[tracks.labels]),
        rtol=1e-9, atol=1e-10,
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_structured_emissions_route_error_tracks_to_background(reverse, rng):
    capable = np.array([1, 0, 1, 0])
    tracks = fidelity.track_states(capable)
    raw = rng.normal(size=(2, 16, 5))
    expanded = fidelity.structured_emissions(raw, tracks, reverse=reverse)
    source = raw[:, :, ::-1] if reverse else raw
    n = tracks.n_track
    for first in range(n):
        for second in range(n):
            pair = tracks.emission[first] * 4 + tracks.emission[second]
            # Exact: a copy.
            np.testing.assert_array_equal(expanded[:, first * n + second], source[:, pair])


@pytest.mark.parametrize("capable", CAPABLE, ids=lambda c: "".join(map(str, c)))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_backward_matches_dense_reference(capable, seed):
    raw, theta = _inputs(seed, capable)
    a, b = 0.03, 0.25
    tracks = fidelity.track_states(capable)
    out = fidelity.chain_statistics(
        fidelity.structured_emissions(raw, tracks), tracks, capable, *B.chain_args(theta, a, b, len(capable)),
        np.ones(raw.shape[0], bool), B.destination_of(theta, len(capable)),
        want_masses=True, label_masses=True, bin_likelihood=True,
    )
    changes, log_likelihood, masses, bin_terms = out[0], out[9], out[10], out[11]
    n_labels = len(capable)
    width = n_labels * n_labels
    labels, fids = tracks.labels, tracks.fidelity
    first_label, second_label = np.repeat(labels, len(labels)), np.tile(labels, len(labels))
    faithful_pair = np.repeat(fids == 0, len(labels)) & np.tile(fids == 0, len(labels))
    for sample in range(raw.shape[0]):
        ll, posterior, expected_changes = B.dense_forward_backward(raw[sample], capable, theta, a, b)
        np.testing.assert_allclose(log_likelihood[sample], ll, rtol=LL_RTOL, atol=LL_ATOL)
        np.testing.assert_allclose(bin_terms[sample].sum(), log_likelihood[sample], rtol=LL_RTOL, atol=LL_ATOL)
        np.testing.assert_allclose(changes[sample], expected_changes, rtol=0, atol=MASS_ATOL)
        pair_index = first_label * n_labels + second_label
        faithful = np.zeros((width, raw.shape[2]))
        every = np.zeros((width, raw.shape[2]))
        np.add.at(faithful, pair_index[faithful_pair], posterior.T[faithful_pair])
        np.add.at(every, pair_index, posterior.T)
        np.testing.assert_allclose(masses[sample, :width], faithful, rtol=0, atol=MASS_ATOL)
        np.testing.assert_allclose(masses[sample, width:], every, rtol=0, atol=MASS_ATOL)
        # Label-pair masses over all fidelity states are a distribution in every bin.
        np.testing.assert_allclose(masses[sample, width:].sum(axis=0), 1.0, rtol=0, atol=1e-10)
        assert np.all(masses[sample] >= -1e-10)


def test_dense_reference_rows_are_stochastic():
    # Guard on the reference itself: each track's transition is a probability law over the next track state.
    matrix, _, _ = B.dense_track_transition(np.array([1, 0, 1, 0]), 0.2, 0.05, 0.4)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, rtol=0, atol=1e-10)


def test_emission_masses_map_error_tracks_to_background():
    capable = np.array([1, 1, 0])
    raw, theta = _inputs(4, capable)
    tracks = fidelity.track_states(capable)
    emissions = fidelity.structured_emissions(raw, tracks)
    eligible = np.ones(raw.shape[0], bool)
    *_, labelled = fidelity.chain_statistics(emissions, tracks, capable, *B.chain_args(theta, 0.03, 0.25, len(capable)), eligible, B.destination_of(theta, len(capable)),
                                             want_masses=False, emission_masses=True)
    n_labels = 3
    for sample in range(raw.shape[0]):
        _, posterior, _ = B.dense_forward_backward(raw[sample], capable, theta, 0.03, 0.25)
        emission_label = tracks.emission
        index = np.repeat(emission_label, len(emission_label)) * n_labels + np.tile(emission_label,
                                                                                     len(emission_label))
        expected = np.zeros((n_labels * n_labels, raw.shape[2]))
        np.add.at(expected, index, posterior.T)
        np.testing.assert_allclose(labelled[sample], expected, rtol=0, atol=MASS_ATOL)


def test_samples_are_independent_and_ineligible_samples_are_empty():
    capable = np.array([1, 0, 1, 0])
    raw, theta = _inputs(5, capable, n_samples=4)
    tracks = fidelity.track_states(capable)
    emissions = fidelity.structured_emissions(raw, tracks)
    eligible = np.array([True, False, True, True])
    batch = fidelity.chain_statistics(emissions, tracks, capable, *B.chain_args(theta, 0.03, 0.25, len(capable)), eligible, B.destination_of(theta, len(capable)), want_masses=True)
    alone = fidelity.chain_statistics(emissions[2:3], tracks, capable, *B.chain_args(theta, 0.03, 0.25, len(capable)), np.ones(1, bool), B.destination_of(theta, len(capable)),
                                      want_masses=True)
    for index in (0, 9, 10):
        # A sample's arithmetic does not depend on the other samples of its batch (same kernel, same order).
        np.testing.assert_allclose(batch[index][2], alone[index][0], rtol=1e-9, atol=1e-10)
    assert batch[9][1] == 0.0 and np.all(batch[0][1] == 0.0) and np.all(batch[10][1] == 0.0)


def test_scaling_is_consistent_across_bins():
    # Adding a constant to every pair emission of one bin shifts the log-likelihood by that constant and leaves the
    # posterior masses unchanged (each step is scaled consistently).
    capable = np.array([1, 0, 1, 0])
    raw, theta = _inputs(6, capable, n_samples=1)
    tracks = fidelity.track_states(capable)
    eligible = np.ones(1, bool)
    base = fidelity.chain_statistics(fidelity.structured_emissions(raw, tracks), tracks, capable,
                                     *B.chain_args(theta, 0.05, 0.3, len(capable)), eligible, B.destination_of(theta, len(capable)), want_masses=True)
    shifted = raw.copy()
    shifted[:, :, 4] += 250.0
    moved = fidelity.chain_statistics(fidelity.structured_emissions(shifted, tracks), tracks, capable,
                                      *B.chain_args(theta, 0.05, 0.3, len(capable)), eligible, B.destination_of(theta, len(capable)), want_masses=True)
    np.testing.assert_allclose(moved[9][0] - base[9][0], 250.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(moved[10], base[10], rtol=0, atol=1e-10)
    np.testing.assert_allclose(moved[0], base[0], rtol=0, atol=1e-10)


@pytest.mark.parametrize("reverse", [False, True])
def test_decoded_labels_never_include_error_states(reverse):
    capable = np.array([1, 1, 0])
    raw, theta = _inputs(7, capable)
    model = B.chain_model(theta, 0.05, 0.3, len(capable))
    paths = fidelity.label_paths(raw, model, capable, reverse=reverse)
    assert paths.shape == (raw.shape[0], 2, raw.shape[2])
    assert paths.min() >= 0 and paths.max() < len(capable)
