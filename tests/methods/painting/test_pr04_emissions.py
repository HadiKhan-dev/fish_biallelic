"""PR04: tempered binned emissions (robust site emission, informative sites, design effect, windows, packing)."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import emissions
from haplotype_reconstruction.science.painting.parameters import INFORMATIVE_SPREAD
from haplotype_reconstruction.science.painting.states import build_bins, build_states
from haplotype_reconstruction.stages.painting.tasks import windowed_emissions
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr04")

# Sums of tens of site logs: 1e-10 relative / 1e-9 nats absolute is far above reduction-order rounding and far below
# any meaningful emission difference (fractions of a nat).
RTOL, ATOL = 1e-10, 1e-9


def _component(seed, n_founders=3, n_samples=5, n_sites=90, depth=2.0):
    rng = np.random.default_rng(seed)
    inference = rng.integers(0, 2, size=(n_founders, n_sites)).astype(np.int8)
    inference[rng.random(inference.shape) < 0.1] = -1
    inference[1, :12] = inference[0, :12]
    inference[0, np.all(inference < 0, axis=0)] = 0  # every site selected: the arrays share one site axis
    dosage = rng.integers(0, 3, size=(n_samples, n_sites))
    gl, observed = B.likelihoods_from_dosage(rng, dosage, depth)
    gl[0, 5] = 1.0 / 3.0  # an observed but flat row: not informative
    observed[0, 5] = True
    states = build_states(np.arange(n_sites) + 1, inference, np.ones(n_sites, dtype=bool))
    cohort = rng.uniform(0.05, 0.45, size=(n_samples, n_sites, 2))
    return states, gl, observed, cohort


def _mixed(gl, cohort, epsilon):
    q0, q2 = cohort[..., 0], cohort[..., 1]
    q1 = np.maximum(0.0, 1.0 - q0 - q2)
    background = q0 * gl[..., 0] + q1 * gl[..., 1] + q2 * gl[..., 2]
    return (1.0 - epsilon) * gl + epsilon * background[..., None]


def _grid(positions, fine=10, reference=30, **extra):
    config = B.config(max_bin_sites=fine, reference_window_max_sites=reference, reference_window_min_sites=1, **extra)
    return config, build_bins(positions, B.genetic_map(), config)


def _reference(states, gl, observed, cohort, starts, stops, part_bins, bin_starts, window_index, epsilon, r,
               floor=-50.0):
    """float64[N, S*S, P]: the documented emission, written out per sample, pair and part."""
    mixed = _mixed(gl, cohort, epsilon)
    n_samples = gl.shape[0]
    n_classes = states.n_classes
    n_states = n_classes + 1
    alt = states.alt_probability()
    background = states.background_frequency
    informative = observed & (gl.max(axis=2) - gl.min(axis=2) > INFORMATIVE_SPREAD)
    # n_w: informative sites of the sample over the whole reference window of each bin.
    window_index = np.asarray(window_index, dtype=np.int64)
    n_windows = int(window_index[-1]) + 1 if len(window_index) else 0
    window_starts = np.array([bin_starts[int(np.flatnonzero(window_index == w)[0])] for w in range(n_windows)],
                             dtype=np.int64)
    window_stops = np.r_[window_starts[1:], gl.shape[1]]
    n_window = np.stack([informative[:, a:b].sum(axis=1) for a, b in zip(window_starts, window_stops)], axis=1)
    out = np.zeros((n_samples, n_states * n_states, len(starts)))
    for x in range(n_states):
        qx = background if x == n_classes else alt[x]
        for y in range(n_states):
            qy = background if y == n_classes else alt[y]
            if x == y and x < n_classes:
                p = np.stack((1 - qx, np.zeros_like(qx), qx), axis=1)
            else:
                p0, p2 = (1 - qx) * (1 - qy), qx * qy
                p = np.stack((p0, 1 - p0 - p2, p2), axis=1)
            likelihood = np.einsum("nlg,lg->nl", mixed, p)
            site = np.log(np.maximum(likelihood, math.exp(floor))) - max(math.log(1 / 3), floor)
            site = np.where(observed, site, 0.0)
            for part, (a, b) in enumerate(zip(starts, stops)):
                design = 1.0 + np.maximum(n_window[:, window_index[part_bins[part]]] - 1, 0) * r
                out[:, x * n_states + y, part] = site[:, a:b].sum(axis=1) / design
    return out, informative


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("epsilon", [0.0, 0.05])
@pytest.mark.parametrize("r", [0.0, 0.1])
def test_tempered_emissions_match_reference(seed, epsilon, r):
    states, gl, observed, cohort = _component(seed)
    config, bins = _grid(states.positions, 10, 30)
    raw, flags, informative = emissions.tempered_emissions(
        gl, observed, states.site_indices, slice(None), states.alt_probability(), states.background_frequency,
        bins.starts, bins.stops, config, cohort=cohort, robustness_epsilon=epsilon, site_correlation=r,
        window_index=bins.window_index,
    )
    expected, expected_informative = _reference(
        states, gl, observed, cohort, bins.starts, bins.stops, np.arange(bins.n_bins), bins.starts,
        bins.window_index, epsilon, r,
    )
    np.testing.assert_allclose(raw, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(flags, observed)
    np.testing.assert_array_equal(informative, expected_informative)
    assert not informative[0, 5]  # the flat observed row
    # Ordered pairs (a, b) and (b, a) carry one value (stored once for both).
    n_states = states.n_states
    square = raw.reshape(raw.shape[0], n_states, n_states, -1)
    np.testing.assert_array_equal(square, np.swapaxes(square, 1, 2))


def test_unobserved_cells_are_neutral():
    states, gl, observed, cohort = _component(5)
    config, bins = _grid(states.positions, 10, 30)
    arguments = (states.site_indices, slice(None), states.alt_probability(), states.background_frequency,
                 bins.starts, bins.stops, config)
    first, _, _ = emissions.tempered_emissions(gl, observed, *arguments, cohort=cohort, robustness_epsilon=0.0,
                                               site_correlation=0.1, window_index=bins.window_index)
    changed = gl.copy()
    changed[~observed] = [1.0, 0.0, 0.0]  # whatever an unobserved cell holds, it carries no evidence
    second, _, _ = emissions.tempered_emissions(changed, observed, *arguments, cohort=cohort, robustness_epsilon=0.0,
                                                site_correlation=0.1, window_index=bins.window_index)
    # Exact: the same observed sites in the same order.
    np.testing.assert_array_equal(first, second)
    # A sample without observations has zero emissions for every pair.
    none = np.zeros_like(observed)
    third, _, informative = emissions.tempered_emissions(gl, none, *arguments, cohort=cohort,
                                                         robustness_epsilon=0.0, site_correlation=0.1,
                                                         window_index=bins.window_index)
    assert np.all(third == 0.0) and not informative.any()


def test_discordant_site_is_floored():
    # One class called ALT everywhere and a sample whose reads say REF homozygote with certainty.
    states = build_states(np.arange(4) + 1, np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=np.int8), np.ones(4, bool))
    gl = np.zeros((1, 4, 3))
    gl[..., 0] = 1.0
    observed = np.ones((1, 4), dtype=bool)
    config, bins = _grid(states.positions, 4, 4, emission_log_floor=-20.0)
    raw, _, _ = emissions.tempered_emissions(
        gl, observed, states.site_indices, slice(None), states.alt_probability(), states.background_frequency,
        bins.starts, bins.stops, config, cohort=B.flat_cohort(1, 4), robustness_epsilon=0.0, site_correlation=0.0,
        window_index=bins.window_index,
    )
    n_states = states.n_states
    # Pair (0, 0): ALT homozygote predicted, likelihood 0 at four sites -> four floors, centred by log(1/3).
    np.testing.assert_allclose(raw[0, 0, 0], 4 * (-20.0 + math.log(3.0)), rtol=1e-9)
    # Pair (1, 1): REF homozygote, likelihood 1 -> log 3 per site.
    np.testing.assert_allclose(raw[0, 1 * n_states + 1, 0], 4 * math.log(3.0), rtol=1e-9)


@pytest.mark.parametrize("r", [0.0, 0.25])
def test_parts_keep_the_whole_window_design_effect(r):
    states, gl, observed, cohort = _component(7)
    config, bins = _grid(states.positions, 10, 30)
    # Split every bin at an inner site (as label continuity does at link points).
    cuts = bins.starts + 4
    part_starts = np.ravel(np.column_stack((bins.starts, cuts)))
    part_stops = np.ravel(np.column_stack((cuts, bins.stops)))
    part_bins = np.repeat(np.arange(bins.n_bins), 2)
    arguments = (gl, observed, states.site_indices, slice(None), states.alt_probability(),
                 states.background_frequency, bins.starts, bins.stops, config)
    parts, _, _ = emissions.tempered_emissions(*arguments, cohort=cohort, robustness_epsilon=0.0,
                                               site_correlation=r, parts=(part_starts, part_stops, part_bins),
                                               window_index=bins.window_index)
    whole, _, _ = emissions.tempered_emissions(*arguments, cohort=cohort, robustness_epsilon=0.0, site_correlation=r,
                                               window_index=bins.window_index)
    expected, _ = _reference(states, gl, observed, cohort, part_starts, part_stops, part_bins, bins.starts,
                             bins.window_index, 0.0, r)
    np.testing.assert_allclose(parts, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(parts[:, :, 0::2] + parts[:, :, 1::2], whole, rtol=RTOL, atol=ATOL)


def test_design_effect_and_confidence_scale():
    states, gl, observed, cohort = _component(9)
    config, bins = _grid(states.positions, 10, 30)
    # Variable bins-per-window layout (e.g. 2, 4, 3 fine bins across 3 windows) exercises window_index directly.
    variable_window_index = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    arguments = (gl, observed, states.site_indices, slice(None), states.alt_probability(),
                 states.background_frequency, bins.starts, bins.stops, config)
    path, _, informative = emissions.tempered_emissions(*arguments, cohort=cohort, robustness_epsilon=0.02,
                                                        site_correlation=0.05, window_index=variable_window_index)
    confident, _, _ = emissions.tempered_emissions(*arguments, cohort=cohort, robustness_epsilon=0.02,
                                                   site_correlation=0.4, window_index=variable_window_index)
    untempered, _, _ = emissions.tempered_emissions(*arguments, cohort=cohort, robustness_epsilon=0.02,
                                                    site_correlation=0.0, window_index=variable_window_index)
    design = emissions.design_effect(gl, observed, bins.starts, 0.4, variable_window_index)
    counts = np.add.reduceat(informative.astype(np.int64), bins.starts, axis=1)
    w_bin_starts = emissions.window_bin_starts(variable_window_index)
    window_counts = np.add.reduceat(counts, w_bin_starts, axis=1)[:, variable_window_index]
    np.testing.assert_allclose(design, 1.0 + np.maximum(window_counts - 1, 0) * 0.4, rtol=1e-9)
    np.testing.assert_allclose(confident, untempered / design[:, None, :], rtol=RTOL, atol=ATOL)
    # Confidence emissions are the path emissions times (1 + (n - 1) r_path) / (1 + (n - 1) r_confidence).
    scale = emissions.confidence_scale(informative, bins.starts, 0.05, 0.4, variable_window_index)
    np.testing.assert_allclose(path * scale[:, None, :], confident, rtol=RTOL, atol=ATOL)


def test_shared_builds_serve_every_strength():
    states, gl, observed, cohort = _component(11)
    config, bins = _grid(states.positions, 10, 30)
    direct = B.builder(cohort)
    shared = emissions.SharedEmissions(direct, 1 << 30)
    arguments = (gl, observed, states.site_indices, slice(0, 5), states.alt_probability(),
                 states.background_frequency, bins.starts, bins.stops, config)
    for r in (0.0, 0.1, 0.5):
        expected = direct(*arguments, robustness_epsilon=0.01, site_correlation=r, window_index=bins.window_index)
        served = shared(*arguments, robustness_epsilon=0.01, site_correlation=r, window_index=bins.window_index)
        np.testing.assert_allclose(served[0], expected[0], rtol=RTOL, atol=ATOL)
        np.testing.assert_array_equal(served[2], expected[2])
    assert shared.builds == 1 and shared.served == 3


@pytest.mark.parametrize("window_bytes, sample_tile", [(1, 1), (1, 2), (10_000, 3), (64 << 20, 5)])
def test_storage_windows_and_sample_tiles_preserve_values(window_bytes, sample_tile):
    states, gl, observed, cohort = _component(13, n_sites=100)
    config, bins = _grid(states.positions, 10, 30)
    assert len(np.unique(bins.stops - bins.starts)) > 1  # uneven bin sizes across reference windows
    arguments = (gl, observed, states.site_indices, slice(0, 5), states.alt_probability(),
                 states.background_frequency, bins.starts, bins.stops, config)
    whole = emissions.tempered_emissions(*arguments, cohort=cohort, robustness_epsilon=0.03, site_correlation=0.2,
                                         window_index=bins.window_index)
    windowed = windowed_emissions(*arguments, cohort=cohort, robustness_epsilon=0.03, site_correlation=0.2,
                                  window_bytes=window_bytes, sample_tile=sample_tile, window_index=bins.window_index)
    np.testing.assert_allclose(windowed[0], whole[0], rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(windowed[1], whole[1])
    np.testing.assert_array_equal(windowed[2], whole[2])


def test_packed_upper_triangle_round_trip():
    states, gl, observed, cohort = _component(15)
    config, bins = _grid(states.positions, 10, 30)
    raw, _, _ = emissions.tempered_emissions(
        gl, observed, states.site_indices, slice(None), states.alt_probability(), states.background_frequency,
        bins.starts, bins.stops, config, cohort=cohort, robustness_epsilon=0.0, site_correlation=0.1,
        window_index=bins.window_index,
    )
    n_states = states.n_states
    packed = np.empty((raw.shape[0], n_states * (n_states + 1) // 2, bins.n_bins))
    emissions.pack_emissions(raw, packed, 0, n_states)
    # Exact: stored and read back.
    np.testing.assert_array_equal(emissions.unpack_emissions(packed, n_states), raw)


def test_informative_counts_accumulate_exactly():
    # n_w counts informative sites as integers: a window of 3 bins x 10 sites with every cell informative gives
    # n_w = 30 for each of its bins, and the divisor 1 + 29 r.
    states, gl, observed, cohort = _component(17, depth=40.0)
    gl[:] = [0.98, 0.01, 0.01]
    observed[:] = True
    _, bins = _grid(states.positions, 10, 30)
    design = emissions.design_effect(gl, observed, bins.starts, 0.5, bins.window_index)
    np.testing.assert_array_equal(design, np.full(design.shape, 1.0 + 29 * 0.5))  # exact: small integers
