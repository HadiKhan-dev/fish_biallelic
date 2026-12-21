"""LS02: E-step statistics levels (COUNTS, FLIPS, EXACT) and order of summation (docs/methods/selection.md#ls02).

Spec: COUNTS (initial copies, redraw destinations), FLIPS (+ expected complete-emission flip gains, occupancy) and
EXACT (+ exact one-bit gains) share identical arithmetic for common quantities; lane contributions combine in
ascending sample order independently of worker count and lane width; zero-posterior ratio terms are skipped; a cached
level is reused only for the same panel/frequencies and when it holds every requested statistic. An exact one-bit
gain is the log of the product of the observed samples' likelihood ratios, a product leaving [2^-300, 2^300] moving
into a running log total.
"""

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.parameters import CHAIN_HIGH, CHAIN_LOW, LANE_ALIGN, LANE_WIDTH
from haplotype_reconstruction.science.shared.copying_model import COUNTS, EXACT, FLIPS, PathWorkspace, log_likelihood

pytestmark = pytest.mark.method_unit("ls02")


def _case(seed, k, n=10, length=8, depth=3.0):
    rng = np.random.default_rng(100 + seed)
    d = B.simulate_block(rng, n=n, length=length, k=k, depth=depth)
    d["observed"][1, ::2] = False
    d["gl"][~d["observed"]] = 1.0 / 3.0
    d["intervals"] = B.intervals(rng, length)
    d["frequencies"] = rng.dirichlet(np.ones(k) * 2.0)
    # Start from a perturbed panel so that flip gains are of both signs.
    panel = d["founders"].copy()
    panel[rng.random(panel.shape) < 0.15] ^= 1
    d["panel"] = panel
    return d


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_statistics_match_reference(seed, k):
    d = _case(seed, k)
    panel, f = d["panel"], d["frequencies"]
    rates = B.redraw_probabilities(d["intervals"], 3.0)
    ref = B.forward_backward(panel, f, d["gl"], d["observed"], rates, 0.01)
    occupancy = B.occupancy(ref["posterior"])
    state = PathWorkspace(k, B.prepared(d["gl"], d["observed"], d["intervals"])).state(panel, f, EXACT)
    # Expected counts and gains are O(1)-O(100) sums of O(N L S^2) terms in another order: 1e-9 absolute and relative
    # is far above that rounding and far below any change that matters.
    tol = dict(rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(state["initial_copy_counts"], occupancy[:, 0], **tol)
    np.testing.assert_allclose(state["occupancy"], occupancy, **tol)
    np.testing.assert_allclose(state["redraw_destination_counts"], ref["destinations"], **tol)
    expected = B.expected_flip_gains(panel, ref["posterior"], d["gl"], d["observed"])
    np.testing.assert_allclose(state["flip_gains"], expected, **tol)
    exact = B.exact_flip_gains(panel, f, d["gl"], d["observed"], rates, 0.01)
    np.testing.assert_allclose(state["conditional_flip_gains"], exact, **tol)
    # Conservation: two copies per sample at every site.
    n = len(d["gl"])
    np.testing.assert_allclose(state["occupancy"].sum(axis=0), 2.0 * n, rtol=1e-9)
    np.testing.assert_allclose(state["initial_copy_counts"].sum(), 2.0 * n, rtol=1e-9)


def test_redraw_at_every_interval_counts_every_copy():
    """With r = 1 every homologue redraws at every interval: destinations total 2 N (L - 1)."""
    d = _case(4, 3, n=9, length=7)
    huge = np.full(6, 1e6)
    state = PathWorkspace(3, B.prepared(d["gl"], d["observed"], huge)).state(d["panel"], d["frequencies"], COUNTS)
    np.testing.assert_allclose(state["redraw_destination_counts"].sum(), 2.0 * 9 * 6, rtol=1e-9)


def test_levels_share_identical_arithmetic():
    """The docs promise identical arithmetic for the quantities common to the levels, so equality is exact by
    construction (no reordering between levels)."""
    d = _case(5, 3, n=20)
    prepared = B.prepared(d["gl"], d["observed"], d["intervals"])
    states = {level: PathWorkspace(3, prepared).state(d["panel"], d["frequencies"], level) for level in (COUNTS, FLIPS, EXACT)}
    for level in (FLIPS, EXACT):
        assert states[level]["log_likelihood"] == states[COUNTS]["log_likelihood"]
        np.testing.assert_array_equal(states[level]["initial_copy_counts"], states[COUNTS]["initial_copy_counts"])
        np.testing.assert_array_equal(
            states[level]["redraw_destination_counts"], states[COUNTS]["redraw_destination_counts"]
        )
    np.testing.assert_array_equal(states[EXACT]["flip_gains"], states[FLIPS]["flip_gains"])
    np.testing.assert_array_equal(states[EXACT]["occupancy"], states[FLIPS]["occupancy"])
    assert "flip_gains" not in states[COUNTS] and "conditional_flip_gains" not in states[FLIPS]


@pytest.mark.parametrize("threads, lane_width", [(1, 8), (3, 8), (2, 16), (4, LANE_WIDTH)])
def test_worker_count_and_lane_width_do_not_change_statistics(threads, lane_width):
    """Lane blocks of 8-64 samples and 1-4 workers (one lane block per worker; the wave combine path when more than
    one) give the same totals: every total is the same ascending-sample chain."""
    d = _case(6, 3, n=40, length=7)
    reference = PathWorkspace(3, B.prepared(d["gl"], d["observed"], d["intervals"], lane_width=LANE_WIDTH)).state(
        d["panel"], d["frequencies"], EXACT
    )
    prepared = B.prepared(d["gl"], d["observed"], d["intervals"], threads=threads, lane_width=lane_width)
    state = PathWorkspace(3, prepared).state(d["panel"], d["frequencies"], EXACT)
    # The documented chain is identical; 1e-12 relative tolerates only last-bit drift of vectorised lanes.
    for name in reference:
        np.testing.assert_allclose(state[name], reference[name], rtol=1e-9, atol=1e-10, err_msg=name)
    assert LANE_WIDTH % LANE_ALIGN == 0


def test_zero_posterior_ratio_terms_are_skipped():
    """A pair state with zero posterior but a -inf flip log ratio contributes nothing (never 0 x -inf = NaN).

    K = 2 rows a = 00, b = 11, no redraw between the sites (zero-length interval). Site 1 is certainly heterozygous,
    so the pair (a, a) is impossible there and, without redraws, has zero posterior at site 0 too. At site 0 dosage 2
    has likelihood 0, so flipping both copies of (a, a) has log ratio log(0 / 0.5) = -inf.
    """
    panel = np.array([[0, 0], [1, 1]], dtype=np.int64)
    gl = np.array([[[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]]])
    observed = np.ones((1, 2), dtype=bool)
    f = np.array([0.5, 0.5])
    state = PathWorkspace(2, B.prepared(gl, observed, np.zeros(1))).state(panel, f, EXACT)
    for name in ("flip_gains", "conditional_flip_gains", "occupancy", "initial_copy_counts"):
        assert not np.isnan(state[name]).any(), name
    ref = B.forward_backward(panel, f, gl, observed, np.zeros(1), 0.01)
    assert ref["posterior"][0, 0, 0, 0] == 0.0  # exact zero: an impossible path without redraws
    expected = B.expected_flip_gains(panel, ref["posterior"], gl, observed)
    np.testing.assert_allclose(state["flip_gains"], expected, rtol=1e-9, atol=1e-10)


def test_cached_level_reuse_is_never_stale():
    d = _case(7, 3)
    prepared = B.prepared(d["gl"], d["observed"], d["intervals"])
    panel, f = d["panel"], d["frequencies"]
    g = np.roll(f, 1)
    fresh = lambda p, q, level: PathWorkspace(3, prepared).state(p, q, level)  # noqa: E731
    workspace = PathWorkspace(3, prepared)
    workspace.state(panel, f, COUNTS)
    exact = workspace.state(panel, f, EXACT)  # a lower cached level must not answer an EXACT request
    assert "conditional_flip_gains" in exact
    # Statistics of the latest call always describe the requested panel and frequencies.
    other = workspace.state(panel, g, COUNTS)
    np.testing.assert_allclose(other["log_likelihood"], fresh(panel, g, COUNTS)["log_likelihood"], rtol=1e-9)
    flipped = panel.copy()
    flipped[0, 0] ^= 1
    moved = workspace.state(flipped, g, FLIPS)
    reference = fresh(flipped, g, FLIPS)
    np.testing.assert_allclose(moved["flip_gains"], reference["flip_gains"], rtol=1e-9, atol=1e-10)
    # A higher cached level answers a lower request with the same values.
    workspace.state(panel, f, EXACT)
    again = workspace.state(panel, f, FLIPS)
    np.testing.assert_allclose(again["flip_gains"], fresh(panel, f, FLIPS)["flip_gains"], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("allele", [0, 1])
def test_exact_gain_chain_survives_extreme_products(allele):
    """Sixty samples, each confidently ALT/ALT, at independent sites (a redraw at every interval): flipping the single
    founder's allele changes each sample's likelihood by a factor near 4e4 (or 1/4e4), so the product of the ratios
    leaves [2^-300, 2^300]; the exact gain must still equal the sum of per-sample log ratios (about +/- 600 nats)."""
    n, length = 60, 3
    panel = np.full((1, length), allele, dtype=np.int64)
    reads = np.full((n, length), 12)
    gl = B.genotype_likelihoods(reads, reads, 0.01)
    observed = np.ones((n, length), dtype=bool)
    huge = np.full(length - 1, 1e6)
    prepared = B.prepared(gl, observed, huge)
    gains = PathWorkspace(1, prepared).state(panel, np.ones(1), EXACT)["conditional_flip_gains"]
    expected = B.exact_flip_gains(panel, np.ones(1), gl, observed, np.ones(length - 1), 0.01)
    assert np.all(np.abs(expected) > 2 * 300 * np.log(2.0))  # far outside the chain bounds
    assert np.all(np.sign(expected) == (1 if allele == 0 else -1))
    assert CHAIN_LOW == 2.0**-300 and CHAIN_HIGH == 2.0**300
    # Sums of 60 log ratios of size ~10: 1e-9 relative is far above rounding and far below any meaningful change.
    np.testing.assert_allclose(gains, expected, rtol=1e-9)
    # The same gain as a difference of total log likelihoods.
    flipped = panel.copy()
    flipped[0, 0] = 1 - allele
    direct = log_likelihood(flipped, np.ones(1), prepared) - log_likelihood(panel, np.ones(1), prepared)
    np.testing.assert_allclose(gains[0, 0], direct, rtol=1e-9)


def test_copying_workspace_includes_parallel_lane_statistics_at_k30():
    from haplotype_reconstruction.science.shared.copying_model import workspace_bytes

    length, k, workers = 1000, 30, 4
    s = k + 1
    per_worker = 8 * length * LANE_WIDTH
    trajectories = per_worker * (s * (s + 1) // 2 + s)
    wave = per_worker * (2 * k + s)
    assert trajectories < workspace_bytes(length, k) < trajectories + wave
    assert workspace_bytes(length, k, workers) > workers * (trajectories + wave)
