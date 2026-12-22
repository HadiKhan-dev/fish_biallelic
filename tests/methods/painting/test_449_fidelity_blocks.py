"""The constant-width scalar E-step preserves the generic chain's events and final fits."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import fidelity
from haplotype_reconstruction.science.painting import fidelity_blocks as blocks
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.transitions import destination_law, reset_probabilities, track_transition

pytestmark = pytest.mark.method_unit("pr08")


def _inputs(k, bins, wide):
    rng = np.random.default_rng(449 + k)
    raw = -rng.exponential(2.0, (4, k + 1, k + 1, bins))
    raw = (raw + raw.swapaxes(1, 2)).reshape(4, -1, bins)
    if wide:
        # High-depth reference windows with a few much less likely pairs.
        raw[:, :: (k + 2), ::3] -= 900.0
        raw[:, -1, ::5] -= 1200.0
    bp = rng.uniform(80.0, 30000.0, bins - 1)
    bp[::7] = 0.0
    return raw, np.r_[np.ones(k, np.int64), np.int64(0)], bp, np.array([True, False, True, True])


@pytest.mark.parametrize("k,bins,wide", [(2, 1, False), (8, 32, False), (8, 32, True), (30, 14, True)])
def test_symmetric_e_step_matches_all_event_masses(k, bins, wide):
    raw, cap, bp, eligible = _inputs(k, bins, wide)
    dest = destination_law(k + 1, 0.02)
    tr = track_transition(reset_probabilities(bp * 1.0e-8, 1.6), dest)
    fid = fidelity.fidelity_table(bp, 0.002, 1.0e-4)
    assert blocks.safe_geometry(tr, fid, 0.002, dest)
    reference = fidelity.chain_statistics(
        raw, fidelity.track_states(cap), cap, tr, fid, 0.002, eligible, dest, stays=True, checkpoint_stride=1
    )
    # Exactly one immutable batch fits. Recompute subsequent batches without retaining them.
    budget = raw.nbytes + 8 * len(raw)
    cache = blocks.Amplitudes(budget)
    for index in [0, 1, 0]:
        observed = cache.statistics(index, raw, tr, fid, 0.002, eligible, dest)
        assert observed is not None and cache.remaining == 0
        for a, b in zip(observed, reference[:10] + reference[11:], strict=True):
            # Common-gauge scaling and the order of the marginal reductions differ.
            np.testing.assert_allclose(a, b, rtol=1.0e-9, atol=1.0e-9)


@pytest.mark.parametrize("budget", [0, 1 << 20])
@pytest.mark.parametrize("corr", [3 / 99, 7 / 99])
def test_both_strengths_match_on_the_fitted_grid(monkeypatch, budget, corr):
    raw, cap, bp, eligible = _inputs(5, 36, True)
    params = PaintingParameters(estimation_iterations=3)
    tempered = raw / (1.0 + 12 * corr)

    def batches():
        yield tempered[:2], eligible[:2]
        yield tempered[2:], eligible[2:]

    def fit(allow):
        return fidelity.estimate_chain(
            batches,
            cap,
            bp * 1.0e-8,
            params,
            site_correlation=corr,
            edge_bp=bp,
            mass=0.015,
            final_likelihood=True,
            amplitude_cache_bytes=allow,
        )

    raw_chain_statistics = fidelity.chain_statistics
    with monkeypatch.context() as mp:
        mp.setattr(
            fidelity,
            "chain_statistics",
            lambda *args, **kwargs: raw_chain_statistics(*args, **{**kwargs, "checkpoint_stride": 1}),
        )
        ref = fit(None)
    actual = fit(budget)

    # The final rates are on a log grid. Check discrete indices as well as the
    # final support curve, allowing for differences in the optimizer on a flat maximum.
    def grid(model):
        values = [model.rate, model.share, model.error_rate, model.mass]
        return np.rint(np.log(values) / params.estimate_grid).astype(np.int64)

    np.testing.assert_array_equal(grid(ref), grid(actual))
    for field in (
        "transition",
        "fidelity",
        "destination",
        "fitted_log_likelihood",
        "fitted_counts",
        "fitted_sample_log_likelihood",
        "fitted_bin_log_likelihood",
    ):
        np.testing.assert_allclose(getattr(ref, field), getattr(actual, field), rtol=1.0e-9, atol=1.0e-9)


def test_wide_gauge_and_unsafe_emission_fallback():
    raw = np.array([[[0.0], [-780.0], [-780.0], [-1600.0]]])
    raw.flags.writeable = False
    amplitudes, offset, valid = blocks._prepare(raw, 2)
    assert valid[0] and amplitudes[0, 0, 0, 1] > 0.0
    # Intermediate amplitude remains positive even though exp(-780) alone underflows.
    np.testing.assert_allclose(np.log(amplitudes[0, 0, 0, 1]) + offset[0], -780.0, atol=1.0e-9)
    tr = np.empty((0, 2, 2))
    fid = np.empty((0, 2, 2))
    assert not blocks.safe_geometry(tr, fid, 1.0e-5, np.array([0.0, 1.0]))
    cache = blocks.Amplitudes(1024)
    for invalid in (1.0, -np.inf):
        changed = raw.copy()
        changed[0, 1, :] = invalid
        assert cache.statistics(0, changed, tr, fid, 0.02, np.ones(1, bool), np.array([0.99, 0.01])) is None
        assert cache.remaining == 1024


@pytest.mark.parametrize("kept, unanchored", [(0, False), (1, False), (2, False), (2, True)])
def test_packed_batches_expand_only_for_misses_and_final_likelihood(monkeypatch, kept, unanchored):
    from haplotype_reconstruction.science.painting import emissions

    raw, cap, bp, eligible = _inputs(5, 36, True)
    if unanchored:
        cap[1] = 0  # A founder without a fidelity-error state requires the generic chain.
    labels = len(cap)
    packed = np.empty((len(raw), labels * (labels + 1) // 2, len(bp) + 1))
    emissions.pack_emissions(raw, packed, 0, labels)
    config = PaintingParameters()
    budget = kept * (raw[:2].nbytes + 2 * 8)
    seen = []
    unpack = emissions.unpack_emissions

    def count(triangle, states):
        seen.append(triangle.shape[0])
        return unpack(triangle, states)

    def fit(lazy):
        def batches():
            for start in (0, 2):
                rows = slice(start, start + 2)
                batch = blocks.PackedBatch(packed[rows], labels) if lazy else raw[rows]
                yield batch, eligible[rows]

        return fidelity.estimate_chain(
            batches, cap, bp * 1e-8, config, site_correlation=3 / 99, edge_bp=bp,
            mass=.015, amplitude_cache_bytes=budget, final_likelihood=True,
        )

    expected = fit(False)
    monkeypatch.setattr(emissions, "unpack_emissions", count)
    actual = fit(True)
    # Each retained batch expands at update one only. The last exact support pass
    # at rounded parameters must still materialize both raw batches.
    retained = 0 if unanchored else kept
    assert seen == [2] * (retained + (2 - retained) * config.estimation_iterations + 2)
    assert len(actual.trajectory) == config.estimation_iterations
    for field in ("trajectory", "transition", "fidelity", "destination", "fitted_sample_log_likelihood",
                  "fitted_bin_log_likelihood", "fitted_counts"):
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), rtol=1e-9, atol=1e-9)
