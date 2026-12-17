"""Linear streaming passes and transient memory lifetime."""

import weakref

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.alleles import cavity, gap_refit
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from haplotype_reconstruction.stages.assembly.storage import temporary_arrays
from tests.methods.assembly.test_447_asm_core import _make_adv47_refit_data

pytestmark = pytest.mark.method_unit("u10")


@pytest.mark.parametrize("k,bins,tiny", [(4, 37, False), (4, 74, False), (30, 19, True)])
def test_stream_cavity_edges_and_selected_slices(monkeypatch, k, bins, tiny):
    rng = np.random.default_rng(448)
    n = 5
    starts = np.arange(bins)
    h = rng.integers(-1, 2, (k, bins), dtype=np.int8)
    gl = rng.uniform(.1, 1., (n, bins, 3))
    obs = rng.random((n, bins)) < .9
    cohort = np.full((n, bins, 2), .25)
    iv = np.full(bins - 1, .003)
    if tiny:
        iv[-1] = 0.0
    ref, _ = cavity._emission_grid(h, gl, obs, cohort, starts, starts + 1)
    flags = np.zeros(n, bool)
    cavity._carrier_weights(ref, iv, COPYING_RATE, .01, .5, is_log_out=flags)
    build_params = gap_refit._prepare_hmm_params
    run_span = gap_refit._cavity_span_lanes
    params, spans, released = [], [], []
    allocate, release = temporary_arrays()

    def record_build(*args):
        params.append(args[3])
        return build_params(*args)

    def record_span(em, *args):
        spans.append(em.shape[0] * em.shape[1])
        return run_span(em, *args)

    def record_release(array):
        released.append(array.nbytes)
        release(array)

    monkeypatch.setattr(gap_refit, "_prepare_hmm_params", record_build)
    monkeypatch.setattr(gap_refit, "_cavity_span_lanes", record_span)
    results = {}
    selected = np.arange(0, bins, 2)
    per_slice = 8 * n * (k + 1) ** 2
    gap_refit._stream_cavity_subbins(
        h, gl, obs, cohort, starts, starts + 1, iv, COPYING_RATE, .01, flags, selected,
        lambda i, sl: results.__setitem__(i, sl.copy()),
        budget=8 * per_slice, claim_threads=lambda: None, scratch=(allocate, record_release),
    )
    assert params == [bins]
    assert sum(spans) <= 3 * n * bins
    assert released and max(released) == per_slice
    assert list(results) == selected.tolist()
    np.testing.assert_allclose(np.stack(list(results.values()), axis=1), ref[:, selected], rtol=1e-8, atol=1e-9)


def test_refit_releases_previous_grid_before_allocating_next(monkeypatch):
    h, gl, obs, cohort, starts, stops, iv = _make_adv47_refit_data(4487, dup_block=2, invert_dup=True)
    unmasked = np.zeros((len(h), len(starts)), bool)
    unmasked[1, 2] = True
    unmask = gap_refit.UnmaskResult(
        unmasked, np.zeros_like(unmasked, float), np.ones_like(unmasked, float), None, None, 1,
    )
    refs = []
    grid = gap_refit._emission_grid

    def checked_grid(*args):
        if refs:
            assert refs[-1]() is None
        result = grid(*args)
        refs.append(weakref.ref(result[0]))
        return result

    monkeypatch.setattr(gap_refit, "_emission_grid", checked_grid)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1)
    gap_refit._refit_unmasked_blocks_chunked(
        h, unmask, gl, obs, cohort, starts, stops, iv, COPYING_RATE, .01,
        GapRefitParameters(), gap_refit.SitePosteriorParameters().vector(False), lambda: None,
        h.copy(), np.zeros_like(h, float), unmasked.copy(), np.zeros_like(unmasked, float),
        np.zeros_like(unmasked, np.int64),
    )
    assert len(refs) >= len(gl) and refs[-1]() is None
