"""FP01: component model inputs — tempered symmetric pair emissions (packed cache vs recompute, resident vs windowed,
empty-information bins, corrected rows, read-state class-message projection, sample alignment, K-scaling)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.painting.emissions import pack_emissions
from haplotype_reconstruction.science.phase.component import component_emissions
from haplotype_reconstruction.science.phase.read_emissions import project_read_state
from haplotype_reconstruction.science.shared.observation import misread_matrix
from haplotype_reconstruction.stages.phase.boundaries import validate_sample_order
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp01")


def _reference_component_emissions(inputs):
    """Independent NumPy reference for FP01 tempered pair emissions on tiny inputs."""
    obs = inputs.observations
    painted = inputs.painting
    states = painted.states
    selected = np.searchsorted(obs.positions, states.positions)
    gl = obs.likelihoods[:, selected].astype(np.float64)
    seen = obs.observed[:, selected].astype(bool)
    loo = obs.loo_frequencies[:, selected].astype(np.float64)
    q0, q2 = loo[..., 0], loo[..., 1]
    q1 = np.maximum(0.0, (1.0 - q0) - q2)
    bg = q0 * gl[..., 0] + q1 * gl[..., 1] + q2 * gl[..., 2]
    d = float(painted.allele_misread)
    if d != 0.0:
        gl_proj = gl @ misread_matrix(d).T
    else:
        gl_proj = gl
    eps = float(painted.robustness_epsilon)
    mixed = (1.0 - eps) * gl_proj + eps * bg[..., None]

    N, L, _ = mixed.shape
    C = states.named_alleles.shape[0]
    S = states.n_states
    B = len(painted.bins.starts)
    bg_freq = states.background_frequency
    alt_p = np.where(states.named_alleles >= 0, states.named_alleles, bg_freq[None, :]).astype(np.float64)

    spread = mixed.max(axis=-1) - mixed.min(axis=-1)
    informative = seen & (spread > 16.0 * np.finfo(np.float64).eps)
    win_idx = np.asarray(painted.window_index, dtype=np.int64)
    r = float(painted.transitions.site_correlation)
    log_floor = float(painted.emission_log_floor)
    floor_p = math.exp(log_floor)
    uniform_log = max(math.log(1.0 / 3.0), log_floor)

    out = np.zeros((N, S, S, B), dtype=np.float64)
    w_ends = np.r_[0, np.flatnonzero(win_idx[1:] != win_idx[:-1]) + 1, B]
    for n in range(N):
        for wi in range(len(w_ends) - 1):
            w0, w1 = int(w_ends[wi]), int(w_ends[wi + 1])
            s0 = int(painted.bins.starts[w0])
            s1 = int(painted.bins.stops[w1 - 1])
            n_inf = int(informative[n, s0:s1].sum())
            deff = 1.0 + max(n_inf - 1, 0) * r
            for b in range(w0, w1):
                a_idx, b_idx = int(painted.bins.starts[b]), int(painted.bins.stops[b])
                for x in range(S):
                    for y in range(x, S):
                        total = 0.0
                        for site in range(a_idx, b_idx):
                            if not seen[n, site]:
                                continue
                            fx = bg_freq[site] if x == C else alt_p[x, site]
                            fy = bg_freq[site] if y == C else alt_p[y, site]
                            if x == y and x < C:
                                p0, p1, p2 = 1.0 - fx, 0.0, fx
                            else:
                                p0 = (1.0 - fx) * (1.0 - fy)
                                p2 = fx * fy
                                p1 = 1.0 - p0 - p2
                            prob = mixed[n, site, 0] * p0 + mixed[n, site, 1] * p1 + mixed[n, site, 2] * p2
                            total += math.log(max(prob, floor_p)) - uniform_log
                        val = total / deff
                        out[n, x, y, b] = val
                        out[n, y, x, b] = val
    return out


@pytest.mark.parametrize("seed", [11, 12])
@pytest.mark.parametrize("allele_misread", [0.0, 0.01])
@pytest.mark.parametrize("bins_per_ref", [1, 2])
def test_recomputed_emissions_match_reference_and_are_symmetric(seed, allele_misread, bins_per_ref):
    """Tempered pair emissions agree with the documented formula across outlier rate, allele misread,
    design effect, empty-information bins, and are symmetric in the label pair."""
    rng = np.random.default_rng(seed)
    N, bins, sites_per_bin = 5, 6, 4
    missing = np.zeros((N, bins * sites_per_bin), dtype=bool)
    missing[0, 2 * sites_per_bin : 3 * sites_per_bin] = True  # bin 2 wholly unobserved for sample 0
    inputs, _ = fb.component(
        rng, K=3, bins=bins, sites_per_bin=sites_per_bin,
        bins_per_reference_window=bins_per_ref, missing=missing,
    )
    painting = dataclasses.replace(inputs.painting, allele_misread=allele_misread)
    inputs = dataclasses.replace(inputs, painting=painting)

    gl_before = inputs.observations.likelihoods.copy()
    E_res = component_emissions(inputs, recompute=True, windowed=False)
    E_win = component_emissions(inputs, recompute=True, windowed=True)
    ref = _reference_component_emissions(inputs)

    # Tolerance: product-log rescaling vs summed logs differs only in float64 rounding (~1e-13).
    np.testing.assert_allclose(E_res, ref, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(E_win, E_res, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(E_res, E_res.transpose(0, 2, 1, 3))
    # Empty-information bin has exact zero emission for every label pair.
    np.testing.assert_array_equal(E_res[0, :, :, 2], 0.0)
    # Borrowed observation array is not mutated.
    np.testing.assert_array_equal(inputs.observations.likelihoods, gl_before)


def test_packed_cache_matches_recompute_and_refreshes_only_corrected_rows(rng):
    """Using packed_emissions unpacks identical emissions; supplying corrected_rows recomputes only those rows."""
    inputs, _ = fb.component(rng, K=3, bins=5, sites_per_bin=4, bins_per_reference_window=2)
    N = len(inputs.observations.sample_ids)
    S = inputs.painting.states.n_states
    B = len(inputs.painting.bins.starts)

    E_fresh = component_emissions(inputs, recompute=True)
    packed = np.empty((N, S * (S + 1) // 2, B), dtype=np.float64)
    pack_emissions(np.ascontiguousarray(E_fresh.reshape(N, S * S, B)), packed, 0, S)
    cached_inputs = dataclasses.replace(inputs, painting=dataclasses.replace(inputs.painting, packed_emissions=packed))

    E_cached = component_emissions(cached_inputs, recompute=False)
    # Exact equality by construction: unpacked directly from the packed upper triangle.
    np.testing.assert_array_equal(E_cached, E_fresh)

    # Perturb observations for sample 1 and sample 2; refresh only corrected_rows=(1,).
    new_gl = inputs.observations.likelihoods.copy()
    new_gl[1] = new_gl[1, :, ::-1]
    new_gl[2] = new_gl[2, :, ::-1]
    obs2 = dataclasses.replace(inputs.observations, likelihoods=new_gl)
    updated_inputs = dataclasses.replace(cached_inputs, observations=obs2)

    E_corr = component_emissions(updated_inputs, recompute=False, corrected_rows=(1,))
    E_full = component_emissions(updated_inputs, recompute=True)

    # Tolerance: windowed row recompute vs full recompute agrees to float64 precision.
    np.testing.assert_allclose(E_corr[1], E_full[1], rtol=1e-9, atol=1e-10)
    # Uncorrected rows (including sample 2 whose GL changed in memory) keep cached values untouched.
    np.testing.assert_array_equal(E_corr[0], E_fresh[0])
    np.testing.assert_array_equal(E_corr[2], E_fresh[2])


def test_read_state_projection_matches_forward_predictive_reference(rng):
    """project_read_state adds forward predictive log-mass increments symmetrically, skips bypassed samples,
    and is a no-op for a single read class."""
    N, S, B, C = 3, 3, 4, 2
    P = S * (S + 1) // 2
    first, second = np.triu_indices(S)

    base = fb.symmetric_emissions(rng, N, S, B)
    matrices = rng.uniform(0.1, 1.0, size=(N, P, B, C, C)).astype(np.float32)   # the read matrices' stored type
    log_scale = rng.normal(0.0, 0.5, size=(N, P, B))
    initial = rng.dirichlet(np.ones(C), size=N)
    perm = np.arange(C, dtype=np.int64)
    bypass = np.array([False, True, False], dtype=np.bool_)

    got = base.copy()
    project_read_state(got, matrices, log_scale, initial, perm, bypass)

    expected = base.copy()
    for n in range(N):
        if bypass[n]:
            continue
        for p_idx in range(P):
            x, y = int(first[p_idx]), int(second[p_idx])
            v = initial[n].copy()
            for b in range(B):
                moved = v @ matrices[n, p_idx, b]
                mass = float(moved.sum())
                val = expected[n, x, y, b] + log_scale[n, p_idx, b] + math.log(mass)
                expected[n, x, y, b] = val
                expected[n, y, x, b] = val
                v = moved / mass

    # Tolerance: identical sequential matrix-vector products in float64 differ only in accumulation order.
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(got[1], base[1])  # bypassed sample unchanged
    np.testing.assert_array_equal(got, got.transpose(0, 2, 1, 3))

    # Single read class is an exact no-op.
    one_class = base.copy()
    project_read_state(
        one_class, np.ones((N, P, B, 1, 1), dtype=np.float32), np.ones((N, P, B)),
        np.ones((N, 1)), np.zeros(1, dtype=np.int64), np.zeros(N, dtype=np.bool_),
    )
    np.testing.assert_array_equal(one_class, base)


def test_sample_alignment_rejects_mismatched_or_duplicate_sample_order():
    """Painting, refit and pedigree must share the exact evidence sample order."""
    validate_sample_order(("s0", "s1", "s2"), painting=("s0", "s1", "s2"), pedigree=("s0", "s1", "s2"))
    with pytest.raises(InvariantError):
        validate_sample_order(("s0", "s1", "s2"), painting=("s0", "s2", "s1"))
    with pytest.raises(InvariantError):
        validate_sample_order(("s0", "s1", "s2"), pedigree=("s0", "s1"))
    with pytest.raises(InvariantError):
        validate_sample_order(("s0", "s0"), painting=("s0", "s0"))


@pytest.mark.parametrize("K", [2, 8, 16])
def test_component_emissions_scales_cleanly_with_K(K):
    """Declared O(N S^2 B) cost holds smoothly up to moderate K without blow-up."""
    from haplotype_reconstruction.contracts.pedigree import ParentEdges
    from haplotype_reconstruction.contracts.phase import (
        PhaseBins,
        PhaseComponentInputs,
        PhaseMap,
        PhaseObservations,
        PhasePainting,
        PhaseRefit,
        PhaseStates,
        PhaseTransitions,
    )

    rng = np.random.default_rng(400 + K)
    N, B, sites_per_bin = 3, 2, 4
    L, S = B * sites_per_bin, K + 1
    positions = (np.arange(L, dtype=np.int64) + 1) * 1000
    panel = rng.integers(0, 2, size=(K, L)).astype(np.int8)
    gl = rng.dirichlet(np.ones(3), size=(N, L))
    observed = np.ones((N, L), dtype=bool)
    loo = np.full((N, L, 2), 0.25, dtype=np.float64)
    starts = np.arange(B, dtype=np.int64) * sites_per_bin
    stops = starts + sites_per_bin
    edges = np.r_[positions[starts], positions[-1] + 1].astype(np.int64)
    centers = np.asarray([positions[a:b].mean() for a, b in zip(starts, stops)], dtype=np.float64)
    bg = (1.0 + panel.sum(axis=0)) / (2.0 + K)
    sample_ids = tuple(f"s{i}" for i in range(N))
    states = PhaseStates(positions, panel, tuple((r,) for r in range(K)), bg, S)
    painting = PhasePainting(
        states,
        PhaseBins(starts, stops, centers, edges),
        PhaseTransitions(np.full(B - 1, 0.01), np.full(S, 1.0 / S), 0.1),
        np.tile(np.arange(S, dtype=np.int32), (B, 1)),
        np.ones(N, dtype=bool),
        np.zeros((N, 2, B), dtype=np.int32),
        np.zeros((N, 2, B), dtype=np.int32),
        np.zeros((N, 2, B), dtype=np.uint8),
        np.zeros((N, 2, B), dtype=np.int32),
        tuple((r,) for r in range(K)) + ((),),
        None,
        0.005,
        -50.0,
        np.arange(B, dtype=np.int64),
        sample_ids=sample_ids,
        panel_inference=panel,
    )
    inputs = PhaseComponentInputs(
        "chrT",
        0,
        PhaseObservations(sample_ids, positions, np.arange(L, dtype=np.int64), gl, observed, np.zeros(N, dtype=bool), loo),
        painting,
        PhaseRefit(positions, panel, int((panel == 1).sum()), int((panel >= 0).sum())),
        ParentEdges(
            sample_ids,
            np.array([0, 1], dtype=np.int64),
            np.array([2, 2], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([0, 0, 2], dtype=np.int64),
            np.full(N, 2, dtype=np.int64),
        ),
        PhaseMap(np.full(B - 1, 0.01), ()),
    )
    E = component_emissions(inputs, recompute=True)
    assert E.shape == (N, S, S, B)
    assert np.all(np.isfinite(E))
    np.testing.assert_array_equal(E, E.transpose(0, 2, 1, 3))
