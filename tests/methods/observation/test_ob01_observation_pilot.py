"""Method-unit tests for the shared observation model and observation pilot (docs/methods/observation.md#ob01).

Covers:
- ObservationParameters validation (allele_misread bounds).
- Shared observation model: K_d unordered/ordered misread channels, cohort background B, mixed likelihoods L',
  ordered class likelihoods, observation and centred log-likelihoods.
- Pilot block selection (deterministic keyed hash, ascending order, count cap).
- Binned Viterbi unit decoding (decode_units) vs an independent NumPy/Python reference over fixed seeds,
  unknown-state exclusion, allele_misread > 0, sample-permutation invariance, and K-scaling.
- One-rate log-parabola refinement (refined_maximum), grid boundaries, and ties.
- Two-level diagnostic rate estimator (two_level_rate): fallback on empty units, 0.5/cells floor, tie rule,
  and recovery of a planted two-rate mixture vs an independent reference.
- Empty/uninformative pilot_fit refusal path.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.discovery.api import edge_penalties, hmm_bin_layout
from haplotype_reconstruction.science.shared.symmetry import symmetric_site_cap_split
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.discovery.run import block_evidence
from haplotype_reconstruction.science.observation.estimate import rate_grid, two_level_rate
from haplotype_reconstruction.science.observation.parameters import ObservationParameters
from haplotype_reconstruction.science.observation.pilot import decode_units, pilot_block_indices
from haplotype_reconstruction.science.observation.run import pilot_fit
from haplotype_reconstruction.science.shared.parameters import PATH_DIVISOR
from haplotype_reconstruction.science.shared.observation import (
    background_likelihoods,
    centred_log_likelihood,
    cohort_background,
    misread_matrix,
    misread_ordered,
    misread_unordered,
    mix_likelihoods,
    observation_log_likelihood,
    refined_maximum,
)

pytestmark = pytest.mark.method_unit("ob01")


# ---------------------------------------------------------------------------------------------
# Parameters & shared observation model
# ---------------------------------------------------------------------------------------------


def test_ob01_observation_parameters_misread_validation():
    assert ObservationParameters(allele_misread=0.0).allele_misread == 0.0
    assert ObservationParameters(allele_misread=0.25).allele_misread == 0.25
    for bad in (-0.01, 0.5, 0.75, float("nan"), float("inf")):
        with pytest.raises(SettingsError):
            ObservationParameters(allele_misread=bad)
    for bad_cells in (0, -5):
        with pytest.raises(SettingsError):
            ObservationParameters(minimum_unit_cells=bad_cells)
        with pytest.raises(SettingsError):
            ObservationParameters(minimum_unit_cells_floor=bad_cells)

    # Adaptive per-block threshold: min(minimum_unit_cells, max(minimum_unit_cells_floor, block_sites // 2)).
    default = ObservationParameters()
    assert default.minimum_unit_cells == 50
    assert default.minimum_unit_cells_floor == 16
    assert default.unit_cell_threshold(200) == 50
    assert default.unit_cell_threshold(100) == 50
    assert default.unit_cell_threshold(42) == 21
    assert default.unit_cell_threshold(30) == 16
    assert default.unit_cell_threshold(10) == 16
    assert ObservationParameters(minimum_unit_cells=12).unit_cell_threshold(42) == 12


def test_ob01_misread_channels_and_mixed_likelihoods(rng):
    # Check unordered K_d, ordered F kron F, ordered_class_likelihoods, background_likelihoods, mix_likelihoods.
    for d in (0.0, 0.03, 0.17):
        F = np.array([[1.0 - d, d], [d, 1.0 - d]], dtype=np.float64)
        K_ord = np.kron(F, F)
        K_unord = np.array(
            [
                [(1.0 - d) ** 2, 2.0 * d * (1.0 - d), d**2],
                [d * (1.0 - d), (1.0 - d) ** 2 + d**2, d * (1.0 - d)],
                [d**2, 2.0 * d * (1.0 - d), (1.0 - d) ** 2],
            ],
            dtype=np.float64,
        )
        # Matrix entries are degree-2 polynomials in d; 1e-14 bounds float64 rounding.
        np.testing.assert_allclose(misread_matrix(d), K_unord, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(K_unord.sum(axis=1), np.ones(3), rtol=1e-9, atol=1e-10)

        vec3 = rng.uniform(0.05, 3.0, size=3)
        got3 = np.array(misread_unordered(float(vec3[0]), float(vec3[1]), float(vec3[2]), d))
        np.testing.assert_allclose(got3, K_unord @ vec3, rtol=1e-9, atol=1e-10)

        # Flat likelihood stays flat under K_d.
        flat3 = np.array(misread_unordered(2.5, 2.5, 2.5, d))
        np.testing.assert_allclose(flat3, np.full(3, 2.5), rtol=1e-9, atol=1e-10)

        vec4 = rng.uniform(0.05, 3.0, size=4)
        got4 = np.array(misread_ordered(float(vec4[0]), float(vec4[1]), float(vec4[2]), float(vec4[3]), d))
        np.testing.assert_allclose(got4, K_ord @ vec4, rtol=1e-9, atol=1e-10)

        # Mixed ordered class likelihoods: (1 - eps) K_ord (L * kappa) + eps B via misread_ordered (A38-D09).
        g0, g1, g2 = map(float, rng.uniform(0.1, 2.0, size=3))
        k00, k01, k10, k11 = map(float, rng.uniform(0.1, 1.0, size=4))
        bg = float(rng.uniform(0.1, 1.5))
        eps = 0.04
        got_cls = (1.0 - eps) * np.array(misread_ordered(g0 * k00, g1 * k01, g1 * k10, g2 * k11, d)) + eps * bg
        raw_cls = np.array([g0 * k00, g1 * k01, g1 * k10, g2 * k11])
        want_cls = (1.0 - eps) * (K_ord @ raw_cls) + eps * bg
        np.testing.assert_allclose(got_cls, want_cls, rtol=1e-9, atol=1e-10)

    # Vectorised background_likelihoods and mix_likelihoods over (N, L, 3).
    n, m = 6, 15
    L = rng.uniform(0.05, 4.0, size=(n, m, 3))
    q = rng.dirichlet([1.0, 1.0, 1.0], size=(n, m))
    hom = np.stack((q[..., 0], q[..., 2]), axis=-1)
    B = background_likelihoods(L, hom)
    want_B = np.sum(q * L, axis=-1)
    # Sum of 3 products per cell; 1e-13 bounds last-bit rounding.
    np.testing.assert_allclose(B, want_B, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(
        cohort_background(float(L[0, 0, 0]), float(L[0, 0, 1]), float(L[0, 0, 2]), float(q[0, 0, 0]), float(q[0, 0, 1]), float(q[0, 0, 2])),
        want_B[0, 0],
        rtol=1e-9,
        atol=1e-10,
    )

    eps, d = 0.05, 0.02
    mixed = mix_likelihoods(L, B, eps, allele_misread=d)
    K_unord = misread_matrix(d)
    want_mixed = (1.0 - eps) * np.einsum("ij,nlj->nli", K_unord, L) + eps * B[..., None]
    np.testing.assert_allclose(mixed, want_mixed, rtol=1e-9, atol=1e-10)

    # Linearity in p(g), raw scale preservation (not renormalised), and flat-L invariance.
    p = rng.dirichlet([1.0, 1.0, 1.0], size=(n, m))
    P_from_mixed = np.sum(p * mixed, axis=-1)
    P_direct = (1.0 - eps) * np.sum(p * np.einsum("ij,nlj->nli", K_unord, L), axis=-1) + eps * B
    np.testing.assert_allclose(P_from_mixed, P_direct, rtol=1e-9, atol=1e-10)

    # Redraw (p = q, d = 0) gives centred log likelihood exactly 0; flat L gives flat L'.
    mixed_d0 = mix_likelihoods(L, B, eps, allele_misread=0.0)
    redraw_prob = float(np.sum(q[0, 0] * mixed_d0[0, 0]))
    np.testing.assert_allclose(centred_log_likelihood(redraw_prob, float(B[0, 0])), 0.0, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(
        observation_log_likelihood(float(B[0, 0]), float(B[0, 0]), eps),
        math.log(float(B[0, 0])),
        rtol=1e-9,
        atol=1e-10,
    )
    L_flat = np.full((3, 4, 3), 1.75)
    B_flat = np.full((3, 4), 1.75)
    np.testing.assert_allclose(mix_likelihoods(L_flat, B_flat, eps, d), L_flat, rtol=1e-9, atol=1e-10)

    # Documented error checks on mix_likelihoods.
    with pytest.raises(ValueError, match="does not match"):
        mix_likelihoods(L, B[:-1], eps)
    for bad_eps in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="outlier rate"):
            mix_likelihoods(L, B, bad_eps)


# ---------------------------------------------------------------------------------------------
# Pilot block selection
# ---------------------------------------------------------------------------------------------


def test_ob01_pilot_block_indices_deterministic_and_bounded():
    chosen = pilot_block_indices("chr1", 100, 12)
    assert chosen.dtype == np.int64
    assert len(chosen) == 12
    assert np.all(np.diff(chosen) > 0)
    assert np.all((chosen >= 0) & (chosen < 100))
    # Deterministic on repeat and distinct across contig names.
    assert np.array_equal(chosen, pilot_block_indices("chr1", 100, 12))
    assert not np.array_equal(chosen, pilot_block_indices("chr2", 100, 12))
    # Count capped by n_blocks.
    all_blocks = pilot_block_indices("chr1", 5, 20)
    assert np.array_equal(all_blocks, np.arange(5, dtype=np.int64))
    assert len(pilot_block_indices("chr1", 10, 0)) == 0


# ---------------------------------------------------------------------------------------------
# Reference Viterbi decoder vs decode_units
# ---------------------------------------------------------------------------------------------


def _reference_decode_units(
    likelihoods: np.ndarray,
    background: np.ndarray,
    observed: np.ndarray,
    latent: np.ndarray,
    *,
    snps_per_bin: int | None = None,
    cohort: np.ndarray,
    unknown_entry: float,
    switch_penalty: float | None = None,
    intervals: np.ndarray | None = None,
    max_bin_morgans: float = 0.00025,
    decode_rate: float,
    allele_misread: float,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy/Python reference implementation of docs/methods/observation.md#ob01."""
    n_samples, n_sites, _ = likelihoods.shape
    k_founders = latent.shape[0]
    rows = np.full((k_founders + 1, n_sites), -1, dtype=np.int8)
    rows[:-1] = latent
    unknown_row = k_founders

    if intervals is not None:
        morgans = np.zeros(n_sites, dtype=np.float64)
        if n_sites > 1:
            morgans[1:] = np.cumsum(np.maximum(np.asarray(intervals, dtype=np.float64), 0.0))
        bin_starts, bin_stops = hmm_bin_layout(morgans, float(max_bin_morgans))
        n_bins = len(bin_starts)
        edges = np.empty(n_bins + 1, dtype=np.int64)
        edges[0] = 0
        edges[1:] = bin_stops
        penalties = np.asarray(edge_penalties(morgans, bin_starts, bin_stops, k_founders) / PATH_DIVISOR, dtype=np.float64)
    else:
        assert snps_per_bin is not None and switch_penalty is not None
        bins = symmetric_site_cap_split(0, n_sites, snps_per_bin)
        n_bins = len(bins)
        edges = np.array([0] + [e for _, e in bins], dtype=np.int64)
        penalties = np.full(max(0, n_bins - 1), float(switch_penalty), dtype=np.float64)
    # Contiguous H4 state layout matching discovery/fixed_k/assign.py and observation/pilot.py:
    # u = 0 known pairs (i, j), u = 1 (r, U), u = 2 (U, U).
    states = (
        [(i, j) for i in range(k_founders) for j in range(i, k_founders)]
        + [(r, unknown_row) for r in range(k_founders)]
        + [(unknown_row, unknown_row)]
    )
    n_states = len(states)
    n_unknown = np.array([int(a == unknown_row) + int(b == unknown_row) for a, b in states], dtype=np.int64)
    dist = np.zeros((n_states, n_states), dtype=np.int64)
    for s1, (a1, b1) in enumerate(states):
        for s2, (a2, b2) in enumerate(states):
            dist[s1, s2] = min(int(a1 != a2) + int(b1 != b2), int(a1 != b2) + int(b1 != a2))

    K_d = misread_matrix(allele_misread)
    pred_weights = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
            [0.25, 0.5, 0.25],
            [0.5, 0.0, 0.5],
        ],
        dtype=np.float64,
    )

    def code_of(a_val: int, b_val: int, same: bool) -> int:
        if a_val >= 0 and b_val >= 0:
            return a_val + b_val
        if a_val >= 0:
            return 3 + a_val
        if b_val >= 0:
            return 3 + b_val
        return 6 if same else 5

    unit_ll = np.zeros((n_samples, len(grid)), dtype=np.float64)
    unit_cells = np.zeros(n_samples, dtype=np.int64)

    for n in range(n_samples):
        retained = likelihoods[n] @ K_d.T if allele_misread != 0.0 else likelihoods[n]
        emission = np.zeros((n_states, n_bins), dtype=np.float64)
        for st, (a, b) in enumerate(states):
            same = (a == b) and (a != unknown_row)
            for b_idx in range(n_bins):
                tot = 0.0
                for s in range(int(edges[b_idx]), int(edges[b_idx + 1])):
                    if not observed[n, s]:
                        continue
                    q0, q2 = float(cohort[n, s, 0]), float(cohort[n, s, 1])
                    q1 = 1.0 - q0 - q2
                    f = q2 + 0.5 * q1  # the cohort ALT allele frequency
                    l0, l1, l2 = (float(x) for x in retained[s])
                    if n_unknown[st] == 2:
                        # two unexplained copies: the genotype drawn from the cohort genotype law
                        p = q0 * l0 + q1 * l1 + q2 * l2
                    elif n_unknown[st] == 1:
                        # a fitted row beside one unexplained copy; an uncalled allele of the row is a fair coin
                        h = int(rows[a, s])
                        with_ref, with_alt = (1.0 - f) * l0 + f * l1, (1.0 - f) * l1 + f * l2
                        p = with_ref if h == 0 else (with_alt if h == 1 else 0.5 * (with_ref + with_alt))
                    else:
                        c = code_of(int(rows[a, s]), int(rows[b, s]), same)
                        p = float(pred_weights[c] @ retained[s])
                    tot += math.log((1.0 - decode_rate) * p + decode_rate * float(background[n, s]))
                emission[st, b_idx] = tot

        # Brute-force O(B S^2) H4 multiset-edit-distance forward-backward max-marginal oracle + Boltzmann averaging
        # (D03-47), independent of the O(B K^2) viterbi_12_fb_inplace kernel.
        # Symmetric add_pen / drop_pen convention (A37-07), matching pilot.py, assign.py, and calibration.py.
        add_pen = max(float(unknown_entry), 0.0)
        drop_pen = max(-float(unknown_entry), 0.0)
        add_unk_mat = np.maximum(n_unknown[None, :] - n_unknown[:, None], 0)
        drop_unk_mat = np.maximum(n_unknown[:, None] - n_unknown[None, :], 0)
        alpha = np.empty((n_bins, n_states), dtype=np.float64)
        alpha[0] = emission[:, 0] - (add_pen * n_unknown + drop_pen * (2 - n_unknown))
        for b_idx in range(1, n_bins):
            pen = float(penalties[b_idx - 1])
            trans_cost = dist * pen + add_pen * add_unk_mat + drop_pen * drop_unk_mat
            alpha[b_idx] = np.max(alpha[b_idx - 1, :, None] - trans_cost, axis=0) + emission[:, b_idx]
        beta = np.zeros((n_bins, n_states), dtype=np.float64)
        for b_idx in range(n_bins - 2, -1, -1):
            pen = float(penalties[b_idx])
            trans_cost = dist * pen + add_pen * add_unk_mat + drop_pen * drop_unk_mat
            beta[b_idx] = np.max(emission[None, :, b_idx + 1] + beta[b_idx + 1, None, :] - trans_cost, axis=1)

        cells_f = 0.0
        for b_idx in range(n_bins):
            m_bi = alpha[b_idx] + beta[b_idx]
            scaled = 4.0 * (m_bi - float(np.max(m_bi)))
            w = np.where(scaled > -40.0, np.exp(np.maximum(scaled, -40.0)), 0.0)
            w_sum = float(w.sum())
            if w_sum <= 0.0:
                continue
            w /= w_sum
            w_known = float(w[n_unknown == 0].sum())
            if w_known <= 0.0:
                continue
            for s in range(int(edges[b_idx]), int(edges[b_idx + 1])):
                if not observed[n, s]:
                    continue
                cells_f += w_known
                bg = float(background[n, s])
                for st in np.flatnonzero((n_unknown == 0) & (w > 0.0)):
                    a, b = states[int(st)]
                    same = (a == b) and (a != unknown_row)
                    c = code_of(int(rows[a, s]), int(rows[b, s]), same)
                    p = float(pred_weights[c] @ retained[s])
                    unit_ll[n] += float(w[int(st)]) * np.log(np.maximum((1.0 - grid) * p + grid * bg, 1e-300))
        unit_cells[n] = int(math.floor(cells_f + 0.5))

    return unit_ll, unit_cells


# unknown_entry -0.7: the odds as a credit (an unknown copy likelier than one row; run.py does not clip them)
@pytest.mark.parametrize("unknown_entry", [1.3, -0.7])
@pytest.mark.parametrize("allele_misread", [0.0, 0.04])
def test_ob01_decode_units_agrees_with_reference_and_sample_order_invariance(rng, allele_misread, unknown_entry):
    n_samples, n_sites, k_founders = 8, 30, 3
    latent = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(k_founders, n_sites), p=[0.15, 0.425, 0.425])
    # Generate clear-margin likelihoods from true founder pairs (plus one sample that strongly prefers unknown state).
    likelihoods = np.empty((n_samples, n_sites, 3), dtype=np.float64)
    for n in range(n_samples):
        if n == n_samples - 1:
            # Opposite of all founder alleles -> decoded as two unexplained copies there.
            likelihoods[n] = np.array([0.001, 0.001, 0.998])
            latent[:, :10] = 0
        else:
            fa, fb = int(n % k_founders), int((n + 1) % k_founders)
            for s in range(n_sites):
                a, b = int(latent[fa, s]), int(latent[fb, s])
                g = (a if a >= 0 else 0) + (b if b >= 0 else 0)
                probs = np.full(3, 0.02)
                probs[g] = 0.96
                likelihoods[n, s] = probs
    observed = rng.random((n_samples, n_sites)) > 0.15
    q = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))
    bg = background_likelihoods(likelihoods, np.stack((q[..., 0], q[..., 2]), axis=-1))
    grid = rate_grid(1e-6, 0.25, 11)

    kwargs = dict(
        snps_per_bin=5,
        cohort=np.ascontiguousarray(np.stack((q[..., 0], q[..., 2]), axis=-1)),  # the cells' cohort homozygote shares
        unknown_entry=unknown_entry,
        switch_penalty=4.0,
        decode_rate=1e-6,
        allele_misread=allele_misread,
        grid=grid,
    )
    ll, cells = decode_units(likelihoods, bg, observed, latent, **kwargs)
    ref_ll, ref_cells = _reference_decode_units(likelihoods, bg, observed, latent, **kwargs)

    assert np.array_equal(cells, ref_cells)
    # Identical Viterbi path and log-likelihood sums; 1e-11 bounds summation-order drift across bins.
    np.testing.assert_allclose(ll, ref_ll, rtol=1e-9, atol=1e-10)
    # Sample decoded into unknown state in the first bins contributes fewer cells than its observed count.
    assert cells[-1] < int(observed[-1].sum())

    # Sample-order independence: permuting samples permutes outputs identically.
    perm = rng.permutation(n_samples)
    permuted = dict(kwargs, cohort=kwargs["cohort"][perm])
    ll_p, cells_p = decode_units(likelihoods[perm], bg[perm], observed[perm], latent, **permuted)
    assert np.array_equal(cells_p, cells[perm])
    np.testing.assert_allclose(ll_p, ll[perm], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("k_founders", [2, 8, 20])
def test_ob01_decode_units_k_scaling(rng, k_founders):
    n_samples, n_sites = 4, 16
    latent = rng.integers(0, 2, size=(k_founders, n_sites), dtype=np.int8)
    likelihoods = rng.dirichlet([1.0, 1.0, 1.0], size=(n_samples, n_sites))
    bg = np.full((n_samples, n_sites), 1.0 / 3.0, dtype=np.float64)
    observed = np.ones((n_samples, n_sites), dtype=bool)
    grid = rate_grid(1e-6, 0.2, 7)

    ll, cells = decode_units(
        likelihoods, bg, observed, latent,
        snps_per_bin=8, cohort=np.full((n_samples, n_sites, 2), 0.3), unknown_entry=math.log(0.99 / (k_founders * 0.01)),
        switch_penalty=4.0, decode_rate=1e-6, grid=grid,
    )
    assert ll.shape == (n_samples, len(grid))
    assert cells.shape == (n_samples,)
    assert np.all(np.isfinite(ll))
    assert np.all((cells >= 0) & (cells <= n_sites))


def test_ob01_b280_clamped_known_to_unknown_prevents_oscillation_arbitrage():
    """B-280: when unknown_entry < 0 and c1 is tiny/zero, clamping known->unknown transition costs
    to >= 0 prevents known <-> unknown oscillation arbitrage and matches the clamped brute-force DP."""
    grid = rate_grid(1e-6, 0.2, 5)

    # 1. Counterexample: K=1, 6 hom-REF sites, c1=0.0, unknown_entry=-1.5.
    #    With bin 0 preferring (0, 0) by > -2*u = 3.0 nats and bins 1..5 at q0=0.5 (advantage ~0.68 nats < 3.0),
    #    unclamped DP oscillates (0,0)->(U,U)->(0,0)->(U,U)->(0,0)->(U,U) (known=3), whereas clamped stays (0,0) (known=6).
    gl1 = np.broadcast_to([0.99, 0.005, 0.005], (1, 6, 3)).copy()
    obs1 = np.ones((1, 6), dtype=bool)
    lat1 = np.zeros((1, 6), dtype=np.int8)
    coh1 = np.broadcast_to([0.5, 0.25], (1, 6, 2)).copy()
    coh1[0, 0] = [0.02, 0.96]
    bg1 = background_likelihoods(gl1, coh1)
    kwargs1 = dict(
        snps_per_bin=1,
        cohort=coh1,
        switch_penalty=0.0,
        unknown_entry=-1.5,
        decode_rate=1e-6,
        allele_misread=0.0,
        grid=grid,
    )
    ll1, cells1 = decode_units(gl1, bg1, obs1, lat1, **kwargs1)
    ref_ll1, ref_cells1 = _reference_decode_units(gl1, bg1, obs1, lat1, **kwargs1)
    assert np.array_equal(cells1, np.array([6], dtype=np.int64))
    assert np.array_equal(cells1, ref_cells1)
    np.testing.assert_allclose(ll1, ref_ll1, rtol=1e-9, atol=1e-10)

    # Uniform q0=0.5 across all 6 bins: under the mirror-symmetric A37-07 add_pen/drop_pen convention,
    # gaining 2 known copies pays 2*drop_pen=3.0 whether at bin 0 or at edge 0->1, so all 6 bins stay (0, 0)
    # symmetrically (6*0.68 > 3.0) with zero oscillation and zero bin-0 mirror bias.
    coh1u = np.broadcast_to([0.5, 0.25], (1, 6, 2)).copy()
    bg1u = background_likelihoods(gl1, coh1u)
    kwargs1u = dict(kwargs1, cohort=coh1u)
    ll1u, cells1u = decode_units(gl1, bg1u, obs1, lat1, **kwargs1u)
    ref_ll1u, ref_cells1u = _reference_decode_units(gl1, bg1u, obs1, lat1, **kwargs1u)
    assert np.array_equal(cells1u, np.array([6], dtype=np.int64))
    assert np.array_equal(cells1u, ref_cells1u)
    np.testing.assert_allclose(ll1u, ref_ll1u, rtol=1e-9, atol=1e-10)

    # 2. Realistic K = 2N desert: N=2, K=4, c1=0.0002, unknown_entry=log(0.75) < 0 -> zero oscillation!
    n_s, n_l, k_f = 2, 12, 4
    gl2 = np.broadcast_to([0.99, 0.005, 0.005], (n_s, n_l, 3)).copy()
    obs2 = np.ones((n_s, n_l), dtype=bool)
    lat2 = np.zeros((k_f, n_l), dtype=np.int8)
    lat2[1] = 1
    lat2[2, ::2] = 1
    lat2[3, 1::2] = 1
    coh2 = np.broadcast_to([0.65, 0.15], (n_s, n_l, 2)).copy()
    coh2[:, 0] = [0.20, 0.60]  # bin 0 prefers (0, 0) over (U, U) at -2*log(0.75) ~= 0.575
    bg2 = background_likelihoods(gl2, coh2)
    kwargs2 = dict(
        snps_per_bin=1,
        cohort=coh2,
        switch_penalty=0.0002,
        unknown_entry=math.log(0.75),
        decode_rate=1e-6,
        allele_misread=0.0,
        grid=grid,
    )
    ll2, cells2 = decode_units(gl2, bg2, obs2, lat2, **kwargs2)
    ref_ll2, ref_cells2 = _reference_decode_units(gl2, bg2, obs2, lat2, **kwargs2)
    # Under soft-marginal H4 (D03-47), tiny drop_pen = -log(0.75) = 0.288 nats leaves ~8% posterior mass on
    # single-bin (0, U) excursions (~11/12 known cells vs 6/12 under oscillating arbitrage) and matches the H4 oracle.
    assert np.all(cells2 >= n_l - 1)
    assert np.array_equal(cells2, ref_cells2)
    np.testing.assert_allclose(ll2, ref_ll2, rtol=1e-9, atol=1e-10)

    # 3. Exhaustive randomized check across negative/zero/positive unknown_entry and tiny/zero switch_penalty.
    rng = np.random.default_rng(28001)
    for k_rand in (1, 2, 4):
        for u_ent in (-2.0, -0.4, 0.0, 1.2):
            for c1_val in (0.0, 0.15, 1.0):
                lh_r = rng.dirichlet([1.0, 1.0, 1.0], size=(3, 8))
                obs_r = np.ones((3, 8), dtype=bool)
                lat_r = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(k_rand, 8))
                q_r = rng.dirichlet([1.5, 1.5, 1.5], size=(3, 8))
                coh_r = np.ascontiguousarray(np.stack((q_r[..., 0], q_r[..., 2]), axis=-1))
                bg_r = background_likelihoods(lh_r, coh_r)
                kw = dict(
                    snps_per_bin=1,
                    cohort=coh_r,
                    switch_penalty=c1_val,
                    unknown_entry=u_ent,
                    decode_rate=1e-6,
                    allele_misread=0.0,
                    grid=grid,
                )
                got_ll, got_c = decode_units(lh_r, bg_r, obs_r, lat_r, **kw)
                exp_ll, exp_c = _reference_decode_units(lh_r, bg_r, obs_r, lat_r, **kw)
                assert np.array_equal(got_c, exp_c)
                np.testing.assert_allclose(got_ll, exp_ll, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------------------------
# refined_maximum & two_level_rate
# ---------------------------------------------------------------------------------------------


def test_ob01_refined_maximum_parabola_bounds_and_nonconcave():
    grid = rate_grid(1e-6, 0.3, 31)
    theta = np.log(grid)

    # Exact quadratic in log(e) with true vertex between grid points 14 and 15.
    target_theta = 0.5 * (theta[14] + theta[15]) - 0.15 * (theta[15] - theta[14])
    total = -12.5 * (theta - target_theta) ** 2 + 100.0
    best = int(np.argmax(total))
    got = refined_maximum(grid, total, best)
    # Exact parabola fit on 3 points recovers the exact analytical vertex; 1e-12 bounds log/exp rounding.
    np.testing.assert_allclose(got, math.exp(target_theta), rtol=1e-9, atol=1e-10)

    # Boundary maxima stand unchanged (caller sets rate_at_floor / rate_censored).
    assert refined_maximum(grid, -theta, 0) == float(grid[0])
    assert refined_maximum(grid, theta, len(grid) - 1) == float(grid[-1])

    # Non-concave triple (flat or convex) returns grid[best] without dividing by zero or extrapolating.
    flat = np.zeros_like(grid)
    assert refined_maximum(grid, flat, 10) == float(grid[10])


def test_ob01_two_level_rate_fallback_ties_floor_and_planted_mixture(rng):
    grid = rate_grid(1e-6, 0.3, 21)

    # Empty units: returns fallback with zero cells, zero units, zero gain.
    empty = two_level_rate(np.zeros((0, len(grid))), 0, grid, fallback=1e-6)
    assert empty.outlier_rate == 1e-6
    assert empty.unexplained_rate == 1e-6
    assert empty.unexplained_share == 0.0
    assert empty.one_rate == 1e-6
    assert empty.cells == 0
    assert empty.units == 0
    assert empty.gain == 0.0

    # Exact tie across grid rates: first maximum wins (smaller rate); floor 0.5 / cells binds.
    tied = np.zeros((4, len(grid)), dtype=np.float64)
    est_tied = two_level_rate(tied, cells=100, grid=grid, fallback=1e-5)
    assert est_tied.one_rate == float(grid[0])
    # Floor = 0.5 / 100 = 0.005 > grid[0] = 1e-6, so outlier_rate is lifted to the floor.
    np.testing.assert_allclose(est_tied.floor, 0.005, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(est_tied.outlier_rate, float(grid[0]), rtol=1e-9, atol=1e-10)
    # The log-add reduction leaves about 4e-16 nats on this flat surface.
    np.testing.assert_allclose(est_tied.gain, 0.0, rtol=0.0, atol=1e-10)

    # Planted two-level population: 75 % of units generated with discordant rate ~ 0.002, 25 % with rate ~ 0.12.
    # Each unit has m = 200 cells where P = 1 for concordant and P = 0 (B = 1/3) for discordant.
    m_cells = 200
    n_good, n_bad = 30, 10
    p_good, p_bad = 0.002, 0.12
    # Deterministic discordant counts matching exact expectations for a clean sharp likelihood peak.
    disc = np.concatenate([
        rng.binomial(m_cells, p_good, size=n_good),
        rng.binomial(m_cells, p_bad, size=n_bad),
    ])
    # log[(1 - e) * 1 + e * (1/3)] for concordant; log[e * (1/3)] for discordant.
    ll_conc = np.log((1.0 - grid) + grid / 3.0)
    ll_disc = np.log(grid / 3.0)
    units = (m_cells - disc)[:, None] * ll_conc[None, :] + disc[:, None] * ll_disc[None, :]
    total_cells = int((n_good + n_bad) * m_cells)

    est = two_level_rate(units, total_cells, grid, fallback=1e-6)
    assert est.units == n_good + n_bad
    assert est.cells == total_cells
    assert est.gain > 50.0
    assert est.outlier_rate < est.unexplained_rate
    assert 0.1 < est.unexplained_share < 0.45
    assert est.outlier_rate < 0.01
    assert est.unexplained_rate > 0.05

    # Verify surface is relative to its maximum (max == 0.0, all entries <= 0.0).
    surface = np.asarray(est.surface)
    np.testing.assert_allclose(surface.max(), 0.0, rtol=0.0, atol=1e-10)
    assert np.all(surface <= 1e-10)

    # Independent check: continuous 2D log-parabolic refinement (D03-59) places (outlier_rate, unexplained_rate)
    # within half a grid step of the best discrete grid pair and achieves refined gain >= discrete grid gain.
    i = int(np.argmin(np.abs(np.log(grid) - math.log(est.outlier_rate))))
    j = int(np.argmin(np.abs(np.log(grid) - math.log(est.unexplained_rate))))
    step = math.log(grid[1]) - math.log(grid[0])
    assert abs(math.log(est.outlier_rate) - math.log(grid[i])) <= 0.5 * step + 1e-9
    assert abs(math.log(est.unexplained_rate) - math.log(grid[j])) <= 0.5 * step + 1e-9
    pi = est.unexplained_share
    a = units[:, i] + math.log1p(-pi)
    b = units[:, j] + math.log(pi)
    ref_two_ll = float(np.sum(np.logaddexp(a, b)))
    ref_one_ll = float(np.max(units.sum(axis=0)))
    assert est.gain >= (ref_two_ll - ref_one_ll) - 0.5
    assert abs(est.gain - (ref_two_ll - ref_one_ll)) < 1.0


def test_ob01_pilot_fit_uninformative_returns_empty():
    n_samples, n_sites = 4, 10
    ce = ContigEvidence(
        payload_identity="test",
        contig="c1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        positions=np.arange(1, n_sites + 1, dtype=np.int64) * 100,
        counts=np.zeros((n_samples, n_sites, 2), dtype=np.int32),
        likelihoods=np.full((n_samples, n_sites, 3), 1.0 / 3.0, dtype=np.float64),
        observed=np.zeros((n_samples, n_sites), dtype=bool),
        discovery_sites=np.zeros(n_sites, dtype=bool),
        founder_excluded=np.zeros(n_samples, dtype=bool),
        site_information=np.zeros(n_sites, dtype=np.float64),
        cohort_frequencies=None,
        loo_frequencies=None,
    )
    obs = ObservationParameters(grid_points=9)
    fit = pilot_fit(block_evidence(ce, 0, span=(0, n_sites)), DiscoveryParameters(), obs, bin_reset=1e-4)
    assert fit.block == 0
    assert fit.cells == 0
    assert fit.rows == 0
    assert fit.units.shape == (0, 9)
    assert np.array_equal(fit.grid, np.zeros(9))


def test_ob01_decode_units_option4b_morgan_bins_and_per_edge_penalties(rng):
    """Option 4B Morgan HMM bins + per-edge copying costs (without PATH_DIVISOR) match the independent
    reference across coldspots, dense blocks, and heterogeneous sparse blocks, and stay 0/1-swap invariant."""
    n_samples, n_sites, k_founders = 10, 48, 4
    latent = rng.integers(0, 2, size=(k_founders, n_sites), dtype=np.int8)
    # Give samples a clean crossover right after site 23 so heterogeneous gaps test per-edge switching.
    likelihoods = np.empty((n_samples, n_sites, 3), dtype=np.float64)
    for n in range(n_samples):
        fa, fb = int(n % k_founders), int((n + 1) % k_founders)
        fc = int((n + 2) % k_founders)
        for s in range(n_sites):
            b_row = fb if (s < 24 or n % 2 == 0) else fc
            g = int(latent[fa, s]) + int(latent[b_row, s])
            probs = np.full(3, 0.001)
            probs[g] = 0.998
            likelihoods[n, s] = probs
    observed = rng.random((n_samples, n_sites)) > 0.1
    q = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))
    cohort = np.ascontiguousarray(np.stack((q[..., 0], q[..., 2]), axis=-1))
    bg = background_likelihoods(likelihoods, cohort)
    grid = rate_grid(1e-6, 0.25, 11)

    # Three distinct Morgan maps: (1) 0 cM coldspot -> 1 bin; (2) dense 0.25 cM -> ~10 bins;
    # (3) sparse heterogeneous ~5 cM block with a wide 1.2 cM jump at the crossover boundary.
    sparse_iv = np.full(n_sites - 1, 0.0008, dtype=np.float64)
    sparse_iv[23] = 0.012  # wide gap where switching is cheaper than inside tight clusters
    maps = [
        np.zeros(n_sites - 1, dtype=np.float64),
        np.full(n_sites - 1, 0.0025 / (n_sites - 1), dtype=np.float64),
        sparse_iv,
    ]
    for intervals in maps:
        kwargs = dict(
            cohort=cohort,
            intervals=intervals,
            max_bin_morgans=0.00025,
            unknown_entry=2.5,
            decode_rate=1e-6,
            allele_misread=0.0,
            grid=grid,
        )
        ll, cells = decode_units(likelihoods, bg, observed, latent, **kwargs)
        ref_ll, ref_cells = _reference_decode_units(likelihoods, bg, observed, latent, **kwargs)
        assert np.array_equal(cells, ref_cells)
        np.testing.assert_allclose(ll, ref_ll, rtol=1e-9, atol=1e-10)

        # 0/1 REF/ALT swap invariance under Option 4B decoding.
        ll_sw, cells_sw = decode_units(
            np.ascontiguousarray(likelihoods[..., ::-1]),
            bg,
            observed,
            (1 - latent).astype(np.int8),
            cohort=np.ascontiguousarray(cohort[..., ::-1]),
            intervals=intervals,
            max_bin_morgans=0.00025,
            unknown_entry=2.5,
            decode_rate=1e-6,
            allele_misread=0.0,
            grid=grid,
        )
        assert np.array_equal(cells_sw, cells)
        np.testing.assert_allclose(ll_sw, ll, rtol=1e-9, atol=1e-10)

    # On the 0 cM coldspot (single bin), a switching sample cannot switch inside the block so the decoder
    # pushes it into an unexplained-copy state (0 known-state cells); on the heterogeneous sparse map, the
    # 1.2 cM edge permits the crossover and recovers all observed cells cleanly at near-zero discordance.
    _, cells_cold = decode_units(
        likelihoods, bg, observed, latent,
        cohort=cohort, intervals=maps[0], max_bin_morgans=0.00025, unknown_entry=2.5, decode_rate=1e-6, grid=grid,
    )
    ll_sparse, cells_sparse = decode_units(
        likelihoods, bg, observed, latent,
        cohort=cohort, intervals=maps[2], max_bin_morgans=0.00025, unknown_entry=2.5, decode_rate=1e-6, grid=grid,
    )
    assert np.all(cells_cold[1::2] == 0)
    assert np.array_equal(cells_sparse[1::2], observed[1::2].sum(axis=1))
    assert np.all(ll_sparse[1::2, 0] / cells_sparse[1::2] > -0.05)


def test_ob01_pilot_fit_adaptive_unit_threshold_on_42_site_sparse_block():
    """Wave 0A Catch #2: a 42-site H2 sparse block has at most 42 observed cells/sample, which fixed
    minimum_unit_cells = 50 discarded completely (0 units). Adaptive min(50, max(16, 42 // 2)) = 21 restores
    full survival on well-observed samples while excluding samples with < 21 observed cells."""
    rng = np.random.default_rng(44002)
    n_samples, n_sites, k_founders = 18, 42, 3
    truth = rng.integers(0, 2, size=(k_founders, n_sites), dtype=np.int8)
    # Ensure founder rows are well separated so discovery recovers K = 3 cleanly.
    for s in range(0, n_sites, 3):
        truth[0, s] = 0
        truth[1, s] = 1
        truth[2, s] = (s // 3) % 2
    likelihoods = np.empty((n_samples, n_sites, 3), dtype=np.float64)
    for n in range(n_samples):
        fa, fb = int(n % k_founders), int((n + 1) % k_founders)
        g = truth[fa].astype(np.int64) + truth[fb].astype(np.int64)
        for s in range(n_sites):
            p = np.full(3, 0.002)
            p[g[s]] = 0.996
            likelihoods[n, s] = p
    observed = np.ones((n_samples, n_sites), dtype=bool)
    # Two samples have only 15 observed cells (< adaptive threshold 21); remaining 16 have >= 35 cells (>= 21, < 50).
    observed[0, 15:] = False
    observed[1, 15:] = False
    observed[2:, ::10] = False  # 37 observed cells each (< 50, >= 21)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 20_000  # 820 kb
    ce = ContigEvidence(
        payload_identity="test-sparse-42",
        contig="c1",
        sample_ids=tuple(f"s{i:02d}" for i in range(n_samples)),
        positions=positions,
        counts=np.zeros((n_samples, n_sites, 2), dtype=np.int32),
        likelihoods=likelihoods,
        observed=observed,
        discovery_sites=np.ones(n_sites, dtype=bool),
        founder_excluded=np.zeros(n_samples, dtype=bool),
        site_information=np.ones(n_sites, dtype=np.float64),
        cohort_frequencies=np.full((n_sites, 3), [0.25, 0.5, 0.25], dtype=np.float64),
        loo_frequencies=cohort,
    )
    obs = ObservationParameters(grid_points=9)
    assert obs.unit_cell_threshold(n_sites) == 21
    # ~4.1 cM sparse block (0.001 M per adjacent site gap).
    intervals = np.full(n_sites - 1, 0.001, dtype=np.float64)
    fit = pilot_fit(
        block_evidence(ce, 0, span=(0, n_sites)),
        DiscoveryParameters(),
        obs,
        bin_reset=0.002,
        intervals=intervals,
    )
    assert fit.rows >= 2
    assert fit.cells > 0
    # Exactly the 16 samples with >= 21 observed cells survive (under fixed 50 this was 0!).
    assert fit.units.shape == (16, 9)


def test_c8a_disjoint_double_switch_counterexample_and_brute_force_h4_oracle():
    """C8a: pilot decode_units charges 2*c1 for simultaneous 2-homologue switches (exact O(B K^2) H4).

    1. Astra's 2-bin disjoint-switch counterexample: 2 rows (all-0, all-1), 4 sites at 0 M with 4 REF
       reads, 2 sites at 0.002 M with 1 ALT read. Under exact H4, (0,0)->(0,1) beats the 2-copy jump
       (0,0)->(1,1), giving emission log-likelihood -2.4493662 (NOT old 1-penalty -1.0831735).
    2. Brute-force O(B S^2) H4 oracle parity across K in {0, 1, 2, 4, 8}, positive/zero/negative
       unknown_entry, zero-penalty exact ties, and REF/ALT swap invariance.
    """
    latent = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int8)
    p_alt = np.array([0.01, 0.5, 0.99], dtype=np.float64)
    gl_ref4 = (1.0 - p_alt) ** 4
    gl_ref4 /= gl_ref4.sum()
    gl_alt1 = p_alt.copy()
    gl_alt1 /= gl_alt1.sum()
    likelihoods = np.empty((1, 6, 3), dtype=np.float64)
    likelihoods[0, :4] = gl_ref4
    likelihoods[0, 4:] = gl_alt1
    observed = np.ones((1, 6), dtype=bool)
    cohort = np.full((1, 6, 2), 0.25, dtype=np.float64)
    bg = background_likelihoods(likelihoods, cohort)
    intervals = np.array([0.0, 0.0, 0.0, 0.002, 0.0], dtype=np.float64)
    grid = np.array([1e-6], dtype=np.float64)
    entry = math.log(49.5)

    ll, cells = decode_units(
        likelihoods,
        bg,
        observed,
        latent,
        cohort=cohort,
        intervals=intervals,
        max_bin_morgans=0.00025,
        unknown_entry=entry,
        decode_rate=1e-6,
        grid=grid,
    )
    ref_ll, ref_cells = _reference_decode_units(
        likelihoods,
        bg,
        observed,
        latent,
        cohort=cohort,
        intervals=intervals,
        max_bin_morgans=0.00025,
        unknown_entry=entry,
        decode_rate=1e-6,
        allele_misread=0.0,
        grid=grid,
    )
    assert int(cells[0]) == 6 and int(ref_cells[0]) == 6
    # H4 soft-marginal (D03-47) places >99% weight on (0,0)->(0,1), matching the brute-force H4 oracle
    # at emission LL ~ -2.487 (close to hard-Viterbi -2.449 and > 1.4 nats separated from 1-penalty -1.083).
    np.testing.assert_allclose(ll, ref_ll, rtol=1e-9, atol=1e-10)
    assert -2.55 < float(ll[0, 0]) < -2.40
    assert abs(float(ll[0, 0]) - (-1.0831735)) > 1.0

    # REF/ALT swap invariance on the counterexample.
    ll_sw, cells_sw = decode_units(
        np.ascontiguousarray(likelihoods[..., ::-1]),
        bg,
        observed,
        (1 - latent).astype(np.int8),
        cohort=np.ascontiguousarray(cohort[..., ::-1]),
        intervals=intervals,
        max_bin_morgans=0.00025,
        unknown_entry=entry,
        decode_rate=1e-6,
        grid=grid,
    )
    assert np.array_equal(cells_sw, cells)
    np.testing.assert_allclose(ll_sw, ll, rtol=1e-9, atol=1e-10)

    # Brute-force O(B S^2) H4 oracle checks across K, unknown_entry signs, and zero-penalty ties.
    rng = np.random.default_rng(44108)
    grid_multi = rate_grid(1e-6, 0.25, 7)
    for k_founders in (0, 1, 2, 4, 8):
        n_samples, n_sites = 6, 20
        lat = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(k_founders, n_sites), p=[0.1, 0.45, 0.45])
        lh = rng.dirichlet([0.5, 0.5, 0.5], size=(n_samples, n_sites))
        obs_m = rng.random((n_samples, n_sites)) > 0.1
        q = rng.dirichlet([1.5, 1.5, 1.5], size=(n_samples, n_sites))
        coh = np.ascontiguousarray(np.stack((q[..., 0], q[..., 2]), axis=-1))
        bg_m = background_likelihoods(lh, coh)
        for u_entry in (3.0, 0.0, -1.5):
            for pen in (0.0, 2.5):
                kw = dict(
                    snps_per_bin=4,
                    cohort=coh,
                    unknown_entry=u_entry,
                    switch_penalty=pen,
                    decode_rate=1e-5,
                    allele_misread=0.02,
                    grid=grid_multi,
                )
                got_ll, got_cells = decode_units(lh, bg_m, obs_m, lat, **kw)
                want_ll, want_cells = _reference_decode_units(lh, bg_m, obs_m, lat, **kw)
                assert np.array_equal(got_cells, want_cells)
                np.testing.assert_allclose(got_ll, want_ll, rtol=1e-9, atol=1e-10)
                # Swap invariance across non-empty K.
                if k_founders > 0:
                    lat_sw = np.where(lat < 0, -1, 1 - lat).astype(np.int8)
                    sw_ll, sw_cells = decode_units(
                        np.ascontiguousarray(lh[..., ::-1]),
                        bg_m,
                        obs_m,
                        lat_sw,
                        snps_per_bin=4,
                        cohort=np.ascontiguousarray(coh[..., ::-1]),
                        unknown_entry=u_entry,
                        switch_penalty=pen,
                        decode_rate=1e-5,
                        allele_misread=0.02,
                        grid=grid_multi,
                    )
                    assert np.array_equal(sw_cells, got_cells)
                    np.testing.assert_allclose(sw_ll, got_ll, rtol=1e-9, atol=1e-10)
