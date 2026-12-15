"""Release 4.44 unit tests for D-proc(a) (painting-scale MAP-EM mass estimator) and N-paint A9 (dead label_error removal).

Covers:
1. Per-bin BACKGROUND marginal accumulator ``background_bins`` in both scalar (``fidelity.chain_statistics``)
   and read-state (``read_decode.chain_statistics`` / ``read_chain.read_chain_kernel`` with checkpointing) modes.
2. ``fidelity.mass_objective`` and ``fidelity.mass_update``: exact formula, strict concavity, dense-grid
   maximisation, complete-data truth recovery across absent-copy shares (0.001..0.40), exact chromosome-mirror
   symmetry, and degenerate edge cases (n_classes=0, zero tracks, 1-bin components, boundary hits).
3. ``fidelity.estimate_chain`` end-to-end in scalar and read-state modes: missing-founder recovery, clean/tract
   separation, MAP-objective monotonicity from tiny initial mass (f3c2 regime), REF/ALT swap invariance,
   chromosome-mirror, batch-size and thread-count invariance (including strict interior optima across all four
   parameters), direct edge cases (mass=0.0/1.0, estimate_mass=False, n_bins=1, n_classes=0, tracks=0, morgans=0),
   and zero undeclared Numba overloads (with live kernel invocation inside the test).
4. ``stages/painting/repaint.py`` (N-paint A9): leaves ``ComponentPainting.label_error is None`` while keeping all
   active fields identical, and provenance/docstrings reflect 4.44 decisions (including retired A11 exclusion).
"""

from __future__ import annotations

import ast
import math
from dataclasses import replace
from pathlib import Path

import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.painting import ComponentPainting, painting_from_payload, painting_to_payload
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.painting import fidelity, read_chain, read_decode, transitions
from haplotype_reconstruction.science.painting.parameters import (
    EM_DECREASE_NATS,
    EM_DECREASE_RELATIVE,
    ERROR_RATE_BOUNDS,
    MASS_BOUNDS,
    MASS_PRIOR_ALPHA,
    RATE_BOUNDS,
    SHARE_BOUNDS,
    PaintingParameters,
)
from haplotype_reconstruction.science.painting.read_decode import ReadEmissions
from haplotype_reconstruction.science.painting.read_factor import swap_classes
from haplotype_reconstruction.stages.painting import compute as painting_compute
from haplotype_reconstruction.stages.painting import repaint as painting_repaint
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr08")

ROOT = Path(__file__).resolve().parents[3]


def _make_read_batch(
    raw: np.ndarray,
    n_labels: int,
    rng: np.random.Generator,
    *,
    minor: int = 1,
    nontrivial_matrices: bool = True,
) -> ReadEmissions:
    """Build a synthetic ReadEmissions batch matching ``raw`` [N, S*S, B] with symmetric/reversible read matrices."""
    n_samples, _, n_bins = raw.shape
    n_unordered = n_labels * (n_labels + 1) // 2
    width = 2 * minor + 3
    read = np.zeros((n_samples, n_unordered, n_bins, width, width), dtype=np.float32)
    if nontrivial_matrices:
        perm = swap_classes(minor)
        for s in range(n_samples):
            for u in range(n_unordered):
                for b in range(n_bins):
                    # Positive symmetric transition-like matrix invariant under homologue swap.
                    a = rng.uniform(0.05, 0.5, size=(width, width))
                    mat = 0.25 * (a + a.T + a[np.ix_(perm, perm)] + a[np.ix_(perm, perm)].T)
                    mat /= mat.sum(axis=1, keepdims=True)
                    read[s, u, b] = mat.astype(np.float32)
    else:
        for c in range(width):
            read[:, :, :, c, c] = 1.0
    read_log = rng.normal(0.0, 0.1, size=(n_samples, n_unordered, n_bins)) if nontrivial_matrices else np.zeros(
        (n_samples, n_unordered, n_bins), dtype=np.float64
    )
    initial = np.full((n_samples, width), 1.0 / width, dtype=np.float64)
    return ReadEmissions(raw=raw.copy(), read=read, read_log=read_log, initial=initial, minor=minor)


def _reverse_read_batch(batch: ReadEmissions) -> ReadEmissions:
    """Reverse bin order of a ReadEmissions batch for chromosome-mirror symmetry tests.

    Time-reversing a reversible read operator M (pi_i M_ij = pi_j M_ji, uniform pi here) transposes M on each bin.
    """
    return ReadEmissions(
        raw=np.ascontiguousarray(batch.raw[:, :, ::-1]),
        read=np.ascontiguousarray(np.swapaxes(batch.read[:, :, ::-1], -1, -2)),
        read_log=np.ascontiguousarray(batch.read_log[:, :, ::-1]),
        initial=batch.initial.copy(),
        minor=batch.minor,
    )


def _bg_marginal_from_label_masses(masses: np.ndarray, n_labels: int) -> np.ndarray:
    """Reference per-sample per-bin expected BACKGROUND track count from full label_masses [N, 2*S*S, B]."""
    width = n_labels * n_labels
    lm = masses[:, width : 2 * width, :]
    bg = n_labels - 1
    t1 = lm[:, bg * n_labels : (bg + 1) * n_labels, :].sum(axis=1)
    t2 = lm[:, bg::n_labels, :].sum(axis=1)
    return t1 + t2


# --------------------------------------------------------------------------- 1. background_bins kernel accumulator


@pytest.mark.parametrize(
    "capable",
    [
        np.array([1, 1, 0], dtype=np.int64),
        np.array([1, 0, 1, 0], dtype=np.int64),
        np.array([0, 0, 0], dtype=np.int64),
        np.array([0], dtype=np.int64),
    ],
)
@pytest.mark.parametrize("n_bins", [1, 7])
def test_scalar_and_read_background_bins_match_label_masses(capable, n_bins):
    """Both scalar and read-state chain_statistics accumulate exact per-bin BACKGROUND copies with zero S*S*B tensor."""
    rng = np.random.default_rng(44401 + 31 * len(capable) + n_bins)
    n_samples = 4
    n_labels = len(capable)
    tracks = fidelity.track_states(capable)
    raw = rng.normal(0.0, 1.5, size=(n_samples, n_labels * n_labels, n_bins))
    raw = 0.5 * (raw + raw.reshape(n_samples, n_labels, n_labels, n_bins).swapaxes(1, 2).reshape(raw.shape))
    morgans = rng.uniform(0.005, 0.03, size=max(n_bins - 1, 0))
    edge_bp = rng.uniform(2000.0, 12000.0, size=max(n_bins - 1, 0))
    dest = transitions.destination_law(n_labels, 0.12)
    trans = transitions.track_transition(transitions.reset_probabilities(morgans, 3.0), dest)
    fid = fidelity.fidelity_table(edge_bp, 0.04, 2e-4)
    eligible = np.array([True, False, True, True], dtype=np.bool_)

    # Scalar mode: stays=True returns (..., background_stays, background_bins); matches label_masses reference.
    em = fidelity.structured_emissions(raw, tracks)
    scalar_ref = fidelity.chain_statistics(
        em, tracks, capable, trans, fid, 0.04, eligible, dest,
        want_masses=True, label_masses=True, stays=True,
    )
    scalar_light = fidelity.chain_statistics(
        em, tracks, capable, trans, fid, 0.04, eligible, dest, stays=True,
    )
    expected_scalar = _bg_marginal_from_label_masses(scalar_ref[10], n_labels)
    assert scalar_light[10].shape == (0, 0, n_bins)  # zero S*S*B allocation
    assert scalar_light[12].shape == (n_samples, n_bins)
    # Sum over S^2 posterior weights vs direct backward accumulation (AGENTS.md §2.6: well above float64 ULP drift).
    assert_allclose(scalar_light[12], expected_scalar, rtol=1e-9, atol=1e-10)
    assert_allclose(scalar_ref[12], expected_scalar, rtol=1e-9, atol=1e-10)
    assert_array_equal(scalar_light[12][1], np.zeros(n_bins))  # ineligible sample stays zero

    # Read-state mode: matches label_masses reference and stays invariant under checkpoint_stride.
    batch = _make_read_batch(raw, n_labels, rng, minor=1, nontrivial_matrices=True)
    read_ref = read_decode.chain_statistics(
        batch, tracks, capable, trans, fid, 0.04, eligible, dest,
        want_masses=True, label_masses=True, stays=True,
    )
    read_light = read_decode.chain_statistics(
        batch, tracks, capable, trans, fid, 0.04, eligible, dest, stays=True,
    )
    expected_read = _bg_marginal_from_label_masses(read_ref[10], n_labels)
    assert read_light[10].shape == (0, 0, n_bins)  # zero S*S*B allocation
    assert read_light[12].shape == (n_samples, n_bins)
    # Read-state direct backward accumulation vs S^2 label_masses sum (AGENTS.md §2.6: well above float64 ULP drift).
    assert_allclose(read_light[12], expected_read, rtol=1e-9, atol=1e-10)
    assert_allclose(read_ref[12], expected_read, rtol=1e-9, atol=1e-10)
    assert_array_equal(read_light[12][1], np.zeros(n_bins))

    if n_bins > 2:
        unordered, swap = read_decode._maps(tracks, n_labels)
        r_mat, r_log, entry, perm = batch.chain_inputs()
        init = fidelity.initial_log(tracks, capable, 0.04, dest)
        ckpt_out = read_chain.read_chain_kernel(
            em, r_mat, r_log, unordered, swap, perm, entry,
            tracks.labels, tracks.fidelity, tracks.error_of, capable, init,
            trans, fid, 0.04, eligible, False, False, False, False,
            need_stats=True, checkpoint_stride=2,
        )
        # Checkpointed read-state forward-backward vs uncheckpointed reference (AGENTS.md §2.6: well above float64 ULP drift).
        assert_allclose(ckpt_out[13], expected_read, rtol=1e-9, atol=1e-10)
        no_stats = read_chain.read_chain_kernel(
            em, r_mat, r_log, unordered, swap, perm, entry,
            tracks.labels, tracks.fidelity, tracks.error_of, capable, init,
            trans, fid, 0.04, eligible, False, False, False, False,
            need_stats=False, checkpoint_stride=2,
        )
        assert no_stats[13].shape == (0, n_bins)


# --------------------------------------------------------------------------- 2. mass_objective & mass_update


def test_mass_objective_formula_concavity_and_mirror_symmetry():
    """mass_objective matches the documented formula, is strictly concave on (0, 1), and is mirror-symmetric."""
    rng = np.random.default_rng(44402)
    morgans = rng.uniform(0.0, 0.04, size=25)
    morgans[[3, 14]] = 0.0
    bg_stays = rng.uniform(0.0, 2.0, size=25)
    class_stays = rng.uniform(5.0, 18.0, size=25)
    bg_draws, class_draws = 3.7, 24.3
    rate, n_classes, alpha = 2.5, 6, MASS_PRIOR_ALPHA
    w = 0.14

    rho = transitions.reset_probabilities(morgans, rate)
    expected = (
        (bg_draws + alpha) * math.log(w)
        + (class_draws + alpha) * math.log1p(-w)
        + float(np.sum(bg_stays * np.log1p(-rho * (1.0 - w)) + class_stays * np.log1p(-rho * (1.0 - (1.0 - w) / n_classes))))
    )
    val = fidelity._mass_objective_rho(w, bg_draws, class_draws, bg_stays, class_stays, rho, n_classes, alpha)
    # Direct sum vs ordered_sum over 25 edges (AGENTS.md §2.6: well above float64 ULP drift).
    assert_allclose(val, expected, rtol=1e-9, atol=1e-10)

    # Mirror symmetry under edge reversal (e -> E - 1 - e).
    rho_rev = transitions.reset_probabilities(morgans[::-1], rate)
    val_rev = fidelity._mass_objective_rho(
        w, bg_draws, class_draws, bg_stays[::-1], class_stays[::-1], rho_rev, n_classes, alpha
    )
    # Reversed edge order via ordered_sum vs forward order (AGENTS.md §2.6: well above float64 ULP drift).
    assert_allclose(val_rev, val, rtol=1e-9, atol=1e-10)

    # Strict concavity on (0, 1): midpoint strictly dominates average of endpoints.
    for w1, w2 in ((1e-5, 0.01), (0.01, 0.30), (0.10, 0.90)):
        q1 = fidelity._mass_objective_rho(w1, bg_draws, class_draws, bg_stays, class_stays, rho, n_classes, alpha)
        q2 = fidelity._mass_objective_rho(w2, bg_draws, class_draws, bg_stays, class_stays, rho, n_classes, alpha)
        qm = fidelity._mass_objective_rho(
            0.5 * (w1 + w2), bg_draws, class_draws, bg_stays, class_stays, rho, n_classes, alpha
        )
        assert qm > 0.5 * (q1 + q2)

    # Global maximization over MASS_BOUNDS against a dense 4001-point log grid and reversal invariance.
    found = fidelity.mass_update(bg_draws, class_draws, bg_stays, class_stays, morgans, rate, n_classes, previous=0.01)
    found_rev = fidelity.mass_update(
        bg_draws, class_draws, bg_stays[::-1], class_stays[::-1], morgans[::-1], rate, n_classes, previous=0.01
    )
    assert MASS_BOUNDS[0] <= found <= MASS_BOUNDS[1]
    # Golden-section peak on reversed ordered_sum objective vs forward order (AGENTS.md §2.6: well above ULP drift).
    assert_allclose(found_rev, found, rtol=1e-9, atol=1e-10)
    grid = np.exp(np.linspace(math.log(MASS_BOUNDS[0]), math.log(MASS_BOUNDS[1]), 4001))
    best_grid = max(
        fidelity._mass_objective_rho(float(g), bg_draws, class_draws, bg_stays, class_stays, rho, n_classes, alpha)
        for g in grid
    )
    found_val = fidelity._mass_objective_rho(
        found, bg_draws, class_draws, bg_stays, class_stays, rho, n_classes, alpha
    )
    assert found_val >= best_grid - 1e-9


@pytest.mark.parametrize("w_true", [0.001, 0.01, 0.15, 0.40])
def test_mass_update_recovers_known_absent_copy_fractions(w_true):
    """Estimator criterion against truth (AGENTS 2.6): exact Markov reset counts recover known w_true across 400x range."""
    rng = np.random.default_rng(44410 + int(w_true * 1e5))
    n_classes = 6
    rate = 2.0
    morgans = rng.uniform(0.002, 0.015, size=200)
    rho = transitions.reset_probabilities(morgans, rate)
    n_tracks = 12000 if w_true <= 0.01 else 3000

    # Simulate exact stationary reset Markov chain over {class, BG} with destination mass w_true on BG.
    on_bg = rng.random(n_tracks) < w_true
    bg_marginal = np.zeros(len(morgans) + 1, dtype=np.float64)
    bg_marginal[0] = float(np.sum(on_bg))
    bg_stays = np.zeros(len(morgans), dtype=np.float64)
    changes = np.zeros(len(morgans), dtype=np.float64)
    # Track exact label index 0..n_classes (n_classes = BG).
    labels = np.where(on_bg, n_classes, rng.integers(0, n_classes, size=n_tracks))
    for e, r_e in enumerate(rho):
        reset = rng.random(n_tracks) < r_e
        draw_bg = rng.random(n_tracks) < w_true
        draw_label = np.where(draw_bg, n_classes, rng.integers(0, n_classes, size=n_tracks))
        nxt = np.where(reset, draw_label, labels)
        bg_stays[e] = float(np.sum((labels == n_classes) & (nxt == n_classes)))
        changes[e] = float(np.sum(nxt != labels))
        labels = nxt
        bg_marginal[e + 1] = float(np.sum(labels == n_classes))

    total_draws = float(n_tracks) + float(np.sum(changes))
    bg_draws = max(0.0, float(np.sum(bg_marginal)) - float(np.sum(bg_stays)))
    class_draws = max(0.0, total_draws - bg_draws)
    class_stays = np.maximum(0.0, float(n_tracks) - changes - bg_stays)
    est = fidelity.mass_update(bg_draws, class_draws, bg_stays, class_stays, morgans, rate, n_classes, previous=0.05)
    # Monte Carlo sampling error on thousands of segments is well within 20% relative in log-space.
    assert abs(math.log(est / w_true)) < 0.20


def test_mass_update_edge_cases():
    """Handles n_classes=0, zero tracks/draws, 1-bin components, out-of-bounds previous, and bound hits cleanly."""
    empty = np.zeros(0, dtype=np.float64)
    # n_classes = 0 returns clipped previous.
    assert fidelity.mass_update(5.0, 10.0, empty, empty, empty, 2.0, 0, previous=0.02) == 0.02
    assert fidelity.mass_update(5.0, 10.0, empty, empty, empty, 2.0, 0, previous=1e-9) == MASS_BOUNDS[0]
    assert fidelity.mass_update(5.0, 10.0, empty, empty, empty, 2.0, 0, previous=0.999) == MASS_BOUNDS[1]
    # Zero draws and zero stays returns clipped previous (does not jump to prior peak 0.5).
    assert fidelity.mass_update(0.0, 0.0, np.zeros(3), np.zeros(3), np.full(3, 0.01), 2.0, 4, previous=0.007) == 0.007
    # 1-bin component (0 edges): MAP mode of Beta(3/2, 3/2) matches Beta(1/2, 1/2) posterior mean
    # (bg_draws + 0.5) / (bg_draws + class_draws + 1); derivative-free golden-section search in log(w) resolves
    # the smooth peak to ~sqrt(eps_mach) (~1e-8) (AGENTS.md §2.6: rtol=1e-6, atol=1e-8).
    est_1bin = fidelity.mass_update(3.5, 16.5, empty, empty, empty, 2.0, 4, previous=0.5)
    assert_allclose(est_1bin, (3.5 + 0.5) / (20.0 + 1.0), rtol=1e-6, atol=1e-8)
    # Boundary hits: huge class draws with zero bg draws hits MASS_BOUNDS[0]; reverse hits MASS_BOUNDS[1].
    # Grid endpoint check resolves exact boundary well above float64 ULP drift (AGENTS.md §2.6: rtol=1e-9, atol=1e-10).
    assert_allclose(
        fidelity.mass_update(0.0, 1e9, empty, empty, empty, 2.0, 4, previous=0.01),
        MASS_BOUNDS[0], rtol=1e-9, atol=1e-10,
    )
    assert_allclose(
        fidelity.mass_update(1e9, 0.0, empty, empty, empty, 2.0, 4, previous=0.01),
        MASS_BOUNDS[1], rtol=1e-9, atol=1e-10,
    )
    # _mass_log_prior rejects out-of-domain masses cleanly when prior is active, and returns 0.0 when inactive.
    assert fidelity._mass_log_prior(0.0, 0) == 0.0
    assert fidelity._mass_log_prior(1.0, 4, prior_alpha=0.0) == 0.0
    for bad_mass in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            fidelity._mass_log_prior(bad_mass, 4)


# --------------------------------------------------------------------------- 3. estimate_chain end-to-end


def _synthetic_emissions_for_mass_study(
    seed: int,
    *,
    n_samples: int = 16,
    n_classes: int = 4,
    n_bins: int = 24,
    missing_track_fraction: float = 0.0,
    error_tract_bins: tuple[int, int] | None = None,
    switch_bins: tuple[int, ...] = (),
    nonuniform_edges: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build symmetric log-emissions [N, S*S, B] for controlled missing-founder, switch, and error-tract tests."""
    rng = np.random.default_rng(seed)
    n_labels = n_classes + 1
    bg = n_classes
    capable = np.ones(n_labels, dtype=np.int64)
    capable[-1] = 0
    n_edges = max(n_bins - 1, 0)
    if nonuniform_edges:
        morgans = rng.uniform(0.005, 0.02, size=n_edges)
        edge_bp = rng.uniform(4000.0, 12000.0, size=n_edges)
    else:
        morgans = np.full(n_edges, 0.008, dtype=np.float64)
        edge_bp = np.full(n_edges, 8000.0, dtype=np.float64)

    # Assign each sample two true tracks; optionally replace some full tracks with BACKGROUND (missing founder).
    raw = np.full((n_samples, n_labels, n_labels, n_bins), -12.0, dtype=np.float64)
    n_missing_tracks = int(round(missing_track_fraction * 2 * n_samples))
    missing_flat = set(range(n_missing_tracks))
    for s in range(n_samples):
        t0 = bg if (2 * s) in missing_flat else (s % n_classes)
        t1 = bg if (2 * s + 1) in missing_flat else ((s + 1) % n_classes)
        for b in range(n_bins):
            e0, e1 = t0, t1
            # Genuine recombination switches on non-missing tracks when requested.
            if switch_bins and t0 != bg and (s % 2 == 1) and b >= switch_bins[0]:
                e0 = (t0 + 2) % n_classes
            if len(switch_bins) > 1 and t1 != bg and (s % 2 == 0) and b >= switch_bins[1]:
                e1 = (t1 + 2) % n_classes
            # Short contiguous panel-error tract on track 0 for half the samples: emits as BACKGROUND only inside tract.
            if error_tract_bins is not None and t0 != bg and (s % 2 == 0) and (error_tract_bins[0] <= b < error_tract_bins[1]):
                e0 = bg
            for i in range(n_labels):
                for j in range(n_labels):
                    # Exact unordered match gets strong emission; one matching track gets intermediate; none gets -12.
                    match = max(int(i == e0) + int(j == e1), int(i == e1) + int(j == e0))
                    raw[s, i, j, b] = 0.0 if match == 2 else (-5.0 if match == 1 else -12.0)
    # Add small symmetric noise so posteriors are non-degenerate.
    noise = rng.normal(0.0, 0.05, size=raw.shape)
    raw += 0.5 * (noise + np.swapaxes(noise, 1, 2))
    return np.ascontiguousarray(raw.reshape(n_samples, n_labels * n_labels, n_bins)), capable, morgans, edge_bp


@pytest.mark.parametrize("use_read_state", [False, True])
def test_estimate_chain_recovers_missing_founder_and_stays_small_on_clean_and_error_tracts(use_read_state):
    """D-proc(a) end-to-end in scalar and read-state modes: recovers missing-founder mass, stays small on clean/tracts."""
    cfg = PaintingParameters(estimation_iterations=8)
    rng = np.random.default_rng(44420 + int(use_read_state))

    def _fit_em(raw, capable, morgans, edge_bp, mass_init):
        n_samples = raw.shape[0]
        elig = np.ones(n_samples, dtype=np.bool_)
        if use_read_state:
            batch = _make_read_batch(raw, len(capable), rng, minor=1, nontrivial_matrices=True)
            return fidelity.estimate_chain(
                lambda: iter([(batch, elig)]), capable, morgans, cfg,
                site_correlation=0.0, edge_bp=edge_bp, mass=mass_init,
            )
        return fidelity.estimate_chain(
            lambda: iter([(raw, elig)]), capable, morgans, cfg,
            site_correlation=0.0, edge_bp=edge_bp, mass=mass_init,
        )

    # 1. Missing founder (25% of tracks absent, initialised low at 0.002): recovers mass near 0.25.
    raw_miss, capable, morgans, edge_bp = _synthetic_emissions_for_mass_study(
        44421, n_samples=20, n_classes=4, n_bins=24, missing_track_fraction=0.25
    )
    m_miss = _fit_em(raw_miss, capable, morgans, edge_bp, mass_init=0.002)
    assert 0.15 <= m_miss.mass <= 0.35

    # 2. Clean cross (0% absent, initialised high at 0.05): shrinks down toward Beta(3/2, 3/2) pseudocount floor.
    raw_clean, capable, morgans, edge_bp = _synthetic_emissions_for_mass_study(
        44422, n_samples=20, n_classes=4, n_bins=24, missing_track_fraction=0.0
    )
    m_clean = _fit_em(raw_clean, capable, morgans, edge_bp, mass_init=0.05)
    assert m_clean.mass < 0.025

    # 3. Clean cross with short 2-bin panel error tracts: fidelity absorbs tracts, mass stays small (no stealing).
    raw_tract, capable, morgans, edge_bp = _synthetic_emissions_for_mass_study(
        44423, n_samples=20, n_classes=4, n_bins=24, missing_track_fraction=0.0, error_tract_bins=(10, 12)
    )
    m_tract = _fit_em(raw_tract, capable, morgans, edge_bp, mass_init=0.05)
    assert m_tract.mass < 0.03
    assert m_tract.share > m_clean.share * 3.0  # fidelity chain absorbs the short tracts

    # 4. Tiny mass_init = 1e-5 (f3c2 regime below Beta(3/2, 3/2) mode): MAP objective stays strictly non-decreasing.
    m_tiny = _fit_em(raw_clean, capable, morgans, edge_bp, mass_init=1e-5)
    obj = [row[3] for row in m_tiny.trajectory]
    for before, after in zip(obj, obj[1:]):
        assert after >= before - (EM_DECREASE_RELATIVE * abs(before) + EM_DECREASE_NATS)
    assert m_tiny.mass > 1e-4  # Beta(3/2, 3/2) log-prior pulls mass smoothly up from 1e-5


def _assert_estimate_chain_invariances(
    raw: np.ndarray,
    capable: np.ndarray,
    morgans: np.ndarray,
    edge_bp: np.ndarray,
    *,
    use_read_state: bool,
    rng: np.random.Generator,
    cfg: PaintingParameters,
    require_interior: bool = False,
):
    """Shared invariance harness for estimate_chain across batch size, chromosome mirror, and Numba thread count."""
    n_samples, n_labels = raw.shape[0], len(capable)
    elig = np.ones(n_samples, dtype=np.bool_)
    elig[5] = False  # mix eligible and ineligible samples
    batch_full = _make_read_batch(raw, n_labels, rng, minor=1, nontrivial_matrices=True) if use_read_state else None

    def _run_batches(batch_size: int, *, reverse_bins: bool = False):
        m_arr = morgans[::-1] if reverse_bins else morgans
        bp_arr = edge_bp[::-1] if reverse_bins else edge_bp
        if use_read_state:
            src = _reverse_read_batch(batch_full) if reverse_bins else batch_full

            def gen():
                for start in range(0, n_samples, batch_size):
                    stop = min(n_samples, start + batch_size)
                    sub = ReadEmissions(
                        src.raw[start:stop], src.read[start:stop], src.read_log[start:stop],
                        src.initial[start:stop], src.minor,
                    )
                    yield sub, elig[start:stop]
        else:
            src_raw = np.ascontiguousarray(raw[:, :, ::-1]) if reverse_bins else raw

            def gen():
                for start in range(0, n_samples, batch_size):
                    stop = min(n_samples, start + batch_size)
                    yield src_raw[start:stop], elig[start:stop]

        return fidelity.estimate_chain(
            gen, capable, m_arr, cfg, site_correlation=0.05, edge_bp=bp_arr, mass=0.005,
        )

    ref = _run_batches(n_samples)
    if require_interior:
        assert RATE_BOUNDS[0] < ref.rate < RATE_BOUNDS[1]
        assert SHARE_BOUNDS[0] < ref.share < SHARE_BOUNDS[1]
        assert ERROR_RATE_BOUNDS[0] < ref.error_rate < ERROR_RATE_BOUNDS[1]
        assert MASS_BOUNDS[0] < ref.mass < MASS_BOUNDS[1]

    # 1. Batch-size invariance (batch_size = 1, 5 vs full).
    for bs in (1, 5):
        got = _run_batches(bs)
        assert (got.rate, got.share, got.error_rate, got.mass) == (ref.rate, ref.share, ref.error_rate, ref.mass)
        # Canonical sample-order fsum reduction across batches leaves EM trajectory identical up to ULP drift (AGENTS.md §2.6).
        assert_allclose(np.asarray(got.trajectory), np.asarray(ref.trajectory), rtol=1e-9, atol=1e-10)

    # 2. Chromosome-mirror invariance (b -> B-1-b, e -> B-2-e).
    mirrored = _run_batches(n_samples, reverse_bins=True)
    assert (mirrored.rate, mirrored.share, mirrored.error_rate, mirrored.mass) == (
        ref.rate, ref.share, ref.error_rate, ref.mass
    )
    # Iterative MAP-EM with derivative-free golden-section M-steps under mirror reversal: 1-ULP forward-backward drift
    # can shift smooth 1-D peaks by ~sqrt(eps_mach) (~1e-8) (AGENTS.md §2.6: rtol=1e-6, atol=1e-8).
    assert_allclose(np.asarray(mirrored.trajectory), np.asarray(ref.trajectory), rtol=1e-6, atol=1e-8)

    # 3. Thread-count invariance (1 thread vs 2 threads).
    prev_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        m1 = _run_batches(n_samples)
        numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
        m2 = _run_batches(n_samples)
    finally:
        numba.set_num_threads(prev_threads)
    assert (m1.rate, m1.share, m1.error_rate, m1.mass) == (m2.rate, m2.share, m2.error_rate, m2.mass)
    # Canonical sample-order reduction across Numba threads leaves EM trajectory identical up to ULP drift (AGENTS.md §2.6).
    assert_allclose(np.asarray(m1.trajectory), np.asarray(m2.trajectory), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("use_read_state", [False, True])
def test_estimate_chain_mirror_batch_thread_and_swap_invariance(use_read_state):
    """estimate_chain is invariant to chromosome reversal, sample batching, and thread count."""
    cfg = PaintingParameters(estimation_iterations=6)
    rng = np.random.default_rng(44430 + int(use_read_state))
    raw, capable, morgans, edge_bp = _synthetic_emissions_for_mass_study(
        44431, n_samples=12, n_classes=4, n_bins=18, missing_track_fraction=0.17
    )
    _assert_estimate_chain_invariances(raw, capable, morgans, edge_bp, use_read_state=use_read_state, rng=rng, cfg=cfg)


@pytest.mark.parametrize("use_read_state", [False, True])
def test_estimate_chain_interior_optimum_mirror_batch_and_thread_invariance(use_read_state):
    """Interior-optimum invariance: genuine switches + error tracts + absent tracks move all 4 parameters off bounds."""
    cfg = PaintingParameters(estimation_iterations=6)
    rng = np.random.default_rng(44434 + int(use_read_state))
    raw, capable, morgans, edge_bp = _synthetic_emissions_for_mass_study(
        44435,
        n_samples=16,
        n_classes=4,
        n_bins=24,
        missing_track_fraction=0.20,
        error_tract_bins=(4, 7),
        switch_bins=(10, 16),
        nonuniform_edges=True,
    )
    _assert_estimate_chain_invariances(
        raw, capable, morgans, edge_bp, use_read_state=use_read_state, rng=rng, cfg=cfg, require_interior=True
    )


def test_estimate_chain_edge_cases():
    """Direct estimate_chain edge cases: mass=0/1 clip, estimate_mass=False, n_bins=1, n_classes=0, tracks=0, morgans=0."""
    cfg = PaintingParameters(estimation_iterations=4)
    raw, capable, morgans, edge_bp = _synthetic_emissions_for_mass_study(
        44445, n_samples=12, n_classes=4, n_bins=12, missing_track_fraction=0.25
    )
    n_samples = raw.shape[0]
    elig = np.ones(n_samples, dtype=np.bool_)

    # 1 & 2. mass=0.0 and mass=1.0 clip into MASS_BOUNDS before _mass_log_prior (no ValueError, monotonic MAP objective).
    for boundary_mass, clipped_mass in ((0.0, MASS_BOUNDS[0]), (1.0, MASS_BOUNDS[1])):
        got = fidelity.estimate_chain(
            lambda: iter([(raw, elig)]), capable, morgans, cfg,
            site_correlation=0.0, edge_bp=edge_bp, mass=boundary_mass,
        )
        ref = fidelity.estimate_chain(
            lambda: iter([(raw, elig)]), capable, morgans, cfg,
            site_correlation=0.0, edge_bp=edge_bp, mass=clipped_mass,
        )
        assert MASS_BOUNDS[0] <= got.mass <= MASS_BOUNDS[1]
        assert len(got.trajectory) == cfg.estimation_iterations
        assert all(math.isfinite(row[3]) for row in got.trajectory)
        for before, after in zip((r[3] for r in got.trajectory), (r[3] for r in got.trajectory[1:])):
            assert after >= before - (EM_DECREASE_RELATIVE * abs(before) + EM_DECREASE_NATS)
        assert (got.rate, got.share, got.error_rate, got.mass) == (ref.rate, ref.share, ref.error_rate, ref.mass)
        # Same clipped starting mass by construction; trajectory matches well above float64 ULP drift (AGENTS.md §2.6).
        assert_allclose(np.asarray(got.trajectory), np.asarray(ref.trajectory), rtol=1e-9, atol=1e-10)

    # 3. estimate_mass=False holds off-grid mass verbatim without clipping/rounding and omits the mass log-prior.
    fixed_mass = 0.0731
    m_fixed = fidelity.estimate_chain(
        lambda: iter([(raw, elig)]), capable, morgans, cfg,
        site_correlation=0.0, edge_bp=edge_bp, mass=fixed_mass, estimate_mass=False,
    )
    assert m_fixed.mass == fixed_mass  # exact by construction: estimate_mass=False returns float(mass) unchanged
    assert m_fixed.destination[-1] == fixed_mass  # exact by construction: destination_law assigns law[-1] = float(mass)
    tracks = fidelity.track_states(capable)
    init_dest = transitions.destination_law(len(capable), fixed_mass)
    init_trans = transitions.track_transition(transitions.reset_probabilities(morgans, cfg.initial_switch_rate), init_dest)
    init_share, init_err_rate = fidelity.tract_start()
    init_fid = fidelity.fidelity_table(edge_bp, init_share, init_err_rate)
    init_ll = float(
        np.sum(
            fidelity.chain_statistics(
                fidelity.structured_emissions(raw, tracks), tracks, capable, init_trans, init_fid, init_share, elig,
                init_dest, stays=True,
            )[9]
        )
    )
    # Iteration-0 trajectory objective equals pure tempered log-likelihood (no Beta(3/2, 3/2) prior added; AGENTS.md §2.6).
    assert_allclose(m_fixed.trajectory[0][3], init_ll, rtol=1e-9, atol=1e-10)

    # 4. n_bins=1 (zero edges): works in scalar and read-state modes, keeps initial rate, estimates 1-bin mass cleanly.
    raw_1b, cap_1b, m_1b, bp_1b = _synthetic_emissions_for_mass_study(
        44446, n_samples=16, n_classes=4, n_bins=1, missing_track_fraction=0.25
    )
    elig_1b = np.ones(raw_1b.shape[0], dtype=np.bool_)
    expected_init_rate = fidelity._round_log(cfg.initial_switch_rate, cfg.estimate_grid, *RATE_BOUNDS)
    rng_1b = np.random.default_rng(44447)
    read_1b = _make_read_batch(raw_1b, len(cap_1b), rng_1b, minor=1, nontrivial_matrices=True)
    for batch_1b in (raw_1b, read_1b):
        mod_1b = fidelity.estimate_chain(
            lambda b=batch_1b: iter([(b, elig_1b)]), cap_1b, m_1b, cfg,
            site_correlation=0.0, edge_bp=bp_1b, mass=0.01,
        )
        assert mod_1b.transition.shape == (0, 2, len(cap_1b))
        assert mod_1b.fidelity.shape == (0, 2, 2)
        assert mod_1b.rate == expected_init_rate
        assert 0.15 <= mod_1b.mass <= 0.35
        assert all(math.isfinite(row[3]) for row in mod_1b.trajectory)

    # 5. n_classes=0 (BACKGROUND-only component): handles mass=0.0 and mass=1.0 cleanly, destination=[1.0].
    rng_bg = np.random.default_rng(44448)
    cap_bg = np.array([0], dtype=np.int64)
    raw_bg = rng_bg.normal(0.0, 0.5, size=(4, 1, 6))
    m_bg = np.full(5, 0.01, dtype=np.float64)
    bp_bg = np.full(5, 5000.0, dtype=np.float64)
    elig_bg = np.ones(4, dtype=np.bool_)
    for init_mass in (0.0, 1.0):
        mod_bg = fidelity.estimate_chain(
            lambda: iter([(raw_bg, elig_bg)]), cap_bg, m_bg, cfg,
            site_correlation=0.0, edge_bp=bp_bg, mass=init_mass,
        )
        assert mod_bg.mass == 1.0  # exact by construction: destination_law(1, mass) == [1.0]
        assert_array_equal(mod_bg.destination, np.array([1.0]))
        assert mod_bg.share == fidelity._round_log(SHARE_BOUNDS[0], cfg.estimate_grid, *SHARE_BOUNDS)
        assert mod_bg.error_rate == fidelity._round_log(ERROR_RATE_BOUNDS[1], cfg.estimate_grid, *ERROR_RATE_BOUNDS)
        assert len(mod_bg.trajectory) == cfg.estimation_iterations
        assert all(math.isfinite(row[3]) for row in mod_bg.trajectory)

    # 6. tracks=0 (all samples ineligible, and empty batch iterator): breaks immediately with empty trajectory.
    elig_none = np.zeros(n_samples, dtype=np.bool_)
    expected_init_mass = fidelity._round_log(0.05, cfg.estimate_grid, *MASS_BOUNDS)
    for batches_fn in (lambda: iter([(raw, elig_none)]), lambda: iter(())):
        mod_zero = fidelity.estimate_chain(
            batches_fn, capable, morgans, cfg,
            site_correlation=0.0, edge_bp=edge_bp, mass=0.05, final_likelihood=True,
        )
        assert mod_zero.trajectory == ()
        assert mod_zero.rate == expected_init_rate
        assert mod_zero.mass == expected_init_mass
        assert mod_zero.fitted_log_likelihood == 0.0  # exact by construction: sum over zero eligible tracks

    # 7. morgans=0 (all zero-Morgan coldspot edges with positive edge_bp): keeps initial rate, still refines mass.
    morgans_zero = np.zeros_like(morgans)
    mod_cold = fidelity.estimate_chain(
        lambda: iter([(raw, elig)]), capable, morgans_zero, cfg,
        site_correlation=0.0, edge_bp=edge_bp, mass=0.005,
    )
    assert mod_cold.rate == expected_init_rate
    assert 0.15 <= mod_cold.mass <= 0.35
    assert all(math.isfinite(row[3]) for row in mod_cold.trajectory)
    for before, after in zip((r[3] for r in mod_cold.trajectory), (r[3] for r in mod_cold.trajectory[1:])):
        assert after >= before - (EM_DECREASE_RELATIVE * abs(before) + EM_DECREASE_NATS)


def test_estimate_chain_ref_alt_swap_invariance():
    """Swapping REF <-> ALT leaves MAP-EM fitted (rate, share, error_rate, mass) invariant on a simulated component."""
    case = B.simulated_component(44440, n_founders=4, n_samples=10, n_sites=100, depth=3.0, switches=1)
    cfg = B.config(
        max_bin_morgans=0.005, max_bin_sites=10, reference_window_morgans=0.01,
        reference_window_max_sites=20, reference_window_min_sites=1,
    )
    from haplotype_reconstruction.science.painting.run import component_model

    m_orig = component_model(
        case.panel, case.likelihoods, case.observed, case.evidence_sites, cfg, B.genetic_map(),
        robustness_epsilon=0.01, site_correlation=0.05, emission_builder=B.builder(case.cohort), copy_mass=0.005,
    )
    swapped_alleles = np.where(case.panel.inference >= 0, 1 - case.panel.inference, -1).astype(np.int8)
    swapped_panel = B.make_panel(swapped_alleles, positions=case.panel.positions)
    swapped_gl = np.ascontiguousarray(case.likelihoods[:, :, ::-1])
    swapped_cohort = np.ascontiguousarray(case.cohort[:, :, ::-1])
    m_swap = component_model(
        swapped_panel, swapped_gl, case.observed, case.evidence_sites, cfg, B.genetic_map(),
        robustness_epsilon=0.01, site_correlation=0.05, emission_builder=B.builder(swapped_cohort), copy_mass=0.005,
    )
    assert (m_swap.rate, m_swap.share, m_swap.error_rate, m_swap.mass) == (
        m_orig.rate, m_orig.share, m_orig.error_rate, m_orig.mass
    )
    # Iterative MAP-EM trajectory under 1-ULP REF/ALT swap drift: golden-section M-steps resolve peaks to ~sqrt(eps) (~1e-8) (AGENTS.md §2.6).
    assert_allclose(np.asarray(m_swap.trajectory), np.asarray(m_orig.trajectory), rtol=1e-6, atol=1e-8)


def test_zero_undeclared_overloads_in_fidelity_and_read_chain():
    """All Numba kernels in fidelity and read_chain compile and stay strictly within their declared overloads."""
    # Invoke scalar and read-state kernels directly inside this test so standalone -k / fresh xdist workers cannot pass vacuously.
    rng = np.random.default_rng(44449)
    raw, capable, morgans, edge_bp = _synthetic_emissions_for_mass_study(
        44449, n_samples=3, n_classes=2, n_bins=5, missing_track_fraction=0.17
    )
    n_labels = len(capable)
    n_bins = raw.shape[2]
    elig = np.array([True, False, True], dtype=np.bool_)
    cfg = PaintingParameters(estimation_iterations=2)
    public_ids = np.arange(n_labels, dtype=np.int32)
    local_keys = np.broadcast_to(public_ids, (n_bins, n_labels)).copy()

    # Scalar path: estimate_chain (+ final_likelihood), forward/reverse Viterbi, release_posteriors (errors + pairs).
    m_scalar = fidelity.estimate_chain(
        lambda: iter([(raw, elig)]), capable, morgans, cfg,
        site_correlation=0.0, edge_bp=edge_bp, mass=0.05, final_likelihood=True,
    )
    p_fwd = fidelity.label_paths(raw, m_scalar, capable, reverse=False)
    p_rev = fidelity.label_paths(raw, m_scalar, capable, reverse=True)
    fidelity.release_posteriors(raw, m_scalar, capable, p_fwd, p_rev, public_ids, local_keys, errors=True, pairs=2)

    # Read-state path: estimate_chain (+ final_likelihood), forward/reverse Viterbi, release_posteriors, checkpointed kernel.
    read_batch = _make_read_batch(raw, n_labels, rng, minor=1, nontrivial_matrices=True)
    m_read = fidelity.estimate_chain(
        lambda: iter([(read_batch, elig)]), capable, morgans, cfg,
        site_correlation=0.0, edge_bp=edge_bp, mass=0.05, final_likelihood=True,
    )
    rp_fwd = read_decode.label_paths(read_batch, m_read, capable, reverse=False)
    rp_rev = read_decode.label_paths(read_batch, m_read, capable, reverse=True)
    read_decode.release_posteriors(
        read_batch, m_read, capable, rp_fwd, rp_rev, public_ids, local_keys, errors=True, pairs=2
    )
    tracks = fidelity.track_states(capable)
    fidelity.structured_emissions(raw, tracks, reverse=True)
    unordered, swap = read_decode._maps(tracks, n_labels)
    r_mat, r_log, entry, perm = read_batch.chain_inputs()
    read_chain.read_chain_kernel(
        fidelity.structured_emissions(raw, tracks), r_mat, r_log, unordered, swap, perm, entry,
        tracks.labels, tracks.fidelity, tracks.error_of, capable,
        fidelity.initial_log(tracks, capable, m_read.share, m_read.destination),
        m_read.transition.copy(), m_read.fidelity.copy(), m_read.share, elig,
        False, False, False, False, need_stats=True, checkpoint_stride=2,
    )

    exercised = {
        "haplotype_reconstruction.science.painting.fidelity": {
            "_structured_emissions",
            "_reversed_structured_emissions",
            "_track_labels",
            "_viterbi_kernel",
            "_chain_kernel",
            "masses_from_pairs",
            "top_pair_masses",
            "label_errors",
        },
        "haplotype_reconstruction.science.painting.read_chain": {
            "_read_chain_kernel",
            "_read_viterbi_kernel",
        },
    }
    for mod_name, module in (
        ("haplotype_reconstruction.science.painting.fidelity", fidelity),
        ("haplotype_reconstruction.science.painting.read_chain", read_chain),
    ):
        declared_by_fn = {d.function: set(d.overloads) for d in declarations() if d.module == mod_name}
        assert set(module._OVERLOADS) <= set(declared_by_fn)
        for name, declared in declared_by_fn.items():
            disp = getattr(module, name)
            if name in exercised[mod_name]:
                assert disp.signatures, f"Expected live compiled overload on {mod_name}.{name} after invocation"
            extra = set(disp.signatures) - declared
            assert not extra, f"Undeclared overloads compiled on {mod_name}.{name}: {extra}"


# --------------------------------------------------------------------------- 4. N-paint A9 (repaint & provenance)


def test_repaint_disables_label_error_and_preserves_all_active_outputs():
    """N-paint A9: repaint.py disables dead label_error chain; paint_chromosome(label_errors=False) preserves all active outputs."""
    repaint_src = (ROOT / "haplotype_reconstruction/stages/painting/repaint.py").read_text()
    tree = ast.parse(repaint_src)
    # No LABEL_ERROR_CORRELATION import in repaint.py.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert all(alias.name != "LABEL_ERROR_CORRELATION" for alias in node.names)
    # paint_chromosome and stage_builder calls in repaint.py pass label_errors=False and label_correlation=None.
    found_label_errors = found_label_corr = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "label_errors":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is False
                    found_label_errors = True
                if kw.arg == "label_correlation":
                    assert isinstance(kw.value, ast.Constant) and kw.value.value is None
                    found_label_corr = True
    assert found_label_errors and found_label_corr

    # Functional equivalence: paint_chromosome with label_errors=False leaves label_error None and preserves all active fields.
    case = B.simulated_component(44450, n_founders=3, n_samples=8, n_sites=80, depth=4.0, switches=1)
    cfg = B.config(
        reference_grid=True, max_bin_morgans=0.01, max_bin_sites=20,
        reference_window_morgans=0.01, reference_window_max_sites=20, reference_window_min_sites=1,
    )
    ev = B.evidence(case.likelihoods, case.observed, case.cohort)
    common = dict(
        panels=(case.panel,), evidence=ev, config=cfg, genetic_map=B.genetic_map(),
        batch_samples=4, reverse=False, robustness_epsilon=0.005,
        site_correlation=0.03, confidence_correlation=0.07, copy_mass=0.01,
    )
    off = painting_compute.paint_chromosome(**common, label_errors=False)
    on = painting_compute.paint_chromosome(**common, label_errors=True)
    c_off, c_on = off.components[0], on.components[0]
    assert c_off.label_error is None
    assert c_on.label_error is not None  # opt-in diagnostic path remains intact
    assert_array_equal(c_off.labels, c_on.labels)
    assert_array_equal(c_off.classes, c_on.classes)
    assert_array_equal(c_off.status, c_on.status)
    assert_array_equal(c_off.paths, c_on.paths)
    assert_array_equal(c_off.pair_states, c_on.pair_states)
    # Float32 pair_masses agreement well above float32 ULP rounding (AGENTS.md §2.6: rtol=1e-6, atol=1e-7).
    assert_allclose(c_off.pair_masses, c_on.pair_masses, rtol=1e-6, atol=1e-7)
    assert_array_equal(c_off.published_status, c_on.published_status)
    assert_array_equal(c_off.published_member_ids, c_on.published_member_ids)
    # Float64 destination-law agreement well above float64 ULP rounding (AGENTS.md §2.6: rtol=1e-9, atol=1e-10).
    assert_allclose(c_off.transitions.destination, c_on.transitions.destination, rtol=1e-9, atol=1e-10)

    # Schema-6 checkpoint payload round-trips cleanly with label_error=None.
    decoded = painting_from_payload(painting_to_payload(off))
    assert decoded.components[0].label_error is None
    assert_array_equal(decoded.components[0].labels, c_off.labels)


def test_painting_parameters_and_contract_provenance_updated():
    """Declared 4.44 constants and stale-A11 / stale-label_error doc fixes are in place."""
    assert MASS_BOUNDS == (1e-6, 0.95)
    assert MASS_PRIOR_ALPHA == 0.5
    exc_meta = PaintingParameters.__dataclass_fields__["exclusion_epsilon_flag"].metadata["provenance"]
    assert "withhold a dyad" not in exc_meta.lower()
    assert "retired" in exc_meta.lower()
    assert "diagnostic" in exc_meta.lower()
    # ComponentPainting contract docstring no longer makes the false claim "Family phase still reads it".
    contract_src = (ROOT / "haplotype_reconstruction/contracts/painting.py").read_text()
    assert "Family phase still reads it" not in contract_src
    # Repaint symbol import stays clean.
    assert hasattr(painting_repaint, "run")
    assert ComponentPainting.__dataclass_fields__["label_error"].default is None
