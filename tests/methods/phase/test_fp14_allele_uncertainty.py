"""FP14: panel-allele uncertainty — chromosome-wide allele prior, carrier evidence accumulation, capped flip
probabilities, and leave-one-out own-term subtraction."""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.allele_evidence import (
    allele_evidence,
    allele_prior,
    flip_probabilities,
    own_terms,
)
from haplotype_reconstruction.science.phase.parameters import (
    EVIDENCE_CHUNK,
    FLIP_CEILING,
    FLIP_NEGLIGIBLE,
    PRIOR_BOUNDS,
)
from haplotype_reconstruction.science.shared.observation import misread_matrix
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp14")


def _reference_allele_evidence(X, site_bin, alleles, site_gl, excluded, eps, cohort, allele_misread=0.0):
    """Independent plain-NumPy reference for FP14 carrier evidence."""
    N = X.shape[0]
    S, m = alleles.shape
    out = np.zeros((S, m), dtype=np.float64)
    M = misread_matrix(allele_misread) if allele_misread != 0.0 else None
    for n in range(N):
        if excluded[n]:
            continue
        for j in range(m):
            b = int(site_bin[j])
            l0, l1 = int(X[n, 0, b]), int(X[n, 1, b])
            a0, a1 = int(alleles[l0, j]), int(alleles[l1, j])
            gl = site_gl[n, j].astype(np.float64)
            q0, q2 = float(cohort[n, j, 0]), float(cohort[n, j, 1])
            q1 = max(0.0, (1.0 - q0) - q2)
            bg = q0 * gl[0] + q1 * gl[1] + q2 * gl[2]
            if M is not None:
                gl = gl @ M.T
            lg = np.log((1.0 - eps) * gl + eps * bg)
            if l0 == l1:
                if a0 >= 0:
                    out[l0, j] += lg[2] - lg[0]
            else:
                if a0 >= 0 and a1 >= 0:
                    out[l0, j] += (lg[2] - lg[1]) if a1 == 1 else (lg[1] - lg[0])
                    out[l1, j] += (lg[2] - lg[1]) if a0 == 1 else (lg[1] - lg[0])
    return out


def test_allele_prior_clips_to_prior_bounds_and_handles_zero_called():
    """Called=0 gives logit(0.5)=0; extreme shares clip to PRIOR_BOUNDS=(0.01, 0.99)."""
    assert allele_prior(0, 0) == 0.0
    lo, hi = PRIOR_BOUNDS
    # Tolerance: float64 log ratio exact up to ~1e-15.
    np.testing.assert_allclose(allele_prior(0, 100), math.log(lo / (1.0 - lo)), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(allele_prior(100, 100), math.log(hi / (1.0 - hi)), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(allele_prior(3, 10), math.log(0.3 / 0.7), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("seed", [141, 142])
@pytest.mark.parametrize("allele_misread", [0.0, 0.01])
def test_allele_evidence_matches_reference_and_respects_exclusions_and_unknowns(seed, allele_misread):
    """Carrier evidence matches plain-Python reference across homozygous/heterozygous pairs, unknown alleles,
    excluded samples, flat GLs, and allele misread."""
    rng = np.random.default_rng(seed)
    N, S, B, m = 6, 4, 4, 24
    X = rng.integers(0, S, size=(N, 2, B), dtype=np.int64)
    # Force at least one homozygous pair and one heterozygous pair per bin.
    X[0, 0, :] = X[0, 1, :] = 0
    X[1, 0, :], X[1, 1, :] = 0, 1
    site_bin = np.sort(rng.integers(0, B, size=m, dtype=np.int64))
    alleles = rng.integers(-1, 2, size=(S, m)).astype(np.int8)
    alleles[-1, :] = -1  # BACKGROUND unknown everywhere
    site_gl = rng.dirichlet(np.ones(3), size=(N, m)).astype(np.float32)
    site_gl[2, :, :] = np.float32(1.0 / 3.0)  # flat/unobserved row adds zero
    excluded = np.array([False, False, False, True, False, False], dtype=bool)
    cohort = rng.uniform(0.05, 0.45, size=(N, m, 2))
    eps = 0.01

    got = allele_evidence(X, site_bin, alleles, site_gl, excluded, eps, cohort, allele_misread=allele_misread)
    ref = _reference_allele_evidence(X, site_bin, alleles, site_gl, excluded, eps, cohort, allele_misread=allele_misread)

    # Tolerance: identical float64 carrier log-ratios summed in different orders agree to ~1e-13.
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
    # Unknown state (BACKGROUND) has exact zero evidence everywhere.
    np.testing.assert_array_equal(got[-1], 0.0)


def test_allele_evidence_chunk_boundary_is_worker_order_invariant(rng):
    """Multi-chunk evidence (m > EVIDENCE_CHUNK) gives identical results under serial and reversed_map execution."""
    N, S, B, m = 2, 2, 2, EVIDENCE_CHUNK + 64
    X = rng.integers(0, S, size=(N, 2, B), dtype=np.int64)
    site_bin = np.repeat(np.arange(B, dtype=np.int64), m // B)
    alleles = rng.integers(0, 2, size=(S, m)).astype(np.int8)
    site_gl = rng.dirichlet(np.ones(3), size=(N, m)).astype(np.float32)
    excluded = np.zeros(N, dtype=bool)
    cohort = np.full((N, m, 2), 0.25, dtype=np.float64)

    serial = allele_evidence(X, site_bin, alleles, site_gl, excluded, 0.005, cohort, map_work=None)
    reversed_chunks = allele_evidence(X, site_bin, alleles, site_gl, excluded, 0.005, cohort, map_work=fb.reversed_map)
    # Exact equality by construction: each chunk owns disjoint site columns and uses identical accumulation order.
    np.testing.assert_array_equal(reversed_chunks, serial)


def test_flip_probabilities_cap_negligible_floor_unknowns_and_extreme_logits():
    """Verify sigmoid disagreement formula, FLIP_CEILING=0.5 cap, FLIP_NEGLIGIBLE zeroing, unknown=-1->0,
    and no overflow on extreme logits."""
    ev = np.array(
        [
            [0.0, 2.0, -2.0, -50.0, 1000.0, -1000.0],   # allele 0
            [0.0, 2.0, -2.0, 50.0, -1000.0, 1000.0],    # allele 1
            [5.0, -5.0, 0.0, 0.0, 0.0, 0.0],            # allele -1 (unknown)
        ],
        dtype=np.float64,
    )
    alleles = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [-1, -1, -1, -1, -1, -1],
        ],
        dtype=np.int8,
    )
    prior = 0.0
    got = flip_probabilities(ev, alleles, prior)
    assert np.all(np.isfinite(got))
    # Unknown alleles get exact zero.
    np.testing.assert_array_equal(got[2], 0.0)
    # Neutral evidence -> 0.5 (at ceiling).
    np.testing.assert_allclose(got[0, 0], FLIP_CEILING, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(got[1, 0], FLIP_CEILING, rtol=1e-9, atol=1e-10)
    # Disagreement > 0.5 caps at FLIP_CEILING (e.g. ev=+2 for allele 0 gives p_one > 0.5 -> capped to 0.5).
    assert got[0, 1] == FLIP_CEILING
    assert got[1, 2] == FLIP_CEILING
    # Agreement: ev=-2 for allele 0 -> p_one = sigmoid(-2) = 1/(1+e^2); ev=+2 for allele 1 -> 1 - sigmoid(2).
    expected_small = 1.0 / (1.0 + math.exp(2.0))
    np.testing.assert_allclose(got[0, 2], expected_small, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(got[1, 1], expected_small, rtol=1e-9, atol=1e-10)
    # Below FLIP_NEGLIGIBLE (exp(-50) ~ 1.9e-22 < 1e-15) -> exact 0.0.
    assert got[0, 3] == 0.0
    assert got[1, 3] == 0.0
    assert got[0, 4] == FLIP_CEILING
    assert got[0, 5] == 0.0
    assert got[1, 4] == FLIP_CEILING
    assert got[1, 5] == 0.0


def test_own_terms_subtracts_only_focal_samples_direct_contribution(rng):
    """own_terms equals flip_probabilities computed on evidence accumulated WITHOUT the focal sample;
    excluded samples return state=-1 and flip=0."""
    N, S, B, m = 4, 3, 2, 12
    X = rng.integers(0, S, size=(N, 2, B), dtype=np.int64)
    X[0, 0, 0], X[0, 1, 0] = 0, 0  # homozygous pair in bin 0
    X[0, 0, 1], X[0, 1, 1] = 0, 1  # heterozygous pair in bin 1
    site_bin = np.repeat(np.arange(B, dtype=np.int64), m // B)
    alleles = rng.integers(0, 2, size=(S, m)).astype(np.int8)
    alleles[2, :] = -1
    site_gl = rng.dirichlet(np.ones(3), size=(N, m)).astype(np.float32)
    cohort_compact = rng.uniform(0.05, 0.4, size=(N, m, 2))
    cohort_full = np.stack(
        (cohort_compact[..., 0], 1.0 - cohort_compact[..., 0] - cohort_compact[..., 1], cohort_compact[..., 1]),
        axis=-1,
    )
    eps = 0.01
    prior = allele_prior(4, 10)

    ev_all = allele_evidence(X, site_bin, alleles, site_gl, np.zeros(N, dtype=bool), eps, cohort_compact)
    # Leave sample 0 out completely when computing evidence:
    excl0 = np.array([True, False, False, False], dtype=bool)
    ev_without_0 = allele_evidence(X, site_bin, alleles, site_gl, excl0, eps, cohort_compact)
    flips_without_0 = flip_probabilities(ev_without_0, alleles, prior)

    labels0 = X[0][:, site_bin]
    own_state, own_flip = own_terms(labels0, alleles, site_gl[0], eps, False, ev_all, prior, cohort_full[0])

    # Bin 0 has homozygous pair (0, 0): counts once on slot 0 only (slot 1 has state -1).
    assert np.all(own_state[0, :6] == 0)
    assert np.all(own_state[1, :6] == -1)
    # Bin 1 has heterozygous pair (0, 1): both slots carry valid states 0 and 1.
    assert np.all(own_state[0, 6:] == 0)
    assert np.all(own_state[1, 6:] == 1)

    for j in range(m):
        for slot in range(2):
            st = int(own_state[slot, j])
            if st >= 0:
                # Tolerance: subtracting own term from sum vs omitting it differs only by float64 rounding.
                np.testing.assert_allclose(own_flip[slot, j], flips_without_0[st, j], rtol=1e-9, atol=1e-10)
            else:
                assert own_flip[slot, j] == 0.0

    # Excluded sample gets all -1 / 0.0.
    ex_state, ex_flip = own_terms(labels0, alleles, site_gl[0], eps, True, ev_all, prior, cohort_full[0])
    np.testing.assert_array_equal(ex_state, -1)
    np.testing.assert_array_equal(ex_flip, 0.0)
