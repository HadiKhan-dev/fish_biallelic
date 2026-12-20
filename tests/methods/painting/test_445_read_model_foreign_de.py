"""v4.45.0 scientific tests for M-B01 (residual long-read DE + read_model gamma het-anchoring),
M-B02 (haplotype-coherent foreign read class + conditional depth-HMM loss + factored het shift),
and M-B17 (family_phase & downstream read-state scalar consistency).

Covers:
- M-B01 read_design_effect / window_read_de_symmetric: exact O(n_w) vs O(n_w^2), absent carry
  matches Kish, continuity at 500 -> 500.01 bp, monotonicity in carry_bp and correlation,
  contig-reversal and sample-permutation invariance, and long-read autozygous island SNR.
- M-B01 gamma het-anchoring: zero phantom het drift (<= 1e-12 nats/site) under bal != 0.5 and het_inv > 0,
  prefix agreement with read_model.emission.prefix[:3], skip guards on corrected_rows / override_sites
  (full and resident copy) / bypass / zero carry, and 0/1 REF/ALT swap invariance.
- M-B02 coherent foreign chain: exact rank-1 (W=C+1) compression vs brute-force (C+D)-state float64 HMM,
  fhet_shift exactness vs pure-Python reference & D5P w=0.5 scaling, fused two-strength equivalence,
  defeating 150 kb foreign reads on both homozygotes and imbalanced 4:1 heterozygotes at default
  foreign_read_share = 0.001, conditional depth-HMM loss, 0/1 swap, contig reversal, sample permutation,
  founder permutation + homologue-swap conjugation, and K=30 scaling / zero D-axis memory growth.
- M-B17 consistency: phase component_emissions (resident, windowed, corrected_rows) matches ReadEmissionBuilder
  D_eff, ReadEmissions confidence_ratio / label_ratio & build_at & compute.py held-batch preservation,
  stage_builder read_model wiring, and Kish preservation on non-read-state consumers.
- Strict Numba overload audit: zero undeclared overloads and zero duplicate declarations.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import (
    EvidenceDecisions,
    JointFitDetails,
    ReadModelDecision,
    ReadModelFit,
    SiteQualityDecision,
)
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.science.evidence.read_model.emission import cell_probabilities
from haplotype_reconstruction.science.evidence.read_model.emission import prefix as rm_prefix
from haplotype_reconstruction.science.painting import (
    emissions,
    fidelity,
    read_decode,
    read_factor,
    read_inputs,
    read_operator,
    transitions,
)
from haplotype_reconstruction.science.painting.parameters import (
    FOREIGN_BACKGROUND_PRIOR,
    NOMINAL_WINDOW_SITES,
    SHORT_READ_CARRY_REF_BP,
    PaintingParameters,
    ReadStateParameters,
)
from haplotype_reconstruction.science.phase.component import component_bin_design_effect, component_emissions
from haplotype_reconstruction.science.shared import reads as shared_reads
from haplotype_reconstruction.science.shared.observation import MissedLikelihoods, miss_likelihoods
from haplotype_reconstruction.stages.painting import compute as painting_compute
from haplotype_reconstruction.stages.painting import read_state as stage_read_state
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import publish
from tests.methods.painting import _builders as paint_builders
from tests.methods.phase import _fp_builders as phase_builders

pytestmark = pytest.mark.method_unit("pr06")

# Continuous float tolerances per AGENTS.md §2.6: well above float64 ULP drift, well below scientific scale.
RTOL = 1e-9
ATOL = 1e-10
# float32 bin matrix storage precision (~1e-7) compared against float64 references.
F32_RTOL = 1e-5
F32_ATOL = 1e-5


# --------------------------------------------------------------------------- Helpers


def _make_stationary_own_chain(rng, n_samples, n_sites, n_own, positions, carry_bp):
    """Build a strictly reversible stationary own-class chain in split_class_map order."""
    pi_own = np.zeros((n_samples, n_own), dtype=np.float64)
    minor = (n_own - 3) // 2
    for s in range(n_samples):
        half = rng.uniform(0.05, 0.22, size=minor + 1)
        mid = 1.0 - 2.0 * half.sum()
        p = np.concatenate([[mid], half, half])
        pi_own[s] = p / p.sum()
    law_own = np.broadcast_to(pi_own[None, :, :], (n_sites, n_samples, n_own)).copy()
    trans_own = np.zeros((n_sites, n_samples, n_own, n_own), dtype=np.float64)
    surv = np.zeros((n_samples, n_sites), dtype=np.float64)
    for s in range(n_samples):
        cb = carry_bp[s]
        for t in range(n_sites):
            dx = float(positions[t] - positions[t - 1]) if t > 0 else 1e9
            phi = math.exp(-dx / cb) if (t > 0 and cb > 0.0) else 0.0
            surv[s, t] = phi
            trans_own[t, s] = phi * np.eye(n_own) + (1.0 - phi) * pi_own[s][None, :]
    return trans_own, law_own, surv


def _make_coherent_problem(seed=20261214, n_samples=4, n_founders=6, n_sites=120, n_bins=12, n_own=5):
    """Build a non-trivial read-state problem with bal != 0.5, het_inv > 0, miss != 0, allele_misread > 0."""
    rng = np.random.default_rng(seed)
    gaps = rng.integers(50, 4000, size=n_sites)
    positions = np.cumsum(gaps).astype(np.int64)
    starts = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[:-1]
    stops = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[1:]
    window_index = (np.arange(n_bins, dtype=np.int64) // 3).astype(np.int64)
    carry_bp = np.resize(np.array([15000.0, 30000.0, 130.0, 0.0], dtype=np.float64), n_samples).copy()
    trans_own, law_own, surv = _make_stationary_own_chain(rng, n_samples, n_sites, n_own, positions, carry_bp)
    counts = rng.integers(0, 8, size=(n_samples, n_sites, 2)).astype(np.float64)
    error = rng.uniform(0.005, 0.03, size=n_samples)
    bal = np.resize(np.array([0.4805, 0.5027, 0.4910, 0.5120], dtype=np.float64), n_samples).copy()
    het_q = error + (1.0 - 2.0 * error) * bal
    het_inv = 0.00555

    minor = (n_own - 3) // 2
    hi = np.linspace(0.5, 1.0, minor + 2)[1:]
    f_c = np.concatenate([[0.5], hi, 1.0 - hi])
    class_lik = np.ones((n_samples, n_sites, 4, n_own), dtype=np.float64)
    for s in range(n_samples):
        e = error[s]
        for t in range(n_sites):
            r, a = counts[s, t, 0], counts[s, t, 1]
            class_lik[s, t, 0, :] = (e**a) * ((1.0 - e) ** r)
            class_lik[s, t, 3, :] = ((1.0 - e) ** a) * (e**r)
            for c in range(n_own):
                p1 = f_c[c] * (1.0 - e) + (1.0 - f_c[c]) * e
                p2 = (1.0 - f_c[c]) * (1.0 - e) + f_c[c] * e
                class_lik[s, t, 1, c] = (p1**a) * ((1.0 - p1) ** r)
                class_lik[s, t, 2, c] = (p2**a) * ((1.0 - p2) ** r)

    gl = np.full((n_samples, n_sites, 3), 1.0 / 3.0, dtype=np.float64)
    for s in range(n_samples):
        deepest = int(counts[s].sum(axis=1).max())
        hom = rm_prefix(float(error[s]), 0.0, deepest)
        het = rm_prefix(float(het_q[s]), float(het_inv), deepest)
        for t in range(n_sites):
            r, a = int(counts[s, t, 0]), int(counts[s, t, 1])
            d = r + a
            if d > 0:
                gl[s, t, 0], gl[s, t, 1], gl[s, t, 2] = cell_probabilities(hom, het, a, r, d)

    seen = counts.sum(axis=2) > 0
    alt_rows = rng.uniform(0.02, 0.98, size=(n_founders + 1, n_sites))
    q_coh = rng.uniform(0.1, 0.9, size=(n_samples, n_sites))
    coh_g = np.stack([(1.0 - q_coh) ** 2, 2.0 * q_coh * (1.0 - q_coh), q_coh**2], axis=2)
    loss_site = rng.uniform(0.0, 0.08, size=(n_samples, n_sites))
    miss_raw = rng.choice([-1.0, 1.0], size=n_sites) * rng.uniform(0.01, 0.1, size=n_sites)
    miss = np.where(rng.random(n_sites) < 0.15, miss_raw, 0.0)
    hom_factor = 0.5
    gl = miss_likelihoods(gl, miss, hom_factor)
    informative = seen & ((gl.max(axis=2) - gl.min(axis=2)) > 0.05)
    bg = (gl * coh_g).sum(axis=2)
    foreign_depth = np.resize(np.array([0.04, 0.02, 0.01, 0.0], dtype=np.float64), n_samples).copy()
    bypass = np.zeros(n_samples, dtype=np.bool_)
    apply_gamma = carry_bp > SHORT_READ_CARRY_REF_BP
    is_override = np.zeros(n_sites, dtype=np.bool_)

    return dict(
        positions=positions,
        starts=starts,
        stops=stops,
        window_index=window_index,
        carry_bp=carry_bp,
        trans_own=trans_own,
        law_own=law_own,
        surv=surv,
        class_lik=class_lik,
        counts=counts,
        error=error,
        het_q=het_q,
        het_inv=het_inv,
        apply_gamma=apply_gamma,
        is_override=is_override,
        gl=gl,
        seen=seen,
        informative=informative,
        alt_rows=alt_rows,
        bg=bg,
        loss_site=loss_site,
        miss=miss,
        hom_factor=hom_factor,
        foreign_depth=foreign_depth,
        bypass=bypass,
        eps=0.02,
        misread=0.005,
    )


def _compressed_loglik(matrices, scales, initial):
    """Exact total log-likelihood from compressed W x W bin matrices + scales + initial."""
    n_samples, n_pairs, n_bins, _, _ = matrices.shape
    ll = np.zeros((n_samples, n_pairs), dtype=np.float64)
    for s in range(n_samples):
        for p in range(n_pairs):
            v = initial[s].astype(np.float64).copy()
            acc = 0.0
            for b in range(n_bins):
                v = v @ matrices[s, p, b].astype(np.float64)
                acc += float(scales[s, p, b])
                z = float(v.sum())
                if z > 0.0:
                    acc += math.log(z)
                    v /= z
            ll[s, p] = acc
    return ll


def _exact_full_cd_loglik(tape):
    """Brute-force exact (C + D)-state HMM forward log-likelihood in float64 (zero rank-1 compression)."""
    (
        starts, stops, first, second, alt, trans_own, law_own, _,
        kappa_own, r_ref, r_alt, _, seen, gl, bg, eps, misread,
        surv, foreign_depth, _, pi_d, _,
    ) = tape
    n_samples, _, _, n_own = kappa_own.shape
    n_donors = len(pi_d)
    n_pairs = len(first)
    named = alt.shape[0] - 1
    entry_t = max(0, int(starts[0]) - 1)
    s_tot = n_own + n_donors
    ll = np.zeros((n_samples, n_pairs), dtype=np.float64)

    for s in range(n_samples):
        m = float(foreign_depth[s])
        p0 = math.exp(-m)
        p1 = -math.expm1(-m)
        has_for = m > 0.0
        for p in range(n_pairs):
            x, y = int(first[p]), int(second[p])
            same = (x == y) and (x < named)
            vec = np.zeros(s_tot, dtype=np.float64)
            vec[:n_own] = p0 * law_own[entry_t, s]
            vec[n_own:] = p1 * pi_d
            tot_ll = 0.0
            for t in range(int(starts[0]), int(stops[-1])):
                phi = float(surv[s, t])
                q = math.exp(-m * (1.0 - phi))
                p01 = -math.expm1(-m * (1.0 - phi))
                leave = p0 * (p01 / p1) if has_for else 1.0 - phi
                if has_for:
                    p_surv = -math.expm1(-m * phi) / p1
                    p_fresh = max(0.0, (1.0 - leave) - p_surv)
                else:
                    p_surv = 0.0
                    p_fresh = 1.0 - leave
                T = np.zeros((s_tot, s_tot), dtype=np.float64)
                T[:n_own, :n_own] = q * trans_own[t, s]
                T[:n_own, n_own:] = p01 * pi_d[None, :]
                T[n_own:, :n_own] = leave * law_own[t, s][None, :]
                T[n_own:, n_own:] = p_surv * np.eye(n_donors) + p_fresh * pi_d[None, :]
                vec = vec @ T
                if seen[s, t]:
                    g0, g1, g2 = gl[s, t]
                    b = bg[s, t]
                    w00, w01, w10, w11 = read_factor.configuration_weights(float(alt[x, t]), float(alt[y, t]), same)
                    if misread > 0.0:
                        e1 = misread
                        e0 = 1.0 - e1
                        w00, w01, w10, w11 = (
                            e0 * e0 * w00 + e0 * e1 * (w01 + w10) + e1 * e1 * w11,
                            e0 * e1 * w00 + e0 * e0 * w01 + e1 * e1 * w10 + e0 * e1 * w11,
                            e0 * e1 * w00 + e1 * e1 * w01 + e0 * e0 * w10 + e0 * e1 * w11,
                            e1 * e1 * w00 + e0 * e1 * (w01 + w10) + e0 * e0 * w11,
                        )
                    p_pair = w00 * g0 + (w01 + w10) * g1 + w11 * g2
                    mixed = (1.0 - eps) * p_pair + eps * b
                    if mixed > 0.0:
                        em = np.ones(s_tot, dtype=np.float64)
                        for c in range(n_own):
                            num = (
                                w00 * g0 * kappa_own[s, t, 0, c]
                                + (w01 * kappa_own[s, t, 1, c] + w10 * kappa_own[s, t, 2, c]) * g1
                                + w11 * g2 * kappa_own[s, t, 3, c]
                            )
                            em[c] = ((1.0 - eps) * num + eps * b) / mixed
                        if has_for:
                            num_ref = (
                                w00 * g0 * r_ref[s, t, 0]
                                + (w01 * r_ref[s, t, 1] + w10 * r_ref[s, t, 2]) * g1
                                + w11 * g2 * r_ref[s, t, 3]
                            )
                            num_alt = (
                                w00 * g0 * r_alt[s, t, 0]
                                + (w01 * r_alt[s, t, 1] + w10 * r_alt[s, t, 2]) * g1
                                + w11 * g2 * r_alt[s, t, 3]
                            )
                            r0 = ((1.0 - eps) * num_ref + eps * b) / mixed
                            r1 = ((1.0 - eps) * num_alt + eps * b) / mixed
                            for d in range(n_donors):
                                ad = alt[d, t]
                                em[n_own + d] = ad * r1 + (1.0 - ad) * r0
                        else:
                            em[n_own:] = 0.0
                        vec *= em
                z = float(vec.sum())
                if z > 0.0:
                    tot_ll += math.log(z)
                    vec /= z
            ll[s, p] = tot_ll
    return ll


def _compile_problem(prob, weight, *, foreign_het_shift=True, weight2=None):
    tape, initial = read_operator.coherent_site_tables(
        (prob["trans_own"], prob["law_own"], prob["class_lik"]),
        prob["seen"],
        prob["alt_rows"],
        prob["gl"],
        prob["bg"],
        prob["eps"],
        prob["starts"],
        prob["stops"],
        prob["counts"],
        prob["error"],
        prob["loss_site"],
        prob["surv"],
        prob["foreign_depth"],
        prob["bypass"],
        prob["misread"],
        miss=prob["miss"],
        homozygote_factor=prob["hom_factor"],
        het_q=prob["het_q"],
        het_inv=prob["het_inv"],
        apply_gamma=prob["apply_gamma"],
        is_override=prob["is_override"],
        background_prior=FOREIGN_BACKGROUND_PRIOR,
    )
    res = read_operator.coherent_bin_matrices(
        tape, initial, weight, weight2=weight2, foreign_het_shift=foreign_het_shift,
    )
    return res, initial, tape


# --------------------------------------------------------------------------- 1. M-B01 Residual DE


def test_zero_carry_kish_and_linear_read_de():
    """No sharing (carry_bp <= 0, None, NaN, inf) recovers Kish; O(n_w) matches naive O(n_w^2)."""
    rng = np.random.default_rng(44501)
    n_samples, n_sites, n_bins = 6, 180, 12
    positions = np.cumsum(rng.integers(50, 3500, size=n_sites)).astype(np.int64)
    starts = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[:-1]
    stops = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[1:]
    w_idx = (np.arange(n_bins, dtype=np.int64) // 3).astype(np.int64)
    informative = rng.random((n_samples, n_sites)) < 0.75
    counts = np.add.reduceat(informative.astype(np.int64), starts, axis=1)
    corr = 7.0 / (NOMINAL_WINDOW_SITES - 1)
    d_kish = emissions.window_design_effect(counts, w_idx, corr)

    # Only absent carry has zero weight. Positive carry interpolates smoothly through the reference distance.
    short_carries = np.array([0.0, -5.0, 128.4, SHORT_READ_CARRY_REF_BP, np.nan, np.inf], dtype=np.float64)
    d_short = emissions.read_design_effect(positions, informative, starts, stops, w_idx, corr, short_carries)
    # At the zero-carry limit interpolation adds zero by construction.
    assert_array_equal(d_short[[0, 1, 4, 5]], d_kish[[0, 1, 4, 5]])
    assert np.all(d_short[2:4] <= d_kish[2:4])
    assert np.any(d_short[3] < d_kish[3] - 1e-4)
    assert_array_equal(emissions.read_design_effect(positions, informative, starts, stops, w_idx, corr, None), d_kish)

    # Exact O(n_w) window_read_de_symmetric vs naive O(n_w^2) double sum.
    lr_carries = np.array([1500.0, 15000.0, 30000.0, 0.0, 500.0, 100000.0], dtype=np.float64)
    d_read = emissions.window_read_de_symmetric(positions, informative, starts, stops, w_idx, lr_carries)
    for s in range(n_samples):
        cb = lr_carries[s]
        for w in np.unique(w_idx):
            bins_w = np.flatnonzero(w_idx == w)
            site_pos = np.concatenate(
                [positions[starts[b] : stops[b]][informative[s, starts[b] : stops[b]]] for b in bins_w]
            )
            if len(site_pos) <= 1 or cb <= 0.0:
                expected = 1.0
            else:
                diff = np.abs(site_pos[:, None] - site_pos[None, :]).astype(np.float64)
                expected = float(np.exp(-diff / cb).sum() / len(site_pos))
            assert_allclose(d_read[s, bins_w], expected, rtol=RTOL, atol=ATOL)


def test_smooth_continuity_monotonicity_and_autozygous_island_snr():
    """Continuous at 500 -> 500.01 bp, monotone in carry_bp and correlation, and ~3x on 300 kb LR island."""
    n_sites = 400
    positions = np.linspace(0, 300_000, n_sites, dtype=np.int64)
    starts = np.arange(0, n_sites, 50, dtype=np.int64)
    stops = starts + 50
    w_idx = np.zeros(len(starts), dtype=np.int64)
    inf_one = np.ones((1, n_sites), dtype=np.bool_)

    corr_path = 3.0 / (NOMINAL_WINDOW_SITES - 1)
    corr_conf = 7.0 / (NOMINAL_WINDOW_SITES - 1)
    carries = np.array([130.0, 500.0, 500.01, 1000.0, 5000.0, 30000.0, 100000.0], dtype=np.float64)
    inf_all = np.repeat(inf_one, len(carries), axis=0)

    de_zero = emissions.read_design_effect(positions, inf_all, starts, stops, w_idx, 0.0, carries)
    de_path = emissions.read_design_effect(positions, inf_all, starts, stops, w_idx, corr_path, carries)
    de_conf = emissions.read_design_effect(positions, inf_all, starts, stops, w_idx, corr_conf, carries)
    d_kish_conf = 1.0 + (n_sites - 1) * corr_conf

    # r == 0 -> exact 1.0
    assert_allclose(de_zero, 1.0, rtol=RTOL, atol=ATOL)
    # Continuity at 500 -> 500.01 bp (no jump cliff)
    assert float(np.max(np.abs(de_conf[2] - de_conf[1]))) < 1e-3
    # Monotone decreasing in carry_bp and bounded in [1, D_kish]
    assert np.all(np.diff(de_conf[:, 0]) <= 1e-12)
    assert np.all(de_conf >= 1.0 - 1e-12) and np.all(de_conf <= d_kish_conf + 1e-12)
    # Monotone increasing in correlation -> confidence_ratio = D(path) / D(conf) <= 1
    assert np.all(de_path <= de_conf + 1e-12)
    # Long-read 300 kb autozygous island (n_w=400, carry=30 kb): D_kish = 29.2, D_eff in [2.8, 3.6]
    assert d_kish_conf > 25.0
    assert 2.8 <= float(de_conf[5, 0]) <= 3.6
    # Sparse window (n_w <= 1) -> exact 1.0
    sparse_inf = np.zeros((len(carries), n_sites), dtype=np.bool_)
    sparse_inf[:, 10] = True
    de_sparse = emissions.read_design_effect(positions, sparse_inf, starts, stops, w_idx, corr_conf, carries)
    assert_allclose(de_sparse, 1.0, rtol=RTOL, atol=ATOL)


def test_read_design_effect_reversal_and_permutation_symmetry():
    """read_design_effect is invariant under contig coordinate reversal and sample row permutation."""
    prob = _make_coherent_problem(seed=44503, n_samples=4, n_founders=4, n_sites=120, n_bins=12)
    corr = 7.0 / (NOMINAL_WINDOW_SITES - 1)
    de = emissions.read_design_effect(
        prob["positions"], prob["informative"], prob["starts"], prob["stops"],
        prob["window_index"], corr, prob["carry_bp"],
    )
    n_sites = len(prob["positions"])
    pos_rev = (prob["positions"][-1] - prob["positions"][::-1]).copy()
    starts_rev = (n_sites - prob["stops"][::-1]).copy()
    stops_rev = (n_sites - prob["starts"][::-1]).copy()
    widx_rev = (prob["window_index"].max() - prob["window_index"][::-1]).copy()
    inf_rev = prob["informative"][:, ::-1].copy()
    de_rev = emissions.read_design_effect(pos_rev, inf_rev, starts_rev, stops_rev, widx_rev, corr, prob["carry_bp"])
    assert_allclose(de, de_rev[:, ::-1], rtol=RTOL, atol=ATOL)

    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    de_perm = emissions.read_design_effect(
        prob["positions"], prob["informative"][perm], prob["starts"], prob["stops"], prob["window_index"],
        corr, prob["carry_bp"][perm],
    )
    assert_allclose(de[perm], de_perm, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- 2. M-B01 Gamma Het-Anchoring


def test_zero_phantom_het_drift_and_prefix_agreement():
    """gamma eliminates phantom het drift (<= 1e-12 nats/site) and matches emission.prefix[:3]."""
    e, q, k_inv = 0.02, 0.4805, 0.00555
    dp = 10
    hom = rm_prefix(e, 0.0, dp)
    het = rm_prefix(q, k_inv, dp)
    our_pref = read_operator._beta_binomial_log_prefix(q, k_inv, dp)
    assert_allclose(our_pref, het[:3], rtol=1e-12, atol=1e-12)
    our_bin = read_operator._beta_binomial_log_prefix(q, 0.0, dp)
    assert_allclose(our_bin, rm_prefix(q, 0.0, dp)[:3], rtol=1e-12, atol=1e-12)

    g0, g1, _ = cell_probabilities(hom, het, 0, dp, dp)
    # Without gamma, g1 * kappa_pure / g0 = 1.826 -> +0.6024 nats/site phantom het drift!
    ratio_old = (g1 * ((1.0 - e) ** dp) / (0.5**dp)) / g0
    assert math.log(ratio_old) > 0.5

    counts = np.array([[[float(dp), 0.0]]], dtype=np.float64)
    seen = np.array([[True]], dtype=np.bool_)
    gamma = read_operator.het_gamma_table(
        counts, seen, np.array([q]), k_inv, np.array([True]), np.array([False]),
    )[0, 0]
    ratio_new = (g1 * float(gamma) * ((1.0 - e) ** dp) / (0.5**dp)) / g0
    # Full anchoring removes the drift. Partial anchoring interpolates the fixed-depth probabilities.
    assert_allclose(ratio_new, 1., rtol=RTOL, atol=ATOL)
    for carry in (130., 500., 30_000.):
        w = math.exp(-SHORT_READ_CARRY_REF_BP / carry)
        mixed = read_operator.het_gamma_table(
            counts, seen, np.array([q]), k_inv, np.array([True]), gamma_weight=np.array([w]),
        )[0, 0]
        assert_allclose(ratio_old * mixed, (1. - w) * ratio_old + w, rtol=RTOL, atol=ATOL)


def test_gamma_weights_skip_corrected_override_resident_and_bypass():
    """gamma is exact 1.0 on corrected_rows, override_sites (full & resident copy), bypass, and zero carry."""
    rng = np.random.default_rng(44504)
    n_samples, n_sites = 4, 16
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 500
    counts = np.full((n_samples, n_sites, 2), 0, dtype=np.int32)
    counts[:, :, 0] = 8  # clean hom-REF -> strong gamma != 1 when active
    cohort = np.broadcast_to(np.array([0.25, 0.25], dtype=np.float64), (n_samples, n_sites, 2)).copy()
    rs_params = ReadStateParameters()
    # Samples 0, 1: long-read (30 kb), sample 1 is QC A corrected; sample 2: short-read (130 bp); sample 3: deep bypass
    counts[3, :, 0] = 80
    counts[3, :, 1] = 80
    surv_lr = shared_reads.ReadSurvival(
        grid=np.array([50.0, 50000.0]), weights=np.array([0.0, 1.0]), loss=0.0, status="fitted", fitted_loss=0.0,
        carry_bp=30000.0,
    )
    surv_sr = shared_reads.ReadSurvival(
        grid=np.array([50.0, 50000.0]), weights=np.array([1.0, 0.0]), loss=0.0, status="fitted", fitted_loss=0.0,
        carry_bp=130.0,
    )
    het_q = np.full(n_samples, 0.4805, dtype=np.float64)
    het_inv = 0.00555
    builder = read_inputs.ReadEmissionBuilder(
        base=partial(emissions.tempered_emissions, cohort=cohort),
        counts=counts,
        positions=positions,
        survival=surv_lr,
        error_rate=np.full(n_samples, 0.01),
        covering=np.array([4.0, 4.0, 4.0, 80.0]),
        cohort=cohort,
        minor=1,
        parameters=rs_params,
        library=np.array([0, 0, 1, 0], dtype=np.int64),
        survivals=[surv_lr, surv_sr],
        corrected_rows=(1,),
        foreign_read_share=0.001,
        heterozygote=het_q,
        het_inverse=het_inv,
    )
    rows = np.arange(n_samples, dtype=np.int64)
    bypass = builder._bypassed(rows, 0, n_sites)
    assert bool(bypass[3]) and not bool(bypass[:3].any())
    weight = builder.gamma_weights(rows, bypass)
    apply_g = weight > 0
    # v4.52.0 D08-07: gamma_weights is decoupled from deep-read bypass so sample 3 retains its library weight.
    assert_array_equal(apply_g, [True, False, True, True])
    # Independent limits, with tolerance for elementary function rounding.
    assert_allclose(
        weight, [np.exp(-500 / 30000), 0.0, np.exp(-500 / 130), np.exp(-500 / 30000)], rtol=RTOL, atol=ATOL
    )

    # Override detection on full MissedLikelihoods AND resident_columns slice
    gl_base = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    ov_sites = np.array([2, 7, 13], dtype=np.int64)
    ov_gl = np.full((n_samples, len(ov_sites), 3), 1.0 / 3.0, dtype=np.float64)
    missed_full = MissedLikelihoods(gl_base, None, override_sites=ov_sites, override_gl=ov_gl)
    sel_cols = np.array([1, 2, 5, 7, 10, 13], dtype=np.int64)
    weight_full, _ = read_inputs._gather_overrides(missed_full, sel_cols, slice(None))
    mask_full = weight_full > 0
    assert_array_equal(mask_full, [False, True, False, True, False, True])

    # Resident-copy MissedLikelihoods re-indexes override_sites into local copy columns
    class _ResidentWrapper:
        def __init__(self, arr):
            self._arr = arr
            self.shape = arr.shape

        def gather(self, samples, columns):
            return np.ascontiguousarray(self._arr[samples][:, columns], dtype=np.float64)

        def resident_columns(self, columns, samples=slice(None)):
            return _ResidentWrapper(self.gather(samples, columns))

    missed_res = MissedLikelihoods(_ResidentWrapper(gl_base), None, override_sites=ov_sites, override_gl=ov_gl)
    res_copy = missed_res.resident_columns(sel_cols)
    local_sites = np.arange(len(sel_cols), dtype=np.int64)
    weight_res, _ = read_inputs._gather_overrides(res_copy, local_sites, slice(None))
    mask_res = weight_res > 0
    assert_array_equal(mask_res, mask_full)

    # Confirm gamma is exact 1.0 on override sites & inactive samples, != 1.0 on active non-override sites.
    gamma = read_operator.het_gamma_table(
        counts[:, sel_cols].astype(np.float64),
        np.ones((n_samples, len(sel_cols)), dtype=np.bool_),
        het_q,
        het_inv,
        apply_g,
        mask_res,
        gamma_weight=weight,
    )
    # v4.52.0 D08-07: corrected row 1 skips gamma (exact 1.0), while deep uncorrected row 3 retains active gamma.
    assert_allclose(gamma[1], 1.0, rtol=RTOL, atol=ATOL)
    assert_allclose(gamma[:, mask_res], 1.0, rtol=RTOL, atol=ATOL)
    assert np.all(np.abs(gamma[0, ~mask_res] - 1.0) > 0.05)
    assert np.all(np.abs(gamma[3, ~mask_res] - 1.0) > 0.05)
    # Both eligible rows have identical counts. The change from unit weight scales with survival.
    assert_allclose((gamma[2] - 1.) * weight[0], (gamma[0] - 1.) * weight[2], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- 3. M-B02 Coherent Foreign Chain


def test_rank1_exactness_fhet_shift_d5p_and_fused_second_strength():
    """Balanced W=C+1 matches brute-force (C+D)-state float64 HMM; fhet_shift satisfies D5P w=0.5 & fused=unfused."""
    prob = _make_coherent_problem(seed=20261214, n_samples=4, n_founders=6, n_sites=120, n_bins=12, n_own=5)
    n_samples, n_bins = 4, 12
    w_unit = np.ones((n_samples, n_bins), dtype=np.float64)
    w_half = np.full((n_samples, n_bins), 0.5, dtype=np.float64)

    # 1. Exact rank-1 compression theorem (balanced mode vs brute-force C+D=12 float64 HMM)
    (mats_b, scs_b), init_b, tape_b = _compile_problem(prob, w_unit, foreign_het_shift=False)
    ll_b = _compressed_loglik(mats_b, scs_b, init_b)
    ll_ex = _exact_full_cd_loglik(tape_b)
    assert_allclose(ll_b, ll_ex, rtol=F32_RTOL, atol=F32_ATOL)

    # 2. fhet_shift D5P tempering scaling: LL(0.5) == 0.5 * LL(1.0)
    (mats_s1, scs_s1), init_s1, _ = _compile_problem(prob, w_unit, foreign_het_shift=True)
    (mats_s5, scs_s5), init_s5, _ = _compile_problem(prob, w_half, foreign_het_shift=True)
    ll_s1 = _compressed_loglik(mats_s1, scs_s1, init_s1)
    ll_s5 = _compressed_loglik(mats_s5, scs_s5, init_s5)
    assert_allclose(ll_s5, 0.5 * ll_s1, rtol=F32_RTOL, atol=F32_ATOL)

    # 3. Fused two-strength compilation (weight, weight2) matches separate calls exactly
    ((fm1, fs1), (fm2, fs2)), _, _ = _compile_problem(prob, w_unit, foreign_het_shift=True, weight2=w_half)
    assert_allclose(fm1, mats_s1, rtol=RTOL, atol=ATOL)
    assert_allclose(fs1, scs_s1, rtol=RTOL, atol=ATOL)
    assert_allclose(fm2, mats_s5, rtol=RTOL, atol=ATOL)
    assert_allclose(fs2, scs_s5, rtol=RTOL, atol=ATOL)


def test_coherent_foreign_defeats_150kb_foreign_read_on_hom_and_imbalanced_het():
    """At default foreign_read_share = 0.001, a 150 kb foreign long read from founder 0 embedded in a 300 kb locus
    scores decisively higher under the true pair in coherent foreign(0) than under false pair (true_h, 0) in own —
    for both a clean homozygote (3, 3) and an imbalanced 4:1 heterozygote (1, 3) — and fhet_shift decisively beats
    balanced foreign hets on the imbalanced heterozygote."""
    rng = np.random.default_rng(44505)
    n_founders, n_sites, n_bins = 5, 360, 12
    positions = np.arange(n_sites, dtype=np.int64) * 1000  # 360 kb span, 1 kb spacing
    starts = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[:-1]
    stops = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[1:]
    f_lo, f_hi = 105, 255  # 150 kb single foreign read from donor 0 with 105 kb clean flanks on both sides

    alt_rows = np.zeros((n_founders + 1, n_sites), dtype=np.float64)
    for k in range(n_founders):
        alt_rows[k] = rng.integers(0, 2, size=n_sites).astype(np.float64)
    alt_rows[3] = 0.0
    alt_rows[1] = (np.arange(n_sites) % 2).astype(np.float64)
    alt_rows[0] = 1.0  # donor 0 differs from founder 3 across the locus
    alt_rows[n_founders] = 0.5

    # s=0: true homozygote (3, 3) at ~10x depth (10 own REF on flanks, 9 own REF + 1 foreign ALT on [f_lo, f_hi))
    # s=1: true imbalanced 4:1 het (1, 3) (4 from founder 1 + 1 from founder 3 + 1 foreign read on [f_lo, f_hi))
    counts = np.zeros((2, n_sites, 2), dtype=np.int32)
    counts[0, :, 0] = 10
    counts[0, f_lo:f_hi, 0] = 9
    counts[0, f_lo:f_hi, 1] = 1
    for t in range(n_sites):
        a1 = int(alt_rows[1, t])
        has_for_read = 1 if (f_lo <= t < f_hi) else 0
        alt_c = 4 * a1 + has_for_read
        ref_c = 4 * (1 - a1) + 1
        counts[1, t, 0] = ref_c
        counts[1, t, 1] = alt_c

    error = np.full(2, 0.01, dtype=np.float64)
    gl = np.empty((2, n_sites, 3), dtype=np.float64)
    for s in range(2):
        hom = rm_prefix(float(error[s]), 0.0, 12)
        het = rm_prefix(0.5, 0.0, 12)
        for t in range(n_sites):
            r, a = int(counts[s, t, 0]), int(counts[s, t, 1])
            gl[s, t, 0], gl[s, t, 1], gl[s, t, 2] = cell_probabilities(hom, het, a, r, r + a)

    obs = np.ones((2, n_sites), dtype=np.bool_)
    cohort = np.broadcast_to(np.array([0.25, 0.25], dtype=np.float64), (2, n_sites, 2)).copy()
    rs_params = ReadStateParameters()
    surv_lr = shared_reads.ReadSurvival(
        grid=np.array([50.0, 100000.0]), weights=np.array([0.0, 1.0]), loss=0.02, status="fitted", fitted_loss=0.02,
        carry_bp=30000.0,
    )
    builder = read_inputs.ReadEmissionBuilder(
        base=partial(emissions.tempered_emissions, cohort=cohort),
        counts=counts,
        positions=positions,
        survival=surv_lr,
        error_rate=error,
        covering=np.array([5.0, 3.0], dtype=np.float64),
        cohort=cohort,
        minor=1,
        parameters=rs_params,
        foreign_read_share=0.001,  # production default!
    )
    sites_all = np.arange(n_sites, dtype=np.int64)
    em, _, _ = builder(
        gl, obs, sites_all, slice(None), alt_rows[:n_founders], alt_rows[n_founders],
        starts, stops, PaintingParameters(), robustness_epsilon=0.01, site_correlation=0.0,
    )
    first, second = np.triu_indices(n_founders + 1)
    pair_idx = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(first, second, strict=True))}
    read_ll = _compressed_loglik(em.read, em.read_log, em.initial)
    n_states = n_founders + 1

    def total_pair_ll(s_idx, a, b, r_ll=read_ll):
        lo, hi = min(a, b), max(a, b)
        return float(em.raw[s_idx, a * n_states + b].sum() + r_ll[s_idx, pair_idx[(lo, hi)]])

    # Homozygote (3, 3) beats false contaminated pair (0, 3) decisively (> 10 nats = > 22,000:1 odds)!
    assert total_pair_ll(0, 3, 3) > total_pair_ll(0, 0, 3) + 10.0
    # Imbalanced 4:1 heterozygote (1, 3) beats false pairs (0, 1) and (0, 3) strictly!
    assert total_pair_ll(1, 1, 3) > total_pair_ll(1, 0, 1) + 2.0
    assert total_pair_ll(1, 1, 3) > total_pair_ll(1, 0, 3) + 10.0

    # Compare coherent vs unlabelled on homozygote (3, 3), and fhet_shift vs balanced on imbalanced het (1, 3)
    ctape, cinit, _ = builder._build_coherent_tape(
        np.array([0, 1], dtype=np.int64), sites_all, gl, obs, alt_rows, 0.01, starts, stops,
    )
    m_bal, sc_bal = read_operator.coherent_bin_matrices(ctape, cinit, np.ones((2, n_bins)), foreign_het_shift=False)
    ll_bal = _compressed_loglik(m_bal, sc_bal, cinit)
    assert total_pair_ll(1, 1, 3, read_ll) > total_pair_ll(1, 1, 3, ll_bal) + 20.0

    utape, uinit = read_operator.site_tape(
        *builder._operator_inputs(np.array([0, 1], dtype=np.int64), sites_all, gl, obs, alt_rows, 0.01, starts, stops)
    )
    m_unl, sc_unl = read_operator.bin_matrices(utape, uinit, np.ones((2, n_bins)))
    ll_unl = _compressed_loglik(m_unl, sc_unl, uinit)
    assert total_pair_ll(0, 3, 3, read_ll) > total_pair_ll(0, 3, 3, ll_unl) + 50.0

    # Verify cached conditional depth-HMM loss is strictly positive and bounded in [0, 1) when loss > 0.
    _, _, _, _, cond_loss = builder._site_parts_with_loss(np.array([0, 1], dtype=np.int64), sites_all)
    assert cond_loss.shape == (2, n_sites)
    assert np.all(cond_loss >= 0.0) and np.all(cond_loss < 1.0) and float(cond_loss.mean()) > 0.0


def test_symmetries_coherent_shift_and_k30_scaling():
    """0/1 REF/ALT swap, contig reversal, sample perm, founder perm + swap_classes conjugation, and K=30."""
    prob = _make_coherent_problem(seed=20261214, n_samples=4, n_founders=6, n_sites=120, n_bins=12, n_own=5)
    corr = 7.0 / (NOMINAL_WINDOW_SITES - 1)
    de_base = emissions.read_design_effect(
        prob["positions"], prob["informative"], prob["starts"], prob["stops"],
        prob["window_index"], corr, prob["carry_bp"],
    )
    w_sm = 1.0 / de_base
    (m1, sc1), i1, tape1 = _compile_problem(prob, w_sm, foreign_het_shift=True)
    ll1 = _compressed_loglik(m1, sc1, i1)

    # 1. 0/1 REF/ALT Swap Invariance (with bal != 0.5, het_inv > 0, miss != 0, allele_misread > 0, gamma, fhet_shift)
    prob_swap = dict(prob)
    prob_swap["counts"] = prob["counts"][:, :, ::-1].copy()
    prob_swap["gl"] = prob["gl"][:, :, ::-1].copy()
    prob_swap["alt_rows"] = (1.0 - prob["alt_rows"]).copy()
    prob_swap["miss"] = (-prob["miss"]).copy()
    prob_swap["het_q"] = (1.0 - prob["het_q"]).copy()
    cl_sw = np.empty_like(prob["class_lik"])
    cl_sw[:, :, 0, :] = prob["class_lik"][:, :, 3, :]
    cl_sw[:, :, 3, :] = prob["class_lik"][:, :, 0, :]
    cl_sw[:, :, 1, :] = prob["class_lik"][:, :, 2, :]
    cl_sw[:, :, 2, :] = prob["class_lik"][:, :, 1, :]
    prob_swap["class_lik"] = cl_sw

    de_swap = emissions.read_design_effect(
        prob_swap["positions"], prob_swap["informative"], prob_swap["starts"], prob_swap["stops"],
        prob_swap["window_index"], corr, prob_swap["carry_bp"],
    )
    assert_allclose(de_base, de_swap, rtol=RTOL, atol=ATOL)
    (m2, sc2), i2, _ = _compile_problem(prob_swap, 1.0 / de_swap, foreign_het_shift=True)
    ll2 = _compressed_loglik(m2, sc2, i2)
    assert_allclose(ll1, ll2, rtol=F32_RTOL, atol=F32_ATOL)
    assert_allclose(sc1, sc2, rtol=RTOL, atol=ATOL)

    # 2. Contig coordinate reversal (stationary balanced coherent HMM at w = 1.0)
    n_sites = len(prob["positions"])
    pos_rev = (prob["positions"][-1] - prob["positions"][::-1]).copy()
    starts_rev = (n_sites - prob["stops"][::-1]).copy()
    stops_rev = (n_sites - prob["starts"][::-1]).copy()
    widx_rev = (prob["window_index"].max() - prob["window_index"][::-1]).copy()
    prob_rev = dict(prob)
    prob_rev["positions"] = pos_rev
    prob_rev["starts"] = starts_rev
    prob_rev["stops"] = stops_rev
    prob_rev["window_index"] = widx_rev
    for key in ("informative", "seen", "bg", "loss_site"):
        prob_rev[key] = prob[key][:, ::-1].copy()
    for key in ("counts", "gl"):
        prob_rev[key] = prob[key][:, ::-1, :].copy()
    prob_rev["alt_rows"] = prob["alt_rows"][:, ::-1].copy()
    prob_rev["miss"] = prob["miss"][::-1].copy()
    prob_rev["class_lik"] = prob["class_lik"][:, ::-1, :, :].copy()
    pi_own = prob["law_own"][0]
    prob_rev["law_own"] = np.broadcast_to(pi_own[None, :, :], (n_sites, 4, 5)).copy()
    tr_r = np.zeros_like(prob["trans_own"])
    sv_r = np.zeros_like(prob["surv"])
    for s in range(4):
        cb = prob["carry_bp"][s]
        for t in range(n_sites):
            dx = float(pos_rev[t] - pos_rev[t - 1]) if t > 0 else 1e9
            phi = math.exp(-dx / cb) if (t > 0 and cb > 0.0) else 0.0
            sv_r[s, t] = phi
            tr_r[t, s] = phi * np.eye(5) + (1.0 - phi) * pi_own[s][None, :]
    prob_rev["trans_own"] = tr_r
    prob_rev["surv"] = sv_r
    w_unit = np.ones((4, 12), dtype=np.float64)
    (mf_u, scf_u), if_u, _ = _compile_problem(prob, w_unit, foreign_het_shift=False)
    (mr_u, scr_u), ir_u, _ = _compile_problem(prob_rev, w_unit, foreign_het_shift=False)
    assert_allclose(
        _compressed_loglik(mf_u, scf_u, if_u), _compressed_loglik(mr_u, scr_u, ir_u),
        rtol=F32_RTOL, atol=F32_ATOL,
    )

    # 3. Sample row permutation invariance
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    prob_sp = dict(prob)
    for k in ("carry_bp", "surv", "class_lik", "counts", "error", "het_q", "apply_gamma", "gl", "seen", "informative",
              "bg", "loss_site", "foreign_depth", "bypass"):
        prob_sp[k] = prob[k][perm].copy()
    prob_sp["trans_own"] = prob["trans_own"][:, perm].copy()
    prob_sp["law_own"] = prob["law_own"][:, perm].copy()
    de_sp = emissions.read_design_effect(
        prob_sp["positions"], prob_sp["informative"], prob_sp["starts"], prob_sp["stops"],
        prob_sp["window_index"], corr, prob_sp["carry_bp"],
    )
    (m_sp, sc_sp), _, _ = _compile_problem(prob_sp, 1.0 / de_sp, foreign_het_shift=True)
    assert_allclose(de_base[perm], de_sp, rtol=RTOL, atol=ATOL)
    assert_allclose(m1[perm], m_sp, rtol=RTOL, atol=ATOL)
    assert_allclose(sc1[perm], sc_sp, rtol=RTOL, atol=ATOL)

    # 4. Founder label permutation + homologue-swap conjugation (K=6, fhet_shift)
    fperm = np.array([3, 0, 5, 1, 4, 2, 6], dtype=np.int64)
    prob_fp = dict(prob)
    prob_fp["alt_rows"] = prob["alt_rows"][fperm].copy()
    (m_fp, sc_fp), _, tape_fp = _compile_problem(prob_fp, w_sm, foreign_het_shift=True)
    f_idx, s_idx = tape1[2], tape1[3]
    fp_f, fp_s = tape_fp[2], tape_fp[3]
    pair_orig = {(int(x), int(y)): idx for idx, (x, y) in enumerate(zip(f_idx, s_idx, strict=True))}
    swap_p = np.concatenate([read_factor.swap_classes(1), [5]])
    for idx, (x, y) in enumerate(zip(fp_f, fp_s, strict=True)):
        ox, oy = int(fperm[x]), int(fperm[y])
        oidx = pair_orig[(min(ox, oy), max(ox, oy))]
        assert_allclose(sc_fp[:, idx], sc1[:, oidx], rtol=RTOL, atol=ATOL)
        ref_m = m1[:, oidx]
        if ox > oy:
            ref_m = ref_m[:, :, swap_p][:, :, :, swap_p]
        assert_allclose(m_fp[:, idx], ref_m, rtol=F32_RTOL, atol=F32_ATOL)

    # 5. K = 30 scaling smoke check: W = C + 1 = 6 (zero D-axis memory blowup), U = 496, all finite
    p30 = _make_coherent_problem(seed=44530, n_samples=2, n_founders=30, n_sites=60, n_bins=6, n_own=5)
    de30 = emissions.read_design_effect(
        p30["positions"], p30["informative"], p30["starts"], p30["stops"], p30["window_index"], corr, p30["carry_bp"],
    )
    (m30, sc30), i30, _ = _compile_problem(p30, 1.0 / de30, foreign_het_shift=True)
    assert m30.shape == (2, 496, 6, 6, 6)
    assert sc30.shape == (2, 496, 6)
    assert i30.shape == (2, 6)
    assert np.all(np.isfinite(m30)) and np.all(np.isfinite(sc30))

    # 6. K = 0 (BACKGROUND only) edge case
    p0 = _make_coherent_problem(seed=44500, n_samples=2, n_founders=0, n_sites=20, n_bins=2, n_own=5)
    (m0, sc0), i0, _ = _compile_problem(p0, np.ones((2, 2)), foreign_het_shift=True)
    assert m0.shape == (2, 1, 2, 6, 6) and i0.shape == (2, 6)
    assert np.all(np.isfinite(m0)) and np.all(np.isfinite(sc0))


# --------------------------------------------------------------------------- 4. M-B17 Consistency


def test_phase_component_emissions_matches_read_builder_de():
    """component_emissions (resident, windowed, corrected_rows) matches ReadEmissionBuilder raw on LR & SR."""
    inputs, _ = phase_builders.component(
        np.random.default_rng(44517),
        K=4,
        bins=8,
        sites_per_bin=12,
        pedigree=((-1, -1), (-1, -1), (0, 1), (0, -1)),
        bins_per_reference_window=4,
    )
    painted = inputs.painting
    obs = inputs.observations
    # Use a realistic confidence correlation and mixed long-read + short-read carry_bp
    corr = 7.0 / (NOMINAL_WINDOW_SITES - 1)
    painted_c = replace(painted, transitions=replace(painted.transitions, site_correlation=corr), packed_emissions=None)
    inputs_c = replace(inputs, painting=painted_c)

    carry = np.array([30000.0, 25000.0, 130.0, 0.0], dtype=np.float64)
    e_res = component_emissions(inputs_c, recompute=True, windowed=False, read_carry_bp=carry)
    e_win = component_emissions(inputs_c, recompute=True, windowed=True, read_carry_bp=carry)
    assert_allclose(e_res, e_win, rtol=RTOL, atol=ATOL)

    # Compare against ReadEmissionBuilder at exact same site_correlation, carry_bp, and observations
    n_samples, n_sites = obs.observed.shape
    selected = np.searchsorted(obs.positions, painted_c.states.positions)
    counts = np.full((n_samples, n_sites, 2), 3, dtype=np.int32)
    rs_params = ReadStateParameters()
    surv_list = [
        shared_reads.ReadSurvival(
            grid=np.array([50.0, 50000.0]), weights=np.array([0.0, 1.0]), loss=0.0, status="fitted", fitted_loss=0.0,
            carry_bp=float(c) if c > 0.0 else None,
        )
        for c in carry
    ]
    builder = read_inputs.ReadEmissionBuilder(
        base=partial(emissions.tempered_emissions, cohort=obs.loo_frequencies, allele_misread=painted_c.allele_misread),
        counts=counts,
        positions=obs.positions,
        survival=surv_list[0],
        error_rate=np.full(n_samples, 0.01),
        covering=np.full(n_samples, 3.0),
        cohort=obs.loo_frequencies,
        minor=1,
        parameters=rs_params,
        library=np.arange(n_samples, dtype=np.int64),
        survivals=surv_list,
        foreign_read_share=0.001,
    )
    alt_prob = emissions.state_alt_probabilities(painted_c.states.named_alleles)
    cfg = replace(PaintingParameters(), emission_log_floor=painted_c.emission_log_floor)
    re_out, _, _ = builder(
        obs.likelihoods,
        obs.observed,
        selected,
        slice(None),
        alt_prob,
        painted_c.states.background_frequency,
        painted_c.bins.starts,
        painted_c.bins.stops,
        cfg,
        robustness_epsilon=painted_c.robustness_epsilon,
        site_correlation=corr,
        window_index=painted_c.window_index,
    )
    n_states = painted_c.states.n_states
    assert_allclose(e_res, re_out.raw.reshape(n_samples, n_states, n_states, -1), rtol=RTOL, atol=ATOL)

    # At zero carry the two design effects coincide. Even the 130 bp library has a small
    # adjustment at these marker spacings. Compare both phase build routes to the same law.
    e_kish = component_emissions(inputs_c, recompute=True, windowed=False, read_carry_bp=None)
    assert_allclose(e_res[3], e_kish[3], rtol=RTOL, atol=ATOL)
    short_shift = float(np.max(np.abs(e_res[2] - e_kish[2])))
    long_shift = float(np.max(np.abs(e_res[:2] - e_kish[:2])))
    assert 0 < short_shift < long_shift and long_shift > 1e-2

    # corrected_rows refresh on packed_emissions uses read_design_effect consistently
    packed = np.empty((n_samples, n_states * (n_states + 1) // 2, len(painted_c.bins.starts)), dtype=np.float64)
    emissions.pack_emissions(e_res.reshape(n_samples, n_states * n_states, -1), packed, 0, n_states)
    gl_mod = obs.likelihoods.copy()
    gl_mod[0] = np.clip(gl_mod[0] * 0.7 + 0.1, 1e-6, 1.0)
    gl_mod[0] /= gl_mod[0].sum(axis=-1, keepdims=True)
    inputs_corr = replace(
        inputs_c,
        observations=replace(obs, likelihoods=gl_mod),
        painting=replace(painted_c, packed_emissions=packed),
    )
    e_corr_cached = component_emissions(inputs_corr, recompute=False, corrected_rows=(0,), read_carry_bp=carry)
    e_corr_full = component_emissions(inputs_corr, recompute=True, read_carry_bp=carry)
    assert_allclose(e_corr_cached, e_corr_full, rtol=RTOL, atol=ATOL)

    # Non-read-state consumer component_bin_design_effect (switch_refine) keeps D_kish unchanged
    bin_de = component_bin_design_effect(inputs_c)
    gl_g, obs_g = emissions.gather_sites(obs.likelihoods, obs.observed, selected)
    from haplotype_reconstruction.science.shared.cohort import gather_laws
    from haplotype_reconstruction.science.shared.observation import background_likelihoods
    gl_m = emissions.mix_window(
        gl_g, background_likelihoods(gl_g, gather_laws(obs.loo_frequencies, selected)),
        painted_c.robustness_epsilon, painted_c.allele_misread,
    )
    expected_kish = emissions.design_effect(gl_m, obs_g, painted_c.bins.starts, corr, painted_c.window_index)
    assert_allclose(bin_de, expected_kish, rtol=RTOL, atol=ATOL)


def test_read_emissions_confidence_ratio_build_at_compute_held_and_stage_builder(tmp_path):
    """at_confidence/at_label use exact D_eff ratio, build_at matches __call__, compute preserves held_batch.raw,
    parts= keeps Kish, and stage_builder passes read_model heterozygote & het_inverse."""
    rng = np.random.default_rng(44518)
    n_samples, n_bins, sites_per_bin = 3, 6, 16
    n_sites = n_bins * sites_per_bin
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 1000
    counts = np.full((n_samples, n_sites, 2), 2, dtype=np.int32)
    cohort = np.broadcast_to(np.array([0.25, 0.25], dtype=np.float64), (n_samples, n_sites, 2)).copy()
    rs_params = ReadStateParameters()
    surv_lr = shared_reads.ReadSurvival(
        grid=np.array([50.0, 50000.0]), weights=np.array([0.0, 1.0]), loss=0.01, status="fitted", fitted_loss=0.01,
        carry_bp=30000.0,
    )
    r_path = 3.0 / (NOMINAL_WINDOW_SITES - 1)
    r_conf = 7.0 / (NOMINAL_WINDOW_SITES - 1)
    builder = read_inputs.ReadEmissionBuilder(
        base=partial(emissions.tempered_emissions, cohort=cohort),
        counts=counts,
        positions=positions,
        survival=surv_lr,
        error_rate=np.full(n_samples, 0.01),
        covering=np.full(n_samples, 2.0),
        cohort=cohort,
        minor=1,
        parameters=rs_params,
        confidence_correlation=r_conf,
        label_correlation=0.0,
        foreign_read_share=0.001,
        heterozygote=np.full(n_samples, 0.49),
        het_inverse=0.004,
    )
    gl = rng.dirichlet(np.ones(3), size=(n_samples, n_sites))
    obs = np.ones((n_samples, n_sites), dtype=np.bool_)
    alt = rng.choice([0.0, 1.0], size=(3, n_sites)).astype(np.float64)
    bg = np.full(n_sites, 0.5, dtype=np.float64)
    starts = np.arange(0, n_sites, sites_per_bin, dtype=np.int64)
    stops = starts + sites_per_bin
    w_idx = np.zeros(n_bins, dtype=np.int64)  # single 96-site LR window so D_eff != D_kish!
    sites = np.arange(n_sites, dtype=np.int64)
    cfg = PaintingParameters()

    em_path, _, inf = builder(
        gl, obs, sites, slice(None), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_path, window_index=w_idx,
    )
    em_conf_direct, _, _ = builder(
        gl, obs, sites, slice(None), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_conf, window_index=w_idx,
    )
    # Passing Kish-scaled raw into at_confidence must still yield EXACT D_eff(conf) raw & matrices!
    kish_scaled = em_path.raw * emissions.confidence_scale(inf, starts, r_path, r_conf, w_idx)[:, None, :]
    assert float(np.max(np.abs(kish_scaled - em_conf_direct.raw))) > 1e-2
    conf_cb = em_path.confidence
    em_conf_via = em_path.at_confidence(kish_scaled)
    assert_allclose(em_conf_via.raw, em_conf_direct.raw, rtol=RTOL, atol=ATOL)
    assert_allclose(em_conf_via.read, em_conf_direct.read, rtol=RTOL, atol=ATOL)
    assert_allclose(em_conf_via.read_log, em_conf_direct.read_log, rtol=RTOL, atol=ATOL)
    # Prebuilt buffers cleared immediately on consumption (A36-01)
    assert conf_cb.matrices is None and conf_cb.scales is None

    # at_label yields exact r=0 raw & clears deferred coherent tape
    lbl_cb = em_path.label
    em_lbl_direct, _, _ = builder(
        gl, obs, sites, slice(None), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=0.0, window_index=w_idx,
    )
    em_lbl_via = em_path.at_label(kish_scaled)
    assert_allclose(em_lbl_via.raw, em_lbl_direct.raw, rtol=RTOL, atol=ATOL)
    assert_allclose(em_lbl_via.read, em_lbl_direct.read, rtol=RTOL, atol=ATOL)
    assert_allclose(em_lbl_via.read_log, em_lbl_direct.read_log, rtol=RTOL, atol=ATOL)
    assert lbl_cb.tape is None

    # fit_buffer & copy_fit_slice preserve confidence_ratio and label_ratio
    buf = em_path.fit_buffer(n_samples)
    v = buf.copy_fit_slice(em_path, 0, n_samples)
    assert_allclose(v.confidence_ratio, em_path.confidence_ratio, rtol=RTOL, atol=ATOL)
    assert_allclose(v.label_ratio, em_path.label_ratio, rtol=RTOL, atol=ATOL)

    # build_at matches __call__ on selected bins
    picked = np.array([1, 4], dtype=np.int64)
    em_at, _, _ = builder.build_at(
        gl, obs, sites, slice(None), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_path, bins=picked, window_index=w_idx,
    )
    assert_allclose(em_at.raw, em_path.raw[:, :, picked], rtol=RTOL, atol=ATOL)
    assert_allclose(em_at.read, em_path.read[:, :, picked], rtol=RTOL, atol=ATOL)
    assert_allclose(em_at.read_log, em_path.read_log[:, :, picked], rtol=RTOL, atol=ATOL)

    # parts= (label_continuity) bypasses read_design_effect and preserves D_kish
    part_out, _, _ = builder(
        gl, obs, sites, slice(None), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_conf,
        parts=(starts, stops, np.arange(n_bins, dtype=np.int64)), window_index=w_idx,
    )
    base_kish, _, _ = builder.base(
        gl, obs, sites, slice(None), alt, bg, starts, stops, cfg,
        robustness_epsilon=0.01, site_correlation=r_conf,
        parts=(starts, stops, np.arange(n_bins, dtype=np.int64)), window_index=w_idx,
    )
    assert_allclose(part_out, base_kish, rtol=RTOL, atol=ATOL)

    # compute.py decode_component preserves held_batch.raw when held is not path_fit (no Kish overwrite!)
    panel = paint_builders.make_panel(alt.astype(np.int8), positions=positions)
    gmap = paint_builders.genetic_map(5.0)
    # Build matching states/bins and fit_emissions with path & held confidence batches
    dec_states, dec_bins = painting_compute.decoding_grid(panel, cfg, gmap)
    n_st = dec_states.n_states
    n_b = dec_bins.n_bins
    dest = transitions.destination_law(n_st, 0.05)
    resets = transitions.reset_probabilities(np.full(max(0, n_b - 1), 0.01), 1.0)
    m_path = fidelity.ChainModel(
        rate=1.0,
        share=0.01,
        error_rate=1e-4,
        transition=transitions.track_transition(resets, dest),
        fidelity=fidelity.fidelity_table(np.full(max(0, n_b - 1), 1000.0), 0.01, 1e-4),
        site_correlation=r_path,
        destination=dest,
    )
    m_conf = replace(m_path, site_correlation=r_conf)
    n_u = n_st * (n_st + 1) // 2
    path_raw = np.full((n_samples, n_st * n_st, n_b), -2.0, dtype=np.float64)
    conf_raw = np.full((n_samples, n_st * n_st, n_b), -1.35, dtype=np.float64)  # distinct from Kish rescaling!
    r_mat = np.ones((n_samples, n_u, n_b, 1, 1), dtype=np.float32)
    r_log = np.zeros((n_samples, n_u, n_b), dtype=np.float64)
    r_init = np.ones((n_samples, 1), dtype=np.float64)
    elig = np.ones(n_samples, dtype=np.bool_)
    sel_s = np.arange(dec_states.n_sites, dtype=np.int64)
    inf_d = np.ones((n_samples, dec_states.n_sites), dtype=np.bool_)
    obs_d = np.ones((n_samples, dec_states.n_sites), dtype=np.bool_)
    path_em = read_decode.ReadEmissions(path_raw, r_mat, r_log, r_init, -1)
    conf_em = read_decode.ReadEmissions(conf_raw, r_mat, r_log, r_init, -1)
    fit_em = {
        float(r_path): {0: (path_em, elig, 0, n_samples, inf_d, obs_d)},
        float(r_conf): {0: (conf_em, elig, 0, n_samples, inf_d, obs_d)},
    }
    dec = painting_compute.decode_component(
        panel,
        gl[:, : dec_states.n_sites],
        obs[:, : dec_states.n_sites],
        sel_s,
        cfg,
        gmap,
        model=m_path,
        confidence_model=m_conf,
        robustness_epsilon=0.01,
        site_correlation=r_path,
        batch_samples=n_samples,
        reverse=False,
        fit_emissions=fit_em,
        copy_mass=0.05,
    )
    assert dec.packed_emissions is not None
    unpacked = emissions.unpack_emissions(dec.packed_emissions, n_st)
    assert_allclose(unpacked, conf_raw, rtol=RTOL, atol=ATOL)

    # stage_builder wires fitted read_model heterozygote and het_inverse into ReadEmissionBuilder
    ev_path = tmp_path / "contig_c1.ckpt"
    file = CheckpointFile(str(ev_path), kind="contig")
    fit = ReadModelFit(
        name="sample_beta_binomial",
        error_logit=np.array([-4.5, -4.2, -4.0], dtype=np.float64),
        balance_logit=np.array([-0.1, 0.05, -0.02], dtype=np.float64),
        log_concentration=-math.log(0.00555),
        mixing=np.zeros((n_samples, 2), dtype=np.float64),
        success=True,
        details=JointFitDetails(
            hyper_mean=np.array([-4.2, 0.0], dtype=np.float64),
            hyper_variance=np.array([0.2, 0.2], dtype=np.float64),
            polish_steps=1,
            polish_converged=True,
            polish_shift=0.0,
            message="ok",
            iterations=5,
        ),
    )
    decisions = EvidenceDecisions(
        contig="c1",
        input_positions=positions,
        dropped={},
        site_quality=SiteQualityDecision(
            enabled=False,
            applied=False,
            reason="test",
            kept=np.ones(n_sites, dtype=np.bool_),
        ),
        sample_quality=None,
        read_model=ReadModelDecision(
            applied=True,
            selected=fit.name,
            fallback_reason=None,
            fold_observations=(n_sites,),
            observations_used=n_sites,
            high_depth_excluded=0,
            candidates={fit.name: fit},
        ),
    )
    ev_id = "ev-m-b01-test"
    publish(
        file,
        "evidence",
        ev_id,
        dict(
            schema=6,
            gl_encoding="dense",
            contig="c1",
            sample_ids=[f"s{i}" for i in range(n_samples)],
            decisions=to_payload(decisions),
            counts=counts,
            positions=positions,
        ),
    )
    setup = dict(
        samples=stage_read_state._sample_summary("c1", decisions, counts.sum(axis=2, dtype=np.int32)),
        library=np.zeros(n_samples, dtype=np.int64),
        survival=dict(
            grid=surv_lr.grid, weights=surv_lr.weights, loss=surv_lr.loss,
            status=surv_lr.status, fitted_loss=surv_lr.fitted_loss, carry_bp=surv_lr.carry_bp,
        ),
        survivals=(None,),
        splits=[],
    )
    built = stage_read_state.stage_builder(
        partial(emissions.tempered_emissions, cohort=cohort),
        file,
        ev_id,
        cohort,
        r_conf,
        replace(cfg, foreign_read_share=0.001, read_state=replace(rs_params, detection_z=4.0)),
        read_setup=setup,
    )
    exp_err, exp_het = fit.error_and_heterozygote()
    assert_allclose(built.error_rate, exp_err, rtol=RTOL, atol=ATOL)
    assert_allclose(built.heterozygote, exp_het, rtol=RTOL, atol=ATOL)
    assert_allclose(built.het_inverse, 0.00555, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- 5. Strict Overload Audit


def test_strict_zero_undeclared_overloads_for_new_and_modified_kernels():
    """Exercising all new/modified kernels (writable & read-only inputs) compiles zero undeclared overloads."""
    prob = _make_coherent_problem(seed=44599, n_samples=3, n_founders=4, n_sites=36, n_bins=4, n_own=5)
    corr = 7.0 / (NOMINAL_WINDOW_SITES - 1)

    # Make read-only copies of inputs to prove wrappers normalize cleanly without compiling extra overloads.
    ro_pos = prob["positions"].copy()
    ro_pos.flags.writeable = False
    ro_inf = prob["informative"].copy()
    ro_inf.flags.writeable = False
    ro_starts = prob["starts"].copy()
    ro_starts.flags.writeable = False
    ro_stops = prob["stops"].copy()
    ro_stops.flags.writeable = False
    ro_widx = prob["window_index"].copy()
    ro_widx.flags.writeable = False
    ro_carry = prob["carry_bp"].copy()
    ro_carry.flags.writeable = False

    de = emissions.read_design_effect(ro_pos, ro_inf, ro_starts, ro_stops, ro_widx, corr, ro_carry)
    w = (1.0 / de).copy()
    w.flags.writeable = False
    w2 = np.full_like(w, 0.5)
    w2.flags.writeable = False

    # Exercise coherent_site_tables + coherent_bin_matrices (single & fused, shift=True & shift=False)
    ctape, cinit = read_operator.coherent_site_tables(
        (prob["trans_own"], prob["law_own"], prob["class_lik"]),
        prob["seen"], prob["alt_rows"], prob["gl"], prob["bg"], prob["eps"],
        ro_starts, ro_stops, prob["counts"], prob["error"], prob["loss_site"], prob["surv"],
        prob["foreign_depth"], prob["bypass"], prob["misread"], miss=prob["miss"],
        homozygote_factor=prob["hom_factor"], het_q=prob["het_q"], het_inv=prob["het_inv"],
        apply_gamma=prob["apply_gamma"], is_override=prob["is_override"],
    )
    read_operator.coherent_bin_matrices(ctape, cinit, w, foreign_het_shift=True)
    read_operator.coherent_bin_matrices(ctape, cinit, w, weight2=w2, foreign_het_shift=False)

    # Exercise site_tape + bin_matrices with gamma active (foreign_read_share == 0 path)
    tape, init = read_operator.site_tape(
        (prob["trans_own"], prob["law_own"], prob["class_lik"]),
        prob["seen"], prob["alt_rows"], prob["gl"], prob["bg"], prob["eps"],
        ro_starts, ro_stops, prob["counts"], prob["error"], np.zeros(3), np.zeros(3),
        prob["bypass"], prob["misread"], miss=prob["miss"], homozygote_factor=prob["hom_factor"],
        het_q=prob["het_q"], het_inv=prob["het_inv"], apply_gamma=prob["apply_gamma"],
        is_override=prob["is_override"],
    )
    read_operator.bin_matrices(tape, init, w)

    # Strict audit: zero undeclared overloads AND zero duplicate declarations across emissions & read_operator
    for mod in (emissions, read_operator):
        for decl in core_kernels.declarations():
            if decl.module != mod.__name__ or not decl.overloads:
                continue
            assert len(decl.overloads) == len(set(decl.overloads)), (
                f"{decl.module}.{decl.function} has duplicate declared overloads"
            )
            compiled = set(decl.dispatcher.overloads)
            undeclared = compiled - set(decl.overloads)
            assert undeclared == set(), (
                f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
            )
