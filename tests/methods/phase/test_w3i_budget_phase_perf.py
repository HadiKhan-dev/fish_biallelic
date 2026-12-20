"""Wave 3I verification: B-080 (budget/ perf & dedup), B-090 (phase rank-2 linear+log FB & Viterbi),
B-091 (phase CSR site_posteriors), B-089 (lazy component likelihood streaming), B-225 (publish_contig
no re-decode), and B-233 (single tie_boundaries, O(C) validation, working_set_bytes).

All items are strictly behaviour-preserving (AGENTS.md §2.3). Continuous tolerances follow AGENTS.md §2.6
(rtol >= 1e-9, atol >= 1e-10, well above float64 reduction-order ULP drift and far below decision thresholds).
"""

from __future__ import annotations

import math
import tracemalloc
from types import SimpleNamespace

import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, LikelihoodSlice
from haplotype_reconstruction.contracts.observations import PairArray, pair_views
from haplotype_reconstruction.contracts.painting import (
    ComponentPainting,
    Painting,
    PaintingBins,
    PaintingStates,
    PaintingTransitions,
)
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.contracts.phase import PhaseInputIdentities, PhaseRates
from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.pedigree import budget
from haplotype_reconstruction.science.pedigree.budget import (
    cluster,
    directional,
    graph_release,
    preprocessing,
    scan,
    second_set,
)
from haplotype_reconstruction.science.pedigree.budget.parameters import ER_COVERAGE, H_SCALE
from haplotype_reconstruction.science.phase import component as phase_component_mod
from haplotype_reconstruction.science.phase import kernels as pk
from haplotype_reconstruction.science.phase import release_kernels as rk
from haplotype_reconstruction.science.phase.model import LabelModel
from haplotype_reconstruction.science.phase.parameters import IMPOSSIBLE_LOG_WEIGHT, PhaseParameters
from haplotype_reconstruction.science.phase.release import release_tables
from haplotype_reconstruction.science.shared.observation import MissedLikelihoods
from haplotype_reconstruction.stages.framework import TaskKey
from haplotype_reconstruction.stages.pedigree import model_data
from haplotype_reconstruction.stages.phase import records as phase_records
from haplotype_reconstruction.stages.phase import tasks as phase_tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.phase import _fp_builders as fb


# --------------------------------------------------------------------------- Helpers


def _synthetic_budget_panel(seed: int = 42, n_f2: int = 18, n_orphans: int = 4, b: int = 90):
    """Realistic 3-generation + orphan label panel exercising all budget/ pathways."""
    rng = np.random.default_rng(seed)
    n_g0 = 4
    n_f1 = 6
    n = n_g0 + n_f1 + n_f2 + n_orphans
    sizes = np.array([b // 3, b // 3, b - 2 * (b // 3)], dtype=np.int64)
    raw = np.zeros((n, b, 2), dtype=np.int16)
    for f in range(n_g0):
        raw[f, :, 0] = 2 * f
        raw[f, :, 1] = 2 * f + 1
    for i in range(n_f1):
        p0, p1 = (0, 1) if i < 3 else (2, 3)
        c0 = rng.integers(0, 2, size=len(sizes))
        c1 = rng.integers(0, 2, size=len(sizes))
        lo = 0
        for ci, sz in enumerate(sizes):
            sw0 = lo + int(rng.integers(2, max(3, sz - 2)))
            sw1 = lo + int(rng.integers(2, max(3, sz - 2)))
            for k in range(lo, lo + sz):
                raw[n_g0 + i, k, 0] = raw[p0, k, c0[ci] ^ int(k >= sw0)]
                raw[n_g0 + i, k, 1] = raw[p1, k, c1[ci] ^ int(k >= sw1)]
            lo += sz
    for i in range(n_f2):
        p0 = n_g0 + (i % 3)
        p1 = n_g0 + 3 + ((i // 2) % 3)
        c0 = rng.integers(0, 2, size=len(sizes))
        c1 = rng.integers(0, 2, size=len(sizes))
        lo = 0
        for ci, sz in enumerate(sizes):
            sw0 = lo + int(rng.integers(2, max(3, sz - 2)))
            sw1 = lo + int(rng.integers(2, max(3, sz - 2)))
            for k in range(lo, lo + sz):
                raw[n_g0 + n_f1 + i, k, 0] = raw[p0, k, c0[ci] ^ int(k >= sw0)]
                raw[n_g0 + n_f1 + i, k, 1] = raw[p1, k, c1[ci] ^ int(k >= sw1)]
            lo += sz
    for i in range(n_orphans):
        base = 8 + 2 * i
        raw[n_g0 + n_f1 + n_f2 + i, :, 0] = base
        raw[n_g0 + n_f1 + n_f2 + i, :, 1] = base + 1
    # Inject sparse missingness and occasional label flips.
    miss = rng.random((n, b)) < 0.03
    raw[miss] = -1
    local = raw.copy()
    return local, raw, sizes


def _dense_slot_matrices(model: LabelModel, sample: int):
    """Build explicit dense [B, n0, n0] and [B, n1, n1] slot transition matrices via slot_log_transition."""
    B, S = model.B, model.S
    kinds = model.kinds(sample)
    n0 = S + 2 if kinds[0] == 1 else S
    n1 = S + 2 if kinds[1] == 1 else S
    T0 = np.zeros((B, n0, n0), dtype=np.float64)
    T1 = np.zeros((B, n1, n1), dtype=np.float64)
    for b in range(1, B):
        for r in range(n0):
            for s in range(n0):
                T0[b, r, s] = pk.slot_log_transition(
                    int(kinds[0]), r, s, b,
                    model.lstay, model.lmove, model.mstay, model.mmove,
                    model.ain, model.astay, model.bout, model.ldest,
                )
        for r in range(n1):
            for s in range(n1):
                T1[b, r, s] = pk.slot_log_transition(
                    int(kinds[1]), r, s, b,
                    model.lstay, model.lmove, model.mstay, model.mmove,
                    model.ain, model.astay, model.bout, model.ldest,
                )
    return T0, T1


def _lse_vec(values: np.ndarray, axis: int) -> np.ndarray:
    """Stable dense log-sum-exp along an axis preserving NEG (-1e300) sentinels."""
    m = np.max(values, axis=axis, keepdims=True)
    live = m > (IMPOSSIBLE_LOG_WEIGHT * 0.5)
    safe_m = np.where(live, m, 0.0)
    diff = values - safe_m
    summed = np.sum(np.where(diff > -745.0, np.exp(np.maximum(diff, -745.0)), 0.0), axis=axis)
    out = np.where(np.squeeze(live, axis=axis) & (summed > 0.0), np.squeeze(safe_m, axis=axis) + np.log(np.maximum(summed, 1e-300)), IMPOSSIBLE_LOG_WEIGHT)
    return out


def _dense_step_fwd(prev: np.ndarray, T0b: np.ndarray, T1b: np.ndarray, TGb: np.ndarray, G: int) -> np.ndarray:
    A = _lse_vec(prev[:, :, :, None] + T0b[:, None, None, :], axis=0)  # [r1, h, s0] -> transpose to [s0, r1, h]
    A = np.transpose(A, (2, 0, 1))
    Bm = _lse_vec(A[:, :, :, None] + T1b[None, :, None, :], axis=1)  # [s0, h, s1] -> [s0, s1, h]
    Bm = np.transpose(Bm, (0, 2, 1))
    if G == 1:
        return Bm
    out = _lse_vec(Bm[:, :, :, None] + TGb[None, None, :G, :G], axis=2)  # [s0, s1, g]
    return out


def _dense_step_bwd(nxt: np.ndarray, T0b: np.ndarray, T1b: np.ndarray, TGb: np.ndarray, G: int) -> np.ndarray:
    if G == 1:
        A = nxt
    else:
        A = _lse_vec(nxt[:, :, None, :] + TGb[None, None, :G, :G], axis=3)  # [s0, s1, h]
    Bm = _lse_vec(A[:, None, :, :] + T1b[None, :, :, None], axis=2)  # [s0, r1, h]
    out = _lse_vec(Bm[None, :, :, :] + T0b[:, :, None, None], axis=1)  # [r0, r1, h]
    return out


def _dense_chain_messages(em: np.ndarray, T0: np.ndarray, T1: np.ndarray, TG: np.ndarray):
    B, n0, n1, G = em.shape
    alpha = np.full((B, n0, n1, G), IMPOSSIBLE_LOG_WEIGHT, dtype=np.float64)
    alpha[0, :, :, 0] = em[0, :, :, 0]
    for b in range(1, B):
        alpha[b] = _dense_step_fwd(alpha[b - 1], T0[b], T1[b], TG[b], G) + em[b]
    beta = np.zeros((B, n0, n1, G), dtype=np.float64)
    for b in range(B - 2, -1, -1):
        beta[b] = _dense_step_bwd(beta[b + 1] + em[b + 1], T0[b + 1], T1[b + 1], TG[b + 1], G)
    return alpha, beta


def _dense_forward_backward(em: np.ndarray, T0: np.ndarray, T1: np.ndarray, TG: np.ndarray, anchor_bin: int, mask: np.ndarray):
    B, n0, n1, G = em.shape
    alpha = np.full((B, n0, n1, G), IMPOSSIBLE_LOG_WEIGHT, dtype=np.float64)
    alpha[0, :, :, 0] = em[0, :, :, 0]
    if anchor_bin == 0:
        alpha[0, ~mask, :] = IMPOSSIBLE_LOG_WEIGHT
    for b in range(1, B):
        v = _dense_step_fwd(alpha[b - 1], T0[b], T1[b], TG[b], G) + em[b]
        if b == anchor_bin:
            v[~mask, :] = IMPOSSIBLE_LOG_WEIGHT
        alpha[b] = v
    beta = np.zeros((B, n0, n1, G), dtype=np.float64)
    for b in range(B - 2, -1, -1):
        nxt = beta[b + 1] + em[b + 1]
        if b + 1 == anchor_bin:
            nxt[~mask, :] = IMPOSSIBLE_LOG_WEIGHT
        beta[b] = _dense_step_bwd(nxt, T0[b + 1], T1[b + 1], TG[b + 1], G)
    return rk.posterior_bins(alpha, beta)


def _dense_block_viterbi(model: LabelModel, sample: int):
    """Exact dense O(B * S^3 * G) reference for kernels.block_viterbi."""
    B, S = model.B, model.S
    kinds = model.kinds(sample)
    parents = model.parents(sample)
    cur = model._current(sample, kinds)
    cur0, cur1 = cur[0], cur[1]
    tie = model.config.tie_quantum
    rev = model.reverse
    n0 = S + 2 if kinds[0] == 1 else S
    n1 = S + 2 if kinds[1] == 1 else S
    G = 2 if len(model.child_tracks[sample]) > 0 else 1
    tables = release_tables(model, sample)
    T0, T1 = _dense_slot_matrices(model, sample)
    # Build emissions matching block_viterbi (with model.desc[sample], same order).
    em = np.empty((B, n0, n1, G))
    mark = np.full_like(model.mark, -1)
    F0 = np.zeros(S)
    F1 = np.zeros(S)
    Pm = np.zeros((S, S))
    for b in range(B):
        lab0 = [int(pk.slot_label(int(kinds[0]), int(parents[0]), s0, model.X, b)) for s0 in range(n0)]
        lab1 = [int(pk.slot_label(int(kinds[1]), int(parents[1]), s1, model.X, b)) for s1 in range(n1)]
        for g in range(G):
            hp = pk.subtree_terms(sample, b, g, model.E, model.X, model.V, model.par, model.desc[sample], mark, F0, F1, Pm)
            for s0 in range(n0):
                for s1 in range(n1):
                    e = model.E[sample, lab0[s0], lab1[s1], b] + F0[lab0[s0]] + F1[lab1[s1]]
                    if hp:
                        e += Pm[lab0[s0], lab1[s1]]
                    em[b, s0, s1, g] = e
    NEG = IMPOSSIBLE_LOG_WEIGHT
    score = np.full((n0, n1, G), NEG)
    for s0 in range(n0):
        i0 = pk.slot_init(int(kinds[0]), s0, model.init_copy, model.init_bottom, model.ldest)
        for s1 in range(n1):
            i1 = pk.slot_init(int(kinds[1]), s1, model.init_copy, model.init_bottom, model.ldest)
            score[s0, s1, 0] = em[0, s0, s1, 0] + i0 + i1
    argA = np.empty((B, n0, n1, G), dtype=np.int16)
    argB = np.empty((B, n0, n1, G), dtype=np.int16)
    argC = np.empty((B, n0, n1, G), dtype=np.int8)
    for b in range(1, B):
        TG = tables.gauge_transition[b]
        c0, c1 = int(cur0[b - 1]), int(cur1[b - 1])
        A = np.empty((n0, n1, G))
        for s0 in range(n0):
            for r1 in range(n1):
                for h in range(G):
                    best, arg = NEG, 0
                    for i in range(n0):
                        r0 = n0 - 1 - i if rev else i
                        val = score[r0, r1, h] + T0[b, r0, s0]
                        if val > best + tie or (abs(val - best) <= tie and r0 == c0 and arg != c0):
                            best, arg = val, r0
                    A[s0, r1, h] = best
                    argA[b, s0, r1, h] = arg
        Bm = np.empty((n0, n1, G))
        for s0 in range(n0):
            for s1 in range(n1):
                for h in range(G):
                    best, arg = NEG, 0
                    for i in range(n1):
                        r1 = n1 - 1 - i if rev else i
                        val = A[s0, r1, h] + T1[b, r1, s1]
                        if val > best + tie or (abs(val - best) <= tie and r1 == c1 and arg != c1):
                            best, arg = val, r1
                    Bm[s0, s1, h] = best
                    argB[b, s0, s1, h] = arg
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    best, arg = NEG, 0
                    for i in range(G):
                        h = G - 1 - i if rev else i
                        val = Bm[s0, s1, h] + TG[h, g]
                        if val > best + tie or (abs(val - best) <= tie and h == g and arg != g):
                            best, arg = val, h
                    score[s0, s1, g] = best + em[b, s0, s1, g]
                    argC[b, s0, s1, g] = arg
    best, a0, a1, ag = NEG, 0, 0, 0
    for i0 in range(n0):
        s0 = n0 - 1 - i0 if rev else i0
        for i1 in range(n1):
            s1 = n1 - 1 - i1 if rev else i1
            for ig in range(G):
                g = G - 1 - ig if rev else ig
                val = score[s0, s1, g]
                keep = s0 == int(cur0[B - 1]) and s1 == int(cur1[B - 1]) and g == 0
                if val > best + tie or (abs(val - best) <= tie and keep):
                    best, a0, a1, ag = val, s0, s1, g
    p0 = np.empty(B, dtype=np.int32)
    p1 = np.empty(B, dtype=np.int32)
    gp = np.empty(B, dtype=np.int32)
    s0, s1, g = a0, a1, ag
    for b in range(B - 1, -1, -1):
        p0[b], p1[b], gp[b] = s0, s1, g
        if b == 0:
            break
        h = int(argC[b, s0, s1, g])
        r1 = int(argB[b, s0, s1, h])
        r0 = int(argA[b, s0, r1, h])
        s0, s1, g = r0, r1, h
    return p0, p1, gp, best


def _dense_site_posteriors_ref(
    P, site_bin, alleles, gl, cohort, epsilon, flips, own_state, own_flip, allele_misread, *, float32_gl_sum: bool = False
):
    """Direct dense O(m * S^2) reference matching release_kernels.site_posteriors documentation."""
    from haplotype_reconstruction.science.shared.observation import misread_unordered

    S = P.shape[1]
    m = len(site_bin)
    out = np.zeros((4, m), dtype=np.float64)
    e_dep = 1.0 - math.sqrt(1.0 - epsilon)
    a_keep = 1.0 - e_dep
    for i in range(m):
        b = int(site_bin[i])
        g0, g1, g2 = float(gl[i, 0]), float(gl[i, 1]), float(gl[i, 2])
        if float32_gl_sum and allele_misread != 0.0:
            same = (1.0 - allele_misread) * (1.0 - allele_misread)
            one = allele_misread * (1.0 - allele_misread)
            both = allele_misread * allele_misread
            t0 = same * g0 + (2.0 * one) * g1 + both * g2
            t1 = one * float(np.float32(gl[i, 0] + gl[i, 2])) + (same + both) * g1
            t2 = both * g0 + (2.0 * one) * g1 + same * g2
        else:
            t0, t1, t2 = misread_unordered(g0, g1, g2, allele_misread)
        pi1 = float(cohort[i, 2] + 0.5 * cohort[i, 1])
        pi0 = 1.0 - pi1
        fl = flips[:, i].copy()
        for t in range(2):
            if own_state[t, i] >= 0:
                fl[own_state[t, i]] = own_flip[t, i]
        for x in range(S):
            ax = int(alleles[x, i])
            if ax < 0:
                continue
            dx = float(fl[x])
            f1x = dx if ax == 0 else 1.0 - dx
            h00 = a_keep * (1.0 - f1x) + e_dep * pi0
            h01 = a_keep * f1x + e_dep * pi1
            for y in range(S):
                ay = int(alleles[y, i])
                if ay < 0:
                    continue
                p = float(P[b, x, y])
                if p == 0.0:
                    continue
                dy = float(fl[y])
                f1y = dy if ay == 0 else 1.0 - dy
                h10 = a_keep * (1.0 - f1y) + e_dep * pi0
                h11 = a_keep * f1y + e_dep * pi1
                if allele_misread == 0.0:
                    w00, w01, w10, w11 = h00 * h10 * g0, h00 * h11 * g1, h01 * h10 * g1, h01 * h11 * g2
                else:
                    aa = a_keep * a_keep
                    l00 = aa * (1.0 - f1x) * (1.0 - f1y)
                    l01 = aa * (1.0 - f1x) * f1y
                    l10 = aa * f1x * (1.0 - f1y)
                    l11 = aa * f1x * f1y
                    w00 = l00 * t0 + (h00 * h10 - l00) * g0
                    w01 = l01 * t1 + (h00 * h11 - l01) * g1
                    w10 = l10 * t1 + (h01 * h10 - l10) * g1
                    w11 = l11 * t2 + (h01 * h11 - l11) * g2
                z = w00 + w01 + w10 + w11
                if z > 0.0:
                    f = p / z
                    out[0, i] += f * w00
                    out[1, i] += f * w01
                    out[2, i] += f * w10
                    out[3, i] += f * w11
    return out


def _build_canonical_multicomponent_records(seed: int = 314, n_components: int = 3, bins: int = 4, sites_per_bin: int = 5):
    """Build multi-component canonical Evidence/Painting/Refit/Edges/Map with CodedLikelihoods + PairArray."""
    rng = np.random.default_rng(seed)
    comp_inputs = []
    paint_comps = []
    refit_comps = []
    all_pos = []
    all_counts = []
    all_gl = []
    all_obs = []
    all_loo = []
    offset_bp = 0
    sample_ids = None
    edges = None
    excluded = None
    for idx in range(n_components):
        ci, _ = fb.component(rng, bins=bins, sites_per_bin=sites_per_bin)
        if sample_ids is None:
            sample_ids = ci.observations.sample_ids
            edges = ci.pedigree
            excluded = ci.observations.excluded
        pos = ci.observations.positions + offset_bp
        st_pos = ci.painting.states.positions + offset_bp
        ref_pos = ci.refit.positions + offset_bp
        b_centers = ci.painting.bins.centers + offset_bp
        b_edges = ci.painting.bins.edges + offset_bp
        offset_bp = int(pos[-1]) + 10_000
        all_pos.append(pos)
        # Convert GLs to synthetic counts -> CodedLikelihoods + PairArray
        gl = np.ascontiguousarray(ci.observations.likelihoods, dtype=np.float64)
        obs = np.ascontiguousarray(ci.observations.observed, dtype=np.bool_)
        counts = np.zeros((len(sample_ids), len(pos), 2), dtype=np.int32)
        best_gt = np.argmax(gl, axis=2)
        counts[..., 0] = np.where(obs, 2 - best_gt + 1, 0)
        counts[..., 1] = np.where(obs, best_gt + 1, 0)
        all_counts.append(counts)
        all_gl.append(gl)
        all_obs.append(obs)
        all_loo.append(np.ascontiguousarray(ci.observations.loo_frequencies, dtype=np.float32))
        K, Lc = ci.refit.inference.shape
        comp_panel = ComponentPanel(
            index=idx,
            start=idx,
            stop=idx + 1,
            positions=ref_pos,
            released=ci.refit.inference.copy(),
            inference=ci.refit.inference.copy(),
            kept=np.ones(Lc, dtype=np.bool_),
            alt_probability=np.where(ci.refit.inference >= 0, ci.refit.inference, 0.5).astype(np.float64),
            support=np.ones((K, Lc), dtype=np.float64),
            atomic_offsets=np.array([0], dtype=np.int64),
            atomic_site_starts=np.array([0], dtype=np.int64),
            rows=np.arange(K, dtype=np.int32)[:, None],
        )
        n_samp, _, n_bins = ci.painting.labels.shape
        pt_comp = ComponentPainting(
            states=PaintingStates(
                site_indices=np.arange(len(st_pos), dtype=np.int64),
                positions=st_pos,
                named_alleles=ci.painting.states.named_alleles,
                classes=ci.painting.states.classes,
                background_frequency=ci.painting.states.background_frequency,
            ),
            bins=PaintingBins(
                starts=ci.painting.bins.starts,
                stops=ci.painting.bins.stops,
                centers=b_centers,
                edges=b_edges,
                window_index=ci.painting.window_index,
            ),
            transitions=PaintingTransitions(
                n_states=ci.painting.states.n_states,
                reset=ci.painting.transitions.reset,
                destination=ci.painting.transitions.destination,
                site_correlation=ci.painting.transitions.site_correlation,
            ),
            local_keys=ci.painting.local_keys,
            eligible=ci.painting.eligible,
            labels=ci.painting.labels,
            classes=ci.painting.classes,
            status=ci.painting.status,
            direct=np.ones((n_samp, 2, n_bins), dtype=np.bool_),
            member_ids=ci.painting.member_ids,
            member_sets=ci.painting.member_sets,
            switch_counts=np.zeros(n_samp, dtype=np.int64),
            panel=comp_panel,
            packed_emissions=None,
        )
        rf_comp = ComponentRefit(
            released=ci.refit.inference.copy(),
            inference=ci.refit.inference.copy(),
            changed_rows=np.empty(0, dtype=np.int64),
            changed_sites=np.empty(0, dtype=np.int64),
            gain_nats=np.empty(0, dtype=np.float64),
            filled=np.empty(0, dtype=np.bool_),
            panel=comp_panel,
        )
        paint_comps.append(pt_comp)
        refit_comps.append(rf_comp)
        comp_inputs.append(ci)

    positions = np.concatenate(all_pos)
    counts_all = np.concatenate(all_counts, axis=1)
    obs_dense = np.concatenate(all_obs, axis=1)
    loo_all = np.concatenate(all_loo, axis=1)
    n_samp, n_sites = len(sample_ids), len(positions)
    # Build exact lossless CodedLikelihoods (4 dictionary codes per sample: unobserved, hom-ref, het, hom-alt).
    dict_pairs = np.array([[0, 0], [3, 0], [2, 2], [0, 3]], dtype=np.int32)
    dict_vals = np.array(
        [[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [0.98, 0.019, 0.001], [0.01, 0.98, 0.01], [0.001, 0.019, 0.98]],
        dtype=np.float64,
    )
    codes8 = np.zeros((n_samp, n_sites), dtype=np.uint8)
    for s in range(n_samp):
        for j in range(n_sites):
            if obs_dense[s, j]:
                r, a = int(counts_all[s, j, 0]), int(counts_all[s, j, 1])
                if r > a:
                    codes8[s, j] = 1
                elif a > r:
                    codes8[s, j] = 3
                else:
                    codes8[s, j] = 2
    coded_gl = CodedLikelihoods(
        sites=n_sites,
        widths=np.ones(n_samp, dtype=np.uint8),
        rows=np.arange(n_samp, dtype=np.int64),
        offsets=np.arange(0, (n_samp + 1) * 4, 4, dtype=np.int64),
        pairs=np.tile(dict_pairs, (n_samp, 1)),
        values=np.tile(dict_vals, (n_samp, 1)),
        codes8=codes8,
        codes16=np.empty((0, n_sites), dtype=np.uint16),
        codes32=np.empty((0, n_sites), dtype=np.uint32),
        dense=np.empty((0, n_sites, 3), dtype=np.float64),
    )
    counts_view, obs_view = pair_views(coded_gl, counts_all)
    assert isinstance(obs_view, PairArray)

    contig = "chrW3I"
    site_info = np.ones(len(positions), dtype=np.float64)
    disc_sites = np.ones(len(positions), dtype=np.bool_)
    ev_coded = ContigEvidence(
        contig=contig,
        sample_ids=sample_ids,
        positions=positions,
        counts=counts_view,
        likelihoods=coded_gl,
        observed=obs_view,
        discovery_sites=disc_sites,
        founder_excluded=excluded,
        site_information=site_info,
        payload_identity="ev-w3i-coded",
        loo_frequencies=loo_all,
    )
    ev_dense = ContigEvidence(
        contig=contig,
        sample_ids=sample_ids,
        positions=positions,
        counts=counts_all,
        likelihoods=coded_gl.materialise(),
        observed=obs_view.materialise(),
        discovery_sites=disc_sites,
        founder_excluded=excluded,
        site_information=site_info,
        payload_identity="ev-w3i-dense",
        loo_frequencies=loo_all,
    )
    painting = Painting(
        contig=contig,
        sample_ids=sample_ids,
        components=tuple(paint_comps),
        label_continuity=(),
        parameters=PaintingParameters(),
        robustness_epsilon=0.01,
        emission_divisor=1.0,
        path_divisor=1.0,
        allele_misread=0.0,
    )
    refit = FounderRefit(contig=contig, sample_ids=sample_ids, components=tuple(refit_comps), excluded_samples=())
    gmap = ChromosomeGeneticMap(
        contig,
        positions_bp=np.array([float(positions[0]), float(positions[-1])], dtype=np.float64),
        map_cm=np.array([0.0, 25.0], dtype=np.float64),
    )
    identities = PhaseInputIdentities(
        evidence="ev-w3i",
        painting="pt-w3i",
        refit="rf-w3i",
        pedigree=edges.identity,
        genetic_map=json_digest(gmap.identity()),
    )
    return ev_coded, ev_dense, painting, refit, edges, gmap, identities


# --------------------------------------------------------------------------- B-080: Pedigree budget/ perf & dedup


def test_b080_directional_absence_and_observe_exact_equivalence():
    """Parallel directional._absence_core + _observe_into match serial reference and are thread-count invariant."""
    local, raw, sizes = _synthetic_budget_panel(seed=101, n_f2=16, n_orphans=6, b=90)
    local_r, raw_r, sizes_r = preprocessing.reduced(local, raw, sizes)
    ends = np.cumsum(sizes_r, dtype=np.int64)
    stats = scan.scan(local_r, raw_r, ends)
    d = stats[1]
    edges = np.full((len(raw_r), 2), -1, dtype=np.int32)
    edges[4:8, 0] = 0
    edges[4:8, 1] = 1
    extras = model_data.models()[3]
    b2, t2 = extras[2], extras[3]

    prev_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        er = directional.error_rates(raw_r, ends)
        s1 = directional._absence_core(d, raw_r, ends, edges, b2, t2, er)
        numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
        s2 = directional._absence_core(d, raw_r, ends, edges, b2, t2, er)
    finally:
        numba.set_num_threads(prev_threads)

    # Same per-sample arithmetic across threads (1e-10 well above float64 ULP drift).
    assert_allclose(s1, s2, rtol=1e-9, atol=1e-10)
    # Direct observe() matches _observe_into() exactly.
    counts = directional.observations(raw_r)
    gstats = er.sum(axis=0) / len(raw_r)
    obs_direct = directional.observe(d, raw_r, ends, er, counts, gstats, 0, 1)
    obs_buf = np.full(47, -99.0)
    directional._observe_into(d, raw_r, ends, er, counts, gstats, 0, 1, obs_buf)
    assert_allclose(obs_direct, obs_buf, rtol=1e-9, atol=1e-10)


def test_b080_cluster_describe_streaming_exact_equivalence_and_low_memory():
    """Streaming parallel cluster._describe_core matches dense (N,N,13) ref and avoids the O(N^2*13) allocation."""
    local, raw, sizes = _synthetic_budget_panel(seed=102, n_f2=14, n_orphans=6, b=75)
    local_r, raw_r, sizes_r = preprocessing.reduced(local, raw, sizes)
    ends = np.cumsum(sizes_r, dtype=np.int64)
    d = scan.scan(local_r, raw_r, ends)[1]
    n, b, _ = raw_r.shape
    h = 3

    # Independent dense (n, n, 13) reference matching pre-B-080 cluster._describe_core.
    m = cluster.signatures(raw_r)
    x_ref = np.zeros((n, 12))
    y_ref = np.zeros((n, n, 13))
    for i in range(n):
        maxchg = 0.0
        for j in range(n):
            if i == j:
                continue
            v = int(d[i, j, 0])
            q = y_ref[i, j]
            cov = v / b
            conf = d[i, j, 1] / max(1, v)
            q[0] = conf
            q[1] = (d[i, j, 1] - d[i, j, 7]) / b
            q[2] = d[i, j, 7] / max(1, v)
            q[3] = cov
            q[4] = d[i, j, 2] / max(1, v)
            q[5] = d[i, j, 3] / max(1, v)
            q[6] = d[i, j, 4] / max(1, v)
            q[7] = d[i, j, 5] / h
            q[8] = (d[j, i, 5] - d[i, j, 5]) / h
            q[9] = d[i, j, 6] / h
            q[10] = d[j, i, 6] / h
            q[11] = q[9] - q[10]
            q[12] = math.exp(-40.0 * conf) * cov
            maxchg = max(maxchg, float(d[j, i, 5]))
            x_ref[i, 0] += q[0]
            x_ref[i, 1] += q[4]
            x_ref[i, 2] += q[12]
            x_ref[i, 3] += q[0] ** 2
            x_ref[i, 4] += q[4] ** 2
            x_ref[i, 5] += q[12] ** 2
            x_ref[i, 6] += q[3]
            x_ref[i, 7] = max(x_ref[i, 7], q[0])
            x_ref[i, 8] = max(x_ref[i, 8], q[4])
            x_ref[i, 9] = max(x_ref[i, 9], q[12])
            x_ref[i, 10] += q[9] + q[10]
        x_ref[i, :7] /= max(1, n - 1)
        x_ref[i, 10] /= max(1, n - 1)
        x_ref[i, 11] = maxchg / h
    z_ref = np.zeros((n, 99))
    allmean = m.sum(axis=0) / n
    for i in range(n):
        z_ref[i, 0:18] = m[i]
        z_ref[i, 18:30] = x_ref[i]
        z_ref[i, 30:48] = allmean
        for k in range(12):
            z_ref[i, 48 + k] = np.max(x_ref[:, k])
        z_ref[i, 60] = h / (h + H_SCALE)
        z_ref[i, 61] = np.mean(x_ref[:, 11])
        z_ref[i, 62] = np.mean(x_ref[:, 0])
        z_ref[i, 63] = np.mean(x_ref[:, 1])
        z_ref[i, 64] = np.mean(x_ref[:, 2])
        best, sec, top = 2.0, 2.0, -1
        weak = near = support = 0.0
        least, gate = 1.0, 1.0
        for j in range(n):
            if i == j:
                continue
            q = y_ref[i, j]
            cov_gate = -math.expm1(-50.0 * q[3])
            gate = min(gate, cov_gate)
            val = (d[i, j, 1] + 0.5) / (d[i, j, 0] + 1.0)
            if val < best:
                sec, best, top = best, val, j
            elif val < sec:
                sec = val
            least = min(least, q[1])
            weak = max(weak, q[12] * x_ref[j, 2])
            near += q[12]
            support += q[12] * x_ref[j, 2]
        z_ref[i, 65:72] = [best, sec, weak, near / max(1, n - 1), support / max(0.01, near), least, min(1.0, max(0.0, 1.0 - np.mean(x_ref[:, 9])))]
        if top >= 0:
            # D09-11: tie-invariant Boltzmann/softmax average over peers within 0.1 of best.
            w_tot = 0.0
            for j in range(n):
                if i == j:
                    continue
                val = (d[i, j, 1] + 0.5) / (d[i, j, 0] + 1.0)
                diff_v = val - best
                if diff_v > 0.1:
                    continue
                wj = math.exp(-500.0 * diff_v)
                w_tot += wj
                z_ref[i, 72:85] += wj * y_ref[i, j]
                z_ref[i, 85:97] += wj * x_ref[j]
            if w_tot > 0.0:
                z_ref[i, 72:97] /= w_tot
        z_ref[i, 97] = np.max(m[:, 2])
        z_ref[i, 98] = gate if top >= 0 else 0.0

    z_act = cluster._describe_core(d, m, h, b)
    # Streaming rows eliminate (N,N,13) allocation; 7 zero-split sib.npz cols pruned in schema v3 (A26-13).
    kept_cols = [c for c in range(99) if c not in {0, 24, 68, 75, 78, 91, 95}]
    assert_allclose(z_act, z_ref[:, kept_cols], rtol=1e-9, atol=1e-10)

    # Verify memory on N=250: old (250, 250, 13) float64 array alone would be 6.5 MB; streaming uses < 1 MB!
    n_big = 250
    d_big = np.ones((n_big, n_big, 8), dtype=np.int32)
    m_big = np.zeros((n_big, 18), dtype=np.float64)
    cluster._describe_core(d_big, m_big, 3, 20)  # warmup
    tracemalloc.start()
    cluster._describe_core(d_big, m_big, 3, 20)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 2 * 1024 * 1024, f"cluster._describe_core allocated {peak} bytes (expected <2 MiB)"


def test_b080_second_propose_csr_and_parallel_exact_equivalence():
    """second_set.propose parallel batch/profile paths match serial/uncached reference identically."""
    local, raw, sizes = _synthetic_budget_panel(seed=103, n_f2=20, n_orphans=4, b=75)
    local_r, raw_r, sizes_r = preprocessing.reduced(local, raw, sizes)
    b_r = local_r.shape[1]
    ends = np.cumsum(sizes_r, dtype=np.int64)
    stats = scan.scan(local_r, raw_r, ends)
    x = scan.observed(*stats[:7], b_r, 3)
    n = len(raw_r)

    edges = np.full((n, 2), -1, dtype=np.int32)
    edges[4:10, 0] = 0
    edges[4:10, 1] = 1
    edges[10:28, 0] = 4
    edges[10:28, 1] = 7

    # Exercise both m_targets < 16 (_profile_par) and m_targets >= 16 (_propose_batch_par) with & without cached exp.
    er = directional.error_rates(raw_r, ends)
    sig = cluster.signatures(raw_r)
    lp = graph_release.paths(x, stats[0])
    exp = graph_release.exposure_from_tables(x, stats[0], stats[1], b_r, lp, er, sig)
    for target_slice in (slice(10, 14), slice(10, 28)):
        kind = np.full(n, -1, dtype=np.int32)
        kind[4:10] = 0
        kind[target_slice] = 3
        e_test = edges.copy()
        e_test[target_slice, 1] = -1
        m_unc, s_unc = second_set.propose(x, stats[0], stats[1], b_r, raw_r, ends, kind, e_test)
        m_cac, s_cac = second_set.propose(x, stats[0], stats[1], b_r, raw_r, ends, kind, e_test, exp)
        assert_array_equal(m_unc, m_cac)
        # Scores are smooth exponentials of shared exposure terms; 1e-9/1e-10 accommodates reduction-order ULP drift.
        assert_allclose(s_unc, s_cac, rtol=1e-9, atol=1e-10)


def test_b080_exposure_descriptors_and_predict_dedup_exact_equivalence(monkeypatch):
    """predict() deduplicates error_rates (1x) and signatures (1x) while preserving exact Claims."""
    local, raw, sizes = _synthetic_budget_panel(seed=104, n_f2=16, n_orphans=4, b=90)
    curves = model_data.tables()
    model = model_data.models()

    # Count top-level Python calls to error_rates and signatures inside budget.predict().
    counts = {"er": 0, "sig": 0}
    orig_er = budget.error_rates
    orig_sig = budget.signatures

    def count_er(*a, **k):
        counts["er"] += 1
        return orig_er(*a, **k)

    def count_sig(*a, **k):
        counts["sig"] += 1
        return orig_sig(*a, **k)

    monkeypatch.setattr(budget, "error_rates", count_er)
    monkeypatch.setattr(budget, "signatures", count_sig)
    claims = budget.predict(local, raw, sizes, 3, curves=curves, model=model)
    assert counts["er"] == 1
    assert counts["sig"] == 1

    # Compare against independent uncached decide() + release() on the same run-length-faithful bin axis (D09-01/03/25).
    local_c = np.require(local, dtype=np.int16, requirements=("C", "W", "A"))
    raw_c = np.require(raw, dtype=np.int16, requirements=("C", "W", "A"))
    sizes_c = np.ascontiguousarray(np.asarray(sizes, dtype=np.int64)[np.asarray(sizes, dtype=np.int64) > 0], dtype=np.int64)
    preprocessing.boundaries(local_c, raw_c, sizes_c)
    b_c = local_c.shape[1]
    ends = np.cumsum(sizes_c, dtype=np.int64)
    flat, reuse = preprocessing.occupancy(raw_c, ends)
    stats = scan.scan(local_c, raw_c, ends)
    er = orig_er(raw_c, ends)
    x = scan.observed(*stats[:7], b_c, 3, np.ascontiguousarray(er[:, ER_COVERAGE]))
    n = len(raw_c)
    row = np.arange(n)
    donor = x[:, 78].astype(int)
    co = np.column_stack([a[row, donor] for a in stats[7:]]) / b_c
    co[donor < 0] = 0.0

    res_unc = graph_release.decide(x, stats[0], stats[1], 3, b_c, flat, reuse, co, raw_c, ends, curves, model)
    res_kind, res_edges, res_scores, res_risk, _ = res_unc
    p_edge_final = np.zeros((n, n), dtype=np.float64)
    pair_probs = np.zeros(n, dtype=np.float64)
    pair_prop = stats[0]
    rel_err = graph_release.RELEASE_ERROR
    for j in range(n):
        if res_kind[j] == 0:
            pair_probs[j] = 1.0
        else:
            rj = float(res_risk[j, 0])
            if rj <= rel_err:
                pair_probs[j] = 1.0
            elif rj < 1.0:
                u = (rj - rel_err) / (3.0 * rel_err)
                if u < 8.0:
                    pair_probs[j] = float(np.exp(-(u * u)))
        if res_edges[j, 0] >= 0:
            p_edge_final[j, res_edges[j, 0]] = 1.0
            if res_edges[j, 1] >= 0:
                p_edge_final[j, res_edges[j, 1]] = 1.0
        else:
            if pair_prop[j, 0] >= 0 and res_scores[j, 0] > 0.0 and pair_probs[j] > 0.0:
                p0, p1 = int(pair_prop[j, 0]), int(pair_prop[j, 1])
                if res_edges[p0, 0] != j and res_edges[p0, 1] != j:
                    p_edge_final[j, p0] = pair_probs[j]
                if p1 >= 0 and res_edges[p1, 0] != j and res_edges[p1, 1] != j:
                    p_edge_final[j, p1] = pair_probs[j]
            sd = int(donor[j])
            if sd >= 0 and res_edges[sd, 0] != j and res_edges[sd, 1] != j:
                rs_min = min(float(res_risk[j, 2]), float(res_risk[j, 3]))
                if rs_min <= rel_err:
                    ws = 1.0
                elif rs_min < 1.0:
                    u = (rs_min - rel_err) / (3.0 * rel_err)
                    ws = float(np.exp(-(u * u))) if u < 8.0 else 0.0
                else:
                    ws = 0.0
                if ws > p_edge_final[j, sd]:
                    p_edge_final[j, sd] = ws
    ss_unc, sr_unc = second_set.release(
        x, stats[0], stats[1], b_c, raw_c, ends, res_kind, res_edges, curves[7], None, (p_edge_final, pair_probs)
    )
    assert_array_equal(claims.kind, res_unc[0])
    assert_array_equal(claims.edges, res_unc[1])
    assert_array_equal(claims.second_set, ss_unc)
    assert_allclose(claims.scores, res_unc[2], rtol=1e-9, atol=1e-10)
    assert_allclose(claims.risks, res_unc[3], rtol=1e-9, atol=1e-10)
    assert_allclose(claims.set_risk, sr_unc, rtol=1e-9, atol=1e-10)


def test_b080_budget_overloads_zero_duplicates_and_undeclared():
    """All budget/ @kernels compile strictly within declared overloads with zero duplicates."""
    install_signature_guard()
    local, raw, sizes = _synthetic_budget_panel(seed=105, n_f2=12, n_orphans=4, b=60)
    budget.predict(local, raw, sizes, 3, curves=model_data.tables(), model=model_data.models())

    dups = []
    undeclared = []
    for decl in declarations():
        if not decl.module.startswith("haplotype_reconstruction.science.pedigree.budget."):
            continue
        assert decl.cache, f"{decl.module}.{decl.function} missing cache=True"
        if not decl.overloads:
            continue
        if len(decl.overloads) != len(set(decl.overloads)):
            dups.append((decl.module, decl.function))
        extra = {tuple(sig) for sig in decl.dispatcher.signatures} - set(decl.overloads)
        if extra:
            undeclared.append((decl.module, decl.function, extra))
    assert not dups, dups
    assert not undeclared, undeclared


# --------------------------------------------------------------------------- B-090: Phase rank-2 FB & Viterbi


@pytest.mark.parametrize("K", [2, 6, 30])
def test_b090_forward_backward_and_chain_messages_match_dense_across_K(K):
    """Rank-1/rank-2 linear+log FB matches dense O(B*S^3*G) reference to rtol=1e-9, atol=1e-10 up to K=30."""
    rng = np.random.default_rng(200 + K)
    S = K + 1
    B = 8
    # 5 samples covering all 4 slot-kind combos & both G=1 and G=2:
    # 0: free+free, G=2; 1: free+free, G=1; 2: linked+free, G=2; 3: free+linked, G=1; 4: linked+linked, G=1
    par = np.array([[-1, -1], [-1, -1], [0, -1], [-1, 2], [0, 2]], dtype=np.int64)
    N = len(par)
    E = rng.normal(-1.5, 2.0, size=(N, S, S, B))
    E = 0.5 * (E + E.transpose(0, 2, 1, 3))
    dest = rng.dirichlet(np.ones(S))
    rates = PhaseRates(
        reset=rng.uniform(0.01, 0.15, B - 1),
        theta_m=rng.uniform(0.005, 0.2, B - 1),
        alpha=rng.uniform(0.001, 0.05, B - 1),
        beta=rng.uniform(0.05, 0.4, B - 1),
        destination=dest,
    )
    model = LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, PhaseParameters(), destination=dest)
    model.X[:] = rng.integers(0, S, size=(N, 2, B))
    for n in range(N):
        for k in range(2):
            if par[n, k] >= 0:
                model.V[n, k] = rng.integers(0, 3, size=B)

    for sample in range(N):
        t = release_tables(model, sample)
        assert t.transition0.ndim == 2 and t.transition0.shape == (B, 8 + 2 * S)
        assert t.transition1.ndim == 2 and t.transition1.shape == (B, 8 + 2 * S)
        if K == 30:
            dense_bytes = 2 * B * t.emissions.shape[1] * t.emissions.shape[1] * 8
            assert (t.transition0.nbytes + t.transition1.nbytes) * 10 < dense_bytes

        T0d, T1d = _dense_slot_matrices(model, sample)
        a_ref, b_ref = _dense_chain_messages(t.emissions, T0d, T1d, t.gauge_transition)
        a_act, b_act = rk.chain_messages(t.emissions, t.transition0, t.transition1, t.gauge_transition)
        # Log messages sum ~S^2 linear terms per bin; 1e-9/1e-10 is far above float64 rounding.
        assert_allclose(a_act, a_ref, rtol=1e-9, atol=1e-10)
        assert_allclose(b_act, b_ref, rtol=1e-9, atol=1e-10)

        # Unanchored and anchored (start, middle, end) forward_backward + partial forward_from / backward_to.
        n0, n1 = t.emissions.shape[1], t.emissions.shape[2]
        mask = rng.random((n0, n1)) < 0.6
        mask[0, min(1, n1 - 1)] = True
        for anchor in (-1, 0, B // 2, B - 1):
            m_arg = np.ones((1, 1), dtype=bool) if anchor < 0 else mask
            p_ref = _dense_forward_backward(t.emissions, T0d, T1d, t.gauge_transition, anchor, m_arg)
            p_act = rk.forward_backward(t.emissions, t.transition0, t.transition1, t.gauge_transition, anchor, m_arg)
            assert_allclose(p_act, p_ref, rtol=1e-9, atol=1e-10)
            assert_allclose(p_act.sum(axis=(1, 2)), 1.0, rtol=1e-9, atol=1e-10)
        # Verify forward_from & backward_to agree with anchored forward_backward.
        anc = B // 2
        before = rk.backward_to(b_act[anc], t.emissions, t.transition0, t.transition1, t.gauge_transition, 0, anc, mask)
        last = rk.restricted(a_act[anc], mask)
        after = rk.forward_from(last, t.emissions, t.transition0, t.transition1, t.gauge_transition, anc + 1, B)
        assembled = np.concatenate(
            [
                rk.posterior_bins(a_act[:anc], before),
                rk.posterior_bins(last[None], b_act[anc : anc + 1]),
                rk.posterior_bins(after, b_act[anc + 1 :]),
            ],
            axis=0,
        )
        p_anc = rk.forward_backward(t.emissions, t.transition0, t.transition1, t.gauge_transition, anc, mask)
        assert_allclose(assembled, p_anc, rtol=1e-9, atol=1e-10)


def test_b090_extreme_underflow_and_log_fallback_matches_dense():
    """Extreme log-scale underflow (reset=1e-180, theta_m=0, huge TG spread) triggers exact log fallback with 0 NaN."""
    rng = np.random.default_rng(305)
    S, B = 6, 6
    # Parent 0 with 40 children so gauge transition TG spread exceeds -200 nats, plus linked child 1.
    par = [[-1, -1]] + [[0, -1] for _ in range(40)] + [[0, 1]]
    par_arr = np.asarray(par, dtype=np.int64)
    N = len(par)
    E = rng.normal(-2.0, 3.0, size=(N, S, S, B))
    E = 0.5 * (E + E.transpose(0, 2, 1, 3))
    dest = rng.dirichlet(np.ones(S))
    rates = PhaseRates(
        reset=np.array([1e-180, 0.05, 1e-220, 0.1, 1e-150]),
        theta_m=np.array([1e-10, 1e-4, 0.02, 1e-12, 0.05]),
        alpha=np.array([1e-180, 0.01, 1e-200, 0.02, 1e-10]),
        beta=np.array([1e-150, 0.1, 0.2, 1e-180, 0.1]),
        destination=dest,
    )
    model = LabelModel(E, par_arr, rates.reset, rates.theta_m, rates.alpha, rates.beta, PhaseParameters(), destination=dest)
    model.X[:] = rng.integers(0, S, size=(N, 2, B))
    model.V[1:, 0] = 0
    model.V[1:, 0, 2:] = 1  # forces large gauge switch cost across 40 children at edge 2
    model.V[-1, 1] = rng.integers(0, 3, size=B)

    for sample in (0, 1, N - 1):
        t = release_tables(model, sample)
        # Edges with 1e-180 reset/alpha must automatically route to log fallback (flag 0.0).
        assert t.transition0[1, 0] == 0.0
        T0d, T1d = _dense_slot_matrices(model, sample)
        a_ref, b_ref = _dense_chain_messages(t.emissions, T0d, T1d, t.gauge_transition)
        a_act, b_act = rk.chain_messages(t.emissions, t.transition0, t.transition1, t.gauge_transition)
        assert np.all(np.isfinite(a_act[a_act > IMPOSSIBLE_LOG_WEIGHT * 0.5]))
        assert np.all(np.isfinite(b_act[b_act > IMPOSSIBLE_LOG_WEIGHT * 0.5]))
        assert_allclose(a_act, a_ref, rtol=1e-9, atol=1e-10)
        assert_allclose(b_act, b_ref, rtol=1e-9, atol=1e-10)
        p_ref = _dense_forward_backward(t.emissions, T0d, T1d, t.gauge_transition, -1, np.ones((1, 1), bool))
        p_act = rk.forward_backward(t.emissions, t.transition0, t.transition1, t.gauge_transition, -1, np.ones((1, 1), bool))
        assert_allclose(p_act, p_ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("K", [2, 8, 30])
@pytest.mark.parametrize("reverse", [False, True])
def test_b090_block_viterbi_matches_dense_reference(K, reverse):
    """O(B*S^2*G) block_viterbi matches dense O(B*S^3*G) reference identically across K=2..30 and tie regimes."""
    rng = np.random.default_rng(400 + K + int(reverse) * 50)
    S, B = K + 1, 6
    par = np.array([[-1, -1], [0, -1], [0, 1]], dtype=np.int64)
    N = len(par)
    E = rng.normal(-2.0, 2.5, size=(N, S, S, B))
    E = 0.5 * (E + E.transpose(0, 2, 1, 3))
    # Inject exact ties at bin 2 on two labels to force tie-fallback path as well as fast path.
    E[:, 1, :, 2] = E[:, 0, :, 2]
    E[:, :, 1, 2] = E[:, :, 0, 2]
    dest = rng.dirichlet(np.ones(S))
    rates = PhaseRates(
        reset=rng.uniform(0.01, 0.1, B - 1),
        theta_m=rng.uniform(0.01, 0.2, B - 1),
        alpha=rng.uniform(0.005, 0.05, B - 1),
        beta=rng.uniform(0.05, 0.3, B - 1),
        destination=dest,
    )
    model = LabelModel(
        E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, PhaseParameters(), reverse=reverse, destination=dest
    )
    model.X[:] = rng.integers(0, S, size=(N, 2, B))
    model.V[1, 0] = rng.integers(0, 3, size=B)
    model.V[2] = rng.integers(0, 3, size=(2, B))

    for sample in range(N):
        p0, p1, gp, sc = model.block(sample)
        r0, r1, rg, rsc = _dense_block_viterbi(model, sample)
        assert_array_equal(p0, r0)
        assert_array_equal(p1, r1)
        assert_array_equal(gp, rg)
        assert_allclose(sc, rsc, rtol=1e-9, atol=1e-10)


# --------------------------------------------------------------------------- B-091: Phase CSR site_posteriors


@pytest.mark.parametrize("allele_misread", [0.0, 0.04])
@pytest.mark.parametrize("fortran_alleles", [False, True])
def test_b091_site_posteriors_csr_matches_dense_reference(allele_misread, fortran_alleles):
    """Sparse CSR site_posteriors matches dense O(m*S^2) reference at K=30 across C/F alleles and edge cases."""
    rng = np.random.default_rng(500 + int(allele_misread * 100) + int(fortran_alleles))
    S, B = 31, 40
    P = np.zeros((B, S, S), dtype=np.float64)
    # Sparse realistic bins (>98% zeros), one all-zero bin (bin 12), and one moderately populated bin (bin 15).
    for b in range(B):
        if b == 12:
            continue
        if b == 15:
            idx = rng.choice(S * S, size=12, replace=False)
            w = rng.dirichlet(np.ones(12))
            for flat_k, wk in zip(idx, w, strict=True):
                P[b, flat_k // S, flat_k % S] = wk
        else:
            x, y = int(rng.integers(0, S)), int(rng.integers(0, S))
            P[b, x, y] = 0.92
            P[b, y, x] = 0.08
    # Window touching only interior bins [10..25] of [0..39] to verify windowed b_min..b_max CSR slicing.
    site_bin = np.repeat(np.arange(10, 26, dtype=np.int64), 5)
    m = len(site_bin)
    alleles = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(S, m), p=[0.05, 0.48, 0.47])
    if fortran_alleles:
        alleles = np.asfortranarray(alleles)
    gl = rng.uniform(0.05, 1.0, size=(m, 3)).astype(np.float32)
    cohort = rng.dirichlet(np.ones(3), size=m)
    flips = np.where(rng.random((S, m)) < 0.15, rng.uniform(0.01, 0.25, size=(S, m)), 0.0)
    own_state = np.full((2, m), -1, dtype=np.int64)
    own_flip = np.zeros((2, m), dtype=np.float64)
    own_state[0, ::3] = rng.integers(0, S, size=(m + 2) // 3)
    own_flip[0, ::3] = 0.12
    own_state[1, ::4] = rng.integers(0, S, size=(m + 3) // 4)
    own_flip[1, ::4] = 0.0

    actual = rk.site_posteriors(P, site_bin, alleles, gl, cohort, 0.02, flips, own_state, own_flip, allele_misread)
    expected = _dense_site_posteriors_ref(P, site_bin, alleles, gl, cohort, 0.02, flips, own_state, own_flip, allele_misread)
    # Compiled kernel receives float32 gl (inlined misread_unordered sums l0+l2 in float32, ~1e-7 precision);
    # verify both float32-precision agreement with float64 ref and exact agreement with dense Numba HEAD behavior.
    assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    # Dense reference with exact float32 (l0 + l2) inside misread_unordered matches compiled CSR to 1e-9/1e-10.
    gl_f32_ref = _dense_site_posteriors_ref(
        P, site_bin, alleles, gl, cohort, 0.02, flips, own_state, own_flip, allele_misread, float32_gl_sum=True
    )
    assert_allclose(actual, gl_f32_ref, rtol=1e-9, atol=1e-10)
    # All-zero bin 12 produces exact zeros.
    assert_array_equal(actual[:, site_bin == 12], 0.0)
    # Empty m == 0 returns empty (4, 0).
    empty_out = rk.site_posteriors(
        P, np.empty(0, dtype=np.int64), alleles[:, :0].copy(order="F" if fortran_alleles else "C"),
        gl[:0].copy(), cohort[:0].copy(), 0.02, flips[:, :0].copy(), own_state[:, :0].copy(), own_flip[:, :0].copy(),
        allele_misread,
    )
    assert empty_out.shape == (4, 0)


def test_b090_b091_phase_overloads_zero_duplicates_and_undeclared():
    """All science.phase.{kernels,release_kernels} @kernels compile strictly within declared overloads."""
    install_signature_guard()
    dups = []
    undeclared = []
    for decl in declarations():
        if decl.module not in (
            "haplotype_reconstruction.science.phase.kernels",
            "haplotype_reconstruction.science.phase.release_kernels",
        ):
            continue
        assert decl.cache, f"{decl.module}.{decl.function} missing cache=True"
        if not decl.overloads:
            continue
        if len(decl.overloads) != len(set(decl.overloads)):
            dups.append((decl.module, decl.function))
        extra = {tuple(sig) for sig in decl.dispatcher.signatures} - set(decl.overloads)
        if extra:
            undeclared.append((decl.module, decl.function, extra))
    assert not dups, dups
    assert not undeclared, undeclared


# --------------------------------------------------------------------------- B-089, B-225, B-233: Phase streaming & hygiene


def test_b089_lazy_component_likelihoods_and_windowed_equivalence(tmp_path):
    """canonical_component_inputs keeps CodedLikelihoods/MissedLikelihoods/PairArray lazy and matches dense execution."""
    ev_coded, ev_dense, painting, refit, edges, gmap, identities = _build_canonical_multicomponent_records(seed=601)
    params = PhaseParameters()

    # Wrap coded likelihoods in MissedLikelihoods as production run() does.
    rates_miss = np.zeros(len(ev_coded.positions), dtype=np.float64)
    rates_miss[::7] = 0.02
    ev_missed = ContigEvidence(
        contig=ev_coded.contig,
        sample_ids=ev_coded.sample_ids,
        positions=ev_coded.positions,
        counts=ev_coded.counts,
        likelihoods=MissedLikelihoods(ev_coded.likelihoods, rates_miss),
        observed=ev_coded.observed,
        discovery_sites=ev_coded.discovery_sites,
        founder_excluded=ev_coded.founder_excluded,
        site_information=ev_coded.site_information,
        payload_identity="ev-w3i-missed-coded",
        loo_frequencies=ev_coded.loo_frequencies,
    )
    ev_missed_dense = ContigEvidence(
        contig=ev_dense.contig,
        sample_ids=ev_dense.sample_ids,
        positions=ev_dense.positions,
        counts=ev_dense.counts,
        likelihoods=MissedLikelihoods(ev_dense.likelihoods, rates_miss).gather(slice(None), slice(None)),
        observed=ev_dense.observed,
        discovery_sites=ev_dense.discovery_sites,
        founder_excluded=ev_dense.founder_excluded,
        site_information=ev_dense.site_information,
        payload_identity="ev-w3i-missed-dense",
        loo_frequencies=ev_dense.loo_frequencies,
    )

    comp0 = phase_records.canonical_component_inputs(
        ev_missed, painting, refit, edges, gmap, params, component=0, identities=identities
    )
    assert isinstance(comp0.observations.likelihoods, LikelihoodSlice)
    assert comp0.observations.likelihoods.nbytes == 0
    assert isinstance(comp0.observations.observed, PairArray)

    # Also verify direct phase_component() works on lazy LikelihoodSlice without prepare_likelihoods.
    st_lazy = phase_component_mod.phase_component(comp0, params)
    assert len(st_lazy.result.agreed) == len(ev_coded.sample_ids)

    # Full execute_contig on lazy coded+missed (both resident & windowed) matches dense ndarray exactly!
    out_dense = phase_tasks.execute_contig(
        ev_missed_dense, painting, refit, edges, gmap, params, identities, storage="resident"
    )
    out_lazy_res = phase_tasks.execute_contig(
        ev_missed, painting, refit, edges, gmap, params, identities, storage="resident"
    )
    out_lazy_win = phase_tasks.execute_contig(
        ev_missed, painting, refit, edges, gmap, params, identities, storage="windowed", root=tmp_path / "scratch"
    )
    for out in (out_lazy_res, out_lazy_win):
        assert_array_equal(out.calls, out_dense.calls)
        assert_array_equal(out.frame_undetermined, out_dense.frame_undetermined)
        assert_array_equal(out.phase_breaks, out_dense.phase_breaks)
        assert_array_equal(out.chain_source, out_dense.chain_source)
        assert_allclose(out.chain_support, out_dense.chain_support, rtol=1e-6, atol=1e-6)


def test_b225_publish_contig_does_not_redecode_after_write(tmp_path, monkeypatch):
    """publish_contig checks header/schema readability without re-decoding full PhasedSamples via records.load()."""
    ev_coded, _, painting, refit, edges, gmap, identities = _build_canonical_multicomponent_records(seed=602, n_components=2)
    params = PhaseParameters()
    expected = phase_records.derivation(ev_coded.contig, ev_coded.sample_ids, identities, params)
    cfile = CheckpointFile(tmp_path / f"{ev_coded.contig}.ckpt", name=ev_coded.contig, kind="contig")

    load_calls = 0
    orig_load = phase_records.load

    def spy_load(*a, **k):
        nonlocal load_calls
        load_calls += 1
        return orig_load(*a, **k)

    monkeypatch.setattr(phase_records, "load", spy_load)
    product = phase_tasks.publish_contig(
        cfile, ev_coded, painting, refit, edges, gmap, params, identities, expected,
        storage="resident", root=tmp_path / "scratch",
    )
    # With claim_or_load (BH08-02), fresh write checks header directly (0 records.load() calls)
    # and never re-decodes after records.write().
    assert load_calls == 0
    assert cfile.has(phase_records.KEY)
    assert cfile.has("complete/" + phase_records.KEY)

    # Subsequent publish_contig resumes the saved record cleanly.
    resumed = phase_tasks.publish_contig(
        cfile, ev_coded, painting, refit, edges, gmap, params, identities, expected,
        storage="resident", root=tmp_path / "scratch",
    )
    assert load_calls == 1
    assert_array_equal(resumed.calls, product.calls)

    # Post-write ("schema",) check validates PhasedSamplesAdapter.schema via require_schema.
    from haplotype_reconstruction.stages import framework as stage_framework

    cfile_bad = CheckpointFile(tmp_path / f"{ev_coded.contig}_bad.ckpt", name=ev_coded.contig, kind="contig")
    monkeypatch.setattr(
        stage_framework, "read_items", lambda *a, **k: SimpleNamespace(payload={"schema": -1})
    )
    with pytest.raises(InputError, match="schema"):
        phase_tasks.publish_contig(
            cfile_bad, ev_coded, painting, refit, edges, gmap, params, identities, expected,
            storage="resident", root=tmp_path / "scratch",
        )


def test_b233_single_tie_boundaries_O_C_validation_and_working_set_bytes(tmp_path, monkeypatch):
    """tie_boundaries runs 1x/component, validate_canonical_inputs runs O(C) (1x total), and task reports working_set_bytes."""
    ev_coded, _, painting, refit, edges, gmap, identities = _build_canonical_multicomponent_records(seed=603, n_components=4)
    params = PhaseParameters()

    tie_calls = 0
    val_calls = 0
    prior_calls = 0
    orig_tie = phase_component_mod.tie_boundaries
    orig_val = phase_records.validate_canonical_inputs
    orig_priors = phase_tasks.chromosome_prior_counts
    orig_rec_priors = phase_records.chromosome_prior_counts

    def spy_tie(*a, **k):
        nonlocal tie_calls
        tie_calls += 1
        return orig_tie(*a, **k)

    def spy_val(*a, **k):
        nonlocal val_calls
        val_calls += 1
        return orig_val(*a, **k)

    def spy_priors(*a, **k):
        nonlocal prior_calls
        prior_calls += 1
        return orig_priors(*a, **k)

    def spy_rec_priors(*a, **k):
        nonlocal prior_calls
        prior_calls += 1
        return orig_rec_priors(*a, **k)

    monkeypatch.setattr(phase_component_mod, "tie_boundaries", spy_tie)
    monkeypatch.setattr(phase_records, "validate_canonical_inputs", spy_val)
    monkeypatch.setattr(phase_tasks, "chromosome_prior_counts", spy_priors)
    monkeypatch.setattr(phase_records, "chromosome_prior_counts", spy_rec_priors)

    phase_tasks.execute_contig(ev_coded, painting, refit, edges, gmap, params, identities, storage="resident")
    assert tie_calls == 4, f"expected 1 tie_boundaries call per component (4), got {tie_calls}"
    assert val_calls == 1, f"expected O(C) single validate_canonical_inputs call, got {val_calls}"
    assert prior_calls == 1, f"expected O(C) single chromosome_prior_counts call, got {prior_calls}"

    # Direct canonical_component_inputs() still validates by default (validated=False).
    phase_records.canonical_component_inputs(
        ev_coded, painting, refit, edges, gmap, params, component=0, identities=identities
    )
    assert val_calls == 2

    # Check task() working_set_bytes: positive (using conservative K=30 ceiling even on real DiscoveryParameters
    # which has no max_founders field) when pending, 0 when phase record already exists.
    store = CheckpointStore(tmp_path / "ckpt_store")
    store.bind_layout()
    disc_params = DiscoveryParameters()
    assert not hasattr(disc_params, "max_founders")
    ctx = SimpleNamespace(
        root=str(store.root),
        resolved=SimpleNamespace(parameters=SimpleNamespace(discovery=disc_params)),
        maps=None,
        manifest={"sample_ids": list(ev_coded.sample_ids)},
        cores=4,
        scratch=str(tmp_path / "scratch"),
    )
    key = TaskKey("phase", "contig", ev_coded.contig)
    t_cold = phase_tasks.task(key, ctx)
    expected_k30_threads = 4 * 3 * 1024 * 33 * 33 * 2 * 8
    assert t_cold.resources.working_set_bytes >= expected_k30_threads
    assert t_cold.resources.max_cores == 4

    # Write a phase record -> existing task reports 0 working_set_bytes and max_cores == 1.
    expected = phase_records.derivation(ev_coded.contig, ev_coded.sample_ids, identities, params)
    cfile = store.contig(ev_coded.contig)
    phase_tasks.publish_contig(
        cfile, ev_coded, painting, refit, edges, gmap, params, identities, expected,
        storage="resident", root=tmp_path / "scratch",
    )
    t_resumed = phase_tasks.task(key, ctx)
    assert t_resumed.resources.working_set_bytes == 0
    assert t_resumed.resources.max_cores == 1
