"""AJ37: the count rule's unified founder gate.

The founder-novelty statistic: per sample, its maximum-path diplotype pi+_s under the larger panel X+ (refinement's
recurrence, checkpointed every CHECKPOINT_STEP informative sites for bounded O(L) memory at K = 30); at every site f
where carriers copy the tested row r with partner p, the hemizygous-deletion / allelic-dropout null emission
e_null(s, f, x) = max(e_s(x, p), e_s(r, p)) on HOM-over-HET sites (p != r, r_f == p_f != x_f, all called) and
e_s(x, x if p == r else p) otherwise; ONE shared row-level copying-model mosaic z fitted by 1-D Viterbi on the
per-carrier mean emissions E_null[x, f] / N_f with assembly's own genetic-map switch cost c(rho_f, K_a); residual
non-dropout sequence evidence G_free = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]]; and the shared mosaic's own
genetic-map switch cost sw1 = sum_{switches j of z} c(rho_j, K_a). Against an unrefitted subset (joins and the
refinement self-gate), r is a founder iff G_free > C_K. Against a refit smaller panel Y in refinement, signed
residuals are summed across absent rows and mean(sw1) (or intermediate L1 preservation) applies only on re-linked refits
(len(absent) >= 2) whose larger panel passes bound_skips.

Plumbing: every count decision asks the gate with its kind, the larger panel's rows, its extra row, its path-code
threshold and (refinement) the refit smaller panel; join_birth evaluates only the focal row in one pi+ pass;
JoinFounderGate serializes concurrent access and refreshes claim(); the deletion bound asks with its own threshold
(include_start=False); join snapshots exclude CountStep.admits; join FounderGate evaluates only task.samples;
publish_refinement_index and refine share identical component derivations.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import (
    CHECKPOINT_STEP,
    DECISIONS,
    FounderGate,
    founder_gate,
    mosaic_evidence,
    mosaic_evidence_components,
    working_bytes,
)
from haplotype_reconstruction.science.assembly.join import search as join_search
from haplotype_reconstruction.science.assembly.join.count_step import JoinFounderGate, PendingDecision
from haplotype_reconstruction.science.assembly.refinement.count import _absent_rows, _gate_admits
from haplotype_reconstruction.science.shared.emissions import CENTRED_FLOOR

pytestmark = pytest.mark.method_unit("aj37")

# Sums of hundreds to thousands of logs: 1e-9 relative / 1e-9 absolute is far above last-bit drift and far below the
# nats that separate hypotheses in every decision fixture below.
RTOL = 1e-9
ATOL = 1e-9
CERTAIN = 0.98
MAP = ChromosomeGeneticMap("synthetic", default_rate_cm_per_mb=1.0)
FLOOR = 1e-15


def posterior(calls, certain=CERTAIN):
    """Local selection's P(ALT) of a called row: certain for ALT, 1 - certain for REF."""
    return np.where(np.asarray(calls) > 0, certain, 1.0 - certain).astype(np.float64)


def block_panel(alt, block=0, site_start=0, spacing=1000, inference=None):
    """A prepared panel whose rows have posteriors ``alt`` float[R, sites] (calls their rounding unless
    ``inference`` is given), sites ``spacing`` bp apart (1 cM/Mb: 1e-8 Morgans per bp)."""
    alt = np.asarray(alt, np.float64)
    sites = alt.shape[1]
    calls = (alt > 0.5).astype(np.int8) if inference is None else np.asarray(inference, np.int8)
    positions = np.arange(sites, dtype=np.int64) * spacing + 100_000 + block * sites * spacing
    return PreparedPanel(block, site_start, positions, np.ones(sites, bool), calls, calls, alt, np.ones(alt.shape))


# ---------------------------------------------------------------- the unified M1 statistic


def genotype_evidence(haplotypes, labels, depth, rng, error=0.01, dropout_sites=None, dropout_founder=None):
    """Centred-scale likelihoods (S, L, 3) of read counts: per sample and site Poisson(depth) reads of its two
    homologues (rows labels[s] of ``haplotypes``), each read showing the wrong allele with probability ``error``.
    When ``dropout_sites`` and ``dropout_founder`` are given, carriers of ``dropout_founder`` lose reads from that
    homologue on ``dropout_sites`` (simulating hemizygous deletion / allelic dropout)."""
    labels = np.asarray(labels)
    a0 = haplotypes[labels[:, 0]].copy()
    a1 = haplotypes[labels[:, 1]].copy()
    if dropout_sites is not None and dropout_founder is not None:
        mask = np.asarray(dropout_sites, dtype=bool)
        for s in range(len(labels)):
            if labels[s, 0] == dropout_founder and labels[s, 1] != dropout_founder:
                a0[s, mask] = a1[s, mask]
            elif labels[s, 1] == dropout_founder and labels[s, 0] != dropout_founder:
                a1[s, mask] = a0[s, mask]
    dosage = a0 + a1
    reads = rng.poisson(depth, dosage.shape)
    fraction = np.where(dosage == 0, error, np.where(dosage == 2, 1.0 - error, 0.5))
    alt = rng.binomial(reads, fraction)
    levels = np.array([error, 0.5, 1.0 - error])
    likelihood = (levels[None, None, :] ** alt[..., None]) * ((1.0 - levels[None, None, :]) ** (reads - alt)[..., None])
    likelihood = 3.0 * likelihood / likelihood.sum(axis=2, keepdims=True)
    return likelihood.astype(np.float32)


def carrier_fixture(extra_kind, depth, seed=71, founders=5, sites=600, samples=60, carriers=20):
    """A one-block span: ``founders`` random haplotypes plus an extra row:
    - "founder": an unrelated founder carried on one homologue by the first ``carriers`` samples;
    - "recombinant": a 1-crossover recombinant of rows 0 and 1;
    - "multi_recombinant": a 3-crossover mosaic of rows 0, 1, 2, 0;
    - "deletion_shadow": a copy of row 0 flipped to the partner's homozygous allele on 40 hemizygous-deletion sites.
    Returns (gate, rows)."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 2, size=(founders, sites)).astype(np.int8)
    dropout_mask = None
    dropout_founder = None
    if extra_kind == "founder":
        extra = rng.integers(0, 2, size=sites).astype(np.int8)
    elif extra_kind == "recombinant":
        extra = np.concatenate([base[0, : sites // 2], base[1, sites // 2 :]]).astype(np.int8)
    elif extra_kind == "multi_recombinant":
        q = sites // 4
        extra = np.concatenate([base[0, :q], base[1, q : 2 * q], base[2, 2 * q : 3 * q], base[0, 3 * q :]]).astype(
            np.int8
        )
    elif extra_kind == "deletion_shadow":
        # Hemizygous deletion on founder 0 across 40 sites: carriers (0, p) emit (p, p) reads; extra shadow row
        # copies founder 0 everywhere except matching partner 1 (the opposite allele of founder 0) at those 40 sites.
        extra = base[0].copy()
        diff01 = np.flatnonzero(base[0] != base[1])
        chosen = diff01[:40]
        extra[chosen] = base[1, chosen]
        dropout_mask = np.zeros(sites, dtype=bool)
        dropout_mask[chosen] = True
        dropout_founder = 0
    else:
        raise ValueError(extra_kind)

    haplotypes = np.vstack([base, extra])
    labels = rng.integers(0, founders, size=(samples, 2))
    if extra_kind == "deletion_shadow":
        # True biology has only the ``founders`` base founders: first ``carriers`` samples are (0, 1) heterozygotes
        # experiencing hemizygous deletion on founder 0 at ``dropout_mask``.
        labels[:carriers, 0] = 0
        labels[:carriers, 1] = 1
        evidence = genotype_evidence(
            base, labels, depth, rng, dropout_sites=dropout_mask, dropout_founder=dropout_founder
        )
    else:
        labels[:carriers, 0] = founders
        evidence = genotype_evidence(haplotypes, labels, depth, rng)
    gate = FounderGate([block_panel(posterior(haplotypes), spacing=2000)], MAP, evidence)
    return gate, np.arange(founders + 1)[:, None]


def reference_mosaic_evidence(evidence, kept, partial, hazards, coded, tested, alternative, exclude):
    """Plain uncheckpointed pure-Python implementation of the v4.52.0 FB M1 mosaic_evidence (D06-02/03/05)."""
    from haplotype_reconstruction.science.assembly.count_rule.founder_gate import (
        _FB_1D_BETA,
        _FB_N0,
        _FB_SW_TAU,
        _FB_SW_TIE_EPS,
    )
    from haplotype_reconstruction.science.assembly.parameters import SEQUENCE_MISMATCH_RATE

    def robust(value):
        return CENTRED_FLOOR if not value > 0.0 else max(math.log(value), CENTRED_FLOOR)

    def code(x, y):
        if x >= 0 and y >= 0:
            return x + y
        if x >= 0 or y >= 0:
            return 3 + (x if x >= 0 else y)
        return 6 if x == y else 5

    rows, length = coded.shape
    alt_rows = alternative.shape[0]
    gammas = []
    sample_sites = []
    sample_em = []
    for s in range(evidence.shape[0]):
        sites, emissions, rhos, mass, seen = [], [], [], 0.0, False
        for f in range(length):
            if seen:
                mass += hazards[f]
            if not kept[f]:
                continue
            p0, p1, p2 = (float(v) for v in evidence[s, f])
            if not p0 + p1 + p2 > 0.0 or evidence[s, f, 0] == evidence[s, f, 1] == evidence[s, f, 2]:
                continue
            e = [robust(p0), robust(p1), robust(p2), 0.0, 0.0, 0.0, 0.0]
            if partial[f]:
                e[3:] = [
                    robust(0.5 * (p0 + p1)),
                    robust(0.5 * (p1 + p2)),
                    robust(0.25 * p0 + 0.5 * p1 + 0.25 * p2),
                    robust(0.5 * (p0 + p2)),
                ]
            if seen:
                rho = max(-math.expm1(-mass) if mass > 0.0 else 0.0, FLOOR)
                rhos.append(min(1.0, rho))
            else:
                rhos.append(0.0)
                seen = True
            mass = 0.0
            sites.append(f)
            emissions.append(e)
        if not sites:
            gammas.append([])
            sample_sites.append([])
            sample_em.append([])
            continue
        m_sites = len(sites)
        em_mats = []
        for j, f in enumerate(sites):
            e = emissions[j]
            n_cls = 7 if partial[f] else 3
            e_max = max(e[:n_cls])
            e_lin = [math.exp(e[c] - e_max) if c < n_cls else 0.0 for c in range(7)]
            mat = np.empty((rows, rows), dtype=np.float64)
            for a in range(rows):
                for b in range(rows):
                    mat[a, b] = e_lin[code(int(coded[a, f]), int(coded[b, f]))]
            em_mats.append(mat)
        # Forward over full ordered-pair K x K state space (exact, uncheckpointed).
        alphas = []
        a_cur = em_mats[0].copy()
        tot = float(a_cur.sum())
        a_cur = (a_cur / tot) if tot > 1e-300 else np.full((rows, rows), 1.0 / (rows * rows))
        alphas.append(a_cur)
        for j in range(1, m_sites):
            rho = rhos[j]
            stay, jump = 1.0 - rho, rho / float(rows)
            row_sum = a_cur.sum(axis=1)
            tot_a = float(row_sum.sum())
            pred = (
                (stay * stay) * a_cur
                + (stay * jump) * (row_sum[:, None] + row_sum[None, :])
                + (jump * jump) * tot_a
            )
            a_cur = pred * em_mats[j]
            tot = float(a_cur.sum())
            a_cur = (a_cur / tot) if tot > 1e-300 else np.full((rows, rows), 1.0 / (rows * rows))
            alphas.append(a_cur)
        # Backward over full ordered-pair K x K state space.
        betas = [None] * m_sites
        b_cur = np.full((rows, rows), 1.0 / (rows * rows), dtype=np.float64)
        betas[m_sites - 1] = b_cur
        for j in range(m_sites - 1, 0, -1):
            rho = rhos[j]
            stay, jump = 1.0 - rho, rho / float(rows)
            be = b_cur * em_mats[j]
            row_sum = be.sum(axis=1)
            tot_b = float(row_sum.sum())
            b_cur = (
                (stay * stay) * be
                + (stay * jump) * (row_sum[:, None] + row_sum[None, :])
                + (jump * jump) * tot_b
            )
            tot = float(b_cur.sum())
            b_cur = (b_cur / tot) if tot > 1e-300 else np.full((rows, rows), 1.0 / (rows * rows))
            betas[j - 1] = b_cur
        post = []
        for j in range(m_sites):
            g = alphas[j] * betas[j]
            tot = float(g.sum())
            post.append((g / tot) if tot > 1e-300 else np.zeros((rows, rows), dtype=np.float64))
        gammas.append(post)
        sample_sites.append(sites)
        sample_em.append(emissions)

    mis_pen = math.log((1.0 - SEQUENCE_MISMATCH_RATE) / SEQUENCE_MISMATCH_RATE)
    unk_pen = math.log(2.0 * (1.0 - SEQUENCE_MISMATCH_RATE))
    kept_sites = [f for f in range(length) if bool(kept[f])]

    def run_1d_fb(row, others, e_r, e_null, n_f, kept_step_c, mode_seq):
        n_seq = len(kept_sites)
        ka = len(others)
        if n_seq == 0 or ka <= 0:
            return 0.0, 0.0
        cum_left = []
        tot_n = 0.0
        for f in kept_sites:
            tot_n += n_f[f]
            cum_left.append(tot_n)
        if tot_n <= 0.0:
            return 0.0, 0.0

        def site_em(idx):
            f = kept_sites[idx]
            nf = n_f[f]
            er = e_r[f]
            ra = int(coded[row, f])
            vals = []
            for x in others:
                xa = int(alternative[x, f])
                if mode_seq:
                    ll = 0.0 if xa == ra else (-unk_pen if (ra < 0 or xa < 0) else -mis_pen)
                else:
                    ll = ((e_null[x][f] - er) / (nf + _FB_N0)) if nf > 0.0 else 0.0
                vals.append(_FB_1D_BETA * ll)
            mx = max(vals)
            return [math.exp(v - mx) for v in vals]

        em_list = [site_em(idx) for idx in range(n_seq)]
        inv_ka = 1.0 / float(ka)
        alphas = []
        a = list(em_list[0])
        tot = sum(a)
        a = [v / tot for v in a] if tot > 1e-300 else [inv_ka] * ka
        alphas.append(a)
        for idx in range(1, n_seq):
            sc = _FB_1D_BETA * kept_step_c[idx]
            q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
            stay = 1.0 - q
            a = [(stay * a[i] + q) * em_list[idx][i] for i in range(ka)]
            tot = sum(a)
            a = [v / tot for v in a] if tot > 1e-300 else [inv_ka] * ka
            alphas.append(a)
        betas = [None] * n_seq
        b = [inv_ka] * ka
        betas[n_seq - 1] = list(b)
        total_g = 0.0
        total_sw = 0.0
        for idx in range(n_seq - 1, -1, -1):
            f = kept_sites[idx]
            nf = n_f[f]
            p_raw = [alphas[idx][i] * b[i] for i in range(ka)]
            tot_p = sum(p_raw)
            if tot_p > 1e-300 and nf > 0.0:
                for i, x in enumerate(others):
                    eta = p_raw[i] / tot_p
                    if eta > 0.0:
                        total_g += eta * (e_r[f] - e_null[x][f])
            if idx > 0:
                be = [b[i] * em_list[idx][i] for i in range(ka)]
                sum_be = sum(be)
                sc = _FB_1D_BETA * kept_step_c[idx]
                q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
                stay = 1.0 - q
                ab_diag = sum(alphas[idx - 1][i] * be[i] for i in range(ka))
                denom = stay * ab_diag + q * sum_be
                if denom > 1e-300 and q > 0.0:
                    p_sw = (q * (sum_be - ab_diag)) / denom
                    if p_sw > 0.0:
                        nl = cum_left[idx - 1]
                        nr = tot_n - nl
                        cov_w = (-math.expm1(-nl)) * (-math.expm1(-nr))
                        total_sw += cov_w * p_sw * kept_step_c[idx]
                b = [stay * be[i] + q * sum_be for i in range(ka)]
                tot_b = sum(b)
                b = [v / tot_b for v in b] if tot_b > 1e-300 else [inv_ka] * ka
                betas[idx - 1] = list(b)
        return total_g, total_sw

    out = []
    for row in tested:
        row = int(row)
        others = [x for x in range(alt_rows) if not (exclude and x == row)]
        ka = len(others)
        if ka <= 0:
            out.append((math.inf, 0.0))
            continue
        e_r = [0.0] * length
        hom_er = [[0.0] * length for _ in range(alt_rows)]
        hom_ex = [[0.0] * length for _ in range(alt_rows)]
        nonhom_ex = [[0.0] * length for _ in range(alt_rows)]
        n_f = [0.0] * length
        for s in range(evidence.shape[0]):
            for j, f in enumerate(sample_sites[s]):
                gmat = gammas[s][j]
                ra = int(coded[row, f])
                for partner in range(rows):
                    double = partner == row
                    g_w = float(gmat[row, row]) if double else float(gmat[row, partner] + gmat[partner, row])
                    if g_w == 0.0:
                        continue
                    pa = int(coded[partner, f])
                    er = sample_em[s][j][code(ra, pa)]
                    e_r[f] += g_w * er
                    n_f[f] += g_w
                    for x in others:
                        xa = int(alternative[x, f])
                        ex = sample_em[s][j][code(xa, xa if double else pa)]
                        if (not double) and ra >= 0 and xa >= 0 and pa >= 0 and ra == pa and xa != pa:
                            hom_er[x][f] += g_w * er
                            hom_ex[x][f] += g_w * ex
                        else:
                            nonhom_ex[x][f] += g_w * ex
        e_null = [[nonhom_ex[x][f] + max(hom_er[x][f], hom_ex[x][f]) for f in range(length)] for x in range(alt_rows)]
        kept_step_c = [0.0] * len(kept_sites)
        for idx in range(1, len(kept_sites)):
            f_prev, f = kept_sites[idx - 1], kept_sites[idx]
            mass = sum(hazards[k] for k in range(f_prev + 1, f + 1))
            rho = max(-math.expm1(-mass) if mass > 0.0 else 0.0, FLOOR)
            kept_step_c[idx] = 0.0 if rho >= 1.0 else (math.log1p(-rho * (1.0 - 1.0 / ka)) - math.log(rho) + math.log(ka))
        gd, swd = run_1d_fb(row, others, e_r, e_null, n_f, kept_step_c, False)
        gs, sws = run_1d_fb(row, others, e_r, e_null, n_f, kept_step_c, True)
        g_val = gd if gd <= gs else gs
        diff = ((gd - gs) + _FB_SW_TIE_EPS * (swd - sws)) / _FB_SW_TAU
        w_seq = 1.0 if diff > 40.0 else (0.0 if diff < -40.0 else 1.0 / (1.0 + math.exp(-diff)))
        sw_val = (1.0 - w_seq) * swd + w_seq * sws
        out.append((g_val, sw_val))
    g_arr = np.asarray([pair[0] for pair in out], dtype=np.float64)
    sw_arr = np.asarray([pair[1] for pair in out], dtype=np.float64)
    return g_arr, sw_arr


@pytest.mark.parametrize("exclude", [True, False])
def test_mosaic_evidence_matches_reference(exclude):
    """The checkpointed kernel agrees with the plain uncheckpointed reference on small spans with uncalled cells
    (pair codes 3-6 at partial sites), kept-mask gaps, uninformative samples/sites, both exclude modes, and both
    residual evidence G_free and mosaic switch cost sw1."""
    for seed in range(4):
        rng = np.random.default_rng(100 + seed)
        rows, length, samples = int(rng.integers(3, 6)), int(rng.integers(20, 40)), 6
        coded = rng.integers(0, 2, size=(rows, length)).astype(np.int16)
        uncalled = rng.random((rows, length)) < 0.1
        for r in range(rows):
            coded[r, uncalled[r]] = -2 - r
        kept = (rng.random(length) < 0.9) & (~uncalled).any(axis=0)
        partial = kept & uncalled.any(axis=0)
        hazards = rng.exponential(2e-3, length)
        hazards[0] = 0.0
        evidence = rng.random((samples, length, 3)).astype(np.float32)
        evidence[rng.random((samples, length)) < 0.1] = 1.0
        alternative = coded if exclude else rng.integers(0, 2, size=(rows - 1, length)).astype(np.int16)
        tested = np.arange(rows, dtype=np.int64) if exclude else np.array([1], np.int64)
        found_g, found_sw = mosaic_evidence_components(
            evidence,
            np.arange(length, dtype=np.int64),
            kept,
            partial,
            hazards,
            coded,
            tested,
            alternative,
            exclude,
            FLOOR,
            4,
        )
        expected_g, expected_sw = reference_mosaic_evidence(
            evidence, kept, partial, hazards, coded, tested, alternative, exclude
        )
        assert_allclose(found_g, expected_g, rtol=RTOL, atol=ATOL)
        assert_allclose(found_sw, expected_sw, rtol=RTOL, atol=ATOL)
        assert_allclose(
            mosaic_evidence(
                evidence,
                np.arange(length, dtype=np.int64),
                kept,
                partial,
                hazards,
                coded,
                tested,
                alternative,
                exclude,
                FLOOR,
                4,
            ),
            expected_g,
            rtol=RTOL,
            atol=ATOL,
        )


@pytest.mark.parametrize("length", [1, 2, CHECKPOINT_STEP - 1, CHECKPOINT_STEP, CHECKPOINT_STEP + 1, 2 * CHECKPOINT_STEP + 1])
def test_checkpointed_boundaries_and_worker_counts_agree(length):
    """Checkpointed traceback boundaries and dynamic sample-batch sizing are invariant across worker counts for both
    G_free and sw1, in both multi-row (ts > 1, exclude=True) and single-row (ts == 1, exclude=False) paths."""
    rng = np.random.default_rng(200 + length)
    rows, samples = 4, 24
    coded = rng.integers(0, 2, size=(rows, length)).astype(np.int16)
    alt = rng.integers(0, 2, size=(rows - 1, length)).astype(np.int16)
    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 1e-4, dtype=np.float64)
    hazards[0] = 0.0
    evidence = rng.random((samples, length, 3)).astype(np.float32)
    cols = np.arange(length, dtype=np.int64)
    tested_all = np.arange(rows, dtype=np.int64)
    tested_one = np.array([1], dtype=np.int64)
    one_g, one_sw = mosaic_evidence_components(evidence, cols, kept, partial, hazards, coded, tested_all, coded, True, FLOOR, 1)
    s1_g, s1_sw = mosaic_evidence_components(evidence, cols, kept, partial, hazards, coded, tested_one, alt, False, FLOOR, 1)
    for workers in (4, 8, 32, 76):
        got_g, got_sw = mosaic_evidence_components(
            evidence, cols, kept, partial, hazards, coded, tested_all, coded, True, FLOOR, workers
        )
        assert_allclose(got_g, one_g, rtol=RTOL, atol=ATOL)
        assert_allclose(got_sw, one_sw, rtol=RTOL, atol=ATOL)
        sg, ssw = mosaic_evidence_components(
            evidence, cols, kept, partial, hazards, coded, tested_one, alt, False, FLOOR, workers
        )
        assert_allclose(sg, s1_g, rtol=RTOL, atol=ATOL)
        assert_allclose(ssw, s1_sw, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("depth", [2.0, 8.0])
def test_recombinants_and_deletion_shadows_are_rejected_and_founders_grow_with_depth(depth):
    """1-crossover and 3-crossover recombinants give G <= 0 (or well below C_K), hemizygous-deletion shadows give
    G <= 0 under H0_dropout, while a genuine biological founder gives G >> 1000 growing with depth."""
    for kind in ("recombinant", "multi_recombinant", "deletion_shadow"):
        gate, rows = carrier_fixture(kind, depth)
        assert gate.carrier_evidence(rows, 5) <= 1.0
        assert not gate.admits(rows, 5, "join_birth", 10.0)
    founder, rows = carrier_fixture("founder", depth)
    assert founder.carrier_evidence(rows, 5) > 1000.0
    assert founder.admits(rows, 5, "join_birth", 100.0)


def test_carrier_evidence_grows_with_depth():
    low, rows = carrier_fixture("founder", 2.0)
    high, _ = carrier_fixture("founder", 8.0)
    assert high.carrier_evidence(rows, 5) > 2.0 * low.carrier_evidence(rows, 5)


def test_mosaic_evidence_is_ref_alt_symmetric():
    """Swapping REF and ALT (calls a -> 1 - a, likelihoods p0 <-> p2) leaves G unchanged for every row."""
    gate, rows = carrier_fixture("founder", 4.0)
    panel = gate.panels[0]
    swapped = FounderGate(
        [
            dataclasses.replace(
                panel,
                released=1 - panel.released,
                inference=1 - panel.inference,
                alt_probability=1.0 - panel.alt_probability,
            )
        ],
        MAP,
        np.ascontiguousarray(gate.evidence[:, :, ::-1]),
    )
    assert_allclose(swapped.panel_evidence(rows), gate.panel_evidence(rows), rtol=RTOL, atol=ATOL)


def test_the_panel_alternative_is_the_other_rows():
    """G against no explicit alternative equals G against the panel without the tested row."""
    gate, rows = carrier_fixture("founder", 4.0)
    for r in range(len(rows)):
        assert_allclose(
            gate.carrier_evidence(rows, r, np.delete(rows, r, axis=0)),
            gate.carrier_evidence(rows, r),
            rtol=RTOL,
            atol=ATOL,
        )
    assert_allclose(
        gate.carrier_evidence(rows, 5, np.zeros((0, 1), np.int64)),
        gate.carrier_evidence(rows, 5),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------- the rule & plumbing


def test_the_rule_opens_strictly_above_the_threshold():
    gate, rows = carrier_fixture("founder", 4.0)
    value = gate.carrier_evidence(rows, 5)
    for decision in DECISIONS:
        assert gate.admits(rows, 5, decision, value * (1.0 - 1e-6))
        assert not gate.admits(rows, 5, decision, value)
        assert gate.admits(rows, 5, decision, None)
    with pytest.raises(ValueError):
        gate.admits(rows, 5, "somewhere", 1.0)


def test_the_refinement_gate_tests_all_rows_absent_from_refit():
    """Against a refit smaller panel, _gate_admits tests every row of larger absent from the refit (even when the
    reported death-class member is itself absent), prefetches missing absent rows into the cache with matching values,
    and admits immediately without evaluating evidence when threshold is None."""
    gate, rows = carrier_fixture("founder", 4.0)
    founder, threshold = 5, 1.0
    minus_founder = np.delete(rows, founder, axis=0)
    assert _gate_admits(gate, rows, founder, threshold, minus_founder) == (
        gate.admits(rows, founder, "refinement", threshold, minus_founder),
        (founder,),
    )
    # Refit drops row 0 and the reported founder (re-linking row 1 twice): BOTH absent rows (0, 5) are tested.
    relinked = np.vstack([np.delete(rows, [0, founder], axis=0), rows[1:2]])
    fresh_gate, _ = carrier_fixture("founder", 4.0)
    assert _gate_admits(fresh_gate, rows, founder, None, relinked) == (True, (0, founder))
    assert not fresh_gate._row_evidence  # threshold is None skips evaluation
    admitted, tested = _gate_admits(gate, rows, founder, threshold, relinked)
    assert tested == (0, founder)
    assert admitted is True
    # prefetch populates the cache with values matching direct per-row evaluation.
    fresh_gate.prefetch(rows, (0, founder), relinked)
    for r in (0, founder):
        assert_allclose(
            fresh_gate.carrier_evidence(rows, r, relinked),
            gate.carrier_evidence(rows, r, relinked),
            rtol=RTOL,
            atol=ATOL,
        )
    # Refit keeps the reported founder and drops row 0: tests (0,).
    keeps_founder = np.delete(rows, 0, axis=0)
    # Identical row in alternative: residual <= 0 up to smooth 1-D FB tail (~1e-45 nats, AGENTS.md §2.6).
    assert gate.carrier_evidence(rows, founder, keeps_founder) <= 1e-10
    admitted, tested = _gate_admits(gate, rows, founder, threshold, keeps_founder)
    assert tested == (0,)
    assert admitted == gate.admits(rows, 0, "refinement", threshold, keeps_founder)
    # Without a refit panel, tests the reported founder alone.
    assert _gate_admits(gate, rows, founder, threshold, None) == (
        gate.admits(rows, founder, "refinement", threshold),
        (founder,),
    )


def test_absent_rows_match_each_smaller_row_once():
    larger = np.array([[1, 2], [1, 2], [3, 4], [5, 6]])
    assert _absent_rows(larger, np.array([[1, 2], [5, 6], [3, 4]])) == (1,)
    assert _absent_rows(larger, np.array([[1, 2], [3, 9], [5, 6]])) == (1, 2)
    assert _absent_rows(larger, np.array([[1, 2], [1, 2], [3, 4]])) == (3,)


def test_the_bound_skips_only_if_every_row_passes():
    gate, rows = carrier_fixture("recombinant", 4.0)
    values = gate.panel_evidence(rows)
    assert values[5] <= 1.0 and not gate.bound_skips(rows, 10.0)
    assert gate.bound_skips(rows, None)
    founder, rows = carrier_fixture("founder", 4.0)
    values = founder.panel_evidence(rows)
    assert founder.bound_skips(rows, 0.5 * float(values.min()))
    assert not founder.bound_skips(rows, float(values.min()))


def test_working_bytes_stays_bounded_to_k30():
    """Checkpointed working set stays under 1 GiB even at K = 30 (K1 = 31), 1e6 sites and 76 threads."""
    b_large = working_bytes(1_000_000, 31, 76)
    b_small = working_bytes(100_000, 31, 8)
    # ADV_ASM_JOIN #5: includes site_viterbi per-worker scratch (14*L + int16 seg_back), adj_step_cost,
    # int64 site_lat_start, and 2 * _PI_RLE_BUDGET_BYTES (~1.60 GiB at L=1M, K=31, w=76; preserves batch_cap=41).
    assert 0 < b_small < b_large < (2 << 30)
    assert working_bytes(10, 3, 0) == working_bytes(10, 3, 1)  # exact: threads clamped to >= 1


def test_a_span_without_a_map_or_evidence_has_no_gate():
    panels = [block_panel(np.full((2, 2), 0.9), block=b, site_start=2 * b) for b in range(3)]
    evidence = np.ones((2, 6, 3), np.float32)
    assert isinstance(founder_gate(panels, MAP, evidence), FounderGate)
    assert founder_gate(panels, None, evidence) is None
    assert founder_gate(panels, MAP, None) is None


def test_span_inputs_follow_the_workspace_and_the_columns():
    alt = np.full((2, 4), 0.9)
    inference = np.array([[1, -1, -1, 0], [1, 0, -1, 1]], np.int8)
    panels = [block_panel(alt, block=0, site_start=5, inference=inference), block_panel(alt, block=1, site_start=9)]
    gate = FounderGate(panels, MAP, np.ones((1, 20, 3), np.float32))
    columns, kept, partial, hazards, offsets, leaves = gate.span(2)
    assert columns.tolist() == [5, 6, 7, 8, 9, 10, 11, 12] and offsets.tolist() == [0, 4, 8]
    assert kept.tolist() == [True, True, False, True] + [True] * 4
    assert partial.tolist() == [False, True, False, False] + [False] * 4
    local = FounderGate(panels, MAP, np.ones((1, 8, 3), np.float32), np.arange(8))
    assert local.span(2)[0].tolist() == list(range(8)) and local.span(1)[0].tolist() == [0, 1, 2, 3]


def test_count_step_snapshots_exclude_admits():
    """Join progress snapshots must never serialize CountStep.admits (which holds the span's evidence)."""
    assert "admits" in join_search._COUNT_STEP_UNSAVED


def test_withheld_clear_ambiguous_matches_refinement():
    """Gate rejections clear bootstrap ambiguity on resolve(), whereas opposed-shadow holds preserve it."""
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion
    from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters

    cost = count_criterion.FounderCode(2.0).at(3)
    larger = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    smaller = np.zeros_like(larger)
    shadow = np.zeros_like(larger)
    cfg = CountRuleParameters(bootstrap_resamples=200)
    base = count_criterion.decide(larger, smaller, shadow, cost, kind="addition", config=cfg, seed_key="amb")
    assert base.accept_larger and base.ambiguous
    pending = PendingDecision("addition", True, base.margin, base.total, base.sequence, cost, (larger, smaller, shadow, ((0,),), None))
    assert pending.withheld().resolve(cfg).ambiguous is True
    gate_rej = pending.withheld(clear_ambiguous=True).resolve(cfg)
    assert gate_rej.accept_larger is False and gate_rej.ambiguous is False


def extra_founder_component(extra_kind="founder"):
    from tests.methods.refinement import _builders as B

    rng = np.random.default_rng(3501)
    K, blocks, sites = 3, 4, 100
    truth = np.concatenate([B._distinct_haplotypes(rng, K + 1, sites) for _ in range(blocks)], axis=1)
    if extra_kind != "founder":
        halves = np.tile(np.arange(sites) < sites // 2, blocks)
        truth[K] = np.where(halves, truth[0], truth[1])
    labels = rng.integers(0, K, size=(48, 2, blocks))
    labels[:16, 0, :] = K
    synthetic = B.make_component(
        3501, founders=K + 1, blocks=blocks, sites=sites, samples=48, truth=truth, labels=labels, switch_rate=0.0
    )
    panels = tuple(
        PreparedPanel(
            p.block,
            p.site_start,
            p.positions,
            p.kept,
            p.released,
            p.inference,
            np.where(p.inference > 0, CERTAIN, 1.0 - CERTAIN),
            p.support,
        )
        for p in synthetic.panels
    )
    return dataclasses.replace(synthetic, panels=panels), K, blocks


def test_join_gate_maps_paths_to_prepared_rows():
    class Recorder:
        def __init__(self):
            self.calls = []

        def admits(self, rows, founder, decision, threshold, alternative=None):
            self.calls.append((np.asarray(rows).tolist(), founder, decision, threshold, alternative))
            return decision == "join_birth"

    class Block:
        def __init__(self, rows):
            self.rows = np.asarray(rows, np.int32)

    recorder = Recorder()
    gate = JoinFounderGate(recorder, [Block([[0, 2], [1, 0]]), Block([[3], [1], [0]])])
    assert gate([(1, 2), (0, 0)], 1, "addition", 7.5)
    assert not gate([(1, 2), (0, 0)], 0, "deletion", 3.25)
    assert recorder.calls == [
        ([[1, 0, 0], [0, 2, 3]], 1, "join_birth", 7.5, None),
        ([[1, 0, 0], [0, 2, 3]], 0, "join_death", 3.25, None),
    ]


def test_a_join_asks_the_gate_of_its_deaths_and_births_with_their_thresholds(monkeypatch):
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion
    from haplotype_reconstruction.science.assembly.hierarchy import batch
    from tests.methods.assembly_aj._builders import design, run_join

    task, evidence, _ = design(24, blocks=6, founders=6, samples=80, recomb=0.3, merge=True)
    task = dataclasses.replace(task, settings=dataclasses.replace(task.settings, level_one=True))
    code = count_criterion.founder_code([panel.inference.shape[0] for panel in task.prepared])
    asked = []

    def admit_all(self, rows, founder, decision, threshold, alternative=None):
        asked.append((np.asarray(rows).shape, int(founder), decision, threshold, alternative))
        return True

    monkeypatch.setattr(FounderGate, "admits", admit_all)
    gated = run_join(task, evidence).summary
    assert asked and all(alternative is None for *_, alternative in asked)
    assert {decision for _, _, decision, *_ in asked} <= {"join_birth", "join_death"}
    assert all(shape[1] == len(task.prepared) for shape, *_ in asked)
    # Exact: the decision's threshold is the span code's term for its larger panel, read unchanged.
    assert all(threshold == code.at(shape[0]).threshold for shape, _, _, threshold, *_ in asked)
    monkeypatch.setattr(batch, "founder_gate", lambda *args, **kwargs: None)
    alone = run_join(task, evidence).summary
    assert gated.final_panel_size == alone.final_panel_size and gated.count.births == alone.count.births


def refined(synthetic, blocks, level):
    from haplotype_reconstruction.stages.assembly.refinement import refine_component
    from haplotype_reconstruction.stages.assembly.team import RefinementTeam
    from tests.methods.refinement import _builders as B

    rows = np.asarray(synthetic.component.rows, np.int32)
    return refine_component(
        0,
        FounderComponent(0, blocks, rows),
        synthetic.panels,
        synthetic.evidence,
        None,
        B.settings(synthetic, level=level),
        RefinementTeam(1),
        None,
    )[1]


@pytest.mark.parametrize("level", [1, 3])
def test_refinement_asks_the_gate_with_the_refit_panel(monkeypatch, level):
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion

    synthetic, K, blocks = extra_founder_component()
    code = count_criterion.founder_code([panel.inference.shape[0] for panel in synthetic.panels])
    asked = []

    def refuse_the_larger(self, rows, founder, decision, threshold, alternative=None):
        rows = np.asarray(rows)
        asked.append(
            (
                rows.shape,
                decision,
                threshold == code.at(rows.shape[0], include_start=False).threshold,
                None if alternative is None else np.asarray(alternative).shape,
            )
        )
        return rows.shape[0] != K + 1

    monkeypatch.setattr(FounderGate, "admits", refuse_the_larger)
    monkeypatch.setattr(FounderGate, "bound_skips", lambda self, rows, threshold: False)
    result = refined(synthetic, blocks, level)
    assert ((K + 1, blocks), "refinement", True, (K, blocks)) in asked
    assert all(decision == "refinement" and same for _, decision, same, *_ in asked)
    assert result.founders == K


def test_the_bound_is_asked_with_its_own_threshold(monkeypatch):
    from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion

    synthetic, K, blocks = extra_founder_component()
    code = count_criterion.founder_code([panel.inference.shape[0] for panel in synthetic.panels])
    calls = []
    original = FounderGate.bound_skips

    def recording(self, rows, threshold):
        calls.append((np.asarray(rows).shape[0], threshold))
        return original(self, rows, threshold)

    # A multi-block gate now requires the actual refit. Exercise the
    # self-bound in its remaining multi-block role, screening deletions.
    from tests.methods.refinement import _builders as builders

    defaults = builders.settings
    def screened(*args, **kwargs):
        settings = defaults(*args, **kwargs)
        return dataclasses.replace(settings, config=dataclasses.replace(settings.config, deletion_screen_cap=2))

    monkeypatch.setattr(builders, "settings", screened)
    monkeypatch.setattr(FounderGate, "bound_skips", recording)
    refined(synthetic, blocks, 3)
    assert calls and all(threshold == code.at(rows, include_start=False).threshold for rows, threshold in calls)


def test_current_rule_keeps_a_carried_founder(monkeypatch):
    from haplotype_reconstruction.science.assembly.refinement import run as refinement_run

    synthetic, K, blocks = extra_founder_component()
    gate = FounderGate(synthetic.panels, synthetic.genetic_map, synthetic.evidence)
    rows = np.asarray(synthetic.component.rows, np.int64)
    assert gate.carrier_evidence(rows, K) > 1000.0
    gated = refined(synthetic, blocks, 3)
    monkeypatch.setattr(refinement_run, "founder_gate", lambda *args, **kwargs: None)
    ungated = refined(synthetic, blocks, 3)
    assert gated.founders == ungated.founders == K + 1


def test_carrier_evidence_with_switches_tracks_mosaic_switches_and_is_ref_alt_symmetric():
    """Deletion shadows take zero switches (sw1 == 0), recombinants add their exact 1-D switch cost (sw1 > 0), and
    carrier_evidence_with_switches is invariant under REF/ALT swap."""
    shadow_gate, s_rows = carrier_fixture("deletion_shadow", 4.0)
    g_shadow = shadow_gate.carrier_evidence(s_rows, 5)
    g_shadow_sw = shadow_gate.carrier_evidence_with_switches(s_rows, 5)
    # Under continuous 1-D FB, deletion shadow stays negative with negligible posterior switch mass (<< recombinant).
    assert g_shadow <= 0.0 and 0.0 <= g_shadow_sw - g_shadow < 0.5

    rec_gate, r_rows = carrier_fixture("recombinant", 4.0)
    g_rec = rec_gate.carrier_evidence(r_rows, 5)
    g_rec_sw = rec_gate.carrier_evidence_with_switches(r_rows, 5)
    assert g_rec <= 1.0 and g_rec_sw > g_rec + 5.0

    panel = rec_gate.panels[0]
    swapped = FounderGate(
        [
            dataclasses.replace(
                panel,
                released=1 - panel.released,
                inference=1 - panel.inference,
                alt_probability=1.0 - panel.alt_probability,
            )
        ],
        MAP,
        np.ascontiguousarray(rec_gate.evidence[:, :, ::-1]),
    )
    assert_allclose(
        swapped.carrier_evidence_with_switches(r_rows, 5),
        g_rec_sw,
        rtol=RTOL,
        atol=ATOL,
    )


def test_refinement_gate_panel_sum_switch_cost_and_intermediate_l1_self_gate():
    """_gate_admits aggregates signed residuals across all absent rows, restores dimensionally normalized mean mosaic
    switch cost only on re-linked refits (len(absent) >= 2) whose larger panel passes bound_skips, and preserves
    intermediate L1 panels whose rows all clear bound_skips."""

    class StubGate:
        def __init__(self, g_free, g_exact, self_ok):
            self._g_free = dict(g_free)
            self._g_exact = dict(g_exact)
            self._self_ok = bool(self_ok)
            self.bound_calls = 0

        def admits(self, rows, founder, decision, threshold, alternative=None):
            return self._g_free[int(founder)] > float(threshold)

        def carrier_evidence(self, rows, founder, alternative=None):
            return float(self._g_free[int(founder)])

        def carrier_evidence_with_switches(self, rows, founder, alternative=None):
            return float(self._g_exact[int(founder)])

        def bound_skips(self, rows, threshold):
            self.bound_calls += 1
            return self._self_ok

    larger = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int64)
    relinked = np.array([[0, 0], [1, 2], [2, 3]], dtype=np.int64)  # absent: (1, 2, 3)
    unrelinked = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)  # absent: (3,)

    # 1a. Musical-chairs fragmentation: no single absent row > 100, signed sum(G_free) = 110 > 100.
    g1 = StubGate({1: 60.0, 2: 50.0, 3: 0.0}, {1: 60.0, 2: 50.0, 3: 0.0}, self_ok=False)
    assert _gate_admits(g1, larger, 3, 100.0, relinked) == (True, (1, 2, 3))
    assert g1.bound_calls == 0

    # 1b. Signed accumulation (B-051): a negative dropout-shadow row is NOT clamped or hidden by an earlier row > thr.
    g1_neg = StubGate({1: 120.0, 2: 10.0, 3: -40.0}, {1: 120.0, 2: 10.0, 3: -40.0}, self_ok=True)
    assert _gate_admits(g1_neg, larger, 3, 100.0, relinked) == (False, (1, 2, 3))
    assert g1_neg.bound_calls == 0

    # 2. High-switch chimeric refit: signed total_g = 30 <= 100, mean_sw1 = (90 + 90 + 60) / 3 = 80,
    # total_g + mean_sw1 = 110 > 100. Admitted iff bound_skips passes; a recombinant row (self_ok=False) is rejected.
    g2_true = StubGate({1: 20.0, 2: 10.0, 3: 0.0}, {1: 110.0, 2: 100.0, 3: 60.0}, self_ok=True)
    assert _gate_admits(g2_true, larger, 3, 100.0, relinked) == (True, (1, 2, 3))
    assert g2_true.bound_calls == 1

    g2_rec = StubGate({1: 20.0, 2: 10.0, 3: 0.0}, {1: 110.0, 2: 100.0, 3: 60.0}, self_ok=False)
    assert _gate_admits(g2_rec, larger, 3, 100.0, relinked) == (False, (1, 2, 3))
    assert g2_rec.bound_calls == 1

    # 3. Un-relinked single-row deletion (len(absent) == 1): never rescued by sw1 or preserve_self_gate.
    g3 = StubGate({3: 0.0}, {3: 150.0}, self_ok=True)
    assert _gate_admits(g3, larger, 3, 100.0, unrelinked, preserve_self_gate=False) == (False, (3,))
    assert _gate_admits(g3, larger, 3, 100.0, unrelinked, preserve_self_gate=True) == (False, (3,))
    assert g3.bound_calls == 0

    # 4. Intermediate L1 preserve_self_gate: saves short-span IBD chimera when self_ok=True, rejects when False.
    g4_true = StubGate({1: 0.0, 2: 0.0, 3: 0.0}, {1: 10.0, 2: 10.0, 3: 0.0}, self_ok=True)
    assert _gate_admits(g4_true, larger, 3, 100.0, relinked, preserve_self_gate=False) == (False, (1, 2, 3))
    assert _gate_admits(g4_true, larger, 3, 100.0, relinked, preserve_self_gate=True) == (True, (1, 2, 3))
    g4_false = StubGate({1: 0.0, 2: 0.0, 3: 0.0}, {1: 10.0, 2: 10.0, 3: 0.0}, self_ok=False)
    assert _gate_admits(g4_false, larger, 3, 100.0, relinked, preserve_self_gate=True) == (False, (1, 2, 3))

    # 5. Large-K dimensional normalization (B-051): K=20 with 15 re-linked absent rows each having G_free=0, sw1=12
    # against single-founder C_K=100 -> mean_sw1 = 12 <= 100 (must NOT inflate to 15 * 12 = 180 > 100).
    k20_larger = np.column_stack([np.arange(20, dtype=np.int64), np.arange(20, dtype=np.int64)])
    # Keep rows 0..4 unchanged and cyclically re-link 14 rows across 5..19 -> all 15 rows 5..19 are absent.
    k20_relinked = np.vstack([
        k20_larger[:5],
        np.column_stack([np.arange(5, 19, dtype=np.int64), np.arange(6, 20, dtype=np.int64)]),
    ])
    absent_15 = tuple(range(5, 20))
    g5 = StubGate({r: 0.0 for r in absent_15}, {r: 12.0 for r in absent_15}, self_ok=True)
    assert _gate_admits(g5, k20_larger, 19, 100.0, k20_relinked, preserve_self_gate=False) == (False, absent_15)
    assert g5.bound_calls == 0


def test_mosaic_edge_cases_and_monotonic_working_bytes():
    """ka <= 0 yields (+inf, 0.0), n_cov == 0 yields (0.0, 0.0), and working_bytes is monotonic in K up to K = 31."""
    coded = np.array([[0, 1, 0, 1]], dtype=np.int16)
    cols = np.arange(4, dtype=np.int64)
    kept = np.ones(4, dtype=np.bool_)
    partial = np.zeros(4, dtype=np.bool_)
    hazards = np.array([0.0, 1e-4, 1e-4, 1e-4], dtype=np.float64)
    ev = np.full((3, 4, 3), 1.0, dtype=np.float32)
    ev[:, :, 0] = 2.0
    g_inf, sw_inf = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, np.array([0], np.int64), coded, True, FLOOR, 1)
    assert math.isinf(g_inf[0]) and g_inf[0] > 0.0 and sw_inf[0] == 0.0  # exact sentinel for ka <= 0

    # All-uninformative evidence -> n_cov == 0 -> (0.0, 0.0).
    coded2 = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int16)
    flat_ev = np.ones((3, 4, 3), dtype=np.float32)
    g0, sw0 = mosaic_evidence_components(
        flat_ev, cols, kept, partial, hazards, coded2, np.array([0, 1], np.int64), coded2, True, FLOOR, 1
    )
    assert np.all(g0 == 0.0) and np.all(sw0 == 0.0)  # exact: zero covered sites

    for sites in (100_000, 550_000, 1_000_000):
        prev = 0
        for k in range(1, 32):
            cur = working_bytes(sites, k, 76)
            assert cur >= prev
            prev = cur
        # ADV_ASM_JOIN #5: includes site_viterbi per-worker scratch, adj_step_cost, int64 site_lat_start, and 2*RLE (~1.58 GiB).
        assert prev < (2 << 30)


def test_join_birth_evaluates_single_row_and_join_gate_subsets_task_samples(monkeypatch):
    """join_birth queries only the focal row (never computing full panel_evidence), JoinFounderGate invokes claim(),
    and hierarchy batch passes only task.samples to FounderGate."""
    from haplotype_reconstruction.science.assembly.hierarchy import batch
    from tests.methods.assembly_aj._builders import design, run_join

    gate, rows = carrier_fixture("founder", 4.0)
    tested_lengths = []
    orig = gate._mosaic_evidence_components

    def spying(r, tested, alt, exclude):
        tested_lengths.append((len(tested), bool(exclude)))
        return orig(r, tested, alt, exclude)

    monkeypatch.setattr(gate, "_mosaic_evidence_components", spying)
    assert gate.admits(rows, 5, "join_birth", 100.0) is True
    assert tested_lengths == [(1, True)]
    assert not gate._panel_evidence  # join_birth did not populate full panel_evidence
    assert_allclose(gate._single_self_evidence_pair(rows, 5)[0], gate.panel_evidence(rows)[5], rtol=RTOL, atol=ATOL)

    # JoinFounderGate calls claim() when supplied.
    claimed = []

    class Block:
        def __init__(self, arr):
            self.rows = np.asarray(arr, np.int32)

    jgate = JoinFounderGate(gate, [Block(rows)], claim=lambda: (claimed.append(1) or 1))
    assert jgate([(i,) for i in range(len(rows))], 5, "addition", 100.0) is True
    assert claimed == [1]

    # Hierarchy batch constructs FounderGate strictly over task.samples.
    task, evidence, _ = design(24, blocks=4, founders=4, samples=20, recomb=0.2, merge=True)
    subset = np.arange(0, evidence.shape[0], 2, dtype=np.int64)
    sub_task = dataclasses.replace(task, samples=subset)
    seen_shapes = []
    real_fg = batch.founder_gate

    def capture_fg(panels, genetic_map, ev, *args, **kwargs):
        seen_shapes.append(ev.shape[0])
        return real_fg(panels, genetic_map, ev, *args, **kwargs)

    monkeypatch.setattr(batch, "founder_gate", capture_fg)
    run_join(sub_task, evidence)
    assert seen_shapes and all(n == len(subset) for n in seen_shapes)


def test_refinement_and_publish_refinement_index_derivations_match():
    """stages/assembly/final.py::publish_refinement_index and stages/assembly/refinement.py::refine produce identical
    component derivations for intermediate L1 (preserve_self_gate=True), terminal L1 (False), and L2 (False)."""
    from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
    from haplotype_reconstruction.science.assembly.refinement.run import RefinementSettings, bin_floor
    from haplotype_reconstruction.stages.assembly.records import component_derivation

    gate, rows = carrier_fixture("founder", 4.0)
    panels = gate.panels
    comp = FounderComponent(0, 1, rows.astype(np.int32))
    cfg = RefinementParameters()
    rule = CountRuleParameters()

    for level, stop_reason, expected_flag in ((1, None, True), (1, "single_component", False), (2, None, False)):
        flag = bool(level == 1 and stop_reason is None)
        assert flag is expected_flag
        s_ref = RefinementSettings(cfg, bin_floor(level, panels, cfg), rule, level, MAP, preserve_self_gate=flag)
        s_idx = RefinementSettings(cfg, bin_floor(level, panels, cfg), rule, level, MAP, preserve_self_gate=flag)
        id_ref = component_derivation("parent", comp, level=level, context=None, parameters=s_ref)
        id_idx = component_derivation("parent", comp, level=level, context=None, parameters=s_idx)
        assert id_ref == id_idx
    # Confirm preserve_self_gate genuinely participates in component_derivation.
    s_on = RefinementSettings(cfg, bin_floor(1, panels, cfg), rule, 1, MAP, preserve_self_gate=True)
    s_off = RefinementSettings(cfg, bin_floor(1, panels, cfg), rule, 1, MAP, preserve_self_gate=False)
    assert component_derivation("parent", comp, level=1, context=None, parameters=s_on) != component_derivation(
        "parent", comp, level=1, context=None, parameters=s_off
    )


def test_z_seq_rejects_short_recombinant_tail_while_keeping_genuine_founders_at_k30():
    """A short exact 1-switch recombinant tail (13 polymorphic sites, 20 carriers, low depth where mean
    single-carrier gain < c while summed N_f * delta > C_K) collapses G_free to ~0 via z_seq, whereas
    a genuine founder with scattered private SNPs and a genuine founder with an IBD block + distinct region
    (famhsd-like) still clear C_K cleanly even at K = 30."""
    rng = np.random.default_rng(44037)
    founders, sites, samples, carriers = 6, 300, 60, 20
    base = rng.integers(0, 2, size=(founders, sites)).astype(np.int8)
    # Force exactly 13 polymorphic differences between base[0] and base[1] on the final 24 sites.
    tail_start = sites - 24
    base[1, tail_start:] = base[0, tail_start:]
    base[1, tail_start : tail_start + 13] = 1 - base[0, tail_start : tail_start + 13]
    rec_tail = np.concatenate([base[0, :tail_start], base[1, tail_start:]]).astype(np.int8)

    haps_rec = np.vstack([base, rec_tail])
    labels = rng.integers(0, founders, size=(samples, 2))
    labels[:carriers, 0] = founders
    # Choose non-identical partners so tail differences are HET vs HOM; depth 1.2 keeps mean single-carrier
    # gain below the ~11-nat switch cost while 20 carriers sum to >> C_7 (~11 nats).
    labels[:carriers, 1] = 2
    ev_rec = genotype_evidence(haps_rec, labels, depth=1.2, rng=rng)
    gate_rec = FounderGate([block_panel(posterior(haps_rec), spacing=2000)], MAP, ev_rec)
    rows_rec = np.arange(founders + 1)[:, None]
    g_rec, sw_rec = gate_rec._carrier_evidence_pair(rows_rec, founders)
    assert g_rec <= 3.0
    assert sw_rec > 5.0
    assert not gate_rec.admits(rows_rec, founders, "join_death", 11.0)

    # Genuine founder with scattered private SNPs at K = 30 (high carrier count): z_seq cannot overfit
    # isolated private SNPs and G_free remains >> C_31.
    k_large, sites_large, carriers_large = 30, 400, 25
    base30 = rng.integers(0, 2, size=(k_large, sites_large)).astype(np.int8)
    private_founder = base30[0].copy()
    # 25 isolated private SNPs spaced 15 sites apart (each isolated flip << c_30 ~ 13 nats).
    private_sites = np.arange(10, sites_large - 10, 15)
    private_founder[private_sites] = 1 - base30[0, private_sites]
    haps30 = np.vstack([base30, private_founder])
    labels30 = rng.integers(0, k_large, size=(80, 2))
    labels30[:carriers_large, 0] = k_large
    labels30[:carriers_large, 1] = 1
    ev30 = genotype_evidence(haps30, labels30, depth=4.0, rng=rng)
    gate30 = FounderGate([block_panel(posterior(haps30), spacing=2000)], MAP, ev30)
    rows30 = np.arange(k_large + 1)[:, None]
    assert gate30.carrier_evidence(rows30, k_large) > 100.0
    assert gate30.admits(rows30, k_large, "join_birth", 30.0)

    # Genuine founder with an IBD block (first half == base30[0]) + genuinely distinct second half (famhsd-like).
    ibd_founder = np.concatenate(
        [base30[0, : sites_large // 2], rng.integers(0, 2, size=sites_large - sites_large // 2, dtype=np.int8)]
    )
    haps_ibd = np.vstack([base30, ibd_founder])
    ev_ibd = genotype_evidence(haps_ibd, labels30, depth=4.0, rng=rng)
    gate_ibd = FounderGate([block_panel(posterior(haps_ibd), spacing=2000)], MAP, ev_ibd)
    assert gate_ibd.carrier_evidence(rows30, k_large) > 500.0
    assert gate_ibd.admits(rows30, k_large, "join_birth", 30.0)


def test_z_seq_is_ref_alt_swap_equivariant_and_chromosome_mirror_symmetric():
    """With z_seq active on a short-recombinant tail (plus uncalled alleles), mosaic_evidence_components is
    invariant under 0/1 REF/ALT swap and exact chromosome reversal."""
    rng = np.random.default_rng(44038)
    founders, sites, samples, carriers = 5, 160, 40, 16
    base = rng.integers(0, 2, size=(founders, sites)).astype(np.int8)
    tail_start = sites - 20
    base[1, tail_start:] = base[0, tail_start:]
    base[1, tail_start : tail_start + 12] = 1 - base[0, tail_start : tail_start + 12]
    rec = np.concatenate([base[0, :tail_start], base[1, tail_start:]]).astype(np.int8)
    haps = np.vstack([base, rec])

    labels = rng.integers(0, founders, size=(samples, 2))
    labels[:carriers, 0] = founders
    labels[:carriers, 1] = 2
    ev = genotype_evidence(haps, labels, depth=1.2, rng=rng)

    coded = haps.astype(np.int16)
    # Add some uncalled alleles to exercise _SEQ_UNKNOWN_PENALTY symmetrically.
    coded[2, 30:36] = -3
    coded[founders, 50:54] = -7
    kept = np.ones(sites, dtype=np.bool_)
    partial = np.any(coded < 0, axis=0)
    cols = np.arange(sites, dtype=np.int64)
    hazards = np.concatenate([[0.0], rng.uniform(1e-5, 2e-4, size=sites - 1)]).astype(np.float64)
    tested = np.array([founders], dtype=np.int64)

    g_orig, sw_orig = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, coded, True, FLOOR, 4)
    assert g_orig[0] <= 3.0 and sw_orig[0] > 5.0

    # 1. 0/1 REF/ALT swap invariance
    coded_swap = np.where(coded >= 0, 1 - coded, coded).astype(np.int16)
    ev_swap = np.ascontiguousarray(ev[:, :, ::-1])
    g_swap, sw_swap = mosaic_evidence_components(
        ev_swap, cols, kept, partial, hazards, coded_swap, tested, coded_swap, True, FLOOR, 4
    )
    assert_allclose(g_swap, g_orig, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_swap, sw_orig, rtol=RTOL, atol=ATOL)

    # 2. Chromosome-mirror symmetry
    hazards_rev = np.concatenate([[0.0], hazards[1:][::-1]]).astype(np.float64)
    coded_rev = np.ascontiguousarray(coded[:, ::-1])
    ev_rev = np.ascontiguousarray(ev[:, ::-1, :])
    partial_rev = np.ascontiguousarray(partial[::-1])
    g_rev, sw_rev = mosaic_evidence_components(
        ev_rev, cols, kept, partial_rev, hazards_rev, coded_rev, tested, coded_rev, True, FLOOR, 4
    )
    assert_allclose(g_rev, g_orig, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_rev, sw_orig, rtol=RTOL, atol=ATOL)


def test_z_seq_lexicographic_tie_break_is_mirror_and_row_order_invariant():
    """BLOCKER #1 regression: exact discrete sequence ties (interleaved SNPs with uniform hazards and
    tied alternative rows) break strictly by cohort data score dp_data, preserving exact chromosome-mirror
    symmetry and row-order permutation invariance."""
    rng = np.random.default_rng(44039)
    founders, sites, samples, carriers = 4, 120, 48, 20
    base = rng.integers(0, 2, size=(founders, sites)).astype(np.int8)
    # Build an interleaved tie zone in [48, 72) where row 0 and row 1 differ at every site and r alternates
    # matching row 0 and row 1, so switching at multiple positions inside [48, 72) achieves the EXACT same
    # discrete sequence score under uniform hazards while differing strongly in continuous cohort E_null.
    base[1, 48:72] = 1 - base[0, 48:72]
    r_row = np.concatenate([base[0, :48], base[0, 48:72].copy(), base[1, 72:]]).astype(np.int8)
    r_row[49:72:2] = base[1, 49:72:2]
    # Also ensure row 2 ties row 0 on total mismatches over the left segment when permuted.
    base[2] = base[0].copy()
    base[2, :48] = base[0, :48]
    base[2, 72:] = base[1, 72:]
    base[2, 48:72] = 1 - r_row[48:72]
    # Construct asymmetric left/right tails so z_seq is strictly active over z_data.
    haps = np.vstack([base, r_row])
    labels = rng.integers(0, founders, size=(samples, 2))
    labels[:carriers, 0] = founders
    labels[:carriers, 1] = 3
    ev = genotype_evidence(haps, labels, depth=1.0, rng=rng)

    coded = haps.astype(np.int16)
    cols = np.arange(sites, dtype=np.int64)
    kept = np.ones(sites, dtype=np.bool_)
    partial = np.zeros(sites, dtype=np.bool_)
    # Uniform hazards across all sites -> exact discrete switch-position ties inside [48, 72)!
    hazards = np.full(sites, 5e-5, dtype=np.float64)
    hazards[0] = 0.0
    tested = np.array([founders], dtype=np.int64)

    g_fwd, sw_fwd = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, coded, True, FLOOR, 4)

    # 1. Exact chromosome-mirror symmetry despite exact discrete sequence ties.
    g_rev, sw_rev = mosaic_evidence_components(
        np.ascontiguousarray(ev[:, ::-1, :]),
        cols,
        kept,
        partial,
        hazards,
        np.ascontiguousarray(coded[:, ::-1]),
        tested,
        np.ascontiguousarray(coded[:, ::-1]),
        True,
        FLOOR,
        4,
    )
    assert_allclose(g_fwd[0], g_rev[0], rtol=RTOL, atol=ATOL)
    assert_allclose(sw_fwd[0], sw_rev[0], rtol=RTOL, atol=ATOL)

    # 2. Exact row-order permutation invariance (both exclude=True and explicit permuted alternative).
    alt_orig = coded[:founders].copy()
    g_alt1, sw_alt1 = mosaic_evidence_components(
        ev, cols, kept, partial, hazards, coded, tested, alt_orig, False, FLOOR, 4
    )
    for perm in ([1, 0, 2, 3], [3, 2, 1, 0], [2, 1, 3, 0]):
        alt_perm = np.ascontiguousarray(alt_orig[perm])
        g_alt2, sw_alt2 = mosaic_evidence_components(
            ev, cols, kept, partial, hazards, coded, tested, alt_perm, False, FLOOR, 4
        )
        assert_allclose(g_alt1[0], g_alt2[0], rtol=RTOL, atol=ATOL)
        assert_allclose(sw_alt1[0], sw_alt2[0], rtol=RTOL, atol=ATOL)


def test_z_seq_respects_kept_mask_and_projects_switches_onto_covered_sites():
    """MAJOR #5 & MINOR #7 regressions: unkept sites (kept[f]=False with valid 0/1 coded alleles) never leak
    into z_seq, and switches in zero-carrier uncovered prefixes/suffixes never inflate sw1."""
    rng = np.random.default_rng(44040)
    founders, sites, samples, carriers = 4, 150, 40, 16
    base = rng.integers(0, 2, size=(founders, sites)).astype(np.int8)
    # r matches base[0] everywhere on kept sites, except a 12-site tail copying base[1].
    tail_start = sites - 16
    base[1, tail_start:] = base[0, tail_start:]
    base[1, tail_start : tail_start + 12] = 1 - base[0, tail_start : tail_start + 12]
    r_row = np.concatenate([base[0, :tail_start], base[1, tail_start:]]).astype(np.int8)
    haps = np.vstack([base, r_row])

    labels = rng.integers(0, founders, size=(samples, 2))
    labels[:carriers, 0] = founders
    labels[:carriers, 1] = 2
    ev = genotype_evidence(haps, labels, depth=1.2, rng=rng)

    # Mark sites [20:60] as unkept (kept=False) while keeping valid 0/1 alleles in coded.
    kept = np.ones(sites, dtype=np.bool_)
    kept[20:60] = False
    coded_a = haps.astype(np.int16)
    coded_b = coded_a.copy()
    # Flip r on unkept [20:60] to match base[3] (strong false pull if unkept sites leaked into z_seq!).
    coded_b[founders, 20:60] = coded_b[3, 20:60]
    cols = np.arange(sites, dtype=np.int64)
    partial = np.zeros(sites, dtype=np.bool_)
    hazards = np.full(sites, 5e-5, dtype=np.float64)
    hazards[0] = 0.0
    tested = np.array([founders], dtype=np.int64)

    g_a, sw_a = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded_a, tested, coded_a, True, FLOOR, 4)
    g_b, sw_b = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded_b, tested, coded_b, True, FLOOR, 4)
    assert_allclose(g_a, g_b, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_a, sw_b, rtol=RTOL, atol=ATOL)

    # MINOR #7: uncovered prefix [0:35] has N_f == 0 (uninformative GLs) where r copies base[1], while on the
    # covered region [35:] r is an exact copy of base[0] -> sw1 must be 0.0 (no uncovered-prefix switch cost).
    r_prefix = np.concatenate([base[1, :35], base[0, 35:]]).astype(np.int8)
    haps_pref = np.vstack([base, r_prefix])
    ev_pref = genotype_evidence(haps_pref, labels, depth=2.0, rng=rng)
    ev_pref[:, :35, :] = 1.0  # uninformative on [0:35] -> N_f == 0 on prefix
    coded_pref = haps_pref.astype(np.int16)
    g_p, sw_p = mosaic_evidence_components(
        ev_pref, cols, np.ones(sites, dtype=np.bool_), partial, hazards, coded_pref, tested, coded_pref, True, FLOOR, 4
    )
    assert g_p[0] <= 1e-9
    # Uncovered prefix [0:35] has N_f == 0 (cov_w == 0), leaving only negligible (< 1e-3) covered-span thermal tail.
    assert 0.0 <= sw_p[0] < 1e-3


def test_z_seq_calibrated_mismatch_rate_avoids_k30_interior_cluster_10_overfitting():
    """MAJOR #6 regression: at SEQUENCE_MISMATCH_RATE = 0.12, K = 30 sparse genuine founders with a random
    10-site interior SNP cluster (interior_cluster_10) are not falsely rejected by birthday-paradox partial
    matching across 30 rows, while exact 10/10 interior recombinants are still caught cleanly."""
    from haplotype_reconstruction.science.assembly.parameters import SEQUENCE_MISMATCH_RATE

    assert SEQUENCE_MISMATCH_RATE == 0.12  # exact: calibrated mismatch rate
    k_large, sites, carriers = 30, 200, 20
    # Dense enough hazards in the interior so 2*c ~ 19.5 nats (sparse array scale ~ 10-12 sites/cM).
    hazards = np.full(sites, 5e-4, dtype=np.float64)
    hazards[0] = 0.0
    cols = np.arange(sites, dtype=np.int64)
    kept = np.ones(sites, dtype=np.bool_)
    partial = np.zeros(sites, dtype=np.bool_)
    tested = np.array([k_large], dtype=np.int64)

    # Check across 12 random K = 30 seeds that a genuine founder copying row 0 except 10 random interior
    # polymorphic differences (where birthday paradox across 29 other rows yields 7-8/10 chance matches)
    # still clears G_free >> 30 nats.
    for seed in range(12):
        rng = np.random.default_rng(44100 + seed)
        base30 = rng.integers(0, 2, size=(k_large, sites)).astype(np.int8)
        genuine = base30[0].copy()
        cluster = np.arange(95, 105)
        genuine[cluster] = 1 - base30[0, cluster]
        haps = np.vstack([base30, genuine])
        labels = rng.integers(0, k_large, size=(60, 2))
        labels[:carriers, 0] = k_large
        labels[:carriers, 1] = 1
        # Keep partner != genuine on cluster so carriers provide clear HET-vs-HOM evidence.
        base30[1, cluster] = base30[0, cluster]
        haps[1, cluster] = base30[0, cluster]
        ev = genotype_evidence(haps, labels, depth=4.0, rng=rng)
        coded = haps.astype(np.int16)
        g_val, _ = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, coded, True, FLOOR, 4)
        assert float(g_val[0]) > 30.0, f"seed {seed}: genuine K=30 interior_cluster_10 overfitted to G_free={g_val[0]:.2f}"

    # Contrast: an EXACT 10/10 interior recombinant (copying base30[2] on all 10 differing interior sites,
    # with hazards ~ 2e-3 so 2*c < 10 * 1.9924) collapses to G_free ~ 0.
    rng_rec = np.random.default_rng(44200)
    base_rec = rng_rec.integers(0, 2, size=(k_large, sites)).astype(np.int8)
    cluster = np.arange(95, 105)
    base_rec[2, cluster] = 1 - base_rec[0, cluster]
    base_rec[1, cluster] = base_rec[0, cluster]
    exact_rec = base_rec[0].copy()
    exact_rec[cluster] = base_rec[2, cluster]
    haps_rec = np.vstack([base_rec, exact_rec])
    labels_rec = rng_rec.integers(0, k_large, size=(60, 2))
    labels_rec[:carriers, 0] = k_large
    labels_rec[:carriers, 1] = 1
    ev_rec = genotype_evidence(haps_rec, labels_rec, depth=1.2, rng=rng_rec)
    hazards_rec = np.full(sites, 2e-3, dtype=np.float64)
    hazards_rec[0] = 0.0
    g_rec, sw_rec = mosaic_evidence_components(
        ev_rec, cols, kept, partial, hazards_rec, haps_rec.astype(np.int16), tested, haps_rec.astype(np.int16), True, FLOOR, 4
    )
    assert float(g_rec[0]) <= 3.0 and float(sw_rec[0]) > 10.0
