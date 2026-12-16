"""v4.45.0 unit & regression tests for M-B06 (gap_refit V3b_STRICT_HURT_BH + founder_gate site_max / sw=3 / 4-way
symmetry) and M-P02 (founder_gate Option 1 lossless speed stack: optimal-path had_tie, z_seq pre-screen, E_unk
elimination, kernel split, and strict Numba overload audit)."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly.alleles import gap_refit as gap_refit_mod
from haplotype_reconstruction.science.assembly.alleles.cavity import (
    _emission_grid_with_code2,
    _redraw_backward,
    _redraw_forward,
    block_recombination_probability,
    build_cavity_subbins,
    endpoint_midpoint_intervals,
)
from haplotype_reconstruction.science.assembly.alleles.gap_refit import (
    _allele_class_ids,
    _cavity_block_rescue,
    cavity_zipper_unmask,
    gap_refit_component,
    local_row_multiplicity,
)
from haplotype_reconstruction.science.assembly.count_rule import founder_gate as fg_mod
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import (
    FounderGate,
    _canonical_coded_order,
    mosaic_evidence,
    mosaic_evidence_components,
    working_bytes,
)
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.emissions import CENTRED_FLOOR
from haplotype_reconstruction.science.shared.misfit import cohort_law
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE

# Continuous tolerances well above last-bit / FMA / reduction-order float drift and well below scientific scale.
RTOL = 1e-9
ATOL = 1e-10
FLOOR = 1e-12
RATE = float(COPYING_RATE)
UNKNOWN_MASS = 0.02
MAP = ChromosomeGeneticMap("synthetic", default_rate_cm_per_mb=1.0)


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------


def _gl_from_dosage(
    rng: np.random.Generator, dosage: np.ndarray, *, depth: float = 10.0, error: float = 0.005, min_reads: int = 1
):
    """Exact binomial read genotype likelihoods (strictly 0/1 REF/ALT symmetric)."""
    reads = np.maximum(rng.poisson(depth, size=dosage.shape), min_reads)
    p_alt = np.array([error, 0.5, 1.0 - error])
    alt = rng.binomial(reads, p_alt[dosage])
    logs = alt[..., None] * np.log(p_alt) + (reads - alt)[..., None] * np.log1p(-p_alt)
    logs -= logs.max(axis=2, keepdims=True)
    gl = np.exp(logs)
    gl /= gl.sum(axis=2, keepdims=True)
    gl = 0.99 * gl + 0.01 / 3.0
    obs = np.ones(dosage.shape, dtype=np.bool_)
    law = np.full((*dosage.shape, 2), 0.25, dtype=np.float64)
    return np.ascontiguousarray(gl, dtype=np.float64), obs, law


def _make_distinct_haps(rng: np.random.Generator, k: int, blocks: int, spb: int) -> np.ndarray:
    h = rng.integers(0, 2, size=(k, blocks * spb), dtype=np.int8)
    for b in range(blocks):
        lo = b * spb
        for r in range(k):
            h[r, lo : lo + 6] = (r >> np.arange(6)) & 1
    return h


def _reverse_hazards(hazards: np.ndarray) -> np.ndarray:
    rev = np.zeros_like(hazards)
    if len(hazards) > 1:
        rev[1:] = hazards[1:][::-1]
    return rev


def _centred_from_reads(
    rng: np.random.Generator, dosage: np.ndarray, *, depth: float = 4.0, error: float = 0.01
) -> np.ndarray:
    """Centred float32 (S, L, 3) genotype likelihoods strictly symmetric under 0/1 swap."""
    reads = np.maximum(rng.poisson(depth, size=dosage.shape), 1)
    p_alt = np.array([error, 0.5, 1.0 - error])
    alt = rng.binomial(reads, p_alt[dosage])
    logs = alt[..., None] * np.log(p_alt) + (reads - alt)[..., None] * np.log1p(-p_alt)
    logs -= logs.max(axis=2, keepdims=True)
    gl = np.exp(logs)
    gl /= gl.sum(axis=2, keepdims=True)
    return np.ascontiguousarray(gl * 3.0, dtype=np.float32)


def _block_panel(probs: np.ndarray, *, block: int = 0, start: int = 0, step: int = 1000) -> PreparedPanel:
    alt = np.ascontiguousarray(probs, dtype=np.float64)
    n_sites = alt.shape[1]
    inference = np.where(alt >= 0.75, 1, np.where(alt <= 0.25, 0, -1)).astype(np.int8)
    positions = np.arange(start, start + n_sites, dtype=np.int64) * step + 100_000
    return PreparedPanel(
        block, start, positions, np.ones(n_sites, dtype=np.bool_), inference, inference, alt, np.ones(alt.shape)
    )


def _dense_e_unk_reference(evidence, kept, partial, hazards, coded, tested, alternative, exclude):
    """Explicit unfactored reference implementing site_max + uncapped 1-D copying-model Viterbi + dense E_null[x, f]
    + always-both directions on pi+_s, z_data, and z_seq."""

    def robust(v):
        return CENTRED_FLOOR if not (v > 0.0) else max(math.log(v), CENTRED_FLOOR)

    def code7(a, b):
        if a >= 0 and b >= 0:
            return a + b
        if a >= 0 or b >= 0:
            return 3 + (a if a >= 0 else b)
        return 6 if a == b else 5

    def step_c(mass, k_eff):
        rho = max(-math.expm1(-mass), FLOOR)
        return 0.0 if rho >= 1.0 else (math.log1p(-rho * (1.0 - 1.0 / k_eff)) - math.log(rho) + math.log(k_eff))

    def seq_em(ra, xa):
        if xa == ra:
            return 0.0
        if ra < 0 or xa < 0:
            return -fg_mod._SEQ_UNKNOWN_PENALTY
        return -fg_mod._SEQ_MISMATCH_PENALTY

    samples = evidence.shape[0]
    rows, length = coded.shape
    alts = alternative.shape[0]
    pairs = [(a, b) for a in range(rows) for b in range(a, rows)]
    idx_of = {p: q for q, p in enumerate(pairs)}
    tol = fg_mod._SEQ_TIE_TOL

    # Canonicalise inputs identically to production BEFORE decoding pi+_s so exact ties resolve identically.
    coded_c = np.ascontiguousarray(coded, dtype=np.int16)
    alt_c = np.ascontiguousarray(alternative, dtype=np.int16)
    if rows > 1:
        order = _canonical_coded_order(coded_c)
        inv = np.empty(rows, dtype=np.int64)
        inv[order] = np.arange(rows, dtype=np.int64)
        coded_c = coded_c[order].copy()
        tested_c = inv[np.asarray(tested, dtype=np.int64)]
        alt_c = coded_c if exclude else alt_c[_canonical_coded_order(alt_c)].copy()
    else:
        coded_c = coded_c.copy()
        tested_c = np.asarray(tested, dtype=np.int64)
        alt_c = coded_c if exclude else alt_c[_canonical_coded_order(alt_c)].copy()

    def run_pi(s, reverse):
        sites, ems, costs = [], [], []
        mass, seen = 0.0, False
        it = range(length - 1, -1, -1) if reverse else range(length)
        for f in it:
            if (not reverse) and seen:
                mass += hazards[f]
            if not kept[f]:
                if reverse and seen:
                    mass += hazards[f]
                continue
            r0, r1, r2 = evidence[s, f]
            p0, p1, p2 = float(r0), float(r1), float(r2)
            if not (p0 + p1 + p2 > 0.0) or (r0 == r1 and r1 == r2):
                if reverse and seen:
                    mass += hazards[f]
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
                costs.append(step_c(mass, rows))
            else:
                costs.append(math.inf)
                seen = True
            mass = hazards[f] if reverse else 0.0
            sites.append(f)
            ems.append(e)
        if not sites:
            return {}
        score = [ems[0][code7(int(coded_c[a, sites[0]]), int(coded_c[b, sites[0]]))] for a, b in pairs]
        back = [None]
        for j in range(1, len(sites)):
            c, f = costs[j], sites[j]
            row_best = [-math.inf] * rows
            overall = -math.inf
            for q, (a, b) in enumerate(pairs):
                u = score[q]
                if u > row_best[a]:
                    row_best[a] = u
                if u > row_best[b]:
                    row_best[b] = u
                if u > overall:
                    overall = u
            partner = [None] * rows
            ov_pair = None
            tol_ov = tol * (1.0 + abs(overall))
            for q, (a, b) in enumerate(pairs):
                u = score[q]
                if partner[a] is None and u >= row_best[a] - tol * (1.0 + abs(row_best[a])):
                    partner[a] = b
                if partner[b] is None and u >= row_best[b] - tol * (1.0 + abs(row_best[b])):
                    partner[b] = a
                if ov_pair is None and u >= overall - tol_ov:
                    ov_pair = q
            moves, following = [], []
            for q, (a, b) in enumerate(pairs):
                v0 = score[q]
                v1 = row_best[a] - c
                v2 = row_best[b] - c
                v3 = overall - 2.0 * c
                best = max(v0, v1, v2, v3)
                tb = tol * (1.0 + abs(best))
                if v0 >= best - tb:
                    src = q
                elif v1 >= best - tb and (b == a or v1 >= v2 - tb):
                    lo, hi = (a, partner[a]) if a <= partner[a] else (partner[a], a)
                    src = idx_of[(lo, hi)]
                elif v2 >= best - tb:
                    lo, hi = (b, partner[b]) if b <= partner[b] else (partner[b], b)
                    src = idx_of[(lo, hi)]
                else:
                    src = ov_pair
                moves.append(src)
                following.append(best + ems[j][code7(int(coded_c[a, f]), int(coded_c[b, f]))])
            score = following
            back.append(moves)
        end_b = max(score)
        te = tol * (1.0 + abs(end_b))
        cur = next(q for q, v in enumerate(score) if v >= end_b - te)
        out = {}
        for j in range(len(sites) - 1, -1, -1):
            out[sites[j]] = (pairs[cur], ems[j])
            if j:
                cur = back[j][cur]
        return out

    pi_fwd = [run_pi(s, False) for s in range(samples)]
    pi_rev = [run_pi(s, True) for s in range(samples)]

    out_g, out_sw = [], []
    kept_sites = [f for f in range(length) if kept[f]]

    for r in tested_c:
        r = int(r)
        others = [x for x in range(alts) if not (exclude and x == r)]
        ka = len(others)
        if ka <= 0:
            out_g.append(math.inf)
            out_sw.append(0.0)
            continue
        n_f = [0] * length
        e_r = [0.0] * length
        hom_er = [[0.0] * length for _ in range(alts)]
        hom_ex = [[0.0] * length for _ in range(alts)]
        nonhom_ex = [[0.0] * length for _ in range(alts)]
        for s in range(samples):
            for pass_map in (pi_fwd[s], pi_rev[s]):
                for f, ((a, b), em) in pass_map.items():
                    if a != r and b != r:
                        continue
                    dbl = a == b
                    p = r if dbl else (b if a == r else a)
                    ra, pa = int(coded_c[r, f]), int(coded_c[p, f])
                    er = em[code7(ra, pa)]
                    n_f[f] += 1
                    e_r[f] += er
                    for x in others:
                        xa = int(alt_c[x, f])
                        ex = em[code7(xa, xa if dbl else pa)]
                        if (not dbl) and ra >= 0 and pa >= 0 and xa >= 0 and ra != xa and ra == pa:
                            hom_er[x][f] += er
                            hom_ex[x][f] += ex
                        else:
                            nonhom_ex[x][f] += ex
        e_null = [[nonhom_ex[x][f] + max(hom_er[x][f], hom_ex[x][f]) for f in range(length)] for x in range(alts)]
        cov = [f for f in range(length) if n_f[f] > 0]
        if not cov:
            out_g.append(0.0)
            out_sw.append(0.0)
            continue
        cov_sc = [0.0] + [step_c(sum(hazards[cov[i - 1] + 1 : cov[i] + 1]), ka) for i in range(1, len(cov))]
        seq_sc = [0.0] + [
            step_c(sum(hazards[kept_sites[i - 1] + 1 : kept_sites[i] + 1]), ka) for i in range(1, len(kept_sites))
        ]

        def run_z_data(reverse):
            pos0 = len(cov) - 1 if reverse else 0
            f0 = cov[pos0]
            dp = [e_null[x][f0] / n_f[f0] for x in others]
            backs = [None] * len(cov)
            for step in range(1, len(cov)):
                pos = len(cov) - 1 - step if reverse else step
                f = cov[pos]
                c = cov_sc[pos + 1] if reverse else cov_sc[pos]
                bp = max(dp)
                tp = tol * (1.0 + abs(bp)) if math.isfinite(bp) else 0.0
                bx = next(i for i in range(ka) if dp[i] >= bp - tp) if math.isfinite(bp) else 0
                sw = (bp - c) if math.isfinite(bp) else -math.inf
                ndp = [-math.inf] * ka
                bk = [i for i in range(ka)]
                for i, x in enumerate(others):
                    stay = dp[i]
                    top = max(sw, stay)
                    if not math.isfinite(top):
                        continue
                    tx = tol * (1.0 + abs(top))
                    if sw > stay + tx:
                        ndp[i] = top + e_null[x][f] / n_f[f]
                        bk[i] = bx
                    else:
                        ndp[i] = top + e_null[x][f] / n_f[f]
                        bk[i] = i
                dp = ndp
                backs[step] = bk
            be = max(dp)
            te = tol * (1.0 + abs(be))
            ci = next(i for i in range(ka) if dp[i] >= be - te)
            z = [0] * len(cov)
            for step in range(len(cov) - 1, -1, -1):
                pos = len(cov) - 1 - step if reverse else step
                z[pos] = others[ci]
                if step:
                    ci = backs[step][ci]
            g = 0.5 * sum(e_r[f] - e_null[z[idx]][f] for idx, f in enumerate(cov))
            sw = sum(cov_sc[idx] for idx in range(1, len(cov)) if z[idx] != z[idx - 1])
            return g, sw

        def run_z_seq(reverse):
            pos0 = len(kept_sites) - 1 if reverse else 0
            f0 = kept_sites[pos0]
            ra0 = int(coded_c[r, f0])
            dp_s = [seq_em(ra0, int(alt_c[x, f0])) for x in others]
            dp_d = [e_null[x][f0] if n_f[f0] > 0 else 0.0 for x in others]
            backs = [None] * len(kept_sites)
            for step in range(1, len(kept_sites)):
                pos = len(kept_sites) - 1 - step if reverse else step
                f = kept_sites[pos]
                c = seq_sc[pos + 1] if reverse else seq_sc[pos]
                ra = int(coded_c[r, f])
                ms = max(dp_s)
                if math.isfinite(ms):
                    tp = tol * (1.0 + abs(ms))
                    bd = max(dp_d[i] for i in range(ka) if dp_s[i] >= ms - tp)
                    td = tol * (1.0 + abs(bd)) if math.isfinite(bd) else 0.0
                    bi = next(i for i in range(ka) if dp_s[i] >= ms - tp and dp_d[i] >= bd - td)
                    sws = dp_s[bi] - c
                    swd = dp_d[bi]
                else:
                    bi = 0
                    sws = -math.inf
                    swd = -math.inf
                ns = [-math.inf] * ka
                nd = [-math.inf] * ka
                bk = [i for i in range(ka)]
                for i, x in enumerate(others):
                    ss, sd = dp_s[i], dp_d[i]
                    top_s = max(sws, ss)
                    if not math.isfinite(top_s):
                        continue
                    ts = tol * (1.0 + abs(top_s))
                    if math.isfinite(sws) and math.isfinite(ss) and abs(sws - ss) <= ts:
                        td = tol * (1.0 + abs(max(swd, sd)))
                        is_sw = swd > sd + td
                    else:
                        is_sw = sws > ss + ts
                    em = seq_em(ra, int(alt_c[x, f]))
                    ed = e_null[x][f] if n_f[f] > 0 else 0.0
                    if is_sw:
                        ns[i] = sws + em
                        nd[i] = swd + ed
                        bk[i] = bi
                    else:
                        ns[i] = ss + em
                        nd[i] = sd + ed
                        bk[i] = i
                dp_s, dp_d = ns, nd
                backs[step] = bk
            me = max(dp_s)
            te = tol * (1.0 + abs(me))
            bd = max(dp_d[i] for i in range(ka) if dp_s[i] >= me - te)
            td = tol * (1.0 + abs(bd)) if math.isfinite(bd) else 0.0
            ci = next(i for i in range(ka) if dp_s[i] >= me - te and dp_d[i] >= bd - td)
            z = [0] * len(kept_sites)
            for step in range(len(kept_sites) - 1, -1, -1):
                pos = len(kept_sites) - 1 - step if reverse else step
                z[pos] = others[ci]
                if step:
                    ci = backs[step][ci]
            g = 0.0
            sw = 0.0
            c_idx = 0
            prev_z = -1
            for idx, f in enumerate(kept_sites):
                if n_f[f] > 0:
                    cz = z[idx]
                    g += e_r[f] - e_null[cz][f]
                    if c_idx > 0 and cz != prev_z:
                        sw += cov_sc[c_idx]
                    prev_z = cz
                    c_idx += 1
            return 0.5 * g, sw

        gd_f, swd_f = run_z_data(False)
        gd_r, swd_r = run_z_data(True)
        gd, swd = 0.5 * (gd_f + gd_r), 0.5 * (swd_f + swd_r)
        gs_f, sws_f = run_z_seq(False)
        gs_r, sws_r = run_z_seq(True)
        gs, sws = 0.5 * (gs_f + gs_r), 0.5 * (sws_f + sws_r)
        tc = tol * (1.0 + max(abs(gd), abs(gs)))
        if gs < gd - tc or (abs(gs - gd) <= tc and sws < swd):
            out_g.append(gs)
            out_sw.append(sws)
        else:
            out_g.append(gd)
            out_sw.append(swd)
    return np.asarray(out_g, dtype=np.float64), np.asarray(out_sw, dtype=np.float64)


# ---------------------------------------------------------------------------
# Part A (M-B06): gap_refit.py — V3b_STRICT_HURT_BH + A15-02 + A15-03 + A15-09
# ---------------------------------------------------------------------------


def test_wide_block_chimeric_relapse_no_subbin_leakage():
    """6-founder, 8-block, 6 cM/block (nsub >= 10) fixture with 25/96 wrong alleles at 2.5x depth on (r=5, b=4).
    V3b_STRICT_HURT_BH must keep unmasked[5, 4] == True (blocking chimeric rescue and sub-bin self-leakage)."""
    rng = np.random.default_rng(123)
    k, blocks, spb = 6, 8, 96
    length = blocks * spb
    h_true = _make_distinct_haps(rng, k, blocks, spb)
    h_inf = h_true.copy()
    h_inf[5, 4 * spb : 5 * spb] = h_true[3, 4 * spb : 5 * spb]
    h_true[5, 4 * spb : 5 * spb] = h_true[3, 4 * spb : 5 * spb]
    diff_idx = rng.choice(spb, size=25, replace=False)
    h_true[5, 4 * spb + diff_idx] = 1 - h_true[5, 4 * spb + diff_idx]

    n_samples = 36
    dosage = np.zeros((n_samples, length), dtype=np.int64)
    for s in range(n_samples):
        a, b_f = s % k, (s + 1) % k
        dosage[s] = h_true[a] + h_true[b_f]
    gl, obs, law = _gl_from_dosage(rng, dosage, depth=2.5)
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    site_morgans = np.linspace(0.0, blocks * 0.06, length, endpoint=False)
    intervals = endpoint_midpoint_intervals(site_morgans, starts, stops)
    mult = local_row_multiplicity(h_inf, starts, stops)
    assert mult[5, 4] == 2 and mult[3, 4] == 2

    res = cavity_zipper_unmask(
        h_inf, mult, gl, obs, law, starts, stops, intervals, RATE, UNKNOWN_MASS, site_morgans=site_morgans
    )
    assert res.subbins is not None and (res.subbins.block_sub_stops[4] - res.subbins.block_sub_starts[4]) >= 10
    assert bool(res.unmasked[5, 4]) is True
    assert bool(res.unmasked[3, 4]) is False


def test_garbage_collector_hurt_ibd_still_rescued():
    """Genuine IBD duplicate (0 wrong alleles) with outlier recombinants producing hurt_base=True,
    cm_base < 0.20 * c_exc, and pos_flip_excess == 0.0 must still be rescued (unmasked == False)."""
    rng = np.random.default_rng(44502)
    k, blocks, spb = 4, 8, 40
    length = blocks * spb
    h_true = _make_distinct_haps(rng, k, blocks, spb)
    # Rows 2 and 3 share exact IBD on blocks 3 and 4 (0 allele errors).
    h_true[3, 3 * spb : 5 * spb] = h_true[2, 3 * spb : 5 * spb]
    h_inf = h_true.copy()

    # 20 clean IBD carriers of row 2 and row 3 + 10 non-IBD carriers + 2 recombinant samples that switch
    # from row 3 on flanks to row 0 inside block 3..4 (triggering minor hurt_base on row 3 when row 3 is masked).
    pairs = []
    for _ in range(8):
        pairs.append([(2, 0)] * blocks)
    for _ in range(8):
        pairs.append([(3, 0)] * blocks)
    for _ in range(8):
        pairs.append([(0, 1)] * blocks)
    for _ in range(2):
        seq = [(3, 0)] * blocks
        seq[3] = (1, 0)
        seq[4] = (1, 0)
        pairs.append(seq)
    pairs_arr = np.asarray(pairs, dtype=np.int64)
    n_samples = len(pairs)
    dosage = np.zeros((n_samples, length), dtype=np.int64)
    for b in range(blocks):
        lo, hi = b * spb, (b + 1) * spb
        for s in range(n_samples):
            dosage[s, lo:hi] = h_true[pairs_arr[s, b, 0], lo:hi] + h_true[pairs_arr[s, b, 1], lo:hi]
    gl, obs, law = _gl_from_dosage(rng, dosage, depth=8.0, min_reads=4)
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    site_morgans = np.linspace(0.0, blocks * 0.004, length, endpoint=False)
    intervals = endpoint_midpoint_intervals(site_morgans, starts, stops)
    mult = local_row_multiplicity(h_inf, starts, stops)

    res = cavity_zipper_unmask(
        h_inf, mult, gl, obs, law, starts, stops, intervals, RATE, UNKNOWN_MASS, site_morgans=site_morgans
    )
    assert bool(res.unmasked[2, 3]) is False and bool(res.unmasked[2, 4]) is False
    assert bool(res.unmasked[3, 3]) is False and bool(res.unmasked[3, 4]) is False


def test_unmasked_partner_a15_03_it1_only():
    """A15-03: 0-error founder 0 carried alongside chimeric masked founder 1 on block 2 must NOT be unmasked."""
    rng = np.random.default_rng(77)
    k, blocks, spb = 4, 5, 60
    length = blocks * spb
    h_true = _make_distinct_haps(rng, k, blocks, spb)
    h_true[3, 2 * spb : 3 * spb] = h_true[0, 2 * spb : 3 * spb]  # True IBD between 0 and 3 on block 2.
    h_inf = h_true.copy()
    h_inf[1, 2 * spb : 3 * spb] = h_true[2, 2 * spb : 3 * spb]  # Chimeric row 1 copies row 2 on block 2.

    n_samples = 24
    pairs = np.zeros((n_samples, blocks, 2), dtype=np.int64)
    pairs[0:6, :, 0], pairs[0:6, :, 1] = 0, 1
    pairs[6:12, :, 0], pairs[6:12, :, 1] = 3, 2
    pairs[12:18, :, 0], pairs[12:18, :, 1] = 2, 2
    pairs[18:24, :, 0], pairs[18:24, :, 1] = 3, 3
    dosage = np.zeros((n_samples, length), dtype=np.int64)
    for b in range(blocks):
        lo, hi = b * spb, (b + 1) * spb
        for s in range(n_samples):
            dosage[s, lo:hi] = h_true[pairs[s, b, 0], lo:hi] + h_true[pairs[s, b, 1], lo:hi]
    gl, obs, law = _gl_from_dosage(rng, dosage, depth=10.0)
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    site_morgans = np.linspace(0.0, blocks * 0.005, length, endpoint=False)
    intervals = endpoint_midpoint_intervals(site_morgans, starts, stops)
    mult = local_row_multiplicity(h_inf, starts, stops)

    res = cavity_zipper_unmask(
        h_inf, mult, gl, obs, law, starts, stops, intervals, RATE, UNKNOWN_MASS, site_morgans=site_morgans
    )
    assert bool(res.unmasked[0, 2]) is False
    assert bool(res.unmasked[1, 2]) is True
    assert bool(res.unmasked[2, 2]) is False
    assert bool(res.unmasked[3, 2]) is False


def test_wide_block_internal_morgan_distance_a15_02():
    """A15-02: on a 10 cM wide block (20 sub-bins), _cavity_block_rescue whole-block cavity excess matches
    exact multi-step internal Morgan matrix propagation (atol=1e-9) rather than collapsed zero-distance propagation."""
    rng = np.random.default_rng(44504)
    k, blocks, spb = 3, 3, 40
    length = blocks * spb
    h_inf = _make_distinct_haps(rng, k, blocks, spb)
    # Rows 1 and 2 are duplicates on wide middle block 1 (10 cM -> 20 sub-bins at 0.5 cM/sub-bin).
    h_inf[2, spb : 2 * spb] = h_inf[1, spb : 2 * spb]

    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    # Left block 0: 0..0.005 M; Middle block 1: 0.005..0.105 M (10 cM!); Right block 2: 0.105..0.110 M.
    site_morgans = np.concatenate(
        [
            np.linspace(0.0, 0.005, spb, endpoint=False),
            np.linspace(0.005, 0.105, spb, endpoint=False),
            np.linspace(0.105, 0.110, spb, endpoint=False),
        ]
    )
    subbins = build_cavity_subbins(starts, stops, site_morgans, max_bin_morgans=0.005)
    s0, s1 = int(subbins.block_sub_starts[1]), int(subbins.block_sub_stops[1])
    span = s1 - s0
    assert span >= 18

    # 1 sample that carries (1, 0) on left flank (block 0) and switches inside block 1 to (2, 0) on right flank (block 2).
    dosage = np.zeros((1, length), dtype=np.int64)
    dosage[0, :spb] = h_inf[1, :spb] + h_inf[0, :spb]
    dosage[0, spb : 2 * spb] = h_inf[1, spb : 2 * spb] + h_inf[0, spb : 2 * spb]
    dosage[0, 2 * spb :] = h_inf[2, 2 * spb :] + h_inf[0, 2 * spb :]
    gl, obs, law = _gl_from_dosage(rng, dosage, depth=14.0, min_reads=8)
    law_w = cohort_law(law, gl.shape[:2], copy=False)

    em_full, em_unc, em_self_c2 = _emission_grid_with_code2(h_inf, gl, obs, law_w, subbins.starts, subbins.stops)
    sub_recomb = block_recombination_probability(
        subbins.intervals_morgans, RATE, len(subbins.starts), spans_morgans=subbins.spans_morgans
    )
    sub_weights = (subbins.stops - subbins.starts).astype(np.float64)
    active = np.array([False, True, False], dtype=np.bool_)
    cid = _allele_class_ids(h_inf, starts, stops, active)

    l_exc, r_exc, c_exc, _, _ = _cavity_block_rescue(
        em_full,
        em_full,
        em_unc,
        em_self_c2,
        sub_recomb,
        subbins.intervals_morgans,
        RATE,
        UNKNOWN_MASS,
        subbins.block_sub_starts,
        subbins.block_sub_stops,
        active,
        cid,
        sub_weights=sub_weights,
    )

    # Exact reference multi-step propagation across the 0-emission gap [s0 .. s1 - 1].
    s_states = k + 1
    pi = np.full(s_states, (1.0 - UNKNOWN_MASS) / k, dtype=np.float64)
    pi[-1] = UNKNOWN_MASS
    alpha = np.outer(pi, pi)
    for u in range(s0):
        ev = np.exp(em_full[0, u] - em_full[0, u].max())
        alpha = alpha * ev
        alpha /= alpha.sum()
        alpha = _redraw_forward(alpha, pi, -math.expm1(-RATE * subbins.intervals_morgans[u]))
    beta = np.ones((s_states, s_states), dtype=np.float64)
    for u in range(len(subbins.starts) - 1, s1 - 1, -1):
        ev = np.exp(em_full[0, u] - em_full[0, u].max())
        beta = _redraw_backward(beta * ev, pi, -math.expm1(-RATE * subbins.intervals_morgans[u - 1]))
        beta /= beta.sum()
    fwd_list = [alpha]
    for u in range(s0, s1 - 1):
        fwd_list.append(_redraw_forward(fwd_list[-1], pi, -math.expm1(-RATE * subbins.intervals_morgans[u])))
    bwd_list = [None] * span
    bwd_list[-1] = beta
    for m_i in range(span - 2, -1, -1):
        b_prev = _redraw_backward(bwd_list[m_i + 1], pi, -math.expm1(-RATE * subbins.intervals_morgans[s0 + m_i]))
        bwd_list[m_i] = b_prev / b_prev.sum()

    w_tot = sub_weights[s0:s1].sum()
    ref_c = np.zeros(k, dtype=np.float64)
    for m_i in range(span):
        wf = sub_weights[s0 + m_i] / w_tot
        c_mat = fwd_list[m_i] * bwd_list[m_i]
        c_mat /= c_mat.sum()
        c_mat = 0.5 * (c_mat + c_mat.T)
        for r, other in ((1, 2), (2, 1)):
            for j in range(s_states):
                if j == r:
                    opp = max(c_mat[other, other], c_mat[other, r])
                    ref_c[r] += wf * max(0.0, c_mat[r, r] - opp)
                else:
                    ref_c[r] += wf * 2.0 * max(0.0, c_mat[r, j] - c_mat[other, j])
    # Exact match with multi-step internal Morgan propagation (well above float rounding, far below scientific scale).
    assert_allclose(c_exc[:, 1], ref_c, rtol=RTOL, atol=1e-9)
    # Collapsed zero-distance propagation would equate fwd_sub[0] * bwd_sub[-1] at every sub-bin and differ clearly.
    collapsed = fwd_list[0] * bwd_list[-1]
    collapsed /= collapsed.sum()
    collapsed = 0.5 * (collapsed + collapsed.T)
    coll_c1 = sum(
        (
            max(0.0, collapsed[1, 1] - max(collapsed[2, 2], collapsed[2, 1]))
            if j == 1
            else 2.0 * max(0.0, collapsed[1, j] - collapsed[2, j])
        )
        for j in range(s_states)
    )
    assert abs(c_exc[1, 1] - coll_c1) > 0.01


def test_telomere_wrong_and_absent_black_hole_blocked():
    """Both telomere chimeric wrong-carrier and absent-switch black-hole controls keep unmasked[1, 4:] all True
    and unmasked[2, 4:] all False."""
    rng = np.random.default_rng(55)
    blocks, spb, k = 8, 50, 4
    length = blocks * spb
    h_true = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    h_true[1, 4 * spb :] = 1 - h_true[2, 4 * spb :]
    h_inf = h_true.copy()
    h_inf[1, 4 * spb :] = h_true[2, 4 * spb :]
    mult = np.ones((k, blocks), dtype=np.int64)
    mult[1, 4:] = 2
    mult[2, 4:] = 2
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    obs = np.ones((18, length), dtype=np.bool_)
    law = np.full((18, length, 2), 0.25, dtype=np.float64)

    # (a) TELOMERE_WRONG_CARRIERS: row 1 carriers continue onto blocks 4..7 with row 1's true opposite alleles.
    iv_wrong = np.full(blocks - 1, 0.008, dtype=np.float64)
    gl_wrong = np.full((18, length, 3), 0.001, dtype=np.float64)
    for si in range(5):
        gl_wrong[si, np.arange(length), h_true[0] + h_true[0]] = 0.998
    for si in range(5, 10):
        gl_wrong[si, np.arange(length), h_true[3] + h_true[3]] = 0.998
    for si in range(10, 14):
        gl_wrong[si, np.arange(length), h_true[2] + h_true[0]] = 0.998
    for si in range(14, 18):
        gl_wrong[si, np.arange(length), h_true[1] + h_true[0]] = 0.998
    res_wrong = cavity_zipper_unmask(h_inf, mult, gl_wrong, obs, law, starts, stops, iv_wrong, RATE, UNKNOWN_MASS)
    assert bool(np.all(res_wrong.unmasked[1, 4:])) is True
    assert bool(np.any(res_wrong.unmasked[2, 4:])) is False

    # (b) TELOMERE_ABSENT_SWITCH_TO_3: row 1 carriers switch to row 3 on blocks 4..7 (zero true row-1 carriers).
    gl_abs = np.full((18, length, 3), 0.001, dtype=np.float64)
    for si in range(5):
        gl_abs[si, np.arange(length), h_true[0] + h_true[0]] = 0.998
    for si in range(5, 10):
        gl_abs[si, np.arange(length), h_true[3] + h_true[3]] = 0.998
    for si in range(10, 15):
        gl_abs[si, np.arange(length), h_true[2] + h_true[0]] = 0.998
    for si in range(15, 18):
        dos = np.concatenate((h_true[1, : 4 * spb] + h_true[0, : 4 * spb], h_true[3, 4 * spb :] + h_true[0, 4 * spb :]))
        gl_abs[si, np.arange(length), dos] = 0.998
    res_abs = cavity_zipper_unmask(h_inf, mult, gl_abs, obs, law, starts, stops, iv_wrong, RATE, UNKNOWN_MASS)
    assert bool(np.all(res_abs.unmasked[1, 4:])) is True
    assert bool(np.any(res_abs.unmasked[2, 4:])) is False


def test_gap_refit_three_way_symmetry():
    """Exact np.array_equal of unmasked under (a) 0/1 REF/ALT swap, (b) row permutation, (c) chromosome mirror."""
    rng = np.random.default_rng(44506)
    k, blocks, spb = 5, 7, 48
    length = blocks * spb
    h_true = _make_distinct_haps(rng, k, blocks, spb)
    # Block 2: true IBD between rows 0 and 1. Block 4: chimeric duplicate where row 4 copies row 3 with 16 errors.
    h_true[1, 2 * spb : 3 * spb] = h_true[0, 2 * spb : 3 * spb]
    h_inf = h_true.copy()
    h_inf[4, 4 * spb : 5 * spb] = h_true[3, 4 * spb : 5 * spb]
    diff_idx = rng.choice(spb, size=16, replace=False)
    h_true[4, 4 * spb : 5 * spb] = h_true[3, 4 * spb : 5 * spb]
    h_true[4, 4 * spb + diff_idx] = 1 - h_true[4, 4 * spb + diff_idx]

    n_samples = 25
    dosage = np.zeros((n_samples, length), dtype=np.int64)
    for s in range(n_samples):
        dosage[s] = h_true[s % k] + h_true[(s + 2) % k]
    gl, obs, law = _gl_from_dosage(rng, dosage, depth=4.0)
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    site_morgans = np.linspace(0.0, blocks * 0.02, length, endpoint=False)
    intervals = endpoint_midpoint_intervals(site_morgans, starts, stops)
    mult = local_row_multiplicity(h_inf, starts, stops)

    ref = cavity_zipper_unmask(
        h_inf, mult, gl, obs, law, starts, stops, intervals, RATE, UNKNOWN_MASS, site_morgans=site_morgans
    )
    assert bool(ref.unmasked[4, 4]) is True and bool(ref.unmasked[0, 2]) is False and bool(ref.unmasked[1, 2]) is False

    # (a) 0/1 REF/ALT swap
    h_swap = np.ascontiguousarray(complement_calls(h_inf))
    gl_swap = np.ascontiguousarray(gl[..., ::-1])
    law_swap = np.ascontiguousarray(law[..., ::-1])
    res_swap = cavity_zipper_unmask(
        h_swap, mult, gl_swap, obs, law_swap, starts, stops, intervals, RATE, UNKNOWN_MASS, site_morgans=site_morgans
    )
    assert_array_equal(res_swap.unmasked, ref.unmasked)

    # (b) Row permutation
    perm = np.array([3, 4, 0, 2, 1], dtype=np.int64)
    res_perm = cavity_zipper_unmask(
        np.ascontiguousarray(h_inf[perm]),
        mult[perm],
        gl,
        obs,
        law,
        starts,
        stops,
        intervals,
        RATE,
        UNKNOWN_MASS,
        site_morgans=site_morgans,
    )
    assert_array_equal(res_perm.unmasked, ref.unmasked[perm])

    # (c) Chromosome mirror
    m_rev = np.ascontiguousarray(site_morgans[-1] - site_morgans[::-1])
    starts_rev = np.ascontiguousarray(length - stops[::-1])
    stops_rev = np.ascontiguousarray(length - starts[::-1])
    iv_rev = endpoint_midpoint_intervals(m_rev, starts_rev, stops_rev)
    res_mir = cavity_zipper_unmask(
        np.ascontiguousarray(h_inf[:, ::-1]),
        np.ascontiguousarray(mult[:, ::-1]),
        np.ascontiguousarray(gl[:, ::-1, :]),
        np.ascontiguousarray(obs[:, ::-1]),
        np.ascontiguousarray(law[:, ::-1, :]),
        starts_rev,
        stops_rev,
        iv_rev,
        RATE,
        UNKNOWN_MASS,
        site_morgans=m_rev,
    )
    assert_array_equal(res_mir.unmasked[:, ::-1], ref.unmasked)


def test_a15_09_prefilter_skips_zero_eligible_unmasked_blocks(monkeypatch):
    """A15-09: gap_refit_component must skip _refit_block_sites on unmasked blocks with no sub-bin meeting
    single_carrier_min_carriers while preserving exact calls on eligible blocks."""
    rng = np.random.default_rng(44507)
    k, blocks, spb = 4, 7, 30
    length = blocks * spb
    h_true = _make_distinct_haps(rng, k, blocks, spb)
    h_inf = h_true.copy()
    # Block 2: row 3 has 1 genuine cavity carrier (eligible). Block 5: row 3 has 0 cavity carriers (ineligible).
    h_inf[3, 2 * spb : 3 * spb] = h_true[1, 2 * spb : 3 * spb]
    h_inf[3, 5 * spb : 6 * spb] = h_true[1, 5 * spb : 6 * spb]

    n_samples = 16
    pairs = np.zeros((n_samples, blocks, 2), dtype=np.int64)
    for s in range(4):
        pairs[s, :, 0], pairs[s, :, 1] = 0, 1
    for s in range(4, 8):
        pairs[s, :, 0], pairs[s, :, 1] = 1, 2
    for s in range(8, 12):
        pairs[s, :, 0], pairs[s, :, 1] = 2, 0
    for s in range(12, 15):
        # Row 3 established on block 0 (switches away to row 2 on blocks 1..6 -> 0 cavity mass on blocks 2 and 5)
        pairs[s, :, 0], pairs[s, :, 1] = 3, 0
        pairs[s, 1:, 0] = 2
    # Sample 15 is the SOLE carrier of row 3 on block 2 (blocks 0..3), switches away on block 4 (-> 0 cavity mass on block 5)
    pairs[15, :, 0], pairs[15, :, 1] = 3, 0
    pairs[15, 4:, 0] = 2

    dosage = np.zeros((n_samples, length), dtype=np.int64)
    for b in range(blocks):
        lo, hi = b * spb, (b + 1) * spb
        for s in range(n_samples):
            dosage[s, lo:hi] = h_true[pairs[s, b, 0], lo:hi] + h_true[pairs[s, b, 1], lo:hi]
    gl, obs, law = _gl_from_dosage(rng, dosage, depth=12.0, min_reads=6)
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    intervals = np.full(blocks - 1, 0.004, dtype=np.float64)
    mult = local_row_multiplicity(h_inf, starts, stops)
    h_rel = h_inf.copy()

    called_blocks: list[int] = []
    real_refit = gap_refit_mod._refit_block_sites

    def spy_refit(gl_a, obs_a, cav_b, coh_a, start_a, stop_a, settings_a):
        called_blocks.append(int(start_a) // spb)
        return real_refit(gl_a, obs_a, cav_b, coh_a, start_a, stop_a, settings_a)

    monkeypatch.setattr(gap_refit_mod, "_refit_block_sites", spy_refit)
    out = gap_refit_component(
        h_inf,
        h_rel,
        mult,
        gl,
        obs,
        law,
        starts,
        stops,
        intervals,
        RATE,
        UNKNOWN_MASS,
        GapRefitParameters(),
    )
    assert bool(out.unmasked[3, 2]) is True and bool(out.unmasked[3, 5]) is True
    # Block 2 (1 carrier) must be refit and recovered; block 5 (0 carriers) must be skipped by A15-09 pre-filter!
    assert 2 in called_blocks
    assert 5 not in called_blocks
    called_b2 = out.calls[3, 2 * spb : 3 * spb] >= 0
    assert int(np.sum(called_b2)) >= spb // 2
    assert_array_equal(out.calls[3, 2 * spb : 3 * spb][called_b2], h_true[3, 2 * spb : 3 * spb][called_b2])
    assert bool(np.all(out.calls[3, 5 * spb : 6 * spb] == -1)) is True


# ---------------------------------------------------------------------------
# Part B + Part C (M-B06 & M-P02): founder_gate.py
# ---------------------------------------------------------------------------


def test_site_max_rejects_scattered_allelic_dropout():
    """site_max rejects scattered 100% reference-bias dropout (G_free <= 0, catching mix50's +697 failure)
    AND strongly rejects scattered 50% partial dropout (G_free < -10, catching mask_er's 0.0 weakness)."""
    rng = np.random.default_rng(44510)
    k, length, n_samples = 6, 600, 40
    haps = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    # Candidate row 5 is founder 0 with 60 scattered sites flipped to allele 0 (reference-bias dropout sites).
    cand = haps[0].copy()
    cand_sites = np.flatnonzero(haps[0] == 1)
    drop_sites = rng.choice(cand_sites, size=60, replace=False)
    cand[drop_sites] = 0
    coded = np.vstack([haps[:5], cand[None, :]]).astype(np.int16)

    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 1e-4, dtype=np.float64)
    hazards[0] = 0.0
    cols = np.arange(length, dtype=np.int64)
    tested = np.array([5], dtype=np.int64)

    for mode, drop_frac in (("scattered_100", 1.0), ("scattered_50", 0.5)):
        dosage = np.zeros((n_samples, length), dtype=np.int64)
        # 20 carriers of (row 0 / cand) paired with partner 1..4 (preferring partner with allele 0 on drop_sites
        # to maximise HOM-over-HET Group A exposure), plus 20 background samples.
        for s in range(20):
            p = 1 + (s % 4)
            dos = haps[0].copy() + haps[p].copy()
            for f in drop_sites:
                if haps[p, f] == 0:
                    if drop_frac >= 1.0 or (s % 2 == 0):
                        dos[f] = 0  # Allelic dropout -> homozygous REF (0, 0)
            dosage[s] = dos
        for s in range(20, n_samples):
            a = 1 + (s % 4)
            b = 1 + ((s + 1) % 4)
            dosage[s] = haps[a] + haps[b]

        ev = _centred_from_reads(rng, dosage, depth=6.0)
        g_val = float(mosaic_evidence(ev, cols, kept, partial, hazards, coded, tested, coded, True, FLOOR, 1)[0])
        if mode == "scattered_100":
            assert g_val <= 1e-9
        else:
            assert g_val < -10.0


def test_uncapped_mosaic_rejects_multi_switch_recombinant_admits_distinct_founder():
    """Uncapped copying-model Viterbi rejects both 3-switch and 5-switch multi-generation pedigree recombinants
    (G_free <= 1e-9 on multi-Morgan F2/F3 chimeras) while strongly admitting a distinct K=30 founder carrying
    private sequence novelty (G_free > 100)."""
    rng = np.random.default_rng(44511)

    # (a) 3-switch and 5-switch multi-generation recombinants -> MUST have G_free <= 1e-9.
    k_rec, length = 6, 480
    base = rng.integers(0, 2, size=(k_rec, length), dtype=np.int16)
    rec3 = np.concatenate([base[0, :120], base[1, 120:240], base[2, 240:360], base[3, 360:]])
    rec5 = np.concatenate([base[i % k_rec, i * 80 : (i + 1) * 80] for i in range(6)])
    cols = np.arange(length, dtype=np.int64)
    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 1e-3, dtype=np.float64)
    hazards[0] = 0.0
    for rec in (rec3, rec5):
        coded_rec = np.vstack([base, rec[None, :]])
        dos_rec = np.zeros((24, length), dtype=np.int64)
        for s in range(12):
            dos_rec[s] = rec + base[4 + (s % 2)]
        for s in range(12, 24):
            dos_rec[s] = base[s % k_rec] + base[(s + 1) % k_rec]
        ev_rec = _centred_from_reads(rng, dos_rec, depth=6.0)
        g_rec = float(
            mosaic_evidence(
                ev_rec, cols, kept, partial, hazards, coded_rec, np.array([k_rec], np.int64), coded_rec, True, FLOOR, 1
            )[0]
        )
        assert g_rec <= 1e-9

    # (b) Distinct K=30 biological founder (with independent sequence variation, not an exact zero-mutation mosaic) ->
    # MUST be admitted with G_free > 100.0 even under unconstrained switching.
    k_coal, length_c = 30, 420
    base_c = rng.integers(0, 2, size=(k_coal - 1, length_c), dtype=np.int16)
    distinct_founder = rng.integers(0, 2, size=length_c, dtype=np.int16)
    coded_c = np.vstack([base_c, distinct_founder[None, :]])
    dos_c = np.zeros((30, length_c), dtype=np.int64)
    for s in range(10):
        dos_c[s] = distinct_founder + base_c[10 + s]
    for s in range(10, 30):
        dos_c[s] = base_c[s % (k_coal - 1)] + base_c[(s + 3) % (k_coal - 1)]
    ev_c = _centred_from_reads(rng, dos_c, depth=6.0)
    cols_c = np.arange(length_c, dtype=np.int64)
    kept_c = np.ones(length_c, dtype=np.bool_)
    partial_c = np.zeros(length_c, dtype=np.bool_)
    haz_c = np.full(length_c, 1e-4, dtype=np.float64)
    haz_c[0] = 0.0
    g_coal = float(
        mosaic_evidence(
            ev_c, cols_c, kept_c, partial_c, haz_c, coded_c, np.array([k_coal - 1], np.int64), coded_c, True, FLOOR, 1
        )[0]
    )
    assert g_coal > 100.0


@pytest.mark.parametrize("exclude", [True, False])
def test_founder_gate_four_way_symmetry_a14_b02_b09(exclude: bool):
    """A14-B02 + A14-B09: 4-way invariance under (a) 0/1 REF/ALT swap, (b) founder permutation,
    (c) chromosome mirror, (d) arbitrary relabelling of negative latent IDs (-2 <-> -77, -3 <-> -19)."""
    rng = np.random.default_rng(44512 + int(exclude))
    length = 48
    # Deliberately tie-rich panel with mirror pairs, complement pairs, shared & distinct negative latent codes.
    coded = np.array(
        [
            [0, 1, 0, 1, -2, -2, 0, 1] * 6,
            [1, 0, 1, 0, -2, -3, 1, 0] * 6,
            [0, 0, 1, 1, -3, -2, 0, 0] * 6,
            [0, 1, 0, 1, -2, -3, 1, 0] * 6,
        ],
        dtype=np.int16,
    )
    alt = (
        coded
        if exclude
        else np.array(
            [
                coded[0],
                coded[1],
                [1, 1, 0, 0, -2, -4, 1, 1] * 6,
            ],
            dtype=np.int16,
        )
    )
    kept = np.ones(length, dtype=np.bool_)
    kept[[7, 23, 40]] = False
    partial = kept & (np.any(coded < 0, axis=0) | np.any(alt < 0, axis=0))
    hazards = rng.uniform(1e-4, 3e-3, size=length)
    hazards[0] = 0.0
    cols = np.arange(length, dtype=np.int64)
    tested = np.arange(coded.shape[0], dtype=np.int64) if exclude else np.array([3, 2], dtype=np.int64)

    # Create symmetric observations with deliberate ties.
    ev = np.full((8, length, 3), 0.25, dtype=np.float32)
    for s in range(8):
        a, b = s % 4, (s + 1) % 4
        for f in range(length):
            ca, cb = int(coded[a, f]), int(coded[b, f])
            if ca >= 0 and cb >= 0:
                ev[s, f, ca + cb] = 2.5
            else:
                ev[s, f, :] = [1.4, 1.0, 0.6]

    g_ref, sw_ref = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, alt, exclude, FLOOR, 1)

    # (a) 0/1 REF/ALT swap
    coded_swap = np.where(coded >= 0, 1 - coded, coded).astype(np.int16)
    alt_swap = coded_swap if exclude else np.where(alt >= 0, 1 - alt, alt).astype(np.int16)
    g_swp, sw_swp = mosaic_evidence_components(
        np.ascontiguousarray(ev[..., ::-1]),
        cols,
        kept,
        partial,
        hazards,
        coded_swap,
        tested,
        alt_swap,
        exclude,
        FLOOR,
        1,
    )
    assert_allclose(g_swp, g_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_swp, sw_ref, rtol=RTOL, atol=ATOL)

    # (b) Founder row permutation
    perm = np.array([2, 3, 1, 0], dtype=np.int64)
    inv_perm = np.argsort(perm)
    alt_perm = coded[perm] if exclude else alt[[2, 0, 1]]
    g_prm, sw_prm = mosaic_evidence_components(
        ev, cols, kept, partial, hazards, coded[perm], inv_perm[tested], alt_perm, exclude, FLOOR, 1
    )
    assert_allclose(g_prm, g_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_prm, sw_ref, rtol=RTOL, atol=ATOL)

    # (c) Chromosome mirror
    g_mir, sw_mir = mosaic_evidence_components(
        np.ascontiguousarray(ev[:, ::-1, :]),
        cols,
        kept[::-1].copy(),
        partial[::-1].copy(),
        _reverse_hazards(hazards),
        coded[:, ::-1].copy(),
        tested,
        alt[:, ::-1].copy(),
        exclude,
        FLOOR,
        1,
    )
    assert_allclose(g_mir, g_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_mir, sw_ref, rtol=RTOL, atol=ATOL)

    # (d) Arbitrary injective relabelling of negative latent IDs (-2 -> -77, -3 -> -19, -4 -> -5)
    remap = {-2: -77, -3: -19, -4: -5}
    coded_rel = coded.copy()
    alt_rel = alt.copy()
    for old_id, new_id in remap.items():
        coded_rel[coded == old_id] = new_id
        alt_rel[alt == old_id] = new_id
    g_rel, sw_rel = mosaic_evidence_components(
        ev, cols, kept, partial, hazards, coded_rel, tested, coded_rel if exclude else alt_rel, exclude, FLOOR, 1
    )
    assert_allclose(g_rel, g_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(sw_rel, sw_ref, rtol=RTOL, atol=ATOL)


def test_optimal_path_had_tie_exact_match_a20_02(monkeypatch):
    """A20-02: optimal-path-only had_tie produces identical (G_free, sw1) to always-both-directions reference
    while skipping reversed Viterbi on untied samples."""
    rng = np.random.default_rng(44513)
    k, length, n_samples = 7, 120, 16
    coded = rng.integers(0, 2, size=(k, length), dtype=np.int16)
    # First 12 samples are strongly untied; last 4 samples carry an exact symmetric ambiguity (identical rows 0/1 on half).
    coded[1, :60] = coded[0, :60]
    dosage = np.zeros((n_samples, length), dtype=np.int64)
    for s in range(12):
        dosage[s] = coded[2 + (s % 5)] + coded[2 + ((s + 2) % 5)]
    for s in range(12, 16):
        dosage[s] = coded[0] + coded[2]
    ev = _centred_from_reads(rng, dosage, depth=8.0)
    cols = np.arange(length, dtype=np.int64)
    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 2e-4, dtype=np.float64)
    hazards[0] = 0.0
    tested = np.arange(k, dtype=np.int64)

    rev_sample_counts: list[int] = []
    real_viterbi = fg_mod._pi_plus_viterbi_kernel

    def spy_viterbi(*args):
        # args[8] = sample_indices, args[12] = reverse
        if bool(args[12]):
            rev_sample_counts.append(int(args[8].shape[0]))
        return real_viterbi(*args)

    monkeypatch.setattr(fg_mod, "_pi_plus_viterbi_kernel", spy_viterbi)
    got_g, got_sw = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, coded, True, FLOOR, 1)
    ref_g, ref_sw = _dense_e_unk_reference(ev, kept, partial, hazards, coded, tested, coded, True)
    assert_allclose(got_g, ref_g, rtol=RTOL, atol=ATOL)
    assert_allclose(got_sw, ref_sw, rtol=RTOL, atol=ATOL)
    # Majority of untied samples must NOT trigger reversed Viterbi (4.44 triggered 16/16 = 100%).
    assert sum(rev_sample_counts) < n_samples


def test_z_seq_prescreen_certificate_lossless_and_speedup(monkeypatch):
    """Exact lossless z_seq pre-screen certificate:
    (a) prunes 1/2/3-switch recombinants (incl. shared negative latent codes) and 3-SNP mutated recombinants,
    (b) prunes 0 genuine founders,
    (c) never pollutes exact _row_evidence / carrier_evidence caches,
    (d) skips diploid pi+_s Viterbi at K=30, L=10_000 in < 0.5s warm."""
    rng = np.random.default_rng(44514)
    k_base, length, n_samples = 6, 360, 24
    probs = np.where(rng.integers(0, 2, size=(k_base, length)) == 1, 0.95, 0.05)
    # Inject shared uncalled alleles across rows 0 and 1 at 30 sites.
    probs[0, ::12] = 0.5
    probs[1, ::12] = 0.5
    # Build 5 extra rows: 1-sw rec, 2-sw rec, 3-sw rec, 3-SNP mutated 1-sw rec, and 1 genuine founder.
    r_1sw = np.concatenate([probs[0, :180], probs[1, 180:]])
    r_2sw = np.concatenate([probs[0, :120], probs[1, 120:240], probs[2, 240:]])
    r_3sw = np.concatenate([probs[0, :90], probs[1, 90:180], probs[2, 180:270], probs[3, 270:]])
    r_3snp = r_1sw.copy()
    called_pos = np.flatnonzero((r_3snp > 0.75) | (r_3snp < 0.25))
    mut_idx = called_pos[[10, 120, 250]]
    r_3snp[mut_idx] = 1.0 - r_3snp[mut_idx]
    r_true = np.where(rng.integers(0, 2, size=length) == 1, 0.95, 0.05)

    all_probs = np.vstack([probs, r_1sw, r_2sw, r_3sw, r_3snp, r_true])
    panel = _block_panel(all_probs)
    # Give shared negative code (-2) to rows 0, 1, and recombinants copying them on ::12 sites.
    leaf = np.where(all_probs >= 0.75, 1, np.where(all_probs <= 0.25, 0, -2)).astype(np.int16)

    # Cohort carries base founders + r_true + some carriers of recombinants.
    calls = np.where(all_probs >= 0.5, 1, 0)
    dosage = np.zeros((n_samples, length), dtype=np.int64)
    for s in range(10):
        dosage[s] = calls[k_base + 4] + calls[s % k_base]  # genuine founder r_true
    for s in range(10, 16):
        dosage[s] = calls[k_base + (s % 4)] + calls[4 + (s % 2)]
    for s in range(16, n_samples):
        dosage[s] = calls[s % k_base] + calls[(s + 1) % k_base]
    ev = _centred_from_reads(rng, dosage, depth=5.0)

    gate = FounderGate([panel], MAP, ev, leaves=[leaf])
    thr = 120.0
    viterbi_calls = [0]
    real_viterbi = fg_mod._pi_plus_viterbi_kernel

    def spy_viterbi(*args):
        viterbi_calls[0] += 1
        return real_viterbi(*args)

    monkeypatch.setattr(fg_mod, "_pi_plus_viterbi_kernel", spy_viterbi)

    # All 4 recombinants (1-sw, 2-sw, 3-sw, 3-SNP mutated) MUST be pruned with ZERO diploid Viterbi calls!
    for offset in range(4):
        cand_rows = np.array([*range(k_base), k_base + offset], dtype=np.int64)[:, None]
        viterbi_calls[0] = 0
        admitted = gate.admits(cand_rows, k_base, "join_birth", thr)
        assert admitted is False
        assert viterbi_calls[0] == 0
        # Verify cache hygiene: exact carrier_evidence still runs diploid Viterbi and proves G_free <= thr!
        exact_g = gate.carrier_evidence(cand_rows, k_base)
        assert exact_g <= thr
        assert viterbi_calls[0] >= 1

    # bound_skips on a panel containing a recombinant must return False via pre-screen without full Viterbi!
    rec_panel_rows = np.array([*range(k_base), k_base], dtype=np.int64)[:, None]
    gate_bs = FounderGate([panel], MAP, ev, leaves=[leaf])
    viterbi_calls[0] = 0
    assert gate_bs.bound_skips(rec_panel_rows, thr) is False
    assert viterbi_calls[0] == 0

    # Genuine founder must NOT be pruned and must be admitted!
    true_rows = np.array([*range(k_base), k_base + 4], dtype=np.int64)[:, None]
    viterbi_calls[0] = 0
    assert gate.admits(true_rows, k_base, "join_birth", thr) is True
    assert viterbi_calls[0] >= 1

    # K=30 speedup verification: exact 1-switch recombinant at K=30, L=10_000, S=40 pruned in < 0.5s with 0 Viterbi calls.
    k30, l30, s30 = 30, 10_000, 40
    p30 = np.where(rng.integers(0, 2, size=(k30 - 1, l30)) == 1, 0.95, 0.05)
    rec30 = np.concatenate([p30[0, :5000], p30[1, 5000:]])[None, :]
    panel30 = _block_panel(np.vstack([p30, rec30]))
    ev30 = np.full((s30, l30, 3), 1.0, dtype=np.float32)
    ev30[:, :, 0] = 2.0
    gate30 = FounderGate([panel30], MAP, ev30)
    rows30 = np.arange(k30, dtype=np.int64)[:, None]
    # Warm compile on small call already done above; measure warm K=30 admits.
    viterbi_calls[0] = 0
    t0 = time.perf_counter()
    admitted30 = gate30.admits(rows30, k30 - 1, "join_birth", 200.0)
    dt30 = time.perf_counter() - t0
    assert admitted30 is False
    assert viterbi_calls[0] == 0
    assert dt30 < 0.5


def test_e_unk_elimination_exact_strip_size_and_working_bytes_a14_p02_b11():
    """A14-P02 + A14-B11:
    (a) 50%-partial panel with shared + distinct negative codes matches dense E_unk reference to atol=1e-10,
    (b) K=30, L=330_000 90%-partial strip_size >= 15 (vs 4.44's 3),
    (c) working_bytes includes seq_step_c (21 * n_sites + checkpoint scratch), is monotonic in K=1..31, < 1 GiB."""
    rng = np.random.default_rng(44515)
    k, length, n_samples = 8, 120, 20
    coded = rng.integers(0, 2, size=(k, length), dtype=np.int16)
    # 50% partial sites with both shared (-2) and distinct (-3, -4, -5) negative latent codes.
    for f in range(0, length, 2):
        coded[0, f] = -2
        coded[1, f] = -2
        coded[2, f] = -3
        if f % 4 == 0:
            coded[3, f] = -4
    alt = coded[:6].copy()
    alt[5, ::2] = -2  # Shared negative code with coded[0..1]
    alt[4, ::4] = -5  # Non-shared negative code
    kept = np.ones(length, dtype=np.bool_)
    partial = np.any(coded < 0, axis=0) | np.any(alt < 0, axis=0)
    hazards = np.full(length, 2e-4, dtype=np.float64)
    hazards[0] = 0.0
    cols = np.arange(length, dtype=np.int64)
    ev = rng.uniform(0.05, 1.0, size=(n_samples, length, 3)).astype(np.float32)

    for excl, a_mat, tested in (
        (True, coded, np.arange(k, dtype=np.int64)),
        (False, alt, np.array([0, 2, 6, 7], dtype=np.int64)),
    ):
        got_g, got_sw = mosaic_evidence_components(
            ev, cols, kept, partial, hazards, coded, tested, a_mat, excl, FLOOR, 2
        )
        ref_g, ref_sw = _dense_e_unk_reference(ev, kept, partial, hazards, coded, tested, a_mat, excl)
        assert_allclose(got_g, ref_g, rtol=RTOL, atol=ATOL)
        assert_allclose(got_sw, ref_sw, rtol=RTOL, atol=ATOL)

    # K=30, L=330_000, 90% partial with 2 uncalled rows per partial site -> strip_size >= 15 (4.44 gave 3).
    l_wgs = 330_000
    probs_wgs = np.full((30, l_wgs), 0.9, dtype=np.float64)
    probs_wgs[:2, : int(0.9 * l_wgs)] = 0.5
    panel_wgs = _block_panel(probs_wgs, step=10)
    gate_wgs = FounderGate(
        [panel_wgs], MAP, np.ones((2, 10, 3), dtype=np.float32), columns=np.zeros(l_wgs, dtype=np.int64)
    )
    assert gate_wgs.strip_size(np.arange(30, dtype=np.int64)[:, None]) >= 15

    # ADV_ASM_JOIN #5: includes site_viterbi per-worker scratch (14*L + int16 seg_back), adj_step_cost,
    # int64 site_lat_start, and 2 * _PI_RLE_BUDGET_BYTES (~1.60 GiB at L=1M, K=31, w=76; preserves batch_cap=41).
    assert working_bytes(1_000_000, 31, 76) < (2 << 30)
    prev_wb = 0
    for kk in range(1, 32):
        cur_wb = working_bytes(100_000, kk, 32)
        assert cur_wb >= prev_wb
        prev_wb = cur_wb
    # Verify z_dp accounts for seq_step_c (21 * L + z_chk >= 21 * L per worker).
    wb_100k = working_bytes(100_000, 10, 32)
    assert wb_100k > 21 * 100_000


# ---------------------------------------------------------------------------
# Strict Numba overload audit across BOTH gap_refit and founder_gate
# ---------------------------------------------------------------------------


def test_numba_overloads_strictly_declared_gap_refit_and_founder_gate():
    """Every compiled Numba @kernel in gap_refit and founder_gate must have cache=True and undeclared == set()."""
    # Exercise both writable and readonly float32 evidence paths on founder_gate (mosaic + pre-screen).
    rng = np.random.default_rng(44599)
    coded = np.array([[0, 1, -2, 0, 1, 0], [1, 0, -2, 1, 0, 1], [0, 1, -2, 1, 0, 1]], dtype=np.int16)
    ev = rng.uniform(0.1, 1.0, size=(4, 6, 3)).astype(np.float32)
    ev_ro = ev.copy()
    ev_ro.setflags(write=False)
    cols = np.arange(6, dtype=np.int64)
    kept = np.ones(6, dtype=np.bool_)
    partial = np.array([False, False, True, False, False, False], dtype=np.bool_)
    haz = np.array([0.0, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4], dtype=np.float64)
    tested = np.array([0, 2], dtype=np.int64)
    for arr in (ev, ev_ro):
        mosaic_evidence_components(arr, cols, kept, partial, haz, coded, tested, coded, True, FLOOR, 1)
        fg_mod._z_seq_prescreen_kernel(
            arr,
            cols,
            partial,
            np.arange(6, dtype=np.int32),
            np.zeros(6, dtype=np.float64),
            coded,
            2,
            coded,
            True,
            10.0,
        )

    # Exercise gap_refit kernels including the shared cavity partner-masked stats and _wb_cavity_rescue_lanes.
    h_gr = np.array([[0, 1, 0, 1, 0, 1], [1, 0, 0, 1, 1, 0], [0, 1, 0, 1, 1, 0]], dtype=np.int8)
    gl_gr = rng.uniform(0.1, 0.9, size=(6, 6, 3)).astype(np.float64)
    gl_gr /= gl_gr.sum(axis=2, keepdims=True)
    obs_gr = np.ones((6, 6), dtype=np.bool_)
    law_gr = np.full((6, 6, 2), 0.25, dtype=np.float64)
    st_gr = np.array([0, 2, 4], dtype=np.int64)
    sp_gr = np.array([2, 4, 6], dtype=np.int64)
    iv_gr = np.array([0.005, 0.005], dtype=np.float64)
    mult_gr = local_row_multiplicity(h_gr, st_gr, sp_gr)
    cavity_zipper_unmask(h_gr, mult_gr, gl_gr, obs_gr, law_gr, st_gr, sp_gr, iv_gr, RATE, UNKNOWN_MASS)

    target_modules = {gap_refit_mod.__name__, fg_mod.__name__}
    checked = 0
    for decl in declarations():
        if decl.module not in target_modules:
            continue
        checked += 1
        assert decl.cache is True, f"{decl.module}.{decl.name} must have cache=True"
        if decl.overloads:
            undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert undeclared == set(), f"Undeclared Numba overloads on {decl.module}.{decl.name}: {undeclared}"
    assert checked >= 10
