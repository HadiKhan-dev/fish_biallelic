"""Founder gate of the count rule: before the path-code test is asked, the larger panel's extra row must be a founder.

A count decision compares a larger panel X+ (K1 = K + 1 rows) with a smaller one (K). The path-code test
(:mod:`.criterion`) prices the per-sample gain d of X+, and d mixes three things: genuine sequence novelty of a
distinct biological founder, copying-chain switches saved by a pedigree recombinant (1-switch or multi-switch mosaic
of A), and loss-of-heterozygosity / hemizygous-deletion or reference-bias allelic dropout shadows (where losing reads
from an existing founder a in carrier (a, p) makes it appear homozygous (p, p)). Summed over carriers, both
recombinants and hemizygous-deletion shadows can pay any fixed code without being biological founders. So a larger
panel may be kept or added only if the gate admits it (asked only when the path-code test would keep it); otherwise
the smaller panel stands. When the gate opens, the test decides, unchanged.

The gate is asked of every count decision at every level (join births and deaths, refinement deletion probes, from
level one to the whole contig) with the larger panel's rows, its extra row r (the birth added, the death tested, the
refinement's reported death-class member), the alternative rows A (the decision's smaller panel: X+ without r in a
join, the refit panel Y in a refinement) and the decision's path-code threshold C_K, the description length of r as a
path through the span's prepared rows (:class:`.criterion.CountCost`); and of the refinement's optimistic deletion
bound, which may prove a round's keep only if every row of the panel is a founder against the others
(:meth:`FounderGate.admits`, :meth:`FounderGate.bound_skips`).

The founder-novelty statistic (:meth:`FounderGate.carrier_evidence`; :func:`mosaic_evidence`), over the span's
evidence:

1. pi+_s, each sample s's maximum-path diplotype under X+ by founder refinement's own recurrence (objective F of
   :mod:`..refinement.objective`, over the unordered row pairs, at s's informative sites, with the map's switch costs;
   checkpointed every CHECKPOINT_STEP informative sites for bounded O((L / CHECKPOINT_STEP + CHECKPOINT_STEP) Q)
   memory at K = 30).
2. Hemizygous-deletion / allelic-dropout null emission e_null(s, f, x) for each carrier s copying r with partner p at
   span site f and each candidate row x of A:
   - When s is heterozygous (p != r) and r_f, x_f, p_f are all called with r_f != x_f and r_f == p_f (so x predicts
     a heterozygote while r predicts homozygosity for partner p's allele, the exact signature of a hemizygous deletion
     or allelic dropout on x), e_null(s, f, x) = max(e_s(x, p), e_s(r, p)), so allelic dropout earns at most zero
     novelty credit while mismatches where x beats r still penalise r.
   - Otherwise (heterozygosity-explaining sites r_f != p_f where x_f == p_f, homozygous (r, r) sites comparing
     opposite homozygotes, agreed sites and uncalled sites), e_null(s, f, x) = e_s(x, x if p == r else p).
3. Shared copying-model mosaic z = (z_1, ..., z_L) in A^L: at every covered site f (N_f > 0 carriers of r in pi+),
   accumulate E_r[f] = sum_s e_s(r, p) and E_null[x, f] = sum_s e_null(s, f, x) in deterministic ascending sample
   order. Fit two S-invariant shared row-level mosaics with assembly's own genetic-map switch cost c(rho_f, K_a):
   - ``z_data``: 1-D Viterbi on the per-carrier mean emissions M_null[x, f] = E_null[x, f] / N_f over covered sites.
   - ``z_seq``: single-copy haplotype-sequence copying mosaic matching ``coded[r, f]`` against ``alternative[x, f]``
     over kept called or covered sites (mismatch penalty ``ln((1 - e) / e)``, unknown penalty ``ln(2 (1 - e))`` at
     ``e = SEQUENCE_MISMATCH_RATE = 0.12``), solved over the lexicographic additive pair ``(dp_seq, dp_data)`` where
     ``dp_data`` accumulates ``E_null[x, f]`` on covered sites so discrete sequence ties resolve symmetrically and
     independently of row order. This catches short exact recombinant tails above the ``SEQUENCE_MISMATCH_RATE``
     (0.12, ~6 differing called SNPs at typical map switch costs) statistical distinguishability floor whose
     per-carrier mean contrast sits below ``c(rho_f, K_a)``, without overfitting isolated or small clustered private
     SNPs at K = 30.
   Both mosaics are evaluated on the actual cohort data over covered sites (with ``sw1`` measured on covered-to-covered
   state transitions), and the mosaic yielding smaller ``G_free`` (breaking exact ties by smaller ``sw1``) is reported.
4. Residual non-dropout sequence evidence and mosaic switch cost:
   - ``G_free = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]]``: any exact 1-switch or multi-switch recombinant of A whose
     segments exceed the ``SEQUENCE_MISMATCH_RATE`` (0.12, ~6 differing called SNPs) statistical distinguishability
     floor of ``z_seq`` (or whose per-carrier mean contrast pays ``c(rho_f, K_a)`` in ``z_data``) has
     ``G_free ~ 0 << C_K``; sub-floor ultra-short recombinant segments remain inside the large-K birthday-paradox floor
     against private-SNP clusters and, when shared by many carriers, can still yield ``G_free > C_K`` because
     ``G_free`` sums across carriers while ``z_data`` averages per carrier. Any hemizygous-deletion / allelic-dropout
     shadow of a row of A has ``G_free <= 0``; a genuine biological founder produces HET-over-HOM and opposite-HOM
     evidence across its carriers so ``G_free >> C_K``.
   - ``sw1 = sum_{covered switches j of z} c(rho_j, K_a)``: the shared 1-D mosaic's own genetic-map switch cost
     projected onto covered sites (counted once for the shared mosaic, independent of carrier count N_f). In refinement
     against a re-linked refit panel Y (``len(absent) >= 2``) whose larger panel X+ passes the self-gate against its
     own siblings, ``G_free + sw1`` separates low-switch untangling of a tangled split from high-frequency multi-founder
     chimeric compression.

The rule: against an unrefitted subset A = X+ without r (joins and the refinement self-gate), r is a founder iff
``G_free > C_K`` (strictly). Refinement against a refit smaller panel Y aggregates positive residuals across absent rows
and restores ``sw1`` (or preserves intermediate L1 panels feeding L2) only on re-linked refits whose larger panel passes
the self-gate (:func:`..refinement.count._gate_admits`).

REF/ALT symmetric: swapping alleles maps p0 <-> p2 and called allele a -> 1 - a; pair codes map symmetrically,
r_f == p_f and r_f != x_f are invariant, every e_r, e_null and sequence match/mismatch emission is unchanged, so
z_data, z_seq, G_free and sw1 are invariant. Aside from ``SEQUENCE_MISMATCH_RATE`` (:mod:`..parameters`), the robust
emission and its floor, the map's reset rate and floor and the path code are the run's own.

Owns: the founder gate's statistics and its decisions.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj37.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence

import numba
import numpy as np
from numba import types

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.science.shared.emissions import CENTRED_FLOOR, predictive_likelihood

from ..parameters import SEQUENCE_MISMATCH_RATE
from ..refinement.component_workspace import coded_leaf, map_hazards
from ..refinement.objective import pair_code7
from ..refinement.parameters import DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR

# The count decisions the gate is asked of ("refinement": a deletion probe of the refinement's count pass).
DECISIONS = ("join_birth", "join_death", "refinement")

# The traceback's narrow types (uint8 partners, uint16 pair states) bound a panel's rows.
MAX_ROWS = 255

# Checkpointing & sample-batch constants (numerical/memory layout only; never change mathematical outputs).
CHECKPOINT_STEP = 256
SAMPLE_BATCH = 16
# Combined budget for batch_path and batch_path_rev (4 bytes/site total when both are live simultaneously).
_BATCH_BUF_BUDGET = 160 << 20
_ACCUM_BUDGET_BYTES = 256 << 20
_NO_SITE = np.uint16(65535)

# Single-copy haplotype-sequence copying mosaic penalties (nats; calibrated via SEQUENCE_MISMATCH_RATE = 0.12
# in science/assembly/parameters.py): strictly 0/1 REF/ALT symmetric and S-invariant.
_SEQ_MISMATCH_PENALTY = math.log((1.0 - SEQUENCE_MISMATCH_RATE) / SEQUENCE_MISMATCH_RATE)
_SEQ_UNKNOWN_PENALTY = math.log(2.0 * (1.0 - SEQUENCE_MISMATCH_RATE))
# Relative/absolute tie tolerance on cumulative sequence DP scores when breaking discrete ties by cohort data.
_SEQ_TIE_TOL = 1e-11

_VECTOR = types.Array(types.float64, 1, "C")
_INDEX = types.Array(types.int64, 1, "C")
_MASK = types.Array(types.boolean, 1, "C")
_CODED = types.Array(types.int16, 2, "C")
_MOSAIC_OVERLOADS = tuple(
    (evidence, _INDEX, _MASK, _MASK, _VECTOR, _CODED, _INDEX, _CODED, types.boolean, types.float64, types.int64)
    for evidence in (types.Array(types.float32, 3, "C"), types.Array(types.float32, 3, "C", readonly=True))
)


@kernel(overloads=((types.float64,),), cache=True, inline="always", nogil=True)
def _robust(value):
    """max(log value, CENTRED_FLOOR); the floor for a value that is not positive (F's robust site term)."""
    if not (value > 0.0):
        return CENTRED_FLOOR
    logarithm = math.log(value)
    return logarithm if logarithm > CENTRED_FLOOR else CENTRED_FLOOR


@kernel(
    overloads=(),
    cache=True,
    inline="always",
    nogil=True,
)
def _site_emissions(p0, p1, p2, part, out):
    out[0] = _robust(p0)
    out[1] = _robust(p1)
    out[2] = _robust(p2)
    if part:
        out[3] = _robust(predictive_likelihood(p0, p1, p2, 3))
        out[4] = _robust(predictive_likelihood(p0, p1, p2, 4))
        out[5] = _robust(predictive_likelihood(p0, p1, p2, 5))
        out[6] = _robust(predictive_likelihood(p0, p1, p2, 6))


@kernel(
    overloads=(),
    cache=True,
    inline="always",
    nogil=True,
)
def _e_null_entry(E_allele, E_unk, u_map, ti, x, f, xa):
    if xa >= 0:
        return E_allele[ti, xa, f]
    u_idx = u_map[f]
    if u_idx >= 0:
        return E_unk[ti, x, u_idx]
    return E_allele[ti, 2, f]


@kernel(
    overloads=(),
    cache=True,
    inline="always",
    nogil=True,
)
def _accum_carrier(
    q_idx, w_int, w_flt, first, second, head, nxt, coded, alternative, exclude, alternatives, u_map, em, f, N_f, E_r, E_allele, E_unk
):
    a = first[q_idx]
    b = second[q_idx]
    ha = head[a]
    hb = head[b] if b != a else -1
    if ha < 0 and hb < 0:
        return
    dbl = a == b
    u_idx = u_map[f]
    if ha >= 0:
        ra = coded[a, f]
        pa = coded[b, f]
        er = em[pair_code7(ra, pa)]
        ea0 = em[0] if dbl else em[pair_code7(0, pa)]
        if (not dbl) and ra >= 0 and pa >= 0 and ra != 0 and ra == pa:
            en0 = er if er > ea0 else ea0
        else:
            en0 = ea0
        ea1 = em[2] if dbl else em[pair_code7(1, pa)]
        if (not dbl) and ra >= 0 and pa >= 0 and ra != 1 and ra == pa:
            en1 = er if er > ea1 else ea1
        else:
            en1 = ea1
        en_u = 0.0
        if u_idx == -1:
            en_u = em[6] if dbl else em[3 + pa]
        ti = ha
        while ti >= 0:
            N_f[ti, f] += w_int
            E_r[ti, f] += w_flt * er
            E_allele[ti, 0, f] += w_flt * en0
            E_allele[ti, 1, f] += w_flt * en1
            if u_idx == -1:
                E_allele[ti, 2, f] += w_flt * en_u
            elif u_idx >= 0:
                for x in range(alternatives):
                    if exclude and x == a:
                        continue
                    xa = alternative[x, f]
                    if xa < 0:
                        E_unk[ti, x, u_idx] += w_flt * (em[6] if dbl else em[pair_code7(xa, pa)])
            ti = nxt[ti]
    if hb >= 0:
        rb = coded[b, f]
        pb = coded[a, f]
        er = em[pair_code7(rb, pb)]
        ea0 = em[pair_code7(0, pb)]
        if rb >= 0 and pb >= 0 and rb != 0 and rb == pb:
            en0 = er if er > ea0 else ea0
        else:
            en0 = ea0
        ea1 = em[pair_code7(1, pb)]
        if rb >= 0 and pb >= 0 and rb != 1 and rb == pb:
            en1 = er if er > ea1 else ea1
        else:
            en1 = ea1
        en_u = 0.0
        if u_idx == -1:
            en_u = em[3 + pb]
        ti = hb
        while ti >= 0:
            N_f[ti, f] += w_int
            E_r[ti, f] += w_flt * er
            E_allele[ti, 0, f] += w_flt * en0
            E_allele[ti, 1, f] += w_flt * en1
            if u_idx == -1:
                E_allele[ti, 2, f] += w_flt * en_u
            elif u_idx >= 0:
                for x in range(alternatives):
                    if exclude and x == b:
                        continue
                    xa = alternative[x, f]
                    if xa < 0:
                        E_unk[ti, x, u_idx] += w_flt * em[pair_code7(xa, pb)]
            ti = nxt[ti]


@kernel(overloads=_MOSAIC_OVERLOADS, cache=True, parallel=True, nogil=True)
def _mosaic_evidence_components_kernel(
    evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers
):
    """Compiled core of :func:`mosaic_evidence_components` on canonically ordered rows.

    Tracks ``had_tie`` within ``_SEQ_TIE_TOL * (1 + |best|)`` during each sample's forward ``pi+_s`` pass:
    untied samples accumulate with half-unit weight ``w = 2``, while tied samples also run reversed checkpointed
    Viterbi and accumulate BOTH forward and reversed paths with weight ``w = 1`` (scaling ``out_g`` by ``0.5``).
    In ``z_data`` and ``z_seq``, whenever any tie occurs, averages forward and reversed 1-D Viterbi outputs
    ``0.5 * (fwd + bwd)`` so every statistic is chromosome-mirror symmetric and row-order invariant.
    """
    samples = evidence.shape[0]
    rows, length = coded.shape
    states = rows * (rows + 1) // 2
    first = np.empty(states, np.int64)
    second = np.empty(states, np.int64)
    q = 0
    for a in range(rows):
        for b in range(a, rows):
            first[q] = a
            second[q] = b
            q += 1

    alternatives = alternative.shape[0]
    ka = alternatives - 1 if exclude else alternatives
    tests = tested.shape[0]
    out_g = np.zeros(tests, np.float64)
    out_sw = np.zeros(tests, np.float64)
    if ka <= 0 or length == 0 or samples == 0 or tests == 0:
        if ka <= 0:
            for t in range(tests):
                out_g[t] = np.inf
        return out_g, out_sw

    # Classify kept sites with uncalled alternative cells so called sites accumulate only 2 allele channels
    # (xa in {0, 1}) instead of K_a per-row floats; sites where both coded and alternative have uncalled cells
    # allocate a sparse per-row slot in E_unk.
    alt_unk = np.zeros(length, np.bool_)
    for x in range(alternatives):
        for f in range(length):
            if alternative[x, f] < 0:
                alt_unk[f] = True
    coded_unk = np.zeros(length, np.bool_)
    for x in range(rows):
        for f in range(length):
            if coded[x, f] < 0:
                coded_unk[f] = True
    u_map = np.full(length, -2, np.int32)
    n_unk = 0
    has_simple_unk = False
    for f in range(length):
        if kept[f] and alt_unk[f]:
            if coded_unk[f]:
                u_map[f] = n_unk
                n_unk += 1
            else:
                u_map[f] = -1
                has_simple_unk = True

    n_channels = 3 if has_simple_unk else 2
    # Strip tested rows so E_r + E_allele + N_f + sparse E_unk fit _ACCUM_BUDGET_BYTES.
    row_bytes = max(1, length * (n_channels * 8 + 12) + n_unk * alternatives * 8)
    strip_size = max(1, min(tests, _ACCUM_BUDGET_BYTES // row_bytes))

    chk_step = CHECKPOINT_STEP
    root = int(math.sqrt(float(length)))
    if root > chk_step:
        chk_step = root
    n_chk = (length + chk_step - 1) // chk_step
    if n_chk < 1:
        n_chk = 1

    # Size sample batches to keep workers busy within _BATCH_BUF_BUDGET across both 2-byte buffers
    # (batch_path and batch_path_rev, 4 bytes/site when both are live simultaneously; sentinel _NO_SITE).
    max_batch = max(SAMPLE_BATCH, _BATCH_BUF_BUDGET // max(1, length * 4))
    batch_cap = workers if workers > SAMPLE_BATCH else SAMPLE_BATCH
    if batch_cap > max_batch:
        batch_cap = max_batch
    if batch_cap > samples:
        batch_cap = samples
    if batch_cap < 1:
        batch_cap = 1

    batch_path = np.empty((batch_cap, length), np.uint16)

    eff_workers = workers if workers > 1 else 1
    n_chunks = eff_workers
    max_chunks = (length + 255) // 256
    if max_chunks < 1:
        max_chunks = 1
    if n_chunks > max_chunks:
        n_chunks = max_chunks

    for t0 in range(0, tests, strip_size):
        t1 = min(tests, t0 + strip_size)
        ts = t1 - t0
        E_r = np.zeros((ts, length), np.float64)
        E_allele = np.zeros((ts, n_channels, length), np.float64)
        E_unk = np.zeros((ts, alternatives, max(1, n_unk)), np.float64)
        N_f = np.zeros((ts, length), np.int32)

        # O(1) lookup from panel row -> strip indices (supports arbitrary/duplicate tested arrays).
        head = np.full(rows, -1, np.int64)
        nxt = np.full(ts, -1, np.int64)
        for ti in range(ts):
            r_idx = tested[t0 + ti]
            nxt[ti] = head[r_idx]
            head[r_idx] = ti

        for s0 in range(0, samples, batch_cap):
            s1 = min(samples, s0 + batch_cap)
            bs = s1 - s0
            batch_had_tie = np.zeros(bs, np.bool_)
            # Decode forward pi+_s in parallel across the batch using adaptive checkpointed Viterbi.
            for bi in numba.prange(bs):
                s = s0 + bi
                for f in range(length):
                    batch_path[bi, f] = _NO_SITE
                em = np.empty(7, np.float64)
                score = np.empty(states, np.float64)
                following = np.empty(states, np.float64)
                row_best = np.empty(rows, np.float64)
                row_second = np.empty(rows, np.float64)
                chk_site = np.empty(n_chk, np.int32)
                chk_score = np.empty((n_chk, states), np.float64)

                n = 0
                mass = 0.0
                seen = False
                last_f = -1
                had_tie = False
                for f in range(length):
                    if seen:
                        mass += hazards[f]
                    if not kept[f]:
                        continue
                    column = columns[f]
                    raw0 = evidence[s, column, 0]
                    raw1 = evidence[s, column, 1]
                    raw2 = evidence[s, column, 2]
                    p0 = np.float64(raw0)
                    p1 = np.float64(raw1)
                    p2 = np.float64(raw2)
                    if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                        continue
                    _site_emissions(p0, p1, p2, partial[f], em)
                    last_f = f
                    if not seen:
                        for q_idx in range(states):
                            score[q_idx] = em[pair_code7(coded[first[q_idx], f], coded[second[q_idx], f])]
                        chk_site[0] = f
                        for q_idx in range(states):
                            chk_score[0, q_idx] = score[q_idx]
                        seen = True
                        mass = 0.0
                        n += 1
                        continue
                    rho = -math.expm1(-mass)
                    if rho < floor:
                        rho = floor
                    if rho >= 1.0:
                        cost = 0.0
                    else:
                        cost = math.log1p(-rho * (1.0 - 1.0 / rows)) - math.log(rho) + math.log(rows)
                    mass = 0.0
                    for x in range(rows):
                        row_best[x] = -np.inf
                        row_second[x] = -np.inf
                    overall = -np.inf
                    overall_second = -np.inf
                    for q_idx in range(states):
                        a = first[q_idx]
                        b = second[q_idx]
                        u = score[q_idx]
                        if u > row_best[a]:
                            row_second[a] = row_best[a]
                            row_best[a] = u
                        elif u > row_second[a]:
                            row_second[a] = u
                        if b != a:
                            if u > row_best[b]:
                                row_second[b] = row_best[b]
                                row_best[b] = u
                            elif u > row_second[b]:
                                row_second[b] = u
                        if u > overall:
                            overall_second = overall
                            overall = u
                        elif u > overall_second:
                            overall_second = u
                    for q_idx in range(states):
                        a = first[q_idx]
                        b = second[q_idx]
                        v0 = score[q_idx]
                        v1 = row_best[a] - cost
                        v2 = row_best[b] - cost
                        v3 = overall - 2.0 * cost
                        best = v0
                        if v1 > best:
                            best = v1
                        if v2 > best:
                            best = v2
                        if v3 > best:
                            best = v3
                        tol = _SEQ_TIE_TOL * (1.0 + abs(best)) if np.isfinite(best) else 0.0
                        if not had_tie:
                            n_best = 0
                            if v0 >= best - tol:
                                n_best += 1
                            if v1 >= best - tol:
                                n_best += 1
                                if row_second[a] - cost >= best - tol:
                                    had_tie = True
                            if b != a and v2 >= best - tol:
                                n_best += 1
                                if row_second[b] - cost >= best - tol:
                                    had_tie = True
                            if v3 >= best - tol:
                                n_best += 1
                                if overall_second - 2.0 * cost >= best - tol:
                                    had_tie = True
                            if n_best >= 2:
                                had_tie = True
                        following[q_idx] = best + em[pair_code7(coded[a, f], coded[b, f])]
                    for q_idx in range(states):
                        score[q_idx] = following[q_idx]
                    if n % chk_step == 0:
                        c_idx = n // chk_step
                        chk_site[c_idx] = f
                        for q_idx in range(states):
                            chk_score[c_idx, q_idx] = score[q_idx]
                    n += 1

                if n == 0:
                    continue

                end_best = -np.inf
                end_second = -np.inf
                for cand in range(states):
                    u = score[cand]
                    if u > end_best:
                        end_second = end_best
                        end_best = u
                    elif u > end_second:
                        end_second = u
                tol_end = _SEQ_TIE_TOL * (1.0 + abs(end_best)) if np.isfinite(end_best) else 0.0
                if end_second >= end_best - tol_end:
                    had_tie = True
                best_q = 0
                for cand in range(states):
                    if score[cand] >= end_best - tol_end:
                        best_q = cand
                        break
                batch_path[bi, last_f] = best_q
                if n == 1:
                    continue
                batch_had_tie[bi] = had_tie

                # Chunked backward traceback from checkpointed forward scores
                choice = np.empty((chk_step + 1, states), np.uint8)
                partner = np.empty((chk_step + 1, rows), np.uint8)
                best_pair = np.empty(chk_step + 1, np.uint16)
                chunk_sites = np.empty(chk_step + 1, np.int32)
                last_c = (n - 1) // chk_step
                cur_q = best_q
                for c_idx in range(last_c, -1, -1):
                    lo = c_idx * chk_step
                    hi = (c_idx + 1) * chk_step
                    if hi > n - 1:
                        hi = n - 1
                    f_lo = int(chk_site[c_idx])
                    if hi == lo:
                        batch_path[bi, f_lo] = cur_q
                        continue
                    f_hi = int(chk_site[c_idx + 1]) if c_idx < last_c else last_f
                    for q_idx in range(states):
                        score[q_idx] = chk_score[c_idx, q_idx]
                    chunk_sites[0] = f_lo
                    mass = 0.0
                    off = 0
                    for f in range(f_lo + 1, f_hi + 1):
                        mass += hazards[f]
                        if not kept[f]:
                            continue
                        column = columns[f]
                        raw0 = evidence[s, column, 0]
                        raw1 = evidence[s, column, 1]
                        raw2 = evidence[s, column, 2]
                        p0 = np.float64(raw0)
                        p1 = np.float64(raw1)
                        p2 = np.float64(raw2)
                        if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                            continue
                        off += 1
                        chunk_sites[off] = f
                        _site_emissions(p0, p1, p2, partial[f], em)
                        rho = -math.expm1(-mass)
                        if rho < floor:
                            rho = floor
                        if rho >= 1.0:
                            cost = 0.0
                        else:
                            cost = math.log1p(-rho * (1.0 - 1.0 / rows)) - math.log(rho) + math.log(rows)
                        mass = 0.0
                        for x in range(rows):
                            row_best[x] = -np.inf
                        overall = -np.inf
                        for q_idx in range(states):
                            a = first[q_idx]
                            b = second[q_idx]
                            u = score[q_idx]
                            if u > row_best[a]:
                                row_best[a] = u
                            if u > row_best[b]:
                                row_best[b] = u
                            if u > overall:
                                overall = u
                        tol_ov = _SEQ_TIE_TOL * (1.0 + abs(overall)) if np.isfinite(overall) else 0.0
                        overall_pair = -1
                        for x in range(rows):
                            partner[off, x] = 255
                        for q_idx in range(states):
                            a = first[q_idx]
                            b = second[q_idx]
                            u = score[q_idx]
                            tol_a = _SEQ_TIE_TOL * (1.0 + abs(row_best[a])) if np.isfinite(row_best[a]) else 0.0
                            if partner[off, a] == 255 and u >= row_best[a] - tol_a:
                                partner[off, a] = b
                            tol_b = _SEQ_TIE_TOL * (1.0 + abs(row_best[b])) if np.isfinite(row_best[b]) else 0.0
                            if partner[off, b] == 255 and u >= row_best[b] - tol_b:
                                partner[off, b] = a
                            if overall_pair < 0 and u >= overall - tol_ov:
                                overall_pair = q_idx
                        best_pair[off] = overall_pair
                        for q_idx in range(states):
                            a = first[q_idx]
                            b = second[q_idx]
                            v0 = score[q_idx]
                            v1 = row_best[a] - cost
                            v2 = row_best[b] - cost
                            v3 = overall - 2.0 * cost
                            best = v0
                            if v1 > best:
                                best = v1
                            if v2 > best:
                                best = v2
                            if v3 > best:
                                best = v3
                            tol_b = _SEQ_TIE_TOL * (1.0 + abs(best)) if np.isfinite(best) else 0.0
                            if v0 >= best - tol_b:
                                mv = 0
                            elif v1 >= best - tol_b and (b == a or v1 >= v2 - tol_b):
                                mv = 1
                            elif v2 >= best - tol_b:
                                mv = 2
                            else:
                                mv = 3
                            choice[off, q_idx] = mv
                            following[q_idx] = best + em[pair_code7(coded[a, f], coded[b, f])]
                        for q_idx in range(states):
                            score[q_idx] = following[q_idx]
                    for step in range(hi - lo, 0, -1):
                        mv = choice[step, cur_q]
                        if mv == 1 or mv == 2:
                            held = first[cur_q] if mv == 1 else second[cur_q]
                            other = np.int64(partner[step, held])
                            low = held if held <= other else other
                            high = other if held <= other else held
                            cur_q = low * rows - low * (low - 1) // 2 + (high - low)
                        elif mv == 3:
                            cur_q = np.int64(best_pair[step])
                        batch_path[bi, chunk_sites[step - 1]] = cur_q

            # Only for samples where a tie occurred: decode reversed checkpointed Viterbi.
            tie_slot = np.full(bs, -1, np.int64)
            n_tied = 0
            for bi in range(bs):
                if batch_had_tie[bi]:
                    tie_slot[bi] = n_tied
                    n_tied += 1
            if n_tied > 0:
                tied_bi = np.empty(n_tied, np.int64)
                for bi in range(bs):
                    if tie_slot[bi] >= 0:
                        tied_bi[tie_slot[bi]] = bi
                batch_path_rev = np.empty((n_tied, length), np.uint16)
                for ti_s in numba.prange(n_tied):
                    bi = tied_bi[ti_s]
                    s = s0 + bi
                    for f in range(length):
                        batch_path_rev[ti_s, f] = _NO_SITE
                    em = np.empty(7, np.float64)
                    score = np.empty(states, np.float64)
                    following = np.empty(states, np.float64)
                    row_best = np.empty(rows, np.float64)
                    chk_site = np.empty(n_chk, np.int32)
                    chk_score = np.empty((n_chk, states), np.float64)

                    n = 0
                    mass = 0.0
                    seen = False
                    last_f = -1
                    for f in range(length - 1, -1, -1):
                        if not kept[f]:
                            if seen:
                                mass += hazards[f]
                            continue
                        column = columns[f]
                        raw0 = evidence[s, column, 0]
                        raw1 = evidence[s, column, 1]
                        raw2 = evidence[s, column, 2]
                        p0 = np.float64(raw0)
                        p1 = np.float64(raw1)
                        p2 = np.float64(raw2)
                        if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                            if seen:
                                mass += hazards[f]
                            continue
                        _site_emissions(p0, p1, p2, partial[f], em)
                        last_f = f
                        if not seen:
                            for q_idx in range(states):
                                score[q_idx] = em[pair_code7(coded[first[q_idx], f], coded[second[q_idx], f])]
                            chk_site[0] = f
                            for q_idx in range(states):
                                chk_score[0, q_idx] = score[q_idx]
                            seen = True
                            mass = hazards[f]
                            n += 1
                            continue
                        rho = -math.expm1(-mass)
                        if rho < floor:
                            rho = floor
                        if rho >= 1.0:
                            cost = 0.0
                        else:
                            cost = math.log1p(-rho * (1.0 - 1.0 / rows)) - math.log(rho) + math.log(rows)
                        mass = hazards[f]
                        for x in range(rows):
                            row_best[x] = -np.inf
                        overall = -np.inf
                        for q_idx in range(states):
                            a = first[q_idx]
                            b = second[q_idx]
                            u = score[q_idx]
                            if u > row_best[a]:
                                row_best[a] = u
                            if u > row_best[b]:
                                row_best[b] = u
                            if u > overall:
                                overall = u
                        for q_idx in range(states):
                            a = first[q_idx]
                            b = second[q_idx]
                            best = score[q_idx]
                            val = row_best[a] - cost
                            if val > best:
                                best = val
                            val = row_best[b] - cost
                            if val > best:
                                best = val
                            val = overall - 2.0 * cost
                            if val > best:
                                best = val
                            following[q_idx] = best + em[pair_code7(coded[a, f], coded[b, f])]
                        for q_idx in range(states):
                            score[q_idx] = following[q_idx]
                        if n % chk_step == 0:
                            c_idx = n // chk_step
                            chk_site[c_idx] = f
                            for q_idx in range(states):
                                chk_score[c_idx, q_idx] = score[q_idx]
                        n += 1

                    end_best = -np.inf
                    for cand in range(states):
                        if score[cand] > end_best:
                            end_best = score[cand]
                    tol_end = _SEQ_TIE_TOL * (1.0 + abs(end_best)) if np.isfinite(end_best) else 0.0
                    best_q = 0
                    for cand in range(states):
                        if score[cand] >= end_best - tol_end:
                            best_q = cand
                            break
                    batch_path_rev[ti_s, last_f] = best_q
                    if n <= 1:
                        continue
                    choice = np.empty((chk_step + 1, states), np.uint8)
                    partner = np.empty((chk_step + 1, rows), np.uint8)
                    best_pair = np.empty(chk_step + 1, np.uint16)
                    chunk_sites = np.empty(chk_step + 1, np.int32)
                    last_c = (n - 1) // chk_step
                    cur_q = best_q
                    for c_idx in range(last_c, -1, -1):
                        lo = c_idx * chk_step
                        hi = (c_idx + 1) * chk_step
                        if hi > n - 1:
                            hi = n - 1
                        f_lo = int(chk_site[c_idx])
                        if hi == lo:
                            batch_path_rev[ti_s, f_lo] = cur_q
                            continue
                        f_hi = int(chk_site[c_idx + 1]) if c_idx < last_c else last_f
                        for q_idx in range(states):
                            score[q_idx] = chk_score[c_idx, q_idx]
                        chunk_sites[0] = f_lo
                        mass = hazards[f_lo]
                        off = 0
                        for f in range(f_lo - 1, f_hi - 1, -1):
                            if not kept[f]:
                                mass += hazards[f]
                                continue
                            column = columns[f]
                            raw0 = evidence[s, column, 0]
                            raw1 = evidence[s, column, 1]
                            raw2 = evidence[s, column, 2]
                            p0 = np.float64(raw0)
                            p1 = np.float64(raw1)
                            p2 = np.float64(raw2)
                            if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                                mass += hazards[f]
                                continue
                            off += 1
                            chunk_sites[off] = f
                            _site_emissions(p0, p1, p2, partial[f], em)
                            rho = -math.expm1(-mass)
                            if rho < floor:
                                rho = floor
                            if rho >= 1.0:
                                cost = 0.0
                            else:
                                cost = math.log1p(-rho * (1.0 - 1.0 / rows)) - math.log(rho) + math.log(rows)
                            mass = hazards[f]
                            for x in range(rows):
                                row_best[x] = -np.inf
                            overall = -np.inf
                            for q_idx in range(states):
                                a = first[q_idx]
                                b = second[q_idx]
                                u = score[q_idx]
                                if u > row_best[a]:
                                    row_best[a] = u
                                if u > row_best[b]:
                                    row_best[b] = u
                                if u > overall:
                                    overall = u
                            tol_ov = _SEQ_TIE_TOL * (1.0 + abs(overall)) if np.isfinite(overall) else 0.0
                            overall_pair = -1
                            for x in range(rows):
                                partner[off, x] = 255
                            for q_idx in range(states):
                                a = first[q_idx]
                                b = second[q_idx]
                                u = score[q_idx]
                                tol_a = _SEQ_TIE_TOL * (1.0 + abs(row_best[a])) if np.isfinite(row_best[a]) else 0.0
                                if partner[off, a] == 255 and u >= row_best[a] - tol_a:
                                    partner[off, a] = b
                                tol_b = _SEQ_TIE_TOL * (1.0 + abs(row_best[b])) if np.isfinite(row_best[b]) else 0.0
                                if partner[off, b] == 255 and u >= row_best[b] - tol_b:
                                    partner[off, b] = a
                                if overall_pair < 0 and u >= overall - tol_ov:
                                    overall_pair = q_idx
                            best_pair[off] = overall_pair
                            for q_idx in range(states):
                                a = first[q_idx]
                                b = second[q_idx]
                                v0 = score[q_idx]
                                v1 = row_best[a] - cost
                                v2 = row_best[b] - cost
                                v3 = overall - 2.0 * cost
                                best = v0
                                if v1 > best:
                                    best = v1
                                if v2 > best:
                                    best = v2
                                if v3 > best:
                                    best = v3
                                tol_b = _SEQ_TIE_TOL * (1.0 + abs(best)) if np.isfinite(best) else 0.0
                                if v0 >= best - tol_b:
                                    mv = 0
                                elif v1 >= best - tol_b and (b == a or v1 >= v2 - tol_b):
                                    mv = 1
                                elif v2 >= best - tol_b:
                                    mv = 2
                                else:
                                    mv = 3
                                choice[off, q_idx] = mv
                                following[q_idx] = best + em[pair_code7(coded[a, f], coded[b, f])]
                            for q_idx in range(states):
                                score[q_idx] = following[q_idx]
                        for step in range(hi - lo, 0, -1):
                            mv = choice[step, cur_q]
                            if mv == 1 or mv == 2:
                                held = first[cur_q] if mv == 1 else second[cur_q]
                                other = np.int64(partner[step, held])
                                low = held if held <= other else other
                                high = other if held <= other else held
                                cur_q = low * rows - low * (low - 1) // 2 + (high - low)
                            elif mv == 3:
                                cur_q = np.int64(best_pair[step])
                            batch_path_rev[ti_s, chunk_sites[step - 1]] = cur_q
            else:
                batch_path_rev = np.empty((1, 1), np.uint16)

            # Accumulate E_r, E_allele, sparse E_unk, N_f with half-unit weights (w = 2 untied, w = 1 fwd + 1 rev tied)
            # in strict ascending sample order across disjoint site chunks.
            for chunk in numba.prange(n_chunks):
                c_lo = (length * chunk) // n_chunks
                c_hi = (length * (chunk + 1)) // n_chunks
                em = np.empty(7, np.float64)
                for bi in range(bs):
                    s = s0 + bi
                    slot = tie_slot[bi]
                    for f in range(c_lo, c_hi):
                        q_fwd = batch_path[bi, f]
                        if q_fwd == _NO_SITE:
                            continue
                        if slot >= 0:
                            q_rev = batch_path_rev[slot, f]
                            if q_rev == q_fwd:
                                a = first[q_fwd]
                                b = second[q_fwd]
                                if head[a] < 0 and (b == a or head[b] < 0):
                                    continue
                                column = columns[f]
                                _site_emissions(
                                    np.float64(evidence[s, column, 0]),
                                    np.float64(evidence[s, column, 1]),
                                    np.float64(evidence[s, column, 2]),
                                    partial[f],
                                    em,
                                )
                                _accum_carrier(
                                    q_fwd, 2, 2.0, first, second, head, nxt, coded, alternative, exclude,
                                    alternatives, u_map, em, f, N_f, E_r, E_allele, E_unk,
                                )
                            else:
                                a1, b1 = first[q_fwd], second[q_fwd]
                                a2, b2 = first[q_rev], second[q_rev]
                                need1 = head[a1] >= 0 or (b1 != a1 and head[b1] >= 0)
                                need2 = head[a2] >= 0 or (b2 != a2 and head[b2] >= 0)
                                if not (need1 or need2):
                                    continue
                                column = columns[f]
                                _site_emissions(
                                    np.float64(evidence[s, column, 0]),
                                    np.float64(evidence[s, column, 1]),
                                    np.float64(evidence[s, column, 2]),
                                    partial[f],
                                    em,
                                )
                                if need1:
                                    _accum_carrier(
                                        q_fwd, 1, 1.0, first, second, head, nxt, coded, alternative, exclude,
                                        alternatives, u_map, em, f, N_f, E_r, E_allele, E_unk,
                                    )
                                if need2:
                                    _accum_carrier(
                                        q_rev, 1, 1.0, first, second, head, nxt, coded, alternative, exclude,
                                        alternatives, u_map, em, f, N_f, E_r, E_allele, E_unk,
                                    )
                        else:
                            a = first[q_fwd]
                            b = second[q_fwd]
                            if head[a] < 0 and (b == a or head[b] < 0):
                                continue
                            column = columns[f]
                            _site_emissions(
                                np.float64(evidence[s, column, 0]),
                                np.float64(evidence[s, column, 1]),
                                np.float64(evidence[s, column, 2]),
                                partial[f],
                                em,
                            )
                            _accum_carrier(
                                q_fwd, 2, 2.0, first, second, head, nxt, coded, alternative, exclude,
                                alternatives, u_map, em, f, N_f, E_r, E_allele, E_unk,
                            )

        # Fit ONE shared copying-model mosaic z per tested row and sum residual non-dropout evidence.
        for ti in numba.prange(ts):
            r = tested[t0 + ti]
            cov = np.empty(length, np.int32)
            n_cov = 0
            n_seq = 0
            has_called_seq = False
            for f in range(length):
                covered = N_f[ti, f] > 0
                called_r = kept[f] and coded[r, f] >= 0
                if covered:
                    cov[n_cov] = f
                    n_cov += 1
                if covered or called_r:
                    n_seq += 1
                if called_r:
                    has_called_seq = True
            if n_cov == 0:
                out_g[t0 + ti] = 0.0
                out_sw[t0 + ti] = 0.0
                continue
            alloc_n = n_seq if has_called_seq else n_cov
            back = np.empty((alloc_n, alternatives), np.uint8)
            dp = np.full(alternatives, -np.inf, np.float64)
            step_c = np.zeros(n_cov, np.float64)
            prev_f = int(cov[0])
            inv0 = 1.0 / float(N_f[ti, prev_f])
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                dp[x] = _e_null_entry(E_allele, E_unk, u_map, ti, x, prev_f, alternative[x, prev_f]) * inv0
                back[0, x] = x
            data_tie = False
            for idx in range(1, n_cov):
                f = int(cov[idx])
                mass = 0.0
                for g in range(prev_f + 1, f + 1):
                    mass += hazards[g]
                prev_f = f
                rho = -math.expm1(-mass)
                if rho < floor:
                    rho = floor
                if rho >= 1.0:
                    c = 0.0
                else:
                    c = math.log1p(-rho * (1.0 - 1.0 / ka)) - math.log(rho) + math.log(ka)
                step_c[idx] = c
                best_prev = -np.inf
                second_prev = -np.inf
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    v = dp[x]
                    if v > best_prev:
                        second_prev = best_prev
                        best_prev = v
                    elif v > second_prev:
                        second_prev = v
                tol_p = _SEQ_TIE_TOL * (1.0 + abs(best_prev)) if np.isfinite(best_prev) else 0.0
                if second_prev >= best_prev - tol_p:
                    data_tie = True
                best_x = 0
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] >= best_prev - tol_p:
                        best_x = x
                        break
                inv_n = 1.0 / float(N_f[ti, f])
                sw_val = best_prev - c
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    e_val = _e_null_entry(E_allele, E_unk, u_map, ti, x, f, alternative[x, f])
                    stay_v = dp[x]
                    scale_x = abs(sw_val) if abs(sw_val) >= abs(stay_v) else abs(stay_v)
                    tol_x = _SEQ_TIE_TOL * (1.0 + scale_x) if np.isfinite(scale_x) else 0.0
                    if abs(sw_val - stay_v) <= tol_x:
                        data_tie = True
                    top_v = sw_val if sw_val > stay_v else stay_v
                    if sw_val > stay_v + tol_x:
                        dp[x] = top_v + e_val * inv_n
                        back[idx, x] = best_x
                    else:
                        dp[x] = top_v + e_val * inv_n
                        back[idx, x] = x
            best_end = -np.inf
            second_end = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                v = dp[x]
                if v > best_end:
                    second_end = best_end
                    best_end = v
                elif v > second_end:
                    second_end = v
            tol_end = _SEQ_TIE_TOL * (1.0 + abs(best_end)) if np.isfinite(best_end) else 0.0
            if second_end >= best_end - tol_end:
                data_tie = True
            cur = 0
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                if dp[x] >= best_end - tol_end:
                    cur = x
                    break
            z_buf = np.empty(alloc_n, np.uint8)
            for idx in range(n_cov - 1, -1, -1):
                z_buf[idx] = cur
                cur = int(back[idx, cur])
            total_g = 0.0
            total_sw = 0.0
            for idx in range(n_cov):
                f = int(cov[idx])
                zx = int(z_buf[idx])
                total_g += E_r[ti, f] - _e_null_entry(E_allele, E_unk, u_map, ti, zx, f, alternative[zx, f])
                if idx > 0 and z_buf[idx] != z_buf[idx - 1]:
                    total_sw += step_c[idx]

            # Average forward and reversed z_data Viterbi whenever any tie occurs.
            if data_tie and n_cov >= 2:
                for x in range(alternatives):
                    dp[x] = -np.inf
                last_f = int(cov[n_cov - 1])
                inv_last = 1.0 / float(N_f[ti, last_f])
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    dp[x] = _e_null_entry(E_allele, E_unk, u_map, ti, x, last_f, alternative[x, last_f]) * inv_last
                    back[n_cov - 1, x] = x
                for idx in range(n_cov - 2, -1, -1):
                    f = int(cov[idx])
                    c = step_c[idx + 1]
                    best_prev = -np.inf
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] > best_prev:
                            best_prev = dp[x]
                    tol_p = _SEQ_TIE_TOL * (1.0 + abs(best_prev)) if np.isfinite(best_prev) else 0.0
                    best_x = 0
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] >= best_prev - tol_p:
                            best_x = x
                            break
                    inv_n = 1.0 / float(N_f[ti, f])
                    sw_val = best_prev - c
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        e_val = _e_null_entry(E_allele, E_unk, u_map, ti, x, f, alternative[x, f])
                        stay_v = dp[x]
                        scale_x = abs(sw_val) if abs(sw_val) >= abs(stay_v) else abs(stay_v)
                        tol_x = _SEQ_TIE_TOL * (1.0 + scale_x) if np.isfinite(scale_x) else 0.0
                        top_v = sw_val if sw_val > stay_v else stay_v
                        if sw_val > stay_v + tol_x:
                            dp[x] = top_v + e_val * inv_n
                            back[idx, x] = best_x
                        else:
                            dp[x] = top_v + e_val * inv_n
                            back[idx, x] = x
                best_end = -np.inf
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] > best_end:
                        best_end = dp[x]
                tol_end = _SEQ_TIE_TOL * (1.0 + abs(best_end)) if np.isfinite(best_end) else 0.0
                cur = 0
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] >= best_end - tol_end:
                        cur = x
                        break
                for idx in range(n_cov):
                    z_buf[idx] = cur
                    cur = int(back[idx, cur])
                total_g_rev = 0.0
                total_sw_rev = 0.0
                for idx in range(n_cov):
                    f = int(cov[idx])
                    zx = int(z_buf[idx])
                    total_g_rev += E_r[ti, f] - _e_null_entry(E_allele, E_unk, u_map, ti, zx, f, alternative[zx, f])
                    if idx > 0 and z_buf[idx] != z_buf[idx - 1]:
                        total_sw_rev += step_c[idx]
                total_g = 0.5 * (total_g + total_g_rev)
                total_sw = 0.5 * (total_sw + total_sw_rev)

            # Single-copy haplotype-sequence copying mosaic z_seq over all covered or kept-called sites.
            if has_called_seq:
                seq_pos = 0
                for f in range(length):
                    if N_f[ti, f] > 0 or (kept[f] and coded[r, f] >= 0):
                        cov[seq_pos] = f
                        seq_pos += 1
                dp_data = np.full(alternatives, -np.inf, np.float64)
                seq_step_c = np.zeros(n_seq, np.float64)
                for x in range(alternatives):
                    dp[x] = -np.inf
                prev_f = int(cov[0])
                has_cov0 = N_f[ti, prev_f] > 0
                ra0 = coded[r, prev_f] if kept[prev_f] else -1
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    xa0 = alternative[x, prev_f]
                    if ra0 < 0:
                        em = 0.0
                    else:
                        if xa0 == ra0:
                            em = 0.0
                        elif xa0 >= 0:
                            em = -_SEQ_MISMATCH_PENALTY
                        else:
                            em = -_SEQ_UNKNOWN_PENALTY
                    dp[x] = em
                    dp_data[x] = (
                        _e_null_entry(E_allele, E_unk, u_map, ti, x, prev_f, xa0) if has_cov0 else 0.0
                    )
                    back[0, x] = x
                seq_tie = False
                for idx in range(1, n_seq):
                    f = int(cov[idx])
                    mass = 0.0
                    for g in range(prev_f + 1, f + 1):
                        mass += hazards[g]
                    prev_f = f
                    rho = -math.expm1(-mass)
                    if rho < floor:
                        rho = floor
                    if rho >= 1.0:
                        c = 0.0
                    else:
                        c = math.log1p(-rho * (1.0 - 1.0 / ka)) - math.log(rho) + math.log(ka)
                    seq_step_c[idx] = c
                    max_seq = -np.inf
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] > max_seq:
                            max_seq = dp[x]
                    tol_prev = _SEQ_TIE_TOL * (1.0 + abs(max_seq)) if np.isfinite(max_seq) else 0.0
                    n_in_band = 0
                    best_prev_data = -np.inf
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] >= max_seq - tol_prev:
                            n_in_band += 1
                            if dp_data[x] > best_prev_data:
                                best_prev_data = dp_data[x]
                    if n_in_band >= 2:
                        seq_tie = True
                    tol_pd = _SEQ_TIE_TOL * (1.0 + abs(best_prev_data)) if np.isfinite(best_prev_data) else 0.0
                    best_prev_seq = -np.inf
                    best_x = 0
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] >= max_seq - tol_prev and dp_data[x] >= best_prev_data - tol_pd:
                            best_prev_seq = dp[x]
                            best_prev_data = dp_data[x]
                            best_x = x
                            break
                    sw_seq = best_prev_seq - c
                    has_cov = N_f[ti, f] > 0
                    ra = coded[r, f] if kept[f] else -1
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        xa = alternative[x, f]
                        if ra < 0:
                            em = 0.0
                        else:
                            if xa == ra:
                                em = 0.0
                            elif xa >= 0:
                                em = -_SEQ_MISMATCH_PENALTY
                            else:
                                em = -_SEQ_UNKNOWN_PENALTY
                        ed = _e_null_entry(E_allele, E_unk, u_map, ti, x, f, xa) if has_cov else 0.0
                        stay_seq = dp[x]
                        stay_data = dp_data[x]
                        scale_x = abs(sw_seq) if abs(sw_seq) >= abs(stay_seq) else abs(stay_seq)
                        tol_x = _SEQ_TIE_TOL * (1.0 + scale_x) if np.isfinite(scale_x) else 0.0
                        if abs(sw_seq - stay_seq) <= tol_x:
                            seq_tie = True
                        scale_d = abs(best_prev_data) if abs(best_prev_data) >= abs(stay_data) else abs(stay_data)
                        tol_d = _SEQ_TIE_TOL * (1.0 + scale_d) if np.isfinite(scale_d) else 0.0
                        if sw_seq > stay_seq + tol_x or (
                            abs(sw_seq - stay_seq) <= tol_x and best_prev_data > stay_data + tol_d
                        ):
                            dp[x] = sw_seq + em
                            dp_data[x] = best_prev_data + ed
                            back[idx, x] = best_x
                        else:
                            dp[x] = stay_seq + em
                            dp_data[x] = stay_data + ed
                            back[idx, x] = x
                max_end_seq = -np.inf
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] > max_end_seq:
                        max_end_seq = dp[x]
                tol_end = _SEQ_TIE_TOL * (1.0 + abs(max_end_seq)) if np.isfinite(max_end_seq) else 0.0
                n_end_band = 0
                best_end_data = -np.inf
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] >= max_end_seq - tol_end:
                        n_end_band += 1
                        if dp_data[x] > best_end_data:
                            best_end_data = dp_data[x]
                if n_end_band >= 2:
                    seq_tie = True
                tol_ed = _SEQ_TIE_TOL * (1.0 + abs(best_end_data)) if np.isfinite(best_end_data) else 0.0
                cur = 0
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] >= max_end_seq - tol_end and dp_data[x] >= best_end_data - tol_ed:
                        cur = x
                        break
                for idx in range(n_seq - 1, -1, -1):
                    z_buf[idx] = cur
                    cur = int(back[idx, cur])
                total_g_seq = 0.0
                total_sw_seq = 0.0
                c_idx = 0
                prev_z = -1
                for idx in range(n_seq):
                    f = int(cov[idx])
                    if N_f[ti, f] > 0:
                        cur_z = int(z_buf[idx])
                        total_g_seq += E_r[ti, f] - _e_null_entry(
                            E_allele, E_unk, u_map, ti, cur_z, f, alternative[cur_z, f]
                        )
                        if c_idx > 0 and cur_z != prev_z:
                            total_sw_seq += step_c[c_idx]
                        prev_z = cur_z
                        c_idx += 1

                # Average forward and reversed z_seq Viterbi whenever any tie occurs.
                if seq_tie and n_seq >= 2:
                    for x in range(alternatives):
                        dp[x] = -np.inf
                        dp_data[x] = -np.inf
                    last_f = int(cov[n_seq - 1])
                    has_cov_last = N_f[ti, last_f] > 0
                    ra_last = coded[r, last_f] if kept[last_f] else -1
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        xa_last = alternative[x, last_f]
                        if ra_last < 0:
                            em = 0.0
                        else:
                            if xa_last == ra_last:
                                em = 0.0
                            elif xa_last >= 0:
                                em = -_SEQ_MISMATCH_PENALTY
                            else:
                                em = -_SEQ_UNKNOWN_PENALTY
                        dp[x] = em
                        dp_data[x] = (
                            _e_null_entry(E_allele, E_unk, u_map, ti, x, last_f, xa_last) if has_cov_last else 0.0
                        )
                        back[n_seq - 1, x] = x
                    for idx in range(n_seq - 2, -1, -1):
                        f = int(cov[idx])
                        c = seq_step_c[idx + 1]
                        max_seq = -np.inf
                        for x in range(alternatives):
                            if exclude and x == r:
                                continue
                            if dp[x] > max_seq:
                                max_seq = dp[x]
                        tol_prev = _SEQ_TIE_TOL * (1.0 + abs(max_seq)) if np.isfinite(max_seq) else 0.0
                        best_prev_data = -np.inf
                        for x in range(alternatives):
                            if exclude and x == r:
                                continue
                            if dp[x] >= max_seq - tol_prev and dp_data[x] > best_prev_data:
                                best_prev_data = dp_data[x]
                        tol_pd = _SEQ_TIE_TOL * (1.0 + abs(best_prev_data)) if np.isfinite(best_prev_data) else 0.0
                        best_prev_seq = -np.inf
                        best_x = 0
                        for x in range(alternatives):
                            if exclude and x == r:
                                continue
                            if dp[x] >= max_seq - tol_prev and dp_data[x] >= best_prev_data - tol_pd:
                                best_prev_seq = dp[x]
                                best_prev_data = dp_data[x]
                                best_x = x
                                break
                        sw_seq = best_prev_seq - c
                        has_cov = N_f[ti, f] > 0
                        ra = coded[r, f] if kept[f] else -1
                        for x in range(alternatives):
                            if exclude and x == r:
                                continue
                            xa = alternative[x, f]
                            if ra < 0:
                                em = 0.0
                            else:
                                if xa == ra:
                                    em = 0.0
                                elif xa >= 0:
                                    em = -_SEQ_MISMATCH_PENALTY
                                else:
                                    em = -_SEQ_UNKNOWN_PENALTY
                            ed = _e_null_entry(E_allele, E_unk, u_map, ti, x, f, xa) if has_cov else 0.0
                            stay_seq = dp[x]
                            stay_data = dp_data[x]
                            scale_x = abs(sw_seq) if abs(sw_seq) >= abs(stay_seq) else abs(stay_seq)
                            tol_x = _SEQ_TIE_TOL * (1.0 + scale_x) if np.isfinite(scale_x) else 0.0
                            scale_d = abs(best_prev_data) if abs(best_prev_data) >= abs(stay_data) else abs(stay_data)
                            tol_d = _SEQ_TIE_TOL * (1.0 + scale_d) if np.isfinite(scale_d) else 0.0
                            if sw_seq > stay_seq + tol_x or (
                                abs(sw_seq - stay_seq) <= tol_x and best_prev_data > stay_data + tol_d
                            ):
                                dp[x] = sw_seq + em
                                dp_data[x] = best_prev_data + ed
                                back[idx, x] = best_x
                            else:
                                dp[x] = stay_seq + em
                                dp_data[x] = stay_data + ed
                                back[idx, x] = x
                    max_end_seq = -np.inf
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] > max_end_seq:
                            max_end_seq = dp[x]
                    tol_end = _SEQ_TIE_TOL * (1.0 + abs(max_end_seq)) if np.isfinite(max_end_seq) else 0.0
                    best_end_data = -np.inf
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] >= max_end_seq - tol_end and dp_data[x] > best_end_data:
                            best_end_data = dp_data[x]
                    tol_ed = _SEQ_TIE_TOL * (1.0 + abs(best_end_data)) if np.isfinite(best_end_data) else 0.0
                    cur = 0
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] >= max_end_seq - tol_end and dp_data[x] >= best_end_data - tol_ed:
                            cur = x
                            break
                    for idx in range(n_seq):
                        z_buf[idx] = cur
                        cur = int(back[idx, cur])
                    total_g_seq_rev = 0.0
                    total_sw_seq_rev = 0.0
                    c_idx = 0
                    prev_z = -1
                    for idx in range(n_seq):
                        f = int(cov[idx])
                        if N_f[ti, f] > 0:
                            cur_z = int(z_buf[idx])
                            total_g_seq_rev += E_r[ti, f] - _e_null_entry(
                                E_allele, E_unk, u_map, ti, cur_z, f, alternative[cur_z, f]
                            )
                            if c_idx > 0 and cur_z != prev_z:
                                total_sw_seq_rev += step_c[c_idx]
                            prev_z = cur_z
                            c_idx += 1
                    total_g_seq = 0.5 * (total_g_seq + total_g_seq_rev)
                    total_sw_seq = 0.5 * (total_sw_seq + total_sw_seq_rev)

                scale_cmp = abs(total_g) if abs(total_g) >= abs(total_g_seq) else abs(total_g_seq)
                tol_cmp = _SEQ_TIE_TOL * (1.0 + scale_cmp) if np.isfinite(scale_cmp) else 0.0
                if total_g_seq < total_g - tol_cmp or (
                    abs(total_g_seq - total_g) <= tol_cmp and total_sw_seq < total_sw
                ):
                    total_g = total_g_seq
                    total_sw = total_sw_seq

            out_g[t0 + ti] = 0.5 * total_g
            out_sw[t0 + ti] = total_sw

    return out_g, out_sw


def _canonical_coded_order(mat: np.ndarray) -> np.ndarray:
    """int64[R] permutation ordering rows by mirror-invariant ``(min(fwd, rev), max(fwd, rev))`` bytes.

    Exact mirror-image pairs (``h1 == h0[::-1]``) intentionally share the same key because reversing the chromosome
    is indistinguishable from swapping the two rows.
    """
    arr = np.asarray(mat, dtype="<i2")
    n_rows = arr.shape[0]
    if n_rows <= 1:
        return np.arange(n_rows, dtype=np.int64)
    keys = []
    for r in range(n_rows):
        fwd = arr[r].tobytes()
        rev = arr[r, ::-1].tobytes()
        keys.append((fwd, rev) if fwd <= rev else (rev, fwd))
    return np.asarray(sorted(range(n_rows), key=keys.__getitem__), dtype=np.int64)


def _writable_contiguous(arr, dtype) -> np.ndarray:
    """C-contiguous writable array of ``dtype`` (zero-copy when already contiguous and writable)."""
    out = np.ascontiguousarray(arr, dtype=dtype)
    return out if out.flags.writeable else out.copy()


def mosaic_evidence_components(
    evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers
):
    """(G_free, sw1) each float64 (T,): canonically permutes ``coded`` / ``alternative`` rows by mirror-invariant
    ``(min(fwd, rev), max(fwd, rev))`` bytes, invokes :func:`_mosaic_evidence_components_kernel`, and returns
    ``(G_free, sw1)`` aligned to the caller's ``tested`` row indices."""
    coded_arr = _writable_contiguous(coded, np.int16)
    alt_arr = _writable_contiguous(alternative, np.int16)
    tested_arr = _writable_contiguous(tested, np.int64)
    cols_arr = _writable_contiguous(columns, np.int64)
    kept_arr = _writable_contiguous(kept, np.bool_)
    partial_arr = _writable_contiguous(partial, np.bool_)
    haz_arr = _writable_contiguous(hazards, np.float64)
    excl = bool(exclude)
    rows = coded_arr.shape[0]
    if rows > 1:
        coded_order = _canonical_coded_order(coded_arr)
        inv_coded = np.empty(rows, dtype=np.int64)
        inv_coded[coded_order] = np.arange(rows, dtype=np.int64)
        coded_canon = np.ascontiguousarray(coded_arr[coded_order], dtype=np.int16)
        tested_canon = np.ascontiguousarray(inv_coded[tested_arr], dtype=np.int64) if tested_arr.size else tested_arr
        if excl:
            alt_canon = np.ascontiguousarray(alt_arr[coded_order], dtype=np.int16)
        else:
            alt_order = _canonical_coded_order(alt_arr)
            alt_canon = np.ascontiguousarray(alt_arr[alt_order], dtype=np.int16)
    else:
        coded_canon = coded_arr
        tested_canon = tested_arr
        if excl:
            alt_canon = alt_arr
        else:
            alt_order = _canonical_coded_order(alt_arr)
            alt_canon = np.ascontiguousarray(alt_arr[alt_order], dtype=np.int16)
    return _mosaic_evidence_components_kernel(
        evidence,
        cols_arr,
        kept_arr,
        partial_arr,
        haz_arr,
        coded_canon,
        tested_canon,
        alt_canon,
        excl,
        float(floor),
        int(workers),
    )


def mosaic_evidence(evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers):
    """float64 (T,): G_free = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]] for each tested row r = tested[t]."""
    return mosaic_evidence_components(
        evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers
    )[0]


def working_bytes(sites: int, founders: int, threads: int) -> int:
    """Monotonic upper bound (bytes) on one mosaic_evidence call over a span of ``sites`` sites for a panel of at most
    ``founders`` rows on ``threads`` worker threads: covers adaptive checkpointed tracebacks, both 2-byte sample-batch
    buffers (``batch_path`` and ``batch_path_rev`` live simultaneously), the capped accumulation strip and uint8-backed
    mosaic DP for every k' <= founders (no strip-size sawtooth), plus retained span inputs."""
    n_sites = max(1, int(sites))
    k = max(1, int(founders))
    w = max(1, int(threads))
    states = k * (k + 1) // 2
    chk_step = max(CHECKPOINT_STEP, math.isqrt(n_sites))
    n_chk = max(1, (n_sites + chk_step - 1) // chk_step)
    max_batch = max(SAMPLE_BATCH, _BATCH_BUF_BUDGET // (n_sites * 4))
    batch_cap = min(max(w, SAMPLE_BATCH), max_batch)
    active = min(w, batch_cap)
    per_worker = (
        8 * n_chk * states
        + 4 * n_chk
        + (chk_step + 1) * (states + k + 6)
    )
    batch_buf = 2 * batch_cap * n_sites * 2
    row_bytes_max = max(1, n_sites * (36 + 8 * k))
    # Monotonic upper bounds over all 1 <= k' <= k (strip(k') <= k' and bounded by _ACCUM_BUDGET_BYTES).
    accum_ub = min(k * row_bytes_max, max(row_bytes_max, _ACCUM_BUDGET_BYTES))
    strip_ub = max(1, min(k, _ACCUM_BUDGET_BYTES // max(1, n_sites * 28)))
    coded = 4 * k * n_sites
    # +6 * n_sites for alt_unk (bool), coded_unk (bool), and u_map (int32).
    span_buf = (24 + 2 * k) * n_sites
    z_dp = min(w, strip_ub) * (13 + k) * n_sites
    return int(max(active * per_worker, z_dp) + batch_buf + accum_ub + coded + span_buf)


class FounderGate:
    """The founder gate of one span's prepared panels (a join batch or a refinement component).

    panels: the span's PreparedPanels (block 0 = its first block); genetic_map: the contig's ChromosomeGeneticMap;
    evidence: float32 (S, L_e, 3) centred likelihoods holding the span's sites (the role's scoring view, the array
    the count decisions score); columns: int64 (L,) the evidence column of each span site in block order, or None for
    the panels' own site ranges (evidence over the contig). Panels' rows are given as int K x B prepared-row indices
    over the span's first B blocks. Span inputs and mosaic statistics are cached and serialized by an internal lock so
    concurrent count decisions share cache entries without duplicating peak working memory.
    """

    def __init__(
        self,
        panels: Sequence,
        genetic_map,
        evidence,
        columns=None,
        *,
        reset_rate: float = DEFAULT_RESET_RATE,
        map_probability_floor: float = MAP_PROBABILITY_FLOOR,
        leaves: Sequence[np.ndarray] | None = None,
    ):
        self.panels = tuple(panels)
        self.genetic_map = genetic_map
        self.evidence = np.ascontiguousarray(evidence, dtype=np.float32)
        self.columns = None if columns is None else np.ascontiguousarray(columns, dtype=np.int64).copy()
        self.reset_rate = float(reset_rate)
        self.map_probability_floor = float(map_probability_floor)
        self.leaves = None if leaves is None else tuple(np.ascontiguousarray(leaf, dtype=np.int16) for leaf in leaves)
        if self.leaves is not None and len(self.leaves) != len(self.panels):
            raise ValueError(
                f"leaves length ({len(self.leaves)}) must match panels length ({len(self.panels)})"
            )
        self._lock = threading.RLock()
        self._spans: dict[int, tuple] = {}
        self._panel_evidence: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._row_evidence: dict[tuple, tuple[float, float]] = {}

    # ---------------------------------------------------------------- the decisions (the rule)

    def admits(self, rows, founder: int, decision: str, threshold, alternative=None) -> bool:
        """Whether a count decision of kind ``decision`` ("join_birth", "join_death" or "refinement") may keep or add
        the larger panel ``rows`` (int K1 x B prepared rows over the span) whose extra row is ``founder``: its
        residual non-dropout evidence against the shared copying-model mosaic through ``alternative`` (int K x B, the
        decision's smaller panel; None or empty: the other rows of ``rows``) exceeds the decision's path-code
        threshold C_K = ``threshold`` (None: open). For ``join_birth`` (where only the candidate birth row of an
        unsorted panel is queried) or when ``strip_size < K1`` on an unrefitted subset, evaluates only ``founder`` in
        one pi+ pass rather than all K1 rows."""
        if decision not in DECISIONS:
            raise ValueError(f"unknown count decision {decision!r}")
        if threshold is None:
            return True
        if alternative is None or len(alternative) == 0:
            rows_arr = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
            if decision == "join_birth" or self.strip_size(rows_arr) < rows_arr.shape[0]:
                return self._single_self_evidence_pair(rows_arr, int(founder))[0] > float(threshold)
        return self.carrier_evidence(rows, int(founder), alternative) > float(threshold)

    def bound_skips(self, rows, threshold) -> bool:
        """Whether the refinement's deletion bound may prove the keep of panel ``rows`` (int K1 x B) without a count
        decision: only if every row's evidence against the other rows exceeds the bound's path-code threshold
        ``threshold`` (None: the bound decides alone)."""
        if threshold is None:
            return True
        return all(float(value) > float(threshold) for value in self.panel_evidence(rows))

    # ---------------------------------------------------------------- statistics

    def strip_size(self, rows, alternative=None) -> int:
        """Maximum tested rows evaluated in one shared pi+ strip without exceeding _ACCUM_BUDGET_BYTES."""
        arr = np.asarray(rows)
        _, _, partial, _, offsets, _ = self.span(int(arr.shape[1]))
        length = int(offsets[-1])
        alt_rows = (
            int(arr.shape[0])
            if (alternative is None or len(alternative) == 0)
            else int(np.asarray(alternative).shape[0])
        )
        n_partial = int(np.count_nonzero(partial))
        n_channels = 3 if n_partial > 0 else 2
        row_bytes = max(1, length * (n_channels * 8 + 12) + n_partial * alt_rows * 8)
        return max(1, _ACCUM_BUDGET_BYTES // row_bytes)

    def prefetch(self, rows, founders: Sequence[int], alternative) -> None:
        """Populate cached carrier evidence (G_free and sw1) for every row in ``founders`` of ``rows`` against
        ``alternative`` in one shared pi+ pass (when more than one row is missing from the cache)."""
        if alternative is None or len(alternative) == 0:
            self._panel_evidence_components(rows)
            return
        rows = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        alternative = np.ascontiguousarray(np.asarray(alternative, dtype=np.int64))
        r_bytes, a_bytes = rows.tobytes(), alternative.tobytes()
        with self._lock:
            missing = []
            seen = set()
            for f in founders:
                fi = int(f)
                if fi in seen:
                    continue
                seen.add(fi)
                key = (rows.shape, r_bytes, fi, alternative.shape, a_bytes)
                if key not in self._row_evidence:
                    missing.append(fi)
            if not missing:
                return
            g_vals, sw_vals = self._mosaic_evidence_components(
                rows, np.asarray(missing, dtype=np.int64), alternative, False
            )
            for fi, g_val, sw_val in zip(missing, g_vals, sw_vals):
                self._row_evidence[(rows.shape, r_bytes, fi, alternative.shape, a_bytes)] = (float(g_val), float(sw_val))

    def _single_self_evidence_pair(self, rows: np.ndarray, founder: int) -> tuple[float, float]:
        """(G_free, sw1) of one row ``founder`` of ``rows`` against the other rows of ``rows`` in a single pi+ pass.
        Reuses the panel cache when already populated, otherwise caches per-row under ``(rows, founder, None)``."""
        r_bytes = rows.tobytes()
        panel_key = (rows.shape, r_bytes)
        row_key = (rows.shape, r_bytes, founder, None)
        with self._lock:
            panel_found = self._panel_evidence.get(panel_key)
            if panel_found is not None:
                return float(panel_found[0][founder]), float(panel_found[1][founder])
            found = self._row_evidence.get(row_key)
            if found is None:
                g_vals, sw_vals = self._mosaic_evidence_components(
                    rows, np.asarray([founder], dtype=np.int64), rows, True
                )
                found = (float(g_vals[0]), float(sw_vals[0]))
                self._row_evidence[row_key] = found
            return found

    def _carrier_evidence_pair(self, rows, founder: int, alternative=None) -> tuple[float, float]:
        """(G_free, sw1) in nats of row ``founder`` of panel ``rows`` against ``alternative``. Cached."""
        if alternative is None or len(alternative) == 0:
            g_arr, sw_arr = self._panel_evidence_components(rows)
            idx = int(founder)
            return float(g_arr[idx]), float(sw_arr[idx])
        rows = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        alternative = np.ascontiguousarray(np.asarray(alternative, dtype=np.int64))
        key = (rows.shape, rows.tobytes(), int(founder), alternative.shape, alternative.tobytes())
        with self._lock:
            found = self._row_evidence.get(key)
            if found is None:
                g_vals, sw_vals = self._mosaic_evidence_components(
                    rows, np.asarray([int(founder)], np.int64), alternative, False
                )
                found = (float(g_vals[0]), float(sw_vals[0]))
                self._row_evidence[key] = found
            return found

    def carrier_evidence(self, rows, founder: int, alternative=None) -> float:
        """G_free (nats) of row ``founder`` of panel ``rows`` (int K1 x B) against ``alternative`` (int K x B; None or
        empty: the other rows of ``rows``). Cached."""
        return self._carrier_evidence_pair(rows, founder, alternative)[0]

    def carrier_evidence_with_switches(self, rows, founder: int, alternative=None) -> float:
        """G_free + sw1 (nats) of row ``founder`` of panel ``rows`` against ``alternative``: residual non-dropout
        sequence evidence plus the 1-D mosaic's own genetic-map switch cost. Shares the carrier_evidence cache."""
        g_free, sw1 = self._carrier_evidence_pair(rows, founder, alternative)
        return g_free + sw1

    def _panel_evidence_components(self, rows) -> tuple[np.ndarray, np.ndarray]:
        """(G_free, sw1) each float64 (K1,) for every row of panel ``rows`` against its other rows. Cached."""
        rows = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        key = (rows.shape, rows.tobytes())
        with self._lock:
            found = self._panel_evidence.get(key)
            if found is None:
                found = self._mosaic_evidence_components(rows, np.arange(rows.shape[0], dtype=np.int64), rows, True)
                self._panel_evidence[key] = found
            return found

    def panel_evidence(self, rows) -> np.ndarray:
        """float64 (K1,): G_free of every row of panel ``rows`` (int K1 x B) against the panel's other rows (in
        ceil(K1 / strip_size) shared pi+ passes, one pass whenever K1 <= strip_size). Cached per panel."""
        return self._panel_evidence_components(rows)[0]

    def _mosaic_evidence_components(self, rows, tested, alternative, exclude) -> tuple[np.ndarray, np.ndarray]:
        """mosaic_evidence_components of panel ``rows`` for rows ``tested`` against ``alternative``."""
        if rows.shape[0] > MAX_ROWS:
            raise ValueError(f"the founder gate's traceback holds at most {MAX_ROWS} rows")
        with self._lock:
            columns, kept, partial, hazards, offsets, leaves = self.span(int(rows.shape[1]))
            coded = self.coded(rows, offsets, leaves)
            coded_alternative = coded if exclude else self.coded(alternative, offsets, leaves)
            return mosaic_evidence_components(
                self.evidence,
                columns,
                kept,
                partial,
                hazards,
                coded,
                np.ascontiguousarray(tested, dtype=np.int64),
                coded_alternative,
                bool(exclude),
                float(self.map_probability_floor),
                int(numba.get_num_threads()),
            )

    # ---------------------------------------------------------------- span inputs

    def span(self, blocks: int):
        """The objective's arrays over the span's first ``blocks`` blocks, as founder refinement's ComponentWorkspace
        builds them: (evidence columns int64 (L,), kept bool (L,): kept sites with a called row, partial bool (L,):
        kept sites with an uncalled row, map hazards float64 (L,), block offsets int64 (B + 1,), coded leaves)."""
        with self._lock:
            found = self._spans.get(blocks)
            if found is None:
                panels = self.panels[:blocks]
                if self.columns is None:
                    columns = np.concatenate(
                        [np.arange(int(p.site_start), int(p.site_start) + int(p.sites), dtype=np.int64) for p in panels]
                    )
                else:
                    columns = self.columns[: sum(int(p.sites) for p in panels)].copy()
                kept = np.concatenate(
                    [np.asarray(p.kept, np.bool_) & np.any(np.asarray(p.inference) >= 0, axis=0) for p in panels]
                )
                partial = kept & np.concatenate([np.any(np.asarray(p.inference) < 0, axis=0) for p in panels])
                positions = np.concatenate([np.asarray(p.positions, np.int64) for p in panels])
                hazards = map_hazards(positions, self.genetic_map, self.reset_rate, self.map_probability_floor)
                offsets = np.asarray([0, *np.cumsum([int(p.sites) for p in panels])], np.int64)
                found = (
                    np.ascontiguousarray(columns, dtype=np.int64),
                    np.ascontiguousarray(kept),
                    np.ascontiguousarray(partial),
                    np.ascontiguousarray(hazards, dtype=np.float64),
                    offsets,
                    [coded_leaf(p) for p in panels] if self.leaves is None else list(self.leaves[:blocks]),
                )
                self._spans[blocks] = found
            return found

    @staticmethod
    def coded(rows, offsets, leaves):
        """int16 (K, L): the coded calls of panel ``rows`` (int K x B) along the span (coded_leaf per block)."""
        rows = np.asarray(rows, dtype=np.int64)
        coded = np.empty((rows.shape[0], int(offsets[-1])), np.int16)
        for block in range(rows.shape[1]):
            coded[:, offsets[block] : offsets[block + 1]] = leaves[block][rows[:, block]]
        return coded


def founder_gate(
    panels,
    genetic_map,
    evidence,
    columns=None,
    *,
    reset_rate: float = DEFAULT_RESET_RATE,
    map_probability_floor: float = MAP_PROBABILITY_FLOOR,
    leaves: Sequence[np.ndarray] | None = None,
) -> FounderGate | None:
    """The founder gate of a span (a join batch or a refinement component) for its count decisions (FounderGate's
    arguments); None for a span without a map or evidence (unit fixtures of other machinery), which leaves the
    path-code test alone."""
    if genetic_map is None or evidence is None:
        return None
    return FounderGate(
        panels,
        genetic_map,
        evidence,
        columns,
        reset_rate=reset_rate,
        map_probability_floor=map_probability_floor,
        leaves=leaves,
    )


__all__ = [
    "CHECKPOINT_STEP",
    "DECISIONS",
    "MAX_ROWS",
    "SAMPLE_BATCH",
    "FounderGate",
    "founder_gate",
    "mosaic_evidence",
    "mosaic_evidence_components",
    "working_bytes",
]
