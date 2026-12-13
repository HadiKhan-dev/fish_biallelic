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
from haplotype_reconstruction.science.shared.emissions import CENTRED_FLOOR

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
_BATCH_BUF_BUDGET = 64 << 20
_ACCUM_BUDGET_BYTES = 256 << 20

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
    inline="always",
    nogil=True,
)
def _site_emissions(p0, p1, p2, part, out):
    out[0] = _robust(p0)
    out[1] = _robust(p1)
    out[2] = _robust(p2)
    if part:
        out[3] = _robust(0.5 * (p0 + p1))
        out[4] = _robust(0.5 * (p1 + p2))
        out[5] = _robust(0.25 * (p0 + p2) + 0.5 * p1)
        out[6] = _robust(0.5 * (p0 + p2))


@kernel(overloads=_MOSAIC_OVERLOADS, cache=True, parallel=True, nogil=True)
def mosaic_evidence_components(evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers):
    """(G_free, sw1) each float64 (T,): for each tested row r = tested[t] of panel ``coded`` (int16 (K1, L))
    against ``alternative`` (int16 (K_a, L); exclude: leave row r out of alternative):
    - G_free[t] = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]] (residual non-dropout sequence evidence),
    - sw1[t] = sum_{switches j of z} c(rho_j, K_a) (the 1-D mosaic's own genetic-map switch cost).

    Samples are processed in deterministic batches of up to ``batch_cap`` (sized from ``workers``, floored at
    SAMPLE_BATCH and capped by _BATCH_BUF_BUDGET): within each batch, samples decode pi+_s in parallel using
    checkpointed Viterbi (stride CHECKPOINT_STEP: O((L / CHECKPOINT_STEP + CHECKPOINT_STEP) Q) per worker), then
    accumulate E_r, E_null and N_f in strict ascending sample order (parallel over tested rows when T > 1, or over
    alternative rows when T == 1) so the output is bitwise invariant to thread count."""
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

    # Strip tested rows if E_null (strip, alternatives, length) would exceed _ACCUM_BUDGET_BYTES.
    row_bytes = max(1, alternatives * length * 8)
    strip_size = max(1, min(tests, _ACCUM_BUDGET_BYTES // row_bytes))
    n_chk = (length + CHECKPOINT_STEP - 1) // CHECKPOINT_STEP
    if n_chk < 1:
        n_chk = 1

    # Size sample batches to keep all workers busy while keeping batch buffers within _BATCH_BUF_BUDGET.
    max_batch = max(SAMPLE_BATCH, _BATCH_BUF_BUDGET // max(1, length * 6))
    batch_cap = workers if workers > SAMPLE_BATCH else SAMPLE_BATCH
    if batch_cap > max_batch:
        batch_cap = max_batch
    if batch_cap > samples:
        batch_cap = samples
    if batch_cap < 1:
        batch_cap = 1

    batch_n = np.empty(batch_cap, np.int64)
    batch_sites = np.empty((batch_cap, length), np.int32)
    batch_path = np.empty((batch_cap, length), np.uint16)

    for t0 in range(0, tests, strip_size):
        t1 = min(tests, t0 + strip_size)
        ts = t1 - t0
        E_r = np.zeros((ts, length), np.float64)
        E_null = np.zeros((ts, alternatives, length), np.float64)
        N_f = np.zeros((ts, length), np.int64)

        for s0 in range(0, samples, batch_cap):
            s1 = min(samples, s0 + batch_cap)
            bs = s1 - s0
            # Decode pi+_s in parallel across the batch using checkpointed Viterbi.
            for bi in numba.prange(bs):
                s = s0 + bi
                em = np.empty(7, np.float64)
                score = np.empty(states, np.float64)
                following = np.empty(states, np.float64)
                row_best = np.empty(rows, np.float64)
                step_cost = np.empty(length, np.float64)
                chk_score = np.empty((n_chk, states), np.float64)

                # Forward pass: record informative sites, switch costs, and checkpoints every CHECKPOINT_STEP sites.
                n = 0
                mass = 0.0
                seen = False
                for f in range(length):
                    if seen:
                        mass += hazards[f]
                    if not kept[f]:
                        continue
                    column = columns[f]
                    p0 = np.float64(evidence[s, column, 0])
                    p1 = np.float64(evidence[s, column, 1])
                    p2 = np.float64(evidence[s, column, 2])
                    raw0 = evidence[s, column, 0]
                    raw1 = evidence[s, column, 1]
                    if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == evidence[s, column, 2]):
                        continue
                    _site_emissions(p0, p1, p2, partial[f], em)
                    batch_sites[bi, n] = f
                    if not seen:
                        for q_idx in range(states):
                            score[q_idx] = em[pair_code7(coded[first[q_idx], f], coded[second[q_idx], f])]
                        for q_idx in range(states):
                            chk_score[0, q_idx] = score[q_idx]
                        step_cost[0] = 0.0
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
                    step_cost[n] = cost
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
                    if n % CHECKPOINT_STEP == 0:
                        c_idx = n // CHECKPOINT_STEP
                        for q_idx in range(states):
                            chk_score[c_idx, q_idx] = score[q_idx]
                    n += 1

                batch_n[bi] = n
                if n == 0:
                    continue

                # Terminal argmax (strict >)
                best_q = 0
                for cand in range(states):
                    if score[cand] > score[best_q]:
                        best_q = cand
                batch_path[bi, n - 1] = best_q

                # Chunked backward traceback from checkpointed forward scores
                choice = np.empty((CHECKPOINT_STEP + 1, states), np.uint8)
                partner = np.empty((CHECKPOINT_STEP + 1, rows), np.uint8)
                best_pair = np.empty(CHECKPOINT_STEP + 1, np.uint16)
                last_c = (n - 1) // CHECKPOINT_STEP
                cur_q = best_q
                for c_idx in range(last_c, -1, -1):
                    lo = c_idx * CHECKPOINT_STEP
                    hi = (c_idx + 1) * CHECKPOINT_STEP
                    if hi > n - 1:
                        hi = n - 1
                    if hi == lo:
                        batch_path[bi, lo] = cur_q
                        continue
                    for q_idx in range(states):
                        score[q_idx] = chk_score[c_idx, q_idx]
                    for j in range(lo + 1, hi + 1):
                        off = j - lo
                        f = batch_sites[bi, j]
                        column = columns[f]
                        p0 = np.float64(evidence[s, column, 0])
                        p1 = np.float64(evidence[s, column, 1])
                        p2 = np.float64(evidence[s, column, 2])
                        _site_emissions(p0, p1, p2, partial[f], em)
                        cost = step_cost[j]
                        for x in range(rows):
                            row_best[x] = -np.inf
                        overall = -np.inf
                        overall_pair = 0
                        for q_idx in range(states):
                            a = first[q_idx]
                            b = second[q_idx]
                            u = score[q_idx]
                            if u > row_best[a]:
                                row_best[a] = u
                                partner[off, a] = b
                            if u > row_best[b]:
                                row_best[b] = u
                                partner[off, b] = a
                            if u > overall:
                                overall = u
                                overall_pair = q_idx
                        best_pair[off] = overall_pair
                        for q_idx in range(states):
                            a = first[q_idx]
                            b = second[q_idx]
                            best = score[q_idx]
                            mv = 0
                            val = row_best[a] - cost
                            if val > best:
                                best = val
                                mv = 1
                            val = row_best[b] - cost
                            if val > best:
                                best = val
                                mv = 2
                            val = overall - 2.0 * cost
                            if val > best:
                                best = val
                                mv = 3
                            choice[off, q_idx] = mv
                            following[q_idx] = best + em[pair_code7(coded[a, f], coded[b, f])]
                        for q_idx in range(states):
                            score[q_idx] = following[q_idx]
                    for j in range(hi, lo, -1):
                        off = j - lo
                        mv = choice[off, cur_q]
                        if mv == 1 or mv == 2:
                            held = first[cur_q] if mv == 1 else second[cur_q]
                            other = np.int64(partner[off, held])
                            low = held if held <= other else other
                            high = other if held <= other else held
                            cur_q = low * rows - low * (low - 1) // 2 + (high - low)
                        elif mv == 3:
                            cur_q = np.int64(best_pair[off])
                        batch_path[bi, j - 1] = cur_q

            # Accumulate E_r, E_null, N_f in strict ascending sample order (bitwise thread-invariant).
            if ts > 1:
                for ti in numba.prange(ts):
                    r = tested[t0 + ti]
                    em = np.empty(7, np.float64)
                    for bi in range(bs):
                        s = s0 + bi
                        n = batch_n[bi]
                        for j in range(n):
                            q_idx = batch_path[bi, j]
                            a = first[q_idx]
                            b = second[q_idx]
                            if a != r and b != r:
                                continue
                            f = batch_sites[bi, j]
                            column = columns[f]
                            p0 = np.float64(evidence[s, column, 0])
                            p1 = np.float64(evidence[s, column, 1])
                            p2 = np.float64(evidence[s, column, 2])
                            _site_emissions(p0, p1, p2, partial[f], em)
                            dbl = a == r and b == r
                            p = b if a == r else a
                            ra = coded[r, f]
                            pa = coded[p, f]
                            er = em[pair_code7(ra, pa)]
                            N_f[ti, f] += 1
                            E_r[ti, f] += er
                            for x in range(alternatives):
                                if exclude and x == r:
                                    continue
                                xa = alternative[x, f]
                                ea = em[pair_code7(xa, xa)] if dbl else em[pair_code7(xa, pa)]
                                if (not dbl) and ra >= 0 and xa >= 0 and pa >= 0 and ra != xa and ra == pa:
                                    en = er if er > ea else ea
                                else:
                                    en = ea
                                E_null[ti, x, f] += en
            else:
                # Single tested row: accumulate E_r/N_f once, then parallelize over alternative rows x.
                r = tested[t0]
                em0 = np.empty(7, np.float64)
                for bi in range(bs):
                    s = s0 + bi
                    n = batch_n[bi]
                    for j in range(n):
                        q_idx = batch_path[bi, j]
                        a = first[q_idx]
                        b = second[q_idx]
                        if a != r and b != r:
                            continue
                        f = batch_sites[bi, j]
                        column = columns[f]
                        p0 = np.float64(evidence[s, column, 0])
                        p1 = np.float64(evidence[s, column, 1])
                        p2 = np.float64(evidence[s, column, 2])
                        _site_emissions(p0, p1, p2, partial[f], em0)
                        p = b if a == r else a
                        N_f[0, f] += 1
                        E_r[0, f] += em0[pair_code7(coded[r, f], coded[p, f])]
                for x in numba.prange(alternatives):
                    if exclude and x == r:
                        continue
                    em = np.empty(7, np.float64)
                    for bi in range(bs):
                        s = s0 + bi
                        n = batch_n[bi]
                        for j in range(n):
                            q_idx = batch_path[bi, j]
                            a = first[q_idx]
                            b = second[q_idx]
                            if a != r and b != r:
                                continue
                            f = batch_sites[bi, j]
                            column = columns[f]
                            p0 = np.float64(evidence[s, column, 0])
                            p1 = np.float64(evidence[s, column, 1])
                            p2 = np.float64(evidence[s, column, 2])
                            _site_emissions(p0, p1, p2, partial[f], em)
                            dbl = a == r and b == r
                            p = b if a == r else a
                            ra = coded[r, f]
                            pa = coded[p, f]
                            xa = alternative[x, f]
                            er = em[pair_code7(ra, pa)]
                            ea = em[pair_code7(xa, xa)] if dbl else em[pair_code7(xa, pa)]
                            if (not dbl) and ra >= 0 and xa >= 0 and pa >= 0 and ra != xa and ra == pa:
                                en = er if er > ea else ea
                            else:
                                en = ea
                            E_null[0, x, f] += en

        # Fit ONE shared copying-model mosaic z per tested row and sum residual non-dropout evidence.
        for ti in numba.prange(ts):
            r = tested[t0 + ti]
            cov = np.empty(length, np.int64)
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
            back = np.empty((alloc_n, alternatives), np.int16)
            dp = np.full(alternatives, -np.inf, np.float64)
            step_c = np.zeros(n_cov, np.float64)
            prev_f = cov[0]
            inv0 = 1.0 / float(N_f[ti, prev_f])
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                dp[x] = E_null[ti, x, prev_f] * inv0
                back[0, x] = x
            for idx in range(1, n_cov):
                f = cov[idx]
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
                best_x = 0
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] > best_prev:
                        best_prev = dp[x]
                        best_x = x
                inv_n = 1.0 / float(N_f[ti, f])
                sw_val = best_prev - c
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if sw_val > dp[x]:
                        dp[x] = sw_val + E_null[ti, x, f] * inv_n
                        back[idx, x] = best_x
                    else:
                        dp[x] += E_null[ti, x, f] * inv_n
                        back[idx, x] = x
            best_end = -np.inf
            cur = 0
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                if dp[x] > best_end:
                    best_end = dp[x]
                    cur = x
            # Traceback z_data from n_cov - 1 down to 0, summing E_r[f] - E_null[z_f, f] and z's own switch costs
            # in ascending site order via buffer.
            z_buf = np.empty(alloc_n, np.int16)
            for idx in range(n_cov - 1, -1, -1):
                z_buf[idx] = cur
                cur = int(back[idx, cur])
            total_g = 0.0
            total_sw = 0.0
            for idx in range(n_cov):
                f = cov[idx]
                total_g += E_r[ti, f] - E_null[ti, int(z_buf[idx]), f]
                if idx > 0 and z_buf[idx] != z_buf[idx - 1]:
                    total_sw += step_c[idx]

            # Also fit a single-copy haplotype-sequence copying mosaic z_seq (S-invariant, 0/1 symmetric) over all
            # covered or kept-called sites using the lexicographic additive pair (dp_seq, dp_data): discrete ties in
            # sequence score break strictly by higher cohort data score E_null, preserving exact chromosome-mirror
            # symmetry and alternative row-order invariance. Covered-to-covered step_c[:n_cov] stays intact so
            # total_sw_seq is measured on covered transitions only.
            if has_called_seq:
                seq_pos = 0
                for f in range(length):
                    if N_f[ti, f] > 0 or (kept[f] and coded[r, f] >= 0):
                        cov[seq_pos] = f
                        seq_pos += 1
                dp_data = np.full(alternatives, -np.inf, np.float64)
                for x in range(alternatives):
                    dp[x] = -np.inf
                prev_f = cov[0]
                has_cov0 = N_f[ti, prev_f] > 0
                ra0 = coded[r, prev_f] if kept[prev_f] else -1
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if ra0 < 0:
                        em = 0.0
                    else:
                        xa = alternative[x, prev_f]
                        if xa == ra0:
                            em = 0.0
                        elif xa >= 0:
                            em = -_SEQ_MISMATCH_PENALTY
                        else:
                            em = -_SEQ_UNKNOWN_PENALTY
                    dp[x] = em
                    dp_data[x] = E_null[ti, x, prev_f] if has_cov0 else 0.0
                    back[0, x] = x
                for idx in range(1, n_seq):
                    f = cov[idx]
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
                    # Two-pass row-order-invariant lexicographic maximum of (dp[x], dp_data[x]).
                    max_seq = -np.inf
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] > max_seq:
                            max_seq = dp[x]
                    tol_prev = _SEQ_TIE_TOL * (1.0 + abs(max_seq))
                    best_prev_seq = -np.inf
                    best_prev_data = -np.inf
                    best_x = 0
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if dp[x] >= max_seq - tol_prev and dp_data[x] > best_prev_data:
                            best_prev_seq = dp[x]
                            best_prev_data = dp_data[x]
                            best_x = x
                    sw_seq = best_prev_seq - c
                    has_cov = N_f[ti, f] > 0
                    ra = coded[r, f] if kept[f] else -1
                    for x in range(alternatives):
                        if exclude and x == r:
                            continue
                        if ra < 0:
                            em = 0.0
                        else:
                            xa = alternative[x, f]
                            if xa == ra:
                                em = 0.0
                            elif xa >= 0:
                                em = -_SEQ_MISMATCH_PENALTY
                            else:
                                em = -_SEQ_UNKNOWN_PENALTY
                        ed = E_null[ti, x, f] if has_cov else 0.0
                        stay_seq = dp[x]
                        stay_data = dp_data[x]
                        scale_x = abs(sw_seq) if abs(sw_seq) >= abs(stay_seq) else abs(stay_seq)
                        tol_x = _SEQ_TIE_TOL * (1.0 + scale_x)
                        if sw_seq > stay_seq + tol_x or (
                            abs(sw_seq - stay_seq) <= tol_x and best_prev_data > stay_data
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
                tol_end = _SEQ_TIE_TOL * (1.0 + abs(max_end_seq))
                best_end_data = -np.inf
                cur = 0
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] >= max_end_seq - tol_end and dp_data[x] > best_end_data:
                        best_end_data = dp_data[x]
                        cur = x
                for idx in range(n_seq - 1, -1, -1):
                    z_buf[idx] = cur
                    cur = int(back[idx, cur])
                total_g_seq = 0.0
                total_sw_seq = 0.0
                c_idx = 0
                prev_z = -1
                for idx in range(n_seq):
                    f = cov[idx]
                    if N_f[ti, f] > 0:
                        cur_z = int(z_buf[idx])
                        total_g_seq += E_r[ti, f] - E_null[ti, cur_z, f]
                        if c_idx > 0 and cur_z != prev_z:
                            total_sw_seq += step_c[c_idx]
                        prev_z = cur_z
                        c_idx += 1
                if total_g_seq < total_g or (total_g_seq == total_g and total_sw_seq < total_sw):
                    total_g = total_g_seq
                    total_sw = total_sw_seq

            out_g[t0 + ti] = total_g
            out_sw[t0 + ti] = total_sw

    return out_g, out_sw


def mosaic_evidence(evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers):
    """float64 (T,): G_free = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]] for each tested row r = tested[t]."""
    return mosaic_evidence_components(
        evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers
    )[0]


def working_bytes(sites: int, founders: int, threads: int) -> int:
    """Monotonic upper bound (bytes) on one mosaic_evidence call over a span of ``sites`` sites for a panel of at most
    ``founders`` rows on ``threads`` worker threads: covers checkpointed tracebacks, the capped accumulation strip and
    mosaic DP for every k' <= founders (no strip-size sawtooth), plus retained span inputs."""
    n_sites = max(1, int(sites))
    k = max(1, int(founders))
    w = max(1, int(threads))
    states = k * (k + 1) // 2
    max_batch = max(SAMPLE_BATCH, _BATCH_BUF_BUDGET // (n_sites * 6))
    batch_cap = min(max(w, SAMPLE_BATCH), max_batch)
    active = min(w, batch_cap)
    n_chk = max(1, (n_sites + CHECKPOINT_STEP - 1) // CHECKPOINT_STEP)
    per_worker = (
        8 * n_chk * states
        + 8 * n_sites
        + (CHECKPOINT_STEP + 1) * (states + k + 2)
    )
    batch_buf = batch_cap * n_sites * 6
    row_bytes = max(1, k * n_sites * 8)
    # Monotonic upper bounds over all 1 <= k' <= k (strip(k') <= k' and strip(k') * k' <= _ACCUM_BUDGET_BYTES / (8 L)).
    e_null = min(k * row_bytes, max(row_bytes, _ACCUM_BUDGET_BYTES))
    strip_ub = max(1, min(k, math.isqrt(_ACCUM_BUDGET_BYTES // max(1, n_sites * 8))))
    e_r_nf = strip_ub * n_sites * 16
    coded = 4 * k * n_sites
    span_buf = (18 + 2 * k) * n_sites
    z_dp = min(w, strip_ub) * 18 * n_sites + (e_null // 4)
    return int(max(active * per_worker, z_dp) + batch_buf + e_null + e_r_nf + coded + span_buf)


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
    ):
        self.panels = tuple(panels)
        self.genetic_map = genetic_map
        self.evidence = np.ascontiguousarray(evidence, dtype=np.float32)
        self.columns = None if columns is None else np.ascontiguousarray(columns, dtype=np.int64).copy()
        self.reset_rate = float(reset_rate)
        self.map_probability_floor = float(map_probability_floor)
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
        length = int(self.span(int(arr.shape[1]))[4][-1])
        alt_rows = int(arr.shape[0]) if (alternative is None or len(alternative) == 0) else int(np.asarray(alternative).shape[0])
        return max(1, _ACCUM_BUDGET_BYTES // max(1, alt_rows * length * 8))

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
                    [coded_leaf(p) for p in panels],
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
