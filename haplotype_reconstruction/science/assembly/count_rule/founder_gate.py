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
   memory at K = 30). Ties are detected strictly along the traced optimal path (bit 7 of ``choice[off, qi]``) so only
   genuinely tied samples run the reversed Viterbi pass.
2. Site-level grouped hemizygous-deletion / allelic-dropout null (``site_max``) for each carrier s copying r with
   partner p at span site f and each candidate row x of A:
   - Group A (HOM-over-HET dropout-susceptible carriers): heterozygous carriers (p != r) with called r_f == p_f in
     {0, 1}, evaluated against the opposite called allele x_f = 1 - r_f. Rather than taking a per-sample
     max(e_s(x, p), e_s(r, p)) (which introduces negative Jensen truncation bias linear in carrier count S), all
     Group A carriers at site f are pooled before one site-level max:
     ``max(sum_{s in A} e_s(r, p), sum_{s in A} e_s(x, p))``. Every 100% scattered or contiguous dropout site still
     earns ``<= 0``, partial dropout with heterozygous reads actively penalises r, and low-depth sequencing noise on
     genuine founders cancels by ``sqrt(|A|)``.
   - Non-Group-A carriers (heterozygosity-explaining sites r_f != p_f, homozygous (r, r) sites comparing (x, x),
     agreed sites and uncalled sites) contribute ``e_s(x, x if p == r else p)`` directly.
   - Using ``E_allele[ti, r_f, f] == E_r[ti, f]`` and distributivity of addition over ``max``, Group A pooling stores
     ``(S_er, S_ex)`` directly inside the two called allele channels of ``E_slot`` and finalises in place after sample
     accumulation at zero extra memory, while uncalled alternative alleles use channel 2 plus a sparse shared-latent
     delta array ``E_lat`` (eliminating dense ``E_unk``).
3. Shared copying-model mosaic z = (z_1, ..., z_L) in A^L (unconstrained switch count, each switch priced by the
   genetic map's copying hazard ``c(rho_f, K_a)``):
   - ``z_data``: checkpointed 1-D Viterbi on the per-carrier mean emissions ``M_null[x, f] = E_null[x, f] / N_f`` over
     covered sites with assembly's own genetic-map switch cost ``c(rho_f, K_a)``.
   - ``z_seq``: checkpointed 1-D single-copy haplotype-sequence copying mosaic over all ``kept`` sites (independent of
     N_f), matching ``coded[r, f]`` against ``alternative[x, f]`` with exact equality ``xa == ra`` (including shared
     negative latent codes), unknown penalty ``ln(2 (1 - e))`` and mismatch penalty ``ln((1 - e) / e)`` at
     ``e = SEQUENCE_MISMATCH_RATE = 0.12``, solved over the lexicographic pair ``(dp_seq, dp_data)``.
   Both mosaics are evaluated on the cohort data over covered sites (with ``sw1`` measured on covered-to-covered
   transitions), and the mosaic yielding smaller ``G_free`` (breaking exact ties by smaller ``sw1``) is reported.
4. Exact lossless ``z_seq`` pre-screen certificate for :meth:`FounderGate.admits` and :meth:`FounderGate.bound_skips`:
   since ``G_free <= G(z_seq) <= G(z_pure) <= U_seq(z_pure)`` (summing positive non-Group-A per-sample maxima over
   sequence mismatch sites D only), any candidate with ``U_seq(z_pure) <= threshold - margin`` is rejected in
   ``O(K L + S |D|)`` without running diploid ``O(S L K^2)`` Viterbi.

Four-way invariant: REF/ALT swap (0 <-> 1), founder permutation, chromosome mirror, and arbitrary relabelling of
negative latent IDs all leave ``G_free`` and ``sw1`` invariant via 4-way canonical row ordering and post-sort
first-appearance latent-ID remapping.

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

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.science.shared.emissions import CENTRED_FLOOR, predictive_likelihood

from ..parameters import SEQUENCE_MISMATCH_RATE
from ..refinement.component_workspace import coded_leaf, map_hazards
from ..refinement.objective import pair_code7
from ..refinement.parameters import DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR

# The count decisions the gate is asked of ("refinement": a deletion probe of the refinement's count pass).
DECISIONS = ("join_birth", "join_death", "refinement")

# The traceback's narrow types (uint8 row indices, uint16 pair states) bound a panel's rows.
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
# Relative/absolute tie tolerance on cumulative DP scores when breaking discrete ties symmetrically.
_SEQ_TIE_TOL = 1e-11
# Safety margin below threshold for the lossless z_seq pre-screen upper bound U_seq.
_PRESCREEN_REL_MARGIN = 1e-6


# ---------------------------------------------------------------- inline scalar helpers


@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def _robust(value):
    """max(log value, CENTRED_FLOOR); the floor for a value that is not positive (F's robust site term)."""
    if not (value > 0.0):
        return CENTRED_FLOOR
    logarithm = math.log(value)
    return logarithm if logarithm > CENTRED_FLOOR else CENTRED_FLOOR


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _site_emissions(p0, p1, p2, part, out):
    out[0] = _robust(p0)
    out[1] = _robust(p1)
    out[2] = _robust(p2)
    if part:
        out[3] = _robust(predictive_likelihood(p0, p1, p2, 3))
        out[4] = _robust(predictive_likelihood(p0, p1, p2, 4))
        out[5] = _robust(predictive_likelihood(p0, p1, p2, 5))
        out[6] = _robust(predictive_likelihood(p0, p1, p2, 6))


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _step_switch_cost(mass, floor, k_eff):
    rho = -math.expm1(-mass)
    if rho < floor:
        rho = floor
    if rho >= 1.0:
        return 0.0
    return math.log1p(-rho * (1.0 - 1.0 / k_eff)) - math.log(rho) + math.log(k_eff)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _seq_emission(ra, xa):
    """Sequence copying emission: 0.0 on exact match (incl. shared negative latent codes), else unknown/mismatch."""
    if xa == ra:
        return 0.0
    if ra < 0 or xa < 0:
        return -_SEQ_UNKNOWN_PENALTY
    return -_SEQ_MISMATCH_PENALTY


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, xa):
    if xa >= 0:
        return E_slot[ti, xa, f]
    val = E_slot[ti, 2, f]
    cnt = site_lat_count[f]
    if cnt > 0:
        idx = -2 - xa
        if 0 <= idx < cnt:
            val += E_lat[ti, site_lat_start[f] + idx]
    return val


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _accum_carrier_site_max(
    q_idx,
    w_int,
    w_flt,
    first,
    second,
    head,
    nxt,
    coded,
    site_lat_start,
    site_lat_count,
    has_alt_unk,
    em,
    f,
    N_f,
    E_r,
    E_slot,
    E_lat,
):
    """Accumulate site_max grouped dropout null and sparse shared-latent delta (A14-P02) for one pair state.

    When ``ra in {0, 1}``, ``E_allele[ti, ra, f] == E_r[ti, f]`` identically, so ``E_slot[ti, 0, f]`` and
    ``E_slot[ti, 1, f]`` hold ``S_er = B_opp + H_er`` and ``S_ex = B_opp + H_ex`` respectively during sample
    accumulation (finalised in place to ``E_r`` and ``max(S_er, S_ex) == B_opp + max(H_er, H_ex)``). When
    ``ra < 0``, Group A is empty and ``E_slot[ti, 0/1, f]`` hold ``E_0`` and ``E_1`` directly.
    """
    a = first[q_idx]
    b = second[q_idx]
    ha = head[a]
    hb = head[b] if b != a else -1
    if ha < 0 and hb < 0:
        return
    dbl = a == b
    cnt_lat = site_lat_count[f]
    lat_base = site_lat_start[f]
    if ha >= 0:
        ra = coded[a, f]
        pa = coded[b, f]
        er = em[pair_code7(ra, pa)]
        if ra == 0 or ra == 1:
            opp = 1 - ra
            ea_opp = em[2 if opp == 1 else 0] if dbl else em[pair_code7(opp, pa)]
            if (not dbl) and pa == ra:
                s0_v = er
                s1_v = ea_opp
            else:
                s0_v = ea_opp
                s1_v = ea_opp
        else:
            s0_v = em[0] if dbl else em[pair_code7(0, pa)]
            s1_v = em[2] if dbl else em[pair_code7(1, pa)]
        en_u = 0.0
        delta_lat = 0.0
        lat_slot = -1
        if has_alt_unk:
            if dbl:
                en_u = em[6]
            elif pa >= 0:
                en_u = em[3 + pa]
            else:
                en_u = em[5]
                if cnt_lat > 0:
                    idx_lat = -2 - pa
                    if 0 <= idx_lat < cnt_lat:
                        lat_slot = lat_base + idx_lat
                        delta_lat = em[6] - em[5]
        ti = ha
        while ti >= 0:
            N_f[ti, f] += w_int
            E_r[ti, f] += w_flt * er
            E_slot[ti, 0, f] += w_flt * s0_v
            E_slot[ti, 1, f] += w_flt * s1_v
            if has_alt_unk:
                E_slot[ti, 2, f] += w_flt * en_u
                if lat_slot >= 0:
                    E_lat[ti, lat_slot] += w_flt * delta_lat
            ti = nxt[ti]
    if hb >= 0:
        rb = coded[b, f]
        pb = coded[a, f]
        er = em[pair_code7(rb, pb)]
        if rb == 0 or rb == 1:
            opp = 1 - rb
            ea_opp = em[pair_code7(opp, pb)]
            if pb == rb:
                s0_v = er
                s1_v = ea_opp
            else:
                s0_v = ea_opp
                s1_v = ea_opp
        else:
            s0_v = em[pair_code7(0, pb)]
            s1_v = em[pair_code7(1, pb)]
        en_u = 0.0
        delta_lat = 0.0
        lat_slot = -1
        if has_alt_unk:
            if pb >= 0:
                en_u = em[3 + pb]
            else:
                en_u = em[5]
                if cnt_lat > 0:
                    idx_lat = -2 - pb
                    if 0 <= idx_lat < cnt_lat:
                        lat_slot = lat_base + idx_lat
                        delta_lat = em[6] - em[5]
        ti = hb
        while ti >= 0:
            N_f[ti, f] += w_int
            E_r[ti, f] += w_flt * er
            E_slot[ti, 0, f] += w_flt * s0_v
            E_slot[ti, 1, f] += w_flt * s1_v
            if has_alt_unk:
                E_slot[ti, 2, f] += w_flt * en_u
                if lat_slot >= 0:
                    E_lat[ti, lat_slot] += w_flt * delta_lat
            ti = nxt[ti]


# ---------------------------------------------------------------- canonicalization & precomputation kernels


@kernel(overloads="i16[2]", cache=True, nogil=True)
def _neg_class_sizes_kernel(arr):
    """Per-(row, site) multiplicity of each negative latent code (0 on called entries) plus has_neg flag."""
    rows, length = arr.shape
    cls_size = np.zeros((rows, length), np.int16)
    has_neg = False
    for f in range(length):
        site_neg = False
        for r in range(rows):
            if arr[r, f] < 0:
                site_neg = True
                break
        if not site_neg:
            continue
        has_neg = True
        for r in range(rows):
            v = arr[r, f]
            if v < 0:
                cnt = 0
                for r2 in range(rows):
                    if arr[r2, f] == v:
                        cnt += 1
                cls_size[r, f] = cnt
    return cls_size, has_neg


@kernel(overloads="i16[2], i16[2], b[1], b", cache=True, nogil=True)
def _canonicalize_latents_kernel(coded, alt, kept, exclude):
    """Canonical first-appearance latent-ID remapping (A14-B09) + CSR layout of shared negative codes (A14-P02).

    Mutates ``coded`` (and ``alt`` when ``not exclude``) in place so shared negative codes at every site ``f``
    receive ``-2, -3, ..., -(1 + site_lat_count[f])`` in canonical row appearance order, enabling O(1) sparse
    lookup in ``E_lat`` without allocating a dense ``E_unk`` array.
    """
    rows, length = coded.shape
    alts = alt.shape[0]
    site_lat_start = np.zeros(length, np.int32)
    site_lat_count = np.zeros(length, np.int32)
    total_lat_slots = 0
    has_alt_unk = False

    max_u = rows + alts
    orig_c = np.empty(rows, np.int16)
    orig_a = np.empty(alts, np.int16)
    uniq_old = np.empty(max_u, np.int16)
    uniq_new = np.empty(max_u, np.int16)

    for f in range(length):
        site_lat_start[f] = total_lat_slots
        any_c = False
        for r in range(rows):
            v = coded[r, f]
            orig_c[r] = v
            if v < 0:
                any_c = True
        any_a = any_c
        if not exclude:
            any_a = False
            for x in range(alts):
                v = alt[x, f]
                orig_a[x] = v
                if v < 0:
                    any_a = True
        if kept[f] and any_a:
            has_alt_unk = True
        if (not any_c) and (not any_a):
            continue

        n_u = 0
        n_shared = 0
        next_code = -2
        if exclude:
            # alt aliases coded: every distinct negative code in coded[:, f] can match an alternative row.
            for r in range(rows):
                v = orig_c[r]
                if v >= 0:
                    continue
                found = False
                for j in range(n_u):
                    if uniq_old[j] == v:
                        found = True
                        break
                if not found:
                    uniq_old[n_u] = v
                    uniq_new[n_u] = next_code
                    n_u += 1
                    n_shared += 1
                    next_code -= 1
            for r in range(rows):
                v = orig_c[r]
                if v < 0:
                    for j in range(n_u):
                        if uniq_old[j] == v:
                            coded[r, f] = uniq_new[j]
                            break
        else:
            # First pass: shared negative codes appearing in both coded[:, f] and alt[:, f].
            if any_c and any_a:
                for r in range(rows):
                    v = orig_c[r]
                    if v >= 0:
                        continue
                    seen = False
                    for j in range(n_u):
                        if uniq_old[j] == v:
                            seen = True
                            break
                    if seen:
                        continue
                    in_alt = False
                    for x in range(alts):
                        if orig_a[x] == v:
                            in_alt = True
                            break
                    if in_alt:
                        uniq_old[n_u] = v
                        uniq_new[n_u] = next_code
                        n_u += 1
                        n_shared += 1
                        next_code -= 1
            # Second pass: non-shared negative codes in coded[:, f], then in alt[:, f].
            if any_c:
                for r in range(rows):
                    v = orig_c[r]
                    if v >= 0:
                        continue
                    seen = False
                    for j in range(n_u):
                        if uniq_old[j] == v:
                            seen = True
                            break
                    if not seen:
                        uniq_old[n_u] = v
                        uniq_new[n_u] = next_code
                        n_u += 1
                        next_code -= 1
                for r in range(rows):
                    v = orig_c[r]
                    if v < 0:
                        for j in range(n_u):
                            if uniq_old[j] == v:
                                coded[r, f] = uniq_new[j]
                                break
            if any_a:
                for x in range(alts):
                    v = orig_a[x]
                    if v >= 0:
                        continue
                    seen = False
                    for j in range(n_u):
                        if uniq_old[j] == v:
                            seen = True
                            break
                    if not seen:
                        uniq_old[n_u] = v
                        uniq_new[n_u] = next_code
                        n_u += 1
                        next_code -= 1
                for x in range(alts):
                    v = orig_a[x]
                    if v < 0:
                        for j in range(n_u):
                            if uniq_old[j] == v:
                                alt[x, f] = uniq_new[j]
                                break
        if kept[f] and n_shared > 0:
            site_lat_count[f] = n_shared
            total_lat_slots += n_shared

    return site_lat_start, site_lat_count, total_lat_slots, has_alt_unk


@kernel(overloads="i32[1], f64[1], f64, i64", cache=True, nogil=True)
def _precompute_step_c_kernel(kept_idx, hazards, floor, k_eff):
    """Precompute map switch costs between consecutive ``kept`` sites for hoisted reuse."""
    n = kept_idx.shape[0]
    step_c = np.zeros(n, np.float64)
    if n <= 1:
        return step_c
    prev_f = int(kept_idx[0])
    for idx in range(1, n):
        f = int(kept_idx[idx])
        mass = 0.0
        for g in range(prev_f + 1, f + 1):
            mass += hazards[g]
        prev_f = f
        step_c[idx] = _step_switch_cost(mass, floor, k_eff)
    return step_c


# ---------------------------------------------------------------- Kernel 1: diploid pi+_s Viterbi + accumulation


@kernel(
    overloads="f32[3]:?, i64[1], b[1], b[1], f64[1], i16[2], i64[1]*3, f64, i64, i64, b, b, u16[2], b[1]",
    cache=True, parallel=True, nogil=True,
)
def _pi_plus_viterbi_kernel(
    evidence,
    columns,
    kept,
    partial,
    hazards,
    coded,
    first,
    second,
    sample_indices,
    floor,
    chk_step,
    n_chk,
    reverse,
    check_ties,
    out_path,
    out_had_tie,
):
    """Direction-parameterized checkpointed diploid ``pi+_s`` Viterbi (A14-P03) with optimal-path-only ``had_tie``
    packed into bit 7 (``0x80``) of ``choice[off, q_idx]`` (A20-02, zero extra memory)."""
    bs = sample_indices.shape[0]
    rows, length = coded.shape
    states = first.shape[0]

    for bi in numba.prange(bs):
        s = sample_indices[bi]
        for f in range(length):
            out_path[bi, f] = _NO_SITE
        if check_ties:
            out_had_tie[bi] = False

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

        f_start = length - 1 if reverse else 0
        f_stop = -1 if reverse else length
        f_step = -1 if reverse else 1

        for f in range(f_start, f_stop, f_step):
            if (not reverse) and seen:
                mass += hazards[f]
            if not kept[f]:
                if reverse and seen:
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
                if reverse and seen:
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
                mass = hazards[f] if reverse else 0.0
                n += 1
                continue
            cost = _step_switch_cost(mass, floor, rows)
            mass = hazards[f] if reverse else 0.0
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
        best_q = 0
        for cand in range(states):
            if score[cand] >= end_best - tol_end:
                best_q = cand
                break
        out_path[bi, last_f] = best_q
        if n == 1:
            continue

        path_tie = check_ties and (end_second >= end_best - tol_end)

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
                out_path[bi, f_lo] = cur_q
                continue
            f_hi = int(chk_site[c_idx + 1]) if c_idx < last_c else last_f
            for q_idx in range(states):
                score[q_idx] = chk_score[c_idx, q_idx]
            chunk_sites[0] = f_lo
            mass = hazards[f_lo] if reverse else 0.0
            off = 0
            c_start = f_lo - 1 if reverse else f_lo + 1
            c_stop = f_hi - 1 if reverse else f_hi + 1
            for f in range(c_start, c_stop, f_step):
                if not reverse:
                    mass += hazards[f]
                if not kept[f]:
                    if reverse:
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
                    if reverse:
                        mass += hazards[f]
                    continue
                off += 1
                chunk_sites[off] = f
                _site_emissions(p0, p1, p2, partial[f], em)
                cost = _step_switch_cost(mass, floor, rows)
                mass = hazards[f] if reverse else 0.0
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
                    tie_bit = 0
                    if check_ties:
                        ok1 = v1 >= best - tol_b
                        ok2 = (b != a) and (v2 >= best - tol_b)
                        ok3 = v3 >= best - tol_b
                        if mv == 0:
                            if ok1 or ok2 or ok3:
                                tie_bit = 0x80
                        elif mv == 1:
                            if (row_second[a] - cost >= best - tol_b) or ok2 or ok3:
                                tie_bit = 0x80
                        elif mv == 2:
                            if (row_second[b] - cost >= best - tol_b) or ok3:
                                tie_bit = 0x80
                        else:
                            if overall_second - 2.0 * cost >= best - tol_b:
                                tie_bit = 0x80
                    choice[off, q_idx] = np.uint8(mv | tie_bit)
                    following[q_idx] = best + em[pair_code7(coded[a, f], coded[b, f])]
                for q_idx in range(states):
                    score[q_idx] = following[q_idx]
            for step in range(hi - lo, 0, -1):
                raw_mv = choice[step, cur_q]
                if check_ties and (raw_mv & 0x80):
                    path_tie = True
                mv = raw_mv & 0x7F
                if mv == 1 or mv == 2:
                    held = first[cur_q] if mv == 1 else second[cur_q]
                    other = np.int64(partner[step, held])
                    low = held if held <= other else other
                    high = other if held <= other else held
                    cur_q = low * rows - low * (low - 1) // 2 + (high - low)
                elif mv == 3:
                    cur_q = np.int64(best_pair[step])
                out_path[bi, chunk_sites[step - 1]] = cur_q
        if check_ties:
            out_had_tie[bi] = path_tie


# Legacy name alias for tests inspecting the module's diploid Viterbi kernel declaration.
_mosaic_evidence_components_kernel = _pi_plus_viterbi_kernel


@kernel(
    overloads=(
        "f32[3]:?, i64[1], b[1], i16[2], i64[1]*4, i32[1], i32[1], b, u16[2], u16[2], i64[1], i64*3, i32[2], "
        "f64[2], f64[3], f64[2]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _accum_strip_kernel(
    evidence,
    columns,
    partial,
    coded,
    first,
    second,
    head,
    nxt,
    site_lat_start,
    site_lat_count,
    has_alt_unk,
    batch_path,
    batch_path_rev,
    tie_slot,
    s0,
    bs,
    n_chunks,
    N_f,
    E_r,
    E_slot,
    E_lat,
):
    """Accumulate E_r, E_slot, sparse E_lat, and N_f in strict ascending sample order across disjoint site chunks."""
    length = coded.shape[1]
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
                        _accum_carrier_site_max(
                            q_fwd,
                            2,
                            2.0,
                            first,
                            second,
                            head,
                            nxt,
                            coded,
                            site_lat_start,
                            site_lat_count,
                            has_alt_unk,
                            em,
                            f,
                            N_f,
                            E_r,
                            E_slot,
                            E_lat,
                        )
                    else:
                        a1 = first[q_fwd]
                        b1 = second[q_fwd]
                        a2 = first[q_rev]
                        b2 = second[q_rev]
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
                            _accum_carrier_site_max(
                                q_fwd,
                                1,
                                1.0,
                                first,
                                second,
                                head,
                                nxt,
                                coded,
                                site_lat_start,
                                site_lat_count,
                                has_alt_unk,
                                em,
                                f,
                                N_f,
                                E_r,
                                E_slot,
                                E_lat,
                            )
                        if need2:
                            _accum_carrier_site_max(
                                q_rev,
                                1,
                                1.0,
                                first,
                                second,
                                head,
                                nxt,
                                coded,
                                site_lat_start,
                                site_lat_count,
                                has_alt_unk,
                                em,
                                f,
                                N_f,
                                E_r,
                                E_slot,
                                E_lat,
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
                    _accum_carrier_site_max(
                        q_fwd,
                        2,
                        2.0,
                        first,
                        second,
                        head,
                        nxt,
                        coded,
                        site_lat_start,
                        site_lat_count,
                        has_alt_unk,
                        em,
                        f,
                        N_f,
                        E_r,
                        E_slot,
                        E_lat,
                    )


@kernel(overloads="i16[2], i64[1], i64, i32[2], f64[2], f64[3]", cache=True, parallel=True, nogil=True)
def _finalize_site_max_kernel(coded, tested, t0, N_f, E_r, E_slot):
    """In-place site_max finalisation: resolves ``(S_er, S_ex)`` into ``(E_r, max(S_er, S_ex))`` per called site."""
    ts, length = N_f.shape
    for ti in numba.prange(ts):
        r = tested[t0 + ti]
        for f in range(length):
            if N_f[ti, f] > 0:
                ra = coded[r, f]
                if ra == 0 or ra == 1:
                    s0_v = E_slot[ti, 0, f]
                    s1_v = E_slot[ti, 1, f]
                    best_opp = s0_v if s0_v >= s1_v else s1_v
                    if ra == 0:
                        E_slot[ti, 0, f] = E_r[ti, f]
                        E_slot[ti, 1, f] = best_opp
                    else:
                        E_slot[ti, 0, f] = best_opp
                        E_slot[ti, 1, f] = E_r[ti, f]


# ---------------------------------------------------------------- Kernel 2: uncapped 1-D z_data DP


@kernel(overloads=(), cache=True, nogil=True)
def _viterbi_data_pass_1d(
    E_r,
    E_slot,
    E_lat,
    site_lat_start,
    site_lat_count,
    N_f,
    alternative,
    ti,
    r,
    exclude,
    cov,
    n_cov,
    step_c,
    reverse,
    check_ties,
    z_buf,
):
    """One direction-parameterized checkpointed 1-D copying-model Viterbi pass for z_data."""
    alternatives = alternative.shape[0]
    if n_cov == 1:
        f0 = int(cov[0])
        inv0 = 1.0 / float(N_f[ti, f0])
        best_v = -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                continue
            v = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f0, alternative[x, f0]) * inv0
            if v > best_v:
                best_v = v
        tol0 = _SEQ_TIE_TOL * (1.0 + abs(best_v)) if np.isfinite(best_v) else 0.0
        cur_x = 0
        for x in range(alternatives):
            if exclude and x == r:
                continue
            v = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f0, alternative[x, f0]) * inv0
            if v >= best_v - tol0:
                cur_x = x
                break
        z_buf[0] = cur_x
        g0 = E_r[ti, f0] - _e_null_entry(
            E_slot, E_lat, site_lat_start, site_lat_count, ti, f0, alternative[cur_x, f0]
        )
        return 0.5 * g0, 0.0, False

    chk_step = CHECKPOINT_STEP
    root = int(math.sqrt(float(n_cov)))
    if root > chk_step:
        chk_step = root
    n_chk = (n_cov + chk_step - 1) // chk_step
    if n_chk < 1:
        n_chk = 1

    dp = np.full(alternatives, -np.inf, np.float64)
    next_dp = np.full(alternatives, -np.inf, np.float64)
    chk_dp = np.empty((n_chk, alternatives), np.float64)

    pos0 = n_cov - 1 if reverse else 0
    f0 = int(cov[pos0])
    inv0 = 1.0 / float(N_f[ti, f0])
    for x in range(alternatives):
        if exclude and x == r:
            continue
        dp[x] = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f0, alternative[x, f0]) * inv0
    for x in range(alternatives):
        chk_dp[0, x] = dp[x]

    for step in range(1, n_cov):
        pos = n_cov - 1 - step if reverse else step
        f = int(cov[pos])
        c = step_c[pos + 1] if reverse else step_c[pos]
        inv_n = 1.0 / float(N_f[ti, f])
        bp = -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                continue
            v = dp[x]
            if v > bp:
                bp = v
        sw_val = (bp - c) if np.isfinite(bp) else -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                next_dp[x] = -np.inf
                continue
            stay_v = dp[x]
            top_v = sw_val if sw_val > stay_v else stay_v
            if np.isfinite(top_v):
                e_val = (
                    _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, alternative[x, f]) * inv_n
                )
                next_dp[x] = top_v + e_val
            else:
                next_dp[x] = -np.inf
        for x in range(alternatives):
            dp[x] = next_dp[x]
        if step % chk_step == 0:
            c_idx = step // chk_step
            for x in range(alternatives):
                chk_dp[c_idx, x] = dp[x]

    best_end = -np.inf
    for x in range(alternatives):
        if exclude and x == r:
            continue
        v = dp[x]
        if v > best_end:
            best_end = v
    tol_end = _SEQ_TIE_TOL * (1.0 + abs(best_end)) if np.isfinite(best_end) else 0.0
    n_end_best = 0
    cur_x = 0
    picked = False
    for x in range(alternatives):
        if exclude and x == r:
            continue
        if dp[x] >= best_end - tol_end:
            n_end_best += 1
            if not picked:
                cur_x = x
                picked = True
    has_tie = check_ties and (n_end_best >= 2)
    z_buf[0 if reverse else n_cov - 1] = cur_x

    back = np.empty((chk_step + 1, alternatives), np.uint16)
    last_c = (n_cov - 1) // chk_step
    for c_idx in range(last_c, -1, -1):
        lo = c_idx * chk_step
        hi = (c_idx + 1) * chk_step
        if hi > n_cov - 1:
            hi = n_cov - 1
        if hi == lo:
            continue
        for x in range(alternatives):
            dp[x] = chk_dp[c_idx, x]
        for step in range(lo + 1, hi + 1):
            off = step - lo
            pos = n_cov - 1 - step if reverse else step
            f = int(cov[pos])
            c = step_c[pos + 1] if reverse else step_c[pos]
            inv_n = 1.0 / float(N_f[ti, f])
            bp = -np.inf
            sp = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                v = dp[x]
                if v > bp:
                    sp = bp
                    bp = v
                elif v > sp:
                    sp = v
            if np.isfinite(bp):
                tol_p = _SEQ_TIE_TOL * (1.0 + abs(bp))
                prev_tie = sp >= bp - tol_p
                bx = 0
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] >= bp - tol_p:
                        bx = x
                        break
                sw_val = bp - c
            else:
                prev_tie = False
                bx = 0
                sw_val = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    next_dp[x] = -np.inf
                    back[off, x] = np.uint16(x)
                    continue
                stay_v = dp[x]
                top_v = sw_val if sw_val > stay_v else stay_v
                if not np.isfinite(top_v):
                    next_dp[x] = -np.inf
                    back[off, x] = np.uint16(x)
                    continue
                tol_x = _SEQ_TIE_TOL * (1.0 + abs(top_v))
                both_fin = np.isfinite(sw_val) and np.isfinite(stay_v)
                is_sw = sw_val > stay_v + tol_x
                tie_bit = 0
                if check_ties:
                    if is_sw and prev_tie:
                        tie_bit = 0x8000
                    elif (not is_sw) and both_fin and abs(sw_val - stay_v) <= tol_x and (bx != x or prev_tie):
                        tie_bit = 0x8000
                e_val = (
                    _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, alternative[x, f]) * inv_n
                )
                next_dp[x] = top_v + e_val
                prev_x = bx if is_sw else x
                back[off, x] = np.uint16(tie_bit | prev_x)
            for x in range(alternatives):
                dp[x] = next_dp[x]
        for off in range(hi - lo, 0, -1):
            raw = back[off, cur_x]
            if check_ties and (raw & 0x8000):
                has_tie = True
            cur_x = int(raw & 0xFF)
            prev_step = lo + off - 1
            z_buf[n_cov - 1 - prev_step if reverse else prev_step] = cur_x

    total_g = 0.0
    total_sw = 0.0
    for idx in range(n_cov):
        f = int(cov[idx])
        zx = int(z_buf[idx])
        total_g += E_r[ti, f] - _e_null_entry(
            E_slot, E_lat, site_lat_start, site_lat_count, ti, f, alternative[zx, f]
        )
        if idx > 0 and z_buf[idx] != z_buf[idx - 1]:
            total_sw += step_c[idx]
    return 0.5 * total_g, total_sw, has_tie


@kernel(
    overloads=(
        "f64[2], f64[3], f64[2], i32[1]*2, i32[2], i16[2], "
        "f64[1], i64[1], i64, b, f64, f64[1]*2"
    ),
    cache=True, parallel=True, nogil=True,
)
def _viterbi_data_strip_kernel(
    E_r,
    E_slot,
    E_lat,
    site_lat_start,
    site_lat_count,
    N_f,
    alternative,
    hazards,
    tested,
    t0,
    exclude,
    floor,
    out_g,
    out_sw,
):
    """Uncapped 1-D ``z_data`` Viterbi over each tested row in the strip (averages fwd/rev on optimal-path ties)."""
    ts, length = N_f.shape
    alternatives = alternative.shape[0]
    ka = alternatives - 1 if exclude else alternatives
    for ti in numba.prange(ts):
        r = tested[t0 + ti]
        cov = np.empty(length, np.int32)
        n_cov = 0
        for f in range(length):
            if N_f[ti, f] > 0:
                cov[n_cov] = f
                n_cov += 1
        if n_cov == 0:
            out_g[t0 + ti] = 0.0
            out_sw[t0 + ti] = 0.0
            continue
        step_c = np.zeros(n_cov, np.float64)
        prev_f = int(cov[0])
        for idx in range(1, n_cov):
            f = int(cov[idx])
            mass = 0.0
            for g in range(prev_f + 1, f + 1):
                mass += hazards[g]
            prev_f = f
            step_c[idx] = _step_switch_cost(mass, floor, ka)
        z_buf = np.empty(n_cov, np.uint8)
        g_fwd, sw_fwd, data_tie = _viterbi_data_pass_1d(
            E_r,
            E_slot,
            E_lat,
            site_lat_start,
            site_lat_count,
            N_f,
            alternative,
            ti,
            r,
            exclude,
            cov,
            n_cov,
            step_c,
            False,
            True,
            z_buf,
        )
        if data_tie and n_cov >= 2:
            g_rev, sw_rev, _ = _viterbi_data_pass_1d(
                E_r,
                E_slot,
                E_lat,
                site_lat_start,
                site_lat_count,
                N_f,
                alternative,
                ti,
                r,
                exclude,
                cov,
                n_cov,
                step_c,
                True,
                False,
                z_buf,
            )
            g_fwd = 0.5 * (g_fwd + g_rev)
            sw_fwd = 0.5 * (sw_fwd + sw_rev)
        out_g[t0 + ti] = g_fwd
        out_sw[t0 + ti] = sw_fwd


# ---------------------------------------------------------------- Kernel 3: uncapped 1-D z_seq DP + min selector


@kernel(overloads=(), cache=True, nogil=True)
def _viterbi_seq_pass_1d(
    E_r,
    E_slot,
    E_lat,
    site_lat_start,
    site_lat_count,
    N_f,
    coded,
    alternative,
    ti,
    r,
    exclude,
    kept_idx,
    seq_step_c,
    cov_step_c,
    reverse,
    check_ties,
    z_buf,
):
    """One direction-parameterized checkpointed 1-D lexicographic ``(dp_seq, dp_data)`` pass over all ``kept`` sites
    (with exact ``xa == ra`` incl. shared negative latent codes) and optimal-path tie detection."""
    n_seq = kept_idx.shape[0]
    alternatives = alternative.shape[0]

    if n_seq == 1:
        f0 = int(kept_idx[0])
        ra0 = coded[r, f0]
        has_cov0 = N_f[ti, f0] > 0
        max_seq = -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                continue
            em = _seq_emission(ra0, alternative[x, f0])
            if em > max_seq:
                max_seq = em
        tol0 = _SEQ_TIE_TOL * (1.0 + abs(max_seq)) if np.isfinite(max_seq) else 0.0
        best_d = -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                continue
            xa0 = alternative[x, f0]
            if _seq_emission(ra0, xa0) >= max_seq - tol0:
                ed = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f0, xa0) if has_cov0 else 0.0
                if ed > best_d:
                    best_d = ed
        tol_d = _SEQ_TIE_TOL * (1.0 + abs(best_d)) if np.isfinite(best_d) else 0.0
        cur_x = 0
        for x in range(alternatives):
            if exclude and x == r:
                continue
            xa0 = alternative[x, f0]
            ed = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f0, xa0) if has_cov0 else 0.0
            if _seq_emission(ra0, xa0) >= max_seq - tol0 and ed >= best_d - tol_d:
                cur_x = x
                break
        z_buf[0] = cur_x
        if has_cov0:
            g0 = E_r[ti, f0] - _e_null_entry(
                E_slot, E_lat, site_lat_start, site_lat_count, ti, f0, alternative[cur_x, f0]
            )
            return 0.5 * g0, 0.0, False
        return 0.0, 0.0, False

    chk_step = CHECKPOINT_STEP
    root = int(math.sqrt(float(n_seq)))
    if root > chk_step:
        chk_step = root
    n_chk = (n_seq + chk_step - 1) // chk_step
    if n_chk < 1:
        n_chk = 1

    dp_seq = np.full(alternatives, -np.inf, np.float64)
    dp_data = np.full(alternatives, -np.inf, np.float64)
    next_seq = np.full(alternatives, -np.inf, np.float64)
    next_data = np.full(alternatives, -np.inf, np.float64)
    chk_seq = np.empty((n_chk, alternatives), np.float64)
    chk_data = np.empty((n_chk, alternatives), np.float64)

    pos0 = n_seq - 1 if reverse else 0
    f0 = int(kept_idx[pos0])
    ra0 = coded[r, f0]
    has_cov0 = N_f[ti, f0] > 0
    for x in range(alternatives):
        if exclude and x == r:
            continue
        xa0 = alternative[x, f0]
        dp_seq[x] = _seq_emission(ra0, xa0)
        dp_data[x] = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f0, xa0) if has_cov0 else 0.0
    for x in range(alternatives):
        chk_seq[0, x] = dp_seq[x]
        chk_data[0, x] = dp_data[x]

    for step in range(1, n_seq):
        pos = n_seq - 1 - step if reverse else step
        f = int(kept_idx[pos])
        c = seq_step_c[pos + 1] if reverse else seq_step_c[pos]
        has_cov = N_f[ti, f] > 0
        ra = coded[r, f]
        max_s = -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                continue
            if dp_seq[x] > max_s:
                max_s = dp_seq[x]
        if np.isfinite(max_s):
            tol_p = _SEQ_TIE_TOL * (1.0 + abs(max_s))
            best_d = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                if dp_seq[x] >= max_s - tol_p and dp_data[x] > best_d:
                    best_d = dp_data[x]
            tol_pd = _SEQ_TIE_TOL * (1.0 + abs(best_d)) if np.isfinite(best_d) else 0.0
            best_prev_seq = -np.inf
            best_prev_data = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                if dp_seq[x] >= max_s - tol_p and dp_data[x] >= best_d - tol_pd:
                    best_prev_seq = dp_seq[x]
                    best_prev_data = dp_data[x]
                    break
            sw_seq = best_prev_seq - c
            sw_data = best_prev_data
        else:
            sw_seq = -np.inf
            sw_data = -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                next_seq[x] = -np.inf
                next_data[x] = -np.inf
                continue
            stay_seq = dp_seq[x]
            stay_data = dp_data[x]
            top_s = sw_seq if sw_seq > stay_seq else stay_seq
            if not np.isfinite(top_s):
                next_seq[x] = -np.inf
                next_data[x] = -np.inf
                continue
            tol_s = _SEQ_TIE_TOL * (1.0 + abs(top_s))
            both_fin = np.isfinite(sw_seq) and np.isfinite(stay_seq)
            if both_fin and abs(sw_seq - stay_seq) <= tol_s:
                top_d = sw_data if sw_data > stay_data else stay_data
                tol_d = _SEQ_TIE_TOL * (1.0 + abs(top_d)) if np.isfinite(top_d) else 0.0
                is_sw = sw_data > stay_data + tol_d
            else:
                is_sw = sw_seq > stay_seq + tol_s
            xa = alternative[x, f]
            em = _seq_emission(ra, xa)
            ed = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, xa) if has_cov else 0.0
            if is_sw:
                next_seq[x] = sw_seq + em
                next_data[x] = sw_data + ed
            else:
                next_seq[x] = stay_seq + em
                next_data[x] = stay_data + ed
        for x in range(alternatives):
            dp_seq[x] = next_seq[x]
            dp_data[x] = next_data[x]
        if step % chk_step == 0:
            c_idx = step // chk_step
            for x in range(alternatives):
                chk_seq[c_idx, x] = dp_seq[x]
                chk_data[c_idx, x] = dp_data[x]

    max_end = -np.inf
    for x in range(alternatives):
        if exclude and x == r:
            continue
        if dp_seq[x] > max_end:
            max_end = dp_seq[x]
    tol_end = _SEQ_TIE_TOL * (1.0 + abs(max_end)) if np.isfinite(max_end) else 0.0
    n_end_band = 0
    best_end_data = -np.inf
    for x in range(alternatives):
        if exclude and x == r:
            continue
        if dp_seq[x] >= max_end - tol_end:
            n_end_band += 1
            if dp_data[x] > best_end_data:
                best_end_data = dp_data[x]
    tol_ed = _SEQ_TIE_TOL * (1.0 + abs(best_end_data)) if np.isfinite(best_end_data) else 0.0
    cur_x = 0
    for x in range(alternatives):
        if exclude and x == r:
            continue
        if dp_seq[x] >= max_end - tol_end and dp_data[x] >= best_end_data - tol_ed:
            cur_x = x
            break
    has_tie = check_ties and (n_end_band >= 2)
    z_buf[0 if reverse else n_seq - 1] = cur_x

    back = np.empty((chk_step + 1, alternatives), np.uint16)
    last_c = (n_seq - 1) // chk_step
    for c_idx in range(last_c, -1, -1):
        lo = c_idx * chk_step
        hi = (c_idx + 1) * chk_step
        if hi > n_seq - 1:
            hi = n_seq - 1
        if hi == lo:
            continue
        for x in range(alternatives):
            dp_seq[x] = chk_seq[c_idx, x]
            dp_data[x] = chk_data[c_idx, x]
        for step in range(lo + 1, hi + 1):
            off = step - lo
            pos = n_seq - 1 - step if reverse else step
            f = int(kept_idx[pos])
            c = seq_step_c[pos + 1] if reverse else seq_step_c[pos]
            has_cov = N_f[ti, f] > 0
            ra = coded[r, f]
            max_s = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                if dp_seq[x] > max_s:
                    max_s = dp_seq[x]
            if np.isfinite(max_s):
                tol_p = _SEQ_TIE_TOL * (1.0 + abs(max_s))
                n_band = 0
                best_d = -np.inf
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp_seq[x] >= max_s - tol_p:
                        n_band += 1
                        if dp_data[x] > best_d:
                            best_d = dp_data[x]
                prev_tie = n_band >= 2
                tol_pd = _SEQ_TIE_TOL * (1.0 + abs(best_d)) if np.isfinite(best_d) else 0.0
                bx = 0
                best_prev_seq = -np.inf
                best_prev_data = -np.inf
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp_seq[x] >= max_s - tol_p and dp_data[x] >= best_d - tol_pd:
                        best_prev_seq = dp_seq[x]
                        best_prev_data = dp_data[x]
                        bx = x
                        break
                sw_seq = best_prev_seq - c
                sw_data = best_prev_data
            else:
                prev_tie = False
                bx = 0
                sw_seq = -np.inf
                sw_data = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    next_seq[x] = -np.inf
                    next_data[x] = -np.inf
                    back[off, x] = np.uint16(x)
                    continue
                stay_seq = dp_seq[x]
                stay_data = dp_data[x]
                top_s = sw_seq if sw_seq > stay_seq else stay_seq
                if not np.isfinite(top_s):
                    next_seq[x] = -np.inf
                    next_data[x] = -np.inf
                    back[off, x] = np.uint16(x)
                    continue
                tol_s = _SEQ_TIE_TOL * (1.0 + abs(top_s))
                both_fin = np.isfinite(sw_seq) and np.isfinite(stay_seq)
                tie_bit = 0
                if both_fin and abs(sw_seq - stay_seq) <= tol_s:
                    top_d = sw_data if sw_data > stay_data else stay_data
                    tol_d = _SEQ_TIE_TOL * (1.0 + abs(top_d)) if np.isfinite(top_d) else 0.0
                    is_sw = sw_data > stay_data + tol_d
                    if check_ties and (bx != x or prev_tie):
                        tie_bit = 0x8000
                else:
                    is_sw = sw_seq > stay_seq + tol_s
                    if check_ties and is_sw and prev_tie:
                        tie_bit = 0x8000
                xa = alternative[x, f]
                em = _seq_emission(ra, xa)
                ed = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, xa) if has_cov else 0.0
                if is_sw:
                    next_seq[x] = sw_seq + em
                    next_data[x] = sw_data + ed
                    back[off, x] = np.uint16(tie_bit | bx)
                else:
                    next_seq[x] = stay_seq + em
                    next_data[x] = stay_data + ed
                    back[off, x] = np.uint16(tie_bit | x)
            for x in range(alternatives):
                dp_seq[x] = next_seq[x]
                dp_data[x] = next_data[x]
        for off in range(hi - lo, 0, -1):
            raw = back[off, cur_x]
            if check_ties and (raw & 0x8000):
                has_tie = True
            cur_x = int(raw & 0xFF)
            prev_step = lo + off - 1
            z_buf[n_seq - 1 - prev_step if reverse else prev_step] = cur_x

    total_g = 0.0
    total_sw = 0.0
    c_idx = 0
    prev_z = -1
    for idx in range(n_seq):
        f = int(kept_idx[idx])
        if N_f[ti, f] > 0:
            cur_z = int(z_buf[idx])
            total_g += E_r[ti, f] - _e_null_entry(
                E_slot, E_lat, site_lat_start, site_lat_count, ti, f, alternative[cur_z, f]
            )
            if c_idx > 0 and cur_z != prev_z:
                total_sw += cov_step_c[c_idx]
            prev_z = cur_z
            c_idx += 1
    return 0.5 * total_g, total_sw, has_tie


@kernel(
    overloads=(
        "f64[2], f64[3], f64[2], i32[1], i32[1], i32[2], i16[2], i16[2], i32[1], f64[1], f64[1], i64[1], i64, b, "
        "f64, f64[1], f64[1]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _viterbi_seq_strip_kernel(
    E_r,
    E_slot,
    E_lat,
    site_lat_start,
    site_lat_count,
    N_f,
    coded,
    alternative,
    kept_idx,
    seq_step_c,
    hazards,
    tested,
    t0,
    exclude,
    floor,
    out_g,
    out_sw,
):
    """Uncapped 1-D ``z_seq`` Viterbi over all ``kept`` sites and ``min(G_data, G_seq)`` selector."""
    ts, length = N_f.shape
    n_seq = kept_idx.shape[0]
    if n_seq == 0:
        return
    alternatives = alternative.shape[0]
    ka = alternatives - 1 if exclude else alternatives
    for ti in numba.prange(ts):
        r = tested[t0 + ti]
        n_cov = 0
        for f in range(length):
            if N_f[ti, f] > 0:
                n_cov += 1
        if n_cov == 0:
            continue
        cov_step_c = np.zeros(n_cov, np.float64)
        c_pos = 0
        prev_f = -1
        for idx in range(n_seq):
            f = int(kept_idx[idx])
            if N_f[ti, f] > 0:
                if c_pos > 0:
                    mass = 0.0
                    for g in range(prev_f + 1, f + 1):
                        mass += hazards[g]
                    cov_step_c[c_pos] = _step_switch_cost(mass, floor, ka)
                prev_f = f
                c_pos += 1
        z_buf = np.empty(n_seq, np.uint8)
        g_seq, sw_seq, seq_tie = _viterbi_seq_pass_1d(
            E_r,
            E_slot,
            E_lat,
            site_lat_start,
            site_lat_count,
            N_f,
            coded,
            alternative,
            ti,
            r,
            exclude,
            kept_idx,
            seq_step_c,
            cov_step_c,
            False,
            True,
            z_buf,
        )
        if seq_tie and n_seq >= 2:
            g_rev, sw_rev, _ = _viterbi_seq_pass_1d(
                E_r,
                E_slot,
                E_lat,
                site_lat_start,
                site_lat_count,
                N_f,
                coded,
                alternative,
                ti,
                r,
                exclude,
                kept_idx,
                seq_step_c,
                cov_step_c,
                True,
                False,
                z_buf,
            )
            g_seq = 0.5 * (g_seq + g_rev)
            sw_seq = 0.5 * (sw_seq + sw_rev)

        g_data = out_g[t0 + ti]
        sw_data = out_sw[t0 + ti]
        scale_cmp = abs(g_data) if abs(g_data) >= abs(g_seq) else abs(g_seq)
        tol_cmp = _SEQ_TIE_TOL * (1.0 + scale_cmp) if np.isfinite(scale_cmp) else 0.0
        if g_seq < g_data - tol_cmp or (abs(g_seq - g_data) <= tol_cmp and sw_seq < sw_data):
            out_g[t0 + ti] = g_seq
            out_sw[t0 + ti] = sw_seq


# ---------------------------------------------------------------- Kernel 4: exact lossless O(K L + S |D|) z_seq pre-screen


@kernel(overloads=(), cache=True, nogil=True)
def _z_pure_pass_1d(coded, r, alternative, exclude, kept_idx, seq_step_c, reverse, check_ties, z_buf):
    """Checkpointed uncapped pure-sequence copying mosaic ``z_pure`` over all ``kept`` sites (optimal-path ties)."""
    n_seq = kept_idx.shape[0]
    alternatives = alternative.shape[0]
    if n_seq == 1:
        f0 = int(kept_idx[0])
        ra0 = coded[r, f0]
        max_s = -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                continue
            em = _seq_emission(ra0, alternative[x, f0])
            if em > max_s:
                max_s = em
        tol0 = _SEQ_TIE_TOL * (1.0 + abs(max_s)) if np.isfinite(max_s) else 0.0
        cur_x = 0
        for x in range(alternatives):
            if exclude and x == r:
                continue
            if _seq_emission(ra0, alternative[x, f0]) >= max_s - tol0:
                cur_x = x
                break
        z_buf[0] = cur_x
        return False

    chk_step = CHECKPOINT_STEP
    root = int(math.sqrt(float(n_seq)))
    if root > chk_step:
        chk_step = root
    n_chk = (n_seq + chk_step - 1) // chk_step
    if n_chk < 1:
        n_chk = 1

    dp = np.full(alternatives, -np.inf, np.float64)
    next_dp = np.full(alternatives, -np.inf, np.float64)
    chk_dp = np.empty((n_chk, alternatives), np.float64)

    pos0 = n_seq - 1 if reverse else 0
    f0 = int(kept_idx[pos0])
    ra0 = coded[r, f0]
    for x in range(alternatives):
        if exclude and x == r:
            continue
        dp[x] = _seq_emission(ra0, alternative[x, f0])
    for x in range(alternatives):
        chk_dp[0, x] = dp[x]

    for step in range(1, n_seq):
        pos = n_seq - 1 - step if reverse else step
        f = int(kept_idx[pos])
        c = seq_step_c[pos + 1] if reverse else seq_step_c[pos]
        ra = coded[r, f]
        bp = -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                continue
            if dp[x] > bp:
                bp = dp[x]
        sw_val = (bp - c) if np.isfinite(bp) else -np.inf
        for x in range(alternatives):
            if exclude and x == r:
                next_dp[x] = -np.inf
                continue
            stay_v = dp[x]
            top_v = sw_val if sw_val > stay_v else stay_v
            if np.isfinite(top_v):
                next_dp[x] = top_v + _seq_emission(ra, alternative[x, f])
            else:
                next_dp[x] = -np.inf
        for x in range(alternatives):
            dp[x] = next_dp[x]
        if step % chk_step == 0:
            c_idx = step // chk_step
            for x in range(alternatives):
                chk_dp[c_idx, x] = dp[x]

    best_end = -np.inf
    for x in range(alternatives):
        if exclude and x == r:
            continue
        if dp[x] > best_end:
            best_end = dp[x]
    tol_end = _SEQ_TIE_TOL * (1.0 + abs(best_end)) if np.isfinite(best_end) else 0.0
    n_end_best = 0
    cur_x = 0
    picked = False
    for x in range(alternatives):
        if exclude and x == r:
            continue
        if dp[x] >= best_end - tol_end:
            n_end_best += 1
            if not picked:
                cur_x = x
                picked = True
    has_tie = check_ties and (n_end_best >= 2)
    z_buf[0 if reverse else n_seq - 1] = cur_x

    back = np.empty((chk_step + 1, alternatives), np.uint16)
    last_c = (n_seq - 1) // chk_step
    for c_idx in range(last_c, -1, -1):
        lo = c_idx * chk_step
        hi = (c_idx + 1) * chk_step
        if hi > n_seq - 1:
            hi = n_seq - 1
        if hi == lo:
            continue
        for x in range(alternatives):
            dp[x] = chk_dp[c_idx, x]
        for step in range(lo + 1, hi + 1):
            off = step - lo
            pos = n_seq - 1 - step if reverse else step
            f = int(kept_idx[pos])
            c = seq_step_c[pos + 1] if reverse else seq_step_c[pos]
            ra = coded[r, f]
            bp = -np.inf
            sp = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    continue
                v = dp[x]
                if v > bp:
                    sp = bp
                    bp = v
                elif v > sp:
                    sp = v
            if np.isfinite(bp):
                tol_p = _SEQ_TIE_TOL * (1.0 + abs(bp))
                prev_tie = sp >= bp - tol_p
                bx = 0
                for x in range(alternatives):
                    if exclude and x == r:
                        continue
                    if dp[x] >= bp - tol_p:
                        bx = x
                        break
                sw_val = bp - c
            else:
                prev_tie = False
                bx = 0
                sw_val = -np.inf
            for x in range(alternatives):
                if exclude and x == r:
                    next_dp[x] = -np.inf
                    back[off, x] = np.uint16(x)
                    continue
                stay_v = dp[x]
                top_v = sw_val if sw_val > stay_v else stay_v
                if not np.isfinite(top_v):
                    next_dp[x] = -np.inf
                    back[off, x] = np.uint16(x)
                    continue
                tol_x = _SEQ_TIE_TOL * (1.0 + abs(top_v))
                both_fin = np.isfinite(sw_val) and np.isfinite(stay_v)
                is_sw = sw_val > stay_v + tol_x
                tie_bit = 0
                if check_ties:
                    if is_sw and prev_tie:
                        tie_bit = 0x8000
                    elif (not is_sw) and both_fin and abs(sw_val - stay_v) <= tol_x and (bx != x or prev_tie):
                        tie_bit = 0x8000
                next_dp[x] = top_v + _seq_emission(ra, alternative[x, f])
                prev_x = bx if is_sw else x
                back[off, x] = np.uint16(tie_bit | prev_x)
            for x in range(alternatives):
                dp[x] = next_dp[x]
        for off in range(hi - lo, 0, -1):
            raw = back[off, cur_x]
            if check_ties and (raw & 0x8000):
                has_tie = True
            cur_x = int(raw & 0xFF)
            prev_step = lo + off - 1
            z_buf[n_seq - 1 - prev_step if reverse else prev_step] = cur_x
    return has_tie


@kernel(overloads=(), cache=True, nogil=True)
def _prescreen_upper_bound(evidence, columns, partial, kept_idx, coded, r, alternative, z_buf, limit):
    """Exact non-Group-A upper bound ``U_seq(z_buf)`` over mismatch sites ``D`` with early exit above ``limit``."""
    samples = evidence.shape[0]
    rows = coded.shape[0]
    n_seq = kept_idx.shape[0]
    total_u = 0.0
    em = np.empty(7, np.float64)
    c_r = np.empty(6, np.int64)
    c_x = np.empty(6, np.int64)

    for idx in range(n_seq):
        f = int(kept_idx[idx])
        ra = coded[r, f]
        xa = alternative[int(z_buf[idx]), f]
        if xa == ra:
            continue

        # Collect distinct non-Group-A partner emission pairs (er_idx, ex_idx) present in coded[:, f].
        n_cls = 0
        # 1. Homozygous self-carrier (r, r) -> compared against (x, x): never Group A.
        er_dbl = pair_code7(ra, ra)
        ex_dbl = pair_code7(xa, xa)
        if er_dbl != ex_dbl:
            c_r[n_cls] = er_dbl
            c_x[n_cls] = ex_dbl
            n_cls += 1

        has_p0 = False
        has_p1 = False
        has_p_eq_ra = False
        has_p_eq_xa = False
        has_p_other_neg = False
        other_neg = -32767
        for p in range(rows):
            if p == r:
                continue
            pa = coded[p, f]
            if pa == 0:
                if not (ra == 0 and xa == 1):
                    has_p0 = True
            elif pa == 1:
                if not (ra == 1 and xa == 0):
                    has_p1 = True
            else:
                if pa == ra:
                    has_p_eq_ra = True
                elif pa == xa:
                    has_p_eq_xa = True
                else:
                    has_p_other_neg = True
                    other_neg = pa

        if has_p0:
            er_i = pair_code7(ra, 0)
            ex_i = pair_code7(xa, 0)
            if er_i != ex_i:
                c_r[n_cls] = er_i
                c_x[n_cls] = ex_i
                n_cls += 1
        if has_p1:
            er_i = pair_code7(ra, 1)
            ex_i = pair_code7(xa, 1)
            if er_i != ex_i:
                c_r[n_cls] = er_i
                c_x[n_cls] = ex_i
                n_cls += 1
        if has_p_eq_ra:
            er_i = pair_code7(ra, ra)
            ex_i = pair_code7(xa, ra)
            if er_i != ex_i:
                c_r[n_cls] = er_i
                c_x[n_cls] = ex_i
                n_cls += 1
        if has_p_eq_xa:
            er_i = pair_code7(ra, xa)
            ex_i = pair_code7(xa, xa)
            if er_i != ex_i:
                c_r[n_cls] = er_i
                c_x[n_cls] = ex_i
                n_cls += 1
        if has_p_other_neg:
            er_i = pair_code7(ra, other_neg)
            ex_i = pair_code7(xa, other_neg)
            if er_i != ex_i:
                c_r[n_cls] = er_i
                c_x[n_cls] = ex_i
                n_cls += 1

        if n_cls == 0:
            continue

        need_part = partial[f] or (ra < 0) or (xa < 0) or has_p_eq_ra or has_p_eq_xa or has_p_other_neg
        column = columns[f]
        site_u = 0.0
        for s in range(samples):
            raw0 = evidence[s, column, 0]
            raw1 = evidence[s, column, 1]
            raw2 = evidence[s, column, 2]
            p0 = np.float64(raw0)
            p1 = np.float64(raw1)
            p2 = np.float64(raw2)
            if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                continue
            _site_emissions(p0, p1, p2, need_part, em)
            best_d = 0.0
            for j in range(n_cls):
                d = em[c_r[j]] - em[c_x[j]]
                if d > best_d:
                    best_d = d
            site_u += best_d
        total_u += site_u
        if total_u > limit:
            return total_u
    return total_u


@kernel(overloads="f32[3]:?, i64[1], b[1], i32[1], f64[1], i16[2], i64, i16[2], b, f64", cache=True, nogil=True)
def _z_seq_prescreen_kernel(
    evidence, columns, partial, kept_idx, seq_step_c, coded, r, alternative, exclude, margin_thr
):
    """Exact lossless O(K L + S |D|) ``z_seq`` pre-screen certificate for ``FounderGate.admits`` / ``bound_skips``.

    Returns ``(pruned, u_bound)``. Whenever ``pruned`` is True, ``G_free <= u_bound <= margin_thr < threshold`` is
    mathematically guaranteed (including symmetric averaging when ``z_pure`` hits an optimal-path tie).
    """
    n_seq = kept_idx.shape[0]
    if n_seq == 0:
        return (0.0 <= margin_thr), 0.0
    if margin_thr < 0.0:
        return False, np.inf
    z_buf = np.empty(n_seq, np.uint8)
    pure_tie = _z_pure_pass_1d(coded, r, alternative, exclude, kept_idx, seq_step_c, False, True, z_buf)
    if not pure_tie:
        u_fwd = _prescreen_upper_bound(evidence, columns, partial, kept_idx, coded, r, alternative, z_buf, margin_thr)
        return (u_fwd <= margin_thr), u_fwd
    limit_fwd = 2.0 * margin_thr
    u_fwd = _prescreen_upper_bound(evidence, columns, partial, kept_idx, coded, r, alternative, z_buf, limit_fwd)
    if u_fwd > limit_fwd:
        return False, 0.5 * u_fwd
    _z_pure_pass_1d(coded, r, alternative, exclude, kept_idx, seq_step_c, True, False, z_buf)
    u_rev = _prescreen_upper_bound(
        evidence, columns, partial, kept_idx, coded, r, alternative, z_buf, limit_fwd - u_fwd
    )
    u_avg = 0.5 * (u_fwd + u_rev)
    return (u_avg <= margin_thr), u_avg


# ---------------------------------------------------------------- Python drivers & 4-way canonicalization


def _canonical_coded_order(mat: np.ndarray) -> np.ndarray:
    """int64[R] permutation invariant under 0/1 REF/ALT swap, founder permutation, chromosome mirror, and
    arbitrary negative latent-ID relabelling (A14-B02 + A14-B09).

    For each row ``r``, forms the Klein 4-group orbit of ``(norm, cls_size)`` under allele complement (``0 <-> 1``,
    all negatives collapsed to ``-1``) and chromosome reversal, where ``cls_size[r, f]`` is the number of rows in
    ``mat`` sharing negative code ``mat[r, f]`` (0 on called sites). Sorting the 4-tuple orbit yields a strictly
    4-way invariant row key.
    """
    arr = _writable_contiguous(mat, np.int16)
    n_rows = arr.shape[0]
    if n_rows <= 1:
        return np.arange(n_rows, dtype=np.int64)
    cls_size, has_neg = _neg_class_sizes_kernel(arr)
    norm = np.where(arr < 0, -1, arr).astype(np.int8)
    flipped = np.where(norm >= 0, 1 - norm, -1).astype(np.int8)
    keys = []
    if has_neg:
        for r in range(n_rows):
            nf = norm[r].tobytes()
            nr = norm[r, ::-1].tobytes()
            ff = flipped[r].tobytes()
            fr = flipped[r, ::-1].tobytes()
            sf = cls_size[r].astype("<i2", copy=False).tobytes()
            sr = cls_size[r, ::-1].astype("<i2", copy=False).tobytes()
            keys.append(tuple(sorted(((nf, sf), (nr, sr), (ff, sf), (fr, sr)))))
    else:
        for r in range(n_rows):
            nf = norm[r].tobytes()
            nr = norm[r, ::-1].tobytes()
            ff = flipped[r].tobytes()
            fr = flipped[r, ::-1].tobytes()
            keys.append(tuple(sorted((nf, nr, ff, fr))))
    return np.asarray(sorted(range(n_rows), key=keys.__getitem__), dtype=np.int64)


def _writable_contiguous(arr, dtype) -> np.ndarray:
    """C-contiguous writable array of ``dtype`` (zero-copy when already contiguous and writable)."""
    out = np.ascontiguousarray(arr, dtype=dtype)
    return out if out.flags.writeable else out.copy()


def mosaic_evidence_components(
    evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers
):
    """(G_free, sw1) each float64 (T,): canonically orders rows under the 4-way invariant key
    (REF/ALT swap, permutation, mirror, negative-ID relabelling), remaps latent IDs canonically, executes the
    split compiled kernels (``_pi_plus_viterbi_kernel``, ``_accum_strip_kernel``, ``_finalize_site_max_kernel``,
    ``_viterbi_data_strip_kernel``, ``_viterbi_seq_strip_kernel``), and returns ``(G_free, sw1)`` aligned to
    the caller's ``tested`` row indices."""
    coded_arr = _writable_contiguous(coded, np.int16)
    alt_arr = _writable_contiguous(alternative, np.int16)
    tested_arr = _writable_contiguous(tested, np.int64)
    cols_arr = _writable_contiguous(columns, np.int64)
    kept_arr = _writable_contiguous(kept, np.bool_)
    partial_arr = _writable_contiguous(partial, np.bool_)
    haz_arr = _writable_contiguous(hazards, np.float64)
    excl = bool(exclude)
    flr = float(floor)
    w_req = int(workers)

    samples = int(evidence.shape[0])
    rows, length = int(coded_arr.shape[0]), int(coded_arr.shape[1])
    alternatives = int(alt_arr.shape[0])
    ka = alternatives - 1 if excl else alternatives
    tests = int(tested_arr.shape[0])
    out_g = np.zeros(tests, np.float64)
    out_sw = np.zeros(tests, np.float64)
    if ka <= 0 or length == 0 or samples == 0 or tests == 0:
        if ka <= 0:
            out_g[:] = np.inf
        return out_g, out_sw

    if rows > 1:
        coded_order = _canonical_coded_order(coded_arr)
        inv_coded = np.empty(rows, dtype=np.int64)
        inv_coded[coded_order] = np.arange(rows, dtype=np.int64)
        coded_canon = np.ascontiguousarray(coded_arr[coded_order], dtype=np.int16).copy()
        tested_canon = np.ascontiguousarray(inv_coded[tested_arr], dtype=np.int64)
        if excl:
            alt_canon = coded_canon
        else:
            alt_order = _canonical_coded_order(alt_arr)
            alt_canon = np.ascontiguousarray(alt_arr[alt_order], dtype=np.int16).copy()
    else:
        coded_canon = coded_arr.copy()
        tested_canon = tested_arr
        if excl:
            alt_canon = coded_canon
        else:
            alt_order = _canonical_coded_order(alt_arr)
            alt_canon = np.ascontiguousarray(alt_arr[alt_order], dtype=np.int16).copy()

    site_lat_start, site_lat_count, total_lat_slots, has_alt_unk = _canonicalize_latents_kernel(
        coded_canon, alt_canon, kept_arr, excl
    )
    kept_idx = np.ascontiguousarray(np.flatnonzero(kept_arr), dtype=np.int32)
    seq_step_c = _precompute_step_c_kernel(kept_idx, haz_arr, flr, ka)

    states = rows * (rows + 1) // 2
    first = np.empty(states, np.int64)
    second = np.empty(states, np.int64)
    q = 0
    for a in range(rows):
        first[q : q + rows - a] = a
        second[q : q + rows - a] = np.arange(a, rows, dtype=np.int64)
        q += rows - a

    n_channels = 3 if has_alt_unk else 2
    row_bytes = max(1, length * (n_channels * 8 + 12) + int(total_lat_slots) * 8)
    strip_size = max(1, min(tests, _ACCUM_BUDGET_BYTES // row_bytes))

    chk_step = max(CHECKPOINT_STEP, math.isqrt(length))
    n_chk = max(1, (length + chk_step - 1) // chk_step)

    max_batch = max(SAMPLE_BATCH, _BATCH_BUF_BUDGET // max(1, length * 4))
    batch_cap = min(samples, max_batch, max(w_req, SAMPLE_BATCH))
    batch_cap = max(1, batch_cap)
    batch_path = np.empty((batch_cap, length), np.uint16)
    batch_had_tie = np.empty(batch_cap, np.bool_)
    dummy_path_rev = np.empty((1, 1), np.uint16)

    eff_workers = max(1, w_req)
    max_chunks = max(1, (length + 255) // 256)
    n_chunks = min(eff_workers, max_chunks)
    lat_alloc = max(1, int(total_lat_slots))

    for t0 in range(0, tests, strip_size):
        t1 = min(tests, t0 + strip_size)
        ts = t1 - t0
        E_r = np.zeros((ts, length), np.float64)
        E_slot = np.zeros((ts, n_channels, length), np.float64)
        E_lat = np.zeros((ts, lat_alloc), np.float64)
        N_f = np.zeros((ts, length), np.int32)

        head = np.full(rows, -1, np.int64)
        nxt = np.full(ts, -1, np.int64)
        for ti in range(ts):
            r_idx = int(tested_canon[t0 + ti])
            nxt[ti] = head[r_idx]
            head[r_idx] = ti

        for s0 in range(0, samples, batch_cap):
            s1 = min(samples, s0 + batch_cap)
            bs = s1 - s0
            sample_ids = np.arange(s0, s1, dtype=np.int64)
            _pi_plus_viterbi_kernel(
                evidence,
                cols_arr,
                kept_arr,
                partial_arr,
                haz_arr,
                coded_canon,
                first,
                second,
                sample_ids,
                flr,
                chk_step,
                n_chk,
                False,
                True,
                batch_path,
                batch_had_tie,
            )

            tied_local = np.flatnonzero(batch_had_tie[:bs])
            tie_slot = np.full(bs, -1, np.int64)
            n_tied = int(tied_local.shape[0])
            if n_tied > 0:
                tie_slot[tied_local] = np.arange(n_tied, dtype=np.int64)
                tied_sample_ids = np.ascontiguousarray(s0 + tied_local, dtype=np.int64)
                batch_path_rev = np.empty((n_tied, length), np.uint16)
                dummy_tie = np.empty(n_tied, np.bool_)
                _pi_plus_viterbi_kernel(
                    evidence,
                    cols_arr,
                    kept_arr,
                    partial_arr,
                    haz_arr,
                    coded_canon,
                    first,
                    second,
                    tied_sample_ids,
                    flr,
                    chk_step,
                    n_chk,
                    True,
                    False,
                    batch_path_rev,
                    dummy_tie,
                )
            else:
                batch_path_rev = dummy_path_rev

            _accum_strip_kernel(
                evidence,
                cols_arr,
                partial_arr,
                coded_canon,
                first,
                second,
                head,
                nxt,
                site_lat_start,
                site_lat_count,
                bool(has_alt_unk),
                batch_path,
                batch_path_rev,
                tie_slot,
                s0,
                bs,
                n_chunks,
                N_f,
                E_r,
                E_slot,
                E_lat,
            )

        _finalize_site_max_kernel(coded_canon, tested_canon, t0, N_f, E_r, E_slot)
        _viterbi_data_strip_kernel(
            E_r,
            E_slot,
            E_lat,
            site_lat_start,
            site_lat_count,
            N_f,
            alt_canon,
            haz_arr,
            tested_canon,
            t0,
            excl,
            flr,
            out_g,
            out_sw,
        )
        _viterbi_seq_strip_kernel(
            E_r,
            E_slot,
            E_lat,
            site_lat_start,
            site_lat_count,
            N_f,
            coded_canon,
            alt_canon,
            kept_idx,
            seq_step_c,
            haz_arr,
            tested_canon,
            t0,
            excl,
            flr,
            out_g,
            out_sw,
        )

    return out_g, out_sw


def mosaic_evidence(evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers):
    """float64 (T,): G_free = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]] for each tested row r = tested[t]."""
    return mosaic_evidence_components(
        evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers
    )[0]


def working_bytes(sites: int, founders: int, threads: int) -> int:
    """Monotonic upper bound (bytes) on one mosaic_evidence call over a span of ``sites`` sites for a panel of at most
    ``founders`` rows on ``threads`` worker threads: covers adaptive checkpointed diploid tracebacks, both 2-byte
    sample-batch buffers (``batch_path`` and ``batch_path_rev`` live simultaneously), the capped accumulation strip,
    checkpointed 1-D mosaic DP including ``seq_step_c`` (A14-B11, 21 * n_sites + checkpoint scratch per
    worker), and retained span inputs."""
    n_sites = max(1, int(sites))
    k = max(1, int(founders))
    w = max(1, int(threads))
    states = k * (k + 1) // 2
    chk_step = max(CHECKPOINT_STEP, math.isqrt(n_sites))
    n_chk = max(1, (n_sites + chk_step - 1) // chk_step)
    max_batch = max(SAMPLE_BATCH, _BATCH_BUF_BUDGET // (n_sites * 4))
    batch_cap = min(max(w, SAMPLE_BATCH), max_batch)
    active = min(w, batch_cap)
    per_worker = 8 * n_chk * states + 4 * n_chk + (chk_step + 1) * (states + k + 6)
    batch_buf = 2 * batch_cap * n_sites * 2
    row_bytes_max = max(1, n_sites * (36 + 8 * k))
    # Monotonic upper bounds over all 1 <= k' <= k (strip(k') <= k' and bounded by _ACCUM_BUDGET_BYTES).
    accum_ub = min(k * row_bytes_max, max(row_bytes_max, _ACCUM_BUDGET_BYTES))
    strip_ub = max(1, min(k, _ACCUM_BUDGET_BYTES // max(1, n_sites * 28)))
    coded = 4 * k * n_sites
    # +8 * n_sites for site_lat_start (int32) and site_lat_count (int32) replacing alt_unk/coded_unk/u_map.
    span_buf = (26 + 2 * k) * n_sites
    # Per-worker 1-D DP: cov (4) + step_c (8) + seq_step_c (8, A14-B11) + z_buf (1) = 21 * n_sites,
    # plus checkpointed 1-layer DP scratch (chk_seq + chk_data + uint16 back_chunk).
    z_chk = (16 * n_chk + 2 * (chk_step + 1)) * k
    z_dp = min(w, strip_ub) * (21 * n_sites + z_chk)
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
        self._kept_idx_cache: dict[int, np.ndarray] = {}
        self._leaf_neg_cache: dict[int, np.ndarray] = {}
        self._step_c_cache: dict[tuple[int, int], np.ndarray] = {}
        self._panel_evidence: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._row_evidence: dict[tuple, tuple[float, float]] = {}
        # Separate lossless pre-screen upper-bound cache: never pollutes exact numeric caches.
        self._pruned_upper: dict[tuple, float] = {}

    # ---------------------------------------------------------------- the decisions (the rule)

    def _prescreen_margin(self, threshold: float) -> float:
        return threshold - _PRESCREEN_REL_MARGIN * (1.0 + abs(threshold))

    def _hoisted_seq_step_c(self, blocks: int, ka_eff: int) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            kept_idx = self._kept_idx_cache.get(blocks)
            if kept_idx is None:
                _, kept, _, _, _, _ = self.span(blocks)
                kept_idx = np.ascontiguousarray(np.flatnonzero(kept), dtype=np.int32)
                self._kept_idx_cache[blocks] = kept_idx
            key = (blocks, ka_eff)
            step_c = self._step_c_cache.get(key)
            if step_c is None:
                _, _, _, hazards, _, _ = self.span(blocks)
                step_c = _precompute_step_c_kernel(kept_idx, hazards, float(self.map_probability_floor), int(ka_eff))
                self._step_c_cache[key] = step_c
            return kept_idx, step_c

    def _prescreen_row(
        self, rows_arr: np.ndarray, founder: int, alt_arr: np.ndarray | None, threshold: float
    ) -> tuple[bool, float]:
        """Exact lossless O(K L + S |D|) pre-screen for one candidate row against ``alt_arr`` (or other rows)."""
        margin_thr = self._prescreen_margin(threshold)
        if margin_thr < 0.0:
            return False, math.inf
        excl = alt_arr is None
        ka_eff = int(rows_arr.shape[0]) - 1 if excl else int(alt_arr.shape[0])
        if ka_eff <= 0:
            return False, math.inf
        blocks = int(rows_arr.shape[1])
        with self._lock:
            columns, _, partial, _, offsets, leaves = self.span(blocks)
            kept_idx, seq_step_c = self._hoisted_seq_step_c(blocks, ka_eff)
            coded = self.coded(rows_arr, offsets, leaves)
            coded_alt = coded if excl else self.coded(alt_arr, offsets, leaves)
            pruned, u_bound = _z_seq_prescreen_kernel(
                self.evidence,
                columns,
                partial,
                kept_idx,
                seq_step_c,
                coded,
                int(founder),
                coded_alt,
                bool(excl),
                float(margin_thr),
            )
            return bool(pruned), float(u_bound)

    def admits(self, rows, founder: int, decision: str, threshold, alternative=None) -> bool:
        """Whether a count decision of kind ``decision`` ("join_birth", "join_death" or "refinement") may keep or add
        the larger panel ``rows`` (int K1 x B prepared rows over the span) whose extra row is ``founder``: its
        residual non-dropout evidence against the shared copying-model mosaic through ``alternative`` (int K x B, the
        decision's smaller panel; None or empty: the other rows of ``rows``) exceeds the decision's path-code
        threshold C_K = ``threshold`` (None: open).

        Runs the exact lossless ``O(K L + S |D|)`` ``z_seq`` pre-screen before invoking diploid ``pi+_s`` Viterbi;
        when ``U_seq <= threshold - margin``, returns ``False`` immediately without polluting exact caches."""
        if decision not in DECISIONS:
            raise ValueError(f"unknown count decision {decision!r}")
        if threshold is None:
            return True
        thr = float(threshold)
        margin_thr = self._prescreen_margin(thr)
        rows_arr = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        fi = int(founder)
        r_bytes = rows_arr.tobytes()
        is_self = alternative is None or len(alternative) == 0

        if is_self:
            panel_key = (rows_arr.shape, r_bytes)
            row_key = (rows_arr.shape, r_bytes, fi, None)
            with self._lock:
                panel_found = self._panel_evidence.get(panel_key)
                if panel_found is not None:
                    return float(panel_found[0][fi]) > thr
                row_found = self._row_evidence.get(row_key)
                if row_found is not None:
                    return float(row_found[0]) > thr
                cached_u = self._pruned_upper.get(row_key)
                if cached_u is not None and cached_u <= margin_thr:
                    return False
            pruned, u_bound = self._prescreen_row(rows_arr, fi, None, thr)
            if pruned:
                with self._lock:
                    prev = self._pruned_upper.get(row_key)
                    if prev is None or u_bound < prev:
                        self._pruned_upper[row_key] = u_bound
                return False
            if decision == "join_birth" or self.strip_size(rows_arr) < rows_arr.shape[0]:
                return self._single_self_evidence_pair(rows_arr, fi)[0] > thr
            return self.carrier_evidence(rows_arr, fi, None) > thr

        alt_arr = np.ascontiguousarray(np.asarray(alternative, dtype=np.int64))
        key = (rows_arr.shape, r_bytes, fi, alt_arr.shape, alt_arr.tobytes())
        with self._lock:
            row_found = self._row_evidence.get(key)
            if row_found is not None:
                return float(row_found[0]) > thr
            cached_u = self._pruned_upper.get(key)
            if cached_u is not None and cached_u <= margin_thr:
                return False
        pruned, u_bound = self._prescreen_row(rows_arr, fi, alt_arr, thr)
        if pruned:
            with self._lock:
                prev = self._pruned_upper.get(key)
                if prev is None or u_bound < prev:
                    self._pruned_upper[key] = u_bound
            return False
        return self.carrier_evidence(rows_arr, fi, alt_arr) > thr

    def bound_skips(self, rows, threshold) -> bool:
        """Whether the refinement's deletion bound may prove the keep of panel ``rows`` (int K1 x B) without a count
        decision: only if every row's evidence against the other rows exceeds the bound's path-code threshold
        ``threshold`` (None: the bound decides alone)."""
        if threshold is None:
            return True
        thr = float(threshold)
        margin_thr = self._prescreen_margin(thr)
        rows_arr = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        k1 = int(rows_arr.shape[0])
        r_bytes = rows_arr.tobytes()
        panel_key = (rows_arr.shape, r_bytes)
        with self._lock:
            panel_found = self._panel_evidence.get(panel_key)
            if panel_found is not None:
                return all(float(value) > thr for value in panel_found[0])
            for fi in range(k1):
                row_key = (rows_arr.shape, r_bytes, fi, None)
                row_found = self._row_evidence.get(row_key)
                if row_found is not None and float(row_found[0]) <= thr:
                    return False
                cached_u = self._pruned_upper.get(row_key)
                if cached_u is not None and cached_u <= margin_thr:
                    return False
        if k1 >= 2 and margin_thr >= 0.0:
            blocks = int(rows_arr.shape[1])
            with self._lock:
                columns, _, partial, _, offsets, leaves = self.span(blocks)
                kept_idx, seq_step_c = self._hoisted_seq_step_c(blocks, k1 - 1)
                coded = self.coded(rows_arr, offsets, leaves)
                for fi in range(k1):
                    row_key = (rows_arr.shape, r_bytes, fi, None)
                    if row_key in self._row_evidence:
                        continue
                    pruned, u_bound = _z_seq_prescreen_kernel(
                        self.evidence,
                        columns,
                        partial,
                        kept_idx,
                        seq_step_c,
                        coded,
                        fi,
                        coded,
                        True,
                        float(margin_thr),
                    )
                    if pruned:
                        prev = self._pruned_upper.get(row_key)
                        if prev is None or float(u_bound) < prev:
                            self._pruned_upper[row_key] = float(u_bound)
                        return False
        return all(float(value) > thr for value in self.panel_evidence(rows_arr))

    # ---------------------------------------------------------------- statistics

    def strip_size(self, rows, alternative=None) -> int:
        """Maximum tested rows evaluated in one shared pi+ strip without exceeding _ACCUM_BUDGET_BYTES.

        Accounts for ``E_r``, ``E_slot`` (2 channels on all-called panels = 28 bytes/site, 3 channels on partial
        panels = 36 bytes/site), ``N_f``, and the sparse shared-latent delta ``E_lat`` (bounded by actual leaf
        uncalled multiplicity per partial site instead of dense ``K_a * n_partial``)."""
        arr = np.asarray(rows)
        blocks = int(arr.shape[1])
        _, _, partial, _, offsets, _ = self.span(blocks)
        length = int(offsets[-1])
        alt_rows = (
            int(arr.shape[0])
            if (alternative is None or len(alternative) == 0)
            else int(np.asarray(alternative).shape[0])
        )
        n_partial = int(np.count_nonzero(partial))
        n_channels = 3 if n_partial > 0 else 2
        if n_partial > 0:
            with self._lock:
                leaf_neg = self._leaf_neg_cache[blocks]
            est_lat_slots = int(np.sum(np.minimum(leaf_neg[partial], alt_rows)))
        else:
            est_lat_slots = 0
        row_bytes = max(1, length * (n_channels * 8 + 12) + est_lat_slots * 8)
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
                leaves = [coded_leaf(p) for p in panels] if self.leaves is None else list(self.leaves[:blocks])
                kept_c = np.ascontiguousarray(kept)
                found = (
                    np.ascontiguousarray(columns, dtype=np.int64),
                    kept_c,
                    np.ascontiguousarray(partial),
                    np.ascontiguousarray(hazards, dtype=np.float64),
                    offsets,
                    leaves,
                )
                self._spans[blocks] = found
                self._kept_idx_cache[blocks] = np.ascontiguousarray(np.flatnonzero(kept_c), dtype=np.int32)
                self._leaf_neg_cache[blocks] = (
                    np.concatenate([np.sum(lf < 0, axis=0, dtype=np.int16) for lf in leaves])
                    if leaves
                    else np.zeros(0, dtype=np.int16)
                )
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
