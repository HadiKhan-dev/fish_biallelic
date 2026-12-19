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

import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numba
import numpy as np

from haplotype_reconstruction.core.kernels import kernel, ro_view


def _bind_wrapper(wrapper: Any, dispatcher: Any) -> None:
    """Expose live dispatcher inspection attributes on a read-only-view Python wrapper."""
    wrapper.kernel_declaration = dispatcher.kernel_declaration
    wrapper.overloads = dispatcher.overloads
    wrapper.signatures = dispatcher.overloads.keys()
    wrapper.py_func = dispatcher.py_func

from ...shared.emissions import centred_likelihoods as _centred_likelihoods
from ..parameters import SEQUENCE_MISMATCH_RATE
from ..refinement.component_workspace import coded_leaf, map_hazards
from ..refinement.objective import pair_code7
from ..refinement.parameters import DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR
from ..site_viterbi import (
    CHECKPOINT_MIN_STEP,
    collect_active_sites,
    decode_sample_active,
    precompute_adj_step_cost,
)
from ..site_viterbi import (
    site_emissions as _site_emissions,
)
from ..site_viterbi import (
    step_switch_cost as _step_switch_cost,
)

# The count decisions the gate is asked of ("refinement": a deletion probe of the refinement's count pass).
DECISIONS = ("join_birth", "join_death", "refinement")

# The traceback's narrow types (uint8 row indices, uint16 pair states) bound a panel's rows.
MAX_ROWS = 255

# Checkpointing & sample-batch constants (numerical/memory layout only; never change mathematical outputs).
CHECKPOINT_STEP = CHECKPOINT_MIN_STEP
SAMPLE_BATCH = 16
# Combined budget for batch_path and batch_path_rev (4 bytes/site total when both are live simultaneously).
_BATCH_BUF_BUDGET = 160 << 20
_ACCUM_BUDGET_BYTES = 256 << 20
# Byte and entry caps for cached run-length-encoded pi+_s paths reused across strips and gate queries (R-NEW-2).
_PI_RLE_BUDGET_BYTES = 128 << 20
_PI_CACHE_MAX_ENTRIES = 16
# Entry and byte caps for hoisted seq_step_c and raw-int64-key result LRU caches (AUDIT-02 B8).
_STEP_C_CACHE_MAX_ENTRIES = 8
_STEP_C_CACHE_MAX_BYTES = 64 << 20
_PANEL_CACHE_MAX_ENTRIES = 1024
_PANEL_CACHE_MAX_BYTES = 32 << 20
_ROW_CACHE_MAX_ENTRIES = 4096
_ROW_EVIDENCE_MAX_BYTES = 64 << 20
_ROW_UPPER_MAX_BYTES = 32 << 20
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
# _site_emissions and _step_switch_cost are shared with exchange via science.assembly.site_viterbi (A20-10).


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
    site_lat_start = np.zeros(length, np.int64)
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
    overloads="i64, f32[3]:ro, i64[1], b[1]*2, f64[1], i16[2]:ro, i64[1], f64[1], f64*3, i64*3, b*2, u16[2], b[1]",
    cache=True,
    nogil=True,
)
def _pi_plus_viterbi_sample(
    bi,
    evidence,
    columns,
    kept,
    partial,
    hazards,
    coded,
    sample_indices,
    adj_step_cost,
    floor,
    one_minus_inv_k,
    log_k,
    chk_step,
    length,
    states,
    reverse,
    check_ties,
    out_path,
    out_had_tie,
):
    """Run one sample's checkpointed diploid ``pi+_s`` Viterbi (outlined from _pi_plus_viterbi_impl)."""
    s = np.int64(sample_indices[bi])
    for f in range(length):
        out_path[bi, f] = _NO_SITE
    if check_ties:
        out_had_tie[bi] = False
    active = np.empty(length, np.int32)
    step_cost = np.empty(length, np.float64)
    count = collect_active_sites(
        evidence,
        s,
        columns,
        True,
        kept,
        hazards,
        adj_step_cost,
        floor,
        one_minus_inv_k,
        log_k,
        active,
        step_cost,
    )
    if count == 0:
        return
    direct = count <= chk_step
    ckpt_rows = 1 if direct else (count - 1) // chk_step + 1
    seg_len = count if direct else chk_step + 1
    ckpt = np.empty((ckpt_rows, states), np.float64)
    seg_back = np.empty((seg_len, states), np.int16)
    path = np.empty(count, np.int16)
    _, had_tie = decode_sample_active(
        coded,
        evidence,
        s,
        columns,
        np.bool_(True),
        partial,
        np.bool_(True),
        active,
        step_cost,
        np.int64(count),
        np.int64(chk_step),
        np.bool_(reverse),
        np.bool_(check_ties),
        np.bool_(False),
        ckpt,
        seg_back,
        path,
    )
    for idx in range(count):
        out_path[bi, active[idx]] = np.uint16(path[idx])
    if check_ties and count >= 2:
        out_had_tie[bi] = had_tie


@kernel(
    overloads="f32[3]:ro, i64[1], b[1], b[1], f64[1], i16[2]:ro, i64[1]*3, f64, i64, i64, b, b, u16[2], b[1]",
    cache=True, parallel=True, nogil=True,
)
def _pi_plus_viterbi_impl(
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
    """Direction-parameterized checkpointed diploid ``pi+_s`` Viterbi (A14-P03, A20-02, A20-10)
    delegating to :func:`..site_viterbi.decode_sample_active` while preserving sparse ``_NO_SITE`` output."""
    bs = sample_indices.shape[0]
    rows, length = coded.shape
    states = first.shape[0]
    if bs == 0:
        return
    if rows == 0 or length == 0:
        for bi in numba.prange(bs):
            for f in range(length):
                out_path[bi, f] = _NO_SITE
            if check_ties:
                out_had_tie[bi] = False
        return
    one_minus_inv_k = 1.0 - 1.0 / rows
    log_k = math.log(float(rows))
    adj_step_cost = precompute_adj_step_cost(length, hazards, floor, one_minus_inv_k, log_k)

    for bi in numba.prange(bs):
        _pi_plus_viterbi_sample(
            np.int64(bi),
            evidence,
            columns,
            kept,
            partial,
            hazards,
            coded,
            sample_indices,
            adj_step_cost,
            floor,
            one_minus_inv_k,
            log_k,
            chk_step,
            length,
            states,
            reverse,
            check_ties,
            out_path,
            out_had_tie,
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
    """Run ``_pi_plus_viterbi_impl`` with zero-copy read-only views on ``evidence`` and ``coded``."""
    return _pi_plus_viterbi_impl(
        ro_view(evidence),
        columns,
        kept,
        partial,
        hazards,
        ro_view(coded),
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
    )


_bind_wrapper(_pi_plus_viterbi_kernel, _pi_plus_viterbi_impl)


# Legacy name alias for tests inspecting the module's diploid Viterbi kernel declaration.
_mosaic_evidence_components_kernel = _pi_plus_viterbi_kernel


@kernel(
    overloads=(
        "i64, f32[3]:ro, i64[1], b[1], i16[2], i64[1]*5, i32[1], b, u16[2]*2, i64[1],"
        " i64*4, i32[2], f64[2], f64[3], f64[2]"
    ),
    cache=True,
    nogil=True,
)
def _accum_strip_chunk(
    chunk,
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
    length,
    N_f,
    E_r,
    E_slot,
    E_lat,
):
    """Accumulate one disjoint site chunk in ascending sample order (outlined from _accum_strip_impl)."""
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
                        np.int64(2),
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
                            np.int64(1),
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
                            np.int64(1),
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
                    np.int64(2),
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


@kernel(
    overloads=(
        "f32[3]:ro, i64[1], b[1], i16[2], i64[1]*4, i64[1], i32[1], b, u16[2], u16[2], i64[1], i64*3, i32[2], "
        "f64[2], f64[3], f64[2]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _accum_strip_impl(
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
        _accum_strip_chunk(
            np.int64(chunk),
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
            length,
            N_f,
            E_r,
            E_slot,
            E_lat,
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
    """Run ``_accum_strip_impl`` with a zero-copy read-only view on ``evidence``."""
    return _accum_strip_impl(
        ro_view(evidence),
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
    )


_bind_wrapper(_accum_strip_kernel, _accum_strip_impl)


@kernel(overloads="u16[2], i64, i64[1]", cache=True, parallel=True, nogil=True)
def _rle_count_kernel(path, bs, counts):
    """Count active-state runs per sample row in ``path[:bs]`` (carrying state across ``_NO_SITE`` gaps)."""
    length = path.shape[1]
    for bi in numba.prange(bs):
        prev = _NO_SITE
        n_runs = np.int64(0)
        for f in range(length):
            v = path[bi, f]
            if v != _NO_SITE and v != prev:
                n_runs += 1
                prev = v
        counts[bi] = n_runs


@kernel(overloads="u16[2], i64, i64[1], i32[1], u16[1]", cache=True, parallel=True, nogil=True)
def _rle_fill_kernel(path, bs, offsets, starts, states):
    """Populate CSR ``(starts, states)`` active-site runs for ``path[:bs]``."""
    length = path.shape[1]
    for bi in numba.prange(bs):
        prev = _NO_SITE
        pos = offsets[bi]
        for f in range(length):
            v = path[bi, f]
            if v != _NO_SITE and v != prev:
                starts[pos] = np.int32(f)
                states[pos] = v
                pos += 1
                prev = v


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _rle_find_run(starts, lo, hi, target):
    """Largest index ``ri`` in ``[lo, hi)`` with ``starts[ri] <= target`` (requires ``starts[lo] <= target``)."""
    l_idx = lo
    r_idx = hi - 1
    while l_idx < r_idx:
        mid = (l_idx + r_idx + 1) // 2
        if int(starts[mid]) <= target:
            l_idx = mid
        else:
            r_idx = mid - 1
    return l_idx


@kernel(
    overloads=(
        "i64, f32[3]:ro, i64[1], b[1]*2, i16[2], i64[1]*5, i32[1], b, i64[1], i32[1], u16[1],"
        " i64[1]*2, i32[1], u16[1], i64*4, i32[2], f64[2], f64[3], f64[2]"
    ),
    cache=True,
    nogil=True,
)
def _accum_strip_rle_chunk(
    chunk,
    evidence,
    columns,
    kept,
    partial,
    coded,
    first,
    second,
    head,
    nxt,
    site_lat_start,
    site_lat_count,
    has_alt_unk,
    fwd_off,
    fwd_starts,
    fwd_states,
    rev_slot,
    rev_off,
    rev_starts,
    rev_states,
    s0,
    bs,
    n_chunks,
    length,
    N_f,
    E_r,
    E_slot,
    E_lat,
):
    """Accumulate one disjoint RLE site chunk in ascending sample order (outlined from _accum_strip_rle_impl)."""
    c_lo = (length * chunk) // n_chunks
    c_hi = (length * (chunk + 1)) // n_chunks
    if c_lo >= c_hi:
        return
    em = np.empty(7, np.float64)
    for bi in range(bs):
        f_lo = fwd_off[bi]
        f_hi = fwd_off[bi + 1]
        if f_lo == f_hi:
            continue
        first_active = int(fwd_starts[f_lo])
        if first_active >= c_hi:
            continue
        s = s0 + bi
        r_sl = rev_slot[bi]
        start_pos = c_lo if c_lo > first_active else first_active
        fi = f_lo if start_pos == first_active else _rle_find_run(fwd_starts, f_lo, f_hi, start_pos)
        if r_sl < 0:
            while fi < f_hi:
                rs = int(fwd_starts[fi])
                if rs >= c_hi:
                    break
                r_lo = rs if rs > start_pos else start_pos
                re = int(fwd_starts[fi + 1]) if fi + 1 < f_hi else length
                r_hi = re if re < c_hi else c_hi
                q_fwd = fwd_states[fi]
                a = first[q_fwd]
                b = second[q_fwd]
                if head[a] >= 0 or (b != a and head[b] >= 0):
                    for f in range(r_lo, r_hi):
                        if not kept[f]:
                            continue
                        column = columns[f]
                        ok, _, _, _ = _centred_likelihoods(
                            evidence[s, column, 0], evidence[s, column, 1], evidence[s, column, 2]
                        )
                        if not ok:
                            continue
                        _site_emissions(
                            np.float64(evidence[s, column, 0]),
                            np.float64(evidence[s, column, 1]),
                            np.float64(evidence[s, column, 2]),
                            partial[f],
                            em,
                        )
                        _accum_carrier_site_max(
                            q_fwd, np.int64(2), 2.0, first, second, head, nxt, coded, site_lat_start, site_lat_count,
                            has_alt_unk, em, f, N_f, E_r, E_slot, E_lat,
                        )
                fi += 1
        else:
            v_lo = rev_off[r_sl]
            v_hi = rev_off[r_sl + 1]
            vi = v_lo if start_pos == first_active else _rle_find_run(rev_starts, v_lo, v_hi, start_pos)
            pos = start_pos
            while pos < c_hi and fi < f_hi and vi < v_hi:
                f_end = int(fwd_starts[fi + 1]) if fi + 1 < f_hi else length
                v_end = int(rev_starts[vi + 1]) if vi + 1 < v_hi else length
                nxt_pos = f_end if f_end < v_end else v_end
                if nxt_pos > c_hi:
                    nxt_pos = c_hi
                q_fwd = fwd_states[fi]
                q_rev = rev_states[vi]
                if q_rev == q_fwd:
                    a = first[q_fwd]
                    b = second[q_fwd]
                    if head[a] >= 0 or (b != a and head[b] >= 0):
                        for f in range(pos, nxt_pos):
                            if not kept[f]:
                                continue
                            column = columns[f]
                            ok, _, _, _ = _centred_likelihoods(
                                evidence[s, column, 0], evidence[s, column, 1], evidence[s, column, 2]
                            )
                            if not ok:
                                continue
                            _site_emissions(
                                np.float64(evidence[s, column, 0]),
                                np.float64(evidence[s, column, 1]),
                                np.float64(evidence[s, column, 2]),
                                partial[f],
                                em,
                            )
                            _accum_carrier_site_max(
                                q_fwd, np.int64(2), 2.0, first, second, head, nxt, coded, site_lat_start, site_lat_count,
                                has_alt_unk, em, f, N_f, E_r, E_slot, E_lat,
                            )
                else:
                    a1, b1 = first[q_fwd], second[q_fwd]
                    a2, b2 = first[q_rev], second[q_rev]
                    need1 = head[a1] >= 0 or (b1 != a1 and head[b1] >= 0)
                    need2 = head[a2] >= 0 or (b2 != a2 and head[b2] >= 0)
                    if need1 or need2:
                        for f in range(pos, nxt_pos):
                            if not kept[f]:
                                continue
                            column = columns[f]
                            ok, _, _, _ = _centred_likelihoods(
                                evidence[s, column, 0], evidence[s, column, 1], evidence[s, column, 2]
                            )
                            if not ok:
                                continue
                            _site_emissions(
                                np.float64(evidence[s, column, 0]),
                                np.float64(evidence[s, column, 1]),
                                np.float64(evidence[s, column, 2]),
                                partial[f],
                                em,
                            )
                            if need1:
                                _accum_carrier_site_max(
                                    q_fwd, np.int64(1), 1.0, first, second, head, nxt, coded, site_lat_start, site_lat_count,
                                    has_alt_unk, em, f, N_f, E_r, E_slot, E_lat,
                                )
                            if need2:
                                _accum_carrier_site_max(
                                    q_rev, np.int64(1), 1.0, first, second, head, nxt, coded, site_lat_start, site_lat_count,
                                    has_alt_unk, em, f, N_f, E_r, E_slot, E_lat,
                                )
                pos = nxt_pos
                if f_end == pos:
                    fi += 1
                if v_end == pos:
                    vi += 1


@kernel(
    overloads=(
        "f32[3]:ro, i64[1], b[1], b[1], i16[2], i64[1]*4, i64[1], i32[1], b,"
        " i64[1], i32[1], u16[1], i64[1], i64[1], i32[1], u16[1], i64*3, i32[2], f64[2], f64[3], f64[2]"
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _accum_strip_rle_impl(
    evidence,
    columns,
    kept,
    partial,
    coded,
    first,
    second,
    head,
    nxt,
    site_lat_start,
    site_lat_count,
    has_alt_unk,
    fwd_off,
    fwd_starts,
    fwd_states,
    rev_slot,
    rev_off,
    rev_starts,
    rev_states,
    s0,
    bs,
    n_chunks,
    N_f,
    E_r,
    E_slot,
    E_lat,
):
    """Accumulate ``E_r, E_slot, E_lat, N_f`` directly from cached RLE ``pi+_s`` runs in ascending sample order.

    Runs whose founder pair misses the strip's tested set ``head`` are skipped in ``O(1)`` without touching
    ``evidence``; active-site membership uses ``kept[f]`` and ``centred_likelihoods`` (matching
    ``collect_active_sites`` exactly), yielding bit-identical sums to ``_accum_strip_kernel``.
    """
    length = coded.shape[1]
    for chunk in numba.prange(n_chunks):
        _accum_strip_rle_chunk(
            np.int64(chunk),
            evidence,
            columns,
            kept,
            partial,
            coded,
            first,
            second,
            head,
            nxt,
            site_lat_start,
            site_lat_count,
            has_alt_unk,
            fwd_off,
            fwd_starts,
            fwd_states,
            rev_slot,
            rev_off,
            rev_starts,
            rev_states,
            s0,
            bs,
            n_chunks,
            length,
            N_f,
            E_r,
            E_slot,
            E_lat,
        )


def _accum_strip_rle_kernel(
    evidence,
    columns,
    kept,
    partial,
    coded,
    first,
    second,
    head,
    nxt,
    site_lat_start,
    site_lat_count,
    has_alt_unk,
    fwd_off,
    fwd_starts,
    fwd_states,
    rev_slot,
    rev_off,
    rev_starts,
    rev_states,
    s0,
    bs,
    n_chunks,
    N_f,
    E_r,
    E_slot,
    E_lat,
):
    """Run ``_accum_strip_rle_impl`` with a zero-copy read-only view on ``evidence``."""
    return _accum_strip_rle_impl(
        ro_view(evidence),
        columns,
        kept,
        partial,
        coded,
        first,
        second,
        head,
        nxt,
        site_lat_start,
        site_lat_count,
        has_alt_unk,
        fwd_off,
        fwd_starts,
        fwd_states,
        rev_slot,
        rev_off,
        rev_starts,
        rev_states,
        s0,
        bs,
        n_chunks,
        N_f,
        E_r,
        E_slot,
        E_lat,
    )


_bind_wrapper(_accum_strip_rle_kernel, _accum_strip_rle_impl)


def _rle_encode_batch(
    batch_path: np.ndarray,
    bs: int,
    batch_path_rev: np.ndarray,
    tie_slot: np.ndarray,
    n_tied: int,
    *,
    max_bytes: int | None = None,
):
    """Encode one sample batch's forward (and differing reversed tied) diploid paths into compact CSR RLE.

    When ``max_bytes`` is given, checks required byte counts before allocating ``f_starts``/``tr_starts``/
    ``r_starts`` and returns ``(None, estimated_bytes)`` if live RLE storage would exceed ``max_bytes``."""
    base_bytes = (2 * int(bs) + 2) * 8  # f_off (bs+1), rev_slot (bs), r_off (1)
    if max_bytes is not None and base_bytes > max_bytes:
        return None, base_bytes
    f_counts = np.empty(bs, np.int64)
    _rle_count_kernel(batch_path, int(bs), f_counts)
    f_off = np.zeros(bs + 1, np.int64)
    np.cumsum(f_counts, out=f_off[1:])
    f_tot = int(f_off[bs])
    fwd_bytes = base_bytes + 6 * f_tot
    if max_bytes is not None and fwd_bytes > max_bytes:
        return None, fwd_bytes
    f_starts = np.empty(f_tot, np.int32)
    f_states = np.empty(f_tot, np.uint16)
    _rle_fill_kernel(batch_path, int(bs), f_off, f_starts, f_states)

    rev_slot = np.full(bs, -1, np.int64)
    r_off = np.zeros(1, np.int64)
    r_starts = np.empty(0, np.int32)
    r_states = np.empty(0, np.uint16)
    if n_tied > 0:
        tr_counts = np.empty(n_tied, np.int64)
        _rle_count_kernel(batch_path_rev, int(n_tied), tr_counts)
        tr_off = np.zeros(n_tied + 1, np.int64)
        np.cumsum(tr_counts, out=tr_off[1:])
        tr_tot = int(tr_off[n_tied])
        est_rev = fwd_bytes + 6 * tr_tot + 8 * int(n_tied)
        if max_bytes is not None and est_rev > max_bytes:
            return None, est_rev
        tr_starts = np.empty(tr_tot, np.int32)
        tr_states = np.empty(tr_tot, np.uint16)
        _rle_fill_kernel(batch_path_rev, int(n_tied), tr_off, tr_starts, tr_states)
        keep_st: list[np.ndarray] = []
        keep_vl: list[np.ndarray] = []
        keep_lens: list[int] = []
        in_order = True
        for bi in range(bs):
            sl = int(tie_slot[bi])
            if sl < 0:
                continue
            fs = f_starts[int(f_off[bi]) : int(f_off[bi + 1])]
            fv = f_states[int(f_off[bi]) : int(f_off[bi + 1])]
            rs = tr_starts[int(tr_off[sl]) : int(tr_off[sl + 1])]
            rv = tr_states[int(tr_off[sl]) : int(tr_off[sl + 1])]
            if fs.shape == rs.shape and np.array_equal(fs, rs) and np.array_equal(fv, rv):
                continue
            if sl != len(keep_lens):
                in_order = False
            rev_slot[bi] = len(keep_lens)
            keep_st.append(rs)
            keep_vl.append(rv)
            keep_lens.append(int(rs.shape[0]))
        if keep_lens:
            if len(keep_lens) == n_tied and in_order:
                # Every tied sample differs in slot order: reuse tr_* buffers without a second allocation.
                r_off, r_starts, r_states = tr_off, tr_starts, tr_states
            else:
                r_tot = sum(keep_lens)
                final_est = fwd_bytes + 6 * r_tot + 8 * len(keep_lens)
                if max_bytes is not None and (final_est + 6 * tr_tot) > max_bytes:
                    return None, final_est
                r_off = np.zeros(len(keep_lens) + 1, np.int64)
                np.cumsum(np.asarray(keep_lens, np.int64), out=r_off[1:])
                r_starts = np.ascontiguousarray(np.concatenate(keep_st), dtype=np.int32)
                r_states = np.ascontiguousarray(np.concatenate(keep_vl), dtype=np.uint16)
    nbytes = int(
        f_off.nbytes + f_starts.nbytes + f_states.nbytes + rev_slot.nbytes
        + r_off.nbytes + r_starts.nbytes + r_states.nbytes
    )
    if max_bytes is not None and nbytes > max_bytes:
        return None, nbytes
    return (f_off, f_starts, f_states, rev_slot, r_off, r_starts, r_states), nbytes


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


@kernel(
    overloads="f64[2], f64[3], f64[2], i64[1], i32[1], i32[2], i16[2], i64*2, b, i32[1], i64, f64[1], b*2, u8[1]",
    cache=True,
    nogil=True,
)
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
        "i64, f64[2], f64[3], f64[2], i64[1], i32[1], i32[2], i16[2], f64[1], i64[1], i64, b, f64, i64*2, f64[1]*2"
    ),
    cache=True,
    nogil=True,
)
def _viterbi_data_strip_row(
    ti,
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
    length,
    ka,
    out_g,
    out_sw,
):
    """Run one tested row's 1-D ``z_data`` Viterbi pass (outlined from _viterbi_data_strip_kernel)."""
    r = tested[t0 + ti]
    cov = np.empty(length, np.int32)
    n_cov = np.int64(0)
    for f in range(length):
        if N_f[ti, f] > 0:
            cov[n_cov] = f
            n_cov += 1
    if n_cov == 0:
        out_g[t0 + ti] = 0.0
        out_sw[t0 + ti] = 0.0
        return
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
        np.bool_(False),
        np.bool_(True),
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
            np.bool_(True),
            np.bool_(False),
            z_buf,
        )
        g_fwd = 0.5 * (g_fwd + g_rev)
        sw_fwd = 0.5 * (sw_fwd + sw_rev)
    out_g[t0 + ti] = g_fwd
    out_sw[t0 + ti] = sw_fwd


@kernel(
    overloads=(
        "f64[2], f64[3], f64[2], i64[1], i32[1], i32[2], i16[2], "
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
        _viterbi_data_strip_row(
            np.int64(ti),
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
            length,
            ka,
            out_g,
            out_sw,
        )


# ---------------------------------------------------------------- Kernel 3: uncapped 1-D z_seq DP + min selector


@kernel(
    overloads="f64[2], f64[3], f64[2], i64[1], i32[1], i32[2], i16[2]*2, i64*2, b, i32[1], f64[1]*2, b*2, u8[1]",
    cache=True,
    nogil=True,
)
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
        "i64, f64[2], f64[3], f64[2], i64[1], i32[1], i32[2], i16[2]*2, i32[1], f64[1]*2,"
        " i64[1], i64, b, f64, i64*3, f64[1]*2"
    ),
    cache=True,
    nogil=True,
)
def _viterbi_seq_strip_row(
    ti,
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
    length,
    n_seq,
    ka,
    out_g,
    out_sw,
):
    """Run one tested row's 1-D ``z_seq`` Viterbi pass and min selector (outlined from _viterbi_seq_strip_kernel)."""
    r = tested[t0 + ti]
    n_cov = 0
    for f in range(length):
        if N_f[ti, f] > 0:
            n_cov += 1
    if n_cov == 0:
        return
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
        np.bool_(False),
        np.bool_(True),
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
            np.bool_(True),
            np.bool_(False),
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


@kernel(
    overloads=(
        "f64[2], f64[3], f64[2], i64[1], i32[1], i32[2], i16[2], i16[2], i32[1], f64[1], f64[1], i64[1], i64, b, "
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
        _viterbi_seq_strip_row(
            np.int64(ti),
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
            length,
            n_seq,
            ka,
            out_g,
            out_sw,
        )


# ---------------------------------------------------------------- Kernel 4: exact lossless O(K L + S |D|) z_seq pre-screen


@kernel(overloads="i16[2], i64, i16[2], b, i32[1], f64[1], b*2, u8[1]", cache=True, nogil=True)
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


@kernel(
    overloads="f32[3]:ro, i64[1], b[1], i32[1], i16[2], i64, i16[2], u8[1], f64",
    cache=True,
    parallel=True,
    nogil=True,
)
def _prescreen_upper_bound(evidence, columns, partial, kept_idx, coded, r, alternative, z_buf, limit):
    """Exact non-Group-A upper bound ``U_seq(z_buf)`` over mismatch sites ``D`` with early exit above ``limit``.

    Collects active mismatch sites in L1-resident chunks (ramping 64 -> 256 -> 1024 -> 2048 for fast early exit
    on strong founders) and scans ``evidence[s, column, :]`` sequentially per sample across ``prange(samples)``
    with deterministic canonical reduction over samples.
    """
    samples = evidence.shape[0]
    rows = coded.shape[0]
    n_seq = kept_idx.shape[0]
    if samples == 0 or n_seq == 0:
        return 0.0
    total_u = 0.0
    max_chunk = 2048
    chunk_target = 64
    m_col = np.empty(max_chunk, np.int64)
    m_need_part = np.empty(max_chunk, np.bool_)
    m_ncls = np.empty(max_chunk, np.int8)
    m_cr = np.empty((max_chunk, 6), np.int8)
    m_cx = np.empty((max_chunk, 6), np.int8)
    per_sample = np.empty(samples, np.float64)
    c_r = np.empty(6, np.int64)
    c_x = np.empty(6, np.int64)

    m_cnt = 0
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

        m_col[m_cnt] = columns[f]
        m_need_part[m_cnt] = partial[f] or (ra < 0) or (xa < 0) or has_p_eq_ra or has_p_eq_xa or has_p_other_neg
        m_ncls[m_cnt] = np.int8(n_cls)
        for j in range(n_cls):
            m_cr[m_cnt, j] = np.int8(c_r[j])
            m_cx[m_cnt, j] = np.int8(c_x[j])
        m_cnt += 1

        if m_cnt == chunk_target:
            for s in numba.prange(samples):
                em = np.empty(7, np.float64)
                acc = 0.0
                for k in range(m_cnt):
                    column = m_col[k]
                    raw0 = evidence[s, column, 0]
                    raw1 = evidence[s, column, 1]
                    raw2 = evidence[s, column, 2]
                    p0 = np.float64(raw0)
                    p1 = np.float64(raw1)
                    p2 = np.float64(raw2)
                    if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                        continue
                    _site_emissions(p0, p1, p2, m_need_part[k], em)
                    best_d = 0.0
                    nc = int(m_ncls[k])
                    for j in range(nc):
                        d = em[int(m_cr[k, j])] - em[int(m_cx[k, j])]
                        if d > best_d:
                            best_d = d
                    acc += best_d
                per_sample[s] = acc
            for s in range(samples):
                total_u += per_sample[s]
            m_cnt = 0
            if total_u > limit:
                return total_u
            if chunk_target < max_chunk:
                chunk_target = min(max_chunk, chunk_target * 4)

    if m_cnt > 0:
        for s in numba.prange(samples):
            em = np.empty(7, np.float64)
            acc = 0.0
            for k in range(m_cnt):
                column = m_col[k]
                raw0 = evidence[s, column, 0]
                raw1 = evidence[s, column, 1]
                raw2 = evidence[s, column, 2]
                p0 = np.float64(raw0)
                p1 = np.float64(raw1)
                p2 = np.float64(raw2)
                if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                    continue
                _site_emissions(p0, p1, p2, m_need_part[k], em)
                best_d = 0.0
                nc = int(m_ncls[k])
                for j in range(nc):
                    d = em[int(m_cr[k, j])] - em[int(m_cx[k, j])]
                    if d > best_d:
                        best_d = d
                acc += best_d
            per_sample[s] = acc
        for s in range(samples):
            total_u += per_sample[s]
    return total_u


@kernel(
    overloads="f32[3]:ro, i64[1], b[1], i32[1], f64[1], i16[2], i64, i16[2], b, f64",
    cache=True,
    nogil=True,
)
def _z_seq_prescreen_impl(
    evidence, columns, partial, kept_idx, seq_step_c, coded, r, alternative, exclude, margin_thr
):
    """Exact lossless O(K L + S |D|) ``z_seq`` pre-screen certificate for ``FounderGate.admits`` / ``bound_skips``.

    Returns ``(pruned, u_bound)``. Whenever ``pruned`` is True, ``G_free <= u_bound <= margin_thr < threshold`` is
    mathematically guaranteed (including symmetric averaging when ``z_pure`` hits an optimal-path tie).
    """
    if coded.shape[0] > MAX_ROWS or alternative.shape[0] > MAX_ROWS:
        raise ValueError("founder gate rows exceed MAX_ROWS")
    n_seq = kept_idx.shape[0]
    if n_seq == 0:
        return (0.0 <= margin_thr), 0.0
    if not (margin_thr >= 0.0):
        return False, np.inf
    z_buf = np.empty(n_seq, np.uint8)
    pure_tie = _z_pure_pass_1d(
        coded, r, alternative, exclude, kept_idx, seq_step_c, np.bool_(False), np.bool_(True), z_buf
    )
    if not pure_tie:
        u_fwd = _prescreen_upper_bound(evidence, columns, partial, kept_idx, coded, r, alternative, z_buf, margin_thr)
        return (u_fwd <= margin_thr), u_fwd
    limit_fwd = 2.0 * margin_thr
    u_fwd = _prescreen_upper_bound(evidence, columns, partial, kept_idx, coded, r, alternative, z_buf, limit_fwd)
    if not (u_fwd <= limit_fwd):
        return False, 0.5 * u_fwd
    _z_pure_pass_1d(coded, r, alternative, exclude, kept_idx, seq_step_c, np.bool_(True), np.bool_(False), z_buf)
    rem = limit_fwd - u_fwd
    u_rev = _prescreen_upper_bound(
        evidence, columns, partial, kept_idx, coded, r, alternative, z_buf, rem
    )
    if not (u_rev <= rem):
        return False, 0.5 * (u_fwd + u_rev)
    u_avg = 0.5 * (u_fwd + u_rev)
    return (u_avg <= margin_thr), u_avg


def _z_seq_prescreen_kernel(
    evidence, columns, partial, kept_idx, seq_step_c, coded, r, alternative, exclude, margin_thr
):
    """Run ``_z_seq_prescreen_impl`` with a zero-copy read-only view on ``evidence``."""
    return _z_seq_prescreen_impl(
        ro_view(evidence), columns, partial, kept_idx, seq_step_c, coded, r, alternative, exclude, margin_thr
    )


_bind_wrapper(_z_seq_prescreen_kernel, _z_seq_prescreen_impl)


# ---------------------------------------------------------------- Python drivers & 4-way canonicalization


def _copy_roles(mat, alternative):
    """Resolve equal call patterns without treating the number of an unknown allele as evidence.

    A private unknown has no other occurrence, so two copies differing only in private labels
    can be exchanged. A shared unknown names a relationship to another row. In that case use
    the sharing mask, the partner's calls and its panel role as orientation-specific tie keys.
    Only compare all partners for rows colliding on called content and missingness.
    """
    equal = {}
    for i, row in enumerate(mat):
        equal.setdefault(np.maximum(row, -1).astype(np.int8).tobytes(), []).append(i)
    groups = []
    ambiguous = []
    for group in equal.values():
        if len(group) > 1:
            if all(np.array_equal(mat[i], mat[group[0]]) for i in group[1:]):
                groups.append(group)
            else:
                ambiguous.extend(group)
    if not ambiguous:
        return groups, None

    def digest(row):
        return hashlib.blake2b(row.tobytes(), digest_size=32).digest()

    # Keep O(K²) digests instead of an O(K² L) set of partner masks.
    partners = []
    for side, panel in enumerate((mat,) if alternative is None else (mat, alternative)):
        for i, row in enumerate(panel):
            norm = np.maximum(row, -1).astype(np.int8)
            flip = np.where(norm < 0, -1, 1 - norm).astype(np.int8)
            calls = tuple(digest(x) for x in (norm, norm[::-1], flip, flip[::-1]))
            partners.append((side, i, row, calls))
    roles = [((),) * 4] * len(mat)
    same = {}
    for i in ambiguous:
        row = mat[i]
        unknown = row < 0
        private = unknown.copy()
        links = [[] for _ in range(4)]
        for side, j, partner, calls in partners:
            if side == 0 and i == j:
                continue
            shared = unknown & (row == partner)
            if np.any(shared):
                private[shared] = False
                masks = digest(shared), digest(shared[::-1])
                for frame, items in enumerate(links):
                    items.append((side, calls[frame], masks[frame % 2]))
        roles[i] = tuple(tuple(sorted(items)) for items in links)
        name = row.copy()
        name[private] = -1  # coded_leaf uses -2-owner for shared and private IDs.
        same.setdefault(name.tobytes(), []).append(i)
    groups.extend(group for group in same.values() if len(group) > 1)
    return groups, roles


def _canonical_coded_orders(mat: np.ndarray, roles=None) -> tuple[np.ndarray, ...]:
    """Canonical orders under global complementation, chromosome reversal and row permutation.

    For each row ``r``, forms the Klein 4-group orbit of ``(norm, cls_size)`` under allele complement (``0 <-> 1``,
    all negatives collapsed to ``-1``) and chromosome reversal, where ``cls_size[r, f]`` is the number of rows in
    ``mat`` sharing negative code ``mat[r, f]`` (0 on called sites). Sorting the 4-tuple orbit yields a strictly
    invariant primary key. Two different rows can have the same orbit. Break such ties using
    one orientation of the *entire panel*, keeping every distinct order at the minimum.
    """
    arr = _writable_contiguous(mat, np.int16)
    n_rows = arr.shape[0]
    if n_rows <= 1:
        return (np.arange(n_rows, dtype=np.int64),)
    cls_size, has_neg = _neg_class_sizes_kernel(arr)
    norm = np.where(arr < 0, -1, arr).astype(np.int8)
    flipped = np.where(norm >= 0, 1 - norm, -1).astype(np.int8)
    frames = []
    if has_neg:
        for r in range(n_rows):
            nf = norm[r].tobytes()
            nr = norm[r, ::-1].tobytes()
            ff = flipped[r].tobytes()
            fr = flipped[r, ::-1].tobytes()
            sf = cls_size[r].astype("<i2", copy=False).tobytes()
            sr = cls_size[r, ::-1].astype("<i2", copy=False).tobytes()
            frames.append(((nf, sf), (nr, sr), (ff, sf), (fr, sr)))
    else:
        for r in range(n_rows):
            nf = norm[r].tobytes()
            nr = norm[r, ::-1].tobytes()
            ff = flipped[r].tobytes()
            fr = flipped[r, ::-1].tobytes()
            frames.append((nf, nr, ff, fr))
    keys = [tuple(sorted(variants)) for variants in frames]
    ranked = sorted(range(n_rows), key=keys.__getitem__)
    if not any(keys[i] == keys[j] for i, j in zip(ranked, ranked[1:], strict=False)):
        return (np.asarray(ranked, np.int64),)
    best = None
    orders = []
    for orientation in range(4):
        content = [row[orientation] for row in frames]
        if roles is not None:
            content = [(entry, roles[i][orientation]) for i, entry in enumerate(content)]
        order = sorted(ranked, key=lambda i: (keys[i], content[i]))
        panel = tuple(content[i] for i in order)
        if best is None or panel < best:
            best = panel
            orders = [order]
        elif panel == best and order not in orders:
            orders.append(order)
    return tuple(np.asarray(order, np.int64) for order in orders)


def _canonical_coded_order(mat: np.ndarray) -> np.ndarray:
    """One representative order, e.g. for constructing a reference traceback."""
    return _canonical_coded_orders(mat)[0]


def _writable_contiguous(arr, dtype) -> np.ndarray:
    """C-contiguous writable array of ``dtype`` (zero-copy when already contiguous and writable)."""
    out = np.ascontiguousarray(arr, dtype=dtype)
    return out if out.flags.writeable else out.copy()


def _check_max_rows(n_rows: int, label: str = "rows") -> None:
    if n_rows > MAX_ROWS:
        raise ValueError(f"the founder gate's traceback holds at most {MAX_ROWS} rows (got {n_rows} {label})")


def _tuple_key_bytes(key: Any) -> int:
    if not isinstance(key, tuple):
        return 0
    total = 0
    for part in key:
        if isinstance(part, bytes):
            total += len(part)
    return total


def _panel_ev_size(key: Any, value: tuple[np.ndarray, np.ndarray]) -> int:
    return _tuple_key_bytes(key) + int(value[0].nbytes) + int(value[1].nbytes)


def _panel_pre_size(key: Any, value: tuple[float, dict[int, float]]) -> int:
    return _tuple_key_bytes(key) + 16 * len(value[1]) + 64


def _row_entry_size(key: Any, _value: Any) -> int:
    return _tuple_key_bytes(key) + 64


class _BoundedLRU(OrderedDict):
    """OrderedDict with LRU eviction bounded by entry count and approximate key/payload bytes."""

    def __init__(self, max_entries: int, max_bytes: int, size_fn: Callable[[Any, Any], int]):
        super().__init__()
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self._size_fn = size_fn
        self._sizes: dict[Any, int] = {}
        self.nbytes = 0

    def __setitem__(self, key: Any, value: Any) -> None:
        if key in self:
            self.nbytes -= self._sizes.pop(key, 0)
            super().move_to_end(key)
        sz = int(self._size_fn(key, value))
        if self.max_bytes > 0 and sz > self.max_bytes:
            if key in self:
                super().__delitem__(key)
            return
        super().__setitem__(key, value)
        self._sizes[key] = sz
        self.nbytes += sz
        while self and (len(self) > self.max_entries or (self.max_bytes > 0 and self.nbytes > self.max_bytes)):
            old_k, _ = super().popitem(last=False)
            self.nbytes -= self._sizes.pop(old_k, 0)

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        self.nbytes -= self._sizes.pop(key, 0)

    def pop(self, key: Any, *args: Any) -> Any:
        had = key in self
        value = super().pop(key, *args)
        if had:
            self.nbytes -= self._sizes.pop(key, 0)
        return value

    def popitem(self, last: bool = True):
        key, value = super().popitem(last=last)
        self.nbytes -= self._sizes.pop(key, 0)
        return key, value

    def touch(self, key: Any) -> Any:
        value = super().get(key)
        if value is not None:
            super().move_to_end(key)
        return value

    def clear(self) -> None:
        super().clear()
        self._sizes.clear()
        self.nbytes = 0


def mosaic_evidence_components(
    evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers, *, pi_cache=None
):
    """Use a single panel orientation, averaging residuals over exact orientation symmetries."""
    _check_max_rows(len(coded), "panel rows")
    _check_max_rows(len(alternative), "alternative rows")
    groups, roles = _copy_roles(coded, None if exclude else alternative)
    # Sharing with an explicit alternative can now determine the order of
    # otherwise tied rows. The panel-only traceback cache cannot encode it.
    if roles is not None:
        pi_cache = None
    cached = None if pi_cache is None else pi_cache.get("entry")
    if cached is not None and cached.get("coded_order") is not None:
        orders = (cached["coded_order"],)
    else:
        orders = _canonical_coded_orders(coded, roles)
    alt_orders = (None,) if exclude else _canonical_coded_orders(alternative, _copy_roles(alternative, coded)[1])
    # A diploid tie between identical copies can allocate all carriers to the first.
    # Evaluate the complete copy class even on a single-row query, then share its
    # evidence equally. A subset query must agree with a cached panel-wide pass.
    query = np.arange(len(coded), dtype=np.int64) if groups and len(tested) else tested
    # A cached traceback belongs to just one order. Distinct orders are rare
    # (e.g. an isolated complementary pair), at most four per panel, and run
    # sequentially so they share the usual per-call memory allowance.
    share = pi_cache if len(orders) == 1 else None
    results = [
        _mosaic_in_order(
            evidence, columns, kept, partial, hazards, coded, query, alternative,
            exclude, floor, workers, order, alt_order, pi_cache=share,
        )
        for order in orders for alt_order in alt_orders
    ]
    if len(results) == 1:
        g, sw = results[0]
    else:
        g = np.mean([pair[0] for pair in results], axis=0)
        sw = np.mean([pair[1] for pair in results], axis=0)
    if query is not tested:
        for group in groups:
            g[group] = np.mean(g[group])
            sw[group] = np.mean(sw[group])
        return g[tested], sw[tested]
    return g, sw


def _mosaic_in_order(
    evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers,
    coded_order, alt_order, *, pi_cache=None,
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
    _check_max_rows(rows, "panel rows")
    _check_max_rows(alternatives, "alternative rows")
    ka = alternatives - 1 if excl else alternatives
    tests = int(tested_arr.shape[0])
    out_g = np.zeros(tests, np.float64)
    out_sw = np.zeros(tests, np.float64)
    if ka <= 0 or length == 0 or samples == 0 or tests == 0:
        if ka <= 0:
            out_g[:] = np.inf
        return out_g, out_sw

    cached_entry = None if pi_cache is None else pi_cache.get("entry")
    if rows > 1:
        inv_coded = np.empty(rows, dtype=np.int64)
        inv_coded[coded_order] = np.arange(rows, dtype=np.int64)
        coded_canon = _writable_contiguous(coded_arr[coded_order], np.int16)
        tested_canon = np.ascontiguousarray(inv_coded[tested_arr], dtype=np.int64)
        if excl:
            alt_canon = coded_canon
        else:
            alt_canon = _writable_contiguous(alt_arr[alt_order], np.int16)
    else:
        coded_canon = coded_arr.copy()
        tested_canon = tested_arr
        if excl:
            alt_canon = coded_canon
        else:
            alt_canon = _writable_contiguous(alt_arr[alt_order], np.int16)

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

    n_strips = (tests + strip_size - 1) // strip_size
    want_rle = (cached_entry is None) and (n_strips > 1 or pi_cache is not None)
    rle_batches: list = [] if want_rle else (list(cached_entry["batches"]) if cached_entry is not None else [])
    rle_bytes = 0
    rle_complete = want_rle
    has_rle_hit = cached_entry is not None

    chk_step = max(CHECKPOINT_STEP, math.isqrt(length))
    n_chk = max(1, (length + chk_step - 1) // chk_step)

    max_batch = max(SAMPLE_BATCH, _BATCH_BUF_BUDGET // max(1, length * 4))
    batch_cap = min(samples, max_batch, max(w_req, SAMPLE_BATCH))
    batch_cap = max(1, batch_cap)
    if has_rle_hit:
        batch_path = None
        batch_had_tie = None
        dummy_path_rev = None
    else:
        batch_path = np.empty((batch_cap, length), np.uint16)
        batch_had_tie = np.empty(batch_cap, np.bool_)
        dummy_path_rev = np.empty((1, 1), np.uint16)

    eff_workers = max(1, w_req)
    max_chunks = max(1, (length + 255) // 256)
    n_chunks = min(eff_workers, max_chunks)
    lat_alloc = max(1, int(total_lat_slots))

    for strip_idx, t0 in enumerate(range(0, tests, strip_size)):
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

        if has_rle_hit or (want_rle and strip_idx > 0 and rle_complete):
            for b_s0, b_bs, f_off, f_starts, f_states, rev_slot, r_off, r_starts, r_states in rle_batches:
                _accum_strip_rle_kernel(
                    evidence, cols_arr, kept_arr, partial_arr, coded_canon, first, second, head, nxt,
                    site_lat_start, site_lat_count, bool(has_alt_unk), f_off, f_starts, f_states, rev_slot,
                    r_off, r_starts, r_states, int(b_s0), int(b_bs), n_chunks, N_f, E_r, E_slot, E_lat,
                )
        else:
            for b_idx, s0 in enumerate(range(0, samples, batch_cap)):
                s1 = min(samples, s0 + batch_cap)
                bs = s1 - s0
                if want_rle and strip_idx > 0 and rle_batches[b_idx] is not None:
                    b_s0, b_bs, f_off, f_starts, f_states, rev_slot, r_off, r_starts, r_states = rle_batches[b_idx]
                    _accum_strip_rle_kernel(
                        evidence, cols_arr, kept_arr, partial_arr, coded_canon, first, second, head, nxt,
                        site_lat_start, site_lat_count, bool(has_alt_unk), f_off, f_starts, f_states, rev_slot,
                        r_off, r_starts, r_states, int(b_s0), int(b_bs), n_chunks, N_f, E_r, E_slot, E_lat,
                    )
                    continue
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
                if want_rle and strip_idx == 0:
                    if not rle_complete:
                        rle_batches.append(None)
                    else:
                        encoded, b_nbytes = _rle_encode_batch(
                            batch_path, bs, batch_path_rev, tie_slot, n_tied, max_bytes=_PI_RLE_BUDGET_BYTES - rle_bytes
                        )
                        if encoded is not None and rle_bytes + b_nbytes <= _PI_RLE_BUDGET_BYTES:
                            rle_batches.append((int(s0), int(bs), *encoded))
                            rle_bytes += b_nbytes
                        else:
                            rle_complete = False
                            if n_strips == 1:
                                # Single strip cannot reuse partial RLE on a later strip and cannot enter pi_cache.
                                rle_batches.clear()
                                rle_bytes = 0
                                want_rle = False
                            else:
                                rle_batches.append(None)
            if want_rle and strip_idx == 0 and rle_complete and pi_cache is not None:
                pi_cache["entry"] = dict(batches=tuple(rle_batches), nbytes=int(rle_bytes), coded_order=coded_order)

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


def _gate_cache_bytes(n_sites: int, k: int, samples: int | None) -> int:
    """Upper estimate (bytes) of ``FounderGate``'s bounded LRU caches (``_step_c_cache`` + 5 result dicts).

    With ``samples=None``, returns the full sample-independent LRU cap (each entry clamped by its worst-case
    raw-int64 key/payload size at ``blocks <= n_sites`` and by the cache's byte cap). When ``samples`` is given,
    entry counts of the 5 result dicts scale with ``min(MAX_ENTRIES, samples * k)`` (and 0 at ``samples == 0``)
    so tiny spans avoid a flat 192 MiB floor while realistic spans still reserve the full LRU caps.
    """
    if samples is not None and samples == 0:
        return 0
    step_c_ub = min(_STEP_C_CACHE_MAX_BYTES, _STEP_C_CACHE_MAX_ENTRIES * 8 * n_sites)
    # Keys hold up to (rows.tobytes(), alternative.tobytes()) where each int64 array has <= k * n_sites entries.
    key_ub = 16 * k * n_sites
    panel_ev_entry = key_ub + 16 * k
    panel_pre_entry = key_ub + 16 * k + 64
    row_entry = key_ub + 64
    if samples is None:
        panel_n = _PANEL_CACHE_MAX_ENTRIES
        row_n = _ROW_CACHE_MAX_ENTRIES
    else:
        budget_n = samples * k
        panel_n = min(_PANEL_CACHE_MAX_ENTRIES, budget_n)
        row_n = min(_ROW_CACHE_MAX_ENTRIES, budget_n)
    return int(
        step_c_ub
        + min(_PANEL_CACHE_MAX_BYTES, panel_n * panel_ev_entry)
        + min(_PANEL_CACHE_MAX_BYTES, panel_n * panel_pre_entry)
        + min(_ROW_EVIDENCE_MAX_BYTES, row_n * row_entry)
        + 2 * min(_ROW_UPPER_MAX_BYTES, row_n * row_entry)
    )


def working_bytes(sites: int, founders: int, threads: int, samples: int | None = None) -> int:
    """Monotonic upper bound (bytes) on one mosaic_evidence call over a span of ``sites`` sites for a panel of at most
    ``founders`` rows on ``threads`` worker threads: covers adaptive checkpointed diploid tracebacks, both 2-byte
    sample-batch buffers (``batch_path`` and ``batch_path_rev`` live simultaneously), the capped accumulation strip,
    checkpointed 1-D mosaic DP including ``seq_step_c`` (A14-B11, 21 * n_sites + checkpoint scratch per worker),
    retained span inputs, retained plus in-flight RLE ``pi+_s`` buffers (each capped at ``_PI_RLE_BUDGET_BYTES``),
    and ``FounderGate``'s hoisted ``_step_c_cache`` (<= 64 MiB) plus 5 bounded result-dict LRUs (<= 192 MiB total).

    When ``samples`` is given, the two RLE budgets and 5 result-dict LRU entry estimates are scaled by ``samples``
    so tiny spans do not reserve flat cache floors; leaving ``samples=None`` keeps the full sample-independent
    upper bound."""
    n_sites = max(1, int(sites))
    k = max(1, int(founders))
    w = max(1, int(threads))
    states = k * (k + 1) // 2
    chk_step = max(CHECKPOINT_STEP, math.isqrt(n_sites))
    n_chk = max(1, (n_sites + chk_step - 1) // chk_step)
    max_batch = max(SAMPLE_BATCH, _BATCH_BUF_BUDGET // (n_sites * 4))
    batch_cap = min(max(w, SAMPLE_BATCH), max_batch)
    active = min(w, batch_cap)
    # Per-worker diploid Viterbi scratch: ckpt (8*n_chk*states), int16 seg_back (2*(chk_step+1)*states),
    # active (4*L) + step_cost (8*L) + path (2*L) = 14*L, plus decode_sample_active small buffers.
    per_worker = 8 * n_chk * states + 4 * n_chk + (chk_step + 1) * (2 * states + k + 6) + 14 * n_sites
    vit_bytes = active * per_worker + 8 * n_sites  # +8 * n_sites for adj_step_cost
    batch_buf = 2 * batch_cap * n_sites * 2
    row_bytes_max = max(1, n_sites * (36 + 8 * k))
    # Monotonic upper bounds over all 1 <= k' <= k (strip(k') <= k' and bounded by _ACCUM_BUDGET_BYTES).
    accum_ub = min(k * row_bytes_max, max(row_bytes_max, _ACCUM_BUDGET_BYTES))
    strip_ub = max(1, min(k, _ACCUM_BUDGET_BYTES // max(1, n_sites * 28)))
    coded = 4 * k * n_sites
    # +12 * n_sites for site_lat_start (int64) and site_lat_count (int32) replacing alt_unk/coded_unk/u_map.
    span_buf = (30 + 2 * k) * n_sites
    # Per-worker 1-D DP: cov (4) + step_c (8) + seq_step_c (8, A14-B11) + z_buf (1) = 21 * n_sites,
    # plus checkpointed 1-layer DP scratch (chk_seq + chk_data + uint16 back_chunk).
    z_chk = (16 * n_chk + 2 * (chk_step + 1)) * k
    z_dp = min(w, strip_ub) * (21 * n_sites + z_chk)
    # Retained _pi_cache plus in-flight strip-0 rle_batches before LRU eviction (each capped at _PI_RLE_BUDGET_BYTES).
    if samples is None:
        s_clamped: int | None = None
        rle_ub = 2 * _PI_RLE_BUDGET_BYTES
    else:
        s_clamped = max(0, int(samples))
        if s_clamped == 0:
            rle_ub = 0
        else:
            one_entry_ub = 12 * s_clamped * n_sites + 40 * s_clamped
            cache_rle = min(_PI_RLE_BUDGET_BYTES, _PI_CACHE_MAX_ENTRIES * one_entry_ub)
            inflight_rle = min(_PI_RLE_BUDGET_BYTES, one_entry_ub + 6 * s_clamped * n_sites)
            rle_ub = cache_rle + inflight_rle
    cache_ub = _gate_cache_bytes(n_sites, k, s_clamped)
    return int(max(vit_bytes, z_dp) + batch_buf + accum_ub + coded + span_buf + rle_ub + cache_ub)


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
        if self.columns is not None:
            if self.columns.ndim != 1:
                raise ValueError(f"columns must be 1-D; got shape {self.columns.shape}")
            total_sites = sum(int(p.sites) for p in self.panels)
            if len(self.columns) < total_sites:
                raise ValueError(
                    f"columns length ({len(self.columns)}) must be at least span sites ({total_sites})"
                )
        self.reset_rate = float(reset_rate)
        self.map_probability_floor = float(map_probability_floor)
        self.leaves = None if leaves is None else tuple(np.ascontiguousarray(leaf, dtype=np.int16) for leaf in leaves)
        if self.leaves is not None and len(self.leaves) != len(self.panels):
            raise ValueError(
                f"leaves length ({len(self.leaves)}) must match panels length ({len(self.panels)})"
            )
        self._lock = threading.RLock()
        self._full_span_data: tuple | None = None
        self._full_kept_idx: np.ndarray | None = None
        self._full_leaf_neg: np.ndarray | None = None
        self._step_c_cache = _BoundedLRU(
            _STEP_C_CACHE_MAX_ENTRIES, _STEP_C_CACHE_MAX_BYTES, lambda _k, v: int(v.nbytes)
        )
        self._panel_evidence = _BoundedLRU(_PANEL_CACHE_MAX_ENTRIES, _PANEL_CACHE_MAX_BYTES, _panel_ev_size)
        self._row_evidence = _BoundedLRU(_ROW_CACHE_MAX_ENTRIES, _ROW_EVIDENCE_MAX_BYTES, _row_entry_size)
        # Separate lossless pre-screen upper-bound caches: never pollute exact numeric caches.
        # _panel_prescreen stores complete all-row scans: panel_key -> (checked_margin_thr, {fi: u_bound}).
        # _pruned_upper mirrors entries from complete scans; _row_pruned_upper isolates single-row admits()
        # hits so opportunistic partial hits never leak into bound_skips or cached_self_evidence.
        self._pruned_upper = _BoundedLRU(_ROW_CACHE_MAX_ENTRIES, _ROW_UPPER_MAX_BYTES, _row_entry_size)
        self._row_pruned_upper = _BoundedLRU(_ROW_CACHE_MAX_ENTRIES, _ROW_UPPER_MAX_BYTES, _row_entry_size)
        self._panel_prescreen = _BoundedLRU(_PANEL_CACHE_MAX_ENTRIES, _PANEL_CACHE_MAX_BYTES, _panel_pre_size)
        # Bounded LRU cache of RLE-encoded canonical pi+_s paths per X+ panel (reused across strips & alternatives).
        self._pi_cache: OrderedDict[tuple, dict] = OrderedDict()
        self._pi_cache_bytes: int = 0

    # ---------------------------------------------------------------- the decisions (the rule)

    def _prescreen_margin(self, threshold: float) -> float:
        return threshold - _PRESCREEN_REL_MARGIN * (1.0 + abs(threshold))

    def _hoisted_seq_step_c(self, blocks: int, ka_eff: int) -> tuple[np.ndarray, np.ndarray]:
        total_blocks = len(self.panels)
        b = int(blocks)
        if b < 0 or b > total_blocks:
            raise ValueError(f"blocks ({b}) out of range [0, {total_blocks}]")
        ka_key = int(ka_eff)
        with self._lock:
            _, _, _, full_hazards, full_offsets, _ = self._ensure_full_span()
            full_kept_idx = self._full_kept_idx
            assert full_kept_idx is not None
            full_step_c = self._step_c_cache.touch(ka_key)
            if full_step_c is None:
                full_step_c = _precompute_step_c_kernel(
                    full_kept_idx, full_hazards, float(self.map_probability_floor), ka_key
                )
                self._step_c_cache[ka_key] = full_step_c
            if b == total_blocks:
                return full_kept_idx, full_step_c
            n_sites = int(full_offsets[b])
            k_end = int(np.searchsorted(full_kept_idx, n_sites, side="left"))
            return full_kept_idx[:k_end], full_step_c[:k_end]

    def _prescreen_row(
        self, rows_arr: np.ndarray, founder: int, alt_arr: np.ndarray | None, threshold: float
    ) -> tuple[bool, float]:
        """Exact lossless O(K L + S |D|) pre-screen for one candidate row against ``alt_arr`` (or other rows)."""
        _check_max_rows(int(rows_arr.shape[0]), "panel rows")
        if alt_arr is not None:
            _check_max_rows(int(alt_arr.shape[0]), "alternative rows")
        margin_thr = self._prescreen_margin(threshold)
        if not (margin_thr >= 0.0):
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
        _check_max_rows(int(rows_arr.shape[0]), "panel rows")
        fi = int(founder)
        r_bytes = rows_arr.tobytes()
        is_self = alternative is None or len(alternative) == 0

        if is_self:
            panel_key = (rows_arr.shape, r_bytes)
            row_key = (rows_arr.shape, r_bytes, fi, None)
            with self._lock:
                panel_found = self._panel_evidence.touch(panel_key)
                if panel_found is not None:
                    return float(panel_found[0][fi]) > thr
                row_found = self._row_evidence.touch(row_key)
                if row_found is not None:
                    return float(row_found[0]) > thr
                for u_cache in (self._row_pruned_upper, self._pruned_upper):
                    cached_u = u_cache.touch(row_key)
                    if cached_u is not None and cached_u <= margin_thr:
                        return False
            pruned, u_bound = self._prescreen_row(rows_arr, fi, None, thr)
            if pruned:
                with self._lock:
                    prev = self._row_pruned_upper.get(row_key)
                    if prev is None or u_bound < prev:
                        self._row_pruned_upper[row_key] = u_bound
                return False
            # With RLE pi+_s caching, strip_size < K no longer re-runs diploid Viterbi; keep batching for non-birth queries.
            if decision == "join_birth":
                return self._single_self_evidence_pair(rows_arr, fi)[0] > thr
            return self.carrier_evidence(rows_arr, fi, None) > thr

        alt_arr = np.ascontiguousarray(np.asarray(alternative, dtype=np.int64))
        _check_max_rows(int(alt_arr.shape[0]), "alternative rows")
        key = (rows_arr.shape, r_bytes, fi, alt_arr.shape, alt_arr.tobytes())
        with self._lock:
            row_found = self._row_evidence.touch(key)
            if row_found is not None:
                return float(row_found[0]) > thr
            for u_cache in (self._row_pruned_upper, self._pruned_upper):
                cached_u = u_cache.touch(key)
                if cached_u is not None and cached_u <= margin_thr:
                    return False
        pruned, u_bound = self._prescreen_row(rows_arr, fi, alt_arr, thr)
        if pruned:
            with self._lock:
                prev = self._row_pruned_upper.get(key)
                if prev is None or u_bound < prev:
                    self._row_pruned_upper[key] = u_bound
            return False
        return self.carrier_evidence(rows_arr, fi, alt_arr) > thr

    def _prescreen_panel(self, rows_arr: np.ndarray, margin_thr: float) -> dict[int, float]:
        """Complete, 4-way canonical, order-independent lossless z_seq prescreen of every row in ``rows_arr``."""
        k1 = int(rows_arr.shape[0])
        _check_max_rows(k1, "panel rows")
        if k1 < 2 or not (margin_thr >= 0.0):
            return {}
        r_bytes = rows_arr.tobytes()
        panel_key = (rows_arr.shape, r_bytes)
        blocks = int(rows_arr.shape[1])
        with self._lock:
            cached = self._panel_prescreen.touch(panel_key)
            if cached is not None and cached[0] >= margin_thr:
                return {fi: u for fi, u in sorted(cached[1].items()) if u <= margin_thr}
            prev_map = {} if cached is None else cached[1]
            columns, _, partial, _, offsets, leaves = self.span(blocks)
            kept_idx, seq_step_c = self._hoisted_seq_step_c(blocks, k1 - 1)
            coded = self.coded(rows_arr, offsets, leaves)
            coded_order = _canonical_coded_order(coded)
            coded_canon = _writable_contiguous(coded[coded_order], np.int16)
            merged: dict[int, float] = dict(prev_map)
            for ci in range(k1):
                fi = int(coded_order[ci])
                if fi in merged:
                    continue
                pruned, u_bound = _z_seq_prescreen_kernel(
                    self.evidence,
                    columns,
                    partial,
                    kept_idx,
                    seq_step_c,
                    coded_canon,
                    ci,
                    coded_canon,
                    True,
                    float(margin_thr),
                )
                if pruned:
                    u_val = float(u_bound)
                    merged[fi] = u_val
                    row_key = (rows_arr.shape, r_bytes, fi, None)
                    prev_u = self._pruned_upper.get(row_key)
                    if prev_u is None or u_val < prev_u:
                        self._pruned_upper[row_key] = u_val
            ordered_map = {fi: merged[fi] for fi in sorted(merged)}
            if math.isfinite(margin_thr):
                self._panel_prescreen[panel_key] = (float(margin_thr), ordered_map)
            return dict(ordered_map)

    def prescreen_panel(self, rows, threshold) -> dict[int, float]:
        """Return ``{fi: U_seq}`` for every row of ``rows`` pruned by the lossless z_seq prescreen at ``threshold``.

        Scans all rows in 4-way canonical order without exiting early on the first pruned row so callers can
        pass the round's own prescreen result explicitly instead of relying on opportunistic shared-cache hits."""
        if threshold is None:
            return {}
        rows_arr = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        _check_max_rows(int(rows_arr.shape[0]), "panel rows")
        margin_thr = self._prescreen_margin(float(threshold))
        return self._prescreen_panel(rows_arr, margin_thr)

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
        _check_max_rows(k1, "panel rows")
        panel_key = (rows_arr.shape, rows_arr.tobytes())
        with self._lock:
            panel_found = self._panel_evidence.touch(panel_key)
            if panel_found is not None:
                return all(float(value) > thr for value in panel_found[0])
        if k1 >= 2 and margin_thr >= 0.0 and self._prescreen_panel(rows_arr, margin_thr):
            return False
        return all(float(value) > thr for value in self.panel_evidence(rows_arr))

    def cached_self_evidence(self, rows, threshold=None, *, separate: bool = False):
        """Read-only lookup of cached self-gate evidence for ``rows`` (zero Viterbi or prescreen calls).

        Never mixes exact ``G_free`` (from complete ``_panel_evidence``) with loose ``U_seq`` upper bounds
        (from complete ``_panel_prescreen`` scans) in the same dict, and ignores partial single-row
        ``_row_evidence`` / ``_pruned_upper`` / ``_row_pruned_upper`` entries.

        When ``separate=False`` (default), returns ``(g_free, rejected)`` where ``g_free`` is a copy of the
        cached ``(K,)`` ``G_free`` vector (or ``None``), and ``rejected`` holds exact ``G_free <= threshold``
        when ``g_free is not None`` or exclusively ``U_seq <= threshold - margin`` upper bounds when
        ``g_free is None``. When ``separate=True``, returns ``(g_free, exact_rejected, upper_rejected)``.
        """
        rows_arr = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        k1 = int(rows_arr.shape[0])
        r_bytes = rows_arr.tobytes()
        panel_key = (rows_arr.shape, r_bytes)
        thr = None if threshold is None else float(threshold)
        margin_thr = None if thr is None else self._prescreen_margin(thr)
        g_arr: np.ndarray | None = None
        exact_rejected: dict[int, float] = {}
        upper_rejected: dict[int, float] = {}
        with self._lock:
            panel_found = self._panel_evidence.get(panel_key)
            if panel_found is not None:
                g_arr = np.array(panel_found[0], dtype=np.float64, copy=True)
                if thr is not None:
                    for fi in range(k1):
                        val = float(g_arr[fi])
                        if val <= thr:
                            exact_rejected[fi] = val
            if margin_thr is not None:
                prescreen_found = self._panel_prescreen.get(panel_key)
                if prescreen_found is not None and prescreen_found[0] >= margin_thr:
                    for fi, u_val in prescreen_found[1].items():
                        if u_val <= margin_thr:
                            upper_rejected[int(fi)] = float(u_val)
        if separate:
            return g_arr, exact_rejected, upper_rejected
        return (g_arr, exact_rejected) if g_arr is not None else (None, upper_rejected)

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
                self._ensure_full_span()
                assert self._full_leaf_neg is not None
                leaf_neg = self._full_leaf_neg[:length]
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
                if self._row_evidence.touch(key) is None:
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
            panel_found = self._panel_evidence.touch(panel_key)
            if panel_found is not None:
                return float(panel_found[0][founder]), float(panel_found[1][founder])
            found = self._row_evidence.touch(row_key)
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
            found = self._row_evidence.touch(key)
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
            found = self._panel_evidence.touch(key)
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
        _check_max_rows(int(rows.shape[0]), "panel rows")
        if not exclude:
            _check_max_rows(int(np.asarray(alternative).shape[0]), "alternative rows")
        rows_c = np.ascontiguousarray(rows, dtype=np.int64)
        pi_key = (rows_c.shape, rows_c.tobytes())
        with self._lock:
            columns, kept, partial, hazards, offsets, leaves = self.span(int(rows_c.shape[1]))
            coded = self.coded(rows_c, offsets, leaves)
            coded_alternative = coded if exclude else self.coded(alternative, offsets, leaves)
            cached_pi = self._pi_cache.get(pi_key)
            if cached_pi is not None:
                self._pi_cache.move_to_end(pi_key)
            holder: dict = {"entry": cached_pi}
            result = mosaic_evidence_components(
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
                pi_cache=holder,
            )
            new_entry = holder.get("entry")
            if cached_pi is None and new_entry is not None:
                nb_ent = int(new_entry["nbytes"])
                if nb_ent <= _PI_RLE_BUDGET_BYTES:
                    self._pi_cache[pi_key] = new_entry
                    self._pi_cache.move_to_end(pi_key)
                    self._pi_cache_bytes += nb_ent
                    while self._pi_cache and (
                        len(self._pi_cache) > _PI_CACHE_MAX_ENTRIES
                        or self._pi_cache_bytes > _PI_RLE_BUDGET_BYTES
                    ):
                        _, evicted = self._pi_cache.popitem(last=False)
                        self._pi_cache_bytes -= int(evicted["nbytes"])
            return result

    # ---------------------------------------------------------------- span inputs

    def _ensure_full_span(self) -> tuple:
        """Materialize and cache the full-span objective arrays once (prefix calls slice zero-copy)."""
        with self._lock:
            if self._full_span_data is None:
                panels = self.panels
                if panels:
                    if self.columns is None:
                        columns = np.concatenate(
                            [
                                np.arange(int(p.site_start), int(p.site_start) + int(p.sites), dtype=np.int64)
                                for p in panels
                            ]
                        )
                    else:
                        columns = self.columns[: sum(int(p.sites) for p in panels)]
                    kept = np.concatenate(
                        [np.asarray(p.kept, np.bool_) & np.any(np.asarray(p.inference) >= 0, axis=0) for p in panels]
                    )
                    partial = kept & np.concatenate([np.any(np.asarray(p.inference) < 0, axis=0) for p in panels])
                    positions = np.concatenate([np.asarray(p.positions, np.int64) for p in panels])
                    hazards = map_hazards(positions, self.genetic_map, self.reset_rate, self.map_probability_floor)
                    offsets = np.asarray([0, *np.cumsum([int(p.sites) for p in panels])], np.int64)
                    leaves = [coded_leaf(p) for p in panels] if self.leaves is None else list(self.leaves)
                    kept_c = np.ascontiguousarray(kept)
                    leaf_neg = np.concatenate([np.sum(lf < 0, axis=0, dtype=np.int16) for lf in leaves])
                else:
                    columns = np.empty(0, dtype=np.int64)
                    kept_c = np.empty(0, dtype=np.bool_)
                    partial = np.empty(0, dtype=np.bool_)
                    hazards = np.empty(0, dtype=np.float64)
                    offsets = np.zeros(1, dtype=np.int64)
                    leaves = []
                    leaf_neg = np.empty(0, dtype=np.int16)
                self._full_span_data = (
                    np.ascontiguousarray(columns, dtype=np.int64),
                    kept_c,
                    np.ascontiguousarray(partial),
                    np.ascontiguousarray(hazards, dtype=np.float64),
                    offsets,
                    leaves,
                )
                self._full_kept_idx = np.ascontiguousarray(np.flatnonzero(kept_c), dtype=np.int32)
                self._full_leaf_neg = np.ascontiguousarray(leaf_neg, dtype=np.int16)
            return self._full_span_data

    def span(self, blocks: int):
        """The objective's arrays over the span's first ``blocks`` blocks, as founder refinement's ComponentWorkspace
        builds them: (evidence columns int64 (L,), kept bool (L,): kept sites with a called row, partial bool (L,):
        kept sites with an uncalled row, map hazards float64 (L,), block offsets int64 (B + 1,), coded leaves).

        Computed once for ``len(self.panels)`` and returned as zero-copy prefix slices ``[:offsets[blocks]]``."""
        total_blocks = len(self.panels)
        b = int(blocks)
        if b < 0 or b > total_blocks:
            raise ValueError(f"blocks ({b}) out of range [0, {total_blocks}]")
        with self._lock:
            full = self._ensure_full_span()
            if b == total_blocks:
                return full
            columns, kept, partial, hazards, offsets, leaves = full
            n_sites = int(offsets[b])
            return (
                columns[:n_sites],
                kept[:n_sites],
                partial[:n_sites],
                hazards[:n_sites],
                offsets[: b + 1],
                leaves[:b],
            )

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
