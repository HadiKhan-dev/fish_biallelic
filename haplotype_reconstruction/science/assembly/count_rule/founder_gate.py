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

1. A checkpointed diploid copying forward-backward calculation on X+ weights each
   carrier and partner by its posterior probability at the site. The sample batch
   accounts for diploid checkpoints, segment metadata, dense emission strips and
   the largest segment of the sparse shared-latent table.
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
3. Two tempered single-copy forward-backward calculations compare r with a
   mosaic of A. One uses data contrasts divided by the posterior carrier count
   plus _FB_N0. The other uses sequence compatibility including shared negative
   codes. Both pay copying costs from the genetic map. Report the lower residual
   G_free and blend the posterior switch costs smoothly around a tie.
4. The sequence pre-screen bounds G_free from above using posterior mismatch
   weights and positive carrier gains. It can reject an uncompetitive row
   without running diploid forward-backward.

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

from ...shared.emissions import CENTRED_FLOOR as _CENTRED_FLOOR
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
# Checkpoints and the largest concurrent block of per-sample accumulation buffers.
_BATCH_BUF_BUDGET = 160 << 20
_ACCUM_BUDGET_BYTES = 256 << 20
# Entry and byte caps for hoisted seq_step_c and raw-int64-key result LRU caches (AUDIT-02 B8).
_STEP_C_CACHE_MAX_ENTRIES = 8
_STEP_C_CACHE_MAX_BYTES = 64 << 20
_PANEL_CACHE_MAX_ENTRIES = 1024
_PANEL_CACHE_MAX_BYTES = 32 << 20
# Partitioned out of the second _PANEL_CACHE_MAX_BYTES pool alongside _panel_prescreen so all 6
# result caches stay within _gate_cache_bytes without enlarging the per-gate memory bound (F052).
_DELETION_FLOOR_MAX_BYTES = 1 << 20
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
# Smooth forward-backward FounderGate parameters (D06-01/02/03/05; verified on K=4..30 truth & rc2):
# - _FB_N0 = 1.0: soft prior carrier count in M_null = (E_null - E_r) / (N_f + _FB_N0) (eliminates N_f: 0 -> 1 jump).
# - _FB_1D_BETA = 8.0: tempered inverse temperature for 1-D copying FB (z_data & z_seq); C^inf smooth across ties
#   and switch flips while suppressing single-copy breakpoint leakage below 1e-6 * N_f even at N=100, 8x depth.
# - _FB_SW_TAU = 0.05 & _FB_SW_TIE_EPS = 0.15: smooth lexicographic (G, sw) blend across G_data == G_seq
#   so equal-residual ties select the lower-switch covered mosaic (preventing uncovered prefix leakage into sw1).
# - _FB_PRESCREEN_EPS_CUT = 1e-6: posterior mismatch-weight threshold below which sites bound in O(1) without reading GLs.
# - _GATE_BAND_MIN / _GATE_BAND_REL: continuous uncertainty half-width around C_K preserving ambiguity near threshold.
_FB_N0 = 1.0
_FB_1D_BETA = 8.0
_FB_SW_TAU = 0.05
_FB_SW_TIE_EPS = 0.15
_FB_PRESCREEN_EPS_CUT = 1e-6
_GATE_BAND_MIN = 1.0
_GATE_BAND_REL = 0.05


def _gate_uncertainty_band(threshold: float) -> float:
    """Continuous near-threshold uncertainty half-width (nats) for smooth ambiguity propagation (D06-01)."""
    thr = float(threshold)
    if not (math.isfinite(thr) and thr > 0.0):
        return 0.0
    return max(_GATE_BAND_MIN, _GATE_BAND_REL * thr)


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
    """Run one sample's checkpointed diploid forward-backward (outlined from _pi_plus_viterbi_impl)."""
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
    """Direction-parameterized checkpointed diploid forward-backward (A14-P03, A20-02, A20-10)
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


# ---------------------------------------------------------------- smooth forward-backward kernels (D06-02/03/05)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fg_exp_site_em(em, em_lin, part):
    """Shift-stabilised linear emissions ``exp(em[c] - max(em))`` over the active pair classes."""
    n_cls = 7 if part else 3
    e_max = em[0]
    for c in range(1, n_cls):
        if em[c] > e_max:
            e_max = em[c]
    for c in range(n_cls):
        em_lin[c] = math.exp(em[c] - e_max)
    if not part:
        for c in range(3, 7):
            em_lin[c] = 0.0


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fg_fb_init_alpha(coded, hf, f, em_lin, alpha):
    """Normalised ordered-pair forward distribution at a sample's first active site."""
    rows = hf.shape[0]
    all_called = True
    for a in range(rows):
        ha = coded[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    tot = 0.0
    z = 0
    for a in range(rows):
        ha = hf[a]
        for b in range(a, rows):
            code = ha + hf[b] if all_called else pair_code7(ha, hf[b])
            v = em_lin[code]
            alpha[z] = v
            tot += v if a == b else 2.0 * v
            z += 1
    if tot > 1e-300:
        inv = 1.0 / tot
        for idx in range(z):
            alpha[idx] *= inv
    else:
        inv_k2 = 1.0 / float(rows * rows)
        for idx in range(z):
            alpha[idx] = inv_k2


@kernel(overloads=(), cache=True, inline="always", nogil=True, error_model="numpy")
def _fg_fb_fwd_step(alpha, new, row_buf, coded, hf, f, em_lin, rho):
    """Exact O(K^2) symmetric Li-Stephens diploid forward transition + emission at site ``f``."""
    rows = row_buf.shape[0]
    for a in range(rows):
        row_buf[a] = 0.0
    z = 0
    for a in range(rows):
        row_buf[a] += alpha[z]
        z += 1
        acc_a = 0.0
        for b in range(a + 1, rows):
            v = alpha[z]
            acc_a += v
            row_buf[b] += v
            z += 1
        row_buf[a] += acc_a
    tot_a = 0.0
    for a in range(rows):
        tot_a += row_buf[a]
    stay = 1.0 - rho
    jump = rho / float(rows)
    stay2 = stay * stay
    sj = stay * jump
    jj_tot = (jump * jump) * tot_a
    all_called = True
    for a in range(rows):
        ha = coded[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    tot_diag = 0.0
    tot_off = 0.0
    z = 0
    if all_called:
        e_row0 = np.empty(rows, np.float64)
        e_row1 = np.empty(rows, np.float64)
        e0, e1, e2 = em_lin[0], em_lin[1], em_lin[2]
        for b in range(rows):
            if hf[b] == 0:
                e_row0[b] = e0
                e_row1[b] = e1
            else:
                e_row0[b] = e1
                e_row1[b] = e2
        for a in range(rows):
            ra = row_buf[a]
            eb = e_row0 if hf[a] == 0 else e_row1
            v0 = (stay2 * alpha[z] + sj * (ra + ra) + jj_tot) * eb[a]
            new[z] = v0
            tot_diag += v0
            z += 1
            for b in range(a + 1, rows):
                v = (stay2 * alpha[z] + sj * (ra + row_buf[b]) + jj_tot) * eb[b]
                new[z] = v
                tot_off += v
                z += 1
    else:
        for a in range(rows):
            ha = hf[a]
            ra = row_buf[a]
            v0 = (stay2 * alpha[z] + sj * (ra + ra) + jj_tot) * em_lin[pair_code7(ha, ha)]
            new[z] = v0
            tot_diag += v0
            z += 1
            for b in range(a + 1, rows):
                v = (stay2 * alpha[z] + sj * (ra + row_buf[b]) + jj_tot) * em_lin[pair_code7(ha, hf[b])]
                new[z] = v
                tot_off += v
                z += 1
    tot = tot_diag + 2.0 * tot_off
    if tot > 1e-300:
        inv = 1.0 / tot
        for idx in range(z):
            alpha[idx] = new[idx] * inv
    else:
        inv_k2 = 1.0 / float(rows * rows)
        for idx in range(z):
            alpha[idx] = inv_k2


@kernel(overloads=(), cache=True, inline="always", nogil=True, error_model="numpy")
def _fg_fb_bwd_step(beta, new, row_buf, coded, hf, f, em_lin, rho):
    """Exact O(K^2) symmetric Li-Stephens diploid emission + backward transition from site ``f``."""
    rows = row_buf.shape[0]
    all_called = True
    for a in range(rows):
        ha = coded[a, f]
        hf[a] = ha
        if ha < 0:
            all_called = False
    for a in range(rows):
        row_buf[a] = 0.0
    z = 0
    if all_called:
        e_row0 = np.empty(rows, np.float64)
        e_row1 = np.empty(rows, np.float64)
        e0, e1, e2 = em_lin[0], em_lin[1], em_lin[2]
        for b in range(rows):
            if hf[b] == 0:
                e_row0[b] = e0
                e_row1[b] = e1
            else:
                e_row0[b] = e1
                e_row1[b] = e2
        for a in range(rows):
            eb = e_row0 if hf[a] == 0 else e_row1
            v0 = beta[z] * eb[a]
            new[z] = v0
            acc_a = v0
            z += 1
            for b in range(a + 1, rows):
                v = beta[z] * eb[b]
                new[z] = v
                acc_a += v
                row_buf[b] += v
                z += 1
            row_buf[a] += acc_a
    else:
        for a in range(rows):
            ha = hf[a]
            v0 = beta[z] * em_lin[pair_code7(ha, ha)]
            new[z] = v0
            acc_a = v0
            z += 1
            for b in range(a + 1, rows):
                v = beta[z] * em_lin[pair_code7(ha, hf[b])]
                new[z] = v
                acc_a += v
                row_buf[b] += v
                z += 1
            row_buf[a] += acc_a
    tot_b = 0.0
    for a in range(rows):
        tot_b += row_buf[a]
    stay = 1.0 - rho
    jump = rho / float(rows)
    stay2 = stay * stay
    sj = stay * jump
    jj_tot = (jump * jump) * tot_b
    tot_diag = 0.0
    tot_off = 0.0
    z = 0
    for a in range(rows):
        ra = row_buf[a]
        v0 = stay2 * new[z] + sj * (ra + ra) + jj_tot
        beta[z] = v0
        tot_diag += v0
        z += 1
        for b in range(a + 1, rows):
            v = stay2 * new[z] + sj * (ra + row_buf[b]) + jj_tot
            beta[z] = v
            tot_off += v
            z += 1
    tot = tot_diag + 2.0 * tot_off
    if tot > 1e-300:
        inv = 1.0 / tot
        for idx in range(z):
            beta[idx] *= inv
    else:
        inv_k2 = 1.0 / float(rows * rows)
        for idx in range(z):
            beta[idx] = inv_k2


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fg_collect_active_rho(evidence, s, columns, kept, hazards, floor, active, step_rho):
    """Collect informative kept sites of sample ``s`` and exact inter-active transition probabilities ``rho``."""
    sites = kept.shape[0]
    count = np.int64(0)
    mass = 0.0
    for f in range(sites):
        if count > 0:
            mass += hazards[f]
        if not kept[f]:
            continue
        col = columns[f]
        ok, _, _, _ = _centred_likelihoods(evidence[s, col, 0], evidence[s, col, 1], evidence[s, col, 2])
        if not ok:
            continue
        active[count] = np.int32(f)
        if count == 0:
            step_rho[0] = 0.0
        else:
            rho = -math.expm1(-mass) if mass > 0.0 else 0.0
            if rho < floor:
                rho = floor
            if rho > 1.0:
                rho = 1.0
            step_rho[count] = rho
        mass = 0.0
        count += 1
    return count


@kernel(
    overloads="f32[3]:ro, i64[1], b[1]*2, f64[1], i16[2], i64[1], i64*2, i64[1], i32[1], b, f64, i64, f64[2]*2, f64[3], f64[2], i64",
    cache=True,
    parallel=True,
    nogil=True,
    error_model="numpy",
)
def _fb_diploid_accum_impl(
    evidence,
    columns,
    kept,
    partial,
    hazards,
    coded,
    tested,
    t0,
    ts,
    site_lat_start,
    site_lat_count,
    has_alt_unk,
    floor,
    batch_cap,
    N_f,
    E_r,
    E_slot,
    E_lat,
    step,
):
    """Exact checkpointed diploid Li-Stephens forward-backward posterior accumulation for strip ``t0..t0+ts-1`` (D06-02).

    Replaces hard MAP diploid Viterbi ``pi+_s`` + ``had_tie`` with exact posterior diplotype responsibilities
    ``gamma_s(q, f)``: O(S L K^2) time, O(bs * sqrt(L) * K^2) transient memory, strictly ascending-sample
    reduction (thread-count invariant) and automatically 4-way symmetric.

    ``step``: sites per checkpoint segment (<= 0: max(CHECKPOINT_STEP, isqrt(L)); _fb_checkpoint_step widens it
    while the wider segment fits the memory the gate already accounts for). The first sweep keeps the forward
    state at each segment start and stops at the start of the last segment, whose forward states only the
    backward sweep reads (it rebuilds every segment from its checkpoint). Each rebuilt state repeats the first
    sweep's arithmetic operation for operation, and the reduction over samples is per site, so the statistics do
    not depend on ``step``, bit for bit; one segment over the whole span needs no first forward sweep at all.
    """
    samples = evidence.shape[0]
    rows, length = coded.shape
    if samples == 0 or length == 0 or rows == 0 or ts <= 0:
        return

    head = np.full(rows, -1, np.int64)
    nxt = np.full(ts, -1, np.int64)
    for ti in range(ts):
        r = int(tested[t0 + ti])
        nxt[ti] = head[r]
        head[r] = ti

    pairs = rows * (rows + 1) // 2
    chk_step = CHECKPOINT_STEP
    root = int(math.sqrt(float(length)))
    if root > chk_step:
        chk_step = root
    if step > 0:
        chk_step = step
    n_segs = (length + chk_step - 1) // chk_step
    bs_max = batch_cap if batch_cap < samples else samples
    if bs_max < 1:
        bs_max = 1
    inv_k2 = 1.0 / float(rows * rows)

    for s0 in range(0, samples, bs_max):
        bs = samples - s0 if samples - s0 < bs_max else bs_max
        ckpt = np.empty((bs, n_segs, pairs), np.float64)
        seg_a_lo = np.zeros((bs, n_segs), np.int32)
        seg_a_hi = np.zeros((bs, n_segs), np.int32)
        seg_first_rho = np.zeros((bs, n_segs), np.float64)
        beta_all = np.empty((bs, pairs), np.float64)

        if n_segs > 1:
            for bi in numba.prange(bs):
                s = np.int64(s0 + bi)
                active = np.empty(length, np.int32)
                step_rho = np.empty(length, np.float64)
                count = _fg_collect_active_rho(evidence, s, columns, kept, hazards, floor, active, step_rho)
                pos = 0
                for seg in range(n_segs):
                    seg_end = (seg + 1) * chk_step
                    if seg_end > length:
                        seg_end = length
                    seg_a_lo[bi, seg] = pos
                    if pos < count and int(active[pos]) < seg_end:
                        seg_first_rho[bi, seg] = step_rho[pos]
                    else:
                        seg_first_rho[bi, seg] = 0.0
                    while pos < count and int(active[pos]) < seg_end:
                        pos += 1
                    seg_a_hi[bi, seg] = pos

                if count > 0:
                    alpha = np.empty(pairs, np.float64)
                    new = np.empty(pairs, np.float64)
                    row_buf = np.empty(rows, np.float64)
                    hf = np.empty(rows, np.int16)
                    em = np.zeros(7, np.float64)
                    em_lin = np.zeros(7, np.float64)
                    started = False
                    for seg in range(n_segs):
                        lo = int(seg_a_lo[bi, seg])
                        hi = int(seg_a_hi[bi, seg])
                        if started:
                            for z in range(pairs):
                                ckpt[bi, seg, z] = alpha[z]
                        else:
                            for z in range(pairs):
                                ckpt[bi, seg, z] = 0.0
                        if seg == n_segs - 1:
                            # Nothing reads the forward state past the last checkpoint: the backward sweep rebuilds
                            # the last segment from it, like every other segment.
                            break
                        for p_idx in range(lo, hi):
                            f = np.int64(active[p_idx])
                            col = columns[f]
                            _site_emissions(
                                np.float64(evidence[s, col, 0]),
                                np.float64(evidence[s, col, 1]),
                                np.float64(evidence[s, col, 2]),
                                partial[f],
                                em,
                            )
                            _fg_exp_site_em(em, em_lin, partial[f])
                            if not started:
                                _fg_fb_init_alpha(coded, hf, f, em_lin, alpha)
                                started = True
                            else:
                                _fg_fb_fwd_step(alpha, new, row_buf, coded, hf, f, em_lin, step_rho[p_idx])
                    for z in range(pairs):
                        beta_all[bi, z] = inv_k2
        else:
            for bi in numba.prange(bs):
                for z in range(pairs):
                    beta_all[bi, z] = inv_k2

        buf_N = np.zeros((bs, ts, chk_step), np.float64)
        buf_Er = np.zeros((bs, ts, chk_step), np.float64)
        buf_E0 = np.zeros((bs, ts, chk_step), np.float64)
        buf_E1 = np.zeros((bs, ts, chk_step), np.float64)
        buf_E2 = np.zeros((bs, ts, chk_step), np.float64) if has_alt_unk else np.zeros((1, 1, 1), np.float64)
        sparse_tested = ts * 2 < rows

        for seg in range(n_segs - 1, -1, -1):
            seg_start = seg * chk_step
            seg_end = seg_start + chk_step
            if seg_end > length:
                seg_end = length
            seg_len = seg_end - seg_start
            lat_lo = int(site_lat_start[seg_start])
            lat_hi = int(site_lat_start[seg_end - 1]) + int(site_lat_count[seg_end - 1])
            seg_lat = lat_hi - lat_lo
            buf_Elat = (
                np.zeros((bs, ts, seg_lat), np.float64)
                if (has_alt_unk and seg_lat > 0)
                else np.zeros((1, 1, 1), np.float64)
            )

            for bi in numba.prange(bs):
                for ti in range(ts):
                    for off in range(seg_len):
                        buf_N[bi, ti, off] = 0.0
                        buf_Er[bi, ti, off] = 0.0
                        buf_E0[bi, ti, off] = 0.0
                        buf_E1[bi, ti, off] = 0.0
                        if has_alt_unk:
                            buf_E2[bi, ti, off] = 0.0
                s = np.int64(s0 + bi)
                if n_segs == 1:
                    lo = 0
                    seg_f = np.empty(seg_len, np.int32)
                    seg_rho = np.empty(seg_len, np.float64)
                    seg_cnt = int(_fg_collect_active_rho(evidence, s, columns, kept, hazards, floor, seg_f, seg_rho))
                    if seg_cnt <= 0:
                        continue
                else:
                    lo = int(seg_a_lo[bi, seg])
                    hi = int(seg_a_hi[bi, seg])
                    if lo >= hi:
                        continue
                    seg_cnt = hi - lo
                    seg_f = np.empty(seg_cnt, np.int32)
                    seg_rho = np.empty(seg_cnt, np.float64)
                    mass = 0.0
                    k_pos = 0
                    for f in range(seg_start, seg_end):
                        if k_pos > 0:
                            mass += hazards[f]
                        if not kept[f]:
                            continue
                        col = columns[f]
                        ok, _, _, _ = _centred_likelihoods(evidence[s, col, 0], evidence[s, col, 1], evidence[s, col, 2])
                        if not ok:
                            continue
                        seg_f[k_pos] = np.int32(f)
                        if k_pos == 0:
                            seg_rho[0] = seg_first_rho[bi, seg]
                        else:
                            rho = -math.expm1(-mass) if mass > 0.0 else 0.0
                            if rho < floor:
                                rho = floor
                            if rho > 1.0:
                                rho = 1.0
                            seg_rho[k_pos] = rho
                        mass = 0.0
                        k_pos += 1

                seg_alpha = np.empty((seg_cnt, pairs), np.float64)
                seg_em = np.empty((seg_cnt, 7), np.float64)
                seg_em_lin = np.empty((seg_cnt, 7), np.float64)
                alpha = np.empty(pairs, np.float64)
                new = np.empty(pairs, np.float64)
                row_buf = np.empty(rows, np.float64)
                hf = np.empty(rows, np.int16)
                if lo > 0:
                    for z in range(pairs):
                        alpha[z] = ckpt[bi, seg, z]
                for p_i in range(seg_cnt):
                    f = np.int64(seg_f[p_i])
                    col = columns[f]
                    em_p = seg_em[p_i]
                    em_lin_p = seg_em_lin[p_i]
                    _site_emissions(
                        np.float64(evidence[s, col, 0]),
                        np.float64(evidence[s, col, 1]),
                        np.float64(evidence[s, col, 2]),
                        partial[f],
                        em_p,
                    )
                    if not partial[f]:
                        em_p[3] = 0.0
                        em_p[4] = 0.0
                        em_p[5] = 0.0
                        em_p[6] = 0.0
                    _fg_exp_site_em(em_p, em_lin_p, partial[f])
                    if lo == 0 and p_i == 0:
                        _fg_fb_init_alpha(coded, hf, f, em_lin_p, alpha)
                    else:
                        _fg_fb_fwd_step(alpha, new, row_buf, coded, hf, f, em_lin_p, seg_rho[p_i])
                    for z in range(pairs):
                        seg_alpha[p_i, z] = alpha[z]

                beta = beta_all[bi]
                for p_i in range(seg_cnt - 1, -1, -1):
                    f = np.int64(seg_f[p_i])
                    off = f - seg_start
                    em = seg_em[p_i]
                    part_f = partial[f]
                    alt_unk_here = has_alt_unk and part_f
                    tot_diag = 0.0
                    tot_off = 0.0
                    z = 0
                    for a in range(rows):
                        pv0 = seg_alpha[p_i, z] * beta[z]
                        new[z] = pv0
                        tot_diag += pv0
                        z += 1
                        for b in range(a + 1, rows):
                            pv = 2.0 * seg_alpha[p_i, z] * beta[z]
                            new[z] = pv
                            tot_off += pv
                            z += 1
                    tot_p = tot_diag + tot_off
                    if tot_p > 1e-300:
                        inv_p = 1.0 / tot_p
                        cnt_lat = site_lat_count[f]
                        lat_base = int(site_lat_start[f]) - lat_lo
                        if sparse_tested:
                            for ti in range(ts):
                                r_idx = int(tested[t0 + ti])
                                ra = coded[r_idx, f]
                                for p_row in range(rows):
                                    lo_i = r_idx if r_idx <= p_row else p_row
                                    hi_i = p_row if r_idx <= p_row else r_idx
                                    z_rp = lo_i * rows - (lo_i * (lo_i - 1)) // 2 + (hi_i - lo_i)
                                    g_w = new[z_rp] * inv_p
                                    if g_w == 0.0:
                                        continue
                                    dbl = r_idx == p_row
                                    pa = coded[p_row, f]
                                    er = em[pair_code7(ra, pa)]
                                    if ra == 0 or ra == 1:
                                        opp = 1 - ra
                                        ea_opp = em[2 if opp == 1 else 0] if dbl else em[pair_code7(opp, pa)]
                                        if (not dbl) and pa == ra:
                                            s0_v, s1_v = er, ea_opp
                                        else:
                                            s0_v, s1_v = ea_opp, ea_opp
                                    else:
                                        s0_v = em[0] if dbl else em[pair_code7(0, pa)]
                                        s1_v = em[2] if dbl else em[pair_code7(1, pa)]
                                    buf_N[bi, ti, off] += g_w
                                    buf_Er[bi, ti, off] += g_w * er
                                    buf_E0[bi, ti, off] += g_w * s0_v
                                    buf_E1[bi, ti, off] += g_w * s1_v
                                    if alt_unk_here:
                                        if dbl:
                                            buf_E2[bi, ti, off] += g_w * em[6]
                                        elif pa >= 0:
                                            buf_E2[bi, ti, off] += g_w * em[3 + pa]
                                        else:
                                            buf_E2[bi, ti, off] += g_w * em[5]
                                            if cnt_lat > 0:
                                                idx_lat = -2 - pa
                                                if 0 <= idx_lat < cnt_lat:
                                                    buf_Elat[bi, ti, lat_base + idx_lat] += g_w * (em[6] - em[5])
                        else:
                            z = 0
                            for a in range(rows):
                                ha = head[a]
                                ra = coded[a, f]
                                for b in range(a, rows):
                                    g_w = new[z] * inv_p
                                    z += 1
                                    if g_w == 0.0:
                                        continue
                                    hb = head[b] if b != a else -1
                                    if ha < 0 and hb < 0:
                                        continue
                                    dbl = a == b
                                    if ha >= 0:
                                        pa = coded[b, f]
                                        er = em[pair_code7(ra, pa)]
                                        if ra == 0 or ra == 1:
                                            opp = 1 - ra
                                            ea_opp = em[2 if opp == 1 else 0] if dbl else em[pair_code7(opp, pa)]
                                            if (not dbl) and pa == ra:
                                                s0_v, s1_v = er, ea_opp
                                            else:
                                                s0_v, s1_v = ea_opp, ea_opp
                                        else:
                                            s0_v = em[0] if dbl else em[pair_code7(0, pa)]
                                            s1_v = em[2] if dbl else em[pair_code7(1, pa)]
                                        en_u = 0.0
                                        delta_lat = 0.0
                                        lat_slot = -1
                                        if alt_unk_here:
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
                                            buf_N[bi, ti, off] += g_w
                                            buf_Er[bi, ti, off] += g_w * er
                                            buf_E0[bi, ti, off] += g_w * s0_v
                                            buf_E1[bi, ti, off] += g_w * s1_v
                                            if alt_unk_here:
                                                buf_E2[bi, ti, off] += g_w * en_u
                                                if lat_slot >= 0:
                                                    buf_Elat[bi, ti, lat_slot] += g_w * delta_lat
                                            ti = nxt[ti]
                                    if hb >= 0:
                                        rb = coded[b, f]
                                        pb = ra
                                        er = em[pair_code7(rb, pb)]
                                        if rb == 0 or rb == 1:
                                            opp = 1 - rb
                                            ea_opp = em[pair_code7(opp, pb)]
                                            if pb == rb:
                                                s0_v, s1_v = er, ea_opp
                                            else:
                                                s0_v, s1_v = ea_opp, ea_opp
                                        else:
                                            s0_v = em[pair_code7(0, pb)]
                                            s1_v = em[pair_code7(1, pb)]
                                        en_u = 0.0
                                        delta_lat = 0.0
                                        lat_slot = -1
                                        if alt_unk_here:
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
                                            buf_N[bi, ti, off] += g_w
                                            buf_Er[bi, ti, off] += g_w * er
                                            buf_E0[bi, ti, off] += g_w * s0_v
                                            buf_E1[bi, ti, off] += g_w * s1_v
                                            if alt_unk_here:
                                                buf_E2[bi, ti, off] += g_w * en_u
                                                if lat_slot >= 0:
                                                    buf_Elat[bi, ti, lat_slot] += g_w * delta_lat
                                            ti = nxt[ti]
                    if lo + p_i > 0:
                        _fg_fb_bwd_step(beta, new, row_buf, coded, hf, f, seg_em_lin[p_i], seg_rho[p_i])

            # Deterministic ascending-sample reduction across bi = 0..bs-1
            for ti in numba.prange(ts):
                for off in range(seg_len):
                    f = seg_start + off
                    sn = 0.0
                    ser = 0.0
                    se0 = 0.0
                    se1 = 0.0
                    se2 = 0.0
                    for bi in range(bs):
                        sn += buf_N[bi, ti, off]
                        ser += buf_Er[bi, ti, off]
                        se0 += buf_E0[bi, ti, off]
                        se1 += buf_E1[bi, ti, off]
                        if has_alt_unk:
                            se2 += buf_E2[bi, ti, off]
                    N_f[ti, f] += sn
                    E_r[ti, f] += ser
                    E_slot[ti, 0, f] += se0
                    E_slot[ti, 1, f] += se1
                    if has_alt_unk:
                        E_slot[ti, 2, f] += se2
                if has_alt_unk and seg_lat > 0:
                    for ls in range(seg_lat):
                        sl = 0.0
                        for bi in range(bs):
                            sl += buf_Elat[bi, ti, ls]
                        E_lat[ti, lat_lo + ls] += sl


def _fb_diploid_accum_kernel(
    evidence, columns, kept, partial, hazards, coded, tested, t0, ts,
    site_lat_start, site_lat_count, has_alt_unk, floor, batch_cap, N_f, E_r, E_slot, E_lat, step=0,
):
    """Run ``_fb_diploid_accum_impl`` with a zero-copy read-only view on ``evidence`` (``step``: sites per
    checkpoint segment; 0: max(CHECKPOINT_STEP, isqrt(L)))."""
    _fb_diploid_accum_impl(
        ro_view(evidence), columns, kept, partial, hazards, coded, tested, t0, ts,
        site_lat_start, site_lat_count, has_alt_unk, floor, batch_cap, N_f, E_r, E_slot, E_lat, int(step),
    )


_bind_wrapper(_fb_diploid_accum_kernel, _fb_diploid_accum_impl)


@kernel(overloads="i16[2], i64[1], i64, f64[2]*2, f64[3]", cache=True, parallel=True, nogil=True)
def _fb_finalize_site_max_kernel(coded, tested, t0, N_f, E_r, E_slot):
    """In-place Group A site_max finalisation for continuous posterior carrier counts ``N_f``."""
    ts, length = N_f.shape
    for ti in numba.prange(ts):
        r = tested[t0 + ti]
        for f in range(length):
            if N_f[ti, f] > 0.0:
                ra = coded[r, f]
                if ra == 0 or ra == 1:
                    s0 = E_slot[ti, 0, f]
                    s1 = E_slot[ti, 1, f]
                    best_opp = s0 if s0 >= s1 else s1
                    if ra == 0:
                        E_slot[ti, 0, f] = E_r[ti, f]
                        E_slot[ti, 1, f] = best_opp
                    else:
                        E_slot[ti, 0, f] = best_opp
                        E_slot[ti, 1, f] = E_r[ti, f]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fb_1d_one_row(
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
    kept_step_c,
    n0,
    beta_inv_t,
    mode_seq,
):
    """Exact checkpointed tempered 1-D copying forward-backward for one tested row (D06-03/05).

    Strictly chromosome-mirror symmetric (stores boundary ``ckpt_prev`` for exact switch probability),
    uses regularized denominator ``N_f + n0`` in data mode (eliminating ``N_f: 0 -> 1`` jump), and
    computes smooth interior-of-covered-span posterior switch cost ``sw1``.
    """
    n_seq = kept_idx.shape[0]
    alts = alternative.shape[0]
    ka = (alts - 1) if exclude else alts
    if n_seq == 0 or ka <= 0:
        return 0.0, 0.0

    cum_left = np.empty(n_seq, np.float64)
    tot_n = 0.0
    for i in range(n_seq):
        tot_n += N_f[ti, kept_idx[i]]
        cum_left[i] = tot_n
    if tot_n <= 0.0:
        return 0.0, 0.0

    chk = CHECKPOINT_STEP
    rt = int(math.sqrt(float(n_seq)))
    if rt > chk:
        chk = rt
    n_chk = (n_seq + chk - 1) // chk
    ckpt = np.empty((n_chk, alts), np.float64)
    ckpt_prev = np.empty((n_chk, alts), np.float64)
    alpha = np.empty(alts, np.float64)
    new = np.empty(alts, np.float64)
    em_lin = np.empty(alts, np.float64)
    inv_ka = 1.0 / float(ka)

    for idx in range(n_seq):
        f = int(kept_idx[idx])
        nf = N_f[ti, f]
        er = E_r[ti, f]
        ra = coded[r, f]
        inv_den = 1.0 / (nf + n0)
        emax = -np.inf
        for x in range(alts):
            if exclude and x == r:
                em_lin[x] = -np.inf
                continue
            xa = alternative[x, f]
            if mode_seq:
                ll = _seq_emission(ra, xa)
            else:
                ll = (
                    (_e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, xa) - er) * inv_den
                    if nf > 0.0
                    else 0.0
                )
            ll *= beta_inv_t
            em_lin[x] = ll
            if ll > emax:
                emax = ll
        for x in range(alts):
            em_lin[x] = 0.0 if (exclude and x == r) else math.exp(em_lin[x] - emax)

        if idx == 0:
            tot = 0.0
            for x in range(alts):
                alpha[x] = em_lin[x]
                tot += em_lin[x]
            if tot > 1e-300:
                inv_t = 1.0 / tot
                for x in range(alts):
                    alpha[x] *= inv_t
            else:
                for x in range(alts):
                    alpha[x] = 0.0 if (exclude and x == r) else inv_ka
            for x in range(alts):
                ckpt[0, x] = alpha[x]
                ckpt_prev[0, x] = 0.0
        else:
            if idx % chk == 0:
                ci = idx // chk
                for x in range(alts):
                    ckpt_prev[ci, x] = alpha[x]
            sc = beta_inv_t * kept_step_c[idx]
            q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
            stay = 1.0 - q
            tot = 0.0
            for x in range(alts):
                if exclude and x == r:
                    new[x] = 0.0
                    continue
                v = (stay * alpha[x] + q) * em_lin[x]
                new[x] = v
                tot += v
            if tot > 1e-300:
                inv_t = 1.0 / tot
                for x in range(alts):
                    alpha[x] = new[x] * inv_t
            else:
                for x in range(alts):
                    alpha[x] = 0.0 if (exclude and x == r) else inv_ka
            if idx % chk == 0:
                ci = idx // chk
                for x in range(alts):
                    ckpt[ci, x] = alpha[x]

    beta = np.empty(alts, np.float64)
    for x in range(alts):
        beta[x] = 0.0 if (exclude and x == r) else inv_ka
    seg_alpha = np.empty((chk, alts), np.float64)
    total_g = 0.0
    total_sw = 0.0

    for c_idx in range(n_chk - 1, -1, -1):
        seg_start = c_idx * chk
        seg_end = seg_start + chk
        if seg_end > n_seq:
            seg_end = n_seq
        seg_len = seg_end - seg_start
        for x in range(alts):
            v = ckpt[c_idx, x]
            alpha[x] = v
            seg_alpha[0, x] = v
        for p_i in range(1, seg_len):
            idx = seg_start + p_i
            f = int(kept_idx[idx])
            nf = N_f[ti, f]
            er = E_r[ti, f]
            ra = coded[r, f]
            inv_den = 1.0 / (nf + n0)
            emax = -np.inf
            for x in range(alts):
                if exclude and x == r:
                    em_lin[x] = -np.inf
                    continue
                xa = alternative[x, f]
                if mode_seq:
                    ll = _seq_emission(ra, xa)
                else:
                    ll = (
                        (_e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, xa) - er) * inv_den
                        if nf > 0.0
                        else 0.0
                    )
                ll *= beta_inv_t
                em_lin[x] = ll
                if ll > emax:
                    emax = ll
            for x in range(alts):
                em_lin[x] = 0.0 if (exclude and x == r) else math.exp(em_lin[x] - emax)
            sc = beta_inv_t * kept_step_c[idx]
            q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
            stay = 1.0 - q
            tot = 0.0
            for x in range(alts):
                if exclude and x == r:
                    new[x] = 0.0
                    continue
                v = (stay * alpha[x] + q) * em_lin[x]
                new[x] = v
                tot += v
            if tot > 1e-300:
                inv_t = 1.0 / tot
                for x in range(alts):
                    alpha[x] = new[x] * inv_t
            else:
                for x in range(alts):
                    alpha[x] = 0.0 if (exclude and x == r) else inv_ka
            for x in range(alts):
                seg_alpha[p_i, x] = alpha[x]

        for p_i in range(seg_len - 1, -1, -1):
            idx = seg_start + p_i
            f = int(kept_idx[idx])
            nf = N_f[ti, f]
            er = E_r[ti, f]
            ra = coded[r, f]
            tot_p = 0.0
            for x in range(alts):
                v = seg_alpha[p_i, x] * beta[x]
                new[x] = v
                tot_p += v
            if tot_p > 1e-300 and nf > 0.0:
                inv_p = 1.0 / tot_p
                for x in range(alts):
                    if exclude and x == r:
                        continue
                    eta = new[x] * inv_p
                    if eta > 0.0:
                        en = _e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, alternative[x, f])
                        total_g += eta * (er - en)
            if idx > 0:
                inv_den = 1.0 / (nf + n0)
                emax = -np.inf
                for x in range(alts):
                    if exclude and x == r:
                        em_lin[x] = -np.inf
                        continue
                    xa = alternative[x, f]
                    if mode_seq:
                        ll = _seq_emission(ra, xa)
                    else:
                        ll = (
                            (_e_null_entry(E_slot, E_lat, site_lat_start, site_lat_count, ti, f, xa) - er) * inv_den
                            if nf > 0.0
                            else 0.0
                        )
                    ll *= beta_inv_t
                    em_lin[x] = ll
                    if ll > emax:
                        emax = ll
                for x in range(alts):
                    em_lin[x] = 0.0 if (exclude and x == r) else math.exp(em_lin[x] - emax)
                sum_be = 0.0
                for x in range(alts):
                    v = beta[x] * em_lin[x]
                    new[x] = v
                    sum_be += v
                sc = beta_inv_t * kept_step_c[idx]
                q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
                stay = 1.0 - q
                ab_diag = 0.0
                if p_i > 0:
                    for x in range(alts):
                        ab_diag += seg_alpha[p_i - 1, x] * new[x]
                else:
                    for x in range(alts):
                        ab_diag += ckpt_prev[c_idx, x] * new[x]
                denom = stay * ab_diag + q * sum_be
                if denom > 1e-300 and q > 0.0:
                    p_sw = (q * (sum_be - ab_diag)) / denom
                    if p_sw > 0.0:
                        nl = cum_left[idx - 1]
                        nr = tot_n - nl
                        cov_w = (-math.expm1(-nl)) * (-math.expm1(-nr))
                        total_sw += cov_w * p_sw * kept_step_c[idx]
                tot_b = 0.0
                for x in range(alts):
                    if exclude and x == r:
                        beta[x] = 0.0
                        continue
                    v = stay * new[x] + q * sum_be
                    beta[x] = v
                    tot_b += v
                if tot_b > 1e-300:
                    inv_tb = 1.0 / tot_b
                    for x in range(alts):
                        beta[x] *= inv_tb
                else:
                    for x in range(alts):
                        beta[x] = 0.0 if (exclude and x == r) else inv_ka
    return total_g, total_sw


@kernel(
    overloads="f64[2], f64[3], f64[2], i64[1], i32[1], f64[2], i16[2]*2, i32[1], f64[1], i64[1], i64, b, f64*3, f64[1]*2",
    cache=True,
    parallel=True,
    nogil=True,
)
def _fb_1d_strip_kernel(
    E_r,
    E_slot,
    E_lat,
    site_lat_start,
    site_lat_count,
    N_f,
    coded,
    alternative,
    kept_idx,
    kept_step_c,
    tested,
    t0,
    exclude,
    n0,
    beta_inv_t,
    tau,
    out_g,
    out_sw,
):
    """Parallel strip evaluation of smooth tempered 1-D copying FB (``z_data`` & ``z_seq``; D06-03/05)."""
    ts = N_f.shape[0]
    alts = alternative.shape[0]
    ka = (alts - 1) if exclude else alts
    for ti in numba.prange(ts):
        r = int(tested[t0 + ti])
        if ka <= 0:
            out_g[t0 + ti] = np.inf
            out_sw[t0 + ti] = 0.0
            continue
        gd, swd = _fb_1d_one_row(
            E_r, E_slot, E_lat, site_lat_start, site_lat_count, N_f, coded, alternative,
            ti, r, exclude, kept_idx, kept_step_c, n0, beta_inv_t, False,
        )
        gs, sws = _fb_1d_one_row(
            E_r, E_slot, E_lat, site_lat_start, site_lat_count, N_f, coded, alternative,
            ti, r, exclude, kept_idx, kept_step_c, n0, beta_inv_t, True,
        )
        g_free = gd if gd <= gs else gs
        diff = ((gd - gs) + _FB_SW_TIE_EPS * (swd - sws)) / tau
        if diff > 40.0:
            w_seq = 1.0
        elif diff < -40.0:
            w_seq = 0.0
        else:
            w_seq = 1.0 / (1.0 + math.exp(-diff))
        out_g[t0 + ti] = g_free
        out_sw[t0 + ti] = (1.0 - w_seq) * swd + w_seq * sws


@kernel(
    overloads="f32[3]:ro, i64[1], b[1], i32[1], f64[1], i16[2], i64, i16[2], b, f64*4",
    cache=True,
    nogil=True,
)
def _fb_seq_prescreen_impl(
    evidence, columns, partial, kept_idx, kept_step_c, coded, r, alternative, exclude, beta_inv_t, ev_max, eps_cut, margin_thr
):
    """Exact lossless O(K L + S |D|) upper bound ``U_seq,FB >= G_seq >= G_free`` for tempered 1-D FB ``z_seq``."""
    if coded.shape[0] > MAX_ROWS or alternative.shape[0] > MAX_ROWS:
        raise ValueError("founder gate rows exceed MAX_ROWS")
    n_seq = kept_idx.shape[0]
    alts = alternative.shape[0]
    ka = (alts - 1) if exclude else alts
    samples = evidence.shape[0]
    if n_seq == 0 or samples == 0:
        return (0.0 <= margin_thr), 0.0
    if ka <= 0 or not (margin_thr >= 0.0):
        return False, np.inf

    chk = CHECKPOINT_STEP
    rt = int(math.sqrt(float(n_seq)))
    if rt > chk:
        chk = rt
    n_chk = (n_seq + chk - 1) // chk
    ckpt = np.empty((n_chk, alts), np.float64)
    alpha = np.empty(alts, np.float64)
    new = np.empty(alts, np.float64)
    em_lin = np.empty(alts, np.float64)
    inv_ka = 1.0 / float(ka)

    for idx in range(n_seq):
        f = int(kept_idx[idx])
        ra = coded[r, f]
        emax = -np.inf
        for x in range(alts):
            if exclude and x == r:
                em_lin[x] = -np.inf
                continue
            ll = beta_inv_t * _seq_emission(ra, alternative[x, f])
            em_lin[x] = ll
            if ll > emax:
                emax = ll
        for x in range(alts):
            em_lin[x] = 0.0 if (exclude and x == r) else math.exp(em_lin[x] - emax)
        if idx == 0:
            tot = 0.0
            for x in range(alts):
                alpha[x] = em_lin[x]
                tot += em_lin[x]
            if tot > 1e-300:
                inv_t = 1.0 / tot
                for x in range(alts):
                    alpha[x] *= inv_t
            else:
                for x in range(alts):
                    alpha[x] = 0.0 if (exclude and x == r) else inv_ka
            for x in range(alts):
                ckpt[0, x] = alpha[x]
        else:
            sc = beta_inv_t * kept_step_c[idx]
            q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
            stay = 1.0 - q
            tot = 0.0
            for x in range(alts):
                if exclude and x == r:
                    new[x] = 0.0
                    continue
                v = (stay * alpha[x] + q) * em_lin[x]
                new[x] = v
                tot += v
            if tot > 1e-300:
                inv_t = 1.0 / tot
                for x in range(alts):
                    alpha[x] = new[x] * inv_t
            else:
                for x in range(alts):
                    alpha[x] = 0.0 if (exclude and x == r) else inv_ka
            if idx % chk == 0:
                ci = idx // chk
                for x in range(alts):
                    ckpt[ci, x] = alpha[x]

    beta = np.empty(alts, np.float64)
    for x in range(alts):
        beta[x] = 0.0 if (exclude and x == r) else inv_ka
    seg_alpha = np.empty((chk, alts), np.float64)
    max_em_span = math.log(ev_max if ev_max > 1.0 else 1.0) - _CENTRED_FLOOR
    if max_em_span < 0.0:
        max_em_span = 0.0
    upper = 0.0
    em = np.empty(7, np.float64)

    for c_idx in range(n_chk - 1, -1, -1):
        seg_start = c_idx * chk
        seg_end = seg_start + chk
        if seg_end > n_seq:
            seg_end = n_seq
        seg_len = seg_end - seg_start
        for x in range(alts):
            v = ckpt[c_idx, x]
            alpha[x] = v
            seg_alpha[0, x] = v
        for p_i in range(1, seg_len):
            idx = seg_start + p_i
            f = int(kept_idx[idx])
            ra = coded[r, f]
            emax = -np.inf
            for x in range(alts):
                if exclude and x == r:
                    em_lin[x] = -np.inf
                    continue
                ll = beta_inv_t * _seq_emission(ra, alternative[x, f])
                em_lin[x] = ll
                if ll > emax:
                    emax = ll
            for x in range(alts):
                em_lin[x] = 0.0 if (exclude and x == r) else math.exp(em_lin[x] - emax)
            sc = beta_inv_t * kept_step_c[idx]
            q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
            stay = 1.0 - q
            tot = 0.0
            for x in range(alts):
                if exclude and x == r:
                    new[x] = 0.0
                    continue
                v = (stay * alpha[x] + q) * em_lin[x]
                new[x] = v
                tot += v
            if tot > 1e-300:
                inv_t = 1.0 / tot
                for x in range(alts):
                    alpha[x] = new[x] * inv_t
            else:
                for x in range(alts):
                    alpha[x] = 0.0 if (exclude and x == r) else inv_ka
            for x in range(alts):
                seg_alpha[p_i, x] = alpha[x]

        for p_i in range(seg_len - 1, -1, -1):
            idx = seg_start + p_i
            f = int(kept_idx[idx])
            ra = coded[r, f]
            tot_p = 0.0
            for x in range(alts):
                v = seg_alpha[p_i, x] * beta[x]
                new[x] = v
                tot_p += v
            if tot_p > 1e-300:
                inv_p = 1.0 / tot_p
                w_mis = 0.0
                w_opp = 0.0
                w_unk = 0.0
                for x in range(alts):
                    if exclude and x == r:
                        continue
                    xa = alternative[x, f]
                    if xa != ra:
                        eta = new[x] * inv_p
                        w_mis += eta
                        if xa >= 0:
                            w_opp += eta
                        else:
                            w_unk += eta
                if w_mis > eps_cut:
                    col = columns[f]
                    part_f = partial[f]
                    need_part = part_f or (ra < 0) or (w_unk > 0.0)
                    site_u = 0.0
                    for s in range(samples):
                        raw0 = evidence[s, col, 0]
                        raw1 = evidence[s, col, 1]
                        raw2 = evidence[s, col, 2]
                        p0 = np.float64(raw0)
                        p1 = np.float64(raw1)
                        p2 = np.float64(raw2)
                        if not (p0 + p1 + p2 > 0.0) or (raw0 == raw1 and raw1 == raw2):
                            continue
                        _site_emissions(p0, p1, p2, need_part, em)
                        if ra == 0 or ra == 1:
                            opp = 1 - ra
                            e_r_hom = em[2 if ra == 1 else 0]
                            e_o_hom = em[2 if opp == 1 else 0]
                            d_opp = 0.0
                            if w_opp > 0.0:
                                v1 = em[1] - e_o_hom
                                if v1 > d_opp:
                                    d_opp = v1
                                v2 = e_r_hom - e_o_hom
                                if v2 > d_opp:
                                    d_opp = v2
                                if need_part:
                                    v3 = em[3 + ra] - em[3 + opp]
                                    if v3 > d_opp:
                                        d_opp = v3
                            d_u = 0.0
                            if w_unk > 0.0:
                                for c_r in (0, 1, 2):
                                    for c_u in (3, 4, 6):
                                        if c_r == 0 and c_u == 4:
                                            continue
                                        if c_r == 2 and c_u == 3:
                                            continue
                                        dv = em[c_r] - em[c_u]
                                        if dv > d_u:
                                            d_u = dv
                                if need_part:
                                    v4 = em[3 + ra] - em[5]
                                    if v4 > d_u:
                                        d_u = v4
                                    v5 = em[3 + ra] - em[6]
                                    if v5 > d_u:
                                        d_u = v5
                            site_u += w_opp * d_opp + w_unk * d_u
                        else:
                            hi_r = em[3]
                            for c_r in (4, 5, 6):
                                if em[c_r] > hi_r:
                                    hi_r = em[c_r]
                            lo_x = em[0]
                            for c_x in range(1, 7):
                                if em[c_x] < lo_x:
                                    lo_x = em[c_x]
                            if hi_r > lo_x:
                                site_u += w_mis * (hi_r - lo_x)
                    upper += site_u
                elif w_mis > 0.0:
                    upper += w_mis * float(samples) * max_em_span
                if upper > margin_thr:
                    return False, upper
            if idx > 0:
                emax = -np.inf
                for x in range(alts):
                    if exclude and x == r:
                        em_lin[x] = -np.inf
                        continue
                    ll = beta_inv_t * _seq_emission(ra, alternative[x, f])
                    em_lin[x] = ll
                    if ll > emax:
                        emax = ll
                for x in range(alts):
                    em_lin[x] = 0.0 if (exclude and x == r) else math.exp(em_lin[x] - emax)
                sum_be = 0.0
                for x in range(alts):
                    v = beta[x] * em_lin[x]
                    new[x] = v
                    sum_be += v
                sc = beta_inv_t * kept_step_c[idx]
                q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
                stay = 1.0 - q
                tot_b = 0.0
                for x in range(alts):
                    if exclude and x == r:
                        beta[x] = 0.0
                        continue
                    v = stay * new[x] + q * sum_be
                    beta[x] = v
                    tot_b += v
                if tot_b > 1e-300:
                    inv_tb = 1.0 / tot_b
                    for x in range(alts):
                        beta[x] *= inv_tb
                else:
                    for x in range(alts):
                        beta[x] = 0.0 if (exclude and x == r) else inv_ka
    return (upper <= margin_thr), upper


def _fb_seq_prescreen_kernel(
    evidence, columns, partial, kept_idx, kept_step_c, coded, r, alternative, exclude,
    beta_inv_t, ev_max, eps_cut, margin_thr,
):
    """Run ``_fb_seq_prescreen_impl`` with a zero-copy read-only view on ``evidence``."""
    return _fb_seq_prescreen_impl(
        ro_view(evidence), columns, partial, kept_idx, kept_step_c, coded, r, alternative, exclude,
        beta_inv_t, ev_max, eps_cut, margin_thr,
    )


_bind_wrapper(_fb_seq_prescreen_kernel, _fb_seq_prescreen_impl)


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


def _raw_key_bytes(arr: np.ndarray) -> bytes:
    """Compact 32-byte digest for large panels, or raw bytes when already <= 32 bytes (F051)."""
    if arr.nbytes <= 32:
        return arr.tobytes()
    return hashlib.blake2b(memoryview(arr).cast("B"), digest_size=32).digest()


def _compact_gate_key(key: Any) -> Any:
    """Normalize any raw ``>32``-byte buffer inside a tuple cache key to its 32-byte BLAKE2b digest."""
    if not isinstance(key, tuple):
        return key
    changed = False
    parts = []
    for part in key:
        if isinstance(part, bytes) and len(part) > 32:
            parts.append(hashlib.blake2b(part, digest_size=32).digest())
            changed = True
        else:
            parts.append(part)
    return tuple(parts) if changed else key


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
    """OrderedDict with LRU eviction bounded by entry count and approximate key/payload bytes.

    Transparently compacts any ``>32``-byte raw bytes buffer inside tuple keys to a 32-byte
    BLAKE2b digest so large K x B panels do not exhaust byte caps after ~30 entries while
    staying compatible with callers/tests passing raw ``.tobytes()`` keys (F051).
    """

    def __init__(self, max_entries: int, max_bytes: int, size_fn: Callable[[Any, Any], int]):
        super().__init__()
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self._size_fn = size_fn
        self._sizes: dict[Any, int] = {}
        self.nbytes = 0

    def __contains__(self, key: object) -> bool:
        return super().__contains__(_compact_gate_key(key))

    def __getitem__(self, key: Any) -> Any:
        return super().__getitem__(_compact_gate_key(key))

    def get(self, key: Any, default: Any = None) -> Any:
        return super().get(_compact_gate_key(key), default)

    def __setitem__(self, key: Any, value: Any) -> None:
        ckey = _compact_gate_key(key)
        if super().__contains__(ckey):
            self.nbytes -= self._sizes.pop(ckey, 0)
            super().move_to_end(ckey)
        sz = int(self._size_fn(ckey, value))
        if self.max_bytes > 0 and sz > self.max_bytes:
            if super().__contains__(ckey):
                super().__delitem__(ckey)
            return
        super().__setitem__(ckey, value)
        self._sizes[ckey] = sz
        self.nbytes += sz
        while self and (len(self) > self.max_entries or (self.max_bytes > 0 and self.nbytes > self.max_bytes)):
            old_k, _ = super().popitem(last=False)
            self.nbytes -= self._sizes.pop(old_k, 0)

    def __delitem__(self, key: Any) -> None:
        ckey = _compact_gate_key(key)
        super().__delitem__(ckey)
        self.nbytes -= self._sizes.pop(ckey, 0)

    def pop(self, key: Any, *args: Any) -> Any:
        ckey = _compact_gate_key(key)
        had = super().__contains__(ckey)
        value = super().pop(ckey, *args)
        if had:
            self.nbytes -= self._sizes.pop(ckey, 0)
        return value

    def popitem(self, last: bool = True):
        key, value = super().popitem(last=last)
        self.nbytes -= self._sizes.pop(key, 0)
        return key, value

    def touch(self, key: Any) -> Any:
        ckey = _compact_gate_key(key)
        value = super().get(ckey)
        if value is not None:
            super().move_to_end(ckey)
        return value

    def clear(self) -> None:
        super().clear()
        self._sizes.clear()
        self.nbytes = 0


def mosaic_evidence_components(
    evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers, *, pi_cache=None
):
    """Run smooth diploid + 1-D forward-backward carrier evidence in one canonical order (F050).

    Unlike legacy hard MAP Viterbi, smooth forward-backward posteriors are strictly invariant to
    tied canonical row orders and copy-group permutations (verified to < 1e-13), so one canonical
    pass over ``tested`` alone is mathematically identical to averaging over all symmetry orders
    and expanding copy groups.
    """
    _check_max_rows(len(coded), "panel rows")
    _check_max_rows(len(alternative), "alternative rows")
    _, roles = _copy_roles(coded, None if exclude else alternative)
    cached = None if (pi_cache is None or roles is not None) else pi_cache.get("entry")
    if cached is not None and cached.get("coded_order") is not None:
        order = cached["coded_order"]
    else:
        order = _canonical_coded_orders(coded, roles)[0]
    alt_order = None if exclude else _canonical_coded_orders(alternative, _copy_roles(alternative, coded)[1])[0]
    return _mosaic_in_order(
        evidence,
        columns,
        kept,
        partial,
        hazards,
        coded,
        tested,
        alternative,
        exclude,
        floor,
        workers,
        order,
        alt_order,
        pi_cache=pi_cache if roles is None else None,
    )


def _accumulation_row_bytes(length: int, channels: int, latent: int) -> int:
    """Float64 N, Er, E_slot and E_lat, including the empty-table placeholder."""
    return 8 * (length * (channels + 2) + max(1, latent))


def _fb_sample_bytes(states: int, segments: int, step: int, tests: int, channels: int, latent: int) -> int:
    """Batch storage for one sample in the diploid forward-backward pass.

    Each segment has the forward checkpoint, two int32 offsets and a
    float64 transition. One backward vector survives across segments.
    The current segment has dense N, Er and E slots, plus one sparse entry
    per shared latent ID per tested row. Include the two scalar placeholders.
    """
    return 8 * (segments * (states + 2) + states + tests * (step * (channels + 2) + latent) + 2)


def _densest_latent(site_lat_start, total_lat_slots, step: int) -> int:
    """Most shared latent IDs in one checkpoint segment of ``step`` sites. Offsets for each segment plus the
    terminal offset also cover a short last segment. Latent IDs may concentrate entirely in one segment."""
    return int(np.diff(site_lat_start[::step], append=total_lat_slots).max()) if total_lat_slots else 0


def _fb_checkpoint_step(
    length: int, rows: int, samples: int, tests: int, channels: int, workers: int, site_lat_start, total_lat_slots,
) -> tuple[int, int]:
    """(sites per checkpoint segment, sample batch) of one diploid forward-backward strip.

    The reference segment is max(CHECKPOINT_STEP, isqrt(L)) sites: the forward recursion then runs twice, once to
    lay checkpoints and once per segment to rebuild its states for the backward sweep. A wider segment skips the
    first run over its share of the span (_fb_diploid_accum_impl), and one segment over the whole span skips it
    altogether, at the price of holding a longer run of forward states per worker and longer accumulation strips
    per sample. The segment is therefore widened only while those arrays fit in what ``working_bytes`` already
    reserves for this very call (its per-worker sweep scratch and its sample-batch buffers at the reference
    segment, which is sized for every row tested and one latent ID per row and site), and only if the sample
    batch, hence the grouping of the reduction over samples, stays the reference one. The statistics are then
    equal bit for bit and the peak stays inside the published bound.
    """
    states = rows * (rows + 1) // 2
    base = max(CHECKPOINT_STEP, math.isqrt(length))
    segments = max(1, (length + base - 1) // base)
    limit = max(1, min(samples, max(workers, SAMPLE_BATCH)))
    base_sample = _fb_sample_bytes(
        states, segments, base, tests, channels, _densest_latent(site_lat_start, total_lat_slots, base)
    )
    batch = max(1, min(limit, _BATCH_BUF_BUDGET // base_sample))
    if length <= base:
        return base, batch
    team = max(1, min(workers, batch))
    # working_bytes' terms for this span, panel, team and cohort (it is called with bounds of all four).
    # Per-site worker scratch holds seg_alpha (8*states), seg_f (4), seg_rho (8), seg_em (56), seg_em_lin (56).
    reserved_sample = _fb_sample_bytes(states, segments, base, rows, 3, rows * min(base, length))
    reserved = team * max(12 * length, (8 * states + 124) * base) + min(
        limit * reserved_sample, max(_BATCH_BUF_BUDGET, reserved_sample)
    )
    # Bytes that do not grow with the segment (at most the reference count of checkpoints, every latent slot of
    # the span in one segment), then bytes per site of segment: a worker's forward states, active sites,
    # transition probabilities, cached segment emissions (seg_em + seg_em_lin), and batch accumulation strips.
    fixed = batch * 8 * (segments * (states + 2) + states + tests * int(total_lat_slots) + 2)
    per_site = team * (8 * states + 124) + batch * tests * 8 * (channels + 2)
    step = min(length, (reserved - fixed) // per_site) if reserved > fixed else 0
    if step <= base:
        return base, batch
    wide_sample = _fb_sample_bytes(
        states, max(1, (length + step - 1) // step), step, tests, channels,
        _densest_latent(site_lat_start, total_lat_slots, step),
    )
    if max(1, min(limit, _BATCH_BUF_BUDGET // wide_sample)) != batch:
        return base, batch
    return int(step), batch


def _carrier_strips(
    evidence, cols_arr, kept_arr, partial_arr, haz_arr, coded_canon, tested_canon,
    site_lat_start, site_lat_count, total_lat_slots, has_alt_unk, flr, w_req,
):
    """Common posterior carrier statistics for the gate and its lower bound."""
    rows, length = coded_canon.shape
    samples, tests = len(evidence), len(tested_canon)
    n_channels = 3 if has_alt_unk else 2
    row_bytes = _accumulation_row_bytes(length, n_channels, int(total_lat_slots))
    strip_size = max(1, min(tests, _ACCUM_BUDGET_BYTES // row_bytes))
    lat_alloc = max(1, int(total_lat_slots))

    for t0 in range(0, tests, strip_size):
        t1 = min(tests, t0 + strip_size)
        ts = t1 - t0
        E_r = np.zeros((ts, length), np.float64)
        E_slot = np.zeros((ts, n_channels, length), np.float64)
        E_lat = np.zeros((ts, lat_alloc), np.float64)
        N_f = np.zeros((ts, length), np.float64)

        chk_step, batch_cap = _fb_checkpoint_step(
            length, rows, samples, ts, n_channels, w_req, site_lat_start, total_lat_slots
        )

        _fb_diploid_accum_kernel(
            evidence,
            cols_arr,
            kept_arr,
            partial_arr,
            haz_arr,
            coded_canon,
            tested_canon,
            int(t0),
            int(ts),
            site_lat_start,
            site_lat_count,
            bool(has_alt_unk),
            flr,
            int(batch_cap),
            N_f,
            E_r,
            E_slot,
            E_lat,
            int(chk_step),
        )
        _fb_finalize_site_max_kernel(coded_canon, tested_canon, int(t0), N_f, E_r, E_slot)
        yield t0, t1, N_f, E_r, E_slot, E_lat
        del N_f, E_r, E_slot, E_lat


@kernel(overloads=(), cache=True, nogil=True)
def _one_omission_floor(
    coded, row, i, idx, costs, start, stop, carriers, own, slots, latent, starts, sizes,
):
    """Least block loss conditional on the first and last copying state.

    With just this local row absent, the other K-1 rows occur once each
    in any smaller panel. Outside messages only mix the endpoint pairs.
    Propagate probabilities and conditional mean cumulative losses for
    every entry state. The rank-one reset costs O(K²) per retained site.
    """
    if stop == start:
        return 0.0
    n = len(coded) - 1
    prob = np.empty((n, n), np.float64)
    mean = np.empty_like(prob)
    loss = np.empty(n, np.float64)
    emission = np.empty(n, np.float64)
    floor = np.inf
    for sequence in (False, True):
        for pos in range(start, stop):
            f = idx[pos]
            nf = carriers[i, f]
            scale = 1.0 / (nf + _FB_N0)
            peak = -np.inf
            for j in range(n):
                xa = coded[j + int(j >= row), f]
                null = _e_null_entry(slots, latent, starts, sizes, i, f, xa)
                loss[j] = own[i, f] - null if nf > 0.0 else 0.0
                ll = _seq_emission(coded[row, f], xa) if sequence else -loss[j] * scale
                emission[j] = ll * _FB_1D_BETA
                peak = max(peak, emission[j])
            if pos == start:
                if pos + 1 == stop:
                    return loss.min()
                for entry in range(n):
                    for j in range(n):
                        prob[entry, j] = 1.0 if j == entry else 0.0
                        mean[entry, j] = loss[j]
                continue
            switch = math.exp(-_FB_1D_BETA * costs[pos])
            stay = 1.0 - switch
            for j in range(n):
                emission[j] = math.exp(emission[j] - peak)
                # If even the least likely endpoint could underflow, use
                # the sitewise bound alone for this omission.
                if not switch * emission[j] > 1e-280:
                    return -np.inf
            for entry in range(n):
                previous = 0.0
                for j in range(n):
                    previous += prob[entry, j] * mean[entry, j]
                total = 0.0
                for j in range(n):
                    same = stay * prob[entry, j]
                    mass = same + switch
                    mean[entry, j] = loss[j] + (same * mean[entry, j] + switch * previous) / mass
                    prob[entry, j] = mass * emission[j]
                    total += prob[entry, j]
                for j in range(n):
                    prob[entry, j] /= total
        floor = min(floor, mean.min())
    return floor


@kernel(
    overloads="i16[2], i64[1], i64, i64[1], b[1], i32[2], f64[2]*2, f64[3], f64[2], i64[1], i32[1]*2, f64[1], f64[2]",
    cache=True, parallel=True, nogil=True,
)
def _deletion_strip_bound(
    coded, tested, first, offsets, distinct, counts, carriers, own, slots, latent, starts, sizes, idx, costs, bonus,
):
    """Universal lower bound across *all* smaller mosaics, including relinkings.

    Each posterior contrast is a convex combination of own minus an
    alternative's score. Charge the worst contrast over all prepared
    alleles (and zero for a row retained intact). In every block where X
    uses K different local rows, Y must omit at least one. For that row
    add back the cost forced by removing it from the available alleles,
    summed over the entire block before minimising over the omitted row.
    Uncalled alternatives may use the most favourable shared latent or a
    fresh one. This relaxation only reduces the bound.
    """
    # Form one index per block in a single sweep of the sorted sites.
    ends = np.empty(len(distinct) + 1, np.int64)
    ends[0] = 0
    stop = 0
    for b in range(len(distinct)):
        while stop < len(idx) and idx[stop] < offsets[b + 1]:
            stop += 1
        ends[b + 1] = stop
    losses = np.empty(len(distinct), np.float64)
    for b in numba.prange(len(distinct)):
        start = ends[b]
        stop = ends[b + 1]
        baseline = 0.0
        for i in range(len(carriers)):
            row = tested[first + i]
            extra = 0.0
            base = 0.0
            for pos in range(start, stop):
                f = idx[pos]
                if carriers[i, f] <= 0.0:
                    continue
                allele = coded[row, f]
                owner = 2 if allele < 0 else allele
                best = -np.inf
                other = -np.inf
                for a in range(3):
                    n = counts[a, f]
                    if n == 0:
                        continue
                    val = slots[i, a, f]
                    if a == 2:
                        change = 0.0
                        for j in range(starts[f], starts[f] + sizes[f]):
                            change = max(change, latent[i, j])
                        val += change
                    best = max(best, val)
                    if n > 1 or a != owner:
                        other = max(other, val)
                low = min(0.0, own[i, f] - best)
                base += low
                if distinct[b]:
                    extra += own[i, f] - other - low
            baseline += base
            if not distinct[b]:
                continue
            # Two or more missing local rows cost at least the two
            # smallest extras, including ties, across all strips.
            if extra < bonus[0, b]:
                bonus[1, b] = bonus[0, b]
                bonus[0, b] = extra
            elif extra < bonus[1, b]:
                bonus[1, b] = extra
            # With exactly one missing row the entire alternative here
            # is determined up to an irrelevant permutation of states.
            if extra < bonus[2, b]:
                floor = _one_omission_floor(
                    coded, row, i, idx, costs, start, stop, carriers, own, slots, latent, starts, sizes,
                )
                bonus[2, b] = min(bonus[2, b], max(extra, floor - base))
        losses[b] = baseline
    total = 0.0
    for b in range(len(distinct)):
        total += losses[b]
    return total


def _mosaic_in_order(
    evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers,
    coded_order, alt_order, *, pi_cache=None,
):
    """(G_free, sw1) each float64 (T,): canonically orders rows under the 4-way invariant key
    (REF/ALT swap, permutation, mirror, negative-ID relabelling), remaps latent IDs canonically,
    and executes exact checkpointed diploid Li-Stephens forward-backward posterior accumulation
    (``_fb_diploid_accum_kernel`` -> ``_fb_finalize_site_max_kernel``) followed by tempered 1-D
    copying forward-backward (``_fb_1d_strip_kernel``; D06-02/03/05)."""
    del pi_cache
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

    for t0, t1, N_f, E_r, E_slot, E_lat in _carrier_strips(
        evidence, cols_arr, kept_arr, partial_arr, haz_arr, coded_canon, tested_canon,
        site_lat_start, site_lat_count, total_lat_slots, has_alt_unk, flr, w_req,
    ):
        _fb_1d_strip_kernel(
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
            tested_canon,
            int(t0),
            excl,
            float(_FB_N0),
            float(_FB_1D_BETA),
            float(_FB_SW_TAU),
            out_g,
            out_sw,
        )
        del N_f, E_r, E_slot, E_lat

    return out_g, out_sw


def mosaic_evidence(evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers):
    """float64 (T,): G_free = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]] for each tested row r = tested[t]."""
    return mosaic_evidence_components(
        evidence, columns, kept, partial, hazards, coded, tested, alternative, exclude, floor, workers
    )[0]


def _gate_cache_bytes(n_sites: int, k: int, samples: int | None) -> int:
    """Upper estimate (bytes) of ``FounderGate``'s bounded LRU caches (``_step_c_cache`` + 6 result dicts).

    ``_panel_prescreen`` and ``_deletion_floor`` partition the second ``_PANEL_CACHE_MAX_BYTES`` pool so all
    6 result dicts remain bounded within the same total byte cap.
    With ``samples=None``, returns the full sample-independent LRU cap (each entry clamped by its worst-case
    raw-int64 key/payload size at ``blocks <= n_sites`` and by the cache's byte cap). When ``samples`` is given,
    entry counts of the result dicts scale with ``min(MAX_ENTRIES, samples * k)`` (and 0 at ``samples == 0``)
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
    ``founders`` rows on ``threads`` worker threads: covers adaptive checkpointed diploid forward-backward scratch,
    sample-batch checkpoint buffers (capped at ``_BATCH_BUF_BUDGET``), the capped accumulation strip,
    checkpointed 1-D mosaic DP including cumulative coverage and both checkpoint tables,
    retained span inputs, and ``FounderGate``'s hoisted ``_step_c_cache`` (<= 64 MiB) plus 5 bounded result-dict
    LRUs (<= 192 MiB total).

    When ``samples`` is given, the 5 result-dict LRU entry estimates are scaled by ``samples`` so tiny spans do not
    reserve flat cache floors; leaving ``samples=None`` keeps the full sample-independent upper bound."""
    n_sites = max(1, int(sites))
    k = max(1, int(founders))
    w = max(1, int(threads))
    states = k * (k + 1) // 2
    chk_step = max(CHECKPOINT_STEP, math.isqrt(n_sites))
    # Monotone envelope of ceil(L / max(min_step, floor(sqrt(L)))).
    n_chk = min((n_sites + CHECKPOINT_STEP - 1) // CHECKPOINT_STEP, math.isqrt(n_sites) + 2)
    # Up to k distinct shared latent IDs at each site. A single sample
    # must still fit if it alone exceeds the batch budget.
    peak_sample = _fb_sample_bytes(states, n_chk, chk_step, k, 3, k * min(chk_step, n_sites))
    batch_limit = max(w, SAMPLE_BATCH)
    if samples is not None:
        batch_limit = min(batch_limit, max(1, int(samples)))
    batch_buf = min(batch_limit * peak_sample, max(_BATCH_BUF_BUDGET, peak_sample))
    # The forward and backward parallel loops have disjoint scratch lifetimes.
    # Forward has active sites and hazards. Backward reconstructs one segment (seg_alpha, seg_f, seg_rho, seg_em, seg_em_lin).
    vectors = 8 * (2 * states + k + 14) + 2 * k
    per_worker = max(12 * n_sites, (8 * states + 124) * chk_step) + vectors
    diploid_bytes = min(w, batch_limit) * per_worker + 8 * n_sites
    row_bytes_max = max(1, n_sites * (40 + 8 * k))
    # Monotonic upper bounds over all 1 <= k' <= k (strip(k') <= k' and bounded by _ACCUM_BUDGET_BYTES).
    accum_ub = min(k * row_bytes_max, max(row_bytes_max, _ACCUM_BUDGET_BYTES))
    strip_ub = max(1, min(k, _ACCUM_BUDGET_BYTES // max(1, n_sites * 32)))
    coded = 4 * k * n_sites
    # +12 * n_sites for site_lat_start (int64) and site_lat_count (int32) replacing alt_unk/coded_unk/u_map.
    # Deletion certificate: three int32 allele counts and three minima
    # and a distinctness flag per block, block offsets and losses.
    # Each worker propagates one pair of endpoint tables and two vectors.
    span_buf = (30 + 2 * k + 3 * 4 + 5 * 8 + 1) * n_sites + 8 + w * 8 * (2 * k * k + 2 * k)
    # Each 1-D worker holds cumulative coverage, two checkpoint tables,
    # one reconstructed segment and four single-copy vectors.
    z_chk = 8 * (2 * n_chk + chk_step + 4) * k
    z_dp = min(w, strip_ub) * (8 * n_sites + z_chk)
    s_clamped: int | None = None if samples is None else max(0, int(samples))
    cache_ub = _gate_cache_bytes(n_sites, k, s_clamped)
    return int(max(diploid_bytes, z_dp) + batch_buf + accum_ub + coded + span_buf + cache_ub)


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
        self._panel_prescreen = _BoundedLRU(
            _PANEL_CACHE_MAX_ENTRIES, _PANEL_CACHE_MAX_BYTES - _DELETION_FLOOR_MAX_BYTES, _panel_pre_size
        )
        self._ev_max: float | None = None
        # Bounded LRU of numerical deletion floors keyed by canonical calls + distinct mask (F052);
        # shares the second _PANEL_CACHE_MAX_BYTES pool with _panel_prescreen so _gate_cache_bytes remains exact.
        self._deletion_floor: _BoundedLRU | None = _BoundedLRU(
            _PANEL_CACHE_MAX_ENTRIES, _DELETION_FLOOR_MAX_BYTES, _row_entry_size
        )
        # Inflight deduplication events so Numba kernels execute outside self._lock (F051).
        self._inflight: dict[Any, threading.Event] = {}

    def _compute_cached(self, cache: _BoundedLRU, key: Any, compute: Callable[[], Any]) -> Any:
        """Look up ``key`` in ``cache`` under ``self._lock``; run ``compute()`` outside lock with inflight dedup."""
        ckey = _compact_gate_key(key)
        inflight_key = (id(cache), ckey)
        while True:
            with self._lock:
                found = cache.touch(ckey)
                if found is not None:
                    return found
                event = self._inflight.get(inflight_key)
                if event is None:
                    event = threading.Event()
                    self._inflight[inflight_key] = event
                    break
            event.wait()
        try:
            value = compute()
            with self._lock:
                existing = cache.touch(ckey)
                if existing is not None:
                    return existing
                cache[ckey] = value
                return value
        finally:
            with self._lock:
                self._inflight.pop(inflight_key, None)
            event.set()

    def _evidence_max(self) -> float:
        """Maximum over this gate's sites, shared by every prefix of its span.

        A join may borrow a chromosome-wide sample slice. Scanning that array for
        each gate would cost O(N L B) over B joins. The ordinary case is a single
        contiguous range. Basic slices keep gapped panels zero-copy too.
        """
        if self._ev_max is None:
            columns = self._ensure_full_span()[0]
            top = 1.0
            if self.evidence.size and len(columns):
                boundaries = np.flatnonzero(np.diff(columns) != 1) + 1
                for part in np.split(columns, boundaries):
                    span = self.evidence[:, int(part[0]) : int(part[-1]) + 1]
                    top = max(top, float(np.nanmax(span, initial=1.0)))
            self._ev_max = top
        return self._ev_max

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
        columns, _, partial, _, offsets, leaves = self.span(blocks)
        kept_idx, seq_step_c = self._hoisted_seq_step_c(blocks, ka_eff)
        coded = self.coded(rows_arr, offsets, leaves)
        coded_alt = coded if excl else self.coded(alt_arr, offsets, leaves)
        with self._lock:
            ev_max = self._evidence_max()
        pruned, u_bound = _fb_seq_prescreen_kernel(
            self.evidence,
            columns,
            partial,
            kept_idx,
            seq_step_c,
            coded,
            int(founder),
            coded_alt,
            bool(excl),
            float(_FB_1D_BETA),
            float(ev_max),
            float(_FB_PRESCREEN_EPS_CUT),
            float(margin_thr),
        )
        return bool(pruned), float(u_bound)

    def gate_outcome(
        self, rows, founder: int, decision: str, threshold, alternative=None
    ) -> tuple[bool, float, float]:
        """Return ``(admitted, margin, band)`` where ``margin = G_free - threshold`` (D06-01).

        Preserves the exact lossless ``O(K L + S |D|)`` prescreen fast-path whenever ``U_seq,FB``
        already proves ``G_free < threshold - band`` (clear rejection outside the uncertainty band).
        """
        if decision not in DECISIONS:
            raise ValueError(f"unknown count decision {decision!r}")
        if threshold is None:
            return True, math.inf, 0.0
        thr = float(threshold)
        band = _gate_uncertainty_band(thr)
        rows_arr = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        _check_max_rows(int(rows_arr.shape[0]), "panel rows")
        fi = int(founder)
        r_bytes = _raw_key_bytes(rows_arr)
        is_self = alternative is None or len(alternative) == 0
        clear_thr = thr - band
        clear_margin_thr = self._prescreen_margin(clear_thr) if clear_thr >= 0.0 else -1.0

        if is_self:
            panel_key = (rows_arr.shape, r_bytes)
            row_key = (rows_arr.shape, r_bytes, fi, None)
            with self._lock:
                panel_found = self._panel_evidence.touch(panel_key)
                if panel_found is not None:
                    g_val = float(panel_found[0][fi])
                    return g_val > thr, g_val - thr, band
                row_found = self._row_evidence.touch(row_key)
                if row_found is not None:
                    g_val = float(row_found[0])
                    return g_val > thr, g_val - thr, band
                if clear_margin_thr >= 0.0:
                    for u_cache in (self._row_pruned_upper, self._pruned_upper):
                        cached_u = u_cache.touch(row_key)
                        if cached_u is not None and cached_u <= clear_margin_thr:
                            return False, float(cached_u) - thr, band
            if clear_margin_thr >= 0.0:
                pruned, u_bound = self._prescreen_row(rows_arr, fi, None, clear_thr)
                if pruned:
                    with self._lock:
                        prev = self._row_pruned_upper.get(row_key)
                        if prev is None or u_bound < prev:
                            self._row_pruned_upper[row_key] = u_bound
                    return False, float(u_bound) - thr, band
            g_val = (
                self._single_self_evidence_pair(rows_arr, fi)[0]
                if decision == "join_birth"
                else self.carrier_evidence(rows_arr, fi, None)
            )
            return g_val > thr, g_val - thr, band

        alt_arr = np.ascontiguousarray(np.asarray(alternative, dtype=np.int64))
        _check_max_rows(int(alt_arr.shape[0]), "alternative rows")
        key = (rows_arr.shape, r_bytes, fi, alt_arr.shape, _raw_key_bytes(alt_arr))
        with self._lock:
            row_found = self._row_evidence.touch(key)
            if row_found is not None:
                g_val = float(row_found[0])
                return g_val > thr, g_val - thr, band
            if clear_margin_thr >= 0.0:
                for u_cache in (self._row_pruned_upper, self._pruned_upper):
                    cached_u = u_cache.touch(key)
                    if cached_u is not None and cached_u <= clear_margin_thr:
                        return False, float(cached_u) - thr, band
        if clear_margin_thr >= 0.0:
            pruned, u_bound = self._prescreen_row(rows_arr, fi, alt_arr, clear_thr)
            if pruned:
                with self._lock:
                    prev = self._row_pruned_upper.get(key)
                    if prev is None or u_bound < prev:
                        self._row_pruned_upper[key] = u_bound
                return False, float(u_bound) - thr, band
        g_val = self.carrier_evidence(rows_arr, fi, alt_arr)
        return g_val > thr, g_val - thr, band

    def admits(self, rows, founder: int, decision: str, threshold, alternative=None) -> bool:
        """Whether a count decision of kind ``decision`` ("join_birth", "join_death" or "refinement") may keep or add
        the larger panel ``rows`` (int K1 x B prepared rows over the span) whose extra row is ``founder``: its
        residual non-dropout evidence against the shared copying-model mosaic through ``alternative`` (int K x B, the
        decision's smaller panel; None or empty: the other rows of ``rows``) exceeds the decision's path-code
        threshold C_K = ``threshold`` (None: open).

        Runs the exact lossless ``O(K L + S |D|)`` ``z_seq`` pre-screen before invoking diploid forward-backward;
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
        r_bytes = _raw_key_bytes(rows_arr)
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
            # A birth tests only the new row. Other queries can reuse a panel-wide pass.
            if decision == "join_birth":
                return self._single_self_evidence_pair(rows_arr, fi)[0] > thr
            return self.carrier_evidence(rows_arr, fi, None) > thr

        alt_arr = np.ascontiguousarray(np.asarray(alternative, dtype=np.int64))
        _check_max_rows(int(alt_arr.shape[0]), "alternative rows")
        key = (rows_arr.shape, r_bytes, fi, alt_arr.shape, _raw_key_bytes(alt_arr))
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
        r_bytes = _raw_key_bytes(rows_arr)
        panel_key = (rows_arr.shape, r_bytes)
        blocks = int(rows_arr.shape[1])
        with self._lock:
            cached = self._panel_prescreen.touch(panel_key)
            if cached is not None and cached[0] >= margin_thr:
                return {fi: u for fi, u in sorted(cached[1].items()) if u <= margin_thr}
            prev_map = {} if cached is None else dict(cached[1])
            ev_max = self._evidence_max()
        columns, _, partial, _, offsets, leaves = self.span(blocks)
        kept_idx, seq_step_c = self._hoisted_seq_step_c(blocks, k1 - 1)
        coded = self.coded(rows_arr, offsets, leaves)
        coded_order = _canonical_coded_order(coded)
        coded_canon = _writable_contiguous(coded[coded_order], np.int16)
        merged: dict[int, float] = dict(prev_map)
        newly_pruned: list[tuple[int, float]] = []
        for ci in range(k1):
            fi = int(coded_order[ci])
            if fi in merged:
                continue
            pruned, u_bound = _fb_seq_prescreen_kernel(
                self.evidence,
                columns,
                partial,
                kept_idx,
                seq_step_c,
                coded_canon,
                ci,
                coded_canon,
                True,
                float(_FB_1D_BETA),
                float(ev_max),
                float(_FB_PRESCREEN_EPS_CUT),
                float(margin_thr),
            )
            if pruned:
                u_val = float(u_bound)
                merged[fi] = u_val
                newly_pruned.append((fi, u_val))
        ordered_map = {fi: merged[fi] for fi in sorted(merged)}
        with self._lock:
            for fi, u_val in newly_pruned:
                row_key = (rows_arr.shape, r_bytes, fi, None)
                prev_u = self._pruned_upper.get(row_key)
                if prev_u is None or u_val < prev_u:
                    self._pruned_upper[row_key] = u_val
            if math.isfinite(margin_thr):
                cur = self._panel_prescreen.get(panel_key)
                if cur is None or cur[0] < margin_thr:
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

    def deletion_lower_bound(self, rows) -> float:
        """Lower bound on the sum of G_free for rows absent from any one-row-smaller refit.

        Data and sequence copying both average the same site contrasts.
        The bound applies to both averages and therefore to their minimum.
        It is also valid when the refit has tied optimal endpoints.
        """
        X = np.ascontiguousarray(rows, dtype=np.int64)
        k, blocks = X.shape
        if k <= 1 or not blocks:
            return -math.inf
        # Work on the same masked binary alleles as the mutation gate.
        columns, kept, partial, hazards, offsets, leaves = self.span(blocks)
        columns = _writable_contiguous(columns, np.int64)
        kept = _writable_contiguous(kept, np.bool_)
        partial = _writable_contiguous(partial, np.bool_)
        hazards = _writable_contiguous(hazards, np.float64)
        distinct = np.all(np.diff(np.sort(X, axis=0), axis=0) != 0, axis=0)
        if not distinct.any():
            return -math.inf
        coded = self.coded(X, offsets, leaves)
        # Identical call patterns can share evidence across copies or have
        # an ordering that depends on the alternative. Use the full fit then.
        if len({np.maximum(row, -1).tobytes() for row in coded}) != k:
            return -math.inf
        orders = _canonical_coded_orders(coded)
        if len(orders) != 1:
            return -math.inf
        canon = np.ascontiguousarray(coded[orders[0]])
        starts, sizes, total, _ = _canonicalize_latents_kernel(canon, canon, kept, True)
        # Every remaining calculation depends only on these canonical calls
        # and the blocks that force a local omission. Raw row names may differ.
        key = (k, blocks, hashlib.blake2b(canon, digest_size=32).digest(), _raw_key_bytes(distinct))
        with self._lock:
            floor_cache = self._deletion_floor
            if floor_cache is None or not isinstance(floor_cache, _BoundedLRU):
                floor_cache = _BoundedLRU(_PANEL_CACHE_MAX_ENTRIES, _DELETION_FLOOR_MAX_BYTES, _row_entry_size)
                self._deletion_floor = floor_cache

        def _compute_floor() -> float:
            idx, costs = self._hoisted_seq_step_c(blocks, k - 1)
            # Each normalised backward probability is at least q / k, with
            # q = exp(-beta * cost). At least one emission is 1 after scaling.
            # Require even q**2 / k in the unnormalised update to exceed the
            # 1e-300 cutoff by a wide margin before crediting any positive loss.
            if not (2.0 * float(costs.max(initial=0.0)) * _FB_1D_BETA + math.log(k) < 640.0):
                return -math.inf
            counts = np.empty((3, len(kept)), np.int32)
            for b, leaf in enumerate(leaves):
                sl = slice(offsets[b], offsets[b + 1])
                counts[0, sl] = np.count_nonzero(leaf == 0, axis=0)
                counts[1, sl] = np.count_nonzero(leaf == 1, axis=0)
                counts[2, sl] = len(leaf) - counts[0, sl] - counts[1, sl]
            bonus = np.full((3, blocks), np.inf)
            bonus[:, ~distinct] = 0.0
            tested = np.arange(k, dtype=np.int64)
            baseline = 0.0
            for start, _, nf, er, slot, latent in _carrier_strips(
                self.evidence, columns, kept, partial, hazards, canon, tested, starts, sizes,
                total, True, self.map_probability_floor, numba.get_num_threads(),
            ):
                baseline += _deletion_strip_bound(
                    canon, tested, start, offsets, distinct, counts, nf, er, slot, latent, starts, sizes, idx, costs, bonus,
                )
                del nf, er, slot, latent
            value = baseline + float(np.minimum(bonus[0] + bonus[1], bonus[2]).sum())
            return value if math.isfinite(value) else -math.inf

        return float(self._compute_cached(floor_cache, key, _compute_floor))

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
        panel_key = (rows_arr.shape, _raw_key_bytes(rows_arr))
        with self._lock:
            panel_found = self._panel_evidence.touch(panel_key)
            if panel_found is not None:
                return all(float(value) > thr for value in panel_found[0])
        if k1 >= 2 and margin_thr >= 0.0 and self._prescreen_panel(rows_arr, margin_thr):
            return False
        return all(float(value) > thr for value in self.panel_evidence(rows_arr))

    def cached_self_evidence(self, rows, threshold=None, *, separate: bool = False):
        """Read-only lookup of cached self-gate evidence for ``rows`` (zero forward-backward or prescreen calls).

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
        r_bytes = _raw_key_bytes(rows_arr)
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

        Accounts for ``E_r``, ``E_slot`` (2 channels on all-called panels = 32 bytes/site, 3 channels on partial
        panels = 40 bytes/site), ``N_f``, and the sparse shared-latent delta ``E_lat`` (bounded by actual leaf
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
        row_bytes = _accumulation_row_bytes(length, n_channels, est_lat_slots)
        return max(1, _ACCUM_BUDGET_BYTES // row_bytes)

    def prefetch(self, rows, founders: Sequence[int], alternative) -> None:
        """Populate cached carrier evidence (G_free and sw1) for every row in ``founders`` of ``rows`` against
        ``alternative`` in one shared pi+ pass (when more than one row is missing from the cache)."""
        if alternative is None or len(alternative) == 0:
            self._panel_evidence_components(rows)
            return
        rows = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        alternative = np.ascontiguousarray(np.asarray(alternative, dtype=np.int64))
        r_bytes, a_bytes = _raw_key_bytes(rows), _raw_key_bytes(alternative)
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
        with self._lock:
            for fi, g_val, sw_val in zip(missing, g_vals, sw_vals):
                self._row_evidence[(rows.shape, r_bytes, fi, alternative.shape, a_bytes)] = (float(g_val), float(sw_val))

    def _single_self_evidence_pair(self, rows: np.ndarray, founder: int) -> tuple[float, float]:
        """(G_free, sw1) of one row ``founder`` of ``rows`` against the other rows of ``rows`` in a single pi+ pass.
        Reuses the panel cache when already populated, otherwise caches per-row under ``(rows, founder, None)``."""
        r_bytes = _raw_key_bytes(rows)
        panel_key = (rows.shape, r_bytes)
        row_key = (rows.shape, r_bytes, founder, None)
        with self._lock:
            panel_found = self._panel_evidence.touch(panel_key)
            if panel_found is not None:
                return float(panel_found[0][founder]), float(panel_found[1][founder])
        return self._compute_cached(
            self._row_evidence,
            row_key,
            lambda: tuple(
                float(x[0])
                for x in self._mosaic_evidence_components(rows, np.asarray([founder], dtype=np.int64), rows, True)
            ),
        )

    def _carrier_evidence_pair(self, rows, founder: int, alternative=None) -> tuple[float, float]:
        """(G_free, sw1) in nats of row ``founder`` of panel ``rows`` against ``alternative``. Cached."""
        if alternative is None or len(alternative) == 0:
            g_arr, sw_arr = self._panel_evidence_components(rows)
            idx = int(founder)
            return float(g_arr[idx]), float(sw_arr[idx])
        rows = np.ascontiguousarray(np.asarray(rows, dtype=np.int64))
        alternative = np.ascontiguousarray(np.asarray(alternative, dtype=np.int64))
        key = (rows.shape, _raw_key_bytes(rows), int(founder), alternative.shape, _raw_key_bytes(alternative))
        return self._compute_cached(
            self._row_evidence,
            key,
            lambda: tuple(
                float(x[0])
                for x in self._mosaic_evidence_components(rows, np.asarray([int(founder)], np.int64), alternative, False)
            ),
        )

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
        key = (rows.shape, _raw_key_bytes(rows))
        return self._compute_cached(
            self._panel_evidence,
            key,
            lambda: self._mosaic_evidence_components(rows, np.arange(rows.shape[0], dtype=np.int64), rows, True),
        )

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
        columns, kept, partial, hazards, offsets, leaves = self.span(int(rows_c.shape[1]))
        coded = self.coded(rows_c, offsets, leaves)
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


_DEFAULT_FOUNDER_GATE_ADMITS = FounderGate.admits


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
