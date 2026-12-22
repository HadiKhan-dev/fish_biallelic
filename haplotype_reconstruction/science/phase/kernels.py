"""Numba kernels of the family-phase model (docs/methods/family_phase.md).

Owns FP03-FP04 and FP15-FP16 recurrences; must not read storage or schedule work.
Style exception: hot recurrences remain whole, preserving the three-factor
contractions and accumulator grouping; the axis letters are the model's notation.


One component's model: N samples (rows of E, X, V; latent nodes would be rows without reads), B painting bins, S
labels (the painting states: trajectory classes + BACKGROUND).
  E float64 [N, S, S, B]   the painting's tempered log emission of an ordered label pair (symmetric in the pair)
  X int64   [N, 2, B]      label of each homologue
  V int8    [N, 2, B]      a linked homologue's source: 0/1 = copy of that parent homologue, 2 = not a copy
  par int64 [N, 2]         slot-k parent (-1 = no linked parent: the homologue is a free label path)
Per bin edge e (between bins e and e + 1), log probabilities: lstay/lmove (a free label keeps its label / moves to one
particular other label), mstay/mmove (a meiosis chain keeps / changes the transmitted parental homologue), ain/astay
(a linked homologue enters / stays out of the not-a-copy state), bout (it leaves it, to either parental homologue with
1/2 each). lstay and lmove are per label ([B-1, S]: the painting's reset process with its destination law, BACKGROUND
at the unexplained copy's mass). Entering not-a-copy draws its label from the destination law ldest, so a block's
change of a parent's labels never alters a descendant's transition terms (blocks are exact). A linked homologue starts
(bin 0) as a copy of either parental homologue with log probability init_copy each, or not a copy with label x with
init_bottom + ldest[x] (the chain's stationary not-a-copy mass, its label from the destination law); a free label
starts from the destination law.

A sample's block is the chain of (source of homologue 0, source of homologue 1, gauge g of its children): g = 1 reads
every child's chain for this sample flipped from that bin on, so one exact HMM contains every "relabel this sample's
homologues from here" move. block_viterbi (max-product) and block_tables + forward_backward (sum-product) evaluate
the same factors; the transition is the product of the three factors, contracted one factor at a time.
"""

import math

import numpy as np
from numba import prange

from ...core.kernels import kernel, overload_table, ro_view
from .parameters import IMPOSSIBLE_LOG_WEIGHT

NEG = IMPOSSIBLE_LOG_WEIGHT
_NEG_E_THRESHOLD = -1e29
_NEG_E_F32 = np.float32(-1e30)
_EMPTY_F64_1 = ro_view(np.empty(0, dtype=np.float64))
# Switch block_viterbi backpointers and pairing_child_scores fwd_pred to exact O(sqrt(B)) checkpointing above 4 MiB
# (cuts 41.5 MiB -> 1.71 MiB and 66.5 MiB -> 2.12 MiB per worker at B=4000, K=30, G=2; zero overhead on small runs).
_VITERBI_ARG_BUDGET_BYTES = 4 << 20


# Declared kernel signatures; all calls remain lazily compiled.
_OVERLOADS = overload_table(
    {
        "_read_E": "f32[4]|f64[4], i64*4",
        "unpack_emissions_f32": "f64[3], i64",
        "subtree_terms": "i64*3, f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1], i8[1], f64[1]*2, f64[2]",
        "slot_label": "i64*3, i64[3], i64",
        "_slot_log_transition_kernel": "i64*4, f64[2]*2, f64[1]*6, f64[1]:ro, b",
        "slot_init": "i64*2, f64*2, f64[1]",
        "gauge_children_terms": "i64*3, i8[3], i64[1], f64[1]*2",
        "_pick2": "i64, f64, i64, f64, i64, f64",
        "_pick3": "i64, f64, i64, f64, i64, f64, i64, f64, b",
        "_pick4": "i64, f64, i64, f64, i64, f64, i64, f64, i64, f64, b",
        "_contract_slot_1d": (
            "f64[1], f64[1], i16[1], i64*4, f64[2]*2, f64[1], f64*5, i32, f64*3, b*3",
            "f64[1]:A, f64[1]:A, i16[1]:A, i64*4, f64[2]*2, f64[1], f64*5, i32, f64*3, b*3",
        ),
        "_viterbi_step": (
            "i64*10, b, i64, f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1]*2, i8[1], "
            "f64[2]*2, f64[1]*5, f64[1], f64[1]:ro, b, i32*2, f64*4, b, "
            "i64[1]*2, f64[1]*2, f64[2]*3, f64[3], b[1], f64[2], f64[3]*4, i16[4]*2, i8[4]"
        ),
        "_block_viterbi_core_kernel": (
            "i64, i64[1]*2, f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1]*2, i8[1], i64, "
            "f64[2]*2, f64[1]*5, f64*2, f64[1], i32[1]*2, f64, b, f64[1]:ro, b, i64"
        ),
        "_gadd": "f64*3",
        "_max_slot_fwd_1d": (
            "f64[1], f64[1], i64*4, f64[2]*2, f64[1], f64*6",
            "f64[1]:A, f64[1]:A, i64*4, f64[2]*2, f64[1], f64*6",
        ),
        "_max_slot_bwd_1d": (
            "f64[1], f64[1], i64*4, f64[2]*2, f64[1], f64*6",
            "f64[1]:A, f64[1]:A, i64*4, f64[2]*2, f64[1], f64*6",
        ),
        "_pairing_fwd_step": (
            "i64*9, b, i64, f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1]*2, i8[1], "
            "f64[2]*2, f64[1]*6, f64[1]:ro, f64*3, i64[1]*2, f64[1]*2, f64[2]*2, f64[3]*5"
        ),
        "_pairing_child_scores_core_kernel": (
            "i64, i64[1]*2, b*2, i64[1], f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1]*2, i8[1], i64, "
            "f64[2]*2, f64[1]*5, f64*2, f64[1], i32[1]*2, f64[1]:ro, i64"
        ),
        "_gauge_children_splice": "i64*3, i8[3]*2, i64[1], f64[1]*2",
        "_pairing_child_scores_splice_kernel": (
            "i64, i64[1]*2, i64[1], f32[4]|f64[4], i64[3], i8[3], i64[3], i8[3], i64[2], i64[1]*2, i8[1], i64, "
            "f64[2]*2, f64[1]*5, f64*2, f64[1], i32[1]*4, i32[1]*3, b, f64*2, f64[1]:ro, i64"
        ),
        "_overlap_tables_kernel": (
            "i64, i64[1]*2, f32[4]|f64[4], i64[3], i8[3], i64[3], i8[3], i64[2], i64[1]*2, i8[1], i64, "
            "f64[2]*2, f64[1]*5, f64*2, f64[1], i32[1]*4, f64[1]:ro"
        ),
        "_overlap_trace_c0_kernel": (
            "i64[1], f64[4]*2, i64*3, i8[3]*2, i64[1], "
            "f64[2]*2, f64[1]*6, f64[1]:ro, i32[1]*5, f64, i64*2"
        ),
        "_overlap_c1_local_delta_kernel": (
            "i64, i64[1]*2, i64*3, f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1]*2, i8[1], i64, "
            "f64[2]*2, f64[1]*6, f64[1]:ro, i32[1]*4, f64[3]*2, f64"
        ),
        "_objective_kernel": "f32[4]|f64[4], i64[3], i8[3], i64[2], f64[2]*2, f64[1]*5, f64*2, f64[1], f64[1]:ro, b",
        "_row_terms_kernel": "f32[4]|f64[4], i64[3], i8[3], i64[2], i64[1], f64[2]*2, f64[1]*5, f64*2, f64[1], f64[1]:ro, b",
        "evidence_terms": "i64[2]*2, i8[2], f64[3], f64[2]",
    }
)


@kernel(overloads=_OVERLOADS["_read_E"], cache=True, nogil=True, inline="always")
def _read_E(E, n, x, y, b):
    """Read E[n, x, y, b] promoted to float64, restoring finite float32 impossible-weight sentinels to NEG."""
    v = float(E[n, x, y, b])
    if E.itemsize == 4 and v <= _NEG_E_THRESHOLD and not math.isinf(v):
        return NEG
    return v


@kernel(overloads=_OVERLOADS["unpack_emissions_f32"], cache=True, parallel=True, nogil=True)
def unpack_emissions_f32(packed, n_states):
    """Unpack upper-triangle packed emissions [N, S(S+1)/2, B] directly into compact float32 [N, S*S, B] (A36-03)."""
    output = np.empty((packed.shape[0], n_states * n_states, packed.shape[2]), dtype=np.float32)
    for task in prange(packed.shape[0] * n_states):
        sample, first = task // n_states, task % n_states
        row_start = first * n_states - first * (first - 1) // 2
        for second in range(first, n_states):
            for block in range(packed.shape[2]):
                raw_val = packed[sample, row_start + second - first, block]
                val = _NEG_E_F32 if (raw_val <= _NEG_E_THRESHOLD and not math.isinf(raw_val)) else np.float32(raw_val)
                output[sample, first * n_states + second, block] = val
                output[sample, second * n_states + first, block] = val
    return output


@kernel(overloads=_OVERLOADS["evidence_terms"], cache=True, nogil=True)
def evidence_terms(lab0, lab1, alleles, lg, out):
    """Carrier sums for one site chunk, added into zero-initialized ``out`` float64 [S, c].
    lab0, lab1 int64 [R, c] are the carriers' MAP labels; alleles int8 [S, c]; lg float64 [R, c, 3] contains robust
    log likelihoods. The contrasts implement the same law as allele_evidence._terms. Each site's cells receive
    homologue-0 terms of rows 0..R-1, then homologue-1 terms of rows 0..R-1. The kernel releases the GIL so
    disjoint site chunks can run concurrently."""
    R, c = lab0.shape
    for j in range(c):
        for r in range(R):
            x0 = lab0[r, j]
            x1 = lab1[r, j]
            a0 = alleles[x0, j]
            a1 = alleles[x1, j]
            same = x0 == x1
            if a0 >= 0 and (same or a1 >= 0):
                zero = lg[r, j, 0]
                one = lg[r, j, 1]
                two = lg[r, j, 2]
                if same:
                    out[x0, j] += two - zero
                elif a1 >= 1:
                    out[x0, j] += two - one
                else:
                    out[x0, j] += one - zero
        for r in range(R):
            x0 = lab0[r, j]
            x1 = lab1[r, j]
            a0 = alleles[x0, j]
            a1 = alleles[x1, j]
            if a1 >= 0 and a0 >= 0 and x0 != x1:
                one = lg[r, j, 1]
                if a0 >= 1:
                    out[x1, j] += lg[r, j, 2] - one
                else:
                    out[x1, j] += one - lg[r, j, 0]


@kernel(overloads=_OVERLOADS["subtree_terms"], cache=True, nogil=True)
def subtree_terms(n, b, g, E, X, V, par, desc, mark, F0, F1, P):
    """F0[x], F1[x], P[x0, x1]: summed emissions at bin b of n's descendant samples whose homologues copy n's
    homologue 0 / 1 (as functions of that homologue's label), with n's children's chains read through gauge g.
    ``desc`` = n's descendant samples in topological order; ``mark`` int8[2N] scratch (-1 outside)."""
    S = F0.shape[0]
    for x in range(S):
        F0[x] = 0.0
        F1[x] = 0.0
    has_pair = False
    for i in range(len(desc)):
        m = desc[i]
        for k in range(2):
            t = 2 * m + k
            p = par[m, k]
            v = V[m, k, b]
            if p < 0 or v > 1:
                mark[t] = -1
            elif p == n:
                mark[t] = v ^ g
            else:
                mark[t] = mark[2 * p + v]
        a = mark[2 * m]
        c = mark[2 * m + 1]
        if a < 0 and c < 0:
            continue
        la = X[m, 0, b]
        lc = X[m, 1, b]
        if a >= 0 and c < 0:
            for x in range(S):
                if a == 0:
                    F0[x] += _read_E(E, m, x, lc, b)
                else:
                    F1[x] += _read_E(E, m, x, lc, b)
        elif a < 0 and c >= 0:
            for x in range(S):
                if c == 0:
                    F0[x] += _read_E(E, m, la, x, b)
                else:
                    F1[x] += _read_E(E, m, la, x, b)
        elif a == c:
            for x in range(S):
                if a == 0:
                    F0[x] += _read_E(E, m, x, x, b)
                else:
                    F1[x] += _read_E(E, m, x, x, b)
        else:
            if not has_pair:
                for x0 in range(S):
                    for x1 in range(S):
                        P[x0, x1] = 0.0
                has_pair = True
            for x0 in range(S):
                for x1 in range(S):
                    if a == 0:
                        P[x0, x1] += _read_E(E, m, x0, x1, b)
                    else:
                        P[x0, x1] += _read_E(E, m, x1, x0, b)
    for i in range(len(desc)):
        m = desc[i]
        mark[2 * m] = -1
        mark[2 * m + 1] = -1
    return has_pair


@kernel(overloads=_OVERLOADS["slot_label"], cache=True, nogil=True)
def slot_label(kind, p, s, X, b):
    """Label of a homologue in source state s: observed slot (kind 1): s in {0,1} -> parent's homologue s,
    s >= 2 -> bottom with label s - 2; free slot (kind 0): label s."""
    if kind == 1:
        if s < 2:
            return X[p, s, b]
        return s - 2
    return s


@kernel(overloads=_OVERLOADS["_slot_log_transition_kernel"], cache=True, nogil=True)
def _slot_log_transition_kernel(kind, s, t, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay):
    """log P(source s at bin b-1 -> t at bin b) for one homologue slot (b >= 1)."""
    if kind == 0:
        return lstay[b - 1, t] if s == t else lmove[b - 1, t]
    if s < 2 and t < 2:
        return astay[b - 1] + (mstay[b - 1] if s == t else mmove[b - 1])
    if s < 2 and t >= 2:
        # entering bottom: the free label is drawn from the destination law (independent of the copied label, so that
        # a block's change of a parent's labels never alters its descendants' transition terms)
        return ain[b - 1] + ldest[t - 2]
    if s >= 2 and t >= 2:
        if has_bstay:
            l_bstay = bstay[b - 1]
        else:
            exp_bout = math.exp(bout[b - 1])
            l_bstay = math.log1p(-exp_bout) if exp_bout < 1.0 else NEG
        return l_bstay + (lstay[b - 1, t - 2] if s == t else lmove[b - 1, t - 2])
    return bout[b - 1] + math.log(0.5)


def slot_log_transition(kind, s, t, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay=None):
    """log P(source s at bin b-1 -> t at bin b) for one homologue slot (b >= 1); ``lstay``, ``lmove`` [B-1, S] the
    logs of a label staying and of moving into a label, ``ldest`` [S] the log destination law of the painting's
    copying process (painting.transitions)."""
    has_bstay = np.bool_(bstay is not None)
    bstay_arr = _EMPTY_F64_1 if bstay is None else ro_view(bstay)
    return _slot_log_transition_kernel(
        np.int64(kind), s, t, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay_arr, has_bstay
    )


@kernel(overloads=_OVERLOADS["slot_init"], cache=True, nogil=True)
def slot_init(kind, s, init_copy, init_bottom, ldest):
    """Initial log probability of slot state s at bin 0: a free slot's label from the destination law; a linked slot
    a copy (init_copy each) or not a copy (init_bottom, the not-a-copy mass) with its label from the destination law."""
    if kind == 0:
        return ldest[s]
    return init_copy if s < 2 else init_bottom + ldest[s - 2]


@kernel(overloads=_OVERLOADS["gauge_children_terms"], cache=True, nogil=True)
def gauge_children_terms(b, g0, g1, V, child_tracks, mstay, mmove):
    """Sum over the supplied child tracks of the chain transition term at edge (b-1, b) with the children's chains read
    through gauge g0 at b-1 and g1 at b (only 0/1 -> 0/1 transitions depend on the gauge)."""
    total = 0.0
    for i in range(len(child_tracks)):
        t = child_tracks[i]
        c = t // 2
        k = t % 2
        v0 = V[c, k, b - 1]
        v1 = V[c, k, b]
        if v0 > 1 or v1 > 1:
            continue
        total += mstay[b - 1] if (v0 ^ g0) == (v1 ^ g1) else mmove[b - 1]
    return total


@kernel(overloads=_OVERLOADS["_pick2"], cache=True, inline="always", nogil=True)
def _pick2(k0, v0, k1, v1, pref, tie):
    """Exact block_viterbi tie-rule scan over 2 already scan-ordered candidates."""
    best = NEG
    arg = np.int64(0)
    if v0 > best + tie or (abs(v0 - best) <= tie and k0 == pref and arg != pref):
        best = v0
        arg = k0
    if v1 > best + tie or (abs(v1 - best) <= tie and k1 == pref and arg != pref):
        best = v1
        arg = k1
    return best, arg


@kernel(overloads=_OVERLOADS["_pick3"], cache=True, inline="always", nogil=True)
def _pick3(k0, v0, k1, v1, k2, v2, pref, tie, rev):
    """Exact block_viterbi tie-rule scan over 3 ascending candidates (reversed when rev)."""
    best = NEG
    arg = np.int64(0)
    if not rev:
        if v0 > best + tie or (abs(v0 - best) <= tie and k0 == pref and arg != pref):
            best = v0
            arg = k0
        if v1 > best + tie or (abs(v1 - best) <= tie and k1 == pref and arg != pref):
            best = v1
            arg = k1
        if v2 > best + tie or (abs(v2 - best) <= tie and k2 == pref and arg != pref):
            best = v2
            arg = k2
    else:
        if v2 > best + tie or (abs(v2 - best) <= tie and k2 == pref and arg != pref):
            best = v2
            arg = k2
        if v1 > best + tie or (abs(v1 - best) <= tie and k1 == pref and arg != pref):
            best = v1
            arg = k1
        if v0 > best + tie or (abs(v0 - best) <= tie and k0 == pref and arg != pref):
            best = v0
            arg = k0
    return best, arg


@kernel(overloads=_OVERLOADS["_pick4"], cache=True, inline="always", nogil=True)
def _pick4(k0, v0, k1, v1, k2, v2, k3, v3, pref, tie, rev):
    """Exact block_viterbi tie-rule scan over 4 ascending candidates (reversed when rev)."""
    best = NEG
    arg = np.int64(0)
    if not rev:
        if v0 > best + tie or (abs(v0 - best) <= tie and k0 == pref and arg != pref):
            best = v0
            arg = k0
        if v1 > best + tie or (abs(v1 - best) <= tie and k1 == pref and arg != pref):
            best = v1
            arg = k1
        if v2 > best + tie or (abs(v2 - best) <= tie and k2 == pref and arg != pref):
            best = v2
            arg = k2
        if v3 > best + tie or (abs(v3 - best) <= tie and k3 == pref and arg != pref):
            best = v3
            arg = k3
    else:
        if v3 > best + tie or (abs(v3 - best) <= tie and k3 == pref and arg != pref):
            best = v3
            arg = k3
        if v2 > best + tie or (abs(v2 - best) <= tie and k2 == pref and arg != pref):
            best = v2
            arg = k2
        if v1 > best + tie or (abs(v1 - best) <= tie and k1 == pref and arg != pref):
            best = v1
            arg = k1
        if v0 > best + tie or (abs(v0 - best) <= tie and k0 == pref and arg != pref):
            best = v0
            arg = k0
    return best, arg


@kernel(overloads=_OVERLOADS["_contract_slot_1d"], cache=True, inline="always", nogil=True)
def _contract_slot_1d(
    src,
    dst,
    arg_dst,
    kind,
    n_st,
    S,
    eb,
    lstay,
    lmove,
    ldest,
    c_stay,
    c_swap,
    l_ain,
    l_exit,
    l_bstay,
    pref,
    tie,
    tie3,
    neg_guard,
    monotone_stay,
    finite_linked,
    rev,
):
    """Exact O(n_st) 1-axis slot max-product contraction with exact O(n_st^2) tie fallback (A29-S04)."""
    z0 = np.int64(0)
    z1 = np.int64(1)
    if kind == 0:
        r_max = z0
        v_max = src[0]
        v_sec = NEG
        for r in range(1, n_st):
            v = src[r]
            if v > v_max:
                v_sec = v_max
                v_max = v
                r_max = r
            elif v > v_sec:
                v_sec = v
        if monotone_stay and v_max > neg_guard and v_sec < v_max - tie3:
            for s in range(n_st):
                if s == r_max:
                    dst[s] = v_max + lstay[eb, s]
                    arg_dst[s] = r_max
                else:
                    vm = v_max + lmove[eb, s]
                    vs = src[s] + lstay[eb, s]
                    if (r_max < s) != rev:
                        best, arg = _pick2(r_max, vm, s, vs, pref, tie)
                    else:
                        best, arg = _pick2(s, vs, r_max, vm, pref, tie)
                    dst[s] = best
                    arg_dst[s] = arg
        elif v_max > neg_guard:
            # Exact O(n_st) contraction for ties (tied/tied2/flat) and partial impossible destinations (dest0).
            all_src_fin = True
            u_best = NEG
            u_arg = z0
            seen_top = False
            v_max_pre = NEG
            near_tie = False
            top_lo = v_max - tie
            for i in range(n_st):
                r = n_st - 1 - i if rev else i
                v = src[r]
                if math.isnan(v) or math.isinf(v):
                    all_src_fin = False
                    break
                if not seen_top:
                    if v >= top_lo:
                        seen_top = True
                    elif v > v_max_pre:
                        v_max_pre = v
                if u_best > neg_guard:
                    diff = v - u_best
                    adiff = -diff if diff < 0.0 else diff
                    tol_u = 1.0e-11 * (1.0 + abs(u_best))
                    if adiff >= tie - tol_u and adiff <= tie + tol_u:
                        near_tie = True
                if v > u_best + tie or (abs(v - u_best) <= tie and r == pref and u_arg != pref):
                    u_best = v
                    u_arg = r
            can_shortcut = (
                all_src_fin
                and not near_tie
                and (v_max_pre < v_max - tie3)
                and (u_best >= v_max - tie)
            )
            pref_safe_base = (
                pref < z0
                or pref >= n_st
                or pref == u_arg
                or src[pref] < v_max - tie3
            )
            can_band = can_shortcut and (u_best == v_max) and (v_max_pre < v_max - 6.0 * tie)
            for s in range(n_st):
                ls = lstay[eb, s]
                lm = lmove[eb, s]
                if all_src_fin and math.isfinite(ls) and math.isfinite(lm) and lm > -1.0e100 and ls >= lm:
                    vs = src[s] + ls
                    v_other_max = (v_sec if s == r_max else v_max) + lm
                    if vs > v_other_max + tie3 and vs > neg_guard:
                        dst[s] = vs
                        arg_dst[s] = s
                        continue
                    vm = u_best + lm
                    if can_shortcut and abs(lm) < 1.0e6 and s != u_arg and vm > neg_guard:
                        if vs < v_max + lm - tie3:
                            dst[s] = vm
                            arg_dst[s] = u_arg
                            continue
                        if can_band and (pref_safe_base or s == pref) and vs > neg_guard:
                            diff_b = vs - vm
                            if diff_b < 0.0:
                                diff_b = -diff_b
                            tol_b = 1.0e-11 * (1.0 + abs(vm))
                            if diff_b < tie - tol_b or diff_b > tie + tol_b:
                                if (s < u_arg) != rev:
                                    best, arg = _pick2(s, vs, u_arg, vm, pref, tie)
                                else:
                                    best, arg = _pick2(u_arg, vm, s, vs, pref, tie)
                                dst[s] = best
                                arg_dst[s] = arg
                                continue
                elif all_src_fin and math.isinf(lm) and lm < 0.0 and math.isfinite(ls):
                    vs = src[s] + ls
                    if vs > NEG + tie or (abs(vs - NEG) <= tie and s == pref and pref != z0):
                        dst[s] = vs
                        arg_dst[s] = s
                    else:
                        dst[s] = NEG
                        arg_dst[s] = z0
                    continue
                best = NEG
                arg = z0
                for i in range(n_st):
                    r = n_st - 1 - i if rev else i
                    val = src[r] + (ls if r == s else lm)
                    if val > best + tie or (abs(val - best) <= tie and r == pref and arg != pref):
                        best = val
                        arg = r
                dst[s] = best
                arg_dst[s] = arg
        else:
            for s in range(n_st):
                ls = lstay[eb, s]
                lm = lmove[eb, s]
                best = NEG
                arg = z0
                for i in range(n_st):
                    r = n_st - 1 - i if rev else i
                    val = src[r] + (ls if r == s else lm)
                    if val > best + tie or (abs(val - best) <= tie and r == pref and arg != pref):
                        best = val
                        arg = r
                dst[s] = best
                arg_dst[s] = arg
    else:
        r_fmax = np.int64(2)
        v_fmax = src[2]
        v_fsec = NEG
        for r in range(3, n_st):
            v = src[r]
            if v > v_fmax:
                v_fsec = v_fmax
                v_fmax = v
                r_fmax = r
            elif v > v_fsec:
                v_fsec = v
        if finite_linked and v_fmax > neg_guard and v_fsec < v_fmax - tie3:
            sc0 = src[0]
            sc1 = src[1]
            vf_exit = v_fmax + l_exit
            for s in range(2):
                best, arg = _pick3(
                    z0, sc0 + (c_stay if s == 0 else c_swap),
                    z1, sc1 + (c_swap if s == 0 else c_stay),
                    r_fmax, vf_exit, pref, tie, rev,
                )
                dst[s] = best
                arg_dst[s] = arg
            for lab in range(S):
                s = 2 + lab
                t_ent = l_ain + ldest[lab]
                v_0 = sc0 + t_ent
                v_1 = sc1 + t_ent
                if s == r_fmax:
                    best, arg = _pick3(
                        z0, v_0, z1, v_1, r_fmax, v_fmax + (l_bstay + lstay[eb, lab]), pref, tie, rev
                    )
                else:
                    v_fm = v_fmax + (l_bstay + lmove[eb, lab])
                    v_fs = src[s] + (l_bstay + lstay[eb, lab])
                    if r_fmax < s:
                        best, arg = _pick4(z0, v_0, z1, v_1, r_fmax, v_fm, s, v_fs, pref, tie, rev)
                    else:
                        best, arg = _pick4(z0, v_0, z1, v_1, s, v_fs, r_fmax, v_fm, pref, tie, rev)
                dst[s] = best
                arg_dst[s] = arg
        elif v_fmax > neg_guard and math.isfinite(src[0]) and math.isfinite(src[1]):
            # Exact O(n_st) contraction for linked slots under ties and partial impossible destinations.
            sc0 = src[0]
            sc1 = src[1]
            all_src_fin = True
            uf_best = NEG
            uf_arg = z0
            seen_top = False
            vf_max_pre = NEG
            near_tie_f = False
            top_lo = v_fmax - tie
            pref_f = pref if pref >= 2 else np.int64(-1)
            for i in range(S):
                r = (n_st - 1 - i) if rev else (2 + i)
                v = src[r]
                if math.isnan(v) or math.isinf(v):
                    all_src_fin = False
                    break
                if not seen_top:
                    if v >= top_lo:
                        seen_top = True
                    elif v > vf_max_pre:
                        vf_max_pre = v
                if uf_best > neg_guard:
                    diff = v - uf_best
                    adiff = -diff if diff < 0.0 else diff
                    tol_u = 1.0e-11 * (1.0 + abs(uf_best))
                    if adiff >= tie - tol_u and adiff <= tie + tol_u:
                        near_tie_f = True
                if v > uf_best + tie or (abs(v - uf_best) <= tie and r == pref_f and uf_arg != pref_f):
                    uf_best = v
                    uf_arg = r
            can_shortcut_f = (
                all_src_fin
                and not near_tie_f
                and (vf_max_pre < v_fmax - tie3)
                and (uf_best >= v_fmax - tie)
            )
            # Only 2 copy states (s = 0, 1): exact row scan is already O(n_st).
            for s in range(2):
                best = NEG
                arg = z0
                for i in range(n_st):
                    r = n_st - 1 - i if rev else i
                    if r < 2:
                        t_tr = c_stay if r == s else c_swap
                    else:
                        t_tr = l_exit
                    val = src[r] + t_tr
                    if val > best + tie or (abs(val - best) <= tie and r == pref and arg != pref):
                        best = val
                        arg = r
                dst[s] = best
                arg_dst[s] = arg
            l_bstay_ok = math.isfinite(l_bstay) and l_bstay > -1.0e100
            l_ain_ok = math.isfinite(l_ain) and l_ain > -1.0e100
            for lab in range(S):
                s = 2 + lab
                t_ent = l_ain + ldest[lab]
                ls = l_bstay + lstay[eb, lab]
                lm = l_bstay + lmove[eb, lab]
                if (
                    all_src_fin
                    and l_bstay_ok
                    and l_ain_ok
                    and math.isfinite(t_ent)
                    and t_ent > -1.0e100
                    and math.isfinite(ls)
                    and math.isfinite(lm)
                    and lm > -1.0e100
                    and ls >= lm
                ):
                    v_0 = sc0 + t_ent
                    v_1 = sc1 + t_ent
                    v_copy_max = v_0 if v_0 >= v_1 else v_1
                    vs = src[s] + ls
                    v_other_fmax = (v_fsec if s == r_fmax else v_fmax) + lm
                    if v_copy_max > neg_guard and v_copy_max > vs + tie3 and v_copy_max > v_other_fmax + tie3:
                        if not rev:
                            best, arg = _pick2(z0, v_0, z1, v_1, pref, tie)
                        else:
                            best, arg = _pick2(z1, v_1, z0, v_0, pref, tie)
                        dst[s] = best
                        arg_dst[s] = arg
                        continue
                    if vs > neg_guard and vs > v_copy_max + tie3 and vs > v_other_fmax + tie3:
                        dst[s] = vs
                        arg_dst[s] = s
                        continue
                    if vs > v_other_fmax + tie3 and v_copy_max > v_other_fmax + tie3:
                        best, arg = _pick3(z0, v_0, z1, v_1, s, vs, pref, tie, rev)
                        dst[s] = best
                        arg_dst[s] = arg
                        continue
                    if (
                        can_shortcut_f
                        and abs(lm) < 1.0e6
                        and s != uf_arg
                        and vs < v_fmax + lm - tie3
                        and v_copy_max < v_fmax + lm - tie3
                        and (uf_best + lm) > neg_guard
                    ):
                        dst[s] = uf_best + lm
                        arg_dst[s] = uf_arg
                        continue
                best = NEG
                arg = z0
                for i in range(n_st):
                    r = n_st - 1 - i if rev else i
                    if r < 2:
                        t_tr = t_ent
                    else:
                        t_tr = ls if r == s else lm
                    val = src[r] + t_tr
                    if val > best + tie or (abs(val - best) <= tie and r == pref and arg != pref):
                        best = val
                        arg = r
                dst[s] = best
                arg_dst[s] = arg
        else:
            for s in range(n_st):
                best = NEG
                arg = z0
                for i in range(n_st):
                    r = n_st - 1 - i if rev else i
                    if r < 2 and s < 2:
                        t_tr = c_stay if r == s else c_swap
                    elif r < 2:
                        t_tr = l_ain + ldest[s - 2]
                    elif s >= 2:
                        t_tr = l_bstay + (lstay[eb, s - 2] if r == s else lmove[eb, s - 2])
                    else:
                        t_tr = l_exit
                    val = src[r] + t_tr
                    if val > best + tie or (abs(val - best) <= tie and r == pref and arg != pref):
                        best = val
                        arg = r
                dst[s] = best
                arg_dst[s] = arg


@kernel(overloads=_OVERLOADS["_viterbi_step"], cache=True, nogil=True)
def _viterbi_step(
    n, b, slot, kind0, kind1, p0, p1, n0, n1, G, has_desc, S,
    E, X, V, par, desc, child_tracks, mark,
    lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay,
    c0, c1, tie, tie3, neg_guard, log_half, rev,
    lab0, lab1, tmpF0, tmpF1, tmpP, F0, F1, Pm, hp, TG, em, score, A, Bm, argA, argB, argC,
):
    """Advance ``score`` in place from bin ``b - 1`` to bin ``b`` and store backpointers at ``slot``."""
    z0 = np.int64(0)
    z1 = np.int64(1)
    for s0 in range(n0):
        lab0[s0] = slot_label(kind0, p0, s0, X, b)
    for s1 in range(n1):
        lab1[s1] = slot_label(kind1, p1, s1, X, b)
    if has_desc:
        for g in range(G):
            hp[g] = subtree_terms(n, b, g, E, X, V, par, desc, mark, tmpF0, tmpF1, tmpP)
            for x in range(S):
                F0[g, x] = tmpF0[x]
                F1[g, x] = tmpF1[x]
            if hp[g]:
                for x0 in range(S):
                    for x1 in range(S):
                        Pm[g, x0, x1] = tmpP[x0, x1]
        for g in range(G):
            hpg = hp[g]
            for s0 in range(n0):
                l0 = lab0[s0]
                f0 = F0[g, l0]
                for s1 in range(n1):
                    l1 = lab1[s1]
                    e = _read_E(E, n, l0, l1, b) + f0 + F1[g, l1]
                    if hpg:
                        e += Pm[g, l0, l1]
                    em[g, s0, s1] = e
    else:
        for s0 in range(n0):
            l0 = lab0[s0]
            for s1 in range(n1):
                em[0, s0, s1] = _read_E(E, n, l0, lab1[s1], b)
    eb = b - 1
    c_stay = astay[eb] + mstay[eb]
    c_swap = astay[eb] + mmove[eb]
    l_ain = ain[eb]
    l_exit = bout[eb] + log_half
    if has_bstay:
        l_bstay = bstay[eb]
    else:
        exp_bout = math.exp(bout[eb])
        l_bstay = math.log1p(-exp_bout) if exp_bout < 1.0 else NEG
    monotone_stay = True
    for l in range(S):
        ls = lstay[eb, l]
        lm = lmove[eb, l]
        if not (math.isfinite(ls) and math.isfinite(lm) and ls >= lm and lm > -1.0e100):
            monotone_stay = False
            break
    finite_linked = (
        monotone_stay
        and math.isfinite(c_stay)
        and math.isfinite(c_swap)
        and math.isfinite(l_ain)
        and math.isfinite(l_exit)
        and math.isfinite(l_bstay)
        and l_bstay > -1.0e100
    )
    if G == 2:
        for h in range(2):
            for g in range(2):
                TG[h, g] = gauge_children_terms(b, h, g, V, child_tracks, mstay, mmove)
    for h in range(G):
        for r1 in range(n1):
            _contract_slot_1d(
                score[h, :, r1], A[h, :, r1], argA[slot, h, :, r1],
                kind0, n0, S, eb, lstay, lmove, ldest,
                c_stay, c_swap, l_ain, l_exit, l_bstay,
                c0, tie, tie3, neg_guard, monotone_stay, finite_linked, rev,
            )
    for h in range(G):
        for s0 in range(n0):
            _contract_slot_1d(
                A[h, s0], Bm[h, s0], argB[slot, h, s0],
                kind1, n1, S, eb, lstay, lmove, ldest,
                c_stay, c_swap, l_ain, l_exit, l_bstay,
                c1, tie, tie3, neg_guard, monotone_stay, finite_linked, rev,
            )
    if G == 1:
        for s0 in range(n0):
            for s1 in range(n1):
                val = Bm[0, s0, s1]
                score[0, s0, s1] = (val if val > NEG + tie else NEG) + em[0, s0, s1]
    else:
        t00, t01 = TG[0, 0], TG[0, 1]
        t10, t11 = TG[1, 0], TG[1, 1]
        for s0 in range(n0):
            for s1 in range(n1):
                bm0 = Bm[0, s0, s1]
                bm1 = Bm[1, s0, s1]
                if not rev:
                    b0, a0_g = _pick2(z0, bm0 + t00, z1, bm1 + t10, z0, tie)
                    b1, a1_g = _pick2(z0, bm0 + t01, z1, bm1 + t11, z1, tie)
                else:
                    b0, a0_g = _pick2(z1, bm1 + t10, z0, bm0 + t00, z0, tie)
                    b1, a1_g = _pick2(z1, bm1 + t11, z0, bm0 + t01, z1, tie)
                score[0, s0, s1] = b0 + em[0, s0, s1]
                score[1, s0, s1] = b1 + em[1, s0, s1]
                argC[slot, s0, s1, 0] = a0_g
                argC[slot, s0, s1, 1] = a1_g


@kernel(overloads=_OVERLOADS["_block_viterbi_core_kernel"], cache=True, nogil=True)
def _block_viterbi_core_kernel(
    n,
    kinds,
    parents,
    E,
    X,
    V,
    par,
    desc,
    child_tracks,
    mark,
    S,
    lstay,
    lmove,
    mstay,
    mmove,
    ain,
    astay,
    bout,
    init_copy,
    init_bottom,
    ldest,
    cur0,
    cur1,
    tie,
    rev,
    bstay,
    has_bstay,
    chk_budget,
):
    """Exact factorised max-product with optional ``O(sqrt(B))`` forward checkpointing when backpointers exceed ``chk_budget``."""
    B = E.shape[3]
    if B == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), NEG
    n0 = S + 2 if kinds[0] == 1 else S
    n1 = S + 2 if kinds[1] == 1 else S
    G = 2 if len(child_tracks) > 0 else 1
    has_desc = len(desc) > 0
    per_bin_bytes = (4 * G + (2 if G == 2 else 0)) * n0 * n1
    use_chk = B >= 4 and chk_budget > 0 and (B * per_bin_bytes > chk_budget)
    stride = int(math.sqrt(float(B))) if use_chk else B
    if use_chk and stride < 2:
        stride = 2
    n_chk = (B + stride - 1) // stride if use_chk else 0
    # Store DP scratch in [G, n0, n1] layout so the innermost n1 axis is unit-stride (A29-P05).
    score = np.full((G, n0, n1), NEG)
    em = np.empty((G, n0, n1))
    arg_rows = stride if use_chk else B
    argA = np.empty((arg_rows, G, n0, n1), dtype=np.int16)
    argB = np.empty((arg_rows, G, n0, n1), dtype=np.int16)
    argC = np.empty((arg_rows, n0, n1, G), dtype=np.int8) if G == 2 else np.empty((1, 1, 1, 1), dtype=np.int8)
    chk_score = np.empty((n_chk, G, n0, n1), dtype=np.float64) if use_chk else np.empty((0, 0, 0, 0), dtype=np.float64)
    A = np.empty((G, n0, n1))
    Bm = np.empty((G, n0, n1))
    TG = np.zeros((2, 2))
    F0 = np.zeros((2, S))
    F1 = np.zeros((2, S))
    Pm = np.zeros((2, S, S))
    hp = np.zeros(2, dtype=np.bool_)
    tmpF0 = np.zeros(S)
    tmpF1 = np.zeros(S)
    tmpP = np.zeros((S, S))
    lab0 = np.empty(n0, dtype=np.int64)
    lab1 = np.empty(n1, dtype=np.int64)
    kind0 = kinds[0]
    kind1 = kinds[1]
    p0 = parents[0]
    p1 = parents[1]
    neg_guard = NEG * 0.5
    tie3 = 3.0 * tie
    log_half = math.log(0.5)

    b0 = np.int64(0)
    for s0 in range(n0):
        lab0[s0] = slot_label(kind0, p0, s0, X, b0)
    for s1 in range(n1):
        lab1[s1] = slot_label(kind1, p1, s1, X, b0)
    if has_desc:
        hpg = subtree_terms(n, b0, b0, E, X, V, par, desc, mark, tmpF0, tmpF1, tmpP)
        for s0 in range(n0):
            l0 = lab0[s0]
            f0 = tmpF0[l0]
            i0 = slot_init(kind0, s0, init_copy, init_bottom, ldest)
            for s1 in range(n1):
                l1 = lab1[s1]
                e = _read_E(E, n, l0, l1, b0) + f0 + tmpF1[l1]
                if hpg:
                    e += tmpP[l0, l1]
                score[0, s0, s1] = e + i0 + slot_init(kind1, s1, init_copy, init_bottom, ldest)
                if G == 2:
                    score[1, s0, s1] = NEG
    else:
        for s0 in range(n0):
            l0 = lab0[s0]
            i0 = slot_init(kind0, s0, init_copy, init_bottom, ldest)
            for s1 in range(n1):
                score[0, s0, s1] = _read_E(E, n, l0, lab1[s1], b0) + i0 + slot_init(kind1, s1, init_copy, init_bottom, ldest)
                if G == 2:
                    score[1, s0, s1] = NEG
    if use_chk:
        for gg in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    chk_score[0, gg, s0, s1] = score[gg, s0, s1]
    for b in range(1, B):
        slot = 0 if use_chk else b
        _viterbi_step(
            n, b, slot, kind0, kind1, p0, p1, n0, n1, G, has_desc, S,
            E, X, V, par, desc, child_tracks, mark,
            lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay,
            cur0[b - 1], cur1[b - 1], tie, tie3, neg_guard, log_half, rev,
            lab0, lab1, tmpF0, tmpF1, tmpP, F0, F1, Pm, hp, TG, em, score, A, Bm, argA, argB, argC,
        )
        if use_chk and ((b + 1) % stride == 0) and (b + 1) < B:
            ci = (b + 1) // stride
            for gg in range(G):
                for s0 in range(n0):
                    for s1 in range(n1):
                        chk_score[ci, gg, s0, s1] = score[gg, s0, s1]

    best = NEG
    a0 = 0
    a1 = 0
    ag = 0
    for i0 in range(n0):
        s0 = n0 - 1 - i0 if rev else i0
        for i1 in range(n1):
            s1 = n1 - 1 - i1 if rev else i1
            for ig in range(G):
                g = G - 1 - ig if rev else ig
                val = score[g, s0, s1]
                keep = s0 == cur0[B - 1] and s1 == cur1[B - 1] and g == 0
                if val > best + tie or (abs(val - best) <= tie and keep):
                    best = val
                    a0 = s0
                    a1 = s1
                    ag = g
    path0 = np.empty(B, dtype=np.int32)
    path1 = np.empty(B, dtype=np.int32)
    gpath = np.empty(B, dtype=np.int32)
    s0, s1, g = a0, a1, ag
    if not use_chk:
        for b in range(B - 1, -1, -1):
            path0[b] = s0
            path1[b] = s1
            gpath[b] = g
            if b == 0:
                break
            h = 0 if G == 1 else argC[b, s0, s1, g]
            r1 = argB[b, h, s0, s1]
            r0 = argA[b, h, s0, r1]
            s0, s1, g = r0, r1, h
    else:
        for ci in range(n_chk - 1, -1, -1):
            seg_lo = ci * stride
            seg_hi = seg_lo + stride
            if seg_hi > B:
                seg_hi = B
            for gg in range(G):
                for i0 in range(n0):
                    for i1 in range(n1):
                        score[gg, i0, i1] = chk_score[ci, gg, i0, i1]
            b_start = 1 if seg_lo == 0 else seg_lo
            for b in range(b_start, seg_hi):
                _viterbi_step(
                    n, b, b - seg_lo, kind0, kind1, p0, p1, n0, n1, G, has_desc, S,
                    E, X, V, par, desc, child_tracks, mark,
                    lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay,
                    cur0[b - 1], cur1[b - 1], tie, tie3, neg_guard, log_half, rev,
                    lab0, lab1, tmpF0, tmpF1, tmpP, F0, F1, Pm, hp, TG, em, score, A, Bm, argA, argB, argC,
                )
            for b in range(seg_hi - 1, seg_lo - 1, -1):
                path0[b] = s0
                path1[b] = s1
                gpath[b] = g
                if b == 0:
                    break
                off = b - seg_lo
                h = 0 if G == 1 else argC[off, s0, s1, g]
                r1 = argB[off, h, s0, s1]
                r0 = argA[off, h, s0, r1]
                s0, s1, g = r0, r1, h
    return path0, path1, gpath, best


def _block_viterbi_core(
    n, kinds, parents, E, X, V, par, desc, child_tracks, mark, S,
    lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
    cur0, cur1, tie, rev, bstay, chk_budget,
):
    has_bstay = np.bool_(bstay is not None)
    bstay_arr = _EMPTY_F64_1 if bstay is None else ro_view(bstay)
    return _block_viterbi_core_kernel(
        n, kinds, parents, E, X, V, par, desc, child_tracks, mark, S,
        lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
        cur0, cur1, tie, rev, bstay_arr, has_bstay, chk_budget,
    )


def block_viterbi(
    n,
    kinds,
    parents,
    E,
    X,
    V,
    par,
    desc,
    child_tracks,
    mark,
    S,
    lstay,
    lmove,
    mstay,
    mmove,
    ain,
    astay,
    bout,
    init_copy,
    init_bottom,
    ldest,
    cur0,
    cur1,
    tie,
    rev,
    bstay=None,
):
    """Exact factorised max-product for one sample block: phase.block.viterbi.

    Tie rule:
    in each of the three stages the predecessor is scanned in
    ascending index order (descending when `rev`); with `best = NEG`, `arg = 0`, a candidate replaces the incumbent when
    `val > best + tie` or (`|val − best| <= tie` and the candidate is the slot's current state at bin b − 1 (`c0`/`c1`)
    and `arg` is not already it); stage 3's preferred predecessor is `h == g`. `best` is the **retained** argument's
    value, not the stage maximum (drift ≤ `tie` per stage, can chain across bins).
    At the last bin the scan over (s0, s1,
    g) (each index reversed when `rev`) keeps the earliest strict improvement beyond `tie`, and (cur0[B−1], cur1[B−1],
    g = 0) wins any tie. `tie` = `tie_quantum` 1e-9 nats; `NEG` = −1e300.

    Bin zero permits only gauge 0, even with children. Descendant scratch marks
    are cleared by subtree_terms at every call. Returns path0, path1, gpath and
    retained score; int16 source and int8 gauge back-pointers accommodate K30.
    This incumbent policy belongs here; quantised class policies are different.
    """
    has_bstay = np.bool_(bstay is not None)
    bstay_arr = _EMPTY_F64_1 if bstay is None else ro_view(bstay)
    return _block_viterbi_core_kernel(
        n, kinds, parents, E, X, V, par, desc, child_tracks, mark, S,
        lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
        cur0, cur1, tie, rev, bstay_arr, has_bstay, np.int64(_VITERBI_ARG_BUDGET_BYTES),
    )


@kernel(overloads=_OVERLOADS["_gadd"], cache=True, inline="always", nogil=True)
def _gadd(a, b, neg_guard):
    """Guarded log-space addition preventing overflow past NEG while preserving NaN."""
    if a <= neg_guard or b <= neg_guard:
        return NEG
    v = a + b
    if math.isnan(v):
        return v
    return v if v > neg_guard else NEG


@kernel(overloads=_OVERLOADS["_max_slot_fwd_1d"], cache=True, inline="always", nogil=True)
def _max_slot_fwd_1d(src, dst, kind, n_st, S, eb, lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard):
    """Exact O(n_st) pure max-product forward 1-axis slot contraction (no O(n_st^2) fallback)."""
    if kind == 0:
        r_max = np.int64(0)
        v_max = src[0]
        v_sec = NEG
        for r in range(1, n_st):
            v = src[r]
            if v > v_max:
                v_sec = v_max
                v_max = v
                r_max = r
            elif v > v_sec:
                v_sec = v
        for s in range(n_st):
            vs = _gadd(src[s], lstay[eb, s], neg_guard)
            vm = _gadd(v_sec if s == r_max else v_max, lmove[eb, s], neg_guard)
            dst[s] = vs if vs >= vm else vm
    else:
        r_fmax = np.int64(2)
        v_fmax = src[2]
        v_fsec = NEG
        for r in range(3, n_st):
            v = src[r]
            if v > v_fmax:
                v_fsec = v_fmax
                v_fmax = v
                r_fmax = r
            elif v > v_fsec:
                v_fsec = v
        sc0 = src[0]
        sc1 = src[1]
        v_copy = sc0 if sc0 >= sc1 else sc1
        v_exit = _gadd(v_fmax, l_exit, neg_guard)
        d0 = _gadd(sc0, c_stay, neg_guard)
        d0b = _gadd(sc1, c_swap, neg_guard)
        if d0b > d0:
            d0 = d0b
        dst[0] = d0 if d0 >= v_exit else v_exit
        d1 = _gadd(sc0, c_swap, neg_guard)
        d1b = _gadd(sc1, c_stay, neg_guard)
        if d1b > d1:
            d1 = d1b
        dst[1] = d1 if d1 >= v_exit else v_exit
        for lab in range(S):
            s = 2 + lab
            ve = _gadd(v_copy, _gadd(l_ain, ldest[lab], neg_guard), neg_guard)
            vs = _gadd(src[s], _gadd(l_bstay, lstay[eb, lab], neg_guard), neg_guard)
            vm = _gadd(v_fsec if s == r_fmax else v_fmax, _gadd(l_bstay, lmove[eb, lab], neg_guard), neg_guard)
            best = ve if ve >= vs else vs
            dst[s] = best if best >= vm else vm


@kernel(overloads=_OVERLOADS["_max_slot_bwd_1d"], cache=True, inline="always", nogil=True)
def _max_slot_bwd_1d(src, dst, kind, n_st, S, eb, lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard):
    """Exact O(n_st) pure max-product backward 1-axis slot contraction (no O(n_st^2) fallback)."""
    if kind == 0:
        s_max = np.int64(0)
        m_max = _gadd(lmove[eb, 0], src[0], neg_guard)
        m_sec = NEG
        for s in range(1, n_st):
            mv = _gadd(lmove[eb, s], src[s], neg_guard)
            if mv > m_max:
                m_sec = m_max
                m_max = mv
                s_max = s
            elif mv > m_sec:
                m_sec = mv
        for r in range(n_st):
            vs = _gadd(lstay[eb, r], src[r], neg_guard)
            vm = m_sec if r == s_max else m_max
            dst[r] = vs if vs >= vm else vm
    else:
        v_ent_max = NEG
        l_max = np.int64(0)
        m_max = NEG
        m_sec = NEG
        for lab in range(S):
            sv = src[2 + lab]
            ve = _gadd(_gadd(l_ain, ldest[lab], neg_guard), sv, neg_guard)
            if ve > v_ent_max:
                v_ent_max = ve
            mv = _gadd(_gadd(l_bstay, lmove[eb, lab], neg_guard), sv, neg_guard)
            if lab == 0 or mv > m_max:
                m_sec = m_max
                m_max = mv
                l_max = lab
            elif mv > m_sec:
                m_sec = mv
        s0 = src[0]
        s1 = src[1]
        d0 = _gadd(c_stay, s0, neg_guard)
        d0b = _gadd(c_swap, s1, neg_guard)
        if d0b > d0:
            d0 = d0b
        dst[0] = d0 if d0 >= v_ent_max else v_ent_max
        d1 = _gadd(c_swap, s0, neg_guard)
        d1b = _gadd(c_stay, s1, neg_guard)
        if d1b > d1:
            d1 = d1b
        dst[1] = d1 if d1 >= v_ent_max else v_ent_max
        v_exit = _gadd(l_exit, s0 if s0 >= s1 else s1, neg_guard)
        for lab in range(S):
            vs = _gadd(_gadd(l_bstay, lstay[eb, lab], neg_guard), src[2 + lab], neg_guard)
            vm = m_sec if lab == l_max else m_max
            best = v_exit if v_exit >= vs else vs
            dst[2 + lab] = best if best >= vm else vm


@kernel(overloads=_OVERLOADS["_pairing_fwd_step"], cache=True, nogil=True)
def _pairing_fwd_step(
    n, b, kind0, kind1, p0, p1, n0, n1, G, has_desc, S,
    E, X, V, par, desc, child_tracks, mark,
    lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay,
    cs, neg_guard, log_half,
    lab0, lab1, tmpF0, tmpF1, tmpP, TG, em, cur_score, A, Bm, out_pred,
):
    """Replay one validated forward max-product step at bin ``b >= 1``, writing ``out_pred`` and updating ``cur_score``."""
    for s0 in range(n0):
        lab0[s0] = slot_label(kind0, p0, s0, X, b)
    for s1 in range(n1):
        lab1[s1] = slot_label(kind1, p1, s1, X, b)
    if has_desc:
        for g in range(G):
            hpg = subtree_terms(n, b, g, E, X, V, par, desc, mark, tmpF0, tmpF1, tmpP)
            for s0 in range(n0):
                l0 = lab0[s0]
                f0 = tmpF0[l0]
                for s1 in range(n1):
                    l1 = lab1[s1]
                    e = _read_E(E, n, l0, l1, b) + f0 + tmpF1[l1]
                    if hpg:
                        e += tmpP[l0, l1]
                    em[g, s0, s1] = e if e > neg_guard else NEG
    else:
        for s0 in range(n0):
            l0 = lab0[s0]
            for s1 in range(n1):
                e = _read_E(E, n, l0, lab1[s1], b)
                em[0, s0, s1] = e if e > neg_guard else NEG
    eb = b - 1
    c_stay = astay[eb] + mstay[eb]
    c_swap = astay[eb] + mmove[eb]
    l_ain = ain[eb]
    l_exit = bout[eb] + log_half
    l_bstay = bstay[eb]
    for h in range(G):
        for r1 in range(n1):
            _max_slot_fwd_1d(
                cur_score[h, :, r1], A[h, :, r1], kind0, n0, S, eb,
                lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
            )
    for h in range(G):
        for s0 in range(n0):
            _max_slot_fwd_1d(
                A[h, s0], Bm[h, s0], kind1, n1, S, eb,
                lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
            )
    if G == 1:
        for s0 in range(n0):
            for s1 in range(n1):
                pv = Bm[0, s0, s1]
                out_pred[0, s0, s1] = pv
                cur_score[0, s0, s1] = _gadd(pv, _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
    else:
        for h in range(2):
            for g in range(2):
                TG[h, g] = gauge_children_terms(b, h, g, V, child_tracks, mstay, mmove)
        t00, t01 = TG[0, 0], TG[0, 1]
        t10, t11 = TG[1, 0], TG[1, 1]
        for s0 in range(n0):
            for s1 in range(n1):
                bm0 = Bm[0, s0, s1]
                bm1 = Bm[1, s0, s1]
                q0a = _gadd(bm0, t00, neg_guard)
                q0b = _gadd(bm1, t10, neg_guard)
                p_0 = q0a if q0a >= q0b else q0b
                q1a = _gadd(bm0, t01, neg_guard)
                q1b = _gadd(bm1, t11, neg_guard)
                p_1 = q1a if q1a >= q1b else q1b
                out_pred[0, s0, s1] = p_0
                out_pred[1, s0, s1] = p_1
                cur_score[0, s0, s1] = _gadd(p_0, _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
                cur_score[1, s0, s1] = _gadd(p_1, _gadd(em[1, s0, s1], -cs, neg_guard), neg_guard)


@kernel(overloads=_OVERLOADS["_pairing_child_scores_core_kernel"], cache=True, nogil=True)
def _pairing_child_scores_core_kernel(
    n,
    kinds,
    parents,
    swap0,
    swap1,
    cands,
    E,
    X,
    V,
    par,
    desc,
    child_tracks,
    mark,
    S,
    lstay,
    lmove,
    mstay,
    mmove,
    ain,
    astay,
    bout,
    init_copy,
    init_bottom,
    ldest,
    cur0,
    cur1,
    bstay,
    chk_budget,
):
    """Exact pure max-product suffix-swap deltas with ``O(sqrt(B))`` forward checkpointing above ``chk_budget``."""
    n_cands = len(cands)
    deltas = np.zeros(n_cands, dtype=np.float64)
    valid = np.zeros(n_cands, dtype=np.bool_)
    if n_cands == 0:
        return deltas, valid
    B = E.shape[3]
    first_cand = cands[0]
    last_cand = cands[n_cands - 1]
    if first_cand <= 0 or last_cand >= B:
        return deltas, valid
    for i in range(1, n_cands):
        if cands[i] <= cands[i - 1]:
            return deltas, valid
    kind0 = kinds[0]
    kind1 = kinds[1]
    p0 = parents[0]
    p1 = parents[1]
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = 2 if len(child_tracks) > 0 else 1
    has_desc = len(desc) > 0
    neg_guard = NEG * 0.5
    fin_lim = 1.0e100
    log_half = math.log(0.5)
    use_chk = last_cand >= 4 and chk_budget > 0 and (n_cands * G * n0 * n1 * 8 > chk_budget)
    stride = int(math.sqrt(float(last_cand + 1))) if use_chk else 1
    if use_chk and stride < 2:
        stride = 2
    n_chk = (last_cand + stride) // stride if use_chk else 0
    score = np.full((G, n0, n1), NEG, dtype=np.float64)
    pred = np.full((G, n0, n1), NEG, dtype=np.float64)
    em = np.empty((G, n0, n1), dtype=np.float64)
    A = np.empty((G, n0, n1), dtype=np.float64)
    Bm = np.empty((G, n0, n1), dtype=np.float64)
    fwd_pred = np.empty((1, 1, 1, 1), dtype=np.float64) if use_chk else np.empty((n_cands, G, n0, n1), dtype=np.float64)
    chk_score = np.empty((n_chk, G, n0, n1), dtype=np.float64) if use_chk else np.empty((0, 0, 0, 0), dtype=np.float64)
    seg_pred = np.empty((stride, G, n0, n1), dtype=np.float64) if use_chk else np.empty((0, 0, 0, 0), dtype=np.float64)
    f_score = np.empty((G, n0, n1), dtype=np.float64) if use_chk else np.empty((0, 0, 0), dtype=np.float64)
    cur_step = np.zeros(B, dtype=np.float64)
    TG = np.zeros((2, 2), dtype=np.float64)
    tmpF0 = np.zeros(S, dtype=np.float64)
    tmpF1 = np.zeros(S, dtype=np.float64)
    tmpP = np.zeros((S, S), dtype=np.float64)
    lab0 = np.empty(n0, dtype=np.int64)
    lab1 = np.empty(n1, dtype=np.int64)
    ci = np.int64(0)
    # Forward pass (0 .. B - 1): populates fwd_pred (or chk_score) and cur_step across all bins.
    for b in range(B):
        for s0 in range(n0):
            lab0[s0] = slot_label(kind0, p0, s0, X, b)
        for s1 in range(n1):
            lab1[s1] = slot_label(kind1, p1, s1, X, b)
        if b <= last_cand:
            if has_desc:
                for g in range(G):
                    hpg = subtree_terms(n, b, g, E, X, V, par, desc, mark, tmpF0, tmpF1, tmpP)
                    for s0 in range(n0):
                        l0 = lab0[s0]
                        f0 = tmpF0[l0]
                        for s1 in range(n1):
                            l1 = lab1[s1]
                            e = _read_E(E, n, l0, l1, b) + f0 + tmpF1[l1]
                            if hpg:
                                e += tmpP[l0, l1]
                            if math.isnan(e) or math.isinf(e):
                                return deltas, valid
                            em[g, s0, s1] = e if e > neg_guard else NEG
            else:
                for s0 in range(n0):
                    l0 = lab0[s0]
                    for s1 in range(n1):
                        e = _read_E(E, n, l0, lab1[s1], b)
                        if math.isnan(e) or math.isinf(e):
                            return deltas, valid
                        em[0, s0, s1] = e if e > neg_guard else NEG
        if b == 0:
            i0c = slot_init(kind0, np.int64(cur0[0]), init_copy, init_bottom, ldest)
            i1c = slot_init(kind1, np.int64(cur1[0]), init_copy, init_bottom, ldest)
            cs = _gadd(_gadd(i0c, i1c, neg_guard), em[0, cur0[0], cur1[0]], neg_guard)
            if not math.isfinite(cs) or abs(cs) >= fin_lim:
                return deltas, valid
            cur_step[0] = cs
            for s0 in range(n0):
                i0 = slot_init(kind0, s0, init_copy, init_bottom, ldest)
                for s1 in range(n1):
                    i1 = slot_init(kind1, s1, init_copy, init_bottom, ldest)
                    score[0, s0, s1] = _gadd(
                        _gadd(_gadd(i0, i1, neg_guard), em[0, s0, s1], neg_guard), -cs, neg_guard
                    )
                    if G == 2:
                        score[1, s0, s1] = NEG
            if use_chk:
                for gg in range(G):
                    for s0 in range(n0):
                        for s1 in range(n1):
                            chk_score[0, gg, s0, s1] = score[gg, s0, s1]
            continue
        eb = b - 1
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        l_bstay = bstay[eb]
        if G == 2:
            for h in range(2):
                for g in range(2):
                    tv = gauge_children_terms(b, h, g, V, child_tracks, mstay, mmove)
                    if math.isnan(tv) or math.isinf(tv):
                        return deltas, valid
                    TG[h, g] = tv
        t0c = _slot_log_transition_kernel(
            kind0, np.int64(cur0[eb]), np.int64(cur0[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest,
            bstay, np.bool_(True),
        )
        t1c = _slot_log_transition_kernel(
            kind1, np.int64(cur1[eb]), np.int64(cur1[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest,
            bstay, np.bool_(True),
        )
        if b <= last_cand:
            ec = em[0, cur0[b], cur1[b]]
        else:
            l0c = lab0[cur0[b]]
            l1c = lab1[cur1[b]]
            ec = _read_E(E, n, l0c, l1c, b)
            if has_desc:
                hpg = subtree_terms(n, b, np.int64(0), E, X, V, par, desc, mark, tmpF0, tmpF1, tmpP)
                ec += tmpF0[l0c] + tmpF1[l1c]
                if hpg:
                    ec += tmpP[l0c, l1c]
            if math.isnan(ec) or math.isinf(ec):
                return deltas, valid
            if ec <= neg_guard:
                ec = NEG
        cs = _gadd(_gadd(_gadd(t0c, t1c, neg_guard), TG[0, 0] if G == 2 else 0.0, neg_guard), ec, neg_guard)
        if not math.isfinite(cs) or abs(cs) >= fin_lim:
            return deltas, valid
        cur_step[b] = cs
        if b > last_cand:
            continue
        for h in range(G):
            for r1 in range(n1):
                _max_slot_fwd_1d(
                    score[h, :, r1], A[h, :, r1], kind0, n0, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        for h in range(G):
            for s0 in range(n0):
                _max_slot_fwd_1d(
                    A[h, s0], Bm[h, s0], kind1, n1, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    pv = Bm[0, s0, s1]
                    pred[0, s0, s1] = pv
                    score[0, s0, s1] = _gadd(pv, _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
        else:
            t00, t01 = TG[0, 0], TG[0, 1]
            t10, t11 = TG[1, 0], TG[1, 1]
            for s0 in range(n0):
                for s1 in range(n1):
                    bm0 = Bm[0, s0, s1]
                    bm1 = Bm[1, s0, s1]
                    q0a = _gadd(bm0, t00, neg_guard)
                    q0b = _gadd(bm1, t10, neg_guard)
                    p_0 = q0a if q0a >= q0b else q0b
                    q1a = _gadd(bm0, t01, neg_guard)
                    q1b = _gadd(bm1, t11, neg_guard)
                    p_1 = q1a if q1a >= q1b else q1b
                    pred[0, s0, s1] = p_0
                    pred[1, s0, s1] = p_1
                    score[0, s0, s1] = _gadd(p_0, _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
                    score[1, s0, s1] = _gadd(p_1, _gadd(em[1, s0, s1], -cs, neg_guard), neg_guard)
        if not use_chk and ci < n_cands and b == cands[ci]:
            for g in range(G):
                for s0 in range(n0):
                    for s1 in range(n1):
                        fwd_pred[ci, g, s0, s1] = pred[g, s0, s1]
            ci += 1
        elif use_chk and ((b + 1) % stride == 0) and (b + 1) <= last_cand:
            c_idx = (b + 1) // stride
            for gg in range(G):
                for s0 in range(n0):
                    for s1 in range(n1):
                        chk_score[c_idx, gg, s0, s1] = score[gg, s0, s1]

    # Backward pass (B - 1 .. first_cand): reuses score as beta and pred as beta_inc.
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                score[g, s0, s1] = 0.0
    ci = n_cands - 1
    cur_seg_ci = np.int64(-1)
    for b in range(B - 1, first_cand - 1, -1):
        for s0 in range(n0):
            lab0[s0] = slot_label(kind0, p0, s0, X, b)
        for s1 in range(n1):
            lab1[s1] = slot_label(kind1, p1, s1, X, b)
        cs = cur_step[b]
        if has_desc:
            for g in range(G):
                hpg = subtree_terms(n, b, g, E, X, V, par, desc, mark, tmpF0, tmpF1, tmpP)
                for s0 in range(n0):
                    l0 = lab0[s0]
                    f0 = tmpF0[l0]
                    for s1 in range(n1):
                        l1 = lab1[s1]
                        e = _read_E(E, n, l0, l1, b) + f0 + tmpF1[l1]
                        if hpg:
                            e += tmpP[l0, l1]
                        if math.isnan(e) or math.isinf(e):
                            return deltas, valid
                        ev = _gadd(e if e > neg_guard else NEG, -cs, neg_guard)
                        pred[g, s0, s1] = _gadd(score[g, s0, s1], ev, neg_guard)
        else:
            for s0 in range(n0):
                l0 = lab0[s0]
                for s1 in range(n1):
                    e = _read_E(E, n, l0, lab1[s1], b)
                    if math.isnan(e) or math.isinf(e):
                        return deltas, valid
                    ev = _gadd(e if e > neg_guard else NEG, -cs, neg_guard)
                    pred[0, s0, s1] = _gadd(score[0, s0, s1], ev, neg_guard)
        if ci >= 0 and b == cands[ci]:
            if use_chk:
                need_ci = b // stride
                if need_ci != cur_seg_ci:
                    seg_lo = need_ci * stride
                    seg_hi = seg_lo + stride
                    if seg_hi > last_cand + 1:
                        seg_hi = last_cand + 1
                    for gg in range(G):
                        for i0 in range(n0):
                            for i1 in range(n1):
                                f_score[gg, i0, i1] = chk_score[need_ci, gg, i0, i1]
                    bk_start = 1 if seg_lo == 0 else seg_lo
                    for bk in range(bk_start, seg_hi):
                        _pairing_fwd_step(
                            n, bk, kind0, kind1, p0, p1, n0, n1, G, has_desc, S,
                            E, X, V, par, desc, child_tracks, mark,
                            lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay,
                            cur_step[bk], neg_guard, log_half,
                            lab0, lab1, tmpF0, tmpF1, tmpP, TG, em, f_score, A, Bm, seg_pred[bk - seg_lo],
                        )
                    cur_seg_ci = need_ci
                fp_slice = seg_pred[b - cur_seg_ci * stride]
            else:
                fp_slice = fwd_pred[ci]
            best = NEG
            for g in range(G):
                for s0 in range(n0):
                    t0 = (s0 ^ 1) if (swap0 and s0 < 2) else s0
                    for s1 in range(n1):
                        t1 = (s1 ^ 1) if (swap1 and s1 < 2) else s1
                        val = _gadd(fp_slice[g, t0, t1], pred[g, s0, s1], neg_guard)
                        if val > best:
                            best = val
            if math.isfinite(best) and abs(best) < fin_lim:
                deltas[ci] = best
                valid[ci] = True
            ci -= 1
        if b == first_cand:
            break
        eb = b - 1
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        l_bstay = bstay[eb]
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    Bm[0, s0, s1] = pred[0, s0, s1]
        else:
            z0 = np.int64(0)
            z1 = np.int64(1)
            t00 = gauge_children_terms(b, z0, z0, V, child_tracks, mstay, mmove)
            t01 = gauge_children_terms(b, z0, z1, V, child_tracks, mstay, mmove)
            t10 = gauge_children_terms(b, z1, z0, V, child_tracks, mstay, mmove)
            t11 = gauge_children_terms(b, z1, z1, V, child_tracks, mstay, mmove)
            for s0 in range(n0):
                for s1 in range(n1):
                    bi0 = pred[0, s0, s1]
                    bi1 = pred[1, s0, s1]
                    q0a = _gadd(t00, bi0, neg_guard)
                    q0b = _gadd(t01, bi1, neg_guard)
                    Bm[0, s0, s1] = q0a if q0a >= q0b else q0b
                    q1a = _gadd(t10, bi0, neg_guard)
                    q1b = _gadd(t11, bi1, neg_guard)
                    Bm[1, s0, s1] = q1a if q1a >= q1b else q1b
        for h in range(G):
            for s0 in range(n0):
                _max_slot_bwd_1d(
                    Bm[h, s0], A[h, s0], kind1, n1, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        for h in range(G):
            for r1 in range(n1):
                _max_slot_bwd_1d(
                    A[h, :, r1], score[h, :, r1], kind0, n0, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
    return deltas, valid


@kernel(overloads=_OVERLOADS["_gauge_children_splice"], cache=True, nogil=True)
def _gauge_children_splice(b, g0, g1, V_pre, V_suf, child_tracks, mstay, mmove):
    """Gauge transition across edge (b - 1, b) reading b - 1 from V_pre and b from V_suf."""
    total = 0.0
    for i in range(len(child_tracks)):
        t = child_tracks[i]
        c = t // 2
        k = t % 2
        v0 = V_pre[c, k, b - 1]
        v1 = V_suf[c, k, b]
        if v0 > 1 or v1 > 1:
            continue
        total += mstay[b - 1] if (v0 ^ g0) == (v1 ^ g1) else mmove[b - 1]
    return total


@kernel(overloads=_OVERLOADS["_pairing_child_scores_splice_kernel"], cache=True, nogil=True)
def _pairing_child_scores_splice_kernel(
    n,
    kinds,
    parents,
    cands,
    E,
    X_pre,
    V_pre,
    X_suf,
    V_suf,
    par,
    desc,
    child_tracks,
    mark,
    S,
    lstay,
    lmove,
    mstay,
    mmove,
    ain,
    astay,
    bout,
    init_copy,
    init_bottom,
    ldest,
    cur0_pre,
    cur1_pre,
    cur0_suf,
    cur1_suf,
    sw0,
    sw1,
    swg,
    check_splice,
    gap_tol,
    match_tol_cap,
    bstay,
    chk_budget,
):
    """Exact pure max-product block gain for splicing prefix (X_pre, V_pre)[:j] with suffix (X_suf, V_suf)[j:].

    Returns ``(deltas float64[C], valid bool[C], splice_ok bool[C])``. When ``check_splice`` is True,
    ``splice_ok[ci]`` certifies that the spliced path ``(cur_pre[:j], sw[j:])`` matches the exact maximum
    within tight float rounding (capped by ``match_tol_cap < tie_quantum``) and beats every alternative state
    at bin ``j`` by strictly more than ``gap_tol``, guaranteeing that applying ``n`` produces
    ``(X_pre[:j], X_next[j:])`` for subsequent overlapping siblings.
    """
    n_cands = len(cands)
    deltas = np.zeros(n_cands, dtype=np.float64)
    valid = np.zeros(n_cands, dtype=np.bool_)
    splice_ok = np.ones(n_cands, dtype=np.bool_)
    if n_cands == 0:
        return deltas, valid, splice_ok
    B = E.shape[3]
    first_cand = cands[0]
    last_cand = cands[n_cands - 1]
    if first_cand <= 0 or last_cand >= B:
        return deltas, valid, splice_ok
    for i in range(1, n_cands):
        if cands[i] <= cands[i - 1]:
            return deltas, valid, splice_ok
    kind0 = kinds[0]
    kind1 = kinds[1]
    p0 = parents[0]
    p1 = parents[1]
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = 2 if len(child_tracks) > 0 else 1
    has_desc = len(desc) > 0
    neg_guard = NEG * 0.5
    fin_lim = 1.0e100
    log_half = math.log(0.5)
    use_chk = last_cand >= 4 and chk_budget > 0 and (n_cands * G * n0 * n1 * 8 > chk_budget)
    stride = int(math.sqrt(float(last_cand + 1))) if use_chk else 1
    if use_chk and stride < 2:
        stride = 2
    n_chk = (last_cand + stride) // stride if use_chk else 0
    score = np.full((G, n0, n1), NEG, dtype=np.float64)
    pred = np.full((G, n0, n1), NEG, dtype=np.float64)
    em = np.empty((G, n0, n1), dtype=np.float64)
    A = np.empty((G, n0, n1), dtype=np.float64)
    Bm = np.empty((G, n0, n1), dtype=np.float64)
    fwd_pred = np.empty((1, 1, 1, 1), dtype=np.float64) if use_chk else np.empty((n_cands, G, n0, n1), dtype=np.float64)
    chk_score = np.empty((n_chk, G, n0, n1), dtype=np.float64) if use_chk else np.empty((0, 0, 0, 0), dtype=np.float64)
    seg_pred = np.empty((stride, G, n0, n1), dtype=np.float64) if use_chk else np.empty((0, 0, 0, 0), dtype=np.float64)
    f_score = np.empty((G, n0, n1), dtype=np.float64) if use_chk else np.empty((0, 0, 0), dtype=np.float64)
    cur_step_pre = np.zeros(last_cand + 1, dtype=np.float64)
    TG = np.zeros((2, 2), dtype=np.float64)
    tmpF0 = np.zeros(S, dtype=np.float64)
    tmpF1 = np.zeros(S, dtype=np.float64)
    tmpP = np.zeros((S, S), dtype=np.float64)
    lab0 = np.empty(n0, dtype=np.int64)
    lab1 = np.empty(n1, dtype=np.int64)
    ci = np.int64(0)
    # Forward pass (0 .. last_cand) on (X_pre, V_pre).
    for b in range(last_cand + 1):
        for s0 in range(n0):
            lab0[s0] = slot_label(kind0, p0, s0, X_pre, b)
        for s1 in range(n1):
            lab1[s1] = slot_label(kind1, p1, s1, X_pre, b)
        if has_desc:
            for g in range(G):
                hpg = subtree_terms(n, b, g, E, X_pre, V_pre, par, desc, mark, tmpF0, tmpF1, tmpP)
                for s0 in range(n0):
                    l0 = lab0[s0]
                    f0 = tmpF0[l0]
                    for s1 in range(n1):
                        l1 = lab1[s1]
                        e = _read_E(E, n, l0, l1, b) + f0 + tmpF1[l1]
                        if hpg:
                            e += tmpP[l0, l1]
                        if math.isnan(e) or math.isinf(e):
                            return deltas, valid, splice_ok
                        em[g, s0, s1] = e if e > neg_guard else NEG
        else:
            for s0 in range(n0):
                l0 = lab0[s0]
                for s1 in range(n1):
                    e = _read_E(E, n, l0, lab1[s1], b)
                    if math.isnan(e) or math.isinf(e):
                        return deltas, valid, splice_ok
                    em[0, s0, s1] = e if e > neg_guard else NEG
        if b == 0:
            i0c = slot_init(kind0, np.int64(cur0_pre[0]), init_copy, init_bottom, ldest)
            i1c = slot_init(kind1, np.int64(cur1_pre[0]), init_copy, init_bottom, ldest)
            cs = _gadd(_gadd(i0c, i1c, neg_guard), em[0, cur0_pre[0], cur1_pre[0]], neg_guard)
            if not math.isfinite(cs) or abs(cs) >= fin_lim:
                return deltas, valid, splice_ok
            cur_step_pre[0] = cs
            for s0 in range(n0):
                i0 = slot_init(kind0, s0, init_copy, init_bottom, ldest)
                for s1 in range(n1):
                    i1 = slot_init(kind1, s1, init_copy, init_bottom, ldest)
                    score[0, s0, s1] = _gadd(
                        _gadd(_gadd(i0, i1, neg_guard), em[0, s0, s1], neg_guard), -cs, neg_guard
                    )
                    if G == 2:
                        score[1, s0, s1] = NEG
            if use_chk:
                for gg in range(G):
                    for s0 in range(n0):
                        for s1 in range(n1):
                            chk_score[0, gg, s0, s1] = score[gg, s0, s1]
            continue
        eb = b - 1
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        l_bstay = bstay[eb]
        if G == 2:
            for h in range(2):
                for g in range(2):
                    tv = gauge_children_terms(b, h, g, V_pre, child_tracks, mstay, mmove)
                    if math.isnan(tv) or math.isinf(tv):
                        return deltas, valid, splice_ok
                    TG[h, g] = tv
        t0c = _slot_log_transition_kernel(
            kind0, np.int64(cur0_pre[eb]), np.int64(cur0_pre[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
            ldest, bstay, np.bool_(True),
        )
        t1c = _slot_log_transition_kernel(
            kind1, np.int64(cur1_pre[eb]), np.int64(cur1_pre[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
            ldest, bstay, np.bool_(True),
        )
        cs = _gadd(_gadd(_gadd(t0c, t1c, neg_guard), TG[0, 0] if G == 2 else 0.0, neg_guard), em[0, cur0_pre[b], cur1_pre[b]], neg_guard)
        if not math.isfinite(cs) or abs(cs) >= fin_lim:
            return deltas, valid, splice_ok
        cur_step_pre[b] = cs
        for h in range(G):
            for r1 in range(n1):
                _max_slot_fwd_1d(
                    score[h, :, r1], A[h, :, r1], kind0, n0, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        for h in range(G):
            for s0 in range(n0):
                _max_slot_fwd_1d(
                    A[h, s0], Bm[h, s0], kind1, n1, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    pv = Bm[0, s0, s1]
                    pred[0, s0, s1] = pv
                    score[0, s0, s1] = _gadd(pv, _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
        else:
            t00, t01 = TG[0, 0], TG[0, 1]
            t10, t11 = TG[1, 0], TG[1, 1]
            for s0 in range(n0):
                for s1 in range(n1):
                    bm0 = Bm[0, s0, s1]
                    bm1 = Bm[1, s0, s1]
                    q0a = _gadd(bm0, t00, neg_guard)
                    q0b = _gadd(bm1, t10, neg_guard)
                    p_0 = q0a if q0a >= q0b else q0b
                    q1a = _gadd(bm0, t01, neg_guard)
                    q1b = _gadd(bm1, t11, neg_guard)
                    p_1 = q1a if q1a >= q1b else q1b
                    pred[0, s0, s1] = p_0
                    pred[1, s0, s1] = p_1
                    score[0, s0, s1] = _gadd(p_0, _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
                    score[1, s0, s1] = _gadd(p_1, _gadd(em[1, s0, s1], -cs, neg_guard), neg_guard)
        if not use_chk and ci < n_cands and b == cands[ci]:
            for g in range(G):
                for s0 in range(n0):
                    for s1 in range(n1):
                        fwd_pred[ci, g, s0, s1] = pred[g, s0, s1]
            ci += 1
        elif use_chk and ((b + 1) % stride == 0) and (b + 1) <= last_cand:
            c_idx = (b + 1) // stride
            for gg in range(G):
                for s0 in range(n0):
                    for s1 in range(n1):
                        chk_score[c_idx, gg, s0, s1] = score[gg, s0, s1]

    # Backward pass (B - 1 .. first_cand) on (X_suf, V_suf).
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                score[g, s0, s1] = 0.0
    ci = n_cands - 1
    cur_seg_ci = np.int64(-1)
    sw_suf_delta = 0.0
    sw_fin_ok = True
    z0 = np.int64(0)
    z1 = np.int64(1)
    for b in range(B - 1, first_cand - 1, -1):
        for s0 in range(n0):
            lab0[s0] = slot_label(kind0, p0, s0, X_suf, b)
        for s1 in range(n1):
            lab1[s1] = slot_label(kind1, p1, s1, X_suf, b)
        eb = b - 1
        t0c_suf = _slot_log_transition_kernel(
            kind0, np.int64(cur0_suf[eb]), np.int64(cur0_suf[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
            ldest, bstay, np.bool_(True),
        )
        t1c_suf = _slot_log_transition_kernel(
            kind1, np.int64(cur1_suf[eb]), np.int64(cur1_suf[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
            ldest, bstay, np.bool_(True),
        )
        if G == 2:
            t00 = gauge_children_terms(b, z0, z0, V_suf, child_tracks, mstay, mmove)
            t01 = gauge_children_terms(b, z0, z1, V_suf, child_tracks, mstay, mmove)
            t10 = gauge_children_terms(b, z1, z0, V_suf, child_tracks, mstay, mmove)
            t11 = gauge_children_terms(b, z1, z1, V_suf, child_tracks, mstay, mmove)
            if math.isnan(t00) or math.isinf(t00) or math.isnan(t01) or math.isinf(t01) or math.isnan(t10) or math.isinf(t10) or math.isnan(t11) or math.isinf(t11):
                return deltas, valid, splice_ok
            t_cur_suf = _gadd(_gadd(t0c_suf, t1c_suf, neg_guard), t00, neg_guard)
        else:
            t00 = t01 = t10 = t11 = 0.0
            t_cur_suf = _gadd(t0c_suf, t1c_suf, neg_guard)
        if has_desc:
            for g in range(G):
                hpg = subtree_terms(n, b, g, E, X_suf, V_suf, par, desc, mark, tmpF0, tmpF1, tmpP)
                for s0 in range(n0):
                    l0 = lab0[s0]
                    f0 = tmpF0[l0]
                    for s1 in range(n1):
                        l1 = lab1[s1]
                        e = _read_E(E, n, l0, l1, b) + f0 + tmpF1[l1]
                        if hpg:
                            e += tmpP[l0, l1]
                        if math.isnan(e) or math.isinf(e):
                            return deltas, valid, splice_ok
                        em[g, s0, s1] = e if e > neg_guard else NEG
        else:
            for s0 in range(n0):
                l0 = lab0[s0]
                for s1 in range(n1):
                    e = _read_E(E, n, l0, lab1[s1], b)
                    if math.isnan(e) or math.isinf(e):
                        return deltas, valid, splice_ok
                    em[0, s0, s1] = e if e > neg_guard else NEG
        cs = _gadd(t_cur_suf, em[0, cur0_suf[b], cur1_suf[b]], neg_guard)
        if not math.isfinite(cs) or abs(cs) >= fin_lim:
            return deltas, valid, splice_ok
        for g in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    ev = _gadd(em[g, s0, s1], -cs, neg_guard)
                    pred[g, s0, s1] = _gadd(score[g, s0, s1], ev, neg_guard)
        t_sw_b = 0.0
        if check_splice and sw_fin_ok:
            s0_p = np.int64(sw0[eb])
            s0_c = np.int64(sw0[b])
            s1_p = np.int64(sw1[eb])
            s1_c = np.int64(sw1[b])
            g_p = np.int64(swg[eb]) if G == 2 else z0
            g_c = np.int64(swg[b]) if G == 2 else z0
            t0_sw = _slot_log_transition_kernel(
                kind0, s0_p, s0_c, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True),
            )
            t1_sw = _slot_log_transition_kernel(
                kind1, s1_p, s1_c, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True),
            )
            tg_sw = 0.0
            if G == 2:
                tg_sw = (t00 if g_c == 0 else t01) if g_p == 0 else (t10 if g_c == 0 else t11)
            t_sw_b = _gadd(_gadd(t0_sw, t1_sw, neg_guard), tg_sw, neg_guard)
            sw_step = _gadd(t_sw_b, em[g_c, s0_c, s1_c], neg_guard)
            if not math.isfinite(sw_step) or abs(sw_step) >= fin_lim or abs(t_sw_b) >= fin_lim:
                sw_fin_ok = False
            else:
                sw_suf_delta += sw_step - cs
        if ci >= 0 and b == cands[ci]:
            if use_chk:
                need_ci = b // stride
                if need_ci != cur_seg_ci:
                    seg_lo = need_ci * stride
                    seg_hi = seg_lo + stride
                    if seg_hi > last_cand + 1:
                        seg_hi = last_cand + 1
                    for gg in range(G):
                        for i0 in range(n0):
                            for i1 in range(n1):
                                f_score[gg, i0, i1] = chk_score[need_ci, gg, i0, i1]
                    bk_start = 1 if seg_lo == 0 else seg_lo
                    for bk in range(bk_start, seg_hi):
                        _pairing_fwd_step(
                            n, bk, kind0, kind1, p0, p1, n0, n1, G, has_desc, S,
                            E, X_pre, V_pre, par, desc, child_tracks, mark,
                            lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay,
                            cur_step_pre[bk], neg_guard, log_half,
                            lab0, lab1, tmpF0, tmpF1, tmpP, TG, em, f_score, A, Bm, seg_pred[bk - seg_lo],
                        )
                    cur_seg_ci = need_ci
                fp_slice = seg_pred[b - cur_seg_ci * stride]
            else:
                fp_slice = fwd_pred[ci]
            best = NEG
            best_other = NEG
            sw_g_j = np.int64(swg[b]) if (check_splice and G == 2) else z0
            sw_0_j = np.int64(sw0[b]) if check_splice else z0
            sw_1_j = np.int64(sw1[b]) if check_splice else z0
            for g in range(G):
                for s0 in range(n0):
                    for s1 in range(n1):
                        val = _gadd(fp_slice[g, s0, s1], pred[g, s0, s1], neg_guard)
                        if val > best:
                            best = val
                        if check_splice and (g != sw_g_j or s0 != sw_0_j or s1 != sw_1_j):
                            if val > best_other:
                                best_other = val
            t0_os = _slot_log_transition_kernel(
                kind0, np.int64(cur0_pre[eb]), np.int64(cur0_suf[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
                ldest, bstay, np.bool_(True),
            )
            t1_os = _slot_log_transition_kernel(
                kind1, np.int64(cur1_pre[eb]), np.int64(cur1_suf[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
                ldest, bstay, np.bool_(True),
            )
            tg_os = _gauge_children_splice(b, z0, z0, V_pre, V_suf, child_tracks, mstay, mmove) if G == 2 else 0.0
            t_orig_to_suf = _gadd(_gadd(t0_os, t1_os, neg_guard), tg_os, neg_guard)
            if math.isfinite(best) and abs(best) < fin_lim and math.isfinite(t_orig_to_suf) and abs(t_orig_to_suf) < fin_lim:
                deltas[ci] = best + (t_cur_suf - t_orig_to_suf)
                valid[ci] = True
                if check_splice:
                    if not sw_fin_ok:
                        splice_ok[ci] = False
                    else:
                        t0_ow = _slot_log_transition_kernel(
                            kind0, np.int64(cur0_pre[eb]), sw_0_j, b, lstay, lmove, mstay, mmove, ain, astay, bout,
                            ldest, bstay, np.bool_(True),
                        )
                        t1_ow = _slot_log_transition_kernel(
                            kind1, np.int64(cur1_pre[eb]), sw_1_j, b, lstay, lmove, mstay, mmove, ain, astay, bout,
                            ldest, bstay, np.bool_(True),
                        )
                        tg_ow = _gauge_children_splice(b, z0, sw_g_j, V_pre, V_suf, child_tracks, mstay, mmove) if G == 2 else 0.0
                        t_orig_to_sw = _gadd(_gadd(t0_ow, t1_ow, neg_guard), tg_ow, neg_guard)
                        if math.isfinite(t_orig_to_sw) and abs(t_orig_to_sw) < fin_lim:
                            splice_val = (t_orig_to_sw - t_sw_b) + sw_suf_delta
                            round_tol = 1e-12 * float(B) * (1.0 + abs(best))
                            if round_tol < 1e-12:
                                round_tol = 1e-12
                            mtol = round_tol if (match_tol_cap <= 0.0 or round_tol < match_tol_cap) else match_tol_cap
                            if mtol > gap_tol:
                                mtol = gap_tol
                            splice_ok[ci] = (abs(best - splice_val) <= mtol) and (best_other < best - gap_tol)
                        else:
                            splice_ok[ci] = False
            else:
                splice_ok[ci] = False
            ci -= 1
        if b == first_cand:
            break
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        l_bstay = bstay[eb]
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    Bm[0, s0, s1] = pred[0, s0, s1]
        else:
            for s0 in range(n0):
                for s1 in range(n1):
                    bi0 = pred[0, s0, s1]
                    bi1 = pred[1, s0, s1]
                    q0a = _gadd(t00, bi0, neg_guard)
                    q0b = _gadd(t01, bi1, neg_guard)
                    Bm[0, s0, s1] = q0a if q0a >= q0b else q0b
                    q1a = _gadd(t10, bi0, neg_guard)
                    q1b = _gadd(t11, bi1, neg_guard)
                    Bm[1, s0, s1] = q1a if q1a >= q1b else q1b
        for h in range(G):
            for s0 in range(n0):
                _max_slot_bwd_1d(
                    Bm[h, s0], A[h, s0], kind1, n1, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        for h in range(G):
            for r1 in range(n1):
                _max_slot_bwd_1d(
                    A[h, :, r1], score[h, :, r1], kind0, n0, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
    return deltas, valid, splice_ok


def pairing_child_scores_splice(
    n,
    kinds,
    parents,
    cands,
    E,
    X_pre,
    V_pre,
    X_suf,
    V_suf,
    par,
    desc,
    child_tracks,
    mark,
    S,
    lstay,
    lmove,
    mstay,
    mmove,
    ain,
    astay,
    bout,
    init_copy,
    init_bottom,
    ldest,
    cur0_pre,
    cur1_pre,
    cur0_suf,
    cur1_suf,
    sw0,
    sw1,
    swg,
    check_splice,
    splice_tol,
    bstay,
    match_tol_cap=5e-10,
):
    """Exact pure max-product splice deltas for overlapping descendants across candidate edges ``cands``."""
    return _pairing_child_scores_splice_kernel(
        n, kinds, parents, cands, E, X_pre, V_pre, X_suf, V_suf, par, desc, child_tracks, mark, S,
        lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
        cur0_pre, cur1_pre, cur0_suf, cur1_suf, sw0, sw1, swg, np.bool_(check_splice),
        float(splice_tol), float(match_tol_cap),
        ro_view(bstay), np.int64(_VITERBI_ARG_BUDGET_BYTES),
    )


@kernel(overloads=_OVERLOADS["_overlap_tables_kernel"], cache=True, nogil=True)
def _overlap_tables_kernel(
    n, kinds, parents, E, X_pre, V_pre, X_suf, V_suf, par, desc, child_tracks, mark, S,
    lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
    cur0_pre, cur1_pre, cur0_suf, cur1_suf, bstay,
):
    """Compute dense forward score table on ``(X_pre, V_pre)`` and backward inclusive table on ``(X_suf, V_suf)``."""
    B = E.shape[3]
    kind0 = kinds[0]
    kind1 = kinds[1]
    p0 = parents[0]
    p1 = parents[1]
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = 2 if len(child_tracks) > 0 else 1
    has_desc = len(desc) > 0
    neg_guard = NEG * 0.5
    fin_lim = 1.0e100
    log_half = math.log(0.5)
    z0 = np.int64(0)
    z1 = np.int64(1)

    fwd_score = np.full((B, G, n0, n1), NEG)
    bwd_inc = np.full((B, G, n0, n1), NEG)
    t_cur_suf_arr = np.zeros(B, dtype=np.float64)
    if B == 0:
        return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(True)

    em = np.empty((G, n0, n1))
    A = np.empty((G, n0, n1))
    Bm = np.empty((G, n0, n1))
    score = np.full((G, n0, n1), NEG)
    lab0 = np.empty(n0, dtype=np.int64)
    lab1 = np.empty(n1, dtype=np.int64)
    tmpF0 = np.zeros(S)
    tmpF1 = np.zeros(S)
    tmpP = np.zeros((S, S))
    TG = np.zeros((2, 2))
    init0 = np.empty(n0)
    init1 = np.empty(n1)
    for s0 in range(n0):
        init0[s0] = slot_init(kind0, s0, init_copy, init_bottom, ldest)
    for s1 in range(n1):
        init1[s1] = slot_init(kind1, s1, init_copy, init_bottom, ldest)

    # Forward pass on (X_pre, V_pre), b = 0 .. B - 1.
    for s0 in range(n0):
        lab0[s0] = slot_label(kind0, p0, s0, X_pre, z0)
    for s1 in range(n1):
        lab1[s1] = slot_label(kind1, p1, s1, X_pre, z0)
    if has_desc:
        for g in range(G):
            hpg = subtree_terms(n, z0, g, E, X_pre, V_pre, par, desc, mark, tmpF0, tmpF1, tmpP)
            for s0 in range(n0):
                l0 = lab0[s0]
                f0 = tmpF0[l0]
                for s1 in range(n1):
                    l1 = lab1[s1]
                    e = _read_E(E, n, l0, l1, z0) + f0 + tmpF1[l1]
                    if hpg:
                        e += tmpP[l0, l1]
                    if math.isnan(e) or math.isinf(e):
                        return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
                    em[g, s0, s1] = e if e > neg_guard else NEG
    else:
        for s0 in range(n0):
            l0 = lab0[s0]
            for s1 in range(n1):
                e = _read_E(E, n, l0, lab1[s1], z0)
                if math.isnan(e) or math.isinf(e):
                    return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
                em[0, s0, s1] = e if e > neg_guard else NEG
    cs0 = _gadd(_gadd(init0[cur0_pre[0]], init1[cur1_pre[0]], neg_guard), em[0, cur0_pre[0], cur1_pre[0]], neg_guard)
    if not math.isfinite(cs0) or abs(cs0) >= fin_lim:
        return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
    for s0 in range(n0):
        i0v = init0[s0]
        for s1 in range(n1):
            v = _gadd(_gadd(i0v, init1[s1], neg_guard), _gadd(em[0, s0, s1], -cs0, neg_guard), neg_guard)
            score[0, s0, s1] = v
            fwd_score[0, 0, s0, s1] = v
            if G == 2:
                score[1, s0, s1] = NEG
                fwd_score[0, 1, s0, s1] = NEG
    for b in range(1, B):
        eb = b - 1
        for s0 in range(n0):
            lab0[s0] = slot_label(kind0, p0, s0, X_pre, b)
        for s1 in range(n1):
            lab1[s1] = slot_label(kind1, p1, s1, X_pre, b)
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        l_bstay = bstay[eb]
        if G == 2:
            for g0 in range(2):
                for g1 in range(2):
                    tg = gauge_children_terms(b, g0, g1, V_pre, child_tracks, mstay, mmove)
                    if math.isnan(tg) or math.isinf(tg):
                        return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
                    TG[g0, g1] = tg
        if has_desc:
            for g in range(G):
                hpg = subtree_terms(n, b, g, E, X_pre, V_pre, par, desc, mark, tmpF0, tmpF1, tmpP)
                for s0 in range(n0):
                    l0 = lab0[s0]
                    f0 = tmpF0[l0]
                    for s1 in range(n1):
                        l1 = lab1[s1]
                        e = _read_E(E, n, l0, l1, b) + f0 + tmpF1[l1]
                        if hpg:
                            e += tmpP[l0, l1]
                        if math.isnan(e) or math.isinf(e):
                            return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
                        em[g, s0, s1] = e if e > neg_guard else NEG
        else:
            for s0 in range(n0):
                l0 = lab0[s0]
                for s1 in range(n1):
                    e = _read_E(E, n, l0, lab1[s1], b)
                    if math.isnan(e) or math.isinf(e):
                        return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
                    em[0, s0, s1] = e if e > neg_guard else NEG
        t0c = _slot_log_transition_kernel(
            kind0, np.int64(cur0_pre[eb]), np.int64(cur0_pre[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
            ldest, bstay, np.bool_(True),
        )
        t1c = _slot_log_transition_kernel(
            kind1, np.int64(cur1_pre[eb]), np.int64(cur1_pre[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
            ldest, bstay, np.bool_(True),
        )
        cs = _gadd(_gadd(_gadd(t0c, t1c, neg_guard), TG[0, 0] if G == 2 else 0.0, neg_guard), em[0, cur0_pre[b], cur1_pre[b]], neg_guard)
        if not math.isfinite(cs) or abs(cs) >= fin_lim:
            return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
        for h in range(G):
            for r1 in range(n1):
                _max_slot_fwd_1d(
                    score[h, :, r1], A[h, :, r1], kind0, n0, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        for h in range(G):
            for s0 in range(n0):
                _max_slot_fwd_1d(
                    A[h, s0], Bm[h, s0], kind1, n1, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    v = _gadd(Bm[0, s0, s1], _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
                    score[0, s0, s1] = v
                    fwd_score[b, 0, s0, s1] = v
        else:
            t00, t01 = TG[0, 0], TG[0, 1]
            t10, t11 = TG[1, 0], TG[1, 1]
            for s0 in range(n0):
                for s1 in range(n1):
                    bm0 = Bm[0, s0, s1]
                    bm1 = Bm[1, s0, s1]
                    q0a = _gadd(bm0, t00, neg_guard)
                    q0b = _gadd(bm1, t10, neg_guard)
                    p_0 = q0a if q0a >= q0b else q0b
                    q1a = _gadd(bm0, t01, neg_guard)
                    q1b = _gadd(bm1, t11, neg_guard)
                    p_1 = q1a if q1a >= q1b else q1b
                    v0 = _gadd(p_0, _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
                    v1 = _gadd(p_1, _gadd(em[1, s0, s1], -cs, neg_guard), neg_guard)
                    score[0, s0, s1] = v0
                    score[1, s0, s1] = v1
                    fwd_score[b, 0, s0, s1] = v0
                    fwd_score[b, 1, s0, s1] = v1

    # Backward pass on (X_suf, V_suf), b = B - 1 .. 1.
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                score[g, s0, s1] = 0.0
    for b in range(B - 1, 0, -1):
        eb = b - 1
        for s0 in range(n0):
            lab0[s0] = slot_label(kind0, p0, s0, X_suf, b)
        for s1 in range(n1):
            lab1[s1] = slot_label(kind1, p1, s1, X_suf, b)
        t0c_suf = _slot_log_transition_kernel(
            kind0, np.int64(cur0_suf[eb]), np.int64(cur0_suf[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
            ldest, bstay, np.bool_(True),
        )
        t1c_suf = _slot_log_transition_kernel(
            kind1, np.int64(cur1_suf[eb]), np.int64(cur1_suf[b]), b, lstay, lmove, mstay, mmove, ain, astay, bout,
            ldest, bstay, np.bool_(True),
        )
        if G == 2:
            t00 = gauge_children_terms(b, z0, z0, V_suf, child_tracks, mstay, mmove)
            t01 = gauge_children_terms(b, z0, z1, V_suf, child_tracks, mstay, mmove)
            t10 = gauge_children_terms(b, z1, z0, V_suf, child_tracks, mstay, mmove)
            t11 = gauge_children_terms(b, z1, z1, V_suf, child_tracks, mstay, mmove)
            if math.isnan(t00) or math.isinf(t00) or math.isnan(t01) or math.isinf(t01) or math.isnan(t10) or math.isinf(t10) or math.isnan(t11) or math.isinf(t11):
                return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
            t_cur_suf = _gadd(_gadd(t0c_suf, t1c_suf, neg_guard), t00, neg_guard)
        else:
            t00 = t01 = t10 = t11 = 0.0
            t_cur_suf = _gadd(t0c_suf, t1c_suf, neg_guard)
        t_cur_suf_arr[b] = t_cur_suf
        if has_desc:
            for g in range(G):
                hpg = subtree_terms(n, b, g, E, X_suf, V_suf, par, desc, mark, tmpF0, tmpF1, tmpP)
                for s0 in range(n0):
                    l0 = lab0[s0]
                    f0 = tmpF0[l0]
                    for s1 in range(n1):
                        l1 = lab1[s1]
                        e = _read_E(E, n, l0, l1, b) + f0 + tmpF1[l1]
                        if hpg:
                            e += tmpP[l0, l1]
                        if math.isnan(e) or math.isinf(e):
                            return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
                        em[g, s0, s1] = e if e > neg_guard else NEG
        else:
            for s0 in range(n0):
                l0 = lab0[s0]
                for s1 in range(n1):
                    e = _read_E(E, n, l0, lab1[s1], b)
                    if math.isnan(e) or math.isinf(e):
                        return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
                    em[0, s0, s1] = e if e > neg_guard else NEG
        cs = _gadd(t_cur_suf, em[0, cur0_suf[b], cur1_suf[b]], neg_guard)
        if not math.isfinite(cs) or abs(cs) >= fin_lim:
            return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(False)
        for g in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    v = _gadd(score[g, s0, s1], _gadd(em[g, s0, s1], -cs, neg_guard), neg_guard)
                    bwd_inc[b, g, s0, s1] = v
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        l_bstay = bstay[eb]
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    Bm[0, s0, s1] = bwd_inc[b, 0, s0, s1]
        else:
            for s0 in range(n0):
                for s1 in range(n1):
                    bi0 = bwd_inc[b, 0, s0, s1]
                    bi1 = bwd_inc[b, 1, s0, s1]
                    q0a = _gadd(t00, bi0, neg_guard)
                    q0b = _gadd(t01, bi1, neg_guard)
                    Bm[0, s0, s1] = q0a if q0a >= q0b else q0b
                    q1a = _gadd(t10, bi0, neg_guard)
                    q1b = _gadd(t11, bi1, neg_guard)
                    Bm[1, s0, s1] = q1a if q1a >= q1b else q1b
        for h in range(G):
            for s0 in range(n0):
                _max_slot_bwd_1d(
                    Bm[h, s0], A[h, s0], kind1, n1, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        for h in range(G):
            for r1 in range(n1):
                _max_slot_bwd_1d(
                    A[h, :, r1], score[h, :, r1], kind0, n0, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
    return fwd_score, bwd_inc, t_cur_suf_arr, np.bool_(True)


@kernel(overloads=_OVERLOADS["_overlap_trace_c0_kernel"], cache=True, nogil=True)
def _overlap_trace_c0_kernel(
    cands, fwd_score, bwd_inc, kind0, kind1, S, V_pre, V_suf, child_tracks,
    lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay,
    cur0_pre, cur1_pre, sw0, sw1, swg, tol, max_back, max_fwd,
):
    """Trace exact bounded local deviation window ``[b_lo, b_hi)`` of first overlap child around each edge ``j``."""
    n_cands = len(cands)
    B, G, n0, n1 = fwd_score.shape
    neg_guard = NEG * 0.5
    log_half = math.log(0.5)
    z0 = np.int64(0)
    z1 = np.int64(1)
    tr_ok = np.zeros(n_cands, dtype=np.bool_)
    b_lo_arr = np.zeros(n_cands, dtype=np.int64)
    b_hi_arr = np.zeros(n_cands, dtype=np.int64)
    max_w = max_back + max_fwd + 1
    p0_out = np.empty((n_cands, max_w), dtype=np.int32)
    p1_out = np.empty((n_cands, max_w), dtype=np.int32)
    pg_out = np.empty((n_cands, max_w), dtype=np.int32)

    A = np.empty((G, n0, n1))
    Bm = np.empty((G, n0, n1))
    fpred = np.empty((G, n0, n1))
    back_0 = np.empty(max_back + 1, dtype=np.int32)
    back_1 = np.empty(max_back + 1, dtype=np.int32)
    back_g = np.empty(max_back + 1, dtype=np.int32)
    fwd_0 = np.empty(max_fwd + 1, dtype=np.int32)
    fwd_1 = np.empty(max_fwd + 1, dtype=np.int32)
    fwd_g = np.empty(max_fwd + 1, dtype=np.int32)

    min_j = B
    max_j = z0
    for ci in range(n_cands):
        jc = cands[ci]
        if 0 < jc < B:
            if jc < min_j:
                min_j = jc
            if jc > max_j:
                max_j = jc
    if min_j >= B:
        return tr_ok, b_lo_arr, b_hi_arr, p0_out, p1_out, pg_out

    # Certify exact prefix optimality of (0, cur0_pre[:b+1], cur1_pre[:b+1]) on [0..b]
    # and suffix optimality of (swg[b:], sw0[b:], sw1[b:]) on [b..B-1] before accepting coalescence.
    pre_opt = np.zeros(B, dtype=np.bool_)
    suf_opt = np.zeros(B, dtype=np.bool_)
    t0_vec = np.empty(n0, dtype=np.float64)
    t1_vec = np.empty(n1, dtype=np.float64)
    if fwd_score[0, 0, cur0_pre[0], cur1_pre[0]] > neg_guard:
        pre_opt[0] = True
        for b in range(1, max_j):
            pb = b - 1
            c0_b = np.int64(cur0_pre[b])
            c1_b = np.int64(cur1_pre[b])
            if fwd_score[b, 0, c0_b, c1_b] <= neg_guard:
                break
            p0_ref = np.int64(cur0_pre[pb])
            p1_ref = np.int64(cur1_pre[pb])
            for r0 in range(n0):
                t0_vec[r0] = _slot_log_transition_kernel(
                    kind0, r0, c0_b, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
                )
            for r1 in range(n1):
                t1_vec[r1] = _slot_log_transition_kernel(
                    kind1, r1, c1_b, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
                )
            v_cur = NEG
            best_other = NEG
            for gp in range(G):
                tg = gauge_children_terms(b, gp, z0, V_pre, child_tracks, mstay, mmove) if G == 2 else 0.0
                for r0 in range(n0):
                    t0v = t0_vec[r0]
                    for r1 in range(n1):
                        v = _gadd(_gadd(_gadd(fwd_score[pb, gp, r0, r1], t0v, neg_guard), t1_vec[r1], neg_guard), tg, neg_guard)
                        if gp == 0 and r0 == p0_ref and r1 == p1_ref:
                            v_cur = v
                        elif v > best_other:
                            best_other = v
            if v_cur > neg_guard and best_other < v_cur - tol:
                pre_opt[b] = True
            else:
                break

    g_last = np.int64(swg[B - 1]) if G == 2 else z0
    if bwd_inc[B - 1, g_last, sw0[B - 1], sw1[B - 1]] > neg_guard:
        suf_opt[B - 1] = True
        for b in range(B - 2, min_j - 1, -1):
            nb_idx = b + 1
            g_b = np.int64(swg[b]) if G == 2 else z0
            s0_b = np.int64(sw0[b])
            s1_b = np.int64(sw1[b])
            if bwd_inc[b, g_b, s0_b, s1_b] <= neg_guard:
                break
            g_n = np.int64(swg[nb_idx]) if G == 2 else z0
            s0_n = np.int64(sw0[nb_idx])
            s1_n = np.int64(sw1[nb_idx])
            for s0 in range(n0):
                t0_vec[s0] = _slot_log_transition_kernel(
                    kind0, s0_b, s0, nb_idx, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
                )
            for s1 in range(n1):
                t1_vec[s1] = _slot_log_transition_kernel(
                    kind1, s1_b, s1, nb_idx, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
                )
            v_sw = NEG
            best_other = NEG
            for gn in range(G):
                tg = gauge_children_terms(nb_idx, g_b, gn, V_suf, child_tracks, mstay, mmove) if G == 2 else 0.0
                for s0 in range(n0):
                    t0v = t0_vec[s0]
                    for s1 in range(n1):
                        v = _gadd(_gadd(_gadd(t0v, t1_vec[s1], neg_guard), tg, neg_guard), bwd_inc[nb_idx, gn, s0, s1], neg_guard)
                        if gn == g_n and s0 == s0_n and s1 == s1_n:
                            v_sw = v
                        elif v > best_other:
                            best_other = v
            if v_sw > neg_guard and best_other < v_sw - tol:
                suf_opt[b] = True
            else:
                break

    for ci in range(n_cands):
        j = cands[ci]
        if j <= 0 or j >= B:
            continue
        eb = j - 1
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        l_bstay = bstay[eb]
        for h in range(G):
            for r1 in range(n1):
                _max_slot_fwd_1d(
                    fwd_score[eb, h, :, r1], A[h, :, r1], kind0, n0, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        for h in range(G):
            for s0 in range(n0):
                _max_slot_fwd_1d(
                    A[h, s0], Bm[h, s0], kind1, n1, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    fpred[0, s0, s1] = Bm[0, s0, s1]
        else:
            t00 = _gauge_children_splice(j, z0, z0, V_pre, V_suf, child_tracks, mstay, mmove)
            t01 = _gauge_children_splice(j, z0, z1, V_pre, V_suf, child_tracks, mstay, mmove)
            t10 = _gauge_children_splice(j, z1, z0, V_pre, V_suf, child_tracks, mstay, mmove)
            t11 = _gauge_children_splice(j, z1, z1, V_pre, V_suf, child_tracks, mstay, mmove)
            for s0 in range(n0):
                for s1 in range(n1):
                    bm0 = Bm[0, s0, s1]
                    bm1 = Bm[1, s0, s1]
                    q0a = _gadd(bm0, t00, neg_guard)
                    q0b = _gadd(bm1, t10, neg_guard)
                    fpred[0, s0, s1] = q0a if q0a >= q0b else q0b
                    q1a = _gadd(bm0, t01, neg_guard)
                    q1b = _gadd(bm1, t11, neg_guard)
                    fpred[1, s0, s1] = q1a if q1a >= q1b else q1b
        best = NEG
        sec = NEG
        bg = z0
        b0 = z0
        b1 = z0
        for g in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    v = _gadd(fpred[g, s0, s1], bwd_inc[j, g, s0, s1], neg_guard)
                    if v > best:
                        sec = best
                        best = v
                        bg = g
                        b0 = s0
                        b1 = s1
                    elif v > sec:
                        sec = v
        if best <= neg_guard or sec >= best - tol:
            continue

        # Backward trace from j to find b_lo <= j where optimal path coalesces onto (0, cur0_pre, cur1_pre).
        nb = np.int64(0)
        cg, c0, c1 = bg, b0, b1
        ok_b = False
        b_cur = j
        while nb <= max_back and b_cur > 0:
            pb = b_cur - 1
            best_p = NEG
            sec_p = NEG
            pg_s = z0
            p0_s = z0
            p1_s = z0
            for gp in range(G):
                tg = (
                    (_gauge_children_splice(b_cur, gp, cg, V_pre, V_suf, child_tracks, mstay, mmove) if b_cur == j
                     else gauge_children_terms(b_cur, gp, cg, V_pre, child_tracks, mstay, mmove))
                    if G == 2
                    else 0.0
                )
                for r0 in range(n0):
                    t0 = _slot_log_transition_kernel(
                        kind0, r0, c0, b_cur, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
                    )
                    for r1 in range(n1):
                        t1 = _slot_log_transition_kernel(
                            kind1, r1, c1, b_cur, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
                        )
                        v = _gadd(_gadd(_gadd(fwd_score[pb, gp, r0, r1], t0, neg_guard), t1, neg_guard), tg, neg_guard)
                        if v > best_p:
                            sec_p = best_p
                            best_p = v
                            pg_s = gp
                            p0_s = r0
                            p1_s = r1
                        elif v > sec_p:
                            sec_p = v
            if best_p <= neg_guard or sec_p >= best_p - tol:
                break
            if pre_opt[pb] and pg_s == 0 and p0_s == cur0_pre[pb] and p1_s == cur1_pre[pb]:
                ok_b = True
                break
            if nb >= max_back or pb == 0:
                break
            back_0[nb] = np.int32(p0_s)
            back_1[nb] = np.int32(p1_s)
            back_g[nb] = np.int32(pg_s)
            nb += 1
            cg, c0, c1 = pg_s, p0_s, p1_s
            b_cur = pb
        if not ok_b:
            continue
        b_lo = j - nb

        # Forward trace from j to find b_hi >= j where optimal path coalesces onto (swg, sw0, sw1).
        nf = np.int64(0)
        cg, c0, c1 = bg, b0, b1
        ok_f = False
        b_cur = j
        while nf <= max_fwd and b_cur < B:
            swg_b = np.int64(swg[b_cur]) if G == 2 else z0
            if suf_opt[b_cur] and cg == swg_b and c0 == sw0[b_cur] and c1 == sw1[b_cur]:
                ok_f = True
                break
            if nf >= max_fwd or b_cur + 1 >= B:
                break
            fwd_0[nf] = np.int32(c0)
            fwd_1[nf] = np.int32(c1)
            fwd_g[nf] = np.int32(cg)
            nf += 1
            nb_idx = b_cur + 1
            best_n = NEG
            sec_n = NEG
            ng_s = z0
            n0_s = z0
            n1_s = z0
            for gn in range(G):
                tg = gauge_children_terms(nb_idx, cg, gn, V_suf, child_tracks, mstay, mmove) if G == 2 else 0.0
                for s0 in range(n0):
                    t0 = _slot_log_transition_kernel(
                        kind0, c0, s0, nb_idx, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
                    )
                    for s1 in range(n1):
                        t1 = _slot_log_transition_kernel(
                            kind1, c1, s1, nb_idx, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
                        )
                        v = _gadd(_gadd(_gadd(t0, t1, neg_guard), tg, neg_guard), bwd_inc[nb_idx, gn, s0, s1], neg_guard)
                        if v > best_n:
                            sec_n = best_n
                            best_n = v
                            ng_s = gn
                            n0_s = s0
                            n1_s = s1
                        elif v > sec_n:
                            sec_n = v
            if best_n <= neg_guard or sec_n >= best_n - tol:
                break
            cg, c0, c1 = ng_s, n0_s, n1_s
            b_cur = nb_idx
        if not ok_f:
            continue
        b_hi = j + nf
        if b_lo <= 0 or b_hi >= B:
            continue
        w = b_hi - b_lo
        if w > max_w:
            continue
        for k in range(nb):
            src_k = nb - 1 - k
            p0_out[ci, k] = back_0[src_k]
            p1_out[ci, k] = back_1[src_k]
            pg_out[ci, k] = back_g[src_k]
        for k in range(nf):
            p0_out[ci, nb + k] = fwd_0[k]
            p1_out[ci, nb + k] = fwd_1[k]
            pg_out[ci, nb + k] = fwd_g[k]
        b_lo_arr[ci] = b_lo
        b_hi_arr[ci] = b_hi
        tr_ok[ci] = True
    return tr_ok, b_lo_arr, b_hi_arr, p0_out, p1_out, pg_out


@kernel(overloads=_OVERLOADS["_overlap_c1_local_delta_kernel"], cache=True, nogil=True)
def _overlap_c1_local_delta_kernel(
    n, kinds, parents, j, b_lo, b_hi, E, X_work, V_work, par, desc, child_tracks, mark, S,
    lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay,
    cur0_pre, cur1_pre, cur0_suf, cur1_suf, fwd_in, bwd_bhi, t_cur_suf_bhi,
):
    """Exact local-window forward Viterbi delta for second overlap child across ``[b_lo, b_hi)`` stitched at ``b_hi``."""
    kind0 = kinds[0]
    kind1 = kinds[1]
    p0 = parents[0]
    p1 = parents[1]
    G, n0, n1 = fwd_in.shape
    has_desc = len(desc) > 0
    neg_guard = NEG * 0.5
    fin_lim = 1.0e100
    log_half = math.log(0.5)
    z0 = np.int64(0)
    z1 = np.int64(1)

    score = fwd_in.copy()
    em = np.empty((G, n0, n1))
    A = np.empty((G, n0, n1))
    Bm = np.empty((G, n0, n1))
    lab0 = np.empty(n0, dtype=np.int64)
    lab1 = np.empty(n1, dtype=np.int64)
    tmpF0 = np.zeros(S)
    tmpF1 = np.zeros(S)
    tmpP = np.zeros((S, S))
    TG = np.zeros((2, 2))

    for b in range(b_lo, b_hi):
        eb = b - 1
        for s0 in range(n0):
            lab0[s0] = slot_label(kind0, p0, s0, X_work, b)
        for s1 in range(n1):
            lab1[s1] = slot_label(kind1, p1, s1, X_work, b)
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        l_bstay = bstay[eb]
        if G == 2:
            for g0 in range(2):
                for g1 in range(2):
                    tg = gauge_children_terms(b, g0, g1, V_work, child_tracks, mstay, mmove)
                    if math.isnan(tg) or math.isinf(tg):
                        return 0.0, np.bool_(False)
                    TG[g0, g1] = tg
        if has_desc:
            for g in range(G):
                hpg = subtree_terms(n, b, g, E, X_work, V_work, par, desc, mark, tmpF0, tmpF1, tmpP)
                for s0 in range(n0):
                    l0 = lab0[s0]
                    f0 = tmpF0[l0]
                    for s1 in range(n1):
                        l1 = lab1[s1]
                        e = _read_E(E, n, l0, l1, b) + f0 + tmpF1[l1]
                        if hpg:
                            e += tmpP[l0, l1]
                        if math.isnan(e) or math.isinf(e):
                            return 0.0, np.bool_(False)
                        em[g, s0, s1] = e if e > neg_guard else NEG
        else:
            for s0 in range(n0):
                l0 = lab0[s0]
                for s1 in range(n1):
                    e = _read_E(E, n, l0, lab1[s1], b)
                    if math.isnan(e) or math.isinf(e):
                        return 0.0, np.bool_(False)
                    em[0, s0, s1] = e if e > neg_guard else NEG
        c0_prev = np.int64(cur0_pre[eb] if eb < j else cur0_suf[eb])
        c0_curr = np.int64(cur0_pre[b] if b < j else cur0_suf[b])
        c1_prev = np.int64(cur1_pre[eb] if eb < j else cur1_suf[eb])
        c1_curr = np.int64(cur1_pre[b] if b < j else cur1_suf[b])
        t0c = _slot_log_transition_kernel(
            kind0, c0_prev, c0_curr, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
        )
        t1c = _slot_log_transition_kernel(
            kind1, c1_prev, c1_curr, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
        )
        cs = _gadd(_gadd(_gadd(t0c, t1c, neg_guard), TG[0, 0] if G == 2 else 0.0, neg_guard), em[0, c0_curr, c1_curr], neg_guard)
        if not math.isfinite(cs) or abs(cs) >= fin_lim:
            return 0.0, np.bool_(False)
        for h in range(G):
            for r1 in range(n1):
                _max_slot_fwd_1d(
                    score[h, :, r1], A[h, :, r1], kind0, n0, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        for h in range(G):
            for s0 in range(n0):
                _max_slot_fwd_1d(
                    A[h, s0], Bm[h, s0], kind1, n1, S, eb,
                    lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
                )
        if G == 1:
            for s0 in range(n0):
                for s1 in range(n1):
                    score[0, s0, s1] = _gadd(Bm[0, s0, s1], _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
        else:
            t00, t01 = TG[0, 0], TG[0, 1]
            t10, t11 = TG[1, 0], TG[1, 1]
            for s0 in range(n0):
                for s1 in range(n1):
                    bm0 = Bm[0, s0, s1]
                    bm1 = Bm[1, s0, s1]
                    q0a = _gadd(bm0, t00, neg_guard)
                    q0b = _gadd(bm1, t10, neg_guard)
                    p_0 = q0a if q0a >= q0b else q0b
                    q1a = _gadd(bm0, t01, neg_guard)
                    q1b = _gadd(bm1, t11, neg_guard)
                    p_1 = q1a if q1a >= q1b else q1b
                    score[0, s0, s1] = _gadd(p_0, _gadd(em[0, s0, s1], -cs, neg_guard), neg_guard)
                    score[1, s0, s1] = _gadd(p_1, _gadd(em[1, s0, s1], -cs, neg_guard), neg_guard)

    # Final stitch across edge b_hi into bwd_bhi.
    eb = b_hi - 1
    c_stay = astay[eb] + mstay[eb]
    c_swap = astay[eb] + mmove[eb]
    l_ain = ain[eb]
    l_exit = bout[eb] + log_half
    l_bstay = bstay[eb]
    for h in range(G):
        for r1 in range(n1):
            _max_slot_fwd_1d(
                score[h, :, r1], A[h, :, r1], kind0, n0, S, eb,
                lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
            )
    for h in range(G):
        for s0 in range(n0):
            _max_slot_fwd_1d(
                A[h, s0], Bm[h, s0], kind1, n1, S, eb,
                lstay, lmove, ldest, c_stay, c_swap, l_ain, l_exit, l_bstay, neg_guard,
            )
    best = NEG
    if G == 1:
        for s0 in range(n0):
            for s1 in range(n1):
                v = _gadd(Bm[0, s0, s1], bwd_bhi[0, s0, s1], neg_guard)
                if v > best:
                    best = v
        tg_cur = 0.0
    else:
        t00 = gauge_children_terms(b_hi, z0, z0, V_work, child_tracks, mstay, mmove)
        t01 = gauge_children_terms(b_hi, z0, z1, V_work, child_tracks, mstay, mmove)
        t10 = gauge_children_terms(b_hi, z1, z0, V_work, child_tracks, mstay, mmove)
        t11 = gauge_children_terms(b_hi, z1, z1, V_work, child_tracks, mstay, mmove)
        if math.isnan(t00) or math.isinf(t00) or math.isnan(t01) or math.isinf(t01) or math.isnan(t10) or math.isinf(t10) or math.isnan(t11) or math.isinf(t11):
            return 0.0, np.bool_(False)
        for s0 in range(n0):
            for s1 in range(n1):
                bm0 = Bm[0, s0, s1]
                bm1 = Bm[1, s0, s1]
                q0a = _gadd(bm0, t00, neg_guard)
                q0b = _gadd(bm1, t10, neg_guard)
                p_0 = q0a if q0a >= q0b else q0b
                q1a = _gadd(bm0, t01, neg_guard)
                q1b = _gadd(bm1, t11, neg_guard)
                p_1 = q1a if q1a >= q1b else q1b
                v0 = _gadd(p_0, bwd_bhi[0, s0, s1], neg_guard)
                v1 = _gadd(p_1, bwd_bhi[1, s0, s1], neg_guard)
                if v0 > best:
                    best = v0
                if v1 > best:
                    best = v1
        tg_cur = t00
    c0_prev = np.int64(cur0_pre[eb] if eb < j else cur0_suf[eb])
    c1_prev = np.int64(cur1_pre[eb] if eb < j else cur1_suf[eb])
    t0_cur = _slot_log_transition_kernel(
        kind0, c0_prev, np.int64(cur0_suf[b_hi]), b_hi, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
    )
    t1_cur = _slot_log_transition_kernel(
        kind1, c1_prev, np.int64(cur1_suf[b_hi]), b_hi, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, np.bool_(True)
    )
    t_loc_to_suf = _gadd(_gadd(t0_cur, t1_cur, neg_guard), tg_cur, neg_guard)
    if not math.isfinite(best) or abs(best) >= fin_lim or not math.isfinite(t_loc_to_suf) or abs(t_loc_to_suf) >= fin_lim:
        return 0.0, np.bool_(False)
    return best + (t_cur_suf_bhi - t_loc_to_suf), np.bool_(True)


def overlap_tables(
    n, kinds, parents, E, X_pre, V_pre, X_suf, V_suf, par, desc, child_tracks, mark, S,
    lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
    cur0_pre, cur1_pre, cur0_suf, cur1_suf, bstay,
):
    return _overlap_tables_kernel(
        n, kinds, parents, E, X_pre, V_pre, X_suf, V_suf, par, desc, child_tracks, mark, S,
        lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
        cur0_pre, cur1_pre, cur0_suf, cur1_suf, ro_view(bstay),
    )


def overlap_trace_c0(
    cands, fwd_score, bwd_inc, kind0, kind1, S, V_pre, V_suf, child_tracks,
    lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay,
    cur0_pre, cur1_pre, sw0, sw1, swg, tol, max_back=32, max_fwd=64,
):
    return _overlap_trace_c0_kernel(
        cands, fwd_score, bwd_inc, np.int64(kind0), np.int64(kind1), np.int64(S),
        V_pre, V_suf, child_tracks, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, ro_view(bstay),
        cur0_pre, cur1_pre, sw0, sw1, swg, float(tol), np.int64(max_back), np.int64(max_fwd),
    )


def overlap_c1_local_delta(
    n, kinds, parents, j, b_lo, b_hi, E, X_work, V_work, par, desc, child_tracks, mark, S,
    lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay,
    cur0_pre, cur1_pre, cur0_suf, cur1_suf, fwd_in, bwd_bhi, t_cur_suf_bhi,
):
    return _overlap_c1_local_delta_kernel(
        np.int64(n), kinds, parents, np.int64(j), np.int64(b_lo), np.int64(b_hi),
        E, X_work, V_work, par, desc, child_tracks, mark, np.int64(S),
        lstay, lmove, mstay, mmove, ain, astay, bout, ldest, ro_view(bstay),
        cur0_pre, cur1_pre, cur0_suf, cur1_suf, fwd_in, bwd_bhi, float(t_cur_suf_bhi),
    )


def _pairing_child_scores_core(
    n, kinds, parents, swap0, swap1, cands, E, X, V, par, desc, child_tracks, mark, S,
    lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
    cur0, cur1, bstay, chk_budget,
):
    return _pairing_child_scores_core_kernel(
        n, kinds, parents, swap0, swap1, cands, E, X, V, par, desc, child_tracks, mark, S,
        lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
        cur0, cur1, ro_view(bstay), chk_budget,
    )


def pairing_child_scores(
    n,
    kinds,
    parents,
    swap0,
    swap1,
    cands,
    E,
    X,
    V,
    par,
    desc,
    child_tracks,
    mark,
    S,
    lstay,
    lmove,
    mstay,
    mmove,
    ain,
    astay,
    bout,
    init_copy,
    init_bottom,
    ldest,
    cur0,
    cur1,
    bstay,
):
    """Exact pure max-product score deltas of child ``n`` for all candidate parent suffix-swap edges ``cands``.

    Exploits invariance of linked-slot transitions under swapping parental homologues 0 and 1 on the suffix ``b >= j``:
    runs one forward pass and one backward pass in ``O(B G S^2)`` total (shifting each bin by ``cur_step[b]`` to avoid
    catastrophic cancellation) and stitches ``fwd_pred[j]`` with ``beta_inc[j]`` across the swapped copy states in
    ``O(G S^2)`` per candidate edge. Returns ``(deltas float64[C], valid bool[C])``.
    """
    return _pairing_child_scores_core_kernel(
        n, kinds, parents, swap0, swap1, cands, E, X, V, par, desc, child_tracks, mark, S,
        lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
        cur0, cur1, ro_view(bstay), np.int64(_VITERBI_ARG_BUDGET_BYTES),
    )


@kernel(overloads=_OVERLOADS["_objective_kernel"], cache=True, nogil=True)
def _objective_kernel(
    E, X, V, par, lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest, bstay, has_bstay
):
    N = X.shape[0]
    B = X.shape[2]
    total = 0.0
    for n in range(N):
        for b in range(B):
            total += _read_E(E, n, X[n, 0, b], X[n, 1, b], b)
        for k in range(2):
            p = par[n, k]
            if p >= 0:
                total += init_copy if V[n, k, 0] < 2 else init_bottom + ldest[X[n, k, 0]]
            else:
                total += ldest[X[n, k, 0]]
            for b in range(1, B):
                if p < 0:
                    total += lstay[b - 1, X[n, k, b]] if X[n, k, b] == X[n, k, b - 1] else lmove[b - 1, X[n, k, b]]
                else:
                    s = V[n, k, b - 1]
                    t = V[n, k, b]
                    ss = s if s < 2 else 2 + X[n, k, b - 1]
                    tt = t if t < 2 else 2 + X[n, k, b]
                    total += _slot_log_transition_kernel(
                        np.int64(1), ss, tt, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay
                    )
    return total


def objective(E, X, V, par, lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest, bstay=None):
    """The joint log posterior (up to constants) of the current configuration: the sum of every sample's terms
    (row_terms), O(N B). The ascent evaluates moves by row_terms of the samples they change; this is its reference."""
    has_bstay = np.bool_(bstay is not None)
    bstay_arr = _EMPTY_F64_1 if bstay is None else ro_view(bstay)
    return _objective_kernel(
        E, X, V, par, lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest, bstay_arr, has_bstay
    )


@kernel(overloads=_OVERLOADS["_row_terms_kernel"], cache=True, nogil=True)
def _row_terms_kernel(
    E, X, V, par, rows, lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest, bstay, has_bstay
):
    R = rows.shape[0]
    B = X.shape[2]
    out = np.zeros(R)
    for i in range(R):
        n = rows[i]
        total = 0.0
        for b in range(B):
            total += _read_E(E, n, X[i, 0, b], X[i, 1, b], b)
        for k in range(2):
            p = par[n, k]
            if p >= 0:
                total += init_copy if V[i, k, 0] < 2 else init_bottom + ldest[X[i, k, 0]]
            else:
                total += ldest[X[i, k, 0]]
            for b in range(1, B):
                if p < 0:
                    total += lstay[b - 1, X[i, k, b]] if X[i, k, b] == X[i, k, b - 1] else lmove[b - 1, X[i, k, b]]
                else:
                    s = V[i, k, b - 1]
                    t = V[i, k, b]
                    ss = s if s < 2 else 2 + X[i, k, b - 1]
                    tt = t if t < 2 else 2 + X[i, k, b]
                    total += _slot_log_transition_kernel(
                        np.int64(1), ss, tt, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest, bstay, has_bstay
                    )
        out[i] = total
    return out


def row_terms(E, X, V, par, rows, lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest, bstay=None):
    """float64 [R]: the objective's terms of samples ``rows`` [R] in the configuration X int64 [R, 2, B], V int8
    [R, 2, B] (row i holds sample rows[i]): its emissions, its homologues' label or chain transitions and its linked
    homologues' initial terms. A sample's terms read only its own labels and chains (a linked homologue's transitions
    depend on its source states, not on the copied labels: ⊥ entry draws a uniform label), so J is the sum of every
    sample's terms and a move changes J by the change in the terms of the samples whose labels or chains it alters.
    O(R B)."""
    has_bstay = np.bool_(bstay is not None)
    bstay_arr = _EMPTY_F64_1 if bstay is None else ro_view(bstay)
    return _row_terms_kernel(
        E, X, V, par, rows, lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest,
        bstay_arr, has_bstay,
    )


__all__ = [
    "unpack_emissions_f32",
    "evidence_terms",
    "subtree_terms",
    "slot_label",
    "slot_log_transition",
    "slot_init",
    "gauge_children_terms",
    "block_viterbi",
    "pairing_child_scores",
    "pairing_child_scores_splice",
    "objective",
    "row_terms",
]
