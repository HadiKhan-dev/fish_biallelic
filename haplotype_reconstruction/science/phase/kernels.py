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
from numba import types

from ...core.kernels import kernel
from .parameters import IMPOSSIBLE_LOG_WEIGHT

NEG = IMPOSSIBLE_LOG_WEIGHT


# Declared kernel signatures; all calls remain lazily compiled.
_OVERLOADS = {
    "subtree_terms": (
        (
            types.int64,
            types.int64,
            types.int64,
            types.Array(types.float64, 4, "C", False, aligned=True),
            types.Array(types.int64, 3, "C", False, aligned=True),
            types.Array(types.int8, 3, "C", False, aligned=True),
            types.Array(types.int64, 2, "C", False, aligned=True),
            types.Array(types.int64, 1, "C", False, aligned=True),
            types.Array(types.int8, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
        ),
    ),
    "slot_label": (
        (types.int64, types.int64, types.int64, types.Array(types.int64, 3, "C", False, aligned=True), types.int64),
    ),
    "slot_log_transition": (
        (
            types.literal(1),
            types.int64,
            types.int64,
            types.int64,
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
        ),
        (
            types.int64,
            types.int64,
            types.int64,
            types.int64,
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
        ),
    ),
    "slot_init": ((types.int64, types.int64, types.float64, types.float64, types.Array(types.float64, 1, "C", False, aligned=True)),),
    "gauge_children_terms": (
        (
            types.int64,
            types.int64,
            types.int64,
            types.Array(types.int8, 3, "C", False, aligned=True),
            types.Array(types.int64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
        ),
    ),
    "block_viterbi": (
        (
            types.int64,
            types.Array(types.int64, 1, "C", False, aligned=True),
            types.Array(types.int64, 1, "C", False, aligned=True),
            types.Array(types.float64, 4, "C", False, aligned=True),
            types.Array(types.int64, 3, "C", False, aligned=True),
            types.Array(types.int8, 3, "C", False, aligned=True),
            types.Array(types.int64, 2, "C", False, aligned=True),
            types.Array(types.int64, 1, "C", False, aligned=True),
            types.Array(types.int64, 1, "C", False, aligned=True),
            types.Array(types.int8, 1, "C", False, aligned=True),
            types.int64,
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.float64,
            types.float64,
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.int32, 1, "C", False, aligned=True),
            types.Array(types.int32, 1, "C", False, aligned=True),
            types.float64,
            types.boolean,
        ),
    ),
    "objective": (
        (
            types.Array(types.float64, 4, "C", False, aligned=True),
            types.Array(types.int64, 3, "C", False, aligned=True),
            types.Array(types.int8, 3, "C", False, aligned=True),
            types.Array(types.int64, 2, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.float64,
            types.float64,
            types.Array(types.float64, 1, "C", False, aligned=True),
        ),
    ),
    "row_terms": (
        (
            types.Array(types.float64, 4, "C", False, aligned=True),
            types.Array(types.int64, 3, "C", False, aligned=True),
            types.Array(types.int8, 3, "C", False, aligned=True),
            types.Array(types.int64, 2, "C", False, aligned=True),
            types.Array(types.int64, 1, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.Array(types.float64, 1, "C", False, aligned=True),
            types.float64,
            types.float64,
            types.Array(types.float64, 1, "C", False, aligned=True),
        ),
    ),
    "evidence_terms": (
        (
            types.Array(types.int64, 2, "C", False, aligned=True),
            types.Array(types.int64, 2, "C", False, aligned=True),
            types.Array(types.int8, 2, "C", False, aligned=True),
            types.Array(types.float64, 3, "C", False, aligned=True),
            types.Array(types.float64, 2, "C", False, aligned=True),
        ),
    ),
}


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
                    F0[x] += E[m, x, lc, b]
                else:
                    F1[x] += E[m, x, lc, b]
        elif a < 0 and c >= 0:
            for x in range(S):
                if c == 0:
                    F0[x] += E[m, la, x, b]
                else:
                    F1[x] += E[m, la, x, b]
        elif a == c:
            for x in range(S):
                if a == 0:
                    F0[x] += E[m, x, x, b]
                else:
                    F1[x] += E[m, x, x, b]
        else:
            if not has_pair:
                for x0 in range(S):
                    for x1 in range(S):
                        P[x0, x1] = 0.0
                has_pair = True
            for x0 in range(S):
                for x1 in range(S):
                    if a == 0:
                        P[x0, x1] += E[m, x0, x1, b]
                    else:
                        P[x0, x1] += E[m, x1, x0, b]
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


@kernel(overloads=_OVERLOADS["slot_log_transition"], cache=True, nogil=True)
def slot_log_transition(kind, s, t, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest):
    """log P(source s at bin b-1 -> t at bin b) for one homologue slot (b >= 1); ``lstay``, ``lmove`` [B-1, S] the
    logs of a label staying and of moving into a label, ``ldest`` [S] the log destination law of the painting's
    copying process (painting.transitions)."""
    if kind == 0:
        return lstay[b - 1, t] if s == t else lmove[b - 1, t]
    if s < 2 and t < 2:
        return astay[b - 1] + (mstay[b - 1] if s == t else mmove[b - 1])
    if s < 2 and t >= 2:
        # entering bottom: the free label is drawn from the destination law (independent of the copied label, so that
        # a block's change of a parent's labels never alters its descendants' transition terms)
        return ain[b - 1] + ldest[t - 2]
    if s >= 2 and t >= 2:
        return math.log(1.0 - math.exp(bout[b - 1])) + (lstay[b - 1, t - 2] if s == t else lmove[b - 1, t - 2])
    return bout[b - 1] + math.log(0.5)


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


@kernel(overloads=_OVERLOADS["block_viterbi"], cache=True, nogil=True)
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
    B = E.shape[3]
    n0 = S + 2 if kinds[0] == 1 else S
    n1 = S + 2 if kinds[1] == 1 else S
    G = 2 if len(child_tracks) > 0 else 1
    score = np.full((n0, n1, G), NEG)
    em = np.empty((n0, n1, G))
    argA = np.empty((B, n0, n1, G), dtype=np.int16)
    argB = np.empty((B, n0, n1, G), dtype=np.int16)
    argC = np.empty((B, n0, n1, G), dtype=np.int8)
    A = np.empty((n0, n1, G))
    Bm = np.empty((n0, n1, G))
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
    neg_guard = NEG * 0.5
    tie3 = 3.0 * tie
    log_half = math.log(0.5)
    for b in range(B):
        for g in range(G):
            hp[g] = subtree_terms(n, b, g, E, X, V, par, desc, mark, tmpF0, tmpF1, tmpP)
            for x in range(S):
                F0[g, x] = tmpF0[x]
                F1[g, x] = tmpF1[x]
            if hp[g]:
                for x0 in range(S):
                    for x1 in range(S):
                        Pm[g, x0, x1] = tmpP[x0, x1]
        for s0 in range(n0):
            lab0[s0] = slot_label(kind0, parents[0], s0, X, b)
        for s1 in range(n1):
            lab1[s1] = slot_label(kind1, parents[1], s1, X, b)
        for s0 in range(n0):
            l0 = lab0[s0]
            for s1 in range(n1):
                l1 = lab1[s1]
                for g in range(G):
                    e = E[n, l0, l1, b] + F0[g, l0] + F1[g, l1]
                    if hp[g]:
                        e += Pm[g, l0, l1]
                    em[s0, s1, g] = e
        if b == 0:
            for s0 in range(n0):
                i0 = slot_init(kind0, s0, init_copy, init_bottom, ldest)
                for s1 in range(n1):
                    i1 = slot_init(kind1, s1, init_copy, init_bottom, ldest)
                    for g in range(G):
                        score[s0, s1, g] = em[s0, s1, g] + i0 + i1 if g == 0 else NEG
            continue
        eb = b - 1
        c_stay = astay[eb] + mstay[eb]
        c_swap = astay[eb] + mmove[eb]
        l_ain = ain[eb]
        l_exit = bout[eb] + log_half
        exp_bout = math.exp(bout[eb])
        l_bstay = math.log(1.0 - exp_bout) if exp_bout < 1.0 else NEG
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
        c0 = cur0[eb]
        c1 = cur1[eb]
        # stage 1: previous source 0 (O(n0 * n1 * G) fast path; exact fallback on ties or non-monotone edges)
        if kind0 == 0:
            for r1 in range(n1):
                for h in range(G):
                    r_max = 0
                    v_max = score[0, r1, h]
                    v_sec = NEG
                    for r0 in range(1, n0):
                        v = score[r0, r1, h]
                        if v > v_max:
                            v_sec = v_max
                            v_max = v
                            r_max = r0
                        elif v > v_sec:
                            v_sec = v
                    if monotone_stay and v_max > neg_guard and v_sec < v_max - tie3:
                        for s0 in range(n0):
                            if s0 == r_max:
                                A[s0, r1, h] = v_max + lstay[eb, s0]
                                argA[b, s0, r1, h] = r_max
                            else:
                                lm = lmove[eb, s0]
                                vm = v_max + lm
                                vs = score[s0, r1, h] + lstay[eb, s0]
                                if (r_max < s0) != rev:
                                    k0, v0, k1, v1 = r_max, vm, s0, vs
                                else:
                                    k0, v0, k1, v1 = s0, vs, r_max, vm
                                best = NEG
                                arg = 0
                                if v0 > best + tie or (abs(v0 - best) <= tie and k0 == c0 and arg != c0):
                                    best = v0
                                    arg = k0
                                if v1 > best + tie or (abs(v1 - best) <= tie and k1 == c0 and arg != c0):
                                    best = v1
                                    arg = k1
                                A[s0, r1, h] = best
                                argA[b, s0, r1, h] = arg
                    else:
                        for s0 in range(n0):
                            ls = lstay[eb, s0]
                            lm = lmove[eb, s0]
                            best = NEG
                            arg = 0
                            for i in range(n0):
                                r0 = n0 - 1 - i if rev else i
                                val = score[r0, r1, h] + (ls if r0 == s0 else lm)
                                preferred = r0 == c0 and arg != c0
                                if val > best + tie or (abs(val - best) <= tie and preferred):
                                    best = val
                                    arg = r0
                            A[s0, r1, h] = best
                            argA[b, s0, r1, h] = arg
        else:
            for r1 in range(n1):
                for h in range(G):
                    r_fmax = 2
                    v_fmax = score[2, r1, h]
                    v_fsec = NEG
                    for r0 in range(3, n0):
                        v = score[r0, r1, h]
                        if v > v_fmax:
                            v_fsec = v_fmax
                            v_fmax = v
                            r_fmax = r0
                        elif v > v_fsec:
                            v_fsec = v
                    fast0 = finite_linked and v_fmax > neg_guard and v_fsec < v_fmax - tie3
                    if fast0:
                        sc0 = score[0, r1, h]
                        sc1 = score[1, r1, h]
                        vf_exit = v_fmax + l_exit
                        # Copy destinations s0 in {0, 1}: only {0, 1, r_fmax} can win
                        for s0 in range(2):
                            v_0 = sc0 + (c_stay if s0 == 0 else c_swap)
                            v_1 = sc1 + (c_swap if s0 == 0 else c_stay)
                            best = NEG
                            arg = 0
                            if not rev:
                                if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c0 and arg != c0):
                                    best = v_0
                                    arg = 0
                                if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c0 and arg != c0):
                                    best = v_1
                                    arg = 1
                                if vf_exit > best + tie or (abs(vf_exit - best) <= tie and r_fmax == c0 and arg != c0):
                                    best = vf_exit
                                    arg = r_fmax
                            else:
                                if vf_exit > best + tie or (abs(vf_exit - best) <= tie and r_fmax == c0 and arg != c0):
                                    best = vf_exit
                                    arg = r_fmax
                                if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c0 and arg != c0):
                                    best = v_1
                                    arg = 1
                                if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c0 and arg != c0):
                                    best = v_0
                                    arg = 0
                            A[s0, r1, h] = best
                            argA[b, s0, r1, h] = arg
                        # Not-a-copy destinations s0 = 2 + l: only {0, 1, r_fmax, s0} can win
                        for l in range(S):
                            s0 = 2 + l
                            t_ent = l_ain + ldest[l]
                            v_0 = sc0 + t_ent
                            v_1 = sc1 + t_ent
                            best = NEG
                            arg = 0
                            if s0 == r_fmax:
                                v_f = v_fmax + (l_bstay + lstay[eb, l])
                                if not rev:
                                    if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c0 and arg != c0):
                                        best = v_0
                                        arg = 0
                                    if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c0 and arg != c0):
                                        best = v_1
                                        arg = 1
                                    if v_f > best + tie or (abs(v_f - best) <= tie and r_fmax == c0 and arg != c0):
                                        best = v_f
                                        arg = r_fmax
                                else:
                                    if v_f > best + tie or (abs(v_f - best) <= tie and r_fmax == c0 and arg != c0):
                                        best = v_f
                                        arg = r_fmax
                                    if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c0 and arg != c0):
                                        best = v_1
                                        arg = 1
                                    if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c0 and arg != c0):
                                        best = v_0
                                        arg = 0
                            else:
                                v_fm = v_fmax + (l_bstay + lmove[eb, l])
                                v_fs = score[s0, r1, h] + (l_bstay + lstay[eb, l])
                                if r_fmax < s0:
                                    lo_k, lo_v, hi_k, hi_v = r_fmax, v_fm, s0, v_fs
                                else:
                                    lo_k, lo_v, hi_k, hi_v = s0, v_fs, r_fmax, v_fm
                                if not rev:
                                    if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c0 and arg != c0):
                                        best = v_0
                                        arg = 0
                                    if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c0 and arg != c0):
                                        best = v_1
                                        arg = 1
                                    if lo_v > best + tie or (abs(lo_v - best) <= tie and lo_k == c0 and arg != c0):
                                        best = lo_v
                                        arg = lo_k
                                    if hi_v > best + tie or (abs(hi_v - best) <= tie and hi_k == c0 and arg != c0):
                                        best = hi_v
                                        arg = hi_k
                                else:
                                    if hi_v > best + tie or (abs(hi_v - best) <= tie and hi_k == c0 and arg != c0):
                                        best = hi_v
                                        arg = hi_k
                                    if lo_v > best + tie or (abs(lo_v - best) <= tie and lo_k == c0 and arg != c0):
                                        best = lo_v
                                        arg = lo_k
                                    if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c0 and arg != c0):
                                        best = v_1
                                        arg = 1
                                    if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c0 and arg != c0):
                                        best = v_0
                                        arg = 0
                            A[s0, r1, h] = best
                            argA[b, s0, r1, h] = arg
                    else:
                        for s0 in range(n0):
                            best = NEG
                            arg = 0
                            for i in range(n0):
                                r0 = n0 - 1 - i if rev else i
                                if r0 < 2 and s0 < 2:
                                    t0 = c_stay if r0 == s0 else c_swap
                                elif r0 < 2:
                                    t0 = l_ain + ldest[s0 - 2]
                                elif s0 >= 2:
                                    t0 = l_bstay + (lstay[eb, s0 - 2] if r0 == s0 else lmove[eb, s0 - 2])
                                else:
                                    t0 = l_exit
                                val = score[r0, r1, h] + t0
                                preferred = r0 == c0 and arg != c0
                                if val > best + tie or (abs(val - best) <= tie and preferred):
                                    best = val
                                    arg = r0
                            A[s0, r1, h] = best
                            argA[b, s0, r1, h] = arg
        # stage 2: previous source 1 (O(n0 * n1 * G) fast path; exact fallback on ties or non-monotone edges)
        if kind1 == 0:
            for s0 in range(n0):
                for h in range(G):
                    r_max = 0
                    v_max = A[s0, 0, h]
                    v_sec = NEG
                    for r1 in range(1, n1):
                        v = A[s0, r1, h]
                        if v > v_max:
                            v_sec = v_max
                            v_max = v
                            r_max = r1
                        elif v > v_sec:
                            v_sec = v
                    if monotone_stay and v_max > neg_guard and v_sec < v_max - tie3:
                        for s1 in range(n1):
                            if s1 == r_max:
                                Bm[s0, s1, h] = v_max + lstay[eb, s1]
                                argB[b, s0, s1, h] = r_max
                            else:
                                lm = lmove[eb, s1]
                                vm = v_max + lm
                                vs = A[s0, s1, h] + lstay[eb, s1]
                                if (r_max < s1) != rev:
                                    k0, v0, k1, v1 = r_max, vm, s1, vs
                                else:
                                    k0, v0, k1, v1 = s1, vs, r_max, vm
                                best = NEG
                                arg = 0
                                if v0 > best + tie or (abs(v0 - best) <= tie and k0 == c1 and arg != c1):
                                    best = v0
                                    arg = k0
                                if v1 > best + tie or (abs(v1 - best) <= tie and k1 == c1 and arg != c1):
                                    best = v1
                                    arg = k1
                                Bm[s0, s1, h] = best
                                argB[b, s0, s1, h] = arg
                    else:
                        for s1 in range(n1):
                            ls = lstay[eb, s1]
                            lm = lmove[eb, s1]
                            best = NEG
                            arg = 0
                            for i in range(n1):
                                r1 = n1 - 1 - i if rev else i
                                val = A[s0, r1, h] + (ls if r1 == s1 else lm)
                                preferred = r1 == c1 and arg != c1
                                if val > best + tie or (abs(val - best) <= tie and preferred):
                                    best = val
                                    arg = r1
                            Bm[s0, s1, h] = best
                            argB[b, s0, s1, h] = arg
        else:
            for s0 in range(n0):
                for h in range(G):
                    r_fmax = 2
                    v_fmax = A[s0, 2, h]
                    v_fsec = NEG
                    for r1 in range(3, n1):
                        v = A[s0, r1, h]
                        if v > v_fmax:
                            v_fsec = v_fmax
                            v_fmax = v
                            r_fmax = r1
                        elif v > v_fsec:
                            v_fsec = v
                    fast1 = finite_linked and v_fmax > neg_guard and v_fsec < v_fmax - tie3
                    if fast1:
                        sc0 = A[s0, 0, h]
                        sc1 = A[s0, 1, h]
                        vf_exit = v_fmax + l_exit
                        for s1 in range(2):
                            v_0 = sc0 + (c_stay if s1 == 0 else c_swap)
                            v_1 = sc1 + (c_swap if s1 == 0 else c_stay)
                            best = NEG
                            arg = 0
                            if not rev:
                                if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c1 and arg != c1):
                                    best = v_0
                                    arg = 0
                                if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c1 and arg != c1):
                                    best = v_1
                                    arg = 1
                                if vf_exit > best + tie or (abs(vf_exit - best) <= tie and r_fmax == c1 and arg != c1):
                                    best = vf_exit
                                    arg = r_fmax
                            else:
                                if vf_exit > best + tie or (abs(vf_exit - best) <= tie and r_fmax == c1 and arg != c1):
                                    best = vf_exit
                                    arg = r_fmax
                                if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c1 and arg != c1):
                                    best = v_1
                                    arg = 1
                                if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c1 and arg != c1):
                                    best = v_0
                                    arg = 0
                            Bm[s0, s1, h] = best
                            argB[b, s0, s1, h] = arg
                        for l in range(S):
                            s1 = 2 + l
                            t_ent = l_ain + ldest[l]
                            v_0 = sc0 + t_ent
                            v_1 = sc1 + t_ent
                            best = NEG
                            arg = 0
                            if s1 == r_fmax:
                                v_f = v_fmax + (l_bstay + lstay[eb, l])
                                if not rev:
                                    if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c1 and arg != c1):
                                        best = v_0
                                        arg = 0
                                    if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c1 and arg != c1):
                                        best = v_1
                                        arg = 1
                                    if v_f > best + tie or (abs(v_f - best) <= tie and r_fmax == c1 and arg != c1):
                                        best = v_f
                                        arg = r_fmax
                                else:
                                    if v_f > best + tie or (abs(v_f - best) <= tie and r_fmax == c1 and arg != c1):
                                        best = v_f
                                        arg = r_fmax
                                    if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c1 and arg != c1):
                                        best = v_1
                                        arg = 1
                                    if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c1 and arg != c1):
                                        best = v_0
                                        arg = 0
                            else:
                                v_fm = v_fmax + (l_bstay + lmove[eb, l])
                                v_fs = A[s0, s1, h] + (l_bstay + lstay[eb, l])
                                if r_fmax < s1:
                                    lo_k, lo_v, hi_k, hi_v = r_fmax, v_fm, s1, v_fs
                                else:
                                    lo_k, lo_v, hi_k, hi_v = s1, v_fs, r_fmax, v_fm
                                if not rev:
                                    if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c1 and arg != c1):
                                        best = v_0
                                        arg = 0
                                    if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c1 and arg != c1):
                                        best = v_1
                                        arg = 1
                                    if lo_v > best + tie or (abs(lo_v - best) <= tie and lo_k == c1 and arg != c1):
                                        best = lo_v
                                        arg = lo_k
                                    if hi_v > best + tie or (abs(hi_v - best) <= tie and hi_k == c1 and arg != c1):
                                        best = hi_v
                                        arg = hi_k
                                else:
                                    if hi_v > best + tie or (abs(hi_v - best) <= tie and hi_k == c1 and arg != c1):
                                        best = hi_v
                                        arg = hi_k
                                    if lo_v > best + tie or (abs(lo_v - best) <= tie and lo_k == c1 and arg != c1):
                                        best = lo_v
                                        arg = lo_k
                                    if v_1 > best + tie or (abs(v_1 - best) <= tie and 1 == c1 and arg != c1):
                                        best = v_1
                                        arg = 1
                                    if v_0 > best + tie or (abs(v_0 - best) <= tie and 0 == c1 and arg != c1):
                                        best = v_0
                                        arg = 0
                            Bm[s0, s1, h] = best
                            argB[b, s0, s1, h] = arg
                    else:
                        for s1 in range(n1):
                            best = NEG
                            arg = 0
                            for i in range(n1):
                                r1 = n1 - 1 - i if rev else i
                                if r1 < 2 and s1 < 2:
                                    t1 = c_stay if r1 == s1 else c_swap
                                elif r1 < 2:
                                    t1 = l_ain + ldest[s1 - 2]
                                elif s1 >= 2:
                                    t1 = l_bstay + (lstay[eb, s1 - 2] if r1 == s1 else lmove[eb, s1 - 2])
                                else:
                                    t1 = l_exit
                                val = A[s0, r1, h] + t1
                                preferred = r1 == c1 and arg != c1
                                if val > best + tie or (abs(val - best) <= tie and preferred):
                                    best = val
                                    arg = r1
                            Bm[s0, s1, h] = best
                            argB[b, s0, s1, h] = arg
        # stage 3: previous gauge
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    best = NEG
                    arg = 0
                    for i in range(G):
                        h = G - 1 - i if rev else i
                        val = Bm[s0, s1, h] + TG[h, g]
                        preferred = h == g and arg != g
                        taken = val > best + tie or (abs(val - best) <= tie and preferred)
                        if taken:
                            best = val
                            arg = h
                    score[s0, s1, g] = best + em[s0, s1, g]
                    argC[b, s0, s1, g] = arg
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
                val = score[s0, s1, g]
                keep = s0 == cur0[B - 1] and s1 == cur1[B - 1] and g == 0
                preferred = keep
                taken = val > best + tie or (abs(val - best) <= tie and preferred)
                if taken:
                    best = val
                    a0 = s0
                    a1 = s1
                    ag = g
    path0 = np.empty(B, dtype=np.int32)
    path1 = np.empty(B, dtype=np.int32)
    gpath = np.empty(B, dtype=np.int32)
    s0, s1, g = a0, a1, ag
    for b in range(B - 1, -1, -1):
        path0[b] = s0
        path1[b] = s1
        gpath[b] = g
        if b == 0:
            break
        h = argC[b, s0, s1, g]
        r1 = argB[b, s0, s1, h]
        r0 = argA[b, s0, r1, h]
        s0, s1, g = r0, r1, h
    return path0, path1, gpath, best


@kernel(overloads=_OVERLOADS["objective"], cache=True, nogil=True)
def objective(E, X, V, par, lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest):
    """The joint log posterior (up to constants) of the current configuration: the sum of every sample's terms
    (row_terms), O(N B). The ascent evaluates moves by row_terms of the samples they change; this is its reference."""
    N = X.shape[0]
    B = X.shape[2]
    total = 0.0
    for n in range(N):
        for b in range(B):
            total += E[n, X[n, 0, b], X[n, 1, b], b]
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
                    total += slot_log_transition(1, ss, tt, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest)
    return total


@kernel(overloads=_OVERLOADS["row_terms"], cache=True, nogil=True)
def row_terms(E, X, V, par, rows, lstay, lmove, mstay, mmove, ain, astay, bout, init_copy, init_bottom, ldest):
    """float64 [R]: the objective's terms of samples ``rows`` [R] in the configuration X int64 [R, 2, B], V int8
    [R, 2, B] (row i holds sample rows[i]): its emissions, its homologues' label or chain transitions and its linked
    homologues' initial terms. A sample's terms read only its own labels and chains (a linked homologue's transitions
    depend on its source states, not on the copied labels: ⊥ entry draws a uniform label), so J is the sum of every
    sample's terms and a move changes J by the change in the terms of the samples whose labels or chains it alters.
    O(R B)."""
    R = rows.shape[0]
    B = X.shape[2]
    out = np.zeros(R)
    for i in range(R):
        n = rows[i]
        total = 0.0
        for b in range(B):
            total += E[n, X[i, 0, b], X[i, 1, b], b]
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
                    total += slot_log_transition(1, ss, tt, b, lstay, lmove, mstay, mmove, ain, astay, bout, ldest)
        out[i] = total
    return out


__all__ = [
    "evidence_terms",
    "subtree_terms",
    "slot_label",
    "slot_log_transition",
    "slot_init",
    "gauge_children_terms",
    "block_viterbi",
    "objective",
    "row_terms",
]
