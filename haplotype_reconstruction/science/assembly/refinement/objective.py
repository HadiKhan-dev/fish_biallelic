"""The refinement objective F and the max-plus site steps every kernel of this package uses.

Owns unordered diplotype recurrences and exact panel scores.
Must not choose K, read storage or configure runtime.
Method: docs/methods/founder_refinement.md#objective (RS01; RC02).


F(X) = sum over samples s of F_s(X), F_s a robust full-site Viterbi (max-path) score of
the sample's diplotype under a per-homologue founder-switch model on the panel X (log-probability-like:
the emissions below are clipped and centred, so F_s is not a literal log probability)
(K founder paths of prepared local rows). Each homologue follows its own K-state founder chain
with transition T = (1 - rho) I + rho / K between consecutive informative sites of the sample,
rho the map-derived reset probability of the gap (component_workspace.map_hazards: physical-edge hazards
reset_rate x Morgans composed over the sites the sample skips). Relative to staying, a homologue
that changes founder pays the cost c = log(1 - rho (1 - 1/K)) - log(rho / K) >= 0; the
panel-independent constants (start -2 log K, per site 2 log(1 - rho (1 - 1/K))) are the sample's
normaliser, added where scores of different K are compared (SweepEngine.per_sample). Both
homologues share rho, so the ordered K x K chain stays symmetric and reduces exactly to the
Q = K(K+1)/2 unordered pairs:

    U'{a, b} = max(U{a, b}, max(R[a], R[b]) - c, G - 2c) + e(d_ab),
    R[x] = max_y U{x, y}, G = max U,

O(Q + K) per site. The sites are the component's kept sites with at least one called local row of
the prepared block (a candidate-independent mask, workspace.kept) where the sample's evidence is not
exactly uniform. A pair's emission is that of its pair code (pair_code7): the dosage when both rows
are called; otherwise the predictive class of the unknown allele(s) under a uniform allele prior
(science.shared.emissions), one latent allele when both homologues copy the same uncalled row. Unobserved
sample calls and missing founder alleles are never imputed into the panel.

Robust emission of dosage d: max(log L~_d, CENTRED_FLOOR) with L~ the sample's centred likelihoods at the site
(the run's outlier mixture against the cohort law divided by the cohort likelihood; science.shared.emissions):
the log Bayes factor against a random member of the cohort, floored at its 4.20 value (window.site_values gives
the term; CENTER, the cohort law's term, is 0 and subtracted as the site is read).

Kernels read the log evidence and switch costs of a sample-site through a window
(window.py: a stretch of sites held in memory, anything else computed on the spot with the same
arithmetic), never through whole-component arrays; a whole-component kernel runs stretch by stretch,
covering each before it reads it. Window boundaries preserve the per-site arithmetic and recursion order.
The site recursions test once per stretch of a sample whether the window holds it (window.held) and then
read its columns directly; a stretch the window does not hold goes through the per-site accessors
(the *_reference kernels, which are also the reference the tests compare the direct route with). Both
routes take the same values through the same steps in the same order.

Site steps. Forward (carried) messages take the transition entering the site, then emit; backward
(stored) messages emit, then take the transition entering the site. A sample's first informative
site has no entering transition (cost +inf: the step leaves the row unchanged). The lexicographic
variants carry the switch cost of the maximum path and prefer, among exact score ties, the lower
switch cost (the coarse-move guard's genotype-fit term E = F + switch cost). Every kernel of the
package is built on these inline steps, so the forward recursion of a message kernel, its in-place
update, the score and the candidate kernels perform the same operations in the same order: their
values are bitwise equal, which the message updates' early stops and the proposal cache rely on.

Memory layout: a state's predictive pair code pair_code7(haps[first[q], j], haps[second[q], j])
is the same for every sample, so kernels read it from a site-major int8 table shared by all
samples. Every sample's chain is its own (samples run in parallel).
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel, ro_view

from ..prepared import ASSEMBLY_CODES, assembly_pair_code
from ..pairs import finish_transition, founder_maxima
from .emissions import CENTER
from .overloads import overloads_for
from .window import _ro_win, capacity, cover, held, held_site, locate, site_cost, site_logs, sites_of

# Largest pair-dosage strip (sites x states int8) allocated by chunked panel scoring
# (matches messages.DOSAGE_BYTES so pair tables stay L3-resident and concurrent waves fit memory).
SCORE_DOSAGE_BYTES = 32 * 1024**2


@kernel(overloads=overloads_for(__name__, "pair_code7"), cache=True, inline="always", nogil=True)
def pair_code7(x, y):
    """Pair code of two coded alleles (called allele 0/1, or -2 - prepared row when uncalled): dosage
    0-2 when both are called, 3 + the known allele when one is, else 6 when both copy the same
    prepared row (one latent allele) and 5 when they do not (science.shared.emissions.pair_code)."""
    if x > 1 or y > 1:
        a = 2 + (x - 2) % 6 if x > 1 else x
        b = 2 + (y - 2) % 6 if y > 1 else y
        return assembly_pair_code(a, b, x == y)
    if x >= 0 and y >= 0:
        return x + y
    if x >= 0:
        return 3 + x
    if y >= 0:
        return 3 + y
    return 6 if x == y else 5


@kernel(overloads=overloads_for(__name__, "unordered_pairs"), cache=True, inline="always", nogil=True)
def unordered_pairs(founders):
    """The Q = K(K+1)/2 unordered states (first[q] <= second[q]) in upper-triangle order."""
    first = np.empty(founders * (founders + 1) // 2, np.int64)
    second = np.empty_like(first)
    state = 0
    for a in range(founders):
        for b in range(a, founders):
            first[state], second[state] = a, b
            state += 1
    return first, second


@kernel(overloads=overloads_for(__name__, "pair_founders"), cache=True, inline="always", nogil=True)
def pair_founders(states):
    """K of a row of Q = K(K+1)/2 unordered states."""
    founders = np.int64(1)
    while founders * (founders + 1) // 2 < states:
        founders += 1
    return founders


@kernel(overloads=overloads_for(__name__, "selected_alleles"), parallel=True, cache=True, nogil=True)
def selected_alleles(leaves, offsets, selected):
    """int16 (K, L) coded alleles of the panel `selected` (K x B prepared-row indices): founder k's
    alleles on block b are row selected[k, b] of leaves[b].

    One task per block, which reads its leaf from the typed List once: a List element read inside
    a parallel loop updates a reference count shared by all threads, and a row copy is too little
    work to hide it."""
    founders, blocks = selected.shape
    result = np.empty((founders, offsets[-1]), np.int16)
    for block_index in prange(blocks):
        block = np.int64(block_index)
        leaf = leaves[block]
        for founder in range(founders):
            result[founder, offsets[block] : offsets[block + 1]] = leaf[selected[founder, block]]
    return result


_selected_alleles_kernel = selected_alleles


def selected_alleles(leaves, offsets, selected):
    """Python boundary normalising ``offsets`` and ``selected`` to zero-copy read-only views."""
    return _selected_alleles_kernel(leaves, ro_view(offsets), ro_view(selected))


selected_alleles.__doc__ = _selected_alleles_kernel.__doc__
selected_alleles.kernel_declaration = _selected_alleles_kernel.kernel_declaration  # type: ignore[attr-defined]
selected_alleles.overloads = _selected_alleles_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "pair_dosages"), cache=True, parallel=True, nogil=True)
def pair_dosages(haps, first, second, lo, hi):
    """Site-major predictive pair codes at sites [lo, hi): out[j - lo, q] =
    pair_code7(haps[first[q], j], haps[second[q], j]) (int8)."""
    states = len(first)
    out = np.empty((hi - lo, states), np.int8)
    for j in prange(lo, hi):
        for q in range(states):
            out[j - lo, q] = pair_code7(haps[first[q], j], haps[second[q], j])
    return out


# ------------------------------------------------------------------ inline site steps
@kernel(overloads=overloads_for(__name__, "row_max"), cache=True, inline="always", nogil=True)
def row_max(row):
    """max(row) of a non-empty row (no NaN): eight interleaved running maxima, then combined. The
    maximum of the same values as a sequential scan, without its serial dependence chain (every
    message and score kernel takes one per informative site)."""
    n = len(row)
    m0 = row[0]
    m1 = m0
    m2 = m0
    m3 = m0
    m4 = m0
    m5 = m0
    m6 = m0
    m7 = m0
    q = 1
    while q + 8 <= n:
        if row[q] > m0:
            m0 = row[q]
        if row[q + 1] > m1:
            m1 = row[q + 1]
        if row[q + 2] > m2:
            m2 = row[q + 2]
        if row[q + 3] > m3:
            m3 = row[q + 3]
        if row[q + 4] > m4:
            m4 = row[q + 4]
        if row[q + 5] > m5:
            m5 = row[q + 5]
        if row[q + 6] > m6:
            m6 = row[q + 6]
        if row[q + 7] > m7:
            m7 = row[q + 7]
        q += 8
    while q < n:
        if row[q] > m0:
            m0 = row[q]
        q += 1
    if m1 > m0:
        m0 = m1
    if m2 > m0:
        m0 = m2
    if m3 > m0:
        m0 = m3
    if m4 > m0:
        m0 = m4
    if m5 > m0:
        m0 = m5
    if m6 > m0:
        m0 = m6
    if m7 > m0:
        m0 = m7
    return m0


# Scale-safe Lagrangian tie-break constants (D07-09): strictly transitive (exact Bellman optimality and
# forward/backward duality), immune to +/-1..100 ULP float drift while preserving exact scores well below 1e-9 nats.
_LEX_COST_EPS = 2.0**-45
_LEX_COUNT_EPS = 2.0**-38


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_better_eps(v, k, w, l, eps):
    """(v, k) beats (w, l) under Lagrangian tie-break (v - eps * k, -k), safe for -inf."""
    if not math.isfinite(w):
        return math.isfinite(v) or v > w
    if not math.isfinite(v):
        return False
    dv = (v - w) - eps * (k - l)
    return dv > 0.0 or (dv == 0.0 and k < l)


@kernel(overloads=overloads_for(__name__, "lex_better"), cache=True, inline="always", nogil=True)
def lex_better(v, k, w, l):
    """(v, k) beats (w, l) lexicographically: higher score, then lower switch cost (ULP-immune Lagrangian)."""
    return _lex_better_eps(v, k, w, l, _LEX_COST_EPS)


@kernel(overloads=overloads_for(__name__, "transition_lex"), cache=True, inline="always", nogil=True)
def transition_lex(row, cst, c, R, Rc):
    """transition() on the lexicographic pair (score, switch cost of the maximum path): among score ties
    (resolved via ULP-immune Lagrangian tie-break) the lower switch cost; a one-homologue change adds c,
    a change of both 2c (the stay route wins ties, then the first founder's route). R, Rc: float64 (K,)."""
    if not c < np.inf:
        return
    K = len(R)
    lex_founder_maxima(row, cst, R, Rc)
    G = R[0]
    Gc = Rc[0]
    for x in range(1, K):
        take = lex_better(R[x], Rc[x], G, Gc)
        G = R[x] if take else G
        Gc = Rc[x] if take else Gc
    both = G - 2.0 * c
    both_c = Gc + 2.0 * c
    q = 0
    for a in range(K):
        ra = R[a]
        rac = Rc[a]
        for t in range(K - a):
            rb = R[a + t]
            rbc = Rc[a + t]
            useb = lex_better(rb, rbc, ra, rac)
            w = (rb if useb else ra) - c
            wc = (rbc if useb else rac) + c
            v = row[q + t]
            k = cst[q + t]
            take = lex_better(w, wc, v, k)
            v = w if take else v
            k = wc if take else k
            take = lex_better(both, both_c, v, k)
            row[q + t] = both if take else v
            cst[q + t] = both_c if take else k
        q += K - a


@kernel(overloads=overloads_for(__name__, "emit"), cache=True, inline="always", nogil=True)
def emit(row, dos, i, e):
    """row[q] += the centred emission of pair code dos[i, q] (e: the site's uncentred log evidence of
    the predictive codes, window.site_logs), every state."""
    for q in range(len(row)):
        row[q] += e[dos[i, q]] - CENTER


@kernel(overloads=overloads_for(__name__, "centred"), cache=True, inline="always", nogil=True)
def centred(e, ec):
    """ec[code] = e[code] - CENTER, the subtraction emit() makes per state, once per site."""
    for x in range(min(len(e), len(ec))):
        ec[x] = e[x] - CENTER


@kernel(overloads=overloads_for(__name__, "fused_step"), cache=True, inline="always", nogil=True)
def fused_step(row, c, R, Rn, ec, dos, i, scanned):
    """Complete transition(row, c, R) (c finite; R the founder maxima of row when scanned, else
    computed here) then the emission ec[dos[i, q]], in one pass over the states that also collects
    the emitted row's founder maxima into Rn in founder_maxima()'s order. Every state takes the
    same operations in the same order as transition() then emit(), and Rn's maxima are taken over
    the same values in the same order, so rows and maxima are bitwise theirs (about 25% fewer
    cycles per state: the separate scan pass of the next transition is gone)."""
    K = len(R)
    if not scanned:
        founder_maxima(row, R)
    G = R[0]
    for x in range(1, K):
        G = max(G, R[x])
    both = G - 2.0 * c
    for x in range(K):
        Rn[x] = -np.inf
    q = 0
    for a in range(K):
        ra = R[a]
        m = Rn[a]
        for t in range(K - a):
            v = max(max(row[q + t], max(ra, R[a + t]) - c), both) + ec[dos[i, q + t]]
            row[q + t] = v
            m = max(m, v)
            Rn[a + t] = max(Rn[a + t], v)
        Rn[a] = m
        q += K - a


@kernel(overloads=overloads_for(__name__, "emit_scan"), cache=True, inline="always", nogil=True)
def emit_scan(row, Rn, ec, dos, i):
    """emit() with centred evidence ec, collecting the emitted row's founder maxima into Rn
    (founder_maxima()'s order)."""
    K = len(Rn)
    for x in range(K):
        Rn[x] = -np.inf
    q = 0
    for a in range(K):
        m = Rn[a]
        for t in range(K - a):
            v = row[q + t] + ec[dos[i, q + t]]
            row[q + t] = v
            m = max(m, v)
            Rn[a + t] = max(Rn[a + t], v)
        Rn[a] = m
        q += K - a


@kernel(overloads=(), cache=True, nogil=True)
def forward_sites_reference(row, dos, lo, win, s, j0, j1, R, e):
    """forward_sites() through the per-site accessors (locate, site_logs, site_cost): the route of a stretch
    the window does not hold, and the reference of the direct route."""
    K = len(R)
    Rn = np.empty(K)
    ec = np.empty(ASSEMBLY_CODES)
    scanned = False
    for j in range(j0, j1):
        f, k, r = locate(win, s, j)
        if not site_logs(win, s, f, k, r, e):
            continue
        centred(e, ec)
        c = site_cost(win, s, f, k, r)
        if c < np.inf:
            fused_step(row, c, R, Rn, ec, dos, j - lo, scanned)
        else:
            emit_scan(row, Rn, ec, dos, j - lo)
        for x in range(K):
            R[x] = Rn[x]
        scanned = True


@kernel(overloads=overloads_for(__name__, "forward_sites"), cache=True, inline="always", nogil=True)
def forward_sites(row, dos, lo, win, s, j0, j1, R, e):
    """Carry sample s's forward message row over sites [j0, j1) of the window's orientation: per
    informative site the transition entering it (its switch cost) then its emission (dosage rows
    dos[j - lo]). R: (K,) and e: (7,) scratch.

    Each site's transition and emission run as one pass (fused_step) that also takes
    the founder maxima the next site's transition reads; bitwise transition() then emit().

    A stretch the window holds (window.held) is read column by column: the residency and orientation
    tests of the per-site accessors are made once, and the loop holds only the steps. The values and
    their order are forward_sites_reference()'s."""
    k, step, r = held(win, s, j0, j1)
    if step == 0:
        forward_sites_reference(row, dos, lo, win, s, j0, j1, R, e)
    else:
        K = len(R)
        Rn = np.empty(K)
        ec = np.empty(ASSEMBLY_CODES)
        costs = win[7]
        scanned = False
        for j in range(j0, j1):
            if held_site(win, r, k, ec):
                c = costs[r, k]
                if c < np.inf:
                    fused_step(row, c, R, Rn, ec, dos, j - lo, scanned)
                else:
                    emit_scan(row, Rn, ec, dos, j - lo)
                for x in range(K):
                    R[x] = Rn[x]
                scanned = True
            k += step


@kernel(overloads=(), cache=True, nogil=True)
def backward_sites_reference(row, dos, lo, win, s, j0, j1, R, e):
    """backward_sites() through the per-site accessors: the route of a stretch the window does not hold,
    and the reference of the direct route."""
    K = len(R)
    Rn = np.empty(K)
    ec = np.empty(ASSEMBLY_CODES)
    owed = False
    owed_c = 0.0
    for j in range(j1 - 1, j0 - 1, -1):
        f, k, r = locate(win, s, j)
        if not site_logs(win, s, f, k, r, e):
            continue
        centred(e, ec)
        if owed:
            fused_step(row, owed_c, R, Rn, ec, dos, j - lo, True)
        else:
            emit_scan(row, Rn, ec, dos, j - lo)
        for x in range(K):
            R[x] = Rn[x]
        c = site_cost(win, s, f, k, r)
        owed = c < np.inf
        owed_c = c
    if owed:
        finish_transition(row, owed_c, R)


@kernel(overloads=overloads_for(__name__, "backward_sites"), cache=True, inline="always", nogil=True)
def backward_sites(row, dos, lo, win, s, j0, j1, R, e):
    """Carry sample s's backward (stored-convention) row over sites [j0, j1) from right to left:
    per informative site its emission, then the transition entering it.

    A site's transition is completed in the same pass as the next site's emission
    (fused_step), which also takes that site's founder maxima; the last transition is completed
    alone. Bitwise emit() then transition() per site. A held stretch is read column by column
    (forward_sites); the values and their order are backward_sites_reference()'s."""
    k, step, r = held(win, s, j0, j1)
    if step == 0:
        backward_sites_reference(row, dos, lo, win, s, j0, j1, R, e)
    else:
        K = len(R)
        Rn = np.empty(K)
        ec = np.empty(ASSEMBLY_CODES)
        costs = win[7]
        owed = False
        owed_c = 0.0
        k += (j1 - 1 - j0) * step
        for j in range(j1 - 1, j0 - 1, -1):
            if held_site(win, r, k, ec):
                if owed:
                    fused_step(row, owed_c, R, Rn, ec, dos, j - lo, True)
                else:
                    emit_scan(row, Rn, ec, dos, j - lo)
                for x in range(K):
                    R[x] = Rn[x]
                c = costs[r, k]
                owed = c < np.inf
                owed_c = c
            k -= step
        if owed:
            finish_transition(row, owed_c, R)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_founder_maxima_eps(row, cst, R, Rc, eps):
    """Founder maxima with explicit Lagrangian tie-break tolerance ``eps``."""
    K = len(R)
    for x in range(K):
        R[x] = -np.inf
        Rc[x] = 0
    q = 0
    for a in range(K):
        m = R[a]
        mc = Rc[a]
        for t in range(K - a):
            v = row[q + t]
            k = cst[q + t]
            take = _lex_better_eps(v, k, m, mc, eps)
            m = v if take else m
            mc = k if take else mc
            r = R[a + t]
            rc = Rc[a + t]
            take = _lex_better_eps(v, k, r, rc, eps)
            R[a + t] = v if take else r
            Rc[a + t] = k if take else rc
        R[a] = m
        Rc[a] = mc
        q += K - a


@kernel(overloads=overloads_for(__name__, "lex_founder_maxima"), cache=True, inline="always", nogil=True)
def lex_founder_maxima(row, cst, R, Rc):
    """(R[x], Rc[x]) = the lexicographic maximum (score, then lower switch cost) of the states containing
    founder x: transition_lex()'s first scan, with its comparisons in its order."""
    _lex_founder_maxima_eps(row, cst, R, Rc, _LEX_COST_EPS)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_fused_step_inc(row, cst, c, inc, R, Rc, Rn, Rcn, ec, dos, i, emit_here, eps=_LEX_COST_EPS):
    """Fused lexicographic transition + optional emission + next-site maxima scan with switch increment ``inc``
    (``c`` for float64 switch-cost lex, ``1`` for int64 switch-count lex)."""
    K = len(R)
    G = R[0]
    Gc = Rc[0]
    for x in range(1, K):
        take = _lex_better_eps(R[x], Rc[x], G, Gc, eps)
        G = R[x] if take else G
        Gc = Rc[x] if take else Gc
    both = G - 2.0 * c
    both_c = Gc + 2 * inc
    for x in range(K):
        Rn[x] = -np.inf
        Rcn[x] = 0
    q = 0
    for a in range(K):
        ra = R[a]
        rac = Rc[a]
        m = Rn[a]
        mc = Rcn[a]
        for t in range(K - a):
            rb = R[a + t]
            rbc = Rc[a + t]
            useb = _lex_better_eps(rb, rbc, ra, rac, eps)
            w = (rb if useb else ra) - c
            wc = (rbc if useb else rac) + inc
            v = row[q + t]
            k = cst[q + t]
            take = _lex_better_eps(w, wc, v, k, eps)
            v = w if take else v
            k = wc if take else k
            take = _lex_better_eps(both, both_c, v, k, eps)
            v = both if take else v
            k = both_c if take else k
            if emit_here:
                v += ec[dos[i, q + t]]
            row[q + t] = v
            cst[q + t] = k
            take = _lex_better_eps(v, k, m, mc, eps)
            m = v if take else m
            mc = k if take else mc
            r = Rn[a + t]
            rc = Rcn[a + t]
            take = _lex_better_eps(v, k, r, rc, eps)
            Rn[a + t] = v if take else r
            Rcn[a + t] = k if take else rc
        Rn[a] = m
        Rcn[a] = mc
        q += K - a


@kernel(overloads=overloads_for(__name__, "lex_fused_step"), cache=True, inline="always", nogil=True)
def lex_fused_step(row, cst, c, R, Rc, Rn, Rcn, ec, dos, i, emit_here):
    """Complete the rest of transition_lex(row, cst, c, R, Rc) given (R, Rc) = lex_founder_maxima(row, cst)
    (c finite), then, when emit_here, emit()'s addition ec[dos[i, q]] (ec = the site's e[code] - CENTER), in one
    pass over the states that also collects the resulting row's founder maxima into (Rn, Rcn) with
    lex_founder_maxima()'s comparisons in its order."""
    _lex_fused_step_inc(row, cst, c, c, R, Rc, Rn, Rcn, ec, dos, i, emit_here, _LEX_COST_EPS)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _lex_emit_scan_eps(row, cst, Rn, Rcn, ec, dos, i, eps):
    """emit() with centred evidence ec and explicit Lagrangian tie-break tolerance ``eps``."""
    K = len(Rn)
    for x in range(K):
        Rn[x] = -np.inf
        Rcn[x] = 0
    q = 0
    for a in range(K):
        m = Rn[a]
        mc = Rcn[a]
        for t in range(K - a):
            v = row[q + t] + ec[dos[i, q + t]]
            k = cst[q + t]
            row[q + t] = v
            take = _lex_better_eps(v, k, m, mc, eps)
            m = v if take else m
            mc = k if take else mc
            r = Rn[a + t]
            rc = Rcn[a + t]
            take = _lex_better_eps(v, k, r, rc, eps)
            Rn[a + t] = v if take else r
            Rcn[a + t] = k if take else rc
        Rn[a] = m
        Rcn[a] = mc
        q += K - a


@kernel(overloads=overloads_for(__name__, "lex_emit_scan"), cache=True, inline="always", nogil=True)
def lex_emit_scan(row, cst, Rn, Rcn, ec, dos, i):
    """emit() with centred evidence ec, collecting the emitted row's founder maxima into (Rn, Rcn)
    (lex_founder_maxima()'s comparisons in its order)."""
    _lex_emit_scan_eps(row, cst, Rn, Rcn, ec, dos, i, _LEX_COST_EPS)


@kernel(overloads=(), cache=True, inline="always", nogil=True, error_model="numpy")
def _lex_fast_init(row, cst, eff):
    """Initialize shifted Lagrangian ``eff[q] = (row[q] - r_off) - _LEX_COST_EPS * (cst[q] - c_off)`` if all finite."""
    states = len(row)
    r_off = -np.inf
    c_off = 0.0
    for q in range(states):
        rq = row[q]
        cq = cst[q]
        if not (math.isfinite(rq) and math.isfinite(cq)):
            return False, 0.0, 0.0
        if rq > r_off:
            r_off = rq
            c_off = cq
    for q in range(states):
        eff[q] = (row[q] - r_off) - _LEX_COST_EPS * (cst[q] - c_off)
    return True, r_off, c_off


@kernel(overloads=(), cache=True, inline="always", nogil=True, error_model="numpy")
def _lex_fast_step(eff, cst, c, R, Rc, Rn, Rcn, S, Sc, ec, dos, i, emit_here, scanned, r_off):
    """Shifted-Lagrangian lex transition + optional emission + founder-max scan (F017/F021).

    Maintains ``eff[q] = (row[q] - r_off) - _LEX_COST_EPS * (cst[q] - c_off)`` with exact tie-breaking
    ``(va > vb) | ((va == vb) & (ka < kb))`` and periodic rescaling at ``|G| > 4.0`` so ``|eff|`` stays
    bounded and ULP stays well below ``_LEX_COST_EPS * c``; hoists ``both`` into O(K) ``(S, Sc)``.
    """
    K = len(R)
    states = len(eff)
    if not scanned:
        for x in range(K):
            R[x] = -np.inf
            Rc[x] = 0.0
        q = 0
        for a in range(K):
            m = R[a]
            mc = Rc[a]
            for t in range(K - a):
                v = eff[q + t]
                k = cst[q + t]
                t1 = (v > m) | ((v == m) & (k < mc))
                m = v if t1 else m
                mc = k if t1 else mc
                r = R[a + t]
                rc = Rc[a + t]
                t2 = (v > r) | ((v == r) & (k < rc))
                R[a + t] = v if t2 else r
                Rc[a + t] = k if t2 else rc
            R[a] = m
            Rc[a] = mc
            q += K - a
    G = R[0]
    Gc = Rc[0]
    for x in range(1, K):
        rx = R[x]
        rxc = Rc[x]
        tg = (rx > G) | ((rx == G) & (rxc < Gc))
        G = rx if tg else G
        Gc = rxc if tg else Gc
    if abs(G) > 1.0 and math.isfinite(G):
        for q in range(states):
            eff[q] -= G
        for x in range(K):
            R[x] -= G
        r_off += G
        G = 0.0
    c_eff = c * (1.0 + _LEX_COST_EPS)
    both = G - 2.0 * c_eff
    both_c = Gc + 2.0 * c
    for x in range(K):
        w = R[x] - c_eff
        wc = Rc[x] + c
        tb = (both > w) | ((both == w) & (both_c < wc))
        S[x] = both if tb else w
        Sc[x] = both_c if tb else wc
        Rn[x] = -np.inf
        Rcn[x] = 0.0
    q = 0
    for a in range(K):
        sa = S[a]
        sac = Sc[a]
        m = Rn[a]
        mc = Rcn[a]
        for t in range(K - a):
            sb = S[a + t]
            sbc = Sc[a + t]
            ub = (sb > sa) | ((sb == sa) & (sbc < sac))
            w = sb if ub else sa
            wc = sbc if ub else sac
            v = eff[q + t]
            k = cst[q + t]
            t1 = (w > v) | ((w == v) & (wc < k))
            v = w if t1 else v
            k = wc if t1 else k
            if emit_here:
                v += ec[dos[i, q + t]]
            eff[q + t] = v
            cst[q + t] = k
            t3 = (v > m) | ((v == m) & (k < mc))
            m = v if t3 else m
            mc = k if t3 else mc
            r = Rn[a + t]
            rc = Rcn[a + t]
            t4 = (v > r) | ((v == r) & (k < rc))
            Rn[a + t] = v if t4 else r
            Rcn[a + t] = k if t4 else rc
        Rn[a] = m
        Rcn[a] = mc
        q += K - a
    return r_off


@kernel(overloads=(), cache=True, inline="always", nogil=True, error_model="numpy")
def _lex_fast_emit(eff, cst, Rn, Rcn, ec, dos, i):
    """Shifted-Lagrangian emission + founder-max scan when ``c == +inf``."""
    K = len(Rn)
    for x in range(K):
        Rn[x] = -np.inf
        Rcn[x] = 0.0
    q = 0
    for a in range(K):
        m = Rn[a]
        mc = Rcn[a]
        for t in range(K - a):
            v = eff[q + t] + ec[dos[i, q + t]]
            k = cst[q + t]
            eff[q + t] = v
            t1 = (v > m) | ((v == m) & (k < mc))
            m = v if t1 else m
            mc = k if t1 else mc
            r = Rn[a + t]
            rc = Rcn[a + t]
            t2 = (v > r) | ((v == r) & (k < rc))
            Rn[a + t] = v if t2 else r
            Rcn[a + t] = k if t2 else rc
        Rn[a] = m
        Rcn[a] = mc
        q += K - a


@kernel(overloads=(), cache=True, inline="always", nogil=True, error_model="numpy")
def _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, scanned):
    """Recover exact ``row`` (and ``R`` if scanned) from shifted Lagrangian ``eff``."""
    for q in range(len(row)):
        row[q] = eff[q] + r_off + _LEX_COST_EPS * (cst[q] - c_off)
    if scanned:
        for x in range(len(R)):
            R[x] = R[x] + r_off + _LEX_COST_EPS * (Rc[x] - c_off)


@kernel(overloads=(), cache=True, nogil=True)
def forward_sites_lex_reference(row, cst, dos, lo, win, s, j0, j1, R, Rc, e):
    """forward_sites_lex() through the per-site accessors: the route of a stretch the window does not hold,
    and the reference of the direct route."""
    K = len(R)
    Rn = np.empty(K)
    Rcn = np.empty(K)
    S = np.empty(K)
    Sc = np.empty(K)
    eff = np.empty(len(row))
    ec = np.empty(ASSEMBLY_CODES)
    scanned = False
    touched = False
    fast_ok = False
    r_off = 0.0
    c_off = 0.0
    for j in range(j0, j1):
        f, k, r = locate(win, s, j)
        if not site_logs(win, s, f, k, r, e):
            continue
        if not touched:
            fast_ok, r_off, c_off = _lex_fast_init(row, cst, eff)
            touched = True
        centred(e, ec)
        c = site_cost(win, s, f, k, r)
        if fast_ok and 0.0 < c < 0.05:
            _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, scanned)
            fast_ok = False
        if fast_ok:
            if c < np.inf:
                r_off = _lex_fast_step(eff, cst, c, R, Rc, Rn, Rcn, S, Sc, ec, dos, j - lo, True, scanned, r_off)
            else:
                _lex_fast_emit(eff, cst, Rn, Rcn, ec, dos, j - lo)
        else:
            if c < np.inf:
                if not scanned:
                    lex_founder_maxima(row, cst, R, Rc)
                lex_fused_step(row, cst, c, R, Rc, Rn, Rcn, ec, dos, j - lo, True)
            else:
                lex_emit_scan(row, cst, Rn, Rcn, ec, dos, j - lo)
        for x in range(K):
            R[x] = Rn[x]
            Rc[x] = Rcn[x]
        scanned = True
    if touched and fast_ok:
        _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, scanned)


@kernel(overloads=overloads_for(__name__, "forward_sites_lex"), cache=True, inline="always", nogil=True)
def forward_sites_lex(row, cst, dos, lo, win, s, j0, j1, R, Rc, e):
    """forward_sites() with the lexicographic switch costs.

    Each site's transition and emission run as one pass (shifted Lagrangian when finite, falling back
    to ``lex_fused_step`` on non-finite inputs) that also takes the founder maxima the next site's
    transition reads. A held stretch is read column by column (forward_sites); the values and their
    order are forward_sites_lex_reference()'s."""
    k, step, r = held(win, s, j0, j1)
    if step == 0:
        forward_sites_lex_reference(row, cst, dos, lo, win, s, j0, j1, R, Rc, e)
    else:
        K = len(R)
        Rn = np.empty(K)
        Rcn = np.empty(K)
        S = np.empty(K)
        Sc = np.empty(K)
        eff = np.empty(len(row))
        ec = np.empty(ASSEMBLY_CODES)
        costs = win[7]
        scanned = False
        touched = False
        fast_ok = False
        r_off = 0.0
        c_off = 0.0
        for j in range(j0, j1):
            if held_site(win, r, k, ec):
                if not touched:
                    fast_ok, r_off, c_off = _lex_fast_init(row, cst, eff)
                    touched = True
                c = costs[r, k]
                if fast_ok and 0.0 < c < 0.05:
                    _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, scanned)
                    fast_ok = False
                if fast_ok:
                    if c < np.inf:
                        r_off = _lex_fast_step(eff, cst, c, R, Rc, Rn, Rcn, S, Sc, ec, dos, j - lo, True, scanned, r_off)
                    else:
                        _lex_fast_emit(eff, cst, Rn, Rcn, ec, dos, j - lo)
                else:
                    if c < np.inf:
                        if not scanned:
                            lex_founder_maxima(row, cst, R, Rc)
                        lex_fused_step(row, cst, c, R, Rc, Rn, Rcn, ec, dos, j - lo, True)
                    else:
                        lex_emit_scan(row, cst, Rn, Rcn, ec, dos, j - lo)
                for x in range(K):
                    R[x] = Rn[x]
                    Rc[x] = Rcn[x]
                scanned = True
            k += step
        if touched and fast_ok:
            _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, scanned)


@kernel(overloads=(), cache=True, nogil=True)
def backward_sites_lex_reference(row, cst, dos, lo, win, s, j0, j1, R, Rc, e):
    """backward_sites_lex() through the per-site accessors: the route of a stretch the window does not hold,
    and the reference of the direct route."""
    K = len(R)
    Rn = np.empty(K)
    Rcn = np.empty(K)
    S = np.empty(K)
    Sc = np.empty(K)
    eff = np.empty(len(row))
    ec = np.empty(ASSEMBLY_CODES)
    owed = False
    owed_c = 0.0
    touched = False
    fast_ok = False
    r_off = 0.0
    c_off = 0.0
    for j in range(j1 - 1, j0 - 1, -1):
        f, k, r = locate(win, s, j)
        if not site_logs(win, s, f, k, r, e):
            continue
        if not touched:
            fast_ok, r_off, c_off = _lex_fast_init(row, cst, eff)
            touched = True
        centred(e, ec)
        if fast_ok and owed and 0.0 < owed_c < 0.05:
            _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, True)
            fast_ok = False
        if fast_ok:
            if owed:
                r_off = _lex_fast_step(eff, cst, owed_c, R, Rc, Rn, Rcn, S, Sc, ec, dos, j - lo, True, True, r_off)
            else:
                _lex_fast_emit(eff, cst, Rn, Rcn, ec, dos, j - lo)
        else:
            if owed:
                lex_fused_step(row, cst, owed_c, R, Rc, Rn, Rcn, ec, dos, j - lo, True)
            else:
                lex_emit_scan(row, cst, Rn, Rcn, ec, dos, j - lo)
        for x in range(K):
            R[x] = Rn[x]
            Rc[x] = Rcn[x]
        c = site_cost(win, s, f, k, r)
        owed = c < np.inf
        owed_c = c
    if owed:
        if fast_ok and 0.0 < owed_c < 0.05:
            _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, True)
            fast_ok = False
        if fast_ok:
            r_off = _lex_fast_step(eff, cst, owed_c, R, Rc, Rn, Rcn, S, Sc, ec, dos, 0, False, True, r_off)
            for x in range(K):
                R[x] = Rn[x]
                Rc[x] = Rcn[x]
        else:
            lex_fused_step(row, cst, owed_c, R, Rc, Rn, Rcn, ec, dos, 0, False)
    if touched and fast_ok:
        _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, True)


@kernel(overloads=overloads_for(__name__, "backward_sites_lex"), cache=True, inline="always", nogil=True)
def backward_sites_lex(row, cst, dos, lo, win, s, j0, j1, R, Rc, e):
    """backward_sites() with the lexicographic switch costs.

    A site's transition is completed in the same pass as the next site's emission
    (shifted Lagrangian when finite, falling back to ``lex_fused_step``), which also takes that
    site's founder maxima; the last transition is completed alone. A held stretch is read column by
    column (forward_sites); the values and their order are backward_sites_lex_reference()'s."""
    k, step, r = held(win, s, j0, j1)
    if step == 0:
        backward_sites_lex_reference(row, cst, dos, lo, win, s, j0, j1, R, Rc, e)
    else:
        K = len(R)
        Rn = np.empty(K)
        Rcn = np.empty(K)
        S = np.empty(K)
        Sc = np.empty(K)
        eff = np.empty(len(row))
        ec = np.empty(ASSEMBLY_CODES)
        costs = win[7]
        owed = False
        owed_c = 0.0
        touched = False
        fast_ok = False
        r_off = 0.0
        c_off = 0.0
        k += (j1 - 1 - j0) * step
        for j in range(j1 - 1, j0 - 1, -1):
            if held_site(win, r, k, ec):
                if not touched:
                    fast_ok, r_off, c_off = _lex_fast_init(row, cst, eff)
                    touched = True
                if fast_ok and owed and 0.0 < owed_c < 0.05:
                    _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, True)
                    fast_ok = False
                if fast_ok:
                    if owed:
                        r_off = _lex_fast_step(eff, cst, owed_c, R, Rc, Rn, Rcn, S, Sc, ec, dos, j - lo, True, True, r_off)
                    else:
                        _lex_fast_emit(eff, cst, Rn, Rcn, ec, dos, j - lo)
                else:
                    if owed:
                        lex_fused_step(row, cst, owed_c, R, Rc, Rn, Rcn, ec, dos, j - lo, True)
                    else:
                        lex_emit_scan(row, cst, Rn, Rcn, ec, dos, j - lo)
                for x in range(K):
                    R[x] = Rn[x]
                    Rc[x] = Rcn[x]
                c = costs[r, k]
                owed = c < np.inf
                owed_c = c
            k -= step
        if owed:
            if fast_ok and 0.0 < owed_c < 0.05:
                _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, True)
                fast_ok = False
            if fast_ok:
                r_off = _lex_fast_step(eff, cst, owed_c, R, Rc, Rn, Rcn, S, Sc, ec, dos, 0, False, True, r_off)
                for x in range(K):
                    R[x] = Rn[x]
                    Rc[x] = Rcn[x]
            else:
                lex_fused_step(row, cst, owed_c, R, Rc, Rn, Rcn, ec, dos, 0, False)
        if touched and fast_ok:
            _lex_fast_finish(row, cst, eff, R, Rc, r_off, c_off, True)


@kernel(overloads=overloads_for(__name__, "normalise"), cache=True, inline="always", nogil=True)
def normalise(row):
    """Subtract the maximum (returned) so a block-boundary message has maximum 0; x - x = +0, so
    normalised messages hold no negative zero and equal values are equal bits."""
    m = row_max(row)
    if math.isfinite(m):
        for q in range(len(row)):
            row[q] -= m
    return m


# ------------------------------------------------------------------ per-sample scores
# The whole-component score kernels run stretch by stretch (at most the window's capacity of sites, the
# whole component for a resident window), each sample's row carried from stretch to stretch: the same
# site steps in the same order as one pass.
@kernel(overloads=(), cache=True, nogil=True)
def _score_dosages_sample(rows, s, s0, dosages, dos_base, win, lo, hi, founders):
    """Advance one sample's forward score row over ``[lo, hi)`` using a hoisted dosage table."""
    R = np.empty(founders)
    e = np.empty(ASSEMBLY_CODES)
    forward_sites(rows[s - s0], dosages, dos_base, win, s, lo, hi, R, e)


@kernel(overloads=(), cache=True, nogil=True)
def _score_direct_sample(rows, s, s0, haps, win, lo, hi, founders):
    """Advance one sample's forward score row over ``[lo, hi)`` directly from coded alleles."""
    R = np.empty(founders)
    e = np.empty(ASSEMBLY_CODES)
    forward_sites_direct(rows[s - s0], haps, np.int64(0), win, s, lo, hi, R, e)


@kernel(overloads=overloads_for(__name__, "score_dosages"), cache=True, parallel=True, nogil=True)
def score_dosages(dosages, win, s0, s1):
    """Per-sample max-path F_s (without the panel-independent normalisers) of samples [s0, s1) from the
    panel's site-major pair-dosage table (L x Q int8); the window gives the log evidence and the
    per-homologue switch costs of the panel's K."""
    sites = sites_of(win)
    states = dosages.shape[1]
    founders = np.int64(pair_founders(states))
    rows = np.zeros((s1 - s0, states))
    step = capacity(win)
    zero = np.int64(0)
    fwd_flag = np.bool_(False)
    for lo in range(0, sites, step):
        hi = min(sites, lo + step)
        cover(win, lo, hi, s0, s1, fwd_flag)
        for s in prange(s0, s1):
            _score_dosages_sample(rows, np.int64(s), s0, dosages, zero, win, lo, hi, founders)
    answer = np.empty(s1 - s0)
    for s in prange(s0, s1):
        answer[s - s0] = row_max(rows[s - s0])
    return answer


_score_dosages_kernel = score_dosages


def score_dosages(dosages, win, s0, s1):
    """Python boundary normalising ``win`` to ``TUP5``."""
    return _score_dosages_kernel(dosages, _ro_win(win), s0, s1)


score_dosages.__doc__ = _score_dosages_kernel.__doc__
score_dosages.kernel_declaration = _score_dosages_kernel.kernel_declaration  # type: ignore[attr-defined]
score_dosages.overloads = _score_dosages_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _direct_step(row, c, R, Rn, ec, haps, jj, scanned):
    """One informative site of forward_sites_direct(): the fused transition (cost c finite) or the emission alone,
    with pair_code7 taken from ``haps[:, jj]``, then R = the emitted row's founder maxima."""
    K = len(R)
    if c < np.inf:
        if not scanned:
            founder_maxima(row, R)
        overall = R[0]
        for x in range(1, K):
            overall = max(overall, R[x])
        both = overall - 2.0 * c
        for x in range(K):
            Rn[x] = -np.inf
        q = 0
        for a in range(K):
            ra = R[a]
            m = Rn[a]
            ha = haps[a, jj]
            for t in range(K - a):
                v = max(max(row[q + t], max(ra, R[a + t]) - c), both) + ec[pair_code7(ha, haps[a + t, jj])]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
            Rn[a] = m
            q += K - a
    else:
        for x in range(K):
            Rn[x] = -np.inf
        q = 0
        for a in range(K):
            m = Rn[a]
            ha = haps[a, jj]
            for t in range(K - a):
                v = row[q + t] + ec[pair_code7(ha, haps[a + t, jj])]
                row[q + t] = v
                m = max(m, v)
                Rn[a + t] = max(Rn[a + t], v)
            Rn[a] = m
            q += K - a
    for x in range(K):
        R[x] = Rn[x]


@kernel(overloads=(), cache=True, nogil=True)
def forward_sites_direct_reference(row, haps, col0, win, s, j0, j1, R, e):
    """forward_sites_direct() through the per-site accessors: the route of a stretch the window does not hold,
    and the reference of the direct route."""
    K = len(R)
    Rn = np.empty(K)
    ec = np.empty(ASSEMBLY_CODES)
    scanned = False
    for j in range(j0, j1):
        f, k, r = locate(win, s, j)
        if not site_logs(win, s, f, k, r, e):
            continue
        centred(e, ec)
        c = site_cost(win, s, f, k, r)
        _direct_step(row, c, R, Rn, ec, haps, j - col0, scanned)
        scanned = True


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def forward_sites_direct(row, haps, col0, win, s, j0, j1, R, e):
    """Fused forward site step over ``[j0, j1)`` computing ``pair_code7`` directly from ``haps[:, j - col0]``.
    A held stretch is read column by column (forward_sites); the values and their order are
    forward_sites_direct_reference()'s."""
    k, step, r = held(win, s, j0, j1)
    if step == 0:
        forward_sites_direct_reference(row, haps, col0, win, s, j0, j1, R, e)
    else:
        K = len(R)
        Rn = np.empty(K)
        ec = np.empty(ASSEMBLY_CODES)
        costs = win[7]
        scanned = False
        for j in range(j0, j1):
            if held_site(win, r, k, ec):
                _direct_step(row, costs[r, k], R, Rn, ec, haps, j - col0, scanned)
                scanned = True
            k += step


@kernel(overloads=overloads_for(__name__, "score_direct"), cache=True, parallel=True, nogil=True)
def score_direct(haps, win, s0, s1):
    """Per-sample F_s of samples [s0, s1) without a dosage table (O(threads x Q) memory; the same
    arithmetic, fused transition + emission)."""
    sites = sites_of(win)
    founders = len(haps)
    states = founders * (founders + 1) // 2
    rows = np.zeros((s1 - s0, states))
    step = capacity(win)
    fwd_flag = np.bool_(False)
    for lo in range(0, sites, step):
        hi = min(sites, lo + step)
        cover(win, lo, hi, s0, s1, fwd_flag)
        for s in prange(s0, s1):
            _score_direct_sample(rows, np.int64(s), s0, haps, win, lo, hi, founders)
    answer = np.empty(s1 - s0)
    for s in prange(s0, s1):
        answer[s - s0] = row_max(rows[s - s0])
    return answer


_score_direct_kernel = score_direct


def score_direct(haps, win, s0, s1):
    """Python boundary normalising ``win`` to ``TUP5``."""
    return _score_direct_kernel(haps, _ro_win(win), s0, s1)


score_direct.__doc__ = _score_direct_kernel.__doc__
score_direct.kernel_declaration = _score_direct_kernel.kernel_declaration  # type: ignore[attr-defined]
score_direct.overloads = _score_direct_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=(), cache=True, inline="always", nogil=True, error_model="numpy")
def _switches_step(eff, count, c, R, Rc, Rn, Rcn, S, Sc, ec, dos, i, scanned):
    """One informative site of the Lagrangian (score - _LEX_COUNT_EPS * switches) recursion (F039).

    Folds the switch tie-break penalty directly into ``c_eff = c + _LEX_COUNT_EPS`` and tracks the
    effective float64 score ``eff`` alongside an ``int32`` switch count with exact ``(v == m) & (k < mc)``
    tie-breaks and hoisted ``both`` into O(K) ``(S, Sc)``; returns the updated global maximum ``top``
    for founder-order-symmetric rescaling.
    """
    K = len(R)
    if c < np.inf:
        if not scanned:
            for x in range(K):
                R[x] = -np.inf
                Rc[x] = np.int32(0)
            q = 0
            for a in range(K):
                m = R[a]
                mc = Rc[a]
                for t in range(K - a):
                    v = eff[q + t]
                    k = count[q + t]
                    t1 = (v > m) | ((v == m) & (k < mc))
                    m = v if t1 else m
                    mc = k if t1 else mc
                    r = R[a + t]
                    rc = Rc[a + t]
                    t2 = (v > r) | ((v == r) & (k < rc))
                    R[a + t] = v if t2 else r
                    Rc[a + t] = k if t2 else rc
                R[a] = m
                Rc[a] = mc
                q += K - a
        G = R[0]
        Gc = Rc[0]
        for x in range(1, K):
            rx = R[x]
            rxc = Rc[x]
            tg = (rx > G) | ((rx == G) & (rxc < Gc))
            G = rx if tg else G
            Gc = rxc if tg else Gc
        c_eff = c + _LEX_COUNT_EPS
        both = G - 2.0 * c_eff
        both_c = Gc + np.int32(2)
        for x in range(K):
            w = R[x] - c_eff
            wc = Rc[x] + np.int32(1)
            tb = (both > w) | ((both == w) & (both_c < wc))
            S[x] = both if tb else w
            Sc[x] = both_c if tb else wc
            Rn[x] = -np.inf
            Rcn[x] = np.int32(0)
        q = 0
        for a in range(K):
            sa = S[a]
            sac = Sc[a]
            m = Rn[a]
            mc = Rcn[a]
            for t in range(K - a):
                sb = S[a + t]
                sbc = Sc[a + t]
                use_b = (sb > sa) | ((sb == sa) & (sbc < sac))
                w = sb if use_b else sa
                wc = sbc if use_b else sac
                v = eff[q + t]
                k = count[q + t]
                t1 = (w > v) | ((w == v) & (wc < k))
                v = (w if t1 else v) + ec[dos[i, q + t]]
                k = wc if t1 else k
                eff[q + t] = v
                count[q + t] = k
                t3 = (v > m) | ((v == m) & (k < mc))
                m = v if t3 else m
                mc = k if t3 else mc
                r = Rn[a + t]
                rc = Rcn[a + t]
                t4 = (v > r) | ((v == r) & (k < rc))
                Rn[a + t] = v if t4 else r
                Rcn[a + t] = k if t4 else rc
            Rn[a] = m
            Rcn[a] = mc
            q += K - a
        top = Rn[0]
        R[0] = top
        Rc[0] = Rcn[0]
        for x in range(1, K):
            rx = Rn[x]
            R[x] = rx
            Rc[x] = Rcn[x]
            if rx > top:
                top = rx
        return top
    for x in range(K):
        R[x] = -np.inf
        Rc[x] = np.int32(0)
    q = 0
    for a in range(K):
        m = R[a]
        mc = Rc[a]
        for t in range(K - a):
            v = eff[q + t] + ec[dos[i, q + t]]
            k = count[q + t]
            eff[q + t] = v
            t1 = (v > m) | ((v == m) & (k < mc))
            m = v if t1 else m
            mc = k if t1 else mc
            r = R[a + t]
            rc = Rc[a + t]
            t2 = (v > r) | ((v == r) & (k < rc))
            R[a + t] = v if t2 else r
            Rc[a + t] = k if t2 else rc
        R[a] = m
        Rc[a] = mc
        q += K - a
    top = R[0]
    for x in range(1, K):
        if R[x] > top:
            top = R[x]
    return top


@kernel(overloads=(), cache=True, nogil=True)
def _score_switches_strip_reference(rows, counts, scales, s, s0, dos, lo, hi, win, founders):
    """_score_switches_strip() through the per-site accessors: the route of a stretch the window does not
    hold, and the reference of the direct route."""
    row = rows[s - s0]
    count = counts[s - s0]
    states = len(row)
    R = np.empty(founders)
    Rc = np.empty(founders, np.int32)
    Rn = np.empty(founders)
    Rcn = np.empty(founders, np.int32)
    S = np.empty(founders)
    Sc = np.empty(founders, np.int32)
    e = np.empty(ASSEMBLY_CODES)
    ec = np.empty(ASSEMBLY_CODES)
    scanned = False
    for j in range(lo, hi):
        f, k, r = locate(win, s, j)
        if not site_logs(win, s, f, k, r, e):
            continue
        centred(e, ec)
        c = site_cost(win, s, f, k, r)
        top = _switches_step(row, count, c, R, Rc, Rn, Rcn, S, Sc, ec, dos, j - lo, scanned)
        scanned = True
        if abs(top) > 32.0 and math.isfinite(top):
            for q in range(states):
                row[q] -= top
            for x in range(founders):
                R[x] -= top
            scales[s - s0] += top


@kernel(overloads=(), cache=True, nogil=True)
def _score_switches_strip(rows, counts, scales, s, s0, dos, lo, hi, win, founders):
    """Advance one sample's Lagrangian (score - _LEX_COUNT_EPS * switches, int32 switches) row over ``[lo, hi)``.
    A held stretch is read column by column (forward_sites); rescaling keeps ``|G| <= ~32`` so float64 ULP
    (<= 2^-47) stays >= 512x finer than ``_LEX_COUNT_EPS = 2^-38``."""
    k, step, r = held(win, s, lo, hi)
    if step == 0:
        _score_switches_strip_reference(rows, counts, scales, s, s0, dos, lo, hi, win, founders)
    else:
        row = rows[s - s0]
        count = counts[s - s0]
        states = len(row)
        R = np.empty(founders)
        Rc = np.empty(founders, np.int32)
        Rn = np.empty(founders)
        Rcn = np.empty(founders, np.int32)
        S = np.empty(founders)
        Sc = np.empty(founders, np.int32)
        ec = np.empty(ASSEMBLY_CODES)
        costs = win[7]
        scanned = False
        for j in range(lo, hi):
            if held_site(win, r, k, ec):
                top = _switches_step(row, count, costs[r, k], R, Rc, Rn, Rcn, S, Sc, ec, dos, j - lo, scanned)
                scanned = True
                if abs(top) > 32.0 and math.isfinite(top):
                    for q in range(states):
                        row[q] -= top
                    for x in range(founders):
                        R[x] -= top
                    scales[s - s0] += top
            k += step


@kernel(overloads=(), cache=True, nogil=True)
def _score_switches_sample_reference(rows, counts, s, s0, dos, lo, hi, win, founders):
    """Single-strip wrapper preserving the 9-arg raw-score API for tests (reference route)."""
    states = rows.shape[1]
    eff = np.empty((1, states), np.float64)
    cnt = np.empty((1, states), np.int32)
    scales = np.zeros(1, np.float64)
    idx = s - s0
    for q in range(states):
        c_q = np.int32(counts[idx, q])
        cnt[0, q] = c_q
        eff[0, q] = rows[idx, q] - _LEX_COUNT_EPS * float(c_q)
    _score_switches_strip_reference(eff, cnt, scales, s, s, dos, lo, hi, win, founders)
    sc = scales[0]
    for q in range(states):
        c_q = cnt[0, q]
        counts[idx, q] = np.int64(c_q)
        rows[idx, q] = eff[0, q] + sc + _LEX_COUNT_EPS * float(c_q)


@kernel(overloads=(), cache=True, nogil=True)
def _score_switches_sample(rows, counts, s, s0, dos, lo, hi, win, founders):
    """Single-strip wrapper preserving the 9-arg raw-score API for tests (direct held route)."""
    states = rows.shape[1]
    eff = np.empty((1, states), np.float64)
    cnt = np.empty((1, states), np.int32)
    scales = np.zeros(1, np.float64)
    idx = s - s0
    for q in range(states):
        c_q = np.int32(counts[idx, q])
        cnt[0, q] = c_q
        eff[0, q] = rows[idx, q] - _LEX_COUNT_EPS * float(c_q)
    _score_switches_strip(eff, cnt, scales, s, s, dos, lo, hi, win, founders)
    sc = scales[0]
    for q in range(states):
        c_q = cnt[0, q]
        counts[idx, q] = np.int64(c_q)
        rows[idx, q] = eff[0, q] + sc + _LEX_COUNT_EPS * float(c_q)


@kernel(overloads=overloads_for(__name__, "score_switches_direct"), cache=True, parallel=True, nogil=True)
def score_switches_direct(haps, win, s0, s1):
    """Exact score and the fewest homologue switches among its exact maximisers, per sample of
    [s0, s1). Hoists pair_code7 per <= SCORE_DOSAGE_BYTES strip and fuses transition_count + emit."""
    sites = sites_of(win)
    if sites == 0:
        return np.zeros(s1 - s0), np.zeros(s1 - s0, np.int64)
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    rows = np.zeros((s1 - s0, states))
    counts = np.zeros((s1 - s0, states), np.int32)
    scales = np.zeros(s1 - s0)
    step = min(capacity(win), max(1, SCORE_DOSAGE_BYTES // max(1, states)))
    fwd_flag = np.bool_(False)
    for lo in range(0, sites, step):
        hi = min(sites, lo + step)
        cover(win, lo, hi, s0, s1, fwd_flag)
        dos = pair_dosages(haps, first, second, lo, hi)
        for s in prange(s0, s1):
            _score_switches_strip(rows, counts, scales, np.int64(s), s0, dos, lo, hi, win, founders)
    scores = np.empty(s1 - s0)
    switches = np.empty(s1 - s0, np.int64)
    for s in prange(s0, s1):
        row = rows[s - s0]
        count = counts[s - s0]
        m = row[0]
        k = count[0]
        for q in range(1, len(row)):
            v = row[q]
            kk = count[q]
            if v > m or (v == m and kk < k):
                m = v
                k = kk
        scores[s - s0] = m + scales[s - s0] + _LEX_COUNT_EPS * float(k)
        switches[s - s0] = np.int64(k)
    return scores, switches


_score_switches_direct_kernel = score_switches_direct


def score_switches_direct(haps, win, s0, s1):
    """Python boundary normalising ``win`` to ``TUP5``."""
    return _score_switches_direct_kernel(haps, _ro_win(win), s0, s1)


score_switches_direct.__doc__ = _score_switches_direct_kernel.__doc__
score_switches_direct.kernel_declaration = _score_switches_direct_kernel.kernel_declaration  # type: ignore[attr-defined]
score_switches_direct.overloads = _score_switches_direct_kernel.overloads  # type: ignore[attr-defined]


@kernel(
    overloads="i16[2], (f32[3]:ro, b[1]:ro*2, f64[1]:ro, f64[3]*2, i64[1], f32[2], i64[1], b), i64*3",
    cache=True,
    parallel=True,
    nogil=True,
)
def score_chunked(haps, win, s0, s1, strip_bytes):
    """Per-sample F_s of samples [s0, s1) building pair_dosages in <= strip_bytes L3-resident strips."""
    sites = sites_of(win)
    if sites == 0:
        return np.zeros(s1 - s0)
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    rows = np.zeros((s1 - s0, states))
    step = min(capacity(win), max(1, strip_bytes // max(1, states)))
    fwd_flag = np.bool_(False)
    for lo in range(0, sites, step):
        hi = min(sites, lo + step)
        cover(win, lo, hi, s0, s1, fwd_flag)
        dos = pair_dosages(haps, first, second, lo, hi)
        for s in prange(s0, s1):
            _score_dosages_sample(rows, np.int64(s), s0, dos, lo, win, lo, hi, founders)
    answer = np.empty(s1 - s0)
    for s in prange(s0, s1):
        answer[s - s0] = row_max(rows[s - s0])
    return answer


_score_chunked_kernel = score_chunked


def score_chunked(haps, win, s0, s1, strip_bytes):
    """Python boundary normalising ``win`` to ``TUP5``."""
    return _score_chunked_kernel(haps, _ro_win(win), s0, s1, strip_bytes)


score_chunked.__doc__ = _score_chunked_kernel.__doc__
score_chunked.kernel_declaration = _score_chunked_kernel.kernel_declaration  # type: ignore[attr-defined]
score_chunked.overloads = _score_chunked_kernel.overloads  # type: ignore[attr-defined]


def score_panel(haps, win, ranges, table_bytes, team):
    """Per-sample F_s of the panel with coded alleles haps (int16 K x L) through the window win (forward
    orientation, the panel's K: stages.assembly.storage.Windows.view).

    ranges: consecutive sample ranges (s0, s1, threads) covering every sample
    (workspace.sample_ranges), each scored by its own call at its thread count (a sample's score
    is its own recursion). When sites * Q <= table_bytes, pair dosages are built once if they fit
    SCORE_DOSAGE_BYTES (32 MiB) or streamed in <= SCORE_DOSAGE_BYTES strips via score_chunked; above
    table_bytes, score_direct runs with zero dosage-table bytes. All routes give bitwise equal values."""
    founders, sites = haps.shape
    states = founders * (founders + 1) // 2
    ranges = tuple(ranges)
    answer = np.empty(win[0].shape[0])
    if sites * states > table_bytes:
        for s0, s1, threads in ranges:
            with team.scope(threads):
                answer[s0:s1] = score_direct(haps, win, s0, s1)
        return answer
    strip_bytes = min(int(table_bytes), SCORE_DOSAGE_BYTES)
    if sites * states <= strip_bytes:
        first, second = unordered_pairs(founders)
        dos_threads = max((threads for _, _, threads in ranges), default=1)
        with team.scope(dos_threads):
            dosages = pair_dosages(haps, first, second, 0, sites)
        for s0, s1, threads in ranges:
            with team.scope(threads):
                answer[s0:s1] = score_dosages(dosages, win, s0, s1)
        return answer
    for s0, s1, threads in ranges:
        with team.scope(threads):
            answer[s0:s1] = score_chunked(haps, win, s0, s1, strip_bytes)
    return answer


__all__ = [
    "CENTER",
    "SCORE_DOSAGE_BYTES",
    "pair_code7",
    "unordered_pairs",
    "pair_founders",
    "selected_alleles",
    "pair_dosages",
    "row_max",
    "lex_better",
    "transition_lex",
    "emit",
    "centred",
    "fused_step",
    "emit_scan",
    "forward_sites",
    "forward_sites_reference",
    "backward_sites",
    "backward_sites_reference",
    "lex_founder_maxima",
    "lex_fused_step",
    "lex_emit_scan",
    "forward_sites_lex",
    "forward_sites_lex_reference",
    "backward_sites_lex",
    "backward_sites_lex_reference",
    "normalise",
    "score_dosages",
    "score_direct",
    "score_switches_direct",
    "score_chunked",
    "score_panel",
]
