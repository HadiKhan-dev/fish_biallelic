"""Streamed log evidence and switch costs of a component's refinement.

Owns mathematical window kernels and dimension constants; stage capabilities own evidence buffers.
Method: docs/methods/founder_refinement.md#workspace (RC02–RC04).

Holding all seven robust log-evidence codes (float64 S x L x 7), a reversed copy and seven
float32 switch-cost arrays costs about 140 bytes per sample-site. Those values are pure functions
of the component's float32 evidence, site masks and genetic map, so windows compute them where
they are read:

- a *window* holds, for a stretch of sites and a range of samples, the uncentred robust log evidence
  of pair codes 0-2 (float64), of codes 3-6 at its partial sites (sites where a prepared row of the
  block is uncalled: the only sites where any panel's pair codes reach 3-6), and the switch costs of
  one founder count K and one orientation (float32);
- every kernel reads a sample-site through `locate` / `site_logs` / `site_cost`: from the window when it
  holds the site, otherwise computed on the spot by the same arithmetic (`site_values`, `cost_value`).
  Both routes use the same operations in the same order, so windows change time and
  memory only;
- kernels `cover` the stretch they are about to read: a window that does not hold it is refilled
  (the overlap with what it held is moved, not recomputed).

A component whose tables fit RESIDENT_BYTES keeps one resident window over all its sites and samples,
shared by every search of the component (the switch costs per K and orientation cached, at most
COST_ARRAYS), with the same read arithmetic. A larger component gives each consumer (one search, or one
count computation) its own window (Windows.view) of W = max(WINDOW_MIN_SITES, WINDOW_BYTES / (28 N)) sites,
which takes 28 N W + 8 W + 32 N max(1, P_W) bytes (Windows.window_bytes; P_W the most partial sites in any
W-site stretch): WINDOW_BYTES for codes 0-2 and costs, plus the partial sites' codes 3-6, up to as much again
when every site is partial (1,097 MiB at N = 2,503). The memory of the refinement evidence is bounded by the
windows, not by the chromosome. Window sizes are fixed constants, never the memory that happens to be free;
they set work and memory only.

Site order. The buffers are always in forward site order. A reversed search indexes site j of the
reversed orientation, forward site L - 1 - j (`reverse` in the window tuple), so both orientations read
one copy of the log evidence; the reversed switch costs differ (the cost entering reversed site L - 1 - j
is the forward cost of the sample's next informative site after j) and are filled per orientation.

Window tuple (the Numba argument of every kernel):
    (ev, kept, partial, hazards, logs, plogs, pmap, costs, meta, reverse)
    ev       float32 (S, L, 3): the component's evidence (normalised genotype likelihoods), forward order
    kept     bool (L,): the objective's sites (kept, with a called prepared row)
    partial  bool (L,): sites where a prepared row is uncalled (pair codes 3-6 can be read there)
    hazards  float64 (L,): physical-edge reset hazards (component_workspace.map_hazards)
    logs     float64 (R, C, 3): codes 0-2 of rows (samples) meta[FIRST] .., columns (sites) meta[BASE] ..
    plogs    float64 (R, P, 4): codes 3-6 of the window's partial sites (slot pmap[column])
    pmap     int64 (C,): partial slot of a column, or -1
    costs    float32 (R, C): switch cost entering each site (+inf at a sample's first informative site and
             at skipped sites) of K = meta[FOUNDERS] in orientation meta[COST_ORIENT]
    meta     int64 (META,): see the field indices below
    reverse  bool: the orientation the kernel indexes in
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import os
import threading
import weakref

import numpy as np
from numba import objmode, prange

from haplotype_reconstruction.core.kernels import kernel

from .emissions import centred_likelihoods, predictive_likelihood, robust_log_likelihood
from .overloads import overloads_for

# Field indices of a window's meta array.
BASE, LENGTH, FIRST, LAST, FOUNDERS, COST_ORIENT, SITES, RESIDENT = range(8)
META = 8

# Per sample-site bytes of a window: codes 0-2 (float64) and one switch cost (float32); codes 3-6 add 32
# bytes per partial sample-site.
WINDOW_SITE_BYTES = 3 * 8 + 4
PARTIAL_SITE_BYTES = 4 * 8
# Sizes a consumer's window (one search, or one count computation): W = max(WINDOW_MIN_SITES, WINDOW_BYTES // (28 N))
# sites of codes 0-2 and costs (7,660 sites, 38 prepared blocks, at N = 2,503). The window also holds 8 W bytes of
# column map and 32 N bytes per partial site it can meet, so it takes WINDOW_BYTES plus 0 (no partial site) to
# 32 N W (every site partial) bytes: a sizing budget, not an upper bound. An acceptance pass covers the
# acceptance.JUNCTION_REACH = 24 blocks ahead of its junction, so its window moves about once every 14 blocks and
# keeps its overlap; whole-component passes fill each stretch once whatever the size.
WINDOW_BYTES = 1 << 29
WINDOW_MIN_SITES = 4096
# A component whose log evidence and switch costs fit this many bytes stays resident: one window over every site
# and sample, shared by all its consumers (its switch costs cached per K and orientation, at most COST_ARRAYS),
# so it is filled once. Above it every consumer streams its own window.
RESIDENT_BYTES = 4 << 30
# At most this many (K, orientation) switch-cost arrays of a resident component are cached (K and K +- 1 of the
# count pass in both orientations).
COST_ARRAYS = 6
# A fill remembers, per sample, the log evidence of the last likelihood triple seen in each of MEMO_SLOTS hash slots
# (a power of two): low-coverage likelihoods repeat (a simulated chromosome has ~200 distinct triples, real TroMau
# ~30,000 over 10-15M informative sample-sites), and a repeated triple's seven values are copied instead of
# recomputed. The memo holds values of the same arithmetic for the same input, so it changes time only.
MEMO_SLOTS = 2048
# Lazy chunked informative-site index used by `_fill_costs` when a boundary probe crosses `_LOCAL_PROBE`
# uninformative sites: `prev_inf`/`next_inf` store exact nearest-informative indices per `_COST_INDEX_CHUNK`
# sites (matching `WINDOW_MIN_SITES`), and a bottom-up segment tree of `_HAZ_LEAF`-site hazard sums computes
# arbitrary gap masses without subtraction (immune to cancellation and `+inf - +inf`).
_LOCAL_PROBE = 256
_COST_INDEX_CHUNK = 4096
_HAZ_LEAF = 64
_COST_INDEX_MAX_ENTRIES = 8
_COST_INDEX_MAX_BYTES = 128 << 20


@dataclass
class _CostIndexEntry:
    token: int
    meta_sig: tuple
    ev_ref: weakref.ref
    kept_ref: weakref.ref
    haz_ref: weakref.ref
    prev_inf: np.ndarray
    next_inf: np.ndarray
    indexed: np.ndarray
    haz_tree: np.ndarray | None
    nbytes: int
    lock: threading.Lock


_COST_INDEX_LOCK = threading.RLock()
_COST_INDEX_CACHE: OrderedDict[tuple[int, int, int], _CostIndexEntry] = OrderedDict()
_COST_INDEX_SEQ = 0


def _clear_cost_index_cache() -> None:
    """Drop all cached `_fill_costs` chunk indices (also used after fork or in-place test edits)."""
    with _COST_INDEX_LOCK:
        dropped = list(_COST_INDEX_CACHE.values())
        _COST_INDEX_CACHE.clear()
    dropped.clear()


def _reset_cost_index_after_fork() -> None:
    global _COST_INDEX_LOCK, _COST_INDEX_CACHE, _COST_INDEX_SEQ
    _COST_INDEX_LOCK = threading.RLock()
    _COST_INDEX_CACHE = OrderedDict()
    _COST_INDEX_SEQ = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_cost_index_after_fork)


# ------------------------------------------------------------------ one sample-site from the evidence
@kernel(overloads=overloads_for(__name__, "informative_at"), inline="always", nogil=True)
def informative_at(ev, kept, s, f):
    """Forward site f carries evidence for sample s: an objective site where its likelihoods are informative."""
    if not kept[f]:
        return False
    informative, _, _, _ = centred_likelihoods(ev[s, f, 0], ev[s, f, 1], ev[s, f, 2])
    return informative


@kernel(overloads=overloads_for(__name__, "site_values"), inline="always", nogil=True)
def site_values(ev, kept, partial, s, f, e):
    """e[0..6] = the robust log evidence of the seven pair codes of sample s at forward site f (centred view,
    science.shared.emissions; read relative to CENTER = 0)
    (codes 3-6 only at partial sites); returns False (e untouched) where the site is skipped."""
    if not kept[f]:
        return False
    informative, p0, p1, p2 = centred_likelihoods(ev[s, f, 0], ev[s, f, 1], ev[s, f, 2])
    if not informative:
        return False
    q0 = np.float64(p0)
    q1 = np.float64(p1)
    q2 = np.float64(p2)
    e[0] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 0))
    e[1] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 1))
    e[2] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 2))
    if partial[f]:
        e[3] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 3))
        e[4] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 4))
        e[5] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 5))
        e[6] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 6))
    return True


@kernel(overloads=overloads_for(__name__, "switch_cost"), inline="always", nogil=True)
def switch_cost(rho, founders):
    """Per changed homologue log(1 - rho (1 - 1/K)) - log(rho / K) >= 0; +inf without a preceding
    informative site (rho = 0), 0 for an exact uniform reset."""
    if rho == 0.0:
        return np.inf
    if rho == 1.0:
        return 0.0
    return math.log1p(-rho * (1.0 - 1.0 / founders)) - math.log(rho) + math.log(founders)


@kernel(overloads=overloads_for(__name__, "gap_cost"), inline="always", nogil=True)
def gap_cost(mass, founders):
    """float32 switch cost of a gap of reset hazard `mass` (rho = 1 - exp(-mass))."""
    return np.float32(switch_cost(-math.expm1(-mass), founders))


@kernel(overloads=overloads_for(__name__, "cost_value"), cache=True, nogil=True)
def cost_value(ev, kept, hazards, s, f, founders, reverse):
    """The switch cost of sample s at forward site f, computed alone: forward orientation, the cost entering f
    from the sample's previous informative site; reversed orientation, the cost entering its next informative
    site after f. +inf at a skipped site and without such a site. The hazards are summed with the same
    canonical rule as `_fill_costs` (left-to-right for gaps `<= _LOCAL_PROBE`, canonical dyadic `_HAZ_LEAF`
    tree reduction via `_hazard_sum_direct` for longer gaps)."""
    sites = len(kept)
    if not informative_at(ev, kept, s, f):
        return np.float32(np.inf)
    K = float(founders)
    if reverse:
        mass = 0.0
        for t in range(f + 1, sites):
            if t - f <= _LOCAL_PROBE:
                mass += hazards[t]
            if informative_at(ev, kept, s, t):
                if t - f > _LOCAL_PROBE:
                    mass = _hazard_sum_direct(hazards, f + 1, t + 1)
                return gap_cost(mass, K)
        return np.float32(np.inf)
    i = f - 1
    while i >= 0 and not informative_at(ev, kept, s, i):
        i -= 1
    if i < 0:
        return np.float32(np.inf)
    return gap_cost(_hazard_sum_direct(hazards, i + 1, f + 1), K)


# ------------------------------------------------------------------ kernel accessors
@kernel(overloads=overloads_for(__name__, "locate"), inline="always", nogil=True)
def locate(win, s, j):
    """(forward site, column, row) of sample s at site j of the window's orientation; column or row -1 when
    the window does not hold it."""
    meta = win[8]
    f = meta[SITES] - 1 - j if win[9] else j
    k = f - meta[BASE]
    r = s - meta[FIRST]
    if k < 0 or k >= meta[LENGTH] or r < 0 or s >= meta[LAST]:
        return f, -1, -1
    return f, k, r


@kernel(overloads=overloads_for(__name__, "site_logs"), inline="always", nogil=True)
def site_logs(win, s, f, k, r, e):
    """e[0..6] = the uncentred log evidence of the pair codes of sample s at forward site f (column k, row r
    from locate); False where the site is skipped. Codes 3-6 are set only at partial sites."""
    if k >= 0:
        logs = win[4]
        e0 = logs[r, k, 0]
        e1 = logs[r, k, 1]
        e2 = logs[r, k, 2]
        if e0 == 0.0 and e1 == 0.0 and e2 == 0.0:
            return False
        e[0] = e0
        e[1] = e1
        e[2] = e2
        slot = win[6][k]
        if slot >= 0:
            plogs = win[5]
            e[3] = plogs[r, slot, 0]
            e[4] = plogs[r, slot, 1]
            e[5] = plogs[r, slot, 2]
            e[6] = plogs[r, slot, 3]
        return True
    return site_values(win[0], win[1], win[2], s, f, e)


@kernel(overloads=overloads_for(__name__, "site_cost"), inline="always", nogil=True)
def site_cost(win, s, f, k, r):
    """float32 switch cost of sample s at forward site f in the window's orientation (column k, row r)."""
    meta = win[8]
    if k >= 0 and meta[COST_ORIENT] == (1 if win[9] else 0):
        return win[7][r, k]
    return cost_value(win[0], win[1], win[3], s, f, meta[FOUNDERS], win[9])


@kernel(overloads=overloads_for(__name__, "skipped"), inline="always", nogil=True)
def skipped(win, s, j):
    """Site j (window orientation) carries no evidence for sample s (read from the evidence itself)."""
    meta = win[8]
    f = meta[SITES] - 1 - j if win[9] else j
    return not informative_at(win[0], win[1], s, f)


@kernel(overloads=overloads_for(__name__, "capacity"), inline="always", nogil=True)
def capacity(win):
    """Sites a window can hold (the whole component for a resident window)."""
    return win[4].shape[1]


@kernel(overloads=overloads_for(__name__, "samples_of"), inline="always", nogil=True)
def samples_of(win):
    return win[0].shape[0]


@kernel(overloads=overloads_for(__name__, "sites_of"), inline="always", nogil=True)
def sites_of(win):
    return win[8][SITES]


# ------------------------------------------------------------------ filling
@kernel(overloads=overloads_for(__name__, "_memo_slot"), inline="always", nogil=True)
def _memo_slot(x0, x1, x2):
    """Hash slot of a likelihood triple (any deterministic function: a slot is used only on an exact match)."""
    h = (int(x0 * 1048573.0) * 31 + int(x1 * 1048583.0)) * 31 + int(x2 * 1048589.0)
    return h & (MEMO_SLOTS - 1)


@kernel(overloads=overloads_for(__name__, "_fill_logs"), cache=True, parallel=True, nogil=True)
def _fill_logs(ev, kept, partial, logs, plogs, pmap, base, s0, s1, c0, c1):
    """Codes 0-2 of columns [c0, c1) (forward sites base + c) and codes 3-6 of their partial sites (slots
    already in pmap) for samples [s0, s1) into rows 0 .. s1 - s0. Skipped sample-sites hold zeros. A sample's
    repeated likelihood triples take their values from its fill's memo (MEMO_SLOTS): every value is
    site_values' for that exact triple."""
    span = c1 - c0
    has_partial = False
    for k in range(c0, c1):
        if pmap[k] >= 0:
            has_partial = True
            break
    if span < 256:
        for s in prange(s0, s1):
            r = s - s0
            v = np.empty(7)
            for k in range(c0, c1):
                f = base + k
                if site_values(ev, kept, partial, s, f, v):
                    logs[r, k, 0] = v[0]
                    logs[r, k, 1] = v[1]
                    logs[r, k, 2] = v[2]
                    slot = pmap[k]
                    if slot >= 0:
                        plogs[r, slot, 0] = v[3]
                        plogs[r, slot, 1] = v[4]
                        plogs[r, slot, 2] = v[5]
                        plogs[r, slot, 3] = v[6]
                else:
                    logs[r, k, 0] = 0.0
                    logs[r, k, 1] = 0.0
                    logs[r, k, 2] = 0.0
        return
    n_codes = 7 if has_partial else 3
    for s in prange(s0, s1):
        r = s - s0
        keys = np.empty((MEMO_SLOTS, 3), np.float32)
        used = np.zeros(MEMO_SLOTS, np.bool_)
        found = np.zeros(MEMO_SLOTS, np.bool_)
        values = np.empty((MEMO_SLOTS, n_codes))
        v = np.empty(7)
        for k in range(c0, c1):
            f = base + k
            if not kept[f]:
                logs[r, k, 0] = 0.0
                logs[r, k, 1] = 0.0
                logs[r, k, 2] = 0.0
                continue
            x0, x1, x2 = ev[s, f, 0], ev[s, f, 1], ev[s, f, 2]
            if not (0.0 <= x0 < 1.0e6 and 0.0 <= x1 < 1.0e6 and 0.0 <= x2 < 1.0e6):
                # outside the memo's domain (a centred likelihood is at most 1 / min q, far below 1e6, so the
                # slot hash stays in int64): computed alone
                informative = site_values(ev, kept, partial, s, f, v)
                if informative:
                    logs[r, k, 0] = v[0]
                    logs[r, k, 1] = v[1]
                    logs[r, k, 2] = v[2]
                    slot = pmap[k]
                    if slot >= 0:
                        plogs[r, slot, 0] = v[3]
                        plogs[r, slot, 1] = v[4]
                        plogs[r, slot, 2] = v[5]
                        plogs[r, slot, 3] = v[6]
                else:
                    logs[r, k, 0] = 0.0
                    logs[r, k, 1] = 0.0
                    logs[r, k, 2] = 0.0
                continue
            h = _memo_slot(x0, x1, x2)
            if not (used[h] and keys[h, 0] == x0 and keys[h, 1] == x1 and keys[h, 2] == x2):
                informative, p0, p1, p2 = centred_likelihoods(x0, x1, x2)
                if informative:
                    q0 = np.float64(p0)
                    q1 = np.float64(p1)
                    q2 = np.float64(p2)
                    for c in range(n_codes):
                        values[h, c] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, c))
                keys[h, 0] = x0
                keys[h, 1] = x1
                keys[h, 2] = x2
                used[h] = True
                found[h] = informative
            if found[h]:
                logs[r, k, 0] = values[h, 0]
                logs[r, k, 1] = values[h, 1]
                logs[r, k, 2] = values[h, 2]
                if has_partial:
                    slot = pmap[k]
                    if slot >= 0:
                        plogs[r, slot, 0] = values[h, 3]
                        plogs[r, slot, 1] = values[h, 4]
                        plogs[r, slot, 2] = values[h, 5]
                        plogs[r, slot, 3] = values[h, 6]
            else:
                logs[r, k, 0] = 0.0
                logs[r, k, 1] = 0.0
                logs[r, k, 2] = 0.0


@kernel(overloads=overloads_for(__name__, "_fill_partial"), cache=True, parallel=True, nogil=True)
def _fill_partial(ev, kept, partial, plogs, pmap, base, s0, s1, c0, c1):
    """Codes 3-6 of the partial sites among columns [c0, c1) for samples [s0, s1). Uses a call-local
    per-sample hash memo (MEMO_SLOTS) keyed on exact likelihood triples when at least 256 partial columns
    are present, matching `_fill_logs` with zero cross-call mutable state."""
    if c1 <= c0 or s1 <= s0:
        return
    n_partial = 0
    for k in range(c0, c1):
        if pmap[k] >= 0:
            n_partial += 1
    if n_partial == 0:
        return
    pcols = np.empty(n_partial, np.int64)
    pos = 0
    for k in range(c0, c1):
        if pmap[k] >= 0:
            pcols[pos] = k
            pos += 1
    if n_partial < 256:
        for s in prange(s0, s1):
            r = s - s0
            v = np.empty(7)
            for idx in range(n_partial):
                k = pcols[idx]
                f = base + k
                if not partial[f]:
                    continue
                if site_values(ev, kept, partial, s, f, v):
                    slot = pmap[k]
                    plogs[r, slot, 0] = v[3]
                    plogs[r, slot, 1] = v[4]
                    plogs[r, slot, 2] = v[5]
                    plogs[r, slot, 3] = v[6]
        return
    for s in prange(s0, s1):
        r = s - s0
        keys = np.empty((MEMO_SLOTS, 3), np.float32)
        used = np.zeros(MEMO_SLOTS, np.bool_)
        found = np.zeros(MEMO_SLOTS, np.bool_)
        values = np.empty((MEMO_SLOTS, 4))
        v = np.empty(7)
        for idx in range(n_partial):
            k = pcols[idx]
            f = base + k
            if not kept[f] or not partial[f]:
                continue
            slot = pmap[k]
            x0, x1, x2 = ev[s, f, 0], ev[s, f, 1], ev[s, f, 2]
            if not (0.0 <= x0 < 1.0e6 and 0.0 <= x1 < 1.0e6 and 0.0 <= x2 < 1.0e6):
                if site_values(ev, kept, partial, s, f, v):
                    plogs[r, slot, 0] = v[3]
                    plogs[r, slot, 1] = v[4]
                    plogs[r, slot, 2] = v[5]
                    plogs[r, slot, 3] = v[6]
                continue
            h = _memo_slot(x0, x1, x2)
            if not (used[h] and keys[h, 0] == x0 and keys[h, 1] == x1 and keys[h, 2] == x2):
                informative, p0, p1, p2 = centred_likelihoods(x0, x1, x2)
                if informative:
                    q0 = np.float64(p0)
                    q1 = np.float64(p1)
                    q2 = np.float64(p2)
                    values[h, 0] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 3))
                    values[h, 1] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 4))
                    values[h, 2] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 5))
                    values[h, 3] = robust_log_likelihood(predictive_likelihood(q0, q1, q2, 6))
                keys[h, 0] = x0
                keys[h, 1] = x1
                keys[h, 2] = x2
                used[h] = True
                found[h] = informative
            if found[h]:
                plogs[r, slot, 0] = values[h, 0]
                plogs[r, slot, 1] = values[h, 1]
                plogs[r, slot, 2] = values[h, 2]
                plogs[r, slot, 3] = values[h, 3]


@kernel(overloads=overloads_for(__name__, "_build_hazard_tree"), cache=True, nogil=True)
def _build_hazard_tree(hazards):
    """Iterative power-of-two bottom-up segment tree of `_HAZ_LEAF`-site hazard sums (length `2 * cap`)."""
    sites = len(hazards)
    leaves = (sites + _HAZ_LEAF - 1) // _HAZ_LEAF
    if leaves == 0:
        return np.zeros(0, np.float64)
    cap = 1
    while cap < leaves:
        cap <<= 1
    tree = np.zeros(2 * cap, np.float64)
    for m in range(leaves):
        lo = m * _HAZ_LEAF
        hi = min(sites, lo + _HAZ_LEAF)
        total = 0.0
        for t in range(lo, hi):
            total += hazards[t]
        tree[cap + m] = total
    for i in range(cap - 1, 0, -1):
        tree[i] = tree[2 * i] + tree[2 * i + 1]
    return tree


@kernel(overloads=(), inline="always", nogil=True)
def _hazard_sum(hazards, tree, leaves, a, b):
    """Canonical sum of `hazards[a:b]` without subtraction in `O(log((b - a) / _HAZ_LEAF))`.

    Uses left-to-right addition for `b - a <= _LOCAL_PROBE`, and otherwise sums the partial leading
    leaf, aligned power-of-two dyadic interior `_HAZ_LEAF`-site blocks from left to right (`leaves`
    being the power-of-two capacity from `_build_hazard_tree`), and the partial trailing leaf.
    Matches `_hazard_sum_direct` bitwise across all window placements (including `inf` and `NaN`).
    """
    mass = 0.0
    if b - a <= _LOCAL_PROBE:
        for t in range(a, b):
            mass += hazards[t]
        return mass
    la = a // _HAZ_LEAF
    lb = (b - 1) // _HAZ_LEAF
    for t in range(a, (la + 1) * _HAZ_LEAF):
        mass += hazards[t]
    m = la + 1
    while m < lb:
        node = leaves + m
        step = 1
        while (node & 1) == 0 and m + (step << 1) <= lb:
            node >>= 1
            step <<= 1
        mass += tree[node]
        m += step
    for t in range(lb * _HAZ_LEAF, b):
        mass += hazards[t]
    return mass


@kernel(overloads=(), inline="always", nogil=True)
def _hazard_sum_direct(hazards, a, b):
    """Stateless canonical sum of `hazards[a:b]` in `O(b - a)` matching `_hazard_sum` bitwise."""
    mass = 0.0
    if b - a <= _LOCAL_PROBE:
        for t in range(a, b):
            mass += hazards[t]
        return mass
    la = a // _HAZ_LEAF
    lb = (b - 1) // _HAZ_LEAF
    for t in range(a, (la + 1) * _HAZ_LEAF):
        mass += hazards[t]
    stack = np.empty(64, np.float64)
    m = la + 1
    while m < lb:
        step = 1
        depth = 0
        while (m & step) == 0 and m + (step << 1) <= lb:
            step <<= 1
            depth += 1
        for j in range(step):
            s = 0.0
            lo = (m + j) * _HAZ_LEAF
            for t in range(lo, lo + _HAZ_LEAF):
                s += hazards[t]
            d = 0
            jj = j
            while jj & 1:
                s = stack[d] + s
                d += 1
                jj >>= 1
            stack[d] = s
        mass += stack[depth]
        m += step
    for t in range(lb * _HAZ_LEAF, b):
        mass += hazards[t]
    return mass


@kernel(overloads=(), inline="always", nogil=True)
def _index_one_sample(ev, kept, s, sites, chunks, prev_inf, next_inf):
    last = -1
    for m in range(chunks):
        c0 = m * _COST_INDEX_CHUNK
        c1 = min(sites, c0 + _COST_INDEX_CHUNK)
        first = sites
        for t in range(c0, c1):
            if informative_at(ev, kept, s, t):
                if first == sites:
                    first = t
                last = t
        prev_inf[s, m] = last
        next_inf[s, m] = first
    nxt = sites
    for m in range(chunks - 1, -1, -1):
        if next_inf[s, m] < nxt:
            nxt = next_inf[s, m]
        else:
            next_inf[s, m] = nxt


@kernel(overloads=overloads_for(__name__, "_index_cost_samples"), cache=True, parallel=True, nogil=True)
def _index_cost_samples(ev, kept, todo, prev_inf, next_inf):
    """Populate `prev_inf[s, m]` (max informative site in `[0, (m + 1) * C)`, or `-1`) and `next_inf[s, m]`
    (min informative site in `[m * C, sites)`, or `sites`) for each sample `s` in `todo` in one pass."""
    sites = len(kept)
    chunks = prev_inf.shape[1]
    n_todo = len(todo)
    if n_todo < 4:
        for idx in range(n_todo):
            _index_one_sample(ev, kept, todo[idx], sites, chunks, prev_inf, next_inf)
        return
    for idx in prange(n_todo):
        _index_one_sample(ev, kept, todo[idx], sites, chunks, prev_inf, next_inf)


def _get_cost_index(
    ev: np.ndarray, kept: np.ndarray, hazards: np.ndarray, missed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(prev_inf, next_inf, haz_tree)` for `(ev, kept, hazards)`, lazily indexing `missed` samples.

    Keyed by array identity with weakref eviction on GC and bounded LRU size; treats `(ev, kept, hazards)` as
    immutable component evidence matching the `Windows` contract.
    """
    global _COST_INDEX_SEQ
    samples, sites = int(ev.shape[0]), int(ev.shape[1])
    chunks = (sites + _COST_INDEX_CHUNK - 1) // _COST_INDEX_CHUNK
    leaves = (sites + _HAZ_LEAF - 1) // _HAZ_LEAF
    haz_cap = 1 << (leaves - 1).bit_length() if leaves > 0 else 0
    nbytes = 2 * samples * chunks * 8 + samples + 2 * haz_cap * 8
    if nbytes > _COST_INDEX_MAX_BYTES:
        # Never pin a single entry exceeding the cache byte cap.
        prev_inf = np.empty((samples, chunks), np.int64)
        next_inf = np.empty((samples, chunks), np.int64)
        haz_tree = _build_hazard_tree(hazards)
        todo = np.ascontiguousarray(np.unique(missed), np.int64)
        if todo.size:
            _index_cost_samples(ev, kept, todo, prev_inf, next_inf)
        return prev_inf, next_inf, haz_tree
    key = (id(ev), id(kept), id(hazards))
    meta_sig = (
        int(ev.ctypes.data),
        int(kept.ctypes.data),
        int(hazards.ctypes.data),
        ev.shape,
        ev.strides,
        ev.dtype,
        kept.shape,
        kept.strides,
        kept.dtype,
        hazards.shape,
        hazards.strides,
        hazards.dtype,
    )
    lock = _COST_INDEX_LOCK
    dropped: list[_CostIndexEntry] = []
    with lock:
        cache = _COST_INDEX_CACHE
        entry = cache.get(key)
        if entry is not None:
            if (
                entry.ev_ref() is ev
                and entry.kept_ref() is kept
                and entry.haz_ref() is hazards
                and entry.meta_sig == meta_sig
            ):
                cache.move_to_end(key)
            else:
                removed = cache.pop(key, None)
                if removed is not None:
                    dropped.append(removed)
                entry = None
        if entry is None:
            _COST_INDEX_SEQ += 1
            token = _COST_INDEX_SEQ

            def _evict(
                _ref: weakref.ref,
                k: tuple[int, int, int] = key,
                t: int = token,
                c: OrderedDict = cache,
                lk: threading.RLock = lock,
            ) -> None:
                if c is not _COST_INDEX_CACHE:
                    return
                with lk:
                    cur = c.get(k)
                    if cur is not None and cur.token == t:
                        c.pop(k, None)

            entry = _CostIndexEntry(
                token=token,
                meta_sig=meta_sig,
                ev_ref=weakref.ref(ev, _evict),
                kept_ref=weakref.ref(kept, _evict),
                haz_ref=weakref.ref(hazards, _evict),
                prev_inf=np.empty((samples, chunks), np.int64),
                next_inf=np.empty((samples, chunks), np.int64),
                indexed=np.zeros(samples, np.bool_),
                haz_tree=None,
                nbytes=nbytes,
                lock=threading.Lock(),
            )
            cache[key] = entry
            while len(cache) > 1:
                total_bytes = sum(item.nbytes for item in tuple(cache.values()))
                if len(cache) <= _COST_INDEX_MAX_ENTRIES and total_bytes <= _COST_INDEX_MAX_BYTES:
                    break
                oldest_key = next(iter(cache))
                if oldest_key == key:
                    break
                removed = cache.pop(oldest_key, None)
                if removed is not None:
                    dropped.append(removed)
    dropped.clear()
    with entry.lock:
        haz_tree = entry.haz_tree
        if haz_tree is None:
            haz_tree = _build_hazard_tree(hazards)
            entry.haz_tree = haz_tree
        todo = missed[~entry.indexed[missed]]
        if todo.size:
            todo = np.ascontiguousarray(todo, np.int64)
            _index_cost_samples(ev, kept, todo, entry.prev_inf, entry.next_inf)
            entry.indexed[todo] = True
    return entry.prev_inf, entry.next_inf, haz_tree


@kernel(overloads=(), cache=True, nogil=True)
def _lookup_cost_index(ev, kept, hazards, missed):
    with objmode(prev_inf="int64[:, ::1]", next_inf="int64[:, ::1]", haz_tree="float64[::1]"):
        prev_inf, next_inf, haz_tree = _get_cost_index(ev, kept, hazards, missed)
    return prev_inf, next_inf, haz_tree


@kernel(overloads=overloads_for(__name__, "_fill_costs"), cache=True, parallel=True, nogil=True)
def _fill_costs(ev, kept, hazards, costs, base, s0, s1, c0, c1, founders, reverse):
    """Switch costs of columns [c0, c1) (forward sites base + c) for samples [s0, s1) in either orientation,
    forward, the cost entering each informative site from the sample's previous
    informative site (the hazards summed onwards from it); reversed, the forward cost of its next informative
    site. A gap of one edge, the common case, reads the per-site cost table. Boundary gaps exceeding
    `_LOCAL_PROBE` resolve via the lazy chunked `prev_inf`/`next_inf` index and zero-subtraction canonical
    dyadic hazard tree in `O(1)` chunk lookup + `O(log L)` hazard sum (matching `cost_value`, resident
    fills, and `boundary_costs` bitwise via `_hazard_sum_direct`)."""
    sites = len(kept)
    f0, f1 = base + c0, base + c1
    rows = s1 - s0
    if f1 <= f0 or rows <= 0 or sites == 0:
        return
    K = float(founders)
    # The cost of a one-edge gap into site t (mass = 0.0 + hazards[t], bitwise hazards[t]).
    lo = f0 if not reverse else f0 + 1
    hi = min(sites, f1 + 1)
    unit = np.empty(max(0, hi - lo), np.float32)
    for t in range(lo, hi):
        unit[t - lo] = gap_cost(0.0 + hazards[t], K)
    if not reverse:
        if f0 == 0:
            for s in prange(s0, s1):
                r = s - s0
                seen = False
                mass = 0.0
                last = -1
                for f in range(f0, f1):
                    if seen and f - last <= _LOCAL_PROBE:
                        mass += hazards[f]
                    if not informative_at(ev, kept, s, f):
                        costs[r, f - base] = np.inf
                        continue
                    if not seen:
                        costs[r, f - base] = np.inf
                    elif last == f - 1:
                        costs[r, f - base] = unit[f - lo]
                    else:
                        if f - last > _LOCAL_PROBE:
                            mass = _hazard_sum_direct(hazards, last + 1, f + 1)
                        costs[r, f - base] = gap_cost(mass, K)
                    seen = True
                    mass = 0.0
                    last = f
            return
        stop = max(0, f0 - _LOCAL_PROBE)
        bound = np.empty(rows, np.int64)
        for s in prange(s0, s1):
            i = f0 - 1
            while i >= stop and not informative_at(ev, kept, s, i):
                i -= 1
            if i < stop and stop > 0:
                bound[s - s0] = -2
            else:
                bound[s - s0] = i
        n_miss = 0
        for r in range(rows):
            if bound[r] == -2:
                n_miss += 1
        if n_miss > 0:
            missed = np.empty(n_miss, np.int64)
            pos = 0
            for r in range(rows):
                if bound[r] == -2:
                    missed[pos] = s0 + r
                    pos += 1
            prev_inf, next_inf, haz_tree = _lookup_cost_index(ev, kept, hazards, missed)
        else:
            prev_inf = np.empty((0, 0), np.int64)
            next_inf = np.empty((0, 0), np.int64)
            haz_tree = np.empty(0, np.float64)
        haz_leaves = haz_tree.shape[0] >> 1
        m0 = (stop - 1) // _COST_INDEX_CHUNK if stop > 0 else 0
        for s in prange(s0, s1):
            r = s - s0
            b = bound[r]
            if b == -2:
                p = prev_inf[s, m0]
                if p < stop:
                    i = p
                else:
                    n = next_inf[s, m0]
                    if n >= stop:
                        i = prev_inf[s, m0 - 1] if m0 > 0 else -1
                    else:
                        i = stop - 1
                        while i > n and not informative_at(ev, kept, s, i):
                            i -= 1
                seen = i >= 0
                mass = 0.0
                need_pre_mass = seen
            else:
                i = b
                seen = i >= 0
                mass = 0.0
                if seen:
                    for t in range(i + 1, f0):
                        mass += hazards[t]
                need_pre_mass = False
            last = i
            for f in range(f0, f1):
                if seen and not need_pre_mass and f - last <= _LOCAL_PROBE:
                    mass += hazards[f]
                if not informative_at(ev, kept, s, f):
                    costs[r, f - base] = np.inf
                    continue
                if not seen:
                    costs[r, f - base] = np.inf
                elif last == f - 1:
                    costs[r, f - base] = unit[f - lo]
                else:
                    if need_pre_mass:
                        mass = _hazard_sum(hazards, haz_tree, haz_leaves, i + 1, f + 1)
                        need_pre_mass = False
                    elif f - last > _LOCAL_PROBE:
                        mass = _hazard_sum_direct(hazards, last + 1, f + 1)
                    costs[r, f - base] = gap_cost(mass, K)
                seen = True
                mass = 0.0
                last = f
        return
    if f1 >= sites:
        for s in prange(s0, s1):
            r = s - s0
            nxt = sites
            for f in range(f1 - 1, f0 - 1, -1):
                if not informative_at(ev, kept, s, f):
                    costs[r, f - base] = np.inf
                    continue
                if nxt >= sites:
                    costs[r, f - base] = np.inf
                elif nxt == f + 1:
                    costs[r, f - base] = unit[nxt - lo]
                elif nxt - f > _LOCAL_PROBE:
                    costs[r, f - base] = gap_cost(_hazard_sum_direct(hazards, f + 1, nxt + 1), K)
                else:
                    mass = 0.0
                    for t in range(f + 1, nxt + 1):
                        mass += hazards[t]
                    costs[r, f - base] = gap_cost(mass, K)
                nxt = f
        return
    stop = min(sites, f1 + _LOCAL_PROBE)
    bound = np.empty(rows, np.int64)
    for s in prange(s0, s1):
        nxt = f1
        while nxt < stop and not informative_at(ev, kept, s, nxt):
            nxt += 1
        if nxt >= stop and stop < sites:
            bound[s - s0] = -2
        else:
            bound[s - s0] = nxt
    n_miss = 0
    for r in range(rows):
        if bound[r] == -2:
            n_miss += 1
    if n_miss > 0:
        missed = np.empty(n_miss, np.int64)
        pos = 0
        for r in range(rows):
            if bound[r] == -2:
                missed[pos] = s0 + r
                pos += 1
        prev_inf, next_inf, haz_tree = _lookup_cost_index(ev, kept, hazards, missed)
    else:
        prev_inf = np.empty((0, 0), np.int64)
        next_inf = np.empty((0, 0), np.int64)
        haz_tree = np.empty(0, np.float64)
    haz_leaves = haz_tree.shape[0] >> 1
    chunks = next_inf.shape[1]
    m1 = stop // _COST_INDEX_CHUNK if stop < sites else 0
    for s in prange(s0, s1):
        r = s - s0
        b = bound[r]
        if b == -2:
            n = next_inf[s, m1]
            if n >= stop:
                nxt = n
            else:
                p = prev_inf[s, m1]
                if p < stop:
                    nxt = next_inf[s, m1 + 1] if m1 + 1 < chunks else sites
                else:
                    nxt = stop
                    while nxt < p and not informative_at(ev, kept, s, nxt):
                        nxt += 1
            from_idx = True
        else:
            nxt = b
            from_idx = False
        for f in range(f1 - 1, f0 - 1, -1):
            if not informative_at(ev, kept, s, f):
                costs[r, f - base] = np.inf
                continue
            if nxt >= sites:
                costs[r, f - base] = np.inf
            elif nxt == f + 1:
                costs[r, f - base] = unit[nxt - lo]
            elif from_idx and nxt >= f1:
                costs[r, f - base] = gap_cost(_hazard_sum(hazards, haz_tree, haz_leaves, f + 1, nxt + 1), K)
            elif nxt - f > _LOCAL_PROBE:
                costs[r, f - base] = gap_cost(_hazard_sum_direct(hazards, f + 1, nxt + 1), K)
            else:
                mass = 0.0
                for t in range(f + 1, nxt + 1):
                    mass += hazards[t]
                costs[r, f - base] = gap_cost(mass, K)
            nxt = f


@kernel(overloads=overloads_for(__name__, "_shift"), cache=True, parallel=True, nogil=True)
def _shift(logs, costs, rows, shift, c0, c1, move_costs):
    """Move columns [c0, c1) of the first `rows` rows to c - shift (shift > 0: towards column 0); the costs too
    when move_costs."""
    for r in prange(rows):
        if shift > 0:
            for k in range(c0, c1):
                logs[r, k - shift, 0] = logs[r, k, 0]
                logs[r, k - shift, 1] = logs[r, k, 1]
                logs[r, k - shift, 2] = logs[r, k, 2]
                if move_costs:
                    costs[r, k - shift] = costs[r, k]
        else:
            for k in range(c1 - 1, c0 - 1, -1):
                logs[r, k - shift, 0] = logs[r, k, 0]
                logs[r, k - shift, 1] = logs[r, k, 1]
                logs[r, k - shift, 2] = logs[r, k, 2]
                if move_costs:
                    costs[r, k - shift] = costs[r, k]


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _shift_plogs(plogs, rows, shift, p0, p1):
    """Move partial slots [p0, p1) of the first `rows` rows to p - shift (shift > 0: towards slot 0)."""
    for r in prange(rows):
        if shift > 0:
            for p in range(p0, p1):
                plogs[r, p - shift, 0] = plogs[r, p, 0]
                plogs[r, p - shift, 1] = plogs[r, p, 1]
                plogs[r, p - shift, 2] = plogs[r, p, 2]
                plogs[r, p - shift, 3] = plogs[r, p, 3]
        else:
            for p in range(p1 - 1, p0 - 1, -1):
                plogs[r, p - shift, 0] = plogs[r, p, 0]
                plogs[r, p - shift, 1] = plogs[r, p, 1]
                plogs[r, p - shift, 2] = plogs[r, p, 2]
                plogs[r, p - shift, 3] = plogs[r, p, 3]


@kernel(overloads=overloads_for(__name__, "refill"), cache=True, nogil=True)
def refill(win, f0, f1, s0, s1):
    """Make the window hold forward sites [f0, f1) (f1 - f0 <= capacity) of samples [s0, s1) with the switch
    costs of its orientation. What it already holds for the same samples (including partial-site codes 3-6
    whenever `pmap` still matches `partial`) is shifted in place, not recomputed (the log evidence is the same
    in both orientations; the costs only when they are of this orientation)."""
    ev, kept, partial, hazards, logs, plogs, pmap, costs, meta, reverse = win
    orient = 1 if reverse else 0
    founders = meta[FOUNDERS]
    rows = s1 - s0
    old0, old1 = meta[BASE], meta[BASE] + meta[LENGTH]
    keep0, keep1 = max(f0, old0), min(f1, old1)
    reuse = meta[LENGTH] > 0 and meta[FIRST] == s0 and meta[LAST] == s1 and keep0 < keep1 and f1 > f0
    reuse_costs = reuse and meta[COST_ORIENT] == orient
    reuse_plogs = False
    old_p0 = -1
    keep_p = 0
    new_p0 = 0
    if reuse:
        reuse_plogs = meta[LENGTH] <= len(pmap)
        p_cap = plogs.shape[1]
        if reuse_plogs:
            for f in range(keep0, keep1):
                old_slot = pmap[f - old0]
                if partial[f]:
                    if old_p0 < 0:
                        old_p0 = old_slot
                    if old_slot != old_p0 + keep_p or old_slot < 0 or old_slot >= p_cap:
                        reuse_plogs = False
                        break
                    keep_p += 1
                elif old_slot >= 0:
                    reuse_plogs = False
                    break
        if reuse_plogs and keep_p > 0:
            for f in range(f0, keep0):
                if partial[f]:
                    new_p0 += 1
            if new_p0 + keep_p > p_cap:
                reuse_plogs = False
        if rows > 0:
            if f0 != old0:
                _shift(logs, costs, rows, f0 - old0, keep0 - old0, keep1 - old0, reuse_costs)
            if reuse_plogs and keep_p > 0 and new_p0 != old_p0:
                _shift_plogs(plogs, rows, old_p0 - new_p0, old_p0, old_p0 + keep_p)
    # partial slots of the window's columns (contiguous in site order)
    length = max(0, f1 - f0)
    slot = 0
    for k in range(length):
        if partial[f0 + k]:
            pmap[k] = slot
            slot += 1
        else:
            pmap[k] = -1
    meta[BASE] = f0
    meta[LENGTH] = length
    meta[FIRST] = s0
    meta[LAST] = s1
    meta[COST_ORIENT] = orient
    if length == 0:
        return
    if reuse:
        if keep0 > f0:
            _fill_logs(ev, kept, partial, logs, plogs, pmap, f0, s0, s1, 0, keep0 - f0)
        if f1 > keep1:
            _fill_logs(ev, kept, partial, logs, plogs, pmap, f0, s0, s1, keep1 - f0, f1 - f0)
        if slot and not reuse_plogs:
            _fill_partial(ev, kept, partial, plogs, pmap, f0, s0, s1, keep0 - f0, keep1 - f0)
    else:
        _fill_logs(ev, kept, partial, logs, plogs, pmap, f0, s0, s1, 0, f1 - f0)
    if reuse_costs:
        if keep0 > f0:
            _fill_costs(ev, kept, hazards, costs, f0, s0, s1, 0, keep0 - f0, founders, reverse)
        if f1 > keep1:
            _fill_costs(ev, kept, hazards, costs, f0, s0, s1, keep1 - f0, f1 - f0, founders, reverse)
    else:
        _fill_costs(ev, kept, hazards, costs, f0, s0, s1, 0, f1 - f0, founders, reverse)


@kernel(overloads=overloads_for(__name__, "cover"), cache=True, nogil=True)
def cover(win, lo, hi, s0, s1, backward):
    """Before reading sites [lo, hi) (window orientation) of samples [s0, s1): refill the window unless it holds
    them with its orientation's costs. A stretch longer than the window is covered from its start (backward:
    from its end); to amortize sliding refills when a requested stretch exceeds the window's capacity,
    a full window is kept while it still covers at least half a window from the reading end, with remaining
    sites read through the exact fallback. backward: the reads proceed
    towards lower sites (the window is placed to end at hi). A resident window is never refilled."""
    meta = win[8]
    if meta[RESIDENT] or hi <= lo:
        return
    sites = meta[SITES]
    reverse = win[9]
    f_lo, f_hi = (sites - hi, sites - lo) if reverse else (lo, hi)
    req_lo = max(0, f_lo)
    req_hi = min(sites, f_hi)
    if req_hi <= req_lo:
        return
    size = min(win[4].shape[1], sites)
    toward_low = backward != reverse
    if (
        meta[LENGTH] > 0
        and s0 >= meta[FIRST]
        and s1 <= meta[LAST]
        and meta[COST_ORIENT] == (1 if reverse else 0)
    ):
        held_lo = meta[BASE]
        held_hi = held_lo + meta[LENGTH]
        if req_lo >= held_lo and req_hi <= held_hi:
            return
        half = (size + 1) // 2
        if meta[LENGTH] >= size and req_hi - req_lo > size:
            if toward_low:
                if req_hi <= held_hi and held_lo <= max(0, req_hi - half):
                    return
            else:
                if req_lo >= held_lo and held_hi >= min(sites, req_lo + half):
                    return
    # placement in the window's orientation, then in forward sites
    if toward_low:
        f1 = min(sites, req_hi)
        f0 = max(0, f1 - size)
        f1 = min(sites, f0 + size)
    else:
        f0 = max(0, req_lo)
        f1 = min(sites, f0 + size)
        f0 = max(0, f1 - size)
    refill(win, f0, f1, s0, s1)


@kernel(overloads=overloads_for(__name__, "stretch"), inline="always", nogil=True)
def stretch(offsets, b0, b1, limit):
    """The end block of the next stretch of whole blocks from b0 (towards b1 > b0) holding at most `limit`
    sites (at least one block)."""
    end = b0 + 1
    while end < b1 and offsets[end + 1] - offsets[b0] <= limit:
        end += 1
    return end


@kernel(overloads=overloads_for(__name__, "stretch_back"), inline="always", nogil=True)
def stretch_back(offsets, b0, b1, limit):
    """The start block of the next stretch of whole blocks ending at b1 (towards b0 < b1) holding at most
    `limit` sites (at least one block)."""
    start = b1 - 1
    while start > b0 and offsets[b1] - offsets[start - 1] <= limit:
        start -= 1
    return start


# ------------------------------------------------------------------ whole-component scans of the evidence


@kernel(overloads=overloads_for(__name__, "boundary_costs"), cache=True, parallel=True, nogil=True)
def boundary_costs(ev, kept, hazards, offsets, founders):
    """float64 (B + 1, S): the forward switch cost (K = founders) entering each sample's first informative site
    at or after every block boundary (+inf when there is none, or it is the sample's first).
    Only the costs of these boundary sites are computed."""
    blocks = len(offsets) - 1
    samples = ev.shape[0]
    K = float(founders)
    out = np.empty((blocks + 1, samples))
    for s in prange(samples):
        seen = False
        mass = 0.0
        last = -1
        c = 0
        for f in range(offsets[blocks]):
            if seen and f - last <= _LOCAL_PROBE:
                mass += hazards[f]
            if not informative_at(ev, kept, s, f):
                continue
            if c < blocks + 1 and offsets[c] <= f:
                if seen:
                    if f - last > _LOCAL_PROBE:
                        mass = _hazard_sum_direct(hazards, last + 1, f + 1)
                    value = np.float32(gap_cost(mass, K))
                else:
                    value = np.float32(np.inf)
                while c < blocks + 1 and offsets[c] <= f:
                    out[c, s] = value
                    c += 1
            seen = True
            mass = 0.0
            last = f
        while c < blocks + 1:
            out[c, s] = np.inf
            c += 1
    return out


# ------------------------------------------------------------------ windows of a workspace
def window_sites(samples: int) -> int:
    """Sites of a consumer's streaming window for `samples` samples."""
    return max(WINDOW_MIN_SITES, WINDOW_BYTES // max(1, WINDOW_SITE_BYTES * int(samples)))


def resident_bytes(samples: int, sites: int, partials: int) -> int:
    """Bytes of a resident window (codes 0-2, the partial sites' codes 3-6, one cost array) and its cost cache."""
    return int(samples) * (int(sites) * (24 + 4 * COST_ARRAYS) + PARTIAL_SITE_BYTES * int(partials))


__all__ = [
    "informative_at",
    "site_values",
    "switch_cost",
    "gap_cost",
    "cost_value",
    "locate",
    "site_logs",
    "site_cost",
    "skipped",
    "capacity",
    "samples_of",
    "sites_of",
    "refill",
    "cover",
    "stretch",
    "stretch_back",
    "boundary_costs",
    "block_informative",
    "window_sites",
    "resident_bytes",
]


@kernel(
    overloads=(
        "f32[3]:?, b[1], i64[1]",
        "f32[3]:ro, b[1]:ro, i64[1]:?",
    ),
    cache=True, parallel=True, nogil=True,
)
def block_informative(ev, kept, offsets):
    """bool (B, S): whether sample s has at least one informative kept site in block b."""
    blocks = len(offsets) - 1
    samples = ev.shape[0]
    out = np.zeros((blocks, samples), np.bool_)
    for s in prange(samples):
        for b in range(blocks):
            lo = offsets[b]
            hi = offsets[b + 1]
            for f in range(lo, hi):
                if informative_at(ev, kept, s, f):
                    out[b, s] = True
                    break
    return out


@kernel(overloads=overloads_for(__name__, "informative_samples"), cache=True, parallel=True, nogil=True)
def informative_samples(ev, kept):
    """bool (S,): samples with evidence at one of the component's objective sites. Every other sample's F_s is
    exactly 0 for every panel (no site step ever runs). A sample's scan stops at its first such site."""
    samples, sites = ev.shape[0], ev.shape[1]
    result = np.zeros(samples, np.bool_)
    for s in prange(samples):
        for f in range(sites):
            if informative_at(ev, kept, s, f):
                result[s] = True
                break
    return result


@kernel(overloads=overloads_for(__name__, "map_normalisers"), cache=True, parallel=True, nogil=True)
def map_normalisers(ev, kept, hazards, founders):
    """float64 (S,) panel-independent terms of every sample's max-path score: -2 log K at its first informative
    site (the uniform start), 2 log(1 - rho (1 - 1/K)) at every later one (0 without evidence)."""
    samples, sites = ev.shape[0], ev.shape[1]
    out = np.zeros(samples)
    for s in prange(samples):
        seen = False
        mass = 0.0
        total = 0.0
        for j in range(sites):
            if seen:
                mass += hazards[j]
            if not informative_at(ev, kept, s, j):
                continue
            if seen:
                total += 2.0 * math.log1p(-(-math.expm1(-mass)) * (1.0 - 1.0 / founders))  # noqa: B002 - stay term
            else:
                total = -2.0 * math.log(founders)
                seen = True
            mass = 0.0
        out[s] = total
    return out
