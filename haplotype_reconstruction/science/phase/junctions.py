"""Read-supported junction pinning of the final two phase solves (FP10)."""

from dataclasses import dataclass
import math

import numpy as np

from ...contracts.roles import record_field
from ...core.kernels import kernel, overload_table, ro_view
from .parameters import (
    IMPOSSIBLE_LOG_WEIGHT,
    JUNCTION_COBROKEN_MIN_SAMPLES,
    JUNCTION_LINKED_LOG_P,
    JUNCTION_LINKED_MIN_MEIOSES,
    MEIOSIS_RESET_TOLERANCE,
    MEIOSIS_SWITCH_MINIMUM,
    PhaseParameters,
)

_OVERLOADS = overload_table(
    {
        "_smoothstep_nb": "f64",
        "_taper_upper_nb": "f64*3",
        "_extract_junction_switches": "i64[3]:ro, i8[3]:ro, i64[2]:ro, f64[1]:ro, f64",
        "_aggregate_junction_pairs": "i64[1]*4, i8[1], i64[1], i64*3",
        "_extract_cobroken_hot_labels": "i64[1]*4, i8[1], i64[1], i64*2",
        "_linked_elig_counts": "i64[3]:ro, i8[3]:ro, i64[1]*3, i64[1]*4",
        "_cobroken_het_counts": "i64[3]:ro, i8[3]:ro, i64[1]*3, i64[1]",
        "_flank_pin_llr_kernel": "i64[3]:ro, f32[4]:ro|f64[4]:ro, f64[1]:ro*2, i64[1]:ro, i64*5, f64*2, i64*2, f64, i64",
        "_withheld_join_scores_kernel": (
            "i64[3]:ro, i8[3]:ro, f32[4]:ro|f64[4]:ro, i64[2]:ro, f64[1]:ro*2, i64[1]:ro, "
            "i64[1]*3, f64[1], i64[1], f64*3, i64*2, f64, i64"
        ),
    }
)


@kernel(overloads=_OVERLOADS["_smoothstep_nb"], cache=True, inline="always", nogil=True)
def _smoothstep_nb(u):
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


@kernel(overloads=_OVERLOADS["_taper_upper_nb"], cache=True, inline="always", nogil=True)
def _taper_upper_nb(x, cap, width_frac):
    if x <= cap:
        return 1.0
    if cap <= 0.0:
        return 0.0
    span = width_frac * cap
    if x >= cap + span:
        return 0.0
    return 1.0 - _smoothstep_nb((x - cap) / span)


@kernel(overloads=_OVERLOADS["_extract_junction_switches"], cache=True, nogil=True)
def _extract_junction_switches(X, V, par, theta_m, reset_hi):
    """Extract all qualifying label switches in two C passes.

    kind: 1 = linked non-inherited with theta_m < reset_hi;
          2 = free/not-a-copy with theta_m < reset_hi;
          0 = free/not-a-copy with theta_m >= reset_hi.
    """
    N = X.shape[0]
    B = X.shape[2]
    count = np.int64(0)
    for n in range(N):
        for k in range(2):
            p = par[n, k]
            for j in range(1, B):
                if X[n, k, j] != X[n, k, j - 1]:
                    if p >= 0 and V[n, k, j] < 2 and V[n, k, j - 1] < 2:
                        if V[n, k, j] != V[n, k, j - 1] and theta_m[j - 1] < reset_hi:
                            count += 1
                    else:
                        count += 1
    sw_n = np.empty(count, dtype=np.int64)
    sw_j = np.empty(count, dtype=np.int64)
    sw_lo = np.empty(count, dtype=np.int64)
    sw_hi = np.empty(count, dtype=np.int64)
    sw_kind = np.empty(count, dtype=np.int8)
    idx = np.int64(0)
    for n in range(N):
        for k in range(2):
            p = par[n, k]
            for j in range(1, B):
                a = X[n, k, j - 1]
                b = X[n, k, j]
                if a == b:
                    continue
                if p >= 0 and V[n, k, j] < 2 and V[n, k, j - 1] < 2:
                    if V[n, k, j] == V[n, k, j - 1] or theta_m[j - 1] >= reset_hi:
                        continue
                    kind = np.int8(1)
                else:
                    kind = np.int8(2) if theta_m[j - 1] < reset_hi else np.int8(0)
                if a < b:
                    lo, hi = a, b
                else:
                    lo, hi = b, a
                sw_n[idx] = n
                sw_j[idx] = j
                sw_lo[idx] = lo
                sw_hi[idx] = hi
                sw_kind[idx] = kind
                idx += 1
    return sw_n, sw_j, sw_lo, sw_hi, sw_kind


@kernel(overloads=_OVERLOADS["_aggregate_junction_pairs"], cache=True, nogil=True)
def _aggregate_junction_pairs(sw_n, sw_j, sw_lo, sw_hi, sw_kind, order, min_samples, linked_min, linked_min_meioses):
    """Aggregate sorted switch groups into compact free/linked candidate rows and per-edge linked track counts."""
    m = len(order)
    # Upper bound on distinct groups is m.
    out_j = np.empty(m, dtype=np.int64)
    out_lo = np.empty(m, dtype=np.int64)
    out_hi = np.empty(m, dtype=np.int64)
    out_free = np.empty(m, dtype=np.int64)
    out_ltracks = np.empty(m, dtype=np.int64)
    out_lsamp = np.empty(m, dtype=np.int64)
    out_union = np.empty(m, dtype=np.int64)
    n_out = np.int64(0)
    i = np.int64(0)
    while i < m:
        p0 = order[i]
        gj = sw_j[p0]
        glo = sw_lo[p0]
        ghi = sw_hi[p0]
        n_free = np.int64(0)
        n_lsamp = np.int64(0)
        n_ltracks = np.int64(0)
        n_union = np.int64(0)
        last_free = np.int64(-1)
        last_linked = np.int64(-1)
        last_union = np.int64(-1)
        while i < m:
            pos = order[i]
            if sw_j[pos] != gj or sw_lo[pos] != glo or sw_hi[pos] != ghi:
                break
            sn = sw_n[pos]
            kd = sw_kind[pos]
            if sn != last_union:
                n_union += 1
                last_union = sn
            if kd == 1:
                n_ltracks += 1
                if sn != last_linked:
                    n_lsamp += 1
                    last_linked = sn
            else:
                if sn != last_free:
                    n_free += 1
                    last_free = sn
            i += 1
        if n_free >= min_samples or (n_ltracks >= linked_min_meioses and n_lsamp >= linked_min):
            out_j[n_out] = gj
            out_lo[n_out] = glo
            out_hi[n_out] = ghi
            out_free[n_out] = n_free
            out_ltracks[n_out] = n_ltracks
            out_lsamp[n_out] = n_lsamp
            out_union[n_out] = n_union
            n_out += 1
    return (
        out_j[:n_out],
        out_lo[:n_out],
        out_hi[:n_out],
        out_free[:n_out],
        out_ltracks[:n_out],
        out_lsamp[:n_out],
        out_union[:n_out],
    )


@kernel(overloads=_OVERLOADS["_extract_cobroken_hot_labels"], cache=True, nogil=True)
def _extract_cobroken_hot_labels(sw_n, sw_j, sw_lo, sw_hi, sw_kind, order, linked_min_meioses, cobroken_min_samples):
    """Extract co-broken candidate edges and their sorted hot labels + distinct sample counts in one C pass."""
    m = len(order)
    # Upper bounds: at most m edges and 2*m hot label entries total.
    cb_j = np.empty(m, dtype=np.int64)
    cb_k = np.empty(m, dtype=np.int64)
    hot_off = np.empty(m + 1, dtype=np.int64)
    hot_lbl = np.empty(2 * m, dtype=np.int64)
    hot_cnt = np.empty(2 * m, dtype=np.int64)
    n_cb = np.int64(0)
    n_hot = np.int64(0)
    hot_off[0] = 0
    # Scratch buffers sized to largest single-edge switch slice (grown on demand only if needed).
    cap = 64
    tmp_l = np.empty(cap, dtype=np.int64)
    tmp_n = np.empty(cap, dtype=np.int64)
    i = np.int64(0)
    while i < m:
        start = i
        gj = sw_j[order[i]]
        k_edge = np.int64(0)
        n_nz = np.int64(0)
        while i < m and sw_j[order[i]] == gj:
            kd = sw_kind[order[i]]
            if kd == 1:
                k_edge += 1
            if kd != 0:
                n_nz += 1
            i += 1
        if k_edge < linked_min_meioses:
            continue
        need = 2 * n_nz
        if need > cap:
            cap = need
            tmp_l = np.empty(cap, dtype=np.int64)
            tmp_n = np.empty(cap, dtype=np.int64)
        sz = np.int64(0)
        for p in range(start, i):
            pos = order[p]
            if sw_kind[pos] != 0:
                sn = sw_n[pos]
                tmp_l[sz] = sw_lo[pos]
                tmp_n[sz] = sn
                sz += 1
                tmp_l[sz] = sw_hi[pos]
                tmp_n[sz] = sn
                sz += 1
        # Sort (tmp_l, tmp_n) ascending via insertion sort for small slices or heapsort for large slices.
        if sz <= 32:
            for a in range(1, sz):
                vl = tmp_l[a]
                vn = tmp_n[a]
                b = a - 1
                while b >= 0 and (tmp_l[b] > vl or (tmp_l[b] == vl and tmp_n[b] > vn)):
                    tmp_l[b + 1] = tmp_l[b]
                    tmp_n[b + 1] = tmp_n[b]
                    b -= 1
                tmp_l[b + 1] = vl
                tmp_n[b + 1] = vn
        else:
            for st in range(sz // 2 - 1, -1, -1):
                root = st
                vl = tmp_l[root]
                vn = tmp_n[root]
                while True:
                    ch = 2 * root + 1
                    if ch >= sz:
                        break
                    if ch + 1 < sz and (
                        tmp_l[ch] < tmp_l[ch + 1] or (tmp_l[ch] == tmp_l[ch + 1] and tmp_n[ch] < tmp_n[ch + 1])
                    ):
                        ch += 1
                    if vl < tmp_l[ch] or (vl == tmp_l[ch] and vn < tmp_n[ch]):
                        tmp_l[root] = tmp_l[ch]
                        tmp_n[root] = tmp_n[ch]
                        root = ch
                    else:
                        break
                tmp_l[root] = vl
                tmp_n[root] = vn
            for end in range(sz - 1, 0, -1):
                vl = tmp_l[end]
                vn = tmp_n[end]
                tmp_l[end] = tmp_l[0]
                tmp_n[end] = tmp_n[0]
                root = np.int64(0)
                while True:
                    ch = 2 * root + 1
                    if ch >= end:
                        break
                    if ch + 1 < end and (
                        tmp_l[ch] < tmp_l[ch + 1] or (tmp_l[ch] == tmp_l[ch + 1] and tmp_n[ch] < tmp_n[ch + 1])
                    ):
                        ch += 1
                    if vl < tmp_l[ch] or (vl == tmp_l[ch] and vn < tmp_n[ch]):
                        tmp_l[root] = tmp_l[ch]
                        tmp_n[root] = tmp_n[ch]
                        root = ch
                    else:
                        break
                tmp_l[root] = vl
                tmp_n[root] = vn
        base_hot = n_hot
        q = np.int64(0)
        while q < sz:
            lbl = tmp_l[q]
            cnt = np.int64(0)
            last_s = np.int64(-1)
            while q < sz and tmp_l[q] == lbl:
                sn = tmp_n[q]
                if sn != last_s:
                    cnt += 1
                    last_s = sn
                q += 1
            if cnt >= cobroken_min_samples:
                hot_lbl[n_hot] = lbl
                hot_cnt[n_hot] = cnt
                n_hot += 1
        if n_hot - base_hot >= 2:
            cb_j[n_cb] = gj
            cb_k[n_cb] = k_edge
            n_cb += 1
            hot_off[n_cb] = n_hot
        else:
            n_hot = base_hot
    return cb_j[:n_cb], cb_k[:n_cb], hot_off[: n_cb + 1], hot_lbl[:n_hot], hot_cnt[:n_hot]


@kernel(overloads=_OVERLOADS["_linked_elig_counts"], cache=True, nogil=True)
def _linked_elig_counts(X, V, slot_n, slot_k, slot_p, edge_j, pair_a, pair_b, pair_offsets):
    """Count eligible linked slots per (edge, a, b) pair in C."""
    n_pairs = len(pair_a)
    n_slots = len(slot_n)
    elig = np.zeros(n_pairs, dtype=np.int64)
    for ei in range(len(edge_j)):
        j = edge_j[ei]
        p_lo = pair_offsets[ei]
        p_hi = pair_offsets[ei + 1]
        for si in range(n_slots):
            n = slot_n[si]
            k = slot_k[si]
            if V[n, k, j - 1] < 2 and V[n, k, j] < 2:
                p = slot_p[si]
                p0_l = X[p, 0, j - 1]
                p1_l = X[p, 1, j - 1]
                p0_r = X[p, 0, j]
                p1_r = X[p, 1, j]
                if p0_l < p1_r:
                    c01_a, c01_b = p0_l, p1_r
                else:
                    c01_a, c01_b = p1_r, p0_l
                if p1_l < p0_r:
                    c10_a, c10_b = p1_l, p0_r
                else:
                    c10_a, c10_b = p0_r, p1_l
                distinct = (c10_a != c01_a) or (c10_b != c01_b)
                for pi in range(p_lo, p_hi):
                    pa = pair_a[pi]
                    pb = pair_b[pi]
                    if (c01_a == pa and c01_b == pb) or (distinct and c10_a == pa and c10_b == pb):
                        elig[pi] += 1
    return elig


@kernel(overloads=_OVERLOADS["_cobroken_het_counts"], cache=True, nogil=True)
def _cobroken_het_counts(X, V, slot_n, slot_k, slot_p, cb_j):
    """Count label-changing cross-flank eligible linked slots for each co-broken edge."""
    n_cb = len(cb_j)
    n_slots = len(slot_n)
    out = np.zeros(n_cb, dtype=np.int64)
    for ei in range(n_cb):
        j = cb_j[ei]
        cnt = np.int64(0)
        for si in range(n_slots):
            n = slot_n[si]
            k = slot_k[si]
            if V[n, k, j - 1] < 2 and V[n, k, j] < 2:
                p = slot_p[si]
                if X[p, 0, j - 1] != X[p, 1, j] or X[p, 1, j - 1] != X[p, 0, j]:
                    cnt += 1
        out[ei] = cnt
    return out


@kernel(overloads=_OVERLOADS["_flank_pin_llr_kernel"], cache=True, nogil=True)
def _flank_pin_llr_kernel(
    X, E, dm, centers, site_counts, p, h, j, a, b,
    pin_morgans, max_bp, max_bins, min_sites, max_morgans_sparse, sparse_max_bins,
):
    """Compiled flank-pinning LLR walk matching _flank_pin_llr exactly (f32 or f64 E)."""
    B = X.shape[2]
    S = E.shape[1]
    min_llr = math.inf
    oh = 1 - h
    denom_m = pin_morgans if pin_morgans > 1e-12 else 1e-12
    f_max_bins = float(max_bins - 1)
    f_min_sites = float(min_sites - 1)
    f_sparse_bins = float(sparse_max_bins - 1)
    for side in range(2):
        if side == 0:
            start = j - 1
            limit = np.int64(-1)
            step = np.int64(-1)
        else:
            start = j
            limit = B
            step = np.int64(1)
        x = X[p, h, start]
        y = X[p, oh, start]
        if x == a:
            z = b
        elif x == b:
            z = a
        else:
            continue
        llr = 0.0
        dm_acc = 0.0
        dbp_acc = 0.0
        flank_sites = np.int64(0)
        steps = np.int64(0)
        w_bin = 1.0
        t = start
        while t != limit:
            if X[p, h, t] != x or X[p, oh, t] != y:
                break
            if steps > 0:
                edge = t if step < 0 else t - 1
                dm_acc += dm[edge]
                dbp_acc += abs(centers[edge + 1] - centers[edge])
                w_morgan = (
                    _taper_upper_nb(dm_acc, pin_morgans, 0.04)
                    * _taper_upper_nb(dbp_acc, max_bp, 0.04)
                    * _taper_upper_nb(float(steps), f_max_bins, 0.04)
                )
                sparse_bp_cap = max_bp * (1.0 + 9.0 * _smoothstep_nb(dm_acc / denom_m))
                if min_sites > 0:
                    w_sparse = (
                        _taper_upper_nb(float(flank_sites), f_min_sites, 0.04)
                        * _taper_upper_nb(dm_acc, max_morgans_sparse, 0.04)
                        * _taper_upper_nb(dbp_acc, sparse_bp_cap, 0.04)
                        * _taper_upper_nb(float(steps), f_sparse_bins, 0.04)
                    )
                else:
                    w_sparse = 0.0
                cand_w = 1.0 - (1.0 - w_morgan) * (1.0 - w_sparse)
                if cand_w < w_bin:
                    w_bin = cand_w
                if w_bin <= 0.0:
                    break
            own = float(E[p, x, y, t])
            if own <= -1e29:
                own = IMPOSSIBLE_LOG_WEIGHT
            alt = float(E[p, z, 0, t])
            for y2 in range(1, S):
                v = float(E[p, z, y2, t])
                if v > alt or math.isnan(v):
                    alt = v
            if alt <= -1e29:
                alt = IMPOSSIBLE_LOG_WEIGHT
            if own != alt:
                llr += w_bin * (own - alt)
            flank_sites += site_counts[t]
            steps += 1
            t += step
        if llr < min_llr:
            min_llr = llr
    return min_llr


@kernel(overloads=_OVERLOADS["_withheld_join_scores_kernel"], cache=True, nogil=True)
def _withheld_join_scores_kernel(
    X, V, E, par, dm, centers, site_counts,
    edge_j, pair_a, pair_b, pair_w, pair_offsets,
    pin_nats, pin_morgans, max_bp, max_bins, min_sites, max_morgans_sparse, sparse_max_bins,
):
    """Batched C evaluation of withheld_join_scores with per-pair O(1) (parent, homologue) LLR cache."""
    N = X.shape[0]
    n_edges = len(edge_j)
    cap = N * n_edges
    out_n = np.empty(cap, dtype=np.int64)
    out_j = np.empty(cap, dtype=np.int64)
    out_w = np.empty(cap, dtype=np.float64)
    cache_stamp = np.zeros((N, 2), dtype=np.int64)
    cache_val = np.empty((N, 2), dtype=np.float64)
    n_out = np.int64(0)
    for ei in range(n_edges):
        j = edge_j[ei]
        jm1 = j - 1
        p_lo = pair_offsets[ei]
        p_hi = pair_offsets[ei + 1]
        for pi in range(p_lo, p_hi):
            pa = pair_a[pi]
            pb = pair_b[pi]
            p_cand = pair_w[pi]
            stamp = pi + 1
            for n in range(N):
                l0 = X[n, 0, jm1]
                l1 = X[n, 1, jm1]
                if l0 <= l1:
                    lo_l, hi_l = l0, l1
                else:
                    lo_l, hi_l = l1, l0
                if lo_l != pa or hi_l != pb:
                    continue
                r0 = X[n, 0, j]
                r1 = X[n, 1, j]
                if r0 <= r1:
                    lo_r, hi_r = r0, r1
                else:
                    lo_r, hi_r = r1, r0
                if lo_r != pa or hi_r != pb:
                    continue
                n_llrs = np.int64(0)
                p_rec0 = np.int64(-1)
                l_rec0 = -math.inf
                p_rec1 = np.int64(-1)
                l_rec1 = -math.inf
                for k in range(2):
                    p = par[n, k]
                    h = np.int64(V[n, k, j])
                    if p >= 0 and h < 2 and np.int64(V[n, k, jm1]) == h:
                        if cache_stamp[p, h] == stamp:
                            val = cache_val[p, h]
                        else:
                            oh = 1 - h
                            xp0_l = X[p, h, jm1]
                            xp1_l = X[p, oh, jm1]
                            xp0_r = X[p, h, j]
                            xp1_r = X[p, oh, j]
                            if (
                                (xp0_l == pa and xp1_l == pb)
                                or (xp0_l == pb and xp1_l == pa)
                                or (xp0_r == pa and xp1_r == pb)
                                or (xp0_r == pb and xp1_r == pa)
                            ):
                                val = -math.inf
                            else:
                                val = _flank_pin_llr_kernel(
                                    X, E, dm, centers, site_counts,
                                    p, h, j, pa, pb,
                                    pin_morgans, max_bp, max_bins, min_sites,
                                    max_morgans_sparse, sparse_max_bins,
                                )
                            cache_stamp[p, h] = stamp
                            cache_val[p, h] = val
                        if n_llrs == 0:
                            p_rec0 = p
                            l_rec0 = val
                            n_llrs = 1
                        else:
                            p_rec1 = p
                            l_rec1 = val
                            n_llrs = 2
                if n_llrs == 0:
                    combined = -math.inf
                elif n_llrs == 1:
                    combined = l_rec0
                else:
                    if p_rec0 != p_rec1 and l_rec0 > 0.0 and l_rec1 > 0.0:
                        combined = l_rec0 + l_rec1
                    else:
                        combined = l_rec0 if l_rec0 >= l_rec1 else l_rec1
                if math.isinf(combined):
                    p_unpinned = 0.0 if combined > 0.0 else 1.0
                else:
                    z = combined - pin_nats
                    if z >= 50.0:
                        p_unpinned = 0.0
                    elif z <= -50.0:
                        p_unpinned = 1.0
                    else:
                        p_unpinned = 1.0 / (1.0 + math.exp(z))
                w_wh = p_cand * p_unpinned
                if w_wh > 0.0:
                    out_n[n_out] = n
                    out_j[n_out] = j
                    out_w[n_out] = w_wh
                    n_out += 1
    return out_n[:n_out], out_j[:n_out], out_w[:n_out]


@dataclass(frozen=True)
class JunctionInputs:
    """Borrow only the final labels, sources, emissions, pedigree and pin parameters."""

    X: np.ndarray = record_field("state", units="1", dtype="int64", stored=False)
    V: np.ndarray = record_field("state", units="1", dtype="int8", stored=False)
    E: np.ndarray = record_field("evidence", units="nats", dtype="float64", stored=False)
    par: np.ndarray = record_field("call", units="1", dtype="int64", stored=False)
    config: PhaseParameters = record_field("state", units="1", dtype="PhaseParameters", stored=False)
    bin_distance_morgans: np.ndarray = record_field("state", units="Morgans", dtype="float64", stored=False)
    bin_centers: np.ndarray = record_field("state", units="bp", dtype="float64", stored=False)
    bin_site_counts: np.ndarray = record_field("state", units="sites", dtype="int64", stored=False)
    # Per-edge meiosis switch probability [B - 1] of the solve (exact 0.5 at protected resets); None: Haldane from
    # ``bin_distance_morgans`` (M-B13).
    theta_m: np.ndarray | None = record_field(
        "state", units="probability", dtype="float64", stored=False, default=None
    )

    @property
    def N(self) -> int:
        return self.X.shape[0]

    @property
    def B(self) -> int:
        return self.X.shape[2]


def _binom_upper_tail_logp(k: int, n: int, p: float) -> float:
    """Exact log P(Binomial(n, p) >= k), summed stably in log space."""
    if k <= 0:
        return 0.0
    if k > n or p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n = math.lgamma(n + 1)
    terms = [lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q for i in range(k, n + 1)]
    peak = max(terms)
    return peak + math.log(sum(math.exp(t - peak) for t in terms))


def _edge_theta(model: JunctionInputs) -> np.ndarray:
    """Per-edge meiosis switch probability theta_m[j - 1]: the solve's own (model.theta_m) when given, else the
    Haldane map of ``bin_distance_morgans`` clipped to [MEIOSIS_SWITCH_MINIMUM, 0.5]."""
    if model.theta_m is not None:
        return np.asarray(model.theta_m, dtype=np.float64)
    dm = np.asarray(model.bin_distance_morgans, dtype=np.float64)
    return np.clip(0.5 * (-np.expm1(-2.0 * np.maximum(dm, 0.0))), MEIOSIS_SWITCH_MINIMUM, 0.5)


def junction_candidates(model: JunctionInputs, *, scores=None) -> list[tuple[int, int, int, int]]:
    """(samples, edge bin j, a, b), strongest first (ties: later edge, then larger labels first).

    Nominates bin edges j and unordered label pairs (a, b) by three criteria, each exactly invariant under
    chromosome mirroring, sample permutation and label permutation:
      1. Free / not-a-copy (FP10): >= ``junction_min_samples`` distinct samples switching between {a, b} on free
         (par < 0) or not-a-copy (V == 2 on either side) tracks.
      2. Synchronous linked meioses (M-B13, 4.45): on a non-protected edge (theta_m < 0.5 - tol), copied meiosis
         switches (par >= 0, V < 2 on both sides, V[j] != V[j - 1]; an inherited parental switch V[j] == V[j - 1] is
         the parent's and is never counted) between {a, b} on >= JUNCTION_LINKED_MIN_MEIOSES tracks of
         >= max(JUNCTION_LINKED_MIN_MEIOSES, junction_min_samples) distinct samples, whose count rejects independent
         crossovers: P(Bin(n_elig, theta_m) >= k_tracks) <= exp(JUNCTION_LINKED_LOG_P), n_elig the linked tracks
         for which either cross-flank parental switch can give {a, b}. A conservative upper tail if only one
         direction qualifies, since each eligible slot is counted once at the full switch probability.
      3. Multi-founder structural breakpoint (co-broken labels, M-B13): on a non-protected edge whose linked meiosis
         switches reject independent crossovers, P(Bin(n_het, theta_m) >= k_edge) <= exp(JUNCTION_LINKED_LOG_P)
         (n_het the linked tracks with any label-changing cross-flank switch possible), every pair {a, b} of labels each touched
         by >= JUNCTION_COBROKEN_MIN_SAMPLES distinct switching samples (free, not-a-copy or linked) at edge j.
    """
    counts = {}
    weights = junction_candidate_scores(model, counts=counts)
    if scores is not None:
        scores.update(weights)
    return sorted(((counts[key], *key) for key, w in weights.items() if w >= 0.5), reverse=True)


def junction_candidate_scores(model: JunctionInputs, *, counts=None) -> dict[tuple[int, int, int], float]:
    """Continuous support for each (edge, a, b), centered on the linked log-tail criterion.

    The protected-reset taper ends at the reset threshold. The ordinary
    linked and co-broken tests reuse the same meioses, so their support is
    combined by maximum. Optional diagnostic counts follow the same scan.
    """
    X, V, par = model.X, model.V, model.par
    N, B = model.N, model.B
    if B < 2 or N == 0:
        return {}
    min_samples = int(model.config.junction_min_samples)
    linked_min = max(JUNCTION_LINKED_MIN_MEIOSES, min_samples)
    theta_m = _edge_theta(model)
    tol = float(MEIOSIS_RESET_TOLERANCE)
    reset_hi = 0.5 - tol
    reset_lo = max(0.0, reset_hi - tol)
    logp_width = math.log(10.0)

    def _edge_weight(theta_j: float) -> float:
        if tol <= 0.0:
            return 0.0 if theta_j >= reset_hi else 1.0
        return 1.0 - _smoothstep((theta_j - reset_lo) / (reset_hi - reset_lo))

    def _logp_weight(logp: float) -> float:
        return 1.0 - _smoothstep(0.5 + 0.5 * (logp - JUNCTION_LINKED_LOG_P) / logp_width)

    X_a = ro_view(np.ascontiguousarray(X, dtype=np.int64))
    V_a = ro_view(np.ascontiguousarray(V, dtype=np.int8))
    par_a = ro_view(np.ascontiguousarray(par, dtype=np.int64))
    theta_a = ro_view(np.ascontiguousarray(theta_m, dtype=np.float64))
    sw_n, sw_j, sw_lo, sw_hi, sw_kind = _extract_junction_switches(X_a, V_a, par_a, theta_a, reset_hi)
    if len(sw_n) == 0:
        return {}

    lo_min = int(sw_lo.min())
    hi_max = int(sw_hi.max())
    span = hi_max - lo_min + 1
    if lo_min >= 0 and B * span * span * N < (1 << 60):
        packed = ((sw_j * span + sw_lo) * span + sw_hi) * N + sw_n
        order = np.argsort(packed, kind="quicksort").astype(np.int64, copy=False)
    else:
        order = np.lexsort((sw_n, sw_hi, sw_lo, sw_j)).astype(np.int64, copy=False)

    out_j, out_lo, out_hi, out_free, out_ltracks, out_lsamp, out_union = _aggregate_junction_pairs(
        sw_n, sw_j, sw_lo, sw_hi, sw_kind, order,
        np.int64(min_samples), np.int64(linked_min), np.int64(JUNCTION_LINKED_MIN_MEIOSES),
    )

    scores: dict[tuple[int, int, int], float] = {}

    def _combine(key: tuple[int, int, int], w: float, count: int) -> None:
        if w <= 0.0:
            return
        scores[key] = max(scores.get(key, 0.0), w)
        if counts is not None and w >= 0.5:
            counts[key] = max(counts.get(key, 0), count)

    linked_by_edge: dict[int, list[tuple[int, int, int, int]]] = {}
    if len(out_j):
        oj_l = out_j.tolist()
        olo_l = out_lo.tolist()
        ohi_l = out_hi.tolist()
        ofr_l = out_free.tolist()
        olt_l = out_ltracks.tolist()
        ols_l = out_lsamp.tolist()
        oun_l = out_union.tolist()
        for j_v, lo_v, hi_v, nf, nl_t, nl_s, nu in zip(oj_l, olo_l, ohi_l, ofr_l, olt_l, ols_l, oun_l):
            key = (j_v, lo_v, hi_v)
            if nf >= min_samples:
                _combine(key, 1.0, nf)
            if nl_t >= JUNCTION_LINKED_MIN_MEIOSES and nl_s >= linked_min:
                linked_by_edge.setdefault(j_v, []).append((lo_v, hi_v, nl_t, nu))

    # Co-broken edges require >= JUNCTION_LINKED_MIN_MEIOSES linked tracks at edge j.
    cb_j_all, cb_k_all, cb_hot_off, cb_hot_lbl, cb_hot_cnt = _extract_cobroken_hot_labels(
        sw_n, sw_j, sw_lo, sw_hi, sw_kind, order,
        np.int64(JUNCTION_LINKED_MIN_MEIOSES), np.int64(JUNCTION_COBROKEN_MIN_SAMPLES),
    )

    if linked_by_edge or len(cb_j_all):
        sn_idx, sk_idx = np.nonzero(par_a >= 0)
        slot_n = np.ascontiguousarray(sn_idx, dtype=np.int64)
        slot_k = np.ascontiguousarray(sk_idx, dtype=np.int64)
        slot_p = np.ascontiguousarray(par_a[sn_idx, sk_idx], dtype=np.int64)
        if linked_by_edge:
            active_edges = [j for j in linked_by_edge if _edge_weight(float(theta_a[j - 1])) > 0.0]
            if active_edges:
                edge_j_arr = np.asarray(active_edges, dtype=np.int64)
                pair_a_list: list[int] = []
                pair_b_list: list[int] = []
                pair_offsets = np.empty(len(active_edges) + 1, dtype=np.int64)
                pair_offsets[0] = 0
                for ei, j in enumerate(active_edges):
                    for a, b, _, _ in linked_by_edge[j]:
                        pair_a_list.append(a)
                        pair_b_list.append(b)
                    pair_offsets[ei + 1] = len(pair_a_list)
                elig = _linked_elig_counts(
                    X_a, V_a, slot_n, slot_k, slot_p,
                    edge_j_arr,
                    np.asarray(pair_a_list, dtype=np.int64),
                    np.asarray(pair_b_list, dtype=np.int64),
                    pair_offsets,
                )
                for ei, j in enumerate(active_edges):
                    theta_j = float(theta_a[j - 1])
                    w_e = _edge_weight(theta_j)
                    p_lo = int(pair_offsets[ei])
                    for offset, (a, b, nl_t, total) in enumerate(linked_by_edge[j]):
                        logp = _binom_upper_tail_logp(nl_t, int(elig[p_lo + offset]), theta_j)
                        _combine((j, a, b), w_e * _logp_weight(logp), total)
        if len(cb_j_all):
            cb_active_idx = [ei for ei in range(len(cb_j_all)) if _edge_weight(float(theta_a[int(cb_j_all[ei]) - 1])) > 0.0]
            if cb_active_idx:
                cb_j_arr = np.asarray([int(cb_j_all[ei]) for ei in cb_active_idx], dtype=np.int64)
                het_counts = _cobroken_het_counts(X_a, V_a, slot_n, slot_k, slot_p, cb_j_arr)
                for ai, ei in enumerate(cb_active_idx):
                    j = int(cb_j_all[ei])
                    k_edge = int(cb_k_all[ei])
                    theta_j = float(theta_a[j - 1])
                    w_e = _edge_weight(theta_j)
                    logp = _binom_upper_tail_logp(k_edge, int(het_counts[ai]), theta_j)
                    w_cb = w_e * _logp_weight(logp)
                    if w_cb > 0.0:
                        h0 = int(cb_hot_off[ei])
                        h1 = int(cb_hot_off[ei + 1])
                        for p1 in range(h0, h1):
                            a = int(cb_hot_lbl[p1])
                            ca = int(cb_hot_cnt[p1])
                            for p2 in range(p1 + 1, h1):
                                b = int(cb_hot_lbl[p2])
                                cb = int(cb_hot_cnt[p2])
                                _combine((j, a, b), w_cb, ca if ca <= cb else cb)
    return scores


def _combine_parent_pin_llrs(llrs: list[tuple[int, float]]) -> float:
    """Combine per-slot parental pinning LLRs continuously across linked homologues (D10-24).

    Independent distinct parents (``p0 != p1``) pool positive pinning LLRs additively; a single parent or
    identical-parent selfing takes the maximum (non-independent reads). Continuous everywhere on ``R^2`` and
    strictly compatible with single-parent ``homologue_pinned``.
    """
    if not llrs:
        return -math.inf
    if len(llrs) == 1:
        return llrs[0][1]
    (p0, l0), (p1, l1) = llrs[0], llrs[1]
    if p0 != p1 and l0 > 0.0 and l1 > 0.0:
        return l0 + l1
    return l0 if l0 >= l1 else l1


def withheld_join_scores(
    model: JunctionInputs,
    candidate_scores: dict[tuple[int, int, int], float] | None = None,
) -> dict[tuple[int, int], float]:
    """Continuous withholding probability in ``(0, 1]`` for each ``(sample, edge bin j)`` (D10-24).

    Combines smooth candidate support ``p_cand`` with logistic unpinned probability
    ``1 / (1 + exp(combined_llr - junction_pin_nats))`` across linked parents.
    """
    if model.N == 0 or model.B < 2:
        return {}
    if candidate_scores is None:
        candidate_scores = junction_candidate_scores(model)
    if not candidate_scores:
        return {}
    by_edge: dict[int, dict[tuple[int, int], float]] = {}
    for (j, a, b), w in candidate_scores.items():
        if w <= 0.0:
            continue
        ai, bi = int(a), int(b)
        pair = (ai, bi) if ai <= bi else (bi, ai)
        ep = by_edge.setdefault(int(j), {})
        ep[pair] = max(ep.get(pair, 0.0), float(w))
    X, V, par = model.X, model.V, model.par
    pin_nats = float(model.config.junction_pin_nats)
    out: dict[tuple[int, int], float] = {}
    if homologue_pin_llr is _HOMOLOGUE_PIN_LLR_DEFAULT and _flank_pin_llr is _FLANK_PIN_LLR_DEFAULT:
        sorted_edges = sorted(by_edge)
        cfg = model.config
        pin_morgans = float(cfg.junction_pin_morgans)
        max_bp = float(cfg.junction_pin_max_bp)
        max_bins = int(cfg.junction_pin_max_bins)
        min_sites = int(cfg.junction_pin_min_sites)
        max_morgans_sparse = float(cfg.junction_pin_max_morgans_sparse)
        sparse_max_bins = max(max_bins, min_sites)
        X_a = ro_view(np.ascontiguousarray(X, dtype=np.int64))
        V_a = ro_view(np.ascontiguousarray(V, dtype=np.int8))
        E_raw = model.E
        E_a = ro_view(
            E_raw
            if (isinstance(E_raw, np.ndarray) and E_raw.flags.c_contiguous and E_raw.dtype in (np.float32, np.float64))
            else np.ascontiguousarray(E_raw, dtype=np.float64)
        )
        par_a = ro_view(np.ascontiguousarray(par, dtype=np.int64))
        dm = ro_view(np.ascontiguousarray(model.bin_distance_morgans, dtype=np.float64))
        centers = ro_view(np.ascontiguousarray(model.bin_centers, dtype=np.float64))
        site_counts = ro_view(np.ascontiguousarray(model.bin_site_counts, dtype=np.int64))
        edge_chunk = max(1, 65536 // max(1, model.N))
        for start_e in range(0, len(sorted_edges), edge_chunk):
            sub_edges = sorted_edges[start_e : start_e + edge_chunk]
            edge_j_arr = np.asarray(sub_edges, dtype=np.int64)
            pa_list: list[int] = []
            pb_list: list[int] = []
            pw_list: list[float] = []
            p_off = np.empty(len(sub_edges) + 1, dtype=np.int64)
            p_off[0] = 0
            for ei, j in enumerate(sub_edges):
                for (a, b), w in by_edge[j].items():
                    pa_list.append(a)
                    pb_list.append(b)
                    pw_list.append(w)
                p_off[ei + 1] = len(pa_list)
            out_n, out_j, out_w = _withheld_join_scores_kernel(
                X_a, V_a, E_a, par_a, dm, centers, site_counts,
                edge_j_arr,
                np.asarray(pa_list, dtype=np.int64),
                np.asarray(pb_list, dtype=np.int64),
                np.asarray(pw_list, dtype=np.float64),
                p_off,
                pin_nats, pin_morgans, max_bp, np.int64(max_bins), np.int64(min_sites),
                max_morgans_sparse, np.int64(sparse_max_bins),
            )
            for idx_o in range(len(out_n)):
                out[(int(out_n[idx_o]), int(out_j[idx_o]))] = float(out_w[idx_o])
        return out
    llr_cache: dict[tuple[int, int, int, int], float] = {}
    for j in sorted(by_edge):
        pairs = by_edge[j]
        llr_cache.clear()
        x_l0, x_l1 = X[:, 0, j - 1], X[:, 1, j - 1]
        x_r0, x_r1 = X[:, 0, j], X[:, 1, j]
        lo_l = np.minimum(x_l0, x_l1)
        hi_l = np.maximum(x_l0, x_l1)
        lo_r = np.minimum(x_r0, x_r1)
        hi_r = np.maximum(x_r0, x_r1)
        if len(pairs) == 1:
            (pa, pb), p_cand_single = next(iter(pairs.items()))
            hits = np.flatnonzero((lo_l == pa) & (hi_l == pb) & (lo_r == pa) & (hi_r == pb))
        else:
            hits = np.flatnonzero((lo_l == lo_r) & (hi_l == hi_r))
            p_cand_single = None
        for n_val in hits:
            n = int(n_val)
            if p_cand_single is not None:
                a, b = pa, pb
                p_cand = p_cand_single
            else:
                left_pair = (int(lo_l[n]), int(hi_l[n]))
                p_cand = pairs.get(left_pair)
                if p_cand is None:
                    continue
                a, b = left_pair
            slot_llrs: list[tuple[int, float]] = []
            for k in range(2):
                p, h = int(par[n, k]), int(V[n, k, j])
                if p >= 0 and h < 2 and int(V[n, k, j - 1]) == h:
                    ck = (p, h, a, b)
                    val = llr_cache.get(ck)
                    if val is None:
                        val = homologue_pin_llr(model, p, h, j, a, b)
                        llr_cache[ck] = val
                    slot_llrs.append((p, val))
            combined = _combine_parent_pin_llrs(slot_llrs)
            if math.isinf(combined):
                p_unpinned = 0.0 if combined > 0.0 else 1.0
            else:
                z = combined - pin_nats
                if z >= 50.0:
                    p_unpinned = 0.0
                elif z <= -50.0:
                    p_unpinned = 1.0
                else:
                    p_unpinned = 1.0 / (1.0 + math.exp(z))
            w_wh = p_cand * p_unpinned
            if w_wh > 0.0:
                out[(n, j)] = w_wh
    return out


def withheld_joins(
    model: JunctionInputs, candidates: list[tuple[int, int, int, int]], *, scores=None
) -> dict[int, list[int]]:
    """Withhold when joint support for a junction and insufficient parental pinning exceeds half.

    A fully supported junction keeps the original pinning threshold, including
    the decision to retain continuity at equality. Explicit lists without
    scores represent already confirmed junctions.
    """
    if not candidates or model.N == 0 or model.B < 2:
        return {}
    if (
        withheld_join_scores is _WITHHELD_JOIN_SCORES_DEFAULT
        and homologue_pin_llr is _HOMOLOGUE_PIN_LLR_DEFAULT
        and _flank_pin_llr is _FLANK_PIN_LLR_DEFAULT
    ):
        by_edge: dict[int, dict[tuple[int, int], float]] = {}
        for _, j, a, b in candidates:
            w = 1.0 if scores is None else float(scores[j, a, b])
            if w <= 0.5:
                continue
            ai, bi = int(a), int(b)
            pair = (ai, bi) if ai <= bi else (bi, ai)
            ep = by_edge.setdefault(int(j), {})
            prev = ep.get(pair, 0.0)
            if w > prev:
                ep[pair] = w
        if not by_edge:
            return {}
        sorted_edges = sorted(by_edge)
        cfg = model.config
        pin_nats = float(cfg.junction_pin_nats)
        pin_morgans = float(cfg.junction_pin_morgans)
        max_bp = float(cfg.junction_pin_max_bp)
        max_bins = int(cfg.junction_pin_max_bins)
        min_sites = int(cfg.junction_pin_min_sites)
        max_morgans_sparse = float(cfg.junction_pin_max_morgans_sparse)
        sparse_max_bins = max(max_bins, min_sites)
        X_a = ro_view(np.ascontiguousarray(model.X, dtype=np.int64))
        V_a = ro_view(np.ascontiguousarray(model.V, dtype=np.int8))
        E_raw = model.E
        E_a = ro_view(
            E_raw
            if (isinstance(E_raw, np.ndarray) and E_raw.flags.c_contiguous and E_raw.dtype in (np.float32, np.float64))
            else np.ascontiguousarray(E_raw, dtype=np.float64)
        )
        par_a = ro_view(np.ascontiguousarray(model.par, dtype=np.int64))
        dm = ro_view(np.ascontiguousarray(model.bin_distance_morgans, dtype=np.float64))
        centers = ro_view(np.ascontiguousarray(model.bin_centers, dtype=np.float64))
        site_counts = ro_view(np.ascontiguousarray(model.bin_site_counts, dtype=np.int64))
        out: dict[int, list[int]] = {}
        edge_chunk = max(1, 65536 // max(1, model.N))
        for start_e in range(0, len(sorted_edges), edge_chunk):
            sub_edges = sorted_edges[start_e : start_e + edge_chunk]
            edge_j_arr = np.asarray(sub_edges, dtype=np.int64)
            pa_list: list[int] = []
            pb_list: list[int] = []
            pw_list: list[float] = []
            p_off = np.empty(len(sub_edges) + 1, dtype=np.int64)
            p_off[0] = 0
            for ei, j in enumerate(sub_edges):
                for (a, b), w in by_edge[j].items():
                    pa_list.append(a)
                    pb_list.append(b)
                    pw_list.append(w)
                p_off[ei + 1] = len(pa_list)
            out_n, out_j, out_w = _withheld_join_scores_kernel(
                X_a, V_a, E_a, par_a, dm, centers, site_counts,
                edge_j_arr,
                np.asarray(pa_list, dtype=np.int64),
                np.asarray(pb_list, dtype=np.int64),
                np.asarray(pw_list, dtype=np.float64),
                p_off,
                pin_nats, pin_morgans, max_bp, np.int64(max_bins), np.int64(min_sites),
                max_morgans_sparse, np.int64(sparse_max_bins),
            )
            keep_mask = out_w > 0.5
            if np.any(keep_mask):
                kn = out_n[keep_mask].tolist()
                kj = out_j[keep_mask].tolist()
                for s_id, e_id in zip(kn, kj):
                    lst = out.get(s_id)
                    if lst is None:
                        out[s_id] = [e_id]
                    elif lst[-1] != e_id:
                        lst.append(e_id)
        return out
    weights = {(j, a, b): 1.0 if scores is None else scores[j, a, b] for _, j, a, b in candidates}
    out_fb: dict[int, list[int]] = {}
    for (sample, edge), support in withheld_join_scores(model, weights).items():
        if support > 0.5:
            out_fb.setdefault(sample, []).append(edge)
    return out_fb


def homologue_pin_llr(model: JunctionInputs, p: int, h: int, j: int, a: int, b: int) -> float:
    """Continuous flank-pinning LLR (nats) of homologue ``(p, h)`` against ``a <-> b`` exchange across ``j``.

    Returns ``-math.inf`` if ``p`` carries both ``{a, b}`` on either flank (symmetric under exchange), else
    ``_flank_pin_llr(model, p, h, j, a, b)`` (``math.inf`` if neither flank carries ``a`` or ``b``).
    """
    X = model.X
    for t in (j - 1, j):
        if {int(X[p, h, t]), int(X[p, 1 - h, t])} == {a, b}:
            return -math.inf
    return _flank_pin_llr(model, p, h, j, a, b)


def homologue_pin_probability(model: JunctionInputs, p: int, h: int, j: int, a: int, b: int) -> float:
    """Smooth logistic pinning probability ``1 / (1 + exp(-(llr - junction_pin_nats)))`` (D10-24)."""
    llr = homologue_pin_llr(model, p, h, j, a, b)
    if math.isinf(llr):
        return 1.0 if llr > 0.0 else 0.0
    z = llr - float(model.config.junction_pin_nats)
    if z >= 50.0:
        return 1.0
    if z <= -50.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def homologue_pinned(model: JunctionInputs, p: int, h: int, j: int, a: int, b: int) -> bool:
    """Whether homologue h of sample p has known content across edge j from p's own emissions, against the
    exchange of labels a and b (``_flanks_pinned``: the other junction label on h, with any partner). A flank
    where it carries neither label is unaffected by the junction; a carrier of both labels is never pinned (its
    pair is symmetric under the exchange)."""
    return bool(homologue_pin_llr(model, p, h, j, a, b) >= float(model.config.junction_pin_nats))


def _smoothstep(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _taper_upper(x: float, cap: float, width_frac: float = 0.04) -> float:
    """C^1 upper-bound weight: 1.0 for x <= cap, tapering smoothly to 0.0 at (1 + width_frac) * cap."""
    if x <= cap:
        return 1.0
    if cap <= 0.0:
        return 0.0
    span = width_frac * cap
    if x >= cap + span:
        return 0.0
    return 1.0 - _smoothstep((x - cap) / span)


def _flank_pin_llr(model: JunctionInputs, p: int, h: int, j: int, a: int, b: int) -> float:
    """Minimum weighted flank LLR pinning homologue ``(p, h)`` against the ``a <-> b`` exchange across ``j``.

    Uses a smooth genetic-rate-dependent physical span cap (ramping C^1-smoothly from ``junction_pin_max_bp`` at
    ``dm_acc == 0`` to ``10 * junction_pin_max_bp`` at ``dm_acc >= junction_pin_morgans``) and C^1 upper tapers on
    genetic distance, physical span, site floor, and bin count (eliminating the 10x cliff at ``dm_acc == 1e-12``;
    D10-23). Distance and physical span accumulate outward from ``j`` for exact chromosome-mirror symmetry.
    Returns ``math.inf`` if neither flank carries ``a`` or ``b``.
    """
    X, E = model.X, model.E
    cfg = model.config
    pin_morgans = float(cfg.junction_pin_morgans)
    max_bp = float(cfg.junction_pin_max_bp)
    max_bins = int(cfg.junction_pin_max_bins)
    min_sites = int(cfg.junction_pin_min_sites)
    max_morgans_sparse = float(cfg.junction_pin_max_morgans_sparse)
    sparse_max_bins = max(max_bins, min_sites)
    dm = ro_view(np.ascontiguousarray(model.bin_distance_morgans, dtype=np.float64))
    centers = ro_view(np.ascontiguousarray(model.bin_centers, dtype=np.float64))
    site_counts = ro_view(np.ascontiguousarray(model.bin_site_counts, dtype=np.int64))
    X_a = ro_view(np.ascontiguousarray(X, dtype=np.int64))
    E_a = ro_view(
        E if (isinstance(E, np.ndarray) and E.flags.c_contiguous and E.dtype in (np.float32, np.float64)) else np.ascontiguousarray(E, dtype=np.float64)
    )
    return float(
        _flank_pin_llr_kernel(
            X_a, E_a, dm, centers, site_counts,
            np.int64(p), np.int64(h), np.int64(j), np.int64(a), np.int64(b),
            pin_morgans, max_bp, np.int64(max_bins), np.int64(min_sites),
            max_morgans_sparse, np.int64(sparse_max_bins),
        )
    )


def _flanks_pinned(model: JunctionInputs, p: int, h: int, j: int, a: int, b: int) -> bool:
    """Both flanks of edge j: p's pair (x, y), with x on homologue h at the flank's first bin, beats every pair
    that puts the swapped junction label z (b for a, a for b) on homologue h, whatever the partner (per bin, the
    best partner label), across the smoothly tapered Morgan + site-floor flank window, by at least
    ``junction_pin_nats``. The partner is free because a pair alternative can fit the same unphased reads (two rows
    exchanged together): holding it fixed would mistake that ambiguity for evidence. A flank where x is neither a nor
    b is unaffected and passes."""
    return bool(_flank_pin_llr(model, p, h, j, a, b) >= float(model.config.junction_pin_nats))


_WITHHELD_JOIN_SCORES_DEFAULT = withheld_join_scores
_HOMOLOGUE_PIN_LLR_DEFAULT = homologue_pin_llr
_FLANK_PIN_LLR_DEFAULT = _flank_pin_llr
