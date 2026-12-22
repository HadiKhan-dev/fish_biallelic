"""Raw-discovery allele release and the stage product of one block.

The selected panel's hard rows are latent: they are what local selection fits from. Its
*released* alleles carry a fixed-assignment pseudo-probability and are called only where
that probability reaches ``ReleaseRuleParameters.min_call_probability`` with at least
``min_supporters`` informative carriers. The same rule releases the candidate bank's source
endpoints in local selection (selection/bank.py), whose calls form the path-search start.

Under Option 4B / H4, both allele release and unexplained-copy mass (D-proc) read per-bin
RLE assignments (:class:`BinAssignments`) when present, weighting each sample's unknown copies
by its observed site fraction across segments.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...contracts.discovery import DiscoveredBlock, DiscoveryOmission, DiscoverySearchStatus
from ...core.kernels import kernel
from ...core.ties import BlockQuanta, fixed_policy
from ..shared.misfit import cohort_law
from .diagnostics import BlockDiagnostics
from .fixed_k.assign import pair_indices
from .panel import (
    BinAssignments,
    known_content_key,
    solution_tie_mask,
    unknown_alleles,
    whole_block_bin_assignments,
)
from .parameters import DiscoveryParameters, ReleaseRuleParameters
from .search import BlockSearch, SearchSummary

# The symmetric cell band orders no states; name its fixed forward convention for policy audits.
_CELL_BAND_REVERSE = False
_LIKELIHOOD_FLOOR = 1e-300


def release_alleles(
    likelihoods: np.ndarray,
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    observed: np.ndarray,
    cohort: np.ndarray | None,
    rule: ReleaseRuleParameters,
    quanta: BlockQuanta | None = None,
    tie_mask: np.ndarray | None = None,
    *,
    bin_assignments: BinAssignments | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-assignment founder/site evidence of a hard panel and its released alleles.

    When ``bin_assignments`` is supplied, uses the exact bin-aware RLE segments (counting each
    sample at most once per (founder, site), applying the cell tie band before uniform tie
    weighting). Otherwise reads whole-block ``assignments`` and optional ``tie_mask``.
    Returns (alt_probability float64[K, L], supporters int64[K, L], calls int8[K, L]);
    log pseudo-odds NLL(0) - NLL(1) > 0 favour ALT.
    """
    return _release(
        likelihoods,
        haplotypes,
        assignments,
        observed,
        cohort,
        rule,
        quanta,
        tie_mask,
        bin_assignments=bin_assignments,
    )[:3]


def _ro_view(array: np.ndarray, dtype) -> np.ndarray:
    """Zero-copy C-contiguous read-only view so release kernels compile one overload for frozen/writable inputs."""
    out = np.ascontiguousarray(array, dtype=dtype)
    if out.flags.writeable:
        out = out.view()
        out.setflags(write=False)
    return out


def _release(
    likelihoods,
    haplotypes,
    assignments,
    observed,
    cohort,
    rule,
    quanta=None,
    tie_mask=None,
    *,
    bin_assignments: BinAssignments | None = None,
    _tables=None,
):
    """release_alleles plus (contributions evaluated, contributions strictly inside the cell band)."""
    cell = fixed_policy(
        "discovery.release.cell",
        (quanta if quanta is not None else BlockQuanta.floors()).cell,
        reverse=_CELL_BAND_REVERSE,
    ).quantum()
    k = int(haplotypes.shape[0])
    length = int(haplotypes.shape[1])
    if k == 0 or length == 0 or np.shape(likelihoods)[0] == 0:
        return (
            np.full((k, length), 0.5, dtype=np.float64),
            np.zeros((k, length), dtype=np.int64),
            np.full((k, length), -1, dtype=np.int8),
            0,
            0,
        )
    lik_ro = _ro_view(likelihoods, np.float64)
    hap_ro = _ro_view(haplotypes, np.int64)
    obs_ro = _ro_view(observed, np.bool_)
    rle = (
        bin_assignments
        if bin_assignments is not None
        else whole_block_bin_assignments(k, length, assignments, tie_mask)
    )
    first, second = pair_indices(k)
    carriers = _release_binned_carriers(
        k,
        rle.bin_starts,
        rle.bin_stops,
        rle.seg_offsets,
        rle.seg_bstart,
        rle.seg_bstop,
        rle.seg_a,
        rle.seg_b,
        rle.tie_offsets,
        rle.tie_states,
        first,
        second,
    )
    if _tables is None:
        partners = carriers[4]
        need_unk = bool(len(partners) > 0 and int(partners.max()) >= k)
        coh_ro = _ro_view(cohort_law(cohort, np.shape(likelihoods)[:2]), np.float64)
        w_tbl, ev_tbl, band_tbl = _precompute_release_tables(
            lik_ro, obs_ro, coh_ro, float(cell), np.bool_(need_unk)
        )
    else:
        w_tbl, ev_tbl, band_tbl = _tables
    probability, supporters, calls, evaluated, banded = _release_from_tables_kernel(
        w_tbl,
        ev_tbl,
        band_tbl,
        hap_ro,
        obs_ro,
        int(rule.min_supporters),
        float(rule.min_call_probability),
        *carriers,
    )
    return probability, supporters, calls, int(evaluated.sum()), int(banded.sum())


@kernel(
    overloads=(
        "i64, i64[1]:ro*2, i32[1]:ro*3, i16[1]:ro*2, i64[1]:ro, i32[1]:ro, i64[1]:ro*2"
    ),
    cache=True, nogil=True,
)
def _release_binned_carriers(
    k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, tie_offsets, tie_states, first, second
):
    """Founder-indexed weighted RLE segment terms, with each sample's terms adjacent in ascending sample order."""
    n = len(seg_offsets) - 1
    n_pairs = len(first)
    counts = np.zeros(k, dtype=np.int64)
    for s in range(n):
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            if t1 == t0:
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if a < k:
                    counts[a] += 1
                if b < k and b != a:
                    counts[b] += 1
            else:
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    if st < n_pairs:
                        a = first[st]
                        b = second[st]
                        counts[a] += 1
                        if b != a:
                            counts[b] += 1
                    elif st < n_pairs + k:
                        counts[st - n_pairs] += 1

    founder_offsets = np.zeros(k + 1, dtype=np.int64)
    for f in range(k):
        founder_offsets[f + 1] = founder_offsets[f] + counts[f]
    size = founder_offsets[k]
    samples = np.empty(size, dtype=np.int64)
    seg_lo = np.empty(size, dtype=np.int64)
    seg_hi = np.empty(size, dtype=np.int64)
    partners = np.empty(size, dtype=np.int64)
    weights = np.empty(size, dtype=np.float64)
    cursor = founder_offsets[:-1].copy()

    for s in range(n):
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            lo = bin_starts[seg_bstart[seg]]
            hi = bin_stops[seg_bstop[seg] - 1]
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            if t1 == t0:
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if a < k:
                    pos = cursor[a]
                    samples[pos] = s
                    seg_lo[pos] = lo
                    seg_hi[pos] = hi
                    partners[pos] = b
                    weights[pos] = 1.0
                    cursor[a] = pos + 1
                if b < k and b != a:
                    pos = cursor[b]
                    samples[pos] = s
                    seg_lo[pos] = lo
                    seg_hi[pos] = hi
                    partners[pos] = a
                    weights[pos] = 1.0
                    cursor[b] = pos + 1
            else:
                share = 1.0 / float(t1 - t0)
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    if st < n_pairs:
                        a = first[st]
                        b = second[st]
                        pos = cursor[a]
                        samples[pos] = s
                        seg_lo[pos] = lo
                        seg_hi[pos] = hi
                        partners[pos] = b
                        weights[pos] = share
                        cursor[a] = pos + 1
                        if b != a:
                            pos = cursor[b]
                            samples[pos] = s
                            seg_lo[pos] = lo
                            seg_hi[pos] = hi
                            partners[pos] = a
                            weights[pos] = share
                            cursor[b] = pos + 1
                    elif st < n_pairs + k:
                        a = st - n_pairs
                        pos = cursor[a]
                        samples[pos] = s
                        seg_lo[pos] = lo
                        seg_hi[pos] = hi
                        partners[pos] = k
                        weights[pos] = share
                        cursor[a] = pos + 1
    return founder_offsets, samples, seg_lo, seg_hi, partners, weights


@kernel(overloads="f64*2", cache=True, inline="always", nogil=True)
def _cell_band_weight(contribution, cell_tie):
    ac = abs(contribution)
    if cell_tie <= 0.0:
        return (1.0 if ac > 0.0 else 0.0), np.uint8(0)
    if ac <= cell_tie:
        return 0.0, np.uint8(1 if contribution != 0.0 else 0)
    if ac >= 2.0 * cell_tie:
        return 1.0, np.uint8(0)
    u = (ac - cell_tie) / cell_tie
    return u * u * (3.0 - 2.0 * u), np.uint8(0)


@kernel(
    overloads="f64[3]:ro, b[2]:ro, f64[3]:ro, f64, b",
    cache=True, parallel=True, nogil=True,
)
def _precompute_release_tables(likelihoods, observed, cohort, cell_tie, include_unknown):
    """Precompute per-(sample, site) cell-band weights and weighted log-odds once for all 4 partner modes:
    0 = homozygous (partner == founder), 1 = known partner allele 0, 2 = known partner allele 1, 3 = unknown partner.
    """
    n, length, _ = likelihoods.shape
    w_tbl = np.zeros((n, length, 4), dtype=np.float64)
    ev_tbl = np.zeros((n, length, 4), dtype=np.float64)
    band_tbl = np.zeros((n, length, 4), dtype=np.uint8)
    for sample in prange(n):
        for site in range(length):
            if not observed[sample, site]:
                continue
            g0 = likelihoods[sample, site, 0]
            g1 = likelihoods[sample, site, 1]
            g2 = likelihoods[sample, site, 2]
            g0 = g0 if g0 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
            g1 = g1 if g1 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
            g2 = g2 if g2 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR
            lg0 = math.log(g0)
            lg1 = math.log(g1)
            lg2 = math.log(g2)
            # Mode 0: homozygous (log(g2) - log(g0))
            c0 = lg2 - lg0
            cw0, b0 = _cell_band_weight(c0, cell_tie)
            w_tbl[sample, site, 0] = cw0
            ev_tbl[sample, site, 0] = cw0 * c0
            band_tbl[sample, site, 0] = b0
            # Mode 1: partner allele 0 ((-log(g0)) - (-log(g1)))
            c1 = (-lg0) - (-lg1)
            cw1, b1 = _cell_band_weight(c1, cell_tie)
            w_tbl[sample, site, 1] = cw1
            ev_tbl[sample, site, 1] = cw1 * c1
            band_tbl[sample, site, 1] = b1
            # Mode 2: partner allele 1 ((-log(g1)) - (-log(g2)))
            c2 = (-lg1) - (-lg2)
            cw2, b2 = _cell_band_weight(c2, cell_tie)
            w_tbl[sample, site, 2] = cw2
            ev_tbl[sample, site, 2] = cw2 * c2
            band_tbl[sample, site, 2] = b2
            if include_unknown:
                q0 = cohort[sample, site, 0]
                q2 = cohort[sample, site, 1]
                half_q1 = 0.5 * max(0.0, 1.0 - (q0 + q2))
                f_ref = q0 + half_q1
                f_alt = q2 + half_q1
                v0 = f_ref * g0 + f_alt * g1
                v1 = f_ref * g1 + f_alt * g2
                cu = (-math.log(v0 if v0 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR)) - (
                    -math.log(v1 if v1 > _LIKELIHOOD_FLOOR else _LIKELIHOOD_FLOOR)
                )
                cwu, bu = _cell_band_weight(cu, cell_tie)
                w_tbl[sample, site, 3] = cwu
                ev_tbl[sample, site, 3] = cwu * cu
                band_tbl[sample, site, 3] = bu
    return w_tbl, ev_tbl, band_tbl


@kernel(
    overloads="f64[3], f64[3], u8[3], i64[2]:ro, b[2]:ro, i64, f64, i64[1]*5, f64[1]",
    cache=True, parallel=True, nogil=True,
)
def _release_from_tables_kernel(
    w_tbl,
    ev_tbl,
    band_tbl,
    haplotypes,
    observed,
    min_supporters,
    min_call_probability,
    offsets,
    samples,
    seg_lo,
    seg_hi,
    partners,
    weights,
):
    """Bin-aware RLE allele release parallel over founders reading precomputed (N, L, 4) log-odds tables."""
    k, length = haplotypes.shape
    probability = np.full((k, length), 0.5, dtype=np.float64)
    supporters = np.zeros((k, length), dtype=np.int64)
    calls = np.full((k, length), -1, dtype=np.int8)
    evaluated = np.zeros(k, dtype=np.int64)
    banded = np.zeros(k, dtype=np.int64)
    for founder in prange(k):
        f_start = offsets[founder]
        f_stop = offsets[founder + 1]
        ev = np.zeros(length, dtype=np.float64)
        sup_w = np.zeros(length, dtype=np.float64)
        last_sup = np.full(length, -1, dtype=np.int64)
        last_sup_w = np.zeros(length, dtype=np.float64)
        f_eval = 0
        f_band = 0
        for member in range(f_start, f_stop):
            lo = seg_lo[member]
            hi = seg_hi[member]
            if lo < 0:
                lo = 0
            if hi > length:
                hi = length
            if lo >= hi:
                continue
            sample = samples[member]
            partner = partners[member]
            w = weights[member]
            if partner == founder:
                for site in range(lo, hi):
                    if not observed[sample, site]:
                        continue
                    f_eval += 1
                    f_band += band_tbl[sample, site, 0]
                    cw = w_tbl[sample, site, 0]
                    if cw > 0.0:
                        ev[site] += w * ev_tbl[sample, site, 0]
                        if sample != last_sup[site]:
                            sup_w[site] += cw
                            last_sup[site] = sample
                            last_sup_w[site] = cw
                        elif cw > last_sup_w[site]:
                            sup_w[site] += cw - last_sup_w[site]
                            last_sup_w[site] = cw
            elif partner < k:
                for site in range(lo, hi):
                    if not observed[sample, site]:
                        continue
                    f_eval += 1
                    mode = 1 if haplotypes[partner, site] == 0 else 2
                    f_band += band_tbl[sample, site, mode]
                    cw = w_tbl[sample, site, mode]
                    if cw > 0.0:
                        ev[site] += w * ev_tbl[sample, site, mode]
                        if sample != last_sup[site]:
                            sup_w[site] += cw
                            last_sup[site] = sample
                            last_sup_w[site] = cw
                        elif cw > last_sup_w[site]:
                            sup_w[site] += cw - last_sup_w[site]
                            last_sup_w[site] = cw
            else:
                for site in range(lo, hi):
                    if not observed[sample, site]:
                        continue
                    f_eval += 1
                    f_band += band_tbl[sample, site, 3]
                    cw = w_tbl[sample, site, 3]
                    if cw > 0.0:
                        ev[site] += w * ev_tbl[sample, site, 3]
                        if sample != last_sup[site]:
                            sup_w[site] += cw
                            last_sup[site] = sample
                            last_sup_w[site] = cw
                        elif cw > last_sup_w[site]:
                            sup_w[site] += cw - last_sup_w[site]
                            last_sup_w[site] = cw
        evaluated[founder] = f_eval
        banded[founder] = f_band
        for site in range(length):
            sw = sup_w[site]
            evidence = ev[site]
            supporters[founder, site] = int(math.floor(sw + 0.5))
            major_prob = 1.0 / (1.0 + math.exp(-abs(evidence)))
            if evidence >= 0.0:
                value = major_prob
            else:
                exponential = math.exp(evidence)
                value = exponential / (1.0 + exponential)
            probability[founder, site] = value
            if sw >= float(min_supporters) and major_prob >= min_call_probability:
                if evidence > 0.0:
                    calls[founder, site] = 1
                elif evidence < 0.0:
                    calls[founder, site] = 0
    return probability, supporters, calls, evaluated, banded


def soft_align_tied_rows(ref_rows: np.ndarray, other_rows: np.ndarray, *, temperature: float = 0.5) -> np.ndarray:
    """float64[K, K]: entropic Sinkhorn soft row-alignment transport matrix over Hamming/L1 distance (D04-49).

    Doubly stochastic when both panels share founder count ``K``, C^infty smooth in pairwise row distances,
    exact uniform over optimal matchings as ``temperature -> 0``, and strictly equivariant under row
    permutation, 0/1 REF/ALT swap, and chromosome mirror.
    """
    ref = np.asarray(ref_rows, dtype=np.float64)
    other = np.asarray(other_rows, dtype=np.float64)
    k1 = int(ref.shape[0])
    k2 = int(other.shape[0])
    if k1 == 0 or k2 == 0 or ref.shape[1] != other.shape[1]:
        return np.zeros((k1, k2), dtype=np.float64)
    if k1 == 1 and k2 == 1:
        return np.ones((1, 1), dtype=np.float64)
    dist = np.abs(ref[:, None, :] - other[None, :, :]).sum(axis=2)
    tau = max(float(temperature), 1e-6)
    log_k = -(dist - dist.min(axis=1, keepdims=True)) / tau
    u = np.zeros(k1, dtype=np.float64)
    v = np.zeros(k2, dtype=np.float64)
    for _ in range(40):
        # Row normalization in log domain
        a = log_k + v[None, :]
        m_a = np.max(a, axis=1, keepdims=True)
        u_new = -(m_a[:, 0] + np.log(np.sum(np.exp(a - m_a), axis=1)))
        # Column normalization in log domain (when square; else row-stochastic)
        if k1 == k2:
            b = log_k + u_new[:, None]
            m_b = np.max(b, axis=0, keepdims=True)
            v_new = -(m_b[0, :] + np.log(np.sum(np.exp(b - m_b), axis=0)))
        else:
            v_new = v
        if np.max(np.abs(u_new - u)) < 1e-12 and np.max(np.abs(v_new - v)) < 1e-12:
            u, v = u_new, v_new
            break
        u, v = u_new, v_new
    p = np.exp(log_k + u[:, None] + v[None, :])
    row_sums = p.sum(axis=1, keepdims=True)
    return np.ascontiguousarray(np.divide(p, row_sums, out=np.full_like(p, 1.0 / k2), where=row_sums > 0.0))


@kernel(overloads=("i8[2]:?, i8[2]:?", "i64[2]:?, i64[2]:?"), cache=True, nogil=True)
def _pairwise_hamming_2d(ref, other):
    k = ref.shape[0]
    length = ref.shape[1]
    dist = np.empty((k, k), dtype=np.int64)
    for i in range(k):
        for j in range(k):
            d = 0
            for s in range(length):
                if ref[i, s] != other[j, s]:
                    d += 1
            dist[i, j] = d
    return dist


@kernel(overloads="i64[2]", cache=True, nogil=True)
def _hungarian_tight_kernel(dist):
    """Exact O(K^3) int64 Hungarian + O(K^2) Tarjan SCC on zero-reduced-cost edges.

    Returns ``(partner int64[K], tight bool[K, K])`` where ``tight[i, j]`` is True iff
    ``(i, partner[j])`` belongs to at least one globally optimal minimum-weight matching.
    """
    k = dist.shape[0]
    u = np.zeros(k + 1, dtype=np.int64)
    v = np.zeros(k + 1, dtype=np.int64)
    p = np.zeros(k + 1, dtype=np.int64)
    way = np.zeros(k + 1, dtype=np.int64)
    minv = np.empty(k + 1, dtype=np.int64)
    used = np.empty(k + 1, dtype=np.bool_)
    big = np.int64(1) << np.int64(60)
    for i in range(1, k + 1):
        p[0] = i
        j0 = 0
        for j in range(k + 1):
            minv[j] = big
            used[j] = False
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = big
            j1 = 0
            for j in range(1, k + 1):
                if not used[j]:
                    cur = dist[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(k + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    partner = np.empty(k, dtype=np.int64)
    for j in range(1, k + 1):
        partner[p[j] - 1] = j - 1

    # Iterative Tarjan SCC on G_0 = {(i, j): dist[i, partner[j]] - u[i + 1] - v[partner[j] + 1] == 0}.
    idx = np.full(k, -1, dtype=np.int64)
    low = np.empty(k, dtype=np.int64)
    on_stack = np.zeros(k, dtype=np.bool_)
    t_stack = np.empty(k, dtype=np.int64)
    comp = np.full(k, -1, dtype=np.int64)
    dfs_node = np.empty(k, dtype=np.int64)
    dfs_next = np.empty(k, dtype=np.int64)
    cur_idx = 0
    t_top = 0
    n_comp = 0
    for start in range(k):
        if idx[start] != -1:
            continue
        idx[start] = cur_idx
        low[start] = cur_idx
        cur_idx += 1
        t_stack[t_top] = start
        t_top += 1
        on_stack[start] = True
        dfs_node[0] = start
        dfs_next[0] = 0
        dfs_top = 1
        while dfs_top > 0:
            v_node = dfs_node[dfs_top - 1]
            nxt = dfs_next[dfs_top - 1]
            uv = u[v_node + 1]
            pushed = False
            for w in range(nxt, k):
                if w != v_node:
                    pw = partner[w]
                    if dist[v_node, pw] - uv - v[pw + 1] == 0:
                        dfs_next[dfs_top - 1] = w + 1
                        if idx[w] == -1:
                            idx[w] = cur_idx
                            low[w] = cur_idx
                            cur_idx += 1
                            t_stack[t_top] = w
                            t_top += 1
                            on_stack[w] = True
                            dfs_node[dfs_top] = w
                            dfs_next[dfs_top] = 0
                            dfs_top += 1
                            pushed = True
                            break
                        elif on_stack[w]:
                            if idx[w] < low[v_node]:
                                low[v_node] = idx[w]
            if not pushed:
                dfs_top -= 1
                if low[v_node] == idx[v_node]:
                    while True:
                        t_top -= 1
                        x = t_stack[t_top]
                        on_stack[x] = False
                        comp[x] = n_comp
                        if x == v_node:
                            break
                    n_comp += 1
                if dfs_top > 0:
                    par = dfs_node[dfs_top - 1]
                    if low[v_node] < low[par]:
                        low[par] = low[v_node]

    tight = np.empty((k, k), dtype=np.bool_)
    for i in range(k):
        ci = comp[i]
        ui = u[i + 1]
        for j in range(k):
            if i == j:
                tight[i, j] = True
            elif comp[j] == ci:
                pj = partner[j]
                tight[i, j] = (dist[i, pj] - ui - v[pj + 1]) == 0
            else:
                tight[i, j] = False
    return partner, tight


@kernel(overloads="i8[2], i64[2]", cache=True, nogil=True)
def _align_equal_k_components_kernel(unique_rows, row_ids):
    """All-pairs exact optimal-matching connected components for ``m`` equal-K int8 panels in one compiled pass.

    ``unique_rows`` has shape ``(U, L)``; ``row_ids`` has shape ``(m, K)`` mapping each ``(panel, row)`` to
    its unique row index in ``0..U-1``. Returns the union-find root ``int64[m * K]`` for every vertex.
    """
    u_cnt, length = unique_rows.shape
    m, k = row_ids.shape
    n_verts = m * k
    parent = np.empty(n_verts, dtype=np.int64)
    for x in range(n_verts):
        parent[x] = x
    if m <= 1 or k == 0:
        return parent

    # Pairwise Hamming distances over unique rows only.
    u_dist = np.zeros((u_cnt, u_cnt), dtype=np.int64)
    for a in range(u_cnt):
        for b in range(a + 1, u_cnt):
            d = 0
            for s in range(length):
                if unique_rows[a, s] != unique_rows[b, s]:
                    d += 1
            u_dist[a, b] = d
            u_dist[b, a] = d

    dist = np.empty((k, k), dtype=np.int64)
    for a in range(m):
        off_a = a * k
        for b in range(a + 1, m):
            off_b = b * k
            for i in range(k):
                ri = row_ids[a, i]
                for j in range(k):
                    dist[i, j] = u_dist[ri, row_ids[b, j]]
            partner, tight = _hungarian_tight_kernel(dist)
            for i in range(k):
                u_v = off_a + i
                for j in range(k):
                    if tight[i, j]:
                        v_v = off_b + partner[j]
                        # Union-find with path halving (smaller root wins).
                        rx = u_v
                        while parent[rx] != rx:
                            parent[rx] = parent[parent[rx]]
                            rx = parent[rx]
                        ry = v_v
                        while parent[ry] != ry:
                            parent[ry] = parent[parent[ry]]
                            ry = parent[ry]
                        if rx != ry:
                            if rx < ry:
                                parent[ry] = rx
                            else:
                                parent[rx] = ry
    for x in range(n_verts):
        r = x
        while parent[r] != r:
            r = parent[r]
        parent[x] = r
    return parent


@kernel(
    overloads="f64[3], f64[3], i64[2]:ro, b[2]:ro, i64, f64, i64[1]*5, f64[1], i64[1], b[2]",
    cache=True, parallel=True, nogil=True,
)
def _release_subset_from_tables_kernel(
    w_tbl,
    ev_tbl,
    unique_haps,
    observed,
    min_supporters,
    min_call_probability,
    job_offsets,
    samples,
    seg_lo,
    seg_hi,
    p_tags,
    weights,
    job_mask_idx,
    job_site_masks,
):
    """Batched allele release for a subset of unique (panel, founder) carrier descriptors, skipping ~latent_agreed sites.

    ``p_tags[m]`` is ``-1`` (homozygous, mode 0), ``-2`` (unknown partner, mode 3), or an index into
    ``unique_haps`` (known non-self partner allele row).
    """
    n_jobs = len(job_offsets) - 1
    length = observed.shape[1]
    probability = np.full((n_jobs, length), 0.5, dtype=np.float64)
    supporters = np.zeros((n_jobs, length), dtype=np.int64)
    calls = np.full((n_jobs, length), -1, dtype=np.int8)
    for job in prange(n_jobs):
        j_start = job_offsets[job]
        j_stop = job_offsets[job + 1]
        midx = job_mask_idx[job]
        ev = np.zeros(length, dtype=np.float64)
        sup_w = np.zeros(length, dtype=np.float64)
        last_sup = np.full(length, -1, dtype=np.int64)
        last_sup_w = np.zeros(length, dtype=np.float64)
        for member in range(j_start, j_stop):
            lo = seg_lo[member]
            hi = seg_hi[member]
            if lo < 0:
                lo = 0
            if hi > length:
                hi = length
            if lo >= hi:
                continue
            sample = samples[member]
            ptag = p_tags[member]
            w = weights[member]
            if ptag == -1:
                for site in range(lo, hi):
                    if not job_site_masks[midx, site] or not observed[sample, site]:
                        continue
                    cw = w_tbl[sample, site, 0]
                    if cw > 0.0:
                        ev[site] += w * ev_tbl[sample, site, 0]
                        if sample != last_sup[site]:
                            sup_w[site] += cw
                            last_sup[site] = sample
                            last_sup_w[site] = cw
                        elif cw > last_sup_w[site]:
                            sup_w[site] += cw - last_sup_w[site]
                            last_sup_w[site] = cw
            elif ptag >= 0:
                for site in range(lo, hi):
                    if not job_site_masks[midx, site] or not observed[sample, site]:
                        continue
                    mode = 1 if unique_haps[ptag, site] == 0 else 2
                    cw = w_tbl[sample, site, mode]
                    if cw > 0.0:
                        ev[site] += w * ev_tbl[sample, site, mode]
                        if sample != last_sup[site]:
                            sup_w[site] += cw
                            last_sup[site] = sample
                            last_sup_w[site] = cw
                        elif cw > last_sup_w[site]:
                            sup_w[site] += cw - last_sup_w[site]
                            last_sup_w[site] = cw
            else:
                for site in range(lo, hi):
                    if not job_site_masks[midx, site] or not observed[sample, site]:
                        continue
                    cw = w_tbl[sample, site, 3]
                    if cw > 0.0:
                        ev[site] += w * ev_tbl[sample, site, 3]
                        if sample != last_sup[site]:
                            sup_w[site] += cw
                            last_sup[site] = sample
                            last_sup_w[site] = cw
                        elif cw > last_sup_w[site]:
                            sup_w[site] += cw - last_sup_w[site]
                            last_sup_w[site] = cw
        for site in range(length):
            if not job_site_masks[midx, site]:
                continue
            sw = sup_w[site]
            evidence = ev[site]
            supporters[job, site] = int(math.floor(sw + 0.5))
            major_prob = 1.0 / (1.0 + math.exp(-abs(evidence)))
            if evidence >= 0.0:
                value = major_prob
            else:
                exponential = math.exp(evidence)
                value = exponential / (1.0 + exponential)
            probability[job, site] = value
            if sw >= float(min_supporters) and major_prob >= min_call_probability:
                if evidence > 0.0:
                    calls[job, site] = 1
                elif evidence < 0.0:
                    calls[job, site] = 0
    return probability, supporters, calls


def align_tied_rows(ref_rows: np.ndarray, other_rows: np.ndarray) -> list[tuple[int, ...]]:
    """Complete optimal Hamming-distance partner set ``J*(i)`` in ``other_rows`` for each row ``i`` of ``ref_rows``.

    Uses one compiled exact integer Hungarian matching over Hamming mismatch counts plus exact ``O(K^2)``
    Tarjan SCC on the zero-reduced-cost residual graph when both panels share the same non-zero founder count
    ``K``, returning ALL partners ``j`` that belong to at least one globally optimal matching (invariant under
    founder permutation, 0/1 allele swap and chromosome mirror, independent of solver tie-breaking). Falls back
    to exact row equality matching when ``ref_rows.shape[0] != other_rows.shape[0]`` or ``K == 0``.
    """
    ref = np.asarray(ref_rows)
    other = np.asarray(other_rows)
    k = int(ref.shape[0])
    if k == 0:
        return []
    if other.shape[0] != k or ref.shape[1] != other.shape[1]:
        if other.shape[0] == 0 or ref.shape[1] != other.shape[1]:
            return [() for _ in range(k)]
        return [tuple(int(j) for j in np.flatnonzero(np.all(other == row, axis=1))) for row in ref]
    if k == 1:
        return [(0,)]

    if ref.dtype == np.int8 and other.dtype == np.int8:
        dist = _pairwise_hamming_2d(
            np.ascontiguousarray(ref, dtype=np.int8), np.ascontiguousarray(other, dtype=np.int8)
        )
    else:
        dist = _pairwise_hamming_2d(
            np.ascontiguousarray(ref, dtype=np.int64), np.ascontiguousarray(other, dtype=np.int64)
        )
    partner, tight = _hungarian_tight_kernel(dist)
    return [tuple(int(j) for j in np.sort(partner[tight[i]])) for i in range(k)]


@kernel(overloads="i64[1]*5, f64[1], i64[1]", cache=True, nogil=True)
def _panel_carrier_sigs(offsets, samples, seg_lo, seg_hi, partners, weights, hap_ids):
    """Compute partner haplotype tags and 128-bit SplitMix64 carrier signatures for all K founders of one panel."""
    k = len(offsets) - 1
    m = len(samples)
    ptags = np.empty(m, dtype=np.int64)
    h1 = np.zeros(k, dtype=np.uint64)
    h2 = np.zeros(k, dtype=np.uint64)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)
    w_u64 = weights.view(np.uint64)
    for f in range(k):
        s0 = offsets[f]
        s1 = offsets[f + 1]
        a = np.uint64(s1 - s0) * c1
        b = np.uint64(s1 - s0) * c2 ^ c3
        for idx in range(s0, s1):
            par = partners[idx]
            if par == f:
                pt = -1
            elif par >= k:
                pt = -2
            else:
                pt = hap_ids[par]
            ptags[idx] = pt
            x = np.uint64(samples[idx]) * c1 ^ np.uint64(seg_lo[idx]) * c2 ^ np.uint64(seg_hi[idx]) * c3
            y = np.uint64(pt + 3) * c2 ^ w_u64[idx] * c1
            a = (a ^ x) * c2
            a ^= a >> np.uint64(31)
            a = (a ^ y) * c3
            a ^= a >> np.uint64(27)
            b = (b + y + c1) * c3
            b ^= b >> np.uint64(29)
            b = (b + x + c2) * c1
            b ^= b >> np.uint64(33)
        h1[f] = a
        h2[f] = b
    return ptags, h1, h2


def _panel_alignment_components(all_rows: list[np.ndarray]) -> dict[int, list[tuple[int, int]]]:
    """Connected components of optimal pairwise row matchings across ``all_rows`` (list of int8[K_a, L])."""
    m = len(all_rows)
    k0 = int(all_rows[0].shape[0])
    if m > 1 and k0 > 0 and all(int(r.shape[0]) == k0 for r in all_rows):
        row_map: dict[bytes, int] = {}
        unique_list: list[np.ndarray] = []
        row_ids = np.empty((m, k0), dtype=np.int64)
        for a, rows_a in enumerate(all_rows):
            for i in range(k0):
                key = rows_a[i].tobytes()
                uid = row_map.get(key)
                if uid is None:
                    uid = len(unique_list)
                    row_map[key] = uid
                    unique_list.append(rows_a[i])
                row_ids[a, i] = uid
        unique_arr = np.ascontiguousarray(np.vstack(unique_list), dtype=np.int8)
        roots = _align_equal_k_components_kernel(unique_arr, row_ids)
        components: dict[int, list[tuple[int, int]]] = {}
        for a in range(m):
            off_a = a * k0
            for i in range(k0):
                root = int(roots[off_a + i])
                components.setdefault(root, []).append((a, i))
        return components

    offsets = [0]
    for r in all_rows:
        offsets.append(offsets[-1] + int(r.shape[0]))
    n_verts = offsets[-1]
    parent = list(range(n_verts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    for a in range(m):
        off_a = offsets[a]
        for b in range(a + 1, m):
            off_b = offsets[b]
            matches = align_tied_rows(all_rows[a], all_rows[b])
            for i, js in enumerate(matches):
                u = off_a + i
                for j in js:
                    _union(u, off_b + j)

    components = {}
    for a in range(m):
        off_a = offsets[a]
        for i in range(int(all_rows[a].shape[0])):
            root = _find(off_a + i)
            components.setdefault(root, []).append((a, i))
    return components


def _shared_alternative_calls(haplotypes, unknown, probability, support, calls, alternatives):
    """Conservative calls across connected components of optimal founder matchings over all tied winners.

    Builds the undirected graph on every tied panel's rows (panel 0 = representative solution, panels 1..M-1 =
    alternatives) with edges from every pairwise ``align_tied_rows(P_a, P_b)`` call, then intersects every row
    in each connected component. Every equal-K component has the exact same multiplicity in every panel, so the
    released row multiset is invariant to representative choice, panel order and row permutation, and equivariant
    under 0/1 allele swap and chromosome mirror.
    """
    rows0 = np.where(unknown, -1, haplotypes).astype(np.int8)
    k0 = int(rows0.shape[0])
    if k0 == 0 or not alternatives:
        return
    all_rows = [rows0]
    all_prob = [np.asarray(probability, dtype=np.float64).copy()]
    all_sup = [np.asarray(support).copy()]
    all_calls = [np.asarray(calls, dtype=np.int8).copy()]
    for panel, panel_unknown, panel_probability, panel_support, panel_calls in alternatives:
        all_rows.append(np.where(panel_unknown, -1, panel).astype(np.int8))
        all_prob.append(np.asarray(panel_probability, dtype=np.float64).copy())
        all_sup.append(np.asarray(panel_support).copy())
        all_calls.append(np.asarray(panel_calls, dtype=np.int8).copy())

    m = len(all_rows)
    components = _panel_alignment_components(all_rows)

    for members in components.values():
        panel0_founders = [i for a, i in members if a == 0]
        if not panel0_founders:
            continue
        if len({a for a, _ in members}) < m:
            for founder in panel0_founders:
                calls[founder] = -1
                probability[founder] = 0.5
                support[founder] = 0
            continue
        comp_rows = np.asarray([all_rows[a][i] for a, i in members], dtype=np.int8)
        comp_calls = np.asarray([all_calls[a][i] for a, i in members], dtype=np.int8)
        comp_prob = np.asarray([all_prob[a][i] for a, i in members], dtype=np.float64)
        comp_sup = np.asarray([all_sup[a][i] for a, i in members])
        # Decouple latent_agreed from call_agreed (D04-49): preserve least-confident posterior and support
        # whenever the aligned latent alleles agree even if one alternative's call crosses 0.85 -> -1.
        latent_agreed = (comp_rows[0] >= 0) & np.all(comp_rows == comp_rows[0:1], axis=0)
        call_agreed = latent_agreed & (comp_calls[0] >= 0) & np.all(comp_calls == comp_calls[0:1], axis=0)
        low_p = np.min(comp_prob, axis=0)
        high_p = np.max(comp_prob, axis=0)
        least_conf = np.where(low_p >= 0.5, low_p, np.where(high_p <= 0.5, high_p, 0.5))
        out_prob = np.where(latent_agreed, least_conf, 0.5)
        out_sup = np.where(latent_agreed, np.min(comp_sup, axis=0), 0)
        out_calls = np.where(call_agreed, comp_calls[0], -1).astype(np.int8)
        for founder in panel0_founders:
            calls[founder] = out_calls
            probability[founder] = out_prob
            support[founder] = out_sup


def _search_status(summary: SearchSummary) -> DiscoverySearchStatus:
    """Freeze the exact computational status, separating only declared diagnostics."""
    return DiscoverySearchStatus(
        k_values=summary.k_values,
        k_log_scores=summary.k_log_scores,
        natural_k_ceiling=summary.natural_k_ceiling,
        expansions=summary.expansions,
        data_starts=summary.data_starts,
        exact_scores=summary.exact_scores,
        exact_score_cache_hits=summary.exact_score_cache_hits,
        residual_calls=summary.residual_calls,
        residual_rows=summary.residual_rows,
        limits=summary.limits,
        heuristic_gauge_cuts=summary.heuristic_gauge_cuts,
        stop_reason=summary.stop_reason,
        certified=summary.certified,
        tie_quantum=summary.tie_quantum,
        ambiguous=summary.ambiguous,
        tied_alternatives=summary.tied_alternatives,
        score_margin=summary.score_margin,
        search_incomplete=summary.search_incomplete,
        omissions=tuple(DiscoveryOmission(**item) for item in summary.omissions),
        unresolved=summary.unresolved,
        archive_max_k=summary.archive_max_k,
        shadow_merged=summary.shadow_merged,
        shadow_merge_delta_nats=summary.shadow_merge_delta_nats,
    )


def materialise(
    block: int,
    site_start: int,
    positions: np.ndarray,
    kept: np.ndarray,
    likelihoods: np.ndarray,
    observed: np.ndarray,
    search: BlockSearch,
    config: DiscoveryParameters,
    diagnostics: BlockDiagnostics | None = None,
    cohort: np.ndarray | None = None,
    *,
    kept_only: bool = False,
) -> DiscoveredBlock:
    """The DiscoveredBlock of a searched block: the selected panel released by the raw rule.

    When ``kept_only=True``, ``likelihoods``, ``observed`` and ``cohort`` are already restricted
    to the block's ``kept`` sites (avoiding full-span desert buffers) and released outputs are
    scattered back onto the full ``len(positions)`` axis.
    """
    solution = search.selected
    if diagnostics is not None:
        diagnostics.capture_search(search.summary)
    length = len(positions)
    kept_mask = np.ascontiguousarray(kept, dtype=np.bool_)
    n_kept = int(np.count_nonzero(kept_mask))
    if kept_only:
        if observed.ndim != 2 or observed.shape[1] != n_kept:
            raise ValueError(f"kept_only observed must have {n_kept} sites; got shape {observed.shape}")
        if likelihoods.ndim != 3 or likelihoods.shape[:2] != observed.shape or likelihoods.shape[2] != 3:
            raise ValueError(
                f"kept_only likelihoods must have shape ({observed.shape[0]}, {n_kept}, 3); got {likelihoods.shape}"
            )
        if cohort is not None and (cohort.ndim != 3 or cohort.shape[:2] != observed.shape or cohort.shape[2] != 2):
            raise ValueError(
                f"kept_only cohort must have shape ({observed.shape[0]}, {n_kept}, 2); got {cohort.shape}"
            )
    if solution is None:
        return DiscoveredBlock(
            block=int(block),
            site_start=int(site_start),
            positions=np.ascontiguousarray(positions, dtype=np.int64),
            kept=kept_mask,
            latent=np.empty((0, n_kept), dtype=np.int8),
            calls=np.empty((0, length), dtype=np.int8),
            alt_probability=np.full((0, length), 0.5),
            support=np.zeros((0, length), dtype=np.int32),
            unknown_mass=1.0,
            unknown_copies=0.0,
            copies=0,
            nll=math.inf,
            search=_search_status(search.summary),
            latent_unknown=np.empty((0, n_kept), dtype=np.bool_),
        )
    k = solution.k
    if kept_only:
        observed_kept = np.ascontiguousarray(observed, dtype=np.bool_)
        likelihoods_kept = np.ascontiguousarray(likelihoods, dtype=np.float64)
        cohort_kept = None if cohort is None else np.ascontiguousarray(cohort, dtype=np.float64)
    else:
        observed_kept = np.ascontiguousarray(observed[:, kept_mask])
        likelihoods_kept = np.ascontiguousarray(likelihoods[:, kept_mask])
        cohort_kept = None if cohort is None else np.ascontiguousarray(cohort[:, kept_mask])
    sol_rle = solution.bin_assignments
    mask = None if sol_rle is not None else solution_tie_mask(solution)
    latent_unknown = unknown_alleles(
        solution.assignments, observed_kept, k, tie_mask=mask, bin_assignments=sol_rle
    )
    seen = {known_content_key(solution.haplotypes, latent_unknown)}
    tied, tied_nll, tied_unknown = [], [], []
    unique_alts = []
    for panel in search.alternatives:
        panel_rle = panel.bin_assignments
        panel_mask = None if panel_rle is not None else solution_tie_mask(panel)
        unknown = unknown_alleles(
            panel.assignments, observed_kept, panel.k, tie_mask=panel_mask, bin_assignments=panel_rle
        )
        key = known_content_key(panel.haplotypes, unknown)
        if key in seen:
            continue
        seen.add(key)
        tied.append(np.ascontiguousarray(panel.haplotypes, dtype=np.int8))
        tied_nll.append(float(panel.nll))
        tied_unknown.append(np.ascontiguousarray(unknown, dtype=np.bool_))
        panel_cell = fixed_policy(
            "discovery.release.cell",
            (panel.quanta if panel.quanta is not None else BlockQuanta.floors()).cell,
            reverse=_CELL_BAND_REVERSE,
        ).quantum()
        unique_alts.append((panel, unknown, panel_rle, panel_mask, panel_cell))

    base_cell = fixed_policy(
        "discovery.release.cell",
        (solution.quanta if solution.quanta is not None else BlockQuanta.floors()).cell,
        reverse=_CELL_BAND_REVERSE,
    ).quantum()
    can_batch = bool(unique_alts) and k > 0 and n_kept > 0 and likelihoods_kept.shape[0] > 0

    if not can_batch:
        probability_kept, supporters_kept, calls_kept, evaluated, banded = _release(
            likelihoods_kept,
            solution.haplotypes,
            solution.assignments,
            observed_kept,
            cohort_kept,
            config.release,
            solution.quanta,
            mask,
            bin_assignments=sol_rle,
        )
        if unique_alts:
            alternatives = []
            for panel, unknown, panel_rle, panel_mask, _panel_cell in unique_alts:
                panel_probability, panel_support, panel_calls = _release(
                    likelihoods_kept,
                    panel.haplotypes,
                    panel.assignments,
                    observed_kept,
                    cohort_kept,
                    config.release,
                    panel.quanta,
                    panel_mask,
                    bin_assignments=panel_rle,
                )[:3]
                alternatives.append((panel.haplotypes, unknown, panel_probability, panel_support, panel_calls))
            _shared_alternative_calls(
                solution.haplotypes, latent_unknown, probability_kept, supporters_kept, calls_kept, alternatives
            )
    else:
        # Align tied panels FIRST so we know which components and sites actually agree before releasing alternatives,
        # compute shared log-odds tables once (with exact need_unk), and deduplicate identical carrier+partner founders.
        all_rows = [np.where(latent_unknown, -1, solution.haplotypes).astype(np.int8)]
        for panel, unknown, _prle, _pmask, _pcell in unique_alts:
            all_rows.append(np.where(unknown, -1, panel.haplotypes).astype(np.int8))
        m_panels = len(all_rows)
        components = _panel_alignment_components(all_rows)

        # Build carrier lists for solution + matching-cell alternatives to detect exact need_unk and deduplicate jobs.
        rle0 = (
            sol_rle
            if sol_rle is not None
            else whole_block_bin_assignments(k, n_kept, solution.assignments, mask)
        )
        first0, second0 = pair_indices(k)
        carriers_list: list[tuple | None] = [
            _release_binned_carriers(
                k,
                rle0.bin_starts,
                rle0.bin_stops,
                rle0.seg_offsets,
                rle0.seg_bstart,
                rle0.seg_bstop,
                rle0.seg_a,
                rle0.seg_b,
                rle0.tie_offsets,
                rle0.tie_states,
                first0,
                second0,
            )
        ]
        need_unk = bool(len(carriers_list[0][4]) > 0 and int(carriers_list[0][4].max()) >= k)
        for panel, _unknown, panel_rle, panel_mask, panel_cell in unique_alts:
            if panel_cell == base_cell and panel.k > 0:
                prle = (
                    panel_rle
                    if panel_rle is not None
                    else whole_block_bin_assignments(panel.k, n_kept, panel.assignments, panel_mask)
                )
                fp, sp = pair_indices(panel.k)
                car = _release_binned_carriers(
                    panel.k,
                    prle.bin_starts,
                    prle.bin_stops,
                    prle.seg_offsets,
                    prle.seg_bstart,
                    prle.seg_bstop,
                    prle.seg_a,
                    prle.seg_b,
                    prle.tie_offsets,
                    prle.tie_states,
                    fp,
                    sp,
                )
                if not need_unk and len(car[4]) > 0 and int(car[4].max()) >= panel.k:
                    need_unk = True
                carriers_list.append(car)
            else:
                carriers_list.append(None)

        lik_ro = _ro_view(likelihoods_kept, np.float64)
        obs_ro = _ro_view(observed_kept, np.bool_)
        coh_ro = _ro_view(cohort_law(cohort_kept, likelihoods_kept.shape[:2]), np.float64)
        w_tbl, ev_tbl, band_tbl = _precompute_release_tables(
            lik_ro, obs_ro, coh_ro, float(base_cell), np.bool_(need_unk)
        )
        probability_kept, supporters_kept, calls_kept, eval_arr, band_arr = _release_from_tables_kernel(
            w_tbl,
            ev_tbl,
            band_tbl,
            _ro_view(solution.haplotypes, np.int64),
            obs_ro,
            int(config.release.min_supporters),
            float(config.release.min_call_probability),
            *carriers_list[0],
        )
        evaluated = int(eval_arr.sum())
        banded = int(band_arr.sum())

        # Intern all distinct haplotype rows across panels so identical partner haplotypes get identical carrier keys.
        hap_panels = [np.ascontiguousarray(solution.haplotypes, dtype=np.int64)] + [
            np.ascontiguousarray(panel.haplotypes, dtype=np.int64) for panel, *_ in unique_alts
        ]
        hap_map: dict[bytes, int] = {}
        unique_hap_list: list[np.ndarray] = []
        hap_ids: list[np.ndarray] = []
        for hp in hap_panels:
            ids = np.empty(hp.shape[0], dtype=np.int64)
            for f_idx in range(hp.shape[0]):
                hkey = hp[f_idx].astype(np.int8, copy=False).tobytes()
                uid = hap_map.get(hkey)
                if uid is None:
                    uid = len(unique_hap_list)
                    hap_map[hkey] = uid
                    unique_hap_list.append(hp[f_idx])
                ids[f_idx] = uid
            hap_ids.append(ids)
        unique_haps_ro = _ro_view(np.vstack(unique_hap_list), np.int64)

        # Precompute partner haplotype tags and 128-bit carrier signatures once per panel in compiled Numba.
        panel_sigs: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
        for p_idx, car in enumerate(carriers_list):
            if car is None:
                panel_sigs.append(None)
            else:
                panel_sigs.append(_panel_carrier_sigs(*car, hap_ids[p_idx]))

        # Seed exact founder release cache from panel 0 (solution).
        sol_prob_copy = probability_kept.copy()
        sol_sup_copy = supporters_kept.copy()
        sol_calls_copy = calls_kept.copy()
        founder_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        car0 = carriers_list[0]
        psig0 = panel_sigs[0]
        assert car0 is not None and psig0 is not None
        off0 = car0[0]
        _, h1_0, h2_0 = psig0
        for f_idx in range(k):
            nseg0 = int(off0[f_idx + 1] - off0[f_idx])
            sig0 = (nseg0, int(h1_0[f_idx]), int(h2_0[f_idx]))
            founder_cache.setdefault(sig0, (sol_prob_copy[f_idx], sol_sup_copy[f_idx], sol_calls_copy[f_idx]))

        # Fallback full releases only for rare alternatives whose cell_tie != base_cell.
        diff_cell_rel: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        comp_records: list[tuple[list[int], list[tuple[int, int]], np.ndarray | None]] = []
        pending_jobs: dict[tuple[int, int, int], tuple[int, int, np.ndarray]] = {}
        member_sig: dict[tuple[int, int], tuple[int, int, int]] = {}

        for members in components.values():
            panel0_founders = [i for a, i in members if a == 0]
            if not panel0_founders:
                continue
            if len({a for a, _ in members}) < m_panels:
                comp_records.append((panel0_founders, members, None))
                continue
            comp_rows = np.asarray([all_rows[a][i] for a, i in members], dtype=np.int8)
            latent_agreed = (comp_rows[0] >= 0) & np.all(comp_rows == comp_rows[0:1], axis=0)
            comp_records.append((panel0_founders, members, latent_agreed))
            if not np.any(latent_agreed):
                continue
            for a, f_idx in members:
                if a == 0:
                    continue
                car_a = carriers_list[a]
                psig_a = panel_sigs[a]
                if car_a is None or psig_a is None:
                    if a not in diff_cell_rel:
                        panel, _unk, prle, pmask, _pcell = unique_alts[a - 1]
                        diff_cell_rel[a] = _release(
                            likelihoods_kept,
                            panel.haplotypes,
                            panel.assignments,
                            observed_kept,
                            cohort_kept,
                            config.release,
                            panel.quanta,
                            pmask,
                            bin_assignments=prle,
                        )[:3]
                    continue
                off_a = car_a[0]
                nseg_a = int(off_a[f_idx + 1] - off_a[f_idx])
                sig = (nseg_a, int(psig_a[1][f_idx]), int(psig_a[2][f_idx]))
                member_sig[(a, f_idx)] = sig
                if sig in founder_cache:
                    continue
                prev = pending_jobs.get(sig)
                if prev is None:
                    pending_jobs[sig] = (a, f_idx, latent_agreed.copy())
                else:
                    prev[2][:] |= latent_agreed

        if pending_jobs:
            sigs = list(pending_jobs.keys())
            n_jobs = len(sigs)
            job_offsets = np.zeros(n_jobs + 1, dtype=np.int64)
            for idx_j, sig in enumerate(sigs):
                job_offsets[idx_j + 1] = job_offsets[idx_j] + sig[0]
            tot_m = int(job_offsets[n_jobs])
            j_sam = np.empty(tot_m, dtype=np.int64)
            j_lo = np.empty(tot_m, dtype=np.int64)
            j_hi = np.empty(tot_m, dtype=np.int64)
            j_ptag = np.empty(tot_m, dtype=np.int64)
            j_wt = np.empty(tot_m, dtype=np.float64)
            j_masks = np.empty((n_jobs, n_kept), dtype=np.bool_)
            for idx_j, sig in enumerate(sigs):
                a_j, f_j, smask = pending_jobs[sig]
                car_j = carriers_list[a_j]
                psig_j = panel_sigs[a_j]
                assert car_j is not None and psig_j is not None
                s0 = int(car_j[0][f_j])
                s1 = int(car_j[0][f_j + 1])
                d0 = int(job_offsets[idx_j])
                d1 = int(job_offsets[idx_j + 1])
                if d1 > d0:
                    j_sam[d0:d1] = car_j[1][s0:s1]
                    j_lo[d0:d1] = car_j[2][s0:s1]
                    j_hi[d0:d1] = car_j[3][s0:s1]
                    j_ptag[d0:d1] = psig_j[0][s0:s1]
                    j_wt[d0:d1] = car_j[5][s0:s1]
                j_masks[idx_j] = smask
            j_prob, j_sup, j_calls = _release_subset_from_tables_kernel(
                w_tbl,
                ev_tbl,
                unique_haps_ro,
                obs_ro,
                int(config.release.min_supporters),
                float(config.release.min_call_probability),
                job_offsets,
                j_sam,
                j_lo,
                j_hi,
                j_ptag,
                j_wt,
                np.arange(n_jobs, dtype=np.int64),
                j_masks,
            )
            for idx_j, sig in enumerate(sigs):
                founder_cache[sig] = (j_prob[idx_j], j_sup[idx_j], j_calls[idx_j])

        # Apply exact connected-component intersection onto solution's outputs.
        for panel0_founders, members, latent_agreed in comp_records:
            if latent_agreed is None or not np.any(latent_agreed):
                for founder in panel0_founders:
                    calls_kept[founder] = -1
                    probability_kept[founder] = 0.5
                    supporters_kept[founder] = 0
                continue
            comp_probs = []
            comp_sups = []
            comp_calls = []
            for a, f_idx in members:
                if a == 0:
                    comp_probs.append(sol_prob_copy[f_idx])
                    comp_sups.append(sol_sup_copy[f_idx])
                    comp_calls.append(sol_calls_copy[f_idx])
                elif a in diff_cell_rel:
                    pr, su, ca = diff_cell_rel[a]
                    comp_probs.append(pr[f_idx])
                    comp_sups.append(su[f_idx])
                    comp_calls.append(ca[f_idx])
                else:
                    pr, su, ca = founder_cache[member_sig[(a, f_idx)]]
                    comp_probs.append(pr)
                    comp_sups.append(su)
                    comp_calls.append(ca)
            prob_arr = np.asarray(comp_probs, dtype=np.float64)
            sup_arr = np.asarray(comp_sups)
            call_arr = np.asarray(comp_calls, dtype=np.int8)
            call_agreed = latent_agreed & (call_arr[0] >= 0) & np.all(call_arr == call_arr[0:1], axis=0)
            low_p = np.min(prob_arr, axis=0)
            high_p = np.max(prob_arr, axis=0)
            least_conf = np.where(low_p >= 0.5, low_p, np.where(high_p <= 0.5, high_p, 0.5))
            out_prob = np.where(latent_agreed, least_conf, 0.5)
            out_sup = np.where(latent_agreed, np.min(sup_arr, axis=0), 0)
            out_calls = np.where(call_agreed, call_arr[0], -1).astype(np.int8)
            for founder in panel0_founders:
                calls_kept[founder] = out_calls
                probability_kept[founder] = out_prob
                supporters_kept[founder] = out_sup

    events = dict(search.summary.tie_events)
    events["discovery.release.cell_band"] = dict(decisions=evaluated, inside_tie=banded, wide=0, boundary=0)
    if diagnostics is not None:
        diagnostics.capture_search(search.summary, tie_events=events)
    summary = _search_status(search.summary)
    alt_probability = np.full((k, length), 0.5, dtype=np.float64)
    alt_probability[:, kept_mask] = probability_kept
    support = np.zeros((k, length), dtype=np.int32)
    support[:, kept_mask] = supporters_kept
    calls = np.full((k, length), -1, dtype=np.int8)
    calls[:, kept_mask] = calls_kept

    # D-proc averages unexplained copy mass smoothly across the entire winning tie class
    # (order-, convention-, swap-, and mirror-invariant; eliminates lexicographic min-key cliff, D04-21).
    winning_panels = (solution, *search.alternatives)
    has_depth = observed_kept.any(axis=1)
    copies = 2 * int(np.count_nonzero(has_depth))
    u_values: list[float] = []
    for panel in winning_panels:
        panel_rle_cal = panel.bin_assignments
        if panel_rle_cal is not None:
            u_sum = math.fsum(np.asarray(panel_rle_cal.unknown_float, dtype=np.float64)[has_depth].tolist())
            # Keep u_sum as first argument so an unexpected NaN propagates to DiscoveredBlock.__post_init__.
            u_p = min(max(u_sum, 0.0), float(copies))
        else:
            u_p = float(int(np.asarray(panel.unknown_slots)[has_depth].sum()))
        u_values.append(u_p)
    if any(math.isnan(v) for v in u_values):
        u_copies = float("nan")
    else:
        u_copies = math.fsum(sorted(u_values)) / float(len(u_values))
    u_mass = 1.0 if copies == 0 else u_copies / float(copies)

    return DiscoveredBlock(
        block=int(block),
        site_start=int(site_start),
        positions=np.ascontiguousarray(positions, dtype=np.int64),
        kept=kept_mask,
        latent=np.ascontiguousarray(solution.haplotypes, dtype=np.int8),
        calls=calls,
        alt_probability=alt_probability,
        support=support,
        unknown_mass=u_mass,
        unknown_copies=u_copies,
        copies=copies,
        nll=float(solution.nll),
        search=summary,
        latent_unknown=np.ascontiguousarray(latent_unknown, dtype=np.bool_),
        tied_panels=tuple(tied),
        tied_panel_nll=np.asarray(tied_nll, dtype=np.float64),
        tied_unknown=tuple(tied_unknown),
    )


__all__ = ["DiscoveredBlock", "align_tied_rows", "soft_align_tied_rows", "release_alleles", "materialise"]
