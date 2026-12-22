"""Agree both convention solves and release meiosis chains (FP20, FP21)."""

import numpy as np

from ...contracts.phase import AgreedRelease, SampleRelease
from ...core.kernels import kernel
from .parameters import MEIOSIS_RESET_TOLERANCE, ORIGIN_BIN_BATCH


def unanchored_frame_bins(agreed: AgreedRelease, site_bin: np.ndarray, B: int) -> np.ndarray:
    """bool [B]: bins where a sample has at least one unphased heterozygote and zero phased heterozygotes."""
    if B <= 0 or len(site_bin) == 0:
        return np.zeros(max(0, B), dtype=bool)
    calls = agreed.calls
    het = (calls[:, 0] >= 0) & (calls[:, 1] >= 0) & (calls[:, 0] != calls[:, 1])
    if not het.any():
        return np.zeros(B, dtype=bool)
    und = agreed.undetermined
    n_unphased = np.bincount(site_bin[het & und], minlength=B)[:B]
    n_phased = np.bincount(site_bin[het & ~und], minlength=B)[:B]
    return (n_unphased > 0) & (n_phased == 0)


def _apply_flip_bin_resets(
    reset: np.ndarray,
    blocked: np.ndarray,
    b_prev: np.ndarray,
    b_cur: np.ndarray,
    B: int,
) -> None:
    """Vectorized difference-array update for same-bin and cross-bin orientation flips."""
    if len(b_prev) == 0:
        return
    same = b_cur == b_prev
    if np.any(same):
        sb = b_cur[same]
        blocked[sb] = True
        reset[sb] = True
        sb1 = sb + 1
        reset[sb1[sb1 < B]] = True
    cross = ~same
    if np.any(cross):
        starts = b_prev[cross] + 1
        stops = b_cur[cross] + 1
        valid = starts < stops
        if np.any(valid):
            diff = np.bincount(starts[valid], minlength=B + 1)
            diff -= np.bincount(stops[valid], minlength=B + 1)
            reset |= np.cumsum(diff[:B]) > 0


def agreed_bin_resets(
    first: SampleRelease,
    second: SampleRelease,
    agreed: AgreedRelease,
    site_bin: np.ndarray,
    B: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric (reset bool [B], blocked bool [B]) for meiosis chains from both solves and their agreement.

    Pure bin-edge cuts from ``first.set_breaks | second.set_breaks`` set ``reset[b] = True`` directly on the bin
    axis without shifting onto a later bin. Within each cut-bounded segment, consecutive agreed phased heterozygotes
    whose relative solve orientation flips set:
      - same-bin flip (``b_cur == b_prev``): ``blocked[b] = reset[b] = reset[b + 1] = True``;
      - cross-bin flip (``b_prev < b_cur``): ``reset[b_prev + 1 : b_cur + 1] = True``.
    """
    reset = np.zeros(B, dtype=bool)
    blocked = np.zeros(B, dtype=bool)
    if B <= 0:
        return reset, blocked
    for c in (*first.set_breaks, *second.set_breaks):
        ci = int(c)
        if 0 < ci < B:
            reset[ci] = True
    if len(site_bin) == 0:
        return reset, blocked
    bin_seg = np.cumsum(reset)
    calls = agreed.calls
    phased = (calls[:, 0] >= 0) & (calls[:, 1] >= 0) & (calls[:, 0] != calls[:, 1]) & ~agreed.undetermined
    phased_idx = np.flatnonzero(phased)
    if len(phased_idx) >= 2:
        p_bins = site_bin[phased_idx]
        p_seg = bin_seg[p_bins]
        p_flip = first.calls[phased_idx, 0] != second.calls[phased_idx, 0]
        changed = (p_seg[1:] == p_seg[:-1]) & (p_flip[1:] != p_flip[:-1])
        idx = np.flatnonzero(changed)
        if len(idx):
            _apply_flip_bin_resets(reset, blocked, p_bins[idx], p_bins[idx + 1], B)
    return reset, blocked


def align_unlinked_parent_segments(
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    reset: np.ndarray,
    blocked: np.ndarray,
    unanchored_p: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align default/mirror unlinked-parent homologue orders with local orientation-transition breaks (D10-26).

    Instead of invalidating an entire multi-Mb segment when a single bin swaps labels between default and mirror
    solves, breaks and blocks locally across consecutive comparable bins whose relative solve orientation changes
    (preserving exact chromosome-mirror symmetry and aligning each surviving sub-segment cleanly).
    """
    B = x_mat.shape[1]
    reset = np.asarray(reset, dtype=bool).copy()
    blocked = np.asarray(blocked, dtype=bool).copy()
    if B == 0:
        return reset, blocked, np.zeros(0, dtype=bool)
    if unanchored_p is not None:
        u = np.asarray(unanchored_p, dtype=bool)
        reset |= u
        if B > 1:
            reset[1:] |= u[:-1]
        blocked |= u
    segment = np.cumsum(reset)
    comparable = (
        (x_mat[0] != x_mat[1])
        & (np.minimum(x_mat[0], x_mat[1]) == np.minimum(y_mat[0], y_mat[1]))
        & (np.maximum(x_mat[0], x_mat[1]) == np.maximum(y_mat[0], y_mat[1]))
    )
    swapped = comparable & (y_mat[0] == x_mat[1])
    comp_idx = np.flatnonzero(comparable)
    if len(comp_idx) >= 2:
        c_seg = segment[comp_idx]
        c_swap = swapped[comp_idx]
        changed = (c_seg[1:] == c_seg[:-1]) & (c_swap[1:] != c_swap[:-1])
        idx = np.flatnonzero(changed)
        if len(idx):
            b_prev = comp_idx[idx]
            b_cur = comp_idx[idx + 1]
            diff = np.bincount(b_prev + 1, minlength=B + 1)
            diff -= np.bincount(b_cur + 1, minlength=B + 1)
            span = np.cumsum(diff[:B]) > 0
            reset |= span
            blocked |= span
            blocked[b_prev] = True
    segment = np.cumsum(reset)
    size = int(segment[-1]) + 1
    n_swapped = np.bincount(segment[swapped & ~blocked], minlength=size)
    n_same = np.bincount(segment[(comparable & ~swapped) & ~blocked], minlength=size)
    mixed = (n_swapped > 0) & (n_same > 0)
    blocked |= mixed[segment]
    flip = ((n_swapped > 0) & ~mixed)[segment]
    return reset, blocked, flip


def edge_chains(model, mirror, chains, mirrored_chains, theta_m, starts, tau, *, unanchored=None, map_work=map):
    """{(parent, child, slot): (source int8 [B], support float32 [B], reset bool [B])} for every linked homologue of
    the component, from both solves' release chains (release_sample's "chain").

    A chain resets at the component's first bin, at meiosis resets (theta_m = 1/2), at the parent's and the
    child's released phase-set resets (``starts``), and around any unanchored frame bin of an unlinked parent
    (``unanchored``). Source 0/1 refers to the parent's homologue order: slot order for a parent with a linked
    parent, else each solve's own gauge, so within a segment the mirrored solve's sources are aligned to the default
    solve by the parent's labels (a segment whose two label orders disagree is blocked), and a bin is released only
    where the parent's aligned label pair is the same in both solves, so that a source names the same copied labels.
    The released source of a bin is the parent homologue that both aligned solves give a posterior of at least
    ``tau`` (else -1), its support the smaller of the two posteriors.
    """
    B = model.B
    edges = [(int(model.par[c, k]), c, k) for c, k in zip(*np.nonzero(model.par >= 0), strict=True)]
    if B <= 0:
        empty_src = np.empty(0, dtype=np.int8)
        empty_sup = np.empty(0, dtype=np.float32)
        empty_rst = np.empty(0, dtype=bool)
        return {edge: (empty_src.copy(), empty_sup.copy(), empty_rst.copy()) for edge in edges}
    base = np.zeros(B, dtype=bool)
    base[0] = True
    reset_decision = np.asarray(theta_m) >= 0.5 - MEIOSIS_RESET_TOLERANCE
    base[1:] |= reset_decision
    def release_edge(edge):
        p, c, k = edge
        a, b = chains[c][k], mirrored_chains[c][k]
        reset = base | starts[p][0] | starts[c][0]
        blocked = starts[p][1] | starts[c][1]
        flip = np.zeros(B, dtype=bool)
        X, Y = model.X[p], mirror.X[p]
        if np.all(model.par[p] < 0):
            u_p = None if unanchored is None else unanchored[p]
            reset, blocked, flip = align_unlinked_parent_segments(X, Y, reset, blocked, u_p)
        blocked |= (np.where(flip, Y[1], Y[0]) != X[0]) | (np.where(flip, Y[0], Y[1]) != X[1])
        va = np.where(a[0] >= tau, 0, np.where(a[1] >= tau, 1, -1))
        vb = np.where(b[0] >= tau, 0, np.where(b[1] >= tau, 1, -1))
        vb = np.where((vb >= 0) & flip, 1 - vb, vb)
        source = np.where((va >= 0) & (va == vb) & ~blocked, va, -1).astype(np.int8)
        support = np.where(source >= 0, np.minimum(np.maximum(a[0], a[1]), np.maximum(b[0], b[1])), 0.0).astype(
            np.float32
        )
        return edge, (source, support, reset)

    return dict(map_work(release_edge, edges))


def agreement(first: SampleRelease, second: SampleRelease, site_bin: np.ndarray) -> AgreedRelease:
    """One sample's release from two solves under opposite tie conventions (released outputs must not depend on a
    convention): genotypes where both call the same genotype (else unknown); a heterozygote is phased where both phase
    it; phase sets break at both solves' breaks and wherever their relative orientation changes (so within a set the
    two agree up to one global flip, and the first solve's orientation is released). Returns (calls, undetermined,
    site indices where a new phase set starts) and, when both releases carry scores, float32 [2, m]: the smaller of
    the two solves' scores, -1 where the agreement releases no genotype (row 0) or no phased heterozygote (row 1)."""
    calls_a, und_a, breaks_a = first.calls, first.undetermined, first.set_breaks
    calls_b, und_b, breaks_b = second.calls, second.undetermined, second.set_breaks
    scores_a, scores_b = first.scores, second.scores
    m = len(site_bin)
    starts = np.zeros(m, dtype=bool)
    cut_bins = np.asarray(sorted(set(breaks_a) | set(breaks_b)), dtype=np.int64)
    first_sites = np.searchsorted(site_bin, cut_bins, side="left")
    starts[first_sites[first_sites < m]] = True
    scores = np.minimum(scores_a, scores_b) if scores_a is not None and scores_b is not None else None
    calls, undetermined = _agree_sites(calls_a, und_a, calls_b, und_b, starts, scores)
    return AgreedRelease(calls, undetermined, np.flatnonzero(starts), scores)


def noncopy_support(models, releases, *, map_work=map):
    """float64 [N, B]: minimum over solves of each sample's maximum track propagated noncopy support (D10-25)."""
    if models[0].B <= 0:
        return np.zeros((models[0].N, 0), dtype=np.float64)

    def scan_bins(start):
        stop = min(start + ORIGIN_BIN_BATCH, models[0].B)
        bins = slice(start, stop)
        out = np.ones((models[0].N, stop - start), dtype=np.float64)
        for model, solved in zip(models, releases, strict=True):
            support = np.zeros((model.N, 2, stop - start), dtype=np.float64)
            # A child's support depends on both parental tracks in this solve. Independent bin batches run together.
            for child in model.order:
                for slot, parent in enumerate(model.par[child]):
                    if parent >= 0:
                        q0, q1 = solved[child].chain[slot, :, bins]
                        support[child, slot] = (1.0 - (q0 + q1)) + q0 * support[parent, 0] + q1 * support[parent, 1]
            np.minimum(out, support.max(axis=1), out=out)
        return out

    return np.concatenate(tuple(map_work(scan_bins, range(0, models[0].B, ORIGIN_BIN_BATCH))), axis=1)


def high_noncopy(models, releases, threshold, *, map_work=map):
    """Bins where each solve has at least one track with high propagated noncopy support."""
    if models[0].B <= 0:
        return np.zeros((models[0].N, 0), dtype=bool)
    return noncopy_support(models, releases, map_work=map_work) >= threshold


_FLANK_DECAY_MASS = 8.0
_PARITY_MIN_MASS = 0.5
_PARITY_MIN_BALANCE = 0.5


def noncopy_weight(support, threshold):
    """Taper from ten times the tolerated residual copy mass to full noncopy support."""
    lo = max(0.5, 1.0 - 10.0 * (1.0 - threshold))
    if threshold <= lo:
        return (support >= threshold).astype(np.float64)
    u = np.clip((support - lo) / (threshold - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@kernel(overloads="f64[1], i64[1], i64[1], f64[1], f64[1], i64", cache=True, nogil=True)
def _flank_evidence(high, bins, frames, total, net, step):
    """Expected flank mass and signed parity from one side of each bin.

    A low bin extends the nearest low stretch. A high bin carries the
    preceding flank through the noncopy interval. Propagate the two
    alternatives separately so a weak boundary cannot split an entire
    tract. Empty bins participate in the recurrence but supply no evidence.
    """
    n = len(bins)
    out = np.zeros((n, 2))
    prev = -1
    low_tot = low_net = carried_tot = carried_net = 0.0
    for k in range(n):
        i = k if step > 0 else n - 1 - k
        if prev < 0 or frames[i] != frames[prev]:
            low_tot = low_net = carried_tot = carried_net = 0.0
        else:
            for empty in range(bins[prev] + step, bins[i], step):
                h = high[empty]
                carried_tot = h * (low_tot + carried_tot)
                carried_net = h * (low_net + carried_net)
                low_tot *= 1.0 - h
                low_net *= 1.0 - h
        out[i, 0] = low_tot + carried_tot
        out[i, 1] = low_net + carried_net
        h = high[bins[i]]
        carried_tot = h * out[i, 0]
        carried_net = h * out[i, 1]
        decay = np.exp(-total[i] / _FLANK_DECAY_MASS)
        low_tot = (1.0 - h) * (total[i] + decay * low_tot)
        low_net = (1.0 - h) * (net[i] + decay * low_net)
        prev = i
    return out


def _disputed_bins(high, frame_starts, site_bin, parity):
    """Select the sites in determinate, opposing bins of a bounded high-support tract (D10-25).

    Accepts either continuous ``(w_same, w_swap)`` float64 arrays from ``paint_parity_scores`` or legacy ``int8``
    parity arrays from ``paint_parity``. Uses bin-level continuous parity balance (avoiding single-site veto) and
    cumulative-mass exponentially decayed flank windows (avoiding single-nearest-bin cliff). Exact mirror symmetry.
    """
    if isinstance(parity, tuple):
        w_same = np.asarray(parity[0], dtype=np.float64)
        w_swap = np.asarray(parity[1], dtype=np.float64)
    else:
        arr = np.asarray(parity)
        w_same = (arr == 0).astype(np.float64)
        w_swap = (arr == 1).astype(np.float64)
    new_group = np.r_[True, site_bin[1:] != site_bin[:-1], False]
    new_group[frame_starts] = True
    group_starts = np.flatnonzero(new_group[:-1])
    group_bins = site_bin[group_starts]
    group_frames = np.searchsorted(frame_starts, group_starts, side="right")
    s_same = np.add.reduceat(w_same, group_starts)
    s_swap = np.add.reduceat(w_swap, group_starts)
    s_tot = s_same + s_swap
    s_net = s_swap - s_same
    high = np.require(high, dtype=np.float64, requirements=("C", "W"))
    group_bins = np.require(group_bins, dtype=np.int64, requirements=("C", "W"))
    left = _flank_evidence(high, group_bins, group_frames, s_tot, s_net, 1)
    right = _flank_evidence(high, group_bins, group_frames, s_tot, s_net, -1)
    strength = high[group_bins]
    mask = (strength * s_tot > _PARITY_MIN_MASS) & (strength * np.abs(s_net) > _PARITY_MIN_BALANCE * s_tot)
    for flank in (left, right):
        mass, signed = flank.T
        mask &= (mass > _PARITY_MIN_MASS) & (np.abs(signed) > _PARITY_MIN_BALANCE * mass) & (signed * s_net < 0.0)
    return np.repeat(mask, np.diff(np.r_[group_starts, len(site_bin)]))


def withhold_local_phase(agreed, high, site_bin, tie_starts, parity):
    """Update phase flags and scores of the newly agreed release in the native phase frames. ``parity`` is either
    continuous ``(w_same, w_swap)`` float64 [L_r] (``painting_inputs.paint_parity_scores``, D10-25), legacy
    ``int8 [L_r]`` (``painting_inputs.paint_parity``), or a callable of ``agreed`` returning either."""
    if not len(site_bin) or not high.any():
        return
    g0, g1 = agreed.calls.T
    phased = (g0 >= 0) & (g1 >= 0) & (g0 != g1) & ~agreed.undetermined
    if callable(parity):
        parity = parity(agreed)
    if isinstance(parity, tuple):
        w_same = np.where(phased, np.asarray(parity[0], dtype=np.float64), 0.0)
        w_swap = np.where(phased, np.asarray(parity[1], dtype=np.float64), 0.0)
        parity_in: np.ndarray | tuple[np.ndarray, np.ndarray] = (w_same, w_swap)
    else:
        parity_in = np.where(phased, parity, np.int8(-1))
    frame_starts = np.union1d(agreed.set_starts, tie_starts)
    mask = _disputed_bins(high, frame_starts, site_bin, parity_in) & phased
    agreed.undetermined[mask] = True
    if agreed.scores is not None:
        agreed.scores[1, mask] = -1.0


@kernel(
    overloads=(
        "i8[2], b[1], i8[2], b[1], b[1], none|f32[2]",
        "i8[2]:ro, b[1]:ro, i8[2]:ro, b[1]:ro, b[1], none|f32[2]",
    ),
    cache=True, nogil=True,
)
def _agree_sites(calls_a, und_a, calls_b, und_b, starts, scores):
    """Scan the fixed cuts and agreed heterozygotes in site order, once per sample."""
    calls = np.empty_like(calls_a)
    undetermined = np.empty(len(starts), dtype=np.bool_)
    previous_flip = -1
    for site in range(len(starts)):
        if starts[site]:
            previous_flip = -1
        a0, a1 = calls_a[site]
        b0, b1 = calls_b[site]
        gt_a = int(a0) + int(a1) if a0 >= 0 and a1 >= 0 else -1
        gt_b = int(b0) + int(b1) if b0 >= 0 and b1 >= 0 else -1
        agree = gt_a == gt_b
        calls[site, 0] = a0 if agree else -1
        calls[site, 1] = a1 if agree else -1
        het = agree and gt_a == 1
        phased = het and not und_a[site] and not und_b[site]
        undetermined[site] = het and not phased
        if phased:
            flip = int(a0 != b0)
            if previous_flip >= 0 and flip != previous_flip:
                starts[site] = True
            previous_flip = flip
        if scores is not None:
            if not agree or gt_a < 0:
                scores[0, site] = -1.0
            if not phased:
                scores[1, site] = -1.0
    starts[:1] = False
    return calls, undetermined


__all__ = [
    "agreed_bin_resets",
    "agreement",
    "align_unlinked_parent_segments",
    "edge_chains",
    "high_noncopy",
    "noncopy_support",
    "unanchored_frame_bins",
    "withhold_local_phase",
]
