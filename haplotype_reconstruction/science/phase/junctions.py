"""Read-supported junction pinning of the final two phase solves (FP10)."""

from dataclasses import dataclass
import math

import numpy as np

from ...contracts.roles import record_field
from .parameters import (
    IMPOSSIBLE_LOG_WEIGHT,
    JUNCTION_COBROKEN_MIN_SAMPLES,
    JUNCTION_LINKED_LOG_P,
    JUNCTION_LINKED_MIN_MEIOSES,
    MEIOSIS_RESET_TOLERANCE,
    MEIOSIS_SWITCH_MINIMUM,
    PhaseParameters,
)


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

    free_pair: dict[tuple[int, int, int], set[int]] = {}
    linked_pair_samples: dict[tuple[int, int, int], set[int]] = {}
    linked_pair_tracks: dict[tuple[int, int, int], int] = {}
    all_label: dict[int, dict[int, set[int]]] = {}
    edge_linked_tracks: dict[int, int] = {}

    for n in range(N):
        for k in range(2):
            x = X[n, k]
            p = int(par[n, k])
            for j0 in np.flatnonzero(x[1:] != x[:-1]):
                j = int(j0) + 1
                a, b = int(x[j - 1]), int(x[j])
                lo, hi = (a, b) if a < b else (b, a)
                key = (j, lo, hi)
                if p >= 0 and V[n, k, j] < 2 and V[n, k, j - 1] < 2:
                    if V[n, k, j] == V[n, k, j - 1] or theta_m[j - 1] >= reset_hi:
                        continue
                    linked_pair_samples.setdefault(key, set()).add(n)
                    linked_pair_tracks[key] = linked_pair_tracks.get(key, 0) + 1
                    edge_linked_tracks[j] = edge_linked_tracks.get(j, 0) + 1
                else:
                    free_pair.setdefault(key, set()).add(n)
                    if theta_m[j - 1] >= reset_hi:
                        continue
                labels = all_label.setdefault(j, {})
                labels.setdefault(lo, set()).add(n)
                labels.setdefault(hi, set()).add(n)

    scores: dict[tuple[int, int, int], float] = {}

    def _combine(key: tuple[int, int, int], w: float, count: int) -> None:
        if w <= 0.0:
            return
        scores[key] = max(scores.get(key, 0.0), w)
        if counts is not None and w >= 0.5:
            counts[key] = max(counts.get(key, 0), count)

    for key, samples in free_pair.items():
        if len(samples) >= min_samples:
            _combine(key, 1.0, len(samples))

    linked_active = [
        key for key, tracks in linked_pair_tracks.items()
        if tracks >= JUNCTION_LINKED_MIN_MEIOSES
        and len(linked_pair_samples[key]) >= linked_min
    ]
    cobroken = []
    for j, k_edge in edge_linked_tracks.items():
        if k_edge < JUNCTION_LINKED_MIN_MEIOSES:
            continue
        hot = sorted(label for label, s in all_label.get(j, {}).items() if len(s) >= JUNCTION_COBROKEN_MIN_SAMPLES)
        if len(hot) >= 2:
            cobroken.append((j, k_edge, hot))

    if linked_active or cobroken:
        slots = [(n, k, int(par[n, k])) for n in range(N) for k in range(2) if par[n, k] >= 0]
        linked_by_edge: dict[int, list[tuple[int, int]]] = {}
        for j, a, b in linked_active:
            linked_by_edge.setdefault(j, []).append((a, b))
        for j, pairs in linked_by_edge.items():
            w_e = _edge_weight(float(theta_m[j - 1]))
            if w_e <= 0.0:
                continue
            elig: dict[tuple[int, int], int] = dict.fromkeys(pairs, 0)
            for n, k, p in slots:
                if V[n, k, j - 1] < 2 and V[n, k, j] < 2:
                    p0_l, p1_l = int(X[p, 0, j - 1]), int(X[p, 1, j - 1])
                    p0_r, p1_r = int(X[p, 0, j]), int(X[p, 1, j])
                    cross01 = (p0_l, p1_r) if p0_l < p1_r else (p1_r, p0_l)
                    cross10 = (p1_l, p0_r) if p1_l < p0_r else (p0_r, p1_l)
                    if cross01 in elig:
                        elig[cross01] += 1
                    if cross10 != cross01 and cross10 in elig:
                        elig[cross10] += 1
            theta_j = float(theta_m[j - 1])
            for a, b in pairs:
                key = (j, a, b)
                logp = _binom_upper_tail_logp(linked_pair_tracks[key], elig[(a, b)], theta_j)
                total = len(linked_pair_samples[key] | free_pair.get(key, set()))
                _combine(key, w_e * _logp_weight(logp), total)
        for j, k_edge, hot in cobroken:
            w_e = _edge_weight(float(theta_m[j - 1]))
            if w_e <= 0.0:
                continue
            n_het = 0
            for n, k, p in slots:
                if V[n, k, j - 1] < 2 and V[n, k, j] < 2:
                    if X[p, 0, j - 1] != X[p, 1, j] or X[p, 1, j - 1] != X[p, 0, j]:
                        n_het += 1
            logp = _binom_upper_tail_logp(k_edge, n_het, float(theta_m[j - 1]))
            w_cb = w_e * _logp_weight(logp)
            if w_cb > 0.0:
                for i, a in enumerate(hot):
                    for b in hot[i + 1:]:
                        labels = all_label[j]
                        _combine((j, a, b), w_cb, min(len(labels[a]), len(labels[b])))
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
    llr_cache: dict[tuple[int, int, int, int], float] = {}
    for j in sorted(by_edge):
        pairs = by_edge[j]
        llr_cache.clear()
        for n in range(model.N):
            l0, l1 = int(X[n, 0, j - 1]), int(X[n, 1, j - 1])
            left_pair = (l0, l1) if l0 <= l1 else (l1, l0)
            p_cand = pairs.get(left_pair)
            if p_cand is None:
                continue
            r0, r1 = int(X[n, 0, j]), int(X[n, 1, j])
            right_pair = (r0, r1) if r0 <= r1 else (r1, r0)
            if right_pair != left_pair:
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
    weights = {(j, a, b): 1.0 if scores is None else scores[j, a, b] for _, j, a, b in candidates}
    out: dict[int, list[int]] = {}
    for (sample, edge), support in withheld_join_scores(model, weights).items():
        if support > 0.5:
            out.setdefault(sample, []).append(edge)
    return out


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
    X, E, B = model.X, model.E, model.B
    cfg = model.config
    pin_morgans = float(cfg.junction_pin_morgans)
    max_bp = float(cfg.junction_pin_max_bp)
    max_bins = int(cfg.junction_pin_max_bins)
    min_sites = int(cfg.junction_pin_min_sites)
    max_morgans_sparse = float(cfg.junction_pin_max_morgans_sparse)
    sparse_max_bins = max(max_bins, min_sites)
    dm = np.asarray(model.bin_distance_morgans, dtype=np.float64)
    centers = np.asarray(model.bin_centers, dtype=np.float64)
    site_counts = np.asarray(model.bin_site_counts, dtype=np.int64)
    min_llr = math.inf
    for start, limit, step in ((j - 1, -1, -1), (j, B, 1)):
        x, y = int(X[p, h, start]), int(X[p, 1 - h, start])
        if x == a:
            z = b
        elif x == b:
            z = a
        else:
            continue
        llr = 0.0
        dm_acc = 0.0
        dbp_acc = 0.0
        flank_sites = 0
        steps = 0
        w_bin = 1.0
        t = start
        while t != limit:
            if int(X[p, h, t]) != x or int(X[p, 1 - h, t]) != y:
                break
            if steps > 0:
                edge = t if step < 0 else t - 1
                dm_acc += float(dm[edge])
                dbp_acc += abs(float(centers[edge + 1]) - float(centers[edge]))
                w_morgan = (
                    _taper_upper(dm_acc, pin_morgans)
                    * _taper_upper(dbp_acc, max_bp)
                    * _taper_upper(float(steps), float(max_bins - 1))
                )
                sparse_bp_cap = max_bp * (1.0 + 9.0 * _smoothstep(dm_acc / max(pin_morgans, 1e-12)))
                if min_sites > 0:
                    w_sparse = (
                        _taper_upper(float(flank_sites), float(min_sites - 1))
                        * _taper_upper(dm_acc, max_morgans_sparse)
                        * _taper_upper(dbp_acc, sparse_bp_cap)
                        * _taper_upper(float(steps), float(sparse_max_bins - 1))
                    )
                else:
                    w_sparse = 0.0
                # A wider sparse cap after a hotspot cannot restore support
                # beyond an intervening gap with weak or zero continuity.
                w_bin = min(w_bin, 1.0 - (1.0 - w_morgan) * (1.0 - w_sparse))
                if w_bin <= 0.0:
                    break
            own = float(E[p, x, y, t])
            if own <= -1e29:
                own = IMPOSSIBLE_LOG_WEIGHT
            alt = float(E[p, z, :, t].max())
            if alt <= -1e29:
                alt = IMPOSSIBLE_LOG_WEIGHT
            if own != alt:
                llr += w_bin * (own - alt)
            flank_sites += int(site_counts[t])
            steps += 1
            t += step
        if llr < min_llr:
            min_llr = llr
    return min_llr


def _flanks_pinned(model: JunctionInputs, p: int, h: int, j: int, a: int, b: int) -> bool:
    """Both flanks of edge j: p's pair (x, y), with x on homologue h at the flank's first bin, beats every pair
    that puts the swapped junction label z (b for a, a for b) on homologue h, whatever the partner (per bin, the
    best partner label), across the smoothly tapered Morgan + site-floor flank window, by at least
    ``junction_pin_nats``. The partner is free because a pair alternative can fit the same unphased reads (two rows
    exchanged together): holding it fixed would mistake that ambiguity for evidence. A flank where x is neither a nor
    b is unaffected and passes."""
    return bool(_flank_pin_llr(model, p, h, j, a, b) >= float(model.config.junction_pin_nats))
