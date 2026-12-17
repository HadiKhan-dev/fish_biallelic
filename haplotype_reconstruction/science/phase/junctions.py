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


def junction_candidates(model: JunctionInputs) -> list[tuple[int, int, int, int]]:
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
    X, V, par = model.X, model.V, model.par
    N, B = model.N, model.B
    if B < 2 or N == 0:
        return []
    min_samples = int(model.config.junction_min_samples)
    linked_min = max(JUNCTION_LINKED_MIN_MEIOSES, min_samples)
    theta_m = _edge_theta(model)
    reset_cut = 0.5 - MEIOSIS_RESET_TOLERANCE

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
                    if V[n, k, j] == V[n, k, j - 1] or theta_m[j - 1] >= reset_cut:
                        continue
                    linked_pair_samples.setdefault(key, set()).add(n)
                    linked_pair_tracks[key] = linked_pair_tracks.get(key, 0) + 1
                    edge_linked_tracks[j] = edge_linked_tracks.get(j, 0) + 1
                else:
                    free_pair.setdefault(key, set()).add(n)
                    if theta_m[j - 1] >= reset_cut:
                        continue
                labels = all_label.setdefault(j, {})
                labels.setdefault(lo, set()).add(n)
                labels.setdefault(hi, set()).add(n)

    nominated: dict[tuple[int, int, int], int] = {}
    for key, samples in free_pair.items():
        if len(samples) >= min_samples:
            nominated[key] = len(samples)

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
            elig: dict[tuple[int, int], int] = dict.fromkeys(pairs, 0)
            for n, k, p in slots:
                if V[n, k, j - 1] < 2 and V[n, k, j] < 2:
                    p0_l, p1_l = int(X[p, 0, j - 1]), int(X[p, 1, j - 1])
                    p0_r, p1_r = int(X[p, 0, j]), int(X[p, 1, j])
                    # Both possible source switches, independent of which (if either) was observed.
                    cross01 = (p0_l, p1_r) if p0_l < p1_r else (p1_r, p0_l)
                    cross10 = (p1_l, p0_r) if p1_l < p0_r else (p0_r, p1_l)
                    if cross01 in elig:
                        elig[cross01] += 1
                    if cross10 != cross01 and cross10 in elig:
                        elig[cross10] += 1
            theta_j = float(theta_m[j - 1])
            for a, b in pairs:
                key = (j, a, b)
                tracks = linked_pair_tracks[key]
                n_elig = elig[(a, b)]
                if _binom_upper_tail_logp(tracks, n_elig, theta_j) <= JUNCTION_LINKED_LOG_P:
                    total = len(linked_pair_samples[key] | free_pair.get(key, set()))
                    nominated[key] = max(nominated.get(key, 0), total)
        for j, k_edge, hot in cobroken:
            n_het = 0
            for n, k, p in slots:
                if V[n, k, j - 1] < 2 and V[n, k, j] < 2:
                    if X[p, 0, j - 1] != X[p, 1, j] or X[p, 1, j - 1] != X[p, 0, j]:
                        n_het += 1
            if _binom_upper_tail_logp(k_edge, n_het, float(theta_m[j - 1])) <= JUNCTION_LINKED_LOG_P:
                labels = all_label[j]
                for i, a in enumerate(hot):
                    for b in hot[i + 1:]:
                        score = min(len(labels[a]), len(labels[b]))
                        nominated[(j, a, b)] = max(nominated.get((j, a, b), 0), score)

    return sorted(((count, j, a, b) for (j, a, b), count in nominated.items()), reverse=True)


def withheld_joins(
    model: JunctionInputs, candidates: list[tuple[int, int, int, int]]
) -> dict[int, list[int]]:
    """{sample: sorted bins}: at each candidate junction (j, a, b), the samples whose two homologues carry a and b
    on both sides of edge j and whose relative phase across j is not pinned. Their phase across j depends on
    whether the two rows continue there, and a count of relatives is no evidence of that (a relative without
    reads on one flank pins nothing). A sample is pinned only when a linked homologue copies the same parental
    homologue on both sides of j and the parent's own reads pin that homologue's content against every pair
    alternative (``homologue_pinned``); the sample's own pair then fixes its other homologue. Children are not
    used: a child's copy rules out the alternative only through a meiosis switch at exactly edge j, whose odds
    depend on the interval (none at a protected reset) and on uncertainty the children share."""
    if not candidates or model.N == 0:
        return {}
    by_edge: dict[int, set[tuple[int, int]]] = {}
    for _, j, a, b in candidates:
        ai, bi = int(a), int(b)
        by_edge.setdefault(int(j), set()).add((ai, bi) if ai <= bi else (bi, ai))
    X, V, par = model.X, model.V, model.par
    out: dict[int, list[int]] = {}
    pin_cache: dict[tuple[int, int, int, int], bool] = {}
    for j in sorted(by_edge):
        pairs = by_edge[j]
        pin_cache.clear()
        for n in range(model.N):
            l0, l1 = int(X[n, 0, j - 1]), int(X[n, 1, j - 1])
            left_pair = (l0, l1) if l0 <= l1 else (l1, l0)
            if left_pair not in pairs:
                continue
            r0, r1 = int(X[n, 0, j]), int(X[n, 1, j])
            right_pair = (r0, r1) if r0 <= r1 else (r1, r0)
            if right_pair != left_pair:
                continue
            a, b = left_pair
            pinned = False
            for k in range(2):
                p, h = int(par[n, k]), int(V[n, k, j])
                if p >= 0 and h < 2 and int(V[n, k, j - 1]) == h:
                    ck = (p, h, a, b)
                    res = pin_cache.get(ck)
                    if res is None:
                        res = homologue_pinned(model, p, h, j, a, b)
                        pin_cache[ck] = res
                    if res:
                        pinned = True
                        break
            if not pinned:
                out.setdefault(n, []).append(j)
    return out


def homologue_pinned(model: JunctionInputs, p: int, h: int, j: int, a: int, b: int) -> bool:
    """Whether homologue h of sample p has known content across edge j from p's own emissions, against the
    exchange of labels a and b (``_flanks_pinned``: the other junction label on h, with any partner). A flank
    where it carries neither label is unaffected by the junction; a carrier of both labels is never pinned (its
    pair is symmetric under the exchange)."""
    X = model.X
    for t in (j - 1, j):
        if {int(X[p, h, t]), int(X[p, 1 - h, t])} == {a, b}:
            return False
    return _flanks_pinned(model, p, h, j, a, b)


def _flanks_pinned(model: JunctionInputs, p: int, h: int, j: int, a: int, b: int) -> bool:
    """Both flanks of edge j: p's pair (x, y), with x on homologue h at the flank's first bin, beats every pair
    that puts the swapped junction label z (b for a, a for b) on homologue h, whatever the partner (per bin, the
    best partner label), while p's labels stay put across the Morgan + site-floor flank window, by at least
    ``junction_pin_nats``. The walk always inspects the immediate edge bin and continues while either within the
    Morgan flank (<= ``junction_pin_morgans``, <= ``junction_pin_max_bp``, < ``junction_pin_max_bins``) or still
    below the sparse-map site floor (< ``junction_pin_min_sites``, <= ``junction_pin_max_morgans_sparse``, capped
    physically at ``junction_pin_max_bp`` in Delta M = 0 coldspots and ``10 * junction_pin_max_bp`` otherwise).
    Distance and physical span are accumulated outward from the edge for exact chromosome-mirror symmetry. The
    partner is free because a pair alternative can fit the same unphased reads (two rows exchanged together):
    holding it fixed would mistake that ambiguity for evidence. A flank where x is neither a nor b is unaffected
    and passes."""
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
        t = start
        while t != limit:
            if int(X[p, h, t]) != x or int(X[p, 1 - h, t]) != y:
                break
            if steps > 0:
                edge = t if step < 0 else t - 1
                dm_acc += float(dm[edge])
                dbp_acc += abs(float(centers[edge + 1]) - float(centers[edge]))
                within_morgan = (
                    dm_acc <= pin_morgans + 1e-12
                    and dbp_acc <= max_bp + 1e-9
                    and steps < max_bins
                )
                # Bound sparse site-floor walks physically in Delta M = 0 coldspots (<= max_bp) and near-coldspots
                # (<= 10 * max_bp) while preserving sparse positive-Morgan arrays up to max_morgans_sparse (25 cM).
                cold_capped = dm_acc <= 1e-12 and dbp_acc > max_bp + 1e-9
                need_sites = (
                    flank_sites < min_sites
                    and dm_acc <= max_morgans_sparse + 1e-12
                    and dbp_acc <= 10.0 * max_bp + 1e-9
                    and not cold_capped
                    and steps < sparse_max_bins
                )
                if not (within_morgan or need_sites):
                    break
            own = float(E[p, x, y, t])
            if own <= -1e29:
                own = IMPOSSIBLE_LOG_WEIGHT
            alt = float(E[p, z, :, t].max())
            if alt <= -1e29:
                alt = IMPOSSIBLE_LOG_WEIGHT
            if own != alt:
                llr += own - alt
            flank_sites += int(site_counts[t])
            steps += 1
            t += step
        if not (llr >= cfg.junction_pin_nats):
            return False
    return True
