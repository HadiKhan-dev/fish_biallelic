"""Founder-count decisions between two panels that differ by one founder row.

The criterion compares a larger panel X+ (K founders) with a smaller panel X- (K - 1) through per-sample
scores (founder refinement: each sample's robust max-path score F_s, refinement/objective.py; the assembly join:
its per-sample panel likelihood V_s) and the code of a founder (:class:`FounderCode`). S counts the informative
samples only, the samples whose score can depend on the panel (the join's batch samples; in founder refinement the
samples with evidence at one of the component's objective sites): a sample whose score is identically zero carries
no evidence for any count decision, so it neither enters the sum nor the bootstrap population. Every per-sample
vector passed here has length S. Let d_s = F_s(X+) - F_s(X-).

The rule is the two-part code (the MAP-path form of the marginal likelihood) that discovery and local selection
use for their founder counts (science/discovery/marginal.py, science/selection/path_model.py):

  score(X) = sum_s [F_s(X) + log P_start(K)] + log P(X | K) + log P(K).

* A founder is a path through the span's prepared rows (R_b rows at block b; their alleles are coded where the
  rows were discovered, so a founder pays only for choosing them): one row per block, uniformly, so a founder's
  path code is sum_b log R_b (:func:`founder_code`), paid once per span: the components of a level tile the contig,
  so a founder that survives every level pays its contig's path code once. The panel is an unordered set of K
  paths: log P(X | K) = log K! - K sum_b log R_b.
* K prior P(K) = 1 / (K (K + 1)), discovery's.
* P_start(K) = 1 / K^2: a sample's two chromosome copies start independently, each uniform over the K founders. The
  join and founder refinement charge this one start term, wherever their objectives put it. Only the start term is
  shared: the join's scores carry no stay terms and price a switch at the K of its blocks, refinement's carry both
  at the panel's K.
  Join scores start every sample free (no start cost), so ``t_K = 2 log(K / (K - 1))`` enters here
  (``FounderCode.at(K, include_start=True)``); founder refinement's ``map_normalisers`` already includes the
  per-sample ``-2 log K`` start prior in ``F_s``, so refinement passes ``include_start=False`` (``t_K = 0``).
  Switches are priced by the objectives' own switch cost.

So X+ beats X- iff sum_s (d_s - t_K) > C_K with t_K = 2 log(K / (K - 1)) (the start-prior ratio) and
C_K = sum_b log R_b - log(K (K - 1) / (K + 1)) (the path code, the set's log K and the K prior's ratio)
(:class:`CountCost`, margins in nats).

:func:`decide` is the pipeline's one count rule: the larger panel is kept (deletion rejected) or accepted
(addition) iff the test passes on the total per-sample gain d AND its sequence part q_s = F_s(X+) - F_s(X+^sigma)
must pay C_K by itself (sum_s q_s > C_K; X+^sigma has K founders, so no start term), where the shadow X+^sigma
replaces the decided founder's private sequence by the nearest rows of the panel it is compared with
(:mod:`.geometry`): a founder owns sequence, and switch savings alone (which a recombinant of the other founders
would give) never justify one. The rule is the same for deletions and additions. One route is outside it: a
duplicate-seed refit of the join re-links the incumbent's own rows, so a path it adds is tested on the total gain
against the incumbent and not on sequence (docs/methods/assembly.md#aj23). A founder carried by few samples is
kept when their evidence pays its code: in a cross, a founder segment transmitted to few offspring is real, so no
sample-count requirement is imposed. The leave-one-sample-out margins (the sample of largest difference removed, with
its start term) are reported as diagnostics.

Ambiguity: assign each informative sample a weight from S times a shared Dirichlet(1,...,1)
vector. Use the central interval of min(m_d, m_q) with a lower endpoint that also protects
against missing all carriers under ordinary resampling. A band spanning zero flags ambiguity.
The same weights apply to both margins. This does not override the point decision.

Count cycles (:func:`pre_cycle_count`): when a search deletes a row that one of its own additions created, the
deletion stands (births then stop). A cycle whose closing deletion is ambiguous and that began with a decided
deletion is undecided: the data could not tell the two counts apart, and the call is flagged.

The bound test (:func:`deletion_bound_excludes`) lets founder refinement skip a round whose decision AND
non-ambiguity optimistic scores already prove for every candidate, so a skipped round's ``ambiguous = False`` is a
proven statement, not a default.

Owns: the founder code, the count tests, bootstrap bands, cycle origin and safe count bounds.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj30.
Invariant: score pairs are exchangeable. The diagnostic key never affects uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core.random import bootstrap_seed

from .interval import _chernoff_bound, _retained_samples, chernoff_polytope_lower_bound, count_band
from .parameters import TOP_SAMPLES, CountRuleParameters

CRITERION = "path_code+sequence"


@dataclass(frozen=True)
class CountCost:
    """The code terms of one count decision between K and K - 1 founders (nats).

    founders: K; threshold: C_K = path code - log(K (K - 1) / (K + 1)); start: t_K = 2 log(K / (K - 1)),
    charged once per informative sample on the total gain (the start-prior ratio).
    """

    founders: int
    threshold: float
    start: float


@dataclass(frozen=True)
class FounderCode:
    """A span's founder path code: path = sum_b log R_b over its prepared blocks (nats)."""

    path: float

    def at(self, founders: int, *, include_start: bool = True) -> CountCost:
        """The code terms of a decision between ``founders`` (K >= 2) and K - 1 founders.

        ``include_start``: include t_K = 2 log(K / (K - 1)) for an objective whose samples start free (the join).
        Founder refinement's per-sample scores F_s already include map_normalisers' -2 log K start prior, so
        refinement passes include_start=False (t_K = 0.0) to avoid double-charging the start prior."""
        k = int(founders)
        if k < 2:
            raise ValueError("a count decision compares K >= 2 founders with K - 1")
        start = 2.0 * math.log(k / (k - 1.0)) if include_start else 0.0
        return CountCost(k, float(self.path) - math.log(k * (k - 1) / (k + 1.0)), start)


def founder_code(row_counts) -> FounderCode:
    """The path code of a span whose prepared blocks hold ``row_counts`` rows: sum_b log R_b (a block with at most
    one row offers no choice and codes nothing)."""
    counts = np.maximum(np.asarray(row_counts, dtype=np.float64), 1.0)
    return FounderCode(float(np.log(counts).sum()))


@dataclass(frozen=True)
class MarginTest:
    """One part of the count test on a per-sample difference vector (d, with the start terms, or q).

    sum: sum of the differences (nats); margin: sum - S t - C (nats; t = 0 for q); loso_margin: the same with the
    largest difference removed ((S - 1) t; diagnostic); loso_sample: that sample; passes: margin > 0;
    positive_samples: samples with a positive difference; top_samples / top_differences / top_shares: the
    TOP_SAMPLES largest differences, their samples and their shares of the positive mass (diagnostic).
    """

    sum: float = record_field("state", axes=(), units="nats", dtype="float64")
    margin: float = record_field("state", axes=(), units="nats", dtype="float64")
    loso_margin: float = record_field("state", axes=(), units="nats", dtype="float64")
    loso_sample: int = record_field("state", axes=(), units="1", dtype="int64")
    passes: bool = record_field("state", axes=(), units="1", dtype="bool")
    positive_samples: int = record_field("state", axes=(), units="1", dtype="int64")
    top_samples: tuple[int, ...] = record_field("diagnostic", axes=(), units="1", dtype="tuple[int, ...]")
    top_differences: tuple[float, ...] = record_field("diagnostic", axes=(), units="nats", dtype="tuple[float, ...]")
    top_shares: tuple[float, ...] = record_field("diagnostic", axes=(), units="1", dtype="tuple[float, ...]")


@dataclass(frozen=True)
class CountDecision:
    """Outcome of :func:`decide`.

    accept_larger: keep the larger panel (deletion rejected / addition accepted); this is the point decision
        (both tests pass).
    margin: min(m_d, m_q) in nats (> 0 favours the larger panel).
    band: joint uncertainty interval of that margin; ambiguous: band[0] < 0 < band[1].
    total, sequence: the tests on d and on q.
    samples, cost, seed: S, the decision's code terms and the diagnostic seed.
    """

    kind: str = record_field("state", axes=(), units="1", dtype="str")
    accept_larger: bool = record_field("state", axes=(), units="1", dtype="bool")
    margin: float = record_field("state", axes=(), units="nats", dtype="float64")
    band: tuple[float, float] = record_field("state", axes=("2",), units="nats", dtype="float64")
    ambiguous: bool = record_field("state", axes=(), units="1", dtype="bool")
    total: MarginTest = record_field("state", axes=(), units="1", dtype="MarginTest")
    sequence: MarginTest = record_field("state", axes=(), units="1", dtype="MarginTest")
    samples: int = record_field("state", axes=(), units="1", dtype="int64")
    cost: CountCost = record_field("state", axes=(), units="nats", dtype="CountCost")
    seed: int = record_field("state", axes=(), units="1", dtype="int64")

    def record(self) -> dict:
        """Plain-JSON record of the decision (search records and reports)."""
        return dict(
            criterion=CRITERION,
            kind=self.kind,
            samples=self.samples,
            founders=self.cost.founders,
            threshold=self.cost.threshold,
            start=self.cost.start,
            margin=self.margin,
            accept_larger=self.accept_larger,
            band=list(self.band),
            ambiguous=self.ambiguous,
            seed=self.seed,
            total=asdict(self.total),
            sequence=asdict(self.sequence),
        )


def margin(differences, cost: CountCost, start: bool) -> float:
    """sum_s d_s - S t_K - C_K (``start``: the total gain) or sum_s q_s - C_K (the sequence part), nats."""
    differences = np.asarray(differences, np.float64)
    charge = cost.start * len(differences) if start else 0.0
    return float(np.sum(differences)) - charge - cost.threshold


def passes(differences, cost: CountCost, start: bool) -> bool:
    """margin > 0 (strict: equality is not support)."""
    return margin(differences, cost, start) > 0.0


def _test(differences, cost: CountCost, start: bool) -> MarginTest:
    differences = np.asarray(differences, np.float64)
    value = margin(differences, cost, start)
    if differences.size == 0:
        return MarginTest(
            sum=0.0,
            margin=value,
            loso_margin=value,
            loso_sample=-1,
            passes=bool(value > 0.0),
            positive_samples=0,
            top_samples=(),
            top_differences=(),
            top_shares=(),
        )
    top = int(np.argmax(differences))
    positive = np.maximum(differences, 0.0)
    positive_total = float(positive.sum())
    order = np.argsort(-differences, kind="stable")[:TOP_SAMPLES]
    loso = margin(np.delete(differences, top), cost, start)
    return MarginTest(
        sum=float(differences.sum()),
        margin=value,
        loso_margin=loso,
        loso_sample=top,
        passes=bool(value > 0.0),
        positive_samples=int(np.count_nonzero(differences > 0.0)),
        top_samples=tuple(int(i) for i in order),
        top_differences=tuple(float(differences[i]) for i in order),
        top_shares=tuple(float(positive[i] / positive_total) if positive_total > 0.0 else 0.0 for i in order),
    )


def decide(
    per_sample_larger,
    per_sample_smaller,
    per_sample_shadow,
    cost: CountCost,
    *,
    kind: str,
    config: CountRuleParameters,
    seed_key,
) -> CountDecision:
    """The pipeline's count decision: the code test on the total gain (with the start terms) AND on its
    sequence part.

    ``per_sample_shadow`` scores the larger panel with the decided path's cells that the smaller panel lacks
    replaced by the smaller panel's nearest rows; q = larger - shadow is the sequence part of the per-sample gain
    (zero for a path whose every cell another path uses). The larger panel is kept iff both tests pass (margin > 0
    for d and for q); the band is that of min(m_d, m_q). ``kind`` is
    "deletion" (larger = incumbent) or "addition" (smaller = incumbent). Scores are float64 vectors of equal length
    S over the informative samples; ``cost`` is the decision's :class:`CountCost` (K = the larger panel's size).
    """
    larger = np.asarray(per_sample_larger, np.float64)
    smaller = np.asarray(per_sample_smaller, np.float64)
    shadow = np.asarray(per_sample_shadow, np.float64)
    total = _test(larger - smaller, cost, True)
    sequence = _test(larger - shadow, cost, False)
    seed = bootstrap_seed(seed_key)
    band = count_band(
        larger - smaller, larger - shadow, start=cost.start, threshold=cost.threshold, level=config.bootstrap_level
    )
    return CountDecision(
        kind=kind,
        accept_larger=bool(total.passes and sequence.passes),
        margin=float(min(total.margin, sequence.margin)),
        band=band,
        ambiguous=bool(band[0] < 0.0 < band[1]),
        total=total,
        sequence=sequence,
        samples=len(larger),
        cost=cost,
        seed=seed,
    )


class ShadowDecisionFamily:
    """Reuse one count comparison's total test across shadows.

    Construct only for a multi-shadow family sharing larger/smaller scores, cost,
    kind, configuration and seed. The caller still scores every represented shadow
    before calling ``decide``. Identical float64 score vectors reuse the immutable
    CountDecision; no approximation, alternative pruning or cross-family cache is
    involved. Drop this object after the family so its cached score
    keys are released. ``decide`` above remains the ordinary/reference path.
    """

    def __init__(
        self,
        per_sample_larger,
        per_sample_smaller,
        cost: CountCost,
        *,
        kind: str,
        config: CountRuleParameters,
        seed_key,
    ):
        self.larger = np.asarray(per_sample_larger, np.float64)
        self._total_diff = self.larger - np.asarray(per_sample_smaller, np.float64)
        self.samples = len(self.larger)
        self.cost = cost
        self.kind = kind
        self.seed = bootstrap_seed(seed_key)
        self.level = float(config.bootstrap_level)
        self.total = _test(self._total_diff, cost, True)
        self._decisions: dict[bytes, CountDecision] = {}

    def decide(self, per_sample_shadow) -> CountDecision:
        shadow = np.asarray(per_sample_shadow, np.float64)
        key = shadow.tobytes()
        found = self._decisions.get(key)
        if found is not None:
            return found
        differences = self.larger - shadow
        sequence = _test(differences, self.cost, False)
        band = count_band(
            self._total_diff, differences, start=self.cost.start, threshold=self.cost.threshold, level=self.level
        )
        decision = CountDecision(
            kind=self.kind,
            accept_larger=bool(self.total.passes and sequence.passes),
            margin=float(min(self.total.margin, sequence.margin)),
            band=band,
            ambiguous=bool(band[0] < 0.0 < band[1]),
            total=self.total,
            sequence=sequence,
            samples=self.samples,
            cost=self.cost,
            seed=self.seed,
        )
        self._decisions[key] = decision
        return decision


def pre_cycle_count(history, larger: int, structural=frozenset()) -> int:
    """The founder count a count cycle started from (the join and founder refinement).

    ``history`` lists one search's founder count at its start and after every accepted count
    change, ending with the current count ``larger``; ``structural`` holds the indices j of the
    changes history[j - 1] -> history[j] that deleted a row without sequence of its own (always
    deleted: not a count decision). A deletion from ``larger`` of a row that an addition of the
    same search created closes a count cycle: rows were added and deleted again, each call made
    against a different panel, so the rule does not separate ``larger`` from ``larger - 1``
    there. The cycle began where the count last stood without falling below ``larger - 1``
    afterwards. If the count there is ``larger`` or more and then first fell to ``larger - 1`` by
    a count decision, the cycle began by deleting: that count is returned, and the callers flag
    the cycle as undecided when the closing deletion is ambiguous (its band contains zero).
    Otherwise (it began by adding, or the first fall removed a row without sequence, which never
    counted) ``larger - 1`` is returned. The deletion stands either way.
    """
    index = len(history) - 1
    while index > 0 and history[index - 1] >= larger - 1:
        index -= 1
    origin = int(history[index])
    if origin >= larger:
        for step in range(index + 1, len(history)):
            if history[step - 1] >= larger and history[step] == larger - 1:
                if step in structural:
                    return larger - 1
                break
    return origin


def _block_chunks(option_starts, options, width):
    """Consecutive block ranges [b0, b1) whose options times width stay near _CHUNK_ENTRIES (at least one block)."""
    blocks = len(option_starts)
    bounds = np.append(option_starts, options)
    b0 = 0
    while b0 < blocks:
        b1 = b0 + 1
        while b1 < blocks and (bounds[b1 + 1] - bounds[b0]) * width <= _CHUNK_ENTRIES:
            b1 += 1
        yield b0, b1, int(bounds[b0]), int(bounds[b1])
        b0 = b1


_CHUNK_ENTRIES = 1 << 21


def _shared_option_bound(low, sigma, starts, sample_indices, *, offset, level):
    """Lower endpoint in nats using the same missing row for all samples of a block.

    Write the optimistic sample margins as low + sum_b loss[b,o_b], with
    loss the nonnegative drop from each sample's best block score. For
    *any* subset of j samples its sum is at least the j smallest entries
    of low plus, per block, the minimum over options of that option's j
    smallest losses. The minimising samples need not agree across blocks.

    Let R[j] be these bounds and z their successive differences. Even if z
    is unsorted, its j smallest entries sum to at most R[j]. Thus every
    feasible vector weakly supermajorizes z. Increasing concave functions
    (in particular the log factors in the exponential Chernoff bound)
    sum to at least their value on z. R[k]/k also lower-bounds the k-th
    order statistic used by the ordinary resampling omission guard.

    One sort per option, O(N log N) for N samples. Only one chunk of
    losses is live. Different options may win at different ranks.
    """
    n = len(low)
    prefix = np.cumsum(np.sort(low))
    for b0, b1, o0, o1 in _block_chunks(starts, len(sigma), n):
        rel = starts[b0:b1] - o0
        slab = sigma[o0:o1] if sample_indices is None else sigma[o0:o1][:, sample_indices]
        maxima = np.maximum.reduceat(slab, rel, axis=0)
        loss = np.repeat(maxima, np.diff(np.append(rel, len(slab))), axis=0)
        loss -= slab
        loss.sort(axis=1)
        np.cumsum(loss, axis=1, out=loss)
        prefix += np.minimum.reduceat(loss, rel, axis=0).sum(axis=0)
        del slab, loss, maxima
    k = _retained_samples(n, level)
    omission = n * prefix[k - 1] / k - offset
    if omission <= 0.0 or not np.all(np.isfinite(prefix)):
        return -math.inf
    z = np.diff(prefix, prepend=0.0)
    # Half the joint lower tail for each marginal. The ordinary
    # resampling guard above uses the original joint interval level.
    log_tail = math.log(0.25 * (1.0 - level)) - 1e-10
    quantile = n * _chernoff_bound(z, z, float(prefix[-1]), log_tail) - offset
    return min(omission, quantile)


def _loss_chunks(sigma, starts, columns, n):
    """Bound the simultaneous loss and log-factor slabs. One full block must fit."""
    # Allow for sort, clipping and update arrays live across chunk boundaries.
    for b0, b1, o0, o1 in _block_chunks(starts, len(sigma), 16 * n):
        rel = starts[b0:b1] - o0
        slab = sigma[o0:o1] if columns is None else sigma[o0:o1][:, columns]
        width = np.diff(np.append(rel, len(slab)))
        loss = np.repeat(np.maximum.reduceat(slab, rel, axis=0), width, axis=0)
        loss -= slab
        total = loss.sum(axis=1)
        forced = np.minimum.reduceat(total, rel)
        active = forced > 0.0
        if not np.any(active):
            continue
        use = np.repeat(active, width)
        sizes = width[active]
        active_loss = loss[use]
        del loss, slab
        yield active_loss, sizes, np.cumsum(sizes) - sizes, total[use], forced[active]


def _coherent_omission(low, sigma, starts, columns, offset, k):
    """Lower bound for the k-th order statistic when the *same* samples are removed at every block.

    In block b each option loses at least M_b in aggregate. Clip each
    option to its most uniform subvector with sum M_b, using the maximum
    over j of (M_b - sum of n-j smallest values)/j as the common cap.
    The loss in the omitted samples is at most the sum of their individual
    maxima *after* clipping. Accumulate these maxima before removing n-k.
    """
    n = len(low)
    upper = low.copy()
    whole = float(low.sum())
    mass = 0.0
    for loss, sizes, rel, _, forced in _loss_chunks(sigma, starts, columns, n):
        ordered = np.sort(loss, axis=1)
        before = np.cumsum(ordered, axis=1) - ordered
        needed = np.repeat(forced, sizes)[:, None] - before
        cap = np.max(needed / np.arange(n, 0, -1), axis=1)
        clipped = np.minimum(loss, cap[:, None])
        # Use the mass actually achieved, allowing for rounding of the cap.
        mass += float(np.minimum.reduceat(clipped.sum(axis=1), rel).sum())
        upper += np.maximum.reduceat(clipped, rel, axis=0).sum(axis=0)
    retained = whole + mass - float(np.partition(upper, k - 1)[k:].sum())
    # Round outwards for the difference of potentially large, near-equal sums.
    size = float(np.abs(low).sum() + mass + np.abs(upper).sum())
    allowance = 8 * (n + len(starts) + 1) * np.finfo(float).eps * size
    return n * (retained - allowance) / k - offset, mass


def _allocation(loss, sizes, rel, total, forced):
    # Start by giving a block more of a sample's log term where even
    # an inexpensive omission can make that sample carry a large loss.
    relative = np.repeat(forced, sizes) / total
    start = np.maximum.reduceat(loss * relative[:, None], rel, axis=0)
    return start + np.finfo(float).eps * forced[:, None]


def _common_sample_bound(low, sigma, starts, columns, *, offset, level):
    """Chernoff bound with common sample identities and common block options.

    For each sample divide unit mass across blocks, independently of the
    chosen omissions. Jensen gives log(1 + sum x_b) >= sum p_b log(1 + x_b/p_b).
    Now take the least sum over samples for each block, choosing one option
    for all samples. Every allocation proves a bound. The updates improve
    power only, and exhaustion falls back to the full count comparison.
    """
    n = len(low)
    k = _retained_samples(n, level)
    omission, mass = _coherent_omission(low, sigma, starts, columns, offset, k)
    if not (omission > 0.0 and mass > 0.0):
        return -math.inf
    a = low - offset / n
    # Scale the tilt by the larger of mean forced loss and maximum deficit.
    # Leave at least 3/4 of every logarithm's positive argument at zero loss.
    tilt = 0.25 / max(mass / n, -float(a.min()))
    origin = 1.0 + tilt * a
    common = float(np.log(origin).sum()) + math.log(0.25 * (1.0 - level)) - 1e-10
    first = np.zeros(n)
    for part in _loss_chunks(sigma, starts, columns, n):
        first += _allocation(*part).sum(axis=0)
    if not (np.all(first > 0.0) and np.all(np.isfinite(first))):
        return -math.inf
    # Jensen permits unused mass (an extra zero-loss term). Round each
    # normaliser upwards so chunked summation cannot give a sample more
    # than unit mass. The score comparison also has its own outward tolerance.
    padding = 1.0 + 8 * (len(starts) + 8) * np.finfo(float).eps
    first *= padding
    # Store just the sample normalisers. Rebuild block allocations per chunk.
    scales = []
    # A short series of trial allocations. Neither the iteration count
    # nor the tilt, damping or relative weights enter a count decision.
    # Reaching the end without a proof leaves all candidates eligible.
    for attempt in range(5):
        scale = np.zeros(n)
        margin = common
        for part in _loss_chunks(sigma, starts, columns, n):
            loss, sizes, rel, _, _ = part
            p = _allocation(*part) / first
            for j in range(attempt + 1):
                weights_by_option = np.repeat(p, sizes, axis=0)
                ratio = loss * (tilt / origin) / weights_by_option
                logs = np.log1p(ratio)
                terms = np.add.reduce(logs * weights_by_option, axis=1)
                least = np.minimum.reduceat(terms, rel)
                # Weight options near the least supported one, then take a
                # damped multiplicative step on the perspective derivative.
                relative = terms / np.repeat(np.maximum(least, np.finfo(float).tiny), sizes)
                weights = np.exp(-4.0 * np.maximum(0.0, relative - 1.0))
                weights /= np.repeat(np.add.reduceat(weights, rel), sizes)
                slope = logs - ratio / (1.0 + ratio)
                grad = np.add.reduceat(slope * weights[:, None], rel, axis=0)
                update = p * np.sqrt(np.maximum(grad, np.finfo(float).eps))
                if j < attempt:
                    p = 0.5 * (p + update / scales[j])
            scale += update.sum(axis=0)
            margin += float(least.sum())
        if not (math.isfinite(margin) and np.all(scale > 0.0)):
            return -math.inf
        if margin > 0.0:
            # Subtracting x/n from each sample can reduce the log sum by
            # at most -n log(1 - tilt*x/(n*min(origin))). Invert for x.
            value = n * float(origin.min()) * (-math.expm1(-margin / n)) / tilt
            return min(omission, value)
        scales.append(scale * padding)
    return -math.inf


def deletion_bound_excludes(
    per_sample_score, option_scores, option_starts, normalisers, cost: CountCost,
    *, tolerance, config: CountRuleParameters, seed_key, sample_indices=None
):
    """Whether optimistic K-1 scores prove that every deletion keeps the larger panel and that the
    call is not ambiguous. Returns (excluded, band_bound).

    Optimistic scores (founder refinement's count.option_scores). P_{K-1} is the set of panels with
    at most K-1 distinct prepared rows per block. Every Y in P_{K-1} fixes at every block b an
    option o_b(Y): a row Y lacks at a block with K rows, otherwise the block's only option, which
    is all its rows. The option is the same for every sample, and F_s(Y) <= sum_b sigma_s(b, o_b(Y)) + n_s
    for every sample s (count.option_scores' relaxation: each block is scored as a free panel of the
    option's rows, with every sample's chain started afresh). ``option_scores`` holds sigma for the
    informative samples, one row per option; block b owns rows option_starts[b] up to
    option_starts[b+1] (or the end); ``normalisers`` holds n_s. For any weights w >= 0:

        sum_s w_s F_s(Y) <= U(w) = sum_b max_o sum_s w_s sigma_s(b, o) + sum_s w_s n_s   for every Y.

    Every margin below needs only a weighted sum of d_s = F_s(X_K) - F_s(Y).

    Point decision. The test keeps a founder only if m = sum_s d_s - S t - C > 0 (``cost``: t = cost.start,
    C = cost.threshold), and m >= sum_s F_s(X_K) - U(1) - S t - C.

    The same proof covers the sequence part in founder refinement, whose q is an exact shadow
    difference. The shadow of a deletion of f uses at every block only rows that X_K minus f uses,
    so it is in P_{K-1}, with duplicated founders adding no emission. So the bounds on sum d also bound
    sum q for every candidate, and the sequence margins (no start terms) are at least the total ones.
    A founder without a private cell has q = 0 = F_s(X_K) - F_s(X_K), and
    X_K is then itself in P_{K-1}, so the margins cannot pass and no round is skipped.

    For any deletion and its shadow, the two optimistic vectors may represent different options.
    Bound each lower tail at half the target tail mass. A union bound then establishes a lower
    bound on the quantile of their minimum for arbitrary dependence. The optimistic vectors
    share the same coordinate bounds and whole-sample constraint. Keep option scratch bounded
    by reducing consecutive blocks together.
    """
    del seed_key
    score = np.asarray(per_sample_score, np.float64)
    sigma = np.asarray(option_scores, np.float64)
    starts = np.asarray(option_starts, np.int64)
    norm = np.asarray(normalisers, np.float64)
    samples = len(score)
    if samples == 0:
        return False, None
    if not (np.all(np.isfinite(score)) and np.all(np.isfinite(norm))):
        return False, None
    base_cols = None if sample_indices is None else np.asarray(sample_indices, np.int64)
    if base_cols is not None and len(base_cols) == sigma.shape[1] and np.array_equal(base_cols, np.arange(sigma.shape[1], dtype=np.int64)):
        base_cols = None
    # Accumulate point upper bound U(1) - sum(norm) and per-sample surrogate envelope [min_o, max_o]
    # in bounded _CHUNK_ENTRIES block chunks (O(1) peak scratch, zero RNG/lexsort/sample-key ties; D06-25).
    sum_opt = 0.0
    sum_max = np.zeros(samples, np.float64)
    sum_min = np.zeros(samples, np.float64)
    width = max(1, samples)
    for b0, b1, o0, o1 in _block_chunks(starts, len(sigma), width):
        slab = sigma[o0:o1] if base_cols is None else sigma[o0:o1][:, base_cols]
        rel = starts[b0:b1] - o0
        row_sums = slab.sum(axis=1)
        sum_opt += float(np.maximum.reduceat(row_sums, rel).sum())
        sum_max += np.maximum.reduceat(slab, rel, axis=0).sum(axis=0)
        sum_min += np.minimum.reduceat(slab, rel, axis=0).sum(axis=0)
    if not (math.isfinite(sum_opt) and np.all(np.isfinite(sum_max)) and np.all(np.isfinite(sum_min))):
        return False, None
    whole = float(score.sum()) - (sum_opt + float(norm.sum()))
    offset = samples * cost.start + cost.threshold
    if not whole - offset > tolerance:
        return False, None
    # For every Y in P_{K-1}, d_s(Y) >= u_s(Y) := score_s - norm_s - sum_b sigma_s(b, o_b(Y)),
    # with u(Y) in P = {low <= u <= high, sum u >= whole}. Because the exact Dirichlet quantile is
    # monotone in each coordinate, one envelope and the larger offset suffice for both tails.
    low = score - norm - sum_max
    high = score - norm - sum_min
    band_bound = chernoff_polytope_lower_bound(
        low,
        high,
        whole,
        offset=offset,
        level=0.5 * (1.0 + float(config.bootstrap_level)),
        tolerance=float(tolerance),
    )
    if band_bound is None or band_bound <= tolerance:
        # The independent coordinate envelope may give each sample a
        # different omission. Try a shared-option proof before refitting.
        ranked = _shared_option_bound(
            low, sigma, starts, base_cols, offset=offset, level=float(config.bootstrap_level),
        )
        if ranked <= 0.0:
            # If the worst samples differ across blocks, the rank proof
            # can still be too loose. Keep their identities in the log sum.
            ranked = _common_sample_bound(
                low, sigma, starts, base_cols, offset=offset, level=float(config.bootstrap_level),
            )
        if math.isfinite(ranked) and (band_bound is None or ranked > band_bound):
            band_bound = ranked
    if band_bound is None:
        return False, None
    return bool(band_bound > tolerance), float(band_bound)


__all__ = [
    "CRITERION",
    "CountCost",
    "FounderCode",
    "founder_code",
    "MarginTest",
    "CountDecision",
    "margin",
    "passes",
    "decide",
    "ShadowDecisionFamily",
    "pre_cycle_count",
    "deletion_bound_excludes",
]
