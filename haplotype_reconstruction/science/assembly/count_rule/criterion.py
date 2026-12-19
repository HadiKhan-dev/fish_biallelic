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

Ambiguity: individuals are resampled with replacement (a deterministic stream derived from ``seed_key``) and
min(m_d, m_q) is recomputed; a call whose percentile interval contains zero in its interior is ambiguous (a decision
that rests on one or two samples is). The point decision stands.

Count cycles (:func:`pre_cycle_count`): when a search deletes a row that one of its own additions created, the
deletion stands (births then stop). A cycle whose closing deletion is ambiguous and that began with a decided
deletion is undecided: the data could not tell the two counts apart, and the call is flagged.

The bound test (:func:`deletion_bound_excludes`) lets founder refinement skip a round whose decision AND
non-ambiguity optimistic scores already prove for every candidate, so a skipped round's ``ambiguous = False`` is a
proven statement, not a default.

Owns: the founder code, the count tests, bootstrap bands, cycle origin and safe count bounds.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj30.
Invariant: bootstrap draws index samples in canonical ``(larger, total, sequence)`` order (sample-order invariant);
one keyed PCG64 draw matrix is shared within a decision.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core.random import bootstrap_seed, resampled_individuals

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
    band: bootstrap percentile interval of that margin; ambiguous: band[0] < 0 < band[1].
    total, sequence: the tests on d and on q.
    samples, cost, seed: S, the decision's code terms and the bootstrap seed.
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


_resampled_individuals = resampled_individuals


def _replicate_margins(differences, index, cost: CountCost, start: bool):
    """m of every bootstrap replicate (rows of ``index``: S resampled individuals each)."""
    draws = differences[index]
    charge = cost.start * index.shape[1] if start else 0.0
    return draws.sum(axis=1) - charge - cost.threshold


def _has_ties(values: np.ndarray) -> bool:
    """True when ``values`` contains any non-finite entry or duplicate value."""
    if len(values) <= 1:
        return False
    ordered = np.sort(values)
    return bool(not np.all(np.isfinite(ordered)) or np.any(ordered[1:] == ordered[:-1]))


def _resolve_sample_keys(sample_keys, length: int):
    """Evaluate an optional lazy/array per-sample canonical tie-breaker of length ``length``."""
    if sample_keys is None:
        return None
    keys = sample_keys() if callable(sample_keys) else sample_keys
    if keys is None:
        return None
    arr = np.asarray(keys)
    if len(arr) != length:
        raise ValueError(f"sample_keys length {len(arr)} does not match sample count {length}")
    return arr


def _joint_bootstrap(larger, total, sequence, cost, resamples, level, seed, sample_keys=None):
    """Percentile interval of min(m_total, m_sequence) over the same resampled individuals.

    Samples are canonically sorted by ``(larger, [sample_keys,] total, sequence)`` before draw
    indexing so the band and ``CountDecision.ambiguous`` are strictly sample-order invariant while
    keeping exact replicate-wise coupling with :func:`deletion_bound_excludes`. ``sample_keys``
    (optional array or lazy zero-arg callable) is only evaluated when ``larger`` has ties."""
    larger = np.asarray(larger, np.float64)
    total = np.asarray(total, np.float64)
    sequence = np.asarray(sequence, np.float64)
    keys = _resolve_sample_keys(sample_keys, len(larger)) if _has_ties(larger) else None
    if keys is None:
        order = np.lexsort((sequence, total, larger))
    else:
        order = np.lexsort((sequence, total, keys, larger))
    total_sorted = total[order]
    sequence_sorted = sequence[order]
    index = _resampled_individuals(seed, resamples, len(total_sorted))
    values = np.minimum(
        _replicate_margins(total_sorted, index, cost, True),
        _replicate_margins(sequence_sorted, index, cost, False),
    )
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return float(low), float(high)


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
    sample_keys=None,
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
    band = _joint_bootstrap(
        larger,
        larger - smaller,
        larger - shadow,
        cost,
        int(config.bootstrap_resamples),
        float(config.bootstrap_level),
        seed,
        sample_keys=sample_keys,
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
    """Reuse one count comparison's total test and bootstrap draws across shadows.

    Construct only for a multi-shadow family sharing larger/smaller scores, cost,
    kind, configuration and seed. The caller still scores every represented shadow
    before calling ``decide``. Identical float64 score vectors reuse the immutable
    CountDecision; no approximation, alternative pruning or cross-family cache is
    involved. Drop this object after the family so its draw matrix and small score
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
        sample_keys=None,
    ):
        self.larger = np.asarray(per_sample_larger, np.float64)
        self._total_diff = self.larger - np.asarray(per_sample_smaller, np.float64)
        self.samples = len(self.larger)
        self.cost = cost
        self.kind = kind
        self.seed = bootstrap_seed(seed_key)
        self.level = float(config.bootstrap_level)
        self.total = _test(self._total_diff, cost, True)
        self.index = _resampled_individuals(self.seed, int(config.bootstrap_resamples), self.samples)
        self._sample_keys = _resolve_sample_keys(sample_keys, self.samples) if _has_ties(self.larger) else None
        if self._sample_keys is None:
            order_t = np.lexsort((self._total_diff, self.larger))
        else:
            order_t = np.lexsort((self._total_diff, self._sample_keys, self.larger))
        self.total_replicates = _replicate_margins(self._total_diff[order_t], self.index, cost, True)
        self._decisions: dict[bytes, CountDecision] = {}

    def decide(self, per_sample_shadow) -> CountDecision:
        shadow = np.asarray(per_sample_shadow, np.float64)
        key = shadow.tobytes()
        found = self._decisions.get(key)
        if found is not None:
            return found
        differences = self.larger - shadow
        sequence = _test(differences, self.cost, False)
        if self._sample_keys is None:
            order = np.lexsort((differences, self._total_diff, self.larger))
        else:
            order = np.lexsort((differences, self._total_diff, self._sample_keys, self.larger))
        values = np.minimum(
            self.total_replicates, _replicate_margins(differences[order], self.index, self.cost, False)
        )
        tail = (1.0 - self.level) / 2.0
        low, high = np.quantile(values, [tail, 1.0 - tail])
        band = float(low), float(high)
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


def _summed_optimum(option_scores, option_starts, weights, cols=None):
    """U(w) - sum_s w_s n_s for every row w of ``weights``: sum over blocks of the best option's weighted total.

    When ``cols`` is provided, column reordering/subsetting is gathered per block chunk so neither the gathered
    slice nor ``weighted`` exceeds ~``_CHUNK_ENTRIES`` floats (avoiding a full ``sigma[:, cols]`` copy).
    """
    total = np.zeros(len(weights))
    if cols is None:
        for b0, b1, o0, o1 in _block_chunks(option_starts, len(option_scores), len(weights)):
            weighted = option_scores[o0:o1] @ weights.T
            total += np.maximum.reduceat(weighted, option_starts[b0:b1] - o0, axis=0).sum(axis=0)
        return total
    cols_arr = np.asarray(cols, np.int64)
    width = max(len(weights), len(cols_arr))
    for b0, b1, o0, o1 in _block_chunks(option_starts, len(option_scores), width):
        slab = option_scores[o0:o1][:, cols_arr]
        weighted = slab @ weights.T
        total += np.maximum.reduceat(weighted, option_starts[b0:b1] - o0, axis=0).sum(axis=0)
    return total


def deletion_bound_excludes(
    per_sample_score, option_scores, option_starts, normalisers, cost: CountCost,
    *, tolerance, config: CountRuleParameters, seed_key, sample_keys=None, sample_indices=None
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

    Band. Replicate r of the decision's bootstrap (``seed_key``: the key :func:`decide` would use,
    so the same individuals) draws sample s w_rs times (sum_s w_rs = S). For d and for q alike its
    margin is >= sum_s w_rs F_s(X_K) - U(w_r) - S t - C = B_r. So min(m_d, m_q) >= B_r replicate by replicate,
    and the band's lower percentile is at least the same percentile of B (order statistics and their interpolation
    are monotone). band_bound is that percentile. The round is skipped only when it also exceeds the tolerance,
    so band[0] > 0: the call is proven not ambiguous for every candidate. Otherwise the round runs.

    ``per_sample_score`` holds F_s(X_K) (length S); ``tolerance`` (nats) covers the rounding of
    the computed scores; ``config`` gives the bootstrap's resamples and level. band_bound is None
    when the point bounds fail. The weighted totals are taken block chunk by block chunk, keeping
    memory near _CHUNK_ENTRIES floats for any K, sample count or block count.
    """
    score = np.asarray(per_sample_score, np.float64)
    sigma = np.asarray(option_scores, np.float64)
    starts = np.asarray(option_starts, np.int64)
    norm = np.asarray(normalisers, np.float64)
    samples = len(score)
    base_cols = None if sample_indices is None else np.asarray(sample_indices, np.int64)
    if base_cols is not None and len(base_cols) == sigma.shape[1] and np.array_equal(base_cols, np.arange(sigma.shape[1], dtype=np.int64)):
        base_cols = None
    ones = np.ones((1, samples))
    whole = float(score.sum()) - float(_summed_optimum(sigma, starts, ones, cols=base_cols)[0] + norm.sum())
    if not whole - samples * cost.start - cost.threshold > tolerance:
        return False, None
    # Match _joint_bootstrap's canonical sample order (primary key = larger score, optional
    # candidate-independent sample_keys tie-breaker): when (score[, sample_keys]) resolves every
    # distinct sample, the ordering matches _joint_bootstrap for every candidate, preserving
    # replicate-wise coupling and sample-order invariance. On unresolved score ties (or non-finite
    # scores), secondary tie-breakers depend on the candidate, so decline to skip and let the exact
    # criterion run.
    if not np.all(np.isfinite(score)):
        return False, None
    if not _has_ties(score):
        order = np.argsort(score, kind="stable")
        score = score[order]
        norm = norm[order]
    else:
        keys = _resolve_sample_keys(sample_keys, samples)
        if keys is None:
            return False, None
        order = np.lexsort((keys, score))
        score = score[order]
        keys_ord = keys[order]
        norm = norm[order]
        for idx in range(samples - 1):
            if score[idx] == score[idx + 1] and keys_ord[idx] == keys_ord[idx + 1]:
                c0 = int(order[idx]) if base_cols is None else int(base_cols[order[idx]])
                c1 = int(order[idx + 1]) if base_cols is None else int(base_cols[order[idx + 1]])
                if norm[idx] != norm[idx + 1] or not np.array_equal(sigma[:, c0], sigma[:, c1]):
                    return False, None
    if np.array_equal(order, np.arange(samples, dtype=np.int64)):
        eff_cols = base_cols
    else:
        eff_cols = order if base_cols is None else base_cols[order]
    index = _resampled_individuals(bootstrap_seed(seed_key), int(config.bootstrap_resamples), samples)
    replicates = len(index)
    offsets = np.repeat(np.arange(replicates) * samples, index.shape[1])
    weights = np.bincount(offsets + index.ravel(), minlength=replicates * samples).reshape(replicates, samples)
    weights = weights.astype(np.float64)
    replicate_bounds = (
        weights @ score
        - _summed_optimum(sigma, starts, weights, cols=eff_cols)
        - weights @ norm
        - samples * cost.start
        - cost.threshold
    )
    band_bound = float(np.quantile(replicate_bounds, (1.0 - float(config.bootstrap_level)) / 2.0))
    return bool(band_bound > tolerance), band_bound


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
