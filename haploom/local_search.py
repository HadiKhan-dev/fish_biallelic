"""One search over distinct, unordered local founder sequences.

A candidate has binary rows. A row's unknown allele is a *shared*
hypothesis, so a bit update changes all its occurrences together.
Missingness, carrier witnesses and conditional release are decided later.
The candidate objective sums over copying paths, profiles frequencies and
adds an explicit count and sequence code. It ranks visited explanations.
Neither the score nor its margin is a calibrated posterior probability.
"""

import math
from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np
from numba import njit
from scipy.special import expit, gammaln, logsumexp, softmax

from .local import _FRONTIER_BAND, WITHHOLD, LargerPanel, LocalBlock
from .local_copy import PSEUDOCOUNT, _endpoint, _inspect, fit_frequency


@dataclass(frozen=True)
class LocalCandidate:
    """One latent panel [K,L] and named-copy frequencies [K] in row order.

    Scores are in nats. frequency_prior is relative to the density at
    uniform frequency within this K. Release fills loss_ambiguous on
    each tied leader where the evidence admits loss of another sequence.
    """

    panel: np.ndarray
    frequency: np.ndarray
    log_likelihood: float
    count_prior: float
    sequence_prior: float
    frequency_prior: float
    objective: float
    converged: bool
    origin: str
    loss_ambiguous: np.ndarray | None = None


@dataclass(frozen=True)
class PanelSearch:
    """Candidates in objective order, ties first. No claim of global optimality.

    by_count[k] is the largest fully fitted score at k or −inf if absent.
    omitted counts recorded screening events. No exhaustive panel count is available.
    Stop describes the exploration, distinct from frequency convergence.
    """

    candidates: tuple[LocalCandidate, ...]
    by_count: np.ndarray
    tied: int
    omitted: tuple[tuple[str, int], ...]
    evaluations: int
    stop: str


def _without_each(joint):
    """Log mass of all directed pairs avoiding each index in both slots."""
    # Exclude a row by adding the prefix and suffix. Then remove the
    # matching column. Subtraction would lose tiny remaining alternatives.
    kept = np.full_like(joint, -np.inf)
    kept[..., 1:, :] = np.logaddexp.accumulate(joint[..., :-1, :], axis=-2)
    tail = np.logaddexp.accumulate(joint[..., :0:-1, :], axis=-2)
    np.logaddexp(kept[..., :-1, :], tail[..., ::-1, :], out=kept[..., :-1, :])
    rows = np.arange(joint.shape[-1])
    kept[..., rows, rows] = -np.inf
    return logsumexp(kept, axis=-1)


def _row_law(panel, context, flips=False):
    """Log mass and, if requested, all one-bit conditional log odds.

    Start with iid rows from the normalized block law F.
    With equal prior odds, select one ordered pair uniformly and replace
    its target by a copy of the source with an exchangeable edit mask.
    Integrating iid edit probability over [0,1] gives mass
    Q(d) = 1 / ((L+1) choose(L,d)) for a specified mask of size d.
    Sum this mixture, including both pair orientations. The K! labelings
    have equal probability for a distinct panel. Repeated rows are a
    separate non-identifiable outcome and collapse before evaluation.

    For a bit change in row i, only its incident pairs change. Prefix and
    suffix sums exclude i without subtracting near-equal dominant terms.
    All flips together take O(K² L) work and scratch.
    """
    k, length = panel.shape
    mass = np.full(k, -length * math.log(2)) if context is None else context.log_mass(panel)
    base = math.lgamma(k + 1) + float(mass.sum())
    if flips:
        changed = mass[:, None] if context is None else context.flip_log_mass(panel)
        delta = np.broadcast_to(changed - mass[:, None], panel.shape)
    if k == 1:
        return delta * (1. - 2. * panel) if flips else base

    different = panel[:, None] != panel
    dist = different.sum(axis=-1)
    factorial = gammaln(np.arange(length + 1) + 1)
    edit = factorial + factorial[::-1] - math.lgamma(length + 2)
    directed = edit[dist] - mass[:, None]
    np.fill_diagonal(directed, -np.inf)
    pairs = math.log(k * (k - 1))
    normalizer = np.logaddexp(pairs, logsumexp(directed))
    if not flips:
        return float(base + normalizer - pairs - math.log(2))

    unchanged = np.logaddexp(pairs, _without_each(directed))
    incident = edit[dist[..., None] + 1 - 2 * different]
    incident += np.logaddexp(-changed[:, None, :], -mass[None, :, None])
    incident[np.arange(k), np.arange(k)] = -np.inf
    new = np.logaddexp(unchanged[:, None], logsumexp(incident, axis=1))
    return (1. - 2. * panel) * (delta + new - normalizer)


def sequence_prior(panel, context=None):
    """Log sequence code for a distinct, binary K × L panel in nats."""
    return _row_law(panel, context)


def prior_odds(panel, context=None):
    """Conditional ALT vs REF log odds [K,L] at fixed row labels.

    These are conditional bit comparisons, including hypothetical changes
    that would make rows equal. A complete panel refit collapses duplicates
    and also changes the count, frequency and label-order terms.
    """
    return _row_law(panel, context, flips=True)


def component_odds(panel, members, context=None):
    """Independent external support for each joint reversal in nats.

    members[site, proposal, row] can include nested groups. Each proposal
    compares the current panel with flipping all its members at that site.
    Similarity to other inferred rows cannot orient a shared component.
    """
    if context is None:
        return np.zeros(members.shape[:2])
    gain = context.log_mass(panel)[:, None] - context.flip_log_mass(panel)
    return np.einsum("lck,kl->lc", members, gain)


def _canonical(panel, length):
    rows = np.asarray(panel)
    if (rows.ndim != 2 or rows.shape[1] != length or len(rows) == 0 or
            not np.all((rows == 0) | (rows == 1))):
        raise ValueError("a latent panel needs distinct binary sequences on the block sites")
    # Binary int8 rows have the same order as their bytes. Avoid
    # constructing a structured dtype with one field per site.
    rows = rows.astype(np.int8, copy=False)
    positions = {row.tobytes(): i for i, row in enumerate(rows)}
    return rows[[positions[key] for key in sorted(positions)]]


@dataclass(frozen=True)
class _Proposal:
    """Private search state. Only the later frequency fit can be released."""

    panel: np.ndarray
    frequency: np.ndarray
    objective: float
    origin: str


def _priors(panel, context):
    k = len(panel)
    return -math.log(k * (k + 1)), sequence_prior(panel, context)


def _propose(block, panel, mass, context, origin):
    """Rank proposed words with a forward pass at equal frequencies.

    The two end labels summarize occupancy after seeing the entire
    block. Their totals are the draw counts on a constant map. With
    recombination they omit displaced labels, so the adjustment is a
    heuristic for search only. Every finalist fits the actual redraws.
    """
    k = len(panel)
    likelihood, end = _endpoint(block, panel, mass)
    w = end + PSEUDOCOUNT
    f = w / w.sum()
    value = likelihood + float(w @ np.log(k*f)) + sum(_priors(panel, context))
    return _Proposal(panel, f, value, origin)


def _contenders(candidates, by_count):
    """Keep each count's leaders, including ties, and close alternatives."""
    best = by_count.max()
    for c in candidates:
        peak = by_count[len(c.panel)]
        if best - c.objective <= _FRONTIER_BAND or peak - c.objective <= _tie(peak):
            yield c


def _score(block, panel, mass, context, origin):
    """Use the same profile score for discovery, selection and contrary starts.

    A uniform stopping probability integrated over [0,1] gives
    P(K=k) = 1/(k(k+1)). At each K use the Dirichlet mode and charge the
    log density *relative to equal use*, not the density normalization
    on a simplex of different dimension. This is a regularized likelihood.
    """
    k = len(panel)
    fit = fit_frequency(block, panel, mass)
    frequency = PSEUDOCOUNT * float(np.log(k * fit.frequency).sum())
    count, sequence = _priors(panel, context)
    value = fit.log_likelihood + count + sequence + frequency
    return LocalCandidate(panel, fit.frequency, fit.log_likelihood, count, sequence,
                          frequency, value, fit.converged, origin)


def _distances(panel):
    """Pairwise Hamming distances, excluding the row itself."""
    distance = (panel[:, None] != panel).sum(axis=-1)
    np.fill_diagonal(distance, panel.shape[1] + 1)
    return distance


def _loss_mask(panel, detail):
    """Would the call survive each possible loss explanation?

    For each competing sequence challenge *all* its differences together
    with equal prior odds of loss vs intact. Withhold a disputed bit if
    any donor reaches the release abstention cost. Extra rows therefore
    cannot dilute a viable alternative. At sites of agreement loss is
    unnecessary. The sum of fixed-panel conditional contrasts is a
    composite sensitivity diagnostic. It need not equal the likelihood
    of jointly erasing a physical tract along one shared copying path.
    """
    if len(panel) == 1:
        return np.zeros(panel.shape, bool)
    contrast = detail.loss.sum(axis=0).T
    different = panel[:, None] != panel
    score = np.where(different, contrast[:, None], 0.).sum(axis=-1)
    plausible = score >= math.log(WITHHOLD / (1 - WITHHOLD)) - _ROUNDING
    disputed = np.any(different & plausible[..., None], axis=1)
    responsive = np.any(np.abs(detail.log_odds) > _ROUNDING, axis=0).T
    return responsive & disputed


# Only numerical ties in nats, at the scale of the quantities compared.
_ROUNDING = math.sqrt(np.finfo(float).eps)


def _tie(value):
    return _ROUNDING + 64 * math.ulp(value)


def _shared_rows(gl, active):
    """Propose a,b,c from a+b and a+c even without a homozygous anchor.

    Compare sharing zero, one or two constant rows with a focal sample,
    treating unseen alleles here as independent fair draws. Find a
    second sample with the strongest evidence for one shared row. Pool
    same-pair observations and evidence for the two nonshared alleles.
    These are soft proposal weights. Overlapping comparisons are never
    multiplied into the panel objective or reported as relationships.
    Two focal scans give O(N L) work instead of all pairs.
    """
    half = np.logaddexp(gl[..., :2], gl[..., 1:]) - math.log(2)
    single = np.logaddexp(half[..., 0], half[..., 1]) - math.log(2)

    def sharing(i):
        independent = (single + single[i]).sum(axis=1)
        one = (logsumexp(half + half[i], axis=2) - math.log(2)).sum(axis=1)
        two = logsumexp(gl + gl[i] + np.log([.25, .5, .25]), axis=2).sum(axis=1)
        return np.stack((independent, one, two), axis=1)

    # Prefer a focal sample that constrains the most dosage evidence.
    information = (gl.max(axis=2) - single).sum(axis=1)
    i = np.argmax(np.where(active, information, -np.inf))
    left = sharing(i)
    gain = left[:, 1] - np.logaddexp(left[:, 0], left[:, 2])
    gain[~active] = gain[i] = -np.inf
    j = np.argmax(gain)
    left = softmax(left, axis=1)
    right = softmax(sharing(j), axis=1)
    # Sharing one row with only one of the two samples points to that
    # sample's nonshared row. Sum alternate assignments to the other copy.
    first = np.einsum("i,ijk->jk", left[:, 2], gl)
    second = np.einsum("i,ijk->jk", right[:, 2], gl)
    own = np.einsum("i,ijk->jk", left[:, 1] * right[:, 0], half)
    other = np.einsum("i,ijk->jk", right[:, 1] * left[:, 0], half)
    bits = np.array(list(product(range(2), repeat=3)), dtype=np.int8).T
    a, b, c = bits
    value = first[:, a+b] + second[:, a+c] + own[:, b] + other[:, c]
    return bits[:, value.argmax(axis=1)]


def _partner_scores(ref, alt, panel):
    """Constant-partner pilot used only to generate proposals.

    Log mass of the block given each possible partner j for one
    distinguished copy, using the two precomputed allele tables. This
    avoids materializing the N × K × L cube for each proposed seed.
    """
    return ref.sum(axis=1, keepdims=True) + (alt - ref) @ panel.T


def _pooled_change(panel, copies):
    """Propose a transmitted mosaic from coordinated posterior changes.

    For each sample match the largest decrease and increase in named
    copy count between endpoints. A stable companion cancels. Pool the
    strongest directed change, weighted by the amount that can move
    from the first row to the second. A site copies the donor whose
    support exceeds its endpoint midpoint. Only the subsequent full fit
    decides whether this effective row earns its place in the dictionary.
    It is not a claim about a new biological founder or a crossover.
    """
    k = len(panel)
    change = copies[:, 0, :k] - copies[:, -1, :k]
    first = np.argmax(change, axis=1)
    last = np.argmin(change, axis=1)
    amount = np.minimum(change.max(axis=1), -change.min(axis=1))
    amount = np.where(amount > _ROUNDING, amount, 0.)
    if not amount.any():
        return None, 0
    pair = k * first + last
    total = np.bincount(pair, weights=amount, minlength=k*k)
    tied = np.flatnonzero((total > 0) & (total >= total.max() - _tie(total.max())))
    a, b = divmod(tied[0], k)
    weight = np.where(pair == tied[0], amount, 0.)
    contrast = copies[..., a] - copies[..., b]
    pooled = weight @ (2*contrast - contrast[:, :1] - contrast[:, -1:])
    return np.where(pooled > _ROUNDING, panel[a], panel[b]), len(tied) - 1


_FLOOR = math.log(np.finfo(float).tiny)
_MAX_REFINE = 16


def _word_mass(panel, logits, offsets, *, flip=False):
    """Sum over one donor for the whole word, or for each single-bit edit.

    Changing a bit multiplies its donor's mass by that allele's odds.
    Shift by the best intact donor before either positive sum. Both
    probabilities are interior, so the multipliers are bounded. No
    panel × donors × sites array is needed.
    """
    joint = panel @ logits.T + offsets
    peak = joint.max(axis=1)
    with np.errstate(under="ignore"):
        weights = np.exp(joint - peak[:, None])
    if not flip:
        return peak + np.log(weights.sum(axis=1))
    odds = np.exp(logits)
    return peak[:, None] + np.log(np.where(panel, weights @ (1. / odds), weights @ odds))


def _profiles(block):
    """Empirical ALT profiles for an unphased relative of each active sample.

    Use posterior expected ALT on one copy and the cohort on the other.
    First retain the cohort marginal at each marker. To move mean m to b
    with minimum changes, keep a fraction b/m of ALT when m exceeds b,
    or (1-b)/(1-m) of REF in the other direction. The resulting affine
    map sends m to b. A random copy halves the centered contrasts.
    """
    gl, seen = block.log_gl, block.observed
    bg = np.broadcast_to(block.background, gl.shape)
    active = seen.any(axis=1)
    if not active.any():
        active[:] = True
    p = bg[..., 2] + .5*bg[..., 1]
    eps = np.spacing(.5)
    base = np.clip(p[active].mean(axis=0), eps, 1. - eps)
    # Unseen cells keep their background. The empirical model is a
    # regularizer and never an independent orientation or release witness.
    z, h, a = np.moveaxis(gl, -1, 0)
    peak = np.maximum(np.maximum(z, a), h)
    with np.errstate(under="ignore"):
        likelihood = np.exp(gl - peak[..., None])
        likelihood *= bg
    z, h, a = np.moveaxis(likelihood, -1, 0)
    total = (z+a) + h
    np.divide(a + .5*h, total, out=p, where=seen & (total > 0.))
    p = p[active]
    mean = p.mean(axis=0)
    scale = np.minimum(base/np.maximum(base, mean), (1.-base)/np.maximum(1.-base, 1.-mean))
    return base, np.clip(base + .5*scale*(p-mean), eps, 1. - eps)


class _CohortPrior:
    """One empirical donor per row across ranking, edits and release.

    B is the equal mixture of the sample profiles, retaining the
    fitted one-site marginals. Use F(h) = B(h) C(h) / sum_x B(x) C(x)
    for target-excluded context C. The denominator matters across K.
    Only C supplies independent orientation evidence.
    """

    def __init__(self, block, context=None):
        base, p = _profiles(block)
        ref = np.log1p(-p)
        self.base_odds = np.log(base) - np.log1p(-base)
        self.logits = np.log(p) - ref
        self.offsets = ref.sum(axis=1) - math.log(len(p))
        self.external = context if context is not None and context.covered else None
        if self.external is not None:
            self.offsets -= self.external.log_overlap(p)

    def log_mass(self, panel):
        mass = _word_mass(panel, self.logits, self.offsets)
        if self.external is not None:
            mass += self.external.log_mass(panel)
        return mass

    def flip_log_mass(self, panel):
        mass = _word_mass(panel, self.logits, self.offsets, flip=True)
        if self.external is not None:
            mass += self.external.flip_log_mass(panel)
        return mass


@njit(nogil=True, cache=True)
def _birth_cells(table):
    """Pack the observed cells in sample and site order once per search.

    Every seed and iteration uses the same emissions and log contrasts.
    Missing cells never enter either pass. Cumulative ends also represent
    samples with no informative markers.
    """
    n, width = table.shape[:2]
    count = np.count_nonzero(table[:, :, 8])
    ends = np.empty(n, np.int64)
    site = np.empty(count, np.int64)
    values = np.empty((count, 6))
    z = 0
    for i in range(n):
        for t in range(width):
            cell = table[i, t]
            if cell[8]:
                site[z] = t
                r, h, b = max(_FLOOR, cell[0]), max(_FLOOR, cell[1]), max(_FLOOR, cell[2])
                values[z, 0], values[z, 1], values[z, 2] = cell[9], cell[10], cell[11]
                values[z, 3], values[z, 4], values[z, 5] = h-r, b-h, b-r
                z += 1
        ends[i] = z
    return ends, site, values


@njit(nogil=True, cache=True)
def _soft_birth_em(cells, words, index, frequency, evidence, seed_q, site_prior_odds):
    """Score all partners sharing a column in one pass over observed sites.

    Each distinct pattern has two possible sums of log likelihoods,
    indexed by the partner allele. At the next step, all its sites
    share the same posterior mass on ALT partners. The candidate's
    own dosage term and the updated probabilities remain site specific.
    """
    ends, site, values = cells
    n, length = len(ends), len(index)
    u, k = words.shape
    pair = np.empty((u, 2))
    alt = np.empty(u)
    log_frequency = np.log(frequency)
    weight = np.empty(k)
    dosage = seed_q.copy()
    updated = np.empty(length)
    answer = np.full(length, -1, np.int8)
    prior = -math.log(2*n)
    rival = math.log(2*n-1)
    for iteration in range(6):
        floor = max(.002, .04 * .4**iteration)
        for t in range(length):
            dosage[t] = min(1. - floor, max(floor, dosage[t]))
        updated.fill(0.)
        gain = 0.
        start = 0
        for i in range(n):
            stop = ends[i]
            pair.fill(0.)
            self_score = prior
            for z in range(start, stop):
                t = site[z]
                g = index[t]
                b = dosage[t]
                a = 1. - b
                ref = a*values[z, 0] + b*values[z, 1]
                var = a*values[z, 1] + b*values[z, 2]
                pair[g, 0] += max(_FLOOR, math.log(ref))
                pair[g, 1] += max(_FLOOR, math.log(var))
                self_score += max(_FLOOR, math.log(a*ref + b*var))

            weight[:] = log_frequency
            for g in range(u):
                for j in range(k):
                    weight[j] += pair[g, words[g, j]]
            aggregate = self_score
            for j in range(k):
                aggregate = np.logaddexp(aggregate, weight[j])
            gain += max(0., aggregate-evidence[i])
            normalizer = np.logaddexp(aggregate, rival+evidence[i])
            twice = math.exp(self_score-normalizer)
            once = 0.
            for j in range(k):
                weight[j] = math.exp(weight[j]-normalizer)
                once += weight[j]
            for g in range(u):
                mass = 0.
                for j in range(k):
                    mass += weight[j]*words[g, j]
                alt[g] = mass
            for z in range(start, stop):
                t = site[z]
                mass = alt[index[t]]
                updated[t] += (once-mass)*values[z, 3] + mass*values[z, 4] + twice*values[z, 5]
            start = stop
        changed = False
        for t in range(length):
            odds = updated[t]
            bit = site_prior_odds[t] > _ROUNDING if abs(odds) <= _ROUNDING else odds > 0.
            changed |= bit != answer[t]
            answer[t] = bit
            dosage[t] = 1./(1.+math.exp(-min(40., max(-40., odds))))
        if not changed:
            break
    return answer, gain


def _split_seeds(panel, detail):
    """One screen for both growth and the final all-row challenge.

    At each site mix the current and reversed bit with equal probability
    per sample. This proposes a possible split, never a second observation.
    """
    for i, row in enumerate(panel):
        di = detail.log_odds[:, :, i] * (1. - 2. * row)
        gain = (np.logaddexp(0., di) - math.log(2.)).sum(axis=0)
        top = float(gain.max())
        if top > _ROUNDING:
            yield i, di, np.flatnonzero(gain >= top - _tie(top))


def _split_births(panel, detail, omit):
    """Rank multi-site extensions of the strongest split on each row."""
    length = panel.shape[1]
    existing = {row.tobytes() for row in panel}
    scored = {}
    for i, di, tied_t in _split_seeds(panel, detail):
        active = np.any(np.abs(di) > _ROUNDING, axis=1)
        if not active.any():
            continue
        seeds = (int(tied_t[0]), int(tied_t[-1])) if len(tied_t) > 1 else (int(tied_t[0]),)
        covered = set()
        for t0 in seeds:
            if t0 in covered:
                continue
            mask = np.zeros(length, bool)
            mask[t0] = True
            alpha = 0.25
            for _ in range(8):
                s = di[:, mask].sum(axis=1)
                w = expit(np.clip(s + math.log(alpha / (1.0 - alpha)), -40.0, 40.0))
                w = np.where(active, w, 0.0)
                score_t = w @ di
                new_mask = score_t > _ROUNDING
                if not new_mask.any() or np.array_equal(new_mask, mask):
                    break
                mask = new_mask
                alpha = float(np.clip(w[active].mean(), 0.02, 0.5))
            covered.update(int(x) for x in np.flatnonzero(mask))
            s = di[:, mask].sum(axis=1)
            mix_ll = float(np.logaddexp(math.log(1.0 - alpha), math.log(alpha) + s)[active].sum())
            if mix_ll <= _ROUNDING:
                continue
            row = (panel[i] ^ mask.astype(np.int8)).astype(np.int8)
            key = row.tobytes()
            if key not in existing:
                scored[key] = max(mix_ll, scored.get(key, -math.inf))

    # Grow along at most two distinct alternatives (either homologue).
    # Scoring all tied rows at every count is quartic in K. Break only
    # proposal ties by canonical sequence, never ties in the fitted law.
    # The final neighborhood separately challenges every row once.
    ranked = sorted(scored, key=lambda key: (-scored[key], key))
    if len(ranked) >= 2:
        cutoff = scored[ranked[1]]
        tied = [key for key in ranked if abs(scored[key] - cutoff) <= _tie(cutoff)]
        strict = [key for key in ranked if scored[key] > cutoff + _tie(cutoff)]
        chosen = strict + sorted(tied)[:2 - len(strict)]
        omit("tied split births", len(strict) + len(tied) - len(chosen))
        omit("lower split births", len(ranked) - len(strict) - len(tied))
        ranked = chosen
    return [np.frombuffer(key, dtype=np.int8) for key in ranked]


@njit(cache=True, nogil=True)
def _pair_flow(copies):
    """Sum opposite changes in copy mass once for each unordered pair.

    If x and y are changes at the same boundary, the two possible
    directions contribute max(-x*y, 0). Only differences for a single
    sample and one interval are needed at a time.
    """
    n, length, size = copies.shape
    k = size - 1
    flow = np.zeros((length-1, k, k))
    delta = np.empty(k)
    for s in range(n):
        for t in range(length-1):
            for u in range(k):
                delta[u] = copies[s, t+1, u] - copies[s, t, u]
            for u in range(k-1):
                d = -delta[u]
                for v in range(u+1, k):
                    flow[t, u, v] += max(0., d * delta[v])
    return flow


@njit(cache=True, nogil=True)
def _swap_gains(panel, copies, carrier, odds, table, pairs):
    """Project only differing row pairs and reuse that plan across samples.

    One sample needs one running contrast per row pair. Cutting after
    a given difference changes |total| to |2*prefix-total|.
    """
    n, length, _ = copies.shape
    k = len(panel)
    m = len(pairs)
    # The same site and pair indices drive the forward and cut sums.
    offset = np.zeros(length + 1, np.int64)
    indices = np.empty((length*m, 2), np.int64)
    size = 0
    for t in range(length):
        for j in range(m):
            u, v = pairs[j]
            if panel[u, t] != panel[v, t]:
                indices[size, 0], indices[size, 1] = t, j
                size += 1
        offset[t+1] = size
    swap = np.zeros(size)
    cut = np.zeros(size)
    prefix = np.empty(size)
    total = np.empty(m)
    for s in range(n):
        total.fill(0.)
        for t in range(length):
            if offset[t] == offset[t+1]:
                continue
            mass = alt = 0.
            for j in range(k):
                mass += copies[s, t, j]
                alt += copies[s, t, j]*panel[j, t]
            ref = max(_FLOOR, table[s, t, 0])
            het = max(_FLOOR, table[s, t, 1])
            hom = max(_FLOOR, table[s, t, 2])
            for q in range(offset[t], offset[t+1]):
                j = indices[q, 1]
                u, v = pairs[j]
                side = panel[u, t]-panel[v, t]
                weight = 1.-min(carrier[s, t, u], carrier[s, t, v])
                swap[q] += side*weight*(odds[s, t, v]-odds[s, t, u])
                x, y = copies[s, t, u], copies[s, t, v]
                remaining = max(0., mass-x-y)
                a = max(0., alt-x*panel[u, t]-y*panel[v, t])
                p = min(1., (a+.5*max(0., 1.-remaining))/max(1., remaining))
                support = (x+y+copies[s, t, k])*weight
                total[j] += support*side*((1.-p)*(het-ref)+p*(hom-het))
                prefix[q] = total[j]
        for q in range(size):
            z = total[indices[q, 1]]
            cut[q] += abs(2.*prefix[q]-z)-abs(z)
    swapped = np.zeros((m, length))
    cuts = np.zeros_like(swapped)
    for q in range(size):
        t, j = indices[q]
        swapped[j, t] = swap[q]
        cuts[j, t] = cut[q]
    return swapped, cuts


def _phase_rewire_candidates(panel, detail, table):
    """Within-block two-row flow-cut, prefix-suffix crossover, and sitewise phase-swap moves."""
    k, length = panel.shape
    if k < 2 or length < 2:
        return []
    proposals = []
    seen = set()

    def add(cand, origin):
        key = cand.tobytes()
        if key not in seen:
            seen.add(key)
            proposals.append((cand, origin))

    # Positive flow means that one row gains mass as another loses it.
    flow = _pair_flow(detail.copies)
    sym = flow.sum(axis=0)
    pairs = []
    for u in range(k):
        for v in range(u + 1, k):
            if sym[u, v] > 0.75:
                diff = np.flatnonzero(panel[u] != panel[v])
                if len(diff) >= 2:
                    pairs.append((float(sym[u, v]), u, v, diff))
    pairs.sort(key=lambda x: (-x[0], panel[x[1]].tobytes(), panel[x[2]].tobytes()))
    for _, u, v, diff in pairs[:2]:
        gf = flow[:, u, v]
        int_flow = np.add.reduceat(gf, diff[:-1])
        if diff[-1] < length - 1:
            int_flow[-1] -= gf[diff[-1]:].sum()
        top_f = float(int_flow.max())
        if top_f <= 0.5:
            continue
        tied_m = np.flatnonzero(int_flow >= top_f - _tie(top_f))
        m_ends = (int(tied_m[0]), int(tied_m[-1])) if len(tied_m) > 1 else (int(tied_m[0]),)
        for m1 in m_ends:
            c1 = int(diff[m1 + 1])
            cand = panel.copy()
            cand[u, c1:], cand[v, c1:] = panel[v, c1:].copy(), panel[u, c1:].copy()
            add(cand, "phase cut")
        m1 = int(tied_m[0])
        if len(int_flow) >= 3:
            rem = int_flow.copy()
            rem[max(0, m1 - 1) : min(len(rem), m1 + 2)] = -1.0
            m2 = int(np.argmax(rem))
            if rem[m2] >= 0.35 * top_f and rem[m2] > 0.5:
                a, b = (m1, m2) if m1 < m2 else (m2, m1)
                ca, cb = int(diff[a + 1]), int(diff[b + 1])
                seg = panel.copy()
                seg[u, ca:cb], seg[v, ca:cb] = panel[v, ca:cb].copy(), panel[u, ca:cb].copy()
                add(seg, "phase segment")

    # Co-carriage determines eligibility. Rank every eligible pair by the
    # evidence for a phase change, including pairs with few carriers.
    carrier = detail.carrier[:, :, :k]
    co = carrier.reshape(-1, k).T @ carrier.reshape(-1, k)
    u, v = np.nonzero(np.triu(co > 0.5, 1))
    eligible = np.count_nonzero(panel[u] != panel[v], axis=1) >= 2
    if not eligible.any():
        return proposals
    pairs = np.column_stack((u[eligible], v[eligible]))
    swap, cuts = _swap_gains(panel, detail.copies, carrier, detail.log_odds, table, pairs)

    def rank(bucket, gain, flip):
        # Sort tied edits exactly as the full panel bytes, storing only
        # one changed row. A decrease in an earlier row sorts first.
        # For the same edited row the second row changes oppositely.
        direction = 1 - 2 * int(panel[u, flip.argmax()])
        key = (direction, -direction*u, (panel[u] ^ flip).tobytes(), direction*v)
        bucket.append((-gain, key, u, v, flip))

    cross_scored, swap_scored = [], []
    for j, (u, v) in enumerate(pairs):
        diff = np.flatnonzero(panel[u] != panel[v])
        flip = swap[j] > _ROUNDING
        if 0 < flip.sum() < len(diff):
            rank(swap_scored, float(swap[j, flip].sum()), flip)

        gains = cuts[j, diff[:-1]]
        peak = float(gains.max())
        if peak > 2.0:
            tied = np.flatnonzero(gains >= peak - _tie(peak))
            for index in dict.fromkeys((tied[0], tied[-1])):
                flip = panel[u] != panel[v]
                flip[:diff[index+1]] = False
                rank(cross_scored, peak, flip)

    for scores, limit, origin in ((cross_scored, 2, "phase crossover"), (swap_scored, 3, "phase swap")):
        scores.sort(key=lambda item: item[:2])
        for _, _, u, v, flip in scores[:limit]:
            cand = panel.copy()
            cand[u, flip] ^= 1
            cand[v, flip] ^= 1
            add(cand, origin)
    return proposals


def _proposals(table, observed, cells, candidate, detail, site_prior_odds, omit):
    """Nominate residual rows via coalescent splits, soft-EM births, mosaics and disjoint pairs."""
    panel, frequency = candidate.panel, candidate.frequency
    length = table.shape[1]
    seen = np.asarray(observed, dtype=bool)
    active = seen.any(axis=1)
    evidence = detail.sample_log_likelihood - table[..., 7].sum(axis=1)
    existing = {row.tobytes() for row in panel}
    additions = []
    seen_add = set()

    def push(row):
        key = row.tobytes()
        if row.ndim == 1 and key in existing:
            return
        if key not in seen_add:
            seen_add.add(key)
            additions.append(row)

    # 1. Multi-site EM row splits for close/coalescent missing founders.
    for row in _split_births(panel, detail, omit):
        push(row)

    # 2. Soft-EM residual births from complementary unexplained focal signals.
    g = np.maximum(table[..., 3:5], _FLOOR)
    partner = _partner_scores(g[..., 0], g[..., 1], panel) + np.log(frequency)
    one_partner = logsumexp(partner, axis=1)
    partner_gain = np.where(active, one_partner - evidence, -np.inf)
    excess = np.where(active, -evidence, -np.inf)
    absent_sites = np.where(active, detail.copies[..., -1].sum(axis=1), -np.inf)

    best_pg = float(partner_gain.max())
    tied_pg = np.flatnonzero(partner_gain >= best_pg - _tie(best_pg)) if math.isfinite(best_pg) else np.empty(0, int)
    skipped_samples = max(0, len(tied_pg) - 1)
    omitted_partners = 0

    focals = []
    for score_vec, min_val in ((excess, -math.inf), (absent_sites, 0.5), (partner_gain, -math.inf)):
        best = float(score_vec.max())
        if not math.isfinite(best) or best <= min_val:
            continue
        s = int(np.flatnonzero(score_vec >= best - _tie(best))[0])
        if s not in focals:
            focals.append(s)

    e0, e1, e2 = table[..., 9], table[..., 10], table[..., 11]
    # Use the observed patterns only. Storage is at most the size of
    # the panel, even if every column has a different partner pattern.
    words, index = np.unique(panel.T, axis=0, return_inverse=True)
    words = np.ascontiguousarray(words)
    index = np.ascontiguousarray(index.reshape(-1), dtype=np.int64)
    soft_scored = []
    for s in focals:
        ranked = np.argsort(-partner[s], kind="stable")
        top_p = float(partner[s, ranked[0]])
        tied = ranked[partner[s, ranked] >= top_p - _tie(top_p)]
        omitted_partners += max(0, len(tied) - 2)
        odds = np.diff(np.maximum(table[s, :, :3], _FLOOR), axis=1)
        for j in tied[:2]:
            q_sub = expit(np.clip(odds[np.arange(length), panel[j]], -40.0, 40.0))
            row, gain_est = _soft_birth_em(cells, words, index, frequency, evidence, q_sub, site_prior_odds)
            if row.tobytes() not in existing:
                soft_scored.append((gain_est, row.tobytes(), row))
        q_dos = (0.5 * e1[s] + e2[s]) / np.maximum(e0[s] + e1[s] + e2[s], 1.0e-300)
        row_d, gain_d = _soft_birth_em(cells, words, index, frequency, evidence, q_dos, site_prior_odds)
        if row_d.tobytes() not in existing:
            soft_scored.append((gain_d, row_d.tobytes(), row_d))

    soft_scored.sort(key=lambda x: (-x[0], x[1]))
    if soft_scored:
        top_g = soft_scored[0][0]
        kept = 0
        for g_est, key, row in soft_scored:
            if kept < 2 or g_est >= top_g - _tie(top_g):
                if key not in seen_add:
                    push(row)
                    kept += 1
            else:
                break

    # 3. Transmitted mosaic proposal from coordinated posterior switches.
    mosaic, omitted_mc = _pooled_change(panel, detail.copies)
    if mosaic is not None:
        push(mosaic)

    # 4. Disjoint unexplained pair: require both copies absent to beat any single partner.
    bg_pair = table[..., 6].sum(axis=1)
    pair_gain = np.where(active, bg_pair - evidence, -np.inf)
    elig = (pair_gain > _ROUNDING) & (bg_pair >= one_partner - _ROUNDING)
    skipped_pairs = 0
    if elig.any():
        pair_excess = np.where(elig, -evidence, -np.inf)
        best_ex = float(pair_excess.max())
        peers = np.flatnonzero(pair_excess >= best_ex - _tie(best_ex))
        skipped_pairs = len(peers) - 1
        dose = table[peers[0], :, :3].argmax(axis=1)
        if np.any(dose == 1):
            push(np.stack((dose // 2, (dose + 1) // 2)).astype(np.int8))

    omit("tied residual samples", skipped_samples)
    omit("tied residual partners", omitted_partners)
    omit("tied residual pairs", skipped_pairs)
    omit("tied endpoint changes", omitted_mc)
    return additions


def _replacement(table, leader, mass, bank):
    """Nominate a previously observed row in the best fully profiled panel.

    For this ranking only, integrate a constant copying pair at its
    fitted frequencies. Exclude the replaced slot from both partners.
    Include an absent partner and the event of drawing the new row
    twice. The actual fit still uses the map and all regularizers.
    """
    panel = leader.panel
    k, width = panel.shape
    keys = sorted(bank.difference(row.tobytes() for row in panel))
    if not keys:
        return None
    rows = np.frombuffer(b"".join(keys), dtype=np.int8).reshape(-1, width)
    with np.errstate(divide="ignore"):
        lp = np.log(np.r_[(1.-mass)*leader.frequency, mass])
    # Only the screening contrasts use the same log floor as EM.
    gl = np.maximum(table[..., :7], _FLOOR)
    n = len(gl)
    delta = np.empty((n, k+1, width))
    offset = np.empty((n, k+1))
    for j, row in enumerate(panel):
        ref = np.where(row, gl[..., 1], gl[..., 0])
        delta[:, j] = np.where(row, gl[..., 2], gl[..., 1]) - ref
        offset[:, j] = ref.sum(1) + lp[j]
    delta[:, k] = gl[..., 4] - gl[..., 3]
    offset[:, k] = gl[..., 3].sum(1) + lp[k]

    def pairs(words):
        return (delta.reshape(-1, width) @ words.T).reshape(n, k+1, -1) + offset[..., None]

    # O(N K²) work for exclusions. Slice very short blocks on the
    # sample axis too, bounding the temporary joint by O(width K²).
    intact = np.empty((k, n))
    for start in range(0, n, width):
        s = slice(start, start+width)
        joint = np.empty((len(gl[s]), k+1, k+1))
        joint[:, :, :k] = delta[s] @ panel.T + offset[s, :, None] + lp[:k]
        joint[:, :k, k] = joint[:, k, :k]
        joint[:, k, k] = gl[s, :, 6].sum(1) + 2*lp[k]
        intact[:, s] = _without_each(joint)[:, :k].T

    # Batch the row bank. At most O(K²) rows survive the search, so
    # retain only O(K) of their likelihoods for each reference partner.
    best, winner = -math.inf, None
    step = min(4*k, width)
    for start in range(0, len(rows), step):
        candidates = rows[start:start+step]
        values = pairs(candidates)
        suffix = np.logaddexp.accumulate(values[:, ::-1], axis=1)[:, ::-1]
        twice = _partner_scores(gl[..., 0], gl[..., 2], candidates)
        prefix = np.full_like(twice, -np.inf)
        for i in range(k):
            other = np.logaddexp(prefix, suffix[:, i+1])
            single = math.log(2.) + lp[i] + other
            changed = np.logaddexp(single, 2*lp[i] + twice)
            score = np.logaddexp(changed, intact[i, :, None]).sum(0)
            top = float(score.max())
            if top > best + _tie(top):
                j = np.flatnonzero(score >= top - _tie(top))[0]
                best = top
                winner = i, candidates[j]
            np.logaddexp(prefix, values[:, i], out=prefix)
    return winner


class _Search:
    """Block-local panels, scalar results and transient sample scores.

    A bounded number of starts, edits, phase rewires and births per count plus
    one linear neighborhood at the best count. Each candidate costs O(TNLK²)
    for T frequency iterations. No candidate retains diploid scratch.
    Only the current inspection can own an N × L × K detailed result.
    """

    def __init__(self, block, mass, limit, context):
        self.block, self.mass = block, mass
        self.limit, self.context = limit, context
        self.length = block.observed.shape[1]
        self.prior = _CohortPrior(block, context)
        self.visited = {}
        self.offered = {}
        self.inspected = self.details = None
        self.by_count = np.full(limit + 1, -np.inf)
        self.omitted = {}

    def omit(self, cause, size):
        if size:
            self.omitted[cause] = self.omitted.get(cause, 0) + size

    def _admit(self, panel):
        panel = _canonical(panel, self.length)
        k = len(panel)
        if k > self.limit:
            self.omit("count bound", 1)
            return None
        if self.block.row_room is not None and k > self.block.row_room:
            raise LargerPanel(k)
        return panel

    def evaluate(self, panel, origin):
        panel = self._admit(panel)
        if panel is None:
            return None
        return self._rank(panel, origin)

    def _rank(self, panel, origin):
        key = panel.tobytes()
        if key not in self.visited:
            result = _propose(self.block, panel, self.mass, self.prior, origin)
            self.visited[key] = result
            k = len(panel)
            self.by_count[k] = max(self.by_count[k], result.objective)
        return self.visited[key]

    def offer(self, starts, *, training=()):
        """Every supplied alternative reaches the full fit, even if rediscovered."""
        def add(panel, origin):
            panel = self._admit(panel)
            if panel is not None:
                self.offered.setdefault(panel.tobytes(), (panel, origin))
            return panel

        for panel in starts:
            add(panel, "supplied")
        if self.context is not None and self.context.covered:
            add(self.context.starts, "context")
        # Removing the validation samples can change several rows together.
        # Give every tied training leader the same ordinary refinement on
        # the full cohort. The training scores contribute no evidence.
        for panel in training:
            seed = add(panel, "training")
            if seed is not None:
                self.refine(self._rank(seed, "training"))

    def inspect(self, candidate):
        # Adjacent edit and exchange comparisons often inspect
        # the same immutable fit. Keep at most one detailed result and
        # drop it before requesting the next one.
        if candidate is not self.inspected:
            self.details = None
            self.details = _inspect(self.block, candidate.panel, candidate.frequency, self.mass)
            self.inspected = candidate
        return self.details

    def refine(self, candidate):
        """Iterate coordinate edits and two-row within-block phase rewires to convergence."""
        for _ in range(_MAX_REFINE):
            panel = candidate.panel
            detail = self.inspect(candidate)
            odds = detail.log_odds.sum(axis=0).T + prior_odds(panel, self.prior)
            gain = (1 - 2 * panel) * odds
            improve = gain > _ROUNDING
            changed = None
            if improve.any():
                joint = self.evaluate(panel ^ improve, "joint edit")
                if joint is not None and joint.objective > candidate.objective + _tie(candidate.objective):
                    changed = joint
                else:
                    trials = [joint] if joint is not None else []
                    if int(improve.any(axis=1).sum()) > 1:
                        row_gains = np.where(improve, gain, 0.0).sum(axis=1)
                        r_best = int(np.argmax(row_gains))
                        one_row = panel.copy()
                        one_row[r_best] ^= improve[r_best]
                        row_trial = self.evaluate(one_row, "row edit")
                        if row_trial is not None:
                            trials.append(row_trial)
                    best = gain.max()
                    tied = np.flatnonzero(gain >= best - _tie(best))
                    self.omit("tied edit", len(tied) - 1)
                    single = panel.copy()
                    single.flat[tied[0]] ^= 1
                    trial = self.evaluate(single, "single edit")
                    if trial is not None:
                        trials.append(trial)
                    if trials:
                        best_trial = max(trials, key=lambda c: c.objective)
                        if best_trial.objective > candidate.objective + _tie(candidate.objective):
                            changed = best_trial
            if changed is None and len(panel) >= 2:
                rewired = []
                for proposal, origin in _phase_rewire_candidates(panel, detail, self.block.copying[0]):
                    res = self.evaluate(proposal, origin)
                    if res is not None:
                        rewired.append(res)
                if rewired:
                    best_rw = max(rewired, key=lambda c: c.objective)
                    if best_rw.objective > candidate.objective + _tie(candidate.objective):
                        changed = best_rw
            if changed is None:
                break
            candidate = changed
        else:
            self.omit("unexplored edit continuation", 1)
        return candidate

    @cached_property
    def birth_cells(self):
        return _birth_cells(self.block.copying[0])

    def births(self, candidate):
        return _proposals(self.block.copying[0], self.block.observed, self.birth_cells, candidate,
                          self.inspect(candidate), self.prior.base_odds, self.omit)

    def expand(self, candidate):
        """Nominate one generation of distinct residual sequences."""
        trials = []
        if len(candidate.panel) < self.limit:
            for row in self.births(candidate):
                kind = "residual pair" if row.ndim == 2 else "residual"
                trial = self.evaluate(np.vstack((candidate.panel, row)), kind)
                if trial is not None:
                    trials.append(trial)
        return trials

    def revisit(self, starts):
        """Challenge the supplied local frontier with the chromosome start.

        Every supplied panel reaches the full fit. Explore one more
        generation from their leading sequence to catch a row missed on
        both flanks. A second feedback round has its own updated evidence.
        """
        self.offer(starts)
        leaders = [self._rank(panel, source) for panel, source in self.offered.values()]
        trial = self.refine(max(leaders, key=lambda c: c.objective))
        additions = self.expand(trial)
        if additions:
            self.refine(max(additions, key=lambda c: c.objective))
        return "one residual expansion"

    def grow(self, starts):
        # The pooled homozygote contrast and strongest single-sample
        # homozygote seed are complementary views of the same data.
        table = self.block.copying[0]
        contrast = np.maximum(table[..., 2], _FLOOR) - np.maximum(table[..., 0], _FLOOR)
        strength = np.abs(contrast).sum(axis=1)
        self.evaluate((contrast.sum(axis=0) > 0)[None], "pooled")
        self.evaluate((contrast[np.argmax(strength)] > 0)[None], "observed")
        active = self.block.observed.any(axis=1)
        if active.sum() >= 2:
            self.evaluate(_shared_rows(np.maximum(table[..., :3], _FLOOR), active), "shared")
        self.offer(starts)
        for panel, origin in self.offered.values():
            self._rank(panel, origin)

        # When supplied starts already populate a contiguous frontier through a
        # higher peak count, begin expansion one count below that peak rather than
        # re-birthing every suboptimal lower count from scratch.
        peak = float(self.by_count.max())
        frontier_start = (
            max(1, int(np.flatnonzero(self.by_count >= peak - _tie(peak))[0]) - 1)
            if math.isfinite(peak)
            else 1
        )

        # A bad intermediate count is not a veto on a correlated pair of
        # births. Look through a second non-improving count, then expose
        # any further counts as unvisited rather than certifying them.
        stop = "count bound"
        for k in range(1, self.limit + 1):
            if k < frontier_start and k + 1 <= self.limit and math.isfinite(float(self.by_count[k + 1])):
                continue
            group = [x for x in self.visited.values() if len(x.panel) == k]
            if not group:
                # A joint proposal can skip this count.
                if any(len(x.panel) > k for x in self.visited.values()):
                    continue
                stop = "no distinct residual"
                break
            candidate = self.refine(max(group, key=lambda x: x.objective))
            if k == self.limit:
                break
            if k > 2 and max(self.by_count[k-1:k+1]) < max(self.by_count[:k-1]):
                stop = "no improvement over two counts"
                break
            self.expand(candidate)
        return stop

    def neighbors(self):
        """Compare deaths and nearest-row merges once.

        A merge pools the conditional allele evidence of both rows.
        Comparing a death separately allows the panel to keep either
        sequence intact. All such proposals re-enter the same objective.
        """
        best = max(self.visited.values(), key=lambda x: x.objective)
        panel = best.panel
        if len(panel) == 1:
            return
        detail = self.inspect(best)
        odds = detail.log_odds.sum(axis=0).T
        mosaic, omitted = _pooled_change(panel, detail.copies)
        del detail
        self.omit("tied endpoint changes", omitted)
        if mosaic is not None:
            self.evaluate(np.vstack((panel, mosaic)), "shared change")
        distance = _distances(panel)
        for i in range(len(panel)):
            reduced = np.delete(panel, i, axis=0)
            self.evaluate(reduced, "death")
            tied = np.flatnonzero(distance[i] == distance[i].min())
            self.omit("tied nearest merges", len(tied) - 1)
            j = tied[0]
            combined = odds[i] + odds[j]
            reduced[j - int(j > i)] = np.where(np.abs(combined) <= _ROUNDING, panel[j], combined > 0)
            self.evaluate(reduced, "merge")

    def exchanges(self):
        """Test split and phase alternatives on the resulting dictionary.

        A whole-row change can be disfavored when only some carriers
        require a different allele. For each row, nominate its strongest
        positive site under a half intact, half toggled sample mixture.
        The mixture is only a screen. Fit the proposed distinct extra
        row and its frequency with the ordinary path likelihood.

        A difference can also belong to the opposite homologue. Move
        the edits of a closest pair x,y to each other partner z.
        Minimizing squared dosage error between x+z and y+w gives
        w=clip(x+z−y,0,1). This simply takes x where x and y differ,
        and z elsewhere. Score retaining z and merging it away.
        """
        best = max(self.visited.values(), key=lambda x: x.objective)
        panel = best.panel
        for i, _, tied in _split_seeds(panel, self.inspect(best)):
            self.omit("tied split", len(tied) - 1)
            row = panel[i].copy()
            row[tied[0]] ^= 1
            self.evaluate(np.vstack((panel, row)), "split")

        if len(panel) < 3:
            return
        distance = _distances(panel)
        a, b = np.unravel_index(np.argmin(distance), distance.shape)
        self.omit("tied exchange edges", int((distance == distance[a, b]).sum()) // 2 - 1)
        for x, y in ((a, b), (b, a)):
            edits = panel[x] != panel[y]
            for z in range(len(panel)):
                if z == x or z == y:
                    continue
                changed = panel.copy()
                changed[x] = np.where(edits, panel[x], panel[z])
                self.evaluate(changed, "exchange")
                self.evaluate(np.delete(changed, z, axis=0), "exchange merge")

    def finish(self, stop):
        for c in _contenders(self.visited.values(), self.by_count):
            self.offered.setdefault(c.panel.tobytes(), (c.panel, c.origin))
        screened = self.visited.keys() - self.offered.keys()
        bank = {row.tobytes() for c in self.visited.values() for row in c.panel}
        self.visited.clear()
        self.inspected = self.details = None
        self.by_count.fill(-np.inf)
        ordered = []

        def profile(panel, origin):
            candidate = _score(self.block, panel, self.mass, self.prior, origin)
            k = len(panel)
            self.by_count[k] = max(self.by_count[k], candidate.objective)
            ordered.append(candidate)

        for panel, origin in self.offered.values():
            profile(panel, origin)

        # Revisit promising rows that never coexisted with the fitted
        # winner. A new sequence can replace a row or coexist with it.
        # Neither trial reuses the screening likelihood or starts a cycle.
        def rank(candidate):
            return -candidate.objective, candidate.panel.tobytes()

        leader = min(ordered, key=rank)
        choice = _replacement(self.block.copying[0], leader, self.mass, bank)
        if choice is not None:
            i, row = choice
            changed = leader.panel.copy()
            changed[i] = row
            for alternative in (changed, np.vstack((leader.panel, row))):
                panel = self._admit(alternative)
                if panel is not None and panel.tobytes() not in self.offered:
                    screened.discard(panel.tobytes())
                    profile(panel, "row replacement" if len(panel) == len(changed) else "row addition")
        self.omit("nomination only", len(screened))
        self.omit("unvisited counts", int(np.isneginf(self.by_count[1:]).sum()))
        ordered.sort(key=rank)
        top = ordered[0].objective
        tied = sum(top - x.objective <= _tie(top) for x in ordered)
        return PanelSearch(tuple(ordered), self.by_count, tied, tuple(self.omitted.items()), len(ordered), stop)


def search_panel(block: LocalBlock, *, max_founders, mass, starts=(), context=None, discovery=None,
                 feedback=False):
    """Search one canonical, active discovery projection.

    starts are competing binary K × L panels including the incumbent.
    Context supplies outside-only row probabilities and optional concrete
    templates. The caller schedules independent blocks, and block.map_work
    divides the copying calculations into sample batches. One writer owns
    the archive. Evolving a panel depends on the preceding fit.
    With discovery nominations, compare them under the pooled mass to
    the training starts and their refinements in the same full fit.
    """
    if max_founders < 1:
        raise ValueError("need a positive founder count bound")
    if not np.any(block.observed):
        raise ValueError("search requires observed cells on the active projection")
    search = _Search(block, mass, max_founders, context)
    if feedback:
        stop = search.revisit(starts)
    elif discovery is not None:
        search.offer(discovery, training=starts)
        stop = "discovery nominations"
    else:
        stop = search.grow(starts)
        search.neighbors()
        search.exchanges()
        search.refine(max(search.visited.values(), key=lambda c: c.objective))
    return search.finish(stop)
