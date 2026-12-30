"""Shared founder-bit evidence and the local panel handed to assembly.

A call can be withheld even when a bit is needed for scoring. Compare
two panels differing in the same founder bit in all its copies and
samples, conditional on row identity, other bits and fitted frequencies.
Context changes the row prior once, never the observations.
"""

import math
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from numba import njit
from numba.extending import register_jitable
from scipy.special import expit, logsumexp

from .local import WITHHOLD, LargerPanel, LocalBlock, archive_rows
from .local_copy import REDRAWS_PER_MORGAN, _component_gains, copying
from .local_search import PanelSearch, _loss_mask, _word_mass, component_odds, prior_odds
from .observation_law import CopySupport, copy_support

# Keep round-off near zero out of discrete carrier and polarity decisions.
_ROUNDING = 1.e-10


@dataclass(frozen=True)
class LocalContext:
    """A supplied, target-excluded assembly prediction for one local block.

    Templates [T,L] contain complete 0/1 starts. Only independently
    released cells (witness [T,L]) can supply their predicted ALT
    probabilities. Completion bits and cells inferred using this block's
    reads must have witness=False. The caller must omit the whole target
    from the external fit. A repeated label shares its donor's total
    weight. Input weights [T] are normalized, not additional observations.

    gap is the gap in Morgans from the predictive context, including zero
    for a plateau, or None for missing coverage. Changed context replaces
    the previous context. Always re-score the original local observations.
    """

    templates: np.ndarray
    alt_probability: np.ndarray
    witness: np.ndarray
    weights: np.ndarray
    gap: float | None
    # Search may recode the columns. Keep each input probability on
    # its original scale and invert only the sign of its log odds.
    _flip: np.ndarray | bool = False

    def __post_init__(self):
        h, p, mask, w = self.templates, self.alt_probability, self.witness, self.weights
        if (h.ndim != 2 or p.shape != h.shape or mask.shape != h.shape or mask.dtype.kind != "b"
                or not np.all((h == 0) | (h == 1)) or not np.all((0 <= p) & (p <= 1))
                or np.any(mask & ((2 * h.astype(float) - 1) * (p - .5) <= 0))):
            raise ValueError("expected binary starts and matching released external probabilities")
        if (w.shape != (len(h),) or np.any(w < 0.) or not math.isfinite(w.sum())
                or (len(h) and not w.sum() > 0)
                or self.gap is not None and not 0 <= self.gap < math.inf):
            raise ValueError("expected positive total template mass and a nonnegative Morgan gap")

    @property
    def covered(self):
        return self.gap is not None and bool(np.any(self.witness & (self.weights > 0)[:, None]))

    @property
    def starts(self):
        return self.templates[self.weights > 0].astype(np.int8) ^ self._flip

    @cached_property
    def _donors(self):
        # Conditional on reaching the block without a redraw, draw one
        # donor for the entire row. A redraw draws an unclaimed fair row.
        # Round endpoints inward by the smallest complement representable
        # at both poles. No external call is infallible.
        p = np.where(self.witness, np.asarray(self.alt_probability, float), .5)
        eps = np.spacing(.5)
        p = np.clip(p, eps, 1. - eps)
        logits = np.log(p) - np.log1p(-p)
        odds = np.vstack((np.where(self._flip, -logits, logits), np.zeros(p.shape[1])))
        distance = REDRAWS_PER_MORGAN * self.gap
        weights = np.asarray(self.weights, float)
        weights = np.r_[weights/weights.sum() * math.exp(-distance), -math.expm1(-distance)]
        with np.errstate(divide="ignore"):
            offsets = np.log(weights) - np.logaddexp(0., odds).sum(axis=1)
        return odds, offsets

    def log_mass(self, panel):
        """Log F(h) per row, summing over mutually exclusive templates."""
        if not self.covered:
            return np.full(len(panel), -panel.shape[1] * math.log(2))
        return _word_mass(panel, *self._donors)

    def log_overlap(self, alt):
        """Log normalizer of the outside templates times one cohort law.

        For each donor the sum over sequences factors over sites. Offsets
        include every donor REF probability and the donor's mixture mass.
        """
        odds, offsets = self._donors
        overlap = np.log((1.-alt) + alt*np.exp(odds)).sum(axis=1)
        return float(logsumexp(offsets + overlap))

    def flip_log_mass(self, panel):
        """Log F after each one-bit change."""
        if not self.covered:
            return np.full(panel.shape, -panel.shape[1] * math.log(2))
        return _word_mass(panel, *self._donors, flip=True)

    def support(self, panel):
        """Probability the outside donor independently released this bit.

        Remove the bit from the donor assignment itself. Otherwise a
        matching completion could break a tie between conflicting donors.
        """
        if not self.covered:
            return np.zeros(panel.shape)
        odds, offsets = self._donors
        joint = panel @ odds.T + offsets
        posterior = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
        # Unwitnessed cells have zero odds on the log scale. Dividing
        # by the predicted bit probability removes it from membership.
        alt, ref = 1. + np.exp(-odds), 1. + np.exp(odds)
        match = np.where(panel, posterior @ ((odds > 0.) * alt),
                         posterior @ ((odds < 0.) * ref))
        total = np.where(panel, posterior @ alt, posterior @ ref)
        return match / total


def _orient(p, keep):
    """Mix the printed and jointly reversed orientations of a site."""
    return keep * p + (1. - keep) * (1. - p)


@njit(cache=True, nogil=True)
def _phase_tree(log_odds, panel, exposed):
    """Nominate nested reversals in O(NLK²) from common bit responses.

    For two likelihoods the fraction of the larger that distinguishes
    them is 1−exp(−|d|). Attribute to a pair only the response shared
    by both rows. Normalize the signed overlap by the geometric mean
    of the two response totals. This keeps a strong independent anchor
    from swallowing a whole cluster on a single equal-strength bridge.
    Edge weights rank challenges. Actual support comes from copying.
    """
    n, length, k = log_odds.shape
    tree = np.empty((length, k-1, 2), np.int64)
    members = np.zeros((length, k-1, k), np.bool_)
    active = np.zeros((length, k-1), np.bool_)
    different = np.zeros((k, k), np.int64)
    for i in range(k):
        for j in range(i):
            for t in range(length):
                different[i, j] += exposed[t] and panel[i, t] != panel[j, t]

    for t in range(length):
        weight = np.zeros((k, k))
        response = np.empty(k)
        marginal = np.zeros(k)
        for sample in range(n):
            d = log_odds[sample, t]
            for i in range(k):
                response[i] = -math.expm1(-abs(d[i]))
                marginal[i] += response[i]
                for j in range(i):
                    common = min(response[i], response[j])
                    if common > 0.:
                        weight[i, j] += math.copysign(common, d[i])
                        weight[j, i] += math.copysign(common, d[j])

        # Prim's maximum spanning tree preserves the components at
        # every positive level of the complete graph. Collapse ties
        # below so the ordering of equal edges cannot choose a cut.
        links = np.empty((k-1, 2), np.int64)
        strength = np.empty(k-1)
        nearest = np.zeros(k, np.int64)
        best = np.full(k, -1.)
        i = 0
        for r in range(k-1):
            best[i] = -2.
            for j in range(k):
                w = min(abs(weight[i, j]), abs(weight[j, i]))
                # w is bounded by either marginal. Discard numerical
                # cancellation before dividing by a small total.
                if w > _ROUNDING:
                    w /= math.sqrt(marginal[i])*math.sqrt(marginal[j])
                else:
                    w = 0.
                if best[j] >= -1. and w > best[j]:
                    nearest[j], best[j] = i, w
            i = np.argmax(best)
            links[r, 0], links[r, 1] = nearest[i], i
            strength[r] = best[i]

        # On the exposed sites a reversal can merely reorder rows.
        # Within each class identical except for t, preserve counts.
        keys = np.arange(k)
        for i in range(k):
            for j in range(i):
                if different[i, j] == int(panel[i, t] != panel[j, t]):
                    keys[i] = j
                    break
        order = np.argsort(strength)[::-1]
        roots = np.arange(k)
        imbalance = np.empty(k, np.int64)
        for r in range(k-1):
            edge = order[r]
            left = roots[links[edge, 0]]
            right = roots[links[edge, 1]]
            tree[t, r, 0], tree[t, r, 1] = left, right
            for child in (left, right):
                if child >= k and strength[order[child-k]] <= strength[edge] + _ROUNDING:
                    active[t, child-k] = False
            imbalance.fill(0)
            for i in range(k):
                if roots[i] == left or roots[i] == right:
                    roots[i] = k+r
                    members[t, r, i] = True
                    imbalance[keys[i]] += 2*panel[i, t] - 1
            active[t, r] = strength[edge] > _ROUNDING and np.any(imbalance)
    return tree, members, active


def _group_minimum(values, groups):
    index = groups, np.arange(groups.shape[1])
    result = np.ones_like(values)
    np.minimum.at(result, index, values)
    return result[index]


def _polarity(block, candidate, mass, log_odds, exposed, context):
    """Keep the strongest challenge to each printed bit.

    Every nested reversal challenges all its rows, even when a smaller
    reversal fits better on some of them. Rank by positive support for
    keeping the printed direction. Equally unsupported directions share
    the broadest challenge. A better reversal defeats the printed
    direction but cannot establish its opposite against joint rivals.
    """
    h = np.require(candidate.panel, np.int8, ("C", "W"))
    tree, members, active = _phase_tree(log_odds, h, exposed)
    groups = np.broadcast_to(np.arange(len(h), dtype=np.int32)[:, None], h.shape).copy()
    best = np.full(h.shape, np.inf)
    if active.any():
        # The ordering of a read within one molecule does not name
        # the two copies across independent molecules. A joint sign
        # needs a dosage anchor or independent outside evidence. Keep
        # the ordered likelihood for estimating the individual bits.
        anchor = replace(block, heterozygote_skew=None, persistence=None)
        gain = _component_gains(anchor, h, candidate.frequency, mass, tree)
        odds = component_odds(h, members, context) - gain.sum(axis=0)
        for i in range(len(h)-1):
            rows = members[:, i].T
            score = np.maximum(odds[:, i], 0.)
            take = rows & active[:, i] & np.isfinite(score) & (score <= best + _ROUNDING)
            np.copyto(best, score, where=take)
            # A nested group moves together. Name the newly joined rows
            # by their own first member to avoid merging distinct signs.
            np.copyto(groups, take.argmax(axis=0).astype(np.int32), where=take)
    return expit(best), groups


@dataclass(frozen=True)
class LocalRelease:
    """One block on the input discovery axes, no ownership of the sample GLs.

    search retains the alternative hypotheses, including the latent winner.
    Calls are 0/1 or −1 withheld. Both ALT probabilities, support counts,
    expected favourable carriers and flags are [K,L] on winner rows.
    ALT probabilities are conditional on the printed orientation. The
    row_orientation [K,L] uses the weakest support for the printed
    direction among nominated group reversals touching each row. The
    determining reversal can include other rows with stronger challenges
    of their own. Reverse copies together within each reported group.
    Taking two marginal probabilities independently
    would turn an unresolved heterozygote into a fair draw.
    Raw local calls are retained when assembly receives the recalibrated
    confidence. failure_probability [L] is the posterior probability of
    one fair named-row redraw. The calibrated ALT marginal includes
    its row's share of this event. A joint readout must use the original
    conditional ALT and apply the one-row event only once. Unknown
    slots [N] are the maximum observed MAP counts (two without depth).
    exposure instead aggregates posterior expectations over covered copies.
    For multiple leaders, tied_evidence stores each one's conditional
    ALT, polarity and groups [K_i,L] in search order. A single leader's
    evidence is already in the reported arrays. Use predictions() to
    integrate the candidates before averaging dosage probabilities.
    """

    search: PanelSearch
    calls: np.ndarray
    alt_probability: np.ndarray
    calibrated_alt_probability: np.ndarray
    failure_probability: np.ndarray
    row_orientation: np.ndarray
    orientation_groups: np.ndarray
    supporters: np.ndarray
    carrier_mass: np.ndarray
    unseen: np.ndarray
    agreement: np.ndarray
    witness: np.ndarray
    has_depth: np.ndarray
    unknown_slots: np.ndarray
    exposure: CopySupport
    margin: float
    count_margin: float
    tied_evidence: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] = ()

    @property
    def orientation_probability(self):
        """Lowest orientation support in each column, for site reports."""
        if not len(self.calls):
            return np.full(self.calls.shape[1], .5)
        return self.row_orientation.min(axis=0)

    @property
    def unknown_copies(self):
        return self.exposure.unexplained

    @property
    def copies(self):
        return self.exposure.copies

    @property
    def tied(self):
        return self.search.tied

    def marginal_alt(self, *, calibrated=True):
        """Marginal ALT probability per founder cell, for single-bit decisions."""
        p = self.calibrated_alt_probability if calibrated else self.alt_probability
        return _orient(p, self.row_orientation)


def _classes(ties):
    """Exact shared rows, then one exchangeable class for unmatched rows.

    Do not select one of multiple unidentifiable alignments. In the
    residual class every unmatched row of every tie must agree to make
    a call. An absent class in any alternative cannot support a call.
    """
    if len(ties) == 1:
        return (np.arange(len(ties[0].panel)),), len(ties[0].panel), False
    words = [tuple(row.tobytes() for row in np.packbits(t.panel, axis=1)) for t in ties]
    shared = set(words[0]).intersection(*words[1:])
    ids = {x: i + 1 for i, x in enumerate(shared)}
    groups = tuple(np.array([ids.get(x, 0) for x in group]) for group in words)
    return groups, len(shared) + 1, any(len(g) == len(shared) for g in groups)


def _archive_room(search, width):
    """Smallest reservation covering this release's retained array bytes.

    Per representative cell count calls, two ALT arrays, orientation
    weight and group, supporters, mass and three flags (44 bytes).
    The controller already charges the per-sample flags and per-count
    scores separately, even when only one site is available.
    Only multiple tied leaders need additional predictive arrays.
    The controller reserves ARCHIVE_BYTES per squared row and projected site
    for each pass. Its capacity can grow beyond the biological count.
    """
    size = 8*width
    size += 44 * search.candidates[0].panel.size
    for i, c in enumerate(search.candidates):
        size += c.panel.nbytes + c.frequency.nbytes
        if i < search.tied:
            size += c.panel.size  # One boolean loss mask per leader.
            if search.tied > 1:
                size += 20 * c.panel.size
    return archive_rows(size, width)


def release(block: LocalBlock, search: PanelSearch, mass, *, context=None, unoriented=None):
    """Release only supported alleles common to every tied explanation.

    Each favourable sample votes once when more likely than not to
    carry the row. Two observations guard against one aberrant sample.
    Fractional favourable carrier mass can establish the same exposure.
    An outside-only witness must have majority assignment without this
    bit. The same conditional confidence requirement applies in all cases.
    A site with no orientation in the observations remains symmetric
    unless the external evidence independently distinguishes the alleles.
    """
    n, length = block.observed.shape
    ties = search.candidates[:search.tied]
    depth = block.observed.any(axis=1)
    if not ties:
        shape = (0, length)
        flags = np.empty(shape, bool)
        p = np.empty(shape)
        return LocalRelease(search, np.empty(shape, np.int8), p, p, np.zeros(length), p, np.empty(shape, np.int32),
                            np.empty(shape, np.int32), p, flags, flags, flags, depth,
                            np.full(n, 2, np.int8), CopySupport(0., 0), math.inf, math.inf)

    if block.row_room is not None:
        needed = _archive_room(search, length)
        if needed > block.row_room:
            raise LargerPanel(needed)
    groups, size, unmatched = _classes(ties)
    shape = size, length
    lower, upper = np.ones(shape), np.zeros(shape)
    votes, carrier_mass = np.full(shape, n, np.int32), np.full(shape, float(n))
    minimum, maximum = np.ones(shape, np.int8), np.zeros(shape, np.int8)
    unseen, witness = np.zeros(shape, bool), np.ones(shape, bool)
    orientation = np.ones(shape)
    slots = np.where(depth, 0, 2).astype(np.int8)
    exposed = []
    evidence = []
    candidates = list(search.candidates)
    for i, (candidate, group) in enumerate(zip(ties, groups, strict=True)):
        h = candidate.panel
        fit = copying(block, h, candidate.frequency, mass, details=True)
        loss = _loss_mask(h, fit)
        candidates[i] = replace(candidate, loss_ambiguous=loss)
        d = fit.log_odds.transpose(0, 2, 1)
        carriers = fit.carrier.transpose(0, 2, 1)
        informative = (np.abs(d) > _ROUNDING) & block.observed[:, None]
        responsive = informative & (carriers > _ROUNDING)
        favour = responsive & ((d > 0) == h)
        count = np.sum(favour & (carriers > .5 + _ROUNDING), axis=0)
        support = np.sum(carriers, axis=0, where=favour)
        unobserved = ~np.any(informative, axis=0)
        external = (context.support(h) > .5 + _ROUNDING if context is not None
                    else np.zeros(h.shape, bool))
        # The cohort helped choose the dictionary. Counting that same
        # frequency as a witness can release an allele on nearly flat AD.
        p = expit(d.sum(axis=0) + prior_odds(h, context))
        p[unobserved & ~external] = .5
        keep, components = _polarity(block, candidate, mass, fit.log_odds,
                                     np.any(~unobserved | external, axis=0), context)
        if candidate is ties[0]:
            winner_groups = components
        np.minimum.at(orientation, group, keep)
        if len(h) == 1 and unoriented is not None:
            p[unoriented[None, :] & ~external] = .5
        p[loss] = .5
        # A label can disagree across tied panels while their two-copy
        # dosage agrees. Keep that dependence before taking consensus.
        if len(ties) > 1:
            evidence.append((p, keep, components))

        # One pass per tied model. Retain no diploid table per candidate.
        np.minimum.at(lower, group, p)
        np.maximum.at(upper, group, p)
        np.minimum.at(minimum, group, h)
        np.maximum.at(maximum, group, h)
        np.minimum.at(votes, group, count)
        np.minimum.at(carrier_mass, group, support)
        np.logical_or.at(unseen, group, unobserved)
        np.logical_and.at(witness, group, external)
        exposed.append(copy_support(fit.copies[..., -1], block.observed))
        u = fit.unknown_probability
        # Conservative MAP ties. A sample without depth has no assigned copy.
        winners = u >= u.max(axis=-1, keepdims=True) - _ROUNDING
        absent = 2 - winners[..., ::-1].argmax(axis=-1)
        slots = np.maximum(slots, np.max(absent, where=block.observed, initial=0, axis=1)).astype(np.int8)

    agreement = minimum == maximum
    if unmatched:
        agreement[0] = False
    # Use the least confident common polarity, never confidence supplied
    # only by choosing the printed representative of a tied set.
    p = np.where(lower > .5, lower, np.where(upper < .5, upper, .5))
    p[~agreement] = .5
    witness &= agreement
    supported = (votes >= 2) | (carrier_mass >= 2 - _ROUNDING) | witness
    # Approximate the within-orientation uncertainty by the same bit
    # error on either orientation. A better supported reversal is a
    # challenge to the printed assignment, never a second vote for it.
    index = groups[0]
    orientation = _group_minimum(orientation[index], winner_groups)
    retain = _orient(np.where(minimum, p, 1 - p)[index], orientation)
    confident = (orientation > .5) & (retain >= 1 - WITHHOLD)
    calls = np.where(supported[index] & confident, minimum[index], -1).astype(np.int8)
    exposure = CopySupport(math.fsum(x.unexplained for x in exposed) / len(ties), exposed[0].copies)
    best = search.candidates[0].objective
    margin = best - search.candidates[1].objective if len(search.candidates) > 1 else math.inf
    alternative = search.by_count.copy()
    alternative[len(ties[0].panel)] = -math.inf
    p = p[index]
    search = replace(search, candidates=tuple(candidates))
    return LocalRelease(search, calls, p, p, np.zeros(length), orientation, winner_groups, votes[index],
                        carrier_mass[index], unseen[index], agreement[index], witness[index], depth, slots, exposure,
                        float(margin), float(best - alternative.max(initial=-math.inf)), tuple(evidence))


@dataclass(frozen=True)
class CalibrationTerms:
    """One disjoint validation fold, in input marker order.

    failure_log_ratio compares one fair redraw of a shared named bit
    with the training panel. The two models use identical copying paths,
    carrier evidence and group polarities outside that replacement.
    """

    failure_log_ratio: np.ndarray
    observed: int


@dataclass(frozen=True)
class Calibration:
    """Incidence of one uncertain named row, pooled within one contig."""

    failure_rate: float
    observed: int
    sites: int


@register_jitable(inline="always")
def redraw_share(failure, k):
    """Chance that a particular named row in a nonempty panel is redrawn.

    Sample one label uniformly. A repeated copy shares the affected bit.
    Two different named labels each have this chance, mutually exclusively.
    """
    return failure / k


def _calibrated(p, failure):
    if not len(p):
        return p
    share = redraw_share(failure, len(p))
    return (1.-share)*p + .5*share


def predictions(training: LocalRelease, *, calibration: Calibration | None = None):
    """Yield each leader with conditional ALT, polarity and group IDs [K_i,L].

    With calibration, return the single-bit probability averaged over
    which row was affected, using this leader's own K. For joint dosage
    calculations take raw values and integrate the shared event once.
    """
    ties = training.search.candidates[:training.tied]
    evidence = training.tied_evidence
    if len(ties) == 1:
        evidence = ((training.alt_probability, training.row_orientation, training.orientation_groups),)
    for candidate, (p, keep, groups) in zip(ties, evidence, strict=True):
        if calibration is not None:
            p = _calibrated(p, training.failure_probability)
        yield candidate, p, keep, groups


def _row_models(logs, probability, orientation):
    """Integrate the held carriers' shared bit and polarity, then its label.

    Conditional on each label in turn, the held samples share its final
    allele and the reversal of its group. Other bits are marginalized
    locally. This projects the joint law, including when the focal row
    is weakly represented. Both models use the same projection.
    """
    with np.errstate(divide="ignore"):
        ref, alt = np.log1p(-probability.T), np.log(probability.T)
        keep, flip = np.log(orientation.T), np.log1p(-orientation.T)
    a, b = logs[:, :, 0, 0], logs[:, :, 0, 1]
    c, d = logs[:, :, 1, 0], logs[:, :, 1, 1]
    panel = np.logaddexp(keep + np.logaddexp(a + ref, b + alt),
                         flip + np.logaddexp(c + alt, d + ref))
    fair = np.logaddexp(keep + np.logaddexp(a, b), flip + np.logaddexp(c, d))
    return (logsumexp(panel, axis=1) - math.log(len(probability)),
            logsumexp(fair, axis=1) - math.log(2*len(probability)))


def forecasts(training: LocalRelease):
    """Only the conditional predictions needed to validate each tied leader."""
    return tuple((c.panel, c.frequency, p, keep, groups) for c, p, keep, groups in predictions(training))


def heldout(forecast, test: LocalBlock, mass) -> CalibrationTerms:
    """Evaluate a single uncertain row against the same concrete contexts.

    The event redraws a bit once for all carriers. Likelihoods, not
    ratios, are averaged across tied panels before the contrast.
    """
    length = test.observed.shape[1]
    if not forecast or not test.observed.any():
        return CalibrationTerms(np.zeros(length), 0)
    panel = np.full(length, -math.inf)
    fair = np.full(length, -math.inf)
    for word, frequency, p, orientation, groups in forecast:
        fit = copying(test, word, frequency, mass, details=True,
                      probability=p, orientation=orientation, groups=groups, calibration=True)
        first, second = _row_models(fit.row_log_likelihood, p, orientation)
        panel = np.logaddexp(panel, first)
        fair = np.logaddexp(fair, second)
        del fit
    # Both models can have zero support for incompatible exact calls.
    # Such a site cannot distinguish their relative incidence.
    ratio = np.subtract(fair, panel, out=np.zeros(length), where=np.isfinite(fair))
    return CalibrationTerms(ratio, int(test.observed.sum()))


def _failure_rate(ratios):
    """Concave two-model mixture MLE on the held-out site log ratios."""
    with np.errstate(over="ignore"):
        if np.expm1(ratios).sum() <= 0.:
            return 0.
        if np.expm1(-ratios).sum() <= 0.:
            return 1.
    lo, hi = 0., 1.
    contrast = np.tanh(.5 * ratios)
    # A bisection interval narrower than the score round-off convention.
    while hi - lo > _ROUNDING:
        mid = (lo + hi) / 2.
        if np.sum(contrast / (1. + (2 * mid - 1.) * contrast)) > 0.:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.


def _failure_terms(terms, rate, width):
    # A block without a validation fold supplies no local evidence either
    # way. It retains the chromosome incidence, just like zero log odds.
    ratio = sum((term.failure_log_ratio for term in terms), start=np.zeros(width))
    if rate == 0. or rate == 1.:
        return np.full_like(ratio, rate)
    return expit(ratio + math.log(rate) - math.log1p(-rate))


def fit_calibration(terms_by_block) -> Calibration:
    """Pool the site log likelihood ratios on a single incidence scale."""
    ratios = []
    observed = 0
    for terms in terms_by_block:
        if terms:
            ratios.append(sum(term.failure_log_ratio for term in terms))
            observed += sum(term.observed for term in terms)
    sites = np.concatenate(ratios) if ratios else np.empty(0)
    supported = sites[np.abs(sites) > _ROUNDING]
    return Calibration(_failure_rate(supported), observed, len(supported))


def calibrate(raw: LocalRelease, terms, fit: Calibration) -> LocalRelease:
    """Transfer an event probability, never a row identity or a new call.

    The full panel can have a different number of rows. Shared signs
    remain conditional on their original probabilities.
    """
    failure = _failure_terms(terms, fit.failure_rate, raw.calls.shape[1])
    return replace(raw, calibrated_alt_probability=_calibrated(raw.alt_probability, failure),
                   failure_probability=failure)
