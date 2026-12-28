"""Compare possible biological founders on common transmitted histories.

For each proposed roster, allow its own chromosomes and the inherited
histories nominated by the wider search. Both are scored using the full
signed observations at one rendering, the same map and the same prior.
Profile the nominations. In particular they cannot vote independently.

The donor integral approximates changes around its rendering with the
pooled marker conditionals. The adjustment is relative to the rendered
emissions: an observation in the full fit must not pay a second time.
It is a composite score, not a calibrated probability of the count.
"""

from collections import Counter
from dataclasses import replace
from math import fsum, lgamma, log

import numpy as np

from . import path_novelty, path_refit, path_revision, path_search


def _draws(grid, blocks, data, gaps, larger, smaller):
    """One donor table at a time. Reuse descriptors for the competing roster."""
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)

    def prepare(panel):
        proposal, messages = path_refit._ordinary(data, blocks, grid, panel, grid.map_work, donors=True)
        evidence = path_novelty.conditional(data, blocks, grid, panel, messages=messages)
        return proposal, evidence

    base, low = prepare(smaller)
    donors, groups = low[1:3]
    direct = path_novelty.histories(low, donors, groups, rates, grid.map_work, trace=False)[2]
    del low
    upper, high = prepare(larger)
    other, mass, _ = path_novelty.histories(high, donors, groups, rates, grid.map_work)
    del donors, groups
    own = path_novelty.histories(high, high[1], high[2], rates, grid.map_work)
    return [(own, upper), ((other, mass, direct), base)]


def _inherited(data, blocks, grid, template, roster, assignment):
    """Revise one physical bit at a time for all its assigned descendants."""
    from .chromosome import _content

    length, m = assignment.shape
    bins = np.repeat(np.arange(len(grid.starts)), np.diff(np.r_[grid.starts, length]))
    words = roster.paths[bins[:, None], assignment]
    repeats = Counter(row.tobytes() for row in words.T)
    multiplicity = fsum(lgamma(n+1.) for n in repeats.values())
    del repeats, bins
    scratch = np.empty((len(grid.pair), len(grid.rows), m+1, m+1, 2))
    empty = np.zeros((m, length), np.int8)
    view = path_revision._compose(data, blocks, grid, template, (empty, empty.view(bool)),
                                  scratch, spelling=words)
    raw = path_search.fit(view, template.paths)
    fresh = path_refit._proposal(data, blocks, view, roster, grid.map_work, transmission=(raw, assignment))
    del view
    change = (fresh.calls >= 0) & (fresh.calls != _content(blocks, grid, roster.paths)[0])
    # All carriers of an edited owner share the same bit, even if that
    # owner appears on both homologues. A cut inside a bin does not reset
    # the read process or introduce a sample-specific crossover.
    edits = path_revision._edits(blocks, grid, roster, fresh, change)
    lifted = tuple(values[assignment.T, np.arange(length)] for values in edits)
    del edits, fresh, change
    if lifted[0].any():
        view = path_revision._compose(data, blocks, grid, template, lifted, scratch, empty, spelling=words)
        updated = path_search.fit(view, template.paths)
        if updated.score > raw.score:
            raw = updated
    return raw, multiplicity


def _price(grid, roster, fit, mass, repeat):
    """Put every rendering on the same read and owner scale.

    The fitted panel already charges the emitted count m. Replace only
    its named path prior. Use the same telescoping law for the number
    of owners, and count each unordered transmission set just once.
    """
    k = len(roster.frequency)
    owner = (path_search._path_prior(grid, roster.paths) + path_search._shared_labels(grid, roster.paths)[0]
             - log(k*(k+1.)))
    weight = owner + lgamma(len(fit.frequency)+1.) - repeat + fsum(mass)
    return replace(fit, score=fit.score - path_search._path_prior(grid, fit.paths) + weight)


def _mapped(grid, blocks, data, template, roster, assignment, mass):
    rendered, repeat = _inherited(data, blocks, grid, template, roster, assignment)
    return _price(grid, roster, rendered, mass, repeat)


def _profile(grid, blocks, data, template, roster, draws, proposal):
    """A new panel can nominate its own emissions before the transmission contest."""
    assignment, changes, intact = draws
    completion = path_refit._complete(data, blocks, grid, roster, grid.map_work, proposal)
    best = _price(grid, roster, completion[2], intact, 0.)
    values = [best.score]
    # An identity assignment has already had its marker and tract revision.
    if roster is not template or np.any(assignment != np.arange(len(roster.frequency))):
        copied = _mapped(grid, blocks, data, template, roster, assignment, changes)
        values.append(copied.score)
        if copied.score > best.score:
            best = copied
    return best, values, completion


def assignments(grid, blocks, data, gaps, source, candidates):
    """Which owners explain the chosen emissions?

    Once the transmitted chromosomes are fixed, every owner proposal
    must explain those same carriers. Allowing a separate direct frame
    per proposal can credit an extra crossover to only one candidate.
    Keep the fitted class score separate from these conditional gaps.
    """
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)
    template = path_search.fit(grid, source.paths)
    pooled, donors, emitted, support = path_novelty.conditional(data, blocks, grid, template)
    del donors, support
    evidence = pooled, None, emitted, None

    def score(roster):
        alleles, groups = path_novelty.descriptors(blocks, grid, roster.paths)
        owners, mass, _ = path_novelty.histories(evidence, alleles, groups, rates, grid.map_work)
        del alleles, groups
        return float(_mapped(grid, blocks, data, template, roster, owners, mass).score)

    return [score(p) for p in candidates]


def compare(grid, blocks, data, gaps, first, second, history, rivals):
    """Choose among distinct settled arrangements and keep their actual alternatives."""
    tolerance = path_search._SCORE_TOLERANCE
    candidates = (first, second)
    leading = max(range(2), key=lambda i: (len(candidates[i].frequency), candidates[i].score))
    template, other = candidates[leading], candidates[1-leading]
    plans = _draws(grid, blocks, data, gaps, template, other)
    # Consume each proposal once in caller order. Release its histories
    # and ordinary prediction before processing the second roster.
    if not leading:
        plans.reverse()
    offers = [_profile(grid, blocks, data, template, candidate, *plans.pop()) for candidate in candidates]
    left, right = (offer[0] for offer in offers)
    gain = float(right.score-left.score)
    accepted = gain > tolerance
    evidence = {}
    if len(first.frequency) != len(second.frequency):
        upper, lower = (right, left) if leading else (left, right)
        from .path_shadow import compare as separation

        # A reused sequence is compatible with both a genuine founder
        # and an inherited crossover. Disclose the independent-sequence
        # contrast without throwing away a supported transmission.
        richer, fewer = candidates[leading], candidates[1-leading]
        contrast = separation(grid, blocks, data, gaps, richer, fewer)
        evidence = path_search._count_evidence(upper, lower, upper.score-lower.score, None)
        evidence.update(sequence_margin=contrast.sequence, stationary_margin=contrast.total,
                        code=contrast.code, sequence_conflict=contrast.conflict,
                        count_ambiguous=contrast.ambiguous, changed_sites=contrast.changed_sites,
                        changed_slots=contrast.changed_slots, reused_slots=contrast.reused_slots,
                        joint_omission_range=contrast.omission_range, same_width_converged=contrast.converged)
    history.append(path_search._record(second, "parent comparison", accepted, gain=gain,
                                        unedited=second.score-first.score, emitted=len(template.frequency),
                                        profiles=[row[1] for row in offers], **evidence))
    index = int(accepted)
    winner, other = candidates[index], candidates[1-index]
    # The raw starts no longer measure the margin of this comparison.
    # A wider opponent can still nominate transmissions at its raw price.
    winner = replace(winner, first_rival=len(rivals))
    if len(winner.frequency) == len(other.frequency):
        other = replace(other, score=winner.score-abs(gain))
    rivals.append(other)
    return winner, offers[index][2]
