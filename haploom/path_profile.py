"""Compare whole founder panels on their original local evidence.

One shared recombinant can be transmitted many times. It occupies a
single additional slot. Keep each proposed founder intact while testing
that shared history, including a junction inside a bin.
"""

from dataclasses import replace

import numpy as np

from . import path_novelty, path_revision, path_search


def _histories(grid, blocks, roster, evidence, rates):
    donors, groups = path_novelty.descriptors(blocks, grid, roster.paths)
    return path_novelty.histories(evidence, donors, groups, rates, grid.map_work)


def _owners(grid, blocks, data, gaps, high, low):
    """Predict the history of each emitted copy under the smaller roster."""
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)
    evidence = path_novelty.conditional(data, blocks, grid, high)
    return _histories(grid, blocks, low, evidence, rates)[0]


def assignments(grid, blocks, data, gaps, source, candidates):
    """Which K intact founders can explain these K+1 transmissions?

    The nominated set supplies the same possible recombinants to both
    proposals. A shared descendant may copy any of their K founders.
    Its donor sum is relative to its rendered emissions, charged once
    for the shared event. Profile over distinct extra sequences including
    no change. Each fit uses all carriers and the same frequency prior.
    """
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN*gaps)
    template = path_search.fit(grid, source.paths)
    evidence = path_novelty.conditional(data, blocks, grid, template)
    bins = np.repeat(np.arange(len(grid.rows)), np.diff(np.r_[grid.starts, len(gaps)+1]))
    empty = np.zeros((len(template.frequency), len(bins)), np.int8)

    def score(roster):
        intact = path_search.fit(grid, roster.paths)
        best = path_search._roster_score(grid, intact)
        prior = path_search._path_prior(grid, roster.paths) + path_search._shared_labels(grid, roster.paths)[0]
        assignment, mass, _ = _histories(grid, blocks, roster, evidence, rates)
        known = set(path_search._signature(roster.paths))
        words = roster.paths[bins]
        seen = set()
        # On equal spellings the largest donor adjustment dominates.
        for h in np.argsort(-mass):
            if template.paths[:, h].tobytes() in known:
                continue
            extra = roster.paths[bins, assignment[:, h]]
            key = extra.tobytes()
            if key in seen or np.any(np.all(words == extra[:, None], axis=0)):
                continue
            seen.add(key)
            paths = np.column_stack((roster.paths, extra[grid.starts]))
            candidate = replace(template, paths=paths)
            view = path_revision._compose(data, blocks, grid, candidate, (empty, empty.view(bool)),
                                           spelling=np.column_stack((words, extra)))
            fitted = path_search.fit(view, paths)
            del view
            # Replace the fitted roster prior. The extra inherited
            # sequence already has a law and is not another founder.
            read = fitted.score - path_search._path_prior(grid, paths)
            best = max(best, read + prior + mass[h])
        return float(best)

    return [score(p) for p in candidates]


def compare(grid, blocks, data, gaps, first, second, history, rivals):
    """Resolve two starts using the same score used within each search.

    The observations belong to the same fitted dictionaries. Releasing
    alleles separately for each rival before this contest would let a
    roster change that evidence. Refit alleles once after owner selection.
    """
    tolerance = path_search._SCORE_TOLERANCE
    same = len(first.frequency) == len(second.frequency)
    evidence = {}
    gain = path_search._roster_score(grid, second) - path_search._roster_score(grid, first)
    if not same:
        from .path_shadow import compare as contrast

        high, low = sorted((first, second), key=lambda p: -len(p.frequency))
        margin, private = path_search._separation(grid, blocks, data, gaps, high, low)
        total = gain if high is second else -gain
        gain = margin if high is second else -margin
        evidence = path_search._count_evidence(high, low, margin, private, gain=total)
        # Preserve the independent decomposition of count and sequence
        # evidence. It can disclose ambiguity but contributes no extra vote.
        result = contrast(grid, blocks, data, gaps, high, low, _owners(grid, blocks, data, gaps, high, low))
        evidence.update(sequence_margin=result.sequence, stationary_margin=result.total,
                        code=result.code, sequence_conflict=result.conflict,
                        count_ambiguous=result.ambiguous or abs(margin) <= tolerance,
                        changed_sites=result.changed_sites, changed_slots=result.changed_slots,
                        reused_slots=result.reused_slots, joint_omission_range=result.omission_range,
                        same_width_converged=result.converged)
    accepted = gain > tolerance
    history.append(path_search._record(second, "parent comparison", accepted, gain=gain,
                                        unedited=second.score-first.score, **evidence))
    winner, other = (second, first) if accepted else (first, second)
    # Preserve raw fits for a different-width transmission. Only peers
    # at this same count share the final comparison's score scale.
    winner = replace(winner, first_rival=len(rivals))
    if same:
        other = replace(other, score=winner.score-abs(gain))
    rivals.append(other)
    return winner, None
