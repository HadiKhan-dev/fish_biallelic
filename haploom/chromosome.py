"""Chromosome-wide founder paths on the retained observation axis.

A local occurrence identifies a proposed source row. Only a carrier-backed
call is released, and two component IDs do not imply a correspondence.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from . import path_data, path_search
from .scenario import DEFAULT_FEEDBACK_ROUNDS

if TYPE_CHECKING:
    from .local_release import LocalRelease


# Bits of Component.origin. An observed carrier used by a conditional
# refit is not an independent external witness for local selection.
LOCAL, REFIT, REPLACED, FILLED, SPLIT, EXTERNAL = 1, 2, 4, 8, 16, 32


@dataclass(frozen=True)
class _Selected:
    """One replacement for the information supplied by a local fit."""

    calls: np.ndarray
    alt_probability: np.ndarray
    row_orientation: np.ndarray
    orientation_groups: np.ndarray
    failure_probability: np.ndarray
    latent: np.ndarray | None = None
    consensus_alt_probability: np.ndarray | None = None
    witness: np.ndarray | None = None
    leader: int = 0

    @property
    def calibrated_alt_probability(self):
        from .local_release import _calibrated

        return _calibrated(self.alt_probability, self.failure_probability)


@dataclass(frozen=True, kw_only=True)
class LocalRows(_Selected):
    """One block's final row axis shared by the winner and all rivals.

    Each row has one original selected-row index or −1 for no unique
    match. Match complete candidate sequences including their latent
    bits. This association alone supplies no evidence for a call.
    Calls and conditional probabilities use the block's projected
    columns in retained order. Failure has just the column axis. For a
    tied dictionary the conditional probabilities belong to the scored
    leader. Calls and consensus_alt_probability retain common evidence.

    release is the complete local decision on its original axes. Its
    carrier diagnostics refer to the consensus on candidate zero, even
    if assembly scored a different leader with a different row count.
    leader and order index the corresponding scored candidate and rows.
    """

    block: int
    original: np.ndarray
    release: "LocalRelease"

    @property
    def order(self):
        if _leaders(self.release):
            return _order(self.release, self.leader)
        return np.arange(len(self.calls))


def _local_rows(block, initial, release=None, scored=None):
    """Keep one original reference only for a one-to-one sequence match."""
    candidates = getattr(getattr(initial, "search", None), "candidates", ())
    # Supplied calls alone cannot identify a missing allele.
    baseline = getattr(candidates[0], "panel", None) if candidates else None
    if release is None:
        return _resolve(block, np.arange(len(initial.calls)), initial, initial, baseline)
    left = initial.calls if baseline is None else baseline
    right = _latent(release, scored)
    words = np.vstack((left, right))
    _, labels, counts = np.unique(words, axis=0, return_inverse=True, return_counts=True)
    source = np.full(len(counts), -1, np.int64)
    source[labels[:len(left)]] = np.arange(len(left))
    new = labels[len(left):]
    original = np.where((counts[new] == 2) & np.all(right >= 0, axis=1), source[new], -1)
    return _resolve(block, original, release, scored, right)


def _latent(release, scored):
    return scored.latent if _leaders(release) else release.search.candidates[0].panel


def _resolve(block, original, release, scored, latent):
    return LocalRows(scored.calls, scored.alt_probability, scored.row_orientation,
                     scored.orientation_groups, scored.failure_probability, latent,
                     getattr(scored, "consensus_alt_probability", None), getattr(scored, "witness", None),
                     getattr(scored, "leader", 0), block=int(block), original=original, release=release)


@dataclass(frozen=True)
class Alternative:
    paths: np.ndarray
    frequency: np.ndarray
    score: float


@dataclass(frozen=True)
class Component:
    """Paths [K, bins] index the final local rows, as do all alternatives.

    blocks retains the source block ID of every bin, including repetitions.
    starts are offsets in indices, which points to retained site columns.
    A break names the first retained site of the new segment.
    reselections stores only changed blocks. origin [K, sites] records
    release support as a byte mask. Zero means withheld. LOCAL records
    an unchanged local allele, EXTERNAL a supplied witness for it. REFIT
    marks support from the conditional fit, optionally REPLACED, FILLED
    or SPLIT. A refit can agree with an already released local allele.
    """

    indices: np.ndarray
    blocks: np.ndarray
    starts: np.ndarray
    paths: np.ndarray
    frequency: np.ndarray
    calls: np.ndarray
    alt_probability: np.ndarray
    withheld: np.ndarray
    breaks: tuple[int, ...]
    alternatives: tuple[Alternative, ...]
    history: tuple[dict, ...]
    verified: bool
    identity_flags: tuple[tuple[int, int], ...] = ()
    reselections: tuple[LocalRows, ...] = ()
    origin: np.ndarray | None = None

    def local_rows(self, panels):
        """Resolve all bin labels using this contig's original ContigPanels.

        Return block ID → LocalRows. Unchanged blocks borrow the original
        selected arrays. Use the same mapping for every alternative.
        """
        changed = {item.block: item for item in self.reselections}
        return {i: changed[i] if i in changed else _local_rows(i, panels.blocks[i].selected)
                for i in dict.fromkeys(map(int, self.blocks))}


@dataclass(frozen=True)
class Segment:
    component: int
    indices: np.ndarray
    calls: np.ndarray


@dataclass(frozen=True)
class Assembly:
    components: tuple[Component, ...]
    segments: tuple[Segment, ...]


def kernel_tasks():
    from .kernels import _select

    return _select("assembly")


def _islands(blocks):
    """An observed sample can bridge a run of missing blocks.

    Sweep the interval from first through last observed block per sample.
    A nonzero span admits an attempted connection, never certifies it.
    """
    use = [i for i,b in enumerate(blocks) if b.selected is not None
           and len(b.indices) and len(b.selected.calls) and b.selected.has_depth.any()]
    if not use:
        return
    seen = np.stack([blocks[i].selected.has_depth for i in use], axis=1)
    seen = seen[seen.any(axis=1)]
    first = np.argmax(seen, axis=1)
    last = len(use)-1 - np.argmax(seen[:,::-1], axis=1)
    delta = np.bincount(first, minlength=len(use)) - np.bincount(last, minlength=len(use))
    start = 0
    for stop in np.flatnonzero(np.cumsum(delta) == 0) + 1:
        yield use[start:stop]
        start = stop


def _leaders(release):
    return release.search.candidates[:release.tied] if getattr(release, "tied", 1) > 1 else ()


def _incumbents(release):
    """Every previously selected complete panel competes on the new evidence.

    Public calls can contain abstentions. Only a stored complete hypothesis
    is a search start. The discovery frontier alone can miss training or
    refinement winners, even when the selected panel was unique.
    """
    search = getattr(release, "search", None)
    if search is not None:
        return sorted((c.panel for c in search.candidates[:search.tied]), key=_words)
    latent = getattr(release, "latent", None)
    return [] if latent is None else [latent]


def _words(panel):
    """Canonical sequence key for representation, independent of row order."""
    return sorted(row.tobytes() for row in panel)


def _sharing(grid, paths, p, **exclusion):
    """One-copy posterior divided by sqrt(prior), in local coordinates.

    An unassigned copy gives an independent draw, no linkage evidence.
    Different dictionaries need no row matching for this comparison.
    """
    from .path_sum import analyze

    result = analyze(*grid.args(paths, p), map_work=grid.map_work, posterior=not exclusion, **exclusion)
    pair = result.cavity if exclusion else result.posterior
    carrier = path_search._carrier(pair)
    return (carrier[..., :-1] + carrier[..., -1:] * p) / np.sqrt(p)


def _compatibility(x, y):
    """Relative evidence for the same pair sharing inside and outside.

    X_i X_j' compares one common draw to independent draws outside the
    target. Y is its counterpart inside. Average the product over distinct
    people and divide by the product of both averages. Contract the two
    Grams before summing, removing self pairs. Average over target bins.
    This compares proposals and never enters the chromosome likelihood.
    """
    def moments(z):
        diagonal = (z*z).sum(axis=2)
        return diagonal, (z.sum(axis=0)**2).sum(axis=1) - diagonal.sum(axis=0)

    xx, a = moments(x)
    yy, b = moments(y)
    xy = np.einsum("nbi,nbj->bij", x, y)
    joint = (xy*xy).sum(axis=(1, 2)) - (xx*yy).sum(axis=0)
    ratio = np.ones_like(a)
    np.divide(len(x)*(len(x)-1)*np.maximum(joint, 0.), a*b, out=ratio, where=(a > 0) & (b > 0))
    return float(ratio.mean())


def _exterior(data, blocks, tied, morgans, mass, map_work):
    """Hold out every tied block from the seed, including its row count."""
    from .path_refit import _guards

    pilot = list(blocks)
    for i in tied:
        p = np.full((1, len(blocks[i].indices)), .5)
        off = _Selected(np.full(p.shape, -1, np.int8), p, p, np.zeros(p.shape, np.int64), np.ones(p.shape[1]))
        pilot[i] = replace(blocks[i], selected=off)
    grid = path_search.prepare(data, pilot, morgans, mass, map_work)
    # A fair repeated bit still predicts homozygosity. Omit the evidence
    # explicitly before seeding on the other blocks.
    for i in tied:
        a, z = grid.spans[i]
        target = slice(grid.offsets[a], grid.offsets[z])
        grid.pair[:, target] = 0.
        grid.transfer[:, target] = -np.log(2.)
    paths = path_search.seed(grid)
    p = np.full(paths.shape[1], 1./paths.shape[1])
    indices = np.concatenate([b.indices for b in blocks])
    guards = _guards(data.bp[indices], data.reach_bp, grid)
    return grid.spans, _sharing(grid, paths, p, spans=grid.spans, guards=guards)


def _consensus(release, chosen):
    """Reindex shared words and the exchangeable remainder for publication."""
    from .local_release import _calibrated, _classes

    groups, count, _ = _classes(_leaders(release))
    shape = (count, release.calls.shape[1])
    first, target = groups[0], groups[chosen]
    low, high = np.ones(shape, np.int8), np.full(shape, -1, np.int8)
    np.minimum.at(low, first, release.calls)
    np.maximum.at(high, first, release.calls)
    calls = np.where(low == high, low, -1)
    witness = np.ones(shape, bool)
    np.logical_and.at(witness, first, release.witness)
    # Use the least confident common direction. An absent class or
    # disagreement carries neither an observed call nor an orientation.
    p = release.marginal_alt(calibrated=False)
    left, right = np.ones(shape), np.zeros(shape)
    np.minimum.at(left, first, p)
    np.maximum.at(right, first, p)
    consensus = np.where(left > right, .5, np.where(left > .5, left, np.minimum(right, .5)))
    # The scored leader can have a different number of named rows.
    alt = _calibrated(consensus[target], release.failure_probability)
    return calls[target], alt, witness[target] & (calls[target] >= 0)


def _order(release, chosen):
    return np.lexsort(release.search.candidates[chosen].panel.T[::-1])


def _representative(release, chosen):
    """Resolve the scored view of a local decision, including on reopen."""
    if not _leaders(release):
        return release
    calls, consensus, witness = _consensus(release, chosen)
    order = _order(release, chosen)
    panel = release.search.candidates[chosen].panel
    alt, orientation, groups = release.tied_evidence[chosen]
    return _Selected(calls[order], alt[order], orientation[order], groups[order],
                     release.failure_probability, panel[order], consensus[order], witness[order], chosen)


def _condition(data, blocks, source, morgans, mass, map_work):
    """Profile one complete graded dictionary per block for all comparisons.

    Conditional leaders preserve repeated alleles, shared sign reversals
    and carrier information lost in the public consensus. No Cartesian
    product of tied dictionaries is fitted. Record the full comparisons
    omitted even when one exterior proposal is clearly preferred.
    """
    from .local_release import predictions

    tied = [i for i, block in enumerate(blocks) if _leaders(block.selected)]
    if not tied:
        return blocks, []
    spans, outside = _exterior(data, blocks, tied, morgans, mass, map_work)
    scored, events = list(blocks), []
    for i in tied:
        block = blocks[i]
        release = block.selected
        a, z = spans[i]
        ratios, rows = [], []
        for candidate, p, keep, group in predictions(release):
            row = _Selected(candidate.panel, p, keep, group, release.failure_probability, candidate.panel)
            grid = path_search.prepare(data, [replace(block, selected=row)], morgans, mass, map_work)
            labels = np.broadcast_to(np.arange(len(p)), (z-a, len(p)))
            inside = _sharing(grid, labels, candidate.frequency)
            ratios.append(_compatibility(outside[:, a:z], inside))
            rows.append(row)
            del grid
        # The canonical word order supplies a representative on a tie,
        # never a witness for its phase or a preference in the score.
        threshold = max(ratios)*np.exp(-path_search._SCORE_TOLERANCE)
        equal = [j for j, ratio in enumerate(ratios) if ratio >= threshold]
        chosen = min(equal, key=lambda j: _words(rows[j].latent))
        scored[i] = replace(block, selected=_representative(release, chosen))
        events.append(dict(operation="leader", block=int(source[i]), score_ratios=ratios, selected=chosen,
                           tied=len(equal), omitted=len(rows)-1,
                           count_ambiguous=len({len(r.calls) for r in rows}) > 1))
    return scored, events


def _content(blocks, grid, paths, *, origin=None):
    """Project calls and predictive probabilities without filling a missing call."""
    width = sum(len(b.indices) for b in blocks)
    calls = np.empty((paths.shape[1], width), np.int8)
    alt = np.empty_like(calls, dtype=np.float64)
    for block,(a,b) in zip(blocks, grid.spans, strict=True):
        start = grid.starts[a]
        length = len(block.indices)
        columns = np.arange(length)
        count = np.diff(np.r_[grid.starts[a:b]-start, length])
        row = np.repeat(paths[a:b], count, axis=0).T
        out = slice(start, start+length)
        release = block.selected
        calls[:,out] = release.calls[row,columns]
        if origin is not None and getattr(release, "witness", None) is not None:
            origin[:,out] = EXTERNAL * release.witness[row,columns]
        consensus = getattr(release, "consensus_alt_probability", None)
        if consensus is None:
            p = release.calibrated_alt_probability[row,columns]
            keep = release.row_orientation[row,columns]
            alt[:,out] = keep*p + (1.-keep)*(1.-p)
        else:
            alt[:,out] = consensus[row,columns]
    return calls, alt


def _unchanged(left, right):
    """Stop only when the observations will meet the same scoring inputs.

    Use the project's probability tolerance for rounding in equivalent
    reductions. Keep the existing row order and exact stored values on
    a numerically unchanged block, even if another block needs a pass.
    """
    def close(x, y):
        return np.allclose(x, y, rtol=1e-9, atol=1e-10)

    before, after = _leaders(left), _leaders(right)
    if len(before) != len(after):
        return False
    for i, (x, y) in enumerate(zip(before, after)):
        p, keep, group = left.tied_evidence[i]
        q, orient, other = right.tied_evidence[i]
        if not (np.array_equal(x.panel, y.panel) and np.array_equal(group, other)
                and close(x.frequency, y.frequency) and close(p, q) and close(keep, orient)):
            return False
    return (np.array_equal(left.calls, right.calls)
            and np.array_equal(left.orientation_groups, right.orientation_groups)
            and all(close(getattr(left, field), getattr(right, field))
                    for field in ("alt_probability", "row_orientation", "failure_probability")))


def _reselect(data, blocks, grid, panel, update, *, row_room, scored, selection_maps=None):
    """Rerun local selection using conditional rows only as search starts.

    Flank-derived starts already saw the target observations. They can
    nominate an arrangement, but cannot corroborate a bit in that same
    block. The pooled local search also nominates residual sequences
    from the observations, including a row missed on both flanks.
    """
    from .local import LargerPanel, LocalResult, _frontier, _release
    from .local_release import _calibrated

    # Nested native sample work needs an independent executor. A direct
    # caller with a single map can distribute blocks without nesting it.
    block_map, sample_map = selection_maps or (grid.map_work, map)
    _, starts = _content(scored, grid, panel.paths)
    np.copyto(starts, update.calls, where=update.calls >= 0)

    def select(item):
        i, block = item
        sites = block.indices
        pos = grid.starts[grid.spans[i,0]]
        templates = starts[:,pos:pos+len(sites)]
        target = data.block(sites, sample_map, row_room)
        swapped = None if data.swapped is None else data.swapped[sites]
        # A search restart cannot settle an existing tie just by losing
        # the competing starts. All compete on the same observations.
        seeds = _incumbents(block.selected)
        # Reconsider the same per-count starts used by local selection.
        # Rescore them, never add their earlier objectives to this fit.
        if block.initial is not None:
            seeds.extend(_frontier(block.initial.search))
        try:
            raw = _release(target, swapped, data.outlier, grid.mass, starts=(templates, *seeds),
                           feedback=True)
        except LargerPanel as need:
            # A reservation request reaches the owner after every outstanding
            # tile finishes. Do not release the shared inputs any earlier.
            return need.args[0]
        if raw is None:
            return block
        failure = block.selected.failure_probability
        row = replace(raw, calibrated_alt_probability=_calibrated(raw.alt_probability, failure),
                      failure_probability=failure)
        if _unchanged(block.selected, row):
            return block
        return LocalResult(block.start,block.stop,sites,block.initial,row)

    revised = list(block_map(select, list(enumerate(blocks))))
    needed = max((size for size in revised if isinstance(size,int)), default=0)
    if needed:
        raise LargerPanel(needed)
    changes = sum(a is not b for a,b in zip(blocks,revised,strict=True))
    return revised, changes


def _disputed_sites(blocks, grid, paths, rivals, intervals, calls):
    """Withhold only actual content disagreements among tied assignments.

    A change in multiplicity identifies the affected aliases. The rows
    present only on the other side are the possible replacements. A
    column shared by all replacements is unaffected by the choice.
    """
    conflict = np.zeros_like(calls, dtype=bool)
    bins = np.repeat(np.arange(len(blocks)), np.diff(grid.spans).ravel())
    axis = np.concatenate([b.indices for b in blocks])
    for event in intervals:
        if event["kind"] != "content":
            continue
        a = np.searchsorted(axis, event["first"])
        b = np.searchsorted(axis, event["last"], side="right")
        t = np.searchsorted(grid.starts, a)
        x, y = paths[t], rivals[event["alternative"]].paths[t]
        more = np.bincount(y, minlength=grid.rows[t]) > np.bincount(x, minlength=grid.rows[t])
        block = bins[t]
        first = a-grid.starts[grid.spans[block,0]]
        replacement = blocks[block].selected.calls[more,first:first+b-a]
        for row in event["rows"]:
            conflict[row,a:b] |= (replacement != calls[row,a:b]).any(axis=0)
    return conflict


def _assemble(data, blocks, source, morgans, mass, map_work, rounds, *, row_room=None, selection_maps=None):
    from . import path_calibration, path_identity, path_refit

    indices = np.concatenate([b.indices for b in blocks])
    proposals = blocks
    trace = []

    def prepare():
        current, leaders = _condition(data, proposals, source, morgans, mass, map_work)
        grid = path_search.prepare(data, current, morgans, mass, map_work)
        return current, leaders, grid

    # First repair the input before estimating discordance. Otherwise
    # an incorrect incoming word can discredit its own replacement.
    # Every further selection and the final fit use that one estimate.
    current, leaders, grid = prepare()
    iteration = 0
    while iteration < rounds:
        guide = path_refit.feedback(data, current, grid, grid.initial, map_work=map_work)
        selected, changes = _reselect(data, proposals, grid, grid.initial, guide,
                                      row_room=row_room, scored=current,
                                      selection_maps=selection_maps)
        del guide
        trace.append(dict(operation="selection", iteration=iteration, changed=changes,
                          proposed_count=len(grid.initial.frequency), converged=grid.initial.converged))
        if changes:
            trace.extend(dict(row, iteration=iteration) for row in leaders)
            proposals = selected
            del grid, current
            current, leaders, grid = prepare()
        iteration += 1
        if iteration == 1:
            adjusted, event = path_calibration.calibrate(data, current, grid, indices)
            trace.append(dict(event, iteration=iteration))
            if adjusted is not data:
                data = adjusted
                del grid, current
                current, leaders, grid = prepare()
                continue
        if not changes:
            break

    # Always search the final dictionary, including after convergence.
    panel, events, rivals = path_search.reconstruct(grid, current, data, morgans, row_room)
    events.extend(leaders)
    trace.extend(dict(row, iteration=iteration) for row in events)
    revised, comparison = path_refit.challenge(data, current, grid, panel, map_work=map_work)
    trace.append(dict(comparison, iteration=iteration))
    paths = panel.paths
    origin = np.zeros_like(revised.calls, dtype=np.uint8)
    calls, alt = _content(current, grid, paths, origin=origin)
    # The original individual releases remain in the discovery product.
    # Only carrier-supported updates can supply an allele in this product.
    supported = revised.calls >= 0
    changed = supported & (calls != revised.calls)
    filled = changed & (calls < 0)
    replaced = changed & (calls >= 0)
    origin[calls >= 0] |= LOCAL
    origin[supported] |= REFIT
    origin[filled] = REFIT | FILLED
    origin[replaced] = REFIT | REPLACED
    origin[supported & revised.split] |= SPLIT
    trace.append(dict(operation="refit", observed=int(supported.sum()),
                      filled=int(filled.sum()), replaced=int(replaced.sum()),
                      split=int(revised.split.sum())))
    calls[supported] = revised.calls[supported]
    alt[supported] = revised.alt_probability[supported]
    link = path_identity.identity(grid, panel, rivals, indices)
    trace.append(dict(operation="identity", intervals=link.intervals))
    withheld = (calls < 0).astype(np.uint8)
    conflict = _disputed_sites(current, grid, paths, rivals, link.intervals, calls)
    withheld[conflict] |= 2
    # A shared local placeholder cannot supply a bit to a path whose
    # own carrier evidence remains ambiguous after conditioning.
    withheld[revised.disputed] |= 4
    alt[revised.disputed] = revised.alt_probability[revised.disputed]
    alt[conflict] = .5
    calls[withheld != 0] = -1
    origin[withheld != 0] = 0
    reselections = tuple(_local_rows(index, old.selected, proposed.selected, scored.selected)
                         for index, old, proposed, scored in zip(source, blocks, proposals, current, strict=True)
                         if scored is not old)
    bins = np.repeat(source, np.diff(grid.spans).ravel())
    alternatives = tuple(Alternative(p.paths.T.copy(), p.frequency, p.score) for p in rivals)
    gaps = [panel.score-r.score for r in rivals if r.paths.shape == paths.shape]
    gaps.extend(gap for _, gap in panel.tied_origins)
    margin = min(gaps, default=None)
    count_tie = any(h.get("count_margin") is not None and
                    abs(h["count_margin"]) <= path_search._SCORE_TOLERANCE for h in events)
    count_tie |= any(row["count_ambiguous"] for row in leaders)
    omissions = path_search.omissions(events)
    verified = panel.converged and not omissions
    trace.append(dict(operation="decision", margin=margin, count_ambiguous=count_tie,
                      omissions=omissions, unresolved=not verified or count_tie or bool(link.flags)))
    return Component(indices,bins,grid.starts,paths.T.copy(),panel.frequency,calls,alt,
                     withheld,link.breaks,alternatives,tuple(trace),verified,link.flags,
                     reselections, origin)


def assemble(log_gl, background, observed, bp, gaps, panels, *, depth, outlier,
             sharing=None, heterozygote_skew=None, swapped=None, feedback_rounds=DEFAULT_FEEDBACK_ROUNDS,
             map_work=map, progress=None, row_room=None, selection_maps=None):
    """Infer chromosome components from founder GLs and discovery panels.

    The founder evidence already incorporates quality. Gaps are adjacent
    Morgan distances between retained positions, including skipped sites.
    """
    from .scenario import _normalize_feedback_rounds

    rounds = _normalize_feedback_rounds(feedback_rounds)
    if rounds == "auto":
        rounds = 2
    morgans = np.r_[0., np.cumsum(gaps, dtype=np.float64)]
    if len(gaps) != max(0, len(bp)-1) or np.any(np.asarray(gaps)<0) or not np.isfinite(morgans).all():
        raise ValueError("expected adjacent nonnegative Morgan distances")
    groups = tuple(_islands(panels.blocks))
    if not groups:
        return Assembly((), ())
    selected = np.zeros(len(bp), dtype=bool)
    for group in groups:
        for i in group:
            selected[panels.blocks[i].indices] = True
    data = path_data.prepare_data(log_gl, background, observed & selected, bp, depth=depth,
                                  outlier=outlier, sharing=sharing, map_work=map_work,
                                  heterozygote_skew=heterozygote_skew, swapped=swapped, gaps=np.asarray(gaps))
    prior = () if progress is None else progress.components
    components = list(prior)
    for group in groups[len(prior):]:
        blocks = [panels.blocks[j] for j in group]
        result = _assemble(data, blocks, group, morgans, panels.mass, map_work, rounds,
                           row_room=row_room, selection_maps=selection_maps)
        if progress is not None:
            progress.append(result)
        components.append(result)
    return release(tuple(components))


def workspace(panels, samples, sites, gaps, *, row_room=None, path_room=0):
    """Return shared bytes, ordinary lane bytes and peak reselection sites.

    Account for packed emissions, simultaneous predictions from both
    directions, a transient local tile, observation evidence, records
    and search. Reserve on the actual map and local dimensions.
    """
    from .local import ARCHIVE_BYTES
    from .path_sum import scratch_bytes

    pos = np.r_[0., np.cumsum(gaps, dtype=np.float64)]
    retained = peak = scratch = longest = 0
    for group in _islands(panels.blocks):
        bins = pairs = largest = width = length = leader_bytes = span = 0
        for index in group:
            block = panels.blocks[index]
            leaders = _leaders(block.selected)
            widest = max((len(c.panel) for c in leaders), default=len(block.selected.calls))
            leader_bytes = max(leader_bytes, 8*sum(c.panel.size for c in leaders))
            m = max(widest, row_room or 0)+1
            if row_room:
                longest = max(longest, len(block.indices))
            _, cuts = path_search._boundaries(pos, block.indices)
            b = len(cuts)-1
            bins += b
            pairs += b*m*m
            largest = max(largest, b*m*m)
            width = max(width, m)
            length += len(block.indices)
            span = max(span, len(block.indices))
        # The chromosome can have more distinct paths than any local
        # dictionary. Count the unknown homologue once in either case.
        width = max(width, path_room+1)
        # Per-bin per-pair identity intervals and retained search rivals.
        retained += length*width*64 + 1024*bins*width**2 + (64 << 10)
        # One two-channel transfer and its single-bin projection.
        # During packing allow the largest transfer and its projection
        # intermediates. A fitted candidate can coexist with the two
        # flanks or with a two-channel revision. Its transfers and one
        # scale per sample and bin are released before the next fit.
        # Two additional log scales stay with the active ordered flanks.
        # During nomination the packed fit is gone. Its two pair planes
        # instead hold the private left and right matrices across cuts.
        # Per-slice contractions are included in cut scratch below.
        # The search alone retains a centered copy of both channels
        # and a shift per sample and bin. It ends before allele revision.
        state = samples*(3*pairs + max(6*largest, 2*pairs + bins*(4*width**2 + 4)))
        # The final local fit stays with each completed component. One
        # preceding pass can coexist while feedback runs. Count two
        # per-sample flags and a score per possible copy count separately.
        archive = 0
        if row_room:
            archive = ARCHIVE_BYTES*length*row_room**2 + len(group)*(2*samples + 8*(2*samples+1))
            retained += archive
        peak = max(peak, archive + leader_bytes
                   + 8*(state + 16*length*width + 6*samples*width**2 + 8*bins*width**2))
        # Directed incoming and outgoing pair mass, gathered transfer,
        # temporary contraction and per-sample cycle products.
        cut = 8*(8*samples*width**2 + 16*samples*width + 8*width**2)
        # Eight directional partner sums and six partial log values
        # per named row. The extra slot covers the one diagonal vector.
        novelty = 8*(span*(14*width + 64) + samples*width + width**2 + 3*width)
        tract = 8*((6*bins+12)*width**2 + 8*bins*width)
        scratch = max(scratch, cut, tract, novelty, scratch_bytes(bins, width, swaps=True) + 32*samples*width)
    # Keep the original normalized evidence for the next island.
    # Calibration can also hold a corrected response, its marker rate
    # and one site-by-library array for estimates across the component.
    # Centered redraws use a tile of 8,192 cells or one whole column.
    cell_bytes = 48
    if row_room:
        cell_bytes += 48
        scratch = max(scratch, max(8192, samples)*256)
    return (peak + retained + samples*sites*cell_bytes + (8 << 20),
            max(scratch, sites*512, 2 << 20), longest)


def release(components):
    """Derive public segment views from exactly the same accepted paths."""
    segments = []
    for i,result in enumerate(components):
        at = np.searchsorted(result.indices, result.breaks)
        for a,b in zip(np.r_[0,at], np.r_[at, len(result.indices)], strict=True):
            segments.append(Segment(i, result.indices[a:b], result.calls[:,a:b]))
    return Assembly(tuple(components), tuple(segments))
