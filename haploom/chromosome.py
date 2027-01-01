"""Chromosome-wide founder paths on the retained observation axis.

A local occurrence identifies a proposed source row. Only a carrier-backed
call is released, and two component IDs do not imply a correspondence.
"""

from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from operator import call
from typing import TYPE_CHECKING

import numpy as np

from . import path_data, path_search
from .local import PanelRoom
from .local_release import BitEvidence
from .scenario import DEFAULT_FEEDBACK_ROUNDS

if TYPE_CHECKING:
    from .local_release import LocalRelease


# Bits of Component.origin. An observed carrier used by a conditional
# refit is not an independent external witness for local selection.
LOCAL, REFIT, REPLACED, FILLED, SPLIT, EXTERNAL = 1, 2, 4, 8, 16, 32


@dataclass(frozen=True)
class _Selected(BitEvidence):
    """One replacement for the information supplied by a local fit."""

    calls: np.ndarray
    bit_log_odds: np.ndarray
    orientation_log_odds: np.ndarray
    orientation_groups: np.ndarray
    failure_probability: np.ndarray
    latent: np.ndarray | None = None
    consensus_alt_probability: np.ndarray | None = None
    witness: np.ndarray | None = None
    leader: int = 0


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
    return LocalRows(scored.calls, scored.bit_log_odds, scored.orientation_log_odds,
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


def _incumbents(release, swapped):
    """Every previously selected complete panel competes on the new evidence.

    Public calls can contain abstentions. Only a stored complete hypothesis
    is a search start. The discovery frontier alone can miss training or
    refinement winners, even when the selected panel was unique.
    """
    search = getattr(release, "search", None)
    if search is not None:
        return sorted((c.panel for c in search.candidates[:search.tied]),
                      key=lambda panel: _words(panel, swapped))
    latent = getattr(release, "latent", None)
    return [] if latent is None else [latent]


def _words(panel, swapped):
    """Canonical physical alleles for a tie, independent of coding and row order."""
    if swapped is not None:
        panel = panel ^ swapped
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


def _exterior(data, blocks, tied, morgans, mass, map_work, cuts=None):
    """Hold out every tied block from the seed, including its row count."""
    from .path_refit import _guards

    if cuts is None:
        cuts = path_search.partition(morgans, blocks, map_work)
    pilot = list(blocks)
    for i in tied:
        p = np.zeros((1, len(blocks[i].indices)))
        off = _Selected(np.full(p.shape, -1, np.int8), p, p, np.zeros(p.shape, np.int64), np.ones(p.shape[1]))
        pilot[i] = replace(blocks[i], selected=off)
    grid = path_search.prepare(data, pilot, morgans, mass, map_work, cuts)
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


def _condition(data, blocks, source, morgans, mass, map_work, cuts):
    """Profile one complete graded dictionary per block for all comparisons.

    Conditional leaders preserve repeated alleles, shared sign reversals
    and carrier information lost in the public consensus. No Cartesian
    product of tied dictionaries is fitted. Record the full comparisons
    omitted even when one exterior proposal is clearly preferred.
    """
    from .local_release import leader_odds

    tied = [i for i, block in enumerate(blocks) if _leaders(block.selected)]
    if not tied:
        return blocks, []
    spans, outside = _exterior(data, blocks, tied, morgans, mass, map_work, cuts)
    scored, events = list(blocks), []
    for i in tied:
        block = blocks[i]
        release = block.selected
        a, z = spans[i]
        ratios, rows = [], []
        for candidate, p, keep, group in leader_odds(release):
            row = _Selected(candidate.panel, p, keep, group, release.failure_probability, candidate.panel)
            grid = path_search.prepare(data, [replace(block, selected=row)], morgans, mass,
                                       map_work, (cuts[i],))
            labels = np.broadcast_to(np.arange(len(p)), (z-a, len(p)))
            inside = _sharing(grid, labels, candidate.frequency)
            ratios.append(_compatibility(outside[:, a:z], inside))
            rows.append(row)
            del grid
        # The canonical word order supplies a representative on a tie,
        # never a witness for its phase or a preference in the score.
        threshold = max(ratios)*np.exp(-path_search._SCORE_TOLERANCE)
        equal = [j for j, ratio in enumerate(ratios) if ratio >= threshold]
        swapped = None if data.swapped is None else data.swapped[block.indices]
        chosen = min(equal, key=lambda j: _words(rows[j].latent, swapped))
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


def _change(left, right):
    """Stop only when the observations will meet the same scoring inputs.

    Use the project's probability tolerance for rounding in equivalent
    reductions. Keep the existing row order and exact stored values on
    a numerically unchanged block, even if another block needs a pass.
    """
    def close(x, y):
        return np.allclose(x, y, rtol=1e-9, atol=1e-10)

    before, after = _leaders(left), _leaders(right)
    if len(before) != len(after):
        return "ties"
    for i, (x, y) in enumerate(zip(before, after)):
        p, keep, group = left.tied_evidence[i]
        q, orient, other = right.tied_evidence[i]
        if not np.array_equal(x.panel, y.panel):
            return "candidate"
        if not np.array_equal(group, other):
            return "orientation"
        if not (close(x.frequency, y.frequency) and close(p, q) and close(keep, orient)):
            return "probability"
    if not np.array_equal(left.calls, right.calls):
        return "count" if len(left.calls) != len(right.calls) else "calls"
    if not np.array_equal(left.orientation_groups, right.orientation_groups):
        return "orientation"
    for field in ("bit_log_odds", "orientation_log_odds", "failure_probability"):
        if not close(getattr(left, field), getattr(right, field)):
            return "probability"
    return None


def _reselect(data, blocks, grid, panel, update, *, row_room, scored, selection_maps=None):
    """Rerun local selection using conditional rows only as search starts.

    Flank-derived starts already saw the target observations. They can
    nominate an arrangement, but cannot corroborate a bit in that same
    block. The pooled local search also nominates residual sequences
    from the observations, including a row missed on both flanks.
    """
    from .local import _frontier, _release

    # Nested native sample work needs an independent executor. A direct
    # caller with a single map can distribute blocks without nesting it.
    block_map, sample_map, execute = selection_maps or (grid.map_work, map, call)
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
        seeds = _incumbents(block.selected, swapped)
        # Reconsider the same per-count starts used by local selection.
        # Rescore them, never add their earlier objectives to this fit.
        if block.initial is not None:
            seeds.extend(_frontier(block.initial.search))
        # Let the block owner close admissions and drain its active
        # siblings on a growth request, just as in first selection.
        operation = partial(_release, starts=(templates, *seeds), feedback=True)
        raw = execute(operation, target, swapped, data.outlier, grid.mass)
        if raw is None:
            return block, None
        failure = block.selected.failure_probability
        row = replace(raw, failure_probability=failure)
        reason = _change(block.selected, row)
        if reason is None:
            return block, None
        return replace(block, indices=sites, selected=row), reason

    revised = list(block_map(select, list(enumerate(blocks))))
    changes = tuple((i, reason) for i, (_, reason) in enumerate(revised) if reason)
    return [block for block, _ in revised], changes


def _projection(blocks, grid, paths, revised):
    """Project each assignment's witnessed edits onto its own local rows."""
    from .local import WITHHOLD

    origin = np.zeros_like(revised.calls, dtype=np.uint8)
    calls, alt = _content(blocks, grid, paths, origin=origin)
    supported = revised.calls >= 0
    changed = supported & (calls != revised.calls)
    origin[calls >= 0] |= LOCAL
    origin[supported] |= REFIT
    origin[changed & (calls < 0)] = REFIT | FILLED
    origin[changed & (calls >= 0)] = REFIT | REPLACED
    origin[supported & revised.split] |= SPLIT
    calls[supported] = revised.calls[supported]
    alt[supported] = revised.alt_probability[supported]
    withheld = (calls < 0).astype(np.uint8)
    # A shared local placeholder cannot supply a bit to a path whose
    # own carrier evidence remains ambiguous after conditioning.
    withheld[revised.disputed] |= 4
    alt[revised.disputed] = revised.alt_probability[revised.disputed]
    calls[revised.disputed] = -1
    if revised.conditioned is not None:
        # Only a surviving claim can be challenged by the whole signed
        # likelihood. At either endpoint of a convex weighting of the
        # same-data estimates, the proposed direction must beat abstention.
        # Keep the weaker support and neutralize conflicting signs.
        tested = np.isfinite(revised.conditioned)
        p = revised.conditioned[tested]
        bit = calls[tested] == 1
        prior = alt[tested]
        value = np.where(bit, np.maximum(.5, np.minimum(prior, p)),
                         np.minimum(.5, np.maximum(prior, p)))
        alt[tested] = value
        origin[tested] |= REFIT
        weak = tested.copy()
        weak[tested] = np.maximum(value, 1.-value) < 1.-WITHHOLD
        withheld[weak] |= 4
        calls[weak] = -1
        origin[weak] = 0
        changed |= weak
    return calls, alt, withheld, origin, (changed | revised.disputed).any(axis=0)


def _assemble(data, blocks, source, morgans, mass, map_work, rounds, *, row_room=None, selection_maps=None,
              progress=None, cuts=None):
    from . import path_calibration, path_hierarchy, path_identity, path_refit

    # Origin, replacement and competing leaders need identical marker
    # partitions. Freeze before conditioning and replay any edits on it.
    if cuts is None:
        cuts = path_search.partition(morgans, blocks, map_work)

    indices = np.concatenate([b.indices for b in blocks])
    proposals = blocks
    trace = []

    def prepare():
        current, leaders = _condition(data, proposals, source, morgans, mass, map_work, cuts)
        grid = path_search.prepare(data, current, morgans, mass, map_work, cuts)
        limit = getattr(progress, "mesh_limit", None)
        if limit is not None:
            grid = replace(grid, mesh_limit=limit)
        return current, leaders, grid

    # First repair the input before estimating discordance. Otherwise
    # an incorrect incoming word can discredit its own replacement.
    # Every further selection and the final fit use that one estimate.
    # An interrupted fit replays sparse changes in order. In particular
    # calibration sees the dictionary after the first pass, even when
    # a subsequent pass changed the same block a second time.
    saved, searched = progress.resume(row_room) if progress is not None else ([], None)
    current, leaders, grid = prepare()
    iteration = 0
    # Keep one interpreter team across live feedback passes. Close it
    # before admitting any parent join. Replaying saved selections does
    # not need a block worker, even after an interrupted full search.
    context = nullcontext() if selection_maps is None or len(saved) >= rounds else (
        selection_maps(blocks, len(data.observed), row_room))
    with context as teams:
        while iteration < rounds:
            if iteration < len(saved):
                event, updated = saved[iteration]
                selected = [replace(b, selected=updated[j]) if j in updated else b
                            for j, b in zip(source, proposals, strict=True)]
            else:
                guide = path_refit.feedback(data, current, grid, grid.initial, map_work=map_work)
                selected, changes = _reselect(data, proposals, grid, grid.initial, guide,
                                              row_room=row_room, scored=current, selection_maps=teams)
                del guide
                event = dict(operation="selection", iteration=iteration, changed=len(changes),
                             changes=tuple((int(source[i]), reason) for i, reason in changes),
                             proposed_count=len(grid.initial.frequency), **grid.initial.frequency_trace())
                if progress is not None:
                    saved.append((event, {int(source[i]): selected[i].selected for i, _ in changes}))
                    progress.save(saved, None)
            trace.append(event)
            if event["changed"]:
                trace.extend(dict(row, iteration=iteration) for row in leaders)
                proposals = selected
                del grid, current
                current, leaders, grid = prepare()
            iteration += 1
            if iteration == 1:
                adjusted, calibration = path_calibration.calibrate(data, current, grid, indices)
                trace.append(dict(calibration, iteration=iteration))
                if adjusted is not data:
                    data = adjusted
                    del grid, current
                    current, leaders, grid = prepare()
                    continue
            if not event["changed"]:
                break

    # Both fresh and resumed fits use the same search and conditional release.
    if searched is None or isinstance(searched, path_hierarchy.Continuation):
        levels = getattr(progress, "levels", None)
        with (levels(saved, searched) if levels else nullcontext({})) as options:
            live = PanelRoom.limits(row_room).rows
            searched = path_search.reconstruct(grid, current, data, morgans, live, **options)
        del options
        if progress is not None:
            progress.save(saved, searched)
    panel, events, rivals = searched
    del saved
    events = [*events, *leaders]
    trace.extend(dict(row, iteration=iteration) for row in events)
    revised, comparison, best_fit = path_refit.challenge(data, current, grid, panel, map_work=map_work)
    trace.append(dict(comparison, iteration=iteration, best_fit=best_fit.frequency_trace()))
    paths = panel.paths
    calls, alt, withheld, origin, edits = _projection(current, grid, paths, revised)
    trace.append(dict(operation="refit", observed=int(np.count_nonzero(origin & REFIT)),
                      filled=int(np.count_nonzero(origin & FILLED)),
                      replaced=int(np.count_nonzero(origin & REPLACED)),
                      split=int(np.count_nonzero(origin & SPLIT))))
    del revised

    def project(other):
        revision, _, _ = path_refit.challenge(data, current, grid, other, map_work=map_work)
        words, _, _, _, changed = _projection(current, grid, other.paths, revision)
        return words, changed

    link = path_identity.identity(grid, panel, rivals, indices, released=(calls, edits), project=project)
    trace.append(dict(operation="identity", intervals=link.intervals))
    withheld[link.conflict] |= 2
    alt[link.conflict] = .5
    calls[withheld != 0] = -1
    origin[withheld != 0] = 0
    reselections = tuple(_local_rows(index, old.selected, proposed.selected, scored.selected)
                         for index, old, proposed, scored in zip(source, blocks, proposals, current, strict=True)
                         if scored is not old)
    bins = np.repeat(source, np.diff(grid.spans).ravel())
    prices = panel.comparisons(rivals)
    alternatives = tuple(Alternative(p.paths.T.copy(), p.frequency, prices.get(i, p.score))
                         for i, p in enumerate(rivals))
    margin = link.margin
    # A full-span batch already appears as detailed terminal events.
    # Earlier joins supply proposals, not votes against the selected fit.
    child_omissions = sum(batch["untested"] for event in events if event["operation"] == "assembly level"
                          for batch in event["batches"] if not batch["terminal"])
    status = path_search.diagnostics(panel, events)
    verified = panel.converged and not status["omissions"]
    unissued = np.flatnonzero(~np.any(calls >= 0, axis=1)).tolist()
    trace.append(dict(operation="decision", score=panel.score, margin=margin, **status,
                      child_omissions=child_omissions, unissued_rows=unissued,
                      unresolved=not verified or status["count_ambiguous"] or bool(link.flags or unissued)))
    return Component(indices,bins,grid.starts,paths.T.copy(),panel.frequency,calls,alt,
                     withheld,link.breaks,alternatives,tuple(trace),verified,link.flags,
                     reselections, origin)


def partition(panels, gaps, map_work=map):
    """Keep only marker cuts for the original blocks used by assembly."""
    morgans = np.r_[0., np.cumsum(gaps, dtype=np.float64)]
    indices = [i for group in _islands(panels.blocks) for i in group]
    cuts = path_search.partition(morgans, (panels.blocks[i] for i in indices), map_work)
    return dict(zip(indices, cuts, strict=True))


def assemble(log_gl, background, observed, bp, gaps, panels, *, depth, outlier,
             sharing=None, heterozygote_skew=None, swapped=None, feedback_rounds=DEFAULT_FEEDBACK_ROUNDS,
             map_work=map, progress=None, row_room=None, selection_maps=None, partitioning=None, precision=None):
    """Infer chromosome components from founder GLs and discovery panels.

    The founder evidence already incorporates quality. Gaps are adjacent
    Morgan distances between retained positions, including skipped sites.
    """
    from .scenario import _normalize_feedback_rounds

    rounds = _normalize_feedback_rounds(feedback_rounds)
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
                                  heterozygote_skew=heterozygote_skew, swapped=swapped,
                                  gaps=np.asarray(gaps), precision=precision)
    prior = () if progress is None else progress.components
    components = list(prior)
    for group in groups[len(prior):]:
        blocks = [panels.blocks[j] for j in group]
        result = _assemble(data, blocks, group, morgans, panels.mass, map_work, rounds,
                           row_room=row_room, selection_maps=selection_maps, progress=progress,
                           cuts=None if partitioning is None else [partitioning[j] for j in group])
        if progress is not None:
            progress.append(result)
        components.append(result)
    return release(tuple(components))


def workspace(panels, samples, sites, gaps, *, row_room=None, path_room=0, partitioning=None):
    """Return shared and lane bytes, peak reselection sites and reusable mesh bytes.

    Account for packed emissions, simultaneous predictions from both
    directions, a transient local tile, observation evidence, records
    and search. Reserve on the actual map and local dimensions.
    """
    from .path_sum import scratch_bytes
    from .path_refit import scratch_bytes as refit_bytes
    from .path_levels import _FAN_IN

    if partitioning is None:
        partitioning = partition(panels, gaps)
    room = PanelRoom.limits(row_room)
    live = room.rows
    retained = peak = scratch = longest = mesh_base = 0
    for group in _islands(panels.blocks):
        bins = pairs = largest = width = length = leader_bytes = span = 0
        for index in group:
            block = panels.blocks[index]
            leaders = _leaders(block.selected)
            widest = max((len(c.panel) for c in leaders), default=len(block.selected.calls))
            leader_bytes = max(leader_bytes, 8*sum(c.panel.size for c in leaders))
            m = max(widest, live or 0)+1
            if row_room:
                longest = max(longest, len(block.indices))
            b = len(partitioning[index])-1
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
        # Disjoint siblings partition the fit planes. During nomination
        # reuse the space of the inactive fit and keep the centered grid,
        # its shift, one copy of centers and the information masks live.
        # The search alone retains a centered copy of both channels
        # and a shift per sample and bin. During revision the same four
        # pair planes cover a two-channel edit plus a fit or two flanks.
        # One 21-byte per site and path revision can stay live within the
        # active component's 64-byte output reserve until selection.
        # Four further site vectors per row cover the two marker owner
        # assignments, the rendered labels and their gathered indices.
        state = samples*(3*pairs + max(6*largest, 2*pairs + bins*(4*width**2 + 4)))
        # The final local fit stays with each completed component. One
        # preceding pass can coexist while feedback runs. Count two
        # per-sample flags and a score per possible copy count separately.
        archive = 0
        if row_room:
            archive = length*room.retained_site() + len(group)*(2*samples + 8*(2*samples+1))
            retained += archive
        # One block mask per library, plus the fit's selected indices
        # and temporary coverage reduction on disjoint sibling spans.
        presence = samples*(len(group)+9*bins+length)
        # The current site law carries twelve channels per bit instead
        # of four. Its candidate revision and the four-channel donor
        # description can coexist. Sign and bit odds stay in the record.
        base = archive + leader_bytes + presence + 8*(37*length*width + 6*samples*width**2 + 8*bins*width**2)
        # One depth-first stack at a time. Candidate words use int32,
        # including an old and a doubled buffer during growth. Across
        # simultaneous roles and both assignments their actual counts
        # sum to at most the shared number of complete scores.
        k = int(width)-1
        scores = 2*k*k.bit_length()**2
        base += 8*(length*(6*width + 5) + 4*scores) + 12*length*scores
        # Disjoint intervals per ordered donor pair in three families.
        # Include candidate tuples, priority arrays, prefix costs and
        # the screened frontier. Per-lane labels fit the tract scratch.
        if len(group) > 1:
            base += 1024*bins*width**2
            scratch = max(scratch, refit_bytes(samples, k, span))
        # Keep the L1 joined/refined words and tied coarse nominations
        # before the interval records and released alternatives are built.
        if len(group) > 2:
            base += 64*bins*width + 512*bins*width**2
            # Nonterminal disjoint sections borrow the local projection
            # and keep only their two contiguous signed channels. The
            # complete span reuses the original basis and transfer.
            base += 16*samples*pairs
        peak = max(peak, base + 8*state)
        mesh_base = max(mesh_base, base + 8*samples*(5*pairs + 3*bins))
        # Directed incoming and outgoing pair mass, gathered transfer,
        # temporary contraction and per-sample cycle products.
        # A mesh chain holds its interior forward messages plus one
        # reverse message and two contractions. Coarse edits may combine
        # two archived alphabets and the current one in the same tile.
        planes = max(8, min(_FAN_IN, len(group))+1)
        cut = 8*(planes*samples*width**2 + 16*samples*width + 8*width**2)
        scratch = max(scratch, 8*(64*width**2 + 16*width))
        # Eight partner sums and six partial logs per tested row, two
        # emissions and one source index per local name including unknown.
        novelty = 8*(span*(16*width + 64) + samples*width + width**2 + 4*width)
        tract = 8*((6*bins+12)*width**2 + 8*bins*width)
        traceback = length*((width+6)//8) + 24*width
        scratch = max(scratch, cut, tract, novelty, traceback,
                      scratch_bytes(bins, width, swaps=True) + 32*samples*width)
    # Keep the original normalized evidence for the next island.
    # Calibration can also hold a corrected response, its marker rate
    # and one site-by-library array for estimates across the component.
    # Centered redraws use a tile of 8,192 cells or one whole column.
    cell_bytes = 48
    if row_room:
        cell_bytes += 48
        scratch = max(scratch, max(8192, samples)*256)
    return (peak + retained + samples*sites*cell_bytes + (8 << 20),
            max(scratch, sites*512, 2 << 20), longest, peak-mesh_base)


def release(components):
    """Derive public segment views from exactly the same accepted paths."""
    segments = []
    for i,result in enumerate(components):
        at = np.searchsorted(result.indices, result.breaks)
        for a,b in zip(np.r_[0,at], np.r_[at, len(result.indices)], strict=True):
            segments.append(Segment(i, result.indices[a:b], result.calls[:,a:b]))
    return Assembly(tuple(components), tuple(segments))
