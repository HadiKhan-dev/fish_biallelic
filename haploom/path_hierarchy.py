"""Disjoint founder assembly on a succession of meshes.

Every batch nominates words by linking the current children. It then
returns to the original block dictionaries, signed transitions and
sample likelihoods to test the parent. The previous level contributes
proposals, never an extra likelihood. Only the winning chromosome
retains the full search history and the allele refit.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from math import isqrt, prod

import numpy as np

from . import path_beam, path_levels, path_mesh, path_profile, path_roster, path_search as search
from . import path_transmission
from .local import LargerPanel

# Search histories per endpoint. Widen at repeated endpoints and
# recheck stalled panels on the larger archive. A change on the last
# ordinary sweep earns the extended search, always exposing exhaustion.
_ORDINARY = 256
_LAST = 1024


@dataclass(frozen=True)
class Child:
    lo: int
    hi: int
    paths: np.ndarray
    frequency: np.ndarray


@dataclass(frozen=True)
class Level:
    """One immutable set of children, read by independent parent joins."""

    grid: search.Grid
    blocks: tuple
    data: object
    axis: np.ndarray
    centers: np.ndarray
    children: list
    level: int
    plan: path_levels.Plan
    earlier: list
    work: object
    room: int | None

    def __call__(self, bounds):
        i, j = bounds
        try:
            return _merge(self.grid, self.blocks, self.data, self.axis, self.centers, self.children[i:j],
                          self.level, self.plan.samples(i, j), self.earlier, self.work, self.room)
        except (LargerPanel, path_mesh.LargerMesh) as exc:
            return type(exc)(*exc.args)


def _leaves(grid):
    """All dictionary rows are available. A count need not survive the first join."""
    for i, (a, b) in enumerate(grid.spans):
        k = int(grid.rows[a])
        yield Child(i, i+1, np.broadcast_to(np.arange(k), (b-a, k)), np.full(k, 1./k))


def _section(grid, lo, hi, work, retrieved):
    """A contiguous batch on original local indices, retaining the complete sample axis."""
    a, b = grid.spans[lo, 0], grid.spans[hi-1, 1]
    pos = slice(grid.offsets[a], grid.offsets[b])
    # Only the N by local-bin shifts need packing. Their absolute
    # pair offsets address the same owner table in every sibling.
    basis = None
    if grid.basis is not None:
        values, shifts, absolute = grid.basis
        basis = values, np.ascontiguousarray(shifts[:, a:b]), absolute[a:b+1]
    # L1 entries are disjoint and ordered. Visit a past span only in its own parent.
    left = bisect_left(retrieved, (a,))
    right = bisect_left(retrieved, (b,), lo=left)
    bank = tuple((first-a, words) for first, words in retrieved[left:right] if first+len(words) <= b)
    return replace(grid, pair=grid.pair[:, pos],
                   transfer=np.ascontiguousarray(grid.transfer[:, pos]), basis=basis,
                   offsets=grid.offsets[a:b+1]-grid.offsets[a], rows=grid.rows[a:b],
                   spans=grid.spans[lo:hi]-a, reset=grid.reset[a:b-1],
                   starts=grid.starts[a:b]-grid.starts[a], map_work=work, archive=bank)


def _spell(children, paths):
    """Return original local labels. Repeated and unused child rows are both permitted."""
    return np.ascontiguousarray(np.vstack([child.paths[:, col] for child, col in zip(children, paths.T, strict=True)]))


def _pricing_room(bins, room):
    """Temporary proposals need only the two packed transfer channels.

    A full search reserves those channels and both flanks. Widen a
    temporary price within the same four pair planes and the same
    per-lane scratch. Both widths include the unnamed partner.
    """
    from .path_sum import scratch_bytes

    if room is None:
        return None
    width = room + 1
    sizes = range(width + 1, isqrt(2 * width**2) + 1)
    reserved = scratch_bytes(bins, width, swaps=True)
    return room + bisect_right(sizes, reserved, key=lambda k: scratch_bytes(bins, k))


def _nominations(grid, local, children, centers, level, samples, room):
    """Retain the strongest complete candidate while the endpoint archive grows."""
    widths = [len(child.frequency) for child in children]
    work = local.map_work
    capacity = _pricing_room(len(local.rows), room)
    quota = path_beam.OPENING
    overrides = {}
    path_mesh.require(grid, widths, quota, overrides)
    evidence, edges, horizon, details = path_mesh.mesh(grid, children, centers, level, samples, work)
    tested = []
    peak = None
    priced = {}
    extended = False
    while True:
        path_mesh.require(grid, widths, quota, overrides)
        bank = path_beam.beam(widths, edges, quota, overrides=overrides, horizon=horizon)
        path_mesh.require(grid, widths, quota, overrides, paths=len(bank.paths))
        ids, initial, detail = path_roster.roster(evidence, bank, work=work, room=capacity)
        words = bank.paths[ids]
        tested_paths, tied = bank.tested, len(bank.ties)
        encountered = len(bank.paths)
        del bank
        key = tuple(sorted(row.tobytes() for row in words))
        if key not in priced:
            proposal = _spell(children, words)
            priced[key] = search.fit(local, proposal, initial)
        offered = priced[key]
        improve = peak is None or offered.score > peak.score + search._SCORE_TOLERANCE
        if improve:
            peak = replace(offered, prefix_limit=detail["prefix"])
        saturated = detail["saturated"]
        pressure = {(c,r):m for c,r,m in detail["pressure"] if m > 1}
        tested.append(dict(quota=quota, tested=tested_paths, cutoff_ties=tied, expanded=len(overrides),
                           accepted=improve, score=offered.score, roster=detail))
        if not saturated or encountered == prod(widths):
            break
        # An endpoint used by several paths must be allowed to retain
        # several families of histories before applying the next quota.
        required = {(c,r):min(_LAST, m*quota) for (c,r),m in pressure.items()}
        for c,r,n in detail["overrides"]:
            required[c,r] = max(required.get((c,r), 0), min(_LAST,n))
        if not overrides and any(n > quota for n in required.values()):
            overrides = {key:v for key,v in required.items() if v > quota}
            continue
        if quota == _ORDINARY and improve:
            extended = True
        if quota >= (_LAST if extended else _ORDINARY):
            break
        quota *= 2
        overrides = {}
    # The selected panel now needs the full search, including flanks.
    if room is not None and len(peak.frequency) > room:
        raise LargerPanel(len(peak.frequency))
    details.update(passes=tested, emitted=len(peak.frequency),
                   exhausted=bool(quota == _LAST and improve and saturated))
    return peak, details


def _archive(current, earlier):
    """All distinct child words on one disjoint span, independent of repeated nominations."""
    combined = np.column_stack((current, earlier))
    _, first = np.unique(combined, axis=1, return_index=True)
    return np.ascontiguousarray(combined[:, np.sort(first)])


def _proxy(grid, panel, history):
    """Compress the joined span for the next mesh at its chosen width.

    After projection the surviving arms need not be the best templates
    for the carriers. Hold every local multiplicity fixed. Only the words
    and frequencies of the strongest representation enter the next mesh.
    An unprojected panel already had this sweep in the transmission fit.
    """
    if not any(row["operation"] == "origin" for row in history):
        return panel
    messages = grid.messages(panel, swaps=True)
    options = list(search._exchanges(grid, panel, messages, history))
    if not options:
        return panel
    base = search.fit(grid, panel.paths, panel.frequency)
    offers = [base]
    for _, paths, _ in options:
        if len(set(search._signature(paths))) == len(panel.frequency):
            offers.append(search.fit(grid, paths, panel.frequency))
    nominee = path_profile.leader(grid, offers, [])
    if nominee is None or nominee is base:
        return panel
    history.append(dict(operation="proxy exchange", gain=search._roster_score(grid, nominee)
                        - search._roster_score(grid, base)))
    return nominee


def _merge(grid, blocks, data, axis, centers, children, level, samples, earlier, work, room):
    lo, hi = children[0].lo, children[-1].hi
    cell = _section(grid, lo, hi, work, earlier)
    nominal, detail = _nominations(grid, cell, children, centers, level, samples, room)
    # Hand the scheduler the actual proposed word cells, never a
    # fitting threshold. Later arrivals can use the pooled slots too.
    if notice := getattr(work, "record_size", None):
        notice(nominal.paths.size)
    a, b = grid.spans[lo, 0], grid.spans[hi-1, 1]
    first = grid.starts[a]
    end = grid.starts[b] if b < len(grid.starts) else len(axis)
    fit, retained = search.solve(cell, blocks[lo:hi], data, np.diff(axis[first:end]), nominal, room)
    chosen, history, rivals = fit
    final = lo == 0 and hi == len(blocks)
    proxy = chosen if final else _proxy(cell, chosen, history)
    detail.update(first=lo, stop=hi, bins=int(b-a), children=len(children), count=len(chosen.frequency),
                  initial=nominal.score, final=chosen.score, converged=bool(chosen.converged),
                  untested=search.omissions(history),
                  count_ambiguous=any(t.get("count_ambiguous", False) for t in history))
    detail["proxy_exchange"] = proxy is not chosen
    child = Child(lo, hi, proxy.paths, proxy.frequency)
    saved = (int(a), _archive(proxy.paths, nominal.paths)) if level == 1 and not final else None
    return child, detail, saved, (fit, retained) if final else None


def assemble(grid, blocks, data, morgans, room):
    """Build levels until one component remains or no supported merge exists."""
    ids = np.concatenate([b.indices for b in blocks])
    axis = morgans[ids]
    centers = .5*(axis[grid.starts] + axis[np.r_[grid.starts[1:], len(axis)]-1])
    children = list(_leaves(grid))
    if room is not None and int(grid.rows.max()) > room:
        raise LargerPanel(int(grid.rows.max()))
    information = path_levels.informative(grid)
    _ = grid.log_floor
    level = 1
    earlier = []
    events = []
    terminal = None
    unresolved = set()
    while len(children) > 1:
        plan = path_levels.batches(grid, children, level, information=information)
        unresolved.update(plan.unresolved)
        if plan.done:
            break
        jobs = [(i, j) for i, j in plan if j-i > 1]
        # Each active parent can borrow spare sample lanes from the same grant.
        outer = getattr(grid.map_work, "batches", grid.map_work)
        if len(jobs) > 1:
            work = getattr(outer, "samples", map)
        else:
            work, outer = grid.map_work, map

        merge = Level(grid, blocks, data, axis, centers, children, level, plan, earlier, work, room)
        results = list(outer(merge, jobs))
        for kind in (LargerPanel, path_mesh.LargerMesh):
            pending = [int(v.args[0]) for v in results if isinstance(v, kind)]
            if pending:
                raise kind(max(pending))
        iterator = iter(results)
        next_level, details = [], []
        for i, j in plan:
            if j-i == 1:
                next_level.append(children[i])
                continue
            parent, row, saved, terminal = next(iterator)
            if saved is not None:
                earlier.append(saved)
            details.append(row)
            next_level.append(parent)
        events.append(dict(operation="assembly level", level=level, inputs=len(children),
                           outputs=len(next_level), batches=details, limited=plan.limited,
                           boundaries=[vars(z) for z in plan.boundaries]))
        children = next_level
        level += 1
        del results, iterator
    if terminal is None:
        # One input dictionary, or several spans which carry no reliable
        # inter-span evidence. They cannot certify a crossing by row order.
        if unresolved:
            reset = grid.reset.copy()
            reset[np.asarray(sorted(unresolved))-1] = 1.
            grid = replace(grid, reset=reset)
        terminal = search.solve(grid, blocks, data, np.diff(axis), None, room)
    (panel, history, rivals), retained = terminal
    # The full set of flanks is now available. Local representatives
    # provided proposals, never additional copies of the observations.
    panel = path_transmission.resolve(grid, blocks, data, np.diff(axis), panel, history, rivals, room,
                                      earlier=retained)
    # Private support is reported only for the issued component. A
    # nonterminal merge passes its words on, never this diagnostic.
    if len(panel.frequency) > 1:
        history.append(search._private_support(grid, blocks, data, np.diff(axis), panel))
    if unresolved:
        pending = set(panel.untested)
        pending.update((i, int(j)) for i in range(len(panel.frequency)) for j in unresolved)
        panel = replace(panel, untested=tuple(sorted(pending)))
        events.append(dict(operation="separate spans", cuts=sorted(unresolved)))
    return panel, events+history, rivals
