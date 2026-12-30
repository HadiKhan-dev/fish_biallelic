"""Disjoint founder assembly on a succession of meshes.

Every batch nominates words by linking the current children. It then
returns to the original block dictionaries, signed transitions and
sample likelihoods to test the parent. The previous level contributes
proposals, never an extra likelihood. Only the winning chromosome
retains the full search history and the allele refit.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from functools import partial
from math import isqrt, prod

import numpy as np

from . import path_beam, path_levels, path_mesh, path_profile, path_roster, path_search as search
from . import path_transmission
from .local import LargerPanel

# Search histories per endpoint. Widen at repeated endpoints and
# recheck stalled panels on the larger archive. Extension requires an
# improvement on the last ordinary pass, including any pressure override.
_ORDINARY = 256
_LAST = 1024


@dataclass(frozen=True)
class Child:
    lo: int
    hi: int
    paths: np.ndarray
    frequency: np.ndarray
    family: tuple[np.ndarray, ...] = ()  # chosen words and competing spellings, independent of proxy
    pending: tuple[tuple[int, int], ...] = ()  # (row of family[0], relative cut)


@dataclass
class Continuation:
    """Current children, L1 words, finished levels and any admitted siblings."""

    children: list[Child]
    earlier: list
    events: list
    unresolved: tuple[int, ...]
    root: search.FirstStart | None = None
    completed: tuple = ()  # (Child, batch record, optional L1 archive) on this level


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

    def __call__(self, bounds, *, root=None):
        i, j = bounds
        try:
            return _merge(self.grid, self.blocks, self.data, self.axis, self.centers, self.children[i:j],
                          self.level, self.plan.samples(i, j), self.earlier, self.work, self.room, root)
        except (LargerPanel, path_mesh.LargerMesh) as exc:
            return type(exc)(*exc.args)


def _leaves(grid, information=None):
    """A run of one-row dictionaries has one possible spelling.

    Give it one proposal slot if a library sees both nearest variable
    flanks. A distant witness cannot orient a distinct interior panel.
    Keep every original bin and transition in the child and the full fit.
    """
    if information is None:
        information = path_levels.informative(grid)
    boundary = np.ones(len(grid.spans)+1, bool)
    variable = np.flatnonzero(grid.rows[grid.spans[:, 0]] > 1)
    for t in np.flatnonzero(np.diff(variable) > 2):
        left, right = variable[t:t+2]
        a, b = grid.spans[left, 1]-1, grid.spans[right, 0]
        if (information[left] & information[right]).any() and not np.any(grid.reset[a:b] >= 1.):
            boundary[left+2:right] = False
    # A terminal one-row dictionary neither adds a label choice nor
    # needs an orienting bridge. Attach it to its nearest variable leaf
    # without crossing an independent redraw. Keep every physical bin.
    if len(variable):
        boundary[1:variable[0]+1] = False
        boundary[variable[-1]+1:-1] = False
    else:
        boundary[1:-1] = False
    boundary[1:-1] |= grid.reset[grid.spans[1:, 0]-1] >= 1.
    cuts = np.flatnonzero(boundary).tolist()
    for i, j in zip(cuts, cuts[1:]):
        a, b = grid.spans[i, 0], grid.spans[j-1, 1]
        k = int(grid.rows[a:b].max())
        paths = np.where(grid.rows[a:b, None] == 1, 0, np.arange(k))
        yield Child(i, j, paths, np.full(k, 1./k))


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
    seen = None if grid.observed is None else grid.observed[lo:hi]
    return replace(grid, pair=grid.pair[:, pos], observed=seen,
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
        ids, detail = path_roster.roster(evidence, bank, work=work, room=capacity)
        words = bank.paths[ids]
        tested_paths, tied = bank.tested, len(bank.ties)
        encountered = len(bank.paths)
        del bank
        key = tuple(sorted(row.tobytes() for row in words))
        if key not in priced:
            proposal = _spell(children, words)
            priced[key] = search.fit(local, proposal)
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
    base = search.fit(grid, panel.paths)
    offers = [base]
    for _, paths, _ in options:
        if len(set(search._signature(paths))) == len(panel.frequency):
            offers.append(search.fit(grid, paths))
    nominee = path_profile.leader(grid, offers, [])
    if nominee is None or nominee is base:
        return panel
    history.append(dict(operation="proxy exchange", gain=search._roster_score(grid, nominee)
                        - search._roster_score(grid, base)))
    return nominee


def _with_families(grid, children):
    """Only the immediate children nominate. Keep no tree of earlier fits."""
    lo = children[0].lo
    families = tuple((int(grid.spans[c.lo-lo, 0]), c.family) for c in children if len(c.family) > 1)
    return replace(grid, families=families) if families else grid


def _pending(panel, children):
    """Lift unprojected families only through surviving complete child words.

    Both ends are representable until the last placement. An omitted
    role has no use to flag. A reused role carries its cuts to every use.
    """
    mask = np.zeros((len(panel.frequency), len(panel.paths)+1), bool)
    first = 0
    for child in children:
        stop = first + len(child.paths)
        if child.pending:
            keys = [r.tobytes() for r in child.family[0].T]
            cuts = {}
            for row, cut in child.pending:
                cuts.setdefault(keys[row], []).append(first+cut)
            for i, word in enumerate(panel.paths[first:stop].T):
                if at := cuts.get(word.tobytes()):
                    mask[i, at] = True
        first = stop
    return mask


def _family(panel, rivals, children, detail):
    """Immediate competing words and the uncertainty not representable by them."""
    ties = [other.paths for _, other in panel.co_winners(rivals)]
    ties.extend(rivals[i].paths for i in panel.unpriced)
    pending = _pending(panel, children)
    # One extra transmission can give K+1 supported projections. Keep
    # the whole class together. Expanding this for O(K) simultaneous
    # ties can require cubic storage and quartic work at the parent.
    total = sum(len(drops) for _, _, drops in panel.tied_origins)
    if total <= len(panel.frequency)+1:
        for i, _, drops in panel.tied_origins:
            ties.extend(np.delete(rivals[i].paths, row, axis=1) for row in drops)
    else:
        detail["unprojected_origins"] = total
        certain = set(search._signature(panel.paths))
        for i, _, drops in panel.tied_origins:
            removed = set(drops)
            certain.intersection_update(word.tobytes() for j, word in enumerate(rivals[i].paths.T)
                                        if j not in removed)
        for row, word in enumerate(panel.paths.T):
            if word.tobytes() not in certain:
                pending[row] = True
    cuts = search._marked_cuts(pending)
    return ((panel.paths, *ties) if ties or cuts else ()), cuts


def _merge(grid, blocks, data, axis, centers, children, level, samples, earlier, work, room, root=None):
    lo, hi = children[0].lo, children[-1].hi
    cell = _with_families(_section(grid, lo, hi, work, earlier), children)
    nominal, detail = _nominations(grid, cell, children, centers, level, samples, room)
    # Hand the scheduler the actual proposed word cells, never a
    # fitting threshold. Later arrivals can use the pooled slots too.
    if notice := getattr(work, "record_size", None):
        notice(nominal.paths.size)
    a, b = grid.spans[lo, 0], grid.spans[hi-1, 1]
    first = grid.starts[a]
    end = grid.starts[b] if b < len(grid.starts) else len(axis)
    fit, retained = search.solve(cell, blocks[lo:hi], data, np.diff(axis[first:end]), nominal, room, **(root or {}))
    chosen, history, rivals = fit
    final = lo == 0 and hi == len(blocks)
    proxy = chosen if final else _proxy(cell, chosen, history)
    detail.update(first=lo, stop=hi, bins=int(b-a), children=len(children), count=len(chosen.frequency),
                  initial=nominal.score, final=chosen.score, terminal=final,
                  **search.diagnostics(chosen, history))
    detail["untested"] = detail.pop("omissions")
    detail["proxy_exchange"] = proxy is not chosen
    family, pending = ((), ()) if final else _family(chosen, rivals, children, detail)
    child = Child(lo, hi, proxy.paths, proxy.frequency, family, pending)
    saved = (int(a), _archive(proxy.paths, nominal.paths)) if level == 1 and not final else None
    return child, detail, saved, (fit, retained) if final else None


def _root(grid, blocks, data, axis, centers, children, earlier, room, root):
    """Use the same carrier tree on the actual remaining children.

    A stalled mesh can exceed the fan-in or have no bridging sample.
    Each child's signed midpoint supplies a bounded pair profile. A
    surjection keeps every child word. Its placement across an untested
    seam has no claim to continuity, even on a map plateau.
    """
    cell = _with_families(replace(grid, archive=tuple(earlier)), children)

    def likelihood(i):
        pairs = path_mesh.proxy(cell, children[i], centers, cell.map_work)
        with np.errstate(divide="ignore"):
            return np.log(pairs)

    width = max(len(c.frequency) for c in children)
    roles = search._carrier_tree(len(children), width, likelihood)
    proposed = _spell(children, roles.T)
    joined = cell.initial
    if search._signature(proposed) != search._signature(joined.paths):
        joined = search.fit(cell, proposed)
    return search.solve(cell, blocks, data, np.diff(axis), joined, room, **root)


def assemble(grid, blocks, data, morgans, room, *, resume=None, checkpoint=None):
    """Build levels until one component remains or no supported merge exists."""
    ids = np.concatenate([b.indices for b in blocks])
    axis = morgans[ids]
    centers = .5*(axis[grid.starts] + axis[np.r_[grid.starts[1:], len(axis)]-1])
    if room is not None and int(grid.rows.max()) > room:
        raise LargerPanel(int(grid.rows.max()))
    information = path_levels.informative(grid)
    if resume is None:
        resume = Continuation(list(_leaves(grid, information)), [], [], ())
    children, earlier, events = resume.children, resume.earlier, resume.events
    level = len(events) + 1
    unresolved = set(resume.unresolved)
    reported = {row["cut"]: row for event in events for row in event["boundary_updates"]}
    _ = grid.log_floor
    terminal = None

    def save_start(start):
        checkpoint(replace(resume, root=start))

    root = dict(resume=resume.root, checkpoint=save_start) if checkpoint is not None else {}
    while len(children) > 1:
        plan = path_levels.batches(grid, children, level, information=information)
        unresolved.update(plan.unresolved)
        if plan.done:
            # Only a spanned, untested placement adds a search veto.
            # Use fitted incidence for actual loss of evidence and the
            # original map for resets. Empty bins add no extra breaks.
            unresolved.intersection_update(mark.bin for mark in plan.boundaries if mark.spanning)
            break
        # Admission is a property of a single join. Preserve each
        # finished sibling under the original plan. Replanning from a
        # partially contracted level could change the scientific offers.
        completed = {child.lo: (child, row, saved, None) for child, row, saved in resume.completed}
        jobs = [(i, j) for i, j in plan if j-i > 1 and children[i].lo not in completed]
        # Each active parent can borrow spare sample lanes from the same grant.
        outer = getattr(grid.map_work, "batches", grid.map_work)
        if len(jobs) > 1:
            work = getattr(outer, "samples", map)
        else:
            work, outer = grid.map_work, map

        merge = Level(grid, blocks, data, axis, centers, children, level, plan, earlier, work, room)
        if len(plan.ranges) == 1:
            # The whole span is processed by the owner. No progress
            # object travels with the Level sent to sibling workers.
            merge = partial(merge, root=root)
        results = list(outer(merge, jobs))
        for (i, _), result in zip(jobs, results, strict=True):
            if not isinstance(result, (LargerPanel, path_mesh.LargerMesh)):
                completed[children[i].lo] = result
        for kind in (LargerPanel, path_mesh.LargerMesh):
            pending = [int(v.args[0]) for v in results if isinstance(v, kind)]
            if pending:
                if checkpoint is not None and len(completed) > len(resume.completed):
                    checkpoint(replace(resume, completed=tuple(item[:3] for item in completed.values())))
                raise kind(max(pending))
        next_level, details = [], []
        for i, j in plan:
            if j-i == 1:
                next_level.append(children[i])
                continue
            parent, row, saved, terminal = completed[children[i].lo]
            if saved is not None:
                earlier.append(saved)
            details.append(row)
            next_level.append(parent)
        # Each merge consumes its interior cuts and can change at most
        # two surviving neighbours. A distant singleton can persist for
        # many levels. Report its unchanged contacts just once.
        updates = []
        for mark in plan.boundaries:
            row = vars(mark)
            if reported.get(mark.cut) != row:
                reported[mark.cut] = row
                updates.append(row)
        event = dict(operation="assembly level", level=level, inputs=len(children),
                     outputs=len(next_level), batches=details, limited=plan.limited,
                     boundary_updates=updates)
        events = [*events, event]
        del results, completed, merge
        if terminal is not None:
            break
        children = next_level
        level += 1
        # The contracted level supersedes the individual sibling records.
        resume.children, resume.events, resume.unresolved = children, events, tuple(unresolved)
        resume.completed = ()
        if checkpoint is not None:
            checkpoint(resume)
    if terminal is None:
        terminal = _root(grid, blocks, data, axis, centers, children, earlier, room, root)
    (panel, history, rivals), retained = terminal
    # The full set of flanks is now available. Local representatives
    # provided proposals, never additional copies of the observations.
    panel = path_transmission.resolve(grid, blocks, data, np.diff(axis), panel, history, rivals, room,
                                      earlier=retained)
    # Private support is reported only for the issued component. A
    # nonterminal merge passes its words on, never this diagnostic.
    incidence = []
    if len(panel.frequency) > 1:
        history.append(search._private_support(grid, blocks, data, np.diff(axis), panel))
        incidence = path_levels.incidence(grid, panel.paths)
        # A bridge across a middle group can support the outer ends
        # without supporting either join to the middle.
        for first, last, _, _ in incidence:
            unresolved.update((first, last))
    # An unjoined seam cannot separate identities outside the first
    # and last distinct assignments. Independent redraws remain explicit
    # in identity(), irrespective of the mesh.
    distinct = np.flatnonzero((panel.paths != panel.paths[:, :1]).any(axis=1))
    unresolved = sorted(j for j in unresolved if len(distinct) and distinct[0] < j <= distinct[-1])
    pending = _pending(panel, children)
    # Search omissions describe a fit on its own evidence. A parent
    # re-evaluates the cuts with the outer flanks available. Keep local
    # omissions in batch diagnostics and bind only the terminal search.
    for row, cut in panel.untested:
        pending[row, cut] = True
    if unresolved:
        pending[:, unresolved] = True
        events.append(dict(operation="separate spans", cuts=unresolved, incidence=incidence))
    pending[:, 0] = False
    panel = replace(panel, untested=search._marked_cuts(pending[:, :-1]))
    return panel, events+history, rivals
