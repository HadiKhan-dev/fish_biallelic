"""Compare allele revisions at the fitted chromosome's physical source labels.

Flanks may propose a different allele, or witness one already predicted.
Compare directions at the same calibrated confidence. Crediting a sharper
posterior on the reads that produced it would give the revision a second
vote. A supported fill can therefore agree with the original likelihood.
"""

from dataclasses import replace

import numpy as np
from numba import njit

from . import path_search
from .local_release import redraw_share
from .local_sweep import CHANNELS, LOG
from .path_data import _piece, _scores, exchange, pair_terms, site_alleles, site_evidence
from .path_levels import sample_tiles
from .path_refit import _aliases, _outside
from .path_sum import _sum_log, _transfer
from .read_dependence import _view


class _Revised(path_search.Grid):
    """Only the likelihood indexes slots. The row prior still sees physical paths."""

    def args(self, paths, frequency):
        transfer, offsets, _, p, reset = super().args(paths, frequency)
        return transfer, offsets, np.tile(np.arange(len(p)), (len(paths), 1)), p, reset


def _edits(blocks, grid, panel, update, changed):
    """Only reversing an original conditional bit or splitting its owner changes a score."""
    flip = np.zeros_like(changed)
    for block, (a, z) in zip(blocks, grid.spans, strict=True):
        start = grid.starts[a]
        stop = start + len(block.indices)
        widths = np.diff(np.r_[grid.starts[a:z], stop])
        rows = np.repeat(panel.paths[a:z], widths, axis=0).T
        raw = block.selected.alt_probability[rows, np.arange(stop-start)]
        flip[:, start:stop] = (raw-.5)*(2*update.calls[:, start:stop]-1) < 0.
    flip &= changed
    # A split records the proposed bit even at p=.5. Given the original
    # bit probabilities, that also determines the reversal. Otherwise
    # the two classes are the original draw and its reverse.
    labels = np.where(changed & update.split, 1+update.calls, 3*flip).astype(np.int8)
    return labels, flip


def _packet(data, blocks, grid, panel, edits, widths, touched, spelling):
    """Gather a single physical allele law for both scoring and intervention."""
    k = len(panel.frequency)
    labels, reversed_bits = edits
    bins = np.flatnonzero(touched)
    axis = np.flatnonzero(np.repeat(touched, widths))
    cuts = np.r_[0, np.cumsum(widths[bins])]
    source = np.repeat(bins, widths[bins])
    shape = len(axis), k
    sites = np.empty(len(axis), np.int64)
    alleles = np.empty((*shape, CHANNELS))
    groups = np.empty(shape, np.int64)
    failure = np.empty(len(axis))
    rows = panel.paths[source] if spelling is None else spelling[axis]
    at = 0
    for block, (a, z) in zip(blocks, grid.spans, strict=True):
        stop = at + widths[a:z][touched[a:z]].sum()
        if stop == at:
            continue
        part = slice(at, stop)
        col = axis[part] - grid.starts[a]
        values, group, fail = site_alleles(block.selected)
        alleles[part] = values[col[:, None], rows[part]]
        groups[part] = group[col[:, None], rows[part]]
        failure[part] = fail[col]
        sites[part] = block.indices[col]
        # Only the gathered slots are needed during the rest of the revision.
        del values, group, fail, col
        at = stop

    flip = reversed_bits[:, axis].T
    # Reverse conditional and marginal masses in both coordinates.
    for offset in (0, LOG):
        for left, right in ((offset, offset+5), (offset+2, offset+3)):
            alleles[flip, left], alleles[flip, right] = alleles[flip, right], alleles[flip, left]
    owner = 4*rows + labels[:, axis].T

    def distinct(labels):
        return 1 + np.count_nonzero(np.diff(np.sort(labels, axis=1)), axis=1)

    # Each split adds a name. Even unused local rows remain in the
    # dictionary and retain their share of this marker's redraw event.
    count = grid.rows[source] + distinct(owner) - distinct(rows)
    shares = redraw_share(failure, count)
    args = (_view(data.log_ratio, np.float64), data.background, _view(data.heterozygote_skew, np.float64),
            _view(data.persistence, np.float64),
            _view(sites, np.int64), _view(cuts, np.int64), _view(bins*(k+1)**2, np.int64),
            _view(alleles, np.float64), _view(groups, np.int64), _view(shares, np.float64),
            _view(owner, np.int64))
    return args


def _compose(data, blocks, grid, panel, edits, scratch=None, previous=None, *, spelling=None):
    """Recompose each edited bin. Its signed role persists across sites.

    A change may leave all one-site marginal likelihoods unchanged and
    still alter both end messages. Unedited bins reuse the two original
    transfer channels for each physical path pair, including its aliases.

    With a previous label array the same buffer already represents those
    edits on this panel and spelling. Only bins with a changed physical
    owner need any writes. Returning to the original aliases restores
    the original signed channels directly.
    """
    k = len(panel.frequency)
    labels = edits[0]
    widths = np.diff(np.r_[grid.starts, labels.shape[1]])
    changed = labels.any(axis=0)
    if spelling is not None:
        # An inherited junction may change a label inside the original
        # read interval. Preserve that entire interval's two channels.
        changed |= np.any(spelling != np.repeat(panel.paths, widths, axis=0), axis=1)
    touched = np.logical_or.reduceat(changed, grid.starts)
    if scratch is None:
        if not touched.any():
            return grid
        scratch = np.empty((len(grid.pair), len(grid.rows), k+1, k+1, 2))
    write = True if previous is None else np.logical_or.reduceat((labels != previous).any(axis=0), grid.starts)
    keep = np.flatnonzero(write & ~touched)
    touched &= write
    labels = np.column_stack((panel.paths[keep], grid.rows[keep]))
    lookup = (grid.offsets[keep, None, None] + labels[:, :, None]*(grid.rows[keep]+1)[:, None, None]
              + labels[:, None, :])
    args = _packet(data, blocks, grid, panel, edits, widths, touched, spelling)

    transfer = scratch.reshape(len(scratch), -1, 2)

    def revise(n):
        scratch[n, keep] = grid.transfer[n, lookup]
        _scores(*args, n, n+1, transfer)

    for _ in grid.map_work(revise, range(len(scratch))):
        pass
    offsets = np.arange(len(grid.rows)+1)*(k+1)**2
    return _Revised(grid.pair, offsets, grid.rows, grid.reset, grid.spans, grid.starts,
                    grid.mass, transfer, grid.map_work, observed=grid.observed)


@njit(cache=True, nogil=True)
def _response(transfer, offset, names, left, right, b, lo, hi, out):
    """Contract a bin in O(K²) scratch, independent of sample count.

    For incoming labels i, j the other read order exits on j, i.
    Reindex that contribution before summing over both ordered pairs.
    Each sample has one complete reduction, independent of tile size.
    """
    k, width = len(names), names[-1]+1
    terms = np.empty(2*k*k)
    for n in range(lo, hi):
        pos = 0
        for i in range(k):
            start = offset+width*names[i]
            for j in range(k):
                cell = start+names[j]
                prior = left[n, b, i, j]
                terms[pos] = prior+transfer[n, cell, 0]+right[n, b, i, j]
                terms[pos+1] = prior+transfer[n, cell, 1]+right[n, b, j, i]
                pos += 2
        out[n] = _sum_log(terms)


def _responses(view, panel, messages, bins):
    """Log evidence between fixed exterior messages, summed over both read orders."""
    transfer, offsets, labels, _, _ = view.args(panel.paths, panel.frequency)
    transfer = _view(transfer, np.float64)
    labels = _view(labels, np.int64)
    left = _view(messages.left, np.float64)
    right = _view(messages.right, np.float64)
    result = np.empty((len(bins), len(transfer)))

    def contract(task):
        i, lo, hi = task
        b = bins[i]
        _response(transfer, offsets[b], labels[b], left, right, b, lo, hi, result[i])

    for _ in view.map_work(contract, sample_tiles(view, len(bins))):
        pass
    return result


@njit
def _suffix(packet, n, t, right, out, transfer):
    """One original signed operator, propagated backwards within a bin."""
    _piece(n, t, t+1, packet, transfer, False)
    _transfer(right, transfer, out, False, False)
    out -= out.max()


@njit
def _force(packet, n, t, left, right, following, score):
    """Force each physical name in turn, keeping other emissions fixed.

    An ordered pair can touch two named bits, one shared bit or neither.
    Accumulate its two intervention responses on each incident name.
    All other pairs keep their joint contribution, including correlated
    polarity and redraws. Sum them without subtracting a dominant term.
    """
    gl, bg, skew, rho, sites, alleles, group, share, owner = packet
    site = sites[t]
    law = site_evidence(gl[n, site], bg[n, site], share[t], skew[n, site], False)
    stay, switch = exchange(rho[n, site], False)
    k = len(left)-1
    names = _aliases(owner[t])
    unknown = names[-1]
    # Two deterministic bits, outside every existing orientation group.
    # Reuse the original pair law, including the named redraw chance.
    values = np.empty((k+2, CHANNELS))
    groups = np.empty(k+2, np.int64)
    values[:k], groups[:k] = alleles[t], group[t]
    groups[k:] = group[t].max()+1
    fixed = np.empty((k+2, 2, 2))
    for x in range(2):
        values[k+x, :LOG] = float(x), 1., 1.-x, float(x), 0., 1.-x
        for field in range(LOG):
            values[k+x, LOG+field] = 0. if values[k+x, field] else -np.inf
        for j in range(-1, k+1):
            h = k+x if j == k else j
            u, v = pair_terms(law, values, groups, k+x, h, False)
            fixed[j, x, 0], fixed[j, x, 1] = u, v

    terms = np.full((unknown+1, unknown+1), -np.inf)
    incident = np.full((unknown, 2), -np.inf)
    for i in range(-1, k):
        a = names[i]
        for j in range(-1, k):
            b = names[j]
            pre = np.logaddexp(left[i, j]+stay, left[j, i]+switch)
            original, _ = pair_terms(law, values, groups, i, i if a == b else j, False)
            following[i, j] = pre+original
            exterior = pre + right[i, j]
            lo, hi = min(a, b), max(a, b)
            terms[lo, hi] = np.logaddexp(terms[lo, hi], exterior+original)
            for x in range(2):
                if i >= 0:
                    value = fixed[k if a == b else j, x, 0]
                    incident[a, x] = np.logaddexp(incident[a, x], exterior+value)
                if j >= 0 and a != b:
                    incident[b, x] = np.logaddexp(incident[b, x], exterior+fixed[i, x, 1])
    following -= following.max()
    outside, _ = _outside(terms, -np.inf, False)
    for i in range(k):
        h = names[i]
        ref = np.logaddexp(outside[h, h], incident[h, 0])
        alt = np.logaddexp(outside[h, h], incident[h, 1])
        score[i] += alt-ref


@njit(cache=True, nogil=True)
def _profiles(gl, bg, skew, rho, sites, cuts, _offsets, alleles, group, share, owner,
              left, right, b, lo, hi):
    """One conditional odds calculation for each marker and physical name.

    The two read-role directions meet at the tested emission. The bin
    has no internal map transitions. Save one suffix per square-root
    chunk, replay each within-chunk suffix once, and advance the prefix
    once. This uses at most three marker visits per library and O(K²√W)
    pair scratch for W markers, plus the O(WK) reduced output.
    """
    packet = gl, bg, skew, rho, sites, alleles, group, share, owner
    first, stop = cuts[b], cuts[b+1]
    size = int(np.sqrt(stop-first))
    chunks = (stop-first+size-1)//size
    m = left.shape[-1]
    saved = np.empty((chunks, m, m))
    suffix = np.empty((size, m, m))
    transfer = np.empty((m, m, 2))
    x = np.empty((m, m))
    y = np.empty_like(x)
    score = np.zeros((stop-first, m-1))
    for n in range(lo, hi):
        saved[-1] = right[n, b]
        x[:] = saved[-1]
        for j in range(chunks-1, 0, -1):
            start = first+j*size
            for t in range(min(stop, start+size)-1, start-1, -1):
                _suffix(packet, n, t, x, y, transfer)
                x, y = y, x
            saved[j-1] = x
        x[:] = left[n, b]
        for j in range(chunks):
            start = first+j*size
            end = min(start+size, stop)
            suffix[end-start-1] = saved[j]
            for t in range(end-1, start, -1):
                _suffix(packet, n, t, suffix[t-start], suffix[t-start-1], transfer)
            for t in range(start, end):
                _force(packet, n, t, x, suffix[t-start], y, score[t-first])
                x, y = y, x
    return score


def _profile(data, blocks, grid, panel, edits):
    """Conditional ALT probabilities under the winning signed predictive model."""
    messages = grid.messages(panel, flanks=True)
    widths = np.diff(np.r_[grid.starts, edits[0].shape[1]])
    packet = _packet(data, blocks, grid, panel, edits, widths, np.ones(len(widths), bool), None)
    left = _view(messages.left, np.float64)
    right = _view(messages.right, np.float64)
    result = np.zeros(edits[0].T.shape)

    def compute(task):
        b, lo, hi = task
        return b, _profiles(*packet, left, right, b, lo, hi)

    for b, score in grid.map_work(compute, sample_tiles(grid, len(widths))):
        start = grid.starts[b]
        result[start:start+widths[b]] += score
    return np.exp(-np.logaddexp(0., -result.T))


def _changes(calls, proposal):
    return (proposal.calls >= 0) & (proposal.calls != calls)


def _competition(data, blocks, grid, panel, calls, proposals, gains, base):
    """Price the intact block or tract and one conditional combination.

    A tract keeps ordinary fills outside its span. Test additional
    replacements on the repaired background. At each bin compare the
    source, the fills alone and all changes between the same two flanks.
    This also challenges edits inside the proposal. A bin can look
    beneficial on a damaged source but harm the repaired chromosome.
    Only full fits can decide. Each distinct edit shares one such fit.
    """
    width = 1 + len(panel.frequency)
    scratch = np.empty((len(grid.pair), len(grid.rows), width, width, 2))
    gains["source"] = 0.
    fits = {bytes(calls.size): base}
    choices = []
    neutral = []
    previous = rendered = None
    widths = np.diff(np.r_[grid.starts, calls.shape[1]])

    def render(edits):
        nonlocal previous, rendered
        if not edits[0].any():
            return grid
        if previous is None or not np.array_equal(edits[0], previous):
            rendered = _compose(data, blocks, grid, panel, edits, scratch, previous)
            previous = edits[0]
        return rendered

    def matched(winners):
        # Each view borrows the one scratch table through its own sweep.
        # The source is included separately if it survives the contest.
        seen = {bytes(calls.size)}
        for name, proposal, change in choices:
            if name in winners:
                edits = _edits(blocks, grid, panel, proposal, change)
                key = edits[0].tobytes()
                if key not in seen:
                    seen.add(key)
                    yield render(edits), fits[key], edits

    def price(name, proposal, change, edits, screen=False):
        key = edits[0].tobytes()
        view = render(edits) if key not in fits or screen else None
        if key not in fits:
            fits[key] = path_search.fit(view, panel.paths)
        gains[name] = float(fits[key].score-base.score)
        choices.append((name, proposal, change))
        return fits[key], view

    for name, proposal, intact in proposals:
        change = _changes(calls, proposal)
        full = _edits(blocks, grid, panel, proposal, change)
        fills = change & (calls < 0)
        free = fills & (full[0] == 0)
        neutral.append((proposal, free))
        only = None
        if fills.any() and (intact & ~fills).any():
            only = _edits(blocks, grid, panel, proposal, fills)
            price(name+" fills", proposal, fills, only)

        bins = np.flatnonzero(np.logical_or.reduceat(full[0].any(axis=0), grid.starts))
        extra = (change & ~intact).any()
        screen = len(bins) > 1 or extra
        primary = _edits(blocks, grid, panel, proposal, intact) if extra else full
        anchor, view = price(name, proposal, intact, primary, screen)
        if not screen:
            continue
        messages = view.messages(anchor, flanks=True)
        original = _responses(grid, anchor, messages, bins)

        def delta(candidate):
            return (_responses(candidate, anchor, messages, bins)-original).sum(axis=1)

        # Each render reuses the same transfer table. Read its response
        # before rendering another set, and drop flanks before a new fit.
        primary_gain = delta(view)
        full_gain = delta(render(full)) if extra else primary_gain
        fill_gain = primary_gain if fills.any() else 0.
        if only is not None:
            fill_gain = delta(render(only))
        del messages, original
        minimum = np.maximum(0., np.maximum(full_gain, fill_gain)) - path_search._SCORE_TOLERANCE
        take = np.zeros(len(grid.starts), bool)
        take[bins] = full_gain >= minimum
        selected = change & np.repeat(take, widths)
        take[bins] = fill_gain >= minimum
        selected |= free | (fills & np.repeat(take, widths))
        if selected.any() and not np.array_equal(selected, intact) and not np.array_equal(selected, fills):
            price(name+" conditional", proposal, selected, _edits(blocks, grid, panel, proposal, selected))
    return choices, neutral, max(fits.values(), key=lambda p: p.score), matched


def _take(result, proposal, use):
    """Move an allele and the evidence for its release together."""
    for field in ("calls", "alt_probability", "support", "witness", "replicated", "split"):
        getattr(result, field)[use] = getattr(proposal, field)[use]


def compare(data, blocks, grid, panel, ordinary, joint, spans):
    """Price every proposed completion by the same whole-chromosome fit.

    A large gain filling a hole can otherwise hide a damaging replacement.
    Include the fills by themselves when both kinds of edits are present.
    On equal scores an abstention cannot contradict a witnessed bit.
    Return the full winning fit for count sensitivity. Its absolute
    value comes from the same fresh frequency fit as the source.
    """
    from .chromosome import _content
    from .path_refit import _splits

    calls = _content(blocks, grid, panel.paths)[0]
    record = dict(operation="revision", spans=spans, gains={}, winners=["source"])
    if joint is not None:
        # Outside the tract, ordinary fills enter the intact proposal.
        # Keep possible replacements there for conditional comparison.
        outside = ordinary.calls >= 0
        stops = np.r_[grid.starts, calls.shape[1]]
        for first, stop in spans:
            outside[:, stops[first]:stops[stop]] = False
        _take(joint, ordinary, outside)
    proposals = []
    record["site_sums"] = {}
    for name, proposed in (("block", ordinary), ("tract", joint)):
        if proposed is None:
            continue
        record["site_sums"][name] = dict(
            split_sites=int(np.count_nonzero(proposed.split_factors)),
            split_factors=int(proposed.split_factors.sum()),
            max_message_residual=float(proposed.message_residual.max(initial=0.)))
        intact = _changes(calls, proposed)
        if proposed is joint:
            intact &= ~outside | (calls < 0)
        if intact.any():
            proposals.append((name, proposed, intact))
    base = path_search.fit(grid, panel.paths)
    options, neutral, fitted = (), (), base
    if proposals:
        options, neutral, fitted, matched = _competition(
            data, blocks, grid, panel, calls, proposals, record["gains"], base)
        top = max(record["gains"].values())
        record["winners"] = [key for key, gain in record["gains"].items()
                             if top-gain <= path_search._SCORE_TOLERANCE]

    # First select the surviving direction. Confidence can choose between
    # agreeing witnesses but cannot resurrect a rejected opposite allele.
    winners = record["winners"]
    zero = (calls == 0) & ("source" in winners)
    one = (calls == 1) & ("source" in winners)
    narrow = ordinary.calls == calls
    broad = np.zeros_like(narrow)
    for name, proposal, change in options:
        if name not in winners:
            continue
        claims = np.where(change, proposal.calls, calls)
        zero |= claims == 0
        one |= claims == 1
        if proposal is ordinary:
            narrow |= change
        else:
            broad |= change

    # A fill that changes neither a sign nor a physical alias needs
    # no score improvement elsewhere. Resolve all such witnesses on
    # still-empty cells together, including opposing equal-cost fills.
    empty = ~(zero | one)
    for proposal, fill in neutral:
        use = empty & fill
        zero |= use & (proposal.calls == 0)
        one |= use & (proposal.calls == 1)
        if proposal is ordinary:
            narrow |= use
        else:
            broad |= use

    # A local duplicate cannot confirm itself after its conditional
    # witness loses or when there is no independent flank. A wider
    # omission may change the assigned partner
    # of a lone carrier, so require replicated evidence on the free
    # owner when that omission must establish the surviving allele.
    reviewed = ordinary.disputed.copy()
    groups = []
    for b, start in enumerate(grid.starts):
        out = slice(start, grid.starts[b+1] if b+1 < len(grid.starts) else None)
        _, group, counts = np.unique(panel.paths[b], return_inverse=True, return_counts=True)
        if (counts > 1).any():
            reviewed[:, out] |= counts[group, None] > 1
            groups.append((out, group))
    live = zero ^ one
    narrow = live & (ordinary.calls == one) & (narrow | reviewed)
    result = replace(ordinary, calls=np.where(narrow, ordinary.calls, -1),
                     alt_probability=ordinary.alt_probability.copy(), support=ordinary.support.copy(),
                     witness=ordinary.witness.copy(), replicated=ordinary.replicated.copy(),
                     split=np.zeros_like(narrow), disputed=zero & one)
    if joint is not None:
        broad[reviewed] = joint.replicated[reviewed]
        broad &= live & (joint.calls == one)
        use = broad & (~narrow | (abs(joint.alt_probability-.5) < abs(ordinary.alt_probability-.5)))
        _take(result, joint, use)
    # A losing direction is not evidence for painting. Keep genuine
    # subthreshold marginals when no direction was issued or defeated.
    rejected = result.calls < 0
    conflict = result.disputed | (reviewed & rejected & (ordinary.calls >= 0))
    result.alt_probability[conflict] = .5
    result.disputed[:] |= reviewed & rejected
    result.witness[rejected] = False
    result.replicated[rejected] = False
    result.support[rejected] = 0.
    for out, group in groups:
        result.split[:, out] = _splits(group, result.calls[:, out]) & ~rejected[:, out]

    # All tied fits must support the direction. This additional view
    # uses the same reads and cannot nominate, witness or reinstate a bit.
    direction = np.where(rejected, calls, result.calls)
    tested = (ordinary.calls >= 0) | ~rejected
    if joint is not None:
        tested |= joint.calls >= 0
    tested &= ~result.disputed & (direction >= 0)
    if tested.any():
        bound = np.where(direction == 1, 1., 0.)
        visits = 0
        if "source" in winners:
            blank = np.zeros_like(calls, np.int8), np.zeros_like(calls, bool)
            bound = _profile(data, blocks, grid, base, blank)
            visits += 1
        if proposals:
            for view, winner, edits in matched(winners):
                p = _profile(data, blocks, view, winner, edits)
                bound = np.where(direction == 1, np.minimum(bound, p), np.maximum(bound, p))
                visits += 1
        bound[~tested] = np.nan
        result = replace(result, conditioned=bound)
        record["conditional_checks"] = dict(fits=visits, tested=int(tested.sum()))
    return result, record, fitted
