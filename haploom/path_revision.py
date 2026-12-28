"""Compare allele revisions at the fitted chromosome's physical source labels.

Flanks may propose a different allele, or witness one already predicted.
Compare directions at the same calibrated confidence. Crediting a sharper
posterior on the reads that produced it would give the revision a second
vote. A supported fill can therefore agree with the original likelihood.
"""

from dataclasses import replace

import numpy as np

from . import path_search
from .local_release import redraw_share
from .path_data import _scores, site_alleles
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
    labels, reversed_bits = edits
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
    bins = np.flatnonzero(write & touched)
    touched &= write
    axis = np.flatnonzero(np.repeat(touched, widths))
    cuts = np.r_[0, np.cumsum(widths[bins])]
    source = np.repeat(bins, widths[bins])
    shape = len(axis), k
    sites = np.empty(len(axis), np.int64)
    alleles = np.empty((*shape, 4))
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
    alleles[flip, 0] = 1.-alleles[flip, 0]
    alleles[flip, 2:] = alleles[flip, 2:][:, ::-1]
    owner = 4*rows + labels[:, axis].T

    def distinct(labels):
        return 1 + np.count_nonzero(np.diff(np.sort(labels, axis=1)), axis=1)

    # Each split adds a name. Even unused local rows remain in the
    # dictionary and retain their share of this marker's redraw event.
    count = grid.rows[source] + distinct(owner) - distinct(rows)
    shares = redraw_share(failure, count)
    labels = np.column_stack((panel.paths[keep], grid.rows[keep]))
    lookup = (grid.offsets[keep, None, None] + labels[:, :, None]*(grid.rows[keep]+1)[:, None, None]
              + labels[:, None, :])
    args = (_view(data.log_ratio, np.float64), data.background, _view(data.heterozygote_skew, np.float64),
            _view(data.persistence, np.float64),
            _view(sites, np.int64), _view(cuts, np.int64), _view(bins*(k+1)**2, np.int64),
            _view(alleles, np.float64), _view(groups, np.int64), _view(shares, np.float64),
            _view(owner, np.int64))

    transfer = scratch.reshape(len(scratch), -1, 2)

    def revise(n):
        scratch[n, keep] = grid.transfer[n, lookup]
        _scores(*args, n, n+1, transfer)

    for _ in grid.map_work(revise, range(len(scratch))):
        pass
    offsets = np.arange(len(grid.rows)+1)*(k+1)**2
    return _Revised(grid.pair, offsets, grid.rows, grid.reset, grid.spans, grid.starts,
                    grid.mass, transfer, grid.map_work)


def _responses(view, panel, messages, bins):
    """Log evidence between fixed exterior messages, summed over both read orders."""
    transfer, offsets, labels, _, _ = view.args(panel.paths, panel.frequency)

    def contract(b):
        names = labels[b]
        width = names[-1]+1
        index = offsets[b] + names[:, None]*width + names[None, :]
        after = path_search._through(messages.left[:, b], transfer[:, index])
        after += messages.right[:, b]
        return np.logaddexp.reduce(after.reshape(len(after), -1), axis=1)

    return np.asarray(list(view.map_work(contract, bins)))


def _competition(data, blocks, grid, panel, calls, proposals, gains, base):
    """Refit each distinct change once. Keep at most one edited transfer table.

    If several bins reverse existing calls, each can hide the gain of
    another. Condition on the fills and nominate the reversals that
    improve their own interval. Linked changes can work better together,
    so keep the complete proposal in the same full comparison.
    """
    width = 1 + len(panel.frequency)
    scratch = np.empty((len(grid.pair), len(grid.rows), width, width, 2))
    gains["source"] = 0.
    blank = bytes(calls.size)
    fits = {blank: base}
    choices = []
    previous = None

    def prepare(proposal, change, need_transfer=False):
        nonlocal previous
        edits = _edits(blocks, grid, panel, proposal, change)
        key = edits[0].tobytes()
        if key == blank:
            return key, grid
        view = None
        if need_transfer or key not in fits:
            view = _compose(data, blocks, grid, panel, edits, scratch, previous)
            previous = edits[0]
        return key, view

    def price(name, proposal, change, key, view):
        if key not in fits:
            fits[key] = path_search.fit(view, panel.paths)
        gains[name] = float(fits[key].score-base.score)
        choices.append((name, proposal, change))
        return fits[key]

    for name, proposal, change in proposals:
        fills = change & (calls < 0)
        bins = np.flatnonzero(np.logical_or.reduceat((change & ~fills).any(axis=0), grid.starts))
        # With zero or one reversal bin both possible subsets already compete.
        screen = len(bins) > 1
        view, anchor = grid, base
        if len(bins) and fills.any():
            key, view = prepare(proposal, fills, screen)
            anchor = price(name+" fills", proposal, fills, key, view)
        if screen:
            messages = view.messages(anchor, flanks=True)
            before = _responses(view, anchor, messages, bins)
        # The complete edit now owns scratch. Consume both flanks before
        # allocating another packed fit at the new allele configuration.
        key, view = prepare(proposal, change, screen)
        if screen:
            delta = (_responses(view, anchor, messages, bins)-before).sum(axis=1)
            del messages, before
        price(name, proposal, change, key, view)
        if screen:
            keep = delta >= -path_search._SCORE_TOLERANCE
            if keep.any() and not keep.all():
                take = np.zeros(len(grid.starts), bool)
                take[bins] = keep
                mask = fills | (change & np.repeat(take, np.diff(np.r_[grid.starts, calls.shape[1]])))
                price(name+" conditional", proposal, mask, *prepare(proposal, mask))
    return choices, max(fits.values(), key=lambda p: p.score)


def _take(result, proposal, use):
    """Move an allele and the evidence for its release together."""
    for field in ("calls", "alt_probability", "support", "witness", "split"):
        getattr(result, field)[use] = getattr(proposal, field)[use]


def compare(data, blocks, grid, panel, ordinary, joint, span, *, base=None):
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
    record = dict(operation="revision", span=span, gains={}, winners=["source"])
    if joint is not None:
        # The longer omission changes the witness inside its own span.
        # Preserve ordinary fills elsewhere in this same scored proposal.
        # A competing replacement on either flank remains a separate test.
        first, stop = span
        end = grid.starts[stop] if stop < len(grid.starts) else calls.shape[1]
        outside = (calls < 0) & (ordinary.calls >= 0)
        outside[:, grid.starts[first]:end] = False
        _take(joint, ordinary, outside)
    proposals = []
    for name, proposed in (("block", ordinary), ("tract", joint)):
        if proposed is None:
            continue
        change = (proposed.calls >= 0) & (proposed.calls != calls)
        if change.any():
            proposals.append((name, proposed, change))
    if base is None:
        base = path_search.fit(grid, panel.paths)
    if not proposals:
        return ordinary, record, base

    options, fitted = _competition(data, blocks, grid, panel, calls, proposals, record["gains"], base)
    top = max(record["gains"].values())
    winners = [key for key, gain in record["gains"].items() if top-gain <= path_search._SCORE_TOLERANCE]
    record["winners"] = winners

    # Keep confirmations of unchanged calls. Rejected changes cannot
    # provide either a new bit or its probability on the next pass.
    confirmed = ordinary.calls == calls
    result = replace(ordinary, calls=np.where(confirmed, ordinary.calls, -1),
                     alt_probability=ordinary.alt_probability.copy(), support=ordinary.support.copy(),
                     witness=ordinary.witness.copy(), split=ordinary.split.copy(),
                     disputed=ordinary.disputed.copy())
    zero = (calls == 0) & ("source" in winners)
    one = (calls == 1) & ("source" in winners)
    for name, proposal, change in options:
        if name not in winners:
            continue
        claims = np.where(change, proposal.calls, calls)
        zero |= claims == 0
        one |= claims == 1
        # Retain the less certain support if two fits witness a bit.
        use = change & ((result.calls < 0) |
                        (abs(proposal.alt_probability-.5) < abs(result.alt_probability-.5)))
        _take(result, proposal, use)
    # The ordinary omission tests each row against all its external
    # evidence. A wider omission can propose an edit, but its silence
    # elsewhere cannot contradict a witnessed allele. Keep the ordinary
    # unresolved labels and actual disagreements between winning calls.
    conflict = zero & one
    result.disputed[:] |= conflict
    result.calls[result.disputed] = -1
    result.alt_probability[conflict] = .5
    rejected = result.calls < 0
    result.witness[rejected] = False
    result.support[rejected] = 0.
    # A split requires opposing retained witnesses on the same label.
    # A surviving confirmation alone is insufficient.
    for b, start in enumerate(grid.starts):
        out = slice(start, grid.starts[b+1] if b+1 < len(grid.starts) else None)
        if result.split[:, out].any():
            _, group = np.unique(panel.paths[b], return_inverse=True)
            result.split[:, out] = _splits(group, result.calls[:, out]) & ~rejected[:, out]
    return result, record, fitted
