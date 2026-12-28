"""Founder count evidence on one ordered set of observations.

The ordinary fit tests the total change. A second fit asks how much of
that gain needs sequence absent from the smaller panel. The same emitted
slots still carry the reads in this comparison. Improving their linkage
or saving a recurrent switch cannot by itself establish another founder.
Both contrasts use the same observations and must never be added.
"""

from collections import Counter
from dataclasses import dataclass
from math import fsum

import numpy as np

from . import path_novelty, path_revision, path_search


@dataclass(frozen=True)
class Comparison:
    """Nats, positive for more founders, on fixed candidate fits.

    Deltas are per-sample log likelihood differences in input order.
    Total includes the ordinary frequency and path charges. Sequence
    is the same-width difference less the common independent row code.
    A conflict can support more transmitted words than independent
    sequences. Preserve those words when nominating the next join.
    """

    total: float
    sequence: float
    code: float
    total_delta: np.ndarray
    sequence_delta: np.ndarray
    changed_sites: int
    changed_slots: int
    reused_slots: int
    converged: bool

    @property
    def margin(self):
        return min(self.total, self.sequence)

    @property
    def conflict(self):
        return self.margin < -path_search._SCORE_TOLERANCE and (
            max(self.total, self.sequence) > path_search._SCORE_TOLERANCE)

    @property
    def omission_range(self):
        """Omit the same person from both sums. No posterior is refitted."""
        removed = np.minimum(self.total - self.total_delta, self.sequence - self.sequence_delta)
        return float(removed.min(initial=self.margin)), float(removed.max(initial=self.margin))

    @property
    def ambiguous(self):
        lo, hi = self.omission_range
        tol = path_search._SCORE_TOLERANCE
        return self.conflict or (lo <= tol and hi >= -tol)


def _coverage(high, low, bins, gaps):
    """A shared plateau has to be spellable by a single actual donor."""
    starts = np.r_[0, 1 + np.flatnonzero(gaps)]
    widths = np.diff(np.r_[starts, len(bins)])
    covered = np.empty((len(bins), high.shape[1]), bool)
    for i, word in enumerate(high.T):
        same = low == word[:, None]
        supported = np.logical_and.reduceat(same[bins], starts, axis=0).any(axis=1)
        covered[:, i] = np.repeat(supported, widths)
    return covered


def _project(grid, blocks, data, gaps, high, low):
    """Preserve every available word. Complete missing tracts coherently.

    One donor history per transmitted slot proposes the previously
    unavailable labels. These physical histories allow changes at positive
    map gaps even inside a bin. Donor probabilities and deletion profiles
    add no evidence to the final read comparison.
    """
    length = len(gaps) + 1
    bins = np.repeat(np.arange(len(grid.starts)), np.diff(np.r_[grid.starts, length]))
    covered = _coverage(high.paths, low.paths, bins, gaps)
    if covered.all():
        return high, 0, 0

    pooled, _, emitted, _ = path_novelty.conditional(data, blocks, grid, high)
    donors, groups = path_novelty.descriptors(blocks, grid, low.paths)
    rates = -np.expm1(-path_search.REDRAWS_PER_MORGAN * gaps)
    owners, _, _ = path_novelty.histories(
        (pooled, None, emitted, None), donors, groups, rates, grid.map_work)
    del pooled, donors, groups, emitted
    words = low.paths[bins[:, None], owners]
    del owners
    original = high.paths[bins]
    np.copyto(words, original, where=covered)
    differences = words != original
    del original, covered
    changed = int(differences.sum())
    slots = int(differences.any(axis=0).sum())
    del differences, bins

    # The original paths and their entire prior stay fixed. Only the
    # projected slot emissions change. Starting with the same frequencies
    # includes the previous point in the ordinary bounded fit.
    m = len(high.frequency)
    scratch = np.empty((len(grid.pair), len(grid.rows), m+1, m+1, 2))
    empty = np.zeros((m, length), np.int8)
    view = path_revision._compose(data, blocks, grid, high, (empty, empty.view(bool)), scratch,
                                  spelling=words)
    return path_search.fit(view, high.paths, high.frequency), changed, slots


def compare(grid, blocks, data, gaps, high, low):
    """Compare two ordinary fitted candidates of different widths on one span.

    Gaps are in concatenated site order. The comparison is independent
    of the incumbent. A multi-row change pays the successive unordered
    row charges once for the group. No one-row veto is applied to the
    entire group. Work is O(N L m²) for m transmitted rows, using the
    existing donor and two-channel revision workspaces in succession.
    """
    m, k = len(high.frequency), len(low.frequency)
    if not 0 < k < m:
        raise ValueError("expected the wider fitted panel first")
    code = fsum(path_search._row_charge(grid, j, multiplicity=j) for j in range(k+1, m+1))
    shadow, sites, slots = _project(grid, blocks, data, gaps, high, low)
    common = Counter(path_search._signature(high.paths)) & Counter(path_search._signature(low.paths))
    return Comparison(float(high.score - low.score), float(high.score - shadow.score - code), code,
                      high.log_likelihood - low.log_likelihood,
                      high.log_likelihood - shadow.log_likelihood, sites, slots, m-common.total()-slots,
                      bool(high.converged and low.converged and shadow.converged))
