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

from . import path_revision, path_search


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
    renderings: int
    sequence_range: tuple[float, float]
    omission_range: tuple[float, float]

    @property
    def margin(self):
        return min(self.total, self.sequence)

    @property
    def conflict(self):
        lo, hi = self.sequence_range
        tol = path_search._SCORE_TOLERANCE
        return min(self.total, lo) < -tol and max(self.total, hi) > tol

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


def _project(grid, blocks, data, gaps, high, words, covered):
    """Preserve every available word. Complete missing tracts coherently.

    One donor history per transmitted slot proposes the previously
    unavailable labels. These physical histories allow changes at positive
    map gaps even inside a bin. The mixing weights combine conflicting
    renderings and supply no independent vote on founder count.
    """
    length = len(gaps) + 1
    bins = np.repeat(np.arange(len(grid.starts)), np.diff(np.r_[grid.starts, length]))
    if covered.all():
        return high, 0, 0

    # Use the same ordered high-to-low history as the mapped trial.
    # Only the shadow restores the high name wherever it is available.
    original = high.paths[bins]
    np.copyto(words, original, where=covered)
    differences = words != original
    del original, covered
    changed = int(differences.sum())
    slots = int(differences.any(axis=0).sum())
    del differences, bins

    # The original paths and their entire prior stay fixed. Only the
    # projected slot emissions change. Refit from the common start.
    m = len(high.frequency)
    scratch = np.empty((len(grid.pair), len(grid.rows), m+1, m+1, 2))
    empty = np.zeros((m, length), np.int8)
    view = path_revision._compose(data, blocks, grid, high, (empty, empty.view(bool)), scratch,
                                  spelling=words)
    return path_search.fit(view, high.paths), changed, slots


def compare(grid, blocks, data, gaps, high, low, owners):
    """Compare two ordinary fitted candidates of different widths on one span.

    Gaps are in concatenated site order. The comparison is independent
    of the incumbent. A multi-row change pays the successive unordered
    row charges once for the group. No one-row veto is applied to the
    entire group. Mix tied physical spellings in likelihood space.
    Keep the range of individual challenges and their fixed-weight
    sample omissions visible. Work per spelling is O(N L m²).
    """
    m, k = len(high.frequency), len(low.frequency)
    if not 0 < k < m:
        raise ValueError("expected the wider fitted panel first")
    code = fsum(path_search._row_charge(grid, j, multiplicity=j) for j in range(k+1, m+1))
    covered, variants = owners
    total = float(high.score-low.score)
    delta = high.log_likelihood-low.log_likelihood
    sequence = []
    sites = slots = 0
    converged = high.converged and low.converged
    lo, hi = np.inf, -np.inf
    price = -np.inf
    omitted = np.full_like(delta, -np.inf)
    for words, _, weight in variants:
        shadow, changed, affected = _project(grid, blocks, data, gaps, high, words, covered)
        sites, slots = max(sites, changed), max(slots, affected)
        converged = converged and shadow.converged
        value = float(high.score-shadow.score-code)
        sequence.append(value)
        difference = high.log_likelihood-shadow.log_likelihood
        removed = np.minimum(total-delta, value-difference)
        lo = min(lo, float(removed.min(initial=min(total, value))))
        hi = max(hi, float(removed.max(initial=min(total, value))))
        # The lower likelihood is the denominator of the contrast.
        price = np.logaddexp(price, weight-value)
        np.logaddexp(omitted, weight-value+difference, out=omitted)
    common = Counter(path_search._signature(high.paths)) & Counter(path_search._signature(low.paths))
    return Comparison(total, float(-price), code, delta, omitted-price,
                      sites, slots, m-common.total()-slots, bool(converged), len(sequence),
                      (min(sequence), max(sequence)), (lo, hi))
