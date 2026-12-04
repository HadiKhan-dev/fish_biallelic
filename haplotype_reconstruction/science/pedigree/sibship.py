"""The run's empirical-Bayes full-sib share of the sibling guard's witnesses (PD23).

A checked witness pair (c, w) of the guard has a signed family-check margin y: the median, over w's ring partners w',
of the trio (c, w, w')'s FEASIBLE log likelihood minus the best of its FS-like, D2-like and NEVER log likelihoods
(PD28), summed over contigs. Read as the log likelihood ratio of "w is a full sib of c" against "w is not", the pair
is a full sib with posterior r = sigmoid(y + logit pi) under the full-sib share pi. The share is a non-decreasing
step function of the pair's relatedness support s = min(support of c, support of w):

- its blocks are the level sets of the isotonic (pool-adjacent-violators) regression of the checks' signs (y > 0) on
  support, pairs of equal support pooled first;
- within a block the share is the fixed point pi = (sum r_i + 1) / (n + 2) with r_i = sigmoid(y_i + logit pi): the
  expectation-maximisation fixed point of the two-class mixture under the rule of succession (the posterior mode
  under a Beta(2, 2) prior, so a block of n checks has a share in [1 / (n + 2), (n + 1) / (n + 2)]);
- adjacent blocks whose shares then decrease are pooled and refitted, so the function is non-decreasing.

The witness's price is max(0, logit pi(s)): its prior full-sib log odds, the cap of its vote. A check whose margin is
exactly 0 carries no evidence and is left out. With no nonzero signed check in the run (no checked pair, or every
median exactly 0) there is no block, and a witness's share comes from its support s, the relatedness stage's share of
its U support units on which the family is its best placement (a frequency, not a posterior), through the rule of
succession the blocks use: pi = (s U + 1) / (U + 2), so the price is at most ln(U + 1). Where blocks exist they replace
the support everywhere, also where their share is at most 1/2: the run's own checks then say that witnesses at that
support are not reliably full sibs, and their votes are withdrawn (price 0). No constant of this estimate is fitted on
known truth. Method: docs/methods/pedigree.md#pd23.
"""

from __future__ import annotations

import math

import numpy as np

from ...contracts.pedigree import SibshipPrior

__all__ = ["block_share", "estimate", "share", "witness_price"]

# Bisection steps on the share's logit (bracket width at most 2 ln(n + 1) < 50): 100 halvings leave an absolute error
# below 1e-28, far below any meaningful scale; a numerical setting, not a model constant.
_BISECTION_STEPS = 100


def _sigmoid(x):
    """Logistic function, stable for any magnitude."""
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))


def block_share(margins: np.ndarray) -> tuple[float, float]:
    """(expected passes sum r_i, share pi) of one block of signed family-check margins (nats).

    The share solves sum_i sigmoid(y_i + t) + 1 = (n + 2) sigmoid(t), t = logit pi. The left side minus the right is
    pi (1 - pi) times the derivative of the concave log posterior sum_i log(pi e^y_i + 1 - pi) + log pi + log(1 - pi),
    so it changes sign once, from positive at pi = 1 / (n + 2) to negative at pi = (n + 1) / (n + 2): bisection on t
    finds the unique fixed point."""
    y = np.asarray(margins, dtype=np.float64)
    n = len(y)
    lo, hi = -math.log1p(n), math.log1p(n)
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if float(_sigmoid(y + mid).sum()) + 1.0 - (n + 2) * float(_sigmoid(mid)) > 0.0:
            lo = mid
        else:
            hi = mid
    passes = float(_sigmoid(y + 0.5 * (lo + hi)).sum())
    return passes, (passes + 1.0) / (n + 2.0)


def _level_sets(passed: np.ndarray, atoms: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Index ranges [start, stop) of the level sets of the isotonic regression of the pass indicators over the atoms
    (ranges of equal support, in increasing support): pool adjacent blocks while the earlier block's pass share is
    at least the later one's (integer cross-multiplication: exact)."""
    stack: list[list[int]] = []  # [start, stop, passes, count]
    for start, stop in atoms:
        stack.append([start, stop, int(passed[start:stop].sum()), stop - start])
        while len(stack) > 1 and stack[-2][2] * stack[-1][3] >= stack[-1][2] * stack[-2][3]:
            last = stack.pop()
            stack[-1][1] = last[1]
            stack[-1][2] += last[2]
            stack[-1][3] += last[3]
    return [(start, stop) for start, stop, _, _ in stack]


def estimate(support: np.ndarray, margins: np.ndarray, support_units: int) -> SibshipPrior:
    """The isotonic empirical-Bayes share of checked witness pairs with ``support`` (share, NaN read as 0) and signed
    family-check ``margins`` (nats), in any order: the result does not depend on the order of the pairs except through
    the summation order inside a block (the caller supplies a canonical order). ``support_units``: the number of
    relatedness support units the supports are shares of, kept for the share without blocks (``share``)."""
    s = np.nan_to_num(np.asarray(support, dtype=np.float64), nan=0.0)
    y = np.asarray(margins, dtype=np.float64)
    if s.shape != y.shape:
        raise ValueError("support and margins must have one value per checked pair")
    keep = y != 0.0
    s, y = s[keep], y[keep]
    order = np.argsort(s, kind="stable")
    s, y = s[order], y[order]
    edges = np.flatnonzero(np.diff(s) > 0.0) + 1
    bounds = np.concatenate(([0], edges, [len(s)])).astype(np.int64) if len(s) else np.zeros(1, dtype=np.int64)
    atoms = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
    stack: list[tuple[int, int, float, float]] = []  # (start, stop, passes, share)
    for start, stop in _level_sets(y > 0.0, atoms):
        stack.append((start, stop, *block_share(y[start:stop])))
        while len(stack) > 1 and stack[-2][3] > stack[-1][3]:
            last = stack.pop()
            first = stack.pop()
            stack.append((first[0], last[1], *block_share(y[first[0]:last[1]])))
    return SibshipPrior(
        np.asarray([s[a] for a, _, _, _ in stack], dtype=np.float64),
        np.asarray([s[b - 1] for _, b, _, _ in stack], dtype=np.float64),
        np.asarray([b - a for a, b, _, _ in stack], dtype=np.int64),
        np.asarray([p for _, _, p, _ in stack], dtype=np.float64),
        np.asarray([q for _, _, _, q in stack], dtype=np.float64),
        int(support_units),
    )


def share(prior: SibshipPrior, support: float) -> float:
    """The full-sib share at ``support`` (NaN read as 0): the block whose lower end is the largest at or below it, the
    first block below every lower end; without blocks (no nonzero signed check in the run) the rule of succession on
    the support units, (s U + 1) / (U + 2), s U of the U = ``prior.support_units`` units placing the sample in the
    family: in [1 / (U + 2), (U + 1) / (U + 2)] like a block of U checks."""
    value = 0.0 if math.isnan(support) else float(support)
    if len(prior.probability) == 0:
        units = prior.support_units
        return (value * units + 1.0) / (units + 2.0)
    k = max(0, int(np.searchsorted(prior.support_lower, value, side="right")) - 1)
    return float(prior.probability[k])


def witness_price(prior: SibshipPrior, support: float) -> float:
    """A witness's price c_w = max(0, logit pi(s)) in nats, s the smaller support of the child and the witness: 0 for a
    share of at most 1/2; finite, since every share is below 1 (at most ln(n + 1) for a block of n checks, ln(U + 1)
    without blocks)."""
    pi = share(prior, support)
    if pi <= 0.5:
        return 0.0
    return math.log(pi / (1.0 - pi))
