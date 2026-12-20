"""Fixed-K GEM fit of a panel and its frequencies under the copying model.

Owns LS05-LS07; does not access files, clocks, environment or execution resources.
Method: docs/methods/selection.md#ls05.
A frequency-only tail checks flips on every iterate. Intermediate rows
stay in trajectory order; posterior arrays are evaluated before output canonicalization.

The first update is a frequency EM step. After it, while the current E-step has positive expected
complete-emission flip gains, an update is one joint GEM step from that E-step: the
frequency M-step (MAP with one extra count spread uniformly) together with, at each site, the flip
of the founder with the largest gain (at most one founder per site; a tied site keeps its alleles).
Otherwise an update is a frequency EM step (kept
when the objective does not drop by more than the tolerance) followed by the flip check at the new
frequencies and, at a GEM stationary point, the exact conditional one-bit escapes. The fit stops at
a conditional fixed point; a flip that would duplicate a row stops it (a K change belongs to the
outer search). The update backstop is reported (termination "update_backstop").

A fit is returned with its rows in canonical (lexicographic) order, with frequencies and per-row
posteriors permuted together. GEM flips can move rows past one another, so canonical output makes
row-set identity independent of the trajectory for byte-keyed comparisons, ties and records.

Founders (or single exact flips) whose gains lie within FLIP_TIE (relative) of the largest are
compared by the exact objective after each flip. A remaining tie between different panels stops
the ascent (keep-current, a stated prior: termination "tied_flips" / "tied_exact_flips").
"""

from __future__ import annotations

import bisect
from collections.abc import Callable
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from ...contracts.selection import PathFit
from ...core.ties import TieCensus, census, fixed_policy
from .objective import ContextFounders, edit_ball_code, regularizer
from .parameters import (
    BATCH_SNAPS_MAX_CALLS,
    BATCH_SNAPS_MAX_STEPS,
    EXACT_FIRST_UPDATE_MAX_K,
    FLIP_TIE,
    SNAP_MAX_ITERATIONS,
    PathSearchParameters,
)
from ..shared.copying_model import COUNTS, EXACT, FLIPS, PathState, PathWorkspace, PreparedBlock, WorkspaceBuffers

__all__ = [
    "PathFit",
    "canonical",
    "canonical_order",
    "fit_fixed",
    "fit_posteriors",
    "has_duplicate_rows",
    "posteriors",
    "tied_within",
    "unique_rows",
]


def tied_within(values: NDArray[np.float64], tie: float = FLIP_TIE, *, reverse: bool = False) -> np.ndarray:
    """Apply selection.gem.flip_tie: one relative band anchored at the maximum.

    Return ascending flat indices. This stated keep-current rule never reverses;
    ``reverse`` is accepted explicitly for convention tests. Input is not mutated.
    """
    flat: np.ndarray = np.ravel(values)  # NumPy 2.5 stubs drop the no-argument float64 .max() overload on py3.11
    if flat.size == 0:
        return np.empty(0, dtype=np.int64)
    best = float(flat.max())
    return np.flatnonzero(flat >= best - tie * abs(best))


def _non_colliding_combined(panel: NDArray[np.int64], combined: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Symmetric maximal subset of row flips in ``combined`` whose target rows avoid all row collisions."""
    if not combined.any():
        return combined
    trial_all = np.where(combined, 1 - panel, panel)
    if not has_duplicate_rows(trial_all):
        return combined
    touched = combined.any(axis=1)
    target_counts: dict[bytes, int] = {}
    row_bytes: list[bytes] = []
    for r in range(len(panel)):
        rb = np.ascontiguousarray(trial_all[r], dtype=np.int8).tobytes()
        row_bytes.append(rb)
        target_counts[rb] = target_counts.get(rb, 0) + 1
    out = combined.copy()
    for r in range(len(panel)):
        if touched[r] and target_counts[row_bytes[r]] > 1:
            out[r, :] = False
    return out


def _tied_move(panel, frequencies, moves, workspace, objective, tolerance=1e-6):
    """Among tied GEM moves ((founder, sites to flip), gains within FLIP_TIE), the one whose flipped
    panel has the best exact objective, as (founder, changed, trial panel, trial log likelihood).
    Moves that duplicate a row are skipped ("collision" when every move does). Objectives within
    FLIP_TIE x |best objective gain| of the best are tied: when multiple distinct moves tie (e.g.,
    independent or unobserved prior flips across founders with f != 0.5), test flipping the entire
    tie class simultaneously (row-permutation invariant) and accept if it avoids row collisions and
    improves strictly over every single tied move; otherwise return None (mutually-exclusive tie:
    keep-current). Evaluate all founder moves (at most K). A larger class can
    only be a set of one-bit moves already tied by exact gain. Find any
    collisions in O(K²L) and score a surviving singleton or the joint move
    without repeating a full likelihood calculation per site.
    """
    if len(moves) > len(panel):
        collisions = set()
        for i in range(len(panel)):
            for j in range(i):
                diff = np.flatnonzero(panel[i] != panel[j])
                if len(diff) == 1:
                    collisions.add((i, int(diff[0])))
                    collisions.add((j, int(diff[0])))
        valid = [(i, indices) for i, indices in moves if (i, int(indices[0])) not in collisions]
        if not valid:
            return "collision"
        combined = np.zeros(panel.shape, dtype=bool)
        for founder, changed in valid:
            combined[founder, changed] = True
        safe_combined = _non_colliding_combined(panel, combined)
        if safe_combined.any():
            trial_all = np.where(safe_combined, 1 - panel, panel)
            if not has_duplicate_rows(trial_all):
                all_score = workspace.state(trial_all, frequencies, COUNTS)["log_likelihood"]
                all_gain = (
                    all_score
                    + regularizer(trial_all, frequencies, site_frequency=workspace.prepared.site_frequency)
                    - objective
                )
                if all_gain > tolerance:
                    return -1, safe_combined, trial_all, all_score
        return None
    candidates = []
    for founder, changed in moves:
        trial = panel.copy()
        trial[founder, changed] = 1 - trial[founder, changed]
        if has_duplicate_rows(trial):
            continue
        score = workspace.state(trial, frequencies, COUNTS)["log_likelihood"]
        gain = score + regularizer(trial, frequencies, site_frequency=workspace.prepared.site_frequency) - objective
        candidates.append((gain, founder, changed, trial, score))
    if not candidates:
        return "collision"
    best = max(candidate[0] for candidate in candidates)
    tied = [candidate for candidate in candidates if candidate[0] >= best - FLIP_TIE * abs(best)]
    if len(tied) == 1:
        _gain, founder, changed, trial, score = tied[0]
        return founder, changed, trial, score
    combined = np.zeros(panel.shape, dtype=bool)
    for _gain, founder, changed, _trial, _score in tied:
        combined[founder, changed] = True
    safe_combined = _non_colliding_combined(panel, combined)
    if safe_combined.any():
        trial_all = np.where(safe_combined, 1 - panel, panel)
        if not has_duplicate_rows(trial_all):
            all_score = workspace.state(trial_all, frequencies, COUNTS)["log_likelihood"]
            all_gain = (
                all_score
                + regularizer(trial_all, frequencies, site_frequency=workspace.prepared.site_frequency)
                - objective
            )
            if all_gain > tolerance and all_gain > best + max(tolerance, FLIP_TIE * abs(best)):
                return -1, safe_combined, trial_all, all_score
    return None


def canonical_order(panel: NDArray[np.int64]) -> np.ndarray:
    """Permutation putting distinct binary rows in lexicographic order (stable)."""
    panel = np.asarray(panel)
    if len(panel) <= 1 or panel.shape[1] == 0:
        return np.arange(len(panel))
    return np.lexsort(panel.T[::-1])


def unique_rows(
    matrix: NDArray[np.integer], *, return_index: bool = False, return_inverse: bool = False
) -> NDArray[np.integer] | tuple[NDArray[np.integer], ...]:
    """``np.unique(matrix, axis=0, ...)`` of a 2-D integer matrix (rows in lexicographic order; index
    = first occurrence; inverse 1-D), computed with a stable lexsort. numpy 2.4's ``axis=0`` path
    builds a new structured dtype on every call and never frees it (~56 KB per call at 200 sites).
    Stable lexsort avoids accumulating that allocation on every GEM update."""
    rows = np.asarray(matrix)
    n = rows.shape[0]
    if n == 0 or rows.shape[1] == 0:
        unique = rows[: min(n, 1)].copy()
        first: NDArray[np.intp] = np.zeros(len(unique), dtype=np.intp)
        inverse = np.zeros(n, dtype=np.intp)
    else:
        order = np.lexsort(rows.T[::-1])
        ordered = rows[order]
        new = np.ones(n, dtype=bool)
        new[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
        unique = ordered[new]
        first = order[new]
        inverse = np.empty(n, dtype=np.intp)
        inverse[order] = np.cumsum(new) - 1
    if not (return_index or return_inverse):
        return unique
    return (unique,) + ((first,) if return_index else ()) + ((inverse,) if return_inverse else ())


def has_duplicate_rows(matrix: NDArray[np.int64]) -> bool:
    """Two rows of a 2-D array are equal."""
    rows = np.ascontiguousarray(matrix)
    return len({row.tobytes() for row in rows}) < len(rows)


def canonical(
    panel: NDArray[np.int64], frequencies: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Distinct rows in lexicographic order with their summed (renormalised) frequencies."""
    panel = np.ascontiguousarray(panel, dtype=np.int64)
    if len(panel) == 0:
        return panel.copy(), np.empty(0, dtype=np.float64)
    unique, inverse = unique_rows(panel, return_inverse=True)
    if frequencies is None:
        frequencies = np.full(len(panel), 1.0 / len(panel))
    mass = np.bincount(inverse, weights=frequencies, minlength=len(unique))
    # unique_rows keeps the int64 dtype of the panel; its signature is typed for any integer matrix
    return cast(NDArray[np.int64], unique), mass / mass.sum()


def posteriors(state: PathState, panel: NDArray[np.int64]) -> tuple[np.ndarray, np.ndarray]:
    """(allele_probability, occupancy) of a fit from its final E-step."""
    current = expit(-state["conditional_flip_gains"])
    return np.where(panel == 1, current, 1 - current), state["occupancy"][:-1]


def fit_posteriors(
    panel: NDArray[np.int64],
    frequencies: NDArray[np.float64],
    prepared: PreparedBlock,
    buffers: WorkspaceBuffers | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The (allele_probability, occupancy) a fit ending at (panel, frequencies) reports."""
    workspace = PathWorkspace(len(panel), prepared, buffers)
    return posteriors(workspace.state(panel, frequencies, EXACT), panel)


def _map_frequencies(state, founders):
    """MAP founder frequencies from copy/redraw counts, excluding the unknown state.

    One extra count is spread uniformly over the founder rows.
    """
    counts = (state["initial_copy_counts"] + state["redraw_destination_counts"])[:-1]
    return (counts + 1.0 / founders) / (counts.sum() + 1.0)


def _frequency_step(panel, frequencies, workspace):
    """One MAP EM step of the frequencies at a fixed panel (one extra count spread uniformly)."""
    state = workspace.state(panel, frequencies, COUNTS)
    return _map_frequencies(state, len(panel))


def refit_frequencies(panel, frequencies, score, value_of, workspace, tolerance, backstop):
    """Frequency EM at a fixed panel while each accepted iterate raises ``value_of(frequencies, score)`` by more
    than ``tolerance``; returns (frequencies, score, value, accepted iterates).

    The stopping rule is plain EM's: stop where one EM step from the current frequencies would not rise by more
    than the tolerance. Between such checks the iterates are accelerated by squared extrapolation (SQUAREM,
    Varadhan & Roland 2008, steplength S3): from f0, with r = F(f0) - f0 and v = F(F(f0)) - 2 F(f0) + f0, the
    extrapolate f0 - 2 a r + a^2 v (a = -|r|/|v| <= -1, moved halfway towards -1 until every frequency is
    positive) is stabilised by one EM step and kept only if it is at least as good as the plain step F(f0), which
    is kept otherwise. EM's fixed points are SQUAREM's. At low depth, where EM's convergence rate approaches one,
    a cycle of three likelihood passes replaces many single steps."""
    value = value_of(frequencies, score)
    accepted = 0
    for _ in range(backstop):
        first = _frequency_step(panel, frequencies, workspace)
        first_score = workspace.state(panel, first, COUNTS)["log_likelihood"]
        first_value = value_of(first, first_score)
        if not first_value > value + tolerance:
            break
        best = (first, first_score, first_value)
        second = _frequency_step(panel, first, workspace)
        r, v = first - frequencies, second - 2.0 * first + frequencies
        r_norm, v_norm = float(np.sqrt(r @ r)), float(np.sqrt(v @ v))
        if v_norm > 0.0 and np.isfinite(v_norm) and np.isfinite(r_norm):
            alpha = min(-r_norm / v_norm, -1.0)
            if np.isfinite(alpha):
                while alpha < -1.0 - 1e-3:
                    extrapolate = frequencies - 2.0 * alpha * r + alpha * alpha * v
                    if np.all(extrapolate > 0.0):
                        stabilised = _frequency_step(panel, extrapolate / extrapolate.sum(), workspace)
                        stabilised_score = workspace.state(panel, stabilised, COUNTS)["log_likelihood"]
                        stabilised_value = value_of(stabilised, stabilised_score)
                        if np.isfinite(stabilised_value) and stabilised_value >= first_value:
                            best = (stabilised, stabilised_score, stabilised_value)
                        break
                    alpha = (alpha - 1.0) / 2.0
        frequencies, score, value = best
        accepted += 1
    return frequencies, score, value, accepted


def _site_flips(positive: NDArray[np.float64]) -> NDArray[np.bool_] | None:
    """The joint GEM step's allele flips from one E-step's positive expected complete-emission gains (K x L, zero
    where a gain does not exceed the tolerance): at each site the founder with the largest gain. Complete-data
    gains add over sites but not over founders at one site, so at most one founder flips per site and the step's
    complete-data gain is the sum of the chosen gains: the largest gain at each untied site, positive whenever a
    mask is returned. Tied sites are left out, so the gain need not reach a single founder's whole-row gain. A site
    whose two largest gains lie within FLIP_TIE (relative) of each other keeps its alleles
    (no row-order choice).
    None when no site has an untied positive gain."""
    k, length = positive.shape
    if k == 0 or length == 0:
        return None
    if k == 1:
        mask = positive > 0
        return mask if mask.any() else None
    sites = np.arange(length)
    order = np.argsort(-positive, axis=0, kind="stable")
    top = positive[order[0], sites]
    second = positive[order[1], sites]
    chosen = (top > 0) & ~(second >= top - FLIP_TIE * np.abs(top))
    if not chosen.any():
        return None
    mask = np.zeros(positive.shape, dtype=bool)
    mask[order[0, chosen], sites[chosen]] = True
    return mask


def _batch_halve_size(
    gains: NDArray[np.float64], *, relative: float | None = None, absolute: float | None = None
) -> int:
    """Next batch size strictly below ``len(gains)`` (at least 2), or 0 to break, never splitting
    a tie class of ``gains`` (sorted descending) around ``half = len(gains) // 2``."""
    n = len(gains)
    half = n // 2
    c_lo = half
    while c_lo > 0:
        prev = float(gains[c_lo - 1])
        curr = float(gains[c_lo])
        tol = relative * abs(prev) if relative is not None else float(absolute)
        if prev - curr <= tol:
            c_lo -= 1
        else:
            break
    c_hi = half + 1
    while c_hi < n:
        prev = float(gains[c_hi - 1])
        curr = float(gains[c_hi])
        tol = relative * abs(prev) if relative is not None else float(absolute)
        if prev - curr <= tol:
            c_hi += 1
        else:
            break
    if c_lo >= 2:
        return c_lo
    if 2 <= c_hi < n:
        return c_hi
    return 0


def _batch_escape(panel, frequencies, exact, tolerance, workspace, objective):
    """Escape a stationary GEM point by every improving exact one-bit flip at once; (trial panel, its log
    likelihood) or None, when the caller takes the single-flip step.

    Per site the founder with the largest exact gain is flipped when that gain exceeds the tolerance and no other
    founder's gain at the site ties it (FLIP_TIE; a tied site keeps its alleles rather than take a row-order
    choice). Flips at different sites interact only through the copying posteriors, so the batch is evaluated by
    the exact objective and kept only when its gain reaches the largest single exact gain, the gain of the
    single-flip step it replaces; otherwise the prefix of whole gain tie classes around half is tried, down to two
    sites (never splitting a tied gain class by ascending genomic index). A batch that would make two rows equal
    is not taken. The escape condition and the fixed points are unchanged; at low depth, where hundreds of
    single-bit escapes each cost a full GEM update, one batch takes their place."""
    if exact.shape[0] < 1 or exact.shape[1] < 1:
        return None
    sites = np.arange(exact.shape[1])
    order = np.argsort(-exact, axis=0, kind="stable")
    top = exact[order[0], sites]
    second = exact[order[1], sites] if exact.shape[0] > 1 else np.full(len(sites), -np.inf)
    tied = second >= top - FLIP_TIE * np.abs(top)
    chosen = np.flatnonzero((top > tolerance) & ~tied)
    chosen = chosen[np.argsort(-top[chosen], kind="stable")]
    target = float(exact.max())
    while len(chosen) >= 2:
        trial = panel.copy()
        rows = order[0, chosen]
        trial[rows, chosen] = 1 - trial[rows, chosen]
        if not has_duplicate_rows(trial):
            trial_score = workspace.state(trial, frequencies, COUNTS)["log_likelihood"]
            if trial_score + regularizer(trial, frequencies, site_frequency=workspace.prepared.site_frequency) - objective >= target:
                return trial, trial_score
        next_size = _batch_halve_size(top[chosen], relative=FLIP_TIE)
        if next_size == 0:
            break
        chosen = chosen[:next_size]
    return None


def _census_top(kind, key, values, sink):
    """Valley census of a GEM choice: the two largest candidates (negated, best first)."""
    flat = np.sort(np.ravel(values))[::-1][:2]
    census(kind, key, [-float(value) for value in flat], sink=sink)


def _batch_snaps(
    panel,
    frequencies,
    proposals,
    top,
    value,
    tolerance,
    workspace,
    selection,
    *,
    max_trials: int = BATCH_SNAPS_MAX_STEPS,
    calls: list[int] | None = None,
):
    """Several context snaps at once: (trial panel, its log likelihood, its selection value, flips) or None, when the
    caller takes the single step. ``proposals``: (bound, row, site) of every snap; ``top``: the largest bound.
    Halving never splits a tied bound class around ``len(chosen) // 2`` and evaluates at most ``max_trials``
    non-duplicate batches (recording each ``selection`` call in ``calls[0]`` when supplied)."""
    if max_trials <= 0:
        return None
    by_site: dict[int, list[tuple[float, int]]] = {}
    for bound, k, site in proposals:
        by_site.setdefault(site, []).append((bound, k))
    chosen = []
    for site, entries in by_site.items():
        entries.sort(key=lambda entry: -entry[0])
        if entries[0][0] > tolerance and not (len(entries) > 1 and entries[1][0] >= entries[0][0] - tolerance):
            chosen.append((entries[0][0], site, entries[0][1]))
    chosen.sort(key=lambda entry: (-entry[0], entry[1]))
    trials_run = 0
    while len(chosen) >= 2 and trials_run < max_trials:
        trial = panel.copy()
        for _bound, site, k in chosen:
            trial[k, site] = 1 - trial[k, site]
        if not has_duplicate_rows(trial):
            trials_run += 1
            if calls is not None:
                calls[0] += 1
            trial_score = workspace.state(trial, frequencies, COUNTS)["log_likelihood"]
            trial_value = selection(trial, frequencies, trial_score)
            if trial_value - value >= top:
                return trial, trial_score, trial_value, len(chosen)
        gains = np.fromiter((entry[0] for entry in chosen), dtype=np.float64, count=len(chosen))
        next_size = _batch_halve_size(gains, absolute=tolerance)
        if next_size == 0:
            break
        chosen = chosen[:next_size]
    return None


def _best_snap_move(panel: NDArray[np.int64], tied_mask: NDArray[np.bool_], *, reverse: bool) -> tuple[int, int]:
    """Exact (row, site) in ``tied_mask`` whose single-bit flip yields the lexicographically smallest (largest under
    ``reverse=True``) canonically sorted panel.

    For any fixed row ``k`` with distinct binary rows ``S``, if ``X < Y`` then inserting ``X`` into ``S \\ {S[k]}``
    gives a strictly smaller sorted panel than inserting ``Y``. Every ``1 -> 0`` flip strictly decreases the sorted
    panel and every ``0 -> 1`` flip strictly increases it, so at most one candidate per row can win (smallest tied
    site in the preferred flip direction if any exists, else largest tied site in the opposite direction). Reduces
    comparison from ``O(K^2 L^2 log K)`` to ``O(K^2 L)`` with identical output."""
    rows, length = panel.shape
    if int(panel.min()) < 0 or int(panel.max()) > 1:
        best_key: bytes | None = None
        best_move: tuple[int, int] = (0, 0)
        for k, site in zip(*np.nonzero(tied_mask), strict=True):
            ki, si = int(k), int(site)
            panel[ki, si] = 1 - panel[ki, si]
            key = panel[canonical_order(panel)].tobytes()
            panel[ki, si] = 1 - panel[ki, si]
            if best_key is None or (key > best_key if reverse else key < best_key):
                best_key, best_move = key, (ki, si)
        return best_move
    prefer_val = 0 if reverse else 1
    pref = tied_mask & (panel == prefer_val)
    cands: list[tuple[int, int]] = []
    if pref.any():
        for k in np.flatnonzero(pref.any(axis=1)):
            ki = int(k)
            cands.append((ki, int(np.argmax(pref[ki]))))
    else:
        for k in np.flatnonzero(tied_mask.any(axis=1)):
            ki = int(k)
            cands.append((ki, length - 1 - int(np.argmax(tied_mask[ki, ::-1]))))
    if len(cands) == 1:
        return cands[0]
    row_keys = [row.tobytes() for row in np.packbits(panel == 1, axis=1)]
    order = sorted(range(rows), key=row_keys.__getitem__)
    sorted_keys = [row_keys[r] for r in order]
    pos_of = [0] * rows
    for pos, r in enumerate(order):
        pos_of[r] = pos
    best_packed: bytes | None = None
    best_pair = cands[0]
    for ki, si in cands:
        buf = bytearray(row_keys[ki])
        buf[si >> 3] ^= 1 << (7 - (si & 7))
        fkey = bytes(buf)
        pk = pos_of[ki]
        rem = sorted_keys[:pk] + sorted_keys[pk + 1 :]
        ins = bisect.bisect_left(rem, fkey)
        cand_key = b"".join((*rem[:ins], fkey, *rem[ins:]))
        if best_packed is None or (cand_key > best_packed if reverse else cand_key < best_packed):
            best_packed, best_pair = cand_key, (ki, si)
    return best_pair


def _context_snaps(
    panel, frequencies, score, workspace, context, selection, search_config, *, reverse: bool = False
):
    """Selection-aware one-bit completion of a context round's fit.

    The GEM climbs the context-free objective, so an allele the data do not inform (exact one-bit likelihood gain
    ~0) stays wherever the trajectory left it, although the selection objective prefers it to agree with the claiming
    founder's context call. Here each step is judged by the selection objective. For each (founder f, row k) pair of
    one shortest description of the panel (``ContextFounders.matched``, canonical choice), every called site where k
    differs from f is a proposal. Its lower bound is the exact one-bit likelihood gain (fixed frequencies) plus the
    edit-code saving of that matched pair, log V(n_f, d) - log V(n_f, d - 1): the current description stays feasible
    after the flip, so the selection value rises by at least the bound. A step needs the largest bound above the
    decision tolerance; the bounds within the tolerance of that largest one are one tie class (one band, not a chain),
    decided by content: the flip whose resulting panel, rows in canonical order, has the smallest bytes (largest under
    ``reverse=True``; streamed: only that trial is kept). Its bound is strictly positive and the step is accepted only
    if the recomputed value rises. Flips that would make two rows equal are not proposed (changing K belongs to the
    outer search). Each step solves one matching and scores one panel, O(K^3 + K L), plus O(K L log K) per tie-class
    member.

    The proposals are taken together when they can be, at most one per site (the largest bound; a site
    whose two largest bounds lie within the tolerance keeps its alleles): the bounds of different sites add for the
    edit code (one matched pair's savings grow as its distance falls) but not for the likelihood, so the batch is
    judged by the recomputed selection value and kept only when its rise reaches the largest single bound; otherwise
    the half with the larger bounds is tried, down to two flips, and then the single step above. The frequencies are
    refitted at the fixed panel (while the selection objective rises) once a run of steps has no proposal left, not
    after every flip (the bounds hold at any fixed frequencies), and the steps resume if the refit creates proposals.
    Returns (panel, frequencies, log likelihood, selection value, snaps, tied steps) or None when no step is
    taken; snaps counts flipped alleles."""
    tolerance = search_config.decision_tolerance
    snap_reverse = fixed_policy("selection.fit.snap", tolerance, reverse=reverse).reverse
    value = selection(panel, frequencies, score)
    snaps = tied_steps = 0
    rows, length = panel.shape
    backstop = search_config.update_backstop(rows, length)
    snap_limit = min(backstop, SNAP_MAX_ITERATIONS)
    refit_remaining = backstop
    refitted = True  # the incoming frequencies are the fit's own

    def refit(panel, frequencies, score):
        nonlocal refit_remaining
        if refit_remaining <= 0:
            return frequencies, score, selection(panel, frequencies, score), 0
        frequencies, score, new_value, accepted = refit_frequencies(
            panel,
            frequencies,
            score,
            lambda f, s, panel=panel: selection(panel, f, s),
            workspace,
            search_config.tolerance,
            refit_remaining,
        )
        refit_remaining -= accepted
        return frequencies, score, new_value, accepted

    pair_dist: np.ndarray | None = None
    pair_xor: np.ndarray | None = None
    batch_calls = [0]
    is_binary = rows == 0 or length == 0 or (int(panel.min()) >= 0 and int(panel.max()) <= 1)
    for _ in range(snap_limit):
        # A snap edits a row that a context founder claims: in the matching that bounds its gain the row stays
        # claimed, so its own (free-row) code is not part of the description and the founder prior's change
        # cancels. The bound is the exact data gain plus the edit-code saving (acceptance is by the exact objective).
        exact = workspace.state(panel, frequencies, EXACT)["data_conditional_flip_gains"]
        distance = context._columns(panel)
        # Flips making two rows equal: row pairs at Hamming distance one, at their differing site.
        best_saving = np.full((rows, length), -np.inf, dtype=np.float64)
        for f, k in context.matched(panel):
            n, d = int(context.n_called[f]), int(distance[f, k])
            if d <= 0:
                continue
            saving = edit_ball_code(n, d) - edit_ball_code(n, d - 1)
            diff = context.called[f] & (context.founders[f] != panel[k])
            if diff.any():
                row_sav = best_saving[k]
                row_sav[diff & (saving > row_sav)] = saving
        if rows > 1 and length > 0 and np.any(best_saving > -np.inf):
            if is_binary:
                if pair_dist is None or pair_xor is None:
                    pair_dist = np.zeros((rows, rows), dtype=np.int64)
                    pair_xor = np.zeros((rows, rows), dtype=np.int64)
                    for a in range(rows - 1):
                        for b in range(a + 1, rows):
                            diff_sites = np.flatnonzero(panel[a] != panel[b])
                            d_ab = len(diff_sites)
                            pair_dist[a, b] = pair_dist[b, a] = d_ab
                            if d_ab:
                                xv = int(np.bitwise_xor.reduce(diff_sites))
                                pair_xor[a, b] = pair_xor[b, a] = xv
                ha, hb = np.nonzero(pair_dist == 1)
                if len(ha):
                    best_saving[ha, pair_xor[ha, hb]] = -np.inf
            else:
                for a in range(rows):
                    for b in range(a + 1, rows):
                        differ = np.flatnonzero(panel[a] != panel[b])
                        if len(differ) == 1:
                            site_c = int(differ[0])
                            best_saving[a, site_c] = -np.inf
                            best_saving[b, site_c] = -np.inf
        valid = best_saving > -np.inf
        if valid.any():
            bounds = np.full((rows, length), -np.inf, dtype=np.float64)
            bounds[valid] = exact[valid] + best_saving[valid]
            top = float(bounds.max())
        else:
            bounds = best_saving
            top = -np.inf
        if not top > tolerance:
            if refitted:
                break
            frequencies, score, value, accepted = refit(panel, frequencies, score)
            refitted = True
            if not accepted:
                break  # the same frequencies: the same proposals
            continue
        vk, vs = np.nonzero(valid)
        proposals = [(float(bounds[int(ki), int(si)]), int(ki), int(si)) for ki, si in zip(vk, vs, strict=True)]
        remaining_batch = BATCH_SNAPS_MAX_CALLS - batch_calls[0]
        batch = (
            _batch_snaps(
                panel,
                frequencies,
                proposals,
                top,
                value,
                tolerance,
                workspace,
                selection,
                max_trials=min(BATCH_SNAPS_MAX_STEPS, remaining_batch),
                calls=batch_calls,
            )
            if remaining_batch > 0
            else None
        )
        if batch is not None:
            panel, score, value, flipped = batch
            snaps += flipped
            refitted = False
            pair_dist = pair_xor = None
            continue
        # Select the exact tie-class winner in O(K^2 L) without calling canonical_order per proposal.
        tied_mask = valid & (bounds >= top - tolerance)
        members = int(np.count_nonzero(tied_mask))
        best_move = _best_snap_move(panel, tied_mask, reverse=snap_reverse)
        tied_steps += int(members > 1)
        trial = panel.copy()
        trial[best_move] = 1 - trial[best_move]
        trial_score = workspace.state(trial, frequencies, COUNTS)["log_likelihood"]
        trial_value = selection(trial, frequencies, trial_score)
        if not trial_value > value:
            break  # the bound guarantees a rise; stop at numerical noise
        if pair_dist is not None and pair_xor is not None:
            bk, bs = best_move
            delta = np.where(panel[:, bs] == panel[bk, bs], 1, -1)
            pair_dist[bk, :] += delta
            pair_dist[:, bk] += delta
            pair_dist[bk, bk] = 0
            pair_xor[bk, :] ^= bs
            pair_xor[:, bk] ^= bs
            pair_xor[bk, bk] = 0
        panel, score, value = trial, trial_score, trial_value
        snaps += 1
        refitted = False
    if not refitted:
        frequencies, score, value, _ = refit(panel, frequencies, score)
    if not snaps:
        return None
    return panel, frequencies, score, value, snaps, tied_steps


def fit_fixed(
    panel: NDArray[np.int64],
    frequencies: NDArray[np.float64] | None,
    prepared: PreparedBlock,
    search_config: PathSearchParameters,
    buffers: WorkspaceBuffers | None = None,
    census_key: str | None = None,
    selection: Callable[[NDArray[np.int64], NDArray[np.float64], float], float] | None = None,
    context: ContextFounders | None = None,
    *,
    census_sink: Callable[[TieCensus], None] | None = None,
    reverse: bool = False,
    with_posteriors: bool = True,
) -> PathFit:
    """GEM fit from (panel, frequencies) (frequencies None = uniform) at fixed K. ``buffers``: the
    block search's shared trajectory storage (shared.copying_model.WorkspaceBuffers). ``census_key``: when the
    valley census is on, the fit's key for its flip choices (diagnostics only). ``selection``: the
    objective the caller selects fits by, (panel, frequencies, log likelihood) -> value (the
    context-coded selection objective of a context round). The GEM climbs the context-free objective,
    so it can pass through and then leave a state the selection prefers; with ``selection`` the best
    tracked state (the start and every accepted panel or frequency update) is returned when it beats
    the endpoint by more than ``search_config.decision_tolerance`` (the outer decisions' tie quantum), its
    frequencies refitted at its fixed panel (frequency-only EM steps, each kept only when the selection
    objective rises; the context code of a fixed panel does not depend on the frequencies). The returned
    state is then not a conditional fixed point (converged False; PathFit.selected says which state)."""
    tolerance = search_config.tolerance
    panel, frequencies = canonical(panel, frequencies)
    if len(panel) == 0 or panel.shape[1] == 0 or prepared.gl.shape[0] == 0:
        empty_obj = (
            0.0
            if len(panel) == 0
            else float(regularizer(panel, frequencies, site_frequency=prepared.site_frequency))
        )
        sel_val = None if (selection is None or len(panel) == 0) else float(selection(panel, frequencies, 0.0))
        return PathFit(
            panel=np.ascontiguousarray(panel),
            frequencies=np.ascontiguousarray(frequencies),
            allele_probability=np.full(panel.shape, 0.5, dtype=np.float64) if with_posteriors else None,
            occupancy=np.zeros(panel.shape, dtype=np.float64) if with_posteriors else None,
            log_likelihood=0.0,
            objective=empty_obj,
            converged=True,
            termination="conditional_fixed_point",
            selected="endpoint",
            selected_update=-1,
            endpoint_selection=sel_val,
            selected_selection=sel_val,
            context_snaps=0,
            snap_ties=0,
        )
    workspace = PathWorkspace(len(panel), prepared, buffers)
    # Every likelihood evaluation computes, in the same pass, the statistics its next use needs: every joint step's
    # E-step includes the expected flip gains (FLIPS), which decide the next update.
    score = workspace.state(panel, frequencies, COUNTS)["log_likelihood"]
    objective = score + regularizer(panel, frequencies, site_frequency=prepared.site_frequency)
    best = None
    if selection is not None:
        best = (selection(panel, frequencies, score), panel.copy(), frequencies.copy(), score, -1)
    converged = False
    termination = "update_backstop"
    # gem: the current state's statistics hold its expected flip gains (a joint step's trial, or a frequency step
    # that left positive gains), so the update starts with the joint GEM step. The first update is a frequency step:
    # a start's frequencies are a guess (uniform, or a drop's, merge's or add's rescaling), and flips chosen at them
    # can lead the ascent to a worse fixed point; the first flips use the gains at the first EM frequencies.
    gem = False
    trial_score: float | None
    founder: int | np.integer
    backstop = search_config.update_backstop(len(panel), panel.shape[1])
    for update in range(backstop):
        if gem:
            state = workspace.state(panel, frequencies, FLIPS)
            expected = state["flip_gains"]
            positive = np.where(expected > tolerance, expected, 0.0)
            sums = positive.sum(axis=1)
            gem = False
            if sums.max() > 0:
                if census_key is not None and len(sums) > 1:
                    _census_top("ls.gem.founder", f"{census_key}/u{update}", sums, census_sink)
                # Joint GEM step: the frequency M-step and the allele flips from this one E-step.
                # The fixed-K objective separates into a frequency part and an allele part, so the step raises it
                # by at least the chosen flips' complete-data gain (EM's bound) and needs no separate trial of the
                # frequencies.
                trial_frequencies = _map_frequencies(state, len(panel))
                mask = _site_flips(positive)
                if mask is not None:
                    trial = panel.copy()
                    trial[mask] = 1 - trial[mask]
                    if not has_duplicate_rows(trial):
                        trial_score = workspace.state(trial, trial_frequencies, FLIPS)["log_likelihood"]
                        trial_objective = trial_score + regularizer(trial, trial_frequencies, site_frequency=prepared.site_frequency)
                        if trial_objective >= objective - tolerance:
                            panel, frequencies, score, objective = (
                                trial,
                                trial_frequencies,
                                trial_score,
                                trial_objective,
                            )
                            gem = True
                            if best is not None:
                                assert selection is not None  # The best record exists only with this objective.
                                value = selection(panel, frequencies, score)
                                if value > best[0]:
                                    best = (value, panel.copy(), frequencies.copy(), score, update)
                            continue
                # Every gaining site tied, a row collision, or (rounding) no rise: the single-founder GEM step at
                # fixed frequencies. Tied founders: the data decide by the exact objective after each
                # founder's flip; additive simultaneous flips resolve symmetric prior/independent ties, while a
                # remaining mutually-exclusive tie stops the ascent here (keep-current, a stated prior).
                founders = tied_within(sums)
                trial = trial_score = None
                if len(founders) == 1:
                    founder = int(founders[0])
                    changed = positive[founder] > 0
                    trial = panel.copy()
                    trial[founder, changed] = 1 - trial[founder, changed]
                    if has_duplicate_rows(trial):
                        # Before aborting on a single-founder collision, check whether other improving
                        # founders avoid row collision (D04-27); abort only when all improving moves collide.
                        alt_sums = sums.copy()
                        alt_sums[founder] = -np.inf
                        alt_choice = None
                        while True:
                            alt_max = float(alt_sums.max())
                            if not (alt_max > tolerance):
                                break
                            alt_f = tied_within(alt_sums)
                            alt_moves = [(int(a), positive[int(a)] > 0) for a in alt_f if alt_sums[int(a)] > tolerance]
                            res = _tied_move(panel, frequencies, alt_moves, workspace, objective, tolerance=tolerance)
                            if res == "collision":
                                alt_sums[alt_f] = -np.inf
                                continue
                            alt_choice = res
                            break
                        if alt_choice is None:
                            termination = "row_collision_requires_outer_selection"
                            break
                        founder, changed, trial, trial_score = alt_choice
                    else:
                        trial_score = workspace.state(trial, frequencies, COUNTS)["log_likelihood"]
                else:
                    moves = [(int(a), positive[int(a)] > 0) for a in founders]
                    choice = _tied_move(panel, frequencies, moves, workspace, objective, tolerance=tolerance)
                    if choice == "collision":
                        termination = "row_collision_requires_outer_selection"
                        break
                    if choice is None:
                        # Mixed-tie fallback: flip all purely-prior tied sites simultaneously so undetermined
                        # alleles still move to the cohort's more frequent allele (ls03).
                        prior_mask = (positive > 0) & (np.abs(state["data_flip_gains"]) <= tolerance)
                        if prior_mask.any():
                            trial_prior = np.where(prior_mask, 1 - panel, panel)
                            if not has_duplicate_rows(trial_prior):
                                prior_score = workspace.state(trial_prior, frequencies, COUNTS)["log_likelihood"]
                                prior_obj = prior_score + regularizer(
                                    trial_prior, frequencies, site_frequency=prepared.site_frequency
                                )
                                if prior_obj > objective + tolerance:
                                    choice = (-1, prior_mask, trial_prior, prior_score)
                    if choice is None:
                        converged = True
                        termination = "tied_flips"
                        break
                    founder, changed, trial, trial_score = choice
                assert trial_score is not None  # Each accepted/tied trial carries its COUNTS score.
                panel, score = trial, trial_score
                objective = trial_score + regularizer(trial, frequencies, site_frequency=prepared.site_frequency)
                if best is not None:
                    assert selection is not None  # The best record exists only with this objective.
                    value = selection(panel, frequencies, score)
                    if value > best[0]:
                        best = (value, panel.copy(), frequencies.copy(), score, update)
                continue
        # Check flips at each frequency update. A positive gain can appear and disappear
        # as the frequencies move, even when the preceding update had no improving flips.
        state = workspace.state(panel, frequencies, COUNTS)
        trial_frequencies = _map_frequencies(state, len(panel))
        level = EXACT if (update or len(panel) <= EXACT_FIRST_UPDATE_MAX_K) else FLIPS
        trial_score = workspace.state(panel, trial_frequencies, level)["log_likelihood"]
        trial_objective = trial_score + regularizer(panel, trial_frequencies, site_frequency=prepared.site_frequency)
        frequency_gain = 0.0
        if trial_objective >= objective - tolerance:
            frequency_gain = trial_objective - objective
            frequencies, score, objective = trial_frequencies, trial_score, trial_objective
            if best is not None:
                assert selection is not None  # The best record exists only with this objective.
                value = selection(panel, frequencies, score)
                if value > best[0]:
                    best = (value, panel.copy(), frequencies.copy(), score, update)
        state = workspace.state(panel, frequencies, level)
        gains = state["flip_gains"]
        if (gains > tolerance).any():
            gem = True  # the next update's joint step uses these statistics
            continue
        # A conditional one-bit improvement can escape a stationary GEM point (checked with the exact marginal
        # likelihood; computed only here and for the reported posteriors).
        # np.ndarray: NumPy 2.5 stubs drop the no-argument float64 .max() overload on py3.11
        exact: np.ndarray = workspace.state(panel, frequencies, EXACT)["conditional_flip_gains"]
        if census_key is not None and exact.max() > tolerance:
            _census_top("ls.gem.exact", f"{census_key}/u{update}", exact, census_sink)
        cells = [int(cell) for cell in tied_within(exact) if exact.flat[int(cell)] > tolerance]
        if not cells:
            if frequency_gain > tolerance:
                continue
            converged = True
            termination = "conditional_fixed_point"
            break
        trial = trial_score = None
        batch = _batch_escape(panel, frequencies, exact, tolerance, workspace, objective)
        if batch is not None:
            trial, trial_score = batch
        elif len(cells) == 1:
            founder, site = np.unravel_index(int(cells[0]), exact.shape)
            changed = np.zeros(panel.shape[1], dtype=bool)
            changed[site] = True
        else:
            # One index per tied cell keeps the list linear in the panel size.
            moves = []
            for cell in cells:
                a, site = np.unravel_index(int(cell), exact.shape)
                moves.append((int(a), np.asarray([site], dtype=np.intp)))
            choice = _tied_move(panel, frequencies, moves, workspace, objective, tolerance=tolerance)
            if choice == "collision":
                termination = "row_collision_requires_outer_selection"
                break
            if choice is None:
                converged = True
                termination = "tied_exact_flips"
                break
            founder, changed, trial, trial_score = choice
        if trial is None:
            trial = panel.copy()
            trial[founder, changed] = 1 - trial[founder, changed]
            if has_duplicate_rows(trial):
                # Try next best non-colliding exact improving cell(s) before aborting (D04-27).
                alt_exact = exact.copy()
                alt_exact[founder, changed] = -np.inf
                alt_choice = None
                while True:
                    alt_max = float(alt_exact.max())
                    if not (alt_max > tolerance):
                        break
                    alt_cells = [int(c) for c in tied_within(alt_exact) if alt_exact.flat[int(c)] > tolerance]
                    alt_moves = []
                    for cell in alt_cells:
                        a, site = np.unravel_index(int(cell), exact.shape)
                        alt_moves.append((int(a), np.asarray([site], dtype=np.intp)))
                    res = _tied_move(panel, frequencies, alt_moves, workspace, objective, tolerance=tolerance)
                    if res == "collision":
                        for cell in alt_cells:
                            alt_exact.flat[cell] = -np.inf
                        continue
                    alt_choice = res
                    break
                if alt_choice is None:
                    termination = "row_collision_requires_outer_selection"
                    break
                founder, changed, trial, trial_score = alt_choice
            else:
                trial_score = workspace.state(trial, frequencies, COUNTS)["log_likelihood"]
        assert trial_score is not None  # Each accepted/tied trial carries its COUNTS score.
        panel, score = trial, trial_score
        objective = trial_score + regularizer(trial, frequencies, site_frequency=prepared.site_frequency)
        if best is not None:
            assert selection is not None  # The best record exists only with this objective.
            value = selection(panel, frequencies, score)
            if value > best[0]:
                best = (value, panel.copy(), frequencies.copy(), score, update)
    selected, selected_update, endpoint_selection, selected_selection = "endpoint", -1, None, None
    if best is not None:
        assert selection is not None  # The best record exists only with this objective.
        endpoint_selection = selected_selection = selection(panel, frequencies, score)
        # Apples-to-apples trajectory-best comparison (D04-26): never roll back from a converged endpoint
        # onto an identical panel, and refit candidate frequencies before comparing across decision_tolerance
        # so stale intermediate frequencies do not cause discontinuous endpoint <-> trajectory_best jumps.
        same_panel = np.array_equal(canonical(best[1])[0], canonical(panel)[0])
        if not same_panel and best[0] > endpoint_selection - search_config.decision_tolerance:
            best_panel = best[1]
            ref_freq, ref_score, ref_sel, _ = refit_frequencies(
                best_panel,
                best[2],
                best[3],
                lambda f, s, panel=best_panel: selection(panel, f, s),
                workspace,
                tolerance,
                search_config.update_backstop(len(best_panel), best_panel.shape[1]),
            )
            if ref_sel > endpoint_selection + search_config.decision_tolerance:
                selected_selection = ref_sel
                panel = best_panel
                frequencies = ref_freq
                score = ref_score
                selected_update = best[4]
                selected, converged = "trajectory_best", False
                objective = score + regularizer(panel, frequencies, site_frequency=prepared.site_frequency)
    snaps = snap_ties = 0
    if selection is not None and context is not None and len(context):
        snapped = _context_snaps(
            panel, frequencies, score, workspace, context, selection, search_config, reverse=reverse
        )
        if snapped is not None:
            panel, frequencies, score, selected_selection, snaps, snap_ties = snapped
            converged = False
            if endpoint_selection is None:
                endpoint_selection = selection(panel, frequencies, score)
            objective = score + regularizer(panel, frequencies, site_frequency=prepared.site_frequency)
    # Canonical row order on output (the likelihood and the objective are invariant to it).
    order = canonical_order(panel)
    has_cached_exact = (
        workspace.cached is not None
        and workspace.cached_level >= EXACT
        and workspace.panel is not None
        and workspace.frequencies is not None
        and np.array_equal(panel, workspace.panel)
        and np.array_equal(frequencies, workspace.frequencies)
    )
    if with_posteriors or has_cached_exact:
        allele_probability, occupancy = posteriors(workspace.state(panel, frequencies, EXACT), panel)
        allele_probability_out: np.ndarray | None = np.ascontiguousarray(allele_probability[order])
        occupancy_out: np.ndarray | None = np.ascontiguousarray(occupancy[order])
    else:
        allele_probability_out = None
        occupancy_out = None
    return PathFit(
        panel=np.ascontiguousarray(panel[order]),
        frequencies=np.ascontiguousarray(frequencies[order]),
        allele_probability=allele_probability_out,
        occupancy=occupancy_out,
        log_likelihood=float(score),
        objective=float(objective),
        converged=converged,
        termination=termination,
        selected=selected,
        selected_update=int(selected_update),
        endpoint_selection=None if endpoint_selection is None else float(endpoint_selection),
        selected_selection=None if selected_selection is None else float(selected_selection),
        context_snaps=int(snaps),
        snap_ties=int(snap_ties),
    )
