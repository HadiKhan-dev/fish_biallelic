"""The join's same-count neighbourhood: moves, their bounds and best-first exact scoring.

A same-count move changes the panel's paths without changing their number: replace(f, c) (path f
becomes pool path c), local(f, b, r) (path f takes row r at block b), onesided(f, g, t) (path f
takes g's rows from block t on) and splice(f, g, t) (f and g exchange their rows from block t on).
birth(c) is bounded alongside replace(f, c) (pool bounds) but never accepted here: count changes
are decided by the count step. :func:`lower_bounds` turns the two-region bounds of
:mod:`.certify` into lower bounds on each move's change of the join score -2 LL;
:func:`best_improvement` scores the survivors exactly, best bound first.

Owns: structural move order, bounds and exact improving-target selection.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj17.
Invariant: Duplicate targets keep their first score payload and canonical witness slot order.
"""

from __future__ import annotations

import numpy as np

from ..parameters import IMPROVEMENT_ABSOLUTE, IMPROVEMENT_RELATIVE
from .certify import _KEPT_BOUNDS_BYTES, structural_bounds
from .objective import column_sums
from .splice import splice_scores_selected
from .splice import splice_totals as compute_splice_totals

KINDS = ("replace", "local", "onesided", "splice", "birth")
REPLACE, LOCAL, ONESIDED, SPLICE, BIRTH = range(5)
# Structural moves bounded per structural_bounds call (their per-sample values are held at once).
MOVES_PER_CHUNK = 8192
# Relative bound-vs-exact rounding slack (measured disagreement <= 1.2e-10 relative; strictly < 0.25 * IMPROVEMENT_RELATIVE
# so -threshold + bound_eps <= -0.75 * threshold < 0.0, preventing 1-ULP zero-bound survivor explosions while
# guaranteeing no improving move is ever excluded).
_BOUND_RELATIVE = 2.5e-10


def _normalise_slots(k: int, slots) -> np.ndarray:
    """Validate and sort distinct integer panel indices in ``[0, k)``, rejecting booleans and out-of-range values."""
    if isinstance(slots, np.ndarray) and slots.dtype == np.bool_:
        raise TypeError("slots must contain integer panel indices, not booleans")
    mask = np.zeros(k, dtype=np.bool_)
    for s in slots:
        if isinstance(s, (bool, np.bool_)):
            raise TypeError("slots must contain integer panel indices, not booleans")
        if not isinstance(s, (int, np.integer)):
            raise TypeError(f"slots must contain integer panel indices, not {type(s).__name__}")
        idx = int(s)
        if idx < 0 or idx >= k:
            raise IndexError(f"slot index {idx} out of range for panel size {k}")
        mask[idx] = True
    return np.flatnonzero(mask).astype(np.int64, copy=False)


class Moves:
    """Same-count neighbourhood moves as arrays in kernel order, with canonical keys.

    canonical rows: (kind, founder, partner, block, row or pool index), -1 for
    unused fields, kind order as in KINDS; pool indices are global (offset).
    Pool moves come first (per pool path in lexicographic order: birth, then
    replace(f) for every row f; bounded by PanelForwards.pool_bounds over shared
    prefixes and suffixes; birth(c) has size_change 1 and is excluded by
    lower_bounds), then the structural moves (structural_bounds): local, onesided and
    splice moves whose result keeps k distinct paths.
    """

    _FIELDS = ("kind", "first_removed", "second_removed", "first_new", "second_new", "size_change")

    def __init__(self, rows, capacity):
        self.rows = np.asarray(rows, dtype=np.int64)
        self.capacity = capacity
        self.lookup = {}
        for index, row in enumerate(map(tuple, self.rows.tolist())):
            self.lookup.setdefault(row, index)
        self._parts = []
        self._paths = []
        self._path_count = 0
        self._count = 0
        self.pool_paths = np.zeros((0, self.rows.shape[1]), dtype=np.int64)
        self.pool_births = False
        self.pool_slots: np.ndarray | None = None
        self.pool_moves = 0

    def _add_paths(self, paths):
        start = self._path_count
        self._paths.append(np.asarray(paths, dtype=np.int64).reshape(-1, self.rows.shape[1]))
        self._path_count += len(paths)
        return start

    def _members(self, paths):
        return np.asarray([self.lookup.get(path, -1) for path in map(tuple, paths.tolist())], dtype=np.int64)

    def _add(self, kind, first_removed, second_removed, first_new, second_new, size_change, canonical):
        count = len(kind)
        if not count:
            return
        arrays = [
            value
            if isinstance(value, np.ndarray)
            and value.dtype == np.int64
            and value.shape == (count,)
            and value.flags.c_contiguous
            and value.flags.writeable
            else np.broadcast_to(np.asarray(value, dtype=np.int64), (count,)).copy()
            for value in (kind, first_removed, second_removed, first_new, second_new, size_change)
        ]
        self._parts.append((arrays, np.asarray(canonical, dtype=np.int64).reshape(count, 5)))
        self._count += count

    def add_pool(self, pool, pool_offset=0, slots=None, *, include_births: bool | None = None):
        """birth(c) and replace(f, c) for every pool path c not in the panel.

        slots: if given, emit replacements only for these panel rows (sorted ascending) and omit
        birth moves by default unless ``include_births=True``. Must be the first part added.
        Returns the number of eligible pool paths tested.
        """
        k, blocks = self.rows.shape
        kept_slots = np.arange(k, dtype=np.int64) if slots is None else _normalise_slots(k, slots)
        pool = np.asarray(pool, dtype=np.int64).reshape(-1, blocks)
        eligible = np.flatnonzero(self._members(pool) < 0)
        if not len(eligible):
            return 0
        births = (k + 1 <= self.capacity) and ((slots is None) if include_births is None else bool(include_births))
        self.pool_births = births
        self.pool_slots = None if slots is None else kept_slots
        group = len(kept_slots) + int(births)
        if not group:
            self.pool_paths = np.zeros((0, blocks), dtype=np.int64)
            self.pool_moves = 0
            return len(eligible)
        eligible = eligible[np.lexsort(pool[eligible][:, ::-1].T)]
        paths = np.ascontiguousarray(pool[eligible])
        self.pool_paths = paths
        shape = (len(eligible), group)
        kind = np.full(shape, REPLACE, dtype=np.int64)
        first_removed = np.full(shape, -1, dtype=np.int64)
        change = np.zeros(shape, dtype=np.int64)
        canonical = np.full(shape + (5,), -1, dtype=np.int64)
        canonical[..., 4] = (pool_offset + eligible)[:, None]
        columns = slice(1, None) if births else slice(None)
        if len(kept_slots):
            first_removed[:, columns] = kept_slots[None, :]
            canonical[:, columns, 0] = REPLACE
            canonical[:, columns, 1] = kept_slots[None, :]
        if births:
            kind[:, 0] = BIRTH
            change[:, 0] = 1
            canonical[:, 0, 0] = BIRTH
        path_index = self._add_paths(paths) + np.arange(len(eligible), dtype=np.int64)
        self._add(
            kind.ravel(),
            first_removed.ravel(),
            -1,
            np.repeat(path_index, group),
            -1,
            change.ravel(),
            canonical.reshape(-1, 5),
        )
        self.pool_moves = self._count
        return len(eligible)

    def add_structural(self, block_sizes, slots=None):
        """local, onesided and splice moves whose result keeps k distinct paths.

        slots: if given, only moves that change at least one of these rows (a seed refit)."""
        rows = self.rows
        k, blocks = rows.shape
        if slots is None:
            mine = np.ones(k, dtype=bool)
        else:
            mine = np.zeros(k, dtype=bool)
            mine[_normalise_slots(k, slots)] = True
        founders, positions, alternatives = [], [], []
        for block in range(blocks):
            choices = np.arange(block_sizes[block])
            for founder in np.flatnonzero(mine).tolist():
                other = choices[choices != rows[founder, block]]
                founders.append(np.full(len(other), founder))
                positions.append(np.full(len(other), block))
                alternatives.append(other)
        if founders:
            founder = np.concatenate(founders)
            block = np.concatenate(positions)
            row = np.concatenate(alternatives)
            paths = rows[founder].copy()
            paths[np.arange(len(founder)), block] = row
            member = self._members(paths)
            index = self._add_paths(paths) + np.arange(len(founder))
            canonical = np.stack([np.full(len(founder), LOCAL), founder, np.full(len(founder), -1), block, row], axis=1)
            keep = member < 0
            self._add(np.full(int(keep.sum()), LOCAL), founder[keep], -1, index[keep], -1, 0, canonical[keep])
        if k >= 2 and blocks >= 2:
            pairs = np.asarray([(a, b) for a in range(k) for b in range(k) if a != b], dtype=np.int64)
            ordinal = np.full((k, k), -1, dtype=np.int64)
            ordinal[pairs[:, 0], pairs[:, 1]] = np.arange(len(pairs))
            boundaries = np.arange(1, blocks)
            first = np.repeat(pairs[:, 0], len(boundaries))
            second = np.repeat(pairs[:, 1], len(boundaries))
            boundary = np.tile(boundaries, len(pairs))
            paths = np.where(np.arange(blocks)[None, :] < boundary[:, None], rows[first], rows[second])
            member = self._members(paths)
            start = self._add_paths(paths)
            index = start + np.arange(len(first))
            zeros = np.full(len(first), -1)
            base = np.stack([zeros, first, second, boundary, zeros], axis=1)

            def canonical_for(kind, mask):
                values = base[mask].copy()
                values[:, 0] = kind
                return values

            keep = (member < 0) & mine[first]
            self._add(
                np.full(int(keep.sum()), ONESIDED), first[keep], -1, index[keep], -1, 0, canonical_for(ONESIDED, keep)
            )
            partner = start + ordinal[second, first] * len(boundaries) + boundary - 1
            keep = (first < second) & (member < 0) & (member[partner - start] < 0) & (mine[first] | mine[second])
            self._add(
                np.full(int(keep.sum()), SPLICE),
                first[keep],
                second[keep],
                index[keep],
                partner[keep],
                0,
                canonical_for(SPLICE, keep),
            )

    def finish(self):
        self.kernel_moves = self._count
        if len(self._parts) == 1:
            arrays, canonical = self._parts[0]
            for position, name in enumerate(self._FIELDS):
                setattr(self, name, arrays[position])
            self.canonical = canonical
        elif self._parts:
            for position, name in enumerate(self._FIELDS):
                setattr(self, name, np.concatenate([arrays[position] for arrays, _ in self._parts]))
            self.canonical = np.concatenate([canonical for _, canonical in self._parts])
        else:
            for name in self._FIELDS:
                setattr(self, name, np.zeros(0, dtype=np.int64))
            self.canonical = np.zeros((0, 5), dtype=np.int64)
        if len(self._paths) == 1:
            self.new_paths = self._paths[0]
        elif self._paths:
            self.new_paths = np.concatenate(self._paths)
        else:
            self.new_paths = np.zeros((0, self.rows.shape[1]), dtype=np.int64)
        del self._parts, self._paths
        return self

    def __len__(self):
        return len(self.kind)

    def counts(self):
        values = np.bincount(self.kind, minlength=len(KINDS))
        return {name: int(values[index]) for index, name in enumerate(KINDS) if values[index]}

    def description(self, move):
        """The move as the search describes it: ('replace', f, pool index), ('local', f, b, r),
        ('onesided' | 'splice', f, g, t) or ('birth', (pool index,))."""
        kind, founder, partner, block, index = (int(x) for x in self.canonical[move])
        if kind == REPLACE:
            return ("replace", founder, index)
        if kind == LOCAL:
            return ("local", founder, block, index)
        if kind in (ONESIDED, SPLICE):
            return (KINDS[kind], founder, partner, block)
        return ("birth", (index,))


def replaced_row(moves, move):
    """The panel row f a move replaces by one new path, or None for any other move."""
    first = int(moves.first_removed[move])
    if first < 0 or int(moves.second_removed[move]) >= 0 or int(moves.second_new[move]) >= 0:
        return None
    return first


def structural_move_bounds(
    forwards,
    moves,
    local_new,
    offsets,
    keep,
    limit=MOVES_PER_CHUNK,
    *,
    splice_totals=None,
    splice_wanted=None,
    keep_splice=True,
    max_kept_bytes: int = _KEPT_BOUNDS_BYTES,
):
    """Summed bounds of the structural moves (local, onesided, splice) in move order, and the
    per-sample bounds of the moves whose sum keep(sums) retains ({position: vector}).

    ``LOCAL`` and ``ONESIDED`` moves are bounded by :func:`structural_bounds` in groups of
    consecutive founders (the removed row) holding at most ``limit`` moves where possible, so
    the per-sample values of one group are held at a time. ``SPLICE`` moves are routed once
    (outside founder chunking) to exact prefix+suffix suffix-exchange totals via :mod:`.splice`
    in O(N m K^2 + N B |wanted| K^2) time and O(B K^2) working RAM."""
    lo, hi = moves.pool_moves, moves.kernel_moves
    result = np.empty(hi - lo)
    kept = {}
    if hi <= lo:
        return result, kept
    kept_limit = max(0, int(max_kept_bytes))
    kept_bytes = 0
    vec_bytes = 8 * max(1, forwards.forward.shape[0])
    k, blocks = forwards.rows.shape
    kind = moves.kind[lo:hi]
    founder = moves.first_removed[lo:hi]
    partner = moves.canonical[lo:hi, 2]
    position = moves.canonical[lo:hi, 3]
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    sp_mask = kind == SPLICE
    sp_pos = np.flatnonzero(sp_mask)
    if len(sp_pos):
        sp_f = founder[sp_pos].astype(np.int64, copy=False)
        sp_g = partner[sp_pos].astype(np.int64, copy=False)
        sp_cuts = position[sp_pos] - 1
        sp_cols = sp_f * (2 * k - sp_f - 1) // 2 + sp_g - sp_f - 1
        g_last = (
            np.ascontiguousarray(forwards.scores, dtype=np.float64)
            if forwards.total_bins > 0
            else None
        )
        if splice_totals is None:
            table = compute_splice_totals(
                forwards.layout, forwards.rows, forwards.penalty, g_last=g_last, wanted=splice_wanted
            )
        else:
            table = splice_totals
        sp_sums = table[sp_cuts, sp_cols]
        result[sp_pos] = sp_sums
        if keep_splice:
            room = max(0, (kept_limit - kept_bytes) // vec_bytes)
            want = np.flatnonzero(keep(sp_sums))[:room] if room > 0 else np.empty(0, dtype=np.int64)
            if len(want):
                if splice_totals is not None and splice_wanted is not None:
                    fin = want[np.isfinite(sp_sums[want])]
                    sel_wanted = np.zeros(k, dtype=np.bool_)
                    if len(fin):
                        sel_wanted[sp_f[fin]] = True
                        sel_wanted[sp_g[fin]] = True
                else:
                    sel_wanted = splice_wanted
                selected = splice_scores_selected(
                    forwards.layout,
                    forwards.rows,
                    forwards.penalty,
                    sp_cuts[want],
                    sp_cols[want],
                    g_last=g_last,
                    wanted=sel_wanted,
                )
                for idx, pos in enumerate(sp_pos[want].tolist()):
                    kept[int(pos)] = selected[:, idx].copy()
                    kept_bytes += vec_bytes
    lo_mask = ~sp_mask
    if not np.any(lo_mask):
        return result, kept
    per_founder = np.bincount(founder[lo_mask], minlength=k)
    empty_splice = np.full((k, k, blocks), -1, dtype=np.int64)
    start = 0
    while start < k:
        stop = start + 1
        size = per_founder[start]
        while stop < k and size + per_founder[stop] <= limit:
            size += per_founder[stop]
            stop += 1
        chosen = np.flatnonzero(lo_mask & (founder >= start) & (founder < stop))
        start = stop
        if not len(chosen):
            continue
        columns = np.arange(len(chosen))
        group_kind = kind[chosen]
        active = np.zeros(k, dtype=np.bool_)
        active[founder[chosen]] = True
        local = group_kind == LOCAL
        moves_local = np.ascontiguousarray(
            np.stack(
                [
                    columns[local],
                    founder[chosen][local],
                    position[chosen][local],
                    local_new[moves.first_new[lo:hi][chosen][local], position[chosen][local]],
                ],
                axis=1,
            ),
            dtype=np.int64,
        )
        onesided = np.full((k, k, blocks), -1, dtype=np.int64)
        mask = group_kind == ONESIDED
        onesided[founder[chosen][mask], partner[chosen][mask], position[chosen][mask]] = columns[mask]
        values = structural_bounds(
            *forwards.layout.arrays(),
            forwards.rows,
            forwards.penalty,
            forwards.total_bins,
            forwards.forward,
            forwards.index,
            forwards.excluded,
            forwards.second,
            forwards.pairs,
            offsets,
            active,
            moves_local,
            onesided,
            empty_splice,
            len(chosen),
        )
        sums = column_sums(values)
        result[chosen] = sums
        for column in np.flatnonzero(keep(sums)).tolist():
            if kept_bytes + vec_bytes > kept_limit:
                break
            kept[int(chosen[column])] = values[:, column].copy()
            kept_bytes += vec_bytes
    return result, kept


def improvement_cutoff(current_score: float) -> tuple[float, float]:
    """Return ``(threshold, bound_eps)`` for ``current_score = -2 LL``.

    ``threshold = max(IMPROVEMENT_ABSOLUTE, IMPROVEMENT_RELATIVE * (1 + |score|))`` is the strict
    improvement threshold; ``bound_eps = _BOUND_RELATIVE * (1 + |score|)`` is the two-region
    summation-order rounding margin (strictly smaller than ``threshold`` so ``-threshold + bound_eps < 0``).
    """
    scale = 1.0 + abs(float(current_score))
    return max(IMPROVEMENT_ABSOLUTE, IMPROVEMENT_RELATIVE * scale), _BOUND_RELATIVE * scale


def lower_bounds(
    moves,
    forwards,
    likelihood,
    to_local,
    offsets,
    replaced=None,
    *,
    splice_totals=None,
    include_flat: bool = False,
    max_birth_bytes: int | None = None,
):
    """Lower bound of every move's change of the join score -2 LL: -2 (sum_s U_s - LL(P)).

    to_local maps paths to emission rows (int64 arrays); offsets are the first bin of every
    block. birth(c) moves are bounded with their replace(f, c) moves but get +inf: the panel
    size is decided by the count step. Also returns the per-sample bounds of every move
    best_improvement's exclusion test keeps ({move: vector}), with which the exact scores skip
    samples. replaced: bound only the replacements of these panel rows
    (PanelForwards.pool_bounds); the caller excludes the others. splice_totals: optional
    precomputed exact ``(B - 1, K(K - 1)/2)`` splice sums from :func:`splice.splice_totals`
    (when supplied, per-sample splice vectors are omitted from ``sample_bounds``).
    include_flat: also retain per-sample bounds (up to the kept-bounds byte cap) for flat
    survivors in ``(-threshold + bound_eps, +bound_eps]`` when observing plateau neighbors."""
    totals = np.empty(len(moves))
    likelihood = float(likelihood)
    threshold, bound_eps = improvement_cutoff(-2.0 * likelihood)
    keep_cutoff = bound_eps if include_flat else -threshold + bound_eps

    def keep(sums):
        return -2.0 * (sums - likelihood) <= keep_cutoff

    sample_bounds = {}
    pool = moves.pool_moves
    if pool:
        pool_slots = getattr(moves, "pool_slots", None)
        if pool_slots is None:
            pool_replaced = replaced
        elif replaced is None:
            pool_replaced = pool_slots
        else:
            allowed = {int(slot) for slot in replaced}
            pool_replaced = [int(f) for f in pool_slots.tolist() if int(f) in allowed]
        local_pool = to_local(moves.pool_paths)
        values, kept = (
            forwards.pool_bounds(local_pool, offsets, keep, pool_replaced)
            if max_birth_bytes is None
            else forwards.pool_bounds(local_pool, offsets, keep, pool_replaced, max_birth_bytes=max_birth_bytes)
        )
        if pool_slots is None:
            group = values.shape[1] - (0 if moves.pool_births else 1)
            shift = 0 if moves.pool_births else 1
            totals[:pool] = (values if moves.pool_births else values[:, 1:]).ravel()
            for (path, column), vector in kept.items():
                sample_bounds[path * group + column - shift] = vector
        else:
            offset = 1 if moves.pool_births else 0
            cols = (
                np.concatenate((np.zeros(1, dtype=np.int64), pool_slots + 1))
                if moves.pool_births
                else (pool_slots + 1)
            )
            group = len(cols)
            totals[:pool] = values[:, cols].ravel()
            slot_pos = {int(f) + 1: offset + pos for pos, f in enumerate(pool_slots.tolist())}
            for (path, column), vector in kept.items():
                mapped = slot_pos.get(column)
                if mapped is not None:
                    sample_bounds[path * group + mapped] = vector
    if moves.kernel_moves > pool:
        local_new = to_local(moves.new_paths)
        totals[pool : moves.kernel_moves], kept = structural_move_bounds(
            forwards,
            moves,
            local_new,
            offsets,
            keep,
            splice_totals=splice_totals,
            splice_wanted=replaced,
            keep_splice=splice_totals is None,
        )
        for position, vector in kept.items():
            sample_bounds[pool + position] = vector
        if hasattr(forwards, "tighten_structural_bounds"):
            forwards.tighten_structural_bounds(moves, pool, local_new, offsets, totals, sample_bounds, keep)
    result = -2.0 * (totals - likelihood)
    result[moves.size_change != 0] = np.inf
    return result, sample_bounds


def best_improvement(
    bounds,
    canonical,
    materialize,
    score,
    current_score,
    *,
    signature,
    admissible,
    reach=0.0,
    choose=None,
    observe=None,
    max_scores=None,
    max_flat_scores=None,
    caps=None,
):
    """Best-first exact scoring of the moves a bound cannot exclude.

    materialize(move) -> panel; score(panel, move) -> (exact join score -2 LL, payload);
    admissible(panel) is False for a move outside the searched set (a changed path
    left without sequence of its own). eps = 1e-9 (1 + |score|) is the float
    resolution allowed for the exact score and the bounds (measured disagreement
    <= 1.2e-10 relative). A move improves iff its exact change < -t, t = max(1e-8,
    eps); it is excluded iff its bound > -t + eps. Survivors are scored in increasing
    bound order while the next bound <= min(best admissible exact change + reach, -t) + eps
    (reach: how far above the best a tie class may extend, in score units; callers pass
    WIDE_CLASS_QUANTA tie quanta so every move that could share the best's tie class is scored).
    choose(improving entries) picks the improving move. Without a chooser, the least exact change
    wins, with ties by canonical order; the panel search supplies a chooser using change tie
    classes and panel content within a class; identical panels are scored once and take the path order of their
    first move
    in canonical order. Entries are [change, canonical, move, panel, payload]. Returns
    ((change, canonical, move, panel, payload) or None, survivors, scored).
    observe(panel, exact_score, payload), when given, sees each uniquely exact-scored
    admissible panel, including flat neighbors. It does not widen the bounded search
    or make a non-improving move eligible for acceptance.
    """
    threshold, bound_eps = improvement_cutoff(current_score)
    # Without an observer, only moves that can strictly improve (bound <= -threshold + bound_eps < 0) survive.
    # With an observer (terminal plateau tracking), exact-tie flat neighbors (bound <= +bound_eps) are retained
    # so 1-ULP sum-order drift or small |LL| never drops them, and scored only if no improving move exists.
    cutoff = bound_eps if observe is not None else -threshold + bound_eps
    survivors = np.flatnonzero(bounds <= cutoff)
    if not len(survivors):
        return None, 0, 0
    keys = canonical[survivors]
    order = survivors[
        np.lexsort(tuple(keys[:, column] for column in range(keys.shape[1] - 1, -1, -1)) + (bounds[survivors],))
    ]
    seen = {}
    best_change = None
    scored = 0
    flat_scored = 0
    improve_cut = -threshold + bound_eps
    for move in order.tolist():
        if best_change is None:
            limit = 0.0 if observe is not None else -threshold
        else:
            limit = min(-threshold, best_change + reach)
        bound = bounds[move]
        if bound > limit + bound_eps:
            break
        is_flat = bound > improve_cut
        # Survivors are sorted ascending by bound, so every improving-eligible move runs before any flat move;
        # breaking on the flat cap never skips an improving-eligible move, and breaking on max_scores preserves
        # the best strictly improving move already discovered.
        if is_flat and max_flat_scores is not None and flat_scored >= max_flat_scores:
            if caps is not None:
                caps["flat"] = True
            break
        if max_scores is not None and scored >= max_scores:
            if caps is not None:
                caps["flat" if is_flat else "scores"] = True
            break
        panel = materialize(move)
        # Check admissibility before signature(panel) / canon so inadmissible moves skip O(K B log K) sorting
        # and can neither be returned nor overwrite a recorded admissible witness.
        if not admissible(panel):
            continue
        key = signature(panel)
        canon = tuple(int(x) for x in canonical[move])
        entry = seen.get(key)
        if entry is not None:
            if canon < entry[1]:
                entry[1] = canon
                entry[2] = move
                if entry[3] is not None:
                    entry[3] = panel
            continue
        exact_score, payload = score(panel, move)
        scored += 1
        if is_flat:
            flat_scored += 1
        if observe is not None:
            observe(panel, float(exact_score), payload)
        change = float(exact_score) - float(current_score)
        improving = change < -threshold
        seen[key] = [change, canon, move, panel if improving else None, payload if improving else None]
        if improving and (best_change is None or change < best_change):
            best_change = change
    improving = [entry for entry in seen.values() if entry[0] < -threshold]
    if not improving:
        return None, len(survivors), scored
    if choose is not None:
        return tuple(choose(improving)), len(survivors), scored
    return tuple(min(improving, key=lambda entry: (entry[0], entry[1]))), len(survivors), scored


def improves(new_ll, old_ll) -> bool:
    """A log-likelihood rise beyond the float resolution of the join score -2 LL: t = max(1e-8,
    1e-9 (1 + 2|LL|)), as in moves.best_improvement."""
    return 2.0 * (new_ll - old_ll) > max(IMPROVEMENT_ABSOLUTE, IMPROVEMENT_RELATIVE * (1.0 + 2.0 * abs(old_ll)))


__all__ = [
    "KINDS",
    "MOVES_PER_CHUNK",
    "Moves",
    "replaced_row",
    "structural_move_bounds",
    "improvement_cutoff",
    "lower_bounds",
    "best_improvement",
    "improves",
]
