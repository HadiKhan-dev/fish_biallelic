"""Build the candidate bank and starting panels for each local selection block.

Owns LS17-LS20: nearest-donor completion, discovery endpoint families, nested
marginal-likelihood classes and whole-family budget admission. Must not schedule workers,
read storage or choose the final path-search outcome.
Method: docs/methods/selection.md#ls17.
Donors overwrite only unknown sites before deduplication and the variant cap;
every completion enters the bank. Both fixed-K usage schedules remain. Starts
retain first/last enumeration under the explicit convention; admitted endpoint
families keep their complete membership. Start, score and round backstops affect
result identity and are reported.
"""

from __future__ import annotations

import bisect
import itertools
import math
import warnings
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from ...contracts.selection import BankSummary
from ...core.concurrency import ThreadSource, threaded_each
from ...core.ties import (
    NOISE_MOTION,
    WIDE_CLASS_QUANTA,
    census,
    census_enabled,
    fixed_policy,
    improves,
    reverse_conventions,
    tie_classes,
)
from ..discovery.api import (
    DiscoveryParameters,
    ScoreWorkspace,
    deduplicate,
    fit_panels,
    panel_key,
    prepare_workspace,
    release_alleles,
    score_solutions,
    solution_tie_mask,
    uniform_intervals,
)
from ..shared.copying import COPYING_RATE
from ..shared.copying_model import PreparedBlock
from ..shared.misfit import cohort_law, site_frequency
from .fit import canonical as canonical_start
from .fit import unique_rows as unique_integer_rows
from .parameters import (
    BANK_COMPLETION_ROW_FACTOR,
    BANK_FIT_K_EXTRA,
    BANK_FIT_K_FACTOR,
    BANK_MAX_ROWS_FACTOR,
    BANK_MAX_ROWS_FLOOR,
    BANK_MAX_SOURCES,
    BANK_TIE_SET_CAP,
    RACE_KEEP,
    RACE_PROBE_ITERATIONS,
    SEARCH_MAX_STARTS,
    CandidateBankParameters,
    race_keep,
    race_min_starts,
)

__all__ = ["complete_proposals", "nested_tie_set", "candidate_bank"]


def _pack_binary_rows(matrix: np.ndarray) -> tuple[np.ndarray, list[bytes]] | None:
    """Bit-packed ``uint8[R, ceil(L/8)]`` and per-row bytes when ``matrix`` is binary 0/1 with ``L > 0``."""
    arr = np.asarray(matrix)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return None
    if arr.shape[0] == 0:
        return np.empty((0, (arr.shape[1] + 7) // 8), dtype=np.uint8), []
    if int(arr.min()) < 0 or int(arr.max()) > 1:
        return None
    packed = np.packbits(arr.astype(np.uint8, copy=False), axis=1)
    return packed, [row.tobytes() for row in packed]


def _unique_binary_rows(matrix) -> np.ndarray:
    """Distinct rows in exact lexicographic order as C-contiguous ``int64`` in O(R L log R) (no insertion sort)."""
    arr = np.asarray(matrix, dtype=np.int64)
    n = arr.shape[0]
    if n <= 1 or arr.shape[1] == 0:
        return np.array(arr[: min(n, 1)], dtype=np.int64, order="C", copy=True)
    packed_info = _pack_binary_rows(arr)
    if packed_info is None:
        return np.ascontiguousarray(unique_integer_rows(arr), dtype=np.int64)
    _packed, keys = packed_info
    order = sorted(range(n), key=keys.__getitem__)
    keep = [order[0]]
    prev = keys[order[0]]
    for idx in order[1:]:
        cur = keys[idx]
        if cur != prev:
            keep.append(idx)
            prev = cur
    return np.ascontiguousarray(arr[keep], dtype=np.int64)


def _row_key_list(matrix: np.ndarray, *, pack: bool = True) -> list[bytes]:
    """Exact lexicographic byte key per row (bit-packed when ``pack`` and binary 0/1 with ``L > 0``)."""
    arr = np.asarray(matrix)
    if pack:
        info = _pack_binary_rows(arr)
        if info is not None:
            return info[1]
    return [row.astype(np.int8, copy=False).tobytes() for row in arr]


def _cap_bank_rows(
    priority_panels: list[np.ndarray],
    extra_panels: list[np.ndarray],
    cap: int,
    length: int,
    *,
    reverse: bool,
) -> tuple[np.ndarray, bool]:
    """Deduplicate and cap candidate-bank rows to ``<= cap``, keeping ``priority_panels`` rows first and trimming
    excess sorted rows deterministically via ``reverse_conventions``."""
    nonempty_prio = [np.asarray(p, dtype=np.int64) for p in priority_panels if len(p)]
    prio = _unique_binary_rows(np.vstack(nonempty_prio)) if nonempty_prio else np.empty((0, length), dtype=np.int64)
    rev = reverse_conventions(reverse)
    if len(prio) > cap:
        kept = prio[-cap:] if (rev and cap > 0) else prio[: max(0, cap)]
        return np.ascontiguousarray(kept, dtype=np.int64), True
    nonempty_extra = [np.asarray(p, dtype=np.int64) for p in extra_panels if len(p)]
    if not nonempty_extra:
        return prio, False
    extra = _unique_binary_rows(np.vstack(nonempty_extra))
    prio_pack = _pack_binary_rows(prio)
    extra_pack = _pack_binary_rows(extra) if prio_pack is not None else None
    if prio_pack is not None and extra_pack is not None:
        prio_keys = set(prio_pack[1])
        extra_keys = extra_pack[1]
    else:
        prio_keys = set(_row_key_list(prio, pack=False))
        extra_keys = _row_key_list(extra, pack=False)
    novel_idx = [i for i, key in enumerate(extra_keys) if key not in prio_keys]
    if not novel_idx:
        return prio, False
    room = cap - len(prio)
    capped = len(novel_idx) > room
    if capped:
        novel_idx = novel_idx[-room:] if (rev and room > 0) else novel_idx[:room]
    if not novel_idx:
        return prio, capped
    return _unique_binary_rows(np.vstack((prio, extra[novel_idx]))), capped


def complete_proposals(
    original_latent,
    proposal_panels,
    variant_cap: int = CandidateBankParameters.completion_variant_cap,
    *,
    reverse: bool = False,
):
    """(sources, bank rows, missing cells, overflow): the latent panel and each proposal panel's
    completed rows as search sources, and every distinct completion as a bank row (capped at O(K)).

    A partial row takes the alleles of its nearest latent rows on its uncalled sites. When equally near
    donors give different completions, the panel makes one source per
    combination of its tied rows' completions (no donor is preferred; the score tie sets and the
    path objective decide). A panel with more than ``variant_cap`` combinations keeps only the rows
    with a unique completion as its source (overflow: counted). Tied donor completions are admitted
    to the bank in ascending tie-size whole classes up to ``BANK_COMPLETION_ROW_FACTOR * max(1, K)``
    (never preferring one equidistant donor over another), and total bank rows are capped at
    ``max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * max(1, K))``."""
    original = _unique_binary_rows(original_latent)
    k0, length = original.shape
    alt_cap = BANK_COMPLETION_ROW_FACTOR * max(1, k0)
    bank_cap = max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * max(1, k0))
    proposals = [np.asarray(panel) for panel in proposal_panels]
    # Pack row keys only when every compared matrix is strictly binary 0/1 so identical rows hash identically.
    all_binary = (
        length > 0
        and (k0 == 0 or (int(original.min()) >= 0 and int(original.max()) <= 1))
        and all(p.size == 0 or int(p.max()) <= 1 for p in proposals)
    )
    orig_keys = set(_row_key_list(original, pack=all_binary))
    sources: list[np.ndarray] = [original]
    base_rows: list[np.ndarray] = [original]
    class_rows: dict[int, dict[bytes, np.ndarray]] = {}
    class_panels: dict[int, set[int]] = {}
    overflowed_size: int | None = None
    panel_overflowed: set[int] = set()
    missing = 0
    for panel_idx, panel in enumerate(proposals):
        fixed: list[np.ndarray] = []
        options: list[np.ndarray] = []
        for row in panel:
            known = row >= 0
            missing += int((~known).sum())
            if not known.any():
                continue
            if known.all():
                fixed.append(row.astype(np.int64))
                continue
            if k0 == 0:
                continue
            distance = np.sum(original[:, known] != row[known], axis=1)
            donors = original[distance == distance.min()].copy()
            donors[:, known] = row[known]
            donors = _unique_binary_rows(donors)
            if len(donors) == 1:
                fixed.append(donors[0])
            else:
                options.append(donors)
                tie_size = len(donors)
                class_panels.setdefault(tie_size, set()).add(panel_idx)
                if overflowed_size is not None and tie_size >= overflowed_size:
                    panel_overflowed.add(panel_idx)
                    continue
                bucket = class_rows.setdefault(tie_size, {})
                for d_row, d_key in zip(donors, _row_key_list(donors, pack=all_binary), strict=True):
                    if d_key not in orig_keys:
                        bucket.setdefault(d_key, d_row)
                if len(bucket) > alt_cap:
                    overflowed_size = tie_size
                    for drop_size in [s for s in class_rows if s >= tie_size]:
                        del class_rows[drop_size]
                        panel_overflowed.update(class_panels.get(drop_size, ()))
        if options and math.prod(len(choices) for choices in options) > variant_cap:
            panel_overflowed.add(panel_idx)
            options = []
        variants: dict[bytes, np.ndarray] = {}
        for choice in itertools.product(*options):
            rows = fixed + list(choice)
            if rows:
                variant = _unique_binary_rows(np.asarray(rows))
                variants.setdefault(variant.astype(np.int8).tobytes(), variant)
        if variants:
            for key in sorted(variants):
                sources.append(variants[key])
                base_rows.append(variants[key])
        else:
            sources.append(np.empty((0, length), np.int64))
            if fixed:
                base_rows.append(np.asarray(fixed, dtype=np.int64))
    base_panel = _unique_binary_rows(np.vstack(base_rows)) if base_rows else np.empty((0, length), np.int64)
    base_keys = set(_row_key_list(base_panel, pack=all_binary))
    kept_alts: list[np.ndarray] = []
    kept_alt_keys: set[bytes] = set()
    for tie_size in sorted(class_rows):
        if overflowed_size is not None and tie_size >= overflowed_size:
            panel_overflowed.update(class_panels.get(tie_size, ()))
            continue
        new_items = [
            (key, row) for key, row in class_rows[tie_size].items() if key not in base_keys and key not in kept_alt_keys
        ]
        if len(kept_alt_keys) + len(new_items) <= alt_cap:
            for key, row in new_items:
                kept_alt_keys.add(key)
                kept_alts.append(row)
        else:
            for drop_size in sorted(class_rows):
                if drop_size >= tie_size:
                    panel_overflowed.update(class_panels.get(drop_size, ()))
            break
    extra = [base_panel]
    if kept_alts:
        extra.append(np.asarray(kept_alts, dtype=np.int64))
    bank_panel, bank_capped = _cap_bank_rows([original], extra, bank_cap, length, reverse=reverse)
    overflow = len(panel_overflowed) + (1 if bank_capped and not panel_overflowed else 0)
    return tuple(sources), bank_panel, missing, overflow


def _race(
    workspace,
    starts,
    selection_score,
    ensure_scored=None,
    *,
    keep: int = RACE_KEEP,
    quantum: float | None = None,
    reverse: bool = False,
    cap: int | None = None,
    on_cap=None,
):
    """The ``keep`` starts whose short fits (RACE_PROBE_ITERATIONS fixed-K iterations) reach the best
    selection score (the panel's marginal likelihood), in start order; ties at the cut are kept whole
    via single-linkage ``tie_classes`` (with the wide-class anchored-band guard).

    A neighbour round of the bank search can propose thousands of panels at low depth (drops, adds and every
    single-row replacement by a bank row) and fits each to convergence, while only the best-scored endpoints are
    admitted. The short fits share the workspace's cached transitions with the full fits that follow, so the
    probe's work is not repeated. A start whose short fit ranks low is not fitted further: a stated approximation
    that bounds the bank's work per round instead of growing it with the bank."""
    if keep <= 0:
        return []
    if len(starts) <= keep:
        return starts

    class _Entry:
        __slots__ = ("solution",)

        def __init__(self, solution):
            self.solution = solution

    synchronized, refitted, families = fit_panels(workspace, starts, RACE_PROBE_ITERATIONS, with_families=True)
    by_key = {solution.key: solution for solution in (*synchronized, *refitted)}
    if ensure_scored is not None:
        ensure_scored(by_key[key] for family in families for key in family if key in by_key)
    scores = []
    for family in families:
        values = [selection_score(_Entry(by_key[key])) for key in family if key in by_key]
        scores.append(max(values) if values else -np.inf)
    if quantum is None:
        quantum = float(workspace.quanta.nll)
    classes = tie_classes(
        [-float(score) for score in scores],
        quantum,
        content=[np.ascontiguousarray(start, dtype=np.int8) for start in starts],
        motion=NOISE_MOTION["nll"],
        reverse=fixed_policy("selection.bank.race", quantum, reverse=reverse).reverse,
    )
    order = classes.order
    cut_class = int(classes.classes[int(order[keep - 1])])
    if classes.spans[cut_class] > WIDE_CLASS_QUANTA * quantum:
        cut_score = scores[int(order[keep - 1])]
        kept = {index for index in range(len(starts)) if scores[index] >= cut_score - quantum}
    else:
        kept = {index for index in range(len(starts)) if int(classes.classes[index]) <= cut_class}
    max_keep = 2 * keep if cap is None else int(cap)
    if max_keep >= 0 and len(kept) > max_keep:
        # Cap massive straddling tie classes along the convention-ordered ``classes.order`` (reverses under reverse).
        ordered_kept = [int(index) for index in order if int(index) in kept]
        kept = set(ordered_kept[:max_keep])
        if on_cap is not None:
            on_cap()
    return [start for index, start in enumerate(starts) if index in kept]


def _neighbour_descriptors_binary(
    p_pack: np.ndarray,
    p_keys: list[bytes],
    b_pack: np.ndarray,
    b_keys: list[bytes],
    *,
    bank_sorted: bool = False,
):
    """Yield ``(kind, i, e)`` descriptors (0=drop, 1=add, 2=replace) in exact ``_neighbours`` order without copying
    ``(K, L)`` arrays. Replacements are sorted by ``(hamming_distance, i, lex_rank(bank[e]))``."""
    k = len(p_keys)
    present = set(p_keys)
    extra_idx = [e for e, key in enumerate(b_keys) if key not in present]
    if k > 1:
        for i in range(k):
            yield 0, i, -1
    for e in extra_idx:
        yield 1, -1, e
    n_extra = len(extra_idx)
    if k == 0 or n_extra == 0:
        return
    if bank_sorted:
        extra_rank = list(range(n_extra))
    else:
        order = sorted(range(n_extra), key=lambda ei: b_keys[extra_idx[ei]])
        extra_rank = [0] * n_extra
        for pos in range(1, n_extra):
            cur, prev = order[pos], order[pos - 1]
            extra_rank[cur] = extra_rank[prev] + (1 if b_keys[extra_idx[cur]] != b_keys[extra_idx[prev]] else 0)
    extra_pack = b_pack[extra_idx]
    n_bytes = max(1, p_pack.shape[1])
    chunk = max(1, min(n_extra, (256 * 1024) // max(1, k * n_bytes)))
    replacements: list[tuple[int, int, int, int]] = []
    for start in range(0, n_extra, chunk):
        stop = min(n_extra, start + chunk)
        dists = np.bitwise_count(extra_pack[start:stop, None, :] ^ p_pack[None, :, :]).sum(axis=2, dtype=np.int64)
        for off in range(stop - start):
            ei = start + off
            e = extra_idx[ei]
            er = extra_rank[ei]
            row_d = dists[off].tolist()
            for i in range(k):
                replacements.append((row_d[i], i, er, e))
    replacements.sort(key=lambda value: value[:3])
    for _dist, i, _er, e in replacements:
        yield 2, i, e


def _neighbours(panel, bank):
    """Drops, adds of every bank row not in the panel, then replacements (closest first)."""
    panel = np.asarray(panel)
    bank = np.asarray(bank)
    p_info = _pack_binary_rows(panel)
    b_info = _pack_binary_rows(bank)
    if p_info is not None and b_info is not None:
        proposals = []
        for kind, i, e in _neighbour_descriptors_binary(p_info[0], p_info[1], b_info[0], b_info[1]):
            if kind == 0:
                proposals.append(np.delete(panel, i, axis=0))
            elif kind == 1:
                proposals.append(np.vstack((panel, bank[e])))
            else:
                new = panel.copy()
                new[i] = bank[e]
                proposals.append(new)
        return proposals
    k = len(panel)
    proposals = []
    present = {row.tobytes() for row in panel}
    extra = [row for row in bank if row.tobytes() not in present]
    if k > 1:
        for i in range(k):
            proposals.append(np.delete(panel, i, axis=0))
    for row in extra:
        proposals.append(np.vstack((panel, row)))
    replacements = []
    for row in extra:
        for i in range(k):
            replacements.append((int(np.sum(row != panel[i])), i, row.tobytes(), row))
    for _, i, _, row in sorted(replacements, key=lambda value: value[:3]):
        new = panel.copy()
        new[i] = row
        proposals.append(new)
    return proposals


@dataclass(frozen=True)
class _Deferred:
    """An admitted panel whose score is computed when a selection reads it (bank search)."""

    solution: object


def nested_tie_set(
    entries,
    levels,
    *,
    counter=None,
    kind="",
    reverse: bool,
    cap: int | None = BANK_TIE_SET_CAP,
    on_cap=None,
):
    """Every scored bank entry tied with the best under nested anchored tie classes (``levels`` as
    (value, quantum, motion) triples), after the stated prior fewer founders: at each level the best class
    goes on to the next (a class wider than the width guard keeps only the entries exactly at its
    best value). A set: the result does not depend on the order of ``entries`` (returned in (K,
    canonical key) order). Counts the decision in ``counter`` at every level."""
    candidates = sorted(entries, key=lambda entry: (entry.solution.k, entry.solution.key))
    inside = False
    wide = boundary = 0
    for position, (value, quantum, motion) in enumerate(levels):
        values = [value(entry) for entry in candidates]
        classes = tie_classes(
            values, quantum, motion=motion, reverse=fixed_policy(kind, quantum, reverse=reverse).reverse
        )
        wide += classes.wide_classes
        boundary += len(classes.boundary_gaps)
        members = [int(index) for index in np.flatnonzero(classes.classes == 0)]
        if position == 0:
            inside = len(members) > 1
        if len(members) > 1 and classes.spans[0] > WIDE_CLASS_QUANTA * quantum:
            best = min(values[index] for index in members)
            members = [index for index in members if values[index] == best]
        candidates = [candidates[index] for index in members]
        if len(candidates) == 1:
            break
    fewest = min(entry.solution.k for entry in candidates)
    if counter is not None:
        counter.note(kind, inside_tie=inside, wide=wide, boundary=boundary)
    result = [entry for entry in candidates if entry.solution.k == fewest]
    if cap is not None and cap > 0 and len(result) > cap:
        result = result[-cap:] if reverse_conventions(reverse) else result[:cap]
        if counter is not None:
            counter.note(f"{kind}.overflow" if kind else "ls.bank.tie.overflow", inside_tie=True)
        if on_cap is not None:
            on_cap()
    return result


def _admit_endpoint_families(solutions, families, scored_keys, room, quanta, *, reverse: bool):
    """Fit families are indivisible at the unchanged endpoint-count score cap.

    Overlapping families form one component, ranked by its best endpoint's exact NLL.
    Whole NLL tie classes enter together; the first nonfitting class and all lower
    ranks are omitted. No label or enumeration chooses a partial family or tie class.
    """
    by_key = {solution.key: solution for solution in solutions}
    novel = set(by_key).difference(scored_keys)
    if len(novel) <= room:
        return [by_key[key] for key in sorted(novel)], False
    leader = {key: key for key in by_key}

    def find(key):
        while leader[key] != key:
            leader[key] = leader[leader[key]]
            key = leader[key]
        return key

    for family in families:
        members = [key for key in family if key in by_key]
        if not members:
            continue
        first = find(members[0])
        for key in members[1:]:
            leader[find(key)] = first
    components: dict[bytes, set[bytes]] = {}
    for key in by_key:
        components.setdefault(find(key), set()).add(key)
    groups = [keys for keys in components.values() if keys & novel]
    values = [min(by_key[key].nll for key in keys) for keys in groups]
    classes = tie_classes(
        values, quanta.nll, reverse=fixed_policy("selection.bank.admission", quanta.nll, reverse=reverse).reverse
    )
    kept: set[bytes] = set()
    for cls in sorted(set(classes.classes.tolist())):
        class_members: set[bytes] = set()
        for index in classes.members(cls):
            class_members.update(groups[int(index)] & novel)
        if len(kept) + len(class_members) > room:
            break
        kept.update(class_members)
    return [by_key[key] for key in sorted(kept)], len(kept) < len(novel)


def _bank_search(
    likelihoods,
    observed,
    original_latent,
    proposal_panels,
    discovery_config: DiscoveryParameters,
    bank_config,
    ties=None,
    census_key=None,
    *,
    reverse: bool,
    bin_reset: float,
    intervals=None,
    cohort=None,
    census_sink=None,
    threads: ThreadSource = 1,
    map_work=None,
    unknown_mass: float,
    prepared: PreparedBlock | None = None,
    redraw_rate: float = COPYING_RATE,
):
    """(best-scored tie set (solutions), released starts (calls, latent rows) of the best-scored tie set of
    each source's endpoints, summary). The score of a panel is its marginal likelihood (science.discovery.marginal:
    the copying model summed over paths on ``intervals``, float64[L - 1] Morgans, minus the rows' cohort code, plus
    the K prior), the criterion discovery's search and the path objective read."""
    model = discovery_config.model
    likelihood = np.array(likelihoods, dtype=np.float64, order="C", copy=True)
    observed = np.ascontiguousarray(observed, dtype=np.bool_)
    active = observed.any(axis=1)
    likelihood[~observed] = 1.0 / 3.0
    sources, bank, _missing, overflow = complete_proposals(
        original_latent, proposal_panels, bank_config.completion_variant_cap, reverse=reverse
    )
    sources_capped = False
    if len(sources) > BANK_MAX_SOURCES:
        sources_capped = True
        head = sources[0]
        rest = sorted(sources[1:], key=lambda p: (len(p), _unique_binary_rows(p).astype(np.int8).tobytes()))
        room_src = BANK_MAX_SOURCES - 1
        kept_rest = rest[-room_src:] if reverse_conventions(reverse) else rest[:room_src]
        sources = (head, *kept_rest)
        if ties is not None:
            ties.note("ls.bank.source.overflow", inside_tie=True)
    if ties is not None:
        ties.note("ls.bank.completion.overflow", inside_tie=overflow > 0)
    workspace = prepare_workspace(
        likelihood,
        observed,
        model,
        bin_reset=bin_reset,
        intervals=intervals,
        cohort=cohort,
        reverse=reverse,
        threads=threads,
        unknown_copy_mass=unknown_mass,
    )
    quanta = workspace.quanta
    motion = NOISE_MOTION["nll"]
    collect = census_key is not None and census_enabled(sink=census_sink)
    every = bool(np.all(active))
    has_active = bool(np.any(active))
    sf = (
        site_frequency(cohort_law(cohort, likelihood.shape[:2]))
        if likelihood.shape[0] > 0
        else np.full(likelihood.shape[1], 0.5, dtype=np.float64)
    )
    if (
        prepared is not None
        and every
        and has_active
        and intervals is not None
        and math.isclose(float(redraw_rate), float(COPYING_RATE), rel_tol=0.0, abs_tol=0.0)
    ):
        scorer = object.__new__(ScoreWorkspace)
        scorer.threads = threads
        scorer.map_work = threaded_each if map_work is None else map_work
        scorer.observed = prepared.observed
        scorer.prepared = prepared
        scorer.site_frequency = prepared.site_frequency
    elif not has_active:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            scorer = ScoreWorkspace(
                likelihood[active],
                observed[active],
                uniform_intervals(likelihood.shape[1], bin_reset, model.snps_per_bin) if intervals is None else intervals,
                unknown_mass,
                cohort=None if cohort is None else np.asarray(cohort)[active],
                site_frequency=sf,
                threads=threads,
                map_work=threaded_each if map_work is None else map_work,
            )
        sf_arr = np.ascontiguousarray(sf, dtype=np.float64)
        sf_arr.flags.writeable = False
        plo = np.ascontiguousarray(np.log(sf_arr) - np.log1p(-sf_arr), dtype=np.float64)
        plo.flags.writeable = False
        scorer.prepared.site_frequency = sf_arr
        scorer.prepared.prior_log_odds = plo
    else:
        scorer = ScoreWorkspace(
            likelihood if every else likelihood[active],
            observed if every else observed[active],
            uniform_intervals(likelihood.shape[1], bin_reset, model.snps_per_bin) if intervals is None else intervals,
            unknown_mass,
            cohort=None if cohort is None else (np.asarray(cohort) if every else np.asarray(cohort)[active]),
            site_frequency=sf,
            threads=threads,
            map_work=threaded_each if map_work is None else map_work,
        )
    scored: dict = {}
    row_ids: dict[bytes, int] = {}

    def _intern(key: bytes) -> int:
        rid = row_ids.get(key)
        if rid is None:
            rid = len(row_ids)
            row_ids[key] = rid
        return rid

    def _panel_sig(panel) -> tuple[int, ...]:
        arr = np.asarray(panel)
        info = _pack_binary_rows(arr)
        if info is not None:
            return tuple(sorted({_intern(b"b" + key) for key in info[1]}))
        return tuple(sorted({_intern(b"r" + row.astype(np.int8, copy=False).tobytes()) for row in arr}))

    fitted_starts: set[tuple[int, ...]] = set()
    endpoint_keys: dict[tuple[int, ...], tuple[bytes, ...]] = {}
    bank_packed_info = _pack_binary_rows(bank)
    bank_ids = [_intern(b"b" + key) for key in bank_packed_info[1]] if bank_packed_info is not None else []
    state = dict(budget_bound=bool(sources_capped), selected=None)
    marginal: dict = {}

    def _mark_budget_bound() -> None:
        state["budget_bound"] = True

    def ensure_scored(solutions):
        """Batch-score any unscored panels once in parallel through ``scorer``."""
        unscored = []
        seen_keys: set[bytes] = set()
        for solution in solutions:
            key = solution.key
            if key not in marginal and key not in seen_keys:
                seen_keys.add(key)
                unscored.append(solution)
        if unscored:
            for solution, value in zip(unscored, score_solutions(scorer, unscored, active), strict=True):
                marginal[solution.key] = value

    def panel_score(solution):
        """The panel's marginal-likelihood score (PanelScore), computed once per panel key."""
        value = marginal.get(solution.key)
        if value is None:
            value = marginal[solution.key] = score_solutions(scorer, [solution], active)[0]
        return value

    def selection_score(entry) -> float:
        return panel_score(entry.solution).log_score

    def select(round_label):
        """The best-scored tie set over everything admitted: the best class of -selection_score,
        inside it the best class of the NLL, then the prior fewer founders; retain every member."""
        entries = list(scored.values())
        if not entries:
            return ()
        ensure_scored(entry.solution for entry in entries)
        if collect:
            census(
                "ls.bank.marginal",
                f"{census_key}/bank/{round_label}",
                sorted(-selection_score(entry) for entry in entries)[:8],
                sink=census_sink,
            )
        return nested_tie_set(
            entries,
            (
                (lambda entry: -selection_score(entry), quanta.nll, motion),
                (lambda entry: entry.solution.nll, quanta.nll, motion),
            ),
            counter=ties,
            kind="ls.bank.marginal",
            reverse=reverse,
            on_cap=_mark_budget_bound,
        )

    def best_score(tied) -> float:
        return max(selection_score(entry) for entry in tied)

    def _run_novel(novel_pairs, k: int, require_score: bool):
        novel = []
        for sig, panel in novel_pairs:
            fitted_starts.add(sig)
            novel.append(panel)
        if not require_score and len(novel) > race_min_starts(k):
            probe_budget = max(0, int(bank_config.score_backstop(k)))

            def _ensure_scored_raced(solutions):
                unscored = []
                seen_keys: set[bytes] = set()
                for solution in solutions:
                    key = solution.key
                    if key not in marginal and key not in seen_keys:
                        seen_keys.add(key)
                        unscored.append(solution)
                if not unscored:
                    return
                room_probe = max(0, probe_budget - len(marginal))
                if len(unscored) > room_probe:
                    state["budget_bound"] = True
                    if ties is not None:
                        ties.note("ls.bank.race_score.overflow", inside_tie=True)
                    if room_probe == 0:
                        return
                    classes = tie_classes(
                        [sol.nll for sol in unscored],
                        quanta.nll,
                        content=[sol.key for sol in unscored],
                        reverse=fixed_policy("selection.bank.race", quanta.nll, reverse=reverse).reverse,
                    )
                    unscored = [unscored[int(idx)] for idx in classes.order[:room_probe]]
                for solution, value in zip(unscored, score_solutions(scorer, unscored, active), strict=True):
                    marginal[solution.key] = value

            def _raced_selection_score(entry) -> float:
                cached = marginal.get(entry.solution.key)
                return -np.inf if cached is None else cached.log_score

            def _on_race_cap() -> None:
                state["budget_bound"] = True
                if ties is not None:
                    ties.note("ls.bank.race.overflow", inside_tie=True)

            novel = _race(
                workspace,
                novel,
                _raced_selection_score,
                ensure_scored=_ensure_scored_raced,
                keep=race_keep(k),
                quantum=quanta.nll,
                reverse=reverse,
                on_cap=_on_race_cap,
            )
        synchronized, refitted, families = fit_panels(workspace, novel, model.max_iterations, with_families=True)
        unique = deduplicate((*synchronized, *refitted), reverse=reverse)
        if len(novel) == 1:
            endpoint_keys[_panel_sig(novel[0])] = tuple(solution.key for solution in unique)
        room = max(0, bank_config.score_backstop(k) - len(scored))
        pending, bounded = _admit_endpoint_families(unique, families, set(scored), room, quanta, reverse=reverse)
        state["budget_bound"] |= bounded
        if reverse:
            # Keep-first per key (a convention): the last admitted fit of a key replaces it.
            pending += [solution for solution in unique if solution.key in scored]
        if require_score:
            ensure_scored(pending)
            for solution in pending:
                scored[solution.key] = panel_score(solution)
        else:
            for solution in pending:
                scored[solution.key] = _Deferred(solution)
        return tuple(scored[solution.key] for solution in unique if solution.key in scored)

    def fit_and_score(panels, require_score=False):
        selected = state["selected"]
        k = selected[0].solution.k if selected else max((len(panel) for panel in panels), default=0)
        start_limit = max(0, int(bank_config.start_backstop(k)))
        seen_call: set[tuple[int, ...]] = set()
        kept_deque: deque[tuple[tuple[int, ...], object]] = deque(maxlen=start_limit)
        kept_list: list[tuple[tuple[int, ...], object]] = []
        all_sigs: list[tuple[int, ...]] = []
        for panel in panels:
            if not len(panel):
                continue
            sig = _panel_sig(panel)
            if sig in fitted_starts:
                if not kept_list and not kept_deque:
                    all_sigs.append(sig)
                continue
            if sig in seen_call:
                continue
            seen_call.add(sig)
            if reverse:
                if len(kept_deque) == start_limit:
                    state["budget_bound"] = True
                if start_limit > 0:
                    kept_deque.append((sig, panel))
            else:
                if len(kept_list) < start_limit:
                    kept_list.append((sig, panel))
                else:
                    # Budget-bound: keep the first starts in enumeration order (last under reverse_conventions).
                    state["budget_bound"] = True
                    break
        chosen = list(kept_deque) if reverse else kept_list
        if not chosen:
            keys: set[bytes] = set()
            for sig in all_sigs:
                keys.update(endpoint_keys.get(sig, ()))
            # Canonical key order (a set's iteration order depends on the hash seed).
            return tuple(scored[key] for key in sorted(keys) if key in scored)
        novel_pairs = [(sig, _unique_binary_rows(panel)) for sig, panel in chosen]
        return _run_novel(novel_pairs, k, require_score)

    def _fit_and_score_neighbours(selected_entries):
        if bank_packed_info is None:
            neighbours = []
            for entry in selected_entries:
                neighbours.extend(_neighbours(entry.solution.haplotypes, bank))
            fit_and_score(neighbours)
            return
        k = selected_entries[0].solution.k
        start_limit = max(0, int(bank_config.start_backstop(k)))
        b_pack, b_keys = bank_packed_info
        seen_call: set[tuple[int, ...]] = set()
        kept_deque: deque[tuple[tuple[int, ...], int, int, int, int]] = deque(maxlen=start_limit)
        kept_list: list[tuple[tuple[int, ...], int, int, int, int]] = []
        entry_cache: list[tuple[np.ndarray, list[bytes]]] = []
        stop = False
        for entry_idx, entry in enumerate(selected_entries):
            p = _unique_binary_rows(entry.solution.haplotypes)
            p_info = _pack_binary_rows(p)
            if p_info is None:
                neighbours = []
                for item in selected_entries:
                    neighbours.extend(_neighbours(item.solution.haplotypes, bank))
                fit_and_score(neighbours)
                return
            p_pack, p_keys = p_info
            entry_cache.append((p, p_keys))
            id_of = [_intern(b"b" + key) for key in p_keys]
            sorted_ids = tuple(sorted(id_of))
            pos_of = {rid: pos for pos, rid in enumerate(sorted_ids)}
            row_pos = [pos_of[rid] for rid in id_of]
            for kind, i, e in _neighbour_descriptors_binary(p_pack, p_keys, b_pack, b_keys, bank_sorted=True):
                if kind == 0:
                    rp = row_pos[i]
                    sig = sorted_ids[:rp] + sorted_ids[rp + 1 :]
                elif kind == 1:
                    eid = bank_ids[e]
                    ins = bisect.bisect_left(sorted_ids, eid)
                    sig = sorted_ids[:ins] + (eid,) + sorted_ids[ins:]
                else:
                    rp = row_pos[i]
                    eid = bank_ids[e]
                    tmp = sorted_ids[:rp] + sorted_ids[rp + 1 :]
                    ins = bisect.bisect_left(tmp, eid)
                    sig = tmp[:ins] + (eid,) + tmp[ins:]
                if sig in fitted_starts or sig in seen_call:
                    continue
                seen_call.add(sig)
                if reverse:
                    if len(kept_deque) == start_limit:
                        state["budget_bound"] = True
                    if start_limit > 0:
                        kept_deque.append((sig, entry_idx, kind, i, e))
                else:
                    if len(kept_list) < start_limit:
                        kept_list.append((sig, entry_idx, kind, i, e))
                    else:
                        state["budget_bound"] = True
                        stop = True
                        break
            if stop:
                break
        chosen = list(kept_deque) if reverse else kept_list
        if not chosen:
            return
        novel_pairs = []
        for sig, entry_idx, kind, i, e in chosen:
            p, p_keys = entry_cache[entry_idx]
            if kind == 0:
                mat = np.delete(p, i, axis=0)
            elif kind == 1:
                ins = bisect.bisect_left(p_keys, b_keys[e])
                mat = np.insert(p, ins, bank[e], axis=0)
            else:
                base = np.delete(p, i, axis=0)
                ins = bisect.bisect_left(p_keys, b_keys[e])
                pos = ins - (1 if ins > i else 0)
                mat = np.insert(base, pos, bank[e], axis=0)
            novel_pairs.append((sig, np.ascontiguousarray(mat, dtype=np.int64)))
        _run_novel(novel_pairs, k, False)

    # Each source separately first: fair source-only refits that protect every input basin. The
    # candidate starts are every source's best-scored tie set (a set of panels: neither the source
    # order nor a key order decides; the path objective chooses among them, rounds.py).
    starts_by_key = {}
    for index, panel in enumerate(sources):
        values = fit_and_score([panel], require_score=True)
        if not values and len(panel):
            key = panel_key(panel)
            values = (scored[key],) if key in scored else ()
        if values and collect:
            census(
                "ls.bank.source",
                f"{census_key}/bank/source{index}",
                sorted(-score.log_score for score in values)[:8],
                sink=census_sink,
            )
        if values:
            for score in nested_tie_set(
                values,
                (
                    (lambda score: -score.log_score, quanta.nll, motion),
                    (lambda score: score.solution.nll, quanta.nll, motion),
                ),
                counter=ties,
                kind="ls.bank.source",
                reverse=reverse,
                on_cap=_mark_budget_bound,
            ):
                starts_by_key[score.solution.key] = score
    start_keys = sorted(starts_by_key)
    if len(start_keys) > BANK_TIE_SET_CAP:
        state["budget_bound"] = True
        start_keys = start_keys[-BANK_TIE_SET_CAP:] if reverse_conventions(reverse) else start_keys[:BANK_TIE_SET_CAP]
        if ties is not None:
            ties.note("ls.bank.start.overflow", inside_tie=True)
    start_set = [starts_by_key[key] for key in start_keys]
    k_src = max((len(panel) for panel in sources), default=0)
    n_active = int(active.sum())
    n_sites = int(likelihood.shape[1])
    sample_ceiling = 2 * n_active
    k_ceiling = min(sample_ceiling, 1 << n_sites) if n_sites < sample_ceiling.bit_length() else sample_ceiling
    bank_fit_cap = min(BANK_FIT_K_FACTOR * k_src + BANK_FIT_K_EXTRA, k_ceiling)
    if len(bank) <= bank_fit_cap:
        fit_and_score([bank])
    else:
        state["budget_bound"] = True
        if ties is not None:
            ties.note("ls.bank.joint_fit.overflow", inside_tie=True)
    selected = state["selected"] = select("r0")
    if not selected:
        # A wholly omitted initial family supplies no selected panel. The public bank
        # caller retains its existing original_latent incumbent and raw start.
        summary = BankSummary(
            bank_rows=len(bank),
            fitted_starts=len(fitted_starts),
            scored=0,
            selected_k=0,
            rounds=0,
            budget_bound=True,
            selected_tied=0,
            starts=0,
        )
        return (), (), summary
    rounds = 0
    while True:
        if rounds >= bank_config.round_backstop(selected[0].solution.k):
            state["budget_bound"] = True
            break
        before = best_score(selected)
        _fit_and_score_neighbours(selected)
        selected = state["selected"] = select(f"r{rounds + 1}")
        rounds += 1
        if collect:
            census(
                "ls.bank.stop", f"{census_key}/bank/stop{rounds}", (-best_score(selected), -before), sink=census_sink
            )
        if not improves(best_score(selected), before, quanta.improvement):
            break
        if len(scored) >= bank_config.score_backstop(selected[0].solution.k):
            state["budget_bound"] = True
            break
    releases = {}

    def released(score):
        """(released calls, latent rows) of a scored endpoint (raw-discovery rule)."""
        if score is None:
            return None
        solution = score.solution
        rle = solution.bin_assignments
        if rle is not None:
            key = (
                solution.key,
                rle.seg_offsets.tobytes(),
                rle.seg_bstop.tobytes(),
                rle.seg_a.tobytes(),
                rle.seg_b.tobytes(),
                rle.tie_offsets.tobytes(),
                rle.tie_states.tobytes(),
            )
            if key not in releases:
                _, _, calls = release_alleles(
                    likelihood,
                    solution.haplotypes,
                    solution.assignments,
                    observed,
                    cohort,
                    discovery_config.release,
                    quanta,
                    bin_assignments=rle,
                )
                releases[key] = calls
            return releases[key], solution.haplotypes
        tie_mask = solution_tie_mask(solution)
        key = (solution.key, tie_mask.tobytes())
        if key not in releases:
            _, _, calls = release_alleles(
                likelihood,
                solution.haplotypes,
                solution.assignments,
                observed,
                cohort,
                discovery_config.release,
                quanta,
                tie_mask=tie_mask,
            )
            releases[key] = calls
        return releases[key], solution.haplotypes

    summary = BankSummary(
        bank_rows=len(bank),
        fitted_starts=len(fitted_starts),
        scored=len(scored),
        selected_k=selected[0].solution.k,
        rounds=rounds,
        budget_bound=bool(state["budget_bound"]),
        selected_tied=len(selected),
        starts=len(start_set),
    )
    return (tuple(entry.solution for entry in selected), tuple(released(score) for score in start_set), summary)


def candidate_bank(
    likelihoods,
    observed,
    original_latent,
    proposal_panels,
    discovery_config: DiscoveryParameters,
    bank_config,
    incumbent_panel=None,
    *,
    ties=None,
    census_key=None,
    alternatives=(),
    reverse: bool,
    bin_reset: float,
    intervals=None,
    cohort=None,
    census_sink=None,
    threads: ThreadSource = 1,
    map_work=None,
    unknown_mass: float,
    prepared: PreparedBlock | None = None,
    redraw_rate: float = COPYING_RATE,
):
    """(start panels, bank rows, summary or None) of a block's path search.

    ``unknown_mass``: the contig's estimate of the unexplained copy's mass (contracts.discovery.UnexplainedCopyEstimate),
    the fixed-K refits' and the panel score's unknown-copy mass.

    ``cohort``: float[N, L, 2] the cells' cohort homozygote shares, the unexplained copy's law of the fixed-K refits
    (science.shared.misfit); None = the uniform allele law.

    ``bin_reset``: the block's reset probability between discovery's switching bins (science.discovery.api.bin_reset),
    for the fixed-K refits of the proposals; ``intervals``: float64[L - 1] Morgans between the block's sites, the
    panel score's copying model.

    Without proposals (the initial round) the one start is the raw latent panel and the bank its
    rows. With proposals the starts are the released best-scored tie set over all sources (distinct
    panels in canonical key order; the search runs from each and its objective decides), and the
    bank adds the raw latent rows, the starts and every member of the best-scored tie set. An incumbent
    (the previous round's selected panel) contributes all its rows. ``ties``: a
    core.ties.TieCounter for the bank's tie decisions; ``census_key``: the block's census key.
    ``alternatives``: discovery's NLL-tied alternative latent panels: extra starts
    and bank rows in the initial round, extra sources in context rounds.
    """
    original_latent = np.asarray(original_latent, dtype=np.int64)
    proposal_panels = list(proposal_panels)
    summary = None
    alternatives = [np.asarray(panel, dtype=np.int64) for panel in alternatives if len(panel)]
    if len(alternatives) > BANK_TIE_SET_CAP:
        keyed_alts = []
        for panel in alternatives:
            rows, mass = canonical_start(panel)
            keyed_alts.append((rows.astype(np.int8).tobytes(), mass.tobytes(), panel))
        keyed_alts.sort(key=lambda item: (item[0], item[1]))
        chosen_alts = keyed_alts[-BANK_TIE_SET_CAP:] if reverse_conventions(reverse) else keyed_alts[:BANK_TIE_SET_CAP]
        alternatives = [item[2] for item in chosen_alts]
        if ties is not None:
            ties.note("ls.bank.alternatives.overflow", inside_tie=True)
    length = original_latent.shape[1]
    priority_panels = [original_latent]
    if incumbent_panel is not None:
        priority_panels.append(np.asarray(incumbent_panel, dtype=np.int64))
    k_ref = max((len(p) for p in priority_panels), default=0)
    bank_cap = max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * max(1, k_ref))
    bank_capped = False
    rows_capped_any = False
    if proposal_panels:
        selected, released_starts, summary = _bank_search(
            likelihoods,
            observed,
            original_latent,
            [*proposal_panels, *alternatives],
            discovery_config,
            bank_config,
            ties,
            census_key,
            reverse=reverse,
            bin_reset=bin_reset,
            intervals=intervals,
            cohort=cohort,
            census_sink=census_sink,
            threads=threads,
            map_work=map_work,
            unknown_mass=unknown_mass,
            prepared=prepared,
            redraw_rate=redraw_rate,
        )
        distinct: dict[bytes, np.ndarray] = {}
        for calls, latent in released_starts:
            # Duplicate rows determine a start's initial frequency mass; deduplicate starts by their
            # canonical (rows, frequencies) identity.
            panel = np.where(calls >= 0, calls, latent).astype(np.int64)
            rows, mass = canonical_start(panel)
            distinct.setdefault(rows.astype(np.int8).tobytes() + mass.tobytes(), panel)
        dist_keys = sorted(distinct)
        if len(dist_keys) > SEARCH_MAX_STARTS:
            bank_capped = True
            dist_keys = (
                dist_keys[-SEARCH_MAX_STARTS:] if reverse_conventions(reverse) else dist_keys[:SEARCH_MAX_STARTS]
            )
            if ties is not None:
                ties.note("ls.bank.start.overflow", inside_tie=True)
        starts = [distinct[key] for key in dist_keys] or [original_latent]
        bank, rows_capped = _cap_bank_rows(
            priority_panels,
            [*starts, *(solution.haplotypes for solution in selected)],
            bank_cap,
            length,
            reverse=reverse,
        )
        rows_capped_any |= rows_capped
        bank_capped |= rows_capped
    elif alternatives:
        distinct = {}
        for panel in (original_latent, *alternatives):
            rows, mass = canonical_start(panel)
            distinct.setdefault(rows.astype(np.int8).tobytes() + mass.tobytes(), panel)
        dist_keys = sorted(distinct)
        if len(dist_keys) > SEARCH_MAX_STARTS:
            bank_capped = True
            dist_keys = (
                dist_keys[-SEARCH_MAX_STARTS:] if reverse_conventions(reverse) else dist_keys[:SEARCH_MAX_STARTS]
            )
            if ties is not None:
                ties.note("ls.bank.start.overflow", inside_tie=True)
        starts = [distinct[key] for key in dist_keys]
        bank, rows_capped = _cap_bank_rows(priority_panels, starts, bank_cap, length, reverse=reverse)
        rows_capped_any |= rows_capped
        bank_capped |= rows_capped
    else:
        starts = [original_latent]
        bank, rows_capped = _cap_bank_rows(priority_panels, [], bank_cap, length, reverse=reverse)
        rows_capped_any |= rows_capped
        bank_capped |= rows_capped
    if rows_capped_any and ties is not None:
        ties.note("ls.bank.rows.overflow", inside_tie=True)
    if bank_capped and isinstance(summary, BankSummary):
        summary = replace(summary, budget_bound=True)
    return starts, bank, summary
