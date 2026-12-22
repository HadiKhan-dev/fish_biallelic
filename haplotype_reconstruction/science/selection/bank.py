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
import threading
import warnings
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from hashlib import blake2b

import numpy as np

from ...contracts.selection import BankSummary
from ...core.concurrency import ThreadSource, threaded_each
from ...core.digest import json_digest
from ...core.ties import (
    NOISE_MOTION,
    WIDE_CLASS_QUANTA,
    TieCounter,
    census,
    census_enabled,
    conv_key,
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
from .fit import canonical_order
from .fit import unique_rows as unique_integer_rows
from .parameters import (
    BANK_COMPLETION_ROW_FACTOR,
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
    search_peak_founders,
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
    """Deduplicate and cap candidate-bank rows to ``<= cap``, keeping ``priority_panels`` rows first
    and ranking novel extra rows by proposal frequency descending before deterministic byte tie-break (D04-24)."""
    nonempty_prio = [np.asarray(p, dtype=np.int64) for p in priority_panels if len(p)]
    prio = _unique_binary_rows(np.vstack(nonempty_prio)) if nonempty_prio else np.empty((0, length), dtype=np.int64)
    rev = reverse_conventions(reverse)
    if len(prio) > cap:
        kept = prio[-cap:] if (rev and cap > 0) else prio[: max(0, cap)]
        return np.ascontiguousarray(kept, dtype=np.int64), True
    nonempty_extra = [np.asarray(p, dtype=np.int64) for p in extra_panels if len(p)]
    if not nonempty_extra:
        return prio, False
    stacked_extra = np.vstack(nonempty_extra)
    extra = _unique_binary_rows(stacked_extra)
    prio_pack = _pack_binary_rows(prio)
    extra_pack = _pack_binary_rows(extra) if prio_pack is not None else None
    all_pack = _pack_binary_rows(stacked_extra) if extra_pack is not None else None
    if prio_pack is not None and extra_pack is not None and all_pack is not None:
        prio_keys = set(prio_pack[1])
        extra_keys = extra_pack[1]
        freq_counts: dict[bytes, int] = {}
        for key in all_pack[1]:
            freq_counts[key] = freq_counts.get(key, 0) + 1
    else:
        prio_keys = set(_row_key_list(prio, pack=False))
        extra_keys = _row_key_list(extra, pack=False)
        freq_counts = {}
        for key in _row_key_list(stacked_extra, pack=False):
            freq_counts[key] = freq_counts.get(key, 0) + 1
    novel_idx = [i for i, key in enumerate(extra_keys) if key not in prio_keys]
    if not novel_idx:
        return prio, False
    room = cap - len(prio)
    capped = len(novel_idx) > room
    if capped:
        if room <= 0:
            novel_idx = []
        else:
            # Prefer rows supported by more extra panels before tie-breaking by canonical/reversed bytes.
            novel_idx = sorted(
                novel_idx,
                key=lambda i: (-freq_counts.get(extra_keys[i], 0), conv_key(extra_keys[i], reverse=reverse)),
            )[:room]
    if not novel_idx:
        return prio, capped
    return _unique_binary_rows(np.vstack((prio, extra[novel_idx]))), capped


def _cap_bank_sources(sources: tuple[np.ndarray, ...], cap: int, *, reverse: bool) -> tuple[tuple[np.ndarray, ...], bool]:
    """Keep ``sources[0]`` and trim ``sources[1:]`` to ``cap - 1`` in ascending ``len(p)`` order,
    reversing only the content-byte tie-break slice within the straddling ``len(p)`` bucket."""
    if len(sources) <= cap:
        return sources, False
    head = sources[0]
    room = max(0, int(cap) - 1)
    if room == 0:
        return (head,), True
    buckets: dict[int, list[tuple[bytes, np.ndarray]]] = {}
    for panel in sources[1:]:
        buckets.setdefault(len(panel), []).append((_unique_binary_rows(panel).astype(np.int8).tobytes(), panel))
    rev = reverse_conventions(reverse)
    kept_rest: list[np.ndarray] = []
    for k_len in sorted(buckets):
        bucket = sorted(buckets[k_len], key=lambda item: item[0])
        need = room - len(kept_rest)
        if need <= 0:
            break
        if len(bucket) <= need:
            kept_rest.extend(item[1] for item in bucket)
        else:
            chosen = bucket[-need:] if rev else bucket[:need]
            kept_rest.extend(item[1] for item in chosen)
            break
    return (head, *kept_rest), True


def complete_proposals(
    original_latent,
    proposal_panels,
    variant_cap: int = CandidateBankParameters.completion_variant_cap,
    *,
    reverse: bool = False,
    overflow_flags: dict[str, bool] | None = None,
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
    raw_proposals = [np.asarray(panel) for panel in proposal_panels]
    proposals: list[np.ndarray] = []
    seen_proposals: set[tuple[tuple[int, ...], bytes]] = set()
    missing = 0
    for panel in raw_proposals:
        if panel.ndim != 2 or panel.shape[0] == 0:
            continue
        informative = (panel >= 0).any(axis=1)
        if not np.any(informative):
            continue
        norm = np.ascontiguousarray(panel[informative], dtype=np.int8)
        order = canonical_order(norm)
        pkey = (norm.shape, np.ascontiguousarray(norm[order], dtype=np.int8).tobytes())
        if pkey in seen_proposals:
            continue
        seen_proposals.add(pkey)
        missing += int((~informative).sum()) * panel.shape[1]
        proposals.append(panel[informative])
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
    bucket_overflowed: set[int] = set()
    panel_overflowed: set[int] = set()
    rev_conv = reverse_conventions(reverse)

    def _swap_canon(row: np.ndarray) -> bytes:
        r0 = np.ascontiguousarray(row, dtype=np.int8)
        r1 = (1 - r0).astype(np.int8)
        cands = (r0.tobytes(), r1.tobytes(), r0[::-1].tobytes(), r1[::-1].tobytes())
        return max(cands) if rev_conv else min(cands)

    def _trim_bucket(bucket: dict[bytes, np.ndarray]) -> dict[bytes, np.ndarray]:
        if len(bucket) <= alt_cap:
            return bucket
        orbits: dict[bytes, list[tuple[bytes, np.ndarray]]] = {}
        for k_b, r_b in bucket.items():
            orbits.setdefault(_swap_canon(r_b), []).append((k_b, r_b))
        out: dict[bytes, np.ndarray] = {}
        for o_key in sorted(orbits):
            members = orbits[o_key]
            if len(out) + len(members) <= alt_cap:
                for k_b, r_b in members:
                    out[k_b] = r_b
            else:
                break
        return out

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
                bucket = class_rows.setdefault(tie_size, {})
                for d_row, d_key in zip(donors, _row_key_list(donors, pack=all_binary), strict=True):
                    if d_key not in orig_keys:
                        bucket.setdefault(d_key, d_row)
                if len(bucket) > alt_cap:
                    bucket_overflowed.add(tie_size)
                    panel_overflowed.update(class_panels.get(tie_size, ()))
                    if len(bucket) > 2 * alt_cap:
                        class_rows[tie_size] = _trim_bucket(bucket)
        # Retain top variant_cap deterministic completions instead of collapsing options -> [] (D04-24).
        # Order options and choices by 0/1-swap-invariant canonical row key so truncation is
        # invariant to proposal row order and equivariant under 0/1 REF/ALT allele exchange.
        if options and math.prod(len(choices) for choices in options) > variant_cap:
            panel_overflowed.add(panel_idx)
            ordered_options = []
            for choices in options:
                c_order = sorted(
                    range(len(choices)),
                    key=lambda idx: (
                        _swap_canon(choices[idx]),
                        conv_key(choices[idx].astype(np.int8).tobytes(), reverse=reverse),
                    ),
                )
                ordered_options.append(choices[c_order])
            ordered_options.sort(key=lambda ch: (len(ch), tuple(_swap_canon(c) for c in ch)))
            combo_iter = itertools.islice(itertools.product(*ordered_options), max(0, int(variant_cap)))
        else:
            combo_iter = itertools.product(*options)
        variants: dict[bytes, np.ndarray] = {}
        for choice in combo_iter:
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
    for tie_size in bucket_overflowed:
        if tie_size in class_rows:
            class_rows[tie_size] = _trim_bucket(class_rows[tie_size])
        panel_overflowed.update(class_panels.get(tie_size, ()))
    base_panel = _unique_binary_rows(np.vstack(base_rows)) if base_rows else np.empty((0, length), np.int64)
    base_keys = set(_row_key_list(base_panel, pack=all_binary))
    kept_alts: list[np.ndarray] = []
    kept_alt_keys: set[bytes] = set()
    for tie_size in sorted(class_rows):
        new_items = [
            (key, row) for key, row in class_rows[tie_size].items() if key not in base_keys and key not in kept_alt_keys
        ]
        room_alt = alt_cap - len(kept_alt_keys)
        if len(new_items) <= room_alt:
            for key, row in new_items:
                kept_alt_keys.add(key)
                kept_alts.append(row)
        else:
            # Fill cleanly up to alt_cap by whole Klein-four (0/1-swap & mirror) orbits instead of
            # wiping out the entire straddling tie-size tier (D04-24).
            if room_alt > 0:
                orbits: dict[bytes, list[tuple[bytes, np.ndarray]]] = {}
                for key, row in new_items:
                    orbits.setdefault(_swap_canon(row), []).append((key, row))
                for o_key in sorted(orbits):
                    members = orbits[o_key]
                    if len(kept_alt_keys) + len(members) <= alt_cap:
                        for key, row in members:
                            kept_alt_keys.add(key)
                            kept_alts.append(row)
                    else:
                        break
            for drop_size in sorted(class_rows):
                if drop_size >= tie_size:
                    panel_overflowed.update(class_panels.get(drop_size, ()))
            break
    extra = [base_panel]
    if kept_alts:
        extra.append(np.asarray(kept_alts, dtype=np.int64))
    bank_panel, bank_capped = _cap_bank_rows([original], extra, bank_cap, length, reverse=reverse)
    if overflow_flags is not None:
        overflow_flags["completion"] = bool(panel_overflowed)
        overflow_flags["rows"] = bool(bank_capped)
    overflow = len(panel_overflowed) + (1 if bank_capped and not panel_overflowed else 0)
    return tuple(sources), bank_panel, missing, overflow


def _race_keep_indices(
    starts,
    scores: list[float],
    keep: int,
    quantum: float,
    *,
    reverse: bool,
    cap: int | None,
    on_cap=None,
) -> list[int]:
    """Select the winning ``keep`` start indices with whole tie-class retention and wide-class guard."""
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
    return [index for index in range(len(starts)) if index in kept]


def _race_target(k: int, count: int) -> int:
    """Contract the full-fit allowance by one per extra start down to the scalable floor."""
    limit = race_min_starts(k)
    return min(count, max(race_keep(k), limit - max(0, count - limit - 1)))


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
    omissions: list[dict] | None = None,
):
    """Progressive two-stage halving race returning the ``keep`` starts with best marginal score (D04-22).

    When ``len(starts) > 2 * keep``, Stage 1 probes all starts for ``RACE_PROBE_ITERATIONS`` (3) iterations
    and halves to ``max(2 * keep, ceil(len(starts) / 2))`` (keeping whole tie classes), then Stage 2 refines
    those survivors for ``3 * RACE_PROBE_ITERATIONS`` (9) iterations before selecting ``keep``.
    Smaller fields use the same final depth, omitting only the elimination stage.
    Because the workspace caches fixed-K transitions, earlier probe iterations are reused by later stages
    and by the full fits that follow. Ties at every cut are kept whole via ``tie_classes`` with the
    wide-class anchored-band guard.
    """
    if keep <= 0:
        return []
    if len(starts) <= keep:
        return starts
    if quantum is None:
        quantum = float(workspace.quanta.nll)

    class _Entry:
        __slots__ = ("solution",)

        def __init__(self, solution):
            self.solution = solution

    def _probe_scores(cur_starts, n_iters: int) -> list[float]:
        synchronized, refitted, families = fit_panels(
            workspace, cur_starts, n_iters, with_families=True, omissions=omissions
        )
        by_key = {solution.key: solution for solution in (*synchronized, *refitted)}
        if ensure_scored is not None:
            ensure_scored(by_key[key] for family in families for key in family if key in by_key)
        out: list[float] = []
        for family in families:
            values = [selection_score(_Entry(by_key[key])) for key in family if key in by_key]
            out.append(max(values) if values else -np.inf)
        return out

    current = list(starts)
    if len(current) > 2 * keep:
        mid_keep = max(2 * keep, (len(current) + 1) // 2)
        stage1_scores = _probe_scores(current, RACE_PROBE_ITERATIONS)
        stage1_idx = _race_keep_indices(
            current,
            stage1_scores,
            mid_keep,
            quantum,
            reverse=reverse,
            cap=max(2 * mid_keep, len(current)),
            on_cap=None,
        )
        current = [current[i] for i in stage1_idx]
        if len(current) <= keep:
            return current
    final_scores = _probe_scores(current, 3 * RACE_PROBE_ITERATIONS)
    final_idx = _race_keep_indices(
        current, final_scores, keep, quantum, reverse=reverse, cap=cap, on_cap=on_cap
    )
    return [current[i] for i in final_idx]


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


# Total RAM budget for retaining full FixedKSolution objects of near-tie non-selected bank endpoints (AUDIT-04:189).
_FULL_SOLUTION_CACHE_BYTES = 64 << 20


def _compact_panel_key(key: bytes) -> bytes:
    """32-byte BLAKE2b digest for long panel keys, avoiding retaining 24 KB bytes per cached endpoint."""
    return blake2b(key, digest_size=32).digest() if len(key) > 32 else key


def _solution_bytes(solution: object) -> int:
    """Approximate array + key byte footprint of a fitted endpoint."""
    total = 0
    for attr in ("haplotypes", "assignments", "per_sample_cost", "unknown_slots", "tie_offsets", "tie_states"):
        arr = getattr(solution, attr, None)
        if isinstance(arr, np.ndarray):
            total += int(arr.nbytes)
    rle = getattr(solution, "bin_assignments", None)
    if rle is not None:
        for attr in ("seg_offsets", "seg_bstart", "seg_bstop", "seg_a", "seg_b", "tie_offsets", "tie_states"):
            arr = getattr(rle, attr, None)
            if isinstance(arr, np.ndarray):
                total += int(arr.nbytes)
    raw_key = getattr(solution, "key", None)
    if isinstance(raw_key, bytes):
        total += len(raw_key)
    return total


@dataclass(frozen=True, slots=True)
class _TrimmedSolution:
    """Scored endpoint with per-sample arrays released once scored (AUDIT-04:189).

    Binary 0/1 panels keep bit-packed bytes (8x smaller than ``int8`` keys, 64x smaller than ``int64``
    arrays) and reconstruct ``key`` / ``haplotypes`` lazily. Endpoints strictly below the winning
    ``WIDE_CLASS_QUANTA`` tie band drop the packed panel too, since ``nested_tie_set`` cannot select them.
    """

    k: int
    sites: int
    nll: float
    _raw_key: bytes | None
    _packed: bytes | None = None
    _hap: np.ndarray | None = None

    @property
    def key(self) -> bytes:
        if self._raw_key is not None:
            return self._raw_key
        if self._packed is not None:
            n_bits = self.k * self.sites
            if n_bits == 0:
                return b""
            return np.unpackbits(np.frombuffer(self._packed, dtype=np.uint8), count=n_bits).view(np.int8).tobytes()
        return b""

    @property
    def haplotypes(self) -> np.ndarray:
        if self._hap is not None:
            arr = self._hap.astype(np.int64, copy=True)
            arr.flags.writeable = False
            return arr
        if self._packed is not None:
            n_bits = self.k * self.sites
            arr = (
                np.unpackbits(np.frombuffer(self._packed, dtype=np.uint8), count=n_bits)
                .reshape(self.k, self.sites)
                .astype(np.int64)
            )
            arr.flags.writeable = False
            return arr
        if self._raw_key is not None and len(self._raw_key) == self.k * self.sites:
            arr = np.frombuffer(self._raw_key, dtype=np.int8).reshape(self.k, self.sites).astype(np.int64)
            arr.flags.writeable = False
            return arr
        return np.empty((self.k, self.sites), dtype=np.int64)


def _trim_solution(solution: object, *, drop_panel: bool = False) -> _TrimmedSolution:
    """Release per-sample arrays of ``solution`` once its marginal score has been cached."""
    if isinstance(solution, _TrimmedSolution):
        if drop_panel and (solution._raw_key is not None or solution._packed is not None or solution._hap is not None):
            return _TrimmedSolution(solution.k, solution.sites, solution.nll, None)
        return solution
    k = int(solution.k)  # type: ignore[attr-defined]
    hap = getattr(solution, "haplotypes", None)
    sites = int(hap.shape[1]) if (hap is not None and np.ndim(hap) == 2) else int(getattr(solution, "sites", 0))
    nll = float(solution.nll)  # type: ignore[attr-defined]
    if drop_panel:
        return _TrimmedSolution(k, sites, nll, None)
    raw_key: bytes = solution.key  # type: ignore[attr-defined]
    if hap is not None:
        hap_arr = np.asarray(hap)
        if (
            hap_arr.shape == (k, sites)
            and k * sites > 0
            and len(raw_key) == k * sites
            and int(hap_arr.min()) >= 0
            and int(hap_arr.max()) <= 1
            and hap_arr.astype(np.int8, copy=False).tobytes() == raw_key
        ):
            packed = np.packbits(hap_arr.ravel().astype(np.uint8, copy=False)).tobytes()
            return _TrimmedSolution(k, sites, nll, None, _packed=packed)
        if hap_arr.size > 0 and int(hap_arr.min()) >= -128 and int(hap_arr.max()) <= 127:
            return _TrimmedSolution(k, sites, nll, raw_key, _hap=np.ascontiguousarray(hap_arr, dtype=np.int8))
        return _TrimmedSolution(k, sites, nll, raw_key, _hap=np.ascontiguousarray(hap_arr))
    return _TrimmedSolution(k, sites, nll, raw_key)


@dataclass(frozen=True, slots=True)
class _ScoredEntry:
    """Cached marginal log-score paired with a (possibly trimmed) endpoint."""

    log_score: float
    solution: object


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
    """Every scored bank entry tied with the best under nested leader-anchored tie classes (``levels`` as
    (value, quantum, motion) triples), after the stated prior fewer founders (D04-23). A set: the result
    does not depend on the order of ``entries`` (returned in (K, canonical key) order). When ``cap`` binds,
    retains the best-scoring entries by actual level values before deterministic key tie-break."""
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
        candidates = [candidates[index] for index in members]
        if len(candidates) == 1:
            break
    fewest = min(entry.solution.k for entry in candidates)
    if counter is not None:
        counter.note(kind, inside_tie=inside, wide=wide, boundary=boundary)
    result = [entry for entry in candidates if entry.solution.k == fewest]
    if cap is not None and cap > 0 and len(result) > cap:
        # Score-ordered retention within the capped tie class instead of arbitrary lexicographic prefix cliff (D04-23).
        scored_result = sorted(
            result,
            key=lambda entry: (
                tuple(value(entry) for value, _q, _m in levels),
                conv_key(entry.solution.key, reverse=reverse),
            ),
        )[:cap]
        result = sorted(scored_result, key=lambda entry: (entry.solution.k, entry.solution.key))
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
    ll_cache: dict[bytes, float] | None = None,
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
    overflow_flags: dict[str, bool] = {}
    sources, bank, _missing, overflow = complete_proposals(
        original_latent,
        proposal_panels,
        bank_config.completion_variant_cap,
        reverse=reverse,
        overflow_flags=overflow_flags,
    )
    complete_rows_capped = bool(overflow_flags.get("rows", False))
    complete_alt_capped = bool(overflow_flags["completion"]) if "completion" in overflow_flags else (overflow > 0)
    sources, sources_capped = _cap_bank_sources(sources, BANK_MAX_SOURCES, reverse=reverse)
    if sources_capped and ties is not None:
        ties.note("ls.bank.source.overflow", inside_tie=True)
    if ties is not None:
        ties.note("ls.bank.completion.overflow", inside_tie=complete_alt_capped)
        if complete_rows_capped:
            ties.note("ls.bank.rows.overflow", inside_tie=True)
    k_src = max((len(panel) for panel in sources), default=0)
    k_peak = search_peak_founders(k_src)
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
    scored: dict[bytes, _ScoredEntry | _Deferred] = {}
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
    state = dict(budget_bound=bool(sources_capped or overflow > 0 or complete_rows_capped), selected=None)
    # Cache only scalar float log_score keyed by compact 32-byte digest (never full PanelScore/FixedKSolution).
    marginal: dict[bytes, float] = {}
    bank_ll_cache = ll_cache if (ll_cache is not None and scorer.prepared is prepared) else None
    ll_kw = {} if bank_ll_cache is None else {"ll_cache": bank_ll_cache}

    def _mark_budget_bound() -> None:
        state["budget_bound"] = True

    def ensure_scored(solutions):
        """Batch-score any unscored panels once in parallel through ``scorer``."""
        unscored = []
        seen_keys: set[bytes] = set()
        for solution in solutions:
            ck = _compact_panel_key(solution.key)
            if ck not in marginal and ck not in seen_keys:
                seen_keys.add(ck)
                unscored.append(solution)
        if unscored:
            for solution, value in zip(unscored, score_solutions(scorer, unscored, active, **ll_kw), strict=True):
                marginal[_compact_panel_key(solution.key)] = float(value.log_score)

    def panel_score(solution) -> float:
        """The panel's scalar marginal-likelihood log_score, computed once per panel key."""
        ck = _compact_panel_key(solution.key)
        value = marginal.get(ck)
        if value is None:
            value = marginal[ck] = float(score_solutions(scorer, [solution], active, **ll_kw)[0].log_score)
        return value

    def selection_score(entry) -> float:
        if isinstance(entry, _ScoredEntry):
            return entry.log_score
        return panel_score(entry.solution)

    def _trim_scored(protected_ck: set[bytes], *, allow_drop_panel: bool, on_trim=None) -> None:
        """Trim already-scored endpoints so peak retained FixedKSolution RAM stays bounded (AUDIT-04:189)."""
        if not scored:
            return
        best = max((entry.log_score for entry in scored.values() if isinstance(entry, _ScoredEntry)), default=-np.inf)
        cutoff = best - (WIDE_CLASS_QUANTA + 1.0) * float(quanta.nll) if math.isfinite(best) else -np.inf
        keep_full: list[tuple[float, float, int, bytes, bytes]] = []
        used_full = 0
        for ck, entry in list(scored.items()):
            if not isinstance(entry, _ScoredEntry):
                continue
            sol = entry.solution
            if isinstance(sol, _TrimmedSolution):
                if allow_drop_panel and ck not in protected_ck and entry.log_score < cutoff:
                    scored[ck] = _ScoredEntry(entry.log_score, _trim_solution(sol, drop_panel=True))
                continue
            if ck in protected_ck:
                used_full += _solution_bytes(sol)
                continue
            if allow_drop_panel and entry.log_score < cutoff:
                if on_trim is not None:
                    on_trim(ck, entry)
                scored[ck] = _ScoredEntry(entry.log_score, _trim_solution(sol, drop_panel=True))
            else:
                keep_full.append((-entry.log_score, float(sol.nll), int(sol.k), sol.key, ck))
        if keep_full:
            keep_full.sort(key=lambda item: item[:4])
            for _, _, _, _, ck in keep_full:
                entry = scored[ck]
                sz = _solution_bytes(entry.solution)
                if used_full + sz <= _FULL_SOLUTION_CACHE_BYTES:
                    used_full += sz
                else:
                    if on_trim is not None:
                        on_trim(ck, entry)
                    scored[ck] = _ScoredEntry(entry.log_score, _trim_solution(entry.solution, drop_panel=False))

    def select(round_label):
        """The best-scored tie set over everything admitted: the best class of -selection_score,
        inside it the best class of the NLL, then the prior fewer founders; retain every member."""
        if not scored:
            return ()
        deferred_items = [(ck, entry) for ck, entry in scored.items() if isinstance(entry, _Deferred)]
        if deferred_items:
            ensure_scored(entry.solution for _, entry in deferred_items)
            for ck, entry in deferred_items:
                scored[ck] = _ScoredEntry(marginal[ck], entry.solution)
        entries = list(scored.values())
        if collect:
            census(
                "ls.bank.marginal",
                f"{census_key}/bank/{round_label}",
                sorted(-entry.log_score for entry in entries)[:8],
                sink=census_sink,
            )
        chosen = nested_tie_set(
            entries,
            (
                (lambda entry: -entry.log_score, quanta.nll, motion),
                (lambda entry: entry.solution.nll, quanta.nll, motion),
            ),
            counter=ties,
            kind="ls.bank.marginal",
            reverse=reverse,
            on_cap=_mark_budget_bound,
        )
        _trim_scored({_compact_panel_key(entry.solution.key) for entry in chosen}, allow_drop_panel=True)
        return chosen

    def best_score(tied) -> float:
        return max(selection_score(entry) for entry in tied)

    def _run_novel(novel_pairs, k: int, require_score: bool):
        novel = []
        omissions: list[dict] = []
        for sig, panel in novel_pairs:
            fitted_starts.add(sig)
            novel.append(panel)
        if not require_score and len(novel) > race_min_starts(k):
            probe_budget = max(0, int(bank_config.score_backstop(k)))
            target = _race_target(k, len(novel))
            preliminary = len(novel) > 2 * target
            proxy_offset: dict[int, float] = {}

            def _ensure_scored_raced(solutions):
                nonlocal preliminary
                sol_list = list(solutions)
                unscored = []
                seen_keys: set[bytes] = set()
                for solution in sol_list:
                    ck = _compact_panel_key(solution.key)
                    if ck not in marginal and ck not in seen_keys:
                        seen_keys.add(ck)
                        unscored.append(solution)
                room_probe = max(0, probe_budget - len(marginal))
                if preliminary:
                    # Reserve half of the remaining exact marginal scores for the
                    # decisive round. No second score budget is introduced.
                    room_probe //= 2
                    preliminary = False
                if unscored:
                    if len(unscored) > room_probe:
                        state["budget_bound"] = True
                        if ties is not None:
                            ties.note("ls.bank.race_score.overflow", inside_tie=True)
                        if room_probe > 0:
                            classes = tie_classes(
                                [sol.nll for sol in unscored],
                                quanta.nll,
                                content=[sol.key for sol in unscored],
                                reverse=fixed_policy("selection.bank.race", quanta.nll, reverse=reverse).reverse,
                            )
                            unscored = [unscored[int(idx)] for idx in classes.order[:room_probe]]
                        else:
                            unscored = []
                    if unscored:
                        for solution, value in zip(
                            unscored, score_solutions(scorer, unscored, active, **ll_kw), strict=True
                        ):
                            marginal[_compact_panel_key(solution.key)] = float(value.log_score)
                # Estimate the NLL-to-marginal correction separately within
                # each founder count. A common offset would discard the K prior
                # and the K dependence of the panel code on unscored starts.
                offsets: dict[int, list[float]] = {}
                for sol in sol_list:
                    value = marginal.get(_compact_panel_key(sol.key))
                    if value is not None:
                        offsets.setdefault(sol.k, []).append(value + float(sol.nll))
                missing = {sol.k for sol in sol_list}.difference(offsets)
                if missing:
                    for entry in scored.values():
                        if isinstance(entry, _ScoredEntry) and entry.solution.k in missing:
                            offsets.setdefault(entry.solution.k, []).append(entry.log_score + float(entry.solution.nll))
                for count, values in offsets.items():
                    proxy_offset[count] = float(np.median(np.asarray(values, dtype=np.float64)))

            def _raced_selection_score(entry) -> float:
                sol = entry.solution
                cached = marginal.get(_compact_panel_key(sol.key))
                if cached is not None:
                    return cached
                # In an unseen count class preserve the known K prior. Every
                # published endpoint still receives its full marginal score.
                offset = proxy_offset.get(sol.k)
                if offset is None:
                    offset = -math.log(sol.k) - math.log(sol.k + 1)
                return -float(sol.nll) + offset

            def _on_race_cap() -> None:
                state["budget_bound"] = True
                if ties is not None:
                    ties.note("ls.bank.race.overflow", inside_tie=True)

            novel = _race(
                workspace,
                novel,
                _raced_selection_score,
                ensure_scored=_ensure_scored_raced,
                keep=target,
                quantum=quanta.nll,
                reverse=reverse,
                on_cap=_on_race_cap,
                omissions=omissions,
            )
        synchronized, refitted, families = fit_panels(
            workspace, novel, model.max_iterations, with_families=True, omissions=omissions
        )
        if omissions:
            state["budget_bound"] = True
        unique = deduplicate((*synchronized, *refitted), reverse=reverse)
        ck_of = {solution.key: _compact_panel_key(solution.key) for solution in unique}
        if len(novel) == 1:
            endpoint_keys[_panel_sig(novel[0])] = tuple(ck_of[solution.key] for solution in unique)
        room = max(0, bank_config.score_backstop(k) - len(scored))
        existing_raw = {solution.key for solution in unique if ck_of[solution.key] in scored}
        pending, bounded = _admit_endpoint_families(unique, families, existing_raw, room, quanta, reverse=reverse)
        state["budget_bound"] |= bounded
        if reverse:
            # Keep-first per key (a convention): the last admitted fit of a key replaces it.
            pending += [solution for solution in unique if ck_of[solution.key] in scored]
        if require_score:
            ensure_scored(pending)
            for solution in pending:
                ck = ck_of[solution.key]
                scored[ck] = _ScoredEntry(marginal[ck], solution)
        else:
            for solution in pending:
                scored[ck_of[solution.key]] = _Deferred(solution)
        if require_score:
            return tuple(
                _ScoredEntry(scored[ck_of[solution.key]].log_score, solution)  # type: ignore[union-attr]
                if isinstance(scored[ck_of[solution.key]].solution, _TrimmedSolution)
                else scored[ck_of[solution.key]]
                for solution in unique
                if ck_of[solution.key] in scored
            )
        return tuple(scored[ck_of[solution.key]] for solution in unique if ck_of[solution.key] in scored)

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
            present_entries = [scored[ck] for ck in keys if ck in scored]
            present_entries.sort(key=lambda entry: entry.solution.key)
            return tuple(present_entries)
        novel_pairs = [(sig, _unique_binary_rows(panel)) for sig, panel in chosen]
        return _run_novel(novel_pairs, k, require_score)

    def _fit_and_score_neighbours(selected_entries):
        def _filter_k_peak(panels):
            kept = [cand for cand in panels if len(cand) <= k_peak]
            if len(kept) < len(panels):
                state["budget_bound"] = True
            return kept

        if bank_packed_info is None:
            neighbours = []
            for entry in selected_entries:
                neighbours.extend(_filter_k_peak(_neighbours(entry.solution.haplotypes, bank)))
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
                    neighbours.extend(_filter_k_peak(_neighbours(item.solution.haplotypes, bank)))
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
                    if len(p) >= k_peak:
                        state["budget_bound"] = True
                        continue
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

    releases = {}
    trimmed_releases: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    def released(score):
        """(released calls, latent rows) of a scored endpoint (raw-discovery rule)."""
        if score is None:
            return None
        solution = score.solution
        if isinstance(solution, _TrimmedSolution):
            return trimmed_releases[_compact_panel_key(solution.key)]
        rle = getattr(solution, "bin_assignments", None)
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

    # Each source separately first: fair source-only refits that protect every input basin. The
    # candidate starts are every source's best-scored tie set (a set of panels: neither the source
    # order nor a key order decides; the path objective chooses among them, rounds.py).
    starts_by_key: dict[bytes, _ScoredEntry | _Deferred] = {}
    starts_overflow = False
    rev_conv = reverse_conventions(reverse)
    remaining_src: dict[bytes, int] = {}
    remaining_sigs: dict[tuple[int, ...], int] = {}
    for panel in sources:
        if len(panel):
            pck = _compact_panel_key(panel_key(panel))
            remaining_src[pck] = remaining_src.get(pck, 0) + 1
            psig = _panel_sig(panel)
            remaining_sigs[psig] = remaining_sigs.get(psig, 0) + 1
    seen_dup_sigs: set[tuple[int, ...]] = set()
    needed_endpoints: set[bytes] = set()

    def _save_trimmed_release(ck: bytes, entry: _ScoredEntry) -> None:
        if ck not in trimmed_releases and (remaining_src.get(ck, 0) > 0 or ck in needed_endpoints):
            trimmed_releases[ck] = released(entry)

    for index, panel in enumerate(sources):
        values = fit_and_score([panel], require_score=True)
        if not values and len(panel):
            ck = _compact_panel_key(panel_key(panel))
            values = (scored[ck],) if ck in scored else ()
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
                skey = score.solution.key
                if not isinstance(score.solution, _TrimmedSolution) or skey not in starts_by_key:
                    starts_by_key[skey] = score
            if len(starts_by_key) > BANK_TIE_SET_CAP:
                starts_overflow = True
                kept_sk = sorted(starts_by_key)
                kept_sk = kept_sk[-BANK_TIE_SET_CAP:] if rev_conv else kept_sk[:BANK_TIE_SET_CAP]
                starts_by_key = {k_s: starts_by_key[k_s] for k_s in kept_sk}
        if len(panel):
            pck = _compact_panel_key(panel_key(panel))
            rem = remaining_src.get(pck, 0) - 1
            if rem > 0:
                remaining_src[pck] = rem
            else:
                remaining_src.pop(pck, None)
            psig = _panel_sig(panel)
            rem_sig = remaining_sigs.get(psig, 0) - 1
            if rem_sig > 0:
                remaining_sigs[psig] = rem_sig
                seen_dup_sigs.add(psig)
            else:
                remaining_sigs.pop(psig, None)
                seen_dup_sigs.discard(psig)
        needed_endpoints = (
            {ek for sig in seen_dup_sigs for ek in endpoint_keys.get(sig, ())}
            if seen_dup_sigs
            else set()
        )
        _trim_scored(
            {_compact_panel_key(k_s) for k_s in starts_by_key},
            allow_drop_panel=False,
            on_trim=_save_trimmed_release,
        )
    if starts_overflow:
        state["budget_bound"] = True
        if ties is not None:
            ties.note("ls.bank.start.overflow", inside_tie=True)
    start_keys = sorted(starts_by_key)
    released_starts = tuple(released(starts_by_key[key]) for key in start_keys)
    n_starts = len(released_starts)
    starts_by_key.clear()
    releases.clear()
    trimmed_releases.clear()
    n_active = int(active.sum())
    n_sites = int(likelihood.shape[1])
    sample_ceiling = 2 * n_active
    k_ceiling = min(sample_ceiling, 1 << n_sites) if n_sites < sample_ceiling.bit_length() else sample_ceiling
    bank_fit_cap = min(k_peak, k_ceiling)
    if len(bank) <= bank_fit_cap:
        fit_and_score([bank])
    else:
        state["budget_bound"] = True
        if ties is not None:
            ties.note("ls.bank.joint_fit.overflow", inside_tie=True)
        # Fit a deterministically capped bank_fit_cap-row joint panel rather than skipping the joint fit (D04-24).
        if bank_fit_cap > 0:
            joint_panel, _ = _cap_bank_rows(
                [sources[0]] if sources else [],
                [bank],
                bank_fit_cap,
                n_sites,
                reverse=reverse,
            )
            if len(joint_panel):
                fit_and_score([joint_panel])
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
    summary = BankSummary(
        bank_rows=len(bank),
        fitted_starts=len(fitted_starts),
        scored=len(scored),
        selected_k=selected[0].solution.k,
        rounds=rounds,
        budget_bound=bool(state["budget_bound"]),
        selected_tied=len(selected),
        starts=n_starts,
    )
    return (tuple(entry.solution for entry in selected), released_starts, summary)


_BANK_CACHE_MAX_ENTRIES = 16
_BANK_CACHE_MAX_BYTES = 8 << 20
_BANK_CACHE_LOCK = threading.Lock()
_BANK_SEARCH_CACHE: OrderedDict[bytes, tuple[int, tuple, tuple, BankSummary, tuple, dict[bytes, float]]] = OrderedDict()
_BANK_SEARCH_CACHE_BYTES = 0


def _clear_bank_cache() -> None:
    """Clear the bounded pure-function bank-search cache (internal helper for cold benchmarks/tests)."""
    global _BANK_SEARCH_CACHE_BYTES
    with _BANK_CACHE_LOCK:
        _BANK_SEARCH_CACHE.clear()
        _BANK_SEARCH_CACHE_BYTES = 0


def _bank_cache_key(
    likelihoods,
    observed,
    original_latent,
    proposal_panels,
    discovery_config: DiscoveryParameters,
    bank_config,
    *,
    reverse: bool,
    bin_reset: float,
    intervals,
    cohort,
    unknown_mass: float,
    redraw_rate: float,
) -> bytes:
    """Exact 32-byte BLAKE2b digest of all pure inputs to ``_bank_search``."""
    h = blake2b(digest_size=32, person=b"bank_v1")
    for arr in (likelihoods, observed, original_latent):
        a = np.ascontiguousarray(arr)
        h.update(f"|{a.shape}|{a.dtype.str}|".encode())
        h.update(memoryview(a).cast("B"))
    h.update(f"|nprop={len(proposal_panels)}|".encode())
    for p in proposal_panels:
        a = np.ascontiguousarray(p)
        h.update(f"|{a.shape}|{a.dtype.str}|".encode())
        h.update(memoryview(a).cast("B"))
    if intervals is not None:
        iv = np.ascontiguousarray(intervals, dtype=np.float64)
        h.update(f"|iv:{iv.shape}|".encode())
        h.update(memoryview(iv).cast("B"))
    else:
        h.update(b"|iv:None|")
    if cohort is not None:
        co = np.ascontiguousarray(cohort, dtype=np.float64)
        h.update(f"|co:{co.shape}|".encode())
        h.update(memoryview(co).cast("B"))
    else:
        h.update(b"|co:None|")
    h.update(
        json_digest(
            {
                "discovery": discovery_config,
                "bank": bank_config,
                "reverse": bool(reverse),
                "bin_reset": float(bin_reset),
                "unknown_mass": float(unknown_mass),
                "redraw_rate": float(redraw_rate),
            }
        ).encode()
    )
    return h.digest()


def _bank_cache_put(key: bytes, entry: tuple[tuple, tuple, BankSummary, tuple, dict[bytes, float]]) -> None:
    global _BANK_SEARCH_CACHE_BYTES
    sel_haps, rel_starts, summary, tie_entries, ll_items = entry
    nbytes = (
        sum(int(arr.nbytes) for arr in sel_haps)
        + sum(int(c.nbytes) + int(lat.nbytes) for c, lat in rel_starts)
        + len(ll_items) * 64
        + 1024
    )
    if nbytes > _BANK_CACHE_MAX_BYTES:
        return
    with _BANK_CACHE_LOCK:
        old = _BANK_SEARCH_CACHE.pop(key, None)
        if old is not None:
            _BANK_SEARCH_CACHE_BYTES -= old[0]
        while _BANK_SEARCH_CACHE and (
            len(_BANK_SEARCH_CACHE) >= _BANK_CACHE_MAX_ENTRIES
            or _BANK_SEARCH_CACHE_BYTES + nbytes > _BANK_CACHE_MAX_BYTES
        ):
            _, evicted = _BANK_SEARCH_CACHE.popitem(last=False)
            _BANK_SEARCH_CACHE_BYTES -= evicted[0]
        _BANK_SEARCH_CACHE[key] = (nbytes, sel_haps, rel_starts, summary, tie_entries, ll_items)
        _BANK_SEARCH_CACHE_BYTES += nbytes


_DEFAULT_BANK_SEARCH = _bank_search
_DEFAULT_FIT_PANELS = fit_panels
_DEFAULT_SCORE_SOLUTIONS = score_solutions
_DEFAULT_PREPARE_WORKSPACE = prepare_workspace
_DEFAULT_RELEASE_ALLELES = release_alleles
_DEFAULT_COMPLETE_PROPOSALS = complete_proposals
_DEFAULT_SCORE_WORKSPACE = ScoreWorkspace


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
    ll_cache: dict[bytes, float] | None = None,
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
    proposal_panels = [
        arr
        for panel in proposal_panels
        if (arr := np.asarray(panel)).ndim == 2 and arr.shape[0] > 0 and bool((arr >= 0).any())
    ]
    summary = None
    bank_capped = False
    rows_capped_any = False
    alternatives = [np.asarray(panel, dtype=np.int64) for panel in alternatives if len(panel)]
    if len(alternatives) > BANK_TIE_SET_CAP:
        bank_capped = True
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
    if proposal_panels:
        all_proposals = [*proposal_panels, *alternatives]
        collect = census_key is not None and census_enabled(sink=census_sink)
        obs_arr = np.asarray(observed, dtype=np.bool_)
        active_arr = obs_arr.any(axis=1)
        can_reuse_prepared = (
            prepared is not None
            and bool(np.all(active_arr))
            and bool(np.any(active_arr))
            and intervals is not None
            and math.isclose(float(redraw_rate), float(COPYING_RATE), rel_tol=0.0, abs_tol=0.0)
        )
        can_cache = (
            not collect
            and map_work is None
            and _bank_search is _DEFAULT_BANK_SEARCH
            and fit_panels is _DEFAULT_FIT_PANELS
            and score_solutions is _DEFAULT_SCORE_SOLUTIONS
            and prepare_workspace is _DEFAULT_PREPARE_WORKSPACE
            and release_alleles is _DEFAULT_RELEASE_ALLELES
            and complete_proposals is _DEFAULT_COMPLETE_PROPOSALS
            and (ScoreWorkspace is _DEFAULT_SCORE_WORKSPACE or can_reuse_prepared)
        )
        cache_hit = None
        ckey = None
        if can_cache:
            ckey = _bank_cache_key(
                likelihoods,
                obs_arr,
                original_latent,
                all_proposals,
                discovery_config,
                bank_config,
                reverse=reverse,
                bin_reset=bin_reset,
                intervals=intervals,
                cohort=cohort,
                unknown_mass=unknown_mass,
                redraw_rate=redraw_rate,
            )
            with _BANK_CACHE_LOCK:
                cached = _BANK_SEARCH_CACHE.get(ckey)
                if cached is not None:
                    _BANK_SEARCH_CACHE.move_to_end(ckey)
                    cache_hit = cached
        if cache_hit is not None:
            _, selected_haps, released_starts, summary, tie_entries, ll_items = cache_hit
            if ties is not None:
                for kind, dec, ins, wide, bnd in tie_entries:
                    ties.add_counts(kind, dec, ins, wide, bnd)
            if ll_cache is not None and can_reuse_prepared and ll_items:
                for lk, lv in ll_items.items():
                    ll_cache.setdefault(lk, lv)
        else:
            local_ties = TieCounter() if can_cache else ties
            local_ll: dict[bytes, float] | None = (
                dict(ll_cache) if (can_cache and ll_cache is not None and can_reuse_prepared) else ll_cache
            )
            before_ll_keys = set(local_ll) if (can_cache and local_ll is not None) else set()
            selected, released_starts, summary = _bank_search(
                likelihoods,
                observed,
                original_latent,
                all_proposals,
                discovery_config,
                bank_config,
                local_ties,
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
                ll_cache=local_ll,
            )
            selected_haps = tuple(np.ascontiguousarray(solution.haplotypes, dtype=np.int64) for solution in selected)
            if can_cache and ckey is not None:
                tie_entries = ()
                if local_ties is not None:
                    tie_entries = tuple(
                        (e.kind, e.decisions, e.inside_tie, e.wide, e.boundary) for e in local_ties.record().entries
                    )
                    if ties is not None and local_ties is not ties:
                        for kind, dec, ins, wide, bnd in tie_entries:
                            ties.add_counts(kind, dec, ins, wide, bnd)
                new_ll_items: dict[bytes, float] = {}
                if local_ll is not None:
                    for lk, lv in local_ll.items():
                        if lk not in before_ll_keys:
                            new_ll_items[lk] = lv
                            if ll_cache is not None:
                                ll_cache[lk] = lv
                _bank_cache_put(ckey, (selected_haps, released_starts, summary, tie_entries, new_ll_items))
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
            [*starts, *selected_haps],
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
