"""Polynomial residual edge-clique covers on packed adjacency rows.

Owns: the edge-clique cover of a residual compatibility graph, lifting of groups to original records and the
per-component size-class screening.
Must not: choose groups by record order, read storage, the environment or a clock, or log.
Method: docs/methods/discovery.md, unit di18.
Identity: cliques are seeded in hard-call content order; size classes are taken largest first while within the
component's cap, a class straddling the cap is admitted whole through twice the cap, a larger straddling class is
omitted whole, and later classes are ranked truncations.

Every edge seeds a maximal greedy clique in hard-call content order. Deduplication
and per-component size-class budgets follow construction, after lifting when needed.
This covers every compatible pair before budgeting, not every larger clique.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.ties import rev

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

__all__ = ["edge_clique_cover", "screened_components", "lift_groups"]

# Supported lazy overloads for the declared kernel routes.


@kernel(overloads="u64", cache=True, inline="always", nogil=True)
def _count(word):
    word = word - ((word >> np.uint64(1)) & np.uint64(0x5555555555555555))
    word = (word & np.uint64(0x3333333333333333)) + ((word >> np.uint64(2)) & np.uint64(0x3333333333333333))
    word = (word + (word >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((word * np.uint64(0x0101010101010101)) >> np.uint64(56))


@kernel(overloads="u64", cache=True, inline="always", nogil=True)
def _low_index(word):
    # Binary search for the trailing set bit (word is nonzero).
    offset = 0
    if (word & np.uint64(0xFFFFFFFF)) == 0:
        offset += 32
        word >>= np.uint64(32)
    if (word & np.uint64(0xFFFF)) == 0:
        offset += 16
        word >>= np.uint64(16)
    if (word & np.uint64(0xFF)) == 0:
        offset += 8
        word >>= np.uint64(8)
    if (word & np.uint64(0xF)) == 0:
        offset += 4
        word >>= np.uint64(4)
    if (word & np.uint64(3)) == 0:
        offset += 2
        word >>= np.uint64(2)
    if (word & np.uint64(1)) == 0:
        offset += 1
    return offset


@kernel(overloads="u64[2], i64", cache=True, nogil=True)
def _edge_cover(adjacent, edges):
    """One packed maximal clique per edge; vertices already in content order.

    E seeds, at most A additions each, ceil(A/64) words per intersection.
    Every edge retains its greedy extension, including already covered edges.
    Equal closed common neighbourhoods share their deterministic extension;
    diagnostics count the intersections attributable to every edge.
    """
    n, words = adjacent.shape
    cap = 64 if 4 * n < 64 else 4 * n
    if edges < cap:
        cap = edges
    if cap < 1:
        cap = 1
    output = np.zeros((cap, words), dtype=np.uint64)
    # The closed common neighbourhood determines the extension, independently
    # of which of its universal vertices supplied the seed edge. Cache that
    # exact bitset, rather than repeating a large clique for every seed pair.
    keys = np.empty((cap, words), dtype=np.uint64)
    key_digests = np.empty(cap, dtype=np.uint64)
    table_size = 1
    while table_size <= 2 * cap:
        table_size *= 2
    slots = np.full(table_size, -1, dtype=np.int64)
    key_work = np.empty(cap, dtype=np.int64)
    candidates = np.empty(words, dtype=np.uint64)
    common = np.empty(words, dtype=np.uint64)
    emitted, work = 0, 0
    for first in range(n):
        for second in range(first + 1, n):
            if not (adjacent[first, second // 64] & (np.uint64(1) << np.uint64(second % 64))):
                continue
            for word in range(words):
                common[word] = adjacent[first, word] & adjacent[second, word]
            common[first // 64] |= np.uint64(1) << np.uint64(first % 64)
            common[second // 64] |= np.uint64(1) << np.uint64(second % 64)
            digest = np.uint64(0x9E3779B97F4A7C15)
            for word in range(words):
                digest = _mix_word(digest ^ common[word])
            mask = np.uint64(table_size - 1)
            slot = np.int64(digest & mask)
            duplicate = False
            while slots[slot] >= 0:
                existing = slots[slot]
                if key_digests[existing] == digest:
                    equal = True
                    for word in range(words):
                        if common[word] != keys[existing, word]:
                            equal = False
                            break
                    if equal:
                        duplicate = True
                        work += key_work[existing]
                        break
                slot = (slot + 1) & (table_size - 1)
            if duplicate:
                continue
            if emitted == cap:
                new_cap = cap * 2
                if new_cap > edges:
                    new_cap = edges
                new_output = np.zeros((new_cap, words), dtype=np.uint64)
                new_keys = np.empty((new_cap, words), dtype=np.uint64)
                new_digests = np.empty(new_cap, dtype=np.uint64)
                new_work = np.empty(new_cap, dtype=np.int64)
                for idx in range(emitted):
                    new_digests[idx] = key_digests[idx]
                    new_work[idx] = key_work[idx]
                    for word in range(words):
                        new_output[idx, word] = output[idx, word]
                        new_keys[idx, word] = keys[idx, word]
                output = new_output
                keys = new_keys
                key_digests = new_digests
                key_work = new_work
                cap = new_cap
                new_ts = table_size
                while new_ts <= 2 * cap:
                    new_ts *= 2
                if new_ts != table_size:
                    table_size = new_ts
                    slots = np.full(table_size, -1, dtype=np.int64)
                    mask = np.uint64(table_size - 1)
                    for idx in range(emitted):
                        sl = np.int64(key_digests[idx] & mask)
                        while slots[sl] >= 0:
                            sl = (sl + 1) & (table_size - 1)
                        slots[sl] = idx
                slot = np.int64(digest & mask)
                while slots[slot] >= 0:
                    slot = (slot + 1) & (table_size - 1)
            slots[slot] = emitted
            key_digests[emitted] = digest
            row = output[emitted]
            row[first // 64] |= np.uint64(1) << np.uint64(first % 64)
            row[second // 64] |= np.uint64(1) << np.uint64(second % 64)
            for word in range(words):
                keys[emitted, word] = common[word]
                candidates[word] = adjacent[first, word] & adjacent[second, word]
            calls = words
            for word in range(words):
                while candidates[word]:
                    vertex = 64 * word + _low_index(candidates[word])
                    row[word] |= np.uint64(1) << np.uint64(vertex % 64)
                    for other in range(word, words):
                        candidates[other] &= adjacent[vertex, other]
                    calls += words
            key_work[emitted] = calls
            work += calls
            emitted += 1
    return output[:emitted], work


def edge_clique_cover(
    vertices: Iterable[int],
    adjacent: Mapping[int, Collection[int]],
    content_keys: Sequence[bytes],
    *,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
) -> tuple[tuple[int, ...], np.ndarray, int]:
    """Packed groups and their local-to-record axis; no component admission cap.

    Keys are hard-call rows, never record IDs. Equal nonisolated descriptors are
    true twins and all enter the same maximal extensions, so their relative order
    cannot change membership. Isolated vertices do not seed alternatives.
    """
    vertices = tuple(sorted(vertices, key=content_keys.__getitem__, reverse=rev("d13", reverse=reverse, keep=keep)))
    n = len(vertices)
    if n < 2:
        return vertices, np.zeros((0, (n + 63) // 64), dtype=np.uint64), 0
    packed, edges = _packed_graph(vertices, adjacent)
    if edges == 0:
        return vertices, np.zeros((0, packed.shape[1]), dtype=np.uint64), 0
    if edges == n * (n - 1) // 2:
        # Avoid E identical maximal extensions in the common complete component.
        row = np.zeros((1, packed.shape[1]), dtype=np.uint64)
        for vertex in range(n):
            row[0, vertex // 64] |= np.uint64(1) << np.uint64(vertex % 64)
        return vertices, row, n
    rows, work = _edge_cover(packed, edges)
    if len(rows) > 1:
        table_size = 1 << (2 * len(rows) - 1).bit_length()
        unique, _, _ = _unique_lifted(rows, n, table_size)
        rows = rows[:unique]
    return vertices, rows, int(work)


@kernel(overloads="u64[2], u64[2]", cache=True, nogil=True)
def _lift_cover(groups, memberships):
    output = np.zeros((len(groups), memberships.shape[1]), dtype=np.uint64)
    for group in range(len(groups)):
        for word in range(groups.shape[1]):
            remaining = groups[group, word]
            while remaining:
                vertex = word * 64 + _low_index(remaining)
                remaining &= remaining - np.uint64(1)
                for target in range(output.shape[1]):
                    output[group, target] |= memberships[vertex, target]
    return output


@kernel(overloads="u64[2]*3", cache=True, nogil=True)
def _lift_cover_compat(groups, memberships, compat):
    """Diameter-respecting lift: (OR_{v in G} memberships[v]) & (AND_{v in G} compat[v]) (D04-03)."""
    n_groups = len(groups)
    n_words = memberships.shape[1]
    output = np.zeros((n_groups, n_words), dtype=np.uint64)
    all_ones = ~np.uint64(0)
    inter = np.empty(n_words, dtype=np.uint64)
    for group in range(n_groups):
        for target in range(n_words):
            inter[target] = all_ones
        has_member = False
        for word in range(groups.shape[1]):
            remaining = groups[group, word]
            while remaining:
                vertex = word * 64 + _low_index(remaining)
                remaining &= remaining - np.uint64(1)
                has_member = True
                for target in range(n_words):
                    output[group, target] |= memberships[vertex, target]
                    inter[target] &= compat[vertex, target]
        if has_member:
            for target in range(n_words):
                output[group, target] &= inter[target]
    return output


def _packed_graph(vertices, adjacent):
    slots = {vertex: index for index, vertex in enumerate(vertices)}
    n = len(vertices)
    words = (n + 63) // 64
    packed = np.zeros((n, words), dtype=np.uint64)
    # Python integers accumulate a whole row; NumPy scalar operations per edge
    # dominate small dense components despite their tiny actual clique output.
    mask = (1 << 64) - 1
    edges = 0
    for index, vertex in enumerate(vertices):
        row = 0
        for other in adjacent[vertex]:
            local = slots.get(other)
            if local is not None and local != index:
                row |= 1 << local
        if row:
            edges += (row >> (index + 1)).bit_count()
            for word in range(words):
                packed[index, word] = row & mask
                row >>= 64
    return packed, edges


@kernel(overloads="u64", cache=True, inline="always", nogil=True)
def _mix_word(value):
    value ^= value >> np.uint64(30)
    value *= np.uint64(0xBF58476D1CE4E5B9)
    value ^= value >> np.uint64(27)
    value *= np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


@kernel(overloads="u64[2], i64, i64", cache=True, nogil=True)
def _unique_lifted(rows, records, table_size):
    """Compact exact identities in place and count original-record size classes.

    Hash collisions compare every packed word. Destinations never exceed source
    positions, so compaction cannot overwrite an unread row. No Python groups.
    """
    slots = np.full(table_size, -1, dtype=np.int64)
    sizes = np.empty(len(rows), dtype=np.int64)
    histogram = np.zeros(records + 1, dtype=np.int64)
    unique = 0
    for source in range(len(rows)):
        digest = np.uint64(0x9E3779B97F4A7C15)
        for word in range(rows.shape[1]):
            digest = _mix_word(digest ^ rows[source, word])
        slot = np.int64(digest & np.uint64(table_size - 1))
        duplicate = False
        while slots[slot] >= 0:
            existing = slots[slot]
            equal = True
            for word in range(rows.shape[1]):
                if rows[source, word] != rows[existing, word]:
                    equal = False
                    break
            if equal:
                duplicate = True
                break
            slot = (slot + 1) & (table_size - 1)
        if duplicate:
            continue
        size = 0
        for word in range(rows.shape[1]):
            value = rows[source, word]
            rows[unique, word] = value
            size += _count(value)
        slots[slot] = unique
        sizes[unique] = size
        histogram[size] += 1
        unique += 1
    return unique, sizes, histogram


def _admitted_sizes(counts, cap, omissions):
    """Apply the whole-class policy to exact unique-group counts."""
    sizes = sorted(counts, reverse=True)
    accepted, before, capped = set(), 0, False
    for index, size in enumerate(sizes):
        after = before + counts[size]
        if after <= cap:
            accepted.add(size)
            before = after
            continue
        tie_omitted = (before < cap or before == 0) and after > 2 * cap
        if before < cap and after <= 2 * cap:
            accepted.add(size)
        if omissions is not None:
            if tie_omitted:
                omissions.append(
                    dict(
                        cause="residual_group_tie_class_at_budget",
                        kind="tie_class_at_budget",
                        count=counts[size],
                        scope="residual component alternative size classes",
                        count_kind="exact",
                    )
                )
            tail = sum(counts[q] for q in sizes[index + 1 :]) + (
                counts[size] if before >= cap and not tie_omitted else 0
            )
            if tail:
                omissions.append(
                    dict(
                        cause="residual_group_ranked_truncation",
                        kind="ranked_truncation",
                        count=tail,
                        scope="residual component alternative size classes",
                        count_kind="exact",
                    )
                )
        capped = tie_omitted
        break
    return accepted, capped


def _decode_members(row):
    members = []
    for word, value in enumerate(row):
        value = int(value)
        while value:
            bit = value & -value
            members.append(64 * word + bit.bit_length() - 1)
            value ^= bit
    return tuple(members)


@kernel(overloads="i64[1]*2, u64[2]*2, b", cache=True, nogil=True)
def _lift_groups_packed(g_offsets, g_idx, memberships, compat, has_compat):
    n_groups = len(g_offsets) - 1
    n_words = memberships.shape[1]
    lifted = np.zeros((n_groups, n_words), dtype=np.uint64)
    counts = np.zeros(n_groups, dtype=np.int64)
    all_ones = ~np.uint64(0)
    inter = np.empty(n_words, dtype=np.uint64)
    total = 0
    for g in range(n_groups):
        lo = g_offsets[g]
        hi = g_offsets[g + 1]
        if lo >= hi:
            continue
        if has_compat:
            for w in range(n_words):
                inter[w] = all_ones
            for p in range(lo, hi):
                v = g_idx[p]
                for w in range(n_words):
                    lifted[g, w] |= memberships[v, w]
                    inter[w] &= compat[v, w]
            cnt = 0
            for w in range(n_words):
                val = lifted[g, w] & inter[w]
                lifted[g, w] = val
                cnt += _count(val)
        else:
            for p in range(lo, hi):
                v = g_idx[p]
                for w in range(n_words):
                    lifted[g, w] |= memberships[v, w]
            cnt = 0
            for w in range(n_words):
                cnt += _count(lifted[g, w])
        if cnt >= 2:
            counts[g] = cnt
            total += cnt
    out_offsets = np.zeros(n_groups + 1, dtype=np.int64)
    for g in range(n_groups):
        out_offsets[g + 1] = out_offsets[g] + counts[g]
    out_members = np.empty(total, dtype=np.int64)
    pos = 0
    for g in range(n_groups):
        if counts[g] == 0:
            continue
        for w in range(n_words):
            val = lifted[g, w]
            while val:
                out_members[pos] = 64 * w + _low_index(val)
                val &= val - np.uint64(1)
                pos += 1
    return out_offsets, out_members


def lift_groups(
    groups: Iterable[Sequence[int]],
    memberships: np.ndarray,
    compat: np.ndarray | None = None,
) -> list[tuple[int, ...]]:
    """Small hierarchy/core families, outside the alternative-group budget."""
    group_list = [list(g) for g in groups if len(g)]
    if not group_list:
        return []
    m_arr = np.ascontiguousarray(memberships, dtype=np.uint64)
    c_arr = m_arr if compat is None else np.ascontiguousarray(compat, dtype=np.uint64)
    offsets = np.empty(len(group_list) + 1, dtype=np.int64)
    offsets[0] = 0
    flat_len = 0
    for i, grp in enumerate(group_list):
        flat_len += len(grp)
        offsets[i + 1] = flat_len
    g_idx = np.empty(flat_len, dtype=np.int64)
    pos = 0
    for grp in group_list:
        ln = len(grp)
        g_idx[pos : pos + ln] = grp
        pos += ln
    out_offsets, out_members = _lift_groups_packed(offsets, g_idx, m_arr, c_arr, compat is not None)
    members_list = out_members.tolist()
    lifted = set()
    for g in range(len(group_list)):
        lo = int(out_offsets[g])
        hi = int(out_offsets[g + 1])
        if hi - lo >= 2:
            lifted.add(tuple(members_list[lo:hi]))
    return sorted(lifted)


def screened_components(
    components: Iterable[Sequence[int]],
    adjacent: Mapping[int, Collection[int]],
    content_keys: Sequence[bytes],
    cap: int,
    memberships: np.ndarray | None = None,
    records: int | None = None,
    omissions: list[dict] | None = None,
    *,
    compat: np.ndarray | None = None,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
) -> tuple[list[tuple[int, ...]], bool, int, int]:
    """Cover, lift and screen whole size classes independently per component.

    Only admitted groups are decoded to Python tuples. Lifted packed storage is
    polynomial in edge count and original record count, independent of the number
    of maximal cliques. A crowded component cannot evict another component's
    alternatives. Hierarchy/core groups are handled outside these budgets.
    """
    prepared, work = [], 0
    for component in components:
        vertices, rows, calls = edge_clique_cover(component, adjacent, content_keys, reverse=reverse, keep=keep)
        prepared.append((vertices, rows))
        work += calls
    total = sum(len(rows) for _, rows in prepared)
    if not total:
        return [], False, int(work), 0
    records = len(content_keys) if records is None else int(records)
    words = (records + 63) // 64
    # Concatenated rows, one temporary lifted component, exact hash slots/sizes,
    # selection arrays and histogram; output Python tuples reserved separately.
    rows = np.zeros((total, words), dtype=np.uint64)
    start, capped = 0, False
    selections = []
    for vertices, local in prepared:
        if not len(local):
            continue
        if memberships is None:
            member_bits = np.zeros((len(vertices), words), dtype=np.uint64)
            for index, vertex in enumerate(vertices):
                member_bits[index, vertex // 64] |= np.uint64(1) << np.uint64(vertex % 64)
        else:
            member_bits = np.ascontiguousarray(memberships[list(vertices)])
        component_rows = rows[start : start + len(local)]
        if compat is not None and memberships is not None:
            compat_bits = np.ascontiguousarray(compat[list(vertices)])
            component_rows[:] = _lift_cover_compat(local, member_bits, compat_bits)
        else:
            component_rows[:] = _lift_cover(local, member_bits)
        comp_table_size = 1 << (2 * len(local) - 1).bit_length()
        unique, sizes, histogram = _unique_lifted(component_rows, records, comp_table_size)
        counts = {size: int(count) for size, count in enumerate(histogram) if size >= 2 and count}
        accepted, component_capped = _admitted_sizes(counts, int(cap), omissions)
        capped |= component_capped
        allowed = np.zeros(records + 1, dtype=np.bool_)
        for size in accepted:
            allowed[size] = True
        selections.append(start + np.flatnonzero(allowed[sizes[:unique]]))
        start += len(local)
    result = sorted({_decode_members(rows[index]) for selected in selections for index in selected})
    # Component compaction leaves only copies of original groups in its tail.
    # Count the exact global union for diagnostics, including groups screened
    # out above; overlapping nearest-anchor memberships can duplicate groups
    # across disconnected anchor components. This count does not govern admission.
    table_size = 1 << (2 * total - 1).bit_length()
    unique, _, _ = _unique_lifted(rows, records, table_size)
    return result, capped, int(work), int(unique)
