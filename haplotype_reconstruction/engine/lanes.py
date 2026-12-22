"""Assign contig owners to lanes and rebalance their CPU leases.

Solo widening uses the ordinary lease when only one task can run. Contig
lane sizing determines the number of lanes and the straggler team cap.
"""

from __future__ import annotations

import heapq
import logging
from collections.abc import Container, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ..core.errors import SettingsError
from .cpu import CPU_POLL_SECONDS, LaneLease, LeaseState, PoolCounters, read_counter
from .graph import TaskKey

_LOG = logging.getLogger(__name__)


CONTIG_LANE_CORES = 16
STRAGGLER_RATIO = 2.0
# At most this share of a round's declared work runs on minimum teams (minimum_teams): a team holds its CPUs through
# its serial sections (66-82% lane efficiency at five threads on pearly chr3 l2 blocks), so the share bounds what a
# crowded round can spend on teams, including rounds whose cost model overstates the spread of unit work.
TEAM_WORK_SHARE = 0.125


def minimum_teams(costs: Sequence[float], widths: Sequence[int], cores: int) -> tuple[int, ...]:
    """Minimum CPU teams for the stragglers of one round of independent units, from their declared costs alone.

    A unit whose declared cost is at least STRAGGLER_RATIO times the round's upper-median positive cost is a
    straggler (the contig lanes' straggler definition). On a node crowded with its peers a unit starts on one CPU and
    widens only as they finish, so a straggler would run several times longer than the round's other units.
    Stragglers, heaviest first (ties to the lower index), take a minimum team of their useful width ``widths[i]``
    (the CPUs their kernels use at full grain), capped at one contig lane's planned CPUs (CONTIG_LANE_CORES) and at
    half of ``cores``: a lane admits a team within its equal share, and the round's other units keep CPUs. A
    straggler whose cost is at least the round's cost per CPU (total / cores) is critical: on one CPU it would outlast
    the balanced round, so it always takes its team. The other stragglers stop before their teamed declared cost would
    exceed TEAM_WORK_SHARE of the round's. Every other unit's minimum is one CPU. A team is a CPU minimum for
    scheduling only; it never changes a result.
    """
    count = len(costs)
    if len(widths) != count:
        raise SettingsError("minimum_teams needs one width per cost")
    teams = [1] * count
    cap = min(CONTIG_LANE_CORES, max(1, int(cores) // 2))
    values = [max(0.0, float(value)) for value in costs]
    positive = sorted(value for value in values if value > 0.0)
    if cap < 2 or not positive:
        return tuple(teams)
    total = sum(values)
    threshold = STRAGGLER_RATIO * positive[len(positive) // 2]
    allowance = TEAM_WORK_SHARE * total
    teamed = 0.0
    for index in sorted(range(count), key=lambda i: (-values[i], i)):
        value = values[index]
        if value < threshold:
            break
        width = min(cap, int(widths[index]))
        if width < 2:
            continue
        critical = value * int(cores) >= total
        if not critical and teamed + value > allowance:
            break
        teams[index] = width
        teamed += 0.0 if critical else value
    return tuple(teams)


@dataclass(frozen=True)
class ChainPlan:
    """One scheduling chain's cost and last boundary, independent of model edges."""

    affinity: str
    weight: float
    tasks: tuple[TaskKey, ...]


class LaneAuthority:
    """Native leases and group shares, with nonblocking coordinator observations.

    Workers may die while holding CPU locks. The coordinator never waits for
    those locks: it returns to transport liveness checks and aborts the group.
    Only the worker's own boundary changes its running team; every lease floor
    covers all currently claimed group CPUs.
    """

    def __init__(self, context: Any, cores: int, lanes: int, processes: int, chains: Sequence[ChainPlan]):
        self.chains = tuple(chains)
        self.indices = {chain.affinity: i for i, chain in enumerate(chains)}
        self.state = LeaseState(
            context,
            lanes,
            cores,
            task_weights=[chain.weight for chain in chains] if chains else None,
            straggler_ratio=STRAGGLER_RATIO,
        )
        self.seats = [LaneLease(self.state, i) for i in range(lanes)]
        self.groups = tuple(PoolCounters(context, 1, processes) for _ in range(lanes))
        for i, group in enumerate(self.groups):
            group.lease_state, group.lease_index = self.state, i
        self.owners: dict[str | None, int] = {}
        self.finished: set[str] = set()
        self._chain_cursor: list[int] = [0] * len(self.chains)
        self._active_chains: list[int] = list(range(len(self.chains)))

    @contextmanager
    def _try_lock(self, index: int | None = None):
        """Acquire optional lane admission then lease state lock without blocking (enforcing lock order)."""
        group = None if index is None else self.groups[index]
        if group is not None and not group.admission.acquire(False):
            yield False
            return
        try:
            if not self.state.lock.acquire(False):
                yield False
                return
            try:
                yield True
            finally:
                self.state.lock.release()
        finally:
            if group is not None:
                group.admission.release()

    def acquire(self, owner: str | None, *, minimum: int = 1) -> int | None:
        """``owner``'s lane once it holds ``minimum`` CPUs (None meanwhile). A lane that already holds them returns
        at once: the dispatcher refreshes every lane's total once per pass (a pass walks thousands of ready
        blocks), not once per task."""
        minimum = min(self.state.budget, max(1, int(minimum)))
        if owner in self.owners:
            index = self.owners[owner]
            group = self.groups[index]
            with self._try_lock(index) as locked:
                if not locked:
                    return None
                if self.state.lent[index] == 0 and self.state.claims[index] >= minimum:
                    if minimum > int(self.state.floors[index]):
                        self.state.floors[index] = minimum
                    claim = int(self.state.claims[index])
                    if read_counter(group.total) < claim:
                        group._set_total_locked(claim)
                    return index
        if owner not in self.owners:
            with self._try_lock() as locked:
                if not locked or not self._register(owner):
                    return None
        index = self.owners[owner]
        previous_floor: int | None = None
        with self._try_lock() as locked:
            if locked:
                if self.state.claims[index] == 0 and self.state.lent[index] == 0:
                    self.state.lent[index] = -1
                current_floor = int(self.state.floors[index])
                if minimum > current_floor:
                    other_floors = sum(
                        max(0, int(self.state.floors[i]))
                        for i in self.owners.values()
                        if i != index
                    )
                    if other_floors + minimum <= self.state.budget:
                        previous_floor = current_floor
                        self.state.floors[index] = minimum
        acquired = False
        needs_post_refresh = False
        try:
            self.refresh()
            group = self.groups[index]
            # Only sweep peer lanes via _reclaim_idle when refresh() did not already satisfy ``minimum`` (F230).
            with self._try_lock(index) as locked:
                if not locked:
                    return None
                claim = int(self.state.claims[index])
                if claim >= minimum:
                    was_lent = int(self.state.lent[index]) != 0
                    self.state.lent[index] = 0
                    if minimum > int(self.state.floors[index]):
                        self.state.floors[index] = minimum
                    group._set_total_locked(claim)
                    acquired = True
                    needs_post_refresh = was_lent
            if not acquired:
                self._reclaim_idle(index, minimum)
                with self._try_lock(index) as locked:
                    if not locked:
                        return None
                    claim = int(self.state.claims[index])
                    if claim < minimum:
                        if self.state.available(index) < minimum:
                            return None
                        self.state.claims[index] = minimum
                    self.state.lent[index] = 0
                    if minimum > int(self.state.floors[index]):
                        self.state.floors[index] = minimum
                    group._set_total_locked(int(self.state.claims[index]))
                    acquired = True
                    needs_post_refresh = True
        finally:
            if not acquired and previous_floor is not None:
                if self.state.lock.acquire(timeout=CPU_POLL_SECONDS):
                    try:
                        if self.owners.get(owner) == index:
                            self.state.floors[index] = previous_floor
                    finally:
                        self.state.lock.release()
        if needs_post_refresh:
            self.refresh()
        return index

    def _reclaim_idle(self, target: int, minimum: int) -> None:
        """Reclaim unused CPUs from completely idle peer lanes when ``target`` needs ``minimum`` CPUs
        beyond its equal share."""
        peers = [other for other in sorted(self.owners.values()) if other != target]
        if not peers:
            return
        held_peers: list[int] = []
        try:
            for other in peers:
                if self.groups[other].admission.acquire(False):
                    held_peers.append(other)
            if not held_peers:
                return
            with self._try_lock() as locked:
                if not locked:
                    return
                shortfall = minimum - self.state.available(target)
                if shortfall <= 0:
                    return
                for other in held_peers:
                    other_claim = int(self.state.claims[other])
                    if (
                        other_claim > 0
                        and self._lane_idle(other)
                        and self.state.held[other] == 0
                        and int(self.state.floors[other]) == 0
                    ):
                        take = min(shortfall, other_claim)
                        remaining = other_claim - take
                        self.state.claims[other] = remaining
                        self.state.lent[other] = -1 if remaining == 0 else 1
                        self.groups[other].total.get_obj().value = remaining
                        shortfall -= take
                        if shortfall <= 0:
                            return
        finally:
            for other in reversed(held_peers):
                self.groups[other].admission.release()

    def _register(self, owner: str | None) -> bool:
        """Give ``owner`` a free lane, acquiring (counted in every lane's share before it claims a CPU); under the
        state lock. False when no lane is free."""
        if len(self.owners) >= len(self.groups):
            return False
        used = set(self.owners.values())
        index = next((i for i in range(len(self.groups)) if i not in used), None)
        if index is None:
            return False
        self.owners[owner] = index
        self.state.lent[index] = -1
        self.state.wants[index] = 0  # a new owner starts unlimited (limit() sets its want from its own tasks)
        self.state.floors[index] = 0
        if owner in self.indices and owner not in self.finished:
            weight = self.state.task_weights[self.indices[owner]]
            self.state.weights[index] = weight if weight >= self.state.threshold else 0.0
        return True

    def refresh(self) -> None:
        indices = sorted(self.owners.values())
        if not indices:
            return
        held_indices: list[int] = []
        try:
            for index in indices:
                if self.groups[index].admission.acquire(False):
                    held_indices.append(index)
            if not held_indices:
                return
            with self._try_lock() as locked:
                if not locked:
                    return
                state = self.state
                claims = list(state.claims)
                lent = list(state.lent)
                held = list(state.held)
                raw_floors = list(state.floors)
                raw_wants = list(state.wants)
                used_sum = sum(c if c >= h else h for c, h in zip(claims, held, strict=True))
                budget = state.budget
                shares_valid = False
                share_by_lane: dict[int, int] = {}
                target_by_lane: dict[int, int] = {}
                short_by_lane: dict[int, int] = {}
                total_short = 0
                deferred_grow: list[int] = []
                for index in held_indices:
                    group = self.groups[index]
                    before = claims[index]
                    if before <= 0 or (lent[index] == 1 and self._lane_idle(index) and raw_floors[index] == 0):
                        continue
                    new_held = max(0, int(read_counter(group.claimed)))
                    old_held = held[index]
                    if new_held != old_held:
                        state.held[index] = new_held
                        held[index] = new_held
                        used_sum += (before if before >= new_held else new_held) - (
                            before if before >= old_held else old_held
                        )
                    old_lent = lent[index]
                    if old_lent != 0:
                        state.lent[index] = 0
                        lent[index] = 0
                        if old_lent == 1:
                            shares_valid = False
                    if not shares_valid:
                        active = [i for i, value in enumerate(claims) if value > 0 or lent[i] == -1]
                        floors, shares = state._compute_shares_locked(
                            active,
                            lent,
                            raw_floors,
                            raw_wants,
                            self_index=None,
                            starting=False,
                            floor_fn=self.seats[index]._floor_reserved_shares,
                        )
                        share_by_lane.clear()
                        target_by_lane.clear()
                        short_by_lane.clear()
                        total_short = 0
                        for i, share, fl in zip(active, shares, floors, strict=True):
                            share_by_lane[i] = share
                            tgt = 1 if (lent[i] == 1 and fl == 0) else share
                            target_by_lane[i] = tgt
                            sh = tgt - claims[i] if tgt > claims[i] else 0
                            short_by_lane[i] = sh
                            total_short += sh
                        shares_valid = True
                    share = share_by_lane[index]
                    others_short = total_short - short_by_lane[index]
                    free = budget - used_sum
                    available = (before if before >= new_held else new_held) + free
                    committed = raw_floors[index]
                    target = max(available, max(1, new_held)) if others_short == 0 else share
                    target = max(target, committed)
                    after = max(1, min(target, available))
                    if after < target:
                        deferred_grow.append(index)
                    if after != before:
                        state.claims[index] = after
                        claims[index] = after
                        used_sum += (after if after >= new_held else new_held) - (
                            before if before >= new_held else new_held
                        )
                        new_sh = target_by_lane[index] - after if target_by_lane[index] > after else 0
                        total_short += new_sh - short_by_lane[index]
                        short_by_lane[index] = new_sh
                    group._set_total_locked(after)  # tasks waiting in begin_task start on the new CPUs
                # Second micro-pass (same lock): grant CPUs freed by higher-index shrinks to earlier growing lanes (F230).
                if deferred_grow and budget > used_sum:
                    for index in deferred_grow:
                        free = budget - used_sum
                        if free <= 0:
                            break
                        before = claims[index]
                        new_held = held[index]
                        share = share_by_lane[index]
                        others_short = total_short - short_by_lane[index]
                        available = (before if before >= new_held else new_held) + free
                        committed = raw_floors[index]
                        target = max(available, max(1, new_held)) if others_short == 0 else share
                        target = max(target, committed)
                        after = max(1, min(target, available))
                        if after > before:
                            state.claims[index] = after
                            claims[index] = after
                            used_sum += (after if after >= new_held else new_held) - (
                                before if before >= new_held else new_held
                            )
                            new_sh = target_by_lane[index] - after if target_by_lane[index] > after else 0
                            total_short += new_sh - short_by_lane[index]
                            short_by_lane[index] = new_sh
                            self.groups[index]._set_total_locked(after)
        finally:
            for index in reversed(held_indices):
                self.groups[index].admission.release()

    def limit(self, wants: Mapping[str | None, int]) -> bool:
        """Per owner, the most CPUs its lane can use now (0: no limit). A lane that has nothing ready to start is
        limited to its running tasks' maxima, so the rest of its share is free for lanes with ready work (a contig's
        context assembly between rounds beside contigs with thousands of ready blocks); the limit lifts once it has
        ready work again, and borrowers return CPUs at their next boundary. Long tasks re-read
        their share within a step."""
        with self._try_lock() as locked:
            if not locked:
                return False
            for owner, index in self.owners.items():
                want = max(0, int(wants.get(owner, 0)))
                # A lane with tasks on their way (sent, or expected by a free worker) is not limited: they take
                # their shares when they begin. Preserve room for their initial claim even when a task
                # was dispatched holding only one CPU and has no later boundary within the step.
                if want and self.groups[index].arriving():
                    want = 0
                self.state.wants[index] = want
            return True

    def set_floors(self, floors: Mapping[str | None, int]) -> bool:
        """Record each lane's committed minimum CPU floor from currently running tasks."""
        with self._try_lock() as locked:
            if not locked:
                return False
            for owner, index in self.owners.items():
                self.state.floors[index] = min(self.state.budget, max(0, int(floors.get(owner, 0))))
            return True

    def set_floor(self, owner: str | None, floor: int) -> None:
        """Record one lane's committed minimum CPU floor."""
        if owner not in self.owners:
            return
        with self._try_lock() as locked:
            if not locked:
                return
            index = self.owners.get(owner)
            if index is not None:
                self.state.floors[index] = min(self.state.budget, max(0, int(floor)))

    def lend_idle(self, owner: str | None, *, refresh: bool = True) -> None:
        if owner not in self.owners:
            return
        index = self.owners[owner]
        with self._try_lock(index) as locked:
            if not locked:
                return
            if self._lane_idle(index) and (self.state.claims[index] > 0 or self.state.lent[index] == -1):
                if self.state.claims[index] > 0:
                    self.state.claims[index] = 1
                    kept = 1
                else:
                    kept = 0
                self.state.held[index] = 0
                self.state.floors[index] = 0
                self.state.lent[index] = kept
                self.groups[index].total.get_obj().value = kept
        if refresh:
            self.refresh()

    def _release_lane_locked(self, owner: str | None, index: int) -> None:
        """Clear a lane's lease state and detach ``owner``; caller holds state lock."""
        # Clear demand as well as claims so the next owner starts without its predecessor's limit.
        self.state.claims[index] = self.state.held[index] = self.state.lent[index] = 0
        self.state.wants[index] = 0
        self.state.floors[index] = 0
        if self.state.proportional:
            self.state.weights[index] = 0.0
        del self.owners[owner]

    def _lane_idle(self, index: int) -> bool:
        """Whether lane ``index`` has no claimed, active or arriving worker tasks."""
        group = self.groups[index]
        return not read_counter(group.claimed) and not read_counter(group.active) and not group.arriving()

    def reconcile(
        self,
        needed: set[str | None],
        results: Container[TaskKey],
        *,
        ready: Iterable[str | None] = (),
        running: Container[str | None] = (),
        refresh: bool = True,
    ) -> bool:
        """Retire finished owners, evict idle lower-priority owners when lanes are full, and announce ready peers
        in the same lease update.

        An empty lane with ready work counts as acquiring before any worker
        can borrow the CPUs released by the preceding owner. ``ready`` is ordered
        from highest to lowest priority; an unowned ready owner may evict an idle
        lower-priority owner so run-level barriers never starve when lanes are full.
        """
        with self._try_lock() as locked:
            if not locked:
                return False
            if self._active_chains:
                still_active: list[int] = []
                for ci in self._active_chains:
                    chain = self.chains[ci]
                    if chain.affinity in self.finished:
                        continue
                    tasks = chain.tasks
                    pos = self._chain_cursor[ci]
                    while pos < len(tasks) and tasks[pos] in results:
                        pos += 1
                    self._chain_cursor[ci] = pos
                    if pos == len(tasks):
                        index = self.owners.get(chain.affinity)
                        self.state.remaining.value = max(0.0, self.state.remaining.value - chain.weight)
                        if index is not None:
                            self.state.weights[index] = 0.0
                        self.finished.add(chain.affinity)
                    else:
                        still_active.append(ci)
                self._active_chains = still_active
            for owner, index in tuple(self.owners.items()):
                if owner not in needed and owner not in running and self._lane_idle(index):
                    self._release_lane_locked(owner, index)
            ready_order = tuple(dict.fromkeys(ready))
            priority_rank = {owner: rank for rank, owner in enumerate(ready_order)}
            unranked = len(ready_order)
            idle_victims: list[tuple[int, int, str | None]] | None = None
            for candidate in ready_order:
                if candidate in self.owners:
                    index = self.owners[candidate]
                    if self.state.claims[index] == 0 and self.state.lent[index] == 0 and self._lane_idle(index):
                        self.state.lent[index] = -1
                    continue
                if self._register(candidate):
                    continue
                candidate_rank = priority_rank[candidate]
                if idle_victims is None:
                    idle_victims = sorted(
                        (priority_rank.get(victim, unranked), index, victim)
                        for victim, index in self.owners.items()
                        if victim not in running and self._lane_idle(index)
                    )
                while idle_victims and idle_victims[-1][2] not in self.owners:
                    idle_victims.pop()
                if not idle_victims or idle_victims[-1][0] <= candidate_rank:
                    break
                _, victim_index, victim_owner = idle_victims.pop()
                self._release_lane_locked(victim_owner, victim_index)
                self._register(candidate)
        if refresh:
            self.refresh()
        return True


def partition_chains(weights: Sequence[float], workers: int) -> tuple[tuple[int, ...], ...]:
    """ENG-22 static placement: cost, then load/task-count/lower-index ties."""
    if workers < 1:
        raise SettingsError("chain partitions require a positive worker count")
    partitions: list[list[int]] = [[] for _ in range(workers)]
    heap: list[tuple[float, int, int]] = [(0.0, 0, i) for i in range(workers)]
    for index in sorted(range(len(weights)), key=lambda i: (-weights[i], i)):
        load, count, worker = heapq.heappop(heap)
        partitions[worker].append(index)
        heapq.heappush(heap, (load + max(0.0, weights[index]), count + 1, worker))
    return tuple(tuple(partition) for partition in partitions)
