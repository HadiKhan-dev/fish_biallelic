"""Reuse a recorded join for a batch whose stored ALT probabilities alone have changed.

Between selection rounds most revisited batches keep their positions, calls, graded calls, samples and scores, and
change only the posterior ALT probabilities of their prepared panels. Those probabilities are part of the join
identity (join_records.join_derivation), so such a batch misses its record. A join reads them through two readers
only: the graded calls (prepared.scoring_alleles, bound by the probability-free identity of
join_records.join_identities) and the nearest-row answers of its count geometry (count_rule.geometry.RowGeometry.
nearest_options). Every computed join therefore publishes a *probe* beside its record: its probability-free identity,
the join identity of the record, the partition of its branches into searches and every nearest-row question each
search asked with the full tied answer (count_rule.geometry.NearestLog). A later batch with the same probability-free
identity asks its own probabilities the recorded questions (hierarchy.batch.ProbabilityReplay); when every answer
agrees, its search is the recorded search step for step and the recorded JoinRecord is the record a full run would
publish, so it is published under the new join identity. Any disagreement, a missing or overflowed log, a tie
census, a resumed search or a batch without a probability-free identity falls back to the full join. Nothing here
changes a result.

The replay runs where the join would run (levels.execute_join): inside the join's claim, with its memory request,
so it competes with no other holder of the record and its unit's saved progress is removed with it.

Owns: the probe records (``assembly/join_probes/<probability-free identity>/<slot>``, a cache like the joins).
Must not: change the join identity, a JoinRecord or a decision.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from haplotype_reconstruction.contracts.assembly import JoinRecord, JoinTask
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.science.assembly.count_rule.geometry import NearestLog
from haplotype_reconstruction.science.assembly.hierarchy.batch import ProbabilityReplay
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from haplotype_reconstruction.store.protocol import publish

from .join_records import load_join

PROBES = "assembly/join_probes/"
PROBE_SCHEMA = 2
# Recorded joins kept per probability-free identity, in the order they were computed: one per distinct search the
# batch has run. A context round, the next round and the final assembly revisit a batch at most three times; a
# fourth slot covers one rerun. Records are immutable, so once the slots are taken later computed joins of that
# identity add no probe and its replays continue from the four recorded searches.
PROBE_SLOTS = 4

__all__ = ["PROBES", "PROBE_SCHEMA", "PROBE_SLOTS", "find_replay", "probe_payload", "publish_probe"]


def _key(graded_identity: str, slot: int) -> str:
    return f"{PROBES}{graded_identity}/{slot}"


def probe_payload(
    task: JoinTask, record: JoinRecord, join_identity: str, logs: Sequence[NearestLog]
) -> dict[str, Any] | None:
    """The probe of a join computed in full, or None when its logs cannot certify a replay (a tie census reads the
    batch label, a log overflowed, or the searches and logs do not correspond)."""
    if task.settings.census is not None or any(log.overflow for log in logs):
        return None
    if task.branches:
        shadow = record.shadow
        if shadow is None or int(shadow.get("searches", -1)) != len(logs):
            return None
        branch_search = [int(search) for search in shadow["branch_search"]]
    else:
        if len(logs) != 1:
            return None
        branch_search = [0]
    return dict(
        schema=PROBE_SCHEMA,
        join=str(join_identity),
        branch_search=branch_search,
        searches=[log.encode() for log in logs],
    )


def _probe_identity(graded_identity: str, join_identity: str) -> str:
    return json_digest(dict(probe=str(graded_identity), join=str(join_identity), schema=PROBE_SCHEMA))


def _slot_identity(file: CheckpointFile, key: str) -> str | None:
    return file.get(key, items=("derivation",)).get("derivation")


def publish_probe(file: CheckpointFile, graded_identity: str, payload: dict[str, Any]) -> bool:
    """Publish ``payload`` in the first free slot of its probability-free identity (False: every slot is taken, or
    the same join already has its probe). Called after the join record is published, so a probe never names a
    record that does not exist."""
    identity = _probe_identity(graded_identity, payload["join"])
    for slot in range(PROBE_SLOTS):
        key = _key(graded_identity, slot)
        if file.info(key) is not None:
            if _slot_identity(file, key) == identity:
                return False
            continue
        try:
            publish(file, key, identity, payload)
        except CheckpointMismatch:
            continue  # another batch of the same probability-free identity took this slot first
        if _slot_identity(file, key) == identity:
            return True
    return False


def _probe(file: CheckpointFile, graded_identity: str, slot: int) -> dict[str, Any] | None:
    """The whole probe of one slot, or None: absent, of another schema, or not the publication its key and named
    join derive (a probe is trusted only as the record publish_probe wrote)."""
    key = _key(graded_identity, slot)
    if file.info(key) is None:
        return None
    envelope = file.get(key)
    payload = envelope.get("payload")
    if not isinstance(payload, dict) or payload.get("schema") != PROBE_SCHEMA:
        return None
    if not {"join", "branch_search", "searches"} <= payload.keys():
        return None
    if envelope.get("derivation") != _probe_identity(graded_identity, payload["join"]):
        return None
    return payload


def find_replay(file: CheckpointFile, task: JoinTask, graded_identity: str | None) -> JoinRecord | None:
    """The recorded join that ``task`` repeats exactly, or None (hierarchy.batch.ProbabilityReplay: the caller's
    probability-free identity establishes every other input). The latest recorded probe first: its round's
    probabilities are the nearest to this one's. The batch's partition and geometry are built once for all slots,
    and only when a probe exists."""
    if graded_identity is None or task.settings.census is not None:
        return None
    replay: ProbabilityReplay | None = None
    for slot in reversed(range(PROBE_SLOTS)):
        payload = _probe(file, graded_identity, slot)
        if payload is None:
            continue
        if replay is None:
            replay = ProbabilityReplay(task)
        if not replay.agrees(payload["branch_search"], payload["searches"]):
            continue
        stored = load_join(file, str(payload["join"]), index=task.index)
        if stored is not None:
            return stored
    return None
