"""4.53 join speedups that leave every result unchanged.

1. Probability replay (stages.assembly.join_replay): a batch whose stored ALT probabilities alone changed reuses a
   recorded join exactly when every nearest-row answer the recorded search received is unchanged
   (count_rule.geometry.NearestLog, hierarchy.batch.ProbabilityReplay), and is computed in full otherwise. The
   replay runs in the join's own task under its claim (levels.execute_join).
2. The founder gate's diploid forward-backward widens its checkpoint segment inside the memory the gate already
   publishes (count_rule.founder_gate._fb_checkpoint_step); its statistics do not depend on the segment.
"""

from __future__ import annotations

import math
import os
import re
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinRecord
from haplotype_reconstruction.engine import records as engine_records
from haplotype_reconstruction.science.assembly.count_rule import founder_gate
from haplotype_reconstruction.science.assembly.count_rule import geometry as count_geometry
from haplotype_reconstruction.science.assembly.count_rule.geometry import (
    NearestLog,
    RowGeometry,
    nearest_log_agrees,
)
from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence
from haplotype_reconstruction.science.assembly.hierarchy import batch as hierarchy_batch
from haplotype_reconstruction.science.assembly.hierarchy.batch import probability_replay_agrees, run_batch
from haplotype_reconstruction.science.assembly.hierarchy.costs import batch_memory_bytes
from haplotype_reconstruction.science.assembly.prepared import scoring_alleles
from haplotype_reconstruction.stages.assembly import join_records, join_replay, levels, records
from haplotype_reconstruction.stages.framework import TaskKey, unit_progress
from haplotype_reconstruction.store.protocol import publish
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.assembly_u._builders import (
    genotype_scoring,
    identity_components,
    join_settings,
    join_task,
    prepared_panel,
)

LEVEL = 0.9


def _batch(seed=453, blocks=4, sites=40, samples=24, founders=3):
    """A level-one batch of ``blocks`` panels: the true founders plus one near-duplicate row per block, with graded
    posteriors (confident cells in [0.985, 0.999]); the join deletes the spurious founder, so its count step asks
    the geometry for nearest rows."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=(founders, blocks * sites), dtype=np.int8)
    labels = np.array([(a, b) for a in range(founders) for b in range(a, founders)] * 8)[:samples]
    scoring = genotype_scoring(truth[labels[:, 0]] + truth[labels[:, 1]])
    panels = []
    for block in range(blocks):
        span = slice(block * sites, (block + 1) * sites)
        rows = [truth[f, span] for f in range(founders)]
        spurious = truth[block % founders, span].copy()
        spurious[rng.choice(sites, size=2, replace=False)] ^= 1
        inference = np.array([*rows, spurious], dtype=np.int8)
        confidence = rng.uniform(0.985, 0.999, size=inference.shape)
        panels.append(
            replace(
                prepared_panel(block, block * sites, inference),
                alt_probability=np.where(inference == 1, confidence, 1.0 - confidence),
                reading_level=LEVEL,
            )
        )
    return tuple(panels), scoring


def _task(panels, scoring, **settings):
    return join_task(
        identity_components(panels), panels, np.arange(len(scoring)), join_settings(level_one=True, **settings)
    )


def _nudged(panels, scale=1e-7, seed=7):
    """The same panels with every stored probability moved by at most ``scale`` inside its grade."""
    rng = np.random.default_rng(seed)
    moved = []
    for panel in panels:
        shift = rng.uniform(-scale, scale, size=panel.alt_probability.shape)
        moved.append(replace(panel, alt_probability=np.clip(panel.alt_probability + shift, 0.0, 1.0)))
    return tuple(moved)


def _identities(task, scoring):
    derivation, graded = join_records.join_identities(
        task, scoring, evidence_identity="evidence", code=join_records.join_code()
    )
    return derivation.identity, graded


def _comparable(record: JoinRecord) -> dict:
    payload = join_records.encode_join(record)
    payload.pop("seconds")
    return payload


def _assert_same_record(left: JoinRecord, right: JoinRecord) -> None:
    a, b = _comparable(left), _comparable(right)
    assert_array_equal(a.pop("rows"), b.pop("rows"))
    # A replayed record is the stored record itself; a recomputed one repeats the search operation for operation.
    # The tolerance only keeps the comparison free of last-bit pins (AGENTS 2.6).
    assert_allclose(a.pop("log_likelihood"), b.pop("log_likelihood"), rtol=1e-9, atol=1e-10)
    assert a["minimum_switches"] == b["minimum_switches"]
    assert len(a["release_alternatives"]) == len(b["release_alternatives"])
    left_summary, right_summary = a["summary"], b["summary"]
    for name in ("work_counters", "tie_events"):
        assert left_summary[name] == right_summary[name]
    assert len(left_summary["events"]) == len(right_summary["events"])


def _count_full_joins(monkeypatch) -> list:
    """Every full join levels.execute_join runs from here on (a replay runs none)."""
    ran: list = []
    execute = levels._execute

    def counted(task, *args, **kwargs):
        ran.append(task.index)
        return execute(task, *args, **kwargs)

    monkeypatch.setattr(levels, "_execute", counted)
    return ran


def _redrawn(panels, seed=11):
    """The same panels with every confident probability drawn afresh in its band: no cell keeps its value, every
    grade is unchanged."""
    rng = np.random.default_rng(seed)
    moved = []
    for panel in panels:
        confidence = rng.uniform(0.985, 0.999, size=panel.inference.shape)
        moved.append(replace(panel, alt_probability=np.where(panel.inference == 1, confidence, 1.0 - confidence)))
    return tuple(moved)


# ----------------------------------------------------------------------------- 1. the nearest-row log


@pytest.mark.method_unit("aj32")
def test_nearest_log_keeps_every_answer_and_detects_changed_answers(monkeypatch):
    rng = np.random.default_rng(1)
    calls = [rng.integers(0, 2, size=(6, 50), dtype=np.int8) for _ in range(3)]
    calls[1][:, 40:] = -1
    probs = [np.where(block == 1, 0.97, 0.03) + rng.uniform(-0.01, 0.01, size=block.shape) for block in calls]
    # An LRU of two answers: the log must keep what the cache evicts.
    monkeypatch.setattr(count_geometry, "_NEAREST_CACHE_ENTRIES", 2)
    log = NearestLog()
    geometry = RowGeometry(calls, alt_probabilities=probs, log=log)
    questions = [(b, r, cover) for b in range(3) for r in range(6) for cover in ((0, 1, 2), (3, 4, 5), (1, 4))]
    answers = {q: geometry.nearest_options(*q) for q in questions}
    assert geometry.nearest_options(0, 0, ()) == ()  # no covered row: nothing to record
    assert log.entries == answers and not log.overflow
    encoded = log.encode()
    assert len(encoded["block"]) == len(questions) and encoded["covered_stop"][-1] == len(encoded["covered"])

    assert nearest_log_agrees(RowGeometry(calls, alt_probabilities=probs), encoded)
    # A nudge far below every distance gap leaves all answers; an exchange of two rows' posteriors does not.
    nudged = [p + 1e-9 for p in probs]
    assert nearest_log_agrees(RowGeometry(calls, alt_probabilities=nudged), encoded)
    swapped = [p.copy() for p in probs]
    swapped_calls = [c.copy() for c in calls]
    swapped[0][[0, 5]] = swapped[0][[5, 0]]
    swapped_calls[0][[0, 5]] = swapped_calls[0][[5, 0]]
    assert not nearest_log_agrees(RowGeometry(swapped_calls, alt_probabilities=swapped), encoded)
    # Another shape of the batch never agrees.
    assert not nearest_log_agrees(RowGeometry(calls[:2], alt_probabilities=probs[:2]), encoded)
    fewer = RowGeometry([c[:4] for c in calls], alt_probabilities=[p[:4] for p in probs])
    assert not nearest_log_agrees(fewer, encoded)

    # A log that is not whole never agrees: a wrong or missing question count, rows beyond the last question.
    assert encoded["questions"] == len(questions)
    whole = RowGeometry(calls, alt_probabilities=probs)
    assert not nearest_log_agrees(whole, dict(encoded, questions=len(questions) - 1))
    assert not nearest_log_agrees(whole, {name: value for name, value in encoded.items() if name != "questions"})
    assert not nearest_log_agrees(whole, dict(encoded, covered=np.append(encoded["covered"], 0)))
    assert not nearest_log_agrees(whole, dict(encoded, found=np.append(encoded["found"], 0)))
    emptied = {name: (0 if name == "questions" else value[:0]) for name, value in encoded.items()}
    assert nearest_log_agrees(whole, emptied)
    assert not nearest_log_agrees(whole, dict(emptied, covered=encoded["covered"]))

    small = NearestLog(limit=3)
    bounded = RowGeometry(calls, alt_probabilities=probs, log=small)
    for question in questions[:5]:
        bounded.nearest_options(*question)
    assert small.overflow and len(small.entries) == 3
    spent = NearestLog(limit=-5)  # a batch whose earlier searches used the whole budget
    assert spent.limit == 0 and not spent.overflow
    RowGeometry(calls, alt_probabilities=probs, log=spent).nearest_options(*questions[0])
    assert spent.overflow and not spent.entries


@pytest.mark.method_unit("aj32")
def test_nearest_log_reports_a_broken_or_new_tie_and_placeholder_probabilities():
    calls = np.array([[0, 0, 1, 1, 0, 1], [0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0], [1, 1, 0, 0, 1, 0]], dtype=np.int8)
    probs = np.where(calls == 1, 0.99, 0.01).astype(np.float64)
    log = NearestLog()
    tied = RowGeometry([calls], alt_probabilities=[probs], log=log)
    assert tied.nearest_options(0, 0, (1, 2, 3)) == (1, 2)  # rows 1 and 2 differ from row 0 at one site each
    encoded = log.encode()
    broken = probs.copy()
    broken[1, 4] = 0.95  # still ALT in every grade, but row 1 is now strictly nearer
    assert RowGeometry([calls], alt_probabilities=[broken]).nearest_options(0, 0, (1, 2, 3)) == (1,)
    assert not nearest_log_agrees(RowGeometry([calls], alt_probabilities=[broken]), encoded)
    assert nearest_log_agrees(RowGeometry([calls], alt_probabilities=[probs.copy()]), encoded)
    # Placeholder posteriors (all 0.5 on called cells) fall back to called-site distances: the same tie, and a
    # recorded answer of the posterior distances is checked against whichever distance the new panels give.
    placeholder = RowGeometry([calls], alt_probabilities=[np.full(calls.shape, 0.5)])
    assert placeholder.alt_probabilities == [None]
    assert nearest_log_agrees(placeholder, encoded)
    assert nearest_log_agrees(RowGeometry([calls]), encoded)


@pytest.mark.method_unit("aj32")
def test_nearest_log_at_thirty_founders_stays_inside_its_published_bytes():
    rng = np.random.default_rng(30)
    founders, blocks, sites = 30, 10, 400
    calls = [rng.integers(0, 2, size=(founders, sites), dtype=np.int8) for _ in range(blocks)]
    probs = [np.clip(np.where(c == 1, 0.96, 0.04) + rng.normal(0.0, 0.01, c.shape), 0.0, 1.0) for c in calls]
    geometry = RowGeometry(calls, alt_probabilities=probs)
    # The widest questions a 30-founder block can ask: 29 covered rows, and more of them than the budget holds.
    questions = [
        (block, row, tuple(r for r in range(founders) if r not in (row, drop)))
        for block in range(blocks)
        for row in range(founders)
        for drop in range(founders)
        if drop != row
    ]
    assert len(questions) > count_geometry.NEAREST_LOG_ENTRIES
    answers = [geometry.nearest_options(*question) for question in questions]
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        log = NearestLog()
        for (block, row, covered), found in zip(questions, answers, strict=True):
            # Fresh tuples, as a search builds them: the log owns what it keeps.
            log.record((block, row, tuple(list(covered))), tuple(list(found)))
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert log.overflow and len(log.entries) == count_geometry.NEAREST_LOG_ENTRIES
    assert held <= count_geometry.nearest_log_bytes(founders)
    encoded = log.encode()
    # One int32 per covered row and answer: K rows per question at most.
    assert encoded["covered"].nbytes + encoded["found"].nbytes <= len(log.entries) * 4 * (founders + 1)
    assert nearest_log_agrees(RowGeometry(calls, alt_probabilities=probs), encoded)


@pytest.mark.method_unit("aj36")
def test_a_batch_shares_one_log_budget_over_its_searches_and_counts_it(monkeypatch):
    panels, scoring = _batch(blocks=3)
    components = identity_components(panels)
    twin = tuple(replace(c, rows=c.rows[[1, 0, 2, 3]]) if i == 0 else c for i, c in enumerate(components))
    task = join_task(
        components, panels, np.arange(len(scoring)), join_settings(level_one=True), branches=(components, twin),
    )
    logs: list[NearestLog] = []
    record = run_batch(task, scoring, None, nearest_logs=logs)
    assert len(logs) == 2 and all(log.entries and not log.overflow for log in logs)
    asked = [len(log.entries) for log in logs]
    assert logs[1].limit == count_geometry.NEAREST_LOG_ENTRIES - asked[0]
    # A budget the first search exhausts leaves the second none: the batch then publishes no probe.
    monkeypatch.setattr(hierarchy_batch, "NEAREST_LOG_ENTRIES", asked[0])
    tight: list[NearestLog] = []
    again = run_batch(task, scoring, None, nearest_logs=tight)
    _assert_same_record(again, record)
    assert [log.limit for log in tight] == [asked[0], 0] and not tight[0].overflow and tight[1].overflow
    assert join_replay.probe_payload(task, again, "join", tight) is None
    assert join_replay.probe_payload(task, record, "join", logs) is not None
    # The batch's memory request counts the log at its founder count.
    plain = replace(task, branches=())
    monkeypatch.setattr(count_geometry, "NEAREST_LOG_ENTRIES", 0)
    without = batch_memory_bytes(plain)
    monkeypatch.undo()
    assert batch_memory_bytes(plain) - without == count_geometry.nearest_log_bytes(4)


# ----------------------------------------------------------------------------- 2. the two identities


@pytest.mark.method_unit("aj36")
def test_probability_free_identity_binds_everything_but_the_probabilities():
    panels, scoring = _batch()
    task = _task(panels, scoring)
    code = join_records.join_code()
    identity, graded = _identities(task, scoring)
    derivation = join_records.join_derivation(task, scoring, evidence_identity="evidence", code=code)
    assert derivation.identity == identity != graded
    # The join identity's bound panel fields are the documented six: the grades never enter it.
    assert set(derivation.parameters["prepared"][0]) == {
        "block", "site_start", "positions", "kept", "released", "inference", "alt_probability", "reading_level",
    }
    digests = join_records.prepared_field_digests(panels)
    assert join_records.join_identities(
        task, scoring, evidence_identity="evidence", code=code, prepared_digests=digests
    ) == join_records.join_identities(task, scoring, evidence_identity="evidence", code=code)
    # Digests made before the grades were hashed (no GRADES entry) give the same two identities.
    legacy = {block: {k: v for k, v in entry.items() if k != join_records.GRADES} for block, entry in digests.items()}
    old_derivation, old_graded = join_records.join_identities(
        task, scoring, evidence_identity="evidence", code=code, prepared_digests=legacy
    )
    assert (old_derivation.identity, old_graded) == (identity, graded)

    moved = _nudged(panels)
    for before, after in zip(panels, moved, strict=True):
        assert_array_equal(scoring_alleles(before), scoring_alleles(after))
    moved_identity, moved_graded = _identities(_task(moved, scoring), scoring)
    assert moved_identity != identity and moved_graded == graded

    regraded = list(panels)
    softer = panels[1].alt_probability.copy()
    softer[0, 3] = 0.5 + (softer[0, 3] > 0.5) * 0.38 - (softer[0, 3] < 0.5) * 0.38  # inside the graded shoulder
    regraded[1] = replace(panels[1], alt_probability=softer)
    assert not np.array_equal(scoring_alleles(regraded[1]), scoring_alleles(panels[1]))
    assert _identities(_task(tuple(regraded), scoring), scoring)[1] != graded

    recalled = list(panels)
    inference = panels[2].inference.copy()
    inference[1, 5] ^= 1
    recalled[2] = replace(panels[2], inference=inference)
    assert _identities(_task(tuple(recalled), scoring), scoring)[1] != graded

    other_scores = scoring.copy()
    other_scores[3, 17] = [0.2, 0.7, 2.1]
    assert _identities(task, other_scores)[1] != graded
    assert _identities(replace(task, samples=task.samples[:-1]), scoring)[1] != graded
    assert _identities(_task(panels, scoring, reverse=True), scoring)[1] != graded

    # Panels graded at different reading levels: a materialised component is graded at its first panel's level,
    # which the per-panel grades do not bind, so the batch has no probability-free identity and is never replayed.
    mixed = (panels[0], replace(panels[1], reading_level=0.8), *panels[2:])
    mixed_identity, mixed_graded = _identities(_task(mixed, scoring), scoring)
    assert mixed_identity != identity and mixed_graded is None


# ----------------------------------------------------------------------------- 3. the replay itself


@pytest.mark.method_unit("aj36")
@pytest.mark.parametrize("move", ["nudged", "redrawn"])
def test_probability_only_revisit_replays_the_recorded_join_and_matches_a_full_run(tmp_path, monkeypatch, move):
    panels, scoring = _batch()
    task = _task(panels, scoring)
    identity, graded = _identities(task, scoring)
    file = CheckpointStore(tmp_path / "store").contig("c1")
    scope = records.RecordCapability(file, "assembly/l1", "synthetic-operation")
    diagnostics: list[str] = []
    monkeypatch.setattr(engine_records, "record_diagnostic", diagnostics.append)
    ran = _count_full_joins(monkeypatch)
    first = levels.execute_join(task, scoring, scope, identity, graded_identity=graded)
    assert ran == [0] and not diagnostics
    assert len(first.rows) == 3  # the spurious founder is deleted: the count step ran
    probe = file.get(join_replay.PROBES + graded + "/0")["payload"]
    assert probe["join"] == identity and probe["branch_search"] == [0]
    assert len(probe["searches"]) == 1 and probe["searches"][0]["questions"] == len(probe["searches"][0]["block"]) > 0

    # "nudged": every probability moves by at most 1e-7. "redrawn": every confident probability is drawn afresh.
    moved = _nudged(panels) if move == "nudged" else _redrawn(panels)
    assert all(not np.array_equal(a.alt_probability, b.alt_probability) for a, b in zip(panels, moved, strict=True))
    revisit = _task(moved, scoring)
    new_identity, new_graded = _identities(revisit, scoring)
    assert new_identity != identity and new_graded == graded
    assert join_records.load_join(file, new_identity, index=0) is None  # the join key itself misses
    replayed = levels.execute_join(revisit, scoring, scope, new_identity, graded_identity=new_graded)
    assert ran == [0]  # no second join ran
    assert len(diagnostics) == 1 and "repeats a recorded join" in diagnostics[0] and new_identity in diagnostics[0]
    # Published under the revisit's own identity: a resumed run and the next round find it by key.
    stored = join_records.load_join(file, new_identity, index=0)
    assert stored is not None
    # What the revisit would have computed without any record: a full join of its own probabilities.
    full = run_batch(revisit, scoring, None)
    for record in (replayed, stored):
        _assert_same_record(record, full)
        _assert_same_record(record, first)
    assert join_records.encode_join(stored)["summary"] == join_records.encode_join(first)["summary"]
    # A replay records no second probe: the recorded search is the same one.
    assert file.info(join_replay.PROBES + graded + "/1") is None

    # Other inputs changed (another probability-free identity): nothing to replay, the join runs.
    recalled = list(moved)
    inference = moved[2].inference.copy()
    inference[1, 5] ^= 1
    recalled[2] = replace(moved[2], inference=inference)
    changed = _task(tuple(recalled), scoring)
    changed_identity, changed_graded = _identities(changed, scoring)
    assert changed_graded != graded
    levels.execute_join(changed, scoring, scope, changed_identity, graded_identity=changed_graded)
    assert ran == [0, 0] and len(diagnostics) == 1
    # Without a probability-free identity (or without records) a batch neither replays nor probes.
    lone = CheckpointStore(tmp_path / "lone").contig("c1")
    lone_scope = records.RecordCapability(lone, "assembly/l1", "synthetic-operation")
    levels.execute_join(task, scoring, lone_scope, identity)
    assert lone.keys(join_replay.PROBES) == ()


def _run_level(panels, scoring, scope, *, batch_size=4):
    """One hierarchy level as the stage runs it: expand, run every batch task in turn, gather."""
    neutral = np.ascontiguousarray(scoring, dtype=np.float32)
    sites = neutral.shape[1]
    evidence = AssemblyEvidence(
        positions=np.concatenate([panel.positions for panel in panels]),
        neutral=neutral,
        scoring=neutral,
        observed=np.ones(neutral.shape[:2], dtype=np.bool_),
        kept=np.ones(sites, dtype=np.bool_),
        identity="evidence",
    )
    expanded = levels.expand_level(
        identity_components(panels),
        panels,
        evidence,
        join_settings(level_one=True),
        batch_size=batch_size,
        min_informative=1,
        records=scope,
        release_alternatives=(),
        parent=TaskKey("assembly", "level1", "c1"),
        callback=lambda output: output,
    )
    if not hasattr(expanded, "subtasks"):
        return expanded, 0
    finished = tuple(task.function(*task.args, **task.kwargs) for task in expanded.subtasks)
    planned, cached, _, identities, callback = expanded.gather.args
    return levels.gather_level(planned, cached, finished, identities, callback), len(finished)


@pytest.mark.method_unit("aj36")
def test_a_level_replays_its_probability_only_batches_and_equals_a_level_without_records(tmp_path, monkeypatch):
    panels, scoring = _batch(blocks=8)
    file = CheckpointStore(tmp_path / "store").contig("c1")
    diagnostics: list[str] = []
    monkeypatch.setattr(engine_records, "record_diagnostic", diagnostics.append)
    ran = _count_full_joins(monkeypatch)

    first, batches = _run_level(panels, scoring, records.RecordCapability(file, "assembly/round1/l1", "round-1"))
    every = list(range(batches))
    assert batches >= 2 and sorted(ran) == every and first.reused == 0 and not diagnostics
    assert len(file.keys(join_replay.PROBES)) == batches

    # The next round: every stored probability moved inside its grade. Every batch misses its join key, every one
    # is replayed in its own task, and the level is the level a run without any record computes.
    moved = _nudged(panels)
    second, tasks = _run_level(moved, scoring, records.RecordCapability(file, "assembly/round2/l1", "round-2"))
    assert tasks == batches and sorted(ran) == every and second.reused == 0
    assert sum("repeats a recorded join" in line for line in diagnostics) == batches
    assert all(new != old for (*_, new), (*_, old) in zip(second.plan, first.plan, strict=True))
    ran.clear()
    fresh, tasks = _run_level(moved, scoring, None)
    assert tasks == batches and sorted(ran) == every
    assert [span[:2] for span in second.plan] == [span[:2] for span in fresh.plan]
    assert len(second.components) == len(fresh.components)
    for replayed, computed in zip(second.components, fresh.components, strict=True):
        assert (replayed.start, replayed.stop) == (computed.start, computed.stop)
        assert_array_equal(replayed.rows, computed.rows)
    assert_allclose(second.log_likelihoods, fresh.log_likelihoods, rtol=1e-9, atol=1e-10)
    for replayed, computed in zip(second.joins, fresh.joins, strict=True):
        assert replayed.final_panel_size == computed.final_panel_size
        left, right = replayed.record(), computed.record()
        for name in ("work_counters", "tie_events"):
            assert left[name] == right[name]
    assert len(second.release_alternatives) == len(fresh.release_alternatives)

    # The round again (a restart): its joins are found by their own keys, as cached joins.
    ran.clear()
    again, tasks = _run_level(moved, scoring, records.RecordCapability(file, "assembly/round2/l1", "round-2"))
    assert tasks == 0 and ran == [] and again.reused == batches
    assert again.plan == second.plan


@pytest.mark.method_unit("aj36")
def test_replay_runs_under_the_join_claim_and_removes_the_unit_progress(tmp_path, monkeypatch):
    """A run stopped inside the join of a batch leaves its snapshot; a restart that replays the batch publishes the
    record under the claim and removes the snapshot with it."""
    panels, scoring = _batch()
    task = _task(panels, scoring)
    identity, graded = _identities(task, scoring)
    file = CheckpointStore(tmp_path / "store").contig("c1")
    scope = records.RecordCapability(file, "assembly/l1", "synthetic-operation")
    levels.execute_join(task, scoring, scope, identity, graded_identity=graded)
    revisit = _task(_nudged(panels), scoring)
    new_identity, new_graded = _identities(revisit, scoring)
    snapshot = unit_progress(file, join_records.JOINS + new_identity, new_identity)
    snapshot.save(dict(replays=dict(stale=True)))
    assert os.path.exists(snapshot.state_path)
    ran = _count_full_joins(monkeypatch)
    levels.execute_join(revisit, scoring, scope, new_identity, graded_identity=new_graded)
    assert ran == [] and not os.path.exists(snapshot.state_path)
    assert join_records.load_join(file, new_identity, index=0) is not None


@pytest.mark.method_unit("aj36")
def test_a_probe_that_cannot_be_published_never_fails_its_join(tmp_path, monkeypatch):
    panels, scoring = _batch()
    task = _task(panels, scoring)
    identity, graded = _identities(task, scoring)
    file = CheckpointStore(tmp_path / "store").contig("c1")
    scope = records.RecordCapability(file, "assembly/l1", "synthetic-operation")
    diagnostics: list[str] = []
    monkeypatch.setattr(engine_records, "record_diagnostic", diagnostics.append)

    def refuse(*_args, **_kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(levels, "publish_probe", refuse)
    record = levels.execute_join(task, scoring, scope, identity, graded_identity=graded)
    assert join_records.load_join(file, identity, index=0) is not None and len(record.rows) == 3
    assert file.keys(join_replay.PROBES) == ()
    assert len(diagnostics) == 1 and "no probe published" in diagnostics[0] and "no space left" in diagnostics[0]
    # The join's unit progress is closed all the same.
    assert not os.path.exists(unit_progress(file, join_records.JOINS + identity, identity).state_path)


@pytest.mark.method_unit("aj36")
def test_probabilities_reach_a_join_through_grades_and_nearest_rows_only(monkeypatch):
    """The invariant the replay rests on, checked two ways.

    Behaviour: a join whose materialised input blocks carry NaN in place of every stored probability, with the
    count geometry alone given the true ones, publishes the same record (the fixture has no graded cell, so its
    grades are its calls either way). Source: within the join's science, the stored probabilities are named only
    by the modules of the documented readers; a new reader must be bound by the probe before it is added here.
    """
    panels, scoring = _batch()
    task = _task(panels, scoring)
    for panel in panels:
        assert_array_equal(scoring_alleles(panel), panel.inference)
    logs: list[NearestLog] = []
    reference = run_batch(task, scoring, None, nearest_logs=logs)
    assert logs[0].entries

    class Poisoned(np.ndarray):
        """NaN everywhere; the true probabilities ride along for the geometry alone (views of the whole array keep
        them, as a record that freezes its arrays makes)."""

        def __array_finalize__(self, source):
            self.true = getattr(source, "true", None)

    input_blocks = hierarchy_batch._input_blocks
    from_panels = RowGeometry.from_panels.__func__
    seen = []

    def poisoned_blocks(task_):
        blocks = []
        for block in input_blocks(task_):
            poison = np.full(block.alt_probability.shape, np.nan).view(Poisoned)
            poison.true = np.asarray(block.alt_probability)
            blocks.append(replace(block, alt_probability=poison))
        return tuple(blocks)

    def true_geometry(cls, blocks, **kwargs):
        seen.append(len(blocks))
        true = [block.alt_probability.true for block in blocks]
        pairs = list(zip(true, blocks, strict=True))
        assert all(t is not None and t.shape == block.alt_probability.shape for t, block in pairs)
        return from_panels(cls, [replace(block, alt_probability=t) for t, block in pairs], **kwargs)

    monkeypatch.setattr(hierarchy_batch, "_input_blocks", poisoned_blocks)
    monkeypatch.setattr(RowGeometry, "from_panels", classmethod(true_geometry))
    poisoned_logs: list[NearestLog] = []
    poisoned = run_batch(task, scoring, None, nearest_logs=poisoned_logs)
    assert seen and all(np.isnan(block.alt_probability).all() for block in hierarchy_batch._input_blocks(task))
    _assert_same_record(poisoned, reference)
    assert_allclose(poisoned.log_likelihood, reference.log_likelihood, rtol=1e-12, atol=0.0)
    assert poisoned_logs[0].entries == logs[0].entries
    monkeypatch.undo()

    science = Path(count_geometry.__file__).resolve().parents[1]
    readers = set()
    for folder in ("join", "linker", "count_rule", "hierarchy"):
        for source in sorted((science / folder).glob("*.py")):
            if re.search(r"alt_probabilit", source.read_text()):
                readers.add(f"{folder}/{source.name}")
    assert readers == {
        "count_rule/geometry.py",  # nearest-row distances: every answer is logged (NearestLog)
        "hierarchy/batch.py",  # join views: the branch partition a replay recomputes (ProbabilityReplay)
        "hierarchy/batches.py",  # level planning: bound by the batch's samples in both identities
    }
    geometry_users = {
        f"{folder}/{source.name}"
        for folder in ("join", "linker", "hierarchy")
        for source in sorted((science / folder).glob("*.py"))
        if re.search(r"\.calls\b|_row_distances|_laplace_distances", source.read_text())
    }
    assert geometry_users == set()  # the join asks its geometry for nearest rows; it never reads its arrays


@pytest.mark.method_unit("aj36")
def test_changed_nearest_answer_or_census_or_overflow_falls_back_to_the_full_join(tmp_path, monkeypatch):
    panels, scoring = _batch()
    task = _task(panels, scoring)
    identity, graded = _identities(task, scoring)
    logs: list[NearestLog] = []
    record = run_batch(task, scoring, None, nearest_logs=logs)
    assert len(logs) == 1 and logs[0].entries
    encoded = [log.encode() for log in logs]
    assert probability_replay_agrees(task, [0], encoded)
    assert not probability_replay_agrees(task, [1], encoded)  # another partition of the branches
    assert not probability_replay_agrees(task, [0], [])

    # Make the spurious row of one block the exact midpoint of the question it was asked: its recorded single
    # nearest row becomes one of several, and the batch is no longer the recorded search.
    (block, row, covered), found = next(
        (key, value) for key, value in sorted(logs[0].entries.items()) if len(key[2]) > 1 and len(value) == 1
    )
    rival = next(r for r in covered if r not in found)
    forced = list(panels)
    probabilities = panels[block].alt_probability.copy()
    probabilities[row] = probabilities[rival]
    inference = panels[block].inference.copy()
    inference[row] = inference[rival]
    forced[block] = replace(panels[block], alt_probability=probabilities, inference=inference)
    assert not probability_replay_agrees(_task(tuple(forced), scoring), [0], encoded)

    file = CheckpointStore(tmp_path / "store").contig("c1")
    join_records.save_join(file, identity, record)
    # An overflowed log and a tie census publish no probe; a complete log does.
    overflowed = NearestLog(limit=1)
    for key, value in logs[0].entries.items():
        overflowed.record(key, value)
    assert overflowed.overflow and join_replay.probe_payload(task, record, identity, [overflowed]) is None
    census_task = _task(panels, scoring, census=lambda item: None)
    assert join_replay.probe_payload(census_task, record, identity, logs) is None
    assert join_replay.find_replay(file, census_task, graded) is None
    payload = join_replay.probe_payload(task, record, identity, logs)
    assert payload is not None and join_replay.publish_probe(file, graded, payload)
    assert not join_replay.publish_probe(file, graded, payload)  # the same join is probed once
    assert join_replay.find_replay(file, _task(_nudged(panels), scoring), graded) is not None
    assert join_replay.find_replay(file, _task(tuple(forced), scoring), graded) is None
    # At most PROBE_SLOTS recorded joins per probability-free identity.
    for slot in range(1, join_replay.PROBE_SLOTS + 2):
        join_replay.publish_probe(file, graded, dict(payload, join=f"other-join-{slot}"))
    assert len(file.keys(join_replay.PROBES + graded)) == join_replay.PROBE_SLOTS
    # The later slots name joins that were never published: the recorded one is still found behind them.
    assert join_replay.find_replay(file, _task(_nudged(panels), scoring), graded) is not None

    # A probe is trusted only as the publication its key and its named join derive, at the current schema.
    other = CheckpointStore(tmp_path / "other").contig("c1")
    join_records.save_join(other, identity, record)
    publish(other, join_replay.PROBES + graded + "/0", "not-the-probe-identity", payload)
    join_records.save_join(other, "older-join", record)
    stale = dict(payload, schema=join_replay.PROBE_SCHEMA - 1, join="older-join")
    publish(other, join_replay.PROBES + graded + "/1", join_replay._probe_identity(graded, "older-join"), stale)
    assert join_replay.find_replay(other, _task(_nudged(panels), scoring), graded) is None
    assert join_replay.find_replay(other, task, None) is None
    assert join_replay.publish_probe(other, graded, payload)  # the next free slot
    assert join_replay.find_replay(other, _task(_nudged(panels), scoring), graded) is not None


@pytest.mark.method_unit("aj36")
def test_a_join_that_asked_nothing_replays_on_any_probability_change(tmp_path):
    """The no-question case: with no nearest-row question recorded, equal grades alone make the batch the recorded
    search."""
    panels, scoring = _batch()
    task = _task(panels, scoring)
    identity, graded = _identities(task, scoring)
    record = run_batch(task, scoring, None)
    file = CheckpointStore(tmp_path / "store").contig("c1")
    join_records.save_join(file, identity, record)
    payload = join_replay.probe_payload(task, record, identity, [NearestLog()])
    assert payload is not None and len(payload["searches"][0]["block"]) == 0
    assert payload["searches"][0]["questions"] == 0
    assert join_replay.publish_probe(file, graded, payload)
    found = join_replay.find_replay(file, _task(_nudged(panels, scale=4e-4), scoring), graded)
    assert found is not None
    assert_array_equal(found.rows, record.rows)


@pytest.mark.method_unit("aj36")
def test_resumed_join_publishes_no_probe_and_a_probed_join_resumes_by_key(tmp_path, monkeypatch):
    panels, scoring = _batch()
    task = _task(panels, scoring)
    identity, graded = _identities(task, scoring)
    logs: list[NearestLog] = []
    record = run_batch(task, scoring, None, nearest_logs=logs)
    calls = []

    def execute(task_, scoring_, cores, progress, cohort=None, plain=None, nearest_logs=None):
        calls.append(progress)
        if nearest_logs is not None:
            nearest_logs.extend(logs)
        progress.restored = 1 if resumed else 0  # what UnitProgress counts when it restores a snapshot
        return record

    monkeypatch.setattr(levels, "_execute", execute)
    resumed = True
    interrupted = CheckpointStore(tmp_path / "resumed").contig("c1")
    scope = records.RecordCapability(interrupted, "assembly/l1", "synthetic-operation")
    levels.execute_join(task, scoring, scope, identity, graded_identity=graded)
    assert join_records.load_join(interrupted, identity, index=0) is not None
    assert interrupted.keys(join_replay.PROBES) == ()

    resumed = False
    clean = CheckpointStore(tmp_path / "clean").contig("c1")
    scope = records.RecordCapability(clean, "assembly/l1", "synthetic-operation")
    levels.execute_join(task, scoring, scope, identity, graded_identity=graded)
    assert len(clean.keys(join_replay.PROBES)) == 1
    # The published join is found by its key without running anything again.
    before = len(calls)
    again = levels.execute_join(task, scoring, scope, identity, graded_identity=graded)
    assert len(calls) == before
    assert_array_equal(again.rows, record.rows)


@pytest.mark.method_unit("aj36")
def test_branch_partition_must_repeat_for_a_replay():
    panels, scoring = _batch(blocks=3)
    components = identity_components(panels)
    twin = tuple(replace(c, rows=c.rows[[1, 0, 2, 3]]) if i == 0 else c for i, c in enumerate(components))
    task = join_task(
        components, panels, np.arange(len(scoring)), join_settings(level_one=True),
        branches=(components, twin, components),
    )
    partition, first = hierarchy_batch.branch_views(task)
    assert partition == [0, 1, 0] and first == [0, 1]
    assert hierarchy_batch.branch_views(replace(task, branches=())) == ([0], [0])
    empty = NearestLog().encode()
    assert probability_replay_agrees(task, [0, 1, 0], [empty, empty])
    assert not probability_replay_agrees(task, [0, 1, 2], [empty, empty, empty])
    assert not probability_replay_agrees(task, [0, 0, 0], [empty])
    # One checker serves every recorded probe of a batch: the partition is computed once.
    views = []
    original = hierarchy_batch.branch_views
    checker = hierarchy_batch.ProbabilityReplay(task)
    hierarchy_batch.branch_views = lambda item: views.append(item) or original(item)
    try:
        assert checker.agrees([0, 1, 0], [empty, empty]) and not checker.agrees([0, 1, 2], [empty] * 3)
        assert checker.agrees([0, 1, 0], [empty, empty])
    finally:
        hierarchy_batch.branch_views = original
    assert len(views) == 1


# ----------------------------------------------------------------------------- 4. the gate's checkpoint segment


def _gate_inputs(rng, rows, length, samples):
    coded = rng.integers(0, 2, size=(rows, length), dtype=np.int16)
    coded[0, 7::53] = -3
    coded[1, 7::53] = -3
    kept = np.ones(length, dtype=np.bool_)
    kept[100:108] = False
    partial = np.any(coded < 0, axis=0)
    labels = rng.integers(0, rows, size=(samples, 2))
    dosage = np.maximum(coded, 0)[labels[:, 0]] + np.maximum(coded, 0)[labels[:, 1]]
    evidence = genotype_scoring(dosage, strength=0.9)
    evidence[0, 20:40] = 1.0  # uninformative cells: active sites differ between samples
    hazards = rng.uniform(1e-4, 5e-3, size=length)
    hazards[0] = 0.0
    return evidence, np.arange(length, dtype=np.int64), kept, partial, hazards, coded


@pytest.mark.method_unit("aj37")
def test_diploid_forward_backward_does_not_depend_on_the_checkpoint_segment():
    rng = np.random.default_rng(4533)
    rows, length, samples = 5, 700, 9
    evidence, columns, kept, partial, hazards, coded = _gate_inputs(rng, rows, length, samples)
    tested = np.arange(rows, dtype=np.int64)
    starts, sizes, total, unknown = founder_gate._canonicalize_latents_kernel(coded, coded, kept, True)
    channels = 3 if unknown else 2

    def statistics(step):
        out = (
            np.zeros((rows, length)), np.zeros((rows, length)), np.zeros((rows, channels, length)),
            np.zeros((rows, max(1, int(total)))),
        )
        founder_gate._fb_diploid_accum_kernel(
            evidence, columns, kept, partial, hazards, coded, tested, 0, rows, starts, sizes, bool(unknown), 1e-12,
            4, *out, step,
        )
        return out

    def read(values):
        """The cells a reader may use: the unknown-allele channel exists only at sites where some row is unknown
        (elsewhere the kernel leaves whatever its last partial site wrote, and _e_null_entry and the deletion
        bound never read it)."""
        carriers, own, slots, latent = values
        return carriers, own, slots[:, :2], slots[:, 2][:, partial], latent

    assert unknown and partial.any()
    reference = read(statistics(0))  # max(CHECKPOINT_STEP, isqrt(L)) = 256: three segments
    assert float(reference[0].sum()) > 0.0
    for step in (founder_gate.CHECKPOINT_STEP, 300, 699, length, 2 * length):
        for got, want in zip(read(statistics(step)), reference, strict=True):
            # Every rebuilt forward state repeats the first sweep's arithmetic, and the reduction over samples is
            # per site: equal by construction. The tolerance only avoids a last-bit pin (AGENTS 2.6).
            assert_allclose(got, want, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("aj37")
@pytest.mark.parametrize(
    ("rows", "length", "samples", "workers"),
    [(4, 100, 12, 1), (9, 1825, 116, 1), (9, 1825, 116, 16), (31, 2000, 200, 1), (31, 2000, 200, 16),
     (31, 100_000, 1000, 76), (12, 15_000, 116, 4)],
)
def test_checkpoint_segment_stays_inside_the_published_gate_memory(rows, length, samples, workers):
    states = rows * (rows + 1) // 2
    starts = np.zeros(length, dtype=np.int64)
    base = max(founder_gate.CHECKPOINT_STEP, math.isqrt(length))
    for tests, channels in ((1, 2), (1, 3), (rows, 3)):
        step, batch = founder_gate._fb_checkpoint_step(length, rows, samples, tests, channels, workers, starts, 0)
        assert base <= step <= max(base, length)
        # The sample batch (the grouping of the reduction over samples) is the reference one.
        segments = max(1, (length + base - 1) // base)
        reference = founder_gate._fb_sample_bytes(states, segments, base, tests, channels, 0)
        limit = max(1, min(samples, max(workers, founder_gate.SAMPLE_BATCH)))
        assert batch == max(1, min(limit, founder_gate._BATCH_BUF_BUDGET // reference))
        # Live arrays of the backward sweep at this segment: a worker's forward states, active sites and
        # transition probabilities, and each batch sample's checkpoints, backward vector and accumulation strips.
        team = min(workers, batch)
        live = team * (8 * states + 12) * min(step, length) + batch * founder_gate._fb_sample_bytes(
            states, max(1, (length + step - 1) // step), min(step, length), tests, channels, 0
        )
        assert live <= founder_gate.working_bytes(length, rows, workers, samples)
    # One tested row of a level-one batch is rebuilt in a single segment on one thread, up to K = 30.
    if workers == 1 and length <= 2000:
        assert founder_gate._fb_checkpoint_step(length, rows, samples, 1, 3, workers, starts, 0)[0] == max(base, length)


@pytest.mark.method_unit("aj37")
def test_gate_evidence_is_unchanged_by_the_wider_segment(monkeypatch):
    rng = np.random.default_rng(4534)
    rows, length, samples = 6, 900, 20
    evidence, columns, kept, partial, hazards, coded = _gate_inputs(rng, rows, length, samples)
    arguments = (
        evidence, columns, kept, partial, hazards, coded, np.arange(rows), coded, True, 1e-10, 2,
    )
    steps = []
    kernel = founder_gate._fb_diploid_accum_kernel

    def spy(*values):
        steps.append(values[18])
        return kernel(*values)

    monkeypatch.setattr(founder_gate, "_fb_diploid_accum_kernel", spy)
    wide = founder_gate.mosaic_evidence_components(*arguments)
    # Every row tested on two threads: wider than the reference segment, as far as the published memory allows.
    assert steps and founder_gate.CHECKPOINT_STEP < min(steps) <= max(steps) <= length
    choose = founder_gate._fb_checkpoint_step

    def reference_step(length_, rows_, samples_, tests, channels, workers, starts, total):
        batch = choose(length_, rows_, samples_, tests, channels, workers, starts, total)[1]
        return max(founder_gate.CHECKPOINT_STEP, math.isqrt(length_)), batch

    monkeypatch.setattr(founder_gate, "_fb_checkpoint_step", reference_step)
    steps.clear()
    narrow = founder_gate.mosaic_evidence_components(*arguments)
    assert set(steps) == {founder_gate.CHECKPOINT_STEP}
    # Equal by construction (see the kernel test); the tolerance avoids a last-bit pin.
    assert_allclose(wide[0], narrow[0], rtol=1e-9, atol=1e-10)
    assert_allclose(wide[1], narrow[1], rtol=1e-9, atol=1e-10)
