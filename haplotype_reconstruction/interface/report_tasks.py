"""Leaf task wrappers for report timing lookup and worker-budgeted formatting.

Kept separate from interface.run so report receipts and worker preloads never pull the
full application orchestration closure.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..contracts.recombination import RecombinationMap
    from ..results.reader import Results

_RECORD_FILE_CACHE_MAX = 1024
_RECORD_FILE_CACHE: OrderedDict[
    str,
    tuple[
        tuple[int, int, int, int],
        tuple[int, int, int, int] | None,
        int,
        frozenset[str],
        dict[str, dict[str, float]],
    ],
] = OrderedDict()
_RECORD_FILE_CACHE_LOCK = threading.Lock()
_SKIP_STATES = frozenset({"failed", "deferred", "expanded"})


def _map_output(function, items):
    """Supply formatters an ordered map bounded by this task's live CPU claim."""
    from ..engine.cpu import current_budget

    return current_budget().thread_map(function, items, label="independent output writers")


def _ingest_task_log(tasks_path: Path, start_offset: int, by_stage: dict[str, dict[str, float]]) -> int | None:
    """Stream complete JSONL lines from ``start_offset``, skipping non-contig entries; return next byte offset."""
    consumed = start_offset
    try:
        with tasks_path.open("rb") as handle:
            if start_offset:
                handle.seek(start_offset)
            while True:
                line = handle.readline()
                if not line:
                    break
                next_pos = consumed + len(line)
                if b"contig" in line:
                    try:
                        task = json.loads(line)
                    except json.JSONDecodeError:
                        # Leave a partly written trailing line unconsumed until flushed; re-raise mid-file errors.
                        if handle.read(1):
                            raise
                        break
                    if task.get("state") not in _SKIP_STATES:
                        key = task["key"]
                        if key.get("unit") == "contig":
                            value = task.get("wall_seconds")
                            if isinstance(value, (float, int)) and not isinstance(value, bool):
                                by_stage.setdefault(key["stage"], {})[key["scope"]] = float(value)
                elif not line.endswith(b"\n"):
                    # Wait for newline before advancing past a partial line that could later contain "contig".
                    break
                consumed = next_pos
    except FileNotFoundError:
        by_stage.clear()
        return None
    return consumed


def _record_complete_seconds(path: Path) -> tuple[frozenset[str], dict[str, dict[str, float]]]:
    """Parse completed per-contig task wall_seconds from one invocation record, cached as an incremental LRU (L-32)."""
    from ..engine.records import _require_schema, task_log_path

    st = path.stat()
    json_sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    tasks_path = task_log_path(path)
    try:
        tst = tasks_path.stat()
        tasks_sig: tuple[int, int, int, int] | None = (tst.st_dev, tst.st_ino, tst.st_size, tst.st_mtime_ns)
    except OSError:
        tasks_sig = None
    path_key = str(path)
    with _RECORD_FILE_CACHE_LOCK:
        cached = _RECORD_FILE_CACHE.get(path_key)
        if cached is not None:
            _RECORD_FILE_CACHE.move_to_end(path_key)
    if cached is not None and cached[0] == json_sig:
        if cached[1] == tasks_sig:
            return cached[3], cached[4]
        if (
            cached[1] is not None
            and tasks_sig is not None
            and cached[1][:2] == tasks_sig[:2]
            and tasks_sig[2] >= cached[2]
        ):
            by_stage = {stage: dict(vals) for stage, vals in cached[4].items()}
            consumed_opt = _ingest_task_log(tasks_path, cached[2], by_stage)
            if consumed_opt is None:
                tasks_sig = None
                consumed = 0
            else:
                consumed = consumed_opt
            with _RECORD_FILE_CACHE_LOCK:
                _RECORD_FILE_CACHE[path_key] = (json_sig, tasks_sig, consumed, cached[3], by_stage)
                _RECORD_FILE_CACHE.move_to_end(path_key)
                while len(_RECORD_FILE_CACHE) > _RECORD_FILE_CACHE_MAX:
                    _RECORD_FILE_CACHE.popitem(last=False)
            return cached[3], by_stage
    record = _require_schema(json.loads(path.read_text()), path)
    excluded = frozenset(record.get("config", {}).get("run", {}).get("exclude_contigs", ()))
    by_stage = {}
    consumed_opt = _ingest_task_log(tasks_path, 0, by_stage) if tasks_sig is not None else 0
    if consumed_opt is None:
        tasks_sig = None
        consumed = 0
    else:
        consumed = consumed_opt
    with _RECORD_FILE_CACHE_LOCK:
        _RECORD_FILE_CACHE[path_key] = (json_sig, tasks_sig, consumed, excluded, by_stage)
        _RECORD_FILE_CACHE.move_to_end(path_key)
        while len(_RECORD_FILE_CACHE) > _RECORD_FILE_CACHE_MAX:
            _RECORD_FILE_CACHE.popitem(last=False)
    return excluded, by_stage


def _task_seconds(reader: Results, stage: str) -> dict[str, float]:
    """Read the latest completed contig timings from invocations for the reader's analysis selection."""
    seconds: dict[str, float] = {}
    excluded = frozenset(reader.analysis.excluded)
    for path in sorted((reader.root / "run_records").glob("*.json")):
        rec_excluded, by_stage = _record_complete_seconds(path)
        if rec_excluded != excluded:
            continue
        stage_seconds = by_stage.get(stage)
        if stage_seconds:
            seconds.update(stage_seconds)
    return seconds


def _recombination_contig(
    output: Path,
    reader: Results,
    contig: str,
    *,
    elapsed_seconds: float | None = None,
    lookup_elapsed: bool = True,
) -> tuple[tuple[str, dict[str, Path]], RecombinationMap]:
    """Attach observed task timings from invocation records to recombination's report rows."""
    from ..outputs.reports.recombination import contig_recombination

    if lookup_elapsed:
        elapsed_seconds = _task_seconds(reader, "recombination").get(contig)
    return contig_recombination(output, reader, contig, elapsed_seconds=elapsed_seconds)


def _phase_report(output: Path, reader: Results) -> Path:
    """Format family phase's exact per-contig summaries with measured invocation task times."""
    from ..outputs.reports.tables import write_family_phase

    return write_family_phase(output, reader.phase_summaries(elapsed_seconds=_task_seconds(reader, "phase")))
