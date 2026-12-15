"""Leaf task wrappers for report timing lookup and worker-budgeted formatting.

Kept separate from interface.run so report receipts and worker preloads never pull the
full application orchestration closure.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..contracts.recombination import RecombinationMap
    from ..results.reader import Results

_RECORD_FILE_CACHE: dict[
    tuple[str, tuple[int, int], tuple[int, int] | None],
    tuple[frozenset[str], dict[str, dict[str, float]]],
] = {}
_RECORD_FILE_CACHE_LOCK = threading.Lock()


def _map_output(function, items):
    """Supply formatters an ordered map bounded by this task's live CPU claim."""
    from ..engine.cpu import current_budget

    return current_budget().thread_map(function, items, label="independent output writers")


def _record_complete_seconds(path: Path) -> tuple[frozenset[str], dict[str, dict[str, float]]]:
    """Parse completed per-contig task wall_seconds from one invocation record, cached by file stats."""
    from ..engine.records import record_tasks, task_log_path

    st = path.stat()
    json_sig = (st.st_size, st.st_mtime_ns)
    tasks_path = task_log_path(path)
    try:
        tst = tasks_path.stat()
        tasks_sig: tuple[int, int] | None = (tst.st_size, tst.st_mtime_ns)
    except OSError:
        tasks_sig = None
    cache_key = (str(path), json_sig, tasks_sig)
    with _RECORD_FILE_CACHE_LOCK:
        cached = _RECORD_FILE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    record = json.loads(path.read_text())
    excluded = frozenset(record.get("config", {}).get("run", {}).get("exclude_contigs", ()))
    by_stage: dict[str, dict[str, float]] = {}
    for task in record_tasks(path, record):
        if task.get("state") in {"failed", "deferred", "expanded"}:
            continue
        key = task["key"]
        if key.get("unit") == "contig":
            value = task.get("wall_seconds")
            if isinstance(value, (float, int)) and not isinstance(value, bool):
                by_stage.setdefault(key["stage"], {})[key["scope"]] = float(value)
    result = (excluded, by_stage)
    with _RECORD_FILE_CACHE_LOCK:
        if len(_RECORD_FILE_CACHE) >= 256:
            _RECORD_FILE_CACHE.clear()
        _RECORD_FILE_CACHE[cache_key] = result
    return result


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
