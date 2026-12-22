"""Leaf task wrappers for report timing lookup and worker-budgeted formatting.

Kept separate from interface.run so report receipts and worker preloads never pull the
full application orchestration closure.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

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


def _record_complete_seconds(
    path: Path, *, cache_limit: int = _RECORD_FILE_CACHE_MAX
) -> tuple[frozenset[str], dict[str, dict[str, float]]]:
    """Parse completed per-contig task wall_seconds from one invocation record, cached as an incremental LRU (L-32)."""
    from ..engine.records import _require_schema, task_log_path

    limit = max(_RECORD_FILE_CACHE_MAX, cache_limit)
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
                while len(_RECORD_FILE_CACHE) > limit:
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
        while len(_RECORD_FILE_CACHE) > limit:
            _RECORD_FILE_CACHE.popitem(last=False)
    return excluded, by_stage


def _task_seconds(reader: Results, stage: str) -> dict[str, float]:
    """Read the latest completed contig timings from invocations for the reader's analysis selection."""
    seconds: dict[str, float] = {}
    excluded = frozenset(reader.analysis.excluded)
    paths = sorted((reader.root / "run_records").glob("*.json"), reverse=True)
    if not paths:
        return seconds
    cache_limit = max(_RECORD_FILE_CACHE_MAX, len(paths))
    target = getattr(reader, "contigs", None)
    remaining: set[str] | None = set(target) if target else None
    for path in paths:
        rec_excluded, by_stage = _record_complete_seconds(path, cache_limit=cache_limit)
        if rec_excluded != excluded:
            continue
        stage_seconds = by_stage.get(stage)
        if stage_seconds:
            for contig, value in stage_seconds.items():
                if contig not in seconds:
                    seconds[contig] = value
                    if remaining is not None:
                        remaining.discard(contig)
            if remaining is not None and not remaining:
                break
    return seconds


def _single_identity(value: Any) -> str | None:
    """Extract the one publication identity from a resumed string or a live single-identity receipt dict."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and value:
        values = set(value.values())
        if len(values) == 1:
            return next(iter(values))
    return None


def _recombination_contig(
    output: Path,
    reader: Results,
    contig: str,
    recombination: Any = None,
    *,
    elapsed_seconds: float | None = None,
    lookup_elapsed: bool = True,
    reuse: Collection[str] = frozenset(),
) -> tuple[tuple[str, dict[str, Path]], RecombinationMap | None]:
    """Attach observed task timings from invocation records to recombination's report rows."""
    from ..outputs.reports.recombination import contig_recombination
    from ..outputs.reports.tables import reuse_names

    if lookup_elapsed and "summary.csv" not in reuse_names(reuse, "recombination"):
        elapsed_seconds = _task_seconds(reader, "recombination").get(contig)
    return contig_recombination(
        output,
        reader,
        contig,
        elapsed_seconds=elapsed_seconds,
        reuse=reuse,
        recombination_identity=_single_identity(recombination),
    )


def _recombination_report(
    output: Path, parts, *, reader: Results, reuse: Collection[str] = frozenset()
) -> list[Path]:
    """Publish recombination tables and attach latest contig elapsed_seconds once at gather time."""
    from ..outputs.reports.recombination import write_recombination
    from ..outputs.reports.tables import reuse_names

    reused = reuse_names(reuse, "recombination")
    elapsed = _task_seconds(reader, "recombination") if (parts and "summary.csv" not in reused) else None
    return write_recombination(output, parts, elapsed_seconds=elapsed, reuse=reuse)


def _phase_report(output: Path, reader: Results) -> Path:
    """Format family phase's exact per-contig summaries with measured invocation task times."""
    from ..outputs.reports.tables import write_family_phase

    return write_family_phase(output, reader.phase_summaries(elapsed_seconds=_task_seconds(reader, "phase")))


def _pedigree_report(
    output: Path, reader: Results, *, pedigree, contamination, reuse: Collection[str] = frozenset()
) -> list[Path]:
    """Use the graph's checked upstream identities to avoid deriving every contig a second time."""
    from ..outputs.reports.pedigree import write_pedigree
    from ..outputs.reports.quality import contamination_tiers
    from ..outputs.reports.tables import reuse_names

    # A live gather returns its one product receipt. Resumed prerequisites use the identity itself.
    ped_ident = _single_identity(pedigree)
    if ped_ident is None:
        (ped_ident,) = pedigree.values()
    contam_ident = _single_identity(contamination) or contamination
    product, decision = reader._pedigree_report_inputs(ped_ident, contam_ident)
    return write_pedigree(
        output,
        product,
        reader.input_sample_ids,
        contamination=contamination_tiers(decision),
        map_work=_map_output,
        reuse=reuse_names(reuse, "pedigree"),
    )


def _refit_report(
    output: Path,
    reader: Results,
    *,
    refits: Mapping[str, Any],
    miss_fit: Any,
    reuse: Collection[str] = frozenset(),
) -> list[Path]:
    """Use the graph's checked refit and miss_fit identities and skip intact sibling files."""
    from ..outputs.reports.tables import reuse_names, write_founder_refit, write_site_miss

    reused = reuse_names(reuse, "founder_refit")
    directory = Path(output) / "founder_refit"
    summary_path = directory / "summary.csv"
    excluded_path = directory / "excluded_samples.csv"
    if not ({"summary.csv", "excluded_samples.csv"} <= reused):
        identities = {c: ident for c, raw in refits.items() if (ident := _single_identity(raw)) is not None}
        summaries = (
            reader._refit_summaries_by_identities(identities)
            if len(identities) == len(reader.contigs)
            else reader.refit_summaries()
        )
        summary_path = write_founder_refit(output, summaries, reuse=reuse)
        excluded_path = summary_path.with_name("excluded_samples.csv")
    if {"site_miss.csv", "site_miss_fit.csv"} <= reused:
        miss_paths = [directory / "site_miss.csv", directory / "site_miss_fit.csv"]
    else:
        miss_ident = _single_identity(miss_fit)
        need_miss = "site_miss.csv" not in reused
        fit = (
            reader._site_miss_by_identity(miss_ident, include_contigs=need_miss)
            if miss_ident is not None
            else reader.site_miss()
        )
        miss_paths = write_site_miss(output, fit, reuse=reuse)
    return [summary_path, excluded_path, *miss_paths]


def _relatedness_report(
    output: Path, reader: Results, *, relatedness: Any, reuse: Collection[str] = frozenset()
) -> list[Path]:
    """Use the graph's checked relatedness identity and skip intact sibling files."""
    from ..outputs.reports.relatedness import write_relatedness
    from ..outputs.reports.tables import reuse_names

    reused = reuse_names(reuse, "relatedness")
    directory = Path(output) / "relatedness"
    if {"families.csv", "half_sib_links.csv", "summary.json"} <= reused:
        return [directory / "families.csv", directory / "half_sib_links.csv", directory / "summary.json"]
    ident = _single_identity(relatedness)
    product = reader._relatedness_by_identity(ident) if ident is not None else reader.relatedness()
    return [] if product is None else write_relatedness(output, product, reader.input_sample_ids, reuse=reuse)
