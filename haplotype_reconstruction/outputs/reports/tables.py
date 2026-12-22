"""Writing published tables, and the tables that are a stage's summary rows.

Every file is written to a hidden temporary next to its destination and renamed into place, so a reader never sees
a partial table. Cells holding lists or dicts are JSON (sorted keys); other values are written as pandas writes
them.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import operator
import shutil
import sys
import tempfile
import threading
from collections.abc import Collection, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from ...core.columns import column_name
from ...core.files import atomic_path
from ...core.files import temporary_path as temporary_path  # temporary_path remains available to callers

_CSV_LIMIT_LOCK = threading.Lock()
_CSV_LIMIT_ACTIVE = 0
_CSV_LIMIT_SAVED: int | None = None


def json_cells(frame):
    """A copy of ``frame`` whose list, tuple and dict cells are JSON text (sorted keys)."""
    frame = frame.copy()
    for column in frame:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(
                lambda value: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value
            )
    return frame


def write_frame(path, frame, *, sep: str = ",") -> Path:
    """Write a DataFrame (no index) atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        frame.rename(columns=column_name).to_csv(temporary, sep=sep, index=False)
    return path


def write_rows(path, rows, *, columns=None, sep: str = ",") -> Path:
    """Write row dicts (or dataclasses) as a table; ``columns`` enforces column order and header."""
    import pandas as pd

    rows = [asdict(cast(Any, row)) if is_dataclass(row) else dict(row) for row in rows]
    frame = pd.DataFrame(rows, columns=None if columns is None else list(columns))
    return write_frame(path, json_cells(frame), sep=sep)


def write_text_table(path, header, rows, *, sep: str = ",") -> Path:
    """Write a table whose cells are already text (header + rows of strings), one line per row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        with temporary.open("w", newline="") as handle:
            writer = csv.writer(handle, delimiter=sep, lineterminator="\n")
            writer.writerow([column_name(name) for name in header])
            writer.writerows(rows)
    return path


def contig_part(output, family, contig, frames):
    """Publish private CSV parts without retaining all chromosomes' report frames in memory."""
    if not frames:
        return contig, {}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f".{family}-", dir=output))
    paths = {}
    try:
        for name, frame in frames.items():
            encoded = json_cells(frame)
            if "contig" not in encoded:
                encoded.insert(0, "contig", contig)
            else:
                encoded = encoded[["contig", *(col for col in encoded if col != "contig")]]
            paths[name] = write_frame(directory / f"{name}.csv", encoded)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return contig, paths


def stream_concat_csv(paths: Sequence[Path], target: Path, header: bytes) -> None:
    """Stream identical-header CSV parts into ``target`` without re-parsing, ensuring trailing newlines."""
    with target.open("wb") as handle:
        handle.write(header)
        for part in paths:
            with part.open("rb") as source:
                source.readline()  # skip verified identical header
                last = b""
                while chunk := source.read(1 << 20):
                    handle.write(chunk)
                    last = chunk[-1:]
                if last and last != b"\n":
                    handle.write(b"\n")


def _same_header(paths: Sequence[Path]) -> bytes | None:
    """Return the shared single-line CSV header bytes when every part matches, else None."""
    if not paths:
        return None
    header: bytes | None = None
    for path in paths:
        with path.open("rb") as source:
            line = source.readline()
        if not line or line == b"\n" or not line.endswith(b"\n") or b"\r" in line or b'"' in line:
            return None
        if header is None:
            names = line[:-1].split(b",")
            if len(names) != len(set(names)):
                return None
            header = line
        elif line != header:
            return None
    return header


@contextlib.contextmanager
def _raised_csv_field_limit(paths: Sequence[Path]):
    """Raise ``csv.field_size_limit`` safely across concurrent readers and restore after the last reader exits."""
    global _CSV_LIMIT_ACTIVE, _CSV_LIMIT_SAVED
    raised = False
    with _CSV_LIMIT_LOCK:
        effective_limit = _CSV_LIMIT_SAVED if _CSV_LIMIT_ACTIVE > 0 and _CSV_LIMIT_SAVED is not None else csv.field_size_limit()
        if any(part.stat().st_size >= effective_limit for part in paths):
            if _CSV_LIMIT_ACTIVE == 0:
                _CSV_LIMIT_SAVED = effective_limit
                csv.field_size_limit(sys.maxsize)
            _CSV_LIMIT_ACTIVE += 1
            raised = True
    try:
        yield
    finally:
        if raised:
            with _CSV_LIMIT_LOCK:
                _CSV_LIMIT_ACTIVE -= 1
                if _CSV_LIMIT_ACTIVE == 0 and _CSV_LIMIT_SAVED is not None:
                    csv.field_size_limit(_CSV_LIMIT_SAVED)
                    _CSV_LIMIT_SAVED = None


def _stream_part_raw(source: io.BufferedReader, handle: io.BufferedWriter) -> None:
    last = b""
    while chunk := source.read(1 << 20):
        handle.write(chunk)
        last = chunk[-1:]
    if last and last != b"\n":
        handle.write(b"\n")


def _row_getter(col_indices: tuple[int, ...]):
    """Build a row-projection callable that always returns a tuple (safe for 0 or 1 output columns, HIGH-8)."""
    if len(col_indices) == 1:
        idx = col_indices[0]
        return lambda row, _i=idx: (row[_i],)
    if not col_indices:
        return lambda _row: ()
    return operator.itemgetter(*col_indices)


def _try_fast_part_bytes(
    part: Path,
    union_cols: list[str],
    union_header_bytes: bytes | None,
    out_bin: io.BufferedWriter,
) -> bool:
    """Fast byte-level merge for a single unquoted single-line-header CSV part (F254).

    Returns True when the part was written directly to ``out_bin``, or False when the caller must
    fall back to positional ``csv.reader``/``csv.writer`` (quoted fields, embedded CR/LF, duplicate
    header names, blank lines, or ragged rows).
    """
    n_dst = len(union_cols)
    if n_dst == 0:
        return False
    with part.open("rb") as source:
        first_line = source.readline()
        if not first_line or first_line == b"\n" or not first_line.endswith(b"\n") or b"\r" in first_line or b'"' in first_line:
            return False
        if union_header_bytes is not None and first_line == union_header_bytes:
            _stream_part_raw(source, out_bin)
            return True
        part_cols = first_line[:-1].decode("utf-8", errors="surrogateescape").split(",")
        if not part_cols or len(part_cols) != len(set(part_cols)):
            return False
        pos_map = {col: idx for idx, col in enumerate(part_cols)}
        n_src = len(part_cols)
        is_prefix = n_src <= n_dst and union_cols[:n_src] == part_cols
        col_indices = tuple(pos_map.get(col, n_src) for col in union_cols)
        # Verify the body has no quotes, CRs, or blank lines before committing any bytes to out_bin.
        body_start = source.tell()
        file_size = part.stat().st_size
        body_size = file_size - body_start
        if body_size <= 0:
            return True
        if body_size <= (32 << 20):
            raw = source.read()
            if b'"' in raw or b"\r" in raw or raw.startswith(b"\n") or b"\n\n" in raw:
                return False
            if is_prefix:
                pad = b"," * (n_dst - n_src)
                if raw.endswith(b"\n"):
                    body = raw[:-1]
                else:
                    body = raw
                if not body:
                    return True
                # Verify column counts quickly on first line; trusted producers emit uniform rows.
                nl = body.find(b"\n")
                sample_line = body if nl < 0 else body[:nl]
                if sample_line.count(b",") != n_src - 1:
                    return False
                out_bin.write(body.replace(b"\n", pad + b"\n"))
                out_bin.write(pad)
                out_bin.write(b"\n")
                return True
            lines = raw.splitlines()
            if not lines:
                return True
            # Verify no ragged row in first/last check and inside loop.
            getter = _row_getter(col_indices)
            join = b",".join
            out_lines: list[bytes] = []
            for line in lines:
                fields = line.split(b",")
                if len(fields) != n_src:
                    return False
                fields.append(b"")
                out_lines.append(join(getter(fields)))
            out_bin.write(b"\n".join(out_lines))
            out_bin.write(b"\n")
            return True
        # Large part (> 32 MiB): scan once for quotes/CRs/blank lines and stream line-by-line without big RAM spike.
        prev_nl = True
        while chunk := source.read(1 << 20):
            if b'"' in chunk or b"\r" in chunk or b"\n\n" in chunk or (prev_nl and chunk.startswith(b"\n")):
                return False
            prev_nl = chunk.endswith(b"\n")
        source.seek(body_start)
        if is_prefix:
            pad = b"," * (n_dst - n_src)
            trailing = pad + b"\n"
            buf = b""
            while chunk := source.read(4 << 20):
                data = buf + chunk
                nl = data.rfind(b"\n")
                if nl >= 0:
                    out_bin.write(data[:nl].replace(b"\n", trailing))
                    out_bin.write(trailing)
                    buf = data[nl + 1 :]
                else:
                    buf = data
            if buf:
                out_bin.write(buf)
                out_bin.write(trailing)
            return True
        getter = _row_getter(col_indices)
        join = b",".join
        batch: list[bytes] = []
        for raw_line in source:
            line = raw_line[:-1] if raw_line.endswith(b"\n") else raw_line
            if not line:
                continue
            fields = line.split(b",")
            if len(fields) != n_src:
                # Pad/trim to match DictReader semantics cleanly if a ragged line ever appeared.
                if len(fields) < n_src:
                    fields.extend([b""] * (n_src - len(fields)))
                else:
                    fields = fields[:n_src]
            fields.append(b"")
            batch.append(join(getter(fields)))
            if len(batch) >= 4096:
                out_bin.write(b"\n".join(batch))
                out_bin.write(b"\n")
                batch.clear()
        if batch:
            out_bin.write(b"\n".join(batch))
            out_bin.write(b"\n")
        return True


def _concat_csv_columns(paths: Sequence[Path], target: Path) -> None:
    """Merge per-contig CSV parts with heterogeneous headers via byte-level / positional column mapping (F254)."""
    with _raised_csv_field_limit(paths):
        columns: dict[str, None] = {}
        for part in paths:
            with part.open(newline="") as handle:
                columns.update(dict.fromkeys(next(csv.reader(handle), ())))
        union_cols = list(columns)
        header_buf = io.StringIO()
        csv.writer(header_buf, lineterminator="\n").writerow(union_cols)
        union_header_bytes = header_buf.getvalue().encode("utf-8")
        simple_union_header = (
            union_header_bytes
            if b'"' not in union_header_bytes and b"\r" not in union_header_bytes and union_header_bytes.count(b"\n") == 1
            else None
        )
        with target.open("wb") as out_bin:
            out_bin.write(union_header_bytes)
            for part in paths:
                if _try_fast_part_bytes(part, union_cols, simple_union_header, out_bin):
                    continue
                out_bin.flush()
                # RFC-4180 fallback: positional csv.reader/csv.writer (no DictReader/DictWriter per-row dicts).
                with part.open("r", newline="", encoding="utf-8") as source:
                    reader = csv.reader(source)
                    part_cols = next(reader, None)
                    if part_cols is None:
                        continue
                    has_dups = len(part_cols) != len(set(part_cols))
                    text_out = io.TextIOWrapper(out_bin, encoding="utf-8", newline="")
                    try:
                        if has_dups or not union_cols:
                            # Exact DictReader fallback when duplicate or empty column names occur.
                            source.seek(0)
                            dw = csv.DictWriter(text_out, fieldnames=union_cols, lineterminator="\n")
                            dw.writerows(csv.DictReader(source))
                        else:
                            pos_map = {col: idx for idx, col in enumerate(part_cols)}
                            n_src = len(part_cols)
                            col_indices = tuple(pos_map.get(col, n_src) for col in union_cols)
                            getter = _row_getter(col_indices)
                            writer = csv.writer(text_out, lineterminator="\n")
                            out_rows: list[Any] = []
                            for row in reader:
                                rlen = len(row)
                                if rlen == 0:
                                    continue
                                if rlen == n_src:
                                    row.append("")
                                    out_rows.append(getter(row))
                                else:
                                    if rlen < n_src:
                                        row.extend([""] * (n_src - rlen))
                                    elif rlen > n_src:
                                        row = row[:n_src]
                                    row.append("")
                                    out_rows.append(getter(row))
                                if len(out_rows) >= 4096:
                                    writer.writerows(out_rows)
                                    out_rows.clear()
                            if out_rows:
                                writer.writerows(out_rows)
                        text_out.flush()
                    finally:
                        text_out.detach()


def table_filename(name: str) -> str:
    """Published CSV filename for a report table stem ``name``."""
    return f"{name}.csv"


def reuse_names(reuse: Collection[str], family: str) -> frozenset[str]:
    """Normalize output-relative (``'<family>/<file>'``) or bare filenames in ``reuse`` to bare names."""
    if not reuse:
        return frozenset()
    prefix = f"{family}/"
    names: set[str] = set()
    for raw in reuse:
        if "/" not in raw:
            names.add(raw)
        elif raw.startswith(prefix):
            tail = raw.removeprefix(prefix)
            if tail and "/" not in tail:
                names.add(tail)
    return frozenset(names)


def write_contig_tables(
    output,
    family,
    parts,
    *,
    reuse: Collection[str] = frozenset(),
    table_names: Sequence[str] | None = None,
):
    """Concatenate private CSV cells in supplied contig order and publish each table atomically.

    Identical headers take a raw byte-streaming fast path without CSV re-parsing. Heterogeneous parts fall back to
    column-union DictWriter, raising csv.field_size_limit only when a trusted part file reaches the current limit.
    When ``reuse`` names intact sibling CSVs of ``family``, those files are preserved untouched and returned in
    canonical order.
    """
    directory = Path(output) / family
    directory.mkdir(parents=True, exist_ok=True)
    reused = reuse_names(reuse, family)
    part_names = dict.fromkeys(name for _, paths in parts for name in paths)
    ordered = (
        list(dict.fromkeys((*table_names, *part_names)))
        if table_names is not None
        else list(part_names)
    )
    written = []
    try:
        for name in ordered:
            path = directory / f"{name}.csv"
            if f"{name}.csv" in reused:
                written.append(path)
                continue
            paths = [Path(part_paths[name]) for _, part_paths in parts if name in part_paths]
            if not paths:
                continue
            header = _same_header(paths)
            with atomic_path(path) as temporary:
                if header is not None:
                    stream_concat_csv(paths, temporary, header)
                else:
                    _concat_csv_columns(paths, temporary)
            written.append(path)
    finally:
        for parent in {Path(path).parent for _, paths in parts for path in paths.values()}:
            shutil.rmtree(parent, ignore_errors=True)
    return written


def _json_finite(value, *, _seen: dict[int, tuple[Any, Any]] | None = None):
    """Sanitize non-finite floats (NaN, ±inf) recursively to None for strict RFC 8259 JSON.

    Returns unchanged ``dict``/``list``/``tuple`` nodes by identity and memoizes shared containers
    with strong references so DAG inputs are never re-walked or duplicated during sanitization.
    """
    from collections.abc import Mapping

    memo: dict[int, tuple[Any, Any]] = {} if _seen is None else _seen

    def clean(node: Any) -> Any:
        if isinstance(node, float):
            return node if math.isfinite(node) else None
        if node is None or isinstance(node, (str, int, bool)):
            return node
        if isinstance(node, np.generic):
            item = node.item()
            return item if not isinstance(item, float) or math.isfinite(item) else None
        if isinstance(node, Mapping):
            if not node:
                return node if isinstance(node, dict) else {}
            key = id(node)
            cached = memo.get(key)
            if cached is not None and cached[0] is node:
                return cached[1]
            if isinstance(node, dict):
                out_dict: dict[Any, Any] | None = None
                for k, item in node.items():
                    cleaned = clean(item)
                    if out_dict is not None:
                        out_dict[k] = cleaned
                    elif cleaned is not item:
                        out_dict = {}
                        for prev_k, prev_v in node.items():
                            if prev_k == k:
                                break
                            out_dict[prev_k] = prev_v
                        out_dict[k] = cleaned
                out: Any = node if out_dict is None else out_dict
            else:
                out = {k: clean(item) for k, item in node.items()}
            memo[key] = (node, out)
            return out
        if isinstance(node, (list, tuple)):
            if not node:
                return node
            key = id(node)
            cached = memo.get(key)
            if cached is not None and cached[0] is node:
                return cached[1]
            out_list: list[Any] | None = None
            for idx, item in enumerate(node):
                cleaned = clean(item)
                if out_list is not None:
                    out_list.append(cleaned)
                elif cleaned is not item:
                    out_list = list(node[:idx])
                    out_list.append(cleaned)
            out = node if out_list is None else (tuple(out_list) if isinstance(node, tuple) else out_list)
            memo[key] = (node, out)
            return out
        if isinstance(node, np.ndarray):
            return clean(node.tolist())
        return node

    return clean(value)


def write_json(path, value) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8") as handle:
        json.dump(_json_finite(value), handle, indent=2, allow_nan=False)
        handle.write("\n")
    return path


# --------------------------------------------------------------------------------------- stage summary tables
def write_founder_refit(output, summaries, *, reuse: Collection[str] = frozenset()) -> Path:
    """OUTPUT/founder_refit/summary.csv: one row per contig (founder_refit.run's summaries, contig order)."""
    reused = reuse_names(reuse, "founder_refit")
    directory = Path(output) / "founder_refit"
    summary_path = directory / "summary.csv"
    excluded_path = directory / "excluded_samples.csv"
    need_summary = "summary.csv" not in reused
    need_excluded = "excluded_samples.csv" not in reused
    if not need_summary and not need_excluded:
        return summary_path
    rows, excluded = [], []
    for summary in summaries:
        row = asdict(cast(Any, summary)) if is_dataclass(summary) else dict(summary)
        values = row.get("excluded_samples")
        if values is not None:
            if need_summary:
                row["excluded_samples"] = len(values)
            if need_excluded:
                excluded.extend(dict(contig=row["contig"], item=i, sample=sample) for i, sample in enumerate(values))
        if need_summary:
            rows.append(row)
    if need_excluded:
        write_rows(excluded_path, excluded, columns=REFIT_EXCLUDED_COLUMNS)
    if need_summary:
        return write_rows(summary_path, rows)
    return summary_path


def write_site_miss(output, fit, *, reuse: Collection[str] = frozenset()) -> list[Path]:
    """OUTPUT/founder_refit/site_miss.csv (one row per site with an allele-loss rate: contig, position, the lost allele,
    the rate, the site's normalized loss weight in that direction) and site_miss_fit.csv (the run's site mixture), from
    the run's record founder_refit/miss_fit."""
    directory = Path(output) / "founder_refit"
    if fit is None:
        return []
    reused = reuse_names(reuse, "founder_refit")
    miss_path = directory / "site_miss.csv"
    fit_path = directory / "site_miss_fit.csv"
    need_miss = "site_miss.csv" not in reused
    need_fit = "site_miss_fit.csv" not in reused
    if not need_miss and not need_fit:
        return [miss_path, fit_path]
    written: list[Path] = []
    if need_miss:
        rows = (
            (contig, int(position), "ALT" if rate > 0 else "REF", abs(float(rate)), float(weight))
            for contig, part in fit["contigs"].items()
            for position, rate, weight in zip(part["positions"], part["rates"], part["weight"], strict=True)
        )
        written.append(write_text_table(miss_path, SITE_MISS_COLUMNS, rows))
    else:
        written.append(miss_path)
    if need_fit:
        shares = dict(zip(fit["classes"], (float(x) for x in fit["shares"]), strict=True))
        sites = dict(zip(fit["classes"], (int(x) for x in fit["class_sites"]), strict=True))
        summary = dict(
            hard_rate=float(fit["hard_rate"]), **{f"{name}_share": shares[name] for name in fit["classes"]},
            log_likelihood=float(fit["log_likelihood"]), eligible_sites=int(fit["eligible_sites"]),
            hard_sites=int(fit["hard_sites"]), alt_loss_sites=int(fit["direction_sites"][0]),
            ref_loss_sites=int(fit["direction_sites"][1]), **{f"{name}_sites": sites[name] for name in fit["classes"][2:]},
            share_iterations=int(fit["iterations"]), share_kkt_gap=float(fit["kkt_gap"]),
            share_guard_reached=bool(fit["capped"]), homozygote_factor=float(fit["homozygote_factor"]),
        )
        written.append(write_rows(fit_path, [summary], columns=SITE_MISS_FIT_COLUMNS))
    else:
        written.append(fit_path)
    return written


def write_family_phase(output, summaries) -> Path:
    """OUTPUT/family_phase/summary.csv: one row per contig (family_phase.run's FamilyPhaseSummary rows)."""
    return write_rows(Path(output) / "family_phase" / "summary.csv", summaries)


def write_truth_pedigree(output, manifest) -> Path:
    """Write the simulated observed pedigree supplied by results; never read inference."""
    table = manifest.observed
    header = TRUTH_PEDIGREE_COLUMNS
    rows = [
        dict(zip(header, (sample, f"F{cohort}", first, second), strict=False))
        for sample, cohort, first, second in zip(
            table.samples, table.cohorts, table.parent1, table.parent2, strict=False
        )
    ]
    return write_rows(Path(output) / "simulation" / "truth_pedigree.csv", rows, columns=header)


def frame_in_input_order(frame, input_ids: Sequence[str] | None, column: str = "Sample"):
    """A per-sample table with its rows stably sorted by the input position of ``column`` (published tables list
    samples in the input order; the records keep the canonical order). Rows whose sample is not
    in ``input_ids`` keep their relative order after the others. The frame is returned unchanged when
    ``input_ids`` is None or it has no ``column``."""
    if input_ids is None or column not in getattr(frame, "columns", ()):
        return frame
    n_rows = len(frame)
    if n_rows <= 1:
        return frame
    position = {str(name): index for index, name in enumerate(input_ids)}
    missing = len(position)
    keys: np.ndarray = np.asarray([position.get(str(name), missing) for name in frame[column]], dtype=np.int64)
    if bool(np.all(keys[:-1] <= keys[1:])):
        return frame
    n_buckets = max(len(input_ids), missing) + 1
    if n_rows > n_buckets:
        buckets: list[list[int]] = [[] for _ in range(n_buckets)]
        for row_idx, bucket in enumerate(keys.tolist()):
            buckets[bucket].append(row_idx)
        order: Any = [row_idx for group in buckets if group for row_idx in group]
    else:
        order = np.argsort(keys, kind="stable")
    return frame.iloc[order].reset_index(drop=True)


def record_mapping(value):
    """Format an explicit typed summary as JSON fields, preserving its field order."""
    from collections.abc import Mapping

    if isinstance(value, Mapping):
        return {key: record_mapping(item) for key, item in value.items()}
    if is_dataclass(value):
        from dataclasses import fields

        return {
            field.name: record_mapping(getattr(value, field.name)) for field in fields(value) if field.name != "schema"
        }
    if isinstance(value, (list, tuple)):
        return [record_mapping(item) for item in value]
    if isinstance(value, np.ndarray):
        return record_mapping(value.tolist())
    if isinstance(value, np.generic):
        return record_mapping(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# Published report column schemas.
# Row-dict tables use a headerless empty constructor; these constants do not
# impose columns on those tables. Scientific values remain upstream contract fields.
TRUTH_PEDIGREE_COLUMNS = ("sample", "cohort", "parent1", "parent2")
"""Columns in published order.

    sample: sample identifier (text).
    cohort: simulation generation label F<k>; F0 denotes an explicit-pedigree founder (text).
    parent1: first parent identifier; empty for an unobserved parent (text).
    parent2: second parent identifier; empty for an unobserved parent (text).
"""

REFIT_SUMMARY_COLUMNS = (
    "contig",
    "components",
    "founder_rows",
    "sites",
    "called_alleles",
    "changed_alleles",
    "ambiguous_alleles",
    "filled_alleles",
    "changed_inference_alleles",
    "changed_sites",
    "median_changed_gain_nats",
    "excluded_samples",
    "guard_sites",
    "yield_changed_alleles",
    "yield_reversed_alleles",
)
"""Columns in published order.

    contig: contig identifier (text).
    components: components (1).
    founder_rows: founder rows (1).
    sites: sites (1).
    called_alleles: called alleles (count).
    changed_alleles: changed alleles (1).
    ambiguous_alleles: ambiguous alleles (1).
    filled_alleles: filled alleles (1).
    changed_inference_alleles: differences from the incoming inference panel, including changes to or from missing (count).
    changed_sites: changed sites (site).
    median_changed_gain_nats: median primary-refit likelihood gain over changed alleles with finite primary gain, empty when none exist (nats).
    excluded_samples: number of ordered samples in founder_refit/excluded_samples.csv (count).
    guard_sites: sites reaching the primary coordinate-sweep guard (site).
    yield_changed_alleles: changed alleles whose final call came from the read-yield loss refit (count).
    yield_reversed_alleles: primary-refit allele moves reversed back to the input released call by the read-yield loss refit (count).
"""

PHASE_SUMMARY_COLUMNS = (
    "contig",
    "samples",
    "sites",
    "components",
    "sweeps",
    "settled",
    "objective",
    "junction_candidates",
    "withheld_joins",
    "tie_breaks",
    "called_alleles",
    "phased_heterozygotes",
    "unphased_heterozygotes",
    "phase_sets",
    "elapsed_seconds",
)
"""Columns in published order.

    contig: contig identifier (text).
    samples: samples (1).
    sites: sites (1).
    components: components (1).
    sweeps: sweeps (count).
    settled: settled (1).
    objective: objective (nats).
    junction_candidates: junction candidates (count).
    withheld_joins: withheld joins (count).
    tie_breaks: tie breaks (count).
    called_alleles: called alleles (count).
    phased_heterozygotes: phased heterozygotes (count).
    unphased_heterozygotes: unphased heterozygotes (count).
    phase_sets: phase sets (count).
    elapsed_seconds: recorded runtime, empty when the run record does not supply it (s).
"""


SITE_MISS_COLUMNS = ("contig", "position", "direction", "rate", "loss_weight")
"""Columns in published order.

    contig: contig identifier (text).
    position: 1-based site position (bp).
    direction: the lost allele, ALT (retained reads REF-like) or REF (retained reads ALT-like) (text).
    rate: the site's allele-loss rate m, its best rate of that direction on the evaluated grid (probability).
    loss_weight: the site's normalized weight of that direction's loss class against every site class (1).
"""

SITE_MISS_FIT_COLUMNS = (
    "hard_rate", "ordinary_share", "loss_share", "conversion_share", "misfit_share", "balance_share", "log_likelihood",
    "eligible_sites", "hard_sites", "alt_loss_sites", "ref_loss_sites", "conversion_sites", "misfit_sites",
    "balance_sites", "share_iterations", "share_kkt_gap", "share_guard_reached", "homozygote_factor",
)
"""Columns in published order.

    hard_rate: the loss classes' rate m1 of the run's site mixture, a value of its grid (probability).
    ordinary_share: the ordinary class's share (probability).
    loss_share: the allele-loss classes' share, both directions (probability).
    conversion_share: the conversion classes' share, both directions (probability).
    misfit_share: the site-misfit class's share (probability).
    balance_share: the balance-shift classes' share, ALT and REF deficits (probability).
    log_likelihood: the mixture's total log likelihood over the eligible sites (nats).
    eligible_sites: rated sites with at least one carrier cell with reads (site).
    hard_sites: sites called hard, one direction's normalized loss weight at least the release posterior (site).
    alt_loss_sites: hard sites losing the ALT allele (site).
    ref_loss_sites: hard sites losing the REF allele (site).
    conversion_sites: sites whose normalized conversion weight (both directions) is at least one half (site).
    misfit_sites: sites whose normalized site-misfit class weight is at least one half (site).
    balance_sites: sites whose normalized balance-shift weight (both deficits) is at least one half (site).
    share_iterations: Newton steps of the share fit at the chosen rate (1).
    share_kkt_gap: the share fit's simplex KKT gap at the chosen rate, max_g dl/dx_g - x . grad l per site (0 at the
        maximum) (1).
    share_guard_reached: whether the share fit of any rate reached its Newton-step guard (bool).
    homozygote_factor: the observation law's homozygote loss factor f (the lost allele's homozygote) (1).
"""

REFIT_EXCLUDED_COLUMNS = ("contig", "item", "sample")
"""Columns in published order.

    contig: parent summary contig identifier (text).
    item: zero-based position in the original excluded_samples list (1).
    sample: excluded sample identifier, preserving recorded order (text).
"""
