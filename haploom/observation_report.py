"""Ordered depth and map summaries from immutable public checkpoints."""

import csv
import hashlib
import io
import json
import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from . import records
from .resources import _Replies, _workers, _workload

_PAIRS = ("missing_pairs", "partial_pairs", "zero_pairs")
_MAP = ("span_morgans", "zero_intervals", "fallback_bp")
_DROPS = ("dropped_not_snp", "dropped_multiallelic", "dropped_duplicate")
_TABLES = {
    "contigs.tsv": ("contig", "sites", *_PAIRS, *_MAP, *_DROPS),
    "samples.tsv": ("sample", "sites", *_PAIRS, "positive_pairs"),
    "sites.tsv": ("contig", "position_bp", "ref", "alt", "samples", *_PAIRS, "positive_pairs"),
}
_DONE = "observations.done.json"
_PENDING = "observations.pending.json"
# Interpreting the scan for one standard tile took 80 ms, versus 347 ms
# to load a cached dispatcher in a fresh process. The calculation is shared.
_DIRECT_SHAPE = records._ROWS, records._COLS


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(products):
    inputs = [[name, key] for name, (_, key) in products.items()]
    code = [_digest(Path(module)) for module in (__file__, records.__file__)]
    return dict(inputs=inputs, code=code)


def _previous(root, identity):
    """A known receipt owns these names even if code or selection changed."""
    owned = False
    previous = {}
    for name in (_PENDING, _DONE):
        path = root / name
        if path.is_symlink():
            raise FileExistsError(f"unexpected report link {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except ValueError as exc:
            raise FileExistsError(f"unrecognized report receipt {path}") from exc
        if (not isinstance(data, dict) or data.get("kind") != "haploom-observations"
                or not isinstance(data.get("files"), dict) or data["files"].keys() != _TABLES.keys()):
            raise FileExistsError(f"unrecognized report receipt {path}")
        if not owned and data.get("identity") == identity and isinstance(data.get("contigs"), dict):
            if list(data["contigs"]) == [key for key, _ in identity["inputs"]]:
                previous = data
        owned = True
    for name in _TABLES:
        path = root / name
        if path.is_symlink() or path.exists() and (not owned or not path.is_file()):
            raise FileExistsError(f"unowned report destination {path}")
    return previous


def _intact(root, receipt):
    intact = {}
    for name, expected in receipt.get("files", {}).items():
        path = root / name
        try:
            if path.is_file() and _digest(path) == expected:
                intact[name] = expected
        except FileNotFoundError:
            pass
    return intact


def pair_flags(ref, alt):
    """Return missing, partial and observed-zero flags for scalar or array AD."""
    a, b = ref < 0, alt < 0
    return a & b, a ^ b, (ref == 0) & (alt == 0)


def _pair_totals(n, missing, partial, zero):
    """The remaining pairs are fully observed with at least one read."""
    return n, missing, partial, zero, n - missing - partial - zero


def _decimal(buf, k, number):
    """Write one nonnegative integer to a checked-size byte buffer."""
    if number < 0:
        raise ValueError("expected a nonnegative marker coordinate or pair count")
    start = k
    while True:
        buf[k] = 48 + number % 10
        k += 1
        number //= 10
        if not number:
            break
    end = k - 1
    while start < end:
        buf[start], buf[end] = buf[end], buf[start]
        start += 1
        end -= 1
    return k


def _scan(ad, row, counts, columns, prefix, buf):
    """Reduce both axes in one pass and render once after the last sample."""
    n = counts.shape[1]
    for i in range(len(ad)):
        missing = partial = zero = 0
        for j in range(ad.shape[1]):
            both, one, empty = pair_flags(ad[i, j, 0], ad[i, j, 1])
            missing += both
            partial += one
            zero += empty
            columns[3, j] += both
            columns[4, j] += one
            columns[5, j] += empty
        counts[0, row + i] = missing
        counts[1, row + i] = partial
        counts[2, row + i] = zero
    if row + len(ad) != n or not len(buf):
        return 0
    k = 0
    for j in range(ad.shape[1]):
        for byte in prefix:
            buf[k] = byte
            k += 1
        k = _decimal(buf, k, columns[0, j])
        for base in (columns[1, j], columns[2, j]):
            buf[k], buf[k + 1] = 9, base
            k += 2
        m, p, z = columns[3, j], columns[4, j], columns[5, j]
        for number in _pair_totals(n, m, p, z):
            buf[k] = 9
            k = _decimal(buf, k + 1, number)
        buf[k] = 10
        k += 1
    return k


@cache
def _kernel():
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(pair_flags)
    register_jitable(_pair_totals)
    register_jitable(_decimal)
    return njit(cache=True, nogil=True)(_scan)


def _rows(name, axis, batches, counts, scan, render_sites):
    columns = np.zeros((6, len(axis)), dtype=np.int64)
    prefix = b""
    if render_sites:
        # Quote the repeated identifier once. Bases are single ASCII A, C, G or T.
        stream = io.StringIO()
        csv.writer(stream, delimiter="\t", lineterminator="\n").writerow((name, ""))
        prefix = stream.getvalue()[:-1].encode()
        columns[0] = axis["positions_bp"]
        columns[1] = axis["ref"].view(np.uint8)
        columns[2] = axis["alt"].view(np.uint8)
    prefix = np.frombuffer(prefix, dtype=np.uint8)
    # Six nonnegative int64 fields (at most 19 digits each), two bases,
    # seven further tabs and a newline fit in 128 bytes after the prefix.
    buf = np.empty(len(axis) * (len(prefix) + 128) if render_sites else 0, dtype=np.uint8)
    row = 0
    for ad in batches:
        used = scan(ad, row, counts, columns, prefix, buf)
        row += len(ad)
    return buf[:used].tobytes().decode()


def summary(sites=0):
    return dict(sites=sites, **dict.fromkeys(_PAIRS, 0), span_morgans=0., zero_intervals=0, fallback_bp=0)


def gap_totals(intervals, fallback):
    with np.errstate(over="ignore"):
        span = float(intervals.sum())
    return span, int(np.count_nonzero(intervals == 0)), int(fallback.sum())


def add_summary(row, name, pairs, gaps):
    for key, value in zip((*_PAIRS, *_MAP), (*pairs, *gaps), strict=True):
        row[key] += value
    if not math.isfinite(row["span_morgans"]):
        raise ValueError(f"{name}: total map span outside binary64 range")


def _tile(reader, i, verify, render):
    if verify:
        reader.verify(tile=i)
        return
    first, axis, batches = reader.tile(i)
    counts = np.empty((3, len(reader.samples)), dtype=np.int64)
    text = _rows(reader.contig, axis, batches, counts, *render)

    # Include the gap crossing this tile's left edge exactly once.
    gaps = axis[int(first == 0):]
    return counts, gap_totals(gaps["intervals_morgans"], gaps["fallback_bp"]), text


def _batch(reader, start, stop, verify, render):
    return [_tile(reader, i, verify, render) for i in range(start, stop)]


def _ordered(products, plans, client, verify, render_sites):
    """At most one unconsumed reply per admitted slot, across all contigs."""
    with ExitStack() as owners, _workers(client, ThreadPoolExecutor(client.maximum)) as pool:
        names = iter(products)
        name = next(names, None)
        samples = reader = None
        pending = deque()
        replies = _Replies(client, timed=True)
        deadline = monotonic() + client.timeout
        while name is not None or pending:
            while name is not None and len(pending) < client.maximum:
                needed, size = plans[name]
                held = needed if reader is None else 0
                if not client.take(size + held):
                    break
                if reader is None:
                    # Parse only after the index and first tile both fit.
                    live = ExitStack()
                    owners.callback(live.close)
                    reader = live.enter_context(records.observation_reader(*products[name], index_bytes=needed))
                    if samples is None:
                        samples = reader.samples
                    if reader.contig != name or reader.samples != samples:
                        raise ValueError(f"observation axes mismatch for {name}")
                    i = 0
                    # Reuse took only ~0.13 ms CPU per tile. Share its grant
                    # and future across adjacent tiles. Keep fresh pending
                    # results within 1 MiB of the existing tile allowance.
                    batch = min(32, max(1, reader.tile_count // 2))
                    if not verify:
                        reply = 24 * len(samples) + 512 * (128 + len(name.encode()))
                        batch = min(batch, 8, max(1, (1 << 20) // reply))
                future = None
                stop = min(i + batch, reader.tile_count)
                if reader.tile_count:
                    future = replies.submit(pool, _batch, reader, i, stop, verify, render_sites)
                i = stop
                close = live if i >= reader.tile_count else None
                pending.append((reader, future, size, held, close, needed))
                del future
                if close:
                    name = next(names, None)
                    reader = None
            if pending:
                client.clear_request()
                yield from _consume(pending, client, replies)
                deadline = monotonic() + client.timeout
            elif name is not None:
                client.wait_for_slot(deadline)


def _consume(pending, client, replies):
    reader, future, size, held, close, needed = pending.popleft()
    results = (None,) if future is None else replies.result(future)
    # The caller must not keep this index alive after its grant is
    # returned, even during an empty or verification-only iteration.
    for result in results:
        yield reader.contig, reader.samples, reader.sites, reader.dropped, result
    del results, result, future
    client.release(size + held, keep=bool(held))
    if held:
        client.retired(size)
    if close:
        close.close()
        client.retired(needed)


def _collect(products, plans, client, files, prior, compile_scan):
    verify = not files
    scan = _scan
    if not verify and compile_scan:
        from .kernels import prepare

        prepare("observation-report", client.node, cpus=client.maximum, timeout_s=client.timeout)
        scan = _kernel()
    render = scan, "sites.tsv" in files
    summaries = {}
    samples = totals = None
    nsites = 0
    for name, ids, sites, dropped, result in _ordered(products, plans, client, verify, render):
        if samples is None:
            samples = ids
            totals = np.zeros((3, len(samples)), dtype=np.int64)
        if verify:
            continue
        if name not in summaries:
            summaries[name] = summary(sites)
            summaries[name].update(zip(_DROPS, dropped, strict=True))
            nsites += sites
        if result is None:
            continue
        counts, metrics, text = result
        totals += counts
        add_summary(summaries[name], name, counts.sum(axis=1).tolist(), metrics)
        if text:
            files["sites.tsv"].write(text)
        del result, counts, text
    if verify:
        return samples, prior["contigs"]
    # All tile leases have drained. Reacquire a CPU for the final two tables.
    with client.setup():
        if "contigs.tsv" in files:
            rows = csv.writer(files["contigs.tsv"], delimiter="\t", lineterminator="\n")
            rows.writerows((name, *row.values()) for name, row in summaries.items())
        if "samples.tsv" in files:
            rows = csv.writer(files["samples.tsv"], delimiter="\t", lineterminator="\n")
            rows.writerows((s, *_pair_totals(nsites, m, p, z))
                           for s, m, p, z in zip(samples, *totals, strict=True))
    return samples, summaries


def _publish(root, stage, receipt, missing):
    # Preserve the intended sibling checksums across an interrupted placement.
    marker = stage / _PENDING
    with marker.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    # Install and sync the recovery receipt before retiring proof of the
    # previous generation. Either rename can fail without losing ownership.
    os.replace(marker, root / _PENDING)
    records._sync_parent(root / _PENDING)
    if (root / _DONE).exists():
        os.replace(root / _DONE, stage / "prior")
    for name in missing:
        os.replace(stage / name, root / name)
    records._sync_parent(root / _PENDING)
    os.replace(root / _PENDING, root / _DONE)
    records._sync_parent(root / _DONE)


def report(products, output, budget, *, threads=None, timeout_s=600):
    """Write or repair three checked TSVs in a dedicated output directory.

    products maps contig to (sealed checkpoint path, bound input ID) in
    desired order. All products share ordered sample IDs. No source or truth
    files are opened. Missing means both depths absent, partial exactly one,
    and zero/positive refer to fully observed pairs. Only the first marker
    lacks a gap. The returned JSON-ready summary includes file counts.
    """
    from .runs import _exclusive

    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    with _exclusive(root, timeout_s):
        return _render(products, root, budget, threads=threads, timeout_s=timeout_s)


def _render(products, root, budget, *, threads=None, timeout_s):
    """The caller owns the report directory for the complete publication."""
    if not products:
        raise ValueError("supply at least one completed observation product")
    width = budget.cpus if threads is None else threads
    with _workload(budget, width, budget.capacity, timeout_s) as client:
        with client.setup():
            # Plan from fixed headers and file sizes. No receipt JSON or
            # chromosome index is materialized before its reservation.
            plans = {}
            count = sites = 0
            for name, (path, _) in products.items():
                index, n, retained = records.index_plan(path)
                count = max(count, n)
                sites += retained
                plans[name] = index, (5 << 20) + 64 * n
            compile_scan = sites > 0 and (count > _DIRECT_SHAPE[0] or sites > _DIRECT_SHAPE[1])
            # Sample totals and identifiers, per-contig summaries, output
            # hashing and receipt parsing coexist with ordered delivery.
            base = (512 << 10) + 256 * count + 4096 * len(plans)
            for path in (root / _DONE, root / _PENDING):
                if path.is_file():
                    base += 12 * path.stat().st_size
            workspace = max(map(sum, plans.values()))
            if base + workspace > client.limit:
                raise MemoryError("insufficient memory for observation report")
        deadline = monotonic() + client.timeout
        while not client.reserve(base, workspace):
            client.wait_for_slot(deadline)
        with client.setup():
            identity = _identity(products)
            previous = _previous(root, identity)
            intact = _intact(root, previous)
        for attempt in range(2):
            with TemporaryDirectory(dir=root) as directory, ExitStack() as opened:
                stage = Path(directory)
                files = {}
                with client.setup():
                    for name, header in _TABLES.items():
                        if name not in intact:
                            files[name] = opened.enter_context((stage / name).open("x", encoding="utf-8", newline=""))
                            files[name].write("\t".join(header) + "\n")
                samples, summaries = _collect(products, plans, client, files, previous, compile_scan)
                with client.setup():
                    if any(not (root / name).is_file() for name in intact):
                        if attempt:
                            raise FileNotFoundError("report files disappeared during collection")
                        intact = _intact(root, previous)
                        continue
                    for stream in files.values():
                        stream.flush()
                        os.fsync(stream.fileno())
                    opened.close()
                    if files or (root / _PENDING).exists() or not (root / _DONE).is_file():
                        checks = intact | {name: _digest(stage / name) for name in files}
                        receipt = dict(kind="haploom-observations", identity=identity, files=checks, contigs=summaries)
                        _publish(root, stage, receipt, files)
                    return dict(files=list(_TABLES), reused=len(intact), written=len(files),
                                samples=list(samples), contigs=summaries)
