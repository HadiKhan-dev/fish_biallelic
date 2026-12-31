"""Checked, ordered observation summaries without a source BCF or private truth."""

import csv
import io
import json
import os
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from haploom import kernels, observation_report, records, runs
from haploom.observation_report import report
from haploom.records import ObservationReader, observation_reader, observation_writer
from haploom.resources import NodeBudget, _workload
from haploom.variants import VariantBlock

_CPUS = min(2, len(os.sched_getaffinity(0)))
_SAMPLES = ("B", "A")


def _budget():
    return NodeBudget(_CPUS, 64 << 20, resident_bytes=1 << 20)


def _product(root, name, counts, *, samples=_SAMPLES):
    path = root / f"{name}.obs"
    key = f"{name}-working-map"
    with observation_writer(path, key) as writer:
        for i, calls in enumerate(counts):
            block = VariantBlock(name, samples, np.array([1 + 5 * i]), "C", "A",
                                 np.asarray(calls, dtype=np.int32)[:, None, :],
                                 5 * i - 4 if i else None,
                                 np.array([0. if i == 1 else 0.125] if i else [], dtype=np.float64),
                                 np.array([0 if i == 1 else 5] if i else [], dtype=np.int64))
            writer.append(block, commit=False)
        writer.finish(contig=name, samples=samples)
    return path, key


def _inputs(root):
    return {"z": _product(root, "z", [[[-1, -1], [2, 0]], [[0, 0], [-1, 3]], [[1, -1], [0, 0]]]),
            "a": _product(root, "a", [[[0, 5], [0, 0]]]),
            "empty": _product(root, "empty", [])}


def _table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream, delimiter="\t"))


def _stamp(path):
    info = path.stat()
    return info.st_mtime_ns, info.st_ino, path.read_bytes()


def test_manual_counts_order_and_read_only_reuse(tmp_path, monkeypatch):
    products, output, budget = _inputs(tmp_path), tmp_path / "report", _budget()
    originals = [_stamp(p) for p, _ in products.values()]
    result = report(products, output, budget)
    json.dumps(result, allow_nan=False)
    assert result["samples"] == ["B", "A"] and list(result["contigs"]) == ["z", "a", "empty"]
    assert result["written"] == 3 and result["reused"] == 0
    assert result["files"] == ["contigs.tsv", "samples.tsv", "sites.tsv"]
    z = result["contigs"]["z"]
    assert (z["sites"], z["missing_pairs"], z["partial_pairs"], z["zero_pairs"]) == (3, 1, 2, 2)
    # Well below map precision, above last-bit drift from any reduction order.
    assert z["span_morgans"] == pytest.approx(0.125, abs=1e-10, rel=1e-9)
    assert z["fallback_bp"] == 5 and z["zero_intervals"] == 1
    assert result["contigs"]["empty"]["sites"] == 0
    assert _table(output / "samples.tsv") == [
        ["sample", "sites", "missing_pairs", "partial_pairs", "zero_pairs", "positive_pairs"],
        ["B", "4", "1", "1", "1", "1"], ["A", "4", "0", "1", "2", "1"]]
    assert _table(output / "sites.tsv")[1:] == [
        ["z", "1", "C", "A", "2", "1", "0", "0", "1"],
        ["z", "6", "C", "A", "2", "0", "1", "1", "0"],
        ["z", "11", "C", "A", "2", "0", "1", "1", "0"],
        ["a", "1", "C", "A", "2", "0", "0", "1", "1"]]
    saved = {p: _stamp(p) for p in output.iterdir()}
    monkeypatch.setattr(ObservationReader, "tile", lambda *_: pytest.fail("decoded a reusable report"))
    second = report(products, output, budget, threads=1)
    assert second["written"] == 0 and second["reused"] == 3
    assert saved == {p: _stamp(p) for p in output.iterdir()}
    assert originals == [_stamp(p) for p, _ in products.values()]
    assert not budget.snapshot().cpus and budget.snapshot().reserved_bytes == budget.resident_bytes


def test_restore_only_the_missing_or_damaged_sibling(tmp_path):
    products, output, budget = _inputs(tmp_path), tmp_path / "report", _budget()
    report(products, output, budget)
    intact = _stamp(output / "sites.tsv")
    samples, contigs = output / "samples.tsv", output / "contigs.tsv"
    samples.rename(tmp_path / "previous")
    first = report(products, output, budget)
    assert first["written"] == 1 and first["reused"] == 2
    assert samples.read_bytes() == (tmp_path / "previous").read_bytes()
    original = contigs.read_bytes()
    contigs.write_bytes(original.replace(b"z", b"w"))
    second = report(products, output, budget)
    assert second["written"] == 1 and contigs.read_bytes() == original
    assert _stamp(output / "sites.tsv") == intact


@pytest.mark.parametrize("name", ["samples.tsv", "observations.done.json", "observations.pending.json"])
def test_preserve_unowned_collisions(tmp_path, name):
    products, output = _inputs(tmp_path), tmp_path / "report"
    output.mkdir()
    unrelated = output / name
    unrelated.write_text("my unrelated measurements\n")
    saved = _stamp(unrelated)
    with pytest.raises(FileExistsError, match="report"):
        report(products, output, _budget())
    assert set(output.iterdir()) == {unrelated, output / runs._LOCK}
    assert _stamp(unrelated) == saved


def test_failed_receipt_install_during_repair_preserves_sibling_ownership(tmp_path, monkeypatch):
    products, output, budget = _inputs(tmp_path), tmp_path / "report", _budget()
    report(products, output, budget)
    siblings = [output / name for name in ("sites.tsv", "contigs.tsv")]
    stamps = list(map(_stamp, siblings))
    prior = _stamp(output / "observations.done.json")
    (output / "samples.tsv").rename(tmp_path / "missing")
    move = os.replace

    def interrupt(src, dst):
        if Path(dst).name == "observations.pending.json":
            raise InterruptedError
        return move(src, dst)

    with monkeypatch.context() as patch, pytest.raises(InterruptedError):
        patch.setattr(os, "replace", interrupt)
        report(products, output, budget)
    assert _stamp(output / "observations.done.json") == prior
    retry = report(products, output, budget)
    assert retry["written"] == 1 and retry["reused"] == 2
    assert list(map(_stamp, siblings)) == stamps
    assert (output / "samples.tsv").read_bytes() == (tmp_path / "missing").read_bytes()


def test_metadata_waits_for_admission_then_succeeds_with_room(tmp_path, monkeypatch):
    products, output, budget = _inputs(tmp_path), tmp_path / "report", _budget()
    index = records.estimated_index_bytes(products["z"][0])
    baseline = budget.snapshot()
    original = records._checked
    reads = []

    def check(fd, entry):
        usage = budget.snapshot()
        assert index <= usage.reserved_bytes - budget.resident_bytes <= budget.capacity
        reads.append(entry[1])
        return original(fd, entry)

    monkeypatch.setattr(records, "_checked", check)
    with _workload(budget, 1, budget.capacity, 1) as sibling:
        parked = budget.capacity - index // 2
        assert sibling.reserve(parked)
        with pytest.raises(TimeoutError):
            report(products, output, budget, timeout_s=.05)
        assert not reads and set(output.iterdir()) == {output / runs._LOCK}
        assert budget.snapshot().reserved_bytes == baseline.reserved_bytes + parked
        sibling.retired(parked)
    assert report(products, output, budget, timeout_s=5)["written"] == 3
    assert reads and budget.snapshot().reserved_bytes == baseline.reserved_bytes


def test_disappearance_during_collection_and_budgeted_writes(tmp_path, monkeypatch):
    products, output, budget = _inputs(tmp_path), tmp_path / "report", _budget()
    verify, writer = ObservationReader.verify, csv.writer
    tables = set()

    def granted(stream, **options):
        assert budget.snapshot().cpus == 1
        if hasattr(stream, "name"):
            tables.add(Path(stream.name).name)
        return writer(stream, **options)

    def disappear(self, **options):
        if not (tmp_path / "moved").exists():
            (output / "samples.tsv").rename(tmp_path / "moved")
        return verify(self, **options)

    monkeypatch.setattr(csv, "writer", granted)
    report(products, output, budget, threads=1)
    assert tables == {"contigs.tsv", "samples.tsv"}
    monkeypatch.setattr(ObservationReader, "verify", disappear)
    assert report(products, output, budget, threads=1)["reused"] == 2
    assert (tmp_path / "moved").read_bytes() == (output / "samples.tsv").read_bytes()


def test_resume_interrupted_placement_and_keep_first_sibling(tmp_path, monkeypatch):
    products, output, budget = _inputs(tmp_path), tmp_path / "report", _budget()
    move = os.replace

    def interrupt(src, dst):
        if Path(dst).name == "samples.tsv":
            raise InterruptedError
        return move(src, dst)

    with monkeypatch.context() as patch, pytest.raises(InterruptedError):
        patch.setattr(os, "replace", interrupt)
        report(products, output, budget)
    assert not (output / "observations.done.json").exists()
    published = _stamp(output / "contigs.tsv")
    result = report(products, output, budget)
    assert result["written"] == 2 and result["reused"] == 1
    assert (output / "observations.done.json").is_file()
    assert _stamp(output / "contigs.tsv") == published


def test_bind_code_and_order_and_reject_stale_inputs(tmp_path):
    products, output, budget = _inputs(tmp_path), tmp_path / "report", _budget()
    report(products, output, budget)
    done = output / "observations.done.json"
    saved = json.loads(done.read_text())
    saved["identity"]["code"][0] = "different-report"
    done.write_text(json.dumps(saved))
    assert report(products, output, budget)["written"] == 3
    reordered = dict(reversed(products.items()))
    assert report(reordered, output, budget)["reused"] == 0
    assert [row[0] for row in _table(output / "contigs.tsv")[1:]] == list(reordered)
    saved = _stamp(done)
    path, key = products["z"]
    with pytest.raises(ValueError, match="identity"):
        report({"z": (path, key + "new")}, output, budget)
    with pytest.raises(ValueError, match="axes"):
        report({"wrong": (path, key)}, output, budget)
    other = _product(tmp_path, "other", [[[1, 0], [0, 1]]], samples=("A", "B"))
    with pytest.raises(ValueError, match="axes"):
        report({"z": (path, key), "other": other}, output, budget)
    assert _stamp(done) == saved
    with observation_reader(path) as reader:
        position = reader._chunks[0][1][0]
    with path.open("r+b") as file:
        file.seek(position)
        byte = file.read(1)[0]
        file.seek(position)
        file.write(bytes([byte ^ 1]))
    with pytest.raises(ValueError, match="damaged"):
        report(reordered, output, budget)
    assert _stamp(done) == saved and not budget.snapshot().cpus


@pytest.mark.skipif(_CPUS < 2, reason="requires two granted cores")
def test_concurrent_tiles_within_and_across_chromosomes(tmp_path, monkeypatch):
    products, output, budget = _inputs(tmp_path), tmp_path / "report", _budget()
    gate = Barrier(2, timeout=5)
    read = ObservationReader.tile

    def paired(self, i):
        # Both z tiles must launch before either returns. The next pair is
        # the last z tile and the first a tile. No more than two at a time.
        gate.wait()
        usage = budget.snapshot()
        assert usage.cpus == 2 and usage.reserved_bytes <= budget.memory_bytes
        gate.wait()
        return read(self, i)

    monkeypatch.setattr(ObservationReader, "tile", paired)
    assert report(products, output, budget)["written"] == 3


def test_shared_scan_matches_csv_on_large_coordinates_and_real_chunk_boundaries(tmp_path, monkeypatch):
    # Include both an identifier needing TSV quoting and a chromosome
    # whose final tile and final sample batch each contain just one item.
    n, length = 257, 513
    samples = ('f"1', "β\tA", *(f"fish-{i}" for i in range(2, n)))
    chrom = 'x\t"β"'
    bp = np.arange(1, length + 1, dtype=np.int64)
    bp[-3:] = [2**32, 10**18, np.iinfo(np.int64).max]
    rng = np.random.default_rng(62)
    ad = rng.integers(-1, 3, (n, length, 2), dtype=np.int32)
    high = np.iinfo(np.int32).max
    ad[:, :6] = [[-1, -1], [-1, 0], [0, 0], [0, high], [high, -1], [high, high]]
    block = VariantBlock(chrom, samples, bp, "G" * length, "C" * length, ad, None,
                         np.ones(length - 1) / 100, np.zeros(length - 1, np.int64))
    path = tmp_path / "input"
    with observation_writer(path, "source") as writer:
        writer.append(block, commit=False)
        writer.finish()
    products = {chrom: (path, "source")}
    node = _budget()
    direct, native = tmp_path / "direct", tmp_path / "native"
    # Calculate the expected categories independently of pair_flags. A
    # complete zero or positive pair has exactly two observed components.
    seen = np.count_nonzero(ad >= 0, axis=2)
    nonzero = np.any(ad > 0, axis=2)
    masks = seen == 0, seen == 1, (seen == 2) & ~nonzero, (seen == 2) & nonzero
    expected = {}
    for name, axis, labels in (
        ("samples.tsv", 1, ((s, length) for s in samples)),
        ("sites.tsv", 0, ((chrom, int(pos), "G", "C", n) for pos in bp)),
    ):
        totals = [np.count_nonzero(mask, axis=axis) for mask in masks]
        text = io.StringIO()
        csv.writer(text, delimiter="\t", lineterminator="\n").writerows(
            (*label, *counts) for label, *counts in zip(labels, *totals, strict=True))
        expected[name] = text.getvalue().encode()
    with monkeypatch.context() as patch:
        # Interpret the same function for this deliberate cross-tile test.
        patch.setattr(observation_report, "_DIRECT_SHAPE", (n, length))
        patch.setattr(kernels, "prepare", lambda *a, **k: pytest.fail("compiled an interpreted scan"))
        ref = report(products, direct, node, threads=1)
    kernels.prepare("observation-report", node)
    kernel = observation_report._kernel()
    before = dict(kernel.stats.cache_misses)
    result = report(products, native, node)
    assert result["files"] == ref["files"]
    for name in result["files"]:
        # All columns use the same values and order by construction.
        data = (native / name).read_bytes()
        assert data == (direct / name).read_bytes()
        if name in expected:
            assert data.partition(b"\n")[2] == expected[name]
    # Summary-only repair has no site output buffer but must classify
    # identically and leave both intact tables in place.
    sibling = _stamp(native / "sites.tsv")
    (native / "samples.tsv").rename(tmp_path / "previous.tsv")
    assert report(products, native, node, threads=1)["written"] == 1
    assert (native / "samples.tsv").read_bytes() == (tmp_path / "previous.tsv").read_bytes()
    assert _stamp(native / "sites.tsv") == sibling
    assert dict(kernel.stats.cache_misses) == before
    monkeypatch.setattr(kernels, "prepare", lambda *a, **k: pytest.fail("warmed a complete report"))
    assert report(products, native, node)["reused"] == 3


def test_grouped_delivery_and_reuse_visit_each_tile_once(tmp_path, monkeypatch):
    source = _product(tmp_path, "z", [[[1, 1], [-1, 0]]] * 73)
    output, node = tmp_path / "report", _budget()
    deliveries = []
    batch = observation_report._batch

    def trace(reader, start, stop, verify, render):
        deliveries.append((start, stop, verify))
        return batch(reader, start, stop, verify, render)

    monkeypatch.setattr(observation_report, "_batch", trace)
    report({"z": source}, output, node)
    assert report({"z": source}, output, node, threads=1)["reused"] == 3
    for verify in (False, True):
        ranges = [range(a, b) for a, b, reuse in deliveries if reuse == verify]
        assert 1 < len(ranges) < 73
        assert sorted(i for group in ranges for i in group) == list(range(73))
    assert [int(row[1]) for row in _table(output / "sites.tsv")[1:]] == list(range(1, 366, 5))


def test_grant_too_small_is_reported_before_output_publication(tmp_path):
    products, output = _inputs(tmp_path), tmp_path / "report"
    budget = NodeBudget(1, 500, resident_bytes=0)
    with pytest.raises(MemoryError, match="insufficient"):
        report(products, output, budget)
    assert not budget.snapshot().cpus and set(output.iterdir()) == {output / runs._LOCK}

def test_later_report_exception_wakes_the_ordered_consumer(tmp_path, monkeypatch):
    from threading import Event
    from haploom import resources

    if _CPUS < 2:
        pytest.skip("concurrent report readers")
    first, stop = Event(), Event()
    fail = resources._Client.fail

    def notify(client, error):
        stop.set()
        fail(client, error)

    def read(reader, start, *args):
        if not start:
            first.set()
            if not stop.wait(1.5):
                raise RuntimeError("undelivered report failure")
            return []
        assert first.wait(1.)
        raise ValueError("later observation tile")

    monkeypatch.setattr(resources._Client, "fail", notify)
    monkeypatch.setattr(observation_report, "_batch", read)
    source = _product(tmp_path, "z", [[[1, 1], [-1, 0]]] * 10)
    node = _budget()
    with pytest.raises(ValueError, match="later observation tile"):
        report({"z": source}, tmp_path/"fail", node)
    assert stop.is_set() and not node.snapshot().cpus
