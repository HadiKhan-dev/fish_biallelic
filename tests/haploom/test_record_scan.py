"""Physical scan progress and retained marker progress share one commit."""

import os
import weakref
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from haploom import records
from haploom.records import observation_reader, observation_writer, pack_block
from haploom.variants import VariantBlock


def _marker(bp):
    return VariantBlock("x", ("B", "A"), np.array([bp], np.int64), "A", "G",
                        np.array([[[-1, 2]], [[0, 0]]], np.int32), None,
                        np.empty(0, np.float64), np.empty(0, np.int64))


def test_empty_pieces_on_both_sides_of_a_retained_marker(tmp_path):
    path = tmp_path / "x"
    with observation_writer(path, "input") as writer:
        assert (writer.scanned_bp, writer.dropped) == (0, (0, 0, 0))
        writer.scanned(20, (1, 0, 2))  # Excluded records only.
        writer.scanned(40, (0, 2, 0))
        writer.append_packed(pack_block(_marker(27)))
        writer.scanned(60, (2, 1, 3))  # No packet before the final seal.
        with observation_reader(path, partial=True, metadata_only=True) as snapshot:
            assert (snapshot.scanned_bp, snapshot.dropped) == (40, (1, 2, 2))
            writer.finish()
            assert snapshot.scanned_bp == 40 and not snapshot.complete
    with observation_reader(path) as reader:
        assert (reader.scanned_bp, reader.dropped) == (60, (3, 3, 5))
        assert reader.tile_count == reader.sites == 1
        np.testing.assert_array_equal(reader.read("positions_bp"), [27])
    with observation_writer(path, "input") as writer:
        assert writer.resume() == 27
        assert (writer.scanned_bp, writer.dropped) == (60, (3, 3, 5))
        writer.finish()


def test_no_retained_markers_still_have_a_durable_scan_end(tmp_path):
    path = tmp_path / "x"
    assert records.index_plan(path) == (0, 0, 0)
    with observation_writer(path, "input") as writer:
        writer.scanned(18, (1, 4, 2))
        writer.scanned(99, (0, 0, 0))  # An empty query advances the cursor too.
        writer.finish(contig="x", samples=("B", "A"))
    size, samples, sites = records.index_plan(path)
    assert (samples, sites) == (2, 0)
    with observation_reader(path, metadata_only=True) as status:
        assert status.complete and status.committed_bytes == path.stat().st_size
        assert (status.scanned_bp, status.dropped) == (99, (1, 4, 2))
    with observation_reader(path, index_bytes=size) as reader:
        assert (reader.scanned_bp, reader.dropped) == (99, (1, 4, 2))
        assert reader.tile_count == reader.sites == 0
        assert reader.read("ad").shape == (2, 0, 2)
    with observation_writer(path, "input", index_bytes=size) as writer:
        assert writer.resume() is None and writer.complete
        assert (writer.scanned_bp, writer.dropped) == (99, (1, 4, 2))
        writer.finish()


def test_interrupted_group_recovers_one_cursor_and_one_set_of_counts(tmp_path, monkeypatch):
    path = tmp_path / "x"
    # A bounded group here holds one tile. Interrupt after syncing both
    # groups of the suffix but before publishing their shared first flag.
    monkeypatch.setattr(records, "_GROUP", 40)
    sync = os.fdatasync

    def interrupt(fd):
        sync(fd)
        raise InterruptedError

    with observation_writer(path, "input") as writer:
        writer.scanned(50, (1, 2, 3))
        writer.append_packed(pack_block(_marker(11)))
        prefix = path.read_bytes()
        writer.scanned(70, (1, 0, 2))
        writer.scanned(90, (0, 3, 0))
        writer.append_packed(pack_block(_marker(83)), bridge=(0.0, 72), commit=False)
        writer.scanned(120, (2, 0, 0))
        with monkeypatch.context() as patch, pytest.raises(InterruptedError):
            patch.setattr(os, "fdatasync", interrupt)
            writer.append_packed(pack_block(_marker(99)), bridge=(0.0, 16))
    with observation_reader(path, partial=True) as reader:
        assert (reader.sites, reader.scanned_bp, reader.dropped) == (1, 50, (1, 2, 3))
        assert reader.committed_bytes == len(prefix)
        assert records.index_plan(path) == (reader.index_bytes, 2, 1)
    with observation_writer(path, "input") as writer:
        assert writer.resume() == 11
        assert (writer.scanned_bp, writer.dropped) == (50, (1, 2, 3))
        # Retry from 51 with a different first cut, still joining 11 to 83.
        writer.scanned(90, (1, 3, 2))
        writer.append_packed(pack_block(_marker(83)), bridge=(0.0, 72), commit=False)
        writer.scanned(120, (2, 0, 0))
        writer.append_packed(pack_block(_marker(99)), bridge=(0.0, 16), commit=False)
        writer.finish()
    assert path.read_bytes().startswith(prefix)
    with observation_reader(path, index_bytes=records.estimated_index_bytes(path)) as reader:
        assert (reader.sites, reader.scanned_bp, reader.dropped) == (3, 120, (4, 5, 5))
        assert records.index_plan(path) == (reader.index_bytes, 2, 3)
        np.testing.assert_array_equal(reader.read("positions_bp"), [11, 83, 99])
        np.testing.assert_array_equal(reader.read("fallback_bp"), [72, 16])
        np.testing.assert_array_equal(reader.read("ad", samples=[0], sites=[2]), [[[-1, 2]]])


def test_direct_append_and_replay_use_the_marker_end(tmp_path):
    path = tmp_path / "x"
    with observation_writer(path, "input") as writer:
        writer.append(_marker(7))
    with observation_writer(path, "input") as writer:
        writer.append(_marker(7))
        writer.finish()
    with observation_reader(path) as reader:
        assert (reader.scanned_bp, reader.dropped) == (7, (0, 0, 0))


def test_cut_between_frames_of_a_published_batch_is_not_a_resume_point(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "_GROUP", 40)  # One marker tile per physical frame.
    prefix, whole, cut = (tmp_path / name for name in ("prefix", "whole", "cut"))
    packet = pack_block(_marker(11))
    # Measure the cut with a legitimate one-tile commit, independently
    # of the reader's interpretation of the multi-frame batch.
    with observation_writer(prefix, "input") as writer:
        writer.scanned(50, (1, 2, 3))
        writer.append_packed(packet)
    with observation_writer(whole, "input") as writer:
        writer.scanned(50, (1, 2, 3))
        writer.append_packed(packet, commit=False)
        writer.scanned(90, (0, 1, 2))
        writer.append_packed(pack_block(_marker(83)), bridge=(0.0, 72), commit=False)
        writer.finish()
    cut.write_bytes(whole.read_bytes()[:prefix.stat().st_size])
    with observation_reader(prefix, partial=True) as reader:
        assert reader.scanned_bp == 50 and reader.sites == 1
    with observation_reader(whole) as reader:
        assert reader.scanned_bp == 90 and reader.sites == 2
    with pytest.raises(ValueError, match="truncated"):
        records.index_plan(cut)
    with pytest.raises(ValueError, match="truncated"), observation_reader(cut, partial=True, metadata_only=True):
        pytest.fail("counted a partial batch")
    with pytest.raises(ValueError, match="truncated"), observation_writer(cut, "input") as writer:
        writer.resume()


def test_one_site_sample_permutation_avoids_per_batch_searches(tmp_path, monkeypatch):
    n = 10_000
    row = np.arange(n, dtype=np.int32)
    ad = np.stack((row, n - row), axis=1)[:, None, :]
    block = replace(_marker(7), samples=tuple(map(str, range(n))), ad=ad)
    path = tmp_path / "x"
    with observation_writer(path, "input") as writer:
        writer.append(block)
        writer.finish()

    search, check = records.bisect_right, records._checked
    searches, offsets = [], []

    def locate(stops, value):
        searches.append(value)
        return search(stops, value)

    def fetch(fd, entry):
        offsets.append(entry[0])
        return check(fd, entry)

    with observation_reader(path) as reader:
        monkeypatch.setattr(records, "bisect_right", locate)
        monkeypatch.setattr(records, "_checked", fetch)
        reversed_rows = np.arange(n)[::-1]
        np.testing.assert_array_equal(reader.read("ad", samples=reversed_rows), ad[::-1])
        # Only the site axis may need a binary search. Each sample batch,
        # including the last 16 rows, must be decoded exactly once.
        assert len(searches) <= 1
        assert len(offsets) == len(set(offsets)) == (n + records._ROWS - 1) // records._ROWS
        repeated = [-1, 0, 128, -n, 127, 128, -17, 9999, -16]
        np.testing.assert_array_equal(reader.read("ad", samples=repeated), ad[repeated])
        np.testing.assert_array_equal(reader.read("ad", samples=slice(None, None, -31)), ad[::-31])


def _index_refs(reader):
    return tuple(weakref.ref(a) for a in (reader._stops, reader._chunks, reader._chunks.base))


def test_public_reader_releases_index_with_its_grant(tmp_path):
    from haploom import runs
    from haploom.resources import NodeBudget

    job = tmp_path / "job"
    config = Path(__file__).resolve().parents[2] / "docs/examples/observed.toml"
    runs.run(config, output=job, stop_after="evidence", cores=1)
    node = NodeBudget.application(1)
    for name, bp in (("chr1", 10), ("chr2", 5)):
        with runs.observations(job, name, budget=node) as reader:
            refs = _index_refs(reader)
            decoded = reader.block(0, 1)
        # Python retains this name while opening the next chromosome.
        assert reader.contig == name and all(ref() is None for ref in refs)
        assert node.snapshot().reserved_bytes == node.resident_bytes
        np.testing.assert_array_equal(decoded.positions_bp, [bp])


def test_interrupted_partial_reader_releases_index_with_iterator_alive(tmp_path):
    path = tmp_path / "x"
    n = records._ROWS + 1
    marker = _marker(7)
    ad = np.repeat(marker.ad[:1], n, axis=0)
    with observation_writer(path, "input") as writer:
        writer.append(replace(marker, samples=tuple(map(str, range(n))), ad=ad))
    with pytest.raises(InterruptedError), observation_reader(path, partial=True) as reader:
        refs = _index_refs(reader)
        _, markers, batches = reader.tile(0)
        first = next(batches)
        raise InterruptedError
    assert not reader.complete and all(ref() is None for ref in refs)
    np.testing.assert_array_equal(markers["positions_bp"], [7])
    np.testing.assert_array_equal(first, ad[:-1])
    with pytest.raises(ValueError, match="closed"):
        next(batches)
