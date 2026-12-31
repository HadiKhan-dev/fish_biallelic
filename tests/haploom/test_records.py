"""Lossless observation products, grouped commit and standalone data files."""

import os
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from haploom import records
from haploom.genetic_map import load_map
from haploom.records import observation_reader, observation_writer, pack_block, read_payload, write_payload
from haploom.variants import VariantBlock, read_variants

_THREADS = min(2, len(os.sched_getaffinity(0)))


def _block(start, stop, n=3):
    cols = np.arange(start, stop, dtype=np.int64)
    bp = cols * 3 + 1
    rows = np.arange(n, dtype=np.int32)[:, None]
    counts = (rows + cols[None, :] * 17).astype(np.int32)
    ad = np.stack((counts, counts % 23 - 1), axis=-1)
    # Distinct axes, both zero and positive rates, including boundary gaps.
    gaps = cols[1:] if not start else cols
    return VariantBlock("LG1", tuple(map(str, range(n))), bp, "A" * len(bp), "G" * len(bp), ad,
                        start * 3 - 2 if start else None, (gaps % 7) / 1e7, gaps % 3)


def _same(got, want):
    assert (got.contig, got.samples, got.ref, got.alt, got.previous_bp) == (
        want.contig, want.samples, want.ref, want.alt, want.previous_bp)
    for name in ("positions_bp", "ad", "intervals_morgans", "fallback_bp"):
        a, b = getattr(got, name), getattr(want, name)
        assert a.dtype == b.dtype
        # Exact even for floats, because the comparison is a storage round trip.
        np.testing.assert_array_equal(a, b)


def test_deep_pair_bound_keeps_committed_counts_across_changed_tile_cuts(tmp_path, monkeypatch):
    path = tmp_path/"chrom"
    n = 141
    monkeypatch.setattr(records, "_GROUP", 44)
    full = _block(0, 1538, n)
    # Include the dense limit, one above it, missing AD and int32 extremes.
    full.ad[0, :4] = [[16, 16], [17, 16], [-1, 90], [2147483647, 2147483647]]
    counts = full.ad.astype(np.int64)
    deep = (counts >= 0).all(axis=2) & (counts.sum(axis=2) > 32)
    with observation_writer(path, "A") as writer:
        a = _block(0, 383, n)
        writer.append(replace(a, ad=full.ad[:, :383]))
        writer.append(_block(383, 572, n), commit=False)
    assert records.observation_plan(path)[-1] == deep[:, :383].sum()
    # Replay the prefix on a different boundary, partly inside a tile.
    with observation_writer(path, "A", threads=_THREADS) as writer:
        writer.append(full)
    with observation_writer(path, "A") as writer:
        writer.resume()
        writer.finish()
    assert records.observation_plan(path)[-1] == int(deep.sum())
    with observation_reader(path, metadata_only=True) as reader:
        assert reader.deep_cells == int(deep.sum())
    with observation_reader(path) as reader:
        np.testing.assert_array_equal(reader.read("ad"), full.ad)


def test_actual_input_with_missing_counts_and_different_boundaries(tmp_path):
    source = tmp_path / "cross.vcf"
    source.write_text(
        '##fileformat=VCFv4.3\n##contig=<ID=x>\n'
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">\n'
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tB\tA\n'
        'x\t1\t.\tA\tT\t.\tPASS\t.\tAD\t.,2\t1,0\n'
        'x\t5\t.\tT\tC\t.\tPASS\t.\tAD\t.\t0,0\n'
        'x\t9\t.\tG\tA\t.\tPASS\t.\tAD\t70000,1\t2,.\n')
    working = load_map(None, fallback_cm_per_mb=1.5)
    path = tmp_path / "chrom"
    with observation_writer(path, "inputs") as writer:
        for block in read_variants(source, genetic_map=working, block_sites=1):
            writer.append(block, commit=False)
        writer.finish()
    full, = read_variants(source, genetic_map=working, block_sites=8)
    with observation_reader(path, "inputs") as saved:
        assert saved.samples == ("B", "A") and saved.contig == "x"
        assert saved.sites == 3 and saved.complete
        _same(saved.block(0, 3), full)
        np.testing.assert_array_equal(saved.read("ref", sites=[2, 0, 2]), [b"G", b"A", b"G"])
        np.testing.assert_array_equal(saved.read("alt", sites=slice(None, None, -1)), [b"A", b"C", b"T"])


def test_sample_and_site_windows_are_independent_and_lossless(tmp_path):
    path = tmp_path / "chrom"
    full = _block(0, 1070, 262)
    with observation_writer(path, "in", threads=_THREADS) as writer:
        writer.append(_block(0, 516, 262))
        writer.append(_block(516, 1070, 262))
        writer.finish()
    assert path.stat().st_size < full.ad.nbytes
    with observation_reader(path, threads=_THREADS) as reader:
        _same(reader.block(498, 780), _block(498, 780, 262))
        samples, sites = [261, 0, 128, 128, -2], [1069, 513, 511, 10, -1, 10, 520]
        out = np.empty((5, 7, 2), dtype=np.int32, order="F")
        assert reader.read("ad", samples=samples, sites=sites, out=out) is out
        np.testing.assert_array_equal(out, full.ad[np.ix_(samples, sites)])
        np.testing.assert_array_equal(reader.read("ad", samples=slice(124, 256), sites=sites),
                                      full.ad[124:256][:, sites])
        np.testing.assert_array_equal(reader.read("ad", samples=samples, sites=slice(490, 526)),
                                      full.ad[samples, 490:526])
        assert reader.read("ad", samples=[]).shape == (0, 1070, 2)
        assert reader.read("ad", sites=slice(10, 10)).shape == (262, 0, 2)
        assert reader.block(0, 0).intervals_morgans.shape == (0,)
        with pytest.raises(IndexError):
            reader.read("ad", sites=[-1071])
        with pytest.raises(ValueError, match="writable"):
            reader.read("ad", samples=samples, sites=sites, out=out.astype(float))
        a = reader.read("ad", samples=samples, sites=sites)
    assert not a.flags.writeable
    np.testing.assert_array_equal(a, out)
    with pytest.raises(ValueError, match="closed"):
        reader.read("positions_bp")


def test_group_commit_snapshot_replay_on_new_boundaries(tmp_path):
    path = tmp_path / "chrom"
    with observation_writer(path, "key") as writer:
        with pytest.raises(BlockingIOError), observation_writer(path, "key"):
            pytest.fail("duplicate claim")
        writer.append(_block(0, 4))
        writer.append(_block(4, 10), commit=False)
        with observation_reader(path, partial=True) as earlier:
            assert earlier.sites == 4 and not earlier.complete
            writer.append(_block(10, 12))
            _same(earlier.block(0, 4), _block(0, 4))
            assert earlier.sites == 4
            with observation_reader(path, partial=True) as later:
                assert later.sites == 12 and not later.complete
        writer.append(_block(12, 20), commit=False)
    with pytest.raises(ValueError, match="incomplete"), observation_reader(path):
        pytest.fail("exposed unsealed chromosome")
    with pytest.raises(ValueError, match="identity"), observation_writer(path, "other"):
        pytest.fail("rebound chromosome")
    with observation_writer(path, "key") as writer:
        assert writer.committed == 12
        writer.append(_block(0, 7))
        writer.append(_block(7, 21))
        writer.finish()
    assert list(tmp_path.iterdir()) == [path]
    with observation_reader(path, "key") as reader:
        _same(reader.block(0, 21), _block(0, 21))
    original = path.read_bytes()
    with observation_writer(path, "key") as writer:
        writer.append(_block(0, 21))
        writer.finish()
    with observation_writer(path, "key") as writer, pytest.raises(ValueError, match="changed data"):
        changed = _block(0, 1)
        changed.ad[0, 0, 0] += 1
        writer.append(changed)
    assert path.read_bytes() == original


def test_abandoned_first_group_has_no_observable_prefix(tmp_path):
    path = tmp_path / "chrom"
    with observation_writer(path, "key") as writer:
        writer.append(_block(0, 4), commit=False)
    with pytest.raises(ValueError, match="incomplete"), observation_reader(path, partial=True):
        pytest.fail("read pending data")
    with observation_writer(path, "key") as writer:
        assert writer.resume() is None and not writer.committed
        writer.append(_block(0, 5), commit=False)
        writer.finish()
    with observation_reader(path) as reader:
        _same(reader.block(0, 5), _block(0, 5))


def test_preflight_and_status_skip_the_tile_index(tmp_path, monkeypatch):
    path = tmp_path / "input"
    assert records.estimated_index_bytes(path) == 0
    with observation_writer(path, "key", index_bytes=0) as writer:
        for i in range(128):
            writer.append(_block(i, i + 1, 262), commit=False)
        writer.finish()
    calls = []
    check = records._checked

    def checked(fd, entry):
        calls.append(entry[1])
        return check(fd, entry)

    monkeypatch.setattr(records, "_checked", checked)
    need = records.estimated_index_bytes(path)
    assert records.index_plan(path) == (need, 262, 128)
    assert not calls
    for context in (observation_writer, observation_reader):
        with pytest.raises(MemoryError, match="index"), context(path, "key", index_bytes=need - 1):
            pytest.fail("read beyond reserved metadata")
    assert not calls
    with observation_reader(path, "key", metadata_only=True) as status:
        assert status.sites == 128 and status.complete and status.samples == tuple(map(str, range(262)))
        assert status.committed_bytes == path.stat().st_size
        with pytest.raises(ValueError, match="metadata-only"):
            status.verify()
    assert len(calls) == 1  # Ordered axes only.
    with observation_reader(path, "key", index_bytes=need) as reader:
        assert reader.index_bytes == need and reader.tile_count == 128
        # Four 16-byte entries plus an eight-byte site limit per tile.
        assert calls[-1] == 128 * (4 * 16 + 8)
        _same(reader.block(0, 128), _block(0, 128, 262))


def test_bounded_metadata_rollover_does_not_publish_before_requested_commit(tmp_path, monkeypatch):
    path = tmp_path / "input"
    # Force a physical rollover every two tiny tiles. The publication
    # interval remains entirely controlled by the caller.
    monkeypatch.setattr(records, "_GROUP", 80)
    with observation_writer(path, "key") as writer:
        writer.append(_block(0, 1))
        prefix = records.estimated_index_bytes(path)
        for i in range(1, 10):
            writer.append(_block(i, i + 1), commit=False)
            assert len(writer._tiles) <= 80
        assert writer.committed == 1
        assert records.estimated_index_bytes(path) == prefix
    with observation_reader(path, partial=True, metadata_only=True) as reader:
        assert reader.sites == 1 and not reader.complete
    with observation_writer(path, "key", index_bytes=prefix) as writer:
        assert writer.resume() == 1
        for i in range(1, 10):
            writer.append(_block(i, i + 1), commit=False)
        writer.finish()
    with pytest.raises(MemoryError, match="index"), observation_reader(path, index_bytes=prefix):
        pytest.fail("used stale preflight after a concurrent append")
    with observation_reader(path, index_bytes=records.estimated_index_bytes(path)) as reader:
        _same(reader.block(0, 10), _block(0, 10))
        reader.verify()
    with path.open("rb") as file:
        sizes = [frame[1] for _, frame in records._frames(file, records._OBS)]
    assert sizes == [40, 80, 80, 80, 80, 40]
    assert records.publication_bytes(("B", "A")) >= max(sizes)


def test_repeated_gather_into_buffer_does_not_copy_the_full_result(tmp_path):
    path = tmp_path / "chrom"
    with observation_writer(path, "key") as writer:
        writer.append(_block(0, 2))
        writer.finish()
    out = np.empty((1024, 2048, 2), dtype=np.int32)
    samples = np.tile([2, 0], 512)
    sites = np.tile([0, 1], 1024)
    with observation_reader(path) as reader:
        tracemalloc.start()
        try:
            reader.read("ad", samples=samples, sites=sites, out=out)
            # Leave ample room for codec scratch. A second 16 MiB
            # materialization of this repeated gather would fail.
            assert tracemalloc.get_traced_memory()[1] < out.nbytes // 2
        finally:
            tracemalloc.stop()
    np.testing.assert_array_equal(out[-2:, -2:, 0], [[2, 19], [0, 17]])


def test_verified_indexed_resume_after_last_commit_and_seal(tmp_path):
    path = tmp_path / "chrom"
    with observation_writer(path, "key") as writer:
        assert writer.resume() is None
        writer.append(_block(0, 4))
    prefix = path.read_bytes()
    with observation_writer(path, "key", threads=_THREADS) as writer:
        assert writer.resume() == 10 and writer.sites == 4
        b = _block(4, 526)
        packet = pack_block(replace(b, previous_bp=None, intervals_morgans=b.intervals_morgans[1:],
                                    fallback_bp=b.fallback_bp[1:]), threads=_THREADS)
        assert packet.previous_bp is None and packet.first_bp == 13 and packet.last_bp == 1576
        assert packet.nbytes > 0
        writer.append_packed(packet, bridge=(b.intervals_morgans[0], b.fallback_bp[0]))
    assert path.read_bytes().startswith(prefix)
    with observation_writer(path, "key") as writer:
        assert writer.resume() == 1576 and writer.sites == 526 and not writer.complete
        writer.finish()
    with observation_reader(path) as reader:
        _same(reader.block(0, 526), _block(0, 526))
    original = path.read_bytes()
    with observation_writer(path, "key") as writer:
        assert writer.resume() == 1576 and writer.complete
        writer.finish()
    assert path.read_bytes() == original


def test_synced_but_unpublished_group_is_recoverable(tmp_path, monkeypatch):
    path = tmp_path / "chrom"
    sync = os.fdatasync

    def interrupt(fd):
        sync(fd)
        raise OSError("interrupted after sync")

    with observation_writer(path, "in") as writer:
        writer.append(_block(0, 5))
        with monkeypatch.context() as patch, pytest.raises(OSError, match="after sync"):
            patch.setattr(os, "fdatasync", interrupt)
            writer.append(_block(5, 13))
    with observation_reader(path, partial=True) as reader:
        assert reader.sites == 5
    with observation_writer(path, "in") as writer:
        assert writer.resume() == 13
        writer.append(_block(5, 13))
        writer.finish()
    with observation_reader(path) as reader:
        _same(reader.block(0, 13), _block(0, 13))


def test_selective_decode_and_refusal_of_damaged_committed_chunk(tmp_path):
    path = tmp_path / "chrom"
    with observation_writer(path, "in") as writer:
        writer.append(_block(0, 30, 200))
        writer.finish()
    with observation_reader(path) as reader:
        # Damage the final sample chunk. A coordinate or first-row read
        # should not fetch its data, while full verification must reject it.
        position = reader._chunks[0][-1][0]
    with path.open("r+b") as file:
        file.seek(position)
        byte = file.read(1)[0]
        file.seek(position)
        file.write(bytes([byte ^ 1]))
    with observation_reader(path) as reader:
        np.testing.assert_array_equal(reader.read("ad", samples=[0]), _block(0, 30, 1).ad)
        with pytest.raises(ValueError, match="damaged"):
            reader.read("ad", samples=[199])
        with pytest.raises(ValueError, match="damaged"):
            reader.verify()
    with observation_writer(path, "in") as writer, pytest.raises(ValueError, match="damaged"):
        writer.resume()


def test_named_empty_chromosome(tmp_path):
    path = tmp_path / "chrom"
    with observation_writer(path, "key") as writer:
        writer.finish(contig="LG1", samples=("2", "1"))
    with observation_reader(path) as reader:
        assert reader.sites == 0 and reader.samples == ("2", "1") and reader.complete
        assert reader.block(0, 0).ad.shape == (2, 0, 2)


def test_typed_standalone_file_and_backup(tmp_path):
    current, backup = tmp_path / "latest", tmp_path / "previous"
    a = np.arange(201_000, dtype=">f8").reshape(201, -1).T
    a.flags.writeable = False
    # A non-contiguous view whose element width does not divide a chunk.
    strided = np.arange(1_200_000, dtype=np.uint8).view("V3")[::-2]
    nested = {"maps": (a, [np.zeros((0, 5), dtype=np.uint16), None]), 7: np.array("α"), "strided": strided}
    size = write_payload(current, nested, backup=backup, threads=_THREADS)
    assert size == current.stat().st_size and not backup.exists()
    size = write_payload(current, {"new": True}, backup=backup)
    assert size == current.stat().st_size and read_payload(current, threads=_THREADS) == {"new": True}
    old = read_payload(backup)
    assert old[7].shape == () and old[7].item() == "α"
    assert old["strided"].dtype == strided.dtype and old["strided"].tobytes() == strided.tobytes()
    assert isinstance(old["maps"], tuple) and isinstance(old["maps"][1], list)
    assert old["maps"][1][0].shape == (0, 5) and old["maps"][1][1] is None
    got = old["maps"][0]
    assert got.dtype == a.dtype and got.flags.f_contiguous and not got.flags.writeable
    # Exact comparison by construction, including non-native byte order.
    assert got.tobytes() == a.tobytes()
    with pytest.raises(TypeError):
        write_payload(current, np.array([object()]), backup=backup)
    assert read_payload(current) == {"new": True}
    current.write_bytes(current.read_bytes()[:-1])
    with pytest.raises(ValueError):
        read_payload(current)
    assert read_payload(backup)["maps"][0].tobytes() == a.tobytes()
