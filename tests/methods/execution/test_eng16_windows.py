"""eng-16: checked array windows (store/slices.py).

Spec (docs/methods/execution.md#eng-16): sample/site windows have bytes equal to the corresponding slices of the
decoded array; each needed physical chunk is fully decompressed with the ordinary codec reader and cached by its
decoded size in an LRU of at most CACHE_BYTES (one oversized chunk alone); requested axes, range and stride are
validated; returned arrays own their storage (valid across the next read); a window route matches its resident
route. The physical chunk size is a storage representation constant: it is scaled down here so that windows cross
chunk boundaries on small arrays (values never depend on it).
"""

import numpy as np
import pytest

from haplotype_reconstruction.store import codec, slices
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import open_windows, publish

pytestmark = pytest.mark.method_unit("eng-16")

CHUNK = 4096  # bytes per physical chunk in these tests


@pytest.fixture
def small_chunks(monkeypatch):
    # Arrays from DIRECT bytes up form their own buffer group, split into CHUNK-byte physical chunks.
    monkeypatch.setattr(codec, "_CHUNK_BYTES", CHUNK)
    monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 2048)


def _record(tmp_path, rng, shape=(37, 53, 2)):
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    arrays = {
        "gl": rng.normal(size=shape).astype(np.float32),
        "counts": rng.integers(0, 40, size=shape[:2]).astype(np.int32),
        "flags": rng.random(shape[:2]) < 0.3,
    }
    file.put("evidence", dict(arrays, label="kept"))
    return file, arrays


def _windows(rng, samples, sites, count):
    """Random contiguous sample ranges and increasing column sets (contiguous and scattered)."""
    cases = []
    for _ in range(count):
        start = int(rng.integers(0, samples))
        stop = int(rng.integers(start, samples + 1))
        if rng.random() < 0.5:
            left = int(rng.integers(0, sites))
            columns = np.arange(left, int(rng.integers(left + 1, sites + 1)))
        else:
            columns = np.sort(rng.choice(sites, size=int(rng.integers(1, sites)), replace=False))
        cases.append((slice(start, stop), columns))
    return cases


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_windows_equal_decoded_slices_across_chunks(tmp_path, small_chunks, seed):
    rng = np.random.default_rng(seed)
    file, arrays = _record(tmp_path, rng)
    with file.open_arrays("evidence", ("gl", "counts", "flags")) as reader:
        for samples, columns in _windows(rng, 37, 53, 12):
            for name, array in arrays.items():
                window = reader[name].gather(samples, columns)
                expected = array[samples][:, columns]
                assert window.dtype == array.dtype and window.shape == expected.shape
                np.testing.assert_array_equal(window, expected)  # exact bytes


def test_windows_match_the_resident_route_with_default_chunks(tmp_path, rng):
    file, arrays = _record(tmp_path, rng, shape=(12, 30, 3))
    resident = file.get("evidence")
    with file.open_arrays("evidence", ("gl",)) as reader:
        np.testing.assert_array_equal(reader["gl"].gather(slice(0, 12), np.arange(30)), resident["gl"])


def test_cache_holds_at_most_its_budget(tmp_path, small_chunks, monkeypatch, rng):
    monkeypatch.setattr(slices, "CACHE_BYTES", 2 * CHUNK)
    file, arrays = _record(tmp_path, rng)
    with file.open_arrays("evidence", ("gl", "counts")) as reader:
        for samples, columns in _windows(rng, 37, 53, 20):
            reader["gl"].gather(samples, columns)
            reader["counts"].gather(samples, columns)
            assert reader.cache_bytes <= slices.CACHE_BYTES
            assert reader.cache_bytes == sum(chunk.nbytes for chunk in reader.cache.values())


def test_an_oversized_chunk_stands_alone(tmp_path, small_chunks, monkeypatch, rng):
    monkeypatch.setattr(slices, "CACHE_BYTES", CHUNK // 4)
    file, arrays = _record(tmp_path, rng)
    with file.open_arrays("evidence", ("gl",)) as reader:
        for samples, columns in _windows(rng, 37, 53, 10):
            np.testing.assert_array_equal(reader["gl"].gather(samples, columns), arrays["gl"][samples][:, columns])
            assert len(reader.cache) <= 1


def test_returned_windows_own_their_storage(tmp_path, small_chunks, rng):
    file, arrays = _record(tmp_path, rng)
    with file.open_arrays("evidence", ("counts",)) as reader:
        first = reader["counts"].gather(slice(2, 9), np.arange(5, 20))
        assert first.flags.owndata
        snapshot = first.copy()
        reader["counts"].gather(slice(0, 37), np.arange(53))  # the next read evicts and reuses chunks
        np.testing.assert_array_equal(first, snapshot)
        first[:] = -1  # writing a result never reaches the cache
        np.testing.assert_array_equal(reader["counts"].gather(slice(2, 9), np.arange(5, 20)), snapshot)


def test_sample_tiles_cover_the_range_within_chunks(tmp_path, small_chunks, rng):
    file, arrays = _record(tmp_path, rng)
    row_bytes = 53 * 2 * 4
    with file.open_arrays("evidence", ("gl",)) as reader:
        window = reader["gl"]
        for maximum in (1, 3, 100):
            tiles = list(window.sample_tiles(slice(4, 33), maximum))
            assert tiles[0].start == 4 and tiles[-1].stop == 33
            assert all(a.stop == b.start for a, b in zip(tiles, tiles[1:], strict=False))
            for tile in tiles:
                rows = tile.stop - tile.start
                assert 1 <= rows <= max(1, maximum)
                if rows > 1:  # a multi-row tile sits inside one physical chunk
                    first_byte = window.offset + tile.start * row_bytes
                    last_byte = window.offset + tile.stop * row_bytes - 1
                    assert first_byte // CHUNK == last_byte // CHUNK


def test_requests_are_validated(tmp_path, rng):
    file, arrays = _record(tmp_path, rng)
    with file.open_arrays("evidence", ("gl",)) as reader:
        with pytest.raises(ValueError, match="contiguous sample slice"):
            reader["gl"].gather(slice(0, 10, 2), np.arange(3))
        with pytest.raises(ValueError, match="contiguous sample slice"):
            list(reader["gl"].sample_tiles(slice(0, 10, 3), 4))
        kept = reader["gl"]
    with pytest.raises(ValueError, match="closed"):
        kept.gather(slice(0, 2), np.arange(3))


@pytest.mark.parametrize(
    "value",
    [np.arange(10, dtype=np.int32), np.asfortranarray(np.ones((4, 5))), np.array([[None, 1]], dtype=object)],
    ids=["one-axis", "fortran", "object"],
)
def test_unsupported_window_items_are_refused(tmp_path, value):
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    file.put("record", {"item": value})
    with pytest.raises(TypeError, match="C-contiguous numeric array"):
        with file.open_arrays("record", ("item",)):
            pass


def test_checked_windows_close_with_their_context(tmp_path, rng):
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    gl = rng.normal(size=(6, 9)).astype(np.float32)
    publish(file, "evidence", "a" * 64, {"gl": gl})
    with open_windows(file, "evidence", "a" * 64, ("gl",)) as arrays:
        np.testing.assert_array_equal(arrays["gl"].gather(slice(1, 4), np.array([0, 4, 8])), gl[1:4][:, [0, 4, 8]])
        window = arrays["gl"]
    with pytest.raises(ValueError):
        window.gather(slice(0, 1), np.array([0]))
    with open_windows(file, "absent", "a" * 64, ("gl",)) as arrays:
        assert arrays is None
