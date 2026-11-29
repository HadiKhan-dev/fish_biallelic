"""Publication metadata and selective storage views on one small checkpoint."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import open_windows, publication_metadata, publish, read_items


def test_nested_payload_selects_requested_arrays_in_supplied_c_and_fortran_destinations(tmp_path):
    file = CheckpointFile(tmp_path / "evidence.ckpt", name="c1", kind="contig")
    expected = np.asfortranarray(np.arange(24, dtype=np.int32).reshape(6, 4))
    target = np.empty(expected.shape, dtype=np.int32, order="C")
    data = dict(observation={"counts": expected, "axes": ("samples", "sites")}, schema=1)
    file.put("samples", data)
    result = file.get("samples", path=("observation",), items=("counts", "axes", "absent"), out={"counts": target})
    assert result["counts"] is target and result["axes"] == ("samples", "sites") and "absent" not in result
    assert target.flags.c_contiguous
    assert_array_equal(target, expected)
    with pytest.raises(KeyError, match="absent"):
        file.get("samples", path=("absent",), items=("counts",))
    with pytest.raises(TypeError, match="dict payload"):
        file.get("samples", path=("schema",), items=("counts",))

    # A single array group with the same layout can decode straight into a caller-owned buffer.
    file.put("rates", {"counts": expected})
    direct = np.empty(expected.shape, dtype=np.int32, order="F")
    loaded = file.get("rates", items=("counts",), out={"counts": direct})
    assert loaded["counts"] is direct and direct.flags.f_contiguous
    assert_array_equal(direct, expected)
    direct.flags.writeable = False
    with pytest.raises(ValueError, match="writable contiguous"):
        file.get("rates", items=("counts",), out={"counts": direct})


def test_status_metadata_refuses_array_fields_and_windows_expire_at_their_context_boundary(tmp_path):
    file = CheckpointFile(tmp_path / "evidence.ckpt", name="c1", kind="contig")
    digest = "a" * 64
    counts = np.arange(48, dtype=np.int32).reshape(6, 8)
    publish(file, "observation", digest, {"schema": 1, "counts": counts, "samples": ["a", "b"], "contig": "c1"})
    metadata = publication_metadata(file, "observation", ("schema", "samples", "contig", "unknown"))
    assert metadata.fields == {"schema": 1, "samples": ["a", "b"], "contig": "c1"}
    assert metadata.recorded_derivation == digest
    with pytest.raises(TypeError, match="status metadata cannot contain arrays"):
        publication_metadata(file, "observation", ("counts",))
    with file.batch() as batch:
        selected = read_items(file, "observation", digest, ("samples", "contig"), reader=batch)
        assert selected.payload == {"samples": ["a", "b"], "contig": "c1"}
        with open_windows(file, "observation", digest, ("counts",)) as windows:
            ref = windows["counts"]
            assert_array_equal(ref.gather(slice(1, 4), np.array([0, 3, 6], dtype=np.int64)), counts[1:4][:, [0, 3, 6]])
    with pytest.raises(ValueError, match="closed"):
        ref.gather(slice(0, 0), np.array([], dtype=np.int64))
    with open_windows(file, "absent", digest, ("counts",)) as missing:
        assert missing is None


def test_read_items_detaches_selected_array_from_packed_buffer_group(tmp_path):
    """Selective read_items on a packed multi-array group must not pin the whole group via array.base."""
    file = CheckpointFile(tmp_path / "counts.ckpt", name="c1", kind="contig")
    digest = "b" * 64
    rng = np.random.default_rng(7)
    # 16 medium arrays (~128 KiB each = ~2 MiB total) pack into one buffer group.
    payload = {f"sample_{i}": rng.random((2048, 8)) for i in range(16)}
    publish(file, "counts", digest, payload)
    selected = read_items(file, "counts", digest, ("sample_0",))
    arr = selected.payload["sample_0"]
    assert_array_equal(arr, payload["sample_0"])
    # Walk the memory-owner chain: no owner may hold the entire ~2 MiB packed buffer group.
    owner = arr
    while owner is not None:
        nbytes = getattr(owner, "nbytes", None)
        if nbytes is not None:
            assert nbytes <= arr.nbytes + 128, (
                f"selected array ({arr.nbytes} B) pins a {nbytes} B backing buffer from the packed group"
            )
        nxt = getattr(owner, "base", None)
        owner = getattr(owner, "obj", None) if nxt is None else nxt
