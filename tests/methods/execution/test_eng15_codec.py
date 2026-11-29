"""eng-15: the payload codec.

Spec (docs/methods/execution.md#eng-15, store/codec.py): typed payload metadata and array buffers are encoded
losslessly, preserving axes, dtype, shape and required layout; sizes, checksums and structural metadata are
validated on decode; selective reads decompress only the requested groups; compression level and codec threads
affect storage and time, not values. Exact equality throughout: values are stored and read back.
"""

import numpy as np
import pytest

from haplotype_reconstruction.store import codec
from haplotype_reconstruction.store.container import CheckpointFile

pytestmark = pytest.mark.method_unit("eng-15")


def _payload(rng):
    record = np.zeros(4, dtype=[("id", "<i8"), ("score", "<f4"), ("tag", "S3")])
    record["id"] = np.arange(4)
    record["score"] = rng.normal(size=4)
    record["tag"] = [b"a", b"bb", b"ccc", b""]
    return {
        "bool": rng.random((3, 5)) < 0.5,
        "int8": rng.integers(-128, 127, size=(2, 3, 4), dtype=np.int8),
        "uint16": rng.integers(0, 65535, size=7, dtype=np.uint16),
        "int64": rng.integers(-(2**62), 2**62, size=(4, 2), dtype=np.int64),
        "float32": rng.normal(size=(6, 2)).astype(np.float32),
        "float64": np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, 1.7976931348623157e308]),
        "complex": (rng.normal(size=3) + 1j * rng.normal(size=3)),
        "record": record,
        "unicode": np.array(["αβ", "x", ""], dtype="<U2"),
        "scalar": np.float64(0.1),
        "zero_d": np.array(3.25),
        "empty_rows": np.zeros((0, 3), dtype=np.int32),
        "empty_cols": np.zeros((3, 0), dtype=np.float64),
        "fortran": np.asfortranarray(rng.normal(size=(5, 4))),
        "strided": rng.normal(size=(8, 6))[::2, 1::2],
        "nested": {"tuple": (1, "two", None), "list": [np.arange(3), {"deep": np.ones((2, 2), dtype=np.uint8)}]},
        "text": "plain",
    }


def _assert_identical(decoded, original):
    if isinstance(original, np.ndarray):
        assert isinstance(decoded, np.ndarray)
        assert decoded.dtype == original.dtype and decoded.shape == original.shape
        np.testing.assert_array_equal(decoded, original)  # exact, NaN positions included
        if original.ndim > 1 and original.flags.f_contiguous and not original.flags.c_contiguous:
            assert decoded.flags.f_contiguous  # layout kept
    elif isinstance(original, dict):
        assert set(decoded) == set(original)
        for key in original:
            _assert_identical(decoded[key], original[key])
    elif isinstance(original, (list, tuple)):
        assert type(decoded) is type(original) and len(decoded) == len(original)
        for left, right in zip(decoded, original, strict=True):
            _assert_identical(left, right)
    else:
        assert decoded == original and type(decoded) is type(original)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_round_trip_is_lossless(tmp_path, seed):
    original = _payload(np.random.default_rng(seed))
    path = tmp_path / f"state{codec.PAYLOAD_SUFFIX}"
    codec.write_payload(path, original)
    _assert_identical(codec.read_payload(path), original)


@pytest.mark.parametrize("clevel,nthreads", [(1, 1), (9, 1), (5, 2), (0, 1)])
def test_compression_level_and_threads_change_no_value(tmp_path, rng, clevel, nthreads):
    original = _payload(rng)
    original["large"] = rng.normal(size=300_000)  # several MiB: the threaded pipeline path
    path = tmp_path / f"state{codec.PAYLOAD_SUFFIX}"
    codec.write_payload(path, original, clevel=clevel, nthreads=nthreads)
    _assert_identical(codec.read_payload(path, nthreads=nthreads), original)


def test_read_only_arrays_stay_read_only(tmp_path, rng):
    frozen = rng.normal(size=(3, 3))
    frozen.flags.writeable = False
    path = tmp_path / f"state{codec.PAYLOAD_SUFFIX}"
    codec.write_payload(path, {"frozen": frozen, "open": frozen.copy()})
    decoded = codec.read_payload(path)
    assert not decoded["frozen"].flags.writeable
    np.testing.assert_array_equal(decoded["frozen"], frozen)


def test_object_arrays_refused_by_shared_buffers_are_still_payload_values(tmp_path):
    # Object arrays are ordinary pickled metadata (not out-of-band numeric buffers) and round-trip by value.
    path = tmp_path / f"state{codec.PAYLOAD_SUFFIX}"
    value = np.array([("a", 1), None], dtype=object)
    codec.write_payload(path, {"objects": value})
    decoded = codec.read_payload(path)["objects"]
    assert decoded.dtype == object and decoded[0] == ("a", 1) and decoded[1] is None


def test_corrupt_buffer_bytes_fail_their_checksum(tmp_path, rng):
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    info = file.put("record", {"values": rng.normal(size=50_000)})
    with open(file.path, "r+b") as handle:
        position = info.payload_offset + info.stored_bytes // 3  # inside the compressed buffer group
        handle.seek(position)
        byte = handle.read(1)
        handle.seek(position)
        handle.write(bytes([byte[0] ^ 0x55]))
    with pytest.raises(ValueError, match="(?i)checksum|corrupt"):
        file.get("record")


def test_selective_reads_decode_only_the_requested_groups(tmp_path, rng):
    # A buffer of >= 16 MiB forms its own group, first in the payload; damaging it leaves the other entries readable.
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    large = rng.normal(size=(1 << 21) + 1024)  # just over 16 MiB of incompressible float64
    small = rng.integers(0, 9, size=(5, 4)).astype(np.int16)
    info = file.put("record", {"large": large, "small": small, "label": "x"})
    assert set(file.get("record", items=("small", "label", "absent"))) == {"small", "label"}  # absent omitted
    with open(file.path, "r+b") as handle:
        position = info.payload_offset + 4096
        handle.seek(position)
        byte = handle.read(1)
        handle.seek(position)
        handle.write(bytes([byte[0] ^ 0x55]))
    selected = file.get("record", items=("small", "label"))
    np.testing.assert_array_equal(selected["small"], small)
    assert selected["label"] == "x"
    with pytest.raises(ValueError, match="(?i)checksum|corrupt"):
        file.get("record", items=("large",))


def test_selected_items_fill_caller_arrays_in_place(tmp_path, rng):
    file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    values = rng.normal(size=(6, 3))
    file.put("record", {"values": values, "other": np.arange(4)})
    out = {"values": np.empty((6, 3))}
    result = file.get("record", items=("values",), out=out)
    np.testing.assert_array_equal(out["values"], values)
    assert np.shares_memory(result["values"], out["values"])
    with pytest.raises(ValueError):
        file.get("record", items=("values",), out={"values": np.empty((5, 3))})
