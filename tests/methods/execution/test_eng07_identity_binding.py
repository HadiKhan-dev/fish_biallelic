"""eng-07: identity binding, resume and invalidation.

Spec (docs/methods/execution.md#eng-07): scientific products are read or published only through identity-checked
requests; the expected derivation is bound before data are reused and mismatches are refused rather than
overwriting history; independent source payloads are bound at their first reader; a copied checkpoint root keeps
its bindings (a changed path alone is not an independent result). Cost: identity reads without decoding unrelated
arrays.
"""

import os
import shutil

import numpy as np
import pytest

from haplotype_reconstruction.store.container import CheckpointMismatch
from haplotype_reconstruction.store.protocol import (
    ClaimBusy,
    ContigPayload,
    bind_payload_identity,
    cached_payload_identity,
    claim,
    payload_identity,
    publish,
    read_items,
    resume,
)
from haplotype_reconstruction.store.store import CheckpointStore

pytestmark = pytest.mark.method_unit("eng-07")

ID_A, ID_B = "a" * 64, "b" * 64


def _store(tmp_path):
    store = CheckpointStore(tmp_path / "checkpoints")
    store.bind_layout()
    return store


def _payload(rng):
    return {"counts": rng.integers(0, 9, size=(5, 7)).astype(np.int32), "label": "x", "scale": 0.25}


def test_resume_returns_the_matching_product_and_refuses_a_mismatch(tmp_path, rng):
    file = _store(tmp_path).contig("c1")
    payload = _payload(rng)
    publish(file, "product", ID_A, payload)
    record = resume(file, "product", ID_A)
    np.testing.assert_array_equal(record.payload["counts"], payload["counts"])  # exact: stored and read back
    assert record.identity == ID_A and record.payload["label"] == "x"
    with pytest.raises(CheckpointMismatch, match="differs from expected"):
        resume(file, "product", ID_B)
    assert resume(file, "absent", ID_A) is None


def test_conflicting_publication_is_refused_without_changing_the_file(tmp_path, rng):
    file = _store(tmp_path).contig("c1")
    first = publish(file, "product", ID_A, _payload(rng))
    size = file.size()
    with pytest.raises(CheckpointMismatch):
        publish(file, "product", ID_B, _payload(rng))
    assert file.size() == size and file.info("product") == first
    # An identical duplicate is a no-op that returns the existing record.
    assert publish(file, "product", ID_A, _payload(rng)) == first
    assert file.size() == size


def test_selected_reads_refuse_a_mismatch_before_filling_outputs(tmp_path, rng):
    file = _store(tmp_path).contig("c1")
    payload = _payload(rng)
    publish(file, "product", ID_A, payload)
    out = {"counts": np.zeros((5, 7), dtype=np.int32)}
    with pytest.raises(CheckpointMismatch):
        read_items(file, "product", ID_B, ("counts",), out=out)
    assert not out["counts"].any()
    read_items(file, "product", ID_A, ("counts",), out=out)
    np.testing.assert_array_equal(out["counts"], payload["counts"])


def test_copied_root_keeps_its_bindings(tmp_path, rng):
    store = _store(tmp_path)
    publish(store.contig("c1"), "product", ID_A, _payload(rng))
    store.bind_manifest("run", {"contigs": ["c1"], "kind": "vcf"})
    copy = tmp_path / "copied"
    shutil.copytree(store.root, copy)
    moved = CheckpointStore(copy)
    moved.check_layout()
    assert resume(moved.contig("c1"), "product", ID_A).identity == ID_A
    with pytest.raises(CheckpointMismatch):
        resume(moved.contig("c1"), "product", ID_B)
    with pytest.raises(CheckpointMismatch):
        moved.bind_manifest("run", {"contigs": ["c1", "c2"], "kind": "vcf"})


def _contig_payload(rng, *, usable=None, gt=None):
    n, length = 3, 6
    usable = np.ones(length, dtype=bool) if usable is None else usable
    return ContigPayload(
        contig="c1",
        sample_ids=("s0", "s1", "s2"),
        positions=np.arange(1, length + 1, dtype=np.int64) * 100,
        ref=("A",) * length,
        alt=("C",) * length,
        counts=np.full((n, length, 2), 3, dtype=np.int32),
        ad_usable=usable,
        gt_types=gt,
        contig_length=10_000,
        dropped={"multiallelic": 2},
    )


def test_payload_identity_binds_consumed_content_only(rng):
    usable = np.array([True, True, False, True, True, True])
    gt = rng.integers(0, 4, size=(3, 6)).astype(np.int8)
    base = payload_identity(_contig_payload(rng, usable=usable, gt=gt))
    at_usable = gt.copy()
    at_usable[:, 0] = (at_usable[:, 0] + 1) % 4  # GT at a usable-AD record is not consumed
    assert payload_identity(_contig_payload(rng, usable=usable, gt=at_usable)) == base
    at_fallback = gt.copy()
    at_fallback[:, 2] = (at_fallback[:, 2] + 1) % 4  # GT where AD is unusable is consumed
    assert payload_identity(_contig_payload(rng, usable=usable, gt=at_fallback)) != base
    with pytest.raises(Exception, match="GT types are required"):
        payload_identity(_contig_payload(rng, usable=usable, gt=None))


def test_source_payload_is_bound_once_at_its_first_reader(tmp_path):
    file = _store(tmp_path).contig("c1")
    assert bind_payload_identity(file, ID_A) == ID_A
    assert bind_payload_identity(file, ID_A) == ID_A  # same content: no-op
    with pytest.raises(CheckpointMismatch):
        bind_payload_identity(file, ID_B)


def test_cached_source_digest_follows_content_not_timestamps(tmp_path):
    file = _store(tmp_path).contig("c1")
    source = tmp_path / "cohort.vcf"
    source.write_text("content one\n")
    calls = []

    def digest():
        calls.append(1)
        return "d" * 64 if source.read_text() == "content one\n" else "e" * 64

    assert cached_payload_identity(file, source, digest) == "d" * 64
    assert cached_payload_identity(file, source, digest) == "d" * 64 and len(calls) == 1  # cache key unchanged
    stat = source.stat()
    # Shift mtime into the past so a subsequent write on a 1 s-granularity filesystem never collides with it.
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns - 10 * 10**9))  # touched, same content
    assert cached_payload_identity(file, source, digest) == "d" * 64 and len(calls) == 2
    source.write_text("content two (changed)\n")  # changed content refuses the bound payload
    with pytest.raises(CheckpointMismatch):
        cached_payload_identity(file, source, digest)


def test_a_held_claim_defers_a_nonblocking_competitor(tmp_path, rng):
    file = _store(tmp_path).contig("c1")
    with claim(file, "unit", ID_A) as needed:
        assert needed
        with pytest.raises(ClaimBusy):
            with claim(file, "unit", ID_A, blocking=False):
                pass
        publish(file, "unit", ID_A, _payload(rng))
    # A completed record needs no computation, held or not; a mismatched identity still raises.
    with claim(file, "unit", ID_A, blocking=False) as needed:
        assert not needed
    with pytest.raises(CheckpointMismatch):
        with claim(file, "unit", ID_B, blocking=False):
            pass
