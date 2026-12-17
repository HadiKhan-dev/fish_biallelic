"""Count calibration slab decompressions and reserve full-length phase messages."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.switch_refine import CalibrationReference, interior_release_epsilon
from haplotype_reconstruction.stages.phase import tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import publish

pytestmark = pytest.mark.method_unit("fp15")


def test_shards_decoded_once_across_components_and_derivatives(tmp_path, monkeypatch):
    rng = np.random.default_rng(448)
    offsets = 256 * np.arange(5, dtype=np.int64)
    coefficients = rng.random((1024, 4))
    markers = np.tile(np.arange(256, dtype=np.int32), 4)
    reference = CalibrationReference(coefficients, offsets, markers)
    reads = []

    def slabs():
        for n in range(4):
            sl = slice(offsets[n], offsets[n + 1])
            reads.append(n)
            yield n, n + 1, np.array([0, 256]), dict(coefficients=coefficients[sl], markers=markers[sl])

    monkeypatch.setattr(tasks, "_calibrated_reference", lambda *args: SimpleNamespace(offsets=offsets, iter_shards=slabs))
    streamed = tasks._indexed_reference(None, None, None, tmp_path)
    for start in [0, 16, 32, 128, 240, 32]:
        args = start, np.arange(16), np.ones((4, 16), bool), .0001, .4
        actual = interior_release_epsilon(streamed, *args, min_cells=2)
        expected = interior_release_epsilon(reference, *args, min_cells=2)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
    assert reads == list(range(4))
    assert isinstance(streamed.coefficients, np.memmap)
    assert not list(tmp_path.iterdir())


def test_reserve_full_component_messages(tmp_path):
    ck = CheckpointFile(tmp_path / "chr.ckpt", kind="contig", name="chr")
    ctx = SimpleNamespace(manifest={"sample_ids": [str(i) for i in range(32)]}, cores=4)
    publish(ck, "painting/summary", "identity", dict(components=[dict(states=31, bins=4096)]))
    assert tasks.phase_working_set_bytes(ck, ctx) >= tasks.PHASE_READ_STATE_BATCH_BYTES + 4 * 5 * 4096 * 33**2 * 16
