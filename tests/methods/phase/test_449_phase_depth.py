"""Phase shares raw depth support with fine painting, including on corrected rows."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.science.painting.parameters import READ_TABLE_CACHE_BYTES, PaintingParameters
from haplotype_reconstruction.science.shared import reads
from haplotype_reconstruction.stages.graph import stage_kernel_modules
from haplotype_reconstruction.stages.painting import records
from haplotype_reconstruction.stages.painting.read_state import stage_builder
from haplotype_reconstruction.stages.phase import records as phase_records
from haplotype_reconstruction.stages.phase import tasks
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.identity import code_dependency_identity
from haplotype_reconstruction.store.protocol import publish

pytestmark = pytest.mark.method_unit("fp01")


@pytest.mark.parametrize("loss", [0., .1])
def test_phase_depth_support_and_bounded_fallback(tmp_path, loss, monkeypatch):
    file = CheckpointFile(tmp_path / "chr.ckpt", kind="contig", name="chr")
    params = PaintingParameters(read_classes=5)
    painting = SimpleNamespace(parameters=params, allele_misread=0., components=())
    counts = np.random.default_rng(449).poisson(1., (4, 24, 2)).astype(np.int32)
    ev = SimpleNamespace(
        counts=counts, positions=np.arange(24) * 100, sample_ids=tuple("abcd"),
        likelihoods=np.full((4, 24, 3), 1 / 3),
        loo_frequencies=np.full((4, 24, 2), .25, dtype=np.float32),
    )
    depth = counts.sum(axis=2)
    summary = dict(contig="chr", mean_depth=depth.mean(axis=1), minimum_depth=depth.min(axis=1),
                   fitted=(np.full(4, .01), np.full(4, .5), 0.))
    law = asdict(replace(reads.no_survival(params.read_state), status="fitted", carry_bp=4000., loss=loss))
    setup = dict(library=[0] * 4, survival=law, survivals=(law,), splits=[], samples=summary)
    fine = stage_builder(None, file, "evidence", None, None, params, read_setup=setup, resident=(counts, ev.positions))
    fine.enable_depth_cache()
    fine.offset_cache_bytes = records.OFFSET_CACHE_BYTES
    rows, sites = np.arange(4), np.arange(24)
    expected = fine._site_parts_with_loss(rows, sites)
    assert bool(fine.offset_support) == bool(loss)
    if loss:
        publish(file, records.CACHE, "fine", dict(schema=records.SCHEMA, offset_support=fine.offset_support))

    build = tasks.read_state_builder(
        painting, ev, file, "evidence", painting_identity="fine", read_setup=lambda: setup, corrected_rows=(2,),
    )
    phase = build()
    assert phase is build() and phase.corrected[2] and phase.cache_bytes == 0
    calls = []
    original = reads.adaptive_offset_operators

    def trace(*args, **kwargs):
        calls.append(kwargs.get("saved_support") is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(reads, "adaptive_offset_operators", trace)
    for budget in (READ_TABLE_CACHE_BYTES, 1):
        phase.table_cache_bytes = budget
        result = phase._site_parts_with_loss(rows, sites)
        assert 0 <= phase.cache_statistics()["table_bytes"] <= budget
        np.testing.assert_array_equal(result[0], expected[0])
        # Ordinary tables and resident prefix recurrences differ by floating-point rounding.
        for actual, target in zip(result[1:], expected[1:], strict=True):
            np.testing.assert_allclose(actual, target, rtol=1e-9, atol=1e-10)
    assert calls == ([True, False] if loss else [])


def test_phase_depth_kernel_ownership_and_memory(tmp_path):
    name = "haplotype_reconstruction.science.shared.depth_tables"
    assert name in code_dependency_identity(phase_records.CODE_ROOTS).modules
    assert name in stage_kernel_modules(SimpleNamespace(key=TaskKey("phase", "contig", "chr")))
    file = CheckpointFile(tmp_path / "chr.ckpt", kind="contig", name="chr")
    context = SimpleNamespace(manifest={"sample_ids": ["a", "b"]}, cores=2)
    reads_bytes = tasks.PHASE_READ_STATE_BATCH_BYTES + READ_TABLE_CACHE_BYTES + records.OFFSET_WORKING_SET_BYTES
    assert tasks.phase_working_set_bytes(file, context) >= reads_bytes + 2 * 5 * 1024 * 33**2 * 16
