"""The reference grid can borrow a depth support, never the fitted class or label evidence."""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.science.painting.diagnostics import summarise
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder
from haplotype_reconstruction.science.shared import reads
from haplotype_reconstruction.stages.painting import records
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from tests.methods.painting.test_continuity_and_sharing import _exchange, _paint

pytestmark = pytest.mark.method_unit("pr14")


def _builder(*, capture=False, saved=None):
    settings = ReadStateParameters()
    law = replace(reads.no_survival(settings), status="fitted", carry_bp=4_000., loss=.1)
    counts = np.random.default_rng(449).poisson(1, (4, 24, 2)).astype(np.int32)
    counts[1, 3, 0] = 85  # Only a batch containing row 1 needs a table up to the deep bound.
    builder = ReadEmissionBuilder(
        None, counts, np.arange(24) * 100, law, np.full(4, .01), np.full(4, 1.25), None, 1, settings,
        library=np.array([0, 0, 0, 1]), survivals=[law, reads.no_survival(settings)],
        corrected_rows=(2,) if saved is not None else (),
    )
    builder.enable_depth_cache()
    if capture:
        builder.offset_cache_bytes = records.OFFSET_CACHE_BYTES
    if saved is not None:
        builder.offset_support = saved
    return builder


def _compare(saved, rows, sites, monkeypatch, *, hit):
    expected = _builder()._site_parts_with_loss(rows, sites)
    original = reads._offset_support
    calls = []

    def capture(*args):
        calls.append(args[0].shape)
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(reads, "_offset_support", capture)
        result = _builder(saved=saved)._site_parts_with_loss(rows, sites)
    assert len(calls) == (0 if hit else 1)
    np.testing.assert_array_equal(expected[0], result[0])
    # The posterior, composed operators and conditional loss tolerate harmless evaluation-order differences.
    for fresh, reused in zip(expected[1:], result[1:], strict=True):
        np.testing.assert_allclose(reused, fresh, rtol=1e-9, atol=1e-10)


def test_reuse_with_changed_batch_width_and_corrected_rows(tmp_path, monkeypatch):
    fine = _builder(capture=True)
    left, right = np.arange(11), np.arange(13, 24)
    for cols in (left, right):
        fine._site_parts_with_loss(np.arange(4), cols)
    assert set(fine.offset_support) == {(0, 11), (13, 24)}
    for widths in fine.offset_support.values():
        assert widths.dtype == np.uint8
        assert np.all(widths[:3] >= fine.parameters.offsets)
        assert not widths[3].any()  # No adaptive offset fit under zero loss.
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    assert not records.offset_support(file, "fine")
    panel, evidence, _, config, _ = _exchange()
    product = _paint(panel, evidence, config, batch_samples=8)
    records.write(file, "fine", product, summarise(product), offset_support=fine.offset_support)
    saved = records.offset_support(file, "fine")
    with pytest.raises(CheckpointMismatch):
        records.offset_support(file, "other")
    assert records.load(file, "fine").sample_ids == product.sample_ids
    for key, rows in saved.items():
        np.testing.assert_array_equal(rows, fine.offset_support[key])
        assert not rows.flags.writeable
    # The raw endpoints are fixed. The reference may drop or add interior selected sites.
    subset = left[[0, 4, 6, 8, 10]]
    for cols in (right, subset):
        _compare(saved, np.array([2, 0]), cols, monkeypatch, hit=True)
    for cols in (left[1:], left[:-1], left + 1):
        _compare(saved, np.array([2, 0]), cols, monkeypatch, hit=False)


def test_missing_or_partial_support_recomputes_the_batch(tmp_path, monkeypatch):
    cols = np.arange(12)
    fine = _builder(capture=True)
    fine._site_parts_with_loss(np.array([0]), cols[::2])
    _compare(fine.offset_support, np.array([0, 2]), cols[:-1], monkeypatch, hit=False)
    # With a tight budget a span is not split. Ordinary painting remains readable.
    tiny = _builder(capture=True)
    tiny.offset_cache_bytes = 1
    tiny._site_parts_with_loss(np.arange(4), cols)
    assert not tiny.offset_support
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    panel, evidence, _, config, _ = _exchange()
    product = _paint(panel, evidence, config, batch_samples=8)
    records.write(file, "fine", product, summarise(product))
    assert not records.offset_support(file, "fine")
