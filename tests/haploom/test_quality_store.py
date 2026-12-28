"""Checkpoint the fitted evidence and reopen the original observation stream."""

import os
from dataclasses import replace

import numpy as np
import pytest

from haploom.emissions import ReadFit, ReadLaw, fit_reads
from haploom.evidence import Assessment
from haploom.quality_store import read_assessment, write_assessment
from haploom.read_dependence import ReadDependence, fit_read_dependence
from haploom.records import observation_reader, observation_writer
from haploom.sample_quality import LibraryQuality, PrivateSegment, SampleQuality, summarize_samples
from haploom.site_quality import SiteQuality, TailFit, inactive_screen
from haploom.variants import VariantBlock

_THREADS = min(2, len(os.sched_getaffinity(0)))


def _fixture(full):
    samples = ("z", "a", "β")
    bp = np.array([2, 9, 17, 30, 42], np.int64)
    ad = np.array([[[4, 0], [0, 0], [1, 0], [0, 3], [2, 0]],
                   [[1, 1], [1, 2], [2, 0], [-1, 1], [2, 2]],
                   [[-1, -1], [3, 1], [0, 1], [2, 1], [1, 2]]], np.int32)
    block = VariantBlock("x", samples, bp, "A"*5, "T"*5, ad, None,
                         np.diff(bp)*1e-8, np.diff(bp))
    sites = inactive_screen(len(bp), enabled=False)
    sharing = libraries = None
    fit = fit_reads(ad, bp, read_calibration=False)
    if full:
        # A small slice of a fitted contig. Its three sample rows have
        # zero, full and intermediate influence on the founder cohort.
        sites = SiteQuality(True, True, None, {"r1": TailFit(2000, center=.1, scale=1.),
                                               "r2": TailFit(0, reason="no exposure")},
                            .01, (.45, .55), np.array([0, 0, 32, 0, 0], np.uint8),
                            np.array([2., 2., .1, 2., 2.]), ("r1", "r5"))
        sharing = fit_read_dependence(bp, ad, sites.passing)
        segment = PrivateSegment(1, None, 2, 42, 3, 3, .5, None)
        row = LibraryQuality(0, 4, 3, 3, 0, 3., .02, score=45., threshold=15.)
        rows = [row, replace(row, row=1, score=0., segments=(segment,)), replace(row, row=2, score=16.)]
        libraries = summarize_samples(rows, error=sites.error, balance=sites.balance)
        model = ReadLaw("sample", np.array([.02, .01, .03]), np.full(3, .43), .01, np.full(3, .5))
        fit = ReadFit((model, replace(model, name="fair", balance=np.full(3, .5))),
                      np.array([.75, .25]), np.array([.6, .1]),
                      {"status": "fitted", "gain_se": None, "held": np.int64(6),
                       "scores": [[[1.], [2.]], [[3.], [4.]]],
                       "iterations": {"sample": 2}, "failures": {"other": "unresolved"}})
    kept = np.flatnonzero(sites.kept)
    complete = np.all(ad >= 0, axis=2)
    depth = np.where(complete, ad.sum(axis=-1), 0).sum(axis=0)[kept]
    lengths = np.diff(bp[kept])
    original = Assessment(
        "input", "x", samples, bp, sites, libraries, sharing, fit, kept, lengths*1e-8, lengths,
        depth>=5, depth, (complete & (ad.sum(axis=-1) > 0)).sum(axis=0)[kept],
        np.arange(2*len(kept),dtype=float)[::2]/10,
        np.asfortranarray(np.tile([.2, .3, .5], (len(kept), 1))),
        np.where(sites.kept, -1, 0).astype(np.int8), np.where(sites.kept, 0, 3).astype(np.int64),
        np.where(sites.kept, 0, 1).astype(np.int64), np.where(sites.kept, "", "AD"))
    original.positions_bp.flags.writeable = False
    return block, original


@pytest.mark.parametrize("full", [False, True])
def test_reopened_assessment_preserves_typed_results_and_tiles(tmp_path, full):
    block, current = _fixture(full)
    path, source = tmp_path / "result", tmp_path / "input"
    with observation_writer(source, current.input_id) as writer:
        writer.append(block)
        writer.finish()
    identity = "fit-settings-and-input"
    size = write_assessment(path, identity, current, threads=_THREADS)
    assert size == path.stat().st_size
    saved = read_assessment(path, identity)
    assert isinstance(saved, Assessment) and isinstance(saved.sites, SiteQuality)
    assert isinstance(saved.fit, ReadFit) and isinstance(saved.fit.models[0], ReadLaw)
    assert saved.fit.diagnostics == current.fit.diagnostics
    assert saved.samples == current.samples and saved.contig == current.contig
    assert saved.frequencies.flags.f_contiguous
    assert not saved.positions_bp.flags.writeable
    for name, values in vars(current).items():
        if isinstance(values, np.ndarray):
            got = getattr(saved, name)
            # Exact comparison is appropriate for these stored values.
            np.testing.assert_array_equal(got, values)
            assert values.dtype == got.dtype and not np.shares_memory(got, values)
    np.testing.assert_array_equal(saved.sites.carriers, current.sites.carriers)
    if full:
        assert isinstance(saved.sites.fits["r1"], TailFit)
        assert isinstance(saved.libraries, SampleQuality)
        assert isinstance(saved.libraries.libraries[0], LibraryQuality)
        assert isinstance(saved.libraries.segments[0], PrivateSegment)
        assert saved.libraries.libraries[1].segments == saved.libraries.segments
        assert saved.libraries.segments == current.libraries.segments
        assert isinstance(saved.sharing, ReadDependence)
        for name, value in vars(current.sharing).items():
            np.testing.assert_array_equal(getattr(saved.sharing, name), value)
    else:
        assert saved.sharing is None and saved.libraries is None
    with observation_reader(source, current.input_id) as reader:
        original = current.tile(reader, 1, len(current.kept))
        recovered = saved.tile(reader, 1, len(saved.kept))
    np.testing.assert_array_equal(recovered.ad, block.ad[:, current.kept[1:]])
    np.testing.assert_array_equal(recovered.observed, original.observed)
    # Recalculated emissions and the leave-out solver may round differently.
    for name in ("founder", "log_likelihoods", "background"):
        np.testing.assert_allclose(getattr(recovered, name), getattr(original, name), rtol=1e-8, atol=1e-9)
    saved.fit.weights[:] = 0.
    again = read_assessment(path, identity, threads=_THREADS)
    np.testing.assert_array_equal(again.fit.weights, current.fit.weights)
    assert not np.shares_memory(again.fit.weights, saved.fit.weights)


def test_identity_unavailable_diagnostics_and_incomplete_payload(tmp_path):
    _, current = _fixture(False)
    path = tmp_path / "assessment"
    diagnostics = dict(current.fit.diagnostics, gain_se=[np.float64(np.nan), np.inf])
    assessment = replace(current, fit=replace(current.fit, diagnostics=diagnostics))
    write_assessment(path, "fit-a", assessment)
    with pytest.raises(ValueError, match="identity"):
        read_assessment(path, "fit-b")
    recovered = read_assessment(path, "fit-a")
    missing, unbounded = recovered.fit.diagnostics["gain_se"]
    assert isinstance(missing, float) and np.isnan(missing)
    assert isinstance(unbounded, float) and np.isposinf(unbounded)
    interrupted = tmp_path / "partial"
    interrupted.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        read_assessment(interrupted, "fit-a")
    assert read_assessment(path, "fit-a").input_id == assessment.input_id
