"""Regression & parity tests for v4.47.0 I47-13d LINEAR-RAM sweep (stages, painting, calibration/reference sharding)."""

from __future__ import annotations

import weakref
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.evidence import (
    EvidenceDecisions,
    ReadModelDecision,
    SiteQualityDecision,
)
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.evidence.compact import build_likelihoods
from haplotype_reconstruction.contracts.observations import pair_views
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.contracts.refit import SiteMiss
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.assembly import orders
from haplotype_reconstruction.science.painting import (
    calibration,
    contamination as contam_science,
    label_continuity,
    observation_fit,
    read_chain,
)
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.shared import observation as obs_science
from haplotype_reconstruction.science.shared import reads as reads_science
from haplotype_reconstruction.science.shared.cohort import gather_laws, painting_cohort
from haplotype_reconstruction.stages.assembly import exchange, gap_refit
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.inputs import vcf as vcf_stage
from haplotype_reconstruction.stages.painting import (
    calibration_records,
    calibration_tasks,
    contamination as contam_stage,
    read_state,
)
from haplotype_reconstruction.stages.pedigree import decision as ped_decision
from haplotype_reconstruction.stages.phase import tasks as phase_tasks
from haplotype_reconstruction.stages.refit import records as refit_records
from haplotype_reconstruction.stages.selection import tasks as selection_tasks
from haplotype_reconstruction.science.refit.parameters import RefitParameters
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import NumericalPolicy, publish, resume
from haplotype_reconstruction.store.store import CheckpointStore

# Tolerances well above float64 reduction-order drift and well below any scientific scale (AGENTS.md §2.6).
RTOL, ATOL = 1e-9, 1e-10


def _assert_fits_close(got: dict, ref: dict) -> None:
    assert got["observed_cells"] == ref["observed_cells"]
    assert got["unresolved"] == ref["unresolved"]
    assert got["allele_misread_at_bound"] == ref["allele_misread_at_bound"]
    assert got["epsilon_at_bound"] == ref["epsilon_at_bound"]
    assert got["sample_rate_unresolved"] == ref["sample_rate_unresolved"]
    np.testing.assert_allclose(got["epsilon"], ref["epsilon"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(got["allele_misread"], ref["allele_misread"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(got["sample_rates"], ref["sample_rates"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(got["sample_rate_profile"], ref["sample_rate_profile"], rtol=RTOL, atol=ATOL)
    if ref["eps_d_correlation"] is None:
        assert got["eps_d_correlation"] is None
    else:
        np.testing.assert_allclose(got["eps_d_correlation"], ref["eps_d_correlation"], rtol=RTOL, atol=ATOL)
    assert tuple(got["sandwich"].keys()) == tuple(ref["sandwich"].keys())
    for k, rwin in ref["sandwich"].items():
        gwin = got["sandwich"][k]
        assert gwin["blocks"] == rwin["blocks"]
        for fld in ("d_se", "epsilon_se", "correlation", "d_interval", "epsilon_interval"):
            if rwin[fld] is None:
                assert gwin[fld] is None
            else:
                np.testing.assert_allclose(gwin[fld], rwin[fld], rtol=RTOL, atol=ATOL)


def _setup_gather_store(tmp_path: Path, name: str, rng: np.random.Generator, n_samples: int, n_sites: int, empty_sample: int | None = None):
    store = CheckpointStore(tmp_path / name)
    store.bind_layout()
    contig = "c1"
    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    manifest = {"schema": 1, "contigs": [contig], "sample_ids": list(sample_ids), "excluded_contigs": []}
    store.run.put("manifest/run", manifest)
    file = store.contig(contig)

    positions = (10_000 + np.arange(n_sites, dtype=np.int64) * 18_500).astype(np.int64)
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3)).astype(np.float64)
    gl /= gl.sum(axis=2, keepdims=True)
    observed = rng.random((n_samples, n_sites)) < 0.85
    if empty_sample is not None:
        observed[empty_sample, :] = False
    ev_id = "e" * 64
    publish(
        file,
        evidence_records.EVIDENCE,
        ev_id,
        {
            "schema": evidence_records.SCHEMA,
            "contig": contig,
            "sample_ids": list(sample_ids),
            "gl_encoding": "dense",
            "positions": positions,
            "likelihoods": gl,
            "observed": observed,
        },
    )

    own_full = rng.dirichlet([3.0, 2.0, 3.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    folds = (0, 1, 2)
    for f in folds:
        cols = np.arange(f, n_sites, 3, dtype=np.int64)
        publish(
            file,
            calibration_records.reference_fold_key(f),
            f"fold-{f}",
            {
                "schema": 1,
                "sites": cols,
                "own": np.ascontiguousarray(own_full[:, cols, :]),
                "seconds": 0.1 * (f + 1),
                "cpu_seconds": 0.05 * (f + 1),
            },
        )
    return store, manifest, contig, ev_id, folds, positions


# ---------------------------------------------------------------------------
# Items 1 & 2: calibration/reference sharding, dual-read, single-contig streaming, fold release
# ---------------------------------------------------------------------------


def test_reference_fold_sample_tiles_respect_memory_and_requested_width(monkeypatch):
    from haplotype_reconstruction.stages.painting import headroom

    states = SimpleNamespace(n_states=31, anchored=np.ones(30, dtype=bool), n_sites=5000)
    bins = SimpleNamespace(n_bins=250)
    per_sample = headroom._decoder_bytes(states, bins.n_bins)
    for available, expected in [(0, 1), (5 * per_sample - 1, 4), (120 * per_sample, 76)]:
        monkeypatch.setattr(headroom, "_read_headroom", lambda requested: available)
        assert calibration_tasks._reference_batch_limit(states, bins, 76) == expected


def test_calibration_reference_sharding_roundtrip_fit_and_phase_loader(tmp_path: Path, monkeypatch):
    """Sharded painting/calibration/reference (chunk_bytes=4096) matches monolithic fit, _calibrated_reference, and streaming."""
    rng_a = np.random.default_rng(44701)
    rng_b = np.random.default_rng(44701)
    n_samples, n_sites = 6, 180
    store_mono, mf, contig, ev_id, folds, _ = _setup_gather_store(tmp_path, "mono", rng_a, n_samples, n_sites, empty_sample=2)
    store_sh, _, _, _, _, _ = _setup_gather_store(tmp_path, "sharded", rng_b, n_samples, n_sites, empty_sample=2)

    ref_id = "r" * 64
    exp_calls = {"ref": 0, "ev": 0}

    def fake_cal_exp(st, m, *, product="calibration", contig=None, fold=None, divisor=None):
        if product == "reference":
            exp_calls["ref"] += 1
            return calibration_records.Reader(ref_id, calibration_records.KEYS["reference"])
        if product == "reference_fold":
            return calibration_records.Reader(f"fold-{fold}", calibration_records.reference_fold_key(fold))
        raise AssertionError(product)

    def fake_ev_exp(st, m, *, product="evidence", contig=None, counts=False):
        exp_calls["ev"] += 1
        return SimpleNamespace(identity=ev_id)

    monkeypatch.setattr(calibration_records, "expected", fake_cal_exp)
    monkeypatch.setattr(evidence_records, "expected", fake_ev_exp)

    # Track _stored calls to verify _gather_reference loads one fold's 'own' at a time.
    orig_stored = calibration_tasks._stored
    fold_fields_seen: list[tuple[int, tuple[str, ...] | None]] = []

    def spy_stored(store, manifest, product, c=None, *, fold=None, fields=None):
        if product == "reference_fold":
            fold_fields_seen.append((fold, fields))
        return orig_stored(store, manifest, product, c, fold=fold, fields=fields)

    monkeypatch.setattr(calibration_tasks, "_stored", spy_stored)
    calibration_tasks._gather_reference(str(store_mono.root), contig, folds, team=1, chunk_bytes=128 << 20)
    assert fold_fields_seen == [
        (0, ("sites", "seconds", "cpu_seconds")),
        (1, ("sites", "seconds", "cpu_seconds")),
        (2, ("sites", "seconds", "cpu_seconds")),
        (0, ("own",)),
        (1, ("own",)),
        (2, ("own",)),
    ]
    monkeypatch.setattr(calibration_tasks, "_stored", calibration_tasks._DEFAULT_STORED)

    calibration_tasks._gather_reference(str(store_sh.root), contig, folds, team=1, chunk_bytes=4096)

    f_mono = store_mono.contig(contig)
    f_sh = store_sh.contig(contig)
    assert not f_mono.has(calibration_records.reference_shard_key(0, 1))
    hdr_sh = resume(f_sh, calibration_records.KEYS["reference"], ref_id).payload
    assert hdr_sh["schema"] == 1
    assert hdr_sh["sharded"] is True
    assert hdr_sh["shard_count"] == 5  # 6 samples, sample 2 empty -> 5 non-empty sample slabs
    assert all(r0 != 2 for r0, _ in hdr_sh["shard_rows"])
    assert hdr_sh["shard_rows"] == ((0, 1), (1, 2), (3, 4), (4, 5), (5, 6))
    for r0, r1 in hdr_sh["shard_rows"]:
        assert f_sh.has(calibration_records.reference_shard_key(r0, r1))
    assert "coefficients" not in hdr_sh and "markers" not in hdr_sh
    assert hdr_sh["total_cells"] == int(hdr_sh["offsets"][-1])

    # Dual-read via load_reference_cells and phase's _calibrated_reference.
    cal_mono = phase_tasks._calibrated_reference(store_mono, mf, contig)
    cal_sh = phase_tasks._calibrated_reference(store_sh, mf, contig)
    assert cal_mono is not None and cal_sh is not None
    np.testing.assert_array_equal(cal_sh.offsets, cal_mono.offsets)
    np.testing.assert_array_equal(cal_sh.markers, cal_mono.markers)
    np.testing.assert_allclose(cal_sh.coefficients, cal_mono.coefficients, rtol=RTOL, atol=ATOL)

    # reference_law still reads sites/own/sums cleanly from the sharded header.
    loo = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32)
    law_sh = calibration_records.reference_law(store_sh, mf, contig, loo)
    law_mono = calibration_records.reference_law(store_mono, mf, contig, loo)
    np.testing.assert_allclose(
        gather_laws(law_sh, np.arange(n_sites, dtype=np.int64)),
        gather_laws(law_mono, np.arange(n_sites, dtype=np.int64)),
        rtol=RTOL,
        atol=ATOL,
    )

    # Single-contig streaming (Item 2) & sharded streaming (Item 1) + zero extra expected() calls.
    exp_calls["ref"] = exp_calls["ev"] = 0
    cells_mono_mat, hdrs_mono = calibration_tasks._pooled_cells(store_mono, mf, (contig,), stream_threshold_bytes=1 << 30)
    cells_mono_str, _ = calibration_tasks._pooled_cells(store_mono, mf, (contig,), stream_threshold_bytes=1)
    cells_sh_mat, hdrs_sh_mat = calibration_tasks._pooled_cells(store_sh, mf, (contig,), stream_threshold_bytes=1 << 30)
    exp_before = dict(exp_calls)
    cells_sh_str, hdrs_sh_str = calibration_tasks._pooled_cells(store_sh, mf, (contig,), stream_threshold_bytes=1)
    assert isinstance(cells_mono_mat, observation_fit.Cells)
    assert isinstance(cells_mono_str, observation_fit.StreamedCells)
    assert isinstance(cells_sh_mat, observation_fit.Cells)
    assert isinstance(cells_sh_str, observation_fit.StreamedCells)
    # Stripped headers keep exact 4 keys (no internal sharding metadata leaks into reference_folds).
    expected_keys = {"offsets", "fold_seconds", "seconds", "cpu_seconds"}
    assert set(hdrs_mono[0]) == expected_keys
    assert set(hdrs_sh_mat[0]) == expected_keys
    assert set(hdrs_sh_str[0]) == expected_keys

    # Confirm iter_shards and iter_block_shards each stream 5 separate sample slabs in one pass.
    assert len(list(cells_sh_str.iter_shards())) == 5
    assert len(list(cells_sh_str.iter_block_shards())) == 5
    assert exp_calls == {"ref": exp_before["ref"] + 1, "ev": exp_before["ev"] + 1}

    fit_ref = observation_fit.fit(cells_mono_mat, 0.01)
    _assert_fits_close(observation_fit.fit(cells_mono_str, 0.01), fit_ref)
    _assert_fits_close(observation_fit.fit(cells_sh_mat, 0.01), fit_ref)
    _assert_fits_close(observation_fit.fit(cells_sh_str, 0.01), fit_ref)
    # No expected() calls occurred inside observation_fit.fit streaming callbacks.
    assert exp_calls == {"ref": exp_before["ref"] + 1, "ev": exp_before["ev"] + 1}

    # Direct load_coefficients/load_blocks index API also works on sharded StreamedCells.
    c0, o0 = cells_sh_str.load_coefficients(0)
    np.testing.assert_allclose(c0, cal_mono.coefficients, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(o0, cal_mono.offsets)

    # Corrupt header omitting a non-empty sample slab or referencing a missing shard raises InvariantError.
    bad_file = CheckpointFile(tmp_path / "bad.ckpt", name="bad", kind="contig")
    publish(
        bad_file,
        calibration_records.KEYS["reference"],
        ref_id,
        {
            "schema": 1,
            "offsets": np.array([0, 3, 5], dtype=np.int64),
            "sharded": True,
            "shard_count": 1,
            "shard_rows": ((0, 1),),
            "total_cells": 5,
        },
    )
    with pytest.raises(InvariantError, match="missing"):
        calibration_records.load_reference_cells(bad_file, calibration_records.KEYS["reference"], ref_id)
    publish(
        bad_file,
        calibration_records.reference_shard_key(0, 1),
        ref_id,
        {
            "schema": 1,
            "row_start": 0,
            "row_stop": 1,
            "offsets": np.array([0, 3], dtype=np.int64),
            "coefficients": np.ones((3, 4), dtype=np.float64),
            "markers": np.array([0, 1, 2], dtype=np.int32),
        },
    )
    with pytest.raises(InvariantError, match="omits"):
        calibration_records.load_reference_cells(bad_file, calibration_records.KEYS["reference"], ref_id)


def test_gather_reference_predictions_release():
    """gather_reference_predictions(..., release=True) releases each fold's 'own' while matching non-release."""
    rng = np.random.default_rng(44702)
    p0 = {"sites": np.array([0, 3], dtype=np.int64), "own": rng.random((4, 2, 2)).astype(np.float32)}
    p1 = {"sites": np.array([1, 2], dtype=np.int64), "own": rng.random((4, 2, 2)).astype(np.float32)}
    ref = calibration_tasks.gather_reference_predictions([p0, p1], "c1")
    parts = [dict(p0), dict(p1)]
    got = calibration_tasks.gather_reference_predictions(parts, "c1", release=True)
    assert parts == [None, None]
    np.testing.assert_array_equal(got.sites, ref.sites)
    np.testing.assert_allclose(got.own, ref.own, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(got.sums, ref.sums, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Item 3: contamination soft_bins stays int16 + lazy per-library concatenation
# ---------------------------------------------------------------------------


def test_contamination_soft_sites_preserves_int16():
    """_soft_sites keeps int16 bins (and narrows legacy int64 in range) without widening during concatenation."""
    rng = np.random.default_rng(44703)
    bins_i16 = rng.integers(0, contam_science.Q_BINS, size=30, dtype=np.int16)
    alt = rng.integers(0, 10, size=30, dtype=np.int32)
    depth = alt + rng.integers(0, 10, size=30, dtype=np.int32)
    law = rng.dirichlet([1.0, 1.0, 1.0], size=30).astype(np.float32)
    payload = {
        "soft_sites": np.array([12, 0, 18], dtype=np.int64),
        "soft_bins": bins_i16,
        "soft_alt": alt,
        "soft_depth": depth,
        "soft_law": law,
    }
    restored = contam_stage._soft_sites(payload)
    assert restored[0].bins.dtype == np.int16
    assert restored[2].bins.dtype == np.int16
    merged = contam_science.SoftSites.concatenate([restored[0], restored[2]])
    assert merged.bins.dtype == np.int16
    # Legacy int64 payload also narrows cleanly to int16 and gives identical posterior.
    legacy = dict(payload, soft_bins=bins_i16.astype(np.int64))
    restored_legacy = contam_stage._soft_sites(legacy)
    assert restored_legacy[0].bins.dtype == np.int16
    p = np.stack([np.full(contam_science.Q_BINS, 0.02), np.full(contam_science.Q_BINS, 0.5), np.full(contam_science.Q_BINS, 0.97)])
    assert restored[0].posterior(p)[0] == pytest.approx(restored_legacy[0].posterior(p)[0], rel=RTOL, abs=ATOL)


# ---------------------------------------------------------------------------
# Items 4 & 5: gap_refit & selection in-place chunked GL mixing + gap_ev release + observed reuse
# ---------------------------------------------------------------------------


def test_gap_refit_and_selection_in_place_mixing_and_release(monkeypatch):
    """Chunked in-place GL mixing matches unchunked mix_likelihoods, guards aliasing, and releases gap_ev."""
    rng = np.random.default_rng(44704)
    gl_raw = rng.uniform(0.05, 1.0, size=(7, 53, 3)).astype(np.float64)
    law = rng.dirichlet([2.0, 2.0, 2.0], size=(7, 53))[..., [0, 2]].astype(np.float64)
    eps, mis = 0.03, 0.01
    bg = obs_science.background_likelihoods(gl_raw, law)
    expected = obs_science.mix_likelihoods(gl_raw, bg, eps, mis)

    # Aliased read-only / shared array must be copied before in-place edit.
    alias = gl_raw.view()
    priv = gap_refit._ensure_private_gl(alias, gl_raw)
    assert not np.shares_memory(priv, gl_raw)
    gap_refit._mix_gl_in_place(priv, law, eps, mis, chunk_bytes=256)
    np.testing.assert_allclose(priv, expected, rtol=RTOL, atol=ATOL)

    # Selection chunked in-place mixing (both forward and reversed).
    for rev in (False, True):
        buf = gl_raw.copy()
        selection_tasks._mix_refit_gl_in_place(buf, law, eps, mis, reverse_alleles=rev, chunk_bytes=256)
        ref_in = gl_raw.copy()
        if rev:
            ref_in = ref_in[..., ::-1].copy()
        ref_out = obs_science.mix_likelihoods(ref_in, bg, eps, mis)
        np.testing.assert_allclose(buf, ref_out, rtol=RTOL, atol=ATOL)

    # Verify gap_refit_components drops its GapEvidence reference before solving the last active component.
    ev_ref: list[weakref.ref] = []

    class _TrackedGapEvidence(gap_refit.GapEvidence):
        pass

    pos = np.arange(6, dtype=np.int64) * 100
    gl_small = np.ones((2, 6, 3), dtype=np.float64) / 3.0
    obs_small = np.ones((2, 6), dtype=np.bool_)
    loo_small = np.full((2, 6, 2), 0.25, dtype=np.float32)

    def fake_open(_src):
        inst = _TrackedGapEvidence(pos, gl_small, obs_small, loo_small, outlier_rate=0.01)
        ev_ref.append(weakref.ref(inst))
        return inst

    alive_during_solve: list[bool] = []

    def fake_solve(*args, **kwargs):
        alive_during_solve.append(ev_ref[0]() is not None)
        return SimpleNamespace(
            iterations=1,
            relapse_budget_exhausted=False,
            unmasked=np.zeros((2, 2), dtype=np.bool_),
            nondrop_passed=np.zeros((2, 2), dtype=np.bool_),
            recovered=np.zeros((2, 2), dtype=np.bool_),
            called_counts=np.zeros(2, dtype=np.int64),
            calls=np.zeros((2, 6), dtype=np.int8),
        )

    monkeypatch.setattr(gap_refit, "open_gap_evidence", fake_open)
    monkeypatch.setattr(gap_refit, "gap_refit_component", fake_solve)
    p0 = PreparedPanel(
        block=0,
        site_start=0,
        positions=pos[:3],
        kept=np.ones(3, dtype=np.bool_),
        released=np.zeros((1, 3), dtype=np.int8),
        inference=np.zeros((1, 3), dtype=np.int8),
        alt_probability=np.full((1, 3), 0.1, dtype=np.float64),
        support=np.ones((1, 3), dtype=np.float64),
    )
    p1 = PreparedPanel(
        block=1,
        site_start=3,
        positions=pos[3:],
        kept=np.ones(3, dtype=np.bool_),
        released=np.zeros((1, 3), dtype=np.int8),
        inference=np.zeros((1, 3), dtype=np.int8),
        alt_probability=np.full((1, 3), 0.1, dtype=np.float64),
        support=np.ones((1, 3), dtype=np.float64),
    )
    comp = FounderComponent(start=0, stop=2, rows=np.zeros((2, 2), dtype=np.int32))
    gmap = ChromosomeGeneticMap(
        "c1", np.array([0, 1000], dtype=np.int64), np.array([0.0, 1e-5], dtype=np.float64),
    )
    gap_refit.gap_refit_components(
        (comp,), (p0, p1), None, (), gmap, gap_refit.GapRefitSource(root="x", contig="c1", unknown_mass=0.01),
    )
    assert alive_during_solve == [False]


# ---------------------------------------------------------------------------
# Item 6: refit.records.site_class_overrides site chunking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inverse", [0.0, 12.0])
def test_site_class_overrides_chunked_parity(tmp_path: Path, inverse: float):
    """Chunked site_class_overrides matches unchunked output and opens counts once when streamed."""
    rng = np.random.default_rng(44706)
    n_samples, n_sites = 5, 40
    class_sites = np.sort(rng.choice(n_sites, size=19, replace=False)).astype(np.int64)
    conv = np.array([0.05, 0.2], dtype=np.float64)
    mis = np.array([0.1], dtype=np.float64)
    weights = rng.dirichlet(np.ones(1 + 2 * len(conv) + len(mis)), size=len(class_sites))
    site = SiteMiss(
        sites=np.empty(0, dtype=np.int64),
        rates=np.empty(0, dtype=np.float64),
        homozygote_factor=0.0,
        class_sites=class_sites,
        class_weights=weights,
        conversion_grid=conv,
        misfit_grid=mis,
    )
    counts = rng.integers(0, 8, size=(n_samples, n_sites, 2), dtype=np.int32)
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    ev = SimpleNamespace(
        counts=counts,
        positions=np.arange(n_sites, dtype=np.int64) * 100,
        loo_frequencies=loo,
    )
    painting = SimpleNamespace(components=())
    rm = SimpleNamespace(
        error_and_heterozygote=lambda: (np.full(n_samples, 0.01), np.full(n_samples, 0.5)),
        heterozygote_inverse_concentration=inverse,
    )
    store = CheckpointStore(tmp_path / "run")
    s_ref, gl_ref = refit_records.site_class_overrides(
        store, {}, "c1", ev, site, corrected_rows=(1,), painting=painting, read_model=rm, chunk_bytes=1 << 26,
    )
    s_chk, gl_chk = refit_records.site_class_overrides(
        store, {}, "c1", ev, site, corrected_rows=(1,), painting=painting, read_model=rm, chunk_bytes=512,
    )
    np.testing.assert_array_equal(s_chk, s_ref)
    assert np.isnan(gl_chk[1]).all() and np.isnan(gl_ref[1]).all()
    keep = np.array([0, 2, 3, 4])
    np.testing.assert_allclose(gl_chk[keep], gl_ref[keep], rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Item 7: vcf._read drops decoded site-major chunks immediately after transposing
# ---------------------------------------------------------------------------


def test_vcf_read_releases_chunks_and_preserves_order(monkeypatch):
    """vcf._read clears window tuples/chunks immediately while preserving counts and sample_order."""
    rng = np.random.default_rng(44707)
    header = vcf_stage.VcfHeader(sample_ids=("b", "a", "c", "d"), contigs=("c1",), lengths={"c1": 1000}, has_allele_depths=True)
    blk0 = rng.integers(0, 20, size=(3, 4, 2), dtype=np.int32)
    blk1 = rng.integers(0, 20, size=(2, 4, 2), dtype=np.int32)
    chunk_list = [blk0, blk1]
    pos = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    monkeypatch.setattr(vcf_stage, "_decode_window", lambda *a: (pos, chunk_list, None, 1, 2, 3))
    order = np.array([1, 0, 2, 3], dtype=np.int64)
    reads = vcf_stage._read("fake.vcf.gz", "c1", 1, None, with_payload=False, sample_order=order, canonical_ids=("a", "b", "c", "d"), header=header)
    assert chunk_list == []
    expected = np.transpose(np.concatenate([blk0, blk1], axis=0)[:, order, :], (1, 0, 2))
    np.testing.assert_array_equal(reads.counts, expected)
    assert reads.dropped["not_snp"] == 1 and reads.dropped["multiallelic"] == 2 and reads.dropped["duplicate_position"] == 3


# ---------------------------------------------------------------------------
# Item 8: pedigree.decision._contig_observed_counts coalesces unsorted/duplicate rows
# ---------------------------------------------------------------------------


def test_pedigree_decision_coalesces_unsorted_and_duplicate_parent_rows(monkeypatch):
    """_contig_observed_counts sorts and deduplicates parent_rows before coalescing contiguous spans."""
    seen_spans: list[tuple[int, int]] = []
    obs = np.array(
        [[1, 0, 1], [1, 1, 1], [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        dtype=np.bool_,
    )
    monkeypatch.setattr(evidence_records, "open_arrays", lambda *a, **k: nullcontext({"observed": obs}))
    orig_counts = ped_decision.observation_counts

    def spy_counts(arr, axis=1, *, rows=None):
        seen_spans.append(rows)
        return orig_counts(arr, axis=axis, rows=rows)

    monkeypatch.setattr(ped_decision, "observation_counts", spy_counts)
    store = SimpleNamespace(contig=lambda _c: None)
    got = ped_decision._contig_observed_counts(store, "c1", "id", 6, (5, 3, 4, 3, 1, 0))
    assert seen_spans == [(0, 2), (3, 6)]
    np.testing.assert_array_equal(got, np.array([2, 3, 0, 1, 1, 2], dtype=np.int64))


# ---------------------------------------------------------------------------
# Item 10: exchange._panel_digest 32-byte canonical BLAKE2b keys
# ---------------------------------------------------------------------------


def test_exchange_panel_digest_canonical_and_compact():
    """_panel_digest yields 32-byte BLAKE2b digests equivalent to orders.panel_key."""
    p = np.array([[2, 0, 1], [0, 1, 2], [2, 0, 1]], dtype=np.int64)
    p_perm = p[[1, 2, 0]]
    p_diff_mult = np.array([[2, 0, 1], [0, 1, 2], [0, 1, 2]], dtype=np.int64)
    d = exchange._panel_digest(p)
    assert isinstance(d, bytes) and len(d) == 32
    assert d == exchange._panel_digest(p_perm)
    assert d == exchange._panel_digest(p.astype(np.int32).tolist())
    assert d != exchange._panel_digest(p_diff_mult)
    assert orders.panel_key(p) == orders.panel_key(p_perm)
    # Distinct zero-width shapes remain distinct.
    assert exchange._panel_digest(np.empty((2, 0), dtype=np.int64)) != exchange._panel_digest(np.empty((3, 0), dtype=np.int64))
    # Ragged fallback.
    assert exchange._panel_digest([[1, 2], [3]]) == exchange._panel_digest([[3], [1, 2]])


# ---------------------------------------------------------------------------
# Item 11: phase.read_state_builder reuses resident counts (ndarray & PairArray)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_pair_array", [False, True])
def test_phase_read_state_builder_reuses_resident_counts(tmp_path: Path, monkeypatch, use_pair_array: bool):
    """read_state_builder reuses evidence.counts without calling load_arrays when read_setup is provided."""
    rng = np.random.default_rng(44711)
    n_samples, n_sites = 4, 120
    counts = rng.integers(0, 4, size=(n_samples, n_sites, 2), dtype=np.int32)
    positions = np.arange(n_sites, dtype=np.int64) * 500 + 100
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3)).astype(np.float64)
    gl /= gl.sum(axis=2, keepdims=True)
    loo = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32)
    ev_id = "v" * 64
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    decisions = EvidenceDecisions(
        contig="c1",
        input_positions=positions,
        dropped={},
        site_quality=SiteQualityDecision(
            enabled=False, applied=False, reason="disabled", kept=np.ones(n_sites, dtype=bool),
        ),
        sample_quality=None,
        read_model=ReadModelDecision(
            applied=False,
            selected=None,
            fallback_reason="disabled",
            fold_observations=(0, 0),
            observations_used=0,
            high_depth_excluded=0,
        ),
    )
    publish(
        file,
        "evidence",
        ev_id,
        {
            "schema": evidence_records.SCHEMA,
            "contig": "c1",
            "sample_ids": [f"s{i}" for i in range(n_samples)],
            "gl_encoding": "dense",
            "positions": positions,
            "counts": counts,
            "likelihoods": gl,
            "observed": counts.sum(axis=2) > 0,
            "decisions": to_payload(decisions),
        },
    )
    params = PaintingParameters(read_classes=5)
    law = reads_science.no_survival(params.read_state)
    law_dict = dict(grid=law.grid, weights=law.weights, loss=law.loss, status=law.status, fitted_loss=law.fitted_loss, carry_bp=law.carry_bp)
    setup = dict(library=[0] * n_samples, survival=law_dict, survivals=(law_dict,), splits=[],
                 samples=read_state._sample_summary("c1", decisions, counts.sum(axis=2, dtype=np.int32)))
    painting = SimpleNamespace(parameters=params, allele_misread=0.0, components=())

    # Reference via read_state.stage_builder.
    cohort = painting_cohort(painting, positions, loo)
    ref = read_state.stage_builder(lambda *a, **k: None, file, ev_id, cohort, None, params, unit_batches=True, read_setup=setup)

    if use_pair_array:
        coded = build_likelihoods(counts, np.full(n_samples, 0.01), np.full(n_samples, 0.5), 0.0, 64)
        counts_view, obs_view = pair_views(coded, counts)
        ev = SimpleNamespace(
            contig="c1",
            sample_ids=tuple(f"s{i}" for i in range(n_samples)),
            positions=positions,
            likelihoods=coded,
            observed=obs_view,
            counts=counts_view,
            loo_frequencies=loo,
        )
    else:
        ev = SimpleNamespace(
            contig="c1",
            sample_ids=tuple(f"s{i}" for i in range(n_samples)),
            positions=positions,
            likelihoods=gl,
            observed=counts.sum(axis=2) > 0,
            counts=counts,
            loo_frequencies=loo,
        )

    def forbid_load_arrays(*args, **kwargs):
        raise AssertionError("evidence_records.load_arrays must not be called when resident counts are reused")

    monkeypatch.setattr(evidence_records, "load_arrays", forbid_load_arrays)
    # Both grids may borrow the checked source. Only the painting grids materialise the contiguous count tensor.
    repainted = read_state.stage_builder(
        None, file, ev_id, cohort, None, replace(params, reference_grid=True),
        read_setup=setup, corrected_rows=(1,), resident=(ev.counts, ev.positions),
    )
    np.testing.assert_array_equal(repainted.counts, counts)
    np.testing.assert_allclose(repainted.covering, counts.sum(axis=2).mean(axis=1) / 2, rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(repainted.corrected, [False, True, False, False])

    # Setting up phase should no longer decode even a slab of paired counts for the depth statistics.
    with monkeypatch.context() as guard:
        if use_pair_array:
            guard.setattr(type(ev.counts), "gather", forbid_load_arrays)
        built = phase_tasks.read_state_builder(painting, ev, file, ev_id, read_setup=lambda: setup)()
    if not use_pair_array:
        assert built.counts is counts
    np.testing.assert_allclose(built.covering, ref.covering, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(built.error_rate, ref.error_rate, rtol=RTOL, atol=ATOL)
    rows = np.array([0, 2, 3], dtype=np.int64)
    sites = np.array([1, 5, 10, 23], dtype=np.int64)
    np.testing.assert_allclose(built.foreign_counts(rows, sites), ref.foreign_counts(rows, sites), rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(built._bypassed(rows, 0, n_sites), ref._bypassed(rows, 0, n_sites))


# ---------------------------------------------------------------------------
# Item 12: calibration lazy held batches, read_chain checkpointed parents, label_continuity budget
# ---------------------------------------------------------------------------


def test_calibration_fold_view_lazy_held_and_drop(monkeypatch):
    """_fold_view uses _LazyHeldBatches above SCORE_CHUNK_BYTES or when cache_held=False, matching cached batches."""
    rng = np.random.default_rng(44712)
    n_samples, n_sites = 5, 18
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3)).astype(np.float64)
    obs = rng.random((n_samples, n_sites)) < 0.8
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    ev = SimpleNamespace(likelihoods=gl, observed=obs, loo_frequencies=loo)
    states = SimpleNamespace(site_indices=np.arange(n_sites, dtype=np.int64))
    bins = SimpleNamespace(n_bins=3, starts=np.array([0, 6, 12]), stops=np.array([6, 12, 18]))
    sites = np.arange(n_sites, dtype=np.int64)

    cached_view = calibration._fold_view(states, bins, sites, ev, 0, 3, 2, lambda *a, **k: None, cache_held=True, held_budget_bytes=1 << 20)
    assert isinstance(cached_view[5], dict)
    lazy_view = calibration._fold_view(states, bins, sites, ev, 0, 3, 2, lambda *a, **k: None, cache_held=False)
    assert isinstance(lazy_view[5], calibration._LazyHeldBatches)
    monkeypatch.setattr(calibration, "SCORE_CHUNK_BYTES", 1)
    budget_view = calibration._fold_view(states, bins, sites, ev, 0, 3, 2, lambda *a, **k: None, cache_held=True)
    assert isinstance(budget_view[5], calibration._LazyHeldBatches)

    for start in (0, 2, 4):
        g_c, s_c, b_c = cached_view[5][start]
        g_l, s_l, b_l = lazy_view[5].pop(start)
        g_b, s_b, b_b = budget_view[5][start]
        np.testing.assert_allclose(g_l, g_c, rtol=RTOL, atol=ATOL)
        np.testing.assert_array_equal(s_l, s_c)
        np.testing.assert_allclose(b_l, b_c, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(g_b, g_c, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("width", [1, 5])
@pytest.mark.parametrize("stride", [2, 3, 4, 7])
def test_read_viterbi_checkpointed_parents_exact_parity(width: int, stride: int):
    """_read_viterbi_kernel with checkpointed seg_parents matches stride=1 exactly across directions, width, and ties."""
    from tests.methods.painting.test_w3h_painting_refit_perf import _random_read_chain_problem

    base = _random_read_chain_problem(44713 + width * 100 + stride, n_samples=3, n_labels=4, n_bins=19, width=width)
    em = base[0].copy()
    # Inject exact ties and an all--inf bin.
    em[:, :, 5] = -3.0
    em[1, :, 11] = -np.inf
    args_prefix = (em, *base[1:])
    bypass = np.array([False, True, False], dtype=np.bool_) if width > 1 else None

    for both, rev, orig_ord in ((False, False, False), (False, True, False), (False, True, True), (True, False, False)):
        args = (*args_prefix, 1e-9, rev)
        ref = read_chain.read_viterbi_kernel(*args, both=both, bypass=bypass, checkpoint_stride=1, original_order=orig_ord)
        got = read_chain.read_viterbi_kernel(*args, both=both, bypass=bypass, checkpoint_stride=stride, original_order=orig_ord)
        np.testing.assert_array_equal(got, ref)

    # K=30, B=4000 checkpoints uint16 parents even when width == 1, shrinking working_set_bytes.
    assert read_chain.viterbi_checkpoint_stride(4000, 61 * 61, 1) > 1
    assert read_chain.working_set_bytes(61, 4000, 1, search=True) < 4000 * 61 * 61 * 2


def test_label_continuity_trial_maps_lru_eviction_parity(monkeypatch):
    """relabel_component with _TRIAL_MAPS_BUDGET_BYTES=1 (evicting LRU) matches the 256 MiB default identically."""
    from tests.methods.painting.test_continuity_and_sharing import _exchange, _relabel

    assert label_continuity._TRIAL_MAPS_BUDGET_BYTES == 256 << 20
    panel, ev, _, params, model = _exchange(cut=30, fixed_homologue=False)
    ref_panel, ref_cont = _relabel(panel, ev, params, model, batch=2, cache=0)
    monkeypatch.setattr(label_continuity, "_TRIAL_MAPS_BUDGET_BYTES", 1)
    got_panel, got_cont = _relabel(panel, ev, params, model, batch=2, cache=0)
    np.testing.assert_array_equal(got_panel.inference, ref_panel.inference)
    assert got_cont.switches_before == ref_cont.switches_before
    assert got_cont.switches_after == ref_cont.switches_after
    assert got_cont.moves == ref_cont.moves


def test_pedigree_records_uses_stamp_scope_and_scoped_map(tmp_path: Path, monkeypatch):
    """pedigree.records.contig_causes wraps _per_contig_upstream in stamp_scope() + scoped_map()."""
    from haplotype_reconstruction.stages import record_support
    from haplotype_reconstruction.stages.painting import calibration_records as cal_rec
    from haplotype_reconstruction.stages.painting import contamination_records as contam_rec
    from haplotype_reconstruction.stages.painting import records as paint_rec
    from haplotype_reconstruction.stages.painting import repaint_records as rep_rec
    from haplotype_reconstruction.stages.pedigree import records as ped_rec

    store = CheckpointStore(tmp_path / "run")
    contigs = ("c1", "c2")
    for c in contigs:
        f = store.contig(c)
        f.put(rep_rec.REFIT_REFERENCE, {"schema": 1})
    manifest = {
        "contigs": list(contigs),
        "excluded_contigs": [],
        "sample_ids": ["s0", "s1"],
        "parameters": {
            "painting": to_payload(PaintingParameters()),
            "founder_refit": to_payload(RefitParameters()),
        },
        "numerical_policy": to_payload(NumericalPolicy.current()),
        "ties": {"reverse": False, "keep": ()},
    }
    monkeypatch.setattr(contam_rec, "expected", lambda *a, **k: SimpleNamespace(identity="contam-id"))
    monkeypatch.setattr(cal_rec, "result_reader", lambda *a, **k: SimpleNamespace(identity="cal-id"))
    monkeypatch.setattr(ped_rec, "scoped_map", lambda fn, items: [fn(x) for x in items])
    scope_states: list[bool] = []

    def spy_bound_upstream(*args, **kwargs):
        scope_states.append(record_support._STAMP_SCOPE.get() is not None)
        raise RuntimeError("stop-after-check")

    monkeypatch.setattr(paint_rec, "bound_upstream", spy_bound_upstream)
    with pytest.raises(RuntimeError, match="stop-after-check"):
        ped_rec.contig_causes(store, manifest)
    assert scope_states == [True]


def test_read_inputs_deep_rows_lru_bounded(monkeypatch):
    """ReadEmissionBuilder._deep_rows bounds its LRU cache to _DEEP_CACHE_BYTES and refreshes on hit."""
    from collections import OrderedDict

    from haplotype_reconstruction.science.painting import read_inputs

    assert read_inputs._DEEP_CACHE_BYTES == 16 << 20
    monkeypatch.setattr(read_inputs, "_DEEP_CACHE_BYTES", 8)
    calls: list[tuple[int, int, int]] = []

    def fake_deep(_counts, rows, first, last, _minor, _tail):
        calls.append((len(rows), int(first), int(last)))
        return np.zeros(len(rows), dtype=np.bool_)

    monkeypatch.setattr(read_inputs.reads, "deep_count_rows", fake_deep)
    builder = object.__new__(read_inputs.ReadEmissionBuilder)
    builder.counts = None
    builder.minor = 1
    builder.parameters = SimpleNamespace(deep_tail=1e-3)
    builder._deep = OrderedDict()
    builder._deep_bytes = 0

    rows4 = np.arange(4, dtype=np.int64)
    builder._deep_rows(rows4, 0, 10)
    builder._deep_rows(rows4, 10, 20)
    assert builder._deep_bytes == 8 and len(builder._deep) == 2
    # Hit refreshes (0, 10) so (10, 20) is evicted when (20, 30) is inserted.
    builder._deep_rows(rows4, 0, 10)
    assert len(calls) == 2
    builder._deep_rows(rows4, 20, 30)
    assert builder._deep_bytes == 8 and len(builder._deep) == 2
    builder._deep_rows(rows4, 0, 10)
    assert len(calls) == 3
    builder._deep_rows(rows4, 10, 20)
    assert len(calls) == 4
    # Single entry larger than cap is computed without evicting existing cached entries.
    rows12 = np.arange(12, dtype=np.int64)
    out = builder._deep_rows(rows12, 0, 5)
    assert out.shape == (12,) and builder._deep_bytes == 8 and len(builder._deep) == 2


# ---------------------------------------------------------------------------
# ADV47-08 regression tests (F47-05)
# ---------------------------------------------------------------------------


def _populate_reference_contig(
    store: CheckpointStore,
    contig: str,
    rng: np.random.Generator,
    positions: np.ndarray,
    n_samples: int,
    ev_id: str,
    *,
    empty_sample: int | None = None,
) -> tuple[int, ...]:
    n_sites = len(positions)
    sample_ids = [f"s{i}" for i in range(n_samples)]
    file = store.contig(contig)
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3)).astype(np.float64)
    gl /= gl.sum(axis=2, keepdims=True)
    observed = rng.random((n_samples, n_sites)) < 0.85
    if empty_sample is not None:
        observed[empty_sample, :] = False
    publish(
        file,
        evidence_records.EVIDENCE,
        ev_id,
        {
            "schema": evidence_records.SCHEMA,
            "contig": contig,
            "sample_ids": sample_ids,
            "gl_encoding": "dense",
            "positions": positions.astype(np.int64),
            "likelihoods": gl,
            "observed": observed,
        },
    )
    own_full = rng.dirichlet([3.0, 2.0, 3.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    folds = (0, 1, 2)
    for f in folds:
        cols = np.arange(f, n_sites, 3, dtype=np.int64)
        publish(
            file,
            calibration_records.reference_fold_key(f),
            f"fold-{contig}-{f}",
            {
                "schema": 1,
                "sites": cols,
                "own": np.ascontiguousarray(own_full[:, cols, :]),
                "seconds": 0.1,
                "cpu_seconds": 0.05,
            },
        )
    return folds


def test_adv47_08_01_single_pass_block_shards_and_parity(tmp_path: Path, monkeypatch):
    """ADV47-08-01: _iter_block_shards reads each reference shard once across multi-band/skewed/compact contigs."""
    n_samples = 6
    # c1: multi-coarse-band (~8 bands); c2: skewed (nearly all sites in band 0, 1 far marker); c3: compact (1 band);
    # c4: unsharded mixed alongside sharded contigs.
    pos_map = {
        "c1": 10_000 + np.arange(200, dtype=np.int64) * 20_000,
        "c2": np.concatenate([10_000 + np.arange(179, dtype=np.int64) * 500, np.array([2_600_000], dtype=np.int64)]),
        "c3": 10_000 + np.arange(150, dtype=np.int64) * 1_000,
        "c4": 10_000 + np.arange(90, dtype=np.int64) * 15_000,
    }
    contigs = ("c1", "c2", "c3", "c4")
    store = CheckpointStore(tmp_path / "run")
    store.bind_layout()
    manifest = {"schema": 1, "contigs": list(contigs), "sample_ids": [f"s{i}" for i in range(n_samples)], "excluded_contigs": []}
    store.run.put("manifest/run", manifest)

    rng = np.random.default_rng(470801)
    ev_ids = {c: f"e-{c}" for c in contigs}
    ref_ids = {c: f"r-{c}" for c in contigs}
    for c in contigs:
        _populate_reference_contig(store, c, rng, pos_map[c], n_samples, ev_ids[c], empty_sample=(2 if c == "c1" else None))

    def fake_cal_exp(st, m, *, product="calibration", contig=None, fold=None, divisor=None):
        if product == "reference":
            return calibration_records.Reader(ref_ids[contig], calibration_records.KEYS["reference"])
        if product == "reference_fold":
            return calibration_records.Reader(f"fold-{contig}-{fold}", calibration_records.reference_fold_key(fold))
        raise AssertionError(product)

    monkeypatch.setattr(calibration_records, "expected", fake_cal_exp)
    monkeypatch.setattr(evidence_records, "expected", lambda st, m, *, product="evidence", contig=None, counts=False: SimpleNamespace(identity=ev_ids[contig]))

    for c in contigs:
        chunk = 128 << 20 if c == "c4" else 4096
        calibration_tasks._gather_reference(str(store.root), c, (0, 1, 2), team=1, chunk_bytes=chunk)

    expected_shard_keys: dict[tuple[str, str], int] = {}
    max_shard_cells = 0
    for c in ("c1", "c2", "c3"):
        hdr = resume(store.contig(c), calibration_records.KEYS["reference"], ref_ids[c]).payload
        assert hdr["sharded"] is True
        for r0, r1 in hdr["shard_rows"]:
            expected_shard_keys[(c, calibration_records.reference_shard_key(r0, r1))] = 0
            max_shard_cells = max(max_shard_cells, int(hdr["offsets"][r1] - hdr["offsets"][r0]))

    cells_mat, _ = calibration_tasks._pooled_cells(store, manifest, contigs, stream_threshold_bytes=1 << 30)
    cells_str, _ = calibration_tasks._pooled_cells(store, manifest, contigs, stream_threshold_bytes=1)
    assert isinstance(cells_mat, observation_fit.Cells)
    assert isinstance(cells_str, observation_fit.StreamedCells)

    # Fit once on monolithic cells and compare sampling_uncertainty at an interior theta (non-None d_se & epsilon_se).
    theta = np.r_[np.linspace(0.03, 0.12, n_samples), 0.04]
    common = 0.06
    observed = np.diff(cells_mat.offsets) > 0
    hess = observation_fit.derivatives(cells_mat, theta)[2]
    corr_ref, win_ref = observation_fit.sampling_uncertainty(cells_mat, theta, common, observed, hessian=hess)

    coeff_iter_calls: list[str] = []
    block_iter_calls: list[str] = []
    block_shard_reads = dict(expected_shard_keys)
    orig_iter = calibration_records.iter_reference_shards
    orig_read_items = calibration_records.read_items

    def spy_iter(file, key, identity, **kw):
        fields = tuple(kw.get("fields", ()))
        if "markers" in fields:
            block_iter_calls.append(file.name)
        else:
            coeff_iter_calls.append(file.name)
        yield from orig_iter(file, key, identity, **kw)

    def spy_read_items(file, key, identity, names, **kw):
        if "/shard/" in key and "markers" in tuple(names):
            block_shard_reads[(file.name, key)] = block_shard_reads.get((file.name, key), 0) + 1
        return orig_read_items(file, key, identity, names, **kw)

    monkeypatch.setattr(calibration_records, "iter_reference_shards", spy_iter)
    monkeypatch.setattr(calibration_records, "read_items", spy_read_items)

    corr_str, win_str = observation_fit.sampling_uncertainty(cells_str, theta, common, observed, hessian=hess)
    # 1 pass per sharded contig for _common_information (coefficients) and 1 pass for _iter_block_shards (never per band).
    assert coeff_iter_calls == ["c1", "c2", "c3"]
    assert block_iter_calls == ["c1", "c2", "c3"]
    assert all(cnt == 1 for cnt in block_shard_reads.values())
    assert corr_str == pytest.approx(corr_ref, rel=RTOL, abs=ATOL)
    assert win_ref and set(win_str) == set(win_ref)
    for k, rwin in win_ref.items():
        gwin = win_str[k]
        assert gwin["blocks"] == rwin["blocks"]
        for fld in ("d_se", "epsilon_se", "correlation", "d_interval", "epsilon_interval"):
            if rwin[fld] is None:
                assert gwin[fld] is None
            else:
                np.testing.assert_allclose(gwin[fld], rwin[fld], rtol=RTOL, atol=ATOL)
    assert all(w["d_se"] is not None and w["epsilon_se"] is not None for w in win_ref.values())

    # Full fit parity (sample_rate_profile stops at rise - PROFILE_NLL_RISE <= 1e-8 in _sample_profile_ranges,
    # so allow 1e-7/1e-8 there while keeping sandwich/rates at RTOL/ATOL) and per-shard size bound.
    for coeffs_s, _, _, _, tok in cells_str.iter_block_shards():
        if tok in (0, 1, 2):
            assert len(coeffs_s) <= max_shard_cells
    fit_str = observation_fit.fit(cells_str, 0.01)
    fit_mat = observation_fit.fit(cells_mat, 0.01)
    np.testing.assert_allclose(fit_str["sample_rate_profile"], fit_mat["sample_rate_profile"], rtol=1e-7, atol=1e-8)
    _assert_fits_close(
        dict(fit_str, sample_rate_profile=fit_mat["sample_rate_profile"]),
        fit_mat,
    )

    # Legacy 4-tuple StreamedCells contract remains supported and mismatched n_slots raises ValueError.
    legacy = observation_fit.StreamedCells(
        offsets=cells_str.offsets,
        n_contigs=cells_str.n_contigs,
        load_coefficients=cells_str.load_coefficients,
        load_blocks=cells_str.load_blocks,
    )
    _, win_leg = observation_fit.sampling_uncertainty(legacy, theta, common, observed, hessian=hess)
    for k in win_ref:
        assert win_leg[k]["blocks"] == win_ref[k]["blocks"]
        for fld in ("d_se", "epsilon_se"):
            if win_ref[k][fld] is None:
                assert win_leg[k][fld] is None
            else:
                np.testing.assert_allclose(win_leg[k][fld], win_ref[k][fld], rtol=RTOL, atol=ATOL)

    bad_shards = list(cells_str.iter_block_shards())[:2]
    assert bad_shards[0][4] == bad_shards[1][4]
    mismatch = calibration_tasks._ShardedStreamedCells(
        offsets=cells_str.offsets,
        n_contigs=1,
        load_coefficients=cells_str.load_coefficients,
        load_blocks=cells_str.load_blocks,
        block_shards_factory=lambda: iter([bad_shards[0], (*bad_shards[1][:3], bad_shards[1][3] + 10, bad_shards[1][4])]),
    )
    with pytest.raises(ValueError, match="slot count"):
        observation_fit.sampling_uncertainty(mismatch, theta, common, observed, hessian=hess)


def test_adv47_08_02_run_detection_binds_code_identity(tmp_path: Path, monkeypatch):
    """ADV47-08-02: run_detection includes science.shared.reads + read_state code identity in det_id and cache key."""
    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
    from haplotype_reconstruction.store import identity as source_identity
    from haplotype_reconstruction.store.protocol import bind_payload_identity
    from tests.platform.test_447_stages_a import _base_manifest

    closure = source_identity.code_dependency_identity(read_state._DETECTION_CODE_ROOTS, pinned=False)
    assert "haplotype_reconstruction.science.shared.reads" in closure.modules
    assert "haplotype_reconstruction.stages.painting.read_state" in closure.modules

    store = CheckpointStore(tmp_path / "run")
    contigs = ("c1",)
    store.run.put("meta", {"v": 1})
    bind_payload_identity(store.contig("c1"), "payload-c1")
    store.contig("c1").put(evidence_records.READ_SHARING, {"v": 1})
    mf = _base_manifest(contigs, frozen=True)
    settings = ReadStateParameters()

    digest_val = ["code-v1"]
    bins_val = [3]
    code_calls = [0]

    def fake_code_id(modules, **kw):
        code_calls[0] += 1
        return SimpleNamespace(digest=digest_val[0])

    monkeypatch.setattr(read_state, "code_dependency_identity", fake_code_id)
    monkeypatch.setattr(evidence_records, "load_read_sharing", lambda f, eid: SimpleNamespace(samples=10))
    monkeypatch.setattr(read_state.reads, "structural_bins", lambda s: bins_val[0])
    read_state._DETECTION_CACHE.clear()
    try:
        # Unfixed sources: code digest change invalidates both in-process cache and persisted det_id.
        monkeypatch.setattr(source_identity, "_SOURCES_FIXED", False)
        d1 = read_state.run_detection(store, mf, settings)
        keys1 = sorted(k for k in store.run.keys() if k.startswith("painting/read_detection/"))
        assert len(keys1) == 1

        digest_val[0] = "code-v2"
        bins_val[0] = 7
        d2 = read_state.run_detection(store, mf, settings)
        keys2 = sorted(k for k in store.run.keys() if k.startswith("painting/read_detection/"))
        assert len(keys2) == 2 and d2["tests"] != d1["tests"]

        # Fixed sources: cache hit skips code_dependency_identity; fresh process with new code misses persisted record.
        monkeypatch.setattr(source_identity, "_SOURCES_FIXED", True)
        read_state._DETECTION_CACHE.clear()
        d2_cached = read_state.run_detection(store, mf, settings)
        assert d2_cached == d2
        calls_before_hit = code_calls[0]
        assert read_state.run_detection(store, mf, settings) == d2
        assert code_calls[0] == calls_before_hit

        read_state._DETECTION_CACHE.clear()
        digest_val[0] = "code-v3"
        bins_val[0] = 11
        d3 = read_state.run_detection(CheckpointStore(store.root), mf, settings)
        keys3 = sorted(k for k in store.run.keys() if k.startswith("painting/read_detection/"))
        assert len(keys3) == 3 and d3["tests"] != d2["tests"]
    finally:
        read_state._DETECTION_CACHE.clear()


def test_adv47_08_04_reference_shard_keys_by_row_slab_and_prefix(tmp_path: Path, monkeypatch):
    """ADV47-08-04: shard keys include (r0, r1) so partial-crash chunk_bytes changes never collide, and honor key prefix."""
    import inspect

    assert tuple(inspect.signature(calibration_records.iter_reference_shards).parameters) == (
        "file", "key", "identity", "fields", "header", "reader", "schema",
    )
    rng_a = np.random.default_rng(470804)
    rng_b = np.random.default_rng(470804)
    store_mono, mf, contig, ev_id, folds, _ = _setup_gather_store(tmp_path, "mono", rng_a, 4, 150)
    store_sh, _, _, _, _, _ = _setup_gather_store(tmp_path, "sh", rng_b, 4, 150)
    ref_id = "r" * 64

    def fake_cal_exp(st, m, *, product="calibration", contig=None, fold=None, divisor=None):
        if product == "reference":
            return calibration_records.Reader(ref_id, calibration_records.KEYS["reference"])
        return calibration_records.Reader(f"fold-{fold}", calibration_records.reference_fold_key(fold))

    monkeypatch.setattr(calibration_records, "expected", fake_cal_exp)
    monkeypatch.setattr(evidence_records, "expected", lambda *a, **k: SimpleNamespace(identity=ev_id))
    calibration_tasks._gather_reference(str(store_mono.root), contig, folds, team=1, chunk_bytes=128 << 20)

    # Pre-publish a stale (0, 2) partial-crash shard with identical derivation before retrying with chunk_bytes=4096.
    f_sh = store_sh.contig(contig)
    stale_key = calibration_records.reference_shard_key(0, 2)
    publish(
        f_sh,
        stale_key,
        ref_id,
        {
            "schema": 1,
            "row_start": 0,
            "row_stop": 2,
            "offsets": np.array([0, 1, 2], dtype=np.int64),
            "coefficients": np.zeros((2, 4), dtype=np.float64),
            "markers": np.array([0, 1], dtype=np.int32),
        },
    )
    calibration_tasks._gather_reference(str(store_sh.root), contig, folds, team=1, chunk_bytes=4096)
    got = calibration_records.load_reference_cells(f_sh, calibration_records.KEYS["reference"], ref_id)
    ref = calibration_records.load_reference_cells(store_mono.contig(contig), calibration_records.KEYS["reference"], ref_id)
    assert got is not None and ref is not None
    np.testing.assert_array_equal(got["offsets"], ref["offsets"])
    np.testing.assert_allclose(got["coefficients"], ref["coefficients"], rtol=RTOL, atol=ATOL)

    # Custom key prefix is honored by reference_shard_key and iter_reference_shards.
    custom = "custom/prefix/reference"
    assert calibration_records.reference_shard_key(1, 3, key=custom) == f"{custom}/shard/1-3"
    cf = CheckpointFile(tmp_path / "custom.ckpt", name="custom", kind="contig")
    publish(
        cf,
        calibration_records.reference_shard_key(0, 2, key=custom),
        "cid",
        {
            "schema": 1,
            "row_start": 0,
            "row_stop": 2,
            "offsets": np.array([0, 1, 2], dtype=np.int64),
            "coefficients": np.ones((2, 4), dtype=np.float64),
            "markers": np.array([3, 7], dtype=np.int32),
        },
    )
    publish(
        cf,
        custom,
        "cid",
        {
            "schema": 1,
            "offsets": np.array([0, 1, 2], dtype=np.int64),
            "sharded": True,
            "shard_count": 1,
            "shard_rows": ((0, 2),),
            "total_cells": 2,
        },
    )
    slabs = list(calibration_records.iter_reference_shards(cf, custom, "cid"))
    assert len(slabs) == 1 and slabs[0][:2] == (0, 2)


@pytest.mark.parametrize(("read_classes", "context_levels"), [(1, (1, 2)), (5, ())])
def test_adv47_08_05_selection_expected_cache_invalidates_on_sibling_payload(
    tmp_path: Path, monkeypatch, read_classes: int, context_levels: tuple[int, ...]
):
    """ADV47-08-05: selection._EXPECTED_CACHE misses when a sibling contig's input/payload changes with rm_id=None."""
    import os

    from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters
    from haplotype_reconstruction.science.selection.parameters import SelectionParameters
    from haplotype_reconstruction.stages.discovery import records as discovery_records
    from haplotype_reconstruction.store.protocol import bind_payload_identity
    from haplotype_reconstruction.stages.selection import records as selection_records
    from haplotype_reconstruction.store import identity as source_identity
    from haplotype_reconstruction.store.container import forget_index
    from tests.platform.test_447_stages_a import _base_manifest

    store = CheckpointStore(tmp_path / "run")
    contigs = ("c1", "c2")
    store.run.put("meta", {"v": 1})
    for c in contigs:
        bind_payload_identity(store.contig(c), f"payload-{c}-v1")
    mf = dict(_base_manifest(contigs, rate_estimate="veto", frozen=False))
    params = dict(mf["parameters"])
    params["assembly"] = to_payload(AssemblyParameters(read_classes=read_classes))
    params["local_selection"] = to_payload(SelectionParameters(context_levels=context_levels))
    mf["parameters"] = params

    ev_id = "e" * 64
    disc_id = ["d" * 64]
    publish(store.contig("c1"), evidence_records.EVIDENCE, ev_id, {"schema": evidence_records.SCHEMA})
    publish(store.contig("c1"), discovery_records.PLAN, disc_id[0], {"schema": 1})

    disc_calls = [0]

    def fake_disc_reader(st, m, *, product="discovery", contig=None):
        disc_calls[0] += 1
        return SimpleNamespace(key=discovery_records.PLAN, identity=disc_id[0], schema=1)

    monkeypatch.setattr(source_identity, "_SOURCES_FIXED", True)
    monkeypatch.setattr(
        evidence_records,
        "result_reader",
        lambda st, m, *, product="evidence", contig=None: SimpleNamespace(
            key=evidence_records.EVIDENCE, identity=ev_id, schema=evidence_records.SCHEMA
        ),
    )
    monkeypatch.setattr(discovery_records, "result_reader", fake_disc_reader)
    monkeypatch.setattr(selection_records, "require_header", lambda *a, **k: None)
    selection_records._EXPECTED_CACHE.clear()
    try:
        r1 = selection_records.expected(store, mf, product="selected", contig="c1")
        r2 = selection_records.expected(store, mf, product="selected", contig="c1")
        assert disc_calls[0] == 1 and r1.identity == r2.identity

        # Replace sibling contig c2 container with a new input/payload without touching store.run or c1.
        alt = CheckpointFile(str(tmp_path / "c2_new.ckpt"), name="c2", kind="contig")
        bind_payload_identity(alt, "payload-c2-v2")
        os.replace(alt.path, store.contig("c2").path)
        forget_index(store.contig("c2").path)
        disc_id[0] = "f" * 64

        r3 = selection_records.expected(store, mf, product="selected", contig="c1")
        assert disc_calls[0] == 2 and r3.identity != r1.identity
    finally:
        selection_records._EXPECTED_CACHE.clear()


def test_adv47_08_06_contamination_corrected_evidence_bounds_donor_cache(tmp_path: Path, monkeypatch):
    """ADV47-08-06: corrected_evidence_with_rows groups flagged samples by donor so donor_cache stays <= 1."""
    from haplotype_reconstruction.stages.painting import records as painting_records

    rng = np.random.default_rng(470806)
    n_samples, n_sites = 10, 24
    flagged_mask = np.zeros(n_samples, dtype=bool)
    flagged_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    flagged_mask[flagged_idx] = True
    # Interleaved repeated donors (8, 9, 8, 9, 8, 9), plus single-use (-1, -1).
    donors = np.array([8, 9, -1, 8, 9, 8, -1, 9, -1, -1], dtype=np.int64)
    counts = rng.integers(0, 12, size=(n_samples, n_sites, 2), dtype=np.int32)
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3)).astype(np.float64)
    gl /= gl.sum(axis=2, keepdims=True)
    loo = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32)
    frac_sum = rng.uniform(0.5, 4.0, size=n_sites).astype(np.float64)
    obs_cnt = rng.integers(5, 10, size=n_sites).astype(np.int64)
    product = {
        "flagged": flagged_mask,
        "sample_ids": tuple(f"s{i}" for i in range(n_samples)),
        "donor": donors,
        "alpha": rng.uniform(0.02, 0.2, size=n_samples),
        "error": np.full(n_samples, 0.01),
        "heterozygote": np.full(n_samples, 0.5),
        "donor_alpha": rng.uniform(0.05, 0.3, size=n_samples),
        "donor_error": np.full(n_samples, 0.01),
    }

    class _CountsHandle:
        shape = counts.shape

        def gather(self, row_slice, cols):
            return counts[row_slice, cols]

    from dataclasses import dataclass

    @dataclass
    class _Ev:
        sample_ids: tuple[str, ...]
        positions: np.ndarray
        likelihoods: np.ndarray
        loo_frequencies: np.ndarray

    ev = _Ev(
        sample_ids=product["sample_ids"],
        positions=np.arange(n_sites, dtype=np.int64) * 100,
        likelihoods=gl,
        loo_frequencies=loo,
    )
    store = CheckpointStore(tmp_path / "run")
    painting = SimpleNamespace(components=(), robustness_epsilon=0.01, allele_misread=0.002)
    painted_map = {j: rng.dirichlet([2.0, 2.0, 2.0], size=n_sites).astype(np.float32) for j in (8, 9)}

    monkeypatch.setattr(contam_stage, "decision", lambda st, m: ("dec-id", product))
    monkeypatch.setattr(contam_stage, "expected", lambda st, m, *, product, contig: SimpleNamespace(identity="cells-id"))
    monkeypatch.setattr(contam_stage, "read_matching_header", lambda *a, **k: {"fraction_sum": frac_sum, "observed_count": obs_cnt})
    monkeypatch.setattr(painting_records, "expected", lambda *a, **k: SimpleNamespace(identity="pt-id"))
    monkeypatch.setattr(painting_records, "load", lambda *a, **k: painting)
    monkeypatch.setattr(
        contam_science,
        "painted_genotype_laws",
        lambda pt, pos, *, rows, search_alleles_reversed: np.stack([painted_map[int(r)] for r in rows], axis=0),
    )
    monkeypatch.setattr(evidence_records, "open_arrays", lambda *a, **k: nullcontext({"counts": _CountsHandle()}))

    # Track sample processing order and donor likelihood gathers.
    visited_donors: list[int] = []
    gathered_donors: list[int] = []
    orig_gather = contam_stage.gather_likelihoods
    orig_counts_gather = _CountsHandle.gather

    def spy_counts_gather(self, row_slice, cols):
        visited_donors.append(int(donors[row_slice.start]))
        return orig_counts_gather(self, row_slice, cols)

    def spy_gather_gl(lik, cols, rows):
        gathered_donors.append(int(rows.start))
        return orig_gather(lik, cols, rows)

    monkeypatch.setattr(_CountsHandle, "gather", spy_counts_gather)
    monkeypatch.setattr(contam_stage, "gather_likelihoods", spy_gather_gl)

    out_ev, rows = contam_stage.corrected_evidence_with_rows(store, {}, "c1", ev, evidence_identity="ev-id")
    assert rows == tuple(flagged_idx.tolist())
    # Grouped consecutively by donor (-1, 8, 9) and each repeated donor is gathered strictly once.
    assert visited_donors == [-1, -1, 8, 8, 8, 9, 9, 9]
    assert gathered_donors == [8, 9]

    # Exact parity against independent per-sample correction in flagged order.
    monkeypatch.setattr(contam_stage, "gather_likelihoods", orig_gather)
    cohort = painting_cohort(painting, ev.positions, ev.loo_frequencies)
    cols = np.arange(n_sites, dtype=np.int64)
    got_all = out_ev.likelihoods.materialise()
    for i in flagged_idx:
        alt = counts[i, :, 1].astype(np.int64)
        depth = counts[i].sum(axis=1, dtype=np.int64)
        q = contam_science.leave_one_out_frequency(alt, depth, frac_sum, obs_cnt)
        if donors[i] >= 0:
            j = int(donors[i])
            d_gl = gl[j : j + 1]
            bg = obs_science.background_likelihoods(d_gl, gather_laws(cohort, cols, slice(j, j + 1)))[0]
            q = contam_science.donor_frequency(painted_map[j], 0.01, d_gl[0], q, bg, epsilon=0.01, allele_misread=0.002)
            a_i = float(product["donor_alpha"][i])
        else:
            a_i = float(product["alpha"][i])
        ref_row = contam_science.corrected_likelihoods(alt, depth, 0.01, 0.5, a_i, q)
        np.testing.assert_allclose(got_all[i], ref_row, rtol=RTOL, atol=ATOL)
