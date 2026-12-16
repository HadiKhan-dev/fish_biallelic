"""Regression and invariant tests for v4.47.0 I47-11 (contracts, outputs, interface, results, release.py)."""

from __future__ import annotations

import gc
import gzip
import json
import logging
import math
import pickle
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from haplotype_reconstruction.contracts.assembly import (
    FounderRelease,
    ReleaseAxes,
    ReleaseFamily,
    ReleaseSegment,
    compact_continuation_record,
    compact_overflow_release,
)
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.contracts.likelihoods import (
    _SLICE_CACHE,
    CodedLikelihoods,
    LikelihoodSlice,
    gather_coded,
)
from haplotype_reconstruction.contracts.observations import PairArray, gather_pairs, observation_counts
from haplotype_reconstruction.contracts.pair_sharing import PairSharing
from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.contracts.payload import from_payload, to_payload
from haplotype_reconstruction.contracts.pedigree import BudgetAssessment, PedigreeViews, SecondParentSet
from haplotype_reconstruction.contracts.release import ReleasedSites
from haplotype_reconstruction.contracts.roles import freeze_record_arrays
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.core.release import writer_release
from haplotype_reconstruction.engine.graph import Task, TaskKey
from haplotype_reconstruction.interface import api, report_resume, report_tasks, run
from haplotype_reconstruction.interface import status as iface_status
from haplotype_reconstruction.interface.settings.load import _validate_structure
from haplotype_reconstruction.interface.settings.schema import SimulationStructureSection
from haplotype_reconstruction.outputs.export import run as export_run
from haplotype_reconstruction.outputs.export.founders import WIDE_MATRIX_WARN_CELLS, write_founder_vcf
from haplotype_reconstruction.outputs.export.records import ExportConfig, project_sites
from haplotype_reconstruction.outputs.export.samples import phase_set_starts
from haplotype_reconstruction.outputs.reports import pair_sharing as report_pair_sharing
from haplotype_reconstruction.outputs.reports import pedigree as report_pedigree
from haplotype_reconstruction.outputs.reports import recombination as report_recombination
from haplotype_reconstruction.outputs.reports import tables as report_tables
from haplotype_reconstruction.outputs.reports import tasks as report_tasks_mod
from haplotype_reconstruction.results import pair_sharing as results_pair_sharing
from haplotype_reconstruction.results import read_sharing as results_read_sharing
from haplotype_reconstruction.results.paths import RunPaths
from haplotype_reconstruction.results.reader import _RESTORED_RESULTS_CACHE, Results
from haplotype_reconstruction.science.assembly.release import (
    UNRESOLVED_BRANCH_BUDGET,
    _overflow_content,
    release_founders,
)
from haplotype_reconstruction.stages import configure
from haplotype_reconstruction.stages.analysis import declare as declare_analysis
from haplotype_reconstruction.stages.analysis.records import location as analysis_location
from haplotype_reconstruction.stages.graph import Node
from haplotype_reconstruction.store.store import CheckpointStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mixed_coded(n_sites: int = 40, seed: int = 44719) -> tuple[CodedLikelihoods, np.ndarray, np.ndarray]:
    """Build a CodedLikelihoods exercising widths 0 (dense), 1, 2 and 4 with interleaved samples."""
    rng = np.random.default_rng(seed)
    # 8 samples with interleaved widths: 1, 0, 2, 1, 4, 0, 2, 4
    widths = np.asarray([1, 0, 2, 1, 4, 0, 2, 4], dtype=np.uint8)
    rows = np.asarray([0, 0, 0, 1, 0, 1, 1, 1], dtype=np.int64)
    dense_gl = rng.random((2, n_sites, 3), dtype=np.float64)
    dense_counts = rng.integers(0, 6, size=(2, n_sites, 2), dtype=np.int32)
    c8 = rng.integers(0, 20, size=(2, n_sites), dtype=np.uint8)
    c16 = rng.integers(0, 600, size=(2, n_sites), dtype=np.uint16)
    c32 = rng.integers(0, 700, size=(2, n_sites), dtype=np.uint32)

    offsets = [0]
    pair_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    sizes = {0: 0, 1: 20, 2: 600, 4: 700}
    for s, w in enumerate(widths.tolist()):
        u = sizes[w]
        if u:
            p = rng.integers(0, 15, size=(u, 2), dtype=np.int32)
            p[0] = (0, 0)
            v = rng.random((u, 3), dtype=np.float64)
            pair_parts.append(p)
            val_parts.append(v)
        offsets.append(offsets[-1] + u)
    pairs = np.concatenate(pair_parts, axis=0)
    values = np.concatenate(val_parts, axis=0)
    coded = CodedLikelihoods(
        sites=n_sites,
        widths=widths,
        rows=rows,
        offsets=np.asarray(offsets, dtype=np.int64),
        pairs=pairs,
        values=values,
        codes8=c8,
        codes16=c16,
        codes32=c32,
        dense=dense_gl,
    )
    return coded, dense_counts, (dense_counts[..., 0] != 0) | (dense_counts[..., 1] != 0)


def _make_released_sites(contig: str = "c1", n_sites: int = 8) -> ReleasedSites:
    pos = np.arange(100, 100 + n_sites * 100, 100, dtype=np.int64)
    return ReleasedSites(
        contig=contig,
        positions=pos,
        kept=np.ones(n_sites, dtype=bool),
        removed_bits=np.zeros(n_sites, dtype=np.uint8),
        ref=np.asarray(["A"] * n_sites, dtype="<U1"),
        alt=np.asarray(["C"] * n_sites, dtype="<U1"),
        common=np.full(n_sites, -1, dtype=np.int8),
        common_counts={"ref": 0, "alt": 0, "tie": 0, "from_reads": 0, "from_gt": 0},
        contig_length=int(pos[-1]) + 100,
        site_filter="applied",
        applied_rules=("r1",),
        dropped={},
        synthetic=True,
    )


def _make_segment(
    positions: list[int],
    calls: np.ndarray,
    *,
    source_component: int = 0,
    segment_index: int = 0,
    block_start: int = 0,
    block_stop: int = 1,
    ambiguity: tuple[dict[str, Any], ...] = (),
    continuation_unverified: tuple[dict[str, Any], ...] = (),
    count_unverified: tuple[dict[str, Any], ...] = (),
    ambiguity_indices: tuple[int, ...] = (),
    continuation_unverified_indices: tuple[int, ...] = (),
    count_unverified_indices: tuple[int, ...] = (),
) -> ReleaseSegment:
    pos = np.asarray(positions, dtype=np.int64)
    arr = np.asarray(calls, dtype=np.int8)
    return ReleaseSegment(
        positions=pos,
        calls=arr,
        source_component=source_component,
        segment_index=segment_index,
        block_start=block_start,
        block_stop=block_stop,
        source_founder_rows=tuple(range(arr.shape[0])),
        ambiguity=ambiguity,
        continuation_unverified=continuation_unverified,
        count_unverified=count_unverified,
        withheld_ambiguous_alleles=0,
        r5_withheld_rows=(),
        first_position=int(pos[0]),
        last_position=int(pos[-1]),
        markers=len(pos),
        called_alleles=int(np.count_nonzero(arr >= 0)),
        missing_alleles=int(np.count_nonzero(arr < 0)),
        withheld_unobserved_alleles=0,
        ambiguity_indices=ambiguity_indices,
        continuation_unverified_indices=continuation_unverified_indices,
        count_unverified_indices=count_unverified_indices,
    )


def _init_minimal_run(
    root: Path,
    *,
    contigs: tuple[str, ...] = ("c1", "c2"),
    sample_ids: tuple[str, ...] = ("s0", "s1", "s2"),
    exclude_contigs: tuple[str, ...] = (),
    synthetic: bool = False,
    export_enabled: bool = True,
    pair_sharing: bool = False,
    extra_manifest: dict[str, Any] | None = None,
):
    store = CheckpointStore(root / "checkpoints")
    inp: dict[str, Any] = {"contigs": list(contigs), "vcf": "dummy.vcf"}
    settings = api.load_settings(
        cwd=root.parent,
        input=inp,
        run={"output": str(root), "exclude_contigs": list(exclude_contigs)},
        export={"enabled": export_enabled},
        painting={"pair_sharing": pair_sharing},
    )
    resolved = configure.resolve(settings, sample_ids=sample_ids, bound_seeds={"simulation": 77} if synthetic else None)
    manifest = resolved.manifest()
    if synthetic:
        manifest["source"] = {"kind": "simulation", "input_identity": "sim-id-77", "input_sample_ids": list(sample_ids)}
        manifest["realised_seeds"] = {"simulation": 77}
    else:
        manifest["source"] = {"kind": "vcf", "input_sample_ids": list(sample_ids)}
    manifest["ties"] = {"reverse": False, "keep": []}
    if extra_manifest:
        manifest.update(extra_manifest)
    store.bind_run_manifest(manifest)
    if resolved.analysis.excluded:
        declare_analysis(store, resolved.analysis)
    return store, settings, resolved, manifest


# ---------------------------------------------------------------------------
# ACT-19: batched windowed gather_pairs / gather_coded & observation_counts
# ---------------------------------------------------------------------------


def test_act19_windowed_gathers_batch_per_array_and_sort_table_offsets() -> None:
    coded, dense_counts, dense_obs = _make_mixed_coded(n_sites=32, seed=19)
    log: list[tuple[str, Any]] = []

    class _SpyWindow:
        def __init__(self, name: str, arr: np.ndarray) -> None:
            self.name = name
            self.arr = arr

        def gather(self, samples: slice, columns: np.ndarray) -> np.ndarray:
            assert len(columns) <= 1 or bool(np.all(columns[1:] > columns[:-1]))
            log.append((self.name, (samples.start, samples.stop)))
            return self.arr[samples][:, columns]

    class _SpyTable:
        def __init__(self, name: str, arr: np.ndarray) -> None:
            self.name = name
            self.arr = arr

        def gather_rows(self, first: int, last: int, indices: np.ndarray) -> np.ndarray:
            log.append((self.name, first))
            return self.arr[first:last][indices]

    win_src = SimpleNamespace(
        sites=coded.sites,
        shape=coded.shape,
        widths=coded.widths,
        rows=coded.rows,
        offsets=coded.offsets,
        codes8=_SpyWindow("codes8", coded.codes8),
        codes16=_SpyWindow("codes16", coded.codes16),
        codes32=_SpyWindow("codes32", coded.codes32),
        dense=_SpyWindow("dense", coded.dense),
        pairs=_SpyTable("pairs", coded.pairs),
        values=_SpyTable("values", coded.values),
    )
    samples = np.asarray([7, 0, 5, 2, 4, 1, 3, 6, 3], dtype=np.int64)  # unsorted with duplicate
    cols = np.asarray([15, 2, 15, 9, 0, 2, 31], dtype=np.int64)  # unsorted with duplicates

    got_gl = gather_coded(win_src, samples, cols)
    ref_gl = gather_coded(coded, samples, cols)
    # Exact copy/lookup of unchanged stored float64 dictionary triples (no arithmetic).
    np.testing.assert_array_equal(got_gl, ref_gl)

    def _assert_contiguous_groups(events: list[tuple[str, Any]], expected_order: list[str], table_name: str) -> None:
        names = [name for name, _ in events]
        runs: list[str] = []
        for name in names:
            if not runs or runs[-1] != name:
                runs.append(name)
        assert runs == expected_order
        offsets = [meta for name, meta in events if name == table_name]
        assert offsets == sorted(offsets)

    _assert_contiguous_groups(log, ["dense", "codes8", "codes16", "codes32", "values"], "values")
    # Rows (0, 1) in each width bucket are merged into a single slice(0, 2) call.
    assert [meta for name, meta in log if name == "codes8"] == [(0, 2)]

    log.clear()
    got_cnt = gather_pairs(win_src, _SpyWindow("dense", dense_counts), "counts", samples, cols)
    ref_cnt = gather_pairs(coded, dense_counts, "counts", samples, cols)
    np.testing.assert_array_equal(got_cnt, ref_cnt)
    _assert_contiguous_groups(log, ["dense", "codes8", "codes16", "codes32", "pairs"], "pairs")

    log.clear()
    got_obs = gather_pairs(win_src, _SpyWindow("dense", dense_obs), "observed", samples, cols)
    ref_obs = gather_pairs(coded, dense_obs, "observed", samples, cols)
    np.testing.assert_array_equal(got_obs, ref_obs)
    _assert_contiguous_groups(log, ["dense", "codes8", "codes16", "codes32", "pairs"], "pairs")


def test_secondary_observation_counts_large_3d_dense_parity() -> None:
    rng = np.random.default_rng(1902)
    # size = 64 * 16384 * 2 = 2^21 > 2^20 threshold for row-wise streaming path.
    counts = rng.integers(0, 3, size=(64, 16384, 2), dtype=np.int16)
    ref_mask = (counts[..., 0] != 0) | (counts[..., 1] != 0)
    np.testing.assert_array_equal(observation_counts(counts, axis=1), np.count_nonzero(ref_mask, axis=1))
    np.testing.assert_array_equal(observation_counts(counts, axis=0), np.count_nonzero(ref_mask, axis=0))
    np.testing.assert_array_equal(observation_counts(counts, axis=1, rows=(5, 20)), np.count_nonzero(ref_mask[5:20], axis=1))


# ---------------------------------------------------------------------------
# ACT-21: freeze_record_arrays memo, FounderRelease tables, VCF header, write_json
# ---------------------------------------------------------------------------


def test_act21_freeze_record_arrays_memoizes_deep_dag() -> None:
    leaf = np.arange(4, dtype=np.int64)
    node: Any = {"arr": leaf}
    # 80-deep binary diamond would have 2^80 paths without memoization.
    for _ in range(80):
        node = (node, node)

    @dataclass(frozen=True)
    class _Holder:
        dag: Any

        def __post_init__(self) -> None:
            freeze_record_arrays(self)

    t0 = time.perf_counter()
    holder = _Holder(node)
    assert time.perf_counter() - t0 < 1.0
    assert holder.dag[0] is holder.dag[1]
    cur = holder.dag
    for _ in range(80):
        cur = cur[0]
    assert not cur["arr"].flags.writeable
    assert leaf.flags.writeable  # caller buffer untouched
    assert isinstance(cur, (dict, MappingProxyType))


def test_act21_founder_release_dedup_roundtrip_and_export(tmp_path: Path) -> None:
    # Build an overflow continuation spanning b_f blocks with half bad blocks -> many segments sharing one record.
    rng = np.random.default_rng(44721)
    b_f, k, n_sites, a_cnt = 120, 4, 2, 3
    base = np.tile(np.arange(k, dtype=np.int32)[:, None], (1, b_f))
    panels = []
    for p_i in range(a_cnt):
        arr = base.copy()
        arr[p_i % k, 1::2] = k + (p_i % 2)
        panels.append(arr)
    cat = rng.integers(0, 2, size=(k + 3, n_sites), dtype=np.int8)
    cat[k:, :] = 1 - cat[0, :]
    prepared = (cat,) * b_f
    nom = base.copy()
    nom[0, 1::2] = k
    axes = ReleaseAxes(0, b_f, nom, np.arange(0, b_f * n_sites, n_sites, dtype=np.int64))
    fam = ReleaseFamily(
        start=0,
        stop=b_f,
        panels=tuple(panels),
        reason=UNRESOLVED_BRANCH_BUDGET,
        status="continuation_unverified",
        unresolved_search=True,
        cause="branch_cap",
        representative_prior="smaller_k",
        _present=("start", "stop", "panels", "reason", "status", "unresolved_search", "cause", "representative_prior"),
    )
    comp = FounderComponent(0, b_f, base)
    # _overflow_content itself still returns inline shared anchor lists in RAM.
    _, diag = _overflow_content(dict(fam), 0, b_f, axes, prepared, comp)
    assert isinstance(diag["local_groups"][0]["source_anchor"], list)
    compact_diag = compact_overflow_release(diag)
    assert "source_anchors" in compact_diag
    assert len(compact_diag["source_anchors"]) == a_cnt
    assert all("source_anchor" not in g and "source_anchor_index" in g for g in compact_diag["local_groups"])
    assert len(json.dumps(compact_diag)) < len(json.dumps(diag)) // 2

    # Also include 10 small continuity-swap families so the component splits into >10 segments sharing the record.
    swaps = []
    for b in range(4, b_f - 4, 10):
        sw_a = base[:, b : b + 4].copy()
        sw_b = sw_a.copy()
        sw_b[[0, 1], 2:] = sw_b[[1, 0], 2:]
        swaps.append(
            ReleaseFamily(
                start=b,
                stop=b + 4,
                panels=(sw_a, sw_b),
                reason="tie",
                status="tied",
                unresolved_search=False,
                _present=("start", "stop", "panels", "reason", "status", "unresolved_search"),
            )
        )
    positions = np.arange(10, 10 + b_f * n_sites * 10, 10, dtype=np.int64)
    calls = rng.integers(0, 2, size=(k, b_f * n_sites), dtype=np.int8)
    rel = release_founders([axes], [(positions, calls)], [fam, *swaps], nominal_components=[comp], prepared_alleles=prepared)
    assert len(rel.continuation_unverified_records) == 1
    assert len(rel.segments) >= 10
    for seg in rel.segments:
        if seg.continuation_unverified:
            assert seg.continuation_unverified_indices == (0,)
            assert seg.continuation_unverified[0] is rel.continuation_unverified_records[0]

    payload = to_payload(rel)
    assert payload["schema"] == 1
    assert len(payload["continuation_unverified_records"]) == 1
    assert "source_anchors" in payload["continuation_unverified_records"][0]["overflow_release"]
    assert all(seg["continuation_unverified"] == [] for seg in payload["segments"])

    restored = from_payload(FounderRelease, payload)
    assert len(restored.segments) == len(rel.segments)
    assert len(restored.continuation_unverified_records) == 1
    rec = restored.continuation_unverified_records[0]
    first_anchor = rec["overflow_release"]["local_groups"][0]["source_anchor"]
    assert isinstance(first_anchor, tuple)
    assert any(
        g["source_anchor"] is first_anchor for g in rec["overflow_release"]["local_groups"][1:]
    )
    for seg in restored.segments:
        if seg.continuation_unverified_indices:
            assert seg.continuation_unverified[0] is rec

    # Out-of-range index rejected.
    bad_payload = json.loads(json.dumps({**payload, "segments": [{k_: v_ for k_, v_ in s.items() if k_ not in ("positions", "calls")} for s in payload["segments"]]}))
    for s_dst, s_src in zip(bad_payload["segments"], payload["segments"], strict=True):
        s_dst["positions"] = s_src["positions"]
        s_dst["calls"] = s_src["calls"]
    bad_payload["segments"][0]["continuation_unverified_indices"] = [99]
    with pytest.raises(InputError, match="out of range"):
        from_payload(FounderRelease, bad_payload)

    # Legacy schema-1 payload (omitting optional *_records / *_indices keys) decodes cleanly.
    amb = {"uncertainty_interval": [100, 300], "kind": "tie", "alternative_count": 2}
    cnt = {"uncertainty_interval": [100, 300], "cause": "cap", "domain_size": 100, "evaluated": 5}
    cont_rec = compact_continuation_record(
        {"uncertainty_interval": [100, 300], "cause": "branch_cap", "alternative_count": 2, "local_disagreement_intervals": [[100, 200]]}
    )
    seg0 = _make_segment([100, 200], np.zeros((2, 2), np.int8), segment_index=0, ambiguity=(amb,), count_unverified=(cnt,))
    seg1 = _make_segment([300, 400], np.ones((2, 2), np.int8), segment_index=1, ambiguity=(amb,), continuation_unverified=(dict(cont_rec),))
    hand = FounderRelease(
        segments=(seg0, seg1),
        carrier_withheld_by_component=(0, 0),
        unobserved_founder_alleles=0,
        founder_continuity_breaks=1,
        assembly_ambiguous_alleles=0,
        assembly_ambiguity_metadata="recorded",
        assembly_continuation_unverified_records=1,
        assembly_count_unverified_records=1,
    )
    legacy = to_payload(hand)
    for k_opt in ("ambiguity_records", "continuation_unverified_records", "count_unverified_records"):
        legacy.pop(k_opt, None)
    for s in legacy["segments"]:
        for k_opt in ("ambiguity_indices", "continuation_unverified_indices", "count_unverified_indices"):
            s.pop(k_opt, None)
    legacy["segments"][0]["ambiguity"] = [amb]
    legacy["segments"][1]["ambiguity"] = [dict(amb)]
    dec_legacy = from_payload(FounderRelease, legacy)
    assert len(dec_legacy.segments[0].ambiguity) == 1
    assert dec_legacy.segments[0].ambiguity[0]["kind"] == "tie"

    # Hydrating a FounderRelease constructed with *_indices alone.
    idx_seg = _make_segment([100, 200], np.zeros((2, 2), np.int8), ambiguity_indices=(0,))
    hydrated = FounderRelease(
        segments=(idx_seg,),
        carrier_withheld_by_component=(0,),
        unobserved_founder_alleles=0,
        founder_continuity_breaks=0,
        assembly_ambiguous_alleles=0,
        assembly_ambiguity_metadata="recorded",
        assembly_continuation_unverified_records=0,
        assembly_count_unverified_records=0,
        ambiguity_records=(amb,),
    )
    assert hydrated.segments[0].ambiguity == (amb,)

    # Export emits deduplicated tables + indices, and VCF header emits each unique record once.
    sites = _make_released_sites("c1", n_sites=6)
    dest = tmp_path / "exp"
    entry = export_run.export_records(
        dest,
        "c1",
        settings=ExportConfig(products=("founders",), file_format="vcf"),
        sites=sites,
        founders=hand,
        synthetic=True,
        index=False,
    )
    assert len(entry["ambiguity_records"]) == 1
    assert len(entry["count_unverified_records"]) == 1
    assert entry["founder_components"][0]["ambiguity_indices"] == [0]
    assert entry["founder_components"][1]["ambiguity_indices"] == [0]
    assert "ambiguity" not in entry["founder_components"][0]
    vcf_path = dest / "c1.founders.vcf.gz"
    with gzip.open(vcf_path, "rt", encoding="utf-8") as handle:
        headers = [line for line in handle if line.startswith("##")]
    amb_lines = [line for line in headers if line.startswith("##founder_ambiguity=")]
    cnt_lines = [line for line in headers if line.startswith("##founder_count_verification=")]
    assert len(amb_lines) == 1
    assert "SegmentStart=0,SegmentEnd=1,ComponentStart=0,ComponentEnd=1" in amb_lines[0]
    assert len(cnt_lines) == 1
    assert "SegmentIndex=0" in cnt_lines[0]

    # Legacy inline release_segments path (release_records=None) also deduplicates identical records.
    legacy_vcf = tmp_path / "legacy.vcf.gz"
    meta = [
        {"source_component": 0, "segment_index": 0, "withheld_ambiguous_alleles": 0, "ambiguity": [dict(amb)]},
        {"source_component": 0, "segment_index": 1, "withheld_ambiguous_alleles": 0, "ambiguity": [dict(amb)]},
    ]
    write_founder_vcf(
        legacy_vcf,
        project_sites(sites, full_length=False),
        [(np.asarray([100, 200]), np.zeros((2, 2), np.int8)), (np.asarray([300, 400]), np.ones((2, 2), np.int8))],
        "founder_refit",
        synthetic=True,
        file_format="vcf",
        release_segments=meta,
    )
    with gzip.open(legacy_vcf, "rt", encoding="utf-8") as handle:
        leg_amb = [line for line in handle if line.startswith("##founder_ambiguity=")]
    assert len(leg_amb) == 1


def test_act21_write_json_streams_and_sanitizes(tmp_path: Path) -> None:
    clean = {"a": [1, 2, {"b": "ok"}], "c": 3.5}
    assert report_tables._json_finite(clean) is clean
    dirty = {"ok": clean["a"], "bad": [float("nan"), float("inf"), float("-inf"), np.float64("nan")], "x": 1}
    sanitized = report_tables._json_finite(dirty)
    assert sanitized["ok"] is clean["a"]
    assert sanitized["bad"] == [None, None, None, None]
    out = tmp_path / "out.json"
    report_tables.write_json(out, dirty)
    assert out.read_text(encoding="utf-8") == json.dumps(sanitized, indent=2, allow_nan=False) + "\n"


# ---------------------------------------------------------------------------
# ACT-22: codebook compaction in slice_sites & sibling pickle deduplication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("protocol", [4, 5])
def test_act22_slice_compaction_and_pickle_dedup(protocol: int) -> None:
    coded, dense_counts, dense_obs = _make_mixed_coded(n_sites=500, seed=22)
    lo, hi = 10, 35  # 25 sites < 600 (codes16) and < 700 (codes32), > 20 (codes8 kept uncompacted)
    sliced = coded.slice_sites(lo, hi)
    # codes8 samples (0, 3) have 20 <= 25 entries -> kept at 20; codes16/32 samples (2, 4, 6, 7) compacted to <= 25.
    counts = np.diff(sliced.offsets)
    assert counts[0] == 20 and counts[3] == 20
    assert counts[1] == 0 and counts[5] == 0
    for s in (2, 4, 6, 7):
        assert 1 <= counts[s] <= (hi - lo)
    # Exact lookup of unchanged float64 triples.
    np.testing.assert_array_equal(sliced.materialise(), coded.gather(slice(None), slice(lo, hi)))

    # Empty slice compacts every codebook to 0 rows.
    empty = coded.slice_sites(10, 10)
    assert empty.pairs.shape == (0, 2) and empty.values.shape == (0, 3)
    assert np.all(empty.offsets == 0)

    # Sibling LikelihoodSlice + PairArray deduplicate code/pair/offset arrays in both orders.
    lh_slice = LikelihoodSlice(coded, lo, hi)
    pair_arr = PairArray(coded, dense_obs, "observed", start=lo, stop=hi)
    cnt_arr = PairArray(coded, dense_counts, "counts", start=lo, stop=hi)

    blob_pair_only = pickle.dumps(pair_arr, protocol=protocol)
    restored_pair_only = pickle.loads(blob_pair_only)
    assert restored_pair_only.source.values.shape == (0, 3)
    assert restored_pair_only.source.dense.shape == (0, 0, 3)

    for order in ((lh_slice, pair_arr), (pair_arr, lh_slice)):
        blob = pickle.dumps(order, protocol=protocol)
        a, b = pickle.loads(blob)
        r_lh, r_pa = (a, b) if isinstance(a, LikelihoodSlice) else (b, a)
        assert r_lh.source.offsets is r_pa.source.offsets
        assert r_lh.source.pairs is r_pa.source.pairs
        assert r_lh.source.codes8 is r_pa.source.codes8
        assert r_lh.source.codes16 is r_pa.source.codes16
        assert r_lh.source.codes32 is r_pa.source.codes32
        np.testing.assert_array_equal(r_lh.gather(slice(None), slice(None)), coded.gather(slice(None), slice(lo, hi)))
        np.testing.assert_array_equal(r_pa.gather(slice(None), slice(None)), pair_arr.gather(slice(None), slice(None)))

    # Larger uncompacted span: confirm combined pickle size << 2x single pickle.
    blob_lh_cnt = pickle.dumps((LikelihoodSlice(coded, 0, 400), PairArray(coded, dense_counts, "counts", start=0, stop=400)), protocol=protocol)
    blob_lh_only = pickle.dumps(LikelihoodSlice(coded, 0, 400), protocol=protocol)
    blob_cnt_only = pickle.dumps(PairArray(coded, dense_counts, "counts", start=0, stop=400), protocol=protocol)
    assert len(blob_lh_cnt) < len(blob_lh_only) + len(blob_cnt_only)
    del cnt_arr
    gc.collect()
    assert not any(bucket[1] for bucket in _SLICE_CACHE.values())


# ---------------------------------------------------------------------------
# ACT-38: pair_frame O(N^2) permutation ordering
# ---------------------------------------------------------------------------


def _ref_pair_frame(sharing: PairSharing, input_ids) -> pd.DataFrame:
    names = np.asarray(sharing.sample_ids, dtype=object)
    n = len(names)
    position = np.arange(n, dtype=np.int64)
    if input_ids is not None:
        rank = {str(name): index for index, name in enumerate(input_ids)}
        position = np.asarray([rank.get(str(name), len(rank) + index) for index, name in enumerate(names)], dtype=np.int64)
    first, second = np.triu_indices(n, 1)
    swap = position[first] > position[second]
    out_first = np.where(swap, second, first)
    out_second = np.where(swap, first, second)
    order = np.lexsort((out_second, out_first, position[out_second], position[out_first]))
    shares = sharing.shares()[order]
    coverage = sharing.coverage()[order]
    named = sharing.named_morgans()[order]
    return pd.DataFrame(
        dict(
            SampleA=names[out_first[order]],
            SampleB=names[out_second[order]],
            IBD0=shares[:, 0],
            IBD1=shares[:, 1],
            IBD2=shares[:, 2],
            NamedMorgans=named,
            Coverage=coverage[:, 0],
            Candidates=coverage[:, 1],
            Unidentified=coverage[:, 2],
            Abstained=coverage[:, 3],
        ),
        columns=list(report_pair_sharing.PAIR_SHARING_COLUMNS),
    )


@pytest.mark.parametrize("n", [0, 1, 2, 12])
def test_act38_pair_frame_matches_lexsort_reference(n: int) -> None:
    rng = np.random.default_rng(44738 + n)
    sample_ids = tuple(f"s{i}" for i in range(n))
    p = n * (n - 1) // 2
    lengths = rng.random((p, 6), dtype=np.float64)
    sharing = PairSharing(sample_ids, ("c1",), lengths)
    cases: list[Any] = [None, list(sample_ids), list(reversed(sample_ids))]
    if n >= 2:
        cases.append(list(rng.permutation(sample_ids)))
        cases.append(list(rng.permutation(sample_ids))[: max(1, n // 2)])
    for inp in cases:
        got = report_pair_sharing.pair_frame(sharing, inp)
        ref = _ref_pair_frame(sharing, inp)
        pd.testing.assert_frame_equal(got[["SampleA", "SampleB"]], ref[["SampleA", "SampleB"]])
        # Tolerances rtol=1e-9, atol=1e-10 well above float64 rounding and below any meaningful Morgan/share scale.
        np.testing.assert_allclose(got.iloc[:, 2:].to_numpy(), ref.iloc[:, 2:].to_numpy(), rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# ACT-39: frame_in_input_order & pedigree second_parent_sets pre-sort
# ---------------------------------------------------------------------------


def test_act39_frame_in_input_order_and_second_parent_sets() -> None:
    rng = np.random.default_rng(44739)
    # 1. Already sorted fast path returns same object.
    df_sorted = pd.DataFrame({"Sample": ["a", "b", "c"], "v": [1, 2, 3]})
    assert report_tables.frame_in_input_order(df_sorted, ["a", "b", "c"]) is df_sorted
    # 2. n_rows > n_buckets counting sort, duplicate input_ids, missing samples, stability.
    input_ids = ["c", "a", "b", "a"]  # duplicate "a" gets rank 3, "missing" gets rank 3
    samples = ["b", "z", "a", "c", "a", "z", "b", "c", "c", "a", "z", "b"]
    df = pd.DataFrame({"Sample": samples, "row_id": np.arange(len(samples))})
    got = report_tables.frame_in_input_order(df, input_ids)
    pos = {s: i for i, s in enumerate(input_ids)}
    miss = len(pos)
    expected_order = np.argsort([pos.get(s, miss) for s in samples], kind="stable")
    pd.testing.assert_frame_equal(got, df.iloc[expected_order].reset_index(drop=True))
    # 3. n_rows <= n_buckets argsort path.
    df_small = pd.DataFrame({"Sample": ["d", "b"], "row_id": [0, 1]})
    got_small = report_tables.frame_in_input_order(df_small, ["a", "b", "c", "d", "e"])
    assert got_small["Sample"].tolist() == ["b", "d"]

    # 4. pedigree.render pre-sorts second_parent_sets matching post-expansion frame_in_input_order.
    names = tuple(f"s{i}" for i in range(8))
    sets = tuple(
        SecondParentSet(sample=int(s), anchor=0, candidates=tuple(int(x) for x in rng.choice(8, 3, replace=False)), set_risk=0.05)
        for s in rng.permutation(8)
    )
    views = PedigreeViews(
        relationships=(),
        partial_relationships=(),
        complete_relationships=(),
        candidate_sets=(),
        parent_state_calls=(),
        search_diagnostics=(),
        chromosome_summary=(),
        budget_assessment=(BudgetAssessment(0, "ok", 0.05, 0.01, 0.0, 0.0, 0.0, 0.0, 3, 0.05),),
        second_parent_sets=sets,
    )
    perm_ids = ["s5", "s2", "s7", "s0", "s1"]  # partial list -> s3, s4, s6 trail in original order
    pre = report_pedigree.render(views, names, input_ids=perm_ids)["second_parent_sets"]
    raw = report_pedigree.render(views, names, input_ids=None)["second_parent_sets"]
    post = report_tables.frame_in_input_order(raw, perm_ids)
    pd.testing.assert_frame_equal(pre, post)


# ---------------------------------------------------------------------------
# ACT-47: _validate_structure frozenset(contigs)
# ---------------------------------------------------------------------------


def test_act47_validate_structure_frozenset_lookup() -> None:
    contigs = tuple(f"ctg_{i}" for i in range(4000))
    variants = tuple(("inversion", contigs[i], 100, 500, 0, ()) for i in range(0, 4000, 4))
    struct = SimulationStructureSection(enabled=True, variants=variants)
    t0 = time.perf_counter()
    _validate_structure(struct, contigs)
    assert time.perf_counter() - t0 < 1.0

    bad = SimulationStructureSection(enabled=True, variants=(("inversion", "missing_ctg", 100, 500, 0, ()),))
    with pytest.raises(SettingsError, match="simulated contigs"):
        _validate_structure(bad, contigs)


# ---------------------------------------------------------------------------
# ACT-48: streaming scan_libraries parity (RAM buffer, disk spill, 2nd pass)
# ---------------------------------------------------------------------------


def test_act48_scan_libraries_streaming_modes_and_chunked_loo() -> None:
    from haplotype_reconstruction.science.evidence.read_sharing import read_sharing
    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
    from haplotype_reconstruction.stages.painting import read_library_records

    rng = np.random.default_rng(44748)
    contigs = ("c1", "c2", "c3")
    sample_ids = tuple(f"s{i}" for i in range(6))
    params = ReadStateParameters()
    positions = np.arange(1, 2000, 100, dtype=np.int64)
    depths = {c: rng.integers(1, 10, size=(6, len(positions)), dtype=np.int32) for c in contigs}
    sharings = {c: read_sharing(depths[c], positions) for c in contigs}
    published = [
        {"contig": "c1", "library": 0, "samples": 3},
        {"contig": "c1", "library": 1, "samples": 3},
        {"contig": "c2", "library": 0, "samples": 2},
        {"contig": "c2", "library": 1, "samples": 4},
        {"contig": "c3", "library": 0, "samples": 6},
    ]
    groups_map = {
        "c1": [(0, 1, 2), (3, 4, 5)],
        "c2": [(0, 1), (2, 3, 4, 5)],
    }

    def run_mode(proj_bytes: int, spill_bytes: int):
        return results_read_sharing.scan_libraries(
            contigs,
            sample_ids,
            published,
            params,
            421,
            lambda c: sharings[c],
            lambda c: (depths[c], positions),
            load_groups=lambda c: groups_map[c],
            max_cache_bytes=0,
            max_projection_bytes=proj_bytes,
            max_spill_bytes=spill_bytes,
        )

    res_ram = run_mode(64 << 20, 4 << 30)
    res_spill = run_mode(0, 64 << 20)
    res_pass2 = run_mode(0, 0)

    # Reference via pooled_sharing_scan directly.
    memberships = [tuple(range(6)), (0, 1, 2), (3, 4, 5), (0, 1), (2, 3, 4, 5)]
    ref_all = results_read_sharing.pooled_sharing_scan(
        {c: results_read_sharing.project(sharings[c], params) for c in contigs}, sample_ids, 421, all_samples=True
    )
    split_projs: dict[tuple[int, ...], dict[str, Any]] = {m: {} for m in memberships[1:]}
    for c in contigs:
        for m, curve in zip(
            memberships[1:], read_library_records.split_curves(depths[c], positions, memberships[1:]), strict=True
        ):
            split_projs[m][c] = results_read_sharing.project(curve, params)
    refs = [ref_all] + [
        results_read_sharing.pooled_sharing_scan(split_projs[m], tuple(sample_ids[i] for i in m), 421)
        for m in memberships[1:]
    ]

    for res in (res_ram, res_spill, res_pass2):
        assert len(res["libraries"]) == len(refs)
        for got, ref in zip(res["libraries"], refs, strict=True):
            assert got["used_contigs"] == ref["used_contigs"]
            assert got["active_samples"] == ref["active_samples"]
            # Tolerances rtol=1e-9, atol=1e-10 well above float64 reduction order and below any test-statistic scale.
            if ref["T"] is None:
                assert got["T"] is None
            else:
                assert math.isclose(got["T"], ref["T"], rel_tol=1e-9, abs_tol=1e-10)
                assert math.isclose(
                    got["approximate_conditional_p"], ref["approximate_conditional_p"], rel_tol=1e-9, abs_tol=1e-10
                )
            for c, val in ref["leave_one_contig_out_T"].items():
                if val is None:
                    assert got["leave_one_contig_out_T"][c] is None
                else:
                    assert math.isclose(got["leave_one_contig_out_T"][c], val, rel_tol=1e-9, abs_tol=1e-10)

    # C = 0 and N > 256 chunked _leave_one_out_maximum.
    empty = results_read_sharing.scan_libraries((), sample_ids, [], params, 421, lambda c: sharings[c], lambda c: (depths[c], positions))
    assert empty["libraries"][0]["T"] is None
    big_c = rng.normal(size=(600, 12))
    big_p = rng.normal(size=(600, 12))
    sc = rng.normal(size=12)
    pn = rng.normal(size=12)
    got_loo = results_read_sharing._leave_one_out_maximum(sc, big_c, pn, big_p)
    ref_loo = results_read_sharing._template_maximum(sc - pn, big_c - big_p)[0]
    assert got_loo is not None and ref_loo is not None
    # Tolerances rtol=1e-9, atol=1e-10 for chunked vs single-pass float64 einsum.
    assert math.isclose(got_loo, ref_loo, rel_tol=1e-9, abs_tol=1e-10)

    # Verify spill temp files are cleaned up (TemporaryFile is unlinked on close).
    tmp_sub = Path(tempfile.mkdtemp())
    try:
        old_tmp = tempfile.tempdir
        tempfile.tempdir = str(tmp_sub)
        try:
            run_mode(0, 64 << 20)
        finally:
            tempfile.tempdir = old_tmp
        assert list(tmp_sub.iterdir()) == []
    finally:
        tmp_sub.rmdir()


# ---------------------------------------------------------------------------
# ACT-49: _task_seconds > 1024 files, early exit & single-gather recombination
# ---------------------------------------------------------------------------


def test_act49_task_seconds_no_thrash_and_recombination_gather(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report_tasks._RECORD_FILE_CACHE.clear()
    rec_dir = tmp_path / "run_records"
    rec_dir.mkdir()
    base_rec = json.dumps(
        {"schema": "run-record-v5", "release": writer_release(), "config": {"run": {"exclude_contigs": []}}, "task_summaries": {}}
    )
    # 1060 invocation records > default 1024 LRU limit.
    for i in range(1060):
        p = rec_dir / f"{i:04d}.json"
        p.write_text(base_rec)
        if i == 5:
            p.with_suffix(".tasks.jsonl").write_text(
                json.dumps({"key": {"stage": "recombination", "unit": "contig", "scope": "c_old", "round": ""}, "state": "complete", "wall_seconds": 1.5}) + "\n"
            )
        elif i == 1058:
            p.with_suffix(".tasks.jsonl").write_text(
                json.dumps({"key": {"stage": "recombination", "unit": "contig", "scope": "c_new", "round": ""}, "state": "complete", "wall_seconds": 2.0}) + "\n"
            )
        elif i == 1059:
            p.with_suffix(".tasks.jsonl").write_text(
                json.dumps({"key": {"stage": "recombination", "unit": "contig", "scope": "c_new", "round": ""}, "state": "complete", "wall_seconds": 9.25}) + "\n"
            )
    ingests = 0
    real_ingest = report_tasks._ingest_task_log

    def _spy_ingest(tasks_path: Path, start_offset: int, by_stage: dict) -> int | None:
        nonlocal ingests
        ingests += 1
        return real_ingest(tasks_path, start_offset, by_stage)

    monkeypatch.setattr(report_tasks, "_ingest_task_log", _spy_ingest)
    # Reader targeting only c_new exits early on file 1059 (1 ingest, 1 record).
    early_reader = SimpleNamespace(root=tmp_path, contigs=("c_new",), analysis=SimpleNamespace(excluded=()))
    assert report_tasks._task_seconds(early_reader, "recombination") == {"c_new": 9.25}
    assert ingests == 1
    assert len(report_tasks._RECORD_FILE_CACHE) == 1

    # Full reader (no contigs filter) reads all 1060, latest wins, and 2nd call does 0 ingests (no LRU thrash).
    full_reader = SimpleNamespace(root=tmp_path, analysis=SimpleNamespace(excluded=()))
    got1 = report_tasks._task_seconds(full_reader, "recombination")
    assert got1 == {"c_new": 9.25, "c_old": 1.5}
    assert ingests == 3
    got2 = report_tasks._task_seconds(full_reader, "recombination")
    assert got2 == got1
    assert ingests == 3

    # _recombination_report patches summary.csv atomically once using _task_seconds.
    out = tmp_path / "out"
    part_dir = report_tables.contig_part(
        out,
        "recombination",
        "c_new",
        {"summary": pd.DataFrame([{"contig": "c_new", "elapsed_seconds": None}])},
    )
    curve = SimpleNamespace(edges_bp=np.asarray([0, 100], dtype=np.int64), rate_cM_per_Mb=np.asarray([1.0]), called_rate_cM_per_Mb=np.asarray([0.5]), effective_meioses=np.asarray([2.0]))
    ts_calls = 0
    orig_ts = report_tasks._task_seconds

    def _spy_ts(r, stage):
        nonlocal ts_calls
        ts_calls += 1
        return orig_ts(r, stage)

    monkeypatch.setattr(report_tasks, "_task_seconds", _spy_ts)
    written = report_tasks._recombination_report(out, [(part_dir, curve)], reader=early_reader)
    assert ts_calls == 1
    summary_df = pd.read_csv(out / "recombination" / "summary.csv")
    # Tolerance for decimal text round-trip of stored 9.25.
    assert math.isclose(float(summary_df.loc[0, "elapsed_seconds"]), 9.25, rel_tol=1e-9, abs_tol=1e-10)
    assert (out / "recombination" / "maps.pdf") in written
    # Direct write_recombination accepts elapsed_seconds=None unchanged.
    assert report_recombination.write_recombination(out / "empty", [], elapsed_seconds=None) == []


# ---------------------------------------------------------------------------
# ACT-50: Results caching/pickle, per-contig genetic_map, nodes_only, scoping
# ---------------------------------------------------------------------------


def test_act50_results_cache_and_compact_pickle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _RESTORED_RESULTS_CACHE.clear()
    root = tmp_path / "run_res"
    # Pad manifest so omitting it from pickle is visibly huge.
    big_pad = "x" * 200_000
    store, _, resolved, _ = _init_minimal_run(root, synthetic=True, extra_manifest={"pad": big_pad})
    reader = Results(root)
    assert reader.analysis is reader.analysis
    assert reader.input_sample_ids is reader.input_sample_ids

    # simulation_manifest caching + invalidation on identity/offset change.
    from haplotype_reconstruction.stages.inputs import simulation_records

    fake_sm = SimpleNamespace(identity="sim-id-77", seed=77, contigs=("c1", "c2"))
    load_calls = 0

    def _fake_load(_st):
        nonlocal load_calls
        load_calls += 1
        return fake_sm

    token = ["tok-1"]
    run_cls = type(reader._store.run)
    orig_info = run_cls.info

    def _fake_info(self_file, key: str):
        if key == simulation_records.MANIFEST:
            return SimpleNamespace(identity=token[0], offset=12, stored_bytes=34)
        return orig_info(self_file, key)

    monkeypatch.setattr(simulation_records, "load_manifest", _fake_load)
    monkeypatch.setattr(run_cls, "info", _fake_info)
    assert reader.simulation_manifest() is fake_sm
    assert reader.simulation_manifest() is fake_sm
    assert load_calls == 1
    token[0] = "tok-2"
    assert reader.simulation_manifest() is fake_sm
    assert load_calls == 2

    # Pickle omits 200 KB _manifest and caches restored Results in _RESTORED_RESULTS_CACHE.
    raw_pickle = pickle.dumps(reader, protocol=5)
    assert len(raw_pickle) < 5_000
    r1 = pickle.loads(raw_pickle)
    r2 = pickle.loads(raw_pickle)
    assert r1 is r2
    assert r1.contigs == ("c1", "c2")

    # StoreLocation exclusion preserved across pickle round-trip.
    root_ex = tmp_path / "run_ex"
    _, _, res_ex, _ = _init_minimal_run(root_ex, exclude_contigs=("c2",))
    loc = analysis_location(root_ex / "checkpoints", res_ex.analysis)
    reader_ex = Results(root_ex, checkpoints=loc)
    restored_ex = pickle.loads(pickle.dumps(reader_ex, protocol=5))
    assert restored_ex.contigs == ("c1",)
    assert restored_ex.analysis.excluded == ("c2",)


def test_act50_genetic_map_and_pair_sharing_scoping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cmap1 = ChromosomeGeneticMap("c1", np.asarray([0.0, 1e6, 2e6]), np.asarray([0.0, 1.0, 2.5]), 1.0)
    cmap2 = ChromosomeGeneticMap("c2", np.asarray([0.0, 1e6]), np.asarray([0.0, 1.2]), 1.0)
    assert cmap1.with_fallback_rate(1.0) is cmap1
    cloned = cmap1.with_fallback_rate(2.5)
    assert cloned.positions_bp is cmap1.positions_bp
    assert cloned.map_cm is cmap1.map_cm
    assert cloned._morgans is cmap1._morgans
    assert cloned._digest == cmap1._digest
    assert cloned.default_rate_cm_per_mb == 2.5  # stored unchanged float

    gset = GeneticMapSet({"c1": cmap1, "c2": cmap2}, 1.0)
    fake_reader = SimpleNamespace(
        contigs=("c1", "c2"),
        input_sample_ids=None,
        manifest={
            "map_identities": {"c1": json_digest(cmap1.identity()), "c2": json_digest(cmap2.identity())},
            "parameters": {"relatedness": {"rate_estimate": "adopt"}},
        },
        _has=lambda c, p: p == "relatedness",
        stage_request=lambda stage: SimpleNamespace(key="relatedness/families", identity="rid", schema=1),
        _file=lambda c: "RUN_FILE",
        relatedness=lambda: pytest.fail("full relatedness() decode should not be called"),
    )
    read_item_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        results_pair_sharing,
        "read_items",
        lambda f, k, i, items: (read_item_calls.append(tuple(items)), SimpleNamespace(payload={"schema": 1, "rate": {"decision": "adopted", "working_rate_cm_per_mb": 3.0}}))[1],
    )
    wm = results_pair_sharing.verified_working_map(fake_reader, cmap1, "c1")
    assert wm.default_rate_cm_per_mb == 3.0  # stored unchanged float
    assert read_item_calls == [("schema", "rate")]

    # run_tasks passes per-contig ChromosomeGeneticMap and skips working-set probes for unselected tasks.
    ws_calls: list[str] = []
    monkeypatch.setattr(report_tasks_mod, "_contig_working_set_bytes", lambda r, c, fam: (ws_calls.append(f"{c}:{fam}"), 0)[1])
    monkeypatch.setattr(report_tasks_mod, "_calibration_working_set_bytes", lambda r: (ws_calls.append("cal"), 0)[1])
    deps = {
        "painting": (TaskKey("painting", "contig", "c1"), TaskKey("painting", "contig", "c2")),
        "calibration": (TaskKey("calibration", "run", "run"),),
    }
    only_c1 = {TaskKey("report", "contig", "c1", "pair_sharing")}
    tasks = report_tasks_mod.run_tasks(fake_reader, tmp_path / "out", deps, pair_sharing=gset, selected=only_c1)
    assert len(tasks) == 1
    assert isinstance(tasks[0].kwargs["genetic_maps"], ChromosomeGeneticMap)
    assert tasks[0].kwargs["genetic_maps"].contig == "c1"
    assert ws_calls == ["c1:pair_sharing"]

    # bind_report_tasks supports per-contig ChromosomeGeneticMap in pair_sharing family.
    all_ps = report_tasks_mod.run_tasks(fake_reader, tmp_path / "out", {"painting": deps["painting"]}, pair_sharing=gset)
    bound = report_resume.bind_report_tasks(all_ps)
    gather = next(t for t in bound if t.key == TaskKey("report", "run", "run", "pair_sharing"))
    options = gather.args[3]
    assert options[-1] == (cmap1.identity(), cmap2.identity())


def test_act50_output_actions_nodes_only_parity_and_recomb_scoping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for synthetic in (False, True):
        for export_enabled in (False, True):
            for pair_sharing in (False, True):
                for report_only in (False, True):
                    root = tmp_path / f"r_{int(synthetic)}_{int(export_enabled)}_{int(pair_sharing)}_{int(report_only)}"
                    _, settings, resolved, manifest = _init_minimal_run(
                        root,
                        contigs=("c1", "c2", "c3"),
                        exclude_contigs=("c3",),
                        synthetic=synthetic,
                        export_enabled=export_enabled,
                        pair_sharing=pair_sharing,
                    )
                    prepared = run.PreparedRun(
                        settings,
                        RunPaths(root, root / "checkpoints", root / "logs"),
                        2,
                        None,
                        resolved.parameters,
                        configure.genetic_maps(settings),
                        manifest,
                        resolved.analysis,
                    )
                    full = run._output_actions(prepared, resolved, report_only=report_only)
                    with monkeypatch.context() as m:
                        m.setattr(run, "_analysis_reader", lambda *a, **kw: pytest.fail("_analysis_reader called in nodes_only"))
                        nodes = run._output_actions(prepared, resolved, report_only=report_only, nodes_only=True)
                    assert all(isinstance(v, Node) for v in nodes.values())
                    full_topo = {k: (v.dependencies if isinstance(v, Node) else v.depends_on) for k, v in full.items()}
                    nodes_topo = {k: v.dependencies for k, v in nodes.items()}
                    assert nodes_topo == full_topo
                    if not report_only and synthetic and export_enabled and pair_sharing:
                        rec_c1 = full[TaskKey("report", "contig", "c1", "recombination")]
                        rec_run = full[TaskKey("report", "run", "run", "recombination")]
                        assert isinstance(rec_c1, Task) and rec_c1.kwargs == {"elapsed_seconds": None, "lookup_elapsed": False}
                        assert isinstance(rec_run, Task) and rec_run.function is report_tasks._recombination_report

    # _resume_configuration calls _check_recombination_bindings once, scoped to contigs.
    from haplotype_reconstruction.stages.init import records as init_records
    from haplotype_reconstruction.store.protocol import mark_complete

    root = tmp_path / "run_scope"
    store, settings, resolved, manifest = _init_minimal_run(root, contigs=("c1", "c2", "c3"))
    from haplotype_reconstruction.stages.configure import bind_resolved

    bind_resolved(store.run, resolved)
    mark_complete(store.run, "init", {"configuration/resolved": resolved.identity})
    fake_source = SimpleNamespace(
        kind="vcf",
        manifest_entry=lambda: dict(manifest["source"]),
    )
    prepared = run.PreparedRun(
        settings,
        RunPaths(root, root / "checkpoints", root / "logs"),
        2,
        fake_source,
        resolved.parameters,
        configure.genetic_maps(settings),
        manifest,
        resolved.analysis,
    )
    monkeypatch.setattr(run, "_manifest_for", lambda *a, **kw: dict(manifest))
    monkeypatch.setattr(run, "_match_manifest", lambda *a, **kw: None)
    monkeypatch.setattr(init_records, "expected", lambda m, r: "ok")
    monkeypatch.setattr("haplotype_reconstruction.store.protocol.resume", lambda *a, **kw: object())
    calls: list[Any] = []
    monkeypatch.setattr(run, "_check_recombination_bindings", lambda st, res, **kw: calls.append(kw))
    run._resume_configuration(prepared, tie_reverse=False, tie_keep=(), contigs=("c2",))
    assert calls == [{"contigs": ("c2",)}]
    calls.clear()
    run._resume_configuration(prepared, tie_reverse=False, tie_keep=(), contigs=None)
    assert calls == [{}]


# ---------------------------------------------------------------------------
# ACT-56: wide founder VCF cell warning and optional max_cells guard
# ---------------------------------------------------------------------------


def test_act56_wide_founder_vcf_warn_and_max_cells(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert WIDE_MATRIX_WARN_CELLS == 10**9
    sites = project_sites(_make_released_sites("c1", n_sites=5), full_length=False)
    panels = [(np.asarray([100, 200, 300, 400, 500]), np.zeros((4, 5), dtype=np.int8))]  # 5 * 4 = 20 cells

    with caplog.at_level(logging.WARNING):
        write_founder_vcf(tmp_path / "ok.vcf.gz", sites, panels, "founder_refit", synthetic=True, file_format="vcf", warn_cells=21)
    assert not caplog.records

    with caplog.at_level(logging.WARNING):
        write_founder_vcf(tmp_path / "warn.vcf.gz", sites, panels, "founder_refit", synthetic=True, file_format="vcf", warn_cells=20)
    assert any("20 cells" in rec.message for rec in caplog.records)

    with pytest.raises(ValueError, match="exceeding max_cells=19"):
        write_founder_vcf(tmp_path / "fail.vcf.gz", sites, panels, "founder_refit", synthetic=True, file_format="vcf", max_cells=19)


# ---------------------------------------------------------------------------
# T2-04: run_status survives ValueError from load_index on one contig
# ---------------------------------------------------------------------------


def test_t2_04_run_status_survives_bad_contig_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from haplotype_reconstruction.store import status_index

    root = tmp_path / "run_status"
    store, _, _, _ = _init_minimal_run(root, contigs=("c1", "c2"))
    # Create valid contig containers for c1 and c2.
    store.contig("c1").put("marker", {"ok": 1})
    store.contig("c2").put("marker", {"ok": 1})
    # Write garbage into c1's container via load_index spy raising ValueError for c1 only.
    real_load = status_index.load_index

    def _spy_load(file):
        if file.label.endswith("c1.ckpt"):
            raise ValueError("corrupt contig header")
        return real_load(file)

    monkeypatch.setattr(status_index, "load_index", _spy_load)
    report_all = iface_status.run_status(root)
    assert "c2" in report_all["contigs"]
    assert "error" not in report_all["contigs"]["c2"]
    report = iface_status.run_status(root, contigs=["c2"])
    assert "c2" in report["contigs"]
    assert report["exit_code"] == 0
    assert report["errors"] == []


# ---------------------------------------------------------------------------
# Secondary exact wins: write_site_miss & phase_set_starts
# ---------------------------------------------------------------------------


def test_secondary_write_site_miss_and_phase_set_starts(tmp_path: Path) -> None:
    fit = {
        "contigs": {
            "c1": {"positions": [10, 20], "rates": [0.1, -0.2], "weight": [0.5, 0.25]},
            "c2": {"positions": [], "rates": [], "weight": []},
        },
        "classes": ["clean", "hard", "mid"],
        "shares": [0.7, 0.2, 0.1],
        "class_sites": [70, 20, 10],
        "hard_rate": 0.2,
        "log_likelihood": -12.5,
        "eligible_sites": 100,
        "hard_sites": 20,
        "direction_sites": [10, 10],
        "iterations": 4,
        "kkt_gap": 1e-6,
        "capped": False,
        "homozygote_factor": 2.0,
    }
    paths = report_tables.write_site_miss(tmp_path, fit)
    assert len(paths) == 2
    df = pd.read_csv(paths[0])
    assert len(df) == 2
    assert df["direction"].tolist() == ["ALT", "REF"]
    assert math.isclose(float(df.loc[1, "rate"]), 0.2, rel_tol=1e-9, abs_tol=1e-10)
    assert report_tables.write_site_miss(tmp_path, None) == []

    comps = np.asarray([0, 0, 1, 1, 1], dtype=np.int32)
    ps = phase_set_starts(comps, [np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.asarray([2], dtype=np.int64)])
    assert ps is not None
    assert ps[0] is ps[1]
    np.testing.assert_array_equal(ps[0], np.asarray([0, 2]))
    np.testing.assert_array_equal(ps[2], np.asarray([0, 2, 3]))


# ---------------------------------------------------------------------------
# ADV47-11-01..10 regression tests
# ---------------------------------------------------------------------------


def _make_small_compactable_coded(n_entries: int = 6, n_sites: int = 4) -> CodedLikelihoods:
    widths = np.asarray([1], dtype=np.uint8)
    rows = np.asarray([0], dtype=np.int64)
    offsets = np.asarray([0, n_entries], dtype=np.int64)
    pairs = np.arange(n_entries * 2, dtype=np.int32).reshape(n_entries, 2)
    values = np.linspace(0.1, 0.9, n_entries * 3, dtype=np.float64).reshape(n_entries, 3)
    c8 = np.arange(n_sites, dtype=np.uint8).reshape(1, n_sites) % n_entries
    return CodedLikelihoods(
        sites=n_sites,
        widths=widths,
        rows=rows,
        offsets=offsets,
        pairs=pairs,
        values=values,
        codes8=c8,
        codes16=np.empty((0, n_sites), dtype=np.uint16),
        codes32=np.empty((0, n_sites), dtype=np.uint32),
        dense=np.empty((0, n_sites, 3), dtype=np.float64),
    )


def test_adv47_11_01_slice_cache_reentrant_gc_no_deadlock() -> None:
    import threading
    from haplotype_reconstruction.contracts.likelihoods import _SLICE_CACHE_LOCK

    errors: list[BaseException] = []

    def _worker() -> None:
        was_enabled = gc.isenabled()
        old_thresh = gc.get_threshold()
        try:
            # _SLICE_CACHE_LOCK must be reentrant on the same thread.
            with _SLICE_CACHE_LOCK:
                with _SLICE_CACHE_LOCK:
                    pass

            # Part A: deterministic re-entrant eviction of both source and span entry while lock is held.
            gc.disable()
            c_dead = _make_small_compactable_coded()
            dead_id = id(c_dead)
            dead_slice = c_dead._slice_sites_shared(0, 2, include_likelihoods=True)
            cyc_dead: list[Any] = [c_dead, dead_slice]
            cyc_dead.append(cyc_dead)
            del c_dead, dead_slice, cyc_dead

            c_live = _make_small_compactable_coded()
            live_id = id(c_live)
            live_keep = c_live._slice_sites_shared(0, 2, include_likelihoods=True)
            live_drop = c_live._slice_sites_shared(2, 4, include_likelihoods=True)
            cyc_entry: list[Any] = [live_drop]
            cyc_entry.append(cyc_entry)
            del live_drop, cyc_entry

            with _SLICE_CACHE_LOCK:
                gc.collect()
            assert dead_id not in _SLICE_CACHE
            assert (2, 4) not in _SLICE_CACHE[live_id][1]
            assert (0, 2) in _SLICE_CACHE[live_id][1]
            again = c_live._slice_sites_shared(0, 2, include_likelihoods=True)
            assert again.offsets is live_keep.offsets
            assert again.values is live_keep.values

            # Part B: trigger cyclic GC during _slice_sites_shared via threshold (1, 1, 1).
            for _ in range(25):
                gc.disable()
                old_c = _make_small_compactable_coded()
                s_old = old_c._slice_sites_shared(0, 2, include_likelihoods=True)
                cyc: list[Any] = [old_c, s_old]
                cyc.append(cyc)
                del old_c, s_old, cyc
                new_c = _make_small_compactable_coded()
                gc.set_threshold(1, 1, 1)
                gc.enable()
                s1 = new_c._slice_sites_shared(0, 2, include_likelihoods=False)
                s2 = new_c._slice_sites_shared(0, 2, include_likelihoods=True)
                assert s1.offsets is s2.offsets
                del s1, s2, new_c
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
        finally:
            gc.set_threshold(*old_thresh)
            if was_enabled:
                gc.enable()
            else:
                gc.disable()
            gc.collect()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=10.0)
    assert not thread.is_alive(), "_slice_sites_shared deadlocked on re-entrant cyclic GC"
    assert not errors, f"worker failed: {errors!r}"


def test_adv47_11_02_founder_release_header_runs_and_channel_mode() -> None:
    from haplotype_reconstruction.outputs.export.founders import _founder_release_header_lines

    amb = {"uncertainty_interval": [100, 300], "kind": "tie", "alternative_count": 2}
    cnt = {"uncertainty_interval": [100, 200], "cause": "cap", "domain_size": 10, "evaluated": 3}

    # 1. Non-contiguous indexed segments split into separate runs with suffixed IDs.
    segs_gap = [
        {"source_component": 0, "segment_index": 0, "ambiguity_indices": [0]},
        {"source_component": 0, "segment_index": 1, "ambiguity_indices": []},
        {"source_component": 0, "segment_index": 2, "ambiguity_indices": [0]},
    ]
    lines_gap = _founder_release_header_lines(segs_gap, {"ambiguity": [amb]})
    assert len(lines_gap) == 2
    assert "ID=a0_0,SourceComponent=0,SegmentIndex=0," in lines_gap[0]
    assert "ID=a0_1,SourceComponent=0,SegmentIndex=2," in lines_gap[1]
    assert all("SourceComponentEnd" not in line for line in lines_gap)

    # 2. Cross-source indexed segments split instead of emitting inverted SegmentStart > SegmentEnd.
    segs_xsrc = [
        {"source_component": 0, "segment_index": 5, "ambiguity_indices": [0]},
        {"source_component": 1, "segment_index": 0, "ambiguity_indices": [0]},
    ]
    lines_xsrc = _founder_release_header_lines(segs_xsrc, {"ambiguity": [amb]})
    assert len(lines_xsrc) == 2
    assert "ID=a0_0,SourceComponent=0,SegmentIndex=5," in lines_xsrc[0]
    assert "ID=a0_1,SourceComponent=1,SegmentIndex=0," in lines_xsrc[1]
    assert all("SourceComponentEnd" not in line and "SegmentStart=5,SegmentEnd=0" not in line for line in lines_xsrc)

    # 3. Duplicate index in one segment skipped; contiguous next segment merges; segment_index jump splits.
    segs_dup = [
        {"source_component": 0, "segment_index": 0, "ambiguity_indices": [0, 0]},
        {"source_component": 0, "segment_index": 1, "ambiguity_indices": [0]},
    ]
    lines_dup = _founder_release_header_lines(segs_dup, {"ambiguity": [amb]})
    assert len(lines_dup) == 1
    assert "ID=a0,SourceComponent=0,SegmentStart=0,SegmentEnd=1,ComponentStart=0,ComponentEnd=1," in lines_dup[0]

    segs_jump = [
        {"source_component": 0, "segment_index": 0, "ambiguity_indices": [0]},
        {"source_component": 0, "segment_index": 2, "ambiguity_indices": [0]},
    ]
    lines_jump = _founder_release_header_lines(segs_jump, {"ambiguity": [amb]})
    assert len(lines_jump) == 2
    assert "ID=a0_0,SourceComponent=0,SegmentIndex=0," in lines_jump[0]
    assert "ID=a0_1,SourceComponent=0,SegmentIndex=2," in lines_jump[1]

    # 4. Inline branch: shared dict object and equal dict copy across source components match identically.
    shared_lines = _founder_release_header_lines(
        [
            {"source_component": 0, "segment_index": 5, "ambiguity": [amb]},
            {"source_component": 1, "segment_index": 0, "ambiguity": [amb]},
        ]
    )
    copy_lines = _founder_release_header_lines(
        [
            {"source_component": 0, "segment_index": 5, "ambiguity": [dict(amb)]},
            {"source_component": 1, "segment_index": 0, "ambiguity": [dict(amb)]},
        ]
    )
    assert shared_lines == copy_lines
    assert len(shared_lines) == 2
    assert "ID=a0,SourceComponent=0,SegmentIndex=5," in shared_lines[0]
    assert "ID=a1,SourceComponent=1,SegmentIndex=0," in shared_lines[1]

    # 5. Inline non-contiguous segments split into suffixed IDs.
    inline_gap = _founder_release_header_lines(
        [
            {"source_component": 0, "segment_index": 0, "ambiguity": [amb]},
            {"source_component": 0, "segment_index": 1, "ambiguity": []},
            {"source_component": 0, "segment_index": 2, "ambiguity": [dict(amb)]},
        ]
    )
    assert len(inline_gap) == 2
    assert "ID=a0_0," in inline_gap[0] and "ID=a0_1," in inline_gap[1]

    # 6. Empty release_records={} and partial per-channel release_records preserve inline headers.
    inline_segs = [{"source_component": 0, "segment_index": 0, "ambiguity": [amb], "count_unverified": [cnt]}]
    empty_dict_lines = _founder_release_header_lines(inline_segs, release_records={})
    assert len(empty_dict_lines) == 2
    partial_segs = [{"source_component": 0, "segment_index": 0, "ambiguity_indices": [0], "count_unverified": [cnt]}]
    partial_lines = _founder_release_header_lines(partial_segs, release_records={"ambiguity": [amb]})
    assert len(partial_lines) == 2
    assert any(line.startswith("##founder_count_verification=") for line in partial_lines)
    assert any(line.startswith("##founder_ambiguity=") for line in partial_lines)

    # 7. docs/user/outputs.md no longer references removed SourceComponentEnd.
    docs_text = (Path(__file__).resolve().parents[2] / "docs" / "user" / "outputs.md").read_text(encoding="utf-8")
    assert "SourceComponentEnd" not in docs_text


def test_adv47_11_03_founder_release_validation_freeze_and_numpy_indices() -> None:
    from haplotype_reconstruction.contracts.assembly import collect_release_tables

    def _release(segs, *, amb=(), cont=(), cnt=()):
        return FounderRelease(
            segments=tuple(segs),
            carrier_withheld_by_component=(0,) * len(segs),
            unobserved_founder_alleles=0,
            founder_continuity_breaks=0,
            assembly_ambiguous_alleles=0,
            assembly_ambiguity_metadata="recorded",
            assembly_continuation_unverified_records=len(cont),
            assembly_count_unverified_records=len(cnt),
            ambiguity_records=amb,
            continuation_unverified_records=cont,
            count_unverified_records=cnt,
        )

    rec_a = {"kind": "tie", "alternative_count": 2}
    rec_b = {"kind": "tie", "alternative_count": 3}

    # 1. Dangling index when all three tables are empty raises in __post_init__ and collect_release_tables.
    dangling_seg = _make_segment([100, 200], np.zeros((2, 2), np.int8), ambiguity_indices=(0,))
    with pytest.raises(InputError, match="out of range"):
        _release([dangling_seg])
    bypass_dangling = SimpleNamespace(
        segments=(dangling_seg,), ambiguity_records=(), continuation_unverified_records=(), count_unverified_records=()
    )
    with pytest.raises(InputError, match="out of range"):
        collect_release_tables(bypass_dangling)  # type: ignore[arg-type]

    # 2. Disagreement (value, length) and out-of-range with inline+indices rejected consistently.
    for bad_inline, bad_idx, match in (
        ((rec_a,), (0,), "disagrees"),
        ((rec_b,), (0, 0), "disagrees"),
        ((rec_a,), (99,), "out of range"),
        ((rec_b,), (True,), "out of range"),
        ((rec_b,), (-1,), "out of range"),
    ):
        seg = _make_segment([100, 200], np.zeros((2, 2), np.int8), ambiguity=bad_inline, ambiguity_indices=bad_idx)
        with pytest.raises(InputError, match=match):
            _release([seg], amb=(rec_b,))
        bypass = SimpleNamespace(
            segments=(seg,), ambiguity_records=(rec_b,), continuation_unverified_records=(), count_unverified_records=()
        )
        with pytest.raises(InputError, match=match):
            collect_release_tables(bypass)  # type: ignore[arg-type]

    # 3. __payload_decode__ rejects disagreeing inline + indices as well.
    good = _release(
        [_make_segment([100, 200], np.zeros((2, 2), np.int8), ambiguity_indices=(0,))],
        amb=(rec_a,),
    )
    payload_mismatch = to_payload(good)
    payload_mismatch["segments"][0]["ambiguity"] = [rec_b]
    with pytest.raises(InputError, match="disagrees"):
        from_payload(FounderRelease, payload_mismatch)
    payload_len = to_payload(good)
    payload_len["segments"][0]["ambiguity"] = [rec_a, rec_a]
    with pytest.raises(InputError, match="disagrees"):
        from_payload(FounderRelease, payload_len)

    # 4. np.int64 indices across all three channels coerce to Python int in __payload_encode__ and round-trip.
    np_seg = _make_segment(
        [100, 200],
        np.zeros((2, 2), np.int8),
        ambiguity_indices=(np.int64(0),),  # type: ignore[arg-type]
        continuation_unverified_indices=(np.int64(0),),  # type: ignore[arg-type]
        count_unverified_indices=(np.int64(0),),  # type: ignore[arg-type]
    )
    np_rel = _release([np_seg], amb=(rec_a,), cont=({"cause": "cap"},), cnt=({"cause": "cap"},))
    encoded = to_payload(np_rel)
    for key in ("ambiguity_indices", "continuation_unverified_indices", "count_unverified_indices"):
        vals = encoded["segments"][0][key]
        assert vals == [0] and all(type(x) is int for x in vals)
    decoded = from_payload(FounderRelease, encoded)
    assert decoded.segments[0].ambiguity_indices == (0,)
    assert decoded.segments[0].continuation_unverified_indices == (0,)
    assert decoded.segments[0].count_unverified_indices == (0,)

    # 5. Writable ndarray in *_records is frozen on both table and hydrated segments; caller buffer stays writable.
    buf = np.array([1, 2, 3], dtype=np.int64)
    rec_arr = {"vals": buf}
    hyd = _release(
        [_make_segment([100, 200], np.zeros((2, 2), np.int8), ambiguity_indices=(0,))],
        amb=(rec_arr,),
    )
    assert buf.flags.writeable
    assert not hyd.ambiguity_records[0]["vals"].flags.writeable
    assert not hyd.segments[0].ambiguity[0]["vals"].flags.writeable
    assert hyd.segments[0].ambiguity[0] is hyd.ambiguity_records[0]

    # Equal ndarray in inline + table does not raise ambiguous-truth ValueError.
    both_arr = _release(
        [_make_segment([100, 200], np.zeros((2, 2), np.int8), ambiguity=(rec_arr,), ambiguity_indices=(0,))],
        amb=({"vals": np.array([1, 2, 3], dtype=np.int64)},),
    )
    assert not both_arr.ambiguity_records[0]["vals"].flags.writeable

    # Empty segments still freezes non-empty *_records.
    empty_rel = _release([], amb=({"vals": buf},))
    assert not empty_rel.ambiguity_records[0]["vals"].flags.writeable


def test_adv47_11_04_freeze_immutable_separate_readonly_memo() -> None:
    from haplotype_reconstruction.contracts.payload import _freeze_immutable

    @dataclass(frozen=True)
    class _Box:
        x: Any

    shared = ([1, 2],)
    box_first = _freeze_immutable((_Box(shared), shared))
    assert isinstance(box_first[1][0], tuple) and box_first[1] == ((1, 2),)
    assert isinstance(box_first[0].x[0], list) and box_first[0].x[0] == [1, 2]

    shared_first = _freeze_immutable((shared, _Box(shared)))
    assert isinstance(shared_first[0][0], tuple) and shared_first[0] == ((1, 2),)
    assert isinstance(shared_first[1].x[0], list) and shared_first[1].x[0] == [1, 2]

    shared_mp = MappingProxyType({"k": [3, 4]})
    mp_a = _freeze_immutable((_Box(shared_mp), shared_mp))
    mp_b = _freeze_immutable((shared_mp, _Box(shared_mp)))
    assert isinstance(mp_a[1]["k"], tuple) and isinstance(mp_a[0].x["k"], list)
    assert isinstance(mp_b[0]["k"], tuple) and isinstance(mp_b[1].x["k"], list)

    arr = np.array([5, 6], dtype=np.int64)
    shared_arr = (arr,)
    two_boxes = _freeze_immutable((_Box(shared_arr), _Box(shared_arr)))
    assert two_boxes[0].x is two_boxes[1].x
    assert not two_boxes[0].x[0].flags.writeable


def test_adv47_11_05_slice_non_ndarray_guards() -> None:
    class _DummyTable:
        __slots__ = ("data",)  # non-ndarray, no .flags, non-weakrefable

        def __init__(self, data: np.ndarray) -> None:
            self.data = data

        def gather_rows(self, first: int, last: int, indices: np.ndarray) -> np.ndarray:
            return self.data[first:last][indices]

    base = _make_small_compactable_coded(n_entries=6, n_sites=4)
    dummy_pairs = _DummyTable(base.pairs.copy())
    dummy_values = _DummyTable(base.values.copy())

    both_dummy = CodedLikelihoods(
        sites=base.sites,
        widths=base.widths,
        rows=base.rows,
        offsets=base.offsets,
        pairs=dummy_pairs,  # type: ignore[arg-type]
        values=dummy_values,  # type: ignore[arg-type]
        codes8=base.codes8,
        codes16=base.codes16,
        codes32=base.codes32,
        dense=base.dense,
    )
    s_true = both_dummy._slice_sites_shared(0, 2, include_likelihoods=True)
    s_false = both_dummy._slice_sites_shared(0, 2, include_likelihoods=False)
    assert s_true.pairs is dummy_pairs and s_true.values is dummy_values
    assert s_false.pairs is dummy_pairs
    assert id(both_dummy) not in _SLICE_CACHE

    # ndarray pairs + non-ndarray values: False caches compacted g_holder; True must NOT index dummy_values.
    val_dummy = CodedLikelihoods(
        sites=base.sites,
        widths=base.widths,
        rows=base.rows,
        offsets=base.offsets,
        pairs=base.pairs,
        values=dummy_values,  # type: ignore[arg-type]
        codes8=base.codes8,
        codes16=base.codes16,
        codes32=base.codes32,
        dense=base.dense,
    )
    sv_false = val_dummy._slice_sites_shared(0, 2, include_likelihoods=False)
    assert sv_false.pairs.shape[0] <= 2  # compacted
    sv_true = val_dummy._slice_sites_shared(0, 2, include_likelihoods=True)
    assert sv_true.values is dummy_values
    assert sv_true.pairs is base.pairs


@pytest.mark.parametrize("protocol", [4, 5])
def test_adv47_11_06_slice_cache_dedup_multiple_likelihood_slices(protocol: int) -> None:
    cl = _make_small_compactable_coded(n_entries=8, n_sites=6)
    dense_obs = np.empty((0, 6), dtype=bool)
    ref_gl = cl.gather(slice(None), slice(0, 2))

    # Two distinct LikelihoodSlice wrappers over the same compacted span share code/pair/values arrays.
    u1, u2 = pickle.loads(pickle.dumps((LikelihoodSlice(cl, 0, 2), LikelihoodSlice(cl, 0, 2)), protocol=protocol))
    assert u1.source.offsets is u2.source.offsets
    assert u1.source.pairs is u2.source.pairs
    assert u1.source.codes8 is u2.source.codes8
    assert u1.source.values is u2.source.values
    # Exact lookup of unchanged stored float64 triples.
    np.testing.assert_array_equal(u1.gather(slice(None), slice(None)), ref_gl)

    # PairArray first, then two distinct LikelihoodSlice wrappers, then PairArray: all share code/pair, slices share values.
    p1, l1, l2, p2 = pickle.loads(
        pickle.dumps(
            (
                PairArray(cl, dense_obs, "observed", start=0, stop=2),
                LikelihoodSlice(cl, 0, 2),
                LikelihoodSlice(cl, 0, 2),
                PairArray(cl, dense_obs, "observed", start=0, stop=2),
            ),
            protocol=protocol,
        )
    )
    assert p1.source.offsets is l1.source.offsets is l2.source.offsets is p2.source.offsets
    assert p1.source.pairs is l1.source.pairs is l2.source.pairs is p2.source.pairs
    assert p1.source.codes8 is l1.source.codes8 is l2.source.codes8 is p2.source.codes8
    assert l1.source.values is l2.source.values
    np.testing.assert_array_equal(l2.gather(slice(None), slice(None)), ref_gl)

    # Verify g_holder is cleared once values is populated, and cache clears on GC.
    pa_live = cl._slice_sites_shared(0, 2, include_likelihoods=False)
    lh_live = cl._slice_sites_shared(0, 2, include_likelihoods=True)
    lh_live2 = cl._slice_sites_shared(0, 2, include_likelihoods=True)
    assert lh_live.values is lh_live2.values
    entry = _SLICE_CACHE[id(cl)][1][(0, 2)]
    assert entry[6] == [None]  # g_holder cleared
    del u1, u2, p1, l1, l2, p2, pa_live, lh_live, lh_live2, entry
    gc.collect()
    assert not _SLICE_CACHE.get(id(cl), (None, {}))[1]


def test_adv47_11_07_overflow_release_export_and_mixed_compaction(tmp_path: Path) -> None:
    from haplotype_reconstruction.contracts.assembly import _expand_continuation_record
    from haplotype_reconstruction.contracts.payload import _freeze_immutable

    # 1. Mixed input seeds from pre-existing source_anchors / source_multiplicities_table without overwriting indices.
    mixed = {
        "source_anchors": [[1, 2], [3, 4]],
        "source_multiplicities_table": [[10, 20]],
        "local_groups": [
            {"source_anchor_index": 1, "source_multiplicities_index": 0},
            {"source_anchor": [1, 2], "source_multiplicities": [10, 20]},
            {"source_anchor": [5, 6], "source_multiplicities": [30, 40]},
        ],
    }
    compacted = compact_overflow_release(mixed)
    assert compacted["source_anchors"] == [[1, 2], [3, 4], [5, 6]]
    assert compacted["source_multiplicities_table"] == [[10, 20], [30, 40]]
    assert compacted["local_groups"] == [
        {"source_anchor_index": 1, "source_multiplicities_index": 0},
        {"source_anchor_index": 0, "source_multiplicities_index": 0},
        {"source_anchor_index": 2, "source_multiplicities_index": 1},
    ]
    expanded = _expand_continuation_record(_freeze_immutable({"overflow_release": compacted}))
    assert [g["source_anchor"] for g in expanded["overflow_release"]["local_groups"]] == [(3, 4), (1, 2), (5, 6)]
    assert [g["source_multiplicities"] for g in expanded["overflow_release"]["local_groups"]] == [
        (10, 20),
        (10, 20),
        (30, 40),
    ]

    # 2. Full export_records + write_manifest covers overflow_release under unchanged released-allele-export-v4.
    cont_rec = {
        "uncertainty_interval": [100, 400],
        "cause": "branch_cap",
        "alternative_count": 2,
        "local_disagreement_intervals": [[100, 200]],
        "overflow_release": {
            "local_groups": [
                {"source_anchor": [0, 1], "source_multiplicities": [2, 1]},
                {"source_anchor": [0, 1], "source_multiplicities": [2, 1]},
                {"source_anchor": [1, 0], "source_multiplicities": [1, 2]},
            ]
        },
    }
    seg = _make_segment([100, 200], np.zeros((2, 2), np.int8), continuation_unverified_indices=(0,))
    rel = FounderRelease(
        segments=(seg,),
        carrier_withheld_by_component=(0,),
        unobserved_founder_alleles=0,
        founder_continuity_breaks=0,
        assembly_ambiguous_alleles=0,
        assembly_ambiguity_metadata="recorded",
        assembly_continuation_unverified_records=1,
        assembly_count_unverified_records=0,
        continuation_unverified_records=(cont_rec,),
    )
    dest = tmp_path / "exp_overflow"
    cfg = ExportConfig(products=("founders",), file_format="vcf")
    entry = export_run.export_records(
        dest, "c1", settings=cfg, sites=_make_released_sites("c1", n_sites=4), founders=rel, synthetic=True, index=False
    )
    manifest = export_run.write_manifest(dest, tmp_path / "ckpt", synthetic=True, reference=None, contigs=[entry], settings=cfg)
    assert manifest["schema"] == "released-allele-export-v4"
    on_disk = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    ov = on_disk["contigs"][0]["continuation_unverified_records"][0]["overflow_release"]
    assert ov["source_anchors"] == [[0, 1], [1, 0]]
    assert ov["source_multiplicities_table"] == [[2, 1], [1, 2]]
    assert ov["local_groups"] == [
        {"source_anchor_index": 0, "source_multiplicities_index": 0},
        {"source_anchor_index": 0, "source_multiplicities_index": 0},
        {"source_anchor_index": 1, "source_multiplicities_index": 1},
    ]

    docs_text = (Path(__file__).resolve().parents[2] / "docs" / "user" / "outputs.md").read_text(encoding="utf-8")
    for token in ("source_anchors", "source_multiplicities_table", "source_anchor_index", "source_multiplicities_index"):
        assert token in docs_text


def test_adv47_11_08_simulation_manifest_frozen_and_key_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from haplotype_reconstruction.results.reader import _simulation_manifest_key
    from haplotype_reconstruction.simulation.truth import SimulationManifest
    from haplotype_reconstruction.stages.inputs import simulation_records

    # 1. _simulation_manifest_key returns None when info.identity is missing, empty, or non-str.
    for bad_info in (SimpleNamespace(), SimpleNamespace(identity=None), SimpleNamespace(identity=""), SimpleNamespace(identity=123)):
        stub = SimpleNamespace(info=lambda _k, _i=bad_info: _i, path=None)
        assert _simulation_manifest_key(stub, simulation_records.MANIFEST) is None
    good_stub = SimpleNamespace(info=lambda _k: SimpleNamespace(identity="abc", offset=1, stored_bytes=2), path=None)
    assert _simulation_manifest_key(good_stub, simulation_records.MANIFEST) == (None, "abc", 1, 2)

    # 2. Cached SimulationManifest freezes identity and stocks via dataclasses.replace + _freeze_immutable.
    ident = {"k": "v", "nested": [1, 2]}
    root = tmp_path / "run_sm"
    _init_minimal_run(
        root,
        synthetic=True,
        extra_manifest={"source": {"kind": "simulation", "input_identity": ident, "input_sample_ids": ["s0", "s1", "s2"]}},
    )
    reader = Results(root)
    sm = SimulationManifest(
        state="complete",
        requested_seed=77,
        seed=77,
        contigs=("c1", "c2"),
        identity={"k": "v", "nested": [1, 2]},
        stocks=({"name": "s0", "vals": [10]},),
    )
    calls = 0

    def _load(_st):
        nonlocal calls
        calls += 1
        return sm

    run_cls = type(reader._store.run)
    orig_info = run_cls.info
    monkeypatch.setattr(simulation_records, "load_manifest", _load)
    monkeypatch.setattr(
        run_cls,
        "info",
        lambda self_f, k: SimpleNamespace(identity="tok-1", offset=0, stored_bytes=10)
        if k == simulation_records.MANIFEST
        else orig_info(self_f, k),
    )
    m1 = reader.simulation_manifest()
    m2 = reader.simulation_manifest()
    assert m1 is m2 and calls == 1
    assert m1 is not None and m1.schema == 2
    with pytest.raises(TypeError):
        m1.identity["k"] = "poison"
    assert isinstance(m1.identity["nested"], tuple)
    with pytest.raises(TypeError):
        m1.stocks[0]["name"] = "poison"
    assert isinstance(m1.stocks[0]["vals"], tuple)
    assert reader._simulation_source_digest(m1) == json_digest(ident)
    assert pickle.loads(pickle.dumps(m1, protocol=5)).identity == m1.identity


def test_adv47_11_09_simulation_truth_header_check_before_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from haplotype_reconstruction.simulation.truth import (
        ContigTruth,
        FounderMosaics,
        SimulationManifest,
        TruthCrossovers,
        TruthFlips,
        TruthPainting,
        truth_record,
    )
    from haplotype_reconstruction.stages.inputs import simulation_records
    from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
    from haplotype_reconstruction.store.protocol import publish

    ident_obj = {"design": "tiny", "version": 1}
    root = tmp_path / "run_truth"
    store, _, _, _ = _init_minimal_run(
        root,
        contigs=("c_v47", "c_legacy", "c_bad", "c_missing"),
        sample_ids=("s0",),
        synthetic=True,
        extra_manifest={"source": {"kind": "simulation", "input_identity": ident_obj, "input_sample_ids": ["s0"]}},
    )
    sm = SimulationManifest(
        state="complete",
        requested_seed=77,
        seed=77,
        contigs=("c_v47", "c_legacy", "c_bad", "c_missing"),
        identity=dict(ident_obj),
        sample_ids=("s0",),
    )
    store.run.put(simulation_records.MANIFEST, sm.record())

    def _tiny_truth() -> ContigTruth:
        empty_paint = TruthPainting(
            offsets=np.asarray([0, 0], dtype=np.int64),
            start=np.empty(0, dtype=np.int64),
            end=np.empty(0, dtype=np.int64),
            hap1=np.empty(0, dtype=np.int32),
            hap2=np.empty(0, dtype=np.int32),
        )
        return ContigTruth(
            sample_ids=("s0",),
            positions=np.asarray([10, 20], dtype=np.int64),
            alleles=np.zeros((1, 2, 2), dtype=np.int8),
            painting=empty_paint,
            crossovers=TruthCrossovers(
                child_index=np.empty(0, dtype=np.int64),
                child=(),
                parent=(),
                parent_slot=np.empty(0, dtype=np.int8),
                cohort_index=np.empty(0, dtype=np.int64),
                offsets=np.asarray([0], dtype=np.int64),
                positions=np.empty(0, dtype=np.float64),
            ),
            source_haplotypes=np.zeros((1, 2), dtype=np.int8),
            source_id=np.asarray([0], dtype=np.int32),
            source_population=np.asarray([0], dtype=np.int32),
            total_sources=1,
            reference_derived=np.zeros(2, dtype=bool),
            founder_mosaics=FounderMosaics(
                offsets=np.asarray([0, 1], dtype=np.int64),
                start=np.asarray([0], dtype=np.int64),
                source=np.asarray([0], dtype=np.int32),
            ),
            source_painting=empty_paint,
            flips=TruthFlips(offsets=np.asarray([0, 0, 0], dtype=np.int64), markers=np.empty(0, dtype=np.int64)),
            dropped_positions=np.empty(0, dtype=np.int64),
        )

    rec = truth_record(_tiny_truth())
    src_digest = json_digest(ident_obj)
    publish(store.contig("c_v47"), simulation_records.TRUTH, json_digest(dict(source_digest=src_digest, contig="c_v47")), rec)
    publish(store.contig("c_legacy"), simulation_records.TRUTH, json_digest(dict(source=ident_obj, contig="c_legacy")), rec)
    publish(store.contig("c_bad"), simulation_records.TRUTH, "0" * 64, rec)

    reader = Results(root)
    reads: list[tuple[str, Any]] = []
    orig_read = CheckpointFile._read

    def _spy_read(self_f, info, nthreads, *args, **kwargs):
        if getattr(info, "key", None) == simulation_records.TRUTH:
            reads.append((self_f.label, kwargs.get("items")))
        return orig_read(self_f, info, nthreads, *args, **kwargs)

    monkeypatch.setattr(CheckpointFile, "_read", _spy_read)

    # Current v4.47: 1 header-only check + 1 full decode.
    t47 = reader.simulation_truth("c_v47")
    assert t47.sample_ids == ("s0",)
    assert [it for _, it in reads].count(None) == 1
    assert reads[0][1] == ()

    # Legacy v4.46: header-only primary miss + header-only legacy hit + 1 full decode (NOT 2).
    reads.clear()
    t_leg = reader.simulation_truth("c_legacy")
    assert t_leg.sample_ids == ("s0",)
    assert [it for _, it in reads] == [(), (), None]

    # Genuine mismatch: 0 full decodes, and error names primary v4.47 identity (not legacy).
    reads.clear()
    expected_primary = json_digest(dict(source_digest=src_digest, contig="c_bad"))
    with pytest.raises(CheckpointMismatch) as exc_info:
        reader.simulation_truth("c_bad")
    assert [it for _, it in reads] == [(), ()]
    assert expected_primary in str(exc_info.value)

    # Missing truth raises InputError.
    with pytest.raises(InputError, match="no simulated truth"):
        reader.simulation_truth("c_missing")


def test_adv47_11_10_read_sharing_spill_flush_enospc_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    from haplotype_reconstruction.science.evidence.read_sharing import read_sharing
    from haplotype_reconstruction.science.painting.parameters import ReadStateParameters

    rng = np.random.default_rng(447110)
    contigs = ("c1", "c2", "c3")
    sample_ids = tuple(f"s{i}" for i in range(4))
    params = ReadStateParameters()
    positions = np.arange(1, 2000, 100, dtype=np.int64)
    depths = {c: rng.integers(1, 8, size=(4, len(positions)), dtype=np.int32) for c in contigs}
    sharings = {c: read_sharing(depths[c], positions) for c in contigs}
    published = [{"contig": c, "library": 0, "samples": 4} for c in contigs]

    ref = results_read_sharing.scan_libraries(
        contigs, sample_ids, published, params, 421, lambda c: sharings[c], lambda c: (depths[c], positions),
        max_projection_bytes=64 << 20, max_spill_bytes=64 << 20,
    )
    sample_proj = results_read_sharing.project(sharings["c1"], params)
    assert sample_proj is not None
    one_bytes = int(sample_proj.numerator.astype(np.float64).nbytes + sample_proj.deletions.astype(np.float64).nbytes)

    real_tmp = tempfile.TemporaryFile

    for fail_mode in ("flush", "seek", "read"):
        class _FailingSpill:
            def __init__(self) -> None:
                self._f = real_tmp(mode="w+b")

            def write(self, data: Any) -> int:
                return self._f.write(data)

            def flush(self) -> None:
                if fail_mode == "flush":
                    raise OSError(errno.ENOSPC, "No space left on device")
                self._f.flush()

            def seek(self, offset: int, whence: int = 0) -> int:
                if fail_mode == "seek":
                    raise OSError(errno.ENOSPC, "No space left on device")
                return self._f.seek(offset, whence)

            def read(self, n: int = -1) -> bytes:
                if fail_mode == "read":
                    return b""
                return self._f.read(n)

            def close(self) -> None:
                self._f.close()
                if fail_mode == "flush":
                    raise OSError(errno.ENOSPC, "No space left on device")

        load_count = 0

        def _load_sharing(c: str):
            nonlocal load_count
            load_count += 1
            return sharings[c]

        monkeypatch.setattr(results_read_sharing.tempfile, "TemporaryFile", lambda mode="w+b": _FailingSpill())
        got = results_read_sharing.scan_libraries(
            contigs,
            sample_ids,
            published,
            params,
            421,
            _load_sharing,
            lambda c: (depths[c], positions),
            max_projection_bytes=one_bytes,  # keep 1 contig in RAM, spill remaining 2
            max_spill_bytes=64 << 20,
        )
        assert load_count == 6, f"expected 2 passes (6 loads) for fail_mode={fail_mode}, got {load_count}"
        ref_row, got_row = ref["libraries"][0], got["libraries"][0]
        assert got_row["used_contigs"] == ref_row["used_contigs"]
        # Tolerances rtol=1e-9, atol=1e-10 well above float64 reduction order and below test-statistic scale.
        if ref_row["T"] is None:
            assert got_row["T"] is None
        else:
            assert math.isclose(got_row["T"], ref_row["T"], rel_tol=1e-9, abs_tol=1e-10)
        for c, val in ref_row["leave_one_contig_out_T"].items():
            if val is None:
                assert got_row["leave_one_contig_out_T"][c] is None
            else:
                assert math.isclose(got_row["leave_one_contig_out_T"][c], val, rel_tol=1e-9, abs_tol=1e-10)


def test_release_family_accepts_unverified_shadow_combinations_capped(tmp_path):
    """combinations_capped flows from refinement and join producers through ReleaseFamily, release, payload, and export."""
    import gzip
    from types import SimpleNamespace

    from haplotype_reconstruction.contracts.assembly import FounderRelease, ReleaseAxes, ReleaseFamily
    from haplotype_reconstruction.contracts.payload import from_payload, to_payload
    from haplotype_reconstruction.science.assembly.join.count_step import CountStep
    from haplotype_reconstruction.science.assembly.refinement import count as ref_count
    from haplotype_reconstruction.science.assembly.release import release_founders
    from haplotype_reconstruction.stages.assembly.records import decode_families, encode_families

    axes = ReleaseAxes(0, 2, np.zeros((2, 2), dtype=np.int32), np.array([0, 2, 4], dtype=np.int64))
    positions = np.array([100, 200, 300, 400], dtype=np.int64)
    calls = np.zeros((2, 4), dtype=np.int8)

    # 1. Refinement _unverified_shadow + ReleaseFamily sparse/checkpoint/payload/release round trips.
    built_ref = []
    for capped in (False, True):
        raw = ref_count._unverified_shadow(
            dict(combinations=64, combinations_capped=capped, evaluated=1),
            dict(kind="deletion", round="r0", candidate=0, founders=8),
        )
        rf = ReleaseFamily.from_mapping(dict(raw, start=0, stop=2, source_level=2, branch="b0"))
        assert rf.combinations_capped is capped
        assert rf["combinations_capped"] is capped
        assert "combinations_capped" in rf.keys()

        updated = rf.updated(source_level=3)
        assert updated.combinations_capped is capped
        assert updated.source_level == 3

        (decoded_rec,) = decode_families(encode_families((updated,)))
        assert decoded_rec.combinations_capped is capped
        assert dict(decoded_rec)["combinations_capped"] is capped

        decoded_payload = from_payload(ReleaseFamily, to_payload(updated))
        assert decoded_payload.combinations_capped is capped
        built_ref.append(decoded_rec)

        rel = release_founders([axes], [(positions, calls)], [decoded_rec])
        assert len(rel.count_unverified_records) == 1
        assert rel.count_unverified_records[0]["domain_size"] == 64
        assert rel.count_unverified_records[0]["combinations_capped"] is capped

        rel_rt = from_payload(FounderRelease, to_payload(rel))
        assert rel_rt.count_unverified_records[0]["combinations_capped"] is capped

    # 2. Join CountStep._record_shadow_family forwards combinations_capped on top-level ReleaseFamily and release.
    for capped in (False, True):
        seen = []
        stub = SimpleNamespace(record_count_family=seen.append)
        details = dict(count_unverified=True, combinations=128, combinations_capped=capped, evaluated=2)
        CountStep._record_shadow_family(stub, ((0, 0),), ((0, 0),), details, "join_k0")
        assert len(seen) == 1
        rf_join = ReleaseFamily.from_mapping(dict(seen[0], start=0, stop=2, source_level=1))
        assert rf_join.combinations_capped is capped
        rel_join = release_founders([axes], [(positions, calls)], [rf_join])
        assert rel_join.count_unverified_records[0]["combinations_capped"] is capped

    # 3. Legacy join record carrying combinations_capped only inside shadow=details still forwards cleanly.
    legacy_join = ReleaseFamily.from_mapping(
        dict(
            start=0,
            stop=2,
            status="count_unverified",
            count_unverified=True,
            unresolved_search=True,
            cause="nearest_shadow_budget",
            domain_size=99,
            evaluated=1,
            shadow=dict(combinations=99, combinations_capped=True, evaluated=1),
        )
    )
    assert "combinations_capped" not in legacy_join.keys()
    rel_legacy = release_founders([axes], [(positions, calls)], [legacy_join])
    assert rel_legacy.count_unverified_records[0]["combinations_capped"] is True

    # 4. Records without combinations_capped keep sparse absence in ReleaseFamily and FounderRelease.
    plain = ReleaseFamily.from_mapping(dict(start=0, stop=2, status="count_unverified", count_unverified=True))
    assert plain.combinations_capped is None
    assert "combinations_capped" not in dict(plain)
    assert "combinations_capped" not in plain.keys()
    rel_plain = release_founders([axes], [(positions, calls)], [plain])
    assert "combinations_capped" not in rel_plain.count_unverified_records[0]

    # 5. Export: manifest carries combinations_capped; VCF header marks DomainSizeCapped=true only when capped,
    # and keeps capped vs uncapped records distinct even with identical DomainSize/Evaluated/span.
    rel_both = release_founders([axes], [(positions, calls)], list(reversed(built_ref)))
    assert [r["combinations_capped"] for r in rel_both.count_unverified_records] == [False, True]
    entry = export_run.export_records(
        tmp_path / "exp_capped",
        "c1",
        settings=ExportConfig(products=("founders",), file_format="vcf"),
        sites=_make_released_sites("c1", n_sites=4),
        founders=rel_both,
        synthetic=True,
        index=False,
    )
    assert [r["combinations_capped"] for r in entry["count_unverified_records"]] == [False, True]
    with gzip.open(tmp_path / "exp_capped" / "c1.founders.vcf.gz", "rt", encoding="utf-8") as handle:
        cnt_lines = [line for line in handle if line.startswith("##founder_count_verification=")]
    assert len(cnt_lines) == 2
    assert sum("DomainSizeCapped=true" in line for line in cnt_lines) == 1
    assert any("DomainSize=64,Evaluated=1>" in line for line in cnt_lines)
    assert any("DomainSize=64,DomainSizeCapped=true,Evaluated=1>" in line for line in cnt_lines)


def _scan_release_family_keys(rel: str, src: str, allowed_fields: frozenset[str]):
    """Return ``(rel, func, extra_keys)`` for any assembly dict/update producing keys outside ``ReleaseFamily``."""
    import ast

    sig_keys = frozenset(
        {
            "unresolved_search",
            "count_unverified",
            "representative_prior",
            "source_decision",
            "source_level",
            "domain_size",
            "combinations_capped",
            "replay_panels",
            "cycle_excluded_panels",
            "source_replay_complete",
            "source_search_certified",
            "shadow_alternatives",
            "source_count_key",
            "source_count_kind",
            "source_count_round",
            "joint_combinations",
            "window_domains",
            "domain_basis",
            "window_domains_scope",
        }
    )
    family_vars = frozenset({"family", "fam", "release_family", "updated_family", "out_family"})
    aux_keys = frozenset({"panels", "reason", "cause"})
    tree = ast.parse(src)
    hits: list[tuple[str, str, tuple[str, ...]]] = []

    def _literal_dict_keys(node):
        if isinstance(node, ast.Dict):
            return {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            ks = {kw.arg for kw in node.keywords if kw.arg is not None}
            if node.args and isinstance(node.args[0], ast.Dict):
                ks |= _literal_dict_keys(node.args[0])
            return ks
        return None

    def _is_family_alias_rhs(node) -> bool:
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "release_families":
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_mapping":
            return True
        return False

    def _record_extra(fn: str, ks) -> None:
        if ks:
            extra = tuple(sorted(ks - allowed_fields))
            if extra:
                hits.append((rel, fn, extra))

    def walk(node, fn_stack: tuple[str, ...], aliases: set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_stack = (*fn_stack, node.name)
            aliases = set(aliases)
        fn = ".".join(fn_stack) if fn_stack else "<module>"
        if isinstance(node, ast.Assign):
            if _is_family_alias_rhs(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases.add(target.id)
            for target in node.targets:
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    if target.value.id in family_vars or target.value.id in aliases:
                        if isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str):
                            _record_extra(fn, {target.slice.value})
        ks = None
        is_fam = False
        if isinstance(node, ast.Dict):
            ks = _literal_dict_keys(node)
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id == "dict":
                ks = _literal_dict_keys(node)
                if node.args and isinstance(node.args[0], ast.Name) and (node.args[0].id in family_vars or node.args[0].id in aliases):
                    is_fam = True
            elif isinstance(f, ast.Name) and f.id == "record_family" and len(node.args) >= 3:
                _record_extra(fn, _literal_dict_keys(node.args[2]))
            elif isinstance(f, ast.Attribute) and f.attr == "record_count_family" and node.args:
                _record_extra(fn, _literal_dict_keys(node.args[0]))
            elif isinstance(f, ast.Attribute) and f.attr == "append" and isinstance(f.value, ast.Attribute) and f.value.attr == "release_families" and node.args:
                _record_extra(fn, _literal_dict_keys(node.args[0]))
            elif isinstance(f, ast.Attribute) and f.attr == "updated":
                if isinstance(f.value, ast.Name) and (f.value.id in family_vars or f.value.id in aliases):
                    ks = {kw.arg for kw in node.keywords if kw.arg is not None}
                    is_fam = True
            elif isinstance(f, ast.Attribute) and f.attr == "from_mapping":
                ks = {kw.arg for kw in node.keywords if kw.arg is not None}
                if node.args:
                    arg_ks = _literal_dict_keys(node.args[0])
                    if arg_ks:
                        ks |= arg_ks
                is_fam = True
            elif isinstance(f, ast.Attribute) and f.attr == "update":
                if isinstance(f.value, ast.Name) and (
                    f.value.id in family_vars
                    or f.value.id in aliases
                    or (f.value.id == "updated" and fn == "cap_family_record")
                ):
                    ks = {kw.arg for kw in node.keywords if kw.arg is not None}
                    if node.args and isinstance(node.args[0], ast.Dict):
                        ks |= _literal_dict_keys(node.args[0]) or set()
                    is_fam = True
        if ks and (is_fam or (ks & sig_keys) or ("status" in ks and (ks & aux_keys)) or ("panels" in ks and "reason" in ks)):
            _record_extra(fn, ks)
        for child in ast.iter_child_nodes(node):
            walk(child, fn_stack, aliases)

    walk(tree, (), set())
    return hits


def test_all_release_family_producers_only_emit_declared_fields():
    """Permanent static guard: every ReleaseFamily-shaped dict in assembly must match ReleaseFamily fields."""
    from pathlib import Path

    from haplotype_reconstruction.contracts.assembly import _RELEASE_FAMILY_NAMES

    # Exact non-ReleaseFamily diagnostics/export dicts (pinned with exact extra key tuples so any new key fails).
    non_family_allowlist = {
        (
            "haplotype_reconstruction/science/assembly/count_rule/shadow_family.py",
            "shadow_family_decision",
            ("combinations", "complete", "incumbent_shadow", "nearest_choices", "resolved_by_total", "sequence_loso_margins", "sequence_margins", "unresolved", "verdicts"),
        ),
        (
            "haplotype_reconstruction/science/assembly/join/count_step.py",
            "_scored_birth",
            ("unresolved",),
        ),
        (
            "haplotype_reconstruction/science/assembly/join/search.py",
            "prefer_panels",
            ("alternatives", "kind", "stage"),
        ),
        (
            "haplotype_reconstruction/science/assembly/join/search.py",
            "_continue_terminal_family",
            ("observed_panels", "panel", "stage"),
        ),
        (
            "haplotype_reconstruction/science/assembly/join/search.py",
            "_continue_terminal_family",
            ("continued", "cycle_excluded", "observed_panels", "replay_choices", "stage"),
        ),
        (
            "haplotype_reconstruction/science/assembly/refinement/count.py",
            "_count_pass_point.batch_deletion_round",
            ("batch_decision", "batch_shadow_count_unverified", "batch_shadow_unresolved", "guard_decision", "guard_fit", "guard_founders", "overshoot_guarded", "unresolved"),
        ),
        (
            "haplotype_reconstruction/science/assembly/refinement/count.py",
            "_count_pass_point.batch_deletion_round",
            ("batch_shadow_count_unverified", "batch_shadow_unresolved", "unresolved"),
        ),
        (
            "haplotype_reconstruction/science/assembly/refinement/count.py",
            "count_pass",
            ("evaluated_source_choices", "evaluated_terminal_histories", "final_status", "histories", "kind", "nominal_source_panel", "resolved", "retained_terminal_count", "retained_terminal_panels", "round", "source_choice_Ks", "source_choice_count", "source_choices_complete", "source_panels", "unfinished_history", "within_K_F_margins"),
        ),
        (
            "haplotype_reconstruction/science/assembly/release.py",
            "_continuation_record",
            ("block_start", "block_stop", "disagreement_basis", "evaluated_source_founder_counts", "evaluated_source_panels", "local_disagreement_intervals", "source_status", "uncertainty_interval"),
        ),
        (
            "haplotype_reconstruction/science/assembly/release.py",
            "_continuation_record",
            ("source_start", "source_stop"),
        ),
        (
            "haplotype_reconstruction/science/assembly/release.py",
            "release_founders",
            ("block_start", "block_stop", "source_start", "source_stop", "uncertainty_interval"),
        ),
        (
            "haplotype_reconstruction/science/assembly/release.py",
            "release_founders",
            ("alternative_count", "source_start", "source_stop"),
        ),
        (
            "haplotype_reconstruction/science/assembly/release.py",
            "release_founders",
            ("ambiguity", "ambiguity_indices", "block_start", "block_stop", "continuation_unverified", "continuation_unverified_indices", "count_unverified_indices", "r5_withheld_rows", "segment_index", "source_component", "source_founder_rows", "withheld_ambiguous_alleles"),
        ),
    }

    repo = Path(__file__).resolve().parents[2]
    found: set[tuple[str, str, tuple[str, ...]]] = set()
    for sub in ("haplotype_reconstruction/science/assembly", "haplotype_reconstruction/stages/assembly"):
        for path in sorted((repo / sub).rglob("*.py")):
            rel = path.relative_to(repo).as_posix()
            found.update(_scan_release_family_keys(rel, path.read_text(encoding="utf-8"), _RELEASE_FAMILY_NAMES))

    unexpected = sorted(found - non_family_allowlist)
    assert not unexpected, f"Undeclared ReleaseFamily producer keys found: {unexpected}"
    stale = sorted(non_family_allowlist - found)
    assert not stale, f"Stale entries in non_family_allowlist: {stale}"

    # Falsifying self-checks: deliberately injected bogus keys must be flagged by the scanner.
    samples = [
        ("def f():\n    return dict(status='count_unverified', count_unverified=True, bogus_field=1)\n", "bogus_field"),
        ("def f(family):\n    family['bogus_key'] = 1\n", "bogus_key"),
        ("def f(family):\n    family.update(bogus_upd=1)\n", "bogus_upd"),
        ("def f(self):\n    self.record_count_family(dict(bogus_rcf=1))\n", "bogus_rcf"),
        ("def f(self):\n    rec = self.release_families[-1]\n    rec['bogus_alias'] = 1\n", "bogus_alias"),
        ("def f(self):\n    self.release_families.append({'bogus_app': 1})\n", "bogus_app"),
        ("def _scored_birth():\n    return dict(count_unverified=False, unresolved=False, bogus_extra=1)\n", "bogus_extra"),
    ]
    for code, expected_key in samples:
        rel = "haplotype_reconstruction/science/assembly/join/count_step.py" if "_scored_birth" in code else "synthetic.py"
        hits = set(_scan_release_family_keys(rel, code, _RELEASE_FAMILY_NAMES)) - non_family_allowlist
        assert any(expected_key in extra for _, _, extra in hits), f"Scanner missed {expected_key} in {code!r}"


