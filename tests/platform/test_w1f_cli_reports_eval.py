"""Unit tests for Wave 1F: reports, export, CLI, settings, interface, and evaluation fixes."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cyvcf2 import VCF

from haplotype_reconstruction.contracts.pedigree import ParentEdges, PedigreeCalls, SecondParentSet
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.core.release import writer_release
from haplotype_reconstruction.evaluation.evaluate import evaluate_chromosome, pedigree_counts
from haplotype_reconstruction.evaluation.founders import evaluate_founders
from haplotype_reconstruction.evaluation.identity import copy_counts, identity_counts, identity_set_counts
from haplotype_reconstruction.evaluation.parameters import IDENTITY_WINDOW_MARKERS
from haplotype_reconstruction.evaluation.tasks import ChromosomeInput
from haplotype_reconstruction.interface import cli, observations, report_resume, run
from haplotype_reconstruction.interface.settings import schema
from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.interface.status import format_status
from haplotype_reconstruction.outputs.export import formatting, samples as export_samples
from haplotype_reconstruction.outputs.export.records import SiteTable
from haplotype_reconstruction.outputs.reports import pedigree as pedigree_report
from haplotype_reconstruction.outputs.reports import quality as quality_report
from haplotype_reconstruction.outputs.reports import tables as report_tables
from haplotype_reconstruction.results.panels import StagePanel
from haplotype_reconstruction.simulation.pedigree import PedigreeTable
from haplotype_reconstruction.simulation.structure import DELETION, StructureTruth
from haplotype_reconstruction.store import identity as store_identity
from tests.methods.evaluation._builders import make_contig_truth, make_painting
from tests.methods.export._builders import read_vcf_text
from tests.methods.pedigree_pd._builders import published_budget


def _strict_json_loads(text: str):
    def _reject(token: str):
        raise ValueError(f"Non-RFC 8259 JSON token: {token}")

    return json.loads(text, parse_constant=_reject)


# ----------------------------------------------------------------------------------------------------------------------
# B-084: pedigree empty legacy tables, ContaminationTier/Regime order, RFC 8259 strict JSON


def test_b084_budget_pedigree_empty_legacy_tables_column_order_and_strict_json(tmp_path):
    product = published_budget(second=(2, 0))
    tiers = {name: ("corrected" if i == 0 else "clean") for i, name in enumerate(product.sample_ids)}
    written = pedigree_report.write_pedigree(
        tmp_path, product, input_ids=tuple(reversed(product.sample_ids)), contamination=tiers
    )
    by_name = {path.name: path for path in written}

    # Permanently empty pre-budget legacy tables are no longer emitted (A32-17 / A38-D03).
    for retired in (
        "diagnostics.csv",
        "call_explanations.csv",
        "alternative_explanations.csv",
        "exclusion_evidence.csv",
        "exclusion_diagnostics.csv",
        "evidence_summary.csv",
        "block_summary.csv",
        "relative_contrasts.csv",
        "sibling_guard.csv",
    ):
        assert retired not in by_name
        assert not (tmp_path / "pedigree" / retired).exists()

    # Relationship tables place contamination_tier BEFORE regime.
    for rel_name in ("relationships.csv", "partial_relationships.csv", "complete_relationships.csv"):
        with by_name[rel_name].open(newline="") as handle:
            header = next(csv.reader(handle))
        assert header[-2:] == ["contamination_tier", "regime"], (rel_name, header[-3:])

    # pedigree/summary.json is strictly valid RFC 8259 JSON (no bare NaN/Infinity tokens).
    raw = by_name["summary.json"].read_text()
    parsed = _strict_json_loads(raw)
    assert json.dumps(parsed, allow_nan=False)
    assert parsed["regime"] == "budget"
    for retired_key in (
        "painted_junctions_per_morgan",
        "map_scale",
        "material",
        "birth_order",
        "exclusion",
        "sibling_guard",
        "label_allowances",
    ):
        assert retired_key not in parsed


def test_b084_tables_write_json_and_record_mapping_sanitize_non_finite_floats(tmp_path):
    @dataclass
    class _Summary:
        schema: int
        ok: float
        nan_py: float
        inf_py: float
        neg_inf_np: np.float64
        arr: np.ndarray

    mapped = report_tables.record_mapping(
        _Summary(1, 2.5, float("nan"), float("inf"), np.float64(-np.inf), np.array([1.0, np.nan, np.inf]))
    )
    assert "schema" not in mapped
    assert mapped == {"ok": 2.5, "nan_py": None, "inf_py": None, "neg_inf_np": None, "arr": [1.0, None, None]}

    target = tmp_path / "strict.json"
    report_tables.write_json(
        target,
        {"a": float("nan"), "b": float("inf"), "c": float("-inf"), "d": [np.float32(np.nan), 3.0], "ok": True},
    )
    parsed = _strict_json_loads(target.read_text())
    assert parsed == {"a": None, "b": None, "c": None, "d": [None, 3.0], "ok": True}


# ----------------------------------------------------------------------------------------------------------------------
# B-111: write_contig_tables raw byte fast path and csv.field_size_limit avoidance


def test_b111_write_contig_tables_fast_path_streams_matching_headers_without_mutating_csv_limit(tmp_path, monkeypatch):
    def _forbid_limit(*args, **kwargs):
        raise AssertionError("fast path must not touch csv.field_size_limit")

    monkeypatch.setattr(csv, "field_size_limit", _forbid_limit)

    part1 = tmp_path / ".q-1"
    part2 = tmp_path / ".q-2"
    part3 = tmp_path / ".q-3"
    for d in (part1, part2, part3):
        d.mkdir()
    p1 = part1 / "tbl.csv"
    p2 = part2 / "tbl.csv"
    p3 = part3 / "tbl.csv"
    # Include quoted JSON with newline, empty-body middle part, and missing final newline.
    p1.write_text('contig,sample,meta\nc1,s0,"{""a"": 1}"\nc1,s1,"line1\nline2"')
    p2.write_text("contig,sample,meta\n")
    p3.write_text('contig,sample,meta\nc3,s2,"{""b"": 2}"\n')

    written = report_tables.write_contig_tables(
        tmp_path,
        "fam",
        [("c1", {"tbl": p1}), ("c2", {"tbl": p2}), ("c3", {"tbl": p3})],
    )
    assert written == [tmp_path / "fam" / "tbl.csv"]
    with written[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {"contig": "c1", "sample": "s0", "meta": '{"a": 1}'},
        {"contig": "c1", "sample": "s1", "meta": "line1\nline2"},
        {"contig": "c3", "sample": "s2", "meta": '{"b": 2}'},
    ]
    assert not part1.exists() and not part2.exists() and not part3.exists()


def test_b111_write_contig_tables_heterogeneous_headers_fallback_only_raises_limit_when_needed(tmp_path, monkeypatch):
    calls: list[tuple] = []
    real_limit = csv.field_size_limit

    def _spy_limit(*args):
        calls.append(args)
        return real_limit(*args)

    monkeypatch.setattr(csv, "field_size_limit", _spy_limit)

    # Small heterogeneous files: queries current limit once, never mutates it.
    d1, d2 = tmp_path / ".h-1", tmp_path / ".h-2"
    d1.mkdir()
    d2.mkdir()
    f1, f2 = d1 / "search.csv", d2 / "search.csv"
    f1.write_text("contig,a\nc1,1\n")
    f2.write_text("contig,b\nc2,2\n")
    written = report_tables.write_contig_tables(tmp_path, "p", [("c1", {"search": f1}), ("c2", {"search": f2})])
    with written[0].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [{"contig": "c1", "a": "1", "b": ""}, {"contig": "c2", "a": "", "b": "2"}]
    assert calls == [()], f"unexpected csv.field_size_limit mutations: {calls}"

    # Oversized heterogeneous file: raises limit and restores it afterward.
    before = real_limit()
    calls.clear()
    d3, d4 = tmp_path / ".h-3", tmp_path / ".h-4"
    d3.mkdir()
    d4.mkdir()
    big = "x" * (before + 100)
    f3, f4 = d3 / "big.csv", d4 / "big.csv"
    f3.write_text(f"contig,a\nc1,{big}\n")
    f4.write_text("contig,b\nc2,ok\n")
    written_big = report_tables.write_contig_tables(tmp_path, "p2", [("c1", {"big": f3}), ("c2", {"big": f4})])
    assert real_limit() == before
    assert len(calls) == 3 and calls[1] == (sys.maxsize,) and calls[2] == (before,)
    assert written_big[0].stat().st_size > before


# ----------------------------------------------------------------------------------------------------------------------
# B-107: quality.py keeps literal "NA" sample names and guards all-NA foreign_fraction


def test_b107_quality_preserves_literal_na_sample_name_and_guards_all_na_fraction(tmp_path):
    part1 = tmp_path / ".q-1"
    part2 = tmp_path / ".q-2"
    part1.mkdir()
    part2.mkdir()
    p1 = part1 / "samples.csv"
    p2 = part2 / "samples.csv"
    p1.write_text(
        "contig,sample,foreign_fraction,foreign_fraction_at_ceiling,flagged\n"
        "chr1,NA,0.1234,1,1\n"
        "chr1,AllNA,NA,NA,1\n"
        "chr1,Mixed,NA,NA,1\n"
        "chr1,Clean,0.0010,0,0\n"
    )
    p2.write_text(
        "contig,sample,foreign_fraction,foreign_fraction_at_ceiling,flagged\n"
        "chr2,NA,0.0500,0,0\n"
        "chr2,AllNA,NA,NA,1\n"
        "chr2,Mixed,0.2500,1,1\n"
        "chr2,Clean,0.0010,0,0\n"
    )
    paths = quality_report.write_quality(tmp_path, [("chr1", {"samples": p1}), ("chr2", {"samples": p2})])
    flagged_path = next(p for p in paths if p.name == "flagged_libraries.csv")
    with flagged_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_sample = {row["sample"]: row for row in rows}
    assert set(by_sample) == {"NA", "AllNA", "Mixed"}
    assert by_sample["NA"] == {
        "sample": "NA",
        "contigs_flagged": "1",
        "contigs_assessed": "2",
        "max_foreign_fraction": "0.1234",
        "at_ceiling": "1",
    }
    assert by_sample["AllNA"] == {
        "sample": "AllNA",
        "contigs_flagged": "2",
        "contigs_assessed": "2",
        "max_foreign_fraction": "NA",
        "at_ceiling": "NA",
    }
    assert by_sample["Mixed"] == {
        "sample": "Mixed",
        "contigs_flagged": "2",
        "contigs_assessed": "2",
        "max_foreign_fraction": "0.2500",
        "at_ceiling": "1",
    }


# ----------------------------------------------------------------------------------------------------------------------
# B-295: missing genotype calls emit ./.:. (no .|.:<PS>)


def test_b295_missing_sample_genotype_emits_unphased_dot_without_phase_set(tmp_path):
    positions = np.array([10, 20, 30, 40], dtype=np.int64)
    kept = np.array([True, True, True, True])
    sites = SiteTable(
        "chr1", positions, kept, np.zeros(4, dtype=np.uint8),
        np.full(4, "A"), np.full(4, "C"), np.full(4, -1, dtype=np.int8), full_length=True,
    )
    # Sample 0: site 0 hom, site 1 wholly missing inside component 0, site 2 het, site 3 partial call.
    # Sample 1: all sites wholly missing inside component 0 (must not form an empty phase set .|.:10).
    calls = np.array(
        [
            [[0, 0], [-1, -1], [0, 1], [1, -1]],
            [[-1, -1], [-1, -1], [-1, -1], [-1, -1]],
        ],
        dtype=np.int8,
    )
    path = tmp_path / "samples.vcf.gz"
    export_samples.write_sample_phase(
        path, sites, positions, calls, np.zeros(4, dtype=np.int64), ("s0", "s1"),
        synthetic=True, file_format="vcf",
    )
    _, lines = read_vcf_text(path)
    cells = [line.split("\t")[9:] for line in lines]
    assert cells == [
        ["0|0:10", "./.:."],
        ["./.:.", "./.:."],
        ["0|1:10", "./.:."],
        ["1|.:10", "./.:."],
    ]
    assert all(".|." not in line for line in lines)

    # Round-trip through cyvcf2: wholly missing cells are unphased with missing PS.
    reader = VCF(str(path))
    try:
        rows = list(reader)
        assert rows[1].genotypes == [[-1, -1, False], [-1, -1, False]]
        assert all(row.genotypes[1] == [-1, -1, False] for row in rows)
        assert rows[3].genotypes[0] == [1, -1, True]
    finally:
        reader.close()

    # Direct kernel guard: code=0 with positive phase_set still formats as ./.:.
    prefix = np.frombuffer(b"chr1\t10\t.\tA\tC\t.\tPASS\t.\tGT:PS\t", dtype=np.uint8)
    prefix_ends = np.array([len(prefix)], dtype=np.int64)
    out = np.empty(formatting.sample_line_bytes(len(prefix), 1, 1), dtype=np.uint8)
    line_ends = np.empty(1, dtype=np.int64)
    written = formatting.sample_lines(
        prefix, prefix_ends, np.array([True]), np.array([[0]], dtype=np.int64),
        np.array([[10]], dtype=np.int64), out, line_ends,
    )
    assert bytes(out[:written]).decode().endswith("\t./.:.\n")


# ----------------------------------------------------------------------------------------------------------------------
# B-106 & B-256: observations deferred imports, --cores reconciliation, stripped [execution] in inference.toml


def test_b256_inference_configuration_strips_execution_machine_limits(tmp_path):
    s_small = load_settings(
        options={
            "input": {"kind": "simulation", "contigs": ["c1"]},
            "simulation": {"source": {"kind": "file", "file": str(tmp_path)}},
            "execution": {"cores": 1, "memory_limit": "2G", "contig_lanes": 1, "serial": True, "max_contigs": 2,
                          "profile": True, "progress_minutes": 1.0, "scratch": str(tmp_path / "sc1")},
        },
        cwd=tmp_path,
    )
    s_large = load_settings(
        options={
            "input": {"kind": "simulation", "contigs": ["c1"]},
            "simulation": {"source": {"kind": "file", "file": str(tmp_path)}},
            "execution": {"cores": 32, "memory_limit": "256G", "contig_lanes": 4, "scratch": str(tmp_path / "sc2")},
        },
        cwd=tmp_path,
    )
    dest = tmp_path / "pkg"
    text_small, _ = observations.inference_configuration(s_small, dest)
    text_large, _ = observations.inference_configuration(s_large, dest)
    assert text_small == text_large
    parsed = tomllib.loads(text_small)
    assert parsed["execution"] == schema.to_dict(schema.ExecutionSection())
    assert parsed["execution"]["cores"] == "auto"
    assert parsed["execution"]["memory_limit"] == "auto"
    assert parsed["execution"]["scratch"] == ""


def test_b106_observations_command_reconciles_cores_and_override_without_premature_configure(tmp_path, monkeypatch):
    cfg = tmp_path / "sim.toml"
    cfg.write_text(
        'version = 4\n'
        '[input]\nkind = "simulation"\ncontigs = ["c1"]\n'
        '[simulation.source]\nkind = "file"\nfile = "."\n'
    )
    seen = []
    monkeypatch.setattr(observations, "write_observations", lambda settings, output: seen.append((settings, output)) or output)
    from haplotype_reconstruction.engine import runtime

    def _forbid_early_configure(*args, **kwargs):
        raise AssertionError("observations_command must not call configure_worker before load_settings")

    monkeypatch.setattr(runtime, "configure_worker", _forbid_early_configure)
    args = cli.build_parser().parse_args(
        ["observations", str(cfg), "--output", str(tmp_path / "out"), "--cores", "1", "--set", "execution.cores=2"]
    )
    assert run.observations_command(args) == 0
    ((settings, _),) = seen
    assert settings.execution.cores == 2


def test_b106_write_observations_and_evaluate_with_truth_defer_numba_until_runtime_configured(tmp_path):
    # Verify in a fresh interpreter that write_observations calls start_run BEFORE importing numba,
    # and evaluate_with_truth calls configure_worker BEFORE importing numpy/numba.
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "import haplotype_reconstruction.engine.runtime as rt\n"
        "from haplotype_reconstruction.interface import observations\n"
        "from haplotype_reconstruction.interface.settings.load import load_settings\n"
        "seen = []\n"
        "def fake_start_run(cores, **kw):\n"
        "    seen.append(('start_run', cores, 'numpy' in sys.modules, 'numba' in sys.modules))\n"
        "    raise RuntimeError('stop-after-start-run')\n"
        "rt.start_run = fake_start_run\n"
        f"cfg = load_settings(options={{'input': {{'kind': 'simulation', 'contigs': ['c1']}}, "
        f"'simulation': {{'source': {{'kind': 'file', 'file': {str(tmp_path)!r}}}}}, "
        f"'execution': {{'cores': 1}}}}, cwd={str(tmp_path)!r})\n"
        "try:\n"
        f"    observations.write_observations(cfg, Path({str(tmp_path / 'out')!r}))\n"
        "except RuntimeError as exc:\n"
        "    assert str(exc) == 'stop-after-start-run'\n"
        "assert seen == [('start_run', 1, False, False)], seen\n"
        "seen.clear()\n"
        "def fake_configure(cores):\n"
        "    seen.append(('configure_worker', cores, 'numpy' in sys.modules, 'numba' in sys.modules))\n"
        "    raise RuntimeError('stop-after-configure')\n"
        "rt.configure_worker = fake_configure\n"
        "try:\n"
        f"    observations.evaluate_with_truth(Path({str(tmp_path / 'r')!r}), Path({str(tmp_path / 't')!r}), cores=1)\n"
        "except RuntimeError as exc:\n"
        "    assert str(exc) == 'stop-after-configure'\n"
        "assert seen == [('configure_worker', 1, False, False)], seen\n"
    )
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ----------------------------------------------------------------------------------------------------------------------
# B-115a: evaluate_command calls fix_installed_sources() BEFORE plan_evaluation()


def test_b115a_evaluate_command_fixes_installed_sources_before_plan_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", False)
    order: list[tuple[str, bool]] = []

    monkeypatch.setattr(run, "_load_recorded_settings", lambda directory, cores: SimpleNamespace())

    def fake_recorded_run(settings, directory):
        order.append(("recorded_run", store_identity._SOURCES_FIXED))
        prepared = SimpleNamespace(paths=SimpleNamespace(output=tmp_path, checkpoints=tmp_path / "ck"), cores=1)
        return prepared, None

    monkeypatch.setattr(run, "_recorded_run", fake_recorded_run)
    import haplotype_reconstruction.evaluation.evaluate as ev_mod
    import haplotype_reconstruction.results.reader as reader_mod

    monkeypatch.setattr(reader_mod, "Results", lambda output, checkpoints=None: SimpleNamespace())

    def fake_plan(reader, **kw):
        order.append(("plan_evaluation", store_identity._SOURCES_FIXED))
        raise RuntimeError("stop-at-plan")

    monkeypatch.setattr(ev_mod, "plan_evaluation", fake_plan)
    args = cli.build_parser().parse_args(["evaluate", str(tmp_path), "--cores", "1"])
    with pytest.raises(RuntimeError, match="stop-at-plan"):
        run.evaluate_command(args)
    assert order == [("recorded_run", True), ("plan_evaluation", True)]


# ----------------------------------------------------------------------------------------------------------------------
# B-250: only inherit exclude_contigs when config.parent.resolve() == output.resolve()


def test_b250_exclude_contigs_inherited_only_for_same_output_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", store_identity._SOURCES_FIXED)
    monkeypatch.chdir(tmp_path)
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    cfg = run_a / "config.toml"
    cfg.write_text(
        f'version = 4\n[input]\nvcf = "reads.vcf.gz"\ncontigs = ["chr1", "chr2"]\n[run]\noutput = "{run_a}"\n'
    )
    (run_a / "analysis_selection.json").write_text(json.dumps({"excluded_contigs": ["chr2"]}))
    seen = []
    monkeypatch.setattr(run, "execute", lambda settings, **kw: seen.append((settings.run.output, settings.run.exclude_contigs)))

    # Same directory: inherits active exclusion.
    assert cli.main(["run", str(cfg)]) == 0
    # Different --output directory: MUST NOT inherit run_a's analysis_selection.json!
    assert cli.main(["run", str(cfg), "--output", str(run_b)]) == 0
    assert seen == [(run_a.resolve(), ("chr2",)), (run_b.resolve(), ())]


# ----------------------------------------------------------------------------------------------------------------------
# B-251: format_status renders records_reused


def test_b251_format_status_renders_records_reused():
    base = dict(
        output="/tmp/out", records=[], checkpoints="/tmp/out/checkpoints", run={"complete": []},
        contigs={}, markers=[], errors=[], exit_code=0,
    )
    # Never used: omitted.
    text_none = format_status({**base, "records_reused": {"stages": [], "uses": 0, "last": []}})
    assert "records reused" not in text_none

    # Active reuse: lists stages, count, last timestamp/command.
    text_active = format_status(
        {
            **base,
            "records_reused": {
                "stages": ["evidence", "relatedness"],
                "uses": 1,
                "last": [{"time": "2026-12-13T12:00:00+00:00", "command": "run"}],
            },
        }
    )
    assert "records reused: evidence, relatedness (1 use, last 2026-12-13T12:00:00+00:00 run)" in text_active

    # Cleared after prior uses: still visible in human-readable status.
    text_cleared = format_status(
        {
            **base,
            "records_reused": {
                "stages": [],
                "uses": 2,
                "last": [{"time": "2026-12-13T12:05:00+00:00", "command": "run"}],
            },
        }
    )
    assert "records reused: none (2 uses, last 2026-12-13T12:05:00+00:00 run)" in text_cleared


# ----------------------------------------------------------------------------------------------------------------------
# B-252: _command_record creates logs directory


def test_b252_command_record_creates_missing_logs_directory(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from haplotype_reconstruction.engine import runtime
    from haplotype_reconstruction.results.paths import RunPaths

    monkeypatch.setattr(runtime, "kernel_run", lambda **kw: nullcontext())
    settings = load_settings(
        options={"input": {"vcf": str(tmp_path / "x.vcf.gz"), "contigs": ["c1"]}, "run": {"output": str(tmp_path)}},
        cwd=tmp_path,
    )
    paths = RunPaths(tmp_path, tmp_path / "checkpoints", tmp_path / "nested" / "logs")
    assert not paths.logs.exists()
    prepared = SimpleNamespace(settings=settings, paths=paths, manifest=None)
    with run._command_record(prepared, "evaluate") as recorder:
        assert paths.logs.is_dir()
        assert recorder is not None
    assert list(paths.logs.glob("evaluate_*.log"))


# ----------------------------------------------------------------------------------------------------------------------
# B-253 & B-296: load.py preset="", ISO-date strings, stale contigs message


def test_b253_and_b296_settings_load_preset_clearing_iso_dates_and_contigs_message(tmp_path):
    cfg = tmp_path / "tromau_base.toml"
    cfg.write_text('version = 4\npreset = "tromau"\n[input]\nvcf = "x.vcf.gz"\n')
    assert len(load_settings(cfg, cwd=tmp_path).input.contigs) == 22

    # --set preset="" clears TOML preset; without contigs it raises updated message (not "no preset lists them").
    with pytest.raises(SettingsError, match=r"contigs is required \(unless the preset lists them\)"):
        load_settings(cfg, overrides=['preset=""'], cwd=tmp_path)

    cleared = load_settings(cfg, overrides=['preset=""', 'input.contigs=["c1"]'], cwd=tmp_path)
    assert cleared.preset == "" and cleared.input.contigs == ("c1",)

    # Explicit preset="" argument also clears TOML preset.
    cleared_arg = load_settings(cfg, preset="", overrides=['input.contigs=["c1"]'], cwd=tmp_path)
    assert cleared_arg.preset == "" and cleared_arg.input.contigs == ("c1",)

    # Unquoted ISO date / datetime / time strings stay str/Path, never parsed as datetime objects.
    dated = load_settings(
        cfg,
        overrides=[
            "run.output=2026-12-13",
            "execution.scratch=2026-12-13T10:30:00",
            "run.checkpoints=12:30:00",
        ],
        cwd=tmp_path,
    )
    assert dated.run.output == (tmp_path / "2026-12-13").resolve()
    assert dated.execution.scratch == (tmp_path / "2026-12-13T10:30:00").resolve()
    assert dated.run.checkpoints == (tmp_path / "12:30:00").resolve()


# ----------------------------------------------------------------------------------------------------------------------
# B-254: completed non-run commands return stopped_after=None


def test_b254_completed_non_run_command_reports_stopped_after_none(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from haplotype_reconstruction.contracts.contigs import AnalysisContigs
    from haplotype_reconstruction.engine import graph as eng_graph
    from haplotype_reconstruction.engine import records as eng_records
    from haplotype_reconstruction.engine import runtime
    from haplotype_reconstruction.results.paths import RunPaths
    from haplotype_reconstruction.stages import graph as stage_graph

    settings = load_settings(
        options={
            "input": {"vcf": str(tmp_path / "x.vcf.gz"), "contigs": ["c1"]},
            "run": {"output": str(tmp_path), "stop_after": "painting"},
            "execution": {"cores": 1, "max_contigs": 1},
        },
        cwd=tmp_path,
    )
    analysis = AnalysisContigs(("c1",), ())
    prepared = run.PreparedRun(
        settings=settings,
        paths=RunPaths(tmp_path, tmp_path / "checkpoints", tmp_path / "logs"),
        cores=1,
        source=None,
        parameters=SimpleNamespace(),
        genetic_maps=SimpleNamespace(),
        manifest={"ties": {"reverse": False, "keep": []}},
        analysis=analysis,
        read_only=True,
    )
    resolved = SimpleNamespace(
        analysis=analysis,
        parameters=SimpleNamespace(relatedness=SimpleNamespace(infers_rate=False)),
        contigs=("c1",),
        sample_ids=("s0",),
    )
    monkeypatch.setattr(run, "check_run", lambda *a, **kw: prepared)
    monkeypatch.setattr(run, "_resume_configuration", lambda *a, **kw: resolved)
    monkeypatch.setattr(run, "_output_actions", lambda *a, **kw: {})
    monkeypatch.setattr(run, "_analysis_reader", lambda *a, **kw: SimpleNamespace(stage_present=lambda *_: False, stage_request=lambda *_: None))
    monkeypatch.setattr(run, "_prerequisites", lambda *a, **kw: {})
    monkeypatch.setattr(run, "_phase_costs", lambda *a, **kw: {"c1": 1.0})
    monkeypatch.setattr(run, "_start_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(run, "_analysis_selection", lambda *a, **kw: None)
    monkeypatch.setattr(run, "_output_selection", lambda *a, **kw: None)
    monkeypatch.setattr(run, "_complete_workflow", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "kernel_run", lambda **kw: nullcontext())
    monkeypatch.setattr(eng_records, "run_log", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        eng_records,
        "record_run",
        lambda *a, **kw: nullcontext(SimpleNamespace(task_finished=lambda *_: None, clean_stop=lambda: None)),
    )
    monkeypatch.setattr(eng_graph, "run_graph", lambda *a, **kw: {})
    monkeypatch.setattr(stage_graph, "execution_options", lambda *a, **kw: {})
    monkeypatch.setattr(stage_graph, "task_preloads", lambda *a, **kw: ())

    result = run.execute(settings, command="report", in_process=True)
    assert result.state == "complete"
    assert result.stopped_after is None


# ----------------------------------------------------------------------------------------------------------------------
# B-255: --order-breakpoints rejects "" and applies expanduser()


def test_b255_recombination_order_breakpoints_rejects_empty_and_expands_user(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", store_identity._SOURCES_FIXED)
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "prev"
    source.mkdir()
    (source / "config.toml").write_text(
        'version = 4\n[input]\nvcf = "reads.vcf.gz"\ncontigs = ["chr1"]\n[run]\noutput = "prev"\n'
    )
    fake_home = tmp_path / "fakehome"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    for blank in ("", "   "):
        assert cli.main(["recombination", str(source), "--order-breakpoints", blank]) == 2
        assert "non-empty path" in capsys.readouterr().err

    seen = []
    monkeypatch.setattr(run, "rerun_recombination", lambda settings, directory: seen.append(settings))
    assert cli.main(["recombination", str(source), "--cores", "1", "--order-breakpoints", "~/bp.tsv"]) == 0
    (settings,) = seen
    assert settings.recombination.order_breakpoints == (fake_home / "bp.tsv").resolve()


# ----------------------------------------------------------------------------------------------------------------------
# B-260: schema.py export.full_length affects_results=False, PaintingSection doc, AssemblySection in __all__


def test_b260_schema_metadata_doc_and_exports():
    assert "AssemblySection" in schema.__all__
    by_key = {(row["section"], row["key"]): row for row in schema.reference_rows()}
    assert by_key[("export", "full_length")]["affects_results"] is False
    export_field = next(f for f in schema.schema_fields(schema.Settings) if f.name == "export")
    assert export_field.metadata["affects_results"] is False
    painting_field = next(f for f in schema.schema_fields(schema.Settings) if f.name == "painting")
    assert painting_field.metadata["doc"] != "Optional painting outputs."
    assert "model" in painting_field.metadata["doc"].lower()


# ----------------------------------------------------------------------------------------------------------------------
# B-296: _task_seconds filters state=="complete" without C-fold rescan & report_resume normalizes symlinks


def test_b296_task_seconds_uses_only_complete_tasks_and_caches_unchanged_records(tmp_path, monkeypatch):
    run._RECORD_FILE_CACHE.clear()
    rec_dir = tmp_path / "run_records"
    rec_dir.mkdir()
    r1 = rec_dir / "001.json"
    r1.write_text(
        json.dumps(
            {
                "schema": "run-record-v5",
                "release": writer_release(),
                "config": {"run": {"exclude_contigs": []}},
                "task_summaries": {},
            }
        )
    )
    entries = [
        {"key": {"stage": "recombination", "unit": "contig", "scope": "c1", "round": ""}, "state": "complete", "wall_seconds": 3.5},
        {"key": {"stage": "recombination", "unit": "contig", "scope": "c1", "round": ""}, "state": "failed", "wall_seconds": 99.0},
        {"key": {"stage": "recombination", "unit": "contig", "scope": "c2", "round": ""}, "state": "deferred", "wall_seconds": 12.0},
        {"key": {"stage": "recombination", "unit": "contig", "scope": "c2", "round": ""}, "state": "expanded", "wall_seconds": 0.1},
        {"key": {"stage": "recombination", "unit": "contig", "scope": "c2", "round": ""}, "state": "complete", "wall_seconds": 4.25},
        {"key": {"stage": "recombination", "unit": "contig", "scope": "c3", "round": ""}, "state": "failed", "wall_seconds": 7.0},
    ]
    r1.with_suffix(".tasks.jsonl").write_text("\n".join(json.dumps(e) for e in entries) + "\n")

    from haplotype_reconstruction.interface import report_tasks

    reads = 0
    real_ingest = report_tasks._ingest_task_log

    def _counting_ingest(tasks_path, start_offset, by_stage):
        nonlocal reads
        reads += 1
        return real_ingest(tasks_path, start_offset, by_stage)

    monkeypatch.setattr(report_tasks, "_ingest_task_log", _counting_ingest)
    reader = SimpleNamespace(root=tmp_path, analysis=SimpleNamespace(excluded=()))

    # Repeated calls across multiple contigs parse the unchanged record file only once.
    first = run._task_seconds(reader, "recombination")
    second = run._task_seconds(reader, "recombination")
    assert first == second == {"c1": 3.5, "c2": 4.25}
    assert reads == 1


def test_b296_report_resume_normalizes_symlinked_output_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(report_resume, "_identity", lambda code, options, inputs: "sig")
    real_out = tmp_path / "real_out"
    (real_out / "pedigree").mkdir(parents=True)
    link_out = tmp_path / "link_out"
    link_out.symlink_to(real_out)

    receipt = link_out / ".report_receipts" / "pedigree.json"

    def write_v1(directory):
        paths = []
        for name in ("old.csv", "keep.csv"):
            p = directory.resolve() / name  # resolved real path while receipt lives under symlink
            p.write_text(name)
            paths.append(p)
        return paths

    def write_v2(directory):
        p = directory.resolve() / "keep.csv"
        p.write_text("v2")
        return [p]

    report_resume._publish(None, receipt, (), {}, (), write_v1, (link_out / "pedigree",), {})
    assert (real_out / "pedigree" / "old.csv").is_file()
    cached = report_resume._check(receipt, (), {}, ())
    assert cached is not None and len(cached) == 2

    # Republish without old.csv: stale file MUST be retired through the symlinked output root.
    report_resume._publish(None, receipt, (), {}, (), write_v2, (link_out / "pedigree",), {})
    assert not (real_out / "pedigree" / "old.csv").exists()
    assert (real_out / "pedigree" / "keep.csv").read_text() == "v2"

    # Path traversal in a tampered receipt is rejected by _check.
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    receipt.write_text(json.dumps({"identity": "sig", "files": ["../outside.txt"]}))
    assert report_resume._check(receipt, (), {}, ()) is None


# ----------------------------------------------------------------------------------------------------------------------
# B-112: founder_absent structural deletions excluded from copy_counts, strata, and continuity


def test_b112_founder_absent_structural_deletions_preserve_represented_equals_single_plus_multi():
    width = IDENTITY_WINDOW_MARKERS
    n_sites = 3 * width
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 100
    # Two distinct founders across 3 full identity windows.
    founders = np.vstack((np.zeros(n_sites, dtype=np.int8), np.ones(n_sites, dtype=np.int8)))
    alleles = np.zeros((2, n_sites, 2), dtype=np.int8)
    alleles[:, :, 1] = 1
    # S0 carries (F0, F1) everywhere, S1 carries (F1, F1) everywhere -> F0 has copy count 1 (single), F1 has 3 (multi).
    painting = make_painting([[(0, n_sites, 0, 1)], [(0, n_sites, 1, 1)]])
    # Founder 0 carries a deletion spanning the entire middle window [positions[width], positions[2*width]).
    del_start = int(positions[width])
    del_end = int(positions[2 * width])
    structure = StructureTruth(
        kind=np.array([DELETION], dtype=np.int8),
        start=np.array([del_start], dtype=np.int64),
        end=np.array([del_end], dtype=np.int64),
        target=np.array([del_end], dtype=np.int64),
        founder_carries=np.array([[True], [False]], dtype=bool),
        sample_carries=np.array([[[True], [False]], [[False], [False]]], dtype=bool),
        switch_offsets=np.zeros(1, dtype=np.int64),
        switch_positions=np.empty(0, dtype=np.float64),
        paralog_offsets=np.array([0, 0], dtype=np.int64),
        paralog_sites=np.empty(0, dtype=np.int64),
    )
    absent = structure.founder_absent(positions)
    counts = copy_counts(painting, positions, 2, absent=absent)
    assert np.all(counts[0, width : 2 * width] == 0)
    assert np.all(counts[0, :width] == 1) and np.all(counts[0, 2 * width :] == 1)
    assert np.all(counts[1] == 3)

    truth = make_contig_truth(("S0", "S1"), positions, alleles, founders, painting=painting, structure=structure)
    panel = StagePanel(positions, founders)
    ev = evaluate_chromosome(ChromosomeInput("c1", truth, {"discovery": (panel,)}), ("S0", "S1"), ("discovery",))
    row = ev.founders[0]

    # Exact conservation with structural deletion!
    assert row["absent_truth_alleles"] == width
    assert row["represented_truth_alleles"] == 2 * n_sites - width
    assert row["absent_copy_truth_alleles"] == row["absent_truth_alleles"]
    assert row["single_copy_truth_alleles"] + row["multi_copy_truth_alleles"] == row["represented_truth_alleles"]
    assert row["single_copy_truth_alleles"] == 2 * width
    assert row["multi_copy_truth_alleles"] == 3 * width

    # Continuity eligibility excludes F0's deleted middle window (so F0 has 1 gap-2 pair (0, 2), not 2 adjacent pairs).
    id_stats = identity_counts([(positions, founders)], dict(haplotypes=founders, positions=positions), counts)
    set_stats = identity_set_counts([(positions, founders)], dict(haplotypes=founders, positions=positions), counts)
    assert id_stats["coverage_pairs_single"] == 1
    assert id_stats["coverage_pairs_multi"] == 2
    assert set_stats["coverage_pairs"] == 3


# ----------------------------------------------------------------------------------------------------------------------
# B-219: pedigree_counts() enforces all 5 invariants and has updated docstring


def test_b219_pedigree_counts_enforces_all_five_invariants():
    assert "load_calls" not in (pedigree_counts.__doc__ or "")
    product = published_budget(second=(0, 2))
    ids = product.sample_ids  # ("a", "b", "x", "y", "z"), group on sample=4 ("z"), anchor=1 ("b"), candidates=(0, 2)
    truth = PedigreeTable(ids, (1, 1, 2, 2, 2), ("out", "out", "a", "a", "a"), ("out", "out", "b", "out", "b"))
    group = product.second_parent_sets[0]

    # Baseline passes.
    scores = pedigree_counts(ids, product.calls, truth, ids, edges=product.edges, second_parent_sets=(group,))
    assert scores["second_set_answers"] == 1

    # 1a. Out-of-range group.sample (negative and >= N).
    for bad_sample in (-1, len(ids)):
        with pytest.raises(InputError, match="out of range"):
            pedigree_counts(
                ids, product.calls, truth, ids, edges=product.edges,
                second_parent_sets=(replace(group, sample=bad_sample),),
            )

    # 1b. Duplicate group.sample.
    with pytest.raises(InputError, match="duplicate"):
        pedigree_counts(ids, product.calls, truth, ids, edges=product.edges, second_parent_sets=(group, group))

    # 2. Overlap between second_parent_sets and calls.state >= 0.
    bad_state = product.calls.state.copy()
    bad_state[group.sample] = 2
    with pytest.raises(InputError, match="both a resolved exact call and a second-parent set"):
        pedigree_counts(
            ids, replace(product.calls, state=bad_state), truth, ids, edges=product.edges, second_parent_sets=(group,)
        )

    # 3. Set row whose released edges != {anchor} (e.g. wrong anchor parent or missing anchor edge).
    wrong_anchor_edges = replace(product.edges, parents=np.array([1, 0, 0, 0]))  # sample 4 gets anchor 0 instead of 1
    with pytest.raises(InputError, match="equal to its anchor"):
        pedigree_counts(ids, product.calls, truth, ids, edges=wrong_anchor_edges, second_parent_sets=(group,))

    # 4. Set row whose observed parent count bounds != (2, 2).
    bad_min = product.edges.observed_parent_minimum.copy()
    bad_min[group.sample] = 1
    with pytest.raises(InputError, match=r"bounds \(2, 2\)"):
        pedigree_counts(
            ids, product.calls, truth, ids,
            edges=replace(product.edges, observed_parent_minimum=bad_min),
            second_parent_sets=(group,),
        )

    # 5. observed_parent_minimum == 2 with no released edges.
    min_two_no_edges = product.edges.observed_parent_minimum.copy()
    min_two_no_edges[1] = 2  # sample 1 ("b") is unresolved (state -1) and has no released edges
    with pytest.raises(InputError, match="observed_parent_minimum == 2 with no released edges"):
        pedigree_counts(
            ids, product.calls, truth, ids,
            edges=replace(product.edges, observed_parent_minimum=min_two_no_edges),
            second_parent_sets=(group,),
        )


# ----------------------------------------------------------------------------------------------------------------------
# B-298: evaluate_founders handles 0-site contigs cleanly


def test_b298_evaluate_founders_zero_site_contig_returns_empty_summary():
    positions = np.empty(0, dtype=np.int64)
    founder_truth = np.empty((4, 0), dtype=np.int8)
    represented = np.empty((4, 0), dtype=bool)

    summary, comp_rows, match_rows = evaluate_founders([], positions, founder_truth, represented, contig="c0", stage="s")
    assert comp_rows == [] and match_rows == []
    assert summary["contig"] == "c0" and summary["stage"] == "s"
    assert summary["markers"] == 0 and summary["truth_founders"] == 4 and summary["truth_alleles"] == 0
    assert summary["components"] == 0 and summary["called_alleles"] == 0
    assert summary["called_errors_per_million"] is None and summary["one_to_one_errors_per_million"] is None

    # Full evaluate_chromosome also works cleanly on a 0-site contig.
    alleles = np.empty((2, 0, 2), dtype=np.int8)
    painting = make_painting([[], []])
    truth = make_contig_truth(("S0", "S1"), positions, alleles, founder_truth, painting=painting)
    ev = evaluate_chromosome(ChromosomeInput("c0", truth, {"discovery": ()}), ("S0", "S1"), ("discovery",))
    assert ev.chromosome == {"contig": "c0", "sites": 0}
    assert len(ev.founders) == 1 and ev.founders[0]["markers"] == 0 and ev.founders[0]["truth_founders"] == 4
