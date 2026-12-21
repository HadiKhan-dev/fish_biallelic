"""Regression tests for v4.45.0 interface/ and stages/{configure,graph,inputs}/ fixes (A06 & A07)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.contigs import AnalysisContigs
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.core.release import writer_release
from haplotype_reconstruction.engine.graph import RecordKey, TaskKey
from haplotype_reconstruction.interface import api, cli, example, observations, report_resume, report_tasks, reuse, run
from haplotype_reconstruction.interface.settings import schema
from haplotype_reconstruction.interface.settings.load import load_settings, parse_override, validate, write_settings
from haplotype_reconstruction.interface.status import run_status
from haplotype_reconstruction.results.paths import RunPaths
from haplotype_reconstruction.stages import configure
from haplotype_reconstruction.stages import graph as stage_graph
from haplotype_reconstruction.stages.inputs import breakpoints, genetic_map, products, vcf, vcf_alleles
from haplotype_reconstruction.stages.inputs import simulation as sim_inputs
from haplotype_reconstruction.store import identity as store_identity
from haplotype_reconstruction.store.protocol import payload_identity, publish
from haplotype_reconstruction.store.store import CheckpointStore


def _bgzip_tabix(raw: Path) -> Path:
    gz = raw.with_suffix(".vcf.gz")
    with raw.open("rb") as fin, gz.open("wb") as fout:
        subprocess.run(["bgzip", "-c"], stdin=fin, stdout=fout, check=True)
    subprocess.run(["tabix", "-p", "vcf", str(gz)], check=True)
    return gz


def _minimal_vcf_text(
    extra_header: str = "",
    ad_header: str = '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="AD">\n',
    record_line: str = "c1\t100\t.\tA\tC\t.\tPASS\t.\tAD\t5,0\t3,2\t0,4\n",
) -> str:
    return (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=c1,length=1000>\n"
        + extra_header
        + ad_header
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\ts3\n"
        + record_line
    )


def _write_file_templates(
    directory: Path, contigs: tuple[str, ...] = ("c1",), n_sites: int = 20, seed: int = 7
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for contig in contigs:
        positions = np.arange(1, n_sites + 1, dtype=np.int64) * 100
        alleles = rng.integers(0, 2, size=(4, n_sites), dtype=np.int8)
        np.savez(directory / f"{contig}.npz", positions=positions, alleles=alleles)


def _sim_settings_dict(tmp_path: Path, **extra) -> dict:
    base = {
        "input": {"kind": "simulation", "contigs": ["c1"]},
        "simulation": {
            "source": {
                "kind": "coalescent",
                "populations": {"p0": {"size": 100.0}},
            },
            "stocks": {"s0": {"population": "p0", "founders": 2, "size": 2, "generations": 0}},
            "founders": {"s0": 2},
            "genome": {"contigs": ["c1"], "length_bp": 100_000},
            "sites": {"count": 20},
            "cohorts": [4, 4],
            "seed": 42,
        },
    }
    for section, values in extra.items():
        if isinstance(values, dict) and isinstance(base.get(section), dict):
            merged = dict(base[section])
            for k, v in values.items():
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k] = {**merged[k], **v}
                else:
                    merged[k] = v
            base[section] = merged
        else:
            base[section] = values
    return base


# ----------------------------------------------------------------------------------------------------------------------
# A06-01 & A06-14: report_resume single-entry RecordKey normalization & malformed receipt resilience


def test_a06_01_report_resume_normalizes_single_entry_pedigree_receipt(tmp_path):
    ped_key = TaskKey("pedigree", "run", "run")
    hex_id = "a" * 64
    roots = ("haplotype_reconstruction.interface.report_tasks",)
    options = [(TaskKey("report", "run", "run", "pedigree"),), False]

    live_id = report_resume._identity(roots, options, [(ped_key, {RecordKey("run", "pedigree"): hex_id})])
    resumed_id = report_resume._identity(roots, options, [(ped_key, hex_id)])
    assert live_id is not None
    assert live_id == resumed_id

    # Multi-entry dict stays distinct from a single-entry string.
    multi_id = report_resume._identity(
        roots,
        options,
        [(ped_key, {RecordKey("run", "pedigree"): hex_id, RecordKey("run", "other"): "b" * 64})],
    )
    assert multi_id is not None and multi_id != resumed_id

    # End-to-end _publish with live dict receipt -> _check with resumed str receipt hits cache.
    out_dir = tmp_path / "pedigree"
    out_dir.mkdir()
    receipt = tmp_path / ".report_receipts" / "pedigree.json"

    def write_table(directory: Path):
        target = directory / "relationships.csv"
        target.write_text("child,parent\n")
        return [target]

    report_resume._publish(
        None,
        receipt,
        roots,
        options,
        [(ped_key, {RecordKey("run", "pedigree"): hex_id})],
        write_table,
        (out_dir,),
        {},
    )
    cached = report_resume._check(receipt, roots, options, [(ped_key, hex_id)])
    assert cached == ((out_dir / "relationships.csv").resolve(),)


@pytest.mark.parametrize(
    "payload",
    [
        "null",
        "[]",
        '{"identity": "sig"}',
        '{"identity": "sig", "files": null}',
        '{"identity": "sig", "files": [123]}',
        '{"identity": "sig", "files": "not-a-list"}',
    ],
)
def test_a06_14_report_resume_handles_malformed_receipt_json(tmp_path, monkeypatch, payload):
    monkeypatch.setattr(report_resume, "_identity", lambda code, options, inputs: "sig")
    receipt = tmp_path / ".report_receipts" / "pedigree.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(payload)
    assert report_resume._check(receipt, (), {}, ()) is None
    assert report_resume._saved_receipt(receipt)[1] == []


# ----------------------------------------------------------------------------------------------------------------------
# A06-02: rerun_recombination under exclude_contigs preserves shared config.toml and saved execution


def test_a06_02_rerun_recombination_under_exclude_contigs_does_not_corrupt_base_config(tmp_path, monkeypatch):
    from haplotype_reconstruction.engine import graph as eng_graph
    from haplotype_reconstruction.engine import records as eng_records
    from haplotype_reconstruction.engine import runtime
    from haplotype_reconstruction.stages.analysis import location, output_directory

    out = tmp_path / "run_out"
    store = CheckpointStore(out / "checkpoints")
    base_settings = api.load_settings(
        cwd=tmp_path,
        input={"vcf": str(tmp_path / "reads.vcf.gz"), "contigs": ["c1", "c2"]},
        run={"output": str(out), "checkpoints": str(store.root)},
        execution={"cores": 4, "memory_limit": "8G"},
    )
    resolved_base = configure.resolve(base_settings, sample_ids=("a", "b", "c"))
    manifest = resolved_base.manifest()
    manifest["source"] = {
        "kind": "vcf",
        "reference_vcf": str(tmp_path / "reads.vcf.gz"),
        "input_sample_ids": ["a", "b", "c"],
    }
    manifest["ties"] = {"reverse": False, "keep": []}
    from haplotype_reconstruction.core.digest import jsonable
    from haplotype_reconstruction.store.protocol import NumericalPolicy

    manifest["numerical_policy"] = jsonable(NumericalPolicy.current())
    store.bind_run_manifest(manifest)
    write_settings(base_settings, out / "config.toml")
    original_base_toml = (out / "config.toml").read_text()

    bp = tmp_path / "bp.tsv"
    bp.write_text("chrom\tstart\tend\treason\nc1\t10\t20\treversed_segment\n")

    excl_analysis = AnalysisContigs(("c1", "c2"), ("c2",))
    excl_dir = output_directory(out, excl_analysis)
    excl_dir.mkdir(parents=True, exist_ok=True)
    (out / "analysis_selection.json").write_text(
        json.dumps(dict(excl_analysis.document(), output_directory=str(excl_dir)))
    )
    excl_settings = api.load_settings(
        out / "config.toml",
        options={
            "run": {"exclude_contigs": ["c2"]},
            "recombination": {"order_breakpoints": str(bp)},
            "execution": {"cores": 1},
        },
    )
    resolved_excl = configure.resolve(
        excl_settings, sample_ids=("a", "b", "c"), bound_seeds=manifest["realised_seeds"], analysis=excl_analysis
    )
    # Publish configuration/recombination ONLY in the excluded analysis store (as real recombination does).
    excl_store = CheckpointStore(location(store.root, excl_analysis))
    excl_recomb_params = resolved_excl.manifest()["parameters"]["recombination"]
    publish(
        excl_store.contig("c1"),
        "configuration/recombination",
        "a" * 64,
        {"schema": 1, "parameters": excl_recomb_params},
    )

    prepared = run.PreparedRun(
        excl_settings,
        RunPaths(out, out / "checkpoints", out / "logs"),
        1,
        None,
        resolved_excl.parameters,
        configure.genetic_maps(excl_settings),
        manifest,
        excl_analysis,
    )
    monkeypatch.setattr(run, "_recorded_run", lambda s, d, recombination=False: (prepared, resolved_excl))
    monkeypatch.setattr(run, "_check_recombination_bindings", lambda st, res: None)
    monkeypatch.setattr(run, "_output_actions", lambda p, r, **kw: {})
    monkeypatch.setattr(run, "_prerequisites", lambda p, r, c: {k: "a" * 64 for k in c.prerequisites})
    monkeypatch.setattr(
        run, "_model_actions", lambda p, r, c, **kw: {k: eng_graph.Task(k, lambda: "b" * 64) for k in c.nodes}
    )
    monkeypatch.setattr(run, "_start_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(run, "_complete_workflow", lambda *a, **kw: None)
    monkeypatch.setattr(runtime, "kernel_run", lambda **kw: nullcontext())
    monkeypatch.setattr(eng_records, "run_log", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        eng_records,
        "record_run",
        lambda *a, **kw: nullcontext(SimpleNamespace(task_finished=lambda *_: None)),
    )
    monkeypatch.setattr(eng_graph, "run_graph", lambda *a, **kw: {})
    monkeypatch.setattr(reuse, "record", lambda *a, **kw: None)

    run.rerun_recombination(excl_settings, out)

    # Shared OUTPUT/config.toml MUST remain untouched; per-analysis config.toml gets the breakpoints
    # and strips node-local execution flags (v4.51 P2-02).
    assert (out / "config.toml").read_text() == original_base_toml
    scoped_cfg = excl_dir / "config.toml"
    assert scoped_cfg.is_file()
    loaded_scoped = load_settings(scoped_cfg)
    assert loaded_scoped.recombination.order_breakpoints == bp.resolve()
    assert loaded_scoped.execution.cores == "auto"
    assert loaded_scoped.execution.memory_limit == "auto"

    # Both the excluded analysis status AND the base analysis status succeed with exit_code == 0!
    report_excl = run_status(out)
    assert report_excl["exit_code"] == 0 and report_excl["errors"] == []
    (out / "analysis_selection.json").unlink()
    report_base = run_status(out)
    assert report_base["exit_code"] == 0 and report_base["errors"] == []


# ----------------------------------------------------------------------------------------------------------------------
# A06-03: max_contigs > 0 + stop_after="relatedness" rejected in load.py and workflow_cut


def test_a06_03_max_contigs_rejects_non_painting_stop_after(tmp_path):
    base = {"input": {"vcf": str(tmp_path / "x.vcf.gz"), "contigs": ["c1", "c2"]}}
    with pytest.raises(SettingsError, match="max_contigs stops after painting"):
        load_settings(
            options={**base, "execution": {"max_contigs": 1}, "run": {"stop_after": "relatedness"}}, cwd=tmp_path
        )
    with pytest.raises(SettingsError, match="cannot stop after discovery"):
        load_settings(
            options={**base, "execution": {"max_contigs": 1}, "run": {"stop_after": "discovery"}}, cwd=tmp_path
        )
    # Valid combinations still pass.
    ok_paint = load_settings(
        options={**base, "execution": {"max_contigs": 1}, "run": {"stop_after": "painting"}}, cwd=tmp_path
    )
    assert ok_paint.execution.max_contigs == 1 and ok_paint.run.stop_after == "painting"
    ok_serial_rel = load_settings(
        options={**base, "execution": {"serial": True}, "run": {"stop_after": "relatedness"}}, cwd=tmp_path
    )
    assert ok_serial_rel.serial is True and ok_serial_rel.run.stop_after == "relatedness"

    graph = stage_graph.build_graph(("c1", "c2"))
    with pytest.raises(SettingsError, match="max_contigs stops after painting"):
        stage_graph.workflow_cut(graph, "run", max_contigs=1, stop_after="relatedness")


# ----------------------------------------------------------------------------------------------------------------------
# A06-04: _load_recorded_settings resets stale execution limits and configures worker once


def test_a06_04_load_recorded_settings_resets_stale_execution_and_configures_once(tmp_path, monkeypatch):
    from haplotype_reconstruction.engine import runtime

    out = tmp_path / "run_stale"
    out.mkdir()
    (out / "config.toml").write_text(
        "version = 4\n"
        '[input]\nvcf = "reads.vcf.gz"\ncontigs = ["c1"]\n'
        '[execution]\ncores = 9999\nscratch = "/nonexistent_node_nvme/scratch"\n'
        'memory_limit = "9999G"\nmax_contigs = 2\nserial = true\n'
    )
    calls: list[int] = []
    monkeypatch.setattr(runtime, "configure_worker", lambda n: calls.append(n))

    loaded_auto = run._load_recorded_settings(out, cores=None)
    assert loaded_auto.execution.cores == "auto"
    assert loaded_auto.execution.scratch is None
    assert loaded_auto.execution.memory_limit == "auto"
    assert loaded_auto.execution.max_contigs == 0
    assert loaded_auto.execution.serial is False
    assert len(calls) == 1

    calls.clear()
    loaded_one = run._load_recorded_settings(out, cores=1)
    assert loaded_one.execution.cores == 1
    assert calls == [1]


# ----------------------------------------------------------------------------------------------------------------------
# A06-05: read-only status and _recorded_run survive deleted external map, breakpoint, and positions files


def test_a06_05_read_only_commands_survive_deleted_external_files(tmp_path):
    from haplotype_reconstruction.core.digest import jsonable
    from haplotype_reconstruction.store.protocol import NumericalPolicy

    ext = tmp_path / "external"
    ext.mkdir()
    pos_file = ext / "positions.txt"
    pos_file.write_text("100 500 900 1500 2500\n")
    gmap = ext / "map.tsv"
    gmap.write_text("chromosome\tposition_bp\tmap_cm\nc1\t100\t0.0\nc1\t50000\t0.5\n")
    gen_map = ext / "gen_map.tsv"
    gen_map.write_text("chromosome\tposition_bp\tmap_cm\nc1\t100\t0.0\nc1\t50000\t0.6\n")
    prot = ext / "protected.tsv"
    prot.write_text("chrom\tstart\tend\treason\nc1\t200\t400\tinversion\n")
    bp = ext / "bp.tsv"
    bp.write_text("chrom\tstart\tend\treason\nc1\t600\t800\treversed_segment\n")

    out = tmp_path / "run_portable"
    store = CheckpointStore(out / "checkpoints")
    opts = _sim_settings_dict(
        tmp_path,
        run={"output": str(out), "checkpoints": str(store.root)},
        genetic_map={"file": str(gmap), "rate_cm_per_mb": 4.0},
        family_phase={"protected_intervals": str(prot)},
        recombination={"order_breakpoints": str(bp)},
        simulation={
            "sites": {"count": "", "positions": str(pos_file)},
            "generating_map": str(gen_map),
        },
    )
    settings = load_settings(options=opts, cwd=tmp_path)
    resolved = configure.resolve(settings, sample_ids=("s0", "s1", "s2"))
    manifest = resolved.manifest()
    manifest["source"] = {"kind": "simulation", "input_sample_ids": ["s0", "s1", "s2"]}
    manifest["ties"] = {"reverse": False, "keep": []}
    manifest["numerical_policy"] = jsonable(NumericalPolicy.current())
    store.bind_run_manifest(manifest)
    write_settings(settings, out / "config.toml")

    # Delete EVERY external input file after init.
    for path in (pos_file, gmap, gen_map, prot, bp):
        path.unlink()

    report = run_status(out)
    assert report["exit_code"] == 0 and report["errors"] == []

    recorded_settings = run._load_recorded_settings(out, cores=1)
    prepared, res = run._recorded_run(recorded_settings, out, recombination=False)
    assert prepared.manifest is not None and res.identity == resolved.identity

    # ADV-1 P2 #4: _recorded_run(recombination=True) resolves deleted upstream files from frozen_manifest
    # while still validating a live recombination.order_breakpoints file on disk when set.
    gmap.write_text("chromosome\tposition_bp\tmap_cm\nc1\t100\t0.0\nc1\t50000\t0.5\n")
    with pytest.raises(SettingsError, match="No such file or directory"):
        run._recorded_run(recorded_settings, out, recombination=True)
    new_bp = tmp_path / "new_bp.tsv"
    new_bp.write_text("chrom\tstart\tend\treason\nc1\t5000\t9000\tinv2\n")
    recomb_settings = run._load_recorded_settings(
        out, cores=1, options={"recombination": {"order_breakpoints": str(new_bp)}}
    )
    prepared_r, _ = run._recorded_run(recomb_settings, out, recombination=True)
    assert prepared_r.parameters.recombination.order_breakpoints == (("c1", 5000, 9000, "inv2"),)
    gmap.unlink()

    # Inline setting drift MUST still be caught even with external files removed!
    drifted = replace(
        recorded_settings,
        genetic_map=replace(recorded_settings.genetic_map, rate_cm_per_mb=9.0),
    )
    write_settings(drifted, out / "config.toml")
    bad_report = run_status(out)
    assert bad_report["exit_code"] == 2 and bad_report["errors"]


# ----------------------------------------------------------------------------------------------------------------------
# A06-06 & A06-08: api.load_settings None/immutability/order & api.open_results fix_installed_sources


def test_a06_06_api_load_settings_handles_none_immutability_and_order(tmp_path):
    s = api.load_settings(options=None, overrides=None, cwd=tmp_path, input={"vcf": "a.vcf", "contigs": ["c1"]})
    assert s.input.contigs == ("c1",)

    inp = {"vcf": "a.vcf"}
    s1 = api.load_settings(cwd=tmp_path, input=inp, **{"input.contigs": ["c1"]})
    assert inp == {"vcf": "a.vcf"}  # caller dict NOT mutated
    assert s1.input.vcf == (tmp_path / "a.vcf").resolve() and s1.input.contigs == ("c1",)

    s2 = api.load_settings(cwd=tmp_path, **{"input.contigs": ["c1"], "input": {"vcf": "a.vcf"}})
    assert s2.input.vcf == (tmp_path / "a.vcf").resolve() and s2.input.contigs == ("c1",)

    # api.run validates pre-built Settings objects.
    bad = replace(s1, input=replace(s1.input, contigs=("run",)))
    with pytest.raises(SettingsError, match="invalid contig identifier"):
        api.run(bad, tmp_path / "out", cores=1, in_process=True)


def test_a06_08_open_results_fixes_installed_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(store_identity, "_SOURCES_FIXED", False)
    out = tmp_path / "run_open"
    store = CheckpointStore(out / "checkpoints")
    settings = api.load_settings(cwd=tmp_path, input={"vcf": "a.vcf", "contigs": ["c1"]}, run={"output": str(out)})
    manifest = configure.resolve(settings, sample_ids=("a", "b", "c")).manifest()
    manifest["source"] = {"kind": "vcf", "input_sample_ids": ["a", "b", "c"]}
    store.bind_run_manifest(manifest)
    write_settings(settings, out / "config.toml")

    reader = api.open_results(out)
    assert reader.contigs == ("c1",)
    assert store_identity._SOURCES_FIXED is True


# ----------------------------------------------------------------------------------------------------------------------
# A06-07, A06-11, A06-15, A06-17, A06-18: settings validation, presets, memory_limit, parse_override, to_dict


@pytest.mark.parametrize("bad_contig", ["run", ".", "..", "a/b", "../run", r"a\b"])
def test_a06_07_rejects_reserved_and_path_traversal_contigs(tmp_path, bad_contig):
    with pytest.raises(SettingsError, match="invalid contig identifier"):
        load_settings(options={"input": {"vcf": "a.vcf", "contigs": [bad_contig]}}, cwd=tmp_path)


def test_a06_07_validates_exclude_contigs_reuse_records_positions_and_models(tmp_path):
    vcf_opts = {"input": {"vcf": "a.vcf", "contigs": ["c1", "c2"]}}
    with pytest.raises(SettingsError, match="unknown excluded contigs"):
        load_settings(options={**vcf_opts, "run": {"exclude_contigs": ["nope"]}}, cwd=tmp_path)
    with pytest.raises(SettingsError, match="excludes every configured contig"):
        load_settings(options={**vcf_opts, "run": {"exclude_contigs": ["c1", "c2"]}}, cwd=tmp_path)
    with pytest.raises(SettingsError, match="name stages"):
        load_settings(options={**vcf_opts, "execution": {"reuse_records": ["bogus_stage"]}}, cwd=tmp_path)

    # Empty sites.positions file rejected.
    empty_pos = tmp_path / "empty.txt"
    empty_pos.write_text("   \n")
    with pytest.raises(SettingsError, match="at least one integer bp position"):
        load_settings(
            options=_sim_settings_dict(tmp_path, simulation={"sites": {"count": "", "positions": str(empty_pos)}}),
            cwd=tmp_path,
        )

    # SimulationReadsSection missing rules.
    bad_reads_cases = [
        ({"uncalled_base_probability": 1.5}, "uncalled_base_probability"),
        ({"long_read_mean_bp": 1000.0, "uncalled_base_probability": 0.1}, "uncalled_base_probability"),
        ({"long_read_mean_bp": 100.0}, "long_read_mean_bp"),
        ({"read_quality_mean": 2.0}, "read_quality_mean"),
        ({"long_read_length_sigma": -0.1}, "long_read_length_sigma"),
        ({"read_quality_sd": -1.0}, "read_quality_sd"),
        ({"context_factor": -1.0}, "context_factor"),
        ({"injected_outlier_pattern": "heterogeneous", "injected_outlier_rate": 0.25}, "0.19"),
        ({"foreign_read_share": 0.05}, "foreign_read_share needs reads"),
        ({"contamination_samples": ["s1", "s1"], "contamination_shares": [0.1, 0.2]}, "repeat a sample"),
        (
            {"contamination_samples": ["s1"], "contamination_shares": [0.1], "contamination_donors": ["s1"]},
            "own donor",
        ),
    ]
    for reads_override, match in bad_reads_cases:
        with pytest.raises(SettingsError, match=match):
            load_settings(options=_sim_settings_dict(tmp_path, simulation={"reads": reads_override}), cwd=tmp_path)

    # SimulationStructureSection bounds & variant layout rules.
    bad_structure_cases = [
        ({"inversion_rate": -1.0}, "inversion_rate"),
        ({"inversion_span_lo": 0.5, "inversion_span_hi": 0.2}, "inversion spans"),
        ({"deletion_mean_bp": 0.5}, "at least 1 bp"),
        ({"collapsed_fraction": 1.0}, "collapsed_fraction"),
        ({"paralog_divergence": -0.1}, "paralog_divergence"),
        ({"variants": [{"kind": "inversion", "contig": "c1", "start": 200, "end": 100}]}, "start < end"),
        (
            {"variants": [{"kind": "reversed", "contig": "c1", "start": 100, "end": 200, "carriers": [0]}]},
            "give no carriers",
        ),
        (
            {
                "variants": [
                    {"kind": "inversion", "contig": "c1", "start": 100, "end": 300},
                    {"kind": "reversed", "contig": "c1", "start": 200, "end": 400},
                ]
            },
            "must not overlap",
        ),
        (
            {
                "variants": [
                    {"kind": "inversion", "contig": "c1", "start": 100, "end": 300},
                    {"kind": "deletion", "contig": "c1", "start": 250, "end": 350},
                ]
            },
            "straddle",
        ),
    ]
    for struct_override, match in bad_structure_cases:
        with pytest.raises(SettingsError, match=match):
            load_settings(options=_sim_settings_dict(tmp_path, simulation={"structure": struct_override}), cwd=tmp_path)

    # Direct validate(Settings) rejects +inf.
    valid_sim = load_settings(options=_sim_settings_dict(tmp_path), cwd=tmp_path)
    inf_sim = replace(valid_sim, simulation=replace(valid_sim.simulation, depth=float("inf")))
    with pytest.raises(SettingsError, match="finite and positive"):
        validate(inf_sim)


def test_a06_11_short_read_cohort_compatible_with_reference_blocks(tmp_path):
    loaded = load_settings(
        options=_sim_settings_dict(
            tmp_path,
            simulation={
                "reads": {"preset": "short_read_cohort"},
                "artefacts": {"preset": "reference_blocks"},
            },
        ),
        cwd=tmp_path,
    )
    assert loaded.simulation.artefacts.enabled is True
    assert loaded.simulation.artefacts.balance_dispersion == 0.0


def test_a06_15_memory_limit_rejects_overflow_and_bare_ib(tmp_path):
    base = {"input": {"vcf": "a.vcf", "contigs": ["c1"]}}
    with pytest.raises(SettingsError, match="size such as"):
        load_settings(options={**base, "execution": {"memory_limit": "1" + "0" * 310}}, cwd=tmp_path)
    for bad in ("100IB", "100iB"):
        with pytest.raises(SettingsError, match="size such as"):
            load_settings(options={**base, "execution": {"memory_limit": bad}}, cwd=tmp_path)
    assert (
        load_settings(options={**base, "execution": {"memory_limit": "100B"}}, cwd=tmp_path).execution.memory_limit
        == 100
    )
    assert (
        load_settings(options={**base, "execution": {"memory_limit": "2KiB"}}, cwd=tmp_path).execution.memory_limit
        == 2048
    )


def test_a06_17_parse_override_rejects_multiline_toml_injection():
    with pytest.raises(SettingsError, match="single line"):
        parse_override("execution.cores=4\nignored = 1")
    with pytest.raises(SettingsError, match="single line"):
        parse_override("run.output=foo\rbar")


def test_a06_18_and_24_schema_to_dict_round_trips_regions_variants_and_exports_sections(tmp_path):
    loaded = load_settings(
        options=_sim_settings_dict(
            tmp_path,
            simulation={
                "artefacts": {"regions": [{"contig": "c1", "start": 100, "end": 200, "factor": 0.5}]},
                "structure": {
                    "variants": [
                        {"kind": "inversion", "contig": "c1", "start": 300, "end": 600, "target": 0, "carriers": [0, 1]}
                    ]
                },
            },
        ),
        cwd=tmp_path,
    )
    plain = schema.to_dict(loaded)
    assert plain["simulation"]["artefacts"]["regions"] == [{"contig": "c1", "start": 100, "end": 200, "factor": 0.5}]
    assert plain["simulation"]["structure"]["variants"] == [
        {"kind": "inversion", "contig": "c1", "start": 300, "end": 600, "target": 0, "carriers": [0, 1]}
    ]
    assert load_settings(options=plain, cwd=tmp_path) == loaded

    for cls_name in (
        "SimulationGenomeSection",
        "SimulationSitesSection",
        "SimulationPopulationSection",
        "SimulationSourceSection",
        "SimulationStockSection",
        "SimulationArtefactsSection",
        "SimulationStructureSection",
    ):
        assert cls_name in schema.__all__


# ----------------------------------------------------------------------------------------------------------------------
# A06-09, A06-10, A06-12, A06-13, A06-16, A06-19, A06-20, A06-21, A06-22, A06-23


def test_a06_09_report_tasks_and_start_runtime_decoupled_from_interface_run(tmp_path, monkeypatch):
    assert report_tasks._phase_report.__module__ == "haplotype_reconstruction.interface.report_tasks"
    assert report_tasks._recombination_contig.__module__ == "haplotype_reconstruction.interface.report_tasks"

    closure = store_identity.code_dependency_identity(
        ("haplotype_reconstruction.interface.report_tasks",), pinned=False
    ).modules
    assert "haplotype_reconstruction.interface.run" not in closure
    assert not any(m.startswith("haplotype_reconstruction.simulation.") for m in closure)
    assert not any(m.startswith("haplotype_reconstruction.stages.") for m in closure)

    from haplotype_reconstruction.engine import runtime

    seen_preloads = []
    monkeypatch.setattr(runtime, "start_run", lambda cores, **kw: seen_preloads.append(kw["preload"]))
    settings = load_settings(options={"input": {"vcf": "a.vcf", "contigs": ["c1"]}}, cwd=tmp_path)
    prepared = SimpleNamespace(
        settings=settings,
        paths=RunPaths(tmp_path, tmp_path / "checkpoints", tmp_path / "logs"),
        cores=1,
    )
    run._start_runtime(prepared, preload=("haplotype_reconstruction.evaluation.tasks",))
    assert seen_preloads == [("haplotype_reconstruction.evaluation.tasks",)]


def test_a06_10_write_observations_forwards_threads_to_write_package(tmp_path, monkeypatch):
    from haplotype_reconstruction.engine import runtime
    from haplotype_reconstruction.outputs import observations as obs_out
    from haplotype_reconstruction.stages.inputs import simulation as sim_mod

    seen_threads = []
    monkeypatch.setattr(runtime, "start_run", lambda *a, **kw: None)
    monkeypatch.setattr(
        sim_mod.SimulationSource,
        "materialise",
        lambda self, store, **kw: SimpleNamespace(state="complete", contigs=("c1",), sample_ids=("s0", "s1", "s2")),
    )

    def fake_write_package(output, manifest, load_contig, text, **kw):
        seen_threads.append(kw.get("threads"))
        return Path(output)

    monkeypatch.setattr(obs_out, "write_package", fake_write_package)
    settings = load_settings(options=_sim_settings_dict(tmp_path, execution={"cores": 1}), cwd=tmp_path)
    observations.write_observations(settings, tmp_path / "obs_out")
    assert seen_threads == [1]


def test_a06_12_and_23_reuse_all_empty_refused_and_no_eager_numpy(tmp_path):
    with pytest.raises(SettingsError, match="remembers no sources"):
        reuse.install(tmp_path / "ck", reuse.requested(("all",)), "run")

    script = (
        "import sys\n"
        "from haplotype_reconstruction.interface import reuse\n"
        "assert reuse.requested(['evidence']) == ('evidence',)\n"
        "assert 'numpy' not in sys.modules\n"
    )
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=30)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_a06_13_and_24_status_rejects_unknown_contigs_tolerates_missing_task_count_and_drops_work(tmp_path):
    out = tmp_path / "run_status"
    store = CheckpointStore(out / "checkpoints")
    settings = api.load_settings(cwd=tmp_path, input={"vcf": "a.vcf", "contigs": ["c1"]}, run={"output": str(out)})
    manifest = configure.resolve(settings, sample_ids=("a", "b", "c")).manifest()
    manifest["source"] = {"kind": "vcf", "input_sample_ids": ["a", "b", "c"]}
    store.bind_run_manifest(manifest)
    write_settings(settings, out / "config.toml")

    # Current-release run record without task_count must not raise KeyError.
    rec_dir = out / "run_records"
    rec_dir.mkdir()
    (rec_dir / "001.json").write_text(
        json.dumps(
            {
                "schema": "run-record-v5",
                "release": writer_release(),
                "command": "init",
                "state": "complete",
                "task_summaries": {},
            }
        )
    )

    ok = run_status(out)
    assert ok["exit_code"] == 0 and ok["errors"] == []
    assert ok["records"][0]["task_count"] == 0
    assert "work" not in ok["contigs"]["c1"]

    bad = run_status(out, contigs=["chr_TOTALLY_BOGUS"])
    assert bad["exit_code"] == 2
    assert any("unknown contigs" in err for err in bad["errors"])


def test_a06_16_cli_contigs_guard_and_phase_typo_error(tmp_path, capsys, monkeypatch):
    cfg = tmp_path / "run.toml"
    cfg.write_text('version = 4\n[input]\nvcf = "a.vcf"\ncontigs = ["c1", "c2"]\n[run]\noutput = "out"\n')
    assert cli.main(["report", str(cfg), "--contigs", "c1"]) == 2
    assert "does not accept --contigs" in capsys.readouterr().err
    assert cli.main(["evidence", str(cfg), "--contig", "c1", "--contigs", "c1"]) == 2
    assert "does not accept --contigs" in capsys.readouterr().err

    # phase --contig TYPO reports unknown contig rather than "excluded from the final analysis".
    settings = load_settings(cfg, cwd=tmp_path)
    analysis = AnalysisContigs(("c1", "c2"), ("c2",))
    prepared = SimpleNamespace(
        settings=settings,
        paths=RunPaths(tmp_path / "out", tmp_path / "out" / "checkpoints", tmp_path / "out" / "logs"),
        cores=1,
        source=None,
        manifest={"ties": {"reverse": False, "keep": []}},
        analysis=analysis,
    )
    resolved = SimpleNamespace(contigs=("c1", "c2"), analysis=analysis)
    monkeypatch.setattr(run, "check_run", lambda *a, **kw: prepared)
    monkeypatch.setattr(run, "_resume_configuration", lambda *a, **kw: resolved)
    with pytest.raises(SettingsError, match="unknown contig 'chr_TYPO'"):
        run.execute(settings, command="phase", contig="chr_TYPO", in_process=True)
    with pytest.raises(SettingsError, match="excluded from the final analysis"):
        run.execute(settings, command="phase", contig="c2", in_process=True)


def test_a06_19_error_report_for_observations_does_not_poison_destination(tmp_path):
    dest = tmp_path / "obs_dest"
    args = argparse.Namespace(command="observations", output=dest)
    report = run.error_report(RuntimeError("boom"), args)
    try:
        assert not dest.exists()
        assert report.parent == Path(tempfile.gettempdir()) / "haplotypes-errors"
        assert report.is_file()
    finally:
        report.unlink(missing_ok=True)


def test_a06_20_list_divisor_fits_before_observation_raises_settings_error(tmp_path, monkeypatch):
    out = tmp_path / "run_div"
    store = CheckpointStore(out / "checkpoints")
    settings = api.load_settings(cwd=tmp_path, input={"vcf": "a.vcf", "contigs": ["c1"]}, run={"output": str(out)})
    resolved = configure.resolve(settings, sample_ids=("a", "b", "c"))
    manifest = resolved.manifest()
    manifest["source"] = {"kind": "vcf", "input_sample_ids": ["a", "b", "c"]}
    manifest["ties"] = {"reverse": False, "keep": []}
    store.bind_run_manifest(manifest)

    prepared = SimpleNamespace(
        settings=settings,
        paths=RunPaths(out, out / "checkpoints", out / "logs"),
        cores=1,
        source=None,
        genetic_maps=configure.genetic_maps(settings),
        manifest=manifest,
        analysis=resolved.analysis,
    )
    monkeypatch.setattr(run, "check_run", lambda *a, **kw: prepared)
    monkeypatch.setattr(run, "_resume_configuration", lambda *a, **kw: resolved)
    with pytest.raises(SettingsError, match="requires published evidence and observation pilot"):
        run.execute(settings, command="calibrate", calibration_stage="divisor", list_divisor_fits=True, in_process=True)


def test_a06_21_empty_report_skips_calibration_sizes_runtime_and_forkserver(tmp_path, monkeypatch):
    from haplotype_reconstruction.engine import records as eng_records
    from haplotype_reconstruction.engine import runtime
    from haplotype_reconstruction.stages import graph as sg

    settings = load_settings(
        options={
            "input": {"vcf": "a.vcf", "contigs": ["c1"]},
            "run": {"output": str(tmp_path)},
            "execution": {"cores": 1},
        },
        cwd=tmp_path,
    )
    analysis = AnalysisContigs(("c1",), ())
    prepared = run.PreparedRun(
        settings,
        RunPaths(tmp_path, tmp_path / "ck", tmp_path / "logs"),
        1,
        None,
        SimpleNamespace(),
        SimpleNamespace(),
        {"ties": {"reverse": False, "keep": []}},
        analysis,
        read_only=True,
    )
    resolved = SimpleNamespace(
        analysis=analysis,
        parameters=SimpleNamespace(relatedness=SimpleNamespace(infers_rate=False)),
        contigs=("c1",),
        sample_ids=("s0",),
    )

    def _forbid(name):
        def _boom(*a, **kw):
            raise AssertionError(f"should not call {name} on empty report")

        return _boom

    monkeypatch.setattr(run, "check_run", lambda *a, **kw: prepared)
    monkeypatch.setattr(run, "_resume_configuration", lambda *a, **kw: resolved)
    monkeypatch.setattr(run, "_output_actions", lambda *a, **kw: {})
    monkeypatch.setattr(run, "_analysis_reader", _forbid("_analysis_reader"))
    monkeypatch.setattr(run, "_prerequisites", lambda *a, **kw: {})
    monkeypatch.setattr(run, "_phase_costs", _forbid("_phase_costs"))
    monkeypatch.setattr(run, "_start_runtime", _forbid("_start_runtime"))
    monkeypatch.setattr(runtime, "start_forkserver", _forbid("start_forkserver"))
    monkeypatch.setattr(runtime, "kernel_run", _forbid("kernel_run"))
    monkeypatch.setattr(run, "_analysis_selection", lambda *a, **kw: None)
    monkeypatch.setattr(run, "_output_selection", lambda *a, **kw: None)
    monkeypatch.setattr(run, "_complete_workflow", lambda *a, **kw: None)
    monkeypatch.setattr(eng_records, "run_log", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        eng_records,
        "record_run",
        lambda *a, **kw: nullcontext(SimpleNamespace(task_finished=lambda *_: None, clean_stop=lambda: None)),
    )
    monkeypatch.setattr(sg, "execution_options", lambda *a, **kw: {})
    monkeypatch.setattr(sg, "task_preloads", lambda *a, **kw: ())

    res = run.execute(settings, command="report", in_process=False)
    assert res.state == "complete" and res.stopped_after is None


def test_a06_22_create_example_expands_tilde(tmp_path, monkeypatch):
    fake_home = tmp_path / "fakehome"
    fake_home.mkdir()
    cwd_dir = tmp_path / "workdir"
    cwd_dir.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.chdir(cwd_dir)

    path = example.create_example("~/my_ex", contigs=1, sites=20, length_bp=10_000)
    assert path == (fake_home / "my_ex" / "simulation.toml").resolve()
    assert not (cwd_dir / "~").exists()


# ----------------------------------------------------------------------------------------------------------------------
# A07-01, A07-02, A07-08: SimulationSource seed="random" identity parity, configure.resolve content digests, is_materialised


def test_a07_01_and_08_simulation_source_random_seed_identity_and_is_materialised(tmp_path):
    # Live TaskSession inside SimulationSource.materialise enforces process-wide kernel-closure
    # invariants, so execute the live materialise + resume parity flow in a clean subprocess.
    tpl = tmp_path / "tpl"
    _write_file_templates(tpl, ("c1",), n_sites=20, seed=5)
    script = f"""
from dataclasses import replace
from pathlib import Path
import pytest
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.stages import configure
from haplotype_reconstruction.stages.inputs import simulation as sim_inputs
from haplotype_reconstruction.store.store import CheckpointStore

tmp_path = Path({str(tmp_path)!r})
tpl = Path({str(tpl)!r})
opts = {{
    "input": {{"kind": "simulation", "contigs": ["c1"]}},
    "simulation": {{
        "source": {{"kind": "file", "file": str(tpl)}},
        "cohorts": [4, 4],
        "depth": 4.0,
        "seed": "random",
    }},
}}
s_rand = load_settings(options=opts, cwd=tmp_path)
src_rand = sim_inputs.SimulationSource(configure.simulation(s_rand))
store = CheckpointStore(tmp_path / "ck")
manifest = src_rand.materialise(store, cores=1)

# Resuming with the realised integer seed matches identity, payload_identity, is_materialised, and materialise!
s_fixed = load_settings(options={{**opts, "simulation": {{**opts["simulation"], "seed": manifest.seed}}}}, cwd=tmp_path)
src_fixed = sim_inputs.SimulationSource(configure.simulation(s_fixed))
assert src_fixed.identity() == src_rand.identity()
assert src_fixed.payload_identity("c1") == src_rand.payload_identity("c1")
assert src_fixed.is_materialised(store) is True
assert src_fixed.materialise(store, cores=1).seed == manifest.seed

# Also matches resolved.simulation_config directly.
resolved = configure.resolve(s_rand, sample_ids=manifest.sample_ids, bound_seeds={{"simulation": manifest.seed}})
src_resolved = sim_inputs.SimulationSource(resolved.simulation_config)
assert src_resolved.payload_identity("c1") == src_rand.payload_identity("c1")
assert src_resolved.is_materialised(store) is True

# Mismatched seed or depth MUST return is_materialised == False and raise SettingsError in materialise().
src_other_seed = sim_inputs.SimulationSource(replace(src_fixed.config, seed=manifest.seed + 1))
assert src_other_seed.is_materialised(store) is False
with pytest.raises(SettingsError, match="another seed"):
    src_other_seed.materialise(store, cores=1)

src_other_depth = sim_inputs.SimulationSource(replace(src_fixed.config, depth=99.0))
assert src_other_depth.is_materialised(store) is False
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_a07_02_configure_resolve_hashes_simulation_file_contents_not_paths(tmp_path):
    dir_a, dir_b = tmp_path / "dirA", tmp_path / "dirB"
    _write_file_templates(dir_a, ("c1",), n_sites=20, seed=11)
    _write_file_templates(dir_b, ("c1",), n_sites=20, seed=11)

    s_a = load_settings(
        options={
            "input": {"kind": "simulation", "contigs": ["c1"]},
            "simulation": {"source": {"kind": "file", "file": str(dir_a)}, "cohorts": [4, 4], "seed": 7},
        },
        cwd=tmp_path,
    )
    s_b = load_settings(
        options={
            "input": {"kind": "simulation", "contigs": ["c1"]},
            "simulation": {"source": {"kind": "file", "file": str(dir_b)}, "cohorts": [4, 4], "seed": 7},
        },
        cwd=tmp_path,
    )
    res_a = configure.resolve(s_a, sample_ids=("a", "b", "c"))
    res_b = configure.resolve(s_b, sample_ids=("a", "b", "c"))
    assert res_a.identity == res_b.identity

    # Mutating dirA/c1.npz in-place MUST invalidate configure.resolve().identity!
    _write_file_templates(dir_a, ("c1",), n_sites=20, seed=99)
    res_a_edited = configure.resolve(s_a, sample_ids=("a", "b", "c"))
    assert res_a_edited.identity != res_a.identity


# ----------------------------------------------------------------------------------------------------------------------
# A07-03, A07-05, A07-06, A07-11, A07-14: graph cuts, pedigree scatter, release deferral, configure floor, warmup


def test_a07_03_pedigree_scatter_cut_dependencies_and_unknown_stage():
    g = stage_graph.build_graph(("c1", "c2"))
    with pytest.raises(SettingsError, match="unknown pedigree stage: bogus"):
        stage_graph.pedigree_scatter_cut(g, "bogus", None)
    for retired in ("map-inputs", "map-pairs", "map-frames"):
        with pytest.raises(SettingsError, match=f"unknown pedigree stage: {retired}"):
            stage_graph.pedigree_scatter_cut(g, retired, None)
    with pytest.raises(SettingsError, match="run-wide and does not accept --contig"):
        stage_graph.pedigree_scatter_cut(g, "gather", "c1")

    g_gather, cut_gather = stage_graph.pedigree_scatter_cut(g, "gather", None)
    closure_stages = {k.stage for k in g_gather.closure(cut_gather.nodes)}
    assert {
        "relatedness",
        "repaint",
        "refit",
        "painting",
        "assembly",
        "discovery",
        "evidence",
        "contamination",
        "refit_priors",
    } <= closure_stages
    assert TaskKey("repaint", "contig", "c1") in cut_gather.prerequisites
    assert TaskKey("repaint", "contig", "c2") in cut_gather.prerequisites
    assert TaskKey("evidence", "contig", "c1") in cut_gather.prerequisites

    # prepare depends on relatedness only when adopt_rate=True.
    _, cut_prep_veto = stage_graph.pedigree_scatter_cut(g, "prepare", "c1")
    assert TaskKey("relatedness", "run") not in cut_prep_veto.prerequisites
    g_adopt = stage_graph.build_graph(("c1", "c2"), adopt_rate=True)
    _, cut_prep_adopt = stage_graph.pedigree_scatter_cut(g_adopt, "prepare", "c1")
    assert TaskKey("relatedness", "run") in cut_prep_adopt.prerequisites
    assert (
        "haplotype_reconstruction.stages.pedigree.tasks"
        not in store_identity.code_dependency_identity(("haplotype_reconstruction.stages.graph",), pinned=False).modules
    )


def test_a07_05_output_actions_defers_release_and_scopes_manifest(tmp_path, monkeypatch):
    from haplotype_reconstruction.stages.release import tasks as release_tasks

    out = tmp_path / "run_rel"
    store = CheckpointStore(out / "checkpoints")
    settings = api.load_settings(
        cwd=tmp_path,
        input={"vcf": "a.vcf", "contigs": ["c1", "c2"]},
        run={"output": str(out), "exclude_contigs": ["c2"]},
    )
    resolved = configure.resolve(settings, sample_ids=("a", "b", "c"))
    manifest = resolved.manifest()
    manifest["source"] = {"kind": "vcf", "input_sample_ids": ["a", "b", "c"]}
    manifest["ties"] = {"reverse": False, "keep": []}
    store.bind_run_manifest(manifest)

    prepared = run.PreparedRun(
        settings,
        RunPaths(out, out / "checkpoints", out / "logs"),
        4,
        None,
        resolved.parameters,
        configure.genetic_maps(settings),
        manifest,
        resolved.analysis,
    )
    calls = []
    real_task = release_tasks.task

    def spy_release(key, ctx):
        calls.append((key, ctx.manifest))
        return real_task(key, ctx)

    monkeypatch.setattr(release_tasks, "task", spy_release)
    outputs = run._output_actions(prepared, resolved)
    # release_tasks.task MUST NOT be called eagerly during _output_actions!
    assert calls == []
    assert isinstance(outputs[TaskKey("release", "contig", "c1")], stage_graph.Node)

    # When release IS in cut.nodes, _model_actions constructs it with the scoped manifest ("analysis" included).
    cut = stage_graph.Cut("phase", (TaskKey("release", "contig", "c1"),), ())
    bound = run._model_actions(prepared, resolved, cut, outputs=outputs)
    assert len(calls) == 1
    assert calls[0][1]["analysis"]["excluded_contigs"] == ("c2",)
    assert TaskKey("release", "contig", "c1") in bound


def test_a07_06_max_contigs_serializes_barrier_contigs_and_skips_excluded_evidence_when_done():
    analysis = AnalysisContigs(("c1", "c2", "c3"), excluded=("c3",))
    g = stage_graph.build_graph(("c1", "c2", "c3"), analysis=analysis)

    cut = stage_graph.workflow_cut(g, "run", max_contigs=1, painted=())
    assert cut.serial_order == ("c1",)
    opts = stage_graph.execution_options(g, cut)
    assert opts["serial_order"] == ("c1", "c2")

    # When all included contigs are painted (scatter == ()), excluded c3 evidence is NOT scheduled.
    done_cut = stage_graph.workflow_cut(g, "run", max_contigs=1, painted=("c1", "c2"))
    assert done_cut.nodes == ()
    assert done_cut.clean_stop is True


def test_a07_11_stage_configs_does_not_clamp_negative_foreign_read_share():
    bad = replace(schema.Settings(), painting=replace(schema.Settings().painting, foreign_read_share=-0.5))
    with pytest.raises(SettingsError, match="foreign_read_share"):
        configure.stage_configs(bad)


def test_a07_14_needs_kernel_warmup_checks_context_assembly_join_key(tmp_path):
    store = CheckpointStore(tmp_path / "ck")
    c1 = store.contig("c1")
    c1.put("local_selection/l1/assembly/completion", {"schema": 1})
    task_l1 = stage_graph.Task(
        TaskKey("assembly", "contig", "c1", "context.l1"),
        sim_inputs._generate_contig,  # any function under haplotype_reconstruction.stages.*
        args=(str(store.root),),
    )
    # completion alone (before joins finish) must still request warmup.
    assert stage_graph._needs_kernel_warmup(task_l1) is True
    c1.put("local_selection/l1/assembly/l1/join", {"schema": 1, "stopped": True})
    assert stage_graph._needs_kernel_warmup(task_l1) is False

    task_l2 = stage_graph.Task(
        TaskKey("assembly", "contig", "c1", "context.l2"),
        sim_inputs._generate_contig,
        args=(str(store.root),),
    )
    c1.put("local_selection/l2/assembly/completion", {"schema": 1})
    assert stage_graph._needs_kernel_warmup(task_l2) is True
    c1.put("local_selection/l2/assembly/l1/join", {"schema": 1, "stopped": False})
    assert stage_graph._needs_kernel_warmup(task_l2) is True
    c1.put("local_selection/l2/assembly/l2/join", {"schema": 1, "stopped": True})
    assert stage_graph._needs_kernel_warmup(task_l2) is False


# ----------------------------------------------------------------------------------------------------------------------
# A07-04, A07-07, A07-12, A07-13: VCF 3x hash fix, VCF edge cases, input boundaries, task_inputs sharing


def test_a07_04_verified_vcf_view_and_vcf_source_hash_once(tmp_path, monkeypatch):
    raw = tmp_path / "ok.vcf"
    raw.write_text(_minimal_vcf_text())
    gz = _bgzip_tabix(raw)
    _, payload = vcf.read_with_payload(gz, "c1")
    expected = payload_identity(payload)

    calls = 0
    real_pi = vcf_alleles.payload_identity

    def counting_pi(p):
        nonlocal calls
        calls += 1
        return real_pi(p)

    monkeypatch.setattr(vcf_alleles, "payload_identity", counting_pi)
    monkeypatch.setattr(vcf, "payload_identity", counting_pi)

    # VerifiedVcfView verifies ONCE in __post_init__, NOT again in site_alleles() or allele_totals().
    view = vcf.VerifiedVcfView(payload, expected)
    pos = np.array([100], dtype=np.int64)
    ref, alt, length = view.site_alleles("c1", pos)
    r_tot, a_tot, prov = view.allele_totals("c1", pos, ("s1", "s3"))
    assert calls == 1
    assert ref.tolist() == ["A"] and alt.tolist() == ["C"] and length == 1000
    assert r_tot.tolist() == [5] and a_tot.tolist() == [4] and prov.tolist() == [1]

    # Wrong expected_identity still fails in __post_init__.
    with pytest.raises(InputError, match="differs from recorded"):
        vcf.VerifiedVcfView(payload, "0" * 64)

    # VcfSource.site_alleles and allele_totals perform 0 redundant self-hashes.
    calls = 0
    src = vcf.VcfSource(gz, ("c1",))
    ref2, alt2, _ = src.site_alleles("c1", pos)
    r2, a2, _ = src.allele_totals("c1", pos, ("s1", "s3"))
    assert calls == 0
    assert ref2.tolist() == ["A"] and alt2.tolist() == ["C"]
    assert r2.tolist() == [5] and a2.tolist() == [4]


def test_a07_07_vcf_edge_cases(tmp_path):
    # AD Type=String -> InputError (not IndexError).
    raw_str = tmp_path / "str_ad.vcf"
    raw_str.write_text(_minimal_vcf_text(ad_header='##FORMAT=<ID=AD,Number=1,Type=String,Description="string AD">\n'))
    gz_str = _bgzip_tabix(raw_str)
    with pytest.raises(InputError, match="AD must hold REF and ALT depths"):
        vcf.read_with_payload(gz_str, "c1")

    # Fake ##FORMAT=<ID=AD, substring inside INFO Description -> has_allele_depths is False.
    raw_fake = tmp_path / "fake_ad.vcf"
    raw_fake.write_text(
        _minimal_vcf_text(
            extra_header='##INFO=<ID=NOTE,Number=1,Type=String,Description="Missing ##FORMAT=<ID=AD, here">\n',
            ad_header='##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n',
            record_line="c1\t100\t.\tA\tC\t.\tPASS\t.\tGT\t0/0\t0/1\t1/1\n",
        )
    )
    gz_fake = _bgzip_tabix(raw_fake)
    assert vcf.inspect(gz_fake).has_allele_depths is False

    # Unindexed VCF in VcfSource.check() -> InputError (not AssertionError).
    raw_ok = tmp_path / "unindexed.vcf"
    raw_ok.write_text(_minimal_vcf_text())
    with pytest.raises(InputError, match="indexed VCF/BCF required"):
        vcf.VcfSource(raw_ok, ("c1",)).check()

    # workers <= 0 -> InputError (not ValueError).
    gz_ok = _bgzip_tabix(raw_ok)
    with pytest.raises(InputError, match="positive integer"):
        vcf.read_with_payload(gz_ok, "c1", workers=0)
    with pytest.raises(InputError, match="positive integer"):
        vcf.VcfSource(gz_ok, ("c1",), workers=0)


def test_a07_12_and_13_input_boundaries_and_task_inputs_sharing(tmp_path):
    # breakpoints: empty chromosome rejected.
    bp = tmp_path / "empty_chrom.tsv"
    bp.write_text("chrom\tstart\tend\treason\n\t100\t200\tinversion\n")
    with pytest.raises(SettingsError, match="chromosome must be nonempty"):
        breakpoints.read_breakpoint_table(bp)

    # genetic_map: UTF-8 BOM accepted; negative default rate raises InputError (not ValueError).
    bom_map = tmp_path / "bom.tsv"
    bom_map.write_bytes(b"\xef\xbb\xbfchromosome\tposition_bp\tmap_cm\nc1\t100\t0.0\nc1\t1000\t1.0\n")
    gset = genetic_map.load_genetic_maps(bom_map)
    assert gset.for_contig("c1").has_map is True
    with pytest.raises(InputError):
        genetic_map.load_genetic_maps(None, -1.0)

    # SimulationSource.allele_totals: unknown sample raises InputError (not KeyError).
    from haplotype_reconstruction.simulation.truth import COMPLETE, MANIFEST, READS, SimulationManifest
    from haplotype_reconstruction.simulation.truth import SCHEMA as SIM_SCHEMA

    tpl = tmp_path / "tpl"
    _write_file_templates(tpl, ("c1",), n_sites=10, seed=3)
    s_cfg = load_settings(
        options={
            "input": {"kind": "simulation", "contigs": ["c1"]},
            "simulation": {"source": {"kind": "file", "file": str(tpl)}, "cohorts": [4, 4], "seed": 19},
        },
        cwd=tmp_path,
    )
    src = sim_inputs.SimulationSource(configure.simulation(s_cfg))
    store = CheckpointStore(tmp_path / "sim_ck")
    samples = ("s0", "s1", "s2")
    pos = np.arange(1, 11, dtype=np.int64) * 100
    counts = np.ones((3, 10, 2), dtype=np.int32)
    publish(
        store.contig("c1"),
        READS,
        src.payload_identity("c1"),
        {"schema": SIM_SCHEMA, "sample_ids": samples, "positions": pos, "counts": counts},
    )
    manifest = SimulationManifest(COMPLETE, 19, 19, ("c1",), src.identity(), samples, populations=("",))
    store.run.put(MANIFEST, manifest.record())
    src.materialise(store, cores=1)
    with pytest.raises(InputError, match="absent from the simulated reads"):
        src.allele_totals("c1", pos[:2], ("GHOST_SAMPLE",))

    # products.task_inputs shares one CheckpointStore instance with ProductInputs.
    ck_root = tmp_path / "shared_ck"
    st = CheckpointStore(ck_root)
    st.bind_run_manifest({"schema": 1, "contigs": ["c1"]})
    reader, writable = products.task_inputs(ck_root)
    assert writable is reader._store
