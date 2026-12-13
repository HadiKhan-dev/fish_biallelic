"""eng-02: fail-fast pre-run checks and run preparation.

Spec (docs/methods/execution.md#eng-02, interface/run.py, stages/graph.py): resolve cores within process
affinity, validate source/sample/contig requirements, resolve parameters and maps, and check checkpoint
layout before work. Bind one resolved run configuration and realised simulation seed. Invalid user input fails at
this boundary with an explicit reason, before creating outputs or running science.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import pytest

from haplotype_reconstruction.core.errors import ResourceError, SettingsError
from haplotype_reconstruction.engine.runtime import affinity_cpus
from haplotype_reconstruction.interface.run import (
    _match_manifest,
    check_run,
    error_report,
    memory_limit,
    resolve_cores,
    run_paths,
)
from haplotype_reconstruction.interface.settings.load import load_settings
from tests.methods.execution._builders import fresh_python, minimal_settings_text, result_of

pytestmark = pytest.mark.method_unit("eng-02")


def _load_vcf_settings(tmp_path, *, extra: str = ""):
    path = tmp_path / "config.toml"
    path.write_text(minimal_settings_text(tmp_path, extra=extra))
    return load_settings(path)


def test_resolve_cores_handles_auto_bounds_and_invalid_values(tmp_path):
    avail = affinity_cpus()
    settings = _load_vcf_settings(tmp_path)
    assert resolve_cores(replace(settings, execution=replace(settings.execution, cores="auto"))) == avail
    assert resolve_cores(replace(settings, execution=replace(settings.execution, cores=1))) == 1
    assert resolve_cores(replace(settings, execution=replace(settings.execution, cores=avail))) == avail

    with pytest.raises(ResourceError, match="affinity"):
        resolve_cores(replace(settings, execution=replace(settings.execution, cores=avail + 1)))

    for bad in (0, -2, True, False):
        with pytest.raises(SettingsError, match="cores"):
            resolve_cores(replace(settings, execution=replace(settings.execution, cores=bad)))  # type: ignore[arg-type]


def test_run_paths_and_memory_limit_do_not_create_directories(tmp_path):
    out = tmp_path / "out-dir"
    settings = _load_vcf_settings(tmp_path, extra=f'[run]\noutput = "{out}"\n')
    paths = run_paths(settings)
    assert paths.output == out
    assert paths.checkpoints == out / "checkpoints"
    assert paths.logs == out / "logs"
    assert not out.exists() and not paths.checkpoints.exists() and not paths.logs.exists()

    assert memory_limit(settings) is None
    with_cap = replace(settings, execution=replace(settings.execution, memory_limit=1 << 30))
    assert memory_limit(with_cap) == 1 << 30


@pytest.mark.parametrize("mode", ["veto", "ignore", "adopt"])
def test_short_simulation_preflight_does_not_announce_a_material_regime(tmp_path, capsys, mode):
    from haplotype_reconstruction.interface.example import create_example

    example = create_example(tmp_path / "example", seed=17, contigs=2, length_bp=2_000_000, sites=100)
    options = {"run": {"output": str(tmp_path / "short")}, "execution": {"cores": 1},
               "genetic_map": {"rate_estimate": mode}}
    prepared = check_run(load_settings(example, options=options), command="run")
    assert prepared.settings.genetic_map.rate_estimate == mode
    log = capsys.readouterr().out
    assert "not assessable" not in log and "low-material regime" not in log
    assert not prepared.paths.output.exists()


def test_match_manifest_ignores_reference_vcf_and_optional_recombination_only():
    base = {
        "schema": 1,
        "contigs": ["c1"],
        "source": {"kind": "vcf", "identity": "abc", "reference_vcf": "/a/cohort.vcf.gz"},
        "parameters": {"evidence": {"x": 1}, "recombination": {"min_span": 10}},
    }
    moved = {
        **base,
        "source": {**base["source"], "reference_vcf": "/b/other/cohort.vcf.gz"},
    }
    _match_manifest(moved, base)  # path provenance alone never breaks manifest compatibility

    changed_science = {**base, "parameters": {**base["parameters"], "evidence": {"x": 2}}}
    with pytest.raises(SettingsError, match="initialized manifest"):
        _match_manifest(changed_science, base)

    changed_rc = {**base, "parameters": {**base["parameters"], "recombination": {"min_span": 20}}}
    with pytest.raises(SettingsError, match="initialized manifest"):
        _match_manifest(changed_rc, base, recombination=False)
    _match_manifest(changed_rc, base, recombination=True)
    with pytest.raises(SettingsError, match="initialized manifest"):
        _match_manifest(changed_science, base, recombination=True)


def test_error_report_writes_atomic_json_traceback(tmp_path):
    args = argparse.Namespace(command="run", output=tmp_path / "run_out")
    try:
        raise RuntimeError("boom-detail")
    except RuntimeError as error:
        report_path = error_report(error, args)
    assert report_path.parent == tmp_path / "run_out" / "logs"
    data = json.loads(report_path.read_text())
    assert data["command"] == "run"
    assert data["type"] == "RuntimeError"
    assert data["message"] == "boom-detail"
    assert "RuntimeError: boom-detail" in data["traceback"]


def test_check_run_fails_fast_before_creating_outputs_or_doing_work(tmp_path):
    code = """
        import json
        from pathlib import Path
        from haplotype_reconstruction.core.errors import InputError, ResourceError, SettingsError
        from haplotype_reconstruction.engine.runtime import affinity_cpus
        from haplotype_reconstruction.interface.run import check_run
        from haplotype_reconstruction.interface.settings.load import load_settings
        from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
        from haplotype_reconstruction.store.store import LAYOUT_KEY

        root = Path.cwd()
        outcomes = {}

        # 1. Missing VCF fails with InputError and leaves output directory absent.
        out1 = root / "out_missing_vcf"
        cfg1 = root / "c1.toml"
        cfg1.write_text(f'''
            version = 4
            [run]
            output = "{out1}"
            [input]
            kind = "vcf"
            vcf = "{root / 'absent.vcf.gz'}"
            contigs = ["c1"]
            [execution]
            cores = 1
        ''')
        try:
            check_run(load_settings(cfg1))
        except InputError as err:
            outcomes["missing_vcf"] = (type(err).__name__, out1.exists())

        # 2. Cores above affinity fail with ResourceError before opening source.
        out2 = root / "out_bad_cores"
        cfg2 = root / "c2.toml"
        cfg2.write_text(f'''
            version = 4
            [run]
            output = "{out2}"
            [input]
            kind = "vcf"
            vcf = "{root / 'absent.vcf.gz'}"
            contigs = ["c1"]
            [execution]
            cores = {affinity_cpus() + 5}
        ''')
        try:
            check_run(load_settings(cfg2))
        except ResourceError as err:
            outcomes["bad_cores"] = (type(err).__name__, out2.exists())

        # 3. Wrong-release checkpoint layout fails with CheckpointMismatch before reading source.
        out3 = root / "out_bad_layout"
        CheckpointFile(out3 / "checkpoints" / "run.ckpt", kind="run").put(LAYOUT_KEY, {"release": "0.0.1"})
        cfg3 = root / "c3.toml"
        cfg3.write_text(f'''
            version = 4
            [run]
            output = "{out3}"
            [input]
            kind = "vcf"
            vcf = "{root / 'absent.vcf.gz'}"
            contigs = ["c1"]
            [execution]
            cores = 1
        ''')
        try:
            check_run(load_settings(cfg3))
        except CheckpointMismatch as err:
            outcomes["bad_layout"] = (type(err).__name__, "0.0.1" in str(err))

        # 4. reuse_records on an absent checkpoint directory fails with SettingsError.
        out4 = root / "out_reuse"
        cfg4 = root / "c4.toml"
        cfg4.write_text(f'''
            version = 4
            [run]
            output = "{out4}"
            [input]
            kind = "vcf"
            vcf = "{root / 'absent.vcf.gz'}"
            contigs = ["c1"]
            [execution]
            cores = 1
            reuse_records = ["evidence"]
        ''')
        try:
            check_run(load_settings(cfg4))
        except SettingsError as err:
            outcomes["reuse_missing"] = (type(err).__name__, "reuse_records" in str(err))

        # 5. Valid simulation settings pass check_run without creating outputs,
        #    and refuse uninitialized non-init/run commands and bad contig selections.
        out5 = root / "out_sim"
        from haplotype_reconstruction.interface.example import create_example
        example = create_example(root / "example", seed=17, contigs=2, length_bp=2_000_000, sites=100)
        sim = load_settings(example, options={"run": {"output": str(out5)}, "execution": {"cores": 1}})
        prepared = check_run(sim, command="init")
        outcomes["sim_init_ok"] = (
            prepared.cores == 1
            and prepared.manifest is None
            and prepared.analysis.included == ("chr1", "chr2")
            and not out5.exists()
        )
        try:
            check_run(sim, command="relatedness")
        except SettingsError as err:
            outcomes["uninit_step"] = (type(err).__name__, "initialized" in str(err))
        try:
            check_run(sim, command="run", contigs=("chr1", "chr1"))
        except SettingsError as err:
            outcomes["dup_contigs"] = type(err).__name__
        try:
            check_run(sim, command="run", contigs=("chr9",))
        except SettingsError as err:
            outcomes["unknown_contig"] = type(err).__name__

        print("RESULT " + json.dumps(outcomes))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=60))
    assert out["missing_vcf"] == ["InputError", False]
    assert out["bad_cores"] == ["ResourceError", False]
    assert out["bad_layout"] == ["CheckpointMismatch", True]
    assert out["reuse_missing"] == ["SettingsError", True]
    assert out["sim_init_ok"] is True
    assert out["uninit_step"] == ["SettingsError", True]
    assert out["dup_contigs"] == "SettingsError"
    assert out["unknown_contig"] == "SettingsError"
