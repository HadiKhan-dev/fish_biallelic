"""eng-02: fail-fast pre-run checks and run preparation.

Spec (docs/methods/execution.md#eng-02, interface/run.py, stages/graph.py): resolve cores within process
affinity, validate source/sample/contig requirements, resolve parameters and maps, and check checkpoint
layout before work. A full run checks configured-contig reach before pedigree later checks informative
reach. Bind one resolved run configuration and realised simulation seed. Invalid user input fails at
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
    _run_checks,
    error_report,
    memory_limit,
    resolve_cores,
    run_paths,
)
from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.science.pedigree.material_parameters import MaterialParameters
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters
from haplotype_reconstruction.stages.graph import run_checks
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


def test_configured_material_run_checks_exact_boundaries():
    # Custom distinct thresholds exercise all three warning bands and exact boundary equality.
    params = PedigreeParameters(
        material=MaterialParameters(assessable_morgans=4.0, standard_morgans=10.0, tier_a_morgans=15.0)
    )
    # Below assessable: not assessable.
    w_low = run_checks(("c1",), genome_wide=True, parameters=params, configured_morgans=3.99, rate=" (5 cM/Mb rate)")
    assert len(w_low) == 1 and "not assessable" in w_low[0] and "5 cM/Mb rate" in w_low[0]

    # Exact equality at assessable enters the low-material resampling band, not "not assessable".
    w_at_assess = run_checks(("c1",), genome_wide=True, parameters=params, configured_morgans=4.0)
    assert len(w_at_assess) == 1 and "low-material resampling" in w_at_assess[0]

    # Below standard: low-material resampling.
    w_mid = run_checks(("c1",), genome_wide=True, parameters=params, configured_morgans=9.99)
    assert len(w_mid) == 1 and "low-material resampling" in w_mid[0]

    # Exact equality at standard enters Tier A band when tier_a > standard.
    w_at_std = run_checks(("c1",), genome_wide=True, parameters=params, configured_morgans=10.0)
    assert len(w_at_std) == 1 and "Tier A is not assessed" in w_at_std[0]

    # At or above tier_a: no warning.
    assert run_checks(("c1",), genome_wide=True, parameters=params, configured_morgans=15.0) == ()
    assert run_checks(("c1",), genome_wide=True, parameters=params, configured_morgans=20.0) == ()

    # Non-genome-wide or unknown configured material emits no warning.
    assert run_checks(("c1",), genome_wide=False, parameters=params, configured_morgans=0.5) == ()
    assert run_checks(("c1",), genome_wide=True, parameters=params, configured_morgans=None) == ()

    with pytest.raises(SettingsError, match="pedigree parameters"):
        run_checks(("c1",), genome_wide=True, parameters=None, configured_morgans=2.0)


def test_run_checks_wrapper_suppresses_warnings_on_non_genome_wide_cuts(tmp_path):
    from haplotype_reconstruction.contracts.contigs import AnalysisContigs
    from haplotype_reconstruction.stages.configure import configure, genetic_maps

    settings = _load_vcf_settings(tmp_path)
    params = configure(settings)
    maps = genetic_maps(settings)
    analysis = AnalysisContigs(("c1", "c2"))

    class _StubSource:
        kind = "vcf"

        class header:
            lengths = {"c1": 10_000_000, "c2": 10_000_000}  # 20 Mb * 5 cM/Mb = 1.0 Morgan (< 5 M)

    assert len(_run_checks(settings, params, "run", analysis, _StubSource(), maps)) == 1
    assert len(_run_checks(settings, params, "pedigree", analysis, _StubSource(), maps)) == 1
    # Scatter commands, stop_after and max_contigs are not full genome-wide pedigree runs.
    assert _run_checks(settings, params, "reconstruct", analysis, _StubSource(), maps) == ()
    stopped = replace(settings, run=replace(settings.run, stop_after="painting"))
    assert _run_checks(stopped, params, "run", analysis, _StubSource(), maps) == ()
    capped = replace(settings, execution=replace(settings.execution, max_contigs=1))
    assert _run_checks(capped, params, "run", analysis, _StubSource(), maps) == ()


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

        # 5. Valid simulation settings pass check_run without creating outputs, check reach warning,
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
