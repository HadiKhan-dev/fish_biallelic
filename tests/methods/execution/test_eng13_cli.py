"""eng-13: command-line commands and option mapping.

Spec (docs/methods/execution.md#eng-13): commands are exposed through one parser and schema, run and workflow
steps select the shared graph; standalone export consumes released records; recombination consumes bound phase and
edge products and refuses conflicting mapped settings; status inspects checked publication state; the command
reference is generated from the parser declarations (help and documentation share one source). The parser
imports no numerical code; typed failures map to stable exit codes.
"""

import pytest

from haplotype_reconstruction.interface.cli import build_parser, main, run_options
from tests.methods.execution._builders import fresh_python, result_of

pytestmark = pytest.mark.method_unit("eng-13")

WORKFLOW = {"run", "init", "evidence", "relatedness", "reconstruct", "calibrate", "pedigree", "phase", "report"}
OTHERS = {"status", "recombination", "evaluate", "observations", "export", "example", "copy"}


def _subcommands():
    import argparse

    parser = build_parser()
    sub = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    return sub.choices


def test_one_parser_exposes_every_command():
    assert set(_subcommands()) == WORKFLOW | OTHERS


@pytest.mark.parametrize("command", sorted(WORKFLOW))
def test_workflow_steps_share_the_run_options(command):
    extra = ["--contig", "c1"] if command in {"evidence", "reconstruct", "phase"} else []
    args = build_parser().parse_args([command, "c.toml", "--cores", "3", "--serial", "--set", "a.b=1", *extra])
    assert args.cores == 3 and args.serial is True and args.overrides == ["a.b=1"]


@pytest.mark.parametrize("command", ["evidence", "reconstruct", "phase"])
def test_scatter_steps_require_a_contig(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args([command, "c.toml"])
    assert exit_info.value.code == 2


def test_run_flags_map_to_settings_sections():
    args = build_parser().parse_args(
        ["run", "c.toml", "--vcf", "x.vcf.gz", "--cores", "4", "--memory-limit", "2G", "--contigs", "a", "b",
         "--stop-after", "painting", "--max-contigs", "1", "--contig-lanes", "2", "--rate-estimate", "adopt"]
    )
    options = run_options(args)
    assert options["input"] == {"kind": "vcf", "vcf": "x.vcf.gz", "contigs": ["a", "b"]}
    assert options["execution"] == {"cores": 4, "memory_limit": "2G", "max_contigs": 1, "contig_lanes": 2}
    assert options["run"] == {"stop_after": "painting"}
    assert options["genetic_map"] == {"rate_estimate": "adopt"}
    # Absent flags add nothing: the configuration and its defaults stay in force.
    assert run_options(build_parser().parse_args(["run", "c.toml"])) == {}


def test_settings_errors_exit_with_code_two(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["run", "--set", "nonsense.key=1"]) == 2
    assert "haplotypes run:" in capsys.readouterr().err


def test_recombination_refuses_settings_outside_its_section(tmp_path, capsys):
    # Refused before any run folder is read: the alias maps only recombination.* settings.
    code = main(["recombination", str(tmp_path / "absent-run"), "--set", "quality.read_calibration=false"])
    assert code == 2
    assert "recombination accepts only --set recombination.KEY=VALUE" in capsys.readouterr().err


def test_export_has_no_source_option():
    # Standalone export consumes released records: it takes no VCF or configuration input.
    export = _subcommands()["export"]
    options = {option for action in export._actions for option in action.option_strings}
    assert not options & {"--vcf", "--preset", "--set"}


def test_parser_imports_no_numerical_code(tmp_path):
    code = """
        import json, sys
        from haplotype_reconstruction.interface.cli import build_parser
        build_parser().parse_args(["run", "c.toml", "--cores", "2"])
        print("RESULT " + json.dumps(sorted(m for m in ("numpy", "numba", "scipy", "blosc2") if m in sys.modules)))
    """
    assert result_of(fresh_python(code, tmp_path, timeout=60)) == []


def test_command_reference_is_generated_from_the_parser(tmp_path):
    code = """
        import json, sys
        from pathlib import Path
        root = Path(sys.argv[1])
        sys.path.insert(0, str(root / "docs"))
        import generate_references
        current = (root / "docs" / "reference" / "commands.md").read_text()
        print("RESULT " + json.dumps(generate_references.render_commands() == current))
    """
    from tests.methods.execution._builders import ROOT

    assert result_of(fresh_python(code, tmp_path, str(ROOT), timeout=60)) is True
