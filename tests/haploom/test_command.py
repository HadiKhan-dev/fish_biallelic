"""Check the checkout command and the module entry point on public inputs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from haploom import transmission

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "docs/examples/transmission.json"


def test_checkout_command_from_outside_checkout(tmp_path):
    run = subprocess.run(
        [ROOT / "bin/haploom", "transmission", EXAMPLE],
        cwd=tmp_path, capture_output=True, text=True, timeout=5, check=True,
    )
    result = json.loads(run.stdout)
    # Tolerance allows log-sum rounding, far below the difference between the two orientations.
    assert result["panel_probability"] == pytest.approx([0.244, 0.756], rel=1e-9, abs=1e-10)
    assert result["change_probability"] == pytest.approx([0.1], rel=1e-9, abs=1e-10)


def test_impossible_with_the_given_prior(tmp_path):
    data = dict(
        panels=[[[0, 0], [1, 1]], [[0, 1], [1, 0]]],
        intervals_morgans=[0],
        likelihoods=[[[1, 0], [0, 1]]],
        prior=[1, 0],
    )
    with pytest.raises(ValueError, match="impossible"):
        transmission(**data)
    source = tmp_path / "plateau.json"
    source.write_text(json.dumps(data))
    run = subprocess.run(
        [sys.executable, "-m", "haploom", "transmission", source],
        cwd=ROOT, capture_output=True, text=True, timeout=5,
    )
    assert run.returncode == 2
    assert not run.stdout and "impossible" in run.stderr


def test_zero_prior_does_not_erase_a_possible_conditional():
    data = json.loads(EXAMPLE.read_text())
    data["prior"] = [1, 0]
    result = transmission(**data)
    # Allow rounding in the log recursion, far below the distinction between 0 and 1/42.
    assert result.conditional_change[1] == pytest.approx((1 / 42,), rel=1e-9, abs=1e-10)
    assert result.change_probability == pytest.approx((41 / 122,), rel=1e-9, abs=1e-10)


def test_diploid_three_block_command(tmp_path):
    source = ROOT / "docs/examples/continuity.json"
    run = subprocess.run(
        [ROOT / "bin/haploom", "continuity", source],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    # The second sample gives equal support. Only the first contributes to the odds.
    assert json.loads(run.stdout)["panel_probability"] == pytest.approx(
        [1681 / 1762, 81 / 1762], rel=1e-9, abs=1e-10
    )
    bad = json.loads(source.read_text())
    bad["likelihoods"][0][0][0][0] = -1
    invalid = tmp_path / "negative.json"
    invalid.write_text(json.dumps(bad))
    run = subprocess.run(
        [ROOT / "bin/haploom", "continuity", invalid],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 2 and not run.stdout and "nonnegative" in run.stderr


@pytest.mark.parametrize("command,document", [
    ("transmission", '{"panels":[[[0,0],[0,0]],[[1,1],[1,1]]],"intervals_morgans":[0e-400],'
                     '"likelihoods":[[[1e-200,1e-400],[1e-200,1]]],"prior":[1,1]}'),
    ("continuity", '{"panels":[[[0,0]],[[1,1]]],"reset":[0e-400],'
                   '"likelihoods":[[[[1e-200,0],[0,1e-400]]],[[[1e-200,0],[0,1]]]],"prior":[1,1]}'),
])
def test_command_cannot_silently_turn_a_tie_into_exclusion(tmp_path, command, document):
    # Both hypotheses have weight 1e-400. A float parser can erase one
    # directly while the other remains possible as two factors of 1e-200.
    source = tmp_path / "tiny.json"
    source.write_text(document)
    run = subprocess.run(
        [ROOT / "bin/haploom", command, source],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 2 and not run.stdout and "too small" in run.stderr
    # Rescale the first observation by 1e200, retaining its explicit zero gap.
    source.write_text(document.replace("1e-200", "1", 1).replace("1e-400", "1e-200"))
    run = subprocess.run(
        [ROOT / "bin/haploom", command, source],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    # Allow log reduction rounding, far below a change of support.
    assert json.loads(run.stdout)["panel_probability"] == pytest.approx([0.5, 0.5], rel=1e-9, abs=1e-10)


def test_quoted_likelihood_cannot_bypass_numeric_input_check(tmp_path):
    source = tmp_path / "quoted.json"
    source.write_text('{"panels":[[[0]]],"likelihoods":[[[["1e-400"]]]],"prior":[1],"reset":[]}')
    run = subprocess.run(
        [ROOT / "bin/haploom", "continuity", source],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 2 and not run.stdout and "JSON numbers" in run.stderr


def test_parents_command_keeps_unconditional_pair_support(tmp_path):
    source = ROOT / "docs/examples/parents.json"
    run = subprocess.run(
        [ROOT / "bin/haploom", "parents", source],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    result = json.loads(run.stdout)
    # Rounding tolerance is small compared with the 0.2 versus 0.5
    # distinction between joint and count-conditional probabilities.
    tol = dict(rel=1e-9, abs=1e-10)
    assert result["count_probability"] == pytest.approx([0.3, 0.3, 0.4], **tol)
    assert result["single_probability"] == pytest.approx([0.075] * 4, **tol)
    assert result["presence_probability"] == pytest.approx([0.275] * 4, **tol)
    assert result["pair_probability"] == pytest.approx([0, 0.2, 0, 0], **tol)
    data = json.loads(source.read_text())
    data["likelihood"][0][1] = 0
    invalid = tmp_path / "one_order.json"
    invalid.write_text(json.dumps(data))
    run = subprocess.run(
        [ROOT / "bin/haploom", "parents", invalid],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 2 and not run.stdout and "symmetric" in run.stderr


def test_parent_command_preserves_relative_likelihoods_and_anchor(tmp_path):
    # Prior odds 1:2:3 for the three counts. Candidate 2 is the fair donor.
    # After multiplying by 288 the count, single, and pair weights below
    # are integers. Treating every positive likelihood as one changes them.
    data = dict(likelihood=[[1, 2], [2, 0]], gametes=[[1, 0], [0, 1], [1, 1]],
                population=[3, 1], count_prior=[1, 2, 3], anchor=2)
    source = tmp_path / "weighted.json"
    source.write_text(json.dumps(data))
    run = subprocess.run(
        [ROOT / "bin/haploom", "parents", source],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    observed = json.loads(run.stdout)
    for field, numerators in (
        ("count_probability", [63, 132, 216]),
        ("single_probability", [40, 48, 44]),
        ("presence_probability", [208, 192, 164]),
        ("pair_probability", [72, 48, 0]),
    ):
        # Allow rounding in the log reductions, well below one part in 411.
        assert observed[field] == pytest.approx([n / 411 for n in numerators], rel=1e-9, abs=1e-10)


def test_score_command_reports_missing_truth_links_and_bridge(tmp_path):
    run = subprocess.run(
        [ROOT / "bin/haploom", "score", ROOT / "docs/examples/score.json"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    result = json.loads(run.stdout)
    # Sum the missing and wrong cells. Allow arithmetic rounding far below either term.
    assert result.pop("genotype_brier_sum") == pytest.approx(3 / 8 + 18 / 25, rel=1e-9, abs=1e-10)
    assert result == dict(
        genotypes=5, called_genotypes=4, missing_genotypes=1, genotype_errors=1,
        truth_hets=4, correct_hets=3, phased_hets=3, scored_sets=1, phase_site_errors=1,
        truth_pairs=3, covered_pairs=1, pair_switches=0, comparisons=2, switches=1,
    )


def test_simulate_command_separates_observations_and_truth(tmp_path):
    source = ROOT / "docs/examples/cross.json"
    truth_file = tmp_path / "truth.json"
    command = [ROOT / "bin/haploom", "simulate", source, "--truth", truth_file]
    run = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True)
    measured = json.loads(run.stdout)
    assert set(measured) == {"contig", "samples", "positions_bp", "ad"}
    assert measured["samples"] == ["lake-7", "lake-4", "lake-9"]
    assert measured["positions_bp"] == [10, 20, 250, 1250]
    assert measured["ad"][1] == [[0, 0]] * 4
    hidden = truth_file.read_text()
    truth = json.loads(hidden)
    assert truth["intervals_morgans"] == json.loads(source.read_text())["intervals_morgans"]  # Input copy.
    assert truth["individuals"] == ["P", "Q", "H", "S", "C"]
    assert truth["observed_rows"] == [4, 0, 3]
    assert truth["parents"] == [["P", "Q"], ["P", "Q"], ["H", "S"]]
    # Refuse to publish new observations alongside an old truth file.
    retry = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert retry.returncode == 2 and not retry.stdout and truth_file.read_text() == hidden


def test_simulation_command_rejects_duplicate_founder_before_publication(tmp_path):
    data = (ROOT / "docs/examples/cross.json").read_text()
    source, output = tmp_path / "cross.json", tmp_path / "truth.json"
    source.write_text(data.replace('"P":', '"P": [], "P":', 1))
    run = subprocess.run(
        [ROOT / "bin/haploom", "simulate", source, "--truth", output],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 2 and not run.stdout and "duplicate" in run.stderr
    assert not output.exists()


def test_simulation_flag_is_not_a_morgan(tmp_path):
    data = json.loads((ROOT / "docs/examples/cross.json").read_text())
    data["intervals_morgans"][0] = True
    source, output = tmp_path / "cross.json", tmp_path / "truth.json"
    source.write_text(json.dumps(data))
    run = subprocess.run(
        [ROOT / "bin/haploom", "simulate", source, "--truth", output],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 2 and not run.stdout and not output.exists()


def test_map_command_exposes_uncovered_lengths_and_preserves_zero(tmp_path):
    example = ROOT / "docs/examples"
    command = [ROOT / "bin/haploom", "map", example / "markers.json"]
    run = subprocess.run(
        [*command, "--map-file", example / "knots.tsv"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    mapped = json.loads(run.stdout)
    # Allow interpolation rounding far below one bp of the supplied slope.
    assert mapped["intervals_morgans"] == pytest.approx([.04, .02, 0, 0, .03, .10, .02], rel=1e-9, abs=1e-10)
    assert mapped["fallback_bp"] == [800000, 0, 0, 0, 0, 400000, 800000]
    unmapped = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True)
    assert sum(json.loads(unmapped.stdout)["fallback_bp"]) == 9_000_000


@pytest.mark.parametrize("suffix", [".vcf", ".bcf"])
def test_simulated_file_and_working_map_command(tmp_path, suffix):
    import gzip

    examples = ROOT / "docs/examples"
    truth, public = tmp_path / "truth.json", tmp_path / ("cross" + suffix)
    run = subprocess.run(
        [ROOT / "bin/haploom", "simulate", examples / "cross.json", "--truth", truth, "--variants", public],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    assert not run.stdout
    # Generating gaps are exact copies of the design, distinct from the inspection map.
    assert json.loads(truth.read_text())["intervals_morgans"] == json.loads(
        (examples / "cross.json").read_text()
    )["intervals_morgans"]
    # A second decoder might silently normalize duplicate header lines.
    if suffix == ".bcf":
        binary = gzip.decompress(public.read_bytes())
        assert binary.startswith(b"BCF\x02\x02")
        header = binary[9:9 + int.from_bytes(binary[5:9], "little")]
    else:
        header = public.read_bytes().split(b"#CHROM")[0]
    assert header.startswith(b"##fileformat=VCFv4.2\n") and header.count(b"##fileformat=") == 1
    run = subprocess.run(
        [ROOT / "bin/haploom", "inspect", public, "--map-file", examples / "cross-map.tsv",
         "--fallback-cm-per-mb", "2.5", "--contigs", "chr1"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    result = json.loads(run.stdout)
    assert result["samples"] == ["lake-7", "lake-4", "lake-9"]
    # 3 cM inside the supplied knots and 500 more bp at 2.5 cM/Mb.
    # Allow binary64 rounding far below a one-base map displacement.
    assert result["contigs"] == {"chr1": dict(
        sites=4, missing_pairs=0, partial_pairs=0, zero_pairs=4, zero_intervals=1, fallback_bp=500,
        span_morgans=pytest.approx(0.0300125, rel=1e-9, abs=1e-10),
    )}


@pytest.mark.parametrize("occupied", ["truth", "variants", "same"])
def test_variant_simulation_does_not_mix_old_and_new_files(tmp_path, capsys, occupied):
    from haploom.__main__ import main

    truth = tmp_path / "truth.json"
    public = tmp_path / "out.bcf"
    if occupied == "same":
        truth = public
    else:
        (truth if occupied == "truth" else public).write_bytes(b"existing")
    with pytest.raises(SystemExit) as error:
        main(["simulate", str(ROOT / "docs/examples/cross.json"), "--truth", str(truth), "--variants", str(public)])
    assert error.value.code == 2 and not capsys.readouterr().out
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    expected = {} if occupied == "same" else {(truth if occupied == "truth" else public).name: b"existing"}
    assert files == expected


@pytest.mark.parametrize("failure", [None, "map", "contig", "AD"])
def test_inspect_exhausts_stream_and_distinguishes_missing_counts(tmp_path, capsys, failure):
    from haploom.__main__ import main

    path = tmp_path / "input.vcf"
    header = (
        '##fileformat=VCFv4.3\n##contig=<ID=x>\n##contig=<ID=y>\n'
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Depth">\n'
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tz\ta\n'
    )
    # One full tile then a continuation and a new contig. A malformed last
    # record or absent requested contig must invalidate the whole summary.
    rows = "".join(f"x\t{i}\t.\tA\tT\t.\tPASS\t.\tAD\t0,0\t.,1\n" for i in range(1, 258))
    last = "0.3,4" if failure == "AD" else "1,0"
    path.write_text(header + rows + f"y\t50\t.\tT\tG\t.\tPASS\t.\tAD\t.\t{last}\n")
    args = ["inspect", str(path), "--fallback-cm-per-mb", "1"]
    if failure == "map":
        args += ["--map-file", str(ROOT / "docs/examples/cross-map.tsv")]
    if failure == "contig":
        args += ["--contigs", "z", "x", "absent"]
    if failure:
        with pytest.raises(SystemExit) as error:
            main(args)
        capture = capsys.readouterr()
        assert error.value.code == 2 and not capture.out and "Traceback" not in capture.err
        if failure == "contig":
            assert "z, absent" in capture.err
        return
    assert main([*args, "--contigs", "y", "x"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["samples"] == ["z", "a"]
    assert list(result["contigs"]) == ["x", "y"]
    # The last bp crosses the tile boundary. Allow rounding much smaller than 1 bp.
    assert result["contigs"]["x"] == dict(
        sites=257, missing_pairs=0, partial_pairs=257, zero_pairs=257, fallback_bp=256,
        span_morgans=pytest.approx(256e-8, rel=1e-9, abs=1e-10), zero_intervals=0,
    )
    assert result["contigs"]["y"]["missing_pairs"] == 1
    assert result["contigs"]["y"]["fallback_bp"] == 0
