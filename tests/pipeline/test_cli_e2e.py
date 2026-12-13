"""Real end-to-end CLI workflows executed without mocks (B-121).

Exercises the five CLI workflows masked by mocked handlers in ``tests/platform/test_cli_contracts.py``:
1. ``haplotypes recombination`` (fresh recomputation with ``--order-breakpoints``, resume/republish, rebind refusal).
2. ``haplotypes export`` (VCF + tabix, BCF + CSI, ``--products tracks``, ``--full-length`` vs ``--no-full-length``).
3. ``haplotypes evaluate`` (``--truth`` bound observation sidecar + ``--output``, rejection controls, simulation subset).
4. Granular staged commands (``status``, read-only ``report``, ``calibrate --list-fits``, ``pedigree --stage``,
   ``phase --contig``, and a fresh ``example`` -> ``init`` -> ``evidence`` -> ``relatedness`` chain).
5. ``haplotypes run`` CLI flags (``--output``, ``--checkpoints``, ``--cores``, ``--contig-lanes``, ``--scratch``,
   ``--stop-after``, ``--contigs``, ``--serial``, ``--max-contigs``, ``--set``, and automatic resume).

Shared cached runs returned by ``run_path(...)`` are NEVER modified: mutating commands always operate on a copy in
``tmp_path``, and read-only commands verify before/after filesystem snapshots of the shared directory.

Commands that start the engine runtime / forkserver execute in fresh CLI subprocesses (``python -P -m
haplotype_reconstruction``) in their own session so they verify the real entry point and numerical bootstrap without
polluting pytest-xdist workers (see ``tests/methods/execution/_builders.py``).
"""

from __future__ import annotations

import csv
import functools
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from support import kernel_cache, runs

from haplotype_reconstruction.core.release import writer_release
from haplotype_reconstruction.interface import cli
from haplotype_reconstruction.interface.api import open_results
from haplotype_reconstruction.stages.recombination.records import ANALYSIS_KEYS as RECOMBINATION_KEYS
from haplotype_reconstruction.store import identity
from haplotype_reconstruction.store.container import CheckpointFile, forget_index

_FILTER_RE = re.compile(r"^(PASS|r[1-5](;r[1-5])*)$")
_REMOVED_FILTER_RE = re.compile(r"^r[1-5](;r[1-5])*$")
_EVALUATION_CSVS = (
    "chromosomes.csv",
    "phase_groups.csv",
    "founders.csv",
    "founder_components.csv",
    "founder_matches.csv",
)
_RECOMBINATION_CSVS = (
    "summary.csv",
    "map.csv",
    "crossovers.csv",
    "meioses.csv",
    "coverage.csv",
    "junctions.csv",
    "junction_members.csv",
)


@pytest.fixture(autouse=True)
def _restore_identity_state(monkeypatch):
    """Restore process-global store identity state after any in-process ``cli.main`` invocation."""
    monkeypatch.setattr(identity, "_SOURCES_FIXED", identity._SOURCES_FIXED)
    monkeypatch.setattr(identity, "_PINNED", dict(identity._PINNED))
    monkeypatch.setattr(identity, "_PIN_GENERATION", identity._PIN_GENERATION)


def _strict_json_loads(text: str):
    """Parse JSON while rejecting non-RFC-8259 NaN/Infinity tokens."""

    def _reject(token: str):
        raise ValueError(f"Non-RFC 8259 JSON token: {token}")

    return json.loads(text, parse_constant=_reject)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    """Record ``{relative_posix: (size, mtime_ns)}`` for every file under ``root``."""
    return {
        path.relative_to(root).as_posix(): (stat.st_size, stat.st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        for stat in (path.stat(),)
    }


def _copy_run(source: Path, destination: Path) -> Path:
    """Copy a completed run directory into ``tmp_path`` so shared cached runs are never mutated."""
    shutil.copytree(source, destination)
    return destination


@functools.cache
def _shared_kernel_cache() -> str:
    """Resolve the suite's per-host shared Numba kernel cache when running pytest directly without ``run_suite.py``."""
    return str(kernel_cache.cache_dir_for_host())


def _coerce_text(chunk: str | bytes | None) -> str:
    """Normalize TimeoutExpired partial stdout/stderr payloads to str."""
    if chunk is None:
        return ""
    return chunk.decode("utf-8", "replace") if isinstance(chunk, bytes) else chunk


def _run_cli(
    argv: Sequence[object],
    *,
    cwd: Path,
    timeout: float = 300.0,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run ``python -P -m haplotype_reconstruction ...`` in an isolated session with clean thread env."""
    env = {key: value for key, value in os.environ.items() if key not in runs._THREAD_VARIABLES}
    env.update(
        PYTHONPATH=str(runs.ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        NUMBA_DISABLE_INTEL_SVML="1",
        NUMBA_THREADING_LAYER="omp",
        OMP_WAIT_POLICY="PASSIVE",
    )
    suite_cache = os.environ.get("HR_SUITE_KERNEL_CACHE") or os.environ.get("NUMBA_CACHE_DIR")
    env["NUMBA_CACHE_DIR"] = suite_cache or _shared_kernel_cache()
    command = [sys.executable, "-P", "-m", "haplotype_reconstruction", *map(str, argv)]
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        runs._terminate_group(process, grace=runs.DEFAULT_GRACE_SECONDS)
        try:
            stdout, stderr = process.communicate(timeout=5.0)
        except subprocess.TimeoutExpired as drain_exc:
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
            stdout = _coerce_text(drain_exc.output if drain_exc.output is not None else exc.output)
            stderr = (
                _coerce_text(drain_exc.stderr if drain_exc.stderr is not None else exc.stderr)
                + "\n<output pipes remained open after SIGKILL>"
            )
        raise AssertionError(
            f"CLI command timed out after {timeout}s: {' '.join(map(str, argv))}\n"
            f"STDOUT:\n{stdout[-2000:]}\nSTDERR:\n{stderr[-4000:]}"
        ) from None
    except BaseException:
        if process.poll() is None:
            runs._terminate_group(process, grace=runs.DEFAULT_GRACE_SECONDS)
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
        raise
    completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if check and completed.returncode != 0:
        raise AssertionError(
            f"CLI command exited {completed.returncode}: {' '.join(map(str, argv))}\n"
            f"STDOUT:\n{completed.stdout[-2000:]}\nSTDERR:\n{completed.stderr[-4000:]}"
        )
    return completed


def _strip_recombination_records(run_dir: Path, contigs: Sequence[str]) -> None:
    """Rebuild copied contig checkpoints without recombination records so ``recombination`` computes fresh."""
    removed = set(RECOMBINATION_KEYS)
    contigs_dir = run_dir / "checkpoints" / "contigs"
    for contig in contigs:
        target = contigs_dir / f"{contig}.ckpt"
        staging = contigs_dir / f"{contig}.ckpt.rebuilt"
        source = CheckpointFile(target, kind="contig", name=contig)
        kept = [(key, source.get(key)) for key in source.keys() if key not in removed]
        rebuilt = CheckpointFile(staging, kind="contig", name=contig)
        if kept:
            rebuilt.put_many(kept)
        os.replace(staging, target)
        Path(f"{target}.index.json").unlink(missing_ok=True)
        Path(f"{staging}.index.json").unlink(missing_ok=True)
        forget_index(target)
        forget_index(staging)
    shutil.rmtree(run_dir / "recombination", ignore_errors=True)
    (run_dir / ".report_receipts" / "recombination.json").unlink(missing_ok=True)
    (run_dir / "checkpoints" / "markers" / "recombination.done").unlink(missing_ok=True)


def _invocation_records(run_dir: Path) -> list[dict]:
    """Read invocation JSON records in chronological filename order."""
    return [json.loads(path.read_text()) for path in sorted((run_dir / "run_records").glob("*.json"))]


# ----------------------------------------------------------------------------------------------------------------------
# 1. haplotypes recombination


@pytest.mark.cli_command("recombination")
def test_cli_recombination_recomputes_with_breakpoints_resumes_and_refuses_rebind(run_path, tmp_path):
    """Real ``haplotypes recombination``: fresh breakpoint computation, resume/republish, and rebind refusal."""
    copied = _copy_run(run_path("equiv") / "run", tmp_path / "run")
    contigs = ("chr1", "chr2", "chr3")

    # Choose a closed bp interval inside chr1's released phase sites so masking is guaranteed.
    phase_positions = open_results(copied).phase("chr1").positions
    lo_bp = int(phase_positions[len(phase_positions) // 3])
    hi_bp = int(phase_positions[len(phase_positions) // 2])
    assert lo_bp < hi_bp

    bp_tsv = tmp_path / "breakpoints.tsv"
    bp_tsv.write_text(f"chrom\tstart\tend\treason\nchr1\t{lo_bp}\t{hi_bp}\tassembly_gap\n")

    _strip_recombination_records(copied, contigs)
    assert not (copied / "recombination").exists()

    # Fresh recomputation with --order-breakpoints.
    _run_cli(["recombination", copied, "--order-breakpoints", bp_tsv, "--cores", 1], cwd=tmp_path, check=True)

    recomb_dir = copied / "recombination"
    for name in _RECOMBINATION_CSVS:
        assert (recomb_dir / name).is_file(), f"missing {name}"
        assert (recomb_dir / name).stat().st_size > 0, f"empty {name}"
    pdf_path = recomb_dir / "maps.pdf"
    assert pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF")

    with (recomb_dir / "summary.csv").open(newline="") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert [row["contig"] for row in summary_rows] == list(contigs)
    by_contig = {row["contig"]: row for row in summary_rows}
    assert int(by_contig["chr1"]["order_breakpoints"]) == 1
    masked_chr1 = int(by_contig["chr1"]["order_breakpoint_masked_sites"])
    assert masked_chr1 > 0
    for other in ("chr2", "chr3"):
        assert int(by_contig[other]["order_breakpoints"]) == 0
        assert int(by_contig[other]["order_breakpoint_masked_sites"]) == 0

    recorded_cfg = tomllib.loads((copied / "config.toml").read_text())
    assert Path(recorded_cfg["recombination"]["order_breakpoints"]).resolve() == bp_tsv.resolve()

    # Cross-check map.csv against the published checkpoint product for chr1.
    product = open_results(copied).recombination("chr1")
    assert product is not None and product.summary.order_breakpoints == 1
    assert product.summary.order_breakpoint_masked_sites == masked_chr1
    with (recomb_dir / "map.csv").open(newline="") as handle:
        chr1_map_rows = [row for row in csv.DictReader(handle) if row["contig"] == "chr1"]
    assert len(chr1_map_rows) == len(product.map.rate_cM_per_Mb)
    csv_rates = np.array([float(row["rate_c_m_per_mb"]) if row["rate_c_m_per_mb"] else np.nan for row in chr1_map_rows])
    # CSV decimal formatting roundoff is far below any scientifically meaningful cM/Mb rate scale.
    np.testing.assert_allclose(csv_rates, product.map.rate_cM_per_Mb, rtol=1e-9, atol=1e-10, equal_nan=True)

    # Resume and republish tables from the already-bound checkpoints.
    saved_summary = (recomb_dir / "summary.csv").read_text()
    shutil.rmtree(recomb_dir)
    (copied / ".report_receipts" / "recombination.json").unlink(missing_ok=True)
    _run_cli(["recombination", copied, "--cores", 1], cwd=tmp_path, check=True)
    with (recomb_dir / "summary.csv").open(newline="") as handle:
        resumed_rows = list(csv.DictReader(handle))
    assert [row["contig"] for row in resumed_rows] == list(contigs)
    assert int(resumed_rows[0]["order_breakpoints"]) == 1
    assert int(resumed_rows[0]["order_breakpoint_masked_sites"]) == masked_chr1

    # Refusal of changed --order-breakpoints on an already-bound recombination root (exit 2).
    other_bp = tmp_path / "other_breakpoints.tsv"
    other_bp.write_text(f"chrom\tstart\tend\treason\nchr2\t{lo_bp}\t{hi_bp}\tassembly_gap\n")
    refused = _run_cli(["recombination", copied, "--order-breakpoints", other_bp, "--cores", 1], cwd=tmp_path)
    assert refused.returncode == 2, refused.stderr
    with (recomb_dir / "summary.csv").open(newline="") as handle:
        after_refusal = list(csv.DictReader(handle))
    assert [row["order_breakpoints"] for row in after_refusal] == ["1", "0", "0"]
    assert saved_summary.splitlines()[0] == (recomb_dir / "summary.csv").read_text().splitlines()[0]

    # Refusal of non-recombination --set override (exit 2).
    bad_set = _run_cli(["recombination", copied, "--set", "genetic_map.rate_cm_per_mb=2.0", "--cores", 1], cwd=tmp_path)
    assert bad_set.returncode == 2
    assert "recombination.KEY=VALUE" in bad_set.stderr


# ----------------------------------------------------------------------------------------------------------------------
# 2. haplotypes export


@pytest.mark.cli_command("export")
def test_cli_export_vcf_tracks_and_nonempty_guard(run_path, tmp_path):
    """Real ``haplotypes export``: VCF+tabix + founder tracks, tracks-only export, and non-empty destination guard."""
    from cyvcf2 import VCF

    copied = _copy_run(run_path("equiv") / "run", tmp_path / "run")
    reader = open_results(copied)
    dest_all = tmp_path / "export_all"

    _run_cli(
        [
            "export",
            copied,
            dest_all,
            "--products",
            "founders",
            "samples",
            "tracks",
            "--format",
            "vcf",
            "--contigs",
            "chr1",
            "chr2",
            "--cores",
            1,
        ],
        cwd=tmp_path,
        check=True,
    )

    manifest = _strict_json_loads((dest_all / "manifest.json").read_text())
    assert manifest["schema"] == "released-allele-export-v4"
    assert manifest["release"] == writer_release()
    assert manifest["format"] == "vcf"
    assert manifest["products"] == ["founders", "samples", "tracks"]
    assert [entry["contig"] for entry in manifest["contigs"]] == ["chr1", "chr2"]
    for entry in manifest["contigs"]:
        contig = entry["contig"]
        expected_files = {
            f"{contig}.founders.vcf.gz",
            f"{contig}.founders.vcf.gz.tbi",
            f"{contig}.samples.vcf.gz",
            f"{contig}.samples.vcf.gz.tbi",
            f"{contig}.tracks.csv.gz",
            "founder_identity.csv",
        }
        assert set(entry["files"]) == expected_files
        for filename in expected_files:
            assert (dest_all / filename).is_file() and (dest_all / filename).stat().st_size > 0

    # Verify VCF headers, sample order, shared site axis, and tabix index lookup.
    founders_vcf = VCF(str(dest_all / "chr1.founders.vcf.gz"))
    samples_vcf = VCF(str(dest_all / "chr1.samples.vcf.gz"))
    try:
        assert f"##haplotype_reconstruction_release={writer_release()}" in founders_vcf.raw_header.splitlines()
        assert f"##haplotype_reconstruction_release={writer_release()}" in samples_vcf.raw_header.splitlines()
        assert tuple(samples_vcf.samples) == reader.input_sample_ids
        founder_positions = [record.POS for record in founders_vcf]
        sample_positions = [record.POS for record in samples_vcf]
        assert founder_positions == sample_positions and len(founder_positions) > 0
        mid = founder_positions[len(founder_positions) // 2]
        assert [(rec.CHROM, rec.POS) for rec in samples_vcf(f"chr1:{mid}-{mid}")] == [("chr1", mid)]
    finally:
        founders_vcf.close()
        samples_vcf.close()

    # Verify gzipped founder tracks schema, alleles, and alignment with the released segments.
    with gzip.open(dest_all / "chr1.tracks.csv.gz", "rt", newline="") as handle:
        track_rows = list(csv.reader(handle))
    header, body = track_rows[0], track_rows[1:]
    assert header[:4] == ["contig", "component", "pos", "h0"]
    assert body
    release_chr1 = reader.release("chr1")
    assert release_chr1 is not None
    expected_track_rows = sum(len(segment.positions) for segment in release_chr1.segments)
    assert len(body) == expected_track_rows
    for row in body:
        assert row[0] == "chr1"
        assert int(row[1]) >= 0 and int(row[2]) > 0
        assert all(cell in {"0", "1", ".", ""} for cell in row[3:])

    # Tracks-only export produces only tracks + identity table + manifest (no VCF/BCF).
    dest_tracks = tmp_path / "export_tracks"
    _run_cli(
        ["export", copied, dest_tracks, "--products", "tracks", "--contigs", "chr1", "--cores", 1],
        cwd=tmp_path,
        check=True,
    )
    assert {path.name for path in dest_tracks.iterdir()} == {
        "chr1.tracks.csv.gz",
        "founder_identity.csv",
        "manifest.json",
    }
    with gzip.open(dest_tracks / "chr1.tracks.csv.gz", "rt", newline="") as handle:
        assert list(csv.reader(handle)) == track_rows

    # Non-empty destination must be rejected with exit code 2.
    refused = _run_cli(
        ["export", copied, dest_tracks, "--products", "tracks", "--contigs", "chr1", "--cores", 1],
        cwd=tmp_path,
    )
    assert refused.returncode == 2
    assert "new or empty" in refused.stderr


@pytest.mark.cli_command("export")
def test_cli_export_bcf_and_no_full_length_filters_removed_sites(run_path, tmp_path):
    """Real ``haplotypes export --format bcf`` with ``--full-length`` vs ``--no-full-length`` on site-QC data."""
    from cyvcf2 import VCF

    copied = _copy_run(run_path("swap") / "orig", tmp_path / "swap_orig")
    sites = open_results(copied).sites("chr1")
    assert sites is not None
    assert np.any(~sites.kept), "swap design applies site_filter=on and must remove sites on chr1"

    dest_full = tmp_path / "bcf_full"
    dest_kept = tmp_path / "bcf_kept"
    _run_cli(
        [
            "export",
            copied,
            dest_full,
            "--products",
            "founders",
            "samples",
            "--format",
            "bcf",
            "--full-length",
            "--contigs",
            "chr1",
            "--cores",
            1,
        ],
        cwd=tmp_path,
        check=True,
    )
    _run_cli(
        [
            "export",
            copied,
            dest_kept,
            "--products",
            "founders",
            "samples",
            "--format",
            "bcf",
            "--no-full-length",
            "--contigs",
            "chr1",
            "--cores",
            1,
        ],
        cwd=tmp_path,
        check=True,
    )

    for dest, expect_filters in ((dest_full, True), (dest_kept, False)):
        manifest = _strict_json_loads((dest / "manifest.json").read_text())
        assert manifest["format"] == "bcf"
        assert ("filters" in manifest) is expect_filters
        for stem in ("chr1.founders.bcf", "chr1.samples.bcf"):
            assert (dest / stem).is_file() and (dest / stem).stat().st_size > 0
            assert (dest / f"{stem}.csi").is_file() and (dest / f"{stem}.csi").stat().st_size > 0
            assert not (dest / f"{stem}.tbi").exists()

    full_vcf = VCF(str(dest_full / "chr1.samples.bcf"))
    kept_vcf = VCF(str(dest_kept / "chr1.samples.bcf"))
    try:
        full_records = [(rec.POS, rec.FILTER or "PASS", rec.genotypes) for rec in full_vcf]
        kept_records = [(rec.POS, rec.FILTER, rec.genotypes) for rec in kept_vcf]
        # CSI region query must work on BCF output.
        probe_pos = kept_records[len(kept_records) // 2][0]
        assert [(rec.CHROM, rec.POS) for rec in kept_vcf(f"chr1:{probe_pos}-{probe_pos}")] == [("chr1", probe_pos)]
    finally:
        full_vcf.close()
        kept_vcf.close()

    full_positions = np.array([pos for pos, _, _ in full_records], dtype=np.int64)
    kept_positions = np.array([pos for pos, _, _ in kept_records], dtype=np.int64)
    np.testing.assert_array_equal(full_positions, sites.positions)
    np.testing.assert_array_equal(kept_positions, sites.positions[sites.kept])
    assert len(kept_positions) < len(full_positions)

    full_filters = [flt for _, flt, _ in full_records]
    assert all(_FILTER_RE.match(flt) for flt in full_filters)
    assert any(_REMOVED_FILTER_RE.match(flt) for flt in full_filters)
    assert all(flt in (None, "PASS") for _, flt, _ in kept_records)

    # Genotypes at every kept site must agree identically between --full-length and --no-full-length.
    full_gt_by_pos = {pos: gt for pos, _, gt in full_records}
    for pos, _, gt in kept_records:
        assert gt == full_gt_by_pos[pos], f"genotype mismatch at kept position {pos}"


# ----------------------------------------------------------------------------------------------------------------------
# 3. haplotypes evaluate (--truth bound sidecar and native simulation truth)


@pytest.mark.cli_command("evaluate")
def test_cli_evaluate_with_bound_truth_and_rejection_controls(run_path, tmp_path, capsys):
    """Real ``haplotypes evaluate --truth`` on a VCF-route run, read-only guarantee, and mismatch rejection."""
    swap_base = run_path("swap")
    orig_run = swap_base / "orig"
    swapped_run = swap_base / "swap"
    truth_dir = swap_base / "obs" / "truth"

    orig_before = _snapshot_tree(orig_run)
    swapped_before = _snapshot_tree(swapped_run)
    truth_before = _snapshot_tree(truth_dir)

    # Real CLI subprocess evaluating one contig against bound truth into an explicit --output destination.
    eval_chr1 = tmp_path / "eval_chr1"
    _run_cli(
        [
            "evaluate",
            orig_run,
            "--truth",
            truth_dir,
            "--output",
            eval_chr1,
            "--stages",
            "available",
            "--contigs",
            "chr1",
            "--cores",
            1,
        ],
        cwd=tmp_path,
        check=True,
    )
    summary_chr1 = _strict_json_loads((eval_chr1 / "summary.json").read_text())
    for key in ("observation_truth", "samples", "pedigree", "chromosomes", "phase_groups", "founders", "totals"):
        assert key in summary_chr1, key
    assert [row["contig"] for row in summary_chr1["chromosomes"]] == ["chr1"]
    assert summary_chr1["chromosomes"][0].get("site_qc_removed_sites", 0) > 0
    assert summary_chr1["pedigree"]["true_edges"] > 0
    assert summary_chr1["pedigree"]["correct_edges"] > 0
    for name in _EVALUATION_CSVS:
        assert (eval_chr1 / name).is_file() and (eval_chr1 / name).stat().st_size > 0

    # In-process cli.main at --cores 1 evaluating all contigs against bound truth.
    eval_all = tmp_path / "eval_all"
    assert (
        cli.main(["evaluate", str(orig_run), "--truth", str(truth_dir), "--output", str(eval_all), "--cores", "1"])
        == 0
    )
    assert "Evaluation with bound truth completed" in capsys.readouterr().out
    summary_all = _strict_json_loads((eval_all / "summary.json").read_text())
    assert [row["contig"] for row in summary_all["chromosomes"]] == ["chr1", "chr2"]

    # Negative control 1: swapped observations fail bound-truth payload verification (exit 3, InputError).
    eval_swapped = tmp_path / "eval_swapped"
    assert (
        cli.main(
            ["evaluate", str(swapped_run), "--truth", str(truth_dir), "--output", str(eval_swapped), "--cores", "1"]
        )
        == 3
    )
    assert "different observation payload" in capsys.readouterr().err
    assert not eval_swapped.exists()

    # Negative control 2: --output without --truth is rejected (exit 2, SettingsError).
    eval_no_truth = tmp_path / "eval_no_truth"
    assert cli.main(["evaluate", str(orig_run), "--output", str(eval_no_truth), "--cores", "1"]) == 2
    assert "evaluate --output requires --truth" in capsys.readouterr().err
    assert not eval_no_truth.exists()

    # Shared cached runs and truth sidecar must remain completely untouched.
    assert _snapshot_tree(orig_run) == orig_before
    assert _snapshot_tree(swapped_run) == swapped_before
    assert _snapshot_tree(truth_dir) == truth_before


@pytest.mark.cli_command("evaluate")
def test_cli_evaluate_simulation_run_subset(run_path, tmp_path):
    """Real ``haplotypes evaluate`` on a copied native simulation run with ``--stages`` and ``--contigs``."""
    copied = _copy_run(run_path("equiv") / "run", tmp_path / "run")
    shutil.rmtree(copied / "evaluation", ignore_errors=True)

    _run_cli(
        ["evaluate", copied, "--stages", "available", "--contigs", "chr1", "chr2", "--cores", 1],
        cwd=tmp_path,
        check=True,
    )
    eval_dir = copied / "evaluation"
    summary = _strict_json_loads((eval_dir / "summary.json").read_text())
    assert summary["seed"] == 400
    assert [row["contig"] for row in summary["chromosomes"]] == ["chr1", "chr2"]
    assert summary["pedigree"]["true_edges"] > 0
    for name in _EVALUATION_CSVS:
        assert (eval_dir / name).is_file() and (eval_dir / name).stat().st_size > 0


# ----------------------------------------------------------------------------------------------------------------------
# 4. Granular staged CLI commands (status, report, calibrate, pedigree --stage, phase, example/init/evidence/relatedness)


@pytest.mark.cli_command("status")
def test_cli_status_reads_finished_run_in_process_and_subprocess(run_path, tmp_path, capsys):
    """Real ``haplotypes status`` in-process (JSON + filters) and via CLI subprocess (human text), strictly read-only."""
    equiv_run = run_path("equiv") / "run"
    before = _snapshot_tree(equiv_run)

    # Full JSON status in-process.
    assert cli.main(["status", str(equiv_run), "--json"]) == 0
    report = _strict_json_loads(capsys.readouterr().out)
    assert report["exit_code"] == 0 and report["errors"] == []
    assert list(report["contigs"]) == ["chr1", "chr2", "chr3"]
    for contig in ("chr1", "chr2", "chr3"):
        stages = report["contigs"][contig]["stages"]
        assert stages["evidence"]["evidence"] is True
        for stage in ("painting", "phase", "recombination"):
            assert stages[stage]["complete"] is True, (contig, stage)

    # Subset --contigs + explicit --checkpoints in-process.
    assert (
        cli.main(
            [
                "status",
                str(equiv_run),
                "--checkpoints",
                str(equiv_run / "checkpoints"),
                "--contigs",
                "chr2",
                "--json",
            ]
        )
        == 0
    )
    subset = _strict_json_loads(capsys.readouterr().out)
    assert subset["exit_code"] == 0 and list(subset["contigs"]) == ["chr2"]

    # Human-readable status via real python -m entry point.
    proc = _run_cli(["status", equiv_run], cwd=tmp_path, check=True)
    for contig in ("chr1", "chr2", "chr3"):
        assert contig in proc.stdout

    assert _snapshot_tree(equiv_run) == before


@pytest.mark.cli_command("report")
def test_cli_report_republishes_read_only_from_shared_checkpoints(run_path, tmp_path):
    """Real ``haplotypes report --checkpoints ... --output ...`` republishes tables without touching checkpoints."""
    equiv_base = run_path("equiv")
    shared_checkpoints = equiv_base / "run" / "checkpoints"
    before = _snapshot_tree(shared_checkpoints)
    republished = tmp_path / "republished"

    _run_cli(
        [
            "report",
            equiv_base / "simulation.toml",
            "--checkpoints",
            shared_checkpoints,
            "--output",
            republished,
            "--scratch",
            runs.scratch(),
            "--cores",
            1,
        ],
        cwd=tmp_path,
        check=True,
    )

    assert _snapshot_tree(shared_checkpoints) == before
    assert (republished / "report.done").is_file()
    assert (republished / "output_selection.json").is_file()
    for rel in (
        "relatedness/summary.json",
        "pedigree/summary.json",
        "pedigree/relationships.csv",
        "family_phase/summary.csv",
        "recombination/summary.csv",
        "recombination/map.csv",
        "painting/sample_segments.csv",
    ):
        assert (republished / rel).is_file() and (republished / rel).stat().st_size > 0, rel

    # Released discrete pedigree table matches the original run exactly.
    assert (republished / "pedigree" / "relationships.csv").read_text() == (
        equiv_base / "run" / "pedigree" / "relationships.csv"
    ).read_text()


@pytest.mark.cli_command("calibrate", "pedigree", "phase")
def test_cli_granular_calibrate_pedigree_and_phase_steps(run_path, tmp_path):
    """Real granular ``calibrate --list-fits``, ``pedigree --stage ...``, and ``phase --contig`` execution."""
    equiv_base = run_path("equiv")
    copied = _copy_run(equiv_base / "run", tmp_path / "run")
    config = tmp_path / "simulation.toml"
    shutil.copy2(equiv_base / "simulation.toml", config)
    markers = copied / "checkpoints" / "markers"
    shutil.rmtree(markers, ignore_errors=True)
    common = ["--output", copied, "--scratch", runs.scratch(), "--cores", 1]

    # calibrate --stage divisor --list-fits prints the structured JSON fit plan.
    plan_proc = _run_cli(["calibrate", config, "--stage", "divisor", "--list-fits", *common], cwd=tmp_path, check=True)
    plan = _strict_json_loads(plan_proc.stdout.strip().splitlines()[-1])
    assert isinstance(plan["read_state"], bool) and isinstance(plan["fits"], list)

    # Granular pedigree cuts write their exact stage markers after validating prerequisites.
    for stage, extra, marker_name in (
        ("contamination", [], "pedigree.contamination.done"),
        ("refit-priors", [], "pedigree.refit-priors.done"),
        ("prepare", ["--contig", "chr1"], "pedigree.prepare.chr1.done"),
        ("gather", [], "pedigree.gather.done"),
    ):
        _run_cli(["pedigree", config, "--stage", stage, *extra, *common], cwd=tmp_path, check=True)
        assert (markers / marker_name).is_file(), f"missing marker {marker_name}"
    assert (copied / "pedigree" / "relationships.csv").is_file()

    # Granular per-contig phase step writes its marker.
    _run_cli(["phase", config, "--contig", "chr1", *common], cwd=tmp_path, check=True)
    assert (markers / "phase.chr1.done").is_file()


@pytest.mark.cli_command("example", "init", "evidence", "relatedness", "status")
def test_cli_fresh_staged_example_init_evidence_relatedness_and_prerequisite_guard(tmp_path, capsys):
    """Fresh staged workflow from ``example`` -> ``init`` -> ``evidence`` -> ``relatedness`` with prerequisite check."""
    demo = tmp_path / "demo"
    assert (
        cli.main(["example", str(demo), "--seed", "97", "--contigs", "2", "--sites", "40", "--length-bp", "2000000"])
        == 0
    )
    capsys.readouterr()
    config = demo / "simulation.toml"
    out = tmp_path / "staged_out"
    ck = tmp_path / "external_ck"
    common = ["--output", out, "--checkpoints", ck, "--scratch", runs.scratch(), "--cores", 1]

    _run_cli(["init", config, *common], cwd=tmp_path, check=True)
    assert (ck / "markers" / "init.done").is_file()
    assert (out / "config.toml").is_file()

    _run_cli(["evidence", config, "--contig", "chr1", *common], cwd=tmp_path, check=True)
    assert (ck / "markers" / "evidence.chr1.done").is_file()

    # Relatedness requires every configured contig's evidence and must fail fast (exit 2) while chr2 is missing.
    premature = _run_cli(["relatedness", config, *common], cwd=tmp_path)
    assert premature.returncode == 2
    assert "not published" in premature.stderr

    _run_cli(["evidence", config, "--contig", "chr2", *common], cwd=tmp_path, check=True)
    assert (ck / "markers" / "evidence.chr2.done").is_file()

    _run_cli(["relatedness", config, *common], cwd=tmp_path, check=True)
    assert (ck / "markers" / "relatedness.done").is_file()
    assert (out / "relatedness" / "summary.json").is_file()

    assert cli.main(["status", str(out), "--checkpoints", str(ck), "--json"]) == 0
    report = _strict_json_loads(capsys.readouterr().out)
    assert report["exit_code"] == 0 and list(report["contigs"]) == ["chr1", "chr2"]
    for contig in ("chr1", "chr2"):
        assert report["contigs"][contig]["stages"]["evidence"]["evidence"] is True
        assert "painting" not in report["contigs"][contig]["stages"]
        assert "complete/painting" not in report["contigs"][contig]["complete"]


# ----------------------------------------------------------------------------------------------------------------------
# 5. haplotypes run CLI flags and automatic resume


@pytest.mark.cli_command("run")
def test_cli_run_flags_stop_after_subset_resume_and_validation(tmp_path, capsys):
    """Real ``haplotypes run`` with ``--output``, ``--checkpoints``, ``--cores``, ``--contig-lanes``,
    ``--stop-after``, ``--set``, automatic resume with ``--contigs``, valid/invalid ``--serial`` usage,
    and flag validation."""
    demo = tmp_path / "demo"
    assert (
        cli.main(["example", str(demo), "--seed", "98", "--contigs", "2", "--sites", "40", "--length-bp", "2000000"])
        == 0
    )
    capsys.readouterr()
    config = demo / "simulation.toml"
    out = tmp_path / "run_out"
    ck = tmp_path / "run_ck"

    # First run: stop cleanly after relatedness with explicit execution flags and --set override.
    _run_cli(
        [
            "run",
            config,
            "--output",
            out,
            "--checkpoints",
            ck,
            "--cores",
            1,
            "--contig-lanes",
            1,
            "--scratch",
            runs.scratch(),
            "--stop-after",
            "relatedness",
            "--set",
            "execution.progress_minutes=1.0",
        ],
        cwd=tmp_path,
        check=True,
    )
    assert (out / "config.toml").is_file()
    assert (ck / "markers" / "init.done").is_file()
    assert (out / "relatedness" / "summary.json").is_file()
    records = _invocation_records(out)
    # First `run` on an uninitialized simulation runs isolated `init`, then the `run` graph cut.
    assert [record["command"] for record in records] == ["init", "run"]
    assert records[-1]["state"] == "clean_stop"
    assert records[-1]["config"]["execution"]["cores"] == 1
    assert records[-1]["config"]["execution"]["contig_lanes"] == 1
    # Exact dyadic float 1.0 round-tripped from TOML/JSON without computation.
    assert records[-1]["config"]["execution"]["progress_minutes"] == 1.0

    # Negative check: --serial cannot be combined with --stop-after discovery (fails fast with exit code 2).
    bad_serial = _run_cli(
        [
            "run",
            config,
            "--output",
            out,
            "--checkpoints",
            ck,
            "--cores",
            1,
            "--scratch",
            runs.scratch(),
            "--contigs",
            "chr1",
            "--stop-after",
            "discovery",
            "--serial",
        ],
        cwd=tmp_path,
    )
    assert bad_serial.returncode == 2
    assert "cannot stop after discovery" in bad_serial.stderr
    assert len(_invocation_records(out)) == 2

    # Automatic resume on the same output/checkpoint root, narrowed to chr1 with --contigs and --stop-after discovery.
    _run_cli(
        [
            "run",
            config,
            "--output",
            out,
            "--checkpoints",
            ck,
            "--cores",
            1,
            "--scratch",
            runs.scratch(),
            "--contigs",
            "chr1",
            "--stop-after",
            "discovery",
        ],
        cwd=tmp_path,
        check=True,
    )
    records = _invocation_records(out)
    assert [record["command"] for record in records] == ["init", "run", "run"]
    assert records[-1]["state"] == "clean_stop"

    assert cli.main(["status", str(out), "--checkpoints", str(ck), "--json"]) == 0
    status = _strict_json_loads(capsys.readouterr().out)
    assert "complete/discovery" in status["contigs"]["chr1"]["complete"]
    assert "complete/discovery" not in status["contigs"]["chr2"]["complete"]

    # Valid --serial invocation on a supported stop point (--stop-after relatedness) succeeds and records serial=true.
    _run_cli(
        [
            "run",
            config,
            "--output",
            out,
            "--checkpoints",
            ck,
            "--cores",
            1,
            "--scratch",
            runs.scratch(),
            "--stop-after",
            "relatedness",
            "--serial",
        ],
        cwd=tmp_path,
        check=True,
    )
    records = _invocation_records(out)
    assert [record["command"] for record in records] == ["init", "run", "run", "run"]
    assert records[-1]["state"] == "clean_stop"
    assert records[-1]["config"]["execution"]["serial"] is True

    # Invalid flag values fail fast with documented exit code 2.
    bad_cores = _run_cli(["run", config, "--output", tmp_path / "bad1", "--cores", 0], cwd=tmp_path)
    assert bad_cores.returncode == 2
    bad_contig = _run_cli(
        ["run", config, "--output", tmp_path / "bad2", "--cores", 1, "--contigs", "no_such_chr"], cwd=tmp_path
    )
    assert bad_contig.returncode == 2


@pytest.mark.cli_command("run")
def test_cli_run_resumes_completed_run_and_max_contigs_clean_stop(run_path, tmp_path):
    """Real ``haplotypes run`` idempotent resume of a completed run and ``--max-contigs`` clean stop."""
    copied = _copy_run(run_path("equiv") / "run", tmp_path / "run")
    before_count = len(_invocation_records(copied))

    # Idempotent resume against the recorded config.toml completes cleanly.
    _run_cli(
        ["run", copied / "config.toml", "--output", copied, "--cores", 1, "--scratch", runs.scratch()],
        cwd=tmp_path,
        check=True,
    )
    after_resume = _invocation_records(copied)
    assert len(after_resume) == before_count + 1
    assert after_resume[-1]["command"] == "run"
    assert after_resume[-1]["state"] == "complete"
    assert (copied / "report.done").is_file()

    # --max-contigs on an already-painted run selects zero pending contigs and records a clean stop.
    _run_cli(
        [
            "run",
            copied / "config.toml",
            "--output",
            copied,
            "--cores",
            1,
            "--scratch",
            runs.scratch(),
            "--max-contigs",
            1,
        ],
        cwd=tmp_path,
        check=True,
    )
    after_cap = _invocation_records(copied)
    assert len(after_cap) == before_count + 2
    assert after_cap[-1]["state"] == "clean_stop"
