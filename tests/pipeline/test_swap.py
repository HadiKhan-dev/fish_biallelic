"""Standing pipeline REF/ALT swap-equivariance test: biased short reads through observations -> swap -> two VCF runs.

Continuous values are checked in support.swap at rtol = 1e-6, atol = 1e-9 (AGENTS 2.6); discrete outputs (calls,
positions, QC flags, read-model selection/identifiability/polish counts, Tier B edges) compare exact; search and tie
diagnostics are excluded.
"""

from __future__ import annotations

import csv
from pathlib import Path

from haplotype_reconstruction.outputs.export.vcf import RecordWriter, build_index
from support.swap import (
    evidence_differences,
    founder_panel_differences,
    report_differences,
    swap_bcf,
    vcf_differences,
    verify_bcf_swap,
)


def _twin_runs(run_path) -> tuple[Path, Path]:
    base = run_path("swap")
    return base / "orig", base / "swap"


def test_bcf_swap_exact_and_negative_control(run_path, tmp_path):
    base = run_path("swap")
    orig_bcf = base / "obs" / "observations.bcf"
    swap_file = base / "obs_swapped" / "observations.bcf"
    assert orig_bcf.exists() and swap_file.exists()
    problems = verify_bcf_swap(orig_bcf, swap_file)
    assert not problems, problems

    # Exercise GT, Number=R/G/A, INFO AF/AC and negative control on a tiny synthetic BCF.
    tiny = tmp_path / "tiny.bcf"
    header = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=c1,length=1000>\n"
        "##FILTER=<ID=q10,Description=\"low quality\">\n"
        "##INFO=<ID=AC,Number=A,Type=Integer,Description=\"Allele count\">\n"
        "##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Allele number\">\n"
        "##INFO=<ID=AF,Number=A,Type=Float,Description=\"Allele freq\">\n"
        "##INFO=<ID=XA,Number=A,Type=Float,Description=\"Unswappable Number=A\">\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Allelic depths\">\n"
        "##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred\">\n"
        "##FORMAT=<ID=FA,Number=A,Type=Float,Description=\"Per-ALT fraction\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\ts3\n"
    )
    writer = RecordWriter(tiny, header, "bcf")
    try:
        writer.write("c1\t10\trs1\tA\tC\t50\tPASS\tAC=3;AN=6;AF=0.5;XA=0.1\tGT:AD:PL:FA\t0/1:3,2:20,0,30:0.4\t1|0:1,4:40,3,0:0.8\t./.:.:.:.")
        writer.write("c1\t20\t.\tG\tT\t.\tq10\tAC=1;AN=6;AF=0.1667\tAD\t3,0\t0,2\t.,1")
        writer.write("c1\t30\t.\tA\tC,G\t10\tPASS\tAC=1,1;AN=6\tGT:AD\t0/1:1,1,0\t0/2:1,0,1\t0/0:3,0,0")
    finally:
        writer.close()
    build_index(tiny, Path(f"{tiny}.csi"), csi=True)
    swapped_tiny = swap_bcf(tiny, tmp_path / "tiny.swapped.bcf")
    assert not verify_bcf_swap(tiny, swapped_tiny)
    assert verify_bcf_swap(tiny, tiny), "unswapped input must fail the expected-swap check"


def test_evidence_and_read_model_mirror_under_ref_alt_swap(run_path):
    orig, swapped = _twin_runs(run_path)
    problems = evidence_differences(orig, swapped)
    assert not problems, "\n".join(problems)


def test_founder_stage_panels_are_equivariant_under_ref_alt_swap(run_path):
    orig, swapped = _twin_runs(run_path)
    problems, _ = founder_panel_differences(orig, swapped)
    assert not problems, "\n".join(problems)


def test_exported_vcfs_are_equivariant_under_ref_alt_swap(run_path):
    from haplotype_reconstruction.interface.api import open_results

    orig, swapped = _twin_runs(run_path)
    contigs = open_results(orig).contigs
    problems = vcf_differences(orig, swapped, contigs)
    assert not problems, "\n".join(problems)


def test_released_reports_and_tier_b_edges_are_equivariant_under_ref_alt_swap(run_path):
    import json

    orig, swapped = _twin_runs(run_path)
    panel_problems, painting_maps = founder_panel_differences(orig, swapped)
    assert not panel_problems, "\n".join(panel_problems)
    summary = json.loads((orig / "pedigree" / "summary.json").read_text())
    assert summary["reach"]["tier_b_reachable"] is True
    edges = set()
    for rel in ("tier_b_relationships.csv", "tier_b_partial_relationships.csv"):
        with (orig / "pedigree" / rel).open(newline="") as stream:
            edges |= {(r["sample"], p) for r in csv.DictReader(stream) for p in (r["parent1"], r["parent2"]) if p}
    assert edges, "expected reconstructed Tier B pedigree edges in the swap design"
    problems = report_differences(orig, swapped, painting_maps)
    assert not problems, "\n".join(problems)
