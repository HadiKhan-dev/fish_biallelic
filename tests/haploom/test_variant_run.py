"""Public file input from the checkout, an external working directory and Python."""

import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from haploom import runs
from haploom.genetic_map import load_map
from haploom.variants import read_variants

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "docs" / "examples"
DEMO = EXAMPLES / "observed.toml"


def test_header_axis_keeps_unpopulated_scaffolds_through_resume(tmp_path):
    rows = (EXAMPLES/"observed.vcf").read_text().splitlines()
    header = next(i for i, line in enumerate(rows) if line.startswith("#CHROM"))
    rows.insert(header, "##contig=<ID=unplaced,length=84000>")
    (tmp_path/"subset.vcf").write_text("\n".join(rows)+"\n")
    cfg = tmp_path/"subset.toml"
    cfg.write_text('[input]\nkind="vcf"\nvcf="subset.vcf"\n')
    root = tmp_path/"run"
    result = runs.run(cfg, output=root, stop_after="evidence", cores=1)
    assert result["included"][-1] == "unplaced"
    with runs.observations(root, "unplaced") as empty:
        assert empty.complete and empty.sites == 0
    assert not runs.run(cfg, output=root, stop_after="evidence", cores=1)["written"]
    with cfg.open("a") as stream:
        stream.write('contigs=["chr1", "unplaced"]\n')
    with pytest.raises(ValueError, match="no indexed records for unplaced"):
        runs.run(cfg, output=tmp_path/"explicit", stop_after="init", cores=1)


def test_external_commands_run_from_another_directory(tmp_path):
    def cli(*args):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith(("SLURM_", "NODEQ_"))}
        process = subprocess.run([ROOT / "bin/haploom", *args], cwd=tmp_path, capture_output=True,
                                 text=True, timeout=60, env=env)
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout)

    cli("init", DEMO, "--output", "job", "--cores", "1")
    # The study includes chr1. A chr2-only shard uses the assigned fallback.
    shard = cli("evidence", "job", "--contigs", "chr2", "--cores", "1")
    assert shard["written"] == {"chr2": 2}
    state = cli("status", "job", "--json")
    assert state["lengths"] == {"chr1": 1000, "chr2": None}
    assert state["state"] == "partial"
    joined = cli("run", "job", "--cores", "2")
    assert joined["written"] == {"chr1": 4}
    observed = tmp_path / "job" / "checkpoints" / "input" / "observations.vcf.gz"
    direct = cli("inspect", observed, "--indexed", "--map-file", EXAMPLES / "cross-map.tsv",
                 "--fallback-cm-per-mb", "2.5", "--contigs", "chr2", "chr1")
    assert direct["samples"] == ["s03", "s01", "s02"]
    assert direct["dropped"]["chr1"] == {"not_snp": 1, "multiallelic": 1, "duplicate": 2}
    with (Path(joined["output"]) / "contigs.tsv").open() as stream:
        y, x = csv.DictReader(stream, delimiter="\t")
    assert (y["contig"], x["contig"]) == ("chr2", "chr1")
    for row in (x, y):
        for key, value in direct["contigs"][row["contig"]].items():
            if key == "span_morgans":  # Well below one bp at the working rate.
                assert float(row[key]) == pytest.approx(value, rel=1e-9, abs=1e-10)
            else:
                assert int(row[key]) == value
    assert tuple(int(x["dropped_" + field]) for field in ("not_snp", "multiallelic", "duplicate")) == (1, 1, 2)
    assert (int(x["missing_pairs"]), int(x["partial_pairs"]), int(x["zero_pairs"])) == (5, 2, 1)
    assert int(x["zero_intervals"]) == 1 and int(x["fallback_bp"]) == int(y["fallback_bp"]) == 100
    # Three cM inside the map plus 100 uncovered bp. Well below one bp at 2.5 cM/Mb.
    assert float(x["span_morgans"]) == pytest.approx(.0300025, rel=1e-9, abs=1e-10)
    assert float(y["span_morgans"]) == pytest.approx(.0000025, rel=1e-9, abs=1e-10)


def test_source_identity_and_read_only_export_fallback(tmp_path):
    root = tmp_path / "job"
    result = runs.run(DEMO, output=root, cores=1)
    assert result["state"] == "complete"
    data = root / "checkpoints"
    original = (data / "run.json").read_bytes()
    with runs.observations(root, "chr1") as reader:
        assert reader.dropped == (1, 1, 2)
        assert reader.samples == ("s03", "s01", "s02")
        np.testing.assert_array_equal(reader.read("positions_bp"), [10, 20, 250, 850])
        np.testing.assert_array_equal(reader.read("ad", sites=[2]), -np.ones((3, 1, 2), int))
    totals = runs.allele_totals(root, "chr1", [250, 10, 20, 250], samples=["s01", "s03"])
    # At 10 one component is missing and a measured 0,0 suppresses GT.
    # At 250 the 0/1 and ./1 calls contribute three called alleles.
    np.testing.assert_array_equal(totals.source, ["GT", "AD", "AD", "GT"])
    np.testing.assert_array_equal(totals.ref, [1, 4, 2, 1])
    np.testing.assert_array_equal(totals.alt, [2, 0, 3, 2])
    with pytest.raises(ValueError, match="no retained"):
        runs.allele_totals(root, "chr1", [30])
    assert original == (data / "run.json").read_bytes()
    source = data / "input" / "observations.vcf.gz"
    source.write_bytes(b"interrupted transfer")
    with pytest.raises(ValueError, match="saved public file changed"):
        runs.allele_totals(root, "chr1", [250])
    # The archived metadata and decoded checkpoint remain separately usable.
    with runs.observations(root, "chr1") as reader:
        np.testing.assert_array_equal(reader.read("positions_bp"), [10, 20, 250, 850])


def test_filtered_tail_at_checkpoint_is_counted_once_on_resume_and_copy(tmp_path):
    source = tmp_path / "groups.vcf"
    header = (EXAMPLES / "observed.vcf").read_text().split("#CHROM")[0]
    header = header.replace("chr1,length=1000", "chr1,length=400").replace("ID=chr2>", "ID=chr2,length=10>")
    rows = [(10, "T"), (90, "G"), (90, "T"), (95, "AG"), (100, "G,T"),
            (101, "C"), (225, "G"), (225, "C"), (399, "AT")]
    # Four physical cuts for chr1. The first retains bp 10 but scans through
    # the multiallelic record at 100. The last two intervals retain no SNPs.
    with source.open("w") as out:
        out.write(header + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\n")
        for bp, alt in rows:
            out.write(f"chr1\t{bp}\t.\tA\t{alt}\t.\tPASS\t.\tGT\t0/1\n")
        out.write("chr2\t2\t.\tA\tAT\t.\tPASS\t.\tGT\t0/1\n")
    config = tmp_path / "groups.toml"
    config.write_text('[input]\nkind="vcf"\nvcf="groups.vcf"\n[genetic_map]\nrate_cm_per_mb=5.0\n')
    job = tmp_path / "job"

    def stop(name, sites, complete):
        assert (name, sites, complete) == ("chr1", 1, False)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        runs.run(config, output=job, cores=1, progress_minutes=0, progress=stop)
    with runs.observations(job, "chr1", partial=True) as reader:
        assert reader.scanned_bp == 100
        assert reader.dropped == (1, 1, 2)
    snapshot = tmp_path / "copy"
    runs.copy_run(job, snapshot)
    for home in (job, snapshot):
        result = runs.run(home, cores=1)
        assert result["written"] == {"chr1": 1, "chr2": 0}
        with runs.observations(home, "chr1") as reader:
            assert reader.dropped == (2, 1, 4) and reader.scanned_bp == 400
            np.testing.assert_array_equal(reader.read("positions_bp"), [10, 101])
            np.testing.assert_array_equal(reader.read("fallback_bp"), [91])
        with runs.observations(home, "chr2") as empty:
            assert empty.complete and empty.sites == 0 and empty.dropped == (1, 0, 0)
        assert runs.run(home, cores=1)["written"] == {}
    counts = {}
    blocks = list(read_variants(source, genetic_map=load_map(None, fallback_cm_per_mb=5), drops=counts))
    assert len(blocks) == 1 and counts["chr1"].duplicate == 4 and counts["chr2"].not_snp == 1


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 3, reason="observe import team sizing")
def test_freeze_shrinks_its_workers_before_opening_input(tmp_path, monkeypatch):
    from haploom.resources import NodeBudget

    # Two slots fit (8 + 2×2 MiB). A third would exceed transient space.
    mib = 1 << 20
    grant = NodeBudget(3, (384 + 13) * mib, resident_bytes=384 * mib)
    seen = []
    freeze = runs._freeze

    def observe(source, target, settings, slots, **options):
        usage = grant.snapshot()
        seen.append((slots, usage.cpus, usage.active_bytes))
        return freeze(source, target, settings, slots, **options)

    monkeypatch.setattr(runs, "_freeze", observe)
    runs.run(DEMO, output=tmp_path / "data", stop_after="init", budget=grant)
    assert seen == [(2, 2, 12 * mib)]
    assert grant.snapshot().cpus == 0 and grant.snapshot().reserved_bytes == grant.resident_bytes

def test_toml_resume_preserves_explicit_exclusions_unless_replaced(tmp_path):
    folder = tmp_path/"out"
    args = dict(output=folder, stop_after="quality", cores=2)
    expected = ["chr2"]
    assert runs.run(DEMO, exclude=["chr1"], **args)["included"] == expected
    assert runs.run(folder, cores=2, stop_after="quality")["included"] == expected
    assert runs.run(DEMO, **args)["included"] == expected
    assert runs.run(DEMO, exclude=[], **args)["included"] == ["chr2", "chr1"]
