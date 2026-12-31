"""Integrated review cases at real variant-file and checkpoint boundaries."""

import json
import os
import subprocess
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
from pysam import bcftools, tabix_compress

from haploom import records, runs, staging, variants
from haploom.genetic_map import load_map
from haploom.resources import NodeBudget
from haploom.variant_input import indexed_layout

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "docs/examples/observed.vcf"


def config(root, names):
    path = root / "external.toml"
    path.write_text(f'[input]\nkind="vcf"\nvcf="{DEMO}"\ncontigs={json.dumps(names)}\n')
    return path


@pytest.mark.parametrize("initial", [["chr1"], ["chr1", "chr2"]])
def test_interrupted_import_remembers_ordered_contigs(tmp_path, monkeypatch, initial):
    job = tmp_path / "job"
    publish = runs._publish

    def pause(path, data):
        if path.name == "run.json":
            raise InterruptedError
        publish(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_publish", pause)
        with pytest.raises(InterruptedError):
            runs.run(config(tmp_path, initial), output=job, cores=1, stop_after="init")
    with pytest.raises(ValueError, match="chromosome|contig"):
        runs.run(config(tmp_path, ["chr2", "chr1"]), output=job, cores=1, stop_after="init")
    assert not (job / "checkpoints/run.json").exists()
    result = runs.run(config(tmp_path, initial), output=job, cores=1)
    assert result["state"] == "complete" and list(result["written"]) == initial


def test_unknown_map_rate_cannot_silently_use_the_default(tmp_path):
    source = config(tmp_path, ["chr1"])
    with source.open("a") as f:
        f.write('[genetic_map]\nfallback_cm_per_mb=0\n')
    with pytest.raises(ValueError, match="genetic_map"):
        runs.run(source, output=tmp_path / "job", cores=1)


@pytest.mark.parametrize("interrupted", [False, True])
def test_retry_uses_the_same_rate_validation_as_first_import(tmp_path, monkeypatch, interrupted):
    job = tmp_path / "job"
    path = config(tmp_path, ["chr1"])
    base = path.read_text() + "[genetic_map]\nrate_cm_per_mb="
    path.write_text(base + "1.0\n")
    if interrupted:
        publish = runs._publish

        def pause(target, data):
            if target.name == "run.json":
                raise InterruptedError
            publish(target, data)

        with monkeypatch.context() as patch:
            patch.setattr(runs, "_publish", pause)
            with pytest.raises(InterruptedError):
                runs.run(path, output=job, cores=1, stop_after="init")
    else:
        runs.run(path, output=job, cores=1, stop_after="init")
    for bad in ("true", '"1"', "[1]"):
        path.write_text(base + bad + "\n")
        with pytest.raises(ValueError, match="fallback_cm_per_mb"):
            runs.run(path, output=job, cores=1, stop_after="init")
    path.write_text(base + "1\n")
    assert runs.run(path, output=job, cores=1)["state"] == "complete"


def test_published_package_does_not_truncate_after_a_short_header(tmp_path):
    # A positive length is metadata. Even a later valid SNP must survive
    # an independent fresh study from the same public files.
    source = tmp_path / "short.vcf"
    header = DEMO.read_text().split("#CHROM")[0].replace("length=1000", "length=19")
    header = header.replace("##contig=<ID=chr2>\n", "")
    with source.open("w") as f:
        f.write(header + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\n")
        for pos in (1, 38):
            f.write(f"chr1\t{pos}\t.\tA\tT\t.\tPASS\t.\tAD\t1,0\n")
    path = tmp_path / "short.bcf"
    bcftools.view("-Ob", "-o", str(path), str(source), catch_stdout=False)
    cfg = tmp_path / "study.toml"
    cfg.write_text('[input]\nkind="vcf"\nvcf="short.bcf"\ncontigs=["chr1"]\n')
    first = tmp_path / "first"
    runs.run(cfg, output=first, stop_after="init", cores=1)
    other = tmp_path / "other"
    assert runs.run(first / "checkpoints/input", output=other, cores=1)["written"] == {"chr1": 2}
    assert runs.status(other)["lengths"] == {"chr1": 19}
    with runs.observations(other, "chr1") as reader:
        np.testing.assert_array_equal(reader.read("positions_bp"), [1, 38])


def test_single_slot_report_releases_previous_index(tmp_path, monkeypatch):
    job = tmp_path / "job"
    runs.run(config(tmp_path, ["chr1", "chr2"]), output=job, cores=1, stop_after="evidence")
    seen = []
    original = records.ObservationReader.__init__

    def check(self, *args, **kwargs):
        if not kwargs.get("metadata_only"):
            assert not any(ref() is not None for ref in seen)
        original(self, *args, **kwargs)
        if self._chunks is not None and self.tile_count:
            seen.append(weakref.ref(self._chunks))

    monkeypatch.setattr(records.ObservationReader, "__init__", check)
    for _ in range(2):
        runs.report(job, tmp_path / "tables", budget=NodeBudget.application(1))
    assert len(seen) == 4 and all(ref() is None for ref in seen)


@pytest.mark.parametrize("binary", [True, False])
def test_overlapping_spans_are_not_rescanned_per_packet(tmp_path, monkeypatch, binary):
    raw = tmp_path / "overlap.vcf"
    sites = 512
    with raw.open("w") as f:
        f.write("##fileformat=VCFv4.3\n##contig=<ID=x,length=512>\n"
                '##INFO=<ID=END,Number=1,Type=Integer,Description="End">\n'
                '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">\n'
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\n")
        for pos in range(1, sites + 1):
            if pos < sites:
                f.write(f"x\t{pos}\t.\tA\t<DEL>\t.\tPASS\tEND=512\tAD\t.,.\n")
            f.write(f"x\t{pos}\t.\tA\tT\t.\tPASS\t.\tAD\t{pos},0\n")
    path = tmp_path / ("input.bcf" if binary else "input.vcf.gz")
    if binary:
        bcftools.view("-Ob", "-o", str(path), str(raw), catch_stdout=False)
    else:
        tabix_compress(str(raw), str(path))
    bcftools.index("--csi", str(path))
    visits = queries = 0
    original = variants._records

    def count(*args):
        nonlocal visits, queries
        queries += 1
        for record in original(*args):
            visits += 1
            yield record

    monkeypatch.setattr(variants, "_records", count)
    monkeypatch.setattr(staging, "_packet", lambda samples, mb: (8, 1 << 20))
    dest = tmp_path / "x.ad"
    staging.materialize(path, load_map(None, fallback_cm_per_mb=5), {"x": (dest, "one")}, {"x": sites}, ("A",),
                        NodeBudget.application(1), progress=lambda *args: None)
    with records.observation_reader(dest, "one") as reader:
        np.testing.assert_array_equal(reader.read("ad")[0, :, 0], np.arange(1, sites + 1))
        assert reader.dropped == (sites - 1, 0, 0)
        assert reader.scanned_bp == sites
        np.testing.assert_array_equal(reader.read("fallback_bp"), np.ones(sites - 1, dtype=int))
    # 64 packets in four start-owned scans. Each next cut sees its
    # overlapping prefix, irrespective of the number of continuations.
    assert queries == 4
    assert visits == sites + 128 + 256 + 384 + 511


@pytest.mark.parametrize("binary", [True, False])
def test_csi_density_uses_the_stored_axis_but_never_clips_a_sparse_tail(tmp_path, binary):
    source = tmp_path / "dense.vcf"
    # The empty header entry has no Tabix ID. A single distant marker
    # should not draw all the cuts away from 32,768 consecutive starts.
    with source.open("w") as f:
        f.write("##fileformat=VCFv4.3\n##contig=<ID=empty,length=1000>\n"
                "##contig=<ID=x,length=4000000>\n##contig=<ID=y,length=400000000>\n"
                '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">\n'
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\n")
        for bp in range(1, 32769):
            f.write(f"x\t{bp}\t.\tA\tT\t.\tPASS\t.\tAD\t{bp},0\n")
        f.write("x\t4000000\t.\tC\tT\t.\tPASS\t.\tAD\t1,2\ny\t1\t.\tA\tG\t.\tPASS\t.\tAD\t0,3\n")
    path = tmp_path / ("dense.bcf" if binary else "dense.vcf.gz")
    if binary:
        bcftools.view("-Ob", "-o", str(path), str(source), catch_stdout=False)
    else:
        tabix_compress(str(source), str(path))
    bcftools.index("--csi", str(path))
    lengths = {"y": 400_000_000, "x": 4_000_000}
    weights, anchors, records = indexed_layout(path, lengths, path.stat().st_size, 16)
    assert records["x"] == 32769 and records["y"] == 1
    demand, _, slots = staging._layout(path, lengths, ("x",), 76, 64)
    assert demand["x"] >= 513 and slots * lengths["x"].bit_length() >= 513
    assert weights["x"] > weights["y"] and len(anchors["x"]) >= 8
    spans = list(staging._pieces([("x", 1200)], lengths, {"x": 16}, anchors, 4))
    assert spans[0][1] == 1200 and spans[-1][2:] == (lengths["x"], True)
    assert all(a[2] + 1 == b[1] and not a[3] for a, b in zip(spans[:-1], spans[1:], strict=True))
    assert sum(start <= 32768 for _, start, _, _ in spans) >= 8


def test_external_isolated_api_subset_and_excluded_only_copy(tmp_path):
    code = """
import sys
from pathlib import Path
base = Path(sys.argv[1])
sys.path.insert(0, str(base))
from haploom.api import run
from haploom.runs import copy_run, status
x = run(base / "docs/examples/observed.toml", output="job", cores=2, exclude=["chr2"])
assert x["included"] == ["chr1"] and x["written"] == {"chr1": 4}
assert run("job", cores=1)["written"] == {}
# Explicitly staging the excluded chromosome still supports an isolated copy.
assert run("job", cores=1, contigs=["chr2"], stop_after="evidence")["written"] == {"chr2": 2}
copy_run("job", "copy", contigs=["chr2"])
assert status("copy")["included"] == ["chr2","chr1"]
assert run("copy", cores=1)["written"] == {"chr1": 4}
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith(("SLURM_", "NODEQ_"))}
    subprocess.run([sys.executable, "-P", "-c", code, str(ROOT)], env=env, cwd=tmp_path, check=True, timeout=60)

@pytest.mark.parametrize("binary", [True, False])
def test_export_seeks_unobserved_sites_and_skips_intervening_depths(tmp_path, monkeypatch, binary):
    raw = tmp_path / "sparse.vcf"
    with raw.open("w") as f:
        print("##fileformat=VCFv4.3", "##contig=<ID=x,length=1000001>",
              '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Depth">',
              '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
              "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB", sep="\n", file=f)
        for i in range(101):
            values = "1/1:.\t0/1:." if i in (0, 99, 100) else "0/1:3,2\t0/0:2,0"
            print(f"x\t{i * 10000 + 1}\t.\tA\tT\t.\tPASS\t.\tGT:AD\t{values}", file=f)
    path = tmp_path / ("sparse.bcf" if binary else "sparse.vcf.gz")
    if binary:
        bcftools.view("-Ob", "-o", str(path), str(raw), catch_stdout=False)
    else:
        tabix_compress(str(raw), str(path))
    bcftools.index("--csi", str(path))
    decode = variants._depths
    visited = []

    def count(record, n):
        visited.append(record.start + 1)
        return decode(record, n)

    monkeypatch.setattr(variants, "_depths", count)
    bp = np.array([1, 990001, 1000001])
    with variants.export_counter(path) as lookup:
        tallies = lookup("x", bp, ["A"])
        np.testing.assert_array_equal(visited, bp)
        np.testing.assert_array_equal(tallies.alt, [2, 2, 2])
        np.testing.assert_array_equal(tallies.source, ["GT"]*3)
        near = lookup("x", np.array([10001]), ["A"])
        assert near.ref[0] == 3 and near.source[0] == "AD"


def test_later_range_failure_precedes_a_slow_earlier_reply():
    from concurrent.futures import Future
    from haploom.resources import _workload

    class Slot:
        def __init__(self, error):
            self.future = Future()
            if error:
                self.future.set_exception(ValueError("second interval AD"))

        def submit(self, function, *args):
            return self.future

    # No successful reply can be published before the first interval.
    # A bad later interval must surface immediately, not a head timeout.
    budget = NodeBudget(2, 64 << 20, resident_bytes=0)
    ranges = [("x", 1, 5, False), ("x", 6, 10, True)]
    with _workload(budget, 2, budget.capacity, .5) as client:
        with pytest.raises(ValueError, match="second interval AD"):
            list(staging._packets([Slot(False), Slot(True)], ranges, 4, client, 1 << 20))
    assert budget.snapshot().cpus == 0


def test_continuations_do_not_renew_a_silent_interval(monkeypatch):
    from concurrent.futures import Future
    from haploom import resources

    now = [0.]
    monkeypatch.setattr(resources, "monotonic", lambda: now[0])

    class Reader:
        def submit(self, fn, contig, begin, end):
            reply = Future()
            if begin <= 32:
                now[0] += .3
                reply.set_result((os.getpid(), [(None, 0, begin)]))
            return reply

    node = NodeBudget(2, 64 << 20, resident_bytes=0)
    with resources._workload(node, 2, node.capacity, 1.) as client:
        assert client.reserve_pool(2, 1 << 20, 4096)
        ranges = [("x", 1, 32, False), ("x", 33, 56, True)]
        seen = []
        with pytest.raises(TimeoutError, match="ordered task"):
            for row in staging._packets([Reader(), Reader()], ranges, 1, client, 4096):
                seen.append(row[3])
                assert len(seen) < 8
        assert seen == [1, 2, 3, 4]
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0
