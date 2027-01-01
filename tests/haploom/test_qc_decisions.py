"""QC tie counts have distinct marker, library and export denominators."""

import csv
from pathlib import Path

import numpy as np

from haploom import quality_stage, records, runs
from haploom.observations import write_observations
from haploom.resources import NodeBudget
from haploom.sample_quality import sample_quality
from haploom.simulation import Observations
from haploom.site_quality import fit_sites, recount


def _rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, dialect="excel-tab"))


def test_measured_minority_excludes_failed_zero_and_incomplete_sites():
    ad = np.zeros((3, 7, 2), np.int32)
    ad[:, 0] = [4, 4]
    ad[:, 1] = [[2, 0], [0, 2], [12, -1]]  # incomplete cell cannot break a tie
    ad[:, 3] = [-1, 5]
    ad[:, 4] = [3, 3]
    ad[:, 5] = [4, 0]  # an oriented minority with zero supporting reads
    ad[:, 6] = [1, 2]
    bp = np.arange(1, 8)
    for counts in (ad, ad[::-1, :, ::-1]):
        qc = sample_quality(counts, bp, bp != 5, error=.004, balance=(.5, .5))
        assert (qc.minor_sites, qc.minor_ties) == (4, 2)


def test_final_r5_band_counts_one_comparison_even_with_other_flags():
    stats = np.zeros((1000, 18))
    stats[:, 0] = np.linspace(-1., 1., len(stats))
    stats[0, 0] = 100.  # also fails the depth screen
    stats[:, 4] = 2.
    first = fit_sites(stats)
    assert first.carrier_ties == 1000
    # Inside the solver resolution of 4e-10 expected samples and well outside it.
    counts = np.zeros(len(stats))
    counts[:5] = 2 + np.array([0., -1e-10, 1e-10, -1e-6, 1e-6])
    final = recount(first, counts)
    assert final.carrier_ties == 3
    np.testing.assert_array_equal(final.rule_bits[:5], [2, 0, 0, 32, 0])


def test_selected_decisions_reopen_mirror_and_repair_without_ad(tmp_path, monkeypatch):
    # Two deeply covered heterozygotes give two nonmodal genotypes. Four
    # exceptions give zero, zero, three and three. The first also fails
    # r1 because its total depth drops from 600 to zero. Only the second
    # is an r5-only tie eligible for a common-allele export decision.
    samples = tuple(f"s{i}" for i in range(6))
    bp = np.arange(1, 1025) * 4000
    ad = np.empty((6, len(bp), 2), np.int32)
    ad[:] = [100, 0]
    ad[:2] = [50, 50]
    ad[:, 0] = 0
    ad[:, 1] = [50, 50]
    ad[:3, 2:4] = [0, 100]
    # Retain the same depth, genotype decisions and ties. Give each
    # measurement its own profile instead of cloning entire libraries.
    ad[:2, 4:] = np.array([[49, 51], [51, 49]])[:, None]
    ad[3:, 4:, 0] = np.array([96, 101, 103])[:, None]
    blocks = [Observations("run", samples, bp, ad), Observations("short", samples, bp[:5], ad[:, :5]),
              Observations("mirror", samples, bp, ad[::-1, :, ::-1]), Observations("omitted", samples, bp, ad)]
    lengths = {b.contig: int(b.positions_bp[-1]) for b in blocks}
    write_observations(tmp_path/"counts.bcf", samples, lengths, blocks)
    config = tmp_path/"input.toml"
    config.write_text('[input]\nkind="vcf"\nvcf="counts.bcf"\n'
                      '[quality]\nsite_filter="on"\nsample_filter="on"\nread_calibration=false\n')
    node = NodeBudget.application(2, "2GiB")
    root = tmp_path/"run"
    runs.run(config, output=root, exclude=["omitted"], stop_after="evidence", budget=node)
    result = quality_stage.quality(root, budget=node, configured=True)
    for contig in lengths:
        row, = _rows(Path(result["contigs"][contig]["output"])/"summary.tsv")
        counts = (row["minor_sites"], row["minor_ties"], row["r5_ties"])
        if contig == "short":
            assert counts == ("", "", "")
        else:
            assert counts == ("1023", "3", "1020") and row["common_tie"] == "1"
            empty, balanced = _rows(Path(result["contigs"][contig]["output"])/"markers.tsv")[:2]
            assert int(empty["rule_bits"]) == (2 | 32) and not empty["source"]
            assert int(balanced["rule_bits"]) == 32 and balanced["source"] == "AD"

    flags = Path(result["flagged_libraries"])
    decisions = flags.with_name("decisions.tsv")
    rows = _rows(decisions)
    assert [(r["scope"], r["contig"], r["kind"], int(r["decisions"]), int(r["inside_tie"]))
            for r in rows] == [
        ("contig", "run", "minor_allele", 1023, 3), ("contig", "run", "r5.band", 1024, 1020),
        ("contig", "mirror", "minor_allele", 1023, 3), ("contig", "mirror", "r5.band", 1024, 1020),
        ("selection", "", "minor_allele", 2046, 6), ("selection", "", "r5.band", 2048, 2040)]
    assert all(r["stage"] == "quality" and r["denominator"] and r["convention"] for r in rows)

    # Rebuild from the checked assessments only. Repair the changed sibling
    # without touching the flags, then select just one chromosome elsewhere.
    reads = []
    read = records.ObservationReader.read

    def observe(reader, name, **kwargs):
        reads.append(name)
        return read(reader, name, **kwargs)

    monkeypatch.setattr(records.ObservationReader, "read", observe)
    decisions.write_text("partial")
    before = runs._stamp(flags)
    quality_stage.quality(root, budget=node)
    assert _rows(decisions) == rows and runs._stamp(flags) == before
    target = tmp_path/"reports"
    runs.report(root, target, budget=node, stage="quality", contigs=["mirror"])
    subset = _rows(target/"quality/decisions.tsv")
    assert subset == [*rows[2:4], *(dict(r, scope="selection", contig="") for r in rows[2:4])]
    assert "ad" not in reads and node.snapshot().cpus == 0
