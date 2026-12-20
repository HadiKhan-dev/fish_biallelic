"""Release v4.45.0 regression tests for outputs/, results/, evaluation/, and simulation/ (A31–A34)."""

from __future__ import annotations

import concurrent.futures
import csv
import gzip
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numba as nb
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.contracts.pedigree import ParentEdges, PedigreeCalls
from haplotype_reconstruction.contracts.recombination import RecombinationMap
from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError, InvariantError, SettingsError
from haplotype_reconstruction.evaluation.evaluate import (
    PhaseArrays,
    collect,
    new_report,
    pedigree_counts,
    phase_scores,
    plan_evaluation,
    write_evaluation,
)
from haplotype_reconstruction.evaluation.founders import (
    _segment_rows,
    _segment_rows_t,
    evaluate_founders,
    represented_ancestry,
)
from haplotype_reconstruction.evaluation.identity import copy_counts, stratum_counts
from haplotype_reconstruction.evaluation.metrics import released_phase_counts
from haplotype_reconstruction.outputs.export.founders import write_founder_tracks, write_founder_vcf
from haplotype_reconstruction.outputs.export.records import SiteTable
from haplotype_reconstruction.outputs.export.samples import contamination_header, write_sample_phase
from haplotype_reconstruction.outputs.export.vcf import BCFWriter, RecordWriter, htslib_header, place
from haplotype_reconstruction.outputs.observations import ObservationContig, write_package
from haplotype_reconstruction.outputs.reports.pedigree import write_pedigree
from haplotype_reconstruction.outputs.reports.quality import contamination_rows, flagged_libraries, write_contamination
from haplotype_reconstruction.outputs.reports.recombination import map_figure
from haplotype_reconstruction.outputs.reports.tables import _raised_csv_field_limit, write_rows
from haplotype_reconstruction.results import Results
from haplotype_reconstruction.results.pair_sharing import verified_working_map
from haplotype_reconstruction.simulation.artefacts import ArtefactModel, apply_artefacts
from haplotype_reconstruction.simulation.design import (
    PopulationSpec,
    ReadModel,
    SimulationConfig,
    SiteSpec,
    SourceSpec,
    StockSpec,
)
from haplotype_reconstruction.simulation.haplotypes import Extent, Mosaic, founder_mosaic
from haplotype_reconstruction.simulation.injection import inject
from haplotype_reconstruction.simulation.pedigree import PedigreeTable
from haplotype_reconstruction.simulation.reads import _chimera_split, read_inputs, read_rows
from haplotype_reconstruction.simulation.sites import Profile, SiteMode, draw_sites
from haplotype_reconstruction.simulation.source import (
    FounderTemplate,
    contig_read_inputs,
    prepare_contig,
    prepare_stocks,
)
from haplotype_reconstruction.simulation.structure import (
    DELETION,
    DUPLICATION,
    UNLINKED,
    ContigStructure,
    StructureModel,
    StructureReads,
    haplotype_carriers,
    structured_transmit,
)
from haplotype_reconstruction.simulation.truth import (
    COMPLETE,
    ContigTruth,
    SimulationManifest,
    TruthCrossovers,
    TruthPainting,
)
from haplotype_reconstruction.store.store import StoreLocation


def _minimal_truth(
    positions: np.ndarray, alleles: np.ndarray, sample_ids: tuple[str, ...] = ("s0", "s1")
) -> ContigTruth:
    n_samples, n_sites = alleles.shape[0], alleles.shape[1]
    painting = TruthPainting(
        offsets=np.arange(n_samples + 1, dtype=np.int64),
        start=np.zeros(n_samples, dtype=np.int64),
        end=np.full(n_samples, n_sites, dtype=np.int64),
        hap1=np.zeros(n_samples, dtype=np.int32),
        hap2=np.ones(n_samples, dtype=np.int32),
    )
    return ContigTruth(
        sample_ids=sample_ids,
        positions=positions,
        alleles=alleles,
        painting=painting,
        crossovers=TruthCrossovers(
            child_index=np.empty(0, dtype=np.int32),
            child=(),
            parent=(),
            parent_slot=np.empty(0, dtype=np.int8),
            cohort_index=np.empty(0, dtype=np.int32),
            offsets=np.zeros(1, dtype=np.int64),
            positions=np.empty(0, dtype=np.float64),
        ),
        source_haplotypes=np.zeros((2, n_sites), dtype=np.int8),
        source_id=np.array([0, 1], dtype=np.int32),
        source_population=np.array([0, 0], dtype=np.int32),
        total_sources=2,
        reference_derived=np.zeros(n_sites, dtype=np.bool_),
        founder_mosaics=painting,
        source_painting=painting,
        flips=(np.zeros(2 * n_samples + 1, dtype=np.int64), np.empty(0, dtype=np.int64)),
        dropped_positions=np.empty(0, dtype=np.int64),
    )


# ---------------------------------------------------------------------------------------------------------------------
# A31: outputs/export/ & outputs/observations.py
# ---------------------------------------------------------------------------------------------------------------------


def _minimal_vcf_header(contig: str = "chr1", length: int = 50_000, samples: tuple[str, ...] = ("s0", "s1")) -> str:
    sample_cols = ("\tFORMAT\t" + "\t".join(samples)) if samples else ""
    return (
        "##fileformat=VCFv4.2\n"
        f"##contig=<ID={contig},length={length}>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set">\n'
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO{sample_cols}\n"
    )


def test_a31_bcf_writer_raises_oserror_on_pos_ge_2_31(tmp_path):
    """A31-01: writing a BCF record at POS >= 2^31 must raise OSError instead of silently corrupting."""
    header = _minimal_vcf_header(length=3_000_000_000)
    writer = RecordWriter(tmp_path / "overflow.bcf", header, "bcf")
    try:
        with pytest.raises(OSError):
            writer.write(f"chr1\t{2**31 + 10}\t.\tA\tC\t.\tPASS\t.\tGT\t0/1\t1/1\n")
            writer.close()
    finally:
        try:
            writer.close()
        except OSError:
            pass

    bcf = BCFWriter(tmp_path / "overflow_direct.bcf", header)
    try:
        with pytest.raises(OSError):
            bcf.write_gt_ps_chunk(
                0,
                np.array([2**31 + 10], dtype=np.int64),
                [b"A,C"],
                [(None, 0)],
                np.array([[[2, 5], [4, 5]]], dtype=np.int32),
                np.array([[1, 1]], dtype=np.int32),
            )
            bcf.close()
    finally:
        try:
            bcf.close()
        except OSError:
            pass


def test_a31_bcf_writer_raises_oserror_on_dev_full_enospc():
    """A31-01: writing to /dev/full (ENOSPC) must raise OSError during write or close."""
    dev_full = Path("/dev/full")
    if not dev_full.exists():
        pytest.skip("/dev/full not available on host")
    header = _minimal_vcf_header()
    with pytest.raises(OSError):
        writer = RecordWriter(dev_full, header, "bcf")
        try:
            writer.write("chr1\t100\t.\tA\tC\t.\tPASS\t.\tGT\t0|1\t1|0\n")
        finally:
            writer.close()

    with pytest.raises(OSError):
        bcf = BCFWriter(dev_full, header)
        try:
            bcf.write_gt_ps_chunk(
                0,
                np.array([100], dtype=np.int64),
                [b"A,C"],
                [(None, 0)],
                np.array([[[2, 5], [4, 3]]], dtype=np.int32),
                np.array([[100, 100]], dtype=np.int32),
            )
        finally:
            bcf.close()


def _bcftools_body(path: Path) -> list[str]:
    proc = subprocess.run(["bcftools", "view", "-H", str(path)], check=True, capture_output=True, text=True)
    return [line for line in proc.stdout.splitlines() if line]


def test_a31_direct_bcf_matches_vcf_for_samples_founders_and_observations(tmp_path):
    """A31-10..11: direct BCF output matches VCF record-for-record across samples, founders, and observations."""
    positions = np.array([100, 250, 500, 900], dtype=np.int64)
    sites = SiteTable(
        contig="chr1",
        positions=positions,
        kept=np.array([True, False, True, True], dtype=np.bool_),
        removed_bits=np.array([0, 1, 0, 0], dtype=np.uint32),
        ref=np.array(["A", "C", "G", "T"]),
        alt=np.array(["G", "T", "A", "C"]),
        common=np.array([False, False, False, False], dtype=np.bool_),
        full_length=False,
        contig_length=1200,
        applied_rules=("minor_allele_depth",),
    )
    phase_pos = np.array([100, 500, 900], dtype=np.int64)
    calls = np.array(
        [
            [[0, 1], [1, 1], [-1, -1]],
            [[1, 0], [0, 0], [0, 1]],
        ],
        dtype=np.int8,
    )
    components = np.array([0, 0, 1], dtype=np.int32)
    breaks = [np.array([1], dtype=np.int64), np.array([0], dtype=np.int64)]
    sample_vcf = tmp_path / "samples.vcf.gz"
    sample_bcf = tmp_path / "samples.bcf"
    write_sample_phase(
        sample_vcf,
        sites,
        phase_pos,
        calls,
        components,
        ("s0", "s1"),
        synthetic=False,
        file_format="vcf.gz",
        phase_breaks=breaks,
    )
    write_sample_phase(
        sample_bcf,
        sites,
        phase_pos,
        calls,
        components,
        ("s0", "s1"),
        synthetic=False,
        file_format="bcf",
        phase_breaks=breaks,
    )
    assert _bcftools_body(sample_bcf) == _bcftools_body(sample_vcf)

    # Founder VCF vs direct BCF
    panels = [(np.array([100, 500], dtype=np.int64), np.array([[0, 1], [1, -1]], dtype=np.int8))]
    f_vcf = tmp_path / "founders.vcf.gz"
    f_bcf = tmp_path / "founders.bcf"
    write_founder_vcf(f_vcf, sites, panels, "founder_refit", synthetic=False, file_format="vcf.gz")
    write_founder_vcf(f_bcf, sites, panels, "founder_refit", synthetic=False, file_format="bcf")
    assert _bcftools_body(f_bcf) == _bcftools_body(f_vcf)

    # Multi-contig observations package (direct BCF splice; requires >= 3 observed samples)
    p1 = np.array([10, 50], np.int64)
    p2 = np.array([20, 80], np.int64)
    obs_names = ("s0", "s1", "s2")
    c1 = ContigReads("c1", obs_names, p1, np.array([[[4, 0], [2, 3]], [[0, 5], [1, 1]], [[2, 2], [3, 0]]], np.int32))
    c2 = ContigReads("c2", obs_names, p2, np.array([[[3, 1], [0, 0]], [[6, 0], [2, 2]], [[1, 4], [0, 3]]], np.int32))
    t1 = _minimal_truth(p1, np.zeros((3, 2, 2), dtype=np.int8), sample_ids=obs_names)
    t2 = _minimal_truth(p2, np.zeros((3, 2, 2), dtype=np.int8), sample_ids=obs_names)
    obs_map = {"c1": ObservationContig(c1, t1, 1000), "c2": ObservationContig(c2, t2, 1000)}
    ped = PedigreeTable(obs_names, (0, 0, 0), ("", "", ""), ("", "", ""))
    manifest = SimulationManifest(
        state=COMPLETE,
        requested_seed=7,
        seed=7,
        contigs=("c1", "c2"),
        identity={"test": "obs"},
        sample_ids=obs_names,
        observed=ped,
        generated=ped,
        populations=("",),
    )
    pkg = write_package(
        tmp_path / "obs_pkg",
        manifest,
        lambda name: obs_map[name],
        "[input]\nkind = 'vcf'\n",
        generator={"version": "4.45.0"},
        threads=2,
    )
    rows = _bcftools_body(pkg / "observations.bcf")
    assert len(rows) == 4
    assert [r.split("\t")[0] for r in rows] == ["c1", "c1", "c2", "c2"]
    assert [int(r.split("\t")[1]) for r in rows] == [10, 50, 20, 80]
    assert rows[0].split("\t")[-3:] == ["4,0", "0,5", "2,2"]
    assert rows[3].split("\t")[-3:] == ["0,0", "2,2", "0,3"]


def test_a31_contamination_header_quotes_special_chars_and_header_parses(tmp_path):
    """A31-03: special characters (, > = \") in sample/donor IDs are quoted cleanly so htslib keeps every header line."""
    decision = {
        "sample_ids": ("a,b", "c>d", 'e"f'),
        "alpha": np.array([0.05, 0.25, 0.40], dtype=np.float64),
        "error": np.array([0.001, 0.002, 0.003], dtype=np.float64),
        "z": np.array([0.5, 4.2, 8.1], dtype=np.float64),
        "flagged": np.array([False, True, True], dtype=np.bool_),
        "donor": np.array([-1, 0, 1], dtype=np.int32),
        "donor_alpha": np.array([0.0, 0.24, 0.39], dtype=np.float64),
        "correction_alpha": np.array([0.05, 0.24, 0.39]),
        "residual": np.array([0.5, 0.01, 0.02], dtype=np.float64),
        "interpret_with_care": np.array([False, False, True], dtype=np.bool_),
        "alpha_lower_bound": np.array([False, False, True], dtype=np.bool_),
    }
    extra = contamination_header(decision)
    assert 'ID="c>d"' in extra and 'Donor="a,b"' in extra
    assert 'ID="e\\"f"' in extra and 'Donor="c>d"' in extra
    full_header = (
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=1000>\n" + extra + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    )
    parsed = htslib_header(tmp_path / "hdr.bcf", full_header)
    assert parsed.count("##contamination=") == 2


def test_a31_place_index_false_unlinks_stale_index_and_unknown_bits_and_deterministic_tracks(tmp_path):
    """A31-04/05/07/08/12: stale index cleanup, unknown removed_bits rejection, 0-sample VCF, deterministic gzip."""
    final = tmp_path / "out.vcf.gz"
    stale_tbi = tmp_path / "out.vcf.gz.tbi"
    stale_csi = tmp_path / "out.vcf.gz.csi"
    stale_tbi.write_bytes(b"stale")
    stale_csi.write_bytes(b"stale")
    tmp_file = tmp_path / "tmp.vcf.gz"
    tmp_file.write_bytes(b"payload")
    place(tmp_file, final, file_format="vcf.gz", last_position=100, index=False)
    assert final.exists() and not stale_tbi.exists() and not stale_csi.exists()

    bad_sites = SiteTable(
        contig="chr1",
        positions=np.array([10], np.int64),
        kept=np.array([False], np.bool_),
        removed_bits=np.array([1 << 20], np.uint32),
        ref=np.array(["A"]),
        alt=np.array(["C"]),
        common=np.array([False], np.bool_),
        full_length=True,
        applied_rules=("minor_allele_depth",),
    )
    with pytest.raises(InvariantError, match="unknown"):
        bad_sites.filters()

    # 0-sample VCF omits FORMAT column
    good_sites = replace(
        bad_sites, kept=np.array([True], np.bool_), removed_bits=np.array([0], np.uint32), full_length=False
    )
    zero_vcf = tmp_path / "zero_samples.vcf.gz"
    write_sample_phase(
        zero_vcf,
        good_sites,
        np.array([10], np.int64),
        np.empty((0, 1, 2), np.int8),
        np.array([0], np.int32),
        (),
        synthetic=False,
        file_format="vcf",
    )
    with gzip.open(zero_vcf, "rt") as handle:
        text = handle.read()
    assert "\tFORMAT" not in text

    # Deterministic founder tracks gzip (mtime=0 -> byte-identical across writes)
    panels = [(np.array([10, 20], np.int64), np.array([[0, 1], [1, 0]], np.int8))]
    p1, p2 = tmp_path / "t1.tsv.gz", tmp_path / "t2.tsv.gz"
    write_founder_tracks(p1, "chr1", panels)
    write_founder_tracks(p2, "chr1", panels)
    assert p1.read_bytes() == p2.read_bytes()
    with gzip.open(p1, "rt") as handle:
        assert "chr1" in handle.read()


# ---------------------------------------------------------------------------------------------------------------------
# A32: outputs/reports/ & results/
# ---------------------------------------------------------------------------------------------------------------------


def test_a32_contamination_csv_order_finite_and_flagged_libraries(tmp_path):
    """A32-01/04: contamination.csv preserves input order with no 'nan'/'inf'; flagged_libraries handles ties & assessed."""
    decision = {
        "sample_ids": ("a_sample", "m_sample", "z_sample"),
        "alpha": np.array([float("nan"), 0.30, float("inf")], dtype=np.float64),
        "error": np.array([0.001, float("nan"), 0.002], dtype=np.float64),
        "z": np.array([0.1, 4.0, float("nan")], dtype=np.float64),
        "flagged": np.array([False, True, False], dtype=np.bool_),
        "donor": np.array([-1, 0, -1], dtype=np.int32),
        "donor_alpha": np.array([0.0, 0.28, 0.0], dtype=np.float64),
        "correction_alpha": np.array([0.0, 0.29, 0.0]),
        "residual": np.array([float("nan"), 0.02, float("inf")], dtype=np.float64),
        "interpret_with_care": np.array([False, False, False], dtype=np.bool_),
    }
    rows = contamination_rows(decision)
    assert rows[1][7] == "0.29000"  # mixture mean formatted in the report
    joined = ",".join(cell for row in rows for cell in row).lower()
    assert "nan" not in joined and "inf" not in joined

    fake_results = SimpleNamespace(
        contamination=lambda: decision,
        input_sample_ids=("z_sample", "a_sample", "m_sample"),
    )
    written = write_contamination(tmp_path, fake_results)
    with written[0].open() as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [r["sample"] for r in csv_rows] == ["z_sample", "a_sample", "m_sample"]
    assert "nan" not in written[0].read_text().lower()

    samples_df = pd.DataFrame(
        [
            {
                "contig": "c1",
                "sample": "a",
                "flagged": "1",
                "lrt": "10.0",
                "foreign_fraction": "0.5",
                "foreign_fraction_at_ceiling": "0",
            },
            {
                "contig": "c2",
                "sample": "a",
                "flagged": "1",
                "lrt": "12.0",
                "foreign_fraction": "0.5",
                "foreign_fraction_at_ceiling": "1",
            },
            {
                "contig": "c3",
                "sample": "a",
                "flagged": "0",
                "lrt": "NA",
                "foreign_fraction": "NA",
                "foreign_fraction_at_ceiling": "NA",
            },
            {
                "contig": "c1",
                "sample": "z",
                "flagged": "1",
                "lrt": "9.0",
                "foreign_fraction": "0.3",
                "foreign_fraction_at_ceiling": "0",
            },
        ]
    )
    flagged = flagged_libraries(samples_df, input_ids=("z", "a"))
    assert [r[0] for r in flagged] == ["z", "a"]
    a_row = flagged[1]
    assert a_row[1] == "2" and a_row[2] == "2" and a_row[4] == "1"


def test_a32_contig_pair_sharing_map_verification():
    """A32-02: verified_working_map rejects mismatched genetic maps."""
    m1 = ChromosomeGeneticMap("chr1", np.array([1.0, 1000.0]), np.array([0.0, 1.0]))
    m2 = ChromosomeGeneticMap("chr1", np.array([1.0, 1000.0]), np.array([0.0, 2.5]))
    gms1 = GeneticMapSet(maps={"chr1": m1})
    gms2 = GeneticMapSet(maps={"chr1": m2})
    fake_results = SimpleNamespace(
        manifest={"map_identities": {"chr1": json_digest(gms1.identity("chr1"))}, "parameters": {}},
    )
    assert verified_working_map(fake_results, gms1, "chr1") is m1
    with pytest.raises(SettingsError, match="configured map"):
        verified_working_map(fake_results, gms2, "chr1")


def test_a32_write_rows_columns_and_threadsafe_csv_field_limit(tmp_path):
    """A32-05/06: write_rows enforces explicit columns order; _raised_csv_field_limit is thread-safe and restores."""
    out = tmp_path / "ordered.csv"
    write_rows(out, [{"a": 1, "b": 2}, {"a": 3, "b": 4}], columns=("b", "a"))
    with out.open() as handle:
        rows = list(csv.reader(handle))
    assert rows == [["b", "a"], ["2", "1"], ["4", "3"]]

    big = tmp_path / "big.csv"
    big.write_text("col\n" + "x" * 200_000 + "\n")
    before = csv.field_size_limit()

    def worker(_):
        with _raised_csv_field_limit([big]):
            assert csv.field_size_limit() >= 200_000
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(worker, range(8)))
    assert csv.field_size_limit() == before


def test_a32_map_figure_empty_bins_and_results_refuses_store_location_with_exclude(tmp_path):
    """A32-08/10: map_figure survives empty bins; Results refuses StoreLocation + exclude_contigs."""
    empty = np.empty(0, dtype=np.float64)
    empty_curve = RecombinationMap(
        edges_bp=empty,
        crossover_count=empty,
        exposure_meiosis_bp=empty,
        expected_crossovers=empty,
        called_exposure_meiosis_bp=empty,
        called_rate_cM_per_Mb=empty,
        covered_bp=empty,
        effective_meioses=empty,
        rate_cM_per_Mb=empty,
        cM_on_covered_bp=empty,
        cumulative_observed_cM=empty,
    )
    fig = map_figure("chr1", empty_curve)
    assert fig is not None

    loc = StoreLocation(tmp_path, "run", (), ())
    with pytest.raises(SettingsError, match="exclude_contigs"):
        Results(tmp_path, checkpoints=loc, exclude_contigs=("chr1",))


def _make_edges(sample_ids, parents, children):
    p = np.asarray(parents, dtype=np.int32)
    c = np.asarray(children, dtype=np.int32)
    n = len(sample_ids)
    return ParentEdges(
        sample_ids=sample_ids,
        parents=p,
        children=c,
        slots=np.zeros(len(p), dtype=np.int8),
        observed_parent_minimum=np.zeros(n, dtype=np.int8),
        observed_parent_maximum=np.full(n, 2, dtype=np.int8),
    )


def test_a32_pedigree_report_retires_legacy_empty_csvs_and_guards_missing_map_scale(tmp_path):
    """A32-17 / Wave 1B guard: write_pedigree omits the 7 retired empty CSVs and tolerates absent map_scale."""

    @dataclass(frozen=True)
    class _MinimalViews:
        relationships: tuple = ()
        partial_relationships: tuple = ()
        complete_relationships: tuple = ()
        candidate_sets: tuple = ()
        parent_state_calls: tuple = ()
        parent_slots: tuple = ()
        diagnostics: tuple = ()
        call_explanations: tuple = ()
        chromosome_summary: tuple = ()
        search_diagnostics: tuple = ()
        budget_assessment: tuple = ()
        second_parent_sets: tuple = ()
        regime: str = "standard"

    sample_ids = ("s0", "s1")
    fake_ped = SimpleNamespace(
        sample_ids=sample_ids,
        views=_MinimalViews(),
        regime="standard",
        second_parent_sets=(),
        informative_contigs=("chr1",),
        omitted={},
        reach={},
        birth_order={},
        exclusion={"status": "ok"},
        eligibility={},
        material=None,
    )
    written = write_pedigree(tmp_path / "ped", fake_ped, input_ids=sample_ids)
    names = {p.name for p in written}
    retired = {
        "pedigree_trios.csv",
        "pedigree_pair_evidence.csv",
        "pedigree_families.csv",
        "pedigree_candidate_margins.csv",
        "pedigree_tier_summary.csv",
        "pedigree_sibling_guard.csv",
        "pedigree_ambiguity.csv",
    }
    assert names.isdisjoint(retired)
    assert not any((tmp_path / "ped" / f).exists() for f in retired)
    assert (tmp_path / "ped" / "pedigree" / "summary.json").exists()


# ---------------------------------------------------------------------------------------------------------------------
# A33: evaluation/
# ---------------------------------------------------------------------------------------------------------------------


def test_a33_empty_panel_preserves_component_index_and_stratum_conservation():
    """A33-01: skipping an empty panel preserves original component indices and stratum count conservation."""
    positions = np.array([10, 20, 30, 40], dtype=np.int64)
    truth = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int8)
    represented = np.ones((2, 4), dtype=np.bool_)
    empty_panel = (np.empty(0, dtype=np.int64), np.empty((2, 0), dtype=np.int8))
    good_panel = (positions, truth.copy())

    summary, comp_rows, match_rows = evaluate_founders(
        [empty_panel, good_panel], positions, truth, represented, contig="chr1", stage="founder_refit"
    )
    assert len(comp_rows) == 1
    assert comp_rows[0]["component"] == 1
    assert all(r["component"] == 1 for r in match_rows)
    assert summary["called_allele_errors"] == 0
    assert summary["components"] == 1

    counts = np.full((2, 4), 2, dtype=np.int32)
    strata = stratum_counts(
        [empty_panel, good_panel], match_rows, {"positions": positions, "haplotypes": truth}, counts
    )
    total_truth = sum(int(v["truth_alleles"]) for v in strata.values())
    total_correct = sum(int(v["correct"]) for v in strata.values())
    assert total_truth == 8 and total_correct == 8


def test_a33_write_evaluation_omits_qc_removed_positions_and_collect_sums_absent(tmp_path):
    """A33-02/11: write_evaluation strips qc_removed_positions from CSV; collect sums structurally_absent_cells."""
    report = new_report(1, ("s0",), ("founder_refit",), tmp_path / "ckpt")
    ev = (
        {"contig": "chr1", "qc_removed_positions": [10, 20, 30], "structurally_absent_cells": 7, "called_alleles": 100},
        [],
        [],
        [],
        [],
        [],
    )
    comp_rows, match_rows = collect(report, [ev])
    assert report["totals"]["structurally_absent_cells"] == 7
    out_dir = tmp_path / "eval_out"
    write_evaluation(out_dir, report, comp_rows, match_rows)
    with (out_dir / "chromosomes.csv").open() as handle:
        header = next(csv.reader(handle))
    assert "qc_removed_positions" not in header


def test_a33_phase_scores_fused_counts_bool_frame_undetermined_and_validation():
    """A33-04/05/11: fused called_alleles/absent_cells, bool frame_undetermined, monotonicity & edge bounds."""
    positions = np.array([100, 200, 300, 400], dtype=np.int64)
    truth_alleles = np.array(
        [
            [[0, 1], [1, 0], [0, 0], [1, 1]],
            [[1, 0], [0, 1], [1, 1], [0, 0]],
        ],
        dtype=np.int8,
    )
    calls = truth_alleles.copy()
    calls[0, 3, :] = -1
    components = np.array([0, 0, 0, 0], dtype=np.int32)
    counts_res = released_phase_counts(
        calls, truth_alleles, components, np.zeros((2, 4), dtype=np.int8), positions, return_allele_counts=True
    )
    # 2 samples x 4 sites x 2 alleles = 16; 2 missing -> 14 called alleles
    assert counts_res[-2] == 14
    assert counts_res[-1] == 0

    truth = _minimal_truth(positions, truth_alleles)
    # Boolean frame_undetermined array works cleanly (undetermined_bit=None path)
    phase = PhaseArrays(
        sample_ids=("s0", "s1"),
        positions=positions,
        calls=calls,
        component_ids=components,
        frame_undetermined=np.zeros((2, 4), dtype=np.bool_),
    )
    summary, group_rows = phase_scores(phase, truth, ("s0", "s1"), None, contig="chr1")
    assert summary["called_alleles"] == 14
    assert len(group_rows) == 1 and group_rows[0]["parent_group"] == "all"

    # Non-strictly-increasing phase positions raise InputError
    bad_phase = PhaseArrays(
        sample_ids=("s0", "s1"),
        positions=np.array([100, 200, 200, 400], np.int64),
        calls=calls,
        component_ids=components,
    )
    with pytest.raises(InputError, match="increasing"):
        phase_scores(bad_phase, truth, ("s0", "s1"), None, contig="chr1")

    # Negative edge index in pedigree_counts raises InputError
    ped_truth = PedigreeTable(("s0", "s1"), (0, 1), ("", "s0"), ("", ""))
    ped_calls = PedigreeCalls(
        state=np.array([0, 1], dtype=np.int8),
        parents=np.array([[-1, -1], [0, -1]], dtype=np.int32),
        status=("neither", "one"),
    )
    with pytest.raises(InputError, match="out of range"):
        pedigree_counts(
            ("s0", "s1"),
            ped_calls,
            ped_truth,
            ("s0", "s1"),
            edges=_make_edges(("s0", "s1"), [-1], [1]),
        )


def test_a33_represented_ancestry_and_segment_rows_t_and_duplicate_stages():
    """A33-03/08/09: represented_ancestry == (copy_counts > 0), _segment_rows_t parity, duplicate stage rejection."""
    positions = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    painting = TruthPainting(
        offsets=np.array([0, 2, 3], dtype=np.int64),
        start=np.array([0, 2, 0], dtype=np.int64),
        end=np.array([2, 5, 5], dtype=np.int64),
        hap1=np.array([0, 1, 2], dtype=np.int32),
        hap2=np.array([1, 2, 0], dtype=np.int32),
    )
    assert_array_equal(represented_ancestry(painting, positions, 3), copy_counts(painting, positions, 3) > 0)

    truth = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 0, 1, 1, 0]], dtype=np.int8)
    truth_t = np.ascontiguousarray(truth.T)
    panel_list = nb.typed.List([np.array([[0, 1, 1, 0, 1], [1, 0, 1, 1, 0]], dtype=np.int8)])
    index_list = nb.typed.List([np.arange(5, dtype=np.int64)])
    tasks = np.array([[0, 0], [0, 1]], dtype=np.int64)
    r1 = _segment_rows(panel_list, index_list, truth, tasks, 2.0)
    r2 = _segment_rows_t(panel_list, index_list, truth_t, tasks, 2.0)
    for a, b in zip(r1, r2, strict=True):
        assert_array_equal(a, b)

    class DummyReader:
        contigs = ("chr1",)
        checkpoints = Path("/tmp/unused")

        def simulation_manifest(self):
            ped = PedigreeTable(("s0",), (0,), ("",), ("",))
            return SimpleNamespace(state=COMPLETE, seed=1, sample_ids=("s0",), contigs=("chr1",), observed=ped)

    with pytest.raises(InputError, match="unique"):
        plan_evaluation(DummyReader(), stages=("founder_refit", "founder_refit"))


# ---------------------------------------------------------------------------------------------------------------------
# A34: simulation/
# ---------------------------------------------------------------------------------------------------------------------


def test_a34_exogenous_share_invariant_across_snp_density_and_site_loss():
    """A34-B01: exogenous share stays near configured target across sparse/dense SNPs and site_loss_fraction > 0."""
    for density in (200, 5000):
        n_sites = density * 2
        positions = np.sort(
            np.random.default_rng(11).choice(np.arange(1, 2_000_001, dtype=np.int64), size=n_sites, replace=False)
        )
        zeros = np.zeros((25, n_sites), dtype=np.int8)
        model = ReadModel(
            read_length_bp=150,
            exogenous_read_share=0.05,
            exogenous_sample_fraction=1.0,
            exogenous_window_fraction=0.05,
            exogenous_window_bp=500,
            exogenous_alt_probability=1.0,
            site_loss_fraction=0.2,
            error_rate=1e-9,
        )
        inp = read_inputs(zeros, zeros, positions, 10.0, model, np.random.default_rng(7))
        inp = replace(inp, exogenous_share=np.full(25, 0.05))
        counts = read_rows(inp, 0, 25)
        realised = float(counts[:, :, 1].sum() / counts.sum())
        assert 0.025 < realised < 0.085, f"density={density}/Mb gave realised exo share {realised:.4f}"


def test_a34_depth_cv_and_miss_sample_cv_are_genome_wide_across_contigs():
    """A34-B02: depth_cv and miss_sample_cv draw consistent per-sample library factors across contigs."""
    templates = [
        FounderTemplate(1 + 500 * np.arange(80, dtype=np.int64), alleles=np.zeros((6, 80), dtype=np.int8))
        for _ in range(2)
    ]
    maps = [ChromosomeGeneticMap(c, default_rate_cm_per_mb=10.0) for c in ("c1", "c2")]
    cfg = SimulationConfig(
        ("c1", "c2"),
        seed=17,
        cohorts=(30,),
        depth=8.0,
        reads=ReadModel(depth_cv=0.35),
        source=SourceSpec(file=Path("unused")),
    )
    t0 = prepare_contig(cfg, 17, 0, maps, None, (), (), templates[0])
    t1 = prepare_contig(cfg, 17, 1, maps, None, (), (), templates[1])
    in0, in1 = contig_read_inputs(t0), contig_read_inputs(t1)
    assert_array_equal(in0.factor, in1.factor)
    assert float(np.std(in0.factor) / np.mean(in0.factor)) > 0.15

    n_s, n_l = 80, 400
    dosage = np.ones((n_s, n_l), dtype=np.int8)
    counts = np.full((n_s, n_l, 2), 4, dtype=np.int32)
    pos = 1 + 100 * np.arange(n_l, dtype=np.int64)
    ids = tuple(f"S{i}" for i in range(n_s))
    art = ArtefactModel(
        enabled=True, hard_sites=0.0, stretch_cover=0.0, miss=0.25, miss_sample_cv=0.8, systematic_sites=0.0
    )
    r1 = apply_artefacts(dosage, counts, pos, 99, "chr1", ids, art, heterozygote_alt_probability=0.5).missed.mean(
        axis=1
    )
    r2 = apply_artefacts(dosage, counts, pos, 99, "chr2", ids, art, heterozygote_alt_probability=0.5).missed.mean(
        axis=1
    )
    corr = float(np.corrcoef(r1, r2)[0, 1])
    assert corr > 0.75, f"expected genome-wide miss_sample_cv correlation > 0.75, got {corr:.3f}"


@pytest.mark.parametrize("geometry", ["independent", "paired", "long"])
def test_a34_donor_deletions_honored_in_mixups_and_foreign_collapsed(geometry):
    """A34-B03: 100% mix-up from a hom-deleted donor emits 0 reads across all 3 samplers; foreign collapsed works."""
    sites = 120
    positions = 1 + 50 * np.arange(sites, dtype=np.int64)
    h0 = np.zeros((2, sites), dtype=np.int8)
    h1 = np.zeros((2, sites), dtype=np.int8)
    h0[1, :] = 1
    h1[1, :] = 1
    present = np.ones((2, 2, sites), dtype=np.bool_)
    present[1, :, 20:80] = False
    copies = np.full((2, 2, sites), -1, dtype=np.int8)
    structure = StructureReads(present, copies, np.array([0]), np.empty(0, dtype=np.int64))

    geo_kw = dict(
        independent={},
        paired=dict(read_length_bp=120, fragment_mean_bp=240, fragment_sd_bp=20),
        long=dict(long_read_mean_bp=600, long_read_length_sigma=0.2),
    )[geometry]
    model = ReadModel(error_rate=1e-6, **geo_kw)
    inp = read_inputs(h0, h1, positions, 15.0, model, np.random.default_rng(31))
    mixed = replace(
        inp,
        structure=structure,
        contamination_share=np.array([1.0, 0.0]),
        contamination_donor=np.array([1, -1]),
    )
    out = read_rows(mixed, 0, 2)
    assert not out[0, 20:80].any()
    assert not out[1, 20:80].any()
    assert out[0, :20, 1].sum() > 50

    if geometry != "independent":
        f_model = ReadModel(error_rate=1e-6, foreign_read_share=0.25, **geo_kw)
        z = np.zeros((2, sites), dtype=np.int8)
        f_in = read_inputs(z, z, positions, 20.0, f_model, np.random.default_rng(41))
        f_in = replace(
            f_in,
            collapsed_start=np.array([1], dtype=np.int64),
            collapsed_end=np.array([int(positions[-1]) + 1], dtype=np.int64),
            collapsed_copies=np.array([[0], [2]], dtype=np.int8),
            collapsed_allele=np.ones(sites, dtype=np.int8),
        )
        f_out = read_rows(f_in, 0, 2)
        assert f_out[0, :, 1].sum() > 100


def test_a34_tandem_dup_anchor_and_no_phantom_last_bp_plus_1_switch():
    """A34-B04: tandem dup at right edge of unlinked variant anchors inside; terminal variant adds no last_bp+1 switch."""
    st_int = ContigStructure(
        contig="c1",
        kind=np.array([UNLINKED, DUPLICATION], dtype=np.int8),
        start=np.array([300, 600], dtype=np.int64),
        end=np.array([700, 700], dtype=np.int64),
        target=np.array([0, 700], dtype=np.int64),
        carriers=np.array([[True, True], [False, False]], dtype=np.bool_),
        seed=1,
        paralog_divergence=0.0,
    )
    assert int(st_int.anchor[1]) == 699
    m0 = founder_mosaic(1.0, 0, 0)
    m1 = founder_mosaic(1.0, 1, 1)
    child_hap = Mosaic(
        np.array([1.0, 300.0, 700.0]),
        np.array([1, 0, 1], dtype=np.int32),
        np.array([1, 0, 1], dtype=np.int32),
        np.empty(0, dtype=np.int64),
    )
    carries = haplotype_carriers([(child_hap, m1)], st_int)
    assert bool(carries[0, 0, 1]) is True

    st_term = ContigStructure(
        contig="c1",
        kind=np.array([UNLINKED], dtype=np.int8),
        start=np.array([500], dtype=np.int64),
        end=np.array([1001], dtype=np.int64),
        target=np.array([0], dtype=np.int64),
        carriers=np.array([[True], [False]], dtype=np.bool_),
        seed=1,
        paralog_divergence=0.0,
        last_bp=1000,
    )
    mosaic, _, switches = structured_transmit(
        (m0, m1),
        0,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.int64),
        np.array([1, 1000], dtype=np.int64),
        st_term,
        (1,),
    )
    assert np.all(switches <= 1000.0)
    assert np.all(mosaic.starts <= 1000.0)


def test_a34_draw_sites_per_mb_uses_extent_span_and_coalescent_sv_no_dead_variants():
    """A34-B05/B06: per_mb scales by span (hi - lo + 1); coalescent copy SVs have 0 dead 0-carrier entries."""
    extent = Extent(10_000_001.0, 20_000_000.0)
    cmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.5)
    pos, _ = draw_sites(
        extent, cmap, np.array([0.0]), np.array([1.0]), Profile(), SiteMode(per_mb=100.0), np.random.default_rng(5)
    )
    assert 850 <= len(pos) <= 1150

    pops = (
        PopulationSpec("root", 5000.0),
        PopulationSpec("pop", 5000.0, "root", 20_000.0),
        PopulationSpec("ref", 5000.0, "root", 20_000.0),
    )
    cfg = SimulationConfig(
        ("chr1",),
        seed=19,
        cohorts=(4,),
        length_bp=3_000_000,
        source=SourceSpec(kind="coalescent", populations=pops, reference_population="ref"),
        stocks=(StockSpec("s", "pop", 4, 4, 1),),
        founders=(("s", 2),),
        sites=SiteSpec(per_mb=15.0),
        structure=StructureModel.preset(),
    )
    recs, order = prepare_stocks(cfg, 19, None)
    task = prepare_contig(cfg, 19, 0, [ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.5)], None, recs, order)
    copy_cols = (task.structure.kind == DELETION) | (task.structure.kind == DUPLICATION)
    assert int(copy_cols.sum()) > 10
    assert int((task.structure.carriers[:, copy_cols].sum(axis=0) == 0).sum()) == 0


def test_a34_stretch_stationarity_chimera_min_seg_per_contig_rate_and_negative_seed():
    """A34-B07/B08/B09/B10: stationary stretch rate, chimera min_seg, per-contig map fallback, negative seed."""
    h = np.zeros((250, 8000), dtype=np.int8)
    _, _, marked = inject(h, h, 0.05, "stretch", 13, tuple(f"s{i}" for i in range(250)))
    assert 0.035 < float(marked[:, :50].mean()) < 0.070
    assert 0.040 < float(marked[:, 1000:].mean()) < 0.062

    rng = np.random.default_rng(7)
    n_reads = 20_000
    m = ReadModel(long_read_mean_bp=3000.0, long_read_length_sigma=0.9, chimera_share=0.95, chimera_min_segment_bp=500)
    starts = rng.integers(1, 100_000, size=n_reads)
    lengths = np.clip(np.rint(np.exp(rng.normal(7.6, 0.9, size=n_reads))), 200, 10_000).astype(np.int64)
    which = rng.integers(0, 2, size=n_reads)
    err = np.full(n_reads, 0.01)
    _, out_len, *_ = _chimera_split(rng, starts, lengths, which, err, None, None, m, 1, 100_000, {})
    # Check all partner pieces (second half of returned array) + chimeric originals: every non-zero chimeric segment >= 500
    partners = out_len[n_reads:]
    assert np.all(partners[partners > 0] >= 500)

    tpls = [
        FounderTemplate(1 + 1000 * np.arange(500, dtype=np.int64), alleles=np.zeros((4, 500), np.int8))
        for _ in range(2)
    ]
    maps = [
        ChromosomeGeneticMap("c1", default_rate_cm_per_mb=0.0),
        ChromosomeGeneticMap("c2", default_rate_cm_per_mb=100.0),
    ]
    cfg = SimulationConfig(("c1", "c2"), seed=23, cohorts=(20,), source=SourceSpec(file=Path("unused")))
    t_c1 = prepare_contig(cfg, 23, 0, maps, None, (), (), tpls[0])
    t_c2 = prepare_contig(cfg, 23, 1, maps, None, (), (), tpls[1])
    assert len(t_c1.crossovers.positions) == 0
    assert len(t_c2.crossovers.positions) > 5

    with pytest.raises(SettingsError, match="nonnegative"):
        SimulationConfig(("c1",), seed=-5, source=SourceSpec(file=Path("unused")))
    with pytest.raises(SettingsError, match="integer"):
        SimulationConfig(("c1",), seed=True, source=SourceSpec(file=Path("unused")))


def test_adv1_p2_write_sample_phase_none_breaks_zero_component_and_empty(tmp_path):
    """ADV-1 P2 #3: write_sample_phase(..., phase_breaks=None) with N>=3 handles 0-component and L=0 contigs."""
    pos = np.array([10, 20, 30], dtype=np.int64)
    st = SiteTable(
        contig="chr1",
        positions=pos,
        kept=np.ones(3, dtype=bool),
        removed_bits=np.zeros(3, dtype=np.uint8),
        ref=np.array(["A", "C", "G"]),
        alt=np.array(["C", "T", "A"]),
        common=np.full(3, -1, dtype=np.int8),
        full_length=True,
        contig_length=100,
        site_filter="on",
    )
    calls = np.zeros((3, 3, 2), dtype=np.int8)
    comps = np.full(3, -1, dtype=np.int32)
    for ext, fmt in (("vcf.gz", "vcf"), ("bcf", "bcf")):
        out = tmp_path / f"nocomp.{ext}"
        write_sample_phase(out, st, pos, calls, comps, ("s0", "s1", "s2"), synthetic=True, file_format=fmt)
        assert out.is_file()
    st_empty = SiteTable(
        contig="chr1",
        positions=np.empty(0, dtype=np.int64),
        kept=np.empty(0, dtype=bool),
        removed_bits=np.empty(0, dtype=np.uint8),
        ref=np.empty(0, dtype="<U1"),
        alt=np.empty(0, dtype="<U1"),
        common=np.empty(0, dtype=np.int8),
        full_length=True,
        contig_length=100,
        site_filter="on",
    )
    for ext, fmt in (("vcf.gz", "vcf"), ("bcf", "bcf")):
        out = tmp_path / f"empty.{ext}"
        write_sample_phase(
            out,
            st_empty,
            np.empty(0, dtype=np.int64),
            np.zeros((3, 0, 2), dtype=np.int8),
            np.empty(0, dtype=np.int32),
            ("s0", "s1", "s2"),
            synthetic=True,
            file_format=fmt,
        )
        assert out.is_file()
