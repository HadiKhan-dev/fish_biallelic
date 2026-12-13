"""Report boundaries preserve the released records and their respective axes."""

import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import InheritedSegment
from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.phase import PhaseSummary
from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit, RefitMoveSource
from haplotype_reconstruction.core.ties import TieCount, TieCounts
from haplotype_reconstruction.engine.graph import ResultRef, TaskKey
from haplotype_reconstruction.outputs.reports import painting, pedigree, quality, recombination, relatedness, tables, tasks, ties
from haplotype_reconstruction.results.reader import TieSource
from haplotype_reconstruction.science.refit.run import summary as refit_summary
from tests.methods.export import _builders as B


def _rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.method_unit("ou11")
def test_reports_schedule_checked_per_contig_products_before_ordered_gathers(tmp_path):
    contigs = ("chr2", "chr1")
    reader = SimpleNamespace(contigs=contigs)
    sources = {name: tuple(TaskKey(name, "publish", contig) for contig in contigs)
               for name in ("painting", "recombination", "phase", "refit")}
    done = TaskKey("export", "complete")
    sources["complete"] = (done,)
    plan = tasks.run_tasks(reader, tmp_path, sources, reverse_conventions=True)
    indexed = {(task.key.round, task.key.scope): task for task in plan}

    def collectors(name):
        return tuple(indexed[name, contig].key for contig in contigs)

    for position, contig in enumerate(contigs):
        read = indexed["recombination", contig]
        assert read.function is recombination.contig_recombination
        assert read.depends_on == (sources["recombination"][position],)
        assert indexed["ties", contig].depends_on == (sources["painting"][position], sources["refit"][position])
    write = indexed["recombination", "run"]
    assert write.depends_on == collectors("recombination")
    assert write.args[-1] == tuple(ResultRef(key) for key in write.depends_on)
    assert indexed["phase", "run"].depends_on == sources["phase"]
    assert indexed["ties", "run"].depends_on == (done, *collectors("ties"))
    assert indexed["ties", "run"].kwargs["reverse_conventions"] is True
    assert ("quality", "run") not in indexed


def _painting():
    panel = B.make_component_panel([10, 20, 40], np.array([[0, -1, 1], [1, 0, 0], [-1, -1, -1]]))
    component = B.make_component_painting(
        panel=panel, edges=[10, 41], eligible=[True, True, False],
        labels=np.array([[[0], [0]], [[-1], [-1]], [[-1], [-1]]]),
        status=np.array([
            [[TrackStatus.SINGLETON_NAMED], [TrackStatus.SINGLETON_NAMED]],
            [[TrackStatus.POOLED_EQUIVALENCE], [TrackStatus.LOW_POSTERIOR_ABSTENTION]],
            [[TrackStatus.INELIGIBLE_NO_EVIDENCE], [TrackStatus.INELIGIBLE_NO_EVIDENCE]],
        ]),
        member_ids=np.array([[[0], [0]], [[1], [2]], [[2], [2]]]),
        member_sets=((0,), (0, 1), ()), switch_counts=[2, 6, 0],
    )
    return B.make_painting(sample_ids=("a", "b", "c"), components=(component,))


@pytest.mark.method_unit("ou12")
def test_founder_support_counts_each_carrier_once_and_excludes_withheld_alleles():
    product = _painting()
    observed = np.array([[True, False, True], [True, True, False], [False, False, False]])
    summaries, windows, searches = painting.founder_support_tables(
        product, np.array([10, 20, 40]), observed, (), window_sites=2,
    )
    first, second, missing = summaries
    assert [row["Founder"] for row in summaries] == ["0", "1", "2"]
    assert first["CalledAlleles"] == 2 and first["MissingAlleles"] == 1
    assert first["ObservedCarrierSamples"] == first["MinimumObservedCarriers"] == 1
    assert first["ObservedPooledCandidateSamples"] == 1
    assert first["MeanObservedPooledCandidates"] == 0.5  # One counted site out of two.
    assert second["CalledSitesWithoutObservedNamedOrPooledCandidate"] == 1
    assert missing["MissingAlleles"] == 3 and missing["MeanObservedCarriers"] is None
    assert missing["MinimumObservedCarriers"] is None
    assert [(row["FirstVariant1Based"], row["LastVariant1Based"]) for row in windows[:2]] == [(10, 20), (40, 40)]
    assert searches == []


@pytest.mark.method_unit("ou13")
def test_painting_diagnostics_keep_context_search_counts_and_the_eligible_cohort_separate():
    product = _painting()
    keep = B.JoinSummaryStub(B.JoinCountStub(3, 1), 2)
    context = B.JoinSummaryStub(B.JoinCountStub(7, 2), 4)
    row, = painting.founder_count_table(product, [(2, 20, 50, keep)], [(1, 5, 15, context)])
    assert row["JoinCountCycles"] == 3 and row["FeedbackJoinCountCycles"] == 7
    assert row["UndecidedCountCycles"] == 3
    assert row["FounderCountAmbiguous"] is None

    by_sample = painting.sample_switch_table(product, ("b", "c", "a"))
    assert by_sample.SampleID.tolist() == ["b", "c", "a"]
    assert by_sample.SampleIndex.tolist() == [0, 1, 2]
    assert by_sample.CohortMedianSwitches.tolist() == [4.0] * 3  # Exact median of the two eligible counts.
    ratios = by_sample.SwitchesOverCohortMedian.to_numpy()
    assert_allclose(ratios[[0, 2]], [1.5, 0.5], rtol=1e-9, atol=1e-10)
    assert np.isnan(ratios[1])


@pytest.mark.method_unit("ou14")
def test_relatedness_tables_preserve_input_order_and_empty_unsequenced_slots(tmp_path):
    written = relatedness.write_relatedness(tmp_path, B.make_relatedness(), ("d", "b", "a", "c"))
    assert [path.name for path in written] == ["families.csv", "half_sib_links.csv", "summary.json"]
    rows = _rows(written[0])
    assert [row["sample"] for row in rows] == ["d", "b", "a", "c"]
    assert [row["parent_slot1"] for row in rows] == ["", "c", "c", ""]
    assert all(row["parent_slot2"] == "" for row in rows)
    stats = json.loads(written[-1].read_text())
    assert stats["sequenced_parent_slots"] == 1
    assert list(stats["chromosome_sites"]) == ["chr1", "chr2"]


@pytest.mark.method_unit("ou15")
def test_pedigree_report_publishes_typed_views_in_input_order_without_recomputing_slots(tmp_path):
    product = B.make_pedigree()
    rendered = pedigree.render(product.views, product.sample_ids)
    assert tuple(rendered)[:4] == (
        "relationships", "partial_relationships", "complete_relationships", "candidate_sets",
    )
    paths = {path.name: path for path in pedigree.write_pedigree(tmp_path, product, ("c", "b", "a"))}
    name = "relationships"
    original = rendered[name]
    expected = tables.frame_in_input_order(original, ("c", "b", "a")).fillna("")
    rows = _rows(paths[f"{name}.csv"])
    for row, (_, source) in zip(rows, expected.iterrows(), strict=True):
        assert row["sample"] == source["Sample"]
        assert row["parent1"] == source["Parent1"]
        assert row["parent2"] == source["Parent2"]
        assert row["parent_slot_basis"] == (source["ParentSlotBasis"] or "")
    data = json.loads(paths["summary.json"].read_text())
    assert next(iter(data)) == "regime" and data["regime"] == product.regime


@pytest.mark.method_unit("ou16")
def test_quality_absence_skips_both_tables_and_segments_keep_record_order(tmp_path):
    segments = (
        InheritedSegment(0, 2, 10, 20, 2.0, 3, 0.25, 0.33),
        InheritedSegment(1, -1, 30, 50, 1.0, 2, 0.5, None),
    )
    decisions = B.make_evidence_decisions(segments=segments, flagged=(False, True, False))
    reader = SimpleNamespace(manifest={"sample_ids": ("a", "b", "c")}, input_sample_ids=("c", "b", "a"),
                             evidence_summary=lambda contig: decisions)
    _, part = quality.contig_quality(tmp_path, reader, "chr1")
    samples, intervals = _rows(part["samples"]), _rows(part["segments"])
    assert [row["sample"] for row in samples] == ["c", "b", "a"]
    assert [row["flagged"] for row in samples] == ["0", "1", "0"]
    assert [row["sample"] for row in intervals] == ["a", "b"]
    assert [row["partner"] for row in intervals] == ["c", "-"]
    reader.evidence_summary = lambda contig: B.make_evidence_decisions(with_sample_qc=False)
    assert quality.contig_quality(tmp_path, reader, "chr2") == ("chr2", {})


@pytest.mark.method_unit("ou17")
def test_refit_and_phase_summary_keep_contig_order_and_missing_diagnostics(tmp_path):
    product = FounderRefit(contig="chr2", sample_ids=("a", "b"), components=(), excluded_samples=("b",))
    yield_only_comp = ComponentRefit(
        released=np.array([[-1, 1]], dtype=np.int8),
        inference=np.array([[-1, 1]], dtype=np.int8),
        changed_rows=np.array([0], dtype=np.int64),
        changed_sites=np.array([0], dtype=np.int64),
        gain_nats=np.array([np.nan], dtype=np.float64),
        filled=np.array([False]),
        move_source=np.array([int(RefitMoveSource.YIELD_ONLY)], dtype=np.uint8),
        yield_reversed_alleles=2,
    )
    other = FounderRefit(
        contig="chr1", sample_ids=("a", "b"), components=(yield_only_comp,), excluded_samples=(), guard_sites=3,
    )
    mixed_comp = ComponentRefit(
        released=np.array([[1, -1, 0]], dtype=np.int8),
        inference=np.array([[1, -1, 0]], dtype=np.int8),
        changed_rows=np.array([0, 0, 0], dtype=np.int64),
        changed_sites=np.array([0, 1, 2], dtype=np.int64),
        gain_nats=np.array([9.0, np.nan, 14.0], dtype=np.float64),
        filled=np.array([False, False, False]),
        move_source=np.array(
            [int(RefitMoveSource.PRIMARY), int(RefitMoveSource.YIELD_ONLY), int(RefitMoveSource.PRIMARY)],
            dtype=np.uint8,
        ),
        yield_reversed_alleles=1,
    )
    mixed = FounderRefit(contig="chr3", sample_ids=("a", "b"), components=(mixed_comp,), excluded_samples=(), guard_sites=1)

    refit = tables.write_founder_refit(tmp_path, [refit_summary(product), refit_summary(other), refit_summary(mixed)])
    rows = _rows(refit)
    assert tuple(rows[0].keys()) == tables.REFIT_SUMMARY_COLUMNS
    assert tables.REFIT_SUMMARY_COLUMNS[-3:] == ("guard_sites", "yield_changed_alleles", "yield_reversed_alleles")
    assert [row["contig"] for row in rows] == ["chr2", "chr1", "chr3"]
    assert [row["excluded_samples"] for row in rows] == ["1", "0", "0"]
    assert [row["guard_sites"] for row in rows] == ["0", "3", "1"]
    assert [row["yield_changed_alleles"] for row in rows] == ["0", "1", "1"]
    assert [row["yield_reversed_alleles"] for row in rows] == ["0", "2", "1"]
    assert rows[0]["median_changed_gain_nats"] == ""
    assert rows[1]["median_changed_gain_nats"] == ""
    assert_allclose(float(rows[2]["median_changed_gain_nats"]), 11.5, rtol=1e-9, atol=1e-10)
    assert _rows(refit.with_name("excluded_samples.csv")) == [{"contig": "chr2", "item": "0", "sample": "b"}]

    phase = PhaseSummary(
        contig="chr2", samples=2, sites=3, components=1, sweeps=5, settled=True, objective=-1.0,
        junction_candidates=1, withheld_joins=0, tie_breaks=1, called_alleles=12, phased_heterozygotes=4,
        unphased_heterozygotes=1, phase_sets=2,
    )
    phase_csv = tables.write_family_phase(tmp_path, [phase, replace(phase, contig="chr1", elapsed_seconds=1.25)])
    rows = _rows(phase_csv)
    assert [row["contig"] for row in rows] == ["chr2", "chr1"]
    assert [row["sweeps"] for row in rows] == ["5", "5"]
    assert [row["elapsed_seconds"] for row in rows] == ["", "1.25"]


@pytest.mark.method_unit("ou18")
def test_recombination_rows_and_plot_share_map_bins_and_preserve_unexposed_rates():
    product = B.make_recombination()
    calls, spans, edges = recombination.meiosis_tables(product)
    assert [(row["parent"], row["child"]) for row in edges] == [("p0", "c0"), ("p1", "c1")]
    assert [(row["reported_left_bp"], row["reported_right_bp"]) for row in calls] == [
        (80_000, 220_000), (480_000, 620_000),
    ]
    assert [row["called_crossovers"] for row in edges] == [2, 0]
    assert [row["parent_slot"] for row in spans] == [0, 1]
    frame = recombination.map_table(product.map)
    assert np.isnan(frame["rate_cM_per_Mb"][1])
    plot = recombination.map_figure("chr1", product.map)
    expected, called = plot.axes[0].lines
    assert_array_equal(expected.get_xdata(), [0.5, 1.5])
    assert_array_equal(expected.get_ydata(), frame["rate_cM_per_Mb"])
    assert_array_equal(called.get_ydata(), frame["called_rate_cM_per_Mb"])
    assert_allclose(plot.axes[1].patches[0].get_data().values, [2.0, 0.0], atol=1e-10)


@pytest.mark.method_unit("ou19")
def test_tie_reports_follow_configured_contig_stage_and_kind_order(tmp_path):
    def counters(*entries):
        return TieCounts(tuple(TieCount(*entry) for entry in entries))

    inputs = (
        TieSource("assembly/l1/join", (counters(("assembly.join", 3, 1, 0, 0)),)),
        TieSource("evidence", (counters(("ev.depth.mode", 2, 1, 0, 0), ("ev.balance", 4, 0, 0, 1)),)),
        TieSource("assembly/final", (counters(("assembly.join", 3, 1, 0, 0)),)),
    )
    reader = SimpleNamespace(tie_sources=lambda contig: inputs if contig == "chr2" else inputs[:1],
                             pedigree_ties=lambda: counters(("pedigree.score", 5, 1, 0, 0)))
    paths = ties.write_ties(tmp_path, reader, ("chr2", "chr1"), reverse_conventions=True)
    rows = _rows(paths[0])
    assert [(row["contig"], row["stage"], row["kind"]) for row in rows] == [
        ("chr2", "evidence", "ev.balance"), ("chr2", "evidence", "ev.depth.mode"),
        ("chr2", "assembly", "assembly.join"), ("chr1", "assembly", "assembly.join"),
        ("run", "pedigree", "pedigree.score"),
    ]
    data = json.loads(paths[1].read_text())
    assert data["reverse_conventions"] is True
    assert data["kinds"]["assembly"]["assembly.join"]["decisions"] == 6
