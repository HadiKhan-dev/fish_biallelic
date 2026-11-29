"""OU31: evaluation orchestration — stage vocabulary, selection, rows, summary and tables (docs/methods/evaluation.md#ou31).

Stage selection (`available`, `all`, explicit stages), manifest contig order preservation, original-axis StagePanel
validation, working-set byte estimates, pooled aggregate ratios and N50s (never averages of contig metrics), strict
summary JSON (null for undefined, NaN refused), and CSV union-of-keys / empty-row newline conventions.
"""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.pedigree import PedigreeCalls
from haplotype_reconstruction.core.errors import InputError, InvariantError
from haplotype_reconstruction.evaluation.evaluate import (
    INTERPRETATION,
    SITE_QC_INTERPRETATION,
    collect,
    evaluate_chromosome,
    new_report,
    plan_evaluation,
    write_evaluation,
)
from haplotype_reconstruction.evaluation.parameters import PHASE_METRIC, TASK_ALLOWANCE_BYTES
from haplotype_reconstruction.evaluation.tasks import (
    ChromosomeInput,
    EvaluationTask,
    evaluate_task,
)
from haplotype_reconstruction.results.panels import EVALUATION_STAGES, FOUNDER_STAGES, StagePanel
from haplotype_reconstruction.simulation.truth import IN_PROGRESS
from tests.methods.evaluation._builders import (
    StubEvaluationReader,
    StubPedigree,
    make_complete_manifest,
    make_contig_truth,
    make_parent_edges,
    make_phase_arrays,
    make_recombination,
)

pytestmark = pytest.mark.method_unit("ou31")


def _tiny_reader(tmp_path, *, manifest=None, stages_by_contig=None, with_pedigree=True, with_phase=(), with_recomb=()):
    samples = ("S0", "S1")
    contigs = ("c1", "c2")
    positions = np.array([100, 200, 300, 400], dtype=np.int64)
    founders = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int8)
    alleles = np.zeros((2, 4, 2), dtype=np.int8)
    alleles[:, :, 1] = 1
    truths = {c: make_contig_truth(samples, positions, alleles, founders) for c in contigs}
    panel = StagePanel(positions, founders)
    stages_by_contig = stages_by_contig or {
        "c1": ("discovery", "assembly_l1", "founder_refit"),
        "c2": ("discovery", "painting"),
    }
    panels = {(c, st): (panel,) for c, sts in stages_by_contig.items() for st in sts}
    ped = None
    if with_pedigree:
        calls = PedigreeCalls(
            state=np.array([0, 0], dtype=np.int8),
            parents=np.full((2, 2), -1, dtype=np.int64),
            status=("zero", "zero"),
        )
        ped = StubPedigree(samples, calls, make_parent_edges(samples, ()))
    phases = {c: make_phase_arrays(samples, positions, alleles) for c in with_phase}
    recombs = {c: make_recombination(c, samples, ()) for c in with_recomb}
    if manifest is None:
        manifest = make_complete_manifest(samples, contigs)
    return StubEvaluationReader(
        root=tmp_path,
        checkpoints=tmp_path / "ckpt",
        _contigs=contigs,
        manifest=manifest,
        truths=truths,
        panels=panels,
        pedigree_product=ped,
        phases=phases,
        recombinations=recombs,
    )


def test_plan_evaluation_stage_selection_and_manifest_contig_order(tmp_path):
    reader = _tiny_reader(tmp_path, with_phase=("c1",), with_recomb=("c1", "c2"))

    # "available" selects only the latest present founder stage per contig (in FOUNDER_STAGES order).
    report_avail, tasks_avail = plan_evaluation(reader, stages=("available",))
    assert report_avail["phase_set_metric"] == PHASE_METRIC
    assert report_avail["pedigree"] is not None
    assert [t.contig for t in tasks_avail] == ["c1", "c2"]
    assert tasks_avail[0].founder_stages == ("founder_refit",)
    assert tasks_avail[1].founder_stages == ("painting",)

    # "all" selects every present founder stage per contig in declared FOUNDER_STAGES pipeline order.
    _, tasks_all = plan_evaluation(reader, stages=("all",))
    assert tasks_all[0].founder_stages == ("discovery", "assembly_l1", "founder_refit")
    assert tasks_all[1].founder_stages == ("discovery", "painting")

    # Explicit stages select exactly those requested and preserve manifest contig order even when contigs are reversed.
    _, tasks_exp = plan_evaluation(reader, stages=("discovery", "recombination"), contigs=("c2", "c1"))
    assert [t.contig for t in tasks_exp] == ["c1", "c2"]
    assert all(t.founder_stages == ("discovery",) for t in tasks_exp)

    # Declared stage vocabulary includes founder stages plus pedigree, family_phase, recombination.
    assert set(FOUNDER_STAGES).issubset(set(EVALUATION_STAGES))
    assert {"pedigree", "family_phase", "recombination"}.issubset(set(EVALUATION_STAGES))


def test_plan_evaluation_refuses_invalid_manifests_stages_and_contigs(tmp_path):
    samples = ("S0", "S1")
    contigs = ("c1", "c2")

    # Missing manifest.
    reader_none = _tiny_reader(tmp_path)
    reader_none.manifest = None
    with pytest.raises(InputError):
        plan_evaluation(reader_none)

    # Incomplete manifest.
    inprog = make_complete_manifest(samples, contigs, state=IN_PROGRESS)
    with pytest.raises(InputError):
        plan_evaluation(_tiny_reader(tmp_path, manifest=inprog))

    # Complete manifest without observed pedigree.
    no_obs = make_complete_manifest(samples, contigs)
    no_obs = type(no_obs)(**{**no_obs.__dict__, "observed": None})
    with pytest.raises(InputError):
        plan_evaluation(_tiny_reader(tmp_path, manifest=no_obs))

    reader = _tiny_reader(tmp_path, with_pedigree=False, with_phase=("c1",))
    for bad_stages in ((), ("not_a_stage",), ("available", "discovery"), ("all", "pedigree")):
        with pytest.raises(InputError):
            plan_evaluation(reader, stages=bad_stages)

    # Explicit request of absent pedigree, founder stage, or downstream stage raises InputError.
    with pytest.raises(InputError):
        plan_evaluation(reader, stages=("pedigree",))
    with pytest.raises(InputError):
        plan_evaluation(reader, stages=("founder_refit",))  # absent on c2
    with pytest.raises(InputError):
        plan_evaluation(reader, stages=("family_phase",))  # absent on c2
    with pytest.raises(InputError):
        plan_evaluation(reader, stages=("recombination",))  # absent on both

    # Duplicate or unknown contig names refused.
    with pytest.raises(InputError):
        plan_evaluation(reader, contigs=("c1", "c1"))
    with pytest.raises(InputError):
        plan_evaluation(reader, contigs=("c1", "unknown"))


def test_stage_panel_validates_original_axes_and_working_set_formula():
    pos = np.array([10, 20, 30], dtype=np.int64)
    calls = np.array([[0, 1, -1], [1, 0, 1]], dtype=np.int8)
    offsets = np.array([0, 2], dtype=np.int64)
    rows = np.array([[0, 1], [1, 0]], dtype=np.int32)
    panel = StagePanel(pos, calls, offsets, rows)
    # Read-only views; caller arrays retain their own writeable flag.
    assert not panel.positions.flags.writeable
    assert not panel.calls.flags.writeable
    assert calls.flags.writeable

    # Bad dtypes / shapes / unpaired offsets and rows raise InvariantError.
    with pytest.raises(InvariantError):
        StagePanel(pos.astype(np.int32), calls)
    with pytest.raises(InvariantError):
        StagePanel(pos, calls.astype(np.int32))
    with pytest.raises(InvariantError):
        StagePanel(pos, calls[:, :2])
    with pytest.raises(InvariantError):
        StagePanel(pos, calls, offsets, None)
    with pytest.raises(InvariantError):
        StagePanel(pos, calls, offsets, np.zeros((2, 3), dtype=np.int32))

    # EvaluationTask.working_set_bytes matches documented formula.
    task = EvaluationTask("c1", ("S0",), ("discovery",), ("available",))
    assert task.working_set_bytes(1000, [400, 1200, 800]) == (1000 + 1200) * 5 // 4 + TASK_ALLOWANCE_BYTES
    assert task.working_set_bytes(1000, []) == 1000 * 5 // 4 + TASK_ALLOWANCE_BYTES


def test_collect_recomputes_pooled_ratios_and_n50_not_contig_averages():
    # Contig 1: 1/100 phased het (share 0.01), spans [100, 100] (N50 = 100).
    # Contig 2: 1/1 phased het (share 1.00), span [1000] (N50 = 1000).
    # Average of contig shares would be 0.505; pooled ratio MUST be 2 / 101.
    # Average of contig N50s would be 550; pooled N50 of [1000, 100, 100] (total 1200, half 600) MUST be 1000.
    def _group_row(contig, correct_het, phased_het, scored_spans, released_spans):
        return dict(
            contig=contig,
            parent_group="all",
            samples=2,
            called_genotypes=correct_het,
            genotype_errors=0,
            correct_true_heterozygotes=correct_het,
            phased_true_heterozygotes=phased_het,
            phase_sets=len(scored_spans),
            set_aligned_errors=0,
            switch_errors=0,
            long_switches=0,
            released_phase_sets=len(released_spans),
            phase_set_spans_bp=list(scored_spans),
            released_phase_set_spans_bp=list(released_spans),
        )

    c1_group = _group_row("c1", 100, 1, [100, 100], [50, 50])
    c2_group = _group_row("c2", 1, 1, [1000], [400])
    c1_row = dict(contig="c1", sites=100, total_alleles=400, called_alleles=400,
                  correct_true_heterozygotes=100, phased_true_heterozygotes=1, site_qc_removed_sites=5)
    c2_row = dict(contig="c2", sites=10, total_alleles=40, called_alleles=40,
                  correct_true_heterozygotes=1, phased_true_heterozygotes=1, site_qc_removed_sites=7)

    report = new_report(11, ("S0", "S1"), ("available",), "/tmp/ckpt")
    collect(
        report,
        [
            (c1_row, [], [], [], [c1_group], []),
            (c2_row, [], [], [], [c2_group], []),
        ],
    )
    assert [r["contig"] for r in report["chromosomes"]] == ["c1", "c2"]
    assert report["chromosomes"][0]["phase_set_n50_bp"] == 100
    assert report["chromosomes"][1]["phase_set_n50_bp"] == 1000
    # Pooled phased_share = 2 / 101, not mean(0.01, 1.0) = 0.505.
    np.testing.assert_allclose(
        report["totals"]["phased_share"], 2.0 / 101.0, rtol=1e-9, atol=0.0  # exact ratio of two small integers
    )
    np.testing.assert_allclose(
        report["phase_totals"]["all"]["phased_share"], 2.0 / 101.0, rtol=1e-9, atol=0.0  # same pooled integer ratio
    )
    # Pooled N50 of [1000, 100, 100] = 1000, not mean(100, 1000) = 550.
    assert report["totals"]["phase_set_n50_bp"] == 1000
    assert report["phase_totals"]["all"]["phase_set_n50_bp"] == 1000
    assert report["totals"]["released_phase_set_n50_bp"] == 400
    # Spans lists were popped from phase_groups rows.
    assert all("phase_set_spans_bp" not in g and "released_phase_set_spans_bp" not in g for g in report["phase_groups"])
    # site_qc_removed_sites summed and SITE_QC_INTERPRETATION appended.
    assert report["totals"]["site_qc_removed_sites"] == 12
    assert report["interpretation"] == INTERPRETATION + SITE_QC_INTERPRETATION

    # Without site_qc_removed_sites, interpretation stays base INTERPRETATION and totals omits the key.
    report_clean = new_report(11, ("S0", "S1"), ("available",), "/tmp/ckpt")
    collect(report_clean, [(dict(contig="c1", sites=10), [], [], [], [], [])])
    assert "site_qc_removed_sites" not in report_clean["totals"]
    assert report_clean["interpretation"] == INTERPRETATION


def test_write_evaluation_strict_json_sparse_csv_union_and_empty_tables(tmp_path):
    report = new_report(7, ("S0",), ("available",), tmp_path / "ckpt")
    # Contig 1 has map columns (with None -> JSON null); Contig 2 lacks map columns and adds extra_key.
    report["chromosomes"] = [
        dict(contig="c1", sites=10, called_interval_hit_rate=None),
        dict(contig="c2", sites=20, extra_metric=3),
    ]
    report["phase_groups"] = []
    report["founders"] = []
    matches = [dict(contig="c1", stage="discovery", component=0, founder_key="0", predicted_row=0, truth_founder=0)]

    out = tmp_path / "eval_out"
    write_evaluation(out, report, component_rows=[], matching_rows=matches)

    # Strict JSON preserves null for None.
    raw_json = (out / "summary.json").read_text()
    parsed = json.loads(raw_json)
    assert parsed["chromosomes"][0]["called_interval_hit_rate"] is None

    # CSV builds columns from first-seen union of present row keys.
    with (out / "chromosomes.csv").open(newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["contig", "sites", "called_interval_hit_rate", "extra_metric"]
    assert len(rows) == 3

    # Canonical column renaming applies (founder_key -> founder).
    with (out / "founder_matches.csv").open(newline="") as handle:
        m_rows = list(csv.reader(handle))
    assert "founder" in m_rows[0]
    assert "founder_key" not in m_rows[0]

    # Empty row lists produce a newline-only file.
    for empty_name in ("phase_groups.csv", "founders.csv", "founder_components.csv"):
        assert (out / empty_name).read_text() == "\n"

    # Non-finite floats (NaN / Inf) are refused by strict summary JSON (allow_nan=False).
    bad_report = dict(report, chromosomes=[dict(contig="c1", sites=10, score=float("nan"))])
    with pytest.raises(ValueError):
        write_evaluation(tmp_path / "bad_json", bad_report, [], [])


def test_evaluate_task_and_chromosome_skipped_and_duck_typed_phase(tmp_path):
    reader = _tiny_reader(tmp_path, with_phase=(), with_recomb=())
    _, tasks = plan_evaluation(reader, stages=("available",))
    # Automatic mode skips absent family_phase and recombination rather than raising.
    res = evaluate_task(tasks[0], reader)
    assert set(res.skipped) == {"c1/family_phase", "c1/recombination"}
    assert len(res.founders) == 1

    # Explicit missing phase/recombination in evaluate_chromosome raises InputError.
    truth = reader.simulation_truth("c1")
    with pytest.raises(InputError):
        evaluate_chromosome(ChromosomeInput("c1", truth, {}), truth.sample_ids, ("family_phase",))
    with pytest.raises(InputError):
        evaluate_chromosome(ChromosomeInput("c1", truth, {}), truth.sample_ids, ("recombination",))
    with pytest.raises(InputError):
        evaluate_chromosome(ChromosomeInput("c1", truth, {}), ("WRONG", "S1"), ("available",))

    # evaluate_task also accepts a PhasedSamples-like object (non-Mapping with named attributes).
    phase_dict = make_phase_arrays(truth.sample_ids, truth.positions, truth.alleles)
    reader.phases = {"c1": SimpleNamespace(**phase_dict)}
    res_obj = evaluate_task(tasks[0], reader)
    assert "c1/family_phase" not in res_obj.skipped
    assert res_obj.chromosome["called_genotypes"] == 8
