"""Regression tests for F260: generalized report sibling reuse and selective recovery.

Uses a self-contained real CheckpointStore + Results fixture (zero pipeline builds, < 2 s warm)
covering every multi-file report family (pedigree, recombination, painting, refit, relatedness,
ties, quality) through real ``report_resume.bind_report_tasks``, ``_check``, ``_collect``,
``_publish`` and ``placement_lock``.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.discovery import DiscoveryOmission
from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.panels import CountCall, CountStepDecision
from haplotype_reconstruction.contracts.refit import ComponentRefit, FounderRefit, RefitMoveSource
from haplotype_reconstruction.core.ties import TieCount, TieCounts
from haplotype_reconstruction.engine.graph import ResourceRequest, ResultRef, TaskKey
from haplotype_reconstruction.interface import report_resume as RR
from haplotype_reconstruction.interface import report_tasks
from haplotype_reconstruction.outputs.reports import painting as painting_report
from haplotype_reconstruction.outputs.reports import quality as quality_report
from haplotype_reconstruction.outputs.reports import recombination as recomb_report
from haplotype_reconstruction.outputs.reports import tasks as report_graph_tasks
from haplotype_reconstruction.outputs.reports import ties as ties_report
from haplotype_reconstruction.results.reader import (
    Results,
    TieSource,
    _DiscoverySearchTie,
    _LabelContinuityView,
    _PaintingReportView,
)
from haplotype_reconstruction.science.refit.run import summary as refit_summary
from haplotype_reconstruction.stages.painting import contamination_records
from haplotype_reconstruction.stages.pedigree import records as pedigree_records
from haplotype_reconstruction.stages.recombination import records as recomb_records
from haplotype_reconstruction.stages.refit import records as refit_records
from haplotype_reconstruction.stages.refit import tasks as refit_tasks
from haplotype_reconstruction.stages.relatedness import families_records
from haplotype_reconstruction.store.protocol import publish
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.export import _builders as B
from tests.methods.pedigree_pd._builders import published_budget


def _stat_sig(path: Path) -> tuple[int, int, int, bytes]:
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_mtime_ns, path.read_bytes())


class _FixtureResults(Results):
    """Real CheckpointStore-backed Results with in-memory painting/ties views and call spy."""

    def __init__(self, out_dir: Path, checkpoints: Path, contigs: tuple[str, ...]):
        super().__init__(out_dir, checkpoints=checkpoints, exclude_contigs=())
        self._fixture_contigs = contigs
        self.painting_calls: list[dict[str, object]] = []
        self.tie_calls: list[dict[str, object]] = []
        self._painting_views: dict[str, tuple] = {}
        self._tie_data: dict[str, tuple[TieSource, ...]] = {}
        for contig in contigs:
            self._painting_views[contig] = self._make_painting_data(contig)
            self._tie_data[contig] = self._make_tie_sources(contig)

    @staticmethod
    def _make_painting_data(contig: str):
        count_call = CountCall(
            founders=3,
            founders_before=3,
            ambiguous=False,
            decisions=(CountStepDecision("deletion", 3, False, False, 4.5, (2.0, 7.0), False),),
        )
        panel = B.make_component_panel(
            [10, 20, 40],
            np.array([[0, -1, 1], [1, 0, 0], [-1, -1, -1]], dtype=np.int8),
            count_call=count_call,
        )
        component = B.make_component_painting(
            panel=panel,
            edges=[10, 41],
            eligible=[True, True, False],
            labels=np.array([[[0], [0]], [[-1], [-1]], [[-1], [-1]]], dtype=np.int32),
            status=np.array(
                [
                    [[TrackStatus.SINGLETON_NAMED], [TrackStatus.SINGLETON_NAMED]],
                    [[TrackStatus.POOLED_EQUIVALENCE], [TrackStatus.LOW_POSTERIOR_ABSTENTION]],
                    [[TrackStatus.INELIGIBLE_NO_EVIDENCE], [TrackStatus.INELIGIBLE_NO_EVIDENCE]],
                ],
                dtype=np.uint8,
            ),
            member_ids=np.array([[[0], [0]], [[1], [2]], [[2], [2]]], dtype=np.int32),
            member_sets=((0,), (0, 1), ()),
            switch_counts=[2, 6, 0],
        )
        painting = B.make_painting(contig=contig, sample_ids=("a", "b", "c"), components=(component,))
        positions = np.array([10, 20, 40], dtype=np.int64)
        observed = np.array([[True, False, True], [True, True, False], [False, False, False]], dtype=bool)
        record = {
            "event": "join",
            "shadow_alternatives": [{"score": 1.25, "founders": 3}],
            "panels": [1, 2],
            "values": [0.5, 0.75],
        }
        searches = ((2, 10, 40, B.JoinSummaryStub(B.JoinCountStub(3, 1), 2, (record,))),)
        feedback = ((1, 10, 40, B.JoinSummaryStub(B.JoinCountStub(1, 0), 1, ())),)
        return painting, positions, observed, searches, feedback

    @staticmethod
    def _make_tie_sources(contig: str) -> tuple[TieSource, ...]:
        def counters(*entries):
            return TieCounts(tuple(TieCount(*entry) for entry in entries))

        disc_search = _DiscoverySearchTie(
            stop_reason="converged",
            ambiguous=False,
            tied_alternatives=0,
            score_margin=3.5,
            search_incomplete=False,
            unresolved=False,
            omissions=(DiscoveryOmission("cand", "expansion_ranked_truncation", 1, "block", "exact"),),
        )
        count_call = CountCall(founders=3, founders_before=3, ambiguous=True, decisions=())
        return (
            TieSource("evidence", (counters(("ev.depth.mode", 2, 1, 0, 0), ("ev.balance_band", 4, 1, 0, 0)),)),
            TieSource("discovery/blocks", (counters(("disc.tie", 3, 1, 0, 0)),), discovery=(disc_search,)),
            TieSource("assembly/l1/join", (counters(("assembly.join", 5, 2, 0, 0)),)),
            TieSource(
                "assembly/l1/refine",
                (counters(("assembly.refine", 2, 1, 0, 0)),),
                refinement_agreement=(True, False),
            ),
            TieSource("assembly/final", (), count_calls=(count_call,)),
            TieSource("painting", (counters(("painting.continuity", 1, 0, 0, 0)),)),
        )

    def painting_report(self, contig: str):
        painting, positions, observed, searches, feedback = self._painting_views[contig]
        return _PaintingReportView(painting, positions, observed, searches, feedback)

    def _painting_report_subset(
        self,
        contig: str,
        *,
        need_painting: bool = True,
        need_panels: bool = True,
        need_only_continuity: bool = False,
        need_observed: bool = True,
        need_searches: bool = True,
        need_feedback: bool = True,
        painting_identity: str | None = None,
    ):
        self.painting_calls.append(
            dict(
                contig=contig,
                need_painting=need_painting,
                need_panels=need_panels,
                need_only_continuity=need_only_continuity,
                need_observed=need_observed,
                need_searches=need_searches,
                need_feedback=need_feedback,
                painting_identity=painting_identity,
            )
        )
        painting, positions, observed, searches, feedback = self._painting_views[contig]
        return _PaintingReportView(
            painting=(
                _LabelContinuityView(painting.label_continuity)
                if need_only_continuity
                else (painting if need_painting else None)
            ),
            positions=positions if need_observed else None,
            observed=observed if need_observed else None,
            searches=searches if need_searches else (),
            feedback_searches=feedback if need_feedback else (),
        )

    def tie_sources(self, contig: str) -> tuple[TieSource, ...]:
        return self._tie_sources_subset(contig, need_counters=True, need_ambiguity=True)

    def _tie_sources_subset(
        self,
        contig: str,
        *,
        need_counters: bool = True,
        need_ambiguity: bool = True,
        painting_identity: str | None = None,
    ) -> tuple[TieSource, ...]:
        self.tie_calls.append(
            dict(
                contig=contig,
                need_counters=need_counters,
                need_ambiguity=need_ambiguity,
                painting_identity=painting_identity,
            )
        )
        out: list[TieSource] = []
        for src in self._tie_data[contig]:
            if not need_counters and not need_ambiguity:
                continue
            if not need_counters and src.record_group not in (
                "discovery/blocks",
                "assembly/l1/refine",
                "assembly/final",
            ):
                continue
            if not need_ambiguity and src.record_group == "assembly/final":
                continue
            out.append(
                TieSource(
                    src.record_group,
                    src.counters if need_counters else (),
                    src.discovery if need_ambiguity else (),
                    src.refinement_agreement if need_ambiguity else (),
                    src.count_calls if need_ambiguity else (),
                )
            )
        return tuple(out)


def _build_fixture_run(tmp_path: Path):
    """Create a complete 2-contig CheckpointStore + bound report tasks for all 6 multi-file families."""
    out_dir = tmp_path / "run"
    ck_dir = out_dir / "checkpoints"
    contigs = ("chr1", "chr2")
    sample_ids = ("a", "b", "c")
    input_ids = ("c", "b", "a")

    store = CheckpointStore(ck_dir)
    manifest = {
        "schema": 1,
        "contigs": list(contigs),
        "sample_ids": list(sample_ids),
        "source": {"kind": "simulation", "input_sample_ids": list(input_ids)},
        "ties": {"reverse": False, "keep": []},
        "parameters": {},
    }
    store.bind_run_manifest(manifest)

    # Checked identities for every upstream task in the report graph.
    ids = {
        TaskKey("pedigree", "run", "run"): "1" * 64,
        TaskKey("contamination", "run", "run"): "2" * 64,
        TaskKey("relatedness", "run", "run"): "3" * 64,
        TaskKey("miss_fit", "run", "run"): "4" * 64,
        TaskKey("refit", "contig", "chr1"): "5" * 64,
        TaskKey("refit", "contig", "chr2"): "6" * 64,
        TaskKey("recombination", "contig", "chr1"): "7" * 64,
        TaskKey("recombination", "contig", "chr2"): "8" * 64,
        TaskKey("painting", "contig", "chr1"): "9" * 64,
        TaskKey("painting", "contig", "chr2"): "a" * 64,
    }

    # 1. Pedigree + contamination records in store.run
    ped_product = published_budget(second=(2, 0))
    publish(
        store.run,
        pedigree_records.PRODUCT,
        ids[TaskKey("pedigree", "run", "run")],
        pedigree_records.PedigreeAdapter().encode(ped_product),
    )
    contam_payload = {
        "schema": contamination_records.SCHEMA,
        "sample_ids": list(ped_product.sample_ids),
        "alpha": [0.001] * len(ped_product.sample_ids),
        "error": [0.002] * len(ped_product.sample_ids),
        "alpha_lower_bound": [False] * len(ped_product.sample_ids),
        "z": [0.1] * len(ped_product.sample_ids),
        "flagged": [i == 0 for i in range(len(ped_product.sample_ids))],
        "donor": [-1] * len(ped_product.sample_ids),
        "correction_alpha": [0.01 if i == 0 else 0.0 for i in range(len(ped_product.sample_ids))],
        "residual": [0.0] * len(ped_product.sample_ids),
        "interpret_with_care": [False] * len(ped_product.sample_ids),
    }
    publish(
        store.run,
        contamination_records.CONTAMINATION,
        ids[TaskKey("contamination", "run", "run")],
        contam_payload,
    )

    # 2. Relatedness record in store.run
    rel_product = B.make_relatedness(
        sample_ids=sample_ids,
        contigs=contigs,
        family=(0, 0, 1),
        parents=((2, -1), (-1, -1)),
        member_support=(1.0, 0.9, 1.0),
        parent_support=((0.95, float("nan")), (float("nan"), float("nan"))),
        half_sib=((0, 1),),
        half_sib_gain=(12.5,),
    )
    families_records.write(store.run, rel_product, ids[TaskKey("relatedness", "run", "run")])

    # 3. Refit summaries in store.contig(c) + split miss_fit shards in store.run
    for idx, c in enumerate(contigs):
        comp = ComponentRefit(
            released=np.array([[1, -1, 0]], dtype=np.int8),
            inference=np.array([[1, -1, 0]], dtype=np.int8),
            changed_rows=np.array([0], dtype=np.int64),
            changed_sites=np.array([idx], dtype=np.int64),
            gain_nats=np.array([9.0 + idx], dtype=np.float64),
            filled=np.array([False]),
            move_source=np.array([int(RefitMoveSource.PRIMARY)], dtype=np.uint8),
            yield_reversed_alleles=0,
        )
        fr = FounderRefit(
            contig=c,
            sample_ids=sample_ids,
            components=(comp,),
            excluded_samples=("b",) if idx == 0 else (),
            guard_sites=idx,
        )
        refit_records.write(store.contig(c), ids[TaskKey("refit", "contig", c)], fr, refit_summary(fr))

    miss_summary = {
        "schema": refit_records.SCHEMA,
        "homozygote_factor": 0.5,
        "classes": ("ordinary", "loss", "conversion", "misfit", "balance"),
        "loss_grid": np.array([0.0, 0.2], dtype=np.float64),
        "conversion_grid": np.array([0.1], dtype=np.float64),
        "misfit_grid": np.array([0.1], dtype=np.float64),
        "balance_grid": np.array([0.1], dtype=np.float64),
        "hard_rate": 0.2,
        "shares": (0.85, 0.05, 0.04, 0.03, 0.03),
        "log_likelihood": -100.5,
        "eligible_sites": 20,
        "hard_sites": 2,
        "class_sites": (17, 2, 1, 0, 0),
        "direction_sites": (1, 1),
        "iterations": 4,
        "kkt_gap": 1e-10,
        "capped": False,
        "component_shares": (0.85, 0.025, 0.025, 0.04, 0.03, 0.03),
        "contigs_split": True,
        "contig_order": contigs,
        "nonempty_contigs": ("chr1",),
    }
    miss_rates = {
        "chr1": {
            "sites": np.array([0, 2], dtype=np.int64),
            "rates": np.array([0.2, -0.2], dtype=np.float64),
            "positions": np.array([100, 300], dtype=np.int64),
            "weight": np.array([0.95, 0.92], dtype=np.float64),
            "class_sites": np.zeros(0, dtype=np.int64),
            "class_weights": np.zeros((0, 4), dtype=np.float64),
        }
    }
    refit_tasks._write_miss_fit(
        store.run, refit_records.MISS_FIT, ids[TaskKey("miss_fit", "run", "run")], (miss_summary, miss_rates)
    )

    # 4. Recombination products in store.contig(c)
    for c in contigs:
        publish(
            store.contig(c),
            recomb_records.KEY,
            ids[TaskKey("recombination", "contig", c)],
            recomb_records.RecombinationAdapter().encode(B.make_recombination(contig=c)),
        )

    reader = _FixtureResults(out_dir, ck_dir, contigs)

    # Wire the exact report tasks matching interface/run.py:_output_actions + execute().
    deps = {
        "painting": tuple(TaskKey("painting", "contig", c) for c in contigs),
        "contamination": (TaskKey("contamination", "run", "run"),),
        "relatedness": (TaskKey("relatedness", "run", "run"),),
        "pedigree": (TaskKey("pedigree", "run", "run"),),
        "refit": tuple(TaskKey("refit", "contig", c) for c in contigs),
        "recombination": tuple(TaskKey("recombination", "contig", c) for c in contigs),
    }
    deps["complete"] = tuple(dict.fromkeys(k for vals in deps.values() for k in vals))
    deps["science"] = deps["complete"]

    raw_tasks = report_graph_tasks.run_tasks(reader, out_dir, deps, reverse_conventions=False)
    wired = []
    for task in raw_tasks:
        if task.key.round == "recombination":
            if task.key.unit == "contig":
                task = replace(
                    task,
                    function=report_tasks._recombination_contig,
                    args=(*task.args, ResultRef(TaskKey("recombination", "contig", task.key.scope))),
                    kwargs={"elapsed_seconds": None, "lookup_elapsed": False},
                )
            else:
                task = replace(task, function=report_tasks._recombination_report, kwargs={**task.kwargs, "reader": reader})
        elif task.key.round == "painting":
            if task.key.unit == "contig":
                task = replace(
                    task,
                    kwargs={**task.kwargs, "painting_identity": ResultRef(TaskKey("painting", "contig", task.key.scope))},
                )
            else:
                ck = TaskKey("contamination", "run", "run")
                task = replace(
                    task,
                    depends_on=(*task.depends_on, ck),
                    kwargs={**task.kwargs, "contamination": ResultRef(ck)},
                )
        elif task.key.round == "ties":
            if task.key.unit == "contig":
                task = replace(
                    task,
                    kwargs={**task.kwargs, "painting_identity": ResultRef(TaskKey("painting", "contig", task.key.scope))},
                )
            else:
                task = replace(
                    task,
                    kwargs={**task.kwargs, "pedigree_identity": ResultRef(TaskKey("pedigree", "run", "run"))},
                )
        elif task.key.round == "refit":
            task = replace(
                task,
                function=report_tasks._refit_report,
                depends_on=tuple(dict.fromkeys((*task.depends_on, TaskKey("miss_fit", "run", "run")))),
                kwargs={
                    "refits": {c: ResultRef(TaskKey("refit", "contig", c)) for c in contigs},
                    "miss_fit": ResultRef(TaskKey("miss_fit", "run", "run")),
                },
            )
        elif task.key.round == "relatedness":
            task = replace(
                task,
                function=report_tasks._relatedness_report,
                kwargs={"relatedness": ResultRef(TaskKey("relatedness", "run", "run"))},
            )
        elif task.key.round == "pedigree":
            task = replace(
                task,
                function=report_tasks._pedigree_report,
                resources=ResourceRequest(1, 1),
                kwargs={
                    "pedigree": ResultRef(TaskKey("pedigree", "run", "run")),
                    "contamination": ResultRef(TaskKey("contamination", "run", "run")),
                },
            )
        wired.append(task)

    bound_base = tuple(wired)
    # Perform initial full publish for every multi-file family.
    for fam in ("pedigree", "recombination", "painting", "refit", "relatedness", "ties"):
        _run_family(bound_base, ids, fam)
    reader.painting_calls.clear()
    reader.tie_calls.clear()
    return out_dir, bound_base, ids, reader


def _resolve_arg(value, results):
    if isinstance(value, ResultRef):
        return results[value.task]
    if isinstance(value, tuple):
        return tuple(_resolve_arg(item, results) for item in value)
    if isinstance(value, list):
        return [_resolve_arg(item, results) for item in value]
    if isinstance(value, dict):
        return {k: _resolve_arg(v, results) for k, v in value.items()}
    return value


def _run_family(bound_base, completed, family: str, *, before_publish=None, mutate_inputs=None):
    """Execute one bound report family (check -> collectors -> publish), with optional hooks."""
    bound_tasks = RR.bind_report_tasks(bound_base)
    fam_tasks = [t for t in bound_tasks if t.key.stage == "report" and t.key.round == family]
    checks = [t for t in fam_tasks if t.key.unit == "check"]
    collects = [t for t in fam_tasks if t.key.unit not in ("check", "run")]
    gathers = [t for t in fam_tasks if t.key.unit == "run"]
    assert len(gathers) == 1, f"expected one gather task for {family}"

    results = dict(completed)
    if mutate_inputs is not None:
        mutate_inputs(results)

    for task in (*checks, *collects):
        args = tuple(_resolve_arg(a, results) for a in task.args)
        kwargs = {k: _resolve_arg(v, results) for k, v in task.kwargs.items()}
        results[task.key] = task.function(*args, **kwargs)

    if before_publish is not None:
        before_publish(results)

    gather = gathers[0]
    args = tuple(_resolve_arg(a, results) for a in gather.args)
    kwargs = {k: _resolve_arg(v, results) for k, v in gather.kwargs.items()}
    return gather.function(*args, **kwargs)


@pytest.mark.parametrize(
    ("family", "deleted_rel"),
    [
        ("pedigree", "pedigree/summary.json"),
        ("recombination", "recombination/summary.csv"),
        ("recombination", "recombination/maps.pdf"),
        ("painting", "painting/assembly_search_items.csv"),
        ("painting", "painting/sample_switches.csv"),
        ("painting", "painting/label_continuity.csv"),
        ("refit", "founder_refit/excluded_samples.csv"),
        ("refit", "founder_refit/site_miss_fit.csv"),
        ("relatedness", "relatedness/half_sib_links.csv"),
        ("ties", "ties/summary.json"),
        ("ties", "ties/decisions.csv"),
    ],
)
def test_f260_missing_one_recovers_byte_identically_and_preserves_siblings(tmp_path, family, deleted_rel):
    work, bound_base, completed, _ = _build_fixture_run(tmp_path)
    receipt_path = work / ".report_receipts" / f"{family}.json"
    assert receipt_path.is_file()
    receipt_before = json.loads(receipt_path.read_text())
    files_listed = receipt_before["files"]
    assert deleted_rel in files_listed, (family, deleted_rel, files_listed)
    assert len(files_listed) >= 2

    # Warm hit preserves exact receipt and touches nothing.
    before_sigs = {rel: _stat_sig(work / rel) for rel in files_listed}
    _run_family(bound_base, completed, family)
    assert json.loads(receipt_path.read_text()) == receipt_before
    for rel in files_listed:
        assert _stat_sig(work / rel) == before_sigs[rel]

    # Delete the single target file and recover via generalized sibling reuse.
    (work / deleted_rel).unlink()
    _run_family(bound_base, completed, family)

    assert (work / deleted_rel).is_file()
    assert (work / deleted_rel).read_bytes() == before_sigs[deleted_rel][3]
    for rel in files_listed:
        if rel == deleted_rel:
            continue
        assert _stat_sig(work / rel) == before_sigs[rel], f"intact sibling {rel} was rewritten"
    assert json.loads(receipt_path.read_text()) == receipt_before

    # Fresh full rebuild (missing receipt) produces identical bytes for every file.
    receipt_path.unlink()
    _run_family(bound_base, completed, family)
    for rel in files_listed:
        assert (work / rel).read_bytes() == before_sigs[rel][3]


def test_f260_receipt_deletion_and_upstream_identity_mutation_force_full_rebuild(tmp_path):
    work, bound_base, completed, _ = _build_fixture_run(tmp_path)

    for family in ("recombination", "painting", "refit", "relatedness", "ties", "pedigree"):
        receipt_path = work / ".report_receipts" / f"{family}.json"
        files_listed = json.loads(receipt_path.read_text())["files"]
        before_inodes = {rel: os.stat(work / rel).st_ino for rel in files_listed}
        before_bytes = {rel: (work / rel).read_bytes() for rel in files_listed}

        # (a) Deleting the receipt forces a full rewrite of every file in the family.
        receipt_path.unlink()
        _run_family(bound_base, completed, family)
        for rel in files_listed:
            assert (work / rel).read_bytes() == before_bytes[rel]
            assert os.stat(work / rel).st_ino != before_inodes[rel], f"{rel} not rebuilt when receipt missing"

        # (b) Mutating the upstream receipt identity forces a full rebuild of every file.
        saved = json.loads(receipt_path.read_text())
        after_inodes = {rel: os.stat(work / rel).st_ino for rel in files_listed}
        receipt_path.write_text(json.dumps({**saved, "identity": "0" * 64}))
        _run_family(bound_base, completed, family)
        for rel in files_listed:
            assert (work / rel).read_bytes() == before_bytes[rel]
            assert os.stat(work / rel).st_ino != after_inodes[rel], f"{rel} not rebuilt on identity mismatch"
        assert json.loads(receipt_path.read_text())["identity"] == saved["identity"]


@pytest.mark.parametrize(
    ("family", "initial_missing", "toctou_missing"),
    [
        ("recombination", "recombination/summary.csv", "recombination/maps.pdf"),
        ("painting", "painting/assembly_search_items.csv", "painting/sample_switches.csv"),
        ("ties", "ties/summary.json", "ties/decisions.csv"),
        ("refit", "founder_refit/excluded_samples.csv", "founder_refit/site_miss_fit.csv"),
        ("relatedness", "relatedness/half_sib_links.csv", "relatedness/summary.json"),
        ("pedigree", "pedigree/summary.json", "pedigree/relationships.csv"),
    ],
)
def test_f260_toctou_deletion_between_check_and_publish_recovers_cleanly(
    tmp_path, family, initial_missing, toctou_missing
):
    work, bound_base, completed, _ = _build_fixture_run(tmp_path)
    receipt_path = work / ".report_receipts" / f"{family}.json"
    files_listed = json.loads(receipt_path.read_text())["files"]
    before_sigs = {rel: _stat_sig(work / rel) for rel in files_listed}

    # Partial-hit TOCTOU: initial_missing is gone before _check; toctou_missing disappears before _publish.
    (work / initial_missing).unlink()

    def _delete_sibling(_results):
        (work / toctou_missing).unlink()

    _run_family(bound_base, completed, family, before_publish=_delete_sibling)
    for rel in files_listed:
        assert (work / rel).is_file(), f"partial TOCTOU left {rel} missing"
        assert (work / rel).read_bytes() == before_sigs[rel][3]
        if rel not in (initial_missing, toctou_missing):
            assert _stat_sig(work / rel) == before_sigs[rel], f"untouched sibling {rel} rewritten during TOCTOU"

    # Full-hit TOCTOU: all files exist at _check, then toctou_missing disappears before _publish.
    after_sigs = {rel: _stat_sig(work / rel) for rel in files_listed}
    _run_family(bound_base, completed, family, before_publish=_delete_sibling)
    for rel in files_listed:
        assert (work / rel).is_file(), f"full-hit TOCTOU left {rel} missing"
        assert (work / rel).read_bytes() == after_sigs[rel][3]
        if rel != toctou_missing:
            assert _stat_sig(work / rel) == after_sigs[rel]

    # Ensure zero leaked temporary collector directories under output root.
    leaked = [p for p in work.iterdir() if p.is_dir() and p.name.startswith(".") and p.name != ".report_receipts"]
    assert leaked == [], f"leaked partial collector dirs: {leaked}"


def test_f260_selective_skips_avoid_unneeded_work_in_all_families(tmp_path, monkeypatch):
    work, bound_base, completed, reader = _build_fixture_run(tmp_path)

    # 1. Recombination summary.csv-only recovery MUST NOT call map_figure (matplotlib skipped).
    (work / "recombination/summary.csv").unlink()
    with monkeypatch.context() as m:
        m.setattr(recomb_report, "map_figure", lambda *a, **kw: pytest.fail("map_figure called when maps.pdf intact"))
        m.setattr(recomb_report, "meiosis_tables", lambda *a, **kw: pytest.fail("meiosis_tables called for summary"))
        _run_family(bound_base, completed, "recombination")
    assert (work / "recombination/summary.csv").is_file()

    # 2. Recombination maps.pdf-only recovery MUST NOT call _task_seconds or meiosis_tables.
    (work / "recombination/maps.pdf").unlink()
    with monkeypatch.context() as m:
        m.setattr(report_tasks, "_task_seconds", lambda *a, **kw: pytest.fail("_task_seconds called for maps.pdf"))
        m.setattr(recomb_report, "meiosis_tables", lambda *a, **kw: pytest.fail("meiosis_tables called for maps.pdf"))
        _run_family(bound_base, completed, "recombination")
    assert (work / "recombination/maps.pdf").is_file()

    # 3. Painting assembly_search_items.csv-only skips painting/observed/feedback/contamination/other tables.
    reader.painting_calls.clear()
    (work / "painting/assembly_search_items.csv").unlink()
    with monkeypatch.context() as m:
        m.setattr(
            painting_report,
            "founder_support_tables",
            lambda *a, **kw: pytest.fail("founder_support_tables called for assembly_search_items.csv"),
        )
        m.setattr(
            painting_report,
            "sample_switch_table",
            lambda *a, **kw: pytest.fail("sample_switch_table called for assembly_search_items.csv"),
        )
        m.setattr(
            painting_report,
            "founder_count_table",
            lambda *a, **kw: pytest.fail("founder_count_table called for assembly_search_items.csv"),
        )
        m.setattr(
            reader,
            "_contamination_by_identity",
            lambda *a, **kw: pytest.fail("contamination read when sample_switches.csv intact"),
        )
        _run_family(bound_base, completed, "painting")
    assert len(reader.painting_calls) == 2
    assert all(
        (not c["need_painting"]) and (not c["need_observed"]) and (not c["need_feedback"]) and c["need_searches"]
        for c in reader.painting_calls
    )

    # 4. Painting label_continuity.csv-only requests need_only_continuity=True.
    reader.painting_calls.clear()
    (work / "painting/label_continuity.csv").unlink()
    _run_family(bound_base, completed, "painting")
    assert all(
        c["need_only_continuity"] and (not c["need_panels"]) and (not c["need_searches"])
        for c in reader.painting_calls
    )

    # 5. Refit excluded_samples.csv-only skips _site_miss_by_identity; site_miss_fit.csv-only skips summaries + shards.
    (work / "founder_refit/excluded_samples.csv").unlink()
    with monkeypatch.context() as m:
        m.setattr(
            reader,
            "_site_miss_by_identity",
            lambda *a, **kw: pytest.fail("site_miss decoded when site_miss CSVs intact"),
        )
        _run_family(bound_base, completed, "refit")
    assert (work / "founder_refit/excluded_samples.csv").is_file()

    seen_include_contigs: list[bool] = []
    orig_site_miss = reader._site_miss_by_identity

    def _spy_site_miss(identity, *, include_contigs=True):
        seen_include_contigs.append(include_contigs)
        return orig_site_miss(identity, include_contigs=include_contigs)

    (work / "founder_refit/site_miss_fit.csv").unlink()
    with monkeypatch.context() as m:
        m.setattr(
            reader,
            "_refit_summaries_by_identities",
            lambda *a, **kw: pytest.fail("refit_summaries read when summary/excluded intact"),
        )
        m.setattr(reader, "_site_miss_by_identity", _spy_site_miss)
        _run_family(bound_base, completed, "refit")
    assert seen_include_contigs == [False]

    # 6. Ties decisions.csv-only skips _Ambiguity decoding; summary.json-only skips pedigree_ties and counters.
    reader.tie_calls.clear()
    (work / "ties/decisions.csv").unlink()
    with monkeypatch.context() as m:
        m.setattr(
            ties_report._Ambiguity,
            "discovery",
            lambda *a, **kw: pytest.fail("_Ambiguity.discovery called when summary.json intact"),
        )
        m.setattr(
            ties_report._Ambiguity,
            "refinement",
            lambda *a, **kw: pytest.fail("_Ambiguity.refinement called when summary.json intact"),
        )
        m.setattr(
            ties_report._Ambiguity,
            "final_calls",
            lambda *a, **kw: pytest.fail("_Ambiguity.final_calls called when summary.json intact"),
        )
        _run_family(bound_base, completed, "ties")
    assert all(c["need_counters"] and (not c["need_ambiguity"]) for c in reader.tie_calls)

    reader.tie_calls.clear()
    (work / "ties/summary.json").unlink()
    with monkeypatch.context() as m:
        m.setattr(
            reader,
            "_pedigree_ties_by_identity",
            lambda *a, **kw: pytest.fail("pedigree_ties read when decisions.csv intact"),
        )
        _run_family(bound_base, completed, "ties")
    assert all((not c["need_counters"]) and c["need_ambiguity"] for c in reader.tie_calls)


def test_f260_quality_sibling_reuse_preserves_samples_when_regenerating_flagged(tmp_path):
    p1_dir = tmp_path / ".q1"
    p1_dir.mkdir()
    p_samples = p1_dir / "samples.csv"
    p_segments = p1_dir / "segments.csv"
    p_samples.write_text(
        "contig,sample,foreign_fraction,foreign_fraction_at_ceiling,flagged\n"
        "chr1,s0,0.2000,1,1\n"
        "chr1,s1,0.0010,0,0\n"
    )
    p_segments.write_text("contig,sample,partner,start,end\nchr1,s0,s1,10,20\n")

    written = quality_report.write_quality(tmp_path, [("chr1", {"samples": p_samples, "segments": p_segments})])
    assert [p.name for p in written] == ["samples.csv", "segments.csv", "flagged_libraries.csv"]
    samples_sig = _stat_sig(tmp_path / "quality/samples.csv")
    segments_sig = _stat_sig(tmp_path / "quality/segments.csv")
    flagged_bytes = (tmp_path / "quality/flagged_libraries.csv").read_bytes()

    (tmp_path / "quality/flagged_libraries.csv").unlink()
    reuse = frozenset({"quality/samples.csv", "quality/segments.csv"})
    fake_reader = SimpleNamespace(
        evidence_summary=lambda contig: pytest.fail("evidence_summary must not be called when samples/segments reused")
    )
    part = quality_report.contig_quality(tmp_path, fake_reader, "chr1", reuse=reuse)
    assert part == ("chr1", {})
    rebuilt = quality_report.write_quality(tmp_path, [part], reuse=reuse)
    assert [p.name for p in rebuilt] == ["samples.csv", "segments.csv", "flagged_libraries.csv"]
    assert _stat_sig(tmp_path / "quality/samples.csv") == samples_sig
    assert _stat_sig(tmp_path / "quality/segments.csv") == segments_sig
    assert (tmp_path / "quality/flagged_libraries.csv").read_bytes() == flagged_bytes
