"""Collect chromosome reports in parallel, then publish one ordered writer per family.

Report completion never enters a scientific identity. Private CSV parts preserve
per-contig cell formatting and are removed by the run-level atomic writers.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ...engine.graph import ResourceRequest, ResultRef, Task, TaskKey
from .painting import contig_painting, write_calibration, write_painting
from .pair_sharing import contig_pair_sharing, write_pair_sharing
from .pedigree import write_pedigree
from .quality import contamination_tiers, contig_quality, write_contamination, write_quality
from .recombination import contig_recombination, write_recombination
from .relatedness import write_relatedness
from .tables import reuse_names, write_family_phase, write_founder_refit, write_site_miss, write_truth_pedigree
from .ties import contig_ties, write_ties

if TYPE_CHECKING:
    from ...contracts.genetic_map import GeneticMapSet
    from ...results.reader import Results

__all__ = ["make_task", "run_tasks"]


def make_task(
    name: str,
    writer: Callable,
    args: tuple,
    *,
    kwargs: Mapping | None = None,
    contig: str | None = None,
    depends_on: Sequence[TaskKey] = (),
    working_set_bytes: int = 0,
    max_cores: int = 1,
) -> Task:
    """Declare an idempotent collector or writer with explicit prerequisites and a bounded team."""
    return Task(
        TaskKey("report", "contig" if contig else "run", scope=contig or "run", round=name),
        writer,
        args=args,
        kwargs={} if kwargs is None else dict(kwargs),
        depends_on=tuple(depends_on),
        resources=ResourceRequest(max_cores=max_cores, working_set_bytes=working_set_bytes),
    )


def _relatedness(output: Path, results: Results, *, reuse: Collection[str] = frozenset()):
    reused = reuse_names(reuse, "relatedness")
    directory = Path(output) / "relatedness"
    if {"families.csv", "half_sib_links.csv", "summary.json"} <= reused:
        return [directory / "families.csv", directory / "half_sib_links.csv", directory / "summary.json"]
    product = results.relatedness()
    return [] if product is None else write_relatedness(output, product, results.input_sample_ids, reuse=reuse)


def _pedigree(output: Path, results: Results, *, map_work=None):
    product = results.pedigree()
    if product is None:
        return []
    decision = results.contamination()
    tiers = None if decision is None else contamination_tiers(decision)
    return write_pedigree(output, product, results.input_sample_ids, map_work=map_work, contamination=tiers)


def _refit(output: Path, results: Results, *, reuse: Collection[str] = frozenset()):
    reused = reuse_names(reuse, "founder_refit")
    directory = Path(output) / "founder_refit"
    summary_path = directory / "summary.csv"
    excluded_path = directory / "excluded_samples.csv"
    if not ({"summary.csv", "excluded_samples.csv"} <= reused):
        summary_path = write_founder_refit(output, results.refit_summaries(), reuse=reuse)
        excluded_path = summary_path.with_name("excluded_samples.csv")
    if {"site_miss.csv", "site_miss_fit.csv"} <= reused:
        miss_paths = [directory / "site_miss.csv", directory / "site_miss_fit.csv"]
    else:
        miss_paths = write_site_miss(output, results.site_miss(), reuse=reuse)
    return [summary_path, excluded_path, *miss_paths]


def _phase(output: Path, results: Results):
    return write_family_phase(output, results.phase_summaries())


def _truth(output: Path, results: Results):
    return write_truth_pedigree(output, results.simulation_manifest())


def _contig_working_set_bytes(results: Results, contig: str, family: str) -> int:
    """Estimate transient decoded bytes for heavy per-contig report collectors without opening payloads."""
    store = getattr(results, "_store", None)
    if store is None:
        return 0
    file = store.contig(contig)
    if family == "painting":
        total = 0
        for key in ("painting", "assembly/final"):
            info = file.info(key)
            if info is not None:
                # genotype_laws (~77% of painting) is omitted by Results.painting_report; count conservative 50%.
                total += int(info.decoded_bytes // 2) if key == "painting" else int(info.decoded_bytes)
        return total
    if family == "pair_sharing":
        info = file.info("painting")
        manifest = getattr(results, "_manifest", None)
        n_samples = len(manifest.get("sample_ids", ())) if isinstance(manifest, Mapping) else 0
        pair_bytes = n_samples * max(0, n_samples - 1) * 64
        return (int(info.decoded_bytes // 3) if info is not None else 0) + pair_bytes
    if family == "ties":
        info = file.info("assembly/final")
        return int(info.decoded_bytes) if info is not None else 0
    return 0


def _calibration_working_set_bytes(results: Results) -> int:
    """Estimate working-set bytes for write_calibration (multi-library read-sharing scan) without decoding arrays."""
    manifest = getattr(results, "_manifest", None)
    if manifest is None and hasattr(results, "manifest"):
        manifest = results.manifest
    if not isinstance(manifest, Mapping):
        return 0
    painting_params = (manifest.get("parameters") or {}).get("painting") or {}
    if int(painting_params.get("read_classes", 1)) <= 1:
        return 0
    store = getattr(results, "_store", None)
    total = 0
    if store is not None:
        for contig in results.contigs:
            info = store.contig(contig).info("evidence")
            if info is not None:
                total += int(info.decoded_bytes)
    if total > 0:
        return total
    n_samples = len(manifest.get("sample_ids", ()))
    return max(1, len(results.contigs)) * max(1, n_samples) * 8 * 1024


def run_tasks(
    results: Results,
    output: Path,
    dependencies: Mapping[str, Sequence[TaskKey]],
    *,
    reverse_conventions: bool = False,
    recombination_bytes: int = 0,
    recombination_seconds: Mapping[str, float] | None = None,
    pair_sharing: GeneticMapSet | None = None,
    calibration_bytes: int = 0,
    selected: Collection[TaskKey] | None = None,
) -> tuple[Task, ...]:
    """Declare collectors and gathers without probing products or traversing the store.

    Quality, painting and recombination dependencies follow results.contigs. Other
    keys are truth, relatedness, pedigree, refit, phase, complete and optional science.
    ``pair_sharing`` (the run's configured maps, given only when the output is selected) adds the pair-sharing
    collectors, one per painted contig, and their writer; they read paintings and feed nothing back.
    When ``selected`` is supplied, only matching tasks are constructed and working-set probes are skipped for
    unselected contigs and families.
    """
    selected_set = None if selected is None else frozenset(selected)
    tasks: list[Task] = []
    writer: Callable[..., list[Path]]
    for family, collector, writer in (
        ("quality", contig_quality, write_quality),
        ("painting", contig_painting, write_painting),
        ("recombination", contig_recombination, write_recombination),
    ):
        if family not in dependencies:
            continue
        reader_keys = tuple(TaskKey("report", "contig", scope=contig, round=family) for contig in results.contigs)
        for contig, dependency, rkey in zip(results.contigs, dependencies[family], reader_keys, strict=True):
            if selected_set is not None and rkey not in selected_set:
                continue
            tasks.append(
                make_task(
                    family,
                    collector,
                    (output, results, contig),
                    contig=contig,
                    depends_on=(dependency,),
                    kwargs={"elapsed_seconds": (recombination_seconds or {}).get(contig)}
                    if family == "recombination"
                    else {},
                    working_set_bytes=_contig_working_set_bytes(results, contig, family) if family == "painting" else 0,
                )
            )
        gkey = TaskKey("report", "run", scope="run", round=family)
        if selected_set is None or gkey in selected_set:
            writer_kwargs: dict[str, object] = {}
            if family == "painting":
                writer_kwargs["results"] = results
            elif family == "quality":
                writer_kwargs["input_ids"] = getattr(results, "input_sample_ids", None)
            tasks.append(
                make_task(
                    family,
                    writer,
                    (output, tuple(ResultRef(k) for k in reader_keys)),
                    kwargs=writer_kwargs,
                    # Painting tables publish as soon as all contigs are painted without blocking partial/reconstruct
                    # cuts on contamination; full runs order painting after contamination when both are in the cut.
                    depends_on=reader_keys,
                    working_set_bytes=recombination_bytes if family == "recombination" else 0,
                )
            )
    if pair_sharing is not None and "painting" in dependencies:
        reader_keys = tuple(TaskKey("report", "contig", scope=contig, round="pair_sharing") for contig in results.contigs)
        for contig, dependency, rkey in zip(results.contigs, dependencies["painting"], reader_keys, strict=True):
            if selected_set is not None and rkey not in selected_set:
                continue
            tasks.append(
                make_task(
                    "pair_sharing",
                    contig_pair_sharing,
                    (output, results, contig),
                    contig=contig,
                    depends_on=(dependency,),
                    kwargs={"genetic_maps": pair_sharing.for_contig(contig)},
                    working_set_bytes=_contig_working_set_bytes(results, contig, "pair_sharing"),
                )
            )
        gkey = TaskKey("report", "run", scope="run", round="pair_sharing")
        if selected_set is None or gkey in selected_set:
            tasks.append(
                make_task(
                    "pair_sharing",
                    write_pair_sharing,
                    (output, results, tuple(ResultRef(k) for k in reader_keys)),
                    depends_on=reader_keys,
                )
            )
    for name, writer in (
        ("calibration", write_calibration),
        ("contamination", write_contamination),
        ("truth", _truth),
        ("relatedness", _relatedness),
        ("pedigree", _pedigree),
        ("refit", _refit),
        ("phase", _phase),
        ("complete", write_ties),
    ):
        if name not in dependencies:
            continue
        round_name = "ties" if name == "complete" else name
        gkey = TaskKey("report", "run", scope="run", round=round_name)
        kwargs = {}
        after = tuple(dependencies[name])
        if name == "pedigree":
            after += tuple(dependencies.get("contamination", ()))
        if name == "complete":
            # founder_refit emits no shared tie events; per-contig tie sources finish once painting publishes.
            sources = tuple(dependencies.get("painting", ())) or dependencies.get("science", after)
            run_sources: list = []
            by_scope: dict[str, list] = {}
            for key in sources:
                if key.scope == "run":
                    run_sources.append(key)
                else:
                    by_scope.setdefault(key.scope, []).append(key)
            reader_keys = tuple(TaskKey("report", "contig", scope=contig, round="ties") for contig in results.contigs)
            for contig, rkey in zip(results.contigs, reader_keys, strict=True):
                if selected_set is not None and rkey not in selected_set:
                    continue
                tasks.append(
                    make_task(
                        "ties",
                        contig_ties,
                        (results, contig),
                        contig=contig,
                        depends_on=tuple(dict.fromkeys((*by_scope.get(contig, ()), *run_sources))),
                        working_set_bytes=_contig_working_set_bytes(results, contig, "ties"),
                    )
                )
            kwargs = {
                "collected": tuple(ResultRef(k) for k in reader_keys),
                "reverse_conventions": reverse_conventions,
            }
            after += reader_keys
        if selected_set is None or gkey in selected_set:
            tasks.append(
                make_task(
                    round_name,
                    writer,
                    (output, results, results.contigs) if name == "complete" else (output, results),
                    kwargs=kwargs,
                    depends_on=after,
                    max_cores=max(1, len(results.contigs)) if name == "calibration" else 1,
                    working_set_bytes=(
                        (calibration_bytes or _calibration_working_set_bytes(results))
                        if name == "calibration"
                        else 0
                    ),
                )
            )
    return tuple(tasks)
