"""Declare the pedigree graph and its independently runnable checkpoint cuts."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ...store.namespace import StoreLocation

from ..inputs.protocol import analysis_contigs
from ...contracts.genetic_map import GeneticMapSet
from ...core.concurrency import threaded_each
from ...core.digest import json_digest
from ...science.pedigree.budget.parameters import TRIO_SCAN_CANDIDATE_CAP
from ...core.errors import InputError, SettingsError
from ...store.protocol import NumericalPolicy
from ...store.store import CheckpointStore
from ..context import StageRun
from ..framework import Expansion, RecordKey, ResourceRequest, ResultRef, Task, TaskKey, gather_expansion
from ..relatedness.working_map import map_identity, working_maps
from . import prepare
from .records import PRODUCT, contig_causes, published_identity, run_parameters

CONTIG_STEPS = ("prepare",)
RUN_STEPS = ("contamination", "refit-priors", "gather")


def _prepare(root, manifest, maps, contig, parameters, policy, *, threads=1):
    store = CheckpointStore(root, nthreads=threads)
    maps = working_maps(store, manifest, maps)
    result = prepare.prepare_stored(root, manifest, maps.for_contig(contig), parameters, policy, threads=threads)
    return result.identity


def _after_prepared(
    references: tuple[prepare.PreparedReference, ...],
    root: str,
    manifest: Mapping[str, Any],
    *,
    threads: int = 1,
) -> dict[RecordKey, str]:
    """Both entry points gather the same prepared panels. Length never selects a release policy."""
    from .decision import run_stored

    return run_stored(root, manifest, workers=threads, prepared=references)


def prepare_working_set_bytes(store: CheckpointStore, manifest: Mapping[str, Any], contig: str) -> int:
    """Estimate resident working-set bytes for one contig pedigree preparation task from O(1) metadata."""
    from ..painting.repaint import REFIT_REFERENCE

    file = store.contig(contig)
    if file.has(prepare.KEY):
        return 0
    paint_info = file.info(REFIT_REFERENCE)
    upstream = 0 if paint_info is None else int(paint_info.decoded_bytes)
    n_samples = len(manifest.get("sample_ids", ())) if isinstance(manifest, Mapping) else 0
    floor = max(64 << 20, n_samples * (2 << 20))
    if upstream > 0:
        return max(floor, upstream)
    return floor if n_samples > 0 else (64 << 20)


def decision_working_set_bytes(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    contigs: tuple[str, ...],
    maximum_cores: int,
) -> int:
    """Estimate resident working-set bytes for the genome-wide pedigree decision task from O(1) metadata."""
    if store.run.has(PRODUCT):
        return 0
    n_samples = len(manifest.get("sample_ids", ())) if isinstance(manifest, Mapping) else 0
    if n_samples == 0:
        return 0
    prepared_bytes = 0
    for contig in contigs:
        info = store.contig(contig).info(prepare.KEY)
        if info is not None:
            prepared_bytes += int(info.decoded_bytes)
    active_threads = max(1, min(max(1, int(maximum_cores)), n_samples))
    est_bins = (
        max(1024, prepared_bytes // max(1, 4 * n_samples))
        if prepared_bytes > 0
        else max(2048, max(1, len(contigs)) * 1024)
    )
    # Each bin owns a pair of float64 matrices. Use the design width of 30
    # founders for admission only. The scoring code uses each actual width.
    # While joining contigs, the source matrices and flat tables coexist.
    evidence_bytes = 16 * (30**2 + 1) * est_bins
    panel_bytes = 8 * n_samples * est_bins  # raw int16 pairs plus int32 run ends
    # Nine dyad fields, overlap counts, containing and residual tables, and
    # the graph's membership and competing probability matrices.
    dyad_bytes = 144 * n_samples * n_samples
    cap = TRIO_SCAN_CANDIDATE_CAP
    rows = min(n_samples, cap + max(cap, 256))
    words = (est_bins + 63) // 64
    # Four comparison masses, plus five packed masks per worker. Reserve
    # float64 space even if the selected panel fits exact 16-bit units.
    scan_bytes = active_threads * rows * (4 * 8 * est_bins + 5 * words * 8)
    base = 128 << 20
    return base + prepared_bytes + panel_bytes + evidence_bytes + max(evidence_bytes, dyad_bytes + scan_bytes)


def _probe_prepare_working_set_bytes(root: str | StoreLocation, manifest: Mapping[str, Any], contig: str) -> int:
    return prepare_working_set_bytes(CheckpointStore(root), manifest, contig)


def _probe_decision_working_set_bytes(
    root: str | StoreLocation,
    manifest: Mapping[str, Any],
    contigs: tuple[str, ...],
    maximum_cores: int,
) -> int:
    return decision_working_set_bytes(CheckpointStore(root), manifest, contigs, maximum_cores)


def pipeline_start(
    root: str,
    maps: GeneticMapSet,
    manifest: Mapping[str, Any] | None,
    maximum_cores: int,
    *,
    threads: int = 1,
    gather_only: bool = False,
) -> Expansion | dict[RecordKey, str]:
    """Schedule lean preparation in parallel, then one panel decision.

    Scatter reuses the same gather. Keeping orchestration here isolates ``stages.pedigree.prepare``'s
    code-dependency closure from ``decision`` and ``budget``.
    """
    from ...science.pedigree.precheck import precheck
    from .decision import product_receipt

    store = CheckpointStore(root, nthreads=threads)
    store.check_layout()
    manifest = store.manifest("run") if manifest is None else manifest
    if manifest is None:
        raise InputError("pedigree requires the bound run manifest")

    parameters = run_parameters(manifest)
    numerical_policy = NumericalPolicy(**manifest["numerical_policy"])
    contigs = analysis_contigs(manifest).included
    precheck(len(manifest["sample_ids"]), basis="configured")
    maps = working_maps(store, manifest, maps)  # the preparation and descriptive map summary read this map
    if any(json_digest(maps.identity(c)) != map_identity(store, manifest, c) for c in contigs):
        raise InputError("pedigree maps differ from the run's working maps")
    causes = None
    if gather_only or store.run.has(PRODUCT):
        causes = contig_causes(store, manifest)
        identity = published_identity(store, manifest, causes=causes)
        if identity is not None:
            return product_receipt(identity)
    if gather_only:
        assert causes is not None
        references = tuple(
            threaded_each(
                lambda c: prepare.prepared_reference(store, c, parameters, numerical_policy, causes[c]), contigs
            )
        )
    else:
        references = ()

    from ..painting.repaint import REFIT_REFERENCE

    tasks = tuple(
        Task(
            TaskKey("pedigree", "prepare", c),
            prepare.prepare_stored,
            args=(root, manifest, maps.for_contig(c), parameters, numerical_policy),
            affinity=c,
            resources=ResourceRequest(
                max_cores=maximum_cores,
                working_set_bytes=prepare_working_set_bytes(store, manifest, c),
            ),
            inputs=(RecordKey(c, REFIT_REFERENCE), RecordKey(c, "evidence")),
            outputs=(RecordKey(c, prepare.KEY),),
            thread_argument="threads",
        )
        for c in contigs
        if not gather_only
    )
    return gather_expansion(
        tasks,
        TaskKey("pedigree", "decision"),
        _after_prepared,
        args=(references or tuple(ResultRef(t.key) for t in tasks), root, manifest),
        resources=ResourceRequest(
            max_cores=maximum_cores,
            working_set_bytes=decision_working_set_bytes(store, manifest, contigs, maximum_cores),
        ),
        outputs=(RecordKey("run", PRODUCT),),
        thread_argument="threads",
        working_set_probe=partial(_probe_decision_working_set_bytes, root, manifest, contigs, maximum_cores),
    )


def task(key, context: StageRun, *, gather_only=False) -> Task:
    """Declare the selected checkpoint publication or the full pedigree expansion."""
    resources = ResourceRequest(max_cores=context.cores)
    if key.unit == "run":
        return Task(
            key,
            pipeline_start,
            args=(context.root, context.maps, context.manifest, context.cores),
            kwargs=dict(gather_only=gather_only),
            resources=resources,
            thread_argument="threads",
        )
    manifest = context.manifest
    if manifest is None:
        raise InputError("pedigree requires the bound run manifest")
    base = (context.root, manifest)
    parameters = run_parameters(manifest)
    policy = NumericalPolicy(**manifest["numerical_policy"])
    working_set_probe = None
    if key.unit == "prepare":
        action, args, product = _prepare, (*base, context.maps, key.scope, parameters, policy), prepare.KEY
        store = CheckpointStore(context.root)
        resources = ResourceRequest(
            max_cores=context.cores,
            working_set_bytes=prepare_working_set_bytes(store, manifest, key.scope),
        )
        working_set_probe = partial(_probe_prepare_working_set_bytes, context.root, manifest, key.scope)
    else:
        raise SettingsError(f"unsupported pedigree task {key.unit}")
    return Task(
        key,
        action,
        args,
        resources=resources,
        thread_argument="threads",
        outputs=(RecordKey(key.scope, product),),
        working_set_probe=working_set_probe,
    )
