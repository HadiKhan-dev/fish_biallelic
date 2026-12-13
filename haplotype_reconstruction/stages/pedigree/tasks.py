"""Declare the pedigree graph and its independently runnable checkpoint cuts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...contracts.contigs import AnalysisContigs
from ...contracts.genetic_map import GeneticMapSet
from ...contracts.payload import from_payload
from ...core.concurrency import threaded_each
from ...core.digest import json_digest
from ...core.errors import InputError, SettingsError
from ...engine.graph import Expansion, ResultRef
from ...store.protocol import NumericalPolicy
from ...store.store import CheckpointStore
from ..context import StageRun
from ..framework import RecordKey, ResourceRequest, Task, TaskKey
from ..relatedness.working_map import map_identity, working_maps
from . import map_scale, prepare
from .records import PRODUCT, published_identity, run_parameters

CONTIG_STEPS = ("prepare", "map-inputs", "map-frames")
RUN_STEPS = ("contamination", "refit-priors", "map-pairs", "gather")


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
    scale_identity: str,
) -> dict[RecordKey, str]:
    """Both entry points gather the same prepared panels. Length never selects a release policy."""
    from .decision import run_stored

    return run_stored(root, manifest, workers=threads, prepared=references, scale_identity=scale_identity)


def pipeline_start(
    root: str, maps: GeneticMapSet, manifest: Mapping[str, Any] | None, maximum_cores: int, *,
    threads: int = 1, gather_only: bool = False,
) -> Expansion | dict[RecordKey, str]:
    """Schedule lean preparation and map diagnostics in parallel, then one panel decision.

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
    contigs = AnalysisContigs.from_manifest(manifest).included
    precheck(len(manifest["sample_ids"]), basis="configured")
    maps = working_maps(store, manifest, maps)  # the preparation and descriptive map summary read this map
    if any(json_digest(maps.identity(c)) != map_identity(store, manifest, c) for c in contigs):
        raise InputError("pedigree maps differ from the run's working maps")
    causes = None
    if gather_only or (store.run.has(PRODUCT) and store.run.has(map_scale.KEY)):
        causes = map_scale.contig_causes(store, manifest)
        identity = published_identity(store, manifest, causes=causes)
        if identity is not None:
            return product_receipt(identity)
    if gather_only:
        contig_inputs, _ = causes
        references = tuple(threaded_each(
            lambda c: prepare.prepared_reference(store, c, parameters, numerical_policy, contig_inputs[c]), contigs
        ))
    else:
        references = ()

    from ...science.painting.parameters import PaintingParameters
    from ..painting.records import reference_key

    painting_key = reference_key(from_payload(PaintingParameters, manifest["parameters"]["painting"]))
    tasks = tuple(
        Task(
            TaskKey("pedigree", "prepare", c),
            prepare.prepare_stored,
            args=(root, manifest, maps.for_contig(c), parameters, numerical_policy),
            affinity=c,
            resources=ResourceRequest(max_cores=maximum_cores),
            inputs=(RecordKey(c, painting_key), RecordKey(c, "evidence")),
            outputs=(RecordKey(c, prepare.KEY),),
            thread_argument="threads",
        )
        for c in contigs if not gather_only
    )
    # Compute the map diagnostic in parallel with preparations; decision embeds its summary into Pedigree.
    scale = Task(
        TaskKey("pedigree", "map_scale"),
        map_scale.run_stored,
        args=(root, manifest, maps, parameters, numerical_policy),
        kwargs=dict(maximum_cores=maximum_cores, gather_only=gather_only),
        resources=ResourceRequest(max_cores=maximum_cores),
        inputs=tuple(RecordKey(c, painting_key) for c in contigs),
        outputs=(RecordKey("run", map_scale.KEY),),
        thread_argument="threads",
    )
    gather = Task(
        TaskKey("pedigree", "decision"),
        _after_prepared,
        args=(references or tuple(ResultRef(t.key) for t in tasks), root, manifest),
        kwargs=dict(scale_identity=ResultRef(scale.key)),
        depends_on=tuple(t.key for t in tasks) + (scale.key,),
        resources=ResourceRequest(max_cores=maximum_cores),
        outputs=(RecordKey("run", PRODUCT),),
        thread_argument="threads",
    )
    return Expansion((scale,) + tasks, gather)


def task(key, context: StageRun, *, gather_only=False) -> Task:
    """Declare the selected checkpoint publication or the full pedigree expansion."""
    resources = ResourceRequest(max_cores=context.cores)
    if key.unit == "run":
        return Task(key, pipeline_start,
                    args=(context.root, context.maps, context.manifest, context.cores),
                    kwargs=dict(gather_only=gather_only), resources=resources, thread_argument="threads")
    manifest = context.manifest
    if manifest is None:
        raise InputError("pedigree requires the bound run manifest")
    base = (context.root, manifest)
    parameters = run_parameters(manifest)
    policy = NumericalPolicy(**manifest["numerical_policy"])
    if key.unit == "prepare":
        action, args, product = _prepare, (*base, context.maps, key.scope, parameters, policy), prepare.KEY
    elif key.unit == "map-inputs":
        action, args, product = map_scale.scatter_inputs, (*base, key.scope), map_scale.INPUTS
    elif key.unit == "map-pairs":
        action, args, product = map_scale.scatter_pairs, (*base, parameters, policy), map_scale.PAIRS
    elif key.unit == "map-frames":
        action, args, product = map_scale.scatter_frames, (*base, key.scope, parameters, policy), map_scale.FRAMES
    else:
        raise SettingsError(f"unsupported pedigree task {key.unit}")
    return Task(key, action, args, resources=resources, thread_argument="threads",
                outputs=(RecordKey(key.scope, product),))
