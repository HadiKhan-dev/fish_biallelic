"""Publish the genome-wide observed-parent decision from checked preparation records.

Normal runs and scatter gather converge here. A matching cold resume needs only
headers, model identities and the map diagnostic, never the fitted panel in RAM.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ...core.concurrency import threaded_each
from ...core.errors import InputError
from ...engine.cpu import TASK_THREADS, thread_team
from ...science.pedigree import budget, budget_release
from ...science.pedigree.precheck import precheck
from ...store.namespace import StoreLocation
from ...store.protocol import claim
from ...store.store import CheckpointStore
from ..evidence import records as evidence_records
from ..framework import RecordKey, ResourceRequest, Task, TaskKey, publish_product
from . import model_data, prepare
from .codec import PedigreeAdapter
from .records import PRODUCT, BoundInputs, bound_inputs, published_identity


def product_receipt(identity: str) -> dict[RecordKey, str]:
    """The graph passes the receipt. Readers retrieve the checked product."""
    return {RecordKey("run", PRODUCT): identity}


def _observed_counts(readers: CheckpointStore, bound: BoundInputs) -> np.ndarray:
    """Exact integer counts, used only to assign canonical slots after the decision."""
    n = len(bound.sample_ids)
    counts = np.empty((len(bound.contigs), n), dtype=np.int64)
    # Split a single large chromosome into independent ranges as in the preparation reader.
    boundaries = np.linspace(0, n, min(8, n) + 1, dtype=int)
    units = [
        (k, name, identity, a, b)
        for k, (name, identity) in enumerate(bound.dependencies.evidence)
        for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]

    def count(unit):
        _, name, identity, a, b = unit
        return evidence_records.load_observed_counts(readers.contig(name), expected_identity=identity, rows=(a, b))

    for (k, _, _, a, b), values in zip(units, threaded_each(count, units), strict=True):
        counts[k, a:b] = values
    return counts


def _predict(readers: CheckpointStore, bound: BoundInputs, workers: int) -> tuple[budget.Claims, int]:
    """Discard each chromosome's emission arrays immediately after extracting the label tracks."""
    references = [
        prepare.PreparedReference(c, identity, summary.omitted_reason)
        for (c, identity), summary in zip(bound.dependencies.prepared, bound.summary, strict=True)
        if summary.omitted_reason is None
    ]

    def extract(reference: prepare.PreparedReference) -> list[tuple[np.ndarray, np.ndarray]]:
        return budget_release.class_data(prepare._required_prepared(readers, reference))

    with thread_team(default=workers):
        pieces = threaded_each(extract, references)
    arrays = budget_release.collect(pieces, len(bound.sample_ids))
    del pieces
    bins = int(arrays[0].shape[1])
    # No nested teams: the contig map is complete before the shared scan starts.
    with thread_team(default=workers):
        return budget.predict(*arrays, curves=model_data.tables(), model=model_data.models()), bins


def run_stored(
    root: str | StoreLocation,
    manifest: Mapping[str, Any] | None = None,
    *,
    workers: int = 1,
    prepared: tuple[prepare.PreparedReference, ...] | None = None,
    scale_identity: str | None = None,
) -> dict[RecordKey, str]:
    """Use a single calibrated decision at every material length, with no map-based veto or rescue."""
    store = CheckpointStore(root, nthreads=workers)
    store.check_layout()
    manifest = store.manifest("run") if manifest is None else manifest
    if manifest is None:
        raise InputError("pedigree requires the bound run manifest")
    precheck(len(manifest["sample_ids"]), basis="configured")
    identity = published_identity(store, manifest)
    if identity is not None:
        return product_receipt(identity)
    bound = bound_inputs(store, manifest)
    if prepared is not None and tuple((r.contig, r.identity) for r in prepared) != bound.dependencies.prepared:
        raise InputError("pedigree gather inputs differ from the prepared contig axis")
    if scale_identity is not None and scale_identity != bound.dependencies.map_scale:
        raise InputError("pedigree gather map diagnostic differs from the bound run")
    identity = bound.identity
    readers = store.with_threads(TASK_THREADS)
    with claim(store.run, PRODUCT, identity) as needed:
        if needed:
            claims, bins = _predict(readers, bound, workers)
            if np.any(claims.kind == 0):
                with thread_team(default=workers):
                    counts: np.ndarray | tuple[()] = _observed_counts(readers, bound)
            else:
                counts = ()
            product = budget_release.assemble(
                bound.sample_ids,
                bound.summary,
                bound.axis,
                bound.map_scale,
                bound.parameters,
                claims,
                counts,
                bins=bins,
            )
            publish_product(store.run, PRODUCT, identity, product, PedigreeAdapter())
    return product_receipt(identity)


def task_stored(
    root: str,
    manifest: Mapping[str, Any] | None = None,
    *,
    cores: int = 1,
    depends_on: tuple[TaskKey, ...] = (),
) -> Task:
    """Standalone replay after all preparation records and the map diagnostic are published."""
    return Task(
        TaskKey("pedigree", "decision"),
        run_stored,
        args=(root, manifest),
        depends_on=depends_on,
        resources=ResourceRequest(max_cores=cores),
        outputs=(RecordKey("run", PRODUCT),),
        thread_argument="workers",
    )
