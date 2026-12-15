"""Publish the genome-wide observed-parent decision from checked preparation records.

Normal runs and scatter gather converge here. A matching cold resume needs only
headers and model identities, never the fitted panel in RAM.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import numpy as np

from ...contracts.observations import observation_counts
from ...core.concurrency import threaded_each
from ...core.errors import InputError
from ...engine.cpu import TASK_THREADS, thread_team
from ...science.pedigree import budget, budget_release
from ...science.pedigree.precheck import precheck
from ...store.namespace import StoreLocation
from ...store.protocol import claim
from ...store.store import CheckpointStore
from ..evidence import records as evidence_records
from ..framework import RecordKey, publish_product
from . import model_data, prepare
from .codec import PedigreeAdapter
from .records import PRODUCT, BoundInputs, bound_inputs, published_identity


def product_receipt(identity: str) -> dict[RecordKey, str]:
    """The graph passes the receipt. Readers retrieve the checked product."""
    return {RecordKey("run", PRODUCT): identity}


def _contig_observed_counts(
    readers: CheckpointStore,
    name: str,
    identity: str,
    n: int,
    parent_rows: tuple[int, ...] | None,
) -> np.ndarray:
    """Exact int64 [N] observed-site counts for one contig, reading only ``parent_rows`` when specified."""
    if parent_rows is None:
        return evidence_records.load_observed_counts(readers.contig(name), expected_identity=identity)
    values = np.zeros(n, dtype=np.int64)
    if not parent_rows:
        return values
    spans: list[tuple[int, int]] = []
    start = stop = parent_rows[0]
    for row in parent_rows[1:]:
        if row == stop + 1:
            stop = row
        else:
            spans.append((start, stop + 1))
            start = stop = row
    spans.append((start, stop + 1))
    with evidence_records.open_arrays(readers.contig(name), ("observed",), expected_identity=identity) as arrays:
        observed = arrays["observed"]
        for lo, hi in spans:
            values[lo:hi] = observation_counts(observed, axis=1, rows=(lo, hi))
    return values


def _observed_counts_for_parents(
    readers: CheckpointStore,
    bound: BoundInputs,
    parent_rows: tuple[int, ...] | None = None,
) -> Iterator[np.ndarray]:
    """Lazy contig-by-contig observed counts for canonical slot ordering (stops once all released pairs differ)."""
    n = len(bound.sample_ids)
    for name, identity in bound.dependencies.evidence:
        yield _contig_observed_counts(readers, name, identity, n, parent_rows)


def _observed_counts(readers: CheckpointStore, bound: BoundInputs) -> Iterator[np.ndarray]:
    """Exact integer counts, yielded contig-by-contig for canonical slot ordering after the decision."""
    return _observed_counts_for_parents(readers, bound, None)


_DEFAULT_OBSERVED_COUNTS = _observed_counts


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


def _validate_gather_inputs(
    bound: BoundInputs,
    prepared: tuple[prepare.PreparedReference, ...] | None,
) -> None:
    if prepared is not None and tuple((r.contig, r.identity) for r in prepared) != bound.dependencies.prepared:
        raise InputError("pedigree gather inputs differ from the prepared contig axis")


def run_stored(
    root: str | StoreLocation,
    manifest: Mapping[str, Any] | None = None,
    *,
    workers: int = 1,
    prepared: tuple[prepare.PreparedReference, ...] | None = None,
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
        if prepared is not None:
            _validate_gather_inputs(bound_inputs(store, manifest), prepared)
        return product_receipt(identity)
    bound = bound_inputs(store, manifest)
    _validate_gather_inputs(bound, prepared)
    identity = bound.identity
    readers = store.with_threads(TASK_THREADS)
    with claim(store.run, PRODUCT, identity) as needed:
        if needed:
            claims, bins = _predict(readers, bound, workers)
            if np.any(claims.kind == 0):
                n_samples = len(bound.sample_ids)
                pair_parents = tuple(
                    sorted({int(p) for p in claims.edges[claims.kind == 0].ravel() if 0 <= int(p) < n_samples})
                )
                with thread_team(default=workers):
                    counts: Iterable[np.ndarray] = (
                        _observed_counts_for_parents(readers, bound, pair_parents)
                        if _observed_counts is _DEFAULT_OBSERVED_COUNTS
                        else _observed_counts(readers, bound)
                    )
                    product = budget_release.assemble(
                        bound.sample_ids,
                        bound.summary,
                        bound.axis,
                        bound.parameters,
                        claims,
                        counts,
                        bins=bins,
                    )
            else:
                product = budget_release.assemble(
                    bound.sample_ids,
                    bound.summary,
                    bound.axis,
                    bound.parameters,
                    claims,
                    (),
                    bins=bins,
                )
            publish_product(store.run, PRODUCT, identity, product, PedigreeAdapter())
    return product_receipt(identity)
