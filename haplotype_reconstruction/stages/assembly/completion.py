"""Publish the prepared panels and construct the shared assembly evidence view.

The prepared panels are local selection's panels, read from their stored posterior at the release level without the
supporter rule (science.assembly.prepared; 4.32 removed the completion fills, model audit section F). The record keeps
its key, ``completion``: it is the seam at which a final or context
assembly starts and resumes. No scientific result depends on worker allocation.
Method: docs/methods/assembly.md#prepared-panels.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any
from weakref import finalize

import numpy as np

from haplotype_reconstruction.contracts.assembly import CompletionProduct
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.core.ties import TieCounts
from haplotype_reconstruction.engine.workers import (
    SharedArrayRef,
    attach_shared_array,
    close_shared_memory,
)
from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence
from haplotype_reconstruction.science.assembly.prepared import prepare_panels
from haplotype_reconstruction.science.assembly.run import AssemblyInputs
from ..framework import claim_or_load

from .records import COMPLETION, RecordCapability, decode_completion, encode_completion


def complete_stage(inputs: AssemblyInputs, records: RecordCapability | None) -> CompletionProduct:
    """Resume the published prepared panels, or prepare and publish them once. The summary holds the (empty) tie
    events that the tie report reads at this seam and the fit that calibrated the panels' posterior."""

    def _build() -> CompletionProduct:
        summary = dict(tie_events=to_payload(TieCounts(())))
        if inputs.calibration is not None:
            summary["calibration"] = dict(inputs.calibration)
        prepared = inputs.prepared if inputs.prepared is not None else prepare_panels(inputs.panels, inputs.release_level)
        return CompletionProduct(prepared, summary)

    if records is None:
        return _build()

    def _load() -> CompletionProduct:
        stored = records.load(COMPLETION)
        assert stored is not None
        return decode_completion(stored)

    return claim_or_load(
        records.file, records.key(COMPLETION), records.derivation(COMPLETION),
        load=_load, compute=_build, save=lambda product: records.save(COMPLETION, encode_completion(product)),
    )


def expand_completion(
    inputs: AssemblyInputs,
    records: RecordCapability | None,
    then: Callable[..., Any],
    *,
    cores: int = 1,
) -> Any:
    """Resume or publish the prepared panels, then continue the assembly (``then(product, cores=cores)``)."""
    stored = None if records is None else records.load(COMPLETION)
    if stored is not None:
        return then(decode_completion(stored), cores=cores)
    return then(complete_stage(inputs, records), cores=cores)


@dataclass
class SharedEvidence:
    """Stage-owned lifetime of engine shared arrays and the plain science view.

    Child batches receive only scoring_ref and attach without copying. The owner
    keeps the segments alive until their last consumer and can release neutral
    independently before final refinement. No handle enters AssemblyEvidence.
    """

    view: AssemblyEvidence
    references: dict[str, SharedArrayRef]
    handles: dict[str, SharedMemory]

    @property
    def scoring_ref(self) -> SharedArrayRef:
        return self.references["scoring"]

    def release_neutral(self) -> None:
        self.view.release_neutral()
        handle = self.handles.pop("neutral", None)
        self.references.pop("neutral", None)
        if handle is not None:
            close_shared_memory((handle,), unlink=True)

    def close(self) -> None:
        """Close only after all science consumers have completed."""
        close_shared_memory(tuple(self.handles.values()), unlink=True)
        self.handles.clear()
        self.references.clear()

    def __enter__(self) -> SharedEvidence:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@contextmanager
def attached_scoring(scoring: np.ndarray | SharedArrayRef) -> Iterator[np.ndarray]:
    """Borrow a child worker's scoring view without a transport copy."""
    if isinstance(scoring, np.ndarray):
        yield scoring
        return
    handle, array = attach_shared_array(scoring)
    array.flags.writeable = False
    try:
        yield array
    except BaseException:
        # Fail-fast team unwinding may leave a sibling in a native call until
        # the supervisor reaps the worker. Views keep this root ndarray alive.
        # Never unmap a buffer underneath one, including at interpreter exit.
        finalize(array, close_shared_memory, (handle,)).atexit = False
        raise
    else:
        close_shared_memory((handle,))
