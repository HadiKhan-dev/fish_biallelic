"""Declare the production founder-release action over checked typed products."""

from __future__ import annotations

from dataclasses import replace

from ...contracts.roles import require_schema
from ...store.protocol import is_complete, read_items
from ...store.store import CheckpointStore
from ..inputs.products import task_inputs, required_product
from ..context import StageRun
from ..framework import Task, TaskKey, RecordKey, ResourceRequest


def run(root: str, contig: str, *, team: int = 1) -> str:
    """Pass checked typed inputs to assembly's release operation without transforming them."""
    from ..assembly import records as assembly_records
    from .compute import ReleaseEvidence, ReleaseInputs, execute_release
    from . import records
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records
    from ..refit import records as refit_records

    reader, store = task_inputs(root)
    file = store.contig(contig)
    expected = records.expected(store, reader.manifest, product="release", contig=contig)
    saved = read_items(file, expected.key, expected.identity, ("schema",))
    if saved is not None:
        require_schema(saved.payload, expected.schema)
        return expected.identity
    # Decode assembly once, reuse it to reconstruct painting panels (skipping unused
    # painting/cache), reuse that painting for refit panels, and read only the
    # positions/observed/search_alleles_reversed evidence fields (no GLs).
    assembly = required_product(reader, assembly_records, "assembly", contig)
    painting_request = reader.request(painting_records, "painting", contig, panels=False, emissions=False)
    if painting_request is not None:
        painting_request = replace(painting_request, assembly=(tuple(assembly.prepared), tuple(assembly.components)))
    painting = reader.require(painting_request, contig)
    refit_request = reader.request(refit_records, "refit", contig, panels=False)
    if refit_request is not None:
        refit_request = replace(refit_request, painting=painting)
    refit = reader.require(refit_request, contig)
    evidence_request = reader.request(evidence_records, "evidence", contig)
    reader.require_receipt(evidence_request, contig)
    evidence_arrays = evidence_records.load_arrays(
        file, ("positions", "observed"), expected_identity=evidence_request.identity
    )
    evidence = ReleaseEvidence(
        positions=evidence_arrays["positions"],
        observed=evidence_arrays["observed"],
        search_alleles_reversed=evidence_records.load_search_alleles_reversed(
            file, expected_identity=evidence_request.identity
        ),
    )
    execute_release(
        ReleaseInputs(assembly, painting, refit, evidence), file, expected.identity, cores=team
    )
    return expected.identity


def _has_matching_release(context: StageRun, contig: str) -> bool:
    """Downgrade to 1 core only when a release matching the expected derivation is complete."""
    from ...core.errors import InputError, InvariantError
    from ...store.container import CheckpointMismatch
    from . import records

    store = CheckpointStore(context.root)
    file = store.contig(contig)
    if not file.has(records.RELEASE):
        return False
    manifest = context.manifest
    if manifest is None:
        try:
            manifest = task_inputs(context.root)[0].manifest
        except Exception:
            return False
    try:
        expected = records.expected(store, manifest, product="release", contig=contig)
        return is_complete(file, {records.RELEASE: expected.identity})
    except (CheckpointMismatch, InputError, InvariantError, KeyError, FileNotFoundError):
        return False


def task(key, context: StageRun) -> Task:
    """Declare option-independent founder release with its existing dependencies."""
    from .records import RELEASE

    existing = _has_matching_release(context, key.scope)
    return Task(key, run, (context.root, key.scope),
                depends_on=tuple(TaskKey(stage, "contig", key.scope) for stage in ("assembly", "painting", "refit", "evidence")),
                outputs=(RecordKey(key.scope, RELEASE),), resources=ResourceRequest(1, 1 if existing else context.cores),
                thread_argument="team")
