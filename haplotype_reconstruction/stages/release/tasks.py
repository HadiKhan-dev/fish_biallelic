"""Declare the production founder-release action over checked typed products."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from ...contracts.roles import require_schema
from ...core.errors import InputError
from ...store.protocol import read_items
from ..context import StageRun
from ..framework import RecordKey, ResourceRequest, Task, TaskKey, contig_cores, read_matching_header
from ..inputs.products import required_product, task_inputs

# Cap fresh release core lease (carrier_observed prange scales up to ~8 cores; withhold/release_founders are serial).
_RELEASE_MAX_CORES = 8


def run(root: str, contig: str, *, team: int = 1) -> str:
    """Pass checked typed inputs to assembly's release operation without transforming them."""
    from . import records
    from .compute import execute_release

    reader, store = task_inputs(root)
    file = store.contig(contig)
    expected = records.expected(store, reader.manifest, product="release", contig=contig)
    if read_matching_header(file, expected.key, expected.identity, schemas=expected.schema) is None:
        execute_release(
            lambda: _load_inputs(reader, file, expected, contig), file, expected.identity, cores=team
        )
    return expected.identity


def _load_inputs(reader, file, expected, contig):
    """Materialise products only for the worker holding the publication claim."""
    from ..assembly import records as assembly_records
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records
    from ..refit import records as refit_records
    from .compute import ReleaseEvidence, ReleaseInputs

    requests = getattr(expected, "upstream_requests", None)
    assembly = (
        reader.require(requests["assembly"], contig)
        if requests is not None
        else required_product(reader, assembly_records, "assembly", contig)
    )
    painting_request = (
        requests["painting"]
        if requests is not None
        else reader.request(painting_records, "painting", contig, panels=False, emissions=False)
    )
    if painting_request is not None:
        painting_request = replace(
            painting_request, assembly=(tuple(assembly.prepared), tuple(assembly.components))
        )
    painting = reader.require(painting_request, contig)
    refit_request = (
        requests["refit"] if requests is not None else reader.request(refit_records, "refit", contig, panels=False)
    )
    if refit_request is not None:
        refit_request = replace(refit_request, painting=painting)
    refit = reader.require(refit_request, contig)
    if requests is not None:
        # Reuse the already-derived, receipt-checked evidence request from expected() and batch header/positions/
        # search_alleles_reversed into one read_items call before projecting observed once (A07-10).
        ev_identity = requests["evidence"].identity
        ev_header = read_items(
            file,
            evidence_records.EVIDENCE,
            ev_identity,
            ("schema", "gl_encoding", "positions", "search_alleles_reversed"),
        )
        if ev_header is None:
            raise KeyError(evidence_records.EVIDENCE)
        version = require_schema(ev_header.payload, evidence_records.SCHEMA)
        encoding = ev_header.payload["gl_encoding"]
        if encoding not in ("dense", "coded", "paired"):
            raise InputError(f"unsupported GL encoding {encoding!r}")
        observed = evidence_records._load_arrays_with_layout(
            file, ("observed",), ev_identity, None, (version, encoding)
        )["observed"]
        evidence = ReleaseEvidence(
            positions=ev_header.payload["positions"],
            observed=observed,
            search_alleles_reversed=bool(ev_header.payload.get("search_alleles_reversed", False)),
        )
    else:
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
    return ReleaseInputs(assembly, painting, refit, evidence)


def _release_bytes(root, contig: str) -> int:
    """Price upstream payloads after publication, including rebuilt panels and the dense mask."""
    from ...store.store import CheckpointStore

    file = CheckpointStore(root).contig(contig)
    keys = ("assembly/completion", "assembly/final", "painting", "founder_refit", "evidence")
    with file.batch(keys=keys) as reader:
        sizes = {k: info.decoded_bytes for k in keys if (info := reader.info(k)) is not None}
    # Whole evidence is an envelope for the projected observations. Prepared panel-sized
    # arrays are also materialised for painting and refit, alongside the assembly copy.
    return sum(sizes.values()) + 2 * sizes.get("assembly/completion", 0)


def task(key: TaskKey, context: StageRun) -> Task:
    """Declare option-independent founder release with its existing dependencies."""
    from . import records

    max_cores = contig_cores(
        context, key.scope, records.RELEASE, (records.RELEASE,),
        lambda store, manifest: records.expected(store, manifest, product="release", contig=key.scope),
        cap=_RELEASE_MAX_CORES,
    )
    return Task(
        key,
        run,
        (context.root, key.scope),
        depends_on=tuple(
            TaskKey(stage, "contig", key.scope) for stage in ("assembly", "painting", "refit", "evidence")
        ),
        outputs=(RecordKey(key.scope, records.RELEASE),),
        resources=ResourceRequest(1, max_cores),
        working_set_probe=partial(_release_bytes, context.root, key.scope),
        thread_argument="team",
    )
