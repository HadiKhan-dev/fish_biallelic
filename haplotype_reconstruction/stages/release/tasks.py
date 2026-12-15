"""Declare the production founder-release action over checked typed products."""

from __future__ import annotations

from dataclasses import replace

from ...contracts.roles import require_schema
from ...core.errors import InputError
from ...store.protocol import read_items
from ..context import StageRun
from ..framework import RecordKey, ResourceRequest, Task, TaskKey, has_matching_record
from ..inputs.products import required_product, task_inputs

# Cap fresh release core lease (carrier_observed prange scales up to ~8 cores; withhold/release_founders are serial).
_RELEASE_MAX_CORES = 8


def run(root: str, contig: str, *, team: int = 1) -> str:
    """Pass checked typed inputs to assembly's release operation without transforming them."""
    from ..assembly import records as assembly_records
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records
    from ..refit import records as refit_records
    from . import records
    from .compute import ReleaseEvidence, ReleaseInputs, execute_release

    reader, store = task_inputs(root)
    file = store.contig(contig)
    expected = records.expected(store, reader.manifest, product="release", contig=contig)
    saved = read_items(file, expected.key, expected.identity, ("schema",))
    if saved is not None:
        require_schema(saved.payload, expected.schema)
        return expected.identity
    requests = getattr(expected, "upstream_requests", None)
    if requests is not None:
        # Reuse the 4 already-derived, receipt-checked upstream requests from expected()
        # (no second result_reader pass or manifest deep-copy), and batch evidence header/positions/
        # search_alleles_reversed into one read_items call before projecting observed once (A07-10).
        assembly = reader.require(requests["assembly"], contig)
        painting_request = replace(
            requests["painting"], assembly=(tuple(assembly.prepared), tuple(assembly.components))
        )
        painting = reader.require(painting_request, contig)
        refit_request = replace(requests["refit"], painting=painting)
        refit = reader.require(refit_request, contig)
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
        assembly = required_product(reader, assembly_records, "assembly", contig)
        painting_request = reader.request(painting_records, "painting", contig, panels=False, emissions=False)
        if painting_request is not None:
            painting_request = replace(
                painting_request, assembly=(tuple(assembly.prepared), tuple(assembly.components))
            )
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


def task(key: TaskKey, context: StageRun) -> Task:
    """Declare option-independent founder release with its existing dependencies."""
    from . import records

    existing = has_matching_record(
        context,
        key.scope,
        records.RELEASE,
        (records.RELEASE,),
        lambda store, manifest: records.expected(store, manifest, product="release", contig=key.scope),
    )
    return Task(
        key,
        run,
        (context.root, key.scope),
        depends_on=tuple(
            TaskKey(stage, "contig", key.scope) for stage in ("assembly", "painting", "refit", "evidence")
        ),
        outputs=(RecordKey(key.scope, records.RELEASE),),
        resources=ResourceRequest(1, 1 if existing else min(context.cores, _RELEASE_MAX_CORES)),
        thread_argument="team",
    )
