"""Publish each selection block and its memo under a deterministic round derivation.

Owns selection/block, memo, proposals and selected adapters (LS30). Memos are state:
initial/l1 memo records are published before their block, and missing memo state
cannot silently become a cold search. Completion verifies all promised records.
Must not fit, choose candidates or use physical container tokens as input identity.
Method: docs/methods/local_selection.md#records.14.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Any

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.panels import LocalPanel
from ...contracts.payload import from_payload, to_payload
from ...contracts.selection import (
    ContextProposal,
    PathRelease,
    RefitSummary,
    SearchOutcome,
    SelectionMemo,
    SelectionSummary,
)
from ...core.digest import json_digest
from ...core.errors import InvariantError
from ...science.assembly.parameters import AssemblyParameters
from ...science.discovery.parameters import DiscoveryParameters
from ...science.selection.parameters import SelectionParameters
from ...science.selection.rounds import BlockSelection
from ...science.selection.run import round_names
from ...store.container import CheckpointFile
from ...store.protocol import NumericalPolicy, is_complete, publish, read_items, resume
from ...store.store import CheckpointStore
from ..inputs.protocol import _record_token_key, cached_bound_payload_identity
from ..record_support import (
    DerivationCache,
    TieSource,
    contigs_stamp,
    included_contigs,
    manifest_policy_and_ties,
    require_header,
    stage_derivation,
    validated_contig,
)

__all__ = [
    "ROUNDS",
    "SelectionRecords",
    "round_identity",
    "encode_panel",
    "decode_panel",
    "encode_outcome",
    "decode_outcome",
    "encode_release",
    "decode_release",
    "encode_proposals",
    "decode_proposals",
    "context_assembly_prefix",
    "result_reader",
    "progress",
]

if TYPE_CHECKING:
    from ...science.selection.context_refit import RefitFinished


# Round names of the default SelectionParameters.context_levels (("initial", "l1", "l2") for the default two context
# rounds); runs with longer context_levels derive theirs through round_names(parameters.context_levels).
ROUNDS = round_names()
SCHEMA = 1


def context_assembly_prefix(round_name: str) -> str:
    """Return assembly's context scope; its role and level enter its own derivation."""
    return f"local_selection/{round_name}/assembly"


def round_identity(
    round_name: str,
    parameters: SelectionParameters,
    discovery_parameters: DiscoveryParameters,
    genetic_map: ChromosomeGeneticMap | str,
    upstream: dict[str, str],
    assembly_parameters: AssemblyParameters | Mapping[str, Any] | None = None,
    *,
    reverse: bool = False,
    tie_keep: tuple[str, ...] = (),
    numerical_policy: NumericalPolicy | None = None,
) -> str:
    """Bind model inputs and code, excluding timing, routing and physical record IDs.

    Upstream values must already be semantic derivation/payload identities. Context
    assembly parameters must be the CONTEXT projection, with refinement removed.
    Arrays/map shape failures and identity encoding errors propagate.
    """
    roots = [
        "haplotype_reconstruction.science.selection.rounds",
        "haplotype_reconstruction.science.selection.run",
        "haplotype_reconstruction.stages.selection.records",
        "haplotype_reconstruction.stages.selection.tasks",
    ]
    settings = dict(
        round=round_name,
        selection=parameters,
        discovery=discovery_parameters,
        genetic_map=(genetic_map if isinstance(genetic_map, str) else json_digest(genetic_map.identity())),
    )
    if round_name != "initial":
        assert assembly_parameters is not None
        # Match stages/assembly/records.py CONTEXT role exclusions: context assembly never reads
        # refinement or minimum_levels, and ignores read_classes when read_classes == 1.
        excluded = {"refinement", "minimum_levels"}
        read_classes = (
            getattr(assembly_parameters, "read_classes", 1)
            if is_dataclass(assembly_parameters)
            else assembly_parameters.get("read_classes", 1)
        )
        if read_classes == 1:
            excluded.add("read_classes")
        settings["assembly"] = (
            {
                item.name: getattr(assembly_parameters, item.name)
                for item in fields(assembly_parameters)
                if item.name not in excluded
            }
            if is_dataclass(assembly_parameters)
            else {key: value for key, value in assembly_parameters.items() if key not in excluded}
        )
        roots.extend(
            (
                "haplotype_reconstruction.science.selection.context_refit",
                "haplotype_reconstruction.stages.assembly.tasks",
                "haplotype_reconstruction.stages.assembly.records",
                "haplotype_reconstruction.science.assembly.hierarchy.batch",
            )
        )
    return stage_derivation(
        roots,
        settings,
        upstream,
        policy=numerical_policy,
        reverse=reverse,
        keep=tie_keep,
    ).identity


def encode_panel(panel: LocalPanel) -> dict:
    return to_payload(panel)


def decode_panel(payload: dict) -> LocalPanel:
    return from_payload(LocalPanel, payload)


def encode_outcome(outcome: SearchOutcome) -> dict:
    return to_payload(outcome)


def decode_outcome(payload: dict) -> SearchOutcome:
    return from_payload(SearchOutcome, payload)


def encode_release(release: PathRelease) -> dict:
    return to_payload(release)


def decode_release(payload: dict) -> PathRelease:
    return from_payload(PathRelease, payload)


def encode_proposals(proposals: Sequence[ContextProposal], summary: RefitSummary) -> dict:
    return dict(schema=SCHEMA, proposals=[to_payload(item) for item in proposals], summary=to_payload(summary))


def decode_proposals(payload: dict) -> tuple[ContextProposal, ...]:
    if payload["schema"] != SCHEMA:
        raise InvariantError(f"selection proposals schema {payload['schema']} != {SCHEMA}")
    return tuple(from_payload(ContextProposal, item) for item in payload["proposals"])


@dataclass(frozen=True)
class SelectionRecords:
    """One contig-round's explicit record capability and semantic derivation.

    file is a writable contig container. Identity checks happen before decoding;
    publications are append-only and idempotent under the store protocol.
    """

    file: CheckpointFile
    contig: str
    round_name: str
    identity: str
    final_round: str = ROUNDS[-1]

    def key(self, kind: str, index: int | None = None) -> str:
        unit = self.contig if index is None else f"{self.contig}:{index:06d}"
        return f"selection/{kind}/{unit}/{self.round_name}"

    def derivation(self, kind: str, index: int | None = None) -> str:
        return json_digest(dict(round=self.identity, record=kind, index=index, schema=SCHEMA))

    def load_refit(self, index: int, *, reader: Any = None) -> RefitFinished | None:
        """Restore one context component's exact worker reply under the round binding."""
        saved = resume(self.file, self.key("refit", index), self.derivation("refit", index), reader=reader)
        if saved is None:
            return None
        value = saved.payload
        if value["schema"] != SCHEMA:
            raise InvariantError("selection context refit schema differs")
        changes, fills, sites, founders = value["counts"]
        return (value["index"], [from_payload(ContextProposal, item) for item in value["proposals"]],
                changes, fills, sites, founders, value["report"])

    def save_refit(self, result: RefitFinished) -> None:
        """Publish only after the whole context refit component has finished.

        Drops the three unread per-proposal diagnostic arrays (posterior_alt, support, unknown_slots) before
        serialization so selection/refit/* does not persist duplicate dead bytes (A13-S1).
        """
        index, proposals, changes, fills, sites, founders, report = result
        trimmed = [
            replace(item, posterior_alt=None, support=None, unknown_slots=None)
            for item in proposals
        ]
        payload = dict(schema=SCHEMA, index=index, proposals=[to_payload(item) for item in trimmed],
                       counts=(changes, fills, sites, founders), report=report)
        publish(self.file, self.key("refit", index), self.derivation("refit", index), payload)

    def load_proposals(self) -> tuple[ContextProposal, ...] | None:
        saved = resume(self.file, self.key("proposals"), self.derivation("proposals"))
        return None if saved is None else decode_proposals(saved.payload)

    def save_proposals(self, proposals: Sequence[ContextProposal], summary: RefitSummary) -> None:
        publish(self.file, self.key("proposals"), self.derivation("proposals"), encode_proposals(proposals, summary))

    def save_block(self, selection: BlockSelection) -> None:
        index = selection.index
        if self.round_name != self.final_round:
            if selection.memo is None:
                raise InvariantError(f"selection {self.contig}/{self.round_name}/{index} has no required memo")
            publish(
                self.file,
                self.key("memo", index),
                self.derivation("memo", index),
                to_payload(selection.memo),
            )
        payload = dict(
            schema=SCHEMA,
            index=index,
            panel=encode_panel(selection.panel),
            outcome=encode_outcome(selection.outcome),
            release=encode_release(selection.release),
            summary=to_payload(selection.summary),
        )
        publish(self.file, self.key("block", index), self.derivation("block", index), payload)

    def load_memo(self, index: int, *, reader: Any = None) -> SelectionMemo:
        """Read one prior block's exact state at its consumer, without the other blocks' memos."""
        stored = resume(self.file, self.key("memo", index), self.derivation("memo", index), reader=reader)
        if stored is None:
            raise InvariantError(f"selection block {index} exists without its {self.round_name} memo")
        return from_payload(SelectionMemo, stored.payload)

    def load_block(self, index: int, *, memos: bool = True, reader: Any = None) -> BlockSelection | None:
        saved = resume(self.file, self.key("block", index), self.derivation("block", index), reader=reader)
        if saved is None:
            return None
        payload = saved.payload
        if payload["schema"] != SCHEMA:
            raise InvariantError(f"selection block schema {payload['schema']} != {SCHEMA}")
        memo = None
        if memos and self.round_name != self.final_round:
            memo = self.load_memo(index, reader=reader)
        return BlockSelection(
            index=index,
            panel=decode_panel(payload["panel"]),
            outcome=decode_outcome(payload["outcome"]),
            release=decode_release(payload["release"]),
            memo=memo,
            summary=from_payload(SelectionSummary, payload["summary"]),
        )

    def complete(self, indices: tuple[int, ...]) -> None:
        expected = {self.key("block", index): self.derivation("block", index) for index in indices}
        if self.round_name != self.final_round:
            expected.update({self.key("memo", index): self.derivation("memo", index) for index in indices})
        if self.round_name != "initial":
            expected[self.key("proposals")] = self.derivation("proposals")
        if expected and not is_complete(self.file, expected):
            raise InvariantError(f"selection {self.contig}/{self.round_name} has missing records")
        publish(
            self.file,
            self.key("selected"),
            self.derivation("selected"),
            dict(schema=SCHEMA, indices=indices, records=expected),
        )

    def selected(self, *, verify: bool = True) -> dict[str, Any] | None:
        """The round's completion payload once every record it promises is present with its identity; ``verify=False``
        skips that record-by-record check, for readers that check each record's identity as they read it."""
        selected = resume(self.file, self.key("selected"), self.derivation("selected"))
        if selected is None:
            return None
        payload = selected.payload
        if payload["schema"] != SCHEMA:
            raise InvariantError("selection completion schema mismatch")
        expected = {self.key("block", int(i)): self.derivation("block", int(i)) for i in payload["indices"]}
        if self.round_name != self.final_round:
            expected.update({self.key("memo", int(i)): self.derivation("memo", int(i)) for i in payload["indices"]})
        if self.round_name != "initial":
            expected[self.key("proposals")] = self.derivation("proposals")
        if payload["records"] != expected:
            raise InvariantError("selection completion promises a different derivation")
        if verify and payload["records"] and not is_complete(self.file, payload["records"]):
            raise InvariantError(f"selection {self.contig}/{self.round_name} completion has missing records")
        return payload

    def load_selections(self, *, memos: bool = True) -> tuple[BlockSelection, ...]:
        """The completed round's block selections (with their memos unless ``memos=False``), each checked against its
        record identity as it is read via one batched container snapshot/handle."""
        selected = self.selected(verify=False)
        if selected is None:
            raise InvariantError(f"selection {self.contig}/{self.round_name} is incomplete")
        values = []
        with self.file.batch() as reader:
            for index in selected["indices"]:
                value = self.load_block(int(index), memos=memos, reader=reader)
                if value is None:
                    raise InvariantError(f"selection {self.contig}/{self.round_name} completion has missing records")
                values.append(value)
        return tuple(values)

    def load_panels(self) -> tuple[LocalPanel, ...]:
        """Decode only panels from completed records: no fits, releases or memo arrays. A projection: each block record
        read is checked against its identity; the completion's other records are not (selected() checks them)."""
        selected = self.selected(verify=False)  # each panel read checks its record's identity
        if selected is None:
            raise InvariantError(f"selection {self.contig}/{self.round_name} is incomplete")
        result = []
        with self.file.batch() as reader:  # one index snapshot and handle for the round's block records
            for index in selected["indices"]:
                key, identity = self.key("block", index), self.derivation("block", index)
                saved = read_items(self.file, key, identity, ("panel",), reader=reader)
                if saved is None:
                    raise InvariantError(f"selection {self.contig}/{self.round_name} completion has missing records")
                result.append(decode_panel(saved.payload["panel"]))
        return tuple(result)


@dataclass(frozen=True)
class Reader:
    """A checked selected-record request whose decoder reads only its promised view."""

    scopes: tuple[SelectionRecords, ...]
    round_index: int
    product: str
    schema: int = SCHEMA
    context_scopes: tuple[Any, ...] = ()

    @property
    def key(self) -> str:
        return self.scopes[self.round_index].key("selected")

    @property
    def identity(self) -> str:
        return self.scopes[self.round_index].derivation("selected")

    def decode(self, payload: dict[str, Any]) -> Any:
        from ...contracts.roles import require_schema
        from ...contracts.selection import RefitSummary

        require_schema(payload, SCHEMA)
        scope = self.scopes[self.round_index]
        if self.product in ("selected", "selection", "stage_panels"):
            return scope.load_panels()
        if self.product == "refit_summary":
            return tuple(
                from_payload(RefitSummary, saved.payload["summary"])
                for item in self.scopes[1:]
                if (saved := read_items(item.file, item.key("proposals"), item.derivation("proposals"), ("summary",)))
                is not None
            )
        if self.product == "join_searches":
            from ..assembly.records import context_join_searches

            return tuple(row for context in self.context_scopes for row in context_join_searches(context))
        sources = []
        for item in self.scopes:
            selected = item.selected()
            if selected is None:
                continue
            summaries = []
            with item.file.batch() as reader:
                for index in selected["indices"]:
                    key, identity = item.key("block", index), item.derivation("block", index)
                    saved = read_items(item.file, key, identity, ("summary",), reader=reader)
                    assert saved is not None
                    summaries.append(from_payload(SelectionSummary, saved.payload["summary"]))
            # The record groups the ties report reads: a round's blocks, then its proposals (refit rounds).
            blocks = tuple(summary.tie_events for summary in summaries)
            sources.append(TieSource(f"local_selection/{item.round_name}/blocks", blocks))
            if item.round_name != "initial":
                saved = read_items(item.file, item.key("proposals"), item.derivation("proposals"), ("summary",))
                assert saved is not None
                summary = from_payload(RefitSummary, saved.payload["summary"])
                if summary.tie_events is not None:
                    sources.append(TieSource(f"local_selection/{item.round_name}/proposals", (summary.tie_events,)))
        from ..assembly.records import context_tie_sources

        for context in self.context_scopes:
            sources.extend(
                TieSource(item.record_group, item.counters, item.discovery, item.refinement_agreement, item.count_calls)
                for item in context_tie_sources(context)
            )
        return tuple(sources)


_EXPECTED_CACHE: DerivationCache[tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]] = DerivationCache(
    require_fixed=True, maxsize=2048
)


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    stage: str | None = None,
    upstream: Mapping[str, str] | None = None,
) -> Reader | None:
    """Derive selection identities from bound parameters and independently checked upstreams.

    graph/workflow may supply already verified evidence/discovery identities. Otherwise their
    stage readers verify them from the same manifest. No selection envelope supplies
    an expected identity. Finished panel views do not decode outcomes or memo fits.
    """
    from ...core.errors import InputError
    from ...science.assembly.parameters import AssemblyParameters
    from ...science.discovery.parameters import DiscoveryParameters
    from ...science.selection.parameters import SelectionParameters
    from ..assembly import records as assembly_records
    from ..assembly.records import COMPLETION, RecordCapability
    from ..discovery import records as discovery_records
    from ..evidence import records as evidence_records
    from ..relatedness.working_map import map_identity

    contig = validated_contig(manifest, contig, "selection")
    if product not in ("selected", "selection", "stage_panels", "tie_sources", "refit_summary", "join_searches"):
        raise InputError(f"unsupported selection reader product {product!r}")
    parameters = from_payload(SelectionParameters, manifest["parameters"]["local_selection"])
    rounds = round_names(parameters.context_levels)
    name = rounds[-1] if stage is None else stage.removeprefix("local_selection_")
    if name not in rounds:
        raise InputError(f"unsupported selection round {name!r}")
    file = store.contig(contig)
    final_round = rounds[-1]
    assembly_parameters = from_payload(AssemblyParameters, manifest["parameters"]["assembly"])
    need_read_memory = int(assembly_parameters.read_classes) > 1 and len(rounds) > 1

    def _compute(
        genetic_map: str | None = None, read_memory_id: str | None = None, *, resolve_rm: bool = False
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]:
        bound_upstream = upstream
        if bound_upstream is None:
            evidence = evidence_records.result_reader(store, manifest, product="evidence", contig=contig)
            discovery = discovery_records.result_reader(store, manifest, product="discovery", contig=contig)
            if evidence is None or discovery is None:
                raise InvariantError("selection requires published evidence and discovery")
            for request in (evidence, discovery):
                require_header(file, request.key, request.identity, schemas=request.schema, context="selection")
            bound_upstream = dict(evidence=evidence.identity, discovery=discovery.identity)
        discovery_parameters = from_payload(DiscoveryParameters, manifest["parameters"]["discovery"])
        policy, ties = manifest_policy_and_ties(manifest)
        wmap = map_identity(store, manifest, contig) if genetic_map is None else genetic_map
        identities, round_ids, scopes, context_entries = dict(bound_upstream), [], [], []
        payload_id = cached_bound_payload_identity(file)
        rm_id = read_memory_id
        if resolve_rm and need_read_memory and rm_id is None:
            from ..assembly.read_memory import source_identity as read_memory_source_identity

            rm_id = read_memory_source_identity(store, manifest)
        for index, round_name in enumerate(rounds):
            round_upstream = dict(identities)
            if round_name != "initial":
                ctx_upstream = dict(
                    panels=scopes[-1].derivation("selected"),
                    evidence=identities["evidence"],
                    payload=payload_id,
                    map=wmap,
                )
                if rm_id is not None:
                    ctx_upstream["read_memory"] = rm_id
                context_scope = assembly_records.expected(
                    store,
                    manifest,
                    contig=contig,
                    round_name=round_name,
                    upstream=ctx_upstream,
                    levels=parameters.context_levels[index - 1],
                    parameters=assembly_parameters,
                )
                context_entries.append((round_name, context_scope.prefix, context_scope.identity))
                round_upstream["context_assembly"] = context_scope.identity
            expected_id = round_identity(
                round_name,
                parameters,
                discovery_parameters,
                wmap,
                round_upstream,
                assembly_parameters if round_name != "initial" else None,
                reverse=ties.reverse,
                tie_keep=ties.keep,
                numerical_policy=policy,
            )
            round_ids.append(expected_id)
            scopes.append(SelectionRecords(file, contig, round_name, expected_id, final_round=final_round))
            identities = dict(identities, previous_round=expected_id)
        return tuple(round_ids), tuple(context_entries)

    def _build_reader(
        round_ids: tuple[str, ...], context_entries: tuple[tuple[str, str, str], ...]
    ) -> Reader:
        scopes = tuple(
            SelectionRecords(file, contig, rname, rid, final_round=final_round)
            for rname, rid in zip(rounds, round_ids, strict=True)
        )
        context_scopes: list[RecordCapability] = []
        if product in ("tie_sources", "join_searches"):
            for rname, prefix, cid in context_entries:
                if file.has(context_assembly_prefix(rname) + "/" + COMPLETION):
                    context_scopes.append(RecordCapability(file, prefix, cid))
        return Reader(scopes, rounds.index(name), product, context_scopes=tuple(context_scopes))

    if hasattr(store, "root") and hasattr(store, "run") and hasattr(store.run, "path"):
        from ...store import identity as source_identity_mod

        if source_identity_mod._SOURCES_FIXED:
            if upstream is None:
                ev_tok = _record_token_key(file, evidence_records.EVIDENCE)
                plan_tok = _record_token_key(file, discovery_records.PLAN)
                payload_tok = _record_token_key(file, "input/payload")
                if ev_tok is not None and plan_tok is not None and payload_tok is not None:
                    wmap = map_identity(store, manifest, contig)
                    rm_id = None
                    if need_read_memory:
                        from ..assembly.read_memory import source_identity as read_memory_source_identity

                        rm_id = read_memory_source_identity(store, manifest)
                    obs_stamp = (
                        contigs_stamp(store, included_contigs(manifest), contig_keys=("input/payload",))
                        if rm_id is None
                        else None
                    )
                    cached = _EXPECTED_CACHE.get_or_compute(
                        store,
                        manifest,
                        ("selection_expected", contig, rounds),
                        lambda: _compute(wmap, rm_id),
                        contig=contig,
                        extra=(wmap, rm_id, ev_tok, plan_tok, payload_tok, obs_stamp),
                    )
                    assert cached is not None
                    return _build_reader(cached[0], cached[1])
            else:
                payload_tok = _record_token_key(file, "input/payload")
                if payload_tok is not None:
                    wmap = map_identity(store, manifest, contig)
                    rm_id = None
                    if need_read_memory:
                        from ..assembly.read_memory import source_identity as read_memory_source_identity

                        rm_id = read_memory_source_identity(store, manifest)
                    upstream_key = tuple(sorted((str(k), str(v)) for k, v in upstream.items()))
                    cached = _EXPECTED_CACHE.get_or_compute(
                        store,
                        manifest,
                        ("selection_expected_up", contig, rounds),
                        lambda: _compute(wmap, rm_id),
                        contig=contig,
                        extra=(wmap, rm_id, payload_tok, upstream_key),
                    )
                    assert cached is not None
                    return _build_reader(cached[0], cached[1])

    computed = _compute(resolve_rm=True)
    return _build_reader(computed[0], computed[1])


def result_reader(store, manifest, *, product, contig=None, stage=None, upstream=None):
    """Expose a selected publication through the same expected round scopes."""
    if stage is None:
        levels = manifest.get("parameters", {}).get("local_selection", {}).get("context_levels")
        name = round_names(levels)[-1]
    else:
        name = stage.removeprefix("local_selection_")
    if contig is None or not store.contig(contig).has(f"selection/selected/{contig}/{name}"):
        return None
    return expected(store, manifest, product=product, contig=contig, stage=stage, upstream=upstream)


def _is_round_name(name: str) -> bool:
    """True for "initial" and context rounds "l<level>" (round_names)."""
    return name == "initial" or (name.startswith("l") and name[1:].isdigit())


def _round_order(name: str) -> tuple[int, int]:
    """Scientific order of round names: "initial" first, then context rounds by assembly level."""
    return (0, 0) if name == "initial" else (1, int(name[1:]))


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Index-only publication progress, without opening any scientific payload.

    These committed-key counts describe work present on disk. Compatibility with
    the requested settings is established separately by result_reader.
    """
    keys = tuple(sorted(file.keys("selection/")))
    rounds = {key.rsplit("/", 1)[1] for key in keys if key.startswith("selection/selected/")}
    return dict(
        published=keys,
        rounds=tuple(sorted((name for name in rounds if _is_round_name(name)), key=_round_order)),
        blocks=sum(key.startswith("selection/block/") for key in keys),
        memos=sum(key.startswith("selection/memo/") for key in keys),
    )
