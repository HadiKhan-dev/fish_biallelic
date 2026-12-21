"""Read partial or finished runs through schema- and derivation-checked stage adapters.

Owns the public Results object. Adapters recompute their expected derivation from
the bound manifest and recorded upstream products; the reader checks it with the
store protocol before invoking a decoder. There is no science or original-input
I/O here. Each stage owns its product decoder and expected derivation.
"""

from __future__ import annotations

import importlib
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..contracts.contigs import AnalysisContigs
from ..contracts.roles import require_schema
from ..core.digest import json_digest
from ..core.errors import InputError, InvariantError, SettingsError
from ..core.ties import TieCount, TieCounts
from ..stages.analysis.records import DEFINITION
from ..stages.analysis.records import location as analysis_location
from ..stages.catalog import STAGES
from ..stages.inputs.protocol import (
    ProductInputs,
    ProductReader,
    _location_cache_key,
    _record_token_key,
    analysis_contigs,
)
from ..store.container import CheckpointMismatch
from ..store.namespace import StoreLocation
from ..store.protocol import _check as _check_envelope
from ..store.protocol import read_items
from ..store.store import CheckpointStore
from .order import recorded_input_order
from .panels import FOUNDER_STAGES, StagePanel
from .paths import RunPaths, active_exclusions

if TYPE_CHECKING:
    from ..contracts.assembly import FounderRelease
    from ..contracts.evidence import EvidenceDecisions
    from ..contracts.painting import Painting
    from ..contracts.panels import ComponentPanels
    from ..contracts.pedigree import Pedigree
    from ..contracts.phase import PhasedSamples, PhaseSummary
    from ..contracts.recombination import Recombination
    from ..contracts.relatedness import RelatednessFamilies
    from ..contracts.release import ReleasedSites
    from ..stages.inputs.simulation_records import ContigTruth, SimulationManifest

__all__ = ["Results", "ProductReader"]


@dataclass(frozen=True)
class _OmitItemsReader:
    """Wrap a stage ProductReader to omit unneeded heavy stored items (e.g., painting genotype_laws)."""

    request: ProductReader[Any]
    omitted: tuple[str, ...]

    @property
    def key(self) -> str:
        return self.request.key

    @property
    def identity(self) -> str:
        return self.request.identity

    @property
    def schema(self) -> int:
        return self.request.schema

    @property
    def items(self) -> tuple[str, ...] | None:
        base = getattr(self.request, "items", None)
        if base is None:
            return None
        return tuple(name for name in base if name not in self.omitted)

    def decode(self, payload: dict[str, Any]) -> Any:
        return self.request.decode(payload)


def _without_genotype_laws(request: ProductReader[Any] | None) -> ProductReader[Any] | None:
    if request is None:
        return None
    items = getattr(request, "items", None)
    if items is None or "genotype_laws" not in items:
        return request
    return _OmitItemsReader(request, ("genotype_laws",))


@dataclass(frozen=True)
class PanelReader:
    """Project an owner's decoded product onto original panels without changing axes or calls."""

    request: ProductReader[Any]
    stage: str

    @property
    def key(self) -> str:
        return self.request.key

    @property
    def identity(self) -> str:
        return self.request.identity

    @property
    def schema(self) -> int:
        return self.request.schema

    @property
    def items(self) -> tuple[str, ...] | None:
        return getattr(self.request, "items", None)

    def decode(self, payload: dict[str, Any]) -> tuple[Any, ...]:
        product = self.request.decode(payload)
        if self.stage == "founder_refit":
            return tuple(product.panels)
        panels = tuple(component.panel for component in product.components)
        if any(panel is None for panel in panels):
            raise InvariantError("painting reader did not reconstruct its original founder panels")
        return panels


@dataclass(frozen=True)
class TieSource:
    """An explicit record group and its unchanged recorded tie diagnostics for reporting."""

    record_group: str
    counters: tuple[TieCounts, ...]
    discovery: tuple[object, ...] = ()
    refinement_agreement: tuple[bool | None, ...] = ()
    count_calls: tuple[object, ...] = ()


@dataclass(frozen=True)
class _DiscoverySearchTie:
    """Lightweight view of the scalar/omission fields of DiscoverySearchStatus used by tie reports."""

    stop_reason: str
    ambiguous: bool
    tied_alternatives: int
    score_margin: float
    search_incomplete: bool
    unresolved: bool
    omissions: tuple[Any, ...]


def _raw_tie_counts(payload: Any) -> TieCounts:
    if isinstance(payload, TieCounts):
        return payload
    entries = payload.get("entries", ()) if isinstance(payload, Mapping) else ()
    return TieCounts(
        tuple(
            TieCount(
                str(entry["kind"]),
                int(entry["decisions"]),
                int(entry["inside_tie"]),
                int(entry["wide"]),
                int(entry["boundary"]),
            )
            for entry in entries
        )
    )


_RESTORED_RESULTS_CACHE_MAX = 32
_RESTORED_RESULTS_CACHE: OrderedDict[tuple[Any, ...], Results] = OrderedDict()
_RESTORED_RESULTS_LOCK = threading.Lock()


def _restore_results(root: Path, location: Any, nthreads: Any) -> Results:
    """Reopen a pickled Results reader without transferring ``_manifest``, caching live readers per process."""
    cache_key: tuple[Any, ...] | None = None
    store: CheckpointStore | None = None
    token_key = None
    try:
        hash(nthreads)
        store = CheckpointStore(location, nthreads=nthreads)
        token_key = _record_token_key(store.run, "manifest/run")
        if token_key is not None:
            cache_key = (
                os.path.realpath(os.fspath(root)),
                _location_cache_key(store.location),
                nthreads,
                token_key,
            )
    except (OSError, TypeError):
        cache_key = None
    if cache_key is not None:
        with _RESTORED_RESULTS_LOCK:
            hit = _RESTORED_RESULTS_CACHE.get(cache_key)
            if hit is not None:
                _RESTORED_RESULTS_CACHE.move_to_end(cache_key)
                return hit
    exclude = None if isinstance(location, StoreLocation) else ()
    reader = Results(root, checkpoints=location, nthreads=nthreads, exclude_contigs=exclude)
    if cache_key is not None and store is not None and _record_token_key(store.run, "manifest/run") == token_key:
        with _RESTORED_RESULTS_LOCK:
            _RESTORED_RESULTS_CACHE[cache_key] = reader
            _RESTORED_RESULTS_CACHE.move_to_end(cache_key)
            if len(_RESTORED_RESULTS_CACHE) > _RESTORED_RESULTS_CACHE_MAX:
                _RESTORED_RESULTS_CACHE.popitem(last=False)
    return reader


def _simulation_manifest_key(run_file: Any, key: str) -> tuple[Any, ...] | None:
    """Return a lightweight invalidation token for ``simulation/manifest``, or None for unindexed fakes."""
    info_fn = getattr(run_file, "info", None)
    if not callable(info_fn):
        return None
    try:
        info = info_fn(key)
    except (OSError, AttributeError, TypeError):
        return None
    if info is None:
        return None
    info_identity = getattr(info, "identity", None)
    if not isinstance(info_identity, str) or not info_identity:
        return None
    path = getattr(run_file, "path", None)
    path_key: Any = None
    if path is not None:
        path_str = os.fspath(path)
        try:
            st = os.stat(path_str)
            path_key = (str(path_str), st.st_dev, st.st_ino)
        except OSError:
            path_key = str(path_str)
    return (
        path_key,
        info_identity,
        getattr(info, "offset", None),
        getattr(info, "stored_bytes", None),
    )


class Results(ProductInputs):
    """Lazy, read-only access to an initialized run, including unfinished contigs.

    Construction reads layout and the small manifest only. Product methods return
    None for absent products; unsupported schemas and changed derivations raise.
    The original input files are never opened.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        checkpoints: str | Path | None = None,
        nthreads: Any = 1,
        exclude_contigs: tuple[str, ...] | None = None,
    ) -> None:
        paths = RunPaths.from_directory(path)
        self.root = paths.output
        if isinstance(checkpoints, StoreLocation):
            if exclude_contigs:
                raise SettingsError("exclude_contigs cannot be supplied alongside an explicit StoreLocation")
            self.checkpoints = Path(checkpoints.root).expanduser().resolve()
            if not self.checkpoints.is_dir():
                raise SettingsError(f"{self.root}: run has not been initialized; use haplotypes init")
            location: Any = checkpoints
        else:
            self.checkpoints = paths.checkpoints if checkpoints is None else Path(checkpoints).expanduser().resolve()
            if not self.checkpoints.is_dir():
                raise SettingsError(f"{self.root}: run has not been initialized; use haplotypes init")
            location = self.checkpoints
            if exclude_contigs is None or bool(exclude_contigs):
                store = CheckpointStore(location, nthreads=nthreads)
                manifest = store.manifest("run")
                if manifest is not None:
                    if exclude_contigs is None:
                        active = active_exclusions(self.root)
                        exclude_contigs = () if active is None else active
                    selection = AnalysisContigs(tuple(manifest["contigs"]), tuple(exclude_contigs))
                    if selection.excluded:
                        definition = store.control(DEFINITION + selection.namespace)
                        if definition is None:
                            raise SettingsError("this included-contig set has not been run")
                        location = analysis_location(location, selection)
        self._nthreads = nthreads
        self._analysis_cache: tuple[Any, AnalysisContigs] | None = None
        self._input_sample_ids_cache: tuple[Any, tuple[str, ...] | None] | None = None
        self._simulation_manifest_cache: tuple[tuple[Any, ...], Any, Any] | None = None
        self._simulation_source_digest_cache: tuple[int, Any, str] | None = None
        super().__init__(location, nthreads=nthreads)

    def __reduce__(self) -> tuple[Any, ...]:
        if type(self) is not Results or not isinstance(getattr(self, "_store", None), CheckpointStore):
            return super().__reduce__()
        return (_restore_results, (self.root, self.checkpoint_location, getattr(self, "_nthreads", 1)))

    @property
    def analysis(self) -> AnalysisContigs:
        manifest = self._manifest
        cached = getattr(self, "_analysis_cache", None)
        if cached is not None and cached[0] is manifest:
            return cached[1]
        value = analysis_contigs(manifest)
        if getattr(manifest, "_is_frozen_manifest", False):
            self._analysis_cache = (manifest, value)
        return value

    @property
    def contigs(self) -> tuple[str, ...]:
        """The included axis of this reader's explicit final-analysis selection."""
        return self.analysis.included

    @property
    def checkpoint_location(self):
        """Explicit record scope for companion readers, independent of the active selection."""
        return self._store.location or self.checkpoints

    @property
    def input_sample_ids(self) -> tuple[str, ...] | None:
        """Original source columns, for rendering only; scientific records keep canonical order."""
        manifest = self._manifest
        cached = getattr(self, "_input_sample_ids_cache", None)
        if cached is not None and cached[0] is manifest:
            return cached[1]
        value = recorded_input_order(manifest)
        if getattr(manifest, "_is_frozen_manifest", False):
            self._input_sample_ids_cache = (manifest, value)
        return value

    def _has(self, contig: str | None, prefix: str) -> bool:
        file = self._file(contig)
        return bool(file.has(prefix) or file.keys(prefix + "/"))

    def _read(self, adapter: Any, product: str, contig: str | None = None, **options: Any) -> Any | None:
        request = self.request(adapter, product, contig, **options)
        return None if request is None else self.read(request, contig)

    def contamination(self) -> dict[str, Any] | None:
        """The run's per-library contamination decision (4.22 QC A: alpha, own error, robust z, flag, donor and the
        tier), None before it is published."""
        from ..stages.painting import contamination_records as records

        if not self._has(None, records.CONTAMINATION):
            return None
        return self._read(records, "contamination")

    def evidence_summary(self, contig: str) -> EvidenceDecisions | None:
        """Read the evidence adapter's typed quality and calibration summary without its large arrays."""
        if not self._has(contig, "evidence"):
            return None
        from ..stages.evidence import records

        return self._read(records, "summary", contig)

    def founders(self, contig: str) -> ComponentPanels | None:
        """Read final assembly founder panels before output release transformations."""
        if not self._has(contig, "assembly"):
            return None
        from ..stages.assembly import records

        return self._read(records, "founders", contig)

    def painting(self, contig: str, *, evidence: bool = False, genotype_laws: bool = False) -> Painting | None:
        """Read typed chromosome painting with its canonical sample and component axes: its published calls (the
        release at the shared release posterior, as the painting tables report them; Painting.published), or with
        ``evidence=True`` the evidence release at ``minimum_release_posterior`` that later stages read."""
        if not self._has(contig, "painting"):
            return None
        from ..stages.painting import records

        request = self.request(records, "painting", contig)
        if not genotype_laws:
            request = _without_genotype_laws(request)
        painting = None if request is None else self.read(request, contig)
        return painting if evidence or painting is None else painting.published()

    def painting_calibration(self) -> dict | None:
        """Read the run-level painting calibration (estimated outlier rate, the two evidence divisors and their
        per-contig and pooled objective tables) when recorded."""
        from ..stages.painting import calibration_records

        request = self.request(calibration_records, "calibration", None)
        return None if request is None else self.read(request, None)

    def pedigree(self) -> Pedigree | None:
        """Read the genome-wide pedigree calls, edges and report views when recorded."""
        if not self._has(None, "pedigree"):
            return None
        from ..stages.pedigree import records

        return self._read(records, "pedigree")

    def _pedigree_report_inputs(self, pedigree: str, contamination: str) -> tuple[Pedigree, dict[str, Any]]:
        """Decode both inputs with the identities provided by the two prerequisite tasks."""
        from ..stages.painting import contamination_records as qc
        from ..stages.pedigree import records

        product = self.require(records.Reader(pedigree))
        decision = self.require(qc.Reader(contamination, "contamination", qc.CONTAMINATION))
        return product, decision

    def phase(self, contig: str) -> PhasedSamples | None:
        """Read PhasedSamples on its recorded site and sample axes."""
        if not self._has(contig, "phase"):
            return None
        from ..stages.phase import records

        return self._read(records, "phase", contig)

    def recombination(self, contig: str) -> Recombination | None:
        """Read the contig's recombination product with its immutable derivation binding."""
        if not self._has(contig, "recombination"):
            return None
        from ..stages.recombination import records

        return self._read(records, "recombination", contig)

    def sites(self, contig: str) -> ReleasedSites | None:
        """Read the option-independent ReleasedSites product for output rendering."""
        if not self._has(contig, "sites"):
            return None
        from ..stages.sites import records as sites

        return self._read(sites, "sites", contig)

    def release(self, contig: str) -> FounderRelease | None:
        """Read assembly's FounderRelease segments and identity flags, including left-partner ownership."""
        if not self._has(contig, "release"):
            return None
        from ..stages.release import records

        return self._read(records, "release", contig)

    def release_identity_flags(self, contig: str) -> tuple[Any, ...] | None:
        """Read only the small identity_flags list from a checked release record without decoding segments."""
        if not self._has(contig, "release"):
            return None
        from ..contracts.assembly import FounderIdentityFlag
        from ..contracts.payload import from_payload
        from ..stages.release import records as release_records

        identity = self.product_identity("release", contig)
        if identity is None:
            return None
        saved = read_items(self._file(contig), "release", identity, ("schema", "identity_flags"))
        if saved is None:
            return None
        require_schema(saved.payload, release_records.SCHEMA)
        return tuple(from_payload(FounderIdentityFlag, flag) for flag in saved.payload.get("identity_flags", ()))

    def relatedness(self) -> RelatednessFamilies | None:
        """Read the relatedness families product when recorded."""
        if not self._has(None, "relatedness"):
            return None
        from ..stages.relatedness import families_records

        return self._read(families_records, "families")

    def stage_request(self, stage, contig=None, *, round_name="", **options):
        """Ask the data table's record owner for a header-only workflow request."""
        spec = STAGES[stage]
        adapter, product = spec.records, spec.product
        if stage == "selection" and round_name:
            options["stage"] = "local_selection_" + round_name
        elif stage == "assembly" and round_name:
            options["round_name"] = round_name.removeprefix("context.")
        elif stage == "painting":
            options.update(panels=False, emissions=False)
        elif stage == "refit":
            options["panels"] = False
        request = self.request(importlib.import_module("haplotype_reconstruction." + adapter), product, contig, **options)
        return _without_genotype_laws(request) if stage == "painting" else request

    def _panel_request(self, contig: str, stage: str, *, panels: bool = True) -> ProductReader[Any] | None:
        """Read a published evaluation panel label through its one owning stage."""
        if stage not in FOUNDER_STAGES:
            raise SettingsError(f"unknown founder stage {stage!r}; valid: {', '.join(FOUNDER_STAGES)}")
        name, spec = next((name, spec) for name, spec in STAGES.items() if stage in spec.panels)
        if not self._has(contig, spec.prefix):
            return None
        adapter = importlib.import_module("haplotype_reconstruction." + spec.records)
        if name in ("painting", "refit"):
            options = {"panels": panels, **({"emissions": False} if name == "painting" else {})}
            request = self.request(adapter, spec.product, contig, **options)
            if name == "painting":
                request = _without_genotype_laws(request)
            return None if request is None else PanelReader(request, stage)
        return self.request(adapter, "stage_panels", contig, stage=stage)

    def stage_panels(self, contig: str, stage: str) -> tuple[StagePanel, ...]:
        """Read original component/row axes before withholding, segmentation or export names."""
        request = self._panel_request(contig, stage)
        panels = None if request is None else self.read(request, contig)
        if panels is None:
            return ()
        return tuple(
            p
            if isinstance(p, StagePanel)
            else StagePanel(
                p.positions,
                p.calls if hasattr(p, "calls") else p.released,
                getattr(p, "atomic_offsets", None),
                getattr(p, "rows", None),
            )
            for p in panels
        )

    def stage_present(self, contig: str, stage: str) -> bool:
        """Check a stage through its publication reader, never through workflow markers."""
        if stage in FOUNDER_STAGES:
            # Header-only presence check: never decode upstream AssemblyProduct/Painting panels.
            request = self._panel_request(contig, stage, panels=False)
            if request is None:
                return False
            return self.receipt(request, contig) is not None
        name = next((name for name, spec in STAGES.items() if spec.status and stage in spec.evaluation), None)
        if name is not None:
            return self.receipt(self.stage_request(name, contig), contig) is not None
        raise SettingsError(f"unknown evaluation stage {stage!r}")

    def simulation_manifest(self) -> SimulationManifest | None:
        """Read template generation's seed/truth metadata and check it against init's source binding."""
        if not self.synthetic:
            return None
        from ..stages.inputs import simulation_records as simulation

        manifest = self._manifest
        frozen = bool(getattr(manifest, "_is_frozen_manifest", False))
        run_file = getattr(self._store, "run", None)
        cache_key = None if run_file is None or not frozen else _simulation_manifest_key(run_file, simulation.MANIFEST)
        if cache_key is not None:
            cached = getattr(self, "_simulation_manifest_cache", None)
            if cached is not None and cached[0] == cache_key and cached[2] is manifest:
                return cached[1]
        saved = simulation.load_manifest(self._store)
        if saved is None:
            return None
        source = manifest["source"]
        if (
            saved.identity != source["input_identity"]
            or saved.seed != manifest["realised_seeds"]["simulation"]
            or tuple(saved.contigs) != tuple(manifest["contigs"])
        ):
            raise CheckpointMismatch("simulation manifest differs from the initialized source; use a new output root")
        if cache_key is not None and _simulation_manifest_key(run_file, simulation.MANIFEST) == cache_key:
            from ..contracts.payload import _freeze_immutable

            updates: dict[str, Any] = {}
            frozen_identity = _freeze_immutable(saved.identity)
            if frozen_identity is not saved.identity:
                updates["identity"] = frozen_identity
            if hasattr(saved, "stocks"):
                frozen_stocks = _freeze_immutable(saved.stocks)
                if frozen_stocks is not saved.stocks:
                    updates["stocks"] = frozen_stocks
            if not updates:
                self._simulation_manifest_cache = (cache_key, saved, manifest)
            elif is_dataclass(saved) and not isinstance(saved, type):
                saved = replace(saved, **updates)
                self._simulation_manifest_cache = (cache_key, saved, manifest)
        return saved

    def _simulation_source_digest(self, saved: Any) -> str:
        cached = getattr(self, "_simulation_source_digest_cache", None)
        if cached is not None and cached[0] == id(saved) and cached[1] is saved:
            return cached[2]
        digest = json_digest(saved.identity)
        cached_manifest = getattr(self, "_simulation_manifest_cache", None)
        if cached_manifest is not None and cached_manifest[1] is saved:
            self._simulation_source_digest_cache = (id(saved), saved, digest)
        return digest

    def simulation_truth(self, contig: str) -> ContigTruth:
        """Decode only the requested truth contig under its initialized source identity."""
        file = self._file(contig)
        saved = self.simulation_manifest()
        if saved is None:
            raise InputError(f"{self.root}: no simulation manifest")
        from ..stages.inputs import simulation_records as simulation

        identity = json_digest(dict(source_digest=self._simulation_source_digest(saved), contig=contig))
        try:
            read_items(file, simulation.TRUTH, identity, ())
        except CheckpointMismatch as primary_error:
            legacy = json_digest(dict(source=saved.identity, contig=contig))
            try:
                read_items(file, simulation.TRUTH, legacy, ())
                return simulation.load_truth(file, legacy)
            except CheckpointMismatch:
                raise primary_error from None
        return simulation.load_truth(file, identity)

    def painting_report(self, contig: str) -> Any | None:
        """Expose recorded painting and ordered search summaries for painting reports formatting."""
        if not self._has(contig, "painting"):
            return None
        from ..stages.painting import records

        request = _without_genotype_laws(self.request(records, "painting_report", contig))
        return None if request is None else self.read(request, contig)

    def _discovery_tie_sources(self, contig: str, request: Any) -> tuple[Any, ...]:
        """Read discovery tie counters and scalar search diagnostics without decompressing haplotype arrays."""
        if not (hasattr(request, "identities") and hasattr(request, "blocks")):
            return self.read(request, contig) or ()
        from ..contracts.discovery import DiscoveryOmission
        from ..stages.discovery import records as discovery_records

        file = self._file(contig)
        plan = read_items(file, request.key, request.identity, ("schema", "blocks", "block_spans"))
        if plan is None:
            return ()
        if discovery_records.PlanAdapter().decode(plan.payload).blocks != request.blocks:
            raise InvariantError("discovery plan block count differs from expected")
        searches: list[_DiscoverySearchTie] = []
        counters: list[TieCounts] = []
        with file.batch() as reader:
            for index in range(request.blocks):
                bkey = discovery_records.block_key(index)
                ident = request.identities[bkey]
                info = reader.info(bkey)
                if info is None:
                    raise InvariantError("discovery block domain is incomplete")
                box: list[_DiscoverySearchTie] = []

                def _capture_block(record: Mapping[str, Any], _id=ident, _lbl=f"{file.label}:{bkey}", _out=box) -> None:
                    _check_envelope(record, _id, _lbl)
                    payload = record["payload"]
                    require_schema(payload, discovery_records.BlockAdapter.schema)
                    res = payload.get("result")
                    if res is not None:
                        s = res["search"]
                        omissions = tuple(
                            DiscoveryOmission(
                                str(item["kind"]),
                                str(item["cause"]),
                                int(item["count"]),
                                str(item["scope"]),
                                str(item["count_kind"]),
                            )
                            for item in s["omissions"]
                        )
                        _out.append(
                            _DiscoverySearchTie(
                                stop_reason=str(s["stop_reason"]),
                                ambiguous=bool(s["ambiguous"]),
                                tied_alternatives=int(s["tied_alternatives"]),
                                score_margin=float(s["score_margin"]),
                                search_incomplete=bool(s["search_incomplete"]),
                                unresolved=bool(s["unresolved"]),
                                omissions=omissions,
                            )
                        )

                reader._read(info, file.nthreads, items=(), path=("payload",), metadata_only=True, check=_capture_block)
                if box:
                    searches.append(box[0])
                dkey = discovery_records.diagnostic_key(index)
                dinfo = reader.info(dkey)
                if dinfo is not None:
                    dbox: list[TieCounts] = []

                    def _capture_diag(record: Mapping[str, Any], _id=ident, _lbl=f"{file.label}:{dkey}", _out=dbox) -> None:
                        _check_envelope(record, _id, _lbl)
                        payload = record["payload"]
                        require_schema(payload, 1)
                        _out.append(_raw_tie_counts(payload["tie_events"]))

                    reader._read(dinfo, file.nthreads, items=(), path=("payload",), metadata_only=True, check=_capture_diag)
                    counters.append(dbox[0])
        return (TieSource("discovery/blocks", tuple(counters), tuple(searches)),)

    def _selection_tie_sources(self, contig: str, request: Any) -> tuple[Any, ...]:
        """Read local-selection tie counters via metadata-only pass without decompressing panel arrays."""
        if not (hasattr(request, "scopes") and hasattr(request, "context_scopes")):
            return self.read(request, contig) or ()
        if self.receipt(request, contig) is None:
            return ()
        from ..stages.assembly import records as assembly_records
        from ..stages.selection import records as selection_records

        sources: list[TieSource] = []
        for item in request.scopes:
            selected = item.selected()
            if selected is None:
                continue
            block_ties: list[TieCounts] = []
            with item.file.batch() as reader:
                for index in selected["indices"]:
                    bkey = item.key("block", index)
                    bident = item.derivation("block", index)
                    info = reader.info(bkey)
                    if info is None:
                        raise InvariantError(f"selection block {index} is missing from {item.round_name}")
                    tbox: list[TieCounts] = []

                    def _capture_sel(record: Mapping[str, Any], _id=bident, _lbl=f"{item.file.label}:{bkey}", _out=tbox) -> None:
                        _check_envelope(record, _id, _lbl)
                        payload = record["payload"]
                        require_schema(payload, selection_records.SCHEMA)
                        _out.append(_raw_tie_counts(payload["summary"]["tie_events"]))

                    reader._read(info, item.file.nthreads, items=(), path=("payload",), metadata_only=True, check=_capture_sel)
                    block_ties.append(tbox[0])
            sources.append(TieSource(f"local_selection/{item.round_name}/blocks", tuple(block_ties)))
            if item.round_name != "initial":
                saved = read_items(item.file, item.key("proposals"), item.derivation("proposals"), ("summary",))
                if saved is None:
                    raise InvariantError(f"selection proposals summary is missing from {item.round_name}")
                events = saved.payload["summary"].get("tie_events")
                if events is not None:
                    sources.append(TieSource(f"local_selection/{item.round_name}/proposals", (_raw_tie_counts(events),)))
        for context in request.context_scopes:
            sources.extend(
                TieSource(
                    entry.record_group,
                    entry.counters,
                    entry.discovery,
                    entry.refinement_agreement,
                    entry.count_calls,
                )
                for entry in assembly_records.context_tie_sources(context)
            )
        return tuple(sources)

    def _painting_tie_sources(self, contig: str, request: Any) -> tuple[Any, ...]:
        """Read only label_continuity from painting checkpoints (skipping 200+ MB components and genotype_laws)."""
        from ..contracts.painting import LabelContinuity
        from ..contracts.payload import from_payload

        saved = read_items(self._file(contig), request.key, request.identity, ("schema", "label_continuity"))
        if saved is None:
            return ()
        require_schema(saved.payload, request.schema)
        counters = tuple(from_payload(LabelContinuity, item).tie_events for item in saved.payload["label_continuity"])
        return (TieSource("painting", counters),)

    def tie_sources(self, contig: str) -> tuple[Any, ...]:
        """Collect only explicitly declared stage tie views in the published report order."""
        sources: list[Any] = []
        ev_id: str | None = None
        if self._has(contig, "evidence"):
            from ..stages.evidence import records as evidence_records

            ev_req = self.request(evidence_records, "diagnostics", contig)
            if ev_req is not None:
                ev_id = ev_req.identity
                diagnostics = self.read(ev_req, contig)
                if diagnostics is not None:
                    sources.append(TieSource("evidence", (diagnostics.tie_events,)))
        disc_id: str | None = None
        if self._has(contig, "discovery"):
            from ..stages.discovery import records as discovery_records

            disc_req = self.request(discovery_records, "tie_sources", contig)
            if disc_req is not None:
                disc_id = disc_req.identity
                sources.extend(self._discovery_tie_sources(contig, disc_req))
        if self._has(contig, "selection"):
            from ..stages.selection import records as selection_records

            sel_upstream = {"evidence": ev_id, "discovery": disc_id} if (ev_id and disc_id) else None
            sel_req = self.request(selection_records, "tie_sources", contig, upstream=sel_upstream)
            if sel_req is not None:
                sources.extend(self._selection_tie_sources(contig, sel_req))
        if self._has(contig, "assembly"):
            from ..stages.assembly import records as assembly_records

            sources.extend(self._read(assembly_records, "tie_sources", contig) or ())
        if self._has(contig, "painting"):
            from ..stages.painting import records as painting_records

            paint_req = self.request(painting_records, "tie_sources", contig)
            if paint_req is not None:
                sources.extend(self._painting_tie_sources(contig, paint_req))
        return tuple(sources)

    def pedigree_ties(self) -> Any | None:
        """Return the pedigree's recorded tie summary without decoding full pedigree arrays when retained is None."""
        if not self._has(None, "pedigree"):
            return None
        from ..stages.pedigree import records

        request = self.request(records, "pedigree_ties")
        if request is None:
            return None
        saved = read_items(self._file(None), request.key, request.identity, ("schema", "retained"))
        if saved is None:
            return None
        require_schema(saved.payload, request.schema)
        if saved.payload.get("retained") is None:
            return TieCounts(())
        return self.read(request, None)

    def refit_summaries(self) -> tuple[Any, ...]:
        """Read available contig summaries in the bound contig order."""
        from ..stages.refit import records

        return tuple(
            row
            for c in self.contigs
            if self._has(c, "founder_refit")
            if (row := self._read(records, "summary", c)) is not None
        )

    def site_miss(self) -> dict[str, Any] | None:
        """The run's site allele-loss fit (record founder_refit/miss_fit: the site-class mixture and every contig's hard
        sites with their positions, rates and posteriors), None before it is published."""
        from ..stages.refit import records

        if not self._has(None, records.MISS_FIT):
            return None
        return self._read(records, "miss_fit")

    def phase_summaries(self, *, elapsed_seconds: Mapping[str, float] | None = None) -> tuple[PhaseSummary, ...]:
        """Read available phase summaries without inferring any absent report field."""
        from ..stages.phase import records

        return tuple(
            row
            for c in self.contigs
            if self._has(c, "phase")
            if (row := self._read(records, "phase_summary", c, elapsed_seconds=(elapsed_seconds or {}).get(c)))
            is not None
        )

    def record_bytes(self, contig: str, product: str) -> int:
        """Return checked decoded bytes for evaluation's worker estimate.

        The target read is header-only. Owner request construction is responsible
        for checking its upstream identity without materialising large products.
        """
        file = self._file(contig)
        request: ProductReader[Any] | None
        if product == "truth":
            from ..stages.inputs import simulation_records as simulation

            saved = self.simulation_manifest()
            if saved is None:
                raise InputError(f"{contig}: simulation truth is unavailable")
            key = simulation.TRUTH
            identity = json_digest(dict(source_digest=self._simulation_source_digest(saved), contig=contig))
            try:
                record = read_items(file, key, identity, ())
            except CheckpointMismatch:
                legacy = json_digest(dict(source=saved.identity, contig=contig))
                record = read_items(file, key, legacy, ())
            return 0 if record is None else record.info.decoded_bytes
        if product in FOUNDER_STAGES:
            name = next(name for name, spec in STAGES.items() if product in spec.panels)
            request = (
                self.stage_request(name, contig) if name in ("painting", "refit") else self._panel_request(contig, product)
            )
        else:
            name = next((name for name, spec in STAGES.items() if spec.status and product in spec.evaluation), None)
            if name is None:
                raise SettingsError(f"unknown evaluation product {product!r}")
            request = self.stage_request(name, contig)
        record = self.receipt(request, contig)
        return 0 if record is None else record.info.decoded_bytes

    def product_identity(self, product: str, contig: str | None = None) -> str | None:
        """Return an output dependency's manifest-derived identity after its shared receipt check."""
        if product == "contamination":
            from ..stages.painting import contamination_records as records

            if not self._has(None, records.CONTAMINATION):
                return None
            request = self.request(records, "contamination", None)
            return None if request is None or self.receipt(request, None) is None else request.identity
        if contig is None:
            raise SettingsError(f"{product}: a contig is required")
        if product not in ("sites", "release", "phase"):
            raise SettingsError(f"unsupported output dependency product {product!r}")
        spec = STAGES[product]
        if not self._has(contig, spec.prefix):
            return None
        request = self.stage_request(product, contig)
        return None if self.receipt(request, contig) is None else request.identity
