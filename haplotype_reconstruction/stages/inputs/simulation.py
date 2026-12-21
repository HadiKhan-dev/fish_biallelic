"""Bind simulation seeds at init, publish every contig, and expose observations.

OU30 orchestration owns files, resume and task declarations. Science lives in
simulation.source and receives explicit immutable inputs. Truth is published before
reads; reads mark a completed contig. A truth-only interruption keeps its existing
truth. Every contig read seed is drawn before any completed contig is skipped.

The mutable run manifest binds the realised seed before generation and changes to
complete only after all configured reads exist. Contig payloads use the checked,
immutable publication protocol. Identity includes resolved design, file contents,
realised seed and code closure, never the inference tie convention.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import csv
import hashlib
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.source import ContigReads
from ...core.concurrency import threaded_each
from ...core.digest import json_digest, jsonable
from ...core.errors import InputError, InvariantError, SettingsError
from ...core.positions import insertion_indices
from ...core.random import realise_seed
from ...engine.graph import Expansion, RecordKey, ResourceRequest, ResultRef, Task, TaskKey
from ...engine.scheduler import TaskSession
from ...engine.workers import (
    ResidentRef,
    SharedArrayRef,
    SharedValue,
    attach_shared_array,
    call_shared,
    close_shared_memory,
    release_output,
    release_resident,
    release_shared_value,
    resident_value,
    retain,
    share_output,
    share_value,
)
from ...simulation.design import PedigreeRow, SimulationConfig, parse_pedigree_table
from ...simulation.parameters import (
    READ_BLOCKS_PER_CORE,
    READS_BYTES_PER_CELL,
    READS_WORKER_BYTES,
    SOURCE_BYTES_PER_SITE,
)
from ...simulation.reads import ReadInputs, read_rows
from ...simulation.source import (
    ContigSimulation,
    FounderTemplate,
    contig_read_inputs,
    contig_result,
    prepare_contig,
    prepare_stocks,
    streamed_cross,
)
from ...simulation.stocks import StockRecord
from ...simulation.truth import (
    COMPLETE,
    IN_PROGRESS,
    MANIFEST,
    READS,
    SCHEMA,
    TRUTH,
    SimulationManifest,
    require_simulation_schema,
    truth_record,
)
from ...store.container import CheckpointMismatch
from ...store.identity import code_dependency_identity
from ...store.protocol import claim, is_complete, open_windows, publish, read_items
from ...store.store import CheckpointStore
from .genetic_map import load_genetic_maps
from .simulation_records import check_reads, load_manifest, load_reads, load_truth

__all__ = [
    "SimulationSource",
    "canonical_simulation_binding",
    "simulation_binding_for_resolve",
    "read_pedigree_table",
    "load_manifest",
    "load_truth",
    "load_reads",
    "reads_tasks",
]


def read_pedigree_table(path: str | Path) -> tuple[PedigreeRow, ...]:
    """Read and validate the explicit table; sex/generation remain truth descriptions."""
    path = Path(path)
    return parse_pedigree_table(path.read_text(), label=str(path))


def _read_template(config: SimulationConfig, contig: str) -> FounderTemplate:
    assert config.source is not None and config.source.file is not None
    with np.load(config.source.file / f"{contig}.npz", allow_pickle=False) as data:
        positions = data["positions"]
        values = {name: data[name] for name in ("alleles", "allele_probabilities") if name in data}
    metadata = config.source.file / "haplotypes.tsv"
    if not metadata.exists():
        if config.stocks:
            names = tuple(dict.fromkeys(stock.population for stock in config.stocks))
            populations = np.concatenate([
                np.full(2 * stock.founders, names.index(stock.population), np.int32) for stock in config.stocks
            ])
            return FounderTemplate(positions, unknown=config.source.unknown, population=populations,
                                   population_names=names, **values)
        return FounderTemplate(positions, unknown=config.source.unknown, **values)
    with metadata.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"haplotype", "individual", "population"}.issubset(reader.fieldnames or ()):
            raise InputError("haplotypes.tsv requires haplotype, individual and population columns")
        rows = list(reader)
    count = len(next(iter(values.values()))) if values else 0
    if len(rows) != count:
        raise InputError("haplotypes.tsv must have one row per source haplotype")
    if any(rows[h]["individual"] != rows[h + 1]["individual"] for h in range(0, len(rows) - 1, 2)):
        raise InputError("haplotypes.tsv consecutive haplotypes must name the same individual")
    names = tuple(dict.fromkeys(row["population"] for row in rows))
    populations = np.asarray([names.index(row["population"]) for row in rows], np.int32)
    return FounderTemplate(
        positions, unknown=config.source.unknown, population=populations, population_names=names, **values
    )


_CACHE_LIMIT = 512
# Shared filesystems can round timestamps down to seconds. Allow a second tick
# for observed clock skew before reusing a digest or template summary.
_RACY_STAT_NS = 2_000_000_000
_CACHE_LOCK = threading.Lock()
_FILE_SHA256_CACHE: OrderedDict[tuple[str, int, int, int, int, int], str] = OrderedDict()
_TEMPLATE_SUMMARY_CACHE: OrderedDict[tuple[Any, ...], tuple[int, tuple[int, ...], tuple[str, ...]]] = OrderedDict()


def _stat_key(path: Path) -> tuple[str, int, int, int, int, int] | None:
    resolved = Path(path).resolve()
    st = resolved.stat()
    now_ns = time.time_ns()
    if st.st_mtime_ns > now_ns or (now_ns - st.st_mtime_ns) < _RACY_STAT_NS:
        return None
    return (str(resolved), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _cache_get(cache: OrderedDict, key: Any) -> Any:
    with _CACHE_LOCK:
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
        return hit


def _cache_put(cache: OrderedDict, key: Any, value: Any) -> None:
    with _CACHE_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > _CACHE_LIMIT:
            cache.popitem(last=False)


def _template_summary(config: SimulationConfig, contig: str) -> tuple[int, tuple[int, ...], tuple[str, ...]]:
    """Validated lightweight metadata ``(n_sites, population_indices, population_names)`` for a file template.

    Cached by ``(npz stat, optional haplotypes.tsv stat, unknown, stock layout)`` so repeated preflight and
    sizing passes avoid reloading and decompressing every contig's ``.npz`` while never retaining allele arrays.
    """
    assert config.source is not None and config.source.file is not None
    npz_path = config.source.file / f"{contig}.npz"
    meta_path = config.source.file / "haplotypes.tsv"
    meta_exists = meta_path.exists()
    npz_key = _stat_key(npz_path)
    meta_key = _stat_key(meta_path) if meta_exists else None
    cacheable = npz_key is not None and (not meta_exists or meta_key is not None)
    stocks_key = tuple((s.population, s.founders) for s in config.stocks) if not meta_exists else ()
    cache_key = (npz_key, meta_key, config.source.unknown, stocks_key) if cacheable else None
    if cache_key is not None:
        cached = _cache_get(_TEMPLATE_SUMMARY_CACHE, cache_key)
        if cached is not None:
            return cached
    template = _read_template(config, contig)
    assert template.population is not None
    summary = (
        int(len(template.positions)),
        tuple(int(i) for i in template.population),
        tuple(template.population_names),
    )
    del template
    if cache_key is not None:
        _cache_put(_TEMPLATE_SUMMARY_CACHE, cache_key, summary)
    return summary


def _preflight(
    config: SimulationConfig,
) -> tuple[tuple[PedigreeRow, ...] | None, tuple[ChromosomeGeneticMap, ...], int, tuple[str, ...]]:
    """Read every structural input before seed realisation or any science draw.

    Panels are checked one at a time and released. They are loaded again only when
    their contig is generated, bounding resident source arrays by one contig.
    """
    assert config.source is not None
    rows = None if config.design.pedigree is None else read_pedigree_table(config.design.pedigree)
    if rows is not None:
        config.founder_stocks(rows)
    maps = load_genetic_maps(config.generating_map, config.generating_rate_cm_per_mb)
    if config.source.kind == "file":
        count = None
        populations = None
        for contig in config.contigs:
            _n_sites, pop_indices, pop_names = _template_summary(config, contig)
            if count is not None and count != len(pop_indices):
                raise InputError("simulation contigs have different founder counts")
            if populations is not None and populations != pop_names:
                raise InputError("file source population names must agree across contigs")
            count, populations = len(pop_indices), pop_names
            if config.stocks and count != 2 * sum(s.founders for s in config.stocks):
                raise InputError("file source rows must match the stock generation-zero founder layout")
            first = 0
            for stock in config.stocks:
                stop = first + 2 * stock.founders
                labels = {pop_names[i] for i in pop_indices[first:stop]}
                if labels != {stock.population}:
                    raise InputError(f"stock {stock.name}: file source rows disagree with its population")
                first = stop
        assert count is not None and populations is not None
        if not config.stocks and rows is not None and sum(not r.parent1 for r in rows) != count // 2:
            raise InputError("the pedigree founder count differs from the file source")
        if not config.stocks and rows is None and count < 4:
            raise InputError("the cross requires at least two founder individuals")
    else:
        count = 2 * sum(s.founders for s in config.stocks)
        populations = tuple(p.name for p in config.source.populations)
    return rows, tuple(maps.for_contig(c) for c in config.contigs), count // 2, populations


def _check_completed_contig(task: tuple[CheckpointStore, str, str]) -> None:
    """Module-scope callback for independent completion-envelope reads."""
    store, contig, identity = task
    check_reads(store.contig(contig), identity)


def _file_sha256(path: Path) -> str:
    """Stream a file's SHA-256 hex digest without materialising the whole file in RAM (stat-cached)."""
    key = _stat_key(path)
    if key is not None:
        cached = _cache_get(_FILE_SHA256_CACHE, key)
        if cached is not None:
            return cached
    with Path(path).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if key is not None:
        _cache_put(_FILE_SHA256_CACHE, key, digest)
    return digest


def _generate_contig(
    root: str,
    config: SimulationConfig,
    seed: int,
    index: int,
    maps: ChromosomeGeneticMap | Sequence[ChromosomeGeneticMap],
    rows: tuple[PedigreeRow, ...] | None,
    records: tuple[StockRecord, ...],
    order: tuple[str, ...],
    identity: str,
) -> ContigSimulation | None:
    """One independent source/stock/site/cross task, before read-buffer allocation.

    No resident affinity is needed here. The engine transports the immutable panel
    to the dependent read task, whose lane owns the larger read/truth buffers.
    """
    assert config.source is not None
    contig = config.contigs[index]
    if is_complete(CheckpointStore(root).contig(contig), {READS: identity}):
        return None
    template = _read_template(config, contig) if config.source.kind == "file" else None
    contig_maps: Any = {index: maps} if isinstance(maps, ChromosomeGeneticMap) else maps
    return prepare_contig(config, seed, index, contig_maps, rows, records, order, template)


def _generated_reads(
    root: str, task: ContigSimulation | None, contig: str, identity: str, cores: int
) -> str | Expansion:
    """Continue a prepared contig on an engine lane, or reuse a completed publication."""
    if task is None:
        check_reads(CheckpointStore(root).contig(contig), identity)
        return contig
    return _contig_reads(root, task, identity, cores)


def _generation_bytes(config: SimulationConfig, contig: str, samples: int, sources: int) -> int:
    """Report a contig's panel, read/truth arrays and fixed traversal allowance.

    The per-Mb mode uses its expected site count, not a scientific cap. The engine
    governs admission from measured process-tree pressure; estimates never reserve
    memory or limit the site draw. File positions are read without loading alleles.
    """
    assert config.source is not None
    if config.source.kind == "file":
        assert config.source.file is not None
        sites = _template_summary(config, contig)[0]
    else:
        assert config.sites is not None
        mode = config.sites.mode(config.contig_length(contig))
        if mode.count is not None:
            sites = mode.count
        elif mode.positions is not None:
            sites = len(mode.positions)
        else:
            sites = int(np.ceil(mode.per_mb * config.contig_length(contig) / 1e6))
    return READS_WORKER_BYTES + sites * (READS_BYTES_PER_CELL * samples + SOURCE_BYTES_PER_SITE * (sources + 1))


def _contig_reads(root: str, task: ContigSimulation, identity: str, cores: int) -> str | Expansion:
    """Simulate one contig's reads as sample blocks under engine CPU leases, then publish TRUTH and READS.

    The haplotypes and shared factors are shared read-only once; each block writes its samples'
    counts into one shared int32 [N, L, 2] array owned by this contig's affinity (engine.workers.share_output).
    The gather publishes directly from that array with its leased CPUs compressing the records, avoiding
    coordinator copies of the counts. It then releases the array; failure releases it with the other affinity values.
    """
    file = CheckpointStore(root, nthreads=1).contig(task.contig)
    if is_complete(file, {READS: identity}):
        return task.contig
    inputs = contig_read_inputs(task)
    samples, sites = inputs.hap0.shape
    if not sites:
        # A positive per-Mb target can realise no clocks below its threshold.
        # There are no cells to sample; preserve the empty observation/truth axes.
        with claim(file, READS, identity) as needed:
            if needed:
                reads, truth = contig_result(task, inputs, np.zeros((samples, 0, 2), np.int32))
                if not file.has(TRUTH):
                    publish(file, TRUTH, identity, truth_record(truth))
                else:
                    is_complete(file, {TRUTH: identity})
                publish(
                    file,
                    READS,
                    identity,
                    dict(schema=SCHEMA, sample_ids=reads.sample_ids, positions=reads.positions, counts=reads.counts),
                )
        return task.contig
    blocks = max(1, min(samples, READ_BLOCKS_PER_CORE * int(cores)))
    edges = [round(samples * b / blocks) for b in range(blocks + 1)]
    shared: SharedValue | None = None
    counts: np.ndarray | None = None
    missed_ref: SharedArrayRef | None = None
    missed: np.ndarray | None = None
    retained: ResidentRef | None = None
    try:
        shared = share_value(inputs, "simulation-reads")
        counts_ref, counts = share_output((samples, sites, 2), np.int32, "simulation-read-counts")
        if task.artefacts.enabled:
            missed_ref, missed = share_output((samples, sites), np.bool_, "simulation-artefact-missed")
        width = len(str(blocks - 1))
        subtasks = tuple(
            Task(
                TaskKey("simulation", f"reads.{b:0{width}d}", scope=task.contig),
                _read_block,
                args=(
                    shared,
                    counts_ref,
                    edges[b],
                    edges[b + 1],
                    None
                    if missed_ref is None
                    else (
                        missed_ref,
                        task.generating_seed,
                        task.contig,
                        task.sample_ids[edges[b] : edges[b + 1]],
                        task.artefacts,
                        task.read_model.heterozygote_alt_probability,
                    ),
                ),
                resources=ResourceRequest(working_set_bytes=READS_BYTES_PER_CELL * (edges[b + 1] - edges[b]) * sites),
            )
            for b in range(blocks)
            if edges[b + 1] > edges[b]
        )
        retained = retain((task, inputs, shared, counts, missed), "simulation-reads")
        gather = Task(
            TaskKey("simulation", "reads.gather", scope=task.contig),
            _publish_contig,
            args=(root, retained, identity),
            depends_on=tuple(t.key for t in subtasks),
            affinity=task.contig,
            resources=ResourceRequest(1, max(1, int(cores)), READS_BYTES_PER_CELL * samples * sites),
            thread_argument="threads",
        )
        return Expansion(subtasks, gather)
    except BaseException:
        if retained is not None:
            release_resident(retained)
        counts = None
        missed = None
        if shared is not None:
            release_shared_value(shared)
        release_output("simulation-read-counts", missing_ok=True)
        release_output("simulation-artefact-missed", missing_ok=True)
        raise


def _rows_into(
    inputs: ReadInputs,
    counts_ref: SharedArrayRef,
    first: int,
    stop: int,
    artefact_spec: tuple[Any, ...] | None = None,
) -> int:
    handle, counts = attach_shared_array(counts_ref)
    missed_handle = None
    missed = None
    try:
        read_rows(inputs, first, stop, out=counts[first:stop])
        if artefact_spec is not None:
            # A34-P04: apply_artefacts is strictly sample-partition invariant (artefacts.py), so applying it
            # per sample block inside worker tasks parallelises call-set artefacts linearly across cores and
            # eliminates the serial full-contig counts.copy() in _publish_contig.
            from ...simulation.artefacts import apply_artefacts

            missed_ref, seed, contig, sample_ids, model, het_alt_prob = artefact_spec
            missed_handle, missed = attach_shared_array(missed_ref)
            if inputs.structure is not None:
                p0 = inputs.structure.present[first:stop, 0, :]
                p1 = inputs.structure.present[first:stop, 1, :]
                ploidy = (p0.astype(np.int8) + p1.astype(np.int8)).astype(np.int8, copy=False)
                dosage = (
                    np.where(p0, inputs.hap0[first:stop], np.int8(0))
                    + np.where(p1, inputs.hap1[first:stop], np.int8(0))
                ).astype(np.int8, copy=False)
            else:
                ploidy = None
                dosage = (inputs.hap0[first:stop] + inputs.hap1[first:stop]).astype(np.int8, copy=False)
            transformed = apply_artefacts(
                dosage,
                counts[first:stop],
                inputs.positions,
                seed,
                contig,
                sample_ids,
                model,
                heterozygote_alt_probability=het_alt_prob,
                library_factor=None if inputs.error_factor is None else inputs.error_factor[first:stop],
                ploidy=ploidy,
                balance_applied=bool(inputs.balance_dispersion),
            )
            counts[first:stop] = transformed.counts
            assert transformed.missed is not None
            missed[first:stop] = transformed.missed
    finally:
        del counts
        if missed is not None:
            del missed
        handles = (handle,) if missed_handle is None else (handle, missed_handle)
        close_shared_memory(handles)
    return stop - first


def _read_block(
    shared: SharedValue,
    counts_ref: SharedArrayRef,
    first: int,
    stop: int,
    artefact_spec: tuple[Any, ...] | None = None,
) -> int:
    """Engine subtask: the counts (and call-set artefacts, when enabled) of one block of samples on the shared
    inputs, written into rows first..stop-1 of the contig's shared segments (each block owns its rows); returns
    its sample count."""
    return call_shared(shared, _rows_into, counts_ref, first, stop, artefact_spec)


def _publish_contig(root: str, reference: ResidentRef, identity: str, threads: int = 1) -> str:
    """Gather: publish TRUTH then READS (the blocks' shared counts, in sample order) under the READS claim."""
    task, inputs, shared, counts, missed = resident_value(reference)
    try:
        release_shared_value(shared)
        file = CheckpointStore(root, nthreads=max(1, int(threads))).contig(task.contig)
        with claim(file, READS, identity) as needed:
            if not needed:
                return task.contig
            if task.artefacts.enabled and missed is not None:
                from dataclasses import replace as _replace

                from ...simulation.artefacts import ArtefactModel, draw_site_artefacts

                reads, truth = contig_result(_replace(task, artefacts=ArtefactModel(enabled=False)), inputs, counts)
                systematic_site = draw_site_artefacts(
                    task.positions, task.generating_seed, task.contig, task.artefacts
                ).systematic_site
                truth = _replace(truth, missed=missed, systematic_site=systematic_site)
            else:
                reads, truth = contig_result(task, inputs, counts)
            if not file.has(TRUTH):
                publish(file, TRUTH, identity, truth_record(truth))
            else:
                is_complete(file, {TRUTH: identity})
            publish(
                file,
                READS,
                identity,
                dict(schema=SCHEMA, sample_ids=reads.sample_ids, positions=reads.positions, counts=reads.counts),
            )
            del reads, truth
    finally:
        del counts
        if missed is not None:
            del missed
        release_resident(reference)
        release_output("simulation-read-counts", missing_ok=True)
        release_output("simulation-artefact-missed", missing_ok=True)
    return task.contig


def reads_tasks(
    root: str, contigs: Sequence[ContigSimulation], identities: dict[str, str], *, cores: int = 1
) -> tuple[Task, ...]:
    """Declare whole-contig tasks largest first, each expanding into blocks of samples on ``cores`` CPUs;
    estimates report memory, never gate science."""
    order = sorted(range(len(contigs)), key=lambda i: (-len(contigs[i].sample_ids) * len(contigs[i].positions), i))
    return tuple(
        Task(
            TaskKey("simulation", "reads", scope=contigs[i].contig),
            _contig_reads,
            args=(root, contigs[i], identities[contigs[i].contig], cores),
            outputs=(RecordKey(contigs[i].contig, TRUTH), RecordKey(contigs[i].contig, READS)),
            resources=ResourceRequest(working_set_bytes=READS_WORKER_BYTES),
            affinity=contigs[i].contig,
        )
        for i in order
    )


def canonical_simulation_binding(
    sim: SimulationConfig, *, frozen_upstream: Mapping[str, str] | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Strip filesystem paths and seed from a simulation config and bind referenced file contents by SHA-256.

    When ``frozen_upstream`` is supplied (read-only checks of an already-initialized run), missing external
    input files fall back to the digests frozen in the run manifest while existing files are hashed live.
    """
    config = jsonable(sim)
    config.pop("seed", None)
    if not sim.reads.allele_misread:
        config["reads"].pop("allele_misread", None)
    config.pop("generating_map", None)
    config["design"].pop("pedigree", None)
    config["source"].pop("file", None)
    if (
        frozen_upstream is not None
        and sim.generating_map is not None
        and not Path(sim.generating_map).is_file()
        and "generating_map" in frozen_upstream
    ):
        upstream: dict[str, str] = dict(generating_map=frozen_upstream["generating_map"])
    else:
        maps = load_genetic_maps(sim.generating_map, sim.generating_rate_cm_per_mb)
        upstream = dict(generating_map=json_digest(maps.identity()))
    assert sim.source is not None
    if sim.source.kind == "file":
        templates = sim.source.file
        assert templates is not None
        paths = [templates / f"{c}.npz" for c in sim.contigs]
        if frozen_upstream is not None and not all(p.is_file() for p in paths) and "templates" in frozen_upstream:
            upstream["templates"] = frozen_upstream["templates"]
            if "source_metadata" in frozen_upstream:
                upstream["source_metadata"] = frozen_upstream["source_metadata"]
        else:
            digests = dict(zip(sim.contigs, threaded_each(_file_sha256, paths), strict=True))
            upstream["templates"] = json_digest(digests)
            metadata = templates / "haplotypes.tsv"
            if metadata.exists():
                upstream["source_metadata"] = _file_sha256(metadata)
    if sim.sites is not None and sim.sites.positions is not None:
        config["sites"].pop("positions", None)
        if frozen_upstream is not None and not Path(sim.sites.positions).is_file() and "positions" in frozen_upstream:
            upstream["positions"] = frozen_upstream["positions"]
        else:
            upstream["positions"] = _file_sha256(sim.sites.positions)
    if sim.design.pedigree is not None:
        config.pop("cohorts", None)
        if frozen_upstream is not None and not Path(sim.design.pedigree).is_file() and "pedigree" in frozen_upstream:
            upstream["pedigree"] = frozen_upstream["pedigree"]
        else:
            upstream["pedigree"] = _file_sha256(sim.design.pedigree)
    return config, upstream


class SimulationSource:
    """A materialised simulation observation source with truth inaccessible to inference."""

    kind = "simulation"

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self._contig_set = frozenset(config.contigs)
        self._preflight = _preflight(config)
        self._store: CheckpointStore | None = None
        self._manifest: SimulationManifest | None = None
        self._seed: int | None = config.seed
        self._identity: dict[str, Any] | None = None
        self._identity_suffix: str | None = None
        self._payload_identities: dict[str, str] = {}

    def _clear_identity_cache(self) -> None:
        self._identity = None
        self._identity_suffix = None
        self._payload_identities = {}

    def contigs(self) -> tuple[str, ...]:
        """Return the configured axis, whose order determines the random streams."""
        return self.config.contigs

    def identity(self) -> dict[str, Any]:
        """Return content identity with the seed realised once by materialise/init."""
        if self._seed is None:
            raise SettingsError("init must bind the simulation seed before requesting its identity")
        if self._identity is not None:
            return self._identity
        config, upstream = canonical_simulation_binding(self.config)
        code = code_dependency_identity(
            ("haplotype_reconstruction.stages.inputs.simulation", "haplotype_reconstruction.simulation.source")
        )
        self._identity = dict(
            stage=self.kind, schema=SCHEMA, config=config, upstream=upstream, seed=self._seed, code=code.digest
        )
        return self._identity

    def payload_identity(self, contig: str) -> str:
        """Bind a contig's observation payload to design, realised seed and closure."""
        if contig not in self._contig_set:
            raise InputError(f"contig not in the simulation: {contig}")
        cached = self._payload_identities.get(contig)
        if cached is not None:
            return cached
        source_digest = self._identity_suffix
        if source_digest is None:
            source_digest = json_digest(self.identity())
            self._identity_suffix = source_digest
        # Hash the fixed-size source digest per contig so total SHA-256 work across C contigs is O(C).
        digest = json_digest(dict(source_digest=source_digest, contig=contig))
        self._payload_identities[contig] = digest
        return digest

    def is_materialised(self, store: CheckpointStore) -> bool:
        """Return whether every configured contig has a completed simulation matching this configuration."""
        manifest = load_manifest(store)
        if manifest is None or manifest.state != COMPLETE:
            return False
        if self.config.seed is not None and self.config.seed != manifest.seed:
            return False
        saved = (self._seed, self._identity, self._identity_suffix, self._payload_identities)
        try:
            if self._seed != manifest.seed:
                self._seed = manifest.seed
                self._clear_identity_cache()
            if manifest.identity != self.identity():
                return False
            return all(is_complete(store.contig(c), {READS: self.payload_identity(c)}) for c in self.contigs())
        except CheckpointMismatch:
            return False
        finally:
            self._seed, self._identity, self._identity_suffix, self._payload_identities = saved

    def sample_ids(self) -> tuple[str, ...]:
        """Return the observed pedigree order; explicit tables permit this before init."""
        if self._manifest is not None and self._manifest.state == COMPLETE:
            return self._manifest.sample_ids
        if self.config.design.pedigree is not None:
            return tuple(row.sample for row in read_pedigree_table(self.config.design.pedigree) if row.observed)
        raise SettingsError("the simulation is not materialised yet")

    def reads(self, contig: str, budget: Any = None) -> ContigReads:
        """Return only stored REF/ALT counts int32[N,L,2], never simulated truth."""
        if self._store is None:
            raise SettingsError("materialise the simulation before reading it")
        payload = load_reads(self._store.contig(contig), self.payload_identity(contig))
        return ContigReads(contig, tuple(payload["sample_ids"]), payload["positions"], payload["counts"])

    def site_alleles(self, contig: str, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
        """Return A/C coding after validating stored source positions, without loading counts."""
        if self._store is None:
            raise SettingsError("materialise the simulation before reading it")
        record = read_items(self._store.contig(contig), READS, self.payload_identity(contig), ("schema", "positions"))
        if record is None:
            raise InputError(f"{contig}: no simulated reads")
        require_simulation_schema(record.payload)
        available = record.payload["positions"]
        if np.array_equal(available, positions):
            return np.full(len(positions), "A"), np.full(len(positions), "C"), None
        columns = insertion_indices(available, positions)
        if np.any(columns >= len(available)) or not np.array_equal(available[columns], positions):
            raise InputError(f"{contig}: requested export positions are not simulated sites")
        return np.full(len(positions), "A"), np.full(len(positions), "C"), None

    def allele_totals(self, contig: str, positions: np.ndarray, samples: Sequence[str]) -> tuple[np.ndarray, ...]:
        """Sum stored read counts by requested names/sites with int64 accumulators (slicing sites before copying)."""
        if self._store is None:
            raise SettingsError("materialise the simulation before reading it")
        ident = self.payload_identity(contig)
        file = self._store.contig(contig)
        record = read_items(file, READS, ident, ("schema", "sample_ids", "positions"))
        if record is None:
            raise InputError(f"{contig}: no simulated reads")
        require_simulation_schema(record.payload)
        available = np.asarray(record.payload["positions"], dtype=np.int64)
        positions = np.asarray(positions, dtype=np.int64)
        sites = insertion_indices(available, positions)
        if np.any(sites >= len(available)) or not np.array_equal(available[sites], positions):
            raise InvariantError(f"{contig}: requested export positions are not simulated sites")
        by_name = {name: i for i, name in enumerate(tuple(record.payload["sample_ids"]))}
        missing = [name for name in samples if name not in by_name]
        if missing:
            raise InputError(f"{contig}: export samples are absent from the simulated reads: {', '.join(missing)}")
        rows = np.asarray([by_name[name] for name in samples], dtype=np.int64)
        if not len(sites) or not len(rows):
            zeros = np.zeros(len(sites), dtype=np.int64)
            return zeros, zeros.copy(), np.ones(len(sites), dtype=np.int8)
        strictly_inc = len(sites) <= 1 or bool(np.all(sites[1:] > sites[:-1]))
        if strictly_inc:
            unique_sites, inverse = sites, None
        else:
            unique_sites, inverse = np.unique(sites, return_inverse=True)
        totals = np.zeros((len(unique_sites), 2), dtype=np.int64)
        with open_windows(file, READS, ident, ("counts",)) as windows:
            if windows is None:
                raise InputError(f"{contig}: no simulated reads")
            counts_win = windows["counts"]
            # Coalesce contiguous ascending row runs (preserving duplicate multiplicity) in bounded <=128 MiB slabs.
            unique_rows, row_mult = np.unique(rows, return_counts=True)
            row_step = max(1, (128 << 20) // max(1, len(unique_sites) * 8))
            breaks = np.r_[0, np.flatnonzero(np.diff(unique_rows) != 1) + 1, len(unique_rows)]
            for left, right in zip(breaks[:-1], breaks[1:], strict=True):
                for sub_l in range(int(left), int(right), row_step):
                    sub_r = min(int(right), sub_l + row_step)
                    first = int(unique_rows[sub_l])
                    stop = first + (sub_r - sub_l)
                    block = counts_win.gather(slice(first, stop), unique_sites)
                    mult = row_mult[sub_l:sub_r]
                    if np.all(mult == 1):
                        totals += block.sum(axis=0, dtype=np.int64)
                    else:
                        totals += (block.astype(np.int64) * mult[:, None, None]).sum(axis=0, dtype=np.int64)
                    del block
        if inverse is not None:
            totals = totals[inverse]
        return totals[:, 0], totals[:, 1], np.ones(len(sites), dtype=np.int8)

    def materialise(
        self, store: CheckpointStore, contigs: Sequence[str] | None = None, budget: Any = 1, *, cores: int | None = None
    ) -> SimulationManifest:
        """Bind the seed and publish all configured contigs, resuming interrupted writes.

        If ``contigs`` is supplied, it must match every configured contig of the simulation:
        the COMPLETE simulation manifest binds all configured contigs together, so unknown or
        missing contigs are rejected with InputError rather than silently ignored.
        """
        selected = self.contigs() if contigs is None else tuple(contigs)
        unknown = sorted(set(selected) - set(self.contigs()))
        if unknown:
            raise InputError(f"contigs not in the simulation: {unknown}")
        missing = sorted(set(self.contigs()) - set(selected))
        if missing:
            raise InputError(
                f"simulation materialisation must cover all configured contigs; missing: {missing}"
            )
        self._store = store
        team = int(cores if cores is not None else budget.threads() if hasattr(budget, "threads") else budget)
        manifest = load_manifest(store)
        if manifest is not None:
            if self.config.seed is not None and self.config.seed != manifest.seed:
                raise SettingsError(
                    f"{store.root}: recorded simulation was made for another seed ({manifest.seed}); use a new output root"
                )
            if self._seed != manifest.seed:
                self._clear_identity_cache()
            self._seed = manifest.seed
            if manifest.identity != self.identity():
                raise SettingsError(
                    f"{store.root}: recorded simulation was made for another configuration; use a new output root"
                )
            if manifest.state == COMPLETE:
                # Check every contig's read envelope without decoding counts; the evidence stage
                # performs the full count decode and validation.
                threaded_each(_check_completed_contig, [(store, c, self.payload_identity(c)) for c in self.contigs()])
                self._manifest = manifest
                return manifest
        else:
            partial_contigs = [c for c in self.contigs() if store.contig(c).has(READS)]
            if partial_contigs:
                raise SettingsError(
                    f"{store.root}: simulated contigs without a simulation manifest "
                    f"({partial_contigs}); use a new output root"
                )
            self._seed = realise_seed(self.config.seed)
            self._clear_identity_cache()
            manifest = SimulationManifest(IN_PROGRESS, self.config.seed, self._seed, self.contigs(), self.identity(),
                                          allele_misread=self.config.reads.allele_misread,
                                          injected_outlier_rate=self.config.reads.injected_outlier_rate)
            store.run.put(MANIFEST, manifest.record())
        rows, maps, file_founders, populations = self._preflight
        records, order = prepare_stocks(self.config, self._seed, rows) if self.config.stocks else ((), ())
        founder_count = len(order) if records else file_founders
        generated, observed, _, _ = streamed_cross(self.config, self._seed, maps, rows, founder_count)
        identities = {c: self.payload_identity(c) for c in self.contigs()}
        # Fix stock pedigrees, taken individuals and sample order before fan-out.
        # Preparation has no resident affinity: independent single-core tasks can
        # use every available worker. The larger read expansions use engine lanes,
        # retaining only their own contig until truth and reads have been published.
        tasks = []
        for index, contig in enumerate(self.contigs()):
            if is_complete(store.contig(contig), {READS: identities[contig]}):
                continue
            generation = TaskKey("simulation", "generate", scope=contig)
            memory = _generation_bytes(self.config, contig, len(observed.samples), 2 * file_founders)
            preparation_memory = _generation_bytes(self.config, contig, 0, 2 * file_founders)
            tasks.extend((
                Task(
                    generation,
                    _generate_contig,
                    args=(
                        str(store.root), self.config, self._seed, index, maps[index], rows, records, order, identities[contig]
                    ),
                    resources=ResourceRequest(working_set_bytes=preparation_memory),
                ),
                Task(
                    TaskKey("simulation", "reads", scope=contig),
                    _generated_reads,
                    args=(str(store.root), ResultRef(generation), contig, identities[contig], team),
                    depends_on=(generation,),
                    outputs=(RecordKey(contig, TRUTH), RecordKey(contig, READS)),
                    resources=ResourceRequest(working_set_bytes=memory),
                    affinity=contig,
                ),
            ))
        with TaskSession(team, in_process=team == 1, preload=(__name__,)) as session:
            session.run(tasks)
        threaded_each(_check_completed_contig, [(store, c, identities[c]) for c in self.contigs()])
        manifest = SimulationManifest(
            COMPLETE,
            self.config.seed,
            self._seed,
            self.contigs(),
            self.identity(),
            observed.samples,
            observed,
            generated,
            stocks=tuple(r.record() for r in records),
            populations=populations,
            allele_misread=self.config.reads.allele_misread,
            injected_outlier_rate=self.config.reads.injected_outlier_rate,
        )
        store.run.put(MANIFEST, manifest.record())
        self._manifest = manifest
        return manifest


def simulation_binding_for_resolve(
    settings: Any,
    *,
    realised_seed: int,
    contigs: tuple[str, ...],
    frozen_manifest: Mapping[str, Any] | None = None,
) -> tuple[SimulationConfig, dict[str, Any]]:
    """Build the typed SimulationConfig and its path-free content binding for stages.configure.resolve."""
    from dataclasses import replace as _replace

    frozen_sim = None if frozen_manifest is None else frozen_manifest.get("simulation")
    frozen_upstream = frozen_sim.get("upstream") if isinstance(frozen_sim, Mapping) else None
    positions_path = settings.simulation.sites.positions
    missing_positions = (
        frozen_upstream is not None
        and positions_path is not None
        and not Path(positions_path).is_file()
        and "positions" in frozen_upstream
    )
    if missing_positions:
        # SimulationConfig.__post_init__ reads sites.positions from disk; substitute a placeholder count
        # only to validate the remaining fields, then restore the exact positions-mode canonical document.
        temp_sites = _replace(settings.simulation.sites, count=1, positions=None)
        temp_settings = _replace(settings, simulation=_replace(settings.simulation, sites=temp_sites))
        sim = _replace(simulation_config(temp_settings, realised_seed=realised_seed), contigs=contigs)
        config, upstream = canonical_simulation_binding(sim, frozen_upstream=frozen_upstream)
        config["sites"]["count"] = None
        config["sites"].pop("positions", None)
        upstream["positions"] = frozen_upstream["positions"]
        return sim, dict(config=config, seed=realised_seed, upstream=upstream)
    sim = _replace(simulation_config(settings, realised_seed=realised_seed), contigs=contigs)
    config, upstream = canonical_simulation_binding(sim, frozen_upstream=frozen_upstream)
    return sim, dict(config=config, seed=realised_seed, upstream=upstream)


def simulation_config(settings: Any, *, realised_seed: int | None = None) -> SimulationConfig:
    """Carry every simulation setting (the loaded settings' sections) without drawing a seed until init resolves
    it. Kept beside the source it configures: the evidence stage reads its source through this module, and its code
    identity must not reach the run configuration, which imports every stage's parameters."""
    from ...simulation.design import (
        ArtefactModel,
        ArtefactRegion,
        PopulationSpec,
        ProfileSpec,
        ReadModel,
        SimulationConfig,
        SimulationDesign,
        SiteSpec,
        SourceSpec,
        StockSpec,
        StructuralVariant,
        StructureModel,
    )

    section = settings.simulation
    reads = section.reads
    seed = None if section.seed == "random" else section.seed
    if realised_seed is not None:
        if seed is not None and seed != realised_seed:
            raise SettingsError("configured simulation seed differs from the bound seed")
        seed = realised_seed
    return SimulationConfig(
        source=SourceSpec(
            kind=section.source.kind,
            file=section.source.file,
            unknown=section.source.unknown,
            reference_population=section.source.reference_population,
            populations=tuple(
                PopulationSpec(name, p.size, p.parent, p.split_generations) for name, p in section.source.populations
            ),
        ),
        stocks=tuple(StockSpec(name, s.population, s.founders, s.size, s.generations) for name, s in section.stocks),
        founders=section.founders,
        genome_contigs=section.genome.contigs,
        length_bp=section.genome.length_bp,
        sites=(
            SiteSpec(
                section.sites.count,
                section.sites.per_mb,
                section.sites.positions,
                ProfileSpec(
                    section.sites.profile,
                    section.sites.sigmas,
                    section.sites.masked_fraction,
                    section.sites.masked_mean_bp,
                ),
                variant_against=section.sites.variant_against,
                spurious_fraction=section.sites.spurious_fraction,
            )
            if section.source.kind == "coalescent" or section.sites != type(section.sites)()
            else None
        ),
        artefacts=ArtefactModel(
            **{
                f: getattr(section.artefacts, f)
                for f in (
                    "enabled",
                    "hard_sites",
                    "hard_miss",
                    "stretch_cover",
                    "stretch_sites",
                    "stretch_miss",
                    "miss",
                    "miss_sample_cv",
                    "hom_alt_miss_factor",
                    "block_band",
                    "balance_dispersion",
                    "systematic_sites",
                    "systematic_lo",
                    "systematic_hi",
                )
            },
            regions=tuple(ArtefactRegion(*r) for r in section.artefacts.regions),
        ),
        structure=StructureModel(
            **{
                f: getattr(section.structure, f)
                for f in (
                    "enabled",
                    "inversion_rate",
                    "inversion_span_lo",
                    "inversion_span_hi",
                    "small_inversion_rate_per_mb",
                    "small_inversion_mean_bp",
                    "deletion_rate_per_mb",
                    "deletion_mean_bp",
                    "duplication_rate_per_mb",
                    "duplication_mean_bp",
                    "dispersed_fraction",
                    "paralog_divergence",
                    "misorder_rate_per_mb",
                    "misorder_mean_bp",
                    "carrier_frequency",
                    "collapsed_fraction",
                    "collapsed_mean_bp",
                    "collapsed_psv_share",
                    "collapsed_carrier_frequency",
                )
            },
            variants=tuple(StructuralVariant(*v) for v in section.structure.variants),
        ),
        contigs=tuple(settings.input.contigs),
        seed=seed,
        cohorts=tuple(section.cohorts),
        depth=section.depth,
        generating_rate_cm_per_mb=section.generating_rate_cm_per_mb,
        generating_map=section.generating_map,
        design=SimulationDesign(
            backcross_fraction=section.backcross_fraction,
            backcross_start_cohort=section.backcross_start_cohort,
            observe_cohorts=tuple(section.observe_cohorts),
            observed_fraction=section.observed_fraction,
            pedigree=section.pedigree,
        ),
        reads=ReadModel(
            error_rate=reads.error_rate,
            depth_cv=reads.depth_cv,
            heterozygote_alt_probability=reads.heterozygote_alt_probability,
            dropout_fraction=reads.dropout_fraction,
            read_length_bp=reads.read_length_bp,
            fragment_mean_bp=reads.fragment_mean_bp,
            fragment_sd_bp=reads.fragment_sd_bp,
            site_depth_cv=reads.site_depth_cv,
            site_depth_window_bp=reads.site_depth_window_bp,
            count_dispersion=reads.count_dispersion,
            site_loss_fraction=reads.site_loss_fraction,
            site_loss_fine_fraction=reads.site_loss_fine_fraction,
            site_loss_fine_window_bp=reads.site_loss_fine_window_bp,
            region_depth_cv=reads.region_depth_cv,
            region_depth_window_bp=reads.region_depth_window_bp,
            long_read_mean_bp=reads.long_read_mean_bp,
            long_read_length_sigma=reads.long_read_length_sigma,
            read_quality_mean=reads.read_quality_mean,
            read_quality_sd=reads.read_quality_sd,
            substitution_share=reads.substitution_share,
            context_sites=reads.context_sites,
            context_factor=reads.context_factor,
            context_convert=reads.context_convert,
            reference_bias=reads.reference_bias,
            reference_bias_window_bp=reads.reference_bias_window_bp,
            reference_bias_power=reads.reference_bias_power,
            reference_pull=reads.reference_pull,
            foreign_read_share=reads.foreign_read_share,
            contamination_share=reads.contamination_share,
            contamination_sample_fraction=reads.contamination_sample_fraction,
            contamination_samples=tuple(reads.contamination_samples),
            contamination_shares=tuple(reads.contamination_shares),
            contamination_donors=tuple(reads.contamination_donors),
            duplicate_rate=reads.duplicate_rate,
            library_error_sigma=reads.library_error_sigma,
            chimera_share=reads.chimera_share,
            chimera_min_segment_bp=reads.chimera_min_segment_bp,
            chimera_mismap_share=reads.chimera_mismap_share,
            exogenous_read_share=reads.exogenous_read_share,
            exogenous_sample_fraction=reads.exogenous_sample_fraction,
            exogenous_window_fraction=reads.exogenous_window_fraction,
            exogenous_window_bp=reads.exogenous_window_bp,
            exogenous_alt_probability=reads.exogenous_alt_probability,
            injected_outlier_rate=reads.injected_outlier_rate,
            injected_outlier_pattern=reads.injected_outlier_pattern,
            allele_misread=reads.allele_misread,
            uncalled_base_probability=reads.uncalled_base_probability,
        ),
    )
