"""Read bound contigs with one prefetched successor, sharing no optional-report policy.

At most two evidence blocks are resident. The caller's consumer keeps only its
small result (family-site terms or None), never an evidence block. Reading and
sample-axis checks belong here; numerical work belongs in science/relatedness.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import CodedLikelihoods
from ...contracts.observations import PairArray
from ...contracts.roles import freeze_record_arrays, require_schema
from ...core.digest import json_digest
from ...core.errors import InputError
from ...store.container import CheckpointFile
from ...store.protocol import open_windows, read_items
from ...store.store import CheckpointStore
from ..evidence.records import SCHEMA as EVIDENCE_SCHEMA
from ..evidence.records import load_likelihoods, load_observed
from ..evidence.records import result_reader as evidence_reader
from ..record_support import stamp_scope

__all__ = ["EvidenceInput", "EvidenceArrays", "evidence_pass", "upstream_identities", "bound_upstream"]
T = TypeVar("T")
_EVIDENCE_KEY = "evidence"  # evidence/record codec published record. Adapter is an explicit code-identity root.


class _WindowLooFrequencies:
    """Lazy windowed view over a contig's stored ``loo_frequencies`` [N, L, 2].

    Avoids loading the full dense [N, L, 2] float32 array (~2.4 GB per contig at N=300, L=1M; ~4.8 GB with one
    prefetched successor) before ``select_family_sites`` selects <= 10,000 family sites (~24 MB). Indexing
    ``[:, sites]`` opens a bounded window reader, gathers only the selected columns, and closes immediately.
    """

    def __init__(self, file: CheckpointFile, key: str, identity: str, shape: tuple[int, int, int]) -> None:
        self._file = file
        self._key = key
        self._identity = identity
        self.shape = shape
        self.ndim = 3

    def __getitem__(self, index: Any) -> np.ndarray:
        if isinstance(index, tuple) and len(index) == 2:
            rows, cols = index
            if isinstance(rows, slice):
                if isinstance(cols, np.ndarray) and cols.dtype == np.bool_:
                    cols = np.flatnonzero(cols)
                with open_windows(self._file, self._key, self._identity, ("loo_frequencies",)) as windows:
                    if windows is None or "loo_frequencies" not in windows:
                        raise InputError(f"relatedness needs loo_frequencies in {self._file.label}")
                    return np.asarray(windows["loo_frequencies"].gather(rows, cols))
        return np.asarray(self)[index]

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        record = read_items(self._file, self._key, self._identity, ("loo_frequencies",))
        if record is None or "loo_frequencies" not in record.payload:
            raise InputError(f"relatedness needs loo_frequencies in {self._file.label}")
        arr = np.asarray(record.payload["loo_frequencies"])
        if dtype is not None:
            return np.asarray(arr, dtype=dtype)
        return arr.copy() if copy else arr


@dataclass(frozen=True)
class EvidenceInput:
    """One bound contig, its evidence derivation and its run map; order is significant."""

    contig: str
    evidence_identity: str
    genetic_map: ChromosomeGeneticMap

    @property
    def map_identity(self) -> str:
        return json_digest(self.genetic_map.identity())


@dataclass(frozen=True)
class EvidenceArrays:
    """The read-only evidence fields consumed by relatedness, without founder views (cohort_frequencies: the
    observation model's outlier law, science.shared.cohort)."""

    sample_ids: tuple[str, ...]
    positions: np.ndarray
    likelihoods: np.ndarray | CodedLikelihoods
    observed: np.ndarray | PairArray
    cohort_frequencies: np.ndarray
    loo_frequencies: np.ndarray | _WindowLooFrequencies
    read_sharing_range: int  # bp: the contig's read-sharing range (science.evidence.read_sharing)
    read_sharing_status: str = "resolved_within"  # none_detected, resolved_within or unresolved
    read_sharing_reach: int = 0  # bp: the reach of the curve the consumers read (the widest measured when unresolved)
    search_alleles_reversed: bool = False

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


def upstream_identities(inputs: tuple[EvidenceInput, ...]) -> dict[str, str]:
    """Name every consumed evidence and map derivation in bound contig order."""
    return {
        key: value
        for item in inputs
        for key, value in (
            (f"evidence/{item.contig}", item.evidence_identity),
            (f"genetic_map/{item.contig}", item.map_identity),
        )
    }


def _read(store: CheckpointStore, item: EvidenceInput, sample_ids: tuple[str, ...]) -> EvidenceArrays:
    file = store.contig(item.contig)
    record = read_items(
        file, _EVIDENCE_KEY, item.evidence_identity,
        ("schema", "sample_ids", "positions", "cohort_frequencies", "search_alleles_reversed"),
    )
    if record is None:
        raise InputError(f"relatedness needs evidence for {item.contig}")
    require_schema(record.payload, EVIDENCE_SCHEMA)
    names = tuple(record.payload["sample_ids"])
    if names != sample_ids:
        raise InputError(f"relatedness sample axis differs on {item.contig}")
    gl = load_likelihoods(file, expected_identity=item.evidence_identity)
    observed = load_observed(file, expected_identity=item.evidence_identity, likelihoods=gl)
    from ..evidence.records import load_read_sharing

    sharing = load_read_sharing(file, item.evidence_identity)
    if sharing is None:
        raise InputError(f"relatedness needs the read-sharing record of {item.contig}")
    positions = np.asarray(record.payload["positions"])
    loo_view = _WindowLooFrequencies(file, _EVIDENCE_KEY, item.evidence_identity, (len(names), len(positions), 2))
    # B3's spacing uses the estimated range when resolved (none detected: 0; resolved within measured lags: r_phi).
    # When unresolved with positive measured sharing across the measured horizon, pass the widest measured reach
    # (consumer_curve()[2]) rather than collapsing discontinuously to 0 bp; truly undetermined contigs with zero
    # phi_bins stay at 0 so map-free thinning acts alone.
    reach_bp = int(sharing.consumer_curve()[2])
    if sharing.resolved():
        spacing_range = int(sharing.range_bp)
    else:
        spacing_range = reach_bp if bool(np.any(sharing.phi_bins > 0.0)) else 0
    return EvidenceArrays(
        names, positions, gl, observed, np.asarray(record.payload["cohort_frequencies"]),
        loo_view, spacing_range,
        str(sharing.status), reach_bp,
        bool(record.payload.get("search_alleles_reversed", False)),
    )


def evidence_pass(
    root: str | Path,
    inputs: tuple[EvidenceInput, ...],
    sample_ids: tuple[str, ...],
    consume: Callable[[EvidenceInput, EvidenceArrays], T],
    *,
    team: int = 1,
) -> tuple[T, ...]:
    """Read/consume each contig exactly once in bound order, prefetching one successor."""
    if not inputs:
        raise InputError("relatedness requires at least one bound contig")
    if len({item.contig for item in inputs}) != len(inputs):
        raise InputError("relatedness contigs must be unique")
    store = CheckpointStore(root, nthreads=team)
    result = []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="relatedness-evidence") as pool:
        pending = pool.submit(_read, store, inputs[0], sample_ids)
        for index, item in enumerate(inputs):
            evidence = pending.result()
            if index + 1 < len(inputs):
                pending = pool.submit(_read, store, inputs[index + 1], sample_ids)
            result.append(consume(item, evidence))
            del evidence
    return tuple(result)


def bound_upstream(store: CheckpointStore, manifest: Mapping[str, Any]) -> dict[str, str]:
    """Verify upstream evidence against evidence's independently derived bound-input identity."""
    from ..observation import records as observation_records

    with stamp_scope():
        upstream = {}
        for name in manifest["contigs"]:
            reader = evidence_reader(store, manifest, product="evidence", contig=name)
            if reader is None:
                raise InputError(f"relatedness needs upstream evidence for {name}")
            record = read_items(store.contig(name), reader.key, reader.identity, ("schema",))
            if record is None:
                raise InputError(f"missing evidence publication for {name}")
            require_schema(record.payload, reader.schema)
            upstream[f"evidence/{name}"] = reader.identity
            upstream[f"genetic_map/{name}"] = manifest["map_identities"][name]
        upstream["observation"] = observation_records.bound_identity(store, manifest)
        return upstream


def bound_inputs(root, resolved, maps, *, team=1):
    """Bind the configured evidence and map axes before the relatedness computation."""
    from ...core.errors import SettingsError
    from ..evidence import records

    store = CheckpointStore(root, nthreads=team)
    manifest = store.manifest("run")

    def evidence_identity(contig):
        request = records.result_reader(store, manifest, product="evidence", contig=contig)
        if request is None:
            raise SettingsError(f"{contig}: evidence is not published")
        return request.identity

    return tuple(EvidenceInput(c, evidence_identity(c), maps.for_contig(c)) for c in resolved.contigs)
