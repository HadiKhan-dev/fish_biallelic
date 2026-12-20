"""Resolve the run's working genetic map for the stages that read a map after relatedness (rl20).

Unless ``[genetic_map] rate_estimate = "adopt"`` the working map is the configured map: every function here returns
the configured maps and the manifest's map identities without reading any record, and the workflow graph has no edge
from relatedness to the map consumers. With adopt, the relatedness product decides: when it adopted the estimated
rate, it becomes the fallback rate of the working map (contigs without a map file and the stretches beyond every
file's knots; a file's own distances never change), and every consumer binds that working map's digest, so resume
and record reuse follow the decision.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from typing import Any
from weakref import WeakKeyDictionary

from ...contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from ...contracts.payload import from_payload
from ...contracts.relatedness import RecombinationRateEstimate
from ...contracts.roles import require_schema
from ...core.digest import json_digest
from ...core.errors import InvariantError
from ...store.protocol import read_items
from ..record_support import DerivationCache, stamp_contigs

__all__ = ["infers_rate", "rate_decision", "working_map", "working_maps", "map_identity"]

_RATE_CACHE: DerivationCache[RecombinationRateEstimate] = DerivationCache(require_fixed=False, maxsize=64)
_RUN_KEYS = ("relatedness/families",)
_CONTIG_KEYS = ("input/payload", "evidence")
_MAPS_LOCK = threading.Lock()
_MAPS_CACHE: WeakKeyDictionary[GeneticMapSet, tuple[float, GeneticMapSet]] = WeakKeyDictionary()


def infers_rate(manifest: Mapping[str, Any]) -> bool:
    """Whether the bound run lets relatedness replace the fallback rate (rate_estimate = adopt)."""
    return manifest.get("parameters", {}).get("relatedness", {}).get("rate_estimate", "veto") == "adopt"


def _read_rate_decision(store: Any, manifest: Mapping[str, Any]) -> RecombinationRateEstimate:
    from . import families_records

    reader = families_records.result_reader(store, manifest, product="families")
    if reader is None:
        raise InvariantError("the working map of a run with rate_estimate = adopt needs the published relatedness record")
    saved = read_items(store.run, families_records.KEY, reader.identity, ("schema", "rate"))
    if saved is None:
        raise InvariantError("the working map of a run with rate_estimate = adopt needs the published relatedness record")
    require_schema(saved.payload, families_records.SCHEMA)
    raw_rate = saved.payload.get("rate")
    if raw_rate is None:
        raise InvariantError("the working map of a run with rate_estimate = adopt needs the published relatedness record")
    return from_payload(RecombinationRateEstimate, raw_rate)


def rate_decision(store: Any, manifest: Mapping[str, Any]) -> RecombinationRateEstimate:
    """The published relatedness rate decision of this run (its record must exist)."""
    if hasattr(store, "root") and hasattr(store, "run") and hasattr(store.run, "path"):
        found = _RATE_CACHE.get_or_compute(
            store,
            manifest,
            ("rate_decision",),
            lambda: _read_rate_decision(store, manifest),
            # Relatedness binds every manifest contig (including excluded ones), so stamp all contigs (T2-09).
            contigs=stamp_contigs(manifest, include_excluded=True),
            run_keys=_RUN_KEYS,
            contig_keys=_CONTIG_KEYS,
        )
        assert found is not None
        return found
    return _read_rate_decision(store, manifest)


def _resolved_working_rate(decision: RecombinationRateEstimate, configured_rate: float | None = None) -> float | None:
    """Return the continuous float64 Empirical-Bayes working fallback rate when it differs from the configured rate (D03-14)."""
    if decision.decision != "adopted":
        return None
    rate = float(decision.working_rate_cm_per_mb)
    if not (math.isfinite(rate) and rate > 0.0):
        return None
    if configured_rate is not None and rate == float(configured_rate):
        return None
    return rate


def working_map(store: Any, manifest: Mapping[str, Any], maps: GeneticMapSet, contig: str) -> ChromosomeGeneticMap:
    """One contig's working map without copying every sibling contig's ``ChromosomeGeneticMap``."""
    base = maps.for_contig(contig)
    if not infers_rate(manifest):
        return base
    decision = rate_decision(store, manifest)
    rate = _resolved_working_rate(decision, base.default_rate_cm_per_mb)
    if rate is None:
        return base
    return base.with_fallback_rate(rate)


def working_maps(store: Any, manifest: Mapping[str, Any], maps: GeneticMapSet) -> GeneticMapSet:
    """The configured maps, or with an adopted rate the same map files and the shrunk rate as fallback rate."""
    if not infers_rate(manifest):
        return maps
    decision = rate_decision(store, manifest)
    rate = _resolved_working_rate(decision, maps.default_rate_cm_per_mb)
    if rate is None:
        return maps
    try:
        with _MAPS_LOCK:
            cached = _MAPS_CACHE.get(maps)
            if cached is not None and cached[0] == rate:
                return cached[1]
        rebuilt = maps.with_fallback_rate(rate)
        with _MAPS_LOCK:
            cached = _MAPS_CACHE.get(maps)
            if cached is not None and cached[0] == rate:
                return cached[1]
            _MAPS_CACHE[maps] = (rate, rebuilt)
        return rebuilt
    except TypeError:
        return maps.with_fallback_rate(rate)


def map_identity(store: Any, manifest: Mapping[str, Any], contig: str) -> str:
    """The digest of ``contig``'s working map, as a consumer's derivation binds it."""
    if not infers_rate(manifest):
        return manifest["map_identities"][contig]
    decision = rate_decision(store, manifest)
    document = manifest["map_documents"][contig]
    configured = document.get("default_rate_cm_per_mb")
    rate = _resolved_working_rate(decision, None if configured is None else float(configured))
    if rate is None:
        return manifest["map_identities"][contig]
    return json_digest({**document, "default_rate_cm_per_mb": rate})
