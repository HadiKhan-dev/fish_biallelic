"""Own final-analysis declarations and derive key routing from the product owners."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...contracts.contigs import AnalysisContigs
from ...store.namespace import StoreLocation

if TYPE_CHECKING:
    from ...store.store import CheckpointStore

FINAL_STAGES = frozenset({"pedigree", "phase", "recombination", "export"})
ANALYSIS_STAGES = FINAL_STAGES | {
    "observation_counts", "observation_fits", "observation", "relatedness", "discovery", "selection", "assembly",
    "calibration_read_setup", "calibration_reference", "calibration_outlier",
    "calibration_divisor_fit", "calibration_divisor", "calibration",
    "painting", "contamination_cells", "contamination",
    "miss_profile", "miss_fit", "refit_histogram", "refit_priors", "refit", "repaint", "release",
}
# Unified namespace prefix and shared-vs-scoped boundary shared by analysis routing (F258) and run copying (F225).
NAMESPACE_PREFIX = "analysis/"
SHARED_STAGES = frozenset({"init", "evidence", "sites"})
# The observation pilot's rate and derivation feed relatedness and reconstruction.
# Their keys include variable block, context, and fit suffixes.
# The painting prefix also covers contamination cells and the run decision they determine.
_SCOPED_PREFIXES = (
    "observation", "relatedness", "discovery", "selection", "local_selection",
    "assembly", "painting", "identity/painting", "founder_refit", "identity/founder_refit", "release",
)
# The contig completion certificates (store.protocol.mark_complete) of the selection-dependent stages above: each
# selection binds its own, as it publishes its own products (the final stages list theirs in ANALYSIS_KEYS).
_SCOPED_COMPLETIONS = ("complete/discovery", "complete/painting", "complete/repaint", "complete/founder_refit")
DEFINITION = "configuration/analysis/"


def split_physical_key(key: str) -> tuple[str, str]:
    """Split a physical container key into ``(analysis_namespace_or_empty, logical_key)``."""
    if key.startswith(NAMESPACE_PREFIX):
        namespace, _, logical = key.removeprefix(NAMESPACE_PREFIX).partition("/")
        return namespace, logical
    return "", key


def is_shared_stage(stage: str | None) -> bool:
    """Whether ``stage`` is independent of ``exclude_contigs`` and therefore shared across analysis namespaces."""
    return stage in SHARED_STAGES


@functools.lru_cache(maxsize=1)
def scoped_keys() -> tuple[str, ...]:
    """Aggregate each final stage's declared selection-dependent publications."""
    from ..export import records as export
    from ..pedigree import records as pedigree
    from ..phase import records as phase
    from ..recombination import records as recombination

    return tuple(key for owner in (pedigree, phase, recombination, export) for key in owner.ANALYSIS_KEYS)


@functools.lru_cache(maxsize=1)
def _all_scoped_keys() -> tuple[str, ...]:
    return (*scoped_keys(), *_SCOPED_COMPLETIONS)


def declare(store: CheckpointStore, selection: AnalysisContigs) -> None:
    """Bind scientific axes only; installed record declarations determine routing."""
    if selection.excluded:
        store.run.put_once(DEFINITION + selection.namespace, selection.document())


def location(root: str | PathLike, selection: AnalysisContigs) -> str | StoreLocation:
    if not selection.excluded:
        return str(root)
    return StoreLocation(
        str(root),
        selection.namespace,
        _all_scoped_keys(),
        dict(analysis=selection.document()),
        _SCOPED_PREFIXES,
    )


def selected_contigs(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Included analysis contigs from ``manifest`` via shared record support."""
    from ..record_support import included_contigs

    return included_contigs(manifest)


def progress(store: CheckpointStore, selection: AnalysisContigs) -> dict[str, Any]:
    """Status row for a declared excluded-contig analysis namespace."""
    from ..record_support import record_progress

    key = DEFINITION + selection.namespace
    return record_progress(store.run, key, stage="analysis")


def output_directory(output: str | PathLike, selection: AnalysisContigs) -> Path:
    return Path(output) if not selection.excluded else Path(output) / "analyses" / selection.namespace
