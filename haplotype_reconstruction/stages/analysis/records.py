"""Own final-analysis declarations and derive key routing from the product owners."""

from __future__ import annotations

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


def scoped_keys() -> tuple[str, ...]:
    """Aggregate each final stage's declared selection-dependent publications."""
    from ..export import records as export
    from ..pedigree import records as pedigree
    from ..phase import records as phase
    from ..recombination import records as recombination

    return tuple(key for owner in (pedigree, phase, recombination, export) for key in owner.ANALYSIS_KEYS)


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
        (*scoped_keys(), *_SCOPED_COMPLETIONS),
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
