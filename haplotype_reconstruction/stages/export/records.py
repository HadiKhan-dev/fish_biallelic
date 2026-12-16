"""Bind output formatting to the exact selected products and export options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ...core.errors import SettingsError

KEY = "outputs/export"
ANALYSIS_KEYS = (KEY,)
_CODE_ROOTS = ("stages.export.tasks", "stages.export.records", "outputs.export.task", "outputs.export.run")

if TYPE_CHECKING:
    from ...outputs.export.records import ExportConfig
    from ...results.reader import Results
    from ...store.container import CheckpointFile
    from ..record_support import RecordReader


def Reader(identity: str, schema: int = 1) -> RecordReader[dict[str, Any]]:
    """Schema-checked RecordReader for a contig's export receipt payload."""
    from ..record_support import dict_reader

    return dict_reader(identity, KEY, schema=schema)


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Status row for a contig's export publication without decoding payloads."""
    from ..record_support import record_progress

    return record_progress(file, KEY, stage="export")


def expected(
    reader: Results, contig: str, config: ExportConfig, *, checked: Mapping[str, str] | None = None
) -> str:
    """Bind formatting to its checked source products and exact selected options."""
    from ...outputs.export.records import output_identity
    from ..inputs.protocol import analysis_contigs, analysis_namespace
    from ..record_support import code_dependency_identity

    selection = analysis_contigs(reader.manifest)
    upstream: dict[str, str] = {}
    if selection.excluded:
        upstream["analysis_contigs"] = analysis_namespace(reader.manifest, selection)
    products = set(config.products)
    names = []
    if products & {"founders", "samples"}:
        names.append("sites")
    if products & {"founders", "tracks"}:
        names.append("release")
    if "samples" in products:
        names.append("phase")
    for name in names:
        identity = (
            checked[name]
            if checked is not None and name in checked
            else reader.product_identity(name, contig)
        )
        if identity is None:
            raise SettingsError(f"{contig}: export requires published {name}")
        upstream[name] = identity
    if "samples" in products:
        # The sample VCF header carries the run's contamination decisions (##contamination=...), so the export
        # identity binds the genome-wide contamination product when the run published one (absent = no header).
        contamination = (
            checked["contamination"] if checked is not None and "contamination" in checked
            else reader.product_identity("contamination")
        )
        if contamination is not None:
            upstream["contamination"] = contamination
    code = code_dependency_identity(_CODE_ROOTS).digest
    return output_identity(upstream, config, code)
