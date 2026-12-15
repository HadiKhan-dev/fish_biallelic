"""Resolve current settings into stage-owned parameters.

Auto quality switches depend only on source kind. Parsed breakpoint content and
map identities are bound; execution and output selections are invocation-local.
Random simulation seeds are realized once by init and reused from its manifest.
No science parameter is invented or adjusted according to available resources.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ..contracts.contigs import AnalysisContigs
from ..core.digest import canonical_json, json_digest, jsonable
from ..core.errors import SettingsError
from ..core.random import realise_seed

if TYPE_CHECKING:
    from ..contracts.genetic_map import GeneticMapSet
    from ..science.assembly.parameters import AssemblyParameters
    from ..science.discovery.parameters import DiscoveryParameters
    from ..science.evidence.parameters import EvidenceParameters
    from ..science.painting.parameters import PaintingParameters
    from ..science.pedigree.parameters import PedigreeParameters
    from ..science.phase.parameters import PhaseParameters
    from ..science.recombination.parameters import RecombinationParameters
    from ..science.refit.parameters import RefitParameters
    from ..science.relatedness.parameters import FamilyParameters
    from ..science.selection.parameters import SelectionParameters
    from ..simulation.design import SimulationConfig

__all__ = [
    "SettingsView",
    "StageConfigs",
    "ExportParameters",
    "ResolvedConfiguration",
    "configure",
    "stage_configs",
    "simulation",
    "genetic_maps",
    "resolve",
    "bind_resolved",
]


class SettingsView(Protocol):
    """Structural boundary to interface settings, without an upward interface import."""

    @property
    def run(self) -> Any: ...
    @property
    def input(self) -> Any: ...
    @property
    def quality(self) -> Any: ...
    @property
    def assembly(self) -> Any: ...
    @property
    def painting(self) -> Any: ...
    @property
    def genetic_map(self) -> Any: ...
    @property
    def family_phase(self) -> Any: ...
    @property
    def recombination(self) -> Any: ...
    @property
    def export(self) -> Any: ...
    @property
    def simulation(self) -> Any: ...


@dataclass(frozen=True)
class ExportParameters:
    """Output-only settings, excluded from the scientific binding."""

    full_length: bool = field(
        default=True,
        metadata={"provenance": "Boolean; include filtered sites to preserve the input site axis."},
    )
    file_format: str = field(
        default="vcf", metadata={"provenance": "Format name; vcf selects bgzipped VCF files with an index."}
    )
    products: tuple[str, ...] = field(
        default=("founders", "samples"),
        metadata={"provenance": "Product names; render founder haplotypes and phased sample genotypes by default."},
    )


@dataclass(frozen=True)
class StageConfigs:
    """Typed stage-owned parameters."""

    evidence: EvidenceParameters
    discovery: DiscoveryParameters
    local_selection: SelectionParameters
    assembly: AssemblyParameters
    painting: PaintingParameters
    relatedness: FamilyParameters
    pedigree: PedigreeParameters
    founder_refit: RefitParameters
    family_phase: PhaseParameters
    recombination: RecombinationParameters
    export: ExportParameters


def _quality(value: bool | str, kind: str) -> bool:
    if value == "auto":
        return kind == "vcf"
    if value in ("on", "off"):
        return value == "on"
    if not isinstance(value, bool):
        raise SettingsError(f"quality switch must be on, off, or auto; got {value!r}")
    return value


def stage_configs(
    settings: SettingsView,
    *,
    frozen_manifest: Mapping[str, Any] | None = None,
    frozen_recombination: Sequence[tuple[str, int, int, str]] | None = None,
) -> StageConfigs:
    """Map user settings to each stage's parameter record, retaining other documented defaults."""
    from ..science.assembly.parameters import AssemblyParameters
    from ..science.discovery.parameters import DiscoveryParameters
    from ..science.evidence.parameters import EvidenceParameters
    from ..science.painting.parameters import FOREIGN_READ_SHARE_FLOOR, PaintingParameters
    from ..science.pedigree.parameters import PedigreeParameters
    from ..science.phase.parameters import PhaseParameters
    from ..science.recombination.parameters import RecombinationParameters
    from ..science.refit.parameters import RefitParameters
    from ..science.relatedness.parameters import FamilyParameters
    from ..science.selection.parameters import SelectionParameters

    ev = EvidenceParameters()
    quality = settings.quality
    evidence = replace(
        ev,
        site_quality=replace(ev.site_quality, enabled=_quality(quality.site_filter, settings.input.kind)),
        sample_quality=replace(ev.sample_quality, enabled=_quality(quality.sample_filter, settings.input.kind)),
        read_model=replace(ev.read_model, enabled=quality.read_calibration),
    )
    protected_path, ordered_path = settings.family_phase.protected_intervals, settings.recombination.order_breakpoints
    protected: tuple[tuple[str, int, int], ...] = ()
    ordered: tuple[tuple[str, int, int, str], ...] = ()
    if protected_path is not None:
        if frozen_manifest is not None and not Path(protected_path).is_file():
            protected = tuple(
                (str(c), int(s), int(e))
                for c, s, e in frozen_manifest["parameters"]["family_phase"]["protected_intervals"]
            )
        else:
            from .inputs.breakpoints import read_breakpoint_table

            protected = read_breakpoint_table(protected_path).protected()
    if ordered_path is not None:
        if frozen_manifest is not None and not Path(ordered_path).is_file():
            raw_rows = (
                frozen_recombination
                if frozen_recombination is not None
                else frozen_manifest["parameters"]["recombination"]["order_breakpoints"]
            )
            ordered = tuple((str(c), int(s), int(e), str(r)) for c, s, e, r in raw_rows)
        else:
            from .inputs.breakpoints import read_breakpoint_table

            ordered = read_breakpoint_table(ordered_path).rows
    share = float(settings.painting.foreign_read_share)
    if 0.0 <= share < FOREIGN_READ_SHARE_FLOOR:
        share = 0.0     # a negligible declared share switches the foreign class off
    return StageConfigs(
        evidence,
        DiscoveryParameters(),
        SelectionParameters(),
        AssemblyParameters(read_classes=settings.assembly.read_classes),
        PaintingParameters(
            read_classes=settings.painting.read_classes,
            foreign_read_share=share,
        ),
        FamilyParameters(
            rate_estimate=settings.genetic_map.rate_estimate, source_populations=settings.input.source_populations
        ),
        PedigreeParameters(),
        RefitParameters(),
        PhaseParameters(protected_intervals=protected),
        RecombinationParameters(order_breakpoints=ordered),
        ExportParameters(full_length=settings.export.full_length),
    )


def configure(
    settings: SettingsView,
    *,
    frozen_manifest: Mapping[str, Any] | None = None,
    frozen_recombination: Sequence[tuple[str, int, int, str]] | None = None,
) -> StageConfigs:
    """Resolve the parameter bundle; init additionally binds orders/maps/seeds via resolve."""
    return stage_configs(
        settings, frozen_manifest=frozen_manifest, frozen_recombination=frozen_recombination
    )


def simulation(settings: SettingsView, *, realised_seed: int | None = None) -> SimulationConfig:
    """Carry every simulation setting without drawing a seed until init resolves it (inputs.simulation owns the
    mapping: the source reader uses it without importing this module and, through it, every stage's parameters)."""
    from .inputs.simulation import simulation_config

    return simulation_config(settings, realised_seed=realised_seed)


def genetic_maps(settings: SettingsView) -> GeneticMapSet:
    from .inputs.genetic_map import load_genetic_maps

    return load_genetic_maps(settings.genetic_map.file, settings.genetic_map.rate_cm_per_mb)


@dataclass(frozen=True)
class ResolvedConfiguration:
    """Frozen canonical scientific binding, kept independent of execution and output selections.

    The canonical string freezes every nested dataclass value at resolution time,
    including arrays' precomputed map identities. Execution settings never enter.
    """

    parameters: StageConfigs
    contigs: tuple[str, ...]
    sample_ids: tuple[str, ...]
    realised_seeds: tuple[tuple[str, int], ...]
    map_identities: tuple[tuple[str, str], ...]
    simulation_config: SimulationConfig | None
    scientific_json: str
    analysis: AnalysisContigs

    @property
    def identity(self) -> str:
        from .init.records import identity

        return identity(self.manifest())

    def manifest(self) -> dict[str, Any]:
        import json

        return json.loads(self.scientific_json)


def resolve(
    settings: SettingsView,
    *,
    contigs: Sequence[str] | None = None,
    sample_ids: Sequence[str] = (),
    maps: GeneticMapSet | None = None,
    bound_seeds: Mapping[str, int] | None = None,
    analysis: AnalysisContigs | None = None,
    frozen_manifest: Mapping[str, Any] | None = None,
    frozen_recombination: Sequence[tuple[str, int, int, str]] | None = None,
) -> ResolvedConfiguration:
    """Resolve once under init's claim; on resume pass seeds from its manifest."""
    parameters = configure(
        settings, frozen_manifest=frozen_manifest, frozen_recombination=frozen_recombination
    )
    order = tuple(settings.input.contigs if contigs is None else contigs)
    samples = tuple(sample_ids)
    if len(set(order)) != len(order) or len(set(samples)) != len(samples):
        raise SettingsError("bound sample and contig orders must be unique")
    if (
        maps is None
        and frozen_manifest is not None
        and settings.genetic_map.file is not None
        and not Path(settings.genetic_map.file).is_file()
        and isinstance(frozen_manifest.get("map_documents"), Mapping)
        and all(c in frozen_manifest["map_documents"] for c in order)
    ):
        rate = float(settings.genetic_map.rate_cm_per_mb)
        map_documents = {
            c: dict(frozen_manifest["map_documents"][c], default_rate_cm_per_mb=rate) for c in order
        }
    else:
        maps = genetic_maps(settings) if maps is None else maps
        map_documents = {c: maps.identity(c) for c in order}
    map_ids = tuple((c, json_digest(map_documents[c])) for c in order)
    sim = None
    sim_document = None
    seeds = {}
    if settings.input.kind == "simulation":
        configured = None if settings.simulation.seed == "random" else settings.simulation.seed
        stored = None if bound_seeds is None else bound_seeds.get("simulation")
        if stored is not None and configured is not None and stored != configured:
            raise SettingsError("simulation seed differs from the bound run")
        seed = realise_seed(configured) if stored is None else stored
        seeds["simulation"] = seed
        from .inputs.simulation import simulation_binding_for_resolve

        sim, sim_document = simulation_binding_for_resolve(
            settings, realised_seed=seed, contigs=order, frozen_manifest=frozen_manifest
        )
    # full_length is an output parameter too: changing it re-exports, never
    # invalidates scientific records.
    scientific = jsonable(parameters)
    scientific.pop("export")
    document = dict(
        schema=1,
        parameters=scientific,
        contigs=order,
        sample_ids=samples,
        realised_seeds=seeds,
        map_identities=dict(map_ids),
        map_documents=map_documents,
        simulation=sim_document,
    )
    return ResolvedConfiguration(
        parameters,
        order,
        samples,
        tuple(seeds.items()),
        map_ids,
        sim,
        canonical_json(jsonable(document)),
        AnalysisContigs(order, tuple(settings.run.exclude_contigs)) if analysis is None else analysis,
    )


def bind_resolved(file: Any, resolved: ResolvedConfiguration, *, key: str = "configuration/resolved") -> Any:
    """Publish the immutable init binding through the store protocol; conflicting bindings refuse."""
    from ..store.protocol import publish

    return publish(file, key, resolved.identity, resolved.manifest())
