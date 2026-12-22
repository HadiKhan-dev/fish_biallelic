"""Apply the canonical sample permutation once at the observation boundary (EC03).

Owns source construction and ordering; science never sees input-header order or
reads the convention environment. VCF payloads are permuted with their counts;
simulation keeps its realised-seed identity and never constructs a VCF payload.
Method: docs/methods/evidence.md#sample-order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ...contracts.source import ContigReads
from ...core.digest import json_digest
from ...core.errors import InvariantError, SettingsError
from ...core.ties import run_sample_order
from ...store.protocol import ContigPayload, payload_identity
from .vcf import VcfSource, VerifiedVcfView

if TYPE_CHECKING:
    from .simulation import SimulationSource

__all__ = ["CanonicalOrderSource", "canonical_order_source", "observation_source"]
SAMPLE_ORDER_RULE = "sample-name-v1"


class InputSettings(Protocol):
    """The resolved source selectors supplied by the settings layer."""

    @property
    def kind(self) -> str: ...

    @property
    def vcf(self) -> Path | None: ...

    @property
    def contigs(self) -> tuple[str, ...]: ...


class SourceSettings(Protocol):
    """The source factory consumes only the declared input settings."""

    @property
    def input(self) -> InputSettings: ...


class CanonicalOrderSource:
    """An observation source in explicit ascending or reversed sample-name order.

    Lazy resolution permits simulations to materialise their sample identifiers in
    init. Repeated wrapping is idempotent; a conflicting convention is rejected.
    """

    def __init__(self, inner: VcfSource | SimulationSource, *, reverse: bool = False) -> None:
        self.inner = inner
        self.reverse = reverse
        self._input: tuple[str, ...] | None = None
        self._order: np.ndarray | None = None
        self._resolved_path: str | None = None
        self._verified_stamps: dict[tuple[str, int, str, str], tuple[str, int, int, int, int]] = {}

    @property
    def kind(self) -> str:
        """Source kind for the stage's payload-binding branch."""
        return self.inner.kind

    @property
    def path(self) -> Path:
        """VCF source path, used only by the stage digest cache."""
        if not isinstance(self.inner, VcfSource):
            raise SettingsError("only VCF sources have an input path")
        return self.inner.path

    def _resolve(self) -> tuple[tuple[str, ...], np.ndarray]:
        if self._order is None:
            self._input = tuple(map(str, self.inner.sample_ids()))
            self._order = run_sample_order(self._input, reverse=self.reverse)
        assert self._input is not None
        return self._input, self._order

    def input_sample_ids(self) -> tuple[str, ...]:
        """Original header order, for export restoration and run provenance."""
        return self._resolve()[0]

    def order(self) -> np.ndarray:
        """int64[N] mapping canonical rows to input rows; caller owns the copy."""
        return self._resolve()[1].copy()

    def sample_ids(self) -> tuple[str, ...]:
        """Canonical sample names in the order of every returned observation array."""
        ids, order = self._resolve()
        return tuple(ids[index] for index in order)

    def contigs(self) -> tuple[str, ...]:
        """Forward the source's declared contig order."""
        return self.inner.contigs()

    def identity(self) -> str:
        """Bind the canonical convention while preserving the underlying source identity."""
        return json_digest(
            dict(source=self.inner.identity(), sample_order=SAMPLE_ORDER_RULE, sample_ids=self.sample_ids())
        )

    def _reads(self, reads: ContigReads) -> ContigReads:
        ids, order = self._resolve()
        if reads.sample_ids != ids:
            raise InvariantError(f"{reads.contig}: the reads' sample axis differs from the source's sample ids")
        if np.array_equal(order, np.arange(len(order))):
            return reads
        return replace(reads, sample_ids=self.sample_ids(), counts=reads.counts[order])

    def reads(self, contig: str, team: int = 1) -> ContigReads:
        """Return canonical int32[N,L,2] counts; input arrays remain unchanged."""
        if isinstance(self.inner, VcfSource):
            _, order = self._resolve()
            if np.array_equal(order, np.arange(len(order))):
                return self.inner.reads(contig, team)
            return self.inner.reads(contig, team, sample_order=order, sample_ids=self.sample_ids())
        return self._reads(self.inner.reads(contig))

    def read_with_payload(self, contig: str, team: int = 1) -> tuple[ContigReads, ContigPayload]:
        """Permute the VCF reads and payload together, writing directly in canonical order without a second buffer."""
        if not isinstance(self.inner, VcfSource):
            raise SettingsError("only VCF sources have decoded input payloads")
        _, order = self._resolve()
        if np.array_equal(order, np.arange(len(order))):
            return self.inner.read_with_payload(contig, team)
        return self.inner.read_with_payload(contig, team, sample_order=order, sample_ids=self.sample_ids())

    def payload_identity(self, contig: str) -> str:
        """Canonical consumed VCF fields, or the simulation's resolved design and seed."""
        if self.kind == "vcf":
            return payload_identity(self.read_with_payload(contig)[1])
        return self.inner.payload_identity(contig)

    def verified_view(
        self, contig: str, expected_identity: str, *, team: int = 1
    ) -> VerifiedVcfView | CanonicalOrderSource:
        """Re-read VCF once for export and verify against evidence's consumed digest.

        The returned view shares a fresh immutable payload across both export calls.
        Simulation verifies its bound design/seed identity and returns its own view.
        """
        if self.kind == "vcf":
            return VerifiedVcfView(self.read_with_payload(contig, team)[1], expected_identity)
        if self.payload_identity(contig) != expected_identity:
            raise InvariantError(f"{contig}: simulation payload identity differs from evidence")
        return self

    def verify_cached_payload(
        self,
        file: Any,
        contig: str,
        expected_identity: str,
        expected_samples: Sequence[str] | None = None,
    ) -> bool:
        """Verify an unchanged source on resume without re-reading or SHA-256 hashing the VCF.

        For VCF sources, returns True only when the checkpoint's ``input/payload-cache`` matches
        the current payload schema, ``expected_identity``, canonical sample order (when supplied),
        and live file stat metadata (resolved path, size, mtime_ns, inode, ctime_ns). Any miss or
        metadata change returns False so the caller performs full ``verified_view`` verification.
        For simulation sources, checks ``payload_identity(contig) == expected_identity`` directly.
        """
        if self.kind == "vcf":
            if expected_samples is not None and tuple(expected_samples) != self.sample_ids():
                return False
            from ...store.protocol import _PAYLOAD_SCHEMA

            info = file.info("input/payload-cache")
            if info is None:
                return False
            try:
                status = self.path.stat()
            except OSError:
                return False
            resolved = self._resolved_path
            if resolved is None:
                resolved = self._resolved_path = str(self.path.resolve())
            live_tuple = (resolved, status.st_size, status.st_mtime_ns, status.st_ino, status.st_ctime_ns)
            cache_key = (str(getattr(file, "path", id(file))), int(info.seq), str(info.identity), str(expected_identity))
            if self._verified_stamps.get(cache_key) == live_tuple:
                return True
            cached = file.get("input/payload-cache")
            if cached.get("payload_schema") != _PAYLOAD_SCHEMA or cached.get("identity") != expected_identity:
                return False
            live = dict(
                path=resolved,
                size=status.st_size,
                mtime_ns=status.st_mtime_ns,
                ino=status.st_ino,
                ctime_ns=status.st_ctime_ns,
            )
            if cached.get("source") == live:
                if len(self._verified_stamps) >= 128:
                    self._verified_stamps.clear()
                self._verified_stamps[cache_key] = live_tuple
                return True
            return False
        if self.payload_identity(contig) != expected_identity:
            raise InvariantError(f"{contig}: simulation payload identity differs from evidence")
        return True

    def site_alleles(self, contig: str, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, int | None]:
        """Source allele labels and header length at the requested input positions."""
        return self.inner.site_alleles(contig, positions)

    def allele_totals(self, contig: str, positions: np.ndarray, samples: Sequence[str]) -> tuple[np.ndarray, ...]:
        """Source totals over sample identifiers; their requested order is immaterial."""
        return self.inner.allele_totals(contig, positions, samples)

    def check(self) -> None:
        """Run the VCF's fail-fast header checks; simulation validates in init."""
        if isinstance(self.inner, VcfSource):
            self.inner.check()

    def materialise(self, *args: Any, **kwargs: Any) -> Any:
        """Forward simulation init and leave the canonical axis unresolved until ready."""
        if not isinstance(self.inner, VcfSource):
            return self.inner.materialise(*args, **kwargs)
        return None


def canonical_order_source(
    source: VcfSource | SimulationSource | CanonicalOrderSource, *, reverse: bool = False
) -> CanonicalOrderSource:
    """Wrap once, refusing a second conflicting convention instead of permuting twice."""
    if isinstance(source, CanonicalOrderSource):
        if source.reverse != reverse:
            raise SettingsError("canonical sample-order convention differs from the existing source")
        return source
    return CanonicalOrderSource(source, reverse=reverse)


def observation_source(
    settings: SourceSettings, *, reverse: bool = False, simulation_parameters: Any = None
) -> CanonicalOrderSource:
    """Construct a canonical source from resolved settings; simulation parameters are stage-resolved.

    The simulation argument is the typed SimulationConfig owned by template generation, kept out
    of this module's imports so importing a VCF reader does not initialise simulation.
    """
    if settings.input.kind == "vcf":
        if settings.input.vcf is None:
            raise SettingsError("input.vcf is required for a VCF source")
        source: VcfSource | SimulationSource = VcfSource(settings.input.vcf, settings.input.contigs)
    else:
        from .simulation import SimulationSource

        if simulation_parameters is None:
            from .simulation import simulation_config

            simulation_parameters = simulation_config(settings)
        source = SimulationSource(simulation_parameters)
    return canonical_order_source(source, reverse=reverse)
