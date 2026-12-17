"""Founder-refit records and explicit derived-panel storage boundary (FR units).

Released/inference alleles are stored arrays; ComponentPanel is rebuilt from the
painting record by the adapter. No refit computation, I/O or painting imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from ..core.errors import InvariantError
from .panels import ComponentPanel
from .roles import freeze_record_arrays, record_field, schema_field


class RefitMoveSource(IntEnum):
    """Provenance of one changed cell in ``ComponentRefit`` (stored as uint8)."""

    PRIMARY = 0
    YIELD_ONLY = 1
    PRIMARY_OVERRIDDEN_BY_YIELD = 2
    ARTEFACT_WITHHELD = 3


MOVE_SOURCE_NAMES = ("primary", "yield_only", "primary_overridden_by_yield", "artefact_withheld")


@dataclass(frozen=True)
class ComponentRefit:
    """Refit calls, inference snapshot and row-major changed cells.

    changed_rows holds int64 row indices.
    gain_nats holds finite primary-refit likelihood gains in nats for PRIMARY moves,
    and NaN for moves decided by the FR10 read-yield loss refit (YIELD_ONLY or
    PRIMARY_OVERRIDDEN_BY_YIELD) or the subsequent artefact guard (ARTEFACT_WITHHELD).
    move_source holds optional uint8[Q] RefitMoveSource codes aligned with changed_rows
    (None when absent in older constructed fixtures).
    yield_reversed_alleles counts primary-refit moves that FR10 reversed back to the
    component's input released call (so they do not appear in changed_rows).
    panel is a derived view reconstructed from the painted panel plus these
    released/inference arrays; it is never stored.
    yield_sites holds strictly ascending int64 component-panel column indices [A]
    passing the per-founder Quasi-Poisson read-yield F-test (FR10), and yield_rho
    holds the corresponding loss-clamped relative founder read yields float64[K, A]
    in [YIELD_RHO_FLOOR, 1.0]. Both are None when no yield-active sites exist or
    when read counts / read model were unavailable.
    """

    released: NDArray[np.int8] = record_field("call")
    inference: NDArray[np.int8] = record_field("state")
    changed_rows: NDArray[np.int64] = record_field("report")
    changed_sites: NDArray[np.int64] = record_field("report", units="site")
    gain_nats: NDArray[np.float64] = record_field("report", units="nats")
    filled: NDArray[np.bool_] = record_field("report")
    yield_sites: NDArray[np.int64] | None = record_field("state", units="site", default=None, kw_only=True)
    yield_rho: NDArray[np.float64] | None = record_field("state", default=None, kw_only=True)
    move_source: NDArray[np.uint8] | None = record_field("report", default=None, kw_only=True)
    yield_reversed_alleles: int = record_field("report", default=0, kw_only=True)
    changed_inference_alleles: int = record_field("report", default=0, kw_only=True)
    """Differences from the original inference snapshot, including withheld or newly filled cells."""

    panel: ComponentPanel | None = record_field("state", stored=False, default=None)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class SiteMiss:
    """A contig's site allele-loss rates and gated conversion/misfit class overrides (science.refit.miss): the evidence
    site indices int64[M] with a nonzero allele-loss rate, their signed rates float64[M] (m > 0 ALT loss, m < 0 REF
    loss at |m|: the direction travels with the rate) and the homozygote factor f of the observation law
    (science.shared.observation); plus optional sparse gated conversion/misfit sites int64[C], their normalized
    component weights float64[C, 1 + 2*Gc + Gm] (ordinary, ref_to_alt, alt_to_ref, misfit), the corresponding grids,
    and optional materialized override likelihoods float64[N, C, 3] for those sites. Every unlisted site keeps its raw
    law (m = 0, no override)."""

    sites: NDArray[np.int64] = record_field("state", units="site")
    rates: NDArray[np.float64] = record_field("state", units="probability")
    homozygote_factor: float = record_field("state", default=0.0)
    class_sites: NDArray[np.int64] | None = record_field("state", units="site", default=None, kw_only=True)
    class_weights: NDArray[np.float64] | None = record_field("state", units="probability", default=None, kw_only=True)
    conversion_grid: NDArray[np.float64] | None = record_field("state", units="probability", default=None, kw_only=True)
    misfit_grid: NDArray[np.float64] | None = record_field("state", units="probability", default=None, kw_only=True)
    override_sites: NDArray[np.int64] | None = record_field(
        "state",
        units="site",
        stored=False,
        default=None,
        kw_only=True,
    )
    override_gl: NDArray[np.float64] | None = record_field(
        "evidence",
        units="probability",
        stored=False,
        default=None,
        kw_only=True,
    )

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def dense(self, n_sites: int) -> np.ndarray | None:
        """float64[n_sites] signed rates on the evidence axis, or None when every rate is 0."""
        n = int(n_sites)
        if n < 0:
            raise InvariantError(f"n_sites must be nonnegative, got {n}")
        if not len(self.sites):
            return None
        sites = np.asarray(self.sites, dtype=np.int64)
        rates = np.asarray(self.rates, dtype=np.float64)
        if sites.ndim != 1 or rates.ndim != 1 or len(sites) != len(rates):
            raise InvariantError(f"SiteMiss sites {sites.shape} and rates {rates.shape} must be matching 1D arrays")
        if np.any(sites < 0) or np.any(sites >= n):
            raise InvariantError(f"SiteMiss site indices out of range [0, {n})")
        if len(sites) > 1 and len(np.unique(sites)) != len(sites):
            raise InvariantError("SiteMiss site indices must be unique")
        out = np.zeros(n, dtype=np.float64)
        out[sites] = rates
        return out

    @property
    def has_classes(self) -> bool:
        """Whether this contig has any gated non-loss (conversion or misfit) site classes."""
        return self.class_sites is not None and self.class_weights is not None and len(self.class_sites) > 0

    @property
    def has_overrides(self) -> bool:
        """Whether materialized sparse site-class likelihood overrides are attached."""
        return self.override_sites is not None and self.override_gl is not None and len(self.override_sites) > 0


@dataclass(frozen=True)
class FounderRefit:
    """One contig refit; no changes to the immutable painting or pedigree inputs."""

    schema: int = schema_field(7)
    contig: str = record_field("obs")
    sample_ids: tuple[str, ...] = record_field("obs")
    components: tuple[ComponentRefit, ...] = record_field("call")
    excluded_samples: tuple[str, ...] = record_field("state")
    # 4.21 acceptance rule (ADVICE2 sections 12 and 15.1), per carrier class (science.refit.parameters.CARRIER_CLASS_EDGES:
    # one carrier, 2, 3-4, 5-8, 9-16, 17-32, 33+): start-state called cells and those with a positive gain, the pooled
    # class's discordance coefficient (a working coefficient, not a probability of error) and penalty (+inf / NaN where
    # nothing can depart), whether the coefficient sits at a bound, changed and filled cells; and the residual
    # certificate: sites cut off by the coordinate-sweep guard, single-row moves still eligible and supported after the
    # sweeps, moves refused by support alone (the discarded repairs) and moves eligible after the fills.
    class_cells: np.ndarray | None = record_field("report", default=None, kw_only=True)
    class_positive: np.ndarray | None = record_field("report", default=None, kw_only=True)
    class_discordance: np.ndarray | None = record_field("report", default=None, kw_only=True)
    class_penalty: np.ndarray | None = record_field("report", units="nats", default=None, kw_only=True)
    class_bound: np.ndarray | None = record_field("report", default=None, kw_only=True)
    class_changed: np.ndarray | None = record_field("report", default=None, kw_only=True)
    class_filled: np.ndarray | None = record_field("report", default=None, kw_only=True)
    guard_sites: int = record_field("report", default=0, kw_only=True)
    eligible_remaining: int = record_field("report", default=0, kw_only=True)
    refused_by_support: int = record_field("report", default=0, kw_only=True)
    eligible_after_fills: int = record_field("report", default=0, kw_only=True)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    @property
    def panels(self) -> tuple[ComponentPanel, ...]:
        """Derived panels, requiring the adapter to reconstruct every component view."""
        result = []
        for component in self.components:
            if component.panel is None:
                raise InvariantError("refit panels were not reconstructed")
            result.append(component.panel)
        return tuple(result)
