"""Bind the pedigree stage to explicit, immutable parameters.

The groups below are internal model constants, documented here and in docs/reference/parameters.md.
Each live group is bound into the identity of the records it affects: ``preparation`` into prepared
factors, ``material`` into the reported material axis, and ``reverse_conventions`` into canonical tie
resolution.

Method: docs/methods/pedigree.md#inputs-and-outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ...core.errors import SettingsError
from .material_parameters import MaterialParameters


@dataclass(frozen=True)
class PreparationParameters:
    """Marker subsampling of the prepared painting components."""

    # At most this many evenly spaced selected markers per painting bin enter the prepared panel.
    markers_per_bin: int = field(
        default=10,
        metadata={
            "provenance": "PS01; select at most 10 evenly spaced markers per painting bin for pedigree preparation.",
        },
    )

    def __post_init__(self) -> None:
        if (
            isinstance(self.markers_per_bin, bool)
            or not isinstance(self.markers_per_bin, int)
            or self.markers_per_bin < 1
        ):
            raise SettingsError("pedigree preparation markers_per_bin must be a positive integer")


@dataclass(frozen=True)
class PedigreeParameters:
    """Internal pedigree model and execution parameters."""

    # The run's explicit tie convention (reverses arbitrary orders); never read from the environment.
    reverse_conventions: bool = field(
        default=False,
        metadata={
            "provenance": "PD27; boolean false selects the default explicit arbitrary tie convention.",
        },
    )
    preparation: PreparationParameters = field(
        default_factory=PreparationParameters,
        metadata={
            "provenance": (
                "PD27; internal marker-selection parameter group; units are declared by its fields."
            ),
        },
    )
    material: MaterialParameters = field(
        default_factory=MaterialParameters,
        metadata={"provenance": "DESIGN_417; material units on the working map, with units declared by each field."},
    )
