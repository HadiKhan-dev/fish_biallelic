"""Bind the pedigree stage to explicit, immutable parameters.

The groups below are internal model constants, documented here and in docs/reference/parameters.md.
Each live group is bound into the identity of the records it affects: ``preparation`` into prepared
factors, ``material`` into the reported material axis, and ``reverse_conventions`` into canonical tie
resolution.

Method: docs/methods/pedigree.md#inputs-and-outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ...core.parameters import require_int
from .material_parameters import MaterialParameters

# PD17. Probability of retaining each jointly called polymorphic SNP in a local
# comparison. Half weights a single difference less than repeated differences.
# This is a fixed evidence scale, independent of read depth or sequencing error.
SNP_RETENTION = 0.5


@dataclass(frozen=True)
class PreparationParameters:
    """Marker subsampling of the prepared painting components."""

    # At most this many evenly spaced selected markers per painting bin enter the prepared panel.
    markers_per_bin: int = field(default=10, metadata={
        "provenance": "PS01; select at most 10 evenly spaced markers per painting bin for pedigree preparation."})

    def __post_init__(self) -> None:
        require_int(self.markers_per_bin, "pedigree preparation markers_per_bin", low=1, exact=True)


@dataclass(frozen=True)
class PedigreeParameters:
    """Internal pedigree model and execution parameters."""

    # The run's explicit tie convention (reverses arbitrary orders); never read from the environment.
    reverse_conventions: bool = field(default=False, metadata={
        "provenance": "PD27; boolean false selects the default explicit arbitrary tie convention."})
    preparation: PreparationParameters = field(default_factory=PreparationParameters, metadata={
        "provenance": "PD27; internal marker-selection parameter group; units are declared by its fields."})
    material: MaterialParameters = field(default_factory=MaterialParameters, metadata={
        "provenance": "DESIGN_417; material units on the working map, with units declared by each field."})
