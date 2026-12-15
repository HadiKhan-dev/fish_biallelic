"""The run's material axis from the prepared layout alone.

``axis`` sums each informative component's working Morgans (Haldane coordinates of its selector switch
probabilities) in configured contig order to report total informative length and nominal 1-Morgan unit count.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..shared.material import haldane_coordinates, unit_count
from .material_parameters import MaterialParameters

__all__ = ["Layout", "MaterialAxis", "component_length", "contig_end", "axis"]


@dataclass(frozen=True)
class Layout:
    """Small prepared summary of one informative contig: its components' selector switch probabilities and the
    fallback-rate length (bp) of each boundary (PreparedComponent.selector_fallback_bp; empty for fixtures)."""

    contig: str
    selectors: tuple[np.ndarray, ...]
    fallback: tuple[np.ndarray | None, ...] = ()


@dataclass(frozen=True)
class MaterialAxis:
    """The genome axis of the informative contigs (configured order).

    offsets: genome coordinate of each contig's first scored bin; ends: the coordinate after its last component;
    morgans: U (= the last end); units: the nominal unit count of U (MaterialParameters tail rule)."""

    contigs: tuple[str, ...]
    offsets: tuple[float, ...]
    ends: tuple[float, ...]
    morgans: float
    units: int


def component_length(switch: np.ndarray, material: MaterialParameters) -> float:
    """Working Morgans of one component: its last bin's Haldane coordinate."""
    return float(haldane_coordinates(switch, material.switch_clip)[-1])


def contig_end(selectors: Sequence[np.ndarray], offset: float, material: MaterialParameters) -> float:
    """The running genome coordinate after a contig's components, starting from its ``offset``."""
    for selector in selectors:
        offset += component_length(selector, material)
    return offset


def axis(layouts: Sequence[Layout], material: MaterialParameters) -> MaterialAxis:
    """Offsets and U by one running sum over the informative contigs' components in configured order."""
    offsets, ends = [], []
    offset = 0.0
    for value in layouts:
        offsets.append(offset)
        offset = contig_end(value.selectors, offset, material)
        ends.append(offset)
    return MaterialAxis(
        tuple(v.contig for v in layouts),
        tuple(offsets),
        tuple(ends),
        float(offset),
        unit_count(float(offset), material.unit_morgans, material.tail_morgans) if layouts else 0,
    )
