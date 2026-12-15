"""Material unit parameters on the working genetic map."""

from __future__ import annotations

from dataclasses import dataclass, field

from ...core.errors import SettingsError


@dataclass(frozen=True)
class MaterialParameters:
    """Material units on the working map.

    The prepared-panel release uses unit and tail lengths to report nominal units; it never uses
    material cut-offs to select a parent, determine an observed count, or withhold an answer.
    """

    unit_morgans: float = field(
        default=1.0,
        metadata={
            "units": "Morgan",
            "provenance": (
                "DESIGN_417 D1; one unit per working Morgan, about one meiosis's correlation length (Haldane "
                "exp(-2d) = 0.14 at 1 M); adjacent 1-M units correlate 0.12-0.22 for relatives on one chromosome, "
                "lag 2 at most 0.04 (CALIB2 section 5)."
            ),
        },
    )
    tail_morgans: float = field(
        default=0.5,
        metadata={
            "units": "Morgan",
            "provenance": (
                "DESIGN_4154 A2 / DESIGN_417 D1; a final piece shorter than half a unit joins the unit before it."
            ),
        },
    )
    switch_clip: float = field(
        default=0.499999,
        metadata={
            "units": "probability",
            "provenance": "DESIGN_4154 A2; switch probabilities are clipped below 1/2 before the Haldane distance.",
        },
    )

    def __post_init__(self) -> None:
        if not 0 < self.tail_morgans <= self.unit_morgans:
            raise SettingsError("pedigree material tail must lie in (0, unit]")
        if not 0 < self.switch_clip < 0.5:
            raise SettingsError("pedigree material switch clip must lie in (0, 0.5)")
