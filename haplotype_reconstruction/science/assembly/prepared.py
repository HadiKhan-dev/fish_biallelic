"""The prepared panels that assembly starts from: local selection's panels as released.

Until 4.31 a completion step filled unknown founder alleles before assembly (a cross-fitted carrier EM, whole-bin
leave-out "cavity" fills, boundary links between blocks and an occupancy gate that released the fills of demonstrably
occupied rows). 4.32 removed it (model audit, section F). Its fill posterior was not calibrated: on known truth, fills
it called at a posterior of at least 0.999 were wrong 0.5 to 46 % of the time where the gate released them and 17 to
55 % where the gate withheld them (four simulated designs), far above the error budget of a released call
(science.shared.parameters.RELEASE_ERROR); a wrong fill typically copied another founder of the panel. The gate's
seven thresholds and the links' three costs did not make the fills sound. Releasing no fill left founder allele
errors, sample genotypes, phase and parent edges unchanged on four designs (lab432 arm n). An allele local selection
left unknown stays unknown into assembly; the founder refit fills it later from the painted carriers when its
posterior reaches the budget (science.refit).

Owns the prepared-panel boundary (U03). Must not read files, clocks or environment.
Method: docs/methods/assembly.md#prepared-panels.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...contracts.panels import LocalPanel, PreparedPanel


def prepare_panels(panels: Sequence[LocalPanel]) -> tuple[PreparedPanel, ...]:
    """Each block's PreparedPanel: ``released`` = local selection's calls; ``inference`` = the same calls with the
    not-kept sites unknown (every likelihood of assembly, founder refinement and painting reads it); the ALT
    probabilities and supporters as local selection released them. Inputs are not mutated; outputs are new arrays."""
    prepared = []
    for panel in panels:
        released = np.array(panel.calls, dtype=np.int8)
        inference = released.copy()
        inference[:, ~np.asarray(panel.kept, dtype=bool)] = -1
        prepared.append(
            PreparedPanel(
                block=int(panel.block),
                site_start=int(panel.site_start),
                positions=panel.positions,
                kept=panel.kept,
                released=released,
                inference=inference,
                alt_probability=np.array(panel.alt_probability, dtype=np.float64),
                support=panel.support,
            )
        )
    return tuple(prepared)


__all__ = ["prepare_panels"]
