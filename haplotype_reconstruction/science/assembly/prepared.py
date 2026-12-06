"""The prepared panels that assembly starts from: local selection's panels, read from their posterior at the release
level without the supporter rule.

Local selection releases an allele when its posterior reaches the release level (PathReleaseParameters.
min_call_probability) AND enough carriers support it (min_supporters, or a context witness). Assembly reads each
allele of a local panel from the posterior local selection stored (LocalPanel.alt_probability, the fitted path model's
one-bit conditional posterior) at the same level, and the supporter rule is not applied (``read_alleles``): ALT when
P(ALT) reaches the level, REF when P(REF) does, unknown otherwise. The level is the release's own declared setting,
passed in; nothing is declared here.

Why the supporter rule is left out of what assembly reads: a cell with a confident posterior and a single carrier is
informative for linking, and treating it as unknown costs links where few samples carry a founder. On known truth
(the 236 wrong-link events of 30 simulated designs) the refinement objective prefers the repair of 14 events with the
released calls and of 44 with perfect alleles; of the 30 events that only perfect alleles turn, 15 turn when the
withheld cells alone are filled. Reading the withheld cells whose posterior reaches the level gives 17 of 110 events
against 11 (12 designs) with none lost and no planted error preferred, and a replay of the last refinement on 24
chromosomes with this reading leaves 34,030 founder allele errors against 35,357 with no chromosome-scale change.

A reading at the three levels the emission codes have (REF / unknown / ALT, so a call from posterior 3/4) was built
and rejected: it adds the cells of confidence 0.75 to 0.85, whose posterior is overconfident (about 29 % wrong), and
with them the search took exchanges that no other reading took (one chromosome of 8,066 errors went to 37,382 in the
replay and to 37,061 in a whole run; another gained 10,112 errors with long phase switches 6 to 13; a shared test run
went from 387 to 502 founder errors and misses). An emission that integrates over the posterior (five allele levels)
prefers the same repairs as this reading at 1.0 to 1.3 times the kernel cost and was not built.

The released calls stay what local selection released (``PreparedPanel.released``): they are what the stages after
assembly read (contracts.panels.materialise_released: the painting, the context refit, the founder refit, the pedigree
and the phase read the released calls of the rows the final assembly linked) and what is published.

Until 4.31 a completion step filled unknown founder alleles before assembly (a cross-fitted carrier EM, whole-bin
leave-out "cavity" fills, boundary links between blocks and an occupancy gate that released the fills of demonstrably
occupied rows). 4.32 removed it (model audit, section F). Its fill posterior was not calibrated: on known truth, fills
it called at a posterior of at least 0.999 were wrong 0.5 to 46 % of the time where the gate released them and 17 to
55 % where the gate withheld them (four simulated designs), far above the error budget of a released call
(science.shared.parameters.RELEASE_ERROR); a wrong fill typically copied another founder of the panel. The gate's
seven thresholds and the links' three costs did not make the fills sound. Releasing no fill left founder allele
errors, sample genotypes, phase and parent edges unchanged on four designs (lab432 arm n). No allele is estimated
here: the reading uses only the posterior local selection stored; the founder refit fills an allele later from the
painted carriers when its posterior reaches the budget (science.refit).

Owns the prepared-panel boundary (U03). Must not read files, clocks or environment.
Method: docs/methods/assembly.md#prepared-panels.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ...contracts.panels import LocalPanel, PreparedPanel


def read_alleles(alt_probability: ArrayLike, kept: ArrayLike, release_level: float) -> NDArray[np.int8]:
    """int8[R, L]: the allele assembly reads for every cell of a local panel (0, 1, or -1 = unknown).

    alt_probability: float[R, L] posterior P(ALT) of each founder allele; kept: bool[L] discovery sites;
    release_level: the posterior at which local selection releases an allele (its min_call_probability). A cell is
    ALT when P(ALT) >= release_level, REF when 1 - P(ALT) >= release_level, unknown otherwise and at every not-kept
    site. No supporter count enters. The rule is unchanged by exchanging REF and ALT (p -> 1 - p exchanges the two
    calls); a posterior exactly at the level is a call, as in the release."""
    probability = np.asarray(alt_probability, dtype=np.float64)
    level = float(release_level)
    if not 0.5 < level <= 1.0:
        raise ValueError("the release level of a founder allele lies in (1/2, 1]")
    alleles = np.full(probability.shape, -1, dtype=np.int8)
    alleles[1.0 - probability >= level] = 0
    alleles[probability >= level] = 1
    alleles[:, ~np.asarray(kept, dtype=bool)] = -1
    return alleles


def prepare_panels(panels: Sequence[LocalPanel], release_level: float) -> tuple[PreparedPanel, ...]:
    """Each block's PreparedPanel: ``released`` = local selection's calls (what the later stages read and what is
    published); ``inference`` = ``read_alleles`` of local selection's posterior at ``release_level`` (what every
    likelihood of assembly and founder refinement reads, and the count rule's row geometry); the ALT probabilities
    and supporters as local selection stored them. Inputs are not mutated; outputs are new arrays."""
    prepared = []
    for panel in panels:
        prepared.append(
            PreparedPanel(
                block=int(panel.block),
                site_start=int(panel.site_start),
                positions=panel.positions,
                kept=panel.kept,
                released=np.array(panel.calls, dtype=np.int8),
                inference=read_alleles(panel.alt_probability, panel.kept, release_level),
                alt_probability=np.array(panel.alt_probability, dtype=np.float64),
                support=panel.support,
            )
        )
    return tuple(prepared)


__all__ = ["prepare_panels", "read_alleles"]
