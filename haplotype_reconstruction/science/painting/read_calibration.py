"""The read-state painting's two evidence strengths (PaintingParameters.read_classes > 1), both fixed.

PATH strength: PaintingParameters.path_divisor. On the four truth designs measured, path divisor 4 decoded the fewest
unmatched switch events at equal misses, and the within-window path score did not select it.

CONFIDENCE strength: PaintingParameters.confidence_divisor. It tempers the release posteriors (also those of the
repainting the pedigree reads) and family phase's confidence-weighted emissions; the pedigree's source emissions use
the path strength. Until 4.24 it was chosen per run by a held-out read score (a third of every
reference window hidden and predicted from the rest under the read model, the paired one-standard-error rule). On the
4.25 truth designs (lab425/item4) that score chose too small a divisor on every design with realistic artefacts or
foreign reads, and the variants that hide whole windows or single sites chose divisor 1 everywhere. These three
held-out read-prediction objectives reward the sharpest painting and failed as selectors for the released calls and
phase; on the long-read design measured, the divisor acted mostly through family phase's two-parent solves. The
divisor is therefore fixed from truth designs, as the path divisor is."""

from __future__ import annotations

__all__ = ["path_divisor", "confidence_divisor"]


def path_divisor(config) -> float:
    """The path strength's full-reference-window divisor of the read-state painting: PaintingParameters.path_divisor."""
    return float(config.path_divisor)


def confidence_divisor(config) -> float:
    """The confidence strength's full-reference-window divisor of the read-state painting:
    PaintingParameters.confidence_divisor."""
    return float(config.confidence_divisor)
