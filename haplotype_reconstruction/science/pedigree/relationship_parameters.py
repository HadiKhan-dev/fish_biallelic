"""Parameters for painting-based pedigree relationship evidence."""

from __future__ import annotations
from ..shared.parameters import RELEASE_LOG_ODDS

from dataclasses import dataclass, field

from ...core.errors import SettingsError


@dataclass(frozen=True)
class RelationshipParameters:
    """Painting relationship process and score (PD28).

    isolated_error scales chance-infeasibility per known bin, withholding_score in nats, reference_triples and
    sibship_check_partners counts. The guard's witness prior has no parameter: it is estimated per run from the
    guard's own family checks (PD23, science.pedigree.sibship).
    """

    isolated_error: float = field(
        default=1e-3,
        metadata={
            "units": "probability/bin",
            "provenance": (
                "PD28; scale 1-q per bin; at most 0.03% wrong bins; no uninformative-bin penalty. 4.21 (ADVICE2 "
                "11.1): the FLOOR of the per-unit, per-bin error min(1/2, max(0.001, sum of the members' u)), u the "
                "reference painting's probability that a member's released pair is wrong. Since 4.35 the PAIR units "
                "read the run's own floor, (x + 1/2) / (sum(1 - q) + 1 / (2 d)) over the pairs the neutral fit links "
                "(science.pedigree.allowances; 3e-6 to 1.3e-3 on the validation designs); this declared value stays "
                "the floor of the TRIO units and of every unit of a run that links no pair. Across 6 simulated "
                "designs true full-sib trio error spans 0 (bc8) and 2.85e-6 (tc3) to 6.17e-3 (adq); every label-free "
                "estimator fails 2x truth calibration on at least one design (pair_error misses by up to 20x: 0.05x "
                "on famhsd, 3.31x on f3c2; strongest trio candidate fam_FEAS@1e-2 hits 3.01x on tc3, 0.50x on f3c2 "
                "with 24% non-sib contamination, 0/6 true trios on bc8, and truncates the top 17% of true trios on "
                "adq). Keeping 1e-3 has zero decision impact (0/60 baseline and 0/98 post-fix withheld on adq, 0/0 "
                "false on f3c2)."
            ),
        },
    )
    withholding_score: float = field(
        default=RELEASE_LOG_ODDS,
        metadata={
            "units": "nats",
            "provenance": (
                "The release budget as log odds. The former cutoffs were 10 nats for the map-scale guard "
                "and ln 1000 for sibling withholding."
            ),
        },
    )
    sibship_check_partners: int = field(
        default=16,
        metadata={
            "units": "count",
            "provenance": "PD28; bounded ring check; 8 and 16 partners match all-partner validation scores.",
        },
    )
    reference_triples: int = field(
        default=400,
        metadata={
            "units": "count",
            "provenance": "PD28; 400 reference triples give about 0.02 sampling error in bin infeasibility.",
        },
    )

    def __post_init__(self) -> None:
        import math

        if not 0 < self.isolated_error < 1:
            raise SettingsError("pedigree relationship isolated_error must lie in (0, 1)")
        if not math.isfinite(self.withholding_score) or self.withholding_score <= 0:
            raise SettingsError("pedigree relationship withholding_score must be finite and positive")
        if (
            isinstance(self.sibship_check_partners, bool)
            or not isinstance(self.sibship_check_partners, int)
            or self.sibship_check_partners < 1
        ):
            raise SettingsError("pedigree relationship sibship_check_partners must be a positive integer")
        if (
            isinstance(self.reference_triples, bool)
            or not isinstance(self.reference_triples, int)
            or self.reference_triples < 1
        ):
            raise SettingsError("pedigree relationship reference_triples must be a positive integer")
