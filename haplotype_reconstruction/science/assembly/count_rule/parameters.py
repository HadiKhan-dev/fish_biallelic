"""Settings of the pipeline's one founder-count rule (the assembly join and founder refinement).

Owns: count-rule values, units and rationale.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj30.
Invariant: every eligible count hypothesis is refitted on its natural founder domain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ....core.parameters import state_float as _SF
from ....core.parameters import state_int as _SI


@dataclass(frozen=True)
class CountRuleParameters:
    """Settings of the path-code count rule, shared by the join and founder refinement (the rule itself has no
    declared constant: criterion.FounderCode).

    bootstrap_level: the analytic Bayesian bootstrap behind the ambiguity band of a
        count decision (joint quantiles with an omission guard on the lower endpoint). A call is ambiguous when the band
        contains zero in its interior. The point decision stands either way.
    shadow_combinations: evaluate a complete nearest-row sequence-shadow family up to this
        many configurations when the total test passes. Larger families with a passing
        total evaluate a bounded subset including the incumbent and record count_unverified.
        The higher-level continuation allowance is separate.
    """

    bootstrap_level: float = field(default=0.95, metadata={**_SF, "units": "probability",
        "provenance": "Central probability of the joint count-margin interval before the carrier-omission guard."})
    shadow_combinations: int = field(default=2048, metadata={**_SI, "units": "configurations", "provenance": (
        "A passing total uses every nearest-row shadow up to the configured budget. Larger families "
        "use a bounded subset including the incumbent and are flagged as unverified.")})


# Diagnostic sample ranks of a count test.
TOP_SAMPLES = 5
# AJ23: cost-only number of distinct path-set birth-bound caches.
BIRTH_SETS = 4


__all__ = ["CountRuleParameters", "TOP_SAMPLES", "BIRTH_SETS"]
