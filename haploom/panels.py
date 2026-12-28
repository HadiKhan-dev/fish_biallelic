"""Combination of supplied hypotheses shared by all observations."""

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PanelSupport:
    """Normalized masses and joint log likelihoods in panel order, None for impossible evidence."""

    panel_probability: tuple[float, ...]
    panel_log_likelihood: tuple[float | None, ...]


def panel_support(
    scores: Sequence[float], prior: Sequence[float], residuals: Sequence[float] | None = None,
) -> PanelSupport:
    """Normalize once after each panel has accounted for the whole observation."""
    if not len(scores) or len(scores) != len(prior):
        raise ValueError("supply one prior mass for each of at least one panel")
    if any(x < 0 or not math.isfinite(x) for x in prior) or not any(prior):
        raise ValueError("prior masses must be finite, nonnegative and not all zero")

    # The rounding residual itself can have a large common offset. Center
    # both parts on the same possible panel before applying prior odds.
    reference = max((i for i, mass in enumerate(prior) if mass), key=scores.__getitem__)
    peak = scores[reference]
    if peak == -math.inf:
        raise ValueError("observations are impossible under every panel with positive prior mass")
    if residuals is None:
        residuals = (0.0,) * len(scores)
    logs = [
        math.fsum((score - peak, residual, -residuals[reference], math.log(mass))) if mass else -math.inf
        for score, residual, mass in zip(scores, residuals, prior, strict=True)
    ]
    highest = max(logs)
    weights = [math.exp(w - highest) for w in logs]
    total = math.fsum(weights)
    return PanelSupport(
        tuple(w / total for w in weights),
        tuple(None if score == -math.inf else score for score in scores),
    )
