"""Build component rates and refit-state alleles (FP02, FP13)."""

import numpy as np

from ...contracts.phase import PhaseMap, PhasePainting, PhaseRates
from ..shared.recombination import haldane_fraction
from .parameters import (
    LABEL_SWITCH_MINIMUM,
    MEIOSIS_SWITCH_MINIMUM,
    NOT_COPY_TRANSITION_MINIMUM,
    PhaseParameters,
)


def _state_alleles(states, panel_inference, n_states):
    """int8 [S, Lc]: each painting state's allele at every panel site: the common refit allele of its rows (all
    called and agreeing), else -1; BACKGROUND -1."""
    out = np.full((n_states, panel_inference.shape[1]), -1, dtype=np.int8)
    for c, rows in enumerate(states.classes):
        rows = list(rows)
        allele = panel_inference[rows[0]].astype(np.int16)
        ok = allele >= 0
        for r in rows[1:]:
            ok &= panel_inference[r] == allele
        out[c] = np.where(ok, allele, -1)
    return out


def edge_rates(painted: PhasePainting, genetic_map: PhaseMap, config: PhaseParameters) -> PhaseRates:
    """(reset, theta_m, alpha, beta, destination) per bin edge: the painting's per-track reset probability and its
    destination law (painting.transitions), the Haldane meiosis switch between bin centres (1/2 across protected
    intervals), and the not-a-copy entry and exit."""
    centres = np.asarray(painted.bins.centers, dtype=np.float64)
    dbp = np.diff(centres)
    reset = np.clip(np.asarray(painted.transitions.reset, dtype=np.float64), LABEL_SWITCH_MINIMUM, 1.0)
    destination = np.ascontiguousarray(painted.transitions.destination, dtype=np.float64)
    morgans = np.asarray(genetic_map.distance_morgans, dtype=np.float64)
    theta_m = np.clip(haldane_fraction(morgans), MEIOSIS_SWITCH_MINIMUM, 0.5)
    for start, end in genetic_map.protected:  # transmission resets at order breakpoints
        theta_m[(centres[1:] >= start) & (centres[:-1] <= end)] = 0.5
    # A linked homologue that is locally not its parent's is a painting failure (science.shared.parameters): the
    # same continuous-time two-state process as the pedigree's relationship model, on the working map. Entry rate
    # lambda per Morgan, exit rate mu = 1 / length; across d Morgans the exact transition is
    # P(copy -> not) = p z, P(not -> copy) = (1 - p) z with p = lambda / (lambda + mu) the stationary share and
    # z = 1 - exp(-(lambda + mu) d), so every edge keeps the stationary law and gaps compose. z is floored (a zero
    # distance is then almost the identity, with finite log weights).
    lam = float(config.failure_rate)
    mu = 1.0 / float(config.failure_length)
    share = lam / (lam + mu)
    z = np.maximum(-np.expm1(-(lam + mu) * morgans), NOT_COPY_TRANSITION_MINIMUM)
    alpha = share * z
    # (1 - share) z rounds to 1 only for a failure rate many orders below any supported value; the largest double
    # below 1 keeps the not-a-copy stay log finite there (log of the smallest representable stay)
    beta = np.minimum((1.0 - share) * z, np.nextafter(1.0, 0.0))
    return PhaseRates(reset, theta_m, alpha, beta, destination)


__all__ = ["edge_rates"]
