"""Build component rates and refit-state alleles (FP02, FP13)."""

from __future__ import annotations

from collections.abc import Sequence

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


def index_protected(
    protected: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]]:
    """Merge closed protected intervals ``[start, end]`` for O(log P) overlap queries.

    Returns ``(starts, ends, inverted)`` where ``starts`` and ``ends`` are strictly ascending disjoint closed
    intervals (``start <= end``) and ``inverted`` preserves any literal ``start > end`` pairs verbatim.
    """
    if not protected:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, ()
    valid: list[tuple[float, float]] = []
    inverted: list[tuple[float, float]] = []
    for start, end in protected:
        s, e = float(start), float(end)
        if s <= e:
            valid.append((s, e))
        else:
            inverted.append((s, e))
    if not valid:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, tuple(inverted)
    valid.sort()
    m_starts = [valid[0][0]]
    m_ends = [valid[0][1]]
    for s, e in valid[1:]:
        if s <= m_ends[-1]:
            if e > m_ends[-1]:
                m_ends[-1] = e
        else:
            m_starts.append(s)
            m_ends.append(e)
    return np.asarray(m_starts, dtype=np.float64), np.asarray(m_ends, dtype=np.float64), tuple(inverted)


def interval_hits_protected(
    left_bp: float,
    right_bp: float,
    protected_index: tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]],
) -> bool:
    """Return True iff closed interval ``[left_bp, right_bp]`` meets any indexed protected interval."""
    starts, ends, inverted = protected_index
    if len(starts):
        k = int(np.searchsorted(ends, left_bp, side="left"))
        if k < len(starts) and starts[k] <= right_bp:
            return True
    for start, end in inverted:
        if right_bp >= start and left_bp <= end:
            return True
    return False


def apply_protected_edges(
    rates: np.ndarray,
    coords: np.ndarray,
    protected_index: tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]],
) -> None:
    """Set ``rates[e] = 0.5`` in place wherever closed edge ``[coords[e], coords[e + 1]]`` meets a protected interval."""
    if len(rates) == 0:
        return
    starts, ends, inverted = protected_index
    if len(starts):
        lefts = coords[:-1]
        rights = coords[1:]
        idx = np.searchsorted(ends, lefts, side="left")
        hit = np.flatnonzero(idx < len(starts))
        if len(hit):
            rates[hit[starts[idx[hit]] <= rights[hit]]] = 0.5
    for start, end in inverted:
        rates[(coords[1:] >= start) & (coords[:-1] <= end)] = 0.5


def edge_rates(painted: PhasePainting, genetic_map: PhaseMap, config: PhaseParameters) -> PhaseRates:
    """(reset, theta_m, alpha, beta, destination) per bin edge: the painting's per-track reset probability and its
    destination law (painting.transitions), the Haldane meiosis switch between bin centres (1/2 across protected
    intervals), and the not-a-copy entry and exit."""
    centres = np.asarray(painted.bins.centers, dtype=np.float64)
    reset = np.clip(np.asarray(painted.transitions.reset, dtype=np.float64), LABEL_SWITCH_MINIMUM, 1.0)
    destination = np.ascontiguousarray(painted.transitions.destination, dtype=np.float64)
    morgans = np.asarray(genetic_map.distance_morgans, dtype=np.float64)
    theta_m = np.clip(haldane_fraction(morgans), MEIOSIS_SWITCH_MINIMUM, 0.5)
    if genetic_map.protected:  # transmission resets at order breakpoints
        apply_protected_edges(theta_m, centres, index_protected(genetic_map.protected))
    # A linked homologue that is locally not its parent's is a painting failure (science.shared.parameters): a
    # continuous-time two-state process on the working map. Entry rate
    # lambda per Morgan, exit rate mu = 1 / length; across d Morgans the exact transition is
    # P(copy -> not) = p z, P(not -> copy) = (1 - p) z with p = lambda / (lambda + mu) the stationary share and
    # z = 1 - exp(-(lambda + mu) d), so every edge keeps the stationary law and gaps compose. z is floored (a zero
    # distance is then almost the identity, with finite log weights).
    lam = float(config.failure_rate)
    mu = 1.0 / float(config.failure_length)
    share = lam / (lam + mu)
    z = np.maximum(-np.expm1(-(lam + mu) * morgans), NOT_COPY_TRANSITION_MINIMUM)
    # Clamp both transition probabilities below 1 so stay logs log(1 - alpha) and log(1 - beta) remain finite even
    # at extreme failure rates / map distances.
    alpha = np.minimum(share * z, np.nextafter(1.0, 0.0))
    beta = np.minimum((1.0 - share) * z, np.nextafter(1.0, 0.0))
    return PhaseRates(reset, theta_m, alpha, beta, destination)


__all__ = ["edge_rates"]
