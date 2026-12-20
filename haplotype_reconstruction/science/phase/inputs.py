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


def _state_allele_probs(states, panel_inference, n_states):
    """(p_ref, p_alt) float64 [S, Lc]: continuous row-weighted allele probabilities per painting state (D10-06).

    For each class ``c`` with member founder rows ``rows``, ``p_ref[c]`` and ``p_alt[c]`` are the fractions of rows
    carrying allele 0 and allele 1 respectively (uncalled rows contribute to neither, so ``p_ref + p_alt <= 1``;
    BACKGROUND has ``(0, 0)``). Exact 0/1 REF/ALT swap equivariance and identical to ``_state_alleles`` for all
    singleton and unanimous classes.
    """
    n_sites = panel_inference.shape[1]
    p_ref = np.zeros((n_states, n_sites), dtype=np.float64)
    p_alt = np.zeros((n_states, n_sites), dtype=np.float64)
    for c, rows in enumerate(states.classes):
        rows = list(rows)
        if len(rows) == 1:
            al = panel_inference[rows[0]]
            p_ref[c] = (al == 0).astype(np.float64)
            p_alt[c] = (al == 1).astype(np.float64)
        elif rows:
            sub = panel_inference[rows]
            inv_r = 1.0 / float(len(rows))
            p_ref[c] = (sub == 0).sum(axis=0, dtype=np.float64) * inv_r
            p_alt[c] = (sub == 1).sum(axis=0, dtype=np.float64) * inv_r
    return p_ref, p_alt


def _state_alleles_and_mixture_floor(states, panel_inference, n_states):
    """(alleles int8 [S, Lc], mix_flip float64 [S, Lc]) for continuous pooled-class allele uncertainty (D10-06).

    For singleton or unanimous classes, returns exact ``(allele, 0.0)`` identical to ``_state_alleles``. For
    non-unanimous pooled classes with strict majority ``n0 != n1``, returns the majority allele together with
    ``mix_flip = (n_minority + 0.5 * n_unknown) / R`` so downstream flip probabilities reflect the exact row
    mixture continuously without collapsing the entire class to unknown (-1). Exact ties (``n0 == n1``) remain -1
    for exact 0/1 REF/ALT swap equivariance.
    """
    n_sites = panel_inference.shape[1]
    alleles = np.full((n_states, n_sites), -1, dtype=np.int8)
    mix_flip = np.zeros((n_states, n_sites), dtype=np.float64)
    for c, rows in enumerate(states.classes):
        rows = list(rows)
        if len(rows) == 1:
            al = panel_inference[rows[0]]
            alleles[c] = np.where(al >= 0, al, -1).astype(np.int8)
        elif rows:
            sub = panel_inference[rows]
            r_tot = float(len(rows))
            n0 = (sub == 0).sum(axis=0, dtype=np.int64)
            n1 = (sub == 1).sum(axis=0, dtype=np.int64)
            n_unk = len(rows) - n0 - n1
            maj0 = n0 > n1
            maj1 = n1 > n0
            alleles[c] = np.where(maj0, np.int8(0), np.where(maj1, np.int8(1), np.int8(-1)))
            mix_flip[c] = np.where(
                maj0,
                (n1 + 0.5 * n_unk) / r_tot,
                np.where(maj1, (n0 + 0.5 * n_unk) / r_tot, 0.0),
            )
    return alleles, mix_flip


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
