"""The painting's copying process between consecutive bins (shared with label continuity, pedigree and phase).

Each track (homologue) of a sample copies a label: a trajectory class or BACKGROUND (S labels, BACKGROUND last). Along
the genetic map a track resets as in the shared copying process (docs/methods/genetic_map.md#cp01): across an edge of
d Morgans (between two bin centres, on the contig's map) it resets with probability rho = 1 - exp(-r d) and then copies
a label drawn from the destination law pi: BACKGROUND with the unexplained copy's mass w
(science.shared.parameters.UNEXPLAINED_COPY_MASS: a copy that no class explains, docs/methods/observation.md#ux01),
each of the C = S - 1 classes with (1 - w) / C (cp01's uniform founder draw). Per track

    P(i -> i) = 1 - rho (1 - pi_i),    P(i -> j) = rho pi_j  (j != i),

rho at least MINIMUM_SWITCH_PROBABILITY. pi is the stationary law; with pi uniform (w = 1 / S) this is the chain of
the painting before release 4.30, whose change probability theta = rho (S - 1) / S. The two tracks move
independently. r, the component's reset rate per Morgan (a pooled copying rate of its samples, not a number of
meioses), is estimated from all its samples with the panel-error chain the painting's decoder adds to anchored
labels (painting.fidelity). This label-level table is that process without the panel-error state: label
continuity's gain screen, pedigree's source chain and the family phase use it.
"""

from __future__ import annotations

import math

import numpy as np

from ...contracts.painting import PaintingTransitions
from ..shared.parameters import UNEXPLAINED_COPY_MASS
from .parameters import MINIMUM_SWITCH_PROBABILITY

def edge_morgans(centers: np.ndarray, genetic_map) -> np.ndarray:
    """float64[B - 1]: genetic distance (Morgans, on the contig's map) between consecutive bin centres."""
    centers = np.asarray(centers, dtype=np.float64)
    return np.ascontiguousarray(genetic_map.interval_morgans(centers[:-1], centers[1:]), dtype=np.float64)


def reset_probabilities(morgans: np.ndarray, rate: float) -> np.ndarray:
    """rho per edge: 1 - exp(-rate d), within [MINIMUM_SWITCH_PROBABILITY, 1 - MINIMUM_SWITCH_PROBABILITY]."""
    morgans = np.asarray(morgans, dtype=np.float64)
    return np.clip(-np.expm1(-float(rate) * morgans), MINIMUM_SWITCH_PROBABILITY, 1.0 - MINIMUM_SWITCH_PROBABILITY)


def destination_law(n_states: int, mass: float = UNEXPLAINED_COPY_MASS) -> np.ndarray:
    """float64[S]: pi, BACKGROUND (the last label) ``mass``, each of the S - 1 classes (1 - mass) / (S - 1); [1] for a
    component with BACKGROUND alone."""
    n_states = int(n_states)
    if n_states < 2:
        return np.ones(max(n_states, 0))
    law = np.full(n_states, (1.0 - float(mass)) / (n_states - 1.0))
    law[-1] = float(mass)
    return law


def track_transition(reset: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """float64[E, 2, S] C-contiguous: per edge, [0, L] the probability that a track on label L stays on it,
    1 - rho (1 - pi_L), and [1, L] the probability that a track on another label moves into L, rho pi_L."""
    reset = np.asarray(reset, dtype=np.float64)[:, None]
    destination = np.asarray(destination, dtype=np.float64)[None, :]
    out = np.empty((reset.shape[0], 2, destination.shape[1]))
    out[:, 0, :] = 1.0 - reset * (1.0 - destination)
    out[:, 1, :] = reset * destination
    return np.ascontiguousarray(out)


def switch_probabilities(morgans: np.ndarray, rate: float, n_states: int) -> np.ndarray:
    """theta per edge, the probability that a track ends on another label under a UNIFORM destination law (pi = 1 / S):
    (S - 1) / S (1 - exp(-rate d)), at least MINIMUM_SWITCH_PROBABILITY. A diagnostic of the uniform chain."""
    morgans = np.asarray(morgans, dtype=np.float64)
    if n_states < 2:
        return np.full(len(morgans), MINIMUM_SWITCH_PROBABILITY)
    reach = (n_states - 1.0) / n_states
    return np.maximum(MINIMUM_SWITCH_PROBABILITY, -reach * np.expm1(-float(rate) * morgans))


def copying_transitions(
    morgans: np.ndarray,
    n_states: int,
    rate: float,
    *,
    mass: float = UNEXPLAINED_COPY_MASS,
    error_share: float = 0.0,
    error_rate: float = 0.0,
    site_correlation: float = 0.0,
) -> PaintingTransitions:
    """The label-level transition of a component with edge distances ``morgans`` (Morgans), S = ``n_states``, the reset
    rate ``rate`` per Morgan and BACKGROUND's mass ``mass`` (the other parameters are recorded with it)."""
    return PaintingTransitions(
        n_states=int(n_states),
        reset=np.ascontiguousarray(reset_probabilities(morgans, rate)),
        destination=np.ascontiguousarray(destination_law(n_states, mass)),
        switch_rate=float(rate),
        error_share=float(error_share),
        error_rate=float(error_rate),
        site_correlation=float(site_correlation),
    )
