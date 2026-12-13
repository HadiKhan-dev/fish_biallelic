"""Direct rank for one named and one unsampled parent before the source reuse penalty."""

import math

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    X_PAIR_GAP,
    X_PANEL_ERROR,
    X_PANEL_HET,
    X_PANEL_MASS,
    X_PANEL_UNEXPLAINED,
    X_SINGLE_CHANGE_DIFF,
    X_SINGLE_CHANGES,
    X_SINGLE_COVERAGE,
    X_SINGLE_ERROR,
    X_SINGLE_EXCHANGE_DIFF,
    X_SINGLE_EXCHANGES,
    X_SINGLE_REV_EXCHANGES,
    X_SINGLE_RUNNER,
    X_SINGLE_SCORE,
    X_SINGLE_TRACT,
)


@kernel(overloads=OVERLOADS["single_rank.rank"], cache=True, nogil=True)
def rank(v, h, joint, overlap, exposed, ratio):
    donor = (-math.expm1(-v[X_SINGLE_CHANGES] / 4.0)) ** 1.5
    direction = 1.0 / (1.0 + math.exp(min(700.0, 1.5 - v[X_SINGLE_CHANGE_DIFF] - v[X_SINGLE_EXCHANGE_DIFF])))
    margin = math.sqrt(max(0.0, v[X_SINGLE_SCORE] - v[X_SINGLE_RUNNER]))
    fit = math.exp(-40.0 * max(v[X_SINGLE_ERROR], 1.5 * v[X_SINGLE_TRACT])) * v[X_SINGLE_COVERAGE] ** 2
    novelty = (-math.expm1(-v[X_SINGLE_EXCHANGES] - 0.75)) * math.exp(-0.4 * v[X_SINGLE_REV_EXCHANGES])
    intervening = 1.0 / (1.0 + (ratio / 3.0) ** 4)
    context = (
        (-math.expm1(-6.0 * v[X_PANEL_MASS]))
        * math.exp(-35.0 * v[X_PANEL_ERROR])
        * max(0.0, 1.0 - v[X_PANEL_UNEXPLAINED] ** 3)
    )
    diversity = (-math.expm1(-6.0 * exposed)) * v[X_PANEL_HET]
    opportunity = -math.expm1(-h * overlap / 2.0)
    absence = (-math.expm1(-joint / 0.04)) * (-math.expm1(-1.5 * joint / (0.04 + v[X_PAIR_GAP])))
    return donor * direction * margin * fit * novelty * intervening * context * diversity * opportunity * absence
