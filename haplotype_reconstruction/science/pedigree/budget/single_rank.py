"""Direct rank for one named and one unsampled parent before the source reuse penalty."""

import math

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS


@kernel(overloads=OVERLOADS["single_rank.rank"], cache=True, nogil=True)
def rank(v, h, joint, overlap, exposed, ratio):
    donor = (-math.expm1(-v[88] / 4.0)) ** 1.5
    direction = 1.0 / (1.0 + math.exp(min(700.0, 1.5 - v[87] - v[98])))
    margin = math.sqrt(max(0.0, v[93] - v[96]))
    fit = math.exp(-40.0 * max(v[80], 1.5 * v[81])) * v[82] ** 2
    novelty = (-math.expm1(-v[85] - 0.75)) * math.exp(-0.4 * v[86])
    intervening = 1.0 / (1.0 + (ratio / 3.0) ** 4)
    context = (-math.expm1(-6.0 * v[25])) * math.exp(-35.0 * v[32]) * max(0.0, 1.0 - v[30] ** 3)
    diversity = (-math.expm1(-6.0 * exposed)) * v[28]
    opportunity = -math.expm1(-h * overlap / 2.0)
    absence = (-math.expm1(-joint / 0.04)) * (-math.expm1(-1.5 * joint / (0.04 + v[1])))
    return donor * direction * margin * fit * novelty * intervening * context * diversity * opportunity * absence
