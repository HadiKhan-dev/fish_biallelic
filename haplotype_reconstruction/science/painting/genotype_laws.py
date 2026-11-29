"""Dosage laws projected from the copying chain's emission-label pair posterior."""

import numpy as np
from numba import prange, types

from ...core.kernels import bounded_team, kernel

_F3 = types.Array(types.float64, 3, "C")
_F2 = types.Array(types.float64, 2, "C")
_I1 = types.Array(types.int64, 1, "C")
_OUT = types.Array(types.float32, 3, "C")


@kernel(overloads=((_F3, _I1, _F2, _OUT),), parallel=True, nogil=True, cache=True)
def _dosage_laws(masses, site_bin, probabilities, out):
    for n in prange(len(out)):
        for s in range(len(site_bin)):
            b = site_bin[s]
            ref, alt, total = 0.0, 0.0, 0.0
            for first in range(len(probabilities)):
                x = probabilities[first, s]
                for second in range(len(probabilities)):
                    y = probabilities[second, s]
                    w = masses[n, first * len(probabilities) + second, b]
                    total += w
                    ref += w * (1.0 - x) * (1.0 - y)
                    alt += w * x * y
            out[n, s, 0] = ref / total
            out[n, s, 1] = alt / total


def dosage_laws(masses, site_bin, probabilities):
    """Store the two homozygote probabilities for every sample and selected site."""
    out = np.empty((len(masses), len(site_bin), 2), dtype=np.float32)
    with bounded_team(len(masses)):
        _dosage_laws(
            np.ascontiguousarray(masses), np.ascontiguousarray(site_bin, dtype=np.int64),
            np.ascontiguousarray(probabilities), out,
        )
    return out
