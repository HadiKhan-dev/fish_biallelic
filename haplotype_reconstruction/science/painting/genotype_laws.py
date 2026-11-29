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
    # The emission model's genotype law of an emission-label pair (painting.emissions._pair_bin_score): the two
    # homologues of one class share one latent allele (REF/REF 1 - x, ALT/ALT x), BACKGROUND (the last label) and
    # two different labels draw independently. At a called allele (x = 0 or 1) both forms are the same numbers.
    labels = len(probabilities)
    for n in prange(len(out)):
        for s in range(len(site_bin)):
            b = site_bin[s]
            ref, alt, total = 0.0, 0.0, 0.0
            for first in range(labels):
                x = probabilities[first, s]
                for second in range(labels):
                    y = probabilities[second, s]
                    w = masses[n, first * labels + second, b]
                    total += w
                    if first == second and first < labels - 1:
                        ref += w * (1.0 - x)
                        alt += w * x
                    else:
                        ref += w * (1.0 - x) * (1.0 - y)
                        alt += w * x * y
            out[n, s, 0] = ref / total
            out[n, s, 1] = alt / total


def dosage_laws(masses, site_bin, probabilities):
    """Store the two homozygote probabilities for every sample and selected site: the emission-label pair masses
    ``masses`` [N, S * S, B] averaged over each pair's genotype law under the painting's emission model (a repeated
    class shares one allele), ``probabilities`` [S, L] the labels' ALT probabilities with BACKGROUND last."""
    out = np.empty((len(masses), len(site_bin), 2), dtype=np.float32)
    with bounded_team(len(masses)):
        _dosage_laws(
            np.ascontiguousarray(masses), np.ascontiguousarray(site_bin, dtype=np.int64),
            np.ascontiguousarray(probabilities), out,
        )
    return out
