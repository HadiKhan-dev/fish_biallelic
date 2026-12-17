"""Matched linked-meiosis trial populations at changing parental trajectories."""

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.junctions import JunctionInputs, PhaseParameters, junction_candidates

pytestmark = pytest.mark.method_unit("fp10")


@pytest.mark.parametrize("nswitch", [3, 8])
@pytest.mark.parametrize("reverse", [False, True])
def test_cross_flank_trial_denominator(nswitch, reverse):
    # Pair {0,1} can be reached only by switching. 3 of 100 at p=.005 is plausible, 8 is not.
    x = np.full((101, 2, 2), 4, dtype=np.int64)
    x[0] = [[0, 3], [2, 1]]
    x[1:, 0, :] = [0, 3]
    x[1:nswitch+1, 0, 1] = 1
    v = np.full(x.shape, -1, dtype=np.int8)
    v[1:, 0, :] = 0
    v[1:nswitch+1, 0, 1] = 1
    par = np.full((101, 2), -1, dtype=np.int64)
    par[1:, 0] = 0
    if reverse:
        x, v = x[:, :, ::-1], v[:, :, ::-1]
    model = JunctionInputs(x, v, np.empty(0), par, PhaseParameters(), np.array([.005]),
                           np.array([0., 100.]), np.ones(2, int), theta_m=np.array([.005]))
    candidates = junction_candidates(model)
    assert any((j, a, b) == (1, 0, 1) for _, j, a, b in candidates) == (nswitch == 8)
