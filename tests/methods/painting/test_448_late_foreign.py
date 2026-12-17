"""Scope of the coherent donor approximation, conditional on a persistent foreign read."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting.read_operator import coherent_site_tables, coherent_bin_matrices

pytestmark = pytest.mark.method_unit("pr11")


def test_donor_conditioning_is_exact_for_a_fixed_homozygote_but_switching_can_matter():
    # Two balanced 1+1 sites, REF and ALT founder. At survival=1 all donor states persist.
    own = np.broadcast_to(np.eye(3), (2, 1, 3, 3)).copy()
    law = np.full((2, 1, 3), 1/3)
    alt = np.array([[0., 0.], [1., 1.], [.5, .5]])
    gl = np.broadcast_to(np.array([.0099, .25, .0099]), (1, 2, 3)).copy()
    tape, initial = coherent_site_tables(
        (own, law, np.ones((1, 2, 4, 3))), np.ones((1, 2), bool), alt, gl, gl.mean(axis=2), 0.,
        np.array([0, 1]), np.array([1, 2]), np.ones((1, 2, 2)), np.array([.01]), np.zeros((1, 2)),
        np.ones((1, 2)), np.array([.002]), np.zeros(1, bool),
    )
    matrices, scales = coherent_bin_matrices(tape, initial, np.ones((1, 2)))
    foreign = matrices[0, :, :, -1, -1].astype(float) * np.exp(scales[0])
    ref, hom_alt = 0, 3
    prior = tape[20]
    r = .5 * (99 + 1/99)
    ref_ratio = np.array([1., r, .5*(1+r)])
    alt_ratio = ref_ratio[[1, 0, 2]]
    fixed = prior @ (ref_ratio**2)
    exact_switch = prior @ (ref_ratio * alt_ratio)
    np.testing.assert_allclose(foreign[ref].prod(), fixed, rtol=1e-6, atol=1e-7)
    # Quantify the conditioning error separately from float32 matrix storage.
    switched = foreign[ref, 0] * foreign[hom_alt, 1]
    np.testing.assert_allclose(switched, fixed, rtol=1e-6, atol=1e-7)
    assert switched > 10 * exact_switch
    # Condition on a REF homozygote in bin one and two possible homozygotes in bin two.
    # Marginalize own vs foreign occupancy; common scalar GL factors cancel.
    q = .1
    occupancy = initial[0, -1]

    def switch_probability(factor):
        stay = (1-occupancy) + occupancy * fixed
        switch = (1-occupancy) + occupancy * factor
        return q * switch / ((1-q)*stay + q*switch)

    assert .036 < switch_probability(exact_switch) < .037
    assert .099 < switch_probability(switched) < .101
