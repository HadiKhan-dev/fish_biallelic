"""A protected point inside an exterior bin still separates its centre from the first refined site."""

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.switch_refine import SwitchRefineContext, _boundary_edge_rates

pytestmark = pytest.mark.method_unit("fp15")


@pytest.mark.parametrize("left", [False, True])
def test_boundary_honours_map_and_protection_at_bin_centre(left):
    pos = np.array([51, 149, 160, 258])
    ctx = SwitchRefineContext(
        pos, np.array([.1, .101, .102, .103]), np.array([.002]),
        ((125, 125), (184, 184)), np.array([0, 2]), np.array([2, 4]), np.ones(2), None, (None, None),
        bin_centers=np.array([100., 209.]), bin_cum_morgans=np.array([.1005, .1025]),
    )
    args = (True, 0, 2, 1) if left else (False, 1, 1, 0)
    d, theta, reset = _boundary_edge_rates(*args, ctx, 2.)
    assert theta == .5  # exact protected-edge sentinel
    np.testing.assert_allclose([d, reset], [.0015, -np.expm1(-.003)], rtol=1e-9, atol=1e-10)
