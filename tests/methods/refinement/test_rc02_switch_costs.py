"""RC02: centred site log evidence and map-derived switch costs (float32 costs, reversed orientation, boundaries)."""

import math

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc02")


@pytest.mark.parametrize("founders", [2, 3, 30])
@pytest.mark.parametrize("rho", [1e-6, 2e-4, 0.3, 0.999])
def test_switch_cost_formula(founders, rho):
    from haplotype_reconstruction.science.assembly.refinement.window import switch_cost

    expected = math.log1p(-rho * (1 - 1 / founders)) - math.log(rho / founders)
    # One log1p and two logs: 1e-12 relative is a few ulps.
    assert switch_cost(rho, founders) == pytest.approx(expected, rel=1e-9)
    assert switch_cost(rho, founders) >= 0.0


def test_switch_cost_limits():
    from haplotype_reconstruction.science.assembly.refinement.window import switch_cost

    assert switch_cost(0.0, 3) == np.inf  # no preceding informative site
    assert switch_cost(1.0, 3) == 0.0  # an exact uniform reset makes a change free


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("founders", [2, 5])
def test_window_costs_follow_the_gap_hazards_in_both_orientations(reverse, founders):
    """Forward: the cost entering each informative site from the sample's previous informative site (hazards summed
    over the gap); +inf at its first informative site and at skipped sites. Reversed: the forward cost of the next
    informative site. Stored as float32."""
    syn = B.make_component(21, founders=3, blocks=4, sites=5, samples=6, missing=0.35, not_kept=0.2)
    ws = B.workspace(syn)
    win = ws.windows.view(founders, reverse)
    costs = win[7]
    assert costs.dtype == np.float32
    expected = B.reference_costs(syn.evidence, ws.kept, ws.hazards, founders, reverse=False)
    if reverse:
        expected = B.reference_costs(syn.evidence, ws.kept, ws.hazards, founders, reverse=True)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(costs), finite)  # +inf placement is a discrete decision
    # float32 storage: compare at float32 resolution (relative 1e-6), far below any cost difference of interest.
    np.testing.assert_allclose(costs[finite], expected[finite], rtol=1e-6, atol=0)


def test_long_gaps_cost_less_than_one_edge():
    """A sample skipping sites accumulates the hazards of the whole gap, so its reset is likelier and the cost lower."""
    syn = B.make_component(22, founders=3, blocks=2, sites=6, samples=2)
    syn.evidence[0, 1:5] = 1.0  # sample 0 skips sites 1-4
    ws = B.workspace(syn)
    costs = ws.windows.view(3)[7]
    assert costs[0, 5] < costs[1, 5]
    assert np.isinf(costs[0, 1:5]).all()


def test_boundary_costs_enter_the_first_informative_site_at_or_after_each_boundary():
    from haplotype_reconstruction.science.assembly.refinement.window import boundary_costs

    syn = B.make_component(23, founders=3, blocks=4, sites=4, samples=6, missing=0.5)
    ws = B.workspace(syn)
    founders = 3
    out = boundary_costs(ws.evidence, ws.windows.kept, ws.windows.hazards, ws.offsets, founders)
    forward = B.reference_costs(syn.evidence, ws.kept, ws.hazards, founders)
    info = B.informative(syn.evidence, ws.kept)
    for s in range(ws.samples):
        idx = np.flatnonzero(info[s])
        for c, boundary in enumerate(ws.offsets):
            later = idx[idx >= boundary]
            if not len(later) or later[0] == idx[0]:
                assert out[c, s] == np.inf
            else:
                # float32 values promoted: float32 resolution.
                assert out[c, s] == pytest.approx(float(forward[s, later[0]]), rel=1e-6)


def test_exact_fallback_cost_equals_the_window_entry():
    """Outside a held window, kernels compute a cost alone (cost_value) by the same arithmetic as the window fill."""
    from haplotype_reconstruction.science.assembly.refinement.window import cost_value

    syn = B.make_component(24, founders=3, blocks=3, sites=5, samples=4, missing=0.3)
    ws = B.workspace(syn)
    for reverse in (False, True):
        costs = ws.windows.view(4, reverse)[7]
        for s in range(ws.samples):
            for f in range(costs.shape[1]):
                value = cost_value(ws.windows.evidence, ws.windows.kept, ws.windows.hazards, s, f, 4, reverse)
                # Same summation order and the same float32 rounding: equal to float32 resolution.
                if np.isinf(costs[s, f]):
                    assert np.isinf(value)
                else:
                    assert value == pytest.approx(float(costs[s, f]), rel=1e-6)
