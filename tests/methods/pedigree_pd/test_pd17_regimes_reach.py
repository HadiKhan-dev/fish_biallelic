"""PD17: tier reach and the material statement (material regimes depend on working Morgans U alone, never on contig or
unit count; precheck refuses N < 3 only; Haldane working-map axis, fallback rescaling, not-assessable product,
map-scale regime routing and explicit both-maps veto)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.map_scale import MapScaleEstimate
from haplotype_reconstruction.contracts.pedigree import (
    NO_PARENT,
    UNRESOLVED,
    ChromosomeSummaryView,
    Pedigree,
)
from haplotype_reconstruction.core.errors import InputError, InvariantError, SettingsError
from haplotype_reconstruction.science.pedigree import material_veto, regimes, run
from haplotype_reconstruction.science.pedigree.material_parameters import MaterialParameters

pytestmark = pytest.mark.method_unit("pd17")


@pytest.mark.parametrize("n_samples", [0, 1, 2])
def test_precheck_refuses_fewer_than_three_samples(n_samples):
    with pytest.raises(InputError, match="at least 3 samples"):
        run.precheck(n_samples)


def test_precheck_accepts_three_or_more_samples():
    checked = run.precheck(3)
    assert checked.samples == 3 and checked.basis == "informative"


@pytest.mark.parametrize(
    "morgans, expected_name, expected_b, expected_a",
    [
        (0.0, "not_assessable", False, False),
        (4.999, "not_assessable", False, False),
        (5.0, "low_material", True, False),
        (11.999, "low_material", True, False),
        (12.0, "standard", True, True),
        (25.0, "standard", True, True),
    ],
)
def test_default_regime_boundaries_are_inclusive_on_lower_end(morgans, expected_name, expected_b, expected_a):
    params = builders.fast_parameters()
    classified = regimes.classify(morgans, units=10, parameters=params)
    assert classified.name == expected_name
    assert classified.tier_a is expected_a
    assert classified.reach.tier_b_reachable is expected_b
    assert classified.reach.tier_a_reachable is expected_a
    assert classified.reach.informative_morgans == float(morgans)
    assert classified.reach.informative_units == 10


def test_distinct_standard_and_tier_a_cuts_and_unit_count_independence():
    material = MaterialParameters(assessable_morgans=5.0, standard_morgans=10.0, tier_a_morgans=14.0)
    params = builders.fast_parameters(material=material)

    # Between standard (10) and tier_a (14): standard Tier B, no Tier A.
    mid = regimes.classify(11.0, units=11, parameters=params)
    assert mid.name == "standard" and mid.reach.tier_b_reachable and not mid.tier_a

    # At tier_a (14): Tier A becomes reachable.
    top = regimes.classify(14.0, units=14, parameters=params)
    assert top.name == "standard" and top.tier_a

    # Regime depends only on U, never on the resampled unit count.
    one_unit = regimes.classify(14.0, units=1, parameters=params)
    many_units = regimes.classify(14.0, units=40, parameters=params)
    assert one_unit.name == many_units.name == "standard"
    assert one_unit.tier_a == many_units.tier_a is True


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tail_morgans=0.0),
        dict(unit_morgans=1.0, tail_morgans=1.1),
        dict(switch_clip=0.5),
        dict(switch_clip=0.0),
        dict(assessable_morgans=13.0, standard_morgans=12.0, tier_a_morgans=12.0),
        dict(assessable_morgans=5.0, standard_morgans=12.0, tier_a_morgans=10.0),
    ],
)
def test_material_parameters_refuse_invalid_cuts(kwargs):
    with pytest.raises(SettingsError):
        MaterialParameters(**kwargs)


def test_effective_parameters_switch_to_low_material_thresholds_only_in_low_band():
    params = builders.fast_parameters()
    assert regimes.effective(params, "standard") is params
    low = regimes.effective(params, "low_material")
    assert low.exposure.minimum_exposed_units == 1.0
    assert low.release.minimum_informative_units == 1.0
    assert low.release.tier_b.configuration_bootstrap == params.material.low_bootstrap
    assert low.release.tier_b.parent_bootstrap == params.material.low_bootstrap
    assert low.release.tier_b.lobo_fraction == params.material.low_leave_one_out


def test_axis_and_rescaled_follow_haldane_distance_and_fallback_lengths():
    material = MaterialParameters()
    # Two boundaries on chr1: first on map file (fallback=0 bp), second map-free (fallback=10 Mb = 1e7 bp).
    d1, d2 = 0.25, 0.50
    theta1 = np.array([0.5 * (1.0 - np.exp(-2.0 * d1)), 0.5 * (1.0 - np.exp(-2.0 * d2))])
    fallback1 = np.array([0.0, 1.0e7])
    # One boundary on chr2, map-free (2e7 bp) at d3 = 1.0.
    d3 = 1.0
    theta2 = np.array([0.5 * (1.0 - np.exp(-2.0 * d3))])
    fallback2 = np.array([2.0e7])

    layouts = (
        regimes.Layout("chr1", (theta1,), (fallback1,)),
        regimes.Layout("chr2", (theta2,), (fallback2,)),
    )
    ax = regimes.axis(layouts, material)
    assert ax.contigs == ("chr1", "chr2")
    # Haldane inverse of 0.5*(1 - exp(-2d)) recovers d to near machine precision.
    np.testing.assert_allclose(ax.offsets, [0.0, d1 + d2], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(ax.ends, [d1 + d2, d1 + d2 + d3], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(ax.morgans, d1 + d2 + d3, rtol=1e-9, atol=1e-10)
    assert ax.units == 2  # 1.75 Morgans -> 2 units (tail 0.75 >= 0.5)

    # Rescaling fallback rate by +2 cM/Mb adds 2 * 1e-8 * bp to fallback boundaries only.
    rescaled = regimes.rescaled(layouts, rate_change=2.0)
    ax_new = regimes.axis(rescaled, material)
    expected_new = d1 + (d2 + 0.2) + (d3 + 0.4)
    np.testing.assert_allclose(ax_new.morgans, expected_new, rtol=1e-9, atol=1e-10)
    # Map-file boundary (fallback=0) is unchanged.
    np.testing.assert_allclose(rescaled[0].selectors[0][0], theta1[0], rtol=1e-9, atol=1e-10)

    # Missing fallback lengths raise InvariantError.
    with pytest.raises(InvariantError, match="fallback"):
        regimes.rescaled((regimes.Layout("chr1", (theta1,), ()),), rate_change=1.0)


def test_not_assessable_material_returns_completed_unresolved_pedigree():
    params = builders.fast_parameters()
    base = builders.pedigree_scores(parents={2: (0, 1)}, n=4, units=4, unit_morgans=1.0, parameters=params)
    assert base.material_morgans == 4.0 and base.regime == "not_assessable"

    # Missing chromosome_summary with informative contigs is rejected.
    with pytest.raises(InputError, match="chromosome summaries"):
        run.start_inputs(base, params)

    # Mismatched regime vs material is rejected.
    with pytest.raises(InputError, match="regime differs"):
        run.start_inputs(replace(base, regime="standard"), params)

    summary = (ChromosomeSummaryView("chr1", 1, 1, 100, None, 4.0),)
    product = run.start_inputs(replace(base, chromosome_summary=summary), params)
    assert isinstance(product, Pedigree)
    assert product.regime == "not_assessable"
    assert product.reports_complete is True
    assert product.birth_order is None and product.retained is None and product.panel is None and product.support is None
    np.testing.assert_array_equal(product.calls.state, np.full(4, UNRESOLVED, dtype=np.int8))
    np.testing.assert_array_equal(product.edges.observed_parent_minimum, np.zeros(4, dtype=np.int64))
    np.testing.assert_array_equal(product.edges.observed_parent_maximum, np.full(4, 2, dtype=np.int64))
    assert len(product.edges.parents) == 0


def _fake_map_scale(route: str, *, working_rate: float, est: float, low: float, high: float) -> MapScaleEstimate:
    return MapScaleEstimate(
        mode="veto" if route == "both_maps" else ("adopt" if route == "estimate" else "ignore"),
        working_rate_cm_per_mb=working_rate,
        map_free_contigs=("chr1",),
        file_contigs=(),
        estimate_cm_per_mb=est,
        interval_low_cm_per_mb=low,
        interval_high_cm_per_mb=high,
        at_grid_edge=False,
        expected_events=100.0,
        material_units=10,
        frame_morgans=10.0,
        frames=500,
        targets=10,
        consistent=True,
        maximum_z=1.0,
        critical_z=3.0,
        dispersion=1.0,
        adopted=route == "estimate",
        gate_reason="ok",
        usable=True,
        usable_reason="ok",
        route=route,
        route_reason="ok",
        family=np.array([0, 1], dtype=np.int64),
        family_estimate_cm_per_mb=np.array([est, est]),
        family_events=np.array([50.0, 50.0]),
        family_z=np.array([0.0, 0.0]),
        family_status=("kept", "kept"),
        guard_pair_excluded=0,
        guard_target_removed=0,
        file_ratio=float("nan"),
        file_ratio_low=float("nan"),
        file_ratio_high=float("nan"),
        file_ratio_events=0.0,
        warning="",
    )


def test_material_choice_routes_straddle_and_both_maps_veto(family_release):
    params = builders.fast_parameters()
    # Build 26 boundaries of 0.5 M each = 13.0 working Morgans at working_rate = 1.0 cM/Mb (50 Mb per boundary).
    d = np.full(26, 0.5)
    theta = 0.5 * (1.0 - np.exp(-2.0 * d))
    fallback = np.full(26, 5.0e7)
    layouts = (regimes.Layout("chr1", (theta,), (fallback,)),)

    # Estimate halves the rate (0.5 cM/Mb -> 6.5 M, low_material), interval [0.3, 1.1] -> [3.9, 14.3] brackets 5 & 12.
    est_both = _fake_map_scale("both_maps", working_rate=1.0, est=0.5, low=0.3, high=1.1)
    choice_both, applied_both, morgans_both, _ = regimes.material_choice(layouts, params, est_both)
    assert choice_both.working_regime == "standard"
    assert choice_both.estimate_regime == "low_material"
    assert choice_both.applied_regime == "low_material"
    assert choice_both.veto_regime == "standard"
    assert choice_both.straddles == (5.0, 12.0)
    assert applied_both.name == "low_material" and not applied_both.tier_a
    np.testing.assert_allclose(morgans_both, 6.5, rtol=1e-10, atol=1e-10)
    assert regimes.reference_regime(choice_both) == ""

    # Estimate route applies estimated regime without veto, requesting working_regime as reference for counting.
    est_only = _fake_map_scale("estimate", working_rate=1.0, est=0.5, low=0.3, high=1.1)
    choice_est, _, _, _ = regimes.material_choice(layouts, params, est_only)
    assert choice_est.applied_regime == "low_material" and choice_est.veto_regime == ""
    assert regimes.reference_regime(choice_est) == "standard"

    # Explicit both-maps veto: withhold child 2's parent 1 edge while keeping parent 0 edge.
    released = family_release["released"]
    base_veto = material_veto.veto_set(released, "standard")
    # Remove edge (parent=1, child=2) and clear child 2's call in the veto set.
    keep_mask = ~((base_veto.edges[:, 0] == 1) & (base_veto.edges[:, 1] == 2))
    state = base_veto.state.copy()
    parents = base_veto.parents.copy()
    state[2] = UNRESOLVED
    parents[2] = NO_PARENT
    veto = replace(base_veto, state=state, parents=parents, edges=base_veto.edges[keep_mask])

    vetoed, outcome = material_veto.apply(released, veto)
    assert outcome.children == frozenset({2})
    assert outcome.edges == frozenset({(1, 2)})
    assert vetoed.calls.state[2] == UNRESOLVED
    assert vetoed.calls.status[2] == material_veto.STATUS_B
    assert vetoed.edges.observed_parent_minimum[2] == 1 and vetoed.edges.observed_parent_maximum[2] == 2

    comp = material_veto.compare(base_veto, material_veto.veto_set(vetoed, "low_material"))
    assert comp.withheld_calls == 1 and comp.withheld_edges == 1 and comp.added_calls == 0 and comp.added_edges == 0
