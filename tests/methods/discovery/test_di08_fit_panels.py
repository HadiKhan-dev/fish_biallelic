"""DI08 fit_panels: unique-row starts, synchronized solutions, collapse recursion and families
(docs/methods/discovery.md#di08)."""

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.ties import BlockQuanta
from haplotype_reconstruction.science.discovery.fixed_k.fit import fit_families, fit_panels, prepare_workspace
from haplotype_reconstruction.science.discovery.panel import panel_key
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters

pytestmark = pytest.mark.method_unit("di08")


def test_unique_row_and_order_canonicalisation_of_starts():
    sim = B.simulate_block(13, n=16, length=12, k=2, depth=5.0)
    ws = prepare_workspace(sim.likelihoods, sim.observed, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    r0, r1 = sim.founders[0], sim.founders[1]
    starts = [
        np.array([r1, r0, r1]),  # duplicate row + reversed order -> collapses to canonical {r0, r1}
        np.array([r0, r1]),
        np.array([r1, r0]),
    ]
    sync, refit, families = fit_panels(ws, starts, max_iterations=20, with_families=True)
    # All three inputs reduce to the single distinct-row canonical start.
    assert len(sync) == 1
    assert len(families) == 1
    assert sync[0].k == 2
    assert sync[0].key == panel_key(sim.founders)
    assert sync[0].key in families[0]
    assert {s.key for s in refit}.issubset(set(families[0]))


def test_row_collapse_recurses_to_lower_k_and_records_family():
    # Every sample is a homozygote of the single founder row [0, 1, 0, 1, 0, 1].
    truth = np.array([[0, 1, 0, 1, 0, 1]], dtype=np.int64)
    sim = B.simulate_block(21, n=16, length=6, k=1, depth=8.0, founders=truth)
    ws = prepare_workspace(sim.likelihoods, sim.observed, FixedKModelParameters(), bin_reset=B.BIN_RESET)

    # Start with K=3 distinct rows close enough to truth that all three collapse to truth.
    start_k3 = np.array(
        [
            [0, 1, 0, 1, 0, 0],
            [0, 1, 0, 1, 1, 1],
            [1, 1, 0, 1, 0, 1],
        ],
        dtype=np.int64,
    )
    sync, refit, families = fit_panels(ws, [start_k3], max_iterations=20, with_families=True)

    assert len(sync) == 1 and sync[0].k == 3
    # No collapsed duplicate-row K=3 panel is emitted; recursion yields the K=1 truth panel.
    assert all(s.k == len(np.unique(s.haplotypes, axis=0)) for s in refit)
    assert any(s.k == 1 and s.key == panel_key(truth) for s in refit)
    # Family includes both the synchronized K=3 start and the collapsed K=1 descendant.
    assert len(families) == 1
    assert sync[0].key in families[0]
    assert panel_key(truth) in families[0]


def test_fit_panels_carries_both_usage_tie_endpoints_in_family():
    weak1 = [0.40, 0.05, 0.55]
    strong0 = [0.998, 0.001, 0.001]
    strong1 = [0.001, 0.998, 0.001]
    strong2 = [0.001, 0.001, 0.998]
    gl = np.array([[weak1, strong0], [weak1, strong2], [strong1, strong1]], dtype=np.float64)
    obs = np.ones((3, 2), dtype=bool)
    model = FixedKModelParameters()
    ws = prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, unknown_copy_mass=1e-6)  # unknown copies stay costly
    h0 = np.array([[0, 0], [0, 1]], dtype=np.int64)

    sync, refit, families = fit_panels(ws, [h0], max_iterations=10, with_families=True)
    expected_keys = {
        panel_key(np.array([[1, 0], [0, 1]])),
        panel_key(np.array([[0, 0], [1, 1]])),
    }
    assert {s.key for s in refit} == expected_keys
    assert len(families) == 1
    assert set(families[0]) == {sync[0].key} | expected_keys


def test_fixed_point_flag_records_existing_certificate_only():
    sim = B.simulate_block(33, n=16, length=12, k=2, depth=6.0)
    model = FixedKModelParameters()

    ws_cold = prepare_workspace(sim.likelihoods, sim.observed, model, bin_reset=B.BIN_RESET)
    sync_cold, refit_cold = fit_panels(ws_cold, [sim.founders], max_iterations=20)
    # Before fit_panels ran, the start had no certificate yet, so synchronized.fixed_point is False.
    assert not sync_cold[0].fixed_point
    assert refit_cold[0].fixed_point

    # Calling fit_panels again on the warm workspace sees the existing certificate on the synchronized start.
    sync_warm, refit_warm = fit_panels(ws_cold, [sim.founders], max_iterations=20)
    assert sync_warm[0].fixed_point
    assert sync_warm[0].key == sync_cold[0].key
    assert refit_warm[0].key == refit_cold[0].key


def test_mismatched_quanta_is_refused():
    sim = B.simulate_block(4, n=8, length=8, k=2, depth=4.0)
    ws = prepare_workspace(sim.likelihoods, sim.observed, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    other = BlockQuanta.for_scale(ws.quanta.scale + 1e6)
    assert other != ws.quanta
    with pytest.raises(InvariantError):
        fit_panels(ws, [sim.founders], max_iterations=5, quanta=other)
    with pytest.raises(InvariantError):
        fit_families(ws, [sim.founders], max_iterations=5, quanta=other)
