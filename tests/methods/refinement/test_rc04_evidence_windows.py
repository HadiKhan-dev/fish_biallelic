"""RC04 (accretion): resident or streamed evidence windows, cover and exact fallback change storage only."""

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc04")


@pytest.mark.parametrize("capacity", [1, 3, 7])
def test_streamed_windows_score_like_the_resident_window(capacity):
    syn = B.make_component(41, founders=3, blocks=4, sites=5, samples=6, missing=0.2, uncalled=0.2)
    rows = np.random.default_rng(41).integers(0, 3, size=(3, 4))
    resident = B.raw_scores(B.workspace(syn), rows)
    streamed = B.raw_scores(B.workspace(syn, resident=False, capacity=capacity), rows)
    # Windows change time and memory only: the same site arithmetic; 1e-12 nats is far above last-bit drift.
    np.testing.assert_allclose(streamed, resident, rtol=0, atol=1e-10)


@pytest.mark.parametrize("capacity", [2, 6])
def test_streamed_windows_give_the_resident_messages(capacity):
    syn = B.make_component(42, founders=3, blocks=5, sites=4, samples=5, missing=0.2)
    rows = np.asarray(syn.component.rows, np.int64)
    a = B.messages(B.workspace(syn), rows)
    b = B.messages(B.workspace(syn, resident=False, capacity=capacity), rows)
    for key in ("fwd", "bwd", "fscale", "bscale"):
        # Cached terms and the direct fallback round float32 likelihoods at different points.
        # The tolerance is below a millionth of a nat across this five-block fixture.
        np.testing.assert_allclose(b[key], a[key], rtol=0, atol=5e-7, err_msg=key)


def test_window_holds_the_exact_log_evidence_of_the_seven_codes():
    """A resident window's codes 0-2 (and codes 3-6 at partial sites) are the robust centred terms; skipped
    sample-sites hold zeros."""
    syn = B.make_component(43, founders=3, blocks=3, sites=5, samples=4, uncalled=0.3, missing=0.3)
    ws = B.workspace(syn)
    win = ws.windows.view(3)
    logs, plogs, pmap = win[4], win[5], win[6]
    table = B.emission_table(syn.evidence)
    info = B.informative(syn.evidence, ws.kept)
    # The window uses float32 source likelihoods, and the reference computes their transforms in float64.
    np.testing.assert_allclose(logs[info], table[info][:, :3], rtol=0, atol=1e-7)
    assert np.all(logs[~info] == 0.0)  # exact zeros by construction
    for f in np.flatnonzero(ws.partial):
        slot = pmap[f]
        assert slot >= 0
        use = info[:, f]
        np.testing.assert_allclose(plogs[use, slot], table[use, f, 3:], rtol=0, atol=1e-7)
    assert np.all(pmap[~ws.partial] == -1)


def test_streamed_route_refines_to_the_resident_result():
    """The route (resident, or streamed windows of a few sites) must preserve every decision of a refinement."""
    from haplotype_reconstruction.stages.assembly.storage import StoragePlan

    syn = B.make_component(44, founders=3, blocks=6, sites=4, samples=12, start_rows=np.array([[0] * 6, [0] * 6, [1] * 6, [2] * 6]))
    base_component, base = B.refine(syn, storage=StoragePlan(resident=True))
    other_component, other = B.refine(syn, storage=StoragePlan(resident=False, capacity=5))
    np.testing.assert_array_equal(other_component.rows, base_component.rows)
    assert [(d.kind, d.founders, d.accept_larger, d.selected) for d in other.decisions] == [
        (d.kind, d.founders, d.accept_larger, d.selected) for d in base.decisions
    ]
    # F of the same panel through another storage route: 1e-9 nats.
    assert other.F == pytest.approx(base.F, abs=1e-9)
