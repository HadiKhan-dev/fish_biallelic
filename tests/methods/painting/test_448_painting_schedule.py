"""Read-state batches follow the actual CPU and memory grants after a model-only resume."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.engine import cpu
from haplotype_reconstruction.science.painting import states
from haplotype_reconstruction.stages.painting import compute, evidence_windows, headroom
from tests.methods.painting import _builders as pb

pytestmark = pytest.mark.method_unit("pr14")


def _fake_admission(monkeypatch, grants, *, limit=128 << 30):
    reservations = {}
    observed = []
    grants = iter(grants)

    def threads():
        width = next(grants)
        observed.append(width)
        return width

    @contextmanager
    def fake_ledger():
        def commit(records):
            reservations.clear()
            reservations.update(records)

        yield dict(reservations), commit

    monkeypatch.setattr(compute, "thread_budget", lambda: SimpleNamespace(threads=threads))
    monkeypatch.setattr(headroom, "thread_budget", compute.thread_budget)
    monkeypatch.setattr(headroom, "affinity_cpus", lambda: 32)
    monkeypatch.setattr(headroom, "current_settings", lambda: SimpleNamespace(cores=32))
    monkeypatch.setattr(headroom, "current_governor", lambda: None)
    monkeypatch.setattr(headroom, "memory_pressure", lambda: (0, limit, limit))
    monkeypatch.setattr(headroom, "_locked_headroom_state", fake_ledger)
    monkeypatch.setattr(headroom, "process_alive", lambda *args: True)
    monkeypatch.setattr(compute, "process_start_ticks", lambda pid: 1)
    monkeypatch.setattr(headroom, "_process_rss_bytes", lambda pid: 0)
    return reservations, observed


def _tiny_builder():
    return SimpleNamespace(
        cache_bytes=16 << 30, cache_statistics=lambda: {"bytes": 0, "table_bytes": 0},
        minor=1, fit_bytes=lambda *args: 1 << 20, sample_bytes=lambda *args, **kwargs: 64 << 20,
    )


@pytest.mark.parametrize("dispatch,grants,automatic,expected", [
    (1, (16, 16), True, 16),      # Already grew by first planning.
    (1, (1, 16, 16), True, 16),   # Grew after the first plan.
    (16, (3, 3), True, 3),        # Shrunk while loading inputs.
    (16, (16, 5, 3), True, 3),    # Shrunk again before acquiring the lease.
    (1, (1, 16, 2), True, 2),     # Brief expansion observed before lease.
    (8, (8, 8), True, 8),
    (2, (16,), False, 2),         # Explicit direct-call tiling is not elastic.
])
def test_painting_restored_model_uses_current_grant(monkeypatch, dispatch, grants, automatic, expected):
    source = pb.continuity_case(448, n_samples=32)
    config = pb.config(read_classes=5, foreign_read_share=.001)
    gm = pb.genetic_map()
    bins = states.build_bins(source.positions, gm, config)
    model = pb.chain_model(np.full(bins.n_bins - 1, .01), .001, .5, 5, rate=4.)
    evidence = pb.evidence(source.likelihoods, source.observed, source.cohort)
    reservations, observed = _fake_admission(monkeypatch, grants)
    builder = _tiny_builder()
    loaded = []

    def load(key):
        loaded.append(key)
        return {"model": to_payload(model)} if key == "c0/model" else None

    class ReachedContinuity(Exception):
        pass

    def continuity(*args, **kwargs):
        assert kwargs["model"] is not None
        assert kwargs["batch_samples"] == expected
        reservation, = reservations.values()
        assert reservation["cores"] == grants[-1]
        # Physical memory can still narrow the request. A stale grant must
        # not be able to claim more workspace than this fresh snapshot.
        assert reservation["bytes"] <= int(headroom.MEMORY_SOFT_FRACTION * (128 << 30)) * grants[-1] // 32
        raise ReachedContinuity

    monkeypatch.setattr(compute, "relabel_component", continuity)
    with pytest.raises(ReachedContinuity):
        compute.paint_chromosome(
            (source.panel,), evidence, config, gm, batch_samples=dispatch, follow_task=automatic, reverse=False,
            emission_builder=builder, progress=SimpleNamespace(load=load), robustness_epsilon=.001,
            site_correlation=.03, confidence_correlation=.07, copy_mass=.01,
        )
    assert loaded == ["c0/model", "c0/continuity"]
    assert tuple(observed) == grants
    assert not reservations


def test_painting_memory_can_limit_new_grant(monkeypatch):
    reservations, observed = _fake_admission(monkeypatch, (16,), limit=1 << 30)
    builder = _tiny_builder()
    model_states = SimpleNamespace(n_states=9, n_sites=100, anchored=np.ones(8, dtype=bool))
    bins = SimpleNamespace(n_bins=100)
    lease = compute._HeadroomLease()
    try:
        fit, decode, _, _, _, planned = compute._read_batches_with_cores(
            builder, np.arange(100), model_states, bins, 116, 1, 1, 1 << 30,
            lease=lease, follow_task=True,
        )
        assert observed == [16]
        assert 1 <= fit < planned == 16
        assert 1 <= decode < planned
        assert reservations[lease.token]["bytes"] <= int(headroom.MEMORY_SOFT_FRACTION * (1 << 30)) // 2
    finally:
        lease.release()
    assert not reservations


def test_painting_wider_batch_can_claim_after_narrow_dispatch(monkeypatch):
    requests = []
    monkeypatch.setattr(cpu, "claim_threads", lambda *, max_threads: requests.append(max_threads))
    evidence_windows._at_batch_boundary(
        lambda *args: None, 1, np.empty((32, 1)), None, None, slice(8, 24),
    )
    assert requests == [16]
