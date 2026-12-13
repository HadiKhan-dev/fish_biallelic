"""rc22 and rs19: component window store, shared polish answers, concurrent count histories, and exact within-search reuse.

Method: docs/methods/refinement.md#rc22, docs/methods/refinement.md#rs19.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement.cache import WindowStore
from haplotype_reconstruction.science.assembly.refinement.costs import component_store_bytes
from haplotype_reconstruction.science.assembly.refinement.count import count_pass
from haplotype_reconstruction.science.assembly.refinement.parameters import WINDOW_STORE_ENTRY_OVERHEAD
from haplotype_reconstruction.science.assembly.refinement.polish_cache import (
    PolishShare,
    PolishStores,
    SharedGains,
    digest,
)
from tests.methods.refinement import _builders as B
from tests.methods.refinement.test_count_replays import code, count_fixture, count_inputs


@pytest.mark.method_unit("rc22")
def test_window_store_hit_private_copy_lru_pin_and_inflight_wait():
    X = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)
    fwd = np.zeros((4, 2, 3), dtype=np.float64)
    bwd = np.ones((4, 2, 3), dtype=np.float64)
    k1 = WindowStore.key(0, 0, 2, X, fwd, bwd, False)
    k2 = WindowStore.key(0, 0, 2, X, fwd, bwd, True)
    k3 = WindowStore.key(1, 0, 2, X, fwd, bwd, False)
    assert len(k1) == 16 and len({k1, k2, k3}) == 3

    payload1 = (np.array([10, 20, 30], dtype=np.int64), {"dp": 3})
    payload2 = (np.array([40, 50, 60], dtype=np.int64), {"dp": 4})
    payload3 = (np.array([70, 80, 90], dtype=np.int64), {"dp": 5})

    # Size the limit to hold two entries comfortably but force eviction on the third.
    probe = WindowStore(1 << 20)
    assert probe.claim(k1) is None
    probe.store(k1, payload1)
    probe.release(k1)
    single_size = probe.used
    assert single_size > WINDOW_STORE_ENTRY_OVERHEAD

    store = WindowStore(2 * single_size + 128)
    assert store.claim(k1) is None
    store.store(k1, payload1)
    store.release(k1)
    assert store.holds(k1)

    # Every hit returns a private copy so caller mutation cannot corrupt the store.
    hit = store.claim(k1)
    assert hit is not None
    assert_array_equal(hit[0], payload1[0])
    hit[0][:] = -999
    hit_again = store.claim(k1)
    assert_array_equal(hit_again[0], [10, 20, 30])
    assert store.statistics["hits"] == 2

    # Insert k2, refresh k1 recency, then insert k3 -> k2 is evicted (LRU), k1 and k3 survive.
    assert store.claim(k2) is None
    store.store(k2, payload2)
    store.release(k2)
    assert store.claim(k1) is not None
    assert store.claim(k3) is None
    store.store(k3, payload3)
    store.release(k3)
    assert store.holds(k1) and store.holds(k3) and not store.holds(k2)
    assert store.statistics["evictions"] >= 1

    # Pinning exempts adopted-fit entries from eviction (within half the budget).
    pinned_store = WindowStore(3 * single_size + 256)
    k_pin = digest("pin-entry")
    assert pinned_store.claim(k_pin, tag="adopt") is None
    pinned_store.store(k_pin, payload1, tag="adopt")
    pinned_store.release(k_pin)
    pinned_store.pin("adopt")
    assert pinned_store.statistics["pinned"] == 1
    for i in range(6):
        ki = digest("flood", i)
        assert pinned_store.claim(ki) is None
        pinned_store.store(ki, payload2)
        pinned_store.release(ki)
    assert pinned_store.holds(k_pin)
    assert pinned_store.statistics["evictions"] >= 1

    # In-flight sharing: a concurrent requester waits for the active solver and receives a private copy.
    k_wait = digest("inflight-wait")
    assert pinned_store.claim(k_wait) is None
    received = []
    started = threading.Event()

    def waiter():
        started.set()
        received.append(pinned_store.claim(k_wait))

    thread = threading.Thread(target=waiter)
    thread.start()
    try:
        assert started.wait(timeout=2.0)
        # Wait with a bounded deadline so the waiter enters pending.wait(), then publish and release.
        deadline = time.monotonic() + 2.0
        while pinned_store.statistics["waits"] == 0:
            assert thread.is_alive(), "waiter thread exited before entering in-flight wait"
            assert time.monotonic() < deadline, "waiter thread did not enter in-flight wait within 2.0 s"
            threading.Event().wait(0.005)
        pinned_store.store(k_wait, payload3)
    finally:
        pinned_store.release(k_wait)
        thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert len(received) == 1 and received[0] is not None
    assert_array_equal(received[0][0], payload3[0])
    assert pinned_store.statistics["waits"] == 1

    pinned_store.clear()
    assert pinned_store.used == 0 and pinned_store.pinned_bytes == 0


@pytest.mark.method_unit("rc22")
def test_polish_share_cross_fit_reuse_shared_gains_and_lru():
    share = PolishShare(1 << 20)
    stores_a = PolishStores()
    stores_b = PolishStores()
    stores_a.share = share
    stores_b.share = share

    key_beam = digest("beam", 0, 4)
    answer_beam = (np.array([0, 1, 0, 1], dtype=np.int64), 1.5)
    assert stores_a.lookup(stores_a.beam, ("fine", 0, 4), key_beam) is None
    stores_a.put(stores_a.beam, ("fine", 0, 4), key_beam, answer_beam)
    got_beam = stores_b.lookup(stores_b.beam, ("fine", 0, 4), key_beam)
    assert got_beam is answer_beam
    assert share.statistics["hits"] == 1

    # Scalar gain tables are shared across fits as one SharedGains object and charge growth to the share.
    key_gain = digest("gains", 0, 4)
    table_a = stores_a.gain_table((0, 4), key_gain)
    table_b = stores_b.gain_table((0, 4), key_gain)
    assert isinstance(table_a, SharedGains) and table_b is table_a
    used_before = share.used
    table_a[(0, b"\x00\x01")] = 2.25
    assert table_b[(0, b"\x00\x01")] == 2.25  # exact stored Python float read back from the same dict
    assert share.used > used_before

    # Bounded LRU eviction keeps the touched entry and evicts the oldest entry.
    probe = PolishShare(1 << 20)
    k_a, k_b, k_c = digest("a"), digest("b"), digest("c")
    probe.put("bridge", k_a, np.zeros(16, dtype=np.int64))
    entry_size = probe.used
    small = PolishShare(2 * entry_size + 32)
    small.put("bridge", k_a, np.zeros(16, dtype=np.int64))
    small.put("bridge", k_b, np.ones(16, dtype=np.int64))
    assert small.get("bridge", k_a) is not None  # refresh k_a recency
    small.put("bridge", k_c, np.full(16, 2, dtype=np.int64))
    assert small.get("bridge", k_a) is not None
    assert small.get("bridge", k_c) is not None
    assert small.get("bridge", k_b) is None
    assert small.statistics["evictions"] >= 1
    small.clear()
    assert small.used == 0


@pytest.mark.method_unit("rc22")
def test_count_pass_concurrent_matches_sequential_with_component_store():
    fixture = count_fixture(redundant=True, copies=5)
    engine_seq, geometry, larger, team = count_inputs(fixture)
    engine_conc, _, _, _ = count_inputs(fixture)
    nominal = larger[:2].copy()
    rule = CountRuleParameters(bootstrap_resamples=40)
    founder_cost = code(fixture)
    window_bytes, polish_bytes = component_store_bytes(len(engine_seq.windows.templates), len(larger))

    with engine_seq.component_store(window_bytes, polish_bytes):
        seq = count_pass(
            engine_seq,
            geometry,
            nominal,
            founder_cost,
            rule,
            team,
            ("rc22-parity", 17),
            alternative_starts=(larger,),
            concurrent=False,
        )
    with engine_conc.component_store(window_bytes, polish_bytes):
        conc = count_pass(
            engine_conc,
            geometry,
            nominal,
            founder_cost,
            rule,
            team,
            ("rc22-parity", 17),
            alternative_starts=(larger,),
            concurrent=True,
        )

    assert engine_conc.speculative and not engine_seq.speculative
    assert engine_conc.store_statistics["window"]["hits"] > 0
    assert_array_equal(conc.rows, seq.rows)
    assert_array_equal(conc.rows, [[0, 0], [1, 1]])
    assert_allclose(conc.F, seq.F, rtol=1e-9, atol=1e-10)
    assert conc.branch_status == seq.branch_status == "resolved"
    assert conc.branch_evaluations == seq.branch_evaluations
    assert conc.branch_replays == seq.branch_replays
    assert conc.branch_reused_fits == seq.branch_reused_fits
    assert conc.unresolved_alternatives == seq.unresolved_alternatives
    assert [(d.kind, d.founders, d.accept_larger, d.selected) for d in conc.decisions] == [
        (d.kind, d.founders, d.accept_larger, d.selected) for d in seq.decisions
    ]


@pytest.mark.method_unit("rs19")
def test_sweep_engine_verify_reuse_matches_reuse_enabled():
    # A multi-block component with crossed founder labels triggers suffix exchanges, window restatement,
    # relabelled message updates, shared sweep 0, and standing-offer gain reuse across sweeps.
    true_rows = np.repeat(np.arange(3, dtype=np.int64)[:, None], 10, axis=1)
    start_rows = true_rows.copy()
    start_rows[[0, 1], 5:] = start_rows[[1, 0], 5:]
    start_rows[[1, 2], 2:5] = start_rows[[2, 1], 2:5]
    fixture = B.make_component(
        319,
        founders=3,
        blocks=10,
        sites=6,
        samples=20,
        switch_rate=0.08,
        extra_rows=1,
        start_rows=start_rows,
    )
    ws = B.workspace(fixture)
    team = B.team(cores=1)

    engine_reuse = B.engine(ws)
    engine_verify = B.engine(ws)
    engine_verify.verify_reuse = True
    window_bytes, polish_bytes = component_store_bytes(len(engine_reuse.windows.templates), len(start_rows))

    with engine_reuse.component_store(window_bytes, polish_bytes):
        fit_reuse = engine_reuse.converge(start_rows, "rs19-fit", team)
    # verify_reuse=True checks every relabelled message update, restated window hit, and standing-offer gain
    # against a fresh computation and raises InvariantError on any discrepancy.
    fit_verify = engine_verify.converge(start_rows, "rs19-fit", team)

    assert_array_equal(fit_reuse.rows, fit_verify.rows)
    assert fit_reuse.summary.sweeps == fit_verify.summary.sweeps
    assert fit_reuse.summary.sweeps >= 2
    assert fit_reuse.summary.first == fit_verify.summary.first
    assert fit_reuse.summary.accepted == fit_verify.summary.accepted
    assert fit_reuse.summary.minimum_switches == fit_verify.summary.minimum_switches
    assert fit_reuse.summary.tied_panels == fit_verify.summary.tied_panels
    assert_allclose(fit_reuse.summary.F, fit_verify.summary.F, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_reuse.summary.F_fwd, fit_verify.summary.F_fwd, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_reuse.summary.F_rev, fit_verify.summary.F_rev, rtol=1e-9, atol=1e-10)
