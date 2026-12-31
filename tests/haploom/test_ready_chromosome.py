"""Real capacity must reach a waiting chromosome before its sibling finishes."""
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from haploom.drawing import draw_contigs
from haploom.experiment import Experiment
from haploom.resources import NodeBudget, _workload


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="needs two slots")
def test_returned_slot_reaches_ready_chromosome_before_sibling_finishes():
    started, second, release = Event(), Event(), Event()

    class Gated(Experiment):
        def _prepare(self, name, size, **options):
            if name == "a":
                started.set()
                assert release.wait(15)
            else:
                second.set()
            return super()._prepare(name, size, **options)

    plan = Gated(dict(seed=161, cohorts=[8], founders=dict(base=3),
                      genome=dict(contigs=["a", "b"], length_bp=100000), sites=dict(count=10),
                      source=dict(kind="coalescent", populations=dict(lake=dict(size=10.))),
                      stocks=dict(base=dict(population="lake", founders=3, size=3, generations=0))))
    node = NodeBudget(2, 1 << 30, resident_bytes=512 << 20)
    with ThreadPoolExecutor(1) as pool, _workload(node, 1, node.capacity, 30) as peer:
        assert peer.take()
        future = pool.submit(draw_contigs, plan, emit=lambda *_: None, cpus=2, budget=node, timeout_s=30)
        try:
            assert started.wait(30)
            peer.release(0)
            assert second.wait(3)
        finally:
            release.set()
        assert future.result(timeout=30) == 2
    assert node.snapshot().cpus == 0
    assert node.snapshot().reserved_bytes == node.resident_bytes
