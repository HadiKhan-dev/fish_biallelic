"""Two producers may start in either order within one real shared grant."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from haploom.experiment import Experiment
from haploom.resources import NodeBudget


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="two concurrent two-worker simulations")
def test_joint_start_leaves_room_to_generate_a_chromosome():
    options = dict(seed=691, cohorts=[32, 96], founders=dict(base=3),
                   genome=dict(contigs=["x"], length_bp=500_000), sites=dict(count=7200),
                   source=dict(kind="coalescent", populations=dict(lake=dict(size=100.))),
                   stocks=dict(base=dict(population="lake", founders=3, size=3, generations=0)))
    plan = Experiment(options)
    # Each two-worker team can draw this chromosome. Both interpreter
    # reservations together would crowd out even one chromosome.
    reserve = 512 << 20
    budget = NodeBudget(4, reserve + (769 << 20), resident_bytes=reserve)
    start = Barrier(2, timeout=10)

    def draw():
        start.wait()
        return plan.draw("x", cpus=2, timeout_s=8, budget=budget)

    with ThreadPoolExecutor(2) as callers:
        a, b = [callers.submit(draw) for _ in range(2)]
        first, second = a.result(timeout=20), b.result(timeout=20)
    np.testing.assert_array_equal(first[0].ad, second[0].ad)
    np.testing.assert_array_equal(first[1].alleles, second[1].alleles)
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == reserve
