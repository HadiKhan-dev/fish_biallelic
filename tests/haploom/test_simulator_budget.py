"""Native chromosome scheduling and independent scoring on public counts."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from haploom.ancestry import paint
from haploom.drawing import draw_contigs
from haploom.experiment import Experiment
from haploom.genetic_map import load_map
from haploom.observations import write_observations
from haploom.resources import NodeBudget
from haploom.scoring import score_diploids
from haploom.truth import read_truth, write_truth
from haploom.variants import read_variants

_CPUS = min(4, len(os.sched_getaffinity(0)))
_RESIDENT = 512 << 20  # Interpreter, shared inputs, compilation and tiny retained results.


def _experiment():
    lengths = {"small": 5000, "large": 100_000, "medium": 20_000}
    options = dict(
        seed=570, cohorts=[5, 8], genome=dict(contigs=list(lengths), length_bp=lengths),
        generating_rate_cm_per_mb=800, sites=dict(per_mb=2500, spurious_fraction=0.1),
        source=dict(kind="coalescent", populations=dict(base=dict(size=15))),
        stocks=dict(stock=dict(population="base", founders=4, size=4, generations=2)),
        founders=dict(stock=3), mutation_rate=0.04,
        reads=dict(allele_misread=0.02, injected_outlier_rate=0.2, dropout_fraction=0.05),
        cohort_libraries={2: [dict(depth=4, long_read_mean_bp=110_000, long_read_length_sigma=0.5,
                                   foreign_read_share=0.0025, reference_bias=0.001, reference_bias_window_bp=100)]},
    )
    return Experiment(options, replicate=8)


def _idle(budget):
    state = budget.snapshot()
    assert (state.cpus, state.active_bytes, state.reserved_bytes) == (0, 0, _RESIDENT)


@pytest.mark.skipif(_CPUS < 3, reason="one held delivery and at least two concurrent slots required")
def test_uneven_chromosomes_and_shared_grant_preserve_the_entire_draw(tmp_path):
    plan = _experiment()
    budget = NodeBudget(_CPUS, _RESIDENT + (32 << 20), resident_bytes=_RESIDENT)
    serial = {name: plan.draw(name, cpus=1, budget=budget) for name in ("small", "large")}
    assert len(serial["large"][0].positions_bp) > 4 * len(serial["small"][0].positions_bp)
    entered, release = Event(), Event()
    parallel = {}

    def hold(name, obs, truth):
        serial[name] = obs, truth
        entered.set()
        assert release.wait(30)

    def collect(name, obs, truth):
        state = budget.snapshot()
        assert 0 < state.cpus <= _CPUS
        assert 0 < state.active_bytes <= state.reserved_bytes - _RESIDENT <= budget.capacity
        if not parallel:
            assert state.cpus >= 2  # Both calls still own their synchronous deliveries.
            release.set()
        assert name not in parallel
        parallel[name] = obs, truth

    # The held producer owns one slot until the second caller delivers.
    # Bound the wait explicitly and always release it on test failure.
    with ThreadPoolExecutor(1) as caller:
        held = caller.submit(draw_contigs, plan, emit=hold, cpus=1, budget=budget, contigs=["medium"])
        try:
            assert entered.wait(30)
            assert budget.snapshot().cpus == 1
            assert draw_contigs(plan, emit=collect, cpus=_CPUS, budget=budget,
                                contigs=tuple(reversed(plan.contigs)), timeout_s=30) == 3
        finally:
            release.set()
        assert held.result(timeout=30) == 1
    _idle(budget)
    assert serial.keys() == parallel.keys() == set(plan.contigs)
    for name, (obs, truth) in serial.items():
        other, replay = parallel[name]
        assert obs.contig == other.contig == name and obs.samples == other.samples
        np.testing.assert_array_equal(obs.positions_bp, other.positions_bp)
        np.testing.assert_array_equal(obs.ad, other.ad)
        # Compare every persisted field, including hidden gametes, private
        # paths and post-injection cells. Float tolerance is far below one
        # marker or a consequential change in a probability.
        a, b = tmp_path / f"{name}-serial.npz", tmp_path / f"{name}-shared.npz"
        write_truth(a, plan, truth)
        write_truth(b, plan, replay)
        left, right = read_truth(a), read_truth(b)
        assert left.keys() == right.keys()
        for key, value in left.items():
            if value.dtype.kind == "f":
                np.testing.assert_allclose(value, right[key], rtol=1e-9, atol=1e-10, err_msg=key)
            else:
                np.testing.assert_array_equal(value, right[key], err_msg=key)


@pytest.mark.skipif(_CPUS < 3, reason="one held delivery and two more slots")
def test_fixed_delivery_can_wait_for_a_second_public_draw():
    options = dict(seed=8675, cohorts=[128], genome=dict(contigs=["c"], length_bp=1_000_000),
                   generating_rate_cm_per_mb=5, sites=dict(count=8192),
                   source=dict(kind="coalescent", populations=dict(base=dict(size=500))),
                   stocks=dict(base=dict(population="base", founders=2, size=2, generations=0)),
                   founders=dict(base=2))
    plan = Experiment(options)
    node = NodeBudget(3, _RESIDENT+(464 << 20), resident_bytes=_RESIDENT)
    held, release = Event(), Event()
    observed = []

    def hold(name, data, truth):
        observed.append(truth.observation_id)
        held.set()
        assert release.wait(20.)

    def return_peer(name, data, truth):
        observed.append(truth.observation_id)
        release.set()

    with ThreadPoolExecutor(1) as team:
        first = team.submit(draw_contigs, plan, emit=hold, cpus=1, budget=node)
        try:
            assert held.wait(20.)
            assert draw_contigs(plan, emit=return_peer, cpus=2, budget=node, timeout_s=4.) == 1
        finally:
            release.set()
        assert first.result(timeout=20.) == 1
    assert len(observed) == 2 and observed[0] == observed[1]
    _idle(node)


def test_oversize_and_callback_failure_release_the_budget_for_retry():
    plan = _experiment()
    budget = NodeBudget(_CPUS, _RESIDENT + (32 << 20), resident_bytes=_RESIDENT)
    received = []

    def fail(name, obs, truth):
        received.append((name, obs.ad.copy()))
        raise OSError("delivery failed")

    with pytest.raises(MemoryError):
        draw_contigs(plan, emit=fail, cpus=_CPUS, budget=budget, memory_bytes=1024)
    assert not received
    _idle(budget)
    with pytest.raises(OSError, match="delivery failed"):
        draw_contigs(plan, emit=fail, cpus=_CPUS, budget=budget, timeout_s=30)
    _idle(budget)
    ((name, ad),) = received
    retry, _ = plan.draw(name, cpus=1, budget=budget)
    np.testing.assert_array_equal(retry.ad, ad)
    _idle(budget)


def _public_painting(path):
    """Condition on a fixed two-row panel and working map, reading only BCF."""
    (block,) = read_variants(path, genetic_map=load_map(None, fallback_cm_per_mb=0))
    ref, alt = block.ad[..., 0, None], block.ad[..., 1, None]
    p = np.array([0.1, 0.5, 0.9])
    evidence = ref * np.log1p(-p) + alt * np.log(p)
    result = paint([[0] * 5, [1] * 5], block.intervals_morgans, evidence, [1, 1], 1, sites=[0, 4])
    # With no redraw opportunity, all sites share one dosage. Two out
    # of four equally likely ordered pairs are heterozygotes.
    mass = [1, 2, 1] * (1 - p) ** ref.sum() * p ** alt.sum()
    expected = np.tile(mass / mass.sum(), (1, 5, 1))
    # Allow log vs direct arithmetic several orders below the dosage contrast.
    np.testing.assert_allclose(result.genotype_probability, expected, rtol=1e-9, atol=1e-10)
    return block.ad, result


def test_same_public_painting_can_hide_a_phase_switch_across_an_abstention(tmp_path):
    results = []
    for switched in (0, 1):
        root = tmp_path / str(switched)
        root.mkdir()
        # Every hidden parent is homozygous at each marker. Change the
        # second parent and the final two orientations, preserving dosage.
        p = np.array([0, 0, 0, switched, switched], np.int8)
        copies = [p, p, 1 - p, 1 - p]
        second = "B"
        table = "sample\tparent1\tparent2\tobserved\tsex\tgeneration\nA\t\t\t0\nB\t\t\t0\n"
        if switched:
            copies.extend([1 - p, 1 - p])
            second = "C"
            table += "C\t\t\t0\n"
        pedigree = root / "private.tsv"
        pedigree.write_text(table + f"child\tA\t{second}\t1\n")
        np.savez(root / "x.npz", positions=[10, 20, 40, 70, 100], alleles=copies)
        options = dict(seed=104, source=dict(kind="file", file=root), pedigree=pedigree,
                       reads=dict(error_rate=0.1), depth=6, mutation_rate=0)
        obs, truth = Experiment(options, contigs=["x"]).draw("x")
        path, _ = write_observations(root / "public.bcf", obs.samples, {"x": 100}, [obs])
        ad, painted = _public_painting(path)
        np.testing.assert_array_equal(ad, obs.ad)
        results.append((ad, painted))

        # A stipulated constant orientation with the middle marker withheld.
        # Two directly covered pairs stay intact. Only the comparison
        # bridging the abstention sees the change in the second truth.
        calls = np.tile([0, 1], (1, 5, 1))
        calls[0, 2] = -1
        score = score_diploids(truth.alleles, calls, painted.genotype_probability, [[1] * 5], [[0] * 4])
        assert (score.called_genotypes, score.missing_genotypes, score.genotype_errors) == (4, 1, 0)
        assert (score.truth_pairs, score.covered_pairs, score.pair_switches) == (4, 2, 0)
        assert (score.comparisons, score.switches, score.phase_site_errors) == (3, switched, 2 * switched)
    np.testing.assert_array_equal(results[0][0], results[1][0])
    for name, values in vars(results[0][1]).items():
        np.testing.assert_allclose(values, getattr(results[1][1], name), rtol=1e-9, atol=1e-10)
