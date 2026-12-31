"""Admission of synthetic chromosomes whose dominant cost is independent of marker count."""

import os

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haploom import drawing
from haploom.drawing import _reservation
from haploom.experiment import Experiment

_MIB = 1 << 20


def _design(length, *, ne=20, founders=3, generations=0):
    return dict(
        seed=731, cohorts=[3], depth=1, generating_rate_cm_per_mb=0, mutation_rate=0,
        genome=dict(contigs=["x"], length_bp=length), sites=dict(count=1000),
        source=dict(kind="coalescent", populations={"base": dict(size=ne)}),
        stocks={"stock": dict(population="base", founders=founders, size=founders, generations=generations)},
        founders={"stock": founders},
    )


def test_replicate_respects_explicit_draw_limit_and_replays_unpublished_id(monkeypatch):
    from haploom.experiment import observation_id
    from haploom.replicates import run_replicates

    plan = Experiment(_design(500_000, ne=500) | dict(generating_rate_cm_per_mb=20))
    expected, _ = plan.draw("x")
    monkeypatch.setattr(drawing, "_genealogy_limit", lambda plan, contig: 1)
    initial = _reservation(plan, "x")[0]
    rows = {}
    options = dict(emit=rows.__setitem__, analyze=observation_id, score=lambda key, truth: key,
                   cpus=1, memory_bytes=256*_MIB, timeout_s=30)
    with pytest.raises(MemoryError, match="interval workspace") as exc:
        run_replicates(plan, [plan.replicate], worker_bytes=initial, **options)
    assert not rows and any("worker_bytes" in note for note in exc.value.__notes__)
    assert run_replicates(plan, [plan.replicate], worker_bytes=4*initial, **options) == 1
    assert rows == {plan.replicate: {"x": observation_id(expected)}}


def test_sparse_markers_do_not_admit_a_dense_genealogy(monkeypatch):
    # Six copies plus reference, one Morgan. Mean tree length is
    # 4 Ne * harmonic(6) = 980,000. Even three float64 values per
    # expected interval exceed 8 MiB, before growing or trimming arrays.
    options = _design(20_000_001, ne=100_000)
    plan = Experiment(options | dict(generating_rate_cm_per_mb=5))

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("started chromosome allocation before rejecting a small memory grant")

    monkeypatch.setattr(plan, "_prepare", unexpected_preparation)
    with pytest.raises(MemoryError):
        plan.draw("x", cpus=1, memory_bytes=8 * _MIB)


def test_sparse_cascade_uses_only_active_scales():
    # The finest active cell is 10 kb. Only 10,000 cells span 100 Mb.
    options = _design(100_000_000)
    options["sites"].update(profile="cascade", sigmas=[0, 0, 0, .5, .5], masked_fraction=0)
    plan = Experiment(options)
    assert _reservation(plan, "x")[0] < 64 * _MIB
    observations, truth = plan.draw("x", cpus=1, memory_bytes=64 * _MIB)
    assert observations.ad.shape == (3, 1000, 2)
    assert np.all(np.diff(observations.positions_bp) > 0)
    assert_array_equal(observations.positions_bp, truth.panel.positions)
    assert not any(len(cuts) for cuts in truth.lineage.events)


def test_unlinked_stock_paths_on_a_flat_map_fit_and_match_inheritance():
    # Eight selected stock gametes have independent choices at 64 pieces.
    # Each piece can change the carried sources at both endpoints.
    options = _design(1024, founders=4, generations=1)
    options["structure"] = dict(enabled=True, variants=[
        dict(contig="x", kind="unlinked", start=4 * i + 2, end=4 * i + 4) for i in range(64)
    ])
    plan = Experiment(options)
    panel, lineage = plan.inheritance("x")
    boundaries = np.unique(np.concatenate([start for start, _ in panel.founders]))
    assert len(boundaries) - 1 > 64  # Exclude the chromosome origin.
    observed, truth = plan.draw("x", cpus=1, memory_bytes=64 * _MIB)
    assert_array_equal(observed.positions_bp, panel.positions)
    assert_array_equal(truth.panel.alleles, panel.alleles)
    assert_array_equal(truth.lineage.starts, lineage.starts)
    assert not any(len(cuts) for cuts in truth.lineage.events)
    # No crossovers. All physical starts and switches are exact copies of
    # integer bp boundaries. Compare the complete paths between markers too.
    for left, right in ((lineage.sources, truth.lineage.sources), (lineage.founders, truth.lineage.founders)):
        for (starts, labels), (actual_starts, actual_labels) in zip(left, right, strict=True):
            assert_array_equal(actual_starts, starts)
            assert_array_equal(actual_labels, labels)
    for expected, actual in zip(lineage.switches, truth.lineage.switches, strict=True):
        assert_array_equal(actual, expected)
    # Project the unbounded source paths independently at the written markers.
    sites = np.arange(len(panel.positions))
    for i, row in enumerate(plan.observed_rows):
        for copy in (0, 1):
            starts, labels = lineage.sources[2 * row + copy]
            source = labels[starts.searchsorted(panel.positions, side="right") - 1]
            assert_array_equal(truth.alleles[i, :, copy], panel.alleles[source, sites])


def test_reservation_includes_retained_and_packed_mutations_of_hidden_children():
    # Estimate only. Never materialize the two billion bytes of hidden
    # first-generation flips or their equally large packed truth array.
    options = _design(100_000)
    options.update(cohorts=[2500, 3], observe_cohorts=[2], sites=dict(count=50_000))
    clean = Experiment(options)
    mutated = Experiment(options | dict(mutation_rate=1))
    assert len(mutated.observed) == 3
    hidden_indices = 2500 * 2 * 50_000
    extra = _reservation(mutated, "x")[0] - _reservation(clean, "x")[0]
    assert extra >= 2 * hidden_indices * np.dtype(np.int64).itemsize


def test_many_collapsed_segments_cost_space_even_with_few_markers():
    # No draws. At 0.1 coverage and 100 bp mean, the candidate count
    # has mean 100,000. The int8 copy table alone grows by one byte per
    # emitter and retained segment. Allow half the segments for clipping
    # and overlap, and remove per-contig and ordinary sample costs.
    options = _design(100_000_000)
    options["sites"] = dict(count=12)
    plain = dict(enabled=True, variants=[dict(contig="x", kind="reversed", start=10, end=20)])
    copies = plain | dict(collapsed_fraction=.1, collapsed_mean_bp=100, collapsed_carrier_frequency=.5)

    def added(n):
        design = options | dict(cohorts=[n])
        on = Experiment(design | dict(structure=copies))
        off = Experiment(design | dict(structure=plain))
        return _reservation(on, "x")[0] - _reservation(off, "x")[0]

    assert added(128) - added(3) >= (128 - 3) * 50_000


def test_file_layout_estimate_uses_physical_span_independently_of_origin(tmp_path):
    # Identical short fragments, translated by two billion bp. Estimation
    # must not charge random variants or collapsed copies on the empty tail.
    bp = 1 + np.arange(11, dtype=np.int64) * 1000
    alleles = np.zeros((6, len(bp)), dtype=np.int8)
    np.savez(tmp_path / "near.npz", positions=bp, alleles=alleles)
    np.savez(tmp_path / "far.npz", positions=bp + 2_000_000_000, alleles=alleles)
    plan = Experiment(dict(seed=731, source=dict(kind="file", file=tmp_path), cohorts=[3],
                           generating_rate_cm_per_mb=0, mutation_rate=0,
                           structure=dict(preset="cichlid", collapsed_fraction=.1, collapsed_mean_bp=100)),
                      contigs=("near", "far"))
    assert _reservation(plan, "near") == _reservation(plan, "far")


@pytest.mark.parametrize("cpus", [1, 2])
def test_realized_tree_can_grow_beyond_initial_admission(monkeypatch, cpus):
    if len(os.sched_getaffinity(0)) < cpus:
        pytest.skip("needs the indicated CPU grant")
    plan = Experiment(_design(500_000, ne=500) | dict(generating_rate_cm_per_mb=20))
    expected, original = plan.draw("x")
    # Induce only the bad cost prediction. The compiled walk, real source
    # process, random streams, growth exception and readout all run intact.
    monkeypatch.setattr(drawing, "_genealogy_limit", lambda plan, contig: 1)
    initial = _reservation(plan, "x")[0]
    with pytest.raises(MemoryError, match="interval workspace"):
        plan.draw("x", cpus=cpus, memory_bytes=initial)
    obs, retry = plan.draw("x", cpus=cpus, memory_bytes=4 * initial)
    assert_array_equal(obs.ad, expected.ad)
    assert_array_equal(obs.positions_bp, expected.positions_bp)
    assert_array_equal(retry.panel.alleles, original.panel.alleles)
    assert_array_equal(retry.lineage.starts, original.lineage.starts)
    for first, other in zip(retry.lineage.sources, original.lineage.sources, strict=True):
        assert_array_equal(first[1], other[1])
        # Far below the resolution of an individual bp.
        np.testing.assert_allclose(first[0], other[0], rtol=1e-9, atol=1e-10)
