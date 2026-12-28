"""Joint synthetic family, continuous map, source, mutation and truth checks."""

import numpy as np
import pytest

from haploom.descent import _flips, materialize_rows
from haploom.experiment import Experiment


def design():
    return dict(
        seed=82, cohorts=[3, 9], observe_cohorts=[2], backcross_fraction=.75, backcross_start_cohort=2,
        genome=dict(contigs=["x", "y"], length_bp=dict(x=30003, y=50000)),
        generating_rate_cm_per_mb=1200, sites=dict(count=400, spurious_fraction=.125),
        source=dict(kind="coalescent", populations={"base": dict(size=12)}),
        stocks={"lake": dict(population="base", founders=6, size=7, generations=3)}, founders={"lake": 4},
    )


def _expanded(paths, bp):
    # Reference lookup via the last boundary satisfying the physical inequality.
    result = np.empty((len(paths), len(bp)), dtype=int)
    for row, (starts, labels) in enumerate(paths):
        assert np.all(starts[1:] > starts[:-1])
        for j, left in enumerate(starts):
            result[row, bp >= left] = labels[j]
    return result.reshape(-1, 2, len(bp)).transpose(0, 2, 1)


def _trace(plan, contig, rate):
    panel, ancestry = plan.inheritance(contig)
    bp = panel.positions
    n = len(plan.individuals)
    data = materialize_rows(panel, ancestry, np.arange(n))
    founders = _expanded(ancestry.founders, bp)
    sources = _expanded(ancestry.sources, bp)
    values = data.alleles
    n0 = len(plan.founders)
    for i in range(n0):
        np.testing.assert_array_equal(values[i], panel.alleles[sources[i], np.arange(len(bp))[:, None]])
    for child, parents in enumerate(plan.parent_rows):
        for slot, parent in enumerate(parents):
            changes = ancestry.switches[2 * child + slot]
            # Count parity by direct comparison, including switches at a marker.
            side = (ancestry.starts[child, slot] + (changes[:, None] <= bp).sum(axis=0)) % 2
            for field in (founders, sources, values):
                expected = field[parent, np.arange(len(bp)), side].copy()
                if field is values and rate == 1:
                    expected[~panel.spurious] ^= 1
                np.testing.assert_array_equal(field[n0 + child, :, slot], expected)
    assert not panel.alleles[:, panel.spurious].any()
    assert not values[:, panel.spurious].any()
    return panel, ancestry, data


@pytest.mark.parametrize("rate", [0., 1.])
def test_two_chromosomes_share_selection_but_transmit_private_genomes(rate):
    settings = design() | dict(mutation_rate=rate)
    plan = Experiment(settings, replicate=41)
    assert len(plan.observed_rows) == 9 and len(plan.individuals) == 16
    assert len(plan.populations) == 12 and len(plan.founders) == 4
    x, xpaths, first = _trace(plan, "x", rate)
    y, _, second = _trace(plan, "y", rate)
    assert len(x.positions) == 400 and x.spurious.sum() == y.spurious.sum() == 50
    assert x.axis.last == 30003 and y.axis.last == 50000
    assert not np.array_equal(x.positions, y.positions)
    assert not np.array_equal(first.alleles, second.alleles)
    fresh = Experiment(settings | dict(observe_cohorts=[]), replicate=41)
    assert plan.offspring == fresh.offspring
    assert plan.stocks.records == fresh.stocks.records
    _, other, again = _trace(fresh, "x", rate)
    np.testing.assert_array_equal(xpaths.starts, other.starts)
    np.testing.assert_array_equal(first.alleles, again.alleles)


def test_physical_structure_and_carrier_ancestry_on_a_flat_generating_map():
    settings = design() | dict(generating_rate_cm_per_mb=0, mutation_rate=0)
    settings["structure"] = dict(enabled=True, variants=[
        dict(contig="x", kind="inversion", start=20, end=15000),
        dict(contig="x", kind="deletion", start=90, end=9000),
        dict(contig="x", kind="duplication", start=18000, end=20000, target=24000),
    ])
    panel, paths, data = _trace(Experiment(settings), "x", 0)
    assert all(len(events) == 0 for events in paths.events)
    assert len(panel.structure.variants) == 3 and panel.structure.carriers.any(axis=0).all()
    assert data.present.shape == data.copies.shape == data.alleles.shape


def test_terminal_marker_retained_and_mutation_cancellation():
    bp = np.array([1, 10, 20, 60])
    parents = np.array([0, 1, 3]), np.array([1, 3])
    rng = np.random.default_rng(72)
    # The first flip is inherited from copy zero and the cut owns marker 10.
    out = _flips(parents, 0, np.array([10.]), bp, np.array([False] * 4), 1., rng)
    np.testing.assert_array_equal(out, [2])


def test_template_extents_hidden_table_parents_and_replay(tmp_path):
    pedigree = tmp_path / "cross.tsv"
    pedigree.write_text("sample\tparent2\tparent1\tsex\tgeneration\tobserved\n"
                        "A\t\t\t\t\t0\nB\t\t\t\t\t0\nC\tB\tA\t\t\t1\n")
    for name, length in [("a", 4), ("b", 7)]:
        np.savez(tmp_path / (name + ".npz"), positions=np.arange(21, 21 + length),
                 alleles=np.array([[i // 2] * length for i in range(4)], np.int8))
    options = dict(source=dict(kind="file", file=tmp_path), pedigree=pedigree, mutation_rate=0, seed="random")
    plan = Experiment(options, contigs=("b", "a"))
    repeated = Experiment(options, contigs=("b", "a"), realized_seed=plan.seed)
    assert plan.samples == repeated.samples and len(plan.samples) == 1
    for name in plan.contigs:
        panel, ancestry, data = _trace(plan, name, 0)
        assert panel.axis.first == 21 and panel.axis.last == plan.lengths[name]
        assert not data.alleles[-1, :, 0].any() and data.alleles[-1, :, 1].all()
        np.testing.assert_array_equal(ancestry.starts, repeated.inheritance(name)[1].starts)
    np.savez(tmp_path / "c.npz", positions=[1], alleles=np.zeros((2, 1), int))
    with pytest.raises(ValueError, match="same copy order"):
        Experiment(options, contigs=("a", "c"))


def test_empty_ascertained_contig_keeps_its_truth_axes():
    settings = design() | dict(sites=dict(positions=[]))
    plan = Experiment(settings)
    panel, ancestry = plan.inheritance("x")
    data = materialize_rows(panel, ancestry, plan.observed_rows)
    assert data.alleles.shape == (9, 0, 2)
    assert len(ancestry.events) == 24
