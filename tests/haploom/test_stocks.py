"""Founder files, shared stock pedigrees and right-continuous source descent."""

import json
from math import exp
from types import SimpleNamespace

import numpy as np
import pytest

from haploom.experiment import Experiment
from haploom.simulator import VerifiedSimulation, simulate_to_directory
from haploom.stocks import (
    draw_crossovers,
    gamete,
    inherit,
    load_template,
    meiosis,
    plan_stocks,
    stock_paths,
    template_extent,
)


def test_paired_source_rows_keep_order_across_different_contig_lengths(tmp_path):
    (tmp_path / "haplotypes.tsv").write_text(
        "population\tindividual\thaplotype\tnotes\n"
        "lake\td\th3\t.\nlake\td\th1\t.\nriver\tc\th4\t.\nriver\tc\th2\t.\n"
    )
    binary = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=np.int16)
    np.savez(tmp_path / "a.npz", positions=np.array([3, 40], np.uint32), alleles=binary)
    np.savez(tmp_path / "b.npz", positions=[101], allele_probabilities=np.eye(2)[binary[:, :1]])
    a = load_template(tmp_path, "a", np.random.default_rng(2))
    b = load_template(tmp_path, "b", np.random.default_rng(3))
    assert a.haplotypes == b.haplotypes == ("h3", "h1", "h4", "h2")
    assert a.individuals == b.individuals == ("d", "d", "c", "c")
    assert a.populations == b.populations == ("lake", "lake", "river", "river")
    assert a.positions_bp.dtype == np.int64 and a.alleles.dtype == b.alleles.dtype == np.int8
    np.testing.assert_array_equal(a.positions_bp, [3, 40])
    np.testing.assert_array_equal(a.alleles, binary)
    np.testing.assert_array_equal(b.alleles, binary[:, :1])


@pytest.mark.parametrize("row", [
    "", "y\tB\tp\n", "y\tA\n", "y\tA\tp\nz\tB\tp\n",
])
def test_optional_table_must_match_the_pairs(tmp_path, row):
    np.savez(tmp_path / "a.npz", positions=[1], alleles=[[1], [0]])
    (tmp_path / "haplotypes.tsv").write_text("haplotype\tindividual\tpopulation\nx\tA\tp\n" + row)
    with pytest.raises(ValueError, match="haplotypes.tsv"):
        load_template(tmp_path, "a", np.random.default_rng(1))


@pytest.mark.parametrize("coding", ["allele_probabilities", "alleles"])
def test_fair_draws_and_one_changed_cell_does_not_shift_other_choices(tmp_path, coding):
    bp = np.arange(1, 10002)
    if coding == "alleles":
        panel = np.full((4, len(bp)), -1, dtype=np.int8)
        panel[0, :2] = [1, 0]
        resolved = 1
    else:
        panel = np.full((4, len(bp), 2), 17.0)
        # Both masses are finite even when a float64 sum would overflow.
        panel[0, :2] = [[1.5e308, 1.6e308], [3, 2]]
        resolved = [0.2, 0.21]
    np.savez(tmp_path / "a.npz", positions=bp, **{coding: panel})
    if coding == "alleles":
        with pytest.raises(ValueError, match="unknown=draw"):
            template_extent(tmp_path, "a", "refuse")
        with pytest.raises(ValueError, match="unknown=draw"):
            load_template(tmp_path, "a", np.random.default_rng(5))
    assert template_extent(tmp_path, "a", "draw")[:2] == (4, len(bp))
    panel[0, 2] = resolved
    np.savez(tmp_path / "b.npz", positions=bp, **{coding: panel})
    original = load_template(tmp_path, "a", np.random.default_rng(5), unknown="draw")
    changed = load_template(tmp_path, "b", np.random.default_rng(5), unknown="draw")
    assert original.haplotypes == original.individuals == original.populations == ()
    np.testing.assert_array_equal(changed.alleles[0, :3], [1, 0, 1])
    draws = original.alleles.ravel()[2:]
    # 40,002 independent fair draws give standard error about 0.0025.
    assert abs(draws.mean() - 0.5) < 0.015
    np.testing.assert_array_equal(changed.alleles.ravel()[3:], draws[1:])


@pytest.mark.parametrize("positions,fields", [
    ([0], dict(alleles=[[0], [1]])),
    ([1.5], dict(alleles=[[0], [1]])),
    (np.array([2**63], dtype=np.uint64), dict(alleles=[[0], [1]])),
    ([2, 2], dict(alleles=[[1, 0], [0, 1]])),
    ([1], dict(alleles=[[0]])),
    ([1], dict(alleles=[[1, 0], [0, 1]])),
    ([1], dict(alleles=[[256], [1]])),
    ([1], dict(alleles=[[0], [1]], allele_probabilities=[[[1, 0]], [[0, 1]]])),
    ([1], dict(allele_probabilities=[[1, 0], [0, 1]])),
    *[([1], dict(allele_probabilities=[[mass], [[1, 1]]]))
      for mass in ([0, 0], [1, -0.5], [np.nan, 0], [1, np.inf])],
])
def test_invalid_template(tmp_path, positions, fields):
    np.savez(tmp_path / "a.npz", positions=positions, **fields)
    with pytest.raises(ValueError):
        template_extent(tmp_path, "a", "error")
    with pytest.raises(ValueError):
        load_template(tmp_path, "a", np.random.default_rng(1))


@pytest.mark.parametrize("order", ["C", "F"])
def test_preflight_pairs_masses_beyond_first_block_without_loading_panel(tmp_path, order, monkeypatch):
    # Over two full 65,536-cell blocks. Within each Fortran-order plane,
    # adjacent zero masses are valid if their opposite masses are positive.
    bp = np.arange(1, 33002)
    masses = np.zeros((4, len(bp), 2), order=order)
    masses[:2, :, 0] = 1
    masses[2:, :, 1] = 1

    def no_dense_read(self, name):
        pytest.fail(f"preflight materialized {name}")

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", no_dense_read)
    np.savez_compressed(tmp_path / "a.npz", positions=bp, allele_probabilities=masses)
    extent = template_extent(tmp_path, "a", "error")
    assert extent[:5] == (4, len(bp), 1, len(bp), 4 * (2 * masses.itemsize + 4))
    masses[1, -1, 0] = 0
    np.savez_compressed(tmp_path / "a.npz", positions=bp, allele_probabilities=masses)
    with pytest.raises(ValueError, match="positive total"):
        template_extent(tmp_path, "a", "error")


@pytest.mark.parametrize("coding, order, bad, message", [
    ("alleles", "C", 256, "alleles must"),
    ("alleles", "F", -1, "unknown=draw"),
    ("allele_probabilities", "C", [1, np.inf], "finite nonnegative"),
    ("allele_probabilities", "F", [0, 0], "positive total"),
])
def test_invalid_second_template_leaves_destination_free_for_retry(tmp_path, coding, order, bad, message):
    bp = [3, 15, 20]
    calls = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 0, 1]], dtype=np.int16)
    np.savez(tmp_path / "a.npz", positions=bp, alleles=calls)
    valid = np.array(calls if coding == "alleles" else np.eye(2)[calls], order=order)
    broken = valid.copy(order=order)
    broken[-1, -1] = bad
    np.savez_compressed(tmp_path / "b.npz", positions=bp, **{coding: broken})

    options = dict(source=dict(kind="file", file=str(tmp_path)), seed=400, cohorts=[3], depth=1)
    contigs = ["a", "b"]
    config = dict(simulation=options, input=dict(kind="simulation", contigs=contigs))
    target = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        Experiment(options, contigs=contigs)
    with pytest.raises(ValueError, match=message):
        simulate_to_directory(config, target, cpus=1)
    assert not target.exists() and not (tmp_path / ".out.simulating").exists()

    np.savez_compressed(tmp_path / "b.npz", positions=bp, **{coding: valid})
    assert Experiment(options, contigs=contigs).markers == {"a": 3, "b": 3}
    simulate_to_directory(config, target, cpus=1)
    with VerifiedSimulation(target) as result:
        for name in contigs:
            np.testing.assert_array_equal(result.truth(name)["source_haplotypes"], calls)


def test_switches_at_initial_inherited_duplicate_and_terminal_boundaries():
    pair = (
        (np.array([10., 14.5, 18., 24.25]), np.array([1, 2, 3, 4], np.int32)),
        (np.array([10., 14.5, 20., 29.]), np.array([5, 6, 3, 7], np.int32)),
    )
    starts, labels = inherit(pair, 0, [10., 14.5, 15., 15., 18., 22.125, 30.])
    # At 22.125 both copies carry source 3. That switch leaves no boundary.
    # The retained starts are unchanged input positions.
    np.testing.assert_array_equal(starts, [10., 14.5, 18., 20., 24.25, 30.])
    np.testing.assert_array_equal(labels, [5, 2, 6, 3, 4, 7])
    assert starts.dtype == np.float64 and labels.dtype == np.int32


def test_relative_arrivals_project_to_bp_and_include_terminal_event():
    gaps = iter([0.125, 0.625, 0.25])
    rng = SimpleNamespace(integers=lambda n: 1, exponential=lambda: next(gaps))
    # An inverse with a plateau between bp 11 and 30 at 0.25 M.
    axis = SimpleNamespace(length=1., bp=lambda x: np.where(x <= 0.25, 10 + 4 * x, 30 + 16 * (x - 0.25)))
    start, events = draw_crossovers(axis, rng)
    assert start == 1
    # Allow much less than a bp for arithmetic in the projection.
    np.testing.assert_allclose(events, [10.5, 38, 42], rtol=1e-9, atol=1e-10)
    _, empty = draw_crossovers(SimpleNamespace(length=0.), rng)
    assert not empty.size  # No spacing consumed from the exhausted iterator.


def test_poisson_counts_and_odd_parity_are_different_quantities():
    rng = np.random.default_rng(701)
    starts, events = zip(*(meiosis(rng, 0.8) for _ in range(10_000)), strict=True)
    counts = np.fromiter(map(len, events), dtype=int)
    # At 10,000 trials, SE for a proportion is at most .005, the mean
    # count .009 and the variance about .015. Allow six SE or more.
    assert abs(np.mean(starts) - 0.5) < 0.03
    assert abs(counts.mean() - 0.8) < 0.06
    assert abs(counts.var() - 0.8) < 0.1
    assert abs((counts % 2).mean() - (1 - exp(-1.6)) / 2) < 0.03


def test_two_stock_design_keeps_source_and_cross_founder_axes_distinct():
    specs = {s: dict(population="ancestral", founders=30, size=50, generations=15) for s in ("a", "b")}
    order = ("a",) * 18 + ("b",) * 8
    plan = plan_stocks(specs, order, np.random.default_rng(400))
    assert plan.populations == ("ancestral",) * 120
    records = json.loads(json.dumps(plan.records))
    expected = []
    for record, offset, n in zip(records, (0, 60), (18, 8), strict=True):
        assert record["first_source"] == offset
        assert record["sizes"] == [30] + [50] * 15
        taken = record["taken"]
        assert len(taken) == len(set(taken)) == n
        # Independently descend a single locus. Each offspring receives
        # the first copy from parent one and the first copy from parent two.
        labels = offset + np.arange(60).reshape(30, 2)
        for parents in np.array(record["parents"]).reshape(15, 50, 2):
            assert np.all((parents >= 0) & (parents < len(labels)))
            assert np.all(parents[:, 0] != parents[:, 1])
            labels = labels[parents, 0]
        expected.extend(labels[taken].ravel())
    axis = SimpleNamespace(first=1, length=0.)
    paths = stock_paths(plan, axis, np.random.default_rng(2), transmit=lambda pair, axis, rng: pair[0])
    assert len(paths) == 52
    np.testing.assert_array_equal(np.concatenate([labels for _, labels in paths]), expected)


def test_mixed_stock_ages_interleaved_assignment_and_structural_transmission():
    specs = dict(a=dict(population="lake", founders=3, size=2, generations=0),
                 b=dict(population="river", founders=2, size=5, generations=1))
    plan = plan_stocks(specs, ("b", "a", "b", "a", "a"), np.random.default_rng(77))
    assert plan.populations == ("lake",) * 6 + ("river",) * 4
    a, b = plan.records
    assert a["parents"] == [] and sorted(a["taken"]) == [0, 1, 2]
    assert len(set(b["taken"])) == 2
    calls = []

    def recombinant(pair, axis, rng):
        calls.append(None)
        return inherit(pair, 0, [axis.first + 4.5])

    paths = stock_paths(plan, SimpleNamespace(first=19), np.random.default_rng(127), transmit=recombinant)
    assert len(calls) == 10  # Each of five offspring receives two structural gametes.
    for i, selected in zip((1, 3, 4), a["taken"], strict=True):
        left, right = paths[2 * i:2 * i + 2]
        np.testing.assert_array_equal(left[1], [2 * selected])
        np.testing.assert_array_equal(right[1], [2 * selected + 1])
    for i, selected in zip((0, 2), b["taken"], strict=True):
        for slot, parent in enumerate(b["parents"][selected]):
            starts, labels = paths[2 * i + slot]
            # A fraction of a bp is important for inheritance.
            np.testing.assert_allclose(starts, [19, 23.5], rtol=1e-9, atol=1e-10)
            np.testing.assert_array_equal(labels, [6 + 2 * parent, 7 + 2 * parent])


def test_stock_pedigree_is_shared_but_transmissions_are_independent():
    specs = {"s": dict(population="p", founders=4, size=8, generations=3)}
    plan = plan_stocks(specs, ("s",) * 6, np.random.default_rng(91))
    before = plan.records
    axis = SimpleNamespace(first=11, length=2., bp=lambda x: 11 + 1e6 * x)

    def extra_coins(pair, axis, rng):
        result = gamete(pair, axis, rng)
        rng.integers(2, size=11)
        return result

    ordinary = stock_paths(plan, axis, np.random.default_rng(3))
    replay = stock_paths(plan, axis, np.random.default_rng(3), transmit=extra_coins)
    other = stock_paths(plan, axis, np.random.default_rng(4))
    assert before == plan.records
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(ordinary, other, strict=True))
    for (starts, labels), (again, copied) in zip(ordinary, replay, strict=True):
        assert starts.dtype == np.float64 and labels.dtype == np.int32
        assert np.all(np.diff(starts) > 0) and np.all(np.diff(labels) != 0)
        assert np.all((0 <= labels) & (labels < 8))
        # Tolerance stays below .003 bp on the 2 Mb example.
        np.testing.assert_allclose(starts, again, rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(labels, copied)


def test_stock_parents_are_uniform_ordered_distinct_pairs():
    spec = dict(population="p", founders=3, size=6000, generations=1)
    plan = plan_stocks({"s": spec}, ("s",), np.random.default_rng(101))
    first, second = np.array(plan.records[0]["parents"]).T
    assert np.all(first != second)
    counts = np.bincount(3 * first + second, minlength=9)
    # Each off-diagonal cell has mean 1000 and standard deviation about 29.
    assert np.max(abs(counts[[1, 2, 3, 5, 6, 7]] - 1000)) < 175


@pytest.mark.parametrize("changes,order", [
    (dict(generations=0, size=6), ("s",) * 4),  # Three generation-zero founders.
    (dict(size=2), ("s",) * 3),
    (dict(founders=1), ("s",)),
    (dict(size=1), ("s",)),
    (dict(generations=True), ("s",)),
    (dict(generations=-1), ("s",)),
    ({}, ("absent",)),
])
def test_invalid_stock_design(changes, order):
    spec = dict(population="p", founders=3, size=4, generations=1) | changes
    with pytest.raises(ValueError):
        plan_stocks({"s": spec}, order, np.random.default_rng(5))
