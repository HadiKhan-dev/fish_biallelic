"""An unresolved parent-child direction preserves the relationship without emitting a phase edge."""

import csv
from itertools import product

import numpy as np
import pytest

from haplotype_reconstruction.contracts.pedigree import ChromosomeSummaryView, UndirectedParentChild
from haplotype_reconstruction.evaluation.evaluate import pedigree_counts
from haplotype_reconstruction.outputs.reports.pedigree import render, write_pedigree
from haplotype_reconstruction.science.pedigree import budget, budget_release
from haplotype_reconstruction.science.pedigree.budget import scan
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters
from haplotype_reconstruction.science.pedigree.regimes import MaterialAxis
from haplotype_reconstruction.simulation.pedigree import PedigreeTable
from haplotype_reconstruction.stages.pedigree.codec import PedigreeAdapter
from tests.support.pedigree import identical_evidence

pytestmark = pytest.mark.method_unit("pd18", "pd25")


def _enumerate(child, donor):
    """Direct definition on a short sequence with both copies observed."""
    variants = []
    for order in product((0, 1), repeat=len(child)):
        oriented = [row[::1 if bit == 0 else -1] for row, bit in zip(child, order, strict=True)]
        changes = sum(np.count_nonzero(x != y) for x, y in zip(oriented, oriented[1:], strict=False))
        losses = sum(x[0] not in d and x[1] in d for x, d in zip(oriented, donor, strict=True))
        variants.append((changes, losses))
    return min(variants)[1]


def test_minimum_conflicts_enumerates_all_equal_cost_phases():
    rng = np.random.default_rng(191)
    for _ in range(30):
        raw = rng.integers(-1, 4, size=(2, 12, 2), dtype=np.int16)
        expected = []
        for part in np.split(raw, 2, axis=1):
            valid = (part >= 0).all(axis=(0, 2))
            expected.append(_enumerate(*part[:, valid]))
        ends = np.array([6, 12], np.int64)
        result = scan._transmission_conflicts(raw, ends, identical_evidence(raw), 0, 1, 0.0)
        assert result[:2] == (sum(expected), np.count_nonzero(expected))


def _example():
    raw = np.zeros((4, 6, 2), np.int16)
    raw[0] = [0, 1]
    raw[1, :3] = [0, 2]
    raw[1, 3:] = [1, 2]
    kind = np.array([3, 1, -1, -1], np.int32)
    edges = np.full((4, 2), -1, np.int32)
    edges[0, 0] = 1
    return raw, kind, edges, np.zeros((4, 4), bool)


def test_component_restart_and_independent_track_swaps():
    raw, kind, edges, second = _example()
    assert not budget._resolve_directions(raw, np.array([3, 6]), identical_evidence(raw), kind, edges, second)
    raw[:, 1::2] = raw[:, 1::2, ::-1].copy()
    assert budget._resolve_directions(raw, np.array([6]), identical_evidence(raw), kind, edges, second) == ((0, 1),)
    assert np.all(edges == -1) and np.all(kind == -1)


def test_confirmed_set_and_exact_positive_parents_are_separate_evidence():
    raw, kind, edges, second = _example()
    kind[1] = 0
    edges[1] = [2, 3]
    assert not budget._resolve_directions(raw, np.array([6]), identical_evidence(raw), kind, edges, second)
    kind[1] = -1
    edges[1] = -1
    second[0, 2:] = True
    assert not budget._resolve_directions(raw, np.array([6]), identical_evidence(raw), kind, edges, second)
    assert edges[0, 0] == 1


def test_unoriented_pair_roundtrips_without_a_count_or_a_phase_edge(tmp_path):
    raw, kind, edges, second = _example()
    pairs = budget._resolve_directions(raw, np.array([6]), identical_evidence(raw), kind, edges, second)
    claims = scan.Claims(
        kind, edges, np.zeros((4, 4)), np.ones((4, 4)), np.zeros((4, 8)), second, np.ones(4),
        bins=6, undirected_pairs=pairs,
    )
    ids = ("a", "b", "c", "d")
    summary = (ChromosomeSummaryView("one", 1, 1, 6, None, 1.0),)
    axis = MaterialAxis(("one",), (0.0,), (1.0,), 1.0, 1)
    ped = budget_release.assemble(ids, summary, axis, PedigreeParameters(), claims, np.full((1, 4), 6))
    codec = PedigreeAdapter()
    ped = codec.decode(codec.encode(ped))
    assert ped.undirected_pairs == (UndirectedParentChild(0, 1),)
    assert ped.edges.parents.size == 0
    assert np.all(ped.edges.observed_parent_minimum == 0)
    assert np.all(ped.edges.observed_parent_maximum == 2)
    assert ped.calls.status[:2] == ("parent_child_direction_unresolved",) * 2
    frame = render(ped.views, ids, input_ids=ids[::-1])["undirected_pairs"]
    assert frame.values.tolist() == [["b", "a", "parent_child", "unresolved", "budget"]]
    write_pedigree(tmp_path, ped, input_ids=ids[::-1])
    with (tmp_path / "pedigree/undirected_pairs.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        dict(sample_a="b", sample_b="a", relationship="parent_child", direction="unresolved", regime="budget")
    ]
    for parent, child, correct in [(0, 1, 1), (1, 0, 1), (2, 0, 0)]:
        truth = PedigreeTable(ids, (1,) * 4, tuple(ids[parent] if i == child else "na" for i in range(4)), ("nb",) * 4)
        metrics = pedigree_counts(ids, ped.calls, truth, ids, edges=ped.edges, undirected_pairs=ped.undirected_pairs)
        assert metrics["correct_undirected_pairs"] == correct
        assert metrics["correct_edges"] == metrics["correct_parent_states"] == 0


def _alleles(alleles):
    from haplotype_reconstruction.science.pedigree.junctions import local_evidence

    bins, width, sites = alleles.shape
    panel = np.ascontiguousarray(alleles.transpose(1, 0, 2).reshape(width, -1))
    u, q = local_evidence(panel, np.full(bins, sites, np.int64))
    offsets = np.arange(bins + 1, dtype=np.int64) * width**2
    return offsets, np.full(bins, width, np.int64), u.ravel(), q.ravel()


def test_same_copy_ids_different_snp_evidence_for_direction():
    raw, _, _, _ = _example()
    ends = np.array([6], np.int64)
    # The proposed donor changes from 0 to 1. Only resolvable 0 vs 1 differences
    # can make that contradict a single transmitted copy from a static child.
    for differences, expected in [(0, False), (1, False), (2, True), (5, True)]:
        alleles = np.zeros((6, 3, 8), np.int8)
        alleles[:, 1, :differences] = 1
        alleles[:, 2, :] = 1
        observed = scan.direction_conflicts(raw, ends, _alleles(alleles), np.array([0]), np.array([1]))
        assert observed.tolist() == [expected]
        alleles[:, 1, :] = -1
        observed = scan.direction_conflicts(raw, ends, _alleles(alleles), np.array([0]), np.array([1]))
        assert not observed[0]


def test_resolution_integral_matches_all_phases_in_masked_diploids():
    # With 4 sites the 16 equal-width intervals contain every possible transition.
    # Enumerate every assignment independently at each resolution, including ties.
    rng = np.random.default_rng(70559)
    raw = rng.integers(0, 4, size=(6, 5, 2), dtype=np.int16)
    raw[1, 3, 0] = -1
    raw[2, 1, 1] = -1
    alleles = rng.integers(0, 2, size=(5, 4, 4), dtype=np.int8)
    alleles[1, 1] = -1
    ev = _alleles(alleles)
    u, q = (arr.reshape(5, 4, 4) for arr in ev[2:])
    children = np.arange(6)
    donors = np.roll(children, 1)
    for child, donor in zip(children, donors, strict=True):
        valid = np.flatnonzero((raw[[child, donor]] >= 0).all(axis=(0, 2)))
        for level in (np.arange(16) + 0.5) / 16:
            rejected = u > level
            supported = level >= (1.0 - (q - u))
            variants = []
            for order in product((0, 1), repeat=len(valid)):
                costs = loss = 0
                for i, k in enumerate(valid):
                    x, y = raw[child, k, order[i]], raw[child, k, 1 - order[i]]
                    if i:
                        p = valid[i - 1]
                        a, b = raw[child, p, order[i - 1]], raw[child, p, 1 - order[i - 1]]
                        costs += int(rejected[k, a, x] or rejected[p, a, x])
                        costs += int(rejected[k, b, y] or rejected[p, b, y])
                    r, s = raw[donor, k]
                    loss += int(rejected[k, x, r] and rejected[k, x, s] and (supported[k, y, r] or supported[k, y, s]))
                variants.append((costs, loss))
            expected = min(variants)[1]
            observed = scan._transmission_conflicts(raw, np.array([5]), ev, int(child), int(donor), level)
            assert observed[:2] == (expected, int(expected > 0))
