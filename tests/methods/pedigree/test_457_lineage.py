"""Long-panel transmission evidence and the graph of possible parent claims."""

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree.budget import graph_release, lineage, parameters as col

pytestmark = pytest.mark.method_unit("pd18")


def _family():
    # Three siblings (2, 3, 4) have resolved parents (0, 1). Each transmits
    # to a different child (5, 6, 7). Child 8 is a joint child of 2 and 3.
    n = 9
    pair = np.full((n, 2), -1, dtype=int)
    pair[2:5] = (1, 0)
    pair[8] = (3, 2)
    x = np.zeros((n, col.X_WIDTH))
    x[:, col.X_SINGLE_DONOR] = -1
    x[5:8, col.X_SINGLE_DONOR] = (2, 3, 4)
    for i in (2, 3, 4, 8):
        x[i, col.X_PAIR_GAP] = 0.12
        x[i, col.X_PAIR_REVERSE] = 0.15
        x[i, col.X_PAIR_COVERAGE] = 0.9
    d = np.zeros((n, n, col.D_DONOR_HET + 1))
    d[:, :, col.D_KNOWN] = 900
    d[:, :, col.D_INCOMPATIBLE] = 100
    d[:, :, col.D_DONOR_HET] = 650
    d[:, :, col.D_EXPOSED] = 200
    d[:, :, col.D_FORCED_EXCHANGES] = 5
    for child, donor in [(5, 2), (6, 3), (7, 4), (8, 3), (8, 2)] + [(i, j) for i in (2, 3, 4) for j in (0, 1)]:
        d[child, donor, col.D_INCOMPATIBLE] = d[donor, child, col.D_INCOMPATIBLE] = 0
        d[donor, child, col.D_DONOR_CHANGES] = 12
    kind = np.array([col.KIND_ZERO] * 2 + [col.KIND_PAIR] * 3 + [col.KIND_UNRESOLVED] * 4)
    edges = pair.copy()
    edges[8] = -1
    return dict(
        x=x, pair=pair, d=d, h=24, bins=1000, cycles=np.zeros((3, n), dtype=bool),
        kind=kind, edges=edges, risks=np.ones((n, 4)), second=np.zeros((n, n), dtype=bool),
        undirected=(), pair_risk=0.0002, partial_risk=0.0004,
    )


def test_resolved_ancestry_allows_the_next_generation_and_keeps_open_counts():
    f = _family()
    lineage.refine(**f)
    np.testing.assert_array_equal(f["kind"][5:], [col.KIND_PARTIAL] * 3 + [col.KIND_PAIR])
    np.testing.assert_array_equal(f["edges"][5:], [[2, -1], [3, -1], [4, -1], [3, 2]])
    assert not f["second"].any()
    # Assigned group risks are copied without arithmetic.
    assert np.all(f["risks"][5:8, col.KIND_PARTIAL] == f["partial_risk"])
    assert f["risks"][8, col.KIND_PAIR] == f["pair_risk"]


@pytest.mark.parametrize("already_named", [False, True])
def test_both_donors_gain_counts_in_the_same_pass(already_named):
    f = _family()
    f["kind"][2:4] = col.KIND_UNRESOLVED
    f["edges"][2:4] = -1
    if already_named:
        f["kind"][8] = col.KIND_PAIR
        f["edges"][8] = (3, 2)
    lineage.refine(**f)
    np.testing.assert_array_equal(f["edges"][2:4], [[1, 0], [1, 0]])
    np.testing.assert_array_equal(f["edges"][5:], [[2, -1], [3, -1], [4, -1], [3, 2]])
    np.testing.assert_array_equal(f["kind"][5:], [col.KIND_PARTIAL] * 3 + [col.KIND_PAIR])
    # The two classes receive their stored group allowances without arithmetic.
    bounds = col.BUDGET_CONSTANTS
    expected = bounds.regraded_pair_risk if already_named else bounds.later_pair_risk
    assert f["risks"][8, col.KIND_PAIR] == expected
    assert not f["second"].any()


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("bridge", ["none", "single", "second", "undirected"])
def test_ancestor_veto_propagates_to_later_trios(shuffled, bridge):
    # 2, 3, 4 are successive children rooted at 0 and 1. The cycle 5 <-> 6
    # has no support independent of itself, so it cannot qualify 7 either.
    pair = np.array([[-1, -1], [-1, -1], [0, 1], [2, 1], [3, 0], [6, 0], [5, 1], [6, 1]])
    edges = np.full_like(pair, -1)
    second = np.zeros((8, 8), bool)
    ambiguous = ()
    if bridge == "single":
        edges[0, 0] = 2
    elif bridge == "second":
        edges[0, 0] = 5
        second[0, 2] = True
    elif bridge == "undirected":
        edges[0, 0] = 5
        ambiguous = ((5, 2),)
    order = np.array([4, 7, 6, 1, 0, 3, 2, 5]) if shuffled else np.arange(8)
    inverse = np.argsort(order)
    remap = np.append(inverse, -1)
    exact = order < 2
    result = lineage._later_pairs(
        remap[pair[order]], ~exact, exact, remap[edges[order]], second[np.ix_(order, order)],
        [(inverse[i], inverse[j]) for i, j in ambiguous],
    )
    expected = [2, 3, 4] if bridge == "none" else []
    np.testing.assert_array_equal(np.flatnonzero(result[inverse]), expected)


@pytest.mark.parametrize("reason", ["close_relative", "missing_ancestor", "cycle", "undirected", "rival", "sparse"])
def test_no_marginal_replication_through_an_unsupported_donor(reason):
    f = _family()
    if reason == "close_relative":
        # 6 resembles 5 over most of its callable mass, but contradicts 5's donor.
        f["d"][5, 6, col.D_IDENTICAL] = f["d"][6, 5, col.D_IDENTICAL] = 600
    elif reason == "missing_ancestor":
        f["d"][5, 0, col.D_KNOWN] = 200
    elif reason == "cycle":
        f["cycles"][2, 5] = True
    elif reason == "undirected":
        f["undirected"] = ((2, 5),)
    elif reason == "rival":
        f["d"][5, 3, col.D_INCOMPATIBLE] = 2
    else:
        f["h"] = 16
    lineage.refine(**f)
    assert np.all(f["kind"][5:8] == col.KIND_UNRESOLVED)
    assert np.all(f["edges"][5:8] == -1)


@pytest.mark.parametrize("contigs, noisy, withdrawn", [(11, False, False), (24, True, False), (24, False, True)])
def test_weak_pair_withdrawal_does_not_substitute_another_claim(contigs, noisy, withdrawn):
    f = _family()
    f["x"][2, col.X_PAIR_GAP] = 0.04
    f["x"][2, col.X_PAIR_ERROR] = 0.04
    if noisy:
        f["x"][3:5, col.X_PAIR_ERROR] = 0.02
    f["d"][2, 1, col.D_INCOMPATIBLE] = 30
    f["h"] = contigs
    graph_release._exclude_weak_pairs.py_func(
        f["x"], f["pair"], f["d"], contigs, f["bins"], f["kind"], f["edges"], f["cycles"][0],
    )
    assert f["cycles"][0, 2] == withdrawn
    assert np.all(f["kind"][:2] == col.KIND_ZERO)
    lineage.refine(**f)
    assert f["kind"][2] == (col.KIND_UNRESOLVED if withdrawn else col.KIND_PAIR)
    if withdrawn:
        assert np.all(f["edges"][2] == -1)
        assert f["kind"][8] == col.KIND_UNRESOLVED


def test_cycle_check_uses_joint_proposals_and_possible_second_parents():
    edges = np.full((7, 2), -1, dtype=int)
    edges[1, 0] = 2
    second = np.zeros((7, 7), dtype=bool)
    second[1, [3, 4, 5]] = True
    proposed = np.full_like(edges, -1)
    proposed[0] = (1, 6)
    proposed[5, 0] = 0
    proposed[3, 0] = 4
    np.testing.assert_array_equal(
        lineage._acyclic(edges, second, (), proposed),
        [False, True, True, True, True, False, True],
    )


def test_bridge_with_unresolved_direction_vetoes_whole_pair():
    edges = np.full((5, 2), -1, dtype=int)
    edges[1, 0], edges[3, 0] = 2, 0
    proposed = np.full_like(edges, -1)
    proposed[0] = (1, 4)
    for bridge in ((2, 3), (3, 2)):
        safe = lineage._acyclic(edges, np.zeros((5, 5), bool), (bridge,), proposed)
        np.testing.assert_array_equal(safe, [False, True, True, True, True])


def test_rejected_anchor_cannot_supply_replication_for_other_names():
    f = _family()
    # Donor 2 would need a new pair. Its proposed parent 0 already has
    # an edge back to 2, so that statement and its support must go.
    f["kind"][2] = col.KIND_UNRESOLVED
    f["edges"][2] = -1
    f["kind"][0] = col.KIND_SINGLE
    f["edges"][0, 0] = 2
    lineage.refine(**f)
    assert f["kind"][2] == col.KIND_UNRESOLVED
    assert np.all(f["edges"][5:8] == -1)
    assert np.all(f["kind"][5:8] == col.KIND_UNRESOLVED)


def test_short_input_and_capped_search_keep_the_original_decisions(monkeypatch):
    for short in (True, False):
        f = _family()
        if short:
            f["bins"] = 80
        else:
            monkeypatch.setattr(col, "TRIO_SCAN_CANDIDATE_CAP", 4)
        before = f["kind"].copy(), f["edges"].copy()
        lineage.refine(**f)
        np.testing.assert_array_equal(f["kind"], before[0])
        np.testing.assert_array_equal(f["edges"], before[1])
