"""Mapped transmission evidence and the graph of possible parent claims."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.pedigree import PreparedChromosome, ReferenceComponent
from haplotype_reconstruction.science.pedigree import budget, budget_release, prepare
from haplotype_reconstruction.science.pedigree.budget import lineage, mapped, parameters as col, scan
from haplotype_reconstruction.science.pedigree.material_parameters import MaterialParameters
from haplotype_reconstruction.stages.pedigree import model_data
from tests.support.pedigree import identical_evidence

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
    evidence = np.zeros((n, 9))
    evidence[:, [mapped.SINGLE_PATH, mapped.EITHER_PATH]] = 30.0
    evidence[[2, 3, 4, 8], mapped.TRIO] = col.LATER_BOUNDARY + 1
    evidence[5:8, mapped.OPEN] = col.OPEN_BOUNDARY + 1
    kind = np.array([col.KIND_ZERO] * 2 + [col.KIND_PAIR] * 3 + [col.KIND_UNRESOLVED] * 4)
    edges = pair.copy()
    edges[8] = -1
    return dict(
        x=x, pair=pair, evidence=evidence, cycles=np.zeros((3, n), dtype=bool),
        kind=kind, edges=edges, risks=np.ones((n, 4)), second=np.zeros((n, n), dtype=bool),
        undirected=(),
    )


def test_resolved_ancestry_allows_the_next_generation_and_keeps_open_counts():
    f = _family()
    lineage.refine(**f)
    np.testing.assert_array_equal(f["kind"][5:], [col.KIND_PARTIAL] * 3 + [col.KIND_PAIR])
    np.testing.assert_array_equal(f["edges"][5:], [[2, -1], [3, -1], [4, -1], [3, 2]])
    assert not f["second"].any()
    # Assigned group risks are copied without arithmetic.
    assert np.all(f["risks"][5:8, col.KIND_PARTIAL] == col.BUDGET_CONSTANTS.qualified_partial_risk)
    assert f["risks"][8, col.KIND_PAIR] == col.BUDGET_CONSTANTS.qualified_pair_risk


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


@pytest.mark.parametrize("reason", ["weak_anchor", "unresolved", "cycle", "undirected", "weak_open", "second"])
def test_open_count_requires_an_unambiguous_donor_and_no_graph_veto(reason):
    f = _family()
    if reason == "weak_anchor":
        f["evidence"][2, mapped.TRIO] = col.TRIO_BOUNDARY - 1
    elif reason == "unresolved":
        f["kind"][2] = col.KIND_UNRESOLVED
        f["edges"][2] = -1
        f["cycles"][0, 2] = True
    elif reason == "cycle":
        f["cycles"][2, 5] = True
    elif reason == "undirected":
        f["undirected"] = ((2, 5),)
    elif reason == "second":
        f["second"][6, 5] = True
    else:
        f["evidence"][5, mapped.OPEN] = col.OPEN_BOUNDARY - 1
    lineage.refine(**f)
    assert f["kind"][5] == col.KIND_UNRESOLVED
    assert np.all(f["edges"][5] == -1)
    assert f["kind"][7] == col.KIND_PARTIAL


def test_withdrawal_does_not_substitute_another_claim_or_propagate_a_count():
    f = _family()
    evidence = f["evidence"]
    evidence[2:5, mapped.SPAN] = 2.0
    evidence[2, mapped.RETAIN] = -100.0
    mapped.withdraw.py_func(evidence, f["kind"], f["edges"], f["cycles"][0])
    assert f["cycles"][0, 2]
    lineage.refine(**f)
    assert np.all(f["kind"][[2, 5, 8]] == col.KIND_UNRESOLVED)
    assert np.all(f["edges"][[2, 5, 8]] == -1)
    assert np.all(f["kind"][3:5] == col.KIND_PAIR)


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


def test_only_the_name_relying_on_the_rejected_anchor_is_vetoed():
    f = _family()
    # Donor 2 would need a new pair. Its proposed parent 0 already has
    # an edge back to 2, so that statement and its support must go.
    f["kind"][2] = col.KIND_UNRESOLVED
    f["edges"][2] = -1
    f["kind"][0] = col.KIND_SINGLE
    f["edges"][0, 0] = 2
    lineage.refine(**f)
    assert f["kind"][2] == col.KIND_UNRESOLVED
    assert np.all(f["edges"][5] == -1)
    assert f["kind"][5] == col.KIND_UNRESOLVED
    # Donors 3 and 4 have independent supported trios. Neither depends on 2.
    np.testing.assert_array_equal(f["edges"][6:8], [[3, -1], [4, -1]])
    assert np.all(f["kind"][6:8] == col.KIND_PARTIAL)


def _comparisons(raw, span, local=None):
    n, bins = raw.shape[:2]
    if local is None:
        local = identical_evidence(raw)
    stats = scan.scan(local, raw, np.array([bins]))
    x = np.zeros((n, col.X_WIDTH))
    x[:, col.X_SINGLE_DONOR] = -1
    x[0, col.X_SINGLE_DONOR] = 1
    return stats, mapped.ranks(raw, span, x, *stats[:7], local, np.flatnonzero(span == 0) + 1, np.array([bins]))


@pytest.mark.parametrize("missing", [1, 3])
def test_coverage_is_not_an_identity_difference(missing):
    raw = np.repeat(np.array([[[0, 2]], [[0, 1]], [[2, 3]], [[0, 4]], [[5, 6]]], np.int16), 100, axis=1)
    raw[missing, -1] = -1
    span = np.r_[np.full(99, 0.01), 0.0]
    stats, evidence = _comparisons(raw, span)
    assert set(stats[0][0]) == {2, 4 - missing}
    assert stats[2][0] < stats[3][0]
    assert not np.isfinite(evidence[0, mapped.TRIO])
    assert not np.isfinite(evidence[0, mapped.OPEN])
    raw[missing, :50, 0] = 5
    _, evidence = _comparisons(raw, span)
    assert evidence[0, mapped.TRIO] > col.TRIO_BOUNDARY


@pytest.mark.parametrize("bins", [511, 512])
def test_callable_span_drops_both_intervals_at_a_missing_endpoint(bins):
    raw = np.repeat(np.array([[[0, 2]], [[0, 1]], [[2, 3]], [[4, 5]]], np.int16), bins, axis=1)
    raw[1, 2] = -1
    span = np.r_[np.full(bins - 1, 1 / (bins - 1)), 0.0]
    span[5] = 0.0
    _, evidence = _comparisons(raw, span)
    assert evidence[0, mapped.TRIO] > col.TRIO_BOUNDARY
    # One boundary and two missing-endpoint intervals. Allow accumulation roundoff.
    np.testing.assert_allclose(evidence[0, mapped.SPAN], (bins - 4) / (bins - 1), rtol=1e-9, atol=1e-10)


def _spans(genetic_map):
    def component(n):
        return prepare._apply_map(ReferenceComponent(
            centers=np.arange(n, dtype=np.int64) * 1_000_000,
            named_alleles=np.eye(n, dtype=np.int8),
            bin_sizes=np.ones(n, dtype=np.int64),
            state_classes=np.zeros((4, n, 2), dtype=np.int16),
        ), genetic_map)

    prepared = PreparedChromosome(contig="c", component_count=2, components=(component(4), component(1)))
    return np.concatenate(budget_release.interval_lengths(prepared, MaterialParameters()))


def test_prepared_map_plateaus_endpoints_and_singletons():
    positions = np.arange(4) * 1e6
    spans = _spans(ChromosomeGeneticMap("c", positions, np.array([0., 0., 10., 25.])))
    # Haldane round-trip, distances are in Morgans. Tolerance covers exp/log roundoff.
    np.testing.assert_allclose(spans, [0., 0.1, 0.15, 0., 0.], rtol=1e-9, atol=1e-10)
    assert not np.any(spans[[0, 3, 4]])
    fallback = _spans(ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0))
    np.testing.assert_allclose(fallback, [0.05, 0.05, 0.05, 0., 0.], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("mode", ["flat", "zero_rate", "capped"])
def test_empty_exposure_or_incomplete_search_preserves_original_decisions(monkeypatch, mode):
    if mode == "capped":
        monkeypatch.setattr(budget, "TRIO_SCAN_CANDIDATE_CAP", 3)
        spans = _spans(ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0))
    elif mode == "flat":
        spans = _spans(ChromosomeGeneticMap("c", np.array([0., 3e6]), np.zeros(2)))
    else:
        spans = _spans(ChromosomeGeneticMap("c", default_rate_cm_per_mb=0.0))
    assert bool(np.any(spans)) == (mode == "capped")
    raw = np.random.default_rng(458).integers(0, 4, size=(5, 5, 2), dtype=np.int16)
    arrays = raw, np.array([4, 1]), 1, identical_evidence(raw)
    options = dict(curves=model_data.tables(), model=model_data.models())
    original = budget.predict(*arrays, **options)
    observed = budget.predict(*arrays, interval_morgans=spans, **options)
    for key in ("kind", "edges", "second_set", "undirected_pairs"):
        np.testing.assert_array_equal(getattr(observed, key), getattr(original, key))
    if mode != "capped":
        spans[3] = 1.
        with pytest.raises(ValueError, match="separate painting components"):
            budget.predict(*arrays, interval_morgans=spans, **options)


@pytest.mark.parametrize("dependent", [False, True])
def test_only_new_pairs_with_newly_established_ancestors_need_the_later_rank(dependent):
    f = _family()
    f["evidence"][8, mapped.TRIO] = (col.TRIO_BOUNDARY + col.LATER_BOUNDARY) / 2
    if dependent:
        f["kind"][2] = col.KIND_UNRESOLVED
        f["edges"][2] = -1
    lineage.refine(**f)
    assert f["kind"][2] == col.KIND_PAIR
    assert f["kind"][8] == (col.KIND_UNRESOLVED if dependent else col.KIND_PAIR)


@pytest.mark.parametrize("missing", [1, 3])
def test_no_trio_advantage_when_the_winners_only_conflicting_bin_is_missing(missing):
    raw = np.repeat(np.array([[[0, 2]], [[0, 1]], [[2, 3]], [[0, 4]], [[5, 6]]], np.int16), 100, axis=1)
    raw[0, -1, 0] = 6
    raw[missing, -1] = -1
    stats, evidence = _comparisons(raw, np.r_[np.full(99, 0.01), 0.0])
    assert set(stats[0][0]) == {2, missing}
    assert stats[2][0] < stats[3][0]
    assert not np.isfinite(evidence[0, mapped.TRIO])


def test_labelled_intervals_without_local_snp_evidence_contribute_no_exposure():
    raw = np.repeat(np.array([[[0, 2]], [[0, 1]], [[2, 3]], [[4, 5]]], np.int16), 100, axis=1)
    ev = identical_evidence(raw)
    for weight in ev[2:]:
        weight[ev[0][50]:] = 0.0
    span = np.zeros(100)
    span[55:95] = 0.01
    _, z = _comparisons(raw, span, ev)
    assert not z[0, mapped.SPAN]
    assert not np.isfinite(z[0, mapped.TRIO])
    _, z = _comparisons(raw, span[::-1].copy(), ev)
    assert z[0, mapped.SPAN] > 0


def test_independent_assortment_without_an_exchange_cannot_establish_an_open_donor():
    # Both unobserved parents may be children of 1. The two copies of
    # sample 1 match on different chromosomes without a single exchange.
    raw = np.repeat(np.array([[[0, 2]], [[0, 1]], [[0, 4]], [[1, 5]], [[6, 7]]], np.int16), 100, axis=1)
    raw[0, 50:, 0] = 1
    local = identical_evidence(raw)
    stats = scan.scan(local, raw, np.array([50, 100]))
    x = np.zeros((5, col.X_WIDTH))
    x[:, col.X_SINGLE_DONOR] = -1
    x[0, col.X_SINGLE_DONOR] = 1
    for distance in (1e-8, 0.01):
        span = np.tile(np.r_[np.full(49, distance), 0.0], 2)
        evidence = mapped.ranks(raw, span, x, *stats[:7], local, np.flatnonzero(span == 0) + 1, np.array([50, 100]))
        assert not np.isfinite(evidence[0, mapped.OPEN])
        calls = budget.predict(raw, [50, 50], 2, local, interval_morgans=span,
                               curves=model_data.tables(), model=model_data.models())
        assert 1 not in calls.edges[0]


def test_exchange_on_a_plateau_cannot_support_an_open_name():
    raw = np.repeat(np.array([[[0, 2]], [[0, 1]], [[0, 4]], [[1, 5]], [[6, 7]]], np.int16), 100, axis=1)
    raw[0, 50:, 0] = 1
    span = np.r_[np.full(99, 0.01), 0.]
    _, changing = _comparisons(raw, span)
    assert changing[0, mapped.OPEN] > col.OPEN_BOUNDARY
    span[49] = 0.0
    _, flat = _comparisons(raw, span)
    assert not np.isfinite(flat[0, mapped.OPEN])


def test_exact_common_evidence_tie_does_not_round_to_a_lead():
    from haplotype_reconstruction.science.pedigree import junctions

    # The conflict mass is exactly one half, which can round down when
    # reconstructed from two rounded rates. The competitor ties this bound.
    bins = 49
    raw = np.repeat(np.array([[[0, 3]], [[0, 1]], [[3, 2]], [[0, 0]]], np.int16), bins, axis=1)
    raw[[2, 3], -2] = 3
    raw[1, -1] = 3
    alleles = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.int8), (1, bins))
    conflict, support = junctions.local_evidence(alleles, np.full(bins, 2, np.int64))
    local = np.arange(bins + 1) * 16, np.full(bins, 4), conflict.ravel(), support.ravel()
    stats, evidence = _comparisons(raw, np.r_[np.full(bins - 1, 0.1), 0.], local)
    assert set(stats[0][0]) == {1, 2}
    assert not np.isfinite(evidence[0, mapped.TRIO])


def test_each_reverse_comparison_must_be_observed():
    raw = np.repeat(np.array([[[0, 2]], [[0, 1]], [[2, 3]], [[4, 5]]], np.int16), 100, axis=1)
    local = identical_evidence(raw)
    span = np.r_[np.full(99, 0.01), 0.]
    stats, observed = _comparisons(raw, span, local)
    assert observed[0, mapped.TRIO] > col.TRIO_BOUNDARY
    stats[4][1, 0] = 2.0  # The scan sentinel for an unavailable reverse comparison.
    x = np.zeros((4, col.X_WIDTH))
    x[:, col.X_SINGLE_DONOR] = -1
    missing = mapped.ranks(raw, span, x, *stats[:7], local, np.empty(0, np.int64), np.array([raw.shape[1]]))
    assert not np.isfinite(missing[0, mapped.TRIO])


@pytest.mark.parametrize("either", [False, True])
def test_grandparent_information_matches_explicit_inheritance_paths(either):
    # Enumerate the 2 or 4 ordered inheritance states without combining carriers.
    support = np.array([1., 1., 1., 1., 1., 0., 1., 1.])
    spans = np.array([0.1, 0.23, 0., 0., 0.09, 0.15, 0.3, 0.])
    ends = np.array([4, 8])
    result = mapped._inheritance_information(support, spans, ends, either)
    states = 4 if either else 2
    survival = 1.0
    # No transition across a plateau or across a block of missing observations.
    for steps in ([0.1, 0.23, 0.0], [0., 0.3]):
        weights = np.full(states, 1.0 / states)
        weights[0] = 0.
        for distance in steps:
            r = 0.5 * (1.0 - np.exp(-2 * distance))
            transition = np.array([[1.0 - r, r], [r, 1.0 - r]])
            weights = weights @ (np.kron(transition, transition) if either else transition)
            weights[0] = 0.
        survival *= weights.sum()
    # Accumulation in log space versus probability space.
    np.testing.assert_allclose(np.exp(-result), survival, rtol=1e-9, atol=1e-10)


def test_a_component_break_does_not_reset_assortment():
    support = np.ones(4)
    lengths = np.array([0.2, 0., 0.3, 0.])
    together = mapped._inheritance_information(support, lengths, np.array([4]), False)
    separate = mapped._inheritance_information(support, lengths, np.array([2, 4]), False)
    # The same map, with one extra independent segregation. Allow log roundoff.
    np.testing.assert_allclose(separate - together, np.log(2.), rtol=1e-9, atol=1e-10)
    support[2:] = 0.
    no_data = mapped._inheritance_information(support, lengths, np.array([2, 4]), False)
    np.testing.assert_allclose(no_data, -np.log(0.25 * (1 + np.exp(-0.4))), rtol=1e-9, atol=1e-10)


def test_transmission_evidence_precedes_graph_propagation():
    f = _family()
    f["kind"][2] = col.KIND_UNRESOLVED
    f["edges"][2] = -1
    f["evidence"][2, mapped.SINGLE_PATH] = 0.
    f["evidence"][6, mapped.EITHER_PATH] = 0.
    lineage.refine(**f)
    # The rejected trio cannot anchor an open name or a subsequent pair.
    assert np.all(f["kind"][[2, 5, 6, 8]] == col.KIND_UNRESOLVED)
    assert f["kind"][7] == col.KIND_PARTIAL
