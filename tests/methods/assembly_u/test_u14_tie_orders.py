"""u14: assembly tie rules (per-kind quanta, tie-class orders, truncation, canonical order).

Spec (docs/methods/assembly.md#u14, core.ties and science.assembly.orders): assembly decision kinds use a power-of-two
quantum at least max(floor, factor x scale); single-linkage classes over exactly sorted values, content order inside a
class (reversed only under the convention reversal), value order inside a class wider than WIDE_CLASS_QUANTA x q;
linkage classes order the members of an ordinary likelihood tie before content; truncation keeps a whole cut class;
canonical founder order is the lexicographic order of row paths.
"""

import numpy as np
import pytest

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.science.assembly.orders import (
    canonical_order,
    canonical_rows,
    linkage_order,
    panel_key,
    path_class_order,
    path_codes,
    symmetric_members,
)

pytestmark = pytest.mark.method_unit("u14")

KINDS = {  # (floor, relative factor) as declared for the assembly kinds
    "refine_F": (2.0**-9, 2.0**-26), "join_ll": (2.0**-19, 2.0**-34), "join_ll_wide": (2.0**-19, 2.0**-30),
    "join_proxy": (2.0**-19, 2.0**-24), "beam": (2.0**-18, 2.0**-30), "count_margin": (2.0**-26, 0.0),
}


@pytest.mark.parametrize("kind", sorted(KINDS))
@pytest.mark.parametrize("scale", [0.0, 1.0, 3.7e3, 2.5e7, -8e9])
def test_assembly_quanta_are_continuous_above_floor_and_relative_target(kind, scale):
    floor, factor = KINDS[kind]
    q = ties.quantum(kind, scale)
    target = max(floor, factor * abs(scale))
    np.testing.assert_allclose(q, target, rtol=1e-9, atol=1e-10)


def test_unknown_assembly_kind_is_refused():
    with pytest.raises(KeyError):
        ties.quantum("no_such_kind", 1.0)
    with pytest.raises(ValueError):
        ties.policy("assembly.unnamed")


def test_canonical_order_is_stable_lexicographic(rng):
    rows = rng.integers(0, 3, size=(12, 4))
    rows[5] = rows[2]  # an exact duplicate
    order = canonical_order(rows)
    assert [tuple(r) for r in rows[order]] == sorted(tuple(r) for r in rows)
    assert list(order).index(2) < list(order).index(5)  # equal rows keep their input order
    sorted_rows, used = canonical_rows(rows)
    assert np.array_equal(sorted_rows, rows[used]) and np.array_equal(used, order)
    assert canonical_order(rows[:1]).tolist() == [0]


def test_panel_key_ignores_order_and_keeps_multiplicity():
    assert panel_key([[1, 2], [0, 3]]) == panel_key([[0, 3], [1, 2]])
    assert panel_key([[0, 3], [0, 3]]) != panel_key([[0, 3]])


def test_path_codes_order_rows_lexicographically(rng):
    paths = rng.integers(-2, 6, size=(40, 5))
    codes = path_codes(paths)
    assert [tuple(p) for p in paths[np.argsort(codes, kind="stable")]] == sorted(tuple(p) for p in paths)
    huge = np.array([[0, 0], [2**40, 2**40]])
    assert path_codes(huge) is None


def values_with_ties(rng, n, q):
    base = rng.normal(0, 30 * q, n)
    base[1] = base[0]  # an exact tie
    base[2] = base[0] + 0.5 * q  # a noise-level neighbour
    base[3] = base[4] - 0.25 * q
    return base


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_vectorised_path_classes_agree_with_core_tie_classes(rng, descending, reverse):
    q = 2.0**-10
    values = values_with_ties(rng, 30, q)
    # Distinct content keys make the order observable even inside an ordinary tie class.
    paths = np.stack(np.unravel_index(rng.choice(4**3, size=30, replace=False), (4, 4, 4)), axis=1)
    order, classes, wide, _ = path_class_order(values, paths, q, descending=descending, reverse=reverse)
    reference = ties.tie_classes(values, q, content=[tuple(p) for p in paths], descending=descending, reverse=reverse)
    assert order.tolist() == reference.order.tolist()
    assert classes.tolist() == reference.classes.tolist()
    assert wide == reference.wide_classes


def test_reversal_reverses_only_the_content_order_inside_classes(rng):
    q = 1.0
    values = np.array([5.0, 5.0, 5.0, 3.0, 3.0, 1.0])
    paths = np.array([[2, 0], [0, 1], [1, 1], [0, 0], [3, 3], [0, 0]])
    plain, classes, _, _ = path_class_order(values, paths, q, descending=True)
    flipped, classes_r, _, _ = path_class_order(values, paths, q, descending=True, reverse=True)
    assert classes.tolist() == classes_r.tolist() == [0, 0, 0, 1, 1, 2]
    assert plain.tolist() == [1, 2, 0, 3, 4, 5]  # content ascending inside each class
    assert flipped.tolist() == [0, 2, 1, 4, 3, 5]  # content descending; classes keep their value order


def test_leader_anchored_path_balls_prevent_wide_class_collapse():
    q = 1.0
    values = -np.arange(6) * 0.9  # consecutive gaps 0.9 q: leader-anchored balls split at distance > q
    paths = np.arange(6)[::-1, None]  # descending content: content order flips inside each 2-item ball
    order, classes, wide, _ = path_class_order(values, paths, q, descending=True, reverse=False)
    assert classes.tolist() == [0, 0, 1, 1, 2, 2] and wide == 0
    assert order.tolist() == [1, 0, 3, 2, 5, 4]
    order_r, classes_r, wide_r, _ = path_class_order(values, paths, q, descending=True, reverse=True)
    assert classes_r.tolist() == [0, 0, 1, 1, 2, 2] and wide_r == 0
    assert order_r.tolist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    "limit, cap, expected",
    [(3, None, [0, 1, 2]), (2, None, [0, 1]), (3, 3, [0, 1, 2]), (1, 1, [0])],
)
def test_truncation_uses_fixed_budget_retention(limit, cap, expected):
    # classes in decision order: {0, 1} then {2, 3} then {4}
    decision = ties.tie_classes([0.0, 0.0, 5.0, 5.0, 9.0], 1.0)
    kept = ties.truncate(list(range(5)), decision, limit, cap)
    assert kept == expected


def test_linkage_orders_members_of_a_likelihood_tie_before_content():
    likelihood = [-10.0, -10.0, -10.0, -20.0]
    contents = [(0, 0), (0, 1), (1, 1), (0, 2)]
    result = ties.tie_classes(likelihood, 1.0, content=contents, descending=True)
    links = [-5.0, -1.0, -5.0, 100.0]  # the high link of the losing class never lifts it
    assert linkage_order(result, links, contents) == [1, 0, 2, 3]
    assert symmetric_members(result, links) == []  # linkage decided
    tied_links = [-1.0, -1.0, -5.0, 0.0]
    assert linkage_order(result, tied_links, contents) == [0, 1, 2, 3]
    assert symmetric_members(result, tied_links) == [0, 1]  # a fully symmetric decision, taken by content
    assert linkage_order(result, tied_links, contents, reverse=True) == [1, 0, 2, 3]
    assert linkage_order(result, None, contents) == [0, 1, 2, 3]
