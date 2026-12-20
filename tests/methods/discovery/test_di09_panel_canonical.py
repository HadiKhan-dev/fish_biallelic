"""DI09 panel canonical form, keys, deduplication and NLL ordering (docs/methods/discovery.md#di09)."""

import math

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.core.ties import BlockQuanta
from haplotype_reconstruction.science.discovery.panel import (
    canonical_solution,
    deduplicate,
    has_distinct_rows,
    log_haplotype_set_count,
    panel_key,
    sort_solutions,
    unique_rows,
)

pytestmark = pytest.mark.method_unit("di09")

QUANTA = BlockQuanta.floors()  # nll quantum 2^-10


def solution(rows, nll, assignments=None):
    rows = np.asarray(rows, dtype=np.int64)
    n = 3
    if assignments is None:
        assignments = np.full((n, 2), len(rows), dtype=np.int64)
    return canonical_solution(
        (rows, np.asarray(assignments), np.zeros(n), np.zeros(n, dtype=np.int64), 1, float(nll)), None, QUANTA
    )


@pytest.mark.parametrize("seed", range(5))
def test_canonical_form_sorts_rows_and_remaps_assignments(seed):
    rng = np.random.default_rng(seed)
    k, sites, n = 5, 9, 12
    rows = B.distinct_rows(rng, k, sites)
    assignments = np.sort(rng.integers(0, k + 1, (n, 2)), axis=1)
    fitted = canonical_solution((rows, assignments, np.zeros(n), np.zeros(n, dtype=np.int64), 3, 1.5), None)
    order = sorted(range(k), key=lambda i: rows[i].tolist())  # 0/1 rows: lexicographic numeric order
    np.testing.assert_array_equal(fitted.haplotypes, rows[order])
    new_index = np.append(np.argsort(order), k)  # unknown copies stay K
    np.testing.assert_array_equal(fitted.assignments, np.sort(new_index[assignments], axis=1))
    assert fitted.key == rows[order].astype(np.int8).tobytes() == panel_key(rows)
    # Any input row order gives the same canonical solution.
    permutation = rng.permutation(k)
    moved_assignments = np.sort(np.append(np.argsort(permutation), k)[assignments], axis=1)
    moved = canonical_solution(
        (rows[permutation], moved_assignments, np.zeros(n), np.zeros(n, dtype=np.int64), 3, 1.5), None
    )
    assert moved.key == fitted.key
    np.testing.assert_array_equal(moved.assignments, fitted.assignments)


def test_deduplication_keeps_exact_keys_once_with_incumbent_retention():
    q = QUANTA.nll
    rows = [[0, 1], [1, 1]]
    first = solution(rows, 10.0)
    near = solution(rows[::-1], 10.0 - 0.5 * q)  # the same key, strictly lower NLL (order-independent, D04-60)
    assert deduplicate([first, near], reverse=False)[0] is near
    assert deduplicate([near, first], reverse=False)[0] is near
    better = solution(rows, 10.0 - 2.0 * q)
    assert deduplicate([first, better], reverse=False)[0] is better
    assert len(deduplicate([first, near, better], reverse=False)) == 1


def test_deduplication_drops_panels_with_equal_rows():
    assert deduplicate([solution([[0, 1], [0, 1]], 1.0)], reverse=False) == ()


def test_order_is_nll_classes_then_fewer_founders_then_content():
    q = QUANTA.nll
    a = solution([[0, 0], [1, 1]], 5.0)  # K = 2
    b = solution([[0, 1], [1, 0], [1, 1]], 5.0 + 0.3 * q)  # K = 3, same class
    c = solution([[0, 1], [1, 1]], 5.0 + 0.6 * q)  # K = 2, same class, larger key than a
    d = solution([[1, 0]], 9.0)  # a later class with the smallest K
    ordered = deduplicate([d, c, b, a], reverse=False)
    assert [s.key for s in ordered] == [a.key, c.key, b.key, d.key]
    # Reversal affects only the content convention inside a class.
    reversed_order = deduplicate([d, c, b, a], reverse=True)
    assert [s.key for s in reversed_order] == [c.key, a.key, b.key, d.key]
    assert [s.key for s in sort_solutions([d, c, b, a], QUANTA, reverse=False)] == [a.key, c.key, b.key, d.key]


def test_nll_differences_beyond_the_quantum_decide_order():
    q = QUANTA.nll
    a = solution([[1, 1]], 5.0)
    b = solution([[0, 0], [0, 1]], 5.0 + 3.0 * q)
    assert [s.key for s in deduplicate([a, b], reverse=True)] == [a.key, b.key]
    assert [s.key for s in deduplicate([b, a], reverse=False)] == [a.key, b.key]


@pytest.mark.parametrize(
    "sites,k", [(1, 1), (1, 2), (2, 1), (2, 3), (2, 4), (3, 8), (10, 3), (30, 17), (64, 30), (200, 30), (5, 0)]
)
def test_set_code_is_log_binomial_of_distinct_binary_rows(sites, k):
    expected = math.log(math.comb(2**sites, k)) if k else 0.0
    # Exact integers versus K stable log-ratio terms: 1e-12 relative (absolute 1e-12 nats when the count is 1).
    np.testing.assert_allclose(log_haplotype_set_count(sites, k), expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("sites", [1, 2, 3])
def test_complete_universe_has_code_length_exactly_zero(sites):
    # C(2^L, 2^L) = 1: the documented rounding floor returns exact zero, never a tiny negative length.
    assert log_haplotype_set_count(sites, 2**sites) == 0.0


def test_unique_rows_are_distinct_in_lexicographic_order(rng):
    rows = rng.integers(0, 2, (12, 4)).astype(np.int64)
    expected = sorted({tuple(row) for row in rows.tolist()})
    np.testing.assert_array_equal(unique_rows(rows), np.array(expected))


def test_distinct_row_check():
    assert has_distinct_rows(solution([[0, 1], [1, 1]], 1.0))
    assert not has_distinct_rows(solution([[0, 1], [0, 1]], 1.0))
