"""LS04: context dictionary code, the shortest description (docs/methods/selection.md#ls04).

Spec: a context founder claiming a panel row costs the edit-ball code log V(n_f, d), V(n, d) = sum_{j<=d} C(n, j),
over its n_f called sites (d differing called sites); a free row costs its own code as a haplotype drawn from the
cohort (its alleles under the block's cohort ALT frequencies), n free rows minus log n!; the description of a panel is
the cheapest assignment of rows to claims or freedom for every number of claims; the number is the largest within the
description tie tolerance (DESCRIPTION_TIE relative, scaled by max(1, |code|)) of the shortest total; matched pairs
are canonical in content; founders with equal rows and called masks deduplicate to a single claimer; exact descriptions
are cached by panel content, the bounded memo clearing and recomputing exact values when full; one residual-network
matching pass on the incumbent gives exact one-row drop and add descriptions.
"""

import itertools
import math

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.objective import (
    ContextFounders,
    ContextScreen,
    edit_ball_code,
    matching_costs,
)
from haplotype_reconstruction.science.selection.parameters import DESCRIPTION_MEMO_ENTRIES, DESCRIPTION_TIE

pytestmark = pytest.mark.method_unit("ls04")


def _ball(n, d):
    return math.log(sum(math.comb(n, j) for j in range(min(d, n) + 1))) if d > 0 else 0.0


@pytest.mark.parametrize("n", [1, 2, 5, 12, 40])
def test_edit_ball_code_closed_form_and_monotone(n):
    codes = [edit_ball_code(n, d) for d in range(n + 1)]
    # Logs of exact integer sums: 1e-12 relative is far above rounding.
    np.testing.assert_allclose(codes, [_ball(n, d) for d in range(n + 1)], rtol=1e-9, atol=1e-10)
    assert codes[0] == 0.0
    assert codes[-1] == n * math.log(2.0)  # the whole space, returned exactly
    assert np.all(np.diff(codes) > 0)  # increasing in d (unlike log C(n, d))


def _brute_matchings(cost):
    """Minimum total cost of every matching size by enumeration."""
    f_count, k = cost.shape
    best = [0.0]
    for m in range(1, min(f_count, k) + 1):
        value = math.inf
        for founders in itertools.combinations(range(f_count), m):
            for rows in itertools.permutations(range(k), m):
                value = min(value, sum(cost[f, r] for f, r in zip(founders, rows)))
        best.append(value)
    return best


@pytest.mark.parametrize("seed", range(6))
def test_matching_costs_are_minimum_for_every_size(seed):
    rng = np.random.default_rng(seed)
    f_count, k = int(rng.integers(1, 5)), int(rng.integers(1, 5))
    cost = rng.integers(0, 6, size=(f_count, k)).astype(float) + rng.uniform(0, 1, size=(f_count, k)) * (seed % 2)
    result = matching_costs(cost)
    assert len(result) == min(f_count, k) + 1
    np.testing.assert_allclose([total for total, _ in result], _brute_matchings(cost), rtol=1e-9, atol=1e-10)
    for m, (total, assignment) in enumerate(result):
        matched = assignment[assignment >= 0]
        assert len(matched) == m and len(set(matched.tolist())) == m  # each row claimed at most once
        np.testing.assert_allclose(sum(cost[f, r] for f, r in enumerate(assignment) if r >= 0), total, rtol=1e-9)


def _brute_description(founders, panel, site_frequency=None):
    """(free rows, description in nats) of the documented shortest description, by enumeration of every partial
    matching of unique context founders to rows: the matched pairs' edit codes plus the free rows' own codes minus
    log(free!)."""
    called = founders >= 0
    keep_mask = called.any(axis=1)
    seen: set[tuple[bytes, bytes]] = set()
    kept = []
    for idx in np.flatnonzero(keep_mask):
        masked = np.where(called[idx], founders[idx], -1)
        key = (masked.tobytes(), called[idx].tobytes())
        if key not in seen:
            seen.add(key)
            kept.append(int(idx))
    founders, called = founders[kept], called[kept]
    k, length = panel.shape
    own = B.row_codes(panel, site_frequency)
    n_called = called.sum(axis=1)
    distance = ((founders[:, None, :] != panel[None, :, :]) & called[:, None, :]).sum(axis=2)
    totals = []
    for m in range(min(len(founders), k) + 1):
        value = math.inf
        for chosen in itertools.combinations(range(len(founders)), m):
            for rows in itertools.permutations(range(k), m):
                edits = sum(_ball(int(n_called[f]), int(distance[f, r])) for f, r in zip(chosen, rows))
                free_rows = [r for r in range(k) if r not in rows]
                value = min(value, edits + sum(own[r] for r in free_rows) - math.lgamma(len(free_rows) + 1.0))
        totals.append(value)
    best = min(totals)
    m = max(size for size, total in enumerate(totals) if total <= best + DESCRIPTION_TIE * max(1.0, abs(best)))
    return k - m, totals[m]


def _random_context(rng, k, f_count, length, missing=0.2):
    panel = B.distinct_rows(rng, k, length)
    # Founders near panel rows (small edit distances) or random, with uncalled cells.
    founders = panel[rng.integers(0, k, size=f_count)].copy()
    founders[rng.random(founders.shape) < 0.15] ^= 1
    founders[rng.random(founders.shape) < missing] = -1
    return founders, panel


@pytest.mark.parametrize("law", ["fair", "cohort"])
@pytest.mark.parametrize("seed", range(8))
def test_claims_give_the_shortest_description(seed, law):
    rng = np.random.default_rng(10 + seed)
    k, f_count, length = int(rng.integers(1, 5)), int(rng.integers(1, 5)), int(rng.integers(4, 9))
    founders, panel = _random_context(rng, k, f_count, length)
    site_frequency = None if law == "fair" else rng.uniform(0.05, 0.95, length)
    claimed, free, description = ContextFounders(founders, site_frequency=site_frequency).claims(panel)
    expected_free, expected = _brute_description(founders, panel, site_frequency)
    assert free == expected_free
    assert int(claimed.sum()) == k - free
    # sums of a few logs of O(1-10): 1e-9 relative is far above rounding
    np.testing.assert_allclose(description, expected, rtol=1e-9, atol=1e-10)


def test_a_rare_row_is_claimed_where_a_common_row_is_left_free():
    """Row-specific free costs: two rows, each two edits from the one founder. The row of common alleles is cheap to
    leave free (6.5 nats), the row with six rare alleles is not (18.3 nats), so the founder claims the latter:
    3.6 + 6.5 nats against 3.6 + 18.3 the other way and 24.1 with both rows free."""
    length = 12
    site_frequency = np.full(length, 0.95)
    founder = np.ones((1, length), dtype=np.int64)
    founder[0, 4:8] = -1  # uncalled sites cost a claim nothing
    common = np.ones(length, dtype=np.int64)
    common[:2] = 0
    rare = common.copy()
    rare[4:8] = 0
    panel = np.vstack([common, rare])
    context = ContextFounders(founder, site_frequency=site_frequency)
    claimed, free, description = context.claims(panel)
    expected_free, expected = _brute_description(founder, panel, site_frequency)
    assert free == expected_free == 1
    np.testing.assert_allclose(description, expected, rtol=1e-9)
    np.testing.assert_allclose(description, _ball(8, 2) - 2 * math.log(0.05) - 10 * math.log(0.95), rtol=1e-9)
    assert claimed.tolist() == [False, True]
    assert [tuple(int(x) for x in pair) for pair in context.matched(panel)] == [(0, 1)]


def test_description_tie_prefers_the_larger_matching():
    """A founder claiming the complement of its fully called row pays n log 2, exactly the code of one free row of n
    fair alleles: the tie goes to the claim."""
    founder = np.array([[0, 1, 1, 0, 1, 0, 0, 1]])
    panel = 1 - founder
    claimed, free, code = ContextFounders(founder).claims(panel)
    assert edit_ball_code(8, 8) == 8 * math.log(2.0)  # the whole space, returned exactly: a tie with the free row
    assert claimed.tolist() == [True] and free == 0
    assert code == 8 * math.log(2.0)


def test_equal_founders_deduplicate_to_one_claimer():
    """D04-28: identical local context founders retain multiplicity (avoiding Hamming 1 -> 0 jumps)
    while sharing identical-template peer groups in ``members`` for symmetric witness union."""
    rng = np.random.default_rng(4)
    row = rng.integers(0, 2, size=10)
    near = row.copy()
    near[3] ^= 1
    panel = np.vstack([row, near])
    one_ctx = ContextFounders(row[None, :])
    two_ctx = ContextFounders(np.vstack([row, row]))
    assert len(two_ctx) == 2 and two_ctx.source.tolist() == [0, 1]
    assert [m.tolist() for m in two_ctx.members] == [[0, 1], [0, 1]]
    one = one_ctx.claims(panel)
    two = two_ctx.claims(panel)
    assert one[1] == 1 and two[1] == 0  # two copies claim both exact row and 1-edit near row
    assert two[0].tolist() == [True, True]
    assert two[2] < one[2]
    # Different called masks remain separate claimers with normalized negative sentinels (-1).
    partial = row.copy()
    partial[0] = -1
    partial_alt_sentinel = row.copy()
    partial_alt_sentinel[0] = -2
    mixed = ContextFounders(np.vstack([row, partial, row, partial_alt_sentinel]))
    assert len(mixed) == 4 and mixed.source.tolist() == [0, 1, 2, 3]
    assert [m.tolist() for m in mixed.members] == [[0, 2], [1, 3], [0, 2], [1, 3]]
    assert int(mixed.founders[1, 0]) == -1 and int(mixed.founders[3, 0]) == -1
    # Any negative sentinel as the first occurrence also normalizes to -1 in founders.
    sentinel_first = ContextFounders(partial_alt_sentinel[None, :])
    assert int(sentinel_first.founders[0, 0]) == -1
    # Founders without any called site are dropped and claim nothing.
    blank = ContextFounders(np.vstack([np.full(10, -1), row, row]))
    assert len(blank) == 2 and blank.source.tolist() == [1, 2]
    assert [m.tolist() for m in blank.members] == [[1, 2], [1, 2]]


def test_equal_claimer_dedup_is_swap_equivariant():
    """Exchanging REF and ALT (0 <-> 1, keeping -1 uncalled, and f -> 1 - f) preserves claimer count,
    source indices, claimed mask, free-row count and description length (with multiplicity retained, D04-28)."""
    rng = np.random.default_rng(77)
    length = 12
    site_frequency = rng.uniform(0.1, 0.9, size=length)
    panel = B.distinct_rows(rng, 4, length)
    row_a = panel[0].copy()
    row_b = panel[1].copy()
    row_b[2] = -1
    founders = np.vstack([np.full(length, -1), row_a, row_b, row_a, row_b])

    swapped_founders = np.where(founders >= 0, 1 - founders, -1)
    swapped_panel = 1 - panel
    swapped_freq = 1.0 - site_frequency

    ctx = ContextFounders(founders, site_frequency=site_frequency)
    ctx_sw = ContextFounders(swapped_founders, site_frequency=swapped_freq)
    assert len(ctx) == len(ctx_sw) == 4
    assert ctx.source.tolist() == ctx_sw.source.tolist() == [1, 2, 3, 4]
    claimed, free, desc = ctx.claims(panel)
    claimed_sw, free_sw, desc_sw = ctx_sw.claims(swapped_panel)
    assert free == free_sw
    assert claimed.tolist() == claimed_sw.tolist()
    np.testing.assert_allclose(desc, desc_sw, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("seed", range(4))
def test_matched_pairs_are_canonical_in_content(seed):
    """Equal-cost matchings exist (founders equidistant from several rows); the released (founder, row) pairs, read as
    content, do not depend on the order of the founders or of the rows."""
    rng = np.random.default_rng(20 + seed)
    length = 6
    panel = B.distinct_rows(rng, 3, length)
    founders = np.vstack([panel[0], panel[0], panel[1]]).copy()
    founders[:, 0] = 1 - panel[0, 0]  # every founder one edit away from row 0 and its neighbours: many ties
    founders[1, 1:] = panel[2, 1:]

    def content(f, p):
        ctx = ContextFounders(f)
        return sorted((ctx.founders[a].tobytes(), p[r].tobytes()) for a, r in ctx.matched(p))

    reference = content(founders, panel)
    for fo in itertools.permutations(range(3)):
        for po in itertools.permutations(range(3)):
            assert content(founders[list(fo)], panel[list(po)]) == reference


def test_full_memo_clears_and_recomputes_exact_values():
    rng = np.random.default_rng(5)
    founders, panel = _random_context(rng, 3, 3, 14)
    context = ContextFounders(founders)
    expected = ContextFounders(founders).claims(panel)
    # Fill the description memo past its bound with other panels of the same shape.
    for index in range(DESCRIPTION_MEMO_ENTRIES + 3):
        other = panel.copy()
        bits = np.array([(index >> b) & 1 for b in range(13)])
        other[2, 1:] = bits
        context.claims(other)
    got = context.claims(panel)
    assert got[1] == expected[1] and got[0].tolist() == expected[0].tolist()
    np.testing.assert_allclose(got[2], expected[2], rtol=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_screen_drop_and_add_equal_fresh_descriptions(seed):
    """One matching pass on the incumbent gives every one-row deletion and addition its exact shortest description
    (up to summation-order rounding of the exchange costs)."""
    rng = np.random.default_rng(40 + seed)
    k, f_count, length = int(rng.integers(2, 6)), int(rng.integers(1, 6)), int(rng.integers(5, 10))
    founders, panel = _random_context(rng, k, f_count, length)
    context = ContextFounders(founders)
    screen = ContextScreen(panel, context)
    for j in range(k):
        free, code = screen.drop(j)
        _c, fresh_free, fresh_code = ContextFounders(founders).claims(np.delete(panel, j, axis=0))
        assert free == fresh_free
        np.testing.assert_allclose(code, fresh_code, rtol=1e-9, atol=1e-9)
    for _ in range(4):
        row = rng.integers(0, 2, size=length)
        if np.any(np.all(panel == row, axis=1)):
            continue
        free, code = screen.add(row)
        _c, fresh_free, fresh_code = ContextFounders(founders).claims(np.vstack([panel, row]))
        assert free == fresh_free
        np.testing.assert_allclose(code, fresh_code, rtol=1e-9, atol=1e-9)
