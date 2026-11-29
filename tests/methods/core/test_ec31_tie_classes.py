"""ec31: consecutive-gap single-linkage tie classes. Values are sorted stably; consecutive values whose gap is at
most the quantum share a class (membership compares each value with its predecessor); boundary and width events are
recorded; inside ordinary classes the order is secondary then content key, inside wide classes value first; equal
non-finite endpoints and NaN follow explicit guards; reversal never changes class membership. TieCounter
accumulates the decisions."""

import numpy as np
import pytest

from haplotype_reconstruction.core import ties

pytestmark = pytest.mark.method_unit("ec31")

Q = 2.0**-4  # a power of two, so multiples of Q / 4 below are exact and gaps equal to Q occur exactly


def _reference(values, q, content=None, secondary=None, descending=False, reverse=False):
    """Classes and decision order written from the documentation."""
    n = len(values)
    sign = -1.0 if descending else 1.0
    keys = list(range(n)) if content is None else list(content)
    second = [()] * n if secondary is None else list(secondary)
    exact = sorted(range(n), key=lambda i: (sign * values[i], keys[i]))
    classes, spans, current, previous, start = [0] * n, [], -1, None, None
    for position, i in enumerate(exact):
        v = sign * values[i]
        if position == 0 or (v != previous and not (v - previous <= q)):
            if position:
                spans.append(0.0 if previous == start else previous - start)
            current += 1
            start = v
        classes[i] = current
        previous = v
    spans.append(0.0 if previous == start else previous - start)
    spans = [s if np.isfinite(s) else 0.0 for s in spans]
    wide = [s > ties.WIDE_CLASS_QUANTA * q for s in spans]
    rank = {key: r for r, key in enumerate(sorted(set(keys)))}

    def decision(i):
        c = classes[i]
        last = -rank[keys[i]] if reverse else rank[keys[i]]
        return (c, sign * values[i] if wide[c] else 0.0, second[i], last)

    return classes, sorted(range(n), key=decision), spans


def test_a_gap_equal_to_the_quantum_joins_and_a_larger_gap_splits():
    assert ties.tie_classes([1.0, 1.0 + Q], Q).classes.tolist() == [0, 0]
    assert ties.tie_classes([1.0, 1.0 + 1.5 * Q], Q).classes.tolist() == [0, 1]


def test_membership_chains_through_predecessors():
    # each gap 0.9 Q: one class although its span is 2.7 Q (not distance from the best value)
    result = ties.tie_classes([0.0, 0.9 * Q, 1.8 * Q, 2.7 * Q, 4.0 * Q], Q)
    assert result.classes.tolist() == [0, 0, 0, 0, 1]
    np.testing.assert_allclose(result.spans, [2.7 * Q, 0.0], rtol=1e-9, atol=0.0)
    assert result.tied_winner and result.winner == 0


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_classes_and_order_agree_with_the_reference(seed, descending, reverse):
    rng = np.random.default_rng(seed)
    n = 40
    values = (rng.integers(0, 60, n) * (Q / 4)).tolist()  # exact multiples: chains, equal gaps and wide classes
    content = [bytes([int(b)]) for b in rng.integers(0, 6, n)]
    secondary = [int(s) for s in rng.integers(0, 3, n)]
    got = ties.tie_classes(values, Q, content=content, secondary=secondary, descending=descending, reverse=reverse)
    classes, order, spans = _reference(values, Q, content, secondary, descending, reverse)
    assert got.classes.tolist() == classes
    assert got.order.tolist() == order
    np.testing.assert_allclose(got.spans, spans, rtol=0, atol=1e-10)  # differences of exact multiples
    assert got.wide_classes == sum(s > ties.WIDE_CLASS_QUANTA * Q for s in spans)


@pytest.mark.parametrize("seed", [7, 8, 9])
def test_reversal_changes_order_inside_classes_never_membership(seed):
    rng = np.random.default_rng(seed)
    values = (rng.integers(0, 30, 25) * (Q / 3)).tolist()
    plain = ties.tie_classes(values, Q)
    flipped = ties.tie_classes(values, Q, reverse=True)
    assert plain.classes.tolist() == flipped.classes.tolist()
    np.testing.assert_array_equal(plain.spans, flipped.spans)  # same values, same differences
    # class order is unchanged; within a class only the arbitrary component moves
    assert [plain.classes[i] for i in plain.order] == [flipped.classes[i] for i in flipped.order]


def test_secondary_preferences_come_before_content_and_never_reverse():
    values = [0.0, 0.5 * Q, 0.25 * Q]
    secondary = [1, 0, 0]
    for reverse in (False, True):
        order = ties.tie_classes(values, Q, secondary=secondary, reverse=reverse).order.tolist()
        assert order[-1] == 0  # the worse secondary key is last in either convention
        assert order[:2] == ([1, 2] if not reverse else [2, 1])


def test_wide_classes_are_ordered_by_value():
    values = [0.0, 0.9 * Q, 1.8 * Q, 2.7 * Q, 3.6 * Q, 4.5 * Q]  # span 4.5 Q > 4 Q: wide
    content = [5, 4, 3, 2, 1, 0]
    result = ties.tie_classes(values, Q, content=content)
    assert result.wide and result.wide_classes == 1
    assert result.order.tolist() == [0, 1, 2, 3, 4, 5]  # value first, not content
    narrow = ties.tie_classes(values[:4], Q, content=content[:4])
    assert not narrow.wide and narrow.order.tolist() == [3, 2, 1, 0]  # content inside an ordinary class


def test_non_finite_guards():
    result = ties.tie_classes([np.inf, 1.0, np.inf, -np.inf, -np.inf], Q)
    c = result.classes.tolist()
    assert c[0] == c[2] and c[3] == c[4] and len({c[0], c[1], c[3]}) == 3  # equal infinities stay together
    assert np.all(np.isfinite(result.spans))
    with pytest.raises(ValueError):
        ties.tie_classes([0.0, np.nan], Q)
    with pytest.raises(ValueError):
        ties.tie_classes([0.0, 1.0], 0.0)
    with pytest.raises(TypeError):
        ties.tie_classes([0.0, 1.0], Q, content=[0.5, 1.5])


def test_boundary_gaps_are_recorded_only_with_a_motion():
    motion = Q / 100
    values = [0.0, Q - 5 * motion, 3 * Q, 3 * Q + 20 * motion]  # gaps: near Q (guard 10 motions), 2 Q + ..., 20 m
    guarded = ties.tie_classes(values, Q, motion=motion)
    np.testing.assert_allclose(guarded.boundary_gaps, [Q - 5 * motion], rtol=1e-9)
    assert ties.tie_classes(values, Q).boundary_gaps == ()


def test_counter_accumulates_typed_counts():
    counter = ties.TieCounter()
    tied = ties.tie_classes([0.0, 0.5 * Q, 2 * Q], Q, motion=Q / 1000)
    counter.add("nll", tied)
    counter.note("cell", inside_tie=True, boundary=2)
    snapshot = counter.record()
    other = ties.TieCounter()
    other.add("nll", ties.tie_classes([0.0, 2 * Q], Q))
    counter.merge(other)
    assert snapshot == ties.TieCounts((ties.TieCount("cell", 1, 1, 0, 2), ties.TieCount("nll", 1, 1, 0, 0)))
    assert counter.record().entries == (ties.TieCount("cell", 1, 1, 0, 2), ties.TieCount("nll", 2, 1, 0, 0))
    state = counter.counts_state()
    fresh = ties.TieCounter()
    fresh.restore_counts(state)
    assert fresh.record() == counter.record()


def test_truncation_keeps_or_drops_the_whole_cut_class():
    values = [0.0, 1.0, 1.0 + Q / 2, 1.0 + Q, 3.0, 4.0]
    result = ties.tie_classes(values, Q)
    items = list("abcdef")
    assert ties.truncate(items, result, 2) == ["a", "b", "c", "d"]  # the class cut at 2 is kept whole
    assert ties.truncate(items, result, 2, cap=3) == ["a"]  # beyond the cap: the cut class is dropped
    one = ties.tie_classes([0.0, Q / 2, Q, 1.5 * Q], Q)
    assert ties.truncate(list("wxyz"), one, 1, cap=2) == list("wxyz")  # a first class beyond the cap stays whole


def test_class_sort_and_winner_follow_the_decision_order():
    items = [("p", 0.5 * Q), ("q", 0.0), ("r", 5 * Q)]
    ordered = ties.class_sort(items, value=lambda x: x[1], quantum=Q, content=lambda x: x[0])
    assert [x[0] for x in ordered] == ["p", "q", "r"]
    assert ties.class_winner(items, value=lambda x: x[1], quantum=Q, content=lambda x: x[0]) == ("p", 0.5 * Q)
    assert ties.class_winner([], value=float, quantum=Q) is None
