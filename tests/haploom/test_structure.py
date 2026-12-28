"""Exact tracks, sparse carrier identities and the structural generating laws."""

from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haploom.coordinates import Chromosome
from haploom.genetic_map import load_map
from haploom.structure import _candidates, _settings, make_structure, split_structure


def _axis(first=1, last=100, rate=0):
    return Chromosome(load_map(None, fallback_cm_per_mb=rate), "chr", first, last)


def _v(kind, start, end, **kw):
    return dict(kind=kind, contig="chr", start=start, end=end, **kw)


def _model(*variants, axis=None, sources=4, rng=None, carriers=None, **kw):
    return make_structure(axis or _axis(), sources, dict(enabled=True, variants=variants, **kw),
                          rng if rng is not None else np.random.default_rng(2), carriers=carriers)


def _path(*labels, starts=(1,)):
    return np.array(starts, np.float64), np.array(labels, np.int32)


PAIR = (_path(0), _path(1))


def test_preset_off_and_explicit_replacement_are_per_contig():
    rng = np.random.default_rng(7)
    assert make_structure(_axis(), 2, {}, rng) is None
    assert make_structure(_axis(), 2, dict(enabled=False, preset="cichlid"), rng) is None
    opts = dict(preset="cichlid", inversion_rate=100, variants=[_v("deletion", 100, 101, carriers=[1])])
    groups = split_structure(opts, ["chr", "second"])
    assert groups["second"]["variants"] == []
    model = make_structure(_axis(), 2, groups["chr"], rng)
    assert [v.kind for v in model.variants] == ["deletion"]
    assert_array_equal(model.carriers, [[False], [True]])
    assert model.collapsed(_axis(), rng) is None
    with pytest.raises(ValueError, match="unknown contig"):
        split_structure(opts, ["second"])


@pytest.mark.parametrize("variants", [
    [_v("reversed", 7, 15), _v("inversion", 14, 25)],
    [_v("duplication", 3, 10, target=10), _v("deletion", 8, 12)],
    [_v("moved", 3, 10, target=10)],
    [_v("moved", 10, 17, target=5), _v("reversed", 4, 6)],
    [_v("reversed", 4, 6), _v("moved", 10, 17, target=5)],
    [_v("duplication", 7, 10, target=11), _v("deletion", 11, 14)],
    [_v("duplication", 7, 10, target=8)],
    [_v("duplication", 7, 10)],
    [_v("inversion", 7, 11), _v("deletion", 6, 9)],
    [_v("moved", 10, 14, target=20), _v("duplication", 19, 23, target=50)],
    [_v("unlinked", 2, 5, carriers=[0])],
    [_v("inversion", 1, 101, carriers=[1, 1])],
    [_v("inversion", 1, 101, carriers=[4])],
    [_v("deletion", True, 12)],
    [_v("inversion", 1, 102)],
])
def test_invalid_layout_fails_instead_of_redrawing(variants):
    with pytest.raises(ValueError):
        _model(*variants)


@pytest.mark.parametrize("setting", [
    dict(preset="other"), dict(inversion_rate=-1), dict(duplication_mean_bp=0),
    dict(inversion_span_lo=0.8), dict(dispersed_fraction=1.1), dict(carrier_frequency=float("nan")),
    dict(collapsed_mean_bp=0.9), dict(collapsed_fraction=1), dict(collapsed_carrier_frequency=-0.1),
])
def test_invalid_generating_parameters(setting):
    with pytest.raises(ValueError):
        _model(**setting)


def test_poisson_candidates_before_acceptance_and_final_legal_start():
    # At 2 Mb these settings give 1,000 candidates in each family before
    # overlap rejection. The large inversion has two possible placements.
    length = 2_000_000
    axis = _axis(31, 30 + length)
    span = 1 - 1 / length
    _, p = _settings(dict(inversion_rate=1000, inversion_span_lo=span, inversion_span_hi=span,
                          misorder_rate_per_mb=500, small_inversion_rate_per_mb=500,
                          duplication_rate_per_mb=500, deletion_rate_per_mb=500,
                          misorder_mean_bp=1000))
    candidates = list(_candidates(axis, p, np.random.default_rng(13)))
    assert all(axis.first <= v.start < v.end <= axis.last + 1 for v in candidates)
    large = [v for v in candidates if v.end - v.start == length - 1]
    kinds = Counter(v.kind for v in candidates)
    counts = (len(large), kinds["inversion"] - len(large), kinds["deletion"], kinds["duplication"],
              sum(kinds[k] for k in ("moved", "unlinked", "reversed")))
    # Over six Poisson standard deviations for counts and binomial starts.
    assert all(abs(n - 1000) < 200 for n in counts)
    assert abs(sum(v.start == axis.first for v in large) - len(large) / 2) < 110
    assert all(kinds[k] > 200 for k in ("moved", "unlinked", "reversed"))


def test_random_layout_replays_with_valid_intervals_and_independent_file_carriers():
    kwargs = dict(axis=_axis(last=1_000_000), sources=30, carrier_frequency=0.25,
                  small_inversion_rate_per_mb=100, small_inversion_mean_bp=500,
                  misorder_rate_per_mb=120, misorder_mean_bp=1000,
                  deletion_rate_per_mb=300, duplication_rate_per_mb=200)
    one, two = _model(**kwargs), _model(**kwargs)
    assert one.variants == two.variants
    assert_array_equal(one.carriers, two.carriers)
    fixed = [v.kind in ("moved", "unlinked", "reversed") for v in one.variants]
    assert one.carriers[:, fixed].all()
    # Thousands of independent draws. More than six sampling s.e. at p=1/4.
    assert abs(one.carriers[:, ~np.array(fixed)].mean() - 0.25) < 0.05
    order = [v for v in one.variants if v.kind not in ("deletion", "duplication")]
    content = [v for v in one.variants if v.kind in ("deletion", "duplication")]
    for group in (order, content):
        assert all(a.end <= b.start for a, b in zip(group[:-1], group[1:], strict=True))
    breaks = {bp for v in order for bp in (v.start, v.end, v.target)}
    assert all(not any(v.start < bp < v.end for bp in breaks) for v in content)
    for v in order:
        if v.kind == "moved":
            assert not any(u.start < v.target < u.end for u in order)
    for v in content:
        if v.kind == "duplication":
            assert not any(d.start <= v.anchor < d.end for d in content if d.kind == "deletion")


def test_genealogy_replay_preserves_anchor_order_reference_and_explicit_slots():
    calls = []

    def carriers(bp, exclude):
        calls.append((bp.tolist(), exclude))
        return np.arange(4)[:, None] == (bp % 4)[None, :]

    model = _model(
        _v("duplication", 25, 30, target=30), _v("inversion", 20, 60),
        _v("duplication", 5, 10, target=85), _v("deletion", 15, 18),
        _v("deletion", 35, 40, carriers=[3]), _v("moved", 90, 95, target=70),
        _v("duplication", 80, 84, target=101), carriers=carriers,
    )
    assert calls == [([20], False), ([15, 29, 85, 100], True)]
    assert_array_equal(model.anchor, [85, 15, 20, 29, 35, 101, 90])
    assert_array_equal(model.carriers[:, :6], np.eye(4, dtype=bool)[:, [1, 3, 0, 1, 3, 0]])
    assert model.carriers[:, 6].all()
    path = _path(0, 3, 1, starts=(1, 35, 85))
    assert_array_equal(model.carries(path), [1, 0, 1, 0, 1, 0, 1])


@pytest.mark.parametrize(("extra", "expected"), [
    ([], [7, 10, 50, 60]),
    ([31], [7, 10, 11, 20, 30, 31, 50, 60]),
])
def test_nested_deletion_precedes_heterozygous_inversion_parity(extra, expected):
    model = _model(_v("inversion", 10, 50, carriers=[0]), _v("deletion", 20, 30, carriers=[1]))
    events = np.array([7, 10, 11, 20, 22, 30, *extra, 50, 60], np.float64)
    first, retained, switches = model._track(PAIR, 1, events, [])
    assert first == 1
    # All forced cut positions and boundaries here and below are unchanged
    # integer-valued inputs. Event order, retention and parity are discrete.
    assert_array_equal(retained, expected)
    assert_array_equal(switches, expected)


def test_one_homozygous_inversion_exchange_has_three_reference_switches():
    model = _model(_v("inversion", 20, 90, carriers=[0, 1]))
    first, retained, switches = model._track(PAIR, 0, np.array([33.0]), [])
    assert first == 0
    assert_array_equal(retained, [33])
    assert_array_equal(switches, [20, 33, 90])
    terminal = _model(_v("reversed", 1, 101))
    first, _, switches = terminal._track(PAIR, 0, np.array([33.0]), [])
    assert first == 1
    assert_array_equal(switches, [33])


@pytest.mark.parametrize("cuts", [[], [3, 5, 8, 11, 15], [2, 6, 6, 7, 9, 10, 12, 13, 17]])
def test_physical_base_walk_with_unlinked_moved_and_reverse_intervals(cuts):
    model = _model(_v("moved", 2, 5, target=12), _v("reversed", 6, 9),
                   _v("unlinked", 10, 12), _v("inversion", 13, 17, carriers=[0, 1]), axis=_axis(last=17))
    # Independent hand-ordered chromosomes. In reverse, the cut immediately
    # to the left of base x occurs after transmitting x.
    physical = [1, 5, 8, 7, 6, 9, 2, 3, 4, 12, 16, 15, 14, 13, 17]
    expected = np.empty(17, np.int8)
    for copy, pieces in enumerate((physical, [10, 11])):
        for bp in pieces:
            reverse = 6 <= bp < 9 or 13 <= bp < 17
            count = cuts.count(bp)
            expected[bp - 1] = copy if reverse else (copy + count) % 2
            copy = (copy + count) % 2
    initial, kept, changes = model._track(PAIR, 0, np.array(cuts, np.float64), [1])
    assert_array_equal(kept, cuts)
    assert initial == expected[0]
    assert_array_equal(changes, np.flatnonzero(np.diff(expected)) + 2)


def test_unlinked_on_a_plateau_drives_stock_and_cross_with_the_same_draw():
    axis = _axis()
    model = _model(_v("unlinked", 30, 70))
    states = set()
    for seed in range(32):
        initial, retained, switches = model.transmission(PAIR, axis, np.random.default_rng(seed))
        starts, labels = model.gamete(PAIR, axis, np.random.default_rng(seed))
        assert not retained.size
        assert_array_equal(starts, [1, *switches])
        assert_array_equal(labels, (initial + np.arange(len(starts))) % 2)
        assert switches.tolist() in ([], [30, 70])
        states.add((initial, int(labels[starts.searchsorted(30, side="right") - 1])))
    assert len(states) == 4


def test_dispersed_and_tandem_copies_use_hidden_anchor_sources_in_a_compact_panel():
    model = _model(_v("duplication", 7, 13, target=37, carriers=[3]),
                   _v("deletion", 40, 50, carriers=[0]),
                   _v("duplication", 50, 60, target=60, carriers=[2]),
                   _v("deletion", 60, 61, carriers=[0]),
                   _v("duplication", 99, 101, target=101, carriers=[0]),
                   paralog_divergence=1)
    grid = np.array([1, 7, 8, 12, 13, 39, 40, 41, 49, 50, 60, 89, 99, 100])
    # Sources 3 and 2 are present only at unmarked 37 and 59.
    path = _path(0, 3, 0, 2, 0, starts=(1, 37, 38, 59, 60))
    assert_array_equal(model.copy_sources(path), [3, -1, 2, -1, 0])
    paralog = model.paralog_sites(grid, np.random.default_rng(89))
    assert_array_equal(paralog[0], [0, 3, 3, 4, 4, 6])
    assert_array_equal(paralog[1], [1, 2, 3, 9, 12, 13])
    panel = np.array([[1] * len(grid), [0] * len(grid), [1] * len(grid)], np.int8)
    with pytest.raises(ValueError, match="anchor"):
        model.copies(path, grid, panel[1:], paralog, source_ids=np.array([0, 2]))
    present, extra = model.copies(path, grid, panel, paralog, source_ids=np.array([3, 0, 2]))
    assert_array_equal(grid[~present], [40, 41, 49, 60])
    assert_array_equal(extra, [-1, 0, 0, 0, -1, -1, -1, -1, -1, 0, -1, -1, 1, 1])
    other, none = model.copies(_path(1), grid, panel, paralog, source_ids=np.array([3, 0, 2]))
    assert other.all() and np.all(none == -1)


@pytest.mark.parametrize("frequency", [0.0, 0.5, 1.0])
def test_collapsed_copies_follow_source_at_first_base_and_psvs_stop_at_end(frequency):
    axis = _axis(last=10_000)
    model = _model(_v("reversed", 10, 30), axis=axis, collapsed_fraction=0.6,
                   collapsed_mean_bp=10, collapsed_carrier_frequency=frequency, collapsed_psv_share=1)
    segments = model.collapsed(axis, np.random.default_rng(9))
    assert len(segments.start) > 200
    assert np.all(segments.end[:-1] <= segments.start[1:])
    assert segments.start[0] >= axis.first and segments.end[-1] <= axis.last + 1
    grid = np.arange(1, axis.last + 1)
    expected = np.full(len(grid), -1)
    for i, (a, b) in enumerate(zip(segments.start, segments.end, strict=True)):
        expected[a - 1:b - 1] = i
    assert_array_equal(segments.index(grid), expected)
    assert_array_equal(segments.psv_sites(grid, np.random.default_rng(4)), expected >= 0)
    pivot = segments.start[100]
    copies = segments.copies((_path(1, 3, starts=(1, pivot)), _path(0)))
    first = np.where(segments.start < pivot, segments.carriers[1], segments.carriers[3])
    assert_array_equal(copies, first.astype(int) + segments.carriers[0])
    assert set(copies) == ({0, 1, 2} if frequency == 0.5 else {2 * int(frequency)})
