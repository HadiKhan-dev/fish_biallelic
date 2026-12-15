"""Checkpoint reconstruction and exact comparisons of small window searches."""

import itertools

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly.refinement import acceptance, fit, messages, seeded_search
from haplotype_reconstruction.science.assembly.refinement.proposals import WindowSolver
from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkLimit
from tests.methods.refinement import _builders as B


@pytest.mark.method_unit("rc07")
@pytest.mark.parametrize("lex", [False, True])
def test_checkpointed_boundaries_reconstruct_dense_messages_and_own_flank_reads(lex):
    fixture = B.make_component(71, founders=3, blocks=7, sites=3, samples=5, missing=0.2, uncalled=0.1)
    work = B.workspace(fixture, message_step=2)
    engine = B.engine(work)
    rows = np.ascontiguousarray(fixture.component.rows, dtype=np.int64)
    fwd, bwd, _, _, fs, bs = engine._full_messages(rows, lex, B.team())
    dense = B.messages(work, rows, lex=lex)
    assert not fwd.dense and fwd.data.shape[0] < fwd.shape[0]
    assert_array_equal(fwd.bounds, [0, 2, 4, 6, 7])
    every = np.arange(8)
    # The checkpointed route uses the same max-plus recursions. 1e-9 nats allows arithmetic rounding.
    for actual, key in ((fwd[every], "fwd"), (bwd[every], "bwd"), (fs, "fscale"), (bs, "bscale")):
        assert_allclose(actual, dense[key], atol=1e-9, rtol=0.0)
    flanks = fwd.flanks([5, 1, 5, 3])
    assert tuple(flanks) == (1, 3, 5)
    retained = flanks[1].copy()
    indexed = fwd[1]
    assert not np.shares_memory(indexed, flanks[1])
    fwd[7]
    assert_array_equal(flanks[1], retained)  # A stored flank retains its copied values exactly.
    entering = messages.boundary_costs(dense["win"], work.offsets)
    retro = fwd.reversed(entering)
    assert np.shares_memory(retro.data, fwd.data)
    assert_allclose(retro[every], messages.clamp_reverse(dense["fwd"], entering), atol=1e-9, rtol=0.0)


def emissions_problem():
    """Tiny two-founder problem with three local rows and one decisive candidate row."""
    rng = np.random.default_rng(731)
    arrays = [rng.uniform(-0.15, 0.15, (3, 6, n)) for n in [2, 1, 2]]
    for array in arrays:
        array[:, 5] += 3.0  # Bin emissions strongly favour the homozygote for local row 2.
    columns = np.tile([0, 1], (3, 1)).astype(np.int64)
    return arrays, columns


@pytest.mark.method_unit("rs05")
def test_hybrid_offer_matches_exhaustive_potts_scores_for_a_small_window():
    arrays, columns = emissions_problem()
    solver = WindowSolver(arrays, None, 1.1, 1 << 25)
    panel = columns.T.copy()
    flanks = np.zeros((4, 3, 3))
    offers = solver.fine(panel, flanks, flanks, 0, 3)
    assert len(offers) == 2
    for _, _, _, focal, rows, diagnostic in offers:
        choices = list(itertools.product(range(3), repeat=3))
        values = [B.h_reference(arrays, columns, focal, path, 1.1, flanks[0], flanks[-1]) for path in choices]
        winner = int(np.argmax(values))
        assert values[winner] > sorted(values)[-2] + 2
        assert diagnostic["dp"] and not diagnostic["work_limit"]
        assert_array_equal(rows, choices[winner])
        assert_array_equal(rows, [2, 2, 2])


@pytest.mark.method_unit("rs06")
def test_shared_boundary_messages_score_every_restriction_and_single_unit_move():
    arrays, cols = emissions_problem()
    solver = WindowSolver(arrays, None, 1.1, 1 << 25)
    cands = np.tile(np.arange(3, dtype=np.int64), 3)
    offsets = np.array([0, 3, 6, 9], dtype=np.int64)
    first, second = np.array([0, 0, 1]), np.array([0, 1, 1])
    fz, bg = np.array([0, 1]), np.array([2])
    from haplotype_reconstruction.science.assembly.refinement.emissions import pair_index

    w = len(solver.emissions)
    bins = np.zeros(w + 1, dtype=np.int64)
    for u in range(w):
        bins[u + 1] = bins[u] + solver.emissions[u].shape[2]
    total_bins = int(bins[w])
    focal = np.zeros((3, total_bins, 3, len(fz)), dtype=np.float64)
    bkg = np.zeros((3, total_bins, len(bg)), dtype=np.float64)
    unit = np.empty(total_bins, dtype=np.int64)
    for u in range(w):
        lo, hi = int(bins[u]), int(bins[u + 1])
        unit[lo:hi] = u
        arr = solver.emissions[u]
        for zi, z in enumerate(bg):
            bkg[:, lo:hi, zi] = arr[:, int(pair_index(int(cols[u, int(first[z])]), int(cols[u, int(second[z])]))), :]
        for r in range(3):
            for fi, z in enumerate(fz):
                a, b_f = int(first[z]), int(second[z])
                ra = r if a == 0 else int(cols[u, a])
                rb = r if b_f == 0 else int(cols[u, b_f])
                focal[:, lo:hi, r, fi] = arr[:, int(pair_index(ra, rb)), :]
    start = np.array([[0.0, -0.2, -0.4], [0.0, -0.4, -0.8], [0.0, -0.9, -0.3]])
    end = np.array([[-0.7, 0.0, -0.3], [-0.1, -0.3, 0.0], [-0.2, 0.0, -0.4]])
    context = seeded_search.context(bkg, start, end, fz, bg, 1.1)
    incumbent = np.array([0, 0, 0])
    seeds = np.array([[2, 1, 2], [0, 2, 1], [1, 0, 1]])
    values, valid = seeded_search.interval_scores(focal, unit, bins, seeds, incumbent, context, 1.1)
    for index, seed in enumerate(seeds):
        for a, c in itertools.combinations(range(4), 2):
            changed = seed[a] != incumbent[a] and seed[c - 1] != incumbent[c - 1]
            assert bool(valid[index, a, c]) == changed
            if changed:
                trial = incumbent.copy()
                trial[a:c] = seed[a:c]
                expected = B.h_reference(arrays, cols, 0, trial, 1.1, start, end)
                # Shared max-plus factors and direct scans add the same short list in different orders.
                assert_allclose(values[index, a, c], expected, atol=2e-10, rtol=0.0)
    current = B.h_reference(arrays, cols, 0, incumbent, 1.1, start, end)
    scores = seeded_search.unit_scores(focal, unit, bins, incumbent, cands, offsets, context, 1.1, current)
    for u, row in itertools.product(range(3), repeat=2):
        trial = incumbent.copy()
        trial[u] = row
        assert_allclose(scores[3 * u + row], B.h_reference(arrays, cols, 0, trial, 1.1, start, end),
                        atol=2e-10, rtol=0.0)


@pytest.mark.method_unit("rs07")
def test_exhausted_template_discards_all_focal_offers_and_keeps_the_account_shape():
    arrays, cols = emissions_problem()
    solver = WindowSolver(arrays, None, 1.1, 1)
    flanks = np.zeros((4, 3, 3))
    with pytest.raises(WindowWorkLimit):
        solver.fine(cols.T.copy(), flanks, flanks, 0, 3)
    (domain,), counters = solver.work.snapshot()
    assert domain.focals == (0, 1)
    assert domain.complete_conditional_domain and not domain.evaluated
    assert domain.paths_per_focal == 27
    assert counters.window_work_limits == 1
    assert counters.window_work_units == counters.window_work_discarded_focals == 0
    assert domain.account.work_coefficient == 1 and domain.account.work_phase == 0


def repair_fixture():
    truth = np.repeat([[0], [1]], 12, axis=1).astype(np.int8)
    labels = np.repeat(np.arange(8)[:, None, None] >= 4, 6, axis=1).reshape(8, 2, 3).astype(np.int64)
    return B.make_component(37, founders=2, blocks=3, sites=4, samples=8, labels=labels, truth=truth,
                            start_rows=[[0, 0, 0], [1, 0, 1]])


def acceptance_trial(fixture, kind, *, guarded=False, optimistic=False):
    work = B.workspace(fixture)
    engine = B.engine(work)
    initial = np.ascontiguousarray(fixture.component.rows, dtype=np.int64)
    budget = B.team()
    fwd, bwd, fc, bc, _, bs = engine._full_messages(initial, guarded, budget)
    rows = initial.copy()
    proposals = {1: [(kind, 2, 1, np.array([1], dtype=np.int64))]}
    result, _, _ = acceptance.accept_pass(
        engine.forward, rows, bwd, bc, bs, proposals, engine.forward.window(2), guarded, budget,
        start_fwd=fwd, start_fcnt=fc, reverse=False, optimistic=optimistic,
    )
    return rows, result


@pytest.mark.method_unit("rs08")
def test_acceptance_applies_the_fine_repair_and_reports_its_exact_gain():
    fixture = repair_fixture()
    rows, counters = acceptance_trial(fixture, acceptance.MOVE_FINE)
    assert_array_equal(rows, [[0, 0, 0], [1, 1, 1]])
    assert counters["fine"] == counters["changed_blocks"] == 1
    assert counters["coarse"] == counters["exchange"] == 0
    initial = B.reference_scores(fixture.panels, fixture.evidence, fixture.genetic_map, fixture.component.rows)
    expected = B.reference_scores(fixture.panels, fixture.evidence, fixture.genetic_map, rows).sum() - initial.sum()
    assert expected > 10
    # Exact score difference uses the float32 site costs in two separate float64 scans.
    assert_allclose(counters["fine_gain"], expected, atol=7e-6, rtol=0.0)


@pytest.mark.method_unit("rs09")
@pytest.mark.parametrize("reverse", [False, True])
def test_acceptance_class_ranks_by_value_before_breaking_exact_ties_by_content(reverse):
    order = np.array([2, 0, 1], dtype=np.int64)
    counts = np.zeros(len(order), dtype=np.int64)
    acc = np.zeros(len(acceptance.ACC_KEYS))
    x = np.array([[0, 0], [1, 1]], dtype=np.int64)
    variants = np.array([3, 2, 1], dtype=np.int64)
    slot, left, right = np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64), np.ones(3, dtype=np.int64)
    offsets = np.arange(3, dtype=np.int64)
    acceptance._rank_moves(order, 3, np.array([8.0, 8.0, 4.0]), x, variants, slot, left, right, offsets,
                           offsets, 0.01, counts, acc, reverse)
    assert_array_equal(order, [0, 1, 2] if reverse else [1, 0, 2])
    assert_array_equal(counts, [2, 2, 1])


@pytest.mark.method_unit("rs10")
def test_optimistic_acceptance_stops_at_a_coarse_offer_and_guarded_replay_rescores_it():
    fixture = repair_fixture()
    paused, optimistic = acceptance_trial(fixture, acceptance.MOVE_COARSE, optimistic=True)
    assert_array_equal(paused, fixture.component.rows)
    assert optimistic["lex_abort"] == 1 and optimistic["coarse"] == 0
    accepted, guarded = acceptance_trial(fixture, acceptance.MOVE_COARSE, guarded=True)
    assert_array_equal(accepted, [[0, 0, 0], [1, 1, 1]])
    assert guarded["coarse"] == guarded["lex_items"] == 1
    assert guarded["guard_rejected"] == guarded["guard_shared_tests"] == 0
    assert guarded["coarse_gain"] > 10


@pytest.mark.method_unit("rs18")
def test_weak_junction_report_excludes_decisive_losses_and_merges_adjacent_pairs():
    penalty = 20.0  # the component surrogate's switch penalty
    gains = np.array([0.0, -0.4, -0.3, -penalty - 0.7, -0.6, 0.0])
    pairs = np.array([[0, 0], [0, 1], [0, 1], [0, 1], [1, 2], [0, 0]])
    direct = fit._weak_junctions(gains, pairs, False, 5, penalty)
    reversed_ = fit._weak_junctions(gains, pairs, True, 5, penalty)
    assert [(j.first, j.last, j.pair) for j in direct] == [(1, 2, (0, 1)), (4, 4, (1, 2))]
    assert [(j.first, j.last, j.pair) for j in reversed_] == [(1, 1, (1, 2)), (3, 4, (0, 1))]
    # The diagnostic reports the original maximum gain of each run of junctions.
    assert_array_equal([j.best_gain for j in direct], [-0.3, -0.6])
