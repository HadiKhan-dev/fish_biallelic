"""Painting cache paths, planted label exchanges and released founder sharing."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.pair_sharing import PairSharing, contig_pair_lengths
from haplotype_reconstruction.outputs.reports.pair_sharing import pair_frame
from haplotype_reconstruction.science.painting.label_continuity import _add_link_transposition_gains, relabel_component
from haplotype_reconstruction.science.painting.states import build_bins
from haplotype_reconstruction.stages.painting.compute import paint_chromosome
from haplotype_reconstruction.stages.painting.tasks import _Progress
from haplotype_reconstruction.store.container import CheckpointFile
from tests.methods.painting import _builders as pb


def _exchange(cut=30, *, fixed_homologue=False):
    # Both founders occur on either side. Every sample is a homozygous carrier with no crossover.
    alleles = np.tile([[0, 0, 1, 1, 0], [1, 1, 0, 0, 1]], (1, 12)).astype(np.int8)
    if fixed_homologue:
        alleles = np.vstack((alleles, np.tile([0, 1, 1, 0, 0], (1, 12)))).astype(np.int8)
    scrambled = alleles.copy()
    scrambled[:2, cut:] = alleles[1::-1, cut:]
    carrier = np.arange(8) % 2
    dosage = alleles[carrier] + (alleles[2] if fixed_homologue else alleles[carrier])
    gl = np.full((*dosage.shape, 3), 0.0005)
    np.put_along_axis(gl, dosage[..., None], 0.999, axis=2)
    seen = np.ones_like(dosage, dtype=bool)
    cohort = pb.flat_cohort(*dosage.shape)
    panel = pb.make_panel(scrambled, positions=100_000 * np.arange(1, 61), offsets=(0, cut))
    parameters = pb.config(
        max_bin_morgans=1.0, max_bin_sites=5, reference_window_morgans=1.0, reference_window_max_bp=10_000_000,
        reference_window_max_sites=10, reference_window_min_sites=1, reference_window_merge_max_morgans=2.0,
    )
    # Bin edges sized to build_bins(panel.positions, ...) (v4.53.0 D08-15: center-anchored bins -> 17 bins / 16 edges).
    n_edges = max(0, build_bins(panel.positions, pb.genetic_map(), parameters).n_bins - 1)
    model = pb.chain_model(np.full(n_edges, 0.08), 0.001, 0.5, alleles.shape[0] + 1, rate=4.0)
    return panel, pb.evidence(gl, seen, cohort), alleles, parameters, model


def _relabel(panel, evidence, params, model, *, builder=None, batch=2, cache=0, reverse=False):
    return relabel_component(
        panel, evidence.likelihoods, evidence.observed, np.arange(len(panel.positions)), params, pb.genetic_map(),
        model=model, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=batch, reverse=reverse,
        emission_builder=pb.builder(evidence.loo_frequencies) if builder is None else builder,
        emission_cache_bytes=cache,
    )


def _paint(panel, source, params, **kwargs):
    return paint_chromosome(
        (panel,), source, params, pb.genetic_map(), reverse=False, robustness_epsilon=0.001, site_correlation=0.0,
        copy_mass=pb.COPY_MASS, **kwargs,
    )


@pytest.mark.method_unit("pr14")
def test_painting_restores_batches_without_retaining_or_rebuilding_packed_emissions(tmp_path):
    panel, source, _, parameters, _ = _exchange()
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    initial = _Progress(file, "planting-run-identity")
    saved = _paint(panel, source, parameters, batch_samples=8, progress=initial, emission_cache_bytes=1 << 20)

    def unexpected_builder(*args, **kwargs):
        pytest.fail("completed painting work rebuilt emissions")

    progress = _Progress(file, initial.identity)
    assert progress.load("c0/model") is not None
    assert progress.load("c0/continuity") is not None
    assert progress.load("c0/decode/0") is not None
    assert _Progress(file, "different-identity").load("c0/model") is None
    resumed = _paint(panel, source, parameters, batch_samples=2, progress=progress, emission_builder=unexpected_builder)
    uncached = _paint(panel, source, parameters, batch_samples=2, emission_cache_bytes=0)
    original = saved.components[0]
    assert original.packed_emissions is not None
    for component in (resumed.components[0], uncached.components[0]):
        assert component.packed_emissions is None
        for name in ("labels", "status", "member_ids", "switch_counts"):
            assert_array_equal(getattr(component, name), getattr(original, name), err_msg=name)


@pytest.mark.method_unit("pr15")
def test_atomic_link_inside_a_bin_splits_parts_without_changing_tempered_evidence():
    panel, source, _, parameters, model = _exchange(cut=27)
    builder = pb.builder(source.loo_frequencies)
    batches = []

    expected_bins = build_bins(panel.positions, pb.genetic_map(), parameters)
    cut_bin = int(np.flatnonzero((expected_bins.starts < 27) & (27 < expected_bins.stops))[0])
    cut_start = int(expected_bins.starts[cut_bin])
    cut_stop = int(expected_bins.stops[cut_bin])

    def inspect(*args, parts=None, **kwargs):
        result = builder(*args, parts=parts, **kwargs)
        if parts is not None:
            starts, stops, bins = parts
            split = bins == cut_bin
            assert_array_equal(starts[split], [cut_start, 27])
            assert_array_equal(stops[split], [27, cut_stop])
            whole = builder(*args, **kwargs)[0]
            # Split-bin and whole-bin kernels sum the same log factors in different orders.
            assert_allclose(result[0][..., split].sum(axis=-1), whole[..., cut_bin], atol=1e-10, rtol=0)
            batches.append((args[3].start, args[3].stop))
        return result

    _, outcome = relabel_component(
        panel, source.likelihoods, source.observed, np.arange(60), parameters, pb.genetic_map(),
        model=model, robustness_epsilon=0.001, site_correlation=0.2, batch_samples=2, reverse=False,
        emission_builder=inspect, emission_cache_bytes=1 << 20,
    )
    assert outcome.link_points == 1 and outcome.movable_rows == 2
    assert batches == [(0, 2), (2, 4), (4, 6), (6, 8)]
    pooled = pb.make_panel(np.repeat(panel.inference[:1], 2, axis=0), offsets=(0, 30))
    unchanged, outcome = _relabel(pooled, source, parameters, model,
                                  builder=lambda *a, **k: pytest.fail("a pooled row was treated as movable"))
    assert unchanged is pooled
    assert outcome.link_points == 1 and outcome.movable_rows == 0


@pytest.mark.method_unit("pr16")
def test_link_screen_matches_full_diplotype_transposition(rng):
    left, right = rng.normal(size=(2, 2, 4, 16))
    eligible = np.array([True, False, True, True])
    swaps = np.array([[0, 1], [0, 3], [1, 2]], dtype=np.int64)
    found = np.zeros((2, 3))
    part_emissions = np.zeros((4, 16, 0), dtype=np.float64)
    part_segment = np.zeros(0, dtype=np.int64)
    state_maps = np.arange(16, dtype=np.int64)[None, :]
    link_slot = np.array([0, 1], dtype=np.int64)
    link_segment = np.array([1, 1], dtype=np.int64)
    link_first = np.array([0, 0], dtype=np.int64)
    link_stop = np.array([0, 0], dtype=np.int64)
    _add_link_transposition_gains(
        found, part_emissions, part_segment, state_maps, link_slot, link_segment, link_first, link_stop,
        np.ascontiguousarray(np.swapaxes(left, 0, 1)), np.ascontiguousarray(np.swapaxes(right, 0, 1)),
        eligible, swaps, 4,
    )
    baseline = np.max(left[:, eligible] + right[:, eligible], axis=-1)
    for j, (a, b) in enumerate(swaps):
        order = np.arange(4)
        order[[a, b]] = order[[b, a]]
        diplotypes = (4 * order[:, None] + order).ravel()
        expected = (np.max(left[:, eligible] + right[:, eligible][..., diplotypes], axis=-1) - baseline).sum(axis=1)
        assert_allclose(found[:, j], expected, atol=1e-10, rtol=1e-9)  # same sums, different slicing and reductions


@pytest.mark.method_unit("pr17")
def test_screened_repair_waits_for_a_charged_check_and_stops_after_verified_gain():
    panel, source, _, params, model = _exchange()
    unchanged, held = _relabel(panel, source, replace(params, label_continuity_check_budget=0), model)
    assert unchanged is panel
    assert held.check_budget_reached and held.candidate_checks == 0 and not held.moves
    repaired, outcome = _relabel(panel, source, replace(params, label_continuity_check_budget=1), model, reverse=True)
    assert repaired is not panel and outcome.accepted
    assert outcome.candidate_checks == 1
    assert not outcome.check_budget_reached
    assert len(outcome.moves) == 1
    # v4.53.0 D08-15: center-anchored bins place cut=30 inside bin [28, 32), so each homozygous sample makes
    # 0 -> BG -> 1 (2 switches/homologue = 32 before repair) and drops cleanly to 0 after repair.
    assert outcome.switches_before == 32 and outcome.switches_after == 0


@pytest.mark.method_unit("pr18")
def test_verified_relabelling_repairs_a_two_direction_founder_exchange():
    # The unchanged homologue lets the directional diagnostic assign each change to a track.
    panel, source, alleles, params, model = _exchange(fixed_homologue=True)
    repaired, outcome = _relabel(panel, source, params, model, cache=1 << 20)
    assert outcome.accepted
    assert_array_equal(outcome.row_maps, [[0, 1, 2], [1, 0, 2]])
    assert_array_equal(repaired.inference, alleles)
    assert_array_equal(repaired.released, alleles)
    move, = outcome.moves
    assert move.position == panel.positions[30]
    assert move.atomic_span == 1 and move.rows == (0, 1)
    assert move.winners == tuple(range(8)) and not move.losers
    assert (move.winners_forward, move.winners_reverse) == (4, 4)
    # v4.53.0 D08-15: cut=30 splits center-anchored bin [28, 32) (2 switches per swapped homologue = -16 change).
    assert move.identified and move.painted_switch_change == -16


@pytest.mark.method_unit("pr19")
def test_reference_painting_uses_fine_row_maps_and_its_own_binning_model():
    panel, source, alleles, parameters, _ = _exchange()
    fine_models, reference_models = [], []
    fine = _paint(panel, source, parameters, batch_samples=8, model_sink=lambda _, model: fine_models.append(model))
    reference = _paint(
        panel, source, replace(parameters, reference_grid=True),
        batch_samples=8, label_continuity=fine.label_continuity,
        model_sink=lambda _, model: reference_models.append(model),
    )
    assert fine.label_continuity[0].accepted
    assert reference.label_continuity[0] is fine.label_continuity[0]
    assert fine.robustness_epsilon == reference.robustness_epsilon == 0.001  # stored input
    assert fine.sample_ids == reference.sample_ids == source.sample_ids
    # v4.53.0 D08-15: center-anchored windows/bins produce 7 reference windows (6 edges) and 17 fine bins (16 edges).
    for painting, bins in [(fine, 17), (reference, 7)]:
        component, = painting.components
        assert component.bins.n_bins == bins
        assert_array_equal(component.panel.inference, alleles)
    assert (len(fine_models[0].transition), len(reference_models[0].transition)) == (16, 6)


@pytest.mark.method_unit("pr20")
def test_pair_sharing_counts_both_copies_and_weights_the_worst_track_by_morgans():
    labels = np.array(
        [[[0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]],
         [[0, 1, 1, 1, 1, 1], [0, 1, 2, 1, 1, 1]]],
        dtype=np.int32,
    )
    named = TrackStatus.SINGLETON_NAMED
    status = np.full(labels.shape, named, dtype=np.uint8)
    status[0, 0, 3:] = [TrackStatus.POOLED_EQUIVALENCE, TrackStatus.BACKGROUND, TrackStatus.LOW_POSTERIOR_ABSTENTION]
    status[1, 0, 4:] = [TrackStatus.SWITCH_INTERVAL, TrackStatus.BACKGROUND]
    labels[status != named] = -1
    edges = np.r_[0, np.cumsum([3, 1, 2, 4, 5, 6]) * 1_000_000]
    component = SimpleNamespace(labels=labels, status=status, bins=SimpleNamespace(edges=edges))
    painting = SimpleNamespace(sample_ids=("s0", "s1"), components=(component,))
    lengths = contig_pair_lengths(painting, pb.genetic_map(rate_cm_per_mb=1))
    # Working-map lengths involve subtracting adjacent cumulative float64 coordinates.
    assert_allclose(lengths, [[0.01, 0.02, 0.03, 0.04, 0.05, 0.06]], atol=1e-10, rtol=0)
    frame = pair_frame(PairSharing(painting.sample_ids, ("c1",), lengths), ("s1", "s0"))
    assert tuple(frame[["SampleA", "SampleB"]].iloc[0]) == ("s1", "s0")
    assert_allclose(frame[["IBD0", "IBD1", "IBD2", "Coverage"]].iloc[0], [1 / 6, 1 / 3, 1 / 2, 6 / 21],
                    atol=1e-10, rtol=0)


@pytest.mark.method_unit("pr16")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_link_messages_are_the_dense_max_product_messages_under_the_stationary_prior(seed):
    """Sol R3 #3: the screen's forward message into a bin is the best score of the paths before it, from the chain's
    stationary prior (log pi_i + log pi_j), and its backward message the best continuation; both centred, so the
    test compares them up to one constant per bin and sample."""
    import itertools

    from haplotype_reconstruction.science.painting.label_continuity import _link_messages
    from haplotype_reconstruction.science.painting.transitions import track_transition

    rng = np.random.default_rng(seed)
    n_states, n_bins = 3, 4
    destination = rng.dirichlet(np.full(n_states, 2.0))
    track = track_transition(rng.uniform(0.05, 0.4, size=n_bins - 1), destination)
    log_stay, log_move = np.log(track[:, 0, :]), np.log(track[:, 1, :])
    emissions = rng.normal(0.0, 2.0, size=(2, n_states * n_states, n_bins))
    slot_of_bin = np.arange(n_bins, dtype=np.int64)
    forward, backward = _link_messages(np.ascontiguousarray(emissions), np.ascontiguousarray(log_stay),
                                       np.ascontiguousarray(log_move), n_states, slot_of_bin, n_bins,
                                       np.log(destination))

    def single(edge, a, b):
        return log_stay[edge, b] if a == b else log_move[edge, b]

    def pair(edge, x, y):
        return single(edge, x // n_states, y // n_states) + single(edge, x % n_states, y % n_states)

    prior = np.log(np.outer(destination, destination)).ravel()
    states = range(n_states * n_states)
    for sample in range(2):
        for b in range(n_bins):
            want_f = np.full(n_states * n_states, -np.inf)
            want_b = np.full(n_states * n_states, -np.inf)
            for path in itertools.product(states, repeat=n_bins):
                head = prior[path[0]] + sum(emissions[sample, path[t], t] for t in range(b)) + sum(
                    pair(t, path[t], path[t + 1]) for t in range(b))
                want_f[path[b]] = max(want_f[path[b]], head)
                tail = sum(pair(t, path[t], path[t + 1]) + emissions[sample, path[t + 1], t + 1]
                           for t in range(b, n_bins - 1))
                want_b[path[b]] = max(want_b[path[b]], tail)
            # centred messages: equal up to one constant per bin (max-product sums of tens of terms: 1e-9)
            got_f, got_b = forward[sample, b], backward[sample, b]
            assert_allclose(got_f - got_f.max(), want_f - want_f.max(), rtol=0, atol=1e-9)
            assert_allclose(got_b - got_b.max(), want_b - want_b.max(), rtol=0, atol=1e-9)


@pytest.mark.method_unit("pr19")
def test_painting_and_its_summary_round_trip_through_the_stage_records(tmp_path):
    """Sol R4 #1-#2: the writer's payload versions are the readers' (one constant per payload in the contract): a
    painting and its summary written by the stage load back at the same identity, through records.load and the
    checked product readers, and a payload of another version is refused."""
    from haplotype_reconstruction.contracts.painting import (
        PAINTING_SCHEMA, PAINTING_SUMMARY_SCHEMA, painting_from_payload, painting_to_payload,
    )
    from haplotype_reconstruction.contracts.payload import to_payload
    from haplotype_reconstruction.core.errors import InputError
    from haplotype_reconstruction.science.painting.diagnostics import summarise
    from haplotype_reconstruction.stages.painting import records

    panel, source, _, parameters, _ = _exchange()
    painting = _paint(panel, source, parameters, batch_samples=8)
    summary = summarise(painting)
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    records.write(file, "painting-identity", painting, summary)
    loaded = records.load(file, "painting-identity", emissions=False)
    assert loaded is not None and loaded.schema == PAINTING_SCHEMA and summary.schema == PAINTING_SUMMARY_SCHEMA
    assert loaded.sample_ids == painting.sample_ids and len(loaded.components) == len(painting.components)
    product = records.Reader("painting-identity", "painting")
    assert product.schema == PAINTING_SCHEMA
    summary_reader = records.Reader("painting-identity", "summary", key=records.SUMMARY, schema=PAINTING_SUMMARY_SCHEMA)
    decoded = summary_reader.decode(dict(to_payload(summary)))
    assert decoded.schema == PAINTING_SUMMARY_SCHEMA
    stale = dict(painting_to_payload(painting))
    stale["schema"] = PAINTING_SCHEMA - 1
    with pytest.raises(InputError):
        painting_from_payload(stale)


@pytest.mark.method_unit("pr17")
@pytest.mark.parametrize("reverse", [False, True])
def test_tied_transpositions_share_one_iteration_budget(reverse):
    # Two equally supported, independent swaps across the same link.
    sites = np.arange(256)
    rows = np.array([sites % 2, 1 - sites % 2, (sites // 2) % 2, 1 - (sites // 2) % 2], np.int8)
    dosage = 2 * np.repeat(rows, 4, axis=0)
    gl = np.full((*dosage.shape, 3), 0.001)
    np.put_along_axis(gl, dosage[..., None], 0.998, axis=2)
    evidence = pb.evidence(gl, np.ones_like(dosage, bool), pb.flat_cohort(*dosage.shape))
    swapped = rows.copy()
    swapped[:, 128:] = rows[[1, 0, 3, 2], 128:]
    panel = pb.make_panel(swapped, positions=1 + 5000 * sites, offsets=(0, 128))
    params = pb.config(label_continuity_check_budget=1, label_continuity_max_moves=1)
    edges = build_bins(panel.positions, pb.genetic_map(), params).n_bins - 1
    model = pb.chain_model(np.full(edges, 0.01), 0.001, 0.5, 5, rate=4.0)
    for cache in (0, 1 << 24):
        kept, outcome = _relabel(panel, evidence, params, model, reverse=reverse, batch=4, cache=cache)
        assert kept is panel and not outcome.moves and not outcome.accepted
        assert outcome.candidate_checks == 1 and outcome.check_budget_reached
        assert any(e.kind == "painting.relabel_class_budget" for e in outcome.tie_events.entries)
