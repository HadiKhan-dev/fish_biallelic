"""Painting cache paths, planted label exchanges and released founder sharing."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.painting import TrackStatus
from haplotype_reconstruction.contracts.pair_sharing import PairSharing, contig_pair_lengths
from haplotype_reconstruction.outputs.reports.pair_sharing import pair_frame
from haplotype_reconstruction.science.painting.fidelity import ChainModel
from haplotype_reconstruction.science.painting.label_continuity import _add_transposition_gains, relabel_component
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
    parameters = pb.config(snps_per_bin=5, reference_snps_per_bin=10)
    model = ChainModel(4.0, 0.001, 0.5, 0.0, np.full(11, 0.08))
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
        **kwargs,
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

    def inspect(*args, parts=None, **kwargs):
        result = builder(*args, parts=parts, **kwargs)
        if parts is not None:
            starts, stops, bins = parts
            split = bins == 5
            assert_array_equal(starts[split], [25, 27])
            assert_array_equal(stops[split], [27, 30])
            whole = builder(*args, **kwargs)[0]
            # Split-bin and whole-bin kernels sum the same log factors in different orders.
            assert_allclose(result[0][..., split].sum(axis=-1), whole[..., 5], atol=1e-10, rtol=0)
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
    _add_transposition_gains(found, left, right, eligible, swaps, 4)
    baseline = np.max(left[:, eligible] + right[:, eligible], axis=-1)
    for j, (a, b) in enumerate(swaps):
        order = np.arange(4)
        order[[a, b]] = order[[b, a]]
        diplotypes = (4 * order[:, None] + order).ravel()
        expected = (np.max(left[:, eligible] + right[:, eligible][..., diplotypes], axis=-1) - baseline).sum(axis=1)
        assert_allclose(found[:, j], expected, atol=1e-10, rtol=0)  # same sums, different slicing and reductions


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
    assert outcome.switches_before == 16 and outcome.switches_after == 0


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
    assert move.identified and move.painted_switch_change == -8


@pytest.mark.method_unit("pr19")
def test_reference_painting_uses_fine_row_maps_and_its_own_binning_model():
    panel, source, alleles, parameters, _ = _exchange()
    fine_models, reference_models = [], []
    fine = _paint(panel, source, parameters, batch_samples=8, model_sink=lambda _, model: fine_models.append(model))
    reference = _paint(
        panel, source, replace(parameters, snps_per_bin=parameters.reference_snps_per_bin),
        batch_samples=8, label_continuity=fine.label_continuity,
        model_sink=lambda _, model: reference_models.append(model),
    )
    assert fine.label_continuity[0].accepted
    assert reference.label_continuity[0] is fine.label_continuity[0]
    assert fine.robustness_epsilon == reference.robustness_epsilon == 0.001  # stored input
    assert fine.sample_ids == reference.sample_ids == source.sample_ids
    for painting, bins in [(fine, 12), (reference, 6)]:
        component, = painting.components
        assert component.bins.n_bins == bins
        assert_array_equal(component.panel.inference, alleles)
    assert (len(fine_models[0].theta), len(reference_models[0].theta)) == (11, 5)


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
