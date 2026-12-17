"""Reference-axis structure, viable transmission and structural reads on small panels."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.simulation.design import SimulationConfig, SourceSpec
from haplotype_reconstruction.simulation.haplotypes import Mosaic, source_at
from haplotype_reconstruction.simulation.source import prepare_contig
from haplotype_reconstruction.simulation.structure import (
    StructuralVariant,
    StructureModel,
    collapsed_copies,
    collapsed_psv_sites,
    copy_alleles,
    draw_collapsed,
    draw_structure,
    filter_crossovers,
    haplotype_carriers,
    paralog_sites,
    structural_counts,
    structured_transmit,
)
from tests.methods.simulation._builders import contig_products, template


def mosaic(source, flips=()):
    return Mosaic([1], [source], [source], flips)


def test_anchor_genealogy_orients_inversion_and_copy_number_to_the_reference():
    model = StructureModel(
        enabled=True,
        variants=(
            StructuralVariant("duplication", "c1", 50, 60, target=90),
            StructuralVariant("inversion", "c1", 10, 20),
            StructuralVariant("deletion", "c1", 30, 40),
            StructuralVariant("unlinked", "c1", 70, 80),
        ),
    )

    def genealogy(anchors, uniforms):
        assert_array_equal(anchors, [10, 30, 90])
        assert uniforms.shape == (3,) and np.all((0 <= uniforms) & (uniforms < 1))
        return [[True, True, False], [False, False, True], [True, True, False]]

    result = draw_structure(model, 14, "c1", 1, 100, 2, genealogy)
    assert_array_equal(result.start, [10, 30, 50, 70])
    assert_array_equal(result.anchor, [10, 30, 90, 70])
    assert_array_equal(result.unlinked, [3])
    assert_array_equal(result.carriers, [[False, False, False, True], [True, False, True, True]])
    assert not result.carriers.flags.writeable


@pytest.mark.parametrize(
    ("variants", "expected"),
    [
        ((("inversion", "c1", 10, 31), ("reversed", "c1", 25, 50)), "must not overlap"),
        ((("duplication", "c1", 10, 20, 35), ("deletion", "c1", 30, 40)), "copy cannot lie inside"),
        ((("moved", "c1", 10, 20, 35), ("reversed", "c1", 30, 40)), "target cannot lie inside"),
        ((("unlinked", "c1", 10, 30, 0, (0,)),), "give no carriers"),
    ],
)
def test_unsupported_overlapping_layouts_and_carrier_lists_are_rejected(variants, expected):
    with pytest.raises(SettingsError, match=expected):
        StructureModel(variants=variants)


def test_random_structural_layouts_are_reproducible_ordered_and_within_extent():
    model = replace(
        StructureModel.preset(),
        inversion_rate=4,
        inversion_span_lo=0.1,
        inversion_span_hi=0.15,
        small_inversion_rate_per_mb=8,
        small_inversion_mean_bp=1000,
        misorder_rate_per_mb=12,
        misorder_mean_bp=1000,
        deletion_rate_per_mb=7,
        deletion_mean_bp=1000,
        duplication_rate_per_mb=10,
        duplication_mean_bp=1000,
        dispersed_fraction=0.5,
        carrier_frequency=1,
    )
    observed = draw_structure(model, 77, "c1", 1, 1_000_000, 5)
    repeated = draw_structure(model, 77, "c1", 1, 1_000_000, 5)
    assert len(observed) >= 10 and len(np.unique(observed.kind)) >= 5
    for name in ("kind", "start", "end", "target", "carriers"):
        assert_array_equal(getattr(observed, name), getattr(repeated, name))
    assert np.all(observed.carriers)
    assert np.all((observed.start >= 1) & (observed.end <= 1_000_001) & (observed.end > observed.start))
    assert np.all(np.diff(observed.start) >= 0)


def test_deletions_and_heterokaryotypic_inversions_filter_only_interior_crossovers():
    model = StructureModel(
        variants=(
            ("inversion", "c1", 10, 20, 0, (0,)),
            ("deletion", "c1", 30, 40, 0, (1,)),
        )
    )
    found = draw_structure(model, 8, "c1", 1, 50, 2)
    states = haplotype_carriers([(mosaic(0), mosaic(1))], found)[0]
    assert_array_equal(states, [[True, False], [False, True]])
    events = np.array([5, 10, 12, 20, 30, 37, 40, 49], dtype=np.float64)
    # Crossover coordinates are exactly retained integer-valued inputs.
    assert_array_equal(filter_crossovers(events, found, states), [5, 10, 20, 30, 40, 49])
    even = np.sort(np.r_[events, 17.0])
    assert_array_equal(filter_crossovers(even, found, states), [5, 10, 12, 17, 20, 30, 40, 49])
    assert_array_equal(filter_crossovers(events, found, np.ones_like(states)), [5, 10, 12, 20, 30, 40, 49])


def test_structured_meiosis_walks_the_physical_order_but_returns_reference_axis_segments():
    model = StructureModel(
        variants=(
            ("reversed", "c1", 10, 20),
            ("moved", "c1", 30, 40, 70),
            ("unlinked", "c1", 50, 60),
        )
    )
    found = draw_structure(model, 8, "c1", 1, 88, 2)
    positions = np.array([5, 10, 11, 12, 15, 21, 32, 35, 42, 51, 55, 66, 72, 75, 80])
    first = mosaic(0, [0, 4])
    second = mosaic(1, [1, 2, 8, 13])
    cuts = np.array([12, 35, 55, 75], dtype=np.float64)
    transmitted, kept, switches = structured_transmit((first, second), 0, cuts, [2, 3], positions, found, coins=[1])
    assert_array_equal(kept, cuts)  # exact known input coordinates, unchanged
    expected = [0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1]
    assert_array_equal(source_at(transmitted, positions), expected)
    assert_array_equal(transmitted.flips, [0, 1, 3, 4, 8, 13])
    assert_array_equal(switches, [10, 12, 20, 35, 40, 55, 60, 70, 75])


def test_duplication_requires_target_ancestry_even_when_no_marker_is_in_the_anchor_segment():
    model = StructureModel(
        paralog_divergence=1,
        variants=(
            ("duplication", "c1", 7, 13, 24, (2,)),
            ("deletion", "c1", 28, 34, 0, (1,)),
        ),
    )
    variants = draw_structure(model, 8, "c1", 1, 40, 3)
    positions = np.array([1, 7, 10, 13, 20, 28, 34], dtype=np.int64)
    panel = np.array([[0, 0, 1, 0, 0, 1, 1], [1, 1, 0, 1, 1, 0, 0]], dtype=np.int8)
    # Source 2 spans the duplication target but no panel marker. Its sequence, not source 0's, defines the copy.
    hidden = Mosaic([1, 24, 25], [0, 2, 0], [0, 2, 0], [])
    parents = [(hidden, mosaic(1))]
    offsets, sites = paralog_sites(variants, positions)
    assert_array_equal(offsets, [0, 2, 2])
    assert_array_equal(sites, [1, 2])
    with pytest.raises(InputError, match="anchor"):
        copy_alleles(parents, variants, positions, panel, np.array([0, 1]), (offsets, sites))
    panel = np.vstack((panel, np.ones(len(positions), dtype=np.int8)))
    present, copied = copy_alleles(parents, variants, positions, panel, np.array([0, 1, 2]), (offsets, sites))
    assert_array_equal(np.flatnonzero(~present[0, 1]), [5])
    assert present[0, 0].all()
    assert_array_equal(copied[0, 0], [-1, 0, 0, -1, -1, -1, -1])
    assert_array_equal(copied[0, 1], np.full(len(positions), -1))


def test_structural_count_thinning_and_copy_depth_have_independent_homologue_effects():
    size = 1000
    initial = np.broadcast_to([100, 20], (size, 2))
    alleles = np.vstack((np.zeros(size, np.int8), np.ones(size, np.int8)))
    present = np.ones((2, size), bool)
    present[0, :250] = False
    present[:, 250:500] = False
    copies = np.full((2, size), -1, np.int8)
    copies[0, 500:750] = 1
    copies[1, 750:] = 0
    result = structural_counts(
        initial,
        alleles,
        present,
        copies,
        np.full(size, 12.0),
        0.0,
        np.random.default_rng(41),
        thin=True,
        duplicate=0.25,
    )
    assert not result[:250, 0].any() and not result[250:500].any()
    assert_array_equal(result[500:750, 0], initial[500:750, 0])
    assert_array_equal(result[750:, 1], initial[750:, 1])
    averages = [result[:250, 1].mean(), result[500:750, 1].mean() - 20, result[750:, 0].mean() - 100]
    # 250 cells imply standard errors below 0.45 reads per cell. Allow more than four times each.
    assert_allclose(averages, [60, 16, 16], atol=2.0, rtol=0)


def test_collapsed_carriers_control_copy_counts_and_psv_mask_at_exact_interval_edges():
    config = StructureModel(
        enabled=True,
        collapsed_fraction=0.4,
        collapsed_mean_bp=15,
        collapsed_psv_share=1.0,
        collapsed_carrier_frequency=1.0,
    )
    found = draw_collapsed(config, 7, "c1", 1, 500, 3)
    assert len(found) >= 4 and np.all(found.end[:-1] <= found.start[1:])
    points = np.arange(1, 501)
    expected = np.any((points[:, None] >= found.start) & (points[:, None] < found.end), axis=1)
    assert_array_equal(collapsed_psv_sites(found, points), expected)
    assert_array_equal(collapsed_copies([(mosaic(1), mosaic(2))], found), np.full((1, len(found)), 2))
    assert draw_collapsed(replace(config, collapsed_fraction=0), 7, "c1", 1, 500, 3) is None


def test_file_panel_structure_reaches_truth_presence_and_collapsed_psv_reads():
    contig = "c1"
    held = template(12, sites=60, spacing=100)
    config = SimulationConfig(
        (contig,),
        cohorts=(6,),
        source=SourceSpec(file="unused"),
        depth=12,
        structure=StructureModel(
            enabled=True,
            variants=(
                ("deletion", contig, 501, 1401, 0, (0, 1, 2, 3, 4, 5)),
                ("duplication", contig, 2501, 3101, 4401, (0, 1, 2, 3, 4, 5)),
            ),
            collapsed_fraction=0.5,
            collapsed_mean_bp=150,
            collapsed_psv_share=1,
            collapsed_carrier_frequency=1,
        ),
    )
    mapped = ChromosomeGeneticMap(contig, default_rate_cm_per_mb=5)
    task = prepare_contig(config, 12, 0, [mapped], None, (), (), held)
    inputs, _, reads, truth = contig_products(task)
    start, stop = 501, 1401
    deletion = (reads.positions >= start) & (reads.positions < stop)
    assert deletion.any()
    assert truth.structure.absent(reads.positions)[:, deletion].all()
    assert not truth.structure.absent(reads.positions)[:, ~deletion].any()
    assert truth.structure.founder_absent(reads.positions)[:, deletion].all()
    assert_array_equal(inputs.structure.present.transpose((0, 2, 1)), ~truth.structure.absent(reads.positions))
    assert len(truth.structure.collapsed_psv_sites) > 0
    assert truth.spurious[truth.structure.collapsed_psv_sites].all()
    assert not truth.alleles[:, truth.spurious, :].any()
    assert np.all(truth.structure.collapsed_copies == 2)
