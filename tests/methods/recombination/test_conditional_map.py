"""Conditional recombination from released chain markers, with explicit exposure gaps."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.recombination.follow import follow_chain
from haplotype_reconstruction.science.recombination.junctions import (
    breakpoint_intervals,
    detect_junctions,
    in_reversed_segment,
    split_at_breakpoints,
)
from haplotype_reconstruction.science.recombination.map import aggregate_map, posterior_intervals
from haplotype_reconstruction.science.recombination.parameters import JunctionParameters, RecombinationParameters
from haplotype_reconstruction.stages.inputs.breakpoints import read_breakpoint_table
from haplotype_reconstruction.stages.recombination import records
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import CheckpointMismatch


@pytest.mark.method_unit("rc01")
def test_breakpoint_table_preserves_order_and_protects_only_inversion_endpoints(tmp_path):
    table = tmp_path / "breakpoints.tsv"
    table.write_text(
        "# input coordinates\nchrom\tstart\tend\treason\n"
        "chr2\t80\t180\treversed_segment_inv\nchr1\t4\t9\tgap # ordinary interval\n"
    )
    parsed = read_breakpoint_table(table)
    assert parsed.rows == (("chr2", 80, 180, "reversed_segment_inv"), ("chr1", 4, 9, "gap"))
    assert parsed.protected() == (("chr2", 80, 80), ("chr2", 180, 180), ("chr1", 4, 9))
    other = tmp_path / "invalid.tsv"
    other.write_text("chrom\tstart\tend\treason\nchr1\t0\t9\tgap\n")
    with pytest.raises(SettingsError, match=r":2:.*1 <= start <= end"):
        read_breakpoint_table(other)


@pytest.mark.method_unit("rc02")
def test_breakpoints_widen_to_overlapping_bins_and_keep_the_inversion_interior():
    positions = np.arange(5, 100, 10)
    components = np.repeat(np.arange(2, dtype=np.int32), 5)
    breakpoints = (np.array([[13, 17]]), np.array([[34, 85]]), ("inversion",))
    edges = (np.arange(0, 51, 10), np.arange(50, 101, 10))
    assert breakpoint_intervals(breakpoints) == [(13, 17), (34, 34), (85, 85)]
    segments, origin, masked = split_at_breakpoints(positions, components, breakpoints, edges)
    assert_array_equal(segments, [0, -1, 1, -1, 2, 3, 3, 3, -1, 4])
    assert_array_equal(origin, [0, 0, 0, 1, 1])
    assert masked == 3
    assert_array_equal(in_reversed_segment([[35, 65], [25, 65], [75, 95]], breakpoints), [True, False, False])


@pytest.mark.method_unit("rc03")
def test_chain_follows_released_markers_across_missing_bins_but_stops_at_resets():
    left = np.arange(1, 81, 10)
    segment = np.repeat([0, 1, 2], [5, 2, 1])
    events, reported, spans, counts, markers = follow_chain(
        np.array([0, -1, 1, 1, 1, 0, -1, 1]),
        np.array([0.875, 0.0, 0.75, 0.875, 0.875, 1.0, 0.0, 1.0]),
        np.array([True, False, False, False, False, True, False, True]),
        left, left + 10, left + 5, segment,
    )
    # Coordinates and original binary-exact supports are copied into the called row.
    assert_array_equal(events, [[6.0, 26.0, 0.875, 0.75, 0]])
    assert_array_equal(reported, [[1, 30]])
    assert_array_equal(spans, [[6.0, 46.0, 0]])
    assert counts == (6, 5, 1)
    assert_array_equal(markers[0], [0, 2, 3, 4, 5, 7])
    assert_array_equal(markers[1], [True, False, False, False, True, True])


@pytest.mark.method_unit("rc04")
@pytest.mark.parametrize("odd", [False, True])
def test_haldane_conditional_count_obeys_parity_and_allocates_by_genetic_mass(odd):
    positions = np.array([10.0, 50.0, 100.0])
    knots = np.array([10.0, 30.0, 50.0, 70.0, 100.0])
    morgans = np.array([0.0, 0.1, 0.4, 0.4, 0.4])
    counts, exposure = posterior_intervals(
        positions, np.array([True, False, False]), np.array([0.0, float(odd), float(odd)]),
        knots, 0.0, morgans[[0, 2, 4]], knots, morgans,
    )
    # Endpoint conditioning uses expected Poisson counts for a specified parity.
    expected = 0.4 / np.tanh(0.4) if odd else 0.4 * np.tanh(0.4)
    np.testing.assert_allclose(
        counts, [expected / 4, 3 * expected / 4, 0.4 * odd, 0.6 * odd],
        rtol=1e-9, atol=1e-10,
    )  # Roundoff-scale differences in a crossover expectation of order one are immaterial.
    assert_array_equal(exposure, [20, 20, 20, 30])


@pytest.mark.method_unit("rc05")
def test_map_uses_meiosis_exposure_for_rates_and_union_length_for_cumulative_cm():
    metrics = aggregate_map(
        np.array([0.0, 100.0, 200.0, 300.0]),
        np.array([[10.0, 130.0, 0.9, 0.9, 0.0]]),
        np.array([[10.0, 130.0, 0.0], [10.0, 80.0, 0.0]]),
        np.array([[0.75, 0.25, 0.0], [0.25, 0.0, 0.0]]),
        np.array([[90.0, 30.0, 0.0], [70.0, 0.0, 0.0]]),
        None, None,
    )
    assert_array_equal(metrics.covered_bp, [90.0, 30.0, 0.0])
    assert_array_equal(metrics.exposure_meiosis_bp, [160.0, 30.0, 0.0])
    # Above last-bit drift and far below one crossover or one cM.
    assert_allclose(metrics.crossover_count, [0.75, 0.25, 0.0], rtol=1e-9, atol=1e-10)
    assert_allclose(metrics.cM_on_covered_bp, [56.25, 25.0, np.nan], rtol=1e-9)
    assert_allclose(metrics.cumulative_observed_cM, [0.0, 56.25, 81.25, 81.25], rtol=1e-9)
    assert np.isnan(metrics.rate_cM_per_Mb[-1])


@pytest.mark.method_unit("rc06")
def test_junction_admission_counts_distinct_parents_and_retains_callable_even_edges():
    parents = np.array([0, 0, 1, 2])
    children = np.array([3, 4, 5, 6])
    crossovers = np.array([[10, 30, 1, 1, 0], [20, 40, 1, 1, 0], [30, 50, 1, 1, 0]], dtype=float)
    reported = np.array([[8, 32], [18, 43], [28, 52]])
    spans = np.tile([1.0, 70.0, 0.0], (4, 1))
    counts = np.array([0, 1, 2, 3, 3])

    def detect(minimum_parents):
        return detect_junctions(
            "chr1", tuple(f"s{i}" for i in range(7)), parents, children, crossovers, counts, reported, spans,
            np.arange(5), JunctionParameters(minimum_parents=minimum_parents), ChromosomeGeneticMap("chr1"),
        )

    assert detect(3) == ()
    locus, = detect(2)
    assert (locus.left_bp, locus.right_bp) == (8, 52)
    assert (locus.calls, locus.parents_with_calls, locus.odd_meioses, locus.decidable_meioses) == (3, 2, 3, 4)


@pytest.mark.method_unit("rc07")
def test_recombination_requires_a_new_checkpoint_for_an_alternative_parameter_setting(tmp_path):
    names = ("parent", "child")
    edges = ParentEdges(names, np.array([0]), np.array([1]), np.array([0]), np.array([0, 1]), np.array([2, 2]))
    genetic_map = ChromosomeGeneticMap("chr1")
    params = RecombinationParameters(bin_bp=100)
    original = records.derivation("chr1", names, "phase-id", edges, params, genetic_map)
    revised = records.derivation("chr1", names, "phase-id", edges, replace(params, bin_bp=200), genetic_map)
    assert revised.identity != original.identity

    checkpoint = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1")
    assert records.bind(checkpoint, original) == original.identity
    same_file = CheckpointFile(tmp_path / "chr1.ckpt", kind="contig", name="chr1")
    assert records.bind(same_file, original) == original.identity
    with pytest.raises(CheckpointMismatch, match="derivation .* differs from expected"):
        records.bind(same_file, revised)
    independent = CheckpointFile(tmp_path / "other.ckpt", kind="contig", name="chr1")
    assert records.bind(independent, revised) == revised.identity
