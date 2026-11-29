"""OU29: truth records — alleles, painting chunks, crossovers, manifest, truth pedigree (docs/methods/simulation.md#ou29).

Alignment of observations and truth on sample/site axes, founder allele reconstruction from stable source IDs,
half-open marker-index truth painting chunks (union of homologue bounds, merging adjacent equal labels, fractional
crossovers), float-precision crossovers filtered to analysed children, flips, spurious-site invariants, and
schema-checked record round-trips.
"""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.simulation.design import SimulationDesign
from haplotype_reconstruction.simulation.haplotypes import Mosaic
from haplotype_reconstruction.simulation.truth import (
    COMPLETE,
    IN_PROGRESS,
    SCHEMA,
    ContigTruth,
    FounderMosaics,
    SimulationManifest,
    TruthCrossovers,
    TruthFlips,
    TruthPainting,
    founder_alleles,
    truth_crossovers,
    truth_flips,
    truth_founder_mosaics,
    truth_from_record,
    truth_painting,
    truth_record,
)
from tests.methods.simulation._builders import contig_products, plan

pytestmark = pytest.mark.method_unit("ou29")


def test_contig_result_aligns_observations_truth_painting_founders_and_flips():
    # Observed-sample alleles, founder_haplotypes, painting chunks and flips must satisfy the exact algebraic
    # identity: truth.alleles[s, l, slot] == truth.founder_haplotypes[founder(s, l, slot), l] ^ flipped(s, l, slot).
    result = plan(
        seed=41,
        contigs=("c1",),
        cohorts=(5, 6),
        rate_cm_per_mb=80.0,
        design=SimulationDesign(observe_cohorts=(2,)),
    )
    task = result.contigs[0]
    _, counts, reads, truth = contig_products(task)

    assert reads.contig == "c1"
    assert reads.sample_ids == truth.sample_ids == result.observed.samples
    np.testing.assert_array_equal(reads.positions, truth.positions)
    assert reads.counts.shape == (len(truth.sample_ids), len(truth.positions), 2)
    assert reads.counts.dtype == np.int32
    np.testing.assert_array_equal(reads.counts, counts.astype(np.int32))
    assert truth.alleles.shape == (len(truth.sample_ids), len(truth.positions), 2)
    assert truth.alleles.dtype == np.int8

    founders = truth.founder_haplotypes
    n_samples, n_sites = len(truth.sample_ids), len(truth.positions)
    reconstructed = np.empty((n_samples, n_sites, 2), dtype=np.int8)
    for s in range(n_samples):
        lo, hi = int(truth.painting.offsets[s]), int(truth.painting.offsets[s + 1])
        starts = truth.painting.start[lo:hi]
        ends = truth.painting.end[lo:hi]
        # Chunks partition [0, L) into contiguous non-empty half-open intervals.
        assert starts[0] == 0
        assert ends[-1] == n_sites
        assert np.all(starts < ends)
        np.testing.assert_array_equal(ends[:-1], starts[1:])
        for c in range(lo, hi):
            l0, l1 = int(truth.painting.start[c]), int(truth.painting.end[c])
            reconstructed[s, l0:l1, 0] = founders[truth.painting.hap1[c], l0:l1]
            reconstructed[s, l0:l1, 1] = founders[truth.painting.hap2[c], l0:l1]
        for slot in (0, 1):
            f_lo = int(truth.flips.offsets[2 * s + slot])
            f_hi = int(truth.flips.offsets[2 * s + slot + 1])
            reconstructed[s, truth.flips.markers[f_lo:f_hi], slot] ^= 1

    np.testing.assert_array_equal(truth.alleles, reconstructed)
    # ContigTruth arrays are frozen read-only views.
    assert not truth.alleles.flags.writeable
    assert not truth.positions.flags.writeable
    assert not truth.painting.start.flags.writeable


def test_truth_painting_uses_union_of_bounds_merges_equal_labels_and_maps_fractional_events():
    # Markers at 100, 200, 300, 400, 500, 600.
    # Homologue 0 switches founder 0 -> 1 at fractional bp 250.5 (between markers 1 and 2 -> index 2)
    # and switches 1 -> 2 at 500.0 (exact on marker index 4 -> index 4).
    # Homologue 1 switches founder 3 -> 4 at 300.0 (index 2, same marker as hap0's fractional switch)
    # and switches 4 -> 5 at 450.2 (index 4), plus has a sub-marker-gap excursion 5 -> 6 -> 5 between 450.2 and 460.0
    # that covers no marker (so adjacent identical labels merge).
    positions = np.array([100, 200, 300, 400, 500, 600], dtype=np.int64)
    hap0 = Mosaic([100.0, 250.5, 500.0], [10, 11, 12], [0, 1, 2], [])
    hap1 = Mosaic([100.0, 300.0, 450.2, 460.0, 470.0], [20, 21, 22, 23, 22], [3, 4, 5, 6, 5], [])
    # Second sample has a switch only on hap0 at index 1 and a switch only on hap1 at index 3 (union of bounds).
    hap2 = Mosaic([100.0, 200.0], [10, 11], [0, 1], [])
    hap3 = Mosaic([100.0, 400.0], [20, 21], [3, 4], [])

    for use_source in (False, True):
        painting = truth_painting([(hap0, hap1), (hap2, hap3)], positions, source=use_source)
        np.testing.assert_array_equal(painting.offsets, [0, 3, 6])
        # Sample 0: chunks [0, 2), [2, 4), [4, 6)
        np.testing.assert_array_equal(painting.start[:3], [0, 2, 4])
        np.testing.assert_array_equal(painting.end[:3], [2, 4, 6])
        # Sample 1: union of boundaries {0, 1, 3, 6}
        np.testing.assert_array_equal(painting.start[3:], [0, 1, 3])
        np.testing.assert_array_equal(painting.end[3:], [1, 3, 6])
        # Every marker inside every chunk matches exact right-continuous mosaic lookup.
        for s, pair in enumerate(((hap0, hap1), (hap2, hap3))):
            lo, hi = int(painting.offsets[s]), int(painting.offsets[s + 1])
            for c in range(lo, hi):
                for idx in range(int(painting.start[c]), int(painting.end[c])):
                    for slot, expected_label in ((0, painting.hap1[c]), (1, painting.hap2[c])):
                        seg = np.searchsorted(pair[slot].starts, positions[idx], side="right") - 1
                        truth_label = (pair[slot].source if use_source else pair[slot].founder)[seg]
                        assert expected_label == truth_label


def test_founder_alleles_reconstructs_via_stable_source_ids_and_refuses_absent_source():
    # Compact panel carries sparse stable source IDs [2, 5, 9] (not contiguous 0..2).
    positions = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    source_id = np.array([2, 5, 9], dtype=np.int32)
    source_haps = np.array(
        [
            [0, 1, 0, 1, 0],  # source_id 2
            [1, 1, 0, 0, 1],  # source_id 5
            [0, 0, 1, 1, 1],  # source_id 9
        ],
        dtype=np.int8,
    )
    # One diploid founder: hap 0 switches source 2 -> 9 at bp 30 (marker 2); hap 1 is source 5 everywhere.
    f0 = Mosaic([10.0, 30.0], [2, 9], [0, 0], [])
    f1 = Mosaic([10.0], [5], [1], [])
    mosaics = truth_founder_mosaics([(f0, f1)], positions)
    np.testing.assert_array_equal(mosaics.offsets, [0, 2, 3])
    np.testing.assert_array_equal(mosaics.start, [0, 2, 0])
    np.testing.assert_array_equal(mosaics.source, [2, 9, 5])

    empty_paint = TruthPainting(
        np.array([0, 1], np.int64), np.array([0], np.int64), np.array([5], np.int64),
        np.array([0], np.int32), np.array([1], np.int32),
    )
    empty_xo = TruthCrossovers(
        np.empty(0, np.int64), (), (), np.empty(0, np.int8), np.empty(0, np.int64),
        np.array([0], np.int64), np.empty(0, np.float64),
    )
    truth = ContigTruth(
        sample_ids=("S0",),
        positions=positions,
        alleles=np.zeros((1, 5, 2), np.int8),
        painting=empty_paint,
        crossovers=empty_xo,
        source_haplotypes=source_haps,
        source_id=source_id,
        source_population=np.zeros(3, np.int32),
        total_sources=10,
        reference_derived=np.zeros(5, bool),
        founder_mosaics=mosaics,
        source_painting=empty_paint,
        flips=TruthFlips(np.zeros(3, np.int64), np.empty(0, np.int64)),
        dropped_positions=np.empty(0, np.int64),
    )
    expected = np.array([[0, 1, 1, 1, 1], [1, 1, 0, 0, 1]], dtype=np.int8)
    np.testing.assert_array_equal(founder_alleles(truth), expected)
    np.testing.assert_array_equal(truth.founder_haplotypes, expected)

    # Missing source ID in mosaic raises InputError.
    bad_mosaics = FounderMosaics(np.array([0, 1], np.int64), np.array([0], np.int64), np.array([7], np.int32))
    bad_truth = ContigTruth(
        sample_ids=("S0",), positions=positions, alleles=np.zeros((1, 5, 2), np.int8),
        painting=empty_paint, crossovers=empty_xo, source_haplotypes=source_haps, source_id=source_id,
        source_population=np.zeros(3, np.int32), total_sources=10, reference_derived=np.zeros(5, bool),
        founder_mosaics=bad_mosaics, source_painting=empty_paint,
        flips=TruthFlips(np.zeros(3, np.int64), np.empty(0, np.int64)), dropped_positions=np.empty(0, np.int64),
    )
    with pytest.raises(InputError):
        founder_alleles(bad_truth)


def test_truth_crossovers_filters_analysed_children_and_retains_float_precision():
    # With a generating genetic map, crossover positions are continuous floats (not rounded to integer bp).
    cmap = ChromosomeGeneticMap("c1", positions_bp=[0.0, 200_000.0], map_cm=[0.0, 200.0])
    result = plan(
        seed=19,
        contigs=("c1",),
        cohorts=(4, 6),
        maps=[cmap],
        design=SimulationDesign(observe_cohorts=(2,)),
    )
    xo = result.contigs[0].crossovers
    assert xo.positions.dtype == np.float64
    assert len(xo.positions) > 0
    # Continuous genetic-map crossovers retain non-integer float precision.
    assert np.any(xo.positions != np.round(xo.positions))
    # Only observed (cohort 2) children appear, with child_index on the analysed axis 0..N-1.
    assert set(xo.child) == set(result.observed.samples)
    assert np.all((xo.child_index >= 0) & (xo.child_index < len(result.observed.samples)))
    assert np.all(xo.cohort_index == 1)  # cohort 2 -> cohort_index 1

    # Direct unit test of truth_crossovers filtering and indexing.
    gametes = [
        (0, 0, "F0", np.array([123.456])),
        (0, 1, "F1", np.array([])),
        (1, 0, "F0", np.array([200.25, 350.75])),  # row 1 not analysed -> excluded
        (2, 0, "F1", np.array([444.125])),
    ]
    packed = truth_crossovers(gametes, {0: 0, 2: 1}, ("C0", "C1", "C2"), (1, 1, 2))
    assert packed.child == ("C0", "C0", "C2")
    assert packed.parent == ("F0", "F1", "F1")
    np.testing.assert_array_equal(packed.child_index, [0, 0, 1])
    np.testing.assert_array_equal(packed.parent_slot, [0, 1, 0])
    np.testing.assert_array_equal(packed.cohort_index, [0, 0, 1])
    np.testing.assert_array_equal(packed.offsets, [0, 1, 1, 2])
    # Exact equality holds by construction: stored float64 values are preserved verbatim.
    np.testing.assert_array_equal(packed.positions, [123.456, 444.125])


def test_truth_flips_packs_per_haplotype_in_sample_then_slot_order():
    m0 = Mosaic([1.0], [0], [0], [2, 5])
    m1 = Mosaic([1.0], [1], [1], [])
    m2 = Mosaic([1.0], [0], [0], [0, 3, 7])
    m3 = Mosaic([1.0], [1], [1], [1])
    flips = truth_flips([(m0, m1), (m2, m3)])
    np.testing.assert_array_equal(flips.offsets, [0, 2, 2, 5, 6])
    np.testing.assert_array_equal(flips.markers, [2, 5, 0, 3, 7, 1])


def test_contig_truth_rejects_spurious_site_with_alt_allele_or_bad_shape():
    result = plan(seed=7, contigs=("c1",), cohorts=(4,))
    _, _, _, truth = contig_products(result.contigs[0])
    # Default spurious mask is all-False and aligned with positions.
    assert truth.spurious.shape == truth.positions.shape
    assert not np.any(truth.spurious)

    # Misaligned spurious mask -> InputError.
    with pytest.raises(InputError):
        ContigTruth(**{**truth.__dict__, "spurious": np.zeros(len(truth.positions) + 1, bool)})

    # Spurious marking a site carrying an ALT allele -> InputError.
    alt_sites = np.flatnonzero(truth.alleles.any(axis=(0, 2)))
    assert len(alt_sites) > 0
    bad_spurious = np.zeros(len(truth.positions), bool)
    bad_spurious[alt_sites[0]] = True
    with pytest.raises(InputError):
        ContigTruth(**{**truth.__dict__, "spurious": bad_spurious})


def test_truth_record_and_manifest_roundtrip_and_schema_validation():
    result = plan(seed=23, contigs=("c1", "c2"), cohorts=(4, 4))
    _, _, _, truth = contig_products(result.contigs[0])

    encoded = truth_record(truth)
    # Computed founder_haplotypes is never stored; optional absent fields are omitted.
    assert "founder_haplotypes" not in encoded
    for absent in ("structure", "injected_alleles", "injected_mask", "contamination_share",
                   "contamination_donor", "duplicate_rate", "library_error_factor"):
        assert absent not in encoded
    assert encoded["schema"] == SCHEMA

    decoded = truth_from_record(encoded)
    assert decoded.sample_ids == truth.sample_ids
    np.testing.assert_array_equal(decoded.positions, truth.positions)
    np.testing.assert_array_equal(decoded.alleles, truth.alleles)
    np.testing.assert_array_equal(decoded.founder_haplotypes, truth.founder_haplotypes)
    np.testing.assert_array_equal(decoded.painting.start, truth.painting.start)
    np.testing.assert_array_equal(decoded.painting.end, truth.painting.end)
    np.testing.assert_array_equal(decoded.crossovers.positions, truth.crossovers.positions)
    np.testing.assert_array_equal(decoded.flips.markers, truth.flips.markers)

    # Unsupported schema raises InputError.
    with pytest.raises(InputError):
        truth_from_record({**encoded, "schema": SCHEMA + 99})

    # SimulationManifest round-trip (both IN_PROGRESS and COMPLETE, with optional rates).
    in_prog = SimulationManifest(IN_PROGRESS, None, 98765, ("c1", "c2"), {"stage": "simulation"})
    rec_in = in_prog.record()
    assert "allele_misread" not in rec_in
    assert "injected_outlier_rate" not in rec_in
    assert SimulationManifest.from_record(rec_in) == in_prog

    complete = SimulationManifest(
        COMPLETE, 23, 23, ("c1", "c2"), {"stage": "simulation"},
        sample_ids=result.observed.samples,
        observed=result.observed,
        generated=result.generated,
        populations=("pop0",),
        allele_misread=0.01,
        injected_outlier_rate=0.02,
    )
    decoded_manifest = SimulationManifest.from_record(complete.record())
    assert decoded_manifest == complete
    assert decoded_manifest.observed == result.observed
    assert decoded_manifest.generated == result.generated

    with pytest.raises(InputError):
        SimulationManifest.from_record({**complete.record(), "schema": 0})
