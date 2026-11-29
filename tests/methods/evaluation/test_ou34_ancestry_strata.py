"""OU34: truth ancestry masks — represented ancestry, copy counts and strata (docs/methods/evaluation.md#ou34).

Projection of half-open marker-index truth chunks onto markers (including the terminal marker via end=L), founder
presence counted once per sample vs homologue copies counted separately, ignoring unknown ancestry, conservation across
absent/single/multi strata, all three missing-allele sources (uncalled, unmatched founder, uncovered marker), structural
deletion exclusion in evaluate_chromosome, and agreement with a brute-force reference over fixed seeds.
"""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.evaluation.evaluate import evaluate_chromosome
from haplotype_reconstruction.evaluation.founders import evaluate_founders, represented_ancestry
from haplotype_reconstruction.evaluation.identity import copy_counts, stratum_counts
from haplotype_reconstruction.evaluation.tasks import ChromosomeInput
from haplotype_reconstruction.results.panels import StagePanel
from haplotype_reconstruction.simulation.structure import DELETION, StructureTruth
from tests.methods.evaluation._builders import make_contig_truth, make_painting

pytestmark = pytest.mark.method_unit("ou34")


def _reference_copy_counts(painting, n_sites, n_founders):
    """Direct per-chunk brute-force reference for copy counts [F, L]."""
    counts = np.zeros((n_founders, n_sites), dtype=np.int32)
    for left, right, h1, h2 in zip(painting.start, painting.end, painting.hap1, painting.hap2, strict=True):
        for h in (int(h1), int(h2)):
            if 0 <= h < n_founders:
                counts[h, int(left) : int(right)] += 1
    return counts


def test_half_open_chunks_terminal_marker_homologue_copies_and_unknown_ancestry():
    # L = 6 markers, F = 4 founders, N = 3 samples:
    # Sample 0: homozygous F0 on [0, 3) (copy count 2, presence True), then (F0, F1) on [3, 6) (includes marker 5!).
    # Sample 1: (F1, -1) on [0, 4) (unknown -1 ignored!), then (F2, 99) on [4, 6) (out-of-range 99 ignored!).
    # Sample 2: (F2, F2) on [0, 2), then (-1, -1) on [2, 6).
    # Founder 3 is never carried -> absent everywhere.
    positions = np.arange(1, 7, dtype=np.int64) * 100
    painting = make_painting([
        [(0, 3, 0, 0), (3, 6, 0, 1)],
        [(0, 4, 1, -1), (4, 6, 2, 99)],
        [(0, 2, 2, 2), (2, 6, -1, -1)],
    ])
    counts = copy_counts(painting, positions, 4)
    rep = represented_ancestry(painting, positions, 4)

    expected_counts = np.array(
        [
            [2, 2, 2, 1, 1, 1],  # F0: hom in S0 on [0,3), single in S0 on [3,6)
            [1, 1, 1, 2, 1, 1],  # F1: S1 on [0,4), S0 on [3,6) -> marker 3 has 2 copies!
            [2, 2, 0, 0, 1, 1],  # F2: hom in S2 on [0,2), single in S1 on [4,6)
            [0, 0, 0, 0, 0, 0],  # F3: absent everywhere
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(rep, expected_counts > 0)
    # Boundary checks: marker 2 is inside [0, 3), marker 3 is outside [0, 3) and inside [3, 6), marker 5 included.
    assert counts[0, 2] == 2 and counts[0, 3] == 1 and counts[0, 5] == 1
    assert counts[1, 3] == 2 and counts[1, 4] == 1


def test_strata_conservation_and_three_missing_sources():
    # F = 3 founders over L = 8 markers; painting creates all three strata (absent=0, single=1, multi>=2).
    positions = np.arange(1, 9, dtype=np.int64) * 100
    truth = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],  # F0
            [1, 1, 1, 1, 1, 1, 1, 1],  # F1
            [0, 1, 0, 1, 0, 1, 0, 1],  # F2 (left unmatched: K = 2 < F = 3)
        ],
        dtype=np.int8,
    )
    # Sample 0: (0, 0) on [0, 4) [F0 multi], (1, 2) on [4, 8) [F1 & F2 single]
    # Sample 1: (1, 1) on [0, 4) [F1 multi], (0, 1) on [4, 8) [F0 single, F1 multi]
    painting = make_painting([
        [(0, 4, 0, 0), (4, 8, 1, 2)],
        [(0, 4, 1, 1), (4, 8, 0, 1)],
    ])
    counts = copy_counts(painting, positions, 3)
    rep = represented_ancestry(painting, positions, 3)
    # Conservation of valid homologues: 2 * N = 4 at every site.
    np.testing.assert_array_equal(counts.sum(axis=0), np.full(8, 4))

    # Panel covers sites [0..5] (sites 6, 7 uncovered!) with K = 2 rows matching F0 and F1:
    # - row 0 (F0): site 0 uncalled (-1, multi), site 4 wrong (1 instead of 0, single)
    # - row 1 (F1): site 1 wrong (0 instead of 1, multi), site 5 uncalled (-1, multi)
    # - F2 unmatched: sites [0..3] absent, sites [4..5] single; sites [6..7] uncovered single.
    panel_calls = np.array(
        [
            [-1, 0, 0, 0, 1, 0],
            [1, 0, 1, 1, 1, -1],
        ],
        dtype=np.int8,
    )
    panels = [(positions[:6], panel_calls)]
    summary, _, matches = evaluate_founders(panels, positions, truth, rep, contig="c1", stage="s")
    strata = stratum_counts(panels, matches, dict(haplotypes=truth, positions=positions), counts)

    # Exact hand-derived counts per stratum:
    # absent (c == 0): F2 sites 0..3 -> 4 truth alleles; F2 is unmatched -> 0 correct, 0 wrong, 4 missing.
    assert strata["absent"] == dict(truth_alleles=4, correct=0, wrong=0, missing=4)
    # single (c == 1): F0 sites 4..7 (4) + F2 sites 4..7 (4) = 8 truth alleles.
    #   F0 matched on sites 4..5: site 4 wrong (1), site 5 correct (1); sites 6..7 uncovered (2 missing).
    #   F2 unmatched on sites 4..7: 4 missing. Total missing = 6.
    assert strata["single"] == dict(truth_alleles=8, correct=1, wrong=1, missing=6)
    # multi (c >= 2): F0 sites 0..3 (4) + F1 sites 0..7 (8) = 12 truth alleles.
    #   F0 sites 0..3: 1 uncalled (missing), 3 correct.
    #   F1 sites 0..5: 1 wrong, 1 uncalled (missing), 4 correct; sites 6..7 uncovered (2 missing).
    #   Total: 7 correct, 1 wrong, 4 missing.
    assert strata["multi"] == dict(truth_alleles=12, correct=7, wrong=1, missing=4)

    # Cross-check exact conservation with evaluate_founders summary.
    assert sum(v["truth_alleles"] for v in strata.values()) == truth.size
    for v in strata.values():
        assert v["correct"] + v["wrong"] + v["missing"] == v["truth_alleles"]
    assert strata["absent"]["truth_alleles"] == summary["absent_truth_alleles"]
    assert strata["single"]["truth_alleles"] + strata["multi"]["truth_alleles"] == summary["represented_truth_alleles"]
    assert (
        strata["single"]["correct"] + strata["single"]["wrong"] + strata["multi"]["correct"] + strata["multi"]["wrong"]
        == summary["represented_matched_called_alleles"]
    )
    assert strata["single"]["wrong"] + strata["multi"]["wrong"] == summary["represented_matched_called_errors"]
    assert (
        strata["single"]["wrong"] + strata["single"]["missing"] + strata["multi"]["wrong"] + strata["multi"]["missing"]
        == summary["represented_truth_to_panel_errors_missing"]
    )


def test_structural_deletion_marks_founder_alleles_not_represented():
    # In evaluate_chromosome, founder alleles inside a deletion carried by that founder are treated as not represented.
    positions = np.array([100, 200, 300, 400, 500, 600], dtype=np.int64)
    founders = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int8)
    alleles = np.zeros((1, 6, 2), dtype=np.int8)
    alleles[0, :, 1] = 1
    painting = make_painting([[(0, 6, 0, 1)]])
    # Founder 0 carries a deletion on [200, 500) -> sites at 200, 300, 400 (3 markers) absent for founder 0.
    structure = StructureTruth(
        kind=np.array([DELETION], dtype=np.int8),
        start=np.array([200], dtype=np.int64),
        end=np.array([500], dtype=np.int64),
        target=np.array([0], dtype=np.int64),
        founder_carries=np.array([[True], [False]], dtype=bool),
        sample_carries=np.array([[[True], [False]]], dtype=bool),
        switch_offsets=np.array([0], dtype=np.int64),
        switch_positions=np.empty(0, dtype=np.float64),
        paralog_offsets=np.array([0, 0], dtype=np.int64),
        paralog_sites=np.empty(0, dtype=np.int64),
    )
    truth = make_contig_truth(("S0",), positions, alleles, founders, painting=painting, structure=structure)
    panel = StagePanel(positions, founders)
    ev = evaluate_chromosome(ChromosomeInput("c1", truth, {"discovery": (panel,)}), ("S0",), ("discovery",))
    # Without deletion all 12 alleles would be represented; with deletion 3 of founder 0's alleles are absent.
    assert ev.founders[0]["represented_truth_alleles"] == 9
    assert ev.founders[0]["absent_truth_alleles"] == 3


def test_agreement_with_brute_force_reference_over_fixed_seeds(rng):
    for _ in range(5):
        n_founders = int(rng.integers(2, 7))
        n_samples = int(rng.integers(2, 8))
        n_sites = int(rng.integers(25, 45))
        positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
        chunks_per_sample = []
        for _ in range(n_samples):
            cuts = sorted(rng.choice(np.arange(1, n_sites), size=int(rng.integers(0, 4)), replace=False).tolist())
            bounds = [0, *cuts, n_sites]
            sample_chunks = []
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
                h1 = int(rng.integers(-1, n_founders + 1))  # includes -1 and n_founders (unknown)
                h2 = int(rng.integers(-1, n_founders + 1))
                sample_chunks.append((lo, hi, h1, h2))
            chunks_per_sample.append(sample_chunks)
        painting = make_painting(chunks_per_sample)
        got_counts = copy_counts(painting, positions, n_founders)
        ref_counts = _reference_copy_counts(painting, n_sites, n_founders)
        np.testing.assert_array_equal(got_counts, ref_counts)
        np.testing.assert_array_equal(represented_ancestry(painting, positions, n_founders), ref_counts > 0)
