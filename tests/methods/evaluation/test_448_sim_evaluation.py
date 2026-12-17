"""Full truth denominators, ordered projections and bounded identity batches."""

import numpy as np
import pytest

from haplotype_reconstruction.evaluation import evaluate, founders, identity, metrics


def test_site_qc_only_restricts_sample_counts():
    positions = np.arange(1, 7)
    truth = np.array([[0, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 1]], np.int8)
    covered = positions != 2
    summary, _, _ = founders.evaluate_founders(
        [(positions[covered], truth[:, covered])], positions, truth, np.ones_like(truth, bool), contig="c1", stage="s"
    )
    assert summary["uncovered_markers"] == 1
    assert summary["truth_to_panel_errors_missing"] == 2
    assert "Founder completeness uses every truth marker" in evaluate.SITE_QC_INTERPRETATION


@pytest.mark.parametrize("length", [700, 4_000])
def test_batched_identity_preserves_row_flags_and_set_coverage(length, monkeypatch):
    rng = np.random.default_rng(594)
    truth = rng.integers(0, 2, (7, length), dtype=np.int8)
    truth[0, :200] = truth[1, :200]
    sites = np.arange(1, length + 1, dtype=np.int64)
    calls = np.repeat(truth, 4, axis=0)
    calls[-1, 300:400] = -1
    calls[-1, 400:] = truth[4, 400:]
    flags = {0: {len(calls) - 1: np.array([200, 397])}}
    grid = dict(haplotypes=truth, positions=sites)
    counts = np.full(truth.shape, 3)
    panels = [(sites, calls)]
    baseline = identity.evaluate_identity_stage(panels, identity.prepare_identity_truth(grid, counts), flags)
    assert baseline[0]["flagged_wrong"] and baseline[0]["flagged_correct"]
    monkeypatch.setattr(identity, "_MISMATCH_CHUNK_BYTES", 512)
    tiled_truth = identity.prepare_identity_truth(grid, counts)
    assert identity.evaluate_identity_stage(panels, tiled_truth, flags) == baseline


@pytest.mark.parametrize("length", [0, 1, 5, 28, 2011])
def test_weighted_median_length_matches_longest_first(length, rng):
    values = rng.integers(0, 32, size=length)
    ordered = sorted(map(int, values), reverse=True)
    target = sum(ordered)
    expected = 0
    for value in ordered:
        target -= 2 * value
        if target <= 0:
            expected = value
            break
    assert metrics.n50(values) == expected
    assert metrics.n50([0, 0, 0]) == 0
