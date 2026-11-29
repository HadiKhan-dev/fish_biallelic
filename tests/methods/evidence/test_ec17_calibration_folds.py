"""EC17: calibration histograms and physical folds. Cells of depth 1..maximum_fit_depth are counted per sample as
(depth, ALT) histograms; folds are fixed physical windows (folds 0/1 train, 2/3 held out), independent of tiling."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.evidence.read_model.calibrate import block_scores, histograms
from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model, log_predictive
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters

pytestmark = pytest.mark.method_unit("ec17")


def _data(rng, n=5, length=800):
    positions = np.sort(rng.choice(np.arange(1, 400_000), size=length, replace=False)).astype(np.int64)
    depth = rng.poisson(5, size=(n, length))
    depth[0, :50] = 70  # beyond the fit depth
    alt = rng.binomial(depth, 0.3)
    return positions, np.ascontiguousarray(np.stack((depth - alt, alt), axis=2), dtype=np.int32)


def _reference(counts, positions, config):
    width = config.maximum_fit_depth + 1
    training = (positions // config.fold_window_bp) % 4 < 2
    depth = counts.sum(axis=2)
    alt = counts[:, :, 1]
    admitted = (depth > 0) & (depth <= config.maximum_fit_depth)
    table = np.zeros((2, len(counts), width, width))
    for s in range(len(counts)):
        for site in np.flatnonzero(admitted[s]):
            table[0 if training[site] else 1, s, depth[s, site], alt[s, site]] += 1
    seen = table.sum(axis=(0, 1)) > 0
    d, a = np.nonzero(seen)
    return table[0][:, d, a], table[1][:, d, a], d, a, int(admitted.sum()), int((depth > config.maximum_fit_depth).sum())


@pytest.mark.parametrize("window", [10_000, 37_000])
def test_histograms_match_a_direct_count(rng, window):
    config = ReadModelParameters(fold_window_bp=window, maximum_fit_depth=48)
    positions, counts = _data(rng)
    got = histograms(counts, positions, config)
    expected = _reference(counts, positions, config)
    order = np.lexsort((got[3], got[2]))
    ref_order = np.lexsort((expected[3], expected[2]))
    assert_array_equal(got[2][order], expected[2][ref_order])
    assert_array_equal(got[3][order], expected[3][ref_order])
    # counts are integer-valued float64 sums: exact
    assert_array_equal(got[0][:, order], expected[0][:, ref_order])
    assert_array_equal(got[1][:, order], expected[1][:, ref_order])
    assert got[4:] == expected[4:]
    assert np.all((got[2] >= 1) & (got[2] <= 48) & (got[3] <= got[2]))


def test_folds_are_physical_and_complete_cells_are_conserved(rng):
    """Every admitted cell lands in exactly one fold; moving a site within its window leaves the histograms
    unchanged, moving it into the next fold window moves its cells."""
    config = ReadModelParameters(fold_window_bp=1000, maximum_fit_depth=48)
    positions = np.arange(1, 8001, 10, dtype=np.int64)  # 800 sites over eight windows
    counts = np.ascontiguousarray(rng.integers(0, 6, size=(3, len(positions), 2)), dtype=np.int32)
    train, held, _, _, used, _ = histograms(counts, positions, config)
    assert train.sum() + held.sum() == used
    shifted = positions.copy()
    shifted[5] += 3  # stays in window 0
    assert_array_equal(histograms(counts, shifted, config)[0], train)
    moved = positions.copy()
    moved[:100] += 2000  # window 0 (training) -> window 2 (held out); fold membership is per site
    train2, held2, _, _, _, _ = histograms(counts, moved, config)
    first = counts[:, :100].sum(axis=2)
    moved_cells = int(((first > 0) & (first <= 48)).sum())
    assert train2.sum() == train.sum() - moved_cells and held2.sum() == held.sum() + moved_cells


def test_held_out_stretch_scores_sum_the_predictive_table(rng):
    config = ReadModelParameters(fold_window_bp=20_000, maximum_fit_depth=48)
    positions, counts = _data(rng)
    _, _, depth, alt, _, _ = histograms(counts, positions, config)
    model = fixed_model(0.03, counts.shape[0])
    scores, exposure = block_scores(counts, positions, config, depth, alt, [model])
    table = log_predictive(model, depth, alt)
    lookup = {(int(d), int(a)): c for c, (d, a) in enumerate(zip(depth, alt, strict=True))}
    held = (positions // 20_000) % 4 >= 2
    stretches = np.unique(positions[held] // 80_000)
    expected = np.zeros(len(stretches))
    cells = np.zeros(len(stretches), int)
    for site in np.flatnonzero(held):
        row = int(np.searchsorted(stretches, positions[site] // 80_000))
        for s in range(counts.shape[0]):
            d, a = int(counts[s, site].sum()), int(counts[s, site, 1])
            if 0 < d <= 48:
                expected[row] += table[s, lookup[(d, a)]]
                cells[row] += 1
    # sums of a few hundred log-probabilities: 1e-10 relative is far above reordering error
    assert_allclose(scores[:, 0], expected, rtol=1e-10)
    assert_array_equal(exposure, cells)
