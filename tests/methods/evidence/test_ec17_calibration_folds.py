"""EC17: calibration histograms and physical folds. Cells of depth 1..maximum_fit_depth are counted per sample as
(depth, ALT) histograms; folds are fixed physical windows (folds 0/1 train, 2/3 held out), independent of tiling."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.evidence.read_model.calibrate import (
    _fold_assignment,
    block_scores,
    calibrate,
    histograms,
)
from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model, log_predictive
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from tests.methods.evidence import _builders as eb

pytestmark = pytest.mark.method_unit("ec17")


def _data(rng, n=5, length=800):
    positions = np.sort(rng.choice(np.arange(1, 400_000), size=length, replace=False)).astype(np.int64)
    depth = rng.poisson(5, size=(n, length))
    depth[0, :50] = 70  # beyond the fit depth
    alt = rng.binomial(depth, 0.3)
    return positions, np.ascontiguousarray(np.stack((depth - alt, alt), axis=2), dtype=np.int32)


def _reference(counts, positions, config):
    width = config.maximum_fit_depth + 1
    # A09-09: folds are palindromic H|T|T|H physical cycles over [p_lo, p_hi].
    training, _ = _fold_assignment(positions, config)
    depth = counts.sum(axis=2)
    alt = counts[:, :, 1]
    admitted = (depth > 0) & (depth <= config.maximum_fit_depth)
    table = np.zeros((2, len(counts), width, width))
    for s in range(len(counts)):
        for site in np.flatnonzero(admitted[s]):
            table[0 if training[site] else 1, s, depth[s, site], alt[s, site]] += 1
    seen = table.sum(axis=(0, 1)) > 0
    d, a = np.nonzero(seen)
    return table[0][:, d, a], table[1][:, d, a], d, a, tuple(map(int, table.sum(axis=(1, 2, 3)))), int((depth > config.maximum_fit_depth).sum())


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
    assert (train.sum(), held.sum()) == used
    shifted = positions.copy()
    shifted[5] += 3  # stays in the outer held quarter (A09-09 palindromic folds)
    assert_array_equal(histograms(counts, shifted, config)[0], train)
    moved = positions.copy()
    moved[100:200] += 2000  # interior training window -> interior held window (endpoints unchanged)
    train2, held2, _, _, _, _ = histograms(counts, moved, config)
    slab = counts[:, 100:200].sum(axis=2)
    moved_cells = int(((slab > 0) & (slab <= 48)).sum())
    assert train2.sum() == train.sum() - moved_cells and held2.sum() == held.sum() + moved_cells


def test_held_out_stretch_scores_sum_the_predictive_table(rng):
    config = ReadModelParameters(fold_window_bp=20_000, maximum_fit_depth=48)
    positions, counts = _data(rng)
    _, _, depth, alt, _, _ = histograms(counts, positions, config)
    model = fixed_model(0.03, counts.shape[0])
    scores, exposure = block_scores(counts, positions, config, depth, alt, [model])
    table = log_predictive(model, depth, alt)
    lookup = {(int(d), int(a)): c for c, (d, a) in enumerate(zip(depth, alt, strict=True))}
    training, stretch_ids = _fold_assignment(positions, config)
    held = ~training
    stretches = np.unique(stretch_ids[held])
    expected = np.zeros(len(stretches))
    cells = np.zeros(len(stretches), int)
    for site in np.flatnonzero(held):
        row = int(np.searchsorted(stretches, stretch_ids[site]))
        for s in range(counts.shape[0]):
            d, a = int(counts[s, site].sum()), int(counts[s, site, 1])
            if 0 < d <= 48:
                expected[row] += table[s, lookup[(d, a)]]
                cells[row] += 1
    # sums of a few hundred log-probabilities: rtol=1e-9 / atol=1e-10 above float ULP/FMA/SIMD drift, well below score scale
    assert_allclose(scores[:, 0], expected, rtol=1e-9, atol=1e-10)
    assert_array_equal(exposure, cells)


def test_short_contig_under_two_fold_windows_splits_symmetrically_and_calibrates():
    """A < 2 Mb contig at default fold_window_bp = 1 Mb splits into palindromic H | T | T | H quarters
    instead of falling back silently to fixed_error = 0.02, preserves chromosome-mirror and translation
    symmetry, and recovers the planted read error cleanly."""
    rng = np.random.default_rng(44017)
    n_samples, n_sites = 8, 1_200
    # Strictly inside [100_000, 1_600_000] (< 2 Mb): standard (pos // 1_000_000) % 4 is in {0, 1} only.
    _, counts, _ = eb.simulate_counts(rng, n_samples, n_sites, depth=12.0, error=0.008, balance=0.47)
    positions = np.linspace(100_000, 1_600_000, n_sites, dtype=np.int64)
    config = ReadModelParameters()  # default fold_window_bp = 1_000_000

    train_mask, stretch = _fold_assignment(positions, config)
    assert train_mask.any() and (~train_mask).any()
    assert set(np.unique(stretch[~train_mask]).tolist()) == {0, 1}
    # Equal-span outer held-out quarters [0, 1/4) and (3/4, 1], central training half [1/4, 3/4].
    assert abs(int(train_mask.sum()) - n_sites // 2) <= 2

    # Full calibration succeeds (does not fall back to 0.02) and recovers planted error ~0.008.
    model, decision = calibrate(counts, positions, config)
    assert model is not None and decision.applied and decision.fallback_reason is None
    assert decision.fold_observations[0] > 0 and decision.fold_observations[1] > 0
    err, het = model.error_and_heterozygote()
    assert_allclose(np.mean(err), 0.008, rtol=0.0, atol=0.002)
    assert_allclose(np.mean(het), 0.47, rtol=0.0, atol=0.02)
    # Two physically separated held-out stretches give a finite standard error in comparisons.
    assert decision.comparisons and all(step.blocks == 2 for step in decision.comparisons)

    # Shifting the whole < 2 Mb contig into folds 2/3 ([2.1 Mb, 3.6 Mb]) yields identical folds and fit.
    shifted = positions + 2_000_000
    train_sh, stretch_sh = _fold_assignment(shifted, config)
    assert_array_equal(train_sh, train_mask)
    assert_array_equal(stretch_sh, stretch)
    h_orig = histograms(counts, positions, config)
    h_sh = histograms(counts, shifted, config)
    assert_array_equal(h_sh[0], h_orig[0])
    assert_array_equal(h_sh[1], h_orig[1])

    # Exact chromosome-mirror symmetry: p' = P - p, counts' = counts[:, ::-1, :].
    mirror_p = 2_000_000 - positions[::-1]
    mirror_counts = np.ascontiguousarray(counts[:, ::-1, :])
    train_m, stretch_m = _fold_assignment(mirror_p, config)
    assert_array_equal(train_m, train_mask[::-1])
    # Stretch 0 and stretch 1 swap cleanly under mirroring.
    assert_array_equal(stretch_m[~train_m], 1 - stretch[~train_mask][::-1])
    h_m = histograms(mirror_counts, mirror_p, config)
    assert_array_equal(h_m[0], h_orig[0])
    assert_array_equal(h_m[1], h_orig[1])
    model_m, dec_m = calibrate(mirror_counts, mirror_p, config)
    assert model_m is not None and dec_m.applied and dec_m.selected == decision.selected
    assert dec_m.fold_observations == decision.fold_observations
    assert_allclose(model_m.error_logit, model.error_logit, rtol=1e-9, atol=1e-10)
    assert_allclose(model_m.balance_logit, model.balance_logit, rtol=1e-9, atol=1e-10)

    # Exact 0/1 REF/ALT swap invariance on the short contig.
    swapped_counts = np.ascontiguousarray(counts[..., ::-1])
    model_sw, dec_sw = calibrate(swapped_counts, positions, config, search_alleles_reversed=True)
    assert model_sw is not None and dec_sw.applied and dec_sw.selected == decision.selected
    assert dec_sw.fold_observations == decision.fold_observations
    assert_allclose(model_sw.error_logit, model.error_logit, rtol=1e-9, atol=1e-10)
    assert_allclose(model_sw.balance_logit, -model.balance_logit, rtol=1e-9, atol=1e-10)


def test_short_contig_interior_gap_uses_symmetric_rank_quarters():
    """When an interior physical gap leaves the central half empty on a short contig, symmetric rank
    quarters still yield non-empty train and two held-out stretches while keeping mirror symmetry."""
    config = ReadModelParameters(fold_window_bp=1_000_000)
    # 8 sites clustered near the two ends of a 1 Mb contig (empty [250 kb, 750 kb] middle).
    positions = np.array([10_000, 20_000, 30_000, 40_000, 960_000, 970_000, 980_000, 990_000], dtype=np.int64)
    train_mask, stretch = _fold_assignment(positions, config)
    assert_array_equal(train_mask, [False, False, True, True, True, True, False, False])
    assert_array_equal(stretch[~train_mask], [0, 0, 1, 1])

    mirror = 1_000_000 - positions[::-1]
    train_m, stretch_m = _fold_assignment(mirror, config)
    assert_array_equal(train_m, train_mask[::-1])
    assert_array_equal(stretch_m[~train_m], 1 - stretch[~train_mask][::-1])

    # A09-09: all contigs (including those straddling absolute 2 Mb coordinate boundaries) use mirror-symmetric
    # palindromic H|T|T|H cycles anchored to [p_lo, p_hi].
    straddle = np.array([1_500_000, 1_800_000, 2_100_000, 2_400_000], dtype=np.int64)
    train_s, stretch_s = _fold_assignment(straddle, config)
    assert_array_equal(train_s, [False, True, True, False])
    assert_array_equal(stretch_s, [0, -1, -1, 1])
    straddle_m = 4_000_000 - straddle[::-1]
    train_sm, stretch_sm = _fold_assignment(straddle_m, config)
    assert_array_equal(train_sm, train_s[::-1])
    assert_array_equal(stretch_sm[~train_sm], 1 - stretch_s[~train_s][::-1])
