"""v4.53.0 Tier-3A continuity tests for science.painting (D08-04, D08-15)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.painting import LabelContinuity, RelabelMove
from haplotype_reconstruction.science.painting.label_continuity import blend_chain_model, refit_blend_weight
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.states import (
    build_bins,
    build_calibration_fold_blocks,
    build_reference_windows,
)
from tests.methods.painting import _builders as pb

RTOL = 1e-9
ATOL = 1e-10


@pytest.mark.method_unit("pr15")
def test_d08_04_refit_blend_weight_c1_continuity_across_acceptance_seam():
    """D08-04: refit_blend_weight transitions C^1 smoothly from 0 at minimum_gain to 1 at 2*minimum_gain."""
    min_gain = 2.0

    def _outcome(gain: float, accepted: bool = True) -> LabelContinuity:
        move = RelabelMove(
            atomic_span=1,
            position=1_000_000,
            rows=(0, 1),
            score_gain_switches=gain,
            painted_switch_change=-4,
            winners=(0, 1),
            losers=(),
            winners_forward=1,
            winners_reverse=1,
        )
        return LabelContinuity(
            accepted=accepted,
            reason="relabelled" if accepted else "no_move",
            link_points=1,
            movable_rows=2,
            switch_unit_nats=3.0,
            switches_before=8,
            switches_after=4,
            candidate_checks=1,
            moves=(move,) if accepted else (),
            row_maps=None,
        )

    assert refit_blend_weight(_outcome(0.0, accepted=False), min_gain) == 0.0
    assert refit_blend_weight(_outcome(min_gain, accepted=True), min_gain) == 0.0
    w_eps = refit_blend_weight(_outcome(min_gain + 1e-3, accepted=True), min_gain)
    assert 0.0 < w_eps < 1e-5  # quadratic vanishing right above threshold
    assert_allclose(refit_blend_weight(_outcome(1.5 * min_gain), min_gain), 0.5, rtol=RTOL, atol=ATOL)
    assert_allclose(refit_blend_weight(_outcome(2.0 * min_gain), min_gain), 1.0, rtol=RTOL, atol=ATOL)
    assert_allclose(refit_blend_weight(_outcome(5.0 * min_gain), min_gain), 1.0, rtol=RTOL, atol=ATOL)

    one = _outcome(min_gain + 0.02)
    two = replace(one, moves=(*one.moves, *_outcome(min_gain + 1e-5).moves))
    assert_allclose(refit_blend_weight(two, min_gain), refit_blend_weight(one, min_gain), rtol=RTOL, atol=ATOL)

    # blend_chain_model interpolates rate/share/error_rate continuously without jump at the seam.
    from haplotype_reconstruction.science.painting.fidelity import ChainModel, fidelity_table
    from haplotype_reconstruction.science.painting.transitions import (
        destination_law,
        edge_morgans,
        reset_probabilities,
        track_transition,
    )

    pos = 100_000 * np.arange(1, 31, dtype=np.int64)
    alleles = np.tile([[0, 1, 0], [1, 0, 1]], (1, 10)).astype(np.int8)
    panel = pb.make_panel(alleles, positions=pos, offsets=(0, 15))
    cfg = pb.config(
        max_bin_sites=5,
        reference_window_max_sites=10,
        reference_window_min_sites=1,
    )
    gmap = pb.genetic_map()
    bins = build_bins(pos, gmap, cfg)
    morgans = edge_morgans(bins.centers, gmap)
    edge_bp = np.diff(bins.centers)
    dest = destination_law(3, 0.01)

    def _model(rate: float, share: float, err: float) -> ChainModel:
        return ChainModel(
            rate=rate,
            share=share,
            error_rate=err,
            site_correlation=0.1,
            transition=track_transition(reset_probabilities(morgans, rate), dest),
            fidelity=fidelity_table(edge_bp, share, err),
            destination=dest,
            trajectory=(),
        )

    pre = _model(2.0, 0.05, 0.001)
    post = _model(8.0, 0.20, 0.004)
    b0 = blend_chain_model(pre, post, _outcome(min_gain + 1e-4), panel, cfg, gmap)
    b_mid = blend_chain_model(pre, post, _outcome(1.5 * min_gain), panel, cfg, gmap)
    b1 = blend_chain_model(pre, post, _outcome(2.5 * min_gain), panel, cfg, gmap)
    assert abs(b0.rate - pre.rate) < 1e-4
    assert_allclose(b_mid.rate, 4.0, rtol=RTOL, atol=ATOL)  # geometric midpoint of 2.0 and 8.0
    assert_allclose(b_mid.share, 0.10, rtol=RTOL, atol=ATOL)
    assert_allclose(b1.rate, post.rate, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("pr02")
def test_d08_15_center_anchored_windows_bins_and_folds_mirror_exact_without_ceil_cliff():
    """D08-15: growing component span past 0.20 cM / 200 kb / max_sites moves interior boundaries smoothly
    without global re-bucketing, and stays exact under chromosome reversal."""
    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)
    cfg = PaintingParameters(
        reference_window_morgans=0.002,
        reference_window_max_bp=200_000,
        reference_window_min_bp=25_000,
        reference_window_max_sites=64,
        reference_window_min_sites=5,
        max_bin_morgans=0.0005,
        max_bin_sites=16,
        min_bin_sites=2,
    )
    # Crossing 0.60 cM (600 kb = 3 * 0.20 cM) by +200 bp keeps interior window boundaries stable (no global jump).
    pos_lo = np.arange(0, 600_000, 2_000, dtype=np.int64)
    pos_hi = np.append(pos_lo, 600_200)
    w_lo = build_reference_windows(pos_lo, gmap, cfg)
    w_hi = build_reference_windows(pos_hi, gmap, cfg)
    # Interior window boundary bp positions shift by at most half the terminal extension (~100 bp, not 100 kb!).
    b_lo = [int(pos_lo[s]) for s, _ in w_lo[1:]]
    b_hi = [int(pos_hi[s]) for s, _ in w_hi[1 : len(w_lo)]]
    assert len(b_lo) >= 2
    assert max(abs(a - b) for a, b in zip(b_lo, b_hi, strict=True)) <= 2_000

    # Exact chromosome-mirror symmetry across reference windows, fine bins, and calibration folds.
    c_mir = int(pos_hi[0] + pos_hi[-1])
    pos_rev = np.ascontiguousarray(c_mir - pos_hi[::-1], dtype=np.int64)
    n = len(pos_hi)
    w_rev = build_reference_windows(pos_rev, gmap, cfg)
    assert [(n - e, n - s) for s, e in reversed(w_rev)] == w_hi
    bins_f = build_bins(pos_hi, gmap, cfg)
    bins_r = build_bins(pos_rev, gmap, cfg)
    assert list(zip(n - bins_r.stops[::-1], n - bins_r.starts[::-1], strict=True)) == list(
        zip(bins_f.starts, bins_f.stops, strict=True)
    )
    f_f = build_calibration_fold_blocks(pos_hi, gmap, folds=5)
    f_r = build_calibration_fold_blocks(pos_rev, gmap, folds=5)
    assert [(n - e, n - s) for s, e in reversed(f_r)] == f_f

@pytest.mark.method_unit("pr02")
def test_minimum_bin_sizes_at_dense_caps_and_fold_coverage():
    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)
    positions = np.arange(1026, dtype=np.int64)
    cfg = PaintingParameters()
    parts = build_reference_windows(positions, gmap, cfg)
    assert all(cfg.reference_window_min_sites <= b - a <= cfg.reference_window_max_sites for a, b in parts)
    bins = build_bins(positions[:66], gmap, cfg, reference_only=False)
    assert np.min(bins.stops - bins.starts) >= cfg.min_bin_sites
    for n, folds in ((6, 5), (13, 4), (3, 5)):
        parts = build_calibration_fold_blocks(positions[:n], gmap, cfg, folds=folds)
        assert min(n, folds) <= len(parts) <= min(n, folds) + 1
        assert parts == [(n - b, n - a) for a, b in reversed(parts)]
