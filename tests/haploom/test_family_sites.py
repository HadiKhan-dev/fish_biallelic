"""Family-site evidence, with the retained marker axis supplied by Assessment."""

from types import SimpleNamespace

import numpy as np
import pytest

from haploom.family_sites import select_sites


def _fit(bp, *, rate=5., intervals=None, outside=None, sharing=None, observed=None, q=None):
    """Only the fields consumed by the pure selection, on a retained axis."""
    bp = np.asarray(bp, dtype=np.int64)
    n = 4
    if outside is None:
        outside = np.diff(bp)
    if intervals is None:
        intervals = outside * (rate / 1e8)
    return SimpleNamespace(
        positions_bp=bp, kept=np.arange(len(bp)), samples=("a", "b", "c", "d"),
        intervals_morgans=intervals, fallback_bp=outside,
        observed_samples=np.full(len(bp), n) if observed is None else observed,
        frequencies=np.tile([.3, .6, .1], (len(bp), 1)) if q is None else q, sharing=sharing)


def _signal(value, *, unresolved=False):
    return SimpleNamespace(
        status=np.array(["unresolved" if unresolved else "resolved_within",
                         "unresolved", "none_detected", "unresolved"]),
        range_bp=np.full(4, value),
        reach_bp=np.array([value if unresolved else value * 2, 0, 0, 0]))


def _pick(assessment, rate=5.):
    return select_sites(assessment, fallback_cm_per_mb=rate)


def test_thresholds_recode_and_restore_a_filtered_axis():
    # Both orientations of a non-HWE law with exactly 5% minor copies.
    q = np.array([[.91, .08, .01], [.01, .08, .91], [.02, .02, .96],
                  [.2, .5, .3], [.2, .5, .3], [.3, .4, .3]])
    mask = np.arange(4)[:, None] < np.array([2, 3, 4, 1, 2, 0])
    a = _fit([2, 9, 10, 12, 30, 35], observed=mask.sum(0), q=q)
    a.kept = np.array([0, 2, 3, 5, 7, 8])
    a.positions_bp = np.array([2, 4, 9, 10, 11, 12, 22, 30, 35])
    base = _pick(a)
    np.testing.assert_array_equal(base.indices, [0, 1, 4])
    np.testing.assert_array_equal(base.positions_bp, [2, 9, 30])
    np.testing.assert_array_equal(base.fallback_bp, [7, 21])
    # Far below any meaningful frequency change and above last-bit drift.
    np.testing.assert_allclose(base.frequency, [.05, .95, .55], atol=1e-10, rtol=1e-9)
    swap = np.array([0, 3, 4])
    q[swap] = q[swap, ::-1]
    a.samples = ("renamed", "y", "q", "b")
    a.observed_samples = mask[[1, 3, 2, 0]].sum(0)
    changed = _pick(a)
    np.testing.assert_array_equal(base.indices, changed.indices)
    np.testing.assert_allclose(changed.frequency, [.95, .95, .45], atol=1e-10, rtol=1e-9)
    assert base.report == changed.report
    assert base.report["eligible"] == 3 and base.report["observed"] == 4


@pytest.mark.parametrize("bp", [[], [1], [1, 3, 9]])
def test_absent_and_zero_reach_do_not_conflate_absence_with_resolution(bp):
    a = _fit(bp)
    first = _pick(a)
    assert first.report["sharing_status"] == {"unavailable": 4}
    a.sharing = _signal(0, unresolved=True)
    ordinary = _pick(a)
    np.testing.assert_array_equal(ordinary.indices, np.arange(len(bp)))
    assert ordinary.report["spacing_bp"] == 0
    assert ordinary.report["sharing_status"]["unresolved"] == 3
    a.observed_samples.fill(0)
    empty = _pick(a)
    assert empty.report["selected"] == 0 and empty.report["minimum_gap_bp"] is None
    assert empty.positions_bp.size == empty.intervals_morgans.size == empty.fallback_bp.size == 0


def test_long_library_keeps_the_short_libraries_on_their_own_axis():
    from haploom.family_sites import space_libraries

    a = _fit([1, 151, 301], sharing=_signal(150))
    a.sharing.range_bp[1:] = 0
    panel = _pick(a)
    np.testing.assert_array_equal(panel.indices, [0, 1, 2])
    assert panel.report["range_bp"] == 150 and panel.report["spacing_bp"] == 0
    raw = np.tile([-4., 0., -4.], (4, 3, 1))
    space_libraries(raw, panel, a.sharing)
    # Unchanged input cells or exactly neutral log likelihoods.
    np.testing.assert_array_equal(raw[1:], np.tile([-4., 0., -4.], (3, 3, 1)))
    np.testing.assert_array_equal(raw[0, :, 0], [-4., 0., -4.])


def test_pair_evidence_is_available_when_most_samples_have_no_read():
    a = _fit([1, 21001, 42001], observed=np.array([127, 1, 2]))
    a.samples = tuple(map(str, range(320)))
    np.testing.assert_array_equal(_pick(a).indices, [0, 2])


def test_inclusive_lag_exact_boundary_and_unresolved_horizon():
    bp = np.array([1, 151, 301])
    a = _fit(bp, sharing=_signal(149))
    # The QC extension reaches 298, the fitted lag ends at 149 inclusive.
    separated = _pick(a)
    np.testing.assert_array_equal(separated.positions_bp, bp)
    assert separated.report["reach_bp"] == 298
    assert separated.report["spacing_bp"] == separated.report["minimum_gap_bp"] == 150
    a.sharing = _signal(150)
    np.testing.assert_array_equal(_pick(a).positions_bp, [1, 301])
    a.sharing = _signal(300, unresolved=True)
    np.testing.assert_array_equal(_pick(a).positions_bp, [151])
    # The only two sites are exchanged under reflection and conflict.
    assert not _pick(_fit([1, 301], sharing=_signal(300, unresolved=True))).indices.size


def test_read_clusters_are_spaced_before_map_thinning():
    starts = 1 + np.arange(60) * 20_000
    paired = np.column_stack([starts, starts + 100]).ravel()
    spaced = _pick(_fit(paired, sharing=_signal(499)))
    assert spaced.report["spaced"] == len(starts)
    np.testing.assert_array_equal(spaced.indices // 2, np.arange(len(starts)))
    # Physical packing retains full representatives on incommensurate grids.
    lattice = _pick(_fit(1 + np.arange(0, 1001, 7), sharing=_signal(99)))
    assert len(lattice.indices) == 10
    assert np.all(np.diff(lattice.positions_bp) >= 100)
    irregular = _pick(_fit([1, 151, 201, 300, 451], sharing=_signal(149)))
    np.testing.assert_array_equal(irregular.indices, [0, 2, 4])


@pytest.mark.parametrize("rate, expected", [(0., 1_000), (.5, 1_000), (5., 1_000), (10., 2_000)])
def test_uncovered_floor_and_genetic_density(rate, expected):
    bp = 40_001 + np.arange(5001) * 2_000
    result = _pick(_fit(bp, rate=rate), rate)
    assert len(result.indices) == expected
    np.testing.assert_array_equal(result.fallback_bp, np.diff(result.positions_bp))
    # Tiny relative to a 2 kb interval at the smallest positive rate above.
    np.testing.assert_allclose(result.intervals_morgans, np.diff(result.positions_bp)*rate/1e8,
                               atol=1e-10, rtol=1e-9)


def test_partial_map_combines_uncovered_bp_with_mapped_distance():
    bp = 1 + np.arange(6001) * 5000
    # The last knot splits one retained gap. First 2 Mb = 1 cM, then the
    # uncovered floor contributes 2800 target observations to rounding.
    end = 2_000_501
    inside = np.minimum(bp - 1, end - 1)
    outside = np.diff(bp) - np.diff(inside)
    distance = np.diff(inside)*.01/(end-1) + outside*.5/1e8
    a = _fit(bp, intervals=distance, outside=outside)
    chosen = _pick(a, .5)
    assert len(chosen.indices) == 2_820
    expected = np.diff(np.maximum(chosen.positions_bp-end, 0))
    np.testing.assert_array_equal(chosen.fallback_bp, expected)
    mapped = np.diff(np.minimum(chosen.positions_bp, end))
    # Mixed gaps remain exact sums in Morgans to sub-bp resolution.
    np.testing.assert_allclose(chosen.intervals_morgans, mapped*.01/(end-1)+expected*.5/1e8,
                               atol=1e-10, rtol=1e-9)


def test_plateau_support_and_zero_rate_tails_keep_distinct_semantics():
    bp = 1 + np.arange(3_001)*5_000
    lo, hi = 5_000_001, 10_000_001
    outside = np.diff(bp-np.clip(bp, lo, hi))
    flat = np.zeros(len(outside))
    picked = _pick(_fit(bp, outside=outside, intervals=flat), 0.)
    in_map = (picked.positions_bp >= lo) & (picked.positions_bp <= hi)
    assert 1 <= in_map.sum() <= 16
    assert (picked.positions_bp < lo).sum() > 450 and (picked.positions_bp > hi).sum() > 450
    assert np.count_nonzero(picked.intervals_morgans) == 0
    inside = np.zeros(len(outside), np.int64)
    all_flat = _pick(_fit(bp, outside=inside, intervals=flat))
    assert all_flat.indices.size == 16
    for total in (1e-16, 1e-6):
        near = _pick(_fit(bp, outside=inside, intervals=flat + total/len(flat)))
        np.testing.assert_array_equal(all_flat.indices, near.indices)
        assert np.all(near.intervals_morgans > 0)


def test_axis_reflection_and_cap_with_irregular_spacing():
    rng = np.random.default_rng(25677)
    bp = np.cumsum(rng.integers(1, 7_000, 60_000))
    fallback = np.diff(bp-np.clip(bp, bp[80], bp[-600]))
    gaps = np.diff(bp) * 5e-8
    gaps[900:1500] = 0.
    seen = rng.integers(1, 5, len(bp))
    for lag in (0, 255, 6_000, 27_000):
        base = _fit(bp, intervals=gaps, outside=fallback, observed=seen, sharing=_signal(lag))
        mirror = _fit(bp[-1]+1-bp[::-1], intervals=gaps[::-1], outside=fallback[::-1],
                       observed=seen[::-1], sharing=_signal(lag))
        picked, rev = _pick(base), _pick(mirror)
        assert 500 < len(picked.indices) <= 10_000
        assert np.all(np.diff(picked.positions_bp) > lag)
        np.testing.assert_array_equal(picked.indices, len(bp)-1-rev.indices[::-1])
        np.testing.assert_array_equal(picked.fallback_bp, rev.fallback_bp[::-1])
        # Reversing a summation order should change no genetic distances.
        np.testing.assert_allclose(picked.intervals_morgans, rev.intervals_morgans[::-1],
                                   rtol=1e-9, atol=1e-10)
    dense = _pick(_fit(1 + np.arange(25_000)*8_000))
    assert len(dense.indices) == 10_000
    np.testing.assert_array_equal(dense.indices, 24_999 - dense.indices[::-1])


def test_endpoint_and_interior_masks_have_local_effects():
    bp = 1 + np.arange(50_001)*200
    fit = _fit(bp, sharing=_signal(999))
    base = _pick(fit)
    fit.observed_samples[[0, 400]] = 0
    masked = _pick(fit)
    # A changed site in the first 80 kb affects the local 160 kb cell
    # and the nearest 16-spacing sector. The full retained grid is fixed.
    diff = np.setxor1d(base.positions_bp, masked.positions_bp)
    assert len(diff) and diff.max() <= 260_000


def test_selected_sites_gather_from_filtered_checkpoint_matches_whole_tile(tmp_path):
    from haploom.quality import analyze, switches
    from haploom.records import observation_reader, observation_writer
    from haploom.resources import NodeBudget, _workload
    from haploom.variants import VariantBlock

    # Three stored chunks. Remove one monomorphic marker near the start
    # so that retained and original indices generally disagree.
    n, length = 12, 1050
    bp = np.arange(length, dtype=np.int64) * 100 + 1
    ad = np.empty((n, length, 2), np.int32)
    ad[:4], ad[4:8], ad[8:] = (6, 0), (0, 6), (3, 3)
    ad[:, 1::3] = ad[:, 1::3, ::-1].copy()
    # Distinct measurements of the same genotypes. Literal repetitions
    # of three profiles would now supply only three units for site QC.
    rng = np.random.default_rng(9373)
    depth = np.maximum(1, rng.poisson(6., ad.shape[:2]))
    ad[..., 1] = rng.binomial(depth, ad[..., 1]/6.)
    ad[..., 0] = depth-ad[..., 1]
    ad[:, 7] = (6, 0)
    ad[0], ad[1] = (1, -1), (0, 0)
    samples = tuple(str(i) for i in range(n))
    block = VariantBlock("x", samples, bp, "A"*length, "T"*length, ad, None,
                         np.diff(bp)*5e-8, np.diff(bp))
    source = tmp_path / "observations"
    with observation_writer(source, "test") as writer:
        writer.append(block)
        writer.finish()
    grant = NodeBudget(1, 512 << 20, resident_bytes=256 << 20)
    settings = switches(dict(site_filter="on", sample_filter="off", read_calibration=False))
    with observation_reader(source, "test") as reader:
        with _workload(grant, 1, grant.capacity, 30) as client:
            fitted = analyze(reader, client, settings, None)
        assert 7 not in fitted.kept
        chosen = _pick(fitted)
        assert 1 < len(chosen.indices) < len(fitted.kept)
        subset = fitted.gather(reader, chosen.indices)
        full = fitted.tile(reader, 0, len(fitted.kept))
        again = fitted.gather(reader, chosen.indices[[-1, 0, -1]])
        assert fitted.gather(reader, []).observed.shape == (n, 0)
        with pytest.raises(IndexError, match="retained"):
            fitted.gather(reader, [len(fitted.kept)])
        with pytest.raises(IndexError, match="retained"):
            fitted.gather(reader, [-1])

    # The reader has closed. Check directly against the pre-QC AD and
    # against the ordinary contiguous route on the same fitted markers.
    original = fitted.kept[chosen.indices]
    np.testing.assert_array_equal(subset.original, original)
    np.testing.assert_array_equal(bp[original], chosen.positions_bp)
    np.testing.assert_array_equal(subset.ad, ad[:, original])
    np.testing.assert_array_equal(again.ad, subset.ad[:, [-1, 0, -1]])
    np.testing.assert_array_equal(subset.observed, full.observed[:, chosen.indices])
    np.testing.assert_array_equal(subset.observed.sum(0), fitted.observed_samples[chosen.indices])
    assert not subset.observed[:2].any() and subset.observed[2:].all()
    # Allow different summation order in the fitted dosage backgrounds.
    for name in ("log_likelihoods", "founder", "background"):
        np.testing.assert_allclose(getattr(subset, name), getattr(full, name)[:, chosen.indices],
                                   rtol=1e-8, atol=1e-9)
