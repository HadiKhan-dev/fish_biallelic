"""Precision at input conversion and across neutral marker insertion."""

from math import expm1, log

import numpy as np
import pytest

from haploom.genetic_map import load_map
from haploom.transmission import transmission


def test_advisory_rate_sign_checked_before_float_conversion(tmp_path):
    file = tmp_path / "shapeit.map"

    def read(rate):
        file.write_text(f"position Rate(cM/Mb) Map(cM)\n1 {rate} 0\n2 0 1\n")
        return load_map({"x": file}, fallback_cm_per_mb=0)

    for invalid in ("-1e-400", "1__2", "nan", "inf"):
        with pytest.raises(ValueError):
            read(invalid)
    for valid in ("-0", "1e-400"):
        # Cumulative cM alone determines distances. Tolerance is well below 1 cM.
        np.testing.assert_allclose(read(valid).project("x", [1, 2]).intervals_morgans, [.01],
                                   rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(("width", "cm", "expected"), [
    (10**8, "3e-314", 3e-316), (2**53, "1e-305", 1e-307),
])
@pytest.mark.parametrize("padding", [0, 64])
def test_positive_increment_survives_a_subnormal_per_bp_rate(tmp_path, width, cm, expected, padding):
    path = tmp_path / "rise.map"
    extra = "".join(f"m p{j} {cm} {11 + width + j}\n" for j in range(padding))
    path.write_text(f"m a 0 10\nm b {cm} {10 + width}\n" + extra)
    with np.errstate(all="raise"):
        curve = load_map(path, fallback_cm_per_mb=0)
    for sites in ([9, 10 + width], [9, 10, 10 + width]):
        gaps = curve.project("m", sites).intervals_morgans
        # The expected mass is one parsed increment. A zero-rate bp
        # contributes nothing even if adding a marker splits it off.
        np.testing.assert_allclose(gaps.sum() / expected, 1, rtol=1e-9, atol=1e-10)
        evidence = [(1, 0)] + [(1, 1)] * (len(sites) - 2) + [(0, 1)]
        result = transmission([([0] * len(sites), [1] * len(sites))], gaps, [evidence], [1])
        # At these tiny distances the odd mass is d to the precision of
        # binary64. Compare log mass to much better than 1e-5 nat.
        np.testing.assert_allclose(result.panel_log_likelihood, [log(expected) - log(2)],
                                   rtol=1e-9, atol=1e-10)


def test_subnormal_fallback_uses_the_supplied_rate_over_the_entire_gap(tmp_path):
    path = tmp_path / "covered.map"
    path.write_text("m a 0 1\nm b 1 2\n")
    curve = load_map(path, fallback_cm_per_mb=3e-316)
    for name in ("m", "absent"):
        result = curve.project(name, [2, 2 + 10**8])
        np.testing.assert_array_equal(result.fallback_bp, [10**8])
        # Scale by the exactly supplied rate before applying roundoff tolerance.
        np.testing.assert_allclose(result.intervals_morgans / 3e-316, 1, rtol=1e-9, atol=1e-10)


def test_finite_whole_rise_and_unrepresentable_sum(tmp_path):
    path = tmp_path / "huge.map"
    path.write_text("m a 0 2\nm b 1.7976931348623157e310 5\nm c 3e310 6\n")
    curve = load_map(path, fallback_cm_per_mb=0)
    # A finite full rise should survive to binary64 precision.
    for sites in ([1, 5], [1, 2, 5]):
        value = curve.project("m", sites).intervals_morgans[-1]
        np.testing.assert_allclose(value / np.finfo(float).max, 1, rtol=1e-9, atol=1e-10)
    with pytest.raises(ValueError):
        curve.project("m", [1, 6])


def test_skewed_map_grid_and_neutral_chain(tmp_path):
    path = tmp_path / "dense.map"
    # Exactly 0.01 M per 3 bp. Most of the 4,096 knots fall in the first gap.
    rank = np.arange(4096)
    np.savetxt(path, np.column_stack((rank, 5 + 3 * rank)), fmt="m k %d %d")
    curve = load_map(path, fallback_cm_per_mb=0)
    bp = np.r_[1, np.arange(12001, 12301, 2)]
    bp.flags.writeable = False
    width = np.diff(np.clip(bp, 5, 5 + 3 * rank[-1]))
    expected = width / 300
    result = curve.project("m", bp)
    np.testing.assert_array_equal(result.fallback_bp, np.diff(bp) - width)
    np.testing.assert_array_equal(result.intervals_morgans > 0, width > 0)
    # Allow ordinary summation drift. A single bp here is over 0.003 M.
    np.testing.assert_allclose(result.intervals_morgans, expected, rtol=1e-9, atol=1e-10)
    # The last 150 markers span less than one Morgan. The odd-count
    # probability is sensitive to a dropped interval after the long gap.
    gaps = result.intervals_morgans[1:]
    n = len(gaps) + 1
    neutral = transmission([([0] * n, [1] * n)], gaps, [[(1, 1)] * n], [1])
    np.testing.assert_allclose(neutral.change_probability, -expm1(-2 * expected[1:].sum()) / 2,
                               rtol=1e-9, atol=1e-10)


def test_team_handles_strided_uint64_at_signed_limit_and_restores_mask(tmp_path):
    from numba import get_num_threads

    shift = 2**63 - 100000
    path = tmp_path / "region.map"
    path.write_text(f"m a 0 {shift + 6}\nm b 1 {shift + 49158}\n")
    curve = load_map(path, fallback_cm_per_mb=0)
    bp = np.arange(shift, shift + 50000, dtype=np.uint64)[::3]
    bp.flags.writeable = False
    width = np.diff(np.clip(bp, shift + 6, shift + 49158))
    before = get_num_threads()
    first = curve.project("m", bp)
    for threads in {1, min(before, 2)}:
        result = curve.project("m", bp, threads=threads)
        assert get_num_threads() == before
        assert not np.shares_memory(first.intervals_morgans, result.intervals_morgans)
        assert not np.shares_memory(first.fallback_bp, result.fallback_bp)
        np.testing.assert_array_equal(result.fallback_bp, np.diff(bp) - width)
        np.testing.assert_array_equal(result.intervals_morgans > 0, width > 0)
        # Express the rise in physical bp for a scale well above rounding drift.
        np.testing.assert_allclose(result.intervals_morgans * 4915200, width, rtol=1e-9, atol=1e-10)
        bad = bp.copy()
        bad[len(bp) // 2] = bad[len(bp) // 2 - 1]
        with pytest.raises(ValueError):
            curve.project("m", bad, threads=threads)
        assert get_num_threads() == before
    for invalid in (0, 1.5):
        with pytest.raises(ValueError, match="threads"):
            curve.project("m", bp, threads=invalid)
