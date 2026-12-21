"""EC05: the empirical-null clean core. Histogram mode with the declared (reversible) tie convention, left/right
Gaussian-equivalent widths from interpolated half-maximum crossings, density normalised by every observation
(including those outside the histogram range), and the local-posterior window around the mode."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.evidence.quality.site_quality import _bounds, _core_posterior, _peak_core

pytestmark = pytest.mark.method_unit("ec05")

HALF_MAXIMUM = math.sqrt(2 * math.log(2))  # half-width at half maximum of a unit Gaussian


def test_half_maximum_widths_are_interpolated_between_bins():
    """Integer histogram 1, 3, 10, 3, 1 at 10..14 (unsmoothed): half maximum 5 is crossed 5/7 of a bin from the mode."""
    x = np.repeat([10.0, 11.0, 12.0, 13.0, 14.0], [1, 3, 10, 3, 1])
    core = _peak_core(x, 1, integer=True)
    assert core["mode"] == 12.0 and core["bins"] == 5 and core["width"] == 1.0  # integer bins, exact
    assert_allclose([core["sd_left"], core["sd_right"]], [(5 / 7) / HALF_MAXIMUM] * 2, rtol=1e-9)
    assert_allclose(core["peak_density"], 10 / (18 * 1.0), rtol=1e-9)
    expected_weight = core["peak_density"] * math.sqrt(2 * math.pi) * (5 / 7) / HALF_MAXIMUM
    assert_allclose(core["core_weight"], expected_weight, rtol=1e-9)
    assert not core["tied_mode"]


def test_density_normalisation_counts_observations_outside_the_histogram_range(rng):
    x = np.concatenate((rng.normal(0.0, 1.0, 4000), np.full(12, 40.0)))  # 0.3 %: beyond the 99.5 % range
    core = _peak_core(x, 5)
    assert core["counts"].sum() < len(x)  # the far values are outside the core histogram
    top = core["smooth"].max()
    assert core["n"] == len(x)
    assert_allclose(core["peak_density"], top / (len(x) * core["width"]), rtol=1e-9)


def test_gaussian_core_recovers_mode_and_widths(rng):
    x = rng.normal(3.0, 2.0, 200_000)
    core = _peak_core(x, 5)
    # smoothed-histogram estimates of a 200k-draw Gaussian: a few percent of sd
    assert abs(core["mode"] - 3.0) < 0.1
    assert_allclose([core["sd_left"], core["sd_right"]], [2.0, 2.0], rtol=0.05)
    assert_allclose(core["core_weight"], 1.0, rtol=0.05)


@pytest.mark.parametrize("reverse, mode", [(False, 10.0), (True, 12.0)])
def test_tied_mode_convention_is_reversible(reverse, mode):
    x = np.repeat([10.0, 11.0, 12.0], [50, 10, 50])
    core = _peak_core(x, 1, integer=True, reverse=reverse)
    assert core["tied_mode"]
    assert core["mode"] == mode  # lowest bin by default, highest under reversal (bin centres are integers)


def test_window_is_where_the_core_posterior_reaches_the_level(rng):
    x = np.concatenate((rng.normal(0.0, 1.0, 20_000), rng.normal(6.0, 1.0, 2_000)))
    core = _peak_core(x, 5)
    level = 0.5
    low, high = _bounds(core, level)
    centres = core["centres"]
    posterior = _core_posterior(core, centres, core["smooth"])
    inside = (centres > low) & (centres < high)
    assert np.all(posterior[inside] >= level)
    # the walk stopped at the first bin below the level on the artefact side and linearly interpolated the crossing (D03-20)
    beyond = np.flatnonzero(centres > high)
    assert len(beyond) and posterior[beyond[0]] < level
    idx = int(beyond[0])
    assert idx > 0 and posterior[idx - 1] >= level
    expected_high = centres[idx - 1] + (posterior[idx - 1] - level) / (posterior[idx - 1] - posterior[idx]) * (
        centres[idx] - centres[idx - 1]
    )
    assert_allclose(high, expected_high, rtol=1e-9, atol=1e-10)
    assert 1.5 < high < 5.0 and low < -1.5


def test_window_walk_continues_beyond_the_histogram_range(rng):
    """A tail lighter than the 0.5 % range lies wholly beyond the core histogram: the walk continues over the
    observed values beyond the edge and returns a finite bound below them (4.22 B4)."""
    x = np.concatenate((rng.normal(0.0, 1.0, 10_000), np.full(30, 12.0)))
    core = _peak_core(x, 5)
    assert x.max() > core["centres"][-1] + core["width"] / 2
    low, high = _bounds(core, 0.5)
    assert np.isfinite(high) and high < 12.0
    # nothing observed beyond the lower edge of the range... except the Gaussian tail; no value lies beyond -inf
    assert low < -2.0


def test_a_degenerate_core_has_no_window():
    core = _peak_core(np.full(500, 7.0), 1, integer=True)
    assert core["sd_left"] == 0.0 and core["sd_right"] == 0.0  # one occupied bin: exact
    assert _bounds(core, 0.5) == (-np.inf, np.inf)


@pytest.mark.parametrize("n", [1000, 1500, 2000, 4000, 12000])
def test_continuous_kernel_stays_on_histogram_grid(n):
    """Mixtures can need more smoothing taps than bins. Check direct zero-padded sums."""
    rng = np.random.default_rng(453)
    x = np.r_[rng.normal(0, .01, n // 2), rng.normal(5, .01, n // 2)]
    core = _peak_core(x, 5)
    size = len(core["centres"])
    kernel = core["kernel"]
    assert (len(kernel) > size) == (n < 12000)
    delta = np.subtract.outer(np.arange(size), np.arange(size)) + len(kernel) // 2
    expected = np.where((delta >= 0) & (delta < len(kernel)), kernel[delta.clip(0, len(kernel) - 1)], 0)
    # Equivalent sums and reflected bin coordinates differ only by ordinary roundoff.
    assert_allclose(core["smooth"], expected @ core["counts"], rtol=1e-9, atol=1e-9)
    assert_allclose(_peak_core(-x, 5)["smooth"][::-1], core["smooth"], rtol=1e-9, atol=1e-9)
    lo, hi = _bounds(core, 0.05)
    assert lo <= core["mode"] <= hi
