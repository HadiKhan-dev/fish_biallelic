"""CP01 (docs/methods/genetic_map.md): the copying process every stage shares. One rate, the closed-form cost of an
ancestry change, the typical gap between bins, and the stage parameters that read them."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from types import SimpleNamespace

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.shared import copying
from haplotype_reconstruction.science.shared.copying import (
    COPYING_RATE,
    PATH_DIVISOR,
    RESET_PROBABILITY_FLOOR,
    reset_probability,
    switch_cost,
    typical_bin_gap,
)

pytestmark = pytest.mark.method_unit("cp01")

# Costs are logs of products of a few float64 values of order 1e-6..1: 1e-9 relative (1e-10 absolute near zero) is
# far above rounding and far below a hundredth of a nat.
RTOL = 1e-9
ATOL = 1e-10


def test_cost_is_the_log_ratio_of_staying_to_changing_under_the_uniform_reset():
    for rho in (1e-6, 4.5e-4, 0.1, 0.9):
        for k in (2, 6, 30):
            stay = (1.0 - rho) + rho / k
            change = rho / k
            assert_allclose(switch_cost(rho, k), math.log(stay / change), rtol=RTOL, atol=ATOL)


def test_cost_bounds_one_founder_certain_reset_and_the_floor():
    assert switch_cost(0.3, 1) == 0.0  # by construction: nothing to change to
    for k in (2, 3, 6, 8, 30):
        assert switch_cost(1.0, k) == 0.0  # a certain uniform reset is free: exactly log1p(0) by construction
        for rho in (1e-15, 1e-6, 0.3, 0.999999, 1.0 - 1e-16):
            assert switch_cost(rho, k) >= 0.0  # never a reward for changing
    # A zero gap is priced at the floor, finite.
    assert_allclose(switch_cost(0.0, 8), switch_cost(RESET_PROBABILITY_FLOOR, 8), rtol=RTOL, atol=ATOL)
    assert math.isfinite(switch_cost(0.0, 8))


def test_cost_falls_with_the_gap_and_rises_with_the_founder_count():
    costs = [switch_cost(reset_probability(d), 8) for d in (1e-5, 1e-4, 1e-3, 1e-2)]
    assert all(a > b for a, b in zip(costs[:-1], costs[1:], strict=True))
    by_k = [switch_cost(4.5e-4, k) for k in (2, 4, 8, 30)]
    assert all(a < b for a, b in zip(by_k[:-1], by_k[1:], strict=True))


def test_a_factor_of_two_in_the_rate_moves_a_small_gap_cost_by_log_two():
    d = 2.25e-4
    one = switch_cost(reset_probability(d, 1.0), 8)
    two = switch_cost(reset_probability(d, 2.0), 8)
    # exact to first order in rho; the second-order term is of order rho = 4.5e-4
    assert_allclose(one - two, math.log(2.0), atol=1e-3)


def test_reset_probability_is_one_minus_exp_and_never_below_the_floor():
    assert_allclose(reset_probability(0.25, 2.0), 1.0 - math.exp(-0.5), rtol=RTOL, atol=ATOL)
    assert reset_probability(0.0) == RESET_PROBABILITY_FLOOR
    assert COPYING_RATE == 2.0 and PATH_DIVISOR == 4.0  # the declared values (stored constants)


def test_typical_bin_gap_is_the_median_distance_between_bin_centres():
    genetic_map = ChromosomeGeneticMap("contig", default_rate_cm_per_mb=5.0)
    positions = np.arange(200, dtype=np.int64) * 450  # 200 sites, 450 bp apart
    morgans = genetic_map.cumulative_morgans(positions)
    # centres of 10-site bins are 4,500 bp apart: 4,500 bp x 5e-8 Morgans per bp
    assert_allclose(typical_bin_gap([morgans], 10), 4500 * 5e-8, rtol=RTOL, atol=ATOL)
    # one bin: the unit's whole span
    assert_allclose(typical_bin_gap([morgans[:8]], 10), 7 * 450 * 5e-8, rtol=RTOL, atol=ATOL)
    assert typical_bin_gap([morgans[:1]], 10) == 0.0
    assert typical_bin_gap([], 10) == 0.0
    # an uneven unit: the median, not the mean, of the gaps between centres
    uneven = np.concatenate([np.arange(100) * 100, 10_000_000 + np.arange(100) * 100]).astype(np.int64)
    assert_allclose(typical_bin_gap([genetic_map.cumulative_morgans(uneven)], 10), 1000 * 5e-8, rtol=RTOL, atol=ATOL)


def test_bins_start_anew_in_every_block():
    genetic_map = ChromosomeGeneticMap("contig", default_rate_cm_per_mb=5.0)
    # Five blocks of 4 sites, 1 kb apart, under 10-site bins: one bin per block, centres 4 kb apart (a bin's centre
    # is its middle site), although ten consecutive sites of the unit span two and a half blocks.
    blocks = [genetic_map.cumulative_morgans(np.arange(b * 4, b * 4 + 4, dtype=np.int64) * 1000) for b in range(5)]
    assert_allclose(typical_bin_gap(blocks, 10), 4000 * 5e-8, rtol=RTOL, atol=ATOL)
    # Blocks of 25 sites: bins of 10, 10 and 5 sites; centres at sites 4, 14 and 22 of each block, so the gaps are
    # 10, 8 and (to the next block's first centre) 7 sites: the median is 8 sites.
    blocks = [genetic_map.cumulative_morgans(np.arange(b * 25, b * 25 + 25, dtype=np.int64) * 1000) for b in range(4)]
    assert_allclose(typical_bin_gap(blocks, 10), 8000 * 5e-8, rtol=RTOL, atol=ATOL)
    # direct Morgan coordinates
    assert_allclose(typical_bin_gap([np.arange(30) * 2e-5], 10), 2e-4, rtol=RTOL, atol=ATOL)


def test_dead_scalar_bin_helpers_are_absent():
    assert not hasattr(copying, "bin_gap_morgans")
    assert not hasattr(copying, "bin_switch_cost")
    assert "bin_gap_morgans" not in copying.__all__
    assert "bin_switch_cost" not in copying.__all__


def test_join_rate_plumbing_defaults_to_copying_rate_and_honours_override():
    from haplotype_reconstruction.science.assembly.join.beam import max_gap
    from haplotype_reconstruction.science.assembly.join.emissions import (
        base_switch_penalties,
        morgan_join_bins,
        switch_penalties,
    )

    genetic_map = ChromosomeGeneticMap("contig", default_rate_cm_per_mb=5.0)
    # 2 blocks of 200 sites at 500 bp spacing -> 0.005 M per block (5 cM/Mb), multiple bins per block
    blocks = tuple(
        SimpleNamespace(positions=np.arange(b * 200, (b + 1) * 200, dtype=np.int64) * 500, founders=6)
        for b in range(2)
    )
    assert max_gap(blocks, genetic_map, 0.045) == max_gap(blocks, genetic_map, 0.045, reset_rate=COPYING_RATE)
    # Increasing reset_rate raises expected resets per component and shrinks the hop horizon.
    assert max_gap(blocks, genetic_map, 0.045, reset_rate=4.0) < max_gap(blocks, genetic_map, 0.045, reset_rate=1.0)

    binning = morgan_join_bins(blocks, genetic_map, max_bin_morgans=0.0005)
    assert binning.total_bins >= 3
    default_base = base_switch_penalties(blocks, binning.bin_morgans, corrected=True)
    explicit_base = base_switch_penalties(blocks, binning.bin_morgans, corrected=True, reset_rate=COPYING_RATE)
    assert_allclose(default_base, explicit_base, rtol=RTOL, atol=ATOL)
    faster_base = base_switch_penalties(blocks, binning.bin_morgans, corrected=True, reset_rate=4.0)
    assert np.all(faster_base[1:] < default_base[1:])

    default_pen = switch_penalties(blocks, binning, corrected=True)
    explicit_pen = switch_penalties(blocks, binning, corrected=True, reset_rate=COPYING_RATE)
    assert_allclose(default_pen, explicit_pen, rtol=RTOL, atol=ATOL)
    faster_pen = switch_penalties(blocks, binning, corrected=True, reset_rate=4.0)
    assert np.all(faster_pen[1:] < default_pen[1:])


@pytest.mark.parametrize("bad_rate", [-1.0, 0.0, float("nan"), float("inf"), float("-inf"), True, False])
def test_join_rate_plumbing_rejects_invalid_reset_rate(bad_rate):
    from haplotype_reconstruction.science.assembly.join.beam import max_gap
    from haplotype_reconstruction.science.assembly.join.emissions import (
        base_switch_penalties,
        morgan_join_bins,
        switch_penalties,
    )

    genetic_map = ChromosomeGeneticMap("contig", default_rate_cm_per_mb=5.0)
    blocks = tuple(
        SimpleNamespace(positions=np.arange(b * 200, (b + 1) * 200, dtype=np.int64) * 500, founders=6)
        for b in range(2)
    )
    binning = morgan_join_bins(blocks, genetic_map, max_bin_morgans=0.0005)
    with pytest.raises(ValueError, match="reset_rate"):
        max_gap(blocks, genetic_map, 0.045, reset_rate=bad_rate)
    with pytest.raises(ValueError, match="reset_rate"):
        base_switch_penalties(blocks, binning.bin_morgans, corrected=True, reset_rate=bad_rate)
    with pytest.raises(ValueError, match="reset_rate"):
        switch_penalties(blocks, binning, corrected=True, reset_rate=bad_rate)


def test_every_stage_rate_reads_the_one_copying_rate():
    from haplotype_reconstruction.science.assembly.refinement.parameters import DEFAULT_RESET_RATE, RefinementParameters
    from haplotype_reconstruction.science.painting.parameters import PaintingParameters
    from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
    from haplotype_reconstruction.science.selection.parameters import PathModelParameters

    assert DEFAULT_RESET_RATE == COPYING_RATE and RefinementParameters().reset_rate == COPYING_RATE
    assert PathModelParameters().redraw_rate_per_morgan == COPYING_RATE
    painting = PaintingParameters()
    assert painting.initial_switch_rate == COPYING_RATE and painting.path_divisor == PATH_DIVISOR
    # source ancestry changes only in a meiosis of a hybrid: redraw rate 4 max(1, r - 1)
    assert FamilyParameters().source_switch_rate == 4.0 * max(1.0, COPYING_RATE - 1.0)
    assert FamilyParameters().source_switch_rate == 4.0
