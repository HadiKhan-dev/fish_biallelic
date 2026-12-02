"""DI04 A step: inclusive sample tie band, fixed category preference, meet summary, membership and the switching
Viterbi NLL (docs/methods/discovery.md#di04)."""

from dataclasses import replace

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.fixed_k.assign import assign, tie_mask
from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters

pytestmark = pytest.mark.method_unit("di04")

# Reassociated per-sample Viterbi sums over <= 40 sites: 1e-10 nats, far below the 2^-13-nat sample band.
COST = dict(rtol=1e-12, atol=1e-10)
CONFIDENT = np.array([1.0, 1e-6, 1e-6])  # a near-certain homozygous REF cell
HET = np.array([1e-6, 1.0, 1e-6])  # a near-certain heterozygous cell


def normalised(*cells):
    """One sample per argument: float64[N, L, 3] normalised likelihoods from per-site cells."""
    gl = np.array(cells, dtype=np.float64)
    return gl / gl.sum(axis=-1, keepdims=True)


def run(likelihoods, observed, rows, model=None, reverse=False, bin_reset=B.BIN_RESET):
    workspace = prepare_workspace(likelihoods, observed, model or FixedKModelParameters(), reverse=reverse, bin_reset=bin_reset)
    return assign(workspace, np.asarray(rows, dtype=np.int64), with_ties=True), workspace


def tied_states(mask_row, k):
    every = B.states(k)
    return {every[index] for index in np.flatnonzero(mask_row)}


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_assignment_matches_the_documented_band_rule(seed, k):
    rng = np.random.default_rng(100 * seed + k)
    sites = int(rng.integers(3, 30))
    likelihoods, observed = B.random_likelihoods(rng, 8, sites, missing=0.25)
    rows = rng.integers(0, 2, (k, sites)).astype(np.int64)
    (assignments, cost, slots, mask), workspace = run(likelihoods, observed, rows)
    expected = B.ref_assign(
        likelihoods, observed, rows, None, 10, 10.0, workspace.quanta.sample, workspace.unknown_entry(len(rows))
    )
    np.testing.assert_array_equal(assignments, expected[0])
    np.testing.assert_allclose(cost, expected[1], **COST)
    np.testing.assert_array_equal(slots, expected[2])
    np.testing.assert_array_equal(mask, expected[3])
    # The membership-only route uses the same band.
    np.testing.assert_array_equal(tie_mask(workspace, rows), mask)


def test_parallel_kernel_has_the_same_arithmetic(rng):
    likelihoods, observed = B.random_likelihoods(rng, 11, 26, missing=0.2)
    rows = rng.integers(0, 2, (4, 26)).astype(np.int64)
    serial, workspace = run(likelihoods, observed, rows)
    workspace.threads = 2  # selects the prange kernel; it runs on the process's single Numba thread here
    parallel = assign(workspace, rows, with_ties=True)
    for left, right in zip(serial, parallel, strict=True):
        np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-10)


def test_rows_differing_only_where_the_sample_is_unobserved_tie_exactly():
    """{(0, 0), (0, 1), (1, 1)} cost the same: the pair category wins and the meet leaves both copies unknown."""
    likelihoods = normalised([CONFIDENT, CONFIDENT, [1 / 3] * 3])
    observed = np.array([[True, True, False]])
    rows = [[0, 0, 0], [0, 0, 1]]
    (assignments, _, slots, mask), _ = run(likelihoods, observed, rows)
    assert tied_states(mask[0], 2) == {(0, 0), (0, 1), (1, 1)}
    assert tuple(assignments[0]) == (2, 2) and slots[0] == 0


def test_two_explanations_sharing_one_founder_give_that_founder_and_an_unknown_copy():
    likelihoods = normalised([HET, HET, HET, [1 / 3] * 3])
    observed = np.array([[True, True, True, False]])
    rows = [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]  # r0 + r1 and r0 + r2 differ only at the unobserved site
    (assignments, _, slots, mask), _ = run(likelihoods, observed, rows)
    assert tied_states(mask[0], 3) == {(0, 1), (0, 2)}
    assert tuple(assignments[0]) == (0, 3) and slots[0] == 0


def test_disjoint_explanations_leave_both_copies_unknown():
    likelihoods = normalised([HET, HET, HET, HET])
    observed = np.ones((1, 4), dtype=bool)
    rows = [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]]  # r0 + r1 = r2 + r3 = all heterozygous
    (assignments, _, slots, mask), _ = run(likelihoods, observed, rows)
    assert tied_states(mask[0], 4) == {(0, 1), (2, 3)}
    assert tuple(assignments[0]) == (4, 4) and slots[0] == 0


@pytest.mark.parametrize("epsilon,tied", [(3e-5, True), (1e-3, False)])
def test_states_inside_the_sample_band_are_tied(epsilon, tied):
    """(0, 0) and (0, 1) differ by log(1 + epsilon) nats: a quarter of the 2^-13 band (tied) or eight times it."""
    likelihoods = normalised([CONFIDENT, [1.0, 1.0 + epsilon, 1e-6]])
    observed = np.ones((1, 2), dtype=bool)
    (assignments, _, slots, mask), workspace = run(likelihoods, observed, [[0, 0], [0, 1]])
    assert workspace.quanta.sample == 2.0**-13
    assert slots[0] == 0
    if tied:
        assert tied_states(mask[0], 2) == {(0, 0), (0, 1)} and tuple(assignments[0]) == (0, 2)
    else:
        assert tied_states(mask[0], 2) == {(0, 1)} and tuple(assignments[0]) == (0, 1)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("delta,category", [(3e-5, 0), (1e-3, 1)])
def test_fewer_unknown_copies_win_inside_the_band_under_either_convention(delta, category, reverse):
    """K = 1, one site: (0, U) costs delta nats less than (0, 0). Inside the band the row pair still wins; the
    preference is a model rule, so reversed conventions keep it. (0, U) costs -log((GL0 + GL1) / 2) plus the unknown
    copy's entry cost, so GL1 / GL0 = 2 exp(entry + delta) - 1 puts it delta below (0, 0)."""
    entry = B.unknown_entry(FixedKModelParameters(), 1)
    likelihoods = normalised([[1.0, 2.0 * np.exp(entry + delta) - 1.0, 1e-9]])
    (assignments, _, slots, _), _ = run(likelihoods, np.ones((1, 1), dtype=bool), [[0]], reverse=reverse)
    assert slots[0] == category
    assert tuple(assignments[0]) == ((0, 0) if category == 0 else (0, 1))


def test_membership_follows_founders_under_row_relabelling(rng):
    likelihoods, observed = B.random_likelihoods(rng, 10, 6, missing=0.4)
    rows = rng.integers(0, 2, (4, 6)).astype(np.int64)
    rows[3] = rows[2]
    rows[3, 0] = 1 - rows[3, 0]  # near-duplicate rows make exact ties likely
    (assignments, _, slots, mask), _ = run(likelihoods, observed, rows)
    permutation = np.array([2, 0, 3, 1])
    (moved, _, moved_slots, moved_mask), _ = run(likelihoods, observed, rows[permutation])
    new_index = np.append(np.argsort(permutation), 4)  # old founder -> new founder; U stays U
    every = B.states(4)
    for s in range(len(likelihoods)):
        assert tuple(sorted(new_index[assignments[s]])) == tuple(moved[s])
        relabelled = {tuple(sorted(new_index[list(pair)])) for pair in tied_states(mask[s], 4)}
        assert relabelled == {every[i] for i in np.flatnonzero(moved_mask[s])}
    np.testing.assert_array_equal(slots, moved_slots)


@pytest.mark.parametrize("seed", range(3))
def test_switching_viterbi_limits(seed):
    """A certain reset makes a switch free: only the entry cost of the unknown copies of the state entered remains.
    A rarer reset costs more, up to the cost at the floor of the reset probability; every cost is the reference
    Viterbi's at the workspace's switch cost and entry costs."""
    # 1e-9 relative, 1e-10 absolute: sums of a few dozen logs, far above rounding and far below a decision.
    tol = dict(rtol=1e-9, atol=1e-10)
    rng = np.random.default_rng(seed)
    likelihoods, observed = B.random_likelihoods(rng, 9, 25, missing=0.1)
    rows = rng.integers(0, 2, (3, 25)).astype(np.int64)
    emissions = B.site_log_emissions(likelihoods, observed, rows)
    per_bin = B.binned(emissions, 5)
    model = replace(FixedKModelParameters(), snps_per_bin=5)
    entry = B.unknown_entry(model, 3) * B.unknown_copies(3)
    (_, free, _, _), workspace = run(likelihoods, observed, rows, model, bin_reset=1.0)
    assert workspace.switch_cost(3) == 0.0  # by construction: 4 x (log(1 - (1 - 1/4)) - log(1/4))
    assert workspace.unknown_entry(3) == B.unknown_entry(model, 3) > 0.0  # the same closed form of stored constants
    np.testing.assert_allclose(free, B.switching_viterbi_cost(per_bin, 0.0, entry), **tol)
    known = entry == 0.0
    # among known pairs a free switch takes each bin's best state; unknown copies can only lower the cost
    assert np.all(free <= (-per_bin[:, known]).min(axis=1).sum(axis=1) + 1e-9)
    (_, default, _, _), workspace = run(likelihoods, observed, rows, model)
    np.testing.assert_allclose(default, B.switching_viterbi_cost(per_bin, workspace.switch_cost(3), entry), **tol)
    (_, rare, _, _), workspace = run(likelihoods, observed, rows, model, bin_reset=0.0)
    assert workspace.switch_cost(3) > 120.0  # the reset probability's floor (1e-15), times the path divisor
    np.testing.assert_allclose(rare, B.switching_viterbi_cost(per_bin, workspace.switch_cost(3), entry), **tol)
    assert np.all(free <= default + 1e-9) and np.all(default <= rare + 1e-9)
    # never switching is one of its paths: the state's cells plus its entry cost
    assert np.all(rare <= (-emissions.sum(axis=2) + entry[None, :]).min(axis=1) + 1e-9)


def test_sample_without_depth_takes_both_unknown_copies(rng):
    likelihoods, observed = B.random_likelihoods(rng, 4, 5, missing=0.0)
    observed[1] = False
    likelihoods[1] = 1.0 / 3.0
    (assignments, cost, slots, mask), _ = run(likelihoods, observed, rng.integers(0, 2, (3, 5)))
    assert tuple(assignments[1]) == (3, 3) and slots[1] == 2 and cost[1] == 0.0
    assert tied_states(mask[1], 3) == {(3, 3)}


def test_state_change_cost_is_the_copying_cost_at_the_blocks_bin_gap():
    """A change between bins costs path divisor x c(rho, K + 1), rho from the median map distance between the centres
    of the block's bins (one bin per site in a short block), on its discovery sites only."""
    import math

    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
    from haplotype_reconstruction.science.discovery.fixed_k.workspace import state_switch_cost
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.science.discovery.run import bin_reset, block_bin_reset
    from haplotype_reconstruction.science.shared.parameters import COPYING_RATE, PATH_DIVISOR

    # 1e-9 relative: logs and exponentials of a few float64 values, far above rounding.
    tol = dict(rtol=1e-9, atol=1e-10)
    config = DiscoveryParameters()
    assert config.model.snps_per_bin == 10
    per_bp = 5e-8  # 5 cM/Mb
    genetic_map = ChromosomeGeneticMap("contig", default_rate_cm_per_mb=5.0)
    rng = np.random.default_rng(0)

    def rho(bp):
        return 1.0 - math.exp(-COPYING_RATE * bp * per_bp)

    def evidence(sites, kept=None):
        likelihoods, observed = B.random_likelihoods(rng, 3, sites)
        return B.block_evidence(likelihoods, observed, kept=kept)  # sites 100 bp apart

    # 30 sites in 10-site bins: bin centres (each bin's middle site) 1,000 bp apart.
    np.testing.assert_allclose(block_bin_reset(evidence(30), config, genetic_map), rho(1000), **tol)
    # 25 sites: bins of 10, 10 and 5 sites, centres 1,000 and 800 bp apart: the median, 900 bp.
    np.testing.assert_allclose(block_bin_reset(evidence(25), config, genetic_map), rho(900), **tol)
    # A short block has one bin per site: adjacent sites, 100 bp.
    np.testing.assert_allclose(block_bin_reset(evidence(8), config, genetic_map), rho(100), **tol)
    # Only discovery sites count: every other site of 40 kept, so 20 sites 200 bp apart and centres 2,000 bp apart.
    kept = np.arange(40) % 2 == 0
    np.testing.assert_allclose(block_bin_reset(evidence(40, kept), config, genetic_map), rho(2000), **tol)
    # The same from map coordinates (the selection bank's route).
    np.testing.assert_allclose(bin_reset(np.arange(30) * 100 * per_bp, config), rho(1000), **tol)

    reset = rho(1000)
    for k in (1, 2, 6, 30):
        states = k + 1
        expected = PATH_DIVISOR * (math.log(1.0 - reset * (1.0 - 1.0 / states)) - math.log(reset / states))
        np.testing.assert_allclose(state_switch_cost(reset, k), expected, **tol)
    likelihoods, observed = B.random_likelihoods(rng, 4, 12)
    workspace = prepare_workspace(likelihoods, observed, FixedKModelParameters(), bin_reset=reset)
    assert workspace.switch_cost(3) == state_switch_cost(reset, 3)  # the workspace stores the reset and calls it
