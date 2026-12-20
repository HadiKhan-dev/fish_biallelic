"""DI04 A step: inclusive sample tie band, fixed category preference, meet summary, membership and the switching
Viterbi NLL (docs/methods/discovery.md#di04)."""

from dataclasses import replace

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.fixed_k.assign import assign, tie_mask
from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters
from haplotype_reconstruction.science.shared.misfit import start_copy_mass

pytestmark = pytest.mark.method_unit("di04")

# Reassociated per-sample Viterbi sums over <= 40 sites: rtol=1e-9, atol=1e-10 nats, far below the 2^-13-nat band.
COST = dict(rtol=1e-9, atol=1e-10)
CONFIDENT = np.array([1.0, 1e-6, 1e-6])  # a near-certain homozygous REF cell
HET = np.array([1e-6, 1.0, 1e-6])  # a near-certain heterozygous cell
# The unexplained copy's mass of the one-sample band fixtures (a fixture value). They fit more rows than the sample's
# two homologues, where discovery's start 1 / (2N) = 1/2 would make the unknown copy the likelier label and its
# unclipped odds a credit; they test the band and the meet among row pairs, so unknown copies stay costly.
BAND_MASS = 0.01


def normalised(*cells):
    """One sample per argument: float64[N, L, 3] normalised likelihoods from per-site cells."""
    gl = np.array(cells, dtype=np.float64)
    return gl / gl.sum(axis=-1, keepdims=True)


def run(likelihoods, observed, rows, model=None, reverse=False, bin_reset=B.BIN_RESET, mass=None):
    workspace = prepare_workspace(
        likelihoods, observed, model or FixedKModelParameters(), reverse=reverse, bin_reset=bin_reset,
        unknown_copy_mass=mass,
    )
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
        likelihoods,
        observed,
        rows,
        None,
        workspace.pattern_chunk_sites,
        workspace.switch_cost(len(rows)),
        workspace.quanta.sample,
        workspace.unknown_entry(len(rows)),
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
    (assignments, _, slots, mask), _ = run(likelihoods, observed, rows, mass=BAND_MASS)
    assert tied_states(mask[0], 2) == {(0, 0), (0, 1), (1, 1)}
    assert tuple(assignments[0]) == (2, 2) and slots[0] == 0


def test_two_explanations_sharing_one_founder_give_that_founder_and_an_unknown_copy():
    likelihoods = normalised([HET, HET, HET, [1 / 3] * 3])
    observed = np.array([[True, True, True, False]])
    rows = [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]  # r0 + r1 and r0 + r2 differ only at the unobserved site
    (assignments, _, slots, mask), _ = run(likelihoods, observed, rows, mass=BAND_MASS)
    assert tied_states(mask[0], 3) == {(0, 1), (0, 2)}
    assert tuple(assignments[0]) == (0, 3) and slots[0] == 0


def test_disjoint_explanations_leave_both_copies_unknown():
    likelihoods = normalised([HET, HET, HET, HET])
    observed = np.ones((1, 4), dtype=bool)
    rows = [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]]  # r0 + r1 = r2 + r3 = all heterozygous
    (assignments, _, slots, mask), _ = run(likelihoods, observed, rows, mass=BAND_MASS)
    assert tied_states(mask[0], 4) == {(0, 1), (2, 3)}
    assert tuple(assignments[0]) == (4, 4) and slots[0] == 0


@pytest.mark.parametrize("epsilon,tied", [(3e-5, True), (1e-3, False)])
def test_states_inside_the_sample_band_are_tied(epsilon, tied):
    """(0, 0) and (0, 1) differ by log(1 + epsilon) nats: a quarter of the 2^-13 band (tied) or eight times it."""
    likelihoods = normalised([CONFIDENT, [1.0, 1.0 + epsilon, 1e-6]])
    observed = np.ones((1, 2), dtype=bool)
    (assignments, _, slots, mask), workspace = run(likelihoods, observed, [[0, 0], [0, 1]], mass=BAND_MASS)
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
    entry = B.unknown_entry(start_copy_mass(1), 1)  # the workspace's start for one sample
    likelihoods = normalised([[1.0, 2.0 * np.exp(entry + delta) - 1.0, 1e-9]])
    (assignments, _, slots, _), _ = run(likelihoods, np.ones((1, 1), dtype=bool), [[0]], reverse=reverse)
    assert slots[0] == category
    assert tuple(assignments[0]) == ((0, 0) if category == 0 else (0, 1))


@pytest.mark.parametrize("mass,flat_slot", [(0.02, 0), (1.0 / 31.0, 0), (0.05, 2), (0.2, 2)])
def test_unknown_copy_odds_hold_either_sign_at_k30(mass, flat_slot):
    """K = 30, the design's founder ceiling: each unknown copy pays its prior odds against one row, path divisor x
    log((1 - w) / (30 w)), unclipped on either side of w = 1/31, past which the unknown copy is the likelier label and
    the odds a credit (local selection's bank refits read the contig's estimate of w, which can pass 1/31 there).
    Costs, assignments, slots and ties are the reference's, whose switches charge e max(0, u[to] - u[from]). Sample
    0's observed cells are flat, so every state explains them alike and the entries alone decide: the row pairs win
    (slot 0) while the odds are no credit beyond the band, (U, U) wins (slot 2) once they are."""
    import math

    from haplotype_reconstruction.science.shared.parameters import PATH_DIVISOR

    # 1e-9 relative, 1e-10 absolute: per-sample Viterbi sums over 24 sites, far above rounding and far below the
    # 2^-13-nat sample band.
    tol = dict(rtol=1e-9, atol=1e-10)
    k = 30
    rng = np.random.default_rng(30)
    likelihoods, observed = B.random_likelihoods(rng, 8, 24, missing=0.2)
    likelihoods[0] = 1.0 / 3.0
    observed[0] = True
    rows = rng.integers(0, 2, (k, 24)).astype(np.int64)
    model = replace(FixedKModelParameters(), pattern_chunk_sites=4)
    workspace = prepare_workspace(likelihoods, observed, model, bin_reset=B.BIN_RESET, unknown_copy_mass=mass)
    entry = workspace.unknown_entry(k)
    # one logarithm: rtol=1e-9 / atol=1e-10 above float ULP/FMA/SIMD drift, well below decision scale
    np.testing.assert_allclose(entry, PATH_DIVISOR * math.log((1.0 - mass) / (k * mass)), rtol=1e-9, atol=1e-10)
    assert entry > 0.0 if mass < 0.03 else (abs(entry) < 1e-10 if mass < 0.04 else entry < -1.0)
    assignments, cost, slots, mask = assign(workspace, rows, with_ties=True)
    expected = B.ref_assign(
        likelihoods, observed, rows, None, model.snps_per_bin, workspace.switch_cost(k), workspace.quanta.sample, entry
    )
    np.testing.assert_allclose(cost, expected[1], **tol)
    np.testing.assert_array_equal(assignments, expected[0])
    np.testing.assert_array_equal(slots, expected[2])
    np.testing.assert_array_equal(mask, expected[3])
    assert slots[0] == flat_slot and tuple(assignments[0]) == (k, k)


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
    model = replace(FixedKModelParameters(), pattern_chunk_sites=5)
    entry = B.unknown_entry(start_copy_mass(9), 3) * B.unknown_copies(3)  # the workspace's start for 9 samples
    (_, free, _, _), workspace = run(likelihoods, observed, rows, model, bin_reset=1.0)
    assert workspace.switch_cost(3) == 0.0  # by construction: 4 x (log(1 - (1 - 1/4)) - log(1/4))
    # Tolerance above float ULP/FMA/SIMD drift across separate closed-form evaluations, well below decision scale.
    np.testing.assert_allclose(workspace.unknown_entry(3), B.unknown_entry(start_copy_mass(9), 3), rtol=1e-9, atol=1e-10)
    assert workspace.unknown_entry(3) > 0.0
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
    assert config.model.pattern_chunk_sites == 8
    assert config.model.snps_per_bin == 8
    per_bp = 5e-8  # 5 cM/Mb
    genetic_map = ChromosomeGeneticMap("contig", default_rate_cm_per_mb=5.0)
    rng = np.random.default_rng(0)

    def rho(bp):
        return 1.0 - math.exp(-COPYING_RATE * bp * per_bp)

    def evidence(sites, kept=None):
        likelihoods, observed = B.random_likelihoods(rng, 3, sites)
        return B.block_evidence(likelihoods, observed, kept=kept)  # sites 100 bp apart

    # 24 sites in 8-site bins: bin centres (each bin's middle site) 800 bp apart.
    np.testing.assert_allclose(block_bin_reset(evidence(24), config, genetic_map), rho(800), **tol)
    # 20 sites: bins of 8, 8 and 4 sites, centres 800 and 600 bp apart: the median, 700 bp.
    np.testing.assert_allclose(block_bin_reset(evidence(20), config, genetic_map), rho(700), **tol)
    # A short block (6 <= 8 sites) has a single bin spanning its sites: 500 bp (D04-41 + D03-63).
    np.testing.assert_allclose(block_bin_reset(evidence(6), config, genetic_map), rho(500), **tol)
    # Only discovery sites count: every other site of 32 kept, so 16 sites 200 bp apart and centres 1,600 bp apart.
    kept = np.arange(32) % 2 == 0
    np.testing.assert_allclose(block_bin_reset(evidence(32, kept), config, genetic_map), rho(1600), **tol)
    # The same from map coordinates (the selection bank's route).
    np.testing.assert_allclose(bin_reset(np.arange(24) * 100 * per_bp, config), rho(800), **tol)

    reset = rho(1000)
    for k in (1, 2, 6, 30):
        states = k + 1
        expected = PATH_DIVISOR * (math.log(1.0 - reset * (1.0 - 1.0 / states)) - math.log(reset / states))
        np.testing.assert_allclose(state_switch_cost(reset, k), expected, **tol)
    likelihoods, observed = B.random_likelihoods(rng, 4, 12)
    workspace = prepare_workspace(likelihoods, observed, FixedKModelParameters(), bin_reset=reset)
    assert workspace.switch_cost(3) == state_switch_cost(reset, 3)  # the workspace stores the reset and calls it
