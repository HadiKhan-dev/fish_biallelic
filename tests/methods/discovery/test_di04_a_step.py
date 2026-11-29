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


def run(likelihoods, observed, rows, model=None, reverse=False):
    workspace = prepare_workspace(likelihoods, observed, model or FixedKModelParameters(), reverse=reverse)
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
    expected = B.ref_assign(likelihoods, observed, rows, 0.5, 10, 10.0, workspace.quanta.sample)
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
    preference is a model rule, so reversed conventions keep it."""
    penalty = FixedKModelParameters().unknown_copy_penalty
    likelihoods = normalised([[1.0, np.exp(penalty + delta), 1e-9]])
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
    """A prohibitive switch penalty gives the best whole-block state; a free switch gives each bin's best state."""
    rng = np.random.default_rng(seed)
    likelihoods, observed = B.random_likelihoods(rng, 9, 25, missing=0.1)
    rows = rng.integers(0, 2, (3, 25)).astype(np.int64)
    emissions = B.site_log_emissions(likelihoods, observed, rows, 0.5)
    per_bin = B.binned(emissions, 5)
    model = replace(FixedKModelParameters(), snps_per_bin=5, switch_penalty=1e9)
    (_, never, _, _), _ = run(likelihoods, observed, rows, model)
    np.testing.assert_allclose(never, (-emissions.sum(axis=2)).min(axis=1), **COST)
    (_, free, _, _), _ = run(likelihoods, observed, rows, replace(model, switch_penalty=0.0))
    np.testing.assert_allclose(free, (-per_bin).min(axis=1).sum(axis=1), **COST)
    (_, default, _, _), _ = run(likelihoods, observed, rows, replace(model, switch_penalty=10.0))
    assert np.all(free <= default + 1e-9) and np.all(default <= never + 1e-9)


def test_sample_without_depth_takes_both_unknown_copies(rng):
    likelihoods, observed = B.random_likelihoods(rng, 4, 5, missing=0.0)
    observed[1] = False
    likelihoods[1] = 1.0 / 3.0
    (assignments, cost, slots, mask), _ = run(likelihoods, observed, rng.integers(0, 2, (3, 5)))
    assert tuple(assignments[1]) == (3, 3) and slots[1] == 2 and cost[1] == 0.0
    assert tied_states(mask[1], 3) == {(3, 3)}
