"""DI03 fixed-K observation model and evidence-only tables (docs/methods/discovery.md#di03).

State enumeration (known pairs, a known row with one unknown copy, two unknown copies), genotype-likelihood emissions,
the unknown-copy penalty, binning into consecutive bins, neutral missing cells and the H-step cost cap."""

from dataclasses import replace

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.fixed_k.assign import assign
from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
from haplotype_reconstruction.science.discovery.fixed_k.update import update_founders
from haplotype_reconstruction.science.discovery.fixed_k.workspace import bin_layout
from haplotype_reconstruction.science.discovery.panel import assignment_tie_mask, state_layout
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters

pytestmark = pytest.mark.method_unit("di03")

# Per-sample Viterbi costs over at most ~30 sites, reassociated: 1e-10 nats is far above last-bit drift and far
# below the sample tie band (2^-13 nats).
COST = dict(rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_states_are_pairs_then_one_unknown_copy_then_two(k):
    kind, first, second = state_layout(k)
    every = B.states(k)
    assert len(kind) == len(every) == k * (k + 1) // 2 + k + 1
    for index, (a, b) in enumerate(every):
        if b < k:
            assert (kind[index], first[index], second[index]) == (0, a, b)
        elif a < k:
            assert (kind[index], first[index]) == (1, a)
        else:
            assert kind[index] == 2


@pytest.mark.parametrize("sites", [1, 9, 10, 11, 21, 30])
@pytest.mark.parametrize("snps_per_bin", [1, 3, 10])
def test_bins_are_consecutive_and_one_site_each_for_short_blocks(sites, snps_per_bin):
    width, bins = bin_layout(sites, snps_per_bin)
    edges = B.bins_of(sites, snps_per_bin)
    assert bins == len(edges)
    assert width == edges[0][1] - edges[0][0]
    if sites <= snps_per_bin:
        assert width == 1 and bins == sites


@pytest.mark.parametrize("penalty", [0.1, 0.5, 2.0])
@pytest.mark.parametrize("sites,snps_per_bin", [(7, 10), (10, 10), (11, 10), (25, 4), (13, 1)])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_per_sample_cost_matches_the_documented_emissions(penalty, sites, snps_per_bin, k, rng):
    model = replace(FixedKModelParameters(), unknown_copy_penalty=penalty, snps_per_bin=snps_per_bin)
    likelihoods, observed = B.random_likelihoods(rng, 7, sites, missing=0.2)
    rows = rng.integers(0, 2, (k, sites)).astype(np.int64)
    workspace = prepare_workspace(likelihoods, observed, model, bin_reset=B.BIN_RESET)
    assignments, cost, slots = assign(workspace, rows)
    expected = B.ref_assign(
        likelihoods, observed, rows, penalty, snps_per_bin, workspace.switch_cost(k), workspace.quanta.sample
    )
    np.testing.assert_allclose(cost, expected[1], **COST)
    np.testing.assert_array_equal(assignments, expected[0])
    np.testing.assert_array_equal(slots, expected[2])


def test_missing_cells_contribute_zero(rng, config):
    likelihoods, observed = B.random_likelihoods(rng, 9, 14, missing=0.35)
    observed[2] = False
    likelihoods[2] = 1.0 / 3.0
    rows = rng.integers(0, 2, (3, 14)).astype(np.int64)
    base = assign(prepare_workspace(likelihoods, observed, config.model, bin_reset=B.BIN_RESET), rows, with_ties=True)
    noisy = likelihoods.copy()
    noise = rng.uniform(1e-4, 1.0, noisy.shape)
    noisy[~observed] = (noise / noise.sum(axis=2, keepdims=True))[~observed]
    moved = assign(prepare_workspace(noisy, observed, config.model, bin_reset=B.BIN_RESET), rows, with_ties=True)
    for left, right in zip(base, moved, strict=True):
        # Identical tables by construction (unobserved cells never enter): exact equality.
        np.testing.assert_array_equal(left, right)
    # A sample without depth: every emission is zero, so its cost is exactly zero and it takes (U, U).
    assert base[1][2] == 0.0
    assert tuple(base[0][2]) == (3, 3) and base[2][2] == 2


def test_h_step_costs_are_capped_at_the_all_unknown_cost(config):
    """Four weak carriers favour ALT; one confident REF carrier's ALT cost is capped at -log max GL + 2 lambda = 1
    nat (instead of ~460), so the founder takes ALT. Without the cap REF would win."""
    weak = np.array([0.3, 0.3, 0.4])
    confident = np.array([1.0, 1e-200, 1e-200])
    likelihoods = np.vstack([confident[None, None, :], np.tile(weak, (4, 1, 1))])
    likelihoods /= likelihoods.sum(axis=2, keepdims=True)
    observed = np.ones((5, 1), dtype=bool)
    workspace = prepare_workspace(likelihoods, observed, config.model, bin_reset=B.BIN_RESET)
    rows = np.zeros((1, 1), dtype=np.int64)
    assignments = np.zeros((5, 2), dtype=np.int64)
    mask = assignment_tie_mask(assignments, 1)
    changes = update_founders(workspace, rows, assignments, mask)
    assert changes == 1 and rows[0, 0] == 1
    start = np.zeros((1, 1), dtype=np.int64)
    expected, _ = B.ref_update(likelihoods, observed, start, mask, 0.5, workspace.quanta.h_step)
    np.testing.assert_array_equal(rows, expected)
    # The uncapped comparison, written out: REF would win by a wide margin.
    uncapped0 = -np.log(likelihoods[:, 0, 0]).sum()
    uncapped1 = -np.log(likelihoods[:, 0, 2]).sum()
    assert uncapped0 < uncapped1


def test_unknown_partner_costs_are_capped_too(config):
    """A carrier with an unknown partner pays the best genotype in {h, h + 1} plus lambda for allele h, at most the
    all-unknown cost. One such carrier is confident of genotype 2: its REF cost is capped at 1 nat (instead of ~21).
    Three weak homozygous carriers favour REF, so the founder takes REF; without the cap ALT would win."""
    likelihoods = np.array([[[1e-9, 1e-9, 1.0]]] + [[[0.4, 0.3, 0.3]]] * 3)
    likelihoods /= likelihoods.sum(axis=2, keepdims=True)
    observed = np.ones((4, 1), dtype=bool)
    workspace = prepare_workspace(likelihoods, observed, config.model, bin_reset=B.BIN_RESET)
    rows = np.ones((1, 1), dtype=np.int64)
    assignments = np.array([[0, 1], [0, 0], [0, 0], [0, 0]])
    mask = assignment_tie_mask(assignments, 1)
    assert update_founders(workspace, rows, assignments, mask) == 1 and rows[0, 0] == 0
    start = np.ones((1, 1), dtype=np.int64)
    expected, _ = B.ref_update(likelihoods, observed, start, mask, 0.5, workspace.quanta.h_step)
    np.testing.assert_array_equal(rows, expected)
    # Uncapped, the confident carrier's REF cost would dominate.
    log_gl = np.log(likelihoods[:, 0])
    uncapped0 = -max(log_gl[0, 0], log_gl[0, 1]) + 0.5 - 3 * log_gl[1, 0]
    uncapped1 = -max(log_gl[0, 1], log_gl[0, 2]) + 0.5 - 3 * log_gl[1, 2]
    assert uncapped1 < uncapped0
