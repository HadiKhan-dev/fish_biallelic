"""DI03 fixed-K observation model and evidence-only tables (docs/methods/discovery.md#di03).

State enumeration (known pairs, a known row with one unknown copy, two unknown copies), genotype-likelihood emissions,
the unknown-copy penalty, binning into consecutive bins, neutral missing cells and the H-step costs (no cap)."""

import math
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

# Per-sample Viterbi costs over at most ~30 sites, reassociated: rtol=1e-9, atol=1e-10 nats is far above last-bit
# drift and far below the sample tie band (2^-13 nats).
COST = dict(rtol=1e-9, atol=1e-10)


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
    assert width == max(1, snps_per_bin)
    assert edges[0] == (0, min(sites, width))
    if sites <= snps_per_bin:
        assert bins == 1


@pytest.mark.parametrize("law", ["fair", "cohort"])
@pytest.mark.parametrize("mass", [0.01, 0.2])
@pytest.mark.parametrize("sites,chunk_sites", [(7, 8), (8, 8), (11, 8), (25, 4), (13, 1)])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_per_sample_cost_matches_the_documented_emissions(law, mass, sites, chunk_sites, k, rng):
    model = replace(FixedKModelParameters(), pattern_chunk_sites=chunk_sites)
    likelihoods, observed = B.random_likelihoods(rng, 7, sites, missing=0.2)
    rows = rng.integers(0, 2, (k, sites)).astype(np.int64)
    # the unexplained copy's law: a fair allele, or the cells' cohort homozygote shares (q0, q2)
    cohort = None if law == "fair" else np.ascontiguousarray(rng.dirichlet((2.0, 2.0, 2.0), (7, sites))[..., [0, 2]])
    workspace = prepare_workspace(likelihoods, observed, model, bin_reset=B.BIN_RESET, cohort=cohort, unknown_copy_mass=mass)
    assignments, cost, slots = assign(workspace, rows)
    expected = B.ref_assign(
        likelihoods, observed, rows, cohort, chunk_sites, workspace.switch_cost(k), workspace.quanta.sample,
        B.unknown_entry(mass, k),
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


def test_h_step_costs_are_not_capped(config):
    """Eight weak carriers favour ALT; one confident REF carrier pays its whole ALT cost (~460 nats), so the founder
    keeps REF. A cap of that cost at the all-unknown cost (the rule before 4.30) would let the eight weak carriers
    win: under the cohort law such a cap removes the evidence of confident cells at sites nearly fixed in the cohort.
    The model's robustness is the cell's redraw in the likelihoods, not a cap."""
    weak = np.array([0.3, 0.3, 0.4])
    confident = np.array([1.0, 1e-200, 1e-200])
    likelihoods = np.vstack([confident[None, None, :], np.tile(weak, (8, 1, 1))])
    likelihoods /= likelihoods.sum(axis=2, keepdims=True)
    observed = np.ones((9, 1), dtype=bool)
    workspace = prepare_workspace(likelihoods, observed, config.model, bin_reset=B.BIN_RESET)
    assignments = np.zeros((9, 2), dtype=np.int64)
    mask = assignment_tie_mask(assignments, 1)
    for start_allele in (0, 1):
        rows = np.full((1, 1), start_allele, dtype=np.int64)
        changes = update_founders(workspace, rows, assignments, mask)
        assert rows[0, 0] == 0 and changes == start_allele
        start = np.full((1, 1), start_allele, dtype=np.int64)
        expected, _ = B.ref_update(likelihoods, observed, start, mask, None, workspace.quanta.h_step)
        np.testing.assert_array_equal(rows, expected)
    # The comparison written out, and what the cap would have decided.
    cost0 = -np.log(likelihoods[:, 0, 0])
    cost1 = -np.log(likelihoods[:, 0, 2])
    assert cost0.sum() < cost1.sum()
    null = -np.log(0.25 * likelihoods[:, 0, 0] + 0.5 * likelihoods[:, 0, 1] + 0.25 * likelihoods[:, 0, 2])
    assert np.minimum(cost1, null).sum() < np.minimum(cost0, null).sum()


def test_unknown_partner_costs_are_not_capped_either(config):
    """A carrier whose other copy is unknown pays, for allele h, -log((1 - f) GL[h] + f GL[h + 1]) with the cohort
    ALT frequency f (1/2 without a cohort). One such carrier is confident of genotype 2: REF costs it ~20 nats, so
    the founder keeps ALT although three weak homozygous carriers favour REF."""
    likelihoods = np.array([[[1e-9, 1e-9, 1.0]]] + [[[0.4, 0.3, 0.3]]] * 3)
    likelihoods /= likelihoods.sum(axis=2, keepdims=True)
    observed = np.ones((4, 1), dtype=bool)
    workspace = prepare_workspace(likelihoods, observed, config.model, bin_reset=B.BIN_RESET)
    assignments = np.array([[0, 1], [0, 0], [0, 0], [0, 0]])
    mask = assignment_tie_mask(assignments, 1)
    for start_allele in (0, 1):
        rows = np.full((1, 1), start_allele, dtype=np.int64)
        changes = update_founders(workspace, rows, assignments, mask)
        assert rows[0, 0] == 1 and changes == 1 - start_allele
        start = np.full((1, 1), start_allele, dtype=np.int64)
        expected, _ = B.ref_update(likelihoods, observed, start, mask, None, workspace.quanta.h_step)
        np.testing.assert_array_equal(rows, expected)
    gl = likelihoods[:, 0]
    cost0 = -math.log(0.5 * gl[0, 0] + 0.5 * gl[0, 1]) - 3 * math.log(gl[1, 0])
    cost1 = -math.log(0.5 * gl[0, 1] + 0.5 * gl[0, 2]) - 3 * math.log(gl[1, 2])
    assert cost1 < cost0
