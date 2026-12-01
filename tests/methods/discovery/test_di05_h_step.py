"""DI05 H step: usage order, carrier buckets, singleton or fractional evidence, the allele-step band and certified
sums (docs/methods/discovery.md#di05)."""

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.fixed_k.assign import assign
from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
from haplotype_reconstruction.science.discovery.fixed_k.update import update_founders
from haplotype_reconstruction.science.discovery.panel import assignment_tie_mask
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters

pytestmark = pytest.mark.method_unit("di05")

MODEL = FixedKModelParameters()
STRONG_ALT = [1e-6, 1e-6, 1.0]
STRONG_HET = [1e-6, 1.0, 1e-6]


def workspace_of(cells, threads=1):
    likelihoods = np.array(cells, dtype=np.float64)
    likelihoods /= likelihoods.sum(axis=2, keepdims=True)
    observed = np.ones(likelihoods.shape[:2], dtype=bool)
    return prepare_workspace(likelihoods, observed, MODEL, threads=threads, bin_reset=B.BIN_RESET), likelihoods, observed


def tie_prone_case(seed, k=3, sites=12):
    """Random evidence and a panel whose rows differ at few sites, so tied A-step states (fractional evidence)
    are common; returns (likelihoods, observed, rows, A-step assignments and membership)."""
    rng = np.random.default_rng(seed)
    likelihoods, observed = B.random_likelihoods(rng, 10, sites, missing=0.45)
    base = rng.integers(0, 2, sites)
    rows = np.tile(base, (k, 1)).astype(np.int64)
    for row in range(1, k):
        rows[row, rng.choice(sites, 2, replace=False)] ^= 1
    workspace = prepare_workspace(likelihoods, observed, MODEL, bin_reset=B.BIN_RESET)
    assignments, _, _, mask = assign(workspace, rows, with_ties=True)
    return likelihoods, observed, rows, assignments, mask


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("schedule_reverse", [False, True])
@pytest.mark.parametrize("threads", [1, 2])
def test_sweep_matches_the_documented_gauss_seidel_rule(seed, schedule_reverse, threads):
    likelihoods, observed, rows, assignments, mask = tie_prone_case(seed)
    expected, expected_changes = B.ref_update(
        likelihoods, observed, rows, mask, MODEL.unknown_copy_penalty, 2.0**-12, schedule_reverse
    )
    workspace = prepare_workspace(likelihoods, observed, MODEL, threads=threads, bin_reset=B.BIN_RESET)
    assert workspace.quanta.h_step == 2.0**-12
    updated = rows.copy()
    changes = update_founders(workspace, updated, assignments, mask, schedule_reverse=schedule_reverse)
    np.testing.assert_array_equal(updated, expected)
    assert changes == expected_changes


def test_the_fixture_family_exercises_fractional_evidence():
    fractional = sum(bool((tie_prone_case(seed)[4].sum(axis=1) > 1).any()) for seed in range(8))
    assert fractional >= 4


@pytest.mark.parametrize("seed", range(4))
def test_singleton_sweep_matches_the_documented_rule(seed):
    rng = np.random.default_rng(seed)
    likelihoods, observed = B.random_likelihoods(rng, 12, 15, missing=0.1)
    rows = B.distinct_rows(rng, 4, 15)
    workspace = prepare_workspace(likelihoods, observed, MODEL, bin_reset=B.BIN_RESET)
    assignments, _, _, mask = assign(workspace, rows, with_ties=True)
    singleton = assignment_tie_mask(assignments, 4)
    updated = rows.copy()
    changes = update_founders(workspace, updated, assignments, singleton)
    expected, expected_changes = B.ref_update(likelihoods, observed, rows, singleton, 0.5, workspace.quanta.h_step)
    np.testing.assert_array_equal(updated, expected)
    assert changes == expected_changes


def test_founders_are_updated_in_usage_order_reading_updated_partners():
    """Founder 0 (usage 7) flips to ALT first; the heterozygous carrier then reads its new allele, so founder 1
    (usage 1) keeps REF. Reading the old allele would have flipped founder 1 as well."""
    workspace, _, _ = workspace_of([[STRONG_ALT]] * 3 + [[STRONG_HET]])
    rows = np.zeros((2, 1), dtype=np.int64)
    assignments = np.array([[0, 0], [0, 0], [0, 0], [0, 1]])
    changes = update_founders(workspace, rows, assignments, assignment_tie_mask(assignments, 2))
    assert changes == 1
    np.testing.assert_array_equal(rows, [[1], [0]])


@pytest.mark.parametrize("schedule_reverse,expected", [(False, [[1], [0]]), (True, [[0], [1]])])
def test_the_explicit_schedule_reverses_only_exact_usage_ties(schedule_reverse, expected):
    workspace, _, _ = workspace_of([[STRONG_HET]])
    rows = np.zeros((2, 1), dtype=np.int64)
    assignments = np.array([[0, 1]])
    changes, tied = update_founders(
        workspace, rows, assignments, assignment_tie_mask(assignments, 2), schedule_reverse=schedule_reverse,
        with_usage_tie=True,
    )
    assert tied and changes == 1
    np.testing.assert_array_equal(rows, expected)


@pytest.mark.parametrize("current", [0, 1])
def test_a_tie_inside_the_allele_step_band_keeps_the_current_allele(current):
    workspace, _, _ = workspace_of([[[0.4, 0.2, 0.4]]] * 2)
    rows = np.full((1, 1), current, dtype=np.int64)
    assignments = np.zeros((2, 2), dtype=np.int64)
    assert update_founders(workspace, rows, assignments, assignment_tie_mask(assignments, 1)) == 0
    assert rows[0, 0] == current


@pytest.mark.parametrize("current", [0, 1])
def test_fractional_sums_keep_the_current_allele_on_an_exact_tie(current):
    """Mirror-image carriers cancel exactly; a third sample with two tied states selects the fractional path."""
    workspace, _, _ = workspace_of([[[0.6, 0.1, 0.3]], [[0.3, 0.1, 0.6]], [STRONG_HET]])
    rows = np.array([[current], [0]], dtype=np.int64)
    assignments = np.array([[0, 0], [0, 0], [1, 2]])
    mask = assignment_tie_mask(assignments, 2)
    mask[2] = 0
    mask[2, [2, 4]] = 1  # sample 2 ties (1, 1) with (1, U): states 2 and 4 of K = 2
    update_founders(workspace, rows, assignments, mask)
    assert rows[0, 0] == current


def test_founders_without_copies_keep_their_rows():
    workspace, _, _ = workspace_of([[STRONG_ALT, STRONG_ALT]] * 2)
    rows = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.int64)
    assignments = np.zeros((2, 2), dtype=np.int64)  # only founder 0 is carried
    changes = update_founders(workspace, rows, assignments, assignment_tie_mask(assignments, 3))
    assert changes == 2
    np.testing.assert_array_equal(rows, [[1, 1], [1, 0], [0, 1]])
