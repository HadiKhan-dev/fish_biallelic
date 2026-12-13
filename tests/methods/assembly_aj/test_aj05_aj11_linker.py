"""Linker observation, pair recurrences and bounded linkage proposals."""

import itertools
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly.join.beam import CartesianBeamFamily, endpoint_beam, max_gap, path_linkage
from haplotype_reconstruction.science.assembly.linker.em import Transitions, fit_transitions
from haplotype_reconstruction.science.assembly.linker.emissions import log_emissions, pair_codes
from haplotype_reconstruction.science.assembly.linker.kernels import edge_log_counts, propagate_pair_priors, regularised_rows
from haplotype_reconstruction.science.assembly.linker.proxies import proxy_indices
from haplotype_reconstruction.science.assembly.linker.scan import BlockScans
from haplotype_reconstruction.science.assembly.parameters import LinkerParameters
from haplotype_reconstruction.science.shared.copying import COPYING_RATE
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component


@pytest.mark.method_unit("aj05")
def test_linker_proxy_and_class_emissions_keep_the_cohort_scale():
    alleles = np.array([[0, -1, 1, -1, 0, 0], [1, 0, -1, -1, 1, 1]], dtype=np.int8)
    rows = np.array([[0, 0, 0, 1, 0, 0], [1, 1, 1, 2, 1, 1]], dtype=np.int32)
    kept = np.array([True, False, True, True, True, True])
    # Endpoint-anchored selection clamps to the first and last usable sites (0 and 5) at max_sites = 2.
    assert_array_equal(proxy_indices(alleles, kept, 2), [0, 5])
    assert_array_equal(proxy_indices(alleles, kept, 6), np.arange(6))
    expected_codes = [
        [0, 1, 1, 2], [6, 3, 3, 0], [2, 4, 4, 6], [6, 5, 5, 6], [0, 1, 1, 2], [0, 1, 1, 2]
    ]
    assert_array_equal(pair_codes(alleles, rows), expected_codes)
    likelihoods = np.tile(np.array([0.025, 4.0, 0.75], dtype=np.float32), (2, 6, 1))
    likelihoods[1, 2] = 1.0
    dosage_laws = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.25, 0.5, 0.25], [0.5, 0, 0.5]]
    )
    expected = np.log(likelihoods @ dosage_laws.T)
    found = log_emissions(likelihoods, 7)
    assert found.dtype == np.float32
    # Output rounding to float32 dominates the difference from the float64 predictive mixtures.
    assert_allclose(found, expected, rtol=0.0, atol=3e-7)


@pytest.mark.method_unit("aj06")
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("sparse_prior", [False, True])
def test_linker_scan_matches_enumerated_ordered_pair_and_tract_paths(backward, sparse_prior):
    positions = np.array([100, 160, 240], dtype=np.int64)
    rate, error, tract = 0.002, 0.2, 75.0
    emissions = np.log(np.array([[[0.4, 1.1, 1.5], [2.0, 0.7, 0.3], [0.9, 0.5, 1.6]]], dtype=np.float32))
    codes = np.tile(np.array([0, 1, 1, 2], dtype=np.uint8), (len(positions), 1))
    weights = np.array([0.5, 0.0 if sparse_prior else 0.15, 0.0 if sparse_prior else 0.15, 0.2])
    with np.errstate(divide="ignore"):
        priors = np.log(weights)[None, :]
    actual = BlockScans(emissions, codes, positions, 2, rate, None, error, tract).scan(priors, backward=backward)

    states = np.array(list(itertools.product(range(2), repeat=3)))
    state_paths = states[np.array(list(itertools.product(range(len(states)), repeat=len(positions))))]
    pairs = 2 * state_paths[:, :, 0] + state_paths[:, :, 1]
    genotype = state_paths[:, :, 0] + state_paths[:, :, 1]
    quality = state_paths[:, :, 2]
    path_weight = np.prod(np.exp(np.where(quality == 0, emissions[0, np.arange(len(positions)), genotype], 0.0)),
                          axis=1, dtype=np.float64)
    path_weight *= np.where(quality[:, 0] == 0, 1 - error, error)
    for edge, bp in enumerate(np.diff(positions)):
        d = bp * rate
        rho = -math.expm1(-COPYING_RATE * d)
        haploid = np.array([[1.0 - rho + rho / 2.0, rho / 2.0], [rho / 2.0, 1.0 - rho + rho / 2.0]])
        entry = error * (1 - math.exp(-bp / ((1 - error) * tract)))
        exit_ = (1 - error) * (1 - math.exp(-bp / ((1 - error) * tract)))
        quality_transition = np.array([[1 - entry, entry], [exit_, 1 - exit_]])
        path_weight *= haploid[state_paths[:, edge, 0], state_paths[:, edge + 1, 0]]
        path_weight *= haploid[state_paths[:, edge, 1], state_paths[:, edge + 1, 1]]
        path_weight *= quality_transition[quality[:, edge], quality[:, edge + 1]]
    initial, terminal = (-1, 0) if backward else (0, -1)
    expected = np.log(np.bincount(pairs[:, terminal], path_weight * weights[pairs[:, initial]], minlength=4))
    # The reference exponentiates float32 logs, and the scanner performs float64 recursions.
    assert_allclose(actual[0], expected, rtol=0.0, atol=3e-7)


@pytest.mark.method_unit("aj07")
def test_linker_edge_expectations_and_regularised_rows_match_rectangular_pair_enumeration():
    left = np.array([[[0.6, 0.4], [0.3, 0.9]], [[0.2, 0.7], [0.4, 0.1]]])
    right = np.array(
        [[[0.4, 0.8, 0.1], [0.2, 0.3, 0.8], [0.1, 0.4, 0.6]],
         [[0.4, 0.3, 0.2], [0.9, 0.8, 0.1], [0.2, 0.1, 0.7]]]
    )
    transition = np.array([[0.0, 0.25, 0.75], [0.8, 0.0, 0.2]])
    with np.errstate(divide="ignore"):
        log_transition = np.log(transition)
    s, r = np.log(left.reshape(2, -1)), np.log(right.reshape(2, -1))
    joint = (left[:, :, :, None, None] * right[:, None, None, :, :]
             * transition[None, :, None, :, None] * transition[None, None, :, None, :])
    joint /= joint.sum(axis=(1, 2, 3, 4), keepdims=True)
    counts = joint.sum(axis=(0, 2, 4)) + joint.sum(axis=(0, 1, 3))
    observed = edge_log_counts(s, r, log_transition)
    assert_array_equal(np.isneginf(observed), transition == 0.0)
    # A few dozen float64 terms are summed in different orders.
    assert_allclose(np.exp(observed), counts, atol=1e-10, rtol=0.0)
    propagated = np.exp(propagate_pair_priors(s, log_transition)).reshape(2, 3, 3)
    assert_allclose(propagated, transition.T @ left @ transition, atol=1e-10, rtol=0.0)
    target = counts + 0.1
    target /= target.sum(axis=1, keepdims=True)
    target = np.maximum(target, 0.1)
    target /= target.sum(axis=1, keepdims=True)
    target = 0.85 * target + 0.15 / target.shape[1]
    assert_allclose(regularised_rows(observed, math.log(0.1), math.log(0.1), 0.15), target, atol=1e-10, rtol=0.0)


@pytest.mark.method_unit("aj07")
def test_linker_stops_on_the_uniform_fixed_point_in_gap_order():
    blocks = tuple(component([[0, 1], [1, 0]], [10 + 40 * b, 20 + 40 * b], start=b) for b in range(3))
    gl = np.ones((4, 6, 3), dtype=np.float32)
    inputs = JoinInputs(blocks, gl, np.array([0, 2, 4, 6]), np.arange(4, dtype=np.int64))
    fitted = fit_transitions(inputs, ChromosomeGeneticMap("test"), max_gap=None, config=LinkerParameters())
    assert [d.gap for d in fitted.diagnostics] == [1, 2]
    assert [d.iterations for d in fitted.diagnostics] == [0, 0]
    assert all(d.converged and not d.cap_hit and d.residual_evaluations == 1 for d in fitted.diagnostics)
    for gap in fitted.log_forward:
        for table in gap:
            # A symmetric uninformative cohort yields the uniform fixed point.
            assert_allclose(np.exp(table), 0.5, atol=1e-10, rtol=0.0)


@pytest.mark.method_unit("aj08")
def test_gap_horizon_uses_component_span_and_the_genetic_map():
    blocks = tuple(component([[0, 1]], p, start=b) for b, p in enumerate([[0, 100_000], [200_000, 400_000],
                                                                        [500_000, 600_000]]))
    default = ChromosomeGeneticMap("test", default_rate_cm_per_mb=5.0)
    explicit = ChromosomeGeneticMap("test", np.array([0, 1_000_000]), np.array([0.0, 20.0]))
    zero = ChromosomeGeneticMap("test", default_rate_cm_per_mb=0.0)
    assert max_gap(blocks, default, 0.045) == 4
    assert max_gap(blocks, explicit, 0.045) == 1
    assert max_gap(blocks, zero, 0.045) == len(blocks)
    assert max_gap((component([[1]], [42]),), default, 0.045) == 1


@pytest.mark.method_unit("aj09")
def test_backward_beam_adds_the_best_alternative_at_a_left_endpoint():
    forward = np.log(np.array([[0.8, 0.2], [0.7, 0.3]]))
    transitions = Transitions(np.array([2, 2]), ((forward,),))
    one = endpoint_beam(transitions, quota=1)
    assert [path for path, _ in one] == [(0, 0), (1, 0), (1, 1)]
    assert [path for path, _ in endpoint_beam(transitions, quota=1, overrides={(1, 1): 2})] == [
        (0, 0), (1, 0), (1, 1), (0, 1)
    ]
    # A two-block path has exactly one log-transition contribution.
    assert_allclose([value for _, value in one], np.log([0.8, 0.7, 0.3]), atol=1e-10, rtol=0.0)


@pytest.mark.method_unit("aj10")
@pytest.mark.parametrize("reverse", [False, True])
def test_constant_transition_family_keeps_first_covering_order_without_expansion(reverse):
    dimensions = (2, 3, 2)
    transitions = Transitions(np.array(dimensions), ((np.full((2, 3), -math.log(3)),
                                                      np.full((3, 2), -math.log(2))),))
    family = endpoint_beam(transitions, quota=1, tie_settings=TieSettings(reverse=reverse))
    assert isinstance(family, CartesianBeamFamily)
    assert family.cardinality == 12
    explicit = sorted(itertools.product(*(range(n) for n in dimensions)), reverse=reverse)
    first = {next(path for path in explicit if path[b] == row) for b, n in enumerate(dimensions) for row in range(n)}
    assert [path for path, _ in family.covering()] == sorted(first, reverse=reverse)
    # The shared score is the sum of the two constant log probabilities.
    assert_allclose([score for _, score in family.covering()], -math.log(6), atol=1e-10, rtol=0.0)


@pytest.mark.method_unit("aj11")
def test_linkage_adds_the_means_of_active_edges_into_each_block():
    first = np.log(np.array([[0.8, 0.2], [0.3, 0.7]]))
    second = np.log(np.array([[0.6, 0.4], [0.1, 0.9]]))
    skip = np.log(np.array([[0.55, 0.45], [0.99, 0.01]]))
    transitions = Transitions(np.array([2, 2, 2]), ((first, second), (skip,)))
    path = (1, 0, 1)
    # Mirror-symmetric B-168 edge weight w(u, v) = 0.5 * (1/deg_in(v) + 1/deg_out(u)):
    # gap 2 on 3 blocks has deg_out=(2,1,0), deg_in=(0,1,2) -> weights (0->1: 0.75, 1->2: 0.75, 0->2: 0.5).
    expected_gap2 = 0.75 * math.log(0.3) + 0.75 * math.log(0.4) + 0.5 * math.log(0.01)
    assert_allclose(path_linkage(transitions, 2)(path), expected_gap2, atol=1e-10, rtol=1e-9)
    assert_allclose(path_linkage(transitions, 1)(path), math.log(0.3 * 0.4), atol=1e-10, rtol=1e-9)
    # Chromosome reversal with transposed transition matrices yields the exact same path linkage.
    rev_transitions = Transitions(np.array([2, 2, 2]), ((second.T, first.T), (skip.T,)))
    assert_allclose(path_linkage(rev_transitions, 2)(path[::-1]), expected_gap2, atol=1e-10, rtol=1e-9)
