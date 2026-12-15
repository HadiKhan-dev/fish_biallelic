"""FP13: released site axis, site bins, state alleles, skipped-component geometry, and site-specific wrong-allele reads.

Checks alignment of refit sites to evidence and painting bins, state-allele consensus and BACKGROUND=-1, fallback
geometry of skipped components, and the contig spike-and-slab site-error fit and likelihood adjustment."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.special import expit, logsumexp

from haplotype_reconstruction.contracts.painting import (
    ComponentPainting,
    LabelContinuity,
    Painting,
    PaintingBins,
    PaintingStates,
    PaintingTransitions,
)
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.contracts.phase import (
    PhaseBins,
    PhaseComponentInputs,
    PhaseMap,
    PhaseObservations,
    PhasePainting,
    PhaseRefit,
    PhaseStates,
    PhaseTransitions,
)
from haplotype_reconstruction.science.evidence.read_model.fit import fixed_model
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.phase.component import _release_sites, phase_contig
from haplotype_reconstruction.science.phase.inputs import _state_alleles
from haplotype_reconstruction.science.phase.painting_inputs import component_bin_edges
from haplotype_reconstruction.science.phase.parameters import EMPTY_COMPONENT_BIN_SITES, PhaseParameters
from haplotype_reconstruction.science.phase.site_error import (
    _project,
    _score,
    adjust_likelihoods,
    fit_site_error,
    jeffreys_log_bf,
)
from haplotype_reconstruction.science.shared.observation import count_log_likelihoods, hom_log_likelihood, misread_matrix
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp13")


# ---------------------------------------------------------------------------- Part A: site axis, bins, state alleles
def test_state_alleles_requires_all_class_rows_called_and_agreeing_and_leaves_background_unknown():
    """A named state carries allele a iff every row in its class is called and equals a; BACKGROUND is always -1."""
    # Class 0 = (0,), Class 1 = (1, 2), BACKGROUND = state 2 (n_states = 3).
    panel_inf = np.array(
        [
            [0, 1, -1, 0],  # row 0
            [0, 1, 1, -1],  # row 1
            [0, 0, 1, 1],   # row 2
        ],
        dtype=np.int8,
    )
    pos = np.array([100, 200, 300, 400], dtype=np.int64)
    states = PhaseStates(pos, np.zeros((2, 4), dtype=np.int8), ((0,), (1, 2)), np.full(4, 0.5), 3)
    got = _state_alleles(states, panel_inf, 3)
    expected = np.array(
        [
            [0, 1, -1, 0],   # singleton class (0,)
            [0, -1, 1, -1],  # pooled class (1, 2): site 1 disagrees, site 3 has -1
            [-1, -1, -1, -1],  # BACKGROUND
        ],
        dtype=np.int8,
    )
    np.testing.assert_array_equal(got, expected)


def test_release_sites_keeps_only_refit_sites_inside_painting_bins(rng):
    """Evidence sites outside refit positions or outside painting bin edges are excluded from release."""
    inputs, _ = fb.component(rng, K=3, bins=3, sites_per_bin=4)
    # Full evidence positions: 1000..12000 (12 sites).
    # Restrict painting bin edges to cover only sites 2..9 ([3000, 10001)), and drop site index 5 from refit.
    obs_pos = inputs.observations.positions
    refit_keep = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11], dtype=np.int64)
    new_refit = PhaseRefit(
        obs_pos[refit_keep],
        inputs.refit.inference[:, refit_keep],
        inputs.refit.prior_ones,
        inputs.refit.prior_called,
    )
    bin_edges = np.array([obs_pos[2], obs_pos[6], obs_pos[9] + 1], dtype=np.int64)  # 2 bins covering indices 2..9
    modified = dataclasses.replace(inputs, refit=new_refit)

    indices, site_bins, alleles, panel_cols = _release_sites(modified, bin_edges, 2)
    assert indices.tolist() == [2, 3, 4, 6, 7, 8, 9]
    assert site_bins.tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert alleles.shape == (inputs.painting.states.n_states, 7)
    # BACKGROUND row is all -1.
    np.testing.assert_array_equal(alleles[-1], -1)
    assert np.array_equal(new_refit.positions[panel_cols], obs_pos[indices])


def test_skipped_empty_component_retains_fallback_bin_geometry_and_chain_alignment(rng):
    """An unpainted/empty component keeps EMPTY_COMPONENT_BIN_SITES-site fallback bin geometry in phase_contig so
    downstream chain columns remain aligned."""
    comp1, _ = fb.component(rng, K=3, bins=3, sites_per_bin=4)
    N = len(comp1.observations.sample_ids)
    # Build component 0: empty painting (len(bins.edges) == 1), 150 sites before comp1.
    L0 = EMPTY_COMPONENT_BIN_SITES + 50
    pos0 = (np.arange(L0, dtype=np.int64) + 1) * 10
    panel0 = np.zeros((3, L0), dtype=np.int8)
    empty_painting = PhasePainting(
        PhaseStates(np.empty(0, dtype=np.int64), np.empty((3, 0), dtype=np.int8), ((0,), (1,), (2,)), np.empty(0), 4),
        PhaseBins(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0), np.array([pos0[0]], dtype=np.int64)),
        PhaseTransitions(np.empty(0), np.full(4, 0.25), 0.0),
        np.empty((0, 4), dtype=np.int32),
        np.zeros(N, dtype=bool),
        np.empty((N, 2, 0), dtype=np.int32),
        np.empty((N, 2, 0), dtype=np.int32),
        np.empty((N, 2, 0), dtype=np.uint8),
        np.empty((N, 2, 0), dtype=np.int32),
        ((),),
        None,
        0.005,
        -50.0,
        np.empty(0, dtype=np.int64),
        sample_ids=comp1.observations.sample_ids,
        panel_inference=panel0,
    )
    fallback_edges = component_bin_edges(empty_painting, pos0)
    expected_edges = np.unique(np.r_[pos0[::EMPTY_COMPONENT_BIN_SITES], pos0[-1] + 1])
    np.testing.assert_array_equal(fallback_edges, expected_edges)
    assert len(fallback_edges) == 3  # 2 fallback bins for 150 sites

    # Shift comp1 positions strictly after pos0.
    shift = int(pos0[-1]) + 1000
    pos1 = comp1.observations.positions + shift
    obs1 = dataclasses.replace(
        comp1.observations, positions=pos1, absolute_site_indices=L0 + comp1.observations.absolute_site_indices
    )
    p1 = dataclasses.replace(
        comp1.painting,
        states=dataclasses.replace(comp1.painting.states, positions=comp1.painting.states.positions + shift),
        bins=dataclasses.replace(
            comp1.painting.bins,
            centers=comp1.painting.bins.centers + shift,
            edges=comp1.painting.bins.edges + shift,
        ),
    )
    r1 = dataclasses.replace(comp1.refit, positions=comp1.refit.positions + shift)
    comp1_shifted = dataclasses.replace(comp1, component=1, observations=obs1, painting=p1, refit=r1)

    comp0 = PhaseComponentInputs(
        comp1.contig,
        0,
        PhaseObservations(
            comp1.observations.sample_ids, pos0, np.arange(L0, dtype=np.int64),
            np.full((N, L0, 3), 1.0 / 3.0), np.zeros((N, L0), dtype=bool),
            np.zeros(N, dtype=bool), np.full((N, L0, 2), 0.25),
        ),
        empty_painting,
        PhaseRefit(pos0, panel0, 0, int(panel0.size)),
        comp1.pedigree,
        PhaseMap(np.empty(0), ()),
    )

    all_pos = np.concatenate([pos0, pos1])
    phased = phase_contig(
        comp1.contig, comp1.observations.sample_ids, all_pos, (comp0, comp1_shifted), PhaseParameters(), comp1.pedigree
    )
    # Fallback component has 2 bins, comp1 has 3 bins -> 5 total chain columns.
    assert phased.chain_source.shape == (len(comp1.pedigree.parents), 5)
    np.testing.assert_array_equal(phased.component_bin_edges(0), expected_edges)
    np.testing.assert_array_equal(phased.chain_source[:, :2], -1)
    np.testing.assert_array_equal(phased.chain_support[:, :2], 0.0)
    assert phased.chain_reset[:, 0].all()
    assert phased.chain_reset[:, 2].all()  # component 1 start also resets
    # Sites of skipped component remain uncalled.
    np.testing.assert_array_equal(phased.calls[:, :L0, :], -1)


# ---------------------------------------------------------------------------- Part B: site-specific wrong-allele reads
def _minimal_painting_for_site_error(sample_ids, positions, panel_released, labels, *, eps=0.005, allele_misread=0.0):
    """Construct a genuine Painting record with one component (schema 3+ pair_states/pair_masses) for site_error tests."""
    N, _, B = labels.shape
    K, L = panel_released.shape
    S = K + 1
    edges = np.linspace(positions[0], positions[-1] + 1, B + 1, dtype=np.int64)
    starts = np.searchsorted(positions, edges[:-1])
    stops = np.searchsorted(positions, edges[1:])
    centers = (edges[:-1] + edges[1:]) / 2.0
    panel = ComponentPanel(
        index=0, start=0, stop=1, positions=positions, released=panel_released, inference=panel_released,
        kept=np.ones(L, dtype=bool), alt_probability=np.where(panel_released == 1, 1.0, 0.0),
        support=np.ones((K, L), dtype=np.float64), atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([0], dtype=np.int64), rows=np.arange(K, dtype=np.int32)[:, None],
    )
    pair_states = np.ascontiguousarray(labels.transpose(0, 2, 1)[:, :, None, :], dtype=np.uint8)
    pair_masses = np.ones((N, B, 1), dtype=np.float32)
    comp = ComponentPainting(
        panel=panel,
        states=PaintingStates(np.arange(L, dtype=np.int64), positions, panel_released, tuple((r,) for r in range(K)), np.full(L, 0.5)),
        bins=PaintingBins(starts, stops, centers, edges, np.arange(B, dtype=np.int64)),
        transitions=PaintingTransitions(S, np.zeros(max(0, B - 1)), np.zeros(max(0, B - 1)), np.zeros(max(0, B - 1))),
        local_keys=np.tile(np.arange(S, dtype=np.int32), (B, 1)),
        eligible=np.ones(N, dtype=bool),
        labels=labels.astype(np.int32),
        classes=labels.astype(np.int32),
        status=np.full((N, 2, B), 2, dtype=np.uint8),
        direct=np.ones((N, 2, B), dtype=bool),
        member_ids=np.ones((N, 2, B), dtype=np.int32),
        member_sets=((), (0,)),
        switch_counts=np.zeros(N, dtype=np.int64),
        pair_states=pair_states,
        pair_masses=pair_masses,
    )
    lc = LabelContinuity(False, "no_move", 0, K, None, None, None, 0, (), None)
    return Painting("chrT", tuple(sample_ids), (comp,), (lc,), PaintingParameters(), eps, 1.0, 1.0, allele_misread=allele_misread)


def test_site_error_score_and_fit_match_reference_and_jeffreys_gate():
    """Verify _score against independent NumPy formula, exclusion of heterozygotes/zero-depth/ineligible libraries,
    and parameter-free 1D Jeffreys log-BF acceptance/rejection on clean vs recurrent wrong-allele sites."""
    N, L = 12, 10
    sample_ids = tuple(f"s{i}" for i in range(N))
    positions = (np.arange(L, dtype=np.int64) + 1) * 100
    # Founder 0 = all REF (0), Founder 1 = all ALT (1).
    panel = np.vstack([np.zeros(L, dtype=np.int8), np.ones(L, dtype=np.int8)])
    # Samples 0..7 painted HOM_REF (0, 0), sample 8 painted HET (0, 1), samples 9..11 painted HOM_ALT (1, 1).
    labels = np.zeros((N, 2, 1), dtype=np.int32)
    labels[8, :, 0] = [0, 1]
    labels[9:, :, 0] = [1, 1]

    painting = _minimal_painting_for_site_error(sample_ids, positions, panel, labels, eps=0.005)
    weights, redraw = _project(painting, positions)
    # Exact: the top pairs are point masses on the painted dosage (0/1 by construction).
    assert np.all(weights[:8] == [1.0, 0.0, 0.0])
    assert np.all(weights[8] == [0.0, 1.0, 0.0])
    assert np.all(weights[9:] == [0.0, 0.0, 1.0])
    # Exact: _project returns scalar robustness_epsilon directly without allocating [N, L] pair_error (A29-S01).
    assert redraw == 0.005

    cohort = np.full((N, L, 2), 0.25, dtype=np.float64)
    eligible = np.ones(N, dtype=bool)
    eligible[7] = False  # excluded/contaminated library supplies no evidence
    read_model = fixed_model(0.002, N)
    params = PhaseParameters()

    # Clean counts: no wrong-allele excess -> Jeffreys marginal log-BF must reject slab (prevalence == 0, gain <= 0).
    clean_counts = np.zeros((N, L, 2), dtype=np.int32)
    clean_counts[:8, :, 0] = 30
    clean_counts[8, :, :] = 15
    clean_counts[9:, :, 1] = 30
    clean_fit = fit_site_error(painting, positions, clean_counts, cohort, eligible, read_model, params, map)
    assert clean_fit.prevalence == 0.0
    assert clean_fit.gain <= 0.0
    assert np.all(clean_fit.direction == -1)
    np.testing.assert_array_equal(clean_fit.rate, 0.0)

    # Inject strong recurrent wrong-allele reads at site 2 in HOM_REF samples (5 ALT / 35 REF each -> ~12.5% wrong reads)
    # and at site 5 in HOM_ALT samples (5 REF / 35 ALT each).
    # Also put extreme wrong reads in ineligible sample 7 and heterozygous sample 8 at site 0: must NOT trigger site 0!
    counts = clean_counts.copy()
    counts[:7, 2, 0] = 35
    counts[:7, 2, 1] = 5
    counts[9:, 5, 0] = 5
    counts[9:, 5, 1] = 35
    counts[7, 0, 0] = 5   # ineligible sample 7 at site 0
    counts[7, 0, 1] = 25
    counts[8, 0, 0] = 3   # het sample 8 at site 0
    counts[8, 0, 1] = 27
    counts[0, 3, :] = 0   # zero-depth cell contributes nothing

    fit = fit_site_error(painting, positions, counts, cohort, eligible, read_model, params, map)
    assert fit.prevalence > 0.0
    assert fit.gain > 0.0
    assert fit.direction[2] == 0  # HOM_REF excess
    assert fit.direction[5] == 2  # HOM_ALT excess
    assert fit.direction[0] == -1  # ineligible + het samples did not affect site 0
    assert 0.05 < fit.rate[2] <= 0.125
    assert 0.05 < fit.rate[5] <= 0.125

    # Worker order independence (reversed_map).
    fit_rev = fit_site_error(painting, positions, counts, cohort, eligible, read_model, params, fb.reversed_map)
    np.testing.assert_array_equal(fit_rev.direction, fit.direction)
    # Tolerance: identical per-site scores across worker orderings agree to float64 precision.
    np.testing.assert_allclose(fit_rev.rate, fit.rate, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(fit_rev.prevalence, fit.prevalence, rtol=1e-9, atol=1e-10)


def test_site_error_score_and_adjust_likelihoods_match_closed_form():
    """Verify _score against independent per-cell computation and verify adjust_likelihoods modifies only the
    selected homozygote column using e + (1 - 2e)h while skipping zero-depth sites."""
    error = np.array([0.005, 0.01])
    balance = np.array([0.5, 0.48])
    inverse = 0.0
    ref = np.array([[20, 0], [18, 25]], dtype=np.int64)
    alt = np.array([[4, 0], [2, 0]], dtype=np.int64)
    painted = np.array([[0, 0], [0, 2]], dtype=np.int8)
    redraw = np.array([[0.01, 0.01], [0.02, 0.02]])
    cohort = np.full((2, 2, 3), 1.0 / 3.0)
    eligible = np.array([True, True])
    rates = np.array([2.0**-6, 2.0**-4])
    d_mis = 0.005

    weights = np.stack([painted == value for value in range(3)], axis=2).astype(np.float64)
    got = _score(ref, alt, error, balance, inverse, weights, redraw, cohort, eligible, rates, allele_misread=d_mis)

    # Independent reference
    raw = count_log_likelihoods(ref, alt, error, balance, inverse)
    M = misread_matrix(d_mis)
    exp_scores = np.zeros((2, 2, 2))
    for i in range(2):
        for j in range(2):
            if painted[i, j] not in (0, 2) or (ref[i, j] == 0 and alt[i, j] == 0):
                continue
            clean = M[painted[i, j]]
            prior = redraw[i, j] * cohort[i, j] + (1.0 - redraw[i, j]) * clean
            joint = raw[i, j] + np.log(prior)
            base = float(logsumexp(joint))
            for side in (0, 1):
                g = 2 * side
                minor, major = (alt[i, j], ref[i, j]) if side == 0 else (ref[i, j], alt[i, j])
                for step, h in enumerate(rates):
                    e_eff = error[i] + (1.0 - 2.0 * error[i]) * h
                    adj = float(hom_log_likelihood(minor, major, e_eff))
                    alt_joint = joint.copy()
                    alt_joint[g] = math.log(prior[g]) + adj
                    exp_scores[j, side, step] += float(logsumexp(alt_joint)) - base

    # Tolerance: equivalent logsumexp orderings in float64 agree to ~1e-13.
    np.testing.assert_allclose(got, exp_scores, rtol=1e-9, atol=1e-10)

    # Test adjust_likelihoods on 3 sites: site 0 covered dir=0, site 1 zero-depth (untouched), site 2 covered dir=2.
    out = np.full((3, 3), 1.0 / 3.0, dtype=np.float32)
    counts_1 = np.array([[20, 4], [0, 0], [3, 22]], dtype=np.int32)
    direction = np.array([0, 0, 2], dtype=np.int8)
    rate = np.array([0.1, 0.1, 0.08], dtype=np.float64)
    adjust_likelihoods(out, counts_1, np.array([0, 1, 2], dtype=np.int64), direction, rate, 0.01, 0.5, 0.0)

    # Zero-depth site 1 is untouched.
    np.testing.assert_array_equal(out[1], np.full(3, 1.0 / 3.0, dtype=np.float32))
    # Covered sites sum to 1 and preserve ratio of the two unmodified genotype columns.
    raw0 = count_log_likelihoods(np.array([[20, 3]]), np.array([[4, 22]]), np.array([0.01]), np.array([0.5]), 0.0)[0]
    for row_idx, raw_idx, hom_col, minor, major, h in ((0, 0, 0, 4, 20, 0.1), (2, 1, 2, 3, 22, 0.08)):
        logs = raw0[raw_idx].copy()
        e_eff = 0.01 + (1.0 - 0.02) * h
        logs[hom_col] = hom_log_likelihood(minor, major, e_eff)
        expected_gl = np.exp(logs - logsumexp(logs)).astype(np.float32)
        # Tolerance: float32 storage precision (~1e-6).
        np.testing.assert_allclose(out[row_idx], expected_gl, rtol=1e-6, atol=1e-6)


def test_site_error_hypotheses_are_scored_under_the_consumers_loss_law():
    """At a site with an ALT-loss rate (refit fr09) both site-error hypotheses pass the same channel the phase applies
    to the rewritten likelihoods: an independent enumeration of the marginal likelihood ratio; rate 0 keeps the clean
    formula exactly (unrated sites unchanged)."""
    from haplotype_reconstruction.science.phase.site_error import _score

    rng = np.random.default_rng(21)
    samples, sites = 6, 3
    ref = rng.integers(3, 12, (samples, sites))
    alt = rng.integers(0, 4, (samples, sites))
    error = np.full(samples, 0.01)
    balance = np.full(samples, 0.48)
    painted = rng.choice([0, 2], (samples, sites))
    redraw = np.full((samples, sites), 0.02)
    cohort = rng.dirichlet(np.ones(3), (samples, sites))
    eligible = np.ones(samples, bool)
    rates = np.array([0.02, 0.1])
    miss = np.array([0.0, 0.8, 0.4])
    weights = np.stack([painted == value for value in range(3)], axis=2).astype(np.float64)
    clean = _score(ref, alt, error, balance, 0.0, weights, redraw, cohort, eligible, rates, 0.002)
    lossy = _score(ref, alt, error, balance, 0.0, weights, redraw, cohort, eligible, rates, 0.002, miss, 0.0)
    np.testing.assert_array_equal(lossy[0], clean[0])        # exact: the unrated site takes the clean path
    raw = count_log_likelihoods(ref, alt, error, balance, 0.0)
    prior = redraw[:, :, None] * cohort + (1 - redraw[:, :, None]) * ((painted[:, :, None] == np.arange(3))
                                                                      @ misread_matrix(0.002))

    def channel(l, m):
        out = l.copy()
        out[..., 1] = (1 - m) * l[..., 1] + m * l[..., 0]
        return out

    for j in (1, 2):
        lik = np.exp(raw[:, j])
        base = np.log((channel(lik, miss[j]) * prior[:, j]).sum(1))
        for side, (minor, major) in enumerate(((alt[:, j], ref[:, j]), (ref[:, j], alt[:, j]))):
            for step, rate in enumerate(rates):
                rewritten = lik.copy()
                rewritten[:, 2 * side] = np.exp(hom_log_likelihood(minor, major, error + (1 - 2 * error) * rate))
                expected = (np.log((channel(rewritten, miss[j]) * prior[:, j]).sum(1)) - base).sum()
                np.testing.assert_allclose(lossy[j, side, step], expected, rtol=1e-9, atol=1e-10)
    assert not np.allclose(lossy[1], clean[1], rtol=1e-6, atol=1e-6)  # the law matters at a rated site


def test_site_error_is_the_marginal_likelihood_ratio_over_the_label_posterior():
    """With the painting's label posterior a cell's painted dosage masses come from its stored top pairs (a pair with
    an unknown allele and the remainder have an unknown dosage), and its likelihood ratio is the marginal ratio
    (w_0 L1_0 + w_2 L1_2 + w_1 L0_1 + w_u L0_u) / (w_0 L0_0 + w_2 L0_2 + w_1 L0_1 + w_u L0_u): an independent
    enumeration in probability space. A cell whose reads a painted heterozygote explains far better than its painted
    homozygote gives the site error almost no support, unlike the mass-weighted ratio w_0 LR_0 + (1 - w_0)."""
    N, L = 2, 3
    positions = (np.arange(L, dtype=np.int64) + 1) * 100
    panel = np.array([[0, 0, 0], [1, 1, 1], [0, -1, 1]], dtype=np.int8)  # rows 0, 1, 2 (row 2 unknown at site 1)
    labels = np.zeros((N, 2, 1), dtype=np.int32)
    painting = _minimal_painting_for_site_error(tuple("ab"), positions, panel, labels, eps=0.004)
    comp = painting.components[0]
    states = np.zeros((N, 1, 3, 2), dtype=np.uint8)
    states[0, 0] = [(0, 0), (0, 1), (1, 2)]   # sample a: hom-REF 0.6, het 0.3, (1, 2) 0.05
    states[1, 0] = [(1, 1), (2, 2), (0, 2)]   # sample b: hom-ALT 0.5, (2, 2) 0.4, (0, 2) 0.05
    masses = np.array([[[0.6, 0.3, 0.05]], [[0.5, 0.4, 0.05]]], dtype=np.float32)
    painting = dataclasses.replace(
        painting, components=(dataclasses.replace(comp, pair_states=states, pair_masses=masses),))
    weights, redraw = _project(painting, positions)
    m = masses.astype(np.float64)
    # (1, 2) is dosage 1 at site 0 (row 2 REF), unknown at site 1, dosage 2 at site 2; (2, 2) is dosage 0, unknown, 2;
    # (0, 2) is dosage 0, unknown, 1.
    expected = np.array([
        [[m[0, 0, 0], m[0, 0, 1] + m[0, 0, 2], 0.0], [m[0, 0, 0], m[0, 0, 1], 0.0], [m[0, 0, 0], m[0, 0, 1], m[0, 0, 2]]],
        [[m[1, 0, 1] + m[1, 0, 2], 0.0, m[1, 0, 0]], [0.0, 0.0, m[1, 0, 0]], [0.0, m[1, 0, 2], m[1, 0, 0] + m[1, 0, 1]]],
    ])
    # Tolerance above float ULP/FMA/SIMD drift on float32 masses read as float64, well below weight scale.
    np.testing.assert_allclose(weights, expected, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(redraw, 0.004, rtol=1e-9, atol=1e-10)

    error = np.array([0.01, 0.01])
    ref = np.array([[8, 18, 1], [2, 0, 1]])
    alt = np.array([[5, 0, 20], [19, 0, 25]])
    cohort = np.tile([0.3, 0.4, 0.3], (N, L, 1))
    rates = np.array([2.0**-6, 2.0**-3])
    got = _score(ref, alt, error, np.array([0.5, 0.5]), 0.0, weights, redraw, cohort, np.ones(N, bool), rates)
    raw = count_log_likelihoods(ref, alt, error, np.array([0.5, 0.5]), 0.0)
    want = np.zeros((L, 2, 2))
    for i in range(N):
        for j in range(L):
            w = weights[i, j]
            if w[0] + w[2] == 0 or ref[i, j] + alt[i, j] == 0:
                continue
            lik = np.exp(raw[i, j])
            priors = [0.004 * cohort[i, j] + 0.996 * (np.arange(3) == d) for d in range(3)]
            rest = w[1] * priors[1] @ lik + (1 - w.sum()) * cohort[i, j] @ lik
            null = w[0] * priors[0] @ lik + w[2] * priors[2] @ lik + rest
            for side in (0, 1):
                minor, major = (alt[i, j], ref[i, j]) if side == 0 else (ref[i, j], alt[i, j])
                for step, h in enumerate(rates):
                    changed = lik.copy()
                    changed[2 * side] = np.exp(float(hom_log_likelihood(minor, major, 0.01 + 0.98 * h)))
                    alternative = w[0] * priors[0] @ changed + w[2] * priors[2] @ changed + rest
                    want[j, side, step] += np.log(alternative / null)
    # Tolerance: log-space evaluation against a direct probability-space enumeration, well above rounding.
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-10)

    # Sample a at site 0 reads 8 REF / 5 ALT: painted hom-REF 0.6, heterozygous 0.35. The heterozygote explains the
    # reads, so the hom-REF site error at rate 1/8 gains little (log ratio ~0.16); the mass-weighted ratio would give
    # it strong support (~3.7). Bounds with a wide margin.
    lik = np.exp(raw[0, 0])
    prior = 0.004 * cohort[0, 0] + 0.996 * (np.arange(3) == 0)
    changed = lik.copy()
    changed[0] = np.exp(float(hom_log_likelihood(alt[0, 0], ref[0, 0], 0.01 + 0.98 * rates[1])))
    weighted = np.log(0.6 * (prior @ changed) / (prior @ lik) + 0.4)
    single = got - _score(ref * np.array([[0], [1]]), alt * np.array([[0], [1]]), error, np.array([0.5, 0.5]), 0.0,
                          weights, redraw, cohort, np.ones(N, bool), rates)
    assert weighted > 3.0
    assert 0.0 < single[0, 0, 1] < 0.5


def test_site_error_jeffreys_log_bf_matches_scipy_quad_across_extremes():
    """Verify exact 1D Jeffreys marginal log Bayes factor quadrature against scipy.integrate.quad across
    L in {0, 1, 10, 1500, 300000} and pi_hat in {0, 1e-5, 1e-3, 0.01, 0.2, 0.99, 0.9999, 1.0}, plus extreme scales."""
    import warnings

    from scipy import integrate

    half_pi = 0.5 * math.pi

    def quad_reference(lb: np.ndarray) -> float:
        if lb.size == 0 or np.all(lb == 0.0):
            return 0.0
        vals, cnts = np.unique(lb, return_counts=True)

        def ell(th: float) -> float:
            if th > 0.25 * math.pi:
                phi = half_pi - th
                s, c = math.cos(phi), math.sin(phi)
            else:
                s, c = math.sin(th), math.cos(th)
            p, q = s * s, c * c
            acc = 0.0
            for v, cnt in zip(vals, cnts, strict=True):
                if v == 0.0:
                    continue
                if v < 0.0:
                    if p < 0.5:
                        t = math.log1p(p * math.expm1(v))
                    elif v > -700.0:
                        t = math.log(q + p * math.exp(v))
                    else:
                        lp = math.log(p) if p > 0.0 else -np.inf
                        lq = math.log(q) if q > 0.0 else -np.inf
                        t = float(np.logaddexp(lq, lp + v))
                elif q < 0.5:
                    t = v + math.log1p(q * math.expm1(-v))
                elif v < 700.0:
                    t = v + math.log(p + q * math.exp(-v))
                else:
                    lp = math.log(p) if p > 0.0 else -np.inf
                    lq = math.log(q) if q > 0.0 else -np.inf
                    t = float(np.logaddexp(lq, lp + v))
                acc += float(cnt) * t
            return acc

        # Locate mode on a fine grid + brent for quad breakpoints (never sharing solver code).
        from scipy.optimize import minimize_scalar

        grid = np.concatenate(([0.0], np.geomspace(1e-6, half_pi - 1e-6, 400), [half_pi]))
        best_i = int(np.argmax([ell(float(t)) for t in grid]))
        lo_g = float(grid[max(0, best_i - 1)])
        hi_g = float(grid[min(len(grid) - 1, best_i + 1)])
        res = minimize_scalar(lambda t: -ell(t), bounds=(lo_g, hi_g), method="bounded", options={"xatol": 1e-14})
        th_hat = float(res.x)
        l_hat = max(ell(0.0), ell(half_pi), ell(th_hat))
        bends = [math.atan(math.exp(-0.5 * float(v))) for v in vals if 2.0 < v < 60.0]
        bends += [half_pi - math.atan(math.exp(0.5 * float(v))) for v in vals if -60.0 < v < -2.0]
        pts = sorted(
            {
                0.0,
                half_pi,
                th_hat,
                *[b for b in bends if 0.0 < b < half_pi],
                *[
                    max(0.0, min(half_pi, th_hat + d))
                    for d in (-1e-1, -1e-2, -1e-3, -1e-4, 1e-4, 1e-3, 1e-2, 1e-1)
                ],
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
            integral = sum(
                integrate.quad(lambda t: math.exp(ell(t) - l_hat), a, b, epsabs=0.0, epsrel=1e-13, limit=200)[0]
                for a, b in zip(pts[:-1], pts[1:], strict=True)
                if b > a
            )
        return l_hat + math.log(integral * (2.0 / math.pi))

    # Empty & all-zero vectors must return exact 0.0.
    assert jeffreys_log_bf(np.empty(0, dtype=np.float64)) == 0.0
    assert jeffreys_log_bf(np.zeros(25, dtype=np.float64)) == 0.0

    cases: list[tuple[str, np.ndarray]] = []
    for L in (1, 10, 1500, 300_000):
        for pi_target in (0.0, 1e-5, 1e-3, 0.01, 0.2, 0.99, 0.9999, 1.0):
            k = int(round(L * pi_target))
            if 0.0 < pi_target < 1.0 and k == 0 and L >= 10:
                if L * pi_target >= 0.5:
                    k = 1
                else:
                    continue
            lb = np.full(L, -2.5, dtype=np.float64)
            if k > 0:
                lb[:k] = 25.0
            cases.append((f"L={L},pi={pi_target},k={k}", lb))

    # Extreme magnitudes, knife-edge boundary, and two-scale peak cases.
    cases.extend(
        [
            ("L=1,b=+1000", np.array([1000.0])),
            ("L=1,b=-1000", np.array([-1000.0])),
            ("L=2,b=[1000,-1000]", np.array([1000.0, -1000.0])),
            ("L=300k,1_site_b=15", np.concatenate(([15.0], np.full(299_999, -50.0)))),
            ("L=300k,1_site_b=12.6_knife", np.concatenate(([12.6], np.full(299_999, -10.0)))),
            ("L=300k,two_scale", np.concatenate(([1000.0, 15.0], np.full(299_998, -50.0)))),
        ]
    )

    for label, lb in cases:
        # Also verify read-only input buffer support.
        ro = lb.view()
        ro.flags.writeable = False
        got = jeffreys_log_bf(ro)
        ref = quad_reference(lb)
        # Tolerance: Gauss-Legendre quadrature vs scipy.integrate.quad (epsrel=1e-13); well below meaningful nats.
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, err_msg=label)

