"""v4.51.0 regression tests for science/discovery fixes (BH02-01, BH02-02, BH02-03)."""

from __future__ import annotations

import _discovery_builders as B
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.discovery import moves, search
from haplotype_reconstruction.science.discovery.fixed_k.assign import assign
from haplotype_reconstruction.science.discovery.fixed_k.workspace import FixedKWorkspace
from haplotype_reconstruction.science.discovery.panel import FixedKSolution
from haplotype_reconstruction.science.discovery.parameters import (
    DiscoveryParameters,
    FixedKModelParameters,
    SearchParameters,
)
from haplotype_reconstruction.science.discovery.presentation import block_presentation
from haplotype_reconstruction.science.discovery.run import BlockEvidence, discover_block

TOL = dict(rtol=1e-9, atol=1e-10)


def test_bh02_01_data_births_clamps_negative_unknown_entry():
    """BH02-01: when unknown_entry(parent_k) < 0 (high unknown_mass), data_births uses clamped
    2 * max(0, unknown_entry) matching fixed_k/assign.py, keeping all-unknown excess exact."""
    n_samples, length = 10, 12
    # Construct simple homozygous-REF block where sample 0..3 are hom-ALT (unexplained by 1 hom-REF founder)
    # and high unknown_copy_mass = 0.7 > 1 / (1 + 1) = 0.5 forces unknown_entry(1) < 0.
    gl = np.broadcast_to(np.array([0.99, 0.008, 0.002], dtype=np.float64), (n_samples, length, 3)).copy()
    gl[:4, :, :] = np.array([0.002, 0.008, 0.99], dtype=np.float64)
    obs = np.ones((n_samples, length), dtype=np.bool_)
    cohort = np.broadcast_to(np.array([0.5, 0.5], dtype=np.float64), (n_samples, length, 2)).copy()
    ws = FixedKWorkspace(
        gl, obs, FixedKModelParameters(), bin_reset=1e-4, cohort=cohort, unknown_copy_mass=0.7
    )
    u_entry = ws.unknown_entry(1)
    assert u_entry < 0.0

    # Fit k=1 hom-REF panel: unexplained samples take the all-unknown path with cost ww_total_cost + 0 (clamped).
    h1 = np.zeros((1, length), dtype=np.int64)
    assignments, cost, unknown_slots, bin_rle = assign(ws, h1, with_bins=True)
    expected_unknown_path = ws.ww_total_cost + 2.0 * max(0.0, u_entry)
    # Unexplained samples 0..3 must match ww_total_cost (0 entry penalty, NOT negative 2*u_entry).
    assert_allclose(cost[:4], expected_unknown_path[:4], **TOL)

    # Verify data_births runs cleanly and groups all-unknown samples into one tied class (exact parity with clamped cost).
    sol = FixedKSolution(
        haplotypes=h1,
        assignments=assignments,
        per_sample_cost=cost,
        unknown_slots=unknown_slots,
        iterations=1,
        nll=float(cost.sum()),
        fixed_point=True,
        key=h1.astype(np.int8).tobytes(),
        bin_assignments=bin_rle,
    )
    growth = moves.growth_inputs(gl, obs)
    # Spy on data_birth_order to verify the excess vector passed by data_births snapped unexplained samples 0..3
    # to the clamped unknown_excess (ww_total_cost + 2 * max(0, u_entry) - oracle), NOT negative 2 * u_entry.
    seen_excess: list[np.ndarray] = []
    orig_order = moves.data_birth_order

    def spy_order(excess, *args, **kwargs):
        seen_excess.append(excess.copy())
        return orig_order(excess, *args, **kwargs)

    moves.data_birth_order = spy_order
    try:
        births = moves.data_births(ws, sol, growth, max_iterations=10, search=SearchParameters())
    finally:
        moves.data_birth_order = orig_order
    assert births.children
    assert seen_excess
    expected_excess = np.maximum(expected_unknown_path - growth.oracle_nll, 0.0)
    assert_allclose(seen_excess[0][:4], expected_excess[:4], **TOL)


def test_bh02_02_block_presentation_palindromic_gl_asymmetric_intervals_and_cohort():
    """BH02-02: block_presentation breaks site-direction ties on intervals then cohort on palindromic-GL blocks,
    preserving exact mirror invariance in discover_block."""
    sim = B.simulate_block(45202, n=12, length=8, k=2, depth=2.0)
    # Make GL and observed exact site palindromes: site j == site L-1-j.
    half = sim.likelihoods.shape[1] // 2
    gl = np.concatenate([sim.likelihoods[:, :half], sim.likelihoods[:, :half][:, ::-1]], axis=1).copy()
    obs = np.concatenate([sim.observed[:, :half], sim.observed[:, :half][:, ::-1]], axis=1).copy()
    # Symmetric cohort first, asymmetric intervals.
    rng = np.random.default_rng(45202)
    coh_half = B.random_cohort(rng, gl.shape[0], half)
    coh_sym = np.concatenate([coh_half, coh_half[:, ::-1]], axis=1).copy()
    intervals = np.array([1e-5, 2e-5, 3e-5, 4e-5, 8e-4, 9e-4, 1e-3], dtype=np.float64)

    # 1. Asymmetric intervals breaks the palindrome symmetrically.
    p_fwd = block_presentation(gl, obs, sample_ids=sim.sample_ids, intervals=intervals, cohort=coh_sym)
    p_rev = block_presentation(
        gl[:, ::-1], obs[:, ::-1], sample_ids=sim.sample_ids, intervals=intervals[::-1], cohort=coh_sym[:, ::-1]
    )
    assert p_fwd.reversed_sites != p_rev.reversed_sites
    l_f, o_f, c_f, i_f = p_fwd.present(gl, obs, coh_sym, intervals)
    l_r, o_r, c_r, i_r = p_rev.present(gl[:, ::-1], obs[:, ::-1], coh_sym[:, ::-1], intervals[::-1])
    assert_array_equal(l_f, l_r)  # exact by construction: pure reversal/exchange copy
    assert_array_equal(o_f, o_r)  # exact by construction: pure reversal copy
    assert_array_equal(c_f, c_r)  # exact by construction: pure reversal/exchange copy
    assert_array_equal(i_f, i_r)  # exact by construction: pure reversal copy

    # 2. Palindromic GL AND palindromic intervals, asymmetric cohort -> cohort breaks the tie symmetrically.
    iv_sym = np.array([1e-4, 2e-4, 3e-4, 5e-4, 3e-4, 2e-4, 1e-4], dtype=np.float64)
    coh_asym = coh_sym.copy()
    coh_asym[0, 0, :] = [0.85, 0.05]
    coh_asym[0, -1, :] = [0.15, 0.55]
    pc_fwd = block_presentation(gl, obs, sample_ids=sim.sample_ids, intervals=iv_sym, cohort=coh_asym)
    pc_rev = block_presentation(
        gl[:, ::-1], obs[:, ::-1], sample_ids=sim.sample_ids, intervals=iv_sym[::-1], cohort=coh_asym[:, ::-1]
    )
    assert pc_fwd.reversed_sites != pc_rev.reversed_sites
    _, _, cc_f, _ = pc_fwd.present(gl, obs, coh_asym, iv_sym)
    _, _, cc_r, _ = pc_rev.present(gl[:, ::-1], obs[:, ::-1], coh_asym[:, ::-1], iv_sym[::-1])
    assert_array_equal(cc_f, cc_r)  # exact by construction: pure reversal/exchange copy

    # 3. End-to-end discover_block mirror invariance on the palindromic-GL, asymmetric-intervals block.
    cfg = DiscoveryParameters()
    pos = np.arange(gl.shape[1], dtype=np.int64) * 1000
    kept = np.ones(gl.shape[1], dtype=np.bool_)
    ev_fwd = BlockEvidence(0, 0, pos, kept, gl, obs, cohort=coh_sym, sample_ids=sim.sample_ids)
    ev_rev = BlockEvidence(0, 0, pos, kept, gl[:, ::-1].copy(), obs[:, ::-1].copy(), cohort=coh_sym[:, ::-1].copy(), sample_ids=sim.sample_ids)
    res_fwd = discover_block(ev_fwd, cfg, bin_reset=1e-4, intervals=intervals, outlier_rate=0.0, allele_misread=0.0)
    res_rev = discover_block(ev_rev, cfg, bin_reset=1e-4, intervals=intervals[::-1], outlier_rate=0.0, allele_misread=0.0)
    assert res_fwd is not None and res_rev is not None
    assert_array_equal(res_rev.calls, res_fwd.calls[:, ::-1])
    assert_array_equal(res_rev.latent, res_fwd.latent[:, ::-1])


def test_bh02_03_archive_add_keeps_beam_classes_synced_when_replacing_and_losing_to_twin():
    """BH02-03: _Archive.add marks touched[k] when removing previous even if the replacement then loses to a twin."""
    length = 6
    # Build a minimal workspace where two distinct panels share the exact same known_key (science key)
    # because site 0 is unobserved (all rows agree on observed sites 1..5).
    gl = np.broadcast_to(np.array([0.98, 0.015, 0.005], dtype=np.float64), (4, length, 3)).copy()
    obs = np.ones((4, length), dtype=np.bool_)
    obs[:, 0] = False  # site 0 unobserved -> panel A and panel B differing only at site 0 share known_key
    ws = FixedKWorkspace(
        gl, obs, FixedKModelParameters(), bin_reset=1e-4, unknown_copy_mass=0.05
    )

    from haplotype_reconstruction.core.ties import TieCounter

    arch = search._Archive(width=8, quanta=ws.quanta, content=lambda p: p.key, counter=TieCounter(), observed=obs, reverse=False)
    h_a = np.array([[0, 0, 0, 0, 0, 0]], dtype=np.int64)  # key smaller
    h_b = np.array([[1, 0, 0, 0, 0, 0]], dtype=np.int64)  # key larger, same known_key
    h_c = np.array([[0, 1, 0, 0, 0, 0]], dtype=np.int64)  # distinct known_key
    asgn_a = assign(ws, h_a, with_bins=True)
    asgn_b = assign(ws, h_b, with_bins=True)
    asgn_c = assign(ws, h_c, with_bins=True)

    def _sol(h, nll, asgn):
        assignments, cost, unknown_slots, bin_rle = asgn
        return FixedKSolution(
            haplotypes=h,
            assignments=assignments,
            per_sample_cost=cost,
            unknown_slots=unknown_slots,
            iterations=1,
            nll=float(nll),
            fixed_point=True,
            key=h.astype(np.int8).tobytes(),
            bin_assignments=bin_rle,
        )

    # Step 1: seed archive with B (worse NLL) and C (distinct science) so beams[1] has 2 entries.
    s_b_old = _sol(h_b, 100.0, asgn_b)
    s_c = _sol(h_c, 90.0, asgn_c)
    arch.add([s_b_old, s_c])
    assert len(arch.beams[1]) == 2 and len(arch.beam_classes[1]) == 2

    # Step 2: add A (preferred twin of B at NLL=50) AND an improved B (NLL=80 < 100 - quantum) in one batch,
    # or first add A with a different cached science, then force B to be removed and lose to A:
    # Add A (NLL=50) while B_old has a stale/different science key so both are in beams[1] before step 3.
    arch.science[s_b_old.key] = b"stale_science_key"
    s_a = _sol(h_a, 50.0, asgn_a)
    arch.add([s_a])
    assert len(arch.beams[1]) == 3 and len(arch.beam_classes[1]) == 3

    # Step 3: re-add B with improved NLL=80 (< 100 - quantum).
    # _Archive.add pops B_old (previous is not None), computes B's true known_key (matches twin A),
    # loses to A (80 > 50), and hits `continue` — touched[1] MUST still be marked so beam_classes[1] shrinks to 2!
    s_b_new = _sol(h_b, 80.0, asgn_b)
    arch.add([s_b_new])
    assert len(arch.beams[1]) == 2
    assert len(arch.beam_classes[1]) == len(arch.beams[1])
