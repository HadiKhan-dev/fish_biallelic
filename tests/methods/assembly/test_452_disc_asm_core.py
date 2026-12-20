"""v4.52.0 Discontinuity Smoothing unit tests for W2B-AsmCore (all 16 assigned IDs + orders.py parity).

Covers boundary continuity, exact known-truth agreement, 3-way symmetry (0/1 REF/ALT swap, founder-row
permutation, chromosome mirror), and backwards-compatible contracts across:
  - orders.py (W1A leader-anchored balls parity)
  - Tier-1: D05-01, D05-05, D05-06, D05-08, D05-11, D05-19, D05-24
  - Tier-2: D05-02, D05-03, D05-07, D05-10, D05-13, D05-14, D05-15, D05-18, D05-29
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.science.assembly import evidence, exchange, orders, parameters, prepared, site_viterbi
from haplotype_reconstruction.science.assembly.alleles import cavity, gap_refit, site_posterior as sp
from haplotype_reconstruction.science.assembly.hierarchy import batches
from haplotype_reconstruction.science.assembly.linker import em as linker_em, proxies as linker_proxies
from haplotype_reconstruction.science.assembly.parameters import LinkerParameters
from haplotype_reconstruction.science.assembly.refinement.objective import pair_code7, unordered_pairs
from haplotype_reconstruction.stages.assembly.read_memory import objective_site_weights

# Continuous float tolerances well above FMA/ULP/reduction-order drift and well below scientific scale (AGENTS.md §2.6).
RTOL = 1e-9
ATOL = 1e-10


@pytest.mark.method_unit("u14")
def test_orders_leader_anchored_balls_parity_with_core_ties():
    """W1A handoff parity: orders.path_class_order and _exchange_winner use leader-anchored balls matching core.ties."""
    q = 1e-3
    # 6 values spaced by 0.6*q: single-linkage would collapse all 6 into 1 class (span 3*q > q),
    # whereas leader-anchored balls partition cleanly with every class span <= q.
    vals = np.array([10.0, 10.0 - 0.6 * q, 10.0 - 1.2 * q, 10.0 - 1.8 * q, 10.0 - 2.4 * q, 10.0 - 3.0 * q], dtype=np.float64)
    paths = np.arange(len(vals), dtype=np.int64)[:, None]
    order, classes, wide, _gaps = orders.path_class_order(vals, paths, q, descending=True)
    assert wide == 0
    # Verify exact parity with core.ties.tie_classes
    ref = ties.tie_classes(vals, q, descending=True)
    assert_array_equal(classes, ref.classes)
    assert_array_equal(order, ref.order)
    # Every class has span <= q by construction
    for cid in np.unique(classes):
        members = vals[classes == cid]
        assert float(members.max() - members.min()) <= q + 1e-15
    # _exchange_winner uses leader-anchored ball (best - value <= q, wide=False)
    x_mat = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int64)
    pa = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
    pb = np.array([1, 2, 3, 2, 3, 3], dtype=np.int64)
    w_idx, w_tied, w_wide = orders._exchange_winner(vals, pa, pb, x_mat, 1, q, 0.0, False)
    assert not w_wide
    assert w_idx in (0, 1)
    assert w_tied == 2


@pytest.mark.method_unit("u01")
def test_d05_01_path_strength_continuous_interpolation_no_4x_cliff():
    """D05-01: path_strength bridges 4.0 <-> 1.0 continuously from stay mass without a 0-vs-1-cell 4x cliff."""
    # Exact bool compatibility preserved
    assert_allclose(parameters.path_strength(False), parameters.PATH_DIVISOR, rtol=RTOL, atol=ATOL)
    assert_allclose(parameters.path_strength(True), parameters.ASSEMBLY_PATH_DIVISOR, rtol=RTOL, atol=ATOL)
    # Continuous C^1 smoothstep across mean stay mass [0, 0.05]
    stays = np.linspace(0.0, 0.06, 61)
    ws = np.array([parameters.stay_correction_weight(float(s)) for s in stays])
    strengths = np.array([parameters.path_strength(float(w)) for w in ws])
    assert_allclose(strengths[0], 4.0, rtol=RTOL, atol=ATOL)
    assert_allclose(strengths[-1], 1.0, rtol=RTOL, atol=ATOL)
    # Monotonic non-increasing with bounded local step (no 4x jump at 0 -> tiny)
    assert np.all(np.diff(strengths) <= 1e-12)
    assert float(np.max(np.abs(np.diff(strengths)))) < 0.15


@pytest.mark.method_unit("u01")
def test_d05_05_and_d05_06_read_memory_smooth_hom_look_and_regularized_floors():
    """D05-05 & D05-06: smooth neighbor hom-look weighting, l1 -> 0 regularization, law floor, and spread weighting."""
    n, length = 1, 5
    cohort = np.full((n, length, 2), 0.25, dtype=np.float32)
    phi_l = np.full((n, length), 0.6, dtype=np.float32)
    phi_r = np.full((n, length), 0.6, dtype=np.float32)

    # D05-05: sweep middle site 2 smoothly across l1 == max(l0, l2) and verify neighbors 1 & 3 vary smoothly.
    nbr_vals = []
    for delta in np.linspace(-0.08, 0.08, 17):
        raw = np.zeros((n, length, 3), dtype=np.float64)
        raw[0, :, :] = [0.95, 0.04, 0.01]
        raw[0, 2, :] = [0.45 + delta, 0.45 - delta, 0.10]
        scoring = np.broadcast_to(np.array([2.5, 0.3, 0.05], dtype=np.float32), (n, length, 3)).copy()
        corr = np.zeros(n, dtype=np.int64)
        tot = np.zeros(n, dtype=np.float64)
        evidence._apply_read_memory(raw, cohort, phi_l, phi_r, 0.01, 0.0, scoring, corr, tot)
        nbr_vals.append(float(scoring[0, 1, 1]))
    max_step = float(np.max(np.abs(np.diff(nbr_vals))))
    assert max_step < 0.06, f"Discontinuous neighbor jump across l1 == best: {nbr_vals}"

    # D05-06a: sweep l1 -> 0+ smoothly at phi = 0.5 with finite output and zero cliff at l1 == 0.
    l1_out = []
    for l1_v in (1e-6, 1e-9, 1e-15, 1e-25, 0.0):
        raw = np.array([[[1.0, l1_v, 0.0]] * length], dtype=np.float64)
        scoring = np.broadcast_to(np.array([2.5, 0.3, 0.05], dtype=np.float32), (n, length, 3)).copy()
        corr = np.zeros(n, dtype=np.int64)
        tot = np.zeros(n, dtype=np.float64)
        evidence._apply_read_memory(raw, cohort, phi_l, phi_r, 0.01, 0.0, scoring, corr, tot)
        assert np.all(np.isfinite(scoring))
        l1_out.append(float(scoring[0, 2, 1]))
    # Monotonic convergence to the regularized limit at l1 = 0 (no sudden jump from ~1 to 0!)
    assert l1_out[0] >= l1_out[1] >= l1_out[2] >= l1_out[3] >= l1_out[4] - 1e-7
    assert abs(l1_out[3] - l1_out[4]) < 1e-6


@pytest.mark.method_unit("aj05")
def test_d05_08_proxy_selection_smooth_across_2000_and_zero_slope():
    """D05-08: proxy_from_usable has no 2000->2001 coldspot collapse and no Delta M = 0 -> 1e-12 slope cliff."""
    # Construct a chromosome with a 1200-site flat coldspot embedded inside 2000 vs 2001 usable sites.
    def _build_map_and_pos(n_sites: int, cold_slope: float):
        pos = np.arange(n_sites, dtype=np.int64) * 1000
        # 400 left active sites (0..0.04 M), 1200 coldspot sites (slope = cold_slope), rest right active sites
        m = np.empty(n_sites, dtype=np.float64)
        m[:400] = np.linspace(0.0, 0.04, 400)
        m[400:1600] = 0.04 + np.linspace(0.0, cold_slope, 1200)
        m[1600:] = m[1599] + np.linspace(1e-4, 0.04, n_sites - 1600)
        gmap = ChromosomeGeneticMap("c1", pos.astype(np.float64), m)
        return pos, gmap

    pos2000, gmap2000 = _build_map_and_pos(2000, 0.0)
    pos2001, gmap2001 = _build_map_and_pos(2001, 0.0)
    idx2000 = linker_proxies.proxy_from_usable(np.ones(2000, bool), 2000, positions=pos2000, genetic_map=gmap2000)
    idx2001 = linker_proxies.proxy_from_usable(np.ones(2001, bool), 2000, positions=pos2001, genetic_map=gmap2001)
    # No >1000-site coldspot collapse at 2000 -> 2001!
    assert abs(len(idx2000) - len(idx2001)) <= 2, f"2000->2001 proxy collapse: {len(idx2000)} vs {len(idx2001)}"

    # No slope 0.0 -> 1e-12 cliff on the 1200-site coldspot
    pos_tiny, gmap_tiny = _build_map_and_pos(2001, 1e-12)
    idx_tiny = linker_proxies.proxy_from_usable(np.ones(2001, bool), 2000, positions=pos_tiny, genetic_map=gmap_tiny)
    cold_0 = int(np.count_nonzero((idx2001 >= 400) & (idx2001 < 1600)))
    cold_tiny = int(np.count_nonzero((idx_tiny >= 400) & (idx_tiny < 1600)))
    assert abs(cold_0 - cold_tiny) <= 2, f"Delta M=0->1e-12 cliff: {cold_0} vs {cold_tiny}"

    # Exact chromosome-mirror symmetry on symmetric coordinates
    pos_sym = np.arange(2001, dtype=np.int64) * 1000
    m_half = np.concatenate([np.linspace(0.0, 0.04, 400), np.full(601, 0.04)])
    m_sym = np.concatenate([m_half, 0.08 - m_half[:-1][::-1]])
    gmap_sym = ChromosomeGeneticMap("c_sym", pos_sym.astype(np.float64), m_sym)
    idx_sym = linker_proxies.proxy_from_usable(np.ones(2001, bool), 2000, positions=pos_sym, genetic_map=gmap_sym)
    assert_array_equal(2000 - idx_sym[::-1], idx_sym)


@pytest.mark.method_unit("aj06")
def test_d05_19_linker_em_smooth_across_min_change_convergence():
    """D05-19: _fit_gap_with_history returns M(T) at convergence and tightens residual tol to avoid 0.001 jumps."""
    rng = np.random.default_rng(45219)
    n, k = 18, 3
    # Correlated diploid founder pair log-scores across two blocks (realistic linkage signal)
    base_l = rng.normal(-2.0, 0.3, size=(n, k, k))
    base_r = rng.normal(-2.0, 0.3, size=(n, k, k))
    for s in range(n):
        a = s % k
        b = (s // k) % k
        base_l[s, a, b] = base_l[s, b, a] = 2.0
        base_r[s, a, b] = base_r[s, b, a] = 2.0
    base_l = 0.5 * (base_l + np.swapaxes(base_l, 1, 2))
    base_r = 0.5 * (base_r + np.swapaxes(base_r, 1, 2))

    class _StubScan:
        def __init__(self, scores: np.ndarray):
            self._scores = np.ascontiguousarray(scores.reshape(scores.shape[0], -1), dtype=np.float64)

        def scan(self, priors=None, *, backward: bool = False, threads=None):
            if priors is None:
                return self._scores
            return np.ascontiguousarray(self._scores + priors, dtype=np.float64)

    cfg = LinkerParameters(min_change=0.001, max_iterations=50)
    ws = linker_em.LinkerWorkspace()
    t_vals = []
    for eps in np.linspace(-2e-3, 2e-3, 9):
        ll = base_l.copy()
        ll[0, 0, 1] += eps
        ll[0, 1, 0] += eps
        fwd, diag, _ = linker_em._fit_gap_with_history((_StubScan(ll), _StubScan(base_r)), [k, k], 1, cfg, ws)
        assert diag.converged
        assert diag.tolerance <= 1e-6 + 1e-12
        t_vals.append(fwd[0].copy())
    max_step = max(float(np.max(np.abs(t_vals[i + 1] - t_vals[i]))) for i in range(len(t_vals) - 1))
    assert max_step < 5e-4, f"EM residual threshold jump: max_step={max_step}"


@pytest.mark.method_unit("u09")
def test_d05_24_site_posterior_smooth_gl_spread_and_support():
    """D05-24: carried_mass varies smoothly across GL spread [0, 1e-6] and support varies continuously across 0.5."""
    k = 3
    w = np.zeros((2, k + 1, k + 1), dtype=np.float64)
    w[0, 0, 1] = 1.0
    w[1, 0, 2] = 0.55
    w[1, 1, 2] = 0.45
    obs = np.ones(2, dtype=np.bool_)
    coh = np.full((2, 2), 0.25, dtype=np.float64)
    cfg = sp.settings()

    # Sweep GL spread of sample 0 continuously across 1e-12 -> 1e-6 (no cliff at 1e-12!)
    masses = []
    for eps in (0.0, 1e-13, 1e-12, 1e-11, 2e-7, 5e-7, 1e-6, 1e-4):
        gl = np.array([[1.0 / 3.0 + eps, 1.0 / 3.0, 1.0 / 3.0 - eps], [0.9, 0.08, 0.02]], dtype=np.float64)
        _, _, mass, _, _, _, _ = sp.site_release_marginals(gl, obs, w, coh, cfg)
        masses.append(float(mass[1]))
    # Smooth progression from 0.45 (sample 1 only) to 1.45 (sample 0 + sample 1), zero jump at 1e-12!
    assert abs(masses[2] - masses[1]) < 1e-9
    assert all(masses[i] <= masses[i + 1] + 1e-12 for i in range(len(masses) - 1))
    assert masses[0] < 0.5 and masses[-1] > 1.4

    # Sweep sample 1's founder-0 weight across 0.5 + half_band (no ±1 integer jump in support!)
    supports = []
    gl_fix = np.array([[0.9, 0.08, 0.02]], dtype=np.float64)
    for w0 in np.linspace(0.49, 0.56, 15):
        ws = np.zeros((1, k + 1, k + 1), dtype=np.float64)
        ws[0, 0, 2] = w0
        ws[0, 1, 2] = 1.0 - w0
        _, sup, _, _, _, _, _ = sp.site_release_marginals(gl_fix, np.ones(1, bool), ws, coh[:1], cfg)
        supports.append(float(sup[0]))
    assert float(np.max(np.abs(np.diff(supports)))) < 0.25


@pytest.mark.method_unit("u11")
def test_d05_02_batches_continuous_effective_joint_and_break_healing():
    """D05-02: effective_joint filters float32 noise, ramps smoothly, and heals INSUFFICIENT_JOINT_SAMPLES dynamically."""
    n_s, n_sites = 10, 40
    ev = np.ones((n_s, n_sites, 3), dtype=np.float32)
    ev[:3, :, :] = [2.4, 0.4, 0.05]
    ev[4:, :, 0] = 1.0 + 1e-6  # float32 dust that old exact a!=b!=c counted as 6 informative samples!
    panels = [
        PreparedPanel(
            b, b * 20, np.arange(b * 20, (b + 1) * 20, dtype=np.int64) * 1000,
            np.ones(20, bool), np.zeros((2, 20), np.int8), np.zeros((2, 20), np.int8),
            np.full((2, 20), 0.005), np.full((2, 20), 5.0),
        )
        for b in range(2)
    ]
    comps = [FounderComponent(b, b + 1, np.array([[0], [1]], np.int32)) for b in range(2)]
    w_info = batches.informative_weights(comps, panels, ev, 2000)
    assert float(w_info[0, 4:].max()) < 1e-5
    assert_allclose(w_info[0, :3], 1.0, rtol=RTOL, atol=ATOL)

    # Dynamic healing: an old INSUFFICIENT_JOINT_SAMPLES break heals once 4 strong samples span the boundary,
    # while a non-joint explicit break reason stays permanently preserved!
    ev_strong = ev.copy()
    ev_strong[3, :, :] = [2.4, 0.4, 0.05]
    c_joint_brk = [
        FounderComponent(0, 1, np.array([[0], [1]], np.int32), break_after=batches.INSUFFICIENT_JOINT_SAMPLES),
        FounderComponent(1, 2, np.array([[0], [1]], np.int32), break_before=batches.INSUFFICIENT_JOINT_SAMPLES),
    ]
    p_healed = batches.partition(c_joint_brk, panels, ev_strong, batch_size=2, min_informative=4, max_sites=2000)
    assert p_healed.components[0].break_after is None
    assert p_healed.ranges == ((0, 2),)

    c_other_brk = [
        FounderComponent(0, 1, np.array([[0], [1]], np.int32), break_after="genetic_gap"),
        FounderComponent(1, 2, np.array([[0], [1]], np.int32), break_before="genetic_gap"),
    ]
    p_kept = batches.partition(c_other_brk, panels, ev_strong, batch_size=2, min_informative=4, max_sites=2000)
    assert p_kept.components[0].break_after == "genetic_gap"
    assert p_kept.ranges == ((0, 1), (1, 2))


@pytest.mark.method_unit("u03")
def test_d05_07_prepared_soft_certainty_and_weighted_read_memory():
    """D05-07: soft allele certainty and read-memory objective weights are C^1 smooth across release_level."""
    probs = np.linspace(0.75, 0.999, 500)[None, :]
    kept = np.ones(probs.shape[1], dtype=bool)
    cert = prepared.allele_certainty(probs, kept, 0.99)[0]
    # Overconfident 0.75..0.94 cells stay strictly at 0.0 (preserving prepared.py accuracy guard!)
    assert_allclose(cert[probs[0] <= 0.94], 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(cert[probs[0] >= 0.99], 1.0, rtol=RTOL, atol=ATOL)
    assert float(np.max(np.abs(np.diff(cert)))) < 0.16
    # Exact 0/1 REF/ALT swap equivariance
    soft_fwd = prepared.soft_alt_probability(probs, kept, 0.99)
    soft_rev = prepared.soft_alt_probability(1.0 - probs, kept, 0.99)
    assert_allclose(soft_fwd, 1.0 - soft_rev, rtol=RTOL, atol=ATOL)
    # objective_site_weights maps PreparedPanel smoothly across release_level
    panel = PreparedPanel(
        0, 0, np.arange(len(kept), dtype=np.int64) * 100, kept,
        prepared.read_alleles(probs, kept, 0.99), prepared.read_alleles(probs, kept, 0.99), probs, np.ones_like(probs),
    )
    ow = objective_site_weights((panel,), len(kept), release_level=0.99)
    assert_allclose(ow, cert, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("u10")
def test_d05_14_and_d05_15_boltzmann_mixture_and_subcube_match_exact_truth():
    """D05-14 & D05-15: Boltzmann mixture and adaptive top-exact_bits sub-cube match exact 2^12 posterior truth."""
    k = 12
    rows_gl, rows_w = [], []
    truth = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    for f in range(6):
        w = np.zeros((k + 1, k + 1))
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append([0.95, 0.04, 0.01] if truth[f] == 0 else [0.01, 0.04, 0.95])
    for u, v in ((6, 7), (7, 8), (8, 9), (6, 9)):
        w = np.zeros((k + 1, k + 1))
        w[u, v] = 1.0
        rows_w.append(w)
        rows_gl.append([0.005, 0.99, 0.005])
    w_br = np.zeros((k + 1, k + 1))
    w_br[5, 6] = 1.0
    rows_w.append(w_br)
    rows_gl.append([0.15, 0.70, 0.15])
    for f in (10, 11):
        w = np.zeros((k + 1, k + 1))
        w[f, f] = 1.0
        rows_w.append(w)
        rows_gl.append([0.65, 0.25, 0.10] if truth[f] == 0 else [0.10, 0.25, 0.65])
    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    obs = np.ones(len(gl), dtype=np.bool_)
    coh = np.full((len(gl), 2), 0.25, dtype=np.float64)

    cfg_exact = sp.settings().copy()
    cfg_exact[sp.SETTING_EXACT_BITS] = 12.0
    q_exact, *_ = sp.site_release_marginals(gl, obs, weights, coh, cfg_exact)
    q_def, *_ = sp.site_release_marginals(gl, obs, weights, coh, sp.settings())
    # Exact 2^12 posterior agreement (Boltzmann + sub-cube vs exact 4096-state enumeration; tolerance 1e-3 for ball approx)
    assert_allclose(q_def, q_exact, rtol=1e-3, atol=1e-3)
    # Exact 0/1 REF/ALT swap equivariance
    q_rev, *_ = sp.site_release_marginals(gl[:, ::-1].copy(), obs, weights, coh[:, ::-1].copy(), sp.settings())
    assert_allclose(q_def, 1.0 - q_rev, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("aj37")
def test_d05_03_d05_10_d05_11_gap_refit_smooth_scores_and_noise_tolerance():
    """D05-03, D05-10, D05-11: empirical-Bayes establishment weight, smooth unmasking score, and continuous rescue."""
    # D05-03: smooth C^1 ramp across established_carriers=1.8, exact 0 on foreign 1-carrier (<= 1.26), exact 1 at >= 1.89
    cms = np.linspace(1.0, 2.1, 23)
    ws = np.array([float(gap_refit._established_weight(np.array([[c, 0.0]]), np.array([[False, True]]), 1.8)[0]) for c in cms])
    assert_allclose(ws[cms <= 1.26], 0.0, rtol=RTOL, atol=ATOL)
    assert_allclose(ws[cms >= 1.89], 1.0, rtol=RTOL, atol=ATOL)
    assert float(np.max(np.abs(np.diff(ws)))) < 0.16

    # D05-10: _unmask_cell_scores is smooth across delta_own and stays negative when delta_mix > 0 (recombinant protection)
    dos = np.linspace(-15.0, 0.0, 16)
    sc_neg_mix = np.array([
        float(gap_refit._unmask_cell_scores(
            np.array([[d, 5.0]]), np.array([[-3.0, 5.0]]), np.array([[0.5, 2.5]]),
            np.array([[True, False]]), np.array([[True, False]]), math.log(1000.0), 0.25, 1.8
        )[0, 0])
        for d in dos
    ])
    assert sc_neg_mix[0] > 0.0 and sc_neg_mix[-1] < 0.0
    assert np.all(np.diff(sc_neg_mix) <= 1e-12)
    sc_pos_mix = float(gap_refit._unmask_cell_scores(
        np.array([[-50.0, 5.0]]), np.array([[2.0, 5.0]]), np.array([[0.5, 2.5]]),
        np.array([[True, False]]), np.array([[True, False]]), math.log(1000.0), 0.25, 1.8
    )[0, 0])
    assert sc_pos_mix < 0.0

    # D05-11: smooth rescue tolerates 1 noisy site (pos_flip_excess = 0.15) on a genuine hurt IBD block
    # while still blocking chimeric blocks (pos_flip_excess = 3.0), with zero RuntimeWarning!
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc_clean = float(gap_refit._rescue_log_odds_score(
            np.array([[6.0]]), np.array([[5.0]]), np.array([[5.0]]), np.array([[False]]),
            np.array([[25.0]]), np.array([[20.0]]), np.array([[0.15]]),
            np.array([[0.2]]), np.array([[-15.0]]), np.array([[-5.0]]),
            1.8, 1.0, math.log(1000.0), 0.20,
        )[0, 0])
        sc_chim = float(gap_refit._rescue_log_odds_score(
            np.array([[6.0]]), np.array([[5.0]]), np.array([[5.0]]), np.array([[False]]),
            np.array([[25.0]]), np.array([[20.0]]), np.array([[3.0]]),
            np.array([[0.2]]), np.array([[-15.0]]), np.array([[-5.0]]),
            1.8, 1.0, math.log(1000.0), 0.20,
        )[0, 0])
        # Non-hurt cell (hurt_sev == 0.0) must not emit exp overflow warnings
        sc_nonhurt = float(gap_refit._rescue_log_odds_score(
            np.array([[6.0]]), np.array([[5.0]]), np.array([[5.0]]), np.array([[False]]),
            np.array([[25.0]]), np.array([[20.0]]), np.array([[0.0]]),
            np.array([[5.0]]), np.array([[25.0]]), np.array([[20.0]]),
            1.8, 1.0, math.log(1000.0), 0.20,
        )[0, 0])
    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert sc_clean > 0.0 and sc_nonhurt > 0.0 and sc_chim < 0.0


@pytest.mark.method_unit("aj37")
def test_d05_13_and_d05_29_smooth_nondrop_partner_marg_and_expected_bg():
    """D05-13 & D05-29: smooth non_dropout_llr across 0.90, continuous partner tie marginalization, and E[bg | data]."""
    # D05-13c: non_dropout_llr varies C^1-smoothly across nondrop_posterior = 0.90
    gl_1 = np.array([[0.001, 0.998, 0.001]], dtype=np.float64)
    obs_1 = np.ones(1, dtype=np.bool_)
    mu_1 = np.zeros(1, dtype=np.bool_)
    orig_1 = np.array([0], dtype=np.int8)
    part_1 = np.array([0], dtype=np.int8)
    llrs = [
        gap_refit.non_dropout_llr(gl_1, obs_1, np.array([qv]), mu_1, orig_1, part_1, 0.90)
        for qv in np.linspace(0.85, 0.95, 11)
    ]
    assert float(np.max(np.abs(np.diff(llrs)))) < 0.35, f"Jump across q=0.90: {llrs}"

    # D05-13b & D05-13d: partner tie perturbation 0.50 +- 1e-4 produces tiny continuous LLR & zero call cliff
    k, length = 4, 12
    h_blk = np.zeros((k, length), dtype=np.int8)
    h_blk[1, :] = 1
    unm_blk = np.array([False, False, False, True], dtype=np.bool_)
    gl_blk = np.zeros((2, length, 3), dtype=np.float64)
    gl_blk[0, :, :] = [0.001, 0.998, 0.001]
    gl_blk[1, :, :] = [0.33, 0.34, 0.33]
    obs_blk = np.ones((2, length), dtype=np.bool_)
    q_blk = np.full((k, length), 0.5, dtype=np.float64)
    q_blk[3, :] = 0.999
    sh_blk = np.zeros((k, length), dtype=np.float64)
    mu_blk = np.zeros(length, dtype=np.bool_)
    cfg = sp.settings()
    nd_vals = []
    for eps in (-1e-4, 0.0, 1e-4):
        cav = np.zeros((2, k + 1, k + 1), dtype=np.float64)
        cav[0, 3, 0] = cav[0, 0, 3] = 0.25 + eps
        cav[0, 3, 1] = cav[0, 1, 3] = 0.25 - eps
        cav[1, 0, 1] = 1.0
        _, _, nd, cnt = gap_refit.single_carrier_block_calls(
            h_blk, unm_blk, gl_blk, obs_blk, cav, q_blk, sh_blk, mu_blk, cfg
        )
        nd_vals.append(float(nd[3]))
        assert int(cnt[3]) == 0
    assert float(np.max(np.abs(np.diff(nd_vals)))) < 1e-3

    # D05-29: expected_background_copies is C^infty smooth across [0, 2] with zero count_band cliff
    t_grid = np.linspace(0.0, 1.0, 11)
    cav_sweep = np.zeros((len(t_grid), 3, 3), dtype=np.float64)
    for idx, t in enumerate(t_grid):
        cav_sweep[idx, 0, 1] = 1.0 - t
        cav_sweep[idx, 0, 2] = 0.5 * t
        cav_sweep[idx, 2, 0] = 0.5 * t
    ebg = cavity.expected_background_copies(cav_sweep)
    assert_allclose(ebg, t_grid, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("refinement:rs01")
def test_d05_18_forward_backward_exact_parity_mirror_and_tie_immunity():
    """D05-18: forward_backward_sample_active matches exact dense reference across checkpoints,
    preserves exact mirror symmetry, and posterior_locked_partners resists 1-sample Viterbi tie flips."""
    rng = np.random.default_rng(45218)
    k, length = 4, 24
    haps = rng.integers(0, 2, size=(k, length), dtype=np.int16)
    ev = rng.uniform(0.05, 2.5, size=(1, length, 3)).astype(np.float32)
    haz = rng.uniform(0.005, 0.05, size=length).astype(np.float64)
    haz[0] = 0.0

    # Exact dense forward-backward reference over ordered pairs (K x K)
    first, second = unordered_pairs(k)
    pairs = len(first)
    em_mat = np.empty((length, k, k), dtype=np.float64)
    for f in range(length):
        e = np.empty(7, dtype=np.float64)
        site_viterbi.site_emissions(float(ev[0, f, 0]), float(ev[0, f, 1]), float(ev[0, f, 2]), True, e)
        em_lin = np.exp(e - e.max())
        for a in range(k):
            for b in range(k):
                em_mat[f, a, b] = em_lin[int(pair_code7(haps[a, f], haps[b, f]))]
    alpha = np.empty((length, k, k), dtype=np.float64)
    alpha[0] = em_mat[0] / em_mat[0].sum()
    for f in range(1, length):
        rho = -math.expm1(-haz[f])
        t1 = (1.0 - rho) * np.eye(k) + (rho / k) * np.ones((k, k))
        pred = t1 @ alpha[f - 1] @ t1.T
        alpha[f] = pred * em_mat[f]
        alpha[f] /= alpha[f].sum()
    beta = np.ones((length, k, k), dtype=np.float64) / (k * k)
    for f in range(length - 2, -1, -1):
        rho = -math.expm1(-haz[f + 1])
        t1 = (1.0 - rho) * np.eye(k) + (rho / k) * np.ones((k, k))
        beta[f] = t1 @ (beta[f + 1] * em_mat[f + 1]) @ t1.T
        beta[f] /= beta[f].sum()

    ref_p1 = np.empty(length, dtype=np.float64)
    for f in range(length):
        post_ord = alpha[f] * beta[f]
        post_ord /= post_ord.sum()
        unord = np.array([(1.0 if first[z] == second[z] else 2.0) * post_ord[first[z], second[z]] for z in range(pairs)])
        ref_p1[f] = float(unord.max())

    # Compare direct (step=256) and checkpointed (step=5) forward_backward_sample_active against exact reference
    active = np.arange(length, dtype=np.int32)
    step_rho = np.zeros(length, dtype=np.float64)
    step_rho[1:] = -np.expm1(-haz[1:])
    empty_c = np.empty(0, dtype=np.int64)
    empty_p = np.empty(0, dtype=np.bool_)
    for step in (256, 5):
        n_ckpt = 1 if length <= step else (length - 1) // step + 1
        ckpt = np.empty((n_ckpt, pairs), dtype=np.float64)
        seg = np.empty((length if length <= step else step, pairs), dtype=np.float64)
        t1_out = np.empty(length, dtype=np.int16)
        p1_out = np.empty(length, dtype=np.float32)
        t2_out = np.empty(length, dtype=np.int16)
        p2_out = np.empty(length, dtype=np.float32)
        h_ro = haps.copy(); h_ro.setflags(write=False)
        e_ro = ev.copy(); e_ro.setflags(write=False)
        site_viterbi.forward_backward_sample_active(
            h_ro, e_ro, 0, empty_c, False, empty_p, False, active, step_rho, length, step,
            ckpt, seg, t1_out, p1_out, t2_out, p2_out,
        )
        # float32 posterior output -> 1e-5 tolerance well above float32 rounding (1.2e-7) and well below scientific scale
        assert_allclose(p1_out.astype(np.float64), ref_p1, rtol=1e-5, atol=1e-5)

    # Exact chromosome-mirror symmetry of posterior_paint + posterior_locked_partners + tie immunity
    k_e, n_e, l_e = 4, 6, 40
    haps_e = np.zeros((k_e, l_e), dtype=np.int16)
    haps_e[1, :] = 1
    haps_e[2, :] = np.tile([0, 1], l_e // 2)
    haps_e[3, :] = np.tile([1, 0], l_e // 2)
    kept_e = np.ones(l_e, dtype=np.bool_)
    haz_e = np.full(l_e, 0.005, dtype=np.float64)
    haz_e[0] = 0.0
    ev_e = np.full((n_e, l_e, 3), 0.05, dtype=np.float32)
    for s in range(5):
        for f in range(l_e):
            g = int(haps_e[0, f] + (haps_e[1, f] if 10 <= f < 30 else haps_e[2, f]))
            ev_e[s, f, g] = 2.8
    ev_e[5, :, :] = 1.0
    ev_e[5, 19, :] = [1.5, 1.5, 0.1]

    locks = []
    for eps in (-1e-4, 0.0, 1e-4):
        ev_p = ev_e.copy()
        ev_p[5, 19, 0] += eps
        ev_p[5, 19, 1] -= eps
        st, p1, st2, p2 = exchange.posterior_paint(haps_e, ev_p, kept_e, haz_e)
        lock = exchange.posterior_locked_partners(st, p1, st2, p2, k_e, 1)
        locks.append(lock[0, 12:28].copy())
    assert_array_equal(locks[0], locks[1])
    assert_array_equal(locks[1], locks[2])
    assert np.all(locks[0] == 1)

    # Mirror symmetry check
    st_f, p1_f, st2_f, p2_f = exchange.posterior_paint(haps_e, ev_e, kept_e, haz_e)
    lk_f = exchange.posterior_locked_partners(st_f, p1_f, st2_f, p2_f, k_e, 1)
    haz_r = np.zeros_like(haz_e)
    haz_r[1:] = haz_e[1:][::-1]
    st_r, p1_r, st2_r, p2_r = exchange.posterior_paint(
        np.ascontiguousarray(haps_e[:, ::-1]), np.ascontiguousarray(ev_e[:, ::-1, :]), kept_e[::-1].copy(), haz_r
    )
    lk_r = exchange.posterior_locked_partners(st_r, p1_r, st2_r, p2_r, k_e, 1)
    assert_array_equal(lk_r[:, ::-1], lk_f)


@pytest.mark.method_unit("u10")
def test_f3_k18_frustrated_3clique_and_pinned_founder_swap_equivariant():
    """F3: uncovered-basin component-local radius-2 / soft-cube marginal + unpinned-core complement
    balls eliminate the 0.667 REF/ALT swap violation on K = 18 sites with a pinned hom founder,
    uncovered cliques, and a symmetric frustrated 3-clique of hets."""
    k = 18
    cfg = sp.settings()

    # Case 1: Exact METHOD_CORE_BALL reproducer (8-cycle + 6-cycle + frustrated 3-clique + pinned hom founder 17).
    # Previously corrupted q[14] to 0.83332 in both FWD and REV (|q_fwd - (1 - q_rev)| = 0.66663).
    rows_gl, rows_w = [], []
    for grp in (list(range(0, 8)), list(range(8, 14))):
        for idx in range(len(grp)):
            u, v = grp[idx], grp[(idx + 1) % len(grp)]
            w = np.zeros((k + 1, k + 1), dtype=np.float64)
            w[u, v] = 1.0
            rows_w.append(w)
            rows_gl.append([0.005, 0.99, 0.005])
    for u, v in ((14, 15), (15, 16), (14, 16)):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[u, v] = 1.0
        rows_w.append(w)
        rows_gl.append([0.005, 1.0, 0.005])
    w_pin = np.zeros((k + 1, k + 1), dtype=np.float64)
    w_pin[17, 17] = 1.0
    rows_w.append(w_pin)
    rows_gl.append([1.0, 1e-4, 1e-8])

    gl = np.ascontiguousarray(rows_gl, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    obs = np.ones(len(gl), dtype=np.bool_)
    coh = np.full((len(gl), 2), 0.25, dtype=np.float64)

    q_fwd, _, _, _, info_f, _, _ = sp.site_release_marginals(gl, obs, weights, coh, cfg)
    q_rev, _, _, _, info_r, _, _ = sp.site_release_marginals(
        np.ascontiguousarray(gl[:, ::-1]), obs, weights, np.ascontiguousarray(coh[:, ::-1]), cfg
    )
    assert info_f[sp.INFO_METHOD] == sp.METHOD_CORE_BALL
    assert_array_equal(info_f, info_r)
    # Strict < 1e-12 REF/ALT swap equivariance across all 18 founders (AGENTS.md §2.6: well above ULP drift).
    assert_allclose(q_fwd[:17], 0.5, rtol=RTOL, atol=ATOL)
    assert_allclose(q_rev[:17], 0.5, rtol=RTOL, atol=ATOL)
    assert float(np.max(np.abs(q_fwd - (1.0 - q_rev)))) < 1e-12

    # Case 2: Two pinned founders (16, 17) + 8-cycle + 5-hom-cycle + frustrated 3-clique (13, 14, 15).
    rows_gl2, rows_w2 = [], []
    for idx in range(8):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[idx, (idx + 1) % 8] = 1.0
        rows_w2.append(w)
        rows_gl2.append([0.005, 0.99, 0.005])
    for idx in range(5):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[8 + idx, 8 + ((idx + 1) % 5)] = 1.0
        rows_w2.append(w)
        rows_gl2.append([0.995, 0.01, 0.995])
    for u, v in ((13, 14), (14, 15), (13, 15)):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[u, v] = 1.0
        rows_w2.append(w)
        rows_gl2.append([0.005, 1.0, 0.005])
    for p in (16, 17):
        w = np.zeros((k + 1, k + 1), dtype=np.float64)
        w[p, p] = 1.0
        rows_w2.append(w)
        rows_gl2.append([1.0, 1e-4, 1e-8])
    gl2 = np.ascontiguousarray(rows_gl2, dtype=np.float64)
    w2 = np.ascontiguousarray(rows_w2, dtype=np.float64)
    obs2 = np.ones(len(gl2), dtype=np.bool_)
    coh2 = np.full((len(gl2), 2), 0.25, dtype=np.float64)
    q2_fwd, *_ = sp.site_release_marginals(gl2, obs2, w2, coh2, cfg)
    q2_rev, *_ = sp.site_release_marginals(
        np.ascontiguousarray(gl2[:, ::-1]), obs2, w2, np.ascontiguousarray(coh2[:, ::-1]), cfg
    )
    assert_allclose(q2_fwd[:16], 0.5, rtol=RTOL, atol=ATOL)
    assert float(np.max(np.abs(q2_fwd - (1.0 - q2_rev)))) < 1e-12


@pytest.mark.method_unit("u10")
@pytest.mark.parametrize("reverse_order", [False, True])
def test_core_cube_counts_each_fixed_configuration_once(reverse_order):
    """A pinned founder and three disjoint het groups, with only the first group outside the exact core."""
    k = 18
    pairs = [(i, j) for i in range(1, 5) for j in range(5, 9)]
    pairs += [(i, j) for i in range(9, 12) for j in range(12, 15)]
    pairs += [(15, 16), (16, 17), (15, 17), (0, 0)]
    w = np.zeros((len(pairs), k + 1, k + 1))
    for s, (a, b) in enumerate(pairs):
        w[s, a, b] = 1.0
    gl = np.array([[0.005, 0.99, 0.005]] * 25 + [[0.005, 1.0, 0.005]] * 3 + [[1.0, 1e-4, 1e-8]])
    if reverse_order:
        w = w[::-1].copy()
        gl = gl[::-1].copy()
    obs = np.ones(len(gl), bool)
    cohort = np.full((len(gl), 2), 0.25)
    for flip in (False, True):
        evidence = gl[:, ::-1].copy() if flip else gl
        q, _, _, _, info, _, _ = sp.site_release_marginals(evidence, obs, w, cohort, sp.settings())
        assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE and info[sp.INFO_CORE] == 10
        # Every unpinned group has an equal-probability complementary assignment.
        assert_allclose(q[1:], 0.5, rtol=RTOL, atol=ATOL)
        expected_pin = (1.0 if flip else 1e-8) / (1.0 + 1e-8)
        assert_allclose(q[0], expected_pin, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("u10")
def test_core_cube_union_matches_direct_sum_with_different_conditional_masses():
    """A fixed bit has two possible values. Its alternative has two proposed internal modes."""
    gl = np.array([[0.9, 0.4, 0.1], [0.1, 0.7, 0.5], [0.6, 0.3, 0.5]])
    pairs = [(0, 1), (0, 2), (1, 2)]
    w = np.zeros((3, 4, 4))
    for i, (a, b) in enumerate(pairs):
        w[i, a, b] = 1.0
    cohort = np.full((3, 2), 0.25)
    obs = np.ones(3, bool)
    const, u, j, use, sg, guarded, *_ = sp._feedback_quadratics_and_guard(gl, obs, w, cohort, 0.0)
    c0, u_pos, p_pos, scales = sp._empty_guard()
    codes = (np.arange(8)[:, None] >> np.arange(3)) & 1
    likelihood = np.prod([gl[s, codes[:, a] + codes[:, b]] / gl[s].sum() for s, (a, b) in enumerate(pairs)], axis=0)
    order = np.array([1, 3, 7])
    q = sp._cube_union_marginals(
        const, u, j, c0, u_pos, p_pos, scales, use, sg, np.bool_(guarded), w, np.empty((0, 0)),
        codes[0].copy(), np.array([1, 2]), codes[::2, 1:].astype(np.int8), np.log(likelihood[::2]),
        np.ones(3, bool), float(np.log(likelihood.max())), codes[order], np.log(likelihood[order]), len(order),
    )
    # Independent sum over all eight assignments. Allow for log normalisation.
    assert_allclose(q, likelihood @ codes / likelihood.sum(), rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("u10")
@pytest.mark.parametrize("shared", [0.0, 1e-4])
def test_disjoint_cycles_and_common_redraw_match_full_enumeration(shared):
    """A weak background shared across three cycles must not break founder symmetry."""
    k = 17
    links = [(i, i + 1 if i + 1 < hi else lo) for lo, hi in ((0, 8), (8, 14), (14, 17)) for i in range(lo, hi)]
    w = np.full((k + 1, k + 1, k + 1), shared / (k + 1) ** 2)
    for s, (a, b) in enumerate(links + [(8, 8)]):
        w[s, a, b] += 0.5 * (1 - shared)
        w[s, b, a] += 0.5 * (1 - shared)
    gl = np.array([[0.005, 0.99, 0.005]] * k + [[1.0, 0.5, np.exp(-8.0)]])
    obs = np.ones(k + 1, bool)
    cohort = np.full((k + 1, 2), 0.25)
    # Enumerate the full joint independently, integrating two background draws
    # at their allele frequency among all states, including the half-ALT background.
    bits = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(np.int8)
    f = (bits.sum(axis=1) + 0.5) / (k + 1)
    log_joint = np.zeros(len(bits))
    for s, (a, b) in enumerate(links + [(8, 8)]):
        ref, het, alt = gl[s]
        redraw = (1 - f) ** 2 * ref + 2 * f * (1 - f) * het + f ** 2 * alt
        log_joint += np.log((1 - shared) * gl[s, bits[:, a] + bits[:, b]] + shared * redraw)
    prob = np.exp(log_joint - log_joint.max())
    expected = prob @ bits / prob.sum()
    perm = np.array([0, 10, 12, 16, 13, 6, 9, 1, 11, 3, 14, 15, 7, 8, 4, 5, 2, k])
    for order, flip in [(np.arange(k + 1), False), (perm, False), (perm, True)]:
        q, _, _, shell, _, _, _ = sp.site_release_marginals(
            gl[:, ::-1].copy() if flip else gl, obs, np.ascontiguousarray(w[:, order][:, :, order]),
            cohort, sp.settings(reverse=flip),
        )
        # Different orders of log-sum-exp summation over 131072 configurations.
        assert_allclose(1 - q if flip else q, expected[order[:-1]], rtol=1e-9, atol=1e-10)
        assert not np.any(shell)


@pytest.mark.method_unit("u10")
def test_sample_mixture_couples_its_entire_residual_support():
    """Even a mixture of diagonal weights is one sample likelihood, not independent unary evidence."""
    w = np.zeros((1, 13, 13))
    np.fill_diagonal(w[0, :12, :12], 1 / 12)
    obs = np.ones(1, bool)
    assert not len(sp._factor_marginals(np.array([[0.8, 0.1, 0.1]]), obs, w, np.full((1, 2), 0.25), obs, 10))


@pytest.mark.method_unit("u03")
def test_fractional_read_memory_binds_interior_scores_when_hard_calls_match():
    from haplotype_reconstruction.stages.assembly.join_records import local_scoring_identity

    n, length = 4, 20
    gl = np.broadcast_to([0.98, 0.015, 0.005], (n, length, 3)).copy()
    obs = np.ones((n, length), bool)
    kept = np.ones(length, bool)
    cohort = np.full((n, length, 2), 0.3, np.float32)
    ops = np.broadcast_to([[0.8, 0.1, 0.1], [0.2, 0.8, 0.0], [0.2, 0.0, 0.8]], (length, n, 3, 3)).copy()
    laws = np.full((length, n, 3), 1 / 3)

    def corrected(alt):
        probs = np.full((2, length), 0.97)
        probs[:, 10] = alt
        hard = np.any(prepared.read_alleles(probs, kept, 0.85) >= 0, axis=0)
        soft = prepared.site_informativity(probs, kept, 0.85)
        scores = np.empty(gl.shape, np.float32)
        evidence._fill_views(gl, obs, kept, cohort, 0.01, 0.0, np.empty_like(scores), scores, np.empty_like(obs))
        left = np.empty((n, length), np.float32)
        right = np.empty_like(left)
        evidence._read_stay_weighted(scores, soft, np.zeros(n, bool), ops, laws, left, right)
        evidence._apply_read_memory(gl, cohort, left, right, 0.01, 0.0, scores, np.zeros(n, np.int64), np.zeros(n))
        return hard, scores, local_scoring_identity("same", hard, scores, np.arange(n), 4, 17)

    mask, first, key = corrected(0.79)
    other, second, changed = corrected(0.825)
    assert np.array_equal(mask, other) and not mask[10]
    assert_allclose(first[:, [4, 16]], second[:, [4, 16]], rtol=RTOL, atol=ATOL)
    assert np.max(np.abs(first[:, mask] - second[:, mask])) > 0.1
    assert key != changed


@pytest.mark.method_unit("u10")
@pytest.mark.parametrize("strength", [4.0, 4.6, 6.0])
def test_nonuniform_weak_links_enclose_exact_marginals(strength):
    """Three frustrated pentagons plus one pinned founder. Every pair has nonzero prior mass."""
    k = 16
    pairs = [(0, 0)]
    for start in (1, 6, 11):
        pairs.extend((i, start + (i + 1 - start) % 5) for i in range(start, start + 5))
    pairs.append((6, 6))
    gl = np.array([[1.0, 1e-4, 1e-8]] + [[0.005, 0.99, 0.005]] * 15 + [[1.0, 0.5, np.exp(-strength)]])
    freq = np.arange(1.0, k + 2)
    freq /= freq.sum()
    redraw = 1e-4
    w = np.broadcast_to(redraw * np.outer(freq, freq), (len(pairs), k + 1, k + 1)).copy()
    obs = np.ones(len(gl), bool)
    cohort = np.full((len(gl), 2), 0.25)
    bits = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(np.int8)
    p = bits @ freq[:-1] + 0.5 * freq[-1]
    log_joint = np.zeros(len(bits))
    for s, (a, b) in enumerate(pairs):
        w[s, a, b] += 0.5 * (1 - redraw)
        w[s, b, a] += 0.5 * (1 - redraw)
        v0, v1, v2 = gl[s]
        mixed = (1 - p) ** 2 * v0 + 2 * p * (1 - p) * v1 + p ** 2 * v2
        log_joint += np.log((1 - redraw) * gl[s, bits[:, a] + bits[:, b]] + redraw * mixed)
    prob = np.exp(log_joint - log_joint.max())
    exact = prob @ bits / prob.sum()
    order = np.array([9, 6, 12, 14, 8, 4, 7, 5, 15, 13, 10, 1, 0, 11, 3, 2, k])
    for perm, flip in [(np.arange(k + 1), False), (order, False), (order, True)]:
        st = sp.settings(reverse=flip)
        q, _, _, radius, *_ = sp.site_release_marginals(
            gl[:, ::-1].copy() if flip else gl, obs, np.ascontiguousarray(w[:, perm][:, :, perm]), cohort, st,
        )
        ref = 1 - q if flip else q
        # Allow only log-sum and enumeration rounding beyond the certified enclosure.
        assert np.all(np.abs(exact[perm[:-1]] - ref) <= radius + ATOL)
        anchor = np.flatnonzero(perm == 6)[0]
        call_ref = ref[anchor] <= 0.01 and not sp.guard_withholds(ref[anchor], radius[anchor], 0.99, st)
        assert bool(call_ref) == (strength == 6.0)
        assert bool(exact[6] < 0.01) == (strength == 6.0)


@pytest.mark.method_unit("u11")
@pytest.mark.parametrize("level", [None, 0.95, 0.99])
def test_hierarchy_uses_the_prepared_panel_threshold(level):
    from types import SimpleNamespace

    from haplotype_reconstruction.science.assembly.hierarchy.level import plan_level
    from haplotype_reconstruction.science.selection.parameters import PathReleaseParameters
    from tests.methods.assembly_u._builders import identity_components, join_settings

    threshold = PathReleaseParameters().min_call_probability if level is None else level
    neutral = np.broadcast_to(np.array([0.9, 0.05, 0.05], np.float32), (10, 12, 3)).copy()
    for delta, expected in [(-0.051, 0), (-0.000001, 10), (0.0, 10), (0.000001, 10)]:
        # A very high threshold can leave every graded reading unknown.
        # That block must never send an empty proxy list to the linker.
        panels = []
        for block in range(2):
            p = threshold + delta if block == 0 else 0.999
            alt = np.tile(np.array([[p], [1 - p]]), (1, 6))
            kept = np.ones(6, bool)
            calls = prepared.read_alleles(alt, kept, threshold)
            panels.append(PreparedPanel(
                block, 6 * block, np.arange(6 * block, 6 * block + 6) * 100,
                kept, calls, calls, alt, np.ones_like(alt), reading_level=threshold,
            ))
        planned = plan_level(
            identity_components(panels), panels, SimpleNamespace(neutral=neutral), join_settings(),
            batch_size=5, min_informative=3, release_level=level,
        )
        assert_allclose(planned.partition.effective_joint, [expected], rtol=RTOL, atol=ATOL)
        assert len(planned.partition.ranges) == (1 if expected else 2)
        for task in planned.tasks:
            for panel in task.prepared:
                assert np.any(prepared.scoring_alleles(panel) >= 0)


def test_partner_tie_cannot_bridge_runs_or_transmit_negative_scores():
    """Three bins with known truth on both flanks and a competing background partner."""
    unmasked = np.array([True, False])
    scores = [6.0, -12.0, -9.0]
    for delta in (-1e-8, 0.0, 1e-8, 0.025, 0.2):
        cav = np.zeros((1, 3, 3))
        cav[0, 0, 1] = cav[0, 1, 0] = 0.25 + delta
        cav[0, 0, 2] = cav[0, 2, 0] = 0.25 - delta
        _, _, _, weight = gap_refit.dominant_single_carrier_subbin(
            np.ones(1), cav, 0, 2, unmasked, 0.5, 1.5, 0.7
        )
        got = gap_refit._connected_scores(scores, [1.0, weight, 1.0])
        # Direct expectation over whether the centre joins the two flanks.
        want = weight * sum(scores) + (1 - weight) * np.array([6.0, 0.0, -9.0])
        assert_allclose(got, want, rtol=RTOL, atol=ATOL)
        if abs(delta) < 1e-7:
            assert_allclose(got, [6.0, 0.0, -9.0], rtol=1e-9, atol=1e-9)
        else:
            assert max(got) < 0.0
