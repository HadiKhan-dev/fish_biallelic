"""v4.51.0 regression tests for science/assembly fixes (BH03-01 through BH03-06)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import evidence, exchange, orders
from haplotype_reconstruction.science.assembly.alleles import gap_refit
from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp
from haplotype_reconstruction.science.assembly.join import count_step

from tests.support.site_posterior import symmetric_ball

# Tolerance well above ULP drift and well below scientific scale (AGENTS.md §2.6).
TOL = dict(rtol=1e-9, atol=1e-10)


def test_bh03_01_symmetric_ball_marginals_matches_ball_and_guards_boundary_founders():
    """BH03-01: _symmetric_ball_marginals (11 <= c <= 60) assigns outer-shell mass to boundary-flipping
    founders (matching _ball_marginals on single-centre balls) and preserves exact 0/1-swap & permutation
    invariance on multi-centre unions."""
    # Single-centre core ball with c = 20 founders (11 <= c <= 60 -> radius = 2 since C(20,<=2)=211 <= 1024 < 1351):
    # - Founders 0 and 1 are carried together in heterozygote samples with moderate likelihood, plus weak
    #   support for 0/1 separately, so flipping {0, 1} simultaneously (distance R = 2) holds significant outer-shell
    #   mass (~0.008..0.05), while founders 2..19 each have strong homozygous carriers (near-certain, single << 0).
    k = 20
    n_samples = 40
    weights = np.zeros((n_samples, k + 1, k + 1), dtype=np.float64)
    gl = np.empty((n_samples, 3), dtype=np.float64)
    obs = np.ones(n_samples, dtype=np.bool_)
    cohort = np.full((n_samples, 2), 0.25, dtype=np.float64)

    # Founders 2..19: strong homozygous carriers -> allele 0 with ~1.0 certainty while keeping |single| < CORE_CUT (20 nats)
    # so all 20 founders stay in core (11 <= c <= 60) and exercise _symmetric_ball_marginals with radius == 2.
    for idx, f in enumerate(range(2, k)):
        for rep in range(2):
            s = 2 * idx + rep
            weights[s, f, f] = 1.0
            gl[s] = [1.0, 1e-2, 5e-4]
    # Founder 0 & 1: carry a coupled het pair (0, 1) that prefers d = 1 (0+1 or 1+0) AND slight preference for (0, 1)
    # via two weak hom samples so b[0] = 0, b[1] = 1 is MAP, while flipping {0, 1} together (distance 2 = R) has
    # substantial posterior mass (boundary flip!).
    weights[36, 0, 1] = 1.0
    gl[36] = [1e-6, 1.0, 1e-6]  # strongly demands a0 + a1 == 1
    weights[37, 0, 1] = 1.0
    gl[37] = [1e-6, 1.0, 1e-6]
    # Weak evidence favoring b[0]=0, b[1]=1 over b[0]=1, b[1]=0 (log-odds ~ 5.05 nats -> flip {0,1} mass ~ 0.0063,
    # so 1 - q[0] ~ 0.9937 >= 0.99 yet 0.9937 - 3 * 0.0063 ~ 0.9748 < 0.99 -> guard_withholds triggers!).
    weights[38, 0, 0] = 1.0
    gl[38] = [1.0, 0.1, 0.08]
    weights[39, 1, 1] = 1.0
    gl[39] = [0.08, 0.1, 1.0]

    cfg = sp.settings()
    # The production dispatcher integrates these disjoint supports exactly. There
    # is no omitted shell. Exercise the approximation separately on the same inputs.
    exact, _, _, omitted, _, bound, _ = sp.site_release_marginals(gl, obs, weights, cohort, cfg)
    assert_allclose(omitted, 0.0, **TOL)
    assert_allclose(bound, 0.0, **TOL)
    # Enumerate the coupled pair independently. Rows 36 and 37 share its dosage.
    pair_mass = gl[36, [[0, 1], [1, 2]]] ** 2 * np.outer(gl[38, ::2], gl[39, ::2])
    assert_allclose(exact[:2], [pair_mass[1].sum(), pair_mass[:, 1].sum()] / pair_mass.sum(), **TOL)
    assert_allclose(exact[2:], 5e-4 ** 2 / (1 + 5e-4 ** 2), **TOL)

    q, cnt, mass, shell, info, boundary, _ = symmetric_ball(gl, obs, weights, cohort, cfg)
    assert int(info[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL
    assert 11 <= int(info[sp.INFO_CORE]) <= 60
    assert int(info[sp.INFO_RADIUS]) == 2
    assert boundary > 0.005

    # Compare directly against _ball_marginals on the same core ball (single dominant centre, negligible ~b).
    constants, unaries, couplings, use, sample_guarded, any_guarded, _, _, _ = sp._feedback_quadratics_and_guard(
        gl, obs, weights, cohort, cfg[sp.SETTING_HALF_BAND]
    )
    prior = np.zeros(k)
    c0, u_pos, p_pos, scales = sp._empty_guard()
    e_norm = np.empty((0, 0))
    (
        b, core, _, flips, sizes, ll, lp, _, _, info_c, *_
    ) = sp._compact_core_support_full(
        constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
        prior, mass, cfg, np.bool_(True), weights, e_norm,
    )
    q_ball, shell_ball, bnd_ball, _ = sp._ball_marginals(b, core, flips, sizes, info_c[sp.INFO_RADIUS], ll, lp)
    assert_allclose(q, q_ball, **TOL)
    assert_allclose(boundary, bnd_ball, **TOL)
    assert_allclose(shell, shell_ball, **TOL)

    # Boundary-flipping founders 0 & 1 get the outer-shell mass (guarded -> withheld at threshold 0.99);
    # near-certain founders 2..13 get ~0 shell mass (NOT boundary!) -> released!
    assert shell[0] > 0.005 and shell[1] > 0.005
    assert np.max(shell[2:]) < 1e-6
    assert sp.guard_withholds(float(q[0]), float(shell[0]), 0.99, cfg)
    assert sp.guard_withholds(float(q[1]), float(shell[1]), 0.99, cfg)
    for f in range(2, k):
        assert not sp.guard_withholds(float(q[f]), float(shell[f]), 0.99, cfg)

    # Multi-centre union (exact pair tie on {0, 1} plus near-boundary mass on {2, 3}):
    # verify exact 0/1-swap invariance and founder-permutation invariance of q, shell, and boundary.
    gl_mc = gl.copy()
    gl_mc[38] = [1.0, 0.1, 1.0]  # symmetric on 0 and 1 -> exact tie between (0,1) and (1,0) -> multi-centre union!
    gl_mc[39] = [1.0, 0.1, 1.0]
    # Add coupled pair on (2, 3) slightly biased so boundary mass is positive.
    weights_mc = weights.copy()
    weights_mc[0] = 0.0
    weights_mc[0, 2, 3] = 1.0
    gl_mc[0] = [1e-6, 1.0, 1e-6]
    weights_mc[1] = 0.0
    weights_mc[1, 2, 2] = 1.0
    gl_mc[1] = [1.0, 0.1, 0.2]
    weights_mc[2] = 0.0
    weights_mc[2, 3, 3] = 1.0
    gl_mc[2] = [0.2, 0.1, 1.0]
    weights_mc[3] = 0.0
    weights_mc[3, 2, 3] = 1.0
    gl_mc[3] = [1e-6, 1.0, 1e-6]

    q_m, _, _, sh_m, inf_m, bnd_m, _ = symmetric_ball(gl_mc, obs, weights_mc, cohort, cfg)
    assert int(inf_m[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL

    q_sw, _, _, sh_sw, _, bnd_sw, _ = symmetric_ball(
        np.ascontiguousarray(gl_mc[:, ::-1]), obs, weights_mc, np.ascontiguousarray(cohort[:, ::-1]), cfg
    )
    assert_allclose(q_sw, 1.0 - q_m, **TOL)
    assert_allclose(sh_sw, sh_m, **TOL)
    assert_allclose(bnd_sw, bnd_m, **TOL)

    rng = np.random.default_rng(45301)
    perm = np.append(rng.permutation(k), k)
    inv = np.argsort(perm[:k])
    w_p = np.ascontiguousarray(weights_mc[:, perm, :][:, :, perm])
    q_p, _, _, sh_p, _, bnd_p, _ = symmetric_ball(gl_mc, obs, w_p, cohort, cfg)
    assert_allclose(q_p[inv], q_m, **TOL)
    assert_allclose(sh_p[inv], sh_m, **TOL)
    assert_allclose(bnd_p, bnd_m, **TOL)


def test_bh03_02_apply_read_memory_subnormal_l1_stays_finite():
    """BH03-02: positive float64 subnormal l1 down to 5e-324 never overflows best / l1 into NaN or +inf."""
    n_samples, n_sites = 3, 4
    raw_gl = np.zeros((n_samples, n_sites, 3), dtype=np.float64)
    # Site 0..3: all look homozygous (best = 1.0 > l1), with subnormal l1 at sample 0 & 1 and normal l1 at sample 2.
    raw_gl[0, :, :] = [1.0, 5e-324, 0.0]  # smallest positive float64 subnormal
    raw_gl[1, :, :] = [0.0, 1e-315, 1.0]  # subnormal l1 < 5.56e-309
    raw_gl[2, :, :] = [1.0, 1e-10, 1e-20]  # normal l1 for exact accuracy check
    cohort = np.full((n_samples, n_sites, 2), 0.3, dtype=np.float32)
    phi_left = np.full((n_samples, n_sites), 0.4, dtype=np.float32)
    phi_right = np.full((n_samples, n_sites), 0.6, dtype=np.float32)
    # Initial scoring: non-flat (v0 != v1 != v2) so cells are active and updated by read memory.
    scoring = np.broadcast_to(np.array([0.8, 0.15, 0.05], dtype=np.float32), (n_samples, n_sites, 3)).copy()
    corrected = np.zeros(n_samples, dtype=np.int64)
    total = np.zeros(n_samples, dtype=np.float64)

    evidence._apply_read_memory(raw_gl, cohort, phi_left, phi_right, 0.01, 0.0, scoring, corrected, total)
    assert np.all(np.isfinite(scoring)), f"non-finite scoring: {scoring}"
    assert np.all(scoring >= 0.0)
    assert np.all(corrected > 0)

    # Check normal sample 2 site 1 (phi = 0.5 * (0.4 + 0.6) = 0.5) matches analytic geometric mean l1^0.5 * best^0.5.
    phi = 0.5
    l1_exp = (1e-10) ** (1.0 - phi) * (1.0 ** phi)
    q0, q2 = 0.3, 0.3
    q1 = 0.4
    bg = q0 * 1.0 + q1 * l1_exp + q2 * 1e-20
    keep = 1.0 - 0.01
    expected_s2 = np.array([keep * v / bg + 0.01 for v in (1.0, l1_exp, 1e-20)], dtype=np.float32)
    # float32 output grid -> compare within float32 precision (rtol=1e-6, atol=1e-7).
    assert_allclose(scoring[2, 1], expected_s2, rtol=1e-6, atol=1e-7)


def test_bh03_03_exchange_digests_and_mirror_row_order_swap_and_mirror_invariant():
    """BH03-03: _mirror_row_order, paint(), _pair_swap_mirror_digest, and exchange_pass / site_exchange_pass
    tie-break digests are globally 0/1-swap-, mirror-, and row-permutation-invariant."""
    # 1. _mirror_row_order & paint() with an asymmetric panel (including tied samples and coded negatives).
    haps = np.array(
        [
            [0, 0, 1, 0, 1, 1, 0, 0],
            [1, 1, 0, 1, 0, 0, 1, 1],  # exact 0/1 complement of row 0
            [0, 1, 1, 1, 0, 0, 0, 1],  # asymmetric row breaks global 0/1 polarity
            [1, 0, 0, 1, 1, 0, 1, 0],
        ],
        dtype=np.int16,
    )
    haps_flip = np.where(haps >= 0, 1 - haps, haps).astype(np.int16)
    haps_rev = np.ascontiguousarray(haps[:, ::-1])
    haps_flip_rev = np.ascontiguousarray(haps_flip[:, ::-1])

    o_base = exchange._mirror_row_order(haps)
    assert_array_equal(exchange._mirror_row_order(haps_flip), o_base)
    assert_array_equal(exchange._mirror_row_order(haps_rev), o_base)
    assert_array_equal(exchange._mirror_row_order(haps_flip_rev), o_base)

    # Row permutation invariance.
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    o_perm = exchange._mirror_row_order(haps[perm])
    assert_array_equal(perm[o_perm], o_base)

    # Coded negatives (< -1) invariance under 0/1 swap, mirror, and negative-code relabeling.
    haps_neg = haps.copy()
    haps_neg[0, 1] = -2
    haps_neg[2, 1] = -2
    haps_neg[1, 5] = -3
    haps_neg_flip = np.where(haps_neg >= 0, 1 - haps_neg, haps_neg).astype(np.int16)
    haps_neg_relabel = np.where(haps_neg == -2, -9, np.where(haps_neg == -3, -4, haps_neg)).astype(np.int16)
    o_neg = exchange._mirror_row_order(haps_neg)
    assert_array_equal(exchange._mirror_row_order(haps_neg_flip), o_neg)
    assert_array_equal(exchange._mirror_row_order(haps_neg[:, ::-1]), o_neg)
    assert_array_equal(exchange._mirror_row_order(haps_neg_relabel), o_neg)

    # paint() exact 0/1-swap and mirror invariance EVEN on an exactly tied sample (ev = [0.5, 0.0, 0.5] everywhere).
    ev = np.zeros((2, haps.shape[1], 3), dtype=np.float32)
    ev[0, :, :] = [0.5, 0.0, 0.5]  # tied between row 0/0 and row 1/1!
    ev[1, :, :] = [0.9, 0.09, 0.01]
    kept = np.ones(haps.shape[1], dtype=np.bool_)
    haz = np.full(haps.shape[1], 0.05, dtype=np.float64)
    haz[0] = 0.0
    p_base = exchange.paint(haps, ev, kept, haz)
    p_swap = exchange.paint(haps_flip, ev[..., ::-1].copy(), kept, haz)
    p_mir = exchange.paint(haps_rev, ev[:, ::-1, :].copy(), kept[::-1], np.concatenate(([0.0], haz[:0:-1])))
    assert_array_equal(p_swap, p_base)
    assert_array_equal(p_mir, p_base[:, ::-1])

    # 2. _pair_swap_mirror_digest invariance under 0/1 swap, mirror, and (a, b) swap.
    haps_i8 = haps.astype(np.int8)
    haps_i8_flip = np.where(haps_i8 >= 0, 1 - haps_i8, haps_i8).astype(np.int8)
    cut = 3
    m_sites = haps_i8.shape[1]
    d_base = exchange._pair_swap_mirror_digest(haps_i8, 0, 2, cut)
    assert exchange._pair_swap_mirror_digest(haps_i8_flip, 0, 2, cut) == d_base
    assert exchange._pair_swap_mirror_digest(haps_i8, 2, 0, cut) == d_base
    assert exchange._pair_swap_mirror_digest(haps_i8[:, ::-1], 0, 2, m_sites - cut) == d_base

    # 3. _panel_swap_mirror_digest (used in _digest_tie_key and _site_tie_key) invariance under 0/1 swap & mirror.
    d0 = [exchange._row_mirror_digest(haps_i8[k]) for k in range(4)]
    d1 = [exchange._row_mirror_digest(haps_i8_flip[k]) for k in range(4)]
    p_orig = exchange._panel_swap_mirror_digest(d0, d1)
    p_swapped = exchange._panel_swap_mirror_digest(d1, d0)
    assert p_orig == p_swapped


def test_bh03_04_chunked_gap_refit_keeps_concurrent_4d_grids_within_budget(monkeypatch):
    """BH03-04: _refit_unmasked_blocks_chunked subtracts active_cav/elig_cav bytes from budget when sizing
    cav_c chunks (and requires active_cav + 1 sample <= budget), and cavity_zipper_unmask bounds em_c."""
    rng = np.random.default_rng(45304)
    n, k, bins, sites_per = 12, 3, 6, 4
    length = bins * sites_per
    s = k + 1
    starts = np.arange(0, length, sites_per, dtype=np.int64)
    stops = starts + sites_per
    h_inf = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    h_rel = h_inf.copy()
    gl = rng.uniform(0.05, 1.0, size=(n, length, 3))
    obs = np.ones((n, length), dtype=np.bool_)
    law = np.full((n, length, 2), 0.25, dtype=np.float64)
    intervals = np.full(length - 1, 1e-3, dtype=np.float64)

    # Set budget small enough that cavity_only < n AND active_cav (m_act=2 subbins) + 1 sample fits in budget,
    # while active_cav + full budget would exceed budget.
    per_slice = 8 * n * s * s
    per_sample = 8 * bins * s * s
    # Budget holds 2 active slices + 2 samples (strictly < n * per_sample).
    tiny_budget = 2 * per_slice + 2 * per_sample
    assert tiny_budget < n * per_sample

    unmasked = np.zeros((k, bins), dtype=np.bool_)
    unmasked[0, 1] = True
    unmasked[0, 3] = True
    site_morgans = np.concatenate(([0.0], np.cumsum(intervals)))
    subbins = gap_refit.build_cavity_subbins(starts, stops, site_morgans, max_bin_morgans=10.0)
    unmask = gap_refit.UnmaskResult(
        unmasked=unmasked,
        delta_own=np.zeros((k, bins), dtype=np.float64),
        carrier_mass=np.zeros((k, bins), dtype=np.float64),
        cavity=None,
        slots=np.zeros((n, bins), dtype=np.int8),
        iterations=1,
        subbins=subbins,
    )

    seen_em_bytes: list[int] = []
    orig_em = gap_refit._emission_grid

    def spy_em(*args, **kwargs):
        out = orig_em(*args, **kwargs)
        seen_em_bytes.append(int(out[0].nbytes))
        return out

    monkeypatch.setattr(gap_refit, "_emission_grid", spy_em)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", tiny_budget)

    calls = h_rel.copy()
    post = np.full((k, length), 0.5, dtype=np.float64)
    nd_p = np.zeros((k, bins), dtype=np.bool_)
    nd_llr = np.zeros((k, bins), dtype=np.float64)
    cnts = np.zeros((k, bins), dtype=np.int64)
    gap_refit._refit_unmasked_blocks_chunked(
        h_inf, unmask, gl, obs, law, starts, stops, intervals, 1.0, 0.01,
        gap_refit.GapRefitParameters(), sp.settings(), lambda: None, calls, post, nd_p, nd_llr, cnts,
    )
    assert seen_em_bytes
    # active_cav occupied 2 * per_slice, leaving 2 * per_sample -> concurrent active_cav + cav_c <= tiny_budget!
    assert 2 * per_slice + max(seen_em_bytes) <= tiny_budget

    # Pass-2 regression (Rev451-Science blocking fix): when active_cav is too large (capture_all=False)
    # so Pass 1 runs with full budget (c_s=4) and Pass 2 allocates elig_cav + smaller c_s2=2 < c_s,
    # Pass 2 must slice by c_s2 (keeping elig_cav + cav_c <= budget and total Pass-2 rows == n).
    h_p2 = np.zeros((k, length), dtype=np.int8)
    h_p2[1, :] = 1
    h_p2[2, ::2] = 1
    gl_p2 = np.tile(np.array([1e-4, 1e-4, 1.0], dtype=np.float64), (n, length, 1))
    # Sample 0 uniquely carries het (0, 1) across bin 0 and flanking bin 1 -> bin 0 is eligible (1 carrier),
    # while all samples carry (1, 1) across bins 2..5 -> bins 3, 4, 5 are ineligible (tot_m ~ 0).
    gl_p2[0, starts[0] : stops[1], :] = np.array([1e-4, 1.0, 1e-4], dtype=np.float64)
    unmask_p2 = np.zeros((k, bins), dtype=np.bool_)
    unmask_p2[0, [0, 3, 4, 5]] = True
    unmask_obj_p2 = gap_refit.UnmaskResult(
        unmasked=unmask_p2,
        delta_own=np.zeros((k, bins), dtype=np.float64),
        carrier_mass=np.zeros((k, bins), dtype=np.float64),
        cavity=None,
        slots=np.zeros((n, bins), dtype=np.int8),
        iterations=1,
        subbins=subbins,
    )
    # 4 active subbins: 4*per_slice + per_sample = 6912 > 3072 (capture_all=False);
    # 1 eligible subbin: 1*per_slice + per_sample = 2304 <= 3072 (Pass 2 runs with c_s=4, c_s2=2).
    p2_budget = 4 * per_sample
    assert 4 * per_slice + per_sample > p2_budget
    assert per_slice + per_sample <= p2_budget
    pass_calls: list[tuple[int, int]] = []

    def spy_em_p2(*args, **kwargs):
        out = orig_em(*args, **kwargs)
        pass_calls.append((int(out[0].shape[0]), int(out[0].nbytes)))
        return out

    monkeypatch.setattr(gap_refit, "_emission_grid", spy_em_p2)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", p2_budget)
    calls_p2 = h_p2.copy()
    post_p2 = np.full((k, length), 0.5, dtype=np.float64)
    nd_p2 = np.zeros((k, bins), dtype=np.bool_)
    nd_llr_p2 = np.zeros((k, bins), dtype=np.float64)
    cnts_p2 = np.zeros((k, bins), dtype=np.int64)
    gap_refit._refit_unmasked_blocks_chunked(
        h_p2, unmask_obj_p2, gl_p2, obs, law, starts, stops, intervals, 1.0, 0.01,
        gap_refit.GapRefitParameters(), sp.settings(), lambda: None, calls_p2, post_p2, nd_p2, nd_llr_p2, cnts_p2,
    )
    # Pass 1 covers n rows (c_s=4 -> 3 chunks) and Pass 2 covers n rows (c_s2=2 -> 6 chunks) -> total == 2 * n!
    assert sum(rows for rows, _ in pass_calls) == 2 * n
    cum = 0
    split_idx = 0
    for idx_c, (rows, _) in enumerate(pass_calls):
        cum += rows
        if cum == n:
            split_idx = idx_c + 1
            break
    pass2_calls = pass_calls[split_idx:]
    assert len(pass2_calls) == n // 2
    assert sum(rows for rows, _ in pass2_calls) == n
    assert per_slice + max(nb for _, nb in pass2_calls) <= p2_budget

    monkeypatch.setattr(gap_refit, "_emission_grid", spy_em)

    # Also verify cavity_zipper_unmask Branch 2 (whole < n <= cavity_only, return_cavity=True, need_stats=False):
    # cav (n * per_sample) + em_c must stay <= n * per_sample + whole * (2 * per_sample + code2).
    code2 = 8 * bins * (s + 2)
    b2_budget = int(n * per_sample * 1.2)
    whole = gap_refit._cavity_sample_chunk_size(n, bins, s, b2_budget, include_em_full=True)
    cav_only = gap_refit._cavity_sample_chunk_size(n, bins, s, b2_budget, include_em_full=False)
    assert whole < n <= cav_only
    seen_em_bytes.clear()
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", b2_budget)
    mult = np.ones((k, bins), dtype=np.int8)
    mult[0, 1] = 2
    mult[1, 1] = 2
    gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, law, starts, stops, intervals, 1.0, 0.01,
        parameters=gap_refit.GapRefitParameters(max_iterations=5), return_cavity=True, subbins=subbins,
        stream_budget_bytes=b2_budget,
    )
    assert seen_em_bytes
    assert n * per_sample + max(seen_em_bytes) <= n * per_sample + whole * (2 * per_sample + code2)


def test_bh03_05_count_step_seed_record_updates_survives_on_growth_test_rejection(monkeypatch):
    """BH03-05: seed_record['survives'] is set to False when growth_test rejects a settled larger seed."""
    selected = [(0, 0), (1, 0)]
    bigger = [(0, 0), (1, 0), (2, 0)]
    fake_refits = [(bigger, np.array([10.0, 10.0]), 20.0, [])]
    monkeypatch.setattr(count_step, "refit_seeds", lambda *_a: fake_refits)

    def fake_settle(panel, scores, key=None):
        return list(panel), scores.copy(), dict(removed_pure=0, decided=None), True

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FakeTest:
        passes: bool
        gain: float
        threshold: float
        margin: float
        bootstrap_low: float
        bootstrap_high: float
        ambiguous: bool
        reason: str
        top_samples: tuple = ()
        top_differences: tuple = ()
        top_shares: tuple = ()

    def fake_growth_test(*_a, **_kw):
        return _FakeTest(
            passes=False,
            gain=2.0,
            threshold=5.0,
            margin=-3.0,
            bootstrap_low=-4.0,
            bootstrap_high=-2.0,
            ambiguous=False,
            reason="failed_incumbent_growth",
        )

    s = SimpleNamespace(
        selected=selected,
        baseline_scores=np.array([5.0, 5.0]),
        likelihood=10.0,
        count_steps=1,
        count={"seed_refits": 0},
        events=[],
        tie_lock=threading.Lock(),
        seed_families={},
        label="test",
        tie_settings=TieSettings(),
        counter=SimpleNamespace(settle=fake_settle, growth_test=fake_growth_test, label="test"),
        concurrent=lambda fn, items: [fn(i) for i in items],
        class_winner=lambda _k, cands, *_a, **_kw: cands[0],
        panel_link=lambda _p: 0.0,
    )
    best, cands = count_step._run_seed_births(s)
    assert best is None and cands == []
    seed_events = [e for e in s.events if e["stage"] == "count_seed"]
    assert len(seed_events) == 1
    assert seed_events[0]["incumbent_test"]["passes"] is False
    assert seed_events[0]["survives"] is False


def test_bh03_06_path_class_order_empty_input():
    """BH03-06: path_class_order handles n == 0 without raising ValueError on reshape(0, -1)."""
    for vals, paths in (([], []), (np.empty(0, dtype=np.float64), np.empty((0, 0), dtype=np.int64))):
        order, classes, wide, gaps = orders.path_class_order(vals, paths, 1e-6)
        assert_array_equal(order, np.zeros(0, dtype=np.int64))
        assert_array_equal(classes, np.zeros(0, dtype=np.int64))
        assert wide == 0
        assert gaps == ()
