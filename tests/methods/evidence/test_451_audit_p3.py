"""Unit tests for V451-2 Fresh-Eyes Audit P3 shared/evidence/observation items:
P3-04, P3-07, P3-09, P3-10, P3-11, P3-12, P3-13, P3-14, P3-15.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.science.evidence import likelihoods as ev_lik
from haplotype_reconstruction.science.evidence.quality import sample_quality, site_quality
from haplotype_reconstruction.science.evidence.read_model import fit as rm_fit
from haplotype_reconstruction.science.observation import pilot as obs_pilot
from haplotype_reconstruction.science.shared import calibration as shared_cal
from haplotype_reconstruction.science.shared import observation as shared_obs
from haplotype_reconstruction.science.shared import reads as shared_reads
from haplotype_reconstruction.stages.evidence import tasks as ev_tasks
from haplotype_reconstruction.stages.observation import tasks as obs_tasks

pytestmark = pytest.mark.method_unit("ec04")

# Continuous float comparison well above ULP / reduction-order noise and well below any decision scale.
_TOL = dict(rtol=1e-9, atol=1e-10)


def _reference_heldout_binned(
    logl, observed, one_ref, one_alt, rows, bin_starts, bin_stops, a_bin, b_bin, cell_tie, ev_edges, tm_edges
):
    """Plain O(L * K * N) reference matching the original _cal_heldout_binned_kernel specification."""
    n = logl.shape[0]
    k = rows.shape[0]
    n_bins = len(bin_starts)
    n_e, n_d = len(ev_edges) - 1, len(tm_edges) - 1
    heldout = np.zeros((n_e, n_d), dtype=np.float64)
    for bi in range(n_bins):
        lo, hi = int(bin_starts[bi]), int(bin_stops[bi])
        for l in range(lo, hi):
            for r in range(k):
                ds = []
                for s in range(n):
                    if not observed[s, l]:
                        continue
                    aa, bb = int(a_bin[s, bi]), int(b_bin[s, bi])
                    if aa == r and bb == r:
                        d = float(logl[s, l, 2] - logl[s, l, 0])
                    elif aa == r and bb < k:
                        hb = int(rows[bb, l])
                        d = float(one_alt[s, l] - one_ref[s, l]) if hb < 0 else float(logl[s, l, hb + 1] - logl[s, l, hb])
                    elif bb == r and aa < k:
                        ha = int(rows[aa, l])
                        d = float(one_alt[s, l] - one_ref[s, l]) if ha < 0 else float(logl[s, l, ha + 1] - logl[s, l, ha])
                    elif aa == r and bb == k:
                        d = float(one_alt[s, l] - one_ref[s, l])
                    else:
                        continue
                    if abs(d) > cell_tie:
                        ds.append(d)
                if len(ds) < 2:
                    continue
                tot_e = sum(ds)
                for d_n in ds:
                    e_rest = tot_e - d_n
                    mag = abs(e_rest)
                    if mag <= cell_tie:
                        continue
                    aligned = d_n if e_rest > 0.0 else -d_n
                    eb = int(np.clip(np.searchsorted(ev_edges, mag, side="right") - 1, 0, n_e - 1))
                    db = int(np.clip(np.searchsorted(tm_edges, aligned, side="right") - 1, 0, n_d - 1))
                    heldout[eb, db] += 1.0
    return heldout


def test_p3_04_cal_heldout_binned_csr_matches_reference():
    """P3-04: Per-bin CSR _cal_heldout_binned_kernel matches O(L * K * N) reference exactly, including at K=30."""
    rng = np.random.default_rng(45104)
    n, length, k, n_bins = 24, 60, 30, 5
    logl = np.ascontiguousarray(rng.normal(-2.0, 1.5, size=(n, length, 3)), dtype=np.float64)
    observed = np.ascontiguousarray(rng.random((n, length)) > 0.15, dtype=np.bool_)
    observed.flags.writeable = False
    one_ref = np.ascontiguousarray(rng.normal(-1.5, 0.8, size=(n, length)), dtype=np.float64)
    one_alt = np.ascontiguousarray(rng.normal(-1.5, 0.8, size=(n, length)), dtype=np.float64)
    rows = np.ascontiguousarray(rng.choice([-1, 0, 1], size=(k, length), p=[0.1, 0.45, 0.45]), dtype=np.int64)
    edges = np.linspace(0, length, n_bins + 1, dtype=np.int64)
    bin_starts = np.ascontiguousarray(edges[:-1], dtype=np.int64)
    bin_stops = np.ascontiguousarray(edges[1:], dtype=np.int64)
    # Generate assignments spanning hom (r, r), het (r1, r2), half-unknown (r, k), and double-unknown (k, k).
    raw_a = rng.integers(0, k + 1, size=(n, n_bins), dtype=np.int64)
    raw_b = rng.integers(0, k + 1, size=(n, n_bins), dtype=np.int64)
    a_bin = np.ascontiguousarray(np.minimum(raw_a, raw_b), dtype=np.int64)
    b_bin = np.ascontiguousarray(np.maximum(raw_a, raw_b), dtype=np.int64)
    ev_edges = np.ascontiguousarray(np.array([0.0, 0.5, 2.0, 5.0, 1e9], dtype=np.float64))
    tm_edges = np.ascontiguousarray(np.array([-1e9, -2.0, 0.0, 2.0, 1e9], dtype=np.float64))
    ev_edges.flags.writeable = False
    tm_edges.flags.writeable = False

    want = _reference_heldout_binned(
        logl, observed, one_ref, one_alt, rows, bin_starts, bin_stops, a_bin, b_bin, 1e-12, ev_edges, tm_edges
    )
    got = shared_cal._cal_heldout_binned_kernel(
        logl, observed, one_ref, one_alt, rows, bin_starts, bin_stops, a_bin, b_bin, 1e-12, ev_edges, tm_edges, 4
    )
    assert want.sum() > 0
    assert_array_equal(got, want)  # discrete histogram counts


def test_p3_07_shallow_hom_underflow_floor_and_own_count_ratios():
    """P3-07: Shallow sites with tiny e must not underflow hom00/hom11 to 0.0 or break homozygous neutrality."""
    # n=28, a=28, e=1e-12 -> l_hom00 = 28 * log(1e-12) = -773.67 < -745 (previously underflowed to 0.0!).
    # n=26, a=26, e=1e-12 -> l_hom00 = -718.4 (subnormal float64; previously distorted ratios!).
    # Also verify exact e=0.0 still gives 0.0.
    called = np.array([[28, 26, 4], [28, 26, 4]], dtype=np.int32)
    alt = np.array([[28, 26, 4], [0, 0, 0]], dtype=np.int32)
    error = np.array([1e-12, 0.0], dtype=np.float64)
    # Build a small read-class table with deep=32.
    deep = 32
    nmax = 32
    n_classes = 3
    cls = np.zeros((nmax + 1, nmax + 1), dtype=np.int64)
    within = np.zeros((nmax + 1, nmax + 1), dtype=np.float64)
    for tot in range(nmax + 1):
        for f in range(tot + 1):
            cls[tot, f] = f % n_classes
            within[tot, f] = 1.0 / (tot + 1)

    rows = np.array([0, 0, 1], dtype=np.int64)
    pairs = np.array([28 * deep + 28, 26 * deep + 26, 28 * deep + 28], dtype=np.int64)
    base = np.zeros((len(rows), 1, 4, n_classes), dtype=np.float64)
    shared_reads._class_likelihood_bases(rows, pairs, error, cls, within, deep, base)

    # Row 0 (e=1e-12): hom00 at (28, 28) and (26, 26) must be strictly positive (floored at exp(-600)) and uniform across classes.
    assert np.all(base[0, 0, 0] > 0.0)
    assert np.all(base[1, 0, 0] > 0.0)
    assert_allclose(base[0, 0, 0], base[0, 0, 0, 0], **_TOL)
    assert_allclose(base[1, 0, 0], base[1, 0, 0, 0], **_TOL)
    # Row 1 (e=0.0): exact zero remains 0.0.
    assert_array_equal(base[2, 0, 0], np.zeros(n_classes))


@pytest.mark.parametrize("inv", [1e-11, 1e-8, 1e-6, 1e-5])
def test_p3_09_o1_stirling_betabinom_matches_exact_rising_sum(inv):
    """P3-09: Both evidence/likelihoods.py and shared/observation.py match exact rising sums in O(1) even at depth=50000."""
    ref = np.array([[0, 5, 100, 1500, 25000], [1, 12, 300, 2000, 18000]], dtype=np.int64)
    alt = np.array([[0, 7, 120, 1700, 25000], [0, 8, 250, 1900, 22000]], dtype=np.int64)
    error = np.array([0.01, 0.02], dtype=np.float64)
    balance = np.array([0.48, 0.55], dtype=np.float64)

    # 1. shared.observation.count_log_likelihoods
    got_ll = shared_obs.count_log_likelihoods(ref, alt, error, balance, inv)

    def _exact_het(r_i, a_i, bal, iv):
        d_i = r_i + a_i
        if d_i == 0:
            return 0.0
        ks_a = np.arange(a_i, dtype=np.float64)
        ks_r = np.arange(r_i, dtype=np.float64)
        ks_d = np.arange(d_i, dtype=np.float64)
        return float(
            np.log(bal + ks_a * iv).sum() + np.log((1.0 - bal) + ks_r * iv).sum() - np.log1p(ks_d * iv).sum()
        )

    want_het = np.empty(ref.shape, dtype=np.float64)
    for s in range(ref.shape[0]):
        for j in range(ref.shape[1]):
            want_het[s, j] = _exact_het(int(ref[s, j]), int(alt[s, j]), float(balance[s]), inv)
    assert_allclose(got_ll[:, :, 1], want_het, **_TOL)

    # 2. evidence.likelihoods.likelihoods_by_sample (normalized probs from _cell_probs_fast)
    counts = np.ascontiguousarray(np.stack((ref, alt), axis=-1), dtype=np.int32)
    got_p = ev_lik.likelihoods_by_sample(counts, error, balance, inv, 64)
    shifted = got_ll - got_ll.max(axis=-1, keepdims=True)
    want_p = np.exp(shifted)
    want_p /= want_p.sum(axis=-1, keepdims=True)
    want_p[(ref + alt) == 0] = 1.0 / 3.0
    assert_allclose(got_p, want_p, **_TOL)

    # 3. Degenerate balance in {0.0, 1.0} stays finite/correct.
    deg_ll = shared_obs.count_log_likelihoods(ref[:1, :3], alt[:1, :3], error[:1], np.array([0.0]), inv)
    assert np.isfinite(deg_ll[0, 0, 1])


def test_p3_10_observation_task_cores_and_pilot_frozen_zero_copy():
    """P3-10: observation task requests >1 core for parallel _scan_pairs, and pilot decode_units works without copying inputs."""
    ctx = SimpleNamespace(
        root="/tmp/unused",
        resolved=None,
        maps=None,
        ties=None,
        manifest={"contigs": ["chr1"]},
        cores=16,
    )
    t = obs_tasks.task(TaskKey("observation", "run", "run"), ctx)
    assert t.resources.max_cores == 16

    # Verify decode_units preserves results and doesn't mutate writeable inputs.
    rng = np.random.default_rng(45110)
    n, l_sites, k = 3, 20, 2
    gl = np.ascontiguousarray(rng.uniform(0.1, 1.0, size=(n, l_sites, 3)), dtype=np.float64)
    gl /= gl.sum(axis=-1, keepdims=True)
    bg = np.full((n, l_sites), 1.0 / 3.0, dtype=np.float64)
    obs = np.ones((n, l_sites), dtype=np.bool_)
    latent = rng.integers(0, 2, size=(k, l_sites), dtype=np.int8)
    cohort = np.full((n, l_sites, 2), 0.25, dtype=np.float64)
    grid = np.array([1e-4, 1e-3, 1e-2], dtype=np.float64)
    gl_copy = gl.copy()
    u_ll, u_cells = obs_pilot.decode_units(
        gl, bg, obs, latent, cohort=cohort, decode_rate=1e-4, grid=grid,
        unknown_entry=5.0, snps_per_bin=5, switch_penalty=3.0,
    )
    assert gl.flags.writeable  # caller's original array remains writeable
    assert_array_equal(gl, gl_copy)
    assert u_ll.shape == (n, len(grid))
    assert np.all(np.isfinite(u_ll))
    assert np.all(u_cells >= 0)


def test_p3_11_cal_assign_chunking_and_deep_site_leakage_o_log_d(monkeypatch):
    """P3-11: Sample-chunked _cal_assign_binned_kernel matches unchunked, and O(log d) deep leakage matches exact sum."""
    rng = np.random.default_rng(45111)
    n, length, k = 10, 40, 4
    logl = np.ascontiguousarray(rng.normal(-1.5, 1.0, size=(n, length, 3)), dtype=np.float64)
    cohort = np.ascontiguousarray(np.full((n, length, 2), 0.25, dtype=np.float64))
    rows = np.ascontiguousarray(rng.choice([-1, 0, 1], size=(k, length), p=[0.15, 0.425, 0.425]), dtype=np.int64)
    coh_ll, one_ref, one_alt, f_idx, s_idx = shared_cal._site_log_terms(logl, cohort, k)
    bin_starts = np.array([0, 10, 20, 30], dtype=np.int64)
    bin_stops = np.array([10, 20, 30, 40], dtype=np.int64)
    penalties = np.full(3, 4.0, dtype=np.float64)

    ref_out = shared_cal._cal_assign_binned_kernel(
        logl, coh_ll, one_ref, one_alt, rows, bin_starts, bin_stops, f_idx, s_idx, penalties, 2.0, 1e-9
    )
    # Force chunking to 2 samples per chunk.
    n_states = len(f_idx) + k + 1
    monkeypatch.setattr(shared_cal, "_CAL_EM_BUDGET_BYTES", 2 * len(bin_starts) * n_states * 8)
    chk_out = shared_cal._cal_assign_binned_kernel(
        logl, coh_ll, one_ref, one_alt, rows, bin_starts, bin_stops, f_idx, s_idx, penalties, 2.0, 1e-9
    )
    for idx in (0, 1, 3, 4):
        assert_array_equal(chk_out[idx], ref_out[idx])  # discrete indices
    assert_allclose(chk_out[2], ref_out[2], **_TOL)

    # Deep-site leakage O(log d) vs direct O(d) exact sum across realistic and extreme depths.
    for d, eps, h, freqs in (
        (300, 0.02, 0.5, (0.4, 0.4, 0.2)),
        (1000, 0.05, 0.45, (0.3, 0.5, 0.2)),
        (5000, 0.15, 0.52, (0.25, 0.5, 0.25)),
        (10000, 0.01, 0.5, (0.45, 0.1, 0.45)),
    ):
        lf0, lf1, lf2 = map(math.log, freqs)
        le, l1e = math.log(eps), math.log(1.0 - eps)
        lh, l1h = math.log(h), math.log(1.0 - h)
        got = site_quality._deep_het_leakage(np.int64(d), lf0, lf1, lf2, le, l1e, lh, l1h)
        # Direct O(d) exact reference.
        lgd = math.lgamma(d + 1.0)
        het_ref = 0.0
        ws = {}
        for a in range(d + 1):
            r = d - a
            l0 = lf0 + a * le + r * l1e
            l1 = lf1 + a * lh + r * l1h
            l2 = lf2 + a * l1e + r * le
            m = max(l0, l1, l2)
            e0, e1, e2 = math.exp(l0 - m), math.exp(l1 - m), math.exp(l2 - m)
            w = (e0 * a + e2 * r) / (e0 + e1 + e2)
            prob = math.exp(lgd - math.lgamma(a + 1.0) - math.lgamma(r + 1.0) + a * lh + r * l1h)
            het_ref += prob * w
            if a in (0, 1, d - 1, d):
                ws[a] = w
        want = (het_ref, ws[0], ws[1], ws[d - 1], ws[d])
        assert_allclose(got, want, **_TOL)


def test_p3_12_fit_sample_saddle_vs_ril_and_fit_shared_swap_symmetry(monkeypatch):
    """P3-12: _fit_sample escapes [inf, inf] saddles without collapsing RIL [finite, inf] fits;
    fit_shared tie-break is REF/ALT swap-invariant on exact log-likelihood ties."""
    from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters

    # 1. Verify _fit_sample triggers ridge escape on a saddle ([inf, inf]) independently of
    #    the estimated error variance. The histogram has 40 observations in each class.
    depth = np.array([10, 10, 10, 10], dtype=np.int64)
    alt = np.array([0, 5, 10, 1], dtype=np.int64)
    hist = np.array([40.0, 40.0, 40.0, 2.0], dtype=np.float64)
    shared_stub = SimpleNamespace(
        error_logit=np.array([math.log(0.02 / 0.98)], dtype=np.float64),
        balance_logit=np.array([0.0], dtype=np.float64),
        mixing=np.array([[0.0, 20.0]], dtype=np.float64),
        heterozygote_log_concentration=None,
        heterozygote_inverse_concentration=0.0,
    )

    def _run_case(first_var):
        import scipy.optimize as sp_opt

        orig_prof = rm_fit._profile_effect_variances
        orig_min = sp_opt.minimize
        state = {"prof": 0, "min": 0}

        def _spy_prof(vector, histogram, d, a, bounds, sym_vector=None):
            state["prof"] += 1
            if state["prof"] == 1:
                return np.asarray(first_var, dtype=np.float64)
            return orig_prof(vector, histogram, d, a, bounds, sym_vector=sym_vector)

        def _fake_min(fun, x0, *args, **kwargs):
            state["min"] += 1
            if state["min"] == 1:
                x_stuck = np.array([math.log(0.02 / 0.98), 0.0, 0.0, 20.0], dtype=np.float64)
                return SimpleNamespace(x=x_stuck, fun=1e6, success=True, jac=np.zeros(4))
            return orig_min(fun, x0, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(rm_fit, "_profile_effect_variances", _spy_prof)
            mp.setattr(rm_fit, "minimize", _fake_min)
            res = rm_fit._fit_sample((0, hist), depth, alt, shared_stub, prior=None)
        return res, state

    # Saddle returns [inf, inf] -> triggers ridge escape and recovers finite interior fit.
    (vec_sad, var_sad, _, _), st_sad = _run_case([np.inf, np.inf])
    assert st_sad["min"] >= 2 and st_sad["prof"] == 2
    assert np.all(np.isfinite(vec_sad)) and np.all(np.isfinite(var_sad))

    # The very same three-class histogram and stationary point used to
    # lose the better basin on a finite variance report alone. Allow numerical
    # variation far below the gap between modes.
    for error_var in (0.05, 999999.0, 1000001.0):
        (vec, var, _, _), counts = _run_case([error_var, np.inf])
        assert counts["min"] >= 2
        assert_allclose(vec, vec_sad, rtol=1e-9, atol=1e-10)
        assert_allclose(var, var_sad, rtol=1e-9, atol=1e-10)

    # 2. Exercise real fit_shared exact-tie selection under REF/ALT swap:
    #    Candidate A has u_skew = +0.5 (|u_skew|=0.5), Candidate B has u_skew = -0.9 (|u_skew|=0.9).
    #    Old asymmetric tuple(vector) flipped winner under REF/ALT swap (-0.9 vs +0.5 -> -0.5 vs +0.9);
    #    symmetric tie-break picks Candidate A (|u_skew|=0.5) in BOTH orientations!
    h_tie = np.array([[40.0, 40.0, 40.0, 2.0]], dtype=np.float64)
    cfg = ReadModelParameters(em_starts=((0.02, 0.5), (0.04, 0.5)))

    def _run_fit_shared_tie(swapped: bool):
        sign = -1.0 if swapped else 1.0
        # Keep |q_a - q_b| < 5e-3 (non-distinct) so fit_shared selects directly via the tie-break key.
        v_sym_a = np.array([-3.5, sign * 0.001, 0.0, sign * 0.5], dtype=np.float64)
        v_sym_b = np.array([-3.5, -sign * 0.001, 0.0, -sign * 0.9], dtype=np.float64)
        idx = {"k": 0}

        def _fake_em(h, d, a, init, c):
            from scipy.special import expit

            k = idx["k"]
            idx["k"] += 1
            vs = v_sym_a if k == 0 else v_sym_b
            e_p = float(expit(vs[0]))
            q_p = e_p + (1.0 - 2.0 * e_p) * float(expit(vs[1]))
            p1 = float(expit(vs[2]))
            p_hom = float(expit(-vs[2]))
            p0 = p_hom * float(expit(vs[3]))
            p2 = p_hom * float(expit(-vs[3]))
            return {
                "error": e_p,
                "heterozygote_alt": q_p,
                "mixture": np.array([[p0, p1, p2]], dtype=np.float64),
                "log_likelihood": -100.0,
                "iterations": 1,
            }

        def _fake_refine(init_sym, h, d, a):
            # Return exact mirror-symmetric vectors so |vs[1]| is bit-identical across candidates.
            vs = v_sym_a if idx["k"] == 1 else v_sym_b
            return vs.copy(), 1, True, "CONVERGED"

        def _fake_obj(vs, h, d, a):
            return 100.0 / float(h.sum()), np.zeros_like(vs)

        with monkeypatch.context() as mp:
            mp.setattr(rm_fit, "_em", _fake_em)
            mp.setattr(rm_fit, "_refine_shared", _fake_refine)
            mp.setattr(rm_fit, "_shared_objective_sym", _fake_obj)
            return rm_fit.fit_shared(h_tie, depth, alt, cfg)

    fit_fwd = _run_fit_shared_tie(swapped=False)
    fit_rev = _run_fit_shared_tie(swapped=True)
    # Candidate A (|balance_logit|=0.001, |u_skew|=0.5) wins in BOTH orientations with mirrored sign.
    assert_allclose(fit_fwd.balance_logit[0], 0.001, **_TOL)
    assert_allclose(fit_rev.balance_logit[0], -0.001, **_TOL)
    _, u_skew_fwd = rm_fit._mixing_to_sym(fit_fwd.mixing[0, 0], fit_fwd.mixing[0, 1])
    _, u_skew_rev = rm_fit._mixing_to_sym(fit_rev.mixing[0, 0], fit_rev.mixing[0, 1])
    assert_allclose(u_skew_fwd, 0.5, **_TOL)
    assert_allclose(u_skew_rev, -0.5, **_TOL)


def test_p3_13_nonvcf_balanced_endpoints_step_inward():
    """P3-13: Balanced opposing [0, -1] alleles return None from _resolved so non-VCF path falls back to full sites."""
    # Endpoints are opposing (A/C, C/A) -> balanced/unresolved on endpoints alone.
    ref_full = ["A", "A", "C", "C"]
    alt_full = ["C", "G", "T", "A"]
    assert ev_tasks._search_alleles_reversed_resolved([ref_full[0], ref_full[-1]], [alt_full[0], alt_full[-1]]) is None
    # Interior pair (1, 2) = (A/G, C/T): key1=(A,G) < key2=(C,T) -> False; under global swap (G/A, T/C) -> True!
    assert ev_tasks._search_alleles_reversed_resolved(ref_full, alt_full) is False
    assert ev_tasks._search_alleles_reversed_resolved(alt_full, ref_full) is True
    # Mirror invariant: reversing site order preserves orientation.
    assert ev_tasks._search_alleles_reversed_resolved(ref_full[::-1], alt_full[::-1]) is False
    assert ev_tasks._search_alleles_reversed_resolved(alt_full[::-1], ref_full[::-1]) is True


def test_p3_14_missed_likelihoods_resident_columns_bool_mask_and_slice():
    """P3-14: MissedLikelihoods.resident_columns accepts bool masks and slices without int64 coercion bugs."""
    rng = np.random.default_rng(45114)
    n, l_sites = 4, 8
    raw = rng.uniform(0.1, 1.0, size=(n, l_sites, 3))
    raw /= raw.sum(axis=-1, keepdims=True)
    rates = np.linspace(-0.1, 0.2, l_sites)
    ov_sites = np.array([1, 5], dtype=np.int64)
    ov_gl = np.full((n, 2, 3), 1.0 / 3.0, dtype=np.float64)
    ov_gl[:, 0] = [0.9, 0.05, 0.05]

    class _ResidentSource:
        shape = raw.shape

        def __getitem__(self, item):
            return raw[item]

        def resident_columns(self, columns, samples=slice(None)):
            return raw[samples][:, columns]

    from haplotype_reconstruction.contracts.likelihoods import gather_likelihoods

    view = shared_obs.MissedLikelihoods(_ResidentSource(), rates, override_sites=ov_sites, override_gl=ov_gl)
    mask = np.array([False, True, False, False, False, True, False, True], dtype=np.bool_)
    sub_mask = view.resident_columns(mask)
    sub_idx = view.resident_columns(np.flatnonzero(mask))
    assert sub_mask.shape == (n, 3, 3)
    assert_allclose(gather_likelihoods(sub_mask, slice(None)), gather_likelihoods(sub_idx, slice(None)), **_TOL)

    sub_sl = view.resident_columns(slice(1, 6, 2))
    sub_sl_idx = view.resident_columns(np.array([1, 3, 5], dtype=np.int64))
    assert sub_sl.shape == (n, 3, 3)
    assert_allclose(gather_likelihoods(sub_sl, slice(None)), gather_likelihoods(sub_sl_idx, slice(None)), **_TOL)


def test_p3_15_sample_quality_code_ceiling_overflow_fallback():
    """P3-15: Depths >= SAMPLE_CODE (2^20) fall back to exact structured keys without silent int64 wrap-around."""
    big_d = (1 << 20) + 17
    big_k = (1 << 20) + 5
    # Verify _Collector._weigh and finish handle depths >= 2^20 cleanly (and mixed with normal depths).
    rs_stub = SimpleNamespace(
        consumer_curve=lambda: (np.array([0, 100], dtype=np.int64), np.array([0.0]), 0),
        applied_tail=None,
        range_bp=0,
    )
    col = sample_quality._Collector(
        n_samples=2, error_rate=0.01, level=1e-4, heterozygote_balance=0.5, read_sharing=rs_stub,
        region_bounds=np.array([500], dtype=np.int64),
    )
    # First batch within _CODE, second batch exceeding _CODE (exercises mid-stream upgrade from int64 to structured).
    col._weigh(
        np.array([0], dtype=np.int64),
        np.array([100], dtype=np.int64),
        np.array([1], dtype=np.int64),
        np.array([25], dtype=np.int64),
        np.array([2], dtype=np.int64),
        (np.zeros(0, np.int64), np.zeros(0, np.int64)),
    )
    col._weigh(
        np.array([1, 1], dtype=np.int64),
        np.array([600, 600], dtype=np.int64),
        np.array([0, 0], dtype=np.int64),
        np.array([big_d, big_d], dtype=np.int64),
        np.array([big_k, big_k], dtype=np.int64),
        (np.zeros(0, np.int64), np.zeros(0, np.int64)),
    )
    hist, _, _ = col.finish()
    samples_out, regions_out, orient_out, d_out, k_out, w_out = hist
    assert_array_equal(samples_out, [0, 1])
    assert_array_equal(regions_out, [0, 1])
    assert_array_equal(orient_out, [1, 0])
    assert_array_equal(d_out, [25, big_d])
    assert_array_equal(k_out, [2, big_k])
    assert_allclose(w_out, [1.0, 2.0], **_TOL)

    # Negative depth must raise ValueError rather than silently corrupting bit fields.
    with pytest.raises(ValueError, match="non-negative"):
        col._weigh(
            np.array([0], dtype=np.int64),
            np.array([100], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([-1], dtype=np.int64),
            np.array([0], dtype=np.int64),
            (np.zeros(0, np.int64), np.zeros(0, np.int64)),
        )
