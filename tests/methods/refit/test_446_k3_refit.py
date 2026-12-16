"""v4.46.0 regression tests for Batch A (Refit 2a + 2b + 2c): O(K^3 log K) founder refit.

Covers:
- Refit 2a: O(1) precomputed ``sup_up``/``sup_dn`` support subtraction vs ``_support`` on fractional carrier masses,
  and skipping unused ``table[a, a, 1]`` in ``_table_is_finite`` / ``refit_alleles``.
- Refit 2b: top-tie-class-first (``C_1``-first) conflict checking and leading singleton prefix, plus 1-factorization
  (``K = 8..30``, ``finite = True/False``) and single-class ``safe[]`` certification parity.
- Refit 2c: exact O(1) ``(finite_sum, ninf_count)`` helpers (``_build_row_sums``, ``_row_flip_gain_o1``,
  ``_two_row_gain_o1``) against exact direct evaluation with ``-inf``, and sticky ``ninf = -1`` sentinel on
  ``+inf`` / ``NaN``.
- Symmetries: ``0/1`` REF/ALT swap equivariance and row-permutation invariance on random sites (incl. 20% zero GLs).
- Overload hygiene: zero undeclared overloads, zero duplicate overloads, zero stale ``_OVERLOADS`` keys.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.science.refit import refit as R
from haplotype_reconstruction.science.shared.parameters import RELEASE_LOG_ODDS

# Float tolerance well above summation/subtraction ULP drift and far below any nat-scale or 0.5-supporter boundary.
RTOL = 1e-9
ATOL = 1e-10

_THR = np.array([np.inf, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)


def _exact_two_row_gain(table: np.ndarray, alleles: np.ndarray, a: int, b: int, kind: int) -> float:
    """Reference O(K) two-row gain matching v4.45.0 ``_two_row_gain`` / ``_swap_gain``."""
    xa, xb = int(alleles[a]), int(alleles[b])
    if xa < 0 or xb < 0 or (kind == 0) != (xa != xb):
        return -math.inf
    if kind == 0:
        lo, hi = (a, b) if a < b else (b, a)
        xlo, xhi = int(alleles[lo]), int(alleles[hi])
        with np.errstate(invalid="ignore"):
            change = (table[lo, lo, 2 * xhi] - table[lo, lo, 2 * xlo]) + (
                table[hi, hi, 2 * xlo] - table[hi, hi, 2 * xhi]
            )
            for p in range(len(alleles)):
                other = int(alleles[p])
                if p == lo or p == hi or other < 0:
                    continue
                u, v = (lo, p) if lo < p else (p, lo)
                change += table[u, v, xhi + other] - table[u, v, xlo + other]
                u, v = (hi, p) if hi < p else (p, hi)
                change += table[u, v, xlo + other] - table[u, v, xhi + other]
        return float(change)
    work = alleles.copy()
    first = float(R._flip_gain(table, work, a))
    work[a] = 1 - work[a]
    second = float(R._flip_gain(table, work, b))
    return first + second


def _assert_gain_match(got: float, want: float, ctx: str = "") -> None:
    if math.isnan(want):
        assert math.isnan(got), f"{ctx}: expected NaN, got {got}"
    elif math.isinf(want):
        assert got == want, f"{ctx}: expected {want}, got {got}"
    else:
        assert math.isfinite(got), f"{ctx}: expected {want}, got {got}"
        assert_allclose(got, want, rtol=RTOL, atol=ATOL, err_msg=ctx)


def _one_factorization(k: int) -> list[list[tuple[int, int]]]:
    """Circle-method 1-factorization of K_k (even k): ``k - 1`` disjoint perfect matchings."""
    assert k % 2 == 0 and k >= 2
    ring = list(range(k - 1))
    fixed = k - 1
    matchings: list[list[tuple[int, int]]] = []
    for _ in range(k - 1):
        m = [(min(fixed, ring[0]), max(fixed, ring[0]))]
        for t in range(1, k // 2):
            u, v = ring[t], ring[k - 1 - t]
            m.append((min(u, v), max(u, v)))
        matchings.append(m)
        ring = ring[1:] + ring[:1]
    return matchings


def _brute_single_class_conflicts(
    table: np.ndarray,
    col: np.ndarray,
    together: np.ndarray,
    favour: np.ndarray,
    favour_high: np.ndarray,
    pairs: list[tuple[int, int]],
    kinds: list[int],
    gains: np.ndarray,
    sup_a: np.ndarray,
    sup_b: np.ndarray,
    need_a: np.ndarray,
    need_b: np.ndarray,
    thrs: np.ndarray,
    move_supporters: int,
    signed: bool,
    finite: bool,
) -> tuple[bool, np.ndarray]:
    """Exact quadratic reference for one tie class without ``safe[]`` pruning."""
    k = len(col)
    m = len(pairs)
    marked = np.zeros(k, dtype=np.bool_)
    if m <= 1:
        return False, marked
    uses = np.zeros(k, dtype=np.int64)
    for a, b in pairs:
        uses[a] += 1
        uses[b] += 1
    found = False
    for a, b in pairs:
        if uses[a] > 1 or uses[b] > 1:
            marked[a] = marked[b] = True
            found = True
    for p in range(m):
        a1, b1 = pairs[p]
        if uses[a1] > 1 or uses[b1] > 1:
            continue
        for q in range(m):
            if q == p:
                continue
            a2, b2 = pairs[q]
            if not any(R._painted_together(together, u, v) for u in (a1, b1) for v in (a2, b2)):
                continue
            if finite:
                w = sum(float(R._pair_curvature(table, col, u, v)) for u in (a2, b2) for v in (a1, b1))
                g2 = float(gains[q]) + w
                g1 = float(gains[p]) + w
            else:
                c1 = col.copy()
                R._apply_two_row(c1, a1, b1, kinds[p])
                g2 = _exact_two_row_gain(table, c1, a2, b2, kinds[q])
                c2 = col.copy()
                R._apply_two_row(c2, a2, b2, kinds[q])
                g1 = _exact_two_row_gain(table, c2, a1, b1, kinds[p])
            ok = bool(R._passes(g2, float(thrs[q]), signed)) and bool(R._passes(g1, float(thrs[p]), signed))
            if ok and move_supporters > 0:
                xa1, xb1, xa2, xb2 = int(col[a1]), int(col[b1]), int(col[a2]), int(col[b2])
                checks = (
                    (need_a[q], sup_a[q], a2, xa2 == 0, (a1, b1), (xa1, xb1)),
                    (need_b[q], sup_b[q], b2, xb2 == 0, (a1, b1), (xa1, xb1)),
                    (need_a[p], sup_a[p], a1, xa1 == 0, (a2, b2), (xa2, xb2)),
                    (need_b[p], sup_b[p], b1, xb1 == 0, (a2, b2), (xa2, xb2)),
                )
                for need, base, row, up, (u, v), (xu, xv) in checks:
                    if need:
                        val = float(base) + float(
                            R._pair_support_delta(favour, favour_high, together, row, u, xu, up)
                            + R._pair_support_delta(favour, favour_high, together, row, v, xv, up)
                        )
                        if int(R._count(val)) < move_supporters:
                            ok = False
                            break
            if not ok:
                marked[a1] = marked[b1] = marked[a2] = marked[b2] = True
                found = True
    return found, marked


def _run_site(calls, pairs, gl_rows, *, thresholds=_THR, sweeps=1, min_supporters=2, reverse=False,
              release_log_odds=float("-inf"), masses=None, signed=True, cohort_alt=0.5):
    calls_arr = np.asarray(calls, dtype=np.int8).reshape(-1, 1)
    n = len(pairs)
    first = np.array([[a] for a, _ in pairs], dtype=np.int16).reshape(n, 1)
    second = np.array([[b] for _, b in pairs], dtype=np.int16).reshape(n, 1)
    gl = np.asarray(gl_rows, dtype=np.float64).reshape(n, 1, 3)
    gl = np.ascontiguousarray(gl / gl.sum(axis=2, keepdims=True))
    gl.flags.writeable = False
    obs = np.ones((n, 1), dtype=np.bool_)
    obs.flags.writeable = False
    kw = {}
    if masses is not None:
        mf, ms, mp = masses
        kw = dict(mass_first=mf.reshape(n, 1), mass_second=ms.reshape(n, 1), pair_mass=mp.reshape(n, 1))
    return R.refit_alleles(
        calls_arr, first, second, gl, obs, np.array([0], dtype=np.int64),
        thresholds=thresholds, cohort_alt=np.array([cohort_alt], dtype=np.float64),
        coordinate_sweeps=sweeps, min_supporters=min_supporters,
        release_log_odds=release_log_odds, reverse=reverse, signed=signed, **kw,
    )[0][:, 0]


@pytest.mark.method_unit("fr02")
def test_refit_2a_precomputed_support_matches_direct_on_fractional_masses():
    """O(1) ``sup_up``/``sup_dn`` subtraction matches ``_support`` for all 4 allele combinations and fractional masses."""
    rng = np.random.default_rng(44601)
    for k in (2, 4, 8, 15):
        for _ in range(15):
            favour = np.zeros((k, k, 6), dtype=np.float64)
            favour_high = np.zeros((k, k, 4), dtype=np.float64)
            together = np.zeros((k, k), dtype=np.bool_)
            for a in range(k):
                for b in range(a, k):
                    if rng.random() < 0.7:
                        together[a, b] = True
                        favour[a, b] = rng.uniform(0.0, 2.5, size=6)
                        if a != b:
                            favour_high[a, b] = rng.uniform(0.0, 2.5, size=4)
            alleles = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=k, p=[0.15, 0.425, 0.425])
            sup_up = np.empty(k, dtype=np.float64)
            sup_dn = np.empty(k, dtype=np.float64)
            for row in range(k):
                if alleles[row] >= 0:
                    sup_up[row] = R._support(favour, favour_high, together, alleles, row, -1, True)
                    sup_dn[row] = R._support(favour, favour_high, together, alleles, row, -1, False)
            for a in range(k):
                xa = int(alleles[a])
                if xa < 0:
                    continue
                for b in range(a + 1, k):
                    xb = int(alleles[b])
                    if xb < 0 or not together[a, b]:
                        continue
                    up_a = xa == 0
                    up_b = xb == 0
                    got_a = (sup_up[a] if up_a else sup_dn[a]) - favour[a, b, 2 * xb + (0 if up_a else 1)]
                    got_b = (sup_up[b] if up_b else sup_dn[b]) - favour_high[a, b, 2 * xa + (0 if up_b else 1)]
                    if xa != xb:
                        want_a = R._support(favour, favour_high, together, alleles, a, b, xb == 1)
                        want_b = R._support(favour, favour_high, together, alleles, b, a, xa == 1)
                    else:
                        shared = favour[a, b, 4 if xa == 0 else 5]
                        got_a += shared
                        got_b += shared
                        want_a = shared + R._support(favour, favour_high, together, alleles, a, b, xa == 0)
                        want_b = shared + R._support(favour, favour_high, together, alleles, b, a, xa == 0)
                    assert_allclose(got_a, want_a, rtol=RTOL, atol=ATOL)
                    assert_allclose(got_b, want_b, rtol=RTOL, atol=ATOL)

    # End-to-end fractional pair-flip support threshold (1.4 rounds to 1 < 2; 1.7 rounds to 2 >= 2)
    # and swap asymmetric track masses (a=0 has mass 0.9, b=1 has mass 0.1 -> swap blocked).
    pairs = [(0, 1), (0, 1)]
    gl_pf = [[0.01, 0.01, 0.98], [0.01, 0.01, 0.98]]
    ones = np.ones(2)
    assert_array_equal(_run_site([0, 0], pairs, gl_pf, masses=(ones, ones, np.array([1.0, 0.4]))), [0, 0])
    assert_array_equal(_run_site([0, 0], pairs, gl_pf, masses=(ones, ones, np.array([1.0, 0.7]))), [1, 1])

    # Swap (0, 1) with alleles [0, 1, 0]: (0, 1) has l0 > l1 (favour_high[0, 1, 1] = 2.0), which MUST be subtracted
    # from sup_dn[1]; l2 = -20 blocks 0->1 single flip, threshold 24 blocks 1->0 (gain 23.02) and 2->1 (gain 7), while
    # swap (0, 1) gains 53 > 48. Row 1's (1, 2) support 2*0.7=1.4 -> 1 < 2 blocks; 2*0.9=1.8 -> 2 >= 2 swaps.
    swap_pairs = [(0, 1), (0, 1), (0, 2), (0, 2), (1, 2), (1, 2)]
    swap_gl = [
        [math.exp(0.01), 1.0, math.exp(-20.0)],
        [math.exp(0.01), 1.0, math.exp(-20.0)],
        [math.exp(-15.0), 1.0, math.exp(-15.0)],
        [math.exp(-15.0), 1.0, math.exp(-15.0)],
        [1.0, math.exp(-11.5), math.exp(-23.0)],
        [1.0, math.exp(-11.5), math.exp(-23.0)],
    ]
    thr = np.array([np.inf, 24.0, 24.0, 24.0, 24.0, 24.0, 24.0], dtype=np.float64)
    mf_low = np.array([1.0, 1.0, 1.0, 1.0, 0.7, 0.7])
    ms_ones = np.ones(6)
    assert_array_equal(_run_site([0, 1, 0], swap_pairs, swap_gl, thresholds=thr, masses=(mf_low, ms_ones, ms_ones)),
                       [0, 1, 0])
    mf_hi = np.array([1.0, 1.0, 1.0, 1.0, 0.9, 0.9])
    assert_array_equal(_run_site([0, 1, 0], swap_pairs, swap_gl, thresholds=thr, masses=(mf_hi, ms_ones, ms_ones)),
                       [1, 0, 0])


@pytest.mark.method_unit("fr02")
def test_refit_2a_unused_diag_het_stays_finite():
    """Unused ``table[a, a, 1]`` (homozygote dosage 1) does not disable the finite fast path."""
    table = np.zeros((4, 4, 3), dtype=np.float64)
    for bad in (-np.inf, np.inf, np.nan):
        table[:] = -1.0
        for a in range(4):
            table[a, a, 1] = bad
        assert bool(R._table_is_finite(table)) is True
        # Any reachable entry being non-finite flips to False.
        for coord in ((0, 0, 0), (2, 2, 2), (0, 1, 0), (1, 3, 1), (2, 3, 2)):
            t2 = table.copy()
            t2[coord] = bad
            assert bool(R._table_is_finite(t2)) is False

    # End-to-end: homozygous (0, 0) sample with P(reads | het) == 0.0 matches finite P(reads | het).
    pairs = [(0, 0), (0, 0), (1, 1), (1, 1), (0, 1), (0, 1)]
    gl_zero_het = [
        [0.05, 0.0, 0.95],
        [0.05, 0.0, 0.95],
        [0.95, 0.0, 0.05],
        [0.95, 0.0, 0.05],
        [0.05, 0.90, 0.05],
        [0.05, 0.90, 0.05],
    ]
    gl_fin_het = [list(row) for row in gl_zero_het]
    for i in range(4):
        gl_fin_het[i][1] = 0.02
    assert_array_equal(_run_site([0, 0], pairs, gl_zero_het, sweeps=3), _run_site([0, 0], pairs, gl_fin_het, sweeps=3))


@pytest.mark.method_unit("fr04")
def test_refit_2c_nonfinite_o1_gains_match_exact_and_sentinel():
    """O(1) non-finite row-flip and two-row gains match exact evaluation on ``-inf`` and poison to ``NaN`` on ``+inf``/``NaN``."""
    rng = np.random.default_rng(44602)
    for k in (4, 7, 10):
        cf = np.empty(k, dtype=np.float64)
        cn = np.empty(k, dtype=np.int64)
        af = np.empty(k, dtype=np.float64)
        an = np.empty(k, dtype=np.int64)
        for _ in range(30):
            table = np.zeros((k, k, 3), dtype=np.float64)
            for a in range(k):
                for b in range(a, k):
                    for g in range(3):
                        table[a, b, g] = -np.inf if rng.random() < 0.25 else rng.uniform(-10.0, 0.0)
            alleles = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=k, p=[0.1, 0.45, 0.45])
            R._build_row_sums(table, alleles, cf, cn, af, an)
            called = [r for r in range(k) if alleles[r] >= 0]
            for r in called:
                _assert_gain_match(
                    float(R._row_flip_gain_o1(r, table, alleles, cf, cn, af, an, -1, -1)),
                    float(R._flip_gain(table, alleles, r)),
                    f"flip r={r}",
                )
                for p1 in called:
                    if p1 == r:
                        continue
                    w1 = alleles.copy()
                    w1[p1] = 1 - w1[p1]
                    _assert_gain_match(
                        float(R._row_flip_gain_o1(r, table, alleles, cf, cn, af, an, p1, -1)),
                        float(R._flip_gain(table, w1, r)),
                        f"flip r={r} p1={p1}",
                    )
            if len(called) >= 3:
                r, p1, p2 = int(called[0]), int(called[1]), int(called[2])
                w2 = alleles.copy()
                w2[p1] = 1 - w2[p1]
                w2[p2] = 1 - w2[p2]
                _assert_gain_match(
                    float(R._row_flip_gain_o1(r, table, alleles, cf, cn, af, an, p1, p2)),
                    float(R._flip_gain(table, w2, r)),
                    f"flip r={r} p1={p1} p2={p2}",
                )
            for ia, a in enumerate(called):
                for b in called[ia + 1 :]:
                    kind = 0 if alleles[a] != alleles[b] else 1
                    _assert_gain_match(
                        float(R._two_row_gain_o1(a, b, kind, table, alleles, cf, cn, af, an, -1, -1)),
                        _exact_two_row_gain(table, alleles, a, b, kind),
                        f"two ({a},{b}) k={kind}",
                    )
                    # Reversed pair order (b, a) and mismatched kind.
                    _assert_gain_match(
                        float(R._two_row_gain_o1(b, a, kind, table, alleles, cf, cn, af, an, -1, -1)),
                        _exact_two_row_gain(table, alleles, b, a, kind),
                        f"two ({b},{a}) k={kind}",
                    )
                    assert float(R._two_row_gain_o1(a, b, 1 - kind, table, alleles, cf, cn, af, an, -1, -1)) == -math.inf
                    others = [u for u in called if u != a and u != b]
                    if len(others) >= 2:
                        p1, p2 = others[0], others[-1]
                        w = alleles.copy()
                        w[p1] = 1 - w[p1]
                        w[p2] = 1 - w[p2]
                        _assert_gain_match(
                            float(R._two_row_gain_o1(a, b, kind, table, alleles, cf, cn, af, an, p1, p2)),
                            _exact_two_row_gain(table, w, a, b, kind),
                            f"two ({a},{b}) shift ({p1},{p2})",
                        )

    # Explicit kind == 1 with table[a, b, 1] = -inf matches sequential flip(a) + flip(b) -> NaN.
    t_het = np.full((3, 3, 3), -1.0, dtype=np.float64)
    t_het[0, 1, 1] = -np.inf
    al = np.array([0, 0, 1], dtype=np.int8)
    cf, cn, af, an = np.empty(3), np.empty(3, dtype=np.int64), np.empty(3), np.empty(3, dtype=np.int64)
    R._build_row_sums(t_het, al, cf, cn, af, an)
    assert math.isnan(float(R._two_row_gain_o1(0, 1, 1, t_het, al, cf, cn, af, an, -1, -1)))
    assert math.isnan(_exact_two_row_gain(t_het, al, 0, 1, 1))
    # Uncalled row returns -inf from _two_row_gain_o1.
    al_miss = np.array([-1, 0, 1], dtype=np.int8)
    R._build_row_sums(t_het, al_miss, cf, cn, af, an)
    assert float(R._two_row_gain_o1(0, 1, 1, t_het, al_miss, cf, cn, af, an, -1, -1)) == -math.inf

    # Sticky sentinel ninf = -1 on unexpected +inf / NaN, including when followed by -inf (must NOT wrap to 0!).
    for bad in (np.inf, np.nan):
        t_bad = np.full((5, 5, 3), -1.0, dtype=np.float64)
        t_bad[0, 1, 1] = bad        # poisons alt of row 0 and row 1
        t_bad[0, 2, 1] = -np.inf    # -inf AFTER bad in row 0's alt sum
        t_bad[0, 2, 0] = -np.inf    # -inf in row 0's cur sum (so wrapping -1+1=0 would wrongly yield +inf!)
        t_bad[4, 4, 1] = bad        # unused diagonal het does NOT poison row 4
        al5 = np.zeros(5, dtype=np.int8)
        cf5, cn5, af5, an5 = np.empty(5), np.empty(5, dtype=np.int64), np.empty(5), np.empty(5, dtype=np.int64)
        R._build_row_sums(t_bad, al5, cf5, cn5, af5, an5)
        assert int(an5[0]) == -1 and int(an5[1]) == -1
        assert int(cn5[3]) == 0 and int(an5[3]) == 0 and int(cn5[4]) == 0 and int(an5[4]) == 0
        assert math.isnan(float(R._row_flip_gain_o1(0, t_bad, al5, cf5, cn5, af5, an5, -1, -1)))
        assert math.isnan(float(R._row_flip_gain_o1(0, t_bad, al5, cf5, cn5, af5, an5, 1, -1)))
        assert math.isnan(float(R._two_row_gain_o1(0, 1, 1, t_bad, al5, cf5, cn5, af5, an5, -1, -1)))
        # Unaffected pair (3, 4) still yields exact finite 0.0.
        _assert_gain_match(float(R._two_row_gain_o1(3, 4, 1, t_bad, al5, cf5, cn5, af5, an5, -1, -1)), 0.0)
        # Flipping partner onto an entry containing +inf/NaN poisons to NaN.
        t_shift = np.full((4, 4, 3), -1.0, dtype=np.float64)
        t_shift[0, 1, 2] = bad
        al4 = np.zeros(4, dtype=np.int8)
        cf4, cn4, af4, an4 = np.empty(4), np.empty(4, dtype=np.int64), np.empty(4), np.empty(4, dtype=np.int64)
        R._build_row_sums(t_shift, al4, cf4, cn4, af4, an4)
        _assert_gain_match(float(R._row_flip_gain_o1(0, t_shift, al4, cf4, cn4, af4, an4, -1, -1)), 0.0)
        assert math.isnan(float(R._row_flip_gain_o1(0, t_shift, al4, cf4, cn4, af4, an4, 1, -1)))
        assert math.isnan(float(R._two_row_gain_o1(0, 2, 1, t_shift, al4, cf4, cn4, af4, an4, 1, 3)))


@pytest.mark.method_unit("fr04")
@pytest.mark.parametrize("reverse", [False, True])
def test_refit_2b_c1_first_applies_untied_top_move_despite_conflicting_c2(reverse):
    """Untied ``C_1`` (gain 100) is applied rather than aborted when inferior ``C_2`` (gain 5) conflicts on row 1."""
    # l0 == l1 so single flips gain 0; pair flips gain 2 * log(exp(g)) = 2g.
    g_hi = math.exp(50.0)   # C_1: (0, 1) gain = 100
    g_lo = math.exp(2.5)    # C_2: (1, 2) and (1, 3) tied gain = 5, sharing row 1
    pairs = [(0, 1), (0, 1), (1, 2), (1, 2), (1, 3), (1, 3)]
    gl = [[1.0, 1.0, g_hi]] * 2 + [[1.0, 1.0, g_lo]] * 4
    # Sweep 1: C_1 = {(0, 1)} is applied and stops before C_2; old all-classes withheld {1, 2, 3}.
    out1 = _run_site([0, 0, 0, 0], pairs, gl, sweeps=1, reverse=reverse)
    assert_array_equal(out1, [1, 1, 0, 0])
    # Sweep 3: once row 1 is 1, rows 2 and 3 resolve via clean single-row flips instead of being withheld.
    out3 = _run_site([0, 0, 0, 0], pairs, gl, sweeps=3, reverse=reverse)
    assert_array_equal(out3, [1, 1, 1, 1])

    # Leading singleton prefix stops before disjoint conflicting C_2, then resolves C_2 and C_3 in later rounds.
    g_mid = math.exp(15.0)  # C_2: (2, 3) and (2, 4) tied gain = 30
    g_sm = math.exp(5.0)    # C_3: (5, 6) singleton gain = 10
    pairs2 = (
        [(0, 1)] * 2 + [(2, 3)] * 2 + [(2, 4)] * 2 + [(5, 6)] * 2
    )
    gl2 = [[1.0, 1.0, g_hi]] * 2 + [[1.0, 1.0, g_mid]] * 4 + [[1.0, 1.0, g_sm]] * 2
    assert_array_equal(_run_site([0] * 7, pairs2, gl2, sweeps=1, reverse=reverse), [1, 1, -1, -1, -1, 1, 1])

    # Multi-member non-conflicting C_1 = {(0, 1), (2, 3)} applied even when C_2 = {(1, 4), (1, 5)} conflicts.
    pairs3 = [(0, 1)] * 2 + [(2, 3)] * 2 + [(1, 4)] * 2 + [(1, 5)] * 2
    gl3 = [[1.0, 1.0, g_hi]] * 4 + [[1.0, 1.0, g_lo]] * 4
    assert_array_equal(_run_site([0] * 6, pairs3, gl3, sweeps=1, reverse=reverse), [1, 1, 1, 1, 0, 0])

    # Multi-member conflicting C_1 = {(0, 1), (0, 2)} (shared row) is withheld.
    pairs4 = [(0, 1)] * 2 + [(0, 2)] * 2
    gl4 = [[1.0, 1.0, g_hi]] * 4
    assert_array_equal(_run_site([0, 0, 0], pairs4, gl4, sweeps=1, reverse=reverse), [-1, -1, -1])


@pytest.mark.method_unit("fr04")
@pytest.mark.parametrize("k", [8, 12, 16, 20, 24, 30])
@pytest.mark.parametrize("finite", [True, False])
def test_refit_2b_one_factorization_and_safe_certification(k, finite):
    """1-factorization ``K = 8..30`` (``finite = True/False``) checks ``C_1`` only and matches exact conflict set."""
    matchings = _one_factorization(k)
    m0 = matchings[0]
    n_c1 = len(m0)
    all_pairs = [e for m in matchings for e in m]
    # Insert a deliberate shared-row duplicate inside C_2 to prove _swap_conflicts_fast ignores order[n_c1:].
    n = len(all_pairs)
    cand_a = np.array([a for a, _ in all_pairs], dtype=np.int64)
    cand_b = np.array([b for _, b in all_pairs], dtype=np.int64)
    cand_a[n_c1 + 1] = cand_a[n_c1]
    cand_kind = np.ones(n, dtype=np.int64)
    cand_gain = np.full(n, 0.0, dtype=np.float64)
    cand_thr = np.full(n, -1.0, dtype=np.float64)
    cand_sup_a = np.full(n, 4.0, dtype=np.float64)
    cand_sup_b = np.full(n, 4.0, dtype=np.float64)
    cand_need_a = np.ones(n, dtype=np.bool_)
    cand_need_b = np.ones(n, dtype=np.bool_)
    order = np.arange(n, dtype=np.int64)
    refit = np.zeros((k, 1), dtype=np.int8)
    together = np.triu(np.ones((k, k), dtype=np.bool_), 1)
    table = np.zeros((k, k, 3), dtype=np.float64)
    favour = np.zeros((k, k, 6), dtype=np.float64)
    favour_high = np.zeros((k, k, 4), dtype=np.float64)
    if finite:
        # Defeat safe[] on every pair via negative intra-pair curvature -50 on M_0, while inter-pair w == 0 passes.
        for a, b in m0:
            table[a, b, 0] = -35.0
            table[a, b, 1] = -10.0
            table[a, b, 2] = -35.0
        cand_gain[:] = 50.0
        cand_thr[:] = -55.0
    else:
        # Clean non-finite path (all pair-flip gains 0.0 > -1.0 -> full M_0 x M_0 scan, found == False).
        table[0, 0, 1] = -np.inf
    cf, cn, af, an = np.zeros(k), np.zeros(k, dtype=np.int64), np.zeros(k), np.zeros(k, dtype=np.int64)
    if not finite:
        R._build_row_sums(table, refit[:, 0], cf, cn, af, an)
    marked = np.zeros(k, dtype=np.bool_)
    row_uses = np.zeros(k, dtype=np.int64)

    # Clean C_1 must return False despite the shared-row duplicate planted inside C_2 (order[n_c1:]).
    got_f = bool(R._swap_conflicts_fast(
        table, refit, 0, together, favour, favour_high, cand_a, cand_b, cand_kind, cand_gain,
        cand_sup_a, cand_sup_b, cand_need_a, cand_need_b, order, n_c1, cand_thr,
        2, marked, row_uses, True, finite, cf, cn, af, an,
    ))
    want_f, want_m = _brute_single_class_conflicts(
        table, refit[:, 0], together, favour, favour_high, m0, [1] * n_c1, cand_gain[:n_c1],
        cand_sup_a[:n_c1], cand_sup_b[:n_c1], cand_need_a[:n_c1], cand_need_b[:n_c1], cand_thr[:n_c1],
        2, True, finite,
    )
    assert got_f is False and want_f is False
    assert_array_equal(marked, want_m)
    assert_array_equal(row_uses, 0)

    # Inject a single-pair exclusion (curvature -200 when finite; reachable -inf on dosage 2 when non-finite).
    u, v = min(m0[0][0], m0[1][0]), max(m0[0][0], m0[1][0])
    if finite:
        table[u, v, 0] = -100.0
        table[u, v, 1] = 0.0
        table[u, v, 2] = -100.0  # curv = -200
    else:
        table[u, v, 2] = -np.inf
        R._build_row_sums(table, refit[:, 0], cf, cn, af, an)
    got_f2 = bool(R._swap_conflicts_fast(
        table, refit, 0, together, favour, favour_high, cand_a, cand_b, cand_kind, cand_gain,
        cand_sup_a, cand_sup_b, cand_need_a, cand_need_b, order, n_c1, cand_thr,
        2, marked, row_uses, True, finite, cf, cn, af, an,
    ))
    want_f2, want_m2 = _brute_single_class_conflicts(
        table, refit[:, 0], together, favour, favour_high, m0, [1] * n_c1, cand_gain[:n_c1],
        cand_sup_a[:n_c1], cand_sup_b[:n_c1], cand_need_a[:n_c1], cand_need_b[:n_c1], cand_thr[:n_c1],
        2, True, finite,
    )
    assert got_f2 is True and want_f2 is True
    assert_array_equal(marked, want_m2)
    assert_array_equal(row_uses, 0)


@pytest.mark.method_unit("fr04")
@pytest.mark.parametrize("finite", [True, False])
def test_refit_2b_single_class_mixed_disjoint_and_clique_matches_brute(finite):
    """Single tie class combining disjoint matching + shared-row clique matches brute force (with ``safe[]`` active)."""
    rng = np.random.default_rng(44603 + int(finite))
    for k in (8, 12, 16):
        h = k // 2
        pairs = [(2 * i, 2 * i + 1) for i in range(k // 4)] + [
            (a, b) for a in range(h, k) for b in range(a + 1, k)
        ]
        m = len(pairs)
        col = rng.integers(0, 2, size=k, dtype=np.int8)
        kinds = [0 if col[a] != col[b] else 1 for a, b in pairs]
        table = rng.uniform(-5.0, 0.0, size=(k, k, 3))
        if not finite:
            table[0, 1, 2] = -np.inf
        together = np.triu(rng.random((k, k)) < 0.75, 1)
        favour = rng.uniform(0.0, 1.0, size=(k, k, 6))
        favour_high = rng.uniform(0.0, 1.0, size=(k, k, 4))
        gains = np.array([_exact_two_row_gain(table, col, a, b, kd) for (a, b), kd in zip(pairs, kinds)])
        thrs = np.where(np.isfinite(gains), gains - rng.uniform(0.5, 40.0, size=m), -1.0)
        sup_a = rng.uniform(2.0, 6.0, size=m)
        sup_b = rng.uniform(2.0, 6.0, size=m)
        need_a = rng.random(m) < 0.7
        need_b = rng.random(m) < 0.7
        refit = col.reshape(k, 1).copy()
        cf, cn, af, an = np.zeros(k), np.zeros(k, dtype=np.int64), np.zeros(k), np.zeros(k, dtype=np.int64)
        if not finite:
            R._build_row_sums(table, col, cf, cn, af, an)
        marked = np.zeros(k, dtype=np.bool_)
        row_uses = np.zeros(k, dtype=np.int64)
        got_f = bool(R._swap_conflicts_fast(
            table, refit, 0, together, favour, favour_high,
            np.array([a for a, _ in pairs], dtype=np.int64),
            np.array([b for _, b in pairs], dtype=np.int64),
            np.array(kinds, dtype=np.int64), gains, sup_a, sup_b, need_a, need_b,
            np.arange(m, dtype=np.int64), m, thrs, 2, marked, row_uses, True, finite, cf, cn, af, an,
        ))
        want_f, want_m = _brute_single_class_conflicts(
            table, col, together, favour, favour_high, pairs, kinds, gains, sup_a, sup_b,
            need_a, need_b, thrs, 2, True, finite,
        )
        assert got_f is want_f
        assert_array_equal(marked, want_m)
        assert_array_equal(row_uses, 0)


@pytest.mark.method_unit("fr01")
def test_refit_swap_equivariance_and_row_permutation_invariance_with_zero_gls():
    """``0/1`` REF/ALT swap equivariance and row-permutation invariance on 200 random sites (20% with zero GLs)."""
    rng = np.random.default_rng(44604)
    n_zero_gl = 0
    for trial in range(200):
        k = int(rng.integers(3, 8))
        n_samp = int(rng.integers(k * 2, k * 6 + 1))
        calls = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(k, 1), p=[0.1, 0.45, 0.45])
        first = rng.integers(0, k, size=(n_samp, 1), dtype=np.int16)
        second = rng.integers(0, k, size=(n_samp, 1), dtype=np.int16)
        gl = rng.dirichlet([0.5, 0.5, 0.5], size=(n_samp, 1))
        has_zero = rng.random() < 0.20
        if has_zero:
            n_zero_gl += 1
            mask = rng.random(gl.shape) < 0.25
            gl[mask] = 0.0
            # Keep at least one nonzero genotype likelihood per sample so logs are not all -inf -> NaN normalization.
            all_zero = gl.sum(axis=2) == 0.0
            gl[all_zero, 1] = 1.0
            gl /= gl.sum(axis=2, keepdims=True)
        obs = rng.random((n_samp, 1)) < 0.85
        mf = rng.uniform(0.3, 1.0, size=(n_samp, 1))
        ms = rng.uniform(0.3, 1.0, size=(n_samp, 1))
        mp = np.minimum(mf, ms)
        ev = np.array([0], dtype=np.int64)
        thr = np.array([np.inf] + [float(rng.uniform(0.5, 4.0))] * 6, dtype=np.float64)
        coh = float(rng.uniform(0.1, 0.9))

        def run(c, f, s, g, rho, rev=False):
            return R.refit_alleles(
                np.ascontiguousarray(c, dtype=np.int8),
                np.ascontiguousarray(f, dtype=np.int16),
                np.ascontiguousarray(s, dtype=np.int16),
                np.ascontiguousarray(g, dtype=np.float64),
                np.ascontiguousarray(obs, dtype=np.bool_),
                ev, thresholds=thr, cohort_alt=np.array([rho], dtype=np.float64),
                coordinate_sweeps=3, min_supporters=2,
                release_log_odds=float(RELEASE_LOG_ODDS), reverse=rev,
                mass_first=mf, mass_second=ms, pair_mass=mp,
            )[0][:, 0]

        base = run(calls, first, second, gl, coh)
        base_rev = run(calls, first, second, gl, coh, rev=True)
        # 0/1 REF/ALT swap equivariance (exact on every site, finite and non-finite).
        swapped_calls = np.where(calls >= 0, 1 - calls, -1).astype(np.int8)
        got_swap = run(swapped_calls, first, second, gl[..., ::-1], 1.0 - coh)
        want_swap = np.where(base >= 0, 1 - base, -1).astype(np.int8)
        assert_array_equal(got_swap, want_swap, err_msg=f"0/1 swap mismatch trial={trial} has_zero={has_zero}")

        # Row-permutation invariance whenever forward and reverse agree (i.e., no non-conflicting content-order tie).
        if np.array_equal(base, base_rev):
            perm = rng.permutation(k).astype(np.int16)
            inv = np.argsort(perm).astype(np.int16)
            got_perm = run(calls[perm], inv[first], inv[second], gl, coh)
            assert_array_equal(got_perm[inv], base, err_msg=f"row perm mismatch trial={trial} has_zero={has_zero}")
    assert n_zero_gl >= 20


@pytest.mark.method_unit("execution:eng-27")
def test_refit_overload_table_has_zero_stale_duplicate_or_undeclared_entries():
    """Every ``refit.py`` ``@kernel`` matches ``_OVERLOADS`` 1-to-1 with zero duplicates and zero undeclared compiles."""
    decls = {d.function: d for d in core_kernels.declarations() if d.module == R.__name__}
    assert set(decls) == set(R._OVERLOADS)
    for name, decl in decls.items():
        assert len(decl.overloads) == len(set(decl.overloads)), f"duplicate overloads in {name}"
        undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
        assert not undeclared, f"{name} compiled undeclared overloads: {undeclared}"
