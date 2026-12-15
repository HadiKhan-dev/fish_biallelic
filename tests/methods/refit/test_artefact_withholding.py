"""4.45 M-B16: 0/1-symmetric founder-conditioned allelic-dropout and copy-gain / paralog withholding (W0-P4).

Covers science.refit.yield_loss.withhold_artefact_alleles on synthetic carriers with known truth:
- H_A1 allelic dropout: ALT- and REF-dropout of one founder's heterozygotes (released collapsed to the majority allele)
  is withheld while intact founders stay called; exact 0/1 swap equivariance of the mask and statistics.
- Multi-founder pooled dropout (two minor founders with two weak surviving heterozygotes each) and a clean 1.5x
  low-depth negative control.
- The wrong-partner flip of tc3/c2 14,587,942 (released flips a partner 0 -> 1 under dropout).
- H_par arm B1 (homozygote excess-het) with a clean diploid control; arm B2 (copy-gain depth concordance) with no
  predicted-homozygous carriers, firing only with gain_rho >= COPY_GAIN_RHO_MIN.
- Four symmetries (0/1 swap, contig reversal, sample and founder-row permutation) and K = 30 with no small-K cap.

Continuous statistics compare at rtol=1e-9 / atol=1e-10 (AGENTS 2.6: well above last-bit drift, well below any
meaningful scale); masks and calls compare exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.refit.parameters import (
    COPY_GAIN_RHO_MIN,
    DROPOUT_ROW_LLR,
    DROPOUT_SITE_SUM_LLR,
    PARALOG_GAIN_LLR,
    PARALOG_HOM_LLR,
)
from haplotype_reconstruction.science.refit.yield_loss import withhold_artefact_alleles

pytestmark = pytest.mark.method_unit("fr10")

RTOL, ATOL = 1e-9, 1e-10
EPS, MISREAD = 0.003, 0.0007
ERR = 0.005


def _laws(n_samples: int, alt_freq: np.ndarray) -> np.ndarray:
    """Per-sample Hardy-Weinberg homozygote laws (q0, q2) [N, L, 2] at the sites' ALT frequencies."""
    f = np.clip(np.asarray(alt_freq, dtype=np.float64), 0.02, 0.98)
    law = np.stack([(1.0 - f) ** 2, f**2], axis=-1)
    return np.ascontiguousarray(np.repeat(law[None], n_samples, axis=0))


def _reads(rng, n_alt_frac: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """int32 [N, L, 2] counts with ALT fraction ``n_alt_frac`` (before read error) at Poisson ``depth``."""
    dp = rng.poisson(depth).astype(np.int64)
    p = n_alt_frac * (1.0 - 2.0 * ERR) + ERR
    alt = rng.binomial(dp, p)
    return np.ascontiguousarray(np.stack([dp - alt, alt], axis=-1), dtype=np.int32)


def _call(case, released, *, gain_sites=None, gain_rho=None, excluded=(), stats=True):
    """withhold_artefact_alleles on a single-bin fixture dict ``case``."""
    K, L = released.shape
    N = case["lab0"].shape[0]
    g_sites = np.zeros(0, dtype=np.int64) if gain_sites is None else np.asarray(gain_sites, dtype=np.int64)
    g_rho = np.ones((K, 0)) if gain_rho is None else np.asarray(gain_rho, dtype=np.float64)
    return withhold_artefact_alleles(
        released, np.ones(L, dtype=np.bool_), case["lab0"], case["lab1"], case.get("site_bin", np.zeros(L, np.int64)),
        case.get("mass", np.ones((N, case["lab0"].shape[1]))), case["counts"], np.arange(L, dtype=np.int64),
        case["laws"], g_sites, g_rho, np.full(N, ERR), case.get("het", np.full(N, 0.5)), case.get("inv", 0.0),
        EPS, MISREAD, 2, excluded_rows=excluded, return_stats=stats,
    )


def _dropout_case(seed: int, *, ref_dropout: bool, n_survivors: int = 4, depth: float = 11.0):
    """K=6, N=60, L=8: founder 2 is the only minor-allele founder; 90% of its heterozygous carriers drop the minor
    allele and read as the majority homozygote; every other founder has two homozygous carriers; the released panel
    collapses founder 2 to the majority allele (the primary refit's failure mode)."""
    rng = np.random.default_rng(seed)
    K, N, L, r = 6, 60, 8, 2
    major = 1 if ref_dropout else 0
    truth = np.full((K, L), major, dtype=np.int8)
    truth[r] = 1 - major
    partners = [p for p in range(K) if p != r]
    pairs = []
    for p in partners:
        pairs += [(p, p), (p, p)]
    carriers = [(r, partners[i % len(partners)]) for i in range(20)]
    pairs += carriers
    while len(pairs) < N:
        a, c = rng.choice(partners, size=2, replace=False)
        pairs.append((int(a), int(c)))
    lab = np.array(pairs, dtype=np.int64)
    lab0, lab1 = lab[:, :1].copy(), lab[:, 1:].copy()
    frac = (truth[lab[:, 0]] + truth[lab[:, 1]]).astype(np.float64) / 2.0
    # Survivors on distinct partners: the first n_survivors carriers of founder 2 keep their heterozygote reads.
    carrier_rows = np.arange(2 * len(partners), 2 * len(partners) + 20)
    dropped = carrier_rows[n_survivors:]
    frac[dropped] = major
    counts = _reads(rng, frac, np.full((N, L), depth))
    released = truth.copy()
    released[r] = major
    return dict(lab0=lab0, lab1=lab1, counts=counts, laws=_laws(N, np.full(L, 1.0 / 12.0 if not ref_dropout else 11.0 / 12.0)),
                truth=truth, released=released, row=r)


def _flip(arr):
    return np.where(arr >= 0, 1 - arr, -1).astype(np.int8)


def _swap_case(case):
    out = dict(case)
    out["counts"] = np.ascontiguousarray(case["counts"][..., ::-1])
    out["laws"] = np.ascontiguousarray(case["laws"][..., ::-1])
    out["het"] = 1.0 - case.get("het", np.full(case["lab0"].shape[0], 0.5))
    return out


def test_dropout_alt_and_ref_symmetric_withholding():
    """ALT- and REF-dropout of founder 2 (four surviving heterozygotes): founder 2 is withheld at every site, intact
    founders stay called; the 0/1 swap gives the identical mask and statistics."""
    for seed, ref_dropout in ((11, False), (12, True)):
        case = _dropout_case(seed, ref_dropout=ref_dropout)
        new_rel, new_inf, wh, st = _call(case, case["released"])
        r = case["row"]
        assert wh[r].all(), (ref_dropout, st["llr_a1"][r], st["sup_a1"][r])
        assert not wh[np.arange(6) != r].any()
        assert np.all(st["llr_a1"][r] >= DROPOUT_ROW_LLR + 1.0)
        assert_array_equal(new_rel[r], np.full(8, -1, dtype=np.int8))
        assert_array_equal(new_inf, new_rel)
        # Exact 0/1 swap: counts, laws, allele balance and calls swapped together.
        sw = _swap_case(case)
        new_rel_s, _, wh_s, st_s = _call(sw, _flip(case["released"]))
        assert_array_equal(wh_s, wh)
        assert_array_equal(_flip(new_rel_s), new_rel)
        for name in st:
            assert_allclose(st_s[name], st[name], rtol=RTOL, atol=ATOL)


def test_dropout_multi_founder_site_sum():
    """Two minor founders each keeping two weak surviving heterozygotes are both withheld by the pooled site sum
    (neither passes the single-founder gate); a clean 1.5x low-depth panel withholds nothing."""
    rng = np.random.default_rng(23)
    K, N, L = 6, 60, 6
    truth = np.zeros((K, L), dtype=np.int8)
    truth[[1, 4]] = 1
    pairs = []
    for p in (0, 2, 3, 5):
        pairs += [(p, p), (p, p)]
    others = [0, 2, 3, 5]
    for minor in (1, 4):
        pairs += [(minor, others[i % 4]) for i in range(8)]
    while len(pairs) < N:
        a, c = rng.choice(others, size=2, replace=False)
        pairs.append((int(a), int(c)))
    lab = np.array(pairs, dtype=np.int64)
    frac = (truth[lab[:, 0]] + truth[lab[:, 1]]).astype(np.float64) / 2.0
    # Of each minor founder's 8 heterozygous carriers (rows 8..15 and 16..23), the first 2 survive, the rest drop.
    for start in (8, 16):
        frac[start + 2:start + 8] = 0.0
    counts = _reads(rng, frac, np.full((N, L), 11.0))
    # Each minor founder keeps two weak surviving heterozygotes (3 REF + 3 ALT reads): llr_a1 ~ 7.7 per founder.
    survivors = [8, 9, 16, 17]
    counts[survivors] = np.array([3, 3], dtype=np.int32)
    released = np.zeros((K, L), dtype=np.int8)
    case = dict(lab0=lab[:, :1].copy(), lab1=lab[:, 1:].copy(), counts=counts, laws=_laws(N, np.full(L, 2.0 / 12.0)))
    _, _, wh, st = _call(case, released)
    pooled_rows = st["llr_a1"][[1, 4]]
    assert wh[[1, 4]].all(), st["llr_a1"][[1, 4]]
    # The pooled arm acts: at least one minor founder misses the single-founder gate at some site.
    single = (st["llr_a1"] >= DROPOUT_ROW_LLR) & (st["sup_a1"] >= 2)
    assert not single[[1, 4]].all()
    assert np.all(pooled_rows.sum(axis=0) >= DROPOUT_SITE_SUM_LLR)

    # Clean 1.5x low-depth control: N=80, L=200, random diploid founders, truth released.
    rng = np.random.default_rng(29)
    K, N, L = 6, 80, 200
    truth = rng.integers(0, 2, size=(K, L), dtype=np.int8)
    lab = np.stack([rng.integers(0, K, size=N), rng.integers(0, K, size=N)], axis=1).astype(np.int64)
    frac = (truth[lab[:, 0]] + truth[lab[:, 1]]).astype(np.float64) / 2.0
    counts = _reads(rng, frac, np.full((N, L), 1.5))
    clean = dict(lab0=lab[:, :1].copy(), lab1=lab[:, 1:].copy(), counts=counts, laws=_laws(N, truth.mean(axis=0)))
    _, _, wh_c = _call(clean, truth, stats=False)
    assert int(wh_c.sum()) == 0


def test_dropout_wrong_partner_flip():
    """tc3/c2 14,587,942 geometry: true ALT founders [2, 4, 5] dropped to REF on most heterozygotes, and the released
    panel flipped partner founder 6 (truly REF) to 1 instead: founder 6 is withheld with llr_a1 >> DROPOUT_ROW_LLR."""
    rng = np.random.default_rng(31)
    K, N, L = 8, 96, 4
    truth = np.zeros((K, L), dtype=np.int8)
    truth[[2, 4, 5]] = 1
    released = np.zeros((K, L), dtype=np.int8)
    released[6] = 1
    released[3] = -1
    pairs = []
    for p in (0, 1, 7):
        pairs += [(p, p), (p, p)]
    # Founder 6's carriers: partners REF founders (true 0/0) -> released predicts heterozygotes that read 0/0.
    pairs += [(6, p) for p in (0, 1, 7, 0, 1, 7, 0, 1, 7, 0, 1, 7, 0, 1, 7)]
    for minor in (2, 4, 5):
        pairs += [(minor, p) for p in (0, 1, 7, 0, 1, 7)]
    while len(pairs) < N:
        a, c = rng.choice([0, 1, 7], size=2, replace=False)
        pairs.append((int(a), int(c)))
    lab = np.array(pairs, dtype=np.int64)
    frac = (truth[lab[:, 0]] + truth[lab[:, 1]]).astype(np.float64) / 2.0
    minor_rows = np.flatnonzero(np.isin(lab[:, 0], (2, 4, 5)))
    frac[minor_rows[np.arange(len(minor_rows)) % 6 >= 1]] = 0.0
    counts = _reads(rng, frac, np.full((N, L), 11.0))
    case = dict(lab0=lab[:, :1].copy(), lab1=lab[:, 1:].copy(), counts=counts, laws=_laws(N, np.full(L, 0.15)))
    _, _, wh, st = _call(case, released)
    assert wh[6].all()
    assert np.all(st["llr_a1"][6] >= 3.0 * DROPOUT_ROW_LLR)
    assert np.all(st["sup_a1"][6] >= 10)
    assert not wh[3].any()  # an unknown cell is never scored


def _paralog_case(seed: int, *, n_hom: int, partner_call: int, n_carriers: int, depth: float, paralog: bool = True,
                  exact: bool = False):
    """K=6: founder 0 carries a 0+1 paralog (allele fractions 1/2 on (0,0), 1/3 on (0,p=0), 2/3 on (0,p=1)); released
    founder 0 = 1 - partner_call when n_hom == 0 (predicted heterozygotes) else 0."""
    rng = np.random.default_rng(seed)
    K, L = 6, 6
    truth = np.zeros((K, L), dtype=np.int8)
    truth[1:] = partner_call
    pairs = [(0, 0)] * n_hom
    pairs += [(0, 1 + (i % 5)) for i in range(n_carriers)]
    for p in range(1, K):
        pairs += [(p, p)] * 3 + [(p, 1 + (p % 5))] * 2
    lab = np.array(pairs, dtype=np.int64)
    N = len(pairs)
    x_r = 0 if n_hom else 1 - partner_call
    truth[0] = x_r
    frac = (truth[lab[:, 0]] + truth[lab[:, 1]]).astype(np.float64) / 2.0
    if paralog:
        hom_rows = (lab[:, 0] == 0) & (lab[:, 1] == 0)
        het_rows = (lab[:, 0] == 0) & (lab[:, 1] != 0)
        frac[hom_rows] = 0.5
        frac[het_rows] = 1.0 / 3.0 if partner_call == 0 else 2.0 / 3.0
    counts = _reads(rng, frac, np.full((N, L), depth))
    if exact:
        # Deterministic paralogous heterozygotes: depth 24 at exactly 1/3 (or 2/3) ALT.
        het_rows = (lab[:, 0] == 0) & (lab[:, 1] != 0)
        counts[het_rows] = np.array([16, 8] if partner_call == 0 else [8, 16], dtype=np.int32)
    released = truth.copy()
    return dict(lab0=lab[:, :1].copy(), lab1=lab[:, 1:].copy(), counts=counts,
                laws=_laws(N, np.full(L, 0.4)), released=released)


def test_paralog_arm_b1_hom_excess_het():
    """Founder 0 carrying a 0+1 paralog with three homozygous carriers: arm B1 withholds it with no depth gate; a
    clean diploid panel (allele balance 0.45, L=200) withholds nothing."""
    case = _paralog_case(41, n_hom=3, partner_call=0, n_carriers=10, depth=14.0)
    _, _, wh, st = _call(case, case["released"])
    assert wh[0].all(), (st["llr_par"][0], st["sup_hom"][0])
    assert np.all(st["llr_par"][0] >= PARALOG_HOM_LLR) and np.all(st["sup_hom"][0] >= 2)
    assert not wh[1:].any()

    rng = np.random.default_rng(43)
    K, N, L = 6, 80, 200
    truth = rng.integers(0, 2, size=(K, L), dtype=np.int8)
    lab = np.stack([rng.integers(0, K, size=N), rng.integers(0, K, size=N)], axis=1).astype(np.int64)
    g = truth[lab[:, 0]] + truth[lab[:, 1]]
    frac = np.where(g == 1, 0.45, g / 2.0)
    counts = _reads(rng, frac, np.full((N, L), 11.0))
    het = np.full(N, ERR + (1.0 - 2.0 * ERR) * 0.45)
    clean = dict(lab0=lab[:, :1].copy(), lab1=lab[:, 1:].copy(), counts=counts, laws=_laws(N, truth.mean(axis=0)),
                 het=het)
    _, _, wh_c = _call(clean, truth, stats=False)
    assert int(wh_c.sum()) == 0


def test_paralog_arm_b2_no_hom_depth_concordance():
    """A duplicated founder with no predicted-homozygous carrier (10 heterozygous carriers at 1/3 ALT, released
    as heterozygotes): arm B1 cannot fire (sup_hom = 0); arm B2 withholds it at gain_rho = 1.6 and not at 1.0."""
    case = _paralog_case(47, n_hom=0, partner_call=0, n_carriers=10, depth=20.0, exact=True)
    K, L = case["released"].shape
    sites = np.arange(L, dtype=np.int64)
    rho_gain = np.ones((K, L))
    rho_gain[0] = 1.6
    _, _, wh, st = _call(case, case["released"], gain_sites=sites, gain_rho=rho_gain)
    assert np.all(st["sup_hom"][0] == 0)
    assert np.all(st["llr_par"][0] >= PARALOG_GAIN_LLR) and np.all(st["sup_all"][0] >= 4)
    assert wh[0].all() and not wh[1:].any()
    assert COPY_GAIN_RHO_MIN <= 1.6
    rho_flat = np.ones((K, L))
    _, _, wh_flat, _ = _call(case, case["released"], gain_sites=sites, gain_rho=rho_flat)
    assert not wh_flat[0].any()
    _, _, wh_none, _ = _call(case, case["released"])
    assert not wh_none.any()


def _mixed_panel(seed: int, K: int, N: int, L: int, n_bins: int):
    """Random multi-bin panel with injected ALT dropout (founder 0), REF dropout (founder 1) and a paralog (founder 2),
    per-sample allele balance in [0.42, 0.56], beta-binomial inverse concentration 0.04."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=(K, L), dtype=np.int8)
    truth[0] = 1
    truth[1] = 0
    edges = np.linspace(0, L, n_bins + 1).astype(np.int64)
    site_bin = np.searchsorted(edges, np.arange(L), side="right") - 1
    lab0 = rng.integers(0, K, size=(N, n_bins)).astype(np.int64)
    lab1 = rng.integers(0, K, size=(N, n_bins)).astype(np.int64)
    lab0[rng.random((N, n_bins)) < 0.05] = -1
    a = lab0[:, site_bin]
    c = lab1[:, site_bin]
    ok = (a >= 0) & (c >= 0)
    ta = truth[np.maximum(a, 0), np.arange(L)[None, :]]
    tc = truth[np.maximum(c, 0), np.arange(L)[None, :]]
    frac = (ta + tc) / 2.0
    het_bal = rng.uniform(0.42, 0.56, size=N)
    frac = np.where((ta + tc) == 1, het_bal[:, None], frac)
    drop0 = ok & ((a == 0) ^ (c == 0)) & (rng.random((N, L)) < 0.9)
    frac[drop0] = np.where((ta + tc)[drop0] == 1, 0.0, frac[drop0])
    drop1 = ok & ((a == 1) ^ (c == 1)) & (rng.random((N, L)) < 0.9)
    frac[drop1] = np.where((ta + tc)[drop1] == 1, 1.0, frac[drop1])
    par = ok & ((a == 2) | (c == 2))
    frac[par & (a == c)] = 0.5
    other = np.where(a == 2, tc, ta)
    frac[par & (a != c)] = np.where(other[par & (a != c)] == 0, 1.0 / 3.0, 2.0 / 3.0)
    counts = _reads(rng, frac, rng.uniform(6.0, 14.0, size=(N, 1)) * np.ones((N, L)))
    released = truth.copy()
    released[0] = 0
    released[1] = 1
    released[rng.random((K, L)) < 0.03] = -1
    mass = rng.uniform(0.6, 1.0, size=(N, n_bins))
    gain_sites = np.flatnonzero(rng.random(L) < 0.5)
    gain_rho = rng.uniform(0.9, 2.0, size=(K, len(gain_sites)))
    het = ERR + (1.0 - 2.0 * ERR) * het_bal
    case = dict(lab0=lab0, lab1=lab1, counts=counts, laws=_laws(N, rng.uniform(0.1, 0.9, size=L)), site_bin=site_bin,
                mass=mass, het=het, inv=0.04)
    return case, released, gain_sites, gain_rho


def _run_mixed(case, released, gain_sites, gain_rho, excluded=()):
    return _call(case, released, gain_sites=gain_sites, gain_rho=gain_rho, excluded=excluded)


def test_artefact_withholding_four_symmetries():
    """0/1 swap, contig reversal, sample permutation and founder-row permutation: identical masks, statistics within
    rtol=1e-9 / atol=1e-10."""
    K, N, L = 8, 64, 120
    case, released, g_sites, g_rho = _mixed_panel(53, K, N, L, 6)
    excluded = np.zeros(N, dtype=np.bool_)
    excluded[5] = True
    base_rel, _, wh, st = _run_mixed(case, released, g_sites, g_rho, excluded)
    assert int(wh.sum()) >= 20 and wh[0].any() and wh[1].any() and wh[2].any()

    # 0/1 swap
    sw = _swap_case(case)
    rel_s, _, wh_s, st_s = _run_mixed(sw, _flip(released), g_sites, g_rho, excluded)
    assert_array_equal(wh_s, wh)
    assert_array_equal(_flip(rel_s), base_rel)
    for name in st:
        assert_allclose(st_s[name], st[name], rtol=RTOL, atol=ATOL)

    # Contig reversal: sites, bins and the gain channel reversed.
    rev = dict(case)
    n_bins = case["lab0"].shape[1]
    rev["counts"] = np.ascontiguousarray(case["counts"][:, ::-1])
    rev["laws"] = np.ascontiguousarray(case["laws"][:, ::-1])
    rev["lab0"] = np.ascontiguousarray(case["lab0"][:, ::-1])
    rev["lab1"] = np.ascontiguousarray(case["lab1"][:, ::-1])
    rev["mass"] = np.ascontiguousarray(case["mass"][:, ::-1])
    rev["site_bin"] = (n_bins - 1 - case["site_bin"])[::-1].copy()
    g_rev = np.sort(L - 1 - g_sites)
    order = np.argsort(L - 1 - g_sites)
    _, _, wh_r, st_r = _run_mixed(rev, np.ascontiguousarray(released[:, ::-1]), g_rev, g_rho[:, order], excluded)
    assert_array_equal(wh_r[:, ::-1], wh)
    for name in st:
        assert_allclose(st_r[name][:, ::-1], st[name], rtol=RTOL, atol=ATOL)

    # Sample permutation
    perm = np.random.default_rng(59).permutation(N)
    sp = dict(case)
    for key in ("lab0", "lab1", "counts", "laws", "mass", "het"):
        sp[key] = np.ascontiguousarray(case[key][perm])
    _, _, wh_p, st_p = _run_mixed(sp, released, g_sites, g_rho, excluded[perm])
    assert_array_equal(wh_p, wh)
    for name in st:
        assert_allclose(st_p[name], st[name], rtol=RTOL, atol=ATOL)

    # Founder-row permutation
    fperm = np.random.default_rng(61).permutation(K)
    finv = np.argsort(fperm)
    fp = dict(case)
    fp["lab0"] = np.where(case["lab0"] >= 0, finv[np.maximum(case["lab0"], 0)], -1)
    fp["lab1"] = np.where(case["lab1"] >= 0, finv[np.maximum(case["lab1"], 0)], -1)
    _, _, wh_f, st_f = _run_mixed(fp, released[fperm], g_sites, g_rho[fperm], excluded)
    assert_array_equal(wh_f[finv], wh)
    for name in st:
        assert_allclose(st_f[name][finv], st[name], rtol=RTOL, atol=ATOL)


def test_artefact_withholding_k30_no_caps():
    """K=30, N=60, L=50: dropout injected on founder 29 and a paralog on founder 28 are withheld (no small-K cap)."""
    rng = np.random.default_rng(67)
    K, N, L = 30, 60, 50
    truth = np.zeros((K, L), dtype=np.int8)
    truth[29] = 1
    pairs = [(p, p) for p in range(28)]
    pairs += [(29, p) for p in range(10)]
    pairs += [(28, 28), (28, 28), (28, 28)] + [(28, p) for p in range(10, 17)]
    while len(pairs) < N:
        a, c = rng.choice(28, size=2, replace=False)
        pairs.append((int(a), int(c)))
    lab = np.array(pairs, dtype=np.int64)
    frac = (truth[lab[:, 0]] + truth[lab[:, 1]]).astype(np.float64) / 2.0
    carriers29 = np.flatnonzero(lab[:, 0] == 29)
    frac[carriers29[4:]] = 0.0
    hom28 = (lab[:, 0] == 28) & (lab[:, 1] == 28)
    het28 = (lab[:, 0] == 28) & (lab[:, 1] != 28)
    frac[hom28] = 0.5
    frac[het28] = 1.0 / 3.0
    counts = _reads(rng, frac, np.full((N, L), 14.0))
    released = truth.copy()
    released[29] = 0
    case = dict(lab0=lab[:, :1].copy(), lab1=lab[:, 1:].copy(), counts=counts, laws=_laws(N, np.full(L, 0.05)))
    _, _, wh, st = _call(case, released)
    assert wh[29].all(), st["llr_a1"][29]
    assert wh[28].all(), st["llr_par"][28]
    assert int(wh[:28].sum()) == 0
