"""4.45 M-B13: FP10 linked-meiosis SV breakpoint detector (science.phase.junctions.junction_candidates; W0-P5 Part B).

Covers the two structural-variant mechanisms the 4.44 detector missed by skipping every copied homologue switch:
- synchronous linked-meiosis pair switches (>= JUNCTION_LINKED_MIN_MEIOSES tracks switching V: 0 <-> 1 between the
  parent's two labels at one non-protected edge, Binomial tail <= 1e-5), with inherited parental switches
  (V[j] == V[j - 1]) and two-child events excluded;
- protected resets (theta_m = 0.5) never firing, and the Binomial guard on a wide bin (4 crossovers among 40 linked
  meioses at theta ~ 0.048, p ~ 0.14) not firing; theta_m on JunctionInputs and the Haldane fallback agree;
- co-broken labels of a multi-founder breakpoint (one child switching {1, 2}, many independent meioses touching both
  labels at the edge), with a wide-bin negative control;
- exact invariance under chromosome mirroring, sample permutation and label permutation (fuzz), and K = 30 with
  N = 200, B = 5000 (planted pair detected, no false candidate).

Candidates are discrete and compare exactly.
"""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.phase.junctions import JunctionInputs, junction_candidates
from haplotype_reconstruction.science.phase.parameters import PhaseParameters

pytestmark = pytest.mark.method_unit("fp10")

_DUMMY_E = np.zeros((1, 1, 1, 1), dtype=np.float64)  # junction_candidates never reads the emissions


def _inputs(X, V, par, *, dm=1e-4, theta_m=None, config=None):
    X = np.asarray(X, dtype=np.int64)
    B = X.shape[2]
    dm_arr = np.full(max(0, B - 1), float(dm)) if np.ndim(dm) == 0 else np.asarray(dm, dtype=np.float64)
    return JunctionInputs(
        X, np.asarray(V, dtype=np.int8), _DUMMY_E, np.asarray(par, dtype=np.int64),
        PhaseParameters() if config is None else config, dm_arr, np.arange(B, dtype=np.float64) * 1e4,
        np.full(B, 100, dtype=np.int64), theta_m=None if theta_m is None else np.asarray(theta_m, dtype=np.float64),
    )


def _family(n_switch: int, *, n_quiet: int = 0, B: int = 8, j: int = 4, inherited: bool = False):
    """Parent 0 (free) carries labels (1, 2); children copy it on slot 0 (other track label 3, free). ``n_switch``
    children switch V 0 -> 1 at edge j (labels 1 -> 2); ``n_quiet`` children copy homologue 0 throughout. With
    ``inherited`` the parent's homologue 0 itself switches 1 -> 4 at j and the switching children keep V = 0."""
    N = 1 + n_switch + n_quiet
    X = np.zeros((N, 2, B), dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    par = np.full((N, 2), -1, dtype=np.int64)
    X[0, 0] = 1
    X[0, 1] = 2
    if inherited:
        X[0, 0, j:] = 4
    for c in range(1, N):
        par[c, 0] = 0
        X[c, 1] = 3
        V[c, 0] = 0
        if c <= n_switch and not inherited:
            V[c, 0, j:] = 1
        X[c, 0] = np.where(V[c, 0] == 0, X[0, 0], X[0, 1])
    return X, V, par


def test_linked_meiosis_synchronous_pair_switches_flagged_and_inherited_excluded():
    """>= 3 children switching V 0 <-> 1 at a fine edge fire; 2 children do not; 4 children copying a switching
    parent (inherited, V[j] == V[j - 1]) do not."""
    j = 4
    for n in (3, 4):
        X, V, par = _family(n, j=j)
        assert junction_candidates(_inputs(X, V, par)) == [(n, j, 1, 2)]
    X, V, par = _family(2, j=j)
    assert junction_candidates(_inputs(X, V, par)) == []
    X, V, par = _family(4, j=j, inherited=True)
    assert junction_candidates(_inputs(X, V, par)) == []
    # The 4.44 rule (free / not-a-copy switches only) is unchanged: copied switches alone never nominate.
    X, V, par = _family(1, j=j)
    assert junction_candidates(_inputs(X, V, par)) == []


def test_linked_meiosis_protected_reset_and_wide_bin_binomial_guard():
    """A protected reset (theta_m = 0.5) never fires; on a wide bin (dm = 0.05, 40 linked meioses, E = 1.9) four
    crossovers (p ~ 0.14) do not fire; the explicit theta_m and the Haldane fallback give the same candidates."""
    j, B = 4, 8
    X, V, par = _family(4, j=j, B=B)
    theta = np.full(B - 1, 0.5 * (-np.expm1(-2e-4)))
    assert junction_candidates(_inputs(X, V, par, theta_m=theta)) == [(4, j, 1, 2)]
    assert junction_candidates(_inputs(X, V, par)) == [(4, j, 1, 2)]
    theta[j - 1] = 0.5
    assert junction_candidates(_inputs(X, V, par, theta_m=theta)) == []
    dm = np.full(B - 1, 1e-4)
    dm[j - 1] = 50.0  # Haldane saturates at exactly 0.5: a protected reset
    assert junction_candidates(_inputs(X, V, par, dm=dm)) == []

    X, V, par = _family(4, n_quiet=36, j=j, B=B)
    dm = np.full(B - 1, 1e-4)
    dm[j - 1] = 0.05
    assert junction_candidates(_inputs(X, V, par, dm=dm)) == []
    # The same four switches on a fine edge among 40 linked meioses do fire.
    assert junction_candidates(_inputs(X, V, par)) == [(4, j, 1, 2)]


def _cobroken(n_other: int, *, n_quiet: int = 0, j: int = 4, B: int = 8):
    """Parents 0 (1, 2), 1 (1, 3), 2 (2, 4); one child of parent 0 switches 1 -> 2 at j; ``n_other`` children of
    parent 1 switch 1 -> 3 and of parent 2 switch 2 -> 4 at j; ``n_quiet`` non-switching children per parent."""
    pairs = {0: (1, 2), 1: (1, 3), 2: (2, 4)}
    children = [(0, True)] + [(1, True)] * n_other + [(2, True)] * n_other
    children += [(p, False) for p in (0, 1, 2) for _ in range(n_quiet)]
    N = 3 + len(children)
    X = np.zeros((N, 2, B), dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    par = np.full((N, 2), -1, dtype=np.int64)
    for p, (a, b) in pairs.items():
        X[p, 0], X[p, 1] = a, b
    for i, (p, switch) in enumerate(children):
        c = 3 + i
        par[c, 0] = p
        V[c, 0] = 0
        if switch:
            V[c, 0, j:] = 1
        X[c, 0] = np.where(V[c, 0] == 0, X[p, 0], X[p, 1])
        X[c, 1] = 5
    return X, V, par


def test_linked_meiosis_cobroken_multi_founder_sv_breakpoint():
    """One child of parent {1, 2} switching {1, 2} is flagged when >= 4 distinct samples switch touching label 1 and
    >= 4 touching label 2 at the edge with Binomial p <= 1e-5; not on a wide bin, nor with too few samples."""
    j = 4
    X, V, par = _cobroken(4, j=j)
    cands = junction_candidates(_inputs(X, V, par))
    assert (5, j, 1, 2) in cands
    # The direct pair rule alone could not flag {1, 2} (one linked track); the co-broken rule did.
    assert all(not (c[1] == j and (c[2], c[3]) == (1, 2)) or c[0] == 5 for c in cands)
    # Too few samples on each label (1 + 2 = 3 < 4): {1, 2} not flagged.
    X, V, par = _cobroken(2, j=j)
    assert all((c[2], c[3]) != (1, 2) for c in junction_candidates(_inputs(X, V, par)))
    # Wide bin with many quiet linked meioses: 9 switches among 129 heterozygous-parent tracks at theta ~ 0.095.
    X, V, par = _cobroken(4, n_quiet=40, j=j)
    dm = np.full(X.shape[2] - 1, 1e-4)
    dm[j - 1] = 0.105
    assert all((c[2], c[3]) != (1, 2) for c in junction_candidates(_inputs(X, V, par, dm=dm)))


def _random_pedigree(rng, *, N=14, S=6, B=12):
    """Random free founders and linked children with planted synchronous switches, not-a-copy stretches, inherited
    switches and protected resets."""
    n_free = 3
    X = np.zeros((N, 2, B), dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    par = np.full((N, 2), -1, dtype=np.int64)
    for p in range(n_free):
        for k in range(2):
            X[p, k] = rng.integers(0, S)
            if rng.random() < 0.5:
                e = int(rng.integers(1, B))
                X[p, k, e:] = rng.integers(0, S)
    hot = int(rng.integers(1, B))
    for c in range(n_free, N):
        p = int(rng.integers(0, n_free))
        par[c, 0] = p
        v = np.zeros(B, dtype=np.int8) if rng.random() < 0.5 else np.ones(B, dtype=np.int8)
        if rng.random() < 0.6:
            v[hot:] = 1 - v[hot - 1]
        if rng.random() < 0.2:
            e = int(rng.integers(1, B))
            v[e:] = 1 - v[e - 1]
        if rng.random() < 0.15:
            s0 = int(rng.integers(0, B - 1))
            v[s0:s0 + 2] = 2
        V[c, 0] = v
        X[c, 0] = np.where(v == 0, X[p, 0], np.where(v == 1, X[p, 1], rng.integers(0, S, size=B)))
        X[c, 1] = rng.integers(0, S)
        if rng.random() < 0.4:
            X[c, 1, hot:] = rng.integers(0, S)
    dm = rng.choice([1e-5, 1e-4, 3e-3, 0.02], size=B - 1)
    dm[rng.random(B - 1) < 0.1] = 50.0
    return X, V, par, dm


def test_junction_candidates_exact_mirror_sample_and_label_permutation_invariance():
    """200 random pedigrees: candidates map exactly under chromosome reversal (edge j -> B - j), sample permutation
    (parents remapped) and label permutation."""
    rng = np.random.default_rng(4513)
    n_nonempty = 0
    for _ in range(200):
        X, V, par, dm = _random_pedigree(rng)
        N, _, B = X.shape
        cfg = PhaseParameters(junction_min_samples=int(rng.integers(2, 4)))
        base = junction_candidates(_inputs(X, V, par, dm=dm, config=cfg))
        n_nonempty += bool(base)

        mirror = junction_candidates(_inputs(X[:, :, ::-1], V[:, :, ::-1], par, dm=dm[::-1], config=cfg))
        assert sorted((c, B - j, a, b) for c, j, a, b in mirror) == sorted(base)

        perm = rng.permutation(N)
        inv = np.argsort(perm)
        par_p = np.where(par[perm] >= 0, inv[np.maximum(par[perm], 0)], -1)
        permuted = junction_candidates(_inputs(X[perm], V[perm], par_p, dm=dm, config=cfg))
        assert permuted == base

        lab = rng.permutation(int(X.max()) + 1)
        relabelled = junction_candidates(_inputs(lab[X], V, par, dm=dm, config=cfg))
        mapped = sorted((c, j, min(lab[a], lab[b]), max(lab[a], lab[b])) for c, j, a, b in base)
        assert sorted(relabelled) == mapped
    assert n_nonempty >= 50


def test_linked_meiosis_k30_large_cohort_no_caps():
    """K = 30 labels, N = 200, B = 5000: five children of one parent switching at edge 2500 give exactly that
    candidate; no other candidate anywhere."""
    rng = np.random.default_rng(4530)
    N, B, K = 200, 5000, 30
    n_par = 10
    X = np.zeros((N, 2, B), dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    par = np.full((N, 2), -1, dtype=np.int64)
    pairs = [tuple(int(v) for v in rng.choice(K, size=2, replace=False)) for _ in range(n_par)]
    for p, (a, b) in enumerate(pairs):
        X[p, 0], X[p, 1] = a, b
    for c in range(n_par, N):
        p = (c - n_par) % n_par
        par[c, 0] = p
        V[c, 0] = int(rng.integers(0, 2))
        X[c, 1] = int(rng.integers(0, K))
    planted = [c for c in range(n_par, N) if par[c, 0] == 0][:5]
    for c in planted:
        V[c, 0, :2500] = 0
        V[c, 0, 2500:] = 1
    for c in range(n_par, N):
        p = par[c, 0]
        X[c, 0] = np.where(V[c, 0] == 0, X[p, 0], X[p, 1])
    a, b = sorted(pairs[0])
    assert junction_candidates(_inputs(X, V, par)) == [(5, 2500, a, b)]


def test_adv3_06_cobroken_requires_min_linked_meioses_on_zero_cm_coldspot():
    """ADV3-06: cobroken criterion 3 must require k_edge >= JUNCTION_LINKED_MIN_MEIOSES so 1 or 2 linked meioses
    on a DeltaM = 0 coldspot (theta_m = 1e-12) cannot spuriously trigger a multi-founder breakpoint."""
    B, j = 8, 4
    theta_cold = np.full(B - 1, 1e-12, dtype=np.float64)

    def _build_coldspot(k_linked: int):
        # Parent 0 = (0, 1); k_linked children switch 0 -> 1 at edge j; plus 4 free samples touching label 0
        # on distinct pairs (0 -> {2,3,4,5}) and 4 free samples touching label 1 on distinct pairs (1 -> {2,3,4,5})
        # so no single free pair reaches min_samples=2, while labels 0 and 1 both have >= 4 switching samples.
        N = 1 + k_linked + 8
        X = np.zeros((N, 2, B), dtype=np.int64)
        V = np.full((N, 2, B), -1, dtype=np.int8)
        par = np.full((N, 2), -1, dtype=np.int64)
        X[0, 0, :] = 0
        X[0, 1, :] = 1
        for c in range(1, 1 + k_linked):
            par[c, 0] = 0
            V[c, 0, :j] = 0
            V[c, 0, j:] = 1
            X[c, 0, :j] = 0
            X[c, 0, j:] = 1
            X[c, 1, :] = 7
        base = 1 + k_linked
        for idx, dst in enumerate((2, 3, 4, 5)):
            X[base + idx, 0, :j] = 0
            X[base + idx, 0, j:] = dst
            X[base + idx, 1, :] = 7
            X[base + 4 + idx, 0, :j] = 1
            X[base + 4 + idx, 0, j:] = dst
            X[base + 4 + idx, 1, :] = 7
        return X, V, par

    for k_linked in (1, 2):
        X, V, par = _build_coldspot(k_linked)
        assert junction_candidates(_inputs(X, V, par, dm=0.0, theta_m=theta_cold)) == []

    # At k_linked == JUNCTION_LINKED_MIN_MEIOSES (3), the edge now qualifies and nominates (0, 1).
    X3, V3, par3 = _build_coldspot(3)
    cands3 = junction_candidates(_inputs(X3, V3, par3, dm=0.0, theta_m=theta_cold))
    assert any(c[1:] == (j, 0, 1) for c in cands3)
