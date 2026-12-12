"""PRESERVE_BG 2-state parent painting-failure HMM: stochasticity, 0/1 REF/ALT swap equivariance,
sound 2S x S upper-bound certificates, scalar vs read-state and cross-engine equivalence,
parent-BG / mispainting recovery, detached-null unrelated firewall, and K = 30 scaling."""

from __future__ import annotations

import time
from dataclasses import replace

import numba
import numpy as np
import pytest

from haplotype_reconstruction.contracts.pedigree import ChildReads, HammingTransition, ParentEligibility
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.pedigree import (
    child_reads,
    forward,
    projection,
    read_block_forward,
    read_m2,
    read_score,
    read_sources,
    relatives,
    resident,
    selective_bounds,
    selective_m1,
    selective_screen,
)
from haplotype_reconstruction.science.pedigree.read_gaps import ForeignReads
from haplotype_reconstruction.stages.pedigree import prepare as stage_prepare, screen
from tests.methods.pedigree_ps import _builders as B

pytestmark = pytest.mark.method_unit("ps10", "ps11")


def _build_reads(comp, *, classes: int = 3, neutral: bool = False, structured: bool = False, seed: int = 7):
    """Build valid ChildReads (fixed-width or structured foreign-class gaps) matching comp.observed."""
    rng = np.random.default_rng(seed)
    n = comp.observed.shape[0]
    counts = comp.observed.sum(axis=1).astype(np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    total = int(offsets[-1])
    initial = rng.dirichlet(np.ones(classes), size=n)
    if structured:
        # Own classes = classes - 2, foreign donors = 2 -> operator shape [K, own + 1, classes + 1]
        own = max(1, classes - 2)
        op = np.zeros((total, own + 1, classes + 1), dtype=np.float32)
        for k in range(total):
            for i in range(own):
                row = rng.dirichlet(np.ones(classes))
                op[k, i, :classes] = row.astype(np.float32)
            persist = float(rng.uniform(0.05, 0.35))
            rem = (1.0 - persist) * rng.dirichlet(np.ones(classes))
            op[k, own, :classes] = rem.astype(np.float32)
            op[k, own, classes] = np.float32(persist)
    else:
        op = np.empty((total, classes, classes), dtype=np.float32)
        for k in range(total):
            if k % 5 == 0:
                row = rng.dirichlet(np.ones(classes)).astype(np.float32)
                op[k, :] = row
            else:
                op[k] = rng.dirichlet(np.ones(classes), size=classes).astype(np.float32)
    if neutral:
        ratio = np.ones((total, 4, classes), dtype=np.float32)
    else:
        ratio = rng.uniform(0.5, 1.5, size=(total, 4, classes)).astype(np.float32)
    return ChildReads(offsets=offsets, initial=initial, operator=op, ratio=ratio)


# (a) Exact stochasticity of transitions (row sums == 1 within 1e-10) and kernel match
@pytest.mark.parametrize("seed,states,bins", [(101, 3, 5), (102, 5, 6), (103, 2, 4)])
def test_parent_failure_transitions_are_strictly_stochastic_and_match_kernel(seed, states, bins):
    comp = B.component(seed, n=4, states=states, bins=bins, per_bin=3)
    state = resident.resident(comp, B.parameters())
    p, t = state.projection, state.terms
    assert np.all((p.raw_background >= 0.0) & (p.raw_background <= 1.0))
    assert np.all((p.failure_init >= 0.0) & (p.failure_init <= 1.0))
    assert np.all((p.failure_enter >= 0.0) & (p.failure_enter <= 1.0))
    assert np.all((p.failure_exit >= 0.0) & (p.failure_exit <= 1.0))

    # Tolerance 1e-10 sits well above float64 ULP/FMA/reduction-order drift and far below any meaningful probability scale.
    prob_atol = 1e-10

    # Boundary behavior of parent_failure_chain (exact Z = F v B projection) at g in {0, 0.5, 1} and tau in {0, 0.01, 0.5}.
    raw_bg = np.array([[0.0, 0.0, 0.5, 1.0], [0.5, 1.0, 0.0, 0.5]], dtype=np.float64)
    sel = np.array([0.0, 0.01, 0.5], dtype=np.float64)
    fi, fe, fx = projection.parent_failure_chain(raw_bg, sel, 0.2, 0.0025)
    pf = 0.2 / (0.2 + 400.0)
    np.testing.assert_allclose(fi[0], pf, rtol=0, atol=prob_atol)
    np.testing.assert_allclose(fi[1], pf + (1.0 - pf) * (1.0 / 3.0), rtol=0, atol=prob_atol)
    np.testing.assert_allclose(fe[0, 0], 0.0, rtol=0, atol=prob_atol)  # tau=0, g: 0 -> 0 => p01=0
    np.testing.assert_allclose(fx[0, 0], 0.0, rtol=0, atol=prob_atol)  # tau=0, g: 0 -> 0 => p10=0
    # tau=0.5 (mx=1.0), g: 0.5 -> 1.0 (q_next=0.5) => independent redraw: p10 = (1 - pf) * (1 - q_next) = 0.5 * (1 - pf)
    np.testing.assert_allclose(fx[0, 2], 0.5 * (1.0 - pf), rtol=0, atol=prob_atol)
    mx_01 = -np.expm1(-(0.2 + 400.0) * (-0.5 * np.log1p(-0.02)))
    # tau=0.01, g: 1.0 -> 0.0 (q: 0.5 -> 0.0): exact Z = F v B exit probability
    expected_fx_11 = (1.0 - pf) * (pf * mx_01 * 0.5 + 0.5) / (pf + (1.0 - pf) * 0.5)
    np.testing.assert_allclose(fx[1, 1], expected_fx_11, rtol=0, atol=prob_atol)
    # Pure g = 0 -> 0 edge at tau = 0.01 matches the base continuous-time failure chain identically.
    _, fe_zero, fx_zero = projection.parent_failure_chain(
        np.zeros((1, 2), dtype=np.float64), np.array([0.01], dtype=np.float64), 0.2, 0.0025
    )
    np.testing.assert_allclose(fe_zero[0, 0], pf * mx_01, rtol=0, atol=prob_atol)
    np.testing.assert_allclose(fx_zero[0, 0], (1.0 - pf) * mx_01, rtol=0, atol=prob_atol)

    # Full 2S x 2S matrix row stochasticity and exact match with advance_parent_slot on both axes.
    rng = np.random.default_rng(seed + 500)
    for parent in range(4):
        init_vec = np.concatenate([(1.0 - p.failure_init[parent]) * p.pi[parent, 0],
                                   p.failure_init[parent] * t.null_frequency[0, 0]])
        np.testing.assert_allclose(init_vec.sum(), 1.0, rtol=0, atol=prob_atol)
        for k in range(bins - 1):
            t_2s = B.parent_failure_transition(p, comp, parent, k, t.null_frequency[0, k + 1])
            assert np.all(t_2s >= -prob_atol)
            # Reachable rows sum strictly to 1.0 within prob_atol.
            np.testing.assert_allclose(t_2s.sum(axis=1), 1.0, rtol=0, atol=prob_atol)
            # Verify forward.advance_parent_slot against T_2S on axis 0 and axis 1.
            x0 = rng.uniform(size=(states, states))
            x1 = rng.uniform(size=(states, states))
            for axis in (0, 1):
                a_in, d_in = x0.copy(), x1.copy()
                par_stay = np.empty((states, states))
                work = np.empty((states, states))
                prefix = np.empty(states + 1)
                suffix = np.empty(states + 1)
                forward.advance_parent_slot(
                    a_in, d_in, par_stay, work, p.pi[parent, k + 1],
                    p.stay[parent, k], p.alpha[parent, k], p.beta[parent, k],
                    p.row_arm[parent, k], p.column_arm[parent, k], p.pivot[parent, k],
                    p.excursion[parent, k], p.branch[parent, k],
                    t.null_diagonal[0, k], t.null_off[0, k], t.null_frequency[0, k + 1],
                    p.failure_enter[parent, k], p.failure_exit[parent, k], axis, prefix, suffix,
                )
                if axis == 0:
                    stacked = np.vstack([x0, x1])
                    expected = t_2s.T @ stacked
                    np.testing.assert_allclose(a_in, expected[:states], rtol=0, atol=prob_atol)
                    np.testing.assert_allclose(d_in, expected[states:], rtol=0, atol=prob_atol)
                else:
                    stacked = np.hstack([x0, x1])
                    expected = stacked @ t_2s
                    np.testing.assert_allclose(a_in, expected[:, :states], rtol=0, atol=prob_atol)
                    np.testing.assert_allclose(d_in, expected[:, states:], rtol=0, atol=prob_atol)


# (b) Exact 0/1 REF/ALT swap invariance (within 1e-10)
def test_ref_alt_swap_invariance():
    rng = np.random.default_rng(202)
    n, states, bins, per_bin = 5, 4, 6, 4
    markers = bins * per_bin
    emissions = B.log_emissions(rng, n, states, bins)
    gl = B.genotype_likelihoods(rng, n, markers)
    observed = rng.uniform(size=(n, markers)) < 0.85
    named = rng.integers(0, 2, size=(states - 1, markers)).astype(np.int8)
    named[rng.uniform(size=named.shape) < 0.15] = -1
    selector = rng.uniform(0.01, 0.15, size=bins - 1)
    comp_a = B.component(202, n=n, states=states, bins=bins, per_bin=per_bin,
                         emissions=emissions, gl=gl, observed=observed, named=named, selector=selector)
    named_swapped = np.where(named >= 0, 1 - named, -1).astype(np.int8)
    gl_swapped = np.ascontiguousarray(gl[:, :, ::-1])
    comp_b = B.component(202, n=n, states=states, bins=bins, per_bin=per_bin,
                         emissions=emissions, gl=gl_swapped, observed=observed, named=named_swapped,
                         selector=selector)

    sa = resident.resident(comp_a, B.parameters())
    sb = resident.resident(comp_b, B.parameters())
    pa, ta = sa.projection, sa.terms
    pb, tb = sb.projection, sb.terms

    # Source posteriors and 2-state failure chain are strictly 0/1 equivariant.
    np.testing.assert_allclose(pa.raw_background, pb.raw_background, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pa.failure_init, pb.failure_init, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pa.failure_enter, pb.failure_enter, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pa.failure_exit, pb.failure_exit, rtol=0, atol=1e-10)

    claim = lambda: None  # noqa: E731
    pairs = np.array([(c, q) for c in range(n) for q in range(n) if c != q], dtype=np.int64)
    trios = np.array([(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)],
                     dtype=np.int64)
    z_a = read_score.component_m0(pa, ta, np.ones(n, bool), claim)
    z_b = read_score.component_m0(pb, tb, np.ones(n, bool), claim)
    m1_a = read_score.component_m1(pa, ta, pairs, z_a, 0, ta.common_null_second(pa, 0, n), claim)
    m1_b = read_score.component_m1(pb, tb, pairs, z_b, 0, tb.common_null_second(pb, 0, n), claim)
    m2_a = read_score.component_m2(pa, ta, trios)
    m2_b = read_score.component_m2(pb, tb, trios)
    axis = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    blk_a = read_block_forward.component_block_scores(pa, ta, trios, axis, 2, claim)
    blk_b = read_block_forward.component_block_scores(pb, tb, trios, axis, 2, claim)
    rm2_a, _ = read_m2.component_scores(pa, ta, trios, axis, 2, claim)
    rm2_b, _ = read_m2.component_scores(pb, tb, trios, axis, 2, claim)

    # All configuration scores agree within 1e-10 under REF/ALT swap.
    np.testing.assert_allclose(z_a, z_b, rtol=0, atol=1e-10)
    np.testing.assert_allclose(m1_a, m1_b, rtol=0, atol=1e-10)
    np.testing.assert_allclose(m2_a, m2_b, rtol=0, atol=1e-10)
    np.testing.assert_allclose(blk_a, blk_b, rtol=0, atol=1e-10)
    np.testing.assert_allclose(rm2_a, rm2_b, rtol=0, atol=1e-10)

    ga = selective_bounds.Geometry(comp_a, pa, np.ones(n, bool), claim)
    gb = selective_bounds.Geometry(comp_b, pb, np.ones(n, bool), claim)
    ua = ga.upper(pa, ta, np.arange(n, dtype=np.int64), z_a, claim)
    ub = gb.upper(pb, tb, np.arange(n, dtype=np.int64), z_b, claim)
    np.testing.assert_allclose(ua, ub, rtol=0, atol=1e-10)


# (c) Exact upper-bound certificate soundness across clean, parent-BG, single-bin, and read-state cases
@pytest.mark.parametrize("seed,states,bins,bg_stretch", [
    (301, 3, 1, False),
    (302, 2, 10, False),
    (303, 5, 18, False),
    (304, 4, 16, True),
    (305, 9, 12, True),
])
def test_upper_certificate_soundness_clean_and_parent_bg(seed, states, bins, bg_stretch):
    n = 7
    rng = np.random.default_rng(seed)
    emissions = B.log_emissions(rng, n, states, bins, scale=3.0)
    if bg_stretch:
        # Force strong parent-BG stretches on candidates 1, 2, 3 (including bin 0 and interior bins),
        # while giving candidates 1 and 2 identical painted state_classes to test multi-member group bounds.
        bg = states - 1
        e4 = emissions.reshape(n, states, states, bins)
        e4[1, bg, 0, :bins // 2] = 15.0
        e4[1, 0, bg, :bins // 2] = 15.0
        e4[2, bg, bg, bins // 3:2 * bins // 3] = 15.0
        e4[3, bg, 0, :] = 8.0
        emissions = np.ascontiguousarray(e4.reshape(n, states * states, bins))
    comp = B.component(seed, n=n, states=states, bins=bins, per_bin=3, unavailable=(6,), emissions=emissions)
    if bg_stretch:
        # Force candidates 1 and 2 into the SAME painted-word group despite different raw_bg profiles!
        classes = comp.state_classes.copy()
        classes[2] = classes[1]
        comp = replace(comp, state_classes=classes)

    elig = ParentEligibility.unrestricted(tuple(f"s{i}" for i in range(n)))
    prepared = B.chromosome("chr1", (comp,))
    st = screen.setup(prepared, elig, B.parameters())
    children = np.arange(n, dtype=np.int64)
    allowed = elig.parents[children]
    st, upper = screen.bound(st, children, allowed)
    pairs = np.argwhere(allowed).astype(np.int64)
    _, exact = screen.query(st, pairs, 0, n)
    assert np.all(np.isfinite(exact))
    # Strict upper-bound soundness (as enforced by selective_m1.search_batch).
    assert np.all(exact <= upper[pairs[:, 0], pairs[:, 1]])
    # Also verify full certified selective_m1.search_batch completes with zero InvariantError.
    def _score_cb(requests):
        return screen.query(st, requests[:, 1:], 0, n)[1]
    batch_res = selective_m1.search_batch(
        upper[None], children, allowed, st.zero[None], np.array([bins], dtype=np.float64), B.parameters(), _score_cb
    )
    assert len(batch_res["retained"]) == n


def test_upper_certificate_soundness_with_read_state():
    comp = B.component(306, n=5, states=4, bins=8, per_bin=3, unavailable=(4,))
    comp_reads = replace(comp, child_reads=_build_reads(comp, classes=3, neutral=False, seed=306))
    elig = ParentEligibility.unrestricted(tuple(f"s{i}" for i in range(5)))
    prepared = B.chromosome("chr1", (comp_reads,))
    components = selective_screen.prepare(prepared, elig, B.parameters())
    assert components[0].resident.terms.n_classes == 3
    children = np.arange(5, dtype=np.int64)
    upper = components[0].bound(children, (0, 5), elig.parents)
    pairs = np.argwhere(elig.parents).astype(np.int64)
    exact = components[0].exact(pairs, 0, 5)
    assert np.all(exact <= upper[pairs[:, 0], pairs[:, 1]] + 1e-9)
    # Verify certified search_batch with read-state EXACT_CERTIFICATE succeeds cleanly.
    batch_res = selective_m1.search_batch(
        upper[None], children, elig.parents, components[0].zero[None], np.array([8.0]),
        B.parameters(), lambda req: components[0].exact(req[:, 1:], 0, 5),
    )
    assert len(batch_res["retained"]) == 5


# (d) Exact scalar vs read-state (C=1 vs C>1 neutral) AND cross-engine equivalence
def test_scalar_vs_neutral_read_state_equivalence():
    n, states, bins = 5, 4, 6
    comp_scalar = B.component(401, n=n, states=states, bins=bins, per_bin=3, unavailable=(4,))
    comp_reads = replace(comp_scalar, child_reads=_build_reads(comp_scalar, classes=3, neutral=True, seed=401))

    s1 = resident.resident(comp_scalar, B.parameters())
    sr = resident.resident(comp_reads, B.parameters())
    p1, t1 = s1.projection, s1.terms
    pr, tr = sr.projection, sr.terms
    assert t1.n_classes == 1 and tr.n_classes == 3

    claim = lambda: None  # noqa: E731
    pairs = np.array([(c, q) for c in range(n) for q in range(n) if c != q], dtype=np.int64)
    trios = np.array([(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)],
                     dtype=np.int64)
    axis = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)

    z1 = read_score.component_m0(p1, t1, np.ones(n, bool), claim)
    zr = read_score.component_m0(pr, tr, np.ones(n, bool), claim)
    m1_1 = read_score.component_m1(p1, t1, pairs, z1, 0, t1.common_null_second(p1, 0, n), claim)
    m1_r = read_score.component_m1(pr, tr, pairs, zr, 0, tr.common_null_second(pr, 0, n), claim,
                                   tr.class_cache(pr, 0, n))
    m2_1 = read_score.component_m2(p1, t1, trios)
    m2_r = read_score.component_m2(pr, tr, trios)
    blk_1 = read_block_forward.component_block_scores(p1, t1, trios, axis, 2, claim)
    blk_r = read_block_forward.component_block_scores(pr, tr, trios, axis, 2, claim)
    rm2_1, rpcs_1 = read_m2.component_scores(p1, t1, trios, axis, 2, claim)
    rm2_r, rpcs_r = read_m2.component_scores(pr, tr, trios, axis, 2, claim)

    # Neutral read classes carry float32 operators (roundoff ~1e-7); 1e-6 covers float32 op rounding across bins.
    np.testing.assert_allclose(z1, zr, rtol=0, atol=1e-6)
    np.testing.assert_allclose(m1_1, m1_r, rtol=0, atol=1e-6)
    np.testing.assert_allclose(m2_1, m2_r, rtol=0, atol=1e-6)
    np.testing.assert_allclose(blk_1, blk_r, rtol=0, atol=1e-6)
    np.testing.assert_allclose(rm2_1, rm2_r, rtol=0, atol=1e-6)
    # Within the same precision, all three M2 engines agree tightly.
    np.testing.assert_allclose(m2_1, blk_1.sum(axis=1), rtol=0, atol=1e-10)
    np.testing.assert_allclose(m2_1, rm2_1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(m2_r, blk_r.sum(axis=1), rtol=0, atol=1e-9)
    np.testing.assert_allclose(m2_r, rm2_r, rtol=0, atol=1e-9)
    both_avail = pr.available[trios[:, 1]] & pr.available[trios[:, 2]]
    np.testing.assert_allclose(rpcs_1[both_avail], blk_1[both_avail], rtol=0, atol=1e-10)
    np.testing.assert_allclose(rpcs_r[both_avail], blk_r[both_avail], rtol=0, atol=1e-9)


@pytest.mark.parametrize("states,structured", [(4, False), (10, False), (4, True), (10, True)])
def test_cross_engine_m2_equivalence_dense_and_factored_with_reads(states, structured):
    """Verify read_score.component_m2, read_block_forward.component_block_scores, and read_m2.component_scores
    agree across dense bridges (S<=8), factored bridges (S>8), fixed-width reads, and structured foreign reads."""
    n, bins = 5, 6
    comp = B.component(410 + states + int(structured), n=n, states=states, bins=bins, per_bin=3)
    comp = replace(comp, child_reads=_build_reads(comp, classes=4, neutral=False, structured=structured, seed=415))
    state = resident.resident(comp, B.parameters())
    p, t = state.projection, state.terms
    claim = lambda: None  # noqa: E731
    trios = np.array([(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)],
                     dtype=np.int64)
    axis = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    m2_score = read_score.component_m2(p, t, trios)
    blk = read_block_forward.component_block_scores(p, t, trios, axis, 2, claim)
    rm2_tot, rm2_pcs = read_m2.component_scores(p, t, trios, axis, 2, claim)
    np.testing.assert_allclose(m2_score, blk.sum(axis=1), rtol=0, atol=1e-9)
    np.testing.assert_allclose(m2_score, rm2_tot, rtol=0, atol=1e-9)
    np.testing.assert_allclose(rm2_pcs, blk, rtol=0, atol=1e-9)

    # Also verify relatives.component_contrasts runs cleanly and produces finite contrasts.
    pairs = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    sec, fs, usable = relatives.component_contrasts(comp, B.parameters(), pairs)
    assert np.all(usable) and np.all(np.isfinite(sec)) and np.all(np.isfinite(fs))


# (e) Parent-BG stretch recovery (interior stretch, bin-0 stretch, and mispainted wrong-founder tract)
@pytest.mark.parametrize("failure_mode", ["interior_bg", "bin0_bg", "wrong_founder"])
def test_parent_painting_failure_stretch_recovers_positive_m1_minus_m0(failure_mode):
    """Realistic multi-crossover 40-bin chromosome where true parent P and child share founder switches
    (0 -> 1 -> 0 -> 1 along the chromosome), except on a parent failure tract where P is painted (BG, 1) with
    corrupted BG reads (interior or bin-0) or mispainted as a wrong named founder (4, 1) over a short foreign-read
    tract (~0.6 cM). PRESERVE_BG recovers strongly positive M1 - M0 whereas legacy z=0-only collapses negative."""
    rng = np.random.default_rng(501)
    states, bins, per_bin = 8, 40, 10
    markers = bins * per_bin
    named = rng.integers(0, 2, size=(states - 1, markers)).astype(np.int8)
    n = 8
    p_hap = np.array(([0] * 5 + [1] * 5) * 4, dtype=np.int64)
    q_hap = np.array([2] * 20 + [3] * 20, dtype=np.int64)
    emissions = np.full((n, states, states, bins), -14.0)
    gl = np.empty((n, markers, 3))

    def set_sample(row, h1, h2):
        for b in range(bins):
            a, c = int(h1[b]), int(h2[b])
            emissions[row, a, c, b] = emissions[row, c, a, b] = 0.0
            s0, s1 = b * per_bin, (b + 1) * per_bin
            dosage = named[a, s0:s1] + named[c, s0:s1]
            gl[row, s0:s1] = 0.01
            gl[row, np.arange(s0, s1), dosage] = 0.98

    set_sample(0, np.full(bins, 0), np.full(bins, 1))  # P = (0, 1)
    set_sample(1, np.full(bins, 2), np.full(bins, 3))  # Q = (2, 3)
    set_sample(2, p_hap, q_hap)                         # child inherits (p_hap, q_hap)
    for u in range(3, n):
        set_sample(u, np.full(bins, 4 + (u % 3)), np.full(bins, 4 + ((u + 1) % 3)))

    bg = states - 1
    selector = np.full(bins - 1, 0.03, dtype=np.float64)
    if failure_mode == "interior_bg":
        bad_bins = slice(20, 25)
        emissions[0, :, :, bad_bins] = -14.0
        emissions[0, bg, 1, bad_bins] = 0.0
        emissions[0, 1, bg, bad_bins] = 0.0
        bad_sites = slice(20 * per_bin, 25 * per_bin)
        opp_dosage = (1 - named[0, bad_sites]) + named[1, bad_sites]
        gl[0, bad_sites] = 0.005
        gl[0, np.arange(20 * per_bin, 25 * per_bin), opp_dosage] = 0.99
    elif failure_mode == "bin0_bg":
        bad_bins = slice(0, 5)
        emissions[0, :, :, bad_bins] = -14.0
        emissions[0, bg, 1, bad_bins] = 0.0
        emissions[0, 1, bg, bad_bins] = 0.0
        bad_sites = slice(0, 5 * per_bin)
        opp_dosage = (1 - named[0, bad_sites]) + named[1, bad_sites]
        gl[0, bad_sites] = 0.005
        gl[0, np.arange(0, 5 * per_bin), opp_dosage] = 0.99
    else:  # wrong_founder: 4-bin (~0.4 cM) foreign long-read mispainting tract like rc2_adq
        bad_bins = slice(20, 24)
        selector[19:24] = 0.001
        emissions[0, :, :, bad_bins] = -14.0
        emissions[0, 4, 1, bad_bins] = 0.0
        emissions[0, 1, 4, bad_bins] = 0.0

    comp = B.component(
        501, n=n, states=states, bins=bins, per_bin=per_bin,
        emissions=np.ascontiguousarray(emissions.reshape(n, states * states, bins)),
        gl=gl, observed=np.ones((n, markers), bool), named=named, selector=selector,
    )
    tr = HammingTransition(np.full(bins - 1, 0.01), np.full(states, 1.0 / states))
    laws = B.source_laws(
        emissions.reshape(n, states * states, bins), tr, comp.selector_switch_probability,
        np.ones(n, bool), named, comp.bin_sizes, gl, comp.observed,
    )
    comp = replace(comp, transition=tr, sources=laws)
    state = resident.resident(comp, B.parameters())
    p, t = state.projection, state.terms
    claim = lambda: None  # noqa: E731
    zero = read_score.component_m0(p, t, np.ones(n, bool), claim)
    pairs = np.array([[2, 0], [2, 1], [2, 3]], dtype=np.int64)
    one_pbg = read_score.component_m1(p, t, pairs, zero, 0, None, claim)

    # Compare against legacy z=0-only (zero detachment probability).
    p_legacy = replace(
        p,
        failure_init=np.zeros_like(p.failure_init),
        failure_enter=np.zeros_like(p.failure_enter),
        failure_exit=np.ones_like(p.failure_exit),
    )
    one_legacy = read_score.component_m1(p_legacy, t, pairs, zero, 0, None, claim)

    # PRESERVE_BG recovers strongly positive M1 - M0 for true parent P while legacy collapses deeply negative.
    assert one_pbg[0] - zero[2] > 5.0
    assert one_legacy[0] - zero[2] < -15.0
    assert one_pbg[0] > one_legacy[0] + 20.0
    # True parent P still strongly beats unrelated U1 under PRESERVE_BG.
    assert one_pbg[0] > one_pbg[2] + 50.0
    # M2 with true parents (P, Q) strongly beats (U1, Q).
    two = read_score.component_m2(p, t, np.array([[2, 0, 1], [2, 3, 1]], dtype=np.int64))
    assert two[0] > two[1] + 50.0


# (f) Unrelated firewall: z = 1 detached score NEVER exceeds M0
def test_detached_firewall_equals_m0_and_unrelated_never_beats_m0():
    rng = np.random.default_rng(601)
    states, bins, per_bin = 6, 10, 6
    markers = bins * per_bin
    named = rng.integers(0, 2, size=(states - 1, markers)).astype(np.int8)
    n = 4
    painted = [(0, 1), (2, 3), (0, 2), (4, 4)]  # 2=child (0,2), 3=unrelated (4,4)
    emissions = np.full((n, states, states, bins), -14.0)
    gl = np.empty((n, markers, 3))
    for row, (a, b) in enumerate(painted):
        emissions[row, a, b] = emissions[row, b, a] = 0.0
        dosage = named[a] + named[b]
        gl[row] = 0.02
        gl[row, np.arange(markers), dosage] = 0.96
    comp = B.component(
        601, n=n, states=states, bins=bins, per_bin=per_bin,
        emissions=np.ascontiguousarray(emissions.reshape(n, states * states, bins)),
        gl=gl, observed=np.ones((n, markers), bool), named=named, selector=np.full(bins - 1, 0.01),
    )
    state = resident.resident(comp, B.parameters())
    p, t = state.projection, state.terms
    claim = lambda: None  # noqa: E731
    zero = read_score.component_m0(p, t, np.ones(n, bool), claim)

    # Permanently detached parent (z=1 everywhere) has EXACTLY the same likelihood as M0 for both M1 and M2!
    p_detached = replace(
        p,
        failure_init=np.ones_like(p.failure_init),
        failure_enter=np.ones_like(p.failure_enter),
        failure_exit=np.zeros_like(p.failure_exit),
    )
    one_det = read_score.component_m1(p_detached, t, np.array([[2, 3], [2, 0]], dtype=np.int64), zero, 0, None, claim)
    two_det = read_score.component_m2(p_detached, t, np.array([[2, 0, 3]], dtype=np.int64))
    np.testing.assert_allclose(one_det, [zero[2], zero[2]], rtol=0, atol=1e-10)
    np.testing.assert_allclose(two_det, [zero[2]], rtol=0, atol=1e-10)

    # Under real PRESERVE_BG, an incompatible unrelated candidate U stays strictly below M0 (never exploits z=1).
    one_unrel = read_score.component_m1(p, t, np.array([[2, 3]], dtype=np.int64), zero, 0, None, claim)
    assert one_unrel[0] < zero[2] - 1.0


# (g) K = 30 (S = 31) timing and scaling smoke check (< 1 s warm)
def test_k30_scaling_and_certificate_smoke():
    n, states, bins, per_bin = 8, 31, 10, 4
    comp = B.component(701, n=n, states=states, bins=bins, per_bin=per_bin)
    params = B.parameters()
    claim = lambda: None  # noqa: E731
    pairs = np.array([(c, q) for c in range(n) for q in range(n) if c != q], dtype=np.int64)
    trios = np.array([(0, a, b) for a in range(1, n) for b in range(a + 1, n)], dtype=np.int64)
    axis = np.zeros(bins, dtype=np.int64)

    # Warm up Numba dispatchers on this S=31 workload first, then measure warm runtime.
    state = resident.resident(comp, params, include_pair_masses=False)
    p, t = state.projection, state.terms
    zero = read_score.component_m0(p, t, np.ones(n, bool), claim)
    prods = t.common_null_second(p, 0, n)
    _ = read_score.component_m1(p, t, pairs, zero, 0, prods, claim)
    _ = read_score.component_m2(p, t, trios)
    _ = read_block_forward.component_block_scores(p, t, trios, axis, 1, claim)
    _ = read_m2.component_scores(p, t, trios, axis, 1, claim)
    geom = selective_bounds.Geometry(comp, p, np.ones(n, bool), claim)
    _ = geom.upper(p, t, np.arange(n, dtype=np.int64), zero, claim)

    t0 = time.perf_counter()
    state = resident.resident(comp, params, include_pair_masses=False)
    p, t = state.projection, state.terms
    zero = read_score.component_m0(p, t, np.ones(n, bool), claim)
    prods = t.common_null_second(p, 0, n)
    m1 = read_score.component_m1(p, t, pairs, zero, 0, prods, claim)
    m2 = read_score.component_m2(p, t, trios)
    blk = read_block_forward.component_block_scores(p, t, trios, axis, 1, claim)
    rm2, _ = read_m2.component_scores(p, t, trios, axis, 1, claim)
    geom = selective_bounds.Geometry(comp, p, np.ones(n, bool), claim)
    upper = geom.upper(p, t, np.arange(n, dtype=np.int64), zero, claim)
    elapsed = time.perf_counter() - t0

    assert np.all(np.isfinite(m1)) and np.all(np.isfinite(m2))
    assert np.all(m1 <= upper[pairs[:, 0], pairs[:, 1]])
    np.testing.assert_allclose(m2, blk[:, 0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(m2, rm2, rtol=0, atol=1e-9)
    assert elapsed < 1.0, f"K=30 (S=31) warm scoring+certificate took {elapsed:.3f}s (>= 1.0s)"
    # Verify tile_limit keeps the 4-layer [count, 4, C, S, S] float64 tile workspace L2-resident (<= 1 MiB) at K=30.
    cap = read_block_forward.tile_limit(states, 6)
    assert 1 <= cap < read_block_forward.TILE_ROWS
    assert cap * 8 * 4 * 6 * states * states <= (1 << 20)


# (h) Adversarial-review regression suite (items 1A-1, 1A-2, 1A-3, 1B-5, 1B-7)
def test_zero_observed_child_read_state_equivalence_and_batch_reads():
    """A child with 0 observed markers under C = 4 must score identically (0.0) across read_m2, read_score,
    and read_block_forward, even when legacy initial[child] is non-canonical; and batch_reads must write
    canonical [1, 0, ..., 0] for zero-slot non-deep children (both with and without foreign reads)."""
    n, states, bins, per_bin = 5, 4, 6, 3
    comp = B.component(801, n=n, states=states, bins=bins, per_bin=per_bin)
    observed = comp.observed.copy()
    observed[0, :] = False  # child 0 has 0 observed markers
    comp = replace(comp, observed=observed)
    reads = _build_reads(comp, classes=4, neutral=False, seed=802)
    # Deliberately supply a non-canonical initial law on zero-slot child 0 (sum = 1, initial[0, 0] < 1)
    # to verify read_m2 does not drop initial[0, 1:] and introduce a log(initial[0, 0]) < 0 bias.
    bad_init = reads.initial.copy()
    bad_init[0] = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    assert reads.offsets[1] == reads.offsets[0]
    comp_reads = replace(comp, child_reads=replace(reads, initial=bad_init))

    state = resident.resident(comp_reads, B.parameters())
    p, t = state.projection, state.terms
    claim = lambda: None  # noqa: E731
    trios = np.array([(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)],
                     dtype=np.int64)
    axis = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    m2_score = read_score.component_m2(p, t, trios)
    blk = read_block_forward.component_block_scores(p, t, trios, axis, 2, claim)
    rm2_tot, rm2_pcs = read_m2.component_scores(p, t, trios, axis, 2, claim)

    # Tolerance 1e-9 covers float64 accumulation across read/M2 engines while far below any log-likelihood scale.
    zero_rows = trios[:, 0] == 0
    np.testing.assert_allclose(m2_score[zero_rows], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(blk[zero_rows], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(rm2_tot[zero_rows], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(rm2_pcs[zero_rows], 0.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(m2_score, blk.sum(axis=1), rtol=0, atol=1e-9)
    np.testing.assert_allclose(m2_score, rm2_tot, rtol=0, atol=1e-9)
    np.testing.assert_allclose(rm2_pcs, blk, rtol=0, atol=1e-9)

    # Verify child_reads.batch_reads writes canonical [1, 0, ..., 0] for zero-slot non-deep samples.
    rng = np.random.default_rng(803)
    m_sites, own = 6, 3
    chosen = np.arange(m_sites, dtype=np.int64)
    obs = np.zeros((3, m_sites), dtype=bool)
    obs[1, [0, 3]] = True  # sample 0: 0 obs (non-deep); sample 1: 2 obs (non-deep); sample 2: deep
    deep = np.array([False, False, True], dtype=bool)
    laws = rng.dirichlet(np.ones(own), size=(m_sites, 3))
    composed = np.broadcast_to(np.eye(own, dtype=np.float64), (m_sites, 3, own, own)).copy()
    class_lik = rng.uniform(0.1, 1.0, size=(3, m_sites, 4, own))
    gl = rng.uniform(0.1, 1.0, size=(3, m_sites, 3))
    cohort = rng.uniform(0.1, 1.0, size=(3, m_sites))
    alt = rng.uniform(0.05, 0.95, size=(4, m_sites))
    base_sites = read_sources.SiteParts(
        deep=deep, composed=composed, laws=laws, class_lik=class_lik, gl=gl, seen=obs, cohort=cohort, alt=alt,
        weight=np.ones((3, 1)), site_start=np.array([0], np.int64), site_stop=np.array([m_sites], np.int64),
        epsilon=0.01,
    )
    counts, init_plain, _, _ = child_reads.batch_reads(base_sites, chosen, obs)
    assert list(counts) == [0, 2, 0]
    np.testing.assert_allclose(init_plain[0], [1.0, 0.0, 0.0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(init_plain[1], laws[0, 1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(init_plain[2], [1.0, 0.0, 0.0], rtol=0, atol=1e-10)

    # Repeat with ForeignReads (and also test all-zero-observed non-deep batch).
    foreign = ForeignReads(
        counts=np.ones((3, m_sites, 2), dtype=np.float64),
        error=np.full(3, 0.01, dtype=np.float64),
        loss=np.zeros(3, dtype=np.float64),
        survival=np.full((3, m_sites), 0.5, dtype=np.float64),
        absent=np.full((3, m_sites), 0.5, dtype=np.float64),
        depth=np.array([0.4, 0.4, 0.4], dtype=np.float64),
    )
    f_sites = replace(base_sites, foreign=foreign)
    _, init_for, _, _ = child_reads.batch_reads(f_sites, chosen, obs)
    np.testing.assert_allclose(init_for[0], [1.0, 0.0, 0.0, 0.0], rtol=0, atol=1e-10)
    assert init_for[1, 3] > 0.0
    _, init_empty, _, _ = child_reads.batch_reads(f_sites, chosen, np.zeros_like(obs))
    np.testing.assert_allclose(init_empty, np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)), rtol=0, atol=1e-10)


def test_certified_screen_matches_bruteforce_with_mixed_bg_word_group_and_guards():
    """Verify certified selective_m1.search_batch matches brute-force exact scoring when two candidates share
    the same painted-word group in Geometry while having extreme opposite raw_background (g=0 vs g=1),
    plus Geometry.upper scalar guard, zero-mass tv=inf NaN safety, and parent_failure_chain parameter guards."""
    n, states, bins, per_bin = 6, 4, 8, 3
    comp = B.component(811, n=n, states=states, bins=bins, per_bin=per_bin)
    # Share state_classes between parents 1 and 2 so Geometry puts them in the SAME painted-word group on every block,
    # while parent 1 has raw_background g=0 and parent 2 has raw_background g=1!
    sc = comp.state_classes.copy()
    sc[2] = sc[1]
    comp = replace(comp, state_classes=sc)
    params = B.parameters()
    state = resident.resident(comp, params, include_pair_masses=False)
    p, t = state.projection, state.terms

    raw_bg = p.raw_background.copy()
    raw_bg[1, :] = 0.0
    raw_bg[2, :] = 1.0
    fi, fe, fx = projection.parent_failure_chain(
        raw_bg, comp.selector_switch_probability,
        params.relationship.failure_region_rate, params.relationship.failure_region_length,
    )
    p_mixed = replace(p, raw_background=raw_bg, failure_init=fi, failure_enter=fe, failure_exit=fx)

    claim = lambda: None  # noqa: E731
    children = np.arange(n, dtype=np.int64)
    allowed = ~np.eye(n, dtype=bool)
    zero = read_score.component_m0(p_mixed, t, np.ones(n, bool), claim)
    geom = selective_bounds.Geometry(comp, p_mixed, np.ones(n, bool), claim)
    # Confirm parents 1 and 2 truly landed in the same painted-word group on every block!
    assert all(b.which[1] == b.which[2] for part in geom.partitions for b in part)
    upper = geom.upper(p_mixed, t, children, zero, claim)

    all_pairs = np.argwhere(allowed).astype(np.int64)
    prods = t.common_null_second(p_mixed, 0, n)
    exact_vals = read_score.component_m1(p_mixed, t, all_pairs, zero, 0, prods, claim)
    exact_mat = np.full((n, n), -np.inf)
    exact_mat[all_pairs[:, 0], all_pairs[:, 1]] = exact_vals
    assert np.all(exact_vals <= upper[all_pairs[:, 0], all_pairs[:, 1]] + 1e-9)

    def _exact_cb(req):
        return exact_mat[req[:, 1], req[:, 2]]

    cert_res = selective_m1.search_batch(
        upper[None], children, allowed, zero[None], np.array([float(bins)]), params, _exact_cb
    )
    brute_res = selective_m1.search_batch(
        exact_mat[None], children, allowed, zero[None], np.array([float(bins)]), params, _exact_cb
    )
    assert len(cert_res["retained"]) == len(brute_res["retained"]) == n
    for c in range(n):
        assert np.array_equal(cert_res["retained"][c], brute_res["retained"][c])
    # Tolerance 1e-9 covers float64 rounding while far below any log-likelihood scale.
    np.testing.assert_allclose(cert_res["best"], brute_res["best"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(cert_res["cutoff"], brute_res["cutoff"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(cert_res["floors"], brute_res["floors"], rtol=0, atol=1e-9)

    # Zero-mass reference bridge row (held == 0 -> tv == inf) with constant emissions (span == 0) must stay finite (no NaN).
    gl_const = np.full_like(comp.genotype_likelihoods, 1.0 / 3.0)
    comp_const = replace(comp, genotype_likelihoods=gl_const)
    st_const = resident.resident(comp_const, params, include_pair_masses=False)
    p_zero_row = replace(
        st_const.projection,
        stay=np.zeros_like(st_const.projection.stay),
        alpha=np.zeros_like(st_const.projection.alpha),
        beta=np.zeros_like(st_const.projection.beta),
        row_arm=np.zeros_like(st_const.projection.row_arm),
        column_arm=np.zeros_like(st_const.projection.column_arm),
        excursion=np.zeros_like(st_const.projection.excursion),
    )
    geom_zero = selective_bounds.Geometry(comp_const, p_zero_row, np.ones(n, bool), claim)
    assert any(np.any(np.isinf(b.tv)) for part in geom_zero.partitions for b in part)
    z_const = read_score.component_m0(p_zero_row, st_const.terms, np.ones(n, bool), claim)
    u_zero = geom_zero.upper(p_zero_row, st_const.terms, children, z_const, claim)
    assert np.all(np.isfinite(u_zero))

    # Geometry.upper must reject non-scalar (n_classes > 1) ChildTerms.
    comp_reads = replace(comp, child_reads=_build_reads(comp, classes=3, neutral=False, seed=812))
    st_reads = resident.resident(comp_reads, params, include_pair_masses=False)
    with pytest.raises(InvariantError, match="scalar"):
        geom.upper(st_reads.projection, st_reads.terms, children, zero, claim)

    # parent_failure_chain input guards and extreme parameter stability (rate=0, tiny length).
    for bad_rate, bad_len in [(-0.1, 0.0025), (0.2, 0.0), (0.2, -1.0), (np.nan, 0.0025), (0.2, np.inf)]:
        with pytest.raises(InvariantError):
            projection.parent_failure_chain(raw_bg, comp.selector_switch_probability, bad_rate, bad_len)
    fi0, fe0, fx0 = projection.parent_failure_chain(raw_bg, comp.selector_switch_probability, 0.0, 0.0025)
    assert np.all(np.isfinite(fi0)) and np.all(np.isfinite(fe0)) and np.all(np.isfinite(fx0))
    fi_tiny, fe_tiny, fx_tiny = projection.parent_failure_chain(
        raw_bg, np.concatenate(([0.0], comp.selector_switch_probability[1:])), 0.2, 1e-320
    )
    assert np.all(np.isfinite(fi_tiny)) and np.all(np.isfinite(fe_tiny)) and np.all(np.isfinite(fx_tiny))


def test_cross_engine_b1_readonly_roundtrip_and_wide_classes():
    """Verify B = 1 single-bin components, PreparedAdapter read-only checkpoint round-trip, and C = 18
    (> read_m2._DENSE_CLASSES) wide read classes across read_score, read_block_forward, read_m2, and relatives."""
    params = B.parameters()
    claim = lambda: None  # noqa: E731
    adapter = stage_prepare.PreparedAdapter()

    for bins, classes, seed in [(1, 4, 821), (5, 18, 822)]:
        assert classes > read_m2._DENSE_CLASSES or bins == 1
        n, states = 5, 4
        comp = B.component(seed, n=n, states=states, bins=bins, per_bin=3)
        comp = replace(comp, child_reads=_build_reads(comp, classes=classes, neutral=False, seed=seed + 100))
        chrom = B.chromosome(f"chr_{bins}_{classes}", (comp,))
        payload = adapter.encode(chrom)
        # Recursively simulate read-only memory-mapped arrays returned by CheckpointFile.
        def _freeze(obj):
            if isinstance(obj, np.ndarray):
                obj.setflags(write=False)
            elif isinstance(obj, dict):
                for v in obj.values():
                    _freeze(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _freeze(v)
        _freeze(payload)
        decoded = adapter.decode(payload)
        comp_ro = decoded.components[0]
        state = resident.resident(comp_ro, params, include_pair_masses=False)
        p, t = state.projection, state.terms
        trios = np.array([(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)],
                         dtype=np.int64)
        axis = np.zeros(bins, dtype=np.int64)

        m2_score = read_score.component_m2(p, t, trios)
        blk = read_block_forward.component_block_scores(p, t, trios, axis, 1, claim)
        rm2_tot, rm2_pcs = read_m2.component_scores(p, t, trios, axis, 1, claim)
        assert np.all(np.isfinite(m2_score))
        # Tolerance 1e-9 accommodates float64 reduction-order differences across engines.
        np.testing.assert_allclose(m2_score, blk[:, 0], rtol=0, atol=1e-9)
        np.testing.assert_allclose(m2_score, rm2_tot, rtol=0, atol=1e-9)
        np.testing.assert_allclose(rm2_pcs, blk, rtol=0, atol=1e-9)

        pairs = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
        sec, fs, usable = relatives.component_contrasts(comp_ro, params, pairs)
        assert np.all(usable) and np.all(np.isfinite(sec)) and np.all(np.isfinite(fs))


def test_single_thread_numba_compatibility():
    """Verify every PRESERVE_BG scoring, certificate, and relative-contrast path runs cleanly under 1 Numba thread."""
    prev_threads = numba.get_num_threads()
    n, states, bins = 5, 4, 6
    comp = B.component(831, n=n, states=states, bins=bins, per_bin=3)
    comp_reads = replace(comp, child_reads=_build_reads(comp, classes=3, neutral=False, seed=832))
    params = B.parameters()
    claim = lambda: None  # noqa: E731
    pairs = np.array([(c, q) for c in range(n) for q in range(n) if c != q], dtype=np.int64)
    trios = np.array([(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)],
                     dtype=np.int64)
    axis = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    try:
        numba.set_num_threads(1)
        st_s = resident.resident(comp, params, include_pair_masses=False)
        ps, ts = st_s.projection, st_s.terms
        zs = read_score.component_m0(ps, ts, np.ones(n, bool), claim)
        m1s = read_score.component_m1(ps, ts, pairs, zs, 0, ts.common_null_second(ps, 0, n), claim)
        upper = selective_bounds.Geometry(comp, ps, np.ones(n, bool), claim).upper(
            ps, ts, np.arange(n, dtype=np.int64), zs, claim
        )
        assert np.all(m1s <= upper[pairs[:, 0], pairs[:, 1]] + 1e-9)

        st_r = resident.resident(comp_reads, params, include_pair_masses=False)
        pr, tr = st_r.projection, st_r.terms
        m2r = read_score.component_m2(pr, tr, trios)
        blkr = read_block_forward.component_block_scores(pr, tr, trios, axis, 2, claim)
        rm2r, _ = read_m2.component_scores(pr, tr, trios, axis, 2, claim)
        np.testing.assert_allclose(m2r, blkr.sum(axis=1), rtol=0, atol=1e-9)
        np.testing.assert_allclose(m2r, rm2r, rtol=0, atol=1e-9)
        sec, fs, usable = relatives.component_contrasts(comp_reads, params, pairs[:4])
        assert np.all(usable) and np.all(np.isfinite(sec)) and np.all(np.isfinite(fs))
    finally:
        numba.set_num_threads(prev_threads)


def _build_structured_reads(
    comp, *, classes: int = 6, donors: int = 1, with_resets: bool = True, subnormal_persist: bool = True, seed: int = 842
):
    """Build valid structured foreign-read ChildReads of shape [K, own + 1, classes + 1] with exact donors."""
    rng = np.random.default_rng(seed)
    n = comp.observed.shape[0]
    counts = comp.observed.sum(axis=1).astype(np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    total = int(offsets[-1])
    own = classes - donors
    assert own >= 1 and donors >= 1
    initial = rng.dirichlet(np.ones(classes), size=n)
    op = np.zeros((total, own + 1, classes + 1), dtype=np.float32)
    subnormal = np.float32(np.nextafter(np.float32(0.0), np.float32(1.0)))
    assert 0.0 < float(subnormal) < 1e-40
    # Identify exact interior bin-boundary observed slots (first observed marker of odd bins) so resets trigger
    # enter == 1 / leave == 1 on every child when with_resets and donors == 1.
    bin_stop = np.cumsum(comp.bin_sizes).astype(np.int64)
    reset_slots: set[int] = set()
    if with_resets and donors == 1:
        for ch in range(n):
            obs_prefix = np.cumsum(comp.observed[ch])
            base = int(offsets[ch])
            for b in range(len(bin_stop) - 1):
                if b == 1:
                    nxt = base + int(obs_prefix[bin_stop[b] - 1])
                    if nxt < int(offsets[ch + 1]):
                        reset_slots.add(nxt)
    for k in range(total):
        if k in reset_slots:
            # Exact reset marker (triggers enter == 1 / leave == 1) with optional subnormal persist.
            base_row = rng.dirichlet(np.ones(classes)).astype(np.float32)
            for i in range(own + 1):
                op[k, i, :classes] = base_row
            if subnormal_persist:
                op[k, own, classes] = subnormal
                # Maintain exact float32 equality op[own, own] + persist == op[0, own] for class_layout reset.
                assert np.float64(op[k, own, own]) + np.float64(subnormal) == np.float64(op[k, 0, own])
        else:
            for i in range(own):
                op[k, i, :classes] = rng.dirichlet(np.ones(classes)).astype(np.float32)
            persist = float(subnormal) if subnormal_persist else float(rng.uniform(0.05, 0.35))
            rem = (1.0 - persist) * rng.dirichlet(np.ones(classes))
            op[k, own, :classes] = rem.astype(np.float32)
            op[k, own, classes] = np.float32(persist)
    ratio = rng.uniform(0.5, 1.5, size=(total, 4, classes)).astype(np.float32)
    return ChildReads(offsets=offsets, initial=initial, operator=op, ratio=ratio)


@pytest.mark.parametrize(
    "classes,donors,with_resets,expected_modes",
    [
        (6, 1, True, {1}),       # production (K, 6, 7) with resets (enter==1, leave==1) + subnormal persist
        (4, 2, False, {1}),      # multi-donor (K, 3, 5)
        (18, 1, True, {1, 2}),   # wide structured: both _transpose_gap (mode=1, leave==1) and mode=2
        (18, 3, False, {1, 2}),  # wide multi-donor structured
    ],
)
def test_read_m2_structured_foreign_stripe_bank_and_subnormal_persist(classes, donors, with_resets, expected_modes):
    """Structured foreign-read operators (donors == 1 production shape (K, 6, 7) with resets and multi-donor / wide
    classes > _DENSE_CLASSES) with float32 subnormal persist entries run on read_m2's stripe-bank path with zero
    fallback, activate the expected bank plan modes, and match read_score.component_m2 and read_block_forward."""
    n, states, bins = 5, 4, 6
    comp = B.component(841 + classes + donors, n=n, states=states, bins=bins, per_bin=10)
    reads = _build_structured_reads(
        comp, classes=classes, donors=donors, with_resets=with_resets, subnormal_persist=True, seed=842 + classes
    )
    assert reads.operator.shape[1:] == (classes - donors + 1, classes + 1)
    comp = replace(comp, child_reads=reads)
    state = resident.resident(comp, B.parameters(), include_pair_masses=False)
    p, t = state.projection, state.terms
    if with_resets and donors == 1:
        assert np.any(t.read_reset), "donors==1 fixture must exercise exact resets"
        assert np.any(t.read_width[:, 1:-1] == 1), "donors==1 fixture must exercise interior enter==1/leave==1"
    claim = lambda: None  # noqa: E731
    trios = np.array([(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)],
                     dtype=np.int64)
    axis = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)

    # Verify _stripe_bank actually plans the expected non-zero mode(s) on this structured operator.
    children_here = np.arange(n, dtype=np.int64)
    enter = t.read_width[children_here, :bins]
    leave = t.read_width[children_here, 1 : bins + 1]
    jobs = np.column_stack((
        np.repeat(children_here, bins),
        t.site_start[children_here, :bins].ravel(),
        t.site_stop[children_here, :bins].ravel(),
        enter.ravel(),
        leave.ravel(),
    ))
    plans, _ = read_m2._stripe_bank(jobs, np.full(len(jobs), n - 1, dtype=np.int64), states, classes)
    assert expected_modes.issubset(set(map(int, plans[:, 2]))), f"Expected modes {expected_modes}, got {set(plans[:, 2])}"

    fast_tot, fast_pcs = read_m2._share_component(p, t, trios, axis, 2, claim)
    assert np.all(np.isfinite(fast_tot)), "structured foreign subnormal persist must not trigger reference fallback"
    assert np.all(np.isfinite(fast_pcs))
    ref_tot = read_score.component_m2(p, t, trios)
    blk_pcs = read_block_forward.component_block_scores(p, t, trios, axis, 2, claim)
    # Tolerance 1e-9 sits well above float64 reduction-order drift across engines.
    np.testing.assert_allclose(fast_tot, ref_tot, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fast_pcs, blk_pcs, rtol=0, atol=1e-9)


def test_read_m2_regular_rejects_malformed_and_dynamic_range_and_cross_bin_underflow():
    """Verify read_m2._regular rejects NaN/inf/negative corners and gaps, zero row sums, single-bin dynamic-range
    swings > 640 (Mode A), and isolated tiny-entry cross-bin underflow traps (Mode B), so read_m2.component_scores
    always falls back cleanly and matches read_score.component_m2 within 1e-9."""
    op_ok = np.array([[[0.9, 0.1, 0.0], [0.5, 0.4, 0.1]]], dtype=np.float32)
    corners_ok = np.ones((1, 4, 2), dtype=np.float64)
    assert read_m2._regular(op_ok, 0, 1, 2, corners_ok)

    # Malformed corners (NaN, inf, zero, negative)
    for bad_val in (np.nan, np.inf, 0.0, -1.0):
        c_bad = corners_ok.copy()
        c_bad[0, 2, 1] = bad_val
        assert not read_m2._regular(op_ok, 0, 1, 2, c_bad)

    # Malformed operator (negative, NaN, inf, negative persist, zero row sum)
    for bad_val in (-0.1, np.nan, np.inf):
        o_bad = op_ok.copy()
        o_bad[0, 0, 1] = np.float32(bad_val)
        assert not read_m2._regular(o_bad, 0, 1, 2, corners_ok)
        o_p = op_ok.copy()
        o_p[0, 1, 2] = np.float32(bad_val)
        assert not read_m2._regular(o_p, 0, 1, 2, corners_ok)
    o_zero = op_ok.copy()
    o_zero[0, 0, :2] = 0.0
    assert not read_m2._regular(o_zero, 0, 1, 2, corners_ok)

    # Pure dynamic-range isolation: lower = -460.5 >= -640 and upper = +460.5 <= 640, but upper - lower = 921 > 640.
    op_dyn = np.zeros((10, 2, 3), dtype=np.float32)
    op_dyn[:, 0, 0] = 1.0
    op_dyn[:, 1, 2] = 1.0
    corners_dyn = np.ones((10, 4, 2), dtype=np.float64)
    corners_dyn[:, :, 0] = 1e-20
    corners_dyn[:, :, 1] = 1e20
    assert not read_m2._regular(op_dyn, 0, 10, 2, corners_dyn)

    # Mode A (single-bin dynamic range > 640): lower = -621.7, upper = +552.6 -> upper - lower = 1174 > 640.
    count_a = 23
    op_a = np.zeros((count_a, 2, 3), dtype=np.float32)
    corners_a = np.ones((count_a, 4, 2), dtype=np.float64)
    for h in range(15):
        op_a[h, 0, 0], op_a[h, 0, 1] = 1.0, 0.0
        op_a[h, 1, 0], op_a[h, 1, 1], op_a[h, 1, 2] = 1.0 - 1e-20, 0.0, 1e-20
        corners_a[h] = 0.01
    for h in range(15, count_a):
        op_a[h, 0, 0], op_a[h, 1, 2] = 1.0, 1.0
        corners_a[h, :, 0] = 1e-30
        corners_a[h, :, 1] = 1e30
    assert not read_m2._regular(op_a, 0, count_a, 2, corners_a)

    # Mode B (isolated tiny-entry cross-bin trap): 10 bins x 15 sites, Bin 0 persist=1e-20 + 3*gl=0.01,
    # Bins 1..9 identity + ratio=[0.05, 10.0]. _regular must reject Bin 0 and component_scores must match reference.
    n, states, bins, per_bin = 4, 3, 10, 15
    comp = B.component(861, n=n, states=states, bins=bins, per_bin=per_bin)
    markers = bins * per_bin
    gl = np.full((n, markers, 3), 0.01 / 3.0, dtype=np.float64)
    gl[:, :, 0] = 1.0 - 2.0 * (0.01 / 3.0)
    obs = np.ones((n, markers), dtype=bool)
    counts = np.full(n, markers, dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    total = int(offsets[-1])
    op_b = np.zeros((total, 2, 3), dtype=np.float32)
    ratio_b = np.ones((total, 4, 2), dtype=np.float32)
    for c_i in range(n):
        base = int(offsets[c_i])
        for h in range(per_bin):
            op_b[base + h, 0, 0] = 1.0
            op_b[base + h, 1, 0] = np.float32(1.0)
            op_b[base + h, 1, 2] = np.float32(1e-20)
        for h in range(per_bin, markers):
            op_b[base + h, 0, 0] = 1.0
            op_b[base + h, 1, 2] = 1.0
            ratio_b[base + h, :, 0] = np.float32(0.05)
            ratio_b[base + h, :, 1] = np.float32(10.0)
    init_b = np.full((n, 2), 0.5, dtype=np.float64)
    comp_b = replace(
        comp,
        genotype_likelihoods=gl,
        observed=obs,
        child_reads=ChildReads(offsets=offsets, initial=init_b, operator=op_b, ratio=ratio_b),
    )
    st_b = resident.resident(comp_b, B.parameters(), include_pair_masses=False)
    pb, tb = st_b.projection, st_b.terms
    trios = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    axis = np.zeros(bins, dtype=np.int64)
    claim = lambda: None  # noqa: E731
    # Fast path rejects Bin 0 cleanly -> NaN in _share_component, rescued by component_scores fallback!
    fast_b, _ = read_m2._share_component(pb, tb, trios, axis, 1, claim)
    assert np.all(np.isnan(fast_b))
    full_b, _ = read_m2.component_scores(pb, tb, trios, axis, 1, claim)
    ref_b = read_score.component_m2(pb, tb, trios)
    np.testing.assert_allclose(full_b, ref_b, rtol=0, atol=1e-9)


def _failure_chain_marginals(fi: np.ndarray, fe: np.ndarray, fx: np.ndarray) -> np.ndarray:
    """Propagate 2-state marginal P(Z_k = 1) along bins k = 0 .. B - 1 for one candidate row."""
    n_bins = fe.shape[0] + 1
    p1 = np.empty(n_bins, dtype=np.float64)
    p1[0] = float(fi)
    for k in range(n_bins - 1):
        p1[k + 1] = (1.0 - p1[k]) * float(fe[k]) + p1[k] * (1.0 - float(fx[k]))
    return p1


def test_parent_failure_chain_subdivision_invariance_spike_recovery_and_mirror_reversibility():
    """Exact Z = F v B projection is invariant to zero-distance and finite-distance bin subdivision,
    recovers cleanly after a zero-distance BG spike, and is exactly time-reversible under chromosome mirror."""
    rate, length = 0.2, 0.0025
    pf = (rate * length) / (1.0 + rate * length)

    # 1. Zero-distance (Delta M = 0) subdivision invariance: g = 0.01 across B = 1, 100, 1000 bins.
    g_const = 0.01
    q_const = g_const / (1.0 + g_const)
    expected_p1 = pf + (1.0 - pf) * q_const
    for n_bins in (1, 100, 1000):
        raw_bg = np.full((1, n_bins), g_const, dtype=np.float64)
        sel = np.zeros(n_bins - 1, dtype=np.float64)
        fi, fe, fx = projection.parent_failure_chain(raw_bg, sel, rate, length)
        marg = _failure_chain_marginals(fi[0], fe[0], fx[0])
        # Tolerance 1e-10 sits well above 1000-step float64 accumulation drift and far below 63%->1% inflation.
        np.testing.assert_allclose(marg, expected_p1, rtol=1e-9, atol=1e-10)

    # 2. Finite-distance (Delta M = 1 cM = 0.01 M) subdivision invariance: B = 2 vs 1000 at g in {0.01, 0.5}.
    total_m = 0.01
    for g_val in (0.01, 0.5):
        q_val = g_val / (1.0 + g_val)
        exp_val = pf + (1.0 - pf) * q_val
        for n_bins in (2, 1000):
            d_step = total_m / (n_bins - 1)
            tau_step = 0.5 * (-np.expm1(-2.0 * d_step))
            raw_bg = np.full((1, n_bins), g_val, dtype=np.float64)
            sel = np.full(n_bins - 1, tau_step, dtype=np.float64)
            fi, fe, fx = projection.parent_failure_chain(raw_bg, sel, rate, length)
            marg = _failure_chain_marginals(fi[0], fe[0], fx[0])
            np.testing.assert_allclose(marg, exp_val, rtol=1e-9, atol=1e-10)

    # 3. Zero-distance BG spike [0, 0.5, 0] recovers immediately back to exact pf (no permanent detachment trap).
    spike_bg = np.array([[0.0, 0.5, 0.0]], dtype=np.float64)
    fi_s, fe_s, fx_s = projection.parent_failure_chain(spike_bg, np.zeros(2, dtype=np.float64), rate, length)
    marg_s = _failure_chain_marginals(fi_s[0], fe_s[0], fx_s[0])
    np.testing.assert_allclose(marg_s, [pf, pf + (1.0 - pf) * (1.0 / 3.0), pf], rtol=1e-9, atol=1e-10)

    # 4. Continuous limit at rate = 0, q_prev = 0 -> failure_exit = mx * (1 - q_next), finite and in [0, 1].
    bg_lim = np.array([[0.0, 0.0, 0.5, 1.0]], dtype=np.float64)
    sel_lim = np.array([0.0, 0.01, 0.5], dtype=np.float64)
    fi_0, fe_0, fx_0 = projection.parent_failure_chain(bg_lim, sel_lim, 0.0, length)
    mx_01 = -np.expm1(-(1.0 / length) * (-0.5 * np.log1p(-0.02)))
    np.testing.assert_allclose(fi_0[0], 0.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fx_0[0, 0], 0.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fx_0[0, 1], mx_01 * (1.0 - 1.0 / 3.0), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(fx_0[0, 2], 0.5, rtol=1e-9, atol=1e-10)

    # 5. Exact chromosome-mirror reversibility across all 2^B joint paths (< 1e-12).
    bg_fwd = np.array([[0.0, 0.5, 1.0, 0.2, 0.8, 0.0]], dtype=np.float64)
    sel_fwd = np.array([0.0, 0.005, 0.02, 0.0, 0.5], dtype=np.float64)
    fi_f, fe_f, fx_f = projection.parent_failure_chain(bg_fwd, sel_fwd, rate, length)
    fi_r, fe_r, fx_r = projection.parent_failure_chain(bg_fwd[:, ::-1], sel_fwd[::-1], rate, length)

    def _joint_path_probs(fi_1, fe_1, fx_1):
        n_b = len(fe_1) + 1
        probs = np.empty(1 << n_b, dtype=np.float64)
        for mask in range(1 << n_b):
            z_prev = (mask >> 0) & 1
            p = float(fi_1) if z_prev else 1.0 - float(fi_1)
            for k in range(n_b - 1):
                z_next = (mask >> (k + 1)) & 1
                if z_prev == 0:
                    p *= float(fe_1[k]) if z_next else 1.0 - float(fe_1[k])
                else:
                    p *= (1.0 - float(fx_1[k])) if z_next else float(fx_1[k])
                z_prev = z_next
            probs[mask] = p
        return probs

    n_b = bg_fwd.shape[1]
    fwd_joint = _joint_path_probs(fi_f[0], fe_f[0], fx_f[0])
    rev_joint = _joint_path_probs(fi_r[0], fe_r[0], fx_r[0])
    # Bit-reverse path index so mask_rev corresponds to the reversed trajectory (z_{B-1}, ..., z_0).
    rev_idx = np.array([int(f"{m:0{n_b}b}"[::-1], 2) for m in range(1 << n_b)], dtype=np.int64)
    # Exact detailed balance on 6-bin products: max diff is ~1e-16, so 1e-12 is ~4500x above ULP and proves exact reversibility.
    assert np.max(np.abs(fwd_joint - rev_joint[rev_idx])) < 1e-12
    np.testing.assert_allclose(fwd_joint.sum(), 1.0, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(rev_joint.sum(), 1.0, rtol=1e-9, atol=1e-10)
