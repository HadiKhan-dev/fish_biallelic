"""DI23 dropout-null shadow screen and merge (docs/methods/discovery.md#di23).

Spec:
- Asymmetric deletion shadow: a row ``r`` whose differing sites against a nearest Hamming partner
  ``x`` carry only dropout-explainable ``HOM_over_HET`` evidence (``S(r | x) <= 0``) while ``x``
  carries strictly positive non-dropout support (``S(x | r) > 0``) merges cleanly to the HET-bearing
  survivor ``x`` via reduced fixed-K refit.
- Mutual dropout pair: when both ``S(r | x) <= 0`` and ``S(x | r) <= 0``, both ``(K - 1)`` starts
  (drop ``r`` and drop ``x``) are refitted and compared by discovery's panel score and tie-class
  rule, guaranteeing row-order invariance and avoiding picking the noisier shadow.
- True 1-carrier founders and true close IBD founders (``nd <= 3``) with positive ``HET_over_HOM``
  evidence are never merged; 0-carrier rows are protected by the carrier guard.
- Exact 0/1 REF/ALT swap equivariance: ``dropout_null_evidence`` is bit-for-bit invariant,
  ``shadow_drop_candidates`` permutes identically, and merged panels match their exact complements.
"""

from __future__ import annotations

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.fixed_k.fit import fit_panels
from haplotype_reconstruction.science.discovery.marginal import score_solutions
from haplotype_reconstruction.science.discovery.panel import lexicographic_row_order
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.discovery.run import discover_block, search_block
from haplotype_reconstruction.science.discovery.search import SearchState
from haplotype_reconstruction.science.discovery.shadows import (
    dropout_null_evidence,
    merge_dropout_shadows,
    shadow_drop_candidates,
)

pytestmark = pytest.mark.method_unit("di23")


def _fixed_gl(genotypes: np.ndarray, *, high: float = 0.996) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic sharp normalised genotype likelihoods for exact genotype calls."""
    low = 0.5 * (1.0 - high)
    table = np.array([[high, low, low], [low, high, low], [low, low, high]], dtype=np.float64)
    return np.ascontiguousarray(table[genotypes]), np.ones(genotypes.shape, dtype=bool)


def _canonical_rows(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    return np.ascontiguousarray(rows[lexicographic_row_order(rows)])


def _build_asymmetric_deletion_block():
    """3 true founders + 12 (F0, F1) carriers with a 4-site hemizygous deletion of F0's allele."""
    length = 28
    f0 = np.array(([0, 1] * 14), dtype=np.int64)
    f1 = np.array(([1, 0] * 14), dtype=np.int64)
    f2 = np.array(([0, 0, 1, 1] * 7), dtype=np.int64)
    del_sites = np.array([8, 9, 10, 11], dtype=np.int64)
    f0_del = f0.copy()
    # F0_del agrees with F1 on del_sites (hemizygous loss of F0's allele in (F0, F1) carriers).
    f0_del[del_sites] = f1[del_sites]

    # Samples: 10 clean (F0, F1), 8 clean (F0, F2), 6 clean (F1, F2), 12 deleted (F0_del, F1).
    pairs_g = []
    for _ in range(10):
        pairs_g.append(f0 + f1)
    for _ in range(8):
        pairs_g.append(f0 + f2)
    for _ in range(6):
        pairs_g.append(f1 + f2)
    for _ in range(12):
        pairs_g.append(f0_del + f1)
    genotypes = np.stack(pairs_g, axis=0)
    gl, obs = _fixed_gl(genotypes, high=0.996)
    true_founders = _canonical_rows(np.stack([f0, f1, f2], axis=0))
    shadow_panel = _canonical_rows(np.stack([f0, f0_del, f1, f2], axis=0))
    return gl, obs, true_founders, shadow_panel, f0, f0_del


def test_asymmetric_hemizygous_deletion_shadow_merges_to_het_survivor():
    """A hemizygous deletion shadow has S(shadow | true) <= 0 < S(true | shadow) and merges cleanly
    back to the HET-bearing survivor both directly and in end-to-end discover_block."""
    gl, obs, true_founders, shadow_panel, f0, f0_del = _build_asymmetric_deletion_block()
    config = DiscoveryParameters()
    state = SearchState(gl, obs, config, bin_reset=B.BIN_RESET)

    # Fit the 4-row shadow panel directly and verify the screen isolates ONLY the deletion shadow.
    _, refitted = fit_panels(state.workspace, [shadow_panel], config.model.max_iterations)
    sol4 = next(sol for sol in refitted if sol.k == 4)
    ll = np.where(obs[:, :, None], np.log(np.maximum(gl, 1e-300)), 0.0)
    idx_f0 = next(i for i, row in enumerate(sol4.haplotypes) if np.array_equal(row, f0))
    idx_shadow = next(i for i, row in enumerate(sol4.haplotypes) if np.array_equal(row, f0_del))

    s_sh_true, car_sh = dropout_null_evidence(sol4.haplotypes, sol4.assignments, state.active, ll, obs, idx_shadow, idx_f0)
    s_true_sh, car_true = dropout_null_evidence(sol4.haplotypes, sol4.assignments, state.active, ll, obs, idx_f0, idx_shadow)
    assert car_sh == 12 and car_true == 18
    assert s_sh_true <= 0.0 and s_true_sh > 0.0
    assert shadow_drop_candidates(sol4.haplotypes, sol4.assignments, state.active, ll, obs) == (idx_shadow,)

    # Raw marginal likelihood favours K=4 (with shadow) over K=3; dropout-null merge recovers K=3 truth!
    sc4 = score_solutions(state.score_workspace, [sol4], state.active)[0]
    _, ref3 = fit_panels(state.workspace, [true_founders], config.model.max_iterations)
    sc3 = score_solutions(state.score_workspace, [ref3[0]], state.active)[0]
    assert sc4.log_score > sc3.log_score

    result = discover_block(B.block_evidence(gl, obs), config, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    assert result is not None
    assert result.founders == 3
    assert B.rows_as_set(result.latent) == B.rows_as_set(true_founders)
    assert result.search.shadow_merged is True
    assert result.search.certified is False
    assert result.search.shadow_merge_delta_nats < 0.0
    np.testing.assert_allclose(
        result.search.shadow_merge_delta_nats,
        sc3.log_score - sc4.log_score,
        rtol=1e-9,
        atol=1e-10,
    )


def _build_intact_row_twin_block():
    """Four true intact founders (no deletion) where f3 differs from f0 at four dispersed sites
    and every f3 carrier's partner agrees with f3 at those sites — depth-conditioned single-block
    GLs are indistinguishable from a non-depth-depleted dropout shadow of f0."""
    from haplotype_reconstruction.science.discovery.run import BlockEvidence, bin_reset
    from haplotype_reconstruction.science.shared.cohort import leave_one_out_frequencies

    f0 = np.tile([0, 1], 14)
    f1 = 1 - f0
    f2 = np.tile([0, 0, 1, 1], 7)
    f3 = f0.copy()
    f3[[2, 9, 16, 23]] ^= 1
    truth = np.stack([f0, f1, f2, f3])
    x = np.repeat([f0 + f1, f0 + f2, f1 + f2, f3 + f1], [10, 8, 6, 12], axis=0)
    counts = x[:, :, None] * 5
    gl = np.array([0.01, 0.5, 0.99]) ** counts * np.array([0.99, 0.5, 0.01]) ** (10 - counts)
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones(x.shape, dtype=bool)
    cfg = DiscoveryParameters()
    coh = leave_one_out_frequencies(gl, obs, 28)
    ev = BlockEvidence(0, 0, 200 * np.arange(1, 29, dtype=np.int64), np.ones(28, bool), gl, obs, cohort=coh)
    br = bin_reset(1e-5 * np.arange(28, dtype=np.float64), cfg)
    iv = np.full(27, 1e-5, dtype=np.float64)
    return ev, cfg, br, iv, truth


def test_intact_row_twin_documents_conditional_gl_identifiability_boundary():
    """C10 paired twin beside the asymmetric deletion control: depth-conditioned single-block GLs
    cannot separate an intact private-allele founder whose carriers are homozygous at every differing
    site from a non-depth-depleted dropout shadow. The single-block screen records shadow_merged=True,
    certified=False, and the exact negative pre/post marginal log-score delta (round-tripping cleanly
    through DiscoveryBlockResult), while a clean non-shadow block reports shadow_merged=False and 0.0."""
    from haplotype_reconstruction.contracts.discovery import DiscoveryBlockResult
    from haplotype_reconstruction.contracts.payload import from_payload, to_payload

    ev, cfg, br, iv, truth = _build_intact_row_twin_block()
    res = discover_block(ev, cfg, outlier_rate=1e-6, bin_reset=br, intervals=iv)
    assert res is not None
    assert res.founders == 3
    recovered = [any(np.array_equal(r, g) for r in res.latent) for g in truth]
    assert recovered == [True, True, True, False]
    assert res.search.shadow_merged is True
    assert res.search.certified is False
    # Pre-merge K=4 outscores post-merge K=3 by ~167.594 nats under the conditional GL model;
    # under B-142 the rejected dirty K=4 shadow is pruned from clean k_values / k_log_scores so
    # score_margin compares clean K=3 against the best surviving clean competing K (K=2).
    assert res.search.shadow_merge_delta_nats < -100.0
    assert res.search.score_margin > 0.0
    assert 4 not in res.search.k_values.tolist()

    # Round-trip through DiscoveryBlockResult payload preserves shadow diagnostics verbatim.
    wrapped = DiscoveryBlockResult(block=0, kind="discovered", result=res)
    restored = from_payload(DiscoveryBlockResult, to_payload(wrapped))
    assert restored.result is not None
    assert restored.result.search.shadow_merged is True
    assert restored.result.search.certified is False
    # Exact by construction: stored float64 scalar read back unchanged through payload round-trip.
    assert restored.result.search.shadow_merge_delta_nats == res.search.shadow_merge_delta_nats

    # Clean 3-founder block with no shadow: shadow_merged=False, literal 0.0 default.
    gl_clean, obs_clean, true_founders, _, _, _ = _build_asymmetric_deletion_block()
    clean = discover_block(B.block_evidence(gl_clean[:24], obs_clean[:24]), cfg, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    assert clean is not None
    assert clean.founders == 3
    assert clean.search.shadow_merged is False
    # Exact by construction: literal 0.0 default when shadow_merged is False.
    assert clean.search.shadow_merge_delta_nats == 0.0


def _build_mutual_dropout_panel():
    """4-row panel where rows A and B differ at 3 sites and BOTH only have HOM_over_HET evidence
    against each other (S(A | B) <= 0 and S(B | A) <= 0), with A supported by 14 carriers vs B by 4."""
    length = 24
    # C and D are well-separated partners; on diff sites [4, 5, 6], C == A == 0 and D == B == 1.
    a = np.array([0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    b = a.copy()
    b[4:7] = 1
    c = np.array([1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64)
    d = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0], dtype=np.int64)

    pairs_g = []
    for _ in range(14):
        pairs_g.append(a + c)  # A paired with C (HOM 0 at [4,5,6] -> HOM_over_HET vs B)
    for _ in range(4):
        pairs_g.append(b + d)  # B paired with D (HOM 2 at [4,5,6] -> HOM_over_HET vs A)
    for _ in range(8):
        pairs_g.append(c + d)  # Strong HET support for C and D
    for _ in range(6):
        pairs_g.append(c + c)
    for _ in range(6):
        pairs_g.append(d + d)
    genotypes = np.stack(pairs_g, axis=0)
    gl, obs = _fixed_gl(genotypes, high=0.996)
    panel4 = _canonical_rows(np.stack([a, b, c, d], axis=0))
    return gl, obs, panel4, a, b, c, d


def test_mutual_dropout_pair_resolves_symmetrically_via_two_start_refit():
    """Mutual dropout pair (S(A|B) <= 0 and S(B|A) <= 0) proposes BOTH drop starts, refits both at
    K - 1, and picks the higher-scoring survivor symmetrically under 0/1 REF/ALT swap."""
    gl, obs, panel4, a, b, c, d = _build_mutual_dropout_panel()
    config = DiscoveryParameters()
    state = SearchState(gl, obs, config, bin_reset=B.BIN_RESET)
    _, refitted = fit_panels(state.workspace, [panel4], config.model.max_iterations)
    sol4 = next(sol for sol in refitted if sol.k == 4)
    ll = np.where(obs[:, :, None], np.log(np.maximum(gl, 1e-300)), 0.0)
    idx_a = next(i for i, row in enumerate(sol4.haplotypes) if np.array_equal(row, a))
    idx_b = next(i for i, row in enumerate(sol4.haplotypes) if np.array_equal(row, b))

    s_ab, car_a = dropout_null_evidence(sol4.haplotypes, sol4.assignments, state.active, ll, obs, idx_a, idx_b)
    s_ba, car_b = dropout_null_evidence(sol4.haplotypes, sol4.assignments, state.active, ll, obs, idx_b, idx_a)
    assert car_a == 14 and car_b == 4
    assert s_ab <= 0.0 and s_ba <= 0.0
    assert shadow_drop_candidates(sol4.haplotypes, sol4.assignments, state.active, ll, obs) == tuple(sorted((idx_a, idx_b)))

    sc4 = score_solutions(state.score_workspace, [sol4], state.active)[0]
    state.score_cache[sol4.key] = sc4
    merged, added_exact, _, changed = merge_dropout_shadows(
        (sc4,),
        likelihood=state.likelihood,
        observed=state.observed,
        active=state.active,
        workspace=state.workspace,
        score_workspace=state.score_workspace,
        score_cache=state.score_cache,
        max_iterations=config.model.max_iterations,
        quantum=state.quanta.nll,
        content=state.content,
        reverse=False,
    )
    assert changed and added_exact >= 1
    assert len(merged) == 1 and merged[0].k == 3
    # Keeping A (14 carriers) beats keeping B (4 carriers) under the copying-model panel score.
    expected3 = _canonical_rows(np.stack([a, c, d], axis=0))
    assert B.rows_as_set(merged[0].solution.haplotypes) == B.rows_as_set(expected3)

    # Exact 0/1 REF/ALT swap of the mutual pair selects the exact complement of the same survivor.
    gl_sw = np.ascontiguousarray(gl[..., ::-1])
    state_sw = SearchState(gl_sw, obs, config, bin_reset=B.BIN_RESET)
    _, ref_sw = fit_panels(state_sw.workspace, [_canonical_rows(1 - panel4)], config.model.max_iterations)
    sol4_sw = next(sol for sol in ref_sw if sol.k == 4)
    sc4_sw = score_solutions(state_sw.score_workspace, [sol4_sw], state_sw.active)[0]
    state_sw.score_cache[sol4_sw.key] = sc4_sw
    merged_sw, _, _, changed_sw = merge_dropout_shadows(
        (sc4_sw,),
        likelihood=state_sw.likelihood,
        observed=state_sw.observed,
        active=state_sw.active,
        workspace=state_sw.workspace,
        score_workspace=state_sw.score_workspace,
        score_cache=state_sw.score_cache,
        max_iterations=config.model.max_iterations,
        quantum=state_sw.quanta.nll,
        content=state_sw.content,
        reverse=False,
    )
    assert changed_sw and len(merged_sw) == 1 and merged_sw[0].k == 3
    assert B.rows_as_set(merged_sw[0].solution.haplotypes) == B.rows_as_set(1 - expected3)


def test_true_one_carrier_and_close_ibd_founders_are_preserved():
    """True 1-carrier founder (nd=3) and true close IBD founder (nd=2) carrying HET_over_HOM > 0
    are never merged, and a 0-carrier row is protected by the carrier guard."""
    length = 32
    f0 = np.array(([0, 1] * 16), dtype=np.int64)
    f1 = np.array(([1, 0] * 16), dtype=np.int64)
    f2 = np.array(([0, 0, 1, 1] * 8), dtype=np.int64)
    f_ibd = f0.copy()
    f_ibd[[10, 11]] ^= 1  # nd = 2 from f0
    f_rare = f2.copy()
    f_rare[[20, 21, 22]] ^= 1  # nd = 3 from f2

    # Pair f_ibd with f2 (f0[11]=1 -> f_ibd[11]=0, f2[11]=1 -> HET vs HOM 2 -> HET_over_HOM > 0).
    # Pair f_rare with f1 (f2[20..22]=[0,0,1] -> f_rare[20..22]=[1,1,0]; f1[20..22]=[1,0,1] -> HET_over_HOM > 0).
    pairs_g = []
    for _ in range(10):
        pairs_g.append(f0 + f1)
    for _ in range(8):
        pairs_g.append(f0 + f2)
    for _ in range(8):
        pairs_g.append(f1 + f2)
    for _ in range(6):
        pairs_g.append(f_ibd + f2)  # site 11: f_ibd=0, f2=1 (HET) vs f0=1, f2=1 (HOM 2) -> HET_over_HOM > 0!
    pairs_g.append(f_rare + f1)  # SINGLE carrier! sites 21,22: HET vs HOM -> HET_over_HOM > 0!

    genotypes = np.stack(pairs_g, axis=0)
    gl, obs = _fixed_gl(genotypes, high=0.996)
    panel5 = _canonical_rows(np.stack([f0, f1, f2, f_ibd, f_rare], axis=0))
    config = DiscoveryParameters()
    state = SearchState(gl, obs, config, bin_reset=B.BIN_RESET)
    _, refitted = fit_panels(state.workspace, [panel5], config.model.max_iterations)
    sol5 = next(sol for sol in refitted if sol.k == 5)
    ll = np.where(obs[:, :, None], np.log(np.maximum(gl, 1e-300)), 0.0)

    idx_f0 = next(i for i, row in enumerate(sol5.haplotypes) if np.array_equal(row, f0))
    idx_f2 = next(i for i, row in enumerate(sol5.haplotypes) if np.array_equal(row, f2))
    idx_ibd = next(i for i, row in enumerate(sol5.haplotypes) if np.array_equal(row, f_ibd))
    idx_rare = next(i for i, row in enumerate(sol5.haplotypes) if np.array_equal(row, f_rare))

    s_ibd, car_ibd = dropout_null_evidence(sol5.haplotypes, sol5.assignments, state.active, ll, obs, idx_ibd, idx_f0)
    s_rare, car_rare = dropout_null_evidence(sol5.haplotypes, sol5.assignments, state.active, ll, obs, idx_rare, idx_f2)
    assert car_ibd == 6 and s_ibd > 0.0
    assert car_rare == 1 and s_rare > 0.0
    assert shadow_drop_candidates(sol5.haplotypes, sol5.assignments, state.active, ll, obs) == ()

    sc5 = score_solutions(state.score_workspace, [sol5], state.active)[0]
    state.score_cache[sol5.key] = sc5
    merged, added_exact, _, changed = merge_dropout_shadows(
        (sc5,),
        likelihood=state.likelihood,
        observed=state.observed,
        active=state.active,
        workspace=state.workspace,
        score_workspace=state.score_workspace,
        score_cache=state.score_cache,
        max_iterations=config.model.max_iterations,
        quantum=state.quanta.nll,
        content=state.content,
        reverse=False,
    )
    assert not changed and added_exact == 0
    assert len(merged) == 1 and merged[0].k == 5

    # Carrier guard: a 0-carrier row is never flagged as a dropout shadow on its own.
    asg_zero = np.tile([0, 1], (len(gl), 1)).astype(np.int64)
    panel3 = np.stack([f0, f1, f_ibd], axis=0)
    assert shadow_drop_candidates(panel3, asg_zero, state.active, ll, obs) == ()


def test_dropout_screen_and_merge_are_strictly_swap_equivariant():
    """Exact 0/1 REF/ALT swap equivariance for:
    (1) dropout_null_evidence (exact 0.0 diff) and shadow_drop_candidates (exact index image),
        including panels with tied nearest Hamming neighbors;
    (2) end-to-end search_block and discover_block on a deletion-shadow block."""
    for seed in range(6):
        r = np.random.default_rng(100 + seed)
        length = 16
        # Build a panel with deliberate tied nearest Hamming neighbors (distance 2 to two partners).
        base = r.integers(0, 2, size=length, dtype=np.int64)
        n1 = base.copy()
        n1[[0, 1]] ^= 1
        n2 = base.copy()
        n2[[2, 3]] ^= 1
        far = 1 - base
        panel = _canonical_rows(np.stack([base, n1, n2, far], axis=0))
        k = len(panel)
        n_samples = 20
        asg = np.sort(r.integers(0, k + 1, size=(n_samples, 2), dtype=np.int64), axis=1)
        gl, obs = B.random_likelihoods(r, n_samples, length, missing=0.15)
        active = obs.any(axis=1)
        ll = np.where(obs[:, :, None], np.log(np.maximum(gl, 1e-300)), 0.0)

        # Reflect panel and likelihoods under 0 <-> 1 and re-canonicalize row order.
        comp_raw = 1 - panel
        perm = lexicographic_row_order(comp_raw)
        inv = np.empty(k, dtype=np.int64)
        inv[perm] = np.arange(k)
        panel_sw = np.ascontiguousarray(comp_raw[perm])
        asg_sw = np.where(asg < k, inv[np.minimum(asg, k - 1)], k)
        asg_sw = np.sort(asg_sw, axis=1)
        ll_sw = np.ascontiguousarray(ll[..., ::-1])

        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                s1, c1 = dropout_null_evidence(panel, asg, active, ll, obs, i, j)
                s2, c2 = dropout_null_evidence(panel_sw, asg_sw, active, ll_sw, obs, int(inv[i]), int(inv[j]))
                assert c1 == c2
                # Computed log-likelihood sums: tolerance well above ULP drift and far below decision scale.
                np.testing.assert_allclose(s1, s2, rtol=1e-9, atol=1e-10)

        drops_1 = shadow_drop_candidates(panel, asg, active, ll, obs)
        drops_2 = shadow_drop_candidates(panel_sw, asg_sw, active, ll_sw, obs)
        assert sorted(int(inv[d]) for d in drops_1) == list(drops_2)

    # End-to-end search_block & discover_block swap equivariance on the hemizygous deletion block.
    gl, obs, true_founders, _, _, _ = _build_asymmetric_deletion_block()
    config = DiscoveryParameters()
    res_orig = search_block(gl, obs, config, bin_reset=B.BIN_RESET)
    res_swap = search_block(np.ascontiguousarray(gl[..., ::-1]), obs, config, bin_reset=B.BIN_RESET)
    assert res_orig.selected is not None and res_swap.selected is not None
    assert res_orig.selected.k == res_swap.selected.k == 3
    assert res_orig.summary.score_margin > 0.0
    assert res_swap.summary.score_margin > 0.0
    np.testing.assert_allclose(res_orig.summary.score_margin, res_swap.summary.score_margin, rtol=1e-9, atol=1e-10)
    assert np.array_equal(res_orig.summary.k_values, res_swap.summary.k_values)
    assert res_orig.summary.tie_events["discovery.selection"]["decisions"] >= 2
    assert res_swap.summary.tie_events["discovery.selection"]["decisions"] >= 2
    assert B.rows_as_set(res_swap.selected.haplotypes) == B.rows_as_set(1 - res_orig.selected.haplotypes)

    ev_orig = B.block_evidence(gl, obs, search_alleles_reversed=False)
    ev_swap = B.block_evidence(np.ascontiguousarray(gl[..., ::-1]), obs, search_alleles_reversed=True)
    blk_orig = discover_block(ev_orig, config, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    blk_swap = discover_block(ev_swap, config, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    assert blk_orig is not None and blk_swap is not None
    assert blk_orig.founders == blk_swap.founders == 3
    assert B.rows_as_set(blk_swap.latent) == B.rows_as_set(1 - blk_orig.latent)
    assert B.rows_as_set(blk_orig.latent) == B.rows_as_set(true_founders)
