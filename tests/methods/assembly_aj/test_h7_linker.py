"""H7 linker tests: exact O(K^2) diploid Li-Stephens (T ⊗ T) scans and endpoint-anchored Morgan-stratified proxies."""

from __future__ import annotations

import math

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs, JoinSettings, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel, materialise
from haplotype_reconstruction.science.assembly import kernel_inventory
from haplotype_reconstruction.science.assembly.alternatives import common_masks
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.hierarchy.batches import informative_masks, informative_sites
from haplotype_reconstruction.science.assembly.hierarchy.level import plan_level
from haplotype_reconstruction.science.assembly.linker import em as linker_em
from haplotype_reconstruction.science.assembly.linker import proxies as linker_proxies
from haplotype_reconstruction.science.assembly.linker.em import fit_transitions
from haplotype_reconstruction.science.assembly.linker.emissions import log_emissions, pair_codes
from haplotype_reconstruction.science.assembly.linker.proxies import proxy_from_usable, proxy_indices
from haplotype_reconstruction.science.assembly.linker.scan import BlockScans, _log_scan
from haplotype_reconstruction.science.assembly.parameters import JoinParameters, LinkerParameters
from haplotype_reconstruction.science.shared.copying import COPYING_RATE
from haplotype_reconstruction.science.shared.emissions import GENOTYPE_CODES
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component


def _logsumexp_rows(values: np.ndarray) -> np.ndarray:
    peak = np.max(values, axis=1)
    return peak + np.log(np.sum(np.exp(values - peak[:, None]), axis=1))


@pytest.mark.method_unit("aj06")
@pytest.mark.parametrize("founders", [1, 2, 6, 8, 12, 30])
def test_h7_exact_diploid_transition_matches_kronecker_linear_and_log(founders):
    """Exact O(K^2) (T ⊗ T) v in both scaled and log kernels matches brute-force O(K^4) Kronecker."""
    rng = np.random.default_rng(44007 + founders)
    raw = rng.exponential(1.0, size=(founders, founders))
    dist = 0.5 * (raw + raw.T)
    dist /= dist.sum()
    priors = np.log(dist).reshape(1, founders * founders)
    emissions = np.zeros((1, 2, 3), dtype=np.float32)
    codes = np.zeros((2, founders * founders), dtype=np.uint8)
    positions = np.array([1000, 2000], dtype=np.int64)

    for d in (0.0, 1e-15, 1e-4, 1e-2, 0.25, 1.0, 5.0):
        rho = 0.0 if (d == 0.0 or founders == 1) else -math.expm1(-COPYING_RATE * d)
        stay = 1.0 - rho
        haploid = stay * np.eye(founders) + (rho / founders) * np.ones((founders, founders))
        # Explicit O(K^4) Kronecker product (T ⊗ T) vec(M) for every K including K = 30.
        kronecker = np.kron(haploid, haploid)
        expected = (kronecker @ dist.ravel()).reshape(founders, founders)

        morgans = np.array([d], dtype=np.float64)
        bs = BlockScans(emissions, codes, positions, founders, 5e-8, morgans, 0.0, 20_000.0)
        scaled_fwd = np.exp(bs.scan(priors, backward=False)).reshape(founders, founders)
        scaled_bwd = np.exp(bs.scan(priors, backward=True)).reshape(founders, founders)
        log_fwd = np.exp(
            _log_scan(
                bs.log_emissions,
                bs.lc0,
                bs.lc1,
                bs.lc2,
                bs.quality,
                priors,
                founders,
                False,
                bs.emission_indices,
                0.0,
            )
        ).reshape(founders, founders)
        log_bwd = np.exp(
            _log_scan(
                bs.log_emissions,
                bs.lc0,
                bs.lc1,
                bs.lc2,
                bs.quality,
                priors,
                founders,
                True,
                bs.emission_indices,
                0.0,
            )
        ).reshape(founders, founders)

        # O(K^2) contraction vs explicit O(K^4) Kronecker agrees far above ULP/FMA rounding and well below any probability scale.
        assert_allclose(scaled_fwd, expected, rtol=1e-9, atol=1e-10)
        assert_allclose(scaled_bwd, expected, rtol=1e-9, atol=1e-10)
        assert_allclose(log_fwd, expected, rtol=1e-9, atol=1e-10)
        assert_allclose(log_bwd, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("aj06")
def test_h7_scaled_vs_log_adjoint_swap_and_permutation_invariances():
    """Full scan verifies scaled==log, forward-backward adjoint, exact 0/1 swap, and row permutation equivariance."""
    rng = np.random.default_rng(44008)
    samples, sites, founders = 40, 40, 8  # > 32 lane width exercises multi-lane-block + partial tail lane
    gl = rng.uniform(0.05, 1.0, size=(samples, sites, 3)).astype(np.float32)
    alleles = rng.integers(0, 2, size=(founders, sites), dtype=np.int8)
    source_rows = np.repeat(np.arange(founders, dtype=np.int32)[:, None], sites, axis=1)
    positions = np.cumsum(rng.integers(500, 50_000, size=sites, dtype=np.int64))
    morgans = np.diff(positions).astype(np.float64) * 5e-8
    morgans[5:10] = 0.0  # ΔM = 0 coldspot edges
    morgans[12] = 1e-15  # tiny positive distance
    morgans[20] = 0.8    # large recombination gap
    morgans[30] = 5.0    # near-complete reset
    error_fraction = 0.01

    codes = pair_codes(alleles, source_rows)
    em = log_emissions(gl, GENOTYPE_CODES)
    bs = BlockScans(em, codes, positions, founders, 5e-8, morgans, error_fraction, 20_000.0)

    fwd_scaled = bs.scan(backward=False)
    bwd_scaled = bs.scan(backward=True)
    zero_priors = np.zeros((samples, founders * founders), dtype=np.float64)
    fwd_log = _log_scan(
        bs.log_emissions,
        bs.lc0,
        bs.lc1,
        bs.lc2,
        bs.quality,
        zero_priors,
        founders,
        False,
        bs.emission_indices,
        error_fraction,
    )
    bwd_log = _log_scan(
        bs.log_emissions,
        bs.lc0,
        bs.lc1,
        bs.lc2,
        bs.quality,
        zero_priors,
        founders,
        True,
        bs.emission_indices,
        error_fraction,
    )
    # 40-site float64 scaled vs log-domain scans agree above ULP/FMA drift and far below any log-likelihood scale.
    assert_allclose(fwd_scaled, fwd_log, rtol=1e-9, atol=1e-10)
    assert_allclose(bwd_scaled, bwd_log, rtol=1e-9, atol=1e-10)

    # Non-uniform symmetric priors pi (left) and beta (right) test the general inner-product adjoint identity.
    raw_pi = rng.uniform(-4.0, 0.0, size=(samples, founders, founders))
    pi = (0.5 * (raw_pi + np.swapaxes(raw_pi, 1, 2))).reshape(samples, founders * founders)
    raw_beta = rng.uniform(-4.0, 0.0, size=(samples, founders, founders))
    beta = (0.5 * (raw_beta + np.swapaxes(raw_beta, 1, 2))).reshape(samples, founders * founders)
    fwd_pi = bs.scan(pi, backward=False)
    bwd_beta = bs.scan(beta, backward=True)
    fwd_pi_log = _log_scan(
        bs.log_emissions, bs.lc0, bs.lc1, bs.lc2, bs.quality, pi, founders, False, bs.emission_indices, error_fraction
    )
    assert_allclose(fwd_pi, fwd_pi_log, rtol=1e-9, atol=1e-10)
    # Adjoint identity: <beta, F pi> == <pi, B beta> and total block log-likelihood matches forward vs backward.
    assert_allclose(_logsumexp_rows(fwd_scaled), _logsumexp_rows(bwd_scaled), rtol=1e-9, atol=1e-10)
    assert_allclose(_logsumexp_rows(beta + fwd_pi), _logsumexp_rows(pi + bwd_beta), rtol=1e-9, atol=1e-10)

    # Sparse (-inf) priors force the log-domain fallback path and still satisfy the adjoint identity.
    sparse_pi = pi.copy()
    sparse_pi[:, 1 : founders - 1] = -np.inf
    for f in range(1, founders - 1):
        sparse_pi[:, f * founders] = -np.inf
    fwd_sparse = bs.scan(sparse_pi, backward=False)
    assert_allclose(_logsumexp_rows(beta + fwd_sparse), _logsumexp_rows(sparse_pi + bwd_beta), rtol=1e-9, atol=1e-10)

    # 0/1 REF/ALT swap invariance (genotype likelihood channels and codes swap symmetrically; tolerant to ULP/FMA drift).
    gl_swap = np.ascontiguousarray(gl[:, :, ::-1])
    alleles_swap = (1 - alleles).astype(np.int8)
    bs_swap = BlockScans(
        log_emissions(gl_swap, GENOTYPE_CODES),
        pair_codes(alleles_swap, source_rows),
        positions,
        founders,
        5e-8,
        morgans,
        error_fraction,
        20_000.0,
    )
    assert_allclose(bs_swap.scan(backward=False), fwd_scaled, rtol=1e-9, atol=1e-10)
    assert_allclose(bs_swap.scan(backward=True), bwd_scaled, rtol=1e-9, atol=1e-10)

    # Founder row-order permutation equivariance.
    perm = rng.permutation(founders)
    alleles_perm = np.ascontiguousarray(alleles[perm])
    bs_perm = BlockScans(
        em, pair_codes(alleles_perm, source_rows), positions, founders, 5e-8, morgans, error_fraction, 20_000.0
    )
    fwd_perm = bs_perm.scan(backward=False).reshape(samples, founders, founders)
    bwd_perm = bs_perm.scan(backward=True).reshape(samples, founders, founders)
    fwd_ref = fwd_scaled.reshape(samples, founders, founders)[:, perm, :][:, :, perm]
    bwd_ref = bwd_scaled.reshape(samples, founders, founders)[:, perm, :][:, :, perm]
    # Permuting founder rows only reorders non-negative additions in row_n/tot_n.
    assert_allclose(fwd_perm, fwd_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(bwd_perm, bwd_ref, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("aj06")
def test_h7_scan_single_site_single_founder_and_readonly_inputs():
    """Edge cases: L = 1 site, K = 1 founder, and read-only input views."""
    rng = np.random.default_rng(44009)
    gl = rng.uniform(0.1, 1.0, size=(5, 1, 3)).astype(np.float32)
    em = log_emissions(gl, GENOTYPE_CODES)
    codes = np.zeros((1, 1), dtype=np.uint8)
    pos = np.array([500], dtype=np.int64)
    pos.setflags(write=False)
    morgans = np.empty(0, dtype=np.float64)
    morgans.setflags(write=False)
    priors = np.zeros((5, 1), dtype=np.float64)
    priors.setflags(write=False)
    bs = BlockScans(em, codes, pos, 1, 5e-8, morgans, 0.01, 20_000.0)
    fwd = bs.scan(priors, backward=False)
    bwd = bs.scan(priors, backward=True)
    # Single-site log likelihood is log((1 - p) * exp(em) + p * 1) in both directions (above ULP rounding).
    expected = np.log(0.99 * np.exp(em[:, 0, 0].astype(np.float64)) + 0.01)[:, None]
    assert_allclose(fwd, expected, rtol=1e-9, atol=1e-10)
    assert_allclose(bwd, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("aj05")
def test_h7_proxy_sparse_small_and_clamped_blocks():
    """Sparse and L1 blocks (<= max_sites) keep 100% of sites; small max_sites clamps endpoint anchors symmetrically."""
    rng = np.random.default_rng(44010)
    gm = ChromosomeGeneticMap("test", default_rate_cm_per_mb=5.0)

    # L1 block with <= max_sites total sites keeps all sites unchanged.
    inf_small = np.zeros((4, 350), dtype=np.int8)
    kept_small = np.ones(350, dtype=np.bool_)
    pos_small = np.arange(350, dtype=np.int64) * 100 + 10
    assert_array_equal(proxy_indices(inf_small, kept_small, 2000, pos_small, gm), np.arange(350))

    # Larger block with <= max_sites usable sites keeps 100% of usable sites.
    usable = np.zeros(5000, dtype=np.bool_)
    pick = np.sort(rng.choice(5000, size=1500, replace=False))
    usable[pick] = True
    pos_large = np.arange(5000, dtype=np.int64) * 100 + 10
    assert_array_equal(proxy_from_usable(usable, 2000, pos_large, gm), pick)

    # Unresolved block with zero usable sites keeps every site as a pass-through.
    assert_array_equal(proxy_from_usable(np.zeros(2500, dtype=np.bool_), 2000, pos_large[:2500], gm), np.arange(2500))

    # When 2 * endpoint_anchors >= max_sites, anchors clamp symmetrically to max_sites // 2 each side.
    all_usable = np.ones(1000, dtype=np.bool_)
    px_clamped = proxy_from_usable(all_usable, 100, pos_large[:1000], gm, endpoint_anchors=200)
    assert_array_equal(px_clamped, np.concatenate([np.arange(50), np.arange(950, 1000)]))


@pytest.mark.method_unit("aj05")
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("length,max_sites", [(8000, 2000), (8001, 2000), (4500, 600), (4500, 402)])
def test_h7_proxy_exact_chromosome_mirror_symmetry(seed, length, max_sites):
    """Exact mirror symmetry under positions -> max - positions[::-1] across asymmetric positions, masks, and coldspots."""
    rng = np.random.default_rng(44100 + seed * 100 + length + max_sites)
    positions = np.cumsum(rng.integers(50, 800, size=length, dtype=np.int64))
    usable = rng.random(length) > 0.15
    usable[:30] = True
    usable[-30:] = True

    # Asymmetric piecewise-linear genetic map with an off-centre coldspot plateau and uneven arm rates.
    k1, k2, k3 = length // 5, length // 2 - 400, length // 2 + 900
    knots_bp = np.array([float(positions[0]), float(positions[k1]), float(positions[k2]), float(positions[k3]), float(positions[-1])])
    knots_cm = np.array([0.0, 14.0, 26.0, 26.0, 61.0])
    gm_fwd = ChromosomeGeneticMap("chr_fwd", knots_bp, knots_cm, default_rate_cm_per_mb=5.0)

    pos_rev = int(positions[-1]) - positions[::-1] + int(positions[0])
    usable_rev = usable[::-1].copy()
    knots_bp_rev = float(positions[-1]) - knots_bp[::-1] + float(positions[0])
    knots_cm_rev = float(knots_cm[-1]) - knots_cm[::-1]
    gm_rev = ChromosomeGeneticMap("chr_rev", knots_bp_rev, knots_cm_rev, default_rate_cm_per_mb=5.0)

    px_fwd = proxy_from_usable(usable, max_sites, positions, gm_fwd)
    px_rev = proxy_from_usable(usable_rev, max_sites, pos_rev, gm_rev)

    assert len(px_fwd) <= max_sites
    assert np.all(np.diff(px_fwd) > 0)
    assert np.all(usable[px_fwd])
    assert_array_equal(px_fwd, (length - 1) - px_rev[::-1])

    # Genetic-map-free fallback is also exact mirror-symmetric for even max_sites.
    px_none_fwd = proxy_from_usable(usable, max_sites, positions, None)
    px_none_rev = proxy_from_usable(usable_rev, max_sites, pos_rev, None)
    assert len(px_none_fwd) == max_sites
    assert_array_equal(px_none_fwd, (length - 1) - px_none_rev[::-1])


@pytest.mark.method_unit("aj05")
def test_h7_proxy_coldspot_protection_20mb():
    """20 Mb ΔM = 0 coldspot keeps exact 200 left/right anchors and caps interior coldspot proxies <= 64."""
    length = 100_000
    positions = np.arange(length, dtype=np.int64) * 400 + 1000  # 40 Mb total
    gm = ChromosomeGeneticMap(
        contig="cold_20mb",
        positions_bp=np.array([float(positions[0]), float(positions[25_000]), float(positions[75_000]), float(positions[-1])]),
        map_cm=np.array([0.0, 50.0, 50.0, 100.0]),
        default_rate_cm_per_mb=5.0,
    )
    inf = np.zeros((6, length), dtype=np.int8)
    kept = np.ones(length, dtype=np.bool_)
    px = proxy_indices(inf, kept, 2000, positions, gm, endpoint_anchors=200, coldspot_cap=64)

    assert len(px) <= 2000
    assert np.all(np.diff(px) > 0)
    assert_array_equal(px[:200], np.arange(200))
    assert_array_equal(px[-200:], np.arange(length - 200, length))
    coldspot_count = int(np.sum((px >= 25_000) & (px < 75_000)))
    assert coldspot_count <= 64
    assert int(np.sum((px < 25_000) | (px >= 75_000))) >= 1900

    # Standalone ΔM = 0 component (all sites on one coldspot, no arms crowded out) keeps full symmetric budget
    # smoothly without a 2000 -> 464 collapse (D05-08).
    gm_flat = ChromosomeGeneticMap(
        contig="all_cold",
        positions_bp=np.array([float(positions[0]), float(positions[9_999])]),
        map_cm=np.array([0.0, 0.0]),
        default_rate_cm_per_mb=0.0,
    )
    px_flat = proxy_from_usable(np.ones(10_000, dtype=np.bool_), 2000, positions[:10_000], gm_flat)
    assert len(px_flat) == 2000
    assert_array_equal(px_flat[:200], np.arange(200))
    assert_array_equal(px_flat[-200:], np.arange(9_800, 10_000))
    assert_array_equal(px_flat, 9_999 - px_flat[::-1])


@pytest.mark.method_unit("aj05")
def test_h7_proxy_genetic_map_none_fallback_and_batches_integration():
    """genetic_map=None falls back cleanly to endpoint-anchored symmetric stride; batches wires map when supplied."""
    length = 5000
    positions = np.arange(length, dtype=np.int64) * 500 + 100
    usable = np.ones(length, dtype=np.bool_)
    px_no_map = proxy_from_usable(usable, 2000, positions, None)
    px_no_pos = proxy_from_usable(usable, 2000, None, None)
    assert_array_equal(px_no_map, px_no_pos)
    assert len(px_no_map) == 2000
    assert_array_equal(px_no_map[:200], np.arange(200))
    assert_array_equal(px_no_map[-200:], np.arange(length - 200, length))

    # batches.informative_sites / informative_masks accept optional genetic_map and match proxy_from_usable.
    panel = PreparedPanel(
        block=0,
        site_start=0,
        positions=positions,
        kept=usable,
        released=np.zeros((2, length), dtype=np.int8),
        inference=np.zeros((2, length), dtype=np.int8),
        alt_probability=np.full((2, length), 0.5),
        support=np.zeros((2, length)),
    )
    comp = FounderComponent(0, 1, np.array([[0], [1]], dtype=np.int32))
    gm = ChromosomeGeneticMap(
        contig="cold",
        positions_bp=np.array([float(positions[0]), float(positions[1000]), float(positions[4000]), float(positions[-1])]),
        map_cm=np.array([0.0, 20.0, 20.0, 40.0]),
    )
    sites_mapped = informative_sites(comp, (panel,), 2000, genetic_map=gm)
    assert_array_equal(sites_mapped, proxy_from_usable(usable, 2000, positions, gm))
    # Sample 0 is informative only at right boundary anchor (site 4999): detected with or without genetic_map.
    neutral = np.ones((2, length, 3), dtype=np.float64)
    neutral[0, 4999] = [0.1, 1.0, 1.9]
    masks_mapped = informative_masks((comp,), (panel,), neutral, 2000, genetic_map=gm)
    masks_nomap = informative_masks((comp,), (panel,), neutral, 2000)
    assert masks_mapped.tolist() == [[True, False]]
    assert masks_nomap.tolist() == [[True, False]]


@pytest.mark.method_unit("aj05")
def test_h7_proxy_200k_sites_compiled_kernels_and_bounds():
    """Proxy construction on 200,000 sites dispatches declared Numba kernels with O(G) strata and exact mirror bounds."""
    length = 200_000
    positions = np.arange(length, dtype=np.int64) * 200 + 1000
    usable = np.ones(length, dtype=np.bool_)
    gm_recomb = ChromosomeGeneticMap("fast_recomb", default_rate_cm_per_mb=5.0)
    knots_bp = np.array([float(positions[0]), float(positions[50_000]), float(positions[150_000]), float(positions[-1])])
    knots_cm = np.array([0.0, 50.0, 50.0, 100.0])
    gm_cold = ChromosomeGeneticMap("fast_cold", positions_bp=knots_bp, map_cm=knots_cm)
    pos_rev = int(positions[-1]) - positions[::-1]
    gm_cold_rev = ChromosomeGeneticMap(
        "fast_cold_rev",
        positions_bp=float(positions[-1]) - knots_bp[::-1],
        map_cm=float(knots_cm[-1]) - knots_cm[::-1],
    )
    px_recomb = proxy_from_usable(usable, 2000, positions, gm_recomb)
    px_cold = proxy_from_usable(usable, 2000, positions, gm_cold)
    px_cold_rev = proxy_from_usable(usable, 2000, pos_rev, gm_cold_rev)
    for px in (px_recomb, px_cold):
        assert len(px) <= 2000
        assert np.all(np.diff(px) > 0)
        assert_array_equal(px[:200], np.arange(200))
        assert_array_equal(px[-200:], np.arange(length - 200, length))
    # Uniform-rate map is self-palindromic; asymmetric-knot coldspot map mirrors exactly under map reversal.
    assert_array_equal(px_recomb, (length - 1) - px_recomb[::-1])
    assert_array_equal(px_cold, (length - 1) - px_cold_rev[::-1])
    # 100,000-site coldspot plateau is capped deterministically to <= 64 interior sites.
    assert int(np.sum((px_cold >= 50_000) & (px_cold < 150_000))) <= 64

    # Streaming smooth density selector executes through its declared compiled Numba overload (no undeclared fallback).
    compiled = set(linker_proxies._smooth_proxy_select_kernel.signatures)
    declared = set(linker_proxies._smooth_proxy_select_kernel.kernel_declaration.overloads)
    assert compiled == declared, f"_smooth_proxy_select_kernel compiled {compiled} != declared {declared}"

    # Legacy helper kernels remain callable with declared overloads.
    m_cold = np.ascontiguousarray(gm_cold.cumulative_morgans(positions[200 : length - 200]), dtype=np.float64)
    capped, keep_local = linker_proxies._cap_plateaus_kernel(m_cold, 64, float(m_cold[0]), float(m_cold[-1]))
    assert capped
    assert len(keep_local) == (length - 400) - 100_001 + 64
    m_after = np.ascontiguousarray(m_cold[keep_local], dtype=np.float64)
    uniq, first_idx, counts = linker_proxies._group_morgan_strata(m_after, float(m_after[-1] - m_after[0]), 201)
    assert len(uniq) <= 201
    assert int(counts.sum()) == len(m_after)
    assert np.all(np.diff(first_idx) > 0)
    for fn in (linker_proxies._cap_plateaus_kernel, linker_proxies._group_morgan_strata):
        assert set(fn.signatures) == set(fn.kernel_declaration.overloads)


@pytest.mark.method_unit("aj07")
def test_h7_fit_transitions_end_to_end_swap_invariance():
    """fit_transitions threads genetic_map into proxy selection and exact scans with 0/1 REF/ALT swap invariance."""
    rng = np.random.default_rng(44011)
    sites_per_block, samples, founders = 60, 12, 3
    true_haps = rng.integers(0, 2, size=(founders, 2 * sites_per_block), dtype=np.int8)
    blocks = []
    blocks_swap = []
    for b in range(2):
        h = true_haps[:, b * sites_per_block : (b + 1) * sites_per_block]
        pos = np.arange(sites_per_block, dtype=np.int64) * 1000 + b * 100_000 + 100
        blocks.append(component(h, pos, start=b))
        blocks_swap.append(component(1 - h, pos, start=b))
    gl = rng.uniform(0.1, 1.0, size=(samples, 2 * sites_per_block, 3)).astype(np.float32)
    gl_swap = np.ascontiguousarray(gl[:, :, ::-1])
    offsets = np.array([0, sites_per_block, 2 * sites_per_block], dtype=np.int64)
    sample_idx = np.arange(samples, dtype=np.int64)
    gm = ChromosomeGeneticMap("test_e2e", default_rate_cm_per_mb=5.0)
    cfg = LinkerParameters(max_sites=40)

    res = fit_transitions(JoinInputs(tuple(blocks), gl, offsets, sample_idx), gm, max_gap=1, config=cfg)
    res_swap = fit_transitions(JoinInputs(tuple(blocks_swap), gl_swap, offsets, sample_idx), gm, max_gap=1, config=cfg)
    max_pos = int(blocks[-1].positions[-1])
    min_pos = int(blocks[0].positions[0])
    blocks_rev = [
        component(
            np.ascontiguousarray(blk.inference[:, ::-1]),
            np.ascontiguousarray(max_pos - blk.positions[::-1] + min_pos, dtype=np.int64),
            start=idx,
        )
        for idx, blk in enumerate(reversed(blocks))
    ]
    gl_rev = np.ascontiguousarray(gl[:, ::-1, :])
    res_rev = fit_transitions(JoinInputs(tuple(blocks_rev), gl_rev, offsets, sample_idx), gm, max_gap=1, config=cfg)
    log_fwd = res.matrix(0, 1)
    log_rev = res_rev.matrix(0, 1)
    t_fwd = np.exp(log_fwd)
    t_swap = np.exp(res_swap.matrix(0, 1))
    # Symmetric linker weights are bounded in (0, 1], transpose-symmetric under chromosome reversal, and 0/1 swap invariant.
    assert np.all((t_fwd > 0.0) & (t_fwd <= 1.0))
    assert_allclose(log_rev, log_fwd.T, rtol=1e-9, atol=1e-10)
    assert_allclose(t_fwd, t_swap, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("aj05")
def test_h7_plan_level_and_linker_em_select_identical_proxies_on_coldspot():
    """plan_level, common_masks, and linker em._block_data select identical proxy sites on a >max_sites coldspot."""
    length = 5000
    positions = np.arange(length, dtype=np.int64) * 400 + 1_000_000
    gm = ChromosomeGeneticMap(
        contig="cold_sync",
        positions_bp=np.array(
            [float(positions[0]), float(positions[1250]), float(positions[3750]), float(positions[-1])]
        ),
        map_cm=np.array([0.0, 25.0, 25.0, 50.0]),
        default_rate_cm_per_mb=5.0,
    )
    cfg = LinkerParameters(max_sites=400, endpoint_anchors=50, coldspot_cap=16)
    usable = np.ones(length, dtype=np.bool_)
    expected_proxy = proxy_from_usable(
        usable, cfg.max_sites, positions, gm, endpoint_anchors=cfg.endpoint_anchors, coldspot_cap=cfg.coldspot_cap
    )
    stride_proxy = proxy_from_usable(
        usable, cfg.max_sites, positions, None, endpoint_anchors=cfg.endpoint_anchors, coldspot_cap=cfg.coldspot_cap
    )
    # Find a site selected ONLY by the Morgan-stratified proxy and a coldspot site dropped by Morgan proxies
    # (yet selected by map-free stride).
    only_morgan = np.setdiff1d(expected_proxy, stride_proxy)
    only_stride_cold = np.setdiff1d(stride_proxy[(stride_proxy >= 1250) & (stride_proxy < 3750)], expected_proxy)
    assert len(only_morgan) > 0 and len(only_stride_cold) > 0
    morgan_site = int(only_morgan[0])
    dropped_cold_site = int(only_stride_cold[0])

    alleles = np.zeros((2, length), dtype=np.int8)
    alleles[1, :] = 1
    panel0 = PreparedPanel(
        block=0,
        site_start=0,
        positions=positions,
        kept=usable,
        released=alleles,
        inference=alleles,
        alt_probability=np.where(alleles == 1, 0.99, 0.01),
        support=np.ones((2, length)),
    )
    panel1 = PreparedPanel(
        block=1,
        site_start=length,
        positions=positions + 5_000_000,
        kept=usable,
        released=alleles,
        inference=alleles,
        alt_probability=np.where(alleles == 1, 0.99, 0.01),
        support=np.ones((2, length)),
    )
    prepared = (panel0, panel1)
    comp0 = FounderComponent(0, 1, np.array([[0], [1]], dtype=np.int32))
    comp1 = FounderComponent(1, 2, np.array([[0], [1]], dtype=np.int32))
    # Sample 0: informative only at dropped_cold_site (uninformative under Morgan proxies, informative under stride).
    # Sample 1: informative only at morgan_site (informative under Morgan proxies, uninformative under stride).
    # Sample 2: informative at boundary anchor 0 on both components.
    neutral = np.ones((3, 2 * length, 3), dtype=np.float64)
    neutral[0, dropped_cold_site] = [0.1, 1.0, 1.9]
    neutral[1, morgan_site] = [0.1, 1.0, 1.9]
    neutral[2, 0] = [0.1, 1.0, 1.9]
    neutral[:, length] = [0.1, 1.0, 1.9]

    settings = JoinSettings(cfg, JoinParameters(), CountRuleParameters(), 0.5, True, gm)
    plan = plan_level((comp0, comp1), prepared, SimpleNamespace(neutral=neutral), settings, batch_size=2, min_informative=1)
    assert plan.partition.masks[0].tolist() == [False, True, True]

    # Verify em._block_data selects the exact same site coordinates as informative_sites / plan_level.
    mat = materialise((comp0,), prepared)
    inputs = JoinInputs(mat, np.ones((3, length, 3), dtype=np.float32), np.array([0, length]), np.arange(3, dtype=np.int64))
    block_data = linker_em._block_data(inputs, gm, cfg, 0)
    assert_array_equal(block_data.positions, positions[expected_proxy])
    assert_array_equal(
        informative_sites(comp0, prepared, cfg.max_sites, genetic_map=gm, endpoint_anchors=cfg.endpoint_anchors, coldspot_cap=cfg.coldspot_cap),
        expected_proxy,
    )

    # Verify common_masks threads genetic_map, endpoint_anchors, and coldspot_cap consistently with plan_level.
    alt_family = ReleaseFamily.from_mapping(
        dict(start=0, stop=1, panels=[comp0.rows, np.array([[1], [0]], dtype=np.int32)], reason="test", status="equal_F")
    )
    plan_alt = plan_level(
        (comp0, comp1),
        prepared,
        SimpleNamespace(neutral=neutral),
        settings,
        batch_size=2,
        min_informative=1,
        release_alternatives=(alt_family,),
    )
    assert plan_alt.partition.masks[0].tolist() == [False, True, True]
    cm = common_masks(
        ((comp0,), (comp1,)),
        prepared,
        neutral,
        cfg.max_sites,
        genetic_map=gm,
        endpoint_anchors=cfg.endpoint_anchors,
        coldspot_cap=cfg.coldspot_cap,
    )
    assert cm[0].tolist() == [False, True, True]


@pytest.mark.method_unit("aj05")
def test_h7_proxy_mirror_zero_shifted_uniform_grid_and_straddling_coldspot():
    """Exact mirror symmetry under zero-shifted reversal, uniform grids, high-cM (>= 500 cM) maps, and straddling coldspots."""
    # 1. Uniform grid arange(5000) * 100 with map-free fallback and high-cM (600 cM) explicit map, zero-shifted reversal.
    length = 5000
    pos_grid = np.arange(length, dtype=np.int64) * 100 + 10_000_000
    pos_grid_rev = int(pos_grid[-1]) - pos_grid[::-1]  # zero-shifted (origin at 0, not 10_000_000)
    usable = np.ones(length, dtype=np.bool_)

    gm_free = ChromosomeGeneticMap("grid_free", default_rate_cm_per_mb=5.0)
    px_f = proxy_from_usable(usable, 2000, pos_grid, gm_free)
    px_r = proxy_from_usable(usable, 2000, pos_grid_rev, gm_free)
    assert_array_equal(px_f, (length - 1) - px_r[::-1])

    knots_bp = np.array([float(pos_grid[0]), float(pos_grid[1700]), float(pos_grid[3600]), float(pos_grid[-1])])
    knots_cm = np.array([0.0, 210.0, 415.0, 620.0])  # > 500 cM map
    gm_hi_f = ChromosomeGeneticMap("hi_f", knots_bp, knots_cm, default_rate_cm_per_mb=5.0)
    gm_hi_r = ChromosomeGeneticMap(
        "hi_r", float(pos_grid[-1]) - knots_bp[::-1], float(knots_cm[-1]) - knots_cm[::-1], default_rate_cm_per_mb=5.0
    )
    px_hf = proxy_from_usable(usable, 2000, pos_grid, gm_hi_f)
    px_hr = proxy_from_usable(usable, 2000, pos_grid_rev, gm_hi_r)
    assert_array_equal(px_hf, (length - 1) - px_hr[::-1])

    # 2. Straddling coldspot [100, 500] crossing the endpoint_anchors = 200 left boundary, zero-shifted mirror.
    pos_straddle = np.arange(length, dtype=np.int64) * 100 + 50_000
    pos_straddle_rev = int(pos_straddle[-1]) - pos_straddle[::-1]
    kb = np.array([float(pos_straddle[0]), float(pos_straddle[100]), float(pos_straddle[500]), float(pos_straddle[-1])])
    kc = np.array([0.0, 5.0, 5.0, 80.0])
    gm_sf = ChromosomeGeneticMap("straddle_f", kb, kc, default_rate_cm_per_mb=5.0)
    gm_sr = ChromosomeGeneticMap(
        "straddle_r", float(pos_straddle[-1]) - kb[::-1], float(kc[-1]) - kc[::-1], default_rate_cm_per_mb=5.0
    )
    px_sf = proxy_from_usable(usable, 2000, pos_straddle, gm_sf, endpoint_anchors=200, coldspot_cap=64)
    px_sr = proxy_from_usable(usable, 2000, pos_straddle_rev, gm_sr, endpoint_anchors=200, coldspot_cap=64)
    assert_array_equal(px_sf, (length - 1) - px_sr[::-1])
    assert_array_equal(px_sf[:200], np.arange(200))
    assert_array_equal(px_sf[-200:], np.arange(length - 200, length))


@pytest.mark.method_unit("aj05")
def test_h7_proxy_partial_knots_zero_rate_nonempty_and_flat_parity():
    """Partial-knot coldspot restriction, map-free zero-rate fallback, non-empty guarantee, and flat/None parity."""
    length = 5000
    positions = np.arange(length, dtype=np.int64) * 500 + 1000
    usable = np.ones(length, dtype=np.bool_)

    # 1. Map-free zero-rate contig is NOT coldspot-capped: falls back to symmetric stride up to max_sites.
    gm_zero = ChromosomeGeneticMap("zero_rate", default_rate_cm_per_mb=0.0)
    px_zero = proxy_from_usable(usable, 2000, positions, gm_zero, endpoint_anchors=200, coldspot_cap=64)
    assert len(px_zero) == 2000
    assert_array_equal(px_zero, (length - 1) - px_zero[::-1])

    # 2. Partial-knot map with zero-rate fallback tails caps ONLY [knots[0], knots[-1]], not unmapped tails.
    knots_partial = np.array([float(positions[1500]), float(positions[3500])])
    gm_partial = ChromosomeGeneticMap(
        "partial",
        positions_bp=knots_partial,
        map_cm=np.array([0.0, 0.0]),
        default_rate_cm_per_mb=0.0,
    )
    px_partial = proxy_from_usable(usable, 2000, positions, gm_partial, endpoint_anchors=200, coldspot_cap=64)
    in_knots = int(np.sum((px_partial >= 1500) & (px_partial <= 3500)))
    in_tails = int(np.sum((px_partial >= 200) & (px_partial < 1500)) + np.sum((px_partial > 3500) & (px_partial < 4800)))
    assert in_knots <= 64
    assert in_tails > 1000  # unmapped zero-rate tails are preserved, not coldspot-capped
    # Exact chromosome-mirror symmetry against the properly reversed partial-knot map (zero-shifted).
    pos_rev = int(positions[-1]) - positions[::-1]
    gm_partial_rev = ChromosomeGeneticMap(
        "partial_rev",
        positions_bp=float(positions[-1]) - knots_partial[::-1],
        map_cm=np.array([0.0, 0.0]),
        default_rate_cm_per_mb=0.0,
    )
    px_partial_rev = proxy_from_usable(usable, 2000, pos_rev, gm_partial_rev, endpoint_anchors=200, coldspot_cap=64)
    assert_array_equal(px_partial, (length - 1) - px_partial_rev[::-1])

    # 3. Non-empty guarantee even when coldspot_cap == 0 and endpoint_anchors == 0 on a standalone coldspot.
    gm_flat = ChromosomeGeneticMap(
        "flat",
        positions_bp=np.array([float(positions[0]), float(positions[-1])]),
        map_cm=np.array([0.0, 0.0]),
        default_rate_cm_per_mb=0.0,
    )
    px_ne_even = proxy_from_usable(usable, 2000, positions, gm_flat, endpoint_anchors=0, coldspot_cap=0)
    assert len(px_ne_even) >= 1 and len(px_ne_even) <= 2000
    assert_array_equal(px_ne_even, (length - 1) - px_ne_even[::-1])
    px_ne_one = proxy_from_usable(usable, 1, positions, gm_flat, endpoint_anchors=0, coldspot_cap=0)
    assert len(px_ne_one) == 1

    # 4. Odd flat interior with budget < coldspot_cap keeps exact odd target without first coercing to even cap,
    #    and even flat / genetic_map=None interiors obey the mirror-parity safeguard.
    pos_odd = np.arange(1001, dtype=np.int64) * 100 + 100
    gm_flat_odd = ChromosomeGeneticMap("flat_odd", np.array([float(pos_odd[0]), float(pos_odd[-1])]), np.array([0.0, 0.0]))
    px_flat_odd = proxy_from_usable(np.ones(1001, dtype=np.bool_), 403, pos_odd, gm_flat_odd, endpoint_anchors=200, coldspot_cap=64)
    assert len(px_flat_odd) == 403  # 200 + 3 + 200: middle site 500 preserved directly
    assert 500 in px_flat_odd
    assert_array_equal(px_flat_odd, 1000 - px_flat_odd[::-1])

    pos_even = np.arange(1000, dtype=np.int64) * 100 + 100
    gm_flat_even = ChromosomeGeneticMap("flat_even", np.array([float(pos_even[0]), float(pos_even[-1])]), np.array([0.0, 0.0]))
    px_flat_even = proxy_from_usable(np.ones(1000, dtype=np.bool_), 403, pos_even, gm_flat_even, endpoint_anchors=200, coldspot_cap=64)
    assert len(px_flat_even) == 402  # decremented to even 2 interior picks for exact palindrome symmetry
    assert_array_equal(px_flat_even, 999 - px_flat_even[::-1])

    px_none_odd_budget = proxy_from_usable(np.ones(1000, dtype=np.bool_), 403, pos_even, None, endpoint_anchors=200)
    assert len(px_none_odd_budget) == 402
    assert_array_equal(px_none_odd_budget, 999 - px_none_odd_budget[::-1])


@pytest.mark.method_unit("aj05")
def test_h7_kernel_inventory_registers_linker_proxies():
    """linker.proxies is registered in science.assembly.kernel_inventory.MODULES with declared overloads."""
    assert linker_proxies in kernel_inventory.MODULES
    assert len(linker_proxies._cap_plateaus_kernel.kernel_declaration.overloads) == 1
    assert len(linker_proxies._group_morgan_strata.kernel_declaration.overloads) == 1


@pytest.mark.method_unit("aj06")
def test_p6c_scalar_outlier_law_parity_fallback_and_declared_overloads():
    """P6c: BlockScans omits constant error_logs/lane_error_weights arrays, matches direct _log_scan across
    regular scaled scans and -inf / large-range fallback paths, and compiles only declared scan overloads."""
    from haplotype_reconstruction.core.kernels import declarations

    rng = np.random.default_rng(44163)
    samples, sites, founders = 40, 60, 6
    gl = rng.uniform(0.01, 1.0, size=(samples, sites, 3)).astype(np.float32)
    em = log_emissions(gl, GENOTYPE_CODES)
    alleles = rng.integers(0, 2, size=(founders, sites), dtype=np.int8)
    source_rows = np.repeat(np.arange(founders, dtype=np.int32)[:, None], sites, axis=1)
    codes = pair_codes(alleles, source_rows)
    positions = np.cumsum(rng.integers(50, 5000, size=sites, dtype=np.int64))
    morgans = np.diff(positions).astype(np.float64) * 5e-8
    morgans[10:15] = 0.0
    raw_p = rng.uniform(-5.0, 0.0, size=(samples, founders, founders))
    priors = (0.5 * (raw_p + np.swapaxes(raw_p, 1, 2))).reshape(samples, founders * founders)

    # Trigger both -inf prior fallback (sample 0) and > _MAX_LOG_RANGE prior fallback (sample 1).
    priors_fb = priors.copy()
    priors_fb[0, 1] = priors_fb[0, founders] = -np.inf
    priors_fb[1, 0] = -600.0

    # Also trigger invalid_emission fallback (sample 2 has large-range emission > _MAX_LOG_RANGE).
    em_fb = em.copy()
    em_fb[2, 5, 0] = -600.0

    for error_fraction in (0.0, 0.001, 0.05):
        bs = BlockScans(em, codes, positions, founders, 5e-8, morgans, error_fraction, 20_000.0)
        assert not hasattr(bs, "error_logs")
        assert not hasattr(bs, "lane_error_weights")
        for pr in (priors, priors_fb):
            for bwd in (False, True):
                got = bs.scan(pr, backward=bwd)
                ref = _log_scan(
                    bs.log_emissions,
                    bs.lc0,
                    bs.lc1,
                    bs.lc2,
                    bs.quality,
                    pr,
                    founders,
                    bwd,
                    bs.emission_indices,
                    error_fraction,
                )
                # Float64 scaled vs log-domain scans agree well above ULP rounding (~1e-13) and far below 1e-9.
                assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
                # Exact by construction: fallback samples (0 and 1 on priors_fb) call the identical
                # _log_scan kernel on the exact same per-sample slices.
                if pr is priors_fb:
                    assert_array_equal(got[:2], ref[:2])

        bs_em_fb = BlockScans(em_fb, codes, positions, founders, 5e-8, None, error_fraction, 20_000.0)
        assert bool(bs_em_fb.invalid_emission[2])
        for bwd in (False, True):
            got_fb = bs_em_fb.scan(priors, backward=bwd)
            ref_fb = _log_scan(
                bs_em_fb.log_emissions,
                bs_em_fb.lc0,
                bs_em_fb.lc1,
                bs_em_fb.lc2,
                bs_em_fb.quality,
                priors,
                founders,
                bwd,
                bs_em_fb.emission_indices,
                error_fraction,
            )
            assert_allclose(got_fb, ref_fb, rtol=1e-9, atol=1e-10)
            # Exact by construction: invalid_emission sample 2 runs the identical _log_scan kernel.
            assert_array_equal(got_fb[2], ref_fb[2])

    undeclared = []
    for decl in declarations():
        if decl.module != "haplotype_reconstruction.science.assembly.linker.scan":
            continue
        extra = set(decl.dispatcher.signatures) - set(decl.overloads)
        if extra:
            undeclared.append((decl.function, [str(s) for s in extra]))
    assert not undeclared, f"linker.scan compiled undeclared overloads: {undeclared}"


