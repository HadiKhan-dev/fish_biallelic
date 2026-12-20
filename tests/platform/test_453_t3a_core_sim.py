"""v4.53.0 Tier-3A continuity and symmetry tests for Core, Evaluation, and Simulation (G1).

Covers:
- D01-07: joint Bayesian interval (permutation-invariant, continuous, no scipy top-level).
- D02-06: evaluation.identity.evaluate_identity_stage (linear error tolerance with integer mismatch counts).
- D02-18: simulation.pedigree._homogeneous_crossovers & stocks.stock_gamete unified with _map_crossovers.
- D02-19: simulation.reads window-index-keyed SplitMix64 factors & exogenous draws (zero cross-window cascade).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.assembly.count_rule.interval import analytic_dirichlet_interval, joint_interval
from haplotype_reconstruction.evaluation import identity as eval_identity
from haplotype_reconstruction.simulation import pedigree as sim_pedigree
from haplotype_reconstruction.simulation import reads as sim_reads


def test_d01_07_analytic_intervals_permutation_invariant_continuous_and_lazy_scipy():
    rng = np.random.default_rng(4530107)
    x = rng.normal(1.5, 0.8, size=32)
    y = x + rng.normal(0.4, 0.5, size=32)

    lo1, hi1 = analytic_dirichlet_interval(x, level=0.95)
    perm = rng.permutation(len(x))
    lo2, hi2 = analytic_dirichlet_interval(x[perm], level=0.95)
    # Sum-order float drift << 1e-12; rtol=1e-9/atol=1e-10 well above float ULP.
    assert_allclose([lo1, hi1], [lo2, hi2], rtol=1e-9, atol=1e-10)

    # Continuity: small perturbation produces proportionally small interval shift.
    x_eps = x.copy()
    x_eps[0] += 1e-6
    lo_e, hi_e = analytic_dirichlet_interval(x_eps, level=0.95)
    assert abs(lo_e - lo1) < 1e-4 and abs(hi_e - hi1) < 1e-4

    # Paired min interval is permutation-invariant and reduces to 1-D when one margin dominates or equals.
    mlo1, mhi1 = joint_interval(x, y, start=0.5 / len(x), threshold=0.5, level=0.95)
    mlo2, mhi2 = joint_interval(x[perm], y[perm], start=0.5 / len(x), threshold=0.5, level=0.95)
    assert_allclose([mlo1, mhi1], [mlo2, mhi2], rtol=1e-9, atol=1e-10)
    assert mlo1 <= min(x.sum() - 1.0, y.sum() - 0.5) <= mhi1

    dlo, dhi = joint_interval(x, x + 500.0, start=0., threshold=0., level=0.95)
    assert_allclose([dlo, dhi], [lo1, hi1], rtol=1e-7, atol=1e-7)
    elo, ehi = joint_interval(x, x, start=0., threshold=0., level=0.95)
    assert_allclose([elo, ehi], [lo1, hi1], rtol=1e-7, atol=1e-7)

    # Importing core.random must not eagerly pull scipy into sys.modules (CLI startup hygiene).
    proc = subprocess.run(
        [sys.executable, "-B", "-c", "import sys, haplotype_reconstruction.core.random; print('scipy' in sys.modules)"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout.strip() == "False"


def test_d02_06_identity_error_budget_preserves_integer_call_boundary():
    called = np.arange(16, 201)
    errors = np.arange(12)[:, None]
    accepted = errors <= eval_identity._mismatch_allowance(called)
    assert_array_equal(accepted, errors <= np.maximum(1, called // 20))


def test_d02_18_homogeneous_crossovers_unified_with_constant_rate_map():
    sites = np.arange(0, 20_000_001, 20_000, dtype=np.int64)
    rate_cm_per_mb = 4.0
    gm_lin = ChromosomeGeneticMap("c", positions_bp=np.array([0.0, 2e7]), map_cm=np.array([0.0, 80.0]))
    gm_fb = ChromosomeGeneticMap("c", default_rate_cm_per_mb=rate_cm_per_mb)
    for seed in (101, 102, 103, 104, 105):
        c_map = sim_pedigree._map_crossovers(sites, gm_lin, np.random.default_rng(seed))
        c_hom = np.asarray(
            sim_pedigree._homogeneous_crossovers(sites[0], sites[-1], gm_fb.fallback_rate_per_bp, np.random.default_rng(seed)),
            dtype=np.float64,
        )
        assert len(c_map) == len(c_hom)
        # Same continuous Poisson arrivals mapped linearly. rtol=1e-9/atol=1e-8 well above float64 rounding.
        assert_allclose(c_hom, c_map, rtol=1e-9, atol=1e-8)


def test_crossover_process_preserves_earlier_positions_when_extending_the_map():
    # Keep the hot segment followed by a plateau. Extend the axis to the right only.
    cmap = ChromosomeGeneticMap(
        "c", positions_bp=[0.0, 1e6, 2e6, 5e6], map_cm=[0.0, 95.0, 95.0, 390.0]
    )
    seen = 0
    for seed in range(32):
        short = sim_pedigree._map_crossovers(np.array([123.0, 3e6]), cmap, np.random.default_rng(seed))
        full = sim_pedigree._map_crossovers(np.array([123.0, 5e6]), cmap, np.random.default_rng(seed))
        assert not np.any((full > 1e6) & (full < 2e6))
        # The tolerance allows projection roundoff far below one base.
        assert_allclose(short, full[full <= 3e6], rtol=1e-9, atol=1e-8)
        seen += len(short)
    assert seen > 0


def test_d02_19_window_keyed_read_factors_zero_cross_window_cascade():
    model = sim_reads.ReadModel(
        read_length_bp=150,
        site_depth_cv=0.4,
        site_depth_window_bp=1000,
        site_loss_fraction=0.3,
        site_loss_fine_fraction=0.25,
        site_loss_fine_window_bp=200,
        region_depth_cv=0.35,
        region_depth_window_bp=1000,
        exogenous_read_share=0.05,
        exogenous_window_bp=1000,
        exogenous_window_fraction=0.5,
    )
    pos_a = np.array([100, 2100, 3100, 4100, 5100, 6100], dtype=np.int64)
    # Inserting a site at 1500 occupies previously empty window 1 without moving any other window's coordinate.
    pos_b = np.array([100, 1500, 2100, 3100, 4100, 5100, 6100], dtype=np.int64)

    fa = sim_reads._site_factors(pos_a, model, np.random.default_rng(77))
    fb = sim_reads._site_factors(pos_b, model, np.random.default_rng(77))
    assert_array_equal(fa[0:1], fb[0:1])
    assert_array_equal(fa[1:], fb[2:])

    ra = sim_reads._region_factors(pos_a, model, np.random.default_rng(88))
    rb = sim_reads._region_factors(pos_b, model, np.random.default_rng(88))
    assert_array_equal(ra[0:1], rb[0:1])
    assert_array_equal(ra[1:], rb[2:])

    # Exogenous counts per conserved window are likewise unaffected by creating a new occupied window upstream.
    all_a = np.zeros(len(pos_a), dtype=np.int8)
    all_b = np.zeros(len(pos_b), dtype=np.int8)
    ea = sim_reads._exogenous_counts(pos_a, all_a, 5.0, 0.1, model, np.random.default_rng(99))
    eb = sim_reads._exogenous_counts(pos_b, all_b, 5.0, 0.1, model, np.random.default_rng(99))
    assert_array_equal(ea[0:1], eb[0:1])
    assert_array_equal(ea[1:], eb[2:])


def test_context_exogenous_alleles_and_independent_reads_stay_at_their_sites():
    pos = np.arange(200, 40000, 200)
    keep = np.arange(len(pos)) % 7 != 0
    for length in (0, 500):
        model = sim_reads.ReadModel(long_read_mean_bp=length, context_sites=0.5,
                                    exogenous_read_share=0.1, exogenous_window_fraction=1.0)

        def generate(p):
            h = np.zeros((2, len(p)), dtype=np.int8)
            inputs = sim_reads.read_inputs(h, h, p, 5., model, np.random.default_rng(15))
            x = sim_reads._exogenous_counts(p, inputs.exogenous_allele, 5., 0.1, model, np.random.default_rng(22))
            return inputs, x

        base, x = generate(pos)
        subset, y = generate(pos[keep])
        assert_array_equal(base.exogenous_allele[keep], subset.exogenous_allele)
        assert_array_equal(x[keep], y)
        if length:
            assert_array_equal(base.context[keep], subset.context)
            assert_allclose(base.context_strength[keep], subset.context_strength, rtol=1e-9, atol=1e-10)


def test_large_exogenous_windows_invert_lower_and_upper_poisson_tails():
    from scipy.special import pdtr, pdtrc

    u = np.r_[2.0**-54, 1e-12, np.linspace(0.01, 0.99, 99), 1 - 1e-12, np.nextafter(1., 0.)]
    for rate in (3400., 3600., 4096., 25000.):
        counts = sim_reads._poisson_quantiles(rate, u)
        for q, k in zip(u, counts, strict=True):
            if q <= .5:
                assert pdtr(k - 1, rate) < q <= pdtr(k, rate)
            else:
                assert pdtrc(k - 1, rate) > 1. - q >= pdtrc(k, rate)
