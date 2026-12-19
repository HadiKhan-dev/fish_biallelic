"""v4.51.0 regression tests for science/relatedness fixes (BH01-07, BH01-08)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.relatedness import ancestry, rate
from haplotype_reconstruction.science.relatedness.parameters import RateParameters
from haplotype_reconstruction.science.relatedness.run import ContigTerms, concatenate_terms
from haplotype_reconstruction.science.relatedness.terms import family_terms, scaled_likelihoods

TOL = dict(rtol=1e-9, atol=1e-10)


def test_bh01_07_tabulate_plans_unit_window_skips_contig_tables():
    """BH01-07: _tabulate_plans with explicit unit_window=(0, n_units) leaves contig tables/sites empty
    while producing identical unit tables."""
    rng = np.random.default_rng(45107)
    n_samples, m_sites = 6, 40
    params = RateParameters(
        error_rates=(0.01,),
        artefacts=((0.0, 1.0),),
        rate_points=5,
        minimum_interval_units=2,
        bootstrap_replicates=10,
    )
    gl = rng.uniform(0.05, 1.0, size=(n_samples, m_sites, 3))
    gl /= gl.sum(axis=2, keepdims=True)
    obs = np.ones((n_samples, m_sites), dtype=np.bool_)
    positions = np.arange(m_sites, dtype=np.float64) * 50_000.0
    freq = np.full(m_sites, 0.5, dtype=np.float64)
    from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters

    child, log_prior, log_post = family_terms(gl, obs, freq)
    sc = scaled_likelihoods(gl, obs)
    ct = ContigTerms(
        child=child,
        log_prior=log_prior,
        log_posterior=log_post,
        coordinates=np.linspace(0.0, 2.0, m_sites),
        positions=positions,
        scaled=sc,
        observed=obs,
    )
    sample_ids = tuple(f"s{i}" for i in range(n_samples))
    genome = concatenate_terms(
        sample_ids, ("c1",), (ct,), FamilyParameters(support_unit_morgans=0.5, support_tail_morgans=0.25)
    )

    plans = [(0, np.arange(4, dtype=np.int64), (-1, -1), "xor", np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64))]
    unit_of = np.repeat(np.arange(4, dtype=np.int64), m_sites // 4)

    t_full, u_full, s_full = rate._tabulate_plans(genome, plans, {}, unit_of, 4, params, 1, None)
    t_win, u_win, s_win = rate._tabulate_plans(
        genome, plans, {}, unit_of, 4, params, 1, None, unit_window=(0, 4)
    )
    assert len(t_full) == 1 and len(s_full) == 1
    assert t_win == {} and s_win == {}
    assert u_full[0] is not None and u_win[0] is not None
    assert_allclose(u_win[0], u_full[0], **TOL)


def test_bh01_08_ancestry_read_depth_empty_guards():
    """BH01-08: ancestry.read_depth returns NaN cleanly on empty terms or zero samples."""
    assert math.isnan(ancestry.read_depth(()))
    assert math.isnan(ancestry.read_depth([]))
    zero_samples = SimpleNamespace(observed=np.empty((0, 10), dtype=np.bool_))
    assert math.isnan(ancestry.read_depth([zero_samples]))
    zero_sites = SimpleNamespace(observed=np.empty((4, 0), dtype=np.bool_))
    assert math.isnan(ancestry.read_depth([zero_sites]))
