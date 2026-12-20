"""v4.53.0 Tier-3A continuity and symmetry tests for Relatedness site selection (G1).

Covers:
- D03-28: family_kernels.spaced_sites_kernel O(L) anchored local thinning (no peeling cascade).
- D03-29: relatedness/run.py cap_coldspot_plateaus & select_family_sites (no ΔM == 0 cliff, no global re-indexing).
"""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import (
    cap_coldspot_plateaus,
    select_family_sites,
    spaced_sites,
)


def test_d03_28_spaced_sites_local_perturbation_and_exact_mirror_symmetry():
    pos = np.arange(0, 200_000, 100, dtype=np.int64)
    sites = np.arange(len(pos), dtype=np.int64)
    reach = 500
    base = spaced_sites(sites, pos, reach)
    assert np.all(np.diff(pos[base]) >= reach)

    # Perturbing an interior site affects only its anchored neighbourhood, even at an anchor.
    pos_pert = pos.copy()
    pos_pert[400] += 40
    pert = spaced_sites(sites, pos_pert, reach)
    assert np.all(np.diff(pos_pert[pert]) >= reach)
    sym_diff = set(base.tolist()) ^ set(pert.tolist())
    assert sym_diff
    assert max(abs(pos[i] - pos[400]) for i in sym_diff) <= 16 * reach
    # Non-commensurate spacing used to leave half the lattice empty.
    p = np.arange(0, 1001, 7)
    assert len(spaced_sites(np.arange(len(p)), p, 100)) == 10

    # Random non-uniform positions: exact mirror symmetry and spacing guarantee across multiple reaches.
    rng = np.random.default_rng(4530328)
    for r_bp in (150, 500, 1200):
        p = np.cumsum(rng.integers(10, 900, size=500, dtype=np.int64))
        s = np.arange(len(p), dtype=np.int64)
        fwd = spaced_sites(s, p, r_bp)
        rev = spaced_sites(s, p[-1] - p[::-1], r_bp)
        assert np.all(np.diff(p[fwd]) >= r_bp)
        assert_array_equal(fwd, (len(p) - 1) - rev[::-1])


def test_d03_29_coldspot_continuity_across_zero_morgan_and_local_stability():
    fp = FamilyParameters()
    pos = np.linspace(0, 20_000_000, 2_000, dtype=np.int64)
    keep = np.ones(len(pos), dtype=bool)

    # ΔM = 0 vs ΔM = 1e-16 vs ΔM = 1e-6 M coldspot must all cap identically to <= coldspot_plateau_cap.
    gm_zero = ChromosomeGeneticMap("c", positions_bp=np.array([0.0, 20e6]), map_cm=np.array([0.0, 0.0]))
    gm_eps = ChromosomeGeneticMap("c", positions_bp=np.array([0.0, 20e6]), map_cm=np.array([0.0, 1e-14]))
    gm_tiny = ChromosomeGeneticMap("c", positions_bp=np.array([0.0, 20e6]), map_cm=np.array([0.0, 1e-4]))
    sel_zero = select_family_sites(keep, pos, gm_zero, 0, fp)
    sel_eps = select_family_sites(keep, pos, gm_eps, 0, fp)
    sel_tiny = select_family_sites(keep, pos, gm_tiny, 0, fp)
    assert len(sel_zero) == fp.coldspot_plateau_cap
    assert_array_equal(sel_zero, sel_eps)
    assert_array_equal(sel_zero, sel_tiny)

    # cap_coldspot_plateaus directly: ΔM = 0 and ΔM = 1e-16 match identically.
    s_arr = np.arange(500, dtype=np.int64)
    c_zero = np.zeros(500, dtype=np.float64)
    c_eps = np.linspace(0.0, 1e-15, 500, dtype=np.float64)
    assert_array_equal(cap_coldspot_plateaus(s_arr, c_zero, 16), cap_coldspot_plateaus(s_arr, c_eps, 16))

    # Adding 1 interior site to a dense contig only affects its single local 0.008 M cell (>98% unchanged).
    gm_lin = ChromosomeGeneticMap("c", default_rate_cm_per_mb=5.0)
    pos_dense = np.linspace(0, 20_000_000, 5_000, dtype=np.int64)
    pos_plus1 = np.sort(np.concatenate([pos_dense, [7_123_456]]))
    p1 = pos_dense[select_family_sites(np.ones(len(pos_dense), bool), pos_dense, gm_lin, 0, fp)]
    p2 = pos_plus1[select_family_sites(np.ones(len(pos_plus1), bool), pos_plus1, gm_lin, 0, fp)]
    overlap = len(set(p1.tolist()) & set(p2.tolist())) / float(len(p1))
    assert overlap > 0.98

    # Exact chromosome-mirror symmetry on mapped + partial-map contigs.
    gm_part_f = ChromosomeGeneticMap(
        "c", positions_bp=np.array([5e6, 6e6, 9e6, 10e6]), map_cm=np.array([0.0, 5.0, 5.0, 10.0]), default_rate_cm_per_mb=0.0
    )
    gm_part_r = ChromosomeGeneticMap(
        "c", positions_bp=np.array([5e6, 6e6, 9e6, 10e6]), map_cm=np.array([0.0, 5.0, 5.0, 10.0]), default_rate_cm_per_mb=0.0
    )
    p_part = np.linspace(0, 15_000_000, 1_500, dtype=np.int64)
    sf = select_family_sites(np.ones(len(p_part), bool), p_part, gm_part_f, 0, fp)
    sr = select_family_sites(np.ones(len(p_part), bool), 15_000_000 - p_part[::-1], gm_part_r, 0, fp)
    assert_array_equal(sf, (len(p_part) - 1) - sr[::-1])


def test_zero_plateau_cap_and_filtered_endpoint():
    pos = np.linspace(0, 20_000_000, 2_000, dtype=np.int64)
    keep = np.ones(len(pos), bool)
    gm = ChromosomeGeneticMap("c", positions_bp=np.array([0., 20e6]), map_cm=np.array([0., 20.]))
    fp = FamilyParameters(coldspot_plateau_cap=0)
    base = select_family_sites(keep, pos, gm, 0, fp)
    assert len(base) == 400
    keep[-1] = False
    masked = select_family_sites(keep, pos, gm, 0, fp)
    assert_array_equal(base[:-16], masked[:-16])
    assert_array_equal(cap_coldspot_plateaus(np.arange(5), np.array([0., 0., .001, .002, .003]), 0), [2, 3, 4])
