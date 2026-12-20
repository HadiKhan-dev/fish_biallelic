"""Cavity-zipper unmasking and 1-carrier non-dropout gap refit (Release 4.38 Front 2)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import AssemblyProduct, ReleaseAxes, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel, materialise_released
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.science.assembly.alleles import gap_refit as gap_refit_mod
from haplotype_reconstruction.science.assembly.alleles.cavity import (
    _accum_block_rescue,
    _carrier_weights,
    _carrier_weights_lanes,
    _cavity_block_rescue,
    _cavity_block_rescue_lanes,
    _cavity_block_stats,
    _emission_grid,
    _emission_grid_with_code2,
    block_recombination_probability,
    endpoint_midpoint_intervals,
)
from haplotype_reconstruction.science.assembly.alleles.gap_refit import (
    _allele_class_ids,
    _fill_masked_emissions,
    cavity_workspace_bytes,
    cavity_zipper_unmask,
    component_multiplicity,
    gap_refit_component,
    local_row_multiplicity,
    single_carrier_block_calls,
)
from haplotype_reconstruction.science.assembly.alleles.parameters import SitePosteriorParameters
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.assembly.release import continuity, release_founders
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from haplotype_reconstruction.stages.assembly.exchange import apply_exchange, empty_exchange
from haplotype_reconstruction.stages.assembly.gap_refit import GapEvidence, gap_refit_components
from haplotype_reconstruction.stages.assembly.records import decode_product, encode_product
from haplotype_reconstruction.stages.release.compute import _tail_release_source
from haplotype_reconstruction.store.identity import code_dependency_identity


def _gl_from_dosage(rng: np.random.Generator, dosage: np.ndarray, *, depth: float = 12.0, error: float = 0.005):
    """Exact binomial read genotype likelihoods (strictly REF/ALT symmetric, with uniform outlier floor)."""
    reads = np.maximum(rng.poisson(depth, size=dosage.shape), 4)
    p_alt = np.array([error, 0.5, 1.0 - error])
    alt = rng.binomial(reads, p_alt[dosage])
    logs = alt[..., None] * np.log(p_alt) + (reads - alt)[..., None] * np.log1p(-p_alt)
    logs -= logs.max(axis=2, keepdims=True)
    gl = np.exp(logs)
    gl /= gl.sum(axis=2, keepdims=True)
    gl = 0.99 * gl + 0.01 / 3.0
    obs = np.ones(dosage.shape, dtype=np.bool_)
    cohort = np.full((*dosage.shape, 2), 0.25, dtype=np.float64)
    return np.ascontiguousarray(gl, dtype=np.float64), obs, cohort


def _build_stretch_fixture(
    seed: int = 43801,
    *,
    mode: str = "single_carrier",
    k: int = 4,
    blocks: int = 10,
    sites_per_block: int = 36,
    samples: int = 16,
    frontier_mult1: bool = False,
):
    """Build a synthetic K-founder, B-block component for gap-refit tests.

    Modes (interior duplicated stretch is blocks ``stretch = (4, 5)``):
      - ``single_carrier``: founder K-1 has staggered multi-carrier flanks ([4, 3, 2, 1] on left,
        [1, 2, 3, 4] on right) and 1 carrier (sample 0, paired with founder 0) on interior blocks
        4..5 where assembly duplicated founder 1.
      - ``deletion_shadow``: same staggered flanks, but on interior block 4 sample 0 suffers complete
        allelic dropout of founder K-1 (reads come solely from partner founder 0 -> HOM_over_HET shadow).
      - ``ibd``: founders K-2 and K-1 are truly identical on interior blocks 4..5, each carried by 4 samples.
      - ``foreign_single``: founder K-1 is carried by only sample 0 across ALL blocks (no multi-carrier flank).
    """
    rng = np.random.default_rng(seed)
    total_sites = blocks * sites_per_block
    starts = np.arange(0, total_sites, sites_per_block, dtype=np.int64)
    stops = starts + sites_per_block
    intervals = np.full(blocks - 1, 0.005, dtype=np.float64)

    # Ensure distinct, well-separated founder haplotypes on every block.
    h_true = rng.integers(0, 2, size=(k, total_sites), dtype=np.int8)
    for b in range(blocks):
        lo = int(starts[b])
        for f in range(k):
            h_true[f, lo : lo + 4] = (f >> np.arange(4)) & 1
    if mode == "ibd":
        h_true[k - 1, starts[4] : stops[5]] = h_true[k - 2, starts[4] : stops[5]]

    # Assign diploid founder pairs per sample and block.
    pairs = np.zeros((samples, blocks, 2), dtype=np.int64)
    if mode == "foreign_single":
        # Sample 0 carries (0, K-1) everywhere; all other samples copy founders 0..K-2.
        pairs[0, :, 0] = 0
        pairs[0, :, 1] = k - 1
        for s in range(1, samples):
            a = s % (k - 1)
            b_f = (s + 1) % (k - 1)
            pairs[s, :, 0] = a
            pairs[s, :, 1] = b_f
    elif mode == "ibd":
        for s in range(samples):
            a = s % k
            b_f = (s + 1) % k
            pairs[s, :, 0] = a
            pairs[s, :, 1] = b_f
    else:
        # Multi-carrier flanks on blocks 0..1 (samples 0..3) and blocks 8..9 (samples 0, 4..6), with sample 0
        # as the sole carrier across interior blocks 2..7; duplicated blocks 4..5 sit cleanly inside the stretch.
        pairs[0, :, 0] = 0
        pairs[0, :, 1] = k - 1
        for s in range(1, 4):
            pairs[s, :, 0] = s % (k - 1)
            pairs[s, :2, 1] = k - 1
            pairs[s, 2:, 1] = (s + 1) % (k - 1)
        for s in range(4, 7):
            pairs[s, :, 0] = s % (k - 1)
            pairs[s, :8, 1] = (s + 1) % (k - 1)
            pairs[s, 8:, 1] = k - 1
        for s in range(7, samples):
            pairs[s, :, 0] = s % (k - 1)
            pairs[s, :, 1] = (s + 1) % (k - 1)

    dosage = np.zeros((samples, total_sites), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(samples):
            f1, f2 = int(pairs[s, b, 0]), int(pairs[s, b, 1])
            dosage[s, lo:hi] = h_true[f1, lo:hi] + h_true[f2, lo:hi]

    if mode == "deletion_shadow":
        # Sample 0 has hemizygous deletion of founder K-1 on block 4: reads reflect only partner founder 0.
        lo, hi = int(starts[4]), int(stops[4])
        dosage[0, lo:hi] = 2 * h_true[0, lo:hi]

    gl, obs, cohort = _gl_from_dosage(rng, dosage)

    h_inf = h_true.copy()
    mult = np.ones((k, blocks), dtype=np.int64)
    if mode in ("single_carrier", "foreign_single"):
        # Assembly duplicated founder 1 into founder K-1 on blocks 4..5 (or only block 4 if frontier_mult1).
        h_inf[k - 1, starts[4] : stops[4]] = h_true[1, starts[4] : stops[4]]
        mult[1, 4] = 2
        mult[k - 1, 4] = 2
        if frontier_mult1:
            # Block 5 has a wrong chimeric mult == 1 row (complement of true founder K-1).
            h_inf[k - 1, starts[5] : stops[5]] = 1 - h_true[k - 1, starts[5] : stops[5]]
        else:
            h_inf[k - 1, starts[5] : stops[5]] = h_true[1, starts[5] : stops[5]]
            mult[1, 5] = 2
            mult[k - 1, 5] = 2
    elif mode == "deletion_shadow":
        # Founder K-1 duplicated founder 1 on block 4 (distinct from partner founder 0).
        h_inf[k - 1, starts[4] : stops[4]] = h_true[1, starts[4] : stops[4]]
        mult[1, 4] = 2
        mult[k - 1, 4] = 2
    elif mode == "ibd":
        mult[k - 2, 4:6] = 2
        mult[k - 1, 4:6] = 2

    return dict(
        h_true=h_true,
        h_inf=h_inf,
        h_rel=h_inf.copy(),
        mult=mult,
        gl=gl,
        obs=obs,
        cohort=cohort,
        starts=starts,
        stops=stops,
        intervals=intervals,
    )


def test_code2_emission_kernel_matches_dummy_uncalled_row():
    """Single-pass _emission_grid_with_code2 equals _emission_grid augmented with an all-(-1) row."""
    fx = _build_stretch_fixture(seed=43800)
    h_inf, gl, obs, cohort, starts, stops = fx["h_inf"], fx["gl"], fx["obs"], fx["cohort"], fx["starts"], fx["stops"]
    k, length = h_inf.shape

    em_full, em_unc, em_self_c2 = _emission_grid_with_code2(h_inf, gl, obs, cohort, starts, stops)
    h_aug = np.vstack([h_inf, np.full((1, length), -1, dtype=np.int8)])
    em_aug, bg = _emission_grid(h_aug, gl, obs, cohort, starts, stops)
    idx_real = list(range(k)) + [k + 1]
    ref_full = em_aug[:, :, idx_real, :][:, :, :, idx_real]
    ref_unc = em_aug[:, :, k, idx_real]
    tot = np.maximum(gl.sum(axis=2, keepdims=True), 1e-300)
    gn = gl / tot
    site_s12 = np.where(obs, np.log(np.maximum((1.0 - bg)[None, :] * gn[:, :, 0] + bg[None, :] * gn[:, :, 2], 1e-300)), 0.0)
    ref_self = np.stack([site_s12[:, int(lo) : int(hi)].sum(axis=1) for lo, hi in zip(starts, stops, strict=True)], axis=1)

    # Identical formulas accumulated in the same site order; allow ULP rounding from FMA/reductions.
    assert_allclose(em_full, ref_full, rtol=1e-9, atol=1e-10)
    assert_allclose(em_unc, ref_unc, rtol=1e-9, atol=1e-10)
    assert_allclose(em_self_c2, ref_self, rtol=1e-9, atol=1e-10)


def test_single_carrier_stretch_unmasked_and_recovered_including_frontier_expansion():
    """Duplicated 1-carrier blocks and adjacent wrong mult==1 frontier blocks unmask and recover accurately."""
    for frontier in (False, True):
        fx = _build_stretch_fixture(seed=43801, mode="single_carrier", frontier_mult1=frontier)
        res = gap_refit_component(
            fx["h_inf"],
            fx["h_rel"],
            fx["mult"],
            fx["gl"],
            fx["obs"],
            fx["cohort"],
            fx["starts"],
            fx["stops"],
            fx["intervals"],
            COPYING_RATE,
            0.01,
        )
        expected_unmasked = np.zeros_like(res.unmasked)
        expected_unmasked[3, 4:6] = True
        assert_array_equal(res.unmasked, expected_unmasked)
        assert_array_equal(res.nondrop_passed, expected_unmasked)
        assert np.all(res.nondrop_llr[3, 4:6] > 0.0)

        for b in (4, 5):
            lo, hi = int(fx["starts"][b]), int(fx["stops"][b])
            called = res.calls[3, lo:hi] >= 0
            assert int(called.sum()) >= 28  # >= 78% of 36 sites at 12x depth
            assert int(np.count_nonzero(called & (res.calls[3, lo:hi] != fx["h_true"][3, lo:hi]))) == 0
        # All non-unmasked cells stay exactly unchanged.
        for r in range(4):
            for b in range(10):
                if not expected_unmasked[r, b]:
                    lo, hi = int(fx["starts"][b]), int(fx["stops"][b])
                    assert_array_equal(res.calls[r, lo:hi], fx["h_rel"][r, lo:hi])


def test_deletion_shadow_block_is_withheld_not_called():
    """A hemizygous deletion shadow has non_drop <= 0 and releases zero false 1-carrier alleles."""
    fx = _build_stretch_fixture(seed=43802, mode="deletion_shadow")
    res = gap_refit_component(
        fx["h_inf"],
        fx["h_rel"],
        fx["mult"],
        fx["gl"],
        fx["obs"],
        fx["cohort"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        0.01,
    )
    assert bool(res.unmasked[3, 4])
    assert not bool(res.nondrop_passed[3, 4])
    assert res.nondrop_llr[3, 4] <= 0.0
    lo, hi = int(fx["starts"][4]), int(fx["stops"][4])
    assert_array_equal(res.calls[3, lo:hi], np.full(hi - lo, -1, dtype=np.int8))
    assert int(res.called_counts[3, 4]) == 0


def test_genuine_multi_carrier_ibd_blocks_are_untouched():
    """True IBD blocks carried by multiple samples restore in Iteration 1 with zero unmasking."""
    fx = _build_stretch_fixture(seed=43803, mode="ibd")
    res = gap_refit_component(
        fx["h_inf"],
        fx["h_rel"],
        fx["mult"],
        fx["gl"],
        fx["obs"],
        fx["cohort"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        0.01,
    )
    assert not np.any(res.unmasked)
    assert not np.any(res.nondrop_passed)
    assert_array_equal(res.calls, fx["h_rel"])


def test_foreign_single_carrier_without_multicarrier_flank_is_not_unmasked():
    """A 1-sample haplotype lacking any multi-carrier flank fails the established gate and stays untouched."""
    fx = _build_stretch_fixture(seed=43804, mode="foreign_single")
    res = gap_refit_component(
        fx["h_inf"],
        fx["h_rel"],
        fx["mult"],
        fx["gl"],
        fx["obs"],
        fx["cohort"],
        fx["starts"],
        fx["stops"],
        fx["intervals"],
        COPYING_RATE,
        0.01,
    )
    assert not np.any(res.unmasked)
    assert not np.any(res.nondrop_passed)
    assert_array_equal(res.calls, fx["h_rel"])


def test_ref_alt_swap_equivariance_and_row_permutation_invariance():
    """Exact 0/1 REF/ALT swap equivariance and founder-row permutation invariance."""
    fx = _build_stretch_fixture(seed=43805, mode="single_carrier")
    params = GapRefitParameters()

    base_u = cavity_zipper_unmask(
        fx["h_inf"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01, params,
    )
    base = gap_refit_component(
        fx["h_inf"], fx["h_rel"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01, params,
    )

    # 1. Direct 0/1 REF/ALT swap of inputs.
    swap_h_inf = complement_calls(fx["h_inf"])
    swap_h_rel = complement_calls(fx["h_rel"])
    swap_gl = np.ascontiguousarray(fx["gl"][..., ::-1])
    swap_coh = np.ascontiguousarray(fx["cohort"][..., ::-1])

    swap_u = cavity_zipper_unmask(
        swap_h_inf, fx["mult"], swap_gl, fx["obs"], swap_coh,
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01, params,
    )
    swap = gap_refit_component(
        swap_h_inf, swap_h_rel, fx["mult"], swap_gl, fx["obs"], swap_coh,
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01, params,
    )
    assert_array_equal(swap.unmasked, base.unmasked)
    assert_array_equal(swap.nondrop_passed, base.nondrop_passed)
    assert_array_equal(complement_calls(swap.calls), base.calls)
    # Continuous quantities agree well below any meaningful scale (AGENTS.md §2.6).
    assert_allclose(swap_u.cavity, base_u.cavity, rtol=1e-9, atol=1e-10)
    assert_allclose(swap.delta_own, base.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(swap.carrier_mass, base.carrier_mass, rtol=1e-9, atol=1e-10)
    assert_allclose(swap.nondrop_llr, base.nondrop_llr, rtol=1e-9, atol=1e-10)
    assert_allclose(1.0 - swap.posterior_alt, base.posterior_alt, rtol=1e-9, atol=1e-10)

    # 2. search_alleles_reversed=True on swapped inputs matches unswapped calls identically.
    rev = gap_refit_component(
        fx["h_inf"], fx["h_rel"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01, params,
        search_alleles_reversed=True,
    )
    assert_array_equal(rev.unmasked, base.unmasked)
    assert_array_equal(rev.nondrop_passed, base.nondrop_passed)
    assert_array_equal(rev.calls, base.calls)

    # 3. Row-permutation invariance.
    perm = np.array([2, 0, 3, 1], dtype=np.int64)
    inv_perm = np.argsort(perm)
    perm_res = gap_refit_component(
        fx["h_inf"][perm], fx["h_rel"][perm], fx["mult"][perm], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01, params,
    )
    assert_array_equal(perm_res.unmasked[inv_perm], base.unmasked)
    assert_array_equal(perm_res.nondrop_passed[inv_perm], base.nondrop_passed)
    assert_array_equal(perm_res.calls[inv_perm], base.calls)
    assert_allclose(perm_res.delta_own[inv_perm], base.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(perm_res.carrier_mass[inv_perm], base.carrier_mass, rtol=1e-9, atol=1e-10)
    assert_allclose(perm_res.nondrop_llr[inv_perm], base.nondrop_llr, rtol=1e-9, atol=1e-10)
    assert_allclose(perm_res.posterior_alt[inv_perm], base.posterior_alt, rtol=1e-9, atol=1e-10)


def test_k30_synthetic_scaling_and_no_small_k_caps():
    """K=30 synthetic component runs cleanly with O(N * B * (K+1)^2) memory and no small-K caps."""
    rng = np.random.default_rng(43830)
    k, blocks, sites_per_block, samples = 30, 3, 12, 64
    total_sites = blocks * sites_per_block
    starts = np.arange(0, total_sites, sites_per_block, dtype=np.int64)
    stops = starts + sites_per_block
    intervals = np.full(blocks - 1, 0.005, dtype=np.float64)

    h_true = rng.integers(0, 2, size=(k, total_sites), dtype=np.int8)
    # Give every founder a distinct tag on the first 6 sites of each block.
    for b in range(blocks):
        lo = int(starts[b])
        for f in range(k):
            h_true[f, lo : lo + 5] = (f >> np.arange(5)) & 1

    # 2 carriers per founder on flanks; founder 29 has 1 carrier (sample 0) on middle block 1.
    pairs = np.zeros((samples, blocks, 2), dtype=np.int64)
    for s in range(samples):
        a = s % k
        b_f = (s + 1) % k
        pairs[s, :, 0] = a
        pairs[s, :, 1] = b_f
    # Keep only sample 0 carrying founder 29 in block 1 (move any other carrier of 29 in block 1 to founder 0).
    pairs[0, :, 0] = 0
    pairs[0, :, 1] = 29
    for s in range(1, samples):
        for side in (0, 1):
            if pairs[s, 1, side] == 29:
                pairs[s, 1, side] = 1

    dosage = np.zeros((samples, total_sites), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(samples):
            dosage[s, lo:hi] = h_true[pairs[s, b, 0], lo:hi] + h_true[pairs[s, b, 1], lo:hi]
    gl, obs, cohort = _gl_from_dosage(rng, dosage, depth=14.0)

    h_inf = h_true.copy()
    h_inf[29, starts[1] : stops[1]] = h_true[2, starts[1] : stops[1]]
    mult = np.ones((k, blocks), dtype=np.int64)
    mult[2, 1] = 2
    mult[29, 1] = 2

    res = gap_refit_component(
        h_inf, h_inf.copy(), mult, gl, obs, cohort, starts, stops, intervals, COPYING_RATE, 0.01
    )
    assert res.unmasked.shape == (30, 3)
    assert res.calls.shape == (30, total_sites)
    assert bool(res.unmasked[29, 1])
    assert not bool(res.unmasked[2, 1])
    # Memory accounting scales at most quadratically in K+1 (4-D arrays of S x S states, never cubic in K).
    b10 = cavity_workspace_bytes(200, 10000, 100, 10, threads=4)
    b30 = cavity_workspace_bytes(200, 10000, 100, 30, threads=4)
    assert b30 < 10 * b10


def test_stage_gap_refit_appends_exchange_rows_rebinds_alternatives_and_roundtrips():
    """stages.assembly.gap_refit wires onto assembly/final, rebinds equal-F families (with tail_origin),
    round-trips through encode_product/decode_product, and binds code_dependency_identity."""
    fx = _build_stretch_fixture(seed=43806, mode="single_carrier")
    k, blocks = 4, 10
    starts, stops = fx["starts"], fx["stops"]
    positions = np.arange(1000, 1000 + fx["h_inf"].shape[1] * 100, 100, dtype=np.int64)
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=10.0)

    # Build PreparedPanels where blocks 4 and 5 have 3 rows (founder 3 duplicates row 1) and block 7 has a 5th row
    # to construct a realistic same_k_equal_F alternative on founder 0 at block 7.
    prepared: list[PreparedPanel] = []
    comp_rows = np.zeros((k, blocks), dtype=np.int32)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        if b in (4, 5):
            rows_arr = fx["h_inf"][:3, lo:hi].copy()
            comp_rows[:, b] = [0, 1, 2, 1]
        elif b == 7:
            alt_row0 = fx["h_inf"][0, lo:hi].copy()
            alt_row0[0] = 1 - alt_row0[0]
            rows_arr = np.vstack([fx["h_inf"][:, lo:hi], alt_row0[None, :]])
            comp_rows[:, b] = [0, 1, 2, 3]
        else:
            rows_arr = fx["h_inf"][:, lo:hi].copy()
            comp_rows[:, b] = [0, 1, 2, 3]
        prepared.append(
            PreparedPanel(
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(hi - lo, dtype=np.bool_),
                released=rows_arr,
                inference=rows_arr,
                alt_probability=np.where(rows_arr >= 0, rows_arr, 0.5).astype(np.float64),
                support=np.full(rows_arr.shape, 4.0, dtype=np.float64),
            )
        )

    assert_array_equal(component_multiplicity(comp_rows), fx["mult"])
    assert_array_equal(local_row_multiplicity(fx["h_inf"], starts, stops), fx["mult"])

    # Simulate a prior tail_exchange that fixed a swap of rows 0 and 1 from block 7 onward:
    # post_tail_rows matches the true genotypes, while entry_rows (in family["panels"]) held the pre-exchange swap.
    origin = np.tile(np.arange(k, dtype=np.int32)[:, None], (1, blocks))
    origin[[0, 1], 7:] = origin[[1, 0], 7:]
    post_tail_rows = comp_rows.copy()
    entry_rows = np.empty_like(post_tail_rows)
    entry_rows[origin, np.arange(blocks)] = post_tail_rows
    entry_alt = entry_rows.copy()
    entry_alt[1, 7] = 4  # genuine equal-F tie on entry row 1 (final row 0) at block 7
    family = ReleaseFamily.from_mapping(dict(start=0, stop=blocks, reason="same_k_equal_F", panels=(entry_rows, entry_alt)))
    comp = FounderComponent(0, blocks, post_tail_rows)

    exchange = empty_exchange((comp,))
    exchange["tail_origin"] = (origin,)
    gap_ev = GapEvidence(
        positions=positions,
        likelihoods=fx["gl"],
        observed=fx["obs"],
        loo_frequencies=fx["cohort"],
        outlier_rate=0.0,
        allele_misread=0.0,
        unknown_mass=0.01,
        redraw_rate=COPYING_RATE,
    )

    new_comps, new_exchange, new_alts = gap_refit_components(
        (comp,), prepared, exchange, (family,), gmap, gap_ev
    )
    assert new_exchange["report"]["gap_refit"]["unmasked_blocks"] == 2
    assert new_exchange["report"]["gap_refit"]["recovered_blocks"] == 2
    assert new_exchange["report"]["gap_refit"]["appended_rows"] == 2
    assert "tail_origin" in new_exchange

    # Round-trip through encode_product / decode_product and materialise_released.
    product = AssemblyProduct(new_comps, (), new_alts, apply_exchange(prepared, new_exchange), new_exchange)
    decoded = decode_product(encode_product(product), prepared=prepared)
    (mat,) = materialise_released(decoded.components, decoded.prepared)
    for b in (4, 5):
        lo, hi = int(starts[b]), int(stops[b])
        called = mat.released[3, lo:hi] >= 0
        assert int(called.sum()) >= 28
        assert int(np.count_nonzero(called & (mat.released[3, lo:hi] != fx["h_true"][3, lo:hi]))) == 0
    assert_array_equal(mat.inference, mat.released)

    # Verify release_founders resolves the rebound family with ZERO unverified correspondence records
    # while preserving the exact block-7 ambiguity mask on founder 0 (displayed as row 1 after tail swap)!
    axes = ReleaseAxes(mat.start, mat.stop, mat.rows, mat.atomic_offsets)
    src_comp, src_rows, src_orig = _tail_release_source(decoded.components[0], axes, decoded.exchange["tail_origin"][0], None)
    rel = release_founders(
        (axes,),
        ((mat.positions, mat.released),),
        decoded.release_alternatives,
        nominal_components=decoded.components,
        source_components=(src_comp,),
        source_rows=(src_rows,),
        source_origin=(src_orig,),
        prepared_alleles=tuple(p.released for p in decoded.prepared),
    )
    assert rel.assembly_continuation_unverified_records == 0
    assert rel.assembly_ambiguous_alleles == 1  # the single differing site on block 7

    # Verify code_dependency_identity automatically tracks the new modules for both assembly and selection.
    asm_mods = set(code_dependency_identity(("haplotype_reconstruction.stages.assembly.final",)).modules)
    sel_mods = set(code_dependency_identity(("haplotype_reconstruction.science.selection.context_refit",)).modules)
    for required in (
        "haplotype_reconstruction.science.assembly.alleles.cavity",
        "haplotype_reconstruction.science.assembly.alleles.gap_refit",
    ):
        assert required in asm_mods
        assert required in sel_mods
    assert "haplotype_reconstruction.stages.assembly.gap_refit" in asm_mods


def _prepared_from_stretch_fixture(fx, *, extra_row_block: int | None = None, extra_row_all: bool = False):
    """Build PreparedPanels, component rows, positions and genetic map from a stretch fixture."""
    k, blocks = fx["h_inf"].shape[0], len(fx["starts"])
    starts, stops = fx["starts"], fx["stops"]
    positions = np.arange(1000, 1000 + fx["h_inf"].shape[1] * 100, 100, dtype=np.int64)
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=10.0)
    prepared: list[PreparedPanel] = []
    comp_rows = np.zeros((k, blocks), dtype=np.int32)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        if b in (4, 5):
            rows_arr = fx["h_inf"][:3, lo:hi].copy()
            comp_rows[:, b] = [0, 1, 2, 1]
        else:
            rows_arr = fx["h_inf"][:, lo:hi].copy()
            comp_rows[:, b] = [0, 1, 2, 3]
        if extra_row_all or extra_row_block == b:
            extra = (1 - fx["h_inf"][0, lo:hi])[None, :].astype(np.int8)
            rows_arr = np.vstack([rows_arr, extra])
        prepared.append(
            PreparedPanel(
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(hi - lo, dtype=np.bool_),
                released=rows_arr,
                inference=rows_arr,
                alt_probability=np.where(rows_arr >= 0, rows_arr, 0.5).astype(np.float64),
                support=np.full(rows_arr.shape, 4.0, dtype=np.float64),
            )
        )
    return prepared, comp_rows, positions, gmap


def test_rebind_release_alternatives_continuity_cut_unequal_k_and_unrebindable_fallback():
    """BLOCKER-1 regression: continuity-cut families and unequal-K families rebind without fabricating
    spurious ALLELE_CONTENT_AMBIGUITY or wiping innocent partners; unrebindable families stay unmodified."""
    fx = _build_stretch_fixture(seed=43821, mode="single_carrier")
    prepared, comp_rows, positions, gmap = _prepared_from_stretch_fixture(fx, extra_row_all=True)
    blocks = len(fx["starts"])
    comp = FounderComponent(0, blocks, comp_rows)
    gap_ev = GapEvidence(
        positions=positions,
        likelihoods=fx["gl"],
        observed=fx["obs"],
        loo_frequencies=fx["cohort"],
        outlier_rate=0.0,
        allele_misread=0.0,
        unknown_mass=0.01,
        redraw_rate=COPYING_RATE,
    )

    # 1. Equal-K family with a continuity cut at block 7 involving the refitted founder (rows 0 & 3 swap at 7).
    alt_cut = comp_rows.copy()
    alt_cut[[0, 3], 7:] = alt_cut[[3, 0], 7:]
    assert continuity((comp_rows, alt_cut)) == ((7,), ((7, 7),), ())
    fam_cut = ReleaseFamily.from_mapping(dict(start=0, stop=blocks, reason="same_k_equal_F", panels=(comp_rows, alt_cut)))

    new_comps, new_ex, new_alts = gap_refit_components((comp,), prepared, None, (fam_cut,), gmap, gap_ev)
    assert continuity(new_alts[0]["panels"]) == ((7,), ((7, 7),), ())
    new_prep = apply_exchange(prepared, new_ex)
    (mat,) = materialise_released(new_comps, new_prep)
    axes = ReleaseAxes(mat.start, mat.stop, mat.rows, mat.atomic_offsets)
    rel_cut = release_founders(
        (axes,),
        ((mat.positions, mat.released),),
        new_alts,
        nominal_components=new_comps,
        prepared_alleles=tuple(p.released for p in new_prep),
    )
    assert rel_cut.assembly_continuation_unverified_records == 0
    assert rel_cut.assembly_ambiguous_alleles == 0
    assert rel_cut.founder_continuity_breaks == 1
    # Segment 0 (blocks 0..7) must keep both innocent founder 1 and recovered founder 3 intact on blocks 4..5.
    seg0 = rel_cut.segments[0]
    for b in (4, 5):
        lo, hi = int(fx["starts"][b]), int(fx["stops"][b])
        called_per_row = (seg0.calls[:, lo:hi] >= 0).sum(axis=1)
        assert int(np.count_nonzero(called_per_row >= 28)) == 4

    # 2. Unequal-K family (P_0 has K=4, P_1 has K=5 with extra 5th founder row).
    extra_row = np.array([p.rows - 1 for p in prepared], dtype=np.int32)
    alt_k5_full = np.vstack([comp_rows, extra_row[None, :]])
    # Also test a second K=5 alternative where founder 3 diverges at block 9 (segment-anchor rebinding).
    alt_k5_seg = alt_k5_full.copy()
    alt_k5_seg[3, 9] = extra_row[9]
    fam_uk = ReleaseFamily.from_mapping(
        dict(start=0, stop=blocks, reason="unequal_k_equal_F", panels=(comp_rows, alt_k5_full, alt_k5_seg))
    )
    new_comps_uk, new_ex_uk, new_alts_uk = gap_refit_components((comp,), prepared, None, (fam_uk,), gmap, gap_ev)
    new_prep_uk = apply_exchange(prepared, new_ex_uk)
    (mat_uk,) = materialise_released(new_comps_uk, new_prep_uk)
    axes_uk = ReleaseAxes(mat_uk.start, mat_uk.stop, mat_uk.rows, mat_uk.atomic_offsets)
    rel_uk = release_founders(
        (axes_uk,),
        ((mat_uk.positions, mat_uk.released),),
        new_alts_uk,
        nominal_components=new_comps_uk,
        prepared_alleles=tuple(p.released for p in new_prep_uk),
    )
    assert rel_uk.assembly_continuation_unverified_records == 0
    # Innocent founder 1 (and recovered founder 3) must NOT be wiped on blocks 4..5!
    for b in (4, 5):
        seg_b = rel_uk.segments[b]
        called_per_row = (seg_b.calls >= 0).sum(axis=1)
        assert int(np.count_nonzero(called_per_row >= 28)) == 4

    # 3. Unrebindable families: (a) sub-span duplicate ambiguity on [4, 6) and (b) K=3 alternative dropping founder 3.
    fam_subdup = ReleaseFamily.from_mapping(
        dict(start=4, stop=6, reason="same_k_equal_F", panels=(comp_rows[:, 4:6], comp_rows[:, 4:6]))
    )
    fam_k3 = ReleaseFamily.from_mapping(
        dict(start=0, stop=blocks, reason="unequal_k_equal_F", panels=(comp_rows, comp_rows[:3]))
    )
    new_comps_u, new_ex_u, new_alts_u = gap_refit_components((comp,), prepared, None, (fam_subdup, fam_k3), gmap, gap_ev)
    # Both families must remain byte-identical to their originals so release_founders emits UNRESOLVED_FINAL_CORRESPONDENCE.
    for orig, out_fam in zip((fam_subdup, fam_k3), new_alts_u, strict=True):
        assert len(out_fam["panels"]) == len(orig["panels"])
        for p_orig, p_out in zip(orig["panels"], out_fam["panels"], strict=True):
            assert_array_equal(p_out, p_orig)
    new_prep_u = apply_exchange(prepared, new_ex_u)
    (mat_u,) = materialise_released(new_comps_u, new_prep_u)
    axes_u = ReleaseAxes(mat_u.start, mat_u.stop, mat_u.rows, mat_u.atomic_offsets)
    rel_u = release_founders(
        (axes_u,),
        ((mat_u.positions, mat_u.released),),
        new_alts_u,
        nominal_components=new_comps_u,
        prepared_alleles=tuple(p.released for p in new_prep_u),
    )
    assert rel_u.assembly_continuation_unverified_records == 2
    assert rel_u.assembly_ambiguous_alleles == 0


def test_stage_gap_refit_none_cohort_with_outlier_rate_and_zero_samples():
    """MAJOR-2 and MAJOR-3 regressions: loo_frequencies=None with outlier_rate > 0 and N == 0 with team."""
    fx = _build_stretch_fixture(seed=43822, mode="single_carrier")
    prepared, comp_rows, positions, gmap = _prepared_from_stretch_fixture(fx)
    comp = FounderComponent(0, len(fx["starts"]), comp_rows)

    # 1. loo_frequencies=None with outlier_rate > 0 and allele_misread > 0 must materialise cohort_law cleanly.
    gap_ev_none = GapEvidence(
        positions=positions,
        likelihoods=fx["gl"],
        observed=fx["obs"],
        loo_frequencies=None,
        outlier_rate=0.02,
        allele_misread=0.005,
        unknown_mass=0.01,
        redraw_rate=COPYING_RATE,
    )
    _, ex_none, _ = gap_refit_components((comp,), prepared, None, (), gmap, gap_ev_none)
    rep_none = ex_none["report"]["gap_refit"]
    assert rep_none["unmasked_cells"] == 2
    assert rep_none["unmasked_blocks"] == 2
    assert rep_none["nondrop_passed_cells"] == 2
    assert rep_none["nondrop_passed_blocks"] == 2
    # outlier_rate=0.02 + allele_misread=0.005 on top of the 0.01 GL floor caps 1-carrier posteriors
    # below posterior_threshold=0.99, so both cells pass non-dropout while releasing 0 calls.
    assert rep_none["recovered_cells"] == 0
    assert rep_none["recovered_blocks"] == 0
    assert rep_none["called_alleles"] == 0
    assert rep_none["appended_rows"] == 2

    # 2. N == 0 samples with a team must short-circuit cleanly and never request 0 threads.
    class _GuardedTeam:
        cores = 4
        calls: list[int] = []

        def scope(self, threads: int):
            assert threads >= 1
            self.calls.append(threads)
            from contextlib import nullcontext

            return nullcontext()

    team = _GuardedTeam()
    gap_ev_zero = GapEvidence(
        positions=positions,
        likelihoods=np.empty((0, len(positions), 3), dtype=np.float64),
        observed=np.empty((0, len(positions)), dtype=np.bool_),
        loo_frequencies=None,
        outlier_rate=0.02,
        allele_misread=0.0,
        unknown_mass=0.01,
        redraw_rate=COPYING_RATE,
    )
    out_comps, ex_zero, _ = gap_refit_components((comp,), prepared, None, (), gmap, gap_ev_zero, team=team)
    rep_zero = ex_zero["report"]["gap_refit"]
    for key in (
        "unmasked_cells",
        "unmasked_blocks",
        "nondrop_passed_cells",
        "nondrop_passed_blocks",
        "recovered_cells",
        "recovered_blocks",
        "called_alleles",
        "appended_rows",
    ):
        assert rep_zero[key] == 0
    assert_array_equal(out_comps[0].rows, comp.rows)
    assert team.calls == []


def test_single_carrier_partner_tie_is_row_permutation_invariant_and_swap_equivariant():
    """MINOR-2 regression: exact partner cavity-weight ties evaluate conservatively across all tied partners."""
    k, length = 4, 12
    # Row 3 is unmasked; partners 0 and 1 tie identically in cavity weight for carrier sample 0.
    # Original row 3 = all 0; true refitted row 3 = all 1 (q = 0.999).
    # Partner 0 = all 0 -> sample genotype (0+1=1, HET vs orig 0+0=0 -> positive HET_over_HOM non_drop LLR).
    # Partner 1 = all 1 -> sample genotype (1+1=2, HOM vs orig 1+0=1 -> HOM_over_HET deletion shadow -> 0.0 LLR).
    h_inf_blk = np.zeros((k, length), dtype=np.int8)
    h_inf_blk[1, :] = 1
    h_inf_blk[2, :] = 0
    h_inf_blk[3, :] = 0
    unm_blk = np.array([False, False, False, True], dtype=np.bool_)
    # Sample 0 has strong HET genotype likelihoods (g=1) at every site -> positive LLR under partner 0,
    # while under partner 1 every site is HOM_over_HET (excluded by deletion-shadow filter -> LLR = 0.0).
    gl_blk = np.zeros((2, length, 3), dtype=np.float64)
    gl_blk[0, :, :] = [0.001, 0.998, 0.001]
    gl_blk[1, :, :] = [0.33, 0.34, 0.33]
    obs_blk = np.ones((2, length), dtype=np.bool_)
    cav_b = np.zeros((2, k + 1, k + 1), dtype=np.float64)
    cav_b[0, 3, 0] = 0.25
    cav_b[0, 0, 3] = 0.25  # w_rj[0] = 0.50
    cav_b[0, 3, 1] = 0.25
    cav_b[0, 1, 3] = 0.25  # w_rj[1] = 0.50 (exact tie with partner 0!)
    cav_b[1, 0, 1] = 1.0
    q_blk = np.full((k, length), 0.5, dtype=np.float64)
    q_blk[3, :] = 0.999
    shell_blk = np.zeros((k, length), dtype=np.float64)
    multi_blk = np.zeros(length, dtype=np.bool_)
    settings = SitePosteriorParameters().vector(False)

    calls0, passed0, nd0, cnt0 = single_carrier_block_calls(
        h_inf_blk, unm_blk, gl_blk, obs_blk, cav_b, q_blk, shell_blk, multi_blk, settings
    )
    assert not bool(passed0[3])
    assert nd0[3] == 0.0  # conservative minimum across tied partners (0.0 from partner 1 < positive from partner 0)
    assert int(cnt0[3]) == 0

    # Permute rows so partner 1 precedes partner 0: results must be strictly identical!
    perm = np.array([1, 0, 3, 2], dtype=np.int64)
    inv_perm = np.argsort(perm)
    cav_perm = cav_b[:, np.append(perm, k), :][:, :, np.append(perm, k)]
    calls_p, passed_p, nd_p, cnt_p = single_carrier_block_calls(
        h_inf_blk[perm], unm_blk[perm], gl_blk, obs_blk, cav_perm, q_blk[perm], shell_blk[perm], multi_blk, settings
    )
    assert_array_equal(passed_p[inv_perm], passed0)
    assert_array_equal(calls_p[inv_perm], calls0)
    assert_array_equal(cnt_p[inv_perm], cnt0)
    assert_allclose(nd_p[inv_perm], nd0, rtol=1e-9, atol=1e-10)

    # Exact 0/1 REF/ALT swap equivariance on the tied case.
    calls_s, passed_s, nd_s, cnt_s = single_carrier_block_calls(
        complement_calls(h_inf_blk), unm_blk, np.ascontiguousarray(gl_blk[..., ::-1]), obs_blk,
        cav_b, 1.0 - q_blk, shell_blk, multi_blk, settings,
    )
    assert_array_equal(passed_s, passed0)
    assert_array_equal(complement_calls(calls_s), calls0)
    assert_allclose(nd_s, nd0, rtol=1e-9, atol=1e-10)


def test_cavity_zipper_return_cavity_false_matches_true_at_max_iterations():
    """MINOR-3 regression: delta_own and carrier_mass match between return_cavity=False and True on early stop."""
    fx = _build_stretch_fixture(seed=43823, mode="single_carrier")
    params = GapRefitParameters(max_iterations=1)
    u_true = cavity_zipper_unmask(
        fx["h_inf"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01, params,
        return_cavity=True,
    )
    u_false = cavity_zipper_unmask(
        fx["h_inf"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01, params,
        return_cavity=False,
    )
    assert u_false.cavity is None and u_true.cavity is not None
    assert_array_equal(u_false.unmasked, u_true.unmasked)
    assert_allclose(u_false.delta_own, u_true.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(u_false.carrier_mass, u_true.carrier_mass, rtol=1e-9, atol=1e-10)


def test_sparse_wide_blocks_with_recombinants_never_runaway_unmask():
    """Sparse-block regression (~19 cM/block): minority within-block recombinant carriers must not
    outvote intact matching carriers via raw delta_own and cause runaway unmasking across mult==1 blocks,
    and the decision remains strictly 0/1 REF/ALT swap invariant."""
    rng = np.random.default_rng(43891)
    k, blocks, sites_per_block, samples = 4, 8, 80, 24
    total_sites = blocks * sites_per_block
    starts = np.arange(0, total_sites, sites_per_block, dtype=np.int64)
    stops = starts + sites_per_block
    # 19 cM between block centers (matching sparse suite designs), rate=2.0 -> rho_b ~ 0.316.
    intervals = np.full(blocks - 1, 0.19, dtype=np.float64)

    rho = block_recombination_probability(intervals, COPYING_RATE, blocks)
    assert rho.shape == (blocks,)
    assert np.all((rho > 0.30) & (rho < 0.35))
    # Zero-span and huge-span bounds: floor 1e-6, Haldane ceiling 0.5 (wide tolerance per AGENTS.md §2.6).
    assert_allclose(block_recombination_probability(np.zeros(3), COPYING_RATE, 4), 1e-6, rtol=1e-9, atol=1e-10)
    assert_allclose(block_recombination_probability(np.full(3, 5.0), COPYING_RATE, 4), 0.5, rtol=1e-9, atol=1e-10)

    h_true = rng.integers(0, 2, size=(k, total_sites), dtype=np.int8)
    # Block 4 is a genuine local IBD block shared by founders 2 and 3 (mult == 2).
    h_true[3, starts[4] : stops[4]] = h_true[2, starts[4] : stops[4]]

    # 14 intact carriers of founder 3 across all blocks (paired with founder 0 or 1), plus 6
    # within-block recombinant carriers who carry founder 3 on flanks (blocks 0..2, 6..7) and
    # recombine to founder 1 in the middle (blocks 3..5) so their raw delta_own is deeply negative.
    pairs = np.zeros((samples, blocks, 2), dtype=np.int64)
    for n in range(samples):
        if n < 14:
            pairs[n, :, 0] = n % 2
            pairs[n, :, 1] = 3
        elif n < 20:
            pairs[n, :, 0] = n % 2
            pairs[n, :, 1] = 3
            # Mid-block crossover inside blocks 3, 4, 5 to founder 1 (large negative emission mismatch).
            pairs[n, 3:6, 1] = 1
        else:
            pairs[n, :, 0] = 0
            pairs[n, :, 1] = 2

    dosage = np.zeros((samples, total_sites), dtype=np.int8)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for n in range(samples):
            a0, a1 = int(pairs[n, b, 0]), int(pairs[n, b, 1])
            if 14 <= n < 20 and 3 <= b <= 5:
                # Recombine inside block b: opposite haplotype across the entire interior block.
                dosage[n, lo:hi] = h_true[a0, lo:hi] + h_true[1, lo:hi]
            else:
                dosage[n, lo:hi] = h_true[a0, lo:hi] + h_true[a1, lo:hi]

    # Sharp read likelihoods (tiny outlier floor) so recombinant mismatches strongly dominate raw delta_own.
    reads = np.full(dosage.shape, 16, dtype=np.int64)
    err = 0.002
    p_alt = np.array([err, 0.5, 1.0 - err])
    alt = rng.binomial(reads, p_alt[dosage])
    logs = alt[..., None] * np.log(p_alt) + (reads - alt)[..., None] * np.log1p(-p_alt)
    logs -= logs.max(axis=2, keepdims=True)
    gl = np.exp(logs)
    gl /= gl.sum(axis=2, keepdims=True)
    gl = 0.999 * gl + 0.001 / 3.0
    obs = np.ones(dosage.shape, dtype=np.bool_)
    cohort = np.full((*dosage.shape, 2), 0.25, dtype=np.float64)

    mult = local_row_multiplicity(h_true, starts, stops)
    assert int(mult[3, 4]) == 2 and int(mult[2, 4]) == 2
    res = cavity_zipper_unmask(
        h_true, mult, gl, obs, cohort, starts, stops, intervals, COPYING_RATE, 0.01,
    )
    # Raw delta_own on the recombinant-affected blocks can be negative, yet delta_mix stays positive
    # so ZERO valid blocks (neither mult==2 IBD block 4 nor mult==1 neighbors 3, 5) are wiped!
    assert int(np.count_nonzero(res.unmasked)) == 0

    # Verify exact 0/1 REF/ALT swap invariance on the sparse wide-block case.
    res_swap = cavity_zipper_unmask(
        complement_calls(h_true),
        mult,
        np.ascontiguousarray(gl[..., ::-1]),
        obs,
        np.ascontiguousarray(cohort[..., ::-1]),
        starts,
        stops,
        intervals,
        COPYING_RATE,
        0.01,
    )
    assert_array_equal(res_swap.unmasked, res.unmasked)
    assert_allclose(res_swap.delta_own, res.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(res_swap.carrier_mass, res.carrier_mass, rtol=1e-9, atol=1e-10)


def test_carrier_weights_log_space_fallback_zero_cm_and_backward_only_underflow():
    """On a 0 cM map with 10,000-nat opposing emissions (including a backward-only underflow trap
    where every forward step stays normal), _carrier_weights_lanes falls back to exact log-space
    without losing raw emissions, matching the analytic cavity sum, finite, normalized, and valid slots."""
    n, bins, s = 3, 7, 4
    bg = 0.05
    rate = 2.0
    count_band = 1e-4
    intervals = np.zeros(bins - 1, dtype=np.float64)

    raw_l = np.full((n, bins, s, s), -10_000.0, dtype=np.float64)
    # Sample 0: opposing 10,000-nat blocks with two competitive bridge pairs so cavity is nontrivial.
    for b in (0, 1, 2):
        raw_l[0, b, 0, 1] = raw_l[0, b, 1, 0] = 0.0
        raw_l[0, b, 1, 2] = raw_l[0, b, 2, 1] = -3_000.0
        raw_l[0, b, 0, 2] = raw_l[0, b, 2, 0] = -3_000.25
    for b in (3, 4, 5):
        raw_l[0, b, 2, 3] = raw_l[0, b, 3, 2] = 0.0
        raw_l[0, b, 1, 2] = raw_l[0, b, 2, 1] = -3_000.0
        raw_l[0, b, 0, 2] = raw_l[0, b, 2, 0] = -2_999.75
    raw_l[0, 6, :, :] = -5.0
    raw_l[0, 6, 1, 2] = raw_l[0, 6, 2, 1] = -0.375
    raw_l[0, 6, 0, 2] = raw_l[0, 6, 2, 0] = -0.125

    # Sample 1: pure opposing 10,000-nat blocks with a background winner at full posterior.
    for b in range(3):
        raw_l[1, b, 0, 0] = 0.0
        raw_l[1, b, 3, 3] = -4_000.0
    for b in range(3, bins):
        raw_l[1, b, 1, 1] = 0.0
        raw_l[1, b, 3, 3] = -4_000.0

    # Sample 2: backward-only underflow trap (every linear forward step has total >= ~1e-196 > min_normal,
    # while backward beta underflows (2, 2) so predicted[2] * beta == 0.0).
    raw_l[2, 0, 0, 0] = 0.0
    raw_l[2, 0, 2, 2] = -450.0
    raw_l[2, 1, 0, 0] = -450.0
    raw_l[2, 1, 2, 2] = 0.0
    for b in range(2, bins):
        raw_l[2, b, 1, 1] = 0.0
        raw_l[2, b, 2, 2] = -450.0

    pi = np.full(s, (1.0 - bg) / (s - 1), dtype=np.float64)
    pi[-1] = bg
    log_pi_pair = np.log(pi)[:, None] + np.log(pi)[None, :]

    exact_cav = np.empty_like(raw_l)
    exact_slots = np.empty((n, bins), dtype=np.int8)
    for sample in range(n):
        tot_l = raw_l[sample].sum(axis=0)
        lp = log_pi_pair + tot_l
        lp -= lp.max()
        post = np.exp(lp)
        post /= post.sum()
        best = float(post.max())
        floor = best - count_band * best
        exp_slot = 2
        for i in range(s):
            for j in range(s):
                if post[i, j] >= floor:
                    exp_slot = min(exp_slot, (1 if i == s - 1 else 0) + (1 if j == s - 1 else 0))
        for b in range(bins):
            lc = log_pi_pair + (tot_l - raw_l[sample, b])
            lc -= lc.max()
            w = np.exp(lc)
            w /= w.sum()
            exact_cav[sample, b] = w
            exact_slots[sample, b] = exp_slot

    for readonly in (False, True):
        iv = intervals.copy()
        if readonly:
            iv.setflags(write=False)
        cav = raw_l.copy()
        slots = _carrier_weights_lanes(cav, iv, rate, bg, count_band, 2)
        assert np.all(np.isfinite(cav))
        assert_allclose(cav.sum(axis=(2, 3)), np.ones((n, bins)), rtol=1e-9, atol=1e-10)
        # Exact log-space cavity matches analytic sum (1e-9/1e-10 well above ~1e-12 float64 cancellation on 18k nats).
        assert_allclose(cav, exact_cav, rtol=1e-9, atol=1e-10)
        assert_array_equal(slots, exact_slots)
        assert np.all((slots >= 0) & (slots <= 2))


def test_carrier_weights_sub_underflow_r_mirror_and_pair_symmetry():
    """At r = 1e-200 (where r^2 underflows to exact 0.0 in float64) with 10,000-nat opposing emissions,
    _carrier_weights_lanes stays finite, normalized, chromosome-mirror symmetric, and bit-exact (i, j) symmetric."""
    n, bins, s = 2, 6, 4
    bg = 0.04
    rate = 1.0
    count_band = 1e-4
    intervals = np.full(bins - 1, 1e-200, dtype=np.float64)
    assert intervals[0] * intervals[0] == 0.0

    raw_l = np.full((n, bins, s, s), -10_000.0, dtype=np.float64)
    # Sample 0: opposing asymmetric schedule across bins so forward and backward differ nontrivially.
    for b in (0, 1):
        raw_l[0, b, 0, 1] = raw_l[0, b, 1, 0] = 0.0
        raw_l[0, b, 1, 2] = raw_l[0, b, 2, 1] = -2_500.0
    raw_l[0, 2, 0, 3] = raw_l[0, 2, 3, 0] = -10.0
    raw_l[0, 2, 1, 2] = raw_l[0, 2, 2, 1] = 0.0
    for b in (3, 4, 5):
        raw_l[0, b, 2, 3] = raw_l[0, b, 3, 2] = 0.0
        raw_l[0, b, 1, 2] = raw_l[0, b, 2, 1] = -2_400.0
    # Sample 1: two-homologue opposing switch requiring r^2 path (which underflows in linear space).
    for b in range(3):
        raw_l[1, b, 0, 0] = 0.0
    for b in range(3, bins):
        raw_l[1, b, 2, 2] = 0.0

    cav_fwd = raw_l.copy()
    slots_fwd = _carrier_weights_lanes(cav_fwd, intervals, rate, bg, count_band, 2)
    cav_rev = np.ascontiguousarray(raw_l[:, ::-1, :, :])
    slots_rev = _carrier_weights_lanes(cav_rev, np.ascontiguousarray(intervals[::-1]), rate, bg, count_band, 2)

    assert np.all(np.isfinite(cav_fwd)) and np.all(np.isfinite(cav_rev))
    assert_allclose(cav_fwd.sum(axis=(2, 3)), np.ones((n, bins)), rtol=1e-9, atol=1e-10)
    assert_allclose(cav_rev.sum(axis=(2, 3)), np.ones((n, bins)), rtol=1e-9, atol=1e-10)
    # Bit-exact by construction: _lse4_sym and row/col logsumexp are commutative in (i, j).
    assert_array_equal(cav_fwd, np.swapaxes(cav_fwd, 2, 3))
    assert_array_equal(cav_rev, np.swapaxes(cav_rev, 2, 3))
    # Exact reversibility of the redraw Markov chain under chromosome mirror.
    assert_allclose(cav_rev[:, ::-1], cav_fwd, rtol=1e-9, atol=1e-10)
    assert_array_equal(slots_rev[:, ::-1], slots_fwd)
    assert np.all((slots_fwd >= 0) & (slots_fwd <= 2))


def test_cavity_zipper_unmask_zero_cm_strong_opposing_emissions_finite_and_swap_equivariant():
    """End-to-end cavity_zipper_unmask on a flat 0 cM component with >1,500-nat opposing emissions
    produces strictly finite outputs and exact 0/1 REF/ALT swap equivariance."""
    rng = np.random.default_rng(44099)
    k, blocks, sites_per_block, samples = 4, 6, 120, 12
    total_sites = blocks * sites_per_block
    starts = np.arange(0, total_sites, sites_per_block, dtype=np.int64)
    stops = starts + sites_per_block
    intervals = np.zeros(blocks - 1, dtype=np.float64)
    site_morgans = np.zeros(total_sites, dtype=np.float64)

    h_true = rng.integers(0, 2, size=(k, total_sites), dtype=np.int8)
    for b in range(blocks):
        lo = int(starts[b])
        for f in range(k):
            h_true[f, lo : lo + 4] = (f >> np.arange(4)) & 1

    # Samples 0..2 carry (0, 3) on blocks 0..2 and opposing (1, 2) on blocks 3..5 so 0 cM linear
    # forward-backward underflows on strong emissions; remaining samples copy clean founder pairs.
    dosage = np.zeros((samples, total_sites), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(samples):
            if s < 3:
                f1, f2 = (0, 3) if b < 3 else (1, 2)
            else:
                f1, f2 = s % k, (s + 1) % k
            dosage[s, lo:hi] = h_true[f1, lo:hi] + h_true[f2, lo:hi]

    # Sharp GLs (~15+ nats per site mismatch -> >1,800 nats per 120-site block).
    gl = np.full((samples, total_sites, 3), 1e-8, dtype=np.float64)
    for g in (0, 1, 2):
        gl[:, :, g] = np.where(dosage == g, 1.0 - 2e-8, 1e-8)
    obs = np.ones((samples, total_sites), dtype=np.bool_)
    cohort = np.full((samples, total_sites, 2), 0.25, dtype=np.float64)

    h_inf = h_true.copy()
    h_inf[3, starts[2] : stops[2]] = h_true[1, starts[2] : stops[2]]
    mult = np.ones((k, blocks), dtype=np.int64)
    mult[1, 2] = 2
    mult[3, 2] = 2

    res = cavity_zipper_unmask(
        h_inf, mult, gl, obs, cohort, starts, stops, intervals, COPYING_RATE, 0.01, site_morgans=site_morgans
    )
    assert res.cavity is not None and res.slots is not None
    assert np.all(np.isfinite(res.cavity))
    assert np.all(np.isfinite(res.delta_own))
    assert np.all(np.isfinite(res.carrier_mass))
    assert_allclose(res.cavity.sum(axis=(2, 3)), 1.0, rtol=1e-9, atol=1e-10)
    assert np.all((res.slots >= 0) & (res.slots <= 2))

    res_sw = cavity_zipper_unmask(
        complement_calls(h_inf),
        mult,
        np.ascontiguousarray(gl[..., ::-1]),
        obs,
        np.ascontiguousarray(cohort[..., ::-1]),
        starts,
        stops,
        intervals,
        COPYING_RATE,
        0.01,
        site_morgans=site_morgans,
    )
    assert res_sw.cavity is not None and res_sw.slots is not None
    assert_array_equal(res_sw.unmasked, res.unmasked)
    assert_array_equal(res_sw.slots, res.slots)
    assert_allclose(res_sw.cavity, res.cavity, rtol=1e-9, atol=1e-10)
    assert_allclose(res_sw.delta_own, res.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(res_sw.carrier_mass, res.carrier_mass, rtol=1e-9, atol=1e-10)


def test_carrier_weights_silent_individual_state_underflow_regression_and_normal_bit_identity():
    """Adversarial blocker regression: on 0 cM or tiny-r edges where a competing state drops
    -400 + -400 = -800 nats (silent float64 underflow to 0.0) while the losing state drops
    -500 + -500 in steps that each keep total > _MIN_NORMAL, _carrier_weights_lanes must route
    directly to exact log-space rather than returning inverted cavity weights and slots.
    On normal maps (has_tiny_edge=False), the linear fast path remains bit-identical."""
    bins, s = 5, 4
    count_band = 1e-4

    cases = [
        # (bg, drop_00_per_bin, expected_w00_bin4)
        (0.05, -500.0, ((0.95 / 3.0) / 0.05) ** 2 * np.exp(-200.0)),  # ~5.55e-86 vs 1.0
        (0.04, -450.0, ((0.96 / 3.0) / 0.04) ** 2 * np.exp(-100.0)),  # ~2.38e-42 vs 1.0
    ]
    for bg, drop_00, expected_w00 in cases:
        raw_l = np.full((1, bins, s, s), -10_000.0, dtype=np.float64)
        # Bins 0, 1: (0,0)=0, (3,3)=-400 -> (3,3) sum = -800 (underflows linear x to 0.0 after bin 1).
        raw_l[0, 0, 0, 0] = 0.0
        raw_l[0, 0, 3, 3] = -400.0
        raw_l[0, 1, 0, 0] = 0.0
        raw_l[0, 1, 3, 3] = -400.0
        # Bins 2, 3: (0,0)=drop_00, (3,3)=0 -> each step keeps linear total ~ exp(drop_00) >> _MIN_NORMAL!
        raw_l[0, 2, 0, 0] = drop_00
        raw_l[0, 2, 3, 3] = 0.0
        raw_l[0, 3, 0, 0] = drop_00
        raw_l[0, 3, 3, 3] = 0.0
        # Bin 4: neutral tie (0,0)=0, (3,3)=0 so cavity at bin 4 exposes exact full-sum ratio.
        raw_l[0, 4, 0, 0] = 0.0
        raw_l[0, 4, 3, 3] = 0.0

        for edge_u in (0.0, 1e-200):
            intervals = np.full(bins - 1, edge_u, dtype=np.float64)
            cav = raw_l.copy()
            slots = _carrier_weights_lanes(cav, intervals, 1.0, bg, count_band, 1)
            assert np.all(np.isfinite(cav))
            assert_allclose(cav.sum(axis=(2, 3)), np.ones((1, bins)), rtol=1e-9, atol=1e-10)
            # Bin 4 cavity must give (3,3) weight ~1.0 and (0,0) weight expected_w00 (NEVER inverted 1.0 vs 0.0!).
            assert_allclose(cav[0, 4, 3, 3], 1.0, rtol=1e-9, atol=1e-10)
            assert_allclose(cav[0, 4, 0, 0], expected_w00, rtol=1e-9, atol=0.0)
            # Full posterior favors (3,3) by >= +96 nats -> all 5 bins must report 2 background copies!
            assert_array_equal(slots[0], np.full(bins, 2, dtype=np.int8))

    # Normal WGS map (has_tiny_edge=False): verify linear fast path stays bit-identical to pure linear pass.
    rng = np.random.default_rng(44088)
    raw_norm = rng.uniform(-12.0, 0.0, size=(3, 6, s, s))
    raw_norm = 0.5 * (raw_norm + np.swapaxes(raw_norm, 2, 3))
    iv_norm = np.full(5, 0.005, dtype=np.float64)
    bg_norm = 0.05
    rate_norm = 2.0
    cav_got = raw_norm.copy()
    slots_got = _carrier_weights_lanes(cav_got, iv_norm, rate_norm, bg_norm, count_band, 1)

    # Independent pure-linear reference using the exact linear recurrence.
    from haplotype_reconstruction.science.assembly.alleles.cavity import _redraw_backward, _redraw_forward

    pi = np.full(s, (1.0 - bg_norm) / (s - 1), dtype=np.float64)
    pi[-1] = bg_norm
    ref_cav = np.empty_like(raw_norm)
    ref_slots = np.empty((3, 6), dtype=np.int8)
    for sample in range(3):
        pred = np.empty((6, s, s), dtype=np.float64)
        e_list = np.empty((6, s, s), dtype=np.float64)
        x = np.outer(pi, pi)
        for b in range(6):
            if b:
                x = _redraw_forward(x, pi, -np.expm1(-(rate_norm * iv_norm[b - 1])))
            pred[b] = x
            e_list[b] = np.exp(raw_norm[sample, b] - np.max(raw_norm[sample, b]))
            x = x * e_list[b]
            x /= x.sum()
        beta = np.ones((s, s), dtype=np.float64)
        for b in range(5, -1, -1):
            w = pred[b] * beta
            w /= w.sum()
            ref_cav[sample, b] = w
            post = w * e_list[b]
            post /= post.sum()
            best = float(post.max())
            floor = best - count_band * best
            cnt = 2
            for i in range(s):
                for j in range(s):
                    if post[i, j] >= floor:
                        cnt = min(cnt, (1 if i == s - 1 else 0) + (1 if j == s - 1 else 0))
            ref_slots[sample, b] = cnt
            if b:
                beta = _redraw_backward(beta * e_list[b], pi, -np.expm1(-(rate_norm * iv_norm[b - 1])))
                beta /= beta.sum()
    # Numba LLVM vs NumPy pairwise sum agree to ~1 ULP (observed <= 2e-16); 1e-9/1e-10 per AGENTS.md §2.6.
    assert_allclose(cav_got, ref_cav, rtol=1e-9, atol=1e-10)
    assert_array_equal(slots_got, ref_slots)


def test_p3_gap_refit_buffer_ownership_immutability_and_readonly_views():
    """P3: gap_refit_component reuses owned C float64 buffers in place (including search_alleles_reversed=True)
    while never mutating borrowed buffers, read-only arrays, or array views; stages.assembly.gap_refit fills
    float32 cohort laws directly via np.take without mutating GapEvidence."""
    fx = _build_stretch_fixture(seed=44101, mode="single_carrier")
    # Mark a few cells unobserved and use an asymmetric cohort law so in-place mutation vs preservation is unmistakable.
    obs = fx["obs"].copy()
    obs[0, 3] = False
    gl_src = fx["gl"].copy()
    gl_src[0, 3] = [0.80, 0.15, 0.05]
    coh_src = np.empty_like(fx["cohort"])
    coh_src[..., 0] = 0.40
    coh_src[..., 1] = 0.10

    for rev in (False, True):
        # 1. Default owns=False: caller's gl and cohort remain untouched (exact copy invariant by construction).
        gl_borrow = gl_src.copy()
        coh_borrow = coh_src.copy()
        base = gap_refit_component(
            fx["h_inf"], fx["h_rel"], fx["mult"], gl_borrow, obs, coh_borrow,
            fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01,
            search_alleles_reversed=rev,
        )
        assert_array_equal(gl_borrow, gl_src)
        assert_array_equal(coh_borrow, coh_src)

        # 2. owns=True with independent C float64 buffers (base is None): exact same outputs, mutated in place.
        gl_own = gl_src.copy()
        coh_own = coh_src.copy()
        assert gl_own.base is None and coh_own.base is None
        res_own = gap_refit_component(
            fx["h_inf"], fx["h_rel"], fx["mult"], gl_own, obs, coh_own,
            fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01,
            search_alleles_reversed=rev, owns_gl=True, owns_cohort=True,
        )
        assert_array_equal(res_own.unmasked, base.unmasked)
        assert_array_equal(res_own.nondrop_passed, base.nondrop_passed)
        assert_array_equal(res_own.calls, base.calls)
        assert_array_equal(res_own.called_counts, base.called_counts)
        assert_allclose(res_own.posterior_alt, base.posterior_alt, rtol=1e-9, atol=1e-10)
        assert_allclose(gl_own[0, 3], [1.0 / 3.0] * 3, rtol=1e-9, atol=1e-10)
        if rev:
            # In-place last-axis reversal confirmed on the owned buffers.
            assert_array_equal(coh_own[..., 0], coh_src[..., 1])
            assert_array_equal(coh_own[..., 1], coh_src[..., 0])

        # 3. owns=True with read-only arrays: must NOT raise or mutate.
        gl_ro = gl_src.copy()
        coh_ro = coh_src.copy()
        obs_ro = obs.copy()
        gl_ro.flags.writeable = False
        coh_ro.flags.writeable = False
        obs_ro.flags.writeable = False
        res_ro = gap_refit_component(
            fx["h_inf"], fx["h_rel"], fx["mult"], gl_ro, obs_ro, coh_ro,
            fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01,
            search_alleles_reversed=rev, owns_gl=True, owns_cohort=True,
        )
        assert_array_equal(res_ro.calls, base.calls)
        assert_array_equal(gl_ro, gl_src)
        assert_array_equal(coh_ro, coh_src)

        # 4. owns=True with views (base is not None): must NOT mutate view or parent!
        gl_parent = np.zeros((gl_src.shape[0] + 1, gl_src.shape[1], 3), dtype=np.float64)
        gl_parent[:-1] = gl_src
        gl_view = gl_parent[:-1]
        coh_parent = np.zeros((coh_src.shape[0] + 1, coh_src.shape[1], 2), dtype=np.float64)
        coh_parent[:-1] = coh_src
        coh_view = coh_parent[:-1]
        assert gl_view.base is gl_parent and coh_view.base is coh_parent
        res_view = gap_refit_component(
            fx["h_inf"], fx["h_rel"], fx["mult"], gl_view, obs, coh_view,
            fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01,
            search_alleles_reversed=rev, owns_gl=True, owns_cohort=True,
        )
        assert_array_equal(res_view.calls, base.calls)
        assert_array_equal(gl_view, gl_src)
        assert_array_equal(coh_view, coh_src)

    # 5. stages.assembly.gap_refit with float32 loo_frequencies + search_alleles_reversed=True preserves GapEvidence.
    prepared, comp_rows, positions, gmap = _prepared_from_stretch_fixture(fx)
    comp = FounderComponent(0, len(fx["starts"]), comp_rows)
    coh_f32 = coh_src.astype(np.float32)
    coh_f32.flags.writeable = False
    gl_ev = gl_src.copy()
    gap_ev = GapEvidence(
        positions=positions,
        likelihoods=gl_ev,
        observed=obs,
        loo_frequencies=coh_f32,
        outlier_rate=0.0,
        allele_misread=0.0,
        unknown_mass=0.01,
        redraw_rate=COPYING_RATE,
        search_alleles_reversed=True,
    )
    _, ex_f32, _ = gap_refit_components((comp,), prepared, None, (), gmap, gap_ev)
    assert_array_equal(gl_ev, gl_src)
    assert_array_equal(coh_f32, coh_src.astype(np.float32))
    assert ex_f32["report"]["gap_refit"]["recovered_blocks"] == 2
    assert ex_f32["report"]["gap_refit"]["recovered_cells"] == 2


def _build_two_founder_same_block_fixture(seed: int = 44102):
    """Build a K=5, B=10 component where founders 3 and 4 BOTH duplicate founder 1 on block 4 only,
    each carried by a distinct sole carrier on interior blocks 2..7 with multi-carrier flanks on 0..1 and 8..9."""
    rng = np.random.default_rng(seed)
    k, blocks, sites_per_block, samples = 5, 10, 36, 20
    total_sites = blocks * sites_per_block
    starts = np.arange(0, total_sites, sites_per_block, dtype=np.int64)
    stops = starts + sites_per_block
    intervals = np.full(blocks - 1, 0.005, dtype=np.float64)

    h_true = rng.integers(0, 2, size=(k, total_sites), dtype=np.int8)
    for b in range(blocks):
        lo = int(starts[b])
        for f in range(k):
            h_true[f, lo : lo + 4] = (f >> np.arange(4)) & 1

    pairs = np.zeros((samples, blocks, 2), dtype=np.int64)
    # Sample 0: sole carrier of founder 3 across interior blocks 2..7 (paired with founder 0).
    pairs[0, :, 0] = 0
    pairs[0, :, 1] = 3
    # Sample 1: sole carrier of founder 4 across interior blocks 2..7 (paired with founder 2).
    pairs[1, :, 0] = 2
    pairs[1, :, 1] = 4
    # Multi-carrier flanks for founder 3 on blocks 0..1 and 8..9: samples 2..4
    for s in range(2, 5):
        pairs[s, :, 0] = s % 3
        pairs[s, :2, 1] = 3
        pairs[s, 2:8, 1] = (s + 1) % 3
        pairs[s, 8:, 1] = 3
    # Multi-carrier flanks for founder 4 on blocks 0..1 and 8..9: samples 5..7
    for s in range(5, 8):
        pairs[s, :, 0] = s % 3
        pairs[s, :2, 1] = 4
        pairs[s, 2:8, 1] = (s + 1) % 3
        pairs[s, 8:, 1] = 4
    # Remaining samples carry founders 0, 1, 2 across all blocks.
    for s in range(8, samples):
        pairs[s, :, 0] = s % 3
        pairs[s, :, 1] = (s + 1) % 3

    dosage = np.zeros((samples, total_sites), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(samples):
            dosage[s, lo:hi] = h_true[pairs[s, b, 0], lo:hi] + h_true[pairs[s, b, 1], lo:hi]
    gl, obs, cohort = _gl_from_dosage(rng, dosage, depth=14.0)

    h_inf = h_true.copy()
    lo4, hi4 = int(starts[4]), int(stops[4])
    # Both founder 3 and founder 4 duplicate founder 1 on block 4!
    h_inf[3, lo4:hi4] = h_true[1, lo4:hi4]
    h_inf[4, lo4:hi4] = h_true[1, lo4:hi4]
    mult = local_row_multiplicity(h_inf, starts, stops)
    assert int(mult[1, 4]) == 3 and int(mult[3, 4]) == 3 and int(mult[4, 4]) == 3
    return dict(
        h_true=h_true, h_inf=h_inf, h_rel=h_inf.copy(), mult=mult,
        gl=gl, obs=obs, cohort=cohort, starts=starts, stops=stops, intervals=intervals,
    )


def test_c14a_zero_call_nondrop_pass_and_multi_founder_same_block_reporting():
    """C14a: zero-call nondrop pass reports nondrop_passed=1/called=0/recovered=0, and two unmasked
    founders in the same block report cells=2, blocks=1 across science and stage reports."""
    # 1. Zero-call nondrop pass (posterior_threshold near 1.0 prevents site calls while nondrop_llr passes).
    fx1 = _build_stretch_fixture(seed=44103, mode="single_carrier")
    # Restrict duplication to block 4 only so we get an exact 1-cell / 1-block case.
    fx1["h_inf"][3, fx1["starts"][5] : fx1["stops"][5]] = fx1["h_true"][3, fx1["starts"][5] : fx1["stops"][5]]
    fx1["h_rel"] = fx1["h_inf"].copy()
    fx1["mult"] = local_row_multiplicity(fx1["h_inf"], fx1["starts"], fx1["stops"])
    strict_params = GapRefitParameters(posterior_threshold=0.999999999)
    res_zero = gap_refit_component(
        fx1["h_inf"], fx1["h_rel"], fx1["mult"], fx1["gl"], fx1["obs"], fx1["cohort"],
        fx1["starts"], fx1["stops"], fx1["intervals"], COPYING_RATE, 0.01, strict_params,
    )
    assert int(np.count_nonzero(res_zero.unmasked)) == 1
    assert int(np.count_nonzero(res_zero.nondrop_passed)) == 1
    assert int(res_zero.called_counts.sum()) == 0
    assert int(np.count_nonzero(res_zero.recovered)) == 0

    # Also verify early no-work dict has all 8 zero keys.
    positions1 = np.arange(1000, 1000 + fx1["h_inf"].shape[1] * 100, 100, dtype=np.int64)
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=10.0)
    prep_nowork = [
        PreparedPanel(
            block=b,
            site_start=int(fx1["starts"][b]),
            positions=positions1[int(fx1["starts"][b]) : int(fx1["stops"][b])],
            kept=np.ones(int(fx1["stops"][b] - fx1["starts"][b]), dtype=np.bool_),
            released=fx1["h_true"][:, int(fx1["starts"][b]) : int(fx1["stops"][b])].copy(),
            inference=fx1["h_true"][:, int(fx1["starts"][b]) : int(fx1["stops"][b])].copy(),
            alt_probability=np.full((4, int(fx1["stops"][b] - fx1["starts"][b])), 0.5),
            support=np.full((4, int(fx1["stops"][b] - fx1["starts"][b])), 4.0),
        )
        for b in range(len(fx1["starts"]))
    ]
    comp_nowork = FounderComponent(0, len(fx1["starts"]), np.tile(np.arange(4, dtype=np.int32)[:, None], (1, len(fx1["starts"]))))
    gap_ev1 = GapEvidence(
        positions=positions1, likelihoods=fx1["gl"], observed=fx1["obs"], loo_frequencies=fx1["cohort"],
        outlier_rate=0.0, allele_misread=0.0, unknown_mass=0.01, redraw_rate=COPYING_RATE,
    )
    _, ex_nw, _ = gap_refit_components((comp_nowork,), prep_nowork, None, (), gmap, gap_ev1)
    for key in (
        "unmasked_cells", "unmasked_blocks", "nondrop_passed_cells", "nondrop_passed_blocks",
        "recovered_cells", "recovered_blocks", "called_alleles", "appended_rows",
    ):
        assert ex_nw["report"]["gap_refit"][key] == 0

    # 2. Multi-founder same block: 2 founders unmasked and recovered in block 4 -> cells=2, blocks=1.
    fx2 = _build_two_founder_same_block_fixture(seed=44104)
    res2 = gap_refit_component(
        fx2["h_inf"], fx2["h_rel"], fx2["mult"], fx2["gl"], fx2["obs"], fx2["cohort"],
        fx2["starts"], fx2["stops"], fx2["intervals"], COPYING_RATE, 0.01,
    )
    assert int(np.count_nonzero(res2.unmasked)) == 2
    assert int(np.count_nonzero(np.any(res2.unmasked, axis=0))) == 1
    assert int(np.count_nonzero(res2.nondrop_passed)) == 2
    assert int(np.count_nonzero(res2.recovered)) == 2
    assert bool(res2.recovered[3, 4]) and bool(res2.recovered[4, 4])

    k2, blocks2 = fx2["h_inf"].shape[0], len(fx2["starts"])
    pos2 = np.arange(1000, 1000 + fx2["h_inf"].shape[1] * 100, 100, dtype=np.int64)
    prep2 = []
    rows2 = np.zeros((k2, blocks2), dtype=np.int32)
    for b in range(blocks2):
        lo, hi = int(fx2["starts"][b]), int(fx2["stops"][b])
        if b == 4:
            rows_arr = fx2["h_inf"][:3, lo:hi].copy()
            rows2[:, b] = [0, 1, 2, 1, 1]
        else:
            rows_arr = fx2["h_inf"][:, lo:hi].copy()
            rows2[:, b] = [0, 1, 2, 3, 4]
        prep2.append(
            PreparedPanel(
                block=b, site_start=lo, positions=pos2[lo:hi], kept=np.ones(hi - lo, dtype=np.bool_),
                released=rows_arr, inference=rows_arr,
                alt_probability=np.where(rows_arr >= 0, rows_arr, 0.5).astype(np.float64),
                support=np.full(rows_arr.shape, 4.0, dtype=np.float64),
            )
        )
    comp2 = FounderComponent(0, blocks2, rows2)
    gap_ev2 = GapEvidence(
        positions=pos2, likelihoods=fx2["gl"], observed=fx2["obs"], loo_frequencies=fx2["cohort"],
        outlier_rate=0.0, allele_misread=0.0, unknown_mass=0.01, redraw_rate=COPYING_RATE,
    )
    _, ex2, _ = gap_refit_components((comp2,), prep2, None, (), gmap, gap_ev2)
    rep2 = ex2["report"]["gap_refit"]
    assert rep2["unmasked_cells"] == 2 and rep2["unmasked_blocks"] == 1
    assert rep2["nondrop_passed_cells"] == 2 and rep2["nondrop_passed_blocks"] == 1
    assert rep2["recovered_cells"] == 2 and rep2["recovered_blocks"] == 1
    assert rep2["called_alleles"] == int(res2.called_counts.sum()) > 0
    assert rep2["appended_rows"] == 2
    assert rep2["components"][0]["unmasked_cells"] == 2 and rep2["components"][0]["unmasked_blocks"] == 1
    assert rep2["components"][0]["recovered_cells"] == 2 and rep2["components"][0]["recovered_blocks"] == 1


def _make_distinct_founders(rng: np.random.Generator, k: int, blocks: int, spb: int) -> np.ndarray:
    """Build K well-separated founder haplotypes across B blocks of spb sites."""
    h = rng.integers(0, 2, size=(k, blocks * spb), dtype=np.int8)
    tag_w = max(4, (k - 1).bit_length() + 1)
    for b in range(blocks):
        lo = b * spb
        for f in range(k):
            for t in range(min(tag_w, spb)):
                h[f, lo + t] = (f >> t) & 1
    return h


def _build_realistic_ibd_trap_fixture(
    seed: int = 2500 + 20 * 10 + 30,
    *,
    ibd_cm: float = 20.0,
    ratio: tuple[int, int] = (30, 30),
    block_cm: float = 3.0,
    sim_frac: float = 0.88,
    depth: float = 4.0,
    diploid_rt_het: int = 0,
):
    """Realistic long-IBD fixture with correlated bystander LD and realistic cohort allele law
    so the baseline zipper falls into the long-IBD symmetry-breaking trap without rescue."""
    rng = np.random.default_rng(seed)
    k, spb = 8, 45
    n_ibd = max(4, int(round(ibd_cm / block_cm)))
    flank_l, flank_r = 5, 5
    blocks = flank_l + n_ibd + flank_r
    total = blocks * spb
    starts = np.arange(0, total, spb, dtype=np.int64)
    stops = starts + spb
    m = np.empty(total, dtype=np.float64)
    cur = 0.0
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        if b > 0:
            cur += 0.0005
        m[lo:hi] = cur + np.linspace(0.0, block_cm / 100.0, spb)
        cur = float(m[hi - 1])
    intervals = endpoint_midpoint_intervals(m, starts, stops)

    h_true = _make_distinct_founders(rng, k, blocks, spb)
    lo_ibd, hi_ibd = int(starts[flank_l]), int(stops[flank_l + n_ibd - 1])
    h_true[5, lo_ibd:hi_ibd] = h_true[3, lo_ibd:hi_ibd]
    keep_mask = rng.random(hi_ibd - lo_ibd) < sim_frac
    h_true[2, lo_ibd:hi_ibd] = np.where(keep_mask, h_true[3, lo_ibd:hi_ibd], h_true[2, lo_ibd:hi_ibd])

    c3, c5 = ratio
    bg_samps = 16
    n = c3 + c5 + diploid_rt_het + bg_samps
    pairs = np.zeros((n, blocks, 2), dtype=np.int64)
    idx = 0
    for _ in range(c3):
        pairs[idx, :, 0] = idx % 2
        pairs[idx, :, 1] = 3
        idx += 1
    for _ in range(c5):
        pairs[idx, :, 0] = idx % 2
        pairs[idx, :, 1] = 5
        idx += 1
    for _ in range(diploid_rt_het):
        pairs[idx, :, 0] = 3
        pairs[idx, :, 1] = 5
        idx += 1
    for s in range(bg_samps):
        pairs[idx, :, 0] = 2 if (s % 3 == 0) else (s % 2)
        pairs[idx, :, 1] = 4 + (s % 4) if (4 + (s % 4)) != 5 else 6
        idx += 1

    for s in range(n):
        for side in (0, 1):
            for b in range(1, blocks):
                p_sw = -np.expm1(-COPYING_RATE * intervals[b - 1])
                if rng.random() < p_sw:
                    pairs[s, b:, side] = int(rng.integers(0, k))

    dosage = np.zeros((n, total), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(n):
            dosage[s, lo:hi] = h_true[pairs[s, b, 0], lo:hi] + h_true[pairs[s, b, 1], lo:hi]
    gl, obs, _ = _gl_from_dosage(rng, dosage, depth=depth)
    p_alt = dosage.mean(axis=0) / 2.0
    q0 = np.clip((1.0 - p_alt) ** 2, 0.02, 0.96)
    q2 = np.clip(p_alt**2, 0.02, 0.96)
    cohort = np.broadcast_to(np.stack([q0, q2], axis=-1)[None, :, :], (n, total, 2)).copy()
    mult = local_row_multiplicity(h_true, starts, stops)
    return dict(
        h_inf=h_true,
        mult=mult,
        gl=gl,
        obs=obs,
        cohort=cohort,
        starts=starts,
        stops=stops,
        intervals=intervals,
        site_morgans=m,
        flank_l=flank_l,
        n_ibd=n_ibd,
    )


def test_ibd_rescue_symmetry_breaking_trap_and_parameter_validation():
    """T2_LR10 rescues trapped IBD twins in a realistic long-IBD symmetry-breaking trap with 0 FP
    and validates GapRefitParameters.rescue_flank_excess > 0."""
    params = GapRefitParameters()
    assert params.rescue_flank_excess == 1.0
    for bad in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(SettingsError, match="rescue_flank_excess"):
            GapRefitParameters(rescue_flank_excess=bad)

    fx = _build_realistic_ibd_trap_fixture(seed=2730, ibd_cm=20.0, ratio=(30, 30))
    # With an unreachable flank-excess threshold, two-sided rescue cannot fire and baseline traps >= 1 IBD cell.
    no_rescue = cavity_zipper_unmask(
        fx["h_inf"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01,
        GapRefitParameters(rescue_flank_excess=1e9),
        site_morgans=fx["site_morgans"],
    )
    assert int(np.count_nonzero(no_rescue.unmasked)) > 0

    # Default rescue_flank_excess=1.0 rescues every trapped IBD twin cleanly (0 FP, 0 FN).
    rescued = cavity_zipper_unmask(
        fx["h_inf"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], COPYING_RATE, 0.01,
        params,
        site_morgans=fx["site_morgans"],
    )
    assert int(np.count_nonzero(rescued.unmasked)) == 0
    assert rescued.iterations > no_rescue.iterations


def test_ibd_rescue_zero_cm_coldspot_black_hole_and_absent_twin():
    """On a 0 cM coldspot: (a) genuine 2-twin IBD black hole rescues both real twins (0 FP), and
    (b) 1-real / 1-absent duplicate rescues the real owner across the coldspot while keeping the
    absent row unmasked across every coldspot block."""
    k, spb, flank_l, n_cold, flank_r = 6, 36, 4, 14, 4
    blocks = flank_l + n_cold + flank_r
    total = blocks * spb
    starts = np.arange(0, total, spb, dtype=np.int64)
    stops = starts + spb
    m = np.empty(total, dtype=np.float64)
    cur = 0.0
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        if flank_l <= b < flank_l + n_cold:
            span, gap = 0.0, (0.0 if b > flank_l else 0.002)
        else:
            span, gap = 0.01, 0.0005
        if b > 0:
            cur += gap
        m[lo:hi] = cur + np.linspace(0.0, span, spb)
        cur = float(m[hi - 1])
    intervals = endpoint_midpoint_intervals(m, starts, stops)
    lo_c, hi_c = int(starts[flank_l]), int(stops[flank_l + n_cold - 1])

    # (a) 0 cM coldspot genuine IBD black hole: both r3 and r5 are real owners across the coldspot.
    rng_bh = np.random.default_rng(44401)
    h_bh = _make_distinct_founders(rng_bh, k, blocks, spb)
    h_bh[5, lo_c:hi_c] = h_bh[3, lo_c:hi_c]
    n_bh = 16 + 10 + 12
    pairs_bh = np.zeros((n_bh, blocks, 2), dtype=np.int64)
    idx = 0
    for _ in range(16):
        pairs_bh[idx, :, 0], pairs_bh[idx, :, 1] = idx % 3, 3
        idx += 1
    for _ in range(10):
        pairs_bh[idx, :, 0], pairs_bh[idx, :, 1] = idx % 3, 5
        idx += 1
    for s in range(12):
        pairs_bh[idx, :, 0], pairs_bh[idx, :, 1] = s % 3, (s + 1) % 3
        idx += 1
    dos_bh = np.zeros((n_bh, total), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(n_bh):
            dos_bh[s, lo:hi] = h_bh[pairs_bh[s, b, 0], lo:hi] + h_bh[pairs_bh[s, b, 1], lo:hi]
    gl_bh, obs_bh, coh_bh = _gl_from_dosage(rng_bh, dos_bh, depth=8.0)
    mult_bh = local_row_multiplicity(h_bh, starts, stops)
    orig_rescue = gap_refit_mod._cavity_block_rescue
    rescue_log: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def _spy_rescue(*args, **kwargs):
        out = orig_rescue(*args, **kwargs)
        rescue_log.append((args[-2].copy(), args[-1].copy(), out[0].copy(), out[1].copy()))
        return out

    gap_refit_mod._cavity_block_rescue = _spy_rescue
    try:
        res_bh = cavity_zipper_unmask(
            h_bh, mult_bh, gl_bh, obs_bh, coh_bh, starts, stops, intervals, COPYING_RATE, 0.01, site_morgans=m,
        )
    finally:
        gap_refit_mod._cavity_block_rescue = orig_rescue
    assert len(rescue_log) == 1
    assert res_bh.iterations >= 3
    assert int(np.count_nonzero(res_bh.unmasked)) == 0
    act_bh, cid_bh, _, _ = rescue_log[0]
    assert np.all(act_bh[flank_l : flank_l + n_cold])
    assert np.all(cid_bh[3, flank_l : flank_l + n_cold] >= 0)
    assert np.array_equal(cid_bh[3, flank_l : flank_l + n_cold], cid_bh[5, flank_l : flank_l + n_cold])

    # Isolate ok_bh from ok_lr: rescue_flank_excess=1e9 disables ok_lr completely, yet ok_bh ALONE
    # rescues the 0 cM coldspot black hole where both equivalence-class members are unmasked in u_base.
    rescue_log.clear()
    gap_refit_mod._cavity_block_rescue = _spy_rescue
    try:
        res_bh_only = cavity_zipper_unmask(
            h_bh, mult_bh, gl_bh, obs_bh, coh_bh, starts, stops, intervals, COPYING_RATE, 0.01,
            GapRefitParameters(rescue_flank_excess=1e9), site_morgans=m,
        )
    finally:
        gap_refit_mod._cavity_block_rescue = orig_rescue
    assert len(rescue_log) == 1
    assert res_bh_only.iterations >= 3
    assert int(np.count_nonzero(res_bh_only.unmasked)) == 0
    _, _, le_bh, re_bh = rescue_log[0]
    assert float(le_bh.max()) < 1e9 and float(re_bh.max()) < 1e9

    # With BOTH ok_lr disabled (rescue_flank_excess=1e9) and is_bh disabled (non-black-hole: twin r3
    # intact in u_base so not all equivalence-class members are unmasked), ok_bh cannot fire and r5
    # stays unmasked across every coldspot block, proving ok_bh via is_bh drove res_bh_only above.
    mult_non_bh = mult_bh.copy()
    mult_non_bh[3, flank_l : flank_l + n_cold] = 1
    rescue_log.clear()
    gap_refit_mod._cavity_block_rescue = _spy_rescue
    try:
        res_no_bh = cavity_zipper_unmask(
            h_bh, mult_non_bh, gl_bh, obs_bh, coh_bh, starts, stops, intervals, COPYING_RATE, 0.01,
            GapRefitParameters(rescue_flank_excess=1e9), site_morgans=m,
        )
    finally:
        gap_refit_mod._cavity_block_rescue = orig_rescue
    assert len(rescue_log) == 1
    assert res_no_bh.iterations == 2
    assert np.all(res_no_bh.unmasked[5, flank_l : flank_l + n_cold])
    assert not np.any(res_no_bh.unmasked[3, flank_l : flank_l + n_cold])
    _, cid_non_bh, _, _ = rescue_log[0]
    assert np.all(cid_non_bh[3, flank_l : flank_l + n_cold] >= 0)
    assert np.array_equal(cid_non_bh[3, flank_l : flank_l + n_cold], cid_non_bh[5, flank_l : flank_l + n_cold])

    # (b) 0 cM coldspot 1-real / 1-absent: r3 has 16 steady carriers; r5 duplicates r3 on the coldspot
    #     and has 6 flank carriers that switch away before/after the coldspot (0 carriers inside).
    rng_ab = np.random.default_rng(44402)
    h_ab = _make_distinct_founders(rng_ab, k, blocks, spb)
    h_ab_inf = h_ab.copy()
    h_ab_inf[5, lo_c:hi_c] = h_ab[3, lo_c:hi_c]
    n_ab = 16 + 6 + 12
    pairs_ab = np.zeros((n_ab, blocks, 2), dtype=np.int64)
    idx = 0
    for s in range(16):
        pairs_ab[idx, :, 0], pairs_ab[idx, :, 1] = s % 3, 3
        idx += 1
    for s in range(6):
        pairs_ab[idx, :, 0], pairs_ab[idx, :, 1] = s % 3, 5
        pairs_ab[idx, flank_l - 1 : flank_l + n_cold + 1, 1] = (s + 1) % 3
        idx += 1
    for s in range(12):
        pairs_ab[idx, :, 0], pairs_ab[idx, :, 1] = s % 3, (s + 1) % 3
        idx += 1
    dos_ab = np.zeros((n_ab, total), dtype=np.int64)
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        for s in range(n_ab):
            dos_ab[s, lo:hi] = h_ab[pairs_ab[s, b, 0], lo:hi] + h_ab[pairs_ab[s, b, 1], lo:hi]
    gl_ab, obs_ab, coh_ab = _gl_from_dosage(rng_ab, dos_ab, depth=8.0)
    mult_ab = local_row_multiplicity(h_ab_inf, starts, stops)
    res_ab = cavity_zipper_unmask(
        h_ab_inf, mult_ab, gl_ab, obs_ab, coh_ab, starts, stops, intervals, COPYING_RATE, 0.01, site_morgans=m,
    )
    # Real owner r3 rescued across all coldspot blocks; absent duplicate r5 stays unmasked on all coldspot blocks!
    assert not np.any(res_ab.unmasked[3, flank_l : flank_l + n_cold])
    assert np.all(res_ab.unmasked[5, flank_l : flank_l + n_cold])


def test_ibd_rescue_zero_false_credit_hom_twin_and_full_credit_diploid_rt_het():
    """Zero-False-Credit Theorem: switching (t, t) homozygotes give exact 0.0 excess to absent twin r
    while diploid (r, t) IBD heterozygotes give full unit credit and rescue both twins."""
    # 1. Exact kernel verification of symmetrized excess mass on (t, t) homozygote vs diploid (r, t) het.
    # K=4 founders (S=5); blocks 0..4, active middle block b=2 where rows 0 and 1 share class 0.
    n, bins, k, s = 3, 5, 4, 5
    log_em = np.full((n, bins, s, s), -50.0, dtype=np.float64)
    # Sample 0: switching homozygote entering block 2 from (2, 3) on outer flanks (blocks 0, 4) and
    # symmetric {0, 1}x{0, 1} on blocks 1, 3 (exact 50/50 split over {0, 1} on both homologs!).
    for b in (0, 4):
        log_em[0, b, 2, 3] = log_em[0, b, 3, 2] = 0.0
    for b in (1, 3):
        for i in (0, 1):
            for j in (0, 1):
                log_em[0, b, i, j] = 0.0
    # Sample 1: steady homozygote (0, 0) on flanks (blocks 0, 1, 3, 4).
    for b in (0, 1, 3, 4):
        log_em[1, b, 0, 0] = 0.0
    # Sample 2: diploid (0, 1) IBD heterozygote on flanks (blocks 0, 1, 3, 4).
    for b in (0, 1, 3, 4):
        log_em[2, b, 0, 1] = log_em[2, b, 1, 0] = 0.0

    em_full = log_em.copy()
    em_unc = np.full((n, bins, s), -5.0, dtype=np.float64)
    em_self_c2 = np.full((n, bins), -5.0, dtype=np.float64)
    intervals = np.full(bins - 1, 0.002, dtype=np.float64)
    sub_recomb = block_recombination_probability(intervals, COPYING_RATE, bins)
    blk_s = np.arange(bins, dtype=np.int64)
    blk_e = np.arange(1, bins + 1, dtype=np.int64)
    active = np.array([False, False, True, False, False], dtype=np.bool_)
    cid = np.full((k, bins), -1, dtype=np.int64)
    cid[0, 2] = 0
    cid[1, 2] = 0

    # Sample 0 alone (symmetric switching homozygote): zero excess for both r=0 and r=1 (AGENTS.md §2.6).
    l0, r0, c0, _, _ = _cavity_block_rescue_lanes(
        log_em[:1], em_full[:1], em_unc[:1], em_self_c2[:1], sub_recomb,
        intervals, COPYING_RATE, 0.01, blk_s, blk_e, active, cid, 1,
    )
    assert_allclose([l0[0, 2], l0[1, 2]], 0.0, rtol=1e-9, atol=1e-10)
    assert_allclose([r0[0, 2], r0[1, 2]], 0.0, rtol=1e-9, atol=1e-10)
    assert_allclose([c0[0, 2], c0[1, 2]], 0.0, rtol=1e-9, atol=1e-10)

    # Sample 1 alone (pure (0, 0) homozygote): zero excess for absent twin r=1 (AGENTS.md §2.6), full ~1.0 for owner r=0!
    l1, r1, c1, _, _ = _cavity_block_rescue_lanes(
        log_em[1:2], em_full[1:2], em_unc[1:2], em_self_c2[1:2], sub_recomb,
        intervals, COPYING_RATE, 0.01, blk_s, blk_e, active, cid, 1,
    )
    assert_allclose([l1[1, 2], r1[1, 2], c1[1, 2]], 0.0, rtol=1e-9, atol=1e-10)
    assert l1[0, 2] > 0.98 and r1[0, 2] > 0.98 and c1[0, 2] > 0.99

    # Sample 2 alone (diploid (0, 1) IBD het): FULL ~1.0 excess credit for BOTH twins r=0 and r=1!
    l2, r2, c2, _, _ = _cavity_block_rescue_lanes(
        log_em[2:3], em_full[2:3], em_unc[2:3], em_self_c2[2:3], sub_recomb,
        intervals, COPYING_RATE, 0.01, blk_s, blk_e, active, cid, 1,
    )
    assert l2[0, 2] > 0.98 and r2[0, 2] > 0.98 and c2[0, 2] > 0.99
    assert l2[1, 2] > 0.98 and r2[1, 2] > 0.98 and c2[1, 2] > 0.99
    # Exact twin symmetry on diploid (0, 1) het (within ULP tolerance per AGENTS.md §2.6).
    assert_allclose(c2[0, 2], c2[1, 2], rtol=1e-9, atol=1e-10)

    # 2. End-to-end switching (0, 0) homozygote absent negative control: absent r1 stays unmasked.
    rng = np.random.default_rng(7701)
    k_h, blocks_h, spb_h = 6, 16, 36
    fl, na, fr = 4, 8, 4
    total_h = blocks_h * spb_h
    st_h = np.arange(0, total_h, spb_h, dtype=np.int64)
    sp_h = st_h + spb_h
    m_h = np.linspace(0.0, blocks_h * 0.006, total_h, endpoint=False)
    iv_h = endpoint_midpoint_intervals(m_h, st_h, sp_h)
    h_true_h = _make_distinct_founders(rng, k_h, blocks_h, spb_h)
    h_inf_h = h_true_h.copy()
    h_inf_h[1, int(st_h[fl]) : int(sp_h[fl + na - 1])] = h_true_h[0, int(st_h[fl]) : int(sp_h[fl + na - 1])]

    n_h = 20 + 12 + 8 + 10
    pairs_h = np.zeros((n_h, blocks_h, 2), dtype=np.int64)
    idx = 0
    for s_i in range(20):
        pairs_h[idx, :, 0], pairs_h[idx, :, 1] = 0, 2 + (s_i % 4)
        idx += 1
    for s_i in range(12):
        # Enter homozygous (0, 0) strictly inside the absent stretch from other founders on both flanks.
        pairs_h[idx, : fl + 1, 0] = 2 + (s_i % 4)
        pairs_h[idx, : fl + 1, 1] = 2 + ((s_i + 1) % 4)
        pairs_h[idx, fl + 1 : fl + na - 1, 0] = 0
        pairs_h[idx, fl + 1 : fl + na - 1, 1] = 0
        pairs_h[idx, fl + na - 1 :, 0] = 2 + ((s_i + 2) % 4)
        pairs_h[idx, fl + na - 1 :, 1] = 2 + ((s_i + 3) % 4)
        idx += 1
    for s_i in range(8):
        pairs_h[idx, :fl, 0] = 1
        pairs_h[idx, fl : fl + na, 0] = 4
        pairs_h[idx, fl + na :, 0] = 1
        pairs_h[idx, :, 1] = 2 + (s_i % 2)
        idx += 1
    for s_i in range(10):
        pairs_h[idx, :, 0], pairs_h[idx, :, 1] = 2 + (s_i % 4), 2 + ((s_i + 1) % 4)
        idx += 1

    dos_h = np.zeros((n_h, total_h), dtype=np.int64)
    for b in range(blocks_h):
        lo, hi = int(st_h[b]), int(sp_h[b])
        for s_i in range(n_h):
            dos_h[s_i, lo:hi] = h_true_h[pairs_h[s_i, b, 0], lo:hi] + h_true_h[pairs_h[s_i, b, 1], lo:hi]
    gl_h, obs_h, coh_h = _gl_from_dosage(rng, dos_h, depth=10.0)
    mult_h = local_row_multiplicity(h_inf_h, st_h, sp_h)
    res_h = cavity_zipper_unmask(
        h_inf_h, mult_h, gl_h, obs_h, coh_h, st_h, sp_h, iv_h, COPYING_RATE, 0.01, site_morgans=m_h,
    )
    # Real owner r0 has 0 FP; absent r1 at boundary blocks fl and fl+na-1 (unmasked by baseline) is NOT falsely rescued!
    assert not np.any(res_h.unmasked[0])
    assert bool(res_h.unmasked[1, fl]) and bool(res_h.unmasked[1, fl + na - 1])

    # 3. End-to-end diploid (3, 5) IBD het positive control on a genuine long-IBD trap:
    #    founder 5 is carried ONLY inside diploid (3, 5) IBD heterozygotes (0 standalone r5 carriers!),
    #    u_base genuinely traps founder 5 without rescue, and _cavity_block_rescue rescues every trapped block.
    # With centre-anchored windows the 24 cM case is already correct before
    # rescue. Keep that negative control, and exercise genuinely trapped cases
    # at both shorter and longer IBD lengths with the same seed and carriers.
    for length in (18.0, 24.0, 30.0):
        _check_diploid_rescue(length)


def _check_diploid_rescue(length):
    fx_rt = _build_realistic_ibd_trap_fixture(seed=2730, ibd_cm=length, ratio=(12, 0), diploid_rt_het=14)
    no_rescue_rt = cavity_zipper_unmask(
        fx_rt["h_inf"], fx_rt["mult"], fx_rt["gl"], fx_rt["obs"], fx_rt["cohort"],
        fx_rt["starts"], fx_rt["stops"], fx_rt["intervals"], COPYING_RATE, 0.01,
        GapRefitParameters(rescue_flank_excess=1e9), site_morgans=fx_rt["site_morgans"],
    )
    trapped = bool(np.any(no_rescue_rt.unmasked[5]))
    assert trapped == (length != 24.0)

    rescue_calls = 0
    orig_rescue = gap_refit_mod._cavity_block_rescue

    def _spy_rescue(*args, **kwargs):
        nonlocal rescue_calls
        rescue_calls += 1
        return orig_rescue(*args, **kwargs)

    gap_refit_mod._cavity_block_rescue = _spy_rescue
    try:
        res_rt = cavity_zipper_unmask(
            fx_rt["h_inf"], fx_rt["mult"], fx_rt["gl"], fx_rt["obs"], fx_rt["cohort"],
            fx_rt["starts"], fx_rt["stops"], fx_rt["intervals"], COPYING_RATE, 0.01,
            site_morgans=fx_rt["site_morgans"],
        )
    finally:
        gap_refit_mod._cavity_block_rescue = orig_rescue
    if trapped:
        assert rescue_calls == 1
    assert res_rt.iterations >= 3
    assert int(np.count_nonzero(res_rt.unmasked)) == 0


def test_ibd_rescue_invariants_edge_cases_overloads_and_cache_sync():
    """Verify exact REF/ALT swap, row-permutation, chromosome-mirror, and lane-count (1 vs 4)
    invariance on an active rescue fixture, plus telomere/singleton/small-dim/0-cM-extreme edge
    cases, zero undeclared Numba overloads, and cav cache restoration when nothing is rescued."""
    fx = _build_realistic_ibd_trap_fixture(seed=2730, ibd_cm=20.0, ratio=(30, 30))
    h_inf, mult, gl, obs, coh = fx["h_inf"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"]
    starts, stops, iv, m = fx["starts"], fx["stops"], fx["intervals"], fx["site_morgans"]
    k, total = h_inf.shape
    blocks = len(starts)

    # Confirm rescue is genuinely active on this fixture.
    base_no_r = cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv, COPYING_RATE, 0.01,
        GapRefitParameters(rescue_flank_excess=1e9), site_morgans=m,
    )
    assert int(np.count_nonzero(base_no_r.unmasked)) > 0

    base = cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv, COPYING_RATE, 0.01, site_morgans=m,
    )
    assert int(np.count_nonzero(base.unmasked)) == 0

    # 1. Exact 0/1 REF/ALT swap invariance.
    sw = cavity_zipper_unmask(
        complement_calls(h_inf), mult, np.ascontiguousarray(gl[..., ::-1]), obs,
        np.ascontiguousarray(coh[..., ::-1]), starts, stops, iv, COPYING_RATE, 0.01, site_morgans=m,
    )
    assert_array_equal(sw.unmasked, base.unmasked)
    # Continuous outputs agree within 1e-9 / 1e-10 (AGENTS.md §2.6).
    assert_allclose(sw.delta_own, base.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(sw.carrier_mass, base.carrier_mass, rtol=1e-9, atol=1e-10)
    assert sw.cavity is not None and base.cavity is not None
    assert_allclose(sw.cavity, base.cavity, rtol=1e-9, atol=1e-10)

    # 2. Exact row-permutation invariance.
    perm = np.array([5, 2, 7, 0, 3, 6, 1, 4], dtype=np.int64)
    inv_perm = np.argsort(perm)
    pr = cavity_zipper_unmask(
        h_inf[perm], mult[perm], gl, obs, coh, starts, stops, iv, COPYING_RATE, 0.01, site_morgans=m,
    )
    assert_array_equal(pr.unmasked[inv_perm], base.unmasked)
    assert_allclose(pr.delta_own[inv_perm], base.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(pr.carrier_mass[inv_perm], base.carrier_mass, rtol=1e-9, atol=1e-10)

    # 3. Exact chromosome-mirror invariance.
    m_rev = np.ascontiguousarray(m[-1] - m[::-1], dtype=np.float64)
    starts_rev = np.ascontiguousarray(total - stops[::-1], dtype=np.int64)
    stops_rev = np.ascontiguousarray(total - starts[::-1], dtype=np.int64)
    iv_rev = np.ascontiguousarray(iv[::-1], dtype=np.float64)
    mr = cavity_zipper_unmask(
        np.ascontiguousarray(h_inf[:, ::-1]), np.ascontiguousarray(mult[:, ::-1]),
        np.ascontiguousarray(gl[:, ::-1, :]), np.ascontiguousarray(obs[:, ::-1]),
        np.ascontiguousarray(coh[:, ::-1, :]), starts_rev, stops_rev, iv_rev,
        COPYING_RATE, 0.01, site_morgans=m_rev,
    )
    assert_array_equal(mr.unmasked[:, ::-1], base.unmasked)
    assert_allclose(mr.delta_own[:, ::-1], base.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(mr.carrier_mass[:, ::-1], base.carrier_mass, rtol=1e-9, atol=1e-10)

    # 4. Exact lane-count (1 vs 4) invariance and readonly intervals_morgans overload check.
    em_full, em_unc, em_self_c2 = _emission_grid_with_code2(h_inf, gl, obs, coh, starts, stops)
    sub_recomb = block_recombination_probability(iv, COPYING_RATE, blocks)
    blk_s = np.arange(blocks, dtype=np.int64)
    blk_e = np.arange(1, blocks + 1, dtype=np.int64)
    active = np.any(mult >= 2, axis=0)
    cid = _allele_class_ids(h_inf, starts, stops, active)
    iv_ro = iv.copy()
    iv_ro.setflags(write=False)

    out1 = _cavity_block_rescue_lanes(
        em_full, em_full, em_unc, em_self_c2, sub_recomb, iv, COPYING_RATE, 0.01, blk_s, blk_e, active, cid, 1
    )
    out4 = _cavity_block_rescue_lanes(
        em_full, em_full, em_unc, em_self_c2, sub_recomb, iv_ro, COPYING_RATE, 0.01, blk_s, blk_e, active, cid, 4
    )
    for a1, a4 in zip(out1, out4, strict=True):
        # Strictly ascending sample reduction is invariant to lane count (check within 1e-9/1e-10 per §2.6).
        assert_allclose(a4, a1, rtol=1e-9, atol=1e-10)

    # 5. Edge cases on _cavity_block_rescue_lanes: telomeres (s0==0, s1==B_sub), |C_b(r)|<2, B<2, K==1, N==0,
    #    and 0 cM coldspot with -10,000-nat opposing emissions (log-space fallback, zero overflow/underflow).
    # Telomeres + singleton class_id + 0 cM -10,000 nats:
    n_e, b_e, k_e, s_e = 2, 3, 3, 4
    em_e = np.full((n_e, b_e, s_e, s_e), -10_000.0, dtype=np.float64)
    em_e[0, :, 0, 2] = em_e[0, :, 2, 0] = 0.0
    em_e[1, 0, 1, 2] = em_e[1, 0, 2, 1] = 0.0
    em_e[1, 1, 0, 2] = em_e[1, 1, 2, 0] = -4_000.0
    em_e[1, 2, 1, 2] = em_e[1, 2, 2, 1] = 0.0
    eu_e = np.full((n_e, b_e, s_e), -500.0, dtype=np.float64)
    es_e = np.full((n_e, b_e), -500.0, dtype=np.float64)
    iv_0 = np.zeros(b_e - 1, dtype=np.float64)
    sr_0 = block_recombination_probability(iv_0, COPYING_RATE, b_e)
    bs_e = np.arange(b_e, dtype=np.int64)
    be_e = np.arange(1, b_e + 1, dtype=np.int64)
    act_e = np.ones(b_e, dtype=np.bool_)
    cid_e = np.array([[0, 0, 0], [0, 0, 0], [1, -1, 1]], dtype=np.int64)  # row 2 is singleton class 1 -> skipped!
    le, re, ce, doe, dme = _cavity_block_rescue_lanes(
        em_e, em_e, eu_e, es_e, sr_0, iv_0, COPYING_RATE, 0.05, bs_e, be_e, act_e, cid_e, 2
    )
    for arr in (le, re, ce, doe, dme):
        assert np.all(np.isfinite(arr))
    # Telomere boundary distributions equal pi_outer -> zero excess within floating-point tolerance (AGENTS.md §2.6).
    assert_allclose([le[0, 0], le[1, 0]], 0.0, rtol=1e-9, atol=1e-10)
    assert_allclose([re[0, b_e - 1], re[1, b_e - 1]], 0.0, rtol=1e-9, atol=1e-10)
    # Exact zero by construction: singleton |C_b(2)| < 2 is excluded from duplicate-class accumulation.
    assert np.all(le[2] == 0.0) and np.all(re[2] == 0.0) and np.all(ce[2] == 0.0)

    # B < 2 (B == 1), K == 1, N == 0 degenerate shapes return finite exact zeros without error.
    for n_d, b_d, k_d in ((2, 1, 3), (2, 3, 1), (0, 3, 3)):
        s_d = k_d + 1
        em_d = np.zeros((n_d, b_d, s_d, s_d), dtype=np.float64)
        eu_d = np.zeros((n_d, b_d, s_d), dtype=np.float64)
        es_d = np.zeros((n_d, b_d), dtype=np.float64)
        iv_d = np.zeros(max(0, b_d - 1), dtype=np.float64)
        sr_d = block_recombination_probability(iv_d, COPYING_RATE, b_d)
        bs_d = np.arange(b_d, dtype=np.int64)
        be_d = np.arange(1, b_d + 1, dtype=np.int64)
        act_d = np.ones(b_d, dtype=np.bool_)
        cid_d = np.zeros((k_d, b_d), dtype=np.int64)
        out_d = _cavity_block_rescue(em_d, em_d, eu_d, es_d, sr_d, iv_d, COPYING_RATE, 0.01, bs_d, be_d, act_d, cid_d)
        for arr in out_d:
            assert arr.shape == (k_d, b_d)
            # Exact zero by construction: kernel early-returns zero arrays for B < 2, K < 2, or N == 0.
            assert np.all(arr == 0.0)

    # Zero undeclared Numba overloads across rescue kernels after both readonly=False and readonly=True calls!
    for fn in (_cavity_block_rescue_lanes, _accum_block_rescue):
        declared = set(fn.kernel_declaration.overloads)
        assert set(fn.signatures).issubset(declared), f"Undeclared overloads on {fn}: {set(fn.signatures) - declared}"

    # 6. Cache invalidation check: when cand_rescue and trial (mult==1 unmasks) are both non-empty
    #    (trial overwrites cav) and nothing rescues, returned cavity/slots/delta_own/carrier_mass
    #    match the exact returned unmasked mask!
    fx_sc = _build_stretch_fixture(seed=44409, mode="single_carrier", frontier_mult1=True)
    u_true = cavity_zipper_unmask(
        fx_sc["h_inf"], fx_sc["mult"], fx_sc["gl"], fx_sc["obs"], fx_sc["cohort"],
        fx_sc["starts"], fx_sc["stops"], fx_sc["intervals"], COPYING_RATE, 0.01, return_cavity=True,
    )
    u_false = cavity_zipper_unmask(
        fx_sc["h_inf"], fx_sc["mult"], fx_sc["gl"], fx_sc["obs"], fx_sc["cohort"],
        fx_sc["starts"], fx_sc["stops"], fx_sc["intervals"], COPYING_RATE, 0.01, return_cavity=False,
    )
    assert np.any(u_true.unmasked & (fx_sc["mult"] >= 2))
    assert np.any(u_true.unmasked & (fx_sc["mult"] == 1))
    assert_array_equal(u_false.unmasked, u_true.unmasked)
    assert_allclose(u_false.delta_own, u_true.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(u_false.carrier_mass, u_true.carrier_mass, rtol=1e-9, atol=1e-10)
    assert u_true.cavity is not None
    # Independently recompute cavity weights on the returned unmasked mask and verify exact match!
    em_sc, _, _ = _emission_grid_with_code2(
        fx_sc["h_inf"], fx_sc["gl"], fx_sc["obs"], fx_sc["cohort"], fx_sc["starts"], fx_sc["stops"]
    )
    ref_cav = np.empty_like(em_sc)
    _fill_masked_emissions(
        fx_sc["h_inf"], u_true.unmasked, em_sc, fx_sc["gl"], fx_sc["obs"], fx_sc["cohort"],
        fx_sc["starts"], fx_sc["stops"], ref_cav,
    )
    ref_slots = _carrier_weights(ref_cav, fx_sc["intervals"], COPYING_RATE, 0.01, GapRefitParameters().background_count_band)
    assert_allclose(u_true.cavity, ref_cav, rtol=1e-9, atol=1e-10)
    assert_array_equal(u_true.slots, ref_slots)


def _naive_o_k3_rescue_reference(
    log_em: np.ndarray,
    em_full: np.ndarray,
    em_unc: np.ndarray,
    em_self_c2: np.ndarray,
    sub_recomb: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    background_mass: float,
    blk_sub_starts: np.ndarray,
    blk_sub_stops: np.ndarray,
    active_blocks: np.ndarray,
    class_id: np.ndarray,
):
    """Exact brute-force O(K^3) reference implementation of whole-block symmetrized excess mass
    and whole-block delta_own/delta_mix in log-space for validating the O(K^2) top-1/top-2 kernel."""
    from haplotype_reconstruction.science.assembly.alleles.cavity import (
        _lse_2d,
        _redraw_backward_log,
        _redraw_forward_log,
    )

    n, n_sub, s, _ = log_em.shape
    k = s - 1
    n_blk = len(blk_sub_starts)
    out_l = np.zeros((k, n_blk), dtype=np.float64)
    out_r = np.zeros((k, n_blk), dtype=np.float64)
    out_c = np.zeros((k, n_blk), dtype=np.float64)
    out_do = np.zeros((k, n_blk), dtype=np.float64)
    out_dm = np.zeros((k, n_blk), dtype=np.float64)
    pi = np.full(s, (1.0 - background_mass) / (s - 1), dtype=np.float64)
    pi[-1] = background_mass
    log_pi = np.log(pi)
    log_stay = np.log1p(-sub_recomb)
    log_switch = np.log(sub_recomb)

    def _span_cavity(pred_s0, beta_s1, d_left, d_right):
        """Symmetrized whole-block cavity at internal offset (d_left, d_right) Morgans (log-space semigroup)."""
        lf = _redraw_forward_log(pred_s0, log_pi, rate * d_left) if d_left > 0.0 else pred_s0
        lb = _redraw_backward_log(beta_s1, log_pi, rate * d_right) if d_right > 0.0 else beta_s1
        cc = lf + lb
        c = np.exp(cc - _lse_2d(cc))
        return 0.5 * (c + c.T)

    for sample in range(n):
        pred = np.empty((n_sub, s, s), dtype=np.float64)
        log_x = log_pi[:, None] + log_pi[None, :]
        for u in range(n_sub):
            if u:
                log_x = _redraw_forward_log(log_x, log_pi, rate * float(intervals_morgans[u - 1]))
            pred[u] = log_x
            em_u = log_em[sample, u]
            log_e = em_u - np.max(em_u)
            log_x = log_x + log_e
            log_x = log_x - _lse_2d(log_x)
        beta = np.zeros((n_sub, s, s), dtype=np.float64)
        log_b = np.zeros((s, s), dtype=np.float64)
        for u in range(n_sub - 1, -1, -1):
            beta[u] = log_b
            if u:
                em_u = log_em[sample, u]
                log_e = em_u - np.max(em_u)
                log_b = _redraw_backward_log(log_b + log_e, log_pi, rate * float(intervals_morgans[u - 1]))
                log_b = log_b - _lse_2d(log_b)

        for b in np.flatnonzero(active_blocks):
            b_i = int(b)
            s0, s1 = int(blk_sub_starts[b_i]), int(blk_sub_stops[b_i])
            ll = pred[s0]
            rr = beta[s1 - 1] + log_pi[:, None] + log_pi[None, :]
            # A15-02 (v4.45.0): the whole-block cavity C propagates the forward message at s0 and the backward
            # message at s1 - 1 across the block's internal Morgan span, meeting at its midpoint (d_mid each side);
            # the pre-4.45 reference (cc = pred[s0] + beta[s1 - 1]) dropped that internal transition.
            span = [float(v) for v in intervals_morgans[s0 : s1 - 1] if v > 0.0]
            span_int = sum(span)
            l_mat = np.exp(ll - _lse_2d(ll))
            r_mat = np.exp(rr - _lse_2d(rr))
            c_mat = _span_cavity(pred[s0], beta[s1 - 1], 0.5 * span_int, 0.5 * span_int)
            l_mat = 0.5 * (l_mat + l_mat.T)
            r_mat = 0.5 * (r_mat + r_mat.T)
            multi_span = (s1 - s0 > 1) and span_int > 0.0
            c_sub = {}
            for u in range(s0, s1):
                if multi_span:
                    d_left = sum(float(v) for v in intervals_morgans[s0:u] if v > 0.0)
                    d_right = sum(float(v) for v in intervals_morgans[u : s1 - 1] if v > 0.0)
                    c_sub[u] = _span_cavity(pred[s0], beta[s1 - 1], d_left, d_right)
                else:
                    c_sub[u] = c_mat
            for r in range(k):
                cid = int(class_id[r, b_i])
                if cid < 0:
                    continue
                twins = [t for t in range(k) if t != r and int(class_id[t, b_i]) == cid]
                if not twins:
                    continue
                for mat, out_arr in ((l_mat, out_l), (r_mat, out_r), (c_mat, out_c)):
                    # Exact naive O(K^3) formula: diagonal term + 2 * sum_{j != r} off-diagonal terms.
                    d_comp = max(max(mat[t, t], mat[t, r]) for t in twins)
                    exc = max(0.0, mat[r, r] - d_comp)
                    for j in range(s):
                        if j == r:
                            continue
                        o_comp = max(mat[t, j] for t in twins)
                        exc += 2.0 * max(0.0, mat[r, j] - o_comp)
                    out_arr[r, b_i] += exc
                # Whole-block delta_own / delta_mix weight sub-bin u by the cavity at its own internal offset.
                for u in range(s0, s1):
                    w_rr = c_sub[u][r, r]
                    d_rr = em_full[sample, u, r, r] - em_self_c2[sample, u]
                    out_do[r, b_i] += w_rr * d_rr
                    out_dm[r, b_i] += w_rr * np.logaddexp(d_rr + log_stay[u], log_switch[u])
                for j in range(s):
                    if j == r:
                        continue
                    for u in range(s0, s1):
                        w_rj = 2.0 * c_sub[u][r, j]
                        d_rj = em_full[sample, u, r, j] - em_unc[sample, u, j]
                        out_do[r, b_i] += w_rj * d_rj
                        out_dm[r, b_i] += w_rj * np.logaddexp(d_rj + log_stay[u], log_switch[u])
    return out_l, out_r, out_c, out_do, out_dm


def test_accum_block_rescue_top2_matches_brute_force_o_k3():
    """O(K * S) top-1/top-2 rescue kernel matches the exact brute-force O(K^3) reference across
    exact ties for max1, 3-way and 5-way classes, non-contiguous class IDs, K=30, and log-space."""
    rng = np.random.default_rng(44431)

    # Case 1: Exact max1 ties, 3-way classes, singletons, non-contiguous class IDs, and multi-subbin block.
    n1, n_sub1, k1 = 5, 7, 7
    s1 = k1 + 1
    log_em1 = rng.normal(-3.0, 1.5, size=(n1, n_sub1, s1, s1))
    log_em1 = 0.5 * (log_em1 + np.swapaxes(log_em1, 2, 3))
    # Force exact ties across class {0, 1, 2} on sample 0 and sample 1 across all sub-bins!
    for sample in (0, 1):
        log_em1[sample, :, 1, :] = log_em1[sample, :, 0, :]
        log_em1[sample, :, :, 1] = log_em1[sample, :, :, 0]
    em_unc1 = rng.normal(-4.0, 1.0, size=(n1, n_sub1, s1))
    em_self1 = rng.normal(-4.0, 1.0, size=(n1, n_sub1))
    iv1 = np.array([0.004, 0.002, 0.003, 0.005, 0.002, 0.004], dtype=np.float64)
    sr1 = block_recombination_probability(iv1, COPYING_RATE, n_sub1)
    # 5 blocks where block 2 spans 3 sub-bins [2, 5).
    blk_s1 = np.array([0, 1, 2, 5, 6], dtype=np.int64)
    blk_e1 = np.array([1, 2, 5, 6, 7], dtype=np.int64)
    active1 = np.array([False, True, True, True, False], dtype=np.bool_)
    # Arbitrary non-contiguous class IDs: block 1 has 3-way class 7 + 2-way class 99 + singleton 42;
    # block 2 has 2-way class 5; block 3 has only singletons (must be skipped cleanly).
    cid1 = np.full((k1, 5), -1, dtype=np.int64)
    cid1[[0, 1, 2], 1] = 7
    cid1[[3, 5], 1] = 99
    cid1[4, 1] = 42
    cid1[[0, 1, 2], 2] = 5
    cid1[0, 3] = 0
    cid1[1, 3] = 1

    got1 = _cavity_block_rescue_lanes(
        log_em1, log_em1, em_unc1, em_self1, sr1, iv1, COPYING_RATE, 0.02, blk_s1, blk_e1, active1, cid1, 2
    )
    got1_l1 = _cavity_block_rescue_lanes(
        log_em1, log_em1, em_unc1, em_self1, sr1, iv1, COPYING_RATE, 0.02, blk_s1, blk_e1, active1, cid1, 1
    )
    ref1 = _naive_o_k3_rescue_reference(
        log_em1, log_em1, em_unc1, em_self1, sr1, iv1, COPYING_RATE, 0.02, blk_s1, blk_e1, active1, cid1
    )
    for g, g1, rf in zip(got1, got1_l1, ref1, strict=True):
        # Algebraic identity between top-1/top-2 scan and O(K^3) reference (tolerance per AGENTS.md §2.6).
        assert_allclose(g, rf, rtol=1e-9, atol=1e-10)
        assert_allclose(g1, rf, rtol=1e-9, atol=1e-10)

    # Case 2: K = 30 with 5-way, 3-way, and 2-way classes (including exact max1 ties and 0 cM log-space fallback).
    n30, b30, k30 = 4, 4, 30
    s30 = k30 + 1
    log_em30 = rng.normal(-2.0, 1.0, size=(n30, b30, s30, s30))
    log_em30 = 0.5 * (log_em30 + np.swapaxes(log_em30, 2, 3))
    # Force an exact 3-way tie on sample 0 among founders {2, 3, 4} inside the 5-way class {0..4}.
    for t in (3, 4):
        log_em30[0, :, t, :] = log_em30[0, :, 2, :]
        log_em30[0, :, :, t] = log_em30[0, :, :, 2]
    em_unc30 = rng.normal(-3.0, 0.8, size=(n30, b30, s30))
    em_self30 = rng.normal(-3.0, 0.8, size=(n30, b30))
    blk_s30 = np.arange(b30, dtype=np.int64)
    blk_e30 = np.arange(1, b30 + 1, dtype=np.int64)
    active30 = np.array([False, True, True, False], dtype=np.bool_)
    cid30 = np.full((k30, b30), -1, dtype=np.int64)
    cid30[0:5, 1] = 0
    cid30[10:13, 1] = 1
    cid30[[20, 29], 1] = 2
    cid30[15:19, 2] = 0

    for iv30 in (np.full(b30 - 1, 0.005, dtype=np.float64), np.zeros(b30 - 1, dtype=np.float64)):
        sr30 = block_recombination_probability(iv30, COPYING_RATE, b30)
        got30 = _cavity_block_rescue_lanes(
            log_em30, log_em30, em_unc30, em_self30, sr30, iv30, COPYING_RATE, 0.01, blk_s30, blk_e30, active30, cid30, 4
        )
        ref30 = _naive_o_k3_rescue_reference(
            log_em30, log_em30, em_unc30, em_self30, sr30, iv30, COPYING_RATE, 0.01, blk_s30, blk_e30, active30, cid30
        )
        for g, rf in zip(got30, ref30, strict=True):
            assert_allclose(g, rf, rtol=1e-9, atol=1e-10)


def test_ibd_rescue_relapse_verification_and_trial_class_consistency():
    """Verify (1) post-rescue verification relapse loop converges monotonically and keeps cav/delta_own/car_mass
    consistent with the final returned unmasked mask, (2) _allele_class_ids(..., active_rows=~trial) excludes
    frontier-unmasked mult==1 rows, and (3) empty trial with no rescue skips redundant cav rebuild."""
    # 1. Post-rescue verification on a 3-sub-bin wide block b=3 where 4 steady carriers carry exact IBD
    #    (h_inf[5] == h_true[1]) while 40 switching samples only match on the two 6-site edge sub-bins:
    #    whole-block cavity relapse eliminates sub-bin self-leakage so genuine IBD (5, 3) stays rescued
    #    on verification pass 1 (no spurious relapse) and cav/delta_own/car_mass stay consistent with final mask.
    rng = np.random.default_rng(44499)
    k, spb, blocks = 6, 48, 8
    total = blocks * spb
    starts = np.arange(0, total, spb, dtype=np.int64)
    stops = starts + spb
    m = np.empty(total, dtype=np.float64)
    cur = 0.0
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        if b > 0:
            cur += 0.001
        if b == 3:
            m[lo:hi] = cur + np.concatenate([
                np.linspace(0.0, 0.004, 6),
                np.linspace(0.006, 0.009, 36),
                np.linspace(0.011, 0.015, 6),
            ])
        else:
            m[lo:hi] = cur + np.linspace(0.0, 0.004, spb)
        cur = float(m[hi - 1])
    iv = endpoint_midpoint_intervals(m, starts, stops)
    h_true = _make_distinct_founders(rng, k, blocks, spb)
    lo3, hi3 = int(starts[3]), int(stops[3])
    h_inf = h_true.copy()
    h_inf[5, lo3:hi3] = h_true[1, lo3:hi3]

    n = 10 + 4 + 40 + 8
    dos = np.zeros((n, total), dtype=np.int64)
    idx = 0
    for _ in range(10):
        dos[idx] = h_true[0] + h_true[1]
        idx += 1
    for _ in range(4):
        dos[idx] = h_true[0] + h_true[5]
        dos[idx, lo3:hi3] = h_true[0, lo3:hi3] + h_true[1, lo3:hi3]
        idx += 1
    for _ in range(40):
        dos[idx] = h_true[2] + h_true[3]
        dos[idx, lo3 : lo3 + 6] = h_true[0, lo3 : lo3 + 6] + h_true[1, lo3 : lo3 + 6]
        dos[idx, lo3 + 6 : hi3 - 6] = h_true[0, lo3 + 6 : hi3 - 6] + h_true[4, lo3 + 6 : hi3 - 6]
        dos[idx, hi3 - 6 : hi3] = h_true[0, hi3 - 6 : hi3] + h_true[1, hi3 - 6 : hi3]
        idx += 1
    for s_i in range(8):
        dos[idx] = h_true[s_i % 4] + h_true[(s_i + 1) % 4]
        idx += 1
    gl, obs, coh = _gl_from_dosage(rng, dos, depth=12.0, error=0.004)
    mult = local_row_multiplicity(h_inf, starts, stops)

    rescue_calls = 0
    stats_calls = 0
    orig_r = gap_refit_mod._cavity_block_rescue
    orig_s = gap_refit_mod._cavity_block_stats

    def _spy_r(*args, **kwargs):
        nonlocal rescue_calls
        rescue_calls += 1
        return orig_r(*args, **kwargs)

    def _spy_s(*args, **kwargs):
        nonlocal stats_calls
        stats_calls += 1
        return orig_s(*args, **kwargs)

    gap_refit_mod._cavity_block_rescue = _spy_r
    gap_refit_mod._cavity_block_stats = _spy_s
    try:
        res_rel = cavity_zipper_unmask(
            h_inf, mult, gl, obs, coh, starts, stops, iv, COPYING_RATE, 0.01,
            GapRefitParameters(max_iterations=2), site_morgans=m, return_cavity=True,
        )
    finally:
        gap_refit_mod._cavity_block_rescue = orig_r
        gap_refit_mod._cavity_block_stats = orig_s

    # 2 frontier iters + 1 rescue pass + 1 whole-block verification pass (zero sub-bin self-leakage) == 4!
    assert rescue_calls == 1
    assert stats_calls == 4
    assert res_rel.iterations == 4
    expected_unm = np.zeros((k, blocks), dtype=np.bool_)
    assert_array_equal(res_rel.unmasked, expected_unm)

    # Returned cav, slots, delta_own, carrier_mass must match independent recomputation on final unmasked mask!
    res_nocav = cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv, COPYING_RATE, 0.01,
        GapRefitParameters(max_iterations=2), site_morgans=m, return_cavity=False,
    )
    assert_array_equal(res_nocav.unmasked, res_rel.unmasked)
    assert_allclose(res_nocav.delta_own, res_rel.delta_own, rtol=1e-9, atol=1e-10)
    assert_allclose(res_nocav.carrier_mass, res_rel.carrier_mass, rtol=1e-9, atol=1e-10)
    assert res_rel.subbins is not None and res_rel.cavity is not None
    sub = res_rel.subbins
    ef, eu, es = _emission_grid_with_code2(h_inf, gl, obs, coh, sub.starts, sub.stops)
    ref_cav = np.empty_like(ef)
    _fill_masked_emissions(
        h_inf, np.ascontiguousarray(res_rel.unmasked[:, sub.sub_to_block], dtype=np.bool_),
        ef, gl, obs, coh, sub.starts, sub.stops, ref_cav,
    )
    _carrier_weights(ref_cav, sub.intervals_morgans, COPYING_RATE, 0.01, GapRefitParameters().background_count_band)
    sub_recomb = block_recombination_probability(
        sub.intervals_morgans, COPYING_RATE, len(sub.starts), spans_morgans=sub.spans_morgans
    )
    cm_s, do_s, dm_s = _cavity_block_stats(ref_cav, ef, eu, es, sub_recomb)
    ref_cm, ref_do, _ = gap_refit_mod._aggregate_subbin_stats(
        cm_s, do_s, dm_s, sub.starts, sub.stops, sub.block_sub_starts, sub.block_sub_stops
    )
    assert_allclose(res_rel.cavity, ref_cav, rtol=1e-9, atol=1e-10)
    assert_allclose(res_rel.delta_own, ref_do, rtol=1e-9, atol=1e-10)
    assert_allclose(res_rel.carrier_mass, ref_cm, rtol=1e-9, atol=1e-10)

    # 2. _allele_class_ids(..., active_rows=~trial) excludes frontier-unmasked mult==1 rows sharing alleles!
    h_cls = np.array(
        [
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [1, 0, 1, 0],
        ],
        dtype=np.int8,
    )
    st_c = np.array([0], dtype=np.int64)
    sp_c = np.array([4], dtype=np.int64)
    act_c = np.array([True], dtype=np.bool_)
    # Row 2 is masked in trial (active_rows[2, 0] == False) -> must get -1, leaving only {0, 1} in class 0.
    cid_masked = _allele_class_ids(h_cls, st_c, sp_c, act_c, active_rows=np.array([[True], [True], [False], [True]]))
    assert cid_masked[0, 0] >= 0 and cid_masked[0, 0] == cid_masked[1, 0]
    assert cid_masked[2, 0] == -1 and cid_masked[3, 0] == -1
    # If rows 1 and 2 are both masked in trial, row 0 becomes a singleton -> receives -1!
    cid_single = _allele_class_ids(h_cls, st_c, sp_c, act_c, active_rows=np.array([[True], [False], [False], [True]]))
    assert np.all(cid_single == -1)

    # 3. Empty trial mask (not np.any(trial)) skips overwriting cav and skips redundant final rebuild on no-rescue!
    fx_sc = _build_stretch_fixture(seed=44409, mode="single_carrier")
    cw_calls = 0
    rescue_log_em_is_em_full = []
    orig_cw = gap_refit_mod._carrier_weights
    orig_br = gap_refit_mod._cavity_block_rescue

    def _spy_cw(*args, **kwargs):
        nonlocal cw_calls
        cw_calls += 1
        return orig_cw(*args, **kwargs)

    def _spy_br(log_em_arg, em_full_arg, *rest, **kwargs):
        rescue_log_em_is_em_full.append(log_em_arg is em_full_arg)
        return orig_br(log_em_arg, em_full_arg, *rest, **kwargs)

    gap_refit_mod._carrier_weights = _spy_cw
    gap_refit_mod._cavity_block_rescue = _spy_br
    try:
        u_sc = cavity_zipper_unmask(
            fx_sc["h_inf"], fx_sc["mult"], fx_sc["gl"], fx_sc["obs"], fx_sc["cohort"],
            fx_sc["starts"], fx_sc["stops"], fx_sc["intervals"], COPYING_RATE, 0.01, return_cavity=True,
        )
    finally:
        gap_refit_mod._carrier_weights = orig_cw
        gap_refit_mod._cavity_block_rescue = orig_br
    # Frontier converged with only dup cells unmasked (trial empty) -> passed em_full directly & zero extra _carrier_weights!
    assert rescue_log_em_is_em_full == [True]
    assert cw_calls == u_sc.iterations - 1  # -1 for the rescue pass; no extra final-sync _carrier_weights call!
