"""Cavity-zipper unmasking and 1-carrier non-dropout gap refit (Release 4.38 Front 2)."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import AssemblyProduct, ReleaseAxes, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel, materialise_released
from haplotype_reconstruction.science.assembly.alleles.cavity import (
    _emission_grid,
    _emission_grid_with_code2,
    block_recombination_probability,
    cavity_workspace_bytes,
)
from haplotype_reconstruction.science.assembly.alleles.gap_refit import (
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
    # Memory accounting scales quadratically in K+1 (two 4D grids, never cubic in K).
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
    assert ex_none["report"]["gap_refit"]["unmasked_blocks"] == 2
    assert ex_none["report"]["gap_refit"]["recovered_blocks"] == 2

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
    assert ex_zero["report"]["gap_refit"]["unmasked_blocks"] == 0
    assert ex_zero["report"]["gap_refit"]["appended_rows"] == 0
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
