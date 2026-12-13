"""Cavity-zipper unmasking and 1-carrier non-dropout gap refit (Release 4.38 Front 2)."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import AssemblyProduct, ReleaseAxes, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel, materialise_released
from haplotype_reconstruction.science.assembly.alleles.cavity import (
    _carrier_weights_lanes,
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
