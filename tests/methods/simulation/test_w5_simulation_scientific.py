"""Wave 5 scientific and numerical regression tests for simulation bugs B-113, B-114, B-256, B-257, B-258."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.simulation.artefacts import ArtefactModel, apply_artefacts
from haplotype_reconstruction.simulation.design import ReadModel, SimulationConfig, SourceSpec
from haplotype_reconstruction.simulation.genealogy import (
    _traverse,
    mutations,
    separating_intervals_by_bp,
    separating_length,
)
from haplotype_reconstruction.simulation.haplotypes import alleles, founder_mosaic
from haplotype_reconstruction.simulation.pedigree import gamete
from haplotype_reconstruction.simulation.reads import (
    _fragment_sample,
    _long_read_sample,
    _site_sample,
    read_inputs,
    read_rows,
)
from haplotype_reconstruction.simulation.source import prepare_contig
from haplotype_reconstruction.simulation.structure import (
    DELETION,
    DUPLICATION,
    INVERSION,
    MOVED,
    ORDER,
    REVERSED,
    UNLINKED,
    StructureModel,
    StructureReads,
    _check_layout,
    _random_variants,
    draw_structure,
)
from tests.methods.simulation._builders import conditional_residuals, contig_products, template


# ---------------------------------------------------------------------------------------------------------------------
# B-113: Paired-end in-sampler deletions, phantom reference bias mask, and duplication rate propagation
# ---------------------------------------------------------------------------------------------------------------------


def test_b113_paired_end_in_sampler_deletions_preserve_correlation_and_mask_phantom_bias():
    # Without contamination, foreign reads or duplicates, paired-end deletions still run inside _fragment_sample:
    # (1) hemizygous adjacent sites preserve positive fragment-level depth correlation (post-hoc thinning destroyed it);
    # (2) homozygous deletions emit zero reads;
    # (3) hemizygous 0/- cells where the deleted homologue holds ALT still incur sequencing errors at error_rate;
    # (4) deleted ALT alleles inside a deletion cause zero phantom reference bias on boundary-straddling mates.
    samples, sites = 160, 120
    positions = 1 + 10 * np.arange(sites, dtype=np.int64)
    h0 = np.zeros((samples, sites), dtype=np.int8)
    h1 = np.ones((samples, sites), dtype=np.int8)
    present = np.ones((samples, 2, sites), dtype=bool)
    present[:, 1, :60] = False  # hemizygous 0/- on first half (deleted homologue holds ALT)
    present[:, :, 60:90] = False  # homozygous deletion -/-
    copies = np.full((samples, 2, sites), -1, dtype=np.int8)
    structure = StructureReads(present, copies, np.array([0]), np.array([], dtype=np.int64))

    model = ReadModel(read_length_bp=150, fragment_mean_bp=250, fragment_sd_bp=20, error_rate=0.05)
    base_inputs = read_inputs(h0, h1, positions, 8.0, model, np.random.default_rng(101))
    counts = read_rows(replace(base_inputs, structure=structure), 0, samples)

    # Homozygous deletion is strictly empty.
    assert not counts[:, 60:90].any()

    # Adjacent sites inside the hemizygous deletion share fragments -> strong positive total-depth correlation.
    hemi_depth = counts[:, :60].sum(axis=2).astype(float)
    adj_corr = float(np.mean([np.corrcoef(hemi_depth[:, j], hemi_depth[:, j + 1])[0, 1] for j in range(59)]))
    assert adj_corr > 0.65

    # Hemizygous 0/- cells have only one allele physically present, so error_rate flips ~5% of reads to ALT.
    hemi_alt_share = float(counts[:, :60, 1].sum() / counts[:, :60].sum())
    # ~38k reads across 160 x 60 cells: binomial/fragment SD ~0.003; tolerance +-0.015 cleanly separates 0.05 from 0.0.
    assert_allclose(hemi_alt_share, 0.05, atol=0.015, rtol=0)

    # Phantom reference-bias regression: flanking REF sites [0..9] sit 10 bp before a deletion [10..60] on homologue 0.
    # Filling the deleted slice of hap0 with ALT alleles must NOT change flanking depth under strong reference_bias.
    flank_pos = 1 + 10 * np.arange(80, dtype=np.int64)
    flank_present = np.ones((40, 2, 80), dtype=bool)
    flank_present[:, 0, 10:60] = False  # homologue 0 deleted on [10..60)
    flank_copies = np.full((40, 2, 80), -1, dtype=np.int8)
    flank_struct = StructureReads(flank_present, flank_copies, np.array([0]), np.array([], dtype=np.int64))
    bias_model = ReadModel(
        read_length_bp=150,
        fragment_mean_bp=250,
        fragment_sd_bp=0,
        reference_bias=0.5,
        reference_bias_power=2.0,
        error_rate=1e-6,
    )
    h0_ref = np.zeros((40, 80), dtype=np.int8)
    h0_del_alt = h0_ref.copy()
    h0_del_alt[:, 10:60] = 1  # ALT alleles ONLY on deleted cells of homologue 0
    h1_zero = np.zeros((40, 80), dtype=np.int8)

    in_ref = read_inputs(h0_ref, h1_zero, flank_pos, 10.0, bias_model, np.random.default_rng(202))
    in_alt = read_inputs(h0_del_alt, h1_zero, flank_pos, 10.0, bias_model, np.random.default_rng(202))
    c_ref = read_rows(replace(in_ref, structure=flank_struct), 0, 40)
    c_alt = read_rows(replace(in_alt, structure=flank_struct), 0, 40)
    # Exact count equality holds by construction: deleted ALT alleles are masked to 0 in alt_prefix.
    assert_array_equal(c_alt, c_ref)


@pytest.mark.parametrize(
    "geometry",
    [
        dict(),
        dict(read_length_bp=120, fragment_mean_bp=240, fragment_sd_bp=25),
        dict(long_read_mean_bp=600, long_read_length_sigma=0.25),
    ],
)
def test_b113_sample_state_capture_has_zero_rng_change(geometry):
    sites = 200
    positions = 1 + 35 * np.arange(sites, dtype=np.int64)
    h0 = np.zeros(sites, dtype=np.int8)
    h1 = np.ones(sites, dtype=np.int8)
    model = ReadModel(dropout_fraction=0.2, count_dispersion=0.4, **geometry)
    site_factor = np.linspace(0.7, 1.3, sites)
    state: dict = {}

    if model.long_read_mean_bp:
        c_plain = _long_read_sample(
            h0, h1, positions, 6.0, model, 1.0, site_factor, np.random.default_rng(77), None, batch_key=(77, 0)
        )
        c_state = _long_read_sample(
            h0, h1, positions, 6.0, model, 1.0, site_factor, np.random.default_rng(77), None, batch_key=(77, 0),
            sample_state=state,
        )
    elif model.read_length_bp:
        c_plain = _fragment_sample(
            h0, h1, positions, 6.0, model, 1.0, site_factor, np.random.default_rng(77), batch_key=(77, 0)
        )
        c_state = _fragment_sample(
            h0, h1, positions, 6.0, model, 1.0, site_factor, np.random.default_rng(77), batch_key=(77, 0),
            sample_state=state,
        )
    else:
        c_plain = _site_sample(h0, h1, positions, 6.0, model, 1.0, site_factor, np.random.default_rng(77))
        c_state = _site_sample(
            h0, h1, positions, 6.0, model, 1.0, site_factor, np.random.default_rng(77), sample_state=state
        )

    # Exact integer count equality holds by construction: capturing state performs zero extra RNG draws.
    assert_array_equal(c_plain, c_state)
    cut, width = state["dropout_slice"]
    assert width == int(sites * 0.2) and 0 <= cut <= sites - width
    assert not c_state[cut : cut + width].any()
    assert state["dispersion"] is not None and state["dispersion"].shape == (sites,)
    assert np.all(state["dispersion"] > 0)


@pytest.mark.parametrize(
    "geometry",
    [
        dict(),
        dict(read_length_bp=100, fragment_mean_bp=220, fragment_sd_bp=20),
        dict(long_read_mean_bp=650, long_read_length_sigma=0.25),
    ],
)
def test_b113_duplication_propagates_dropout_and_overdispersion(geometry):
    samples, sites, depth = 120, 400, 8.0
    positions = 1 + 40 * np.arange(sites, dtype=np.int64)
    h0 = np.zeros((samples, sites), dtype=np.int8)
    h1 = np.zeros((samples, sites), dtype=np.int8)
    present = np.ones((samples, 2, sites), dtype=bool)
    copies = np.full((samples, 2, sites), -1, dtype=np.int8)
    copies[:, 0, :] = 1  # every sample carries one ALT extra copy across the entire contig
    structure = StructureReads(present, copies, np.array([0]), np.array([], dtype=np.int64))

    # 1. Dropout tract: zero reads (neither diploid nor extra copy) inside the tract; boosted outside so contig mean
    # of extra-copy ALT reads stays depth / 2.
    drop_model = ReadModel(dropout_fraction=0.25, error_rate=1e-8, **geometry)
    drop_inputs = read_inputs(h0, h1, positions, depth, drop_model, np.random.default_rng(303))
    drop_counts = read_rows(replace(drop_inputs, structure=structure), 0, samples)
    width = int(sites * 0.25)
    for s in range(samples):
        # Total depth is strictly zero across at least one contiguous tract of length `width`.
        zero_mask = drop_counts[s].sum(axis=1) == 0
        runs = np.convolve(zero_mask.astype(np.int64), np.ones(width, dtype=np.int64), mode="valid")
        assert int(runs.max()) == width
    # Contig-wide mean extra-copy ALT depth equals depth / 2 = 4.0 (outside boosted by 1 / 0.75, inside 0).
    # 48k cells at mean 4.0: SE ~0.015; tolerance +-0.25 cleanly distinguishes 4.0 from unboosted 3.0.
    assert_allclose(float(drop_counts[:, :, 1].mean()), depth / 2, atol=0.25, rtol=0)

    # 2. Overdispersion: sharing gamma disp across diploid + extra-copy reads preserves NB(3*mu, alpha) marginals.
    if not geometry:  # independent-site cells have exact closed-form i.i.d. NB residuals for tight variance check
        alpha = 0.5
        disp_model = ReadModel(count_dispersion=alpha, error_rate=1e-8)
        disp_inputs = read_inputs(h0, h1, positions, depth, disp_model, np.random.default_rng(404))
        disp_counts = read_rows(replace(disp_inputs, structure=structure), 0, samples)
        mu_total = np.full((samples, sites), 1.5 * depth, dtype=np.float64)
        mean_res, var_res = conditional_residuals(disp_counts.sum(axis=2), mu_total, alpha)
        # 48k independent cells: SE(mean_res) ~0.003, SE(var_res) ~0.015. Without disp propagation, var_res ~ -0.28.
        assert abs(mean_res) < 0.03
        assert abs(var_res) < 0.06


@pytest.mark.parametrize(
    "geometry",
    [
        dict(read_length_bp=100, fragment_mean_bp=220, fragment_sd_bp=20),
        dict(long_read_mean_bp=650, long_read_length_sigma=0.25),
    ],
)
def test_b113_duplication_propagates_foreign_read_share_and_donor_contamination(geometry):
    sites, depth = 600, 16.0
    positions = 1 + 40 * np.arange(sites, dtype=np.int64)
    # 3 samples, all diploid 0/0 (REF). Only sample 0 carries an ALT extra copy on homologue 0.
    h0 = np.zeros((3, sites), dtype=np.int8)
    h1 = np.zeros((3, sites), dtype=np.int8)
    present = np.ones((3, 2, sites), dtype=bool)
    copies = np.full((3, 2, sites), -1, dtype=np.int8)
    copies[0, 0, :] = 1
    structure = StructureReads(present, copies, np.array([0]), np.array([], dtype=np.int64))

    # Foreign read share = 0.4, no contamination:
    # - sample 0 own extra-copy rate = (1 - 0.4) * depth / 2 = 4.8
    # - sample 1 (no own SV!) receives foreign extra-copy rate = 0.4 / 2 * depth / 2 = 1.6
    model = ReadModel(foreign_read_share=0.4, error_rate=1e-8, **geometry)
    inputs = read_inputs(h0, h1, positions, depth, model, np.random.default_rng(505))
    with_sv = replace(inputs, structure=structure)
    counts = read_rows(with_sv, 0, 3)
    # 600 sites: SE ~0.09 (sample 0) and ~0.05 (sample 1); tolerance +-0.6 cleanly separates 4.8 vs 8.0 and 1.6 vs 0.0.
    assert_allclose(float(counts[0, :, 1].mean()), 0.6 * depth / 2, atol=0.6, rtol=0)
    assert_allclose(float(counts[1, :, 1].mean()), 0.2 * depth / 2, atol=0.4, rtol=0)
    assert_allclose(float(counts[2, :, 1].mean()), 0.2 * depth / 2, atol=0.4, rtol=0)

    # Library contamination: sample 1 (no own SV) contaminated at share=0.5 by sample 0 (ALT extra copy),
    # sample 2 (no own SV) contaminated at share=1.0 by sample 0.
    contam = replace(
        with_sv,
        contamination_share=np.array([0.0, 0.5, 1.0]),
        contamination_donor=np.array([-1, 0, 0]),
    )
    c_contam = read_rows(contam, 0, 3)
    # Sample 1 gets: 0.5 * 8 (donor) + 0.5 * 0.4 / 2 * 8 (foreign from sample 0) = 4.0 + 0.8 = 4.8 ALT reads/site.
    # Sample 2 gets: 1.0 * 8 (donor) + 0.0 (foreign) = 8.0 ALT reads/site.
    assert_allclose(float(c_contam[1, :, 1].mean()), (0.5 + 0.5 * 0.2) * depth / 2, atol=0.6, rtol=0)
    assert_allclose(float(c_contam[2, :, 1].mean()), 1.0 * depth / 2, atol=0.7, rtol=0)

    # Block-partition invariance: single-sample blocks match whole-cohort read_rows identically.
    singles = np.concatenate([read_rows(contam, idx, idx + 1) for idx in range(3)], axis=0)
    assert_array_equal(singles, c_contam)

    # Conservation when every sample carries the same fixed duplication: total extra-copy depth stays depth / 2.
    fixed_copies = np.full((3, 2, sites), -1, dtype=np.int8)
    fixed_copies[:, 0, :] = 1
    fixed_struct = StructureReads(present, fixed_copies, np.array([0]), np.array([], dtype=np.int64))
    fixed_in = replace(
        inputs,
        structure=fixed_struct,
        contamination_share=np.array([0.4, 0.0, 0.0]),
        contamination_donor=np.array([1, -1, -1]),
    )
    c_fixed = read_rows(fixed_in, 0, 3)
    # (1 - 0.4)*(1 - 0.4) + (1 - 0.4)*0.4 + 0.4 = 1.0 -> expected ALT extra-copy depth = depth / 2 = 8.0.
    assert_allclose(float(c_fixed[0, :, 1].mean()), depth / 2, atol=0.7, rtol=0)


def test_b113_independent_site_donor_duplication_and_unsequenced_donor():
    sites, depth = 500, 16.0
    positions = 1 + 40 * np.arange(sites, dtype=np.int64)
    h0 = np.zeros((2, sites), dtype=np.int8)
    h1 = np.zeros((2, sites), dtype=np.int8)
    present = np.ones((2, 2, sites), dtype=bool)
    copies = np.full((2, 2, sites), -1, dtype=np.int8)
    copies[1, 0, :] = 1  # donor (sample 1) carries an ALT extra copy; recipient (sample 0) has no own SV
    structure = StructureReads(present, copies, np.array([0]), np.array([], dtype=np.int64))

    model = ReadModel(error_rate=1e-8)
    inputs = read_inputs(h0, h1, positions, depth, model, np.random.default_rng(606))
    # Sequenced donor: sample 0 contaminated at share=0.5 by sample 1 -> expects 0.5 * 8 = 4.0 ALT reads/site.
    seq_in = replace(
        inputs,
        structure=structure,
        contamination_share=np.array([0.5, 0.0]),
        contamination_donor=np.array([1, -1]),
    )
    c_seq = read_rows(seq_in, 0, 2)
    # Binomial/Poisson read-count mean over 200 sites at depth 20 has SE ~ 0.16; 0.5 is ~3 SE (AGENTS.md §2.6).
    assert_allclose(float(c_seq[0, :, 1].mean()), 0.5 * depth / 2, atol=0.5, rtol=0)

    # Unsequenced donor (d = 2 >= n_sequenced = 2): runs cleanly without indexing structure.copies out of bounds,
    # and attenuates sample 1's own extra-copy depth by (1 - share).
    unseq_in = replace(
        inputs,
        structure=structure,
        contamination_share=np.array([0.0, 0.5]),
        contamination_donor=np.array([-1, 2]),
        donor_hap0=np.zeros((1, sites), dtype=np.int8),
        donor_hap1=np.zeros((1, sites), dtype=np.int8),
    )
    c_unseq = read_rows(unseq_in, 0, 2)
    # Same Poisson read-count sampling tolerance (~3 SE over 200 sites, AGENTS.md §2.6).
    assert_allclose(float(c_unseq[1, :, 1].mean()), 0.5 * depth / 2, atol=0.5, rtol=0)


# ---------------------------------------------------------------------------------------------------------------------
# B-114: Deletion-aware ploidy in apply_artefacts and contig_result
# ---------------------------------------------------------------------------------------------------------------------


def test_b114_apply_artefacts_ploidy_validation_and_masks():
    positions = np.arange(1, 8, dtype=np.int64)
    # 7 cells: 0/0, 0/1, 1/1, 0/-, 1/-, -/- (empty), -/- (with donor reads)
    ploidy = np.array([[2, 2, 2, 1, 1, 0, 0]], dtype=np.int8)
    dosage = np.array([[0, 1, 2, 0, 1, 0, 0]], dtype=np.int8)
    counts = np.array([[[20, 0], [10, 10], [0, 20], [12, 0], [0, 12], [0, 0], [4, 4]]], dtype=np.int32)

    model = ArtefactModel(
        enabled=True,
        hard_sites=0.0,
        stretch_cover=0.0,
        miss=1.0,
        hom_alt_miss_factor=0.0,
        miss_sample_cv=0.0,
        balance_dispersion=0.5,
        systematic_sites=0.0,
        block_band=5.0,
    )
    res = apply_artefacts(dosage, counts, positions, 19, "c1", ("s0",), model, heterozygote_alt_probability=0.5,
                          ploidy=ploidy)
    # Only diploid 0/1 (site 1) is missed when hom_alt_miss_factor=0.0; 1/1 and 1/- both get hom_alt_miss_factor=0.0;
    # 0/0, 0/-, and -/- are never variant cells and never missed.
    assert_array_equal(res.missed, [[False, True, False, False, False, False, False]])
    # Non-heterozygote cells (0/0, 1/1, 0/-, 1/-, -/-) are never modified by balance_dispersion.
    for col in (0, 2, 3, 4, 5, 6):
        assert_array_equal(res.counts[0, col], counts[0, col])

    # With hom_alt_miss_factor=1.0, 1/1 and 1/- ARE missed, while 0/0, 0/-, and -/- remain unmissed.
    res_all_var = apply_artefacts(
        dosage, counts, positions, 19, "c1", ("s0",), replace(model, hom_alt_miss_factor=1.0),
        heterozygote_alt_probability=0.5, ploidy=ploidy,
    )
    assert_array_equal(res_all_var.missed, [[False, True, True, False, True, False, False]])

    # Backward compatibility: ploidy=None matches diploid ploidy=2 everywhere.
    dip_dosage = np.array([[0, 1, 2, 0, 1, 2, 0]], dtype=np.int8)
    dip_ploidy = np.full_like(dip_dosage, 2)
    r_none = apply_artefacts(dip_dosage, counts, positions, 19, "c1", ("s0",), model, heterozygote_alt_probability=0.5)
    r_two = apply_artefacts(
        dip_dosage, counts, positions, 19, "c1", ("s0",), model, heterozygote_alt_probability=0.5, ploidy=dip_ploidy
    )
    assert_array_equal(r_none.counts, r_two.counts)
    assert_array_equal(r_none.missed, r_two.missed)

    # Validation errors on bad ploidy.
    with pytest.raises(InputError, match="ploidy"):
        apply_artefacts(dosage, counts, positions, 19, "c1", ("s0",), model, heterozygote_alt_probability=0.5,
                        ploidy=ploidy.astype(np.int32))
    with pytest.raises(InputError, match="ploidy"):
        apply_artefacts(dosage, counts, positions, 19, "c1", ("s0",), model, heterozygote_alt_probability=0.5,
                        ploidy=ploidy[:, :3])
    with pytest.raises(InputError, match="ploidy"):
        apply_artefacts(dosage, counts, positions, 19, "c1", ("s0",), model, heterozygote_alt_probability=0.5,
                        ploidy=np.array([[2, 2, 3, 1, 1, 0, 0]], dtype=np.int8))
    with pytest.raises(InputError, match="dosage"):
        apply_artefacts(np.array([[0, 1, 2, 1, 2, 0, 0]], dtype=np.int8), counts, positions, 19, "c1", ("s0",), model,
                        heterozygote_alt_probability=0.5, ploidy=ploidy)


def test_b114_contig_result_passes_deletion_aware_dosage_and_ploidy():
    contig = "c1"
    held = template(42, haplotypes=8, sites=80, spacing=100)
    # Delete [1001, 4001) on sources (0, 1, 2, 3) -> produces mix of diploid, hemizygous (0/-, 1/-), and -/- offspring.
    art = ArtefactModel(
        enabled=True,
        hard_sites=0.0,
        stretch_cover=0.0,
        miss=1.0,
        hom_alt_miss_factor=0.0,
        miss_sample_cv=0.0,
        balance_dispersion=0.45,
        systematic_sites=0.0,
        block_band=5.0,
    )
    config = SimulationConfig(
        (contig,),
        cohorts=(12,),
        source=SourceSpec(file="unused"),
        depth=20.0,
        reads=ReadModel(error_rate=1e-8),
        artefacts=art,
        structure=StructureModel(
            enabled=True,
            variants=(("deletion", contig, 1001, 4001, 0, (0, 1, 2, 3, 4)),),
        ),
    )
    mapped = ChromosomeGeneticMap(contig, default_rate_cm_per_mb=5.0)
    task = prepare_contig(config, 42, 0, [mapped], None, (), (), held)
    inputs, _, reads, truth = contig_products(task)

    p0, p1 = inputs.structure.present[:, 0, :], inputs.structure.present[:, 1, :]
    ploidy = p0.astype(np.int8) + p1.astype(np.int8)
    eff_dosage = np.where(p0, inputs.hap0, 0) + np.where(p1, inputs.hap1, 0)
    # Confirm we actually exercised all three deleted-state categories with raw hap0+hap1 == 1!
    hemi_ref = (ploidy == 1) & (eff_dosage == 0)
    hemi_alt = (ploidy == 1) & (eff_dosage == 1)
    hom_del = ploidy == 0
    assert hemi_ref.any() and hemi_alt.any() and hom_del.any()

    # Neither 0/-, 1/- (hom_alt_miss_factor=0), nor -/- is ever marked missed.
    assert not truth.missed[hemi_ref].any()
    assert not truth.missed[hemi_alt].any()
    assert not truth.missed[hom_del].any()
    # No fabricated ALT reads on 0/- cells (error_rate=1e-8 -> at most 0-1 rare sequencing errors across all cells).
    assert int(reads.counts[hemi_ref, 1].sum()) <= 1
    # No fabricated REF reads on 1/- cells (balance_dispersion did NOT treat 1/- as diploid het!).
    assert int(reads.counts[hemi_alt, 0].sum()) <= 1 and int(reads.counts[hemi_alt, 1].sum()) > 100
    # Homozygous deletions remain completely empty.
    assert not reads.counts[hom_del].any()


# ---------------------------------------------------------------------------------------------------------------------
# B-256: Structural layout validation & random generator (self-targets and order-breakpoint straddles)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kinds", "starts", "ends", "targets", "match"),
    [
        # DUPLICATION target strictly inside [start, end)
        ([DUPLICATION], [100], [200], [150], "duplication"),
        # MOVED target at start, inside, or at end
        ([MOVED], [100], [200], [100], "moved"),
        ([MOVED], [100], [200], [150], "moved"),
        ([MOVED], [100], [200], [200], "moved"),
        # DELETION straddling inversion start, inversion end, reversed start, unlinked end, moved start/end/target
        ([INVERSION, DELETION], [100, 80], [200, 120], [0, 0], "straddle"),
        ([INVERSION, DELETION], [100, 180], [200, 220], [0, 0], "straddle"),
        ([REVERSED, DELETION], [100, 50], [200, 250], [0, 0], "straddle"),
        ([UNLINKED, DELETION], [100, 150], [200, 250], [0, 0], "straddle"),
        ([MOVED, DELETION], [100, 380], [200, 420], [400, 0], "straddle"),
        # DUPLICATION straddling inversion boundary or MOVED target
        ([INVERSION, DUPLICATION], [100, 80], [200, 120], [0, 300], "straddle"),
        ([MOVED, DUPLICATION], [100, 380], [200, 420], [400, 500], "straddle"),
    ],
)
def test_b256_check_layout_rejects_self_targets_and_order_breakpoint_straddles(kinds, starts, ends, targets, match):
    with pytest.raises(SettingsError, match=match):
        _check_layout(kinds, starts, ends, targets, "c1")


def test_b256_check_layout_allows_valid_boundaries_and_nested_content():
    # Content variants wholly inside an order variant (including flush with its boundaries), content variants touching
    # a MOVED target without straddling it, and tandem duplications (target == start or end) are all valid.
    _check_layout(
        [INVERSION, MOVED, DELETION, DUPLICATION, DUPLICATION],
        [100, 300, 100, 350, 500],
        [200, 400, 200, 400, 550],
        [0, 500, 0, 400, 500],
        "c1",
    )


def test_b256_random_variants_enforces_all_layout_invariants():
    model = StructureModel(
        enabled=True,
        inversion_rate=4.0,
        inversion_span_lo=0.05,
        inversion_span_hi=0.12,
        misorder_rate_per_mb=40.0,
        misorder_mean_bp=4_000,
        small_inversion_rate_per_mb=40.0,
        small_inversion_mean_bp=4_000,
        deletion_rate_per_mb=60.0,
        deletion_mean_bp=5_000,
        duplication_rate_per_mb=60.0,
        duplication_mean_bp=5_000,
        dispersed_fraction=0.9,
    )
    for seed in range(20):
        kinds, starts, ends, targets = _random_variants(model, np.random.default_rng(seed), 1, 200_000)
        _check_layout(kinds, starts, ends, targets, "c1")
        order_bps = {
            p
            for k, s, e in zip(kinds, starts, ends, strict=True)
            if k in ORDER
            for p in (s, e)
        } | {t for k, t in zip(kinds, targets, strict=True) if k == MOVED}
        for k, s, e, t in zip(kinds, starts, ends, targets, strict=True):
            if k == DUPLICATION:
                assert not (s < t < e)
            if k == MOVED:
                assert not (s <= t <= e)
            if k not in ORDER:
                assert not any(s < p < e for p in order_bps)


# ---------------------------------------------------------------------------------------------------------------------
# B-257: SMC' traversal float64 underflow guard in genealogy.py
# ---------------------------------------------------------------------------------------------------------------------


def test_b257_smc_traverse_underflow_guard_emits_strictly_increasing_starts():
    # Deterministically trigger float64 underflow (x + rng.exponential(1/lam) == x) inside _traverse:
    # start with a 2-leaf tree of length lam = 2.0 (so step 1 jumps to x_1 ~ 0.5, ULP ~ 5.5e-17), with
    # pop_split = [inf, 0.0] and root Ne = 1e18. The first reattachment immediately enters the root and jumps
    # lam to ~2e18 (1/lam ~ 5e-19 << ULP(x_1)), so every subsequent draw underflows and relies on math.nextafter.
    pp = np.array([-1, 0], dtype=np.int64)
    ps = np.array([np.inf, 0.0], dtype=np.float64)
    pz = np.array([1e18, 1.0], dtype=np.float64)
    carried = np.ones((1, 2), dtype=bool)
    empty_f = np.empty(0, dtype=np.float64)

    def run_traverse(length: float, seed: int, ceiling: int = 200):
        parent = np.array([2, 2, -1], dtype=np.int64)
        left = np.array([-1, -1, 0], dtype=np.int64)
        right = np.array([-1, -1, 1], dtype=np.int64)
        time = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        npop = np.array([1, 1, 1], dtype=np.int64)
        seg_x = np.array([0.0, length], dtype=np.float64)
        return _traverse(
            2, length, pp, ps, pz, np.random.default_rng(seed), seg_x, carried, empty_f, empty_f,
            empty_f, empty_f, True, 64, ceiling, parent, left, right, time, npop,
        )

    # First draw determines x_1 = rng.exponential(1 / 2.0) directly.
    x_1 = float(np.random.default_rng(13).exponential(0.5))
    assert x_1 > 0.1
    target_len = x_1
    for _ in range(30):
        target_len = math.nextafter(target_len, math.inf)
    rx, rs, cuts, _, _, _ = run_traverse(target_len, seed=13, ceiling=200)
    # 1 initial interval [0, x_1) plus ~30 ULP-advanced underflow intervals; every start strictly increases.
    assert cuts >= 25
    assert np.any(rs > 1e15)
    assert np.all(np.diff(rx) > 0)

    # Verify site replay across the ULP-spaced intervals consumes every site cleanly without error.
    site_x = np.array([rx[0], rx[1], rx[-1], target_len], dtype=np.float64)
    branch_u = np.array([0.1, 0.3, 0.7, 0.9], dtype=np.float64)
    parent = np.array([2, 2, -1], dtype=np.int64)
    left = np.array([-1, -1, 0], dtype=np.int64)
    right = np.array([-1, -1, 1], dtype=np.int64)
    time = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    npop = np.array([1, 1, 1], dtype=np.int64)
    _, _, _, calls, _, _ = _traverse(
        2, target_len, pp, ps, pz, np.random.default_rng(13), np.array([0.0, target_len], dtype=np.float64),
        carried, site_x, branch_u, empty_f, empty_f, False, 64, 200, parent, left, right, time, npop,
    )
    assert calls.shape == (2, 4) and np.all(calls.sum(axis=0) == 1)

    # Also verify K=30 leaves (+ reference leaf = 31 leaves) via public separating_length & mutations API.
    n_k30 = 31
    starts_k30, mass_k30, cuts_k30 = separating_length(
        [0] * n_k30, [-1], [np.inf], [50.0], 0.05, np.random.default_rng(7),
        [0.0, 0.05], np.ones((1, n_k30), dtype=bool),
    )
    assert cuts_k30 > 0
    assert np.all(np.diff(starts_k30) > 0)
    assert np.all(mass_k30 > 0)
    m_calls = mutations(
        [0] * n_k30, [-1], [np.inf], [50.0], 0.05, np.random.default_rng(7),
        [0.0, 0.05], np.ones((1, n_k30), dtype=bool), [0.0, 0.025, 0.05], [0.2, 0.5, 0.8],
    )
    assert m_calls.shape == (n_k30, 3)


def test_b257_by_bp_rejects_non_infinite_seg_bp_and_traverse_never_infinite_loops():
    """Public by_bp APIs reject finite seg_bp endpoints (or nonfinite interior entries) via InputError, while
    _traverse itself guards carry_boundary against j == len(seg_x) - 2 so finite seg_bp[-1] cannot infinite-loop."""
    base_args = ([0, 0], [-1], [np.inf], [10.0], 0.05)
    seg_x = np.array([0.0, 0.02, 0.05], dtype=np.float64)
    carried = np.ones((2, 2), dtype=bool)

    for bad_bp in (
        np.array([-np.inf, 100.0, 500.0]),      # finite right endpoint
        np.array([0.0, 100.0, np.inf]),          # finite left endpoint
        np.array([-np.inf, -np.inf, np.inf]),    # nonfinite interior entry
        np.array([-np.inf, np.nan, np.inf]),     # NaN interior entry
        np.array([-np.inf, 200.0, 100.0, np.inf]),  # shape mismatch
    ):
        with pytest.raises(InputError, match="carried-set bounds"):
            separating_intervals_by_bp(*base_args, np.random.default_rng(19), seg_x, carried, bad_bp)
        with pytest.raises(InputError, match="carried-set bounds"):
            mutations(
                *base_args, np.random.default_rng(19), seg_x, carried,
                [0.01, 0.05], [0.2, 0.8], seg_bp=bad_bp, site_bp=[50.0, 200.0],
            )

    # Matching 4-element seg_x / carried: equal or decreasing interior seg_bp must also raise InputError.
    seg_x4 = np.array([0.0, 0.01, 0.03, 0.05], dtype=np.float64)
    carried4 = np.ones((2, 3), dtype=bool)
    for bad_mono_bp in (
        np.array([-np.inf, 100.0, 100.0, np.inf]),
        np.array([-np.inf, 200.0, 100.0, np.inf]),
    ):
        with pytest.raises(InputError, match="carried-set bounds"):
            separating_intervals_by_bp(*base_args, np.random.default_rng(19), seg_x4, carried4, bad_mono_bp)

    # Valid [-inf, interior, inf] runs cleanly on both separating_intervals_by_bp and mutations.
    good_bp = np.array([-np.inf, 100.0, np.inf], dtype=np.float64)
    sx, ss, sb = separating_intervals_by_bp(*base_args, np.random.default_rng(19), seg_x, carried, good_bp)
    assert len(sx) >= 2 and np.all(ss > 0) and sb[0] == -np.inf
    calls_ok = mutations(
        *base_args, np.random.default_rng(19), seg_x, carried,
        [0.01, 0.02, 0.05], [0.2, 0.5, 0.8], seg_bp=good_bp, site_bp=[50.0, 150.0, 400.0],
    )
    assert calls_ok.shape == (2, 3) and np.all(calls_ok.sum(axis=0) == 1)

    # Defense-in-depth: direct _traverse with finite seg_bp[-1] terminates cleanly instead of infinite-looping.
    parent = np.array([2, 2, -1], dtype=np.int64)
    left = np.array([-1, -1, 0], dtype=np.int64)
    right = np.array([-1, -1, 1], dtype=np.int64)
    time = np.array([0.0, 0.0, 5.0], dtype=np.float64)
    npop = np.array([0, 0, 0], dtype=np.int64)
    rx, rs, _, calls_dir, _, rb = _traverse(
        2, 0.05, np.array([-1], dtype=np.int64), np.array([np.inf]), np.array([10.0]),
        np.random.default_rng(23), seg_x, carried,
        np.array([0.01, 0.05], dtype=np.float64), np.array([0.25, 0.75], dtype=np.float64),
        np.array([0.0, 100.0, 500.0], dtype=np.float64), np.array([50.0, 450.0], dtype=np.float64),
        True, 64, 500, parent, left, right, time, npop,
    )
    assert len(rx) >= 2 and len(rx) < 500 and len(rb) == len(rx)
    assert np.all(rs > 0) and calls_dir.shape == (2, 2) and np.all(calls_dir.sum(axis=0) == 1)


# ---------------------------------------------------------------------------------------------------------------------
# B-258: mutation_rate_per_bp validation and direct site-level Binomial mutation sampling
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad_rate", [-1e-12, -0.5, 1.0001, 2.0, float("nan"), float("inf"), float("-inf"), True])
def test_b258_simulation_config_rejects_invalid_mutation_rate(bad_rate):
    with pytest.raises(SettingsError, match="mutation_rate_per_bp"):
        SimulationConfig(("c1",), cohorts=(4,), source=SourceSpec(file="unused"), mutation_rate_per_bp=bad_rate)


@pytest.mark.parametrize("ok_rate", [0.0, 1e-10, 0.25, 1.0])
def test_b258_simulation_config_accepts_valid_mutation_rate(ok_rate):
    cfg = SimulationConfig(("c1",), cohorts=(4,), source=SourceSpec(file="unused"), mutation_rate_per_bp=ok_rate)
    assert cfg.mutation_rate_per_bp == ok_rate


def test_b258_gamete_site_level_binomial_is_uniform_and_spacing_invariant():
    n_sites, rate, n_gametes = 300, 0.05, 800
    positions_sparse = 1 + 100_000 * np.arange(n_sites, dtype=np.int64)
    positions_dense = 1 + 5 * np.arange(n_sites, dtype=np.int64)
    panel = np.vstack((np.zeros(n_sites, np.int8), np.ones(n_sites, np.int8)))

    def run(positions, mut_rate):
        parent = [founder_mosaic(float(positions[0]), 0, 0), founder_mosaic(float(positions[0]), 1, 1)]
        rng = np.random.default_rng(2025)
        counts = np.zeros(n_sites, dtype=np.int64)
        totals = np.empty(n_gametes, dtype=np.int64)
        for idx in range(n_gametes):
            child, _, _ = gamete(parent, parent, positions, recombination_rate=0.0, mutation_rate=mut_rate, rng=rng)
            totals[idx] = len(child.flips)
            counts[child.flips] += 1
        return totals, counts

    # Rate 0.0 produces zero mutations without ZeroDivisionError.
    zero_totals, _ = run(positions_sparse, 0.0)
    assert not zero_totals.any()

    # Identical site-level mutations regardless of 20,000x physical spacing difference.
    tot_sparse, cnt_sparse = run(positions_sparse, rate)
    tot_dense, cnt_dense = run(positions_dense, rate)
    assert_array_equal(tot_sparse, tot_dense)
    assert_array_equal(cnt_sparse, cnt_dense)

    # Binomial(300, 0.05): mean = 15.0 (SE ~0.13), var = 14.25 (SE ~0.7).
    assert_allclose(float(tot_sparse.mean()), n_sites * rate, atol=0.6, rtol=0)
    assert_allclose(float(tot_sparse.var()), n_sites * rate * (1.0 - rate), atol=2.5, rtol=0)
    # Site 0 has the same per-site mutation probability as every other site (old loop under-hit site 0).
    assert 0.025 < cnt_sparse[0] / n_gametes < 0.085

    # Works cleanly with structural variants (structured_transmit).
    struct = draw_structure(
        StructureModel(enabled=True, variants=(("inversion", "c1", 500_000, 1_500_000),)),
        7, "c1", 1, int(positions_sparse[-1]), 2,
    )
    parent = [founder_mosaic(float(positions_sparse[0]), 0, 0), founder_mosaic(float(positions_sparse[0]), 1, 1)]
    child_s, _, _, _ = gamete(
        parent, parent, positions_sparse, recombination_rate=0.0, mutation_rate=1.0,
        rng=np.random.default_rng(11), structure=struct,
    )
    first = int(np.random.default_rng(11).choice([0, 1]))
    assert np.all(alleles(child_s, panel, positions_sparse) != first)
