"""Read-source mixtures, local copy depth and genome-wide library effects."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.simulation.artefacts import ArtefactModel
from haplotype_reconstruction.simulation.design import ReadModel
from haplotype_reconstruction.simulation.reads import (
    contamination_levels,
    duplicate_rates,
    exogenous_shares,
    library_error_factors,
    misread_alleles,
    read_inputs,
    read_rows,
)
from haplotype_reconstruction.simulation.structure import StructureReads
from tests.methods.simulation._builders import contig_products, plan


def fixture(model, samples=3, sites=180, depth=16.0):
    positions = 10 + np.arange(sites, dtype=np.int64) * 35
    h = np.zeros((samples, sites), dtype=np.int8)
    return read_inputs(h, h, positions, depth, model, np.random.default_rng(99))


def test_library_properties_remap_to_the_same_identifiers_at_any_sample_order():
    names = ("y", "z", "r", "m")
    order = np.array([2, 0, 3, 1])
    shuffled = tuple(names[i] for i in order)
    model = ReadModel(
        read_length_bp=100,
        contamination_share=0.5,
        contamination_sample_fraction=1,
        exogenous_read_share=0.2,
        exogenous_sample_fraction=1,
        exogenous_window_fraction=0.5,
        exogenous_window_bp=350,
        duplicate_rate=0.25,
        library_error_sigma=0.4,
    )
    shares, donors = contamination_levels(names, model, 21)
    by_name = {n: (s, names[d]) for n, s, d in zip(names, shares, donors, strict=True)}
    permuted, remapped = contamination_levels(shuffled, model, 21)
    assert np.all((shares > 0) & (shares <= 1)) and np.all(donors != np.arange(len(names)))
    assert {n: shuffled[d] for n, d in zip(shuffled, remapped, strict=True)} == {
        n: row[1] for n, row in by_name.items()
    }
    # Same named streams retain the same draws irrespective of input order.
    assert_allclose(permuted, shares[order], atol=1e-10, rtol=0)
    for property_of in (duplicate_rates, library_error_factors, exogenous_shares):
        ordered = property_of(names, model, 21)
        assert np.all(ordered > 0) and len(np.unique(ordered)) == len(ordered)
        assert_allclose(property_of(shuffled, model, 21), ordered[order], atol=1e-10, rtol=0)


def test_explicit_contamination_donor_may_be_unsequenced_and_is_limited_to_the_selected_library():
    names = ("recipient", "clean")
    model = ReadModel(
        error_rate=1e-8,
        contamination_samples=("recipient",),
        contamination_shares=(1.0,),
        contamination_donors=("unsequenced",),
    )
    prepared = fixture(model, samples=2)
    with pytest.raises(SettingsError, match="unsequenced"):
        contamination_levels(names, model, 20)
    shares, donors = contamination_levels(names, model, 20, extra_donors=("unsequenced",))
    assert_array_equal(donors, [2, -1])
    # Explicit fractions are copied without calculation.
    assert_array_equal(shares, [1.0, 0.0])
    alt_donor = np.ones((1, len(prepared.positions)), dtype=np.int8)
    replaced = replace(
        prepared, contamination_share=shares, contamination_donor=donors, donor_hap0=alt_donor, donor_hap1=alt_donor
    )
    baseline, changed = read_rows(prepared, 0, 2), read_rows(replaced, 0, 2)
    assert_array_equal(changed[0].sum(axis=1), baseline[0].sum(axis=1))
    assert_array_equal(changed[1], baseline[1])
    assert changed[0, :, 1].sum() > 2000 and changed[0, :, 0].sum() <= 1
    random_donor = replace(model, contamination_donors=())
    assert_array_equal(contamination_levels(names, random_donor, 20)[1], [1, -1])


@pytest.mark.parametrize("geometry", ["independent", "paired", "long"])
def test_exogenous_mapping_adds_own_allele_only_inside_conserved_windows_and_preserves_read_blocks(geometry):
    read_length = dict(
        independent={},
        paired=dict(read_length_bp=100, fragment_mean_bp=240, fragment_sd_bp=30, duplicate_rate=0.2),
        long=dict(long_read_mean_bp=700, long_read_length_sigma=0.25),
    )[geometry]
    model = ReadModel(
        error_rate=1e-8,
        exogenous_read_share=0.33,
        exogenous_sample_fraction=1,
        exogenous_window_fraction=0.6,
        exogenous_window_bp=420,
        exogenous_alt_probability=1,
        **read_length,
    )
    inputs = fixture(model)
    conserved = inputs.exogenous_allele == 1
    assert np.count_nonzero(conserved) >= 30 and np.count_nonzero(~conserved) >= 30
    if geometry == "paired":
        inputs = replace(inputs, duplicate_rate=np.repeat(0.2, 3))
    output = read_rows(inputs, 0, 3)
    baseline = read_rows(replace(inputs, exogenous_allele=None), 0, 3)
    increase = output - baseline
    assert not increase[:, ~conserved].any() and not increase[:, :, 0].any()
    assert increase[:, conserved, 1].sum() > 100
    dest = np.empty((2, len(inputs.positions), 2), dtype=np.int32)
    assert read_rows(inputs, 1, 3, out=dest) is dest
    assert_array_equal(dest, output[1:])
    with pytest.raises(ValueError, match="destination has the wrong shape"):
        read_rows(inputs, 1, 3, out=dest[:1])


@pytest.mark.parametrize("geometry", ["independent", "paired", "long"])
def test_collapsed_paralog_reads_follow_sample_and_donor_copies_and_mapping(geometry):
    geometry_values = dict(
        independent={},
        paired=dict(
            read_length_bp=90,
            fragment_mean_bp=180,
            fragment_sd_bp=30,
            reference_bias=0.001,
            reference_bias_power=1.0,
            duplicate_rate=0.2,
        ),
        long=dict(
            long_read_mean_bp=650,
            long_read_length_sigma=0.25,
            reference_bias=0.001,
            reference_bias_power=1.0,
            reference_bias_window_bp=150,
        ),
    )[geometry]
    inputs = fixture(
        ReadModel(error_rate=1e-8, region_depth_cv=0.2, region_depth_window_bp=900, **geometry_values),
        samples=2,
    )
    if geometry == "paired":
        inputs = replace(inputs, duplicate_rate=np.full(2, 0.2))
    # Sample 0 has no own copies. Its donor (sample 1) carries two copies on just the first segment.
    inputs = replace(inputs, contamination_share=np.array([0.5, 0.0]), contamination_donor=np.array([1, -1]))
    positions = inputs.positions
    inside = (positions >= 1000) & (positions < 3000)
    alternate = np.where(inside, 1, -1).astype(np.int8)
    copied = replace(
        inputs,
        collapsed_start=np.array([1000]),
        collapsed_end=np.array([3000]),
        collapsed_copies=np.array([[0], [2]], dtype=np.int8),
        collapsed_allele=alternate,
    )
    baseline = read_rows(inputs, 0, 2)
    delta = read_rows(copied, 0, 2) - baseline
    assert not delta[:, ~inside].any() and not delta[:, :, 0].any()
    assert delta[:, inside, 1].sum(axis=1).min() > 60
    # Lowering the DNA-library share leaves the donor's copy contribution strictly below the native contribution.
    assert delta[0, :, 1].sum() < delta[1, :, 1].sum()


def test_paired_contamination_and_duplicates_leave_donor_molecules_at_recipient_deletions():
    model = ReadModel(
        read_length_bp=90,
        fragment_mean_bp=200,
        fragment_sd_bp=25,
        error_rate=1e-8,
        foreign_read_share=0.25,
        duplicate_rate=0.25,
        reference_bias=0.005,
        reference_bias_power=1.0,
    )
    inputs = fixture(model)
    all_alt = inputs.hap0.copy()
    all_alt[1:] = 1
    inside = (inputs.positions >= 1200) & (inputs.positions < 4600)
    present = np.ones((3, 2, len(inside)), dtype=bool)
    present[0, :, inside] = False
    copies = np.full(present.shape, -1, dtype=np.int8)
    copies[1, 0, inside] = 0
    structure = StructureReads(present, copies, np.array([0]), np.array([], dtype=np.int64))
    combined = replace(
        inputs,
        hap0=all_alt,
        hap1=all_alt,
        structure=structure,
        duplicate_rate=np.full(3, 0.2),
        contamination_share=np.array([0.45, 0, 0]),
        contamination_donor=np.array([1, -1, -1]),
    )
    output = read_rows(combined, 0, 3)
    # Donor sample 1 carries a REF extra copy inside the recipient's homozygous deletion; B-113
    # propagates donor/foreign extra-copy reads alongside donor ALT molecules (~503 expected REF).
    assert output[0, inside, 1].sum() > 180 and output[0, inside, 0].sum() > 200
    assert output[0, ~inside, 0].sum() > 95
    assert output[1, inside, 0].mean() > 2.0  # a REF extra copy is expressed against the ALT homologues
    assert_array_equal(output[0], read_rows(combined, 0, 1)[0])
    # Without donor 1's REF extra copy, recipient 0's deletion carries only donor/foreign ALT reads.
    no_copy_structure = StructureReads(present, np.full_like(copies, -1), np.array([0]), np.array([], dtype=np.int64))
    no_copy = read_rows(replace(combined, structure=no_copy_structure), 0, 1)
    assert no_copy[0, inside, 1].sum() > 180 and no_copy[0, inside, 0].sum() <= 1


@pytest.mark.parametrize("mismap", [0.0, 1.0])
def test_long_read_chimeras_use_local_and_donor_alleles_under_depth_and_mapping_losses(mismap):
    model = ReadModel(
        long_read_mean_bp=650,
        long_read_length_sigma=0.3,
        count_dispersion=0.3,
        region_depth_cv=0.2,
        region_depth_window_bp=900,
        site_depth_cv=0.2,
        site_depth_window_bp=800,
        read_quality_mean=30,
        read_quality_sd=1.5,
        context_sites=0.5,
        context_factor=1,
        context_convert=0.3,
        reference_pull=0.005,
        reference_bias=0.008,
        reference_bias_window_bp=70,
        reference_bias_power=1,
        foreign_read_share=0.30,
        chimera_share=0.8,
        chimera_min_segment_bp=500,
        chimera_mismap_share=mismap,
    )
    inputs = fixture(model)
    h = inputs.hap0.copy()
    h[1, 1::2] = 1
    h[2] = 1
    inputs = replace(
        inputs, hap0=h, hap1=h, contamination_share=np.array([0.5, 0, 0]), contamination_donor=np.array([2, -1, -1])
    )
    baseline = read_rows(replace(inputs, model=replace(model, chimera_share=0)), 0, 3)
    observed = read_rows(inputs, 0, 3)
    assert_array_equal(read_rows(inputs, 1, 3), observed[1:])
    assert observed[0, :, 1].sum() > 160 and observed[0, :, 0].sum() > 160
    assert np.all(observed >= 0)
    if mismap == 0:
        # Many short pieces are lost; with 80% chimeras their loss is visible well above sampling fluctuations.
        assert observed.sum() < 0.97 * baseline.sum()
    else:
        assert 0.75 < observed.sum() / baseline.sum() < 1.25
        assert np.count_nonzero(observed[1, ::2, 1] > 0) > 50


def test_allele_misread_leaves_injected_cells_untouched_and_consumes_no_draws_at_zero():
    model = ReadModel(error_rate=1e-8, allele_misread=0.25)
    inputs = fixture(model, samples=1, sites=1000)
    protected = np.arange(len(inputs.positions)) % 2 == 0
    a, b = misread_alleles(inputs.hap0[0], inputs.hap1[0], 0.25, inputs.seed, 0, keep=protected)
    assert not a[protected].any() and not b[protected].any()
    assert 0.20 < (a[~protected].sum() + b[~protected].sum()) / (2 * (~protected).sum()) < 0.30
    protected_input = replace(inputs, injected=protected[None, :])
    output = read_rows(protected_input, 0, 1)
    assert output[0, protected, 1].sum() <= 1 and output[0, ~protected, 1].sum() > 1000
    a, b = misread_alleles(inputs.hap0[0], inputs.hap1[0], 0, inputs.seed, 0)
    assert_array_equal(a, inputs.hap0[0])
    assert_array_equal(b, inputs.hap1[0])


def test_read_pipeline_keeps_original_truth_beside_injection_and_reports_library_factors():
    model = ReadModel(
        read_length_bp=90,
        fragment_mean_bp=220,
        fragment_sd_bp=20,
        library_error_sigma=0.2,
        allele_misread=0.1,
        injected_outlier_rate=0.25,
        duplicate_rate=0.2,
        contamination_share=0.2,
        contamination_sample_fraction=1,
        exogenous_read_share=0.3,
        exogenous_sample_fraction=1,
        exogenous_window_fraction=1,
        exogenous_window_bp=1000,
    )
    (task,) = plan(seed=45, cohorts=(6,), reads=model).contigs
    task = replace(task, artefacts=ArtefactModel.preset())
    inputs, _, actual, truth = contig_products(task)
    assert truth.injected_mask.any() and not truth.injected_mask.all()
    assert_array_equal(truth.alleles, np.stack((inputs.original0, inputs.original1), axis=2))
    assert_array_equal(truth.injected_alleles, np.stack((inputs.hap0, inputs.hap1), axis=2))
    assert np.any(truth.alleles != truth.injected_alleles)
    assert all(donor != sample for donor, sample in zip(truth.contamination_donor, truth.sample_ids, strict=True))
    # Floating factors are stored and decoded values with no transformations; the tolerance accommodates representation.
    assert_allclose(truth.duplicate_rate, inputs.duplicate_rate, atol=1e-10, rtol=0)
    assert_allclose(truth.library_error_factor, inputs.error_factor, atol=1e-10, rtol=0)
    assert truth.missed.shape == actual.counts.shape[:2] and truth.systematic_site.shape == actual.positions.shape
    assert np.all(actual.counts[:, :, 1][truth.missed] == 0)
