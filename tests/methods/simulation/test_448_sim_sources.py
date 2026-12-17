"""Generating laws on known alleles, without fitting a pipeline."""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.simulation.artefacts import ArtefactModel
from haplotype_reconstruction.simulation.design import (
    PopulationSpec, ReadModel, SimulationConfig, SiteSpec, SourceSpec, StockSpec,
)
from haplotype_reconstruction.simulation.haplotypes import Extent, Mosaic, founder_mosaic
from haplotype_reconstruction.simulation.reads import _paired_covered_bases, read_inputs, read_rows
from haplotype_reconstruction.simulation.source import coalescent_panel, contig_read_inputs, contig_result, prepare_stocks
from haplotype_reconstruction.simulation.structure import (
    StructureModel, _random_variants, copy_alleles, draw_structure, paralog_sites,
)
from haplotype_reconstruction.stages.inputs.simulation import _preflight
from tests.methods.simulation._builders import plan, template


def test_heterozygote_balance_follows_each_emitter_before_mixing():
    task = plan(cohorts=(4,), templates=[template(141, sites=5000)], depth=60).contigs[0]
    model = ReadModel(
        contamination_samples=task.sample_ids[:3], contamination_shares=(1.0, 0.5, 1.0),
        contamination_donors=(task.sample_ids[3], task.sample_ids[3], task.sample_ids[0]),
        uncalled_base_probability=0.25,
    )
    art = ArtefactModel(
        enabled=True, balance_dispersion=0.2, hard_sites=0, miss=0, systematic_sites=0, stretch_cover=0
    )
    task = replace(task, read_model=model, artefacts=art)
    inputs = contig_read_inputs(task)
    h0 = np.zeros_like(inputs.hap0)
    h1 = np.zeros_like(inputs.hap1)
    h1[:2] = 1
    inputs = replace(inputs, hap0=h0, hap1=h1)
    counts = read_rows(inputs, 0, 4)
    np.testing.assert_array_equal(counts[1:], read_rows(inputs, 1, 4))
    reads, _ = contig_result(task, inputs, counts)
    np.testing.assert_array_equal(reads.counts, counts)
    # 5,000 independent sites: tolerance exceeds six standard errors even for the beta-binomial.
    n = counts.sum(axis=2)
    np.testing.assert_allclose(n.mean(axis=1), 45, atol=0.7, rtol=0)
    np.testing.assert_allclose(counts[:, :, 1].sum(axis=1) / n.sum(axis=1), [0.02, 0.26, 0.5, 0.02], atol=0.023, rtol=0)
    assert np.var(counts[2, :, 1] / n[2]) > 0.04
    disabled = replace(task, artefacts=replace(art, enabled=False))
    no_balance = replace(task, artefacts=replace(art, balance_dispersion=0))
    np.testing.assert_array_equal(
        read_rows(contig_read_inputs(disabled), 0, 4), read_rows(contig_read_inputs(no_balance), 0, 4)
    )


def test_dispersed_copy_retains_the_source_at_a_marker_free_anchor(tmp_path):
    path = tmp_path / "sites.txt"
    path.write_text("2 3 6 10 20 50 75 100\n")
    config = SimulationConfig(
        ("c1",), seed=1, cohorts=(5,), length_bp=100,
        source=SourceSpec(kind="coalescent", populations=(PopulationSpec("base", 1000),)),
        stocks=(StockSpec("stock", "base", 3, 4, 2),), founders=(("stock", 2),),
        sites=SiteSpec(positions=path),
        structure=StructureModel(
            enabled=True, variants=(("duplication", "c1", 1, 21, 40, (4,)),), paralog_divergence=0.0
        ),
    )
    structure = draw_structure(config.structure, 1, "c1", 1, 100, 6)
    founders = [
        (Mosaic([1, 30, 45], [0, 4, 0], [0, 0, 0], []), founder_mosaic(1, 1, 1)),
        (founder_mosaic(1, 2, 2), founder_mosaic(1, 3, 3)),
    ]
    records, _ = prepare_stocks(config, 1, None)
    chrom = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1)
    panel, _ = coalescent_panel(config, records, founders, Extent(1, 100), chrom, 1, "c1", structure)
    assert 4 in panel.source_id
    # Two gametes carrying source 4 at the copy have different original segments.
    offspring = [founders[0], (Mosaic([1, 30, 45], [1, 4, 0], [1, 0, 0], []), founders[0][1])]
    _, copies = copy_alleles(
        offspring, structure, panel.positions, panel.alleles, panel.source_id, paralog_sites(structure, panel.positions)
    )
    expected = panel.alleles[np.flatnonzero(panel.source_id == 4)[0], :5]
    np.testing.assert_array_equal(copies[:, 0, :5], np.stack([expected, expected]))


@pytest.mark.parametrize("convert", [0.0, 0.5, 1.0])
def test_saturated_context_event_has_no_unchanged_outcome(convert):
    model = ReadModel(
        long_read_mean_bp=600, long_read_length_sigma=0.0, read_quality_mean=10.0, read_quality_sd=0.0,
        substitution_share=0.0, context_sites=1.0, context_factor=100, context_convert=convert
    )
    positions = np.arange(1, 80_000, 31, dtype=np.int64)
    zeros = np.zeros((2, len(positions)), dtype=np.int8)
    inputs = read_inputs(zeros, zeros, positions, 35.0, model, np.random.default_rng(18))
    inputs = replace(inputs, context=zeros[0], context_strength=np.ones(len(positions)))
    got = read_rows(inputs, 0, 2)
    assert not got[:, :, 0].any()
    # Average over >9,000 independent molecules. The ordinary loss at Q10 is 5%.
    assert abs(np.mean(got[:, :, 1]) - 35 * 0.95 * convert) < 1.8


def test_short_insert_has_one_clipping_interval_for_coverage_and_emission():
    assert _paired_covered_bases(50, 40.0, 0.0)[:2] == (50, 50)
    model = ReadModel(read_length_bp=50, fragment_mean_bp=40.0, fragment_sd_bp=0.0)
    positions = np.arange(1, 10_001, dtype=np.int64)
    zeros = np.zeros((2, len(positions)), dtype=np.int8)
    inputs = read_inputs(zeros, zeros, positions, 36.0, model, np.random.default_rng(15))
    inputs = replace(inputs, contamination_share=np.array([0., 1.]), contamination_donor=np.array([-1, 0]))
    got = read_rows(inputs, 0, 2)
    # ~7,200 independent inserts per library. Check both the own and donor paths.
    np.testing.assert_allclose(got[:, 100:-100].sum(axis=2).mean(axis=1), 36.0, atol=2.4, rtol=0)


def test_random_structures_can_end_at_the_last_base():
    # A length-99 inversion on [1,100] has exactly two equally likely starts.
    model = StructureModel(
        enabled=True, inversion_rate=1, inversion_span_lo=0.99, inversion_span_hi=0.99,
        misorder_rate_per_mb=0, small_inversion_rate_per_mb=0, duplication_rate_per_mb=0, deletion_rate_per_mb=0
    )
    ends = set()
    for seed in range(32):
        ends.update(_random_variants(model, np.random.default_rng(seed), 1, 100)[2])
    assert ends == {100, 101}


@pytest.mark.parametrize("origin", [-1, 0, 1])
def test_file_preflight_requires_positive_marker_positions(origin, tmp_path):
    np.savez(tmp_path / "c1.npz", positions=[origin, 10, 20], alleles=np.zeros((4, 3), np.int8))
    config = SimulationConfig(("c1",), cohorts=(4,), source=SourceSpec(file=tmp_path))
    if origin == 1:
        _preflight(config)
    else:
        with pytest.raises(InputError, match="1-based"):
            _preflight(config)
