"""Small known genealogy scenarios and their coalescent source products."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.simulation.design import (
    PopulationSpec,
    ProfileSpec,
    SimulationConfig,
    SiteSpec,
    SourceSpec,
    StockSpec,
)
from haplotype_reconstruction.simulation.genealogy import (
    mutations,
    separating_length,
    tree_summaries,
    validate_population_tree,
)
from haplotype_reconstruction.simulation.source import prepare_contig, prepare_stocks
from haplotype_reconstruction.simulation.structure import StructureModel
from tests.methods.simulation._builders import contig_products


@pytest.mark.parametrize(
    ("parent", "split", "size", "expected"),
    [
        ([-1, -1], [0, 0], [1, 1], "exactly one root"),
        ([-1, 2, 1], [0, 20, 10], [1, 1, 1], "contains a cycle"),
        ([-1, 0, 1], [0, 10, 20], [1, 1, 1], "child split must not exceed"),
        ([-1, 0], [0, 10], [0, 10], "sizes must be positive"),
    ],
)
def test_population_parent_split_and_size_validation_precedes_sampling(parent, split, size, expected):
    with pytest.raises(InputError, match=expected):
        validate_population_tree([0, 0], parent, split, size)


def test_two_leaves_in_separate_populations_coalesce_only_after_their_shared_split():
    args = ([1, 2], [-1, 0, 0], [np.inf, 20.0, 30.0], [20.0, 3.0, 3.0], 0.0)
    carried = np.ones((1, 2), dtype=bool)
    first, last, cuts = tree_summaries(*args, np.random.default_rng(16), [0.0, 0.0], carried)
    starts, lengths, found = separating_length(*args, np.random.default_rng(16), [0.0, 0.0], carried)
    assert first.height > 30.0 and cuts == found == 0
    # An unbroken two-leaf tree has two equal edges and a single coalescence.
    assert_allclose([first.height, last.height], first.pair_time, atol=1e-10, rtol=0)
    assert_allclose(first.spectrum, [0, 2 * first.height, 0], atol=1e-10, rtol=0)
    assert_allclose(lengths, [2 * first.height], atol=1e-10, rtol=0)
    assert_array_equal(starts, [0.0])  # integer-valued origin is exact
    calls = mutations(*args, np.random.default_rng(16), [0.0, 0.0], carried, [0.0, 0.0, 0.0], [0.1, 0.2, 0.9])
    assert_array_equal(calls, [[1, 1, 0], [0, 0, 1]])


def test_genealogy_replay_retains_one_mutation_per_site_and_reports_missing_separation():
    length = 0.20
    args = (
        [1, 1, 2, 0],
        [-1, 0, 0],
        [np.inf, 9.0, 10.0],
        [35.0, 15.0, 17.0],
        length,
    )
    bounds = [0.0, 0.1, length]
    carried = np.array([[1, 1, 1, 0], [0, 1, 1, 1]], dtype=bool)
    starts, mass, cuts = separating_length(*args, np.random.default_rng(51), bounds, carried)
    assert 5 < cuts < 400
    assert np.all(np.diff(starts) > 0) and np.all(mass > 0)
    assert np.any(np.abs(starts - 0.1) < 1e-10)
    coordinates = [0.0, 0.022, 0.091, 0.1, 0.12, 0.18, length]
    uniforms = [0.0, 0.3, 0.61, 0.9, 0.25, 0.7, 1.0]
    calls = mutations(*args, np.random.default_rng(51), bounds, carried, coordinates, uniforms)
    assert calls.shape == (4, 7) and np.all((calls == 0) | (calls == 1))
    for column, coordinate in enumerate(coordinates):
        supplied = carried[int(coordinate >= 0.1)]
        assert 0 < calls[supplied, column].sum() < supplied.sum()
    only_one = carried.copy()
    only_one[-1, 1:3] = False
    starts, mass, _ = separating_length(*args, np.random.default_rng(51), bounds, only_one)
    assert np.all(np.abs(mass[starts >= 0.1]) < 1e-10)
    with pytest.raises(InputError, match="separating length S is zero"):
        mutations(*args, np.random.default_rng(51), bounds, only_one, [0.17], [0.2])


@pytest.mark.parametrize("relative_to", ["cohort", "reference"])
def test_structured_stock_contig_can_replay_exact_site_count_and_publish_reference_coding(relative_to):
    populations = (
        PopulationSpec("root", 30.0),
        PopulationSpec("lake", 20.0, "root", 19.0),
        PopulationSpec("river", 15.0, "root", 34.0),
    )
    source = SourceSpec(kind="coalescent", populations=populations, reference_population="river")
    stocks = (StockSpec("lake_stock", "lake", 3, 4, 2), StockSpec("river_stock", "river", 3, 3, 1))
    config = SimulationConfig(
        ("c1",),
        seed=28,
        cohorts=(5,),
        length_bp=2400,
        depth=6,
        source=source,
        stocks=stocks,
        founders=(("lake_stock", 2), ("river_stock", 2)),
        sites=SiteSpec(
            count=48,
            variant_against=relative_to,
            spurious_fraction=0.25,
            profile=ProfileSpec("cascade", masked_fraction=0.1, masked_mean_bp=80),
        ),
        structure=StructureModel(
            enabled=True, variants=(("inversion", "c1", 155, 590), ("unlinked", "c1", 1100, 1240))
        ),
    )
    records, order = prepare_stocks(config, 28, None)
    assert order == ("lake_stock", "lake_stock", "river_stock", "river_stock")
    assert_array_equal(records[0].sizes, [3, 4, 4])
    assert records[0].parents.shape == (8, 2) and np.all(records[0].parents[:, 0] != records[0].parents[:, 1])
    maps = [ChromosomeGeneticMap("c1", default_rate_cm_per_mb=150)]
    task = prepare_contig(config, 28, 0, maps, None, records, order)
    _, _, reads, truth = contig_products(task)
    assert len(truth.positions) == 48 and np.count_nonzero(truth.spurious) == 12
    assert np.all(np.diff(truth.positions) > 0)
    assert_array_equal(reads.positions, truth.positions)
    assert reads.n_samples >= 3 and truth.total_sources == 12
    assert truth.source_haplotypes.shape[1] == 48 and np.max(truth.source_id) < truth.total_sources
    assert not truth.alleles[:, truth.spurious, :].any() and not truth.reference_derived[truth.spurious].any()
    assert truth.structure.founder_carries.shape == (8, 2)
    assert truth.structure.sample_carries[:, :, -1].all()
    if relative_to == "cohort":
        from haplotype_reconstruction.simulation.truth import founder_alleles

        genotypes = founder_alleles(truth)[:, ~truth.spurious]
        assert np.all(genotypes.min(axis=0) != genotypes.max(axis=0))
    else:
        # Every ascertained branch separates a carried source from the reference, or from another source.
        assert truth.founder_haplotypes[:, ~truth.spurious].max(axis=0).all()


def test_coalescent_positions_settings_parse_integer_file_and_refuse_incompatible_profile(tmp_path):
    path = tmp_path / "positions.txt"
    path.write_text("3 20\n41\n")
    sites = SiteSpec(positions=path)
    assert_array_equal(sites.mode(50).positions, [3, 20, 41])
    with pytest.raises(SettingsError, match="genome extent"):
        sites.mode(40)
    with pytest.raises(SettingsError, match="positions requires profile"):
        replace(sites, profile=ProfileSpec("cascade")).mode(50)
    path.write_text("3 4.5\n")
    with pytest.raises(SettingsError, match="cannot read integer site positions"):
        sites.mode(50)


@pytest.mark.parametrize("plateau_map", [False, True])
def test_cohort_site_ascertainment_uses_physical_carries_on_map_plateau(plateau_map):
    config = SimulationConfig(
        ("c1",), seed=1, cohorts=(5,), length_bp=2400,
        source=SourceSpec(kind="coalescent", populations=(PopulationSpec("base", 1000),)),
        stocks=(StockSpec("stock", "base", 3, 4, 2),), founders=(("stock", 2),),
        sites=SiteSpec(count=180, variant_against="cohort"),
        structure=StructureModel(enabled=True, variants=(("unlinked", "c1", 1000, 2100),)),
    )
    chromosome = (
        ChromosomeGeneticMap("c1", [1, 800, 2200, 2400], [0, 0.1, 0.1, 0.15])
        if plateau_map else ChromosomeGeneticMap("c1", default_rate_cm_per_mb=0)
    )
    stocks, order = prepare_stocks(config, config.seed, None)
    task = prepare_contig(config, config.seed, 0, [chromosome], None, stocks, order)
    _, _, _, truth = contig_products(task)
    assert len(truth.positions) == 180
    assert np.all(np.ptp(truth.founder_haplotypes, axis=0) == 1)
