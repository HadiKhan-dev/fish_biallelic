"""Small simulation inputs for the simulation method-unit tests (docs/methods/simulation.md).

Everything here builds typed inputs from fixed seeds; nothing calls the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.random import read_seeds, stream
from haplotype_reconstruction.simulation.design import (
    ReadModel,
    SimulationConfig,
    SimulationDesign,
    SourceSpec,
    observed_indices,
)
from haplotype_reconstruction.simulation.haplotypes import founder_mosaic
from haplotype_reconstruction.simulation.pedigree import (
    PedigreeTable,
    pair_founders,
    simulate_explicit_pedigree,
    simulate_pedigree,
)
from haplotype_reconstruction.simulation.reads import read_inputs, read_rows
from haplotype_reconstruction.simulation.source import (
    ContigSimulation,
    FounderTemplate,
    contig_read_inputs,
    contig_result,
    prepare_contig,
    streamed_cross,
)
from haplotype_reconstruction.simulation.truth import truth_crossovers


@dataclass(frozen=True)
class PlannedSimulation:
    """Test helper container for multi-contig prepare_contig plans."""

    generated: PedigreeTable
    observed: PedigreeTable
    contigs: tuple[ContigSimulation, ...]


def template(seed: int, *, haplotypes: int = 6, sites: int = 200, spacing: int = 1000, first: int = 1):
    """A file-source template with fixed random 0/1 alleles (no ties to resolve)."""
    positions = first + spacing * np.arange(sites, dtype=np.int64)
    alleles = np.random.default_rng(seed).integers(0, 2, (haplotypes, sites)).astype(np.int8)
    return FounderTemplate(positions, alleles=alleles)


def plan(
    *,
    seed: int = 11,
    contigs=("c1",),
    cohorts=(4, 6),
    templates=None,
    rate_cm_per_mb: float = 50.0,
    maps=None,
    reads: ReadModel | None = None,
    design: SimulationDesign | None = None,
    pedigree_rows=None,
    runner=None,
    cores: int = 1,
    depth: float = 2.0,
):
    """Build multi-contig tasks through prepare_contig (or direct simulate_pedigree when testing runner/cores)."""
    templates = templates if templates is not None else [template(100 + i) for i in range(len(contigs))]
    if len(templates) != len(contigs):
        raise InputError("templates must follow the configured contig axis")
    if len({len(t.population) for t in templates}) != 1:
        raise InputError("simulation contigs have different founder counts")
    config = SimulationConfig(
        tuple(contigs),
        seed=seed,
        cohorts=tuple(cohorts),
        depth=depth,
        reads=reads or ReadModel(),
        design=design or SimulationDesign(),
        source=SourceSpec(file=Path("unused-template-directory")),
    )
    maps = maps if maps is not None else [ChromosomeGeneticMap(c, default_rate_cm_per_mb=rate_cm_per_mb) for c in contigs]
    if runner is None and cores == 1:
        founder_count = len(templates[0].population) // 2
        generated, observed, _, _ = streamed_cross(config, seed, maps, pedigree_rows, founder_count)
        tasks = tuple(
            prepare_contig(config, seed, index, maps, pedigree_rows, (), (), templates[index])
            for index in range(len(contigs))
        )
        return PlannedSimulation(generated, observed, tasks)
    panels = [tpl.materialise(stream("simulation.founders", seed=seed, index=c)) for c, tpl in enumerate(templates)]
    sites = [p.positions for p in panels]
    founders = [
        pair_founders([founder_mosaic(p.positions[0], int(h), int(h)) for h in p.source_id]) for p in panels
    ]
    common = dict(
        seed=seed,
        recombination_rate=[m.fallback_rate_per_bp for m in maps],
        mutation_rate=config.mutation_rate_per_bp,
        chromosome_maps=[m if m.has_map else None for m in maps],
        budget=cores,
        runner=runner,
    )
    if pedigree_rows is not None:
        generated, simulated = simulate_explicit_pedigree(founders, sites, pedigree_rows, **common)
        selected = np.asarray([i for i, row in enumerate(pedigree_rows) if row.observed], dtype=np.int64)
    else:
        generated, simulated = simulate_pedigree(founders, sites, config.cohorts, design=config.design, **common)
        selected = observed_indices(generated.cohorts, config.design, seed)
    observed = generated.take(selected)
    analysed = {int(row): index for index, row in enumerate(selected)}
    seeds = read_seeds(seed, len(contigs))
    tasks = tuple(
        ContigSimulation(
            contig,
            observed.samples,
            sites[c],
            [simulated[c].haplotypes[row] for row in selected],
            founders[c],
            panels[c],
            truth_crossovers(simulated[c].gametes, analysed, generated.samples, generated.cohorts),
            config.depth,
            config.reads,
            seeds[c],
            seed,
            config.artefacts,
        )
        for c, contig in enumerate(contigs)
    )
    return PlannedSimulation(generated, observed, tasks)


def contig_products(task):
    """(inputs, counts, ContigReads, ContigTruth) of one planned contig, all samples in one block."""
    inputs = contig_read_inputs(task)
    counts = read_rows(inputs, 0, len(task.sample_ids))
    reads, truth = contig_result(task, inputs, counts)
    return inputs, counts, reads, truth


def sample_counts(h0, h1, positions, depth, model, seed):
    """(ReadInputs, counts int64[N, L, 2]) of every sample, drawn through the public read path."""
    inputs = read_inputs(h0, h1, positions, depth, model, np.random.default_rng(seed))
    return inputs, read_rows(inputs, 0, len(inputs.hap0))


def constant_haplotypes(samples: int, sites: int, value0: int, value1: int):
    return (np.full((samples, sites), value0, np.int8), np.full((samples, sites), value1, np.int8))


def conditional_residuals(depth, mu, alpha):
    """Relative mean and variance residuals of D against the documented conditional law D ~ Poisson(mu G),
    G ~ Gamma(1/alpha, alpha): E[D] = mu, Var(D) = mu + alpha mu^2 (both near zero when the law holds)."""
    depth = depth.astype(np.float64)
    mean = (depth - mu).sum() / mu.sum()
    variance = ((depth - mu) ** 2 - mu - alpha * mu**2).sum() / (mu + alpha * mu**2).sum()
    return mean, variance
