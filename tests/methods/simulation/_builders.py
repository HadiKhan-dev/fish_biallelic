"""Small simulation inputs for the simulation method-unit tests (docs/methods/simulation.md).

Everything here builds typed inputs from fixed seeds; nothing calls the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.simulation.design import ReadModel, SimulationConfig, SimulationDesign, SourceSpec
from haplotype_reconstruction.simulation.reads import read_inputs, read_rows
from haplotype_reconstruction.simulation.source import (
    FounderTemplate,
    contig_read_inputs,
    contig_result,
    prepare_simulation,
)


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
    """prepare_simulation on a file source (the template directory is never read by the planner)."""
    templates = templates if templates is not None else [template(100 + i) for i in range(len(contigs))]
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
    return prepare_simulation(config, seed, templates, maps, pedigree_rows=pedigree_rows, runner=runner, cores=cores)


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
