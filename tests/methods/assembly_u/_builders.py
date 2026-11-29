"""Small synthetic inputs shared by the assembly method-unit tests (u01-u17, aj01-aj10).

Everything here is built from explicit arrays and fixed seeds; nothing runs the pipeline.
"""

from __future__ import annotations

import itertools

import numpy as np

from haplotype_reconstruction.contracts.assembly import JoinSettings, JoinTask
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.science.assembly.completion.crossfit import CarrierProfiles
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.parameters import JoinParameters, LinkerParameters


def prepared_panel(block, site_start, inference, *, released=None, kept=None, positions=None, spacing=10):
    """A PreparedPanel with the given int8[R, L] inference calls (released defaults to the same calls)."""
    inference = np.asarray(inference, dtype=np.int8)
    rows, sites = inference.shape
    released = inference.copy() if released is None else np.asarray(released, dtype=np.int8)
    kept = np.ones(sites, bool) if kept is None else np.asarray(kept, bool)
    if positions is None:
        positions = 1000 + (site_start + np.arange(sites, dtype=np.int64)) * spacing
    alt = np.where(released >= 0, released, 0.5).astype(np.float64)
    return PreparedPanel(
        int(block), int(site_start), np.asarray(positions, np.int64), kept, released, inference, alt,
        np.ones((rows, sites)),
    )


def prepared_chain(inferences, **kwargs):
    """Consecutive prepared panels (one per inference matrix) on one contig site axis."""
    panels, start = [], 0
    for block, inference in enumerate(inferences):
        panels.append(prepared_panel(block, start, inference, **kwargs))
        start += np.asarray(inference).shape[1]
    return tuple(panels)


def identity_components(prepared):
    """One component per prepared panel, founders copying rows 0 .. R-1."""
    return tuple(FounderComponent(i, i + 1, np.arange(p.rows, dtype=np.int32)[:, None]) for i, p in enumerate(prepared))


def join_settings(*, level_one=False, reverse=False, census=None, paths_per_endpoint=16, genetic_map=None,
                  linker=None, gap_horizon_scale=3, recombination_tolerance=0.5):
    """JoinSettings of a small synthetic batch."""
    return JoinSettings(
        LinkerParameters() if linker is None else linker,
        JoinParameters(paths_per_endpoint=paths_per_endpoint),
        CountRuleParameters(2000, 0.95, 0.01, 2048),
        0.5,
        gap_horizon_scale,
        recombination_tolerance,
        level_one,
        ChromosomeGeneticMap("synthetic") if genetic_map is None else genetic_map,
        reverse=reverse,
        census=census,
    )


def join_task(components, prepared, samples, settings=None, **fields):
    return JoinTask(0, tuple(components), tuple(prepared), np.asarray(samples, np.int64),
                    join_settings() if settings is None else settings, **fields)


def centred_scoring(rng, samples, sites, *, epsilon=0.01, concentration=0.5):
    """float32 centred evidence of a uniform cohort law: 3 ((1 - eps) L + eps / 3) for Dirichlet-drawn normalised L."""
    gl = rng.dirichlet([concentration] * 3, size=(samples, sites))
    return (3.0 * ((1.0 - epsilon) * gl + epsilon / 3.0)).astype(np.float32)


def genotype_scoring(genotypes, *, strength=0.97, epsilon=0.01):
    """float32 centred evidence strongly supporting the given int dosages [S, L] (uniform cohort law)."""
    genotypes = np.asarray(genotypes)
    gl = np.full((*genotypes.shape, 3), (1.0 - strength) / 2.0)
    np.put_along_axis(gl, genotypes[..., None], strength, axis=2)
    return (3.0 * ((1.0 - epsilon) * gl + epsilon / 3.0)).astype(np.float32)


def profiles_from_pairs(pairs, founders, informative=None, site_count=5, sharpness=1.0):
    """CarrierProfiles of samples copying the given (a, b) founder pairs (exact when sharpness = 1)."""
    n = len(pairs)
    copies = np.zeros((n, founders))
    carriers = np.zeros((n, founders))
    for sample, (a, b) in enumerate(pairs):
        copies[sample, a] += 1.0
        copies[sample, b] += 1.0
        carriers[sample, a] = carriers[sample, b] = 1.0
    if sharpness != 1.0:
        uniform_copies = np.full(founders, 2.0 / founders)
        copies = sharpness * copies + (1 - sharpness) * uniform_copies
        carriers = sharpness * carriers + (1 - sharpness) * (1 - (1 - 1 / founders) ** 2)
    informative = np.ones(n, bool) if informative is None else np.asarray(informative, bool)
    count = np.where(informative, site_count, 0).astype(np.int64)
    return CarrierProfiles(copies, carriers, informative, count)


def all_unordered_pairs(founders):
    return list(itertools.combinations_with_replacement(range(founders), 2))
