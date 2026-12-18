"""Small inputs shared by the assembly join tests (docs/methods/assembly.md, units aj11-aj36).

Two kinds of input:

* random binned emission layouts (``random_layout``) with an independent NumPy Viterbi reference of the join
  objective (``viterbi``), for kernels that only read an EmissionLayout (bounds, splice table, proposals);
* small simulated joins (``design``): K true founders as 0/1 haplotypes cut into blocks, each block's local
  panel the distinct true rows in shuffled order plus optional decoy rows, merged rows or uncalled alias rows,
  and float32 genotype likelihoods of sample pairs (optionally one recombinant strand). ``run_join`` runs the
  real batch join (linker, beam, panel search, replays); ``search_for`` builds the PanelSearch of the same
  join without running it.

Everything is seeded; nothing reads files or the clock.
"""

from __future__ import annotations

import itertools

import numpy as np

from haplotype_reconstruction.contracts.assembly import JoinSettings, JoinTask
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.ties import SharedCounter, TieSettings
from haplotype_reconstruction.science.assembly.count_rule.criterion import CountCost, founder_code
from haplotype_reconstruction.science.assembly.count_rule.criterion import _test as margin_test
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join.emissions import EmissionLayout
from haplotype_reconstruction.science.assembly.parameters import JoinParameters, LinkerParameters


def pair_index(a: int, c: int) -> int:
    """Packed unordered emission pair index (larger row first), as documented for EmissionLayout."""
    high, low = max(a, c), min(a, c)
    return high * (high + 1) // 2 + low


def random_layout(rng, samples, founders, bins, *, low=-3.0, high=0.5):
    """An EmissionLayout with independent uniform emissions in [low, high) (nats per bin)."""
    layout = EmissionLayout(samples, founders, bins)
    layout.flat[:] = rng.uniform(low, high, size=layout.flat.size)
    return layout


def copies_changed(states):
    """Homologues (0, 1 or 2) that change between every two unordered path pairs, in their better matching."""
    return np.array(
        [[min((a != x) + (c != y), (a != y) + (c != x)) for x, y in states] for a, c in states], dtype=np.float64
    )


def viterbi(layout, rows, penalty):
    """Reference join objective: per sample, the best sum of binned emissions over unordered pairs of panel paths
    minus ``penalties[t]`` per homologue that changes path across edge (t - 1) -> t (free start). Plain NumPy, vectorised
    over samples; accepts a scalar, (B - 1)-edge vector, or B-bin penalty vector."""
    from haplotype_reconstruction.science.assembly.join.emissions import as_penalties

    rows = np.asarray(rows, dtype=np.int64)
    penalties = as_penalties(penalty, layout.total_bins)
    k, blocks = rows.shape
    states = [(a, c) for a in range(k) for c in range(a, k)]
    changes = copies_changed(states)
    score = None
    global_t = 0
    for j in range(blocks):
        emissions = layout.block(j)[:, [pair_index(rows[a, j], rows[c, j]) for a, c in states], :]
        for t in range(emissions.shape[2]):
            if score is None:
                score = emissions[:, :, t].copy()
            else:
                entered = (score[:, :, None] - penalties[global_t] * changes).max(axis=1)
                score = entered + emissions[:, :, t]
            global_t += 1
    return score.max(axis=1)


def all_paths(founders):
    """Every path (one local row per block) in lexicographic order."""
    return [tuple(path) for path in itertools.product(*(range(int(k)) for k in founders))]


def settings(*, reverse=False, paths_per_endpoint=16, count_rule=None, census=None):
    return JoinSettings(
        LinkerParameters(),
        JoinParameters(paths_per_endpoint=paths_per_endpoint),
        CountRuleParameters() if count_rule is None else count_rule,
        0.5,
        False,
        ChromosomeGeneticMap("synthetic"),
        reverse=reverse,
        census=census,
    )


def design(
    seed,
    *,
    blocks=4,
    sites=10,
    samples=60,
    founders=5,
    decoys=2,
    merge=False,
    alias=False,
    recomb=0.0,
    certain=0.7,
    reverse=False,
    paths_per_endpoint=16,
    count_rule=None,
):
    """A level-1 join task and its float32 evidence; returns (task, evidence, truth).

    truth[b] lists, per true founder, its local row at block b. merge: in block b the founders b % K and
    (b + 1) % K are identical (one local row, so every anchor panel holds K - 1 paths and the truth needs a
    birth). alias: block 1 also carries two fully uncalled rows (exact likelihood ties). recomb: share of
    samples whose first strand switches founder at a random site."""
    rng = np.random.default_rng(seed)
    haplotypes = rng.integers(0, 2, size=(founders, blocks * sites)).astype(np.int8)
    if merge:
        for b in range(blocks):
            first, second = b % founders, (b + 1) % founders
            haplotypes[second, b * sites : (b + 1) * sites] = haplotypes[first, b * sites : (b + 1) * sites]
    prepared, components, truth = [], [], []
    for b in range(blocks):
        block = haplotypes[:, b * sites : (b + 1) * sites]
        distinct = np.unique(block, axis=0)
        rows = distinct[rng.permutation(len(distinct))]
        truth.append([int(np.flatnonzero((rows == block[f]).all(axis=1))[0]) for f in range(founders)])
        if decoys:
            rows = np.concatenate([rows, rng.integers(0, 2, size=(decoys, sites)).astype(np.int8)])
        if alias and b == 1:
            rows = np.concatenate([rows, np.full((2, sites), -1, np.int8)])
        k = len(rows)
        prepared.append(
            PreparedPanel(
                b,
                sites * b,
                np.arange(sites, dtype=np.int64) * 10 + 1000 * b + 100,
                np.ones(sites, bool),
                np.where(rows >= 0, rows, 0).astype(np.int8),
                rows,
                np.where(rows >= 0, rows, 0.5) * 0.9 + 0.01 * np.arange(k)[:, None],
                np.ones(rows.shape),
            )
        )
        components.append(FounderComponent(b, b + 1, np.arange(k, dtype=np.int32)[:, None]))
    task = JoinTask(
        0,
        tuple(components),
        tuple(prepared),
        np.arange(samples),
        settings(reverse=reverse, paths_per_endpoint=paths_per_endpoint, count_rule=count_rule),
    )
    span = blocks * sites
    evidence = np.zeros((samples, span, 3))
    for s in range(samples):
        a, c = rng.integers(0, founders, size=2)
        first = haplotypes[a]
        if rng.random() < recomb:
            cut = rng.integers(0, span)
            first = np.concatenate([haplotypes[a, :cut], haplotypes[rng.integers(0, founders), cut:]])
        genotypes = first + haplotypes[c]
        evidence[s] = (1.0 - certain) / 2.0
        evidence[s, np.arange(span), genotypes] = certain
    # The joins read the centred view 3 (0.99 L + 0.01 / 3) of normalised likelihoods (uniform cohort law).
    evidence = 3.0 * (0.99 * evidence + 0.01 / 3.0)
    truth_paths = sorted(tuple(truth[b][f] for b in range(blocks)) for f in range(founders))
    return task, evidence.astype(np.float32), truth_paths


def run_join(task, evidence, **kwargs):
    """The real join of one batch (batch._run_single: linker, beam, panel search, bounded replays)."""
    from haplotype_reconstruction.science.assembly.hierarchy import batch

    return batch._run_single(task, evidence, None, **kwargs)


def beam_parts(task, evidence):
    """(inputs, beam, beam_runner, linkage, counter) of a join, as the batch builds them."""
    from haplotype_reconstruction.science.assembly.hierarchy import batch
    from haplotype_reconstruction.science.assembly.join import beam as join_beam
    from haplotype_reconstruction.science.assembly.linker import em as linker_em

    inputs = batch.join_inputs(task, evidence)
    transitions = linker_em.fit_transitions(
        inputs, task.settings.genetic_map, max_gap=None, config=task.settings.linker
    )
    counter = SharedCounter()
    tie_settings = TieSettings(reverse=task.settings.reverse)

    def beam_runner(quota, overrides=None):
        return join_beam.endpoint_beam(
            transitions, quota=quota, overrides=overrides, max_gap=None, counter=counter, tie_settings=tie_settings
        )

    beam = beam_runner(task.settings.join.paths_per_endpoint)
    return inputs, beam, beam_runner, join_beam.path_linkage(transitions, None), counter


def search_for(task, evidence, *, linkage=True, beam=None, beam_runner=None, **kwargs):
    """The PanelSearch of a join (constructed: the start panel is chosen, nothing else has run)."""
    from haplotype_reconstruction.science.assembly.join.search import PanelSearch

    inputs, real_beam, real_runner, path_linkage, counter = beam_parts(task, evidence)
    return PanelSearch(
        inputs,
        real_beam if beam is None else beam,
        real_runner if beam_runner is None else beam_runner,
        config=task.settings.join,
        count_rule_config=task.settings.count_rule,
        founder_code=founder_code([panel.inference.shape[0] for panel in task.prepared]),
        counter=counter,
        linkage=path_linkage if linkage else None,
        tie_settings=TieSettings(reverse=task.settings.reverse),
        genetic_map=task.settings.genetic_map,
        **kwargs,
    )


def stage_events(summary, stage):
    return [event for event in summary.events if event.get("stage") == stage]


def tier1_records(summary):
    """Tier-1 sweep records (the records without a stage that carry a sweep number)."""
    return [event for event in summary.events if event.get("stage") is None and "sweep" in event]


def tier2_records(summary):
    return [event for event in summary.events if event.get("stage") is None and event.get("tier") == 2]


def free_growth_test(scores, base, size, incumbent):
    """CountStep.growth_test with a zero charge, for stubbed searches whose subject is the seed route's bookkeeping
    (settle order, caps, caches) and not the count test: a larger seed endpoint passes when its total gain over the
    incumbent is positive."""
    gains = np.asarray(scores, np.float64) - np.asarray(base, np.float64)
    return margin_test(gains, CountCost(int(size), 0.0, 0.0), True)
