"""Small synthetic founder-refinement inputs and slow, obviously-correct NumPy references (docs/methods/refinement.md).

Everything here is written from the method text, not from the package: the references never call the code under
test. The builders produce a component of a few founders, blocks and samples whose evidence is simulated from known
founder haplotypes, so expected behaviour (which founders a panel needs) is known by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE  # the references' reset rate is the run's

# The centred-floor of the robust site term (science/shared/emissions.py docstring): max(log P~, -2 - log(1/3)).
CENTRED_FLOOR = -2.0 - math.log(1.0 / 3.0)
# Spacing of synthetic sites (bp) and the synthetic map's rate (cM/Mb): 20 kb x 1 cM/Mb = 2e-4 Morgans per edge.
SITE_SPACING = 20_000


@dataclass
class Synthetic:
    """A synthetic component: panels, centred evidence (S, L, 3), map, component, truth."""

    panels: tuple
    evidence: np.ndarray
    genetic_map: ChromosomeGeneticMap
    component: FounderComponent
    founders_true: np.ndarray  # int8 (K_true, L) founder alleles
    diplotypes: np.ndarray  # int64 (S, 2, L) founder index of each homologue
    positions: np.ndarray


def _distinct_haplotypes(rng, founders, sites):
    """founders distinct 0/1 rows of length sites (a block needs distinct local rows to tell founders apart)."""
    while True:
        rows = rng.integers(0, 2, size=(founders, sites), dtype=np.int8)
        if len({row.tobytes() for row in rows}) == founders:
            return rows


def centred_evidence(dosage, rng, error=0.02, missing=0.0):
    """Centred genotype likelihoods (S, L, 3) for true dosages: L(g) = 1 - 2 error at the true dosage, error elsewhere,
    in the centred view of a uniform cohort law with eps = 0.01: L~ = 3 (0.99 L + 0.01 / 3). Missing sample-sites
    get three equal values (no evidence)."""
    samples, sites = dosage.shape
    likelihood = np.full((samples, sites, 3), error, np.float64)
    np.put_along_axis(likelihood, dosage[..., None], 1.0 - 2.0 * error, axis=2)
    centred = 3.0 * (0.99 * likelihood + 0.01 / 3.0)
    if missing:
        centred[rng.random((samples, sites)) < missing] = 1.0
    return centred.astype(np.float32)


def make_component(
    seed,
    *,
    founders=3,
    blocks=6,
    sites=5,
    samples=16,
    switch_rate=0.15,
    error=0.02,
    missing=0.0,
    uncalled=0.0,
    extra_rows=0,
    start_rows=None,
    not_kept=0.0,
    truth=None,
    labels=None,
):
    """A component of `blocks` blocks of `sites` sites with `founders` true founders.

    Each block's prepared rows are the true founders' distinct local haplotypes (row f = founder f), plus
    `extra_rows` random rows (truth: explicit (K, L) founder alleles; labels: explicit (S, 2, B) block labels);
    each sample is a diploid mosaic of two founders, switching at a block boundary with
    probability switch_rate per homologue. uncalled: fraction of prepared cells left uncalled (-1 in inference).
    start_rows: the component's starting panel (K x B local rows), default the truth (row f on every block)."""
    rng = np.random.default_rng(seed)
    L = blocks * sites
    if truth is None:
        truth = np.concatenate([_distinct_haplotypes(rng, founders, sites) for _ in range(blocks)], axis=1)
    truth = np.asarray(truth, np.int8)
    positions = (np.arange(L, dtype=np.int64) + 1) * SITE_SPACING
    # Diplotypes: block-constant founder labels per homologue.
    if labels is None:
        labels = np.empty((samples, 2, blocks), np.int64)
        labels[:, :, 0] = rng.integers(0, founders, size=(samples, 2))
        for b in range(1, blocks):
            switch = rng.random((samples, 2)) < switch_rate
            labels[:, :, b] = np.where(switch, rng.integers(0, founders, size=(samples, 2)), labels[:, :, b - 1])
    labels = np.asarray(labels, np.int64)
    diplotypes = np.repeat(labels, sites, axis=2)
    dosage = truth[diplotypes[:, 0], np.arange(L)] + truth[diplotypes[:, 1], np.arange(L)]
    evidence = centred_evidence(dosage.astype(np.int64), rng, error=error, missing=missing)
    panels = []
    for b in range(blocks):
        cols = slice(b * sites, (b + 1) * sites)
        local = truth[:, cols].copy()
        if extra_rows:
            local = np.concatenate([local, rng.integers(0, 2, size=(extra_rows, sites), dtype=np.int8)])
        inference = local.copy()
        if uncalled:
            mask = rng.random(inference.shape) < uncalled
            inference[mask] = -1
        kept = np.ones(sites, np.bool_)
        if not_kept:
            kept = rng.random(sites) >= not_kept
            kept[0] = True
        inference[:, ~kept] = -1
        panels.append(
            PreparedPanel(
                b,
                b * sites,
                positions[cols].copy(),
                kept,
                local.copy(),
                inference,
                np.where(inference >= 0, inference.astype(np.float64), 0.5),
                np.ones(local.shape, np.float64),
            )
        )
    rows = np.repeat(np.arange(founders)[:, None], blocks, axis=1) if start_rows is None else np.asarray(start_rows)
    component = FounderComponent(0, blocks, np.ascontiguousarray(rows, np.int32))
    genetic_map = ChromosomeGeneticMap("synthetic", default_rate_cm_per_mb=1.0)
    return Synthetic(tuple(panels), evidence, genetic_map, component, truth, diplotypes, positions)


# ---------------------------------------------------------------------------------------------- references
def reference_hazards(positions, genetic_map, reset_rate=COPYING_RATE, floor=1e-15):
    """RC01/RC02: per physical edge (site j - 1 -> j) hazard reset_rate x Morgans, at least -log(1 - floor); 0 at j = 0."""
    out = np.zeros(len(positions))
    for j in range(1, len(positions)):
        morgans = float(genetic_map.interval_morgans(positions[j - 1], positions[j]))
        out[j] = max(reset_rate * morgans, -math.log1p(-floor))
    return out


def objective_sites(panels):
    """RC01: kept sites with at least one called prepared row; partial: kept sites where a row is uncalled."""
    kept = np.concatenate([np.asarray(p.kept) & np.any(np.asarray(p.inference) >= 0, axis=0) for p in panels])
    partial = kept & np.concatenate([np.any(np.asarray(p.inference) < 0, axis=0) for p in panels])
    return kept, partial


def informative(evidence, kept):
    """bool (S, L): a sample has evidence at an objective site when its three values are positive and not all equal."""
    ev = np.asarray(evidence, np.float64)
    equal = (ev[..., 0] == ev[..., 1]) & (ev[..., 1] == ev[..., 2])
    return kept[None, :] & ~equal & (ev.sum(axis=2) > 0)


def reference_costs(evidence, kept, hazards, founders, reverse=False):
    """RC02: float32 switch cost entering each informative site of each sample: rho = 1 - exp(-mass), mass the hazards
    summed since the sample's previous informative site, c = log(1 - rho (1 - 1/K)) - log(rho / K); +inf at a
    sample's first informative site and at skipped sites. Reversed: the forward cost of the next informative site."""
    info = informative(evidence, kept)
    samples, sites = info.shape
    forward = np.full((samples, sites), np.inf, np.float32)
    for s in range(samples):
        previous = -1
        for j in range(sites):
            if not info[s, j]:
                continue
            if previous >= 0:
                mass = float(np.sum(hazards[previous + 1 : j + 1]))
                rho = -math.expm1(-mass)
                forward[s, j] = np.float32(math.log1p(-rho * (1 - 1 / founders)) - math.log(rho / founders))
            previous = j
    if not reverse:
        return forward
    out = np.full((samples, sites), np.inf, np.float32)
    for s in range(samples):
        idx = np.flatnonzero(info[s])
        for a, b in zip(idx[:-1], idx[1:]):
            out[s, a] = forward[s, b]
    return out


def emission_table(evidence):
    """(S, L, 7) robust centred site term of each pair code: max(log P~, CENTRED_FLOOR), P~ the code's predictive law
    of the centred likelihoods (codes 0-2 dosage, 3/4 one allele known, 5 two unknown rows, 6 one shared unknown)."""
    ev = np.asarray(evidence, np.float64)
    p0, p1, p2 = ev[..., 0], ev[..., 1], ev[..., 2]
    laws = [p0, p1, p2, 0.5 * (p0 + p1), 0.5 * (p1 + p2), 0.25 * p0 + 0.5 * p1 + 0.25 * p2, 0.5 * (p0 + p2)]
    with np.errstate(divide="ignore"):
        return np.maximum(np.log(np.stack(laws, axis=-1)), CENTRED_FLOOR)


def coded_panel(panels, rows):
    """int (K, L) coded alleles of a panel (K x B local rows): the called allele, else -2 - local row."""
    blocks = []
    for b, panel in enumerate(panels):
        inference = np.asarray(panel.inference, np.int64)
        coded = np.where(inference >= 0, inference, -2 - np.arange(len(inference))[:, None])
        blocks.append(coded[np.asarray(rows)[:, b]])
    return np.concatenate(blocks, axis=1)


def pair_code(x, y):
    """Pair code of two coded alleles (vectorised)."""
    x, y = np.asarray(x), np.asarray(y)
    both = (x >= 0) & (y >= 0)
    return np.where(
        both, x + y, np.where(x >= 0, 3 + x, np.where(y >= 0, 3 + y, np.where(x == y, 6, 5)))
    ).astype(np.int64)


def reference_scores(synthetic_or_panels, evidence, genetic_map, rows, *, with_normaliser=True, reset_rate=COPYING_RATE):
    """RS01 reference: per-sample max-path score of the ORDERED K x K diplotype chain, each homologue its own K-state
    chain with T = (1 - rho) I + rho / K between consecutive informative sites (uniform start 1/K per homologue),
    emissions the robust centred site terms. with_normaliser=False removes the panel-independent terms (start
    -2 log K and 2 log(1 - rho (1 - 1/K)) per later site), leaving F_s as the objective's raw score.
    Plain NumPy over K^2 ordered states: a different formulation from the unordered Q-state recurrence."""
    panels = synthetic_or_panels
    positions = np.concatenate([np.asarray(p.positions) for p in panels])
    kept, _ = objective_sites(panels)
    info = informative(evidence, kept)
    hazards = reference_hazards(positions, genetic_map, reset_rate)
    emissions = emission_table(evidence)
    haps = coded_panel(panels, rows)
    K = len(haps)
    a = np.repeat(np.arange(K), K)
    b = np.tile(np.arange(K), K)
    changes = (a[:, None] != a[None, :]).astype(np.int64) + (b[:, None] != b[None, :]).astype(np.int64)
    out = np.zeros(len(evidence))
    for s in range(len(evidence)):
        v = None
        previous = -1
        total_norm = 0.0
        for j in np.flatnonzero(info[s]):
            e = emissions[s, j, pair_code(haps[a, j], haps[b, j])]
            if v is None:
                v = np.full(K * K, -2.0 * math.log(K)) + e
            else:
                mass = float(np.sum(hazards[previous + 1 : j + 1]))
                rho = -math.expm1(-mass)
                stay, move = math.log1p(-rho * (1 - 1 / K)), math.log(rho / K)
                total_norm += 2 * stay
                # log T for both homologues: 2 stay, stay + move, or 2 move by changes = 0, 1, 2.
                logt = np.where(changes == 0, 2 * stay, np.where(changes == 1, stay + move, 2 * move))
                v = np.max(v[:, None] + logt, axis=0) + e
            previous = j
        if v is None:
            out[s] = 0.0
            continue
        out[s] = np.max(v) if with_normaliser else np.max(v) + 2.0 * math.log(K) - total_norm
    return out


def reference_normalisers(panels, evidence, genetic_map, founders, reset_rate=COPYING_RATE):
    """RC01: -2 log K at a sample's first informative site plus 2 log(1 - rho (1 - 1/K)) at every later one."""
    positions = np.concatenate([np.asarray(p.positions) for p in panels])
    kept, _ = objective_sites(panels)
    info = informative(evidence, kept)
    hazards = reference_hazards(positions, genetic_map, reset_rate)
    out = np.zeros(len(evidence))
    for s in range(len(evidence)):
        idx = np.flatnonzero(info[s])
        if not len(idx):
            continue
        total = -2.0 * math.log(founders)
        for p, j in zip(idx[:-1], idx[1:]):
            rho = -math.expm1(-float(np.sum(hazards[p + 1 : j + 1])))
            total += 2.0 * math.log1p(-rho * (1 - 1 / founders))
        out[s] = total
    return out


# ---------------------------------------------------------------------------------------------- package glue
def workspace(
    synthetic,
    *,
    resident=True,
    capacity=None,
    message_step=None,
    surrogate_one_bin_morgans=None,
    surrogate_max_bins_per_block=None,
    corrected=False,
):
    """The package's ComponentWorkspace over a synthetic component (the stage's construction, explicit storage).
    ``corrected``: the evidence is said to carry the read-sharing correction (the surrogate's path strength)."""
    from haplotype_reconstruction.science.assembly.refinement.component_workspace import ComponentWorkspace
    from haplotype_reconstruction.science.assembly.refinement.parameters import (
        DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK,
        DEFAULT_SURROGATE_ONE_BIN_MORGANS,
    )
    from haplotype_reconstruction.stages.assembly.storage import Windows

    sites = synthetic.evidence.shape[1]

    def factory(ev, kept, partial, hazards):
        return Windows(ev, kept, partial, hazards, resident=resident, capacity=sites if capacity is None else capacity)

    return ComponentWorkspace(
        synthetic.panels,
        synthetic.evidence,
        surrogate_one_bin_morgans=(
            DEFAULT_SURROGATE_ONE_BIN_MORGANS if surrogate_one_bin_morgans is None else surrogate_one_bin_morgans
        ),
        surrogate_max_bins_per_block=(
            DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK
            if surrogate_max_bins_per_block is None
            else surrogate_max_bins_per_block
        ),
        genetic_map=synthetic.genetic_map,
        windows_factory=factory,
        message_step=message_step,
        corrected=corrected,
    )


def settings(synthetic, *, polish=False, reverse=False, level=3, sweep_limit=100, work=None, branches=16):
    """RefinementSettings of a final-level component."""
    from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
    from haplotype_reconstruction.science.assembly.refinement.run import RefinementSettings

    extra = {} if work is None else dict(window_work_coefficient=work)
    config = RefinementParameters(
        polish=polish, sweep_limit=sweep_limit, alternative_branches=branches, **extra
    )
    return RefinementSettings(
        config,
        1,
        CountRuleParameters(bootstrap_resamples=200),
        level,
        synthetic.genetic_map,
        reverse,
    )


def refine(synthetic, *, cores=1, storage=None, records=None, incoming=(), context=None, **options):
    """Run the stage's refine_component on a synthetic component; returns (FounderComponent, ComponentRefinement)."""
    from haplotype_reconstruction.stages.assembly.refinement import refine_component
    from haplotype_reconstruction.stages.assembly.team import RefinementTeam

    return refine_component(
        0,
        synthetic.component,
        synthetic.panels,
        synthetic.evidence,
        context,
        settings(synthetic, **options),
        RefinementTeam(cores),
        records,
        incoming=incoming,
        storage=storage,
    )


class MemoryRecords:
    """An in-memory RefinementRecords capability (load/save/scoped), as the stage's record scope behaves."""

    def __init__(self, store=None, prefix=""):
        self.store = {} if store is None else store
        self.prefix = prefix

    def load(self, name):
        return self.store.get(f"{self.prefix}/{name}")

    def save(self, name, payload):
        self.store[f"{self.prefix}/{name}"] = payload
        return name

    def scoped(self, sub, *, nthreads=None):
        return MemoryRecords(self.store, f"{self.prefix}/{sub}")


def team(cores=1):
    from haplotype_reconstruction.stages.assembly.team import RefinementTeam

    return RefinementTeam(cores)


def engine(ws, *, context=None, polish=False, reverse=False, records=None, sweep_limit=100, work=None):
    """A SweepEngine over a workspace (no records unless given)."""
    from haplotype_reconstruction.science.assembly.refinement.fit import SweepEngine
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters

    extra = {} if work is None else dict(window_work_coefficient=work)
    config = RefinementParameters(polish=polish, sweep_limit=sweep_limit, **extra)
    return SweepEngine(ws, context, config, records, reverse=reverse)


def raw_scores(ws, rows, *, table=True):
    """The package's per-sample F_s without normalisers (objective.score_panel through the resident window)."""
    from haplotype_reconstruction.science.assembly.refinement.objective import score_panel, selected_alleles

    rows = np.ascontiguousarray(rows, np.int64)
    haps = selected_alleles(ws.leaves, ws.offsets, rows)
    win = ws.windows.view(len(rows))
    return np.asarray(score_panel(haps, win, [(0, ws.samples, 1)], (1 << 31) if table else 0, team()))


def messages(ws, rows, *, lex=False):
    """Dense normalised block messages of a panel (messages.messages / messages_lex) over all samples."""
    from haplotype_reconstruction.science.assembly.refinement import messages as kernels
    from haplotype_reconstruction.science.assembly.refinement.objective import selected_alleles

    rows = np.ascontiguousarray(rows, np.int64)
    K, B = rows.shape
    Q = K * (K + 1) // 2
    S = ws.samples
    haps = selected_alleles(ws.leaves, ws.offsets, rows)
    win = ws.windows.view(K)
    fwd, bwd = np.zeros((B + 1, S, Q)), np.zeros((B + 1, S, Q))
    fscale, bscale = np.zeros((B, S)), np.zeros((B, S))
    if lex:
        fcnt, bcnt = np.zeros((B + 1, S, Q)), np.zeros((B + 1, S, Q))
        kernels.messages_lex(haps, win, ws.offsets, 0, S, fwd, bwd, fcnt, bcnt, fscale, bscale)
        return dict(haps=haps, win=win, fwd=fwd, bwd=bwd, fcnt=fcnt, bcnt=bcnt, fscale=fscale, bscale=bscale)
    kernels.messages(haps, win, ws.offsets, 0, S, fwd, bwd, fscale, bscale)
    return dict(haps=haps, win=win, fwd=fwd, bwd=bwd, fscale=fscale, bscale=bscale)


def h_reference(emissions, cols, focal, path, penalty, start, end):
    """RS05/RS06 reference of the binned surrogate H of one focal path: per sample, the maximum over unordered pair
    state paths of start(z_-1) + sum over bins [e_t(z_t) - penalty x (z_t != z_{t-1})] + end(z_last), where state
    {a, b} emits the block's packed pair (row of a, row of b) with the focal founder's rows given by `path` (one row
    per unit) and every other founder's by cols[u]. start, end: (S, Q) flank messages. Plain NumPy over states."""
    K = cols.shape[1]
    first = np.array([a for a in range(K) for b in range(a, K)])
    second = np.array([b for a in range(K) for b in range(a, K)])
    v = np.asarray(start, np.float64).copy()
    for u, emis in enumerate(emissions):
        ra = np.where(first == focal, path[u], cols[u][first])
        rb = np.where(second == focal, path[u], cols[u][second])
        hi, lo = np.maximum(ra, rb), np.minimum(ra, rb)
        packed = hi * (hi + 1) // 2 + lo
        for t in range(emis.shape[2]):
            v = np.maximum(v, v.max(axis=1, keepdims=True) - penalty) + emis[:, packed, t]
    return float(np.sum(np.max(v + end, axis=1)))
