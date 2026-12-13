"""Small synthetic pedigree decision inputs with constructed relationships (PD01-PD29 method tests).

Every input here is built from a pedigree written down in the test (AGENTS 2.4): sample names are neutral
identifiers that carry no cohort, sex or generation, every sample is a candidate parent of every other, and the
relationships enter only through the constructed per-unit scores. No pipeline run, no store, no painting.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from haplotype_reconstruction.contracts.pedigree import (
    CandidatePanel,
    GenomeScores,
    GuardRelatedness,
    ParentEligibility,
    RelationshipEvidence,
    TransmissionEvidence,
)
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters
from haplotype_reconstruction.science.pedigree.regimes import classify

# A nuclear family plus an unrelated sample: s2, s3 and s4 are full sibs, children of s0 and s1; s5 is unrelated.
FAMILY = {2: (0, 1), 3: (0, 1), 4: (0, 1)}

# Per-unit log-likelihood costs of a configuration (nats per unit): each missing true parent, each wrongly named one.
MISSING_PARENT = 5.0
WRONG_PARENT = 12.0
# Per-unit joint transmission contrast of a true parent -> child dyad (forward minus reverse, nats).
TRUE_DIRECTION = 3.0


def fast_parameters(**groups) -> PedigreeParameters:
    """Default pedigree parameters with a short birth-order chain and few bootstrap replicates (the model is
    unchanged: only the Monte Carlo lengths shrink, so the fixtures keep wide decision margins)."""
    base = PedigreeParameters()
    base = replace(
        base,
        # 500 kept full-fit sweeps: the shortest chain whose smoothed order odds, ln(2 S + 1), reach the release cut-off
        # RELEASE_LOG_ODDS (PedigreeParameters refuses shorter ones).
        order=replace(base.order, burn_in_sweeps=20, resample_sweeps=60, full_sweeps=500),
        resampling=replace(base.resampling, bootstrap_replicates=40),
    )
    return replace(base, **groups) if groups else base


def names(n: int) -> tuple[str, ...]:
    return tuple(f"s{i}" for i in range(n))


def full_panel(n: int) -> np.ndarray:
    """int64 [T, 3]: every unordered pair of every child (child, first, second), sorted by child then pair."""
    rows = [(c, a, b) for c in range(n) for a in range(n) for b in range(a + 1, n) if c not in (a, b)]
    return np.asarray(rows, dtype=np.int64).reshape(-1, 3)


def configuration_cost(child: int, named: tuple[int, ...], parents: dict[int, tuple[int, ...]]) -> float:
    """Per-unit log likelihood of naming ``named`` as the observed parents of ``child`` (0 for the true set)."""
    truth = set(parents.get(child, ()))
    chosen = set(named)
    return -(MISSING_PARENT * len(truth - chosen) + WRONG_PARENT * len(chosen - truth))


def pedigree_scores(
    parents: dict[int, tuple[int, ...]] = FAMILY,
    n: int = 6,
    units: int = 14,
    unit_morgans: float = 1.0,
    *,
    sample_ids: tuple[str, ...] | None = None,
    parameters: PedigreeParameters | None = None,
    panel: np.ndarray | None = None,
    exposed: float = 60.0,
    total_bins: float = 100.0,
) -> GenomeScores:
    """GenomeScores of ``units`` material units holding a constructed pedigree ``parents`` {child: parents}.

    Each unit's composite log likelihood is the configuration_cost of the row (the same in every unit), every
    eligible edge and panel pair is exposed in ``exposed`` of ``total_bins`` bins, and every true parent -> child
    dyad carries a forward-minus-reverse transmission contrast of TRUE_DIRECTION nats per unit (other dyads 0)."""
    ids = names(n) if sample_ids is None else tuple(sample_ids)
    eligibility = ParentEligibility.unrestricted(ids)
    edges = np.ascontiguousarray(np.argwhere(eligibility.parents), dtype=np.int64)
    trios = full_panel(n) if panel is None else np.asarray(panel, dtype=np.int64).reshape(-1, 3)
    h = units
    zero = np.tile([configuration_cost(c, (), parents) for c in range(n)], (h, 1))
    one = np.tile([configuration_cost(int(c), (int(p),), parents) for c, p in edges], (h, 1))
    two = np.tile([configuration_cost(int(c), (int(a), int(b)), parents) for c, a, b in trios], (h, 1))
    dyads = edges.copy()
    transmission = np.full((h, len(dyads)), -50.0)
    for d, (c, p) in enumerate(dyads.tolist()):
        if p in parents.get(c, ()):
            transmission[:, d] += TRUE_DIRECTION
    screen = np.where(eligibility.parents, 0.0, -np.inf)
    working = np.full(h, float(unit_morgans))
    material = float(working.sum())
    regime = classify(material, h, parameters or PedigreeParameters()).name
    return GenomeScores(
        ids,
        tuple(f"unit:{u}" for u in range(h)),
        CandidatePanel(trios, screen),
        edges,
        zero=np.ascontiguousarray(zero, dtype=np.float64),
        one=np.ascontiguousarray(one, dtype=np.float64),
        two=np.ascontiguousarray(two, dtype=np.float64),
        edge_matched=np.full((h, len(edges)), 0.8 * exposed),
        edge_exposed=np.full((h, len(edges)), float(exposed)),
        pair_explained=np.full((h, len(trios)), 0.8 * exposed),
        pair_exposed=np.full((h, len(trios)), float(exposed)),
        total_bins=np.full(h, float(total_bins)),
        junctions=np.full((h, n), 2.0),
        callable_bins=np.full((h, n), 1.9 * total_bins),
        informative_markers=np.full(h, 100, dtype=np.int64),
        junction_dyads=dyads,
        transmission_log_likelihood=transmission,
        working_morgans=working,
        material_morgans=material,
        regime=regime,
        real_contigs=("chr1",),
    )


def decide(scores: GenomeScores, parameters: PedigreeParameters):
    """Run the full-data fit, resampling, support and pedigree release on one process in plan order."""
    from haplotype_reconstruction.science.pedigree import resampling, run

    state = run.start_full_fit(scores, parameters)
    planned = resampling.plan(state.inputs, parameters, cpus=1)
    results = [resampling.evaluate_task(state.inputs, task) for task in planned.tasks]
    resampled = resampling.combine(state.inputs, planned, results)
    return run.complete_decision(state, resampled, parameters)


# Relatedness support units of the guard fixtures (RelatednessFamilies.support_units): 15, as on most simulated 4.32
# designs (TroMau has 42, the low-material designs 6).
SUPPORT_UNITS = 15


def family_relatedness(sample_ids, families: dict[int, int], support: float = 0.9,
                       support_units: int = SUPPORT_UNITS) -> GuardRelatedness:
    """Relatedness families {sample: family id} (others -1) with one member support for every member, a share of
    ``support_units`` support units."""
    n = len(sample_ids)
    family = np.full(n, -1, dtype=np.int64)
    member_support = np.full(n, np.nan)
    for sample, fid in families.items():
        family[sample] = fid
        member_support[sample] = support
    return GuardRelatedness(tuple(sample_ids), family, member_support, support_units)


def relationship_records(request, pair_margin=None, trio_margin=None, contigs=None):
    """Per-contig RelationshipEvidence for a frozen request: FEASIBLE log likelihood 0 and the best other process at
    -margin, so every margin d = FEASIBLE - max(processes) is min(0, margin) (callables of the sorted sample tuple;
    default 0: every sequence feasible). The whole margin sits on the first contig."""
    pair_margin = pair_margin or (lambda key: 0.0)
    trio_margin = trio_margin or (lambda key: 0.0)
    contigs = request.contigs if contigs is None else contigs
    out = []
    for index, contig in enumerate(contigs):
        pair = np.zeros((len(request.dyads), 4))
        trio = np.zeros((len(request.trios), 4))
        pair[:, 1:] = -1e3
        trio[:, 1:] = -1e3
        if index == 0:
            for i, key in enumerate(map(tuple, request.dyads.tolist())):
                pair[i, 1] = -float(pair_margin(key))
            for i, key in enumerate(map(tuple, request.trios.tolist())):
                trio[i, 1] = -float(trio_margin(key))
        out.append(RelationshipEvidence(contig, request.sample_ids, request.dyads, request.trios, pair, trio, ()))
    return tuple(out)


def transmission_records(transmission_request, contigs, par_minus_alt: float = 5.0, segments: int = 3):
    """Per-contig TransmissionEvidence: every requested edge gets ``segments`` 1-Morgan segments on the first contig
    with PAR - max(REL, UNR) = ``par_minus_alt`` nats each (later contigs carry no segments)."""
    e = len(transmission_request.parents)
    out = []
    for index, contig in enumerate(contigs):
        k = segments if index == 0 else 0
        offsets = np.arange(e + 1, dtype=np.int64) * k
        ll = np.zeros((e * k, 3))
        ll[:, 0] = par_minus_alt
        ll[:, 2] = -1.0
        out.append(TransmissionEvidence(contig, transmission_request.sample_ids, transmission_request.digest, offsets,
                                        ll, np.ones(e * k)))
    return tuple(out)


def fit_inputs(scores: GenomeScores, parameters: PedigreeParameters):
    """The decision's fit inputs (alternatives, exposure, direction evidence, LOBO totals) of ``scores``."""
    from haplotype_reconstruction.science.pedigree import run

    return run.start_inputs(scores, parameters).inputs


def with_unit_values(scores: GenomeScores, **arrays) -> GenomeScores:
    """``scores`` with some unit arrays replaced (C-contiguous float64 copies)."""
    return replace(scores, **{k: np.ascontiguousarray(v, dtype=np.float64) for k, v in arrays.items()})


# ------------------------------------------------------------------------- release-rule operands
def small_alternatives(n: int = 4, panel: np.ndarray | None = None):
    """The configuration rows of an n-sample universe with the full (or given) M2 panel."""
    from haplotype_reconstruction.science.pedigree import alternatives as alternatives_module

    scores = pedigree_scores(parents={}, n=n, units=4, panel=panel)
    return alternatives_module.build(scores, ParentEligibility.unrestricted(scores.sample_ids))


def row_of(alternatives, child: int, parents: tuple[int, ...] = ()) -> int:
    """The configuration row of ``child`` naming exactly ``parents`` (any order)."""
    rows = alternatives.rows
    for r in alternatives.child_rows[child]:
        named = tuple(sorted(int(p) for p in rows[r, 1:] if p >= 0))
        if named == tuple(sorted(parents)):
            return int(r)
    raise KeyError((child, parents))


def order_fit(state_scores, identity_scores=None, rank=None):
    """An OrderFit holding the given configuration scores (the birth-order layer's output) and consensus ranks."""
    from haplotype_reconstruction.science.pedigree.order import OrderDiagnostics, OrderFit

    state_scores = np.asarray(state_scores, dtype=np.float64)
    identity = state_scores.copy() if identity_scores is None else np.asarray(identity_scores, dtype=np.float64)
    n = 0 if rank is None else len(rank)
    return OrderFit(state_scores, identity, np.asarray(rank if rank is not None else np.zeros(n), dtype=np.float64),
                    OrderDiagnostics(1, 0, 0))


def neutral_orientation(n: int):
    from haplotype_reconstruction.contracts.pedigree import Orientation

    return Orientation(np.full((n, n), 0.5), np.zeros((n, n)), np.zeros(n), np.ones(n))


def release_selection(alternatives, local_rows: dict[int, int], graph_rows: dict[int, int] | None = None,
                      reasons: dict[int, str] | None = None, states: dict[int, int] | None = None):
    """A full-fit Selection with the given local (and graph) rows; children absent from ``local_rows`` keep
    ``states`` (default unresolved) and no row."""
    from haplotype_reconstruction.contracts.pedigree import Selection

    n = alternatives.n_samples
    local_row = np.full(n, -1, dtype=np.int64)
    local_state = np.full(n, -1, dtype=np.int8)
    for child, state in (states or {}).items():
        local_state[child] = state
    for child, row in local_rows.items():
        local_row[child] = row
        local_state[child] = alternatives.states[row]
    graph_row = local_row.copy()
    for child, row in (graph_rows or {}).items():
        graph_row[child] = row
    reason = tuple((reasons or {}).get(c) for c in range(n))
    a = len(alternatives.rows)
    return Selection(np.zeros((n, 3)), np.zeros((n, 3)), np.full((n, 3), 1 / 3), np.zeros(a), np.full((n, 3), 1 / 3),
                     local_state, local_row, graph_row, np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan),
                     np.full(n, 5.0), np.full(n, 5.0), reason)


def passing_evidence(selection, alternatives, **overrides):
    """ChildEvidence in which every support passes every release cutoff (1.0), 10 informative units, every edge oriented
    and every M0 prior agreeing; ``overrides`` replace fields (arrays copied in)."""
    from haplotype_reconstruction.contracts.pedigree import ChildEvidence

    n = alternatives.n_samples
    rows = alternatives.rows

    def parents(row):
        out = np.full(2, -1, dtype=np.int64)
        if row >= 0:
            named = [int(p) for p in rows[row, 1:] if p >= 0]
            out[: len(named)] = named
        return out

    local = np.stack([parents(int(r)) for r in selection.local_row])
    graph = np.stack([parents(int(r)) for r in selection.graph_row])
    graph_state = np.array([alternatives.states[r] if r >= 0 else -1 for r in selection.graph_row], dtype=np.int8)
    conflict = (selection.local_row >= 0) & (selection.graph_row != selection.local_row)
    ones, pair = np.ones(n), np.where(local >= 0, 1.0, np.nan)
    gpair = np.where(graph >= 0, 1.0, np.nan)
    fields = dict(
        local_parents=local, graph_parents=graph, graph_state=graph_state, graph_conflict=conflict,
        informative_units=np.full(n, 10.0), state_bootstrap=ones.copy(), state_loco=ones.copy(),
        configuration_bootstrap=ones.copy(), configuration_loco=ones.copy(),
        configuration_graph_bootstrap=ones.copy(), configuration_graph_loco=ones.copy(),
        parent_bootstrap=pair.copy(), parent_loco=pair.copy(), graph_parent_bootstrap=gpair.copy(),
        graph_parent_loco=gpair.copy(), graph_configuration_bootstrap=ones.copy(),
        graph_configuration_loco=ones.copy(), orientation_resolved=np.ones((n, 2), bool),
    )
    for name, value in overrides.items():
        fields[name] = np.array(value, copy=True)
    return ChildEvidence(**fields)


def support_counts(selection, alternatives, fits: int = 100, *, state=None, configuration=None, parent=None):
    """SupportCounts in which ``fits`` fits all repeat the full fit's local and graph choices; ``state``,
    ``configuration`` and ``parent`` {(child[, parent]): count} override individual counts."""
    from haplotype_reconstruction.contracts.pedigree import EdgeCounts, SupportCounts
    from haplotype_reconstruction.science.pedigree.resampling import named_edges

    n = alternatives.n_samples
    rows = alternatives.rows
    keys = named_edges(rows, n)
    local_configuration = np.zeros(len(rows), np.int64)
    graph_configuration = np.zeros(len(rows), np.int64)
    local_state = np.zeros((n, 3), np.int64)
    local_parent = np.zeros(len(keys), np.int64)
    graph_parent = np.zeros(len(keys), np.int64)
    for child in range(n):
        row, graph_row = int(selection.local_row[child]), int(selection.graph_row[child])
        if selection.local_state[child] >= 0:
            local_state[child, selection.local_state[child]] = fits
        if row >= 0:
            local_configuration[row] = fits
            for p in rows[row, 1:]:
                if p >= 0:
                    local_parent[np.searchsorted(keys, child * n + p)] = fits
        if graph_row >= 0:
            graph_configuration[graph_row] = fits
            for p in rows[graph_row, 1:]:
                if p >= 0:
                    graph_parent[np.searchsorted(keys, child * n + p)] = fits
    for (child, s), count in (state or {}).items():
        local_state[child, s] = count
    for row, count in (configuration or {}).items():
        local_configuration[row] = graph_configuration[row] = count
    for (child, p), count in (parent or {}).items():
        local_parent[np.searchsorted(keys, child * n + p)] = count
        graph_parent[np.searchsorted(keys, child * n + p)] = count
    return SupportCounts(local_configuration, graph_configuration, local_state, EdgeCounts(keys, local_parent, n),
                         EdgeCounts(keys, graph_parent, n), fits)


def resampling_of(bootstrap, loco=None):
    from haplotype_reconstruction.contracts.pedigree import Resampling

    return Resampling(bootstrap, bootstrap if loco is None else loco, np.ones((1, 1)), 1)


def published_budget(morgans=0.8, reverse=False, second=()):
    """All assertion types. The individual edge goes to phase even when the count is undetermined."""
    from haplotype_reconstruction.contracts.pedigree import ChromosomeSummaryView
    from haplotype_reconstruction.science.pedigree import budget, budget_release
    from haplotype_reconstruction.science.pedigree.regimes import MaterialAxis

    ids = ("a", "b", "x", "y", "z")
    kinds = np.array([1, -1, 0, 2, 3], dtype=np.int32)
    parents = np.array([[-1, -1], [-1, -1], [0, 1], [0, -1], [1, -1]], dtype=np.int32)
    risk = np.ones((5, 4))
    called = np.flatnonzero(kinds >= 0)
    risk[called, kinds[called]] = budget.RELEASE_ERROR / 4
    from types import SimpleNamespace

    second_set = np.zeros((5, 5), dtype=np.bool_)
    second_set[4, list(second)] = True
    set_risk = np.ones(5)
    if second:
        set_risk[4] = budget.RELEASE_ERROR / 2
    claims = SimpleNamespace(kind=kinds, edges=parents, risks=risk, second_set=second_set, set_risk=set_risk)
    summary = (ChromosomeSummaryView("one", 1, 1, 6, None, morgans),)
    axis = MaterialAxis(("one",), (0.0,), (morgans,), morgans, round(morgans))
    params = replace(fast_parameters(), reverse_conventions=reverse)
    return budget_release.assemble(ids, summary, axis, None, params, claims, np.array([[12, 15, 13, 10, 11]]))
