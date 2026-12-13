"""Run the tail exchange on the final components of an assembly and keep its report.

Owns: the contig's read model for the move (the painting's read-state builder fitted from the evidence records with
the run's detection threshold; no calibration product, so the move runs before the calibration barrier), the
identity of what it reads, the sample batches (sized to a memory budget; gains are summed over samples), the pass
loop of each component, the origin map and the report. Science decides every move
(science.assembly.tail_exchange); nothing here estimates an allele.
Method: docs/methods/founder_refinement.md#tail-exchange.

A component's step: price every tail exchange (one forward and one backward pass per sample), commit the best
eligible candidate that passes the acceptance rule, repeat until none passes. Every commitment raises the cohort's
read-state log likelihood by more than the acceptance quantum and the panels are finitely many, so the step ends.

Release families. Every interior block boundary is eligible and all evaluated families are preserved. For each
committed component, the origin map names the entry row carried by each final row in each block. Release uses
it to evaluate families on their original rows and carry their masks and vetoes to the exchanged rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from time import perf_counter, process_time
from typing import Any

import numpy as np
from numba.typed import List

from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.engine.records import record_diagnostic
from haplotype_reconstruction.science.assembly import orders
from haplotype_reconstruction.science.assembly.refinement.component_workspace import (
    coded_leaf,
    component_evidence,
    frozen,
    map_hazards,
)
from haplotype_reconstruction.science.assembly.refinement.objective import selected_alleles
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    ACCEPTANCE_GAIN_FLOOR,
    DEFAULT_GENOTYPE_ERROR,
)
from haplotype_reconstruction.science.assembly.tail_exchange import (
    candidate_price,
    choose_exchange,
    evidence_profile,
    exchange_tails,
    passing_candidates,
    tail_gains,
    tail_gains_for_samples,
)
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.read_pairs import ORDERED_CODES, ordered_pair_terms

_SCIENCE_TAIL_GAINS = tail_gains

__all__ = [
    "TailExchangeSource",
    "ReadTerms",
    "open_builder",
    "open_read_terms",
    "source_identity",
    "offers_candidates",
    "tail_exchange_components",
]

# Working memory of one component's sample batch (bytes; dimension-only: gains are summed over samples, so no
# value depends on the batch beyond the order of that sum). ReadTerms.sample_bytes counts the per-sample share.
BATCH_BYTES = 8 << 30


@dataclass(frozen=True)
class TailExchangeSource:
    """What the final assembly task needs to build the move's read model: the checkpoint root, the contig, the
    painting parameters with assembly's class count, and the path strength. Picklable; resolved inside the task."""

    root: str
    contig: str
    painting: PaintingParameters
    weight: float


def source_identity(store, manifest) -> str:
    """Digest of what the move reads beyond the final role's own upstream (stages.assembly.records.expected): the
    painting's read-state settings and path divisor, the evidence identity of every analysed contig (the run's
    read-sharing detection threshold is computed from all of them) and the observation product (the outlier rate
    and the misread rate)."""
    from ...contracts.contigs import AnalysisContigs
    from ...contracts.payload import from_payload, to_payload
    from ...core.digest import json_digest
    from ..evidence import records as evidence_records
    from ..observation import records as observation_records

    painting = from_payload(PaintingParameters, manifest["parameters"]["painting"])
    return json_digest(dict(
        read_state=to_payload(painting.read_state),
        path_divisor=float(painting.path_divisor),
        detection=[
            evidence_records.expected(store, manifest, product="evidence", contig=contig).identity
            for contig in AnalysisContigs.from_manifest(manifest).included
        ],
        observation=observation_records.expected(store, manifest).identity,
    ))


class ReadTerms:
    """The contig's read-state site terms for sample batches (science.painting.read_pairs)."""

    def __init__(self, builder, likelihoods, loo, epsilon: float, misread: float, samples: int):
        self.builder = builder
        self.likelihoods = likelihoods
        self.loo = loo
        self.epsilon = float(epsilon)
        self.misread = float(misread)
        self.samples = int(samples)
        self.classes = 2 * int(builder.minor) + 3
        self.summary: dict[str, Any] = {}

    def batch(self, columns: np.ndarray, rows: slice, active: np.ndarray):
        """(terms float64[n, L, 10, C], edges float64[n, L, C, C], initial float64[n, C], site laws float64[n, L,
        C], bypass bool[n]) of the samples ``rows`` at the contig columns ``columns``; ``active`` bool[n, L] the
        consumer's sites."""
        bypass, operators, laws, class_lik = self.builder.site_parts(columns, rows)
        classes = int(laws.shape[2])
        n, sites = active.shape
        values = self.likelihoods
        gl = values.gather(rows, columns) if hasattr(values, "gather") else np.asarray(values[rows][:, columns])
        gl = np.ascontiguousarray(gl)       # the evidence's own precision (float64, or float32 where stored so)
        if gl.dtype not in (np.float32, np.float64):
            gl = gl.astype(np.float64)
        loo = np.ascontiguousarray(self.loo[rows][:, columns], dtype=np.float32)
        terms = np.zeros((n, sites, ORDERED_CODES, classes), np.float64)
        edges = np.zeros((n, sites, classes, classes), np.float64)
        initial = np.zeros((n, classes), np.float64)
        site_laws = np.zeros((n, sites, classes), np.float64)
        bypass = np.ascontiguousarray(bypass, dtype=np.bool_)
        ordered_pair_terms(
            np.ascontiguousarray(active), bypass, np.ascontiguousarray(operators, dtype=np.float64),
            np.ascontiguousarray(laws, dtype=np.float64), np.ascontiguousarray(class_lik, dtype=np.float64),
            gl, loo, self.epsilon, self.misread, terms, edges, initial, site_laws,
        )
        return terms, edges, initial, site_laws, bypass

    def release_working(self) -> None:
        """Drop the builder's reference to its latest parts (it pins them for an immediate repeat of the same batch)."""
        if hasattr(self.builder, "_last"):
            self.builder._last = None

    def term_bytes(self, sites: int) -> int:
        """Bytes of one sample's terms, edges, entry law and bypass flag (what batch returns)."""
        classes = self.classes
        return int(sites * 8 * (ORDERED_CODES * classes + classes * classes + classes) + 8 * classes + 1)

    def sample_bytes(self, columns: np.ndarray, founders: int, blocks: int) -> int:
        """Working bytes of one sample of a batch: the builder's parts at the sites and its transient depth chain
        over the evidence span (ReadEmissionBuilder.sample_bytes's accounting), the terms, edges, likelihood and
        frequency slices, the profile rows, and one thread's messages and the sample's gains."""
        classes, sites = self.classes, len(columns)
        offsets = int(getattr(self.builder, "_max_offsets", 1))
        span = int(columns[-1]) - int(columns[0]) + 1 if sites else 0
        parts = sites * ((classes * classes + 5 * classes) * 8 + 25)
        transient = (span * (4 + 5 * offsets + classes * classes) + offsets * offsets) * 8
        own = sites * (8 * (ORDERED_CODES * classes + classes * classes + classes + 3) + 8 + 5)
        pairs = founders * (founders - 1) // 2
        # one thread's forward messages and row sums, and the sample's two gain tables (with and without read memory)
        messages = 8 * blocks * (founders * founders * classes + 3 * pairs)
        return int(parts + transient + own + messages)


def offers_candidates(components: Sequence[FounderComponent]) -> bool:
    """Whether any component has two founder rows and two blocks (a tail to exchange)."""
    return any(int(c.founders) >= 2 and int(c.stop) - int(c.start) >= 2 for c in components)


def open_builder(source: TailExchangeSource, *, evidence=None):
    """(read-state builder, painting parameters with the run's detection threshold, reader, store, evidence, founder
    view) of the contig's read model from its evidence records (``evidence``: the contig's evidence when the caller
    already holds it). The caller checks that the read state is on (read_classes > 1)."""
    from ..evidence import records as evidence_records
    from ..inputs.products import task_inputs
    from ..painting.read_state import run_detection, stage_builder, with_detection

    reader, store = task_inputs(source.root)
    request = evidence_records.result_reader(store, reader.manifest, product="evidence", contig=source.contig)
    if evidence is None:
        evidence = reader.require(request, source.contig)
    founder = evidence.founder_view()
    # The run's family-wise read-sharing detection threshold, from every analysed contig's evidence record: the
    # same z* the calibration records for the paintings.
    painting = with_detection(source.painting, run_detection(store, reader.manifest, source.painting.read_state))
    builder = stage_builder(
        None, store.contig(source.contig), request.identity, evidence.cohort_frequencies, None, painting,
        unit_batches=True,
    )
    builder.cache_bytes = 0    # each consumer holds its own batch; the builder's parts cache would double it
    return builder, painting, reader, store, evidence, founder


def open_read_terms(source: TailExchangeSource) -> ReadTerms | None:
    """The contig's read terms from its evidence records, or None when the read state is off (read_classes = 1)."""
    if int(source.painting.read_classes) == 1:
        return None
    from ..observation import records as observation_records

    builder, painting, reader, store, evidence, founder = open_builder(source)
    read = ReadTerms(
        builder, founder.likelihoods, evidence.loo_frequencies,
        observation_records.outlier_rate_blocks(reader, store), observation_records.allele_misread(),
        int(founder.likelihoods.shape[0]),
    )
    library = np.asarray(builder.library)
    read.summary = dict(
        detection_z=float(painting.read_state.detection_z),
        libraries=[
            dict(samples=int((library == k).sum()), status=str(getattr(law, "status", "all-sample law")))
            for k, law in enumerate(builder.survivals)
        ],
        outlier_rate=read.epsilon, allele_misread=read.misread,
    )
    return read


def _pair_table(founders: int) -> np.ndarray:
    return np.array([(a, b) for a in range(founders) for b in range(a + 1, founders)], np.int64).reshape(-1, 2)


def _eligible(blocks: int) -> np.ndarray:
    """The interior boundaries, indexed by the component block to the right of the cut."""
    eligible = np.ones(blocks, dtype=bool)
    eligible[:1] = False
    return eligible


def tail_exchange_component(
    number: int,
    component: FounderComponent,
    panels: Sequence[PreparedPanel],
    latent: Sequence[np.ndarray | None],
    evidence: np.ndarray,
    settings,
    read: ReadTerms,
    weight: float,
    team: Any,
) -> tuple[FounderComponent, dict[str, Any], np.ndarray | None]:
    """One component's tail exchange: component, report and int32[K, B] origin map if a move commits.

    ``panels`` are the component's prepared panels (exchange rows included) with their latent identities;
    ``evidence`` is its centred scoring view; ``settings`` supplies the map and the site mask F reads.
    """
    rows = np.ascontiguousarray(component.rows, np.int64)
    founders, blocks = rows.shape
    report: dict[str, Any] = dict(
        component=int(number), founders=int(founders), blocks=int(blocks), commitments=[], passes=0,
        status="no candidate",
    )
    if founders < 2 or blocks < 2:
        return component, report, None
    config = settings.config
    if settings.genetic_map is None:
        raise ValueError("founder refinement needs the contig's genetic map (map-derived switch costs)")
    if config.genotype_error != DEFAULT_GENOTYPE_ERROR:
        raise ValueError("the robust emission's genotype error is fixed at 0.01")
    # Compute active sites and switch costs directly from evidence without building ComponentWorkspace,
    # binned surrogate emissions, SweepEngine or a 4+ GiB Windows table.
    evidence = frozen(evidence, np.float32)
    samples = int(evidence.shape[0])
    leaves = List(
        [coded_leaf(panel, None if latent is None else latent[block]) for block, panel in enumerate(panels)]
    )
    offsets = np.ascontiguousarray([0, *np.cumsum([panel.sites for panel in panels])], np.int64)
    kept = np.ascontiguousarray(
        np.concatenate([np.asarray(panel.kept, np.bool_) & np.any(panel.inference >= 0, axis=0) for panel in panels]),
        np.bool_,
    )
    positions = np.concatenate([np.asarray(panel.positions, np.int64) for panel in panels])
    hazards = np.ascontiguousarray(
        map_hazards(positions, settings.genetic_map, config.reset_rate, config.map_probability_floor),
        np.float64,
    )
    with team.scope(min(team.cores, samples)):
        active, costs = evidence_profile(evidence, kept, hazards, founders)
    del kept, positions, hazards
    # contig site index of every site of the component (the axis of the evidence, the scoring view and the builder)
    columns = np.concatenate([
        np.arange(int(panel.site_start), int(panel.site_start) + int(panel.sites), dtype=np.int64) for panel in panels
    ])
    sites = int(offsets[-1])
    if len(columns) != sites or read.samples != samples:
        raise ValueError("the tail exchange's read terms and the refinement workspace disagree on their axes")
    pairs = _pair_table(founders)
    # One budget: the read terms kept across the passes (they do not depend on the panel) come out of it first, and
    # are kept only when that leaves at least half of it for the builder's working batch.
    kept_bytes = samples * read.term_bytes(sites)
    keep = 2 * kept_bytes <= BATCH_BYTES
    working = read.sample_bytes(columns, founders, blocks) - (read.term_bytes(sites) if keep else 0)
    batch = int(max(1, min(samples, (BATCH_BYTES - (kept_bytes if keep else 0)) // max(working, 1))))
    quantum = float(ACCEPTANCE_GAIN_FLOOR)
    eligible_cuts = _eligible(blocks)
    price = candidate_price(int(eligible_cuts.sum()) * len(pairs))
    report.update(
        samples=samples, sites=sites, batch=batch, active_sites=int(active.sum()), read_classes=int(read.classes),
        weight=float(weight), quantum=quantum, memory_price=price, read_model=read.summary,
    )
    origin = np.broadcast_to(np.arange(founders, dtype=np.int32)[:, None], rows.shape)
    held: dict[int, tuple] = {}
    wall, cpu = perf_counter(), process_time()
    while True:
        total = np.zeros((blocks, len(pairs)))
        strongest = np.full((blocks, len(pairs)), -np.inf)
        memory = np.zeros((blocks, len(pairs)))
        memory_strongest = np.full((blocks, len(pairs)), -np.inf)
        supporters = np.zeros((blocks, len(pairs)), np.int64)
        opponents = np.zeros((blocks, len(pairs)), np.int64)
        bypassed = 0
        with team.scope(min(team.cores, samples)):
            alleles = selected_alleles(leaves, offsets, rows)
            for start in range(0, samples, batch):
                span = slice(start, min(samples, start + batch))
                mask = np.ascontiguousarray(active[span])
                parts = held.get(start)
                if parts is None:
                    parts = read.batch(columns, span, mask)
                    if keep:
                        held[start] = parts
                terms, edges, initial, site_laws, bypass = parts
                step = np.ascontiguousarray(costs[span])
                gains = tail_gains(alleles, offsets, mask, step, terms, edges, initial, site_laws, bypass,
                                   float(weight), False)
                # the same score without read memory; the difference is what modelling read memory contributes.
                # Bypassed samples use one class, so their memoryless score equals gains (read-memory gain == 0).
                if bypass.all() and tail_gains is _SCIENCE_TAIL_GAINS:
                    linked = np.zeros_like(gains)
                elif not bypass.any() or tail_gains is not _SCIENCE_TAIL_GAINS:
                    linked = gains - tail_gains(alleles, offsets, mask, step, terms, edges, initial, site_laws, bypass,
                                                float(weight), True)
                else:
                    linked = np.zeros_like(gains)
                    non_bypassed = np.flatnonzero(~bypass).astype(np.int64)
                    linked[non_bypassed] = gains[non_bypassed] - tail_gains_for_samples(
                        alleles, offsets, mask, step, terms, edges, initial, site_laws, bypass,
                        float(weight), True, non_bypassed,
                    )
                total += gains.sum(axis=0)
                np.maximum(strongest, gains.max(axis=0), out=strongest)
                memory += linked.sum(axis=0)
                np.maximum(memory_strongest, linked.max(axis=0), out=memory_strongest)
                supporters += np.count_nonzero(gains > 0.0, axis=0)
                opponents += np.count_nonzero(gains < 0.0, axis=0)
                bypassed += int(bypass.sum())
                del parts, terms, edges, initial, site_laws, bypass, mask, step, gains, linked
                read.release_working()
        report["passes"] += 1
        report["bypassed_samples"] = bypassed
        eligible = np.broadcast_to(eligible_cuts[:, None], total.shape)
        offered = np.where(eligible, total, -np.inf)
        passing = passing_candidates(offered, strongest, quantum, memory, memory_strongest, price)
        scale = float(np.max(total[passing])) if passing.any() else 0.0
        tie_q = ties.quantum("refine_F", scale)
        choice = choose_exchange(
            offered, strongest, quantum, memory, memory_strongest, price,
            rows=rows, pairs=pairs, tie_quantum=tie_q,
        )
        if choice is None:
            report["remaining"] = _remaining(total, strongest, memory, memory_strongest, pairs, quantum, price)
            break
        cut, pair, gain, rest = choice
        a, b = (int(x) for x in pairs[pair])
        # Where the two rows hold the same prepared row on adjacent blocks around the cut, every cut across that
        # contiguous shared-row run is the same panel (equal score up to rounding): walk symmetrically to both
        # ends [left_cut, right_cut] of the passing run and commit the midpoint minimizing abs(2 * m - blocks).
        scored = cut
        left_cut = cut
        while left_cut > 1 and rows[a, left_cut - 1] == rows[b, left_cut - 1] and passing[left_cut - 1, pair]:
            left_cut -= 1
        right_cut = cut
        while right_cut + 1 < blocks and rows[a, right_cut] == rows[b, right_cut] and passing[right_cut + 1, pair]:
            right_cut += 1
        if left_cut < right_cut:
            mid_sum = left_cut + right_cut
            mid_cands = (mid_sum // 2,) if mid_sum % 2 == 0 else (mid_sum // 2, mid_sum // 2 + 1)
            cut = min(mid_cands, key=lambda m: (abs(2 * m - blocks), m))
        report["commitments"].append(dict(
            block=int(cut), scored_block=int(scored), bp=int(np.asarray(panels[cut].positions)[0]), rows=[a, b],
            gain=gain, gain_without_strongest=rest, memory_gain=float(memory[scored, pair]),
            memory_gain_without_strongest=float(memory[scored, pair] - memory_strongest[scored, pair]),
            samples_gaining=int(supporters[scored, pair]),
            samples_losing=int(opponents[scored, pair]),
        ))
        rows = exchange_tails(rows, cut, a, b)
        origin = exchange_tails(origin, cut, a, b)
    held.clear()
    wall, cpu = perf_counter() - wall, process_time() - cpu
    record_diagnostic(
        f"tail exchange, component {number} (K = {founders}, {blocks} blocks, {sites} sites, {samples} samples, "
        f"batch {batch}): {report['passes']} passes, {len(report['commitments'])} commitments "
        f"{[(c['block'], c['rows'], round(c['gain'], 1), round(c['memory_gain'], 1)) for c in report['commitments']]} "
        f"(block, rows, score gain, read-memory gain); "
        f"{wall:.1f} s wall, {cpu:.1f} s CPU"
    )
    if not report["commitments"]:
        report["status"] = "no commitment"
        return component, report, None
    # commitments name the working rows (the component's rows on entry); canonical_order[i] is the working row
    # that became final row i
    rows, order = orders.canonical_rows(rows)
    report.update(status="committed", canonical_order=np.asarray(order).tolist())
    return replace(component, rows=np.ascontiguousarray(rows, np.int32)), report, origin[order]


def _remaining(total, strongest, memory, memory_strongest, pairs, quantum, price) -> dict[str, Any] | None:
    """The best candidate left when the pass stops: the largest positive cohort gain, else the largest gain among
    candidates that change the score by more than the quantum, with its gains without the strongest sample, its
    memory gain and why it was not committed. None when no candidate changes the score (cut 0 is none)."""
    body = total[1:]
    if not body.size:
        return None
    if (body > 0.0).any():
        flat = int(np.argmax(body))
    elif (np.abs(body) > quantum).any():
        flat = int(np.argmax(np.where(np.abs(body) > quantum, body, -np.inf)))
    else:
        return None
    cut, pair = np.unravel_index(flat, body.shape)
    cut += 1
    gain, rest = float(total[cut, pair]), float(total[cut, pair] - strongest[cut, pair])
    linked = float(memory[cut, pair])
    linked_rest = float(memory[cut, pair] - memory_strongest[cut, pair])
    reason = ("cohort gain not above the quantum" if not gain > quantum
              else "not positive without its strongest sample" if not rest > 0.0
              else "read memory does not support it" if not (linked > max(quantum, price) and linked_rest > 0.0)
              else "unknown")
    return dict(block=int(cut), rows=[int(x) for x in pairs[pair]], gain=gain, gain_without_strongest=rest,
                memory_gain=linked, memory_gain_without_strongest=linked_rest, reason=reason)


def tail_exchange_components(
    components: Sequence[FounderComponent],
    prepared: Sequence[PreparedPanel],
    latent: Sequence[np.ndarray | None],
    scoring: np.ndarray,
    settings,
    families: Sequence[Any],
    read: ReadTerms,
    weight: float,
    team: Any,
) -> tuple[tuple[FounderComponent, ...], dict[str, Any], tuple, tuple[np.ndarray | None, ...]]:
    """The final components, the tail report, the original release families and the component origin maps.

    The input components follow the diplotype and site exchanges. The prepared panels include the exchange
    rows, and latent supplies their latent identities (exchange.latent_identities). The scoring array is the
    contig's centred view. The settings come from the last refinement level.
    """
    result, reports, origins = [], [], []
    for number, component in enumerate(components):
        panels = tuple(prepared[component.start : component.stop])
        team.sample_work = int(sum(panel.sites for panel in panels)) * int(component.founders) ** 2
        changed, report, origin = tail_exchange_component(
            number, component, panels, tuple(latent[component.start : component.stop]),
            component_evidence(scoring, panels), settings, read, weight, team,
        )
        result.append(changed)
        reports.append(report)
        origins.append(origin)
    return (
        tuple(result),
        dict(commitments=sum(len(r["commitments"]) for r in reports), components=reports),
        tuple(families),
        tuple(origins),
    )
