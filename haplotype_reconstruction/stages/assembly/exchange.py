"""Run diplotype and site exchanges on the refined components of a final assembly and keep their record.

Owns: execution of science.assembly.exchange on each component of the final role's last level (the refinement
workspace and engine that score a panel exactly), the ordinary refinement fit that follows a pass with
commitments, the component's equal-F family after it, and the product's exchange record (prepared rows appended
after completion). Science decides every move; nothing here estimates an allele.
Method: docs/methods/founder_refinement.md#diplotype-exchange.

A component runs a diplotype pass and then a site pass, each committing one move per round until none passes.
After either pass commits, the component gets the ordinary fixed-K fit of its level (SweepEngine.converge, with
the polish when the run's refinement has one). Publication requires convergence within the sweep cap,
completion within the window work limit, and preservation of the prepared paths of retained release
families. Both passes run again after publication.

Components are worked one after the other inside one task: every final assembly seen so far has exactly one
component per contig (119 of 119 contigs of the 4.21 development roots), and each component's kernels use the
task's whole team.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numba.typed import List

from haplotype_reconstruction.contracts.assembly import ReleaseFamily
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.engine.records import record_diagnostic
from haplotype_reconstruction.science.assembly import orders
from haplotype_reconstruction.science.assembly.exchange import (
    exchange_pass,
    extended_identity,
    offers_site_exchange,
    site_exchange_pass,
    spliced_identity,
    with_exchange_row,
    with_splice_row,
)
from haplotype_reconstruction.science.assembly.refinement.component_workspace import (
    ComponentWorkspace,
    coded_leaf,
    component_evidence,
    frozen,
    map_hazards,
)
from haplotype_reconstruction.science.assembly.refinement.costs import component_store_bytes
from haplotype_reconstruction.science.assembly.refinement.count import _terminal_family
from haplotype_reconstruction.science.assembly.refinement.fit import SweepEngine
from haplotype_reconstruction.science.assembly.refinement.objective import score_panel, selected_alleles
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    ACCEPTANCE_GAIN_FLOOR,
    DEFAULT_GENOTYPE_ERROR,
    PAIR_TABLE_BYTES,
)
from haplotype_reconstruction.science.assembly.refinement.reductions import panel_objective
from haplotype_reconstruction.science.assembly.refinement.run import MacroContext, RefinementSettings
from haplotype_reconstruction.science.assembly.refinement.window import (
    RESIDENT_BYTES,
    _fill_partial,
    map_normalisers,
    resident_bytes,
    window_sites,
)
from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkLimit
from haplotype_reconstruction.science.assembly.refinement.workspace import sample_ranges, sample_threads

from .storage import Windows

SCHEMA = 5
# The reason of an equal-F family of one fixed-K fit (count._terminal_family); such a family describes the panel
# it was computed on and is replaced when the exchange changes that panel.
_EQUAL_F = "same_k_equal_F"


def _windows(evidence, kept, partial, hazards):
    samples, sites = evidence.shape[:2]
    resident = resident_bytes(samples, sites, int(partial.sum())) <= RESIDENT_BYTES
    return Windows(evidence, kept, partial, hazards, resident=resident, capacity=window_sites(samples))


def _workspace(panels, latent, evidence, settings: RefinementSettings, *, windows_factory=_windows) -> ComponentWorkspace:
    config = settings.config
    return ComponentWorkspace(
        tuple(panels),
        evidence,
        surrogate_one_bin_morgans=config.surrogate_one_bin_morgans,
        surrogate_max_bins_per_block=config.surrogate_max_bins_per_block,
        genetic_map=settings.genetic_map,
        genotype_error=config.genotype_error,
        reset_rate=config.reset_rate,
        map_probability_floor=config.map_probability_floor,
        windows_factory=windows_factory,
        latent=None if all(item is None for item in latent) else tuple(latent),
        search_alleles_reversed=settings.search_alleles_reversed,
        corrected=settings.corrected,
    )


def has_candidates(component: FounderComponent, panels: Sequence[PreparedPanel]) -> bool:
    """Whether the component can offer a diplotype or site exchange."""
    if not panels:
        return False
    founders = int(component.founders)
    return founders >= 3 or offers_site_exchange(
        founders, sum(np.count_nonzero(panel.kept & np.any(panel.inference >= 0, axis=0)) for panel in panels)
    )


def _site_eligible(
    families: Sequence[ReleaseFamily], component: FounderComponent, offsets: np.ndarray
) -> np.ndarray:
    """bool[L] mask excluding strict interiors of release families with panels other than equal-F."""
    eligible = np.ones(int(offsets[-1]), dtype=bool)
    for family in families:
        if family.get("panels") and family.get("reason") != _EQUAL_F:
            lo = int(family["start"]) - int(component.start)
            hi = int(family["stop"]) - int(component.start)
            eligible[offsets[lo] + 1 : offsets[hi]] = False
    return eligible


def _family_rows_changed(families, component, before, after) -> bool:
    """Whether a retained family's multiset of whole prepared-row paths changed within its span."""
    for family in families:
        if family.get("panels"):
            lo = int(family["start"]) - int(component.start)
            hi = int(family["stop"]) - int(component.start)
            if orders.panel_key(before[:, lo:hi]) != orders.panel_key(after[:, lo:hi]):
                return True
    return False


def _empty_report(number: int, component: FounderComponent) -> dict[str, Any]:
    return dict(
        component=int(number),
        founders=int(component.founders),
        blocks=int(component.stop - component.start),
        passes=[],
        commitments=0,
    )


def empty_exchange(components: Sequence[FounderComponent] | int = 0) -> dict[str, Any]:
    """The exchange record of a product without exchange rows."""
    record = encode_exchange([])
    reports = [] if isinstance(components, int) else [_empty_report(n, c) for n, c in enumerate(components)]
    record["report"] = dict(components=reports, commitments=0)
    return record


def _update_windows(
    base_windows: Windows,
    evidence: np.ndarray,
    kept: np.ndarray,
    old_partial: np.ndarray,
    new_partial: np.ndarray,
    hazards: np.ndarray,
) -> Windows:
    """Update a component's Windows for ``new_partial``, reusing resident logs and switch costs when possible."""
    if np.array_equal(new_partial, old_partial):
        return base_windows
    samples, sites = base_windows.samples, base_windows.sites
    new_count = int(np.count_nonzero(new_partial))
    if (
        base_windows.resident
        and base_windows._logs is not None
        and resident_bytes(samples, sites, new_count) <= RESIDENT_BYTES
    ):
        updated = _windows(evidence, kept, new_partial, hazards)
        old_logs, old_plogs, old_pmap = base_windows._logs
        new_plogs = np.zeros((samples, max(1, new_count), 4), dtype=np.float64)
        new_pmap = np.full(sites, -1, np.int64)
        if new_count:
            new_pmap[updated.partial] = np.arange(new_count, dtype=np.int64)
            reused = old_partial & updated.partial
            if np.any(reused):
                new_plogs[:, new_pmap[reused], :] = old_plogs[:, old_pmap[reused], :]
            added = updated.partial & ~old_partial
            if np.any(added):
                delta_pmap = np.full(sites, -1, np.int64)
                delta_pmap[added] = new_pmap[added]
                idx = np.flatnonzero(added)
                _fill_partial(
                    updated.evidence,
                    updated.kept,
                    updated.partial,
                    new_plogs,
                    delta_pmap,
                    0,
                    0,
                    samples,
                    int(idx[0]),
                    int(idx[-1]) + 1,
                )
        updated._logs = (old_logs, new_plogs, new_pmap)
        for key, view in base_windows._costs.items():
            updated._costs[key] = (
                updated.evidence,
                updated.kept,
                updated.partial,
                updated.hazards,
                old_logs,
                new_plogs,
                new_pmap,
                view[7],
                view[8],
                view[9],
            )
        return updated
    return _windows(evidence, kept, new_partial, hazards)


class _ExchangeScorer:
    """Exact per-sample scorer for both exchange passes without surrogate emissions or a window solver."""

    def __init__(self, panels, latent, offsets, samples, windows, normalisers, *, leaves=None):
        self._leaves = (
            List(leaves)
            if leaves is not None
            else List(
                [coded_leaf(panel, None if latent is None else latent[block]) for block, panel in enumerate(panels)]
            )
        )
        self._offsets = offsets
        self._samples = int(samples)
        self._windows = windows
        self._normalisers = normalisers
        self._scores: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}

    def per_sample(self, panel, budget):
        key = orders.panel_key(panel)
        cached = self._scores.get(key)
        if cached is not None:
            return cached
        k = len(panel)
        with budget.scope(sample_threads(self._samples, budget)):
            alleles = selected_alleles(self._leaves, self._offsets, np.ascontiguousarray(panel, np.int64))
        with budget.scope(sample_threads(self._samples, budget)):
            window = self._windows.view(k, False)
        with budget.scope(sample_threads(self._samples, budget)):
            scores = np.asarray(
                score_panel(alleles, window, sample_ranges(self._samples, budget), PAIR_TABLE_BYTES, budget)
            )
        scores = scores + self._normalisers(k, budget)
        self._scores[key] = scores
        return scores


class _ExchangeBuilder:
    """Incremental scorer builder that updates cached block leaves, base_partial and base_windows on commits."""

    def __init__(self, panels, latent, evidence, kept, offsets, hazards, normalisers, team):
        self._evidence = evidence
        self._kept = kept
        self._offsets = offsets
        self._hazards = hazards
        self._samples = int(evidence.shape[0])
        self._normalisers = normalisers
        self._team = team
        self._base_panels = list(panels)
        self._base_latent = list(latent)
        self._base_block_partial = [
            self._block_partial(block, panel) for block, panel in enumerate(self._base_panels)
        ]
        self._base_leaves = [
            coded_leaf(panel, self._base_latent[block]) for block, panel in enumerate(self._base_panels)
        ]
        self._base_partial = (
            np.concatenate(self._base_block_partial) if self._base_block_partial else np.empty(0, np.bool_)
        )
        self._base_windows = _windows(evidence, kept, self._base_partial, hazards)

    def _block_partial(self, block: int, panel: PreparedPanel) -> np.ndarray:
        lo, hi = int(self._offsets[block]), int(self._offsets[block + 1])
        return self._kept[lo:hi] & np.any(panel.inference < 0, axis=0)

    def _diff(self, trial_panels, trial_latent):
        changed = [
            block
            for block, (panel, lat) in enumerate(zip(trial_panels, trial_latent, strict=True))
            if panel is not self._base_panels[block] or lat is not self._base_latent[block]
        ]
        if not changed:
            return changed, self._base_leaves, self._base_partial, {}
        leaves = list(self._base_leaves)
        partial_updates: dict[int, np.ndarray] = {}
        trial_partial = None
        for block in changed:
            panel = trial_panels[block]
            leaves[block] = coded_leaf(panel, trial_latent[block])
            block_part = self._block_partial(block, panel)
            if not np.array_equal(block_part, self._base_block_partial[block]):
                if trial_partial is None:
                    trial_partial = self._base_partial.copy()
                lo, hi = int(self._offsets[block]), int(self._offsets[block + 1])
                trial_partial[lo:hi] = block_part
                partial_updates[block] = block_part
        return changed, leaves, (self._base_partial if trial_partial is None else trial_partial), partial_updates

    def windows_for(self, partial: np.ndarray) -> Windows:
        if np.array_equal(partial, self._base_partial):
            return self._base_windows
        with self._team.scope(sample_threads(self._samples, self._team)):
            return _update_windows(
                self._base_windows, self._evidence, self._kept, self._base_partial, partial, self._hazards
            )

    def commit(self, panels, latent) -> None:
        changed, leaves, new_partial, partial_updates = self._diff(panels, latent)
        if not changed:
            return
        if partial_updates:
            self._base_windows = self.windows_for(new_partial)
            self._base_partial = new_partial
            for block, block_part in partial_updates.items():
                self._base_block_partial[block] = block_part
        for block in changed:
            self._base_panels[block] = panels[block]
            self._base_latent[block] = latent[block]
        self._base_leaves = leaves

    def __call__(self, trial_panels, trial_latent) -> _ExchangeScorer:
        _, leaves, trial_partial, partial_updates = self._diff(trial_panels, trial_latent)
        windows = self.windows_for(trial_partial) if partial_updates else self._base_windows
        return _ExchangeScorer(
            trial_panels, trial_latent, self._offsets, self._samples, windows, self._normalisers, leaves=leaves
        )


def exchange_component(
    number: int,
    component: FounderComponent,
    panels: Sequence[PreparedPanel],
    evidence: np.ndarray,
    context: MacroContext | None,
    settings: RefinementSettings,
    families: Sequence[ReleaseFamily],
    team: Any,
) -> tuple[FounderComponent, list[tuple], tuple[ReleaseFamily, ...], dict[str, Any]]:
    """One component's exchange step: (component, exchange rows, the component's release families, report).

    panels: the completion's prepared panels of the component; evidence: float32 (S, L_c, 3) its centred scoring
    view (component_evidence); context, settings: those of its level's refinement; families: the release families
    lying in the component; team: the task's thread team. Exchange rows: [(component-local block, source row,
    start, stop, donor, alleles, released)] in commitment order (alleles = the row's reading, released = its
    released calls; both None for a splice row). A fit that fails to converge within the sweep cap,
    stops at the window work limit, or changes retained family paths restores the iteration's snapshot
    and ends the step.
    """
    rows = np.ascontiguousarray(component.rows, np.int64)
    founders, blocks = rows.shape
    report = _empty_report(number, component)
    families = tuple(families)
    if not has_candidates(component, panels):
        return component, [], families, report
    retained = tuple(family for family in families if family.get("reason") != _EQUAL_F)
    active_families = families
    panels = list(panels)
    latent: list[np.ndarray | None] = [None] * blocks
    entries: list[tuple] = []
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    config = settings.config
    if settings.genetic_map is None:
        raise ValueError("founder refinement needs the contig's genetic map (map-derived switch costs)")
    if config.genotype_error != DEFAULT_GENOTYPE_ERROR:
        raise ValueError("the robust emission's genotype error is fixed at 0.01")
    evidence = frozen(evidence, np.float32)
    samples = int(evidence.shape[0])
    offsets = np.asarray([0, *np.cumsum([panel.sites for panel in panels])], np.int64)
    kept = np.concatenate(
        [np.asarray(panel.kept, np.bool_) & np.any(panel.inference >= 0, axis=0) for panel in panels]
    )
    positions = np.concatenate([np.asarray(panel.positions, np.int64) for panel in panels])
    hazards = map_hazards(positions, settings.genetic_map, config.reset_rate, config.map_probability_floor)
    normalisers_cache: dict[int, np.ndarray] = {}

    def normalisers(k: int, budget: Any) -> np.ndarray:
        found = normalisers_cache.get(k)
        if found is None:
            with budget.scope(sample_threads(samples, budget)):
                found = map_normalisers(evidence, kept, hazards, float(k))
            normalisers_cache[k] = found
        return found

    build = _ExchangeBuilder(panels, latent, evidence, kept, offsets, hazards, normalisers, team)

    with team.scope():
        while True:
            start = rows.copy()
            snapshot = (panels, latent, len(entries), active_families, report["commitments"])
            rows, panels, latent, added, outcome = exchange_pass(
                rows, panels, latent, evidence, kept, hazards, build, team
            )
            if added:
                build.commit(panels, latent)
            entries.extend(added)
            rows, panels, latent, added, site_outcome = site_exchange_pass(
                rows, panels, latent, evidence, kept, hazards, _site_eligible(active_families, component, offsets),
                build, team, reset_rate=config.reset_rate,
            )
            if added:
                build.commit(panels, latent)
            for round_ in site_outcome["rounds"]:
                for trial in round_["pricing_disagreements"]:
                    record_diagnostic(
                        f"[site exchange component {number} site {trial['site']} rows {trial['rows']}] "
                        f"priced gain {trial['priced_gain']:.6g} nats "
                        f"({trial['priced_gain_without_top']:.6g} without strongest), "
                        f"exact gain {trial['gain']:.6g} nats ({trial['gain_without_top']:.6g} without strongest)"
                    )
            entries.extend(added)
            passed = dict(
                outcome, site_exchange=site_outcome, rows_start=start.tolist(), rows_committed=rows.tolist(),
                polish=None,
            )
            report["passes"].append(passed)
            commitments = len(outcome["accepted"]) + len(site_outcome["accepted"])
            if not commitments:
                break
            report["commitments"] += commitments
            expected = outcome["F_committed"]
            if site_outcome["accepted"]:
                if expected is not None and site_outcome["accepted"][0]["F_before"] < expected - floor:
                    raise InvariantError("an exchange commitment lowered the exact objective")
                expected = site_outcome["F_committed"]
            engine = SweepEngine(
                _workspace(
                    panels,
                    latent,
                    evidence,
                    settings,
                    windows_factory=lambda _ev, _kp, part, _haz: build.windows_for(part),
                ),
                context,
                settings.config,
                None,
                f"component{number}.exchange",
                counter=orders.SharedCounter(),
                census_prefix=f"L{settings.level}/{int(component.start)}-{int(component.stop)}/K{int(founders)}/exchange",
                census=settings.census,
                source_start=component.start,
                reverse=settings.reverse,
            )
            before = float(panel_objective(np.asarray(engine.per_sample(rows, team), np.float64)))
            if before < float(expected) - floor:
                raise InvariantError("an exchange commitment lowered the exact objective")
            label = f"exchange.polish{len(report['passes'])}"
            reverted = None
            try:
                with engine.component_store(*component_store_bytes(len(engine.windows.templates), founders)):
                    fit = engine.converge(rows, label, team, polish=bool(getattr(settings.config, "polish", False)))
                    chosen, scores, live = fit, engine.per_sample(fit.rows, team), ()
                    if fit.summary.converged:
                        chosen, scores, live = _terminal_family(engine, [fit], fit, scores, team)
            except WindowWorkLimit:
                passed["polish"] = dict(
                    label=label, F_before=before, F_after=before, changed=False, converged=False,
                    window_work_limit=True,
                )
                reverted = "window work limit"
            else:
                polished = np.ascontiguousarray(chosen.rows, np.int64)
                after = float(panel_objective(np.asarray(scores, np.float64)))
                if after < before - floor:
                    raise InvariantError("the fit after an exchange lowered the exact objective")
                changed = orders.panel_key(polished) != orders.panel_key(rows)
                passed["polish"] = dict(
                    label=label, F_before=before, F_after=after, changed=changed,
                    converged=bool(fit.summary.converged),
                )
                if not fit.summary.converged:
                    reverted = "fit did not converge"
                elif _family_rows_changed(retained, component, start, polished):
                    reverted = "release family rows changed"
            if reverted is not None:
                rows = start
                panels, latent, entry_count, active_families, report["commitments"] = snapshot
                del entries[entry_count:]
                passed["reverted"] = reverted
                discarded = [
                    (f"diplotype row {move['v']} via {move['w']} on [{move['start']}, {move['stop']})", move)
                    for move in outcome["accepted"]
                ] + [
                    (f"site rows {move['rows']} at {move['site']}", move) for move in site_outcome["accepted"]
                ]
                moves = ", ".join(
                    f"{description} {move['gain']:.6g} nats ({move['gain_without_top']:.6g} without strongest)"
                    for description, move in discarded
                )
                record_diagnostic(f"[exchange component {number}] reverted ({reverted}): {moves}")
                break
            rows = polished
            fresh = tuple(
                ReleaseFamily.from_mapping(
                    dict(
                        family, start=int(component.start), stop=int(component.stop), source_level=int(settings.level)
                    )
                )
                for family in live
            )
            active_families = (*retained, *fresh)
    if not report["commitments"]:
        return component, [], families, report
    rows, _ = orders.canonical_rows(rows)
    report["rows_final"] = rows.tolist()
    report["families"] = dict(replaced=len(families) - len(retained), equal_F=len(active_families) - len(retained))
    changed_component = replace(component, rows=np.ascontiguousarray(rows, np.int32))
    return changed_component, entries, active_families, report


def exchange_components(
    components: Sequence[FounderComponent],
    prepared: Sequence[PreparedPanel],
    scoring: np.ndarray,
    contexts: Sequence[MacroContext | None],
    settings: RefinementSettings,
    families: Sequence[ReleaseFamily],
    team: Any,
) -> tuple[tuple[FounderComponent, ...], dict[str, Any], tuple[ReleaseFamily, ...]]:
    """The final components after the exchange step, the product's exchange record and its release families.

    components: the refined components of the last level; prepared: the completion's prepared panels (never
    changed; the record rebuilds the product's panels from them, apply_exchange); scoring: float32 (S, L, 3) the
    contig's centred scoring view; contexts: each component's L1 context; settings: the level's refinement
    settings; families: the level's release families; team: the task's thread team.
    """
    result, reports, rows = [], [], []
    remaining = list(families)
    for number, component in enumerate(components):
        panels = tuple(prepared[component.start : component.stop])
        if not has_candidates(component, panels):
            result.append(component)
            reports.append(_empty_report(number, component))
            continue
        own = [f for f in remaining if int(f["start"]) >= component.start and int(f["stop"]) <= component.stop]
        team.sample_work = int(sum(panel.sites for panel in panels)) * int(component.founders) ** 2
        changed, added, own_after, report = exchange_component(
            number, component, panels, component_evidence(scoring, panels), contexts[number], settings, own, team
        )
        if report["commitments"]:
            # the component's families, replaced in place (families are compared by identity: they hold arrays)
            held = [index for index, f in enumerate(remaining) if any(f is g for g in own)]
            position = held[0] if held else len(remaining)
            remaining = [f for f in remaining if not any(f is g for g in own)]
            remaining[position:position] = list(own_after)
        result.append(changed)
        reports.append(report)
        rows.extend(
            (component.start + block, source, start, stop, donor, alleles, released)
            for block, source, start, stop, donor, alleles, released in added
        )
    record = encode_exchange(rows)
    record["report"] = dict(components=reports, commitments=sum(r["commitments"] for r in reports))
    return tuple(result), record, tuple(remaining)


def encode_exchange(
    rows: Sequence[tuple[int, int, int, int, int, np.ndarray | None, np.ndarray | None]]
) -> dict[str, Any]:
    """Prepared panel, source, block-local site range and donor per row, in commitment order.
    Only diplotype rows (donor -1) contribute cells to the two flat allele arrays: ``alleles`` (the row as assembly
    reads it) and ``released`` (the row's released calls; science.assembly.exchange.with_exchange_row)."""
    alleles = [np.asarray(r[5], np.int8) for r in rows if r[4] == -1]
    released = [np.asarray(r[6], np.int8) for r in rows if r[4] == -1]
    if any(a.shape != b.shape for a, b in zip(alleles, released, strict=True)):
        raise ValueError("an exchange row's read and released alleles cover the same sites")
    return dict(
        schema=SCHEMA,
        block=np.asarray([r[0] for r in rows], np.int64),
        source=np.asarray([r[1] for r in rows], np.int64),
        start=np.asarray([r[2] for r in rows], np.int64),
        stop=np.asarray([r[3] for r in rows], np.int64),
        donor=np.asarray([r[4] for r in rows], np.int64),
        alleles=np.concatenate(alleles) if alleles else np.empty(0, np.int8),
        released=np.concatenate(released) if released else np.empty(0, np.int8),
    )


def exchange_rows(
    record: Mapping[str, Any] | None
) -> list[tuple[int, int, int, int, int, np.ndarray | None, np.ndarray | None]]:
    """[(prepared panel, source, start, stop, donor, alleles, released alleles)] in append order. Splices have no
    allele payload (both None)."""
    if not record:
        return []
    if int(record.get("schema", 0)) != SCHEMA:
        raise ValueError("unsupported exchange record")
    rows, cell = [], 0
    for block, source, start, stop, donor in zip(
        np.asarray(record["block"]).tolist(),
        np.asarray(record["source"]).tolist(),
        np.asarray(record["start"]).tolist(),
        np.asarray(record["stop"]).tolist(),
        np.asarray(record["donor"]).tolist(),
        strict=True,
    ):
        alleles = released = None
        if donor == -1:
            next_cell = cell + stop - start
            alleles = np.asarray(record["alleles"][cell:next_cell], np.int8)
            released = np.asarray(record["released"][cell:next_cell], np.int8)
            cell = next_cell
        rows.append((block, source, start, stop, donor, alleles, released))
    return rows


def apply_exchange(prepared: Sequence[PreparedPanel], record: Mapping[str, Any] | None) -> tuple[PreparedPanel, ...]:
    """The completion's prepared panels with the record's exchange rows appended, in commitment order (a later row
    may use an earlier exchange row as its source or donor)."""
    panels = list(prepared)
    for block, source, start, stop, donor, alleles, released in exchange_rows(record):
        if donor == -1:
            panels[block] = with_exchange_row(panels[block], source, start, stop, alleles, released)
        else:
            panels[block] = with_splice_row(panels[block], source, donor, start, stop)
    return tuple(panels)


def latent_identities(
    prepared: Sequence[PreparedPanel], record: Mapping[str, Any] | None
) -> tuple[np.ndarray | None, ...]:
    """Per prepared panel of the completion: the latent identities its exchange rows give the extended panel
    (None for a panel without exchange rows); what a refinement workspace on the product's panels needs
    (ComponentWorkspace(latent=...))."""
    counts = [panel.rows for panel in prepared]
    latent: list[np.ndarray | None] = [None] * len(counts)
    for block, source, start, stop, donor, _, _ in exchange_rows(record):
        sites = prepared[block].sites
        if donor == -1:
            latent[block] = extended_identity(latent[block], counts[block], sites, source, start, stop)
        else:
            latent[block] = spliced_identity(latent[block], counts[block], sites, source, donor, start, stop)
        counts[block] += 1
    return tuple(latent)


__all__ = [
    "SCHEMA",
    "apply_exchange",
    "empty_exchange",
    "encode_exchange",
    "exchange_component",
    "exchange_components",
    "exchange_rows",
    "has_candidates",
    "latent_identities",
]
