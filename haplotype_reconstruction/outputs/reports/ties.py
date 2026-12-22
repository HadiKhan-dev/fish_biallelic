"""OUTPUT/ties/: the decisions a run took inside a tie, and the ambiguity its stages recorded.

Where the data do not separate alternatives (equal values, or values closer than the decision kind's tie quantum),
stages decide by fixed deterministic conventions listed per stage in docs/methods/ties.md. The stages count
those decisions in the ``tie_events`` fields of their records
(``core.ties.TieCounts``: per decision kind, decisions made, ``inside_tie`` decisions taken by the convention,
``wide`` and ``boundary`` guard events). Kinds named ``...band`` count threshold comparisons instead: a value inside
the band around a threshold is given the threshold's fixed side. This report sums the counts when the run completes,
decoding only the summary entries of the records; it never feeds back into inference.

  ties/decisions.csv   one row per contig (``run`` for run-level records), record group and decision kind
  ties/summary.json    per stage the tie-class decisions and band comparisons, the counts per kind, and the
                       recorded ambiguity flags: discovery blocks whose selection was taken inside a tie
                       (``ambiguous``, ``tied_alternatives``) and the margin of each block's founder-count choice
                       (``score_margin``); final founder-count calls marked ambiguous, and refinement count
                       decisions whose tied refits disagree
"""

from __future__ import annotations

import csv
import math
import re
import statistics
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from ...core.ties import TieCounts
from .tables import reuse_names, write_json, write_rows

FIELDS = ("decisions", "inside_tie", "wide", "boundary")
STAGE_ORDER = ("evidence", "discovery", "local_selection", "assembly", "painting", "pedigree")
# Record groups that hold tie_events: (key pattern, stage). assembly/final repeats the
# join summaries of assembly/l*/join and is read only for the final count calls; refinement fit checkpoints and the
# digest-keyed joins/ records are not read (no events, or the same joins again).
GROUPS = (
    (re.compile(r"evidence"), "evidence"),
    (re.compile(r"discovery/blocks(?:/\d+)?"), "discovery"),
    (re.compile(r"local_selection/[^/]+/blocks(?:/\d+)?"), "local_selection"),
    (re.compile(r"local_selection/[^/]+/proposals"), "local_selection"),
    (re.compile(r"local_selection/[^/]+/assembly/completion"), "local_selection"),
    (re.compile(r"local_selection/[^/]+/assembly/l\d+/join"), "local_selection"),
    (re.compile(r"assembly/completion"), "assembly"),
    (re.compile(r"assembly/l\d+/join"), "assembly"),
    (re.compile(r"assembly/l\d+/refine(?:/\d+)?"), "assembly"),
    (re.compile(r"painting"), "painting"),
)
FINAL_ASSEMBLY = "assembly/final"
PEDIGREE = "pedigree"


def is_band(kind: str) -> bool:
    """A threshold-band kind (a value inside the band is given the threshold's fixed side), not a tie class."""
    return kind.endswith("band")


def add_events(value: TieCounts, sink: dict) -> None:
    """Add one immutable counter set, never recursively traverse arbitrary records."""
    for count in value.entries:
        entry = sink.setdefault(count.kind, dict.fromkeys(FIELDS, 0))
        for name in FIELDS:
            entry[name] += int(getattr(count, name))


def _group_of(key: str):
    for pattern, stage in GROUPS:
        if pattern.fullmatch(key):
            return re.sub(r"/\d+$", "", key), stage
    return None


class _Ambiguity:
    """The recorded ambiguity flags (summed over the contigs merged into it)."""

    def __init__(self):
        self.blocks = self.ambiguous_blocks = self.tied_alternatives = 0
        self.margins: list[float] = []
        self.search_incomplete_blocks = self.unresolved_blocks = 0
        self.search_omissions: Counter[tuple[str, str, str, str]] = Counter()
        self.backstops = Counter()
        self.count_calls = self.ambiguous_calls = 0
        self.tied_refits = self.disagreeing_refits = 0

    def discovery(self, payload) -> None:
        for block in payload:
            if block is None:  # uninformative block: no search
                continue
            search = block
            self.blocks += 1
            self.backstops.update(_backstops(search))
            self.search_incomplete_blocks += int(bool(search.search_incomplete))
            self.unresolved_blocks += int(bool(search.unresolved))
            for item in search.omissions:
                self.search_omissions[(str(item.cause), str(item.scope), str(item.count_kind), str(item.kind))] += int(
                    item.count
                )
            self.ambiguous_blocks += int(bool(search.ambiguous))
            self.tied_alternatives += int(search.tied_alternatives)
            margin = float(search.score_margin)
            if math.isfinite(margin):
                self.margins.append(margin)

    def refinement(self, payload) -> None:
        for agree in payload:
            if agree is not None:
                self.tied_refits += 1
                self.disagreeing_refits += int(not agree)

    def final_calls(self, payload) -> None:
        for call in payload:
            if call is None:
                continue
            self.count_calls += 1
            self.ambiguous_calls += int(bool(call.ambiguous))

    def merge(self, other: _Ambiguity) -> None:
        for name, value in vars(other).items():
            current = getattr(self, name)
            if isinstance(current, list):
                current.extend(value)
            elif isinstance(current, Counter):
                current.update(value)
            else:
                setattr(self, name, current + value)

    def record(self) -> dict:
        margins = sorted(self.margins)
        omissions = self.search_omissions
        return dict(
            discovery=dict(
                blocks=self.blocks,
                ambiguous=self.ambiguous_blocks,
                tied_alternatives=self.tied_alternatives,
                search_incomplete=self.search_incomplete_blocks,
                unresolved=self.unresolved_blocks,
                backstops={name: self.backstops[name] for name in BACKSTOP_COLUMNS},
                search_incomplete_fraction=self.search_incomplete_blocks / self.blocks if self.blocks else 0.0,
                omissions=[
                    dict(cause=key[0], scope=key[1], count_kind=key[2], kind=key[3], count=count)
                    for key, count in sorted(omissions.items())
                ],
                score_margin=dict(
                    blocks_with_other_k=len(margins),
                    below_one=sum(1 for m in margins if m < 1.0),
                    minimum=margins[0] if margins else None,
                    median=float(statistics.median(margins)) if margins else None,
                ),
            ),
            assembly=dict(
                count_calls=self.count_calls,
                ambiguous=self.ambiguous_calls,
                tied_refit_decisions=self.tied_refits,
                tied_refits_disagree=self.disagreeing_refits,
            ),
        )


def _rows(contig, group, stage, events) -> list[dict]:
    return [
        dict(contig=contig, stage=stage, records=group, kind=kind, **{name: int(events[kind][name]) for name in FIELDS})
        for kind in sorted(events)
    ]


def _single_identity(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and value:
        values = set(value.values())
        if len(values) == 1:
            return next(iter(values))
    return None


def _read_decisions_rows(path: Path) -> list[dict]:
    """Read intact ``ties/decisions.csv`` rows back with integer counter fields for summary aggregation."""
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "contig": row["contig"],
                    "stage": row["stage"],
                    "records": row["records"],
                    "kind": row["kind"],
                    **{name: int(row[name]) for name in FIELDS},
                }
            )
    return rows


def _contig(
    results,
    contig: str,
    *,
    need_counters: bool = True,
    need_ambiguity: bool = True,
    painting_identity: str | None = None,
):
    """Read only the original record groups, retaining their counter attribution."""
    if not need_counters and not need_ambiguity:
        return [], _Ambiguity()
    groups: dict = {}
    ambiguity = _Ambiguity()
    if need_counters and need_ambiguity and painting_identity is None:
        sources = results.tie_sources(contig)
    elif hasattr(results, "_tie_sources_subset"):
        sources = results._tie_sources_subset(
            contig,
            need_counters=need_counters,
            need_ambiguity=need_ambiguity,
            painting_identity=painting_identity,
        )
    else:
        sources = results.tie_sources(contig)
    for source in sources:
        key = source.record_group
        found = _group_of(key)
        if found is None:
            if need_ambiguity and key == FINAL_ASSEMBLY:
                ambiguity.final_calls(source.count_calls)
            continue
        group, stage = found
        if need_counters:
            sink = groups.setdefault((stage, group), {})
            for counters in source.counters:
                add_events(counters, sink)
        if need_ambiguity:
            if stage == "discovery":
                ambiguity.discovery(source.discovery)
            elif group.startswith("assembly/") and group.endswith("/refine"):
                ambiguity.refinement(source.refinement_agreement)
    rows = []
    if need_counters:
        for (stage, group), events in sorted(
            groups.items(), key=lambda item: (STAGE_ORDER.index(item[0][0]), item[0][1])
        ):
            rows += _rows(contig, group, stage, events)
    return rows, ambiguity


def collect(results, contigs: Sequence[str], pedigree_events: TieCounts | None = None, collected=None):
    """Aggregate original source groups in contig order, followed by the pedigree. ``collected``: the contigs'
    (rows, ambiguity) already read (contig_ties, in ``contigs`` order), as the report's expansion supplies them."""
    rows, ambiguity = [], _Ambiguity()
    if collected is None:
        collected = [_contig(results, contig) for contig in contigs]
    if len(collected) != len(contigs):
        raise ValueError("ties: one collected result per contig is required")
    for contig_rows, contig_ambiguity in collected:
        rows.extend(contig_rows)
        ambiguity.merge(contig_ambiguity)
    if pedigree_events is None:
        pedigree_events = results.pedigree_ties()
    if pedigree_events is not None:
        sink: dict = {}
        add_events(pedigree_events, sink)
        rows += _rows("run", PEDIGREE, "pedigree", sink)
    return rows, ambiguity.record()


def totals(rows) -> dict:
    """The counts summed over contigs and record groups: {stage: {kind: {field: count}}}, stages in pipeline order."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for row in rows:
        entry = out.setdefault(row["stage"], {}).setdefault(row["kind"], dict.fromkeys(FIELDS, 0))
        for name in FIELDS:
            entry[name] += row[name]
    return {stage: dict(sorted(out[stage].items())) for stage in STAGE_ORDER if stage in out}


def stage_totals(kinds: dict) -> dict:
    """Per stage: tie-class decisions (decisions, inside_tie, wide, boundary) and band comparisons (comparisons,
    inside_band)."""
    out = {}
    for stage, entries in kinds.items():
        classes = {name: sum(entry[name] for kind, entry in entries.items() if not is_band(kind)) for name in FIELDS}
        bands = [entry for kind, entry in entries.items() if is_band(kind)]
        out[stage] = dict(
            tie_classes=classes,
            bands=dict(
                comparisons=sum(entry["decisions"] for entry in bands),
                inside_band=sum(entry["inside_tie"] for entry in bands),
            ),
        )
    return out


def contig_ties(results, contig: str, *, reuse: Collection[str] = frozenset(), painting_identity: Any = None):
    """One contig's (rows, ambiguity): its record groups read on their own (the report's per-contig task)."""
    reused = reuse_names(reuse, "ties")
    need_counters = "decisions.csv" not in reused
    need_ambiguity = "summary.json" not in reused
    return _contig(
        results,
        contig,
        need_counters=need_counters,
        need_ambiguity=need_ambiguity,
        painting_identity=_single_identity(painting_identity),
    )


def _pedigree_tie_events(results, pedigree_events: TieCounts | None, pedigree_identity: Any) -> TieCounts | None:
    if pedigree_events is not None:
        return pedigree_events
    ident = _single_identity(pedigree_identity)
    if ident is not None and hasattr(results, "_pedigree_ties_by_identity"):
        return results._pedigree_ties_by_identity(ident)
    return results.pedigree_ties()


def write_ties(
    output,
    results,
    contigs: Sequence[str],
    pedigree_events: TieCounts | None = None,
    *,
    reverse_conventions: bool = False,
    collected=None,
    reuse: Collection[str] = frozenset(),
    pedigree_identity: Any = None,
) -> list[Path]:
    """Publish completed-run counters with the resolved explicit convention setting."""
    directory = Path(output) / "ties"
    decisions_path = directory / "decisions.csv"
    summary_path = directory / "summary.json"
    reused = reuse_names(reuse, "ties")
    reuse_decisions = "decisions.csv" in reused and decisions_path.is_file()
    reuse_summary = "summary.json" in reused and summary_path.is_file()
    if reuse_decisions and reuse_summary:
        return [decisions_path, summary_path]

    if reuse_decisions:
        ambiguity_acc = _Ambiguity()
        parts = (
            [_contig(results, contig, need_counters=False, need_ambiguity=True) for contig in contigs]
            if collected is None
            else collected
        )
        if len(parts) != len(contigs):
            raise ValueError("ties: one collected result per contig is required")
        for _, contig_ambiguity in parts:
            ambiguity_acc.merge(contig_ambiguity)
        rows = _read_decisions_rows(decisions_path)
        kinds = totals(rows)
        write_json(
            summary_path,
            dict(
                conventions="docs/methods/ties.md",
                reverse_conventions=reverse_conventions,
                contigs=list(contigs),
                stages=stage_totals(kinds),
                kinds=kinds,
                ambiguity=ambiguity_acc.record(),
            ),
        )
        return [decisions_path, summary_path]

    ped_events = _pedigree_tie_events(results, pedigree_events, pedigree_identity)
    if reuse_summary:
        parts = (
            [_contig(results, contig, need_counters=True, need_ambiguity=False) for contig in contigs]
            if collected is None
            else collected
        )
        if len(parts) != len(contigs):
            raise ValueError("ties: one collected result per contig is required")
        rows = []
        for contig_rows, _ in parts:
            rows.extend(contig_rows)
        if ped_events is not None:
            sink: dict = {}
            add_events(ped_events, sink)
            rows += _rows("run", PEDIGREE, "pedigree", sink)
        write_rows(decisions_path, rows, columns=DECISION_COLUMNS)
        return [decisions_path, summary_path]

    rows, ambiguity = collect(results, contigs, ped_events, collected)
    kinds = totals(rows)
    written = [write_rows(decisions_path, rows, columns=DECISION_COLUMNS)]
    written.append(
        write_json(
            summary_path,
            dict(
                conventions="docs/methods/ties.md",
                reverse_conventions=reverse_conventions,
                contigs=list(contigs),
                stages=stage_totals(kinds),
                kinds=kinds,
                ambiguity=ambiguity,
            ),
        )
    )
    return written


# Fixed display order of the published discovery backstop counts.
BACKSTOP_COLUMNS = (
    "expansion_backstop",
    "exact_score_backstop",
    "expansion_ranked_truncation",
    "expansion_tie_class_at_budget",
    "exact_score_ranked_truncation",
    "exact_score_tie_class_at_budget",
)


def _backstops(search) -> dict[str, int]:
    """One block's backstop indicators (BACKSTOP_COLUMNS) from its search's omission causes and stop reason, as B
    discovery/search.py:107-122 derived them; ordinary truncation is told apart from omitted ties."""
    causes = {item.cause for item in search.omissions}
    expansion_ranked = "expansion_ranked_truncation" in causes
    expansion_tied = "expansion_tie_class_at_budget" in causes
    score_ranked = "exact_score_ranked_truncation" in causes
    score_tied = "exact_score_tie_class_at_budget" in causes
    return dict(
        expansion_backstop=int(search.stop_reason == "expansion_backstop" or expansion_ranked or expansion_tied),
        exact_score_backstop=int(score_ranked or score_tied),
        expansion_ranked_truncation=int(expansion_ranked),
        expansion_tie_class_at_budget=int(expansion_tied),
        exact_score_ranked_truncation=int(score_ranked),
        exact_score_tie_class_at_budget=int(score_tied),
    )


class TieSource(Protocol):
    """One typed results source with its published record-group label."""

    record_group: str
    counters: tuple[TieCounts, ...]
    discovery: tuple[object, ...]
    refinement_agreement: tuple[bool | None, ...]
    count_calls: tuple[object, ...]


# Published report column schemas.
# Row-dict tables use a headerless empty constructor; these constants do not
# impose columns on those tables. Scientific values remain upstream contract fields.
DECISION_COLUMNS = ("contig", "stage", "records", "kind", "decisions", "inside_tie", "wide", "boundary")
"""Columns in published order.

    contig: contig identifier (text).
    stage: scientific stage attribution (text).
    records: whitelisted record group, with repeated refinement indices grouped (text).
    kind: recorded tie or threshold-band kind (text).
    decisions: number of decisions recorded (1).
    inside_tie: number of recorded decisions inside the tie class or threshold band (1).
    wide: number of wide guard events (1).
    boundary: number of boundary guard events (1).
"""
