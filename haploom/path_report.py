"""Stream chromosome assembly reports from fresh or archived decisions.

Every component, segment, event and alternative has a zero-based ordinal
within its parent. Retained indices are zero-based, bp are one-based.
Scores are conditional comparisons in nats. A saved rival can have a
higher score but fail the sequence evidence test. Only the final decision
identifies eligible comparisons, omissions and unresolved components.
"""

import csv
import hashlib
import json
from array import array
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import chromosome, path_search, runs
from .quality_report import _cell


_ORIGINS = dict(local=chromosome.LOCAL, refit=chromosome.REFIT, replaced=chromosome.REPLACED,
                filled=chromosome.FILLED, split=chromosome.SPLIT, external=chromosome.EXTERNAL)

_COLUMNS = {
    "counts": "contig component sites bins selected_k score margin_nats alternatives inside_tie "
              "count_ambiguous unresolved omissions verified private_margin_nats private_conflicts "
              "child_omissions search_stops untested_row_cuts converged sweeps "
              + " ".join(f"{name}_cells" for name in _ORIGINS),
    "reselections": "contig component block local_row original_row sites called_alleles leader candidate_row",
    "search": "contig component event operation count score accepted details",
    "segments": "contig segment component first_index last_index first_bp last_bp sites founders "
                "called_alleles withheld_alleles",
    "breaks": "contig component retained_index position_bp",
    "identity_flags": "contig component founder first_index first_bp",
}


@contextmanager
def _table(path, mode):
    with path.open(mode, encoding="utf-8", newline="") as stream:
        yield csv.writer(stream, dialect="excel-tab")


def _plain(value):
    """Search records contain scalar diagnostics and short lists by founder."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return _cell(value) if isinstance(value, float) else value


def _archive(folder, name, result, bp):
    # Contig labels are identifiers and never become directory names.
    filename = "assembly_haplotypes_" + hashlib.sha256(name.encode()).hexdigest() + ".npz"
    data = dict(contig=name, n_components=len(result.components), n_segments=len(result.segments))
    if bp is not None:
        data["positions_bp"] = bp
    for i, record in enumerate(result.components):
        prefix = f"component_{i}_"
        for field in ("indices", "blocks", "starts", "paths", "frequency", "calls", "alt_probability", "withheld"):
            data[prefix+field] = getattr(record, field)
        if record.origin is not None:
            data[prefix+"origin"] = record.origin
        data[prefix+"reselected_blocks"] = np.array([r.block for r in record.reselections], np.int64)
        for rows in record.reselections:
            local = prefix+f"block_{rows.block}_"
            for field in ("original", "latent", "calls", "alt_probability", "calibrated_alt_probability", "row_orientation",
                          "orientation_groups", "failure_probability", "consensus_alt_probability", "witness"):
                value = getattr(rows, field)
                if value is not None:
                    data[local+field] = value
            # Row support is the consensus on the original local leader
            # axis. Do not attribute its carriers to a different dictionary.
            fit = rows.release
            source = local+"selection_"
            data[local+"leader"] = rows.leader
            data[local+"candidate_rows"] = rows.order
            for field in ("calls", "alt_probability", "row_orientation", "supporters", "carrier_mass",
                          "unseen", "agreement", "witness", "has_depth", "unknown_slots", "copies",
                          "unknown_copies", "margin", "count_margin"):
                data[source+field] = getattr(fit, field)
            search = fit.search
            for field in ("by_count", "tied", "evaluations", "stop"):
                data[source+field] = getattr(search, field)
            data[source+"omitted"] = json.dumps(search.omitted)
            for field in ("objective", "converged", "origin"):
                data[source+field] = np.asarray([getattr(c, field) for c in search.candidates])
            for j, candidate in enumerate(search.candidates):
                prefix_j = source+f"candidate_{j}_"
                data[prefix_j+"panel"] = candidate.panel
                data[prefix_j+"frequency"] = candidate.frequency
            for j, (bit, sign, groups) in enumerate(fit.tied_evidence):
                label = source+f"candidate_{j}_"
                data[label+"alt_probability"] = expit(bit)
                data[label+"row_orientation"] = expit(sign)
                data[label+"orientation_groups"] = groups
        data[prefix+"breaks"] = np.asarray(record.breaks, np.int64)
        data[prefix+"identity_flags"] = np.asarray(record.identity_flags, np.int64).reshape(-1, 2)
    for i, segment in enumerate(result.segments):
        prefix = f"segment_{i}_"
        data[prefix+"component"] = segment.component
        data[prefix+"indices"] = segment.indices
        data[prefix+"calls"] = segment.calls
    with (folder/filename).open("xb") as stream:
        np.savez_compressed(stream, **data)
    return filename


def _events(name, i, component, search):
    """Preserve the complete ordered record, including rejected decisions."""
    private_margin = conflicts = None
    fields = ("operation", "count", "score", "accepted")
    for ordinal, row in enumerate(component.history):
        values = [_cell(row.get(key)) for key in fields]
        details = {k: _plain(v) for k, v in row.items() if k not in fields}
        search.writerow((name, i, ordinal, *values, json.dumps(details, allow_nan=False)))
        if row["operation"] == "private support":
            private_margin = _cell(row["private_margin"])
            conflicts = len(row["opposed_rows"])
    return private_margin, conflicts


def _totals():
    return dict(components=0, segments=0, sites=0, called_alleles=0, withheld_alleles=0,
                breaks=0, identity_flags=0, alternatives=0, reselected_blocks=0,
                count_ambiguous=0, verified_components=0, child_omissions=0, search_stops=0,
                untested_row_cuts=0,
                ties=dict(decisions=0, inside_tie=0, unresolved=0, omissions=0))


def _pooled(summaries, margins):
    """Add counts and pool actual component margins, including signed ones."""
    total = _totals()
    for row in summaries:
        for key in total["ties"]:
            total["ties"][key] += row["ties"][key]
        for key in total:
            if key != "ties":
                total[key] += row[key]
    total["ties"]["margin_nats"] = runs._margin_stats(margins)
    return total


def selected_summary(folder, names):
    """Read a claimed report in publication order, restricted to this analysis."""
    doc = runs._read(folder/"assembly_summary.json")
    wanted = set(names)
    selected = [row for row in doc["contigs"] if row["contig"] in wanted]
    if not selected:
        return None
    if len(selected) != len(doc["contigs"]):
        # A strict subset needs its own median, unavailable from the
        # per-chromosome medians. Read the signed scores written by _contig.
        margins = array("d")
        with (folder/"assembly_counts.tsv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, dialect="excel-tab"):
                if row["contig"] in wanted and (value := runs._parse_finite(row["margin_nats"])) is not None:
                    margins.append(value)
        doc.update(contigs=selected, totals=_pooled(selected, margins))
    return doc


def _contig(name, result, bp, tables, counts, search, alternatives, prior_alternatives):
    def position(index):
        return None if bp is None else bp[index]

    summary = _totals()
    ties = summary["ties"]
    margins = array("d")
    for i, component in enumerate(result.components):
        private_margin, conflicts = _events(name, i, component, search)
        decision = component.history[-1]
        if decision["operation"] != "decision":
            raise ValueError("assembly report needs the final component decision")
        score = _cell(decision["score"])
        margin = _cell(decision["margin"])
        tied = margin is not None and abs(margin) <= path_search._SCORE_TOLERANCE
        if margin is not None:
            margins.append(margin)
        ambiguous = int(decision["count_ambiguous"])
        unresolved, omitted = int(decision["unresolved"]), int(decision["omissions"])
        child = decision["child_omissions"]
        stops = sum(decision["stops_by_reason"].values())
        pending = decision["untested_row_cuts"]
        origins = [None if component.origin is None else np.count_nonzero(component.origin & bit)
                   for bit in _ORIGINS.values()]
        counts.writerow((name, i, len(component.indices), len(component.blocks), len(component.frequency),
                         score, margin, len(component.alternatives), int(tied), ambiguous,
                         unresolved, omitted, int(component.verified), private_margin, conflicts,
                         child, stops, pending, int(decision["converged"]), decision["sweeps"], *origins))
        for j, other in enumerate(component.alternatives):
            if prior_alternatives or summary["alternatives"]:
                alternatives.write(",\n")
            json.dump(dict(contig=name, component=i, alternative=j, score=_plain(other.score),
                           frequency=other.frequency.tolist(), paths=other.paths.tolist()),
                      alternatives, allow_nan=False, separators=(",", ":"))
            summary["alternatives"] += 1
        summary["components"] += 1
        summary["reselected_blocks"] += len(component.reselections)
        summary["verified_components"] += int(component.verified)
        summary["count_ambiguous"] += ambiguous
        summary["child_omissions"] += child
        summary["search_stops"] += stops
        summary["untested_row_cuts"] += pending
        summary["breaks"] += len(component.breaks)
        summary["identity_flags"] += len(component.identity_flags)
        ties["decisions"] += 1
        ties["inside_tie"] += int(tied)
        ties["unresolved"] += unresolved
        ties["omissions"] += omitted

    # Keep three common streams open. One further descriptor suffices
    # for the current set of segment rows, flags, cuts or archive.
    with _table(tables["segments"], "a") as writer:
        for i, segment in enumerate(result.segments):
            sites = segment.indices
            called = int(np.count_nonzero(segment.calls >= 0))
            withheld = segment.calls.size - called
            writer.writerow((name, i, segment.component, sites[0], sites[-1], position(sites[0]),
                             position(sites[-1]), len(sites), len(segment.calls), called, withheld))
            summary["segments"] += 1
            summary["sites"] += len(sites)
            summary["called_alleles"] += called
            summary["withheld_alleles"] += withheld
    if summary["breaks"]:
        with _table(tables["breaks"], "a") as writer:
            writer.writerows((name, i, t, position(t)) for i, c in enumerate(result.components)
                             for t in c.breaks)
    if summary["identity_flags"]:
        with _table(tables["identity_flags"], "a") as writer:
            writer.writerows((name, i, row, t, position(t)) for i, c in enumerate(result.components)
                             for row, t in c.identity_flags)
    if summary["reselected_blocks"]:
        with _table(tables["reselections"], "a") as writer:
            for i, component in enumerate(result.components):
                for rows in component.reselections:
                    called = np.count_nonzero(rows.calls >= 0, axis=1)
                    writer.writerows((name, i, rows.block, j, old, rows.calls.shape[1], called[j],
                                      rows.leader, chosen)
                                     for j, (old, chosen) in enumerate(zip(rows.original, rows.order, strict=True)))
    ties["margin_nats"] = runs._margin_stats(margins)
    return summary, margins


def write_tables(folder, items, *, include_haplotypes=True, positions_bp=None):
    """Write one fresh report in a caller-owned empty directory.

    Consume (contig, Assembly) once in publication order. If supplied,
    positions_bp(contig) returns the physical axis of all retained markers.
    Without it the bp fields are blank. Keep only scalar contig summaries
    and one finite margin per eligible component across iterations.
    The caller owns admission, atomic publication and the output receipt.
    """
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    tables = {name: folder/f"assembly_{name}.tsv" for name in _COLUMNS}
    for key, columns in _COLUMNS.items():
        with _table(tables[key], "x") as writer:
            writer.writerow(columns.split())
    rivals = folder/"assembly_alternatives.json"
    report = folder/"assembly_summary.json"
    files = [path.name for path in (*tables.values(), rivals, report)]
    summaries, pooled = [], array("d")
    prior_alternatives = 0
    with (_table(tables["counts"], "a") as counts, _table(tables["search"], "a") as search,
          rivals.open("x", encoding="utf-8") as alternatives):
        alternatives.write("[")
        for name, result in items:
            bp = None if positions_bp is None else positions_bp(name)
            row, margins = _contig(name, result, bp, tables, counts, search, alternatives, prior_alternatives)
            prior_alternatives += row["alternatives"]
            archive = _archive(folder, name, result, bp) if include_haplotypes else None
            if archive:
                files.append(archive)
            summaries.append(dict(contig=name, archive=archive, **row))
            pooled.extend(margins)
            del result, bp
        alternatives.write("]\n")
    total = _pooled(summaries, pooled)
    conventions = dict(
        coordinates="Zero-based retained indices. First and last are inclusive. Positions in bp are one-based.",
        calls="A call of −1 is withheld. Component slots do not imply correspondence across segments.",
        rows="All paths index the final selected rows. Unlisted blocks use the original discovery selection. "
             "For changed blocks original_row is the unique matching complete sequence, or −1 if unavailable. "
             "Latent bits are hypotheses and cannot support release on their own. "
             "Leader and candidate_row refer to the scored local candidate. The selection_ arrays "
             "describe local evidence before chromosome ordering. Support is on candidate zero.",
        origin_bits=_ORIGINS,
        origins="Zero marks a withheld call. Flags and their counts may overlap. Local means a retained "
                "local call and external marks a supplied local witness. Refit uses target observations "
                "with flank assignments, including replacements, fills and splits when indicated.",
        boundary_updates="Each assembly level gives new or changed boundary rows keyed by cut. "
                         "Apply updates before reading that level, then remove cuts strictly inside "
                         "each completed batch (first < cut < stop). Start empty for each component.",
        scores="Conditional scores in nats. A stronger alternative can be ineligible on sequence evidence. "
               "An origin names the transmitted set and the nominated deletion. Omission refunds "
               "include the count, ordering, path and sharing change relative to the incoming fit. "
               "Sharing log ratios give the sharing term alone. Subtract derived contrasts from "
               "refunds to rank omissions. Biological scores show direct fits only. "
               "If the nomination competes with an incoming assignment, assignment_scores compares "
               "both owner sets on the same nominated transmission. Its gap applies within the set. "
               "The final margin covers distinct alternatives tested on the selected scale. Earlier "
               "nominations remain in the archive with their own scores, outside that margin.",
        support="Private margin tests the weakest displayed row against a mosaic of other rows. "
                "A conflict alone cannot identify a smaller founder count. The omission range and "
                "weight SD apply only to total gains with the fitted panels and correction held fixed.",
        ties="One decision per component. Numeric ties include both boundaries of the eligible signed margin band.",
        tolerance_nats=path_search._SCORE_TOLERANCE,
        omissions="Terminal search only. Each skipped nomination and each stop counts once per attempt. "
                  "A stop may leave several nominations untested. Child omissions cover nonterminal joins "
                  "separately. Counts do not measure probability or certify exhaustive search.",
        verified="The selected frequency fit converged and no terminal omissions were recorded. "
                 "Unresolved also includes count conflict, identity flags or a wholly unissued row. "
                 "Untested row cuts count distinct pending founder and boundary pairs on the selected panel.",
        unavailable="JSON null or an empty numeric table cell denotes an unavailable or unbounded quantity.")
    with report.open("x", encoding="utf-8") as stream:
        json.dump(dict(format=1, contigs=summaries, totals=total, conventions=conventions),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    return files
