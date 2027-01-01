"""Score local and assembled founder dictionaries on the original simulation marker grid.

The fitting code never imports this module. Read truth only on an explicit
evaluation request, after binding the fitted public experiment to its BCF.
"""

import csv
import json
import shutil
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from . import family_stage, local_stage, local_store, path_store, records, runs
from .kernels import prepare
from .local import LargerPanel
from .local_blocks import MAX_SITES
from .local_score import COUNTS, MATCH_FIELDS, SWITCH_COST, score_block, stratum_totals
from .observations import read_inference
from .quality_store import read_assessment
from ._arrays import largest_first
from .resources import NodeBudget, _ordered, _Replies, _workers, _workload
from .simulator import VerifiedSimulation, _checked_truth, manifest_bytes
from .truth import founder_alleles, founder_copies

_LOCAL_STAGES = ("initial", "selected")
_ASSEMBLY_STAGES = ("assembly", "assembly_released")
_STAGES = (*_LOCAL_STAGES, *_ASSEMBLY_STAGES)
_WINDOW_MARKERS = 100
_WINDOW_MIN_CALLS = 16
_WINDOW_ERROR_FRACTION = 0.05
_WINDOW_MIN_ERRORS = 1
_WINDOW_LABEL_MARGIN = 2
_WINDOW_MAX_GAP = 3
_WINDOW_MIN_DISTANCE = 3
_WINDOW_STRATA = ("absent", "single", "multi")
_WINDOW_COUNTS = (
    "window_count", "window_distinct_sources", "window_distinct_sequences",
    "window_labelled_cells", "window_transitions", "window_continuity_errors",
    "window_direct_correct", "window_direct_wrong", "window_gap_correct", "window_gap_wrong",
    "window_absent_correct", "window_absent_wrong",
    "window_single_correct", "window_single_wrong",
    "window_multi_correct", "window_multi_wrong",
    "window_flagged_correct", "window_flagged_wrong",
    "window_eligible_pairs", "window_eligible_pairs_single", "window_eligible_pairs_multi",
    "window_covered_pairs", "window_covered_pairs_single", "window_covered_pairs_multi",
    "window_unflagged_covered_pairs", "window_unflagged_covered_pairs_single",
    "window_unflagged_covered_pairs_multi",
    *(f"window_{distance}_{result}_{stratum}" for distance in ("direct", "gap")
      for result in ("correct", "wrong") for stratum in _WINDOW_STRATA),
    "window_set_labelled_cells",
    "window_set_direct_correct", "window_set_direct_wrong",
    "window_set_gap_correct", "window_set_gap_wrong",
    "window_set_eligible_pairs", "window_set_covered_pairs",
)
_FIELDS = frozenset("""
    positions_bp observed_rows founder_count founder_offsets founder_start_bp founder_copy
    source_offsets source_start_bp source_copy source_haplotypes variant_kind variant_start_bp
    variant_end_bp founder_carries
""".split())


def _median_from_hist(hist):
    if not hist:
        return None
    sizes = sorted(hist)
    cumulative = np.cumsum([hist[size] for size in sizes])
    last = cumulative[-1] - 1
    low, high = np.searchsorted(cumulative, [last//2, (last+1)//2], side="right")
    return (sizes[low] + sizes[high]) / 2


def _ratios(counts):
    for name, numerator, denominator in (
        ("called_errors_per_million", "called_allele_errors", "called_alleles"),
        ("one_to_one_errors_per_million", "one_to_one_called_allele_errors", "matched_called_alleles"),
    ):
        n = counts[denominator]
        counts[name] = 1.e6*counts[numerator]/n if n else None
    if "window_transitions" in counts:
        n_w = counts["window_count"]
        counts["window_mean_distinct_sources"] = counts["window_distinct_sources"] / n_w if n_w else None
        counts["window_mean_distinct_sequences"] = counts["window_distinct_sequences"] / n_w if n_w else None
        n_tr = counts["window_transitions"]
        counts["window_continuity_error_rate"] = counts["window_continuity_errors"] / n_tr if n_tr else None
        n_el = counts["window_eligible_pairs"]
        counts["window_continuity_coverage"] = counts["window_covered_pairs"] / n_el if n_el else None
        counts["window_unflagged_continuity_coverage"] = (
            counts["window_unflagged_covered_pairs"] / n_el if n_el else None
        )
        n_sel = counts["window_set_eligible_pairs"]
        counts["window_set_coverage"] = counts["window_set_covered_pairs"] / n_sel if n_sel else None
        counts["window_set_median_size"] = _median_from_hist(counts["_window_set_hist"])
        for key in ("distinct_sources", "distinct_sequences"):
            counts[f"window_median_{key}"] = _median_from_hist(counts[f"_window_{key}_hist"])


def _table(stack, path, columns):
    stream = stack.enter_context(path.open("x", newline="", encoding="utf-8"))
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    return writer.writerow


def _columns(fit, bp):
    # A record can have retained observations without a discovery marker.
    grid = np.searchsorted(bp, fit.positions_bp)
    if np.any(grid == len(bp)) or not np.array_equal(bp[grid], fit.positions_bp):
        raise ValueError("fitted positions differ from the simulation grid")
    return grid[fit.kept]


def _source_diversity(data):
    """Count different stock sources carried by any founder in each truth window.

    A founder can use more than one source inside a window. Multiple paths
    can also carry the same source. Map each source segment to the windows
    where it owns at least one marker, then count each (source, window) once.
    Sampled offspring and the inference masks never enter this calculation.
    """
    bp = data["positions_bp"]
    if not len(bp):
        return np.empty(0, np.int64)
    ends = data["source_offsets"][1:2*int(data["founder_count"])+1]
    starts = np.searchsorted(bp, data["source_start_bp"][:ends[-1]])
    stops = np.r_[starts[1:], len(bp)]
    stops[ends-1] = len(bp)
    used = starts < stops
    source = data["source_copy"][:ends[-1]][used].astype(np.int64)
    first = starts[used] // _WINDOW_MARKERS
    width = (stops[used] - 1) // _WINDOW_MARKERS + 1 - first
    windows = (len(bp) + _WINDOW_MARKERS - 1) // _WINDOW_MARKERS
    # Subtract the running output offset so each expansion starts at first.
    origin = source*windows + first - (width.cumsum() - width)
    pairs = np.repeat(origin, width) + np.arange(width.sum())
    return np.bincount(np.unique(pairs) % windows, minlength=windows)


def _eligible_gaps(eligible):
    """At each eligible endpoint, distance to the last eligible window or zero."""
    number = np.arange(1, eligible.shape[1]+1)
    last = np.maximum.accumulate(np.where(eligible, number, 0), axis=1)
    previous = np.zeros_like(last)
    previous[:, 1:] = last[:, :-1]
    gap = number - previous
    return np.where(eligible & (previous > 0) & (gap <= _WINDOW_MAX_GAP), gap, 0).astype(np.int8)


def _window_truth_table(truth, copies, *, map_work=map):
    """Grid fixed before evaluating a panel. Keep the final partial window."""
    founders, length = truth.shape
    starts = np.arange(0, length, _WINDOW_MARKERS)
    centres = (starts + np.minimum(starts+_WINDOW_MARKERS, length)) // 2
    classes = np.empty((founders, len(starts)), dtype=np.int8)
    distinct = np.empty(len(starts), np.int64)
    identifiable = np.empty_like(classes, dtype=bool)

    def window(i):
        part = slice(starts[i], starts[i] + _WINDOW_MARKERS)
        # Minus/plus one dot products give agreements minus differences.
        # int16 suffices for twice the width of every 100-marker window.
        bits = 2*truth[:, part].astype(np.int16) - 1
        mismatches = (bits.shape[1] - bits @ bits.T) // 2
        distinct[i] = founders - np.triu(mismatches == 0, 1).any(axis=0).sum()
        np.fill_diagonal(mismatches, _WINDOW_MARKERS+1)
        identifiable[:, i] = mismatches.min(axis=1) >= _WINDOW_MIN_DISTANCE
        classes[:, i] = np.minimum(np.floor(np.median(copies[:, part], axis=1)), 2)

    for _ in map_work(window, range(len(starts))):
        pass
    gaps = _eligible_gaps(identifiable & (classes > 0))
    set_gaps = _eligible_gaps(classes > 0)
    f, end = np.nonzero(gaps)
    both = np.minimum(classes[f, end], classes[f, end - gaps[f, end]])
    strata = np.zeros_like(classes)
    strata[f, end] = both
    return dict(windows=len(starts), centres=centres, window_class=classes,
                pair_gap=gaps, pair_class=strata, set_pair_gap=set_gaps,
                sequences=distinct, eligible_total=len(end),
                eligible_single=int(np.count_nonzero(both == 1)),
                eligible_multi=int(np.count_nonzero(both == 2)),
                set_eligible_total=int(np.count_nonzero(set_gaps)))


def _labels(row, at, truth):
    """One row may agree with several founders. Other rows never break that tie."""
    called = row >= 0
    index = at[called]
    if len(index) < _WINDOW_MIN_CALLS:
        return index[:0], np.empty((len(truth), 0), bool)
    window = index // _WINDOW_MARKERS
    starts = np.r_[0, np.flatnonzero(np.diff(window)) + 1]
    size = np.diff(np.r_[starts, len(index)])
    errors = np.add.reduceat(truth[:, index] != row[called], starts, axis=1, dtype=np.int32)
    best = errors.min(axis=0)
    use = ((size >= _WINDOW_MIN_CALLS) &
           (best <= np.maximum(_WINDOW_MIN_ERRORS, _WINDOW_ERROR_FRACTION * size)))
    return window[starts[use]], errors[:, use] < best[use] + _WINDOW_LABEL_MARGIN


def _coverage(windows, labels, gaps, marks=None, *, endpoints=None):
    """A single row must support the founder through every intervening label.

    Each possible pair ends at a truth window with a single known predecessor.
    The endpoints may have to be unique. Intervening sets must
    still include this founder, even if other founders also match.
    Only the last three labelled windows can reach it. A component split
    starts a fresh row, so two fragments can never cover a missing join.
    """
    covered, clean = set(), set()
    for step in range(1, min(_WINDOW_MAX_GAP+1, len(windows))):
        ends = windows[step:]
        same = gaps[:, ends] == ends - windows[:-step]
        if endpoints is not None:
            same &= endpoints[step:] & endpoints[:-step]
        for i in range(step+1):
            same &= labels[:, i:i+len(ends)]
        source, j = np.nonzero(same)
        covered.update(zip(source, ends[j], strict=True))
        if marks is not None:
            ok = marks[j] == marks[j+step]
            clean.update(zip(source[ok], ends[j[ok]], strict=True))
    return covered, clean


def _score_unit_windows(calls, at, truth, wtruth, *, flags=None, map_work=map):
    """Classify continuity independently of the fixed whole-component match.

    Mark each row junction at its first right-hand marker on the original
    grid. Differencing cumulative flag counts implements (centre1, centre2].
    An error is still an error when flagged. The flag only changes the
    coverage a consumer can use if it declines flagged connections.
    """
    flags = flags or {}

    def score(r):
        windows, labels = _labels(calls[r], at, truth)
        sizes = labels.sum(axis=0)
        count = Counter(window_set_labelled_cells=len(windows))
        histogram = Counter(sizes.tolist())
        sets, _ = _coverage(windows, labels, wtruth["set_pair_gap"])
        shared = (labels[:, :-1] & labels[:, 1:]).any(axis=0)
        adjacent = np.diff(windows) == 1
        for kind, use in (("direct", adjacent), ("gap", ~adjacent)):
            count[f"window_set_{kind}_correct"] = int(np.count_nonzero(use & shared))
            count[f"window_set_{kind}_wrong"] = int(np.count_nonzero(use & ~shared))

        chosen = sizes == 1
        unique = windows[chosen]
        count["window_labelled_cells"] = len(unique)
        marks = np.searchsorted(flags.get(r, ()), wtruth["centres"][windows], side="right")
        covered, clean = _coverage(windows, labels, wtruth["pair_gap"], marks, endpoints=chosen)
        departure, arrival = unique[:-1], unique[1:]
        founder = labels[:, chosen].argmax(axis=0)
        right = founder[:-1] == founder[1:]
        adjacent = arrival - departure == 1
        flagged = np.diff(marks[chosen]) > 0
        classes = wtruth["window_class"]
        left = classes[founder[:-1], departure]
        next_class = classes[founder[:-1], arrival]
        strata = np.where(right, np.minimum(left, next_class), next_class)
        for verdict, match in (("correct", right), ("wrong", ~right)):
            count[f"window_flagged_{verdict}"] = int(np.count_nonzero(flagged & match))
            for kind, use in (("direct", adjacent), ("gap", ~adjacent)):
                cells = strata[use & match]
                count[f"window_{kind}_{verdict}"] = len(cells)
                for name, n in zip(_WINDOW_STRATA, np.bincount(cells, minlength=3), strict=True):
                    count[f"window_{kind}_{verdict}_{name}"] = int(n)
                    count[f"window_{name}_{verdict}"] += int(n)
        return count, histogram, covered, clean, sets

    total, sizes = Counter(), Counter()
    covered, clean, sets = set(), set(), set()
    for c, h, u, v, s in map_work(score, range(len(calls))):
        total.update(c)
        sizes.update(h)
        covered.update(u)
        clean.update(v)
        sets.update(s)
    return total, sizes, covered, clean, sets


def _local_unit(block, stage, retained):
    width = len(block.indices)
    if not width:
        return None
    # A searched interval still has a truth denominator when no
    # founder can be released. Score its zero-row assignment normally.
    fit = getattr(block, stage)
    calls = np.empty((0, width), np.int8) if fit is None else fit.calls
    return retained[block.indices], calls, None


def _path_units(assembled, stage, retained):
    """Associate each segment with its own component's original row flags."""
    flags = []
    for comp in assembled.components:
        rows = {}
        for row, site in comp.identity_flags:
            rows.setdefault(row, []).append(retained[site])
        flags.append({row: np.sort(marks) for row, marks in rows.items()})
    if stage == "assembly":
        return [(retained[c.indices], c.calls, marks)
                for c, marks in zip(assembled.components, flags, strict=True)]
    return [(retained[s.indices], s.calls, flags[s.component]) for s in assembled.segments]


def _evaluate_stage(client, team, scratch, name, stage, units, extract, data, truth, copies,
                    component_row, match_row, *, window_truth=None):
    positions = data["positions_bp"]
    covered = np.zeros(len(positions), bool)
    total = dict.fromkeys(COUNTS, 0)
    counts, split_cost, reconstructed = [], 0, 0

    def score(unit):
        extracted = extract(unit)
        if extracted is None:
            return None
        at, calls, _ = extracted
        # One assignment must explain every observed column in this unit.
        # Refitting the assignment per bin would erase identity switches.
        values, matches = score_block(calls, truth[:, at], copies[:, at])
        return at, values, matches

    stream = _ordered(team, client, score, units, scratch, owner_bytes=scratch)
    for index, block in enumerate(stream):
        if block is None:
            continue
        at, values, matches = block
        if covered[at].any() or np.any(np.diff(at) <= 0):
            raise ValueError("founder components overlap or are out of order")
        covered[at] = True
        for key in COUNTS:
            total[key] += values[key]
        charge = SWITCH_COST*values["founder_rows"] if reconstructed else 0
        if values["founder_rows"]:
            reconstructed += len(at)
        split_cost += charge
        counts.append(values["founder_rows"])
        unit = dict(contig=name, stage=stage, component=index)
        component_row(dict(**unit, first_position=int(positions[at[0]]), last_position=int(positions[at[-1]]),
                           **values, split_charged_segment_cost=values["segment_cost"]+charge))
        for row in matches:
            match_row(dict(**unit, **{k: json.dumps(v) if isinstance(v, tuple) else v
                                      for k, v in row.items()}))

    # No QC, discovery or call filter may shrink the original denominator.
    for key, value in stratum_totals(copies[:, ~covered]).items():
        total[key] += value
    total.update(markers=len(positions), truth_founders=len(truth), components=len(counts),
                 min_founder_rows=min(counts, default=0), max_founder_rows=max(counts, default=0),
                 reconstructed_markers=reconstructed, uncovered_markers=len(positions)-reconstructed,
                 split_charged_segment_cost=total["segment_cost"]+split_cost)
    if window_truth is not None:
        # Whole-component matching and row labels share a pool, never
        # nested leases. A single long component exposes one task per row.
        def rows(fn, items):
            return _ordered(team, client, fn, items, scratch, owner_bytes=scratch)

        win = Counter(dict.fromkeys(_WINDOW_COUNTS, 0))
        histogram = Counter()
        unique, clean, sets = (np.zeros_like(window_truth["pair_class"], bool) for _ in range(3))
        for at, calls, flags in units:
            c, h, u, v, t = _score_unit_windows(calls, at, truth, window_truth, flags=flags, map_work=rows)
            win.update(c)
            histogram.update(h)
            for mask, pairs in ((unique, u), (clean, v), (sets, t)):
                if pairs:
                    mask[tuple(zip(*pairs, strict=True))] = True
        win["window_count"] = window_truth["windows"]
        for kind in ("sources", "sequences"):
            values = window_truth[kind]
            win[f"window_distinct_{kind}"] = int(values.sum())
            total[f"_window_distinct_{kind}_hist"] = Counter(values.tolist())
        win["window_transitions"] = sum(win[f"window_{kind}_{verdict}"] for kind in ("direct", "gap")
                                         for verdict in ("correct", "wrong"))
        win["window_continuity_errors"] = win["window_direct_wrong"] + win["window_gap_wrong"]
        for key in ("total", "single", "multi"):
            suffix = "" if key == "total" else "_" + key
            win["window_eligible_pairs" + suffix] = window_truth["eligible_" + key]
        for label, mask in (("covered", unique), ("unflagged_covered", clean)):
            win[f"window_{label}_pairs"] = int(mask.sum())
            for code, category in ((1, "single"), (2, "multi")):
                win[f"window_{label}_pairs_{category}"] = int(np.count_nonzero(
                    (window_truth["pair_class"] == code) & mask))
        win["window_set_eligible_pairs"] = window_truth["set_eligible_total"]
        win["window_set_covered_pairs"] = int(sets.sum())
        total.update(win)
        total["_window_set_hist"] = histogram
    _ratios(total)
    return dict(contig=name, stage=stage, **total)


def _private_size(path, founders, samples, *, sources=False):
    """Uncompressed bytes and marker count for the selected truth arrays."""
    with ZipFile(path) as archive:
        sizes = {e.filename.removesuffix(".npy"): e.file_size for e in archive.infolist()}
    # The stored bp grid has 64-bit entries. The size includes its header.
    markers = sizes["positions_bp"] // 8
    total = (3*sum(sizes.get(k, 0) for k in (*_FIELDS, "samples", "contig"))
             + (8*founders + 96)*markers + 96*len(samples)
             + 16*sizes["founder_copy"] + 10*sizes.get("founder_carries", 0)
             + 8*sizes.get("variant_start_bp", 0))
    # Expansion to window spans also needs indices for the source mosaics.
    if sources:
        total += 24*sizes["source_copy"]
    return total, markers


def _score_chromosome(client, team, name, stages, path, key, asm_spec, source, qc, temporary, *, rows):
    folder, qc_key = qc
    need_local = any(s in _LOCAL_STAGES for s in stages)
    need_asm = any(s in _ASSEMBLY_STAGES for s in stages)
    with client.setup():
        local_space = asm_space = 0
        if need_local:
            info = local_store.progress_info(path, key)
            if not info.complete:
                raise ValueError(f"missing or unfinished discovery on {name}")
            local_space = local_stage._decoded_space(info)
        if need_asm:
            asm_space = (4 << 20) + 2*path_store.info(*asm_spec).decoded_bytes
        _, _, arrays = records.payload_info(folder/"assessment")
        truth_path, founders, samples = source
        private, markers = _private_size(*source, sources=need_asm)
    # Reserve uncompressed payloads, column indices, founder alleles and
    # counts, difference arrays and matching scratch before any scoring.
    resident = local_space + asm_space + 2*arrays + private + (8 << 20)

    # Decoded archives are charged above. Matching depends only on
    # the widest fitted panel, independently of its candidate history.
    width = rows.rows
    local_scratch = (1 << 20) + 128*MAX_SITES*(width+founders) + 384*max(width, founders)**2
    asm_bound = (1 << 20) + 32*(width+founders)*max(MAX_SITES, markers) + 384*max(width, founders)**2
    init_scratch = max(local_scratch, asm_bound) if need_asm else local_scratch
    with client.setup(workspace=resident+init_scratch), ExitStack() as stack:
        with client.expand(client.maximum, 2 << 20) as threads:
            panels = local_store.read_panels(path, key, threads=threads) if need_local else None
            assembled = path_store.read(*asm_spec, threads=threads) if need_asm else None
            fit = read_assessment(folder/"assessment", qc_key, threads=threads)
        widest = 0
        comp_sites = MAX_SITES
        if panels is not None:
            widest = max((len(value.calls) for b in panels.blocks for s in stages if s in _LOCAL_STAGES
                          if (value := getattr(b, s)) is not None), default=0)
        if assembled is not None:
            for comp in assembled.components:
                widest = max(widest, len(comp.calls))
                comp_sites = max(comp_sites, len(comp.indices))
        if widest > width:
            raise LargerPanel(widest)

        data = _checked_truth(truth_path, name, samples, _FIELDS)
        retained = _columns(fit, data["positions_bp"])
        truth, copies = founder_alleles(data), founder_copies(data)
        window_truth = None
        if need_asm:
            def windows(fn, items):
                return _ordered(team, client, fn, items, local_scratch, owner_bytes=init_scratch)

            window_truth = _window_truth_table(truth, copies, map_work=windows)
            window_truth["sources"] = _source_diversity(data)
        asm_scratch = min(
            init_scratch,
            (1 << 20) + 32*(width+founders)*comp_sites + 384*max(width, founders)**2,
        )
        common = ("contig", "stage", "component")
        components = _table(stack, temporary/"founder_components.csv",
                            (*common, "first_position", "last_position", *COUNTS, "split_charged_segment_cost"))
        matches = _table(stack, temporary/"founder_matches.csv", (*common, *MATCH_FIELDS))
        out = []
        for stage in stages:
            if stage in _LOCAL_STAGES:
                units = panels.blocks

                def _extract(block, st=stage):
                    return _local_unit(block, st, retained)

                stage_scratch, wt = local_scratch, None
            else:
                units = _path_units(assembled, stage, retained)

                def _extract(unit):
                    return unit

                stage_scratch, wt = asm_scratch, window_truth
            out.append(_evaluate_stage(client, team, stage_scratch, name, stage, units, _extract,
                                       data, truth, copies, components, matches, window_truth=wt))
        return out


def _aggregate(rows):
    fields = (*COUNTS, "components", "reconstructed_markers", "uncovered_markers",
              "split_charged_segment_cost")
    has_win = "window_transitions" in rows[0]
    if has_win:
        fields = (*fields, *_WINDOW_COUNTS)
    total = {key: sum(r[key] for r in rows) for key in fields}
    if has_win:
        for kind in ("set", "distinct_sources", "distinct_sequences"):
            field = f"_window_{kind}_hist"
            pooled = Counter()
            for r in rows:
                pooled.update(r[field])
            total[field] = pooled
    # Per-component rows and nominal stock size have different denominators.
    total["truth_founders"] = rows[0]["truth_founders"]
    total["min_founder_rows"] = min((r["min_founder_rows"] for r in rows if r["components"]), default=0)
    total["max_founder_rows"] = max(r["max_founder_rows"] for r in rows)
    _ratios(total)
    return {key: value for key, value in total.items() if not key.startswith("_")}


def _publish(folder, results, parts, report):
    rows = [row for group in results for row in group]
    report["totals"] = {s: _aggregate([r for r in rows if r["stage"] == s]) for s in report["stages"]}
    clean_rows = [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]
    columns = tuple(dict.fromkeys(k for row in clean_rows for k in row))
    with ExitStack() as stack:
        write = _table(stack, folder/"founders.csv", columns)
        for row in clean_rows:
            write(row)
    # Join component streams in experiment order. Only one table writer
    # is active per file, with no all-chromosome list of possible matches.
    for filename in ("founder_components.csv", "founder_matches.csv"):
        with (folder/filename).open("xb") as out:
            for i, part in enumerate(parts):
                with (part/filename).open("rb") as source:
                    if i:
                        source.readline()
                    shutil.copyfileobj(source, out)
    runs._publish(folder/"summary.json", report)


def evaluate(directory, output, *, truth=None, stages=None, contigs=None, budget=None, timeout_s=600):
    """Evaluate committed local and assembled components against a native or matching simulation.

    With no explicit list, take the latest complete dictionary on each
    included chromosome. An explicit stage requires all requested products.
    """
    request = runs._named(["available"] if stages is None else stages, (*_STAGES, "available", "all"), "stages")
    automatic = request in (("all",), ("available",))
    if not automatic and set(request) - set(_STAGES):
        raise ValueError("choose all, available or explicit stages")
    explicit_local = not automatic and any(s in _LOCAL_STAGES for s in request)
    explicit_asm = not automatic and any(s in _ASSEMBLY_STAGES for s in request)
    check_local = automatic or explicit_local
    check_asm = automatic or explicit_asm
    home = runs._location(directory)
    target = Path(output).resolve()
    if target.exists() or target.is_relative_to(home):
        raise FileExistsError("choose a new evaluation directory outside the checkpoints")
    node = budget or NodeBudget.application()
    prepare(("local-comparison",), node, timeout_s=timeout_s)
    with _workload(node, node.cpus, node.capacity, timeout_s, cancelled=Future()) as owner, ExitStack() as stack:
        with owner.setup(workspace=8 << 20):
            state = runs._state(home)
            wanted = set(runs._named(contigs, state["included"], "included contigs"))
            names = [c for c in state["included"] if c in wanted]
            runs._validate_code(state, state["reuse"], "assembly" if explicit_asm else "discovery")
            data = home/"input"
            # Identical AD can arise from different latent histories. A
            # native fit has exactly one generating package, even on a copy.
            if not state["frozen"] and truth is not None:
                raise ValueError("a native run must use its own simulation truth, omit --truth")
            if state["frozen"] and truth is None:
                raise ValueError("provide --truth with the original simulation package")
            runs._check_public(data, state["files"], state["stamps"])
            archive = truth if truth is not None else data
        retained = manifest_bytes(archive)
        # Resolve the checked paths while the manifest is charged. No
        # chromosome worker needs the pedigree or full experiment plan.
        with owner.setup(workspace=(8 << 20) + retained), ExitStack() as handles:
            from .records import _team

            with owner.expand(len(state["contigs"]), 1 << 20) as slots, _team(slots) as distribute:
                package = handles.enter_context(VerifiedSimulation(archive, distribute=distribute))
            manifest = package.manifest
            if (state["files"].get("observations.bcf") != manifest["files"]["observations.bcf"]
                    or state["samples"] != manifest["samples"]
                    or any(c not in package.indices for c in state["contigs"])):
                raise ValueError("simulation and fitted public observations differ")

            founders = 2 * len(manifest["founders"])
            truth_inputs = {c: (package.truth_path(c), founders, state["samples"]) for c in names}
            seed, replicate, truth_id = manifest["seed"], manifest["replicate"], manifest["identity"]
            del manifest
        del package
        with owner.setup():
            _, _, locations, expected = family_stage._inputs(home, state, None)
            asm_code = state["code"].get("assembly", state.get("pending_assembly"))
            if check_asm and asm_code is not None:
                asm_opts = runs._assembly_options(read_inference(data), saved=state.get("assembly_options"))
        product = home/"relatedness"/"families"
        identity, _ = family_stage.saved_plan(owner, product, state)
        family_stage._check_key(identity, expected)
        jobs, skipped = [], {}
        by_contig = {}
        explicit = tuple(s for s in _STAGES if s in request)
        any_asm_present = False
        with owner.setup():
            for c in names:
                path = local_stage._path(home, state, c)/"panels"
                key = local_stage._key(state, c, identity)
                if check_local:
                    disc_ok = local_store.progress_info(path, key).complete
                    if not disc_ok:
                        if not automatic:
                            raise ValueError(f"missing or unfinished discovery on {c}")
                        skipped[c] = "no complete dictionary"
                        continue
                asm_spec = None
                if check_asm and asm_code is not None:
                    part = path_store.path(home, state, c)
                    token = path_store.key(state, c, identity, asm_opts)
                    any_asm_present |= part.is_file()
                    if path_store.committed(part, token):
                        if not check_local:
                            path_store.require_panels(home, state, c, identity)
                        asm_spec = part, token
                if explicit_asm and asm_spec is None:
                    raise ValueError(f"missing or unfinished assembly on {c}")
                if automatic:
                    # The released segments are an alternate evaluation of
                    # the same fit. Automatic selection uses original panels.
                    present = _LOCAL_STAGES + (("assembly",) if asm_spec is not None else ())
                    by_contig[c] = present[-1:] if request == ("available",) else present
                else:
                    by_contig[c] = explicit
                _, _, qc_key, folder = locations[c]
                jobs.append((c, path, key, asm_spec, (folder, qc_key)))
            if not jobs:
                raise ValueError("no complete discovery products to evaluate")
            if automatic and any_asm_present:
                incomplete = [c for c, stages_here in by_contig.items() if "assembly" not in stages_here]
                if incomplete:
                    skipped["assembly"] = f"incomplete assembly on {', '.join(incomplete)}"
            selected = tuple(s for s in _STAGES if any(s in stages_here for stages_here in by_contig.values()))
            scored_assembly = any(s in _ASSEMBLY_STAGES for s in selected)
            if scored_assembly:
                runs._validate_code(state, state["reuse"], "assembly")
            report = dict(metric_version=1, stages=selected, requested=request,
                          contigs=list(by_contig), stages_by_contig=by_contig, skipped=skipped,
                          configured=state["contigs"], included=state["included"], samples=state["samples"],
                          seed=seed, replicate=replicate, truth=truth_id, public=state["public"],
                          discovery=state["code"]["discovery"], family_fit=runs._key(identity),
                          switch_cost=SWITCH_COST,
                          interpretation="Matches are local to a component. Uncovered truth counts as missing.")
            if scored_assembly:
                report["assembly"] = asm_code
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(stack.enter_context(TemporaryDirectory(dir=target.parent)))
            result = tmp/"evaluation"
            result.mkdir()
            parts = [tmp/str(i) for i in range(len(jobs))]
            for part in parts:
                part.mkdir()
            job_markers = [_private_size(*truth_inputs[c])[1] for c, *_ in jobs]
            # Schedule longest chromosomes first (ENG07), preserving configured output order.
            order = largest_first(range(len(jobs)), job_markers.__getitem__)

        # Share ONE inner thread pool across all chromosomes (O(C+P) instead of O(C*P) threads).
        with (
            _workers(owner, ThreadPoolExecutor(max(1, node.cpus))) as shared_team,
            _workers(owner, ThreadPoolExecutor(min(len(jobs), node.cpus))) as pool,
        ):
            def score(idx):
                c, path, key, asm_spec, qc = jobs[idx]
                with _workload(node, node.cpus, node.capacity, timeout_s, cancelled=owner.cancelled, group=owner) as client:
                    return local_stage._sized(
                        _score_chromosome, client, shared_team, c, by_contig[c], path, key,
                        asm_spec, truth_inputs[c], qc, parts[idx],
                    )

            replies = _Replies(owner)
            futures = {idx: replies.submit(pool, score, idx) for idx in order}
            rows = [replies.result(futures[i]) for i in range(len(jobs))]
        with owner.setup(workspace=(1 << 20) + len(rows)*16384):
            _publish(result, rows, parts, report)
            result.rename(target)
    return report
