"""TSV views of recorded assessments, without fitting or publishing.

Indices are zero-based on their named axes. Positions and inclusive segment
endpoints are one-based bp. A blank numeric field is unavailable, a zero is
measured or a recorded working value. Common allele -1 is an unset export
fill. It never denotes a call. Per-contig tables include the original ID.
"""

import csv
import math
from collections import Counter
from io import StringIO
from pathlib import Path

import numpy as np

from .site_quality import CARRIER_BAND

_RULES = ("r1", "r2", "r3", "r4", "r5")
# Bit i denotes rule i. A marked rule can be report-only.
_FLAGS = tuple(tuple(r for i, r in enumerate(_RULES, 1) if mask & (1 << i)) for mask in range(64))
_QC = ("observed eligible minor_cells near_private effective_cells population_share "
       "control_floor control_reads score threshold amplitude share minimum ceiling "
       "error_fit heterozygote_share heterozygote_dispersion artefact_share artefact_peak "
       "iterations related_limit divergent_limit").split()
_SHARING = ("status range_bp reach_bp dispersion dispersion_se local_covariance control control_se "
            "offset unseparated omitted omitted_upper neighbour_mass neighbour_mass_se").split()


def _cell(value):
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def _number(text):
    """Read a finite numeric report cell, leaving identifiers untouched."""
    return None if text in ("", "NA") else _cell(float(text))


def write_flags(path, folders, samples) -> None:
    """Summarize flagged libraries in the supplied sample order, using O(N) space.

    Each folder supplies one complete libraries.tsv. A flag always counts as
    assessed. Otherwise only a finite test score counts. The maximum refers
    to the fitted private-allele amplitude over flagged contigs. The caller
    owns publication of the new file, including an empty result with header.
    """
    assessed, flagged = Counter(), Counter()
    maxima = {}
    for folder in folders:
        with (Path(folder) / "libraries.tsv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, dialect="excel-tab"):
                name = row["sample"]
                hit = row["flagged"] == "1"
                if hit or _number(row["score"]) is not None:
                    assessed[name] += 1
                if hit:
                    flagged[name] += 1
                    amplitude = _number(row["amplitude"])
                    if amplitude is not None:
                        # At exactly tied amplitudes prefer ceiling support,
                        # then a recorded zero, then an unavailable indicator.
                        cap = row["amplitude_at_ceiling"]
                        entry = (amplitude, cap if cap in ("0", "1") else "")
                        maxima[name] = max(entry, maxima.get(name, entry))
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, dialect="excel-tab")
        writer.writerow(("sample", "contigs_flagged", "contigs_assessed", "max_amplitude", "at_ceiling"))
        for name in samples:
            if flagged[name]:
                writer.writerow((name, flagged[name], assessed[name], *maxima.get(name, (None, None))))


def write_decisions(path, folders):
    """Stream performed QC comparisons in included order, then sum each kind.

    Minor-allele ties abstain before library fitting. The r5 band uses the
    final carrier estimates even if a technical rule also removed the site.
    Export majority counts have a separate sample axis and denominator.
    """
    minor = ("sample_quality", "minor_allele", "r1-r4 passing sites with positive depth from complete AD",
             "abstain at equal read totals")
    carriers = ("site_quality", "r5.band", "original sites after any carrier recount",
                f"pass r5 in [{CARRIER_BAND[0]}, {CARRIER_BAND[1]}] expected carriers")
    totals = {}
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, dialect="excel-tab")
        writer.writerow(("scope", "contig", "stage", "records", "kind", "denominator", "convention",
                         "decisions", "inside_tie"))
        for folder in folders:
            with (Path(folder) / "summary.tsv").open(encoding="utf-8", newline="") as source:
                row, = csv.DictReader(source, dialect="excel-tab")
            for labels, count, tied in ((minor, row["minor_sites"], row["minor_ties"]),
                                        (carriers, row["original"], row["r5_ties"])):
                if tied == "" or count == "0":
                    continue
                n, t = int(count), int(tied)
                writer.writerow(("contig", row["contig"], "quality", *labels, n, t))
                a, b = totals.get(labels, (0, 0))
                totals[labels] = a+n, b+t
        for labels, counts in totals.items():
            writer.writerow(("selection", "", "quality", *labels, *counts))


# Keep per-task transfers small while amortizing the process exchange.
_PAGE = 8192


def marker_work(assessment, cold_sites=None):
    """Bound packet values, the tabular text and its transport copies."""
    n = len(assessment.positions_bp)
    # An active fit pays back a helper at about 65k markers. Starting
    # the interpreter for saved tables alone cost another 2 s across
    # chromosomes. Amortize that once over the requested report.
    useful = n >= 8*_PAGE and (cold_sites is None or cold_sites >= 24*_PAGE)
    jobs = (n+_PAGE-1)//_PAGE if useful else 0
    return jobs, _PAGE*(2048 + 8*len(assessment.contig))


def _marker_pages(a):
    """Slice one raw and one kept axis, carrying all three output ordinals."""
    kept = discovery = 0
    removed = tuple(",".join(r for r in flags if r in a.sites.applied_rules) for flags in _FLAGS)
    for start in range(0, len(a.positions_bp), _PAGE):
        stop = min(start+_PAGE, len(a.positions_bp))
        raw = slice(start, stop)
        last = int(np.searchsorted(a.kept, stop))
        chosen = slice(kept, last)
        counts = ((a.depth[chosen], a.observed_samples[chosen]) if a.input_totals is None
                  else a.input_totals[:, chosen])
        edges = slice(max(0, kept-1), max(0, last-1))
        yield (a.contig, start, kept, discovery, removed,
               (a.positions_bp[raw], a.sites.rule_bits[raw], a.sites.carriers[raw],
                a.source[raw], a.common[raw], a.ref_total[raw], a.alt_total[raw], a.sites.weights(raw)),
               (a.kept[chosen], a.discovery[chosen], *counts, a.information[chosen], a.frequencies[chosen],
                a.depth[chosen], a.observed_samples[chosen]),
               (a.intervals_morgans[edges], a.fallback_bp[edges]))
        discovery += int(np.count_nonzero(a.discovery[chosen]))
        kept = last


def _put_markers(stream, page):
    """The same row conversion serves the direct writer and format workers."""
    name, start, first, discovery, removed, raw, selected, distances = page
    # Convert each page in bulk. The CSV writer otherwise constructs
    # and formats a NumPy scalar at every column of every marker.
    bp, masks, carriers, sources, common, ref, alt, extra = (
        a.tolist() if a is not None else None for a in raw)
    kept, use, depths, counts, scores, frequencies, reads, power = (a.tolist() for a in selected)
    gaps, uncovered = (a.tolist() for a in distances)
    flags = tuple(",".join(labels) for labels in _FLAGS)
    histogram, totals = Counter(), Counter()
    write = csv.writer(stream, dialect="excel-tab").writerow
    j = 0
    for i, pos in enumerate(bp):
        origin = start+i
        mask = int(masks[i])
        histogram[mask] += 1
        k = d = x = info = depth = observed = gap = fallback = effective = units = None
        freq = (None, None, None)
        if j < len(kept) and kept[j] == origin:
            k = first+j
            depth, observed, info, freq = depths[j], counts[j], scores[j], frequencies[j]
            effective, units = reads[j], power[j]
            if k:
                at = j if first else j-1
                gap, fallback = gaps[at], uncovered[at]
            if use[j]:
                d = discovery
                discovery += 1
            j += 1
        else:
            x = origin-first-j
        source, allele = sources[i], int(common[i])
        if source:
            totals[source] += 1
            totals[allele] += 1
        write((name, origin, pos, k, d, x, mask, flags[mask], removed[mask], _cell(carriers[i]),
               _cell(info), *map(_cell, freq), source, ref[i] if source else None,
               alt[i] if source else None, allele, depth, observed, _cell(gap), fallback,
               None if extra is None else _cell(extra[i]), effective, units))
    return histogram, totals


def _format_markers(page):
    stream = StringIO(newline="")
    counts, totals = _put_markers(stream, page)
    return stream.getvalue(), counts, totals


def _rules(sites, histogram):
    """Count overlap of flags separately from exclusive removal by applied rules."""
    flagged, exclusive = sites.flagged, sites.removed_only_by
    for name in _RULES:
        fit = sites.fits.get(name)
        applied = name in sites.applied_rules
        overlap = sum(n for mask, n in histogram.items() if name in _FLAGS[mask] and len(_FLAGS[mask]) > 1)
        reason = fit.reason if fit else sites.reason
        fields = (fit.observations, fit.center, fit.scale, fit.cut, fit.expected_clean,
                  fit.tail_fraction, *(fit.tail_quartiles or (None,) * 3),
                  fit.classifier_error, fit.leakage_limit, fit.context_cut) if fit else (None,) * 12
        status = "applied" if applied else "unavailable"
        if not sites.enabled:
            status = "off"
        elif sites.applied and name == "r5" and not applied:
            status = "report_only"
        yield (name, status, reason, flagged[name], overlap, exclusive.get(name), *fields)


def _libraries(a, reason):
    qc, sharing, clean = a.libraries, a.sharing, a.clean
    details = a.fit.diagnostics
    fitted = details["status"] == "fitted"
    precision = a.precision
    weight = precision.allocation if precision is not None else np.ones(len(a.samples))
    # The fit records untrained rows in input order. Walk that sparse list once.
    untrained = iter(details.get("untrained", ()))
    pending = next(untrained, None)
    for i, name in enumerate(a.samples):
        if qc is None:
            sample = ("not_run", reason, clean[i], None, *((None,) * (len(_QC) + 4)))
        else:
            row = qc.libraries[i]
            tested = row.score is not None
            sample = ("assessed" if tested else "unavailable", row.reason, clean[i],
                      qc.flagged[i] if tested else None, *(getattr(row, key) for key in _QC),
                      row.converged if row.iterations else None,
                      row.amplitude >= row.ceiling if row.amplitude is not None else None,
                      row.related_capped if row.related_limit is not None else None,
                      row.divergent_capped if row.divergent_limit is not None else None)
        curve = (tuple(getattr(sharing, key)[i] for key in _SHARING)
                 if sharing is not None else ("not_run",) + (None,) * (len(_SHARING) - 1))
        parameters = (v for m in a.fit.models
                      for v in (m.error[i], m.balance[i], m.heterozygosity[i] if fitted else None))
        row = i if precision is None else precision.source[i]
        group = i if precision is None else precision.component[i]
        yield (i, name, *sample, *curve, i == pending if "untrained" in details else None, *parameters,
               int(row), int(group), weight[i])
        if i == pending:
            pending = next(untrained, None)


def _segments(a):
    if a.libraries is not None:
        for seg in a.libraries.segments:
            partner = None if seg.partner is None else a.samples[seg.partner]
            yield (seg.sample, a.samples[seg.sample], seg.partner, partner, seg.start_bp, seg.end_bp,
                   seg.events, seg.cells, seg.minor_fraction, seg.partner_fraction)


def _models(fit):
    d = fit.diagnostics
    steps = d.get("iterations", {})
    for i, model in enumerate(fit.models):
        def signs(field, index=i):
            return (None, None) if d.get(field) is None else d[field][index]

        yield (i, model.name, d["status"], d.get("reason"), steps.get(model.name),
               fit.weights[i], fit.shared_sign[i], model.dispersion,
               *signs("sign_weights"), *signs("gains"), *signs("gain_se"))
    for name, reason in d.get("failures", {}).items():
        yield (None, name, "failed", reason, steps.get(name), *((None,) * 9))


def _calibration(fit):
    """The score arrays include only stretches with positive exposure."""
    d = fit.diagnostics
    scores = d.get("scores")
    scored = 0
    for j, (bp, count) in enumerate(zip(d.get("held_starts", ()), d.get("exposure", ()), strict=True)):
        for i in range(len(fit.models)):
            values = (None, None, None)
            if count and scores is not None:
                values = d["unordered"][i][scored], scores[i][0][scored], scores[i][1][scored]
            yield (i, j, bp, count, *values)
        if count:
            scored += 1


def _dependence(a):
    s = a.sharing
    if s is None:
        return
    # One lag at a time. A single supported sample has a pooled mean but
    # cannot supply an across-sample standard error.
    lower = 1
    for j, upper in enumerate(s.upper_bp):
        unique = slice(None) if a.precision is None else a.precision.source == np.arange(len(a.samples))
        support = sum(map(math.isfinite, s.standard_error[unique, j]))
        for i, sample in enumerate(a.samples):
            available = math.isfinite(s.standard_error[i, j])
            exposure = s.exposure[i, j]
            yield (i, sample, lower, upper, s.pairs[i, j], exposure, available,
                   s.raw[i, j] if exposure else None, support, s.pooled[j] if support else None,
                   s.pooled_se[j], s.reliability[i, j] if available else None,
                   s.increment_scale[i, j] if available else None,
                   s.excess[i, j] if exposure else None, s.standard_error[i, j],
                   s.clipped[i, j] if exposure else None, s.applied_tail[i, j], s.weights[i, j])
        lower = int(upper) + 1


def write_tables(directory, assessment, *, distribute=None, progress=None) -> list[str]:
    """Stream eight UTF-8 tables into a new or empty directory and return basenames.

    The caller owns the temporary directory, publication and recovery.
    No arrays are modified. Rule totals use temporary masks over markers.
    Library reporting may allocate a vector of sample weights. Additional
    storage scales with markers plus samples, not their product. Model i owns
    the m{i}_ parameter columns in libraries.tsv. Scores are in nats.
    """
    a = assessment
    root = Path(directory)
    root.mkdir(exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"quality output directory is not empty: {root}")

    def table(filename, columns, rows):
        with (root / filename).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, dialect="excel-tab")
            writer.writerow(("contig", *columns.split()))
            for row in rows:
                writer.writerow((a.contig, *map(_cell, row)))
        return filename

    histogram, totals = Counter(), Counter()
    markers = "markers.tsv"
    columns = ("contig original_index position_bp kept_index discovery_index excluded_index rule_bits flags "
               "removed_by expected_carriers information q0 q1 q2 source ref_total alt_total common depth "
               "observed_samples previous_kept_gap_morgans previous_kept_fallback_bp extra_copy_weight "
               "effective_depth effective_samples")
    with (root / markers).open("x", encoding="utf-8", newline="") as stream:
        csv.writer(stream, dialect="excel-tab").writerow(columns.split())
        pages = _marker_pages(a)
        results = (((None, *_put_markers(stream, page)) for page in pages)
                   if distribute is None else distribute(_format_markers, pages))
        for text, counts, values in results:
            if text is not None:
                stream.write(text)
            histogram.update(counts)
            totals.update(values)
            if progress is not None:
                progress()
    sites, qc, d = a.sites, a.libraries, a.fit.diagnostics
    reason = qc.reason if qc else ("sample filter off" if sites.applied else sites.reason)
    support = "missing partial zero observed fold_bp train held max_training_depth".split()
    precision = a.precision
    assay = ((len(a.samples), len(a.samples), 0, 0, 0, 0.) if precision is None else
             (len(np.unique(precision.source)), precision.weight.sum(), precision.probes, precision.supported_pairs,
              precision.iterations, precision.residual))
    summary = (len(a.samples), len(a.positions_bp), len(a.kept), np.count_nonzero(a.discovery),
               len(a.positions_bp) - len(a.kept), sites.enabled, sites.applied, sites.reason,
               sites.background_reason, sites.error, *(sites.balance or (None, None)),
               sites.fits["r3"].classifier_error if "r3" in sites.fits else None,
               qc.applied if qc else None, reason,
               sum(r.score is not None for r in qc.libraries) if qc else None,
               np.count_nonzero(qc.flagged) if qc else None, len(qc.segments) if qc else None,
               len(a.sharing.upper_bp) if a.sharing else None,
               totals["AD"], totals["GT"], totals[0], totals[1], totals[-1],
               qc.minor_sites if qc else None, qc.minor_ties if qc else None, sites.carrier_ties,
               d["status"], d.get("reason"), a.fit.marker_incidence, *(d.get(key) for key in support), *assay)
    parameters = " ".join(f"m{i}_{key}" for i in range(len(a.fit.models))
                          for key in ("error", "folded_balance", "heterozygosity"))
    return [
        table("summary.tsv",
              "samples original kept discovery excluded site_enabled site_applied site_reason background_reason "
              "site_error balance_low balance_high classifier_error sample_applied sample_reason assessed flagged segments "
              "lag_bins source_ad source_gt common_ref common_alt common_tie "
              "minor_sites minor_ties r5_ties read_status read_reason marker_incidence "
              + " ".join(support) + " distinct_profiles effective_libraries overlap_probes overlap_pairs "
              "overlap_iterations overlap_residual", (summary,)),
        markers,
        table("rules.tsv",
              "rule status reason flagged overlap removed_alone observations center scale cut expected_clean "
              "tail_fraction tail_q25 tail_median tail_q75 classifier_error leakage_limit context_cut", _rules(sites, histogram)),
        table("libraries.tsv",
              "sample_index sample qc_status reason clean_weight flagged " + " ".join(_QC) +
              " converged amplitude_at_ceiling related_capped divergent_capped " +
              " ".join("sharing_" + key for key in _SHARING) + " untrained " + parameters +
              " profile_index measurement_group evidence_weight", _libraries(a, reason)),
        table("segments.tsv",
              "sample_index sample partner_index partner start_bp end_bp events cells minor_fraction partner_fraction",
              _segments(a)),
        table("read_models.tsv",
              "model_index model status reason iterations weight shared_sign dispersion independent_weight "
              "shared_weight independent_gain shared_gain independent_gain_se shared_gain_se", _models(a.fit)),
        table("calibration.tsv",
              "model_index stretch_index first_bp observed unordered_log_score independent_log_score shared_log_score",
              _calibration(a.fit)),
        table("dependence.tsv",
              "sample_index sample lower_bp upper_bp pairs exposure available raw pooled_samples pooled pooled_se "
              "reliability increment_scale excess standard_error clipping_distance applied_tail weight",
              _dependence(a)),
    ]
