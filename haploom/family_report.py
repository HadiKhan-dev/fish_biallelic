"""Human-readable family assignments, conditional support and working rate.

Family, class, sample and marker indices are zero-based. Slot numbers 1 and
2 only distinguish entries. Empty numeric fields mean no estimate. A sample
in a slot supplies genetic evidence without establishing parent direction.
"""

import csv
import json
from pathlib import Path

import numpy as np

from .quality_report import _cell


def _families(fit):
    # Rate rows cover non-singletons only, keyed by the fitted family ID.
    rates = {row.family: row for row in fit.rate.families}
    size = np.bincount(fit.family_of[np.unique(fit.profile_index)], minlength=len(fit.parents))
    for f, slots in enumerate(fit.parent_profile):
        row = rates.get(f)
        probability = fit.slot_class_probability[f] if np.any(fit.slot_class[f] >= 0) else None
        values = ((row.pairs, row.sites_per_pair, row.estimate_cm_per_mb,
                   row.inconsistency_nats, row.weight, row.status)
                  if row is not None else (None,) * 6)
        yield (f, size[f], np.count_nonzero(slots >= 0), probability, *values)


def _slots(fit):
    for f, pair in enumerate(fit.parents):
        for j, sample in enumerate(pair):
            profile = fit.parent_profile[f, j]
            kind = "latent" if profile < 0 else "shared_profile" if sample < 0 else "sampled"
            label = fit.slot_class[f, j]
            yield (f, j + 1, kind, None if sample < 0 else sample, None if sample < 0 else fit.samples[sample],
                   None if profile < 0 else fit.parent_support[f, j], label if label >= 0 else None,
                   None if profile < 0 else profile)


def _chromosomes(fit):
    rate = fit.rate
    free = set(rate.map_free_contigs)
    diagnostic = dict(zip(rate.contigs, rate.per_chromosome_cm_per_mb, strict=True))
    for name, axis in zip(fit.contigs, fit.sites, strict=True):
        r = axis.report
        status = r["sharing_status"]
        median = np.median(np.diff(axis.positions_bp)) if len(axis.positions_bp) > 1 else None
        yield (name, r["retained"], r["observed"], r["common"], r["eligible"], r["spaced"],
               r["selected"], status.get("unavailable", 0), status.get("none_detected", 0),
               status.get("resolved_within", 0), status.get("unresolved", 0), r["range_bp"],
               r["reach_bp"], r["spacing_bp"], r["minimum_gap_bp"], median, name in free, diagnostic[name])


def _sites(fit):
    i = 0
    for name, axis in zip(fit.contigs, fit.sites, strict=True):
        for j, kept in enumerate(axis.indices):
            yield (i, name, kept, axis.positions_bp[j],
                   axis.intervals_morgans[j-1] if j else None, axis.fallback_bp[j-1] if j else None,
                   axis.frequency[j], *fit.sources.frequencies[i])
            i += 1


def _summary(fit):
    source, rate = fit.sources, fit.rate
    # A class is a pair of B fractions, indexed by the latent slot table.
    # Keep only the small model definition and diagnostics here.
    sources = dict(populations=source.frequencies.shape[1],
                   pooled_frequency_weight=fit.frequency_weight,
                   class_b_fractions=np.asarray(source.classes).tolist(),
                   iterations=int(source.iterations), reads_per_site=_cell(source.depth),
                   mean_absolute_frequency_difference=_cell(source.differentiation),
                   refinement_iterations=int(source.refinement_iterations),
                   excess_mismatch=_cell(source.excess_mismatch), within_mismatch=_cell(source.within_mismatch),
                   start_scores_nats=list(map(_cell, source.start_logliks)), warnings=list(source.warnings))
    decision = dict(estimate_cm_per_mb=rate.estimate_cm_per_mb,
                    interval_95_cm_per_mb=list(rate.interval_cm_per_mb),
                    effective_families=rate.effective_families, effective_units=rate.effective_units,
                    meioses=int(rate.meioses), determined_sites_per_pair=rate.determined_sites,
                    families_used=sum(r.status == "used" for r in rate.families),
                    error_rate=rate.error_rate, artefact_fraction=rate.artefact_fraction,
                    artefact_persistence_bp=rate.artefact_persistence_bp,
                    gate_passed=bool(rate.gate_passed), gate_reason=rate.gate_reason,
                    supplied_rate_cm_per_mb=rate.supplied_rate_cm_per_mb,
                    rate_estimate=rate.rate_estimate, weight=rate.weight, decision=rate.decision,
                    decision_reason=rate.decision_reason, working_rate_cm_per_mb=rate.working_rate_cm_per_mb,
                    warning=rate.warning or None)
    profiles = len(np.unique(fit.profile_index))
    return dict(samples=len(fit.samples), contigs=len(fit.contigs), families=len(fit.parents),
                profiles=profiles, profile_pairs=profiles*(profiles-1)//2,
                assessed=bool(len(source.frequencies)),
                sampled_slots=int(np.count_nonzero(fit.parent_profile >= 0)),
                half_sib_links=len(fit.half_sib),
                family_sites=len(source.frequencies), support_units=len(fit.ranges),
                score_nats=_cell(fit.score), search=fit.search, search_margin_nats=_cell(fit.search_margin),
                search_disagreement_pairs=int(fit.disagreement), sweeps=int(fit.sweeps),
                converged=bool(fit.converged), sources=sources, rate=decision, pilot=fit.pilot,
                interpretation=("Sampled slots are candidate relatives. Parent direction is unresolved. "
                                "Support measures placement stability across weighted genomic units."
                                if len(source.frequencies) else
                                "No eligible family markers. Singleton rows carry no relationship evidence."))


def write_tables(folder, fit) -> list[str]:
    """Stream a fitted or reopened product into the caller's empty folder.

    The caller owns publication, identity and repair. No observation,
    source likelihood, local ancestry tensor or inference code is needed.
    Member and slot support are shares of the weighted support units.
    The unit bounds are half-open on the pooled family-site axis. With
    no positive map span a single unit has conventional weight one.
    Keep ordered output. Formatting 10,000 sites took 76 ms on one
    thread and 77 ms on four with the same rows and columns.
    """
    root = Path(folder)
    root.mkdir(exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"family output directory is not empty: {root}")
    names = []

    def table(name, columns, rows):
        with (root/name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, dialect="excel-tab")
            writer.writerow(columns.split())
            writer.writerows(map(_cell, row) for row in rows)
        names.append(name)

    source = fit.sources
    dual = source.frequencies.shape[1] == 2
    table("families.tsv", "family members sampled_slots latent_class_probability rate_pairs "
          "sites_per_pair estimate_cm_per_mb inconsistency_nats rate_weight rate_status", _families(fit))
    table("members.tsv", "sample_index sample profile_index family member_support share_AA" +
          (" share_AB share_BB stationary_AA stationary_AB stationary_BB" if dual else ""),
          ((i, name, fit.profile_index[i], fit.family_of[i], fit.support[i], *source.shares[i],
            *(source.stationary[i] if dual else ())) for i, name in enumerate(fit.samples)))
    table("slots.tsv", "family slot kind sample_index sample slot_support latent_class profile_index", _slots(fit))
    table("half_sib_links.tsv", "family_a family_b gain_nats",
          ((*pair, gain) for pair, gain in zip(fit.half_sib, fit.half_sib_gain, strict=True)))
    table("support_units.tsv", "unit first_site stop_site weight",
          ((i, lo, hi, fit.weights[i]) for i, (lo, hi) in enumerate(fit.ranges)))
    table("chromosomes.tsv", "contig retained observed common eligible spaced selected "
          "sharing_unavailable none_detected resolved_within unresolved range_bp reach_bp spacing_bp "
          "minimum_gap_bp median_gap_bp map_free diagnostic_cm_per_mb", _chromosomes(fit))
    table("sites.tsv", "site contig retained_index position_bp previous_gap_morgans previous_fallback_bp "
          "cohort_alt source_A_alt" + (" source_B_alt" if dual else ""), _sites(fit))
    with (root/"summary.json").open("x", encoding="utf-8") as stream:
        json.dump(_summary(fit), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return [*names, "summary.json"]
