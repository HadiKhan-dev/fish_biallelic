"""Short-read directional site error in the P9 share likelihood."""

from dataclasses import dataclass, replace
from threading import Lock

import numpy as np
from scipy.optimize import minimize, root

from ..shared import reads
from ..shared.cohort import gather_laws
from ..shared.observation import background_likelihoods
from . import _share_short_reads, emissions, fidelity, share_estimator, share_libraries
from .parameters import READ_TABLE_CACHE_BYTES
from .transitions import edge_morgans, switch_probabilities

# Read-state parts one site pass keeps for a run of consecutive reference windows (bytes; dimension-only: the run
# length never changes a value). TroMau's 116 samples need 4.6 MB per 100-site window, so a run is ~460 windows.
_SPAN_PARTS_BYTES = 2 << 30


@dataclass(frozen=True)
class SiteError:
    """Selected directions (0 for REF→ALT, 1 for ALT→REF) and conditional mean rates."""

    direction: np.ndarray
    rate: np.ndarray
    posterior: np.ndarray
    prevalence: float
    slab: np.ndarray
    trained: int

    def payload(self, positions):
        selected = self.rate > 0
        return dict(
            position=positions[selected],
            direction=2 * self.direction[selected],
            rate=self.rate[selected],
            posterior=self.posterior[selected],
            prevalence=self.prevalence,
            slab=self.slab,
            trained=self.trained,
        )


def fit_mixture(blocks, size, config, *, map_work=map):
    """Fit one prevalence and slab per contig by EM, then select directional sites."""
    rates = np.asarray(config.share_site_error_rates)
    slab = np.full(len(rates), 1 / len(rates))
    direction = np.full(size, -1, dtype=np.int64)
    rate = np.zeros(size)
    posterior = np.zeros(size)
    n = sum(len(columns) for columns, _ in blocks)
    if not n:
        return SiteError(direction, rate, posterior, 0.0, slab, n)

    def scale(entry):
        columns, bf = entry
        maximum = np.maximum(0, bf.max(axis=(1, 2)))
        return columns, np.exp(bf - maximum[:, None, None]), np.exp(-maximum), maximum

    # Scaling once preserves large Bayes factors and avoids exponentiating the same values every EM update.
    scaled = tuple(map_work(scale, blocks))
    prevalence = 0.05
    prior = config.share_site_error_prevalence_prior - 1
    pseudocount = config.share_site_error_slab_pseudocount

    def weights(entry):
        _, bayes, spike, maximum = entry
        numerator = bayes * (prevalence * slab / 2)
        normalizer = (1 - prevalence) * spike + numerator.sum(axis=(1, 2))
        return numerator / normalizer[:, None, None], np.log(normalizer) + maximum

    def sufficient(entry):
        probability, _ = weights(entry)
        return probability.sum(axis=(0, 1))

    for _ in range(config.share_site_error_em_rounds):
        totals = np.sum(list(map_work(sufficient, scaled)), axis=0)
        mass = totals.sum()
        updated = float(np.clip((mass + prior) / (n + 2 * prior), 1e-12, 1 - 1e-12))
        new_slab = (totals + pseudocount) / (mass + pseudocount * len(rates))
        settled = (abs(updated - prevalence) <= config.share_site_error_em_prevalence_tolerance
                   and np.max(np.abs(new_slab - slab)) <= config.share_site_error_em_slab_tolerance)
        prevalence, slab = updated, new_slab
        if settled:
            break

    gain = sum(map_work(lambda entry: weights(entry)[1].sum(), scaled))
    if gain <= config.share_site_error_bic_penalty * np.log(n):
        return SiteError(direction, rate, posterior, 0.0, slab, n)

    def select(entry):
        cols = entry[0]
        probability, _ = weights(entry)
        mass = probability.sum(axis=2)
        side = mass.argmax(axis=1)
        ix = np.arange(len(side))
        p = mass[ix, side]
        selected = (p > config.share_site_error_direction_posterior) & (mass[:, 0] != mass[:, 1])
        posterior[cols] = p
        direction[cols[selected]] = side[selected]
        rate[cols[selected]] = (probability[ix[selected], side[selected]] @ rates) / p[selected]

    list(map_work(select, scaled))
    return SiteError(direction, rate, posterior, prevalence, slab, n)


def _one_hot_offsets(builder, library):
    """Whether a library's loss-offset posterior is offset zero with certainty at every site.

    With zero applied loss every covering read is called. Each site's class operator, class law and class
    likelihoods then depend on that site, its incoming gap and the sample alone, not on the window around them.
    """
    return (builder.survivals[library].loss == 0.0
            and builder._offset_widths[library] <= builder.parameters.offsets)


def _span_parts(builder, rows, columns, first, last, windows, cache, cache_lock, map_work):
    """Read-state parts of the class cavity for the ``windows`` (bin, left, right) of one run of panel columns
    [first, last), by library of ``rows``: ("span", rows, transition [L, S, C, C], laws [L, S, C], own [S, L, 4, C])
    over the run's columns, or ("windows", {bin: (rows, transition, laws, own)}) per window.

    Each is what ``share_estimator._parts(..., independent=True)`` computes on the window alone. With one-hot offsets
    a window's parts are the run's parts at its columns, with the identity entering its first site. Otherwise the
    loss-offset chain runs on each window, from tables and split sums built once per run for the rows of one
    covering-depth bin (_span_state). A sample's parts depend on its own counts only: other rows of a call change
    neither them nor the tables' depth range they read.
    """
    spans = {}
    classes = 2 * builder.minor + 3
    sites = columns[first:last]
    for library in np.unique(builder.library[rows]):
        members = rows[builder.library[rows] == library]
        law = builder.survivals[library]
        depth_bin = np.rint(builder.covering[members] / builder.parameters.depth_step).astype(np.int64)
        groups = [np.flatnonzero(depth_bin == value) for value in np.unique(depth_bin)]
        if _one_hot_offsets(builder, library):
            transition = np.empty((len(sites), len(members), classes, classes))
            laws = np.empty((len(sites), len(members), classes))
            own = np.empty((len(members), len(sites), 4, classes))

            def fill(group, members=members, law=law, transition=transition, laws=laws, own=own):
                parts = share_estimator._parts(builder, members[group], sites, law, cache, READ_TABLE_CACHE_BYTES,
                                               cache_lock, independent=True)
                transition[:, group], laws[:, group], own[group] = parts[:3]

            list(map_work(fill, groups))
            spans[library] = ("span", members, transition, laws, own)
            continue
        stored = {}
        for group in groups:
            chosen = members[group]
            tables, (slots, sums), offsets = _span_state(builder, chosen, sites, law, cache, cache_lock)

            def compute(window, chosen=chosen, law=law, tables=tables, slots=slots, sums=sums, offsets=offsets):
                b, left, right = window
                window_sites = columns[left:right]
                keep = ~builder._bypassed(chosen, int(window_sites[0]), int(window_sites[-1]) + 1)
                if not keep.any():
                    return b, None
                split = (np.ascontiguousarray(slots[keep]), sums)
                return b, (chosen[keep], _window_parts(builder, chosen[keep], window_sites, law, tables, split, offsets))

            for b, found in map_work(compute, windows):
                if found is not None:
                    stored.setdefault(b, []).append(found)
        merged = {}
        for b, found in stored.items():
            found_rows = np.concatenate([row for row, _ in found])
            order = np.argsort(found_rows, kind="stable")
            merged[b] = (found_rows[order],
                         np.concatenate([parts[0] for _, parts in found], axis=1)[:, order],
                         np.concatenate([parts[1] for _, parts in found], axis=1)[:, order],
                         np.concatenate([parts[2] for _, parts in found], axis=0)[order])
        spans[library] = ("windows", merged)
    return spans


def _span_state(builder, rows, sites, law, cache, cache_lock):
    """(tables, split sums, offsets) of ``rows`` of one covering-depth bin over ``sites``, as _parts builds them.

    A window inside reads the same tables (keyed by survival bin and covering depth; entries at covering depths
    within the window's range do not depend on the range) and the same split sums: every shallow site's called depth
    plus offset lies within both depth ranges (reads.table_depth).
    """
    offsets = builder._offset_widths[builder.library[rows[0]]]
    parameters = (replace(builder.parameters, offsets=offsets) if offsets > builder.parameters.offsets
                  else builder.parameters)
    first, last = int(sites[0]), int(sites[-1]) + 1
    counts = np.asarray(builder.counts[rows, first:last], dtype=np.int64)
    depth = counts.sum(axis=2)
    gaps = np.diff(builder.positions[first:last], prepend=builder.positions[first]).astype(np.float64)
    tables = reads.build_tables(gaps, law, builder.covering[rows], reads.table_depth(depth, builder.minor, parameters),
                                builder.minor, parameters, cache=cache, cache_bytes=READ_TABLE_CACHE_BYTES,
                                cache_lock=cache_lock)
    kept = np.asarray(sites) - first
    split = reads.split_sums(depth[:, kept], counts[:, kept, 1], builder.error_rate[rows], parameters.offsets, tables)
    return tables, split, offsets


def _window_parts(builder, rows, sites, law, tables, split, offsets):
    """share_estimator._parts(..., independent=True) on one window, reading a span's tables and split sums."""
    adaptive = offsets > builder.parameters.offsets
    parameters = replace(builder.parameters, offsets=offsets) if adaptive else builder.parameters
    first, last = int(sites[0]), int(sites[-1]) + 1
    counts = np.asarray(builder.counts[rows, first:last], dtype=np.int64)
    depth = counts.sum(axis=2)
    gaps = np.diff(builder.positions[first:last], prepend=builder.positions[first]).astype(np.float64)
    covering = builder.covering[rows]
    view = replace(tables, survival_bin=reads.survival_bins(gaps, law, parameters),
                   depth_bin=np.zeros(len(rows), dtype=np.int64),
                   nmax=reads.table_depth(depth, builder.minor, parameters))
    if adaptive:
        posterior, operators, covering_depth = reads.adaptive_offset_operators(depth, covering, law.loss, view,
                                                                               builder.parameters)
    else:
        posterior, operators, covering_depth = reads.offset_operators_fast(depth, covering, law.loss, view)
    local_sites = np.ascontiguousarray(sites - first)
    kept = np.zeros(last - first, dtype=bool)
    kept[local_sites] = True
    transition = operators if kept.all() else reads.compose_operators_fast(operators, kept)
    laws = reads.site_laws_fast(posterior, covering_depth, local_sites, view)
    own = reads.class_likelihoods_fast(counts[:, kept, 0], counts[:, kept, 1], builder.error_rate[rows],
                                       posterior[kept], view, split=split)
    return transition, laws, own


def fit_contig(panels, evidence, config, genetic_map, builder, *, epsilon, share, eligible, support,
               batch_samples, short_errors=None, previous_direction=None, previous_rate=None, map_work=map,
               gather=emissions.gather_sites):
    """Fit directional rates and retain supported count cells from held named paths.

    The directional fit uses the previous round's error, share, and flank rates.
    The count step reuses those cavities and evaluates the newly fitted central rates.
    """
    p9 = share_estimator
    fitted = np.array([law.status == "fitted" for law in builder.survivals])
    share = np.asarray(share)
    # The preceding P9 gather encodes a right-censored MLE at the exact grid ceiling.
    uncensored = share != p9.SHARE_GRID[-1]
    eligible = eligible & p9.short_read_rows(builder) & fitted[builder.library] & ~builder.corrected & support
    rows = np.flatnonzero(eligible)
    if not len(rows):
        return fit_mixture((), len(builder.positions), config), {}
    anchors = builder.error_rate
    errors = anchors if short_errors is None else np.where(np.isfinite(short_errors), short_errors, anchors)
    rates = np.asarray(config.share_site_error_rates)
    ref = replace(config, snps_per_bin=config.reference_snps_per_bin)
    cache, cache_lock = {}, Lock()
    blocks = []
    count_panels = []

    for panel in panels:
        states, bins = p9.decoding_grid(panel, ref)
        if bins.n_bins == 0:
            continue
        columns = np.asarray(panel.site_indices())[states.site_indices]
        alleles = states.alt_probability()
        alt_rows = np.vstack((alleles, states.background_frequency))
        capable = np.zeros(states.n_states, dtype=np.int64)
        tracks = fidelity.track_states(capable)
        theta = switch_probabilities(edge_morgans(bins.centers, genetic_map), config.initial_switch_rate, len(capable))
        paths = np.empty((len(rows), 2, bins.n_bins), dtype=np.int64)
        gl_rows = np.empty((len(rows), len(columns), 3))
        observed = np.empty((len(rows), len(columns)), dtype=bool)
        redraw = np.empty((len(rows), len(columns)))
        # Bound the reference decode by its label-pair and position axes.
        decode_batch = builder.batch_samples(columns, len(alt_rows), bins.n_bins, False, batch_samples)
        for first in range(0, len(rows), decode_batch):
            batch = rows[first:first + decode_batch]
            source = slice(int(batch[0]), int(batch[-1]) + 1)
            gl, flags = gather(evidence.likelihoods, evidence.observed, columns, source)
            local = batch - source.start
            gl, flags = gl[local], flags[local]
            background = background_likelihoods(gl, gather_laws(builder.cohort, columns, batch))
            mixed = emissions.mix_window(gl, background, epsilon, builder.allele_misread)
            redraw[first:first + len(batch)] = background
            raw = emissions.binned_emissions(
                mixed, flags, alleles, states.background_frequency,
                bins.starts, bins.stops, log_floor=config.emission_log_floor,
            )
            # The fidelity rates are unused with all labels incapable and must be interior.
            paths[first:first + len(batch)] = fidelity.viterbi_track_states(
                raw, tracks, capable, theta, 0.25, 0.25, tie=config.viterbi_tie,
            )
            gl_rows[first:first + len(batch)] = gl
            observed[first:first + len(batch)] = flags

        bin_ids = np.repeat(np.arange(bins.n_bins), bins.stops - bins.starts)
        called = np.vstack((states.named_alleles, np.full(len(columns), -1, dtype=np.int8)))
        flank = config.share_flank_windows
        cavities = np.zeros((len(rows), len(columns), 6))
        count_panels.append((columns, cavities))

        def score(b, spans, origin):
            start, stop = int(bins.starts[b]), int(bins.stops[b])
            if stop == start:
                return columns[start:stop], np.empty((0, 2, len(rates)))
            left = int(bins.starts[max(b - flank, 0)])
            right = int(bins.stops[min(b + flank, bins.n_bins - 1)])
            lo, hi = start - left, stop - left
            sites = columns[left:right]
            labels = np.ascontiguousarray(alt_rows[:, left:right])
            total = np.zeros((stop - start, 2, len(rates)))
            used = np.zeros(stop - start, dtype=bool)
            span = slice(int(sites[0]), int(sites[-1]) + 1)
            size = builder.batch_samples(sites, len(labels), 1, False, batch_samples)
            for index in range(0, len(rows), size):
                batch = np.arange(index, min(index + size, len(rows)))
                for library in np.unique(builder.library[rows[batch]]):
                    samples = batch[builder.library[rows[batch]] == library]
                    source = rows[samples]
                    use = ~builder._bypassed(source, span.start, span.stop)
                    samples, source = samples[use], source[use]
                    if not len(source):
                        continue
                    law = builder.survivals[library]
                    gl = gl_rows[samples, left:right]
                    seen = observed[samples, left:right]
                    raw_redraw = redraw[samples, left:right]
                    # Positive redraw throughout a window guarantees support of the held path.
                    scalar = (builder.allele_misread == 0.0 and epsilon > 0.0
                              and np.all((raw_redraw > 0.0) | ~seen))
                    if not scalar:
                        resident = spans.get(library, (None,))
                        if resident[0] == "span":
                            _, members, span_transition, span_laws, span_own = resident
                            position = np.searchsorted(members, source)
                            window = slice(left - origin, right - origin)
                            transition = span_transition[window][:, position]
                            transition[0] = np.eye(transition.shape[-1])
                            laws = span_laws[window][:, position]
                            own = span_own[position, window]
                        elif resident[0] == "windows" and b in resident[1]:
                            members, window_transition, window_laws, window_own = resident[1][b]
                            position = np.searchsorted(members, source)
                            transition = window_transition[:, position]
                            laws = window_laws[:, position]
                            own = window_own[position]
                        else:
                            transition, laws, own, _, _ = p9._parts(
                                builder, source, sites, law, cache, READ_TABLE_CACHE_BYTES, cache_lock,
                                independent=True,
                            )
                        directions = (np.full(len(sites), -1, dtype=np.int64) if previous_rate is None
                                      else previous_direction[sites])
                        previous = np.zeros(len(sites)) if previous_rate is None else previous_rate[sites]
                    donor = _share_short_reads.donor_alt(
                        labels, builder.site_donor_weights(sites, labels, source), builder.allele_misread, len(source),
                    )
                    counts = np.asarray(builder.counts[source[:, None], sites], dtype=np.int64)
                    for j, sample in enumerate(samples):
                        path = np.ascontiguousarray(paths[sample][:, bin_ids[left:right]].T)
                        call = called[path, np.arange(left, right)[:, None]]
                        homo = (call[:, 0] >= 0) & (call[:, 0] == call[:, 1])
                        train = uncensored[source[j]]
                        if scalar:
                            named = np.where(homo[lo:hi], call[lo:hi, 0], np.int8(-1))
                            values, cells, usable = _share_short_reads.homozygous_cells(
                                gl[j, lo:hi], seen[j, lo:hi], raw_redraw[j, lo:hi], anchors[source[j]],
                                share[source[j]], float(epsilon), donor[j, lo:hi], counts[j, lo:hi],
                                errors[source[j]], named, rates, train,
                            )
                        else:
                            values, cells, usable = _share_short_reads.held_window(
                                labels, gl[j], seen[j], own[j], np.ascontiguousarray(transition[:, j]),
                                np.ascontiguousarray(laws[:, j]), raw_redraw[j], anchors[source[j]], share[source[j]],
                                float(epsilon), donor[j], counts[j], errors[source[j]], directions, previous, path,
                                homo, rates, lo, hi, builder.allele_misread, train,
                            )
                        cavities[sample, start:stop] = cells
                        if train:
                            total += values
                            used |= usable
            return columns[start:stop][used], total[used]

        # A positive misread or zero redraw makes every window take the class cavity. Its read-state tables and
        # split sums are built once per run of windows instead of once per overlapping window (_span_parts).
        explicit = builder.allele_misread != 0.0 or not epsilon > 0.0
        classes = 2 * builder.minor + 3
        # Per-window parts of libraries with loss offsets hold each site once per overlapping window.
        overlap = 1 if all(_one_hot_offsets(builder, k) for k in np.unique(builder.library[rows])) else 2 * flank + 1
        site_bytes = 8 * classes * (classes + 5) * max(1, len(rows)) * overlap
        run = max(1, int(_SPAN_PARTS_BYTES * bins.n_bins // (site_bytes * len(columns))) - 2 * flank)
        for b0 in range(0, bins.n_bins, run):
            b1 = min(b0 + run, bins.n_bins)
            first = int(bins.starts[max(b0 - flank, 0)])
            last = int(bins.stops[min(b1 - 1 + flank, bins.n_bins - 1)])
            windows = [(b, int(bins.starts[max(b - flank, 0)]), int(bins.stops[min(b + flank, bins.n_bins - 1)]))
                       for b in range(b0, b1) if bins.stops[b] > bins.starts[b]]
            spans = (_span_parts(builder, rows, columns, first, last, windows, cache, cache_lock, map_work)
                     if explicit and windows else {})
            blocks.extend(map_work(lambda b, spans=spans, first=first: score(b, spans, first), range(b0, b1)))
    fit = fit_mixture(blocks, len(builder.positions), config, map_work=map_work)

    def count_cells(index):
        parts = []
        for columns, cavities in count_panels:
            cells = cavities[index]
            called = cells[:, 3] + cells[:, 4] > 0
            selected = columns[called]
            rate = fit.rate[selected]
            direction = fit.direction[selected]
            parts.append(np.column_stack((cells[called], (direction == 0) * rate, (direction == 1) * rate)))
        return int(rows[index]), np.concatenate(parts) if parts else np.empty((0, 8))

    return fit, {row: cells for row, cells in map_work(count_cells, range(len(rows))) if len(cells)}


def _dense_rates(positions, payload):
    if payload is None:
        return None, None
    columns = np.searchsorted(positions, payload["position"])
    direction = np.full(len(positions), -1, dtype=np.int64)
    rate = np.zeros(len(positions))
    direction[columns] = payload["direction"] // 2
    rate[columns] = payload["rate"]
    return direction, rate


def prepare_round(panels, evidence, config, genetic_map, *, epsilon, emission_builder, batch_samples, share, baseline,
                  eligible, short_errors=None, map_work=map, gather=emissions.gather_sites, previous_site_payload=None):
    """Return the site slab and the per-sample cells for the run-wide count update."""
    positions = emission_builder.positions
    direction, rate = _dense_rates(positions, previous_site_payload)
    fit, cells = fit_contig(
        panels, evidence, config, genetic_map, emission_builder, epsilon=epsilon, share=share, eligible=eligible,
        support=np.asarray(baseline["sample_windows"]) > 0, batch_samples=batch_samples, map_work=map_work,
        short_errors=short_errors, previous_direction=direction, previous_rate=rate, gather=gather,
    )
    return fit.payload(positions), cells, emission_builder.error_rate


def score_round(panels, evidence, config, genetic_map, *, epsilon, emission_builder, batch_samples, baseline,
                short_errors, site_payload, map_work=map, gather=emissions.gather_sites, profile_shares=None, retain_parts=None):
    """Evaluate P9 at the fitted errors and selected directional rates."""
    direction, rate = _dense_rates(emission_builder.positions, site_payload)
    return share_estimator.score_contig(
        panels, evidence, config, genetic_map, epsilon=epsilon, emission_builder=emission_builder,
        batch_samples=batch_samples, map_windows=map_work, site_direction=direction, site_rate=rate,
        baseline=baseline, profile_shares=profile_shares, short_errors=short_errors, gather=gather,
        retain_parts=retain_parts,
    )


def fit_count(blocks, anchors, previous_error, previous_share, config):
    """Compare two bounded held-path count fits for one sample."""
    anchors = np.asarray(anchors)
    initial_error = float(previous_error) if np.isfinite(previous_error) else float(anchors.mean())
    anchor = np.repeat(anchors, [len(block) for block in blocks])
    constant, ref_w, alt_w, ref, alt, donor, ref_rate, alt_rate = np.concatenate(blocks).T
    with np.errstate(divide="ignore"):
        constant = np.log(constant)
        ref_w = np.log(ref_w) - (ref * np.log1p(-anchor) + alt * np.log(anchor))
        alt_w = np.log(alt_w) - (alt * np.log1p(-anchor) + ref * np.log(anchor))
    scales = np.array([0.001, 0.01])
    # The optimizer supplies NumPy vectors. Use the scalar kernel's formula
    # directly here so the optimizer does not compile array overloads.
    wrong_probability = _share_short_reads.wrong_probability.py_func

    def likelihood(values):
        error, share = values * scales
        own_ref, own_alt = error + ref_rate, error + alt_rate
        p_ref = wrong_probability(error, ref_rate, share, donor)
        p_alt = wrong_probability(error, alt_rate, share, 1.0 - donor)
        ref_term = ref_w + ref * np.log1p(-p_ref) + alt * np.log(p_ref)
        alt_term = alt_w + alt * np.log1p(-p_alt) + ref * np.log(p_alt)
        total = np.logaddexp(constant, np.logaddexp(ref_term, alt_term))
        ref_mass = np.exp(ref_term - total)
        alt_mass = np.exp(alt_term - total)
        score_ref = ref_mass * (alt / p_ref - ref / (1.0 - p_ref))
        score_alt = alt_mass * (ref / p_alt - alt / (1.0 - p_alt))
        gradient = np.array([(1.0 - share) * (score_ref + score_alt).sum(),
                             (score_ref * (donor - own_ref) + score_alt * (1.0 - donor - own_alt)).sum()])
        return -total.sum(), -gradient * scales, (ref_mass + alt_mass) @ (ref + alt) * (1.0 - share)

    def objective(values):
        value, gradient, _ = likelihood(values)
        return value, gradient

    bounds = [(config.share_site_error_e0_floor / scales[0], config.share_site_error_e0_ceiling / scales[0]),
              (0.0, share_estimator.SHARE_GRID[-1] / scales[1])]
    options = {"ftol": 1e-15, "gtol": 1e-8, "maxls": 50, "maxiter": 120}
    initial = np.array([initial_error, previous_share]) / scales
    lower, upper = np.asarray(bounds).T

    def projected_gradient(values):
        feasible = np.clip(values, lower, upper)
        _, gradient = objective(feasible)
        return values - np.clip(feasible - gradient, lower, upper)

    other_start = np.array([2e-5, 0.012 if previous_share < 0.006 else 0.0]) / scales
    fits = sorted(
        (minimize(objective, start, method="L-BFGS-B", jac=True, bounds=bounds, options=options)
         for start in (initial, other_start)),
        key=lambda fit: fit.fun,
    )
    best_value = fits[0].fun
    # The held-path score is a sum of log ratios. Its total can be near zero even when
    # the read terms that cancel are large. Scale the roundoff comparison by the read
    # exposure as well as the score. The projected-gradient requirement still applies.
    score_scale = max(1.0, abs(best_value))
    roundoff = 32 * np.finfo(float).eps
    value_tolerance = roundoff * score_scale
    count_tolerance = roundoff * max(score_scale, float(ref.sum() + alt.sum()))
    kkt_tolerance = 1e-5
    def polish_projected(values):
        solution = root(projected_gradient, values, options={"xtol": 1e-12, "maxfev": 24})
        return np.clip(solution.x, lower, upper)

    def polish_free(values):
        # The projected residual clips steep gradients near a bound. Solve the
        # raw score equations on the free coordinates if that solve stalls.
        _, gradient = objective(values)
        fixed = ((values == lower) & (gradient >= 0)) | ((values == upper) & (gradient <= 0))
        free = ~fixed
        if not free.any():
            return values
        trial = values.copy()
        low, high = lower[free], upper[free]

        def free_gradient(active):
            trial[free] = np.clip(active, low, high)
            return objective(trial)[1][free]

        solution = root(free_gradient, values[free], options={"xtol": 1e-12, "maxfev": 24, "eps": 1e-8})
        trial[free] = np.clip(solution.x, low, high)
        return trial

    def verified():
        # A small objective change can stop L-BFGS-B before stationarity.
        fallback = None
        for polish in (polish_projected, polish_free):
            for fit in fits:
                values = fit.x
                if np.linalg.norm(projected_gradient(values), ord=np.inf) > kkt_tolerance:
                    values = polish(values)
                value, gradient, exposure = likelihood(values)
                residual = values - np.clip(values - gradient, lower, upper)
                if np.linalg.norm(residual, ord=np.inf) <= kkt_tolerance:
                    if value <= best_value + value_tolerance:
                        return fit, values, exposure
                    if fallback is None and value <= best_value + count_tolerance:
                        fallback = fit, values, exposure
        if fallback is not None:
            return fallback
        raise RuntimeError("held-path short-read count fit could not verify the best likelihood from both starts")

    fit, values, exposure = verified()
    error, share = map(float, values * scales)
    at_floor = bool(values[0] == lower[0])
    if at_floor:
        error = config.share_site_error_e0_floor
    elif values[0] == upper[0]:
        error = config.share_site_error_e0_ceiling
    return dict(own_error=error, count_share=share, own_read_exposure=float(exposure),
                at_floor=at_floor, iterations=fit.nit)


def shares(profile, *, map_work=map):
    """Operational pooled and separate P9 maximum-likelihood shares for the next site fit."""
    _, _, mle, pooled = share_libraries.eligible_pool(
        profile["grid"], profile["shares"], np.asarray(profile["samples"]), map_work=map_work,
    )
    return pooled, tuple(map(float, mle))


def jackknife(shards, profile, *, map_work=map):
    """Delete one contig and refit the operational pool and every library MLE."""
    total = np.asarray(profile["samples"])

    def leave_one(shard):
        values = total - np.asarray(shard["rows"]) if shard["supported"] else total
        _, _, mle, pooled = share_libraries.eligible_pool(profile["grid"], profile["shares"], values)
        return np.r_[pooled, mle]

    fits = np.asarray(list(map_work(leave_one, shards)))
    if len(fits) < 2:
        return np.zeros(total.shape[1] + 1)
    return np.sqrt((len(fits) - 1) * np.mean((fits - fits.mean(axis=0)) ** 2, axis=0))


def share_updates(previous, current):
    """Absolute pooled and separate share updates on the unchanged sample axis."""
    return np.abs(np.r_[current[0], current[1]] - np.r_[previous[0], previous[1]])


def changes(previous, current):
    """Absolute update of the pooled and largest separate share."""
    delta = share_updates(previous, current)
    return float(delta[0]), float(delta[1:].max(initial=0.0))


def unsettled(previous, current, se, fraction):
    """bool[libraries]: the libraries whose share update is not below ``fraction`` of its delete-one-contig jackknife
    SE floored at the pooled share's (a zero update always settles). The floor is a pragmatic numerical tolerance for
    degenerate jackknife fits: a library whose deleted-contig replicates all agree (a zero or rounding-level SE, e.g. an
    estimate pinned at zero) would otherwise need a bit-identical value, which rounding-level drift between rounds never
    reaches. It can also loosen the test for a precisely estimated library in a cohort whose pooled share is less
    certain. With one analysed contig every SE is zero and equality is required."""
    delta = share_updates(previous, current)[1:]
    se = np.asarray(se, dtype=np.float64)
    scale = np.maximum(se[1:], se[0])
    return ~((delta == 0.0) | (delta < fraction * scale))


def settled(previous, current, se, fraction):
    """Check one round's pooled and per-library share updates against their uncertainty: the pooled share must move
    by less than ``fraction`` of its jackknife SE (unchanged at zero SE), and no library may be unsettled."""
    delta0 = abs(float(current[0]) - float(previous[0]))
    pooled = bool(delta0 == 0.0 or delta0 < fraction * float(np.asarray(se, dtype=np.float64)[0]))
    return pooled and not bool(unsettled(previous, current, se, fraction).any())


def censored(shares):
    """bool[libraries]: shares at the P9 grid ceiling, a right-censored MLE that the site fit keeps out of training."""
    return np.asarray(shares, dtype=np.float64) == share_estimator.SHARE_GRID[-1]


def fixed_point(previous, current, se, fraction, same_selection):
    """Stopping test of the joint fit, applied to a round whose site fit entered with fresh shares for every library:
    the round selected the same sites as the round before, its shares are settled, and no library crossed the grid
    ceiling (which changes the next site fit's training set however small the move). It certifies the shares, the site
    membership and the training set; the rates and own errors are not tested."""
    return bool(same_selection and settled(previous, current, se, fraction)
                and np.array_equal(censored(previous[1]), censored(current[1])))


# Cycles (4.25). Hard site selection can make the iteration cycle: a site's own correction can move a share enough to
# drop the site, and the share then moves back and readmits it. The realistic TroMau simulation alternated between two
# selections for 27 rounds; from the second lap on, its shares recurred exactly, its selected rates to 1.5e-12 and its
# own errors to 1.1e-13 (floating-point level). A cycle is declared only on a recurrence of every input the next round
# reads at that precision, over two laps of full rounds: a state drifting more slowly than this would need of the
# order of 1e5 to 1e7 rounds (selected rates near 0.03, own errors near 0.001) to move any of them by 1e-5.
RECURRENCE_RTOL = 1e-9      # relative tolerance on shares, selected rates and own errors (floating-point level)
RECURRENCE_ATOL = 1e-12     # absolute floor of that tolerance
CYCLE_MAX_PERIOD = 4        # longest cycle tested; a suspected period-p cycle asks for 2p full rounds


def recurs(earlier, current):
    """The round ``current`` reproduces every input the next round reads from the round ``earlier``: the same selection
    identity and censoring, and equal shares (pooled and per library), selected rates and own errors within
    RECURRENCE_RTOL and RECURRENCE_ATOL. Each round is a mapping with ``selection``, ``shares`` (pooled, libraries),
    ``rates`` (the selected sites' rates in selection order) and ``errors`` (the fitted own errors, NaN without a fit)."""
    if earlier["selection"] != current["selection"]:
        return False
    if not np.array_equal(censored(earlier["shares"][1]), censored(current["shares"][1])):
        return False
    pairs = ((np.r_[earlier["shares"][0], earlier["shares"][1]], np.r_[current["shares"][0], current["shares"][1]]),
             (earlier["rates"], current["rates"]), (earlier["errors"], current["errors"]))
    return all(np.shape(a) == np.shape(b)
               and np.allclose(a, b, rtol=RECURRENCE_RTOL, atol=RECURRENCE_ATOL, equal_nan=True) for a, b in pairs)


def suspected_period(rounds):
    """Smallest period p (2 <= p <= CYCLE_MAX_PERIOD) at which the current round recurs the round p back, any round
    type; 0 if none or if it also recurs the round before (a fixed point). A suspicion only schedules verification (2p
    full rounds), never a stop."""
    if len(rounds) >= 2 and "rates" in rounds[-2] and recurs(rounds[-2], rounds[-1]):
        return 0
    for period in range(2, min(CYCLE_MAX_PERIOD, len(rounds) - 1) + 1):
        if "rates" in rounds[-1 - period] and recurs(rounds[-1 - period], rounds[-1]):
            return period
    return 0


def cycle_period(rounds):
    """Period p of a recurring cycle, or 0: the last 2p rounds are full, and each of the last p rounds recurs the round p
    before it (within RECURRENCE_RTOL / ATOL), so two laps of full rounds read the same inputs. This is an observed
    recurrence at floating-point precision, not a proof that no fixed point exists. A round that recurs the round before
    it is a fixed point (period 1), not a cycle."""
    if len(rounds) >= 2 and "rates" in rounds[-2] and recurs(rounds[-2], rounds[-1]):
        return 0
    for period in range(2, CYCLE_MAX_PERIOD + 1):
        window = rounds[-2 * period:]
        if len(window) < 2 * period or any(row["sparse_libraries"] or "rates" not in row for row in window):
            return 0
        if all(recurs(rounds[-1 - back - period], rounds[-1 - back]) for back in range(period)):
            return period
    return 0


# Sparse rounds (4.25). Once the shares of most libraries have settled, a hard site selection and the few libraries
# still moving can feed each other for many rounds, one site at a time (the zero-truth artefact replay moved one
# library 1.5e-5, 1.3e-5, 1.1e-5, 0.9e-5 in successive rounds while one site was admitted per round). A sparse round
# refits every site and count as usual but rescores in P9 only the unsettled libraries, keeping the others' last P9
# rows, on the heuristic that a library whose last update was below its tolerance moves little at the next site state
# (not a bound: a carried library can move by more). A sparse round is therefore an approximation of the plain round:
# before any full round follows a sparse one, every carried library is rescored at the sparse round's site state, so
# each full round's site fit enters with fresh shares for every library, and only a full round can stop. The run can
# still end on a different fixed point from the plain iteration's where sites sit near the selection threshold.
SPARSE_LIBRARY_FRACTION = 0.1   # sparse only when at most this share of the libraries (at least one) is unsettled
SPARSE_ROUND_LIMIT = 20         # sparse rounds per run, beside the full-round cap (share_site_error_rounds)
