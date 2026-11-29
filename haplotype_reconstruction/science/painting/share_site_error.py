"""Short-read directional site error: the count cells of held named paths and the contig site mixture."""

from dataclasses import dataclass, replace
from threading import Lock

import numpy as np

from ..shared import reads
from ..shared.cohort import gather_laws
from ..shared.observation import background_likelihoods
from . import _share_short_reads, emissions, fidelity, share_estimator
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


def dense_rates(positions, payload):
    """A contig's site fit (SiteError.payload) on its position axis: (direction, -1 for none; rate, 0 for none), or
    (None, None) without a fit."""
    if payload is None:
        return None, None
    columns = np.searchsorted(positions, payload["position"])
    direction = np.full(len(positions), -1, dtype=np.int64)
    rate = np.zeros(len(positions))
    direction[columns] = np.asarray(payload["direction"]) // 2
    rate[columns] = payload["rate"]
    return direction, rate


def count_cells(panels, evidence, config, genetic_map, builder, *, epsilon, eligible, batch_samples,
                scored_bins=None, map_work=map, gather=emissions.gather_sites):
    """Count cells of the contig's short-read libraries, from their held named paths.

    The reference-grid decode supplies each library's named path. A cell is one (library, site) with called reads on
    a scored bin: the normalised weights of the outlier redraw and of the held REF and ALT homozygotes (the cavity of
    the bin's flanked window at share zero, the evidence own errors and no site rates), the REF and ALT read counts
    and the foreign ALT probability. ``scored_bins`` bounds the contig's scored reference bins
    (share_estimator.panel_runs); None scores every bin.

    Returns ({sample row: float64[cells, 7]}, positions): a cell's seventh column indexes ``positions``, the
    positions of the sites that have a cell.
    """
    p9 = share_estimator
    fitted = np.array([law.status == "fitted" for law in builder.survivals])
    eligible = eligible & p9.short_read_rows(builder) & fitted[builder.library] & ~builder.corrected
    rows = np.flatnonzero(eligible)
    if not len(rows):
        return {}, builder.positions[:0]
    anchors = builder.error_rate
    rates = np.asarray(config.share_site_error_rates)
    ref = replace(config, snps_per_bin=config.reference_snps_per_bin)
    cache, cache_lock = {}, Lock()
    grids = [p9.decoding_grid(panel, ref) for panel in panels]
    runs = p9.panel_runs([bins.n_bins for _, bins in grids], scored_bins)
    count_panels = []

    for panel, (states, bins), scored in zip(panels, grids, runs, strict=True):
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
                return
            left = int(bins.starts[max(b - flank, 0)])
            right = int(bins.stops[min(b + flank, bins.n_bins - 1)])
            lo, hi = start - left, stop - left
            sites = columns[left:right]
            labels = np.ascontiguousarray(alt_rows[:, left:right])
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
                        directions = np.full(len(sites), -1, dtype=np.int64)
                        previous = np.zeros(len(sites))
                    donor = _share_short_reads.donor_alt(
                        labels, builder.site_donor_weights(sites, labels, source), builder.allele_misread, len(source),
                    )
                    counts = np.asarray(builder.counts[source[:, None], sites], dtype=np.int64)
                    for j, sample in enumerate(samples):
                        path = np.ascontiguousarray(paths[sample][:, bin_ids[left:right]].T)
                        call = called[path, np.arange(left, right)[:, None]]
                        homo = (call[:, 0] >= 0) & (call[:, 0] == call[:, 1])
                        # The kernels' directional likelihood ratios are not requested (their last argument): the
                        # run-level fit computes them from the cells at the current own errors and shares.
                        if scalar:
                            named = np.where(homo[lo:hi], call[lo:hi, 0], np.int8(-1))
                            _, cells, _ = _share_short_reads.homozygous_cells(
                                gl[j, lo:hi], seen[j, lo:hi], raw_redraw[j, lo:hi], anchors[source[j]],
                                0.0, float(epsilon), donor[j, lo:hi], counts[j, lo:hi],
                                anchors[source[j]], named, rates, False,
                            )
                        else:
                            _, cells, _ = _share_short_reads.held_window(
                                labels, gl[j], seen[j], own[j], np.ascontiguousarray(transition[:, j]),
                                np.ascontiguousarray(laws[:, j]), raw_redraw[j], anchors[source[j]], 0.0,
                                float(epsilon), donor[j], counts[j], anchors[source[j]], directions, previous, path,
                                homo, rates, lo, hi, builder.allele_misread, False,
                            )
                        cavities[sample, start:stop] = cells

        # A positive misread or zero redraw makes every window take the class cavity. Its read-state tables and
        # split sums are built once per run of windows instead of once per overlapping window (_span_parts).
        explicit = builder.allele_misread != 0.0 or not epsilon > 0.0
        classes = 2 * builder.minor + 3
        # Per-window parts of libraries with loss offsets hold each site once per overlapping window.
        overlap = 1 if all(_one_hot_offsets(builder, k) for k in np.unique(builder.library[rows])) else 2 * flank + 1
        site_bytes = 8 * classes * (classes + 5) * max(1, len(rows)) * overlap
        run = max(1, int(_SPAN_PARTS_BYTES * bins.n_bins // (site_bytes * len(columns))) - 2 * flank)
        # A scored run is cut where its span tables would exceed their memory bound.
        for b0, b1 in ((b0, min(b0 + run, stop)) for start, stop in scored for b0 in range(start, stop, run)):
            first = int(bins.starts[max(b0 - flank, 0)])
            last = int(bins.stops[min(b1 - 1 + flank, bins.n_bins - 1)])
            windows = [(b, int(bins.starts[max(b - flank, 0)]), int(bins.stops[min(b + flank, bins.n_bins - 1)]))
                       for b in range(b0, b1) if bins.stops[b] > bins.starts[b]]
            spans = (_span_parts(builder, rows, columns, first, last, windows, cache, cache_lock, map_work)
                     if explicit and windows else {})
            list(map_work(lambda b, spans=spans, first=first: score(b, spans, first), range(b0, b1)))

    def sample_cells(index):
        parts = []
        for columns, cavities in count_panels:
            cells = cavities[index]
            called = cells[:, 3] + cells[:, 4] > 0
            parts.append(np.column_stack((cells[called], columns[called].astype(np.float64))))
        return int(rows[index]), np.concatenate(parts) if parts else np.empty((0, 7))

    blocks = {row: cells for row, cells in map_work(sample_cells, range(len(rows))) if len(cells)}
    if not blocks:
        return {}, builder.positions[:0]
    # Integer-valued by construction (column indices stored as float64).
    used = np.unique(np.concatenate([block[:, 6] for block in blocks.values()])).astype(np.int64)
    for block in blocks.values():
        block[:, 6] = np.searchsorted(used, block[:, 6].astype(np.int64))
    return blocks, builder.positions[used]
