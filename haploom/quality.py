"""Analysis of one committed chromosome under the shared node grant.

Only summaries and fitted laws persist. Decode bounded marker tiles to
compute their probabilities. Sharing and library screens require complete
sample rows and use the same checkpoint in the other direction.
"""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import replace
from itertools import islice

import numpy as np

from . import library_overlap as overlap, records
from .emissions import fit_read_tiles, sparse_bound, sparse_workspace
from .evidence import Assessment, clean_weights, discovery_support, export_counts, site_support
from .read_dependence import _edges, finish_dependence, read_margins, read_moments
from .observation_law import marker_incidence
from .resources import _Replies
from .sample_quality import fit_library, merge_sites, private_sites, reported_segments, summarize_samples
from .site_quality import (
    _CALIBRATION_SITES,
    expected_carriers,
    fit_sites,
    inactive_screen,
    recount,
    classification_error,
    site_statistics,
    survey,
)
from .variants import depth_totals


def _slices(length, width):
    for first in range(0, length, width):
        yield slice(first, min(length, first + width))


def _map_bounded(pool, fn, items, slots, client, *, report=False):
    """Supervise every admitted item. Work awaiting a slot has no deadline.

    Observe failures immediately and return successes in input order.
    Only progress on the running item can renew its own deadline. The
    owner forwards that progress to the controller on the same pipe as
    every other request, without concurrent sends from worker threads.
    """
    items = list(items)
    if not items:
        return []
    width = min(slots, len(items))
    own = pool is None
    if own:
        pool = ThreadPoolExecutor(width)
    replies = _Replies(client, timed=True, name="quality")
    pending = {}
    results = [None] * len(items)
    next_item = 0
    try:
        while pending or next_item < len(items):
            while next_item < len(items) and len(pending) < width:
                task = replies.submit(pool, fn, items[next_item], report=report)
                pending[task] = next_item
                next_item += 1
            finished = replies.receive()
            results[pending.pop(finished)] = finished.result()
            client.progress()
        return results
    except BaseException as error:
        replies.drain(pending, error)
        raise
    finally:
        if own:
            pool.shutdown(wait=not pending, cancel_futures=True)


def _solvers(client, pool, fn, specs, scratch, parts):
    """Share a bounded helper team across optimizers, including the first.

    Each extra optimizer owns all of its term storage. A helper writes
    just a slice of it and needs one private prefix table. Never wait
    for a nested task in the same pool that is running its owner.
    """
    with client.expand(len(specs), scratch) as fits, client.expand(
            1 + fits*(parts-1), 2 << 20) as team:
        helpers = ThreadPoolExecutor(team-1) if team > 1 else None

        def run(spec, advance):
            def evaluate(score, spans):
                if helpers is None:
                    for span in spans:
                        score(span)
                else:
                    replies = []
                    # This supervised fit owns the helpers, including
                    # on failure. Keep its lease until all slices stop.
                    try:
                        replies.extend(helpers.submit(score, row) for row in spans[1:])
                        score(spans[0])
                        for reply in replies:
                            reply.result()
                    except BaseException:
                        for reply in replies:
                            reply.cancel()
                        wait([reply for reply in replies if not reply.cancelled()])
                        raise
                advance()
            return fn(spec, evaluate)

        try:
            return _map_bounded(pool, run, specs, fits, client, report=True)
        finally:
            if helpers is not None:
                helpers.shutdown(wait=False, cancel_futures=True)


def switches(quality):
    """Resolve public settings after simulation defaults have been frozen."""
    unknown = quality.keys() - {"site_filter", "sample_filter", "read_calibration"}
    if unknown:
        raise ValueError(f"unknown quality settings {sorted(unknown)}")
    use = {}
    for key in ("site_filter", "sample_filter"):
        value = quality.get(key, "auto")
        if value not in ("auto", "on", "off"):
            raise ValueError(f"{key} must be auto, on or off")
        use[key] = value != "off"
    calibrate = quality.get("read_calibration", True)
    if not isinstance(calibrate, bool):
        raise ValueError("read_calibration must be true or false")
    return dict(use, read_calibration=calibrate)


def kernel_tasks():
    """One single-threaded kernel per active worker."""
    return ("library-pairs", "library-balance",
            "read-margins", "read-moments", "neighbor-weights", "dosage-frequencies", "marker-mixture",
            "read-emissions", "read-gradient", "read-index", "read-predict", "sample-em")


def _dependence(reader, bp, passing, rows, client, calibrate):
    """Compute sample offsets, site totals and distance curves on one raw axis."""
    n = len(reader.samples)
    means = np.empty(n)
    depth = np.zeros(len(bp), np.int64)
    exposure = np.zeros(len(bp))
    extra = 0

    def margins(span, ad):
        return read_margins(ad, passing), sparse_workspace(ad, passing) if calibrate else 0

    for span, ((m, d, e), space) in rows(margins):
        extra += space
        means[span] = m
        depth += d
        exposure += e

    def moments(span, ad):
        return read_moments(bp, ad, passing, means[span], depth, exposure)

    packets = [part for _, part in rows(moments)]
    with client.setup():
        return finish_dependence(packets), extra


def _screen(reader, bp, tiles, rows, options, client):
    """Observe r1–4 before sharing and private QC. Only r5 depends on clean weights."""
    n = len(reader.samples)
    if options["site_filter"] and len(bp):
        totals = np.zeros((n, 2), np.int64)
        stats = np.empty((len(bp), 18))
        for span, (part, moments) in tiles(lambda span, ad: survey(ad)):
            totals += part
            stats[span, 9:] = moments
        with client.setup():
            error = classification_error(stats[:, 9:])
        for span, values in tiles(lambda span, ad: site_statistics(ad, totals, error)):
            stats[span, :9] = values
        with client.setup():
            site = fit_sites(stats, classifier_error=error)
        del stats
    else:
        site = inactive_screen(len(bp), enabled=options["site_filter"])
    passing = site.passing
    sharing, extra = None, 0
    if len(bp):
        sharing, extra = _dependence(reader, bp, passing, rows, client, options["read_calibration"])
    libraries = None
    if options["sample_filter"] and site.applied:
        def summarize(span, ad):
            return private_sites(ad, passing[span], error=site.error)

        private = merge_sites((part for _, part in tiles(summarize)), finalize=client.setup)

        def assess(span, ad):
            return [fit_library(row, bp, private, row=k, error=site.error,
                                balance=site.balance, sharing=sharing)
                    for k, row in enumerate(ad, span.start)]

        reports = [report for _, group in rows(assess, sample=True) for report in group]
        with client.setup():
            libraries = summarize_samples(reports, error=site.error, balance=site.balance, sites=private)
        if np.any(libraries.clean_weight < 1):
            carriers = np.empty(len(bp))
            for span, part in tiles(lambda span, ad: expected_carriers(ad, libraries.clean_weight, error)):
                carriers[span] = part
            with client.setup():
                site = recount(site, carriers)
    return site, libraries, sharing, extra


def _width(samples, room):
    """Prefer whole checkpoint tiles and narrow them under pressure."""
    return min(records._COLS, max(1, (room - (2 << 20)) // (384 * samples)))


def _height(length, samples, room, sample):
    scratch = _row_bytes(length, 0, sample)
    return min(records._ROWS, samples, max(1, (room - scratch) // max(8 * length, 1)))


def _tiles(pool, client, fn, items, scratch, *, owned=False):
    """Borrow a new team for each bounded wave of independent tiles.

    Items contain only axis slices. Decode a tile after admission, then
    consume its output in order while the same grant is held. The read
    calibration already holds its first tile in the outer fit lease.
    """
    items = iter(items)
    while batch := list(islice(items, client.maximum)):
        first = 0
        while first < len(batch):
            width = len(batch)-first
            lease = (client.expand(width, scratch) if owned else
                     client.setup(width, workspace=scratch, extra_slot_bytes=scratch))
            with lease as slots:
                stop = first + slots
                yield from _map_bounded(pool, fn, batch[first:stop], slots, client)
                first = stop


def _marker_batches(pool, client, work, n, count, width):
    scratch = (2 << 20) + 384 * n * min(count, width)
    return _tiles(pool, client, work, _slices(count, width), scratch)


def _row_bytes(length, height, sample):
    # The private-library fit holds up to 4096 simultaneous depth/rate
    # pairs, each with 17 cuts and 18 probability bins. Include both
    # CDFs, the mixtures and KL scratch (8.27 MB measured at L=2048).
    return (2 << 20) + 192 * length + (16 << 20 if sample else 0) + 8 * height * length


def _work(reader, bp, pool, client):
    """Use one grant for all orientations of the same checkpoint."""
    n, length = len(reader.samples), len(bp)
    room = client.limit - client.held
    width = _width(n, room)

    def tiles(fn, kept=None):
        def load(span):
            at = span if kept is None else kept[span]
            return span, fn(span, reader.read("ad", sites=at))

        count = length if kept is None else len(kept)
        return _marker_batches(pool, client, load, n, count, width)

    def rows(fn, *, sample=False):
        # Decode an aligned row group once. Column stripes write disjoint
        # areas. After the barrier, split its read-only rows across workers.
        scratch = _row_bytes(length, 0, sample)
        height = _height(length, n, room, sample)

        def group_jobs(group, slots):
            size = group.stop - group.start
            data = np.empty((size, length, 2), np.int32)

            def decode(part):
                data[:, part] = reader.read("ad", samples=group, sites=part)

            _map_bounded(pool, decode, _slices(length, records._COLS), slots, client)
            data.flags.writeable = False

            def work(part):
                span = slice(group.start + part.start, group.start + part.stop)
                return span, fn(span, data[part])

            # A long chromosome still reports progress with one slot.
            batch = min((size+slots-1)//slots, max(1, records._ROWS * records._COLS // max(1, length)))
            # Margins return chromosome-sized arrays. Consume each wave
            # before computing another one under the same reservation.
            todo = iter(_slices(size, batch))
            while wave := list(islice(todo, slots)):
                yield from _map_bounded(pool, work, wave, slots, client)

        for group in _slices(n, height):
            size = group.stop - group.start
            with client.setup(size, workspace=scratch + 8*length*size, extra_slot_bytes=scratch) as slots:
                yield from group_jobs(group, slots)
    return tiles, rows, width


def evidence_tiles(fit, reader, client, pool):
    """Use the same fit, orientation and working set as the support calculation."""
    n = len(reader.samples)
    width = _width(n, min(client.room_after_drain(), client.limit - client.held))

    def work(span):
        return fit.tile(reader, span.start, span.stop)

    yield from _marker_batches(pool, client, work, n, len(fit.kept), width)


# Thirteen directional summaries per unordered pair, law and held
# window (4992 bytes for eight laws), plus covariance and deleted sums.
_SIGN_SCRATCH = 8192


def _sign_windows(length, span):
    # One aggregate and one per held occupied stretch. Fold width is
    # at least a megabase unless the entire span fits four stretches.
    return 1 + min(length, max(4, 1 + span // 1_000_000))


def resident(samples, length, span):
    """Charge the saved summaries and assay metadata, excluding fit workspace."""
    # Eight laws × six signed pairs, plus the physical window index.
    return 224 * length + 512 * _sign_windows(length, span) + samples * (8192 + 512 * len(_edges(span)))


def workspace(samples, length, span, room, options, deep_cells):
    """Index and map are separate. Account for each phase's largest buffer."""
    retained = resident(samples, length, span)
    if options is None:
        return retained, (2 << 20) + 384 * samples * min(1, length), 0
    # Row moments, deleted estimates and the dense read histogram.
    retained += 192 * length + samples * (24576 + 1088 * len(_edges(span)) + 8*min(length, overlap._PROBES))
    room -= retained
    sample = options["sample_filter"] and options["site_filter"] and length >= _CALIBRATION_SITES
    width = _width(samples, room)
    marker = (2 << 20) + 384 * samples * min(width, length)
    row = _row_bytes(length, _height(length, samples, room, sample), sample)
    # Only deep cells can add sparse keys. Calibration later measures
    # distinct pairs after filtering, so this is an admission bound.
    peak = ((2 << 20) + sparse_bound(deep_cells) + 384 * samples
            + _SIGN_SCRATCH * _sign_windows(length, span)) if options["read_calibration"] else 0
    graph = _precision_space(samples, length)
    # Bound competing parked assessments, without making a complete
    # graph mandatory. Only measured edges are ever charged. Fewer
    # than two markers cannot supply a depth contrast.
    if length > 1:
        peak = max(peak, graph + 16*samples*(samples-1))
    return retained, max(marker, row, graph), peak


def _gaps(reader, kept):
    """Accumulate disjoint staged intervals between successive retained sites."""
    if len(kept) < 2:
        return np.empty(0), np.empty(0, np.int64)
    interval = slice(kept[0], kept[-1])
    starts = kept[:-1] - kept[0]
    return tuple(np.add.reduceat(reader.read(field, sites=interval), starts)
                 for field in ("intervals_morgans", "fallback_bp"))


def _export(site, bp, reader, clean, tiles, count, client):
    """Use checkpoint AD and request export GT only for absent AD."""
    def totals(positions):
        kept = np.searchsorted(bp, positions)
        rows = np.flatnonzero(clean > 0)
        ref, alt = np.empty((2, len(kept)), np.int64)
        observed = np.empty(len(kept), bool)
        for span, result in tiles(lambda span, ad: depth_totals(ad, rows), kept):
            ref[span], alt[span], observed[span] = result
        with client.setup():
            source = np.full(len(kept), "AD", dtype="U2")
            missing = ~observed
            if missing.any():
                samples = [reader.samples[i] for i in rows]
                ref[missing], alt[missing], source[missing] = count(positions[missing], samples)
            return ref, alt, source

    return export_counts(site, bp, totals)


class _Distinct:
    """View the same checkpoint on one row per complete AD profile."""

    def __init__(self, reader, rows):
        self.reader = reader
        self.rows = rows
        self.samples = tuple(reader.samples[i] for i in rows)
        self.contig = reader.contig
        self.input_id = reader.input_id

    def read(self, field, *, samples=None, sites=None):
        if field != "ad":
            return self.reader.read(field, sites=sites)
        rows = self.rows if samples is None else self.rows[samples]
        return self.reader.read(field, samples=rows, sites=sites)


def measurement_space(n, room):
    # One stripe of signed AD, depth keys, beta integrals and their
    # simultaneous temporaries. Keep its working set within 32 MiB.
    fixed = (2 << 20) + 1024*n
    width = max(1, min(records._COLS, (min(room, 32 << 20)-fixed)//(128*n)))
    return width, fixed + 128*n*width


def measurement_tiles(reader, length, width, client, pool):
    """One stripe usually settles the whole axis. Borrow for the remainder."""
    def load(span):
        return reader.read("ad", sites=span)

    spans = _slices(length, width)
    first = next(spans, None)
    if first is not None:
        yield load(first)
        client.progress()
        scratch = (2 << 20) + 8*len(reader.samples)*width
        yield from _tiles(pool, client, load, spans, scratch, owned=True)


def _profiles(reader, bp, pool, client, measurements):
    """One supported measurement per library class, then a dispersed probe."""
    n = len(reader.samples)
    if measurements is None:
        # Direct assessment of one input, using the same whole-profile
        # test as a configured multi-chromosome run.
        width, space = measurement_space(n, client.limit-client.held)
        with client.setup(workspace=space), closing(measurement_tiles(reader, len(bp), width, client, pool)) as tiles:
            measurements = overlap.representatives(n, tiles)
    source, identical = measurements
    rows = np.unique(source)
    if len(rows) < n:
        reader = _Distinct(reader, rows)
    indices = overlap.anchors(len(bp))
    tiles = _work(reader, bp, pool, client)[0]
    ad = np.empty((len(rows), len(indices), 2), np.int32)

    def fill(span, counts):
        ad[:, span] = counts

    for _ in tiles(fill, indices):
        pass
    return reader, source, identical, ad, bp[indices]


def _precision_space(samples, length):
    # Depth masks, marginals, graph index and first row buffers.
    # Price the pool's additional buffers at the time of each wave.
    return (2 << 20) + samples*(1024+48*min(length, overlap._PROBES))


def _precision(probe, positions, sharing, pool, client):
    n = len(probe)
    scratch = _precision_space(n, len(positions))

    @contextmanager
    def claim(edges):
        # One owner holds the graph. Helpers are needed only during
        # triangular waves, never for the subsequent serial reduction.
        with client.setup(workspace=scratch+32*edges):
            def distribute(fn, items):
                start = 0
                while start < len(items):
                    with client.expand(len(items)-start, 192*n) as slots:
                        # Four replies per slot at most, including the
                        # longest row and the worker's scratch array.
                        wave = items[start:start+4*slots]
                        yield from _map_bounded(pool, fn, wave, slots, client)
                        start += len(wave)
            yield distribute

    return overlap.measure(probe, positions, sharing, claim=claim)


def _restore(assessment, reader, source):
    """Return per-library products on their input IDs after one shared fit."""
    if len(assessment.samples) == len(source):
        return assessment
    chosen = np.unique(source)
    index = np.searchsorted(chosen, source)
    libraries, sharing, fit = assessment.libraries, assessment.sharing, assessment.fit
    if sharing is not None:
        # The lag grid and the two pooled arrays have no sample axis.
        sharing = replace(sharing, **{k: v[index] for k, v in vars(sharing).items()
                                      if k not in ("upper_bp", "pooled", "pooled_se")})
    if libraries is not None:
        reports = []
        for i, old in enumerate(index):
            row = libraries.libraries[old]
            segments = tuple(replace(s, sample=i, partner=None if s.partner is None else int(chosen[s.partner]))
                             for s in row.segments)
            reports.append(replace(row, row=i, segments=segments))
        flagged = libraries.flagged[index]
        libraries = replace(libraries, libraries=tuple(reports), clean_weight=libraries.clean_weight[index],
                            flagged=flagged, segments=reported_segments(reports, flagged))
    models = tuple(replace(m, error=m.error[index], balance=m.balance[index],
                           heterozygosity=m.heterozygosity[index]) for m in fit.models)
    details = fit.diagnostics.copy()
    details["covered_samples"] = np.asarray(details["covered_samples"])[index].tolist()
    if "untrained" in details:
        details["untrained"] = np.flatnonzero(np.isin(index, details["untrained"])).tolist()
    return replace(assessment, samples=reader.samples, fit=replace(fit, models=models, diagnostics=details),
                   libraries=libraries, sharing=sharing, precision=overlap.expand(assessment.precision, source))


def analyze(reader, client, options, count, *, pool=None, measurements=None):
    """Assess one admitted reader. The caller retains its index and result."""
    original = reader
    with client.setup():
        bp = reader.read("positions_bp")
    reader, source, identical, probe, positions = _profiles(reader, bp, pool, client, measurements)
    n = len(reader.samples)
    tiles, rows, width = _work(reader, bp, pool, client)
    site, libraries, sharing, extra = _screen(reader, bp, tiles, rows, options, client)
    precision = _precision(probe, positions, sharing, pool, client)
    del probe
    with client.setup():
        clean = clean_weights(libraries, n)
        kept = np.flatnonzero(site.kept)
        selected = bp[kept]
        span = (int(selected[0]), int(selected[-1])) if len(kept) else (1, 1)
        # A fold must span at least the estimated dependence reach when
        # the physical input supports more than one such stretch.
        reach = int(sharing.reach_bp.max(initial=0)) if sharing is not None else 0
        fold = max(1_000_000, reach)

    # High-depth entries are known only after scanning passing rows.
    # Reduce tile width first. Never wait behind other retained fits
    # for a working set larger than could fit even after workers drain.
    if options["read_calibration"]:
        extra = min(extra, sparse_bound(n * len(kept)))
        extra += _SIGN_SCRATCH * _sign_windows(len(kept), span[1]-span[0])
    if extra:
        room = client.limit - client.held
        if room - extra < (2 << 20) + 384 * n * min(1, len(kept)):
            raise MemoryError("insufficient space for high-depth calibration, use more RAM")
        # A later, smaller reader may currently occupy the space.
        # Narrow the tile and let setup wait for that reader to drain.
        width = _width(n, min(client.room_after_drain(), room) - extra)

    def map_fits(fn, specs, extra_bytes, parts):
        return _solvers(client, pool, fn, specs, extra_bytes, parts)

    def batches():
        for span in _slices(len(kept), width):
            yield kept[span], selected[span]

    # Ordered replies retain their grants through reduction. The first
    # tile uses the owner lease. Every other tile borrows from this node.
    tile = (2 << 20) + 384*n*min(width, len(kept))

    def map_tiles(fn, items):
        def read(item):
            sites, *axes = item
            return fn((reader.read("ad", sites=sites), *axes))

        return _tiles(pool, client, read, items, tile, owned=True)

    with client.setup(workspace=extra + tile):
        bases = reader.read("ref", sites=kept), reader.read("alt", sites=kept)
        fit = fit_read_tiles(batches, n, read_calibration=options["read_calibration"],
                             fold_bp=fold, span=span, map_fits=map_fits, alleles=bases,
                             map_tiles=map_tiles)
        coding = fit.coding(*bases, selected)
        active_weight = (clean*precision.weight)[np.asarray(fit.diagnostics["covered_samples"], bool)].sum()
        depth = np.empty(len(kept))
        observed_samples = np.empty(len(kept))
        input_totals = np.empty((2, len(kept)), np.int64)
        multiplicity = np.bincount(source, minlength=len(source))[np.unique(source)]
        information = np.empty(len(kept))
        frequencies = np.empty((len(kept), 3))
        factors = np.empty(len(kept)) if options["read_calibration"] else None

    def support(span, ad):
        # Report the physical input and effective evidence separately.
        # Use integer counts even for unequal precision in discovery.
        seen = (ad >= 0).all(2)
        total = np.where(seen, ad.sum(axis=2, dtype=np.int64), 0)
        input_totals[0, span] = multiplicity @ total
        input_totals[1, span] = multiplicity @ (total > 0)
        return site_support(ad, fit, clean, active_weight, coding=coding[span], precision=precision,
                            extra_weight=site.weights(kept[span]),
                            factors=None if factors is None else factors[span])

    for where, result in tiles(support, kept):
        depth[where], information[where], frequencies[where], observed_samples[where] = result
    # Export reports the supplied sample totals, including GT-only calls.
    raw_tiles = _work(original, bp, pool, client)[0]
    raw_clean = clean[np.searchsorted(np.unique(source), source)]
    export = _export(site, bp, original, raw_clean, raw_tiles, count, client)
    with client.setup():
        if factors is not None:
            # The incidence belongs to the complete retained chromosome.
            # Tile cuts and later discovery boundaries cannot change it.
            fit = replace(fit, marker_incidence=marker_incidence(factors))
        discovery, information = discovery_support(depth, information)
        gaps, uncovered = _gaps(reader, kept)
        result = Assessment(reader.input_id, reader.contig, reader.samples, bp, site, libraries, sharing, fit, kept,
                            gaps, uncovered, discovery, depth, observed_samples, information, frequencies, *export,
                            precision, input_totals)
        result = _restore(result, original, source)
        return replace(result, precision=replace(result.precision, identical=identical))
