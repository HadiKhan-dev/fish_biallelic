"""Analysis of one committed chromosome under the shared node grant.

Only summaries and fitted laws persist. Decode bounded marker tiles to
compute their probabilities. Sharing and library screens require complete
sample rows and use the same checkpoint in the other direction.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Lock
from time import monotonic

import numpy as np

from . import records
from .emissions import fit_read_tiles, sparse_bound, sparse_workspace
from .evidence import Assessment, clean_weights, discovery_support, export_counts, site_support
from .read_dependence import _edges, finish_dependence, read_margins, read_moments
from .resources import _ordered, _workers
from .sample_quality import fit_library, merge_sites, private_sites, summarize_samples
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


def _map_bounded(pool, fn, items, slots, timeout):
    """Run fn over items with at most slots concurrent workers (including caller)."""
    items = list(items)
    if not items:
        return []
    if slots <= 1 or len(items) == 1:
        return [fn(item) for item in items]
    workers = min(slots, len(items))
    results = [None] * len(items)
    next_idx = iter(range(len(items)))
    lock = Lock()

    def run_lane():
        while True:
            with lock:
                idx = next(next_idx, None)
            if idx is None:
                return
            results[idx] = fn(items[idx])

    deadline = monotonic() + timeout
    futures = [pool.submit(run_lane) for _ in range(workers - 1)]
    try:
        run_lane()
        for future in futures:
            if not future.cancel():
                future.result(timeout=max(0., deadline - monotonic()))
    except BaseException:
        for future in futures:
            future.cancel()
        for future in futures:
            if not future.cancelled():
                try:
                    future.result(timeout=max(0., min(2., deadline - monotonic())))
                except BaseException:
                    pass
        raise
    return results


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
    return ("read-margins", "read-moments", "neighbor-weights", "dosage-frequencies",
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
    site = inactive_screen(len(bp), enabled=options["site_filter"])
    if site is None:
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


def _marker_batches(pool, client, work, n, count, width):
    scratch = (2 << 20) + 384 * n * min(count, width)
    return _ordered(pool, client, work, _slices(count, width), scratch)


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

            def decode(worker):
                for start in range(worker * records._COLS, length, slots * records._COLS):
                    part = slice(start, min(start + records._COLS, length))
                    data[:, part] = reader.read("ad", samples=group, sites=part)

            _map_bounded(pool, decode, range(slots), slots, client.timeout)
            data.flags.writeable = False

            def work(part):
                span = slice(group.start + part.start, group.start + part.stop)
                return span, fn(span, data[part])

            return _map_bounded(pool, work, _slices(size, (size+slots-1)//slots), slots, client.timeout)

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
    return 208 * length + 512 * _sign_windows(length, span) + samples * (8192 + 512 * len(_edges(span)))


def workspace(samples, length, span, room, options):
    """Index and map are separate. Account for each phase's largest buffer."""
    retained = resident(samples, length, span)
    if options is None:
        return retained, (2 << 20) + 384 * samples * min(1, length), 0
    # Row moments, deleted estimates and the dense read histogram.
    retained += 192 * length + samples * (24576 + 1088 * len(_edges(span)))
    room -= retained
    sample = options["sample_filter"] and options["site_filter"] and length >= _CALIBRATION_SITES
    width = _width(samples, room)
    marker = (2 << 20) + 384 * samples * min(width, length)
    row = _row_bytes(length, _height(length, samples, room, sample), sample)
    # One distinct sparse pair per observed cell is a conservative bound.
    # Only actual occupied bins are charged in the calibration pass.
    peak = ((2 << 20) + sparse_bound(samples, length) + 384 * samples
            + _SIGN_SCRATCH * _sign_windows(length, span)) if options["read_calibration"] else 0
    return retained, max(marker, row), peak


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


def analyze(reader, client, options, count, *, pool=None):
    """Assess one admitted reader. The caller retains its index and result."""
    n = len(reader.samples)
    with client.setup():
        bp = reader.read("positions_bp")
    pool_ctx = (
        nullcontext(pool)
        if pool is not None
        else _workers(client, ThreadPoolExecutor(max(1, client.maximum)))
    )
    with pool_ctx as active_pool:
        tiles, rows, width = _work(reader, bp, active_pool, client)
        site, libraries, sharing, extra = _screen(reader, bp, tiles, rows, options, client)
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
            extra = min(extra, sparse_bound(n, len(kept)))
            extra += _SIGN_SCRATCH * _sign_windows(len(kept), span[1]-span[0])
        if extra:
            room = client.limit - client.held
            if room - extra < (2 << 20) + 384 * n * min(1, len(kept)):
                raise MemoryError("insufficient space for high-depth calibration, use more RAM")
            # A later, smaller reader may currently occupy the space.
            # Narrow the tile and let setup wait for that reader to drain.
            width = _width(n, min(client.room_after_drain(), room) - extra)

        def map_fits(fn, specs, extra_bytes):
            with client.expand(len(specs), extra_bytes) as slots:
                return _map_bounded(active_pool, fn, specs, slots, client.timeout)

        def batches():
            for span in _slices(len(kept), width):
                yield reader.read("ad", sites=kept[span]), selected[span]

        with client.setup(workspace=(2 << 20) + extra + 384*n*min(width, len(kept))):
            bases = reader.read("ref", sites=kept), reader.read("alt", sites=kept)
            fit = fit_read_tiles(batches, n, read_calibration=options["read_calibration"],
                                 fold_bp=fold, span=span, map_fits=map_fits, alleles=bases)
            coding = fit.coding(*bases, selected)
            active_weight = clean[np.asarray(fit.diagnostics["covered_samples"], bool)].sum()
            depth = np.empty(len(kept), np.int64)
            observed_samples = np.empty(len(kept), np.int64)
            information = np.empty(len(kept))
            frequencies = np.empty((len(kept), 3))

        def support(span, ad):
            return site_support(ad, fit, clean, active_weight, coding=coding[span],
                                extra_weight=site.weights(kept[span]))

        for where, result in tiles(support, kept):
            depth[where], information[where], frequencies[where], observed_samples[where] = result
        export = _export(site, bp, reader, clean, tiles, count, client)
        with client.setup():
            discovery, information = discovery_support(depth, information)
            gaps, uncovered = _gaps(reader, kept)
            return Assessment(reader.input_id, reader.contig, reader.samples, bp, site, libraries, sharing, fit, kept,
                              gaps, uncovered, discovery, depth, observed_samples, information, frequencies, *export)
