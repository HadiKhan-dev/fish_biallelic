"""Execute relatedness under the same node grant as the observation stage."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from functools import partial
from time import monotonic

import numpy as np

from . import quality_stage, records, runs
from .family_model import FamilySteps
from .family_report import write_tables
from .family_sites import FamilySites, site_bound
from .family_sources import SourceFit
from .kernels import prepare
from .quality import _slices, resident
from .quality_store import _metadata, _named, read_assessment
from .relatedness import Relatedness, _comparison_space, _fit_selected
from .resources import NodeBudget, _ordered, _within, _workers, _workload
from .scenario import discovery_target
from .working_rate import FamilyRate, WorkingRate

_REPORT = ("quality_report", "family_report")
_MODULES = ("relatedness", "family_stage", "family_axis", "family_model", "family_sites",
            "family_sources", "kinship", "observation_law", "working_rate")


@contextmanager
def family_jobs(client, *, resident, scratch, cache=0):
    """One owner for the family search, ordered reductions and shared contrasts."""
    with client.setup(workspace=resident + scratch, optional=cache):
        # Worker heaps can retain scratch between batches. Limit the
        # lifetime team as well as each live wave, even as prices vary.
        lanes = min(client.maximum, 1 + (client.limit - client.held)//scratch)
        with _workers(client, ThreadPoolExecutor(lanes)) as team:
            jobs = partial(_ordered, team, client, owner_bytes=scratch, window=lanes, tiled=True)
            jobs.within = _within
            jobs.workers = lanes
            yield jobs


def _check_key(saved, identity):
    # Readers may use the saved pilot. Fitting always supplies one.
    # The pilot is a stored configuration value, not a recomputed estimate.
    if (saved[0] != identity[0] or (identity[1] is not None and saved[1] != identity[1])
            or (saved[2] is not None and saved[2] != identity[2])):
        raise ValueError("family fit uses different evidence, pilot or settings")
    _check_outlier(saved[1])


def _rate(value):
    rate = _named(WorkingRate, value)
    rate["families"] = tuple(FamilyRate(*f) for f in rate["families"])
    return WorkingRate(**rate)


def _read_search(path, identity, threads=1):
    (key, _, _), saved = records.read_payload(path, threads=threads)
    _check_key(key, identity)
    data = _metadata(saved, writing=False)
    if "rate" in data:
        data["rate"] = _rate(data["rate"])
    return data


def _search(client, path, key):
    """The family lock covers one replaceable snapshot of completed work.

    Source frequencies, accepted partitions and support take O(M + N).
    Rebuild likelihoods, class messages and optional caches on restart.
    No link list or sample-by-site panel is in the progress file.
    """
    values = _read_search(path, key) if path.is_file() else {}

    def publish(phase, completed):
        sweep = None
        if phase == "sweep":
            sweep = completed[phase][2]
            phase = "content" if "gain" in completed else "gain" if "merges" in completed else "merges"
        data = _metadata(completed, writing=True)
        records.write_payload(path, ((key, phase, sweep), data))
        client.progress()

    return FamilySteps(values, publish)


def _read(path, identity, threads=1):
    saved, value = records.read_payload(path, threads=threads)
    _check_key(saved, identity)
    data = _named(Relatedness, _metadata(value, writing=False))
    data["sources"] = SourceFit(*data["sources"])
    data["sites"] = tuple(FamilySites(*s) for s in data["sites"])
    data["rate"] = _rate(data["rate"])
    return Relatedness(**data)


def _tasks(populations):
    tasks = ["dosage-frequencies", "read-emissions", "marker-mixture", "family-transmission", "family-sums",
             "family-slot-availability", "family-evidence", "family-classes", "family-contrasts", "family-links",
             "family-participation", "family-rate-pairs", "family-grid"]
    if populations == 2:
        tasks.extend(("family-source-states", "family-source-update", "family-source-link", "family-source-refine"))
    return tasks


def _workspace(n, counts, span, populations):
    """Shared arrays, largest resident task, read tile width and immutable cache.

    Child GLs, source messages and composition survive the search. Two
    consecutive graphs and the output links coexist. Candidate tables are
    bounded by one batch, never pairs times all markers. Rate contrasts
    are local to a family and chromosome.
    """
    from .family_model import _TILE_BYTES, site_bytes
    from .family_sources import _contrast_bytes, _linked_bytes, agreement_storage
    from .kinship import batch_limit, offer_space, pair_stripe, transfer_space
    from .working_rate import _NUISANCE, _RATES, _grid_bytes, rate_scratch, rate_shared

    m = sum(counts)
    longest = max(counts)
    units = min(m, 2 + int(span))
    dual = populations == 2
    cells = n*m
    states = 10 if dual else 3
    classes = 6 if dual else 1
    queries = max(min(batch_limit(classes, linked=False), n*n), n*2)
    links = min(batch_limit(classes), n*n)
    table = 8*classes**2*max(queries, links*classes)
    # A full row stripe of scores and the two relationship masks.
    stripe = 10*n*pair_stripe(n, classes)
    grid = len(_NUISANCE)
    shared = (4 << 20) + 24*cells + (1536 + 80*grid)*m + 8192*n
    # Computing the background precedes both destination caches.
    shared += max(agreement_storage(n), 2*transfer_space(n))
    # Query descriptors and candidate indices scale with batch size.
    shared += stripe + 8*n*units + 3*table + 192*queries + 16*n*grid*len(_RATES)
    # The pooled estimator holds contrast, support and squared contrast.
    # The two-source fit needs instead a smoothed three-vector per cell.
    shared += 24*cells + (200*n*(units+1) if dual else 0)
    # Reserve a decoded tile as well as its simultaneous observation channel.
    width = max(1, min(longest, records._COLS, (32 << 20)//max(1, 384*n)))
    reader = (2 << 20) + 384*n*width
    shared += reader
    shared += rate_shared(n, longest, m)
    rate = rate_scratch(n, longest, max(len(_RATES), 3*longest))
    # Each sample can occur once as a singleton and once in a sibship.
    tile = max(_TILE_BYTES, site_bytes(2*n, 2*n, n, states, classes))
    # Technical role challenges retain two GL arrays and compact
    # measurement vectors. Counts are streamed in bounded stripes.
    shared = max(shared, (4 << 20) + 48*cells + 40*n*sum(c > 0 for c in counts) + reader)
    scratch = max(reader, tile + table + 8192, rate, _comparison_space(n, m), _contrast_bytes(n), _linked_bytes(m, units),
                  2*_grid_bytes(n) + (256 << 10), offer_space(n, states, classes))
    per_site = 8*n*(states*(states+1)//2 + states)
    return shared, scratch, width, m*per_site


def _metadata_bytes(n, names):
    # Empty chromosome records also carry array descriptors and JSON indices.
    return (4 << 20) + 4096*n + sum(16_384 + 8*len(name.encode()) for name in names)


def _output_bytes(n, names, markers):
    # Add the actual half-sib links as they are emitted.
    return _metadata_bytes(n, names) + 256*markers


def _compute(client, state, paths, settings, options, outlier, counts, span, output, publish, *,
             search, key, pilot):
    n = len(state["samples"])
    with client.setup():
        retained, peak = runs._map_bytes(settings)
        plans = {c: records.index_plan(row[0]) for c, row in paths.items()}
        retained += max(size + resident(n, k, state["bounds"][c])
                        for c, (size, _, k) in plans.items())
        peak += max(128*k for _, _, k in plans.values()) + (2 << 20)
        common, scratch, width, cache = _workspace(n, counts, span, options["populations"])
    # Never park a partial product while waiting for space to finish it.
    # The optional immutable prefix comes only from current headroom.
    shared = output + retained + max(common, peak - scratch)
    with family_jobs(client, resident=shared, scratch=scratch, cache=cache) as jobs, ExitStack() as extra:
        def reserve_links(count):
            # Two int64 endpoints and one float64 gain per reported
            # link, including the simultaneous chunks at concatenation.
            size = 48*count
            client.extend_result(size)
            extra.callback(client.retired, size)

        cache = client.held - shared - scratch
        working = runs._map(settings)
        def assessments():
            for _, _, key, folder in paths.values():
                yield read_assessment(folder / "assessment", key)
                client.progress()

        flips = {}

        def tiles(fit, indices, transform):
            name = fit.contig
            path, source, _, _ = paths[name]
            with records.observation_reader(path, source, index_bytes=plans[name][0]) as reader:
                original = fit.kept[indices]
                ref = reader.read("ref", sites=original)
                alt = reader.read("alt", sites=original)
                flips[name] = ref > alt

                def fetch(section):
                    # The family likelihood consumes the joint raw channel
                    # and background, before any marker-specific redraw.
                    item = fit._read(reader, original[section], alleles=(ref[section], alt[section]))
                    tile, _ = item.project(False, adjust=False)
                    return transform(tile)

                yield from jobs(fetch, _slices(len(indices), width), scratch=(2 << 20) + 384*n*width)

        def measure_counts(name, length, rows, measure):
            if not length:
                return
            path, source, key, folder = paths[name]
            retained = read_assessment(folder/"assessment", key).kept
            with records.observation_reader(path, source, index_bytes=plans[name][0]) as reader:
                def fetch(section):
                    return measure(reader.read("ad", samples=rows, sites=retained[section]))

                yield from jobs(fetch, _slices(length, width), scratch=(2 << 20) + 384*n*width)

        def allele_order(name, indices):
            return flips[name] if len(indices) else np.empty(0, bool)

        progress = _search(client, search, key)
        if pilot is not None:
            progress.values["pilot"] = pilot
        result = _fit_selected(assessments(), tiles, working, outlier=outlier, misread=0.,
                               allele_order=allele_order, map_jobs=jobs, cache_bytes=cache,
                               reserve_links=reserve_links, progress=progress, counts=measure_counts,
                               keep_laws=False, **options)
        return publish(replace(result, pilot=progress.values["pilot"]))


def _check_outlier(outlier):
    if isinstance(outlier, bool) or not 0. <= outlier <= 1.:
        raise ValueError("outlier must be a probability")


def _inputs(home, state, outlier, *, selected=None, through="relatedness"):
    """Bind both fitting and reopening to the same ordered public evidence."""
    settings, qc, code = quality_stage._settings(home, state, through)
    options = runs._family_settings(settings)
    names = state["contigs"] if selected is None else selected
    paths = {c: quality_stage._locations(home, state, c, qc, code) for c in names}
    revision = state["code"].get("relatedness") or _revision()
    # The pilot's chosen ordinals refer to this partition. Even with a
    # supplied outlier rate the block target binds downstream panels.
    # All assessment identities are functions of the same public input,
    # evidence version, QC settings and code, plus the contig name. Bind
    # that ordered axis once without rebuilding every path for a shard.
    base = runs._key([state["public"], state["code"]["evidence"], qc, code, state["contigs"],
                      options, discovery_target(settings), revision])
    return settings, options, paths, (base, None if outlier is None else float(outlier), runs._key(state["included"]))


def binding(home, state, stage):
    """Validate the shared family identity for a report or a dependent reader.

    The caller already checked installed revisions and reuse decisions.
    Inspect the header alone, including an automatic pilot's selected axis.
    """
    product = home / "relatedness" / "families"
    if not product.is_file():
        raise ValueError(f"missing or incomplete {stage} checkpoint, a complete family fit is required")
    _, _, _, expected = _inputs(home, state, None, selected=(), through=None)
    key = records.payload_info(product)[0]
    _check_key(key, expected)
    return key


def _revision():
    from . import local_stage

    return runs._code(_MODULES + local_stage._MODULES)


@contextmanager
def families(directory, *, outlier=None, budget=None, timeout_s=600):
    """Read the saved family fit for the specified pilot without refitting or writing.

    The grant covers the decoded product for the lifetime of this context.
    Callers own any arrays retained beyond it.
    """
    if outlier is not None:
        _check_outlier(outlier)
    home = runs._location(directory)
    node = budget or NodeBudget.application(1)
    with _saved(home, node, timeout_s, outlier=outlier) as (fit, _):
        yield fit


@contextmanager
def _saved(home, node, timeout_s, *, state=None, outlier=None):
    product = home / "relatedness" / "families"
    with _workload(node, node.cpus, node.capacity, timeout_s) as client:
        with client.setup():
            if state is None:
                state = runs._state(home)
            _, _, _, expected = _inputs(home, state, outlier, selected=())
        with _reopen(client, product, state, expected) as saved:
            yield saved


def saved_plan(client, product, state):
    """Charge the index first, then only the link and marker arrays actually stored."""
    metadata = _metadata_bytes(len(state["samples"]), state["contigs"])
    with client.setup(workspace=metadata):
        key, _, arrays = records.payload_info(product)
    return key, metadata + 2 * arrays


@contextmanager
def _reopen(client, product, state, expected):
    key, workspace = saved_plan(client, product, state)
    _check_key(key, expected)
    with client.setup(workspace=workspace):
        with client.expand(client.maximum, 2 << 20) as team:
            fit = _read(product, key, team)
        yield fit, key


def render_families(home, state, target, *, budget, timeout_s):
    """Publish from the archived family product without fitting or touching its source."""
    if target.resolve().is_relative_to(home):
        raise ValueError("family report destination cannot be inside the checkpoint directory")
    target.mkdir(parents=True, exist_ok=True)
    with _saved(home, budget, timeout_s, state=state) as (fit, key):
        rendered = _render(target, key, fit, timeout_s)
        return dict(output=str(target), rendered=rendered, pilot_outlier=key[1],
                    contigs=list(fit.contigs), families=len(fit.members))


def relatedness(directory, *, budget, outlier=None, timeout_s=600, lanes=None):
    """Fit or resume the configured genome, estimating the outlier rate by default.

    An explicit probability replaces pilot estimation. Pre-painting
    allele misread remains zero in either case.
    No inferred parent or private simulation datum enters this call.
    """
    return runs.run(directory, stop_after="relatedness", outlier_rate=outlier, budget=budget,
                    timeout_s=timeout_s, lanes=lanes, _command="relatedness")["relatedness"]


def _render(target, key, fit, timeout_s):
    with runs._exclusive(target, timeout_s):
        return quality_stage._tables(target, key, lambda tmp: write_tables(tmp, fit),
                                     modules=_REPORT)


def _linkage(home, state, budget, timeout_s, supplied):
    """Pass the same checked family key and rate to both chromosome stages."""
    if supplied is not None:
        return supplied
    # Direct stage calls and read-only reports have no enclosing managed fit.
    with _workload(budget, budget.cpus, budget.capacity, timeout_s) as client:
        with client.setup():
            settings, _, paths, expected = _inputs(home, state, None)
        with _reopen(client, home/"relatedness"/"families", state, expected) as (fit, key):
            return settings, paths, key, fit.rate.adopted_rate


def _fit(root, state, budget, outlier, assessed, timeout_s, note, *, shard=False):
    home = runs._location(root)
    span = sum(row["span_morgans"] for row in assessed["contigs"].values())

    with _workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=Future(),
                   independent=True) as client:
        with client.setup():
            names = state["contigs"]
            revision = state["code"].setdefault("relatedness", _revision())
            selected = assessed["contigs"] if shard else None
            settings, options, paths, key = _inputs(home, state, outlier, selected=selected)
            _, rate = runs._map_settings(settings)
            counts = [site_bound(row["kept"], row["span_morgans"], row["fallback_bp"], rate)
                      for row in assessed["contigs"].values()]
            folder = home / "relatedness"
            folder.mkdir(exist_ok=True)
            product = folder / "families"
            target = root / "results" / runs._key(names) / "relatedness"
            target.mkdir(parents=True, exist_ok=True)

        with runs._exclusive(folder, timeout_s, client=client) as wait:
            saved = runs._record_code(home, "relatedness", revision, timeout_s)
            start = monotonic()
            reuse = product.exists()
            n = len(state["samples"])
            # A shard needs only scalar decisions from this immutable joint fit.
            # A changed file, copied run, interrupted writer or stale report
            # takes the ordinary verified reopen once under the family lock.
            prior = saved.get("family_summary")
            cached = (shard and reuse and prior and prior["stamp"] == runs._stamp(product)
                      and quality_stage._table_state(target, prior["key"], modules=_REPORT)[-1])

            def publish(fit):
                if not reuse:
                    with client.expand(budget.cpus, 2 << 20) as team:
                        records.write_payload(product, (key, _metadata(fit, writing=True)), threads=team)
                sites = sum(len(s.indices) for s in fit.sites)
                summary = dict(sites=sites, assessed=bool(sites),
                               families=len(fit.members), converged=bool(fit.converged),
                               working_rate_cm_per_mb=fit.rate.working_rate_cm_per_mb,
                               adopted_rate=fit.rate.adopted_rate, pilot_source=fit.pilot["source"],
                               pilot_estimated=fit.pilot.get("estimated"),
                               pilot_informative=fit.pilot.get("informative"))
                return summary, _render(target, key, fit, timeout_s)

            if cached:
                _check_key(prior["key"], key)
                key = tuple(prior["key"])
                summary, rendered = prior["summary"], False
            elif reuse:
                with _reopen(client, product, state, key) as (fit, key):
                    summary, rendered = publish(fit)
                    del fit
            else:
                if set(assessed["contigs"]) != set(names):
                    raise ValueError("family checkpoint disappeared during chromosome selection")
                output = _output_bytes(n, names, sum(counts))
                from . import local, local_stage

                search = folder / "search"
                resume = search.is_file()
                if resume:
                    with client.setup(workspace=_metadata_bytes(n, names)):
                        (saved_key, phase, sweep), _, _ = records.payload_info(search)
                        _check_key(saved_key, key)
                    # The completed pilot travels with the search. Reuse
                    # its stored decision and diagnostics on every host.
                    key, outlier = saved_key, saved_key[1]
                    if note is not None:
                        note.event("family_resume", phase=phase, sweep=sweep)
                tasks = _tasks(options["populations"])
                if outlier is None:
                    tasks.extend(local.kernel_tasks())
                warm = prepare(tasks, budget, timeout_s=timeout_s)
                if resume:
                    pilot = None
                elif outlier is None:
                    estimate, chosen, prefix = local_stage.strict_pilot(
                        client, state, paths, warm["directory"], folder / "pilot", key, discovery_target(settings))
                    if note is not None:
                        note.event("pilot", state="complete", reused_blocks=prefix,
                                   blocks=sum(map(len, chosen.values())), rate=estimate.rate)
                    outlier = estimate.rate
                    pilot = dict(source="discovery", blocks=chosen, **asdict(estimate))
                    key = key[0], outlier, key[2]
                else:
                    if local_stage.local_store.progress_info(folder / "pilot").bytes:
                        raise ValueError("a discovery pilot already started, copy through quality to supply a rate")
                    pilot = dict(source="supplied", rate=float(outlier))
                    key = key[0], float(outlier), None
                summary, rendered = _compute(client, state, paths, settings, options, outlier, counts,
                                             span, output, publish, search=search, key=key, pilot=pilot)
                # Only the provisional search is retired. The complete
                # product, including its link report, is already durable.
                search.unlink()
            if not cached:
                current = dict(stamp=runs._stamp(product), key=list(key), summary=summary)
                if current != prior:
                    with runs._exclusive(home, timeout_s):
                        updated = runs._state(home)
                        updated["family_summary"] = current
                        runs._publish(home/"run.json", updated)
            if note is not None:
                note.event("relatedness", state="reused" if reuse else "complete",
                           lock_wait_seconds=wait, wall_seconds=monotonic()-start, identity=key,
                           rendered=rendered, families=summary["families"], converged=summary["converged"])
            result = dict(directory=str(root), output=str(target), checkpoint=str(product),
                          contigs=names, samples=n, pilot_outlier=key[1], reused=reuse,
                          rendered=rendered, **summary)
    return result, (settings, paths, key, summary["adopted_rate"])
