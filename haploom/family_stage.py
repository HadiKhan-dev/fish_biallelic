"""Execute relatedness under the same node grant as the observation stage."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import partial
from time import monotonic

import numpy as np

from . import quality_stage, records, runs
from .family_report import write_tables
from .family_sites import FamilySites, select_sites, site_bound
from .family_sources import SourceFit
from .kernels import prepare
from .quality import _slices, resident
from .quality_store import _metadata, _named, read_assessment
from .relatedness import Relatedness, _fit_selected
from .resources import NodeBudget, _ordered, _workers, _workload
from .scenario import discovery_target
from .working_rate import FamilyRate, WorkingRate

_REPORT = ("quality_report", "family_report")
_MODULES = ("relatedness", "family_stage", "family_axis", "family_model", "family_sites",
            "family_sources", "kinship", "observation_law", "working_rate")


@contextmanager
def family_jobs(client, *, resident, scratch, cache=0):
    """One owner for the family search, ordered reductions and shared contrasts."""
    with client.setup(workspace=resident + scratch, optional=cache), _workers(
            client, ThreadPoolExecutor(client.maximum)) as team:
        yield partial(_ordered, team, client, owner_bytes=scratch)


def _check_key(saved, identity):
    # Readers may use the saved pilot. Fitting always supplies one.
    # The pilot is a stored configuration value, not a recomputed estimate.
    if (saved[0] != identity[0] or (identity[1] is not None and saved[1] != identity[1])
            or (saved[2] is not None and saved[2] != identity[2])):
        raise ValueError("family fit uses different evidence, pilot or settings")
    _check_outlier(saved[1])


def _read(path, identity, threads=1):
    saved, value = records.read_payload(path, threads=threads)
    _check_key(saved, identity)
    data = _named(Relatedness, _metadata(value, writing=False))
    data["sources"] = SourceFit(*data["sources"])
    data["sites"] = tuple(FamilySites(*s) for s in data["sites"])
    rate = _named(WorkingRate, data["rate"])
    rate["families"] = tuple(FamilyRate(*f) for f in rate["families"])
    data["rate"] = WorkingRate(**rate)
    return Relatedness(**data)


def _tasks(populations):
    tasks = ["dosage-frequencies", "read-emissions", "family-transmission", "family-sums",
             "family-slot-availability", "family-evidence", "family-contrasts", "family-links", "family-rate-pairs"]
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
    from .family_sources import _contrast_bytes, _linked_bytes
    from .kinship import batch_limit
    from .working_rate import _NUISANCE, _RATES, rate_scratch

    m = sum(counts)
    longest = max(counts)
    units = min(m, 2 + int(span))
    dual = populations == 2
    cells = n*m
    states = 10 if dual else 3
    classes = 6 if dual else 1
    queries = max(min(batch_limit(classes), n*n), n*2)
    table = 8*queries*classes**3
    grid = len(_NUISANCE)
    shared = (4 << 20) + 32*n*n + 24*cells + (1536 + 80*grid)*m + 8192*n
    # The 32 bytes per pair include consecutive destination score
    # matrices (16), graph masks and link buffers at different stages.
    # Query descriptors and candidate indices scale with batch size.
    shared += 8*n*units + 3*table + 192*queries + 16*n*grid*len(_RATES)
    # The pooled estimator holds contrast, support and squared contrast.
    # The two-source fit needs instead a smoothed three-vector per cell.
    shared += 24*cells + (200*n*(units+1) if dual else 0)
    # Reserve a decoded tile as well as its simultaneous observation channel.
    width = max(1, min(longest, records._COLS, (32 << 20)//max(1, 384*n)))
    reader = (2 << 20) + 384*n*width
    shared += reader
    rate = rate_scratch(n, longest, max(len(_RATES), 3*longest))
    # Each sample can occur once as a singleton and once in a sibship.
    tile = max(_TILE_BYTES, site_bytes(2*n, 2*n, n, states, classes))
    scratch = max(reader, tile + table + 8192, rate, _contrast_bytes(n), _linked_bytes(m, units))
    per_site = 8*n*(states*(states+1)//2 + states)
    return shared, scratch, width, m*per_site


def _metadata_bytes(n, names):
    # Empty chromosome records also carry array descriptors and JSON indices.
    return (4 << 20) + 4096*n + sum(16_384 + 8*len(name.encode()) for name in names)


def _output_bytes(n, names, markers):
    # Reserve potential links only before their actual size is known.
    return _metadata_bytes(n, names) + 16*n*n + 256*markers


def _compute(client, state, paths, settings, options, outlier, counts, span, output, publish):
    n = len(state["samples"])
    with client.setup():
        retained, peak = runs._map_bytes(settings)
        plans = {c: records.index_plan(row[0]) for c, row in paths.items()}
        retained += sum(resident(n, k, state["bounds"][c]) for c, (_, _, k) in plans.items())
        retained += max(size for size, _, _ in plans.values())
        peak += max(128*k for _, _, k in plans.values()) + (2 << 20)
        common, scratch, width, cache = _workspace(n, counts, span, options["populations"])
    # Never park a partial product while waiting for space to finish it.
    # The optional immutable prefix comes only from current headroom.
    shared = output + retained + max(common, peak - scratch)
    with family_jobs(client, resident=shared, scratch=scratch, cache=cache) as jobs:
        cache = client.held - shared - scratch
        working = runs._map(settings)
        fitted = {c: read_assessment(folder / "assessment", key)
                  for c, (_, _, key, folder) in paths.items()}
        sites = tuple(select_sites(fit, fallback_cm_per_mb=working._fallback_cm_per_mb) for fit in fitted.values())
        flips = {}

        def tiles(name, indices):
            path, source, _, _ = paths[name]
            fit = fitted[name]
            with records.observation_reader(path, source, index_bytes=plans[name][0]) as reader:
                original = fit.kept[indices]
                ref = reader.read("ref", sites=original)
                alt = reader.read("alt", sites=original)
                flips[name] = ref > alt

                def fetch(section):
                    return fit.gather(reader, indices[section])

                yield from jobs(fetch, _slices(len(indices), width), scratch=(2 << 20) + 384*n*width)

        def allele_order(name, indices):
            return flips[name] if len(indices) else np.empty(0, bool)

        result = _fit_selected(tuple(fitted.values()), sites, tiles, working, outlier=outlier, misread=0.,
                               allele_order=allele_order, map_jobs=jobs, cache_bytes=cache, **options)
        # Keep the fitted frequencies and shares. The likelihood arrays
        # and messages are workspace, recoverable from the public counts.
        fit = replace(result, sources=replace(result.sources, laws=None))
        del result
        fitted.clear()
        return publish(fit)


def _check_outlier(outlier):
    if isinstance(outlier, bool) or not 0. <= outlier <= 1.:
        raise ValueError("outlier must be a probability")


def _inputs(home, state, outlier):
    """Bind both fitting and reopening to the same ordered public evidence."""
    settings, qc, code = quality_stage._settings(home, state, "relatedness")
    options = runs._family_settings(settings)
    paths = {c: quality_stage._locations(home, state, c, qc, code) for c in state["contigs"]}
    revision = state["code"].get("relatedness") or _revision()
    # The pilot's chosen ordinals refer to this partition. Even with a
    # supplied outlier rate the block target binds downstream panels.
    base = runs._key([[(c, p[2]) for c, p in paths.items()], options, discovery_target(settings), revision])
    return settings, options, paths, (base, None if outlier is None else float(outlier), runs._key(state["included"]))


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
            _, _, _, expected = _inputs(home, state, outlier)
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


def _fit(root, state, budget, outlier, assessed, timeout_s, note):
    home = runs._location(root)
    span = sum(row["span_morgans"] for row in assessed["contigs"].values())

    with _workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=Future()) as client:
        with client.setup():
            names = state["contigs"]
            revision = state["code"].setdefault("relatedness", _revision())
            settings, options, paths, key = _inputs(home, state, outlier)
            _, rate = runs._map_settings(settings)
            counts = [site_bound(row["kept"], row["span_morgans"], row["fallback_bp"], rate)
                      for row in assessed["contigs"].values()]
            folder = home / "relatedness"
            folder.mkdir(exist_ok=True)
            product = folder / "families"
            target = root / "results" / runs._key(names) / "relatedness"
            target.mkdir(parents=True, exist_ok=True)

        with runs._exclusive(folder, timeout_s) as wait:
            runs._record_code(home, "relatedness", revision, timeout_s)
            start = monotonic()
            reuse = product.exists()
            n = len(state["samples"])

            def publish(fit):
                if not reuse:
                    fit = replace(fit, pilot=pilot)
                    with client.expand(budget.cpus, 2 << 20) as team:
                        records.write_payload(product, (key, _metadata(fit, writing=True)), threads=team)
                rendered = _render(target, key, fit, timeout_s)
                if note is not None:
                    note.event("relatedness", state="reused" if reuse else "complete",
                               lock_wait_seconds=wait, wall_seconds=monotonic()-start, identity=key,
                               rendered=rendered, families=len(fit.members), converged=fit.converged)
                return dict(directory=str(root), output=str(target), checkpoint=str(product),
                            contigs=names, samples=n, sites=sum(len(s.indices) for s in fit.sites),
                            families=len(fit.members), converged=fit.converged,
                            working_rate_cm_per_mb=fit.rate.working_rate_cm_per_mb,
                            pilot_outlier=key[1], pilot_source=fit.pilot["source"],
                            pilot_estimated=fit.pilot.get("estimated"),
                            pilot_informative=fit.pilot.get("informative"),
                            reused=reuse, rendered=rendered)

            if reuse:
                with _reopen(client, product, state, key) as (fit, key):
                    result = publish(fit)
                    del fit
            else:
                output = _output_bytes(n, names, sum(counts))
                from . import local, local_stage

                tasks = _tasks(options["populations"])
                if outlier is None:
                    tasks.extend(local.kernel_tasks())
                warm = prepare(tasks, budget, timeout_s=timeout_s)
                if outlier is None:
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
                result = _compute(client, state, paths, settings, options, outlier, counts, span, output, publish)
    return result
