"""Fit and reopen quality-controlled evidence from a managed observation run."""

import multiprocessing as mp
import os
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from . import quality as qc
from . import records, runs
from .kernels import prepare, seed_cache, variant_tasks
from .observations import read_inference
from .quality_store import read_assessment, write_assessment
from .resources import NodeBudget, _delegate, _formatters, _Replies, _workers, _workload
from .variants import export_counter

_MODULES = ("quality", "quality_stage", "quality_store", "site_quality", "sample_quality",
            "read_dependence", "library_overlap", "emissions", "dosages", "evidence", "variants", "records", "observation_law")


def _locations(home, state, name, options, code):
    ad, source = runs._product(home, state, name)
    identity = runs._key([source, options, code])
    folder = runs._quality_folder(ad)
    return ad, source, identity, folder


def _reserve(client, ad, samples, span, fit_options=None):
    with client.setup():
        size, n, length, deep = records.observation_plan(ad)
        if n != samples:
            raise ValueError(f"missing or incompatible observations at {ad}")
        resident, unit, peak = qc.workspace(n, length, span, client.limit - size, fit_options, deep)
        held = resident + size
    if held + unit > client.limit:
        raise MemoryError(f"need {held + unit} bytes for one chromosome of evidence")
    deadline = monotonic() + client.timeout
    while not client.reserve(held, unit, peak=peak):
        client.wait_for_slot(deadline)
    # Once the assessment is sealed the marker index, fitting state
    # and per-sample intermediates can return to other chromosomes.
    return size, held - qc.resident(n, length, span)


def _settings(home, state, through="quality"):
    if "evidence" not in state["code"]:
        raise ValueError("prepare the observation checkpoints before quality analysis")
    # A copy verifies the stored identities. Only running or reporting
    # with the installed code requires an equivalence decision.
    current = state["code"] if through is None else runs._validate_code(state, state["reuse"], through)
    settings = read_inference(home / "input")
    return settings, runs._quality_options(settings), state["code"].get("quality", current["quality"])


# Only these small tables are read again by another product. A file
# move or a metadata change can invalidate its stamp without changing
# the published decisions. Other tables can simply be regenerated.
_TIE_INPUTS = frozenset(("decisions.tsv", "summary.tsv", "summary.json", "blocks.tsv",
                         "assembly_summary.json", "assembly_counts.tsv"))


def _table_matches(folder, receipt, name):
    path = folder/name
    stamp = receipt["files"].get(name)
    if not stamp or not path.is_file():
        return False
    current = runs._stamp(path)
    if name in _TIE_INPUTS:
        # A same-size edit can retain both timestamps on shared storage.
        # These small inputs already have a content digest. Use it on
        # every read, including when the stamp appears unchanged.
        digest = receipt.get("tie_inputs", {}).get(name)
        return current[2] == stamp[2] and digest is not None and runs._hash(path) == digest
    return current == stamp


def _table_state(folder, identity, *, modules=("quality_report",)):
    """Return the current key, owned files, reusable files and completeness."""
    receipt = folder / "tables.json"
    key = runs._key([identity, runs._code(modules)])
    saved = runs._read(receipt) if receipt.exists() else {}
    prior = saved.get("files", {})
    # Only the active selection contributes to status. A product can
    # leave the selection and return without changing its owner.
    owned = dict.fromkeys(saved.get("owned", ())) | prior
    if saved.get("key") != key or not prior:
        return key, owned, set(), False
    intact = {name for name in prior if _table_matches(folder, saved, name)}
    return key, owned, intact, intact == prior.keys()


def _tables(folder, identity, render, *, modules=("quality_report",)):
    """Publish a derived family once, repairing only files this family owns."""
    key, prior, intact, current = _table_state(folder, identity, modules=modules)
    if current:
        return False
    receipt = folder / "tables.json"
    with TemporaryDirectory(dir=folder) as tmp:
        names = render(Path(tmp))
        for name in names:
            target = folder / name
            if target.is_symlink() or (target.exists() and name not in prior):
                raise FileExistsError(f"unowned results file at {target}")
        # Preserve the first claim of each file in linear time. The
        # current selection remains in the caller's publication order.
        owned = list(prior | dict.fromkeys(names))
        if len(owned) != len(prior):
            # Claim the entire addition after checking all destinations,
            # before publishing any archive a restart needs to replace.
            runs._publish(receipt, dict(owned=owned))
        for name in names:
            if name not in intact:
                (Path(tmp)/name).replace(folder/name)
        runs._publish(receipt, dict(key=key, owned=owned,
                                   files={name: runs._stamp(folder/name) for name in names},
                                   tie_inputs={name: runs._hash(folder/name) for name in names
                                               if name in _TIE_INPUTS}))
    return True


def _flags(folder, completed, samples, owner):
    from .quality_report import write_decisions, write_flags

    filename = "flagged_libraries.tsv"
    folder.mkdir(parents=True, exist_ok=True)
    with runs._exclusive(folder, owner.timeout), owner.setup(workspace=1024 * (len(samples) + len(completed))):
        sources = [Path(job["output"]) for job in completed.values()]

        def render(target):
            write_flags(target/filename, sources, samples)
            write_decisions(target/"decisions.tsv", sources)
            return [filename, "decisions.tsv"]

        inputs = [runs._stamp(src / name) for src in sources for name in ("libraries.tsv", "summary.tsv")]
        _tables(folder, inputs, render)
    return str(folder / filename)


def _measurements(home, state, path, code, owner, staged, pool):
    """Choose the same assay axis for every chromosome, shard and restart.

    Use the sealed observations in this job. A shard still needs its
    unstaged neighbours from the frozen public file. Both supply the
    same signed AD at admitted markers in configured order. Cache the
    O(N) decision with the run and serialize only this census.
    """
    from .variants import Exclusions, _sites, _source

    n = len(state["samples"])

    def stripes(entries, width):
        data = np.empty((width, n, 2), np.int32)
        used = 0
        for _, _, _, depths, _ in _sites(entries, n, Exclusions()):
            data[used] = -1 if depths is None else depths
            used += 1
            if used == width:
                yield data.swapaxes(0, 1)
                used = 0
                owner.progress()
        if used:
            yield data[:used].swapaxes(0, 1)

    def batches(inputs, width, index):
        groups = None
        for name in state["contigs"]:
            if name in staged:
                with records.observation_reader(*runs._product(home, state, name), index_bytes=index) as reader:
                    yield from qc.measurement_tiles(reader, reader.sites, width, owner, pool)
            else:
                # One header and one ordered cursor even for interleaved
                # shards. Do not open it if an earlier tile settles the axis.
                if groups is None:
                    missing = [c for c in state["contigs"] if c not in staged]
                    _, _, groups = inputs.enter_context(_source(path, missing, True))
                _, entries = next(groups)
                yield from stripes(entries, width)
            owner.progress()

    with runs._exclusive(home, owner.timeout, client=owner):
        with owner.setup():
            saved = runs._state(home)
            if saved.get("measurement_code") == code:
                return np.asarray(saved["measurements"], np.int64)
            # At most one observation index beside the open source header.
            index = max((records.estimated_index_bytes(runs._product(home, state, name)[0])
                         for name in staged), default=0)
            header = 512*(n+len(state["contigs"])) if len(staged) < len(state["contigs"]) else 0
            width, space = qc.measurement_space(n, owner.limit-index-header)
        with (owner.setup(workspace=index+header+space), ExitStack() as inputs,
              closing(batches(inputs, width, index)) as tiles):
            source = qc.overlap.representatives(n, tiles)
        saved.update(measurement_code=code, measurements=source.tolist())
        runs._publish(home / "run.json", saved)
        return source


def _estimate(client, job, lookup, pool):
    name, ad, source, product, identity, size, options, measurements = job

    def count(positions, samples):
        return lookup(name, positions, samples, progress=client.progress)

    with ExitStack() as handles:
        with client.setup():
            reader = handles.enter_context(records.observation_reader(ad, source, index_bytes=size))
        fit = qc.analyze(reader, client, options, count, pool=pool, measurements=measurements)
    with client.setup(client.maximum, extra_slot_bytes=2 << 20) as threads:
        write_assessment(product, identity, fit, threads=threads)
    return fit


def _summary(client, folder, identity, fit, reuse, cold_sites, helpers):
    from .quality_report import marker_work, write_tables

    def render(tmp):
        count, scratch = marker_work(fit, cold_sites)
        with _formatters(client, count, scratch, shared=helpers) as distribute:
            return write_tables(tmp, fit, distribute=distribute, progress=client.progress)

    with client.setup():
        rendered = _tables(folder, identity, render)
        return dict(input=len(fit.positions_bp), kept=len(fit.kept), discovery=int(fit.discovery.sum()),
                    span_morgans=float(fit.intervals_morgans.sum()), fallback_bp=int(fit.fallback_bp.sum()),
                    site_applied=fit.sites.applied, site_reason=fit.sites.reason,
                    calibration=fit.fit.diagnostics["status"], marker_incidence=fit.fit.marker_incidence,
                    flags=(
                        int(fit.libraries.flagged.sum()) if fit.libraries is not None else 0),
                    reused=reuse, rendered=rendered, output=str(folder))


def _start(tasks, directory, affinity, path):
    from multiprocessing.util import Finalize

    global _lookup
    os.sched_setaffinity(0, affinity)
    seed_cache(tasks, directory=directory)
    handles = ExitStack()
    _lookup = handles.enter_context(export_counter(path))
    Finalize(None, handles.close, exitpriority=1)


def _in_worker(client, job):
    # Threads start only as granted, and are reused over the chromosome.
    # The owning process pool supervises this interpreter on failure.
    with ThreadPoolExecutor(client.maximum) as pool:
        _estimate(client, job, _lookup, pool)


def _one(home, state, name, lookup, options, code, budget, timeout, target=None, note=None, pool=None,
         owner=None, cold_sites=None, lanes=1, measurements=None):
    ad, source, identity, stored = _locations(home, state, name, options, code)
    product = stored / "assessment"
    folder = stored if target is None else target / ad.stem
    if target is not None and folder.is_symlink():
        raise FileExistsError(f"unexpected quality report link at {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    cancel = owner.cancelled if owner is not None else None
    with (_workload(budget, budget.cpus, budget.capacity, timeout, cancelled=cancel,
                    group=owner, independent=True) as client,
          runs._exclusive(folder, timeout, client=client) as wait):
        start = monotonic()
        reuse = target is not None or product.exists()
        size, transient = _reserve(client, ad, len(state["samples"]), state["bounds"][name],
                                   None if reuse else options)
        helpers = (pool, owner, lanes) if isinstance(pool, ProcessPoolExecutor) else None
        fit = None
        if not reuse:
            job = name, ad, source, product, identity, size, options, measurements
            if helpers is None:
                fit = _estimate(client, job, lookup, pool)
            else:
                # Retire this process assignment before asking the same
                # team to format pages. The checkpoint is the handoff.
                _delegate(pool, owner, client, _in_worker, job)
        client.retired(transient)
        if fit is None:
            with client.setup(client.maximum, workspace=2 << 20, extra_slot_bytes=2 << 20) as threads:
                fit = read_assessment(product, identity, threads=threads)
        result = _summary(client, folder, identity, fit, reuse, cold_sites, helpers)
        if note is not None:
            note.event("quality", contig=name, state="reused" if reuse else "complete",
                       lock_wait_seconds=wait, wall_seconds=monotonic()-start,
                       identity=identity, rendered=result["rendered"], kept=result["kept"])
        return result


@contextmanager
def _team(owner, count, fresh, rows, home, state, options, code, path, ready):
    """Use processes only for enough independent work to repay startup.

    Eight 14M-cell chromosomes ran in about 10 s in separate processes
    against 35–52 s sharing an interpreter. Allow roughly half that work
    per process to cover startup. The owner retains all CPU and RAM
    decisions. Each process reads its own checkpoint and returns a summary.
    """
    if not fresh:
        yield None, count, None
        return
    # Share the inner team with the assay-wide comparison. Retire
    # those threads before starting workers in separate processes.
    with _workers(owner, ThreadPoolExecutor(owner.node.cpus, thread_name_prefix="quality-worker")) as pool:
        measurements = _measurements(home, state, path, code, owner, rows, pool)
        n = len(state["samples"])
        cells = sum(rows[name]["sites"] for name in fresh)*n
        width = min(count, len(fresh), cells // 7_000_000)
        admitted = False
        if width >= 2:
            with owner.setup():
                # Every child must fit beside this optional team. A long
                # saved assessment can cost more to reopen than a new short
                # one costs to fit, even though only the latter uses workers.
                work = 0
                pending = set(fresh)
                for name in rows:
                    ad = _locations(home, state, name, options, code)[0]
                    index, _, length, deep = records.observation_plan(ad)
                    fixed, tile, peak = qc.workspace(n, length, state["bounds"][name],
                                                      owner.limit-index, options if name in pending else None, deep)
                    work = max(work, index+fixed+max(tile, peak))
            # Warm interpreter, header and exported genotype cursor. Reserve
            # pipes, tracker, per-task control channel and open output files.
            interpreter = (192 << 20) + 512*(n+len(state["contigs"]))
            with owner.pool_capacity(width, interpreter, work, descriptors=(8, 10)) as grant:
                width = grant
                admitted = width >= 2
        if not admitted:
            yield pool, count, measurements
            return
    try:
        tasks, directory = ready
        with _workers(owner, ProcessPoolExecutor(
                width, mp_context=mp.get_context("forkserver"), initializer=_start,
                initargs=(tasks, directory, os.sched_getaffinity(0), path))) as pool:
            yield pool, width, measurements
    finally:
        owner.retire_pool(width*interpreter)


def quality(directory, *, budget, contigs=None, timeout_s=600, lanes=None, configured=False, note=None):
    """Analyze and publish independently recoverable chromosomes from public inputs.

    The same grant covers concurrent chromosome owners and all their tile
    and row workers. Prior completed chromosomes
    are read back and their tables repaired without refitting. The family
    analysis needs all configured contigs. Pooled library flags always
    describe the included axis.
    """
    if lanes is not None and (isinstance(lanes, bool) or not isinstance(lanes, int) or lanes < 1):
        raise ValueError("lanes must be a positive integer")
    return _publish(runs._location(directory), Path(directory).resolve(), contigs, budget, timeout_s,
                    lanes=lanes, configured=configured, note=note)


def render_quality(home, state, names, target, *, budget, timeout_s=600):
    """Render checked assessments into a separate QC directory in included order.

    Only the saved settings, observation headers and assessments are needed.
    Each chromosome uses its observation stem. The pooled flags share target.
    """
    target = Path(target).resolve()
    if target.is_relative_to(home):
        raise ValueError("quality report destination cannot be inside the checkpoint directory")
    return _publish(home, target, names, budget, timeout_s, state=state, read_only=True)


def _publish(home, root, contigs, budget, timeout_s, *, state=None, read_only=False, lanes=None, configured=False,
             note=None, flag_names=None):
    with _workload(budget, budget.cpus, budget.capacity, timeout_s, cancelled=Future()) as owner, ExitStack() as writers:
        with owner.setup():
            if state is None:
                state = runs._state(home)
            settings, options, code = _settings(home, state)
            scope = state["contigs"] if configured else state["included"]
            wanted = set(runs._named(contigs, scope, "contigs" if configured else "included contigs"))
            names = [name for name in scope if name in wanted]
            if not read_only:
                runs._check_public(home / "input", state["files"], state["stamps"])
            rows = runs._snapshot(home, state, names)
            for name, row in rows.items():
                if row["state"] != "complete":
                    issue = row.get("error", row["state"])
                    raise ValueError(f"{name} observation checkpoint is not ready ({issue})")
            # Submit long fits first, then saved products. Use the sealed
            # marker counts already in memory, with stable integer ranks.
            sizes = np.fromiter((rows[n]["sites"] for n in names), np.int64)
            fresh, saved = [], []
            for i in (-sizes).argsort(kind="stable"):
                name = names[i]
                product = _locations(home, state, name, options, code)[-1] / "assessment"
                (saved if product.is_file() else fresh).append(name)
            if fresh:
                if read_only:
                    raise ValueError(f"missing quality assessment for {fresh[0]}")
                tasks = qc.kernel_tasks()
                tasks += tuple(variant_tasks(settings["input"]["vcf"]))
        ready = None
        if fresh:
            ready = tasks, prepare(tasks, budget, timeout_s=timeout_s)["directory"]
            if "quality" not in state["code"]:
                runs._record_code(home, "quality", code, timeout_s, writers)

        count = min(len(names), lanes or budget.cpus, budget.cpus)
        path = settings["input"]["vcf"]
        cold_sites = None if fresh else int(sizes.sum())
        with (nullcontext() if read_only else export_counter(path)) as lookup, _team(
                owner, count, fresh, rows, home, state, options, code, path, ready) as (worker_pool, count, measurements):
            with _workers(owner, ThreadPoolExecutor(count, thread_name_prefix="quality-contig")) as team:
                replies = _Replies(owner)
                jobs = {name: replies.submit(team, _one, home, state, name, lookup, options, code, budget,
                                              timeout_s, root if read_only else None, note, worker_pool, owner, cold_sites,
                                              count, measurements)
                        for name in fresh + saved}
                results = {name: replies.result(job) for name, job in jobs.items()}
        completed = {n: results[n] for n in names}
        # An initial joint fit needs all assessments even for one requested
        # chromosome. Its pooled flags follow the active report selection.
        axis = state["included"] if flag_names is None else flag_names
        included = {n: completed[n] for n in axis if n in completed}
        folder = root if read_only else root / "results" / runs._key(list(included)) / "quality"
        flags = _flags(folder, included, state["samples"], owner) if included else None
    return dict(directory=str(root), contigs=completed, flagged_libraries=flags)


@contextmanager
def _open(directory, contig, node, timeout_s, workers):
    home = runs._location(directory)
    with _workload(node, workers, node.capacity, timeout_s) as client, ExitStack() as handles:
        with client.setup():
            state = runs._state(home)
            runs._named([contig], state["contigs"], "contigs")
            _, options, code = _settings(home, state)
            ad, source, identity, folder = _locations(home, state, contig, options, code)
        prepare(("read-emissions", "dosage-frequencies", "marker-mixture"), node, timeout_s=timeout_s)
        size, _ = _reserve(client, ad, len(state["samples"]), state["bounds"][contig])
        with client.setup():
            reader = handles.enter_context(records.observation_reader(ad, source, index_bytes=size))
            fit = read_assessment(folder / "assessment", identity)
        yield fit, reader, client


@contextmanager
def assessment(directory, contig, *, budget=None, timeout_s=600):
    """Reopen one fitted assessment and raw reader for user-selected intervals.

    The caller chooses retained intervals and owns the returned tile arrays.
    """
    node = budget or NodeBudget.application(1)
    with _open(directory, contig, node, timeout_s, 1) as (fit, reader, client), client.setup():
        yield fit, reader


@contextmanager
def evidence_tiles(directory, contig, *, budget, timeout_s=600):
    """Stream retained markers in order, borrowing slots as other readers finish.

    Use the iterator within the context. The grant covers pending batches
    and the current tile. The caller owns any results retained beyond it.
    """
    with _open(directory, contig, budget, timeout_s, budget.cpus) as (fit, reader, client):
        with _workers(client, ThreadPoolExecutor(client.maximum)) as pool:
            with closing(qc.evidence_tiles(fit, reader, client, pool)) as tiles:
                yield fit, reader, tiles
