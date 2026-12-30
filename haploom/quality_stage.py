"""Fit and reopen quality-controlled evidence from a managed observation run."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from . import quality as qc
from . import records, runs
from .kernels import prepare, variant_tasks
from .observations import read_inference
from .quality_store import read_assessment, write_assessment
from .resources import NodeBudget, _workers, _workload
from .variants import export_counter

_MODULES = ("quality", "quality_stage", "quality_store", "site_quality", "sample_quality",
            "read_dependence", "emissions", "dosages", "evidence", "variants", "records")


def _locations(home, state, name, options, code):
    ad, source = runs._product(home, state, name)
    identity = runs._key([source, options, code])
    folder = runs._quality_folder(ad)
    return ad, source, identity, folder


def _reserve(client, ad, samples, span, fit_options=None):
    with client.setup():
        size, n, length = records.index_plan(ad)
        if n != samples:
            raise ValueError(f"missing or incompatible observations at {ad}")
        resident, unit, peak = qc.workspace(n, length, span, client.limit - size, fit_options)
        held = resident + size
    if held + unit > client.limit:
        raise MemoryError(f"need {held + unit} bytes for one chromosome of evidence")
    deadline = monotonic() + client.timeout
    while not client.reserve(held, unit, peak=peak):
        client.wait(deadline)
    return size


def _settings(home, state, through="quality"):
    if "evidence" not in state["code"]:
        raise ValueError("prepare the observation checkpoints before quality analysis")
    current = runs._validate_code(state, state["reuse"], through)
    settings = read_inference(home / "input")
    return settings, runs._quality_options(settings), state["code"].get("quality", current["quality"])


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
    intact = {name for name, stamp in prior.items()
              if stamp and (folder/name).is_file() and runs._stamp(folder/name) == stamp}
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
                                   files={name: runs._stamp(folder/name) for name in names}))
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


def _one(home, state, name, lookup, options, code, budget, timeout, target=None, note=None, pool=None):
    from .quality_report import write_tables

    ad, source, identity, stored = _locations(home, state, name, options, code)
    product = stored / "assessment"
    folder = stored if target is None else target / ad.stem
    if target is not None and folder.is_symlink():
        raise FileExistsError(f"unexpected quality report link at {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    with runs._exclusive(folder, timeout) as wait, _workload(budget, budget.cpus, budget.capacity, timeout) as client:
        start = monotonic()
        # A lost product after report preflight must surface as a read failure.
        reuse = target is not None or product.exists()
        size = _reserve(client, ad, len(state["samples"]), state["bounds"][name], None if reuse else options)
        if reuse:
            with client.setup(budget.cpus, workspace=2 << 20, extra_slot_bytes=2 << 20) as threads:
                fit = read_assessment(product, identity, threads=threads)
        else:
            def count(positions, samples):
                return lookup(name, positions, samples)

            with ExitStack() as handles:
                with client.setup():
                    reader = handles.enter_context(records.observation_reader(ad, source, index_bytes=size))
                if pool is None:
                    fit = qc.analyze(reader, client, options, count)
                else:
                    fit = qc.analyze(reader, client, options, count, pool=pool)
            with client.setup(budget.cpus, extra_slot_bytes=2 << 20) as threads:
                write_assessment(product, identity, fit, threads=threads)
        with client.setup():
            rendered = _tables(folder, identity, lambda tmp: write_tables(tmp, fit))
            if note is not None:
                note.event("quality", contig=name, state="reused" if reuse else "complete",
                           lock_wait_seconds=wait, wall_seconds=monotonic()-start, identity=identity,
                           rendered=rendered, kept=len(fit.kept))
            return dict(input=len(fit.positions_bp), kept=len(fit.kept), discovery=int(fit.discovery.sum()),
                        span_morgans=float(fit.intervals_morgans.sum()), fallback_bp=int(fit.fallback_bp.sum()),
                        calibration=fit.fit.diagnostics["status"], flags=(
                            int(fit.libraries.flagged.sum()) if fit.libraries is not None else 0),
                        reused=reuse, rendered=rendered, output=str(folder))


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
             note=None):
    with _workload(budget, 1, budget.capacity, timeout_s) as owner, ExitStack() as writers:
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
                if options["site_filter"]:
                    tasks += tuple(variant_tasks(settings["input"]["vcf"]))
        if fresh:
            prepare(tasks, budget, timeout_s=timeout_s)
            if "quality" not in state["code"]:
                runs._record_code(home, "quality", code, timeout_s, writers)

        count = min(len(names), lanes or budget.cpus, budget.cpus)
        worker_ctx = (
            _workers(owner, ThreadPoolExecutor(max(1, budget.cpus), thread_name_prefix="quality-worker"))
            if fresh
            else nullcontext(None)
        )
        with (nullcontext() if read_only else export_counter(settings["input"]["vcf"])) as lookup:
            with worker_ctx as worker_pool, _workers(
                owner, ThreadPoolExecutor(count, thread_name_prefix="quality-contig")
            ) as team:
                jobs = {team.submit(_one, home, state, name, lookup, options, code, budget, timeout_s,
                                    root if read_only else None, note, worker_pool): name for name in fresh + saved}
                results = {}
                for job in as_completed(jobs):
                    results[jobs[job]] = job.result()
        completed = {n: results[n] for n in names}
        included = {n: completed[n] for n in state["included"] if n in completed}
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
        prepare(("read-emissions", "dosage-frequencies"), node, timeout_s=timeout_s)
        size = _reserve(client, ad, len(state["samples"]), state["bounds"][contig])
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
