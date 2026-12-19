"""``haplotypes copy``: a new run folder holding an existing run's records up to a chosen stage.

Checkpoint containers are append-only and never replace a record, so a run folder cannot be taken back to an earlier
stage. A copy does that without touching the original: stages.copying chooses the records, store.copying writes them
into new containers, and the new folder gets the run's settings with its own output path. The folder is built beside
its destination and renamed into place when complete, so an interrupted copy never looks like a run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.errors import ResourceError, SettingsError
from ..core.files import atomic_path

__all__ = ["RECEIPT", "copy_command", "copy_run", "receipt"]

RECEIPT = "copied_from.json"
_HEADROOM_BYTES = 64 << 20
# The last stage before one whose package also owns later records (stages.copying.divided_packages).
DIVIDED_ALTERNATIVE = {"selection": "discovery", "painting": "assembly"}


def receipt(directory: str | Path) -> dict[str, Any] | None:
    """Where a copied run folder came from; None for a folder that is not a copy."""
    path = Path(directory) / RECEIPT
    return json.loads(path.read_text()) if path.is_file() else None


def _check_destination(source: Path, destination: Path) -> None:
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise SettingsError(f"{destination}: the copy needs a new or empty directory")
    if source == destination or source in destination.parents or destination in source.parents:
        raise SettingsError(f"{destination}: a copy cannot be inside its source run, or contain it")


def _write_settings(
    source: Path, destination: Path, target: Path, known: Sequence[str], contigs: Sequence[str]
) -> list[str] | None:
    """Write the run's settings and contig selections with the copy's own paths; return the contigs of the selection
    the copy will analyse (None: every contig).

    ``target`` is the folder being built, ``destination`` the path it will have; ``known`` are the run's contigs and
    ``contigs`` the copied ones. The selection the original last ran (run.exclude_contigs) stays the copy's when it
    includes a copied contig; otherwise the copy analyses every contig. The folders of the original's other
    selections are kept on the same condition."""
    from ..contracts.contigs import AnalysisContigs
    from ..stages.analysis import output_directory
    from .settings.load import load_settings, write_settings

    settings = load_settings(source / "config.toml", check_files=False)
    active = source / "analysis_selection.json"
    selection = json.loads(active.read_text()) if active.is_file() else None
    excluded = tuple(settings.run.exclude_contigs if selection is None else selection["excluded_contigs"])
    chosen = set(contigs)
    if not chosen - set(excluded):
        excluded, selection = (), None

    def _strip_transient_execution(execution):
        return replace(
            execution,
            cores="auto",
            scratch=None,
            memory_limit="auto",
            max_contigs=0,
            serial=False,
            contig_lanes="auto",
            reuse_records=(),
        )

    settings = replace(
        settings,
        # A copy exists to be continued: where the original was told to stop and its node-local execution
        # flags are not settings of the copied run.
        run=replace(settings.run, output=destination, checkpoints=None, stop_after="", exclude_contigs=excluded),
        execution=_strip_transient_execution(settings.execution),
    )
    write_settings(settings, target / "config.toml")
    if (source / "output_selection.json").is_file():
        shutil.copyfile(source / "output_selection.json", target / "output_selection.json")
    for path in sorted(source.glob("analyses/*/analysis_contigs.json")):
        if chosen & set(json.loads(path.read_text())["included_contigs"]):
            relative = path.relative_to(source)
            (target / relative).parent.mkdir(parents=True)  # a selection's folder holds its outputs, which stay behind
            shutil.copyfile(path, target / relative)
            analysis_config = path.parent / "config.toml"
            if analysis_config.is_file():
                analysis_settings = load_settings(analysis_config, check_files=False)
                analysis_settings = replace(
                    analysis_settings,
                    run=replace(analysis_settings.run, output=destination, checkpoints=None, stop_after=""),
                    execution=_strip_transient_execution(analysis_settings.execution),
                )
                write_settings(analysis_settings, target / analysis_config.relative_to(source))
    if selection is not None:
        recorded_out = Path(selection["output_directory"])
        if recorded_out == source:
            selection["output_directory"] = str(destination)
        elif recorded_out.is_relative_to(source):
            selection["output_directory"] = str(destination / recorded_out.relative_to(source))
        else:
            selection["output_directory"] = str(output_directory(destination, AnalysisContigs(tuple(known), excluded)))
        (target / active.name).write_text(json.dumps(selection, indent=2) + "\n")
    return [name for name in known if name not in excluded] if excluded else None


def copy_run(
    source: str | Path,
    destination: str | Path,
    *,
    through: str,
    contigs: Sequence[str] | None = None,
    cores: int | None = None,
) -> dict[str, Any]:
    """Copy ``source``'s records up to ``through`` into the new run folder ``destination``; return its receipt.

    ``contigs`` limits the copy to those contigs and what their kept records were computed from (stages.copying).
    The source may be partial or still running: each container contributes its records committed so far."""
    from .run import _load_recorded_settings

    source, destination = Path(source).expanduser().resolve(), Path(destination).expanduser().resolve()
    if not source.is_dir():
        raise SettingsError(f"{source}: no such run directory")
    _check_destination(source, destination)
    recorded = _load_recorded_settings(source, cores)  # also fixes the numerical policy and checks the release

    from concurrent.futures import Future, ThreadPoolExecutor

    from ..contracts.contigs import AnalysisContigs
    from ..results.paths import RunPaths
    from ..stages import copying
    from ..stages.analysis.records import DEFINITION
    from ..store.copying import copied_bytes, copy_records, verified_records
    from ..store.identity import source_digest
    from ..store.store import CheckpointStore
    from . import reuse
    from .run import resolve_cores

    checkpoints = RunPaths.from_directory(source).checkpoints
    if not checkpoints.is_dir():
        raise SettingsError(f"{source}: run has not been initialized; use haplotypes init")
    store = CheckpointStore(checkpoints)
    manifest = store.manifest("run")
    if manifest is None:
        raise SettingsError(f"{source}: run has not been initialized; use haplotypes init")
    known = tuple(manifest["contigs"])
    selected = known if contigs is None else tuple(contigs)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(known):
        raise SettingsError(f"copy contigs must be unique names from: {', '.join(known)}")

    files = {name: store.contig(name) for name in known}
    workers = max(1, min(resolve_cores(recorded), len(files) + 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        run_records = verified_records(store.run)
        records = dict(zip(files, pool.map(verified_records, files.values()), strict=True))
        chosen = set(selected)
        analyses = {"": AnalysisContigs(known)}
        for key in store.run.keys(DEFINITION):
            document = store.control(key)
            analysis = AnalysisContigs(known, tuple(document["excluded_contigs"]))
            if chosen & set(analysis.included):
                analyses[key.removeprefix(DEFINITION)] = analysis
        plan = copying.select(
            through, selected, analyses, run_records, records,
            adopt_rate=recorded.genetic_map.rate_estimate == "adopt",
        )
        size = copied_bytes(plan.run) + sum(copied_bytes(chosen) for chosen in plan.contigs.values())
        destination.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(destination.parent).free
        if size + _HEADROOM_BYTES > free:
            raise ResourceError(f"{destination}: the copy needs {size / 2**30:.2f} GiB and {free / 2**30:.2f} are free")

        target = destination.parent / f".{destination.name}.copying-{os.getpid()}-{os.urandom(4).hex()}"
        target.mkdir()
        jobs: list[Future[None]] = []
        try:
            new = CheckpointStore(target / "checkpoints")
            jobs.append(pool.submit(copy_records, store.run, plan.run, new.run.path))
            jobs += [
                pool.submit(copy_records, files[name], chosen, new.contig(name).path)
                for name, chosen in plan.contigs.items() if chosen
            ]
            for job in jobs:
                job.result()
            packages = copying.reused_packages(plan)
            remembered = reuse.copy_state(checkpoints, new.root, packages)
            marker = checkpoints / "markers/init.done"
            if marker.is_file():
                (target / "checkpoints/markers").mkdir()
                shutil.copyfile(marker, target / "checkpoints/markers/init.done")
            analysed = _write_settings(source, destination, target, known, selected)
            active_analysis = (
                None
                if analysed is None
                else AnalysisContigs(known, tuple(c for c in known if c not in analysed))
            )
            document = dict(
                schema=1,
                source=str(source),
                through=through,
                contigs=list(selected),
                all_contigs=set(selected) == set(known),
                analysed=analysed,
                unfinished=copying.unfinished(through, selected, plan, analysis=active_analysis),
                records=len(plan.run) + sum(map(len, plan.contigs.values())),
                stored_bytes=size,
                same_code=(
                    set(remembered) >= set(packages)
                    and all(digest == source_digest() for digest in remembered.values())
                ),
                copied_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            with atomic_path(target / RECEIPT) as temporary:
                temporary.write_text(json.dumps(document, indent=2) + "\n")
            os.rename(target, destination)  # replaces an empty directory
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            shutil.rmtree(target, ignore_errors=True)
            raise
    return document


def copy_command(args: argparse.Namespace) -> int:
    """Copy a run and print what the copy holds and how to continue it."""
    document = copy_run(
        args.run_directory, args.destination, through=args.through, contigs=args.contigs, cores=args.cores
    )
    from ..stages.copying import divided_packages  # after copy_run has fixed the numerical policy

    destination = Path(args.destination).expanduser().resolve()
    which = "every contig" if document["all_contigs"] else ", ".join(document["contigs"])
    print(
        f"Copied {which} up to {document['through']} into {destination}: {document['records']} records, "
        f"{document['stored_bytes'] / 2**20:.0f} MiB"
    )
    for name, stage in document["unfinished"].items():
        print(f"  {name}: {stage} was not finished in the source; the copy continues from what it had")
    reuse = "" if document["same_code"] else " --reuse-records all"
    if reuse:
        print("  The copied records were made by other code; --reuse-records all accepts them as they are.")
        divided = divided_packages(document["through"])
        if divided:
            print(
                f"  {' and '.join(divided)} code is used both before and after this point. If you changed it, make the "
                f"copy through {DIVIDED_ALTERNATIVE[document['through']]} instead."
            )
    config = destination / "config.toml"
    analysed = document["analysed"]
    if analysed is not None:
        print(f"  The copy keeps the original's contig selection: it analyses {', '.join(analysed)}.")
    if document["all_contigs"]:
        print(f"Continue: haplotypes run {config}{reuse}", flush=True)
        return 0
    print("  Other contigs: only the records that these results, or the run-wide ones they use, were computed from.")
    if document["through"] in ("relatedness", "discovery", "selection"):  # discovery reads the pooled pilot
        for contig in document["contigs"]:
            if analysed is None or contig in analysed:
                print(f"Continue: haplotypes reconstruct {config} --contig {contig}{reuse}")
    whole = "Every contig" if analysed is None else "The whole selection"
    print(f"{whole}: haplotypes run {config}{reuse}", flush=True)
    return 0
