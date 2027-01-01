"""Isolated execution and read-only result access from Python, without numerical imports."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path


def load_settings(path):
    """Load and validate a Haploom TOML configuration or public inference package directory."""
    from .scenario import read_run_config

    return read_run_config(path)


class Results:
    """Lazy, read-only, multi-root-safe façade across committed M1–M7 run products."""

    def __init__(self, directory, *, checkpoints=None, budget=None, timeout_s=600):
        from .runs import _location

        self.directory = Path(directory).resolve()
        self._checkpoints = Path(checkpoints).resolve() if checkpoints is not None else None
        self.checkpoint_root = self._checkpoints if self._checkpoints is not None else _location(self.directory)
        self._budget = budget
        self._timeout_s = timeout_s

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def status(self, *, contigs=None):
        """Return a read-only, metadata-only snapshot without decoding arrays."""
        from . import runs

        return runs.status(self.directory, contigs=contigs, checkpoints=self._checkpoints)

    def _stage_rows(self, stage, info, *, included_only=False):
        if stage == "init":
            return [dict(state="complete" if "init" in info.get("code", {}) else "missing")]
        if stage == "evidence":
            return list(info.get("contigs", {}).values())
        if stage == "relatedness":
            return [info.get("relatedness", {"state": "missing"})]
        if stage in ("quality", "discovery", "assembly"):
            rows = info.get(stage, {})
            if included_only:
                included = set(info.get("included", ()))
                selected = [row for name, row in rows.items() if name in included]
                return selected or list(rows.values())
            return list(rows.values())
        raise ValueError(f"unknown stage {stage!r}")

    def stage_present(self, stage, contig=None):
        """True iff the requested stage (and optional contig) is complete."""
        info = self.status(contigs=[contig] if contig is not None else None)
        rows = self._stage_rows(stage, info, included_only=(contig is None))
        return bool(rows) and all(r.get("state") == "complete" for r in rows)

    def record_bytes(self, stage, contig=None):
        """Return stored checkpoint byte size for ``stage`` without decoding arrays."""
        info = self.status(contigs=[contig] if contig is not None else None)
        rows = self._stage_rows(stage, info)
        return sum(int(r.get("bytes", 0)) for r in rows if isinstance(r, dict))

    def product_identity(self, stage, contig=None):
        """Return stage code, or the completed per-contig product's binding key.

        A missing, unfinished or incompatible contig has no usable product identity.
        Initialization and relatedness have one run-wide scope.
        """
        if stage not in ("init", "evidence", "quality", "relatedness", "discovery", "assembly"):
            raise ValueError(f"unknown stage {stage!r}")
        info = self.status(contigs=[contig] if contig is not None else None)
        if contig is not None and stage not in ("init", "relatedness"):
            section = "contigs" if stage == "evidence" else stage
            row = info.get(section, {}).get(contig, {})
            return row.get("key") if row.get("state") == "complete" else None
        return info.get("code", {}).get(stage)

    def observations(self, contig, *, partial=False, budget=None, timeout_s=None):
        """Open a budgeted read-only observation reader for ``contig``."""
        from .runs import observations as open_obs

        return open_obs(
            self.checkpoint_root, contig, partial=partial,
            budget=self._budget if budget is None else budget,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )

    def quality(self, contig, *, budget=None, timeout_s=None):
        """Open a budgeted read-only quality assessment for ``contig``."""
        from .quality_stage import assessment

        return assessment(
            self.checkpoint_root, contig,
            budget=self._budget if budget is None else budget,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )

    def relatedness(self, *, outlier=None, budget=None, timeout_s=None):
        """Open a budgeted read-only family/working-map fit."""
        from .family_stage import families

        return families(
            self.checkpoint_root, outlier=outlier,
            budget=self._budget if budget is None else budget,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )

    def discovery(self, contig, *, budget=None, timeout_s=None):
        """Open a budgeted read-only local discovery panel for ``contig``."""
        from .local_stage import panels

        return panels(
            self.checkpoint_root, contig,
            budget=self._budget if budget is None else budget,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )

    @contextmanager
    def assembly(self, contig, *, flags_only=False, budget=None, timeout_s=None):
        """Open a budgeted read-only assembled contig (or metadata-only identity flags)."""
        from . import family_stage, path_store, runs
        from .resources import NodeBudget, _workload

        home = self.checkpoint_root
        node = budget or self._budget or NodeBudget.application(1)
        timeout = self._timeout_s if timeout_s is None else timeout_s
        with _workload(node, node.cpus, node.capacity, timeout) as client:
            with client.setup():
                state = runs._state(home)
                runs._named([contig], state["contigs"], "contigs")
                runs._validate_code(state, state["reuse"], "assembly")
                if "assembly" not in state["code"]:
                    raise ValueError(f"no committed assembly checkpoint for {contig!r}")
                binding = family_stage.binding(home, state, "assembly")
                path = path_store.path(home, state, contig)
                key = path_store.key(state, contig, binding, state["assembly_options"])
                info = path_store.info(path, key)
                if not info.complete:
                    raise ValueError(f"missing or incomplete assembly checkpoint for {contig!r}")
                path_store.require_panels(home, state, contig, binding)
            charged = (4 << 20) + (info.index_bytes if flags_only else info.decoded_bytes)
            with client.setup(workspace=charged):
                if flags_only:
                    yield path_store.flags(path, key)
                else:
                    with client.expand(client.maximum, 2 << 20) as slots:
                        result = path_store.read(path, key, threads=slots)
                    yield result


def open_results(directory, *, checkpoints=None, budget=None, timeout_s=600):
    """Open a read-only ``Results`` view over a managed Haploom run directory."""
    return Results(directory, checkpoints=checkpoints, budget=budget, timeout_s=timeout_s)


def run(source, *, output=None, checkpoints=None, cores=None, memory_limit=None, stop_after=None,
        contigs=None, exclude=None, lanes=None, scratch=None, progress_minutes=None, timeout_s=600,
        reuse_records=None, profile=None, in_process=False, outlier_rate=None, feedback_rounds=None):
    """Fit observations and QC for a variant or simulation configuration, or resume.

    Stop at init, evidence, quality, relatedness, discovery or assembly. The
    last three estimate an outlier rate unless supplied explicitly.

    Discovery and assembly reuse a committed joint fit for a selected
    subset. Each assembly entry names its own output directory. A full
    invocation publishes the combined tables. Use the report command
    to gather completed subsets without fitting.

    Return the public command's JSON result as a dictionary. Only explicit
    in_process=True adopts the numerical policy in this interpreter. A
    caller with incompatible preloaded pools must use the default isolation.
    Pass a sequence for contigs, exclude and reuse_records. An empty
    exclusion list restores the analysis of all configured contigs.
    """
    def selection(key, value):
        if value is None:
            return None
        if isinstance(value, str):
            raise ValueError(f"supply a list of {key}")
        items = tuple(value)
        if not items and key != "exclude":
            raise ValueError(f"supply a list of {key}")
        return items

    contigs = selection("contigs", contigs)
    exclude = selection("exclude", exclude)
    reuse_records = selection("reuse_records", reuse_records)
    if feedback_rounds is not None:
        from .scenario import _normalize_feedback_rounds

        if stop_after is not None and stop_after != "assembly":
            raise ValueError("use --feedback-rounds with an assembly stop")
        feedback_rounds = _normalize_feedback_rounds(feedback_rounds)
    if in_process:
        from .bootstrap import configure

        configure()
        from .runs import run as execute

        try:
            return execute(source, output=output, checkpoints=checkpoints, cores=cores, memory_limit=memory_limit,
                           stop_after=stop_after, contigs=contigs, exclude=exclude, lanes=lanes, scratch=scratch,
                           progress_minutes=progress_minutes, timeout_s=timeout_s,
                           reuse_records=reuse_records, profile=profile, outlier_rate=outlier_rate,
                           feedback_rounds=feedback_rounds)
        except FileExistsError as exc:
            # A conflicting output is a usage error (CLI status 2).
            raise ValueError(str(exc)) from exc

    command = [sys.executable, "-P", "-m", "haploom", "run", str(Path(source).resolve())]
    for key, value in (("--output", output), ("--checkpoints", checkpoints), ("--cores", cores),
                       ("--memory-limit", memory_limit), ("--stop-after", stop_after), ("--lanes", lanes),
                       ("--outlier-rate", outlier_rate), ("--feedback-rounds", feedback_rounds),
                       ("--scratch", scratch), ("--progress-minutes", progress_minutes), ("--timeout-s", timeout_s)):
        if value is not None:
            command.extend((key, str(value)))
    for key, value in (("--contigs", contigs), ("--exclude", exclude), ("--reuse-records", reuse_records)):
        if value is not None:
            command.extend([f"{key}={item}" for item in value] if value and key != "--reuse-records"
                           else [key, *value])
    if profile is not None:
        command.append("--profile" if profile else "--no-profile")
    # Execute the same importable package even when the caller changes
    # directory. Never search the user's current directory for __main__.
    root = str(Path(__file__).resolve().parents[1])
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([root, *paths]))
    result = subprocess.run(command, text=True, capture_output=True, env=env)
    if result.returncode:
        error = {2: ValueError, 3: OSError, 4: MemoryError, 5: TimeoutError,
                 6: BlockingIOError, 130: InterruptedError}
        raise error.get(result.returncode, RuntimeError)(result.stderr.strip() or f"exit {result.returncode}")
    if result.stderr:
        sys.stderr.write(result.stderr)
    return json.loads(result.stdout)
