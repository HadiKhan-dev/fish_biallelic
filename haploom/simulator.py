"""Recoverable simulation and portable observation packages, independent of inference."""

import csv
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .drawing import draw_contigs
from .experiment import Experiment
from .locking import _lock
from .observations import join_parts, write_inference, write_part
from .resources import NodeBudget, _workload, resolve_cpus
from .scenario import read_scenario
from .truth import project_truth, read_truth, write_truth
from .variants import VCF, VariantBlock

_GENERATORS = (
    "_arrays artefacts cohorts coordinates descent drawing draw_workers experiment extra_reads genealogy "
    "genetic_map libraries long_reads material molecules observations paired_reads pedigree "
    "readout scenario simulation simulator sites stocks structure truth variants"
).split()


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check(path, wanted):
    if not path.is_file() or _digest(path) != wanted:
        raise ValueError(f"missing or changed simulation file {path}")


def _write(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, allow_nan=False, default=str, separators=(",", ":"))
        out.write("\n")


def _read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _design(options):
    """Preserve roles and ordering. File identity is determined by content."""
    design = dict(options)
    for key in ("pedigree", "generating_map"):
        path = options.get(key)
        if isinstance(path, dict):
            design[key] = dict.fromkeys(path)
        elif isinstance(path, (str, Path)):
            design[key] = None
    for section, key in (("source", "file"), ("sites", "positions")):
        if isinstance(options.get(section, {}).get(key), (str, Path)):
            design[section] = options[section] | {key: None}
    return design


def _identity(settings, replicate, recorded=None):
    """Bind ordered generating inputs and code, independently of resource limits."""
    options = settings["simulation"]
    names = settings["input"]["contigs"]
    source = options.get("source", {})
    # Explicit reuse of a sealed package can work without the generating
    # files. When an input is available, compare its actual content too.
    def material(path, prior):
        if prior is not None and not Path(path).exists():
            return prior
        return _digest(path)

    known = recorded or {}
    files = {}
    for key, value in (("pedigree", options.get("pedigree")), ("map", options.get("generating_map")),
                       ("sites", options.get("sites", {}).get("positions"))):
        if isinstance(value, (str, Path)):
            files[key] = material(value, known.get(key))
        elif isinstance(value, dict):
            files[key] = {k: material(path, known.get(key, {}).get(k)) for k, path in value.items()}
    if source.get("kind") == "file":
        directory = Path(source["file"])
        cached = known.get("templates", {})
        files["templates"] = {name: material(directory / f"{name}.npz", cached.get(name)) for name in names}
        labels = directory / "haplotypes.tsv"
        if labels.exists() or "labels" in known:
            files["labels"] = material(labels, known.get("labels"))

    if recorded is not None:
        return None, files

    # Resume across an incomplete draw requires identical executing code.
    code = {name: _digest(Path(__file__).with_name(name + ".py")) for name in _GENERATORS}
    payload = json.dumps([_design(options), names, replicate, files, code, np.__version__],
                         default=str, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest(), files


def _record(plan, identity, files):
    return dict(version=1, identity=identity, inputs=files, design=plan.options, replicate=plan.replicate,
                requested_seed=plan.requested_seed, seed=plan.seed, contigs=plan.contigs, lengths=plan.lengths,
                samples=plan.samples, observed_rows=plan.observed_rows.tolist(), individuals=plan.individuals,
                parents=plan.parent_rows.tolist(), cohort=plan.cohort.tolist(), founders=plan.founders,
                stocks=plan.stocks.records if plan.stocks else (),
                founder_stocks=plan.stocks.order if plan.stocks else (),
                source_populations=plan.populations, source_haplotypes=plan.labels[0],
                source_individuals=plan.labels[1])


def _pedigree(path, plan):
    with path.open("x", newline="", encoding="utf-8") as out:
        table = csv.writer(out)
        table.writerow(("sample", "individual", "cohort", "parent1", "parent2"))
        n = len(plan.founders)
        for alias, row in zip(plan.samples, plan.observed_rows, strict=True):
            parents = plan.offspring[row - n][1:] if row >= n else ("", "")
            table.writerow((alias, plan.individuals[row], int(plan.cohort[row]), *parents))


def _work(path):
    return path.with_name(f".{path.name}.simulating")


def _unused(path):
    if os.path.lexists(path) and (path.is_symlink() or not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"use a new or empty output directory: {path}")


def simulation_status(directory):
    """Read the last fully committed chromosome names, including during a run."""
    root = Path(directory).absolute()
    final = root / "truth" / "manifest.json"
    workspace = _work(root)
    if final.exists():
        data = _read(final)
        complete = data["contigs"]
        state = "complete"
    else:
        data = _read(workspace / "plan.json")
        complete = [name for i, name in enumerate(data["contigs"]) if (workspace / str(i) / "done.json").exists()]
        state = "in_progress"
    return dict(state=state, seed=data["seed"], replicate=data["replicate"], contigs=data["contigs"],
                completed=complete, samples=len(data["samples"]))


@contextmanager
def _checkpoint(part, name, sites):
    """One atomic rename publishes a closed BCF body and its private record."""
    with TemporaryDirectory(dir=part.parent) as temporary:
        stage = Path(temporary) / "draw"
        stage.mkdir()
        yield stage
        _write(stage / "done.json", dict(contig=name, sites=sites,
                                         ad=_digest(stage / "ad.bgz"), truth=_digest(stage / "truth.npz")))
        stage.rename(part)


def _save(part, plan, obs, truth):
    with _checkpoint(part, obs.contig, len(obs.positions_bp)) as stage:
        write_truth(stage / "truth.npz", plan, truth)
        # Parts are named by their zero-based index in the complete BCF
        # dictionary. No need to serialize the entire header for each part.
        write_part(stage / "ad.bgz", plan.samples, int(part.name), plan.lengths[obs.contig], obs)


def _saved(part, name):
    row = _read(part / "done.json")
    if row["contig"] != name:
        raise ValueError("checkpoint chromosome order changed")
    _check(part / "ad.bgz", row["ad"])
    _check(part / "truth.npz", row["truth"])
    return row


def _delivered(contig, progress):
    if progress:
        progress(contig)


def _publish(root, plan, settings, record, parts, slots):
    with TemporaryDirectory(dir=root.parent) as temporary:
        stage = Path(temporary) / "package"
        private = stage / "truth"
        private.mkdir(parents=True)
        _pedigree(private / "pedigree.csv", plan)
        for i, part in enumerate(parts.values()):
            os.link(part / "truth.npz", private / f"contig_{i:06d}.npz")
        public = write_inference(stage, settings, qc=plan.qc)
        join_parts(stage / "observations.bcf", plan.samples, plan.lengths,
                   (p / "ad.bgz" for p in parts.values()), threads=slots)
        files = (*public, "observations.bcf", "observations.bcf.csi", "truth/pedigree.csv")
        checks = {name: _digest(stage / name) for name in files}
        for i, part in enumerate(parts.values()):
            checks[f"truth/contig_{i:06d}.npz"] = _read(part / "done.json")["truth"]
        _write(private / "manifest.json", dict(record, files=checks))
        _unused(root)
        stage.rename(root)


def _retire(workspace, parts):
    # Nothing is retired until the complete BCF, index and linked truth
    # have been published. Unknown files are never recursively removed.
    try:
        for part in parts.values():
            for name in ("ad.bgz", "truth.npz", "done.json"):
                (part / name).unlink()
            part.rmdir()
        (workspace / "plan.json").unlink()
        workspace.rmdir()
    except OSError as error:
        import warnings

        warnings.warn(f"package complete, remaining simulator scratch in {workspace}: {error}", stacklevel=2)


def simulate_to_directory(config, directory, *, replicate=0, cpus=None, memory_bytes=None,
                          resume=False, progress=None, budget=None, reuse=None, timeout_s=600):
    """Publish a self-contained simulation directory, or resume its incomplete draw.

    config is a scenario TOML path or the result of read_scenario(). The
    optional progress(contig) callback runs after that chromosome is durable.
    Resume accepts a different execution grant but the same realized family,
    generating inputs, software and replicate. Return the absolute output path.
    """
    root = Path(directory).absolute()
    _unused(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    workspace = _work(root)
    settings = config if isinstance(config, dict) else read_scenario(config)
    execution = settings.get("execution", {})
    if cpus is None:
        cpus = execution.get("cores", budget.cpus if budget else None)
    cpus = resolve_cpus(cpus)
    if memory_bytes is None:
        memory_bytes = execution.get("memory_limit")
    if budget is None:
        budget = NodeBudget.application(cpus, memory_bytes, scratch=execution.get("scratch"))
        memory_bytes = budget.memory_bytes
    limit = budget.capacity if memory_bytes is None else min(memory_bytes, budget.capacity)
    if limit <= 0:
        raise MemoryError("no memory available to draw the experiment")
    if reuse is not None:
        if resume or workspace.exists():
            raise ValueError("reuse needs a fresh destination without a partial draw")
        with _workload(budget, cpus, limit, timeout_s) as client, client.setup():
            archived = VerifiedSimulation(reuse)
            data = archived.manifest
            # Explicit reuse keeps the original draw even if the generating
            # implementation has changed. Keep source and stock order significant.
            current = [_design(settings["simulation"]), settings["input"]["contigs"], replicate]
            prior = [_design(data["design"]), data["contigs"], data["replicate"]]
            if json.dumps(current, default=str) != json.dumps(prior):
                raise ValueError("different generating design, contig order or replicate")
            _, inputs = _identity(settings, replicate, data["inputs"])
            if inputs != data["inputs"]:
                raise ValueError("a generating input changed since the requested draw")
            return _copy(archived, root, settings)

    # Plan and validate before creating any recovery workspace. In particular,
    # an invalid source must not prevent retrying the same destination.
    from .genetic_map import map_memory

    generating = settings["simulation"].get("generating_map")
    with _workload(budget, cpus, limit, timeout_s) as client:
        with client.setup():
            retained, peak = map_memory(generating, settings["input"]["contigs"], generating=True)
        if generating:
            from .kernels import prepare

            prepare("map", budget, cpus=cpus, memory_bytes=limit, timeout_s=timeout_s)
        with client.setup(workspace=peak, retain=retained):
            marker = workspace / "plan.json"
            if resume and not marker.is_file():
                raise ValueError(f"no incomplete simulation for {root}")
            if not resume and workspace.exists():
                raise FileExistsError(f"simulation already started, use --resume for {root}")
            identity, inputs = _identity(settings, replicate)
            record = _read(marker) if resume else None
            if resume and record["identity"] != identity:
                raise ValueError("cannot resume with different simulation inputs, code or replicate")
            plan = Experiment(settings["simulation"], contigs=settings["input"]["contigs"],
                              replicate=replicate, realized_seed=record["seed"] if resume else None)
            if any(length > np.iinfo(np.int32).max for length in plan.lengths.values()):
                raise ValueError("BCF requires chromosome lengths representable as signed int32")
            if not resume:
                record = _record(plan, identity, inputs)
                with TemporaryDirectory(dir=root.parent) as temporary:
                    stage = Path(temporary) / "plan"
                    stage.mkdir()
                    _write(stage / "plan.json", record)
                    stage.rename(workspace)
        return _draw_package(root, workspace, plan, settings, record, client, progress, peak)


def _draw_package(root, workspace, plan, settings, record, client, progress, peak):
    # The immutable plan names this draw until the package has been
    # published. A peer may have opened the plan just before retirement.
    with (workspace / "plan.json").open("r+b") as marker:
        _lock(marker)
        with client.setup():
            _unused(root)
            parts = {name: workspace / str(i) for i, name in enumerate(plan.contigs)}
            missing = []
            for name, part in parts.items():
                if part.exists():
                    _saved(part, name)
                else:
                    missing.append(name)

        def save(name, *result):
            # In a process pool the worker has already committed this
            # part. The progress callback always runs in the caller.
            if result:
                _save(parts[name], plan, *result)
            _delivered(name, progress)

        if missing and client.held:
            from .drawing import _reservation
            from .genetic_map import load_map

            # Only the completed plan knows the chromosome reservations.
            # If two maps strand each other, release ours and admit it
            # again together with room for the largest outstanding draw.
            needed = max(_reservation(plan, name)[0] for name in missing)
            if not client.fits_after_drain(needed):
                retained = client.held
                plan.genetic_map = None
                client.retired(retained)
                with client.setup(workspace=max(peak, retained + needed), retain=retained):
                    if _identity(settings, plan.replicate)[0] != record["identity"]:
                        raise ValueError("generating inputs changed while waiting for memory")
                    plan.genetic_map = load_map(plan.options["generating_map"],
                                                fallback_cm_per_mb=plan.options.get("generating_rate_cm_per_mb", 5.0))

        if missing:
            draw_contigs(plan, emit=save, cpus=client.maximum, memory_bytes=client.limit - client.held,
                         budget=client.node, contigs=missing, timeout_s=client.timeout, _parts=parts)
        with client.setup(client.maximum) as slots:
            _publish(root, plan, settings, record, parts, slots)
            _retire(workspace, parts)
    return root


def _check_alleles(obs):
    if isinstance(obs, VariantBlock):
        sites = len(obs.positions_bp)
        if obs.ref != "A" * sites or obs.alt != "C" * sites:
            raise ValueError("expected the simulated A/C allele labels in REF/ALT order")


class VerifiedSimulation:
    """Open a completed package for evaluation, without the generating files.

    Read and check the files once. Keep the package unchanged while in use.
    Only the explicit evaluation path should open private truth. Use one
    instance per reader and a with block to close its lazy indexed handle.
    """

    def __init__(self, directory):
        self.root = Path(directory).absolute()
        self.manifest = data = _read(self.root / "truth" / "manifest.json")
        if data["version"] != 1:
            raise ValueError("unknown simulation version")
        self.indices = {name: i for i, name in enumerate(data["contigs"])}
        for path, digest in data["files"].items():
            _check(self.root / path, digest)

        self._reader = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def truth_path(self, contig):
        """Resolve a verified archive for planning a bounded evaluation."""
        if contig not in self.indices:
            raise ValueError(f"unknown simulated contig {contig!r}")
        return self.root / "truth" / f"contig_{self.indices[contig]:06d}.npz"

    def truth(self, contig, *, fields=None):
        """Read requested private arrays in original order, checking their axes."""
        if fields is not None:
            fields = {"samples", "contig"}.union((fields,) if isinstance(fields, str) else fields)
        full = read_truth(self.truth_path(contig), fields=fields)
        if str(full["contig"]) != contig or full["samples"].tolist() != self.manifest["samples"]:
            raise ValueError("private record does not match the simulation")
        return full

    def truth_for(self, observations):
        """Check the actual retained AD, including sample order, before returning filtered truth."""
        _check_alleles(observations)
        name = observations.contig
        bp = observations.positions_bp
        subset = project_truth(self.truth(name), observations.samples, bp)
        if observations.ad.shape != (len(observations.samples), len(bp), 2):
            raise ValueError("observation axes do not match")
        if not len(bp):
            return subset
        if self._reader is None:
            self._reader = VCF(str(self.root / "observations.bcf"))
            if self._reader.samples != self.manifest["samples"]:
                self.close()
                raise ValueError("observation sample order does not match the manifest")
        rows = subset["sample_indices"]
        cursor = 0
        for record in self._reader(name):
            if record.POS < bp[cursor]:
                continue
            if (record.POS != bp[cursor] or record.REF != "A" or record.ALT != ["C"]
                    or not np.array_equal(record.format("AD")[rows], observations.ad[:, cursor])):
                raise ValueError(f"observed counts or marker differ at {name}, bp {bp[cursor]}")
            cursor += 1
            if cursor == len(bp):
                return subset
        raise ValueError("observation markers absent from BCF")


def copy_simulation(source, destination):
    """Preserve all initializer products even if analysis will select a subset."""
    return _copy(VerifiedSimulation(source), Path(destination).absolute())


def _copy(original, root, settings=None):
    _unused(root)
    if _work(root).exists():
        raise FileExistsError("destination has a partial simulation")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "copy"
        (stage / "truth").mkdir(parents=True)
        files = dict(original.manifest["files"])
        if settings is not None:
            from .libraries import preset

            # Working maps and analytical settings are independent of generation.
            qc = preset(settings["simulation"].get("reads", {}).get("preset", ""))["qc"]
            public = write_inference(stage, settings, qc=qc)
            files = {k: v for k, v in files.items() if k.startswith(("truth/", "observations.bcf"))}
        for name in files:
            shutil.copyfile(original.root / name, stage / name)
        if settings is not None:
            files.update({name: _digest(stage / name) for name in public})
        _write(stage / "truth" / "manifest.json", dict(original.manifest, files=files))
        VerifiedSimulation(stage)
        _unused(root)
        stage.rename(root)
    return root
