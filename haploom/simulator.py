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
from .observations import _check_contig, _check_samples, join_parts, write_inference, write_part
from .records import _team
from .resources import NodeBudget, _workload, resolve_cpus
from .scenario import read_scenario
from .truth import project_truth, read_truth, write_truth
from .variants import VCF, VariantBlock, _label_ids, _SNP_PAIRS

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


def _plan_space(settings):
    """Size a generating plan before drawing any family or loading positions.

    A stock stores two int32 indices per member of every generation.
    Its temporary vector is one generation. Positions from text stay
    int64, while an inline list can also appear in serialized settings.
    Include the map and the one largest simultaneous work area.
    """
    from .experiment import _cohorts
    from .molecules import _depth
    from .genetic_map import map_memory
    from .sites import listed_count
    from .stocks import _dimensions, _coding, _header

    options = settings["simulation"]
    names = settings["input"]["contigs"]
    retained, peak = map_memory(options.get("generating_map"), names, generating=True)
    temporary = peak-retained
    parental = sources = 0
    for name, spec in options.get("stocks", {}).items():
        _, founders, size, age = _dimensions(name, spec)
        sources += 2*founders
        parental += 8*size*age
        temporary = max(temporary, 8*(size if age else founders))
    # Per-person aliases, row and cohort arrays, observation settings,
    # contig dictionaries and file labels. Account for long input names
    # separately from these fixed record estimates.
    metadata = 2048*len(names) + 512*sources
    if options.get("pedigree"):
        path = Path(options["pedigree"])
        with path.open("rb") as rows:
            people = sum(1 for _ in rows)
        metadata += 8*path.stat().st_size
    else:
        people = _cohorts(options, _depth(options.get("depth", 5.))).children
    metadata += 2048*people + 8*sum(len(name) for name in names)
    source = options.get("source", {})
    if source.get("kind") == "file":
        if not sources and names:
            # File panels without named stocks supply the founders.
            path = Path(source["file"])/f"{names[0]}.npz"
            with np.load(path, allow_pickle=False) as data, data.zip.open(_coding(data, path)+".npy") as stream:
                shape, _, _ = _header(stream)
                if shape:
                    metadata += 2048*shape[0]
        table = Path(source["file"])/"haplotypes.tsv"
        if table.exists():
            metadata += 32*table.stat().st_size
        temporary = max(temporary, 4 << 20)  # 65,536 streamed template cells.
    positions = options.get("sites", {}).get("positions", ())
    if isinstance(positions, (str, Path)):
        count = listed_count(positions)
        metadata += 8*count
    else:
        count = 0 if positions is None else len(positions)
        metadata += 48*count
    # Conversion, validation and temporary axis copies. The transfer
    # to a private NPZ uses NumPy's bounded 16 MiB array writer.
    temporary = max(temporary, 24*count, min(16 << 20, parental))
    retained += metadata + parental
    return retained, retained + temporary


def manifest_bytes(directory):
    """Allow JSON text and its decoded records together on a managed reopen."""
    return 16*(Path(directory)/"truth"/"manifest.json").stat().st_size


def _record(plan, identity, files):
    # Never expand G×S parent pairs into Python objects during a
    # managed run. The keys identify arrays in one shared truth file.
    stocks = () if plan.stocks is None else tuple(
        dict(name=s.name, population=s.population, first_source=s.first_source, founders=s.founders,
             parents=f"stock_{i}", taken=s.taken.tolist())
        for i, s in enumerate(plan.stocks.stocks))
    return dict(version=2, identity=identity, inputs=files, design=plan.options, replicate=plan.replicate,
                requested_seed=plan.requested_seed, seed=plan.seed, contigs=plan.contigs, lengths=plan.lengths,
                samples=plan.samples, observed_rows=plan.observed_rows.tolist(), individuals=plan.individuals,
                parents=plan.parent_rows.tolist(), cohort=plan.cohort.tolist(), founders=plan.founders,
                stocks=stocks,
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


def _publish(root, plan, settings, record, parts, client):
    with TemporaryDirectory(dir=root.parent) as temporary:
        stage = Path(temporary) / "package"
        private = stage / "truth"
        private.mkdir(parents=True)
        _pedigree(private / "pedigree.csv", plan)
        for i, part in enumerate(parts.values()):
            os.link(part / "truth.npz", private / f"contig_{i:06d}.npz")
        public = write_inference(stage, settings, qc=plan.qc)
        join_parts(stage / "observations.bcf", plan.samples, plan.lengths,
                   (p / "ad.bgz" for p in parts.values()), client=client)
        files = (*public, "observations.bcf", "observations.bcf.csi", "truth/pedigree.csv")
        checks = {name: _digest(stage / name) for name in files}
        for i, part in enumerate(parts.values()):
            checks[f"truth/contig_{i:06d}.npz"] = _read(part / "done.json")["truth"]
        if plan.stocks:
            path = private / "stocks.npz"
            np.savez(path, **{r["parents"]: s.parents for r, s in zip(
                record["stocks"], plan.stocks.stocks, strict=True)})
            checks["truth/stocks.npz"] = _digest(path)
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
        with (_workload(budget, cpus, limit, timeout_s) as client,
              client.setup(workspace=2*manifest_bytes(reuse)),
              client.expand(len(settings["input"]["contigs"]), 1 << 20) as slots,
              _team(slots) as distribute):
            archived = VerifiedSimulation(reuse, distribute=distribute)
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
            return _copy(archived, root, settings, distribute=distribute)

    # Plan and validate before creating any recovery workspace. In particular,
    # an invalid source must not prevent retrying the same destination.
    generating = settings["simulation"].get("generating_map")
    with _workload(budget, cpus, limit, timeout_s) as client:
        listed = settings["simulation"].get("sites", {}).get("positions")
        with client.setup(workspace=(1 << 20) if isinstance(listed, (str, Path)) else 0):
            retained, peak = _plan_space(settings)
        if generating:
            from .kernels import prepare

            prepare("map", budget, cpus=cpus, memory_bytes=limit, timeout_s=timeout_s)
        def acquire(reopen, needed=0):
            with client.setup(workspace=max(peak, retained+needed), retain=retained):
                marker = workspace / "plan.json"
                if reopen and not marker.is_file():
                    raise ValueError(f"no incomplete simulation for {root}")
                if not reopen and workspace.exists():
                    raise FileExistsError(f"simulation already started, use --resume for {root}")
                identity, inputs = _identity(settings, replicate)
                prior = _read(marker) if reopen else None
                if reopen and prior["identity"] != identity:
                    raise ValueError("cannot resume with different simulation inputs, code or replicate")
                plan = Experiment(settings["simulation"], contigs=settings["input"]["contigs"],
                                  replicate=replicate, realized_seed=prior["seed"] if reopen else None)
                _check_samples(plan.samples)
                for name, length in plan.lengths.items():
                    _check_contig(name, length)
                record = _record(plan, identity, inputs)
                if not reopen:
                    with TemporaryDirectory(dir=root.parent) as temporary:
                        stage = Path(temporary) / "plan"
                        stage.mkdir()
                        # The seed and checked inputs recreate all private
                        # arrays. Keep only what status and resume consume.
                        fields = ("identity", "seed", "replicate", "contigs", "samples")
                        _write(stage / "plan.json", {k: record[k] for k in fields})
                        stage.rename(workspace)
                return plan, record

        return _draw_package(root, workspace, settings, client, progress, acquire, resume, peak-retained)


def _draw_package(root, workspace, settings, client, progress, acquire, resume, scratch):
    plan, record = acquire(resume)
    # The immutable plan names this draw until the package has been
    # published. A peer may have opened the plan just before retirement.
    with (workspace / "plan.json").open("r+b") as marker:
        _lock(marker)
        with client.setup():
            _unused(root)
            parts = {name: workspace / str(i) for i, name in enumerate(plan.contigs)}
            missing, saved = [], []
            for name, part in parts.items():
                if part.exists():
                    saved.append((part, name))
                else:
                    missing.append(name)
            with client.expand(len(saved), 1 << 20) as slots, _team(slots) as distribute:
                for _ in distribute(lambda item: _saved(*item), saved):
                    client.progress()

        def save(name, *result):
            # In a process pool the worker has already committed this
            # part. The progress callback always runs in the caller.
            if result:
                _save(parts[name], plan, *result)
            _delivered(name, progress)

        if client.held:
            from .drawing import _reservation

            # If plans compete for the last workspace, drop the entire
            # plan before retiring its claim. Recreate it from the same
            # verified seed only after a draw can also fit.
            needed = max(scratch, max((_reservation(plan, name)[0] for name in missing), default=0))
            if not client.fits_after_drain(needed):
                del plan, record
                client.retired(client.held)
                plan, record = acquire(True, needed)

        if missing:
            draw_contigs(plan, emit=save, cpus=client.maximum, memory_bytes=client.limit - client.held,
                         budget=client.node, contigs=missing, timeout_s=client.timeout, _parts=parts)
        with client.setup(workspace=scratch):
            _publish(root, plan, settings, record, parts, client)
            _retire(workspace, parts)
    return root


def _check_alleles(obs):
    if isinstance(obs, VariantBlock):
        sites = len(obs.positions_bp)
        bases = np.asarray(_SNP_PAIRS, dtype="S1")[_label_ids(obs.contig, 0, sites)]
        if (obs.ref.encode() != bases[:, 0].tobytes() or obs.alt.encode() != bases[:, 1].tobytes()):
            raise ValueError("expected the simulated allele labels in REF/ALT order")


def _checked_truth(path, contig, samples, fields):
    if fields is not None:
        fields = {"samples", "contig"}.union((fields,) if isinstance(fields, str) else fields)
    full = read_truth(path, fields=fields)
    if str(full["contig"]) != contig or full["samples"].tolist() != samples:
        raise ValueError("private record does not match the simulation")
    return full


class VerifiedSimulation:
    """Open a completed package for evaluation, without the generating files.

    Read and check the files once. Keep the package unchanged while in use.
    Only the explicit evaluation path should open private truth. Use one
    instance per reader and a with block to close its lazy indexed handle.
    """

    def __init__(self, directory, *, distribute=map):
        self.root = Path(directory).absolute()
        self.manifest = data = _read(self.root / "truth" / "manifest.json")
        if data["version"] != 2:
            raise ValueError("unknown simulation version")
        self.indices = {name: i for i, name in enumerate(data["contigs"])}
        def verify(path):
            _check(self.root / path, data["files"][path])

        for _ in distribute(verify, data["files"]):
            pass

        self._reader = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def stock_parents(self, name):
        """Ordered int32 stock parents [generation, individual, parent slot].

        Generation zero is the original panel. Each entry indexes the
        preceding generation. Load only the explicitly requested stock.
        """
        for stock in self.manifest["stocks"]:
            if stock["name"] == name:
                with np.load(self.root/"truth"/"stocks.npz", allow_pickle=False) as data:
                    return data[stock["parents"]]
        raise ValueError(f"unknown stock {name!r}")

    def truth_path(self, contig):
        """Resolve a verified archive for planning a bounded evaluation."""
        if contig not in self.indices:
            raise ValueError(f"unknown simulated contig {contig!r}")
        return self.root / "truth" / f"contig_{self.indices[contig]:06d}.npz"

    def truth(self, contig, *, fields=None):
        """Read requested private arrays in original order, checking their axes."""
        return _checked_truth(self.truth_path(contig), contig, self.manifest["samples"], fields)

    def truth_for(self, observations):
        """Check the actual retained AD, including sample order, before returning filtered truth."""
        labelled = isinstance(observations, VariantBlock)
        name = observations.contig
        bp = observations.positions_bp
        subset = project_truth(self.truth(name), observations.samples, bp)
        if observations.ad.shape != (len(observations.samples), len(bp), 2):
            raise ValueError("observation axes do not match")
        if labelled and (len(observations.ref) != len(bp) or len(observations.alt) != len(bp)):
            raise ValueError("expected REF/ALT labels on the observed marker axis")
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
            # Filtered observations retain their original ordinal and
            # labels. Compare to the verified public file at this bp.
            if labelled and (record.REF != observations.ref[cursor] or record.ALT != [observations.alt[cursor]]):
                raise ValueError(f"observed REF/ALT labels differ at {name}, bp {bp[cursor]}")
            if (record.POS != bp[cursor]
                    or not np.array_equal(record.format("AD")[rows], observations.ad[:, cursor])):
                raise ValueError(f"observed counts or marker differ at {name}, bp {bp[cursor]}")
            cursor += 1
            if cursor == len(bp):
                return subset
        raise ValueError("observation markers absent from BCF")


def copy_simulation(source, destination, *, distribute=map):
    """Preserve all initializer products even if analysis will select a subset."""
    return _copy(VerifiedSimulation(source, distribute=distribute), Path(destination).absolute(),
                 distribute=distribute)


def _copy(original, root, settings=None, *, distribute=map):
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
        def transfer(name):
            shutil.copyfile(original.root / name, stage / name)

        for _ in distribute(transfer, files):
            pass
        if settings is not None:
            files.update({name: _digest(stage / name) for name in public})
        _write(stage / "truth" / "manifest.json", dict(original.manifest, files=files))
        VerifiedSimulation(stage, distribute=distribute)
        _unused(root)
        stage.rename(root)
    return root
