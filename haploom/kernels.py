"""Prepare only the Numba signatures needed by unfinished Haploom work.

A requirement names a production dispatcher and its actual argument layout.
Workers reuse Numba's own cache. A portable JSON report exchanges requirements
and timings, never Python objects or machine code. Configure numerical libraries
at the application boundary before constructing a budget or starting workers.
"""

import atexit
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import resource
import shutil
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import cache
from importlib import import_module
from pathlib import Path
from pickle import UnpicklingError
from threading import RLock
from time import monotonic, process_time, sleep, thread_time

from .resources import _positive, _workers, _workload


def _small_control(design, children):
    """Same direct, small-control route as simulate_cross."""
    return (len(design["founders"]) + children) * len(design["positions_bp"]) <= 24


def control_tasks(design):
    """Select the native calls of simulate_cross from a resolved control design.

    Include all eligible depths for random cohorts. Inspect the marker and
    pedigree axes only, without sampling or copying the supplied founders.
    """
    from .molecules import _profile

    cohorts = design.get("cohorts")
    if cohorts is None:
        children = len(design["offspring"])
        depths = (row[2] for row in design["observed"])
    else:
        children = sum(map(int, cohorts["sizes"]))
        depths = (depth for depth in cohorts["depths"] if depth is not None)
    if _small_control(design, children):
        return ()

    tasks = []
    if children:
        tasks.append("inheritance")

    independent = physical = False
    for depth in depths:
        profile = _profile(depth)
        if isinstance(profile, tuple):
            physical |= any(rate for _, rate in profile)
        else:
            independent |= bool(profile)
    if independent:
        tasks.extend(("chances", "channels"))
    if physical:
        tasks.extend(("molecule-sweep", "molecule-channels"))
    return tuple(tasks)


def simulation_tasks(plan, contigs=None, *, replicates=False):
    """Return the possible native calls for the pending contigs of an Experiment.

    Include branches selected by random outcomes, such as collapsed copies.
    Set replicates when later IDs can select different observed samples.
    """
    from .structure import _settings

    names = plan.contigs if contigs is None else tuple(contigs)
    if not names:
        return ()
    tasks = ["project"]
    if plan.source["kind"] != "file":
        tasks.append("trees")
        sites = plan.sites
        cascade = sites.get("profile") == "cascade"
        if cascade and sites.get("masked_fraction", .1):
            tasks.append("mask")
        if "positions" not in sites:
            tasks.append("overlay")
        if "count" in sites or cascade and sites.get("spurious_fraction"):
            tasks.append("race")
        if "positions" not in sites or sites.get("spurious_fraction"):
            tasks.append("locations")
    if any(name in plan.genetic_map._curves for name in names):
        tasks.append("map")
    design = plan.reads
    # All cohort technologies are resolved in models before sampling. The
    # active recipes of one family need not span those of subsequent IDs.
    if replicates and plan.options.get("observed_fraction", 1) < 1:
        active = range(len(design.models))
    else:
        active = {i for recipe in design.recipes for depth, i in recipe if depth}
    if any(design.models[i].read_length_bp for i in active):
        tasks.append("paired")
    if any(design.models[i].long_read_mean_bp for i in active):
        tasks.append("long")
    if any(m.foreign_read_share and m.long_read_mean_bp and m.reference_bias for m in design.models):
        tasks.append("prefix")
    if "paired" in tasks or "long" in tasks:
        if design.model.exogenous_read_share:
            tasks.append("external")
        if any(enabled and params["collapsed_fraction"] for enabled, params in
               (_settings(plan.structures[name]) for name in names)):
            tasks.append("collapsed")
    return tuple(tasks)


def variant_tasks(path=None, *, mapped=False):
    """Select the checked text decoder for VCF and native AD normalization for both formats."""
    from .variants import _is_text

    tasks = ["variants"]
    if path is not None and _is_text(path):
        tasks.append("variants-text")
    if mapped:
        tasks.append("map")
    return tasks


@cache
def _requirements():
    """Module, dispatcher factory (or direct entry), tuple index and Numba types."""
    from numba import types as t

    from .continuity import _BATCH

    integer, real, rng = t.int64, t.float64, t.npy_rng
    ids, counts, prefix = integer[::1], integer[:, ::1], integer[:, :, ::1]
    vector, matrix, cube = real[::1], real[:, ::1], real[:, :, ::1]
    bases, pair, copies = t.int8[::1], t.int8[:, ::1], t.int8[:, :, ::1]
    present = t.boolean[:, :, ::1]
    geometry = t.Tuple((real, real, integer, integer, real))
    painting = (pair, cube, t.Tuple((vector, vector, real)), ids, t.Tuple((matrix, matrix)),
                ids, vector, cube, matrix, real[:, :, :, ::1])
    mapping = (ids, vector, real, ids, vector, ids, integer, integer)
    truth = copies.copy(readonly=True)
    flags = t.boolean[:, ::1].copy(readonly=True)
    likelihood = cube.copy(readonly=True)
    bp, floats = ids.copy(readonly=True), vector.copy(readonly=True)
    sharing = t.Tuple((bp, t.int32[:, ::1].copy(readonly=True), matrix.copy(readonly=True), matrix))
    depths, keep = t.int32[:, :, ::1].copy(readonly=True), t.boolean[::1].copy(readonly=True)
    scoring = (truth, truth, cube.copy(readonly=True), flags, flags, counts, vector)
    inheritance = (ids, counts, pair, ids, vector, vector, copies, t.uint8[:, :, :, ::1])
    transmission = (copies, vector, cube, cube, integer, integer)
    parents = (matrix.copy(readonly=True), matrix, matrix, matrix, vector, integer, matrix, integer, integer, integer)
    continuity = (t.UniTuple(cube.copy(readonly=True), _BATCH), counts.copy(readonly=True),
                  vector.copy(readonly=True), integer, integer, matrix, matrix, cube, matrix)
    plane = real[:, :, :, ::1]
    return {
        "path-swap-choice": ("path_search", "_swap_choices", None, (cube, counts, vector, real)),
        "path-labels": ("path_search", "_label_direction", None, (
            counts.copy(readonly=True), bp, bp, floats, t.boolean)),
        "path-direction-tile": ("path_directed", "_tile", None, (
            integer, t.boolean, integer, integer, t.boolean,
            t.Tuple((cube, matrix, ids, vector, matrix, matrix, vector, t.boolean, plane)),
            t.Tuple((cube, cube, ids, ids)), matrix)),
        "path-direction-choice": ("path_directed", "_choose", None, (
            integer, t.boolean, counts, ids, vector, cube, counts, counts, counts, counts, prefix, cube)),
        "path-profiles": ("path_revision", "_profiles", None, (
            cube.copy(readonly=True), cube.copy(readonly=True), matrix.copy(readonly=True),
            matrix.copy(readonly=True), bp, bp, bp, cube.copy(readonly=True), counts.copy(readonly=True),
            floats, counts.copy(readonly=True), plane.copy(readonly=True), plane.copy(readonly=True),
            integer, integer, integer)),
        "path-response": ("path_revision", "_response", None, (
            cube.copy(readonly=True), integer, bp, plane.copy(readonly=True), plane.copy(readonly=True),
            integer, integer, integer, vector)),
        "path-offered": ("path_levels", "_offered", None, (
            cube.copy(readonly=True), bp, bp, integer, integer, integer, integer, t.boolean[::1])),
        "path-contacts": ("path_levels", "_contacts", None, (
            cube.copy(readonly=True), bp, counts.copy(readonly=True), t.boolean, integer, integer, t.boolean[:, ::1])),
        "path-projection": ("path_projection", "_terms", None, (
            integer, integer, integer, integer, real, t.boolean, matrix.copy(readonly=True),
            bp, counts.copy(readonly=True), floats)),
        "path-cycle": ("path_cycle", "_cut", None, (cube, cube, t.boolean[:, ::1], ids, real, vector)),
        "path-cycle-join": ("path_cycle", "_prepare", None, (
            cube, ids, counts, ids, plane, plane, integer, vector, real, ids)),
        "path-transmission": ("path_transmission", "_cross", None, (
            cube, ids, counts, vector, plane, plane, integer, real)),
        "path-split": ("path_split", "_nominate", None, (
            cube, ids, counts, vector, plane, plane, integer, real,
            t.boolean[:, ::1], t.boolean[:, ::1], matrix, real, real)),
        "path-edits": ("path_edit", "_changes", None, (
            integer, integer, cube, ids, counts, ids, plane, plane, cube, cube, matrix, ids)),
        "path-coarse": ("path_coarse", "_tile", None, (
            cube, bp, floats, integer, counts.copy(readonly=True), bp, floats, plane, plane, integer, integer, t.boolean,
        )),
        "path-novelty-data": ("path_novelty", "_cells", None, (
            cube.copy(readonly=True), cube.copy(readonly=True), matrix.copy(readonly=True),
            matrix.copy(readonly=True), bp, integer, cube.copy(readonly=True), counts.copy(readonly=True),
            floats, cube.copy(readonly=True), bp, counts.copy(readonly=True), plane.copy(readonly=True),
            plane.copy(readonly=True), integer, integer, cube)),
        "path-tract-locate": ("path_tract", "_locate", None, (
            matrix, prefix, cube, cube, matrix, vector, vector, counts, ids)),
        "path-tract-forced": ("path_tract", "_forced", None, (ids, integer[:, :, :, ::1], cube)),
        "path-history": ("path_novelty", "_history", None, (
            cube.copy(readonly=True), counts.copy(readonly=True), cube.copy(readonly=True),
            counts.copy(readonly=True), floats, counts, integer)),
        "path-renderings": ("path_novelty", "_renderings", None, (
            cube.copy(readonly=True), counts.copy(readonly=True), cube.copy(readonly=True),
            counts.copy(readonly=True), floats, counts.copy(readonly=True), flags, counts, integer, integer)),
        "path-tract-erased": ("path_tract", "_erased", None, (matrix, matrix, vector, ids, vector)),
        "path-novelty": ("path_novelty", "_donor", None, (
            cube.copy(readonly=True), cube.copy(readonly=True), counts.copy(readonly=True), floats, integer)),
        "path-refit": ("path_refit", "_refit", None, (
            cube.copy(readonly=True), cube.copy(readonly=True), cube.copy(readonly=True), flags,
            counts.copy(readonly=True), integer, integer, pair, matrix, matrix, t.boolean[:, ::1], t.boolean[:, ::1])),
        "marker-mixture": ("observation_law", "_integrate", None, (matrix, vector, real, vector, ids, ids)),
        "path-forecast": ("path_calibration", "_forecast", None, (
            cube.copy(readonly=True), cube.copy(readonly=True), flags, cube.copy(readonly=True),
            matrix.copy(readonly=True), bp, bp, cube.copy(readonly=True), counts.copy(readonly=True),
            floats, matrix, matrix)),
        "path-donor-cuts": ("path_data", "_donor_cuts", None, (
            floats, cube.copy(readonly=True), counts.copy(readonly=True),
            floats, real, t.boolean[::1])),
        "path-donor-order": ("path_donor", "_gain_order", None, (vector,)),
        "path-donor-forks": ("path_donor", "_forks", None, (ids, counts, counts)),
        "path-donor-branches": ("path_donor", "_branches", None, (
            integer, integer, t.Tuple((ids, counts, counts, t.boolean[::1], integer)),
            cube, ids, counts, vector, vector, matrix, plane, plane, cube, vector, t.boolean)),
        "path-data": ("path_data", "_scores", None, (
            cube.copy(readonly=True), cube.copy(readonly=True), matrix.copy(readonly=True),
            matrix.copy(readonly=True), bp, bp, bp, cube.copy(readonly=True), counts.copy(readonly=True),
            floats, counts.copy(readonly=True), integer, integer, cube)),
        "path-sum": ("path_sum", "_sweep", None, (
            ids, cube, ids, ids, counts, vector, vector, counts, prefix, t.boolean, t.boolean,
            vector, plane, plane, plane, plane, real[:, :, :, :, ::1], matrix, t.boolean, t.boolean, cube, matrix)),
        "painting": ("ancestry", "_kernel", None, painting),
        "continuity": ("continuity", "_kernel", None, continuity),
        "parents": ("parents", "_kernel", None, parents),
        "transmission": ("transmission", "_kernel", None, transmission),
        "inheritance": ("simulation", "_kernels", 0, inheritance),
        "chances": ("simulation", "_kernels", 1, (pair, real)),
        "channels": ("simulation", "_kernels", 2, (pair, ids, ids, counts)),
        "molecule-sweep": ("molecules", "_kernels", 0, (counts, counts, counts)),
        "molecule-channels": ("molecules", "_kernels", 1, (counts, pair, counts)),
        "trees": ("genealogy", "_kernel", None, (
            rng, t.Tuple((ids, vector, vector, ids, ids)), real, vector, vector,
            t.boolean[:, ::1], vector, vector, vector, ids, t.boolean, integer)),
        "long": ("long_reads", "_kernel", None, (
            rng, ids, vector, t.Tuple((ids, ids, vector, vector, ids, ids, real)), geometry,
            t.Tuple((real, real)), t.Tuple((real, integer, real)), t.Tuple((integer, real, real)),
            t.Tuple((integer, integer, pair, copies, present, matrix, vector)),
            t.Tuple((real, real, counts, matrix, matrix, prefix)),
            t.Tuple((real, real, real, real, bases, vector)), counts)),
        "paired": ("paired_reads", "_kernel", None, (
            ids, real, vector, rng, pair, copies, present, integer, integer, integer, real, real, real,
            real, integer, real, real, integer, integer, real, real, real)),
        "collapsed": ("extra_reads", "_kernels", 1, (
            ids, ids, ids, vector, bases, ids, vector, counts, real, vector, geometry,
            integer, real, real, real, rng)),
        "external": ("extra_reads", "_kernels", 0, (ids, ids, ids, ids, ids, integer, ids, ids)),
        "prefix": ("long_reads", "_prefix_kernel", None, (copies, present)),
        "race": ("sites", "_kernels", 1, (ids, vector, vector, ids, integer, rng)),
        "overlay": ("sites", "_kernels", 3, (ids, vector, ids, vector)),
        "mask": ("sites", "_kernels", 0, (integer, integer, real, real, rng)),
        "locations": ("sites", "_kernels", 2, (ids, ids, ids, rng)),
        "project": ("descent", "_projector", None, (pair, integer, ids, pair, vector, t.int32[::1], ids)),
        "map": ("genetic_map", "_kernel", None, mapping),
        "variants": ("variants", "_normalize", None, (t.int32[:, ::1],)),
        "variants-text": ("variants", "_text_ad", None, (t.uint8[::1].copy(readonly=True), integer, t.int32[:, ::1])),
        "library-pairs": ("library_overlap", "_partners", None, (
            integer, depths, matrix.copy(readonly=True), vector, real)),
        "library-balance": ("library_overlap", "_balance", None, (vector, matrix, vector)),
        "read-margins": ("read_dependence", "_kernels", 0, (depths, keep)),
        "read-moments": ("read_dependence", "_kernels", 1, (
            bp, depths, keep, floats, bp, floats, bp, bp)),
        "neighbor-weights": ("read_dependence", "_kernels", 2, (bp, bp, floats)),
        "group-exposure": ("read_dependence", "_kernels", 3, (
            flags, bp, t.int32[:, ::1].copy(readonly=True), matrix.copy(readonly=True))),
        "read-emissions": ("emissions", "_kernel", None, (ids, ids, ids, vector, vector, real, t.boolean)),
        "read-index": ("emissions", "_indexer", None, (t.int32[:, :, ::1],)),
        "read-predict": ("emissions", "_predictor", None, (matrix, ids, counts, vector, vector)),
        "sample-em": ("sample_quality", "_kernels", 0, (ids, ids, bases, vector, vector, vector, real, real)),
        "read-gradient": ("emissions", "_reducer", None, (matrix, ids, ids, ids, ids, vector, vector, vector, real)),
        "local-cuts": ("local_blocks", "_cuts", None, (vector, vector, real, integer, integer, t.boolean)),
        "local-roles": ("read_overlap", "_roles", None, (
            flags, counts.copy(readonly=True), bp, bp, matrix.copy(readonly=True))),
        "local-emissions": ("local_copy", "_emissions", None, (
            cube, t.boolean[:, ::1], cube, matrix, cube, t.boolean[::1])),
        "local-copy": ("local_sweep", "_copy_batch", None, (
            pair, t.Tuple((cube, cube, matrix, real[:, :, :, ::1], t.UniTuple(vector, 2),
                           t.boolean[::1], t.boolean[::1], vector)),
            vector, integer, integer, vector, matrix, t.UniTuple(cube, 14), matrix, counts, t.boolean,
            t.Tuple((real[:, :, :, ::1], t.int8[::1])), counts)),
        "local-radii": ("local_search", "_radius_bounds", None, (
            integer, integer, sharing, t.int32[:, ::1], cube, matrix, matrix)),
        "local-intervals": ("local_search", "_interval_bound", None, (
            vector, vector, integer, vector, vector, sharing, t.int32[:, ::1], matrix, counts)),
        "local-yield": ("local_search", "_yield_support", None, (
            matrix, matrix, matrix, t.UniTuple(vector, 3), vector, matrix, matrix)),
        "local-contenders": ("local_search", "_loss_pairs", None, (pair, matrix, matrix, matrix, real)),
        "local-separation": ("local_search", "_pair_odds", None, (
            integer, integer, pair, matrix, matrix, cube, matrix, t.UniTuple(vector, 3),
            sharing, cube, matrix, matrix)),
        "local-birth-cells": ("local_search", "_birth_cells", None, (cube,)),
        "local-birth": ("local_search", "_soft_birth_em", None, (
            t.Tuple((ids, ids, matrix)), pair, ids, vector, vector, vector, vector)),
        "local-contacts": ("local_search", "_phase_tables", None, (cube, cube, vector)),
        "local-bridges": ("local_search", "_phase_pair", None, (
            integer, integer, pair, cube, pair, ids, cube, matrix, t.boolean[:, ::1], matrix, vector, vector, cube, matrix,
            t.Tuple((t.int32[:, :, ::1], t.int32[:, ::1], present, t.int32[:, :, ::1])))),
        "local-flow": ("local_search", "_flow", None, (cube, cube, integer, integer)),
        "local-children": ("local_search", "_children", None, (
            bases, vector, vector, matrix, matrix, matrix, matrix)),
        "local-mates": ("local_search", "_mate_terms", None, (cube, pair, vector)),
        "local-paired-edits": ("local_search", "_pair_edits", None, (pair, matrix, cube)),
        "local-swap": ("local_search", "_swap_gains", None, (pair, cube, cube, cube, cube, counts)),
        "local-phase": ("local_release", "_phase_tree", None, (
            cube, pair, counts, prefix, present, t.boolean[:, ::1], integer, integer)),
        "pilot-pairs": ("observation_law", "_pair_scores", None, (matrix, counts, integer, vector)),
        "dosage-frequencies": ("dosages", "_cohort", None, (
            likelihood, flags, vector.copy(readonly=True), matrix, cube, ids, ids)),
        "observation-report": ("observation_report", "_kernel", None, (
            t.int32[:, :, ::1].copy(readonly=True), integer, counts, counts,
            t.uint8[::1].copy(readonly=True), t.uint8[::1])),
        "family-transmission": ("family_model", "_mendelian", None, (likelihood, likelihood, matrix, integer, integer, ids, ids)),
        "family-slot-availability": ("family_model", "_observed", None, (likelihood, integer, integer)),
        "family-sums": ("family_model", "_sums", None, (cube, ids)),
        "family-classes": ("family_model", "_integrate_classes", None, (matrix,)),
        "family-evidence": ("family_model", "_contract", None, (cube, cube, counts, counts, integer, t.boolean)),
        "family-source-update": ("family_sources", "_update", None, (likelihood, matrix, matrix, integer)),
        "family-source-link": ("family_sources", "_linked", None, (likelihood, matrix, matrix, matrix, counts, integer)),
        "family-source-refine": ("family_sources", "_refine", None, (likelihood, matrix, cube, integer)),
        "family-source-states": ("family_sources", "_expand", None, (likelihood, cube, matrix, integer, integer, ids, ids)),
        "family-grid": ("working_rate", "_integrate", None, (cube, vector)),
        "family-contrasts": ("working_rate", "_contrasts", None, (cube.copy(readonly=True), ids, integer, cube)),
        "family-links": ("working_rate", "_links", None, (cube, matrix, vector, integer, integer)),
        "family-participation": ("working_rate", "_participation", None, (vector, integer)),
        "family-rate-pairs": ("working_rate", "_pair_scores", None, (
            cube, matrix, vector, ids, vector, matrix, integer, integer, integer, real)),
        "local-comparison": ("local_score", "_compare", None, (pair, pair, pair)),
        "scoring": ("scoring", "_kernel", None, scoring),
    }


def _select(tasks):
    if isinstance(tasks, str):
        tasks = (tasks,)
    wanted = set(tasks)
    if not wanted:
        return ()
    inventory = _requirements()
    if "assembly" in wanted:
        wanted.remove("assembly")
        # The path input uses linked observations even without feedback.
        wanted.update(("local-roles", "marker-mixture"))
        wanted.update(name for name in inventory if name.startswith("path-"))
    unknown = wanted - inventory.keys() - {"all"}
    if unknown:
        raise ValueError(f"unknown kernel tasks {sorted(unknown)}")
    # Start long compiles first. Ordering cannot affect scientific draws.
    return tuple(name for name in inventory if "all" in wanted or name in wanted)


def requests_from_manifest(data):
    """Read format 1 requirements, independently of the producer's toolchain.

    A changed compiler or CPU gets a separate local build. A different input
    layout requires a new request from the actual consumer.
    """
    if data.get("format") != 1:
        raise ValueError("unknown kernel manifest format")
    rows = data["overloads"]
    selected = _select(row["task"] for row in rows)
    timings = {}
    for row in rows:
        name = row["task"]
        module, _, _, signature = _requirements()[name]
        if row["module"] != f"haploom.{module}" or row["signature"] != str(signature):
            raise ValueError(f"incompatible kernel declaration for {name}")
        timings[name] = float(row["seconds"])
    return selected, timings


@cache
def _identity():
    """Bind native code, including jitable helpers outside the entry function."""
    import llvmlite
    import numba
    import numpy
    from numba.core.registry import cpu_target

    # Include dependencies inlined by the read sampler and ordered copying.
    modules = sorted({entry[0] for entry in _requirements().values()} | {"_arrays", "libraries", "local"})
    digest = hashlib.sha256()
    for module in modules:
        digest.update(Path(__file__).with_name(module + ".py").read_bytes())
    flags = ("OPT", "BOUNDSCHECK", "DISABLE_INTEL_SVML", "USING_SVML", "THREADING_LAYER",
             "LOOP_VECTORIZE", "SLP_VECTORIZE", "ENABLE_AVX", "DEBUGINFO_DEFAULT", "NRT_DEBUG")
    info = dict(source=digest.hexdigest(), python=sys.implementation.cache_tag, numpy=numpy.__version__,
                numba_version=numba.__version__, llvmlite=llvmlite.__version__,
                target=list(cpu_target.target_context.codegen().magic_tuple()),
                codegen={k: str(getattr(numba.config, k, None)) for k in flags})
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return info | dict(key=key)


def _rebind_dispatcher(kernel, target_dir):
    if Path(kernel.stats.cache_path).parent != target_dir:
        kernel.enable_caching()
    if Path(kernel.stats.cache_path).parent != target_dir:
        raise OSError(f"cannot use kernel cache {target_dir}")


def _base():
    root = os.getenv("NUMBA_CACHE_DIR") or os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root).resolve() / "haploom"


_binding = RLock()


@cache
def _hold(directory):
    """Hold a shared lease for the lifetime of dispatchers in this process."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    lease = (directory / ".in-use").open("a+b")
    try:
        fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if not os.path.samefile(directory / ".in-use", lease.fileno()):
            raise OSError("cache generation was retired, retry preparation")
        atexit.register(lease.close)
        return lease
    except BaseException:
        lease.close()
        raise


def prune_cache():
    """Explicitly retire idle older native generations owned by this user.

    Leaves the active target, unknown directories and any generation leased
    by another process alone. Return removed generation keys.
    """
    current = _identity()["key"]
    removed = []
    for path in _base().glob("?" * 64):
        marker = path / ".in-use"
        if (path.name == current or not set(path.name) <= set("0123456789abcdef")
                or path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.geteuid()
                or marker.is_symlink() or not marker.is_file()):
            continue
        try:
            with marker.open("r+b") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if os.path.samefile(marker, lease.fileno()):
                    shutil.rmtree(path)
                    removed.append(path.name)
        except (BlockingIOError, FileNotFoundError):
            continue
    return removed


def _bind(directory, names):
    """Change the cache of these dispatchers only, including preloaded ones."""
    import numba

    with _binding:
        _hold(directory)
        previous = numba.config.CACHE_DIR
        bound = {}
        try:
            numba.config.CACHE_DIR = str(directory)
            for name in names:
                module, attr, index, _ = _requirements()[name]
                obj = getattr(import_module(f".{module}", __package__), attr)
                kernel = obj if hasattr(obj, "py_func") else obj()
                if index is not None:
                    kernel = kernel[index]
                _rebind_dispatcher(kernel, directory)
                bound[name] = kernel
        finally:
            numba.config.CACHE_DIR = previous
        return bound


def seed_cache(tasks, *, directory=None):
    """Bind fresh dispatchers to a compatible cache, even on an older forkserver."""
    names = _select(tasks)
    if names:
        key = _identity()["key"]
        path = _base() / key if directory is None else Path(directory)
        if path.name != key:
            raise RuntimeError("worker and caller have incompatible native targets")
        _bind(path, names)


def _ready(kernel, signature, *, repair=False):
    """Check the exact native index and payload before trusting a hit.

    Numba writes its index first. An interrupted save can leave no object,
    a truncated file, or the wrong overload under a valid index. Only repair
    under that function's exclusive lock.
    """
    disk = kernel._cache
    storage = disk._cache_file
    key = disk._index_key(signature, kernel.targetctx.codegen())
    try:
        data = storage.load(key)
        if data is None:
            return False
        if tuple(data[3].args) == signature:
            return True
    except (EOFError, UnpicklingError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        pass
    if repair:
        # A dispatcher has a single supported layout in this cache generation.
        # Other dispatchers and targets have independent indexes.
        disk.flush()
    return False


def _load(name, kernel, *, cached_only=False):
    """Return a receipt, False on a cold probe, or None on contention."""
    start, cpu = monotonic(), thread_time()
    signature = _requirements()[name][-1]
    index = kernel._cache._cache_file._index_path
    with open(index + ".lock", "a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        ready = _ready(kernel, signature, repair=not cached_only)
        if not ready and cached_only:
            return False
        if not ready and signature in kernel.overloads:
            # A live caller can outlast a lost disk entry. Rebuild in a
            # fresh dispatcher so compile() cannot return the in-memory copy.
            fresh = type(kernel)(kernel.py_func, targetoptions=kernel.targetoptions)
            fresh._cache = kernel._cache
            kernel = fresh
        misses = kernel.stats.cache_misses[signature]
        kernel.compile(signature)
        compiled = kernel.stats.cache_misses[signature] > misses
        if compiled and not _ready(kernel, signature):
            raise RuntimeError(f"failed to publish native kernel {name}")
    return dict(task=name, module=kernel.py_func.__module__, function=kernel.py_func.__qualname__,
                signature=str(signature), compiled=compiled, seconds=monotonic() - start,
                cpu_s=thread_time() - cpu, pid=os.getpid(), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _worker(name, directory, affinity):
    if os.sched_getaffinity(0) != affinity:
        os.sched_setaffinity(0, affinity)
    if _identity()["key"] != directory.name:
        raise RuntimeError("compiler worker and caller have incompatible native targets")
    result = _load(name, _bind(directory, (name,))[name])
    if result:
        result["worker_cpu_s"] = process_time()
    return result


# Includes one forkserver interpreter, Numba, LLVM and generated objects.
_PROCESS_BYTES = 512 << 20


def _build(names, kernels, directory, client):
    """Lend CPU slots back at each completion. Charge interpreters until exit."""
    for i, name in enumerate(names):
        width = min(len(names) - i, client.maximum, client.limit // _PROCESS_BYTES)
        if width >= 2:
            while client.cpus < width and client.take(_PROCESS_BYTES):
                pass
            # The chosen team will never need the denied extra slot. A
            # smaller team must not retain priority over another caller.
            client.clear_request()
            if client.cpus >= 2:
                break
            if client.cpus:
                client.release(_PROCESS_BYTES)
        # With only the resident interpreter available, build one layout
        # and try widening again before taking the next independent job.
        with client.setup():
            yield _load(name, kernels[name])
    else:
        return

    team = client.cpus
    affinity = os.sched_getaffinity(0)
    with _workers(client, ProcessPoolExecutor(team, mp_context=mp.get_context("forkserver"))) as pool:
        pending = {pool.submit(_worker, task, directory, affinity) for task in names[i:]}
        while pending:
            done, pending = wait(pending, timeout=client.timeout, return_when=FIRST_COMPLETED)
            if not done:
                raise TimeoutError("no compiler worker completed before the deadline")
            for future in done:
                yield future.result()
            while client.cpus > len(pending):
                client.release(_PROCESS_BYTES, keep=True)
    client.retired(team * _PROCESS_BYTES)


def prepare(tasks, budget, *, cpus=None, memory_bytes=None, timeout_s=120, manifest=None):
    """Warm pending tasks under an existing NodeBudget and return a JSON report.

    Supply one task name, an iterable, or 'all' for standalone preparation.
    A manifest adds its tasks. Call outside any existing CPU lease, after
    checking completion. CPU and transient bytes can only narrow the grant.
    The caller's interpreter and native runtime belong in its resident reserve.
    timeout_s bounds admission, cache contention and worker progress.
    """
    start, cpu = monotonic(), thread_time()
    if isinstance(tasks, str):
        tasks = (tasks,)
    tasks = tuple(tasks)
    if not tasks and manifest is None:
        return dict(format=1, overloads=[], compiled=0, hits=0, workers=0, cpu_s=0., wall_s=monotonic() - start)
    cpus = budget.cpus if cpus is None else cpus
    limit = budget.capacity if memory_bytes is None else _positive("memory_bytes", memory_bytes)
    with _workload(budget, cpus, limit, timeout_s) as client:
        with client.setup():
            if manifest is not None:
                tasks += requests_from_manifest(manifest)[0]
            names = _select(tasks)
            identity = _identity()
            directory = _base() / identity["key"]
            kernels = _bind(directory, names)
        rows = {}
        deadline = monotonic() + client.timeout
        while len(rows) < len(names):
            completed = len(rows)
            missing = []
            with client.setup():
                for name in names:
                    if name in rows:
                        continue
                    row = _load(name, kernels[name], cached_only=True)
                    if row is False:
                        missing.append(name)
                    elif row:
                        rows[name] = row
            if missing:
                for row in _build(missing, kernels, directory, client):
                    if row:
                        rows[row["task"]] = row
            if len(rows) < len(names):
                # A peer may already have released its index while we
                # were building other kernels. Check again immediately.
                # Only completed receipts renew this no-progress limit.
                if len(rows) > completed:
                    deadline = monotonic() + client.timeout
                    continue
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"waiting for kernels {sorted(set(names) - rows.keys())}")
                sleep(min(.05, remaining))
    compiled = sum(row["compiled"] for row in rows.values())
    # Per-worker cumulative CPU includes startup and multiple jobs. This is
    # a lower bound excluding shutdown, forkserver and the external observer.
    workers = {}
    for row in rows.values():
        if "worker_cpu_s" in row:
            pid = row["pid"]
            workers[pid] = max(workers.get(pid, 0.), row["worker_cpu_s"])
    return dict(format=1, **identity, directory=str(directory), overloads=[rows[name] for name in names],
                compiled=compiled, hits=len(names) - compiled, workers=len(workers),
                cpu_s=thread_time() - cpu + sum(workers.values()), wall_s=monotonic() - start)
