"""Derive the report-only pooled read-sharing scan from checked evidence and fixed calibration memberships."""

from __future__ import annotations

import math
import struct
import tempfile
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from ..contracts.contigs import AnalysisContigs
from ..core.concurrency import threaded_each
from ..core.errors import InvariantError
from ..stages.evidence import records
from ..stages.painting import read_library_records
from ..store.identity import code_dependency_identity
from ..store.protocol import Derivation, NumericalPolicy
from ..store.store import CheckpointStore

SCHEMA = 1
CAVEAT = ("The approximate conditional p-value is invalid against regional depth-intensity variation "
          "(independent-read simulations with regional depth variation gave p = .0047 and .0066).")


@dataclass(frozen=True)
class SharingProjection:
    """Sufficient statistics for one fixed membership on one contig's occupied, measurable lag bins."""

    grid_bp: np.ndarray
    numerator: np.ndarray  # float64[J], the signed curve projected onto pair-weighted overlap templates
    deletions: np.ndarray  # float64[N, J], centred jackknife scores in the input's canonical sample order
    active: np.ndarray  # bool[N], samples with depth here; absent rows contribute zero


def project(sharing, parameters):
    """Project one library's signed estimates and paired delete-one rows onto its configured survival grid."""
    jackknife = sharing.jackknife
    if jackknife is None:
        return None
    n = int(jackknife.active.sum())
    if n < 2:
        return None
    grid, weights = read_library_records.template_weights(parameters, sharing.edges, sharing.pairs, jackknife.bins)
    contributions = -math.sqrt((n - 1) / n) * (jackknife.centered @ weights)
    return SharingProjection(grid, sharing.excess[jackknife.bins] @ weights, contributions, jackknife.active)


MULTIPLIER_DRAWS = 9_999
"""Number of sign-flip maxima in the approximate conditional read-sharing diagnostic."""


_LOO_SAMPLE_CHUNK = 256
_SPILL_HEADER = struct.Struct("<IIII")
_PROJECTION_BUFFER_BYTES = 64 << 20
_PROJECTION_SPILL_BYTES = 4 << 30
# Smooth ridge floor for studentised jackknife ratios (eliminates the scale == 0 -> -inf vs O(1/delta) cliff).
_SCALE_FLOOR_REL = 1e-6
_SCALE_FLOOR_ABS = 1e-12


def _regularized_scale(scale: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Return smooth ridge-regularized denominator sqrt(scale^2 + floor^2) for Studentised template ratios."""
    grid_scale = float(np.max(scale)) if scale.size else 0.0
    score_scale = float(np.max(np.abs(score))) if score.size else 0.0
    floor = max(_SCALE_FLOOR_REL * max(grid_scale, score_scale), _SCALE_FLOOR_ABS)
    return np.hypot(scale, floor)


def _shrunk_ratios(score: np.ndarray, raw_scale: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Symmetric Tikhonov shrinkage ``(score * raw_scale) / (raw_scale^2 + floor^2)`` (M5 / D02-13).

    Agrees with ``score / raw_scale`` to ``O((floor / raw_scale)^2)`` for healthy templates while
    staying cleanly ``0.0`` when ``raw_scale == 0`` so zero-dispersion templates never fabricate huge T."""
    return (score * raw_scale) / (scale * scale)


def _template_maximum(score, contributions):
    n_grid = len(score)
    if n_grid == 0:
        return None, None, np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    raw_scale = np.sqrt(np.einsum("ij,ij->j", contributions, contributions))
    grid_scale = float(np.max(raw_scale)) if raw_scale.size else 0.0
    if grid_scale == 0.0:
        return None, None, np.zeros(n_grid, dtype=bool), np.zeros(n_grid, dtype=np.float64)
    scale = _regularized_scale(raw_scale, score)
    usable = np.ones(n_grid, dtype=bool)
    ratios = _shrunk_ratios(score, raw_scale, scale)
    winner = int(np.argmax(ratios))
    return float(ratios[winner]), winner, usable, scale


def _leave_one_out_maximum(score, contributions, part_numerator, part_deletions) -> float | None:
    """Compute ``_template_maximum(score - part_numerator, contributions - part_deletions)[0]`` in sample chunks."""
    n_samples = contributions.shape[0]
    n_grid = len(score)
    if n_grid == 0:
        return None
    sum_sq = np.zeros(n_grid, dtype=np.float64)
    for start in range(0, n_samples, _LOO_SAMPLE_CHUNK):
        stop = min(n_samples, start + _LOO_SAMPLE_CHUNK)
        diff = contributions[start:stop] - part_deletions[start:stop]
        sum_sq += np.einsum("ij,ij->j", diff, diff)
    raw_scale = np.sqrt(sum_sq)
    if float(np.max(raw_scale)) == 0.0:
        return None
    loo_score = score - part_numerator
    scale = _regularized_scale(raw_scale, loo_score)
    ratios = _shrunk_ratios(loo_score, raw_scale, scale)
    return float(ratios[int(np.argmax(ratios))])


def _finalize_sharing_scan(
    names: tuple[str, ...],
    seed: int,
    *,
    used_contigs: list[str],
    grid: np.ndarray | None,
    score: np.ndarray | None,
    contributions: np.ndarray | None,
    active: np.ndarray | None,
    leave_one_out: dict[str, float | None],
) -> dict[str, Any]:
    from ..core.random import bootstrap_seed

    # Each person's signs are shared across the pooled and split scans.
    # Membership, row order and the CPU budget do not index their draws.
    draw_seed = int(seed)
    row: dict[str, Any] = dict(
        samples=len(names),
        active_samples=0,
        contigs=len(used_contigs),
        used_contigs=used_contigs,
        draw_seed=draw_seed,
        T=None,
        approximate_conditional_p=None,
        winning_length_bp=None,
        leave_one_contig_out_T=leave_one_out,
    )
    if not used_contigs or grid is None or score is None or contributions is None or active is None:
        return row
    row["active_samples"] = int(active.sum())
    statistic, winner, usable, scale = _template_maximum(score, contributions)
    if winner is None:
        return row
    raw_scale = np.sqrt(np.einsum("ij,ij->j", contributions, contributions))
    shrink = raw_scale[usable] / (scale[usable] * scale[usable])
    standardized = contributions[:, usable] * shrink
    streams = [np.random.default_rng(bootstrap_seed(("read sharing", draw_seed, name))) for name in names]
    exceedances = 0
    # Batching bounds the number of live sign vectors. The draw order is independent of the CPU budget.
    for start in range(0, MULTIPLIER_DRAWS, 256):
        size = min(256, MULTIPLIER_DRAWS - start)
        signs = np.empty((size, len(names)), dtype=np.float64, order="F")
        for i, stream in enumerate(streams):
            signs[:, i] = stream.integers(0, 2, size=size)
        signs *= 2
        signs -= 1
        maxima = (signs @ standardized).max(axis=1)
        exceedances += int(np.count_nonzero(maxima >= statistic))
    row.update(
        T=statistic,
        winning_length_bp=float(grid[winner]),
        approximate_conditional_p=(1 + exceedances) / (1 + MULTIPLIER_DRAWS),
    )
    return row


def _finalize_many_sharing_scans(
    sample_ids: Sequence[str],
    seed: int,
    entries: list[tuple[tuple[int, ...], list[str], _LibraryAccumulator, dict[str, float | None]]],
) -> list[dict[str, Any]]:
    """Finalize all libraries together, generating each sample's 9,999 sign draws once (F248).

    Produces exact identical per-sample sign streams, matrix products, and exceedance counts to
    calling ``_finalize_sharing_scan`` per library independently.
    """
    from ..core.random import bootstrap_seed

    draw_seed = int(seed)
    rows: list[dict[str, Any]] = []
    active_jobs: list[tuple[int, np.ndarray, np.ndarray, float]] = []
    used_samples: set[int] = set()
    for job_idx, (members, used_contigs, acc, leave_one_out) in enumerate(entries):
        row: dict[str, Any] = dict(
            samples=len(members),
            active_samples=0,
            contigs=len(used_contigs),
            used_contigs=used_contigs,
            draw_seed=draw_seed,
            T=None,
            approximate_conditional_p=None,
            winning_length_bp=None,
            leave_one_contig_out_T=leave_one_out,
        )
        rows.append(row)
        if not used_contigs or acc.grid is None or acc.score is None or acc.contributions is None or acc.active is None:
            continue
        row["active_samples"] = int(acc.active.sum())
        statistic, winner, usable, scale = _template_maximum(acc.score, acc.contributions)
        if winner is None:
            continue
        raw_scale = np.sqrt(np.einsum("ij,ij->j", acc.contributions, acc.contributions))
        shrink = raw_scale[usable] / (scale[usable] * scale[usable])
        standardized = acc.contributions[:, usable] * shrink
        row["T"] = statistic
        row["winning_length_bp"] = float(acc.grid[winner])
        member_arr = np.asarray(members, dtype=np.intp)
        active_jobs.append((job_idx, member_arr, standardized, statistic))
        used_samples.update(members)

    if not active_jobs:
        return rows

    ordered_samples = sorted(used_samples)
    remap = {s: i for i, s in enumerate(ordered_samples)}
    streams = [
        np.random.default_rng(bootstrap_seed(("read sharing", draw_seed, sample_ids[s])))
        for s in ordered_samples
    ]
    remapped_jobs = [
        (job_idx, np.asarray([remap[int(m)] for m in member_arr], dtype=np.intp), standardized, statistic)
        for job_idx, member_arr, standardized, statistic in active_jobs
    ]
    exceedances = [0] * len(remapped_jobs)
    n_used = len(ordered_samples)
    for start in range(0, MULTIPLIER_DRAWS, 256):
        size = min(256, MULTIPLIER_DRAWS - start)
        signs = np.empty((size, n_used), dtype=np.float64, order="F")
        for i, stream in enumerate(streams):
            signs[:, i] = stream.integers(0, 2, size=size)
        signs *= 2
        signs -= 1
        for k, (_job_idx, local_idx, standardized, statistic) in enumerate(remapped_jobs):
            sub_signs = signs if len(local_idx) == n_used and np.array_equal(local_idx, np.arange(n_used)) else signs[:, local_idx]
            maxima = (sub_signs @ standardized).max(axis=1)
            exceedances[k] += int(np.count_nonzero(maxima >= statistic))
    for k, (job_idx, _local_idx, _std, _stat) in enumerate(remapped_jobs):
        rows[job_idx]["approximate_conditional_p"] = (1 + exceedances[k]) / (1 + MULTIPLIER_DRAWS)
    return rows


def pooled_sharing_scan(projections, sample_ids, seed):
    """Pool a fixed membership, then studentise. Each sign belongs to one sample across every contig and length."""
    names = tuple(sample_ids)
    used = [(c, p) for c, p in projections.items() if p is not None]
    used_contigs = [c for c, _ in used]
    leave_one_out: dict[str, float | None] = {c: None for c in used_contigs}
    if not used:
        return _finalize_sharing_scan(
            names,
            seed,
            used_contigs=used_contigs,
            grid=None,
            score=None,
            contributions=None,
            active=None,
            leave_one_out=leave_one_out,
        )
    grid = used[0][1].grid_bp
    score = np.zeros_like(grid, dtype=np.float64)
    contributions = np.zeros((len(names), len(grid)), dtype=np.float64)
    active = np.zeros(len(names), dtype=bool)
    for _, part in used:
        if not np.array_equal(part.grid_bp, grid):
            raise ValueError("read-sharing projection grids differ across contigs")
        score += part.numerator
        contributions += part.deletions
        active |= part.active
    if len(used) > 1:
        for contig, part in used:
            leave_one_out[contig] = _leave_one_out_maximum(score, contributions, part.numerator, part.deletions)
    return _finalize_sharing_scan(
        names,
        seed,
        used_contigs=used_contigs,
        grid=grid,
        score=score,
        contributions=contributions,
        active=active,
        leave_one_out=leave_one_out,
    )


class _LibraryAccumulator:
    """Running cross-contig sufficient statistics for one fixed sample membership."""

    __slots__ = ("n_samples", "grid", "score", "contributions", "active", "used_mask", "used_count", "loo")

    def __init__(self, n_samples: int, n_contigs: int) -> None:
        self.n_samples = n_samples
        self.grid: np.ndarray | None = None
        self.score: np.ndarray | None = None
        self.contributions: np.ndarray | None = None
        self.active: np.ndarray | None = None
        self.used_mask = [False] * n_contigs
        self.used_count = 0
        self.loo: list[float | None] = [None] * n_contigs

    def add(self, contig_index: int, part: SharingProjection) -> None:
        if self.grid is None:
            self.grid = np.array(part.grid_bp, copy=True)
            self.score = np.zeros_like(self.grid, dtype=np.float64)
            self.contributions = np.zeros((self.n_samples, len(self.grid)), dtype=np.float64)
            self.active = np.zeros(self.n_samples, dtype=bool)
        elif not np.array_equal(part.grid_bp, self.grid):
            raise ValueError("read-sharing projection grids differ across contigs")
        assert self.score is not None and self.contributions is not None and self.active is not None
        self.score += part.numerator
        self.contributions += part.deletions
        self.active |= part.active
        self.used_mask[contig_index] = True
        self.used_count += 1


_DEPTH_CACHE_BYTES = 256 << 20
_MAX_CONCURRENT_DEPTH = 2


def scan_libraries(
    contigs,
    sample_ids,
    published,
    parameters,
    seed,
    load_sharing,
    load_depth,
    map_work=map,
    *,
    load_groups=None,
    max_cache_bytes: int = _DEPTH_CACHE_BYTES,
    max_projection_bytes: int = _PROJECTION_BUFFER_BYTES,
    max_spill_bytes: int = _PROJECTION_SPILL_BYTES,
):
    """Each distinct accepted membership is fixed across the analysed contigs, including its discovery contig."""
    contigs = tuple(contigs)
    n_contigs = len(contigs)
    contig_set = frozenset(contigs)
    by_contig = defaultdict(list)
    for row in published:
        if row["contig"] in contig_set:
            by_contig[row["contig"]].append(row)

    split_contigs = [c for c in contigs if len(by_contig[c]) > 1]
    cached_depth: OrderedDict[str, tuple[np.ndarray, np.ndarray, int]] = OrderedDict()
    cached_bytes = 0
    cache_lock = threading.Lock()
    depth_sem = threading.Semaphore(max(1, min(_MAX_CONCURRENT_DEPTH, max(1, len(contigs)))))

    def recover(contig):
        nonlocal cached_bytes
        rows = sorted(by_contig[contig], key=lambda row: row["library"])
        sizes = [row["samples"] for row in rows]
        groups = None if load_groups is None else load_groups(contig)
        if groups is not None and (len(groups) != len(sizes) or [len(g) for g in groups] != sizes):
            groups = None
        if groups is None:
            with depth_sem:
                depth, positions = load_depth(contig)
                groups = read_library_records.published_groups(depth, positions, sizes, parameters)
            entry_bytes = int(getattr(depth, "nbytes", 0)) + int(getattr(positions, "nbytes", 0))
            if max_cache_bytes > 0 and entry_bytes <= max_cache_bytes:
                with cache_lock:
                    while cached_depth and cached_bytes + entry_bytes > max_cache_bytes:
                        _, (_, _, old_bytes) = cached_depth.popitem(last=False)
                        cached_bytes -= old_bytes
                    cached_depth[contig] = (depth, positions, entry_bytes)
                    cached_bytes += entry_bytes
        return [(members, (contig, row["library"])) for members, row in zip(groups, rows, strict=True)]

    origins = defaultdict(list)
    for leaves in map_work(recover, split_contigs):
        for members, origin in leaves:
            origins[members].append(origin)
    if not origins:
        with cache_lock:
            cached_depth.clear()
            cached_bytes = 0

    memberships = [tuple(range(len(sample_ids))), *origins]
    accum = [_LibraryAccumulator(len(members), n_contigs) for members in memberships]
    acc_locks = [threading.Lock() for _ in memberships]
    buf_lock = threading.Lock()
    kept: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    kept_bytes = 0
    spill_file: Any = None
    spilled_bytes = 0
    spilled_count = 0
    need_second_pass = False
    proj_limit = max(0, int(max_projection_bytes))
    spill_limit = max(0, int(max_spill_bytes))

    def _switch_to_second_pass() -> None:
        nonlocal kept_bytes, spill_file, spilled_bytes, spilled_count, need_second_pass
        need_second_pass = True
        kept.clear()
        kept_bytes = 0
        if spill_file is not None:
            try:
                spill_file.close()
            except OSError:
                pass
            spill_file = None
        spilled_bytes = 0
        spilled_count = 0

    def _ingest_pass1(lib_idx: int, c_idx: int, part: SharingProjection | None) -> None:
        nonlocal kept_bytes, spill_file, spilled_bytes, spilled_count
        if part is None:
            return
        with acc_locks[lib_idx]:
            accum[lib_idx].add(c_idx, part)
        if n_contigs <= 1:
            return
        num = np.ascontiguousarray(part.numerator, dtype=np.float64)
        dels = np.ascontiguousarray(part.deletions, dtype=np.float64)
        proj_bytes = int(num.nbytes) + int(dels.nbytes)
        with buf_lock:
            if need_second_pass:
                return
            if kept_bytes + proj_bytes <= proj_limit:
                kept.append((lib_idx, c_idx, num, dels))
                kept_bytes += proj_bytes
                return
            if spilled_bytes + proj_bytes <= spill_limit:
                try:
                    if spill_file is None:
                        spill_file = tempfile.TemporaryFile(mode="w+b")
                    spill_file.write(_SPILL_HEADER.pack(lib_idx, c_idx, dels.shape[0], len(num)))
                    spill_file.write(memoryview(num).cast("B"))
                    spill_file.write(memoryview(dels).cast("B"))
                    spilled_bytes += proj_bytes
                    spilled_count += 1
                    return
                except OSError:
                    _switch_to_second_pass()
                    return
            _switch_to_second_pass()

    def _stream_contig(c_idx: int, contig: str, consumer, *, include_all: bool = True, include_splits: bool = True) -> None:
        nonlocal cached_bytes
        if include_all:
            consumer(0, c_idx, project(load_sharing(contig), parameters))
        if include_splits and origins:
            with cache_lock:
                entry = cached_depth.pop(contig, None)
                if entry is not None:
                    cached_bytes -= entry[2]
            if entry is not None:
                depth, positions, _ = entry
                for lib_idx, curve in enumerate(read_library_records.split_curves(depth, positions, origins), start=1):
                    consumer(lib_idx, c_idx, project(curve, parameters))
            else:
                with depth_sem:
                    depth, positions = load_depth(contig)
                    for lib_idx, curve in enumerate(
                        read_library_records.split_curves(depth, positions, origins), start=1
                    ):
                        consumer(lib_idx, c_idx, project(curve, parameters))

    indexed_contigs = list(enumerate(contigs))
    try:
        for _ in map_work(lambda item: _stream_contig(item[0], item[1], _ingest_pass1), indexed_contigs):
            pass
        if n_contigs > 1:
            if not need_second_pass and spill_file is not None:
                try:
                    spill_file.flush()
                    spill_file.seek(0)
                except OSError:
                    _switch_to_second_pass()
            if not need_second_pass:
                for lib_idx, c_idx, num, dels in kept:
                    acc = accum[lib_idx]
                    if acc.used_count > 1 and acc.score is not None and acc.contributions is not None:
                        acc.loo[c_idx] = _leave_one_out_maximum(acc.score, acc.contributions, num, dels)
                kept.clear()
                kept_bytes = 0
                if spill_file is not None:
                    hdr_size = _SPILL_HEADER.size
                    try:
                        for _ in range(spilled_count):
                            hdr = spill_file.read(hdr_size)
                            if len(hdr) != hdr_size:
                                raise OSError("truncated read-sharing spill record")
                            lib_idx, c_idx, n_rows, n_grid = _SPILL_HEADER.unpack(hdr)
                            num_bytes = n_grid * 8
                            dels_bytes = n_rows * n_grid * 8
                            num_raw = spill_file.read(num_bytes)
                            dels_raw = spill_file.read(dels_bytes)
                            if len(num_raw) != num_bytes or len(dels_raw) != dels_bytes:
                                raise OSError("truncated read-sharing spill record")
                            num = np.frombuffer(num_raw, dtype=np.float64)
                            dels = np.frombuffer(dels_raw, dtype=np.float64).reshape(n_rows, n_grid)
                            acc = accum[lib_idx]
                            if acc.used_count > 1 and acc.score is not None and acc.contributions is not None:
                                acc.loo[c_idx] = _leave_one_out_maximum(acc.score, acc.contributions, num, dels)
                    except OSError:
                        _switch_to_second_pass()
            if need_second_pass:
                need_all = accum[0].used_count > 1
                need_splits = any(acc.used_count > 1 for acc in accum[1:])
                if need_all or need_splits:

                    def _ingest_pass2(lib_idx: int, c_idx: int, part: SharingProjection | None) -> None:
                        if part is None:
                            return
                        acc = accum[lib_idx]
                        if acc.used_count > 1 and acc.score is not None and acc.contributions is not None:
                            val = _leave_one_out_maximum(acc.score, acc.contributions, part.numerator, part.deletions)
                            with acc_locks[lib_idx]:
                                acc.loo[c_idx] = val

                    for _ in map_work(
                        lambda item: _stream_contig(
                            item[0], item[1], _ingest_pass2, include_all=need_all, include_splits=need_splits
                        ),
                        indexed_contigs,
                    ):
                        pass
    finally:
        if spill_file is not None:
            try:
                spill_file.close()
            except OSError:
                pass
    finalize_entries = [
        (
            members,
            [c for c, ok in zip(contigs, acc.used_mask, strict=True) if ok],
            acc,
            {c: acc.loo[c_idx] for c_idx, (c, ok) in enumerate(zip(contigs, acc.used_mask, strict=True)) if ok},
        )
        for members, acc in zip(memberships, accum, strict=True)
    ]
    rows = _finalize_many_sharing_scans(sample_ids, seed, finalize_entries)
    for index, (members, row) in enumerate(zip(memberships, rows, strict=True)):
        row.update(
            library="all" if index == 0 else f"split-{index}",
            member_indices=list(members),
            published_at=[dict(contig=c, library=k) for c, k in origins.get(members, ())],
        )
    return dict(schema=SCHEMA, label="read sharing (diagnostic)", interpretation=CAVEAT, run_seed=seed,
                multiplier_draws=MULTIPLIER_DRAWS, sample_ids=list(sample_ids), analysed_contigs=list(contigs),
                libraries=rows)


def identity(manifest, calibration_identity):
    """Bind the report record to its producers, run seed, checked calibration and selected axis."""
    return Derivation(
        code_dependency_identity(("results.read_sharing",)),
        dict(read_state=manifest["parameters"]["painting"]["read_state"],
             seed=manifest["realised_seeds"].get("simulation", 421),
             contigs=AnalysisContigs.from_manifest(manifest).included),
        NumericalPolicy(**manifest["numerical_policy"]), {"calibration": calibration_identity}, schema=SCHEMA,
    ).identity


def diagnostic(store, manifest, calibration, *, map_work=threaded_each):
    """Compute the run-report payload from immutable checked inputs. The report writer owns its publication."""
    contigs = AnalysisContigs.from_manifest(manifest).included
    seed = int(manifest["realised_seeds"].get("simulation", 421))
    parameters = read_library_records.read_state_parameters(manifest)
    identities = {c: records.expected(store, manifest, product="evidence", contig=c).identity for c in contigs}

    def sharing(contig):
        curve = records.load_read_sharing(store.contig(contig), identities[contig])
        if curve is None:
            raise InvariantError(f"{contig}: read-sharing evidence is missing")
        return curve

    def depth(contig):
        file = store.contig(contig)
        identity_c = identities[contig]
        positions = records.load_arrays(file, ("positions",), expected_identity=identity_c)["positions"]
        # Stream REF/ALT counts in bounded site chunks into total depth without materializing dense int32[N, L, 2].
        with records.open_arrays(file, ("counts",), expected_identity=identity_c) as arrays:
            counts_win = arrays["counts"]
            n_samples, n_sites = counts_win.shape[:2]
            out = np.empty((n_samples, n_sites), dtype=np.int32)
            cell_bytes = counts_win.dtype.itemsize * 2
            max_tile_rows = 64
            sample_tiles = getattr(counts_win, "sample_tiles", None)
            tiles = (
                sample_tiles(slice(0, n_samples), max_tile_rows)
                if callable(sample_tiles)
                else (slice(r0, min(n_samples, r0 + max_tile_rows)) for r0 in range(0, n_samples, max_tile_rows))
            )
            for tile in tiles:
                tile_rows = tile.stop - tile.start
                chunk = max(1, (8 << 20) // max(1, tile_rows * cell_bytes))
                for left in range(0, n_sites, chunk):
                    right = min(n_sites, left + chunk)
                    block = counts_win.gather(tile, slice(left, right))
                    # Keep ``out`` natively int32 (matching library_groups / read_sharing) instead of copying
                    # the full matrix to int64; validate the small chunk in int64 to refuse silent wraparound.
                    total = np.add(block[:, :, 0], block[:, :, 1], dtype=np.int64)
                    if total.size and (int(total.max()) > 0x7FFFFFFF or int(total.min()) < -0x80000000):
                        bad_row = tile.start + int(np.flatnonzero((total > 0x7FFFFFFF).any(axis=1) | (total < -0x80000000).any(axis=1))[0])
                        raise OverflowError(f"{contig}: sample {bad_row} read depth exceeds int32 range")
                    out[tile, left:right] = total
        return out, positions

    return scan_libraries(
        contigs,
        manifest["sample_ids"],
        calibration["read_libraries"],
        parameters,
        seed,
        sharing,
        depth,
        map_work,
        load_groups=lambda c: read_library_records.read_setup_groups(store, manifest, c),
    )


def calibration_report_inputs(results):
    """Checked calibration and the identity and lazy computation for its independent diagnostic report."""
    request = results.stage_request("calibration")
    if request is None:
        return None
    calibration = results.require(request)
    store = CheckpointStore(results.checkpoint_location)
    manifest = results.manifest
    return calibration, identity(manifest, request.identity), partial(diagnostic, store, manifest, calibration)
