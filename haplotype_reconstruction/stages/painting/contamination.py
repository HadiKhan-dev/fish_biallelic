"""Per-library contamination (4.22 QC A): sufficient statistics per contig, the run's decision, corrected evidence.

Owns stages "contamination_cells" (per contig, after its painting) and "contamination" (run-wide, after every analysed
contig's cells). Founder refit keeps the uncorrected evidence. The pedigree reference decode uses corrected
observations on the refitted panel. Pedigree preparation and family phase also use corrected likelihoods.

- contamination_cells(c): the contig's painted genotype laws (the painting product's label pair posterior), the
  evidence counts and read model -> each library's population-law cells (g, q bin) and soft sites (split between
  dosages), every ordered pair's expected donor-law cells (g_i, g_D), the cohort's
  per-site ALT fraction sums, and the read model's heterozygote ALT mean per library, all in input coding.
- contamination: the cells summed over the analysed contigs; per library the population-law alpha and own error, the
  flag (science.painting.contamination.decide), and for flagged libraries the best sequenced donor.
- corrected_evidence(...): a consumer's ContigEvidence with the flagged libraries' likelihood rows replaced by the
  contamination model (donor law when a donor is named, else the population plug-in); unchanged when none is flagged.

Identities: cells bind the painting's and the evidence's; the decision binds every analysed contig's cells. Consumers
(reference decode, pedigree preparation, family phase) bind the decision's identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.likelihoods import LikelihoodView, _axis_indices, _columns, gather_likelihoods
from ...core.concurrency import threaded_each
from ...core.errors import InvariantError
from ...science.painting import contamination as science
from ...science.painting.parameters import (
    CONTAMINATION_ABSORBED_ERROR,
    CONTAMINATION_ALPHA_FLOOR,
    CONTAMINATION_CARE_ALPHA,
    CONTAMINATION_DONOR_RESIDUAL,
    CONTAMINATION_Z_FLOOR,
)
from ...store.store import CheckpointStore
from ..framework import RecordKey, ResourceRequest, Task, claim_and_publish, read_matching_header, require_record
from ..record_support import included_contigs, scoped_map, stamp_scope
from .contamination_records import CELLS, CONTAMINATION, SCHEMA, decision, expected

if TYPE_CHECKING:
    from ...contracts.painting import Painting
    from ..configure import ResolvedConfiguration
    from ..context import StageRun

# Donor rows of the pair products handled together (memory: block x N x 9 cells x 2, plus the indicator rows).
_DONOR_BLOCK = 64

__all__ = [
    "CorrectedLikelihoods",
    "cells_run",
    "corrected_evidence",
    "corrected_evidence_with_rows",
    "run",
    "task",
]


def _is_int_scalar(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _normalize_int_indices(arr: np.ndarray, axis_len: int, axis: int) -> np.ndarray:
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.int64)
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        if int(arr.max()) >= axis_len:
            raise IndexError(f"index {int(arr.max())} is out of bounds for axis {axis} with size {axis_len}")
        return np.asarray(arr, dtype=np.int64)
    idx = np.asarray(arr, dtype=np.int64)
    normalized = np.where(idx < 0, idx + axis_len, idx)
    if not bool(np.all((normalized >= 0) & (normalized < axis_len))):
        bad = int(idx[(normalized < 0) | (normalized >= axis_len)].flat[0])
        raise IndexError(f"index {bad} is out of bounds for axis {axis} with size {axis_len}")
    return normalized


def _parse_index_item(item: Any) -> tuple[str, Any, int]:
    """Classify one element of a selection tuple as (kind, value, consumed_data_axes)."""
    if item is None:
        return "newaxis", None, 0
    if item is Ellipsis:
        return "ellipsis", Ellipsis, 0
    if isinstance(item, slice):
        return "slice", item, 1
    if isinstance(item, (bool, np.bool_)):
        return "bool0", bool(item), 0
    if _is_int_scalar(item):
        return "int", int(item), 1
    if isinstance(item, np.ndarray):
        arr = item
        if arr.dtype == np.bool_:
            if arr.ndim == 0:
                return "bool0", bool(arr), 0
            return "bool", arr, arr.ndim
        if np.issubdtype(arr.dtype, np.integer):
            if arr.ndim == 0:
                return "int", int(arr), 1
            return "int_arr", arr, 1
        raise IndexError("arrays used as indices must be of integer (or boolean) type")
    arr = np.asarray(item)
    if arr.dtype == np.bool_:
        if arr.ndim == 0:
            return "bool0", bool(arr), 0
        return "bool", arr, arr.ndim
    if arr.ndim == 0:
        raise IndexError(
            "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays "
            "are valid indices"
        )
    if np.issubdtype(arr.dtype, np.integer):
        return "int_arr", arr, 1
    if arr.size == 0 and arr.dtype == np.float64:
        return "int_arr", np.empty(arr.shape, dtype=np.int64), 1
    raise IndexError("arrays used as indices must be of integer (or boolean) type")


class CorrectedLikelihoods(LikelihoodView):
    """Copy-on-write likelihood view replacing only flagged sample rows without copying unflagged libraries."""

    def __init__(
        self,
        source: Any,
        flagged: np.ndarray,
        rows: np.ndarray,
        *,
        contamination_weights: np.ndarray | None = None,
    ) -> None:
        self.source = source
        self.flagged = np.asarray(flagged, dtype=np.int64)
        self.rows = np.ascontiguousarray(rows, dtype=np.float64)
        self.rows.flags.writeable = False
        self._row_of = {int(sample): pos for pos, sample in enumerate(self.flagged)}
        if contamination_weights is None:
            cw = np.zeros(self.source.shape[0], dtype=np.float64)
            if self.flagged.size:
                cw[self.flagged] = 1.0
        else:
            cw = np.clip(np.asarray(contamination_weights, dtype=np.float64), 0.0, 1.0).copy()
        cw.flags.writeable = False
        self.contamination_weights = cw

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.source.shape

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float64)

    def __len__(self) -> int:
        return self.source.shape[0]

    @property
    def nbytes(self) -> int:
        return int(self.rows.nbytes)

    def gather(self, samples: Any, columns: Any) -> np.ndarray:
        cols = _columns(columns, self.source.shape[1])
        if (
            not isinstance(columns, slice)
            and cols.size
            and (int(cols.min()) < 0 or int(cols.max()) >= self.source.shape[1])
        ):
            cols = _normalize_int_indices(cols, self.source.shape[1], axis=1)
        selected = _axis_indices(samples, self.source.shape[0], "sample")
        hits = [
            (target, self._row_of[sample])
            for target, sample in enumerate(selected.tolist())
            if sample in self._row_of
        ]
        if not hits:
            return gather_likelihoods(self.source, cols, samples)
        if len(hits) == len(selected):
            out = np.empty((len(selected), len(cols), 3), dtype=np.float64)
            for target, pos in hits:
                out[target] = self.rows[pos, cols]
            return out
        out = np.array(gather_likelihoods(self.source, cols, samples), dtype=np.float64, copy=True)
        for target, pos in hits:
            out[target] = self.rows[pos, cols]
        return out

    @property
    def sample_tiles(self) -> Any:
        return self.source.sample_tiles  # AttributeError when the source has no sample tiles

    @property
    def pin_tables(self) -> Any:
        return self.source.pin_tables  # AttributeError when the source does not pin tables

    @property
    def table_bytes(self) -> Any:
        return self.source.table_bytes  # AttributeError when the source has no table size

    @property
    def resident_bytes(self) -> Any:
        source_bytes = self.source.resident_bytes  # AttributeError when the source has no resident copies

        def estimate(n_columns: int, samples: Any = slice(None)) -> int:
            selected = _axis_indices(samples, self.shape[0], "sample")
            n_flagged = sum(1 for sample in selected.tolist() if sample in self._row_of)
            return int(source_bytes(n_columns, samples)) + n_flagged * int(n_columns) * 24

        return estimate

    @property
    def resident_columns(self) -> Any:
        copy = self.source.resident_columns  # AttributeError when the source has no resident copies

        def resident(columns: Any, samples: Any = slice(None), **kwargs: Any) -> CorrectedLikelihoods:
            cols = _columns(columns, self.shape[1])
            if (
                not isinstance(columns, slice)
                and cols.size
                and (int(cols.min()) < 0 or int(cols.max()) >= self.shape[1])
            ):
                cols = _normalize_int_indices(cols, self.shape[1], axis=1)
            selected = _axis_indices(samples, self.shape[0], "sample")
            remapped_flagged: list[int] = []
            row_positions: list[int] = []
            for target, sample in enumerate(selected.tolist()):
                pos = self._row_of.get(sample)
                if pos is not None:
                    remapped_flagged.append(target)
                    row_positions.append(pos)
            sub_flagged = np.asarray(remapped_flagged, dtype=np.int64)
            sub_rows = (
                np.ascontiguousarray(self.rows[np.asarray(row_positions, dtype=np.int64)][:, cols], dtype=np.float64)
                if row_positions
                else np.empty((0, len(cols), 3), dtype=np.float64)
            )
            sub_cw = np.ascontiguousarray(self.contamination_weights[selected], dtype=np.float64)
            return CorrectedLikelihoods(
                copy(cols, samples, **kwargs), sub_flagged, sub_rows, contamination_weights=sub_cw,
            )

        return resident

    def materialise(self, out: np.ndarray | None = None) -> np.ndarray:
        result = self.gather(slice(None), slice(None))
        if out is not None:
            out[...] = result
            return out
        return result

    def _gather_unique_rows(self, indices: np.ndarray, cols_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_s, inv_s = np.unique(indices, return_inverse=True)
        if u_s.size == 0:
            sub = np.empty((0, len(cols_norm), 3), dtype=np.float64)
        elif int(u_s[-1]) - int(u_s[0]) + 1 == len(u_s):
            sub = self.gather(slice(int(u_s[0]), int(u_s[-1]) + 1), cols_norm)
        else:
            sub = np.empty((len(u_s), len(cols_norm), 3), dtype=np.float64)
            for target, sample in enumerate(u_s):
                s_int = int(sample)
                sub[target] = self.gather(slice(s_int, s_int + 1), cols_norm)[0]
        return sub, inv_s.reshape(indices.shape)

    def __getitem__(self, selection: Any) -> np.ndarray:
        raw_items = selection if isinstance(selection, tuple) else (selection,)
        parsed = [_parse_index_item(item) for item in raw_items]
        ellipsis_pos = [i for i, (kind, _, _) in enumerate(parsed) if kind == "ellipsis"]
        if len(ellipsis_pos) > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        total_axes = sum(consumed for _, _, consumed in parsed)
        if total_axes > 3:
            raise IndexError(f"too many indices for array: array is 3-dimensional, but {total_axes} were indexed")
        if len(ellipsis_pos) == 1:
            pos = ellipsis_pos[0]
            missing = 3 - total_axes
            parsed = parsed[:pos] + [("slice", slice(None), 1)] * missing + parsed[pos + 1 :]
            total_axes = 3
        if total_axes < 3:
            parsed.extend([("slice", slice(None), 1)] * (3 - total_axes))

        shape = self.shape
        normalized: list[tuple[str, Any, int]] = []
        axis = 0
        for kind, val, consumed in parsed:
            if kind in ("newaxis", "bool0"):
                normalized.append((kind, val, -1))
            elif kind == "slice":
                val.indices(shape[axis])
                normalized.append(("slice", val, axis))
                axis += 1
            elif kind == "int":
                axis_len = shape[axis]
                idx_val = val + axis_len if val < 0 else val
                if not 0 <= idx_val < axis_len:
                    raise IndexError(f"index {val} is out of bounds for axis {axis} with size {axis_len}")
                normalized.append(("int", idx_val, axis))
                axis += 1
            elif kind == "int_arr":
                idx_arr = _normalize_int_indices(val, shape[axis], axis)
                normalized.append(("int_arr", idx_arr, axis))
                axis += 1
            elif kind == "bool":
                expected = shape[axis : axis + consumed]
                if val.shape != expected:
                    raise IndexError(
                        f"boolean index did not match indexed array along axis {axis}; "
                        f"expected shape {expected}, got {val.shape}"
                    )
                for offset, coord in enumerate(np.nonzero(val)):
                    normalized.append(("int_arr", np.asarray(coord, dtype=np.int64), axis + offset))
                axis += consumed

        adv_shapes: list[tuple[int, ...]] = []
        for kind, val, _ in normalized:
            if kind == "bool0":
                adv_shapes.append((1,) if val else (0,))
            elif kind == "int_arr":
                adv_shapes.append(val.shape)
        if adv_shapes:
            try:
                broadcast_shape = np.broadcast_shapes(*adv_shapes)
            except ValueError:
                shapes_str = " ".join(str(s) for s in adv_shapes)
                raise IndexError(
                    f"shape mismatch: indexing arrays could not be broadcast together with shapes {shapes_str}"
                ) from None
            if 0 in broadcast_shape:
                dummy = np.broadcast_to(np.empty((), dtype=np.float64), shape)
                full_sel = tuple(
                    None if kind == "newaxis" else (np.bool_(val) if kind == "bool0" else val)
                    for kind, val, _ in normalized
                )
                return np.ascontiguousarray(dummy[full_sel], dtype=np.float64)

        # Fast path: no newaxis/bool0, basic axis-2 index, at most one 1D fancy index across axes 0 and 1.
        if len(normalized) == 3:
            (k0, v0, _), (k1, v1, _), (k2, v2, _) = normalized
            fancy_0 = k0 == "int_arr"
            fancy_1 = k1 == "int_arr"
            if (
                k2 in ("slice", "int")
                and not (fancy_0 and fancy_1)
                and (not fancy_0 or v0.ndim == 1)
                and (not fancy_1 or v1.ndim == 1)
            ):
                col_arg = np.array([v1], dtype=np.int64) if k1 == "int" else v1
                if k0 == "slice":
                    result = self.gather(v0, col_arg)
                elif k0 == "int":
                    result = self.gather(slice(v0, v0 + 1), col_arg)
                else:
                    cols_norm = _columns(col_arg, shape[1]) if isinstance(col_arg, slice) else col_arg
                    sub, inv_s = self._gather_unique_rows(v0, cols_norm)
                    if inv_s.size == sub.shape[0] and np.array_equal(inv_s, np.arange(sub.shape[0], dtype=np.int64)):
                        result = sub
                    else:
                        result = sub[inv_s]
                if k1 == "int":
                    result = result[:, 0]
                if k0 == "int":
                    result = result[0]
                if k2 == "slice":
                    return result if v2 == slice(None) else result[..., v2]
                return result[v2] if result.ndim == 1 else result[..., v2]

        # General path: gather only the compact unique referenced rows and columns, then delegate to NumPy.
        axis_entries: dict[int, tuple[str, Any]] = {ax: (kind, val) for kind, val, ax in normalized if ax >= 0}
        k0, v0 = axis_entries[0]
        k1, v1 = axis_entries[1]

        if k1 == "slice":
            col_arg = v1
            remapped_1: Any = slice(None)
        elif k1 == "int":
            col_arg = np.array([v1], dtype=np.int64)
            remapped_1 = 0
        else:
            u_c, inv_c = np.unique(v1, return_inverse=True)
            col_arg = u_c
            remapped_1 = inv_c.reshape(v1.shape)

        if k0 == "slice":
            sub = self.gather(v0, col_arg)
            remapped_0: Any = slice(None)
        elif k0 == "int":
            sub = self.gather(slice(v0, v0 + 1), col_arg)
            remapped_0 = 0
        else:
            cols_norm = _columns(col_arg, shape[1]) if isinstance(col_arg, slice) else col_arg
            sub, remapped_0 = self._gather_unique_rows(v0, cols_norm)

        remapped: list[Any] = []
        for kind, val, ax in normalized:
            if kind == "newaxis":
                remapped.append(None)
            elif kind == "bool0":
                remapped.append(np.bool_(val))
            elif ax == 0:
                remapped.append(remapped_0)
            elif ax == 1:
                remapped.append(remapped_1)
            else:
                remapped.append(val)
        return sub[tuple(remapped)]


def _read_model(decisions, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """(e, h) per library from the evidence read model actually applied; a fixed model gives e = its error and an
    even heterozygote."""
    model = decisions.read_model
    fit = model.candidates.get(model.selected) if model.applied and isinstance(model.candidates, Mapping) else None
    if fit is None:
        return np.full(n_samples, np.nan), np.full(n_samples, 0.5)
    error, heterozygote = fit.error_and_heterozygote()
    return np.asarray(error, dtype=np.float64), np.asarray(heterozygote, dtype=np.float64)


def _gather_counts_block(source: Any, r0: int, r1: int, c0: int, c1: int, n_pos: int) -> np.ndarray:
    """Read ``counts[r0:r1, c0:c1]`` from a ``PairWindows``/``WindowArray``/``ndarray`` without loading the contig."""
    if r1 <= r0 or c1 <= c0:
        return np.empty((max(0, r1 - r0), max(0, c1 - c0), 2), dtype=np.int32)
    cols = slice(None) if (c0 == 0 and c1 == n_pos) else slice(c0, c1)
    if hasattr(source, "gather"):
        return np.asarray(source.gather(slice(r0, r1), cols))
    return np.asarray(source[r0:r1, cols])


def cells_run(root: str, contig: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """Publish the contig's contamination cells."""
    del resolved
    from ..evidence import records as evidence_records
    from ..inputs.products import task_inputs
    from . import records as painting_records

    reader, store = task_inputs(root)
    file = store.contig(contig)
    request = expected(store, reader.manifest, product="cells", contig=contig)

    def _build() -> dict[str, Any]:
        # A23-P3: skip loading assembly panels, packed_emissions, and genotype_laws (never read here).
        painting = reader.require(
            reader.request(painting_records, "painting", contig, panels=False, emissions=False, genotypes=False),
            contig,
        )
        evidence_request = evidence_records.expected(store, reader.manifest, product="evidence", contig=contig)
        decisions = reader.read(reader.request(evidence_records, "summary", contig), contig)
        if decisions is None:
            raise InvariantError(f"{contig}: contamination cells require the evidence summary")
        positions = np.asarray(
            evidence_records.load_arrays(file, ("positions",), expected_identity=evidence_request.identity)["positions"]
        )
        sample_ids = tuple(str(x) for x in reader.manifest["sample_ids"])
        # Stream counts and painted genotype laws in bounded sample-major tiles (<= _CONTAM_CHUNK_BYTES) and never
        # materialize full-contig counts, float32[N, L, 3] laws, or 3 x float64[N, L] law_components concurrently.
        with evidence_records.open_arrays(file, ("counts",), expected_identity=evidence_request.identity) as arrays:
            source = arrays["counts"]
            n, n_pos = int(source.shape[0]), int(source.shape[1])
            if len(sample_ids) != n:
                raise InvariantError(f"{contig}: evidence rows differ from the manifest's sample axis")
            law_index = (
                science.PaintedLawIndex(painting, positions, search_alleles_reversed=False) if (n and n_pos) else None
            )
            del painting, positions
            fraction_sum = np.zeros(n_pos, dtype=np.float64)
            observed_count = np.zeros(n_pos, dtype=np.int64)
            law_sums = np.zeros((n_pos, 3), dtype=np.float64)
            painted_mass = np.zeros(n, dtype=np.float64)
            pop_alt = np.zeros((n, 3, science.Q_BINS), dtype=np.float64)
            pop_ref = np.zeros((n, 3, science.Q_BINS), dtype=np.float64)
            pooled_donor_alt = np.zeros((n, 3, 3), dtype=np.float64)
            pooled_donor_ref = np.zeros((n, 3, 3), dtype=np.float64)
            soft_counts = np.zeros(n, dtype=np.int64)
            soft_bins_all: list[np.ndarray] = []
            soft_alt_all: list[np.ndarray] = []
            soft_depth_all: list[np.ndarray] = []
            soft_law_all: list[np.ndarray] = []
            if law_index is not None:
                budget = max(1, int(science._CONTAM_CHUNK_BYTES))
                half = max(1, budget // 2)
                n_workers = max(1, int(team))
                worker_rows = max(1, min(n_workers, n))
                # Half budget for resident tile (alt/depth 8 + laws 12 + transient counts 8 = 28 B/cell),
                # half budget for concurrent per-worker population_cells/pooled scratch (<= 80 B/cell/worker).
                site_step = min(n_pos, max(1, half // max(1, 80 * worker_rows)))
                sample_step = max(1, min(n, half // max(1, 28 * site_step)))

                def _read_alt_depth(r0: int, r1: int, c0: int, c1: int) -> tuple[np.ndarray, np.ndarray]:
                    counts_blk = _gather_counts_block(source, r0, r1, c0, c1, n_pos)
                    alt_b = counts_blk[:, :, 1].astype(np.int32)
                    depth_b = np.add(counts_blk[:, :, 0], counts_blk[:, :, 1], dtype=np.int32)
                    del counts_blk
                    return alt_b, depth_b

                def _accumulate_block(
                    r0: int, r1: int, c0: int, c1: int, alt_b: np.ndarray, depth_b: np.ndarray, laws_b: np.ndarray,
                    soft_block: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
                ) -> None:
                    fs_sub = fraction_sum[c0:c1]
                    oc_sub = observed_count[c0:c1]
                    ls_sub = law_sums[c0:c1]
                    n_blk = r1 - r0

                    def _pop_row(loc: int):
                        q = science.leave_one_out_frequency(alt_b[loc], depth_b[loc], fs_sub, oc_sub)
                        return science.population_cells(alt_b[loc], depth_b[loc], laws_b[loc], q)

                    block_cells = threaded_each(_pop_row, range(n_blk))
                    for loc, (pa, pr, soft_item) in enumerate(block_cells):
                        pop_alt[r0 + loc] += pa
                        pop_ref[r0 + loc] += pr
                        if len(soft_item.bins):
                            soft_counts[r0 + loc] += len(soft_item.bins)
                            soft_block[loc].append((
                                soft_item.bins.astype(np.int16, copy=False),
                                soft_item.alt.astype(np.int32, copy=False),
                                soft_item.depth.astype(np.int32, copy=False),
                                soft_item.law.astype(np.float32, copy=False),
                            ))
                    del block_cells
                    # Pool donor-law sufficient statistics across all partners in O(N L) via linearity against law_sums;
                    # per-partner [F_flag, N, 3, 3] rows are computed in run() only for libraries flagged run-wide.
                    width = max(1, min(_DONOR_BLOCK, -(-n_blk // n_workers)))
                    blocks = [(lo, min(n_blk, lo + width)) for lo in range(0, n_blk, width)]

                    def _pooled_sub(bounds):
                        lo, hi = bounds
                        return lo, hi, *science.pooled_donor_cell_rows(
                            alt_b, depth_b, laws_b, ls_sub, lo, hi, chunk_bytes=budget,
                        )

                    for lo, hi, p_alt, p_ref in threaded_each(_pooled_sub, blocks):
                        pooled_donor_alt[r0 + lo : r0 + hi] += p_alt
                        pooled_donor_ref[r0 + lo : r0 + hi] += p_ref

                def _flush_soft(
                    soft_block: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]
                ) -> None:
                    for entries in soft_block:
                        for sb, sa, sd, sl in entries:
                            soft_bins_all.append(sb)
                            soft_alt_all.append(sa)
                            soft_depth_all.append(sd)
                            soft_law_all.append(sl)

                if sample_step == n and site_step == n_pos:
                    alt_b, depth_b = _read_alt_depth(0, n, 0, n_pos)
                    fraction_sum[:], observed_count[:] = science.cohort_sums(alt_b, depth_b)
                    laws_b = law_index.slice(slice(0, n), 0, n_pos)
                    law_sums[:] = science.law_component_sums(laws_b)
                    painted_mass[:] = laws_b.sum(axis=(1, 2), dtype=np.float64)
                    soft_block: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [
                        [] for _ in range(n)
                    ]
                    _accumulate_block(0, n, 0, n_pos, alt_b, depth_b, laws_b, soft_block)
                    _flush_soft(soft_block)
                    del alt_b, depth_b, laws_b
                else:
                    # Pass 1: accumulate per-site cohort/law sums and per-sample painted mass in sample-major order.
                    for r0 in range(0, n, sample_step):
                        r1 = min(n, r0 + sample_step)
                        row_slice = slice(r0, r1)
                        for c0 in range(0, n_pos, site_step):
                            c1 = min(n_pos, c0 + site_step)
                            alt_b, depth_b = _read_alt_depth(r0, r1, c0, c1)
                            fs, oc = science.cohort_sums(alt_b, depth_b)
                            fraction_sum[c0:c1] += fs
                            observed_count[c0:c1] += oc
                            del alt_b, depth_b, fs, oc
                            laws_b = law_index.slice(row_slice, c0, c1)
                            law_sums[c0:c1] += science.law_component_sums(laws_b)
                            painted_mass[r0:r1] += laws_b.sum(axis=(1, 2), dtype=np.float64)
                            del laws_b
                    # Pass 2: accumulate population cells, soft sites (sample-major, site-ascending), and pooled donors.
                    for r0 in range(0, n, sample_step):
                        r1 = min(n, r0 + sample_step)
                        row_slice = slice(r0, r1)
                        soft_block = [[] for _ in range(r1 - r0)]
                        for c0 in range(0, n_pos, site_step):
                            c1 = min(n_pos, c0 + site_step)
                            alt_b, depth_b = _read_alt_depth(r0, r1, c0, c1)
                            laws_b = law_index.slice(row_slice, c0, c1)
                            _accumulate_block(r0, r1, c0, c1, alt_b, depth_b, laws_b, soft_block)
                            del alt_b, depth_b, laws_b
                        _flush_soft(soft_block)
                del law_index
        _, heterozygote = _read_model(decisions, n)
        soft_bins = np.concatenate(soft_bins_all) if soft_bins_all else np.zeros(0, dtype=np.int16)
        soft_bins_all.clear()
        soft_alt = np.concatenate(soft_alt_all) if soft_alt_all else np.zeros(0, dtype=np.int32)
        soft_alt_all.clear()
        soft_depth = np.concatenate(soft_depth_all) if soft_depth_all else np.zeros(0, dtype=np.int32)
        soft_depth_all.clear()
        soft_law = np.concatenate(soft_law_all, axis=0) if soft_law_all else np.zeros((0, 3), dtype=np.float32)
        soft_law_all.clear()
        return dict(
            schema=SCHEMA, sample_ids=list(sample_ids),
            population_alt=pop_alt, population_ref=pop_ref,
            # the sites split between dosages, library by library in sample order (science.SoftSites)
            soft_sites=soft_counts,
            soft_bins=soft_bins,
            soft_alt=soft_alt,
            soft_depth=soft_depth,
            soft_law=soft_law,
            pooled_donor_alt=pooled_donor_alt, pooled_donor_ref=pooled_donor_ref, heterozygote=heterozygote,
            painted_sites=painted_mass, fraction_sum=fraction_sum,
            observed_count=observed_count.astype(np.int32),
        )

    return claim_and_publish(file, CELLS, request.identity, _build)


def _soft_sites(payload) -> list:
    """A contig's soft sites (cells payload), one science.SoftSites per library in sample order."""
    counts = np.asarray(payload["soft_sites"], dtype=np.int64)
    stops = np.cumsum(counts)
    # Keep bins compact as int16 (SoftSites._reads widens per library lazily when fitting, AUDIT-09a).
    raw_bins = np.asarray(payload["soft_bins"])
    if raw_bins.dtype == np.int16:
        bins = raw_bins
    elif raw_bins.size == 0 or (
        raw_bins.dtype.kind in "iu" and int(raw_bins.min()) >= -32768 and int(raw_bins.max()) <= 32767
    ):
        bins = raw_bins.astype(np.int16)
    else:
        bins = raw_bins.astype(np.int64, copy=False)
    # counts and laws as stored (int32, float32): SoftSites widens them per library where it computes
    alt = np.asarray(payload["soft_alt"])
    depth = np.asarray(payload["soft_depth"])
    law = np.asarray(payload["soft_law"]).reshape(-1, 3)
    return [science.SoftSites(bins[a:b], alt[a:b], depth[a:b], law[a:b])
            for a, b in zip(stops - counts, stops, strict=True)]


def _select_donor(candidates: np.ndarray, ranking: np.ndarray, sample_ids: tuple[str, ...]) -> int:
    """Pick the highest-ranked finite donor candidate, breaking exact ties deterministically by sample_ids."""
    finite_rank = np.where(np.isfinite(ranking), ranking, -np.inf)
    best_score = float(finite_rank.max())
    tied = np.flatnonzero(finite_rank == best_score)
    return int(min((int(candidates[k]) for k in tied), key=lambda idx: (sample_ids[idx], idx)))


def _select_donors(candidates: np.ndarray, ranking: np.ndarray, sample_ids: tuple[str, ...]) -> list[int]:
    """Select up to ``_DONOR_BMA_MAX_CANDIDATES`` top finite donor candidates within the BMA window (D08-03),
    ordered by descending statistic with deterministic tie-breaking by sample_ids."""
    if len(candidates) == 0:
        return []
    finite_rank = np.where(np.isfinite(ranking), ranking, -np.inf)
    best_score = float(finite_rank.max())
    if not np.isfinite(best_score):
        return [_select_donor(candidates, ranking, sample_ids)]
    cutoff = best_score - float(science._DONOR_BMA_STAT_WINDOW)
    keep = np.flatnonzero(finite_rank >= cutoff)
    ordered = sorted(
        (int(k) for k in keep.tolist()),
        key=lambda k: (-float(finite_rank[k]), sample_ids[int(candidates[k])], int(candidates[k])),
    )
    return [int(candidates[k]) for k in ordered[: int(science._DONOR_BMA_MAX_CANDIDATES)]]


def run(root: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """Publish the run's contamination decision from every analysed contig's cells."""
    del resolved
    from itertools import batched
    from ..inputs.products import task_inputs

    reader, store = task_inputs(root)
    manifest = reader.manifest
    request = expected(store, manifest, product="contamination")

    def _build() -> dict[str, Any]:
        with stamp_scope():
            contigs = included_contigs(manifest)

            def _load_cells(contig: str) -> dict[str, Any]:
                part = expected(store, manifest, product="cells", contig=contig)
                return require_record(
                    store.contig(contig), CELLS, part.identity,
                    error=f"the contamination decision requires every analysed contig's cells ({contig})",
                )

            totals: dict[str, Any] = {}
            pooled_alt: np.ndarray | None = None
            pooled_ref: np.ndarray | None = None
            pooled_contigs: list[str] = []
            heterozygotes, sites = [], []
            soft_by_sample: list[list] | None = None
            # A23-P6: load contig CELLS in bounded parallel batches instead of serial I/O while holding the team.
            io_batch = max(1, min(4, int(team)))
            for batch in batched(contigs, io_batch, strict=False):
                payloads = [_load_cells(batch[0])] if len(batch) == 1 else scoped_map(_load_cells, batch)
                for contig, payload in zip(batch, payloads, strict=True):
                    for name in ("population_alt", "population_ref"):
                        value = (
                            np.array(payload[name], dtype=np.float64, copy=True)
                            if name not in totals
                            else np.asarray(payload[name], dtype=np.float64)
                        )
                        if name not in totals:
                            totals[name] = value
                        else:
                            totals[name] += value
                    if "pooled_donor_alt" in payload:
                        pooled_contigs.append(contig)
                        pa = np.asarray(payload["pooled_donor_alt"], dtype=np.float64)
                        pr = np.asarray(payload["pooled_donor_ref"], dtype=np.float64)
                        if pooled_alt is None:
                            pooled_alt = pa.copy()
                            pooled_ref = pr.copy()
                        else:
                            assert pooled_ref is not None
                            pooled_alt += pa
                            pooled_ref += pr
                    else:
                        for name in ("donor_alt", "donor_ref"):
                            value = np.asarray(payload[name], dtype=np.float64)
                            if name not in totals:
                                totals[name] = value.copy()
                            else:
                                totals[name] += value
                    heterozygotes.append(np.asarray(payload["heterozygote"], dtype=np.float64))
                    sites.append(np.asarray(payload["painted_sites"], dtype=np.float64))
                    contig_soft = _soft_sites(payload)
                    if soft_by_sample is None:
                        soft_by_sample = [[] for _ in range(len(contig_soft))]
                    for i, item in enumerate(contig_soft):
                        if len(item.bins):
                            soft_by_sample[i].append(item)
                    del contig_soft
                    sample_ids = tuple(payload["sample_ids"])
                del payloads
            weights = np.maximum(np.stack(sites), 1.0)
            heterozygote = (np.stack(heterozygotes) * weights).sum(axis=0) / weights.sum(axis=0)
            n = len(heterozygote)
            if soft_by_sample is None:
                soft_by_sample = [[] for _ in range(n)]
            # the zero-alpha reference only where the flag's zero-spread fallback can read it
            support_from = CONTAMINATION_ALPHA_FLOOR

            def _fit_library(i: int):
                # Concatenate and release one library at a time so whole-genome soft sites never double up (AUDIT-09a).
                assert soft_by_sample is not None
                sample_soft = science.SoftSites.concatenate(soft_by_sample[i])
                soft_by_sample[i].clear()
                return science.fit_population(
                    totals["population_alt"][i], totals["population_ref"][i],
                    float(heterozygote[i]), sample_soft, support_from=support_from,
                )

            population = threaded_each(_fit_library, range(n))
            soft_by_sample = None
            _, _, flag_weight = science.contamination_weights(
                population, alpha_floor=CONTAMINATION_ALPHA_FLOOR, z_floor=CONTAMINATION_Z_FLOOR,
            )
            flags = flag_weight > 0.0
            flagged = np.flatnonzero(flags)
            errors = np.array([fit.error for fit in population])

            flagged_alt: np.ndarray | None = None
            flagged_ref: np.ndarray | None = None
            if len(flagged) and pooled_contigs:
                from ..evidence import records as evidence_records
                from . import records as painting_records

                n_flag = len(flagged)
                if "donor_alt" in totals:
                    # Mixed dense/pooled CELLS (T2-11): seed flagged rows from dense contigs and fold their
                    # totals into pooled_* once without re-reading dense contigs or double-counting later.
                    dense_alt = totals.pop("donor_alt")
                    dense_ref = totals.pop("donor_ref")
                    flagged_alt = np.array(dense_alt[flagged], dtype=np.float64, copy=True)
                    flagged_ref = np.array(dense_ref[flagged], dtype=np.float64, copy=True)
                    assert pooled_alt is not None and pooled_ref is not None
                    pooled_alt = pooled_alt + dense_alt.sum(axis=1)
                    pooled_ref = pooled_ref + dense_ref.sum(axis=1)
                    del dense_alt, dense_ref
                else:
                    flagged_alt = np.zeros((n_flag, n, 3, 3), dtype=np.float64)
                    flagged_ref = np.zeros((n_flag, n, 3, 3), dtype=np.float64)
                flag_list = flagged.tolist()
                n_workers = max(1, int(team))
                for contig in pooled_contigs:
                    painting = reader.require(
                        reader.request(painting_records, "painting", contig, panels=False, emissions=False, genotypes=False),
                        contig,
                    )
                    file = store.contig(contig)
                    ev_req = evidence_records.expected(store, manifest, product="evidence", contig=contig)
                    positions = np.asarray(
                        evidence_records.load_arrays(file, ("positions",), expected_identity=ev_req.identity)["positions"]
                    )
                    n_pos = len(positions)
                    if not n_pos:
                        del painting, positions
                        continue
                    law_index = science.PaintedLawIndex(painting, positions, search_alleles_reversed=False)
                    del painting, positions
                    budget = max(1, int(science._CONTAM_CHUNK_BYTES))
                    half = max(1, budget // 2)
                    target_f = min(n_flag, _DONOR_BLOCK)
                    # Flagged side: alt/depth (8) + laws (12) + f_alt/f_ref/mask/w_alt/w_ref (40) <= 64 B/cell.
                    # Donor side: donor_laws (12) + single widened donor_h (8) <= 24 B/cell.
                    site_step = min(
                        n_pos,
                        max(1, half // max(1, 64 * target_f)),
                        max(1, half // max(1, 24 * min(n, n_workers))),
                    )
                    f_step = max(1, min(n_flag, half // max(1, 64 * site_step)))
                    d_step = max(1, min(n, half // max(1, 24 * site_step)))
                    assert flagged_alt is not None and flagged_ref is not None
                    with evidence_records.open_arrays(file, ("counts",), expected_identity=ev_req.identity) as arrays:
                        source = arrays["counts"]
                        for c0 in range(0, n_pos, site_step):
                            c1 = min(n_pos, c0 + site_step)
                            width_c = c1 - c0
                            for f0 in range(0, n_flag, f_step):
                                f1 = min(n_flag, f0 + f_step)
                                flag_alt_ch = np.empty((f1 - f0, width_c), dtype=np.int32)
                                flag_depth_ch = np.empty((f1 - f0, width_c), dtype=np.int32)
                                for pos_f, i_f in enumerate(flag_list[f0:f1]):
                                    row = _gather_counts_block(source, i_f, i_f + 1, c0, c1, n_pos)[0]
                                    flag_alt_ch[pos_f] = row[:, 1]
                                    np.add(row[:, 0], row[:, 1], dtype=np.int32, out=flag_depth_ch[pos_f])
                                flag_laws_ch = law_index.slice(flagged[f0:f1], c0, c1)
                                for d0 in range(0, n, d_step):
                                    d1 = min(n, d0 + d_step)
                                    donor_laws_ch = law_index.slice(slice(d0, d1), c0, c1)
                                    c_alt, c_ref = science.donor_cell_block(
                                        flag_alt_ch, flag_depth_ch, flag_laws_ch, donor_laws_ch,
                                        chunk_bytes=budget, map_work=threaded_each, donor_block=_DONOR_BLOCK,
                                    )
                                    flagged_alt[f0:f1, d0:d1] += c_alt
                                    flagged_ref[f0:f1, d0:d1] += c_ref
                                    del donor_laws_ch, c_alt, c_ref
                                del flag_alt_ch, flag_depth_ch, flag_laws_ch
                    del law_index

        def scan(item: tuple[int, int]):
            pos_f, i = item
            # Rank donors by LRT statistic on each pair's shared sites and retain top BMA candidates (D08-03).
            candidates = np.flatnonzero(np.arange(n) != i)
            row_alt = flagged_alt[pos_f] if flagged_alt is not None else totals["donor_alt"][i]
            row_ref = flagged_ref[pos_f] if flagged_ref is not None else totals["donor_ref"][i]
            ranking = science.donor_statistics(row_alt[candidates], row_ref[candidates],
                                               float(heterozygote[i]), errors[candidates])
            top_donors = _select_donors(candidates, ranking, sample_ids)
            fits = []
            for j in top_donors:
                fit_j = science.fit_donor(row_alt[j], row_ref[j], float(heterozygote[i]), float(errors[j]))
                same_j = science.same_homozygote_fraction(row_alt[j], row_ref[j])
                fits.append((j, fit_j, same_j))
            return tuple(fits)

        flagged_items = list(enumerate(flagged.tolist()))
        scanned = dict(zip(flagged.tolist(), threaded_each(scan, flagged_items), strict=True))
        # Continuous clean-weighted median of same-homozygote minor fraction over all libraries (D08-02):
        # matches nanmedian(own[unflagged]) when weights are binary and varies continuously across thresholds.
        if pooled_alt is None:
            pooled_alt = totals["donor_alt"].sum(axis=1)
            pooled_ref = totals["donor_ref"].sum(axis=1)
        elif "donor_alt" in totals:
            pooled_alt = pooled_alt + totals["donor_alt"].sum(axis=1)
            pooled_ref = pooled_ref + totals["donor_ref"].sum(axis=1)
        assert pooled_ref is not None
        own_all = np.array([science.same_homozygote_fraction(pooled_alt[i], pooled_ref[i]) for i in range(n)])
        baseline = science.weighted_median(own_all, 1.0 - flag_weight)
        outcome = science.decide(population, [scanned.get(i) for i in range(n)],
                                 alpha_floor=CONTAMINATION_ALPHA_FLOOR, z_floor=CONTAMINATION_Z_FLOOR,
                                 donor_residual=CONTAMINATION_DONOR_RESIDUAL, baseline=baseline)
        correction_alpha = outcome.correction_alpha
        # with no named donor, a large own error means the fit took foreign reads that do not follow the cohort
        # frequency as error: alpha is then a lower bound (one unsequenced source at 20 % read 0.037 in 4.49) and the
        # library is marked for care
        at_bound = outcome.flagged & (outcome.donor < 0) & (outcome.error >= CONTAMINATION_ABSORBED_ERROR)
        donor_weights_payload = [
            [[int(j), float(w), float(a), float(e)] for j, w, a, e in items]
            for items in (outcome.donor_weights or (() for _ in range(n)))
        ]
        return dict(
            schema=SCHEMA, sample_ids=list(sample_ids),
            alpha=outcome.alpha, error=outcome.error, statistic=outcome.statistic, z=outcome.z,
            flagged=outcome.flagged, flag_weight=flag_weight,
            donor=outcome.donor, donor_alpha=outcome.donor_alpha,
            donor_error=outcome.donor_error, donor_statistic=outcome.donor_statistic,
            donor_weights=donor_weights_payload, correction_alpha=correction_alpha,
            residual=outcome.residual, same_homozygote_baseline=baseline, heterozygote=heterozygote,
            alpha_lower_bound=at_bound,
            interpret_with_care=outcome.flagged & ((correction_alpha > CONTAMINATION_CARE_ALPHA) | at_bound),
        )

    return claim_and_publish(store.run, CONTAMINATION, request.identity, _build)


def corrected_evidence(store: CheckpointStore, manifest: Mapping[str, Any], contig: str, evidence: ContigEvidence,
                       *, evidence_identity: str | None = None) -> ContigEvidence:
    """Replace flagged likelihood rows, or return the original evidence when there are no flags."""
    corrected, _ = corrected_evidence_with_rows(
        store, manifest, contig, evidence, evidence_identity=evidence_identity,
    )
    return corrected


def corrected_evidence_with_rows(
    store: CheckpointStore, manifest: Mapping[str, Any], contig: str, evidence: ContigEvidence,
    *, evidence_identity: str | None = None, painting: Painting | None = None,
) -> tuple[ContigEvidence, tuple[int, ...]]:
    """Return corrected evidence and the sample indices whose likelihoods were replaced.

    The donor law uses the donor's painted genotype law, and for its unnamed mass its likelihood row scored under the
    painting's observation law. The replacement rows hold raw GLs for subsequent scoring.
    A caller with the checked fine painting and its genotype laws can share that read for named donors.
    Derive the evidence record identity here when correction needs it and the caller lacks it.
    """
    from ..evidence import records as evidence_records
    from . import records as painting_records
    from ...science.shared.cohort import gather_laws, painting_cohort
    from ...science.shared.observation import background_likelihoods

    with stamp_scope():
        _, product = decision(store, manifest)
        flagged_bool = np.asarray(product["flagged"], dtype=bool)
        if "flag_weight" in product and product["flag_weight"] is not None:
            flag_weight = np.clip(np.asarray(product["flag_weight"], dtype=np.float64), 0.0, 1.0)
            active_mask = flag_weight > 0.0
        else:
            flag_weight = flagged_bool.astype(np.float64)
            active_mask = flagged_bool
        flagged = np.flatnonzero(active_mask)
        if flagged.size == 0:
            return evidence, ()
        if tuple(product["sample_ids"]) != tuple(evidence.sample_ids):
            raise InvariantError("contamination decision and evidence sample axes differ")
        if evidence_identity is None:
            evidence_identity = evidence_records.expected(store, manifest, product="evidence", contig=contig).identity
        file = store.contig(contig)
        cells_payload = read_matching_header(
            file, CELLS, expected(store, manifest, product="cells", contig=contig).identity,
            ("fraction_sum", "observed_count"), schemas=SCHEMA,
        )
        if cells_payload is None:
            raise InvariantError(f"{contig}: contamination correction requires the contig's cells")
        fraction_sum = np.asarray(cells_payload["fraction_sum"], dtype=np.float64)
        observed_count = np.asarray(cells_payload["observed_count"], dtype=np.int64)
        donor = np.asarray(product["donor"], dtype=np.int64)
        raw_dw = product.get("donor_weights")
        # Resolve per-flagged-library BMA donor tuples [(j, w_j, alpha_j, error_j), ...] (D08-03).
        bma_donors: dict[int, list[tuple[int, float, float, float]]] = {}
        donor_counts: dict[int, int] = {}
        for i_arr in flagged:
            i = int(i_arr)
            entries: list[tuple[int, float, float, float]] = []
            if raw_dw is not None and i < len(raw_dw) and raw_dw[i]:
                for item in raw_dw[i]:
                    j, w_j, a_j, e_j = int(item[0]), float(item[1]), float(item[2]), float(item[3])
                    if j >= 0 and w_j > 0.0:
                        entries.append((j, w_j, a_j, e_j))
            elif donor[i] >= 0:
                entries.append((int(donor[i]), 1.0, float(product["donor_alpha"][i]), float(product["donor_error"][i])))
            bma_donors[i] = entries
            for j, _, _, _ in entries:
                donor_counts[j] = donor_counts.get(j, 0) + 1
        donors = sorted(donor_counts)
        donor_idx = {j: pos for pos, j in enumerate(donors)}
        painted = None
        if donors:
            if painting is None:
                fine = painting_records.expected(store, manifest, product="painting", contig=contig)
                painting = painting_records.load(file, fine.identity, emissions=False)
                if painting is None:
                    raise InvariantError(f"{contig}: the donor law requires the contig's painting")
            cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
            painted = science.painted_genotype_laws(
                painting, np.asarray(evidence.positions), rows=donors, search_alleles_reversed=False,
            )
    corrected_rows = np.empty((len(flagged), evidence.likelihoods.shape[1], 3), dtype=np.float64)
    donor_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    # Only flagged samples use counts. Donor fallbacks use the original evidence, independently of correction order.
    # Group by primary donor so donor_cache holds at most one repeated donor at a time while writing corrected_rows.
    resident = getattr(evidence, "counts", None)
    count_source = (
        nullcontext({"counts": resident})
        if resident is not None
        else evidence_records.open_arrays(file, ("counts",), expected_identity=evidence_identity)
    )
    with count_source as arrays:
        source = arrays["counts"]
        columns = np.arange(source.shape[1], dtype=np.int64)
        for pos in sorted(range(len(flagged)), key=lambda p: (int(donor[flagged[p]]), p)):
            i = int(flagged[pos])
            counts = source[i] if isinstance(source, np.ndarray) else source.gather(slice(i, i + 1), columns)[0]
            alt = counts[:, 1].astype(np.int64)
            depth = np.add(counts[:, 0], counts[:, 1], dtype=np.int64)
            q_loo = science.leave_one_out_frequency(alt, depth, fraction_sum, observed_count)
            het_i = float(product["heterozygote"][i])
            entries = bma_donors[i]
            components: list[tuple[float, float, float, np.ndarray]] = []
            w_donor_sum = 0.0
            for j, w_j, a_j, e_j in entries:
                remaining = donor_counts[j]
                cached = donor_cache.get(j)
                if cached is None:
                    donor_row = slice(j, j + 1)
                    donor_gl = gather_likelihoods(evidence.likelihoods, slice(None), donor_row)
                    donor_gl_row = donor_gl[0]
                    background = background_likelihoods(donor_gl, gather_laws(cohort, columns, donor_row))[0]
                    if remaining > 1:
                        donor_cache[j] = (donor_gl_row, background)
                else:
                    donor_gl_row, background = cached
                remaining -= 1
                donor_counts[j] = remaining
                if remaining == 0:
                    donor_cache.pop(j, None)
                q_j = science.donor_frequency(
                    painted[donor_idx[j]], float(product["error"][j]), donor_gl_row, q_loo,
                    background, epsilon=painting.robustness_epsilon, allele_misread=painting.allele_misread,
                )
                del donor_gl_row, background
                components.append((w_j, a_j, e_j, q_j))
                w_donor_sum += w_j
            w_pop = max(0.0, 1.0 - w_donor_sum)
            if w_pop > 0.0 or not components:
                components.append((
                    w_pop if w_pop > 0.0 else 1.0,
                    float(product["alpha"][i]),
                    float(product["error"][i]),
                    q_loo,
                ))
            row_gl = science.bma_corrected_likelihoods(alt, depth, het_i, components)
            w_i = float(flag_weight[i])
            if w_i < 1.0:
                # Smooth log-GL interpolation between raw evidence (w=0) and BMA contamination model (w=1) (D08-02).
                orig = gather_likelihoods(evidence.likelihoods, slice(None), slice(i, i + 1))[0]
                orig_sum = orig.sum(axis=1, keepdims=True)
                orig_norm = np.divide(orig, orig_sum, out=np.full_like(orig, 1.0 / 3.0), where=orig_sum > 0.0)
                log_mix = (1.0 - w_i) * np.log(np.maximum(orig_norm, 1e-300)) + w_i * np.log(np.maximum(row_gl, 1e-300))
                log_mix -= log_mix.max(axis=1, keepdims=True)
                mix_gl = np.exp(log_mix)
                mix_gl /= mix_gl.sum(axis=1, keepdims=True)
                mix_gl[depth == 0] = 1.0 / 3.0
                row_gl = mix_gl
            corrected_rows[pos] = row_gl
    likelihoods = CorrectedLikelihoods(
        evidence.likelihoods, flagged, corrected_rows, contamination_weights=flag_weight,
    )
    return replace(evidence, likelihoods=likelihoods), tuple(flagged.tolist())


def cells_task(key, context: StageRun) -> Task:
    """A contig's contamination cells."""
    # A23-P6 / A35-06: cap narrow I/O-bound cells task at 4 cores so peer contigs overlap instead of stalling.
    return Task(
        key, cells_run, (context.root, key.scope, context.resolved),
        outputs=(RecordKey(key.scope, CELLS),),
        resources=ResourceRequest(1, max(1, min(context.cores, 4))), thread_argument="team",
    )


def task(key, context: StageRun) -> Task:
    """Declare the contamination cells (per contig) or the run's decision (the stage of the key)."""
    if key.stage == "contamination_cells":
        return cells_task(key, context)
    return Task(
        key, run, (context.root, context.resolved),
        outputs=(RecordKey("run", CONTAMINATION),),
        resources=ResourceRequest(1, context.cores), thread_argument="team",
    )
