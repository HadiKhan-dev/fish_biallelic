"""Per-library contamination (4.22 QC A): sufficient statistics per contig, the run's decision, corrected evidence.

Owns stages "contamination_cells" (per contig, after its painting) and "contamination" (run-wide, after every analysed
contig's cells, before the repaint). Order of the run: painting -> contamination_cells -> contamination -> repaint ->
pedigree -> family phase. The founder refit keeps the uncorrected evidence (known-truth runs: contamination left the
founders unchanged; it damaged the painting the pedigree reads and the pedigree).

- contamination_cells(c): the contig's painted genotype laws (the painting product's label pair posterior), the
  evidence counts and read model -> each library's population-law cells (g, q bin) and soft sites (split between
  dosages), every ordered pair's expected donor-law cells (g_i, g_D), the cohort's
  per-site ALT fraction sums, and the read model's heterozygote ALT mean per library, all in input coding.
- contamination: the cells summed over the analysed contigs; per library the population-law alpha and own error, the
  flag (science.painting.contamination.decide), and for flagged libraries the best sequenced donor.
- corrected_evidence(...): a consumer's ContigEvidence with the flagged libraries' likelihood rows replaced by the
  contamination model (donor law when a donor is named, else the population plug-in); unchanged when none is flagged.

Identities: cells bind the painting's and the evidence's; the decision binds every analysed contig's cells. Consumers
(repaint, pedigree preparation, family phase) bind the decision's identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from ...contracts.contigs import AnalysisContigs
from ...contracts.evidence import ContigEvidence
from ...contracts.likelihoods import LikelihoodView, _columns, gather_likelihoods
from ...core.concurrency import threaded_each
from ...core.errors import InvariantError
from ...science.painting import contamination as science
from ...science.painting.parameters import (
    CONTAMINATION_ALPHA_FLOOR,
    CONTAMINATION_CARE_ALPHA,
    CONTAMINATION_DONOR_RESIDUAL,
    CONTAMINATION_Z_FLOOR,
)
from ...store.protocol import claim, publish, resume
from ...store.store import CheckpointStore
from ..framework import RecordKey, ResourceRequest, Task
from .contamination_records import CELLS, CONTAMINATION, SCHEMA, decision, expected

if TYPE_CHECKING:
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

    def __init__(self, source: Any, flagged: np.ndarray, rows: np.ndarray) -> None:
        self.source = source
        self.flagged = np.asarray(flagged, dtype=np.int64)
        self.rows = np.ascontiguousarray(rows, dtype=np.float64)
        self.rows.flags.writeable = False
        self._row_of = {int(sample): pos for pos, sample in enumerate(self.flagged)}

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

    def gather(self, samples: slice, columns: Any) -> np.ndarray:
        cols = _columns(columns, self.source.shape[1])
        if (
            not isinstance(columns, slice)
            and cols.size
            and (int(cols.min()) < 0 or int(cols.max()) >= self.source.shape[1])
        ):
            cols = _normalize_int_indices(cols, self.source.shape[1], axis=1)
        selected = range(*samples.indices(self.source.shape[0]))
        hits = [(target, self._row_of[sample]) for target, sample in enumerate(selected) if sample in self._row_of]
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


def cells_run(root: str, contig: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """Publish the contig's contamination cells."""
    del resolved
    from ..evidence import records as evidence_records
    from ..inputs.products import task_inputs
    from . import records as painting_records

    reader, store = task_inputs(root)
    file = store.contig(contig)
    request = expected(store, reader.manifest, product="cells", contig=contig)
    with claim(file, CELLS, request.identity, blocking=False) as needed:
        if needed:
            # A23-P3: skip loading assembly panels, packed_emissions, and genotype_laws (never read here).
            painting = reader.require(
                reader.request(painting_records, "painting", contig, panels=False, emissions=False, genotypes=False),
                contig,
            )
            evidence_request = evidence_records.expected(store, reader.manifest, product="evidence", contig=contig)
            # counts and positions only (the likelihoods are not read here); rows follow the manifest's sample axis
            arrays = evidence_records.load_arrays(file, ("counts", "positions"),
                                                  expected_identity=evidence_request.identity)
            decisions = reader.read(reader.request(evidence_records, "summary", contig), contig)
            if decisions is None:
                raise InvariantError(f"{contig}: contamination cells require the evidence summary")
            counts = np.asarray(arrays["counts"])
            # A36-12: keep alt/depth in int32 (halves RAM vs int64) and free arrays + painting immediately.
            alt = counts[:, :, 1].astype(np.int32)
            depth = counts.sum(axis=2, dtype=np.int32)
            positions = np.asarray(arrays["positions"])
            del counts, arrays
            laws = science.painted_genotype_laws(
                painting, positions, search_alleles_reversed=False,
            )
            del painting, positions
            sample_ids = tuple(str(x) for x in reader.manifest["sample_ids"])
            if len(sample_ids) != alt.shape[0]:
                raise InvariantError(f"{contig}: evidence rows differ from the manifest's sample axis")
            fraction_sum, observed_count = science.cohort_sums(alt, depth)
            n = alt.shape[0]

            def population(i: int):
                q = science.leave_one_out_frequency(alt[i], depth[i], fraction_sum, observed_count)
                return science.population_cells(alt[i], depth[i], laws[i], q)

            cells = threaded_each(population, range(n))
            # one block of library rows per thread of the task's team (at most _DONOR_BLOCK rows), sharing the
            # law components built once for the contig
            width = max(1, min(_DONOR_BLOCK, -(-n // max(1, int(team)))))
            blocks = [(start, min(n, start + width)) for start in range(0, n, width)]
            components = science.law_components(laws)
            painted_mass = laws.sum(axis=(1, 2), dtype=np.float64)
            del laws
            donor_alt = np.empty((n, n, 3, 3))
            donor_ref = np.empty((n, n, 3, 3))

            def donor_block(bounds):
                lo, hi = bounds
                block_alt, block_ref = science.donor_cell_rows(alt, depth, components, lo, hi)
                donor_alt[lo:hi], donor_ref[lo:hi] = block_alt, block_ref

            threaded_each(donor_block, blocks)
            _, heterozygote = _read_model(decisions, n)
            soft = [c[2] for c in cells]
            publish(file, CELLS, request.identity, dict(
                schema=SCHEMA,
                sample_ids=list(sample_ids),
                population_alt=np.stack([c[0] for c in cells]),
                population_ref=np.stack([c[1] for c in cells]),
                # the sites split between dosages, library by library in sample order (science.SoftSites)
                soft_sites=np.asarray([len(s.bins) for s in soft], dtype=np.int64),
                soft_bins=np.concatenate([s.bins for s in soft]).astype(np.int16),
                soft_alt=np.concatenate([s.alt for s in soft]).astype(np.int32),
                soft_depth=np.concatenate([s.depth for s in soft]).astype(np.int32),
                soft_law=np.concatenate([s.law for s in soft]).astype(np.float32),
                donor_alt=donor_alt,
                donor_ref=donor_ref,
                heterozygote=heterozygote,
                painted_sites=painted_mass,
                fraction_sum=fraction_sum,
                observed_count=observed_count.astype(np.int32),
            ))
    return request.identity


def _soft_sites(payload) -> list:
    """A contig's soft sites (cells payload), one science.SoftSites per library in sample order."""
    counts = np.asarray(payload["soft_sites"], dtype=np.int64)
    stops = np.cumsum(counts)
    bins = np.asarray(payload["soft_bins"], dtype=np.int64)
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


def run(root: str, resolved: ResolvedConfiguration, *, team: int = 1) -> str:
    """Publish the run's contamination decision from every analysed contig's cells."""
    del resolved
    from itertools import batched
    from ..inputs.products import task_inputs

    reader, store = task_inputs(root)
    manifest = reader.manifest
    request = expected(store, manifest, product="contamination")
    with claim(store.run, CONTAMINATION, request.identity, blocking=False) as needed:
        if needed:
            contigs = tuple(AnalysisContigs.from_manifest(manifest).included)

            def _load_cells(contig: str) -> dict[str, Any]:
                part = expected(store, manifest, product="cells", contig=contig)
                saved = resume(store.contig(contig), CELLS, part.identity)
                if saved is None:
                    raise InvariantError(
                        f"the contamination decision requires every analysed contig's cells ({contig})"
                    )
                return saved.payload

            totals: dict[str, Any] = {}
            heterozygotes, sites, soft_parts = [], [], []
            # A23-P6: load contig CELLS in bounded parallel batches instead of serial I/O while holding the team.
            io_batch = max(1, min(4, int(team)))
            for batch in batched(contigs, io_batch, strict=False):
                payloads = [_load_cells(batch[0])] if len(batch) == 1 else threaded_each(_load_cells, batch)
                for payload in payloads:
                    for name in ("population_alt", "population_ref", "donor_alt", "donor_ref"):
                        value = np.asarray(payload[name], dtype=np.float64)
                        totals[name] = value if name not in totals else totals[name] + value
                    heterozygotes.append(np.asarray(payload["heterozygote"], dtype=np.float64))
                    sites.append(np.asarray(payload["painted_sites"], dtype=np.float64))
                    soft_parts.append(_soft_sites(payload))
                    sample_ids = tuple(payload["sample_ids"])
                del payloads
            weights = np.maximum(np.stack(sites), 1.0)
            heterozygote = (np.stack(heterozygotes) * weights).sum(axis=0) / weights.sum(axis=0)
            n = len(heterozygote)
            soft = [science.SoftSites.concatenate([part[i] for part in soft_parts]) for i in range(n)]
            del soft_parts
            # the zero-alpha reference only where the flag's zero-median fallback can read it
            support_from = science.support_floor(CONTAMINATION_ALPHA_FLOOR, CONTAMINATION_Z_FLOOR)

            def _fit_library(i: int):
                fit = science.fit_population(
                    totals["population_alt"][i], totals["population_ref"][i],
                    float(heterozygote[i]), soft[i], support_from=support_from,
                )
                # A36-12: release per-library SoftSites & cached_property arrays immediately after fitting.
                soft[i] = None
                return fit

            population = threaded_each(_fit_library, range(n))
            del soft
            _, _, flags = science.population_flags(
                population, alpha_floor=CONTAMINATION_ALPHA_FLOOR, z_floor=CONTAMINATION_Z_FLOOR,
            )
            flagged = np.flatnonzero(flags)
            errors = np.array([fit.error for fit in population])

            def scan(i: int):
                # rank donors by the likelihood-ratio statistic on each pair's own shared sites (log likelihoods over
                # different site sets are not comparable), all candidates at once; refine the best one
                candidates = np.flatnonzero(np.arange(n) != i)
                ranking = science.donor_statistics(totals["donor_alt"][i, candidates],
                                                   totals["donor_ref"][i, candidates], float(heterozygote[i]),
                                                   errors[candidates])
                # A23-B9 + A37-15b: mask non-finite entries before argmax and break exact ties by sample_ids.
                j = _select_donor(candidates, ranking, sample_ids)
                best = science.fit_donor(totals["donor_alt"][i, j], totals["donor_ref"][i, j],
                                         float(heterozygote[i]), float(errors[j]))
                same = science.same_homozygote_fraction(totals["donor_alt"][i, j], totals["donor_ref"][i, j])
                return j, best, same

            scanned = dict(zip(flagged.tolist(), threaded_each(scan, flagged.tolist()), strict=True))
            # the unflagged libraries' own same-homozygote minor fraction, pooled over every partner
            unflagged = np.setdiff1d(np.arange(n), flagged)
            pooled_alt = totals["donor_alt"].sum(axis=1)
            pooled_ref = totals["donor_ref"].sum(axis=1)
            own = np.array([science.same_homozygote_fraction(pooled_alt[i], pooled_ref[i]) for i in unflagged])
            baseline = float(np.nanmedian(own)) if np.isfinite(own).any() else 0.0
            outcome = science.decide(population, [scanned.get(i) for i in range(n)],
                                     alpha_floor=CONTAMINATION_ALPHA_FLOOR, z_floor=CONTAMINATION_Z_FLOOR,
                                     donor_residual=CONTAMINATION_DONOR_RESIDUAL, baseline=baseline)
            correction_alpha = np.where(outcome.donor >= 0, outcome.donor_alpha, outcome.alpha)
            # with no named donor, an own error at the grid's top means the fit absorbed foreign reads as error: alpha
            # is then a lower bound (one unsequenced source at 20 % read 0.037) and the library is marked for care
            at_bound = outcome.flagged & (outcome.donor < 0) & (outcome.error >= science.ERROR_GRID[-1] * (1 - 1e-12))
            publish(store.run, CONTAMINATION, request.identity, dict(
                schema=SCHEMA,
                sample_ids=list(sample_ids),
                alpha=outcome.alpha,
                error=outcome.error,
                statistic=outcome.statistic,
                z=outcome.z,
                flagged=outcome.flagged,
                donor=outcome.donor,
                donor_alpha=outcome.donor_alpha,
                donor_error=outcome.donor_error,
                donor_statistic=outcome.donor_statistic,
                residual=outcome.residual,
                same_homozygote_baseline=baseline,
                heterozygote=heterozygote,
                alpha_lower_bound=at_bound,
                interpret_with_care=outcome.flagged & ((correction_alpha > CONTAMINATION_CARE_ALPHA) | at_bound),
            ))
    return request.identity


def corrected_evidence(store: CheckpointStore, manifest: Mapping[str, Any], contig: str, evidence: ContigEvidence,
                       *, evidence_identity: str | None = None) -> ContigEvidence:
    """Replace flagged likelihood rows, or return the original evidence when there are no flags."""
    corrected, _ = corrected_evidence_with_rows(
        store, manifest, contig, evidence, evidence_identity=evidence_identity,
    )
    return corrected


def corrected_evidence_with_rows(
    store: CheckpointStore, manifest: Mapping[str, Any], contig: str, evidence: ContigEvidence,
    *, evidence_identity: str | None = None,
) -> tuple[ContigEvidence, tuple[int, ...]]:
    """Return corrected evidence and the sample indices whose likelihoods were replaced.

    The donor law uses the donor's painted genotype law, and for its unnamed mass its likelihood row scored under the
    painting's observation law. The replacement rows hold raw GLs for subsequent scoring.
    Derive the evidence record identity here when correction needs it and the caller lacks it.
    """
    from ..evidence import records as evidence_records
    from . import records as painting_records
    from ...science.shared.cohort import gather_laws, painting_cohort
    from ...science.shared.observation import background_likelihoods

    _, product = decision(store, manifest)
    flagged = np.flatnonzero(np.asarray(product["flagged"], dtype=bool))
    if flagged.size == 0:
        return evidence, ()
    if tuple(product["sample_ids"]) != tuple(evidence.sample_ids):
        raise InvariantError("contamination decision and evidence sample axes differ")
    if evidence_identity is None:
        evidence_identity = evidence_records.expected(store, manifest, product="evidence", contig=contig).identity
    file = store.contig(contig)
    cells = resume(file, CELLS, expected(store, manifest, product="cells", contig=contig).identity)
    if cells is None:
        raise InvariantError(f"{contig}: contamination correction requires the contig's cells")
    fraction_sum = np.asarray(cells.payload["fraction_sum"], dtype=np.float64)
    observed_count = np.asarray(cells.payload["observed_count"], dtype=np.int64)
    donor = np.asarray(product["donor"], dtype=np.int64)
    donors = sorted({int(donor[i]) for i in flagged if donor[i] >= 0})
    painted = None
    if donors:
        fine = painting_records.expected(store, manifest, product="painting", contig=contig)
        painting = painting_records.load(file, fine.identity, emissions=False)
        if painting is None:
            raise InvariantError(f"{contig}: the donor law requires the contig's painting")
        cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
        painted = science.painted_genotype_laws(
            painting, np.asarray(evidence.positions), rows=donors, search_alleles_reversed=False,
        )
    corrected_rows = np.empty((len(flagged), evidence.likelihoods.shape[1], 3), dtype=np.float64)
    # Only flagged samples use counts. Donor fallbacks use the original evidence, independently of correction order.
    with evidence_records.open_arrays(file, ("counts",), expected_identity=evidence_identity) as arrays:
        source = arrays["counts"]
        columns = np.arange(source.shape[1], dtype=np.int64)
        for pos, i in enumerate(flagged):
            counts = source.gather(slice(i, i + 1), columns)[0]
            alt = counts[:, 1].astype(np.int64)
            depth = counts.sum(axis=1, dtype=np.int64)
            q = science.leave_one_out_frequency(alt, depth, fraction_sum, observed_count)
            if donor[i] >= 0:
                j = int(donor[i])
                donor_row = slice(j, j + 1)
                donor_gl = gather_likelihoods(evidence.likelihoods, slice(None), donor_row)
                background = background_likelihoods(donor_gl, gather_laws(cohort, columns, donor_row))[0]
                q = science.donor_frequency(
                    painted[donors.index(j)], float(product["error"][j]), donor_gl[0], q,
                    background, epsilon=painting.robustness_epsilon, allele_misread=painting.allele_misread,
                )
                alpha, error = float(product["donor_alpha"][i]), float(product["donor_error"][i])
            else:
                alpha, error = float(product["alpha"][i]), float(product["error"][i])
            corrected_rows[pos] = science.corrected_likelihoods(
                alt, depth, error, float(product["heterozygote"][i]), alpha, q
            )
    likelihoods = CorrectedLikelihoods(evidence.likelihoods, flagged, corrected_rows)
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
