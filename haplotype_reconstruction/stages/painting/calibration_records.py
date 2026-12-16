"""Derivations and readers of the run-level painting calibration.

The calibration's boundary_profile contains nominal independent-cell likelihood limits.
Shared reads can lower coverage substantially, to at most 18.13% in the round-2 stress case.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from typing import Any

import numpy as np

from ...contracts.payload import from_payload, to_payload
from ...contracts.roles import require_schema
from ...core.digest import json_digest
from ...core.errors import InputError, InvariantError
from ...science.painting.parameters import PaintingParameters
from ...store.identity import code_dependency_identity
from ...store.protocol import read_items
from ...store.store import CheckpointStore
from ..record_support import (
    DerivationCache,
    RecordReader,
    dict_reader,
    included_contig_set,
    included_contigs,
    manifest_policy_and_ties,
    result_reader_if_present,
    scoped_map,
    stage_derivation,
    stamp_contigs,
    stamp_scope,
    validated_contig,
)

KEYS = dict(
    read_setup="painting/calibration/read_setup",
    reference="painting/calibration/reference",
    reference_fold="painting/calibration/reference_fold",
    outlier="painting/calibration/outlier",
    divisor_fit="painting/calibration/divisor_fit",
    divisor="painting/calibration/divisor",
    calibration="painting/calibration",
)
BARRIERS = frozenset(("assemblies", "setups", "divisors"))
_RUN_PRODUCTS = frozenset(("outlier", "calibration"))
_CONTIG_PRODUCTS = frozenset(("read_setup", "reference", "reference_fold", "divisor_fit", "divisor"))
_DERIVATION_SCHEMA = 2
_RUN_KEYS = ("observation", "relatedness/families")
_CONTIG_KEYS = ("input/payload", "evidence", "assembly/final")
_CODE_ROOTS = (
    "science.painting.calibration",
    "science.painting.genotype_laws",
    "science.painting.observation_fit",
    "stages.painting.calibration_tasks",
    "stages.painting.calibration_records",
)


def Reader(
    identity: str, key: str, schema: int = 1, items: tuple[str, ...] | None = None
) -> RecordReader[dict[str, Any]]:
    return dict_reader(identity, key, schema=schema, items=items)


REFERENCE_SHARD_BYTES = 128 << 20
REFERENCE_META_FIELDS = ("schema", "sharded", "shard_count", "shard_rows", "total_cells", "min_marker", "max_marker")


def reference_fold_key(fold: int) -> str:
    return f"{KEYS['reference_fold']}/{int(fold)}"


def reference_shard_key(row_start: int, row_stop: int, key: str = KEYS["reference"]) -> str:
    """Record key of one sample-slab shard ``[row_start, row_stop)`` of ``key``."""
    return f"{key}/shard/{int(row_start)}-{int(row_stop)}"


def fit_round(fold: int, divisor: float | None = None) -> str:
    return str(fold) if divisor is None else f"{fold}-{float(divisor)}"


def fit_key(fold: int, divisor: float) -> str:
    return f"{KEYS['divisor_fit']}/{fit_round(fold, divisor)}"


def barrier_key(name: str) -> str:
    if name not in BARRIERS:
        raise InputError(f"unsupported calibration barrier {name!r}")
    return f"painting/calibration/barrier/{name}"


def divisor_pooled_key(identity: str) -> str:
    return f"painting/calibration/divisor_pooled/{identity}"


class _CalibrationBundle:
    """Single per-run calibration derivation DAG with O(1) precomputed digests (ACT-40 / AUD-59)."""

    def __init__(
        self,
        contigs: tuple[str, ...],
        inputs: Mapping[str, str],
        params: PaintingParameters,
        policy: Any,
        ties: Any,
        code: Any,
    ) -> None:
        self.contigs = contigs
        self.params = params
        self._policy = policy
        self._ties = ties
        self._code = code
        self._lock = threading.Lock()
        self._contigs_digest = json_digest(contigs)
        self._params_digest = json_digest(to_payload(params))
        self._inputs_digest = json_digest(dict(sorted(inputs.items())))
        self._setups: dict[str, str] = {}
        self._setups_digest: str | None = None
        self._divisors: dict[str, str] = {}
        self._divisors_digest: str | None = None
        self._folds: dict[tuple[str, int], str] = {}
        self._divisor_fits: dict[tuple[str, int, float], str] = {}
        self._references: dict[str, str] = {}
        self._outlier: str | None = None
        self._calibration: str | None = None
        self._barriers: dict[str, str] = {}
        self._divisor_pooled: str | None = None

    def _id(self, which: str, scope: str | None = None, upstream: Mapping[str, str] | None = None) -> str:
        # inputs_digest commits to every contig's (assembly, evidence, map) identity in O(1) bytes per call.
        bound: dict[str, str] = {"inputs": self._inputs_digest}
        if upstream:
            bound.update(upstream)
        return stage_derivation(
            _CODE_ROOTS,
            dict(
                product=which,
                contig=scope,
                contigs=self._contigs_digest,
                parameters=self._params_digest,
                derivation_schema=_DERIVATION_SCHEMA,
            ),
            bound,
            policy=self._policy,
            reverse=self._ties.reverse,
            keep=self._ties.keep,
            code=self._code,
        ).identity

    def _setup_locked(self, contig: str) -> str:
        found = self._setups.get(contig)
        if found is None:
            found = self._id("read_setup", contig)
            self._setups[contig] = found
        return found

    def _setups_digest_locked(self) -> str:
        if self._setups_digest is None:
            self._setups_digest = json_digest({c: self._setup_locked(c) for c in self.contigs})
        return self._setups_digest

    def _divisor_locked(self, contig: str) -> str:
        found = self._divisors.get(contig)
        if found is None:
            found = self._id("divisor", contig, {"setups": self._setups_digest_locked()})
            self._divisors[contig] = found
        return found

    def _divisors_digest_locked(self) -> str:
        if self._divisors_digest is None:
            self._divisors_digest = json_digest({c: self._divisor_locked(c) for c in self.contigs})
        return self._divisors_digest

    def _fold_locked(self, contig: str, fold: int) -> str:
        slot = (contig, int(fold))
        found = self._folds.get(slot)
        if found is None:
            found = self._id(f"reference_fold/{int(fold)}", contig, {"divisors": self._divisors_digest_locked()})
            self._folds[slot] = found
        return found

    def _reference_locked(self, contig: str) -> str:
        found = self._references.get(contig)
        if found is None:
            folds = {f"fold/{f}": self._fold_locked(contig, f) for f in range(self.params.observation_fit_folds)}
            found = self._id("reference", contig, folds)
            self._references[contig] = found
        return found

    def _outlier_locked(self) -> str:
        if self._outlier is None:
            references_digest = json_digest({c: self._reference_locked(c) for c in self.contigs})
            self._outlier = self._id(
                "outlier",
                upstream={"setups": self._setups_digest_locked(), "references": references_digest},
            )
        return self._outlier

    def _calibration_locked(self) -> str:
        if self._calibration is None:
            self._calibration = self._id(
                "calibration",
                upstream={"divisors": self._divisors_digest_locked(), "outlier": self._outlier_locked()},
            )
        return self._calibration

    def barrier(self, name: str) -> str:
        if name not in BARRIERS:
            raise InputError(f"unsupported calibration barrier {name!r}")
        with self._lock:
            found = self._barriers.get(name)
            if found is not None:
                return found
            if name == "assemblies":
                found = self._id("barrier/assemblies")
            elif name == "setups":
                found = self._id("barrier/setups", upstream={"setups": self._setups_digest_locked()})
            else:
                found = self._id("barrier/divisors", upstream={"divisors": self._divisors_digest_locked()})
            self._barriers[name] = found
            return found

    def divisor_pooled(self) -> str:
        with self._lock:
            if self._divisor_pooled is None:
                self._divisor_pooled = self._id("divisor_pooled", upstream={"divisors": self._divisors_digest_locked()})
            return self._divisor_pooled

    def reader(
        self, product: str, contig: str | None, fold: int | None, divisor: float | None
    ) -> RecordReader[dict[str, Any]]:
        with self._lock:
            if product == "read_setup":
                assert contig is not None
                return Reader(self._setup_locked(contig), KEYS[product])
            if product == "reference_fold":
                assert contig is not None and fold is not None
                return Reader(self._fold_locked(contig, fold), reference_fold_key(fold))
            if product == "divisor_fit":
                assert contig is not None and fold is not None and divisor is not None
                slot = (contig, int(fold), float(divisor))
                key = fit_key(fold, divisor)
                found = self._divisor_fits.get(slot)
                if found is None:
                    found = self._id(key, contig, {"setups": self._setups_digest_locked()})
                    self._divisor_fits[slot] = found
                return Reader(found, key)
            if product == "divisor":
                assert contig is not None
                return Reader(self._divisor_locked(contig), KEYS[product])
            if product == "reference":
                assert contig is not None
                return Reader(self._reference_locked(contig), KEYS[product])
            if product == "outlier":
                return Reader(self._outlier_locked(), KEYS[product])
            return Reader(self._calibration_locked(), KEYS[product])


_EXPECTED: DerivationCache[_CalibrationBundle] = DerivationCache(maxsize=16)


def _validate_request(
    manifest: Mapping[str, Any],
    product: str,
    contig: str | None,
    fold: int | None,
    divisor: float | None,
    *,
    require_extra: bool = True,
) -> tuple[tuple[str, ...], str | None]:
    """Validate calibration request arguments upfront before evaluating any upstream DAG (A23-B8)."""
    if product not in KEYS:
        raise InputError(f"unsupported calibration product {product!r}")
    contigs = included_contigs(manifest)
    if product in _RUN_PRODUCTS:
        if contig is not None:
            raise InputError(f"calibration product {product!r} is run-scoped and takes no contig")
        return contigs, None
    contig = validated_contig(manifest, contig, "calibration")
    if contig not in included_contig_set(manifest):
        raise InputError(f"calibration product {product!r} requires an included contig, got {contig!r}")
    if require_extra:
        if product in ("reference_fold", "divisor_fit") and fold is None:
            raise InputError(f"calibration product {product!r} requires fold")
        if product == "divisor_fit" and divisor is None:
            raise InputError(f"calibration product {product!r} requires divisor")
    return contigs, contig


def _bundle(store: CheckpointStore, manifest: Mapping[str, Any], contigs: tuple[str, ...]) -> _CalibrationBundle:
    from ..relatedness.working_map import infers_rate
    from .records import bound_upstream

    code = code_dependency_identity(_CODE_ROOTS)

    def _compute() -> _CalibrationBundle:
        with stamp_scope():
            inputs: dict[str, str] = {}
            for c, bound in zip(contigs, scoped_map(lambda c: bound_upstream(store, manifest, c), contigs), strict=True):
                if bound is None:
                    raise InvariantError("painting calibration requires every final assembly and evidence product")
                inputs[c + "/assembly"], inputs[c + "/evidence"], inputs[c + "/map"] = bound[1], bound[3], bound[4]
        params = from_payload(PaintingParameters, manifest["parameters"]["painting"])
        policy, ties = manifest_policy_and_ties(manifest)
        return _CalibrationBundle(contigs, inputs, params, policy, ties, code)

    stamped = stamp_contigs(manifest, include_excluded=infers_rate(manifest))
    found = _EXPECTED.get_or_compute(
        store,
        manifest,
        ("all",),
        _compute,
        contigs=stamped,
        run_keys=_RUN_KEYS,
        contig_keys=_CONTIG_KEYS,
        extra=(code.digest,),
    )
    assert found is not None
    return found


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str = "calibration",
    contig: str | None = None,
    fold: int | None = None,
    divisor: float | None = None,
) -> RecordReader[dict[str, Any]]:
    # Validate (product, contig, fold, divisor) upfront before computing any upstream DAG (A23-B8).
    contigs, contig = _validate_request(manifest, product, contig, fold, divisor, require_extra=True)
    # Pooled over the analysed contigs (the reconstruction axis), like the pedigree.
    return _bundle(store, manifest, contigs).reader(product, contig, fold, divisor)


def barrier_identity(store: CheckpointStore, manifest: Mapping[str, Any], name: str) -> str:
    """Derivation identity of the run-scoped calibration barrier record ``name``."""
    if name not in BARRIERS:
        raise InputError(f"unsupported calibration barrier {name!r}")
    return _bundle(store, manifest, included_contigs(manifest)).barrier(name)


def divisor_pooled_identity(store: CheckpointStore, manifest: Mapping[str, Any]) -> str:
    """Derivation identity of the run-scoped pooled divisor strength record (read_classes == 1)."""
    return _bundle(store, manifest, included_contigs(manifest)).divisor_pooled()


def _derive(
    manifest: Mapping[str, Any],
    contigs: tuple[str, ...],
    inputs: Mapping[str, str],
    code: Any,
    product: str,
    contig: str | None,
    fold: int | None,
    divisor: float | None,
) -> RecordReader[dict[str, Any]]:
    """The calibration request ``product`` (expected), derived afresh."""
    params = from_payload(PaintingParameters, manifest["parameters"]["painting"])
    policy, ties = manifest_policy_and_ties(manifest)
    return _CalibrationBundle(contigs, inputs, params, policy, ties, code).reader(product, contig, fold, divisor)


def read_setup(store: CheckpointStore, manifest: Mapping[str, Any], contig: str) -> Any:
    """Read the fitted library laws from the contig's checked read-setup record."""
    request = expected(store, manifest, product="read_setup", contig=contig)
    record = read_items(store.contig(contig), request.key, request.identity, ("read_setup",))
    return None if record is None else record.payload.get("read_setup")


def reference_law(store: CheckpointStore, manifest: Mapping[str, Any], contig: str, evidence: Any) -> Any:
    """Load the held-out painting prediction used by painting's own emissions."""
    from ...science.shared.cohort import GenotypePredictions, PaintingCohort

    request = expected(store, manifest, product="reference", contig=contig)
    found = read_items(store.contig(contig), request.key, request.identity, ("sites", "own", "sums"))
    if found is None:
        raise InvariantError(f"{contig}: missing reference redraw law")
    return PaintingCohort(evidence, (GenotypePredictions(**found.payload),))


def is_sharded_reference(payload: Mapping[str, Any]) -> bool:
    """True when a ``painting/calibration/reference`` header stores cells across sample-slab shard records."""
    return bool(payload.get("sharded", False))


def reference_shard_plan(header: Mapping[str, Any], *, n_samples: int | None = None) -> tuple[tuple[int, int], ...]:
    """Validate and return ``((row_start, row_stop), ...)`` for a sharded calibration reference header."""
    raw_count = header.get("shard_count")
    raw_rows = header.get("shard_rows")
    if raw_count is None or raw_rows is None:
        raise InvariantError("sharded calibration reference header is missing shard_count or shard_rows")
    count = int(raw_count)
    rows = tuple((int(pair[0]), int(pair[1])) for pair in raw_rows)
    if count < 0 or len(rows) != count:
        raise InvariantError(f"sharded calibration reference shard_count {count} disagrees with shard_rows {len(rows)}")
    prev = 0
    for r0, r1 in rows:
        if r0 < prev or r1 <= r0:
            raise InvariantError(f"sharded calibration reference has invalid sample slab ({r0}, {r1})")
        if n_samples is not None and r1 > n_samples:
            raise InvariantError(f"sharded calibration reference slab ({r0}, {r1}) exceeds {n_samples} samples")
        prev = r1
    return rows


def iter_reference_shards(
    file: Any,
    key: str,
    identity: str,
    *,
    fields: tuple[str, ...] = ("coefficients", "markers"),
    header: Mapping[str, Any] | None = None,
    reader: Any = None,
    schema: int | tuple[int, ...] = 1,
) -> Iterator[tuple[int, int, np.ndarray, dict[str, Any]]]:
    """Stream ``(row_start, row_stop, local_offsets, payload)`` for a sharded or legacy monolithic reference record."""
    hdr = header
    if hdr is None:
        want = tuple(dict.fromkeys((*REFERENCE_META_FIELDS, "offsets", *fields)))
        saved = read_items(file, key, identity, want, reader=reader)
        if saved is None:
            raise InvariantError(f"calibration prerequisite missing: {key}")
        hdr = saved.payload
    if "schema" in hdr:
        require_schema(hdr, schema)
    offsets = np.asarray(hdr["offsets"], dtype=np.int64)
    n_samples = max(0, len(offsets) - 1)
    if not is_sharded_reference(hdr):
        missing = tuple(name for name in fields if name not in hdr)
        if missing:
            saved = read_items(file, key, identity, missing, reader=reader)
            if saved is None:
                raise InvariantError(f"calibration prerequisite missing: {key}")
            data = {name: hdr[name] for name in fields if name in hdr}
            data.update(saved.payload)
        else:
            data = {name: hdr[name] for name in fields}
        yield 0, n_samples, offsets, data
        return
    plan = reference_shard_plan(hdr, n_samples=n_samples)
    shard_fields = tuple(dict.fromkeys(("schema", "row_start", "row_stop", "offsets", *fields)))
    batch_ctx = file.batch() if (reader is None and plan and callable(getattr(file, "batch", None))) else nullcontext(reader)
    with batch_ctx as batch_reader:
        prev = 0
        for r0, r1 in plan:
            if int(offsets[r0]) != int(offsets[prev]):
                raise InvariantError(f"sharded calibration reference omits non-empty samples [{prev}, {r0})")
            shard_key = reference_shard_key(r0, r1, key=key)
            saved = read_items(file, shard_key, identity, shard_fields, reader=batch_reader)
            if saved is None:
                raise InvariantError(f"calibration reference shard missing: {shard_key}")
            payload = saved.payload
            require_schema(payload, schema)
            if int(payload["row_start"]) != r0 or int(payload["row_stop"]) != r1:
                raise InvariantError(
                    f"calibration reference shard {shard_key} slab "
                    f"({payload['row_start']}, {payload['row_stop']}) disagrees with header ({r0}, {r1})"
                )
            local_offsets = np.asarray(payload["offsets"], dtype=np.int64)
            if len(local_offsets) != (r1 - r0) + 1 or int(local_offsets[0]) != 0:
                raise InvariantError(f"calibration reference shard {shard_key} has invalid local offsets")
            if not np.array_equal(np.diff(local_offsets), np.diff(offsets[r0 : r1 + 1])):
                raise InvariantError(f"calibration reference shard {shard_key} counts disagree with header offsets")
            yield r0, r1, local_offsets, {name: payload[name] for name in fields if name in payload}
            prev = r1
        if n_samples and int(offsets[n_samples]) != int(offsets[prev]):
            raise InvariantError(f"sharded calibration reference omits non-empty samples [{prev}, {n_samples})")


def load_reference_cells(
    file: Any,
    key: str,
    identity: str,
    *,
    fields: tuple[str, ...] = ("coefficients", "offsets", "markers"),
    reader: Any = None,
    schema: int | tuple[int, ...] = 1,
) -> dict[str, Any] | None:
    """Load calibration reference cell fields with dual-read over legacy monolithic and sharded ``schema=1`` records."""
    cell_fields = tuple(name for name in fields if name != "offsets")
    want = tuple(dict.fromkeys((*REFERENCE_META_FIELDS, "offsets", *cell_fields)))
    saved = read_items(file, key, identity, want, reader=reader)
    if saved is None:
        return None
    hdr = saved.payload
    require_schema(hdr, schema)
    if not is_sharded_reference(hdr):
        return {name: hdr[name] for name in fields if name in hdr}
    offsets = np.asarray(hdr["offsets"], dtype=np.int64)
    total = int(offsets[-1]) if len(offsets) else 0
    if "total_cells" in hdr and int(hdr["total_cells"]) != total:
        raise InvariantError(
            f"sharded calibration reference total_cells {hdr['total_cells']} disagrees with offsets {total}"
        )
    out: dict[str, Any] = {}
    if "offsets" in fields:
        out["offsets"] = offsets
    if "coefficients" in cell_fields:
        out["coefficients"] = np.empty((total, 4), dtype=np.float64)
    if "markers" in cell_fields:
        out["markers"] = np.empty(total, dtype=np.int32)
    extra = tuple(name for name in cell_fields if name not in ("coefficients", "markers"))
    if extra:
        raise InputError(f"unsupported sharded calibration reference field(s): {extra}")
    if total and cell_fields:
        filled = 0
        for r0, r1, _, slab in iter_reference_shards(
            file, key, identity, fields=cell_fields, header=hdr, reader=reader, schema=schema,
        ):
            lo, hi = int(offsets[r0]), int(offsets[r1])
            if "coefficients" in cell_fields:
                out["coefficients"][lo:hi] = slab["coefficients"]
            if "markers" in cell_fields:
                out["markers"][lo:hi] = slab["markers"]
            filled += hi - lo
        if filled != total:
            raise InvariantError(f"sharded calibration reference shards cover {filled} of {total} cells")
    return out


def result_reader(
    store: CheckpointStore, manifest: Mapping[str, Any], *, product: str = "calibration", contig: str | None = None
) -> RecordReader[dict[str, Any]] | None:
    _, contig = _validate_request(manifest, product, contig, None, None, require_extra=True)
    file = store.run if contig is None else store.contig(contig)
    return result_reader_if_present(
        file,
        KEYS[product],
        lambda: expected(store, manifest, product=product, contig=contig),
        verify_identity=True,
    )
