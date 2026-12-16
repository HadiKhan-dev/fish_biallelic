"""Derivations and readers of the run-level painting calibration.

The calibration's boundary_profile contains nominal independent-cell likelihood limits.
Shared reads can lower coverage substantially, to at most 18.13% in the round-2 stress case.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...contracts.contigs import AnalysisContigs
from ...contracts.payload import from_payload
from ...core.concurrency import threaded_each
from ...core.errors import InputError, InvariantError
from ...science.painting.parameters import PaintingParameters
from ...store.identity import code_dependency_identity
from ...store.protocol import read_items
from ...store.store import CheckpointStore
from ..record_support import (
    DerivationCache,
    RecordReader,
    dict_reader,
    manifest_policy_and_ties,
    result_reader_if_present,
    stage_derivation,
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
_RUN_PRODUCTS = frozenset(("outlier", "calibration"))
_CONTIG_PRODUCTS = frozenset(("read_setup", "reference", "reference_fold", "divisor_fit", "divisor"))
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


def reference_fold_key(fold: int) -> str:
    return f"{KEYS['reference_fold']}/{int(fold)}"


def fit_round(fold: int, divisor: float | None = None) -> str:
    return str(fold) if divisor is None else f"{fold}-{float(divisor)}"


def fit_key(fold: int, divisor: float) -> str:
    return f"{KEYS['divisor_fit']}/{fit_round(fold, divisor)}"


_EXPECTED: DerivationCache[RecordReader[dict[str, Any]]] = DerivationCache()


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
    contigs = tuple(AnalysisContigs.from_manifest(manifest).included)
    if product in _RUN_PRODUCTS:
        if contig is not None:
            raise InputError(f"calibration product {product!r} is run-scoped and takes no contig")
        return contigs, None
    contig = validated_contig(manifest, contig, "calibration")
    if contig not in contigs:
        raise InputError(f"calibration product {product!r} requires an included contig, got {contig!r}")
    if require_extra:
        if product in ("reference_fold", "divisor_fit") and fold is None:
            raise InputError(f"calibration product {product!r} requires fold")
        if product == "divisor_fit" and divisor is None:
            raise InputError(f"calibration product {product!r} requires divisor")
    return contigs, contig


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
    from .records import bound_upstream

    code = code_dependency_identity(_CODE_ROOTS)
    scope = (product, contig, fold, None if divisor is None else float(divisor))

    def _compute() -> RecordReader[dict[str, Any]]:
        inputs: dict[str, str] = {}
        for c, bound in zip(contigs, threaded_each(lambda c: bound_upstream(store, manifest, c), contigs), strict=True):
            if bound is None:
                raise InvariantError("painting calibration requires every final assembly and evidence product")
            inputs[c + "/assembly"], inputs[c + "/evidence"], inputs[c + "/map"] = bound[1], bound[3], bound[4]
        return _derive(manifest, contigs, inputs, code, product, contig, fold, divisor)

    from ..relatedness.working_map import infers_rate

    stamp_contigs = tuple(manifest.get("contigs", contigs)) if infers_rate(manifest) else contigs
    found = _EXPECTED.get_or_compute(
        store,
        manifest,
        scope,
        _compute,
        contigs=stamp_contigs,
        extra=(code.digest,),
    )
    assert found is not None
    return found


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

    def identity(which: str, scope: str | None = None, upstream: Mapping[str, str] | None = None) -> str:
        return stage_derivation(
            _CODE_ROOTS,
            dict(product=which, contig=scope, contigs=contigs, parameters=params),
            dict(inputs, **(upstream or {})),
            policy=policy,
            reverse=ties.reverse,
            keep=ties.keep,
            code=code,
        ).identity

    setups = {c + "/read_setup": identity("read_setup", c) for c in contigs}
    divisors = {c: identity("divisor", c, setups) for c in contigs}

    def fold_identity(c: str, f: int) -> str:
        return identity(f"reference_fold/{f}", c, divisors)

    def reference_identity(c: str) -> str:
        folds = {f"fold/{f}": fold_identity(c, f) for f in range(params.observation_fit_folds)}
        return identity("reference", c, folds)

    if product == "read_setup":
        assert contig is not None
        result = setups[contig + "/read_setup"]
    elif product == "reference_fold":
        assert contig is not None and fold is not None
        return Reader(fold_identity(contig, fold), reference_fold_key(fold))
    elif product == "divisor_fit":
        assert contig is not None and fold is not None and divisor is not None
        key = fit_key(fold, divisor)
        return Reader(identity(key, contig, setups), key)
    elif product == "divisor":
        assert contig is not None
        result = divisors[contig]
    elif product == "reference":
        assert contig is not None
        result = reference_identity(contig)
    else:
        references = {c + "/reference": reference_identity(c) for c in contigs}
        outlier = identity("outlier", upstream={**setups, **references})
        if product == "outlier":
            return Reader(outlier, KEYS["outlier"])
        result = identity("calibration", upstream=dict(divisors, outlier=outlier))
    return Reader(result, KEYS[product])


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
