"""Store founder refits (schema SCHEMA) and reconstruct panels from painting views.

The envelope contains the versioned record codec product. Derived panels never enter storage;
reads check the caller's expected derivation, never a physical record identifier.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any

import numpy as np

from ...contracts.painting import Painting
from ...contracts.payload import from_payload, to_payload
from ...contracts.refit import FounderRefit, RefitMoveSource
from ...contracts.roles import require_schema
from ...core.errors import InputError, InvariantError
from ...core.ties import TieSettings
from ...science.refit.parameters import RefitParameters
from ...science.refit.run import RefitSummary
from ...store import identity as source_identity
from ...store.container import CheckpointFile
from ...store.protocol import NumericalPolicy, bound_payload_identity, publish, read_items, resume
from ...store.store import CheckpointStore
from ..record_support import (
    contigs_stamp,
    included_contig_set,
    included_contigs,
    manifest_digest,
    manifest_policy_and_ties,
    record_progress,
    scoped_map,
    stage_derivation,
    stamp_contigs,
    stamp_scope,
    store_binding,
    validated_contig,
)

__all__ = ["FOUNDER_REFIT", "SUMMARY", "IDENTITY", "HISTOGRAM", "PRIORS", "MISS_PROFILE", "MISS_FIT",
           "miss_fit_contig_key", "SCHEMA", "Adapter", "write", "load", "site_miss", "site_class_overrides",
           "missed_evidence"]
FOUNDER_REFIT = "founder_refit"
SUMMARY = "founder_refit/summary"
IDENTITY = "identity/founder_refit"
HISTOGRAM = "founder_refit/histogram"  # per contig: the start-state gain histogram by carrier class
PRIORS = "founder_refit/priors"  # run: the class priors pooled over every analysed contig (N0run, ADVICE2 16.2)
MISS_PROFILE = "founder_refit/miss_profile"  # per contig: the sites' profile log likelihoods of the allele-loss rate
MISS_FIT = "founder_refit/miss_fit"  # run: the site-class mixture and every contig's site allele-loss rates (4.34)
SCHEMA = 7  # 4.41: per-move provenance (move_source, NaN yield gains, yield_reversed_alleles)
_CODE_ROOTS = ("science.refit", "stages.refit.tasks", "stages.refit.records")
_DEFAULT_TIES = TieSettings()
_PRODUCT_KEYS = {
    "refit": FOUNDER_REFIT,
    "summary": SUMMARY,
    "tie_sources": FOUNDER_REFIT,
    "histogram": HISTOGRAM,
    "priors": PRIORS,
    "miss_profile": MISS_PROFILE,
    "miss_fit": MISS_FIT,
}
_RUN_PRODUCTS = ("priors", "miss_fit")
_MISS_FIT_SHARD_FIELDS = ("schema", "sites", "rates", "positions", "weight", "class_sites", "class_weights")
_RUN_KEYS = ("observation", "relatedness/families", "painting/calibration")
_CONTIG_KEYS = ("input/payload", "evidence", "assembly/final", "painting")


def miss_fit_contig_key(contig: str) -> str:
    """Record key of one non-empty contig's split ``miss_fit`` shard in ``store.run`` (ACT-61)."""
    return f"{MISS_FIT}/{contig}"


def _empty_contig_miss(payload: Mapping[str, Any]) -> dict[str, np.ndarray]:
    width = 1 + 2 * len(payload.get("conversion_grid", ())) + len(payload.get("misfit_grid", ()))
    return dict(
        sites=np.empty(0, dtype=np.int64),
        rates=np.empty(0, dtype=np.float64),
        positions=np.empty(0, dtype=np.int64),
        weight=np.empty(0, dtype=np.float64),
        class_sites=np.empty(0, dtype=np.int64),
        class_weights=np.empty((0, width), dtype=np.float64),
    )


def derivation(
    parameters: RefitParameters,
    *,
    contig: str,
    sample_ids: tuple[str, ...],
    painting_identity: str,
    evidence_identity: str,
    payload_identity: str,
    ties: TieSettings = TieSettings(),
    numerical_policy: NumericalPolicy | None = None,
    priors_identity: str = "",
    miss_identity: str = "",
    contamination_identity: str = "",
    product: str = "refit",
    code: Any = None,
) -> str:
    """A contig's refit (bound to the run's priors, site allele-loss rates, and contamination decision), with
    ``product`` = histogram its gain histogram (bound to the rates), or with ``product`` = miss_profile its sites'
    allele-loss profile."""
    upstream = dict(painting=painting_identity, evidence=evidence_identity, payload=payload_identity)
    if product == "refit":
        upstream["priors"] = priors_identity
        if contamination_identity:
            upstream["contamination"] = contamination_identity
    if product in ("refit", "histogram"):
        upstream["miss"] = miss_identity
    return stage_derivation(
        _CODE_ROOTS,
        dict(parameters=parameters, contig=contig, sample_ids=sample_ids, product=product),
        upstream,
        policy=numerical_policy,
        reverse=ties.reverse,
        keep=ties.keep,
        schema=SCHEMA,
        code=code,
    ).identity


def priors_derivation(
    parameters: RefitParameters,
    histograms: Mapping[str, str],
    *,
    ties: TieSettings = _DEFAULT_TIES,
    numerical_policy: NumericalPolicy | None = None,
    code: Any = None,
) -> str:
    """The run's class priors over the analysed contigs' histogram identities."""
    return stage_derivation(
        _CODE_ROOTS,
        dict(parameters=parameters, product="priors"),
        histograms,
        policy=numerical_policy,
        reverse=ties.reverse,
        keep=ties.keep,
        schema=SCHEMA,
        code=code,
    ).identity


def miss_derivation(
    parameters: RefitParameters,
    profiles: Mapping[str, str],
    *,
    ties: TieSettings = _DEFAULT_TIES,
    numerical_policy: NumericalPolicy | None = None,
    code: Any = None,
) -> str:
    """The run's site allele-loss fit over the analysed contigs' profile identities."""
    return stage_derivation(
        _CODE_ROOTS,
        dict(parameters=parameters, product="miss_fit"),
        profiles,
        policy=numerical_policy,
        reverse=ties.reverse,
        keep=ties.keep,
        schema=SCHEMA,
        code=code,
    ).identity


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Report durable publication from the container index without decoding arrays.

    This is work status only; the result reader checks schema and compatibility
    with the independently bound request before exposing scientific products.
    """
    return record_progress(file, FOUNDER_REFIT)


class Adapter:
    schema = SCHEMA

    def encode(self, product: FounderRefit) -> dict[str, Any]:
        return {"schema": SCHEMA, "refit": to_payload(product)}

    def decode(self, payload: Mapping[str, Any], *, painting: Painting | None = None) -> FounderRefit:
        require_schema(payload, SCHEMA)
        if set(payload) != {"schema", "refit"}:
            raise InvariantError("unexpected founder-refit envelope fields")
        refit_payload = payload["refit"]
        if isinstance(refit_payload, Mapping) and isinstance(refit_payload.get("components"), (list, tuple)):
            components_payload = []
            normalized = False
            for item in refit_payload["components"]:
                if isinstance(item, Mapping) and (
                    "yield_sites" not in item
                    or "yield_rho" not in item
                    or "move_source" not in item
                    or "yield_reversed_alleles" not in item
                ):
                    item = {
                        **item,
                        "yield_sites": item.get("yield_sites"),
                        "yield_rho": item.get("yield_rho"),
                        "move_source": item.get("move_source"),
                        "yield_reversed_alleles": item.get("yield_reversed_alleles", 0),
                    }
                    normalized = True
                components_payload.append(item)
            if normalized:
                refit_payload = {**refit_payload, "components": components_payload}
        result = from_payload(FounderRefit, refit_payload)
        max_move_source = max(int(member) for member in RefitMoveSource)
        for value in result.components:
            if (value.yield_sites is None) != (value.yield_rho is None):
                raise InvariantError("refit yield_sites and yield_rho must be both present or both None")
            if value.yield_sites is not None and value.yield_rho is not None:
                if value.yield_sites.ndim != 1 or value.yield_rho.shape != (
                    value.released.shape[0],
                    len(value.yield_sites),
                ):
                    raise InvariantError("refit yield_sites and yield_rho axes do not match component panel")
            if value.move_source is not None:
                if (
                    value.move_source.ndim != 1
                    or value.move_source.dtype != np.uint8
                    or value.move_source.shape != value.changed_rows.shape
                ):
                    raise InvariantError("refit move_source must be a uint8 1D array matching changed_rows")
                if len(value.move_source) and int(value.move_source.max()) > max_move_source:
                    raise InvariantError(f"refit move_source contains invalid code > {max_move_source}")
            if int(value.yield_reversed_alleles) < 0:
                raise InvariantError("refit yield_reversed_alleles must be non-negative")
        if painting is None:
            return result
        if result.contig != painting.contig or result.sample_ids != painting.sample_ids:
            raise InvariantError("refit and painting contig/sample axes differ")
        if len(result.components) != len(painting.components):
            raise InvariantError("refit and painting component counts differ")
        components = []
        for value, painted in zip(result.components, painting.components, strict=True):
            if painted.panel is None:
                raise InvariantError("refit reconstruction requires painted panels")
            if value.released.shape != painted.panel.released.shape:
                raise InvariantError("refit and painted panel axes differ")
            components.append(
                replace(value, panel=replace(painted.panel, released=value.released, inference=value.inference))
            )
        return replace(result, components=tuple(components))


def write(file: CheckpointFile, identity: str, product: FounderRefit, summary: RefitSummary) -> None:
    publish(file, SUMMARY, identity, {"schema": SCHEMA, **to_payload(summary)})
    publish(file, IDENTITY, identity, {"schema": SCHEMA, "identity": identity})
    publish(file, FOUNDER_REFIT, identity, Adapter().encode(product))


def load(file: CheckpointFile, identity: str, *, painting: Painting | None = None) -> FounderRefit | None:
    record = resume(file, FOUNDER_REFIT, identity)
    return None if record is None else Adapter().decode(record.payload, painting=painting)


@dataclass(frozen=True)
class Reader:
    """Manifest-derived request, with independently checked painted panels."""

    identity: str
    product: str
    painting: Painting | None = None
    key: str = FOUNDER_REFIT
    schema: int = SCHEMA
    _run_file: CheckpointFile | None = field(default=None, repr=False, compare=False)

    def decode(self, payload: Mapping[str, Any]) -> FounderRefit | RefitSummary | dict[str, Any] | tuple[()]:
        if self.product == "tie_sources":
            # founder refit has no shared tie census (its carrier-specific relation is a local rule).
            require_schema(payload, SCHEMA)
            return ()
        if self.product == "miss_fit":
            require_schema(payload, SCHEMA)
            out = dict(payload)
            if out.pop("contigs_split", False):
                contig_order = tuple(out.pop("contig_order", ()))
                nonempty = tuple(out.pop("nonempty_contigs", ()))
                run_file = self._run_file
                if run_file is None:
                    raise InvariantError("split miss_fit reader requires its bound run container")
                rebuilt: dict[str, dict[str, Any]] = {}
                batch_ctx = getattr(run_file, "batch", None)
                if nonempty and callable(batch_ctx):
                    with batch_ctx() as batch_reader:
                        for c in nonempty:
                            saved = read_items(
                                run_file,
                                miss_fit_contig_key(c),
                                self.identity,
                                _MISS_FIT_SHARD_FIELDS,
                                reader=batch_reader,
                            )
                            if saved is None:
                                raise InvariantError(f"{c}: missing split miss_fit contig shard")
                            require_schema(saved.payload, SCHEMA)
                            rebuilt[c] = {k: v for k, v in saved.payload.items() if k != "schema"}
                else:
                    for c in nonempty:
                        saved = resume(run_file, miss_fit_contig_key(c), self.identity)
                        if saved is None:
                            raise InvariantError(f"{c}: missing split miss_fit contig shard")
                        require_schema(saved.payload, SCHEMA)
                        rebuilt[c] = {k: v for k, v in saved.payload.items() if k != "schema"}
                if len(rebuilt) < len(contig_order):
                    template = _empty_contig_miss(out)
                    out["contigs"] = {
                        c: rebuilt[c] if c in rebuilt else {k: v.copy() for k, v in template.items()}
                        for c in contig_order
                    }
                else:
                    out["contigs"] = {c: rebuilt[c] for c in contig_order}
            return out
        if self.product in ("miss_profile", "histogram", "priors"):
            require_schema(payload, SCHEMA)
            return dict(payload)
        if self.product == "summary":
            require_schema(payload, SCHEMA)
            return from_payload(RefitSummary, {key: value for key, value in payload.items() if key != "schema"})
        return Adapter().decode(payload, painting=self.painting)


def _settings(manifest: Mapping[str, Any]) -> tuple[RefitParameters, TieSettings, NumericalPolicy]:
    parameters = from_payload(RefitParameters, manifest["parameters"]["founder_refit"])
    policy, ties = manifest_policy_and_ties(manifest)
    return parameters, ties, policy


@dataclass
class _Bindings:
    """Checked dependencies for one store root/run, manifest digest and fixed code snapshot."""

    manifest_hash: str
    pins: int
    priors: tuple[bytes, str] | None = None
    priors_lock: Lock = field(default_factory=Lock)
    miss: tuple[bytes, str] | None = None
    miss_lock: Lock = field(default_factory=Lock)
    upstream: dict[str, tuple[bytes, tuple[str, str, str]]] = field(default_factory=dict)
    contig_locks: dict[str, Lock] = field(default_factory=dict)


_BINDINGS_MAX = 64
_BINDINGS: OrderedDict[tuple[Any, ...], _Bindings] = OrderedDict()
_BINDINGS_LOCK = Lock()
_MISS_FIT_CACHE_MAX = 2
_MISS_FIT_CACHE: OrderedDict[tuple[str, int, int, str, str], tuple[dict[str, Any], frozenset[str] | None]] = OrderedDict()
_MISS_FIT_CONTIG_CACHE_MAX = 4
_MISS_FIT_CONTIG_CACHE: OrderedDict[tuple[str, int, int, str, str], dict[str, Any]] = OrderedDict()
_MISS_FIT_LOCK = Lock()


def _bindings(store: CheckpointStore, manifest: Mapping[str, Any]) -> _Bindings | None:
    # A standalone reader follows editable source changes. Engine workers fix the source snapshot and
    # validate immutable upstream publications once per (store binding, manifest digest, pin generation)
    # so fresh CheckpointStore instances still reuse cached bindings (L-37).
    if not source_identity._SOURCES_FIXED:
        return None
    pins = source_identity.pin_generation()
    m_hash = manifest_digest(manifest)
    key = (store_binding(store, run_keys=_RUN_KEYS), m_hash, pins)
    with _BINDINGS_LOCK:
        bound = _BINDINGS.get(key)
        if bound is None:
            bound = _Bindings(m_hash, pins)
            _BINDINGS[key] = bound
            if len(_BINDINGS) > _BINDINGS_MAX:
                _BINDINGS.popitem(last=False)
        else:
            _BINDINGS.move_to_end(key)
        return bound


def _stamp_contigs(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    from ..relatedness.working_map import infers_rate

    return stamp_contigs(manifest, include_excluded=infers_rate(manifest))


def _included_stamps(store, manifest, *, extra_contig: str | None = None) -> bytes:
    """32-byte digest of upstream contig key stamps (includes excluded contigs under adopt, T2-08)."""
    contigs = _stamp_contigs(manifest)
    if extra_contig is not None and extra_contig not in included_contig_set(manifest) and extra_contig not in contigs:
        contigs = (*contigs, extra_contig)
    return contigs_stamp(store, contigs, contig_keys=_CONTIG_KEYS)


def _derive_miss_from(
    store,
    manifest,
    contigs: tuple[str, ...],
    upstreams: Sequence[tuple[str, str, str]] | None = None,
    *,
    code: Any = None,
) -> str:
    parameters, ties, policy = _settings(manifest)
    sample_ids = tuple(manifest["sample_ids"])
    if code is None:
        code = source_identity.code_dependency_identity(_CODE_ROOTS)
    if upstreams is None:
        upstreams = scoped_map(lambda c: _upstream(store, manifest, c), contigs)
    profiles = {
        c: derivation(
            parameters,
            contig=c,
            sample_ids=sample_ids,
            painting_identity=up[0],
            evidence_identity=up[1],
            payload_identity=up[2],
            ties=ties,
            numerical_policy=policy,
            product="miss_profile",
            code=code,
        )
        for c, up in zip(contigs, upstreams, strict=True)
    }
    return miss_derivation(parameters, profiles, ties=ties, numerical_policy=policy, code=code)


def _derive_priors_and_miss(store, manifest, *, reuse_miss_cache: bool = False) -> tuple[str, str]:
    with stamp_scope():
        parameters, ties, policy = _settings(manifest)
        sample_ids = tuple(manifest["sample_ids"])
        code = source_identity.code_dependency_identity(_CODE_ROOTS)
        contigs = included_contigs(manifest)
        upstreams = scoped_map(lambda c: _upstream(store, manifest, c), contigs)
        # Hoist miss_id once outside the histogram loop instead of calling _miss_identity C times (ACT-41).
        if reuse_miss_cache:
            miss_id = _miss_identity(store, manifest)
        else:
            miss_id = _derive_miss_from(store, manifest, contigs, upstreams, code=code)
        histograms = {
            c: derivation(
                parameters,
                contig=c,
                sample_ids=sample_ids,
                painting_identity=up[0],
                evidence_identity=up[1],
                payload_identity=up[2],
                ties=ties,
                numerical_policy=policy,
                miss_identity=miss_id,
                product="histogram",
                code=code,
            )
            for c, up in zip(contigs, upstreams, strict=True)
        }
        priors_id = priors_derivation(parameters, histograms, ties=ties, numerical_policy=policy, code=code)
        return priors_id, miss_id


def _derive_priors(store, manifest) -> str:
    priors_id, _ = _derive_priors_and_miss(store, manifest, reuse_miss_cache=True)
    return priors_id


def _derive_miss(store, manifest) -> str:
    with stamp_scope():
        return _derive_miss_from(store, manifest, included_contigs(manifest))


def _miss_identity(store, manifest) -> str:
    """Bind the run's site allele-loss fit once across the contigs that request a histogram or a refit."""
    bound = _bindings(store, manifest)
    if bound is None:
        return _derive_miss(store, manifest)
    with bound.miss_lock:
        # Sample stamps inside the lock so an older derivation is never stored under a newer stamp (T2-08).
        stamps = _included_stamps(store, manifest)
        if bound.miss is None or bound.miss[0] != stamps:
            with stamp_scope():
                bound.miss = (stamps, _derive_miss(store, manifest))
        return bound.miss[1]


def _miss_fit_cache_key(
    run_file: Any, record_key: str, derivation_id: str
) -> tuple[str, int, int, str, str] | None:
    """(realpath, st_dev, st_ino, RecordInfo.identity, derivation_id), or None when uncacheable (T2-10)."""
    try:
        raw_path = run_file.path
        if raw_path is None:
            return None
        fs_path = os.fspath(raw_path)
        st = os.stat(fs_path)
        info = run_file.info(record_key) if hasattr(run_file, "info") else None
        if info is None:
            return None
        rec_id = getattr(info, "identity", None)
        if not isinstance(rec_id, str) or not rec_id:
            return None
        return (os.fsdecode(os.path.realpath(fs_path)), st.st_dev, st.st_ino, rec_id, derivation_id)
    except (OSError, AttributeError, TypeError):
        return None


def site_miss(store, manifest, contig: str):
    """The contig's site allele-loss rates and gated conversion/misfit classes (contracts.refit.SiteMiss) from the
    run's published fit, or None when the contig has neither a nonzero allele-loss rate nor a gated class site.
    Raises when the fit is not published."""
    from ...contracts.refit import SiteMiss

    run_file = store.run
    request = expected(store, manifest, product="miss_fit")
    payload: dict[str, Any] | None = None
    nonempty_set: frozenset[str] | None = None
    cache_key = _miss_fit_cache_key(run_file, request.key, request.identity)
    if cache_key is not None:
        with _MISS_FIT_LOCK:
            cached = _MISS_FIT_CACHE.get(cache_key)
            if cached is not None:
                _MISS_FIT_CACHE.move_to_end(cache_key)
                payload, nonempty_set = cached
    if payload is None:
        saved = resume(run_file, request.key, request.identity)
        if saved is None:
            raise InvariantError("the founder refit and every later stage require the run's site allele-loss fit")
        require_schema(saved.payload, SCHEMA)
        payload = saved.payload
        nonempty_set = frozenset(payload.get("nonempty_contigs", ())) if payload.get("contigs_split") else None
        if cache_key is not None and _miss_fit_cache_key(run_file, request.key, request.identity) == cache_key:
            with _MISS_FIT_LOCK:
                _MISS_FIT_CACHE[cache_key] = (payload, nonempty_set)
                _MISS_FIT_CACHE.move_to_end(cache_key)
                if len(_MISS_FIT_CACHE) > _MISS_FIT_CACHE_MAX:
                    _MISS_FIT_CACHE.popitem(last=False)
    if payload.get("contigs_split"):
        if nonempty_set is None or contig not in nonempty_set:
            return None
        shard_key = miss_fit_contig_key(contig)
        rates: dict[str, Any] | None = None
        shard_cache_key = _miss_fit_cache_key(run_file, shard_key, request.identity)
        if shard_cache_key is not None:
            with _MISS_FIT_LOCK:
                rates = _MISS_FIT_CONTIG_CACHE.get(shard_cache_key)
                if rates is not None:
                    _MISS_FIT_CONTIG_CACHE.move_to_end(shard_cache_key)
        if rates is None:
            shard = resume(run_file, shard_key, request.identity)
            if shard is None:
                raise InvariantError(f"{contig}: missing split miss_fit contig shard")
            require_schema(shard.payload, SCHEMA)
            rates = shard.payload
            if (
                shard_cache_key is not None
                and _miss_fit_cache_key(run_file, shard_key, request.identity) == shard_cache_key
            ):
                with _MISS_FIT_LOCK:
                    _MISS_FIT_CONTIG_CACHE[shard_cache_key] = rates
                    _MISS_FIT_CONTIG_CACHE.move_to_end(shard_cache_key)
                    if len(_MISS_FIT_CONTIG_CACHE) > _MISS_FIT_CONTIG_CACHE_MAX:
                        _MISS_FIT_CONTIG_CACHE.popitem(last=False)
    else:
        rates = payload["contigs"].get(contig)
    if rates is None:
        return None
    loss_sites = np.asarray(rates["sites"], dtype=np.int64)
    loss_rates = np.asarray(rates["rates"], dtype=np.float64)
    raw_class_sites = rates.get("class_sites")
    has_classes = raw_class_sites is not None and len(raw_class_sites) > 0
    if not len(loss_sites) and not has_classes:
        return None
    if has_classes:
        return SiteMiss(
            loss_sites,
            loss_rates,
            float(payload["homozygote_factor"]),
            class_sites=np.asarray(raw_class_sites, dtype=np.int64),
            class_weights=np.asarray(rates["class_weights"], dtype=np.float64),
            conversion_grid=np.asarray(payload["conversion_grid"], dtype=np.float64),
            misfit_grid=np.asarray(payload["misfit_grid"], dtype=np.float64),
        )
    return SiteMiss(loss_sites, loss_rates, float(payload["homozygote_factor"]))


def deployed_read_model(store, manifest, contig: str, n_samples: int):
    """The contig's deployed library read model (the one its genotype likelihoods were made with) (A24-20)."""
    from ...science.evidence.read_model.fit import fixed_model
    from ..evidence import records as evidence_records

    file = store.contig(contig)
    summary_req = evidence_records.expected(store, manifest, product="summary", contig=contig)
    saved = read_items(file, summary_req.key, summary_req.identity, summary_req.items)
    if saved is None:
        raise InvariantError(f"{contig}: founder refit requires the evidence summary")
    decisions = summary_req.decode(saved.payload).read_model
    if decisions.applied:
        return decisions.candidates[decisions.selected]
    return fixed_model(manifest["parameters"]["evidence"]["read_model"]["fixed_error"], n_samples)


_OVERRIDE_CHUNK_BYTES = 128 << 20


def site_class_overrides(
    store,
    manifest,
    contig: str,
    evidence,
    site,
    *,
    corrected_rows: tuple[int, ...] = (),
    contamination_weights: np.ndarray | None = None,
    painting=None,
    read_model=None,
    chunk_bytes: int = _OVERRIDE_CHUNK_BYTES,
    donor_ratios: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Materialize sparse ``(override_sites int64[M], override_gl float64[N, M, 3])`` for the contig's gated
    conversion/misfit sites (science.refit.miss.site_class_likelihoods), or None when the contig has no gated class
    sites (zero cost and zero extra disk reads on clean contigs).

    When ``contamination_weights`` float64[N] in [0, 1] is given (D08-02), rows with weight >= 1.0 receive NaN
    (keeping their contamination-corrected source GLs) and partial rows (0 < w < 1) smoothly log-blend their
    site-class override GL with their source GL by (1 - w, w)."""
    if site is None or not site.has_classes:
        return None
    from contextlib import nullcontext

    from ...contracts.likelihoods import gather_likelihoods
    from ...science.refit import miss as refit_miss
    from ...science.shared.cohort import gather_laws, painting_cohort
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records

    class_sites = np.asarray(site.class_sites, dtype=np.int64)
    n_sites = len(class_sites)
    file = store.contig(contig)
    ev_req = None

    def evidence_identity() -> str:
        nonlocal ev_req
        if ev_req is None:
            ev_req = evidence_records.expected(store, manifest, product="evidence", contig=contig)
        return ev_req.identity

    positions = getattr(evidence, "positions", None)
    if positions is None:
        positions = evidence_records.load_arrays(file, ("positions",), expected_identity=evidence_identity())["positions"]
    positions = np.asarray(positions, dtype=np.int64)

    if painting is None:
        painted = painting_records.result_reader(
            store, manifest, product="painting", contig=contig, panels=False, emissions=False
        )
        if painted is None:
            raise InvariantError(f"{contig}: site-class overrides require the published fine painting")
        saved = read_items(file, painted.key, painted.identity, painted.items)
        if saved is None:
            raise InvariantError(f"{contig}: fine painting publication is incomplete")
        painting = painted.decode(saved.payload)

    cohort = painting_cohort(painting, positions, evidence.loo_frequencies)
    counts_source = getattr(evidence, "counts", None)
    counts_ctx = (
        nullcontext(counts_source)
        if counts_source is not None
        else evidence_records.open_arrays(file, ("counts",), expected_identity=evidence_identity())
    )
    with counts_ctx as handle:
        src = handle if counts_source is not None else handle["counts"]
        src_shape = getattr(src, "shape", None)
        n_samples = int(src_shape[0]) if src_shape is not None else len(evidence.sample_ids)
        cw_arr = None
        partial_rows = np.zeros(0, dtype=np.int64)
        if contamination_weights is not None:
            cw_arr = np.clip(np.asarray(contamination_weights, dtype=np.float64), 0.0, 1.0)
            excl_mask = cw_arr >= 1.0
            partial_rows = np.flatnonzero((cw_arr > 0.0) & (cw_arr < 1.0))
            effective_excluded = excl_mask
        else:
            effective_excluded = corrected_rows
        if read_model is None:
            read_model = deployed_read_model(store, manifest, contig, n_samples)
        error, heterozygote = read_model.error_and_heterozygote()
        inverse = read_model.heterozygote_inverse_concentration
        # Counts, cohort and chunk GL use 48 bytes per cell. For a
        # foreign-read chain allow a further 40 for the joint scratch
        # output before splitting the GL and two replacement ratios.
        cell_bytes = 48 if donor_ratios is None else 88
        # When float(inverse) != 0, one Beta-Binomial prefix table ``tables`` of shape
        # (1 + 2 * len(conversion_grid), n_samples, 3, depth + 1) float64 is also held outside chunk_bytes
        # (depth <= MISS_COUNT_TABLE_DEPTH = 512; ~322.9 MiB at Gc=5, N=2500, depth=512) and reused/grown
        # across chunks instead of being rebuilt per chunk.
        step = max(1, min(n_sites, max(1, int(chunk_bytes)) // max(1, n_samples * cell_bytes))) if n_sites else 0
        is_ndarray = isinstance(src, np.ndarray)

        def _gather_counts(cols: np.ndarray) -> np.ndarray:
            if is_ndarray:
                return np.ascontiguousarray(src[:, cols], dtype=np.int32)
            return np.ascontiguousarray(src.gather(slice(None), cols), dtype=np.int32)

        def _blend_partial(ov_chunk: np.ndarray, cols: np.ndarray) -> None:
            if not len(partial_rows) or cw_arr is None or getattr(evidence, "likelihoods", None) is None:
                return
            for r_p in partial_rows.tolist():
                w_c = float(cw_arr[r_p])
                raw_r = np.asarray(
                    gather_likelihoods(evidence.likelihoods, cols, slice(r_p, r_p + 1))[0], dtype=np.float64
                )
                ov_r = ov_chunk[r_p]
                log_m = (1.0 - w_c) * np.log(np.maximum(ov_r, 1e-300)) + w_c * np.log(np.maximum(raw_r, 1e-300))
                log_m -= log_m.max(axis=-1, keepdims=True)
                p_m = np.exp(log_m)
                p_m /= np.maximum(p_m.sum(axis=-1, keepdims=True), 1e-300)
                ov_chunk[r_p] = p_m

        if step >= n_sites:
            sub_counts = _gather_counts(class_sites)
            sub_laws = np.ascontiguousarray(gather_laws(cohort, class_sites), dtype=np.float64)
            override_gl = refit_miss.site_class_likelihoods(
                sub_counts,
                sub_laws,
                site.class_weights,
                error,
                heterozygote,
                inverse,
                site.conversion_grid,
                site.misfit_grid,
                excluded_rows=effective_excluded,
                donor_ratios=donor_ratios,
            )
            _blend_partial(override_gl, class_sites)
            del sub_counts, sub_laws
            return class_sites, override_gl

        override_gl = np.empty((n_samples, n_sites, 3), dtype=np.float64)
        inv = float(inverse)
        tables: np.ndarray | None = None
        for c0 in range(0, n_sites, step):
            c1 = min(n_sites, c0 + step)
            cols = class_sites[c0:c1]
            sub_counts = _gather_counts(cols)
            sub_laws = np.ascontiguousarray(gather_laws(cohort, cols), dtype=np.float64)
            if inv != 0.0 and n_samples > 0 and (tables is None or tables.shape[3] <= refit_miss.MISS_COUNT_TABLE_DEPTH):
                depth = refit_miss._max_count_depth(sub_counts, refit_miss.MISS_COUNT_TABLE_DEPTH)
                if tables is None or tables.shape[3] <= depth:
                    target = (
                        depth
                        if tables is None
                        else int(min(refit_miss.MISS_COUNT_TABLE_DEPTH, max(depth, 2 * (tables.shape[3] - 1))))
                    )
                    tables = None
                    tables = refit_miss.site_class_het_tables(heterozygote, site.conversion_grid, inv, target)
            chunk_ov = refit_miss.site_class_likelihoods(
                sub_counts,
                sub_laws,
                site.class_weights[c0:c1],
                error,
                heterozygote,
                inverse,
                site.conversion_grid,
                site.misfit_grid,
                excluded_rows=effective_excluded,
                tables=tables,
                donor_ratios=None if donor_ratios is None else donor_ratios[:, c0:c1],
            )
            _blend_partial(chunk_ov, cols)
            override_gl[:, c0:c1, :] = chunk_ov
            del sub_counts, sub_laws
        del tables
    return class_sites, override_gl


def _weighted_missed_view(
    likelihoods,
    rates: np.ndarray | None,
    homozygote_factor: float,
    *,
    override_sites: np.ndarray | None = None,
    override_gl: np.ndarray | None = None,
    override_weights: np.ndarray | None = None,
    donor_ratios: np.ndarray | None = None,
):
    """Wrap ``likelihoods`` in a ``MissedLikelihoods`` view carrying continuous ``override_weights`` in [0, 1]
    preserved across ``resident_columns`` (D08-19), or return ``likelihoods`` untouched when clean."""
    from ...science.shared.observation import MissedLikelihoods, _column_indices, _take_override_gl, missed_view

    if override_sites is None or override_weights is None or not len(override_sites):
        return missed_view(
            likelihoods,
            rates,
            homozygote_factor,
            override_sites=override_sites,
            override_gl=override_gl,
        )

    class _WeightedMissedLikelihoods(MissedLikelihoods):
        def __init__(self, source, rates_, hom_factor_, *, override_sites_, override_gl_, override_weights_, donor_ratios_):
            super().__init__(
                source, rates_, hom_factor_, override_sites=override_sites_, override_gl=override_gl_
            )
            self.override_weights = (
                None
                if override_weights_ is None or self.override_sites is None
                else np.ascontiguousarray(override_weights_, dtype=np.float64)
            )

            self.donor_ratios = donor_ratios_

        @property
        def nbytes(self) -> int:
            return super().nbytes + sum(
                v.nbytes for v in (self.override_weights, self.donor_ratios) if v is not None
            )

        @property
        def resident_bytes(self):
            estimate = super().resident_bytes

            def size(n_columns, samples=slice(None)):
                n = len(range(*samples.indices(self.shape[0])))
                m = 0 if self.override_sites is None else min(n_columns, len(self.override_sites))
                return estimate(n_columns, samples) + m * (8 + (16 * n if self.donor_ratios is not None else 0))

            return size

        @property
        def contamination_weights(self) -> np.ndarray | None:
            return getattr(self.source, "contamination_weights", None)

        @property
        def resident_columns(self):
            copy = self.source.resident_columns

            def resident(columns, samples=slice(None)):
                cols = _column_indices(columns, self.shape[1])
                sub_sites = None
                sub_gl = None
                sub_w = None
                sub_donor = None
                if self.override_sites is not None and len(cols):
                    pos = np.searchsorted(self.override_sites, cols)
                    matched = pos < len(self.override_sites)
                    matched[matched] = self.override_sites[pos[matched]] == cols[matched]
                    if np.any(matched):
                        sub_sites = np.flatnonzero(matched).astype(np.int64)
                        sub_gl = np.ascontiguousarray(
                            _take_override_gl(self.override_gl, samples, pos[sub_sites]), dtype=np.float64
                        )
                        if self.override_weights is not None:
                            sub_w = np.ascontiguousarray(self.override_weights[pos[sub_sites]], dtype=np.float64)
                        if self.donor_ratios is not None:
                            sub_donor = np.ascontiguousarray(
                                _take_override_gl(self.donor_ratios, samples, pos[sub_sites]), dtype=np.float64
                            )
                return _WeightedMissedLikelihoods(
                    copy(cols, samples),
                    self.rates[cols],
                    self.homozygote_factor,
                    override_sites_=sub_sites,
                    override_gl_=sub_gl,
                    override_weights_=sub_w,
                    donor_ratios_=sub_donor,
                )

            return resident

    return _WeightedMissedLikelihoods(
        likelihoods,
        rates,
        homozygote_factor,
        override_sites_=override_sites,
        override_gl_=override_gl,
        override_weights_=override_weights,
        donor_ratios_=donor_ratios,
    )


def missed_evidence(
    store,
    manifest,
    contig: str,
    evidence,
    *,
    corrected_rows: tuple[int, ...] = (),
    contamination_weights: np.ndarray | None = None,
    painting=None,
    read_model=None,
):
    """``evidence`` (a ContigEvidence or the painting's window evidence) with its genotype likelihoods seen through the
    observation law's allele-loss channel and continuous conversion/misfit class overrides
    (science.shared.observation.MissedLikelihoods): the input of every stage from the founder refit on. Unchanged
    (the same object) when the contig has neither a nonzero allele-loss rate nor a gated class site."""
    site = site_miss(store, manifest, contig)
    if site is None:
        return evidence
    rates = site.dense(evidence.likelihoods.shape[1])
    if contamination_weights is None and hasattr(evidence.likelihoods, "contamination_weights"):
        contamination_weights = getattr(evidence.likelihoods, "contamination_weights", None)
    # Only the foreign-read chain needs a second pair of likelihood
    # ratios. Keep them on the same sparse site axis as the class GLs.
    settings = getattr(painting, "parameters", None)
    donor_ratios = None
    if site.has_classes and getattr(settings, "foreign_read_share", 0.0) and settings.read_classes > 1:
        donor_ratios = np.empty((len(evidence.sample_ids), len(site.class_sites), 2), np.float64)
    overrides = site_class_overrides(
        store, manifest, contig, evidence, site,
        corrected_rows=corrected_rows, contamination_weights=contamination_weights,
        painting=painting, read_model=read_model, donor_ratios=donor_ratios,
    )
    override_sites, override_gl = (None, None) if overrides is None else overrides
    override_weights = (
        np.clip(1.0 - np.asarray(site.class_weights[:, 0], dtype=np.float64), 0.0, 1.0)
        if override_sites is not None and site.class_weights is not None and len(site.class_weights) == len(override_sites)
        else None
    )
    return replace(
        evidence,
        likelihoods=_weighted_missed_view(
            evidence.likelihoods,
            rates,
            site.homozygote_factor,
            override_sites=override_sites,
            override_gl=override_gl,
            override_weights=override_weights,
            donor_ratios=donor_ratios,
        ),
    )


def _priors_identity(store, manifest) -> str:
    """Bind the common priors once across the contigs that request refit."""
    # On TroMau, 44 cold decision-binding requests used to decode 34,848 upstream records here.
    # The contig checks run independently. The run identity needs all their checked histogram identities.
    bound = _bindings(store, manifest)
    if bound is None:
        priors_id, _ = _derive_priors_and_miss(store, manifest, reuse_miss_cache=False)
        return priors_id
    with bound.priors_lock:
        # Sample stamps inside the lock so an older derivation is never stored under a newer stamp (T2-08).
        stamps = _included_stamps(store, manifest)
        if bound.priors is None or bound.priors[0] != stamps:
            with stamp_scope():
                bound.priors = (stamps, _derive_priors(store, manifest))
        return bound.priors[1]


def _checked_upstream(store, manifest, contig: str) -> tuple[str, str, str]:
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records

    file = store.contig(contig)
    with stamp_scope():
        # Identity construction checks headers; result_reader attaches panels only when requested.
        painted = painting_records.result_reader(
            store, manifest, product="painting", contig=contig, panels=False, emissions=False
        )
        evidence = evidence_records.result_reader(store, manifest, product="evidence", contig=contig)
        if painted is None or evidence is None:
            raise InvariantError("refit requires published painting and evidence")
        painting_record = read_items(file, painted.key, painted.identity, ("schema",))
        checked_evidence = read_items(file, evidence.key, evidence.identity, ("schema",))
        if painting_record is None or checked_evidence is None:
            raise InvariantError("refit upstream publication is incomplete")
        painting_records.require_evidence_binding(file, painted.identity, evidence.identity)
        return painted.identity, evidence.identity, bound_payload_identity(file)


def _upstream(store, manifest, contig: str) -> tuple[str, str, str]:
    bound = _bindings(store, manifest)
    if bound is None:
        return _checked_upstream(store, manifest, contig)
    with _BINDINGS_LOCK:
        lock = bound.contig_locks.get(contig)
        if lock is None:
            lock = bound.contig_locks[contig] = Lock()
    # The histogram and refit share these checks. Fetching a contig never acquires the priors lock.
    # Painting binds cross-contig calibration/observation (and excluded contigs under adopt), so stamp all of them
    # inside the lock (T2-08).
    with lock:
        stamp = _included_stamps(store, manifest, extra_contig=contig)
        entry = bound.upstream.get(contig)
        if entry is None or entry[0] != stamp:
            with stamp_scope():
                checked = _checked_upstream(store, manifest, contig)
            bound.upstream[contig] = (stamp, checked)
            return checked
        return entry[1]


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
) -> Reader:
    """Derive the refit request from manifest settings and checked upstream products: a contig's refit, summary,
    tie sources or gain histogram, or (contig None) the run's priors."""
    if product == "priors":
        return Reader(_priors_identity(store, manifest), product, key=PRIORS)
    if product == "miss_fit":
        return Reader(_miss_identity(store, manifest), product, key=MISS_FIT, _run_file=getattr(store, "run", None))
    contig = validated_contig(manifest, contig, "refit")
    if product not in _PRODUCT_KEYS:
        raise InputError(f"unsupported refit reader product {product!r}")
    with stamp_scope():
        parameters, ties, policy = _settings(manifest)
        contamination_id = ""
        priors_id = ""
        miss_id = ""
        if product == "miss_profile":
            painting_identity, evidence_identity, payload_identity = _upstream(store, manifest, contig)
        elif product == "histogram":
            painting_identity, evidence_identity, payload_identity = _upstream(store, manifest, contig)
            miss_id = _miss_identity(store, manifest)
        else:
            from ..painting import contamination_records

            painting_identity, evidence_identity, payload_identity = _upstream(store, manifest, contig)
            contamination_id = contamination_records.expected(store, manifest, product="contamination").identity
            if source_identity._SOURCES_FIXED:
                priors_id = _priors_identity(store, manifest)
                miss_id = _miss_identity(store, manifest)
            else:
                priors_id, miss_id = _derive_priors_and_miss(store, manifest, reuse_miss_cache=False)
    expected_identity = derivation(
        parameters,
        contig=contig,
        sample_ids=tuple(manifest["sample_ids"]),
        painting_identity=painting_identity,
        evidence_identity=evidence_identity,
        payload_identity=payload_identity,
        ties=ties,
        numerical_policy=policy,
        priors_identity=priors_id,
        miss_identity=miss_id,
        contamination_identity=contamination_id,
        product=product if product in ("histogram", "miss_profile") else "refit",
    )
    return Reader(expected_identity, product, key=_PRODUCT_KEYS[product])


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    panels: bool = True,
) -> Reader | None:
    """Request the published product, attaching painted panels to a complete refit when requested."""
    if product not in _PRODUCT_KEYS:
        raise InputError(f"unsupported refit reader product {product!r}")
    # A24-11b: validate contig upfront before calling store.contig(contig).
    if product in _RUN_PRODUCTS:
        if contig is not None:
            raise InputError(f"refit reader product {product!r} is run-scoped and takes no contig")
        file = store.run
    else:
        contig = validated_contig(manifest, contig, "refit")
        file = store.contig(contig)
    if not file.has(_PRODUCT_KEYS[product]):
        return None
    request = expected(store, manifest, product=product, contig=contig)
    if read_items(file, request.key, request.identity, ("schema",)) is None:
        return None
    if not panels or product != "refit":
        return request

    from ..painting import records as painting_records

    painted = painting_records.result_reader(store, manifest, product="painting", contig=contig,
                                             panels=True, emissions=False)
    if painted is None:
        raise InvariantError("refit upstream publication is incomplete")
    saved = read_items(file, painted.key, painted.identity, painted.items)
    if saved is None:
        raise InvariantError("refit upstream publication is incomplete")
    return replace(request, painting=painted.decode(saved.payload))


__all__ += ["Reader", "result_reader"]


__all__ += ["progress"]
