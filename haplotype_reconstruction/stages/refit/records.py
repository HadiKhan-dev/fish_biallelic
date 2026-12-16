"""Store founder refits (schema SCHEMA) and reconstruct panels from painting views.

The envelope contains the versioned record codec product. Derived panels never enter storage;
reads check the caller's expected derivation, never a physical record identifier.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any

import numpy as np

from ...contracts.contigs import AnalysisContigs
from ...contracts.painting import Painting
from ...contracts.payload import from_payload, to_payload
from ...contracts.refit import FounderRefit, RefitMoveSource
from ...contracts.roles import require_schema
from ...core.concurrency import threaded_each
from ...core.errors import InputError, InvariantError
from ...core.ties import TieSettings
from ...science.refit.parameters import RefitParameters
from ...science.refit.run import RefitSummary
from ...store import identity as source_identity
from ...store.container import CheckpointFile
from ...store.protocol import NumericalPolicy, bound_payload_identity, publish, read_items, resume
from ...store.store import CheckpointStore
from ..record_support import (
    manifest_digest,
    manifest_policy_and_ties,
    path_stamp,
    record_progress,
    stage_derivation,
    store_binding,
    validated_contig,
)

__all__ = ["FOUNDER_REFIT", "SUMMARY", "IDENTITY", "HISTOGRAM", "PRIORS", "MISS_PROFILE", "MISS_FIT", "SCHEMA",
           "Adapter", "write", "load", "site_miss", "site_class_overrides", "missed_evidence"]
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
    ).identity


def priors_derivation(
    parameters: RefitParameters,
    histograms: Mapping[str, str],
    *,
    ties: TieSettings = _DEFAULT_TIES,
    numerical_policy: NumericalPolicy | None = None,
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
    ).identity


def miss_derivation(
    parameters: RefitParameters,
    profiles: Mapping[str, str],
    *,
    ties: TieSettings = _DEFAULT_TIES,
    numerical_policy: NumericalPolicy | None = None,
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

    def decode(self, payload: Mapping[str, Any]) -> FounderRefit | RefitSummary | tuple[()]:
        if self.product == "tie_sources":
            # founder refit has no shared tie census (its carrier-specific relation is a local rule).
            require_schema(payload, SCHEMA)
            return ()
        if self.product in ("miss_fit", "miss_profile", "histogram", "priors"):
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
    priors: tuple[tuple[tuple[int, int, int, int] | None, ...], str] | None = None
    priors_lock: Lock = field(default_factory=Lock)
    miss: tuple[tuple[tuple[int, int, int, int] | None, ...], str] | None = None
    miss_lock: Lock = field(default_factory=Lock)
    upstream: dict[str, tuple[tuple[int, int, int, int] | None, tuple[str, str, str]]] = field(default_factory=dict)
    contig_locks: dict[str, Lock] = field(default_factory=dict)


_BINDINGS_MAX = 64
_BINDINGS: OrderedDict[tuple[Any, ...], _Bindings] = OrderedDict()
_BINDINGS_LOCK = Lock()
_MISS_FIT_CACHE_MAX = 2
_MISS_FIT_CACHE: OrderedDict[tuple[str, int, int, int, str], dict[str, Any]] = OrderedDict()
_MISS_FIT_LOCK = Lock()


def _bindings(store: CheckpointStore, manifest: Mapping[str, Any]) -> _Bindings | None:
    # A standalone reader follows editable source changes. Engine workers fix the source snapshot and
    # validate immutable upstream publications once per (store binding, manifest digest, pin generation)
    # so fresh CheckpointStore instances still reuse cached bindings (L-37).
    if not source_identity._SOURCES_FIXED:
        return None
    pins = source_identity.pin_generation()
    m_hash = manifest_digest(manifest)
    key = (store_binding(store), m_hash, pins)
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


def _derive_priors(store, manifest) -> str:
    parameters, ties, policy = _settings(manifest)
    contigs = AnalysisContigs.from_manifest(manifest).included
    identities = threaded_each(lambda c: expected(store, manifest, product="histogram", contig=c).identity, contigs)
    histograms = dict(zip(contigs, identities, strict=True))
    return priors_derivation(parameters, histograms, ties=ties, numerical_policy=policy)


def _derive_miss(store, manifest) -> str:
    parameters, ties, policy = _settings(manifest)
    contigs = AnalysisContigs.from_manifest(manifest).included
    identities = threaded_each(lambda c: expected(store, manifest, product="miss_profile", contig=c).identity, contigs)
    return miss_derivation(parameters, dict(zip(contigs, identities, strict=True)), ties=ties, numerical_policy=policy)


def _included_stamps(store, manifest) -> tuple[tuple[int, int, int, int] | None, ...]:
    return tuple(path_stamp(store.contig(c).path) for c in AnalysisContigs.from_manifest(manifest).included)


def _miss_identity(store, manifest) -> str:
    """Bind the run's site allele-loss fit once across the contigs that request a histogram or a refit."""
    bound = _bindings(store, manifest)
    if bound is None:
        return _derive_miss(store, manifest)
    stamps = _included_stamps(store, manifest)
    with bound.miss_lock:
        if bound.miss is None or bound.miss[0] != stamps:
            bound.miss = (stamps, _derive_miss(store, manifest))
        return bound.miss[1]


def site_miss(store, manifest, contig: str):
    """The contig's site allele-loss rates and gated conversion/misfit classes (contracts.refit.SiteMiss) from the
    run's published fit, or None when the contig has neither a nonzero allele-loss rate nor a gated class site.
    Raises when the fit is not published."""
    from ...contracts.refit import SiteMiss

    request = expected(store, manifest, product="miss_fit")
    payload: dict[str, Any] | None = None
    cache_key: tuple[str, int, int, int, str] | None = None
    try:
        st = os.stat(store.run.path)
        info = store.run.info(request.key) if hasattr(store.run, "info") else None
        seq = -1 if info is None else int(info.seq)
        cache_key = (os.path.realpath(os.fspath(store.run.path)), st.st_dev, st.st_ino, seq, request.identity)
    except (OSError, AttributeError):
        cache_key = None
    if cache_key is not None:
        with _MISS_FIT_LOCK:
            payload = _MISS_FIT_CACHE.get(cache_key)
            if payload is not None:
                _MISS_FIT_CACHE.move_to_end(cache_key)
    if payload is None:
        saved = resume(store.run, request.key, request.identity)
        if saved is None:
            raise InvariantError("the founder refit and every later stage require the run's site allele-loss fit")
        require_schema(saved.payload, SCHEMA)
        payload = saved.payload
        if cache_key is not None:
            with _MISS_FIT_LOCK:
                _MISS_FIT_CACHE[cache_key] = payload
                _MISS_FIT_CACHE.move_to_end(cache_key)
                if len(_MISS_FIT_CACHE) > _MISS_FIT_CACHE_MAX:
                    _MISS_FIT_CACHE.popitem(last=False)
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


def site_class_overrides(
    store,
    manifest,
    contig: str,
    evidence,
    site,
    *,
    corrected_rows: tuple[int, ...] = (),
    painting=None,
    read_model=None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Materialize sparse ``(override_sites int64[M], override_gl float64[N, M, 3])`` for the contig's gated
    conversion/misfit sites (science.refit.miss.site_class_likelihoods), or None when the contig has no gated class
    sites (zero cost and zero extra disk reads on clean contigs)."""
    if site is None or not site.has_classes:
        return None
    from ...science.refit.miss import site_class_likelihoods
    from ...science.shared.cohort import gather_laws, painting_cohort
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records

    class_sites = np.asarray(site.class_sites, dtype=np.int64)
    file = store.contig(contig)
    ev_req = None

    def evidence_identity() -> str:
        nonlocal ev_req
        if ev_req is None:
            ev_req = evidence_records.expected(store, manifest, product="evidence", contig=contig)
        return ev_req.identity

    counts_source = getattr(evidence, "counts", None)
    if counts_source is not None:
        if isinstance(counts_source, np.ndarray):
            sub_counts = np.ascontiguousarray(counts_source[:, class_sites], dtype=np.int32)
        else:
            sub_counts = np.ascontiguousarray(counts_source.gather(slice(None), class_sites), dtype=np.int32)
    else:
        with evidence_records.open_arrays(file, ("counts",), expected_identity=evidence_identity()) as windows:
            sub_counts = np.ascontiguousarray(windows["counts"].gather(slice(None), class_sites), dtype=np.int32)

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
    sub_laws = np.ascontiguousarray(gather_laws(cohort, class_sites), dtype=np.float64)

    if read_model is None:
        read_model = deployed_read_model(store, manifest, contig, sub_counts.shape[0])
    error, heterozygote = read_model.error_and_heterozygote()
    inverse = read_model.heterozygote_inverse_concentration

    override_gl = site_class_likelihoods(
        sub_counts,
        sub_laws,
        site.class_weights,
        error,
        heterozygote,
        inverse,
        site.conversion_grid,
        site.misfit_grid,
        excluded_rows=corrected_rows,
    )
    return class_sites, override_gl


def missed_evidence(
    store,
    manifest,
    contig: str,
    evidence,
    *,
    corrected_rows: tuple[int, ...] = (),
    painting=None,
    read_model=None,
):
    """``evidence`` (a ContigEvidence or the painting's window evidence) with its genotype likelihoods seen through the
    observation law's allele-loss channel and gated conversion/misfit class overrides
    (science.shared.observation.MissedLikelihoods): the input of every stage from the founder refit on. Unchanged
    (the same object) when the contig has neither a nonzero allele-loss rate nor a gated class site."""
    from ...science.shared.observation import missed_view

    site = site_miss(store, manifest, contig)
    if site is None:
        return evidence
    rates = site.dense(evidence.likelihoods.shape[1])
    overrides = site_class_overrides(
        store, manifest, contig, evidence, site,
        corrected_rows=corrected_rows, painting=painting, read_model=read_model,
    )
    override_sites, override_gl = (None, None) if overrides is None else overrides
    return replace(
        evidence,
        likelihoods=missed_view(
            evidence.likelihoods,
            rates,
            site.homozygote_factor,
            override_sites=override_sites,
            override_gl=override_gl,
        ),
    )


def _priors_identity(store, manifest) -> str:
    """Bind the common priors once across the contigs that request refit."""
    # On TroMau, 44 cold decision-binding requests used to decode 34,848 upstream records here.
    # The contig checks run independently. The run identity needs all their checked histogram identities.
    bound = _bindings(store, manifest)
    if bound is None:
        return _derive_priors(store, manifest)
    stamps = _included_stamps(store, manifest)
    with bound.priors_lock:
        if bound.priors is None or bound.priors[0] != stamps:
            bound.priors = (stamps, _derive_priors(store, manifest))
        return bound.priors[1]


def _checked_upstream(store, manifest, contig: str) -> tuple[str, str, str]:
    from ..evidence import records as evidence_records
    from ..painting import records as painting_records

    file = store.contig(contig)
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
    stamp = path_stamp(store.contig(contig).path)
    with lock:
        entry = bound.upstream.get(contig)
        if entry is None or entry[0] != stamp:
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
        return Reader(_miss_identity(store, manifest), product, key=MISS_FIT)
    if contig is None or contig not in manifest["contigs"]:
        raise InputError("refit reader requires a bound contig")
    if product not in _PRODUCT_KEYS:
        raise InputError(f"unsupported refit reader product {product!r}")
    painting_identity, evidence_identity, payload_identity = _upstream(store, manifest, contig)
    parameters, ties, policy = _settings(manifest)
    contamination_id = ""
    if product not in ("histogram", "miss_profile"):
        from ..painting import contamination_records

        contamination_id = contamination_records.expected(store, manifest, product="contamination").identity
    expected_identity = derivation(
        parameters,
        contig=contig,
        sample_ids=tuple(manifest["sample_ids"]),
        painting_identity=painting_identity,
        evidence_identity=evidence_identity,
        payload_identity=payload_identity,
        ties=ties,
        numerical_policy=policy,
        priors_identity="" if product in ("histogram", "miss_profile") else _priors_identity(store, manifest),
        miss_identity="" if product == "miss_profile" else _miss_identity(store, manifest),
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
    if not panels or product != "refit":
        return request

    from ..painting import records as painting_records

    painted = painting_records.result_reader(store, manifest, product="painting", contig=contig,
                                             panels=True, emissions=False)
    saved = read_items(file, painted.key, painted.identity, painted.items)
    if saved is None:
        raise InvariantError("refit upstream publication is incomplete")
    return replace(request, painting=painted.decode(saved.payload))


__all__ += ["Reader", "result_reader"]


__all__ += ["progress"]
