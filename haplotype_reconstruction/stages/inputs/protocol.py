"""Check expected product requests without importing stage orchestration or science.

This module is what every stage task uses to read its inputs, so everything it imports becomes part of every stage's
code identity (store.identity follows a module's imports and its parent packages'). It lives here, below the results
package: imported from the results package, it made each stage's identity include the results reader, and through it
every later stage's code, so that an edit to pedigree code invalidated discovery records. Keep its imports to the
contracts, core and store layers.
"""

from __future__ import annotations

import copy
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NoReturn, Protocol, TypeVar

from ...contracts.contigs import AnalysisContigs
from ...contracts.roles import require_schema
from ...core.digest import json_digest, jsonable
from ...core.errors import SettingsError
from ...store.protocol import bound_payload_identity, read_items, resume
from ...store.store import CheckpointStore

Product = TypeVar("Product", covariant=True)


def _immutable(*_args: Any, **_kwargs: Any) -> NoReturn:
    raise TypeError("bound run manifest is read-only; copy before mutating")


class _FrozenList(list):
    """Read-only list subclass preserving ``list``/JSON compatibility for frozen run manifests."""

    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _immutable
    append = clear = extend = insert = pop = remove = reverse = sort = _immutable

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        return [copy.deepcopy(item, memo) for item in self]

    def __reduce__(self) -> tuple[Any, ...]:
        return (list, ([list(x) if isinstance(x, _FrozenList) else dict(x) if isinstance(x, _FrozenDict) else x for x in self],))


class _FrozenDict(dict):
    """Read-only dict subclass preserving ``dict``/JSON compatibility with optional cached manifest digest."""

    _is_frozen_manifest = True
    _manifest_digest: str | None = None
    _contig_set: frozenset[str] | None = None
    _analysis_contigs: AnalysisContigs | None = None
    _analysis_namespace: str | None = None

    __setitem__ = __delitem__ = __ior__ = _immutable
    clear = pop = popitem = setdefault = update = _immutable

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[Any, Any]:
        return {k: copy.deepcopy(v, memo) for k, v in self.items()}

    def __reduce__(self) -> tuple[Any, ...]:
        return (dict, (_thaw_manifest(self),))


def _thaw_manifest(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _thaw_manifest(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_thaw_manifest(v) for v in value]
    return value


def _freeze_manifest(value: Any) -> Any:
    if isinstance(value, _FrozenDict) or isinstance(value, _FrozenList):
        return value
    if isinstance(value, dict):
        return _FrozenDict((k, _freeze_manifest(v)) for k, v in value.items())
    if isinstance(value, list):
        return _FrozenList(_freeze_manifest(v) for v in value)
    return value


class ProductReader(Protocol[Product]):
    """A stage-supplied read request; constructing it verifies manifest dependencies.

    The expected identity must be computed from the bound configuration and inputs,
    never copied from the product's own publication envelope. Stage adapters may
    implement this structural protocol with their own ordinary frozen dataclasses.
    """

    @property
    def key(self) -> str: ...

    @property
    def identity(self) -> str: ...

    @property
    def schema(self) -> int: ...

    def decode(self, payload: dict[str, Any]) -> Product: ...


_MANIFEST_CACHE_MAX = 128
_MANIFEST_CACHE: OrderedDict[tuple[Any, ...], tuple[_FrozenDict, tuple[str, ...], frozenset[str]]] = OrderedDict()
_MANIFEST_LOCK = threading.Lock()

_PAYLOAD_ID_CACHE_MAX = 4096
_PAYLOAD_ID_CACHE: OrderedDict[tuple[str, int, int, str], str] = OrderedDict()
_PAYLOAD_ID_LOCK = threading.Lock()


def analysis_contigs(manifest: Mapping[str, Any]) -> AnalysisContigs:
    """Return ``AnalysisContigs.from_manifest(manifest)``, cached on deeply immutable frozen manifests."""
    if getattr(manifest, "_is_frozen_manifest", False):
        cached = getattr(manifest, "_analysis_contigs", None)
        if cached is not None:
            return cached
        value = AnalysisContigs.from_manifest(manifest)
        object.__setattr__(manifest, "_analysis_contigs", value)
        return value
    return AnalysisContigs.from_manifest(manifest)


def analysis_namespace(manifest: Mapping[str, Any], selection: AnalysisContigs | None = None) -> str:
    """Return the analysis-contig namespace digest (``""`` when none excluded), cached on frozen manifests."""
    if selection is None:
        selection = analysis_contigs(manifest)
    if not selection.excluded:
        return ""
    if getattr(manifest, "_is_frozen_manifest", False):
        cached = getattr(manifest, "_analysis_namespace", None)
        if cached is not None:
            return cached
        value = selection.namespace
        object.__setattr__(manifest, "_analysis_namespace", value)
        return value
    return selection.namespace


def _record_token_key(file: Any, key: str) -> tuple[str, int, int, str] | None:
    """Return ``(realpath, st_dev, st_ino, info.identity)`` for ``key``, or None when absent/unstat-able."""
    try:
        path = getattr(file, "path", None)
        if path is None:
            return None
        info = file.info(key) if hasattr(file, "info") else None
        token = None if info is None else getattr(info, "identity", None)
        if not isinstance(token, str) or not token:
            return None
        st = os.stat(path)
        return (os.path.realpath(os.fspath(path)), st.st_dev, st.st_ino, token)
    except (OSError, AttributeError, TypeError):
        return None


def cached_bound_payload_identity(file: Any) -> str:
    """Read immutable ``input/payload`` identity, cached per process by ``(realpath, dev, ino, RecordInfo.identity)``."""
    cache_key = _record_token_key(file, "input/payload")
    if cache_key is not None:
        with _PAYLOAD_ID_LOCK:
            cached = _PAYLOAD_ID_CACHE.get(cache_key)
            if cached is not None:
                _PAYLOAD_ID_CACHE.move_to_end(cache_key)
                return cached
    value = bound_payload_identity(file)
    if cache_key is not None and _record_token_key(file, "input/payload") == cache_key:
        with _PAYLOAD_ID_LOCK:
            _PAYLOAD_ID_CACHE[cache_key] = value
            _PAYLOAD_ID_CACHE.move_to_end(cache_key)
            if len(_PAYLOAD_ID_CACHE) > _PAYLOAD_ID_CACHE_MAX:
                _PAYLOAD_ID_CACHE.popitem(last=False)
    return value


def _location_cache_key(location: Any) -> tuple[Any, ...] | None:
    if location is None:
        return None
    cached = getattr(location, "_protocol_loc_key", None)
    if cached is not None:
        return cached
    key = (
        os.path.realpath(os.fspath(location.root)),
        location.namespace,
        tuple(location.keys),
        tuple(location.prefixes),
        json_digest(jsonable(dict(location.manifest_fields))),
    )
    try:
        object.__setattr__(location, "_protocol_loc_key", key)
    except (AttributeError, TypeError):
        pass
    return key


class ProductInputs:
    """Read checked inputs; writes require a separate explicit store capability."""

    def __init__(self, checkpoints, *, nthreads=1):
        self.checkpoints = Path(checkpoints)
        self._store = CheckpointStore(checkpoints, nthreads=nthreads)
        self._store.check_layout()
        run = self._store.run
        loc_key = _location_cache_key(self._store.location)
        token_key = _record_token_key(run, "manifest/run")
        cache_key = None if token_key is None else (*token_key, loc_key)
        if cache_key is not None:
            with _MANIFEST_LOCK:
                hit = _MANIFEST_CACHE.get(cache_key)
                if hit is not None:
                    _MANIFEST_CACHE.move_to_end(cache_key)
                    self._manifest, self._contigs, self._contig_set = hit
                    return
        manifest = self._store.manifest("run")
        if manifest is None:
            raise SettingsError(f"{self.checkpoints}: run has not been initialized; use haplotypes init")
        require_schema(manifest, 1)
        frozen = _freeze_manifest(manifest)
        self._contigs = tuple(manifest.get("contigs", ()))
        self._contig_set = frozenset(self._contigs)
        if isinstance(frozen, _FrozenDict):
            object.__setattr__(frozen, "_contig_set", self._contig_set)
            if cache_key is not None and _record_token_key(run, "manifest/run") == token_key:
                with _MANIFEST_LOCK:
                    _MANIFEST_CACHE[cache_key] = (frozen, self._contigs, self._contig_set)
                    _MANIFEST_CACHE.move_to_end(cache_key)
                    if len(_MANIFEST_CACHE) > _MANIFEST_CACHE_MAX:
                        _MANIFEST_CACHE.popitem(last=False)
        self._manifest = frozen

    @property
    def manifest(self) -> dict[str, Any]:
        """Return a deeply read-only view of the bound run manifest without deepcopying (L-37)."""
        return self._manifest

    @property
    def contigs(self) -> tuple[str, ...]:
        """The manifest's bound processing order, including contigs with no products yet."""
        return self._contigs

    def _file(self, contig: str | None) -> Any:
        if contig is None:
            return self._store.run
        if contig not in self._contig_set:
            raise SettingsError(f"contig {contig!r} is not in the run manifest: {', '.join(self._contigs)}")
        return self._store.contig(contig)


    def read(self, request: ProductReader[Product], contig: str | None = None) -> Product | None:
        """Check a stage adapter's expected identity and schema, then decode its immutable product."""
        items = getattr(request, "items", None)
        record = (
            resume(self._file(contig), request.key, request.identity)
            if items is None
            else read_items(self._file(contig), request.key, request.identity, tuple(dict.fromkeys(("schema", *items))))
        )
        if record is None:
            return None
        require_schema(record.payload, request.schema)
        return request.decode(record.payload)


    def request(self, adapter: Any, product: str, contig: str | None = None, **options: Any) -> Any:
        """Construct an owner's request without exposing the reader's store."""
        return adapter.result_reader(self._store, self.manifest, product=product, contig=contig, **options)


    def receipt(self, request: ProductReader[Any] | None, contig: str | None = None) -> Any | None:
        """Check one publication's expected identity and schema using its small header."""
        return check_receipt(self._file(contig), request)

    def output_receipt(self, key, identity, schema, contig):
        """Check a supersedable output publication against its selected source products."""
        from ...store.protocol import read_output

        record = read_output(self._file(contig), key, identity=lambda payload: payload["identity"])
        if record is None or record.identity != identity:
            return None
        require_schema(record.payload, schema)
        return record

    def require_receipt(self, request: ProductReader[Any] | None, contig: str | None = None) -> Any:
        """Require a published product without decoding its arrays."""
        record = self.receipt(request, contig)
        if record is None:
            raise SettingsError(f"{contig}: required publication is missing")
        return record


    def require(self, request: ProductReader[Product] | None, contig: str | None = None) -> Product:
        """Decode a required upstream product through its owning adapter."""
        value = None if request is None else self.read(request, contig)
        if value is None:
            raise SettingsError(f"{contig}: required publication is missing")
        return value


    @property
    def synthetic(self) -> bool:
        """Whether the bound observation source is explicitly simulated."""
        return self._manifest.get("source", {}).get("kind") == "simulation"


def check_receipt(file, request):
    """Check one expected scientific publication's identity and schema without its arrays."""
    if request is None:
        return None
    record = read_items(file, request.key, request.identity, ("schema",))
    if record is not None:
        require_schema(record.payload, request.schema)
    return record
