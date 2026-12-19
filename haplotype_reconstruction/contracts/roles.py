"""Make field meaning inspectable by comparators and contract tests without a registry.

Frozen product dataclasses use ordinary dataclasses.field metadata: role, axes,
units, dtype and stored. Stored defaults to True.
Adapters encode only stored fields; derived fields and views declare stored=False
and are never written. Their record documentation names the reconstruction inputs.
Products carry a stored integer schema field; readers check supported versions.
Array ownership and cache-view lifetimes remain part of the owning record's contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, field, fields, is_dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from ..core.errors import InputError

__all__ = [
    "FieldRole",
    "record_field",
    "schema_field",
    "require_schema",
    "freeze_record_arrays",
    "frozen_array",
]


class FieldRole(StrEnum):
    """The six field roles shared by contracts and scientific comparison."""

    OBS = "obs"
    EVIDENCE = "evidence"
    STATE = "state"
    CALL = "call"
    REPORT = "report"
    DIAGNOSTIC = "diagnostic"


def record_field(
    role: FieldRole | str,
    *,
    axes: tuple[str, ...] = (),
    units: str = "1",
    dtype: str = "",
    stored: bool = True,
    storage_dtype: Any = None,
    default: Any = MISSING,
    default_factory: Any = MISSING,
    kw_only: bool = False,
    init: bool = True,
    repr: bool = True,
    compare: bool = True,
) -> Any:
    """Declare field meaning using standard dataclass metadata; invalid roles raise ValueError.

    ``stored=False`` marks derived fields/views that adapters must omit from payloads.
    ``storage_dtype`` optionally specifies a narrower integer NumPy dtype for lossless on-disk
    compaction in :mod:`.payload` while preserving the field's annotated runtime dtype.
    Optional ``axes`` and ``dtype`` keyword arguments remain accepted for compatibility with
    external callers. Defaults retain ordinary dataclass behavior.
    """
    metadata: dict[str, Any] = {"role": FieldRole(role).value, "units": units, "stored": stored}
    if axes:
        metadata["axes"] = tuple(axes)
    if dtype:
        metadata["dtype"] = dtype
    if storage_dtype is not None:
        metadata["storage_dtype"] = np.dtype(storage_dtype)
    return field(
        default=default,
        default_factory=default_factory,
        kw_only=kw_only,
        init=init,
        repr=repr,
        compare=compare,
        metadata=metadata,
    )


def schema_field(version: int) -> Any:
    """Declare a keyword-only integer schema field on a product, with diagnostic role.

    The version is checked separately from scientific comparison. Keyword-only avoids
    imposing field-order restrictions on the scientific payload of a dataclass.
    """
    return record_field(FieldRole.DIAGNOSTIC, default=version, kw_only=True)


def require_schema(record: Any, supported: int | tuple[int, ...]) -> int:
    """Check a decoded product's schema and return it, or raise InputError naming the version.

    Accepts a payload mapping or a dataclass instance. Readers choose supported
    versions explicitly; there is no implicit migration or schema registry.
    """
    version = record.get("schema") if isinstance(record, Mapping) else getattr(record, "schema", None)
    versions = (supported,) if isinstance(supported, int) else supported
    if type(version) is not int or version not in versions:
        raise InputError(f"schema {version!r} is unsupported; expected {versions}")
    return version


def frozen_array(array: ArrayLike, dtype: DTypeLike) -> np.ndarray:
    """Coerce to contiguous dtype and share a read-only view without freezing a caller's writable array."""
    value = np.ascontiguousarray(array, dtype=dtype)
    if value is array and value.flags.writeable:
        value = value.view()
    value.flags.writeable = False
    return value


def freeze_value(value: Any, *, seen: dict[int, tuple[Any, Any]] | None = None) -> Any:
    """Return ``value`` with every nested ndarray wrapped read-only, memoizing shared containers by identity.

    Entries in ``seen`` map ``id(node) -> (node, frozen)`` so visited objects stay alive for the duration of
    the traversal and Python cannot reuse an address while checking ``seen``.
    """
    memo: dict[int, tuple[Any, Any]] = {} if seen is None else seen

    def freeze(node: Any) -> Any:
        if isinstance(node, np.ndarray):
            if not node.flags.writeable:
                return node
            key = id(node)
            cached = memo.get(key)
            if cached is not None and cached[0] is node:
                return cached[1]
            result = node.view()
            result.flags.writeable = False
            memo[key] = (node, result)
            return result
        if is_dataclass(node) and not isinstance(node, type):
            return node
        if isinstance(node, tuple):
            if not node:
                return node
            key = id(node)
            cached = memo.get(key)
            if cached is not None and cached[0] is node:
                return cached[1]
            items = [freeze(item) for item in node]
            out = node if all(new is old for new, old in zip(items, node, strict=True)) else tuple(items)
            memo[key] = (node, out)
            return out
        if isinstance(node, list):
            if not node:
                return node
            key = id(node)
            cached = memo.get(key)
            if cached is not None and cached[0] is node:
                return cached[1]
            items = [freeze(item) for item in node]
            out = node if all(new is old for new, old in zip(items, node, strict=True)) else items
            memo[key] = (node, out)
            return out
        if isinstance(node, Mapping):
            if not node:
                return node
            key = id(node)
            cached = memo.get(key)
            if cached is not None and cached[0] is node:
                return cached[1]
            mapped: dict[Any, Any] = {k: freeze(item) for k, item in node.items()}
            frozen_map: Any
            if all(mapped[k] is node[k] for k in node):
                frozen_map = node
            elif isinstance(node, MappingProxyType):
                frozen_map = MappingProxyType(mapped)
            elif type(node) is dict:
                frozen_map = mapped
            elif isinstance(node, dict):
                try:
                    frozen_map = type(node)(mapped)
                except TypeError:
                    frozen_map = mapped
            else:
                frozen_map = mapped
            memo[key] = (node, frozen_map)
            return frozen_map
        return node

    return freeze(value)


def freeze_record_arrays(record: Any, *, seen: dict[int, tuple[Any, Any]] | None = None) -> None:
    """Publish read-only array views in a just-constructed frozen dataclass.

    Dtypes, values and order are unchanged. Writable producer buffers retain their
    flags; callers that mutate published data must copy. Already immutable arrays
    are shared by identity. Nested records enforce their own boundaries.
    """
    memo: dict[int, tuple[Any, Any]] = {} if seen is None else seen
    for item in fields(record):
        current = getattr(record, item.name)
        frozen = freeze_value(current, seen=memo)
        if frozen is not current:
            object.__setattr__(record, item.name, frozen)
