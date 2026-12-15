"""Translate declared stored fields to plain payloads and rebuild typed records without I/O.

Owns the generic codec for ordinary dataclasses. Field annotations
supply nested types; no class names, registry or package instances enter payloads.
Products put schema first. Derived fields are supplied by the stage adapter and
are never encoded. Products with hoisted items, such as Painting, have explicit
codecs in their own contract module. This module does not read storage or infer
hoisted items. Arrays decoded here are read-only views; no input buffer is changed.
"""

from __future__ import annotations

import functools
import math
import types
from collections.abc import Callable, Mapping
from dataclasses import MISSING, fields, is_dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import numpy as np
from numpy.typing import NDArray

from ..core.errors import InputError
from .roles import require_schema

__all__ = ["to_payload", "from_payload"]

T = TypeVar("T")


class _FrozenDict(dict):
    """Read-only, picklable, JSON-serializable dict for decoded unstructured payload mappings."""

    __slots__ = ()

    def _blocked(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("decoded payload mapping is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _blocked

    def __reduce_ex__(self, protocol: Any) -> tuple[Any, ...]:
        return (_FrozenDict, (dict(self),))


def _compact_array(value: np.ndarray, storage_dtype: np.dtype) -> np.ndarray:
    """Losslessly narrow an integer array to ``storage_dtype`` when every entry fits in range."""
    if value.dtype == storage_dtype or not np.issubdtype(value.dtype, np.integer) or not np.issubdtype(
        storage_dtype, np.integer
    ):
        return value
    if value.size:
        info = np.iinfo(storage_dtype)
        if int(value.min()) < info.min or int(value.max()) > info.max:
            return value
    return np.ascontiguousarray(value, dtype=storage_dtype)


def _encode(value: Any, *, int_keys: bool = False) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return to_payload(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        if int_keys:
            if not all(type(key) is int for key in value):
                raise InputError("integer-keyed payload mappings require int keys")
            return {str(key): _encode(item) for key, item in value.items()}
        if not all(isinstance(key, str) for key in value):
            raise InputError("payload mappings require string keys")
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    raise InputError(f"unsupported payload value {type(value).__qualname__}")


def _is_int_key_mapping(annotation: Any) -> bool:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType):
        return any(_is_int_key_mapping(arg) for arg in args)
    return origin in (dict, Mapping) and len(args) >= 1 and args[0] is int


def _expected_array_scalar(annotation: Any) -> type[np.generic] | None:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, types.UnionType):
        scalars = [_expected_array_scalar(arg) for arg in args if arg is not type(None)]
        scalars = [s for s in scalars if s is not None]
        return scalars[0] if len(scalars) == 1 else None
    if origin is NDArray and len(args) == 1 and isinstance(args[0], type) and issubclass(args[0], np.generic):
        return args[0]
    if origin is np.ndarray and len(args) == 2 and get_origin(args[1]) is np.dtype:
        dtype_args = get_args(args[1])
        if dtype_args and isinstance(dtype_args[0], type) and issubclass(dtype_args[0], np.generic):
            return dtype_args[0]
    return None


@functools.cache
def _to_payload_spec(cls: type) -> tuple[tuple[str, np.dtype | None, bool], ...]:
    try:
        hints = get_type_hints(cls)
    except Exception:
        hints = {}
    items = [item for item in fields(cls) if item.metadata.get("stored", True)]
    schema_item = next((item for item in items if item.name == "schema"), None)
    if schema_item is not None:
        items.remove(schema_item)
        items.insert(0, schema_item)
    return tuple(
        (
            item.name,
            item.metadata.get("storage_dtype"),
            _is_int_key_mapping(hints.get(item.name)),
        )
        for item in items
    )


def to_payload(record: Any) -> dict[str, Any]:
    """Encode the stored fields of a dataclass, schema first, without copying arrays unless compacted.

    Tuples become lists, nested records become dictionaries and enums become their
    values. Unknown objects and derived-only views raise InputError. No mutation.
    """
    if not is_dataclass(record) or isinstance(record, type):
        raise InputError("to_payload needs a dataclass instance")
    cls = type(record)
    if getattr(cls, "__payload_view__", False):
        raise InputError(f"{cls.__name__} is a derived view, not a stored record")
    if getattr(cls, "__payload_custom__", False):
        raise InputError(f"{cls.__name__} requires its explicit payload codec")
    payload_out: dict[str, Any] = {}
    for name, storage_dtype, int_keys in _to_payload_spec(cls):
        value = getattr(record, name)
        if storage_dtype is not None and isinstance(value, np.ndarray):
            value = _compact_array(value, storage_dtype)
        payload_out[name] = _encode(value, int_keys=int_keys)
    return payload_out


def _readonly(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if not value.flags.writeable:
            return value
        result = value.view()
        result.flags.writeable = False
        return result
    if is_dataclass(value) and not isinstance(value, type):
        updates = {}
        for item in fields(value):
            if not item.init:
                continue
            current = getattr(value, item.name)
            frozen = _readonly(current)
            if frozen is not current:
                updates[item.name] = frozen
        return replace(value, **updates) if updates else value
    if isinstance(value, Mapping):
        items = {key: _readonly(item) for key, item in value.items()}
        if all(items[key] is value[key] for key in value):
            return value
        if isinstance(value, MappingProxyType):
            return MappingProxyType(items)
        if isinstance(value, _FrozenDict):
            return _FrozenDict(items)
        return items
    if isinstance(value, list):
        items = [_readonly(item) for item in value]
        return value if all(new is old for new, old in zip(items, value, strict=True)) else items
    if isinstance(value, tuple):
        items = [_readonly(item) for item in value]
        return value if all(new is old for new, old in zip(items, value, strict=True)) else tuple(items)
    return value


def _freeze_immutable(value: Any) -> Any:
    """Recursively freeze unstructured payloads (bare tuple / Any) so lists become tuples and dicts stay immutable."""
    if isinstance(value, np.ndarray):
        return _readonly(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _readonly(value)
    if isinstance(value, list):
        return tuple(_freeze_immutable(item) for item in value)
    if isinstance(value, tuple):
        items = [_freeze_immutable(item) for item in value]
        return value if all(new is old for new, old in zip(items, value, strict=True)) else tuple(items)
    if isinstance(value, Mapping):
        items = {key: _freeze_immutable(item) for key, item in value.items()}
        if isinstance(value, (MappingProxyType, _FrozenDict)) and all(items[key] is value[key] for key in value):
            return value
        return MappingProxyType(items) if isinstance(value, MappingProxyType) else _FrozenDict(items)
    return value


def _stored_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray) or expected.dtype != actual.dtype or expected.shape != actual.shape:
            return False
        if np.issubdtype(expected.dtype, np.floating) or np.issubdtype(expected.dtype, np.complexfloating):
            return bool(np.array_equal(expected, actual, equal_nan=True))
        return bool(np.array_equal(expected, actual))
    if isinstance(expected, float) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        if math.isnan(expected) and math.isnan(float(actual)):
            return True
        return expected == actual
    if type(expected) is bool or type(actual) is bool:
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, tuple) and isinstance(actual, tuple):
        return len(expected) == len(actual) and all(
            _stored_equal(left, right) for left, right in zip(expected, actual, strict=True)
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _stored_equal(left, right) for left, right in zip(expected, actual, strict=True)
        )
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return expected.keys() == actual.keys() and all(
            _stored_equal(expected[key], actual[key]) for key in expected
        )
    return type(expected) is type(actual) and bool(expected == actual)


def _decode(annotation: Any, value: Any) -> Any:
    return _decoder(annotation)(value)


# Decoders by annotation object: id -> (annotation, decoder). Keyed by identity, not equality: typing's equality
# ignores the order of Union and Literal arguments, while decoding tries union members in their declared order (the
# first match wins and failures are reported in that order). Each entry keeps its annotation alive, so an id is never
# reused while its entry exists. The annotations reaching here are those of _record_layout's cached hints and their
# arguments: a fixed set per process.
_DECODERS: dict[int, tuple[Any, Callable[[Any], Any]]] = {}


def _decoder(annotation: Any) -> Callable[[Any], Any]:
    """The decoding function of one annotation, built once: an annotation's structure never changes, and inspecting
    it for every value (typing reflection per element) dominated loading records of many small items. Checks, their
    order and their errors are those of decoding the value against the annotation directly."""
    entry = _DECODERS.get(id(annotation))
    if entry is None or entry[0] is not annotation:
        entry = _DECODERS[id(annotation)] = (annotation, _build_decoder(annotation))
    return entry[1]


def _array_dtype_category(scalar: type[np.generic]) -> type[np.generic]:
    for category in (np.bool_, np.integer, np.floating, np.str_, np.bytes_):
        if issubclass(scalar, category):
            return category
    return scalar


def _build_decoder(annotation: Any) -> Callable[[Any], Any]:
    origin, args = get_origin(annotation), get_args(annotation)
    if annotation is Any:
        return _freeze_immutable
    if origin in (Union, types.UnionType):
        optional = type(None) in args
        choices = [arg for arg in args if arg is not type(None)]

        def decode_union(value: Any) -> Any:
            if value is None and optional:
                return None
            failures = []
            for choice in choices:
                try:
                    return _decoder(choice)(value)
                except (InputError, TypeError, ValueError) as error:
                    failures.append(str(error))
            raise InputError(f"payload value matches no union member: {'; '.join(failures)}")

        return decode_union
    if annotation is type(None):

        def decode_none(value: Any) -> None:
            if value is not None:
                raise InputError("expected None")
            return None

        return decode_none
    if isinstance(annotation, type) and is_dataclass(annotation):

        def decode_record(value: Any) -> Any:
            if not isinstance(value, Mapping):
                raise InputError(f"{annotation.__name__} needs a mapping")
            return from_payload(annotation, value)

        return decode_record
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        is_int_enum = issubclass(annotation, int)

        def decode_enum(value: Any) -> Any:
            if is_int_enum and isinstance(value, bool):
                raise InputError(f"expected {annotation.__name__}, got bool")
            try:
                return annotation(value)
            except (TypeError, ValueError) as error:
                raise InputError(f"invalid {annotation.__name__} value {value!r}") from error

        return decode_enum
    if annotation in (np.ndarray, NDArray) or origin in (np.ndarray, NDArray):
        expected_scalar: type[np.generic] | None = None
        if origin is NDArray and len(args) == 1 and isinstance(args[0], type) and issubclass(args[0], np.generic):
            expected_scalar = args[0]
        elif origin is np.ndarray and len(args) == 2 and get_origin(args[1]) is np.dtype:
            dtype_args = get_args(args[1])
            if dtype_args and isinstance(dtype_args[0], type) and issubclass(dtype_args[0], np.generic):
                expected_scalar = dtype_args[0]

        expected_category = None if expected_scalar is None else _array_dtype_category(expected_scalar)

        def decode_array(value: Any) -> np.ndarray:
            if not isinstance(value, np.ndarray):
                raise InputError("array field needs an ndarray payload")
            if expected_category is not None and not issubclass(value.dtype.type, expected_category):
                assert expected_scalar is not None
                raise InputError(
                    f"array field needs dtype {expected_scalar.__name__} ({expected_category.__name__}), got {value.dtype}"
                )
            return _readonly(value)

        return decode_array
    if origin in (tuple, list) or annotation in (tuple, list):
        kind = origin or annotation
        build = tuple if kind is tuple else list
        if annotation in (tuple, list):
            items: Any = None
        elif kind is tuple and (not args or args == ((),)):
            items = ()
        elif kind is tuple and args[-1] is not Ellipsis:
            items = tuple(args)
        else:
            items = args[0] if args else None

        def decode_sequence(value: Any) -> Any:
            if not isinstance(value, (tuple, list)):
                raise InputError("sequence field needs a sequence payload")
            if items is None:
                if kind is tuple:
                    return tuple(_freeze_immutable(item) for item in value)
                return [_readonly(item) for item in value]
            if isinstance(items, tuple):
                if len(value) != len(items):
                    raise InputError(f"tuple has {len(value)} items, expected {len(items)}")
                return build([_decoder(typ)(item) for typ, item in zip(items, value, strict=True)])
            decode_item = _decoder(items)
            return build([decode_item(item) for item in value])

        return decode_sequence
    if origin in (dict, Mapping) or annotation in (dict, Mapping):
        key_type = args[0] if len(args) >= 1 else str
        item_type = args[1] if len(args) >= 2 else Any
        wrap = _FrozenDict if (origin or annotation) is Mapping else dict
        decode_item = _decoder(item_type)
        if key_type is int:

            def decode_int_mapping(value: Any) -> Mapping[int, Any]:
                if not isinstance(value, Mapping):
                    raise InputError("mapping field needs a mapping payload")
                result = {}
                for key, item in value.items():
                    if type(key) is int:
                        parsed_key = key
                    elif isinstance(key, str):
                        try:
                            parsed_key = int(key)
                        except ValueError as error:
                            raise InputError(f"integer-keyed mapping needs integer keys, got {key!r}") from error
                        if str(parsed_key) != key:
                            raise InputError(f"integer-keyed mapping needs canonical integer keys, got {key!r}")
                    else:
                        raise InputError(f"integer-keyed mapping needs integer keys, got {type(key).__name__}")
                    result[parsed_key] = decode_item(item)
                return wrap(result)

            return decode_int_mapping

        def decode_mapping(value: Any) -> Mapping[str, Any]:
            if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
                raise InputError("mapping field needs string keys")
            return wrap({key: decode_item(item) for key, item in value.items()})

        return decode_mapping
    if origin is Literal:
        allowed = tuple((type(arg), arg) for arg in args)

        def decode_literal(value: Any) -> Any:
            if not any(type(value) is arg_type and value == arg for arg_type, arg in allowed):
                raise InputError(f"{value!r} is not in {args}")
            return value

        return decode_literal
    if annotation in (str, int, float, bool, bytes):

        def decode_scalar(value: Any) -> Any:
            # Python's float annotation accepts integers. Preserve their exact stored
            # representation; converting a large integer to float would lose bits.
            if annotation is float and type(value) is int:
                return value
            if type(value) is not annotation:
                raise InputError(f"expected {annotation.__name__}, got {type(value).__name__}")
            return value

        return decode_scalar

    def no_decoder(value: Any) -> Any:
        raise InputError(f"no payload decoder for annotation {annotation!r}")

    return no_decoder


@functools.cache
def _record_layout(cls: type) -> tuple[dict[str, Any], frozenset[str], dict[str, Any]]:
    """A record class's fields by name, its stored field names and its resolved annotations, once per class (classes do
    not change; resolving annotations for every record dominated decoding thousands of small records)."""
    declared = {item.name: item for item in fields(cls)}
    stored = frozenset(name for name, item in declared.items() if item.metadata.get("stored", True))
    return declared, stored, get_type_hints(cls)


def _field_decoder(annotation: Any, storage_dtype: np.dtype | None) -> Callable[[Any], Any]:
    decode = _decoder(annotation)
    if storage_dtype is None:
        return decode
    expected_scalar = _expected_array_scalar(annotation)
    if expected_scalar is None:
        return decode
    target_dtype = np.dtype(expected_scalar)

    def decode_restored(value: Any) -> Any:
        result = decode(value)
        if isinstance(result, np.ndarray) and result.dtype != target_dtype:
            if np.issubdtype(result.dtype, np.integer) and np.issubdtype(target_dtype, np.integer) and result.size:
                info = np.iinfo(target_dtype)
                lo = int(result.min())
                hi = int(result.max())
                if lo < info.min or hi > info.max:
                    raise InputError(
                        f"integer array values [{lo}, {hi}] out of range for {target_dtype}"
                    )
            result = np.ascontiguousarray(result, dtype=target_dtype)
            result.flags.writeable = False
        return result

    return decode_restored


@functools.cache
def _from_payload_layout(
    cls: type,
) -> tuple[
    frozenset[str],
    bool,
    Any,
    tuple[tuple[str, Callable[[Any], Any]], ...],
    tuple[tuple[str, Callable[[Any], Any]], ...],
    frozenset[str],
]:
    declared, stored, hints = _record_layout(cls)
    has_schema = "schema" in stored
    schema_version = declared["schema"].default if has_schema else MISSING
    init_decoders = tuple(
        (name, _field_decoder(hints[name], declared[name].metadata.get("storage_dtype")))
        for name in stored
        if declared[name].init
    )
    post_decoders = tuple(
        (name, _field_decoder(hints[name], declared[name].metadata.get("storage_dtype")))
        for name in stored
        if not declared[name].init
    )
    derived_names = frozenset(
        name for name, item in declared.items() if not item.metadata.get("stored", True) and item.init
    )
    return stored, has_schema, schema_version, init_decoders, post_decoders, derived_names


def from_payload(cls: type[T], payload: Mapping[str, Any], *, derived: Mapping[str, Any] | None = None) -> T:
    """Restore a record from exactly its stored fields and optional adapter-derived fields.

    Checks schema and rejects missing, unknown or persisted derived fields. Nested
    records and tuples follow annotations; arrays are read-only. No I/O or mutation.
    """
    if not is_dataclass(cls) or getattr(cls, "__payload_view__", False):
        raise InputError(f"{cls.__name__} is not a stored dataclass record")
    if getattr(cls, "__payload_custom__", False) or getattr(cls, "__payload_custom_decode__", False):
        raise InputError(f"{cls.__name__} requires its explicit payload codec")
    stored, has_schema, schema_version, init_decoders, post_decoders, derived_names = _from_payload_layout(cls)
    if has_schema:
        if schema_version is MISSING:
            raise InputError(f"{cls.__name__}.schema must declare a version default")
        require_schema(payload, schema_version)
    if payload.keys() != stored:
        missing, unknown = stored - payload.keys(), payload.keys() - stored
        raise InputError(f"{cls.__name__} payload fields: missing {sorted(missing)}, unknown {sorted(unknown)}")
    if derived:
        invalid = derived.keys() - derived_names
        if invalid:
            raise InputError(f"{cls.__name__} unknown derived fields {sorted(invalid)}")
    values = {name: decode(payload[name]) for name, decode in init_decoders}
    if derived:
        for name, value in derived.items():
            values[name] = _readonly(value)
    record = cls(**values)
    for name, decode in post_decoders:
        actual = decode(payload[name])
        expected = getattr(record, name)
        if not _stored_equal(expected, actual):
            raise InputError(f"{cls.__name__}.{name} disagrees with its reconstructed value")
    return record
