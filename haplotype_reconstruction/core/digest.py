"""Give parameters and arrays one canonical content identity (ENG-06).

Canonical JSON and dtype/shape/C-order array bytes define the content encoding.
These are content and resume keys, not a cryptographic trust boundary. Arrays are
explicitly digested rather than silently expanded into JSON.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import PurePath

__all__ = ["canonical_json", "jsonable", "json_digest", "array_digest"]


def canonical_json(value) -> str:
    """The canonical JSON text of a JSON-compatible value (sorted keys, no spaces, no NaN)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def jsonable(value):
    """Plain JSON data for a config-like value.

    Dataclasses become dicts of their fields, Enums their values, tuples/lists lists, sets sorted lists, paths
    strings, NumPy scalars Python scalars. Arrays are rejected (digest them with array_digest), as are NaN and
    infinite floats (they have no canonical JSON form).
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: jsonable(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return jsonable(value.value)
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if isinstance(key, enum.Enum):
                key = key.value
            if not isinstance(key, (str, int, bool)):
                raise TypeError(f"identity mapping keys must be strings or integers, not {type(key).__name__}")
            name = str(key)
            if name in result:
                raise ValueError(f"identity mapping key collision on {name!r}")
            result[name] = jsonable(item)
        return result
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((jsonable(item) for item in value), key=canonical_json)
    if isinstance(value, PurePath):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("identity values must be finite numbers")
        return value
    if type(value).__module__ == "numpy":
        if getattr(value, "ndim", 0):
            raise TypeError("arrays have no identity form; digest them with array_digest")
        return jsonable(value.item())
    raise TypeError(f"no identity form for {type(value).__name__}")


def json_digest(value) -> str:
    """SHA-256 (hex) of the canonical JSON of ``jsonable(value)``."""
    return hashlib.sha256(canonical_json(jsonable(value)).encode()).hexdigest()


def array_digest(array) -> str:
    """SHA-256 (hex) of an array's dtype, shape and C-order bytes."""
    import numpy as np

    arr = np.asarray(array)
    dtype = arr.dtype
    if dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None or dtype.metadata is not None:
        raise TypeError(f"array_digest requires a plain array dtype, not {dtype!r}")
    digest = hashlib.sha256()
    digest.update(dtype.str.encode() + b"\0" + repr(arr.shape).encode() + b"\0")
    if arr.size == 0:  # an empty array (e.g. an empty M2 panel) has no bytes to add
        return digest.hexdigest()
    if arr.ndim == 0:
        digest.update(arr.tobytes())
    elif arr.flags.c_contiguous:
        digest.update(memoryview(arr).cast("B"))
    elif arr.ndim >= 2:
        row_bytes = math.prod(arr.shape[1:]) * dtype.itemsize
        step = max(1, (4 << 20) // max(1, row_bytes))
        for start in range(0, arr.shape[0], step):
            chunk = np.ascontiguousarray(arr[start : start + step])
            digest.update(memoryview(chunk).cast("B"))
    else:
        step = max(1, (4 << 20) // max(1, dtype.itemsize))
        for start in range(0, arr.shape[0], step):
            chunk = np.ascontiguousarray(arr[start : start + step])
            digest.update(memoryview(chunk).cast("B"))
    return digest.hexdigest()
