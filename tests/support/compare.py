"""Structural comparison of two runs' products: discrete content exactly, floating content within a tolerance.

Runs of the same design that differ only in how they were executed (scattered, resumed, fewer cores, serial) must
make the same decisions (AGENTS 2.3): every integer, boolean, string and shape agrees exactly, and floating values
agree within ``rtol``/``atol`` (well above last-bit drift from another reduction order, far below any meaningful
scale). A mismatch is reported with its path inside the product and the first differing index.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection, Mapping

import numpy as np

# Execution-only differences (reduction order, worker count) move floating values by a few ulps; iterative fits can
# carry that to ~1e-9 relative. 1e-6 relative stays far below any decision scale of the pipeline's probabilities and
# rates while tolerating that drift.
RTOL = 1e-6
ATOL = 1e-9


# Execution-only diagnostic metadata (depends on --cores / wall clock, never on scientific outputs).
_EXECUTION_DIAGNOSTIC_FIELDS = frozenset({"worker_count", "elapsed_seconds", "wall_seconds", "cpu_seconds"})


def differences(left, right, path="", *, rtol=RTOL, atol=ATOL, limit=20, ignore_keys: Collection[str] = ()):
    """List of human-readable differences between two product values (empty when equivalent)."""
    out = []
    ignored = frozenset(ignore_keys)
    _walk(left, right, path or "product", out, rtol, atol, limit, ignored)
    return out


def _walk(left, right, path, out, rtol, atol, limit, ignore_keys):
    if len(out) >= limit:
        return
    if dataclasses.is_dataclass(left) and not isinstance(left, type):
        if type(left) is not type(right):
            out.append(f"{path}: type {type(left).__name__} != {type(right).__name__}")
            return
        for field in dataclasses.fields(left):
            if field.metadata.get("role") == "diagnostic" and field.name in _EXECUTION_DIAGNOSTIC_FIELDS:
                continue
            _walk(getattr(left, field.name), getattr(right, field.name), f"{path}.{field.name}", out, rtol, atol,
                  limit, ignore_keys)
        return
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        _arrays(np.asarray(left), np.asarray(right), path, out, rtol, atol, limit, ignore_keys)
        return
    if isinstance(left, Mapping):
        if not isinstance(right, Mapping):
            out.append(f"{path}: type {type(left).__name__} != {type(right).__name__}")
            return
        left_keys = set(left) - ignore_keys
        right_keys = set(right) - ignore_keys
        if left_keys != right_keys:
            out.append(f"{path}: keys differ ({sorted(map(str, left_keys ^ right_keys))[:10]})")
            return
        for key in left:
            if key in ignore_keys:
                continue
            _walk(left[key], right[key], f"{path}[{key!r}]", out, rtol, atol, limit, ignore_keys)
        return
    if isinstance(left, (list, tuple)):
        if not isinstance(right, (list, tuple)) or len(left) != len(right):
            out.append(f"{path}: length {len(left)} != {len(right) if isinstance(right, (list, tuple)) else '-'}")
            return
        for index, (a, b) in enumerate(zip(left, right)):
            _walk(a, b, f"{path}[{index}]", out, rtol, atol, limit, ignore_keys)
        return
    if isinstance(left, (float, np.floating)) and isinstance(right, (float, np.floating)):
        a, b = float(left), float(right)
        if not (math.isclose(a, b, rel_tol=rtol, abs_tol=atol) or (math.isnan(a) and math.isnan(b))):
            out.append(f"{path}: {left!r} != {right!r}")
        return
    if left != right:
        out.append(f"{path}: {left!r} != {right!r}")


def _arrays(left, right, path, out, rtol, atol, limit, ignore_keys):
    if left.shape != right.shape:
        out.append(f"{path}: shape {left.shape} != {right.shape}")
        return
    if left.dtype.kind in "fc" or right.dtype.kind in "fc":
        if left.dtype.kind not in "fciub" or right.dtype.kind not in "fciub":
            out.append(f"{path}: dtype {left.dtype} != {right.dtype}")
            return
        close = np.isclose(left, right, rtol=rtol, atol=atol, equal_nan=True)
        if not close.all():
            index = np.unravel_index(np.argmin(close), close.shape)
            out.append(f"{path}: {int((~close).sum())} of {close.size} values differ; first at {index}: "
                       f"{left[index]!r} != {right[index]!r}")
        return
    if left.dtype.kind == "O" or right.dtype.kind == "O":
        for index in np.ndindex(left.shape):
            if len(out) >= limit:
                return
            _walk(left[index], right[index], f"{path}{list(index)}", out, rtol, atol, limit, ignore_keys)
        return
    equal = left == right
    if not np.all(equal):
        equal = np.asarray(equal)
        index = np.unravel_index(np.argmin(equal), equal.shape) if equal.shape else ()
        out.append(f"{path}: {int((~equal).sum()) if equal.shape else 1} values differ; first at {index}: "
                   f"{left[index]!r} != {right[index]!r}")
