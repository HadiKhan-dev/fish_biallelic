"""Shared frozen-parameter validation helpers and immutable state-metadata templates.

Stage parameter modules keep literal ``dataclasses.field(default=..., metadata={...})`` calls
and top-level ``UPPER_CASE`` bindings because ``docs/generate_references.py`` extracts the
parameter catalog directly from AST. Public names here stay lowercase with no classes so that
catalog emits zero entries for this leaf module; only the standard library and ``core.errors``
are imported.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

from .errors import SettingsError

__all__ = [
    "is_finite_real", "is_int_value", "require_bounds", "require_choice", "require_int",
    "require_nonneg", "require_positive", "state_bool", "state_float", "state_int", "state_meta",
]


def state_meta(dtype: str, *, role: str = "state", axes: tuple[str, ...] = (), stored: bool = True) -> dict[str, Any]:
    """Return the standard scalar/array parameter metadata prefix for ``field(metadata=...)``."""
    return {"role": role, "axes": axes, "dtype": dtype, "stored": stored}


state_float: MappingProxyType[str, Any] = MappingProxyType(state_meta("float64"))
state_int: MappingProxyType[str, Any] = MappingProxyType(state_meta("int64"))
state_bool: MappingProxyType[str, Any] = MappingProxyType(state_meta("bool"))


def _is_bool(value: object) -> bool:
    cls = type(value)
    return isinstance(value, bool) or (cls.__module__ == "numpy" and cls.__name__ in ("bool", "bool_"))


def is_finite_real(value: object) -> bool:
    """Return True for finite non-boolean real scalars (Python and NumPy)."""
    if _is_bool(value) or not isinstance(value, Real):
        return False
    if isinstance(value, Integral):
        return True
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def is_int_value(value: object, *, exact: bool = False) -> bool:
    """Return True for non-boolean integer values (or integral finite reals when ``exact=False``)."""
    if exact:
        return isinstance(value, Integral) and not _is_bool(value)
    if not is_finite_real(value):
        return False
    num: Any = value
    return bool(int(num) == num)


def require_positive(value: object, name: str, *, error: type[ValueError] = SettingsError) -> None:
    """Require a finite non-boolean real scalar strictly greater than zero."""
    num: Any = value
    if not is_finite_real(value) or not (num > 0):
        raise error(f"{name} must be finite and positive; got {value!r}")


def require_nonneg(value: object, name: str, *, error: type[ValueError] = SettingsError) -> None:
    """Require a finite non-boolean real scalar greater than or equal to zero."""
    num: Any = value
    if not is_finite_real(value) or not (num >= 0):
        raise error(f"{name} must be finite and nonnegative; got {value!r}")


def require_bounds(
    value: object,
    name: str,
    *,
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
    error: type[ValueError] = SettingsError,
) -> None:
    """Require a finite non-boolean real scalar within the specified optional bounds."""
    if not is_finite_real(value):
        raise error(f"{name} must be finite; got {value!r}")
    num: Any = value
    if low is not None and not (num >= low if low_inclusive else num > low):
        raise error(f"{name} must be {'>=' if low_inclusive else '>'} {low}; got {value!r}")
    if high is not None and not (num <= high if high_inclusive else num < high):
        raise error(f"{name} must be {'<=' if high_inclusive else '<'} {high}; got {value!r}")


def require_int(
    value: object,
    name: str,
    *,
    low: int | None = None,
    high: int | None = None,
    exact: bool = False,
    error: type[ValueError] = SettingsError,
) -> None:
    """Require a non-boolean integer scalar within optional inclusive ``[low, high]`` bounds."""
    if not is_int_value(value, exact=exact):
        raise error(f"{name} must be an integer; got {value!r}")
    num: Any = value
    iv = int(num)
    if low is not None and iv < low:
        raise error(f"{name} must be >= {low}; got {value!r}")
    if high is not None and iv > high:
        raise error(f"{name} must be <= {high}; got {value!r}")


def require_choice(
    value: object,
    name: str,
    choices: Collection[Any],
    *,
    error: type[ValueError] = SettingsError,
) -> None:
    """Require ``value`` to be in ``choices``, rejecting booleans unless a boolean is listed."""
    if (_is_bool(value) and not any(_is_bool(c) for c in choices)) or value not in choices:
        raise error(f"{name} must be one of {tuple(choices)!r}; got {value!r}")
