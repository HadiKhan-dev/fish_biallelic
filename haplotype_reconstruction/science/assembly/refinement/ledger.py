"""Keep completed fits and branch-local count choices with explicit lifetimes.

Owns mutable in-component search state, never persistence or scientific ordering.
Method: docs/methods/founder_refinement.md#count-continuation.
Shared caches retain exact values for the immutable component. Fit scores are
consumed on read by SweepEngine; each continuation has fresh selection state.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.assembly import Fit
from haplotype_reconstruction.core.sizes import shallow_bytes

from .parameters import SCORE_LEDGER_BYTES, SCORE_LEDGER_ENTRIES, SCORE_LEDGER_ENTRY_OVERHEAD

PanelKey = tuple[tuple[int, ...], ...]
FitToken = tuple[str, PanelKey] | tuple[str, PanelKey, int]

__all__ = ["FitLedger", "PanelKey", "FitToken", "panel_digest"]


def panel_digest(key: PanelKey | NDArray[np.int64] | bytes) -> bytes:
    """Compact 256-bit canonical BLAKE2b digest of a panel or ``PanelKey`` (32 bytes vs multi-MiB tuple).

    Accepts an already-computed ``bytes`` digest (returned unchanged), a 2-D ``ndarray`` (rows ordered
    lexicographically before hashing to match ``orders.panel_key``), or a ``PanelKey`` nested tuple.
    """
    if isinstance(key, bytes):
        return key
    h = hashlib.blake2b(digest_size=32)
    if isinstance(key, np.ndarray):
        arr = np.ascontiguousarray(key, dtype=np.int64)
        if arr.ndim == 2 and arr.shape[0] > 1:
            if arr.shape[1] > 0:
                order = np.lexsort(tuple(arr[:, col] for col in range(arr.shape[1] - 1, -1, -1)))
                arr = np.ascontiguousarray(arr[order], dtype=np.int64)
        n_rows = int(arr.shape[0]) if arr.ndim >= 1 else 0
        n_cols = int(arr.shape[1]) if arr.ndim == 2 and n_rows > 0 else 0
        arr_le = arr.astype("<i8", copy=False)
        prefix = f"1d:{n_rows}:" if arr.ndim == 1 else f"{n_rows}:{n_cols}:"
        h.update(prefix.encode("ascii"))
        h.update(memoryview(arr_le))
        return h.digest()
    n_rows = len(key)
    if n_rows == 0:
        h.update(b"0:0:")
        return h.digest()
    if n_rows > 1 and any(key[i] > key[i + 1] for i in range(n_rows - 1)):
        key = tuple(sorted(key))
    first_len = len(key[0])
    if all(len(row) == first_len for row in key):
        arr_le = np.asarray(key, dtype="<i8")
        h.update(f"{n_rows}:{first_len}:".encode("ascii"))
        h.update(memoryview(arr_le))
        return h.digest()
    h.update(f"rag:{n_rows}:".encode("ascii"))
    for row in key:
        arr_le = np.asarray(row, dtype="<i8")
        h.update(f"{arr_le.size},".encode("ascii"))
        h.update(memoryview(arr_le))
    return h.digest()


class _DigestDict(dict[bytes, NDArray[np.float64]]):
    """dict storing 32-byte ``panel_digest`` keys while transparently accepting ``PanelKey`` or ``bytes`` lookups."""

    def __getitem__(self, key: Any) -> NDArray[np.float64]:
        return super().__getitem__(panel_digest(key))

    def __setitem__(self, key: Any, value: NDArray[np.float64]) -> None:
        super().__setitem__(panel_digest(key), value)

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(panel_digest(key))

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, (bytes, tuple, np.ndarray)):
            return False
        return super().__contains__(panel_digest(key))

    def get(self, key: Any, default: Any = None) -> Any:
        return super().get(panel_digest(key), default)

    def pop(self, key: Any, *args: Any) -> Any:
        return super().pop(panel_digest(key), *args)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        return super().setdefault(panel_digest(key), default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        if args:
            other = args[0]
            for k, v in (other.items() if hasattr(other, "items") else other):
                super().__setitem__(panel_digest(k), v)
        for k, v in kwargs.items():
            super().__setitem__(panel_digest(k), v)

    def copy(self) -> _DigestDict:
        out = _DigestDict()
        dict.update(out, self)
        return out

    def __ior__(self, other: Any) -> _DigestDict:
        self.update(other)
        return self

    def __or__(self, other: Any) -> _DigestDict:
        out = self.copy()
        out.update(other)
        return out

    @classmethod
    def fromkeys(cls, iterable: Any, value: Any = None) -> _DigestDict:
        out = cls()
        for k in iterable:
            dict.__setitem__(out, panel_digest(k), value)
        return out

    @staticmethod
    def _values_equal(left: Any, right: Any) -> bool:
        if left is right:
            return True
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            return (
                isinstance(left, np.ndarray)
                and isinstance(right, np.ndarray)
                and left.shape == right.shape
                and bool(np.array_equal(left, right))
            )
        return bool(left == right)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, dict):
            return NotImplemented
        if len(other) != len(self):
            return False
        if isinstance(other, _DigestDict):
            for dk, sv in dict.items(self):
                if not dict.__contains__(other, dk):
                    return False
                if not self._values_equal(sv, dict.__getitem__(other, dk)):
                    return False
            return True
        seen: set[bytes] = set()
        for k, v in other.items():
            if not isinstance(k, (bytes, tuple, np.ndarray)):
                return False
            try:
                dk = panel_digest(k)
            except (TypeError, ValueError):
                return False
            if dk in seen or not dict.__contains__(self, dk):
                return False
            if not self._values_equal(dict.__getitem__(self, dk), v):
                return False
            seen.add(dk)
        return True

    def __ne__(self, other: object) -> bool:
        eq = self.__eq__(other)
        return NotImplemented if eq is NotImplemented else not eq


def _fit_token_key(token: Any) -> Any:
    """Replace a ``FitToken``'s ``PanelKey`` element with its 32-byte ``panel_digest`` (preserving tuple arity)."""
    if (
        isinstance(token, tuple)
        and len(token) >= 2
        and isinstance(token[0], str)
        and isinstance(token[1], (bytes, tuple, np.ndarray))
    ):
        try:
            digest = panel_digest(token[1])
        except (TypeError, ValueError):
            return token
        if len(token) == 2:
            return (token[0], digest)
        return (token[0], digest, *token[2:])
    return token


def _pack_panel_row(row: tuple[Any, ...]) -> tuple[bytes, NDArray[Any]] | None:
    """Return ``(32-byte digest, read-only minimal signed-int 1-D ndarray)`` for an int64-compatible row."""
    if len(row) == 0:
        packed = np.empty(0, dtype=np.int8)
        packed.setflags(write=False)
        return panel_digest(packed), packed
    raw = np.asarray(row)
    if raw.ndim != 1:
        return None
    if raw.dtype.kind == "i":
        lo = int(raw.min())
        hi = int(raw.max())
    elif raw.dtype.kind == "u":
        hi = int(raw.max())
        if hi > (1 << 63) - 1:
            return None
        lo = int(raw.min())
    else:
        return None
    arr64 = np.ascontiguousarray(raw, dtype=np.int64)
    digest = panel_digest(arr64)
    if -128 <= lo and hi <= 127:
        packed = np.ascontiguousarray(arr64, dtype=np.int8)
    elif -32768 <= lo and hi <= 32767:
        packed = np.ascontiguousarray(arr64, dtype=np.int16)
    elif -(1 << 31) <= lo and hi <= (1 << 31) - 1:
        packed = np.ascontiguousarray(arr64, dtype=np.int32)
    else:
        packed = np.array(arr64, dtype=np.int64, copy=True)
    packed.setflags(write=False)
    return digest, packed


def _encode_panel_rows(panel: Any) -> tuple[bytes, list[tuple[bytes, NDArray[Any]]]] | None:
    """Return ``(order-preserving 32-byte digest, [(row_digest, packed_row), ...])`` for a ``PanelKey``."""
    if not isinstance(panel, tuple):
        return None
    row_items: list[tuple[bytes, NDArray[Any]]] = []
    for row in panel:
        if not isinstance(row, tuple):
            return None
        packed = _pack_panel_row(row)
        if packed is None:
            return None
        row_items.append(packed)
    h = hashlib.blake2b(digest_size=32)
    h.update(f"ord:{len(row_items)}:".encode("ascii"))
    for rd, _ in row_items:
        h.update(rd)
    return h.digest(), row_items


class _InternedPanel:
    """Lightweight 32-byte digest handle referencing a row-interned ``PanelKey`` in a ``_PanelPool``."""

    __slots__ = ("digest",)

    def __init__(self, digest: bytes) -> None:
        self.digest = digest

    def __hash__(self) -> int:
        return hash(self.digest)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _InternedPanel):
            return self.digest == other.digest
        return NotImplemented


class _PanelPool:
    """Thread-safe row-interned compact store for ``PanelKey`` values shared across ``FitLedger`` branches.

    Deduplicates individual founder rows as read-only minimal-width signed-int 1-D arrays (matching
    ``work_limit.WindowWorkState``) and materializes exact nested Python ``int`` tuples on read.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._panels: dict[bytes, tuple[bytes, ...]] = {}
        self._rows: dict[bytes, NDArray[Any]] = {}

    def encode_panel(self, value: Any) -> Any:
        if isinstance(value, _InternedPanel) or not isinstance(value, tuple):
            return value
        encoded = _encode_panel_rows(value)
        if encoded is None:
            return value
        p_digest, row_items = encoded
        with self._lock:
            if p_digest not in self._panels:
                rds: list[bytes] = []
                for rd, packed in row_items:
                    if rd not in self._rows:
                        self._rows[rd] = packed
                    rds.append(rd)
                self._panels[p_digest] = tuple(rds)
        return _InternedPanel(p_digest)

    def decode_panel(self, value: Any) -> Any:
        if not isinstance(value, _InternedPanel):
            return value
        with self._lock:
            rds = self._panels[value.digest]
            rows = [self._rows[rd] for rd in rds]
        return tuple(tuple(r.tolist()) for r in rows)

    def encode_token(self, token: Any) -> Any:
        if (
            isinstance(token, tuple)
            and len(token) >= 2
            and isinstance(token[0], str)
            and isinstance(token[1], tuple)
        ):
            enc = self.encode_panel(token[1])
            if enc is not token[1]:
                return (token[0], enc) if len(token) == 2 else (token[0], enc, *token[2:])
        return token

    def decode_token(self, token: Any) -> Any:
        if isinstance(token, tuple) and len(token) >= 2 and isinstance(token[1], _InternedPanel):
            dec = self.decode_panel(token[1])
            return (token[0], dec) if len(token) == 2 else (token[0], dec, *token[2:])
        return token

    def panel_equals_stored(self, stored: Any, raw: Any) -> bool:
        if stored is raw:
            return True
        if isinstance(stored, _InternedPanel):
            if isinstance(raw, _InternedPanel):
                return stored.digest == raw.digest
            if isinstance(raw, tuple):
                enc = _encode_panel_rows(raw)
                if enc is not None:
                    return enc[0] == stored.digest
                return bool(self.decode_panel(stored) == raw)
            return False
        if isinstance(raw, _InternedPanel):
            return self.panel_equals_stored(raw, stored)
        return _DigestDict._values_equal(stored, raw)

    def token_equals_stored(self, stored: Any, raw: Any) -> bool:
        if stored is raw:
            return True
        if (
            isinstance(stored, tuple)
            and isinstance(raw, tuple)
            and len(stored) == len(raw)
            and len(stored) >= 2
            and isinstance(stored[1], _InternedPanel)
        ):
            if stored[0] != raw[0] or stored[2:] != raw[2:]:
                return False
            return self.panel_equals_stored(stored[1], raw[1])
        return _DigestDict._values_equal(self.decode_token(stored), raw)


class _FitTokenDict(dict[Any, Any]):
    """dict keyed by ``(label, 32-byte panel_digest, ...)`` accepting raw or digested ``FitToken`` lookups.

    Prevents ``FitLedger.fits`` and sibling ``FitToken``-keyed dicts from pinning multi-MiB nested
    ``PanelKey`` tuples across fits and branches while staying fully compatible with callers/tests.
    When ``value_pool`` is provided, ``PanelKey`` values are also row-interned and materialized on read.
    """

    def __init__(self, *args: Any, value_pool: _PanelPool | None = None, **kwargs: Any) -> None:
        super().__init__()
        self._value_pool = value_pool
        if args or kwargs:
            self.update(*args, **kwargs)

    def _enc_v(self, value: Any) -> Any:
        return value if self._value_pool is None else self._value_pool.encode_panel(value)

    def _dec_v(self, value: Any) -> Any:
        return value if self._value_pool is None else self._value_pool.decode_panel(value)

    def _stored_eq(self, left: Any, right: Any, other_pool: _PanelPool | None = None) -> bool:
        if self._value_pool is not None:
            return self._value_pool.panel_equals_stored(left, right)
        if other_pool is not None:
            return other_pool.panel_equals_stored(right, left)
        return _DigestDict._values_equal(left, right)

    def __getitem__(self, key: Any) -> Any:
        return self._dec_v(super().__getitem__(_fit_token_key(key)))

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(_fit_token_key(key), self._enc_v(value))

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(_fit_token_key(key))

    def __contains__(self, key: object) -> bool:
        try:
            return super().__contains__(_fit_token_key(key))
        except TypeError:
            return False

    def get(self, key: Any, default: Any = None) -> Any:
        dk = _fit_token_key(key)
        if not dict.__contains__(self, dk):
            return default
        return self._dec_v(dict.__getitem__(self, dk))

    def pop(self, key: Any, *args: Any) -> Any:
        if len(args) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(args)}")
        dk = _fit_token_key(key)
        if dict.__contains__(self, dk):
            return self._dec_v(dict.pop(self, dk))
        if args:
            return args[0]
        raise KeyError(key)

    def popitem(self) -> tuple[Any, Any]:
        k, v = super().popitem()
        return k, self._dec_v(v)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        dk = _fit_token_key(key)
        if dict.__contains__(self, dk):
            return self._dec_v(dict.__getitem__(self, dk))
        dict.__setitem__(self, dk, self._enc_v(default))
        return default

    def values(self) -> Any:
        if self._value_pool is None:
            return super().values()
        return [self._value_pool.decode_panel(v) for v in dict.values(self)]

    def items(self) -> Any:
        if self._value_pool is None:
            return super().items()
        return [(k, self._value_pool.decode_panel(v)) for k, v in dict.items(self)]

    def update(self, *args: Any, **kwargs: Any) -> None:
        if args:
            other = args[0]
            if isinstance(other, _FitTokenDict) and other._value_pool is self._value_pool:
                for k, v in dict.items(other):
                    super().__setitem__(k, v)
            else:
                for k, v in (other.items() if hasattr(other, "items") else other):
                    super().__setitem__(_fit_token_key(k), self._enc_v(v))
        for k, v in kwargs.items():
            super().__setitem__(_fit_token_key(k), self._enc_v(v))

    def copy(self) -> _FitTokenDict:
        out = _FitTokenDict(value_pool=self._value_pool)
        dict.update(out, self)
        return out

    def __ior__(self, other: Any) -> _FitTokenDict:
        self.update(other)
        return self

    def __or__(self, other: Any) -> _FitTokenDict:
        if not isinstance(other, dict):
            return NotImplemented
        out = self.copy()
        out.update(other)
        return out

    @classmethod
    def fromkeys(cls, iterable: Any, value: Any = None) -> _FitTokenDict:
        out = cls()
        for k in iterable:
            dict.__setitem__(out, _fit_token_key(k), value)
        return out

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, dict):
            return NotImplemented
        if len(other) != len(self):
            return False
        if isinstance(other, _FitTokenDict):
            other_pool = other._value_pool
            for dk, sv in dict.items(self):
                if not dict.__contains__(other, dk):
                    return False
                if not self._stored_eq(sv, dict.__getitem__(other, dk), other_pool):
                    return False
            return True
        seen: set[Any] = set()
        for k, v in other.items():
            dk = _fit_token_key(k)
            if dk in seen or not dict.__contains__(self, dk):
                return False
            if not self._stored_eq(dict.__getitem__(self, dk), v):
                return False
            seen.add(dk)
        return True

    def __ne__(self, other: object) -> bool:
        eq = self.__eq__(other)
        return NotImplemented if eq is NotImplemented else not eq


class _PanelDict(dict[Any, Any]):
    """dict keeping keys unchanged while row-interning ``PanelKey`` (or ``FitToken``) values via ``_PanelPool``."""

    def __init__(self, pool: _PanelPool, *args: Any, tokens: bool = False, **kwargs: Any) -> None:
        super().__init__()
        self._pool = pool
        self._tokens = bool(tokens)
        if args or kwargs:
            self.update(*args, **kwargs)

    def _enc(self, value: Any) -> Any:
        return self._pool.encode_token(value) if self._tokens else self._pool.encode_panel(value)

    def _dec(self, value: Any) -> Any:
        return self._pool.decode_token(value) if self._tokens else self._pool.decode_panel(value)

    def _eq_val(self, stored: Any, raw: Any) -> bool:
        return self._pool.token_equals_stored(stored, raw) if self._tokens else self._pool.panel_equals_stored(stored, raw)

    def __getitem__(self, key: Any) -> Any:
        return self._dec(super().__getitem__(key))

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, self._enc(value))

    def get(self, key: Any, default: Any = None) -> Any:
        if not dict.__contains__(self, key):
            return default
        return self._dec(dict.__getitem__(self, key))

    def pop(self, key: Any, *args: Any) -> Any:
        if len(args) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(args)}")
        if dict.__contains__(self, key):
            return self._dec(dict.pop(self, key))
        if args:
            return args[0]
        raise KeyError(key)

    def popitem(self) -> tuple[Any, Any]:
        k, v = super().popitem()
        return k, self._dec(v)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if dict.__contains__(self, key):
            return self._dec(dict.__getitem__(self, key))
        dict.__setitem__(self, key, self._enc(default))
        return default

    def values(self) -> list[Any]:
        return [self._dec(v) for v in dict.values(self)]

    def items(self) -> list[tuple[Any, Any]]:
        return [(k, self._dec(v)) for k, v in dict.items(self)]

    def update(self, *args: Any, **kwargs: Any) -> None:
        if args:
            other = args[0]
            if isinstance(other, _PanelDict) and other._pool is self._pool and other._tokens == self._tokens:
                for k, v in dict.items(other):
                    super().__setitem__(k, v)
            else:
                for k, v in (other.items() if hasattr(other, "items") else other):
                    super().__setitem__(k, self._enc(v))
        for k, v in kwargs.items():
            super().__setitem__(k, self._enc(v))

    def copy(self) -> _PanelDict:
        out = _PanelDict(self._pool, tokens=self._tokens)
        dict.update(out, self)
        return out

    def __ior__(self, other: Any) -> _PanelDict:
        self.update(other)
        return self

    def __or__(self, other: Any) -> _PanelDict:
        if not isinstance(other, dict):
            return NotImplemented
        out = self.copy()
        out.update(other)
        return out

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, dict):
            return NotImplemented
        if len(other) != len(self):
            return False
        if isinstance(other, _PanelDict) and other._tokens == self._tokens:
            for k, sv in dict.items(self):
                if not dict.__contains__(other, k):
                    return False
                if not self._eq_val(sv, dict.__getitem__(other, k)):
                    return False
            return True
        for k, sv in dict.items(self):
            if k not in other:
                return False
            if not self._eq_val(sv, other[k]):
                return False
        return True

    def __ne__(self, other: object) -> bool:
        eq = self.__eq__(other)
        return NotImplemented if eq is NotImplemented else not eq


class _FitTokenList(list[Any]):
    """list storing row-interned ``FitToken`` entries and materializing exact ``FitToken``s on read."""

    def __init__(self, pool: _PanelPool, iterable: Any = ()) -> None:
        super().__init__()
        self._pool = pool
        if iterable:
            self.extend(iterable)

    def _compact_iter(self) -> Any:
        return list.__iter__(self)

    def append(self, item: Any) -> None:
        super().append(self._pool.encode_token(item))

    def extend(self, iterable: Any) -> None:
        if isinstance(iterable, _FitTokenList) and iterable._pool is self._pool:
            super().extend(list.__iter__(iterable))
            return
        super().extend(self._pool.encode_token(item) for item in iterable)

    def insert(self, index: Any, item: Any) -> None:
        super().insert(index, self._pool.encode_token(item))

    def __iadd__(self, other: Any) -> _FitTokenList:
        self.extend(other)
        return self

    def __setitem__(self, index: Any, value: Any) -> None:
        if isinstance(index, slice):
            super().__setitem__(index, [self._pool.encode_token(v) for v in value])
        else:
            super().__setitem__(index, self._pool.encode_token(value))

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return [self._pool.decode_token(v) for v in super().__getitem__(index)]
        return self._pool.decode_token(super().__getitem__(index))

    def __iter__(self) -> Any:
        decode = self._pool.decode_token
        for item in super().__iter__():
            yield decode(item)

    def __reversed__(self) -> Any:
        decode = self._pool.decode_token
        for item in super().__reversed__():
            yield decode(item)

    def pop(self, index: Any = -1) -> Any:
        return self._pool.decode_token(super().pop(index))

    def __contains__(self, item: object) -> bool:
        eq = self._pool.token_equals_stored
        return any(eq(stored, item) for stored in list.__iter__(self))

    def count(self, item: Any) -> int:
        eq = self._pool.token_equals_stored
        return sum(1 for stored in list.__iter__(self) if eq(stored, item))

    def index(self, item: Any, start: Any = 0, stop: Any = None) -> int:
        n = len(self)
        lo = max(0, n + start if start < 0 else start)
        hi = n if stop is None else min(n, n + stop if stop < 0 else stop)
        eq = self._pool.token_equals_stored
        for i in range(lo, hi):
            if eq(list.__getitem__(self, i), item):
                return i
        raise ValueError(f"{item!r} is not in list")

    def copy(self) -> _FitTokenList:
        out = _FitTokenList(self._pool)
        list.extend(out, list.__iter__(self))
        return out

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, list):
            return NotImplemented
        if len(self) != len(other):
            return False
        eq = self._pool.token_equals_stored
        other_iter = list.__iter__(other) if isinstance(other, _FitTokenList) else iter(other)
        return all(eq(a, b) for a, b in zip(list.__iter__(self), other_iter, strict=True))

    def __ne__(self, other: object) -> bool:
        eq = self.__eq__(other)
        return NotImplemented if eq is NotImplemented else not eq


@dataclass
class _ScoreAdmission:
    """Shared LRU residence accounting for optional scores, separate from fitted ones."""

    entries: int = 0
    used: int = 0
    optional: OrderedDict[bytes, int] = field(default_factory=OrderedDict)
    lock: Any = field(default_factory=threading.Lock)


class FitLedger:
    """Cache ownership for one engine branch; count-pass state resets explicitly."""

    def __init__(self, *, _panel_pool: _PanelPool | None = None) -> None:
        self._panel_pool = _PanelPool() if _panel_pool is None else _panel_pool
        self.fits: dict[Any, tuple[Fit, ...]] = _FitTokenDict()
        self.scores: dict[Any, NDArray[np.float64]] = _DigestDict()
        self._score_admission = _ScoreAdmission()
        self._score_inflight: dict[bytes, threading.Event] = {}
        self.minimum_switches: OrderedDict[bytes, int] = OrderedDict()
        self.death_classes: OrderedDict[tuple[tuple[int, ...], bytes], list[int]] = OrderedDict()
        self._meta_lock = threading.Lock()
        self.invocations: dict[str, PanelKey] = _PanelDict(self._panel_pool)
        self.invocation_tokens: dict[str, FitToken] = _PanelDict(self._panel_pool, tokens=True)
        self.fit_scores: dict[str, NDArray[np.float64]] = {}
        self.chosen_panels: dict[Any, PanelKey] = _FitTokenDict(value_pool=self._panel_pool)
        self.forced_panels: dict[Any, PanelKey] = _FitTokenDict(value_pool=self._panel_pool)
        self.forced_count_choices: dict[str, PanelKey] = _PanelDict(self._panel_pool)
        self.count_families: dict[str, dict[str, Any]] = {}
        self.chosen_count_panels: dict[str, PanelKey] = _PanelDict(self._panel_pool)
        # Fits being computed now (token -> event set when done), shared by every branch with fits and lock.
        self.inflight: dict[Any, threading.Event] = _FitTokenDict()
        self.lock = threading.Lock()
        # Every fit this branch requested, in request order (count_pass._sequential_reuse).
        self.requests: list[FitToken] = _FitTokenList(self._panel_pool)

    def branch(self, choices: dict[FitToken, PanelKey]) -> FitLedger:
        """Share completed results; bind only the new branch's forced fit choices."""
        child = FitLedger(_panel_pool=self._panel_pool)
        child.fits = self.fits
        child.inflight = self.inflight
        child.lock = self.lock
        child.scores = self.scores
        child._score_admission = self._score_admission
        child._score_inflight = self._score_inflight
        child.minimum_switches = self.minimum_switches
        child.death_classes = self.death_classes
        child._meta_lock = self._meta_lock
        child.forced_panels = _FitTokenDict(choices, value_pool=self._panel_pool)
        return child

    def get_death_class(self, token: tuple[tuple[int, ...], bytes]) -> list[int] | None:
        """Thread-safe LRU read of cached canonical death tie-class members."""
        with self._meta_lock:
            members = self.death_classes.get(token)
            if members is not None:
                self.death_classes.move_to_end(token)
                return list(members)
            return None

    def remember_death_class(
        self, token: tuple[tuple[int, ...], bytes], members: list[int], *, max_entries: int = 64
    ) -> list[int]:
        """Thread-safe bounded LRU write of canonical death tie-class members."""
        stored = list(members)
        with self._meta_lock:
            self.death_classes[token] = stored
            self.death_classes.move_to_end(token)
            while len(self.death_classes) > max_entries:
                self.death_classes.popitem(last=False)
        return list(stored)

    def get_minimum_switches(self, key: PanelKey | NDArray[np.int64] | bytes) -> int | None:
        """Thread-safe LRU read of cached exact minimum switch count (keyed by compact 32-byte digest)."""
        dkey = panel_digest(key)
        with self._meta_lock:
            value = self.minimum_switches.get(dkey)
            if value is not None:
                self.minimum_switches.move_to_end(dkey)
            return value

    def remember_minimum_switches(
        self, key: PanelKey | NDArray[np.int64] | bytes, value: int, *, max_entries: int = 4096
    ) -> int:
        """Thread-safe bounded LRU write of exact minimum switch count (keyed by compact 32-byte digest)."""
        dkey = panel_digest(key)
        val = int(value)
        with self._meta_lock:
            self.minimum_switches[dkey] = val
            self.minimum_switches.move_to_end(dkey)
            while len(self.minimum_switches) > max_entries:
                self.minimum_switches.popitem(last=False)
        return val

    def get_score(self, key: PanelKey | NDArray[np.int64] | bytes) -> NDArray[np.float64] | None:
        """Read a cached exact per-sample score vector by compact 32-byte digest (touching optional LRU)."""
        dkey = panel_digest(key)
        admission = self._score_admission
        with admission.lock:
            val = dict.get(self.scores, dkey)
            if val is not None and dkey in admission.optional:
                admission.optional.move_to_end(dkey)
            return val

    def remember_score(self, key: PanelKey | NDArray[np.int64] | bytes, scores: NDArray[np.float64]) -> None:
        """Retain an owned exact miss vector under bounded LRU eviction of optional entries (F010).

        The immutable workspace fixes the score function. Count endpoints keep
        their own decisions and bootstrap bands; only panel score vectors share.
        Entries are keyed by a compact 32-byte ``panel_digest`` rather than the
        full nested ``PanelKey`` tuple. Fitted vectors published via
        ``publish_score`` are never evicted; optional miss vectors rotate by
        recency once ``SCORE_LEDGER_ENTRIES`` or ``SCORE_LEDGER_BYTES`` is reached.
        """
        dkey = panel_digest(key)
        admission = self._score_admission
        size = shallow_bytes(scores) + shallow_bytes(dkey) + SCORE_LEDGER_ENTRY_OVERHEAD
        with admission.lock:
            if dict.__contains__(self.scores, dkey):
                if dkey in admission.optional:
                    admission.optional.move_to_end(dkey)
                return
            if SCORE_LEDGER_ENTRIES <= 0 or size > SCORE_LEDGER_BYTES:
                return
            while admission.optional and (
                admission.entries >= SCORE_LEDGER_ENTRIES or admission.used + size > SCORE_LEDGER_BYTES
            ):
                old_k, old_sz = admission.optional.popitem(last=False)
                dict.pop(self.scores, old_k, None)
                admission.entries -= 1
                admission.used -= old_sz
            if admission.entries >= SCORE_LEDGER_ENTRIES or admission.used + size > SCORE_LEDGER_BYTES:
                return
            dict.__setitem__(self.scores, dkey, scores)
            admission.optional[dkey] = size
            admission.entries += 1
            admission.used += size

    def publish_score(self, key: PanelKey | NDArray[np.int64] | bytes, scores: NDArray[np.float64]) -> None:
        """Publish a completed fit unconditionally, taking precedence over and freeing any optional miss slot."""
        dkey = panel_digest(key)
        admission = self._score_admission
        with admission.lock:
            old_sz = admission.optional.pop(dkey, None)
            if old_sz is not None:
                admission.entries -= 1
                admission.used -= old_sz
            dict.__setitem__(self.scores, dkey, scores)

    def start_count_pass(self) -> None:
        """Reset the pass-local caches, preserving forced branch decisions."""
        self.count_families = {}
        self.chosen_count_panels = _PanelDict(self._panel_pool)
