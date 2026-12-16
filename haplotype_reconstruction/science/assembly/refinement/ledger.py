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


@dataclass
class _ScoreAdmission:
    """Shared residence accounting for optional scores, separate from fitted ones."""

    entries: int = 0
    used: int = 0
    lock: Any = field(default_factory=threading.Lock)


class FitLedger:
    """Cache ownership for one engine branch; count-pass state resets explicitly."""

    def __init__(self) -> None:
        self.fits: dict[FitToken, tuple[Fit, ...]] = {}
        self.scores: dict[Any, NDArray[np.float64]] = _DigestDict()
        self._score_admission = _ScoreAdmission()
        self.minimum_switches: OrderedDict[bytes, int] = OrderedDict()
        self.death_classes: OrderedDict[tuple[tuple[int, ...], bytes], list[int]] = OrderedDict()
        self._meta_lock = threading.Lock()
        self.invocations: dict[str, PanelKey] = {}
        self.invocation_tokens: dict[str, FitToken] = {}
        self.fit_scores: dict[str, NDArray[np.float64]] = {}
        self.chosen_panels: dict[FitToken, PanelKey] = {}
        self.forced_panels: dict[FitToken, PanelKey] = {}
        self.forced_count_choices: dict[str, PanelKey] = {}
        self.count_families: dict[str, dict[str, Any]] = {}
        self.chosen_count_panels: dict[str, PanelKey] = {}
        # Fits being computed now (token -> event set when done), shared by every branch with fits and lock.
        self.inflight: dict[FitToken, threading.Event] = {}
        self.lock = threading.Lock()
        # Every fit this branch requested, in request order (count_pass._sequential_reuse).
        self.requests: list[FitToken] = []

    def branch(self, choices: dict[FitToken, PanelKey]) -> FitLedger:
        """Share completed results; bind only the new branch's forced fit choices."""
        child = FitLedger()
        child.fits = self.fits
        child.inflight = self.inflight
        child.lock = self.lock
        child.scores = self.scores
        child._score_admission = self._score_admission
        child.minimum_switches = self.minimum_switches
        child.death_classes = self.death_classes
        child._meta_lock = self._meta_lock
        child.forced_panels = dict(choices)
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
        """Read a cached exact per-sample score vector by compact 32-byte digest."""
        return dict.get(self.scores, panel_digest(key))

    def remember_score(self, key: PanelKey | NDArray[np.int64] | bytes, scores: NDArray[np.float64]) -> None:
        """Retain an owned exact miss vector if its key and storage fit the allowance.

        The immutable workspace fixes the score function. Count endpoints keep
        their own decisions and bootstrap bands; only panel score vectors share.
        Entries are keyed by a compact 32-byte ``panel_digest`` rather than the
        full nested ``PanelKey`` tuple (which at K=30, B=4000 would consume ~4 MiB
        per key and saturate SCORE_LEDGER_BYTES after ~15 entries).
        Reads may race with identical computations; admission and fit publication
        share a lock so neither the limits nor fitted-vector precedence can race.
        """
        dkey = panel_digest(key)
        admission = self._score_admission
        with admission.lock:
            if dict.__contains__(self.scores, dkey) or admission.entries >= SCORE_LEDGER_ENTRIES:
                return
            size = shallow_bytes(scores) + shallow_bytes(dkey) + SCORE_LEDGER_ENTRY_OVERHEAD
            if admission.used + size > SCORE_LEDGER_BYTES:
                return
            dict.__setitem__(self.scores, dkey, scores)
            admission.entries += 1
            admission.used += size

    def publish_score(self, key: PanelKey | NDArray[np.int64] | bytes, scores: NDArray[np.float64]) -> None:
        """Publish a completed fit unconditionally, taking precedence over a miss.

        Fitted vectors have the completed-fit lifetime. Miss admission is
        cumulative for the component, including misses later published by fits:
        their keys and dictionary capacity may remain resident. The allowance
        bounds additional misses, not the whole completed-fit ledger.
        """
        dkey = panel_digest(key)
        admission = self._score_admission
        with admission.lock:
            dict.__setitem__(self.scores, dkey, scores)

    def start_count_pass(self) -> None:
        """Reset the pass-local caches, preserving forced branch decisions."""
        self.count_families = {}
        self.chosen_count_panels = {}
