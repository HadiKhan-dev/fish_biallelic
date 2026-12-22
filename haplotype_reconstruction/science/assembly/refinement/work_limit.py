"""Whole-component stop records for shape-bounded window work.

Owns whole-template work receipts and component-stop domains.
Must not choose K, read storage or configure runtime.
Method: docs/methods/founder_refinement.md#work-account (RS07).


The numerical solver owns credit/debits. This layer records its completed window
receipt once, and identifies the entire unfinished conditional search domain.
It does not choose a coefficient or label unperformed candidates as tied evidence.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Mapping
from dataclasses import asdict
from numbers import Integral

import numpy as np

from haplotype_reconstruction.contracts.assembly import (
    FitOrdinalBinding,
    LogicalWindowReceipt,
    PhysicalWindowWork,
    WindowAccount,
    WindowDomain,
    WindowOrdinal,
    WindowPathAlphabet,
    WindowRangeAlphabet,
    WindowStop,
    WindowWorkCounters,
    WindowWorkShape,
)
from haplotype_reconstruction.core.errors import InvariantError, ResourceError

from .ledger import panel_digest


def _pack_row(row):
    """Return ``(32-byte digest, read-only minimal signed-int 1-D ndarray)`` for one panel row."""
    arr = np.ascontiguousarray(row, dtype=np.int64).ravel()
    digest = panel_digest(arr)
    if arr.size == 0:
        packed = np.empty(0, dtype=np.int8)
    else:
        lo = int(arr.min())
        hi = int(arr.max())
        if -128 <= lo and hi <= 127:
            packed = np.ascontiguousarray(arr, dtype=np.int8)
        elif -32768 <= lo and hi <= 32767:
            packed = np.ascontiguousarray(arr, dtype=np.int16)
        elif -(1 << 31) <= lo and hi <= (1 << 31) - 1:
            packed = np.ascontiguousarray(arr, dtype=np.int32)
        else:
            packed = np.array(arr, dtype=np.int64, copy=True)
    packed.setflags(write=False)
    return digest, packed


def _encode_panel_rows(panel):
    """Return ``(order-preserving 32-byte digest, [(row_digest, packed_row), ...])`` for a panel."""
    if isinstance(panel, np.ndarray) and panel.ndim == 2:
        row_items = [_pack_row(panel[i]) for i in range(int(panel.shape[0]))]
    else:
        row_items = [_pack_row(row) for row in panel]
    h = hashlib.blake2b(digest_size=32)
    h.update(f"ord:{len(row_items)}:".encode("ascii"))
    for rd, _ in row_items:
        h.update(rd)
    return h.digest(), row_items


class _FitBindingsView(Mapping):
    """Read-only mapping view materializing compactly interned ``FitOrdinalBinding`` records on demand."""

    def __init__(self, state):
        self._state = state

    def __getitem__(self, ordinal):
        return self._state._get_fit_binding(int(ordinal))

    def __iter__(self):
        return iter(self._state._fit_ordinals())

    def __len__(self):
        with self._state._lock:
            return len(self._state._fit_entries)

    def __contains__(self, ordinal):
        if isinstance(ordinal, bool) or not isinstance(ordinal, Integral):
            return False
        with self._state._lock:
            return int(ordinal) in self._state._fit_entries


class WindowWorkLimit(ResourceError):
    """A numerical window exhausted its account; no component result is usable.

    The sweep attaches completed domains and work after its team has joined. These
    plain values survive process exception transport; no lock/workspace is retained.
    """

    def __init__(self, message):
        super().__init__(message)
        self.domains = ()
        self.work = {}
        self.physical_work = {}
        self.logical_prefix = ()
        self.receipts = ()


class WindowWorkState:
    """Shared by directions and shallow count branches of one component attempt."""

    def __init__(self, source_start=0):
        self.source_start = int(source_start)
        self._lock = threading.Lock()
        self._bound = None
        self._planned = set()
        self._receipts = {}
        self._open_fits = set()
        # Compactly deduplicated fit bindings: ordinal -> (ordinal, label, panel_digest, kind, branch),
        # panel_digest -> tuple of row_digests, row_digest -> read-only minimal signed-int 1-D ndarray.
        # Avoids eager nested PanelKey tuples (~4.3 MB/fit at K=30, B=4000) and FitLedger-hit duplicates
        # while reconstructing lossless FitOrdinalBinding records on demand for stop_record().
        self._fit_entries = {}
        self._panels = {}
        self._row_pool = {}
        self._fits = _FitBindingsView(self)
        self._physical = set()
        self._aborted = False

    def _get_fit_binding(self, ordinal):
        with self._lock:
            entry = self._fit_entries.get(ordinal)
            if entry is None:
                raise KeyError(ordinal)
            ord_i, label, p_digest, kind, branch = entry
            row_digests = self._panels[p_digest]
            packed_rows = [self._row_pool[rd] for rd in row_digests]
        row_cache: dict[bytes, tuple[int, ...]] = {}
        rows_out = []
        for rd, arr in zip(row_digests, packed_rows, strict=True):
            rt = row_cache.get(rd)
            if rt is None:
                rt = tuple(arr.tolist())
                row_cache[rd] = rt
            rows_out.append(rt)
        return FitOrdinalBinding(ord_i, label, tuple(rows_out), kind, branch)

    def _fit_ordinals(self):
        with self._lock:
            return tuple(self._fit_entries)

    def _prune_after_bound_locked(self):
        if self._bound is None:
            return
        cutoff = self._bound.fit
        drop_ords = [k for k in self._fit_entries if k > cutoff]
        if drop_ords:
            for k in drop_ords:
                del self._fit_entries[k]
            live_panels = {entry[2] for entry in self._fit_entries.values()}
            for pd in [pd for pd in self._panels if pd not in live_panels]:
                del self._panels[pd]
            live_rows = {rd for rds in self._panels.values() for rd in rds}
            for rd in [rd for rd in self._row_pool if rd not in live_rows]:
                del self._row_pool[rd]
        for key, (diag, dom) in list(self._receipts.items()):
            if dom is not None and key > self._bound:
                self._receipts[key] = (diag, None)

    def bind_fit(self, ordinal, label, panel, kind, branch):
        """Bind a complete fit identity before its worker can run."""
        ord_i = int(ordinal)
        p_digest, row_items = _encode_panel_rows(panel)
        entry = (ord_i, str(label), p_digest, str(kind), branch)
        with self._lock:
            prev = self._fit_entries.get(ord_i)
            if prev is not None and prev != entry:
                raise InvariantError("fit ordinal was rebound to different inputs")
            if self._bound is not None and ord_i > self._bound.fit:
                return
            self._fit_entries[ord_i] = entry
            if p_digest not in self._panels:
                row_digests = []
                for rd, packed in row_items:
                    if rd not in self._row_pool:
                        self._row_pool[rd] = packed
                    row_digests.append(rd)
                self._panels[p_digest] = tuple(row_digests)

    def begin_fit(self, ordinal):
        """Open an already bound fit scope before dispatch; close it even on failure."""
        with self._lock:
            self._open_fits.add(int(ordinal))

    def end_fit(self, ordinal):
        """Seal a fit after all its directions and their template workers have joined."""
        with self._lock:
            self._open_fits.remove(int(ordinal))

    def bind(self, prefix, templates):
        """Bind original template indices in one (fit,direction,sweep) scope.

        The caller binds every active template before dispatch, including memo
        lookups; a memo hit completes with zero new work. No result may arrive
        before binding. The returned map owns immutable ordinal records.
        """
        values = {int(i): WindowOrdinal(*map(int, prefix), int(i)) for i in templates}
        with self._lock:
            if any(key in self._planned for key in values.values()):
                raise InvariantError("window-work scope was bound twice")
            self._planned.update(values.values())
        return values

    def reused(self, ordinal, solved=None):
        """Retain the logical work account; a memo hit adds no physical work.

        Every dispatched problem has the same logical account whether obtained by
        solving or exact reuse. Cache scheduling therefore cannot change the prefix.
        """
        with self._lock:
            if ordinal not in self._planned or ordinal in self._receipts:
                raise InvariantError("unbound or duplicate window-work receipt")
            diagnostic = None if not solved else dict(solved[0][-1])
            self._receipts[ordinal] = (diagnostic, None)

    def check(self, ordinal=None):
        """Prune only work above a known failure; lower semantic work must finish. An aborted attempt
        (abort) prunes everything."""
        with self._lock:
            if self._aborted:
                raise WindowWorkLimit("the component attempt was abandoned")
            if ordinal is not None and ordinal not in self._planned:
                raise InvariantError("window solve has no bound ordinal")
            if self._bound is not None and (ordinal is None or ordinal > self._bound):
                raise WindowWorkLimit("window work lies after the provisional logical stop")

    def abort(self):
        """Abandon the attempt: every later window solve stops (fail fast across concurrent count
        histories). The account is then discarded; the caller never reads it."""
        with self._lock:
            self._aborted = True

    def finish_bound(self, ordinal, solved, panel, kind, spans, sizes, alphabets, convention):
        """Record one bound template's cumulative work account and whole domain."""
        if not solved or "work_budget" not in solved[0][2]:
            if ordinal is not None:
                self.reused(ordinal)
            return
        diagnostic = solved[0][2]
        # Read the final template receipt once (scaled accounts attach it only here).
        stopped = bool(diagnostic.get("work_limit", False))
        if ordinal is None:
            # Direct wrapper witnesses have a single serial, implicit scope.
            with self._lock:
                ordinal = WindowOrdinal(0, 0, 0, len(self._planned))
                self._planned.add(ordinal)
        domain = None
        if stopped:
            absolute = tuple((self.source_start + int(a), self.source_start + int(c)) for a, c in spans)
            source = tuple(tuple(map(int, row)) for row in panel)
            alphabet = (
                WindowRangeAlphabet(encoding="prepared_row_range", sizes=tuple(map(int, sizes)))
                if alphabets is None
                else WindowPathAlphabet(
                    encoding="prepared_row_paths",
                    paths=tuple(tuple(tuple(map(int, row)) for row in rows) for rows in alphabets),
                )
            )
            receipt = WindowAccount(
                **{
                    name: (WindowWorkShape(**value) if name == "work_shape" else value)
                    for name, value in diagnostic.items()
                    if name in ("status", "account_scope") or name.startswith("work_") or name.startswith("phase_work")
                }
            )
            domain = WindowDomain(
                kind=kind,
                block_start=absolute[0][0],
                block_stop=absolute[-1][1],
                source_component_start=self.source_start,
                source_component_stop=self.source_start + panel.shape[1],
                source_panel=source,
                focals=tuple(int(item[0]) for item in solved),
                unit_spans=absolute,
                alphabet=alphabet,
                paths_per_focal=math.prod(map(int, sizes)),
                convention_reversed=bool(convention),
                complete_conditional_domain=True,
                evaluated=False,
                meaning="union of single-focal Cartesian products; other source rows fixed",
                account=receipt,
            )
        with self._lock:
            if ordinal not in self._planned or ordinal in self._receipts:
                raise InvariantError("unbound or duplicate window-work receipt")
            self._receipts[ordinal] = (dict(diagnostic), domain)
            self._physical.add(ordinal)
            if stopped:
                self._bound = ordinal if self._bound is None else min(ordinal, self._bound)
                self._prune_after_bound_locked()
        if stopped:
            raise WindowWorkLimit("component window work bound")

    @staticmethod
    def _totals(receipts):
        accounts = [value for value, _ in receipts if value is not None]
        return WindowWorkCounters(
            window_work_limits=sum(bool(v.get("work_limit", False)) for v in accounts),
            window_work_calls=len(accounts),
            window_work_units=sum(
                int(v["work_used"]) + int(v.get("work_abandoned_budget", 0)) + int(v.get("work_reserve_used", 0))
                for v in accounts
            ),
            window_work_retries=sum(int(v.get("work_retries", 0)) for v in accounts),
            window_work_discarded_focals=sum(int(v.get("work_discarded", 0)) for v in accounts),
        )

    def _snapshot_locked(self):
        stop = self._bound
        prefix = sorted(key for key in self._planned if stop is None or key <= stop)
        if any(key not in self._receipts for key in prefix):
            raise InvariantError("window-work logical prefix has unfinished templates")
        if stop is not None and any(fit <= stop.fit for fit in self._open_fits):
            raise InvariantError("window-work logical prefix has unsealed earlier fits")
        domains = () if stop is None else (self._receipts[stop][1],)
        return domains, self._totals([self._receipts[key] for key in prefix])

    def snapshot(self):
        """Return canonical domains and logical counters after required workers join.

        The complete prefix includes the failed template's terminal receipt.
        Adaptive earlier fits must be sealed. Physical speculation stays in
        stop_record()'s physical_work and never changes scientific budgets.
        """
        with self._lock:
            return self._snapshot_locked()

    @staticmethod
    def account(diagnostic):
        """The cumulative integer work account, with its own scaling quantum."""
        if diagnostic is None:
            return None
        diagnostic = (
            dict(work_phase=0, work_discarded=0, **diagnostic) if "work_phase" not in diagnostic else diagnostic
        )
        return WindowAccount(
            **{
                name: WindowWorkShape(**value) if name == "work_shape" else value
                for name, value in diagnostic.items()
                if name in ("status", "account_scope") or name.startswith("work_") or name.startswith("phase_work")
            }
        )

    def stop_record(self):
        """Seal the completed semantic prefix independently of physical speculation."""
        with self._lock:
            domains, work = self._snapshot_locked()
            stop = self._bound
            if not domains or stop is None:
                return None
            prefix_items = [
                (key, self._receipts[key][0])
                for key in sorted(self._planned)
                if key <= stop
            ]
            fit_entries = [
                self._fit_entries[key]
                for key in sorted(self._fit_entries)
                if key <= stop.fit
            ]
            panels_snap = {entry[2]: self._panels[entry[2]] for entry in fit_entries}
            rows_snap = {rd: self._row_pool[rd] for rds in panels_snap.values() for rd in rds}
            physical_receipts = [self._receipts[key] for key in self._physical]
        prefix = tuple(
            LogicalWindowReceipt(key, self.account(diag), False)
            for key, diag in prefix_items
        )
        # Materialize each unique interned row and panel once outside self._lock (F045).
        row_tuples = {rd: tuple(arr.tolist()) for rd, arr in rows_snap.items()}
        panel_tuples = {
            pd: tuple(row_tuples[rd] for rd in rds)
            for pd, rds in panels_snap.items()
        }
        fits = tuple(
            FitOrdinalBinding(ord_i, label, panel_tuples[pd], kind, branch)
            for ord_i, label, pd, kind, branch in fit_entries
        )
        physical = PhysicalWindowWork(**asdict(self._totals(physical_receipts)))
        return WindowStop(stop, fits, prefix, work, domains[0], physical)


__all__ = ["WindowWorkLimit", "WindowWorkState"]
