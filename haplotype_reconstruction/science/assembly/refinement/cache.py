"""Reuse window results without changing template order or charged logical work.

Owns a per-search proposal cache and the component's window-result store. Must not
open storage, choose scientific budgets, or inspect free memory.
Method: docs/methods/founder_refinement.md#window-store (RS04, RS06, RS11, RC22).
Store keys are content digests of everything a window solve reads. A store hit
restores its logical work receipt while doing no new physical programme work.
"""

from __future__ import annotations

import hashlib
import pickle
import threading
from collections import OrderedDict

import numpy as np

from haplotype_reconstruction.core.errors import InvariantError

from .parameters import WINDOW_STORE_ENTRY_OVERHEAD, WINDOW_STORE_TRACK_BYTES, WINDOW_STORE_TRACKED_FITS
from .polish_cache import _snap_flank, digest, label_frame
from .workspace import Orientation

__all__ = [
    "Orientation",
    "ProposalCache",
    "WindowStore",
    "frame_stage1",
    "frame_window_result",
    "merge_focals",
    "state_permutation",
    "template_receipt",
    "unframe_stage1",
    "unframe_window_result",
]


class WindowStore:
    """Window-solve results of one component attempt, shared by every fit of it.

    The count pass, every incoming root (replayed or complete), every continuation
    branch and the polish fits read and fill one store. A window solve is a pure
    function of the template (index: kind and unit span), the content convention,
    the panel's rows in the window and the two flank message arrays at its ends,
    given one immutable component solver (emissions, row domains, template list,
    coarse context alphabets, penalty, frontier, seeded-search controls; the work
    account depends only on dimensions). The store is bound to that solver object
    (``solver``): every fit of the component shares it, and SweepEngine.proposals
    refuses a store bound to another solver, since a template index means nothing
    outside its own solver's list. K is in the window rows' and flanks' shapes.

    Key convention (one for every refinement store, polish_cache.digest): a 128-bit
    BLAKE2b digest of the template index, the convention, and the dtype, shape and
    bytes of the window rows and both flanks. Keys are digests, not the inputs: two
    different problems would share a result only on a 128-bit collision, with
    probability below n^2 / 2^129 for n stored problems (about 1e-28 at n = 2e5), the
    qualification the polish stores already carry (RS15). Stored results are
    serialised; each hit returns privately owned arrays and diagnostics.

    In-flight sharing: the first requester of a key solves it and publishes the
    result; a concurrent requester of the same key waits for that result instead of
    solving it again. A solve that raises (a work stop) publishes nothing and wakes
    its waiters, one of which then solves the problem itself, so a failure can only
    repeat work, never return a result. A template that exhausts its work account
    raises before it is stored, so the store never holds a stop.

    Retention: residence (payloads plus WINDOW_STORE_ENTRY_OVERHEAD per entry, plus
    WINDOW_STORE_TRACK_BYTES per tracked key, plus cached ``_template_active`` index
    arrays) is bounded by ``limit`` bytes. Tracked-key bookkeeping is sub-budgeted to
    ``limit // 4`` (evicting oldest fit tags or skipping overflow keys) so tracking can
    never starve stored entries to zero capacity, and ``_template_active`` is sub-budgeted
    to ``limit // 8``. Entries are evicted least recently used first, except pinned ones:
    the keys each count fit used are tracked under its fit token (hashed to a 32-byte
    BLAKE2b digest when larger than a short scalar/bytes/str tag so full ``PanelKey``
    tuples are never pinned; at most the last WINDOW_STORE_TRACKED_FITS fits), and
    pin(token), called when a count history adopts that fit, exempts its entries from
    eviction while pinned bytes stay within half the limit. The adopted path is what
    replays of tied roots and continuation branches meet again after the nominal pass has
    moved on. Eviction, pinning and the budget change runtime only: a miss solves the
    identical problem again.
    """

    def __init__(self, limit, solver=None):
        self.limit = int(limit)
        self.solver = solver
        self.entries = OrderedDict()
        self.pinned = {}
        self.pinned_bytes = 0
        self.tracked = OrderedDict()
        self.tracked_used = 0
        self.track_limit = self.limit // 4 if self.limit > 0 else 0
        self.pending = {}
        self.lock = threading.Lock()
        self.used = 0
        self.statistics = dict(calls=0, hits=0, waits=0, evictions=0, pinned=0, peak_entry_bytes=0)
        self._block_active = None
        self._template_active = OrderedDict()
        self._template_active_used = 0
        self.active_limit = self.limit // 8 if self.limit > 0 else 0
        self.stage1_limit = self.limit // 4 if self.limit > 0 else 0
        self.stage1_entries = OrderedDict()
        self.stage1_pending = {}
        self.stage1_used = 0
        self.stage1_statistics = dict(calls=0, hits=0, waits=0, evictions=0)

    @staticmethod
    def _normalize_tag(tag):
        """Compact fit tag so ``tracked`` never pins full ``PanelKey`` tuples (ACT-09)."""
        if isinstance(tag, (bytes, str)) and len(tag) <= 64:
            return tag
        if isinstance(tag, int) and not isinstance(tag, bool) and tag.bit_length() <= 256:
            return tag
        try:
            raw = pickle.dumps(tag, protocol=5)
        except (pickle.PicklingError, TypeError):
            raw = repr(tag).encode("utf-8")
        return hashlib.blake2b(raw, digest_size=32).digest()

    @classmethod
    def tag_digest(cls, label, start) -> bytes:
        """Precompute the 32-byte BLAKE2b tag key for ``(label, start)`` once per fit."""
        return cls._normalize_tag((label, start))

    @staticmethod
    def key(index, a, c, X, fwd, bwd, convention):
        """Digest of (template index, convention, window rows, both flanks)."""
        return digest(int(index), bool(convention), X[:, a:c], fwd[a], bwd[c])

    def _active_samples(self, index, a, c):
        """Cached (active_idx, inactive_idx) of samples with nonzero solver emissions in [a, c)."""
        with self.lock:
            cached = self._template_active.get(index)
            if cached is not None:
                self._template_active.move_to_end(index)
                return cached
            if self._block_active is None:
                arrays = self.solver.arrays
                samples = int(arrays[0].shape[0]) if arrays else 0
                ba = np.zeros((len(arrays), samples), np.bool_)
                for b, arr in enumerate(arrays):
                    ba[b] = np.any(arr != 0.0, axis=(1, 2))
                self._block_active = ba
            mask = self._block_active[a:c].any(axis=0)
            active = np.flatnonzero(mask).astype(np.int64)
            inactive = np.flatnonzero(~mask).astype(np.int64)
            cached = (active, inactive)
            entry_bytes = int(active.nbytes + inactive.nbytes + 128)
            if self.active_limit > 0 and entry_bytes <= self.active_limit:
                while self._template_active and self._template_active_used + entry_bytes > self.active_limit:
                    _, (old_a, old_i) = self._template_active.popitem(last=False)
                    self._template_active_used -= int(old_a.nbytes + old_i.nbytes + 128)
                self._template_active[index] = cached
                self._template_active_used += entry_bytes
                self._evict()
            return cached

    def inactive_offset(self, index, a, c, fwd, bwd):
        """Path-independent additive flank offset of inactive samples in template ``index`` ``[a, c)``."""
        left = fwd[a]
        if self.solver is None or left.shape[0] != int(self.solver.arrays[0].shape[0]):
            return 0.0
        _, inactive = self._active_samples(index, a, c)
        if not len(inactive):
            return 0.0
        penalty = float(self.solver.penalty)
        li = left[inactive]
        ri = bwd[c][inactive]
        m_li = np.max(li, axis=1)
        li_cl = np.maximum(li - m_li[:, None], -penalty)
        ri_cl = np.maximum(ri - np.max(ri, axis=1, keepdims=True), -penalty)
        return float(np.sum(m_li + np.max(li_cl + ri_cl, axis=1)))

    def _effective_problem(self, index, a, c, X, fwd, bwd, *, need_inactive_offset=False):
        """Effective closed, active-sample, founder-framed signature of template `index`."""
        rows = X[:, a:c]
        left = fwd[a]
        right = bwd[c]
        if self.solver is None or left.shape[0] != int(self.solver.arrays[0].shape[0]):
            order = np.arange(len(X), dtype=np.int64)
            return None, order, order, 0.0
        penalty = float(self.solver.penalty)
        active, _ = self._active_samples(index, a, c)
        if len(active):
            l_sub = left[active]
            r_sub = right[active]
            m_l = np.max(l_sub, axis=1, keepdims=True)
            l_cl = np.maximum(l_sub - m_l, -penalty) + 0.0
            m_r = np.max(r_sub, axis=1, keepdims=True)
            r_cl = np.maximum(r_sub - m_r, -penalty) + 0.0
            m_l_sig = _snap_flank(m_l) if np.any(m_l != 0.0) else None
        else:
            l_cl = np.empty((0, left.shape[1]), np.float64)
            r_cl = np.empty((0, right.shape[1]), np.float64)
            m_l_sig = None
        inactive_offset = self.inactive_offset(index, a, c, fwd, bwd) if need_inactive_offset else 0.0
        l_sig = _snap_flank(l_cl)
        r_sig = _snap_flank(r_cl)
        order, position, states = label_frame(rows, l_sig, r_sig)
        parts_hash = digest(rows[order], l_sig[:, states], r_sig[:, states], m_l_sig)
        return parts_hash, order, position, inactive_offset

    @staticmethod
    def _s1_digest(index, a, c, X, fwd, bwd, parts_hash):
        if parts_hash is None:
            return digest("s1", int(index), X[:, a:c], fwd[a], bwd[c])
        return digest("s1", int(index), parts_hash)

    def framed_key(self, index, a, c, X, fwd, bwd, convention):
        """(key, order, position) using closed effective flanks, active samples, and founder framing."""
        key, _, order, position = self.framed_key_with_stage1(index, a, c, X, fwd, bwd, convention)
        return key, order, position

    def framed_key_with_stage1(self, index, a, c, X, fwd, bwd, convention):
        """(key, stage1_key, order, position) hashing effective flanks once for sweep >= 1 stage-1 reuse."""
        parts_hash, order, position, _ = self._effective_problem(index, a, c, X, fwd, bwd)
        s1_key = self._s1_digest(index, a, c, X, fwd, bwd, parts_hash)
        if parts_hash is None:
            return self.key(index, a, c, X, fwd, bwd, convention), s1_key, order, position
        return digest("win", int(index), bool(convention), parts_hash), s1_key, order, position

    def framed_keys_both(self, index, a, c, X, fwd, bwd):
        """(key_false, key_true) computing effective flanks, founder frame, and flank hash once."""
        k_f, k_t, _, _, _ = self.framed_keys_all(index, a, c, X, fwd, bwd)
        return k_f, k_t

    def framed_keys_with_frame(self, index, a, c, X, fwd, bwd):
        """(key_false, key_true, order, position) computing effective flanks and hash once for sweep-0 reuse."""
        k_f, k_t, _, order, position = self.framed_keys_all(index, a, c, X, fwd, bwd)
        return k_f, k_t, order, position

    def framed_keys_all(self, index, a, c, X, fwd, bwd):
        """(key_false, key_true, stage1_key, order, position) from a single effective-problem hash."""
        parts_hash, order, position, _ = self._effective_problem(index, a, c, X, fwd, bwd)
        s1_key = self._s1_digest(index, a, c, X, fwd, bwd, parts_hash)
        if parts_hash is None:
            return (
                self.key(index, a, c, X, fwd, bwd, False),
                self.key(index, a, c, X, fwd, bwd, True),
                s1_key,
                order,
                position,
            )
        return (
            digest("win", int(index), False, parts_hash),
            digest("win", int(index), True, parts_hash),
            s1_key,
            order,
            position,
        )

    def stage1_key(self, index, a, c, X, fwd, bwd):
        """(key, order, position, inactive_offset) for convention-free stage-1 sharing."""
        parts_hash, order, position, inactive_offset = self._effective_problem(
            index, a, c, X, fwd, bwd, need_inactive_offset=True
        )
        return self._s1_digest(index, a, c, X, fwd, bwd, parts_hash), order, position, inactive_offset

    def peek_stage1(self, key):
        """Stored stage-1 payload (privately owned) if present, else None (never claims or waits)."""
        with self.lock:
            self.stage1_statistics["calls"] += 1
            entry = self.stage1_entries.get(key)
            if entry is None:
                return None
            self.stage1_entries.move_to_end(key)
            self.stage1_statistics["hits"] += 1
            payload = entry[0]
        return pickle.loads(payload)

    def claim_stage1(self, key):
        """Stored stage-1 payload (privately owned), or None (caller solves and calls release_stage1)."""
        waited = False
        while True:
            with self.lock:
                if not waited:
                    self.stage1_statistics["calls"] += 1
                entry = self.stage1_entries.get(key)
                if entry is not None:
                    self.stage1_entries.move_to_end(key)
                    self.stage1_statistics["hits"] += 1
                    payload = entry[0]
                    break
                event = self.stage1_pending.get(key)
                if event is None:
                    self.stage1_pending[key] = threading.Event()
                    return None
                if not waited:
                    self.stage1_statistics["waits"] += 1
                waited = True
            event.wait()
        return pickle.loads(payload)

    def store_stage1(self, key, result):
        payload = pickle.dumps(result, protocol=5)
        size = len(payload) + WINDOW_STORE_ENTRY_OVERHEAD
        with self.lock:
            if size > self.stage1_limit or key in self.stage1_entries:
                return
            self.stage1_entries[key] = payload, size
            self.stage1_used += size
            while self.stage1_entries and (
                self.stage1_used > self.stage1_limit
                or self.used + self.stage1_used + self._template_active_used > self.limit
            ):
                _, old = self.stage1_entries.popitem(last=False)
                self.stage1_used -= old[1]
                self.stage1_statistics["evictions"] += 1

    def release_stage1(self, key):
        with self.lock:
            event = self.stage1_pending.pop(key, None)
        if event is not None:
            event.set()

    @staticmethod
    def transient_bytes(a, c, X, fwd, bwd):
        # A serialized/private copy of all focal paths and their small diagnostic
        # dictionaries. Existing estimates cover the solved result and numerical tables.
        return 16 * len(X) * (c - a) + 2048 * len(X) + 4096

    def _evict(self):
        while self.used + self.stage1_used + self._template_active_used > self.limit and self.stage1_entries:
            _, old = self.stage1_entries.popitem(last=False)
            self.stage1_used -= old[1]
            self.stage1_statistics["evictions"] += 1
        while self.used + self.stage1_used + self._template_active_used > self.limit and self.entries:
            _, old = self.entries.popitem(last=False)
            self.used -= old[1]
            self.statistics["evictions"] += 1
        while self.used + self.stage1_used + self._template_active_used > self.limit and self._template_active:
            _, (old_a, old_i) = self._template_active.popitem(last=False)
            self._template_active_used -= int(old_a.nbytes + old_i.nbytes + 128)
        while self.used + self.stage1_used + self._template_active_used > self.limit and self.tracked:
            _, old = self.tracked.popitem(last=False)
            freed = WINDOW_STORE_TRACK_BYTES * len(old)
            self.used -= freed
            self.tracked_used -= freed

    def _track(self, tag, key):
        if tag is None or WINDOW_STORE_TRACKED_FITS <= 0 or self.track_limit < WINDOW_STORE_TRACK_BYTES:
            return
        tag = self._normalize_tag(tag)
        keys = self.tracked.get(tag)
        if keys is not None:
            if key in keys:
                return
            self.tracked.move_to_end(tag)
            while len(self.tracked) > 1 and self.tracked_used + WINDOW_STORE_TRACK_BYTES > self.track_limit:
                _, old = self.tracked.popitem(last=False)
                freed = WINDOW_STORE_TRACK_BYTES * len(old)
                self.used -= freed
                self.tracked_used -= freed
            if self.tracked_used + WINDOW_STORE_TRACK_BYTES > self.track_limit:
                return
        else:
            while self.tracked and (
                len(self.tracked) >= WINDOW_STORE_TRACKED_FITS
                or self.tracked_used + WINDOW_STORE_TRACK_BYTES > self.track_limit
            ):
                _, old = self.tracked.popitem(last=False)
                freed = WINDOW_STORE_TRACK_BYTES * len(old)
                self.used -= freed
                self.tracked_used -= freed
            if self.tracked_used + WINDOW_STORE_TRACK_BYTES > self.track_limit:
                return
            # Ordered dict deduplicates tracking charges while preserving pin() insertion order.
            keys = self.tracked[tag] = {}
        keys[key] = None
        self.used += WINDOW_STORE_TRACK_BYTES
        self.tracked_used += WINDOW_STORE_TRACK_BYTES
        self._evict()

    def _entry(self, key):
        entry = self.pinned.get(key)
        if entry is None:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
        return entry

    def claim(self, key, tag=None):
        """The stored result of key (privately owned), or None: the caller then owns the
        solve and must call release(key) after store() or on failure. Waits while another
        requester solves the same key. tag: the requesting count fit's token, or None."""
        waited = False
        while True:
            with self.lock:
                if not waited:
                    self.statistics["calls"] += 1
                entry = self._entry(key)
                if entry is not None:
                    self.statistics["hits"] += 1
                    self._track(tag, key)
                    payload = entry[0]
                    break
                event = self.pending.get(key)
                if event is None:
                    self.pending[key] = threading.Event()
                    return None
                if not waited:
                    self.statistics["waits"] += 1
                waited = True
            event.wait()
        return pickle.loads(payload)

    def store(self, key, result, tag=None):
        payload = pickle.dumps(result, protocol=5)
        size = len(payload) + WINDOW_STORE_ENTRY_OVERHEAD
        with self.lock:
            self._track(tag, key)
            if size > self.limit or self._entry(key) is not None:
                return  # Too large, or another worker completed the identical problem.
            self.entries[key] = payload, size
            self.used += size
            self._evict()
            self.statistics["peak_entry_bytes"] = max(self.statistics["peak_entry_bytes"], self.used)

    def holds(self, key):
        """Whether key's result is stored now (no claim, no recency change; it may be evicted later)."""
        with self.lock:
            return key in self.pinned or key in self.entries

    def release(self, key):
        """End the caller's claim on key (after store() or a failure); wake its waiters."""
        with self.lock:
            event = self.pending.pop(key, None)
        if event is not None:
            event.set()

    def pin(self, tag):
        """Exempt the entries the fit ``tag`` used from eviction (within half the limit)."""
        if tag is None:
            return
        tag = self._normalize_tag(tag)
        with self.lock:
            keys = self.tracked.pop(tag, ())
            freed = WINDOW_STORE_TRACK_BYTES * len(keys)
            self.used -= freed
            self.tracked_used -= freed
            for key in keys:
                entry = self.entries.get(key)
                if entry is None or self.pinned_bytes + entry[1] > self.limit // 2:
                    continue
                del self.entries[key]
                self.pinned[key] = entry
                self.pinned_bytes += entry[1]
                self.statistics["pinned"] += 1

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.pinned.clear()
            self.tracked.clear()
            self.stage1_entries.clear()
            self._template_active.clear()
            self._block_active = None
            self.used = self.pinned_bytes = self.stage1_used = 0
            self.tracked_used = self._template_active_used = 0


# A focal problem's own diagnostic entries (WindowSolver._template); the others on a template's first focal are its
# work receipt.
_FOCAL_DIAGNOSTICS = frozenset(
    (
        "certified",
        "dp",
        "frontier",
        "fixing_dps",
        "fallback",
        "beam_fallback",
        "status",
        "work_limit",
        "work_retries",
        "work_phase",
        "work_discarded",
        "seeded_reserve",
        "seeded_tie",
        "seeded_tie_any",
    )
)


def state_permutation(labels):
    """perm int64 (Q,): the upper-triangle state {k, l} of the new labels reads the old state
    {labels[k], labels[l]} (labels: new founder label -> old one)."""
    founders = len(labels)
    index = np.empty((founders, founders), np.int64)
    q = 0
    for a in range(founders):
        for b in range(a, founders):
            index[a, b] = index[b, a] = q
            q += 1
    first, second = np.triu_indices(founders)
    return index[labels[first], labels[second]]


class ProposalCache:
    """One search's last solved window inputs and results (SweepEngine.proposals).

    Invariant: the cached result of template t was solved from the rows windows[t][0] and the
    boundary messages whose 128-bit BLAKE2b digests (plus any pending founder-label permutation
    from suffix exchanges in relabel()) are held in fwd[a_t], bwd[c_t], or is that solve restated
    in the founder labels a pass's suffix exchanges left (relabel). Storing 16-byte digests instead
    of dense (S, Q) boundary copies keeps per-search flank memory O(B K) (~KiB) instead of O(B S Q)
    (up to 1.78 GiB at K=30), while preserving exact lookup and restatement semantics."""

    def __init__(self):
        # Each boundary holds (16-byte BLAKE2b digest, perm int64[K] | None) where perm[new] = orig
        # maps current founder labels back to the label order when the digest was recorded.
        self.fwd = {}
        self.bwd = {}
        self.windows = {}
        self._fwd_same = self._bwd_same = None
        self._fwd_dig = self._bwd_dig = None
        # Templates whose held entry relabel() restated since the last lookup, and the focals of each whose seeded
        # search was order-sensitive (seeded_tie): those focal results are not restated but solved afresh when the
        # template is reused (SweepEngine.proposals). lookup() consumes both marks into restated_hits (the restated
        # templates among its hits) and partial_hits (those with such focals: template -> focals).
        self.restated = set()
        self.partial = {}
        self._maybe_self_sym = {}
        self.restated_hits = []
        self.partial_hits = {}
        # Verification counters (SweepEngine.verify_reuse): order-sensitive focals checked against a fresh solve,
        # and those whose restatement would have differed.
        self.verify_flagged = self.verify_flagged_differ = 0

    @staticmethod
    def _matches(entry, arr, raw_dig_cache, boundary, inv_state_maps):
        stored_digest, perm = entry
        if perm is None:
            dig = raw_dig_cache.get(boundary)
            if dig is None:
                dig = raw_dig_cache[boundary] = digest(arr)
            return dig == stored_digest
        key = perm.tobytes()
        inv_states = inv_state_maps.get(key)
        if inv_states is None:
            inv_states = inv_state_maps[key] = state_permutation(np.argsort(perm))
        return digest(np.ascontiguousarray(arr[:, inv_states])) == stored_digest

    def lookup(self, spans, X, fwd, bwd, results):
        """Fill results[t] = cached result for templates with unchanged inputs; return the
        others' indices. restated_hits / partial_hits: the restated hits (relabel) and their order-sensitive
        focals; every restatement mark is consumed (a held entry not re-solved is, from here on, the solve of the
        problem it now matches)."""
        self._fwd_same, self._bwd_same = {}, {}
        self._fwd_dig, self._bwd_dig = {}, {}
        self.restated_hits, self.partial_hits = [], {}
        inv_state_maps = {}
        todo = []
        for index, (a, c) in enumerate(spans):
            held = self.windows.get(index)
            if held is not None:
                if a not in self._fwd_same:
                    self._fwd_same[a] = self._matches(self.fwd[a], fwd[a], self._fwd_dig, a, inv_state_maps)
                if c not in self._bwd_same:
                    self._bwd_same[c] = self._matches(self.bwd[c], bwd[c], self._bwd_dig, c, inv_state_maps)
                if self._fwd_same[a] and self._bwd_same[c] and np.array_equal(held[0], X[:, a:c]):
                    sym = self._maybe_self_sym.get(index)
                    if (
                        sym is not None
                        and self._matches(sym[0], fwd[a], self._fwd_dig, a, inv_state_maps)
                        and self._matches(sym[1], bwd[c], self._bwd_dig, c, inv_state_maps)
                    ):
                        # Renaming mapped (rows, fwd[a], bwd[c]) to itself bitwise: ordinary hit.
                        orig_result = sym[2]
                        self.windows[index] = (held[0], orig_result)
                        results[index] = orig_result
                        continue
                    results[index] = held[1]
                    if index in self.restated:
                        self.restated_hits.append(index)
                        if index in self.partial:
                            self.partial_hits[index] = self.partial[index]
                    continue
            todo.append(index)
        self.restated.clear()
        self.partial.clear()
        self._maybe_self_sym.clear()
        return todo

    def relabel(self, spans, sigma):
        """Restate every held window problem in the founder labels left by a pass's suffix exchanges.

        sigma int64 (B, K), forward block order: after the pass, label k on block b holds the path that label
        sigma[b, k] held when the pass started (state_permutation). A template [a, c) whose first and last
        blocks carry one map is the held problem with its founders renamed by that map: its rows, its focal
        results and the flank permutation descriptors are restated in the new labels, and lookup() then accepts
        it only if the renamed rows and flanks match bitwise (via 128-bit digest). A template whose ends carry
        different maps is dropped. A held problem that the renaming maps to itself bitwise (rows and both flanks)
        stays an ordinary hit (detected in lookup via the pre-relabel boundary digests). Returns (restated, dropped)."""
        founders = sigma.shape[1]
        ident = np.arange(founders, dtype=np.int64)
        identity = ~np.any(sigma != ident, axis=1)
        blocks = len(sigma)

        def compose(entry, perm):
            dig, old_perm = entry
            merged = perm.copy() if old_perm is None else old_perm[perm]
            if np.array_equal(merged, ident):
                merged = None
            return (dig, merged)

        prev_fwd = {a: self.fwd[a] for a in self.fwd if a < blocks and not identity[a]}
        prev_bwd = {c: self.bwd[c] for c in self.bwd if c >= 1 and not identity[c - 1]}
        new_fwd = {a: compose(prev_fwd[a], sigma[a]) for a in prev_fwd}
        new_bwd = {c: compose(prev_bwd[c], sigma[c - 1]) for c in prev_bwd}
        restated = dropped = 0
        for index, (a, c) in enumerate(spans):
            held = self.windows.get(index)
            if held is None or (identity[a] and identity[c - 1]):
                continue
            rows, result = held
            if not np.array_equal(sigma[a], sigma[c - 1]):
                del self.windows[index]
                self._maybe_self_sym.pop(index, None)
                dropped += 1
                continue
            order = sigma[a]
            renamed = np.ascontiguousarray(rows[order])
            if any(int(item[3]) != k for k, item in enumerate(result)):
                raise InvariantError("proposal cache: a held window result is not in focal order")
            moved = _reindex_result(result, order)
            if np.array_equal(renamed, rows):
                self._maybe_self_sym[index] = (
                    prev_fwd.get(a, self.fwd[a]),
                    prev_bwd.get(c, self.bwd[c]),
                    result,
                )
            else:
                self._maybe_self_sym.pop(index, None)
            self.windows[index] = (renamed, moved)
            self.restated.add(index)
            flagged = tuple(k for k, item in enumerate(moved) if item[5].get("seeded_tie", False))
            if flagged:
                self.partial[index] = flagged
            restated += 1
        self.fwd.update(new_fwd)
        self.bwd.update(new_bwd)
        return restated, dropped

    def keep(self, index, result):
        """Hold `result` (a restated template completed afresh: merge_focals) for its held rows and flanks."""
        self.windows[index] = (self.windows[index][0], result)

    def store(self, spans, X, fwd, bwd, todo, computed):
        for index, result in zip(todo, computed, strict=False):
            a, c = spans[index]
            self.windows[index] = (X[:, a:c].copy(), result)
            if not self._fwd_same.get(a, False):
                dig = self._fwd_dig.get(a)
                if dig is None:
                    dig = self._fwd_dig[a] = digest(fwd[a])
                self.fwd[a] = (dig, None)
                self._fwd_same[a] = True
            if not self._bwd_same.get(c, False):
                dig = self._bwd_dig.get(c)
                if dig is None:
                    dig = self._bwd_dig[c] = digest(bwd[c])
                self.bwd[c] = (dig, None)
                self._bwd_same[c] = True


def template_receipt(diagnostic):
    """The template's work receipt among a first focal's diagnostic entries (WindowSolver._template)."""
    return {name: value for name, value in diagnostic.items() if name not in _FOCAL_DIAGNOSTICS}


def merge_focals(held, fresh):
    """The restated result `held` of one template with the focals of `fresh` (their afresh solve:
    WindowSolver.solve(..., focals=..., completion=True)) in place of its own. The fresh call's template receipt is
    dropped; the held one stays on the first focal (a restated template's receipt is that of its full solve)."""
    merged = list(held)
    receipt = template_receipt(held[0][5])
    for kind, a0, c0, k, proposal, diagnostic in fresh:
        if diagnostic.get("work_limit", False):
            raise InvariantError("a restated template's focal completion exhausted its work account")
        focal = {name: value for name, value in diagnostic.items() if name in _FOCAL_DIAGNOSTICS}
        merged[k] = (kind, a0, c0, k, proposal, dict(focal, **receipt) if k == 0 else focal)
    return merged


def _reindex_result(result, source_indices):
    """Reorder template ``result`` by ``source_indices``, keeping its work receipt on focal 0."""
    if not result:
        return []
    receipt = template_receipt(result[0][5])
    reordered = []
    for new_k, src_k in enumerate(source_indices):
        kind, a0, c0, _, proposal, diagnostic = result[int(src_k)]
        focal = {name: value for name, value in diagnostic.items() if name in _FOCAL_DIAGNOSTICS}
        reordered.append((kind, a0, c0, new_k, proposal, dict(focal, **receipt) if new_k == 0 and receipt else focal))
    return reordered


def frame_window_result(result, order):
    """Reorder a WindowSolver template result into canonical founder frame `order` for WindowStore."""
    if not result:
        return ([], ())
    return _reindex_result(result, order), tuple(int(x) for x in order)


def unframe_window_result(payload, order, position):
    """Restore a framed WindowStore payload into the caller's founder indices.

    Returns (result, flagged_focals): flagged_focals lists any focal whose seeded search
    encountered a founder-order-sensitive tie (`seeded_tie`) when `order` differs from the
    original solver's founder order, so the caller can solve only those focals afresh.
    """
    framed, stored_order = payload
    if not framed:
        return [], ()
    restored = _reindex_result(framed, position)
    if tuple(int(x) for x in order) == stored_order:
        return restored, ()
    flagged = tuple(k for k, item in enumerate(restored) if item[5].get("seeded_tie", False))
    return restored, flagged


def frame_stage1(stage1, order, inactive_offset=0.0):
    """Reorder a WindowSolver.stage1 dict into canonical founder frame `order`, stripping inactive offset."""
    if stage1.get("limited", False):
        return dict(work=stage1["work"].copy(), limited=True)
    return dict(
        code=np.ascontiguousarray(stage1["code"][order]),
        value=np.ascontiguousarray(stage1["value"][order] - float(inactive_offset)),
        paths=np.ascontiguousarray(stage1["paths"][order]),
        frontier=np.ascontiguousarray(stage1["frontier"][order]),
        work=stage1["work"].copy(),
        limited=False,
    )


def unframe_stage1(framed, position, inactive_offset=0.0):
    """Restore a framed stage-1 dict into the caller's founder order with the caller's inactive offset."""
    if framed.get("limited", False):
        return dict(work=framed["work"].copy(), limited=True)
    return dict(
        code=np.ascontiguousarray(framed["code"][position]),
        value=np.ascontiguousarray(framed["value"][position] + float(inactive_offset)),
        paths=np.ascontiguousarray(framed["paths"][position]),
        frontier=np.ascontiguousarray(framed["frontier"][position]),
        work=framed["work"].copy(),
        limited=False,
    )
