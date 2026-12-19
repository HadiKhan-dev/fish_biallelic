"""Reuse the polish's local numerical answers within one immutable component.

Owns last-problem beam, scalar-gain and plain bridge-window stores per fixed-K search
and the bounded answers all polish fits of one component share. It never
selects variants, accepts moves or retains a workspace. Method:
docs/methods/founder_refinement.md#polish (RS15–RS16, RC22).
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict

import numpy as np

from haplotype_reconstruction.core.kernels import kernel

from ..pairs import transition
from .objective import pair_founders
from .parameters import LONG_CORRECTION_MIN, LONG_WINDOW_MAX


# Snap finite effective flanks to a 1e-11 nat grid so 1-4 ULP block-normalisation subtraction noise
# does not defeat cache reuse across near-identical alternatives, while preserving every difference
# >= 1e-11 nats (5 orders of magnitude below refine_F / CANONICAL_TOL).
_FLANK_SNAP = 1e11
_FLANK_MAX = 4.0e7
# Byte bound on cached (active_samples, c_first) beam-window metadata across K / state counts
# (evicted LRU; pure derived function of WindowBeam so misses recompute identically).
_BEAM_WINDOW_META_MAX_BYTES = 256 << 20


def _beam_meta_bytes(entry) -> int:
    active, c_first = entry
    return 256 + int(active.nbytes) + int(c_first.nbytes)


def _snap_flank(arr: np.ndarray) -> np.ndarray:
    """Canonical byte-stable representation of an effective flank array."""
    if arr.size == 0:
        return np.empty(arr.shape, np.int64)
    if np.all(np.isfinite(arr)) and float(np.max(np.abs(arr))) <= _FLANK_MAX:
        return np.rint(arr * _FLANK_SNAP).astype(np.int64)
    return np.ascontiguousarray(arr + 0.0, np.float64)


def _shift_rows(arr: np.ndarray) -> np.ndarray:
    """Row-wise max-0 normalization safe against all-``-inf`` rows (no ``-inf - (-inf)`` NaNs)."""
    if arr.shape[1] == 0:
        return np.ascontiguousarray(arr + 0.0, np.float64)
    m = np.max(arr, axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (arr - m) + 0.0


@kernel(overloads="f64[2], f64[1]", cache=True, parallel=False, nogil=True)
def clamp_entering(msg, costs):
    """Apply exact idempotent per-homologue transition T_c to msg[s] for each sample s
    with finite switch cost c = costs[s] (max-0 normalized, +0.0 canonicalized). O(S Q)."""
    samples, states = msg.shape
    K = pair_founders(states)
    out = np.empty((samples, states), np.float64)
    if states == 0:
        return out
    R = np.empty(K, np.float64)
    for s in range(samples):
        row = out[s]
        top = msg[s, 0]
        for q in range(1, states):
            v = msg[s, q]
            if v > top:
                top = v
        if math.isfinite(top):
            for q in range(states):
                row[q] = (msg[s, q] - top) + 0.0
        else:
            for q in range(states):
                row[q] = msg[s, q] + 0.0
        c = costs[s]
        if c < np.inf:
            transition(row, c, R)
            for q in range(states):
                row[q] = row[q] + 0.0
    return out


def _clamp_entering(msg: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """Wrapper ensuring writable C-contiguous float64 inputs for clamp_entering."""
    m = np.ascontiguousarray(msg, np.float64)
    if not m.flags.writeable:
        m = m.copy()
    c = np.ascontiguousarray(costs, np.float64)
    if not c.flags.writeable:
        c = c.copy()
    return clamp_entering(m, c)


def digest(*parts) -> bytes:
    """Content key of fixed-shape numerical inputs, including array dtype/shape."""
    key = hashlib.blake2b(digest_size=16)
    for part in parts:
        if isinstance(part, np.ndarray):
            key.update(repr((part.dtype.str, part.shape)).encode())
            key.update(np.ascontiguousarray(part).tobytes())
        else:
            key.update(repr(part).encode() + b"|")
    return key.digest()


def label_frame(rows, left=None, right=None):
    """Window row order, inverse founder map and unordered-pair state map.

    Distinct local rows determine a unique founder order. Equal local rows (IBD
    founders inside the window) break ties using permutation-invariant signatures
    of the effective flanks (homozygous diagonal entries, then sorted partner
    pair entries), falling back to founder index only on exact symmetry. Equal
    complete framed keys always identify the same problem under one permutation.
    No row aliases or block-specific permutations enter the comparison.
    """
    founders = len(rows)
    row_keys = [rows[f].tobytes() for f in range(founders)]
    if left is None or right is None or len(set(row_keys)) == founders:
        order = np.asarray(sorted(range(founders), key=lambda f: (row_keys[f], f)), np.int64)
    else:
        counts: dict[bytes, int] = {}
        for rk in row_keys:
            counts[rk] = counts.get(rk, 0) + 1
        diag = [f * founders - f * (f - 1) // 2 for f in range(founders)]
        sig1: list[bytes] = [b""] * founders
        for f in range(founders):
            if counts[row_keys[f]] > 1:
                z = diag[f]
                sig1[f] = digest(row_keys[f], left[:, z], right[:, z])
        if len({(row_keys[f], sig1[f]) for f in range(founders)}) == founders:
            order = np.asarray(sorted(range(founders), key=lambda f: (row_keys[f], sig1[f], f)), np.int64)
        else:
            pair_idx = np.empty((founders, founders), np.int64)
            q = 0
            for i in range(founders):
                for j in range(i, founders):
                    pair_idx[i, j] = pair_idx[j, i] = q
                    q += 1
            counts2: dict[tuple[bytes, bytes], int] = {}
            for f in range(founders):
                k2 = (row_keys[f], sig1[f])
                counts2[k2] = counts2.get(k2, 0) + 1
            sig2: list[bytes] = [b""] * founders
            for f in range(founders):
                if counts2[(row_keys[f], sig1[f])] > 1:
                    nbrs = sorted(
                        digest(row_keys[g], sig1[g], left[:, int(pair_idx[f, g])], right[:, int(pair_idx[f, g])])
                        for g in range(founders)
                        if g != f
                    )
                    sig2[f] = digest(sig1[f], nbrs)
            order = np.asarray(sorted(range(founders), key=lambda f: (row_keys[f], sig1[f], sig2[f], f)), np.int64)
    position = np.empty(founders, np.int64)
    position[order] = np.arange(founders)
    lo, hi = np.minimum(order[:, None], order), np.maximum(order[:, None], order)
    index = lo * founders - lo * (lo - 1) // 2 + hi - lo
    states = np.ascontiguousarray(index[np.triu_indices(founders)], np.int64)
    return order, position, states


def store_bytes(founders, beam_spans, long_spans, bridge_spans, *, long_correction=LONG_CORRECTION_MIN):
    """Dimension-only residence bound (bytes); see PolishStores for the formula."""
    k = int(founders)
    beam = sum(512 + k * (640 + 8 * w) for w in beam_spans)
    gains = 0
    step = max(1, int(long_correction) // 2)
    # At most one long beam offer per focal; across relabellings all K donors
    # can enter its corrections. One more offer per focal covers bridge gains.
    for w in long_spans:
        candidates = k * (2 + k * ((w + step - 1) // step))
        gains += 512 + candidates * (256 + 8 * w)
    gains += sum(512 + k * (256 + 8 * w) for w in bridge_spans)
    bridge = sum(512 + (w + 1) * (512 + 8 * w) for w in bridge_spans)
    return int(beam + gains + bridge + 512)


def search_store_bytes(
    founders,
    blocks,
    templates,
    *,
    long_window=LONG_WINDOW_MAX,
    long_stride=None,
    long_correction=LONG_CORRECTION_MIN,
):
    """Store residence for the component's fixed beam templates and long windows."""
    # Import at call time: proposals imports costs, which imports search_store_bytes.
    from .proposals import symmetric_window_starts

    lw = int(long_window)
    ls = max(1, lw // 4) if long_stride is None else max(1, int(long_stride))
    starts = symmetric_window_starts(blocks, lw, ls)
    long = [min(blocks, a + lw) - a for a in starts]
    return store_bytes(
        founders,
        [c - a for _, a, c in templates] + long,
        long,
        [c - a for kind, a, c in templates if kind == "fine"],
        long_correction=long_correction,
    )


class PolishStores:
    """Last local problems of one polish fit's forward-first search, never recorded.

    Evidence/sample order, masks, prepared rows, binning, context alphabets,
    emissions, map costs, K and numerical/search controls are fixed by ownership.
    Each slot is replaced on an input miss; nothing crosses fits, K or resume.
    Only forward-oriented gains are stored, including after a reverse sweep.
    Beam results use a single window founder frame; scalar gains additionally
    name the mapped focal and actual candidate rows. Bridge selections retain
    plain labels because precursor/pair ties read founder indices. Long-repair
    variants are regenerated each time, never stored as a selected answer.

    Size bound per fit, independent of sweep count: for K founders, beam-template
    widths U_t, long-window block widths W_l, fine bridge widths V_b and
    J(w) = ceil(w / max(1, LONG_CORRECTION // 2)), at most
    sum_t [512 + K(640 + 8 U_t)]
    + sum_l [512 + K(2 + K J(W_l))(256 + 8 W_l)]
    + sum_b [1024 + K(256 + 8 V_b) + (V_b + 1)(512 + 8 V_b)]
    + 512 bytes. Metadata allowances include Python containers and digest keys;
    candidate rows are int64 bytes. The long bound includes every possible donor
    across index-tied relabellings, not just the two selected in one invocation.
    Overlapping long/bridge gain slots are counted twice conservatively. Beam
    spans count fine and coarse units; bridge spans count blocks. Hash collisions
    have the usual content-digest qualification. No full flank array is retained.
    Temporary frames/key gathers are covered by the numerical working set.

    share (set by the owning search, else None): the component's PolishShare. A slot
    miss then consults the answers of every polish fit of the component under the same
    complete content key (the primary's answers serve an alternative that meets the
    identical framed problem), and every slot write is offered to it. The share is
    bounded separately (PolishShare); the slots keep this bound.
    """

    def __init__(self, beam=None, *, meta_limit=_BEAM_WINDOW_META_MAX_BYTES):
        self.beam = {}
        self.gains = {}
        self.bridge = {}
        self.share = None
        self._beam_source = beam
        self._beam_window_meta = OrderedDict()
        self._beam_window_meta_bytes = 0
        self._beam_window_meta_limit = max(0, int(meta_limit))

    def _beam_window(self, kind, a, c, states):
        """Cached (active_samples int64, first_bin_switch_costs float64) for beam template (kind, a, c)."""
        token = (kind, int(a), int(c), int(states))
        if self.share is not None:
            found = self.share._get_beam_meta(token)
            if found is not None:
                return found
        else:
            found = self._beam_window_meta.get(token)
            if found is not None:
                self._beam_window_meta.move_to_end(token)
                return found
        wb = self._beam_source
        if kind == "fine":
            A, C = int(a), int(c)
        else:
            groups = wb.coarse[0]
            A, C = int(groups[int(a)][0]), int(groups[int(c) - 1][1])
        lo, hi = int(wb.bin_offsets[A]), int(wb.bin_offsets[C])
        sub_inf = wb.informative[:, lo:hi]
        active = np.flatnonzero(sub_inf.any(axis=1)).astype(np.int64)
        q = int(states)
        if len(active):
            j0 = lo + np.argmax(sub_inf[active], axis=1)
            rhos = np.asarray(wb.rho[active, j0], dtype=np.float64)
            c_first = np.empty(len(active), np.float64)
            zero = rhos == 0.0
            one = rhos == 1.0
            mid = ~(zero | one)
            c_first[zero] = np.inf
            c_first[one] = 0.0
            if np.any(mid):
                rm = rhos[mid]
                c_first[mid] = np.log1p(-rm * (1.0 - 1.0 / q)) - np.log(rm) + np.log(q)
        else:
            c_first = np.empty(0, np.float64)
        entry = (active, c_first)
        if self.share is not None:
            self.share._put_beam_meta(token, entry)
        else:
            size = _beam_meta_bytes(entry)
            limit = self._beam_window_meta_limit
            if token in self._beam_window_meta:
                self._beam_window_meta.move_to_end(token)
            elif size <= limit:
                while self._beam_window_meta and self._beam_window_meta_bytes + size > limit:
                    _, old = self._beam_window_meta.popitem(last=False)
                    self._beam_window_meta_bytes -= _beam_meta_bytes(old)
                self._beam_window_meta[token] = entry
                self._beam_window_meta_bytes += size
        return entry

    def beam_problem(self, kind, a, c, width, convention, X, left, right):
        """Framed key and founder maps of a beam template (a/c are unit indices).

        Effective boundary signature:
        - Restricts to samples with at least one informative bin in [A, C) (inactive samples add an
          identical path-independent constant that cancels from every offer contrast and gap).
        - Clamps left[s] to max(left[s] - max(left[s]), -bin_cost(rho, s, j_first(s), Q)), which is
          algebraically exact for beam_template (every entry below -c_first is immediately clamped at
          j_first and cannot win any sum-max against the c_first-Lipschitz box upper bound).
        - Snaps 1-4 ULP block-normalisation noise and uses flank-aware label_frame for IBD ties.
        """
        wb = self._beam_source
        if wb is not None and left.shape[0] == wb.n_samples:
            active, c_first = self._beam_window(kind, a, c, left.shape[1])
            l_sub = left[active]
            r_sub = right[active]
            if len(active):
                l_eff = np.maximum(_shift_rows(l_sub), -c_first[:, None]) + 0.0
                r_eff = _shift_rows(r_sub)
            else:
                l_eff = np.empty((0, left.shape[1]), np.float64)
                r_eff = np.empty((0, right.shape[1]), np.float64)
        else:
            if left.shape[0]:
                l_eff = _shift_rows(left)
                r_eff = _shift_rows(right)
            else:
                l_eff = np.empty((0, left.shape[1]), np.float64)
                r_eff = np.empty((0, right.shape[1]), np.float64)
        l_sig = _snap_flank(l_eff)
        r_sig = _snap_flank(r_eff)
        order, position, states = label_frame(X, l_sig, r_sig)
        key = digest(kind, int(a), int(c), int(width), bool(convention), X[order], l_sig[:, states], r_sig[:, states])
        return key, order, position

    def _name(self, table):
        return "beam" if table is self.beam else "gains" if table is self.gains else "bridge"

    def lookup(self, table, slot, key):
        """Last answer in this slot, dropping the previous problem on a miss; on a miss, the
        component's shared answer to the identical keyed problem (installed in the slot)."""
        entry = table.get(slot)
        if entry is not None:
            if entry[0] == key:
                return entry[1]
            del table[slot]
        if self.share is None:
            return None
        found = self.share.get(self._name(table), key)
        if found is not None:
            table[slot] = key, found
        return found

    def put(self, table, slot, key, value):
        """Replace this slot's answer and offer it to the component's share."""
        table[slot] = key, value
        if self.share is not None:
            self.share.put(self._name(table), key, value)

    def gain_table(self, slot, key):
        """Scalar answers for this window problem, replaced together on a miss."""
        entry = self.gains.get(slot)
        if entry is not None:
            if entry[0] == key:
                return entry[1]
            del self.gains[slot]
        if self.share is None:
            table = {}
            self.gains[slot] = key, table
            return table
        table = self.share.get_or_create_gains(key)
        self.gains[slot] = key, table
        return table


def _answer_bytes(value) -> int:
    """Residence estimate of a stored answer: array payloads plus 64 bytes per object."""
    if isinstance(value, np.ndarray):
        return 128 + int(value.nbytes)
    if isinstance(value, (tuple, list)):
        return 64 + 8 * len(value) + sum(_answer_bytes(item) for item in value)
    if isinstance(value, SharedGains):
        return 256 + sum(_answer_bytes(k) + _answer_bytes(v) for k, v in value.items())
    if isinstance(value, dict):
        return 256 + sum(_answer_bytes(k) + _answer_bytes(v) for k, v in value.items())
    if isinstance(value, (bytes, str)):
        return 64 + len(value)
    return 64


class SharedGains(dict):
    """A scalar-gain table held in the component's share: every new candidate charges its bytes there.

    All mutations and reads synchronize on ``share.lock`` so concurrent fits sharing one table never
    race on dict mutation or double-charge ``share.used``."""

    __slots__ = ("share", "token")

    def __init__(self, share, key):
        dict.__init__(self)
        self.share, self.token = share, ("gains", key)

    def __setitem__(self, key, value):
        delta = _answer_bytes(key) + 64
        with self.share.lock:
            fresh = not dict.__contains__(self, key)
            dict.__setitem__(self, key, value)
            if fresh:
                self.share._grow_locked(self.token, self, delta)

    def __getitem__(self, key):
        with self.share.lock:
            return dict.__getitem__(self, key)

    def get(self, key, default=None):
        with self.share.lock:
            return dict.get(self, key, default)

    def __contains__(self, key):
        with self.share.lock:
            return dict.__contains__(self, key)

    def __len__(self):
        with self.share.lock:
            return dict.__len__(self)

    def items(self):
        with self.share.lock:
            return list(dict.items(self))


class PolishShare:
    """Polish answers shared by every polish fit of one component attempt.

    Entries are the per-search slot answers (beam template answers in their window founder
    frame, scalar-gain tables, plain bridge trials) keyed by (table, the complete content
    digest of the slot's problem), exactly the keys under which a single search reuses them
    (RS15-RS17): an entry is the answer to the identical problem, whichever fit computed it.
    Concurrent polish fits may complete one gain table together: its values are pure
    functions of the same framed problem and candidate. Residence is bounded by ``limit``
    bytes (estimated from the held arrays and objects; a gain table is charged as it
    grows); least recently used entries are evicted first, which changes runtime only
    (an evicted answer still held by a search's slot stays valid there).
    """

    def __init__(self, limit, *, meta_limit=None):
        self.limit = max(0, int(limit))
        self.entries = OrderedDict()
        self.lock = threading.RLock()
        self.used = 0
        self.statistics = dict(calls=0, hits=0, evictions=0, peak_entry_bytes=0)
        self._beam_window_meta = OrderedDict()
        self._beam_window_meta_bytes = 0
        default_meta = min(self.limit, _BEAM_WINDOW_META_MAX_BYTES)
        self._beam_window_meta_limit = default_meta if meta_limit is None else min(self.limit, max(0, int(meta_limit)))

    def _get_beam_meta(self, token):
        with self.lock:
            found = self._beam_window_meta.get(token)
            if found is not None:
                self._beam_window_meta.move_to_end(token)
            return found

    def _put_beam_meta(self, token, entry):
        size = _beam_meta_bytes(entry)
        with self.lock:
            if token in self._beam_window_meta:
                self._beam_window_meta.move_to_end(token)
                return
            limit = min(self.limit, self._beam_window_meta_limit)
            if size > limit:
                return
            while self._beam_window_meta and (
                self._beam_window_meta_bytes + size > limit
                or self.used + self._beam_window_meta_bytes + size > self.limit
            ):
                _, old = self._beam_window_meta.popitem(last=False)
                self._beam_window_meta_bytes -= _beam_meta_bytes(old)
            while self.entries and self.used + self._beam_window_meta_bytes + size > self.limit:
                _, dropped = self.entries.popitem(last=False)
                self.used -= dropped[1]
                self.statistics["evictions"] += 1
            self._beam_window_meta[token] = entry
            self._beam_window_meta_bytes += size

    def get(self, name, key):
        with self.lock:
            self.statistics["calls"] += 1
            entry = self.entries.get((name, key))
            if entry is None:
                return None
            self.entries.move_to_end((name, key))
            self.statistics["hits"] += 1
            return entry[0]

    def get_or_create_gains(self, key):
        """Atomically fetch or install the single SharedGains table for ``key`` (no split-brain)."""
        token = ("gains", key)
        size = 128 + len(key) + 256
        with self.lock:
            self.statistics["calls"] += 1
            entry = self.entries.get(token)
            if entry is not None:
                self.entries.move_to_end(token)
                self.statistics["hits"] += 1
                return entry[0]
            table = SharedGains(self, key)
            if size <= self.limit:
                self.entries[token] = [table, size]
                self.used += size
                self._evict(keep=token)
                self.statistics["peak_entry_bytes"] = max(self.statistics["peak_entry_bytes"], self.used)
            return table

    def _evict(self, keep=None):
        while self.used + self._beam_window_meta_bytes > self.limit and self._beam_window_meta:
            _, old = self._beam_window_meta.popitem(last=False)
            self._beam_window_meta_bytes -= _beam_meta_bytes(old)
        while self.used + self._beam_window_meta_bytes > self.limit and self.entries:
            token = next(iter(self.entries))
            if token == keep:
                if len(self.entries) == 1:
                    _, size = self.entries.pop(token)
                    self.used -= size
                    self.statistics["evictions"] += 1
                    break
                self.entries.move_to_end(token)
                continue
            _, size = self.entries.pop(token)
            self.used -= size
            self.statistics["evictions"] += 1

    def put(self, name, key, value):
        size = 128 + len(key) + _answer_bytes(value)
        with self.lock:
            if (name, key) in self.entries or size > self.limit:
                return
            self.entries[(name, key)] = [value, size]
            self.used += size
            self._evict(keep=(name, key))
            self.statistics["peak_entry_bytes"] = max(self.statistics["peak_entry_bytes"], self.used)

    def _grow_locked(self, token, owner, size):
        entry = self.entries.get(token)
        if entry is None or (owner is not None and entry[0] is not owner):
            return  # Evicted or orphan: never charge a replacement entry sharing the same token.
        new_size = entry[1] + size
        if new_size > self.limit:
            # A single growing entry cannot bypass self.limit: evict it from the share (slots keep it locally).
            _, old_size = self.entries.pop(token)
            self.used -= old_size
            self.statistics["evictions"] += 1
            return
        entry[1] = new_size
        self.used += size
        self.entries.move_to_end(token)
        self._evict(keep=token)
        self.statistics["peak_entry_bytes"] = max(self.statistics["peak_entry_bytes"], self.used)

    def grow(self, token, size, owner=None):
        with self.lock:
            self._grow_locked(token, owner, size)

    def clear(self):
        with self.lock:
            self.entries.clear()
            self._beam_window_meta.clear()
            self._beam_window_meta_bytes = 0
            self.used = 0


class GainBook:
    """One invocation's forward-oriented view of the fit's scalar-gain windows.

    The framed current rows and exact forward flank at a / backward flank at c
    determine g_start and scale_sum by backward recursion over [a,c). Those
    redundant inputs need no separate key under block-normalised messages.
    Boundary reconstruction stays on the search thread; only digests and scalar
    tables survive this view. Donor screening and best-variant selection stay fresh.
    """

    def __init__(self, stores, X, fwd, bwd, *, entering=None, block_inf=None):
        self.stores, self.X, self.fwd, self.bwd = stores, X, fwd, bwd
        self.entering = entering
        self.block_inf = block_inf
        self.tables = {}

    def table(self, a, c):
        """Gain table and current-to-framed focal map of window [a,c)."""
        slot = int(a), int(c)
        if slot not in self.tables:
            left = self.fwd[a]
            right = self.bwd[c]
            if self.block_inf is not None:
                active = np.flatnonzero(self.block_inf[a:c].any(axis=0))
                l_sub = left[active]
                r_sub = right[active]
                costs = None if self.entering is None else self.entering[a, active]
            else:
                l_sub = left
                r_sub = right
                costs = None if self.entering is None else self.entering[a]
            if len(l_sub):
                l_eff = _clamp_entering(l_sub, costs) if costs is not None else _shift_rows(l_sub)
                r_eff = _shift_rows(r_sub)
            else:
                l_eff = np.empty((0, left.shape[1]), np.float64)
                r_eff = np.empty((0, right.shape[1]), np.float64)
            l_sig = _snap_flank(l_eff)
            r_sig = _snap_flank(r_eff)
            order, position, states = label_frame(self.X[:, a:c], l_sig, r_sig)
            key = digest(int(a), int(c), self.X[order, a:c], l_sig[:, states], r_sig[:, states])
            self.tables[slot] = self.stores.gain_table(slot, key), position
        return self.tables[slot]

    def candidate(self, cand):
        """Table and same-candidate key, without a cached variant choice."""
        a, c, focal, rows = cand
        table, position = self.table(a, c)
        return table, (int(position[focal]), np.asarray(rows, np.int64).tobytes())

    def lookup(self, cands):
        """Gains in current candidate order (None at misses), and miss indices."""
        values, missing = [], []
        for i, cand in enumerate(cands):
            table, key = self.candidate(cand)
            value = table.get(key)
            values.append(value)
            if value is None:
                missing.append(i)
        return values, missing

    def remember(self, cand, gain):
        """Retain only this candidate's scalar gain, in its window's frame."""
        table, key = self.candidate(cand)
        table[key] = float(gain)

    def window_key(self, a, c, focal, rows, gain, reverse=False):
        """Plain bridge key; index-dependent precursor/pair choices cannot map.

        Uses exact T_{entering[a]} clamping on fwd[a] (which commutes with founder
        transpositions and is self-adjoint against T-closed bwd[a]) and ULP snapping
        while retaining all samples (exchange_gains reads every sample's flank).
        """
        left = self.fwd[a]
        right = self.bwd[c]
        if left.shape[0]:
            l_eff = _clamp_entering(left, self.entering[a]) if self.entering is not None else _shift_rows(left)
            r_eff = _shift_rows(right)
        else:
            l_eff = np.empty((0, left.shape[1]), np.float64)
            r_eff = np.empty((0, right.shape[1]), np.float64)
        g_val = float(gain)
        g_key = int(round(g_val * _FLANK_SNAP)) if np.isfinite(g_val) and abs(g_val) <= _FLANK_MAX else g_val.hex()
        return digest(
            int(a),
            int(c),
            self.X[:, a:c],
            _snap_flank(l_eff),
            _snap_flank(r_eff),
            int(focal),
            np.asarray(rows, np.int64),
            g_key,
            bool(reverse),
        )
