"""Keep mutable family sums and versioned gain caches.

Method: docs/methods/relatedness.md.
"""

from __future__ import annotations

import numpy as np
from numba.typed import List

from ...core.concurrency import ThreadSource
from . import parameters as _rel_params
from .ancestry import DenseAncestryChild
from .class_kernels import (
    FAMILY,
    FAMILY_FAMILY,
    FAMILY_SAMPLE,
    SAMPLE,
    class_family_table,
    class_family_tasks,
    class_half_sib_tasks,
)
from .family_kernels import (
    alone_logliks,
    build_obs_sites,
    family_loglik_parallel,
    family_logliks,
    family_screen,
    family_screen_batch,
    family_screen_norm,
    family_site_ll_kernel,
    join_entries,
    join_entries_sparse,
    join_screen,
    join_screen_fused,
    join_screen_sparse,
    leave_entries,
    leave_entries_sparse,
    member_parent_logliks,
    posterior_screen,
    sample_screen,
    sample_screen_sparse,
    scan_child_structure,
    slot_gains,
    slot_screen,
)
from .keys import _evidence_ranks, _top_keyed
from .parameters import LOG_ZERO, FamilyParameters

_DEFAULT_FAMILY = FamilyParameters()


def _batch_ids(mask, *arrays):
    """Sorted distinct nonnegative IDs in time proportional to this batch, including empty slots."""
    if len(mask) <= sum(len(a) for a in arrays):
        for a in arrays:
            mask[a[a >= 0]] = True
        ids = np.flatnonzero(mask)
        mask[ids] = False
        return ids
    # Scanning N reusable mask entries per fixed-size pair batch introduces a cubic term.
    values = np.concatenate(arrays).astype(np.int64, copy=False)
    values = values[values >= 0]
    if not len(values):
        return values
    values.sort(kind="stable")  # fixed-width integer radix sort
    return values[np.r_[True, values[1:] != values[:-1]]]


class _Partition:
    """Mutable families over the run's samples (family indices are reused once a family empties), with the search's
    kept gains.

    version[f] changes with every change of family f (members, sums, slots); a kept value records the version it was
    computed for and is evaluated again once that differs. join[f, c]: the change of family f's log-likelihood when
    sample c joins it; leave[c]: the change of c's family's log-likelihood when c leaves it."""

    def __init__(
        self, C, logpi, logpost, parameters: FamilyParameters = _DEFAULT_FAMILY, threads: ThreadSource = 1,
        class_prior=None, composition=None, ranges=(),
    ):
        self.parameters = parameters
        # rl21 (two source populations): C holds the child terms over parental configuration pairs [N, M, G x G],
        # logpost each sample's configuration posterior [N, M, G] and class_prior the ancestry classes' log laws
        # over the configurations [K, M, G]. A latent slot is then the marginal over the classes (class_kernels) and
        # every gain is exact: no screen runs. None: one source, the Hardy-Weinberg law logpi and the screened kernels.
        self.class_prior = class_prior
        self._child_source = None
        self._post_source = None
        self._chunked_class = False
        self._map_mask: np.ndarray | None = None
        self._map_idx: np.ndarray | None = None
        if class_prior is not None:
            self.laws = np.ascontiguousarray(np.exp(class_prior))
            self.logw = np.full(class_prior.shape[0], -np.log(class_prior.shape[0]))
            # each sample's ancestry along the map under parents of given transmitted shares (ancestry.composition):
            # row 0 the genome, then one row per support unit
            self.composition = None  # terms without it (a test of the class kernels alone) add nothing
            if composition is not None:
                self.composition, self.class_type, self.sample_type = composition
                n_types = int(self.composition.shape[-1])
                self._class_type_weights = np.zeros((len(self.class_type), n_types), dtype=np.float64)
                self._class_type_weights[np.arange(len(self.class_type)), self.class_type] = 1.0
                if self.sample_type.ndim == 2:
                    self._sample_type_weights: np.ndarray | None = np.ascontiguousarray(
                        self.sample_type, dtype=np.float64
                    )
                else:
                    self._sample_type_weights = None
            self.span = {(0, C.shape[1]): 0, **{(int(lo), int(hi)): 1 + r for r, (lo, hi) in enumerate(ranges)}}
            self.span[(0, C.shape[1])] = 0  # a single unit that covers the genome is the genome
            if getattr(C, "is_lazy_ancestry", False):
                self._child_source = C
                self._chunked_class = True
            elif (
                not C.flags.writeable
                or int(C.nbytes) > int(_rel_params.ANCESTRY_CHILD_CACHE_BYTES)
                or getattr(logpost, "is_lazy_ancestry", False)
                or (not logpost.flags.writeable and int(logpost.nbytes) > int(_rel_params.ANCESTRY_CHILD_CACHE_BYTES))
            ):
                self._child_source = DenseAncestryChild(C)
                self._chunked_class = True
            if getattr(logpost, "is_lazy_ancestry", False):
                self._post_source = logpost
        # Read this caller-owned source at batch/sweep boundaries. A live source
        # refreshes the ambient kernel team as siblings return their CPUs.
        self.threads = threads
        self.C, self.logpi, self.logpost = C, logpi, logpost
        self.N, self.M = C.shape[0], C.shape[1]
        # Every live family contains a sample; even a split or an undone merge needs at most N slots.
        capacity = self.N
        self.empty_sum = np.empty((0, C.shape[2]))
        self.S = List([self.empty_sum for _ in range(capacity)])
        self.shared_sum = np.zeros(capacity, dtype=np.bool_)
        self.ll = np.zeros(capacity)
        self.slots = np.full((capacity, 2), -1, dtype=np.int64)
        self.members: list[list[int]] = [[] for _ in range(capacity)]
        self.of = np.full(self.N, -1, dtype=np.int64)
        self.free = list(range(capacity - 1, -1, -1))
        self.evidence_rank = _evidence_ranks(C)
        self.content_order = np.argsort(-self.evidence_rank, kind="stable")
        # Numerical gain of forming a singleton; deliberately separate from the evidence order.
        self.solo = np.empty(self.N)
        self.everyone = np.arange(self.N, dtype=np.int64)
        if class_prior is None:
            alone_logliks(C, logpi, self.solo)
        else:
            self.solo[:] = self.class_values(SAMPLE, self.everyone)
        self.clock = 0
        self.version = np.zeros(capacity, dtype=np.int64)
        self.join = np.zeros((capacity, self.N))
        self.join_at = np.full((capacity, self.N), -1, dtype=np.int64)
        self.leave = np.zeros(self.N)
        self.leave_at = np.full(self.N, -1, dtype=np.int64)
        self.singleton_keys = [((int(rank),), (-1, -1)) for rank in self.evidence_rank]
        self._live = None
        self._keys: dict[int, tuple[np.int64, tuple[tuple[int, ...], tuple[int, ...]]]] = {}  # f: (version, key)
        self._slot_logliks: dict[tuple[int, int], tuple[bytes, np.ndarray]] = {}  # (f, version) -> (mask_bytes, out)
        self._member_parent: dict[tuple[int, int], dict[int, float]] = {}  # (f, version)
        self._merge_pairs: dict[tuple[int, int, int, int], np.ndarray] = {}  # (f, version f, g, version g)
        self._agglom_latent: dict[int, int] = {}  # family -> version proven non-merging in agglomeration
        self._singleton_slot: dict[tuple[int, int], float] = {}  # (member, kept slot sample), for the fit
        self.slots_version = 0
        self._children_version = -1
        self._children_slots: np.ndarray | None = None  # families by sequenced parent, for the slots seen
        self._children: dict[int, list[int]] = {}
        self._posterior = None  # float32 genotype posteriors for the slot screen
        self._samples_screen = None  # samples' linear-domain terms for the join screen
        self._child_struct_ready = False
        self._sym_C = False
        self._obs_sparse: tuple[np.ndarray, np.ndarray] | None = None
        self._sparse_screen: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._empty_1d = np.empty(0, dtype=np.float64)
        self._site_lls = List([self._empty_1d for _ in range(capacity)])
        self._site_ll_at = np.full(capacity, -1, dtype=np.int64)
        self._C_ro: np.ndarray | None = None
        if class_prior is None and isinstance(C, np.ndarray):
            c_ro = C.view()
            c_ro.flags.writeable = False
            self._C_ro = c_ro
        self._held_mask: np.ndarray | None = None
        self._held_buf: np.ndarray | None = None
        self.estimate = np.zeros((capacity, self.N))  # the join screen's estimates of join, per row version
        self.estimate_at = np.full(capacity, -1, dtype=np.int64)
        self.screen_margin = self.parameters.screen_margin + self.parameters.screen_margin_per_site * self.M
        self.screen_rounding = 2 * (self.M + self.parameters.screen_padding) * self.parameters.screen_rounding
        if class_prior is not None:
            self.screen_margin = self.screen_rounding = 0.0  # the "estimates" are exact gains

    # --- ancestry classes (rl21) ---------------------------------------------------------------------------------

    def _class_batch(self, per_task_entries: int) -> int:
        # Bound per-call tables to both parameters.pair_batch and ~128 MiB even at the maximum 10 ancestry classes.
        byte_cap = max(1, (128 * 1024 * 1024) // max(1, per_task_entries * 8))
        return max(1, min(int(self.parameters.pair_batch), byte_cap))

    def _held_scratch(self, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cap = len(self.members)
        shape = (cap,) + table.shape[1:]
        if self._held_mask is None or len(self._held_mask) != cap:
            self._held_mask = np.zeros(cap, dtype=np.bool_)
        if self._held_buf is None or self._held_buf.shape != shape or self._held_buf.dtype != table.dtype:
            self._held_buf = np.empty(shape, dtype=table.dtype)
        return self._held_mask, self._held_buf

    def _prepare_held_buf(self, table: np.ndarray, family: np.ndarray, other: np.ndarray | None = None) -> np.ndarray:
        """Populate reusable [capacity, types, types] sums for families appearing in ``family`` (and ``other``)."""
        mask, buf = self._held_scratch(table)
        indices = (family,) if other is None else (family, other)
        present = _batch_ids(mask, *indices)
        for f in present.tolist():
            buf[f] = table[self.members[f]].sum(axis=0)
        return buf

    def _compact_nonneg(self, *arrays: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Map non-negative indices in ``[0, N)`` to ``0..U-1`` in O(len) / O(N + len), preserving ``< 0``."""
        total_len = sum(len(a) for a in arrays)
        if total_len == 0:
            return np.empty(0, dtype=np.int64), [np.empty(0, dtype=np.int64) for _ in arrays]
        if total_len <= 16:
            seen: dict[int, int] = {}
            uniq_list: list[int] = []
            mapped: list[np.ndarray] = []
            for arr in arrays:
                out_a = np.empty(len(arr), dtype=np.int64)
                for i, val in enumerate(arr.tolist()):
                    if val < 0:
                        out_a[i] = val
                    else:
                        loc = seen.get(val)
                        if loc is None:
                            loc = len(uniq_list)
                            seen[val] = loc
                            uniq_list.append(val)
                        out_a[i] = loc
                mapped.append(out_a)
            return np.asarray(uniq_list, dtype=np.int64), mapped
        cap = max(self.N, len(self.members))
        if self._map_mask is None or len(self._map_mask) != cap:
            self._map_mask = np.zeros(cap, dtype=np.bool_)
            self._map_idx = np.empty(cap, dtype=np.int64)
        mask = self._map_mask
        idx_map = self._map_idx
        assert idx_map is not None
        uniq = _batch_ids(mask, *arrays)
        if not len(uniq):
            return uniq, [np.require(arr, dtype=np.int64, requirements=("C", "W")) for arr in arrays]
        idx_map[uniq] = np.arange(len(uniq), dtype=np.int64)
        mapped = []
        for arr in arrays:
            if not len(arr):
                mapped.append(np.empty(0, dtype=np.int64))
            elif int(arr.min()) >= 0:
                mapped.append(np.require(idx_map[arr], dtype=np.int64, requirements=("C", "W")))
            else:
                mapped.append(
                    np.require(np.where(arr >= 0, idx_map[np.maximum(arr, 0)], arr), dtype=np.int64, requirements=("C", "W"))
                )
        return uniq, mapped

    def _member_csr(self, fam_ids: np.ndarray, prepared=None) -> tuple[np.ndarray, np.ndarray, int]:
        """Index members needed for this batch. A precomputed family occupies an empty slice."""
        member_off = np.empty(len(fam_ids) + 1, dtype=np.int64)
        member_off[0] = 0
        parts: list[list[int]] = []
        pos = 0
        ready = -1
        for i, fi in enumerate(fam_ids.tolist()):
            if prepared is not None and fi == prepared[0]:
                ready = i
                member_off[i + 1] = pos
                continue
            mem = self.members[fi]
            parts.append(mem)
            pos += len(mem)
            member_off[i + 1] = pos
        member_ids = np.asarray([c for mem in parts for c in mem], dtype=np.int64)
        return member_off, member_ids, ready

    @staticmethod
    def _class_site_step(n_sites: int, n_fams: int, n_samps: int, n_slots: int, classes: int, g_len: int, width: int) -> int:
        if n_sites <= 0:
            return 1
        per_site = max(1, (n_fams + n_samps) * width * 8 + (n_slots + classes) * g_len * 8)
        return min(n_sites, max(1, min(16_384, int(_rel_params.ANCESTRY_CHUNK_BYTES) // per_site)))

    def _fill_slot_chunk(self, slot_ids: np.ndarray, c_lo: int, c_hi: int, slot_buf: np.ndarray) -> None:
        if not len(slot_ids):
            return
        if self._post_source is not None:
            self._post_source.fill_samples(slot_ids, c_lo, c_hi, slot_buf)
        else:
            slot_buf[:, : c_hi - c_lo, :] = self.logpost[slot_ids, c_lo:c_hi]

    def _class_values_chunked(
        self, kind, kind_arr, f_chunk, o_chunk, sign_arr, su, sv, sl_chunk, lo: int, hi_idx: int,
        tab: np.ndarray, tab_tmp: np.ndarray | None, prepared=None,
    ) -> np.ndarray | None:
        assert self._child_source is not None
        classes, _, g_len = self.laws.shape
        width = int(self._child_source.width)
        n_sites = hi_idx - lo
        if n_sites <= 0:
            tab.fill(0.0)
            tab[sl_chunk[:, 0] >= 0, 1:, :] = LOG_ZERO
            tab[sl_chunk[:, 1] >= 0, :, 1:] = LOG_ZERO
            return tab_tmp
        empty_ids = np.empty(0, dtype=np.int64)
        if kind == SAMPLE:
            fam_ids = empty_ids
            samp_ids, (local_f,) = self._compact_nonneg(f_chunk)
            local_o = o_chunk
        elif kind == FAMILY:
            fam_ids, (local_f,) = self._compact_nonneg(f_chunk)
            samp_ids = empty_ids
            local_o = o_chunk
        elif kind == FAMILY_SAMPLE:
            fam_ids, (local_f,) = self._compact_nonneg(f_chunk)
            samp_ids, (local_o,) = self._compact_nonneg(o_chunk)
        else:
            fam_ids, (local_f, local_o) = self._compact_nonneg(f_chunk, o_chunk)
            samp_ids = empty_ids
        slot_ids, (local_u, local_v) = self._compact_nonneg(su, sv)
        n_fams, n_samps, n_slots = len(fam_ids), len(samp_ids), len(slot_ids)
        site_step = self._class_site_step(n_sites, n_fams, n_samps, n_slots, classes, g_len, width)
        if n_fams:
            member_off, member_ids, ready = self._member_csr(fam_ids, prepared)
            s_buf = np.empty((n_fams, site_step, width), dtype=np.float64)
            s_list = List([s_buf[i] for i in range(n_fams)])
        else:
            member_off = member_ids = empty_ids
            s_buf = None
            s_list = List([self.empty_sum])
        if n_samps:
            samp_off = np.arange(n_samps + 1, dtype=np.int64)
            c_buf = np.empty((n_samps, site_step, width), dtype=np.float64)
        else:
            samp_off = empty_ids
            c_buf = np.empty((0, 0, width), dtype=np.float64)
        slot_buf = np.empty((n_slots, site_step, g_len), dtype=np.float64) if n_slots else np.empty((0, 0, g_len), dtype=np.float64)
        laws_buf = np.empty((classes, site_step, g_len), dtype=np.float64)
        multi = n_sites > site_step
        if multi and tab_tmp is None:
            tab_tmp = np.empty(tab.shape, dtype=np.float64)
        for c_lo in range(lo, hi_idx, site_step):
            c_hi = min(hi_idx, c_lo + site_step)
            w = c_hi - c_lo
            if s_buf is not None:
                self._child_source.fill_family_sums(member_off, member_ids, c_lo, c_hi, s_buf)
                if ready >= 0:
                    s_buf[ready, :w] = prepared[1][c_lo:c_hi]
            if n_samps:
                self._child_source.fill_family_sums(samp_off, samp_ids, c_lo, c_hi, c_buf)
            self._fill_slot_chunk(slot_ids, c_lo, c_hi, slot_buf)
            laws_buf[:, :w, :] = self.laws[:, c_lo:c_hi, :]
            if c_lo == lo:
                class_family_tasks(
                    s_list, c_buf, kind_arr, local_f, local_o, sign_arr, local_u, local_v, laws_buf, slot_buf, 0, w, tab
                )
            else:
                assert tab_tmp is not None
                dst = tab_tmp[: tab.shape[0]]
                class_family_tasks(
                    s_list, c_buf, kind_arr, local_f, local_o, sign_arr, local_u, local_v, laws_buf, slot_buf, 0, w, dst
                )
                with np.errstate(over="ignore"):
                    tab += dst
        if multi:
            tab[sl_chunk[:, 0] >= 0, 1:, :] = LOG_ZERO
            tab[sl_chunk[:, 1] >= 0, :, 1:] = LOG_ZERO
        return tab_tmp

    def _class_half_sib_chunked(
        self, f_chunk: np.ndarray, s_chunk: np.ndarray, tab: np.ndarray, tab_tmp: np.ndarray | None, prepared=None,
    ) -> np.ndarray | None:
        assert self._child_source is not None
        classes, m_sites, g_len = self.laws.shape
        width = int(self._child_source.width)
        if m_sites <= 0:
            tab.fill(0.0)
            return tab_tmp
        fam_ids, (local_f, local_s) = self._compact_nonneg(f_chunk, s_chunk)
        n_fams = len(fam_ids)
        site_step = self._class_site_step(m_sites, n_fams, 0, 0, classes, g_len, width)
        member_off, member_ids, ready = self._member_csr(fam_ids, prepared)
        s_buf = np.empty((n_fams, site_step, width), dtype=np.float64)
        s_list = List([s_buf[i] for i in range(n_fams)])
        laws_buf = np.empty((classes, site_step, g_len), dtype=np.float64)
        if m_sites > site_step and tab_tmp is None:
            tab_tmp = np.empty(tab.shape, dtype=np.float64)
        for c_lo in range(0, m_sites, site_step):
            c_hi = min(m_sites, c_lo + site_step)
            w = c_hi - c_lo
            self._child_source.fill_family_sums(member_off, member_ids, c_lo, c_hi, s_buf)
            if ready >= 0:
                s_buf[ready, :w] = prepared[1][c_lo:c_hi]
            laws_buf[:, :w, :] = self.laws[:, c_lo:c_hi, :]
            if c_lo == 0:
                class_half_sib_tasks(s_list, local_f, local_s, laws_buf, 0, w, tab)
            else:
                assert tab_tmp is not None
                dst = tab_tmp[: tab.shape[0]]
                class_half_sib_tasks(s_list, local_f, local_s, laws_buf, 0, w, dst)
                tab += dst
        return tab_tmp

    def _class_family_table_chunked(self, f: int, u: int, v: int, table: np.ndarray) -> None:
        assert self._child_source is not None
        classes, m_sites, g_len = self.laws.shape
        width = int(self._child_source.width)
        table.fill(0.0)
        if m_sites <= 0:
            return
        slot_list: list[int] = []
        lu = -1
        lv = -1
        if u >= 0:
            lu = 0
            slot_list.append(u)
        if v >= 0:
            lv = 0 if v == u else len(slot_list)
            if v != u:
                slot_list.append(v)
        slot_ids = np.asarray(slot_list, dtype=np.int64)
        site_step = self._class_site_step(m_sites, 1, 0, len(slot_ids), classes, g_len, width)
        member_off, member_ids, _ = self._member_csr(np.array([f], dtype=np.int64))
        s_buf = np.empty((1, site_step, width), dtype=np.float64)
        slot_buf = np.empty((len(slot_ids), site_step, g_len), dtype=np.float64) if len(slot_ids) else np.empty((0, 0, g_len), dtype=np.float64)
        laws_buf = np.empty((classes, site_step, g_len), dtype=np.float64)
        chunk_tab = np.empty_like(table)
        for c_lo in range(0, m_sites, site_step):
            c_hi = min(m_sites, c_lo + site_step)
            w = c_hi - c_lo
            self._child_source.fill_family_sums(member_off, member_ids, c_lo, c_hi, s_buf)
            self._fill_slot_chunk(slot_ids, c_lo, c_hi, slot_buf)
            laws_buf[:, :w, :] = self.laws[:, c_lo:c_hi, :]
            class_family_table(s_buf[0], s_buf[0], 0.0, lu, lv, laws_buf, slot_buf, 0, w, chunk_tab)
            table += chunk_tab

    def class_values(self, kind, family, other=None, sign=1.0, slots=None, lo=0, hi=None, *, prepared=None):
        """float64 [T]: class-marginal family log-likelihoods of a batch (class_kernels.class_family_tasks) over
        sites [lo, hi): ``kind`` with families (or samples) ``family`` [T], ``other`` [T] where the kind reads it,
        ``sign`` of a sample's terms and ``slots`` [T, 2] (default: both latent). A latent slot is summed over the
        classes with their prior weights; a sequenced slot is its sample's one law. Evaluated in bounded batches
        (storage only; every task is independent and bit-identical to unbatched evaluation)."""
        family = np.asarray(family, dtype=np.int64).reshape(-1)
        n = len(family)
        if n == 0:
            return np.empty(0)
        other_arr = None if other is None else np.asarray(other, dtype=np.int64).reshape(-1)
        slots_arr = None if slots is None else np.broadcast_to(np.asarray(slots, dtype=np.int64), (n, 2))
        classes = self.laws.shape[0]
        hi_idx = self.M if hi is None else hi
        step = min(n, self._class_batch((2 if self._chunked_class else 1) * classes * classes))
        tables = np.empty((step, classes, classes))
        tab_tmp: np.ndarray | None = None
        kind_arr = np.full(step, kind, dtype=np.int64)
        sign_arr = np.full(step, float(sign))
        zero_other = np.zeros(step, dtype=np.int64) if other_arr is None else None
        default_slots = np.full((step, 2), -1, dtype=np.int64) if slots_arr is None else None
        default_col = np.full(step, -1, dtype=np.int64) if slots_arr is None else None
        fam_buf = None
        if n > step and self.composition is not None and kind != SAMPLE:
            row_idx = self.span[(int(lo), int(hi_idx))]
            fam_buf = self._prepare_held_buf(self.composition[row_idx], family, other_arr if kind == FAMILY_FAMILY else None)
        out = np.empty(n, dtype=np.float64)
        for b_lo in range(0, n, step):
            b_hi = min(n, b_lo + step)
            m = b_hi - b_lo
            f_chunk = np.require(family[b_lo:b_hi], dtype=np.int64, requirements=("C", "W"))
            o_chunk = (
                zero_other[:m]
                if other_arr is None
                else np.require(other_arr[b_lo:b_hi], dtype=np.int64, requirements=("C", "W"))
            )
            if slots_arr is None:
                assert default_slots is not None and default_col is not None
                sl_chunk = default_slots[:m]
                su = default_col[:m]
                sv = default_col[:m]
            else:
                sl_chunk = np.array(slots_arr[b_lo:b_hi], dtype=np.int64, copy=True)
                su = np.ascontiguousarray(sl_chunk[:, 0])
                sv = np.ascontiguousarray(sl_chunk[:, 1])
            tab = tables[:m]
            if self._chunked_class:
                tab_tmp = self._class_values_chunked(
                    kind, kind_arr[:m], f_chunk, o_chunk, sign_arr[:m], su, sv, sl_chunk, int(lo), int(hi_idx),
                    tab, tab_tmp, prepared,
                )
            else:
                class_family_tasks(
                    self.S, self.C, kind_arr[:m], f_chunk, o_chunk, sign_arr[:m],
                    su, sv, self.laws, self.logpost, lo, hi_idx, tab,
                )
            tab += np.where(sl_chunk[:, 0, None, None] < 0, self.logw[None, :, None], 0.0)
            tab += np.where(sl_chunk[:, 1, None, None] < 0, self.logw[None, None, :], 0.0)
            if self.composition is not None:
                tab += self._composition(kind, f_chunk, o_chunk, sign, sl_chunk, lo, hi_idx, fam_buf=fam_buf)
            flat = tab.reshape(m, -1)  # unused entries are LOG_ZERO: no weight
            top = flat.max(axis=1)
            out[b_lo:b_hi] = top + np.log(np.exp(flat - top[:, None]).sum(axis=1))
        return out

    def _held(self, kind, family, other, sign, row, *, fam_buf: np.ndarray | None = None):
        """float64 [T, types, types]: each task's sum over the samples it holds of their composition tables."""
        table = self.composition[row]
        if kind == SAMPLE:
            return table[family]
        family = np.asarray(family, dtype=np.int64).reshape(-1)
        n_idx = len(family)
        if n_idx == 0:
            return np.empty((0,) + table.shape[1:], dtype=table.dtype)
        if fam_buf is None:
            if n_idx == 1 and kind != FAMILY_FAMILY:
                out = table[self.members[int(family[0])]].sum(axis=0)[None]
                if kind == FAMILY_SAMPLE:
                    out = out + sign * table[other]
                return out
            other_idx = np.asarray(other, dtype=np.int64).reshape(-1) if kind == FAMILY_FAMILY else None
            buf = self._prepare_held_buf(table, family, other_idx)
        else:
            buf = fam_buf
        out = buf[family]
        if kind == FAMILY_SAMPLE:
            out = out + sign * table[other]
        elif kind == FAMILY_FAMILY:
            out = out + buf[other]
        return out

    def _composition(self, kind, family, other, sign, slots, lo, hi, *, fam_buf: np.ndarray | None = None):
        """float64 [T, K, K]: what the held samples' ancestry along the map says about each class pair of the
        task's slots (a latent slot: each class's transmitted share; a sequenced slot: its sample's continuous
        interpolated transmitted share)."""
        held = self._held(kind, family, other, sign, self.span[(int(lo), int(hi))], fam_buf=fam_buf)
        if bool(np.all(slots[:, 0] < 0)) and bool(np.all(slots[:, 1] < 0)):
            return held[:, self.class_type[:, None], self.class_type[None, :]]
        if self._sample_type_weights is None:
            u = np.where(slots[:, 0, None] < 0, self.class_type[None, :], self.sample_type[np.maximum(slots[:, 0], 0)][:, None])
            v = np.where(slots[:, 1, None] < 0, self.class_type[None, :], self.sample_type[np.maximum(slots[:, 1], 0)][:, None])
            return held[np.arange(len(family))[:, None, None], u[:, :, None], v[:, None, :]]
        wu = np.where(
            slots[:, 0, None, None] < 0,
            self._class_type_weights[None, :, :],
            self._sample_type_weights[np.maximum(slots[:, 0], 0)][:, None, :],
        )
        wv = np.where(
            slots[:, 1, None, None] < 0,
            self._class_type_weights[None, :, :],
            self._sample_type_weights[np.maximum(slots[:, 1], 0)][:, None, :],
        )
        return np.einsum("bij,bki,blj->bkl", held, wu, wv)

    def class_half_sib_gains(self, first, second, *, prepared=None):
        """float64 [T]: the half-sib link gains of latent families first[t], second[t] (one shared latent parent,
        each of the three parents marginal over its own class), over all sites."""
        first = np.asarray(first, dtype=np.int64).reshape(-1)
        second = np.asarray(second, dtype=np.int64).reshape(-1)
        n = len(first)
        if not n:
            return np.empty(0)
        classes = self.laws.shape[0]
        step = min(n, self._class_batch((2 if self._chunked_class else 1) * classes * classes * classes))
        tables = np.empty((step, classes, classes, classes))
        tab_tmp: np.ndarray | None = None
        prior3 = (self.logw[:, None, None] + self.logw[None, :, None] + self.logw[None, None, :])[None]
        latent = np.full((step, 2), -1, dtype=np.int64) if self.composition is not None else None
        fam_buf = None
        if n > step and self.composition is not None:
            fam_buf = self._prepare_held_buf(self.composition[self.span[(0, self.M)]], first, second)
        out = np.empty(n, dtype=np.float64)
        for b_lo in range(0, n, step):
            b_hi = min(n, b_lo + step)
            m = b_hi - b_lo
            f_chunk = np.require(first[b_lo:b_hi], dtype=np.int64, requirements=("C", "W"))
            s_chunk = np.require(second[b_lo:b_hi], dtype=np.int64, requirements=("C", "W"))
            tab = tables[:m]
            if self._chunked_class:
                tab_tmp = self._class_half_sib_chunked(f_chunk, s_chunk, tab, tab_tmp, prepared)
            else:
                class_half_sib_tasks(self.S, f_chunk, s_chunk, self.laws, 0, self.M, tab)
            tab += prior3
            if self.composition is not None:
                assert latent is not None
                lat = latent[:m]
                tab += self._composition(FAMILY, f_chunk, f_chunk, 1.0, lat, 0, self.M, fam_buf=fam_buf)[:, :, :, None]
                tab += self._composition(FAMILY, s_chunk, s_chunk, 1.0, lat, 0, self.M, fam_buf=fam_buf)[:, :, None, :]
            flat = tab.reshape(m, -1)
            top = flat.max(axis=1)
            out[b_lo:b_hi] = top + np.log(np.exp(flat - top[:, None]).sum(axis=1)) - self.ll[f_chunk] - self.ll[s_chunk]
        return out

    def class_pair_entries(self, first, second, *, merged=None):
        """float64 [T]: the latent full-sib merge gain of each family pair when positive and above its half-sib link
        gain, else -inf (the agglomeration's entries, exact)."""
        first, second = np.array(first, dtype=np.int64).reshape(-1), np.array(second, dtype=np.int64).reshape(-1)
        # After a merge, every pair contains the same growing family. Rebuilding its sum
        # in each fixed-size batch costs O(N³ M / batch) over a chain of N merges. Store
        # one sum (440 bytes/site packed) only if the row can span multiple batches.
        # The other families are disjoint and each occurs once, so each merge now
        # visits O(N M) member-sites including both full and half-sib evaluations.
        prepared = None
        if merged is not None and self._chunked_class and self.M:
            limit = self._class_batch(2 * self.laws.shape[0] ** 3)
            if len(first) > limit:
                assert self._child_source is not None
                offsets, members, _ = self._member_csr(np.array([merged], dtype=np.int64))
                table = np.empty((1, self.M, int(self._child_source.width)), dtype=np.float64)
                self._child_source.fill_family_sums(offsets, members, 0, self.M, table)
                prepared = merged, table[0]
        full = self.class_values(FAMILY_FAMILY, first, second, prepared=prepared) - self.ll[first] - self.ll[second]
        entry = np.full(len(first), -np.inf)
        positive = np.flatnonzero(full > self.parameters.gain_tolerance)
        if len(positive):
            half = self.class_half_sib_gains(first[positive], second[positive], prepared=prepared)
            entry[positive] = np.where(full[positive] > half, full[positive], -np.inf)
        return entry

    def slot_classes(self, families):
        """(int64 [F, 2], float64 [F]): each listed family's most probable class per latent slot (-1 for a sequenced
        slot) and that class pair's posterior probability (the classes' prior weights are equal)."""
        classes = self.laws.shape[0]
        best = np.full((len(families), 2), -1, dtype=np.int64)
        probability = np.ones(len(families))
        for j, f in enumerate(families):
            u, v = (int(s) for s in self.slots[f])
            if u >= 0 and v >= 0:
                continue
            table = np.empty((classes if u < 0 else 1, classes if v < 0 else 1))
            if self._chunked_class:
                self._class_family_table_chunked(int(f), u, v, table)
            else:
                class_family_table(self.S[f], self.S[f], 0.0, u, v, self.laws, self.logpost, 0, self.M, table)
            if self.composition is not None:
                table += self._composition(
                    FAMILY, np.asarray([f]), np.asarray([f]), 1.0, np.asarray([[u, v]]), 0, self.M
                )[0][: table.shape[0], : table.shape[1]]
            weights = np.exp(table - table.max())
            if u < 0 and v < 0:
                # Rank unordered events. Each off-diagonal event has two disjoint orders.
                weights = np.triu(weights) + np.triu(weights.T, k=1)
            a, b = np.unravel_index(int(np.argmax(weights)), weights.shape)
            probability[j] = weights[a, b] / weights.sum()
            best[j] = (a if u < 0 else -1, b if v < 0 else -1)
        return best, probability

    # --- single class-marginal evaluations (rl21) -----------------------------------------------------------------

    def joined(self, g, c):
        """Family g's class-marginal log-likelihood with sample c added (its slots as they are)."""
        return float(self.class_values(FAMILY_SAMPLE, [g], [c], 1.0, self.slots[g])[0])

    def left(self, f, c):
        """Family f's class-marginal log-likelihood without its member c (its slots as they are)."""
        return float(self.class_values(FAMILY_SAMPLE, [f], [c], -1.0, self.slots[f])[0])

    def slotted(self, f, other, p):
        """Family f's class-marginal log-likelihood with slot samples ``other`` (-1: latent) and p."""
        return float(self.class_values(FAMILY, [f], slots=(other, p))[0])

    def screen_error(self, magnitude):
        """The bound on a screen estimate's error for a gain whose log-likelihoods have summed absolute values
        ``magnitude`` (see self.parameters.screen_margin)."""
        return self.screen_margin + self.screen_rounding * magnitude

    # --- changes ------------------------------------------------------------------------------------------------

    def touch(self, f):
        self.clock += 1
        self.version[f] = self.clock
        if self._children_slots is not None and (
            self._children_slots[f, 0] != self.slots[f, 0] or self._children_slots[f, 1] != self.slots[f, 1]
        ):
            self.slots_version += 1
            self._children_slots = None

    def law(self, p):
        return self.logpi if p < 0 else self.logpost[p]

    def score(self, f):
        u, v = self.slots[f]
        if self.class_prior is not None:
            return float(self.class_values(FAMILY, [f], slots=(u, v))[0])
        return family_loglik_parallel(self.S[f], self.S[f], 0.0, self.law(u), self.law(v), 0, self.M)

    def singleton_slot_loglik(self, c, u):
        """One-member family c with slot sample u and one latent slot, kept across both searches of this fit.

        This likelihood depends only on c and u, not on the partition or its family versions.
        """
        key = (int(c), int(u))
        value = self._singleton_slot.get(key)
        if value is None and self.class_prior is not None:
            value = float(self.class_values(SAMPLE, [c], slots=(u, -1))[0])
            self._singleton_slot[key] = value
        if value is None:
            value = family_loglik_parallel(self.C[c], self.C[c], 0.0, self.logpost[u], self.logpi, 0, self.M)
            self._singleton_slot[key] = value
        return value

    def own_sum(self, f):
        """Detach child terms or a saved start sum before an in-place update."""
        if self._chunked_class:
            return
        if self.shared_sum[f]:
            self.S[f] = self.S[f].copy()
            self.shared_sum[f] = False

    def sum_members(self, f):
        """Member sum(axis=0) in bounded site slices, retaining member and reduction order.

        A singleton's child terms already are its sum (family_terms emits +0 at neutral cells). Borrow that row;
        multi-member rows are owned. Slice only the non-reduced site axis so NumPy adds members in the same order.
        """
        if self._chunked_class:
            return
        members = self.members[f]
        if len(members) == 1:
            self.S[f] = self.C[members[0]]
            self.shared_sum[f] = True
            return
        width = self.C.shape[2]
        out = np.empty((self.M, width))
        step = max(1, self.parameters.sum_bytes // (len(members) * width * 8))
        for lo in range(0, self.M, step):
            out[lo : lo + step] = self.C[members, lo : lo + step].sum(axis=0)
        self.S[f] = out
        self.shared_sum[f] = False

    def new_family(self, members):
        f = self.free.pop()
        self.members[f] = sorted(members, key=lambda c: -self.evidence_rank[c])
        self.slots[f] = -1
        self.sum_members(f)
        for c in members:
            self.of[c] = f
        self.ll[f] = self.score(f)
        self.touch(f)
        self._live = None
        return f

    def singletons(self):
        """new_family([c]) for every sample c in content order (a one-member family's sums are its member's terms,
        and its log-likelihood is the member alone with latent parents, ``solo``)."""
        self._agglom_latent.clear()
        for c in self.content_order:
            c = int(c)
            f = self.free.pop()
            self.members[f] = [c]
            self.slots[f] = -1
            if not self._chunked_class:
                self.S[f] = self.C[c]
                self.shared_sum[f] = True
            self.of[c] = f
            self.ll[f] = self.solo[c]
            self.touch(f)
        self._live = None

    def _release(self, f):
        self.members[f] = []
        self.slots[f] = -1
        self.S[f] = self.empty_sum
        self.shared_sum[f] = False
        self._site_lls[f] = self._empty_1d
        self._site_ll_at[f] = -1
        self.ll[f] = 0.0
        self.free.append(f)
        self.touch(f)
        self._live = None

    def live(self):
        if self._live is None:
            self._live = np.asarray([f for f in range(len(self.members)) if self.members[f]], dtype=np.int64)
        return self._live

    def move(self, c, g):
        """Move sample c out of its family into family g (g < 0: a new one-member family); returns c's family."""
        f = int(self.of[c])
        self.members[f].remove(c)
        if self.members[f]:
            if not self._chunked_class:
                self.own_sum(f)
                self.S[f] -= self.C[c]
            self.ll[f] = self.score(f)
            self.touch(f)
        else:
            self._release(f)
        if g < 0:
            return self.new_family([c])
        self.members[g].append(c)
        self.members[g].sort(key=lambda c: -self.evidence_rank[c])
        if not self._chunked_class:
            self.own_sum(g)
            self.S[g] += self.C[c]
        self.of[c] = g
        self.ll[g] = self.score(g)
        self.touch(g)
        return g

    def merge(self, f, g, parents):
        for c in self.members[g]:
            self.of[c] = f
        self.members[f] = sorted(self.members[f] + self.members[g], key=lambda c: -self.evidence_rank[c])
        if not self._chunked_class:
            self.own_sum(f)
            self.S[f] += self.S[g]
        self._release(g)
        self.slots[f] = parents
        self.ll[f] = self.score(f)
        self.touch(f)

    def snapshot(self, keep=False):
        """The families (members, parent slots, free indices), to be restored later; ``keep``: also the kept gains
        and the families' sums, so that a family restored to identical sums keeps them."""
        kept = None
        if keep:
            live = self.live()
            if self._chunked_class:
                saved_s = {
                    int(f): (tuple(self.members[f]), (int(self.slots[f, 0]), int(self.slots[f, 1])))
                    for f in live
                }
            else:
                self.shared_sum[live] = True
                saved_s = {int(f): self.S[f] for f in live}
            kept = dict(
                S=saved_s,
                version=self.version.copy(),
                join={int(f): self.join[f].copy() for f in live},
                join_at={int(f): self.join_at[f].copy() for f in live},
                estimate={int(f): self.estimate[f].copy() for f in live},
                estimate_at=self.estimate_at.copy(),
                leave=self.leave.copy(),
                leave_at=self.leave_at.copy(),
            )
        return [list(m) for m in self.members], self.slots.copy(), self.of.copy(), list(self.free), kept

    def restore(self, state):
        """Back to a snapshot: the family sums and log-likelihoods are computed again from the members."""
        self._children_slots = None
        self._site_ll_at[:] = -1
        for f in self.live():
            self.S[f] = self.empty_sum
            self.shared_sum[f] = False
            self.ll[f] = 0.0
            self.touch(f)
        members, slots, of, free, kept = state
        self.members, self.slots, self.of, self.free = [list(m) for m in members], slots.copy(), of.copy(), list(free)
        self.slots_version += 1
        self._live = None
        live = self.live()
        for f in live:
            self.sum_members(f)
        scores = np.empty(len(live))
        if self.class_prior is not None:
            scores[:] = self.class_values(FAMILY, live, slots=self.slots[live])
        else:
            family_logliks(self.S, self.slots, live, self.logpi, self.logpost, 0, self.M, scores)
        self.ll[live] = scores
        for f in live:
            saved = kept["S"].get(int(f)) if kept is not None else None
            same = (
                saved == (tuple(self.members[f]), (int(self.slots[f, 0]), int(self.slots[f, 1])))
                if self._chunked_class
                else (saved is not None and np.array_equal(saved.view(np.int64), self.S[f].view(np.int64)))
            )
            if same:
                # the same members, slots and sums as at the snapshot: what was kept for that version still holds
                self.version[f] = kept["version"][f]
                self.join[f] = kept["join"][f]
                self.join_at[f] = kept["join_at"][f]
                self.estimate[f] = kept["estimate"][f]
                self.estimate_at[f] = kept["estimate_at"][f]
                mine = np.asarray(self.members[f], dtype=np.int64)
                self.leave[mine] = kept["leave"][mine]
                self.leave_at[mine] = kept["leave_at"][mine]
            else:
                self.touch(f)

    # --- reads --------------------------------------------------------------------------------------------------

    def total(self):
        return float(sum(self.ll[f] for f in sorted(self.live(), key=self.key)))

    def ancestors(self, x):
        """Samples that are ancestors of x through sequenced parent slots."""
        seen, stack = set(), [x]
        while stack:
            for p in self.slots[self.of[stack.pop()]]:
                if p >= 0 and p not in seen:
                    seen.add(int(p))
                    stack.append(int(p))
        return seen

    def key(self, f):
        """Complete member evidence multiset, then parent evidence (latent = -1)."""
        cached = self._keys.get(int(f))
        if cached is not None and cached[0] == self.version[f]:
            return cached[1]
        key = (
            tuple(sorted((int(self.evidence_rank[c]) for c in self.members[f]), reverse=True)),
            tuple(sorted((int(self.evidence_rank[p]) if p >= 0 else -1 for p in self.slots[f]), reverse=True)),
        )
        self._keys[int(f)] = (self.version[f], key)
        return key

    def pair_key(self, f, g):
        """Unordered pair of complete family keys for a merge."""
        return tuple(sorted((self.key(f), self.key(g)), reverse=True))

    def blocked(self, g):
        """Samples that may not join family g: its sequenced parents and their ancestors (none may become its own
        ancestor)."""
        out = set()
        for p in self.slots[g]:
            if p >= 0:
                out.add(int(p))
                out |= self.ancestors(int(p))
        return out

    def _children_map(self) -> dict[int, list[int]]:
        """Families naming each sequenced parent sample in a slot (rebuilt when ``slots`` changes)."""
        if self._children_version != self.slots_version or self._children_slots is None:
            self._children_slots = self.slots.copy()
            self._children_version = self.slots_version
            self._children = {}
            for g, x in zip(*np.nonzero(self.slots >= 0), strict=False):
                self._children.setdefault(int(self.slots[g, x]), []).append(int(g))
        return self._children

    def descendants_of(self, seeds) -> set[int]:
        """Samples descending from any sample in ``seeds`` through sequenced parent slots."""
        children = self._children_map()
        if not children:
            return set()
        seen: set[int] = set()
        visited_families: set[int] = set()
        stack = [int(s) for s in seeds]
        while stack:
            x = stack.pop()
            for g in children.get(x, ()):
                if g in visited_families:
                    continue
                visited_families.add(g)
                for m in self.members[g]:
                    mi = int(m)
                    if mi not in seen:
                        seen.add(mi)
                        stack.append(mi)
        return seen

    def blocked_for_any(self, seeds) -> set[int]:
        """Union of ``blocked_for(c)`` over all ``c`` in ``seeds`` in a single O(N) traversal."""
        children = self._children_map()
        if not children:
            return set()
        out: set[int] = set()
        stack = [int(c) for c in seeds]
        seen = set(stack)
        while stack:
            x = stack.pop()
            for g in children.get(x, ()):
                if g not in out:
                    out.add(g)
                    for m in self.members[g]:
                        if m not in seen:
                            seen.add(m)
                            stack.append(m)
        return out

    def blocked_for(self, c):
        """The families sample c may not join (c in ``blocked``): those with a sequenced parent that is c or one of
        c's descendants."""
        return self.blocked_for_any((c,))

    def acyclic(self):
        """Whether no sample is its own ancestor through the sequenced parent slots."""
        return all(x not in self.ancestors(x) for x in range(self.N))

    def acyclic_with_parent(self, f, p):
        """acyclic() once p fills a free slot of family f, the graph being acyclic before: a new cycle would run
        through a new edge p -> member of f, so one exists exactly when a member of f is an ancestor of p."""
        return not (set(self.members[f]) & self.ancestors(p))

    # --- kept gains ---------------------------------------------------------------------------------------------

    def _ensure_child_structure(self) -> None:
        if self._child_struct_ready or self.class_prior is not None or self._C_ro is None:
            return
        sym_c, obs_counts = scan_child_structure(self._C_ro)
        self._sym_C = bool(sym_c)
        nnz = int(obs_counts.sum())
        if self.N > 0 and self.M > 0 and nnz * 2 < self.N * self.M:
            obs_off = np.empty(self.N + 1, dtype=np.int64)
            obs_off[0] = 0
            np.cumsum(obs_counts, out=obs_off[1:])
            obs_off_ro = obs_off.view()
            obs_off_ro.flags.writeable = False
            obs_sites = np.empty(nnz, dtype=np.int64)
            build_obs_sites(self._C_ro, obs_off_ro, obs_sites)
            obs_sites_ro = obs_sites.view()
            obs_sites_ro.flags.writeable = False
            self._obs_sparse = (obs_off_ro, obs_sites_ro)
        else:
            self._obs_sparse = None
        self._child_struct_ready = True

    def _ensure_site_lls(self, families: np.ndarray) -> None:
        if not len(families):
            return
        uniq = np.unique(families)
        for f in uniq.tolist():
            vf = int(self.version[f])
            if self._site_ll_at[f] == vf:
                continue
            buf = self._site_lls[f]
            if len(buf) != self.M:
                buf = np.empty(self.M, dtype=np.float64)
                self._site_lls[f] = buf
            u, v = self.slots[f]
            family_site_ll_kernel(self.S[f], self.law(u), self.law(v), buf)
            self._site_ll_at[f] = vf

    def sync_pairs(self, families, samples):
        """join[families[t], samples[t]] current (exact)."""
        families, samples = np.asarray(families, dtype=np.int64), np.asarray(samples, dtype=np.int64)
        stale = self.join_at[families, samples] != self.version[families]
        if not stale.any():
            return
        families, samples = families[stale], samples[stale]
        out = np.empty(len(families))
        if self.class_prior is not None:
            out[:] = self.class_values(FAMILY_SAMPLE, families, samples, 1.0, self.slots[families]) - self.ll[families]
        else:
            self._ensure_child_structure()
            if self._obs_sparse is not None and self._C_ro is not None:
                obs_off_ro, obs_sites_ro = self._obs_sparse
                self._ensure_site_lls(families)
                join_entries_sparse(
                    self.S, self._C_ro, self.slots, self._site_lls, self.logpi, self.logpost,
                    families, samples, obs_off_ro, obs_sites_ro, out,
                )
            else:
                join_entries(self.S, self.C, self.slots, self.ll, self.logpi, self.logpost, families, samples, out)
        self.join[families, samples] = out
        self.join_at[families, samples] = self.version[families]

    def sync_estimates(self, rows):
        """estimate[rows] current: the join screen's estimate of every sample's join gain, per family version."""
        rows = np.asarray(rows, dtype=np.int64)
        rows = rows[self.estimate_at[rows] != self.version[rows]]
        if not len(rows):
            return
        if self.class_prior is not None:
            # rl21: no screen; the estimates are the exact join gains of every sample, kept as such.
            # Chunk rows so temporary repeat/tile/slots arrays stay bounded alongside class_values' table batching.
            row_step = max(1, self._class_batch(self.laws.shape[0] ** 2) // max(1, self.N))
            for r_lo in range(0, len(rows), row_step):
                r_chunk = rows[r_lo : r_lo + row_step]
                families = np.repeat(r_chunk, self.N)
                exact = self.class_values(
                    FAMILY_SAMPLE, families, np.tile(self.everyone, len(r_chunk)), 1.0, self.slots[families]
                ).reshape(len(r_chunk), self.N) - self.ll[r_chunk][:, None]
                self.estimate[r_chunk] = exact
                self.estimate_at[r_chunk] = self.version[r_chunk]
                self.join[r_chunk] = exact
                self.join_at[r_chunk] = self.version[r_chunk][:, None]
            return
        self._ensure_child_structure()
        budget = max(1, int(_rel_params.ANCESTRY_CHUNK_BYTES))
        if self._samples_screen is not None:
            n, G, nsum = self._samples_screen
            h, H = np.empty(self.M), np.empty((self.M, 9))
            for g in rows:
                u, v = self.slots[g]
                family_screen(self.S[g], self.law(u), self.law(v), h, H)
                join_screen(
                    self.S[g], self.law(u), self.law(v), h, H, h.sum() - self.ll[g], self.C, n, G, nsum, self.estimate[g]
                )
                self.estimate_at[g] = self.version[g]
            return
        if self._obs_sparse is not None and self._C_ro is not None:
            obs_off_ro, obs_sites_ro = self._obs_sparse
            nnz = len(obs_sites_ro)
            cols = 6 if self._sym_C else 9
            if self._sparse_screen is not None or (self.N * self.M * 44 <= budget and nnz * (8 + 4 * cols) <= budget):
                if self._sparse_screen is None:
                    n_vals = np.empty(nnz, dtype=np.float64)
                    g_vals = np.empty((nnz, cols), dtype=np.float32)
                    nsum = np.empty(self.N, dtype=np.float64)
                    sample_screen_sparse(self._C_ro, obs_off_ro, obs_sites_ro, self._sym_C, n_vals, g_vals, nsum)
                    n_ro = n_vals.view()
                    n_ro.flags.writeable = False
                    g_ro = g_vals.view()
                    g_ro.flags.writeable = False
                    ns_ro = nsum.view()
                    ns_ro.flags.writeable = False
                    self._sparse_screen = (n_ro, g_ro, ns_ro)
                n_ro, g_ro, ns_ro = self._sparse_screen
                H_norm = np.empty((self.M, cols), dtype=np.float64)
                for g in rows.tolist():
                    u, v = self.slots[g]
                    sll = self._site_lls[g]
                    if len(sll) != self.M:
                        sll = np.empty(self.M, dtype=np.float64)
                        self._site_lls[g] = sll
                    family_screen_norm(self.S[g], self.law(u), self.law(v), H_norm, sll, self._sym_C)
                    self._site_ll_at[g] = self.version[g]
                    join_screen_sparse(
                        self.S[g], self.law(u), self.law(v), H_norm, sll, self._C_ro,
                        n_ro, g_ro, ns_ro, obs_off_ro, obs_sites_ro, self._sym_C, self.estimate[g],
                    )
                    self.estimate_at[g] = self.version[g]
                return
        if self.N * self.M * 44 <= budget:
            n, G = np.empty((self.N, self.M)), np.empty((self.N, self.M, 9), dtype=np.float32)
            sample_screen(self.C, n, G)
            self._samples_screen = (n, G, n.sum(axis=1))
            n, G, nsum = self._samples_screen
            h, H = np.empty(self.M), np.empty((self.M, 9))
            for g in rows:
                u, v = self.slots[g]
                family_screen(self.S[g], self.law(u), self.law(v), h, H)
                join_screen(
                    self.S[g], self.law(u), self.law(v), h, H, h.sum() - self.ll[g], self.C, n, G, nsum, self.estimate[g]
                )
                self.estimate_at[g] = self.version[g]
            return
        # AUDIT-05:153: avoid retaining persistent 44 N M sample screen arrays (n, G) above ANCESTRY_CHUNK_BYTES.
        # Deduplicate so duplicate stale family IDs are evaluated once.
        rows = np.unique(rows)
        # For 1-2 dirty rows, evaluate exact join_entries directly (zero screen RAM, exact cache hit).
        if len(rows) <= 2:
            families = np.repeat(rows, self.N)
            samples = np.tile(self.everyone, len(rows))
            exact_flat = np.empty(len(families), dtype=np.float64)
            if self._obs_sparse is not None and self._C_ro is not None:
                obs_off_ro, obs_sites_ro = self._obs_sparse
                self._ensure_site_lls(rows)
                join_entries_sparse(
                    self.S, self._C_ro, self.slots, self._site_lls, self.logpi, self.logpost,
                    families, samples, obs_off_ro, obs_sites_ro, exact_flat,
                )
            else:
                join_entries(self.S, self.C, self.slots, self.ll, self.logpi, self.logpost, families, samples, exact_flat)
            exact = exact_flat.reshape(len(rows), self.N)
            self.estimate[rows] = exact
            self.estimate_at[rows] = self.version[rows]
            self.join[rows] = exact
            self.join_at[rows] = self.version[rows][:, None]
            return
        # For >= 3 rows, stream C directly in 64-site L1 tiles with zero N*step scratch copies (F149).
        assert self._C_ro is not None
        sym_c = bool(self._sym_C)
        cols = 6 if sym_c else 9
        per_row_bytes = max(1, self.M * (cols + 1) * 8 + self.N * 8)
        r_step = max(1, min(len(rows), budget // per_row_bytes))
        for r_lo in range(0, len(rows), r_step):
            r_chunk = rows[r_lo : r_lo + r_step]
            r_list = r_chunk.tolist()
            n_r = len(r_list)
            s_rows = List([self.S[g] for g in r_list])
            au_rows = List([self.law(int(self.slots[g, 0])) for g in r_list])
            av_rows = List([self.law(int(self.slots[g, 1])) for g in r_list])
            h_rows = np.empty((n_r, self.M), dtype=np.float64)
            H_rows = np.empty((n_r, self.M, cols), dtype=np.float64)
            family_screen_batch(s_rows, au_rows, av_rows, sym_c, h_rows, H_rows)
            bases = np.ascontiguousarray(h_rows.sum(axis=1) - self.ll[r_chunk], dtype=np.float64)
            out_batch = np.empty((n_r, self.N), dtype=np.float64)
            join_screen_fused(s_rows, au_rows, av_rows, H_rows, h_rows, bases, self._C_ro, sym_c, out_batch)
            self.estimate[r_chunk] = out_batch
        self.estimate_at[rows] = self.version[rows]

    def sync_leave(self, samples):
        samples = np.asarray(samples, dtype=np.int64)
        if not len(samples):
            return
        families = self.of[samples]
        stale = self.leave_at[samples] != self.version[families]
        if not stale.any():
            return
        samples, families = samples[stale], families[stale]
        single = np.asarray([len(self.members[f]) == 1 for f in families], dtype=np.bool_)
        out = np.empty(len(samples))
        if self.class_prior is not None:
            out[:] = -self.ll[families]
            many = ~single
            out[many] += self.class_values(
                FAMILY_SAMPLE, families[many], samples[many], -1.0, self.slots[families[many]]
            )
        else:
            self._ensure_child_structure()
            if self._obs_sparse is not None and self._C_ro is not None:
                obs_off_ro, obs_sites_ro = self._obs_sparse
                self._ensure_site_lls(families[~single])
                leave_entries_sparse(
                    self.S, self._C_ro, self.slots, self.ll, self._site_lls, self.logpi, self.logpost,
                    families, samples, single, obs_off_ro, obs_sites_ro, out,
                )
            else:
                leave_entries(
                    self.S, self.C, self.slots, self.ll, self.logpi, self.logpost, families, samples, single, out
                )
        self.leave[samples] = out
        self.leave_at[samples] = self.version[families]

    def leave_gain(self, c):
        """Log-likelihood change of c's family when c leaves it."""
        self.sync_leave([c])
        return self.leave[c]

    def slot_logliks(self, f, allowed):
        """float64 [N]: family f's log-likelihood with its free slot filled by sample p (slot_gains), for every allowed
        p whose value may be within the tolerance of the largest (NaN for the others), kept for f's version and
        allowed mask. A screen (family_kernels.slot_screen) estimates every allowed p; only those whose estimate plus
        its error bound reaches the largest estimate minus its bound, less the tolerance, are evaluated exactly: they
        include the largest value and every value tied with it."""
        allowed = np.asarray(allowed, dtype=np.bool_)
        if not allowed.any():
            return np.full(self.N, np.nan)
        mask_bytes = allowed.tobytes()
        key = (int(f), int(self.version[f]))
        cached = self._slot_logliks.get(key)
        if cached is not None and cached[0] == mask_bytes:
            return cached[1]
        if self.class_prior is not None:
            k = int(np.flatnonzero(self.slots[f] == -1)[0])
            candidates = np.flatnonzero(allowed)
            slots = np.stack([np.full(len(candidates), int(self.slots[f][1 - k])), candidates], axis=1)
            out = np.full(self.N, np.nan)
            out[candidates] = self.class_values(FAMILY, np.full(len(candidates), f), slots=slots)
            self._slot_logliks[key] = (mask_bytes, out)
            return out
        k = int(np.flatnonzero(self.slots[f] == -1)[0])
        law = self.law(int(self.slots[f][1 - k]))
        if self._posterior is None:
            self._posterior = np.empty((self.N, self.M, 3), dtype=np.float32)
            posterior_screen(self.logpost, self._posterior)
        estimate = np.empty(self.N)
        slot_screen(self.S[f], law, self._posterior, self.logpost, estimate)
        estimate[~allowed] = -np.inf
        error = self.screen_error(np.abs(np.where(allowed, estimate, 0.0)) + 2 * abs(self.ll[f]))
        exact = allowed & (estimate + error >= (estimate - error).max() - self.parameters.gain_tolerance)
        out = np.empty(self.N)
        slot_gains(self.S[f], law, self.logpost, exact, out)
        self._slot_logliks[key] = (mask_bytes, out)
        return out

    def member_parent(self, f):
        """{member p: family f's log-likelihood without p and with p in its free slot}, kept for f's version."""
        key = (int(f), int(self.version[f]))
        out = self._member_parent.get(key)
        if out is None:
            k = int(np.flatnonzero(self.slots[f] == -1)[0])
            members = np.asarray(self.members[f], dtype=np.int64)
            values = np.empty(len(members))
            if self.class_prior is not None:
                slots = np.stack([np.full(len(members), int(self.slots[f][1 - k])), members], axis=1)
                values[:] = self.class_values(FAMILY_SAMPLE, np.full(len(members), f), members, -1.0, slots)
            else:
                member_parent_logliks(
                    self.S[f], self.C, members, self.law(int(self.slots[f][1 - k])), self.logpost, values
                )
            out = dict(zip(members.tolist(), values, strict=False))
            self._member_parent[key] = out
        return out

    def prune(self, keep_versions=()):
        """Forget kept offers of family versions that no longer exist (other than ``keep_versions``)."""
        current = {(int(f), int(self.version[f])) for f in self.live()} | set(keep_versions)
        for cache in (self._slot_logliks, self._member_parent):
            for key in [key for key in cache if key not in current]:
                del cache[key]
        self._merge_pairs = {
            key: value
            for key, value in self._merge_pairs.items()
            if (key[0], key[1]) in current and (key[2], key[3]) in current
        }

    def targets(self, c, exclude=(), *, blocked_included: bool = False):
        """The live families sample c may move to: not its own, not ``exclude``, none it is a parent of or blocked
        from (best_placement's candidates, in family order)."""
        live = self.live()
        if not len(live):
            return live
        drop = np.zeros(len(self.members), dtype=np.bool_)
        own = int(self.of[c])
        if 0 <= own < len(drop):
            drop[own] = True
        for g in exclude:
            gi = int(g)
            if 0 <= gi < len(drop):
                drop[gi] = True
        if not blocked_included:
            for g in self.blocked_for(c):
                drop[g] = True
        keep = ~drop[live] & (self.slots[live, 0] != c) & (self.slots[live, 1] != c)
        return live[keep]

    def near_best(self, c, targets):
        """Boolean [len(targets)]: the targets whose join gain for c may lie within the tolerance of c's best placement
        (another family or alone), by the screen: every join gain within the tolerance of the best, and the best, is
        among them (each estimate is within its error bound, join_error, of the exact gain)."""
        estimate = self.estimate[targets, c]
        if not len(targets):
            return np.zeros(0, dtype=np.bool_)
        error = self.join_error(targets, c, estimate)
        return estimate + error >= max(self.solo[c], (estimate - error).max()) - self.parameters.gain_tolerance

    def join_error(self, families, samples, estimate):
        """screen_error of join estimates (families joined by samples; -inf estimates excluded): the magnitudes are
        the family's, the joined family's and the sample's own log-likelihoods."""
        ll = np.abs(self.ll[families])
        joined = np.abs(self.ll[families] + np.where(np.isfinite(estimate), estimate, 0.0))
        return self.screen_error(ll + joined + np.abs(self.solo[samples]))

    def merge_error(self, first, second, estimate):
        """screen_error of merge or half-sib-link estimates of family pairs: the magnitudes are the two families' and
        the merged (or linked) families' log-likelihoods."""
        ll_f, ll_g = self.ll[first], self.ll[second]
        merged = np.abs(ll_f + ll_g + np.where(np.isfinite(estimate), estimate, 0.0))
        return self.screen_error(np.abs(ll_f) + np.abs(ll_g) + merged)

    def prefetch_near_best(self, samples):
        """Exact join gains near each listed sample's best placement (best_placement's), in one batch."""
        families, columns = [], []
        for c in samples:
            targets = self.targets(c)
            self.sync_estimates(targets)
            near = targets[self.near_best(c, targets)]
            families.append(near)
            columns.append(np.full(len(near), c, dtype=np.int64))
        if families:
            self.sync_pairs(np.concatenate(families), np.concatenate(columns))

    def best_placement(self, c, exclude=(), *, blocked_included: bool = False):
        """(gain, target) of moving c out of its family to its best valid other family or a new one (target -1): the
        change of the objective. A target whose sequenced parents descend from c is not valid. Join gains are
        evaluated exactly near the best only (the others cannot tie with it or exceed it; NaN here)."""
        leave = self.leave_gain(c)
        targets = self.targets(c, exclude, blocked_included=blocked_included)
        self.sync_estimates(targets)
        near = self.near_best(c, targets)
        self.sync_pairs(targets[near], np.full(int(near.sum()), c, dtype=np.int64))
        joins = np.full(len(targets), np.nan)
        joins[near] = self.join[targets[near], c]
        alone = leave + self.solo[c]
        values = np.concatenate(([alone], leave + joins))
        if alone >= float(np.nanmax(values)) - self.parameters.gain_tolerance:
            return float(alone), -1

        def keyed(j):
            return self.key(int(targets[j - 1]))

        j = _top_keyed(values, keyed, self.parameters.gain_tolerance)
        return float(values[j]), int(targets[j - 1])


__all__ = []
