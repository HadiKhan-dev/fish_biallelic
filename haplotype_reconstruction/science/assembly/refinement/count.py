"""Count pass of one component: converged count decisions between converged fixed-K fits.

Owns count rounds and continuation order; never selects a storage route or inspects free memory.
The deletion closure keeps its per-pass state and bootstrap labels visibly ordered.
Method: docs/methods/founder_refinement.md#count-pass (RC09–RC17).

Count rule (assembly/count_rule, shared with the join): a decision between a larger panel X+ and a
smaller X- keeps X+ iff the founder gate (count_rule.founder_gate) admits X+ (signed sum_{r in absent(X+, X-)}
G_free(r | X-) exceeds the decision's path-code threshold C_K, aggregating a dropped founder's residual evidence even
when refit X- fragments it across several absent rows; when X- re-links rows (at least two absent rows) and every row
of X+ passes the self-gate against its siblings (X+ without r), also open on intermediate L1 components feeding L2 to
prevent short-span IBD-chimera compression in refit X-, and on wider spans when restoring the 1-D mosaic's switch cost
sum_{r in absent(X+, X-)} G_free(r | X-) + mean_{r in absent(X+, X-)} sw1(r | X-) exceeds C_K; asked only when the path-code test would
keep X+; a round the optimistic bound would skip runs unless every row passes the gate at C_K) and the path-code test
passes on
the total per-sample gain d_s = F_s(X+) - F_s(X-) (sum_s d_s > C_K; t_K = 0 here because refinement's map_normalisers
already include each informative sample's -2 log K start prior) AND on its sequence part q_s = F_s(X+) - F_s(X+^sigma)
(sum_s q_s > C_K); C_K: count_rule.criterion (the founder path code of the component's prepared rows).
The shadow X+^sigma
replaces every cell (block, row) of X+ that a reference panel does not use by the reference's row
nearest to it at that block. Under the symmetric null (_symmetric_decision), the reference is X+
minus each member of its own canonical death tie class (its best unrefitted one-founder deletions,
founders without a private cell first), in both directions, so the same two endpoints get the same
decision whichever was the incumbent; X+ is kept only if every member's test keeps it, and a
reference disagreement takes the smaller K with ambiguity; opposed shadows
withhold the larger K without forcing bootstrap ambiguity. A
founder without a private cell (every cell another founder uses at that block) owns no sequence:
q = 0 exactly when X+ holds one. Otherwise q is the exact shadow difference; equally near
replacements form a factored family. A rejected total needs only the incumbent. A passing total
uses the complete family if it fits. On overflow it uses a bounded subset that includes the
incumbent and records count_unverified. A rejecting evaluated member withholds the larger count.
An unevaluated configuration does not create biological ambiguity. As in the join, there is no near-identity
shortcut: a near-identical founder that owns a private cell pays C_K from its differing sites.
Switch savings alone never justify a founder.

Pass: X_K = C(start); deletion rounds screen eligible candidates (founders without a private
cell when present, otherwise every founder). When more than ``deletion_screen_cap`` candidates
are eligible, each candidate's unrefitted score F0(X \\ d) is evaluated via the shared score
ledger. Retain the top ``deletion_screen_cap`` candidates plus members sharing the cap-th
candidate's ``refine_F`` tie class (capped at ``2 * deletion_screen_cap`` total in deterministic
mirror-symmetric canonical order, together with the explicit round-local self-gate ``argmin G_free`` or
prescreen-rejected tie class when failing C_K, capped to the same limit at zero extra Viterbi cost).
Include low-distinctness candidates. If only one eligible deletion remains outside
this union and the union is below twice the screen cap, refit it too. The
best-F refit is decided; a rejection ends step-1 deletions; K >= 2. Once
``deletion_gallop_start`` consecutive single-founder drops are accepted, deletion closure
switches to refitted galloping and binary search on K using twin-proof K - step starts
(greedy private-cell elimination recomputed after each drop, twin-safe top-F0, and skip variants),
the cumulative path-code threshold
C_{K, step} = sum_{j = K - step + 1}^K C_j, and an unconditional single-step overshoot guard against
K - step + 1 whenever an accepted batch probe has K - step + 1 < K. Post-gallop step-1 confirmation
runs at most ``deletion_gallop_start`` consecutive drops before re-entering galloping (capped at
``DELETION_GALLOP_MAX_REENTRIES`` re-entries so total rounds stay O(log K)). There is no
zero-gain cleanup before the ordinary count decision.

Ties (fits are in canonical founder order, so founder indices are content ranks): the refit
is the content-smallest member (deleted founder's path, or sorted tuple of deleted paths for
batch probes) of the best tie class of endpoint F, using tie_rules.quantum("refine_F", F).
Evaluate the other members with the same symmetric null and shared weights, retaining their
endpoint and shadow families. The best-F keep compares F with max(TOL, quantum); nothing is restored from it.
Refinement never increases K: fixed-K fits preserve K and count rounds only delete rows.
Each count round scores O(K) unrefitted deletions and fits O(1) screened candidates
(O(N L K^3) per round, since fixed-K fitting is O(N L K^3) with factored dominance caching;
an exact all-tied F0 cut class is capped at 2 * deletion_screen_cap in deterministic mirror-symmetric order).
Galloping and binary search bound the closure to O(log K) rounds, with intermediate step >= 2 probes
capping per-unit canonical fixing probes to O(1), giving an O(N L K^3 log K) whole-pass bound
(fixed-K search iterations, canonical window binary search and continuation histories are
additional factors). See docs/developer/costs.md for observed round counts.
An optimistic block-option bound (option_scores) may skip a round
only when it proves the decision and its non-ambiguity for every candidate (a deletion round's
bootstrap band through count_criterion.deletion_bound_excludes' joint lower-tail bound). The count rule
reads the informative samples only (workspace.count_samples, the count tests' S): every
other sample's F_s is exactly 0 for every panel. The decisions choose K; the panel kept at that
K is the end of the adopted deletions. The best-F converged fit computed at K during the pass is
only a candidate of the terminal comparison (_terminal_candidates), which reads the returned
panel's own F tie class (_terminal_family): a same-K fit above that class is not adopted, no
panel is restored.
The chosen K is the working set of the next join; deletion stops at K = 2.

Incoming roots (count_pass): a whole-span family of the join gives alternative starting panels of equal join
likelihood. Each distinct converged start runs its own complete count history. The only
merge is at an identical, unambiguous converged start. Matching rows between different panels
does not establish that a deletion remains supported (D07-18). Fit-ledger reuse applies to
identical requests across histories, including the already computed start fit.
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import math
import struct
import threading
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from numba import prange
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.assembly import CountDecisionRecord, CountPass
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import kernel, ro_view
from ..count_rule.interval import (
    analytic_dirichlet_quantile,
    omission_ceiling,
    chernoff_polytope_lower_bound,
)

from ..prepared import ASSEMBLY_CODES
from ..pairs import founder_maxima
from .. import orders as tie_rules
from ..count_rule import criterion as count_criterion
from ..count_rule import geometry as count_geometry
from ..count_rule.founder_gate import FounderGate, _gate_uncertainty_band
from ..count_rule.geometry import shadow_choices
from ..count_rule.parameters import CountRuleParameters
from ..count_rule.shadow_family import SHADOW_PRIOR, shadow_family_decision

_FOUNDER_GATE_ADMITS = FounderGate.admits
_FOUNDER_GATE_BOUND_SKIPS = FounderGate.bound_skips


def _is_unpatched_founder_gate(gate) -> bool:
    """True when ``gate`` is an unpatched ``FounderGate`` exposing pure ``prescreen_panel`` and ``panel_evidence``."""
    return (
        isinstance(gate, FounderGate)
        and "bound_skips" not in vars(gate)
        and type(gate).bound_skips is _FOUNDER_GATE_BOUND_SKIPS
    )
from .acceptance import TOL
from .capabilities import RefinementExecution
from .ledger import _FitTokenDict, _FitTokenList, panel_digest

if TYPE_CHECKING:
    from .fit import SweepEngine

from .objective import (
    SCORE_DOSAGE_BYTES,
    backward_sites,
    centred,
    forward_sites,
    forward_sites_direct,
    pair_code7,
    pair_dosages,
    row_max,
    selected_alleles,
    unordered_pairs,
)
from .overloads import overloads_for
from .parameters import (
    COUNT_BOUND_RELATIVE,
    COUNT_FANOUT_BYTES,
    DEFAULT_DELETION_GALLOP_START,
    DEFAULT_DELETION_SCREEN_CAP,
    DELETION_GALLOP_MAX_REENTRIES,
    FAMILY_BYTES,
    INTERMEDIATE_FIXING_PROBE_CAP,
    incoming_panel_cap,
)
from .reductions import panel_objective
from .window import _ro_win, capacity, cover, held, held_site, locate, samples_of, site_cost, site_logs, sites_of
from .work_limit import WindowWorkLimit
from .workspace import sample_ranges, sample_threads


# ------------------------------------------------------------------ optimistic count bound
def _window_lease(ws, founders: int):
    """Lease a reusable streaming window for ``founders`` on the calling thread when available."""
    windows = getattr(ws, "windows", None)
    lease = getattr(windows, "lease", None)
    return lease(int(founders)) if callable(lease) else nullcontext()


def resolve_branch_status(
    *,
    live_alternatives,
    unresolved_alternatives=(),
    overflow: bool = False,
    unresolved_continuation: bool = False,
    ambiguous_k: bool = False,
    branched: bool = True,
) -> str:
    """Derive ``CountPass.branch_status`` strictly from finalized alternatives and termination state."""
    if overflow:
        return "unresolved_budget"
    if unresolved_continuation or any(family.get("unresolved_search", True) for family in unresolved_alternatives):
        return "unresolved_count_continuation"
    if ambiguous_k:
        return "ambiguous_k"
    if live_alternatives:
        return "same_k_tie"
    return "resolved" if branched else "none"


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fused_step_flat(row, c, R, Rn, ec, flat_dos, row_off, scanned):
    """Fused transition + emission + founder-maxima scan reading an unmapped flat block dosage row."""
    K = len(R)
    if not scanned:
        founder_maxima(row, R)
    G = R[0]
    for x in range(1, K):
        G = max(G, R[x])
    both = G - 2.0 * c
    for x in range(K):
        Rn[x] = -np.inf
    q = 0
    for a in range(K):
        ra = R[a]
        m = Rn[a]
        for t in range(K - a):
            v = max(max(row[q + t], max(ra, R[a + t]) - c), both) + ec[flat_dos[row_off + q + t]]
            row[q + t] = v
            m = max(m, v)
            Rn[a + t] = max(Rn[a + t], v)
        Rn[a] = m
        q += K - a


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _emit_scan_flat(row, Rn, ec, flat_dos, row_off):
    """Centred emission + founder-maxima scan reading an unmapped flat block dosage row."""
    K = len(Rn)
    for x in range(K):
        Rn[x] = -np.inf
    q = 0
    for a in range(K):
        m = Rn[a]
        for t in range(K - a):
            v = row[q + t] + ec[flat_dos[row_off + q + t]]
            row[q + t] = v
            m = max(m, v)
            Rn[a + t] = max(Rn[a + t], v)
        Rn[a] = m
        q += K - a


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fused_step_mapped(row, c, R, Rn, ec, flat_dos, row_off, col_map, scanned):
    """Fused transition + emission + founder-maxima scan reading a column-mapped flat block dosage row."""
    K = len(R)
    if not scanned:
        founder_maxima(row, R)
    G = R[0]
    for x in range(1, K):
        G = max(G, R[x])
    both = G - 2.0 * c
    for x in range(K):
        Rn[x] = -np.inf
    q = 0
    for a in range(K):
        ra = R[a]
        m = Rn[a]
        for t in range(K - a):
            v = max(max(row[q + t], max(ra, R[a + t]) - c), both) + ec[flat_dos[row_off + col_map[q + t]]]
            row[q + t] = v
            m = max(m, v)
            Rn[a + t] = max(Rn[a + t], v)
        Rn[a] = m
        q += K - a


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _emit_scan_mapped(row, Rn, ec, flat_dos, row_off, col_map):
    """Centred emission + founder-maxima scan reading a column-mapped flat block dosage row."""
    K = len(Rn)
    for x in range(K):
        Rn[x] = -np.inf
    q = 0
    for a in range(K):
        m = Rn[a]
        for t in range(K - a):
            v = row[q + t] + ec[flat_dos[row_off + col_map[q + t]]]
            row[q + t] = v
            m = max(m, v)
            Rn[a + t] = max(Rn[a + t], v)
        Rn[a] = m
        q += K - a


@kernel(overloads=(), cache=True, nogil=True)
def _forward_sites_mapped_reference(row, flat_dos, dos_base, full_states, col_map, win, s, j0, j1, R, e):
    """_forward_sites_mapped() through the per-site accessors: the route of a stretch the window does not hold,
    and the reference of the direct route."""
    K = len(R)
    Rn = np.empty(K)
    ec = np.empty(ASSEMBLY_CODES)
    scanned = False
    for j in range(j0, j1):
        f, k, r = locate(win, s, j)
        if not site_logs(win, s, f, k, r, e):
            continue
        centred(e, ec)
        c = site_cost(win, s, f, k, r)
        row_off = dos_base + (j - j0) * full_states
        if c < np.inf:
            _fused_step_mapped(row, c, R, Rn, ec, flat_dos, row_off, col_map, scanned)
        else:
            _emit_scan_mapped(row, Rn, ec, flat_dos, row_off, col_map)
        for x in range(K):
            R[x] = Rn[x]
        scanned = True


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _forward_sites_mapped(row, flat_dos, dos_base, full_states, col_map, win, s, j0, j1, R, e):
    """forward_sites() reading from a flat ``O(R_b^2 * L_b)`` block dosage buffer via ``col_map``. A stretch the
    window holds (window.held) is read column by column; the values and their order are
    _forward_sites_mapped_reference()'s."""
    k, step, r = held(win, s, j0, j1)
    if step == 0:
        _forward_sites_mapped_reference(row, flat_dos, dos_base, full_states, col_map, win, s, j0, j1, R, e)
    else:
        K = len(R)
        Rn = np.empty(K)
        ec = np.empty(ASSEMBLY_CODES)
        costs = win[7]
        scanned = False
        for j in range(j0, j1):
            if held_site(win, r, k, ec):
                c = costs[r, k]
                row_off = dos_base + (j - j0) * full_states
                if c < np.inf:
                    _fused_step_mapped(row, c, R, Rn, ec, flat_dos, row_off, col_map, scanned)
                else:
                    _emit_scan_mapped(row, Rn, ec, flat_dos, row_off, col_map)
                for x in range(K):
                    R[x] = Rn[x]
                scanned = True
            k += step


@kernel(overloads=(), cache=True, nogil=True)
def _omission_pair_maps(full_rows, omit_rows):
    """int64 (len(omit_rows), q_sub): pair-state index maps omitting one row from ``full_rows``."""
    sub_rows = full_rows - 1
    q_sub = sub_rows * (sub_rows + 1) // 2
    full_pair = np.empty((full_rows, full_rows), np.int64)
    qi = 0
    for a in range(full_rows):
        for b in range(a, full_rows):
            full_pair[a, b] = qi
            full_pair[b, a] = qi
            qi += 1
    maps = np.empty((len(omit_rows), q_sub), np.int64)
    for oi in range(len(omit_rows)):
        rem = omit_rows[oi]
        qo = 0
        for a in range(full_rows):
            if a == rem:
                continue
            for b in range(a, full_rows):
                if b == rem:
                    continue
                maps[oi, qo] = full_pair[a, b]
                qo += 1
    return maps


@kernel(overloads=(), cache=True, nogil=True)
def _next_dosage_strip(offsets, block_rows, b0, blocks, win_cap):
    """Largest end block ``b1 <= blocks`` from ``b0`` fitting ``win_cap`` and ``SCORE_DOSAGE_BYTES``."""
    b1 = b0 + 1
    dos_total = (offsets[b1] - offsets[b0]) * (block_rows[b0] * (block_rows[b0] + 1) // 2)
    while b1 < blocks:
        next_sites = offsets[b1 + 1] - offsets[b0]
        next_dos = (offsets[b1 + 1] - offsets[b1]) * (block_rows[b1] * (block_rows[b1] + 1) // 2)
        if next_sites > win_cap or dos_total + next_dos > SCORE_DOSAGE_BYTES:
            break
        dos_total += next_dos
        b1 += 1
    return b1


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _fill_flat_dosages(leaves, offsets, block_rows, b0, b1):
    """Pack per-block ``pair_code7`` tables for ``[b0, b1)`` into ``(flat_dos, dos_base, dos_stride)``."""
    n_blk = b1 - b0
    dos_base = np.empty(n_blk, np.int64)
    dos_stride = np.empty(n_blk, np.int64)
    pos = 0
    for bi in range(n_blk):
        blk = b0 + bi
        r_b = block_rows[blk]
        q_b = r_b * (r_b + 1) // 2
        dos_base[bi] = pos
        dos_stride[bi] = q_b
        pos += (offsets[blk + 1] - offsets[blk]) * q_b
    flat_dos = np.empty(pos, np.int8)
    for bi in range(n_blk):
        blk = b0 + bi
        haps = leaves[blk]
        r_b = block_rows[blk]
        q_b = dos_stride[bi]
        base_b = dos_base[bi]
        length = offsets[blk + 1] - offsets[blk]
        p1, p2 = unordered_pairs(r_b)
        for j in prange(length):
            roff = base_b + j * q_b
            for q in range(q_b):
                flat_dos[roff + q] = pair_code7(haps[p1[q], j], haps[p2[q], j])
    return flat_dos, dos_base, dos_stride


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _row_pair_marginals(row, r_b, out_1, out_hom, ro, s):
    """Record ``max_v row(u, v) - max`` and ``row(u, u) - max`` for sample ``s`` at ``ro + u``; return max."""
    mb = row_max(row)
    for u in range(r_b):
        out_1[ro + u, s] = -np.inf
    q = 0
    for u in range(r_b):
        for t in range(r_b - u):
            v = row[q + t] - mb
            if v > out_1[ro + u, s]:
                out_1[ro + u, s] = v
            if v > out_1[ro + u + t, s]:
                out_1[ro + u + t, s] = v
            if t == 0:
                out_hom[ro + u, s] = v
        q += r_b - u
    return mb


@kernel(overloads=(), cache=True, nogil=True)
def _option_scores_task(
    task, samples, opt0, b0, target, del_q, opt_block, opt_removed, block_rows, offsets, dos_base, dos_stride, flat_dos, del_map, win, sigma
):
    """Score one flattened ``(option, sample)`` task of ``option_scores``."""
    opt = opt0 + task // samples
    s = task % samples
    block = opt_block[opt]
    bi = block - b0
    rem = opt_removed[opt]
    start = offsets[block]
    stop = offsets[block + 1]
    base_b = dos_base[bi]
    q_b = dos_stride[bi]
    e = np.empty(ASSEMBLY_CODES)
    if rem >= 0:
        row = np.zeros(del_q, np.float64)
        R = np.empty(target, np.float64)
        _forward_sites_mapped(row, flat_dos, base_b, q_b, del_map[rem], win, s, start, stop, R, e)
        sigma[opt, s] = row_max(row)
    else:
        r_b = block_rows[block]
        row = np.zeros(q_b, np.float64)
        R = np.empty(r_b, np.float64)
        dos_2d = flat_dos[base_b : base_b + (stop - start) * q_b].reshape((stop - start, q_b))
        forward_sites(row, dos_2d, start, win, s, start, stop, R, e)
        sigma[opt, s] = row_max(row)


@kernel(overloads=overloads_for(__name__, "option_scores"), cache=True, parallel=True, nogil=True)
def option_scores(leaves, offsets, win, target):
    """Optimistic per-sample block scores for the deletion round's summed bound.

    sigma[o] scores option o; option_offsets bounds each block's options. A block
    with target + 1 rows has one option per removed row, otherwise one containing
    every local row. A panel fixes one option per block for all samples together.
    Each sample's chain starts afresh at every block, using the target K's switch
    costs. Normalisers are added by the caller. Builds one O(R_b^2 * L_b) dosage
    table per block and parallelizes across flattened (option, sample) pairs.
    """
    samples = np.int64(samples_of(win))
    blocks = np.int64(len(leaves))
    option_offsets = np.zeros(blocks + 1, np.int64)
    block_rows = np.empty(blocks, np.int64)
    for block in range(blocks):
        rows = len(leaves[block])
        block_rows[block] = rows
        option_offsets[block + 1] = option_offsets[block] + (rows if rows == target + 1 else 1)
    total_options = option_offsets[blocks]
    sigma = np.empty((total_options, samples), np.float64)
    del_rows = target + 1
    del_q = np.int64(target * (target + 1) // 2)
    del_map = _omission_pair_maps(del_rows, np.arange(del_rows, dtype=np.int64))
    opt_block = np.empty(total_options, np.int64)
    opt_removed = np.empty(total_options, np.int64)
    for block in range(blocks):
        o0 = option_offsets[block]
        rows = block_rows[block]
        if rows == target + 1:
            for rem in range(rows):
                opt_block[o0 + rem] = block
                opt_removed[o0 + rem] = rem
        else:
            opt_block[o0] = block
            opt_removed[o0] = -1
    win_cap = capacity(win)
    zero = np.int64(0)
    fwd_flag = np.bool_(False)
    b0 = zero
    while b0 < blocks:
        b1 = _next_dosage_strip(offsets, block_rows, b0, blocks, win_cap)
        cover(win, offsets[b0], offsets[b1], zero, samples, fwd_flag)
        flat_dos, dos_base, dos_stride = _fill_flat_dosages(leaves, offsets, block_rows, b0, b1)
        opt0 = option_offsets[b0]
        opt1 = option_offsets[b1]
        n_opts = opt1 - opt0
        for task in prange(n_opts * samples):
            _option_scores_task(
                np.int64(task), samples, opt0, b0, target, del_q, opt_block, opt_removed, block_rows,
                offsets, dos_base, dos_stride, flat_dos, del_map, win, sigma,
            )
        b0 = b1
    return sigma, option_offsets


_option_scores_kernel = option_scores


def option_scores(leaves, offsets, win, target):
    """Python boundary normalising ``offsets`` and ``win`` to zero-copy read-only views."""
    return _option_scores_kernel(leaves, ro_view(offsets), _ro_win(win), target)


option_scores.__doc__ = _option_scores_kernel.__doc__
option_scores.kernel_declaration = _option_scores_kernel.kernel_declaration  # type: ignore[attr-defined]
option_scores.overloads = _option_scores_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=(), cache=True, nogil=True)
def _block_endpoints_task(
    task, samples, b0, sample_ids, block_rows, dos_stride, dos_base, offsets, row_off, flat_dos, win,
    m_blk, f1, f_hom, b1, b_hom, has_inf, first_cost,
):
    """Compute forward-end and backward-start allele summaries for one ``(block, sample)`` task."""
    bi = task // samples
    si = task % samples
    s = sample_ids[si]
    blk = b0 + bi
    r_b = block_rows[blk]
    q_b = dos_stride[bi]
    base_b = dos_base[bi]
    lo = offsets[blk]
    hi = offsets[blk + 1]
    ro = row_off[blk]
    row = np.zeros(q_b, np.float64)
    R = np.empty(r_b, np.float64)
    Rn = np.empty(r_b, np.float64)
    e = np.empty(ASSEMBLY_CODES)
    ec = np.empty(ASSEMBLY_CODES)
    first_j = -1
    last_j = -1
    seen = False
    k0, step, r = held(win, s, lo, hi)
    if step != 0:
        costs = win[7]
        kj = k0
        scanned = False
        for j in range(lo, hi):
            if held_site(win, r, kj, ec):
                cv = costs[r, kj]
                roff = base_b + (j - lo) * q_b
                if not seen:
                    first_j = j
                    first_cost[blk, si] = cv if cv < np.inf else 0.0
                    has_inf[blk, si] = True
                    seen = True
                    _emit_scan_flat(row, Rn, ec, flat_dos, roff)
                elif cv < np.inf:
                    _fused_step_flat(row, cv, R, Rn, ec, flat_dos, roff, scanned)
                else:
                    _emit_scan_flat(row, Rn, ec, flat_dos, roff)
                for x in range(r_b):
                    R[x] = Rn[x]
                scanned = True
                last_j = j
            kj += step
    else:
        scanned = False
        for j in range(lo, hi):
            fj, kj, rj = locate(win, s, j)
            if not site_logs(win, s, fj, kj, rj, e):
                continue
            centred(e, ec)
            cv = site_cost(win, s, fj, kj, rj)
            roff = base_b + (j - lo) * q_b
            if not seen:
                first_j = j
                first_cost[blk, si] = cv if cv < np.inf else 0.0
                has_inf[blk, si] = True
                seen = True
                _emit_scan_flat(row, Rn, ec, flat_dos, roff)
            elif cv < np.inf:
                _fused_step_flat(row, cv, R, Rn, ec, flat_dos, roff, scanned)
            else:
                _emit_scan_flat(row, Rn, ec, flat_dos, roff)
            for x in range(r_b):
                R[x] = Rn[x]
            scanned = True
            last_j = j
    m_blk[blk, si] = _row_pair_marginals(row, r_b, f1, f_hom, ro, si)
    # Exact backward pass through block blk with no transition before first_j.
    if first_j >= 0:
        for q in range(q_b):
            row[q] = 0.0
        owed = False
        owed_c = 0.0
        scanned = False
        if step != 0:
            costs = win[7]
            kj = k0 + (last_j - lo) * step
            for j in range(last_j, first_j - 1, -1):
                if held_site(win, r, kj, ec):
                    roff = base_b + (j - lo) * q_b
                    if owed:
                        _fused_step_flat(row, owed_c, R, Rn, ec, flat_dos, roff, scanned)
                    else:
                        _emit_scan_flat(row, Rn, ec, flat_dos, roff)
                    for x in range(r_b):
                        R[x] = Rn[x]
                    scanned = True
                    if j > first_j:
                        cv = costs[r, kj]
                        owed = cv < np.inf
                        owed_c = cv
                    else:
                        owed = False
                kj -= step
        else:
            for j in range(last_j, first_j - 1, -1):
                fj, kj, rj = locate(win, s, j)
                if not site_logs(win, s, fj, kj, rj, e):
                    continue
                centred(e, ec)
                roff = base_b + (j - lo) * q_b
                if owed:
                    _fused_step_flat(row, owed_c, R, Rn, ec, flat_dos, roff, scanned)
                else:
                    _emit_scan_flat(row, Rn, ec, flat_dos, roff)
                for x in range(r_b):
                    R[x] = Rn[x]
                scanned = True
                if j > first_j:
                    cv = site_cost(win, s, fj, kj, rj)
                    owed = cv < np.inf
                    owed_c = cv
                else:
                    owed = False
        _row_pair_marginals(row, r_b, b1, b_hom, ro, si)
    else:
        for u in range(r_b):
            b1[ro + u, si] = 0.0
            b_hom[ro + u, si] = 0.0


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _block_endpoints_samples(leaves, offsets, win, sample_ids):
    """Per-block forward-end and backward-start allele summaries for ``sample_ids`` only (A20-03).

    Avoids allocating and subsequently slicing full ``ws.samples`` arrays when ``view.rows`` is a subset.
    For each block b (with R_b local rows) and selected index si (sample s = sample_ids[si]):
      - M_blk[b, si] = max_q F_end[b](s, q) = max_q B_start[b](s, q)
      - f1[row_off[b] + u, si]    = max_v F_end[b](s, (u, v)) - M_blk[b, si] <= 0
      - f_hom[row_off[b] + u, si] = F_end[b](s, (u, u)) - M_blk[b, si] <= 0
      - b1[row_off[b] + u, si]    = max_v B_start[b](s, (u, v)) - M_blk[b, si] <= 0
      - b_hom[row_off[b] + u, si] = B_start[b](s, (u, u)) - M_blk[b, si] <= 0
      - c_cross[b, si] (b < B-1)  = finite switch cost entering first informative site of block b+1
                                    when block b also has an informative site for sample s, else 0.0.
    """
    all_samples = np.int64(samples_of(win))
    samples = np.int64(len(sample_ids))
    blocks = np.int64(len(leaves))
    row_off = np.zeros(blocks + 1, np.int64)
    block_rows = np.empty(blocks, np.int64)
    for b in range(blocks):
        r_b = len(leaves[b])
        block_rows[b] = r_b
        row_off[b + 1] = row_off[b] + r_b
    total_rows = row_off[blocks]
    m_blk = np.zeros((blocks, samples), np.float64)
    f1 = np.zeros((total_rows, samples), np.float64)
    f_hom = np.zeros((total_rows, samples), np.float64)
    b1 = np.zeros((total_rows, samples), np.float64)
    b_hom = np.zeros((total_rows, samples), np.float64)
    has_inf = np.zeros((blocks, samples), np.bool_)
    first_cost = np.zeros((blocks, samples), np.float64)
    win_cap = capacity(win)
    zero = np.int64(0)
    fwd_flag = np.bool_(False)
    b0 = zero
    while b0 < blocks:
        b1_blk = _next_dosage_strip(offsets, block_rows, b0, blocks, win_cap)
        cover(win, offsets[b0], offsets[b1_blk], zero, all_samples, fwd_flag)
        n_blk = b1_blk - b0
        flat_dos, dos_base, dos_stride = _fill_flat_dosages(leaves, offsets, block_rows, b0, b1_blk)
        for task in prange(n_blk * samples):
            _block_endpoints_task(
                np.int64(task), samples, b0, sample_ids, block_rows, dos_stride, dos_base, offsets, row_off,
                flat_dos, win, m_blk, f1, f_hom, b1, b_hom, has_inf, first_cost,
            )
        b0 = b1_blk
    c_cross = np.zeros((max(0, blocks - 1), samples), np.float64)
    for b in range(blocks - 1):
        for si in range(samples):
            if has_inf[b, si] and has_inf[b + 1, si]:
                c_cross[b, si] = first_cost[b + 1, si]
    return row_off, m_blk, f1, f_hom, b1, b_hom, c_cross


@kernel(overloads=(), cache=True, nogil=True)
def _block_endpoints(leaves, offsets, win):
    """Per-block forward-end and backward-start allele summaries across all samples (A20-03)."""
    return _block_endpoints_samples(leaves, offsets, win, np.arange(samples_of(win), dtype=np.int64))


@kernel(overloads=(), cache=True, nogil=True)
def _pigeonhole_task(task, samples, pi, k_opts, r_sub, q_sub, q_b, lo, hi, sample_ids, flat_dos, maps, win, out):
    """Score one ``(omission, sample)`` task inside ``_pigeonhole_block_scores_samples``."""
    oi = task // samples
    si = task % samples
    s = sample_ids[si]
    row = np.zeros(q_sub, np.float64)
    R = np.empty(r_sub, np.float64)
    e = np.empty(ASSEMBLY_CODES)
    _forward_sites_mapped(row, flat_dos, 0, q_b, maps[oi], win, s, lo, hi, R, e)
    out[pi * k_opts + oi, si] = row_max(row)


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _pigeonhole_block_scores_samples(leaves, offsets, win, blocks_idx, omit_rows, sample_ids):
    """Exact single-block omission scores for blocks with R_b > target + 1 over ``sample_ids`` only."""
    all_samples = np.int64(samples_of(win))
    samples = np.int64(len(sample_ids))
    n_p = len(blocks_idx)
    k_opts = np.int64(omit_rows.shape[1])
    out = np.empty((n_p * k_opts, samples), np.float64)
    zero = np.int64(0)
    fwd_flag = np.bool_(False)
    for pi in range(n_p):
        blk = blocks_idx[pi]
        lo = offsets[blk]
        hi = offsets[blk + 1]
        haps = leaves[blk]
        r_b = len(haps)
        r_sub = np.int64(r_b - 1)
        q_b = np.int64(r_b * (r_b + 1) // 2)
        q_sub = np.int64(r_sub * (r_sub + 1) // 2)
        cover(win, lo, hi, zero, all_samples, fwd_flag)
        p1, p2 = unordered_pairs(r_b)
        length = hi - lo
        flat_dos = np.empty(length * q_b, np.int8)
        for j in prange(length):
            roff = j * q_b
            for q in range(q_b):
                flat_dos[roff + q] = pair_code7(haps[p1[q], j], haps[p2[q], j])
        maps = _omission_pair_maps(r_b, omit_rows[pi])
        pi_i = np.int64(pi)
        for task in prange(k_opts * samples):
            _pigeonhole_task(
                np.int64(task), samples, pi_i, k_opts, r_sub, q_sub, q_b, lo, hi, sample_ids, flat_dos, maps, win, out
            )
    return out


@kernel(overloads=(), cache=True, nogil=True)
def _pigeonhole_block_scores(leaves, offsets, win, blocks_idx, omit_rows):
    """Exact single-block omission scores for blocks with R_b > target + 1 across all samples."""
    return _pigeonhole_block_scores_samples(
        leaves, offsets, win, blocks_idx, omit_rows, np.arange(samples_of(win), dtype=np.int64)
    )


@kernel(overloads=(), cache=True, nogil=True)
def _dual_boundary_one(b, samples, row_off, f1, f_hom, b1, b_hom, c_cross, target, n_iter, savings, best_tau):
    """Optimize Lagrangian dual multiplier ``tau[b, :]`` for boundary ``b -> b + 1``."""
    ra0 = row_off[b]
    ra = row_off[b + 1] - ra0
    rb0 = row_off[b + 1]
    rb = row_off[b + 2] - rb0
    n_edges = ra * rb
    if n_edges <= target or samples == 0:
        return
    # Evaluate w_e and hom_e on the fly via contiguous 1-D (rb,) row buffers instead of materializing
    # (samples, n_edges) arrays per thread (eliminating O(T N R^2) transient spikes, bitwise identical).
    cs = c_cross[b]
    b1_s = np.empty(rb, np.float64)
    bh_s = np.empty(rb, np.float64)
    tau = np.zeros(samples, np.float64)
    tot_e = np.empty(n_edges, np.float64)
    top_idx = np.empty(target, np.int64)
    top_val = np.empty(target, np.float64)
    top_u = np.empty(target, np.int64)
    top_v = np.empty(target, np.int64)
    best_val = 0.0
    for it in range(n_iter):
        for e_idx in range(n_edges):
            tot_e[e_idx] = 0.0
        base_sum = 0.0
        for s in range(samples):
            c_val = cs[s]
            c2 = 2.0 * c_val
            t_s = tau[s]
            t2 = 2.0 * t_s
            base_sum += -c2 + t2
            for v in range(rb):
                b1_s[v] = b1[rb0 + v, s]
                bh_s[v] = b_hom[rb0 + v, s]
            e_idx = 0
            for u in range(ra):
                do = f1[ra0 + u, s]
                dho = f_hom[ra0 + u, s]
                for v in range(rb):
                    wv = 0.5 * (do + b1_s[v]) + c_val
                    wv = wv if wv > 0.0 else 0.0
                    hv = dho + bh_s[v] + c2
                    hv = hv if hv > 0.0 else 0.0
                    ex1 = wv - t_s
                    ex2 = hv - t2
                    ex = ex1 if ex1 > ex2 else ex2
                    if ex > 0.0:
                        tot_e[e_idx] += ex
                    e_idx += 1
        # Find top `target` edges by tot_e[e_idx].
        for k_i in range(target):
            top_val[k_i] = -1.0
            top_idx[k_i] = -1
        for e_idx in range(n_edges):
            val = tot_e[e_idx]
            if val > top_val[target - 1]:
                pos = target - 1
                while pos > 0 and val > top_val[pos - 1]:
                    top_val[pos] = top_val[pos - 1]
                    top_idx[pos] = top_idx[pos - 1]
                    pos -= 1
                top_val[pos] = val
                top_idx[pos] = e_idx
        edge_sum = 0.0
        for k_i in range(target):
            e_idx = top_idx[k_i]
            if e_idx >= 0:
                edge_sum += top_val[k_i]
                top_u[k_i] = ra0 + (e_idx // rb)
                top_v[k_i] = rb0 + (e_idx % rb)
            else:
                top_u[k_i] = -1
                top_v[k_i] = -1
        cur_val = base_sum + edge_sum
        if cur_val < best_val:
            best_val = cur_val
            for s in range(samples):
                best_tau[b, s] = tau[s]
        step = 1.5 / (1.0 + 0.15 * it)
        for s in range(samples):
            c_val = cs[s]
            c2 = 2.0 * c_val
            t_s = tau[s]
            t2 = 2.0 * t_s
            grad = 2.0
            for k_i in range(target):
                u_i = top_u[k_i]
                if u_i < 0:
                    continue
                v_i = top_v[k_i]
                wv = 0.5 * (f1[u_i, s] + b1[v_i, s]) + c_val
                wv = wv if wv > 0.0 else 0.0
                hv = f_hom[u_i, s] + b_hom[v_i, s] + c2
                hv = hv if hv > 0.0 else 0.0
                ex1 = wv - t_s
                ex2 = hv - t2
                if ex2 > 0.0 and ex2 > ex1:
                    grad -= 2.0
                elif ex1 > 0.0:
                    grad -= 1.0
            nt = t_s - step * grad
            tau[s] = nt if nt > 0.0 else 0.0
    savings[b] = best_val


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _dual_boundary_savings(row_off, f1, f_hom, b1, b_hom, c_cross, target, n_iter):
    """Exact Lagrangian dual upper-bound tightening across every adjacent boundary b -> b+1.

    For any Y in P_{target}, Y has at most `target` edges E_b subset R_b x R_{b+1} across b -> b+1.
    For any tau[s] >= 0 and sample weights alpha >= 0:
      sum_s alpha_s * (score_s(Y; [b, b+2)) - M_b[s] - M_{b+1}[s])
        <= sum_s alpha_s * (-2*cs[s] + 2*tau[s]) + sum_{top target e} sum_s alpha_s * excess[s, e],
    where excess[s, e] = max(0, w_e[s, e] - tau[s], hom_e[s, e] - 2*tau[s]).
    Optimizes tau[b, s] >= 0 per boundary via subgradient descent to minimize the point upper bound.
    """
    n_bounds = len(row_off) - 2
    samples = np.int64(c_cross.shape[1])
    savings = np.zeros(n_bounds, np.float64)
    best_tau = np.zeros((n_bounds, samples), np.float64)
    for b in prange(n_bounds):
        _dual_boundary_one(np.int64(b), samples, row_off, f1, f_hom, b1, b_hom, c_cross, target, n_iter, savings, best_tau)
    return savings, best_tau


def _coupled_deletion_bound_excludes(
    ws,
    X,
    scores_all,
    sigma_old,
    option_offsets,
    normalisers_all,
    terms,
    rule,
    seed_key,
    view,
    budget,
    *,
    shadow_scores=None,
):
    """Coupled 2-block dual for the total gain. A round skip also supplies exact shadow scores.

    Unlike a single-block omission, the K-1 edge bound does not apply to a K-path shadow.
    Without shadow_scores the result describes only the K-1 panel (the dual in isolation).
    With it, take the minimum with each shadow's exact sequence margin on the same weights.
    """
    blocks = ws.blocks
    target = len(X) - 1
    if blocks < 2 or target < 1:
        return False, None, None
    # Restrict sample axis to the informative samples (`view`) before computing endpoints/pigeonhole scores
    # so `view.rows is not None` allocates only `len(view.rows)` columns directly without copying full matrices.
    score_v = np.asarray(view(scores_all), np.float64)
    norm_v = np.asarray(view(normalisers_all), np.float64)
    samples = len(score_v)
    if samples == 0:
        return False, None, None
    idx = None if view.rows is None else np.ascontiguousarray(view.rows, dtype=np.int64)
    if idx is not None and len(idx) == ws.samples and np.array_equal(idx, np.arange(ws.samples, dtype=np.int64)):
        idx = None
    sample_ids = np.arange(ws.samples, dtype=np.int64) if idx is None else idx
    with _window_lease(ws, target):
        win = ws.windows.view(target)
        with budget.scope(sample_threads(ws.samples, budget)):
            row_off, m_blk, f1, fh, b1, bh, c_cross = _block_endpoints_samples(ws.leaves, ws.offsets, win, sample_ids)
        # Score R_b > target + 1 blocks via exact pigeonhole subset A_b of size target + 1 (preferring X's rows).
        pigeon_blocks = [b for b in range(blocks) if len(ws.leaves[b]) > target + 1]
        pigeon_v: dict[int, NDArray[np.float64]] = {}
        if pigeon_blocks:
            k_opts = target + 1
            omit_rows = np.empty((len(pigeon_blocks), k_opts), np.int64)
            for pi, b in enumerate(pigeon_blocks):
                r_b = len(ws.leaves[b])
                seen_r: list[int] = []
                for v in X[:, b].tolist():
                    iv = int(v)
                    if 0 <= iv < r_b and iv not in seen_r:
                        seen_r.append(iv)
                        if len(seen_r) == k_opts:
                            break
                for iv in range(r_b):
                    if len(seen_r) == k_opts:
                        break
                    if iv not in seen_r:
                        seen_r.append(iv)
                omit_rows[pi] = seen_r
            with budget.scope(sample_threads(ws.samples, budget)):
                p_sigma = _pigeonhole_block_scores_samples(
                    ws.leaves, ws.offsets, win, np.asarray(pigeon_blocks, np.int64), omit_rows, sample_ids
                )
            for pi, b in enumerate(pigeon_blocks):
                pigeon_v[b] = p_sigma[pi * k_opts : (pi + 1) * k_opts]

    with budget.scope(sample_threads(max(1, blocks - 1), budget)):
        savings, best_tau = _dual_boundary_savings(row_off, f1, fh, b1, bh, c_cross, target, 25)

    # Optimal disjoint partition of 0..blocks-1 into singletons {b} and adjacent pairs {(b, b+1)}.
    single_pt = np.empty(blocks, np.float64)
    for b in range(blocks):
        if b in pigeon_v:
            blk_sig = pigeon_v[b]
        else:
            blk_raw = sigma_old[int(option_offsets[b]) : int(option_offsets[b + 1])]
            blk_sig = blk_raw if idx is None else blk_raw[:, idx]
        single_pt[b] = float(blk_sig.sum(axis=1).max())
    pair_pt = np.empty(blocks - 1, np.float64)
    m_sums = m_blk.sum(axis=1)
    for b in range(blocks - 1):
        pair_pt[b] = float(m_sums[b] + m_sums[b + 1] + savings[b])

    dp = np.empty(blocks + 1, np.float64)
    take_pair = np.zeros(blocks + 1, np.bool_)
    dp[0] = 0.0
    for b in range(1, blocks + 1):
        v_single = dp[b - 1] + single_pt[b - 1]
        if b >= 2:
            v_pair = dp[b - 2] + pair_pt[b - 2]
            if v_pair < v_single:
                dp[b] = v_pair
                take_pair[b] = True
                continue
        dp[b] = v_single

    optimistic = float(dp[blocks] + norm_v.sum())
    F = panel_objective(scores_all)
    charge = terms.threshold + samples * terms.start
    tolerance = COUNT_BOUND_RELATIVE * max(1.0, abs(F), abs(optimistic), abs(charge))
    whole = float(score_v.sum()) - optimistic
    if not whole - samples * terms.start - terms.threshold > tolerance:
        return False, None, optimistic

    # Reconstruct chosen partition: disjoint singletons and adjacent pairs.
    chosen_singles: list[int] = []
    chosen_pairs: list[int] = []
    cur = blocks
    while cur > 0:
        if take_pair[cur]:
            chosen_pairs.append(cur - 2)
            cur -= 2
        else:
            chosen_singles.append(cur - 1)
            cur -= 1

    # Analytic Dirichlet Bayesian bootstrap + Chernoff polytope bound over the chosen disjoint
    # singleton/pair decomposition (zero RNG, zero lexsort, zero sample_keys or seed_key ties; D06-25, D06-41).
    del seed_key
    if not (np.all(np.isfinite(score_v)) and np.all(np.isfinite(norm_v)) and math.isfinite(optimistic)):
        return False, None, optimistic
    u_max = np.zeros(samples, np.float64)
    u_min = np.zeros(samples, np.float64)
    for b in chosen_singles:
        if b in pigeon_v:
            arr_b = pigeon_v[b]
        else:
            o0_b, o1_b = int(option_offsets[b]), int(option_offsets[b + 1])
            arr_b = sigma_old[o0_b:o1_b] if idx is None else sigma_old[o0_b:o1_b][:, idx]
        u_max += np.max(arr_b, axis=0)
        u_min += np.min(arr_b, axis=0)
    for b in chosen_pairs:
        # For every Y in P_{target} and every sample s, score_s(Y; [b, b+2)) <= U''_s(Y) where
        # U''_s(Y) = min(m_b[s] + m_{b+1}[s], base_s[s] + sum_{e in E_b(Y)} excess[s, e]), with
        # sum_s U''_s(Y) <= pair_pt[b] and min(m_b+m_{b+1}, base_s) <= U''_s(Y) <= m_b + m_{b+1}.
        unconstrained = m_blk[b] + m_blk[b + 1]
        base_pair = unconstrained - 2.0 * c_cross[b] + 2.0 * best_tau[b]
        u_max += unconstrained
        u_min += np.minimum(unconstrained, base_pair)
    low = score_v - norm_v - u_max
    high = score_v - norm_v - u_min
    offset = samples * terms.start + terms.threshold
    # The winning K-1 fit and its sequence shadow can be supported by different
    # samples. Allocate half the lower-tail probability to each whenever both are required.
    level = float(rule.bootstrap_level)
    if shadow_scores is not None:
        level = 0.5 * (1.0 + level)
    band_bound = chernoff_polytope_lower_bound(
        low,
        high,
        whole,
        offset=offset,
        level=level,
        tolerance=float(tolerance),
    )
    if band_bound is None:
        return False, None, optimistic
    if band_bound > tolerance and shadow_scores is not None:
        # Release edge scratch before scoring the death class. Lacking a unique sequence
        # reference, leave the entire family (including budget reporting) to the count round.
        del f1, fh, b1, bh, c_cross, m_blk, best_tau
        shadows = shadow_scores()
        if not shadows:
            return False, None, optimistic
        tail = 0.5 * (1.0 - level)
        for shadow in shadows:
            q = score_v - np.asarray(view(shadow), np.float64)
            if not (np.all(np.isfinite(q)) and float(q.sum()) - terms.threshold > tolerance):
                return False, None, optimistic
            lo_q = min(analytic_dirichlet_quantile(q, tail, offset=terms.threshold),
                       omission_ceiling(q, terms.threshold, rule.bootstrap_level))
            band_bound = min(band_bound, float(lo_q))
            if not band_bound > tolerance:
                return False, band_bound, optimistic
    return bool(band_bound > tolerance), band_bound, optimistic


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _family_sites(row, R, e, haps, col0, win, s, j0, j1, first, second):
    """Fused direct site step over sites [j0, j1) fallback when hoisted dosages exceed SCORE_DOSAGE_BYTES."""
    forward_sites_direct(row, haps, col0, win, s, j0, j1, R, e)


@kernel(overloads=(), cache=True, nogil=True)
def _family_forward_sample(
    s, s0, founders, states, units, sites, hoist_base, hoist_slabs,
    base, base_dos, slab_dos, slab_base, unit_start, unit_stop, unit_offsets, unit_alleles, first, second, win, out,
):
    """Depth-first prefix-sharing family score evaluation for one sample ``s``."""
    R = np.empty(founders)
    e = np.empty(ASSEMBLY_CODES)
    stack = np.zeros((units + 1, states))
    row = np.zeros(states)
    if hoist_base:
        forward_sites(row, base_dos, 0, win, s, 0, unit_start[0], R, e)
    else:
        _family_sites(row, R, e, base, 0, win, s, 0, unit_start[0], first, second)
    stack[0, :] = row
    index = np.zeros(units, np.int64)
    depth = 0
    leaf = 0
    while True:
        row[:] = stack[depth]
        c_idx = unit_offsets[depth] + index[depth]
        if hoist_slabs:
            forward_sites(
                row,
                slab_dos,
                unit_start[depth] - slab_base[c_idx],
                win,
                s,
                unit_start[depth],
                unit_stop[depth],
                R,
                e,
            )
        else:
            slab = unit_alleles[c_idx]
            _family_sites(
                row, R, e, slab, unit_start[depth], win, s, unit_start[depth], unit_stop[depth], first, second
            )
        following = unit_start[depth + 1] if depth + 1 < units else sites
        if hoist_base:
            forward_sites(row, base_dos, 0, win, s, unit_stop[depth], following, R, e)
        else:
            _family_sites(row, R, e, base, 0, win, s, unit_stop[depth], following, first, second)
        if depth + 1 < units:
            depth += 1
            stack[depth, :] = row
            index[depth] = 0
            continue
        out[s - s0, leaf] = row_max(row)
        leaf += 1
        while depth >= 0:
            index[depth] += 1
            if index[depth] < unit_offsets[depth + 1] - unit_offsets[depth]:
                break
            index[depth] = 0
            depth -= 1
        if depth < 0:
            break


@kernel(overloads=overloads_for(__name__, "_family_forward"), cache=True, parallel=True, nogil=True)
def _family_forward(base, win, s0, s1, unit_start, unit_stop, unit_offsets, unit_alleles, out):
    """Raw max-path scores of every member of a factored shadow family, sharing prefixes.

    base: int16 (K, L) coded alleles of the family's first member; unit u (sorted, disjoint site ranges
    [unit_start[u], unit_stop[u])) has n_u = unit_offsets[u + 1] - unit_offsets[u] alternative allele
    slabs unit_alleles[unit_offsets[u] + c] (K x width_u used). out: float64 (s1 - s0, M), M = prod n_u
    members in depth-first order (unit 0 slowest), for the samples [s0, s1) (the window should hold every
    site of them: a sample's depth-first walk revisits the whole component). Hoists pair_code7 across all
    samples and DFS revisits into shared dosage tables when they fit SCORE_DOSAGE_BYTES, using fused
    forward_sites steps."""
    founders, sites = np.int64(base.shape[0]), np.int64(base.shape[1])
    first, second = unordered_pairs(founders)
    states = np.int64(len(first))
    units = np.int64(len(unit_start))
    zero = np.int64(0)
    cover(win, zero, sites, s0, s1, np.bool_(False))
    n_slabs = unit_offsets[units]
    slab_base = np.empty(n_slabs, np.int64)
    slab_unit = np.empty(n_slabs, np.int64)
    total_slab_sites = 0
    for u in range(units):
        w_u = unit_stop[u] - unit_start[u]
        for c in range(unit_offsets[u], unit_offsets[u + 1]):
            slab_base[c] = total_slab_sites
            slab_unit[c] = u
            total_slab_sites += w_u
    hoist_base = sites * states <= SCORE_DOSAGE_BYTES
    hoist_slabs = total_slab_sites * states <= SCORE_DOSAGE_BYTES
    base_dos = pair_dosages(base, first, second, zero, sites) if hoist_base else np.empty((0, 0), np.int8)
    slab_dos = np.empty((total_slab_sites if hoist_slabs else 0, states), np.int8)
    if hoist_slabs and n_slabs > 0:
        for c in prange(n_slabs):
            u = slab_unit[c]
            w_u = unit_stop[u] - unit_start[u]
            off = slab_base[c]
            slab = unit_alleles[c]
            for j in range(w_u):
                for q in range(states):
                    slab_dos[off + j, q] = pair_code7(slab[first[q], j], slab[second[q], j])
    for s in prange(s0, s1):
        _family_forward_sample(
            np.int64(s), s0, founders, states, units, sites, hoist_base, hoist_slabs,
            base, base_dos, slab_dos, slab_base, unit_start, unit_stop, unit_offsets, unit_alleles,
            first, second, win, out,
        )


_family_forward_kernel = _family_forward


def _family_forward(base, win, s0, s1, unit_start, unit_stop, unit_offsets, unit_alleles, out):
    """Python boundary normalising ``win`` to ``TUP5``."""
    return _family_forward_kernel(base, _ro_win(win), s0, s1, unit_start, unit_stop, unit_offsets, unit_alleles, out)


_family_forward.__doc__ = _family_forward_kernel.__doc__
_family_forward.kernel_declaration = _family_forward_kernel.kernel_declaration  # type: ignore[attr-defined]
_family_forward.overloads = _family_forward_kernel.overloads  # type: ignore[attr-defined]


class _RoundScoreCache:
    """Thread-safe bounded LRU score cache local to one deletion round (immune to FitLedger entry saturation)."""

    def __init__(self, max_bytes: int = COUNT_FANOUT_BYTES) -> None:
        self._max_bytes = max(0, int(max_bytes))
        self._used = 0
        self._entries: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry[0]

    def put(self, key: Any, value: Any, nbytes: int) -> None:
        size = int(nbytes)
        if size <= 0 or size > self._max_bytes:
            return
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return
            self._entries[key] = (value, size)
            self._used += size
            while self._entries and self._used > self._max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._used -= evicted[1]


def _family_choices_digest(shape: tuple[int, int], choices: Sequence[Sequence[int]]) -> bytes:
    """Compact 32-byte BLAKE2b digest of a factored shadow-family ``(shape, choices)`` key."""
    h = hashlib.blake2b(digest_size=32)
    h.update(struct.pack("<3q", int(shape[0]), int(shape[1]), len(choices)))
    lengths = np.fromiter((len(opts) for opts in choices), dtype="<i8", count=len(choices))
    h.update(memoryview(lengths))
    flat = [int(v) for opts in choices for v in opts]
    if flat:
        h.update(memoryview(np.asarray(flat, dtype="<i8")))
    return h.digest()


def _family_scores(engine, choices, shape, budget, *, score_cache: _RoundScoreCache | None = None):
    """Per-sample scores (engine.per_sample, normalisers included) of every member of the factored
    family itertools.product(*choices) (choices: one option tuple per cell of a K x B panel, founder-major),
    in product order. Members already in the engine's exact score cache take the cached vector, as per_sample
    does; the others come from one prefix-sharing pass (_family_forward) over consecutive sample ranges, each
    at the budget's live thread share (a sample's scores are its own recursion). None when the pass's arrays
    would exceed FAMILY_BYTES (the caller then scores its members one at a time)."""
    cache_key = None if score_cache is None else b"fam:" + _family_choices_digest(shape, choices)
    if score_cache is not None:
        cached_fam = score_cache.get(cache_key)
        if cached_fam is not None:
            return cached_fam
    founders, blocks = shape
    ws = engine.workspace
    get_score = getattr(engine.ledger, "get_score", engine.ledger.scores.get)
    varying = [i for i, options in enumerate(choices) if len(options) > 1]
    base_rows = np.asarray([options[0] for options in choices], np.int64).reshape(shape)
    # Retain only 32-byte canonical digests instead of full nested PanelKey tuples (~64 KB vs ~8.8 GB at M=2048).
    buf = base_rows.copy()
    buf_flat = buf.ravel()
    keys: list[bytes] = []
    for vals in itertools.product(*(choices[i] for i in varying)):
        for cell, val in zip(varying, vals, strict=True):
            buf_flat[cell] = val
        keys.append(panel_digest(buf))
    result = [get_score(key) for key in keys]
    if all(value is not None for value in result):
        if score_cache is not None:
            score_cache.put(cache_key, result, sum(v.nbytes for v in result if v is not None) + 128 + 64 * len(result))
        return result
    by_block = {}
    for i in varying:
        by_block.setdefault(i % blocks, []).append(i)
    unit_blocks = sorted(by_block)
    unit_start = np.asarray([ws.offsets[b] for b in unit_blocks], np.int64)
    unit_stop = np.asarray([ws.offsets[b + 1] for b in unit_blocks], np.int64)
    width = int(max(unit_stop - unit_start))
    combos = [
        (by_block[b], list(itertools.product(*[range(len(choices[i])) for i in by_block[b]]))) for b in unit_blocks
    ]
    offsets = np.cumsum([0] + [len(unit) for _, unit in combos]).astype(np.int64)
    members = math.prod(len(unit) for _, unit in combos)
    # Fixed allocations (slabs, base alleles, and missing output vectors) plus per-active-thread
    # kernel scratch and bounded sample-chunk raw buffers so large N x M families stay well inside
    # FAMILY_BYTES instead of falling back to M individual panel evaluations (F003).
    states = founders * (founders + 1) // 2
    n_missing = sum(v is None for v in result)
    fixed_bytes = (
        2 * int(offsets[-1]) * founders * width
        + 2 * founders * int(ws.offsets[-1])
        + 8 * ws.samples * n_missing
    )
    per_sample_scratch = 8 * ((len(combos) + 2) * states + founders + ASSEMBLY_CODES)
    avail = FAMILY_BYTES - fixed_bytes
    if avail <= per_sample_scratch + 8 * members:
        return None
    slabs = np.zeros((int(offsets[-1]), founders, width), np.int16)
    for u, (b, (cells, unit)) in enumerate(zip(unit_blocks, combos, strict=False)):
        leaf = ws.leaves[b]
        for c, picks in enumerate(unit):
            rows = base_rows[:, b].copy()
            for i, pick in zip(cells, picks, strict=False):
                rows[i // blocks] = choices[i][pick]
            slabs[offsets[u] + c, :, : unit_stop[u] - unit_start[u]] = leaf[rows]
    with budget.scope(sample_threads(ws.samples, budget)):
        base = selected_alleles(ws.leaves, ws.offsets, np.ascontiguousarray(base_rows))
    # Depth-first leaf -> product index (cells in founder-major order, the last cell fastest).
    radix = [len(choices[i]) for i in varying]
    position = {cell: k for k, cell in enumerate(varying)}
    leaf_to_index: list[int] = []
    for picks in itertools.product(*[unit for _, unit in combos]):
        digits = [0] * len(varying)
        for (cells, _), unit_picks in zip(combos, picks, strict=False):
            for cell, pick in zip(cells, unit_picks, strict=False):
                digits[position[cell]] = pick
        index = 0
        for digit, base_count in zip(digits, radix, strict=False):
            index = index * base_count + digit
        leaf_to_index.append(index)
    missing_pairs = [(leaf, idx) for leaf, idx in enumerate(leaf_to_index) if result[idx] is None]
    for _, idx in missing_pairs:
        result[idx] = np.empty(ws.samples, np.float64)
    normalisers = engine.normalisers(founders, budget)
    for s0, s1, _ in sample_ranges(ws.samples, budget):
        # A streaming component reads each sample range through windows that hold every site of a
        # bounded slice of its samples (stages.assembly.storage.Windows.samples_view).
        for c0, c1 in ws.windows.sample_slices(s0, s1):
            req_threads = sample_threads(c1 - c0, budget)
            eff_threads = max(1, min(req_threads, avail // max(1, 2 * per_sample_scratch)))
            raw_budget = max(8 * members, avail - eff_threads * per_sample_scratch)
            chunk_s = max(1, min(c1 - c0, raw_budget // max(1, 8 * members)))
            for a in range(c0, c1, chunk_s):
                b_end = min(c1, a + chunk_s)
                raw_chunk = np.empty((b_end - a, members), np.float64)
                with budget.scope(min(sample_threads(b_end - a, budget), eff_threads)):
                    _family_forward(
                        base,
                        ws.windows.samples_view(founders, a, b_end),
                        a,
                        b_end,
                        unit_start,
                        unit_stop,
                        offsets,
                        slabs,
                        raw_chunk,
                    )
                norm_slice = normalisers[a:b_end]
                for leaf, idx in missing_pairs:
                    result[idx][a:b_end] = raw_chunk[:, leaf] + norm_slice
                del raw_chunk
    del slabs, base
    # Only the shared shadow rule's admitted complete families reach this pass.
    # Reuse their immutable vectors across endpoint tests; each test still owns
    # its total differences, bootstrap band and conventional reduction order.
    for key, vector in zip(keys, result, strict=True):
        engine.ledger.remember_score(key, vector)
    if score_cache is not None:
        score_cache.put(cache_key, result, sum(v.nbytes for v in result if v is not None) + 128 + 64 * len(result))
    return result


# ------------------------------------------------------------------ selected shadow families
def _prefix_order(codes):
    """Lexicographic traversal and depths shared with the preceding path, including duplicates."""
    order = np.lexsort(codes[:, ::-1].T)
    ordered = codes[order]
    changed = ordered[1:] != ordered[:-1]
    shared = np.zeros(len(order), np.int64)
    shared[1:] = np.where(changed.any(axis=1), changed.argmax(axis=1), codes.shape[1])
    counts = np.empty(codes.shape[1] + 1, np.int64)
    counts[0] = 1
    counts[1:] = 1 + np.cumsum(np.bincount(shared[1:], minlength=len(counts))[:-1])
    return order, shared, counts


def _side_plan(codes, order, shared, depth):
    """Unique paths up to depth, their restart depths and original member-to-leaf map."""
    keep = shared < depth
    keep[0] = True
    paths = np.empty((np.count_nonzero(keep), depth + 1), np.int64)
    paths[:, 0] = shared[keep]
    paths[:, 1:] = codes[order[keep], :depth]
    which = np.empty(len(order), np.int64)
    which[order] = np.cumsum(keep) - 1
    return paths, which


@kernel(overloads=(), cache=True, nogil=True)
def _subset_sample(dos, win, s, founders, sites, spans, left, right, members, scores):
    """Meet exactly at a site boundary. The right half owns the transition entering its first site."""
    states = dos.shape[1]
    R = np.empty(founders)
    e = np.empty(ASSEMBLY_CODES)
    split = left.shape[1] - 1
    units = len(spans)
    stack = np.zeros((max(split, units - split) + 1, states))
    lhs = np.empty((len(left), states))
    rhs = np.empty((len(right), states))
    row = np.zeros(states)
    forward_sites(row, dos, 0, win, s, 0, spans[0, 0], R, e)
    stack[0] = row
    for i in range(len(left)):
        for u in range(left[i, 0], split):
            row[:] = stack[u]
            start, stop = spans[u, 0], spans[u, 1]
            forward_sites(row, dos, start - left[i, u + 1], win, s, start, stop, R, e)
            until = spans[u + 1, 0] if u + 1 < units else stop
            forward_sites(row, dos, 0, win, s, stop, until, R, e)
            stack[u + 1] = row
        lhs[i] = stack[split]

    row.fill(0.0)
    backward_sites(row, dos, 0, win, s, spans[units - 1, 1], sites, R, e)
    stack[0] = row
    for i in range(len(right)):
        for d in range(right[i, 0], units - split):
            u = units - 1 - d
            row[:] = stack[d]
            start, stop = spans[u, 0], spans[u, 1]
            backward_sites(row, dos, start - right[i, d + 1], win, s, start, stop, R, e)
            if u > split:
                backward_sites(row, dos, 0, win, s, spans[u - 1, 1], start, R, e)
            stack[d + 1] = row
        rhs[i] = stack[units - split]
    for m in range(len(members)):
        i, j = members[m, 0], members[m, 1]
        value = -np.inf
        for q in range(states):
            value = max(value, lhs[i, q] + rhs[j, q])
        scores[m] = value


@kernel(overloads=overloads_for(__name__, "_subset_scores"), cache=True, parallel=True, nogil=True)
def _subset_scores(dos, win, s0, founders, sites, spans, left, right, members, out):
    cover(win, np.int64(0), sites, s0, s0 + len(out), np.bool_(False))
    for r in prange(len(out)):
        _subset_sample(dos, win, s0 + np.int64(r), founders, sites, spans, left, right, members, out[r])


def _bounded_family_scores(engine, choices, paths, shape, budget, score_cache=None):
    """Score just the admitted subset with shared forward and backward Viterbi messages.

    A Cartesian family can be enormous. Each varying block contributes only the distinct row
    configurations actually selected. Split where the sum of distinct prefix and suffix counts
    is smallest. The two halves meet on the same unordered pair at the split. Combining only
    requested pairs of leaves preserves path order and never scores a spurious Cartesian product.
    For M admitted members this costs at most O(M N L K²) time, with M bounded by the configured
    budget. Use the direct scorer if the extra tables would exceed the family scratch allowance.
    """
    founders, blocks = shape
    size = len(paths)
    by_block = {}
    for i, opts in enumerate(choices):
        if len(opts) > 1:
            by_block.setdefault(i % blocks, []).append(i)
    if not by_block or size < 2:
        return None
    ws = engine.workspace
    sites = int(ws.offsets[-1])
    states = founders * (founders + 1) // 2
    # Include the two sorts, prefix indices, transient block rows and raw and normalized scores.
    units = len(by_block)
    plan_bytes = 8 * size * (8 * units + 5 * founders + 2 * ws.samples + 16)
    if plan_bytes + sites * (states + 4 * founders) > FAMILY_BYTES:
        return None
    base = np.asarray(paths[0], dtype=np.int64).reshape(shape)
    codes = np.empty((size, units), np.int64)
    spans = np.empty((units, 2), np.int64)
    patches = []
    total = sites
    for u, b in enumerate(sorted(by_block)):
        cells = by_block[b]
        selected = np.asarray([[p[i] for i in cells] for p in paths], dtype=np.int64)
        picks, index = np.unique(selected, axis=0, return_inverse=True)
        lo, hi = int(ws.offsets[b]), int(ws.offsets[b + 1])
        spans[u] = lo, hi
        codes[:, u] = total + index.reshape(-1) * (hi - lo)
        patches.append((b, np.asarray(cells) // blocks, picks, total))
        total += len(picks) * (hi - lo)
    rev = codes[:, ::-1]
    f_order, f_shared, f_count = _prefix_order(codes)
    r_order, r_shared, r_count = _prefix_order(rev)
    split = int(np.argmin(f_count + r_count[::-1]))
    left, l_idx = _side_plan(codes, f_order, f_shared, split)
    right, r_idx = _side_plan(rev, r_order, r_shared, units - split)
    members = np.column_stack((l_idx, r_idx))
    # Share a digest only for this exact ordered subset, including the unchanged rows.
    if score_cache is not None:
        h = hashlib.blake2b(digest_size=32)
        h.update(_family_choices_digest(shape, choices))
        h.update(memoryview(codes))
        for _, _, picks, _ in patches:
            h.update(memoryview(picks))
        key = b"subset:" + h.digest()
        saved = score_cache.get(key)
        if saved is not None:
            return saved.T
    # Size thread concurrency to per-active-thread scratch rather than all ws.samples (F003).
    per_sample_scratch = 8 * ((len(left) + len(right) + units + 4) * states + founders + ASSEMBLY_CODES)
    fixed_bytes = plan_bytes + total * (states + 4 * founders)
    avail = FAMILY_BYTES - fixed_bytes
    if avail < per_sample_scratch:
        return None
    haps = np.empty((founders, total), np.int16)
    with budget.scope(sample_threads(ws.samples, budget)):
        haps[:, :sites] = selected_alleles(ws.leaves, ws.offsets, base)
        for b, rows, picks, offset in patches:
            leaf = ws.leaves[b]
            width = leaf.shape[1]
            panel = base[:, b].copy()
            for pick in picks:
                panel[rows] = pick
                haps[:, offset:offset + width] = leaf[panel]
                offset += width
        first, second = unordered_pairs(founders)
        dos = pair_dosages(haps, first, second, 0, total)
    del haps
    raw = np.empty((ws.samples, size))
    for s0, s1, _ in sample_ranges(ws.samples, budget):
        for c0, c1 in ws.windows.sample_slices(s0, s1):
            eff_threads = max(1, min(sample_threads(c1 - c0, budget), avail // max(1, per_sample_scratch)))
            with budget.scope(eff_threads):
                win = _ro_win(ws.windows.samples_view(founders, c0, c1))
                _subset_scores(dos, win, c0, founders, sites, spans, left, right, members, raw[c0:c1])
    raw += engine.normalisers(founders, budget)[:, None]
    if score_cache is not None:
        score_cache.put(key, raw, raw.nbytes + 128)
    return raw.T


def _decision_gate(engine, nbytes: int = 0):
    """The component's count-decision gate (fit.SweepEngine.decision_lock, shared by its branch engines).

    Uses byte-budgeted concurrency (``_DecisionGate.reserve``) when available so concurrent count
    histories proceed in parallel within ``COUNT_FANOUT_BYTES`` (F007), while remaining compatible
    with plain lock objects injected by tests.
    """
    lock = getattr(engine, "decision_lock", None)
    if lock is None:
        return nullcontext()
    reserve = getattr(lock, "reserve", None)
    return reserve(nbytes) if reserve is not None else lock


def _gated(function):
    """function(engine, ...) inside the engine's count-decision gate (reentrant on one thread)."""

    @wraps(function)
    def gated(engine, *args, **kwargs):
        with _decision_gate(engine, nbytes=FAMILY_BYTES):
            return function(engine, *args, **kwargs)

    return gated


class _CountSamples:
    """The count rule's samples: the component's informative samples (workspace.count_samples,
    evidence rows ascending; None = every row). Per-sample score vectors are restricted to them
    before every count-rule call (vectors pass through unchanged when every sample is informative),
    and the rule's sample indices are mapped back to evidence rows for the records."""

    def __init__(self, rows):
        self.rows = rows

    def __call__(self, values):
        values = np.asarray(values, np.float64)
        return values if self.rows is None else values[self.rows]

    def row(self, index) -> int:
        return int(index) if self.rows is None else int(self.rows[index])

    def record(self, decision) -> dict:
        """decision.record() with its sample indices (loso and top samples) as evidence rows."""
        record = decision.record()
        if self.rows is not None:
            for part in ("total", "sequence"):
                test = record[part]
                test["loso_sample"] = self.row(test["loso_sample"])
                test["top_samples"] = tuple(self.row(index) for index in test["top_samples"])
        return record


def _point_margins(larger, smaller, cost):
    """The sequence part's point margins of larger - smaller (nats, no start terms; ``cost``: the decision's
    count_criterion.CountCost): m and the leave-one-sample-out m' (diagnostic)."""
    differences = np.asarray(larger, np.float64) - np.asarray(smaller, np.float64)
    rest = np.delete(differences, int(np.argmax(differences))) if differences.size else differences
    return (count_criterion.margin(differences, cost, False), count_criterion.margin(rest, cost, False))


def _shadow_options(geometry, larger, reference):
    """Complete factored nearest-row family over every replaced founder cell."""
    cover = count_geometry.covered_rows(np.asarray(reference, np.int64))
    choices, replaced = [], 0
    for path in larger:
        options, lost = shadow_choices(path, cover, geometry)
        choices.extend(options)
        replaced += lost
    return tuple(choices), replaced


def _unique_death_shadows(engine, geometry, rows, budget):
    """At most K exact scores for the coupled shortcut, or no proof for a multi-shadow family."""
    panels = []
    for f in _death_class(engine, rows, budget, geometry=geometry):
        choices, replaced = _shadow_options(geometry, rows, np.delete(rows, f, axis=0))
        if not replaced or any(len(options) != 1 for options in choices):
            return ()
        panels.append(np.asarray(choices, np.int64).reshape(rows.shape))
    return _scores_many(engine, panels, budget, "founder_refinement coupled-bound shadows")


# Smooth sequence-distinctness scale (expected private differing sites; D07-14) and relinking full-span scale (D07-04).
_OWN_DISTINCT_SITES = 2.0
_RELINK_FULL_FRAC = 0.5


def _smoothstep(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


def _own_sequence(rows):
    """owns[f]: founder f has a private cell (a row at some block that no other founder uses)."""
    return count_geometry.private_mask(np.asarray(rows, np.int64)).any(axis=1)


def _sequence_distinctness(rows, geometry) -> NDArray[np.float64]:
    """float64 (K,) continuous expected private mismatch sites per founder across blocks (D07-14).

    Zero when a founder has no private cells or every private cell is allele-identical to another
    founder's row at that block; smoothly grows with expected allele differences (using soft
    ``alt_probabilities`` when present on ``geometry``).
    """
    arr = np.asarray(rows, np.int64)
    k, blocks = arr.shape
    out = np.zeros(k, dtype=np.float64)
    if k <= 1 or blocks == 0 or geometry is None or not getattr(geometry, "calls", None):
        return out
    priv = count_geometry.private_mask(arr)
    calls_list = geometry.calls
    probs_list = getattr(geometry, "alt_probabilities", None)
    for b in range(min(blocks, len(calls_list))):
        if not priv[:, b].any():
            continue
        block_calls = calls_list[b]
        n_rows = int(block_calls.shape[0])
        block_probs = None if probs_list is None or b >= len(probs_list) else probs_list[b]
        col = arr[:, b]
        for f in range(k):
            if not priv[f, b]:
                continue
            rf = int(col[f])
            if rf < 0 or rf >= n_rows:
                out[f] += _OWN_DISTINCT_SITES
                continue
            others = sorted({int(col[g]) for g in range(k) if g != f and 0 <= int(col[g]) < n_rows})
            if not others:
                out[f] += _OWN_DISTINCT_SITES
                continue
            t_call = block_calls[rf]
            c_calls = block_calls[others]
            both = (t_call >= 0)[None, :] & (c_calls >= 0)
            if block_probs is not None:
                tp = np.clip(np.asarray(block_probs[rf], dtype=np.float64), 0.0, 1.0)
                cp = np.clip(np.asarray(block_probs[others], dtype=np.float64), 0.0, 1.0)
                mm = np.where(both, tp[None, :] * (1.0 - cp) + (1.0 - tp[None, :]) * cp, 0.0).sum(axis=1)
            else:
                mm = ((c_calls != t_call[None, :]) & both).sum(axis=1).astype(np.float64)
            out[f] += float(np.min(mm)) if len(mm) else 0.0
    return out


def _deletion_priorities(rows, geometry) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Prefer founders without private cells, otherwise score all rows in one pass."""
    without = tuple(int(f) for f in np.flatnonzero(~_own_sequence(rows)))
    if without:
        return without, ()
    distinctness = _sequence_distinctness(rows, geometry)
    return (), tuple(int(f) for f in np.flatnonzero(distinctness < _OWN_DISTINCT_SITES))


class _CumulativeCode:
    """Adapter returning cumulative path-code terms sum_{j=K-step+1}^K C_j for multi-drop probes."""

    def __init__(self, base: count_criterion.FounderCode, step: int):
        self._base = base
        self._step = int(step)

    def at(self, founders: int, *, include_start: bool = True) -> count_criterion.CountCost:
        k = int(founders)
        if self._step <= 1:
            return self._base.at(k, include_start=include_start)
        terms = [self._base.at(j, include_start=include_start) for j in range(k - self._step + 1, k + 1)]
        return count_criterion.CountCost(
            k,
            math.fsum(t.threshold for t in terms),
            math.fsum(t.start for t in terms),
        )


class _SequenceRank(NamedTuple):
    margin: float
    loso_margin: float


class _ShadowPoint(NamedTuple):
    """The only fields used for ranking and reporting the entire shadow family."""

    accept_larger: bool
    margin: float
    sequence: _SequenceRank
    cells: tuple[int, ...]


@kernel(overloads=overloads_for(__name__, "_shadow_slot_bounds"), cache=True, parallel=True, nogil=True)
def _shadow_slot_bounds(
    base_dos, opt_dos, opt_starts, unit_lo, unit_hi, win, sample_idx, c0, c1, founders, out_dhi, out_dlo
):
    """Exact two-sided tropical-potential per-option score deltas for lossless shadow B&B (F053).

    For each sample ``s = sample_idx[si]``:
      1. Upper bound on ``F_s(P) - F_s(P_0)`` via dual potential ``psi_b(q) = F_0 - beta_b(q)``:
         zero slack on every non-carrier whose optimal path avoids the focal row.
      2. Lower bound on ``F_s(P) - F_s(P_0)`` via Bellman-consistent optimal-path boundary states
         ``(q_l[u], q_r[u])`` of ``P_0``: zero slack on every non-carrier and zero gap at ``P_0``.
    """
    n_s = len(sample_idx)
    n_u = len(unit_lo)
    sites = sites_of(win)
    states = founders * (founders + 1) // 2
    zero = np.int64(0)
    cover(win, zero, sites, c0, c1, np.bool_(False))
    for si in prange(n_s):
        s = sample_idx[si]
        R = np.empty(founders)
        e = np.empty(ASSEMBLY_CODES)
        beta_l = np.empty((n_u, states))
        beta_r = np.empty((n_u, states))
        row = np.zeros(states)
        cur_site = sites
        for u in range(n_u - 1, -1, -1):
            hi_u = unit_hi[u]
            lo_u = unit_lo[u]
            if hi_u < cur_site:
                backward_sites(row, base_dos, zero, win, s, hi_u, cur_site, R, e)
            for q in range(states):
                beta_r[u, q] = row[q]
            backward_sites(row, base_dos, zero, win, s, lo_u, hi_u, R, e)
            for q in range(states):
                beta_l[u, q] = row[q]
            cur_site = lo_u
        if cur_site > 0:
            backward_sites(row, base_dos, zero, win, s, zero, cur_site, R, e)
        f0 = row_max(row)
        fwd = np.zeros(states)
        cur_site = zero
        q_l = np.empty(n_u, np.int64)
        q_r = np.empty(n_u, np.int64)
        m0_u = np.empty(n_u, np.float64)
        for u in range(n_u):
            lo_u = unit_lo[u]
            hi_u = unit_hi[u]
            if lo_u > cur_site:
                forward_sites(fwd, base_dos, zero, win, s, cur_site, lo_u, R, e)
            best_q = 0
            best_v = fwd[0] + beta_l[u, 0]
            for q in range(1, states):
                v = fwd[q] + beta_l[u, q]
                if v > best_v:
                    best_v = v
                    best_q = q
            q_l[u] = best_q
            for q in range(states):
                fwd[q] = -np.inf
            fwd[best_q] = 0.0
            forward_sites(fwd, base_dos, zero, win, s, lo_u, hi_u, R, e)
            best_qr = 0
            best_vr = fwd[0] + beta_r[u, 0]
            for q in range(1, states):
                v = fwd[q] + beta_r[u, q]
                if v > best_vr:
                    best_vr = v
                    best_qr = q
            q_r[u] = best_qr
            m0_u[u] = fwd[best_qr]
            for q in range(states):
                fwd[q] = -np.inf
            fwd[best_qr] = 0.0
            cur_site = hi_u
        opt_site_off = zero
        for u in range(n_u):
            lo_u = unit_lo[u]
            hi_u = unit_hi[u]
            w_u = hi_u - lo_u
            ql = q_l[u]
            qr = q_r[u]
            m0 = m0_u[u]
            o0 = opt_starts[u]
            o1 = opt_starts[u + 1]
            for oi in range(o0, o1):
                for q in range(states):
                    row[q] = f0 - beta_l[u, q]
                forward_sites(row, opt_dos, lo_u - opt_site_off, win, s, lo_u, hi_u, R, e)
                mx = -np.inf
                for q in range(states):
                    dv = row[q] - (f0 - beta_r[u, q])
                    if dv > mx:
                        mx = dv
                out_dhi[si, oi] = mx
                for q in range(states):
                    row[q] = -np.inf
                row[ql] = 0.0
                forward_sites(row, opt_dos, lo_u - opt_site_off, win, s, lo_u, hi_u, R, e)
                out_dlo[si, oi] = row[qr] - m0
                opt_site_off += w_u


def _compute_shadow_slot_bounds(engine, choices, shape, incumbent, view, budget):
    """Build exact additive ``slot_bounds`` around ``incumbent`` for lossless shadow B&B, or None if ineligible."""
    from .fit import SweepEngine

    if getattr(type(engine), "per_sample", None) is not SweepEngine.per_sample or "per_sample" in getattr(
        engine, "__dict__", {}
    ):
        return None
    founders, blocks = shape
    ws = getattr(engine, "workspace", None)
    if ws is None or not hasattr(ws, "leaves") or not hasattr(ws, "windows"):
        return None
    varying = [i for i, opts in enumerate(choices) if len(opts) > 1]
    if len(varying) < 2:
        return None
    # Each varying block must have at most one varying founder cell so slots map 1-to-1 to blocks.
    seen_blocks: dict[int, int] = {}
    for cell in varying:
        b = cell % blocks
        if b in seen_blocks:
            return None
        seen_blocks[b] = cell
    unit_blocks = sorted(seen_blocks)
    unit_cells = [seen_blocks[b] for b in unit_blocks]
    sites = int(ws.offsets[-1])
    states = founders * (founders + 1) // 2
    if sites <= 0 or states <= 0 or sites * states > SCORE_DOSAGE_BYTES:
        return None
    n_u = len(unit_blocks)
    if n_u * states * 16 > 16 << 20:
        return None
    unit_lo = np.asarray([ws.offsets[b] for b in unit_blocks], np.int64)
    unit_hi = np.asarray([ws.offsets[b + 1] for b in unit_blocks], np.int64)
    opt_counts = [len(choices[c]) for c in unit_cells]
    total_opt_sites = sum(int(unit_hi[u] - unit_lo[u]) * opt_counts[u] for u in range(n_u))
    if total_opt_sites <= 0 or total_opt_sites * states > SCORE_DOSAGE_BYTES:
        return None
    inc_panel = np.asarray(incumbent, np.int64).reshape(shape)
    first, second = unordered_pairs(founders)
    with budget.scope(sample_threads(ws.samples, budget)):
        base_haps = selected_alleles(ws.leaves, ws.offsets, np.ascontiguousarray(inc_panel))
        base_dos = pair_dosages(base_haps, first, second, 0, sites)
    opt_haps_list = []
    for u, (b, cell) in enumerate(zip(unit_blocks, unit_cells, strict=True)):
        leaf = ws.leaves[b]
        if leaf.ndim != 2:
            return None
        f_idx = cell // blocks
        col_base = inc_panel[:, b].copy()
        for opt_val in choices[cell]:
            col_base[f_idx] = opt_val
            if int(col_base.max()) >= leaf.shape[0] or int(col_base.min()) < 0:
                return None
            opt_haps_list.append(leaf[col_base])
    opt_haps = np.ascontiguousarray(np.concatenate(opt_haps_list, axis=1), np.int16)
    with budget.scope(sample_threads(ws.samples, budget)):
        opt_dos = pair_dosages(opt_haps, first, second, 0, total_opt_sites)
    del base_haps, opt_haps, opt_haps_list
    opt_starts = np.cumsum([0] + opt_counts, dtype=np.int64)
    n_opts = int(opt_starts[-1])
    d_hi_sum = np.zeros(n_opts, np.float64)
    d_lo_sum = np.zeros(n_opts, np.float64)
    view_rows = view.rows
    for s0, s1, _ in sample_ranges(ws.samples, budget):
        for c0, c1 in ws.windows.sample_slices(s0, s1):
            if view_rows is None:
                sub_idx = np.arange(c0, c1, dtype=np.int64)
            else:
                lo_pos = int(np.searchsorted(view_rows, c0, side="left"))
                hi_pos = int(np.searchsorted(view_rows, c1, side="left"))
                sub_idx = np.ascontiguousarray(view_rows[lo_pos:hi_pos], np.int64)
            if sub_idx.size == 0:
                continue
            out_dhi = np.empty((sub_idx.size, n_opts), np.float64)
            out_dlo = np.empty((sub_idx.size, n_opts), np.float64)
            with budget.scope(sample_threads(int(sub_idx.size), budget)):
                win = _ro_win(ws.windows.samples_view(founders, c0, c1))
                _shadow_slot_bounds(
                    base_dos, opt_dos, opt_starts, unit_lo, unit_hi, win, sub_idx, c0, c1, founders, out_dhi, out_dlo
                )
            d_hi_sum += out_dhi.sum(axis=0)
            d_lo_sum += out_dlo.sum(axis=0)
    slot_bounds: list[tuple[tuple[float, float], ...]] = [((0.0, 0.0),) for _ in range(len(choices))]
    for u, cell in enumerate(unit_cells):
        o0 = int(opt_starts[u])
        inc_val = incumbent[cell]
        bnds = []
        for j, opt_val in enumerate(choices[cell]):
            if opt_val == inc_val:
                bnds.append((0.0, 0.0))
            else:
                # sequence_margin(P) = sequence_margin(P_0) - sum_s (F_s(P) - F_s(P_0))
                # => lo = -sum_s d_hi, hi = -sum_s d_lo
                lo_m = float(-d_hi_sum[o0 + j])
                hi_m = float(-d_lo_sum[o0 + j])
                bnds.append((lo_m, max(lo_m, hi_m)))
        slot_bounds[cell] = tuple(bnds)
    return tuple(slot_bounds)


def _shadow_decision(
    engine,
    geometry,
    larger,
    larger_scores,
    smaller_scores,
    reference,
    budget,
    code,
    rule,
    seed_key,
    kind,
    view,
    *,
    decision_options=None,
    allow_private_shortcut: bool = True,
    score_cache: _RoundScoreCache | None = None,
):
    """Reduce the admitted shadows using one informative mask and the larger panel's path code.

    A passing total with an incomplete family is marked unverified. The evaluated subset
    can still reject the larger count, even if its conventional member would have passed.
    """
    cost = code.at(len(larger), include_start=False)
    without = tuple(int(f) for f in np.flatnonzero(~_own_sequence(larger)))
    # D07-02 / D07-14: evaluate _shadow_options consistently across step=1 and step>=2 instead of
    # short-circuiting on allow_private_shortcut. When reference deletes a zero-private-cell founder,
    # _shadow_options naturally yields replaced == 0 (q = 0); when a founder has 1 barely-distinct
    # private cell, real shadow evaluation varies continuously with its actual allele evidence.
    del allow_private_shortcut
    choices, replaced = _shadow_options(geometry, larger, reference)
    if not replaced:
        decision = count_criterion.decide(
            view(larger_scores),
            view(smaller_scores),
            view(larger_scores),
            cost,
            kind=kind,
            config=rule,
            seed_key=seed_key,
        )
        det = dict(combinations=1, evaluated=0, complete=True, unresolved=False)
        if without:
            det["no_private_sequence"] = True
        return decision, without, 0, det

    # Ranking uses only point margins. The endpoint audit and overshoot
    # guard can read the first minimizer for each verdict, and the reverse
    # convention can separately choose the last minimizer. Retain only
    # those score vectors, including on bounded-subset overflow.
    family = count_criterion.ShadowDecisionFamily(
        view(larger_scores), view(smaller_scores), cost, kind=kind, config=rule, seed_key=seed_key,
    )
    incumbent = tuple(options[-1] if geometry.reverse else options[0] for options in choices)
    incumbent_shadow_vec: list[NDArray[np.float64] | None] = [None]
    best_by_verdict: dict[bool, tuple[tuple[float, float], tuple[int, ...], NDArray[np.float64]]] = {}
    first_by_verdict: dict[bool, tuple[tuple[float, float], tuple[int, ...], NDArray[np.float64]]] = {}

    def _score_one_shadow(rows: NDArray[np.int64]) -> NDArray[np.float64]:
        if score_cache is not None:
            skey = b"one:" + panel_digest(rows)
            sc = score_cache.get(skey)
            if sc is None:
                sc = engine.per_sample(rows, budget)
                score_cache.put(skey, sc, sc.nbytes + 128)
            return sc
        return engine.per_sample(rows, budget)

    def _record_shadow(cells: tuple[int, ...], shadow: NDArray[np.float64], verdict: bool, rank: tuple[float, float]):
        if cells == incumbent and incumbent_shadow_vec[0] is None:
            incumbent_shadow_vec[0] = shadow.copy()
        prev_f = first_by_verdict.get(verdict)
        if prev_f is None or rank < prev_f[0] or (rank == prev_f[0] and cells < prev_f[1]):
            first_by_verdict[verdict] = (rank, cells, shadow.copy())
        prev_b = best_by_verdict.get(verdict)
        if prev_b is None or rank < prev_b[0] or (
            rank == prev_b[0] and (cells > prev_b[1] if geometry.reverse else cells < prev_b[1])
        ):
            best_by_verdict[verdict] = (rank, cells, shadow.copy())

    def evaluate(paths, multiple):
        cache_kw = {} if score_cache is None else {"score_cache": score_cache}
        member_scores = (
            _family_scores(engine, choices, larger.shape, budget, **cache_kw) if multiple else None
        )
        if not multiple and isinstance(paths, list) and len(paths) > 1:
            member_scores = _bounded_family_scores(engine, choices, paths, larger.shape, budget, **cache_kw)
        decisions = []
        for m, cells in enumerate(paths):
            cells_t = tuple(int(x) for x in cells)
            rows = np.asarray(cells_t, np.int64).reshape(larger.shape)
            scores = member_scores[m] if member_scores is not None else _score_one_shadow(rows)
            shadow = view(scores)
            sequence = _SequenceRank(*_point_margins(family.larger, shadow, cost))
            verdict = family.total.passes and sequence.margin > 0.0
            point = _ShadowPoint(verdict, min(family.total.margin, sequence.margin), sequence, cells_t)
            decisions.append(point)
            _record_shadow(cells_t, shadow, verdict, (point.margin, sequence.loso_margin))
        return decisions

    # Wire lossless tropical-potential branch-and-bound on multi-block shadow families (> 4 combinations)
    # when total passes so large K=30 shadow families certify in ~1-2 evaluations instead of 2,048 (F053).
    slot_bounds = None
    base_margin = None
    n_comb = 1
    for opts in choices:
        if len(opts) > 1:
            n_comb *= len(opts)
            if n_comb > 4:
                break
    if family.total.passes and n_comb > 4 and int(rule.shadow_combinations) >= 1:
        sb = _compute_shadow_slot_bounds(engine, choices, larger.shape, incumbent, view, budget)
        if sb is not None:
            inc_rows = np.asarray(incumbent, np.int64).reshape(larger.shape)
            inc_shadow = view(_score_one_shadow(inc_rows))
            base_margin = _point_margins(family.larger, inc_shadow, cost)[0]
            slot_bounds = sb

    winner, details = shadow_family_decision(
        choices,
        view(larger_scores),
        view(smaller_scores),
        cost,
        rule,
        evaluate,
        reverse=geometry.reverse,
        slot_bounds=slot_bounds,
        base_margin=base_margin,
        track_min_accept=decision_options is not None,
    )
    best_entry = best_by_verdict[winner.accept_larger]
    if winner.cells == best_entry[1]:
        chosen_shadow = best_entry[2]
    elif incumbent_shadow_vec[0] is not None and winner.cells == incumbent:
        chosen_shadow = incumbent_shadow_vec[0]
    else:
        chosen_shadow = view(_score_one_shadow(np.asarray(winner.cells, np.int64).reshape(larger.shape)))
    decision = family.decide(chosen_shadow)
    if decision_options is not None:
        decision_options.extend(family.decide(item[2]) for item in first_by_verdict.values())
    details.pop("incumbent_shadow")  # join-only path diagnostic; preserve refinement record shape
    for key in ("verdicts", "sequence_margins", "sequence_loso_margins"):
        details[key] = tuple(details[key])
    return decision, without, int(replaced), details


def _unverified_shadow(details, scope):
    """Unevaluated computational work; empty panels prevent biological tie interpretation."""
    return dict(
        status="count_unverified",
        count_unverified=True,
        unresolved_search=True,
        cause="nearest_shadow_budget",
        reason="count_unverified",
        domain_size=int(details["combinations"]),
        combinations_capped=bool(details.get("combinations_capped", False)),
        evaluated=int(details["evaluated"]),
        scope=scope,
        panels=(),
        representative_prior=None,
    )


def _shadow_flags(flags, details, refits, X):
    """Retain opposing count outcomes of every actually compared tied refit."""
    uncertain = [position for position, value in details.items() if value["unresolved"]]
    if not uncertain:
        return flags
    panels = set(flags.get("unresolved_panels", ()))
    panels.add(tie_rules.panel_key(X))
    panels.update(tie_rules.panel_key(refits[position].rows) for position in uncertain)
    return dict(flags, ambiguous_k=True, unresolved_panels=tuple(sorted(panels)), prior=SHADOW_PRIOR)


def _loso_margin(criterion):
    """The joint decision's leave-one-sample-out margin: the smaller of the two parts'."""
    return float(min(criterion["total"]["loso_margin"], criterion["sequence"]["loso_margin"]))


def _death_class(engine, rows, budget, *, geometry=None):
    """Founders of the larger panel's canonical unrefitted death tie class (the symmetric null):
    founders without a private cell first, otherwise all; when ``geometry`` is provided and all
    founders have private cells, near-zero-distinctness founders (< _OWN_DISTINCT_SITES expected
    private mismatches) are smoothly included alongside the best F0 tie class (D07-14). Cached per panel."""
    rows = np.ascontiguousarray(rows, np.int64)
    token = (rows.shape, rows.tobytes(), geometry is not None)
    cached = engine.ledger.get_death_class(token)
    if cached is not None:
        return cached
    owns = _own_sequence(rows)
    pool = np.flatnonzero(~owns) if not owns.all() else np.arange(len(rows))
    totals = [
        panel_objective(scores)
        for scores in _scores_many(
            engine, [np.delete(rows, f, axis=0) for f in pool.tolist()], budget, "founder_refinement death class"
        )
    ]
    scale = max(abs(t) for t in totals)
    result = ties.policy("assembly.refine_death_class", kind="refine_F", reverse=engine.reverse).classes(
        totals, scale=scale, content=[tie_rules.path_key(rows[f]) for f in pool.tolist()], descending=True
    )
    members = [int(pool[int(i)]) for i in result.members(int(result.classes[result.winner]))]
    if owns.all() and geometry is not None and len(rows) > 1:
        distinctness = _sequence_distinctness(rows, geometry)
        min_d = float(np.min(distinctness))
        if min_d < _OWN_DISTINCT_SITES:
            tol_d = 1e-9 * max(1.0, abs(min_d))
            for f in range(len(rows)):
                if distinctness[f] <= min_d + tol_d and f not in members:
                    members.append(int(f))
    return engine.ledger.remember_death_class(token, members)


def _cached_gate_candidates(gate_evidence, X, chosen, threshold, *, reverse: bool) -> list[int]:
    """Select argmin G_free (plus refine_F tie class) or prescreen-rejected row(s) from an explicit round-local
    ``(g_free, rejected)`` payload (never reads shared mutable ``FounderGate`` caches)."""
    if gate_evidence is None or threshold is None:
        return []
    g_free, rejected = gate_evidence
    thr = float(threshold)
    if g_free is not None:
        pool = [int(d) for d in chosen if int(d) < len(g_free)]
        if not pool:
            return []
        vals = [float(g_free[d]) for d in pool]
        if min(vals) > thr:
            return []
    else:
        pool = [int(d) for d in chosen if int(d) in rejected]
        if not pool:
            return []
        vals = [float(rejected[d]) for d in pool]
    scale = max(abs(thr), max(abs(v) for v in vals))
    result = ties.policy("assembly.refine_death_gate", kind="refine_F", reverse=reverse).classes(
        vals, scale=scale, content=[tie_rules.path_key(X[d]) for d in pool], descending=False
    )
    return [int(pool[int(i)]) for i in result.members(int(result.classes[result.winner]))]


def _symmetric_path_key(path, *, reverse: bool):
    """Canonical path sort key invariant to 0/1 swap, founder permutation, and chromosome mirror."""
    pk = tie_rules.path_key(path)
    rk = pk[::-1]
    pair = (pk, rk) if pk <= rk else (rk, pk)
    return (ties.conv_key(pair, reverse=reverse), ties.conv_key(pk, reverse=reverse))


def _symmetric_panel_key(panel, *, reverse: bool):
    """Canonical panel sort key invariant to 0/1 swap, founder permutation, and chromosome mirror."""
    rev_panel = tuple(sorted(row[::-1] for row in panel))
    pair = (panel, rev_panel) if panel <= rev_panel else (rev_panel, panel)
    return (ties.conv_key(pair, reverse=reverse), ties.conv_key(panel, reverse=reverse))


def _screen_deletion_candidates(
    engine, X, F, chosen, screen_cap, budget, *, gate_evidence=None, threshold=None, extra_candidates=()
) -> list[int]:
    """Keep top ``screen_cap`` candidates by descending unrefitted F0(X \\ d) plus the refine_F tie class
    at the cut up to ``2 * screen_cap`` total (truncated in deterministic mirror-symmetric canonical order,
    recording truncation in ``engine.census`` when present), plus explicit round-local self-gate rejections
    and low-distinctness candidates (D07-14) capped to ``2 * screen_cap``.
    Complete a nearly exhaustive screen within the same doubled cap.
    """
    if len(chosen) <= screen_cap:
        return list(chosen)
    scored = _scores_many(
        engine, [np.delete(X, d, axis=0) for d in chosen], budget, "founder_refinement deletion screen"
    )
    totals = [panel_objective(vec) for vec in scored]
    rev = bool(getattr(engine, "reverse", False))
    result = ties.policy("assembly.refine_death_screen", kind="refine_F", reverse=rev).classes(
        totals, scale=F, content=[tie_rules.path_key(X[d]) for d in chosen], descending=True
    )
    cut_class = int(result.classes[int(result.order[screen_cap - 1])])
    cut_cap = 2 * int(screen_cap)
    before_cut = [i for i in range(len(chosen)) if int(result.classes[i]) < cut_class]
    at_cut = [i for i in range(len(chosen)) if int(result.classes[i]) == cut_class]
    if len(before_cut) + len(at_cut) <= cut_cap:
        kept_idx = before_cut + at_cut
    else:
        at_cut_sorted = sorted(at_cut, key=lambda i: _symmetric_path_key(X[chosen[i]], reverse=rev))
        kept_idx = before_cut + at_cut_sorted[: max(0, cut_cap - len(before_cut))]
        prefix = getattr(engine, "census_prefix", None)
        ckey = "cut_class_truncated" if prefix is None else f"{prefix}/cut_class_truncated"
        tie_rules.census(
            "assembly.refine_death_screen",
            ckey,
            [float(len(before_cut) + len(at_cut)), float(len(kept_idx))],
            sink=getattr(engine, "census", None),
        )
    kept = {int(chosen[i]) for i in kept_idx}
    gate_cands = _cached_gate_candidates(gate_evidence, X, chosen, threshold, reverse=rev)
    if len(gate_cands) > cut_cap:
        gate_cands = sorted(gate_cands, key=lambda d: _symmetric_path_key(X[d], reverse=rev))[:cut_cap]
    kept.update(gate_cands)
    if extra_candidates:
        extras = [int(d) for d in extra_candidates if int(d) in chosen]
        if len(extras) > cut_cap:
            extras = sorted(extras, key=lambda d: _symmetric_path_key(X[d], reverse=rev))[:cut_cap]
        kept.update(extras)
    # The score before fitting can rank the best converged deletion last.
    # Complete the search when this costs one refit and leaves the limit
    # on a truncated tie class intact. Preserve the original proposal order.
    if len(kept) + 1 == len(chosen) and len(kept) < cut_cap:
        return list(chosen)
    return [d for d in chosen if d in kept]


def _batch_deletion_starts(
    X: NDArray[np.int64],
    step: int,
    cap: int,
    f0_totals: Sequence[float],
    scale: float,
    g_free: NDArray[np.float64] | None,
    *,
    reverse: bool,
) -> list[tuple[int, ...]]:
    """Build up to ``cap`` distinct, twin-proof size-``step`` drop tuples from ``X`` (K x B).

    (1) Greedy private-cell elimination recomputing private-cell counts after each drop (so dropping one copy
    of an exact duplicate pair immediately protects its partner), breaking ties by highest F0(X \\ f) and
    ``tie_rules.path_key``; (2) twin-safe top-``step`` descending F0(X \\ f); (3) optional twin-safe top-``step``
    ascending cached ``G_free``; (4) greedy private-cell skip-first variants across distinct remaining rows.
    """
    X = np.ascontiguousarray(X, np.int64)
    k = len(X)
    keys = [tie_rules.path_key(X[f]) for f in range(k)]
    row_bytes = [np.ascontiguousarray(X[f], np.int64).tobytes() for f in range(k)]
    orig_counts: dict[bytes, int] = {}
    for rb in row_bytes:
        orig_counts[rb] = orig_counts.get(rb, 0) + 1
    f0_res = ties.policy("assembly.refine_death_screen", kind="refine_F", reverse=reverse).classes(
        [float(v) for v in f0_totals], scale=scale, content=keys, descending=True
    )
    f0_q = float(f0_res.quantum)
    out: list[tuple[int, ...]] = []
    seen_panels: set[Any] = set()

    def add_start(dropped_seq: Sequence[int]) -> None:
        if len(out) >= cap or len(dropped_seq) != step:
            return
        dropped = tuple(sorted(int(d) for d in dropped_seq))
        pkey = tie_rules.panel_key(np.delete(X, dropped, axis=0))
        if pkey not in seen_panels:
            seen_panels.add(pkey)
            out.append(dropped)

    def order_priv_group(grp: list[int]) -> list[int]:
        if len(grp) <= 1:
            return grp
        res = ties.fixed_policy("assembly.refine_death_screen", f0_q, reverse=reverse).classes(
            [float(f0_totals[d]) for d in grp], content=[keys[d] for d in grp], descending=True
        )
        return [grp[int(i)] for i in res.order]

    # Precompute dense per-block row codes + (count, xor-of-owners) tables once in O(K B) so greedy_private
    # maintains exact private-cell counts incrementally in O(K B) per call instead of O(K^3 B) (K-02).
    b_cols = int(X.shape[1])
    code = np.empty((k, b_cols), np.int64)
    init_cnt = np.zeros((b_cols, k), np.int64)
    init_xor = np.zeros((b_cols, k), np.int64)
    for j in range(b_cols):
        seen_v: dict[int, int] = {}
        col = X[:, j]
        for f in range(k):
            v = int(col[f])
            c_id = seen_v.get(v)
            if c_id is None:
                c_id = len(seen_v)
                seen_v[v] = c_id
            code[f, j] = c_id
            init_cnt[j, c_id] += 1
            init_xor[j, c_id] ^= f
    b_idx = np.arange(b_cols, dtype=np.int64)
    init_priv = (init_cnt[b_idx[None, :], code] == 1).sum(axis=1) if b_cols > 0 else np.zeros(k, np.int64)

    def greedy_private(first_pick: int | None = None) -> list[int]:
        cnt = init_cnt.copy()
        xor_owner = init_xor.copy()
        priv = init_priv.copy()
        sentinel = b_cols + 1
        dropped: list[int] = []

        def remove_row(d: int) -> None:
            dropped.append(d)
            priv[d] = sentinel
            if b_cols > 0:
                cs = code[d]
                cnt[b_idx, cs] -= 1
                xor_owner[b_idx, cs] ^= d
                newly = np.flatnonzero(cnt[b_idx, cs] == 1)
                if newly.size:
                    np.add.at(priv, xor_owner[newly, cs[newly]], 1)

        if first_pick is not None:
            remove_row(int(first_pick))
        while len(dropped) < step:
            min_p = int(priv.min())
            grp = np.flatnonzero(priv == min_p).tolist()
            pick = order_priv_group(grp)[0]
            remove_row(pick)
        return dropped

    def twin_safe_prefix(order: Sequence[int]) -> list[int]:
        rem = dict(orig_counts)
        dropped: list[int] = []
        used: set[int] = set()
        # Pass 1: shed extra copies of exact duplicates first while keeping one copy of each group.
        for d in order:
            if len(dropped) == step:
                return dropped
            rb = row_bytes[d]
            if rem[rb] >= 2:
                rem[rb] -= 1
                dropped.append(d)
                used.add(d)
        # Pass 2: unique (non-duplicated) rows next, so no duplicate pair loses both copies prematurely.
        for d in order:
            if len(dropped) == step:
                return dropped
            if d not in used and orig_counts[row_bytes[d]] == 1:
                dropped.append(d)
                used.add(d)
        # Pass 3: remaining last copies only if step exceeds all duplicates + singletons.
        for d in order:
            if len(dropped) == step:
                return dropped
            if d not in used:
                dropped.append(d)
                used.add(d)
        return dropped

    add_start(greedy_private(None))
    add_start(twin_safe_prefix([int(i) for i in f0_res.order]))
    if g_free is not None and len(g_free) == k and len(out) < cap:
        g_vals = [float(g_free[f]) for f in range(k)]
        g_res = ties.policy("assembly.refine_death_gate", kind="refine_F", reverse=reverse).classes(
            g_vals, scale=max(1.0, max(abs(v) for v in g_vals)), content=keys, descending=False
        )
        add_start(twin_safe_prefix([int(i) for i in g_res.order]))
    if len(out) < cap:
        by_priv: dict[int, list[int]] = {}
        for f in range(k):
            by_priv.setdefault(int(init_priv[f]), []).append(f)
        init_order: list[int] = []
        for pv in sorted(by_priv):
            init_order.extend(order_priv_group(by_priv[pv]))
        seen_rb: set[bytes] = set()
        distinct_first: list[int] = []
        for d in init_order:
            rb = row_bytes[d]
            if rb not in seen_rb:
                seen_rb.add(rb)
                distinct_first.append(d)
        for d in distinct_first[1:]:
            if len(out) >= cap:
                break
            add_start(greedy_private(d))
    return out


@_gated
def _symmetric_decision(
    engine,
    geometry,
    larger,
    larger_scores,
    smaller_scores,
    budget,
    cost,
    rule,
    seed_key,
    kind,
    view,
    *,
    decision_options=None,
    gate=None,
    smaller_rows=None,
    preserve_self_gate: bool = False,
    step: int = 1,
    score_cache: _RoundScoreCache | None = None,
):
    """Symmetric count null: the sequence reference is the larger panel minus its own
    canonical death candidate in either direction, so the same two endpoints get the same decision
    whichever was the incumbent. Every member of the death tie class is evaluated; disagreement takes
    smaller K with ambiguity (the existing nearest-shadow convention). For multi-drop probes
    (``step >= 2``), evaluates cumulative code ``sum_{j=K-step+1}^K C_j`` against ``smaller_rows``
    (with single-row no-private shortcut disabled so one redundant row cannot zero out ``step`` drops)
    and gates against ``smaller_rows`` using the cumulative threshold (keeping single-row ``C_K`` for
    ``preserve_self_gate``)."""
    eff_step = int(step)
    cache_kw = {} if score_cache is None else {"score_cache": score_cache}
    if eff_step >= 2 and smaller_rows is not None and len(smaller_rows) > 0:
        batch_cost = _CumulativeCode(cost, eff_step)
        absent = _absent_rows(larger, smaller_rows)
        rep = int(absent[0]) if absent else 0
        family = []
        decision, without, cells, detail = _shadow_decision(
            engine,
            geometry,
            larger,
            larger_scores,
            smaller_scores,
            smaller_rows,
            budget,
            batch_cost,
            rule,
            seed_key,
            kind,
            view,
            decision_options=family,
            allow_private_shortcut=False,
            **cache_kw,
        )
        members = [rep]
        outcomes = [(rep, decision, without, cells, detail, family)]
        seq_null_name = "larger_minus_smaller"
        self_gate_thr = cost.at(len(larger), include_start=False).threshold
    else:
        members = _death_class(engine, larger, budget, geometry=geometry)
        seq_null_name = "larger_minus_death_class"
        self_gate_thr = None

        def member(child, founder):
            family = []
            decision, without, cells, detail = _shadow_decision(
                engine,
                geometry,
                larger,
                larger_scores,
                smaller_scores,
                np.delete(larger, founder, axis=0),
                child,
                cost,
                rule,
                seed_key,
                kind,
                view,
                decision_options=family,
                **cache_kw,
            )
            return founder, decision, without, cells, detail, family

        # The members' decisions are independent (each its own family and seed stream): concurrent, in member order.
        if len(members) < 2:
            outcomes = [member(budget, founder) for founder in members]
        else:
            outcomes = [None] * len(members)
            # Each decision may build a shadow-family table (FAMILY_BYTES at most) and score panels.
            member_bytes = FAMILY_BYTES + _score_bytes(engine, len(larger))
            for wave in _waves([member_bytes] * len(members)):
                for offset, outcome in budget.concurrent(
                    [lambda child, founder=members[i]: member(child, founder) for i in wave],
                    label="founder_refinement death class decisions",
                ):
                    outcomes[wave[offset]] = outcome
    founder, decision, without, cells, detail, _ = min(
        outcomes,
        key=lambda x: (
            x[1].accept_larger,
            x[1].margin,
            x[1].sequence.loso_margin,
            ties.conv_key(tie_rules.path_key(larger[x[0]]), reverse=engine.reverse),
        ),
    )
    detail = dict(detail)
    # The least-margin member is a representative of the comparison, not of
    # the work done. An overflow in a different member still needs disclosure.
    unverified = tuple(
        dict(
            founder=int(x[0]),
            combinations=int(x[4]["combinations"]),
            combinations_capped=bool(x[4].get("combinations_capped", False)),
            evaluated=int(x[4]["evaluated"]),
        )
        for x in outcomes if x[4].get("count_unverified")
    )
    if unverified:
        detail.update(count_unverified=True, unverified_members=unverified)
    raw_options = [opt for x in outcomes for opt in (x[5] or [x[1]])]
    any_larger = bool(decision.accept_larger or any(opt.accept_larger for opt in raw_options))
    gate_rejected = False
    gate_borderline = False
    gate_stats: dict = {}
    if any_larger and gate is not None:
        with budget.scope(sample_threads(engine.workspace.samples, budget)):
            admitted, tested = _gate_admits(
                gate,
                larger,
                int(founder),
                decision.cost.threshold,
                smaller_rows,
                preserve_self_gate=preserve_self_gate,
                diagnostics=gate_stats,
                self_gate_threshold=self_gate_thr,
            )
        detail["gate_rows"] = tested
        if not admitted:
            gate_rejected = True
        g_margin = gate_stats.get("gate_margin")
        g_band = gate_stats.get("gate_band")
        if (
            g_margin is not None
            and g_band is not None
            and math.isfinite(g_margin)
            and g_band > 0.0
            and abs(g_margin) <= g_band
        ):
            gate_borderline = True
        detail.update(
            gate_rejected=gate_rejected,
            gate_g_free=gate_stats.get("g_free"),
            gate_sw1=gate_stats.get("sw1"),
            gate_total_g=gate_stats.get("total_g"),
            gate_mean_sw1=gate_stats.get("mean_sw1"),
            gate_relink_weight=gate_stats.get("relink_weight"),
            gate_margin=g_margin,
            gate_band=g_band,
            gate_borderline=gate_borderline,
        )
    if gate_rejected:
        # Clear gate rejection clears ambiguity; near-threshold borderline rejection (within [-band, 0])
        # propagates ambiguity symmetrically with borderline admission (D07-04 / W2C D06-01 parity).
        decision = replace(decision, accept_larger=False, ambiguous=bool(gate_borderline))
        detail.update(
            unresolved=False,
            sequence_null=seq_null_name,
            member_unresolved=(False,) * len(outcomes),
            member_details=tuple(
                dict(
                    founder=int(x[0]),
                    accept_larger=False,
                    margin=float(x[1].margin),
                    unresolved=False,
                    evaluated=int(x[4].get("evaluated", 0)),
                )
                for x in outcomes
            ),
            sequence_founder=int(founder),
            death_class=tuple(members),
            death_class_verdicts=(False,) * len(outcomes),
        )
        if decision_options is not None:
            decision_options.extend(
                replace(opt, accept_larger=False, ambiguous=bool(gate_borderline))
                if (opt.accept_larger or opt.ambiguous != bool(gate_borderline))
                else opt
                for opt in raw_options
            )
    else:
        disagree = len({x[1].accept_larger for x in outcomes}) > 1
        # Reference disagreement is ambiguous; member shadows preserve their bootstrap band.
        member_unresolved = any(bool(x[4].get("unresolved")) for x in outcomes)
        if disagree or member_unresolved:
            decision = replace(decision, accept_larger=False, ambiguous=decision.ambiguous or disagree or gate_borderline)
        elif gate_borderline and decision.accept_larger:
            decision = replace(decision, ambiguous=True)
        detail.update(
            unresolved=bool(disagree or member_unresolved),
            sequence_null=seq_null_name,
            member_unresolved=tuple(bool(x[4].get("unresolved")) for x in outcomes),
            member_details=tuple(
                dict(
                    founder=int(x[0]),
                    accept_larger=bool(x[1].accept_larger),
                    margin=float(x[1].margin),
                    unresolved=bool(x[4].get("unresolved")),
                    evaluated=int(x[4].get("evaluated", 0)),
                )
                for x in outcomes
            ),
            sequence_founder=int(founder),
            death_class=tuple(members),
            death_class_verdicts=tuple(bool(x[1].accept_larger) for x in outcomes),
        )
        if decision_options is not None:
            decision_options.extend(raw_options)
    return decision, without, cells, detail


def _absent_rows(larger, smaller) -> tuple[int, ...]:
    """Rows of ``larger`` (int K1 x B) whose path no row of ``smaller`` (int K x B) repeats over the span, each row
    of ``smaller`` standing for at most one row of ``larger``; ascending."""
    unused = {}
    for path in np.ascontiguousarray(np.asarray(smaller, np.int64)):
        unused[path.tobytes()] = unused.get(path.tobytes(), 0) + 1
    absent = []
    for index, path in enumerate(np.ascontiguousarray(np.asarray(larger, np.int64))):
        if unused.get(path.tobytes(), 0):
            unused[path.tobytes()] -= 1
        else:
            absent.append(index)
    return tuple(absent)


def _relinking_weight(larger, smaller) -> float:
    """Continuous C^1 relinking weight in [0, 1] measuring surviving-row divergence (D07-04).

    Zero when ``smaller`` repeats its rows verbatim from ``larger`` (no surviving-row edits, e.g.
    ``len(absent) == 1`` on step-1 deletion); ramps smoothly via smoothstep over the block-span
    fraction of unmatched surviving-row block edits up to ``_RELINK_FULL_FRAC`` (0.5 spans).
    Eliminates the 1-block-cell exact-path-equality ``len(absent) == 1 <-> 2`` cliff.
    """
    if smaller is None or len(smaller) == 0:
        return 0.0
    l_arr = np.ascontiguousarray(np.asarray(larger, np.int64))
    s_arr = np.ascontiguousarray(np.asarray(smaller, np.int64))
    blocks = int(l_arr.shape[1])
    if blocks == 0:
        return 0.0
    l_unused: dict[bytes, list[int]] = {}
    for idx, row in enumerate(l_arr):
        l_unused.setdefault(row.tobytes(), []).append(idx)
    rem_small: list[np.ndarray] = []
    matched_large: set[int] = set()
    for row in s_arr:
        key = row.tobytes()
        bucket = l_unused.get(key)
        if bucket:
            matched_large.add(bucket.pop())
        else:
            rem_small.append(row)
    if not rem_small:
        return 0.0
    rem_large = [l_arr[i] for i in range(len(l_arr)) if i not in matched_large]
    if not rem_large:
        return 1.0
    rem_large_arr = np.asarray(rem_large, np.int64)
    total_diff = 0
    for s_row in rem_small:
        diffs = np.count_nonzero(rem_large_arr != s_row[None, :], axis=1)
        total_diff += int(np.min(diffs))
    relink_frac = float(total_diff) / float(blocks)
    return _smoothstep(relink_frac / _RELINK_FULL_FRAC)


def _gate_admits(
    gate,
    larger,
    founder,
    threshold,
    smaller_rows,
    *,
    preserve_self_gate: bool = False,
    diagnostics: dict | None = None,
    self_gate_threshold=None,
):
    """(admitted, tested rows) of the refinement's founder gate on a count decision that keeps ``larger``.

    Uses continuous relinking weight ``w_relink`` (D07-04) rather than binary ``len(absent) >= 2`` so
    a single surviving-row block-cell edit cannot discontinuously unlock full ``mean_sw1`` or
    unconditional ``preserve_self_gate`` admission, while preserving exact behavior on pure subsets
    (``w_relink == 0``) and genuine musical-chairs relinkings (``w_relink == 1``). Also records
    continuous ``gate_margin`` and ``gate_band`` (``FounderGate.gate_outcome`` / ``_gate_uncertainty_band``)
    for coherent near-threshold ambiguity propagation.
    """
    absent = () if smaller_rows is None or len(smaller_rows) == 0 else _absent_rows(larger, smaller_rows)
    is_real_gate = (
        isinstance(gate, FounderGate)
        and "admits" not in vars(gate)
        and type(gate).admits is _FOUNDER_GATE_ADMITS
    )
    if not absent:
        if is_real_gate and hasattr(gate, "gate_outcome"):
            admitted, margin, band = gate.gate_outcome(larger, founder, "refinement", threshold, smaller_rows)
            if diagnostics is not None:
                diagnostics.update(gate_margin=float(margin), gate_band=float(band), relink_weight=0.0)
            return bool(admitted), (founder,)
        return gate.admits(larger, founder, "refinement", threshold, smaller_rows), (founder,)
    if threshold is None:
        return True, absent
    # Respect custom gate stubs or tests that monkeypatch FounderGate.admits on the instance or class.
    if (
        not hasattr(gate, "carrier_evidence")
        or "admits" in vars(gate)
        or (isinstance(gate, FounderGate) and type(gate).admits is not _FOUNDER_GATE_ADMITS)
    ):
        return any(gate.admits(larger, row, "refinement", threshold, smaller_rows) for row in absent), absent
    thr = float(threshold)
    band = float(_gate_uncertainty_band(thr)) if is_real_gate else 0.0
    w_relink = _relinking_weight(larger, smaller_rows)
    g_vals: list[float] = []
    sw_vals: list[float] = []
    if len(absent) > 1 and hasattr(gate, "prefetch"):
        gate.prefetch(larger, absent, smaller_rows)
    need_switches = (
        w_relink > 0.0
        and not (preserve_self_gate and w_relink >= 1.0)
        and hasattr(gate, "bound_skips")
        and hasattr(gate, "carrier_evidence_with_switches")
    )
    for row in absent:
        g_val = float(gate.carrier_evidence(larger, row, smaller_rows))
        g_vals.append(g_val)
        if need_switches:
            exact_val = float(gate.carrier_evidence_with_switches(larger, row, smaller_rows))
            sw = exact_val - g_val
            sw_vals.append(sw if sw > 0.0 else 0.0)
    total_g = math.fsum(g_vals)
    mean_sw1 = math.fsum(sw_vals) / len(absent) if sw_vals else 0.0
    self_thr = threshold if self_gate_threshold is None else self_gate_threshold
    admitted = False
    eff_margin = total_g - thr
    if total_g > thr:
        admitted = True
        eff_margin = total_g - thr
    elif w_relink > 0.0 and hasattr(gate, "bound_skips"):
        if preserve_self_gate:
            if w_relink >= 1.0:
                admitted = bool(gate.bound_skips(larger, self_thr))
                eff_margin = float("inf") if admitted else (total_g - thr)
            else:
                eff_score = total_g + w_relink * max(mean_sw1, thr)
                eff_margin = eff_score - thr
                if eff_score > thr:
                    admitted = bool(gate.bound_skips(larger, self_thr))
        else:
            eff_score = total_g + w_relink * mean_sw1
            eff_margin = eff_score - thr
            if eff_score > thr:
                admitted = bool(gate.bound_skips(larger, self_thr))
    if diagnostics is not None:
        diagnostics.update(
            g_free=tuple(g_vals),
            sw1=tuple(sw_vals),
            total_g=total_g,
            mean_sw1=mean_sw1,
            relink_weight=w_relink,
            gate_margin=eff_margin,
            gate_band=band,
        )
    return admitted, absent


def _score_bytes(engine, founders: int) -> int:
    """Transient bytes of one engine.per_sample of a K = founders panel: its int16 alleles, the
    <= SCORE_DOSAGE_BYTES pair-dosage strip when objective.score_panel uses table/chunked mode
    (parameters.PAIR_TABLE_BYTES), the per-sample DP rows, its result, and one streaming window
    (0 when resident, since unleased worker threads allocate a fresh view per concurrent call)."""
    from .parameters import PAIR_TABLE_BYTES

    ws = engine.workspace
    sites = int(ws.offsets[-1])
    states = founders * (founders + 1) // 2
    table = sites * states
    dos_bytes = min(table, max(states, SCORE_DOSAGE_BYTES)) if table <= PAIR_TABLE_BYTES else 0
    win_bytes_fn = getattr(getattr(ws, "windows", None), "window_bytes", None)
    win_bytes = 0 if win_bytes_fn is None else int(win_bytes_fn())
    return 2 * founders * sites + dos_bytes + 8 * int(ws.samples) * states + 8 * int(ws.samples) + win_bytes


def _waves(sizes):
    """Consecutive index ranges whose summed bytes stay within COUNT_FANOUT_BYTES (at least one item each)."""
    start, total = 0, 0
    for index, size in enumerate(sizes):
        if index > start and total + size > COUNT_FANOUT_BYTES:
            yield range(start, index)
            start, total = index, 0
        total += size
    if start < len(sizes):
        yield range(start, len(sizes))


@_gated
def _scores_many(engine, panels, budget, label):
    """engine.per_sample of several panels as concurrent in-process tasks, each on its live share of the budget;
    results in input order.
    Scores never depend on threads (fixed-order per-sample recursions). Each task holds its transient bytes
    with the run's memory governor, so concurrent scorings are paced by memory."""
    if len(panels) < 2:
        return [engine.per_sample(panel, budget) for panel in panels]
    results = [None] * len(panels)
    sizes = [_score_bytes(engine, len(panel)) for panel in panels]
    for wave in _waves(sizes):
        for offset, scores in budget.concurrent(
            [lambda child, panel=panels[i]: engine.per_sample(panel, child) for i in wave],
            label=label,
        ):
            results[wave[offset]] = scores
    return results


def _fit_many(engine, starts, labels, budget, companions=(), *, fixing_probe_cap: int = 0):
    """Converge several independent starts concurrently; results (Fits) in input order. Each fit's
    share of the budget is re-read within its phases, so the last fits take over the finished
    ones' cores; a fit splits its share between its two searches. Its two searches reserve their
    message arrays (engine.converge: fit_bytes each, base's two per fit), so a fit reserves nothing more.
    companions: further independent work of other count histories (functions of a child team returning nothing:
    _RootStart.converge) run as more children of the same batch; their results are not returned."""
    results = [None] * len(starts)
    ordinals = engine.bind_fits(
        len(starts), [(label, start, "fit") for label, start in zip(labels, starts, strict=False)]
    )
    fix_kw = (
        {"fixing_probe_cap": int(fixing_probe_cap)}
        if (fixing_probe_cap > 0 and getattr(engine, "_supports_fixing_probe_cap", False))
        else {}
    )
    functions = [
        lambda child, start=start, label=label, ordinal=ordinal: engine.converge(
            start, label, child, ordinal=ordinal, **fix_kw
        )
        for start, label, ordinal in zip(starts, labels, ordinals, strict=False)
    ]
    failures = []
    try:
        for index, fit in budget.concurrent(
            [*functions, *_companion_children(engine, companions, failures)], label="founder_refinement fits"
        ):
            if index < len(starts):
                results[index] = fit
    except WindowWorkLimit:
        # Recoverable stops drain live calls. Restore the original stop if a
        # companion caused this abort, but never mask a fatal child as retryable.
        if failures:
            raise failures[0] from None
        raise
    return results


def _companion_children(engine, companions, failures):
    """Companion work as children of a fit batch. The engine is marked speculative (fit ordinals of interleaved
    histories are not the sequential driver order: refine_component reruns a component sequentially if its
    window-work account stops), and a failing companion stops every other fit of the attempt at its next window
    solve (count._concurrently's fail-fast rule); its failure is appended to ``failures``."""
    if not companions:
        return []
    engine.speculative = True

    def guarded(function, child):
        try:
            function(child)
        except BaseException as error:
            failures.append(error)
            engine.windows.work.abort()
            raise

    return [partial(guarded, function) for function in companions]


def _count_refit_endpoints(engine, chosen, refits):
    """Complete observed fixed-K endpoints with their original count references.

    Convergence already computed both directions of each tied fit. Count-margin
    selection must see this family before a naming convention picks its primary.
    Expansion adds no search or continuation leaf. Exact Fit variants retain
    their own weak-junction records. Only surviving count outputs may continue;
    the old pre-count direction family cannot re-enter terminal alternatives.
    """
    if not any(fit.summary.tied_panels for fit in refits):
        return chosen, refits, False
    origins, endpoints = [], []
    for candidate, fit in zip(chosen, refits, strict=False):
        label = fit.summary.label
        # A label-only pending vector belongs to the primary, not a companion.
        pending = engine.ledger.fit_scores.pop(label, None)
        if pending is not None:
            engine.ledger.publish_score(tie_rules.panel_key(fit.rows), pending)
        variants = (fit,)
        if fit.summary.tied_panels:
            token = getattr(engine.ledger, "invocation_tokens", {}).get(label, (label, engine.ledger.invocations[label]))
            variants = engine.ledger.fits[token]
        for variant in sorted(variants, key=lambda item: tie_rules.panel_key(item.rows)):
            origins.append(candidate)
            endpoints.append(
                replace(variant, summary=replace(variant.summary, tied_panels=(), tied_scores=(), tied_switches=()))
            )
    return origins, endpoints, True


def _refit_choice(values, keys, scale, counter=None, census_key=None, *, reverse, sink=None):
    """The refit decided at a count step: the content-smallest member (keys: the deleted founder's
    row path) of the best tie class of the refits' F (quantum at |scale|, the incumbent's
    F). Returns (position, positions of its class in decision order)."""
    quantum = tie_rules.quantum("refine_F", scale)
    result = ties.fixed_policy("assembly.refine_refit", quantum, reverse=reverse).classes(
        [float(v) for v in values], content=keys, descending=True
    )
    tie_rules.add_decision(
        counter,
        "assembly.refine_refit",
        result,
        [float(v) for v in values],
        quantum,
        tie_rules.motion("refine_F", scale),
        descending=True,
    )
    tie_rules.census("assembly.refine_refit", census_key, [-float(v) for v in values], sink=sink)
    pick = result.winner
    members = [int(i) for i in result.members(int(result.classes[pick]))]
    return pick, members


def _resulting_panel(X, refit_rows, accept_larger):
    """Content key of the panel a deletion decision selects: the incumbent X when it keeps the larger panel, else
    the refit. Every count refit is a deletion refit (deletion_round fits X without one founder, and a fit never
    changes its number of founders), so the refit is always the smaller panel."""
    return tie_rules.panel_key(X if accept_larger else refit_rows)


def _tied_resolution(members, pick, outcomes, refits, X, engine, budget):
    """The count decision among the members of the selected refit's tie class (refits whose F
    the data do not separate), decided by the data where they can and by stated priors otherwise -- never by
    index or content order.

    outcomes: {position: CountDecision} of every member. When the members disagree on the decision (one
    would keep the larger panel, another accept the smaller), the smaller K is taken (parsimony: the side the
    count rule takes at an exact zero margin) and flagged ambiguous_k. Among the members giving the decision
    taken, the one whose count margin most strongly supports it is chosen (the most negative margin for the
    smaller panel, the most positive for the larger), by tie classes of the margins (count_margin quantum);
    members still tied are alternatives: when their resulting panels differ, the set is released flagged and
    fewest exact-optimal switches and then the content convention choose the representative.
    A decision that keeps the incumbent panel X has no alternatives. Returns (position, record flags)."""
    if len(members) < 2:
        return pick, dict(competitive_fits=(refits[pick].summary.label,))
    taken_larger = {position: bool(outcomes[position].accept_larger) for position in members}
    disagree = len(set(taken_larger.values())) > 1
    # accept_larger False = the smaller panel (deletion accepted)
    candidates = [p for p in members if not taken_larger[p]] if disagree else list(members)
    larger_side = taken_larger[candidates[0]]

    def panel_of(position):
        return _resulting_panel(X, refits[position].rows, taken_larger[position])

    margins = [float(outcomes[p].margin) for p in candidates]
    contents = [panel_of(p) for p in candidates]
    quantum = tie_rules.quantum("count_margin")
    result = ties.fixed_policy("assembly.refine_eligible", quantum, reverse=engine.reverse).classes(
        margins, content=contents, descending=larger_side
    )
    winner = candidates[result.winner]
    tied = [candidates[i] for i in result.members(int(result.classes[result.winner]))]
    distinct = sorted({panel_of(p) for p in tied})
    flags = dict(
        ambiguous_k=bool(disagree),
        prior="smaller_k" if disagree else "margin",
        competitive_fits=tuple(sorted(refits[p].summary.label for p in tied)),
    )
    if disagree:
        # These are the actual opposing count outcomes, before the smaller-K prior.
        flags["unresolved_panels"] = tuple(
            sorted(set(flags.get("unresolved_panels", ())) | {panel_of(p) for p in members})
        )
    if len(distinct) > 1:
        flags["alternatives"] = tuple(distinct)
        counts = _switches_many(engine, distinct, budget, "founder_refinement tied resolution switches")
        minimum = min(counts.values())
        eligible = [p for p in tied if counts[panel_of(p)] == minimum]
        winner = ties.conv_sorted(eligible, key=panel_of, reverse=engine.reverse)[0]
        flags["prior"] += "+fewest_switches"
    return winner, flags


def _eligible_count_records(X, members, outcomes, refits, shadow_options, shadow_details, *, reverse):
    """Actual evaluated outcomes in each verdict's winning count-margin class."""

    def panel_of(position, decision):
        return _resulting_panel(X, refits[position].rows, decision.accept_larger)

    records = []
    for position in members:
        observed = shadow_options.get(position, ())
        if shadow_details[position].get("unresolved") and observed and not shadow_details[position].get("overshoot_guarded"):
            for verdict in sorted({bool(d.accept_larger) for d in observed}):
                decision = min(
                    (d for d in observed if bool(d.accept_larger) == verdict),
                    key=lambda d: (d.margin, d.sequence.loso_margin),
                )
                records.append((position, decision, panel_of(position, decision)))
        else:
            decision = outcomes[position]
            records.append((position, decision, panel_of(position, decision)))
    eligible = []
    for verdict in sorted({bool(item[1].accept_larger) for item in records}):
        group = [item for item in records if bool(item[1].accept_larger) == verdict]
        values = [float(item[1].margin) for item in group]
        classes = ties.fixed_policy(
            "assembly.refine_eligible", tie_rules.quantum("count_margin"), reverse=reverse
        ).classes(values, content=[item[2] for item in group], descending=verdict)
        eligible.extend(group[int(i)] for i in classes.members(int(classes.classes[classes.winner])))
    return records, eligible


def _endpoint_evaluations(
    X, chosen, refits, members, outcomes, shadow_options, shadow_details, selected, view, *, reverse, drop_sets=None
):
    """Complete observed endpoint audit, before any representative convention."""
    records, eligible = _eligible_count_records(
        X, members, outcomes, refits, shadow_options, shadow_details, reverse=reverse
    )
    accepted = {(p, bool(d.accept_larger)) for p, d, _ in eligible}
    table = []
    for position, (origin, fit) in enumerate(zip(chosen, refits, strict=False)):
        evaluated = position in outcomes
        drop_ref = origin if drop_sets is None else drop_sets[int(origin)]
        reference = np.delete(X, drop_ref, axis=0)
        table.append(
            dict(
                candidate=int(origin),
                fit=fit.summary.label,
                endpoint=tie_rules.panel_key(fit.rows),
                F=float(fit.summary.F),
                reference=tie_rules.panel_key(reference),
                best_F=evaluated,
                selected_refit=position == selected,
                criteria=tuple(
                    dict(
                        criterion=view.record(d),
                        resulting_panel=panel,
                        margin_eligible=(position, bool(d.accept_larger)) in accepted,
                    )
                    for p, d, panel in records
                    if p == position
                ),
            )
        )
    return tuple(table)


def _count_choice(
    engine, kind, label, X, members, resolved, outcomes, refits, shadow_options, shadow_details, flags, *, eligible=None,
):
    """Eligible evaluated decision outputs, selected before replaying ordinary history.

    Compare F in the caller, then the existing count-margin class separately on
    each actually observed verdict. A computational shadow overflow supplies only
    its nominal criterion. Exact opposed shadow verdicts supply actual criteria,
    never a manufactured verdict. Within one verdict, the shadow representative
    remains its least margin, as in _shadow_decision.
    """

    def panel_of(position, decision):
        return _resulting_panel(X, refits[position].rows, decision.accept_larger)

    if eligible is None:
        _, eligible = _eligible_count_records(
            X, members, outcomes, refits, shadow_options, shadow_details, reverse=engine.reverse
        )
    nominal = panel_of(resolved, outcomes[resolved])
    options = {}
    for position, decision, panel in eligible:
        options.setdefault(panel, (position, decision))
        if position == resolved and panel == nominal:
            options[panel] = position, outcomes[resolved]
    if len(options) < 2:
        return resolved, outcomes[resolved], flags
    # The incumbent's normal margin/prior choice must belong to the complete family.
    assert nominal in options
    encoded = np.ascontiguousarray(X, np.int64)
    token = hashlib.sha256(repr((kind, label, encoded.shape)).encode() + encoded.tobytes()).hexdigest()
    wanted = engine.ledger.forced_count_choices.get(token, nominal)
    if wanted not in options:
        raise ValueError("Count replay choice is not an eligible evaluated outcome")
    position, decision = options[wanted]
    panels = tuple(sorted(options))
    source = dict(
        panels=panels,
        source_decision=label,
        source_count_kind=kind,
        source_count_key=token,
        selected_panel=wanted,
        representative_prior=flags.get("prior"),
        source_reason=(
            "nearest_shadow_count"
            if any(d.get("unresolved") for d in shadow_details.values())
            else "tied_count_candidates"
        ),
        status="ambiguous_k" if len({len(p) for p in panels}) > 1 else "same_k_tie",
    )
    engine.ledger.count_families[token] = source
    engine.ledger.chosen_count_panels[token] = wanted
    # A direction tie in any fit from the selected verdict's winning margin
    # class still needs its own continuation; another verdict is another branch.
    competitive = tuple(
        sorted(
            {refits[p].summary.label for p, d, _ in eligible if bool(d.accept_larger) == bool(decision.accept_larger)}
        )
    )
    flags = dict(
        flags,
        competitive_fits=competitive,
        ambiguous_k=len({len(p) for p in panels}) > 1,
        unresolved_panels=panels if len({len(p) for p in panels}) > 1 else (),
        alternatives=panels if len({len(p) for p in panels}) == 1 else (),
        continuation_key=token,
        continuation_replayed=wanted != nominal,
    )
    if wanted != nominal:
        flags["prior"] = None  # exhaustive continuation is not a biological prior
    return position, decision, flags


def _verification_records(shadows, kind, label, founders):
    """Count work left unfinished, with each reference's own budget and comparison scale."""
    for item in shadows:
        for guard, detail in ((False, item), (True, item.get("guard_shadow"))):
            if detail is None or not detail.get("count_unverified"):
                continue
            scope = dict(
                kind="deletion_guard" if guard else kind, round=label, candidate=item["candidate"],
                founders=int(item["guard_founders"] if guard else founders),
            )
            if "fit_endpoint" in item:
                scope["fit_endpoint"] = item["fit_endpoint"]
            for member in detail.get("unverified_members", (detail,)):
                yield _unverified_shadow(
                    member, dict(scope, founder=member["founder"]) if "founder" in member else scope
                )


def _decision(
    kind,
    label,
    founders,
    decision,
    chosen,
    fits,
    pick,
    view,
    *,
    larger_fit,
    smaller_fit,
    **extra,
):
    values = [fit.summary.F for fit in fits]
    candidate_size = max(int(founders), max((int(c) for c in chosen), default=-1) + 1)
    candidate_F = [None] * candidate_size
    for candidate, value in zip(chosen, values, strict=False):
        old = candidate_F[candidate]
        candidate_F[candidate] = float(value) if old is None else max(old, float(value))
    others = sorted((v for i, v in enumerate(values) if i != pick), reverse=True)
    return CountDecisionRecord(
        kind=kind,
        round=label,
        founders=int(founders),
        skipped_by_bound=False,
        accept_larger=bool(decision.accept_larger),
        ambiguous=bool(decision.ambiguous or extra.get("ambiguous_k")),
        margin=float(decision.margin),
        band=tuple(float(x) for x in decision.band),
        refitted=tuple(dict.fromkeys(int(c) for c in chosen)),
        candidate_F=tuple(candidate_F),
        selected=int(chosen[pick]),
        selected_F=float(values[pick]),
        runner_up_margin=None if not others else float(values[pick] - others[0]),
        criterion=view.record(decision),
        larger_fit=larger_fit,
        smaller_fit=smaller_fit,
        count_unverified=tuple(_verification_records(extra.get("shadow_alternatives", ()), kind, label, founders)),
        **extra,
    )


def _terminal_candidates(candidate_fits, ancestry, ancestry_labels, best_fit):
    """Preserve actual count-margin decisions when collecting final competitors."""
    allowed_panels = {
        tie_rules.panel_key(np.asarray(panel))
        for family in ancestry
        for panel in ((family["selected_panel"],) if family.get("source_count_key") else family["panels"])
    }
    eligible_fits = []
    for candidate in candidate_fits:
        selected = (candidate.summary.label, tie_rules.panel_key(candidate.rows))
        if candidate.summary.label in ancestry_labels or selected in ancestry_labels or candidate is best_fit:
            eligible_fits.append(candidate)
        elif tie_rules.panel_key(candidate.rows) in allowed_panels:
            eligible_fits.append(
                replace(candidate, summary=replace(candidate.summary, tied_panels=(), tied_scores=(), tied_switches=()))
            )
    return eligible_fits


def _switches_many(engine, panels, budget, label):
    """Exact minimum switches for ``panels``, reusing cached ledger values and evaluating misses concurrently (F011)."""
    ws = getattr(engine, "workspace", None)
    ledger = getattr(engine, "ledger", None)
    get_sw = None if ledger is None else getattr(ledger, "get_minimum_switches", None)
    out = {}
    missing = []
    for key in panels:
        cached = None if get_sw is None else get_sw(key)
        if cached is not None:
            out[key] = int(cached)
        else:
            missing.append(key)
    if len(missing) == 1:
        key = missing[0]
        with _window_lease(ws, len(key)):
            out[key] = int(engine.minimum_switches(np.asarray(key, np.int64), budget))
    elif len(missing) > 1:
        def _run_one(key, child):
            with _window_lease(ws, len(key)):
                return int(engine.minimum_switches(np.asarray(key, np.int64), child))

        for index, val in budget.concurrent(
            [lambda child, k=k: _run_one(k, child) for k in missing],
            label=label,
        ):
            out[missing[index]] = val
    return out


@_gated
def _terminal_family(engine, candidate_fits, final, scores, budget):
    """Current same-K equal-F candidates, rescored together; discarded histories stay out.

    Every candidate is a converged fit in this workspace, including a fit's two
    terminal direction results. Only candidates in the returned panel's F class
    qualify; an old fit tied with itself at lower F does not qualify.
    """
    returned = tie_rules.panel_key(final.rows)
    total = panel_objective(scores)
    candidates = {returned: (total, final)}
    known_switches: dict[Any, int] = {}
    for fit in candidate_fits:
        if len(fit.rows) != len(final.rows):
            continue
        panel = tie_rules.panel_key(fit.rows)
        if panel not in candidates or candidates[panel][1] is None:
            candidates[panel] = (float(fit.summary.F), fit)
        ms = getattr(fit.summary, "minimum_switches", None)
        if ms is not None:
            known_switches.setdefault(panel, int(ms))
        tied = getattr(fit.summary, "tied_panels", ())
        values = getattr(fit.summary, "tied_scores", ())
        tsw = getattr(fit.summary, "tied_switches", ())
        for i, tpanel in enumerate(tied):
            tpanel = tie_rules.panel_key(np.asarray(tpanel))
            # Old fit records lack the panel/score correspondence. They are scored
            # afresh only when they could belong to the returned objective class.
            value = float(values[i]) if len(values) == len(tied) else float(fit.summary.F)
            candidates.setdefault(tpanel, (value, None))
            if len(tsw) == len(tied):
                known_switches.setdefault(tpanel, int(tsw[i]))
    scale = max(abs(item[0]) for item in candidates.values())
    quantum = tie_rules.quantum("refine_F", scale)
    keys = sorted(candidates)
    values = [candidates[key][0] for key in keys]
    classes = ties.fixed_policy("assembly.refine_terminal", quantum, reverse=engine.reverse).classes(
        values, content=keys, descending=True
    )
    current_class = int(classes.classes[keys.index(returned)])
    possible = [keys[int(i)] for i in classes.members(current_class)]
    if len(possible) < 2:
        return final, scores, ()
    exact = {returned: scores}
    others = [key for key in possible if key != returned]
    for key, found in zip(
        others,
        _scores_many(
            engine, [np.asarray(key, np.int64) for key in others], budget, "founder_refinement terminal family"
        ),
        strict=False,
    ):
        exact[key] = found
    values = [panel_objective(exact[key]) for key in possible]
    scale = max(abs(value) for value in values)
    classes = ties.fixed_policy(
        "assembly.refine_terminal", tie_rules.quantum("refine_F", scale), reverse=engine.reverse
    ).classes(values, content=possible, descending=True)
    current_class = int(classes.classes[possible.index(returned)])
    live = tuple(sorted(possible[int(i)] for i in classes.members(current_class)))
    if len(live) < 2:
        return final, scores, ()
    switches = {key: known_switches[key] for key in live if key in known_switches}
    need_sw = [key for key in live if key not in switches]
    if need_sw:
        switches.update(_switches_many(engine, need_sw, budget, "founder_refinement terminal switches"))
    # converge() already chooses this prior within a two-direction tie, so at
    # least one actual Fit supplies a minimum-count representative and its weak
    # junctions. Do not attach another panel's weak-junction diagnostics.
    eligible = [key for key in live if candidates[key][1] is not None]
    best = min(switches[key] for key in eligible)
    chosen = ties.conv_sorted([key for key in eligible if switches[key] == best], reverse=engine.reverse)[0]
    family = dict(
        panels=live,
        scores=tuple(panel_objective(exact[key]) for key in live),
        minimum_switches=tuple(switches[key] for key in live),
        reason="same_k_equal_F",
        representative_prior="fewest_switches",
        unresolved_search=False,
    )
    return candidates[chosen][1], exact[chosen], (family,)


def _uncontinued_families(ancestry, founders, live_panels=()):
    """Only selected-path families whose alternative count continuation is unrun.

    Same-K candidates have a common final objective and are handled by
    _terminal_family. Different-K source panels cannot be called terminal ties.
    """
    result = []
    seen = set()
    for family in ancestry:
        panels = tuple(sorted({tie_rules.panel_key(np.asarray(panel)) for panel in family["panels"]}))
        if len(panels) < 2:
            continue
        if not family.get("source_count_key") and all(len(panel) == founders for panel in panels):
            # A demonstrated final-F gap can discard an old choice. A remaining
            # symmetric count-choice family has not had its later count tests
            # replayed merely because its old output panels still tie on F.
            if not family.get("source_decision") or len(set(panels).intersection(live_panels)) < 2:
                continue
        if panels in seen:
            continue
        seen.add(panels)
        result.append(dict(family, panels=panels, reason="unresolved_count_continuation", unresolved_search=True))
    return tuple(result)


# ------------------------------------------------------------------ the pass
@dataclass
class _DeletionPath:
    """The panels one count pass adopted in order: its converged start, then, for each accepted deletion,
    (round label, deleted founder of the panel before, converged panel after)."""

    start: NDArray[np.int64] | None = None
    steps: list[tuple[str, int | tuple[int, ...], NDArray[np.int64]]] = field(default_factory=list)
    # Alternative start fits scheduled alongside the nominal start only.
    companions: list[Any] = field(default_factory=list)

    @property
    def end(self) -> NDArray[np.int64] | None:
        return self.steps[-1][2] if self.steps else self.start


class _RootStart:
    """Test whether another incoming panel has the same unambiguous starting fit.

    Run just this fit alongside the nominal start. When the nominal path
    cannot be used, discard the speculative records without publishing them.
    Different starts must evaluate their own deletions from the original K.
    """

    def __init__(self, worker, start, path, hold=False):
        self.worker = worker
        self.start = np.asarray(start, np.int64)
        self.path = path
        self.fit = None
        self._held = None
        if hold:
            self._hold()

    def converge(self, team):
        self.worker.ledger.start_count_pass()
        self.fit = self.worker.converge(self.start, "start", team)

    def merges(self, budget):
        if self.fit is None:
            self.converge(budget)
        return len(self.fit.summary.tied_panels) <= 1 and np.array_equal(self.fit.rows, self.path.start)

    def _hold(self):
        worker = self.worker
        records = getattr(worker, "records", None)
        counter = getattr(worker, "counter", None)
        census = getattr(worker, "census", None)
        work_counters = getattr(worker, "_work_counters", None)
        profile_lock = getattr(worker, "_profile_lock", None)
        self._held = dict(
            records=records,
            counter=counter,
            census=census,
            work_counters=work_counters,
            profile_lock=profile_lock,
            fits=worker.ledger.fits,
            inflight=worker.ledger.inflight,
            events=[],
        )
        if records is not None:
            worker.records = _HeldRecords(records)
        if counter is not None:
            worker.counter = ties.SharedCounter()
        if census is not None:
            worker.census = self._held["events"].append
        if work_counters is not None:
            worker._work_counters = {}
        if profile_lock is not None:
            worker._profile_lock = threading.Lock()
        worker.ledger.fits = _HeldFits(worker.ledger.fits)
        worker.ledger.inflight = _FitTokenDict()

    def confirm(self):
        """Hand on what the held replay produced: its records to the branch's record scope (in save order), its tie
        counts to the component's counter, its census events to the component's sink, its completed fits to the shared
        fit ledger and its work counters to the component's; the replay continues unheld."""
        held, worker = self._held, self.worker
        if held is None:
            return
        self._held = None
        if held["records"] is not None:
            worker.records.flush()
            worker.records = held["records"]
        if held["counter"] is not None:
            held["counter"].merge(worker.counter)
            worker.counter = held["counter"]
        if held["census"] is not None:
            for event in held["events"]:
                held["census"](event)
            worker.census = held["census"]
        if held["profile_lock"] is not None and held["work_counters"] is not None:
            with held["profile_lock"]:
                for name, value in worker._work_counters.items():
                    held["work_counters"][name] = held["work_counters"].get(name, 0) + value
            worker._work_counters, worker._profile_lock = held["work_counters"], held["profile_lock"]
        held_fits = worker.ledger.fits
        with worker.ledger.lock:
            for token, variants in held_fits.local.items():
                held["fits"].setdefault(token, variants)
        worker.ledger.fits, worker.ledger.inflight = held["fits"], held["inflight"]

    def discard(self, nominal_requests):
        """Drop the held replay: nothing it produced is handed on, and because held fit writes stayed private in
        ``_HeldFits``, discarding never evicts fit tokens owned by the nominal pass or concurrent different-K roots."""
        held, worker = self._held, self.worker
        if held is None:
            raise InvariantError("only a held replay can be discarded")
        self._held = None
        if held["records"] is not None:
            worker.records.clear()
            worker.records = held["records"]
        if held["counter"] is not None:
            worker.counter = held["counter"]
        if held["census"] is not None:
            worker.census = held["census"]
        if held["profile_lock"] is not None:
            worker._work_counters, worker._profile_lock = held["work_counters"], held["profile_lock"]
        worker.ledger.fits, worker.ledger.inflight = held["fits"], held["inflight"]


class _HeldFits:
    """Private fit-ledger overlay for a held ``_RootStart``: reads consult local writes then the shared ledger,
    while writes stay local until ``confirm()`` so ``discard()`` never touches shared entries of concurrent roots."""

    def __init__(self, shared):
        self.shared = shared
        self.local: dict[Any, Any] = _FitTokenDict()

    def get(self, key, default=None):
        if key in self.local:
            return self.local[key]
        return self.shared.get(key, default)

    def __contains__(self, key):
        return key in self.local or key in self.shared

    def __getitem__(self, key):
        if key in self.local:
            return self.local[key]
        return self.shared[key]

    def __setitem__(self, key, value):
        self.local[key] = value

    def pop(self, key, *args):
        return self.local.pop(key, *args)


class _HeldRecords:
    """A branch's fit records kept in memory until flushed (_RootStart): loads see the held saves first.

    Thread-safe for concurrent ``fwd``/``rev`` saves. Once a ``<stem>.done`` record is saved, superseded
    intermediate ``<stem>.sweep<n>`` (and fit-level ``<stem>.{fwd,rev}.{done,sweep<n>}``) payloads are dropped
    immediately so held replays do not retain ~60 intermediate sweep snapshots per completed fit; resume in
    ``fit.py`` checks ``<stem>.done`` first and ignores superseded records (``_pruned`` prevents ``load``
    from surfacing stale copies from ``inner`` before ``flush()``).
    """

    def __init__(self, inner):
        self.inner = inner
        self.saved: dict[str, Any] = {}
        self._pruned: set[str] = set()
        self._lock = threading.Lock()

    def load(self, name):
        with self._lock:
            if name in self.saved:
                return self.saved[name]
            if name in self._pruned:
                return None
        return self.inner.load(name)

    def save(self, name, payload):
        with self._lock:
            self._pruned.discard(name)
            self.saved.pop(name, None)
            self.saved[name] = payload
            if name.endswith(".done"):
                stem = name[:-5]
                sweep_prefix = f"{stem}.sweep"
                fwd_sweep = f"{stem}.fwd.sweep"
                rev_sweep = f"{stem}.rev.sweep"
                dir_done = (f"{stem}.fwd.done", f"{stem}.rev.done")
                drop = [
                    k
                    for k in self.saved
                    if k != name
                    and (
                        k in dir_done
                        or (k.startswith(sweep_prefix) and k[len(sweep_prefix) :].isdigit())
                        or (k.startswith(fwd_sweep) and k[len(fwd_sweep) :].isdigit())
                        or (k.startswith(rev_sweep) and k[len(rev_sweep) :].isdigit())
                    )
                ]
                for k in drop:
                    del self.saved[k]
                    self._pruned.add(k)

    def clear(self):
        with self._lock:
            self.saved.clear()
            self._pruned.clear()

    def flush(self):
        with self._lock:
            items = list(self.saved.items())
            self.saved = {}
            self._pruned.clear()
        for name, payload in items:
            self.inner.save(name, payload)


def keep_margin(F):
    """Margin of the best-F keep, the cycle keep and the restore: max(TOL, the tie quantum at F)."""
    return max(TOL, tie_rules.quantum("refine_F", F))


def _count_pass_point(
    engine,
    geometry,
    start,
    cost,
    rule,
    budget,
    seed_key,
    counter=None,
    census_prefix=None,
    path=None,
    gate=None,
    *,
    preserve_self_gate: bool = False,
):
    """Converged fixed-K fit and converged count decisions for one component (module docstring).

    engine: the component's fit.SweepEngine; geometry: count_geometry.RowGeometry of its prepared
    panels; start: int64 K x B starting rows; cost: the component's founder path code
    (count_criterion.FounderCode; each decision reads its terms at its K); rule: CountRuleParameters;
    seed_key: the component's bootstrap key;
    counter: the component's tie-class counter (tie_rules.SharedCounter) or None; census_prefix: its
    valley-census key prefix or None; path: a _DeletionPath that receives the adopted panels, or None; gate: the
    component's founder gate (count_rule.founder_gate.FounderGate) or None; preserve_self_gate: True on intermediate
    L1 components feeding L2 so re-linked refits cannot drop a panel whose every row clears the self-gate.
    Returns a CountPass."""
    engine.ledger.start_count_pass()
    ws = engine.workspace
    # Per-sample vectors enter the count rule restricted to the informative samples (its S);
    # totals F stay sums over every evidence row (the other rows add exact zeros).
    view = _CountSamples(ws.count_samples)
    incoming = len(start)
    fits, decisions, panels = [], [], []
    candidate_fits, ancestry = [], []
    ancestry_labels = set()

    def capture(fit):
        fits.append(fit.summary)
        candidate_fits.append(fit)

    pin = getattr(engine, "pin_fit", None)

    def adopt(fit):
        ancestry_labels.add((fit.summary.label, tie_rules.panel_key(fit.rows)))
        if pin is not None:
            pin(fit)  # Replays of tied roots and later histories meet the adopted path's windows again.
        tied = getattr(fit.summary, "tied_panels", ())
        if len(tied) > 1:
            ancestry.append(
                dict(panels=tuple(tied), source_fit=fit.summary.label, representative_prior="fewest_switches")
            )

    def decided(entry):
        source = engine.ledger.count_families.get(entry.continuation_key)
        if source is not None:
            ancestry.append(dict(source, shadow_alternatives=entry.shadow_alternatives))
        else:
            family = entry.unresolved_panels or entry.alternatives
            if len(family) > 1:
                ancestry.append(
                    dict(
                        panels=tuple(family),
                        source_decision=entry.round,
                        representative_prior=entry.prior,
                        source_reason=(
                            "nearest_shadow_count"
                            if any(item.get("unresolved") for item in entry.shadow_alternatives)
                            else "tied_count_candidates"
                        ),
                        shadow_alternatives=entry.shadow_alternatives,
                        status="ambiguous_k" if entry.ambiguous_k else "same_k_tie",
                    )
                )

    companions = [] if path is None else [root.converge for root in path.companions]
    if companions:
        # Replays of tied roots start with the nominal start fit (_RootStart): a batch of one fit.
        fit = _fit_many(engine, [start], ["start"], budget, companions)[0]
    else:
        fit = engine.converge(start, "start", budget)
    capture(fit)
    adopt(fit)
    X = fit.rows
    if path is not None:
        path.start = X
    scores = engine.fit_scores(fit.summary.label, X, budget)
    round_index = 0
    # Best-F converged fit computed at each K: (F, panel, fit label, per-sample scores, fit).
    best_at = {}
    # Pass-local per-start cache of converged refits keyed by (panel_digest(X), target, eff_fix_cap) -> {cand: Fit}
    # so binary-search probes visiting a previously guard-probed target from the same X reuse already-fitted starts
    # even when round-local gate candidates add or omit a candidate (no whole-batch miss).
    probe_cache: dict[tuple[bytes, int, int], dict[Any, Any]] = {}
    # Pass-local memo of deterministic round-local bound_skips / self-gate evidence (never leaks across histories).
    pass_gate_bounds: dict[tuple[bytes, float], tuple[bool, Any]] = {}
    supports_fix_cap = INTERMEDIATE_FIXING_PROBE_CAP > 0 and bool(getattr(engine, "_supports_fixing_probe_cap", False))

    def _eval_round_gate(panel, threshold):
        """Evaluate ``bound_skips`` and, when rejected on a real ``FounderGate`` with ``K > screen_cap``, build a
        pure round-local ``(g_free, pruned)`` payload without reading shared mutable ``cached_self_evidence`` state."""
        if gate is None or threshold is None:
            return True, None
        thr = float(threshold)
        g_key = (panel_digest(panel), thr)
        hit = pass_gate_bounds.get(g_key)
        if hit is not None:
            return hit
        with budget.scope(sample_threads(ws.samples, budget)):
            gate_open = bool(gate.bound_skips(panel, threshold))
            ev_payload = None
            if gate_open and _is_unpatched_founder_gate(gate):
                # Own a round-local snapshot even if a concurrent fit evicts the cache entry.
                ev_payload = (np.array(gate.panel_evidence(panel), dtype=np.float64, copy=True), {})
            elif len(panel) > screen_cap and _is_unpatched_founder_gate(gate):
                # Check lossless canonical prescreen before panel_evidence so a concurrent history populating
                # _panel_evidence can never silently upgrade U_seq to G_free, and LRU eviction cannot drop data.
                pruned = gate.prescreen_panel(panel, thr)
                if pruned:
                    ev_payload = (None, pruned)
                else:
                    ev_payload = (np.array(gate.panel_evidence(panel), dtype=np.float64, copy=True), {})
        pass_gate_bounds[g_key] = (gate_open, ev_payload)
        return gate_open, ev_payload

    def _run_probe_fits(p_key, cand_keys, origins, starts, labels, *, fix_cap: int = 0):
        """Fit only starts absent from ``probe_cache[p_key]`` and expand."""
        bucket = probe_cache.setdefault(p_key, {})
        missing = [i for i, ck in enumerate(cand_keys) if ck not in bucket]
        if missing:
            m_starts = [starts[i] for i in missing]
            m_labels = [labels[i] for i in missing]
            if fix_cap > 0:
                fitted = _fit_many(engine, m_starts, m_labels, budget, fixing_probe_cap=fix_cap)
            else:
                fitted = _fit_many(engine, m_starts, m_labels, budget)
            for i, rf in zip(missing, fitted, strict=True):
                bucket[cand_keys[i]] = rf
            fits.extend(rf.summary for rf in fitted)
        raw_refits = [bucket[ck] for ck in cand_keys]
        out_origins, out_refits, endpoint_family = _count_refit_endpoints(engine, origins, raw_refits)
        if missing:
            new_origin_set = {origins[i] for i in missing}
            candidate_fits.extend(
                rf for orig, rf in zip(out_origins, out_refits, strict=True) if orig in new_origin_set
            )
        return out_origins, out_refits, endpoint_family

    def key(*parts):
        return None if census_prefix is None else "/".join([census_prefix, *map(str, parts)])

    def remember(panel, held_fit, per_sample):
        F_fit = panel_objective(per_sample)
        held = best_at.get(len(panel))
        if held is None or F_fit > held[0] + keep_margin(held[0]):
            best_at[len(panel)] = (F_fit, panel, held_fit.summary.label, per_sample, held_fit)

    remember(X, fit, scores)
    cfg = getattr(engine, "config", None)
    screen_cap = int(getattr(cfg, "deletion_screen_cap", DEFAULT_DELETION_SCREEN_CAP))
    gallop_start = int(getattr(cfg, "deletion_gallop_start", DEFAULT_DELETION_GALLOP_START))

    def tie_outcomes(kind, label, members, pick, chosen, refits, decide):
        """The decisions the other members of the selected refit's tie class would have given
        (decide(position) -> CountDecision), with the pick's own; (tied candidates, records, agree)."""
        if len(members) < 2:
            return (), None, None, {pick: decide(pick)}
        records = []
        outcomes = {}
        for position in members:
            decision = decide(position)
            outcomes[position] = decision
            records.append(
                dict(
                    candidate=int(chosen[position]),
                    F=float(refits[position].summary.F),
                    accept_larger=bool(decision.accept_larger),
                    margin=float(decision.margin),
                )
            )
        agree = len({item["accept_larger"] for item in records}) == 1
        return tuple(int(chosen[p]) for p in members), tuple(records), bool(agree), outcomes

    def deletion_round(X, scores, larger_fit, label=None, use_bound=True):
        nonlocal round_index
        K = len(X)
        if label is None:
            label = f"r{round_index}"
            round_index += 1
        F = panel_objective(scores)
        # Founders without a private cell (q = 0) are decided first, as in the join; near-zero distinctness
        # founders (D07-14) are tracked continuously so a 1-cell barely-distinct row cannot trigger a bound skip
        # or evade deletion screening.
        without, low_distinct = _deletion_priorities(X, geometry)
        optimistic = band_bound = None
        gate_evidence = None
        # For a pure one-block subset the self gate is exact. Otherwise
        # a score certificate must also cover every possible relinked
        # K-1 panel, not just the unrefitted deletions.
        universal = (
            _is_unpatched_founder_gate(gate) and X.shape[1] > 1
            and "admits" not in vars(gate) and type(gate).admits is _FOUNDER_GATE_ADMITS
        )
        gate_allows_skip = gate is None or universal or (
            _is_unpatched_founder_gate(gate) and X.shape[1] == 1 and len(ws.leaves[0]) == K
            and len(set(int(v) for v in X[:, 0])) == K
        )
        can_skip_bound = use_bound and not without and not low_distinct and gate_allows_skip
        if use_bound and not without:
            excluded = False
            with _decision_gate(engine, nbytes=FAMILY_BYTES):
                terms = cost.at(K, include_start=False)
                if gate is None or (universal and can_skip_bound):
                    gate_open = True
                elif can_skip_bound or K > screen_cap:
                    gate_open, gate_evidence = _eval_round_gate(X, terms.threshold)
                else:
                    gate_open = False
                if can_skip_bound and gate_open and not universal and gate is not None and terms.threshold is not None:
                    thr = float(terms.threshold)
                    g_self = None if gate_evidence is None else gate_evidence[0]
                    gate_open = g_self is not None and float(np.min(g_self)) > thr + _gate_uncertainty_band(thr)
                # The summed relaxation contains no panel indices. The immutable
                # workspace fixes every option, normaliser and informative sample.
                # A different linkage with the same scores may reuse this proof,
                # but still needs its own carrier bound below.
                proof = getattr(engine, "summed_proof", None) if universal and can_skip_bound else None
                cached = None
                if proof is not None:
                    score_key = hashlib.blake2b(np.ascontiguousarray(scores, np.float64), digest_size=32).digest()
                    proof_key = (K, terms.threshold, terms.start, rule.bootstrap_level, score_key)
                    cached = proof.get(proof_key)
                if cached is not None:
                    optimistic, band_bound, tolerance = cached
                    bound_kind = "deletion_summed"
                    excluded = True
                elif can_skip_bound and gate_open:
                    # Bound total and shadow scores before the more costly carrier calculation.
                    with _window_lease(ws, K - 1):
                        with budget.scope(sample_threads(ws.samples, budget)):
                            sigma, option_offsets = option_scores(ws.leaves, ws.offsets, ws.windows.view(K - 1), K - 1)
                        normalisers = engine.normalisers(K - 1, budget)
                        starts = option_offsets[:-1]
                        # Each option's samples are summed before taking the best block total.
                        optimistic = float(
                            panel_objective(np.maximum.reduceat(sigma.sum(axis=1), starts))
                            + panel_objective(normalisers)
                        )
                        charge = terms.threshold + len(view(scores)) * terms.start
                        tolerance = COUNT_BOUND_RELATIVE * max(1.0, abs(F), abs(optimistic), abs(charge))
                        bound_kwargs: dict[str, Any] = dict(
                            tolerance=tolerance,
                            config=rule,
                            seed_key=[*seed_key, label, "deletion"],
                        )
                        if view.rows is not None:
                            bound_kwargs["sample_indices"] = view.rows
                        excluded, band_bound = count_criterion.deletion_bound_excludes(
                            view(scores), sigma, starts, view(normalisers), terms, **bound_kwargs
                        )
                        bound_kind = "deletion_summed"
                        if excluded and proof is not None:
                            proof[proof_key] = (optimistic, band_bound, tolerance)
                        if not excluded and ws.blocks >= 2:
                            # Coupled 2-block Lagrangian dual + R_b > K pigeonhole bound (A20-03): tightens
                            # IBD / R_b != K blocks where single-block option_scores suffers boundary slack.
                            c_excluded, c_band, c_opt = _coupled_deletion_bound_excludes(
                                ws,
                                X,
                                scores,
                                sigma,
                                option_offsets,
                                normalisers,
                                terms,
                                rule,
                                [*seed_key, label, "deletion"],
                                view,
                                budget,
                                shadow_scores=lambda: _unique_death_shadows(engine, geometry, X, budget),
                            )
                            if c_opt is not None and c_opt < optimistic:
                                optimistic = c_opt
                            if c_excluded:
                                excluded = True
                                band_bound = c_band
                                bound_kind = "deletion_coupled"
                if universal and can_skip_bound:
                    if excluded:
                        with budget.scope(sample_threads(ws.samples, budget)):
                            lower = gate.deletion_lower_bound(X)
                        thr = float(terms.threshold)
                        excluded = lower > thr + _gate_uncertainty_band(thr) + tolerance
                    if not excluded:
                        # Restore the original full-refit screening inputs.
                        optimistic = band_bound = None
                        if K > screen_cap:
                            _, gate_evidence = _eval_round_gate(X, terms.threshold)
            if excluded:
                return (
                    CountDecisionRecord(
                        kind="deletion",
                        round=label,
                        founders=K,
                        skipped_by_bound=True,
                        accept_larger=True,
                        ambiguous=False,
                        bound=bound_kind,
                        optimistic_score=optimistic,
                        band_bound=band_bound,
                        larger_fit=larger_fit,
                    ),
                    None,
                    None,
                    None,
                    None,
                )
        # Private-cell eligibility is unchanged; screen by unrefitted F0(X \ d) + whole refine_F tie class
        # at the cut (plus optional round-local self-gate rejection and low-distinctness candidates).
        eligible = list(without) or list(range(K))
        gate_thr = float(cost.at(K, include_start=False).threshold)
        chosen = _screen_deletion_candidates(
            engine,
            X,
            F,
            eligible,
            screen_cap,
            budget,
            gate_evidence=gate_evidence,
            threshold=gate_thr,
            extra_candidates=low_distinct,
        )
        starts, labels = [np.delete(X, d, axis=0) for d in chosen], [f"{label}.del{d}" for d in chosen]
        p_key = (panel_digest(X), K - 1, 0)
        chosen, refits, endpoint_family = _run_probe_fits(
            p_key, chosen, chosen, starts, labels, fix_cap=0
        )
        pick, members = _refit_choice(
            [refit.summary.F for refit in refits],
            [tie_rules.path_key(X[d]) for d in chosen],
            F,
            counter,
            key(label, "deletion"),
            reverse=engine.reverse,
            sink=engine.census,
        )
        member_keys = {p: tie_rules.panel_key(refits[p].rows) for p in members}
        round_cache = _RoundScoreCache(COUNT_FANOUT_BYTES) if len(set(member_keys.values())) >= 2 else None
        round_cache_kw = {} if round_cache is None else {"score_cache": round_cache}
        smaller = refits[pick]
        smaller_scores = engine.fit_scores(smaller.summary.label, smaller.rows, budget)
        observed = []
        decision, _, shadow_cells, detail = _symmetric_decision(
            engine,
            geometry,
            X,
            scores,
            smaller_scores,
            budget,
            cost,
            rule,
            [*seed_key, label, "deletion"],
            "deletion",
            view,
            decision_options=observed,
            gate=gate,
            smaller_rows=smaller.rows,
            preserve_self_gate=preserve_self_gate,
            **round_cache_kw,
        )
        shadow_details = {pick: detail}
        shadow_options = {pick: observed}
        shadow_cells_map = {pick: shadow_cells}
        seen_panels: dict[Any, tuple[Any, dict[str, Any], list[Any], int]] = {
            member_keys[pick]: (decision, detail, observed, shadow_cells)
        }
        tie_rules.census(
            "assembly.count_margin",
            key(label, "deletion", "margin"),
            [
                decision.total.margin,
                decision.total.loso_margin,
                decision.sequence.margin,
                decision.sequence.loso_margin,
            ],
            sink=engine.census,
        )

        def decide_member(position):
            if position == pick:
                return decision
            mkey = member_keys[position]
            cached = seen_panels.get(mkey)
            if cached is not None:
                engine.ledger.fit_scores.pop(refits[position].summary.label, None)
                m_dec, m_det, m_obs, m_cells = cached
                shadow_details[position] = dict(m_det)
                shadow_options[position] = list(m_obs)
                shadow_cells_map[position] = m_cells
                return m_dec
            member = refits[position]
            member_scores = engine.fit_scores(member.summary.label, member.rows, budget)
            member_observed = []
            member_decision, _, member_cells, detail = _symmetric_decision(
                engine,
                geometry,
                X,
                scores,
                member_scores,
                budget,
                cost,
                rule,
                [*seed_key, label, "deletion"],
                "deletion",
                view,
                decision_options=member_observed,
                gate=gate,
                smaller_rows=member.rows,
                preserve_self_gate=preserve_self_gate,
                **round_cache_kw,
            )
            seen_panels[mkey] = (member_decision, detail, member_observed, member_cells)
            shadow_details[position] = detail
            shadow_options[position] = member_observed
            shadow_cells_map[position] = member_cells
            return member_decision

        tied, tie_records, agree, outcomes = tie_outcomes(
            "deletion", label, members, pick, chosen, refits, decide_member
        )
        resolved, flags = _tied_resolution(members, pick, outcomes, refits, X, engine, budget)
        flags = _shadow_flags(flags, shadow_details, refits, X)
        resolved, selected_decision, flags = _count_choice(
            engine, "deletion", label, X, members, resolved, outcomes, refits, shadow_options, shadow_details, flags
        )
        if resolved != pick or selected_decision is not decision:
            pick = resolved
            smaller = refits[pick]
            decision = selected_decision
            smaller_scores = engine.fit_scores(smaller.summary.label, smaller.rows, budget)
            shadow_cells = shadow_cells_map[pick]
        entry = _decision(
            "deletion",
            label,
            K,
            decision,
            chosen,
            refits,
            pick,
            view,
            larger_fit=larger_fit,
            smaller_fit=smaller.summary.label,
            optimistic_score=optimistic,
            band_bound=band_bound,
            without_sequence=without,
            shadow_cells=shadow_cells,
            shadow_alternatives=tuple(
                dict(
                    candidate=int(chosen[p]),
                    **({"fit_endpoint": tie_rules.panel_key(refits[p].rows)} if endpoint_family else {}),
                    **shadow_details[p],
                )
                for p in sorted(shadow_details)
            ),
            fit_family_evaluations=(
                _endpoint_evaluations(
                    X,
                    chosen,
                    refits,
                    members,
                    outcomes,
                    shadow_options,
                    shadow_details,
                    pick,
                    view,
                    reverse=engine.reverse,
                )
                if endpoint_family
                else ()
            ),
            selected_refit_panel=(tie_rules.panel_key(refits[pick].rows) if endpoint_family else ()),
            tied_candidates=tied,
            tie_decisions=tie_records,
            tie_decisions_agree=agree,
            **flags,
        )
        remember(smaller.rows, smaller, smaller_scores)
        return entry, smaller, smaller_scores, (X, smaller.rows), int(chosen[pick])

    def _f0_totals(X, label_suffix):
        K = len(X)
        scored = _scores_many(
            engine,
            [np.delete(X, f, axis=0) for f in range(K)],
            budget,
            f"founder_refinement {label_suffix}",
        )
        return [panel_objective(vec) for vec in scored]

    def _probe_best_fit(X, scores, target, label_prefix, *, fixing_probe_cap: int = 0):
        """Fit screened starts of size ``target`` from ``X`` and return the best-F (fit, scores)."""
        K = len(X)
        F = panel_objective(scores)
        step_g = K - target
        x_key = panel_digest(X)
        if step_g == 1:
            without_g, low_d_g = _deletion_priorities(X, geometry)
            eligible = list(without_g) or list(range(K))
            cands = _screen_deletion_candidates(
                engine, X, F, eligible, screen_cap, budget, gate_evidence=None, threshold=None, extra_candidates=low_d_g
            )
            # D07-02: align fixing precision across step=1 and step>=2 (exact fixing_probe_cap=0).
            fix_cap_g = int(fixing_probe_cap) if (fixing_probe_cap > 0 and supports_fix_cap) else 0
            p_key = (x_key, target, fix_cap_g)
            starts = [np.delete(X, d, axis=0) for d in cands]
            labels = [f"{label_prefix}.del{d}" for d in cands]
            cands, g_refits, _ = _run_probe_fits(p_key, cands, cands, starts, labels, fix_cap=fix_cap_g)
            rkeys = [tie_rules.path_key(X[d]) for d in cands]
        else:
            f0_totals = _f0_totals(X, "batch guard screen")
            b_starts = _batch_deletion_starts(X, step_g, screen_cap, f0_totals, F, None, reverse=engine.reverse)
            # D07-02: never downgrade step>=2 probes to degraded INTERMEDIATE_FIXING_PROBE_CAP=1.
            fix_cap_g = int(fixing_probe_cap) if (fixing_probe_cap > 0 and supports_fix_cap) else 0
            p_key = (x_key, target, fix_cap_g)
            starts = [np.delete(X, dropped, axis=0) for dropped in b_starts]
            labels = [f"{label_prefix}.del{'_'.join(str(d) for d in dropped)}" for dropped in b_starts]
            slots, g_refits, _ = _run_probe_fits(
                p_key, b_starts, list(range(len(b_starts))), starts, labels, fix_cap=fix_cap_g
            )
            rkeys = [tuple(sorted(tie_rules.path_key(X[d]) for d in b_starts[s])) for s in slots]
        g_pick, _ = _refit_choice([refit.summary.F for refit in g_refits], rkeys, F, reverse=engine.reverse)
        g_best = g_refits[g_pick]
        g_scores = engine.fit_scores(g_best.summary.label, g_best.rows, budget)
        remember(g_best.rows, g_best, g_scores)
        return g_best, g_scores

    def batch_deletion_round(X, scores, larger_fit, step, label=None):
        """Multi-drop deletion probe (step >= 2) using twin-proof starts and cumulative code C_{K, step}."""
        nonlocal round_index
        K = len(X)
        if label is None:
            label = f"r{round_index}"
            round_index += 1
        F = panel_objective(scores)
        without = tuple(int(f) for f in np.flatnonzero(~_own_sequence(X)))
        f0_totals = _f0_totals(X, "batch deletion screen")
        batch_starts = _batch_deletion_starts(X, step, screen_cap, f0_totals, F, None, reverse=engine.reverse)
        starts = [np.delete(X, dropped, axis=0) for dropped in batch_starts]
        labels = [f"{label}.del{'_'.join(str(d) for d in dropped)}" for dropped in batch_starts]
        # D07-02: align canonical fixing precision with step=1 (fixing_probe_cap=0) so step>=2
        # never degrades fit quality or bypasses exact stage-2 WindowStore sharing.
        fix_cap = 0
        p_key = (panel_digest(X), K - step, fix_cap)
        chosen, refits, endpoint_family = _run_probe_fits(
            p_key, batch_starts, list(range(len(batch_starts))), starts, labels, fix_cap=fix_cap
        )
        pick, members = _refit_choice(
            [refit.summary.F for refit in refits],
            [tuple(sorted(tie_rules.path_key(X[d]) for d in batch_starts[s])) for s in chosen],
            F,
            counter,
            key(label, "deletion"),
            reverse=engine.reverse,
            sink=engine.census,
        )
        member_keys = {p: tie_rules.panel_key(refits[p].rows) for p in members}
        round_cache = _RoundScoreCache(COUNT_FANOUT_BYTES) if len(set(member_keys.values())) >= 2 else None
        round_cache_kw = {} if round_cache is None else {"score_cache": round_cache}
        seen_panels: dict[Any, tuple[Any, dict[str, Any], list[Any], int]] = {}
        shadow_details: dict[int, dict[str, Any]] = {}
        shadow_options: dict[int, list[Any]] = {}
        shadow_cells_map: dict[int, int] = {}

        def decide_member(position):
            mkey = member_keys[position]
            cached = seen_panels.get(mkey)
            if cached is not None:
                engine.ledger.fit_scores.pop(refits[position].summary.label, None)
                m_dec, m_det, m_obs, m_cells = cached
                det_copy = dict(m_det)
                det_copy["dropped_founders"] = tuple(int(d) for d in batch_starts[chosen[position]])
                det_copy["target_founders"] = int(K - step)
                shadow_details[position] = det_copy
                shadow_options[position] = list(m_obs)
                shadow_cells_map[position] = m_cells
                return m_dec
            member = refits[position]
            member_scores = engine.fit_scores(member.summary.label, member.rows, budget)
            member_observed: list[Any] = []
            member_decision, _, member_cells, detail = _symmetric_decision(
                engine,
                geometry,
                X,
                scores,
                member_scores,
                budget,
                cost,
                rule,
                [*seed_key, label, "deletion"],
                "deletion",
                view,
                decision_options=member_observed,
                gate=gate,
                smaller_rows=member.rows,
                preserve_self_gate=preserve_self_gate,
                step=step,
                **round_cache_kw,
            )
            seen_panels[mkey] = (member_decision, dict(detail), member_observed, member_cells)
            detail["dropped_founders"] = tuple(int(d) for d in batch_starts[chosen[position]])
            detail["target_founders"] = int(K - step)
            shadow_details[position] = detail
            shadow_options[position] = member_observed
            shadow_cells_map[position] = member_cells
            return member_decision

        tied, tie_records, agree, outcomes = tie_outcomes(
            "deletion", label, members, pick, chosen, refits, decide_member
        )
        decision = outcomes[pick]
        tie_rules.census(
            "assembly.count_margin",
            key(label, "deletion", "margin"),
            [
                decision.total.margin,
                decision.total.loso_margin,
                decision.sequence.margin,
                decision.sequence.loso_margin,
            ],
            sink=engine.census,
        )
        resolved, flags = _tied_resolution(members, pick, outcomes, refits, X, engine, budget)
        flags = _shadow_flags(flags, shadow_details, refits, X)
        # Compare batch margins only against other batch margins. Apply the
        # adjacent guard to *every* eligible smaller endpoint before selecting
        # a continuation. Equal fit scores need not imply equal absent rows.
        _, eligible = _eligible_count_records(
            X, members, outcomes, refits, shadow_options, shadow_details, reverse=engine.reverse
        )
        batch_shadow_details = shadow_details
        guarded_outcomes = dict(outcomes)
        target = K - step
        if not outcomes[resolved].accept_larger and target + 1 < K:
            guard_fit, guard_scores = _probe_best_fit(
                X, scores, target + 1, f"{label}.guard", fixing_probe_cap=fix_cap
            )
            batch_shadow_details = {p: dict(detail) for p, detail in shadow_details.items()}
            # All members here have the same X, target and bootstrap labels.
            # Keep a single adjacent fit and one verdict per distinct target.
            by_endpoint = {}
            viable = []
            guarded_choices = []
            vetoed = {}
            panel_x = tie_rules.panel_key(X)
            for p, batch_dec, panel in eligible:
                if batch_dec.accept_larger:
                    guarded_choices.append((p, batch_dec, panel))
                    continue
                if panel not in by_endpoint:
                    candidate = refits[p]
                    candidate_scores = engine.fit_scores(candidate.summary.label, candidate.rows, budget)
                    observed = []
                    g_dec, _, _, g_detail = _symmetric_decision(
                        engine, geometry, guard_fit.rows, guard_scores, candidate_scores, budget, cost, rule,
                        [*seed_key, label, "deletion_guard"], "deletion", view,
                        gate=gate, smaller_rows=candidate.rows, preserve_self_gate=preserve_self_gate,
                        decision_options=observed,
                    )
                    by_endpoint[panel] = g_dec, g_detail, observed
                g_dec, g_detail, observed = by_endpoint[panel]
                shadow_details[p].update(
                    guard_founders=target + 1, guard_fit=guard_fit.summary.label,
                    guard_decision=view.record(g_dec), guard_shadow=g_detail,
                    batch_decision=view.record(batch_dec),
                )
                if g_dec.accept_larger:
                    vetoed[p] = g_dec
                    guarded_outcomes[p] = g_dec
                    guarded_choices.append((p, g_dec, panel_x))
                    shadow_details[p]["overshoot_guarded"] = True
                else:
                    viable.append(p)
                    guarded_choices.append((p, batch_dec, panel))
                    # Opposed adjacent shadow verdicts support both histories.
                    if g_detail.get("unresolved"):
                        keeps = [d for d in observed if d.accept_larger]
                        if keeps:
                            keep = min(keeps, key=lambda d: (d.margin, d.sequence.loso_margin))
                            guarded_choices.append((p, keep, panel_x))
            eligible = guarded_choices
            if vetoed:
                # Superseded K -> target flags stay in the endpoint audit. The
                # adjacent comparison retains its own uncertainty separately.
                for p, detail in shadow_details.items():
                    if p in vetoed or not viable:
                        detail.update(
                            batch_shadow_unresolved=bool(detail.get("unresolved")),
                            batch_shadow_count_unverified=bool(detail.get("count_unverified")),
                            unresolved=False, count_unverified=False,
                        )
                if tie_records is not None:
                    tie_records = tuple(
                        dict(
                            item, overshoot_guarded=True, guard_founders=target + 1,
                            guard_accept_larger=True, guard_margin=float(vetoed[p].margin),
                        ) if p in vetoed else item
                        for p, item in zip(members, tie_records, strict=True)
                    )
                if viable:
                    # The smaller-K prior still applies among genuinely distinct
                    # surviving outcomes. Re-run its switch prior after vetoes.
                    resolved, flags = _tied_resolution(viable, viable[0], outcomes, refits, X, engine, budget)
                    flags.update(ambiguous_k=True, prior="smaller_k")
                else:
                    flags = dict(
                        ambiguous_k=bool(guarded_outcomes[resolved].ambiguous), unresolved_panels=(),
                        prior=None, competitive_fits=(refits[resolved].summary.label,), alternatives=(),
                    )
        pick, decision, flags = _count_choice(
            engine, "deletion", label, X, members, resolved, guarded_outcomes, refits, shadow_options,
            shadow_details, flags, eligible=eligible,
        )
        smaller = refits[pick]
        smaller_scores = engine.fit_scores(smaller.summary.label, smaller.rows, budget)
        shadow_cells = shadow_cells_map[pick]
        entry = _decision(
            "deletion",
            label,
            K,
            decision,
            chosen,
            refits,
            pick,
            view,
            larger_fit=larger_fit,
            smaller_fit=smaller.summary.label,
            without_sequence=without,
            shadow_cells=shadow_cells,
            shadow_alternatives=tuple(
                dict(
                    candidate=int(chosen[p]),
                    **({"fit_endpoint": tie_rules.panel_key(refits[p].rows)} if endpoint_family else {}),
                    **shadow_details[p],
                )
                for p in sorted(shadow_details)
            ),
            fit_family_evaluations=(
                _endpoint_evaluations(
                    X,
                    chosen,
                    refits,
                    members,
                    outcomes,
                    shadow_options,
                    batch_shadow_details,
                    pick,
                    view,
                    reverse=engine.reverse,
                    drop_sets=batch_starts,
                )
                if endpoint_family
                else ()
            ),
            selected_refit_panel=(tie_rules.panel_key(refits[pick].rows) if endpoint_family else ()),
            tied_candidates=tied,
            tie_decisions=tie_records,
            tie_decisions_agree=agree,
            **flags,
        )
        remember(smaller.rows, smaller, smaller_scores)
        dropped = tuple(int(d) for d in batch_starts[chosen[pick]])
        return entry, smaller, smaller_scores, (X, smaller.rows), dropped

    final = fit
    consecutive_drops = 0
    final_capped = False
    direct_step1_probed = False
    gallop_exhausted = False

    def _run_probe(target: int):
        nonlocal final, X, scores, final_capped, direct_step1_probed
        step = len(X) - target
        if step == 1:
            entry, smaller, smaller_scores, pair, dropped = deletion_round(X, scores, final.summary.label)
        else:
            entry, smaller, smaller_scores, pair, dropped = batch_deletion_round(X, scores, final.summary.label, step)
        decisions.append(entry)
        decided(entry)
        panels.append(pair)
        if not entry.accept_larger:
            final, X, scores = smaller, smaller.rows, smaller_scores
            adopt(final)
            final_capped = False
            direct_step1_probed = False
            if path is not None:
                path.steps.append((entry.round, dropped, X))
        elif step == 1:
            direct_step1_probed = True
        return entry

    # Fast path: ordinary step=1 deletion rounds (with R-1 + R-1g screening).
    # Keeps K_drop < deletion_gallop_start unchanged vs R-1 (99.7% of components at gallop_start = 2).
    while len(X) > 2 and consecutive_drops < gallop_start:
        entry = _run_probe(len(X) - 1)
        if entry.accept_larger:
            break
        consecutive_drops += 1

    # R-3b: after >= deletion_gallop_start consecutive drops, switch to refitted galloping + binary search on K.
    # Re-enter at most DELETION_GALLOP_MAX_REENTRIES times if post-gallop step-1 confirmation accepts
    # deletion_gallop_start consecutive drops (keeping total deletion rounds strictly O(log K)).
    if len(X) > 2 and consecutive_drops >= gallop_start:
        reentries = 0
        while len(X) > 2:
            step = 2
            lo: int | None = None
            while len(X) > 2:
                probe_step = min(step, len(X) - 2)
                target = len(X) - probe_step
                entry = _run_probe(target)
                if entry.accept_larger:
                    lo = target
                    break
                step = min(2 * probe_step, max(1, len(X) - 2))
            if lo is not None:
                while len(X) - lo > 1:
                    mid = (lo + len(X)) // 2
                    entry = _run_probe(mid)
                    if entry.accept_larger:
                        lo = mid
            if final_capped:
                # Refit once with exact fixing_probe_cap=0 when the returned panel came from a capped step >= 2 fit.
                exact_label = f"exact.k{len(X)}"
                exact_fit = engine.converge(X, exact_label, budget)
                capture(exact_fit)
                adopt(exact_fit)
                exact_scores = engine.fit_scores(exact_fit.summary.label, exact_fit.rows, budget)
                remember(exact_fit.rows, exact_fit, exact_scores)
                if not np.array_equal(exact_fit.rows, X):
                    direct_step1_probed = False
                final, X, scores = exact_fit, exact_fit.rows, exact_scores
                final_capped = False
                if path is not None:
                    path.steps.append((exact_label, (), X))
            tail_drops = 0
            while len(X) > 2 and not direct_step1_probed and tail_drops < gallop_start:
                entry = _run_probe(len(X) - 1)
                if entry.accept_larger:
                    break
                tail_drops += 1
            if len(X) <= 2 or direct_step1_probed:
                break
            if reentries >= DELETION_GALLOP_MAX_REENTRIES:
                # D07-17: perform one clean final full-range binary search over [2, len(X)] instead of
                # freezing prematurely at a stranded too-high K.
                entry = _run_probe(2)
                if entry.accept_larger and len(X) > 2:
                    lo_final = 2
                    while len(X) - lo_final > 1:
                        mid = (lo_final + len(X)) // 2
                        entry = _run_probe(mid)
                        if entry.accept_larger:
                            lo_final = mid
                if len(X) > 2 and not direct_step1_probed:
                    entry = _run_probe(len(X) - 1)
                if len(X) > 2 and not direct_step1_probed:
                    gallop_exhausted = True
                    tie_rules.census(
                        "assembly.refine_death_screen",
                        key("gallop_reentry_cap") or "gallop_reentry_cap",
                        [float(reentries), float(len(X))],
                        sink=engine.census,
                    )
                break
            reentries += 1
    # A count-margin gap is data resolution. Only the selected search ancestry and
    # its actual symmetric count outcomes may re-enter the final comparison; an
    # unrelated discarded fit's own direction tie is not a live alternative of this component.
    eligible_fits = _terminal_candidates(candidate_fits, ancestry, ancestry_labels, best_at[len(X)][4])
    prior_fit, prior_scores, live = _terminal_family(engine, eligible_fits, final, scores, budget)
    if not np.array_equal(prior_fit.rows, X):
        final, X, scores = prior_fit, prior_fit.rows, prior_scores
        adopt(final)
    count_unverified = [item for entry in decisions for item in entry.count_unverified]
    if gallop_exhausted:
        count_unverified.append(
            dict(
                status="count_unverified", count_unverified=True, unresolved_search=True,
                cause="gallop_reentry_cap", reason="count_unverified", panels=(), representative_prior=None,
                scope=dict(founders=len(X), target=len(X) - 1, reentries=int(reentries)),
            )
        )
    live_panels = {tie_rules.panel_key(X)}
    live_panels.update(panel for family in live for panel in family["panels"])
    unresolved = _uncontinued_families(ancestry, len(X), live_panels)
    return CountPass(
        rows=X,
        scores=scores,
        F=panel_objective(scores),
        founders_before=int(incoming),
        fits=tuple(fits),
        decisions=tuple(decisions),
        final_fit=final.summary.label,
        weak_junctions=final.weak_junctions,
        ambiguous=any(d.ambiguous for d in decisions),
        live_alternatives=live,
        unresolved_alternatives=unresolved,
        continuation_families=tuple(ancestry),
        count_unverified=tuple(count_unverified),
        input_F0=float(fits[0].F0),
    )


def _concurrently(budget, functions, concurrent, engine):
    """Results of independent count histories (functions of a team) in input order.

    With concurrent and two or more, they run as children of the budget (each on its live share); the
    engine is marked speculative, since the fit ordinals of interleaved histories are not the sequential
    driver order (refine_component reruns a component sequentially if its window-work account stops)."""
    if not concurrent or len(functions) < 2:
        return [function(budget) for function in functions]
    engine.speculative = True
    failures = []

    def guarded(function, team):
        # Fail fast: the first failure stops every history of the attempt at its next window solve.
        try:
            return function(team)
        except BaseException as error:
            failures.append(error)
            engine.windows.work.abort()
            raise

    results = [None] * len(functions)
    try:
        for index, value in budget.concurrent(
            [partial(guarded, function) for function in functions], label="founder_refinement count histories"
        ):
            results[index] = value
    except WindowWorkLimit:
        # Only a recoverable stop may be a consequence of another history's
        # abort. An unexpected failure must always reach the supervisor.
        if failures:
            raise failures[0] from None
        raise
    return results


def _sequential_reuse(first, branches):
    """Fits that the branches took from the shared ledger, counted as the sequential driver would: a request
    reuses a fit when the nominal pass (first) or an earlier branch in driver order, or an earlier request of
    the same branch, requested the same (label, start panel). Independent of the order histories ran in."""
    if isinstance(first, _FitTokenList) and all(isinstance(b.ledger.requests, _FitTokenList) for b in branches):
        seen = set(first._compact_iter())
        reused = 0
        for branch in branches:
            for token in branch.ledger.requests._compact_iter():
                if token in seen:
                    reused += 1
                else:
                    seen.add(token)
        return reused
    seen = set(first)
    reused = 0
    for branch in branches:
        for token in branch.ledger.requests:
            if token in seen:
                reused += 1
            else:
                seen.add(token)
    return reused


def count_pass(
    engine: SweepEngine,
    geometry: count_geometry.RowGeometry,
    start: NDArray[np.int64],
    cost: count_criterion.FounderCode,
    rule: CountRuleParameters,
    budget: RefinementExecution,
    seed_key: Sequence[int | str],
    counter: tie_rules.SharedCounter | None = None,
    alternative_starts: Sequence[Sequence[Sequence[int]]] = (),
    *,
    concurrent: bool = True,
    gate=None,
    preserve_self_gate: bool = False,
) -> CountPass:
    """Joint input/fit-direction/count-choice continuations within the configured leaf budget.

    Every branch replays the original input, reconstructing bootstrap labels,
    round counters, best-by-K records and cycle history before selecting
    its evaluated alternative. No intermediate panel is a fresh count-pass root.

    Independent histories run concurrently (concurrent=True): the complete passes of incoming roots of
    another count start with the nominal pass. Same-count starts converge alongside the nominal start.
    Distinct histories then run together, and every history one breadth-first generation of continuation events starts
    runs together (the expansion reads only histories of earlier generations, so its order and leaf budget are the
    sequential driver's). Each history is a pure function of its root, forced choices and the immutable
    component; results are collected and selected in the sequential driver order, a fit requested by two
    histories at once is computed once (FitLedger.inflight), and the reported reuse is the sequential
    driver's (_sequential_reuse), so every output is independent of the schedule and the CPU count.
    """

    def run(worker, incoming, incoming_seed, path=None, team=budget):
        return _count_pass_point(
            worker,
            geometry,
            incoming,
            cost,
            rule,
            team,
            incoming_seed,
            counter=counter,
            census_prefix=worker.census_prefix,
            path=path,
            gate=gate,
            preserve_self_gate=preserve_self_gate,
        )

    def branch_worker(fit_choices, count_choices, input_key):
        # Include count overrides in the existing branch checkpoint identity,
        # while preserving the original biological input and seed passed to run.
        identity = input_key if not count_choices else (input_key, tuple(sorted(count_choices.items())))
        worker = engine.branch(fit_choices, input_key=identity)
        worker.ledger.forced_count_choices.clear()
        worker.ledger.forced_count_choices.update(count_choices)
        return worker

    def event_of(family, worker):
        token = family.get("source_count_key")
        if token is not None:
            return "count", token
        label = family.get("source_fit")
        if label is not None:
            token = getattr(worker.ledger, "invocation_tokens", {}).get(label, (label, worker.ledger.invocations[label]))
            return "fit", token
        return None

    def handled(family, state):
        event = event_of(family, state["engine"])
        if event is None:
            return False
        kind, token = event
        return token in state["count_choices" if kind == "count" else "choices"]

    def remaining_families(state):
        return tuple(family for family in state["result"].unresolved_alternatives if not handled(family, state))

    # Branch states and reports are heterogeneous records; the same local names
    # later hold their serialized terminal summaries.
    live: Sequence[dict[str, Any]]
    keys: list[Any] | tuple[Any, ...]
    family: dict[str, Any]
    event: tuple[str, Any, dict[str, Any]] | dict[str, Any] | None
    engine.ledger.forced_count_choices.clear()
    nominal_path = _DeletionPath()
    nominal_input = tie_rules.panel_key(start)
    input_set = {nominal_input, *(tie_rules.panel_key(np.asarray(panel)) for panel in alternative_starts)}
    n_inputs = len(input_set)
    limit = int(engine.config.alternative_branches)
    panel_cap = incoming_panel_cap(len(nominal_input))
    rev_in = bool(getattr(engine, "reverse", False))
    incoming_overflow = n_inputs > limit
    if incoming_overflow:
        # D07-03: prioritize and run up to (limit - 1) top-priority alternative roots (smaller K first,
        # then mirror-symmetric canonical key) instead of collapsing roots = [] at n_inputs == limit + 1.
        other_inputs = [panel for panel in input_set if panel != nominal_input]
        other_inputs.sort(key=lambda p: (len(p), _symmetric_panel_key(p, reverse=rev_in)))
        max_alt = max(0, limit - 1)
        roots = other_inputs[:max_alt]
        if n_inputs > panel_cap:
            keep_others = list(roots)
            kept_set = set(keep_others)
            extra_need = max(0, panel_cap - 1 - len(keep_others))
            if extra_need > 0:
                rem = heapq.nsmallest(
                    extra_need,
                    (panel for panel in other_inputs if panel not in kept_set),
                    key=lambda p: _symmetric_panel_key(p, reverse=rev_in),
                )
                keep_others.extend(rem)
            input_keys = tuple(sorted((nominal_input, *keep_others[: max(0, panel_cap - 1)])))
        else:
            input_keys = tuple(sorted(input_set))
    else:
        input_keys = tuple(sorted(input_set))
        roots = [panel for panel in input_keys if panel != nominal_input]

    def root_history(panel, replayable, team):
        """Reuse a matching start only. Distinct panels run from their own incoming rows."""
        incoming = np.asarray(panel, np.int64)
        record = dict(panel=panel, branches=[], replayed=False, evaluated=False, merged=False, result=None)
        if replayable and len(panel) == len(nominal_input):
            probe = advanced.get(panel)
            if probe is None:
                probe = _RootStart(branch_worker({}, {}, ("replay", panel)), incoming, nominal_path)
            record["branches"].append(probe.worker)
            if probe.merges(team):
                record.update(merged=True, replayed=True)
                return record
        branch = branch_worker({}, {}, panel)
        record["branches"].append(branch)
        # Each root retains its diagnostic key and ordinary 2 * incoming K bound.
        record.update(result=run(branch, incoming, seed_key, team=team), engine=branch, evaluated=True)
        return record

    # Only the fixed-K start is shared speculatively. Its ledger entry
    # is available to the history when the nominal path is confirmed.
    advanced = {}
    if concurrent:
        for panel in roots:
            if len(panel) == len(nominal_input):
                advanced[panel] = _RootStart(
                    branch_worker({}, {}, ("replay", panel)), np.asarray(panel, np.int64), nominal_path, hold=True
                )
        nominal_path.companions = [advanced[panel] for panel in roots if panel in advanced]

    def nominal_history(team):
        initial = run(engine, start, seed_key, nominal_path, team=team)
        # The returned panel must be the end of the adopted deletions.
        replayable = np.array_equal(initial.rows, nominal_path.end)
        nominal_path.companions = []
        for stepped in advanced.values():
            if replayable:
                stepped.confirm()
            else:
                stepped.discard(engine.ledger.requests)
        same = [panel for panel in roots if len(panel) == len(nominal_input)]
        records = _concurrently(
            team,
            [partial(root_history, panel, replayable) for panel in same],
            concurrent,
            engine,
        )
        return initial, dict(zip(same, records, strict=True))

    # Roots of another count never read the nominal pass: their complete passes start with it.
    others = [panel for panel in roots if len(panel) != len(nominal_input)]
    started = _concurrently(
        budget,
        [nominal_history, *(partial(root_history, panel, False) for panel in others)],
        concurrent,
        engine,
    )
    initial, root_records = started[0]
    root_records.update(zip(others, started[1:], strict=True))
    if incoming_overflow and not roots:
        family = dict(
            panels=input_keys,
            reason="unresolved_branch_budget",
            source_decision="incoming_panel",
            representative_prior="smaller_k+fewest_switches",
            unresolved_search=True,
        )
        if n_inputs > len(input_keys):
            family.update(
                domain_size=int(n_inputs),
                evaluated=1,
                source_replay_complete=False,
                enumeration_scope="capped_incoming_panels",
            )
        reports = []
        for source in initial.continuation_families:
            if not source.get("source_count_key"):
                continue
            options = tuple(sorted(set(source["panels"])))

            def digest(panel):
                return hashlib.sha256(repr(panel).encode()).hexdigest()

            selected = engine.ledger.chosen_count_panels[source["source_count_key"]]
            terminal = digest(tie_rules.panel_key(initial.rows))
            reports.append(
                dict(
                    source_count_key=source["source_count_key"],
                    kind=source.get("source_count_kind"),
                    round=source.get("source_decision"),
                    source_choice_count=len(options),
                    source_choice_Ks=tuple(len(p) for p in options),
                    source_panels=tuple(digest(p) for p in options),
                    nominal_source_panel=digest(selected),
                    evaluated_terminal_histories=1,
                    evaluated_source_choices=1,
                    source_choices_complete=False,
                    unfinished_history=True,
                    status="unperformed_budget",
                    final_status="unverified",
                    resolved=False,
                    retained_terminal_panels=(terminal,),
                    retained_terminal_count=1,
                    within_K_F_margins=(),
                    representative_prior=None,
                    histories=(
                        dict(
                            branch=engine.branch_key,
                            source_panel=digest(selected),
                            terminal_panel=terminal,
                            terminal_K=len(initial.rows),
                            terminal_F=float(initial.F),
                            unverified_history=True,
                        ),
                    ),
                )
            )
        sources = tuple(source for source in initial.continuation_families if event_of(source, engine) is not None)
        unperformed = {panel for source in sources for panel in source["panels"]}
        returned = tie_rules.panel_key(initial.rows)
        live = []
        for terminal in initial.live_alternatives:
            keep = [i for i, panel in enumerate(terminal["panels"]) if panel == returned or panel not in unperformed]
            if len(keep) > 1:
                live.append(
                    dict(
                        terminal,
                        **{
                            key: tuple(terminal[key][i] for i in keep)
                            for key in ("panels", "scores", "minimum_switches")
                            if key in terminal
                        },
                    )
                )
        # Incoming-root exhaustion also prevents all fit/count source histories
        # in the nominal root from being continued. Keep every evaluated source.
        source_history = tuple(
            dict(source, reason="unresolved_branch_budget", unresolved_search=True) for source in sources
        )
        return replace(
            initial,
            live_alternatives=tuple(live),
            unresolved_alternatives=(*initial.unresolved_alternatives, family, *source_history),
            branch_status="unresolved_budget",
            count_continuations=tuple(reports),
        )
    if n_inputs == 1 and not any(
        event_of(family, engine) is not None for family in initial.continuation_families
    ):
        return replace(
            initial,
            branch_status=resolve_branch_status(
                live_alternatives=initial.live_alternatives,
                unresolved_alternatives=initial.unresolved_alternatives,
                branched=False,
            ),
        )
    pending: list[dict[str, Any]] = [
        dict(
            choices={},
            count_choices={},
            result=initial,
            engine=engine,
            start=start,
            seed_key=seed_key,
            input_key=nominal_input,
        )
    ]
    evaluations, count_evaluations, replays = 1, 0, 0
    # Every branch engine in the sequential driver order (roots in sorted order, then continuations as created).
    driver_order = []
    for panel in roots:
        root = root_records[panel]
        driver_order.extend(root["branches"])
        replays += int(root["replayed"])
        evaluations += int(root["evaluated"])
        if root["merged"]:
            continue
        pending.append(
            dict(
                choices={},
                count_choices={},
                result=root["result"],
                engine=root["engine"],
                start=np.asarray(panel, np.int64),
                seed_key=seed_key,
                input_key=panel,
            )
        )
    pending.sort(key=lambda state: state["input_key"])
    count_events: list[dict[str, Any]]
    leaves, budget_families, count_events = [], [], []
    overflow = bool(incoming_overflow)
    # Breadth-first generations: a generation's states were all created (and their histories run) before
    # it is expanded, in the sequential driver's FIFO order; the histories it creates run together after it.
    while pending:
        generation, pending = pending, []
        deferred = []
        for position, state in enumerate(generation):
            point, worker = state["result"], state["engine"]
            event = None
            for family in point.continuation_families:
                found = event_of(family, worker)
                if found is not None and not handled(family, state):
                    event = (*found, family)
                    break
            if event is None:
                leaves.append(state)
                continue
            kind, token, family = event
            options = tuple(sorted(set(family["panels"])))
            nominal = (
                worker.ledger.chosen_count_panels[token] if kind == "count" else worker.ledger.chosen_panels[token]
            )
            record = None
            if kind == "count":
                record = dict(
                    token=token,
                    family=family,
                    input_key=state["input_key"],
                    fit_prefix=dict(state["choices"]),
                    count_prefix=dict(state["count_choices"]),
                    nominal=nominal,
                    options=options,
                    overflow=False,
                )
                count_events.append(record)
            # D07-03: expand up to remaining leaf budget slots (prioritizing smaller K and symmetric canonical
            # key) instead of aborting the entire tied family to 0 continuations on limit + 1.
            waiting = len(generation) - position - 1 + len(pending)
            slots = limit - (len(leaves) + waiting)
            if slots < len(options):
                overflow = True
                budget_families.append(family)
                if record is not None:
                    record["overflow"] = True
                if slots <= 1:
                    leaves.append(dict(state, unfinished_budget=True))
                    continue
                other_opts = sorted(
                    (p for p in options if p != nominal),
                    key=lambda p: (len(p), _symmetric_panel_key(p, reverse=engine.reverse)),
                )
                run_options = (nominal, *other_opts[: slots - 1])
            else:
                run_options = options
            for panel in run_options:
                choices, count_choices = dict(state["choices"]), dict(state["count_choices"])
                (count_choices if kind == "count" else choices)[token] = panel
                if panel == nominal:
                    pending.append(dict(state, choices=choices, count_choices=count_choices))
                else:
                    branch = branch_worker(choices, count_choices, state["input_key"])
                    driver_order.append(branch)
                    evaluations += 1
                    if kind == "count":
                        count_evaluations += 1
                    created = dict(state, choices=choices, count_choices=count_choices, result=None, engine=branch)
                    deferred.append(created)
                    pending.append(created)
        results = _concurrently(
            budget,
            [
                partial(lambda team, item: run(item["engine"], item["start"], item["seed_key"], team=team), item=item)
                for item in deferred
            ],
            concurrent,
            engine,
        )
        for item, result in zip(deferred, results, strict=True):
            item["result"] = result
    # Fits a branch took from the shared ledger, as the sequential driver counts them (a refused replay's too).
    reused = _sequential_reuse(engine.ledger.requests, driver_order)

    # Compare only outputs of the same K by F. Different supported count outcomes
    # remain a family; smaller K is the declared representative prior.
    counts = sorted({len(state["result"].rows) for state in leaves})
    by_count = {}
    for founders in counts:
        group = [state for state in leaves if len(state["result"].rows) == founders]
        values = [state["result"].F for state in group]
        keys = [tie_rules.panel_key(state["result"].rows) for state in group]
        classes = ties.fixed_policy(
            "assembly.refine_terminal",
            tie_rules.quantum("refine_F", max(abs(v) for v in values)),
            reverse=engine.reverse,
        ).classes(values, content=keys, descending=True)
        by_count[founders] = [group[int(i)] for i in classes.members(int(classes.classes[classes.winner]))]
    survivors = by_count[counts[0]]
    switch_cache: dict[Any, int] = {}

    def _terminal_switches(panel_key, panel_rows=None) -> int:
        cached = switch_cache.get(panel_key)
        if cached is not None:
            return cached
        arr = np.asarray(panel_key, np.int64) if panel_rows is None else panel_rows
        val = int(engine.minimum_switches(arr, budget))
        switch_cache[panel_key] = val
        return val

    with _window_lease(getattr(engine, "workspace", None), counts[0]):
        if len(survivors) > 1:
            distinct_surv = list(dict.fromkeys(tie_rules.panel_key(state["result"].rows) for state in survivors))
            switch_cache.update(_switches_many(engine, distinct_surv, budget, "founder_refinement survivor switches"))
            switches = [
                _terminal_switches(tie_rules.panel_key(state["result"].rows), state["result"].rows)
                for state in survivors
            ]
            minimum = min(switches)
            survivors.sort(
                key=lambda state: ties.conv_key(tie_rules.panel_key(state["result"].rows), reverse=engine.reverse)
            )
            chosen = next(
                state
                for state in survivors
                if _terminal_switches(tie_rules.panel_key(state["result"].rows), state["result"].rows) == minimum
            )
        else:
            chosen = survivors[0]
        result = chosen["result"]

        def terminal_panels_of(state):
            point = state["result"]
            returned = tie_rules.panel_key(point.rows)
            unperformed = {
                panel
                for family in point.continuation_families
                if event_of(family, state["engine"]) is not None and not handled(family, state)
                for panel in family["panels"]
            }
            panels = {returned: point.F}
            for family in point.live_alternatives:
                for panel, score in zip(family["panels"], family["scores"], strict=False):
                    # A fresh terminal F score does not evaluate a source panel's
                    # missing count continuation. Another actual terminal leaf can
                    # still establish this panel independently.
                    if panel == returned or panel not in unperformed:
                        panels[panel] = score
            return panels

        final_panels = {}
        for state in by_count[counts[0]]:
            final_panels.update(terminal_panels_of(state))
        live = ()
        if len(final_panels) > 1:
            keys = tuple(sorted(final_panels))
            live = (
                dict(
                    panels=keys,
                    scores=tuple(final_panels[key] for key in keys),
                    minimum_switches=tuple(_terminal_switches(key) for key in keys),
                    reason="same_k_equal_F",
                    representative_prior="fewest_switches",
                    unresolved_search=False,
                ),
            )
    uncontinued = [family for state in leaves for family in remaining_families(state)]
    if incoming_overflow:
        inc_family: dict[str, Any] = dict(
            panels=input_keys,
            reason="unresolved_branch_budget",
            source_decision="incoming_panel",
            representative_prior="smaller_k+fewest_switches",
            unresolved_search=True,
        )
        if n_inputs > len(input_keys):
            inc_family.update(
                domain_size=int(n_inputs),
                evaluated=int(1 + len(roots)),
                source_replay_complete=False,
                enumeration_scope="capped_incoming_panels",
            )
        uncontinued.append(inc_family)
    uncontinued.extend(
        dict(family, reason="unresolved_branch_budget", unresolved_search=True) for family in budget_families
    )
    if len(counts) > 1:
        panels = tuple(
            sorted({tie_rules.panel_key(state["result"].rows) for group in by_count.values() for state in group})
        )
        uncontinued.append(
            dict(
                panels=panels,
                reason="ambiguous_k",
                representative_prior="smaller_k+fewest_switches",
                unresolved_search=False,
            )
        )
    # Repeat discovery through reconverged paths does not multiply uncertainty records.
    unique: dict[tuple, dict[str, Any]] = {}
    for family in uncontinued:
        key = (family["reason"], tuple(sorted(family["panels"])))
        unique.setdefault(key, family)
    count_unverified = tuple(
        dict(item, branch=state["engine"].branch_key) for state in leaves for item in state["result"].count_unverified
    )
    count_reports = []

    def terminal_digest(panel):
        return hashlib.sha256(repr(panel).encode()).hexdigest()

    for event in count_events:
        histories = []
        for state in leaves:
            if state["input_key"] != event["input_key"]:
                continue
            if any(state["choices"].get(k) != v for k, v in event["fit_prefix"].items()):
                continue
            if any(state["count_choices"].get(k) != v for k, v in event["count_prefix"].items()):
                continue
            selected = state["engine"].ledger.chosen_count_panels.get(event["token"])
            if selected not in event["options"]:
                continue
            point = state["result"]
            histories.append(
                dict(
                    branch=state["engine"].branch_key,
                    source_panel=terminal_digest(selected),
                    terminal_panel=terminal_digest(tie_rules.panel_key(point.rows)),
                    terminal_K=len(point.rows),
                    terminal_F=float(point.F),
                    terminal_candidates=tuple(
                        dict(panel=terminal_digest(p), K=len(p), F=float(f))
                        for p, f in terminal_panels_of(state).items()
                    ),
                    unverified_history=bool(
                        state.get("unfinished_budget") or remaining_families(state)
                        or any(item.get("cause") == "gallop_reentry_cap" for item in point.count_unverified)
                    ),
                )
            )
        seen = {h["source_panel"] for h in histories}
        source_complete = not event["overflow"] and len(seen) == len(event["options"])
        unfinished = any(h["unverified_history"] for h in histories)
        candidates = [candidate for h in histories for candidate in h["terminal_candidates"]]
        terminal_counts = sorted({c["K"] for c in candidates})
        terminal_panels = {c["panel"] for c in candidates}
        event_status = (
            "unperformed_budget"
            if event["overflow"]
            else "unperformed_history"
            if not source_complete
            else "continued_with_unverified_history"
            if unfinished
            else "terminal_count_alternatives"
            if len(terminal_counts) > 1
            else "resolved_terminal_panel"
            if len(terminal_panels) == 1
            else "terminal_panels_compared_by_F"
        )
        # Compare complete terminal outputs by the same within-K F classes as
        # the scientific selector. A representative prior never removes an
        # equal-F biological family from this report.
        retained: list[str] | tuple[str, ...] = []
        f_margins = []
        for founders in terminal_counts:
            group = [c for c in candidates if c["K"] == founders]
            values = [c["F"] for c in group]
            keys = [c["panel"] for c in group]
            classes = ties.fixed_policy(
                "assembly.refine_terminal",
                tie_rules.quantum("refine_F", max(abs(v) for v in values)),
                reverse=engine.reverse,
            ).classes(values, content=keys, descending=True)
            winning = {int(i) for i in classes.members(int(classes.classes[classes.winner]))}
            cast(list[str], retained).extend(keys[i] for i in winning)
            other = [value for i, value in enumerate(values) if i not in winning]
            f_margins.append(dict(K=founders, margin=None if not other else max(values) - max(other)))
        retained = tuple(sorted(set(retained)))
        final_status = (
            "unverified"
            if not source_complete or unfinished
            else "ambiguous_k"
            if len(terminal_counts) > 1
            else "same_k_tie"
            if len(retained) > 1
            else "resolved"
        )
        if final_status == "unverified":
            # Starting every choice does not complete a family whose descendants
            # hit the joint budget or ordinary count-cycle/backstop.
            family = dict(event["family"], reason="unresolved_count_continuation", unresolved_search=True)
            key = (family["reason"], tuple(sorted(family["panels"])))
            unique.setdefault(key, family)
        count_reports.append(
            dict(
                source_count_key=event["token"],
                kind=event["family"].get("source_count_kind"),
                round=event["family"].get("source_decision"),
                source_choice_count=len(event["options"]),
                source_choice_Ks=tuple(len(p) for p in event["options"]),
                source_panels=tuple(terminal_digest(p) for p in event["options"]),
                nominal_source_panel=terminal_digest(event["nominal"]),
                evaluated_terminal_histories=len(histories),
                evaluated_source_choices=len(seen),
                source_choices_complete=source_complete,
                unfinished_history=unfinished,
                status=event_status,
                histories=tuple(histories),
                retained_terminal_panels=retained,
                retained_terminal_count=len(retained),
                final_status=final_status,
                resolved=final_status == "resolved",
                within_K_F_margins=tuple(f_margins),
                representative_prior=(
                    "smaller_k+fewest_switches"
                    if len(terminal_counts) > 1
                    else "fewest_switches"
                    if len(retained) > 1
                    else None
                ),
            )
        )
    unresolved = tuple(unique.values())
    status = resolve_branch_status(
        live_alternatives=live,
        unresolved_alternatives=unresolved,
        overflow=overflow,
        ambiguous_k=(len(counts) > 1),
        branched=True,
    )
    return replace(
        result,
        live_alternatives=live,
        unresolved_alternatives=unresolved,
        count_unverified=count_unverified,
        ambiguous=result.ambiguous or len(counts) > 1,
        branch_evaluations=evaluations,
        branch_reused_fits=reused,
        branch_status=status,
        selected_branch=chosen["engine"].branch_key,
        input_F0=initial.input_F0,
        count_continuations=tuple(count_reports),
        count_branch_evaluations=count_evaluations,
        branch_replays=replays,
    )


__all__ = ["keep_margin", "count_pass"]
