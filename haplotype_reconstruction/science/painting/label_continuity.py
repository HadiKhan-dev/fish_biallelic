"""Label-continuous founder rows: relabel row suffixes before component painting.

Assembly builds each founder row of a component as a path through the local
rows of consecutive atomic (prepared) blocks. Next to stretches where rows are
locally interchangeable (identical copies inside a founder's run of
homozygosity, haplotypes shared between founders), linking and refinement can
let two rows exchange founder identity at a link point, the boundary between
two atomic blocks. The alleles at every site stay right as a set, but painting
reads label continuity as haplotype continuity: every sample that carries
either haplotype across the point pays a track switch there, or keeps its
labels by exchanging its two tracks, which flips a parent's phase frame and
puts a false crossover into every child.

Model. Exchanging the labels of rows a and b at every site from link point j
onwards (a suffix transposition) leaves the set of row alleles at every site
unchanged. The painting state space (trajectory classes plus BACKGROUND) is
renamed, not changed, so each emission of the painting HMM is unchanged except
in the one bin that straddles j, whose sites left of j keep their labels. Only
which ordered state sequences count as continuous changes. The search uses the
component's copying model, estimated before it (painting.run.component_model)
and fixed throughout. A transposition t at j is screened with the Viterbi
objective of the model's label-level copying process (painting.transitions: the
estimated rate, tempered emissions, no panel-error state), for every sample s,

    V_s(t) = max_x [ G_s(x) + L_s(x) + Q_s(t(x)) ],   Q_s = P_s + B_s,

where G_s is the max-product forward message into the bin holding j (every bin
to its left, with the current labels), L_s and P_s are that bin's emissions on
its sites left and right of j, and B_s is the backward message from that bin
(every bin to its right). Backward messages of the relabelled panel are the
current ones renamed by t, and the copying transition is invariant when both
of its arguments are renamed (t permutes founder classes, whose destination
mass is equal; BACKGROUND is never renamed), so V_s(t) is the exact best-path score of the
relabelled panel under that process: paths re-optimise on both sides, and a
switch that sat anywhere inside a stretch of identical rows vanishes when the
relabelling makes the haplotype continuous. Gains are measured in units u of
one track change (the median log-probability cost of a change against staying,
PaintingTransitions.switch_unit), so a gain approximates a fall in painted
switches; the screen only ranks and admits candidates, and every decision is made on the painted switches of the full
model.

Acceptance uses no pedigree, generation label or truth. Candidates are ranked
by their summed score gain and considered only when that gain is at least
``label_continuity_minimum_switch_gain`` units u. A candidate is
then decided on painted switches exactly as painting reports them: every
sample is re-decoded under the candidate labels, rebuilding all affected conditional read histories
when painting accounts for shared reads. In both cases
its minimum-unordered switch count is compared with the current one. The
candidate is accepted when the total falls by at least the minimum gain and the
samples whose count rises (losers) are at most
``label_continuity_maximum_loser_ratio`` times the samples whose count falls
(winners). Under a label exchange the only losers are carriers with a real
change of haplotype inside the link interval. Under a real founder-to-child
crossover inherited by one lineage, every other carrier of the two haplotypes
loses a whole switch, so the ratio rule keeps such a crossover in the rows even
when the recombinant lineage is the majority (one unsequenced F1 can parent
half of an F2 cohort). Score changes are not used to classify samples. The
first acceptable candidate is applied, every message is recomputed, and the
search repeats until no candidate is acceptable or
``label_continuity_max_moves`` (default 256) moves have been accepted; each
accepted move lowers the painted switch total, so the search terminates. At
the move cap, one screen pass checks whether any candidate still reaches the
label-level screen threshold and, if so, records
``painting.relabel_move_budget`` without setting ``check_budget_reached`` (a
screen-level check, distinct from full-model acceptance). When another acceptable candidate
of the same tie class would relabel differently (a competing repair the gains
cannot order), neither is applied and the search goes on with the next class. Only singleton, anchored
trajectory classes move; pooled duplicate rows and BACKGROUND keep their
labels, and a candidate that would change which of the two classes is called
anywhere (their panel-error states) is not accepted. The
relabelled component is kept only when repainting it with the painting
functions also lowers the total and leaves those states unchanged.

Cost. A transposition of rows a and b fixes states involving neither. At each link, compare the best
unaffected identity term (from one sorted list per sample) with the 4S - 4 affected states: O(links N S^3) per
iteration, with the maxima of a full S^2 scan. Every candidate check re-decodes all eligible samples under the
full chain, O(N S'^2 B) for scalar emissions plus O(N L S^3) for projected read histories. An unaffected optimal score alone cannot certify its traceback switch count when
paths tie. Equivalent placements of a transposition are checked once and retain per-sample count changes. The
workspace can reach tens of GB at K = 30, N = 290-320, so contiguous sample batches bound memory. Quantities
are per sample except summed gains, accumulated in sample order; batching preserves their arithmetic. Uncached
batches rebuild their part emissions in each pass.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable

import numpy as np
from numba import prange

from ...contracts.painting import LabelContinuity, RelabelMove
from ...contracts.panels import SITE_FOUNDER_FIELDS as _SITE_FOUNDER_FIELDS
from ...contracts.panels import ComponentPanel, relabel_rows
from ...core import ties
from ...core.errors import InputError
from ...core.kernels import kernel, overload_table
from ...core.positions import insertion_indices
from . import emissions as evidence_windows
from . import fidelity, hmm
from .parameters import PaintingParameters
from .states import build_bins, build_states
from .transitions import (
    copying_transitions,
    destination_law,
    edge_morgans,
    reset_probabilities,
    track_transition,
)
from ..shared.observation import coded_source

_TRIAL_MAPS_BUDGET_BYTES = 256 << 20

# Supported layouts for typed stage routes.
_OVERLOADS = overload_table(
    {
        "_centre": "f64[1]",
        "_link_messages": "f64[3], f64[2]*2, i64, i64[1], i64, f64[1]",
        "_link_messages_fused": "f64[3], i64[1]*2, i64[2], i64, f64[2]*2, i64, i64[1], i64, f64[1]",
        "_relabelled_emissions": "f64[3], i64[1]*3, i64[2], i64",
        "_stacked_relabelled_emissions": "f64[3], i64[1]*3, i64[3], i64",
        "_score_link_pairs": "f64[2], i64, f64[1]*2, f64[2], i64[2], f64[1]*4, i64[2], i64",
        "_add_link_transposition_gains": "f64[2], f64[3], i64[1], i64[2], i64[1]*4, f64[3]*2, b[1], i64[2], i64",
    }
)


@kernel(overloads=_OVERLOADS["_centre"], cache=True, nogil=True)
def _centre(values):
    largest = -np.inf
    for value in values:
        if value > largest:
            largest = value
    # A22-B10: guard against all -inf values to prevent -inf - (-inf) = NaN poisoning.
    if math.isfinite(largest):
        for index in range(len(values)):
            values[index] -= largest


@kernel(overloads=_OVERLOADS["_link_messages"], cache=True, parallel=True, nogil=True)
def _link_messages(emissions, log_stay, log_move, n_states, slot_of_bin, n_slots, log_destination):
    """Max-product forward messages into, and backward messages from, chosen bins.

    forward[s, k] = max over paths through bins < b of their score plus the
    transition into each state of b (for the first bin the chain's stationary prior, log pi_i + log pi_j for the
    ordered pair (i, j), ``log_destination`` float64[S] the destination law's logs); backward[s, k] =
    max over continuations after b of their transitions and emissions. Both
    exclude bin b's own emission and are centred per bin; the centring
    constants cancel in every gain because one link combines one forward and
    one backward message for the identity and every relabelling alike.
    ``log_stay``, ``log_move`` float64[B - 1, S]: per edge the logs of a track staying on each label and of moving
    into it (painting.transitions; hmm.reset_max_values).
    """
    n_samples, n_diplotypes, n_bins = emissions.shape
    forward = np.zeros((n_samples, n_slots, n_diplotypes))
    backward = np.zeros((n_samples, n_slots, n_diplotypes))
    for sample in prange(n_samples):
        alpha = np.empty(n_diplotypes)
        message = np.empty(n_diplotypes)
        stage = np.empty(n_diplotypes)
        for state in range(n_diplotypes):
            stage[state] = log_destination[state // n_states] + log_destination[state % n_states]
        _centre(stage)
        if slot_of_bin[0] >= 0:
            for state in range(n_diplotypes):
                forward[sample, slot_of_bin[0], state] = stage[state]
        for state in range(n_diplotypes):
            alpha[state] = stage[state] + emissions[sample, state, 0]
        _centre(alpha)
        for bin_index in range(1, n_bins):
            hmm.reset_max_values(alpha, log_stay[bin_index - 1], log_move[bin_index - 1], n_states, False, stage, message)
            _centre(message)
            slot = slot_of_bin[bin_index]
            if slot >= 0:
                for state in range(n_diplotypes):
                    forward[sample, slot, state] = message[state]
            for state in range(n_diplotypes):
                alpha[state] = message[state] + emissions[sample, state, bin_index]
            _centre(alpha)
        beta = np.zeros(n_diplotypes)
        for bin_index in range(n_bins - 1, -1, -1):
            slot = slot_of_bin[bin_index]
            if slot >= 0:
                for state in range(n_diplotypes):
                    backward[sample, slot, state] = beta[state]
            if bin_index > 0:
                for state in range(n_diplotypes):
                    message[state] = emissions[sample, state, bin_index] + beta[state]
                # the backward step: the transposed transition (a move term goes with the label moved into)
                hmm.reset_max_values(message, log_stay[bin_index - 1], log_move[bin_index - 1], n_states, True, stage,
                                     beta)
                _centre(beta)
    return forward, backward


@kernel(overloads=_OVERLOADS["_link_messages_fused"], cache=True, parallel=True, nogil=True)
def _link_messages_fused(
    part_emissions, part_bin, part_segment, state_maps, n_bins,
    log_stay, log_move, n_states, slot_of_bin, n_slots, log_destination,
):
    """A22-P4: fused relabelling + max-product link messages with thread-local bin-major [B, S^2] scratch.

    Eliminates the full-batch [count, S^2, B] _relabelled_emissions temporary (231-980 MiB) and gives
    forward/backward sweeps unit-stride access over states within each bin.
    """
    n_samples, n_diplotypes, n_parts = part_emissions.shape
    forward = np.zeros((n_samples, n_slots, n_diplotypes))
    backward = np.zeros((n_samples, n_slots, n_diplotypes))
    for sample in prange(n_samples):
        em_s = np.zeros((n_bins, n_diplotypes))
        for part in range(n_parts):
            bin_index = part_bin[part]
            segment = part_segment[part]
            for state in range(n_diplotypes):
                em_s[bin_index, state] += part_emissions[sample, state_maps[segment, state], part]
        alpha = np.empty(n_diplotypes)
        message = np.empty(n_diplotypes)
        stage = np.empty(n_diplotypes)
        for state in range(n_diplotypes):
            stage[state] = log_destination[state // n_states] + log_destination[state % n_states]
        _centre(stage)
        if slot_of_bin[0] >= 0:
            for state in range(n_diplotypes):
                forward[sample, slot_of_bin[0], state] = stage[state]
        for state in range(n_diplotypes):
            alpha[state] = stage[state] + em_s[0, state]
        _centre(alpha)
        for bin_index in range(1, n_bins):
            hmm.reset_max_values(alpha, log_stay[bin_index - 1], log_move[bin_index - 1], n_states, False, stage, message)
            _centre(message)
            slot = slot_of_bin[bin_index]
            if slot >= 0:
                for state in range(n_diplotypes):
                    forward[sample, slot, state] = message[state]
            for state in range(n_diplotypes):
                alpha[state] = message[state] + em_s[bin_index, state]
            _centre(alpha)
        beta = np.zeros(n_diplotypes)
        for bin_index in range(n_bins - 1, -1, -1):
            slot = slot_of_bin[bin_index]
            if slot >= 0:
                for state in range(n_diplotypes):
                    backward[sample, slot, state] = beta[state]
            if bin_index > 0:
                for state in range(n_diplotypes):
                    message[state] = em_s[bin_index, state] + beta[state]
                hmm.reset_max_values(message, log_stay[bin_index - 1], log_move[bin_index - 1], n_states, True, stage,
                                     beta)
                _centre(beta)
    return forward, backward


@kernel(overloads=_OVERLOADS["_relabelled_emissions"], cache=True, parallel=True, nogil=True)
def _relabelled_emissions(part_emissions, samples, part_bin, part_segment, state_maps, n_bins):
    """Bin emissions of the current labelling, for ``samples``, from emissions on bin parts.

    state_maps[segment, x] is the original state whose content the current
    state x carries in that segment; a bin straddling a link sums its parts.
    Each row is computed from its own sample alone, in the same order.
    """
    _, n_diplotypes, n_parts = part_emissions.shape
    result = np.zeros((len(samples), n_diplotypes, n_bins))
    for row in prange(len(samples)):
        sample = samples[row]
        for state in range(n_diplotypes):
            for part in range(n_parts):
                result[row, state, part_bin[part]] += part_emissions[sample, state_maps[part_segment[part], state], part]
    return result


@kernel(overloads=_OVERLOADS["_stacked_relabelled_emissions"], cache=True, parallel=True, nogil=True)
def _stacked_relabelled_emissions(part_emissions, samples, part_bin, part_segment, state_maps, n_bins):
    """_relabelled_emissions under each of several labellings at once: row g * len(samples) + r holds
    sample samples[r] under state_maps[g], each computed from its own sample alone, in the same order."""
    _, n_diplotypes, n_parts = part_emissions.shape
    n_rows = len(samples)
    result = np.zeros((len(state_maps) * n_rows, n_diplotypes, n_bins))
    for task in prange(len(state_maps) * n_rows):
        labelling, row = task // n_rows, task % n_rows
        sample = samples[row]
        for state in range(n_diplotypes):
            for part in range(n_parts):
                result[task, state, part_bin[part]] += part_emissions[
                    sample, state_maps[labelling, part_segment[part], state], part
                ]
    return result


@kernel(overloads=_OVERLOADS["_score_link_pairs"], cache=True, nogil=True)
def _score_link_pairs(
    total, link, left, right, top_v, top_c, l_row_max, r_row_max, l_col_max, r_col_max, pairs, n_states,
):
    """Accumulate one eligible sample's exact transposition gains at ``link`` into ``total[link, :]``."""
    n_pairs = pairs.shape[0]
    identity = -np.inf
    best_r = -1
    best_c = -1
    for c in range(n_states):
        l_col_max[c] = -np.inf
        r_col_max[c] = -np.inf
    sym = True
    for r in range(n_states):
        base = r * n_states
        v0 = -np.inf
        v1 = -np.inf
        v2 = -np.inf
        c0 = -1
        c1 = -1
        c2 = -1
        lm = -np.inf
        rm = -np.inf
        for c in range(n_states):
            lv = left[base + c]
            rv = right[base + c]
            if lv > lm:
                lm = lv
            if rv > rm:
                rm = rv
            if lv > l_col_max[c]:
                l_col_max[c] = lv
            if rv > r_col_max[c]:
                r_col_max[c] = rv
            if sym and c > r:
                alt_idx = c * n_states + r
                if left[alt_idx] != lv or right[alt_idx] != rv:
                    sym = False
            val = lv + rv
            if val > v0:
                v2 = v1
                c2 = c1
                v1 = v0
                c1 = c0
                v0 = val
                c0 = c
            elif val > v1:
                v2 = v1
                c2 = c1
                v1 = val
                c1 = c
            elif val > v2:
                v2 = val
                c2 = c
        top_v[r, 0] = v0
        top_v[r, 1] = v1
        top_v[r, 2] = v2
        top_c[r, 0] = c0
        top_c[r, 1] = c1
        top_c[r, 2] = c2
        l_row_max[r] = lm
        r_row_max[r] = rm
        if v0 > identity:
            identity = v0
            best_r = r
            best_c = c0
    for pair in range(n_pairs):
        a = pairs[pair, 0]
        b = pairs[pair, 1]
        ub_ab = l_row_max[a] + r_row_max[b]
        ub_ba = l_row_max[b] + r_row_max[a]
        if not sym:
            ub_cab = l_col_max[a] + r_col_max[b]
            ub_cba = l_col_max[b] + r_col_max[a]
        else:
            ub_cab = -np.inf
            ub_cba = -np.inf
        if best_r != a and best_r != b and best_c != a and best_c != b:
            swapped = identity
            if ub_ab <= swapped and ub_ba <= swapped and ub_cab <= swapped and ub_cba <= swapped:
                continue
        else:
            swapped = -np.inf
            for r in range(n_states):
                if r == a or r == b:
                    continue
                if top_v[r, 0] <= swapped:
                    continue
                cc = top_c[r, 0]
                if cc != a and cc != b:
                    swapped = top_v[r, 0]
                else:
                    cc = top_c[r, 1]
                    if cc != a and cc != b:
                        if top_v[r, 1] > swapped:
                            swapped = top_v[r, 1]
                    else:
                        cc = top_c[r, 2]
                        if cc >= 0 and top_v[r, 2] > swapped:
                            swapped = top_v[r, 2]
        a_base = a * n_states
        b_base = b * n_states
        if ub_ab > swapped:
            val = left[a_base + a] + right[b_base + b]
            if val > swapped:
                swapped = val
            val = left[a_base + b] + right[b_base + a]
            if val > swapped:
                swapped = val
            for col in range(n_states):
                if col == a or col == b:
                    continue
                val = left[a_base + col] + right[b_base + col]
                if val > swapped:
                    swapped = val
        if ub_ba > swapped:
            val = left[b_base + a] + right[a_base + b]
            if val > swapped:
                swapped = val
            val = left[b_base + b] + right[a_base + a]
            if val > swapped:
                swapped = val
            for col in range(n_states):
                if col == a or col == b:
                    continue
                val = left[b_base + col] + right[a_base + col]
                if val > swapped:
                    swapped = val
        if not sym:
            if ub_cab > swapped:
                for r in range(n_states):
                    if r == a or r == b:
                        continue
                    val = left[r * n_states + a] + right[r * n_states + b]
                    if val > swapped:
                        swapped = val
            if ub_cba > swapped:
                for r in range(n_states):
                    if r == a or r == b:
                        continue
                    val = left[r * n_states + b] + right[r * n_states + a]
                    if val > swapped:
                        swapped = val
        total[link, pair] += swapped - identity


@kernel(overloads=_OVERLOADS["_add_link_transposition_gains"], cache=True, parallel=True, nogil=True)
def _add_link_transposition_gains(
    total,
    part_emissions,
    part_segment,
    state_maps,
    link_slot,
    link_segment,
    link_first_part,
    link_stop_part,
    forward,
    backward,
    eligible,
    pairs,
    n_states,
):
    """Fused link-score assembly and transposition-gain accumulation in bounded thread-local buffers.

    A22-P1: replaces O(S^2 log S) argsort per (link, sample) with per-row top-3, O(1) unaffected-max
    when the global optimum avoids {a, b}, row/col upper-bound pruning, and symmetric strip halving when
    left & right are track-symmetric. Consecutive links sharing one bin/part range with monotone segment
    order share a running prefix sum and a two-level O(sqrt(k_p) S^2) suffix sum (no subtraction, safe on
    -inf), avoiding O(N S^2 sum m_b^2) work in multi-link bins. Exact on both symmetric and asymmetric inputs.
    """
    n_samples, n_diplotypes, _ = part_emissions.shape
    n_links = len(link_slot)
    n_pairs = pairs.shape[0]
    if n_links == 0 or n_pairs == 0 or n_samples == 0:
        return

    run_starts = np.empty(n_links + 1, dtype=np.int64)
    n_runs = np.int64(0)
    i = np.int64(0)
    while i < n_links:
        run_starts[n_runs] = i
        n_runs += 1
        slot = link_slot[i]
        pf = link_first_part[i]
        ps = link_stop_part[i]
        j = i + 1
        while (
            j < n_links
            and link_slot[j] == slot
            and link_first_part[j] == pf
            and link_stop_part[j] == ps
            and link_segment[j] >= link_segment[j - 1]
        ):
            j += 1
        if j - i > 1 and ps - pf > 1:
            parts_sorted = True
            for p in range(pf + 1, ps):
                if part_segment[p] < part_segment[p - 1]:
                    parts_sorted = False
                    break
            if not parts_sorted:
                for k in range(i + 1, j):
                    run_starts[n_runs] = k
                    n_runs += 1
        i = j
    run_starts[n_runs] = n_links

    for run in prange(n_runs):
        r_lo = run_starts[run]
        r_hi = run_starts[run + 1]
        slot = link_slot[r_lo]
        p_first = link_first_part[r_lo]
        p_stop = link_stop_part[r_lo]
        left = np.empty(n_diplotypes)
        right = np.empty(n_diplotypes)
        top_v = np.empty((n_states, 3))
        top_c = np.empty((n_states, 3), dtype=np.int64)
        l_row_max = np.empty(n_states)
        r_row_max = np.empty(n_states)
        l_col_max = np.empty(n_states)
        r_col_max = np.empty(n_states)
        k_p = p_stop - p_first
        if r_hi - r_lo == 1 or k_p == 0:
            for sample in range(n_samples):
                if not eligible[sample]:
                    continue
                for lk in range(r_lo, r_hi):
                    l_seg = link_segment[lk]
                    for state in range(n_diplotypes):
                        left[state] = forward[sample, slot, state]
                        right[state] = backward[sample, slot, state]
                    for part in range(p_first, p_stop):
                        segment = part_segment[part]
                        if segment < l_seg:
                            for state in range(n_diplotypes):
                                left[state] += part_emissions[sample, state_maps[segment, state], part]
                        else:
                            for state in range(n_diplotypes):
                                right[state] += part_emissions[sample, state_maps[segment, state], part]
                    _score_link_pairs(
                        total, np.int64(lk), left, right, top_v, top_c,
                        l_row_max, r_row_max, l_col_max, r_col_max, pairs, n_states,
                    )
        else:
            blk = np.int64(64)
            root = np.int64(math.sqrt(float(k_p))) + 1
            if root > blk:
                blk = root
            n_blk = (k_p + blk - 1) // blk
            block_suf = np.empty((n_blk + 1, n_diplotypes))
            suf_local = np.empty((blk + 1, n_diplotypes))
            for sample in range(n_samples):
                if not eligible[sample]:
                    continue
                for c in range(n_blk):
                    b_lo = p_first + c * blk
                    b_hi = b_lo + blk
                    if b_hi > p_stop:
                        b_hi = p_stop
                    for state in range(n_diplotypes):
                        block_suf[c, state] = 0.0
                    for part in range(b_lo, b_hi):
                        seg = part_segment[part]
                        for state in range(n_diplotypes):
                            block_suf[c, state] += part_emissions[sample, state_maps[seg, state], part]
                for state in range(n_diplotypes):
                    block_suf[n_blk, state] = backward[sample, slot, state]
                    left[state] = forward[sample, slot, state]
                for c in range(n_blk - 1, -1, -1):
                    for state in range(n_diplotypes):
                        block_suf[c, state] += block_suf[c + 1, state]
                lk = r_lo
                p_cur = p_first
                p_cut = p_first
                for c in range(n_blk):
                    if lk >= r_hi:
                        break
                    b_lo = p_first + c * blk
                    b_hi = b_lo + blk
                    if b_hi > p_stop:
                        b_hi = p_stop
                    b_len = b_hi - b_lo
                    is_last = c == n_blk - 1
                    while p_cut < p_stop and part_segment[p_cut] < link_segment[lk]:
                        p_cut += 1
                    if not is_last and p_cut >= b_hi:
                        while p_cur < b_hi:
                            seg = part_segment[p_cur]
                            for state in range(n_diplotypes):
                                left[state] += part_emissions[sample, state_maps[seg, state], p_cur]
                            p_cur += 1
                        continue
                    for state in range(n_diplotypes):
                        suf_local[b_len, state] = block_suf[c + 1, state]
                    for t in range(b_len - 1, -1, -1):
                        part = b_lo + t
                        seg = part_segment[part]
                        for state in range(n_diplotypes):
                            suf_local[t, state] = (
                                suf_local[t + 1, state] + part_emissions[sample, state_maps[seg, state], part]
                            )
                    while lk < r_hi:
                        while p_cut < p_stop and part_segment[p_cut] < link_segment[lk]:
                            p_cut += 1
                        if not is_last and p_cut >= b_hi:
                            break
                        while p_cur < p_cut:
                            seg = part_segment[p_cur]
                            for state in range(n_diplotypes):
                                left[state] += part_emissions[sample, state_maps[seg, state], p_cur]
                            p_cur += 1
                        _score_link_pairs(
                            total, np.int64(lk), left, suf_local[p_cut - b_lo], top_v, top_c,
                            l_row_max, r_row_max, l_col_max, r_col_max, pairs, n_states,
                        )
                        lk += 1
                    if lk < r_hi:
                        while p_cur < b_hi:
                            seg = part_segment[p_cur]
                            for state in range(n_diplotypes):
                                left[state] += part_emissions[sample, state_maps[seg, state], p_cur]
                            p_cur += 1


def _is_read_builder(builder) -> bool:
    """Whether ``builder`` wraps a read-state emission builder (ReadEmissionBuilder) that skips read matrices when
    called with ``parts=``."""
    from functools import partial

    while True:
        if isinstance(builder, partial):
            builder = builder.func
        elif hasattr(builder, "__wrapped__"):
            builder = builder.__wrapped__
        else:
            return hasattr(builder, "sample_bytes")


def _state_maps(perms: np.ndarray, n_states: int) -> np.ndarray:
    return np.ascontiguousarray((perms[:, :, None] * n_states + perms[:, None, :]).reshape(len(perms), -1))


def _outcome(
    reason,
    *,
    link_points=0,
    movable_rows=0,
    unit=None,
    before=None,
    after=None,
    checks=0,
    moves=(),
    row_maps=None,
    accepted=False,
    tie_events=None,
    check_budget_reached=False,
) -> LabelContinuity:
    return LabelContinuity(
        accepted=accepted,
        reason=reason,
        link_points=link_points,
        movable_rows=movable_rows,
        switch_unit_nats=unit,
        switches_before=before,
        switches_after=after,
        candidate_checks=checks,
        moves=tuple(moves),
        row_maps=row_maps,
        tie_events=ties.TieCounts(()) if tie_events is None else tie_events,
        check_budget_reached=bool(check_budget_reached),
    )


def refit_blend_weight(outcome: LabelContinuity, minimum_gain: float) -> float:
    """Blend one smooth contribution per verified move, bounded between zero and one.

    An additional move exactly at the acceptance threshold adds zero weight
    even when other repairs have already been accepted. A move with twice
    the required gain suffices for a full refit.
    """
    if not outcome.accepted or not outcome.moves or minimum_gain <= 0.0:
        return 0.0
    remaining = 1.0
    for move in outcome.moves:
        t = min(1.0, max(0.0, float(move.score_gain_switches) / minimum_gain - 1.0))
        remaining *= 1.0 - t * t * (3.0 - 2.0 * t)
    return 1.0 - remaining


def blend_chain_model(
    pre: fidelity.ChainModel | None,
    post: fidelity.ChainModel | None,
    outcome: LabelContinuity,
    panel: ComponentPanel,
    config: PaintingParameters,
    genetic_map,
    *,
    reference_only: bool | None = None,
) -> fidelity.ChainModel | None:
    """Smoothly blend pre- and post-relabelling copying models across the ``outcome.accepted`` seam (D08-04)."""
    if pre is None or post is None:
        return post if outcome.accepted else pre
    weight = refit_blend_weight(outcome, float(config.label_continuity_minimum_switch_gain))
    if weight <= 0.0:
        return pre
    if weight >= 1.0:
        return post
    omw = 1.0 - weight
    rate = (
        math.exp(omw * math.log(pre.rate) + weight * math.log(post.rate))
        if pre.rate > 0.0 and post.rate > 0.0
        else omw * pre.rate + weight * post.rate
    )
    share = (
        math.exp(omw * math.log(pre.share) + weight * math.log(post.share))
        if pre.share > 0.0 and post.share > 0.0
        else omw * pre.share + weight * post.share
    )
    error_rate = (
        math.exp(omw * math.log(pre.error_rate) + weight * math.log(post.error_rate))
        if pre.error_rate > 0.0 and post.error_rate > 0.0
        else omw * pre.error_rate + weight * post.error_rate
    )
    n_labels = len(post.destination)
    mass = omw * float(pre.destination[-1]) + weight * float(post.destination[-1])
    destination = destination_law(n_labels, mass)
    states = build_states(panel.positions, panel.inference, panel.kept, panel.cohort_alt)
    bins = build_bins(states.positions, genetic_map, config, reference_only=reference_only)
    morgans = edge_morgans(bins.centers, genetic_map)
    edge_bp = np.diff(bins.centers)
    return fidelity.ChainModel(
        rate=float(rate),
        share=float(share),
        error_rate=float(error_rate),
        site_correlation=float(post.site_correlation),
        transition=track_transition(reset_probabilities(morgans, rate), destination),
        fidelity=fidelity.fidelity_table(edge_bp, share, error_rate),
        destination=destination,
        trajectory=post.trajectory,
    )


def direction_flank_bins(
    link_bin: int,
    bin_morgans: np.ndarray,
    bin_centers: np.ndarray,
    direction_morgans: float,
    direction_max_bp: float,
) -> tuple[int, int]:
    """(low, high) bin indices bracketing ``link_bin`` for winner direction checks.

    Spans at least 2 bins on each side and expands until covering ``>= direction_morgans``,
    capped by ``direction_max_bp`` so Delta M = 0 coldspots stay local.
    """
    n_bins = len(bin_morgans)
    low = max(0, link_bin - 2)
    high = min(n_bins - 1, link_bin + 2)
    m_link = float(bin_morgans[link_bin])
    c_link = float(bin_centers[link_bin])
    while (
        low > 0
        and (m_link - float(bin_morgans[low])) < direction_morgans - 1e-12
        and (c_link - float(bin_centers[low])) < direction_max_bp - 1e-6
    ):
        low -= 1
    while (
        high + 1 < n_bins
        and (float(bin_morgans[high]) - m_link) < direction_morgans - 1e-12
        and (float(bin_centers[high]) - c_link) < direction_max_bp - 1e-6
    ):
        high += 1
    return low, high


def relabel_component(
    panel: ComponentPanel,
    likelihoods: evidence_windows.ArraySource,
    observed: evidence_windows.ArraySource,
    evidence_sites: np.ndarray,
    config: PaintingParameters,
    genetic_map,
    *,
    model,
    robustness_epsilon: float,
    site_correlation: float,
    batch_samples: int = 1,
    reverse: bool,
    census_sink: Callable[[ties.TieCensus], None] | None = None,
    emission_builder: evidence_windows.EmissionBuilder | None = None,
    emission_cache_bytes: int = 0,
    read_batch_size: Callable[[], int] | None = None,
) -> tuple[ComponentPanel, LabelContinuity]:
    """Return (painted panel, outcome): the relabelled panel when that lowers painted switches.

    ``reverse``: the caller's required TieSettings reversal; determines ranking inside tie classes.

    ``likelihoods``/``observed`` are the chromosome evidence (all samples) and
    ``evidence_sites`` int64[L] the evidence index of each panel position; ``model`` the component's copying model
    (painting.run.component_model; required for a nonempty linked search).
    """
    states = build_states(panel.positions, panel.inference, panel.kept, panel.cohort_alt)
    classes = states.classes
    anchored = states.anchored
    movable = [index for index, members in enumerate(classes) if len(members) == 1 and anchored[index]]
    offsets = np.asarray(panel.atomic_offsets, dtype=np.int64)
    site_indices = states.site_indices
    n_selected = len(site_indices)
    links = []
    seen = set()
    selected_offsets = insertion_indices(site_indices, offsets)
    for span in range(1, len(offsets)):
        first = int(selected_offsets[span])
        if 0 < first < n_selected and first not in seen:
            seen.add(first)
            links.append((first, span))
    bins = build_bins(states.positions, genetic_map, config)
    n_bins = bins.n_bins
    counts = dict(link_points=len(links), movable_rows=len(movable))
    if len(movable) < 2 or not links or n_bins < 2:
        return panel, _outcome("no_link_or_movable_row", **counts)
    from functools import partial

    if emission_builder is None:
        raise InputError("painting emissions need the cohort law: pass emission_builder=functools.partial(tempered_emissions, cohort=...)")
    emission_builder = partial(emission_builder, robustness_epsilon=robustness_epsilon, site_correlation=site_correlation)
    return _relabel_linked(
        panel,
        likelihoods,
        observed,
        evidence_sites,
        config,
        genetic_map,
        states,
        movable,
        offsets,
        links,
        bins,
        counts,
        batch_samples,
        model,
        convention_reverse=reverse,
        census_sink=census_sink,
        emission_builder=emission_builder,
        emission_cache_bytes=emission_cache_bytes,
        read_batch_size=read_batch_size,
    )


# Bookkeeping of one search beyond its per-sample arrays.


class _SampleBatches:
    """Contiguous sample batches. A batch's part emissions and eligibility are kept for the whole search when they fit
    the caller's budget, else rebuilt when used: from the resident copy of the component's evidence where it covers
    the batch (in memory, in parallel), else from the stored evidence."""

    def __init__(
        self,
        likelihoods,
        observed,
        sites,
        states,
        part_start,
        part_stop,
        config,
        size,
        bin_starts,
        bin_stops,
        window_index,
        part_bin,
        emission_builder,
        keep_bytes=0,
        resident=None,
    ):
        self.emission_builder = emission_builder
        self.likelihoods, self.observed, self.sites = likelihoods, observed, sites
        # resident: (stop, likelihoods, observed, sites, columns), the evidence of samples [0, stop) at the selected
        # sites: ``sites`` index the copy, ``columns`` are the copy's contig columns (emissions.contig_columns).
        self.resident = resident
        self.states, self.part_start, self.part_stop, self.config = states, part_start, part_stop, config
        self.bin_starts, self.bin_stops, self.window_index, self.part_bin = bin_starts, bin_stops, window_index, part_bin
        self.alt_probability = states.alt_probability()
        n_samples = likelihoods.shape[0]
        self.spans = [(start, min(start + size, n_samples)) for start in range(0, n_samples, size)]
        self._kept = {}
        # batches are kept while their part emissions (8 S^2 bytes per part and sample) fit
        # ``keep_bytes``, those outside the resident copy first (their rebuilds read the stored evidence), each group
        # in sample order. One batch holding every sample is always kept.
        per_sample = 8 * states.n_states**2 * len(part_start)
        covered = 0 if resident is None else resident[0]
        order = [span for span in self.spans if span[1] > covered] + [span for span in self.spans if span[1] <= covered]
        keep, used = set(), 0
        for start, stop in order:
            if used + (stop - start) * per_sample > keep_bytes and len(self.spans) > 1:
                break
            used += (stop - start) * per_sample
            keep.add(start)
        self._keep_starts = frozenset(keep)
        self.all_kept = len(keep) == len(self.spans)
        # The budget the kept emissions leave, for decoding more samples or candidates in one call.
        self.spare_bytes = max(0, int(keep_bytes) - used)
        # Every batch kept: their part emissions share one array over all samples, so that decoding
        # can take wider runs of samples than a batch.
        self.combined = None

    def source(self, start, stop):
        """(likelihoods, observed, sites) to build the batch [start, stop) from."""
        if self.resident is not None and stop <= self.resident[0]:
            return self.resident[1:4]
        return self.likelihoods, self.observed, self.sites

    def columns(self, start, stop):
        """The builder's ``columns`` keyword for the batch [start, stop): the resident copy's contig columns when the
        batch is built from it (its ``sites`` index the copy), else none (``sites`` are the evidence's columns)."""
        if self.resident is not None and stop <= self.resident[0]:
            return {"columns": self.resident[4]}
        return {}

    def _values(self, start, stop):
        if start in self._kept:
            return self._kept[start]
        raw, observed, informative = self.emission_builder(
            *self.source(start, stop),
            slice(start, stop),
            self.alt_probability,
            self.states.background_frequency,
            self.bin_starts,
            self.bin_stops,
            self.config,
            **self.columns(start, stop),
            parts=(self.part_start, self.part_stop, self.part_bin),
            window_index=self.window_index,
        )
        value = raw, np.any(informative, axis=1)
        if start in self._keep_starts:
            if self.all_kept and len(self.spans) > 1:
                if self.combined is None:
                    self.combined = np.empty((self.spans[-1][1], *raw.shape[1:]), dtype=raw.dtype)
                self.combined[start:stop] = raw
                value = self.combined[start:stop], value[1]
                del raw
            self._kept[start] = value
        return value

    def units(self, width):
        """(start, stop, part emissions of samples start..stop) for each batch, built as iteration reaches it so
        only the current uncached batch's emissions are live. Fully cached batches provide runs of up to
        ``width`` samples from their shared array, one decoding call each. Callers iterate once."""
        if not (self.all_kept and len(self.spans) > 1) or width <= self.spans[0][1] - self.spans[0][0]:
            return ((start, stop, self.part_emissions(start, stop)) for start, stop in self.spans)
        for start, stop in self.spans:
            self._values(start, stop)
        n_samples = self.spans[-1][1]
        return [
            (start, min(start + width, n_samples), self.combined[start : min(start + width, n_samples)])
            for start in range(0, n_samples, width)
        ]

    def eligible(self, start, stop):
        return self._values(start, stop)[1]

    def part_emissions(self, start, stop):
        return self._values(start, stop)[0]


def _leftmost_equivalent_link(panel, offsets, links, perms, row_of_class, first, second, link, steps=None):
    """The leftmost link point at which transposing classes ``first`` and ``second`` gives the same relabelled panel
    as at ``link``: walk left while, under the current labelling ``perms``, the two rows carry identical founder-axis
    data (released and inference calls, ALT probabilities, support) at every panel site between consecutive link
    points (segment s lies between links s - 1 and s); at most ``steps`` points when given."""
    while link > 0 and (steps is None or steps > 0):
        steps = None if steps is None else steps - 1
        first_span, stop_span = int(links[link - 1][1]), int(links[link][1])
        start, stop = int(offsets[first_span]), int(offsets[stop_span])
        left = int(row_of_class[perms[link, first]])
        right = int(row_of_class[perms[link, second]])
        if not all(
            np.array_equal(getattr(panel, name)[left, start:stop], getattr(panel, name)[right, start:stop])
            for name in _SITE_FOUNDER_FIELDS
        ):
            break
        link -= 1
    return link


# The look-ahead uses the same placement walk under a second name. It only chooses candidates to decode early;
# it does not decide a repair, so decision-placement diagnostics leave these speculative walks out.
_lookahead_equivalent_link = _leftmost_equivalent_link


def _relabel_linked(
    panel,
    likelihoods,
    observed,
    evidence_sites,
    config,
    genetic_map,
    states,
    movable,
    offsets,
    links,
    bins,
    counts,
    batch,
    model,
    *,
    convention_reverse: bool,
    census_sink: Callable[[ties.TieCensus], None] | None = None,
    emission_builder=None,
    emission_cache_bytes: int = 0,
    read_batch_size: Callable[[], int] | None = None,
):
    """The relabelling search of a component with link points and movable rows (relabel_component), over
    contiguous batches of ``batch`` samples (every sample at once when ``batch`` covers them). The part emissions do
    not depend on the candidate relabelling (a candidate only remaps states), so every batch's part emissions are
    kept for the whole search when they fit ``emission_cache_bytes``, instead of rebuilt for each check."""
    classes = states.classes
    site_indices = states.site_indices
    n_bins = bins.n_bins
    n_samples = likelihoods.shape[0]
    expected_edges = max(n_bins - 1, 0)
    if len(model.transition) != expected_edges or len(model.fidelity) != expected_edges:
        raise ValueError(
            f"ChainModel edge count ({len(model.transition)}, {len(model.fidelity)}) != expected ({expected_edges})"
        )

    # Split painting bins at link points with a single two-pointer scan; part emissions use the painting's own kernel.
    link_list = [int(first) for first, _ in links]
    link_sites = np.asarray(link_list, dtype=np.int64)
    n_links = len(link_list)
    part_starts, part_stops, part_bins, part_segments = [], [], [], []
    lp = 0
    for bin_index, (start, stop) in enumerate(zip(bins.starts.tolist(), bins.stops.tolist(), strict=True)):
        while lp < n_links and link_list[lp] <= start:
            lp += 1
        prev = start
        while lp < n_links and link_list[lp] < stop:
            cut = link_list[lp]
            part_starts.append(prev)
            part_stops.append(cut)
            part_bins.append(bin_index)
            part_segments.append(lp)
            prev = cut
            lp += 1
        part_starts.append(prev)
        part_stops.append(stop)
        part_bins.append(bin_index)
        part_segments.append(lp)
    part_start = np.asarray(part_starts, dtype=np.int64)
    part_bin = np.asarray(part_bins, dtype=np.int64)
    part_segment = np.asarray(part_segments, dtype=np.int64)
    size = max(1, int(batch))
    # when the budget cannot keep every batch's part emissions, the component's selected evidence is
    # read once into a compact resident copy (codes and dictionaries, far smaller than the emissions) charged to the
    # same budget: of every sample when it fits, else of the largest leading run of batches that fits. A rebuild of a
    # batch it covers is a parallel in-memory gather and emission kernel, never a serial read of the stored evidence.
    # The values gathered are the same.
    selected_sites = evidence_sites[site_indices]
    keep_bytes = emission_cache_bytes
    resident = None
    if (
        size < n_samples
        and n_samples * 8 * states.n_states**2 * len(part_start) > emission_cache_bytes
        and hasattr(likelihoods, "resident_columns")
        and hasattr(observed, "resident_columns")
    ):
        n_sites, covered, needed = len(selected_sites), 0, 0
        for stop in [min(start + size, n_samples) for start in range(0, n_samples, size)]:
            bytes_to_stop = likelihoods.resident_bytes(n_sites, slice(0, stop)) + observed.resident_bytes(
                n_sites, slice(0, stop)
            )
            if bytes_to_stop > emission_cache_bytes:
                break
            covered, needed = stop, bytes_to_stop
        if covered:
            copy = likelihoods.resident_columns(selected_sites, slice(0, covered))
            resident = (
                covered,
                copy,
                observed.resident_columns(selected_sites, coded_source(copy), slice(0, covered)),
                np.arange(n_sites, dtype=np.int64),
                np.asarray(selected_sites, dtype=np.int64),
            )
            keep_bytes = emission_cache_bytes - needed
    samples = _SampleBatches(
        likelihoods,
        observed,
        selected_sites,
        states,
        part_start,
        np.asarray(part_stops, dtype=np.int64),
        config,
        size,
        bins.starts,
        bins.stops,
        bins.window_index,
        part_bin,
        emission_builder,
        keep_bytes=keep_bytes,
        resident=resident,
    )
    spans = samples.spans
    eligible = np.empty(n_samples, dtype=np.bool_)
    for start, stop in spans:
        eligible[start:stop] = samples.eligible(start, stop)
    if not np.any(eligible):
        return panel, _outcome("no_evidence", **counts)

    n_states = states.n_states
    # Samples per decoding call when every batch is kept: a batch, plus as many as the budget the kept emissions leave
    # holds (relabelled, expanded and message arrays per sample); the same per-sample values in fewer, wider calls.
    wide_bytes = 8 * n_bins * (3 * n_states**2 + (2 * n_states - 1) ** 2 + 2)
    decode_width = min(n_samples, size + samples.spare_bytes // max(1, wide_bytes))
    # The label-level copying process of the component's model (the screen) and the full chain (every decision).
    transitions = copying_transitions(edge_morgans(bins.centers, genetic_map), n_states, model.rate, mass=model.mass)
    capable = np.concatenate((np.asarray(states.anchored, dtype=np.int64), np.zeros(1, dtype=np.int64)))
    # u: the log-probability cost of one track change against staying, median over bin edges.
    unit = transitions.switch_unit()
    track = transitions.track()
    with np.errstate(divide="ignore"):  # a zero probability is a log of -inf, an impossible move
        log_stay = np.ascontiguousarray(np.log(track[:, 0, :]))
        log_move = np.ascontiguousarray(np.log(track[:, 1, :]))
    # the first bin's prior: the label chain's stationary law (the destination law on each track)
    log_destination = np.ascontiguousarray(np.log(np.asarray(transitions.destination, dtype=np.float64)))

    # A link's messages live at the bin holding its first right-hand site.
    bin_of_site = np.repeat(np.arange(n_bins, dtype=np.int64), bins.stops - bins.starts)
    link_bin = bin_of_site[link_sites]
    # link_bin is non-decreasing (links are strictly ascending in selected-site order).
    slot_bins = link_bin[np.r_[True, link_bin[1:] != link_bin[:-1]]]
    slot_of_bin = np.full(n_bins, -1, dtype=np.int64)
    slot_of_bin[slot_bins] = np.arange(len(slot_bins))
    link_slot = slot_of_bin[link_bin]
    link_segment = np.arange(1, len(links) + 1, dtype=np.int64)
    offsets_by_bin = np.r_[0, np.cumsum(np.bincount(part_bin, minlength=n_bins))]
    first_part_of_bin, stop_part_of_bin = offsets_by_bin[:-1], offsets_by_bin[1:]
    link_first_part = first_part_of_bin[link_bin].astype(np.int64)
    link_stop_part = stop_part_of_bin[link_bin].astype(np.int64)
    pairs = np.asarray(
        [(first, second) for index, first in enumerate(movable) for second in movable[index + 1 :]], dtype=np.int64
    )

    use_reads = _is_read_builder(emission_builder)

    def read_spans():
        # The scalar screen caches whole batches by their starting sample. Whole-bin
        # read checks are independent of that tiling and can take a new memory lease
        # between batches. Always resume at the first sample not yet processed.
        if read_batch_size is None:
            yield from spans
            return
        start = 0
        while start < n_samples:
            stop = min(n_samples, start + max(1, read_batch_size()))
            yield start, stop
            start = stop

    def read_paths(start, stop, alt, *, both):
        from . import read_decode

        batch, _, _ = emission_builder(
            *samples.source(start, stop), slice(start, stop), alt, states.background_frequency,
            bins.starts, bins.stops, config, window_index=bins.window_index,
            path_only=True, **samples.columns(start, stop),
        )
        if hasattr(batch, "path_only"):
            return read_decode._label_paths(batch.path_only(), model, capable, False, config.viterbi_tie, both=both)
        # The pilot rebuilt conditional histories on this entire proposed panel. Recheck both
        # traceback conventions using those scores, never the independent-marker proposal score.
        fwd = fidelity.label_paths(batch, model, capable, reverse=False, tie=config.viterbi_tie)
        if not both:
            return fwd
        return fwd, fidelity.label_paths(batch, model, capable, reverse=True, tie=config.viterbi_tie)

    def read_switches(alt):
        # The scalar part screen ranks trials only. Rebuild whole-bin operators for each checked
        # permutation, preserving sample order and the same pre-relabel copying fit.
        out = np.zeros(n_samples, dtype=np.int64)
        for start, stop in read_spans():
            first, second = read_paths(start, stop, alt, both=True)
            out[start:stop] = np.minimum(hmm.minimum_switch_counts(first), hmm.minimum_switch_counts(second))
        out[~eligible] = 0
        return out

    def read_log_likelihoods(alt):
        from . import read_decode

        out = np.zeros(n_samples, dtype=np.float64)
        for start, stop in read_spans():
            batch, _, _ = emission_builder(
                *samples.source(start, stop), slice(start, stop), alt, states.background_frequency,
                bins.starts, bins.stops, config, window_index=bins.window_index,
                path_only=True, **samples.columns(start, stop),
            )
            if hasattr(batch, "path_only"):
                out[start:stop] = read_decode.chain_statistics(
                    batch.path_only(), tracks, capable, model.transition, model.fidelity, model.share,
                    eligible[start:stop], model.destination, need_stats=False,
                )[9]
            else:
                out[start:stop] = fidelity.chain_statistics(
                    batch, tracks, capable, model.transition, model.fidelity, model.share,
                    eligible[start:stop], model.destination, need_stats=False,
                )[9]
        out[~eligible] = 0.0
        return out

    def permuted_alt(trial):
        site_segment = np.repeat(part_segment, np.asarray(part_stops) - part_start)
        return np.ascontiguousarray(samples.alt_probability[trial[site_segment, :-1].T, np.arange(len(site_segment))])

    tracks = fidelity.track_states(capable)
    safe_unit = max(float(unit), 1.0e-12)

    def sample_log_likelihoods(start, stop, rows, maps, parts=None):
        """Per-sample full-HMM marginal log-likelihoods under ``maps`` (continuous in GLs; D08-04)."""
        emissions = _relabelled_emissions(
            samples.part_emissions(start, stop) if parts is None else parts, rows, part_bin, part_segment, maps, n_bins
        )
        return fidelity.chain_statistics(
            emissions, tracks, capable, model.transition, model.fidelity, model.share,
            eligible[start + rows], model.destination, need_stats=False,
        )[9]

    def switches(start, stop, rows, maps, parts=None):
        """Painted switches of the batch's samples ``rows`` (batch positions) under ``maps`` (``parts``: the batch's
        part emissions when the caller holds them)."""
        emissions = _relabelled_emissions(
            samples.part_emissions(start, stop) if parts is None else parts, rows, part_bin, part_segment, maps, n_bins
        )
        return fidelity.painted_switches(emissions, model, capable, eligible[start + rows], tie=config.viterbi_tie)

    bin_morgans = np.asarray(genetic_map.cumulative_morgans(bins.centers), dtype=np.float64)
    bin_centers = np.asarray(bins.centers, dtype=np.float64)
    direction_morgans = float(config.label_continuity_direction_morgans)
    direction_max_bp = float(config.reference_window_max_bp)

    def winner_directions(winners, maps, first, second, link_bin):
        """(a -> b, b -> a): winners whose decoded path (the default convention, labels before the move) has a
        track in state ``first`` left of the link and ``second`` right of it, or the reverse, across flanks of
        max(2 bins, >= label_continuity_direction_morgans) bounded by reference_window_max_bp in coldspots."""
        forward = reverse = 0
        n_winners = len(winners)
        if not n_winners:
            return 0, 0
        low, high = direction_flank_bins(link_bin, bin_morgans, bin_centers, direction_morgans, direction_max_bp)
        # Winners are strictly ascending. Follow the actual batch boundaries even
        # when the available team changes after the first winner.
        w_pos = 0
        alt = permuted_alt(perms) if use_reads else None
        for start, stop in (read_spans() if use_reads else spans):
            if w_pos == n_winners:
                break
            if winners[w_pos] >= stop:
                continue
            w_end = w_pos + 1
            while w_end < n_winners and int(winners[w_end]) < stop:
                w_end += 1
            rows = np.ascontiguousarray(winners[w_pos:w_end] - start, dtype=np.int64)
            w_pos = w_end
            if use_reads:
                paths = read_paths(start, stop, alt, both=False)[rows]
            else:
                emissions = _relabelled_emissions(
                    samples.part_emissions(start, stop), rows, part_bin, part_segment, maps, n_bins
                )
                paths = fidelity.label_paths(
                    np.ascontiguousarray(emissions), model, capable, reverse=False, tie=config.viterbi_tie
                )
            for row in range(len(rows)):
                left, right = paths[row, :, low], paths[row, :, high]
                found = 0
                # A22-B11: recognize homozygous double-switches (first, first) <-> (second, second).
                if left[0] == first and left[1] == first and right[0] == second and right[1] == second:
                    found = 1
                elif left[0] == second and left[1] == second and right[0] == first and right[1] == first:
                    found = 2
                else:
                    for track in (0, 1):
                        for target in (0, 1):
                            if left[1 - track] != right[1 - target]:
                                continue
                            if left[track] == first and right[target] == second:
                                found = found or 1
                            elif left[track] == second and right[target] == first:
                                found = found or 2
                forward += found == 1
                reverse += found == 2
        return forward, reverse

    def accumulate_link_gains(total, start, stop, maps, parts=None):
        """Accumulate exact transposition gains of the batch's eligible samples into ``total`` using fused
        thread-local link buffers (no [n_links, count, S^2] or [count, S^2, B] materialisation)."""
        parts = samples.part_emissions(start, stop) if parts is None else parts
        forward, backward = _link_messages_fused(
            parts,
            part_bin,
            part_segment,
            maps,
            n_bins,
            log_stay,
            log_move,
            n_states,
            slot_of_bin,
            len(slot_bins),
            log_destination,
        )
        _add_link_transposition_gains(
            total,
            parts,
            part_segment,
            maps,
            link_slot,
            link_segment,
            link_first_part,
            link_stop_part,
            forward,
            backward,
            eligible[start:stop],
            pairs,
            n_states,
        )
        del forward, backward

    row_of_class = np.asarray([members[0] for members in classes], dtype=np.int64)
    # Error capabilities: a class has a panel-error state when it is called at a selected site. A suffix
    # exchange can move every call of a row into the other row (both classes keep their rows, the alphabet of error
    # states changes), which the model fixed before the search does not describe: such candidates are not accepted.
    # called_in[c, g] = the original class c is called at a selected site of segment g (between consecutive links).
    segment_marks = np.zeros(len(site_indices), dtype=np.int64)
    segment_marks[link_sites] = 1
    segment_of_site = np.cumsum(segment_marks)
    called_in = np.zeros((n_states, len(links) + 1), dtype=np.bool_)
    for index in range(states.n_classes):
        called = np.flatnonzero(states.named_alleles[index] >= 0)
        if len(called):
            called_in[index, segment_of_site[called]] = True
    # cur_called[g, label] = current label is called in segment g; prefix counts decide capability changes in O(1)
    # without copying perms. Initially perms[g, label] == label.
    cur_called = np.ascontiguousarray(called_in.T)
    called_prefix = np.cumsum(cur_called, axis=0, dtype=np.int64)
    cap_reject_sentinel = (False, 0.0, np.zeros(0, dtype=np.float64))

    def capability_unchanged(pair: int, link: int) -> bool:
        first, second = int(pairs[pair, 0]), int(pairs[pair, 1])
        pf = int(called_prefix[link, first])
        ps = int(called_prefix[link, second])
        tf = int(called_prefix[-1, first])
        ts = int(called_prefix[-1, second])
        return ((pf + (ts - ps)) > 0) == (tf > 0) and ((ps + (tf - pf)) > 0) == (ts > 0)

    def make_trial(perms, key):
        pair, link = key
        first, second = int(pairs[pair, 0]), int(pairs[pair, 1])
        trial = perms.copy()
        trial[link + 1 :, [first, second]] = trial[link + 1 :, [second, first]]
        return trial

    def decoded_ll_changes(trials, current_ll):
        """Per-sample full-HMM marginal log-likelihood changes of every trial labelling against ``current_ll``."""
        nonlocal ll_before
        if not trials:
            return []
        if use_reads:
            if ll_before is None:
                current_ll[:] = read_log_likelihoods(samples.alt_probability)
                ll_before = float(np.sum(current_ll))
            return [read_log_likelihoods(permuted_alt(trial)) - current_ll for trial in trials]
        map_bytes = (len(links) + 1) * (n_states * n_states) * np.dtype(np.int64).itemsize
        map_cap = max(1, _TRIAL_MAPS_BUDGET_BYTES // max(1, map_bytes)) if map_bytes else len(trials)
        trial_maps = [_state_maps(trial, n_states) for trial in trials] if len(trials) <= map_cap else None
        trial_cache: OrderedDict[int, np.ndarray] = OrderedDict()

        def _get_trial_map(idx: int) -> np.ndarray:
            if trial_maps is not None:
                return trial_maps[idx]
            hit = trial_cache.get(idx)
            if hit is not None:
                trial_cache.move_to_end(idx)
                return hit
            built = _state_maps(trials[idx], n_states)
            trial_cache[idx] = built
            if len(trial_cache) > map_cap:
                trial_cache.popitem(last=False)
            return built

        changes = [np.zeros_like(current_ll) for _ in trials]
        stacked_bytes = 8 * n_bins * (n_states**2 + (2 * n_states - 1) ** 2 + 2)
        for start, stop, parts in samples.units(decode_width):
            rows = np.arange(stop - start, dtype=np.int64)
            count = stop - start
            group = max(1, min(len(trials), map_cap, 1 + samples.spare_bytes // max(1, count * stacked_bytes)))
            for first in range(0, len(trials), group):
                chunk = [_get_trial_map(idx) for idx in range(first, min(len(trials), first + group))]
                n_chunk = len(chunk)
                if n_chunk == 1:
                    changes[first][start:stop] = (
                        sample_log_likelihoods(start, stop, rows, chunk[0], parts) - current_ll[start:stop]
                    )
                    del chunk
                    continue
                emissions = _stacked_relabelled_emissions(
                    parts, rows, part_bin, part_segment, np.ascontiguousarray(np.stack(chunk)), n_bins
                )
                del chunk
                stacked = fidelity.chain_statistics(
                    emissions, tracks, capable, model.transition, model.fidelity, model.share,
                    np.tile(eligible[start:stop], n_chunk), model.destination, need_stats=False,
                )[9]
                del emissions
                for offset, change in enumerate(changes[first : first + n_chunk]):
                    change[start:stop] = stacked[offset * count : (offset + 1) * count] - current_ll[start:stop]
            del parts
        trial_cache.clear()
        return changes

    def painted_switch_change_one(trial):
        """Exact per-sample painted-switch change for a single accepted move (diagnostics)."""
        nonlocal switches_before
        if use_reads:
            if switches_before is None:
                current[:] = read_switches(samples.alt_probability)
                switches_before = int(np.sum(current))
            return read_switches(permuted_alt(trial)) - current
        trial_map = _state_maps(trial, n_states)
        out = np.zeros_like(current)
        for start, stop, parts in samples.units(decode_width):
            rows = np.arange(stop - start, dtype=np.int64)
            out[start:stop] = switches(start, stop, rows, trial_map, parts) - current[start:stop]
        return out

    perms = np.tile(np.arange(n_states, dtype=np.int64), (len(links) + 1, 1))
    maps = _state_maps(perms, n_states)
    current = np.zeros(n_samples, dtype=np.int64)
    current_ll = np.zeros(n_samples, dtype=np.float64)
    switches_before = None
    ll_before = None
    if not use_reads:
        for start, stop, parts in samples.units(decode_width):
            rows = np.arange(stop - start, dtype=np.int64)
            current_ll[start:stop] = sample_log_likelihoods(start, stop, rows, maps, parts)
            current[start:stop] = switches(start, stop, rows, maps, parts)
        ll_before = float(np.sum(current_ll))
        switches_before = int(np.sum(current))
    minimum_gain = float(config.label_continuity_minimum_switch_gain)
    maximum_loser_ratio = float(config.label_continuity_maximum_loser_ratio)
    screen_floor = 0.5 * minimum_gain * unit
    checked = 0
    budget = int(config.label_continuity_check_budget)
    max_moves = int(config.label_continuity_max_moves)
    budget_reached = False
    moves: list[RelabelMove] = []
    counter = ties.TieCounter()
    while True:
        # Summed gains: each batch adds its samples in sample order (the same sums as one pass).
        total = np.zeros((len(links), len(pairs)))
        for start, stop, parts in samples.units(decode_width):
            accumulate_link_gains(total, start, stop, maps, parts)
        # Screen candidates generously above 0.5 * minimum_gain * unit; exact acceptance is decided by
        # continuous full-HMM marginal log-likelihood gain and continuous loss-to-gain mass ratio (D08-04).
        flats = np.flatnonzero(total.ravel() >= screen_floor)
        if len(moves) >= max_moves:
            if len(np.flatnonzero(total.ravel() >= minimum_gain * unit)):
                counter.note("painting.relabel_move_budget", inside_tie=False)
            break
        values = total.ravel()[flats]
        candidates = []
        candidate_class = []
        if len(flats):
            # Nats; descending gain. Flat link/pair indices are stable discrete content;
            # exact equal keys denote the same candidate. No secondary preference reverses.
            policy = ties.policy("painting.relabel_rank", kind="nll", reverse=convention_reverse)
            ranked = policy.classes(
                values, scale=float(np.max(np.abs(values))), content=[int(flat) for flat in flats], descending=True
            )
            counter.add("painting.relabel_rank", ranked)
            if census_sink is not None:
                top_k = min(8, len(values))
                top_vals = np.partition(values, len(values) - top_k)[-top_k:] if len(values) > top_k else values
                ties.census(
                    "painting.relabel_rank",
                    f"p{int(panel.positions[0])}/m{len(moves)}",
                    np.sort(top_vals)[::-1],
                    sink=census_sink,
                )
            candidates = [divmod(int(flats[index]), len(pairs)) for index in ranked.order]
            candidate_class = [int(ranked.classes[index]) for index in ranked.order]
        class_members: dict[int, list[int]] = {}
        for index, class_id in enumerate(candidate_class):
            class_members.setdefault(class_id, []).append(index)
        leftmost: dict[tuple[int, int], int] = {}
        ahead_leftmost: dict[tuple[int, int], int] = {}
        results: dict[tuple[int, int], tuple[bool, float, np.ndarray]] = {}
        # Track capability-rejected canonical keys in a compact 1-bit-per-(link, pair) mask (no zeros(N) per reject).
        rejected_cap = np.zeros((len(links), len(pairs)), dtype=np.bool_)
        # Changes decoded ahead of their check (batches rebuilt per use only), next look-ahead width and scan cursor.
        ahead: dict[tuple[int, int], np.ndarray] = {}
        width = [1]
        ahead_cursor = [0]

        def canonical(index, candidates=candidates, leftmost=leftmost, perms=perms):
            """(pair, link) of candidate ``index`` moved to its leftmost equivalent link (memoised along a stretch)."""
            link, pair = candidates[index]
            first, second = (int(value) for value in pairs[pair])
            walked = []
            while (pair, link) not in leftmost:
                left = _leftmost_equivalent_link(
                    panel, offsets, links, perms, row_of_class, first, second, link, steps=1,
                )
                if left == link:
                    break
                walked.append(link)
                link = left
            target = leftmost.get((pair, link), link)
            for point in walked + [link]:
                leftmost[(pair, point)] = target
            return pair, target

        def ahead_key(index, candidates, perms=perms, leftmost=leftmost, ahead_leftmost=ahead_leftmost):
            """canonical(index) for the look-ahead: the same leftmost walk (single steps to their fixed point, reading
            but never writing canonical's memo, with its own per-iteration ``ahead_leftmost`` memo), through
            _lookahead_equivalent_link, so that the look-ahead's walks, which only choose which candidates to decode
            early, stay out of the decision's own record."""
            link, pair = candidates[index]
            cached = leftmost.get((pair, link))
            if cached is not None:
                return pair, cached
            cached = ahead_leftmost.get((pair, link))
            if cached is not None:
                return pair, cached
            first, second = (int(value) for value in pairs[pair])
            walked = []
            while True:
                cur = (pair, link)
                cached = leftmost.get(cur)
                if cached is not None:
                    target = cached
                    break
                cached = ahead_leftmost.get(cur)
                if cached is not None:
                    target = cached
                    break
                left = _lookahead_equivalent_link(
                    panel, offsets, links, perms, row_of_class, first, second, link, steps=1,
                )
                if left == link:
                    target = link
                    break
                walked.append(link)
                link = left
            for point in walked:
                ahead_leftmost[(pair, point)] = target
            ahead_leftmost[(pair, link)] = target
            return pair, target

        def evaluate(
            key,
            results=results,
            rejected_cap=rejected_cap,
            perms=perms,
            current_ll=current_ll,
            ahead=ahead,
            width=width,
            ahead_cursor=ahead_cursor,
            candidates=candidates,
        ):
            """(acceptable, net_gain, delta_ll) of ``key`` = (pair, link) via full-HMM marginal log-likelihood."""
            nonlocal checked
            pair, link = key
            if rejected_cap[link, pair]:
                return cap_reject_sentinel
            if key not in results:
                if not capability_unchanged(pair, link):
                    rejected_cap[link, pair] = True
                    counter.note("painting.relabel_capability_change", inside_tie=False)
                    return cap_reject_sentinel
                if key in ahead:
                    delta_ll = ahead.pop(key)
                else:
                    keys, keys_set, trials = [key], {key}, [make_trial(perms, key)]
                    if not samples.all_kept and not use_reads:
                        more = min(width[0], max(0, budget - (checked - checked_before)) - len(ahead)) - 1
                        position = max(index + 1, ahead_cursor[0])
                        while more > 0 and position < len(candidates):
                            other = ahead_key(position, candidates)
                            position += 1
                            if other in results or rejected_cap[other[1], other[0]] or other in ahead or other in keys_set:
                                continue
                            if capability_unchanged(other[0], other[1]):
                                keys.append(other)
                                keys_set.add(other)
                                trials.append(make_trial(perms, other))
                                more -= 1
                        if position > ahead_cursor[0]:
                            ahead_cursor[0] = position
                        width[0] *= 2
                    changes = decoded_ll_changes(trials, current_ll)
                    delta_ll = changes[0]
                    ahead.update(zip(keys[1:], changes[1:], strict=True))
                checked += 1
                gains = delta_ll / safe_unit
                pos_gain = float(np.sum(gains[gains > 0.0]))
                neg_loss = float(np.sum(-gains[gains < 0.0]))
                net_gain = pos_gain - neg_loss
                acceptable = (
                    math.isfinite(net_gain)
                    and net_gain >= minimum_gain
                    and neg_loss <= maximum_loser_ratio * pos_gain
                )
                results[key] = (acceptable, net_gain, delta_ll)
            return results[key]

        # The first acceptable candidate in ranked order is applied; when multiple distinct canonical candidates
        # share a screen tie class, resolve them by their exact full-HMM marginal log-likelihood gain (skipping as
        # ambiguous only when distinct acceptable candidates tie on full-HMM log-likelihood as well; D08-04).
        accepted = None
        index = 0
        checked_before = checked
        while index < len(candidates):
            key = canonical(index)
            if key not in results and not rejected_cap[key[1], key[0]] and checked - checked_before >= budget:
                budget_reached = True
                break
            if not evaluate(key)[0]:
                index += 1
                continue
            members = class_members[candidate_class[index]]
            distinct_peers: list[tuple[int, int]] = [key]
            seen_peers = {key}
            for other in members:
                if other == index:
                    continue
                peer = canonical(other)
                if peer not in seen_peers:
                    seen_peers.add(peer)
                    distinct_peers.append(peer)
            acceptable_peers: list[tuple[tuple[int, int], float]] = [(key, results[key][1])]
            for peer in distinct_peers[1:]:
                ok_p, gain_p, _ = evaluate(peer)
                if ok_p:
                    acceptable_peers.append((peer, gain_p))
            if len(acceptable_peers) == 1:
                accepted = acceptable_peers[0][0]
                break
            peer_gains = np.asarray([g for _, g in acceptable_peers], dtype=np.float64)
            peer_policy = ties.policy("painting.relabel_rank", kind="nll", reverse=convention_reverse)
            peer_ranked = peer_policy.classes(
                peer_gains * safe_unit,
                scale=float(np.max(np.abs(peer_gains * safe_unit))),
                content=[p[1] * len(pairs) + p[0] for p, _ in acceptable_peers],
                descending=True,
            )
            top_class = int(peer_ranked.classes[peer_ranked.order[0]])
            top_count = sum(1 for c in peer_ranked.classes if int(c) == top_class)
            if top_count == 1:
                accepted = acceptable_peers[int(peer_ranked.order[0])][0]
                break
            counter.note("painting.relabel_ambiguous", inside_tie=True)
            index = max(members) + 1
        if accepted is None:
            break
        pair, link = accepted
        _, net_gain, delta_ll = results[accepted]
        first, second = (int(value) for value in pairs[pair])
        trial_perms = make_trial(perms, accepted)
        change = painted_switch_change_one(trial_perms)
        winners, losers = np.flatnonzero(change < 0), np.flatnonzero(change > 0)
        # Identity evidence: a label exchange of two founders' rows makes the carriers of either founder
        # switch at the link (both directions); one shared recombinant lineage switches one way only.
        dir_samples = winners if len(winners) else np.flatnonzero(delta_ll > 0.0)
        forward, reverse = winner_directions(
            dir_samples, maps, first, second, int(link_bin[link])
        )
        perms = trial_perms
        cur_called[link + 1 :, [first, second]] = cur_called[link + 1 :, [second, first]]
        called_prefix[:, first] = np.cumsum(cur_called[:, first], dtype=np.int64)
        called_prefix[:, second] = np.cumsum(cur_called[:, second], dtype=np.int64)
        maps = _state_maps(perms, n_states)
        current = current + change
        current_ll = current_ll + delta_ll
        span = links[link][1]
        moves.append(
            RelabelMove(
                atomic_span=int(span),
                position=int(panel.positions[offsets[span]]),
                rows=(int(classes[first][0]), int(classes[second][0])),
                score_gain_switches=float(net_gain),
                painted_switch_change=int(np.sum(change)),
                winners=tuple(int(value) for value in winners),
                losers=tuple(int(value) for value in losers),
                winners_forward=int(forward),
                winners_reverse=int(reverse),
            )
        )

    counts.update(
        unit=unit,
        before=switches_before,
        checks=checked,
        moves=moves,
        tie_events=counter.record(),
        check_budget_reached=budget_reached,
    )
    if not moves:
        return panel, _outcome("no_move", after=switches_before, **counts)

    # Movable classes are singleton rows, so the class maps are row maps.
    n_rows = panel.founders
    segment_maps = []
    for perm in perms:
        row_map = np.arange(n_rows, dtype=np.int64)
        row_map[row_of_class[movable]] = row_of_class[perm[movable]]
        segment_maps.append(row_map)
    # Segment of each atomic span: links split the spans into len(links) + 1 runs.
    link_spans = np.asarray([span for _, span in links], dtype=np.int64)
    span_segment = insertion_indices(link_spans, np.arange(len(offsets)), right=True)
    row_maps = np.ascontiguousarray(np.asarray(segment_maps, dtype=np.int64)[span_segment])
    relabelled = relabel_rows(panel, row_maps)

    # Verify with the painting functions on the relabelled panel itself (continuous log-likelihood gain; D08-04).
    new_states = build_states(relabelled.positions, relabelled.inference, relabelled.kept, relabelled.cohort_alt)
    if new_states.classes != classes or not np.array_equal(new_states.site_indices, site_indices):
        return panel, _outcome("trajectory_classes_changed", after=switches_before, **counts)
    if not np.array_equal(new_states.anchored, states.anchored):
        return panel, _outcome("error_capabilities_changed", after=switches_before, **counts)
    switches_after = 0
    ll_after = 0.0
    new_alt = new_states.alt_probability()
    if use_reads:
        same_alt = np.array_equal(new_alt, permuted_alt(perms))
        verified_ll = current_ll if same_alt else read_log_likelihoods(new_alt)
        verified_sw = current if same_alt else read_switches(new_alt)
        if ll_before is None or float(np.sum(verified_ll)) <= ll_before:
            return panel, _outcome("likelihood_not_improved", after=switches_before, **counts)
        return relabelled, _outcome("relabelled", after=int(verified_sw.sum()), row_maps=row_maps, accepted=True, **counts)
    for start, stop in spans:
        new_emissions, _, _ = emission_builder(
            *samples.source(start, stop),
            slice(start, stop),
            new_alt,
            new_states.background_frequency,
            bins.starts,
            bins.stops,
            config,
            window_index=bins.window_index,
            **samples.columns(start, stop),
        )
        ll_after += float(
            np.sum(
                fidelity.chain_statistics(
                    new_emissions, tracks, capable, model.transition, model.fidelity, model.share,
                    eligible[start:stop], model.destination, need_stats=False,
                )[9]
            )
        )
        switches_after += int(
            np.sum(
                fidelity.painted_switches(new_emissions, model, capable, eligible[start:stop],
                                          tie=config.viterbi_tie)
            )
        )
        del new_emissions
    if ll_before is None or ll_after <= ll_before:
        return panel, _outcome("likelihood_not_improved", after=switches_before, **counts)
    return relabelled, _outcome("relabelled", after=switches_after, row_maps=row_maps, accepted=True, **counts)
