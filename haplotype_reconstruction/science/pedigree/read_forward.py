"""M0 / M1 / M2 forward likelihoods of a child with its read state (LR phase 2, Tier 2) and 2-state parent
painting-failure chain (PRESERVE_BG).

The hidden state of a child at a bin is (z, f, s, c):
- (f, s): the ordered pair of transmitted founder states (forward.py: under M0 both from the null source, under M1
  the first from the candidate parent's 2-state chain, under M2 both from the two parents' independent 2-state
  chains).
- z: per parent slot, a binary parent-painting-failure state z in {0: parent bridge, 1: detached null} (1 layer for
  M0, 2 layers for M1, 4 factorised layers (z1, z2) indexed 2*z1 + z2 for M2). Detachment preserves the child's
  founder state via apply_null; re-attachment uses the row-stochastic kernel
  P(a' | a) = pi[p, k+1, a] 1_{a'=a} + (1 - pi[p, k+1, a]) pi[p, k+1, a']. While detached (z=1), the slot evolves
  and emits identically to M0 (state_alt).
- c: the read class of the child at its last observed marker (science.shared.reads, C classes, C = 1 without it).

At an observed marker with transmitted ALT probabilities (a, b) of slots 1 and 2 the child's emission is
E_c(a, b) = G(a, b) R_c(a, b): G the scalar site likelihood (forward.pair_site_likelihood) and R_c the GL-anchored
read ratio (child_reads). Because candidate_alt[p, site, a] == state_alt[a, site] for all named states a < S - 1,
common_products and class_cache are shared across all (z1, z2) sheets.

Method: docs/methods/pedigree.md#child-read-state
"""

from __future__ import annotations

import math

import numpy as np

from ...core.kernels import kernel
from .forward import (
    _SMALLEST_NORMAL,
    ChildTerms,
    advance_parent_slot,
    apply_null,
    pair_site_likelihood,
)
from .kernels.read_chain import OVERLOADS
from .kernels.read_movement import OVERLOADS as MOVEMENT_OVERLOADS
from .read_transfer import carry_bin


@kernel(overloads=OVERLOADS["read_forward._apply_probability_emission"], cache=True, nogil=True)
def _apply_probability_emission(current, emission, layers, width):
    """Apply emission / maximum of each (layer, state pair) to its active classes, then normalize the mass over
    [0:layers, 0:width, :, :]; returns the log increment."""
    states = current.shape[2]
    maximum = -np.inf
    for z in range(layers):
        for first in range(states):
            for second in range(states):
                val = emission[z, first, second]
                if val > maximum:
                    maximum = val
    if maximum <= 0.0 or not np.isfinite(maximum):
        return -np.inf
    log_maximum = math.log(maximum)
    total = 0.0
    for z in range(layers):
        for first in range(states):
            for second in range(states):
                e = emission[z, first, second] / maximum
                for c in range(width):
                    val = current[z, c, first, second] * e
                    current[z, c, first, second] = val
                    total += val
    if total <= 0.0 or not np.isfinite(total):
        return -np.inf
    inv_total = 1.0 / total
    for z in range(layers):
        for c in range(width):
            for first in range(states):
                for second in range(states):
                    current[z, c, first, second] *= inv_total
    return math.log(total) + log_maximum


@kernel(overloads=OVERLOADS["read_forward._apply_log_emission"], cache=True, nogil=True)
def _apply_log_emission(current, log_emission, layers, width):
    """Log-space counterpart of _apply_probability_emission."""
    states = current.shape[2]
    maximum = -np.inf
    for z in range(layers):
        for first in range(states):
            for second in range(states):
                val = log_emission[z, first, second]
                if val > maximum:
                    maximum = val
    if not np.isfinite(maximum):
        return -np.inf
    total = 0.0
    for z in range(layers):
        for first in range(states):
            for second in range(states):
                val_l = log_emission[z, first, second]
                e = math.exp(val_l - maximum) if np.isfinite(val_l) else 0.0
                for c in range(width):
                    val = current[z, c, first, second] * e
                    current[z, c, first, second] = val
                    total += val
    if total <= 0.0 or not np.isfinite(total):
        return -np.inf
    inv_total = 1.0 / total
    for z in range(layers):
        for c in range(width):
            for first in range(states):
                for second in range(states):
                    current[z, c, first, second] *= inv_total
    return math.log(total) + maximum


@kernel(overloads=MOVEMENT_OVERLOADS["read_forward.advance_classes"], cache=True, nogil=True)
def advance_classes(
    current,
    width,
    par_stay,
    work,
    child,
    first_parent,
    second_parent,
    mode,
    boundary,
    pi,
    stay,
    alpha,
    beta,
    row_arm,
    column_arm,
    pivot,
    excursion,
    branch,
    null_diagonal,
    null_off,
    null_frequency,
    failure_enter,
    failure_exit,
    prefix,
    suffix,
):
    """Advance founder + parent-failure coordinates on every active class c < ``width`` of ``current`` [L, C, S, S]."""
    states = current.shape[2]
    nd = null_diagonal[child, boundary]
    no = null_off[child, boundary]
    nf = null_frequency[child, boundary + 1]
    if mode == 0:
        for c in range(width):
            apply_null(current[0, c], work, nd, no, nf, 0)
            apply_null(work, current[0, c], nd, no, nf, 1)
        return
    p01_1 = failure_enter[first_parent, boundary]
    p10_1 = failure_exit[first_parent, boundary]
    pi1 = pi[first_parent, boundary + 1]
    if mode == 1:
        for c in range(width):
            advance_parent_slot(
                current[0, c],
                current[1, c],
                par_stay,
                work,
                pi1,
                stay[first_parent, boundary],
                alpha[first_parent, boundary],
                beta[first_parent, boundary],
                row_arm[first_parent, boundary],
                column_arm[first_parent, boundary],
                pivot[first_parent, boundary],
                excursion[first_parent, boundary],
                branch[first_parent, boundary],
                nd,
                no,
                nf,
                p01_1,
                p10_1,
                0,
                prefix,
                suffix,
            )
            for z in range(2):
                apply_null(current[z, c], work, nd, no, nf, 1)
                for a in range(states):
                    for b in range(states):
                        current[z, c, a, b] = work[a, b]
        return
    p01_2 = failure_enter[second_parent, boundary]
    p10_2 = failure_exit[second_parent, boundary]
    pi2 = pi[second_parent, boundary + 1]
    for c in range(width):
        # Step A: advance axis 0 (slot 1: z1, a) for each z2 in {0, 1}
        advance_parent_slot(
            current[0, c],
            current[2, c],
            par_stay,
            work,
            pi1,
            stay[first_parent, boundary],
            alpha[first_parent, boundary],
            beta[first_parent, boundary],
            row_arm[first_parent, boundary],
            column_arm[first_parent, boundary],
            pivot[first_parent, boundary],
            excursion[first_parent, boundary],
            branch[first_parent, boundary],
            nd,
            no,
            nf,
            p01_1,
            p10_1,
            0,
            prefix,
            suffix,
        )
        advance_parent_slot(
            current[1, c],
            current[3, c],
            par_stay,
            work,
            pi1,
            stay[first_parent, boundary],
            alpha[first_parent, boundary],
            beta[first_parent, boundary],
            row_arm[first_parent, boundary],
            column_arm[first_parent, boundary],
            pivot[first_parent, boundary],
            excursion[first_parent, boundary],
            branch[first_parent, boundary],
            nd,
            no,
            nf,
            p01_1,
            p10_1,
            0,
            prefix,
            suffix,
        )
        # Step B: advance axis 1 (slot 2: z2, b) for each z1 in {0, 1}
        advance_parent_slot(
            current[0, c],
            current[1, c],
            par_stay,
            work,
            pi2,
            stay[second_parent, boundary],
            alpha[second_parent, boundary],
            beta[second_parent, boundary],
            row_arm[second_parent, boundary],
            column_arm[second_parent, boundary],
            pivot[second_parent, boundary],
            excursion[second_parent, boundary],
            branch[second_parent, boundary],
            nd,
            no,
            nf,
            p01_2,
            p10_2,
            1,
            prefix,
            suffix,
        )
        advance_parent_slot(
            current[2, c],
            current[3, c],
            par_stay,
            work,
            pi2,
            stay[second_parent, boundary],
            alpha[second_parent, boundary],
            beta[second_parent, boundary],
            row_arm[second_parent, boundary],
            column_arm[second_parent, boundary],
            pivot[second_parent, boundary],
            excursion[second_parent, boundary],
            branch[second_parent, boundary],
            nd,
            no,
            nf,
            p01_2,
            p10_2,
            1,
            prefix,
            suffix,
        )


@kernel(overloads=OVERLOADS["read_forward._initial_state"], cache=True, inline="always", nogil=True)
def _initial_state(
    current, child, first_parent, second_parent, mode, pi, null_frequency, failure_init, read_initial
):
    """The first bin's state: the slots' initial laws (including bin-0 parent failure probability) times the child's
    class law at its first marker."""
    classes = current.shape[1]
    states = current.shape[2]
    if mode == 0:
        for a in range(states):
            for b in range(states):
                prior = null_frequency[child, 0, a] * null_frequency[child, 0, b]
                for c in range(classes):
                    current[0, c, a, b] = prior * read_initial[child, c]
    elif mode == 1:
        pf1 = failure_init[first_parent]
        q1 = 1.0 - pf1
        for a in range(states):
            p0 = q1 * pi[first_parent, 0, a]
            p1 = pf1 * null_frequency[child, 0, a]
            for b in range(states):
                nb = null_frequency[child, 0, b]
                v0 = p0 * nb
                v1 = p1 * nb
                for c in range(classes):
                    ri = read_initial[child, c]
                    current[0, c, a, b] = v0 * ri
                    current[1, c, a, b] = v1 * ri
    else:
        pf1 = failure_init[first_parent]
        pf2 = failure_init[second_parent]
        for z1 in range(2):
            w1 = pf1 if z1 == 1 else (1.0 - pf1)
            for z2 in range(2):
                w2 = pf2 if z2 == 1 else (1.0 - pf2)
                w12 = w1 * w2
                layer = 2 * z1 + z2
                for a in range(states):
                    f1 = null_frequency[child, 0, a] if z1 == 1 else pi[first_parent, 0, a]
                    for b in range(states):
                        f2 = null_frequency[child, 0, b] if z2 == 1 else pi[second_parent, 0, b]
                        val = w12 * f1 * f2
                        for c in range(classes):
                            current[layer, c, a, b] = val * read_initial[child, c]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _site_product(
    child, block, first_src, second_src, a, b, candidate_alt, state_alt, child_gl, coefficient,
    site_index, site_start, site_stop, mismatch, repeated_named,
):
    product = 1.0
    for slot in range(site_start[child, block], site_stop[child, block]):
        site = site_index[slot]
        first_alt = candidate_alt[first_src, site, a] if first_src >= 0 else state_alt[a, site]
        second_alt = candidate_alt[second_src, site, b] if second_src >= 0 else state_alt[b, site]
        value = pair_site_likelihood(
            child_gl[child, site], coefficient[child, site], first_alt, second_alt, mismatch, repeated_named
        )
        if value <= 0.0:
            return 0.0, True
        product *= value
        if not np.isfinite(product) or product < _SMALLEST_NORMAL:
            return 0.0, False
    return product, True


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _site_log(
    child, block, first_src, second_src, a, b, candidate_alt, state_alt, child_gl, coefficient,
    site_index, site_start, site_stop, mismatch, repeated_named,
):
    log_emission = 0.0
    for slot in range(site_start[child, block], site_stop[child, block]):
        site = site_index[slot]
        first_alt = candidate_alt[first_src, site, a] if first_src >= 0 else state_alt[a, site]
        second_alt = candidate_alt[second_src, site, b] if second_src >= 0 else state_alt[b, site]
        value = pair_site_likelihood(
            child_gl[child, site], coefficient[child, site], first_alt, second_alt, mismatch, repeated_named
        )
        if value <= 0.0:
            return -np.inf
        log_emission += math.log(value)
    return log_emission


@kernel(overloads=OVERLOADS["read_forward._bin_products"], cache=True, nogil=True)
def _bin_products(
    work,
    child,
    first_parent,
    second_parent,
    mode,
    block,
    candidate_alt,
    state_alt,
    child_gl,
    coefficient,
    site_index,
    site_start,
    site_stop,
    mismatch,
    common_products,
    first_cached_child,
    background_row=None,
    reuse_background_row=False,
):
    """The scalar bin emissions of every (layer, state pair) into ``work`` [L, S, S], sharing named-state products
    (a < S-1, b < S-1) and unconditioned null-BACKGROUND border entries across all (z1, z2) sheets. Returns False
    when any product underflows, ``work`` then holding log emissions of every (layer, state pair)."""
    states = work.shape[1]
    last = states - 1
    n1 = 2 if mode >= 1 else 1
    n2 = 2 if mode == 2 else 1
    layers = n1 * n2
    lc = child - first_cached_child
    stable_product = True

    # 1. Named x named interior: identical across all layers (z1, z2)
    for a in range(last):
        for b in range(last):
            if common_products is not None:
                saved = common_products[lc, block, a, b]
                if np.isfinite(saved):
                    for z in range(layers):
                        work[z, a, b] = saved
                    continue
            val, ok = _site_product(
                child, block, -1, -1, a, b, candidate_alt, state_alt, child_gl, coefficient,
                site_index, site_start, site_stop, mismatch, a == b,
            )
            if not ok:
                stable_product = False
                break
            for z in range(layers):
                work[z, a, b] = val
        if not stable_product:
            break

    # 2. Unconditioned null BACKGROUND x named border (symmetric in slot order)
    if stable_product:
        for a in range(last):
            cached = False
            val = 0.0
            if common_products is not None:
                saved = common_products[lc, block, a, last]
                if np.isfinite(saved):
                    val = saved
                    cached = True
            if not cached:
                val, ok = _site_product(
                    child, block, -1, -1, a, last, candidate_alt, state_alt, child_gl, coefficient,
                    site_index, site_start, site_stop, mismatch, False,
                )
                if not ok:
                    stable_product = False
                    break
            if mode == 0:
                work[0, a, last] = val
                work[0, last, a] = val
            elif mode == 1:
                work[0, a, last] = val
                work[1, a, last] = val
                work[1, last, a] = val
            else:
                work[1, a, last] = val
                work[3, a, last] = val
                work[2, last, a] = val
                work[3, last, a] = val

    # 3. Parent-1 conditioned BACKGROUND row (z1 == 0, a == last, b < last)
    if stable_product and mode >= 1:
        for b in range(last):
            if background_row is not None and reuse_background_row:
                val = background_row[b]
            else:
                val, ok = _site_product(
                    child, block, first_parent, -1, last, b, candidate_alt, state_alt, child_gl, coefficient,
                    site_index, site_start, site_stop, mismatch, False,
                )
                if not ok:
                    stable_product = False
                    break
            work[0, last, b] = val
            if mode == 2:
                work[1, last, b] = val
        if stable_product and background_row is not None and not reuse_background_row:
            for b in range(last):
                background_row[b] = work[0, last, b]

    # 4. Parent-2 conditioned BACKGROUND column (z2 == 0, a < last, b == last)
    if stable_product and mode == 2:
        for a in range(last):
            val, ok = _site_product(
                child, block, -1, second_parent, a, last, candidate_alt, state_alt, child_gl, coefficient,
                site_index, site_start, site_stop, mismatch, False,
            )
            if not ok:
                stable_product = False
                break
            work[0, a, last] = val
            work[2, a, last] = val

    # 5. BACKGROUND x BACKGROUND corner (a == last, b == last)
    if stable_product:
        for z1 in range(n1):
            f_src = first_parent if (mode >= 1 and z1 == 0) else -1
            for z2 in range(n2):
                s_src = second_parent if (mode == 2 and z2 == 0) else -1
                val, ok = _site_product(
                    child, block, f_src, s_src, last, last, candidate_alt, state_alt, child_gl, coefficient,
                    site_index, site_start, site_stop, mismatch, False,
                )
                if not ok:
                    stable_product = False
                    break
                work[z1 * n2 + z2, last, last] = val
            if not stable_product:
                break

    if not stable_product:
        for a in range(last):
            for b in range(last):
                val = _site_log(
                    child, block, -1, -1, a, b, candidate_alt, state_alt, child_gl, coefficient,
                    site_index, site_start, site_stop, mismatch, a == b,
                )
                for z in range(layers):
                    work[z, a, b] = val
        for a in range(last):
            val = _site_log(
                child, block, -1, -1, a, last, candidate_alt, state_alt, child_gl, coefficient,
                site_index, site_start, site_stop, mismatch, False,
            )
            if mode == 0:
                work[0, a, last] = val
                work[0, last, a] = val
            elif mode == 1:
                work[0, a, last] = val
                work[1, a, last] = val
                work[1, last, a] = val
            else:
                work[1, a, last] = val
                work[3, a, last] = val
                work[2, last, a] = val
                work[3, last, a] = val
        if mode >= 1:
            for b in range(last):
                val = _site_log(
                    child, block, first_parent, -1, last, b, candidate_alt, state_alt, child_gl, coefficient,
                    site_index, site_start, site_stop, mismatch, False,
                )
                work[0, last, b] = val
                if mode == 2:
                    work[1, last, b] = val
        if mode == 2:
            for a in range(last):
                val = _site_log(
                    child, block, -1, second_parent, a, last, candidate_alt, state_alt, child_gl, coefficient,
                    site_index, site_start, site_stop, mismatch, False,
                )
                work[0, a, last] = val
                work[2, a, last] = val
        for z1 in range(n1):
            f_src = first_parent if (mode >= 1 and z1 == 0) else -1
            for z2 in range(n2):
                s_src = second_parent if (mode == 2 and z2 == 0) else -1
                work[z1 * n2 + z2, last, last] = _site_log(
                    child, block, f_src, s_src, last, last, candidate_alt, state_alt, child_gl, coefficient,
                    site_index, site_start, site_stop, mismatch, False,
                )
    return stable_product


@kernel(overloads=OVERLOADS["read_forward.score_path"], cache=True, nogil=True)
def score_path(
    child,
    first_parent,
    second_parent,
    mode,
    pi,
    candidate_alt,
    stay,
    alpha,
    beta,
    row_arm,
    column_arm,
    pivot,
    excursion,
    branch,
    failure_init,
    failure_enter,
    failure_exit,
    state_alt,
    child_gl,
    coefficient,
    site_index,
    site_start,
    site_stop,
    null_diagonal,
    null_off,
    null_frequency,
    mismatch,
    common_products,
    first_cached_child,
    read_offset,
    read_initial,
    read_reset, read_width, read_operator,
    read_ratio_table,
    class_cache=None,
):
    """The forward log likelihood of one child under one configuration, with its read class carried and 2-state
    parent painting-failure chains on active parental slots."""
    states = state_alt.shape[0]
    bins = site_start.shape[1]
    classes = read_initial.shape[1]
    n1 = 2 if mode >= 1 else 1
    n2 = 2 if mode == 2 else 1
    layers = n1 * n2
    full = np.empty((layers, classes, states, states), dtype=np.float64)
    mix = np.empty((classes, states, states), dtype=np.float64)
    work = np.empty((layers, states, states), dtype=np.float64)
    par_stay = np.empty((states, states), dtype=np.float64)
    scratch = np.empty((states, states), dtype=np.float64)
    prefix = np.empty(states + 1, dtype=np.float64)
    suffix = np.empty(states + 1, dtype=np.float64)
    factor = np.empty(classes, dtype=np.float64)
    column = np.empty(classes, dtype=np.float64)
    moved = np.empty(classes, dtype=np.float64)
    _initial_state(
        full, child, first_parent, second_parent, mode, pi, null_frequency, failure_init, read_initial
    )
    full_log = 0.0
    for block in range(bins):
        if block > 0:
            advance_classes(
                full, read_width[child, block], par_stay, scratch, child, first_parent, second_parent, mode,
                block - 1, pi, stay, alpha, beta, row_arm, column_arm, pivot, excursion, branch, null_diagonal,
                null_off, null_frequency, failure_enter, failure_exit, prefix, suffix,
            )
        stable_product = _bin_products(
            work, child, first_parent, second_parent, mode, block, candidate_alt, state_alt,
            child_gl, coefficient, site_index, site_start, site_stop, mismatch,
            common_products, first_cached_child,
        )
        if classes > 1:
            for z1 in range(n1):
                f_src = first_parent if (mode >= 1 and z1 == 0) else -1
                for z2 in range(n2):
                    s_src = second_parent if (mode == 2 and z2 == 0) else -1
                    carry_bin(
                        full[z1 * n2 + z2], mix, factor, column, child, block, f_src, s_src, candidate_alt,
                        state_alt, child_gl, site_index, site_start, site_stop, read_offset, read_reset,
                        read_width, read_operator, read_ratio_table, class_cache, child - first_cached_child, moved,
                    )
        w_next = read_width[child, block + 1]
        if stable_product:
            increment = _apply_probability_emission(full, work, layers, w_next)
        else:
            increment = _apply_log_emission(full, work, layers, w_next)
        if not np.isfinite(increment):
            return -np.inf
        full_log += increment
    return full_log


def read_arguments(t: ChildTerms) -> tuple:
    """The children's read-state arguments of the chain kernels (ChildTerms' read terms)."""
    return t.read_offset, t.read_initial, t.read_reset, t.read_width, t.read_operator, t.read_ratio
