"""Transmitted-state projection of the candidate-parent source chains (projected quadratic model).

A parent transmits one of its two painted homologues at each bin; which one is a selector that
switches at meiotic crossovers (probability ``selector_switch_probability`` per bin edge). The exact
law of the transmitted founder state couples the ordered-diplotype chain with the selector, an S^4
object for two parents. The projection keeps, per candidate and bin, the transmitted-state marginal
pi (S values), its transmitted ALT probability at each marker conditional on the candidate's own
reads, and between bins a maximum-entropy bridge matching the exact adjacent marginals and the exact
same-state (persistence) flow, so a trio is scored with O(S^2) forward states. The marginals, the flows and
BACKGROUND's conditioned ALT probability come from preparation (PreparedComponent.sources, science.pedigree.
read_sources: the source chain with the painting's read state); the bridges depend on the scoring parameters
and the tie convention and are built here.

Bridge operator per boundary (row = source state, column = destination): T = diag(stay) +
alpha beta^T off the diagonal (+ one pivot row arm and column arm), solved by bisection on the
maximum-entropy root; branch 0 diagonal, 1 all-small, 2 one-large, 3 Hall star.

Bridge construction and checks (PS07):
1. Row and column change flows a, b: negative beyond `64 ε` → invalid; clipped at 0. `row_mass` = π_b(s), or for a
   subnormal source mass the retained diagonal + outgoing flow; `stay = diagonal/row_mass` (1 for zero mass).
2. **Zero row residual** (`row_total == 0.0`): branch 0; invalid if the column total is not
   zero; **the rest of the steps and the post-check are skipped for that boundary** (`continue`). Otherwise invalid when
   `|row − column| > 64 ε·max(row, column)` **and** `> 64 ε`; a, b divided by the row total (b is not renormalised
   separately); **`b_sum = Σ b` non-positive or non-finite → invalid**  and the boundary is skipped.
3. Any load `a_s + b_s > 1 + 64 ε` → invalid.
4. **Hall state:** among states whose load is within `HALL_ULPS·ε·max(1, max load)` (`HALL_ULPS = 64.0`) of the
   maximum, the one with the largest π_b + π_{b+1}; masses within `HUB_MASS_TIE = 2^-20` of that maximum are tied and
   the **lowest state index** wins (the highest under the reversed convention).
5. Hall gaps `gap_a = Σ_{s≠h} a_s − b_h`, `gap_b` likewise (either `< −64 ε` → invalid). **Star branch 3** when
   S = 2, the gap is 0, or both gaps are within `HALL_ULPS·ε` × their larger term.
6. Otherwise q_max = 1/max_s(√a_s + √b_s)². **All-small branch 1** when `H0(q_max) >= −64 ε` and not (max load ≥ 1
   with a positive Hall gap); else **one-large branch 2**: search states for a bracket `H_l(0) >= −64 ε` and
   `H_l(q_max) <= 64 ε`, first pass only states whose L is within `64 ε·max(1, max L)` of the maximum, second pass
   every state, in index order (reversed under the convention); if no state brackets, use q = q_max on branch 1.
7. **Bisection**: at most `min(128, bridge_max_iterations)` halvings of [0, q_max], stopping
   early when the midpoint equals an endpoint; return the endpoint with the smaller |H|, **the lower endpoint when the
   magnitudes are equal** (`abs(lower) <= abs(upper)`; independent of the convention).
   `bridge_postcheck_tolerance` is **not** a root tolerance.
8. β from the root (branch 1: b + u; branch 2: the large state's share from the normalisation). **Fold closure** on
   branch 1 (the q_max endpoint included): when the state of largest L (the first of the step-6 first-pass ties) has
   `1 − q L <= BRIDGE_FOLD_DISCRIMINANT` (√ε), its u comes from the root equation, u = 1/q − 1 − Σ_{s≠c} u_s, not from
   its own small root, which folds at q_max (a root within rounding of q_max moved that u by ~√ε). **pivot** = the
   lowest state whose β is within `HALL_ULPS·ε·|top β|` of the largest (highest under the reversal); β divided by the
   pivot's β; α and row arms from the off fractions.
9. **Post-check** with `post_tolerance = max(8·bridge_postcheck_tolerance, 256 ε)`: rows with zero
   row mass first get `stay = 1`, `alpha = 0`, `column_arm = 0`; a stay or any transition entry **`< −post_tolerance`**
   is invalid; the maximum residual over (reachable rows' |row sum − 1|, |π_b(s)·stay − diagonal flow|, |reproduced
   π_{b+1}(d) − π_{b+1}(d)|) is invalid when **`> post_tolerance`** (equality accepted).
   Any failure raises `ProjectionInvariantError` (an `InvariantError`) with candidate, component, boundary, branch
   and the failing residual, stopping the stage. There is no fallback.

Method: docs/methods/pedigree.md#transmitted-state-projection
"""

from __future__ import annotations

import copyreg
import math
from dataclasses import dataclass

import numpy as np
from numba import prange

from ...contracts.pedigree import PreparedComponent
from ...core.errors import InvariantError
from ...core.kernels import kernel
from ...core.ties import policy
from ..painting.api import background_alt_frequency, state_alt_probabilities
from .kernels.preparation import OVERLOADS
from .numerical_parameters import (
    BRIDGE_BISECTION_LIMIT,
    BRIDGE_FEASIBILITY_ULPS,
    BRIDGE_FOLD_DISCRIMINANT,
    BRIDGE_POST_TOLERANCE_FACTOR,
    BRIDGE_POST_ULPS,
    HALL_ULPS,
    HUB_MASS_TIE,
    INFORMATIVE_GL_SPREAD,
)

# Exact Hall equality of a bridge. Where the equality holds mathematically (all residual flow
# through one state) the computed Hall gap is the rounding of the two differences that form it: <= 2 ULP of their terms
# on TroMau chr3 (5,009 of 147,320 bridges), and 6,923 bridges flipped between exactly 0 and such a rounding value
# under iid 1e-9 noise, switching between the star and the one-large parameterisation (M1/M2 scores moved by up to
# 1.4e-4 / 0.07 nats through the rows of near-unreachable states). A difference within HALL_ULPS ULP of its larger term
# is that equality up to rounding (the same 64 ULP as the feasibility tolerance); genuine gaps move by <= 3e-16 under
# the same noise. The scale is per difference: a gap formed by tiny flows is compared with those flows, not with 1.

# The Hall state among states whose loads tie up to rounding. Such ties are the rule when the residual
# flow is an exchange between two states (both loads equal 1 up to rounding: 1,500-1,900 bridges per TroMau contig);
# the choice then decides only the rows of near-unreachable states (masses far below rounding of the flows), which the
# star sends through the Hall state. In the exact transmitted chain those states leave to, and are entered from, the
# state that holds the mass at the boundary, so the Hall state is the tied state with the largest mass pi_b + pi_b+1
# (masses within HUB_MASS_TIE are tied: then the lowest state), never the first maximum of the rounded loads.


@dataclass(frozen=True)
class Projection:
    """Projected transmission model of one component (C candidates = N samples).

    pi:            float64 [N, B, S] transmitted-state marginal per candidate and bin.
    candidate_alt: float64 [N, M, S] transmitted ALT probability per candidate, marker, state.
    stay, alpha, beta, row_arm, column_arm: float64 [N, B-1, S] bridge operator parts.
    pivot:         int64 [N, B-1] operator pivot state (-1 none); branch int8 [N, B-1].
    excursion:     float64 [N, B-1] weight k of the uniform selector kernel mixed into each bridge,
                   T' = (1 - k) T + k U (switch probability where the parent has no support).
    state_alt:     float64 [S, M] ALT probability of each state at each marker (BACKGROUND last).
    bin_start, bin_stop: int64 [B] marker ranges of the bins.
    available:     bool [N] candidates with source evidence.
    raw_background: float64 [N, B] parent raw BACKGROUND posterior (before transmission_unexplained).
    failure_init:  float64 [N] bin-0 probability of parent painting failure (z_0 = 1).
    failure_enter: float64 [N, B-1] per-edge detachment probability p01 = P(z_{k+1} = 1 | z_k = 0).
    failure_exit:  float64 [N, B-1] per-edge re-attachment probability p10 = P(z_{k+1} = 0 | z_k = 1).
    """

    pi: np.ndarray
    candidate_alt: np.ndarray
    stay: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    row_arm: np.ndarray
    column_arm: np.ndarray
    pivot: np.ndarray
    branch: np.ndarray
    excursion: np.ndarray
    state_alt: np.ndarray
    bin_start: np.ndarray
    bin_stop: np.ndarray
    available: np.ndarray
    raw_background: np.ndarray
    failure_init: np.ndarray
    failure_enter: np.ndarray
    failure_exit: np.ndarray

    @property
    def n_bins(self) -> int:
        return int(self.pi.shape[1])

    @property
    def n_states(self) -> int:
        return int(self.pi.shape[2])


class ProjectionInvariantError(InvariantError):
    """A projected source or maximum-entropy bridge violated its exact invariant."""

    def __init__(
        self,
        message: str,
        sample: int,
        component: int,
        boundary: int,
        branch: int = -1,
        residual: float = np.nan,
        condition: str = "source mass",
    ):
        self.sample, self.component, self.boundary = sample, component, boundary
        self.branch, self.residual, self.condition = branch, residual, condition
        super().__init__(
            f"{message}; sample={sample}, component={component}, boundary={boundary}, "
            f"branch={branch}, residual={residual!r}, condition={condition}"
        )

    def __reduce__(self):
        # Raised in graph workers: unpickle without __init__ (the default calls cls(message), a TypeError).
        return copyreg.__newobj__, (type(self), *self.args), self.__dict__


@kernel(overloads=OVERLOADS["projection._small_diagonal_product"], cache=True, inline="always", nogil=True)
def _small_diagonal_product(q, a, b):
    """Stable small root of the excluded diagonal product x_i y_i."""
    if q <= 0.0 or a <= 0.0 or b <= 0.0:
        return 0.0
    sqrt_a = math.sqrt(a)
    sqrt_b = math.sqrt(b)
    plus = sqrt_a + sqrt_b
    minus = sqrt_a - sqrt_b
    first = max(0.0, 1.0 - q * plus * plus)
    second = max(0.0, 1.0 - q * minus * minus)
    denominator = 1.0 - q * (a + b) + math.sqrt(first * second)
    return 2.0 * q * a * b / denominator if denominator > 0.0 else 0.0


@kernel(overloads=OVERLOADS["projection._branch_function"], cache=True, inline="always", nogil=True)
def _branch_function(q, a, b, large_index):
    total_u = 0.0
    large_u = 0.0
    for state in range(len(a)):
        value = _small_diagonal_product(q, a[state], b[state])
        total_u += value
        if state == large_index:
            large_u = value
    if large_index < 0:
        return q * (1.0 + total_u) - 1.0
    complement_a = 0.0
    complement_b = 0.0
    for state in range(len(a)):
        if state != large_index:
            complement_a += a[state]
            complement_b += b[state]
    # The larger independently accumulated complement keeps tiny positive Hall slack when
    # 1 - a_h - b_h would round to zero.
    base = max(0.0, complement_a - b[large_index], complement_b - a[large_index])
    return base + total_u - 2.0 * large_u


@kernel(overloads=OVERLOADS["projection._bisect_root"], cache=True, nogil=True)
def _bisect_root(a, b, large_index, q_max, max_iterations):
    lower = 0.0
    upper = q_max
    lower_value = _branch_function(lower, a, b, large_index)
    upper_value = _branch_function(upper, a, b, large_index)
    increasing = large_index < 0
    used = 0
    for iteration in range(min(BRIDGE_BISECTION_LIMIT, max_iterations)):
        midpoint = 0.5 * (lower + upper)
        if midpoint == lower or midpoint == upper:
            break
        value = _branch_function(midpoint, a, b, large_index)
        if increasing:
            if value < 0.0:
                lower, lower_value = midpoint, value
            else:
                upper, upper_value = midpoint, value
        else:
            if value > 0.0:
                lower, lower_value = midpoint, value
            else:
                upper, upper_value = midpoint, value
        used = iteration + 1
    if abs(lower_value) <= abs(upper_value):
        return lower, used
    return upper, used


def _bridges(
    pi,
    diagonal_flow,
    outgoing_change_flow,
    incoming_change_flow,
    tolerance,
    max_iterations,
    reverse,
    diagnostics=None,
):
    """Every normalised zero-diagonal maximum-entropy completion (one task per candidate x boundary).

    Among states tied up to rounding (Hall state, bracketing large branch, pivot) the lowest state is taken, or the
    highest under the explicit convention reversal. Hall, root-search and pivot preferences each have a named policy."""
    return _bridges_kernel(
        pi,
        diagonal_flow,
        outgoing_change_flow,
        incoming_change_flow,
        tolerance,
        max_iterations,
        policy("pedigree.bridge.hall", kind="probability", reverse=reverse).reverse,
        diagnostics,
        policy("pedigree.bridge.search", kind="probability", reverse=reverse).reverse,
        policy("pedigree.bridge.pivot", kind="probability", reverse=reverse).reverse,
    )


@kernel(overloads=OVERLOADS["projection._bridges_kernel"], cache=True, parallel=True, nogil=True)
def _bridges_kernel(
    pi,
    diagonal_flow,
    outgoing_change_flow,
    incoming_change_flow,
    tolerance,
    max_iterations,
    reverse,
    diagnostics=None,
    search_reverse=None,
    pivot_reverse=None,
):
    """:func:`_bridges` (the kernel)."""
    search_reverse = reverse if search_reverse is None else search_reverse
    pivot_reverse = reverse if pivot_reverse is None else pivot_reverse
    candidates, bins, states = pi.shape
    boundaries = bins - 1
    stay = np.zeros((candidates, boundaries, states), dtype=np.float64)
    alpha = np.zeros_like(stay)
    beta = np.zeros_like(stay)
    row_arm = np.zeros_like(stay)
    column_arm = np.zeros_like(stay)
    branch = np.zeros((candidates, boundaries), dtype=np.int8)
    operator_pivot = np.full((candidates, boundaries), -1, dtype=np.int64)
    valid = np.ones((candidates, boundaries), dtype=np.bool_)
    epsilon = np.finfo(np.float64).eps
    smallest_normal = np.finfo(np.float64).tiny
    feasibility_tolerance = BRIDGE_FEASIBILITY_ULPS * epsilon
    for task in prange(candidates * boundaries):
        candidate = task // boundaries
        boundary = task % boundaries
        row = np.empty(states, dtype=np.float64)
        column = np.empty(states, dtype=np.float64)
        row_mass = np.empty(states, dtype=np.float64)
        row_total = 0.0
        column_total = 0.0
        for state in range(states):
            source_mass = pi[candidate, boundary, state]
            diagonal_mass = diagonal_flow[candidate, boundary, state]
            row[state] = outgoing_change_flow[candidate, boundary, state]
            column[state] = incoming_change_flow[candidate, boundary, state]
            if row[state] < -feasibility_tolerance or column[state] < -feasibility_tolerance:
                valid[candidate, boundary] = False
                if diagnostics is not None:
                    diagnostics[candidate, boundary, 0] = 1
                    diagnostics[candidate, boundary, 1] = min(row[state], column[state])
            row[state] = max(0.0, row[state])
            column[state] = max(0.0, column[state])
            row_total += row[state]
            column_total += column[state]
            # A subnormal source mass keeps too few bits for flow / mass ratios to sum to one, so
            # such a row is normalised by its own retained outgoing flow.
            row_mass[state] = source_mass if source_mass >= smallest_normal else diagonal_mass + row[state]
            stay[candidate, boundary, state] = diagonal_mass / row_mass[state] if row_mass[state] > 0.0 else 1.0
        # The totals agree algebraically; the row total is the shared residual R.
        if row_total == 0.0:
            if column_total != 0.0:
                valid[candidate, boundary] = False
                if diagnostics is not None:
                    diagnostics[candidate, boundary, 0] = 2
                    diagnostics[candidate, boundary, 1] = column_total
            continue
        total_difference = abs(row_total - column_total)
        if (
            total_difference > feasibility_tolerance * max(row_total, column_total)
            and total_difference > feasibility_tolerance
        ):
            valid[candidate, boundary] = False
            if diagnostics is not None:
                diagnostics[candidate, boundary, 0] = 3
                diagnostics[candidate, boundary, 1] = total_difference
        residual_total = row_total
        a = np.empty(states, dtype=np.float64)
        b = np.empty(states, dtype=np.float64)
        for state in range(states):
            a[state] = row[state] / residual_total
            b[state] = column[state] / residual_total
        b_sum = np.sum(b)
        if b_sum <= 0.0 or not np.isfinite(b_sum):
            valid[candidate, boundary] = False
            if diagnostics is not None:
                diagnostics[candidate, boundary, 0] = 4
                diagnostics[candidate, boundary, 1] = b_sum
            continue
        # b is not renormalised independently (that could erase a positive one-ULP Hall gap).
        hall_index = -1
        max_load = -1.0
        max_l = 0.0
        for state in range(states):
            load = a[state] + b[state]
            if load > 1.0 + feasibility_tolerance:
                valid[candidate, boundary] = False
                if diagnostics is not None:
                    diagnostics[candidate, boundary, 0] = 5
                    diagnostics[candidate, boundary, 1] = load - 1.0
            if load > max_load:
                max_load = load
            root_sum = math.sqrt(a[state]) + math.sqrt(b[state])
            max_l = max(max_l, root_sum * root_sum)
        # The Hall state: among the states whose load is within HALL_ULPS of the maximum (tied up to
        # rounding, e.g. the two states of an exchange), the one with the largest mass across the boundary, then the
        # lowest state (HUB_MASS_TIE).
        load_floor = max_load - HALL_ULPS * epsilon * max(1.0, max_load)
        hub_mass = -1.0
        for state in range(states):
            if a[state] + b[state] >= load_floor:
                hub_mass = max(hub_mass, pi[candidate, boundary, state] + pi[candidate, boundary + 1, state])
        for rank in range(states):
            state = states - 1 - rank if reverse else rank
            if (
                a[state] + b[state] >= load_floor
                and pi[candidate, boundary, state] + pi[candidate, boundary + 1, state] >= hub_mass - HUB_MASS_TIE
            ):
                hall_index = state
                break
        if not valid[candidate, boundary] or max_l <= 0.0:
            continue
        complement_a = 0.0
        complement_b = 0.0
        for state in range(states):
            if state != hall_index:
                complement_a += a[state]
                complement_b += b[state]
        gap_from_a = complement_a - b[hall_index]
        gap_from_b = complement_b - a[hall_index]
        if gap_from_a < -feasibility_tolerance or gap_from_b < -feasibility_tolerance:
            valid[candidate, boundary] = False
            if diagnostics is not None:
                diagnostics[candidate, boundary, 0] = 6
                diagnostics[candidate, boundary, 1] = min(gap_from_a, gap_from_b)
            continue
        hall_gap = max(0.0, gap_from_a, gap_from_b)
        equality = gap_from_a <= HALL_ULPS * epsilon * max(
            complement_a, b[hall_index]
        ) and gap_from_b <= HALL_ULPS * epsilon * max(complement_b, a[hall_index])

        chosen_large = -1
        q = 0.0
        if states == 2 or hall_gap == 0.0 or equality:
            # Exact Hall equality has a unique star support (always for S = 2); gaps within HALL_ULPS of their terms
            # are that equality up to rounding.
            branch[candidate, boundary] = 3
            source_mass = row_mass[hall_index]
            operator_pivot[candidate, boundary] = hall_index
            beta[candidate, boundary, hall_index] = 1.0
            for state in range(states):
                if state == hall_index:
                    continue
                row_arm[candidate, boundary, state] = (
                    residual_total * b[state] / source_mass if source_mass > 0.0 else 0.0
                )
                state_mass = row_mass[state]
                # R a reconstructs this row's outgoing flow; a subnormal row uses the flow itself.
                off_mass = (
                    residual_total * a[state] if pi[candidate, boundary, state] >= smallest_normal else row[state]
                )
                alpha[candidate, boundary, state] = off_mass / state_mass if state_mass > 0.0 else 0.0
        else:
            q_max = 1.0 / max_l
            all_small_at_max = _branch_function(q_max, a, b, -1)
            # A maximum load rounded to one with positive complementary slack is the limiting
            # one-large branch, not the singular all-small endpoint.
            rounded_positive_hall_gap = max_load >= 1.0 and hall_gap > 0.0
            if all_small_at_max >= -feasibility_tolerance and not rounded_positive_hall_gap:
                q, _ = _bisect_root(a, b, -1, q_max, max_iterations)
                branch[candidate, boundary] = 1
            else:
                # Tied maximisers of L first, then every state.
                selected = -1
                for search_pass in range(2):
                    for rank in range(states):
                        state = states - 1 - rank if search_reverse else rank
                        root_sum = math.sqrt(a[state]) + math.sqrt(b[state])
                        state_l = root_sum * root_sum
                        if search_pass == 0 and (max_l - state_l > feasibility_tolerance * max(1.0, max_l)):
                            continue
                        at_zero = _branch_function(0.0, a, b, state)
                        at_max = _branch_function(q_max, a, b, state)
                        if at_zero >= -feasibility_tolerance and at_max <= feasibility_tolerance:
                            selected = state
                            break
                    if selected >= 0:
                        break
                if selected < 0:
                    # No large branch brackets a root: H0(q_max) < 0 is summation drift at the
                    # adjoining all-small endpoint; use that same maximum-entropy endpoint.
                    q = q_max
                    branch[candidate, boundary] = 1
                else:
                    chosen_large = selected
                    q, _ = _bisect_root(a, b, chosen_large, q_max, max_iterations)
                    branch[candidate, boundary] = 2

            u = np.empty(states, dtype=np.float64)
            qstar = np.empty(states, dtype=np.float64)
            for state in range(states):
                u[state] = _small_diagonal_product(q, a[state], b[state])
            if chosen_large < 0:
                # Fold closure of an all-small root (the q_max endpoint included). The state of largest L (ties as
                # in the search) sets q_max = 1/L, where its small root has a square-root fold: its discriminant
                # factor f = 1 - q L carries an absolute rounding error of about eps, so for f <= sqrt(eps) the root
                # keeps under half its bits and a root within rounding of q_max moved u by ~sqrt(eps) (column
                # residual 1e-11 at a depth-1 exchange). There u comes from the root equation H0 = 0 instead,
                # u = 1/q - 1 - (sum of the other u), which is smooth in q; both agree at the exact root.
                for rank in range(states):
                    state = states - 1 - rank if search_reverse else rank
                    root_sum = math.sqrt(a[state]) + math.sqrt(b[state])
                    if max_l - root_sum * root_sum <= feasibility_tolerance * max(1.0, max_l):
                        if 1.0 - q * (root_sum * root_sum) <= BRIDGE_FOLD_DISCRIMINANT:
                            others = 0.0
                            for other in range(states):
                                if other != state:
                                    others += u[other]
                            u[state] = max(0.0, 1.0 / q - 1.0 - others)
                        break
            for state in range(states):
                qstar[state] = b[state] + u[state]
            small_total = 0.0
            if chosen_large >= 0:
                for state in range(states):
                    if state != chosen_large:
                        small_total += qstar[state]
                for state in range(states):
                    if state == chosen_large:
                        beta[candidate, boundary, state] = max(0.0, 1.0 - q * small_total)
                    else:
                        beta[candidate, boundary, state] = q * qstar[state]
            else:
                for state in range(states):
                    beta[candidate, boundary, state] = qstar[state]
            # The pivot: the lowest state whose beta is within HALL_ULPS of the largest.
            top_beta = beta[candidate, boundary, 0]
            for state in range(1, states):
                top_beta = max(top_beta, beta[candidate, boundary, state])
            pivot = 0
            for rank in range(states):
                state = states - 1 - rank if pivot_reverse else rank
                if beta[candidate, boundary, state] >= top_beta - HALL_ULPS * epsilon * abs(top_beta):
                    pivot = state
                    break
            pivot_value = beta[candidate, boundary, pivot]
            if pivot_value <= 0.0 or not np.isfinite(pivot_value):
                valid[candidate, boundary] = False
                if diagnostics is not None:
                    diagnostics[candidate, boundary, 0] = 7
                    diagnostics[candidate, boundary, 1] = pivot_value
                continue
            operator_pivot[candidate, boundary] = pivot
            beta[candidate, boundary] /= pivot_value
            for source in range(states):
                source_mass = row_mass[source]
                off_fraction = row[source] / source_mass if source_mass > 0.0 else 0.0
                if source == pivot and pivot == chosen_large:
                    denominator = small_total
                    if denominator <= 0.0:
                        if off_fraction > feasibility_tolerance:
                            valid[candidate, boundary] = False
                            if diagnostics is not None:
                                diagnostics[candidate, boundary, 0] = 11
                                diagnostics[candidate, boundary, 1] = off_fraction
                        continue
                    for destination in range(states):
                        if destination != source:
                            row_arm[candidate, boundary, destination] = off_fraction * qstar[destination] / denominator
                    continue
                denominator = 0.0
                for destination in range(states):
                    if destination != source:
                        denominator += beta[candidate, boundary, destination]
                if denominator <= 0.0:
                    if off_fraction > feasibility_tolerance:
                        valid[candidate, boundary] = False
                        if diagnostics is not None:
                            diagnostics[candidate, boundary, 0] = 11
                            diagnostics[candidate, boundary, 1] = off_fraction
                    continue
                if source == pivot:
                    for destination in range(states):
                        if destination != source:
                            row_arm[candidate, boundary, destination] = (
                                off_fraction * beta[candidate, boundary, destination] / denominator
                            )
                else:
                    alpha[candidate, boundary, source] = off_fraction / denominator

        # Original-scale check: reachable rows are stochastic, the adjacent marginal and the
        # diagonal joint flow are reproduced, unreachable rows are canonical identity rows.
        post_tolerance = max(BRIDGE_POST_TOLERANCE_FACTOR * tolerance, BRIDGE_POST_ULPS * epsilon)
        h = operator_pivot[candidate, boundary]
        maximum_residual = 0.0
        for source in range(states):
            source_mass = pi[candidate, boundary, source]
            if row_mass[source] == 0.0:
                stay[candidate, boundary, source] = 1.0
                alpha[candidate, boundary, source] = 0.0
                column_arm[candidate, boundary, source] = 0.0
            row_probability = stay[candidate, boundary, source]
            if row_probability < -post_tolerance:
                valid[candidate, boundary] = False
                if diagnostics is not None:
                    diagnostics[candidate, boundary, 0] = 8
                    diagnostics[candidate, boundary, 1] = row_probability
            for destination in range(states):
                if source != destination:
                    row_probability += alpha[candidate, boundary, source] * beta[candidate, boundary, destination]
                    if source == h:
                        row_probability += row_arm[candidate, boundary, destination]
                    if destination == h:
                        row_probability += column_arm[candidate, boundary, source]
            if row_mass[source] > 0.0:
                maximum_residual = max(maximum_residual, abs(row_probability - 1.0))
            maximum_residual = max(
                maximum_residual,
                abs(source_mass * stay[candidate, boundary, source] - diagonal_flow[candidate, boundary, source]),
            )
        for destination in range(states):
            observed = pi[candidate, boundary, destination] * stay[candidate, boundary, destination]
            for source in range(states):
                if source == destination:
                    continue
                probability = alpha[candidate, boundary, source] * beta[candidate, boundary, destination]
                if source == h:
                    probability += row_arm[candidate, boundary, destination]
                if destination == h:
                    probability += column_arm[candidate, boundary, source]
                if probability < -post_tolerance:
                    valid[candidate, boundary] = False
                    if diagnostics is not None:
                        diagnostics[candidate, boundary, 0] = 9
                        diagnostics[candidate, boundary, 1] = probability
                observed += pi[candidate, boundary, source] * probability
            maximum_residual = max(maximum_residual, abs(observed - pi[candidate, boundary + 1, destination]))
        if maximum_residual > post_tolerance:
            valid[candidate, boundary] = False
            if diagnostics is not None:
                diagnostics[candidate, boundary, 0] = 10
                diagnostics[candidate, boundary, 1] = maximum_residual
    return stay, alpha, beta, row_arm, column_arm, branch, operator_pivot, valid


def informative_marker_counts(
    gl: np.ndarray, observed: np.ndarray, bin_start: np.ndarray, bin_stop: np.ndarray
) -> np.ndarray:
    """int64 [N, B]: observed informative markers (GL spread > INFORMATIVE_GL_SPREAD) per bin."""
    informative = observed & (np.ptp(gl, axis=2) > INFORMATIVE_GL_SPREAD)
    cumulative = np.zeros((gl.shape[0], gl.shape[1] + 1), dtype=np.int64)
    np.cumsum(informative, axis=1, out=cumulative[:, 1:])
    return cumulative[:, bin_stop] - cumulative[:, bin_start]


def marker_state_alt(named_alleles: np.ndarray, background: np.ndarray | None = None) -> np.ndarray:
    """float64 [S, M]: ALT probability of each state at each marker: a class's call, or the frequency of the markers'
    calls where it is uncalled (painting.states.background_alt_frequency); BACKGROUND (last) its own law,
    ``background`` float64 [M] (the painting's PaintingStates.background_frequency at the markers: the cohort ALT
    frequency), or the frequency of the markers' calls when None."""
    fill = background_alt_frequency(named_alleles)
    state_alt = np.empty((named_alleles.shape[0] + 1, named_alleles.shape[1]), dtype=np.float64)
    state_alt[:-1] = state_alt_probabilities(named_alleles, fill)
    state_alt[-1] = fill if background is None else np.asarray(background, dtype=np.float64)
    return state_alt


def failure_joint(selector: np.ndarray, rate: float, length: float) -> tuple:
    """The painting-failure process F (science.shared.parameters: entry ``rate`` per Morgan, mean ``length`` Morgans)
    on the selector's Haldane distances d_b = -log(1 - 2 tau_b) / 2, as a stationary two-state chain's edge joint
    (P(off, off), P(off, on), P(on, off), P(on, on)) [B-1] and its stationary share p = lam / (lam + mu):
    z_b = 1 - exp(-(lam + mu) d_b), entry p z_b, exit (1 - p) z_b."""
    lam, mu = float(rate), 1.0 / float(length)
    p = lam / (lam + mu)
    tau = np.minimum(np.asarray(selector, dtype=np.float64), 0.5)
    with np.errstate(divide="ignore"):  # a half-switch edge (tau = 1/2) is infinitely long: z = 1, the stationary law
        distance = -0.5 * np.log1p(-2.0 * tau)
    z = np.clip(-np.expm1(-(lam + mu) * distance), 0.0, 1.0)
    return chain_joint(p, p * z, (1.0 - p) * z)


def parent_failure_chain(
    raw_background: np.ndarray, selector: np.ndarray, rate: float, length: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-candidate 2-state parent painting-failure chain (z in {0: parent bridge, 1: detached null}):
    (failure_init [N], failure_enter [N, B-1], failure_exit [N, B-1]).

    Exact 2-state Markov projection of Z_k = F_k v B_k for two independent indicator chains on the selector's Haldane
    distances d_b = -log(1 - 2 tau_b) / 2:
      - F_k: stationary continuous-time failure process (``rate`` per Morgan, mean ``length`` Morgans), with
        pf = rate / (rate + 1/length), mx = 1 - exp(-(rate + 1/length) d_b), p01_base = pf * mx,
        p10_base = (1 - pf) * mx.
      - B_k ~ Bern(q_k) from each candidate's raw BACKGROUND posterior g_k = raw_background[p, k] in [0, 1] via
        q_k = g_k / (1 + g_k) in [0, 1/2], mixing the maximally coupled zero-distance transition (weight 1 - mx) with
        an independent draw Bern(q_{k+1}) (weight mx):
          q_enter_0 = max(0, q_{k+1} - q_k) / (1 - q_k),   q_exit_0 = max(0, q_k - q_{k+1}) / q_k,
          q_enter_eff = mx * q_{k+1} + (1 - mx) * q_enter_0,
          q_exit_eff  = mx * (1 - q_{k+1}) + (1 - mx) * q_exit_0.
    The projected chain Z = F v B has exact marginals P(Z_k = 1) = pf + (1 - pf) * q_k at every bin:
      - bin 0:         pf0 = pf + (1 - pf) * q_0
      - edge k -> k+1: p01 = p01_base + (1 - p01_base) * q_enter_eff
                       p10 = (1 - pf) * (p01_base * (1 - q_k) * (1 - q_enter_eff) + q_k * q_exit_eff) / P(Z_k = 1)
                       (with continuous limit mx * (1 - q_{k+1}) when P(Z_k = 1) == 0).
    Strictly stochastic (probabilities in [0, 1]), subdivision-invariant, time-reversible under chromosome mirror,
    threshold-free, and 0/1 equivariant."""
    lam = float(rate)
    mean_len = float(length)
    if not (math.isfinite(lam) and lam >= 0.0 and math.isfinite(mean_len) and mean_len > 0.0):
        raise InvariantError(
            f"parent failure parameters require finite rate >= 0 and length > 0 (got {rate!r}, {length!r})"
        )
    raw_bg = np.clip(np.asarray(raw_background, dtype=np.float64), 0.0, 1.0)
    rl = lam * mean_len
    pf = 1.0 if math.isinf(rl) else rl / (1.0 + rl)
    q = raw_bg / (1.0 + raw_bg)
    failure_init = np.ascontiguousarray(np.clip(pf + (1.0 - pf) * q[:, 0], 0.0, 1.0), dtype=np.float64)
    tau = np.minimum(np.asarray(selector, dtype=np.float64), 0.5)
    with np.errstate(divide="ignore", over="ignore"):  # tau = 1/2 -> distance = inf -> mx = 1
        distance = -0.5 * np.log1p(-2.0 * tau)
        exponent = np.where(distance > 0.0, (1.0 + rl) * (distance / mean_len), 0.0)
    mx = np.clip(-np.expm1(-exponent), 0.0, 1.0)
    p01_base = pf * mx
    q_prev = q[:, :-1]
    q_next = q[:, 1:]
    # 1 - q_prev >= 0.5 always since q_prev <= 0.5; guard q_prev == 0 cleanly without zero-division warnings.
    q_enter_0 = np.where(q_next > q_prev, (q_next - q_prev) / np.maximum(1.0 - q_prev, 1e-15), 0.0)
    q_exit_0 = np.where(q_prev > q_next, (q_prev - q_next) / np.where(q_prev > 0.0, q_prev, 1.0), 0.0)
    q_enter_eff = mx[None, :] * q_next + (1.0 - mx[None, :]) * q_enter_0
    q_exit_eff = mx[None, :] * (1.0 - q_next) + (1.0 - mx[None, :]) * q_exit_0
    failure_enter = np.ascontiguousarray(
        np.clip(p01_base[None, :] + (1.0 - p01_base[None, :]) * q_enter_eff, 0.0, 1.0), dtype=np.float64
    )
    p_z1_prev = pf + (1.0 - pf) * q_prev
    p10_num = (1.0 - pf) * (p01_base[None, :] * (1.0 - q_prev) * (1.0 - q_enter_eff) + q_prev * q_exit_eff)
    # Continuous limit as pf -> 0+ at q_prev == 0 is mx * (1 - q_next).
    failure_exit = np.ascontiguousarray(
        np.clip(
            np.where(p_z1_prev > 0.0, p10_num / np.where(p_z1_prev > 0.0, p_z1_prev, 1.0), mx[None, :] * (1.0 - q_next)),
            0.0,
            1.0,
        ),
        dtype=np.float64,
    )
    return failure_init, failure_enter, failure_exit


def chain_joint(share: float, entry: np.ndarray, exit_: np.ndarray) -> tuple:
    """(P(off, off), P(off, on), P(on, off), P(on, on)) per edge of a stationary two-state chain with share ``share``
    and per-edge entry and exit probabilities ((1 - share) entry = share exit)."""
    entry, exit_ = np.asarray(entry, dtype=np.float64), np.asarray(exit_, dtype=np.float64)
    share = float(share)
    return (1.0 - share) * (1.0 - entry), (1.0 - share) * entry, share * exit_, share * (1.0 - exit_), share


def either_joint(first: tuple, second: tuple) -> tuple:
    """The edge joint and share of 'either process on' for two independent indicator chains: every event is a sum of
    positive products of the two chains' events (no differences of masses near one, so rare switches keep their
    relative precision); share 1 - (1 - p1)(1 - p2)."""
    off_off = on_on = off_on = on_off = 0.0
    for x, a in enumerate(first[:4]):          # 0 off-off, 1 off-on, 2 on-off, 3 on-on
        for y, b in enumerate(second[:4]):
            before = x >= 2 or y >= 2
            after = x in (1, 3) or y in (1, 3)
            product = a * b
            if before and after:
                on_on = on_on + product
            elif before:
                on_off = on_off + product
            elif after:
                off_on = off_on + product
            else:
                off_off = off_off + product
    share = first[4] + second[4] - first[4] * second[4]
    return off_off, off_on, on_off, on_on, share


def transmission_unexplained(
    pi: np.ndarray, diagonal: np.ndarray, outgoing: np.ndarray, incoming: np.ndarray, background_alt: np.ndarray,
    background_law: np.ndarray, bin_sizes: np.ndarray, joint: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The transmitted laws (pi [N, B, S], flows [N, B-1, S], BACKGROUND's ALT [N, M]) with an independent,
    stationary unexplained-stretch indicator mixed in: while it is on, the copy a parent transmits is an unexplained
    copy, the transmitted state BACKGROUND with its law ``background_law`` [M] (the cohort's) in place of the
    candidate's read-conditioned one. ``joint`` = (off-off, off-on, on-off, on-on) [B-1] and the share p, the
    indicator's edge joint and stationary share
    (failure_joint, chain_joint, either_joint); p = off-on + on-on its share.

    With k = off-off, e = off-on, l = on-off, u = on-on and pi_b, pi_b+1 the parent's marginals at the edge's bins,
    the observed state's law and adjacent flows are exactly (s != BG unless stated):
        pi'(s) = (1 - p) pi(s) + p [s = BG]
        d'(s)  = k d(s) + [s = BG] (u + e pi_b(BG) + l pi_b+1(BG))
        o'(s)  = k o(s) + e pi_b(s),      o'(BG) = k o(BG) + l sum_{s != BG} pi_b+1(s)
        i'(s)  = k i(s) + l pi_b+1(s),    i'(BG) = k i(BG) + e sum_{s != BG} pi_b(s)
    (d' + o' = pi'_b and d' + i' = pi'_b+1 because the indicator is stationary, e = l), and BACKGROUND's transmitted
    ALT at a marker of bin b is ((1 - p) pi_b(BG) q + p q_cohort) / pi'_b(BG). The projection's bridges are built
    from these laws as from any, so a stretch the child does not share with a candidate costs the process's entry and
    staying, not each site's mismatch."""
    # the founder masses are summed, not taken as 1 - pi(BG): a source concentrated on BACKGROUND keeps founder mass
    # far below the resolution of that difference, and the BACKGROUND cross-flows must match the founders' exactly
    # (the bridge's Hall loads are relative to the flows' total)
    keep, enter, leave, stay = (np.asarray(x, dtype=np.float64)[None, :, None] for x in joint[:4])
    p = float(joint[4])
    if p == 0.0:  # no unexplained stretch: the parent's own laws, unchanged
        return pi.copy(), diagonal.copy(), outgoing.copy(), incoming.copy(), background_alt.copy()
    background = pi.shape[2] - 1
    before, after = pi[:, :-1], pi[:, 1:]
    new_diagonal = keep * diagonal
    new_outgoing = keep * outgoing + enter * before
    new_incoming = keep * incoming + leave * after
    bg_before, bg_after = before[..., background], after[..., background]
    k, e, l, u = keep[..., 0], enter[..., 0], leave[..., 0], stay[..., 0]
    new_diagonal[..., background] += u + e * bg_before + l * bg_after
    new_outgoing[..., background] = k * outgoing[..., background] + l * after[..., :background].sum(axis=-1)
    new_incoming[..., background] = k * incoming[..., background] + e * before[..., :background].sum(axis=-1)
    new_pi = (1.0 - p) * pi
    new_pi[..., background] += p
    marker_bin = np.repeat(np.arange(len(bin_sizes)), np.asarray(bin_sizes, dtype=np.int64))
    parent_weight = (1.0 - p) * pi[:, marker_bin, background]
    new_alt = (parent_weight * background_alt + p * np.asarray(background_law, dtype=np.float64)[None, :]) / (
        parent_weight + p
    )
    return new_pi, new_diagonal, new_outgoing, new_incoming, new_alt


def project(
    component: PreparedComponent,
    *,
    source_gap_support_sites: int,
    bridge_tolerance: float,
    bridge_max_iterations: int,
    reverse: bool,
    failure_rate: float,
    failure_length: float,
) -> Projection:
    """Projected model of one component from its prepared source laws (PreparedComponent.sources), with the
    unexplained-stretch processes mixed into every candidate's transmitted law (transmission_unexplained): the
    painting-failure process F (``failure_rate``, ``failure_length``) and the painting's own estimated panel-error
    chain of this component (PreparedComponent.panel_error_share, panel_error_edges), either one on."""
    laws = component.sources
    candidates, bins, states = laws.pi.shape
    bin_stop = np.cumsum(component.bin_sizes).astype(np.int64)
    bin_start = bin_stop - component.bin_sizes
    # BACKGROUND's law is the painting's (the unexplained copy's cohort law), as in the source chains (prepare)
    state_alt = marker_state_alt(component.named_alleles, component.background_frequency)
    gl, observed = component.genotype_likelihoods, component.observed
    selector = np.broadcast_to(component.selector_switch_probability, (candidates, bins - 1)).copy()
    excursion = np.zeros((candidates, bins - 1), dtype=np.float64)
    if source_gap_support_sites > 0 and bins > 1:
        # A parent bin without informative markers carries only the painter's interpolation (its copying
        # process): such bridges take the meiotic
        # switch probability k as a uniform excursion weight, scaled by 1 - min(1, n / N) for the smaller
        # adjacent count n.
        per_bin = informative_marker_counts(gl, observed, bin_start, bin_stop)
        adjacent = np.minimum(per_bin[:, :-1], per_bin[:, 1:])
        excursion = selector * (1.0 - np.minimum(1.0, adjacent / source_gap_support_sites))
    # Named classes transmit their panel allele (BACKGROUND's frequency where uncalled), never conditioned;
    # BACKGROUND's probability is conditioned on the candidate's own reads in preparation.
    # the transmitted laws with the painting-failure process (new writable arrays; the stored ones are read-only views)
    joint = failure_joint(component.selector_switch_probability, failure_rate, failure_length)
    if component.panel_error_edges is not None:
        edges = np.asarray(component.panel_error_edges, dtype=np.float64)
        joint = either_joint(joint, chain_joint(float(component.panel_error_share), edges[:, 0], edges[:, 1]))
    pi, diagonal_flow, outgoing, incoming, background_alt = transmission_unexplained(
        np.asarray(laws.pi, dtype=np.float64), np.asarray(laws.diagonal_flow, dtype=np.float64),
        np.asarray(laws.outgoing_flow, dtype=np.float64), np.asarray(laws.incoming_flow, dtype=np.float64),
        np.asarray(laws.background_alt, dtype=np.float64), state_alt[-1], component.bin_sizes, joint,
    )
    candidate_alt = np.empty((candidates, component.informative_markers, states), dtype=np.float64)
    candidate_alt[:] = state_alt.T[None]
    candidate_alt[:, :, -1] = background_alt
    diagnostics = np.full((candidates, bins - 1, 2), np.nan)
    stay, alpha, beta, row_arm, column_arm, branch, pivot, valid = _bridges(
        pi,
        diagonal_flow,
        outgoing,
        incoming,
        float(bridge_tolerance),
        int(bridge_max_iterations),
        reverse,
        diagnostics=diagnostics,
    )
    if np.any(~valid):
        sample, boundary = map(int, np.argwhere(~valid)[0])
        code, residual = diagnostics[sample, boundary]
        condition = {
            1: "negative flow",
            2: "zero row with nonzero column",
            3: "flow totals",
            4: "column total",
            5: "Hall load",
            6: "Hall gap",
            7: "pivot",
            11: "missing off-state support",
            8: "negative stay",
            9: "negative transition",
            10: "postcheck",
        }.get(code, "Hall feasibility")
        raise ProjectionInvariantError(
            "persistence-constrained projected bridge did not converge",
            sample,
            component.component_index,
            boundary,
            int(branch[sample, boundary]),
            float(residual),
            condition,
        )
    raw_background = np.ascontiguousarray(laws.pi[:, :, -1], dtype=np.float64)
    failure_init, failure_enter, failure_exit = parent_failure_chain(
        raw_background, component.selector_switch_probability, failure_rate, failure_length
    )
    return Projection(
        pi,
        candidate_alt,
        stay,
        alpha,
        beta,
        row_arm,
        column_arm,
        pivot,
        branch,
        np.ascontiguousarray(excursion),
        state_alt,
        bin_start,
        bin_stop,
        laws.available,
        raw_background,
        failure_init,
        failure_enter,
        failure_exit,
    )
