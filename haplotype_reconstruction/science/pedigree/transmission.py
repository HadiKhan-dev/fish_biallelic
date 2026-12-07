"""Joint likelihood of scheduled homologues under an ordered parent-offspring direction.

One child homologue is a meiotic copy of the parent's two; the other three homologues
are founder mosaics. Minimum-switch homologue alignments are averaged at each boundary.
Unknown painted labels suppress the bin's copy emission. Components have independent phase.
The probability that two truly copied homologues' painted classes differ is, per bin and state,
m = min(1/2, max(m_floor, v_child + v_parent)) (ADVICE2 11.1): the union bound on either painted label being wrong,
from the label posterior's probability v that each released label is wrong (prepare.posterior_labels, 4.36),
never below the run's floor m_floor and never above 1/2.

The forward sum keeps one scale per child homologue (release 4.35). The four states are (child homologue, parental
selector); the two child homologues exchange mass only where the child's minimum-switch alignment is ambiguous, so
they are two chains that do not communicate over long stretches. A forward pass that rescales the four masses together
at every bin drops the chain that falls more than about 745 nats (the smallest float64) behind the other, and cannot
recover it when that chain explains the rest of the component better: releases up to 4.34 returned totals thousands of
nats too low on such units, sometimes below the probability of one of their own paths. Each chain's two selector
masses are therefore normalised on their own and the chain's log mass is carried beside them; the chains are brought
to a common scale only at an ambiguous alignment, where they mix (a chain more than the float64 range behind
contributes nothing there, and that is exact to rounding: it receives the leading chain's mass). The total is the
log-sum of the two chains. The sum is exact and the model unchanged; the arithmetic stays in linear space, at the cost
of the 4.34 pass.

Method: docs/methods/pedigree.md#finite-continuous-direction
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...core.kernels import kernel
from .junctions import ComponentSchedule
from .kernels.block_scores import OVERLOADS
from .numerical_parameters import TRANSMISSION_SWITCH_FLOOR


@kernel(overloads=OVERLOADS["transmission._log_likelihood"], cache=True, parallel=True, nogil=True)
def _log_likelihood(
    dyads,
    scheduled_trajectories,
    local_classes,
    known_labels,
    component_bin_start,
    component_bin_stop,
    selector_switch_probability,
    component_switch_start,
    trajectory_count,
    mismatch_probability,
    homologue_error,
):
    """float64 [D] log joint likelihoods (nats), dyads int64 [D, 2] = (child, parent).

    scheduled_trajectories int64 [N, B, 2] index component trajectories; local_classes
    int64 [N, B, 2] are their bin-local classes; known_labels bool [N, B] requires
    both painted labels. component_bin_start/stop int64 [K] delimit components;
    selector_switch_probability float64 [sum(B_k - 1)] and component_switch_start
    int64 [K] delimit selector probabilities; trajectory_count int64 [K] is T.
    mismatch_probability is the floor m_floor of the bin mismatch probability; homologue_error float64 [N, B, 2]
    the probability that each scheduled homologue's painted label is wrong (ComponentSchedule.homologue_error).

    Four states (child homologue, parental selector) suffice. Time O(dyads x bins),
    constant workspace per dyad, independent of T once schedules are constructed.
    Each child homologue's two selector masses are normalised on their own, with the chain's log mass beside them:
    the two child homologues do not exchange mass between ambiguous alignments, and a jointly rescaled pass loses the
    one that lags by more than the float64 range although it may lead later (module docstring).
    """
    output = np.zeros(len(dyads))
    # Boundary terms, the same for every dyad: the selector switch, the mosaic stay and change, and their logs.
    boundaries = len(selector_switch_probability)
    selector = np.empty(boundaries)
    stay = np.empty(boundaries)
    change = np.empty(boundaries)
    log_stay = np.empty(boundaries)
    log_change = np.empty(boundaries)
    for component in range(len(component_bin_start)):
        # A mosaic changes uniformly to one of T - 1 other trajectories: this is derived,
        # not a separately fitted junction probability. T = 1 permits no changes.
        alternative_trajectory_weight = 1.0 / max(1, trajectory_count[component] - 1)
        for boundary in range(component_bin_stop[component] - component_bin_start[component] - 1):
            index = component_switch_start[component] + boundary
            switch_probability = min(0.5, max(TRANSMISSION_SWITCH_FLOOR, selector_switch_probability[index]))
            selector[index] = switch_probability
            stay[index] = 1.0 - switch_probability
            change[index] = switch_probability * alternative_trajectory_weight
            log_stay[index] = math.log(1.0 - switch_probability)
            log_change[index] = math.log(switch_probability * alternative_trajectory_weight)
    for dyad in prange(len(dyads)):
        child = dyads[dyad, 0]
        parent = dyads[dyad, 1]
        joint_log_likelihood = 0.0
        mass = np.zeros((2, 2))        # [child homologue, parental selector]; each child homologue's row sums to one
        next_mass = np.zeros((2, 2))
        emission = np.ones((2, 2))
        chain = np.zeros(2)            # log mass of each child homologue's chain
        for component in range(len(component_bin_start)):
            component_first_bin = component_bin_start[component]
            if component_first_bin == component_bin_stop[component]:
                continue
            informative = known_labels[child, component_first_bin] and known_labels[parent, component_first_bin]
            for child_homologue in range(2):
                total = 0.0
                for parent_homologue in range(2):
                    value = 1.0
                    if informative:
                        mismatch = min(0.5, max(mismatch_probability,
                                                homologue_error[child, component_first_bin, child_homologue]
                                                + homologue_error[parent, component_first_bin, parent_homologue]))
                        value = (
                            1.0 - mismatch
                            if local_classes[child, component_first_bin, child_homologue]
                            == local_classes[parent, component_first_bin, parent_homologue]
                            else mismatch
                        )
                    mass[child_homologue, parent_homologue] = 0.25 * value
                    total += 0.25 * value
                if total > 0.0:
                    mass[child_homologue, 0] /= total
                    mass[child_homologue, 1] /= total
                    chain[child_homologue] = math.log(total)
                else:
                    chain[child_homologue] = -np.inf
            for boundary in range(component_bin_stop[component] - component_first_bin - 1):
                left_bin = component_first_bin + boundary
                right_bin = left_bin + 1
                index = component_switch_start[component] + boundary
                child_left_first, child_left_second = (
                    scheduled_trajectories[child, left_bin, 0],
                    scheduled_trajectories[child, left_bin, 1],
                )
                child_right_first, child_right_second = (
                    scheduled_trajectories[child, right_bin, 0],
                    scheduled_trajectories[child, right_bin, 1],
                )
                child_straight_changes = int(child_left_first != child_right_first) + int(
                    child_left_second != child_right_second
                )
                child_crossed_changes = int(child_left_first != child_right_second) + int(
                    child_left_second != child_right_first
                )
                child_minimum_changes = min(child_straight_changes, child_crossed_changes)
                child_alignment_count = int(child_straight_changes == child_minimum_changes) + int(
                    child_crossed_changes == child_minimum_changes
                )
                parent_left_first, parent_left_second = (
                    scheduled_trajectories[parent, left_bin, 0],
                    scheduled_trajectories[parent, left_bin, 1],
                )
                parent_right_first, parent_right_second = (
                    scheduled_trajectories[parent, right_bin, 0],
                    scheduled_trajectories[parent, right_bin, 1],
                )
                parent_straight_changes = int(parent_left_first != parent_right_first) + int(
                    parent_left_second != parent_right_second
                )
                parent_crossed_changes = int(parent_left_first != parent_right_second) + int(
                    parent_left_second != parent_right_first
                )
                parent_minimum_changes = min(parent_straight_changes, parent_crossed_changes)
                parent_alignment_count = int(parent_straight_changes == parent_minimum_changes) + int(
                    parent_crossed_changes == parent_minimum_changes
                )
                # Both parental homologues follow the founder-mosaic law.
                joint_log_likelihood += (parent_minimum_changes * log_change[index]
                                         + (2 - parent_minimum_changes) * log_stay[index])
                informative = known_labels[child, right_bin] and known_labels[parent, right_bin]
                # The copy emission of each (child homologue, parental homologue) at the right bin.
                for child_homologue in range(2):
                    for parent_homologue in range(2):
                        value = 1.0
                        if informative:
                            mismatch = min(0.5, max(mismatch_probability,
                                                    homologue_error[child, right_bin, child_homologue]
                                                    + homologue_error[parent, right_bin, parent_homologue]))
                            value = (
                                1.0 - mismatch
                                if local_classes[child, right_bin, child_homologue]
                                == local_classes[parent, right_bin, parent_homologue]
                                else mismatch
                            )
                        emission[child_homologue, parent_homologue] = value
                if child_alignment_count == 2:
                    # An ambiguous alignment mixes the two chains: bring them to one scale first. A chain more than
                    # the float64 range behind becomes zero here and takes the other chain's mass in this step.
                    common = max(chain[0], chain[1])
                    for child_homologue in range(2):
                        if chain[child_homologue] != common:
                            factor = math.exp(chain[child_homologue] - common)
                            mass[child_homologue, 0] *= factor
                            mass[child_homologue, 1] *= factor
                            chain[child_homologue] = common
                elif child_straight_changes != child_minimum_changes:
                    # The one admissible alignment is the crossed one: each chain continues as the other homologue.
                    carried = chain[0]
                    chain[0] = chain[1]
                    chain[1] = carried
                next_mass[:, :] = 0.0
                for child_crossed in range(2):
                    if (
                        child_straight_changes if child_crossed == 0 else child_crossed_changes
                    ) != child_minimum_changes:
                        continue
                    for child_homologue in range(2):
                        next_child_homologue = child_homologue ^ child_crossed
                        # The child homologue left unexplained by transmission is a founder mosaic.
                        other_child_homologue_changed = (
                            scheduled_trajectories[child, left_bin, 1 - child_homologue]
                            != scheduled_trajectories[child, right_bin, 1 - next_child_homologue]
                        )
                        child_weight = (change[index] if other_child_homologue_changed else stay[index]) / (
                            child_alignment_count * parent_alignment_count
                        )
                        for parent_crossed in range(2):
                            if (
                                parent_straight_changes if parent_crossed == 0 else parent_crossed_changes
                            ) != parent_minimum_changes:
                                continue
                            for parent_homologue in range(2):
                                path_mass = mass[child_homologue, parent_homologue]
                                if path_mass == 0.0:
                                    continue
                                # Step the meiotic selector, then compare the copied local classes.
                                for selector_switch in range(2):
                                    next_parent_homologue = (parent_homologue ^ selector_switch) ^ parent_crossed
                                    next_mass[next_child_homologue, next_parent_homologue] += (
                                        path_mass
                                        * child_weight
                                        * (selector[index] if selector_switch == 1 else stay[index])
                                        * emission[next_child_homologue, next_parent_homologue]
                                    )
                for child_homologue in range(2):
                    total = next_mass[child_homologue, 0] + next_mass[child_homologue, 1]
                    if total > 0.0:
                        mass[child_homologue, 0] = next_mass[child_homologue, 0] / total
                        mass[child_homologue, 1] = next_mass[child_homologue, 1] / total
                        chain[child_homologue] += math.log(total)
                    else:
                        mass[child_homologue, 0] = 0.0
                        mass[child_homologue, 1] = 0.0
                        chain[child_homologue] = -np.inf
                if chain[0] == -np.inf and chain[1] == -np.inf:
                    break
            # The component's mass: the log-sum of its two chains.
            largest = max(chain[0], chain[1])
            if largest == -np.inf:
                joint_log_likelihood = -np.inf
                break
            joint_log_likelihood += largest + math.log1p(math.exp(min(chain[0], chain[1]) - largest))
        output[dyad] = joint_log_likelihood
    return output


def log_likelihood(
    dyads: np.ndarray,
    components: list[ComponentSchedule],
    thetas: list[np.ndarray],
    mismatch_probability: float,
) -> np.ndarray:
    """float64 [D] joint transmission log likelihoods over independent chromosome components."""
    if not components:
        return np.zeros(len(dyads))
    sizes = np.asarray([part.pairs.shape[1] for part in components], dtype=np.int64)
    bin_stop = np.cumsum(sizes)
    bin_start = bin_stop - sizes
    theta_sizes = np.asarray([len(value) for value in thetas], dtype=np.int64)
    theta_start = np.cumsum(theta_sizes) - theta_sizes
    return _log_likelihood(
        np.ascontiguousarray(dyads, dtype=np.int64),
        np.ascontiguousarray(np.concatenate([part.pairs for part in components], axis=1), dtype=np.int64),
        np.ascontiguousarray(np.concatenate([part.classes for part in components], axis=1), dtype=np.int64),
        np.ascontiguousarray(np.concatenate([part.known for part in components], axis=1)),
        bin_start,
        bin_stop,
        np.ascontiguousarray(np.concatenate(thetas), dtype=np.float64),
        theta_start,
        np.asarray([part.n_trajectories for part in components], dtype=np.int64),
        float(mismatch_probability),
        np.ascontiguousarray(np.concatenate([homologue_errors(part) for part in components], axis=1), dtype=np.float64),
    )


def homologue_errors(schedule: ComponentSchedule) -> np.ndarray:
    """float64 [N, B, 2] the schedule's homologue label errors (zeros when it carries none: allowance at its floor)."""
    if schedule.homologue_error is None:
        return np.zeros(schedule.classes.shape, dtype=np.float64)
    return np.asarray(schedule.homologue_error, dtype=np.float64)


@kernel(overloads=OVERLOADS["transmission.blocks"], cache=True, parallel=True, nogil=True)
def blocks(dyads, trajectories, classes, known, switch, trajectory_count, floor, errors, block_of_bin, n_blocks):
    """float64 [D, blocks]: per-block sums of the joint transmission log likelihood of ordered dyads (child, parent)
    on ONE component (science.pedigree.transmission._log_likelihood, same model and the same sum with one scale per
    child homologue; ``floor`` m_floor and ``errors`` float64 [N, B, 2] the homologue label errors). A block receives
    the growth of the log total mass over its bins (and its bins' parental mosaic terms), so the blocks of a dyad sum
    to its component total."""
    bins = trajectories.shape[1]
    output = np.zeros((len(dyads), n_blocks))
    alternative = 1.0 / max(1, trajectory_count - 1)
    # Boundary terms, the same for every dyad.
    boundaries = max(0, bins - 1)
    selector = np.empty(boundaries)
    stay = np.empty(boundaries)
    change = np.empty(boundaries)
    log_stay = np.empty(boundaries)
    log_change = np.empty(boundaries)
    for boundary in range(boundaries):
        sp = min(0.5, max(TRANSMISSION_SWITCH_FLOOR, switch[boundary]))
        selector[boundary] = sp
        stay[boundary] = 1.0 - sp
        change[boundary] = sp * alternative
        log_stay[boundary] = math.log(1.0 - sp)
        log_change[boundary] = math.log(sp * alternative)
    for d in prange(len(dyads)):
        child = dyads[d, 0]
        parent = dyads[d, 1]
        mass = np.zeros((2, 2))        # [child homologue, parental selector]; each child homologue's row sums to one
        nxt = np.zeros((2, 2))
        em = np.ones((2, 2))
        chain = np.zeros(2)            # log mass of each child homologue's chain
        informative = known[child, 0] and known[parent, 0]
        for ch in range(2):
            total = 0.0
            for ph in range(2):
                value = 1.0
                if informative:
                    mismatch = min(0.5, max(floor, errors[child, 0, ch] + errors[parent, 0, ph]))
                    value = 1.0 - mismatch if classes[child, 0, ch] == classes[parent, 0, ph] else mismatch
                mass[ch, ph] = 0.25 * value
                total += 0.25 * value
            if total > 0.0:
                mass[ch, 0] /= total
                mass[ch, 1] /= total
                chain[ch] = math.log(total)
            else:
                chain[ch] = -np.inf
        largest = max(chain[0], chain[1])
        if largest == -np.inf:
            for later in range(block_of_bin[0], n_blocks):
                output[d, later] = -np.inf
            continue
        previous_total = largest + math.log1p(math.exp(min(chain[0], chain[1]) - largest))
        output[d, block_of_bin[0]] += previous_total
        for boundary in range(bins - 1):
            left = boundary
            right = boundary + 1
            target = block_of_bin[right]
            cl1, cl2 = trajectories[child, left, 0], trajectories[child, left, 1]
            cr1, cr2 = trajectories[child, right, 0], trajectories[child, right, 1]
            c_straight = int(cl1 != cr1) + int(cl2 != cr2)
            c_crossed = int(cl1 != cr2) + int(cl2 != cr1)
            c_min = min(c_straight, c_crossed)
            c_count = int(c_straight == c_min) + int(c_crossed == c_min)
            pl1, pl2 = trajectories[parent, left, 0], trajectories[parent, left, 1]
            pr1, pr2 = trajectories[parent, right, 0], trajectories[parent, right, 1]
            p_straight = int(pl1 != pr1) + int(pl2 != pr2)
            p_crossed = int(pl1 != pr2) + int(pl2 != pr1)
            p_min = min(p_straight, p_crossed)
            p_count = int(p_straight == p_min) + int(p_crossed == p_min)
            output[d, target] += p_min * log_change[boundary] + (2 - p_min) * log_stay[boundary]
            informative = known[child, right] and known[parent, right]
            for ch in range(2):
                for ph in range(2):
                    value = 1.0
                    if informative:
                        mismatch = min(0.5, max(floor, errors[child, right, ch] + errors[parent, right, ph]))
                        value = 1.0 - mismatch if classes[child, right, ch] == classes[parent, right, ph] else mismatch
                    em[ch, ph] = value
            if c_count == 2:
                # An ambiguous alignment mixes the two chains: one scale first (transmission._log_likelihood).
                common = max(chain[0], chain[1])
                for ch in range(2):
                    if chain[ch] != common:
                        factor = math.exp(chain[ch] - common)
                        mass[ch, 0] *= factor
                        mass[ch, 1] *= factor
                        chain[ch] = common
            elif c_straight != c_min:
                carried = chain[0]
                chain[0] = chain[1]
                chain[1] = carried
            nxt[:, :] = 0.0
            for c_cross in range(2):
                if (c_straight if c_cross == 0 else c_crossed) != c_min:
                    continue
                for ch in range(2):
                    n_ch = ch ^ c_cross
                    changed = trajectories[child, left, 1 - ch] != trajectories[child, right, 1 - n_ch]
                    c_weight = (change[boundary] if changed else stay[boundary]) / (c_count * p_count)
                    for p_cross in range(2):
                        if (p_straight if p_cross == 0 else p_crossed) != p_min:
                            continue
                        for ph in range(2):
                            path = mass[ch, ph]
                            if path == 0.0:
                                continue
                            for s in range(2):
                                n_ph = (ph ^ s) ^ p_cross
                                nxt[n_ch, n_ph] += (path * c_weight * (selector[boundary] if s == 1 else stay[boundary])
                                                    * em[n_ch, n_ph])
            for ch in range(2):
                total = nxt[ch, 0] + nxt[ch, 1]
                if total > 0.0:
                    mass[ch, 0] = nxt[ch, 0] / total
                    mass[ch, 1] = nxt[ch, 1] / total
                    chain[ch] += math.log(total)
                else:
                    mass[ch, 0] = 0.0
                    mass[ch, 1] = 0.0
                    chain[ch] = -np.inf
            largest = max(chain[0], chain[1])
            if largest == -np.inf:
                for later in range(target, n_blocks):
                    output[d, later] = -np.inf
                break
            # The growth of the log total mass goes to the block of its bins: taken where the block ends.
            if right == bins - 1 or block_of_bin[right + 1] != target:
                total_log = largest + math.log1p(math.exp(min(chain[0], chain[1]) - largest))
                output[d, target] += total_log - previous_total
                previous_total = total_log
    return output
