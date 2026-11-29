"""Joint likelihood of scheduled homologues under an ordered parent-offspring direction.

One child homologue is a meiotic copy of the parent's two; the other three homologues
are founder mosaics. Minimum-switch homologue alignments are averaged at each boundary.
Unknown painted labels suppress the bin's copy emission. Components have independent phase.
The probability that two truly copied homologues' painted classes differ is, per bin and state,
m = min(1/2, max(m_floor, v_child + v_parent)) (ADVICE2 11.1): the union bound on either painted label being wrong,
from the reference painting's per-track label errors v, never below the 4.20 constant m_floor and never above 1/2.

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
    Rescale each bin and accumulate log mass to avoid chromosome-length underflow.
    """
    output = np.zeros(len(dyads))
    for dyad in prange(len(dyads)):
        child = dyads[dyad, 0]
        parent = dyads[dyad, 1]
        joint_log_likelihood = 0.0
        mass = np.zeros((2, 2))
        next_mass = np.zeros((2, 2))
        for component in range(len(component_bin_start)):
            component_first_bin = component_bin_start[component]
            if component_first_bin == component_bin_stop[component]:
                continue
            informative = known_labels[child, component_first_bin] and known_labels[parent, component_first_bin]
            normalization = 0.0
            for child_homologue in range(2):
                for parent_homologue in range(2):
                    emission = 1.0
                    if informative:
                        mismatch = min(0.5, max(mismatch_probability,
                                                homologue_error[child, component_first_bin, child_homologue]
                                                + homologue_error[parent, component_first_bin, parent_homologue]))
                        emission = (
                            1.0 - mismatch
                            if local_classes[child, component_first_bin, child_homologue]
                            == local_classes[parent, component_first_bin, parent_homologue]
                            else mismatch
                        )
                    mass[child_homologue, parent_homologue] = 0.25 * emission
                    normalization += mass[child_homologue, parent_homologue]
            if normalization <= 0.0:
                joint_log_likelihood = -np.inf
                break
            for child_homologue in range(2):
                for parent_homologue in range(2):
                    mass[child_homologue, parent_homologue] /= normalization
            joint_log_likelihood += math.log(normalization)
            # A mosaic changes uniformly to one of T - 1 other trajectories: this is derived,
            # not a separately fitted junction probability. T = 1 permits no changes.
            alternative_trajectory_weight = 1.0 / max(1, trajectory_count[component] - 1)
            for boundary in range(component_bin_stop[component] - component_first_bin - 1):
                left_bin = component_first_bin + boundary
                right_bin = left_bin + 1
                switch_probability = min(
                    0.5,
                    max(
                        TRANSMISSION_SWITCH_FLOOR,
                        selector_switch_probability[component_switch_start[component] + boundary],
                    ),
                )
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
                joint_log_likelihood += parent_minimum_changes * math.log(
                    switch_probability * alternative_trajectory_weight
                ) + (2 - parent_minimum_changes) * math.log(1.0 - switch_probability)
                informative = known_labels[child, right_bin] and known_labels[parent, right_bin]
                next_mass[:, :] = 0.0
                for child_crossed in range(2):
                    if (
                        child_straight_changes if child_crossed == 0 else child_crossed_changes
                    ) != child_minimum_changes:
                        continue
                    for child_homologue in range(2):
                        next_child_homologue = child_homologue ^ child_crossed
                        child_alignment_weight = 1.0 / child_alignment_count
                        # The child homologue left unexplained by transmission is a founder mosaic.
                        other_child_homologue_changed = (
                            scheduled_trajectories[child, left_bin, 1 - child_homologue]
                            != scheduled_trajectories[child, right_bin, 1 - next_child_homologue]
                        )
                        child_alignment_weight *= (
                            switch_probability * alternative_trajectory_weight
                            if other_child_homologue_changed
                            else 1.0 - switch_probability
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
                                    weight = (
                                        child_alignment_weight
                                        * (switch_probability if selector_switch == 1 else 1.0 - switch_probability)
                                        / parent_alignment_count
                                    )
                                    emission = 1.0
                                    if informative:
                                        mismatch = min(0.5, max(mismatch_probability,
                                                                homologue_error[child, right_bin, next_child_homologue]
                                                                + homologue_error[parent, right_bin, next_parent_homologue]))
                                        emission = (
                                            1.0 - mismatch
                                            if local_classes[child, right_bin, next_child_homologue]
                                            == local_classes[parent, right_bin, next_parent_homologue]
                                            else mismatch
                                        )
                                    next_mass[next_child_homologue, next_parent_homologue] += (
                                        path_mass * weight * emission
                                    )
                normalization = next_mass[0, 0] + next_mass[0, 1] + next_mass[1, 0] + next_mass[1, 1]
                if normalization <= 0.0:
                    joint_log_likelihood = -np.inf
                    break
                for child_homologue in range(2):
                    for parent_homologue in range(2):
                        mass[child_homologue, parent_homologue] = (
                            next_mass[child_homologue, parent_homologue] / normalization
                        )
                joint_log_likelihood += math.log(normalization)
            if not np.isfinite(joint_log_likelihood):
                break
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
    on ONE component (science.pedigree.transmission._log_likelihood, same arithmetic; ``floor`` m_floor and
    ``errors`` float64 [N, B, 2] the homologue label errors)."""
    bins = trajectories.shape[1]
    output = np.zeros((len(dyads), n_blocks))
    alternative = 1.0 / max(1, trajectory_count - 1)
    for d in prange(len(dyads)):
        child = dyads[d, 0]
        parent = dyads[d, 1]
        mass = np.zeros((2, 2))
        nxt = np.zeros((2, 2))
        informative = known[child, 0] and known[parent, 0]
        normalization = 0.0
        for ch in range(2):
            for ph in range(2):
                emission = 1.0
                if informative:
                    mismatch = min(0.5, max(floor, errors[child, 0, ch] + errors[parent, 0, ph]))
                    emission = 1.0 - mismatch if classes[child, 0, ch] == classes[parent, 0, ph] else mismatch
                mass[ch, ph] = 0.25 * emission
                normalization += mass[ch, ph]
        if normalization <= 0.0:
            for later in range(block_of_bin[0], n_blocks):
                output[d, later] = -np.inf
            continue
        for ch in range(2):
            for ph in range(2):
                mass[ch, ph] /= normalization
        output[d, block_of_bin[0]] += math.log(normalization)
        for boundary in range(bins - 1):
            left = boundary
            right = boundary + 1
            target = block_of_bin[right]
            sp = min(0.5, max(TRANSMISSION_SWITCH_FLOOR, switch[boundary]))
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
            increment = p_min * math.log(sp * alternative) + (2 - p_min) * math.log(1.0 - sp)
            informative = known[child, right] and known[parent, right]
            nxt[:, :] = 0.0
            for c_cross in range(2):
                if (c_straight if c_cross == 0 else c_crossed) != c_min:
                    continue
                for ch in range(2):
                    n_ch = ch ^ c_cross
                    c_weight = 1.0 / c_count
                    changed = trajectories[child, left, 1 - ch] != trajectories[child, right, 1 - n_ch]
                    c_weight *= sp * alternative if changed else 1.0 - sp
                    for p_cross in range(2):
                        if (p_straight if p_cross == 0 else p_crossed) != p_min:
                            continue
                        for ph in range(2):
                            path = mass[ch, ph]
                            if path == 0.0:
                                continue
                            for s in range(2):
                                n_ph = (ph ^ s) ^ p_cross
                                weight = c_weight * (sp if s == 1 else 1.0 - sp) / p_count
                                emission = 1.0
                                if informative:
                                    mismatch = min(0.5, max(floor, errors[child, right, n_ch] + errors[parent, right, n_ph]))
                                    emission = 1.0 - mismatch if classes[child, right, n_ch] == classes[parent, right, n_ph] else mismatch
                                nxt[n_ch, n_ph] += path * weight * emission
            normalization = nxt[0, 0] + nxt[0, 1] + nxt[1, 0] + nxt[1, 1]
            if normalization <= 0.0:
                for later in range(target, n_blocks):
                    output[d, later] = -np.inf
                break
            for ch in range(2):
                for ph in range(2):
                    mass[ch, ph] = nxt[ch, ph] / normalization
            output[d, target] += increment + math.log(normalization)
    return output
