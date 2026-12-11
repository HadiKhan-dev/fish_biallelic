"""Reusable block geometry for a one-sided bound on the 2-state PRESERVE_BG M1 HMM.

Each block uses a shared founder emission envelope (exact on z=1, relaxed on uncertain z=0 alleles) and a transition
envelope covering every member of a painted-word class (bridge TV/mass, re-attachment pi bounds, and parent-failure
p01/p10 intervals). Taking the smaller bound from the two aligned block partitions preserves validity. Length eight
is a workspace choice, never a biological threshold: uncertified scores are evaluated exactly.

Method: docs/methods/pedigree.md#candidate-panel
"""

import hashlib
from dataclasses import dataclass

import numpy as np

from ...core.errors import InvariantError
from . import certificates as kernel
from .numerical_parameters import SELECTIVE_BOUND_ULPS, SELECTIVE_UPPER_STATE_FACTOR, SELECTIVE_UPPER_ULPS
from .workspace_parameters import SELECTIVE_BOUND_GROUP_BINS


@dataclass
class Block:
    first: int
    stop: int
    which: np.ndarray
    refs: np.ndarray
    tv: np.ndarray
    mass: np.ndarray
    reference_mass: np.ndarray
    pi_lo: np.ndarray
    pi_hi: np.ndarray
    pi_tv: np.ndarray
    pi_mass: np.ndarray
    pi_reference_mass: np.ndarray
    p01_min: np.ndarray
    p01_max: np.ndarray
    p10_min: np.ndarray
    p10_max: np.ndarray


class Geometry:
    def __init__(self, component, projection, candidates, claim_threads):
        p = projection
        n = len(p.available)
        self.partitions = []
        self.all_unavailable = not np.any(p.available & candidates)
        if self.all_unavailable:
            return
        claim_threads()
        dense = kernel.dense_bridges(p.stay, p.alpha, p.beta, p.row_arm, p.column_arm, p.pivot, p.branch, p.excursion)
        masses = dense.sum(-1)
        normal = np.divide(dense, masses[:, :, :, None], out=np.zeros_like(dense), where=masses[:, :, :, None] > 0)
        del dense
        pi_masses = p.pi.sum(-1)
        pi_normal = np.divide(
            p.pi, pi_masses[:, :, None], out=np.zeros_like(p.pi), where=pi_masses[:, :, None] > 0
        )
        labels = np.sort(component.state_classes, axis=2)
        keys = [
            hashlib.sha256(component.genotype_likelihoods[i].tobytes() + component.observed[i].tobytes()).digest()
            for i in range(n)
        ]
        # A group's reference is its member with the smallest key, the lowest sample index among equal keys (min()'s
        # first minimum over members in ascending order): one rank per sample orders both.
        by_key = sorted(range(n), key=lambda q: (keys[q], q))
        rank = np.empty(n, np.int64)
        rank[by_key] = np.arange(n)
        by_key = np.asarray(by_key, np.int64)
        parents = np.flatnonzero(candidates & p.available)
        edges = list(range(0, p.n_bins, SELECTIVE_BOUND_GROUP_BINS)) + [p.n_bins]
        eps = np.finfo(float).eps
        for bounds in (edges, sorted({p.n_bins - e for e in edges})):
            blocks = []
            for first, stop in zip(bounds[:-1], bounds[1:], strict=True):
                word = np.ascontiguousarray(labels[:, first:stop]).reshape(n, -1)
                _, inverse = np.unique(word[parents], axis=0, return_inverse=True)
                inverse = inverse.reshape(-1)
                which = np.full(n, -1, np.int64)
                which[parents] = inverse
                groups = int(inverse.max() + 1)
                lowest = np.full(groups, n, np.int64)
                np.minimum.at(lowest, inverse, rank[parents])
                refs = by_key[lowest]
                width = stop - first
                tv = np.zeros((groups, width, p.n_states))
                mass = np.ones_like(tv)
                reference = np.ones_like(tv)
                pi_lo = np.zeros((groups, width, p.n_states))
                pi_hi = np.ones((groups, width, p.n_states))
                pi_tv = np.zeros((groups, width))
                pi_mass = np.ones((groups, width))
                pi_reference = np.ones((groups, width))
                p01_min = np.zeros((groups, width))
                p01_max = np.zeros((groups, width))
                p10_min = np.ones((groups, width))
                p10_max = np.ones((groups, width))
                j = max(first, 1)
                target = slice(j - first, width)
                source = slice(j - 1, stop - 1)
                dest = slice(j, stop)
                # Compute every parent's distance to its group's reference in one array operation, then group maxima.
                distance = 0.5 * np.abs(normal[parents, source] - normal[refs[inverse], source]).sum(-1)
                order = np.argsort(inverse, kind="stable")
                starts = np.searchsorted(inverse[order], np.arange(groups))
                held = masses[refs, source]
                raw_tv = np.nextafter(
                    np.maximum.reduceat(distance[order], starts, axis=0) + SELECTIVE_BOUND_ULPS * eps,
                    np.inf,
                )
                tv[:, target] = np.where(held > 0, raw_tv, np.inf)
                mass[:, target] = np.nextafter(
                    np.maximum.reduceat(masses[parents, source][order], starts, axis=0)
                    * (1 + SELECTIVE_BOUND_ULPS * eps),
                    np.inf,
                )
                reference[:, target] = np.where(held > 0, held, 1.0)

                # Re-attachment pi bounds at destination bin b = k + 1.
                pi_dest = p.pi[parents, dest][order]
                pi_lo[:, target] = np.maximum(
                    0.0, np.nextafter(np.minimum.reduceat(pi_dest, starts, axis=0), -np.inf)
                )
                pi_hi[:, target] = np.minimum(
                    1.0, np.nextafter(np.maximum.reduceat(pi_dest, starts, axis=0), np.inf)
                )
                pi_dist = 0.5 * np.abs(pi_normal[parents, dest] - pi_normal[refs[inverse], dest]).sum(-1)
                pi_held = pi_masses[refs, dest]
                raw_pi_tv = np.nextafter(
                    np.maximum.reduceat(pi_dist[order], starts, axis=0) + SELECTIVE_BOUND_ULPS * eps,
                    np.inf,
                )
                pi_tv[:, target] = np.where(pi_held > 0, raw_pi_tv, np.inf)
                pi_mass[:, target] = np.nextafter(
                    np.maximum.reduceat(pi_masses[parents, dest][order], starts, axis=0)
                    * (1 + SELECTIVE_BOUND_ULPS * eps),
                    np.inf,
                )
                pi_reference[:, target] = np.where(pi_held > 0, pi_held, 1.0)

                # Parent painting-failure transition probability intervals across boundary k = b - 1.
                enter_src = p.failure_enter[parents, source][order]
                exit_src = p.failure_exit[parents, source][order]
                p01_min[:, target] = np.maximum(
                    0.0, np.nextafter(np.minimum.reduceat(enter_src, starts, axis=0), -np.inf)
                )
                p01_max[:, target] = np.minimum(
                    1.0, np.nextafter(np.maximum.reduceat(enter_src, starts, axis=0), np.inf)
                )
                p10_min[:, target] = np.maximum(
                    0.0, np.nextafter(np.minimum.reduceat(exit_src, starts, axis=0), -np.inf)
                )
                p10_max[:, target] = np.minimum(
                    1.0, np.nextafter(np.maximum.reduceat(exit_src, starts, axis=0), np.inf)
                )

                blocks.append(
                    Block(
                        first, stop, which, refs, tv, mass, reference,
                        pi_lo, pi_hi, pi_tv, pi_mass, pi_reference,
                        p01_min, p01_max, p10_min, p10_max,
                    )
                )
            self.partitions.append(blocks)

    def upper(self, p, t, children, zero, claim_threads):
        if t.n_classes != 1:
            raise InvariantError("Geometry.upper supports scalar (n_classes == 1) chains only")
        if self.all_unavailable:
            return np.broadcast_to(zero[children, None], (len(children), len(p.available))).copy()
        claim_threads()
        common = kernel.global_common_logs(
            children, p.state_alt, t.gl, t.coefficient, t.site_index, t.site_start, t.site_stop, t.mismatch
        )
        claim_threads()
        scaled, scales = kernel.scale_common(common)
        del common
        init_mass = (1.0 - p.failure_init) * np.sum(p.pi[:, 0], axis=1) + p.failure_init
        answers = []
        for partition in self.partitions:
            upper = np.zeros((len(children), len(p.available)))
            for b in partition:
                claim_threads()
                values = kernel.block_upper(
                    children,
                    b.first,
                    b.stop,
                    b.refs,
                    b.tv,
                    b.mass,
                    b.reference_mass,
                    b.pi_lo,
                    b.pi_hi,
                    b.pi_tv,
                    b.pi_mass,
                    b.pi_reference_mass,
                    b.p01_min,
                    b.p01_max,
                    b.p10_min,
                    b.p10_max,
                    t.null_diagonal,
                    t.null_off,
                    t.null_frequency,
                    p.pi,
                    p.stay,
                    p.alpha,
                    p.beta,
                    p.row_arm,
                    p.column_arm,
                    p.pivot,
                    p.branch,
                    p.excursion,
                    scaled,
                    scales,
                )
                active = np.flatnonzero(b.which >= 0)
                upper[:, active] += values[:, b.which[active]]
            with np.errstate(divide="ignore", invalid="ignore"):
                upper += np.log(init_mass)[None]
                pad = (
                    SELECTIVE_UPPER_ULPS
                    * np.finfo(float).eps
                    * (t.gl.shape[1] + SELECTIVE_UPPER_STATE_FACTOR * p.n_bins * p.n_states)
                    * np.maximum(1, np.abs(upper))
                )
                upper += pad
            upper[~np.isfinite(upper)] = np.inf
            upper[:, ~p.available] = zero[children, None]
            answers.append(upper)
        return np.minimum(*answers)
