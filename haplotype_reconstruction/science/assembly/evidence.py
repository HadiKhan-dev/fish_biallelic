"""Build the exact founder-visible evidence used throughout assembly.

Owns masking, the centred observation view, and float32 casting (U01).
Memory allocation/attachment and record decoding belong to the stage adapter.
Method: docs/methods/assembly.md#evidence.

Assembly scores the CENTRED view of each observed cell: L~(g) = [(1 - eps) (K_d L)(g) + eps B] / B, with raw
background B = sum_g q(g) L(g). This is the mixed likelihood of the observation model (science.shared.observation;
eps the run's outlier rate before the
calibration barrier, q the site's cohort genotype frequencies) divided by the cohort likelihood. A genotype law p then
scores log sum_g p(g) L~(g), the log Bayes factor against a random member of the cohort (science.shared.emissions); a
cell without evidence (unobserved, excluded or outside the kept sites) is exactly 1 at every genotype and scores 0.

Read sharing (docs/methods/assembly.md#read-sharing). The objectives that read the scoring view (the joins, the count
step, founder refinement, the diplotype and site exchanges) score a sample's sites as independent observations. Reads
span sites, and what neighbouring sites share is which homologue their reads sampled: a heterozygote covered by one
homologue's reads looks homozygous at every site of the stretch and is charged the heterozygote's penalty again at
each. The scoring view therefore removes the repeated part symmetrically in both chromosome directions. At an objective
site j of a sample (a kept site with a called prepared row, where the sample's likelihoods are informative) that looks
homozygous (max(L(0), L(2)) > L(1)) with L(1) > 0,

    log L'(1) = log L(1) + phi_j (log max(L(0), L(2)) - log L(1)),

where phi_j = 0.5 * (p_left + p_right) is the bidirectional average of the sample's single-homologue stay probabilities
under its library's fitted three-class read chain (science.shared.reads: reads of both homologues, of homologue 1 only,
of homologue 2 only):

- p_left equals phi_left[j] when the sample's previous informative kept site also looks homozygous (else 0), where
  phi_left[j] is the mean of the forward stay probabilities s_1, s_2 (diagonal entries of the chain operators composed
  from the previous active objective site to j, clipped to [0, 1]; 0 at the sample's first active objective site).
- p_right equals phi_right[j] when the sample's next informative kept site also looks homozygous (else 0), where
  phi_right[j] is the mean of the Bayes-reversed stay probabilities law[j, h] * s_h / law[next, h] from the next active
  objective site back to j (clipped to [0, 1]; falling back to the forward stay probability across the gap when site
  marginal class laws are omitted; 0 at the sample's last active objective site).

Only the heterozygote of the RAW triple moves: L(0) and L(2) are unchanged there, and the corrected triple is centred
as above on its own background (with the outlier mixture and the allele misread), so the centred homozygote values of a
corrected cell fall where its heterozygote rises.

Two memories run along a sample over the whole contig: the chain operator restarts at each active objective site and
composes over every site between consecutive active objective sites, while the homozygous-look gate inspects the
sample's immediately adjacent informative kept cells (objective site or not). Both phi_left and phi_right are 0 for a
sample that bypasses the read state (deep at every site) or has at most one active objective site: their cells are the
uncorrected ones bit for bit. They are not 0 where no read is shared: a class then persists only by chance and s_h is
the site's class law of h, so a library without read sharing (the same chain at survival zero) is corrected by that
mass. The rule is exact chromosome-mirror and REF/ALT symmetric and adds no declared constant. The NEUTRAL view is
never corrected: level planning and the linker read it. A view with no corrected cell is the centred view itself
(``corrected`` False), and the objectives that read it keep the shared path divisor
(science.assembly.parameters.path_strength).
"""

from __future__ import annotations

from ..shared.observation import misread_unordered
from .parameters import stay_correction_weight

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numba import prange
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, LikelihoodView
from haplotype_reconstruction.contracts.observations import PairArray, dense_observed
from haplotype_reconstruction.contracts.roles import freeze_record_arrays
from haplotype_reconstruction.core.immutable import declare_immutable
from haplotype_reconstruction.core.kernels import kernel, ro_view


def _bind_wrapper(wrapper: Any, dispatcher: Any) -> None:
    """Expose live dispatcher inspection attributes on a read-only-view Python wrapper."""
    wrapper.kernel_declaration = dispatcher.kernel_declaration
    wrapper.overloads = dispatcher.overloads
    wrapper.signatures = dispatcher.overloads.keys()
    wrapper.py_func = dispatcher.py_func


@kernel(
    overloads="f64[3]:ro, b[2]:ro, b[1]:ro, f32[3]:ro, f64*2, f32[3]*2, b[2], b",
    parallel=True,
    cache=True,
    nogil=True,
)
def _fill_views_kernel(likelihoods, observed, kept, cohort, epsilon, allele_misread, neutral, scoring, seen, write_neutral):
    """Write the float32 centred views (computed in float64 per the module docstring) and observed & kept in one
    pass over the cells; cohort float32[N, L, 2] the leave-one-out homozygote frequencies, epsilon the outlier rate.
    When ``write_neutral`` is False, ``neutral`` aliases ``scoring`` so each cell is written once."""
    samples, sites, _ = likelihoods.shape
    keep = 1.0 - epsilon
    for sample in prange(samples):
        for site in range(sites):
            used = observed[sample, site] and kept[site]
            seen[sample, site] = used
            if not used:
                for genotype in range(3):
                    scoring[sample, site, genotype] = np.float32(1.0)
                    if write_neutral:
                        neutral[sample, site, genotype] = np.float32(1.0)
                continue
            l0 = likelihoods[sample, site, 0]
            l1 = likelihoods[sample, site, 1]
            l2 = likelihoods[sample, site, 2]
            l_sum = (l0 + l1) + l2
            if not (l_sum > 0.0):
                seen[sample, site] = False
                for genotype in range(3):
                    scoring[sample, site, genotype] = np.float32(1.0)
                    if write_neutral:
                        neutral[sample, site, genotype] = np.float32(1.0)
                continue
            q0, q2 = np.float64(cohort[sample, site, 0]), np.float64(cohort[sample, site, 1])
            q1 = (1.0 - q0) - q2
            if q1 < 0.0:
                q1 = 0.0
            # Smooth relative background floor (D05-06c): eliminates 0+ blow-up vs ==0 jump while leaving
            # normal cells (background ~ 0.1 * l_sum) invariant within float32 precision.
            background = (q0 * l0 + q1 * l1 + q2 * l2) + 1e-12 * l_sum
            retained = misread_unordered(l0, l1, l2, allele_misread)
            for genotype in range(3):
                value = np.float32(keep * retained[genotype] / background + epsilon)
                scoring[sample, site, genotype] = value
                if write_neutral:
                    neutral[sample, site, genotype] = value


def _fill_views(likelihoods, observed, kept, cohort, epsilon, allele_misread, neutral, scoring, seen):
    """Write float32 centred views and observed & kept via zero-copy read-only views on inputs."""
    write_neutral = not np.shares_memory(neutral, scoring)
    kept_b = kept if (isinstance(kept, np.ndarray) and kept.dtype == np.bool_ and kept.flags.c_contiguous) else np.ascontiguousarray(kept, dtype=np.bool_)
    return _fill_views_kernel(
        ro_view(likelihoods), ro_view(observed), ro_view(kept_b), ro_view(cohort),
        epsilon, allele_misread, neutral, scoring, seen, write_neutral,
    )


_bind_wrapper(_fill_views, _fill_views_kernel)


@kernel(
    overloads="f64[3]:ro, b[2]:ro, b[1]:ro, f32[3]:ro, f64*2, f32[3]*2, b",
    parallel=True,
    cache=True,
    nogil=True,
)
def _fill_views_borrowed_kernel(likelihoods, observed, kept, cohort, epsilon, allele_misread, neutral, scoring, write_neutral):
    """Fill float32 neutral and scoring without writing an [N, L] bool mask, returning per-sample counts of
    observed & kept cells falsified by non-positive background so the caller materializes a copy only
    when needed. When ``write_neutral`` is False, ``neutral`` aliases ``scoring`` so each cell is written once."""
    samples, sites, _ = likelihoods.shape
    keep = 1.0 - epsilon
    falsified = np.zeros(samples, dtype=np.int64)
    for sample in prange(samples):
        dropped = 0
        for site in range(sites):
            if not (observed[sample, site] and kept[site]):
                for genotype in range(3):
                    scoring[sample, site, genotype] = np.float32(1.0)
                    if write_neutral:
                        neutral[sample, site, genotype] = np.float32(1.0)
                continue
            l0 = likelihoods[sample, site, 0]
            l1 = likelihoods[sample, site, 1]
            l2 = likelihoods[sample, site, 2]
            l_sum = (l0 + l1) + l2
            if not (l_sum > 0.0):
                dropped += 1
                for genotype in range(3):
                    scoring[sample, site, genotype] = np.float32(1.0)
                    if write_neutral:
                        neutral[sample, site, genotype] = np.float32(1.0)
                continue
            q0, q2 = np.float64(cohort[sample, site, 0]), np.float64(cohort[sample, site, 1])
            q1 = (1.0 - q0) - q2
            if q1 < 0.0:
                q1 = 0.0
            background = (q0 * l0 + q1 * l1 + q2 * l2) + 1e-12 * l_sum
            retained = misread_unordered(l0, l1, l2, allele_misread)
            for genotype in range(3):
                value = np.float32(keep * retained[genotype] / background + epsilon)
                scoring[sample, site, genotype] = value
                if write_neutral:
                    neutral[sample, site, genotype] = value
        falsified[sample] = dropped
    return falsified


def _fill_views_borrowed(likelihoods, observed, kept, cohort, epsilon, allele_misread, neutral, scoring):
    """Fill float32 views without writing a mask via zero-copy read-only views on inputs."""
    write_neutral = not np.shares_memory(neutral, scoring)
    kept_b = kept if (isinstance(kept, np.ndarray) and kept.dtype == np.bool_ and kept.flags.c_contiguous) else np.ascontiguousarray(kept, dtype=np.bool_)
    return _fill_views_borrowed_kernel(
        ro_view(likelihoods), ro_view(observed), ro_view(kept_b), ro_view(cohort),
        epsilon, allele_misread, neutral, scoring, write_neutral,
    )


_bind_wrapper(_fill_views_borrowed, _fill_views_borrowed_kernel)


@kernel(
    overloads="f64[3]:ro, b[1]:ro, f32[3]:ro, i64[1]:ro, b[2]",
    parallel=True,
    cache=True,
    nogil=True,
)
def _clear_zero_background_kernel(likelihoods, kept, cohort, falsified, seen):
    """Clear ``seen[sample, site]`` to False for cells falsified by non-positive background."""
    samples, sites, _ = likelihoods.shape
    for sample in prange(samples):
        if falsified[sample] == 0:
            continue
        for site in range(sites):
            if not (seen[sample, site] and kept[site]):
                continue
            l0 = likelihoods[sample, site, 0]
            l1 = likelihoods[sample, site, 1]
            l2 = likelihoods[sample, site, 2]
            if not (((l0 + l1) + l2) > 0.0):
                seen[sample, site] = False


def _clear_zero_background(likelihoods, kept, cohort, falsified, seen):
    """Clear ``seen[sample, site]`` for non-positive background cells via zero-copy read-only views on inputs."""
    return _clear_zero_background_kernel(
        ro_view(likelihoods), ro_view(kept), ro_view(cohort), ro_view(falsified), seen,
    )


_bind_wrapper(_clear_zero_background, _clear_zero_background_kernel)


READ_CLASSES = 3
"""Classes of the read chain the correction reads (science.shared.reads at minor = 0): 0 reads of both homologues,
1 and 2 reads of one homologue only."""


# Smooth informativity spread scale (D05-06d) and hom-vs-het log-odds temperature (D05-05).
_INFO_SPREAD_SCALE = 1e-3  # C^1 smoothstep: 0 at spread=0, smooth on (0, 1e-3), exact 1.0 for spread >= 1e-3
_HOM_LOOK_TAU = 0.10  # nats: 1-read hom (+0.68 nats) -> 0.9989, (2,1) het (-0.71 nats) -> 0.0008, smooth across 0
_LAW_FLOOR = 1e-12  # smooth denominator floor for Bayes-reversed stay probabilities (D05-06b)
_BG_FLOOR_REL = 1e-12  # relative smooth floor for background normalization (D05-06c)
_L1_REG_REL = 1e-20  # relative smooth floor for l1 -> 0 in geometric-mean interpolation (D05-06a, exact at l1 >= 1e-10)


@kernel(
    overloads="f32[3]:ro, b[1]:ro*2, f64[4]:ro, f64[3]:ro, f32[2]*2",
    parallel=True,
    cache=True,
    nogil=True,
)
def _read_stay_kernel(scoring, objective, uncorrected, operators, laws, phi_left, phi_right):
    """Fill ``phi_left`` and ``phi_right`` float32[n, L] for a sample batch with smooth forward (left-to-right) and
    Bayes-reversed (right-to-left) stay probabilities between objective sites weighted continuously by each site's
    informativity spread (D05-06b, D05-06d), preserving exact REF/ALT and chromosome-mirror symmetry.

    ``operators`` float64[L, n, 3, 3] is the chain's forward operator entering each site from the site before it;
    ``laws`` float64[L, n, 3] is the site marginal class law (or empty shape ``(0, 0, 0)`` for 2-tuple backward
    compatibility, in which case ``phi_right`` uses the forward stay probability across the same gap).
    """
    samples, sites = phi_left.shape
    classes = operators.shape[2]
    has_laws = laws.shape[0] > 0
    for sample in prange(samples):
        for site in range(sites):
            phi_left[sample, site] = 0.0
            phi_right[sample, site] = 0.0
        if uncorrected[sample] or classes != READ_CLASSES:
            continue
        # Forward pass (left-to-right) with continuous informativity blending (exact expectation under Bernoulli(w)).
        carry = np.zeros((classes, classes), dtype=np.float64)
        product = np.empty((classes, classes), dtype=np.float64)
        carry_active = False
        for site in range(sites):
            if carry_active:
                for a in range(classes):
                    for b in range(classes):
                        value = 0.0
                        for m in range(classes):
                            value += carry[a, m] * operators[site, sample, m, b]
                        product[a, b] = value
                for a in range(classes):
                    for b in range(classes):
                        carry[a, b] = product[a, b]
            if not objective[site]:
                continue
            v0 = np.float64(scoring[sample, site, 0])
            v1 = np.float64(scoring[sample, site, 1])
            v2 = np.float64(scoring[sample, site, 2])
            v_max = v0 if v0 > v1 else v1
            if v2 > v_max:
                v_max = v2
            v_min = v0 if v0 < v1 else v1
            if v2 < v_min:
                v_min = v2
            if not (v_max > 0.0):
                continue
            spread = (v_max - v_min) / v_max
            s_u = spread / _INFO_SPREAD_SCALE
            if s_u >= 1.0:
                w = 1.0
            elif s_u <= 0.0:
                w = 0.0
            else:
                w = s_u * s_u * (3.0 - 2.0 * s_u)
            if not (w > 0.0):
                continue
            if carry_active:
                left_stay = 0.5 * (carry[1, 1] + carry[2, 2])
                if left_stay < 0.0:
                    left_stay = 0.0
                elif left_stay > 1.0:
                    left_stay = 1.0
                phi_left[sample, site] = np.float32(w * left_stay)
            one_m_w = 1.0 - w
            for a in range(classes):
                for b in range(classes):
                    carry[a, b] = one_m_w * carry[a, b] + (w if a == b else 0.0)
            carry_active = True

        # Backward pass (right-to-left) for exact chromosome-mirror-symmetric Bayes-reversed stay (D05-06b, D05-06d).
        carry_r = np.zeros((classes, classes), dtype=np.float64)
        carry_r_active = False
        for site in range(sites - 1, -1, -1):
            if carry_r_active:
                for a in range(classes):
                    for b in range(classes):
                        value = 0.0
                        for m in range(classes):
                            value += operators[site + 1, sample, a, m] * carry_r[m, b]
                        product[a, b] = value
                for a in range(classes):
                    for b in range(classes):
                        carry_r[a, b] = product[a, b]
            if not objective[site]:
                continue
            v0 = np.float64(scoring[sample, site, 0])
            v1 = np.float64(scoring[sample, site, 1])
            v2 = np.float64(scoring[sample, site, 2])
            v_max = v0 if v0 > v1 else v1
            if v2 > v_max:
                v_max = v2
            v_min = v0 if v0 < v1 else v1
            if v2 < v_min:
                v_min = v2
            if not (v_max > 0.0):
                continue
            spread = (v_max - v_min) / v_max
            s_u = spread / _INFO_SPREAD_SCALE
            if s_u >= 1.0:
                w = 1.0
            elif s_u <= 0.0:
                w = 0.0
            else:
                w = s_u * s_u * (3.0 - 2.0 * s_u)
            if not (w > 0.0):
                continue
            if carry_r_active:
                if has_laws:
                    r1 = laws[site, sample, 1] * carry_r[1, 1]
                    r2 = laws[site, sample, 2] * carry_r[2, 2]
                    if r1 < 0.0:
                        r1 = 0.0
                    elif r1 > 1.0:
                        r1 = 1.0
                    if r2 < 0.0:
                        r2 = 0.0
                    elif r2 > 1.0:
                        r2 = 1.0
                    right_stay = 0.5 * (r1 + r2)
                else:
                    right_stay = 0.5 * (carry_r[1, 1] + carry_r[2, 2])
                    if right_stay < 0.0:
                        right_stay = 0.0
                    elif right_stay > 1.0:
                        right_stay = 1.0
                phi_right[sample, site] = np.float32(w * right_stay)
            one_m_w = 1.0 - w
            for a in range(classes):
                for b in range(classes):
                    carry_r[a, b] *= one_m_w
            if has_laws:
                carry_r[1, 1] += w / (laws[site, sample, 1] + _LAW_FLOOR)
                carry_r[2, 2] += w / (laws[site, sample, 2] + _LAW_FLOOR)
            else:
                carry_r[1, 1] += w
                carry_r[2, 2] += w
            carry_r_active = True


def _read_stay(scoring, objective, uncorrected, operators, laws, phi_left, phi_right):
    """Fill ``phi_left`` and ``phi_right`` via zero-copy read-only views on inputs."""
    return _read_stay_kernel(
        ro_view(scoring), ro_view(objective), ro_view(uncorrected), ro_view(operators), ro_view(laws),
        phi_left, phi_right,
    )


_bind_wrapper(_read_stay, _read_stay_kernel)


@kernel(
    overloads="f32[3]:ro, f64[1]:ro, b[1]:ro, f64[4]:ro, f64[3]:ro, f32[2]*2",
    parallel=True,
    cache=True,
    nogil=True,
)
def _read_stay_weighted_kernel(scoring, objective_weights, uncorrected, operators, laws, phi_left, phi_right):
    """Continuous-weight variant of ``_read_stay_kernel`` weighting each site by ``objective_weights[site]`` in [0, 1]
    (D05-07): prevents ±eps crossings of ``release_level`` from discontinuously splicing read-memory chains."""
    samples, sites = phi_left.shape
    classes = operators.shape[2]
    has_laws = laws.shape[0] > 0
    for sample in prange(samples):
        for site in range(sites):
            phi_left[sample, site] = 0.0
            phi_right[sample, site] = 0.0
        if uncorrected[sample] or classes != READ_CLASSES:
            continue
        carry = np.zeros((classes, classes), dtype=np.float64)
        product = np.empty((classes, classes), dtype=np.float64)
        carry_active = False
        for site in range(sites):
            if carry_active:
                for a in range(classes):
                    for b in range(classes):
                        value = 0.0
                        for m in range(classes):
                            value += carry[a, m] * operators[site, sample, m, b]
                        product[a, b] = value
                for a in range(classes):
                    for b in range(classes):
                        carry[a, b] = product[a, b]
            ow = objective_weights[site]
            if not (ow > 0.0):
                continue
            if ow > 1.0:
                ow = 1.0
            v0 = np.float64(scoring[sample, site, 0])
            v1 = np.float64(scoring[sample, site, 1])
            v2 = np.float64(scoring[sample, site, 2])
            v_max = v0 if v0 > v1 else v1
            if v2 > v_max:
                v_max = v2
            v_min = v0 if v0 < v1 else v1
            if v2 < v_min:
                v_min = v2
            if not (v_max > 0.0):
                continue
            spread = (v_max - v_min) / v_max
            s_u = spread / _INFO_SPREAD_SCALE
            if s_u >= 1.0:
                w = ow
            elif s_u <= 0.0:
                w = 0.0
            else:
                w = ow * s_u * s_u * (3.0 - 2.0 * s_u)
            if not (w > 0.0):
                continue
            if carry_active:
                left_stay = 0.5 * (carry[1, 1] + carry[2, 2])
                if left_stay < 0.0:
                    left_stay = 0.0
                elif left_stay > 1.0:
                    left_stay = 1.0
                phi_left[sample, site] = np.float32(w * left_stay)
            one_m_w = 1.0 - w
            for a in range(classes):
                for b in range(classes):
                    carry[a, b] = one_m_w * carry[a, b] + (w if a == b else 0.0)
            carry_active = True

        carry_r = np.zeros((classes, classes), dtype=np.float64)
        carry_r_active = False
        for site in range(sites - 1, -1, -1):
            if carry_r_active:
                for a in range(classes):
                    for b in range(classes):
                        value = 0.0
                        for m in range(classes):
                            value += operators[site + 1, sample, a, m] * carry_r[m, b]
                        product[a, b] = value
                for a in range(classes):
                    for b in range(classes):
                        carry_r[a, b] = product[a, b]
            ow = objective_weights[site]
            if not (ow > 0.0):
                continue
            if ow > 1.0:
                ow = 1.0
            v0 = np.float64(scoring[sample, site, 0])
            v1 = np.float64(scoring[sample, site, 1])
            v2 = np.float64(scoring[sample, site, 2])
            v_max = v0 if v0 > v1 else v1
            if v2 > v_max:
                v_max = v2
            v_min = v0 if v0 < v1 else v1
            if v2 < v_min:
                v_min = v2
            if not (v_max > 0.0):
                continue
            spread = (v_max - v_min) / v_max
            s_u = spread / _INFO_SPREAD_SCALE
            if s_u >= 1.0:
                w = ow
            elif s_u <= 0.0:
                w = 0.0
            else:
                w = ow * s_u * s_u * (3.0 - 2.0 * s_u)
            if not (w > 0.0):
                continue
            if carry_r_active:
                if has_laws:
                    r1 = laws[site, sample, 1] * carry_r[1, 1]
                    r2 = laws[site, sample, 2] * carry_r[2, 2]
                    if r1 < 0.0:
                        r1 = 0.0
                    elif r1 > 1.0:
                        r1 = 1.0
                    if r2 < 0.0:
                        r2 = 0.0
                    elif r2 > 1.0:
                        r2 = 1.0
                    right_stay = 0.5 * (r1 + r2)
                else:
                    right_stay = 0.5 * (carry_r[1, 1] + carry_r[2, 2])
                    if right_stay < 0.0:
                        right_stay = 0.0
                    elif right_stay > 1.0:
                        right_stay = 1.0
                phi_right[sample, site] = np.float32(w * right_stay)
            one_m_w = 1.0 - w
            for a in range(classes):
                for b in range(classes):
                    carry_r[a, b] *= one_m_w
            if has_laws:
                carry_r[1, 1] += w / (laws[site, sample, 1] + _LAW_FLOOR)
                carry_r[2, 2] += w / (laws[site, sample, 2] + _LAW_FLOOR)
            else:
                carry_r[1, 1] += w
                carry_r[2, 2] += w
            carry_r_active = True


def _read_stay_weighted(scoring, objective_weights, uncorrected, operators, laws, phi_left, phi_right):
    """Fill ``phi_left`` and ``phi_right`` using continuous site weights via zero-copy read-only views."""
    return _read_stay_weighted_kernel(
        ro_view(scoring), ro_view(objective_weights), ro_view(uncorrected), ro_view(operators), ro_view(laws),
        phi_left, phi_right,
    )


_bind_wrapper(_read_stay_weighted, _read_stay_weighted_kernel)


@kernel(
    overloads="f64[3]:ro, f32[3]:ro, f32[2]:ro*2, f64*2, f32[3], i64[1], f64[1]",
    parallel=True,
    cache=True,
    nogil=True,
)
def _apply_read_memory_kernel(
    likelihoods, cohort, phi_left, phi_right, epsilon, allele_misread, scoring, corrected, total
):
    """Rewrite in place the cells of the float32 centred view ``scoring`` [n, L, 3] that the bidirectional
    chromosome-mirror-symmetric read-sharing correction changes: at each informative site ``j`` with ``best > l1``,
    uses smooth neighbor hom-look weights ``h_left[j]``, ``h_right[j]`` propagated via continuous informativity
    weights ``w_info`` (D05-05, D05-06d), sets ``phi = 0.5 * (phi_left * h_left + phi_right * h_right)``, and
    interpolates ``l1`` smoothly toward ``best`` using a relative floor that is C^infty through ``l1 == 0``
    (D05-06a)."""
    samples, sites = phi_left.shape
    keep = 1.0 - epsilon
    for sample in prange(samples):
        w_info = np.empty(sites, dtype=np.float64)
        hom_w = np.empty(sites, dtype=np.float64)
        h_left = np.empty(sites, dtype=np.float64)
        prev_hom = 0.0
        for site in range(sites):
            v0 = np.float64(scoring[sample, site, 0])
            v1 = np.float64(scoring[sample, site, 1])
            v2 = np.float64(scoring[sample, site, 2])
            v_max = v0 if v0 > v1 else v1
            if v2 > v_max:
                v_max = v2
            v_min = v0 if v0 < v1 else v1
            if v2 < v_min:
                v_min = v2
            if v_max > 0.0:
                spread = (v_max - v_min) / v_max
                s_u = spread / _INFO_SPREAD_SCALE
                if s_u >= 1.0:
                    wi = 1.0
                elif s_u <= 0.0:
                    wi = 0.0
                else:
                    wi = s_u * s_u * (3.0 - 2.0 * s_u)
            else:
                wi = 0.0
            w_info[site] = wi
            h_left[site] = prev_hom
            if wi > 0.0:
                l0 = likelihoods[sample, site, 0]
                l1 = likelihoods[sample, site, 1]
                l2 = likelihoods[sample, site, 2]
                best = l0 if l0 > l2 else l2
                l_max = best if best > l1 else l1
                if l_max > 0.0:
                    delta = _L1_REG_REL * l_max
                    d_hom = math.log((best + delta) / (l1 + delta))
                    z = d_hom / _HOM_LOOK_TAU
                    if z > 40.0:
                        hw = 1.0
                    elif z < -40.0:
                        hw = 0.0
                    else:
                        hw = 1.0 / (1.0 + math.exp(-z))
                else:
                    hw = 0.5
                hom_w[site] = hw
                prev_hom = wi * hw + (1.0 - wi) * prev_hom
            else:
                hom_w[site] = 0.0
        cells, mass = 0, 0.0
        next_hom = 0.0
        for site in range(sites - 1, -1, -1):
            wi = w_info[site]
            hr = next_hom
            if wi > 0.0:
                hw = hom_w[site]
                next_hom = wi * hw + (1.0 - wi) * next_hom
                l0 = likelihoods[sample, site, 0]
                l1 = likelihoods[sample, site, 1]
                l2 = likelihoods[sample, site, 2]
                best = l0 if l0 > l2 else l2
                if best > l1 and best > 0.0:
                    p_l = np.float64(phi_left[sample, site]) * h_left[site]
                    p_r = np.float64(phi_right[sample, site]) * hr
                    phi = 0.5 * (p_l + p_r)
                    if phi > 0.0:
                        # Smoothly regularized geometric-mean interpolation: exact at phi=0 (l1),
                        # exact at phi=1 (best), exact at l1=best, and C^infty across l1 == 0 (D05-06a).
                        delta_l1 = _L1_REG_REL * best
                        l1_reg = l1 + delta_l1
                        l1_new = l1 + (
                            math.exp((1.0 - phi) * math.log(l1_reg) + phi * math.log(best + delta_l1)) - l1_reg
                        )
                        q0, q2 = np.float64(cohort[sample, site, 0]), np.float64(cohort[sample, site, 1])
                        q1 = (1.0 - q0) - q2
                        if q1 < 0.0:
                            q1 = 0.0
                        l_sum = (l0 + l1_new) + l2
                        background = (q0 * l0 + q1 * l1_new + q2 * l2) + _BG_FLOOR_REL * l_sum
                        retained = misread_unordered(l0, l1_new, l2, allele_misread)
                        changed = False
                        for genotype in range(3):
                            value = np.float32(keep * retained[genotype] / background + epsilon)
                            if value != scoring[sample, site, genotype]:
                                changed = True
                            scoring[sample, site, genotype] = value
                        # a phi too small to move the float32 cell leaves it as it was: such a cell is not a corrected cell
                        if changed:
                            cells += 1
                            mass += phi
        corrected[sample] = cells
        total[sample] = mass


def _apply_read_memory(
    likelihoods, cohort, phi_left, phi_right, epsilon, allele_misread, scoring, corrected, total
):
    """Apply the read-sharing correction to ``scoring`` in place via zero-copy read-only views on inputs."""
    return _apply_read_memory_kernel(
        ro_view(likelihoods), ro_view(cohort), ro_view(phi_left), ro_view(phi_right),
        epsilon, allele_misread, scoring, corrected, total,
    )


_bind_wrapper(_apply_read_memory, _apply_read_memory_kernel)


@dataclass(frozen=True)
class ReadMemory:
    """What the scoring view's read-sharing correction reads beyond the likelihoods (module docstring).

    objective: bool[L] the contig sites the assembly objectives read (kept, some prepared row called).
    operators: (first, stop) -> (uncorrected bool[n], class operators float64[L, n, 3, 3]) or
        (uncorrected, class operators, class laws float64[L, n, 3]) of the samples [first, stop) at every contig
        site (ReadEmissionBuilder.site_operators of the three-class chain); uncorrected: the samples whose phi is 0.
    report: receives dict(samples, deep, eligible, corrected, stay) once per built view (deep: the uncorrected
        samples; eligible: cells with phi_left > 0 or phi_right > 0; corrected: cells whose values changed;
        stay: the sum of phi over them), or None.
    """

    objective: NDArray[np.bool_]
    operators: Callable[[int, int], tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]]
    report: Callable[[dict], None] | None = None
    pilot_width: int = 33
    objective_weights: NDArray[np.float64] | None = None


def correct_scoring(likelihoods, loo, scoring, memory: ReadMemory, first: int, epsilon: float, allele_misread: float):
    """Apply the bidirectional read-sharing correction to the rows ``scoring`` float32[n, L, 3] of the samples
    first .. first + n - 1 (their raw triples ``likelihoods`` float64[n, L, 3] and leave-one-out laws ``loo``
    float32[n, L, 2]); returns (deep samples, eligible cells, corrected cells, sum of phi over them,
    continuous stay mass over active objective cells, continuous active objective mass) of the batch."""
    rows = scoring.shape[0]
    raw_ops = memory.operators(first, first + rows)
    if len(raw_ops) == 3:
        deep, operators, laws = raw_ops
        laws = np.ascontiguousarray(laws, dtype=np.float64)
    else:
        deep, operators = raw_ops
        laws = np.empty((0, 0, 0), dtype=np.float64)
    deep = np.ascontiguousarray(deep, dtype=np.bool_)
    obj_mask = np.ascontiguousarray(memory.objective, dtype=np.bool_)
    phi_left = np.empty(scoring.shape[:2], dtype=np.float32)
    phi_right = np.empty(scoring.shape[:2], dtype=np.float32)
    if memory.objective_weights is not None:
        obj_w = np.ascontiguousarray(memory.objective_weights, dtype=np.float64)
        _read_stay_weighted(
            scoring,
            obj_w,
            deep,
            np.ascontiguousarray(operators, dtype=np.float64),
            laws,
            phi_left,
            phi_right,
        )
    else:
        obj_w = None
        _read_stay(
            scoring,
            obj_mask,
            deep,
            np.ascontiguousarray(operators, dtype=np.float64),
            laws,
            phi_left,
            phi_right,
        )
    del operators, laws
    # Continuous stay mass over active objective cells before in-place overwrite of scoring (D05-01, D05-07).
    if obj_w is not None:
        sel = obj_w > 0.0
        obj_scoring = scoring[:, sel]
        site_w = obj_w[sel][None, :]
    else:
        sel = obj_mask
        obj_scoring = scoring[:, sel]
        site_w = 1.0
    if obj_scoring.size:
        v_max = obj_scoring.max(axis=2).astype(np.float64)
        v_min = obj_scoring.min(axis=2).astype(np.float64)
        spread = np.where(v_max > 0.0, (v_max - v_min) / np.maximum(v_max, 1e-300), 0.0)
        s_u = np.clip(spread / _INFO_SPREAD_SCALE, 0.0, 1.0)
        w_obj = site_w * (s_u * s_u * (3.0 - 2.0 * s_u))
        phi_obj = 0.5 * (phi_left[:, sel].astype(np.float64) + phi_right[:, sel].astype(np.float64))
        stay_mass = float(np.sum(w_obj * phi_obj))
        active_mass = float(np.sum(w_obj))
    else:
        stay_mass = 0.0
        active_mass = 0.0
    corrected = np.zeros(rows, dtype=np.int64)
    total = np.zeros(rows, dtype=np.float64)
    _apply_read_memory(likelihoods, loo, phi_left, phi_right, epsilon, allele_misread, scoring, corrected, total)
    eligible = int(np.count_nonzero((phi_left > 0.0) | (phi_right > 0.0)))
    return int(deep.sum()), eligible, int(corrected.sum()), float(total.sum()), stay_mass, active_mass


def _report(memory: ReadMemory, samples: int, parts) -> None:
    if memory.report is not None:
        deep, eligible, corrected, stay = (sum(part[k] for part in parts) for k in range(4))
        memory.report(dict(samples=int(samples), deep=deep, eligible=eligible, corrected=corrected, stay=stay))


def _borrowed(observed: np.ndarray) -> np.ndarray:
    """A read-only view of the input observed flags (the views' flags when every site is kept)."""
    view = observed.view()
    view.flags.writeable = False
    return view


DEPTH_ROWS = 32  # upper cap on rows per evidence batch (scratch bound only)
DEFAULT_PILOT_WIDTH = 33  # upper pilot width of adaptive_offset_operators
DEFAULT_DEPTH_BUDGET_BYTES = 2 << 30  # per-contig evidence batch scratch cap (2 GiB)


def _available_memory_bytes() -> int | None:
    """Best-effort live available RAM (respecting Linux cgroup v1/v2 limits if present); pure stdlib."""
    avail: int | None = None
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        pass
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            with open(limit_path, encoding="ascii") as lf, open(usage_path, encoding="ascii") as uf:
                raw_lim = lf.read().strip()
                if raw_lim == "max":
                    continue
                lim = int(raw_lim)
                if lim <= 0 or lim >= (1 << 60):
                    continue
                used = int(uf.read().strip())
                cg_avail = max(0, lim - used)
                avail = cg_avail if avail is None else min(avail, cg_avail)
                break
        except (OSError, ValueError):
            continue
    return avail


def depth_batch_rows(
    sites: int,
    *,
    pilot_width: int = DEFAULT_PILOT_WIDTH,
    budget_bytes: int | None = None,
    read_memory: bool = True,
) -> int:
    """Dynamic sample-batch size in [1, DEPTH_ROWS] bounded by live memory headroom (A36-14b).

    With read-sharing correction active, ``adaptive_offset_operators`` allocates three float64
    ``[rows, L, pilot_width]`` buffers (``3 * L * pilot_width * 8`` bytes per row); without it,
    ``CodedLikelihoods.gather`` allocates ``float64[rows, L, 3]`` (``3 * L * 8`` bytes per row).
    Pure execution scratch sizing: never alters any numerical value.
    """
    n_sites = max(0, int(sites))
    if n_sites == 0:
        return DEPTH_ROWS
    if budget_bytes is None:
        avail = _available_memory_bytes()
        budget = DEFAULT_DEPTH_BUDGET_BYTES if avail is None else min(DEFAULT_DEPTH_BUDGET_BYTES, avail // 8)
    else:
        budget = max(0, int(budget_bytes))
    width = max(1, int(pilot_width)) if read_memory else 1
    per_row = max(1, 3 * n_sites * width * 8)
    return max(1, min(DEPTH_ROWS, budget // per_row))


def _default_allocate(shape: tuple[int, ...], dtype: Any, _role: str) -> np.ndarray:
    return np.empty(shape, dtype=dtype)


def _freeze_owned(array: np.ndarray) -> None:
    if array.base is None:
        declare_immutable(array)
    else:
        array.flags.writeable = False


@dataclass(frozen=True)
class SelectionEvidence:
    """Borrowed founder evidence: positions[L], GL[N,L,3], observed[N,L]."""

    positions: NDArray[np.int64]
    likelihoods: CodedLikelihoods | NDArray[np.float64] | NDArray[np.float32]
    observed: NDArray[np.bool_] | PairArray

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class AssemblyEvidence:
    """Exact neutral float32 and scoring float32 views on one contig's site axis.

    Neutral is the centred view itself (level planning and the linker read it as float32); scoring is the centred
    view with the read-sharing correction of the module docstring (the joins' emissions, the count step, founder
    refinement and the exchanges read it), sharing neutral's immutable buffer when the view is uncorrected.
    Neutral may be released after the final join. Scoring and observation masks
    remain valid. No shared-memory handles or record readers enter this record.
    """

    positions: NDArray[np.int64]
    neutral: NDArray[np.float32] | None
    scoring: NDArray[np.float32]
    observed: NDArray[np.bool_]
    kept: NDArray[np.bool_]
    identity: str
    corrected: bool = False
    """Whether scoring carries the read-sharing correction: some cell of the view differs from the centred view
    (neutral). The linker then reads neutral, and the join and the refinement surrogate charge the
    copying cost alone (science.assembly.parameters.path_strength). A view built without a read chain, or whose
    chain changed no cell (every sample bypasses the read state), is the centred view itself, bit for bit, and
    keeps the shared path divisor."""
    scoring_identity: str | None = field(default=None, repr=False)
    """Optional verified checkpoint-derived identity binding the scoring view's exact upstream inputs,
    allowing join derivations to avoid copying and SHA-256 hashing gigabytes of scoring slices per level."""
    mean_stay: float = 0.0
    """Continuous contig mean single-homologue stay probability over active objective cells (D05-01)."""
    correction_weight: float | None = None
    """Continuous weight in [0, 1] for path_strength interpolation (stay_correction_weight(mean_stay), D05-01).
    Defaults to 1.0 when corrected=True and 0.0 when corrected=False for direct callers."""
    _weight_cache: dict[Any, Any] = field(default_factory=dict, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        if self.correction_weight is None:
            object.__setattr__(self, "correction_weight", 1.0 if self.corrected else 0.0)
        freeze_record_arrays(self)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_weight_cache", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, "_weight_cache", {})

    @property
    def samples(self) -> int:
        return int(self.scoring.shape[0])

    @property
    def nbytes(self) -> int:
        neutral = (
            0
            if self.neutral is None or np.shares_memory(self.neutral, self.scoring)
            else self.neutral.nbytes
        )
        return int(neutral + self.scoring.nbytes + self.observed.nbytes)

    def founder_evidence(self) -> SelectionEvidence:
        """Borrow the neutral view before its final-assembly lifetime ends."""
        if self.neutral is None:
            raise ValueError("the founder view's neutral evidence was released by a final assembly")
        return SelectionEvidence(self.positions, self.neutral, self.observed)

    def release_neutral(self) -> None:
        """Drop this view's neutral reference after the final join, before refinement."""
        self._weight_cache.clear()
        object.__setattr__(self, "neutral", None)

    @classmethod
    def from_likelihoods(
        cls,
        positions,
        likelihoods,
        observed,
        kept,
        identity: str,
        *,
        loo,
        outlier_rate: float,
        allele_misread: float = 0.0,
        memory: ReadMemory | None = None,
        allocate: Callable[[tuple[int, ...], Any, str], np.ndarray] | None = None,
        scoring_identity: str | None = None,
        budget_bytes: int | None = None,
    ) -> AssemblyEvidence:
        """Build the exact centred float32 views (module docstring) from normalised likelihoods, their observed flags,
        the kept sites, the compact leave-one-out laws ``loo`` and the run's ``outlier_rate``. ``memory``: the read
        chain of the scoring view's read-sharing correction (None: scoring aliases neutral, saving a full copy).
        ``allocate``: optional ``(shape, dtype, role) -> ndarray`` allocator (stage shared memory);
        ``scoring_identity``: optional verified upstream identity of the scoring tensor; ``budget_bytes``: optional
        live scratch budget for sizing the sample batch (pure execution sizing, bit-identical output)."""
        loo = np.ascontiguousarray(loo, dtype=np.float32)
        epsilon = float(outlier_rate)
        if loo.shape != (*likelihoods.shape[:2], 2) or not 0.0 <= epsilon < 1.0:
            raise ValueError("assembly evidence needs every site's cohort genotype frequencies and a rate in [0, 1)")
        alloc = _default_allocate if allocate is None else allocate
        batch_rows = depth_batch_rows(
            likelihoods.shape[1],
            pilot_width=memory.pilot_width if memory is not None else 1,
            budget_bytes=budget_bytes,
            read_memory=memory is not None,
        )
        # The observed flags of the views are (observed & kept) with non-positive background cells
        # cleared. When every site is kept and every active cell has background > 0 they ARE the input
        # flags, borrowed read-only with zero [N, L] bool allocation; if any active cell has
        # background <= 0, an owned copy is materialized lazily so the falsification mask matches identically.
        borrow = isinstance(observed, np.ndarray) and bool(np.all(kept))
        if isinstance(likelihoods, (CodedLikelihoods, LikelihoodView)):
            scoring = alloc(likelihoods.shape, np.float32, "scoring")
            neutral = scoring if memory is None else alloc(likelihoods.shape, np.float32, "neutral")
            seen = None if borrow else np.empty(observed.shape, dtype=np.bool_)
            # Gather and fill batch_rows samples at a time so the sample-parallel kernel has
            # work for its team while the decoded/offset scratch stays within headroom.
            kept_c = np.ascontiguousarray(kept, dtype=np.bool_)
            parts = []
            for first in range(0, likelihoods.shape[0], batch_rows):
                stop = min(likelihoods.shape[0], first + batch_rows)
                values = likelihoods.gather(slice(first, stop), slice(None))
                if borrow:
                    falsified = _fill_views_borrowed(
                        values,
                        np.ascontiguousarray(observed[first:stop], dtype=np.bool_),
                        kept_c,
                        loo[first:stop],
                        epsilon,
                        allele_misread,
                        neutral[first:stop],
                        scoring[first:stop],
                    )
                    if np.any(falsified):
                        if seen is None:
                            seen = np.array(observed, dtype=np.bool_, copy=True, order="C")
                        _clear_zero_background(values, kept_c, loo[first:stop], falsified, seen[first:stop])
                else:
                    assert seen is not None
                    _fill_views(
                        values,
                        np.ascontiguousarray(observed[first:stop], dtype=np.bool_),
                        kept_c,
                        loo[first:stop],
                        epsilon,
                        allele_misread,
                        neutral[first:stop],
                        scoring[first:stop],
                        seen[first:stop],
                    )
                if memory is not None:
                    parts.append(
                        correct_scoring(values, loo[first:stop], scoring[first:stop], memory, first, epsilon, allele_misread)
                    )
                del values
            borrowed_seen = seen is None
            if seen is None:
                seen = _borrowed(observed)
            changed = bool(parts) and sum(part[2] for part in parts) > 0
            stay_mass = sum(part[4] for part in parts)
            active_mass = sum(part[5] for part in parts)
            mean_stay = (stay_mass / active_mass) if active_mass > 0.0 else 0.0
            weight = stay_correction_weight(mean_stay) if memory is not None else 0.0
            if memory is not None:
                _report(memory, likelihoods.shape[0], parts)
                if not changed and allocate is None:
                    neutral = scoring
            owned = [scoring] if neutral is scoring else [neutral, scoring]
            if not borrowed_seen:
                owned.append(seen)
            for array in owned:
                _freeze_owned(array)
            return cls(
                np.asarray(positions), neutral, scoring, seen, np.asarray(kept), str(identity),
                corrected=changed, scoring_identity=scoring_identity,
                mean_stay=mean_stay, correction_weight=weight,
            )
        observed = dense_observed(observed)
        likelihoods = np.ascontiguousarray(likelihoods, dtype=np.float64)
        kept = np.ascontiguousarray(kept, dtype=np.bool_)
        observed = np.ascontiguousarray(observed, dtype=np.bool_)
        borrow = isinstance(observed, np.ndarray) and bool(np.all(kept))
        scoring = alloc(likelihoods.shape, np.float32, "scoring")
        neutral = scoring if memory is None else alloc(likelihoods.shape, np.float32, "neutral")
        if borrow:
            falsified = _fill_views_borrowed(
                likelihoods, observed, kept, loo, epsilon, allele_misread, neutral, scoring
            )
            if np.any(falsified):
                seen = observed.copy()
                _clear_zero_background(likelihoods, kept, loo, falsified, seen)
                borrowed_seen = False
            else:
                seen = _borrowed(observed)
                borrowed_seen = True
        else:
            seen = np.empty(observed.shape, dtype=np.bool_)
            _fill_views(likelihoods, observed, kept, loo, epsilon, allele_misread, neutral, scoring, seen)
            borrowed_seen = False
        changed = False
        mean_stay = 0.0
        weight = 0.0
        if memory is not None:
            # batch_rows samples at a time: bounded by live headroom (adaptive_offset_operators scratch).
            parts = [
                correct_scoring(
                    likelihoods[first : first + batch_rows], loo[first : first + batch_rows],
                    scoring[first : first + batch_rows], memory, first, epsilon, allele_misread,
                )
                for first in range(0, likelihoods.shape[0], batch_rows)
            ]
            _report(memory, likelihoods.shape[0], parts)
            changed = sum(part[2] for part in parts) > 0
            stay_mass = sum(part[4] for part in parts)
            active_mass = sum(part[5] for part in parts)
            mean_stay = (stay_mass / active_mass) if active_mass > 0.0 else 0.0
            weight = stay_correction_weight(mean_stay)
            if not changed and allocate is None:
                neutral = scoring
        owned = [scoring] if neutral is scoring else [neutral, scoring]
        if not borrowed_seen:
            owned.append(seen)
        for array in owned:
            _freeze_owned(array)  # owned and filled once
        return cls(
            np.asarray(positions), neutral, scoring, seen, kept, str(identity),
            corrected=changed, scoring_identity=scoring_identity,
            mean_stay=mean_stay, correction_weight=weight,
        )


@dataclass(frozen=True)
class AssemblyEvidenceSource:
    """Borrowed inputs for an assembly consumer; constructing this does not build its views.

    Each call owns its scoring/masked arrays and release_neutral lifetime. The
    source never caches a materialised view across selection/assembly actions.
    """

    positions: NDArray[np.int64]
    likelihoods: CodedLikelihoods | NDArray[np.float64]
    observed: NDArray[np.bool_] | PairArray
    kept: NDArray[np.bool_]
    identity: str
    loo: NDArray[np.float32]
    outlier_rate: float
    allele_misread: float = 0.0

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def __call__(
        self,
        memory: ReadMemory | None = None,
        *,
        allocate: Callable[[tuple[int, ...], Any, str], np.ndarray] | None = None,
        scoring_identity: str | None = None,
        budget_bytes: int | None = None,
    ) -> AssemblyEvidence:
        """The views; ``memory``: the read chain of the scoring view's read-sharing correction (assembly's roles
        pass it; local selection reads the uncorrected views)."""
        return AssemblyEvidence.from_likelihoods(
            self.positions,
            self.likelihoods,
            self.observed,
            self.kept,
            self.identity,
            loo=self.loo,
            outlier_rate=self.outlier_rate,
            allele_misread=self.allele_misread,
            memory=memory,
            allocate=allocate,
            scoring_identity=scoring_identity,
            budget_bytes=budget_bytes,
        )
