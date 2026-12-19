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

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numba import prange
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods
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


@kernel(overloads="f32[3]:ro, i64[1]:ro, i64[1]:ro, i64, i64[2]", parallel=True, cache=True, nogil=True)
def _objective_boundaries(probe, samples, sites, first, bounds):
    """Find each sample's informative endpoints, probing only as far as necessary."""
    for i in prange(len(samples)):
        s = samples[i]
        for left in range(len(sites)):
            j = sites[left]
            a, b, c = np.float64(probe[s, j, 0]), np.float64(probe[s, j, 1]), np.float64(probe[s, j, 2])
            if (a + b) + c > 0.0 and (a != b or b != c):
                bounds[i, 0] = j - first
                bounds[i, 1] = j - first
                for right in range(len(sites) - 1, left, -1):
                    j = sites[right]
                    a, b, c = np.float64(probe[s, j, 0]), np.float64(probe[s, j, 1]), np.float64(probe[s, j, 2])
                    if (a + b) + c > 0.0 and (a != b or b != c):
                        bounds[i, 1] = j - first
                        break
                break


def objective_boundaries(probe, samples, sites, first):
    """Relative first and last informative objective sites per sample, or -1 if none."""
    bounds = np.full((len(samples), 2), -1, np.int64)
    if len(sites) and len(samples):
        _objective_boundaries(ro_view(probe), ro_view(samples), ro_view(sites), first, bounds)
    return bounds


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
            q0, q2 = np.float64(cohort[sample, site, 0]), np.float64(cohort[sample, site, 1])
            q1 = (1.0 - q0) - q2
            if q1 < 0.0:
                q1 = 0.0
            background = q0 * l0 + q1 * l1 + q2 * l2
            if not (background > 0.0):
                seen[sample, site] = False
                for genotype in range(3):
                    scoring[sample, site, genotype] = np.float32(1.0)
                    if write_neutral:
                        neutral[sample, site, genotype] = np.float32(1.0)
                continue
            retained = misread_unordered(l0, l1, l2, allele_misread)
            for genotype in range(3):
                value = np.float32(keep * retained[genotype] / background + epsilon)
                scoring[sample, site, genotype] = value
                if write_neutral:
                    neutral[sample, site, genotype] = value


def _fill_views(likelihoods, observed, kept, cohort, epsilon, allele_misread, neutral, scoring, seen):
    """Write float32 centred views and observed & kept via zero-copy read-only views on inputs."""
    write_neutral = not np.shares_memory(neutral, scoring)
    return _fill_views_kernel(
        ro_view(likelihoods), ro_view(observed), ro_view(kept), ro_view(cohort),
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
            q0, q2 = np.float64(cohort[sample, site, 0]), np.float64(cohort[sample, site, 1])
            q1 = (1.0 - q0) - q2
            if q1 < 0.0:
                q1 = 0.0
            background = q0 * l0 + q1 * l1 + q2 * l2
            if not (background > 0.0):
                dropped += 1
                for genotype in range(3):
                    scoring[sample, site, genotype] = np.float32(1.0)
                    if write_neutral:
                        neutral[sample, site, genotype] = np.float32(1.0)
                continue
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
    return _fill_views_borrowed_kernel(
        ro_view(likelihoods), ro_view(observed), ro_view(kept), ro_view(cohort),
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
            q0, q2 = np.float64(cohort[sample, site, 0]), np.float64(cohort[sample, site, 1])
            q1 = (1.0 - q0) - q2
            if q1 < 0.0:
                q1 = 0.0
            background = q0 * l0 + q1 * l1 + q2 * l2
            if not (background > 0.0):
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


@kernel(
    overloads="f32[3]:ro, b[1]:ro*2, f64[4]:ro, f64[3]:ro, f32[2]*2",
    parallel=True,
    cache=True,
    nogil=True,
)
def _read_stay_kernel(scoring, objective, uncorrected, operators, laws, phi_left, phi_right):
    """Fill ``phi_left`` and ``phi_right`` float32[n, L] for a sample batch with forward (left-to-right) and
    Bayes-reversed (right-to-left) stay probabilities between consecutive ACTIVE sites (objective[site] and the
    sample's uncorrected centred likelihoods ``scoring`` float32[n, L, 3] informative).

    ``operators`` float64[L, n, 3, 3] is the chain's forward operator entering each site from the site before it;
    ``laws`` float64[L, n, 3] is the site marginal class law (or empty shape ``(0, 0, 0)`` for 2-tuple backward
    compatibility, in which case ``phi_right`` falls back to ``phi_left`` across the same gap).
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
        carry = np.eye(classes)
        product = np.empty((classes, classes))
        prev_site = -1
        for site in range(sites):
            if prev_site >= 0:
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
            v0, v1, v2 = scoring[sample, site]
            if (v0 == v1 and v1 == v2) or not (v0 + v1 + v2 > 0.0):
                continue
            if prev_site >= 0:
                left_stay = min(max(0.5 * (carry[1, 1] + carry[2, 2]), 0.0), 1.0)
                phi_left[sample, site] = left_stay
                if has_laws:
                    l1_site = laws[site, sample, 1]
                    l2_site = laws[site, sample, 2]
                    r1 = (laws[prev_site, sample, 1] * carry[1, 1] / l1_site) if l1_site > 0.0 else 0.0
                    r2 = (laws[prev_site, sample, 2] * carry[2, 2] / l2_site) if l2_site > 0.0 else 0.0
                    phi_right[sample, prev_site] = min(max(0.5 * (r1 + r2), 0.0), 1.0)
                else:
                    phi_right[sample, prev_site] = left_stay
            prev_site = site
            for a in range(classes):
                for b in range(classes):
                    carry[a, b] = 1.0 if a == b else 0.0


def _read_stay(scoring, objective, uncorrected, operators, laws, phi_left, phi_right):
    """Fill ``phi_left`` and ``phi_right`` via zero-copy read-only views on inputs."""
    return _read_stay_kernel(
        ro_view(scoring), ro_view(objective), ro_view(uncorrected), ro_view(operators), ro_view(laws),
        phi_left, phi_right,
    )


_bind_wrapper(_read_stay, _read_stay_kernel)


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
    chromosome-mirror-symmetric read-sharing correction changes: at each informative site ``s_k`` that looks
    homozygous (max(L0, L2) > L1) with L1 > 0, sets ``phi = 0.5 * (p_l + p_r)`` where ``p_l = phi_left[s, s_k]``
    if ``k > 0`` and ``s_{k-1}`` looks homozygous and ``p_r = phi_right[s, s_k]`` if ``k + 1 < n_active`` and
    ``s_{k+1}`` looks homozygous, then scales ``l1 *= exp(phi * log(best / l1))``."""
    samples, sites = phi_left.shape
    keep = 1.0 - epsilon
    for sample in prange(samples):
        active = np.empty(sites, dtype=np.int64)
        looks = np.empty(sites, dtype=np.bool_)
        n_active = 0
        for site in range(sites):
            v0, v1, v2 = scoring[sample, site]
            if (v0 == 1.0 and v1 == 1.0 and v2 == 1.0) or (v0 == v1 and v1 == v2) or not (v0 + v1 + v2 > 0.0):
                continue
            l0 = likelihoods[sample, site, 0]
            l1 = likelihoods[sample, site, 1]
            l2 = likelihoods[sample, site, 2]
            best = l0 if l0 > l2 else l2
            active[n_active] = site
            looks[n_active] = best > l1
            n_active += 1
        cells, mass = 0, 0.0
        for k in range(n_active):
            if not looks[k]:
                continue
            site = active[k]
            l0 = likelihoods[sample, site, 0]
            l1 = likelihoods[sample, site, 1]
            l2 = likelihoods[sample, site, 2]
            if not (l1 > 0.0):
                continue
            p_l = np.float64(phi_left[sample, site]) if (k > 0 and looks[k - 1]) else 0.0
            p_r = np.float64(phi_right[sample, site]) if (k + 1 < n_active and looks[k + 1]) else 0.0
            phi = 0.5 * (p_l + p_r)
            if phi > 0.0:
                best = l0 if l0 > l2 else l2
                l1 = math.exp((1.0 - phi) * math.log(l1) + phi * math.log(best))
                q0, q2 = np.float64(cohort[sample, site, 0]), np.float64(cohort[sample, site, 1])
                q1 = (1.0 - q0) - q2
                if q1 < 0.0:
                    q1 = 0.0
                background = q0 * l0 + q1 * l1 + q2 * l2
                retained = misread_unordered(l0, l1, l2, allele_misread)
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


def correct_scoring(likelihoods, loo, scoring, memory: ReadMemory, first: int, epsilon: float, allele_misread: float):
    """Apply the bidirectional read-sharing correction to the rows ``scoring`` float32[n, L, 3] of the samples
    first .. first + n - 1 (their raw triples ``likelihoods`` float64[n, L, 3] and leave-one-out laws ``loo``
    float32[n, L, 2]); returns (deep samples, eligible cells, corrected cells, sum of phi over them) of the batch."""
    rows = scoring.shape[0]
    raw_ops = memory.operators(first, first + rows)
    if len(raw_ops) == 3:
        deep, operators, laws = raw_ops
        laws = np.ascontiguousarray(laws, dtype=np.float64)
    else:
        deep, operators = raw_ops
        laws = np.empty((0, 0, 0), dtype=np.float64)
    deep = np.ascontiguousarray(deep, dtype=np.bool_)
    phi_left = np.empty(scoring.shape[:2], dtype=np.float32)
    phi_right = np.empty(scoring.shape[:2], dtype=np.float32)
    _read_stay(
        scoring,
        np.ascontiguousarray(memory.objective, dtype=np.bool_),
        deep,
        np.ascontiguousarray(operators, dtype=np.float64),
        laws,
        phi_left,
        phi_right,
    )
    del operators, laws
    corrected = np.zeros(rows, dtype=np.int64)
    total = np.zeros(rows, dtype=np.float64)
    _apply_read_memory(likelihoods, loo, phi_left, phi_right, epsilon, allele_misread, scoring, corrected, total)
    eligible = int(np.count_nonzero((phi_left > 0.0) | (phi_right > 0.0)))
    return int(deep.sum()), eligible, int(corrected.sum()), float(total.sum())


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

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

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
        if isinstance(likelihoods, CodedLikelihoods):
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
