"""Build the exact founder-visible evidence used throughout assembly.

Owns masking, the centred observation view, float32 casting and depth-row content keys (U01).
Memory allocation/attachment and record decoding belong to the stage adapter.
Method: docs/methods/assembly.md#evidence.

Assembly scores the CENTRED view of each observed cell: L~(g) = [(1 - eps) (K_d L)(g) + eps B] / B, with raw
background B = sum_g q(g) L(g). This is the mixed likelihood of the observation model (science.shared.observation;
eps the run's outlier rate before the
calibration barrier, q the site's cohort genotype frequencies) divided by the cohort likelihood. A genotype law p then
scores log sum_g p(g) L~(g), the log Bayes factor against a random member of the cohort (science.shared.emissions); a
cell without evidence (unobserved, excluded or outside the kept sites) is exactly 1 at every genotype and scores 0.

Read sharing (release 4.35, docs/methods/assembly.md#read-sharing). The objectives that read the scoring view (the
joins, the count step, founder refinement, the diplotype and site exchanges) score a sample's sites as independent
observations. Reads span sites, and what neighbouring sites share is which homologue their reads sampled: a
heterozygote covered by one homologue's reads looks homozygous at every site of the stretch and is charged the
heterozygote's penalty again at each. The scoring view therefore removes the repeated part. At an objective site j
of a sample (a kept site with a called prepared row, where the sample's likelihoods are informative) that looks
homozygous (max(L(0), L(2)) > L(1)) and whose previous informative site of the sample also looked homozygous,

    log L'(1) = log L(1) + phi_j (log max(L(0), L(2)) - log L(1)),

with phi_j the STAY PROBABILITY of the sample's single-homologue read classes under its library's fitted three-class
read chain (science.shared.reads: reads of both homologues, of homologue 1 only, of homologue 2 only): for a
single-homologue class h, s_h is the probability that the class persists from the sample's previous objective site
to j (the diagonal entry of the chain's operators composed over the sites between), and phi_j is the mean of s_1
and s_2, clipped to [0, 1]. Only the heterozygote of the RAW triple moves: L(0) and L(2) are unchanged there, and
the corrected triple is centred as above on its own background (with the outlier mixture and the allele misread),
so the centred homozygote values of a corrected cell fall where its heterozygote rises.

Two memories run along a sample over the whole contig. phi restarts at each of its objective sites and composes the
chain over every site between. The condition on the previous site is the look of the sample's previous INFORMATIVE
kept cell, objective site or not: after a cell that showed both alleles the heterozygote is charged in full once
(the reads then sampled both homologues, so a homozygous look is a change of class), and a homozygous-looking kept
cell that no objective reads lets the next objective site be corrected. phi is 0 at a sample's first objective site
and for a sample that bypasses the read state (deep at every site): their cells are the uncorrected ones bit for
bit. It is not 0 where no read is shared: a class then persists only by chance and s_h is the site's class law of
h, so a library without read sharing (the same chain at survival zero) is corrected by that mass. The rule
exchanges with REF and ALT and adds no declared constant. The NEUTRAL view is never corrected: level planning and
the linker read it. A view with no corrected cell is the centred view itself (``corrected`` False), and the
objectives that read it keep the shared path divisor (science.assembly.parameters.path_strength).
"""

from __future__ import annotations

from ..shared.observation import misread_unordered

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from numba import prange, types
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods
from haplotype_reconstruction.contracts.observations import PairArray, dense_observed
from haplotype_reconstruction.contracts.roles import freeze_record_arrays
from haplotype_reconstruction.core.immutable import declare_immutable
from haplotype_reconstruction.core.kernels import kernel

_READ_F64 = tuple(types.Array(types.float64, 3, "C", readonly=r) for r in (False, True))
_READ_BOOL2 = tuple(types.Array(types.boolean, 2, "C", readonly=r) for r in (False, True))
_READ_BOOL1 = tuple(types.Array(types.boolean, 1, "C", readonly=r) for r in (False, True))
_READ_LOO = tuple(types.Array(types.float32, 3, "C", readonly=r) for r in (False, True))
a64 = types.float64[:, :, ::1]
a32 = types.float32[:, :, ::1]
bo = types.boolean[:, ::1]


@kernel(
    overloads=tuple(
        (f64, b2, b1, q, types.float64, types.float64, a64, a32, bo)
        for f64 in _READ_F64
        for b2 in _READ_BOOL2
        for b1 in _READ_BOOL1
        for q in _READ_LOO
    ),
    parallel=True,
    cache=True,
    nogil=True,
)
def _fill_views(likelihoods, observed, kept, cohort, epsilon, allele_misread, neutral, scoring, seen):
    """Write the float64 centred view (module docstring), its float32 copy and observed & kept in one pass over the
    cells; cohort float32[N, L, 2] the leave-one-out homozygote frequencies, epsilon the outlier rate."""
    samples, sites, _ = likelihoods.shape
    keep = 1.0 - epsilon
    for sample in prange(samples):
        for site in range(sites):
            used = observed[sample, site] and kept[site]
            seen[sample, site] = used
            if not used:
                for genotype in range(3):
                    neutral[sample, site, genotype] = 1.0
                    scoring[sample, site, genotype] = 1.0
                continue
            l0 = likelihoods[sample, site, 0]
            l1 = likelihoods[sample, site, 1]
            l2 = likelihoods[sample, site, 2]
            q0, q2 = np.float64(cohort[sample, site, 0]), np.float64(cohort[sample, site, 1])
            q1 = (1.0 - q0) - q2
            if q1 < 0.0:
                q1 = 0.0
            background = q0 * l0 + q1 * l1 + q2 * l2
            if background <= 0.0:
                seen[sample, site] = False
                for genotype in range(3):
                    neutral[sample, site, genotype] = 1.0
                    scoring[sample, site, genotype] = 1.0
                continue
            retained = misread_unordered(l0, l1, l2, allele_misread)
            for genotype in range(3):
                value = keep * retained[genotype] / background + epsilon
                neutral[sample, site, genotype] = value
                scoring[sample, site, genotype] = value


_READ_F32 = tuple(types.Array(types.float32, 3, "C", readonly=r) for r in (False, True))
_READ_OPERATORS = tuple(types.Array(types.float64, 4, "C", readonly=r) for r in (False, True))
_READ_STAY = tuple(types.Array(types.float32, 2, "C", readonly=r) for r in (False, True))
s32 = types.float32[:, ::1]

READ_CLASSES = 3
"""Classes of the read chain the correction reads (science.shared.reads at minor = 0): 0 reads of both homologues,
1 and 2 reads of one homologue only."""


@kernel(
    overloads=tuple(
        (view, b1, b1b, operators, s32)
        for view in _READ_F32
        for b1 in _READ_BOOL1
        for b1b in _READ_BOOL1
        for operators in _READ_OPERATORS
    ),
    parallel=True,
    cache=True,
    nogil=True,
)
def _read_stay(scoring, objective, uncorrected, operators, phi):
    """Fill ``phi`` float32[n, L] with phi of the module docstring for a sample batch: at each ACTIVE site of a sample
    (objective[site] and the sample's uncorrected centred likelihoods ``scoring`` float32[n, L, 3] informative), the
    mean of the two single-homologue diagonal entries of the class operators composed from its previous active
    site; 0 at its first active site, at inactive sites and for a sample with uncorrected[sample]. operators:
    float64 [L, n, 3, 3], the chain's operator entering each site from the site before it
    (ReadEmissionBuilder.site_operators); they are composed over the sites a sample skips."""
    samples, sites = phi.shape
    classes = operators.shape[2]
    for sample in prange(samples):
        for site in range(sites):
            phi[sample, site] = 0.0
        if uncorrected[sample] or classes != READ_CLASSES:
            continue
        carry = np.eye(classes)
        product = np.empty((classes, classes))
        previous = False
        for site in range(sites):
            if previous:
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
            if previous:
                phi[sample, site] = min(max(0.5 * (carry[1, 1] + carry[2, 2]), 0.0), 1.0)
            previous = True
            for a in range(classes):
                for b in range(classes):
                    carry[a, b] = 1.0 if a == b else 0.0


@kernel(
    overloads=tuple(
        (f64, q, stay, types.float64, types.float64, a32, types.int64[::1], types.float64[::1])
        for f64 in _READ_F64
        for q in _READ_LOO
        for stay in _READ_STAY
    ),
    parallel=True,
    cache=True,
    nogil=True,
)
def _apply_read_memory(likelihoods, cohort, stay, epsilon, allele_misread, scoring, corrected, total):
    """Rewrite in place the cells of the float32 centred view ``scoring`` [n, L, 3] that the read-sharing correction
    changes (module docstring): likelihoods float64[n, L, 3] the raw triples, cohort float32[n, L, 2] the
    leave-one-out homozygote frequencies, stay float32[n, L] phi (_read_stay). Every other cell is left as
    _fill_views wrote it. corrected int64[n] and total float64[n] receive each sample's corrected cells (the cells
    whose float32 values changed) and the sum of phi over them: the view carries the correction exactly when some
    sample's count is positive (AssemblyEvidence.corrected)."""
    samples, sites = stay.shape
    keep = 1.0 - epsilon
    for sample in prange(samples):
        looked_homozygous = False  # the sample's previous informative cell
        cells, mass = 0, 0.0
        for site in range(sites):
            v0, v1, v2 = scoring[sample, site]
            if v0 == 1.0 and v1 == 1.0 and v2 == 1.0:
                continue  # no evidence (unobserved, excluded, not kept, or exactly uninformative)
            l0 = likelihoods[sample, site, 0]
            l1 = likelihoods[sample, site, 1]
            l2 = likelihoods[sample, site, 2]
            best = l0 if l0 > l2 else l2
            looks = best > l1
            phi = np.float64(stay[sample, site])
            if phi > 0.0 and looks and l1 > 0.0 and looked_homozygous:
                l1 = l1 * math.exp(phi * math.log(best / l1))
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
            if not (v0 == v1 and v1 == v2):
                looked_homozygous = looks
        corrected[sample] = cells
        total[sample] = mass


@dataclass(frozen=True)
class ReadMemory:
    """What the scoring view's read-sharing correction reads beyond the likelihoods (module docstring).

    objective: bool[L] the contig sites the assembly objectives read (kept, some prepared row called).
    operators: (first, stop) -> (uncorrected bool[n], class operators float64[L, n, 3, 3]) of the samples
        [first, stop) at every contig site (ReadEmissionBuilder.site_operators of the three-class chain);
        uncorrected: the samples whose phi is 0 (they bypass the read state).
    report: receives dict(samples, deep, eligible, corrected, stay) once per built view (deep: the uncorrected
        samples; eligible: cells with phi > 0; corrected: cells whose values changed; stay: the sum of phi over
        them), or None.
    """

    objective: NDArray[np.bool_]
    operators: Callable[[int, int], tuple[np.ndarray, np.ndarray]]
    report: Callable[[dict], None] | None = None


def correct_scoring(likelihoods, loo, scoring, memory: ReadMemory, first: int, epsilon: float, allele_misread: float):
    """Apply the read-sharing correction to the rows ``scoring`` float32[n, L, 3] of the samples first .. first + n - 1
    (their raw triples ``likelihoods`` float64[n, L, 3] and leave-one-out laws ``loo`` float32[n, L, 2]); returns
    (deep samples, cells with phi > 0, corrected cells, sum of phi over them) of the batch."""
    rows = scoring.shape[0]
    deep, operators = memory.operators(first, first + rows)
    deep = np.ascontiguousarray(deep, dtype=np.bool_)
    stay = np.empty(scoring.shape[:2], dtype=np.float32)
    _read_stay(scoring, np.ascontiguousarray(memory.objective, dtype=np.bool_), deep,
               np.ascontiguousarray(operators, dtype=np.float64), stay)
    del operators
    corrected = np.zeros(rows, dtype=np.int64)
    total = np.zeros(rows, dtype=np.float64)
    _apply_read_memory(likelihoods, loo, stay, epsilon, allele_misread, scoring, corrected, total)
    return int(deep.sum()), int(np.count_nonzero(stay)), int(corrected.sum()), float(total.sum())


def _report(memory: ReadMemory, samples: int, parts) -> None:
    if memory.report is not None:
        deep, eligible, corrected, stay = (sum(part[k] for part in parts) for k in range(4))
        memory.report(dict(samples=int(samples), deep=deep, eligible=eligible, corrected=corrected, stay=stay))


def _borrowed(observed: np.ndarray) -> np.ndarray:
    """A read-only view of the input observed flags (the views' flags when every site is kept)."""
    view = observed.view()
    view.flags.writeable = False
    return view


def depth_row_keys(counts, observed, kept, *, map_work=map):
    """Unseeded SHA256 of each founder-visible int64 total-depth vector, for the rows of ``counts`` int[n, L, 2].

    Non-discovery and unobserved cells are zero. Canonical little-endian bytes make the exact
    integer content independent of machine byte order. Neither likelihoods nor sample labels enter.
    Depths are summed DEPTH_ROWS rows at a time to bound scratch storage; the caller
    supplies the ordered map over independent row hashes.
    """
    excluded = ~np.asarray(kept, dtype=bool)
    keys: list[bytes] = []
    for first in range(0, observed.shape[0], DEPTH_ROWS):
        stop = min(observed.shape[0], first + DEPTH_ROWS)
        depth = np.asarray(counts[first:stop]).sum(axis=2, dtype=np.int64).astype("<i8", copy=False)
        depth[~np.asarray(observed[first:stop], dtype=bool)] = 0
        depth[:, excluded] = 0
        rows = [np.ascontiguousarray(row) for row in depth]
        keys.extend(map_work(_sha256, rows))
        del depth, rows
    return tuple(keys)


DEPTH_ROWS = 32  # rows per evidence batch (scratch bound only)


def _sha256(row):
    return hashlib.sha256(row).digest()


@dataclass(frozen=True)
class SelectionEvidence:
    """Borrowed founder evidence: positions[L], float64 GL[N,L,3], observed[N,L]."""

    positions: NDArray[np.int64]
    likelihoods: CodedLikelihoods | NDArray[np.float64]
    observed: NDArray[np.bool_] | PairArray

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class AssemblyEvidence:
    """Exact neutral float64 and scoring float32 views on one contig's site axis.

    Neutral is the centred view itself (level planning and the linker read it); scoring is the centred view with
    the read-sharing correction of the module docstring (the joins' emissions, the count step, founder refinement
    and the exchanges read it), equal to neutral when the view was built without a read chain.
    Neutral may be released after the final join. Scoring and observation masks
    remain valid. No shared-memory handles or record readers enter this record.
    """

    positions: NDArray[np.int64]
    neutral: NDArray[np.float64] | None
    scoring: NDArray[np.float32]
    observed: NDArray[np.bool_]
    kept: NDArray[np.bool_]
    identity: str
    depth_keys: tuple[bytes, ...] | None = field(default=None, repr=False)
    cohort: NDArray[np.float64] | None = field(default=None, repr=False)
    """float64 [L, 3] the sites' cohort genotype frequencies (ContigEvidence.cohort_frequencies): the outlier law of
    the observation model (science.shared.observation)."""
    corrected: bool = False
    """Whether scoring carries the read-sharing correction: some cell of the view differs from the centred view (the
    float32 cast of neutral). The linker then reads neutral, and the join and the refinement surrogate charge the
    copying cost alone (science.assembly.parameters.path_strength). A view built without a read chain, or whose
    chain changed no cell (every sample bypasses the read state), is the centred view itself, bit for bit, and
    keeps the shared path divisor."""

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    @property
    def samples(self) -> int:
        return int(self.scoring.shape[0])

    @property
    def nbytes(self) -> int:
        keys = 0 if self.depth_keys is None else sum(map(len, self.depth_keys))
        neutral = 0 if self.neutral is None else self.neutral.nbytes
        cohort = 0 if self.cohort is None else self.cohort.nbytes
        return int(neutral + self.scoring.nbytes + self.observed.nbytes + keys + cohort)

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
        counts=None,
        depth_keys=None,
        cohort,
        loo,
        outlier_rate: float,
        allele_misread: float = 0.0,
        memory: ReadMemory | None = None,
    ) -> AssemblyEvidence:
        """Build the exact centred views (module docstring) from normalised likelihoods, their observed flags, the
        kept sites, the compact leave-one-out laws ``loo`` and the run's ``outlier_rate``. ``memory``: the read
        chain of the scoring view's read-sharing correction (None: scoring equals neutral, as before 4.35)."""
        loo = np.ascontiguousarray(loo, dtype=np.float32)
        epsilon = float(outlier_rate)
        if loo.shape != (*likelihoods.shape[:2], 2) or not 0.0 <= epsilon < 1.0:
            raise ValueError("assembly evidence needs every site's cohort genotype frequencies and a rate in [0, 1)")
        # The observed flags of the views are observed & kept: with every site kept they ARE the input flags, which
        # are then borrowed read-only instead of copied ([N, L] bool; 4.20 borrowed them on the same condition).
        borrow = isinstance(observed, np.ndarray) and bool(np.all(kept))
        if isinstance(likelihoods, CodedLikelihoods):
            neutral = np.empty(likelihoods.shape, dtype=np.float64)
            scoring = np.empty(likelihoods.shape, dtype=np.float32)
            seen = _borrowed(observed) if borrow else np.empty(observed.shape, dtype=np.bool_)
            if depth_keys is None and counts is not None:
                depth_keys = depth_row_keys(counts, observed, kept)
            # Gather and fill DEPTH_ROWS samples at a time so the sample-parallel kernel has
            # work for its team while the decoded slice stays small.
            kept_c = np.ascontiguousarray(kept)
            parts = []
            for first in range(0, likelihoods.shape[0], DEPTH_ROWS):
                stop = min(likelihoods.shape[0], first + DEPTH_ROWS)
                values = likelihoods.gather(slice(first, stop), slice(None))
                _fill_views(
                    values,
                    np.ascontiguousarray(observed[first:stop]),
                    kept_c,
                    loo[first:stop],
                    epsilon,
                    allele_misread,
                    neutral[first:stop],
                    scoring[first:stop],
                    np.empty((stop - first, likelihoods.shape[1]), dtype=np.bool_) if borrow else seen[first:stop],
                )
                if memory is not None:
                    parts.append(
                        correct_scoring(values, loo[first:stop], scoring[first:stop], memory, first, epsilon, allele_misread)
                    )
                del values
            changed = bool(parts) and sum(part[2] for part in parts) > 0
            if memory is not None:
                _report(memory, likelihoods.shape[0], parts)
            for array in (neutral, scoring) if borrow else (neutral, scoring, seen):
                declare_immutable(array)
            return cls(
                np.asarray(positions), neutral, scoring, seen, np.asarray(kept), str(identity), depth_keys, cohort=cohort,
                corrected=changed,
            )
        observed = dense_observed(observed)
        likelihoods = np.ascontiguousarray(likelihoods, dtype=np.float64)
        kept = np.ascontiguousarray(kept, dtype=np.bool_)
        observed = np.ascontiguousarray(observed, dtype=np.bool_)
        if depth_keys is None and counts is not None:
            depth_keys = depth_row_keys(counts, observed, kept)
        neutral = np.empty(likelihoods.shape, dtype=np.float64)
        scoring = np.empty(likelihoods.shape, dtype=np.float32)
        if borrow:
            # one sample-parallel call; its flags output is transient (the views keep the borrowed input flags)
            _fill_views(likelihoods, observed, kept, loo, epsilon, allele_misread, neutral, scoring, np.empty(observed.shape, np.bool_))
            seen = _borrowed(observed)
        else:
            seen = np.empty(observed.shape, dtype=np.bool_)
            _fill_views(likelihoods, observed, kept, loo, epsilon, allele_misread, neutral, scoring, seen)
        changed = False
        if memory is not None:
            # DEPTH_ROWS samples at a time: the chain's operators are 72 bytes per sample-site
            parts = [
                correct_scoring(
                    likelihoods[first : first + DEPTH_ROWS], loo[first : first + DEPTH_ROWS],
                    scoring[first : first + DEPTH_ROWS], memory, first, epsilon, allele_misread,
                )
                for first in range(0, likelihoods.shape[0], DEPTH_ROWS)
            ]
            _report(memory, likelihoods.shape[0], parts)
            changed = sum(part[2] for part in parts) > 0
        for array in (neutral, scoring) if borrow else (neutral, scoring, seen):
            declare_immutable(array)  # owned and filled once
        return cls(
            np.asarray(positions), neutral, scoring, seen, kept, str(identity), depth_keys, cohort=cohort,
            corrected=changed,
        )

    @classmethod
    def from_contig(
        cls, evidence, identity: str, *, outlier_rate: float, allele_misread: float = 0.0, counts=None, depth_keys=None
    ) -> AssemblyEvidence:
        """Mask founder-excluded samples before hashing exact observed total depths; ``outlier_rate`` the run's rate
        before the calibration barrier."""
        counts = evidence.counts if counts is None else counts
        source = replace(evidence, counts=None) if evidence.counts is not None else evidence
        founder = source.founder_view()
        return cls.from_likelihoods(
            founder.positions,
            founder.likelihoods,
            founder.observed,
            founder.discovery_sites,
            identity,
            counts=counts,
            depth_keys=depth_keys,
            cohort=evidence.cohort_frequencies,
            loo=evidence.loo_frequencies,
            outlier_rate=outlier_rate, allele_misread=allele_misread,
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
    depth_keys: tuple[bytes, ...] | None
    cohort: NDArray[np.float64]
    loo: NDArray[np.float32]
    outlier_rate: float
    allele_misread: float = 0.0

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def __call__(self, memory: ReadMemory | None = None) -> AssemblyEvidence:
        """The views; ``memory``: the read chain of the scoring view's read-sharing correction (assembly's roles
        pass it; local selection reads the uncorrected views)."""
        return AssemblyEvidence.from_likelihoods(
            self.positions,
            self.likelihoods,
            self.observed,
            self.kept,
            self.identity,
            depth_keys=self.depth_keys,
            cohort=self.cohort,
            loo=self.loo,
            outlier_rate=self.outlier_rate, allele_misread=self.allele_misread, memory=memory,
        )
