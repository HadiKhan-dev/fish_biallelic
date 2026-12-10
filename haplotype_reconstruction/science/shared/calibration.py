"""Calibration of a local panel's search posterior against held-out carriers and failed sites (releases 4.36, 4.38).

The posterior P(ALT) that discovery and local selection store for a founder allele is the release kernel's evidence
sum E over the allele's informative carriers, read as log odds (science.discovery.release). Two things make it
overconfident on known truth (lab436 s_calib, docs/methods/discovery.md#di30): carriers that are not what the
search assigned (a chimeric row, a wrong state, a contaminated read set) contribute log-likelihood ratios that are not
independent evidence about the allele, and a whole site can be outside the panel's model (a paralogue, a systematic
error, an unexplained founder), where no carrier count makes a call right. This module estimates both from the data
of the panel itself, without truth, and maps the stored posterior through them.

Held-out carriers (the confidence map). For every informative carrier n of a cell the rest of the cell's evidence is
E_-n = E - d_n, and d_n is that carrier's log-likelihood ratio (ALT against REF); carriers with |d_n| <= cell_tie or
|E_-n| <= cell_tie (guarding floating-point cancellation) are excluded. If the evidence were calibrated, the
probability h that the allele is the one E_-n favours would satisfy P(d_n | h) = h L(d_n | right) +
(1 - h) L(d_n | wrong), i.e. the aligned ratio a_n = d_n sign(E_-n) has the law with likelihood ratio e^a between the
two cases. In each bin of |E_-n| the maximum-likelihood logit u = logit h in [0, CALIBRATION_LOGIT_MAX] maximises
    sum_n [-logaddexp(0, u) + logaddexp(0, u + a_n)]
(the marginal of a_n under the two-point mixture, up to the a_n-only factor), read from a weighted histogram of
(|E_-n|, a_n). The map from |E| to logit h is the exact continuous isotonic maximum-likelihood fit (pool-adjacent-
violators): adjacent bins that violate monotonicity are pooled and their summed log-likelihood profile is re-maximised
by bisection on its cancellation-free scaled derivative (strictly concave in h, so this is the exact constrained
maximum, without discrete logit-grid rounding, and a flat bin carries almost no weight in its block). A cell reads
its bin from the swap-symmetric tail magnitude |logit P| = log(1 - q) - log(q) with q = min(P, 1 - P).

Failed sites (the site term). At every kept site the panel's assignments explain the observed samples with
log-likelihood log P(D | panel); the cohort law (each sample a random cohort member, science.shared.misfit) explains
them with log P(D | cohort). llr = log P(D | cohort) - log P(D | panel). A two-class mixture over sites, a share s of
sites outside the panel's model whose data follow the cohort law, gives the posterior that a site failed,
phi = s e^llr / (s e^llr + 1 - s), with s its maximum-likelihood value by EM. At a failed site a founder allele is
drawn toward the site's cohort ALT frequency f, clipped to preserve allele polarity and never inflate confidence
above P_map (nor invent calls from f when P_map = 1/2):

    mixed = (1 - phi) P_map(ALT) + phi f,
    P_calibrated(ALT) = clip(mixed, 1/2, P_map)  if P_map > 1/2,
                        clip(mixed, P_map, 1/2)  if P_map < 1/2,
                        1/2                      if P_map = 1/2.

Swap equivariance. Exchanging REF and ALT maps P to 1 - P, f to 1 - f, leaves undetermined P = 1/2 cells at -1
(scored as cohort draws, eliminating the P = f = 1/2 asymmetry), keeps all state-score and carrier sums bitwise
symmetric, breaks state-assignment near-ties within BlockQuanta.floors().sample (2^-13 nats), guards |E_-n| against
cancellation at cell_tie, and leaves llr and aligned ratios invariant, so the calibrated posterior is strictly
0/1-swap-equivariant. Every term is linear in K (the assignments take O(K^2) pair scores per sample, below O(K^3)).

The assignments are each sample's best diploid state given the panel's MAP rows: a row pair, one row and one
unexplained copy, or two unexplained copies (the unexplained copy's law of science.shared.misfit), an unexplained copy
paying discovery's entry cost PATH_DIVISOR x log((1 - w) / (K w)) for the contig's estimated mass w. No switching
inside a block: within a block the evidence is read per state, as the release kernel reads it.

Owns no I/O, scheduling or storage; stages.inputs.calibration applies it to the panels assembly reads.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ...core.ties import BlockQuanta
from .parameters import (
    CALIBRATION_EVIDENCE_EDGES,
    CALIBRATION_LOGIT_MAX,
    CALIBRATION_TERM_EDGES,
    PATH_DIVISOR,
)

__all__ = [
    "BlockTerms", "CalibrationFit", "unknown_entry_cost", "map_rows", "assign_states", "block_terms", "pooled_terms",
    "fit_calibration", "calibrate", "calibrate_rows",
]

_FLOOR = 1e-300  # the smallest likelihood a logarithm reads (an unobserved or impossible cell), numerical only
_FAILURE_START = 1e-3  # EM start of the failed-site share s; the EM's fixed point does not depend on it
_FAILURE_ITERATIONS = 500
_FAILURE_TOLERANCE = 1e-14
_FAILURE_BOUNDS = (1e-12, 0.5)  # s stays a proper minority share; 1e-12 only keeps log s finite
_SAMPLE_TIE = float(BlockQuanta.floors().sample)  # 2^-13 nats: state-assignment tie quantum in assign_states
_PAVA_BISECTION_STEPS = 52  # CALIBRATION_LOGIT_MAX / 2^52 ~ 6.7e-15 nats (< 1e-12 target)

_TERM_CENTRES = np.concatenate([
    [CALIBRATION_TERM_EDGES[1] - 0.5 * (CALIBRATION_TERM_EDGES[2] - CALIBRATION_TERM_EDGES[1])],
    0.5 * (CALIBRATION_TERM_EDGES[1:-2] + CALIBRATION_TERM_EDGES[2:-1]),
    [CALIBRATION_TERM_EDGES[-2] + 0.5 * (CALIBRATION_TERM_EDGES[-2] - CALIBRATION_TERM_EDGES[-3])],
])
_TERM_EA = np.exp(_TERM_CENTRES)
_TERM_EXPM1 = np.expm1(_TERM_CENTRES)
for _arr in (_TERM_CENTRES, _TERM_EA, _TERM_EXPM1):
    _arr.setflags(write=False)
del _arr


@dataclass(frozen=True)
class BlockTerms:
    """One block's calibration statistics, from its panel's MAP rows and the block's evidence.

    heldout: float64[nE, nD] counts of informative carriers by (|E_-n| bin, aligned d_n bin) over the bins
    CALIBRATION_EVIDENCE_EDGES x CALIBRATION_TERM_EDGES (shared parameters); site_llr: float64[L_kept] per kept site,
    log P(observed samples | cohort law) - log P(observed samples | assigned states) (nats; 0 where no sample is
    observed); site_frequency: float64[L_kept] the site's cohort ALT frequency (mean over samples of q2 + q1 / 2)."""

    heldout: NDArray[np.float64]
    site_llr: NDArray[np.float64]
    site_frequency: NDArray[np.float64]


@dataclass(frozen=True)
class CalibrationFit:
    """The fitted calibration of one set of panels (a contig's selected panels of one round).

    map_logit: float64[nE] continuous isotonic MLE of logit P(MAP allele right) in [0, CALIBRATION_LOGIT_MAX] for a
    stored |logit P(ALT)| in each bin of CALIBRATION_EVIDENCE_EDGES, non-decreasing; empty when no carrier was held
    out (then the stored posterior is kept and only the site term acts). failure_rate: s, the maximum-likelihood share
    of failed sites (0 without sites). carriers: the held-out carriers the map was fitted on; sites: the kept sites s
    was fitted on."""

    map_logit: NDArray[np.float64]
    failure_rate: float
    carriers: float
    sites: int
    bins: int = field(default=0)

    def summary(self) -> dict:
        """A JSON-safe record of the fit (a run summary's diagnostic)."""
        return dict(
            map_logit=[round(float(value), 6) for value in self.map_logit],
            failure_rate=float(self.failure_rate), carriers=float(self.carriers), sites=int(self.sites),
            fitted_bins=int(self.bins),
        )


def _allele_frequencies(cohort: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bitwise REF/ALT swap-symmetric (ALT frequency f, REF frequency 1 - f) from homozygote shares (q0, q2)."""
    q0, q2 = cohort[..., 0], cohort[..., 1]
    half_q1 = 0.5 * np.maximum(0.0, 1.0 - (q0 + q2))
    return np.clip(q2 + half_q1, 0.0, 1.0), np.clip(q0 + half_q1, 0.0, 1.0)


def unknown_entry_cost(k: int, unknown_mass: float) -> float:
    """Nats an unexplained copy pays against a panel row: discovery's entry cost PATH_DIVISOR x
    log((1 - w) / (K w)) for K rows and the contig's unexplained-copy mass w in (0, 1), unclipped as
    FixedKWorkspace.unknown_entry (a credit once the unexplained copy is the likelier label, w > 1 / (K + 1))."""
    w = float(unknown_mass)
    if not 0.0 < w < 1.0:
        raise ValueError("the unexplained copy's mass lies in (0, 1)")
    return PATH_DIVISOR * math.log((1.0 - w) / (max(int(k), 1) * w))


def map_rows(
    alt_probability: NDArray, frequency: NDArray | None = None
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """The panel's MAP rows at its kept sites and which rows carry any allele.

    alt_probability: float[K, L_kept] stored P(ALT); frequency: unused, retained optional for caller compatibility. A
    cell is ALT (1) when P > 1/2, REF (0) when P < 1/2, and undetermined (-1) when P == 1/2 (an allele the search left
    undetermined), so exchanging REF and ALT maps 0 <-> 1 and leaves -1 unchanged at every site frequency (including
    f = 1/2). Returns rows int64[K, L_kept] in {-1, 0, 1} and informative bool[K]: False for a row whose every cell
    is undetermined, which takes no sample's copy."""
    del frequency
    p = np.asarray(alt_probability, dtype=np.float64)
    rows = np.where(p > 0.5, 1, np.where(p < 0.5, 0, -1)).astype(np.int64)
    informative = (rows >= 0).any(axis=1) if p.shape[1] else np.zeros(p.shape[0], dtype=bool)
    return rows, informative


def assign_states(
    log_likelihoods: NDArray[np.float64],
    cohort: NDArray[np.float64],
    rows: NDArray[np.int64],
    entry: float,
    sample_tie: float = _SAMPLE_TIE,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Each sample's best diploid state given the MAP rows, and the per-site log-likelihoods the site term reads.

    log_likelihoods: finite float64[N, L, 3] log genotype likelihoods (unobserved cells log 1/3); cohort: float64[N, L, 2]
    homozygote shares (q0, q2) of each cell's cohort law; rows: int[K, L] in {-1, 0, 1} (-1 undetermined, scored as an
    unexplained/cohort-draw allele); entry: unknown_entry_cost; sample_tie: tie quantum (default
    BlockQuanta.floors().sample = 2^-13 nats). Scores: a row pair a <= b sums per-site log L(h_a + h_b) where both
    alleles are known, log((1 - f) L(a) + f L(a + 1)) where one allele a is known and the other is -1, and the cohort
    law where both are -1; a row a and an unexplained copy sums per-site one-known / cohort log-likelihoods minus
    entry; two unexplained copies sum cohort log-likelihoods minus 2 entry. All sums are arranged symmetrically in REF
    and ALT, and the first state within sample_tie of each sample's maximum score wins. Returns first, second
    int64[N] with first <= second and K for an unexplained copy, panel float64[N, L] the chosen state's per-site
    log-likelihood, cohort_ll float64[N, L] the cohort law's."""
    logl = np.asarray(log_likelihoods, dtype=np.float64)
    cohort = np.asarray(cohort, dtype=np.float64)
    n, length, _ = logl.shape
    h = np.asarray(rows, dtype=np.int64)
    k = h.shape[0]
    q0, q2 = cohort[..., 0], cohort[..., 1]
    q1 = np.clip(1.0 - (q0 + q2), 0.0, 1.0)
    e0, e1, e2 = np.exp(logl[..., 0]), np.exp(logl[..., 1]), np.exp(logl[..., 2])
    cohort_ll = np.log(np.clip((q0 * e0 + q2 * e2) + q1 * e1, _FLOOR, None))
    f, not_f = _allele_frequencies(cohort)
    log_f = np.log(np.clip(f, _FLOOR, 1.0))
    log_not_f = np.log(np.clip(not_f, _FLOOR, 1.0))
    # one known allele (0 or 1) paired with a cohort draw: (1 - f) L(a) + f L(a + 1)
    one_ref = np.logaddexp(log_not_f + logl[..., 0], log_f + logl[..., 1])
    one_alt = np.logaddexp(log_not_f + logl[..., 1], log_f + logl[..., 2])
    first_index, second_index = np.triu_indices(k)
    scores = [np.empty((n, 0))]
    has_undet = bool((h < 0).any()) if k else False
    if k:
        if not has_undet:
            dosage = h[first_index] + h[second_index]  # S x L
            p0 = logl[:, :, 0] @ (dosage == 0).T.astype(np.float64)
            p1 = logl[:, :, 1] @ (dosage == 1).T.astype(np.float64)
            p2 = logl[:, :, 2] @ (dosage == 2).T.astype(np.float64)
            pair = (p0 + p2) + p1
            single = one_ref @ (h == 0).T.astype(np.float64) + one_alt @ (h == 1).T.astype(np.float64)
        else:
            ha, hb = h[first_index], h[second_index]
            both_known = (ha >= 0) & (hb >= 0)
            one_known = (ha >= 0) ^ (hb >= 0)
            both_undet = (ha < 0) & (hb < 0)
            dosage = np.where(both_known, ha + hb, -1)
            known_allele = np.where(ha >= 0, ha, hb)
            p0 = logl[:, :, 0] @ (dosage == 0).T.astype(np.float64)
            p1 = logl[:, :, 1] @ (dosage == 1).T.astype(np.float64)
            p2 = logl[:, :, 2] @ (dosage == 2).T.astype(np.float64)
            pr = one_ref @ (one_known & (known_allele == 0)).T.astype(np.float64)
            pa = one_alt @ (one_known & (known_allele == 1)).T.astype(np.float64)
            pu = cohort_ll @ both_undet.T.astype(np.float64)
            pair = ((p0 + p2) + p1) + (pr + pa) + pu
            single = (
                (one_ref @ (h == 0).T.astype(np.float64) + one_alt @ (h == 1).T.astype(np.float64))
                + cohort_ll @ (h < 0).T.astype(np.float64)
            )
        scores = [pair, single - entry]
    scores.append((cohort_ll.sum(axis=1) - 2.0 * entry)[:, None])
    all_scores = np.concatenate(scores, axis=1)
    tie = float(sample_tie)
    if tie > 0.0:
        best = np.argmax(all_scores >= all_scores.max(axis=1, keepdims=True) - tie, axis=1)
    else:
        best = np.argmax(all_scores, axis=1)
    pairs = len(first_index)
    first = np.full(n, k, dtype=np.int64)
    second = np.full(n, k, dtype=np.int64)
    is_pair = best < pairs
    first[is_pair], second[is_pair] = first_index[best[is_pair]], second_index[best[is_pair]]
    is_single = (best >= pairs) & (best < pairs + k)
    first[is_single] = best[is_single] - pairs
    extended = np.vstack([h, np.full((1, length), -1, dtype=np.int64)])
    panel = cohort_ll.copy()
    if is_pair.any():
        ha_p, hb_p = extended[first[is_pair]], extended[second[is_pair]]
        sub = logl[is_pair]
        if not has_undet:
            dose = ha_p + hb_p
            panel[is_pair] = np.take_along_axis(sub, dose[..., None], axis=2)[..., 0]
        else:
            both_known = (ha_p >= 0) & (hb_p >= 0)
            one_known = (ha_p >= 0) ^ (hb_p >= 0)
            out_p = cohort_ll[is_pair].copy()
            if both_known.any():
                vals = np.take_along_axis(sub, np.where(both_known, ha_p + hb_p, 0)[..., None], axis=2)[..., 0]
                out_p = np.where(both_known, vals, out_p)
            if one_known.any():
                known_allele = np.where(ha_p >= 0, ha_p, hb_p)
                out_p = np.where(one_known, np.where(known_allele == 0, one_ref[is_pair], one_alt[is_pair]), out_p)
            panel[is_pair] = out_p
    if is_single.any():
        allele = extended[first[is_single]]
        panel[is_single] = np.where(
            allele == 0, one_ref[is_single], np.where(allele == 1, one_alt[is_single], cohort_ll[is_single])
        )
    return first, second, panel, cohort_ll


def _carriers(first: NDArray[np.int64], second: NDArray[np.int64], k: int):
    """(founder, sample, partner) int64 arrays of every carrier of a panel row, founder-major: a homozygous state
    a = b < K is one carrier with partner a, a heterozygous pair two carriers, a row with an unexplained copy one
    carrier with partner K."""
    samples = np.arange(len(first), dtype=np.int64)
    known_first = first < k
    known_second = (second < k) & (second != first)
    founder = np.concatenate([first[known_first], second[known_second]])
    sample = np.concatenate([samples[known_first], samples[known_second]])
    partner = np.concatenate([second[known_first], first[known_second]])
    order = np.lexsort((sample, founder))
    return founder[order], sample[order], partner[order]


def _bin(edges: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Bin index of each value for ascending ``edges`` whose ends cover every finite value ([a, b) bins)."""
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def block_terms(
    likelihoods: NDArray[np.float64],
    observed: NDArray[np.bool_],
    cohort: NDArray[np.float64],
    alt_probability: NDArray,
    unknown_mass: float,
    cell_tie: float,
    sample_tie: float = _SAMPLE_TIE,
) -> BlockTerms:
    """One block's held-out carrier histogram, site log-likelihood ratios and site frequencies.

    likelihoods: float64[N, L, 3] genotype likelihoods at the panel's kept sites, as discovery reads them (mixed with
    the run's outlier rate and allele misread); observed: bool[N, L]; cohort: float64[N, L, 2] each cell's
    leave-one-out cohort homozygote shares; alt_probability: float[K, L] the panel's stored P(ALT) at its kept sites;
    unknown_mass: the contig's unexplained-copy mass; cell_tie: the release kernel's cell tie (a carrier with |d| or
    rest |E_-n| at most this is uninformative, core.ties.BlockQuanta.cell); sample_tie: state-assignment tie quantum
    (default BlockQuanta.floors().sample). A carrier's ratio d = log L(ALT) - log L(REF) holds the partner's allele
    fixed (a homozygous state compares the two homozygotes; an unexplained or undetermined partner draws its allele
    from the cell's cohort frequency), as the release kernel's carrier contributions do; each carrier counts once."""
    lik = np.array(likelihoods, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    cohort = np.asarray(cohort, dtype=np.float64)
    lik[~observed] = 1.0 / 3.0
    f_all, not_f_all = _allele_frequencies(cohort)
    frequency = np.ascontiguousarray(np.mean(f_all, axis=0))
    n_e, n_d = len(CALIBRATION_EVIDENCE_EDGES) - 1, len(CALIBRATION_TERM_EDGES) - 1
    rows, informative = map_rows(alt_probability)
    rows = rows[informative]
    k = rows.shape[0]
    logl = np.log(np.clip(lik, _FLOOR, None))
    first, second, panel, cohort_ll = assign_states(
        logl, cohort, rows, unknown_entry_cost(k, unknown_mass), sample_tie=sample_tie
    )
    site_llr = np.where(observed, cohort_ll - panel, 0.0).sum(axis=0)
    heldout = np.zeros((n_e, n_d))
    founder, sample, partner = _carriers(first, second, k)
    if len(founder):
        g = np.clip(lik[sample], _FLOOR, None)  # m x L x 3
        f = f_all[sample]
        not_f = not_f_all[sample]
        own = partner == founder
        partner_allele = np.vstack([rows, np.full((1, rows.shape[1]), -1, dtype=np.int64)])[partner]  # m x L
        unknown_partner = (~own[:, None]) & ((partner >= k)[:, None] | (partner_allele < 0))
        # REF and ALT likelihoods of the carrier's founder allele, the partner's allele fixed
        ref = np.where(partner_allele == 0, g[..., 0], g[..., 1])
        alt = np.where(partner_allele == 0, g[..., 1], g[..., 2])
        ref = np.where(unknown_partner, not_f * g[..., 0] + f * g[..., 1], ref)
        alt = np.where(unknown_partner, not_f * g[..., 1] + f * g[..., 2], alt)
        ref = np.where(own[:, None], g[..., 0], ref)
        alt = np.where(own[:, None], g[..., 2], alt)
        d = np.where(observed[sample], np.log(alt) - np.log(ref), 0.0)
        d = np.where(np.abs(d) > float(cell_tie), d, 0.0)
        starts = np.flatnonzero(np.r_[True, founder[1:] != founder[:-1]])
        evidence = np.add.reduceat(d, starts, axis=0)  # rows with carriers x L
        group = np.cumsum(np.r_[False, founder[1:] != founder[:-1]])
        rest = evidence[group] - d
        keep = (d != 0.0) & (np.abs(rest) > float(cell_tie))
        aligned = (d * np.sign(rest))[keep]
        cells = _bin(CALIBRATION_EVIDENCE_EDGES, np.abs(rest[keep])) * n_d + _bin(CALIBRATION_TERM_EDGES, aligned)
        heldout = np.bincount(cells, minlength=n_e * n_d).astype(np.float64).reshape(n_e, n_d)
    return BlockTerms(heldout, np.ascontiguousarray(site_llr), frequency)


def pooled_terms(terms: Iterable[BlockTerms]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(heldout float64[nE, nD] summed, site_llr float64[sum L] concatenated) over blocks: what fit_calibration
    reads for a set of panels."""
    n_e, n_d = len(CALIBRATION_EVIDENCE_EDGES) - 1, len(CALIBRATION_TERM_EDGES) - 1
    heldout = np.zeros((n_e, n_d))
    llr = []
    for item in terms:
        heldout += item.heldout
        llr.append(item.site_llr)
    return heldout, np.concatenate(llr) if llr else np.zeros(0)


def _failure_rate(site_llr: NDArray[np.float64]) -> float:
    """Maximum-likelihood share s of failed sites by EM over the two-class mixture of site log-likelihood ratios."""
    llr = np.asarray(site_llr, dtype=np.float64)
    if llr.size == 0:
        return 0.0
    s = _FAILURE_START
    for _ in range(_FAILURE_ITERATIONS):
        a = math.log(s) + llr
        posterior = np.exp(a - np.logaddexp(a, math.log1p(-s)))
        updated = float(np.clip(posterior.mean(), *_FAILURE_BOUNDS))
        if abs(updated - s) < _FAILURE_TOLERANCE:
            s = updated
            break
        s = updated
    return s


def _solve_profile_mle(counts_row: NDArray[np.float64], u_hi: float = CALIBRATION_LOGIT_MAX) -> float:
    """Exact continuous maximiser u in [0, u_hi] of sum_j c_j [-logaddexp(0, u) + logaddexp(0, u + a_j)].

    The profile is strictly concave in h = 1 / (1 + e^-u), so the scaled derivative
    g(u) = (1 + e^u) L'(u) = h dL/dh = sum_j c_j expm1(a_j) / (e^(a_j) + e^-u) is cancellation-free across the term
    bin centres and shares the exact sign of dL/dh everywhere (positive below the unique optimum, negative above it).
    Bisection converges to within u_hi / 2^_PAVA_BISECTION_STEPS (< 1e-14 nats)."""
    nz = counts_row > 0.0
    if not nz.any():
        return 0.0
    w = counts_row[nz] * _TERM_EXPM1[nz]
    ea = _TERM_EA[nz]
    if float(np.dot(w, 1.0 / (ea + 1.0))) <= 0.0:
        return 0.0
    u_max = float(u_hi)
    if float(np.dot(w, 1.0 / (ea + math.exp(-u_max)))) >= 0.0:
        return u_max
    lo, hi = 0.0, u_max
    for _ in range(_PAVA_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if float(np.dot(w, 1.0 / (ea + math.exp(-mid)))) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_calibration(heldout: NDArray[np.float64], site_llr: NDArray[np.float64]) -> CalibrationFit:
    """The confidence map from a held-out carrier histogram and the failed-site share from site log-likelihood
    ratios (module docstring). Each |E_-n| bin with carriers has the log-likelihood profile sum count [-logaddexp(0, u)
    + logaddexp(0, u + a)] over continuous logit h = u in [0, CALIBRATION_LOGIT_MAX], at the aligned bins' centres; the
    map is the exact continuous isotonic maximum-likelihood fit (pool-adjacent-violators re-maximising each pooled
    block's summed profile by bisection on its derivative), and an empty bin takes the value of the nearest fitted bin
    below it (above it for bins below the first fitted one)."""
    counts = np.asarray(heldout, dtype=np.float64)
    weights = counts.sum(axis=1)
    fitted = weights > 0
    if not fitted.any():
        return CalibrationFit(np.zeros(0), _failure_rate(site_llr), 0.0, int(np.size(site_llr)), 0)
    blocks: list[tuple[NDArray[np.float64], float, int]] = []  # (summed counts, exact logit MLE, bins)
    for row in counts[fitted]:
        blocks.append((row, _solve_profile_mle(row), 1))
        while len(blocks) > 1 and blocks[-2][1] > blocks[-1][1]:
            later, earlier = blocks.pop(), blocks.pop()
            summed = earlier[0] + later[0]
            blocks.append((summed, _solve_profile_mle(summed), earlier[2] + later[2]))
    values = np.full(len(weights), np.nan)
    values[fitted] = np.array([u for _counts, u, count in blocks for _ in range(count)], dtype=np.float64)
    last = values[fitted][0]
    for index in range(len(values)):
        if np.isnan(values[index]):
            values[index] = last
        last = values[index]
    return CalibrationFit(values, _failure_rate(site_llr), float(weights.sum()), int(np.size(site_llr)),
                          int(fitted.sum()))


def calibrate(
    alt_probability: NDArray, site_llr: NDArray, site_frequency: NDArray, fit: CalibrationFit
) -> NDArray[np.float64]:
    """float64[K, L_kept]: the calibrated P(ALT) of a panel's kept cells.

    alt_probability: float[K, L_kept] stored P(ALT); site_llr, site_frequency: float64[L_kept] from block_terms;
    fit: the panels' CalibrationFit. P_map = the bin's h for the MAP allele (P > 1/2: h; P < 1/2: 1 - h; P = 1/2 stays
    1/2), read at the swap-symmetric tail magnitude |logit P| = log(1 - q) - log(q) with q = min(P, 1 - P), or the
    stored P without a map. With failed-site posterior phi, the cohort mixture mixed = (1 - phi) P_map + phi f is
    clipped to [1/2, P_map] when P_map > 1/2, [P_map, 1/2] when P_map < 1/2, and 1/2 when P_map = 1/2, eliminating
    polarity flips and failed-site confidence inflation while remaining strictly REF/ALT swap-equivariant."""
    p = np.asarray(alt_probability, dtype=np.float64)
    if fit.map_logit.size:
        q = np.clip(np.minimum(p, 1.0 - p), 0.0, 0.5)
        with np.errstate(divide="ignore"):
            magnitude = np.log1p(-q) - np.log(q)
        right = 1.0 / (1.0 + np.exp(-fit.map_logit[_bin(CALIBRATION_EVIDENCE_EDGES, magnitude)]))
        mapped = np.where(p > 0.5, right, np.where(p < 0.5, 1.0 - right, 0.5))
    else:
        mapped = p
    s = float(fit.failure_rate)
    if s <= 0.0:
        return np.array(mapped, dtype=np.float64)
    if s >= 1.0:
        phi = np.ones(np.shape(site_llr), dtype=np.float64)
    else:
        llr = np.asarray(site_llr, dtype=np.float64)
        a = math.log(s) + llr
        with np.errstate(invalid="ignore"):
            phi = np.where(np.isposinf(llr), 1.0, np.exp(a - np.logaddexp(a, math.log1p(-s))))
    mixed = (1.0 - phi)[None, :] * mapped + (phi * np.asarray(site_frequency, dtype=np.float64))[None, :]
    return np.where(
        mapped > 0.5,
        np.clip(mixed, 0.5, mapped),
        np.where(mapped < 0.5, np.clip(mixed, mapped, 0.5), 0.5),
    )


def calibrate_rows(alt_probability: NDArray, kept: NDArray, terms: BlockTerms, fit: CalibrationFit) -> NDArray:
    """float64[K, L]: a panel's P(ALT) on its full block axis with the kept cells calibrated (``calibrate``) and the
    other cells unchanged. alt_probability float[K, L]; kept bool[L]; terms the block's BlockTerms."""
    result = np.array(alt_probability, dtype=np.float64)
    kept = np.asarray(kept, dtype=bool)
    if result.shape[0] and kept.any():
        result[:, kept] = calibrate(result[:, kept], terms.site_llr, terms.site_frequency, fit)
    return result
