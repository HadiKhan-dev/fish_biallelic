"""Calibration of a local panel's search posterior against held-out carriers and failed sites (release 4.36).

The posterior P(ALT) that discovery and local selection store for a founder allele is the release kernel's evidence
sum E over the allele's informative carriers, read as log odds (science.discovery.release). Two things make it
overconfident on known truth (lab436 s_calib, docs/methods/discovery.md#di30): carriers that are not what the
search assigned (a chimeric row, a wrong state, a contaminated read set) contribute log-likelihood ratios that are not
independent evidence about the allele, and a whole site can be outside the panel's model (a paralogue, a systematic
error, an unexplained founder), where no carrier count makes a call right. This module estimates both from the data
of the panel itself, without truth, and maps the stored posterior through them.

Held-out carriers (the confidence map). For every informative carrier n of a cell the rest of the cell's evidence is
E_-n = E - d_n, and d_n is that carrier's log-likelihood ratio (ALT against REF). If the evidence were calibrated,
the probability h that the allele is the one E_-n favours would satisfy P(d_n | h) = h L(d_n | right) +
(1 - h) L(d_n | wrong), i.e. the aligned ratio a_n = d_n sign(E_-n) has the law with likelihood ratio e^a between the
two cases. In each bin of |E_-n| the maximum-likelihood h is the argmax over h of
    sum_n [log(1 - h) + log(1 + h / (1 - h) e^(a_n))]
(the marginal of a_n under the two-point mixture, up to the a_n-only factor), read from a weighted histogram of
(|E_-n|, a_n). The map from |E| to logit h is the isotonic maximum-likelihood fit: adjacent bins that violate the
order are pooled and their summed log-likelihood profiles re-maximised (each profile is concave in h, so this is the
constrained maximum, and a bin whose profile is flat carries almost no weight in its block). A cell of stored
|logit P| in a bin reads the bin's h for its MAP allele. A carrier is held out; the cell itself is not, so the map is
the held-out reading of the evidence the stored posterior summed.

Failed sites (the site term). At every kept site the panel's assignments explain the observed samples with
log-likelihood log P(D | panel); the cohort law (each sample a random cohort member, science.shared.misfit) explains
them with log P(D | cohort). llr = log P(D | cohort) - log P(D | panel). A two-class mixture over sites, a share s of
sites outside the panel's model whose data follow the cohort law, gives the posterior that a site failed,
phi = s e^llr / (s e^llr + 1 - s), with s its maximum-likelihood value by EM. At a failed site a founder allele is a
draw from the cohort: ALT with the site's cohort frequency f (science.shared.misfit.site_frequency).

    P_calibrated(ALT) = (1 - phi) P_map(ALT) + phi f.

Exchanging REF and ALT maps P to 1 - P, f to 1 - f and leaves llr and the aligned ratios unchanged, so the result is
equivariant. Every term is linear in K (the assignments take O(K^2) pair scores per sample, below the O(K^3) bound).

The assignments are each sample's best diploid state given the panel's MAP rows: a row pair, one row and one
unexplained copy, or two unexplained copies (the unexplained copy's law of science.shared.misfit), an unexplained copy
paying discovery's entry cost PATH_DIVISOR x log((1 - w) / (K w)) for the contig's estimated mass w. No
switching inside a block: within a block the evidence is read per state, as the release kernel reads it.

Owns no I/O, scheduling or storage; stages.inputs.calibration applies it to the panels assembly reads.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .misfit import alt_frequency, site_frequency
from .parameters import (
    CALIBRATION_EVIDENCE_EDGES,
    CALIBRATION_LOGIT_GRID,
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

    map_logit: float64[nE] logit of P(MAP allele right) for a stored |logit P(ALT)| in each bin of
    CALIBRATION_EVIDENCE_EDGES, non-decreasing; empty when no carrier was held out (then the stored posterior is
    kept and only the site term acts). failure_rate: s, the maximum-likelihood share of failed sites (0 without
    sites). carriers: the held-out carriers the map was fitted on; sites: the kept sites s was fitted on."""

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


def unknown_entry_cost(k: int, unknown_mass: float) -> float:
    """Nats an unexplained copy pays against a panel row: discovery's entry cost PATH_DIVISOR x
    log((1 - w) / (K w)) for K rows and the contig's unexplained-copy mass w in (0, 1), unclipped as
    FixedKWorkspace.unknown_entry (a credit once the unexplained copy is the likelier label, w > 1 / (K + 1))."""
    w = float(unknown_mass)
    if not 0.0 < w < 1.0:
        raise ValueError("the unexplained copy's mass lies in (0, 1)")
    return PATH_DIVISOR * math.log((1.0 - w) / (max(int(k), 1) * w))


def map_rows(alt_probability: NDArray, frequency: NDArray) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """The panel's MAP rows at its kept sites and which rows carry any allele.

    alt_probability: float[K, L_kept] stored P(ALT); frequency: float64[L_kept] cohort ALT frequency. A cell is ALT
    when P > 1/2, REF when P < 1/2; at P exactly 1/2 (an allele the search left undetermined) it takes the cohort's
    more frequent allele (ALT when f > 1/2), so the rows are unchanged by exchanging REF and ALT. Returns rows
    int64[K, L_kept] and informative bool[K]: False for a row whose every cell is exactly 1/2 (no allele), which takes
    no sample's copy."""
    p = np.asarray(alt_probability, dtype=np.float64)
    tie = np.broadcast_to(np.asarray(frequency, dtype=np.float64)[None, :] > 0.5, p.shape)
    rows = np.where(p > 0.5, 1, np.where(p < 0.5, 0, tie.astype(np.int64))).astype(np.int64)
    informative = (p != 0.5).any(axis=1) if p.shape[1] else np.zeros(p.shape[0], dtype=bool)
    return rows, informative


def assign_states(
    log_likelihoods: NDArray[np.float64], cohort: NDArray[np.float64], rows: NDArray[np.int64], entry: float
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Each sample's best diploid state given the MAP rows, and the per-site log-likelihoods the site term reads.

    log_likelihoods: float64[N, L, 3] log genotype likelihoods (unobserved cells log 1/3); cohort: float64[N, L, 2]
    homozygote shares (q0, q2) of each cell's cohort law; rows: int[K, L] in {0, 1}; entry: unknown_entry_cost.
    Scores: a row pair a <= b, sum_l log L(h_a + h_b); a row a and an unexplained copy, sum_l log((1 - f) L(h_a) +
    f L(h_a + 1)) - entry; two unexplained copies, sum_l log sum_g q_g L(g) - 2 entry (f = q2 + q1 / 2 the cell's ALT
    frequency). The first maximum in that order wins. Returns first, second int64[N] with first <= second and K for an
    unexplained copy, panel float64[N, L] the chosen state's per-site log-likelihood, cohort_ll float64[N, L] the
    cohort law's."""
    logl = np.asarray(log_likelihoods, dtype=np.float64)
    n, length, _ = logl.shape
    h = np.asarray(rows, dtype=np.int64)
    k = h.shape[0]
    q0, q2 = cohort[..., 0], cohort[..., 1]
    q1 = np.clip(1.0 - q0 - q2, 0.0, 1.0)
    cohort_ll = np.log(np.clip(q0 * np.exp(logl[..., 0]) + q1 * np.exp(logl[..., 1]) + q2 * np.exp(logl[..., 2]),
                               _FLOOR, None))
    f = alt_frequency(cohort)
    log_f = np.log(np.clip(f, _FLOOR, 1.0))
    log_not_f = np.log(np.clip(1.0 - f, _FLOOR, 1.0))
    first_index, second_index = np.triu_indices(k)
    scores = [np.empty((n, 0))]
    if k:
        dosage = h[first_index] + h[second_index]  # S x L
        pair = np.zeros((n, len(first_index)))
        for g in range(3):
            pair += logl[:, :, g] @ (dosage == g).T.astype(np.float64)
        # one row (allele a) and one unexplained copy: (1 - f) L(a) + f L(a + 1); the two allele cases per cell
        one_ref = np.logaddexp(log_not_f + logl[..., 0], log_f + logl[..., 1])  # a = 0
        one_alt = np.logaddexp(log_not_f + logl[..., 1], log_f + logl[..., 2])  # a = 1
        alt_rows = h.T.astype(np.float64)  # L x K
        single = one_ref.sum(axis=1)[:, None] + (one_alt - one_ref) @ alt_rows
        scores = [pair, single - entry]
    scores.append((cohort_ll.sum(axis=1) - 2.0 * entry)[:, None])
    best = np.argmax(np.concatenate(scores, axis=1), axis=1)
    pairs = len(first_index)
    first = np.full(n, k, dtype=np.int64)
    second = np.full(n, k, dtype=np.int64)
    is_pair = best < pairs
    first[is_pair], second[is_pair] = first_index[best[is_pair]], second_index[best[is_pair]]
    is_single = (best >= pairs) & (best < pairs + k)
    first[is_single] = best[is_single] - pairs
    extended = np.vstack([h, np.zeros((1, length), dtype=np.int64)])
    panel = cohort_ll.copy()
    if is_pair.any():
        dose = extended[first[is_pair]] + extended[second[is_pair]]
        panel[is_pair] = np.take_along_axis(logl[is_pair], dose[..., None], axis=2)[..., 0]
    if is_single.any():
        allele = extended[first[is_single]]
        sub = logl[is_single]
        lower = np.take_along_axis(sub, allele[..., None], axis=2)[..., 0]
        upper = np.take_along_axis(sub, (allele + 1)[..., None], axis=2)[..., 0]
        panel[is_single] = np.logaddexp(log_not_f[is_single] + lower, log_f[is_single] + upper)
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
) -> BlockTerms:
    """One block's held-out carrier histogram, site log-likelihood ratios and site frequencies.

    likelihoods: float64[N, L, 3] genotype likelihoods at the panel's kept sites, as discovery reads them (mixed with
    the run's outlier rate and allele misread); observed: bool[N, L]; cohort: float64[N, L, 2] each cell's
    leave-one-out cohort homozygote shares; alt_probability: float[K, L] the panel's stored P(ALT) at its kept sites;
    unknown_mass: the contig's unexplained-copy mass; cell_tie: the release kernel's cell tie (a carrier with |d| at
    most this is uninformative, core.ties.BlockQuanta.cell). A carrier's ratio d = log L(ALT) - log L(REF) holds the
    partner's allele fixed (a homozygous state compares the two homozygotes; an unexplained partner draws its allele
    from the cell's cohort frequency), as the release kernel's carrier contributions do; each carrier counts once."""
    lik = np.array(likelihoods, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    cohort = np.asarray(cohort, dtype=np.float64)
    lik[~observed] = 1.0 / 3.0
    frequency = site_frequency(cohort)
    n_e, n_d = len(CALIBRATION_EVIDENCE_EDGES) - 1, len(CALIBRATION_TERM_EDGES) - 1
    rows, informative = map_rows(alt_probability, frequency)
    rows = rows[informative]
    k = rows.shape[0]
    logl = np.log(np.clip(lik, _FLOOR, None))
    first, second, panel, cohort_ll = assign_states(logl, cohort, rows, unknown_entry_cost(k, unknown_mass))
    site_llr = np.where(observed, cohort_ll - panel, 0.0).sum(axis=0)
    heldout = np.zeros((n_e, n_d))
    founder, sample, partner = _carriers(first, second, k)
    if len(founder):
        g = np.clip(lik[sample], _FLOOR, None)  # m x L x 3
        f = alt_frequency(cohort[sample])
        own = partner == founder
        unknown = partner >= k
        partner_allele = np.vstack([rows, np.zeros((1, rows.shape[1]), dtype=np.int64)])[partner]  # m x L
        # REF and ALT likelihoods of the carrier's founder allele, the partner's allele fixed
        ref = np.where(partner_allele == 0, g[..., 0], g[..., 1])
        alt = np.where(partner_allele == 0, g[..., 1], g[..., 2])
        ref = np.where(own[:, None], g[..., 0], ref)
        alt = np.where(own[:, None], g[..., 2], alt)
        ref = np.where(unknown[:, None], (1.0 - f) * g[..., 0] + f * g[..., 1], ref)
        alt = np.where(unknown[:, None], (1.0 - f) * g[..., 1] + f * g[..., 2], alt)
        d = np.where(observed[sample], np.log(alt) - np.log(ref), 0.0)
        d = np.where(np.abs(d) > float(cell_tie), d, 0.0)
        starts = np.flatnonzero(np.r_[True, founder[1:] != founder[:-1]])
        evidence = np.add.reduceat(d, starts, axis=0)  # rows with carriers x L
        group = np.cumsum(np.r_[False, founder[1:] != founder[:-1]])
        rest = evidence[group] - d
        keep = (d != 0.0) & (rest != 0.0)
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


def _isotonic_argmax(profiles: NDArray[np.float64]) -> NDArray[np.int64]:
    """int64[B]: the non-decreasing grid indices maximising the sum of the bins' log-likelihood profiles
    float64[B, G] (pool adjacent violators: a block's index is the argmax of its bins' summed profile; with profiles
    concave in h, a unimodal sum, this is the exact constrained maximum)."""
    blocks: list[tuple[NDArray[np.float64], int, int]] = []  # (summed profile, argmax, bins)
    for profile in profiles:
        blocks.append((profile, int(np.argmax(profile)), 1))
        while len(blocks) > 1 and blocks[-2][1] > blocks[-1][1]:
            later, earlier = blocks.pop(), blocks.pop()
            summed = earlier[0] + later[0]
            blocks.append((summed, int(np.argmax(summed)), earlier[2] + later[2]))
    return np.array([index for _profile, index, bins in blocks for _ in range(bins)], dtype=np.int64)


def fit_calibration(heldout: NDArray[np.float64], site_llr: NDArray[np.float64]) -> CalibrationFit:
    """The confidence map from a held-out carrier histogram and the failed-site share from site log-likelihood
    ratios (module docstring). Each |E_-n| bin with carriers has the log-likelihood profile sum count [log(1 - h) +
    log(1 + e^(logit h + a))] over the CALIBRATION_LOGIT_GRID values of logit h, at the aligned bins' centres; the
    map is the isotonic maximum-likelihood fit of these profiles (pooled blocks re-maximised on their summed
    profile), and an empty bin takes the value of the nearest fitted bin below it (above it for bins below the first
    fitted one)."""
    counts = np.asarray(heldout, dtype=np.float64)
    edges = CALIBRATION_TERM_EDGES
    centres = np.concatenate([[edges[1] - 0.5 * (edges[2] - edges[1])], 0.5 * (edges[1:-2] + edges[2:-1]),
                              [edges[-2] + 0.5 * (edges[-2] - edges[-3])]])
    grid = CALIBRATION_LOGIT_GRID
    # per grid value and aligned bin: log(1 - h) + log(1 + e^(logit h + a)); G x nD. log(1 - h) = -log(1 + e^logit h)
    # exactly: forming 1 - h first loses its digits once h is within a few ulps of 1 (at logit h = 30 an error of
    # about 1e-3 nats per carrier, enough to put the maximum at the grid's end).
    table = -np.logaddexp(0.0, grid)[:, None] + np.logaddexp(0.0, grid[:, None] + centres[None, :])
    weights = counts.sum(axis=1)
    fitted = weights > 0
    if not fitted.any():
        return CalibrationFit(np.zeros(0), _failure_rate(site_llr), 0.0, int(np.size(site_llr)), 0)
    values = np.full(len(weights), np.nan)
    values[fitted] = grid[_isotonic_argmax(counts[fitted] @ table.T)]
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
    fit: the panels' CalibrationFit. P_map = the bin's h for the MAP allele (P > 1/2: h; P < 1/2: 1 - h; P = 1/2
    stays 1/2), or the stored P without a map; P = (1 - phi) P_map + phi f, phi the site's failure posterior."""
    p = np.asarray(alt_probability, dtype=np.float64)
    if fit.map_logit.size:
        with np.errstate(divide="ignore"):
            magnitude = np.abs(np.log(p) - np.log1p(-p))
        right = 1.0 / (1.0 + np.exp(-fit.map_logit[_bin(CALIBRATION_EVIDENCE_EDGES, magnitude)]))
        mapped = np.where(p > 0.5, right, np.where(p < 0.5, 1.0 - right, 0.5))
    else:
        mapped = p
    s = float(fit.failure_rate)
    if s <= 0.0:
        return np.array(mapped, dtype=np.float64)
    a = math.log(s) + np.asarray(site_llr, dtype=np.float64)
    phi = np.exp(a - np.logaddexp(a, math.log1p(-s)))
    return (1.0 - phi)[None, :] * mapped + (phi * np.asarray(site_frequency, dtype=np.float64))[None, :]


def calibrate_rows(alt_probability: NDArray, kept: NDArray, terms: BlockTerms, fit: CalibrationFit) -> NDArray:
    """float64[K, L]: a panel's P(ALT) on its full block axis with the kept cells calibrated (``calibrate``) and the
    other cells unchanged. alt_probability float[K, L]; kept bool[L]; terms the block's BlockTerms."""
    result = np.array(alt_probability, dtype=np.float64)
    kept = np.asarray(kept, dtype=bool)
    if result.shape[0] and kept.any():
        result[:, kept] = calibrate(result[:, kept], terms.site_llr, terms.site_frequency, fit)
    return result
