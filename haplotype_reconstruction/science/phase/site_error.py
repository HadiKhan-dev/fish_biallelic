"""Contig spike-and-slab fit of wrong-read excess from painted homozygotes under the painting's label posterior."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logsumexp

from ..shared.cohort import dosage_frequencies, gather_laws
from ..shared.observation import count_log_likelihoods, hom_log_likelihood, misread_matrix
from .inputs import _state_alleles
from .parameters import SITE_ERROR_BATCH, SITE_ERROR_BISECTIONS, SITE_ERROR_PREVALENCE_BOUNDARY


@dataclass(frozen=True)
class SiteErrorFit:
    direction: np.ndarray
    rate: np.ndarray
    probability: np.ndarray
    prevalence: float
    gain: float


def _project(painting, positions):
    """(weights float64 [N, L, 3], redraw float64 [N, L]): each cell's painted dosage masses (dosage 0, 1, 2) and the
    redraw weight of a painted genotype (4.36).

    The painting's label posterior, not its release: at the site's bin each stored top faithful pair {x, y}
    (pair_states / pair_masses) whose two states have known alleles on the original panel (the common allele of each
    state's rows; BACKGROUND unknown) is painted dosage a(x) + a(y), and ``weights`` sums the masses painted 0, 1 and
    2. The rest of the bin's posterior, 1 - weights.sum(-1) (pairs with an unknown allele, and the remainder 1 - the
    stored top masses: other pairs and every panel-error state), has an unknown painted dosage (_score). A painted
    genotype departs to the cohort law with the painting's outlier rate (redraw = eps). Products without pair masses
    read the released labels as a point mass, with redraw 1 - (1 - eps)(1 - u) and u the released pair's label error
    where recorded (else 0).
    """
    shape = (len(painting.sample_ids), len(positions))
    weights = np.zeros((*shape, 3))
    pair_error = np.zeros(shape)
    for component in painting.components:
        if not component.bins.n_bins:
            continue
        panel = component.panel
        left = np.searchsorted(panel.positions, positions[0], side="left")
        right = np.searchsorted(panel.positions, positions[-1], side="right")
        _, sites, columns = np.intersect1d(
            positions, panel.positions[left:right], assume_unique=True, return_indices=True,
        )
        if not len(sites):
            continue
        bins = np.searchsorted(component.bins.edges, positions[sites], side="right") - 1
        inside = (bins >= 0) & (bins < component.bins.n_bins)
        bins, sites, columns = bins[inside], sites[inside], columns[inside] + left
        if component.pair_masses is None:
            labels = component.labels[:, :, bins]
            alleles = panel.released[np.maximum(labels, 0), columns]
            valid = ((labels >= 0) & (alleles >= 0)).all(axis=1)
            dosage = np.where(valid, alleles.sum(axis=1), -1)
            for value in range(3):
                weights[:, sites, value] = dosage == value
            if component.label_error is not None:
                error = component.label_error[:, bins, 0].astype(np.float64)
                pair_error[:, sites] = np.where(np.isfinite(error), error, 0)
            continue
        state_alleles = _state_alleles(component.states, panel.released[:, columns], component.states.n_states)
        pairs = np.asarray(component.pair_states[:, bins], dtype=np.int64)
        masses = np.where(np.asarray(component.eligible, dtype=bool)[:, None, None],
                          np.asarray(component.pair_masses[:, bins], dtype=np.float64), 0.0)
        site = np.arange(len(sites))[None, :, None]
        first, second = state_alleles[pairs[..., 0], site], state_alleles[pairs[..., 1], site]
        dosage = np.where((first >= 0) & (second >= 0), first + second, -1)
        for value in range(3):
            weights[:, sites, value] = np.where(dosage == value, masses, 0.0).sum(axis=2)
    return weights, 1 - (1 - painting.robustness_epsilon) * (1 - pair_error)


def _score(ref, alt, error, balance, inverse, weights, redraw, cohort, eligible, rates, allele_misread=0.0, miss=None,
           homozygote_factor=0.0):
    """Sum each direction/rate's marginal log likelihood ratio in sample order. ``weights`` [N, L, 3] / ``redraw``
    [N, L] (_project): a cell painted dosage d with mass w_d (d = 0, 1, 2) and an unknown dosage with mass w_u = 1 -
    sum_d w_d has the likelihood ratio (w_0 L1_0 + w_2 L1_2 + C) / (w_0 L0_0 + w_2 L0_2 + C), C = w_1 L0_1 + w_u L0_u.
    L0_d is the marginal likelihood of the cell's reads under the genotype prior of a cell painted d (redraw x cohort
    law + (1 - redraw) x the painted genotype through the misread channel), L0_u under the cohort law, and L1_d the
    same under a site error. As for a released heterozygote, the painted-heterozygote and unknown parts carry no site
    evidence (the same likelihood under both hypotheses), but every part is weighted by how well it explains the
    reads. A cell painted homozygote d with mass 1 has the ratio L1_d / L0_d exactly; a cell without painted
    homozygote mass is skipped. ``miss`` [L]: the sites' allele-loss rates (refit fr09; None or 0: the clean law),
    applied to both hypotheses (_missed_ratios)."""
    raw = count_log_likelihoods(ref, alt, error, balance, inverse)
    used = ((weights[:, :, 0] + weights[:, :, 2]) > 0) & eligible[:, None] & ((ref > 0) | (alt > 0))
    rated = np.flatnonzero(miss != 0.0) if miss is not None else np.zeros(0, dtype=np.int64)

    def log_prior_of(prior):
        prior = np.array(prior, dtype=np.float64)
        prior[~used] = 1 / 3
        with np.errstate(divide="ignore"):
            return np.log(prior)

    def marginal(log_prior):
        value = logsumexp(raw + log_prior, axis=2)
        if len(rated):
            value[:, rated] = logsumexp(
                _channel_logs(raw[:, rated], miss[rated], homozygote_factor) + log_prior[:, rated], axis=2)
        return value

    def lift(value):
        return value[:, :, None, None]

    adjusted = _adjusted_hom_log_likelihoods(ref, alt, error, rates)
    adjusted_rated = adjusted[:, :, :, rated] if len(rated) else None
    ratios, nulls = [], []
    for painted in range(3):
        clean = np.zeros(3)
        clean[painted] = 1.0
        if allele_misread != 0.0:
            clean = clean @ misread_matrix(allele_misread)
        log_prior = log_prior_of(redraw[:, :, None] * cohort + (1 - redraw[:, :, None]) * clean)
        nulls.append(marginal(log_prior))
        if painted == 1:
            continue
        ratio = _cell_ratios(raw, log_prior, adjusted)
        if len(rated):
            ratio[:, rated] = _missed_ratios(
                raw[:, rated], log_prior[:, rated], adjusted_rated, miss[rated], homozygote_factor,
            )
        ratios.append(ratio)
    unknown = marginal(log_prior_of(np.broadcast_to(cohort, raw.shape)))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_w0, log_w1, log_w2 = (np.log(weights[:, :, index]) for index in range(3))
        log_wu = np.log(np.maximum(1 - weights.sum(axis=2), 0.0))
        rest = np.logaddexp(log_w1 + nulls[1], log_wu + unknown)
        null = np.logaddexp(np.logaddexp(log_w0 + nulls[0], log_w2 + nulls[2]), rest)
        alternative = np.logaddexp(
            np.logaddexp(lift(log_w0 + nulls[0]) + ratios[0], lift(log_w2 + nulls[2]) + ratios[1]), lift(rest))
        mixed = alternative - lift(null)
    w0, w2 = lift(weights[:, :, 0]), lift(weights[:, :, 2])
    cell = np.where(w0 == 1, ratios[0], np.where(w2 == 1, ratios[1], mixed))
    return np.where(used[:, :, None, None], cell, 0.0).sum(axis=0)


def _adjusted_hom_log_likelihoods(ref, alt, error, rates):
    """[2, R, N, L]: adjusted homozygote log likelihoods for side 0 (hom-REF) and side 1 (hom-ALT) at each rate."""
    adjusted = np.empty((2, len(rates), *ref.shape), dtype=np.float64)
    for side, (minor, major) in enumerate(((alt, ref), (ref, alt))):
        for step, rate in enumerate(rates):
            excess = (error + (1 - 2 * error) * rate)[:, None]
            adjusted[side, step] = hom_log_likelihood(minor, major, excess)
    return adjusted


def _cell_ratios(raw, log_prior, adjusted):
    """[N, L, 2, R]: each cell's log likelihood ratio of a homozygote error (side 0 hom-REF, 1 hom-ALT) at each rate
    against the clean law, under the cell's genotype prior ``log_prior`` [N, L, 3]."""
    joint = raw + log_prior
    baseline = logsumexp(joint, axis=2)
    n_rates = adjusted.shape[1]
    ratios = np.empty((*raw.shape[:2], 2, n_rates))
    for side in range(2):
        genotype = 2 * side
        other = np.logaddexp(joint[:, :, 1], joint[:, :, 2 - genotype])
        for step in range(n_rates):
            ratios[:, :, side, step] = np.logaddexp(other, log_prior[:, :, genotype] + adjusted[side, step]) - baseline
    return ratios


def _channel_logs(logs, miss, homozygote_factor):
    """log L_m of log likelihoods [N, L, 3] at the sites' signed allele-loss rates ``miss`` [L] (m > 0 ALT loss, m < 0
    REF loss at |m|; science.shared.observation.miss_unordered)."""
    out = logs.copy()
    miss = np.asarray(miss, dtype=np.float64)[None, :]
    rate = np.abs(miss)
    alt = miss > 0.0
    survivor = np.where(alt, logs[..., 0], logs[..., 2])        # the surviving allele's homozygote
    lost = rate * homozygote_factor
    with np.errstate(divide="ignore"):
        out[..., 1] = np.logaddexp(np.log1p(-rate) + logs[..., 1], np.log(rate) + survivor)
        if homozygote_factor != 0.0:
            out[..., 2] = np.where(alt, np.logaddexp(np.log1p(-lost) + logs[..., 2], np.log(lost) + logs[..., 0]),
                                   logs[..., 2])
            out[..., 0] = np.where(alt, logs[..., 0],
                                   np.logaddexp(np.log1p(-lost) + logs[..., 0], np.log(lost) + logs[..., 2]))
    return out


def _missed_ratios(raw, log_prior, adjusted, miss, homozygote_factor):
    """_cell_ratios at sites with an allele-loss rate (either direction): both hypotheses (the clean reads and a site
    error's rewritten homozygote) through the same loss law as the consumer, which applies the channel to the
    rewritten likelihoods (stages.phase.tasks): a rewritten homozygote also changes a lost heterozygote."""
    baseline = logsumexp(_channel_logs(raw, miss, homozygote_factor) + log_prior, axis=2)
    n_rates = adjusted.shape[1]
    ratios = np.empty((*raw.shape[:2], 2, n_rates))
    for side in range(2):
        genotype = 2 * side
        for step in range(n_rates):
            rewritten = raw.copy()
            rewritten[..., genotype] = adjusted[side, step]
            ratios[:, :, side, step] = (
                logsumexp(_channel_logs(rewritten, miss, homozygote_factor) + log_prior, axis=2) - baseline
            )
    return ratios


def _prevalence(log_bayes):
    # The next derivative depends on the bracket from the previous step. Scaling by
    # max(1, BF) keeps each full-contig reduction finite for very strong alternatives.
    slab = np.exp(np.minimum(log_bayes, 0))
    spike = np.exp(np.minimum(-log_bayes, 0))
    difference = slab - spike
    lo, hi = 0.0, 1.0
    for _ in range(SITE_ERROR_BISECTIONS):
        mid = (lo + hi) / 2
        if np.sum(difference / (mid * slab + (1 - mid) * spike)) > 0:
            lo = mid
        else:
            hi = mid
    prevalence = (lo + hi) / 2
    if prevalence < SITE_ERROR_PREVALENCE_BOUNDARY:
        prevalence = 0.0
    if prevalence > 1 - SITE_ERROR_PREVALENCE_BOUNDARY:
        prevalence = 1.0
    with np.errstate(divide="ignore"):
        gain = float(np.logaddexp(np.log1p(-prevalence), np.log(prevalence) + log_bayes).sum())
    return prevalence, gain


def fit_site_error(painting, positions, counts, cohort, eligible, read_model, parameters, map_work, miss=None,
                   homozygote_factor=0.0):
    """Score independent site blocks, then fit one prevalence over all supplied kept sites. ``miss`` float64[L]: the
    sites' allele-loss rates on ``positions``' axis (None: 0), under which both hypotheses are scored (the consumer
    applies the channel to the rewritten likelihoods)."""
    error, balance = read_model.error_and_heterozygote()
    inverse = read_model.heterozygote_inverse_concentration
    rates = np.asarray(parameters.site_error_rates)
    n_sites = len(positions)
    log_bayes = np.empty(n_sites)
    probability = np.empty((n_sites, 2))
    mean_rate = np.empty((n_sites, 2))
    blocks = tuple(slice(left, min(left + SITE_ERROR_BATCH, n_sites)) for left in range(0, n_sites, SITE_ERROR_BATCH))

    def score(block):
        weights, redraw = _project(painting, positions[block])
        ref, alt = counts[:, block].transpose(2, 0, 1)
        columns = np.arange(block.start, block.stop, dtype=np.int64)
        law = dosage_frequencies(gather_laws(cohort, columns))
        scores = _score(ref, alt, error, balance, inverse, weights, redraw, law, eligible, rates, painting.allele_misread,
                        None if miss is None else np.asarray(miss)[block], homozygote_factor)
        norm = logsumexp(scores, axis=(1, 2))
        log_bayes[block] = norm - np.log(2 * len(rates))
        conditional = np.exp(scores - norm[:, None, None])
        mass = conditional.sum(axis=2)
        probability[block] = mass
        mean_rate[block] = np.divide(
            (conditional * rates).sum(axis=2), mass, out=np.zeros_like(mass), where=mass > 0,
        )

    list(map_work(score, blocks))
    prevalence, gain = _prevalence(log_bayes)
    if gain <= parameters.site_error_bic_penalty * np.log(max(1, n_sites)):
        prevalence = 0.0
    direction = np.full(n_sites, -1, dtype=np.int8)
    rate = np.zeros(n_sites)
    confidence = np.zeros(n_sites)
    if prevalence:
        with np.errstate(divide="ignore"):
            odds = np.log(prevalence) - np.log1p(-prevalence)

        def select(block):
            mass = probability[block] * expit(log_bayes[block] + odds)[:, None]
            winner = np.argmax(mass, axis=1)
            winning_mass = np.take_along_axis(mass, winner[:, None], axis=1)[:, 0]
            winning_rate = np.take_along_axis(mean_rate[block], winner[:, None], axis=1)[:, 0]
            selected = (winning_mass > parameters.site_error_direction_posterior) & (mass[:, 0] != mass[:, 1])
            direction[block] = np.where(selected, 2 * winner, -1)
            rate[block] = np.where(selected, winning_rate, 0.0)
            confidence[block] = winning_mass

        list(map_work(select, blocks))
    return SiteErrorFit(direction, rate, confidence, prevalence, gain)


def adjust_likelihoods(output, counts, columns, direction, rate, error, balance, inverse):
    """In-place update of one sample's selected, covered release sites."""
    covered = (counts > 0).any(axis=1)
    ref, alt = counts[covered].T
    if not len(ref):
        return
    logs = count_log_likelihoods(ref[None], alt[None], np.array([error]), np.array([balance]), inverse)[0]
    effective = error + (1 - 2 * error) * rate[covered]
    homozygote = direction[covered]
    minor = np.where(homozygote == 0, alt, ref)
    major = np.where(homozygote == 0, ref, alt)
    logs[np.arange(len(logs)), homozygote] = hom_log_likelihood(minor, major, effective)
    output[columns[covered]] = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))
