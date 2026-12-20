"""Refit the painted founder panels without changing their released painting."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

import numpy as np

from ...contracts.likelihoods import gather_likelihoods
from ...contracts.observations import gather_observed
from ...contracts.painting import state_alt_probabilities
from ...contracts.refit import ComponentRefit, FounderRefit, RefitMoveSource, SiteMiss
from ...contracts.roles import record_field
from ...core.errors import InvariantError
from ..shared.cohort import gather_laws, painting_cohort
from ..shared.observation import apply_site_overrides, background_likelihoods, miss_likelihoods, mix_likelihoods
from ..shared.parameters import RELEASE_LOG_ODDS
from .parameters import CARRIER_CLASS_EDGES, RefitParameters
from .refit import AcceptancePriors, class_priors, refit_alleles, start_gain_histogram, withhold_unidentified
from .weights import (
    _carrier_bin_masses,
    _divisors,
    _frozen,
    _held_out_kernel,
    carrier_labels,
    carrier_masses,
    carrier_pairs,
    painting_mixed,
)
from .yield_loss import contig_depth_profile, estimate_component_yields, refit_yield_loss, withhold_artefact_alleles

if TYPE_CHECKING:
    from ...contracts.evidence import ContigEvidence
    from ...contracts.painting import Painting

# Target working-set cap per streamed site chunk in chromosome_histogram and refit_chromosome (B-201).
_REFIT_CHUNK_BYTES = 256 << 20
# Max buffered active-site carrier array bytes (29 * N * M) before streaming refit_yield_loss per site chunk.
_YIELD_BUFFER_BYTES = _REFIT_CHUNK_BYTES
_NATIVE_CARRIER_MASSES = carrier_masses


def _update_yield_filled_classes(
    cell_class: np.ndarray,
    yield_moved: np.ndarray,
    released_in: np.ndarray,
    published: np.ndarray,
    y_sites: np.ndarray,
    labels: np.ndarray,
    masses: np.ndarray,
    observed: np.ndarray,
    corr_mask: np.ndarray,
    *,
    packed: bool,
    sample_weights: np.ndarray | None = None,
) -> None:
    """Assign carrier classes to cells newly filled by FR10 (A24-08)."""
    if len(y_sites) == 0:
        return
    y_filled_rows, y_filled_local = np.nonzero(
        yield_moved[:, y_sites]
        & (released_in[:, y_sites] < 0)
        & (published[:, y_sites] >= 0)
        & (cell_class[:, y_sites] < 0)
    )
    if not len(y_filled_rows):
        return
    for r_f, a_idx in zip(y_filled_rows.tolist(), y_filled_local.tolist(), strict=True):
        j_f = int(y_sites[a_idx])
        s_idx = a_idx if packed else j_f
        obs_c = observed[:, s_idx] & ~corr_mask
        la = labels[:, 0, s_idx]
        lc = labels[:, 1, s_idx]
        hom = obs_c & (la == r_f) & (lc == r_f)
        het0 = obs_c & (la == r_f) & (lc != r_f) & (lc >= 0)
        if np.any(het0):
            het0 = het0 & (published[np.maximum(lc, 0), j_f] >= 0)
        het1 = obs_c & (lc == r_f) & (la != r_f) & (la >= 0)
        if np.any(het1):
            het1 = het1 & (published[np.maximum(la, 0), j_f] >= 0)
        if sample_weights is not None:
            w_car = float(
                (masses[hom | het0, s_idx, 1] * sample_weights[hom | het0]).sum()
                + (masses[het1, s_idx, 2] * sample_weights[het1]).sum()
            )
        else:
            w_car = float(masses[hom | het0, s_idx, 1].sum() + masses[het1, s_idx, 2].sum())
        n_car = int(math.floor(w_car + 0.5))
        if n_car >= 1:
            cell_class[r_f, j_f] = np.int8(sum(1 for edge in CARRIER_CLASS_EDGES if n_car >= edge))


def _chunk_plan(
    n_sites: int, n_samples: int, component, gl_route: bool, chunk_bytes: int = _REFIT_CHUNK_BYTES
) -> list[tuple[int, int, int, int, int, int]]:
    """Partition panel columns [0, n_sites) into bounded-RAM chunks (c0, c1, b0, b1, sel0, sel1).

    On the genotype-likelihood route, chunks containing painted bins align strictly on reference-window
    boundaries so _divisors and _held_out_kernel produce bit-identical held-out carrier masses.
    """
    if n_sites <= 0:
        return []
    target = max(1, int(chunk_bytes) // max(1, 120 * max(1, n_samples)))
    bins = component.bins
    if not gl_route or bins.n_bins == 0:
        return [(c0, min(n_sites, c0 + target), 0, 0, 0, 0) for c0 in range(0, n_sites, target)]
    selected = np.asarray(component.states.site_indices, dtype=np.int64)
    n_sel = len(selected)
    if n_sel == 0:
        return [(c0, min(n_sites, c0 + target), 0, 0, 0, 0) for c0 in range(0, n_sites, target)]
    if n_sites <= target or (n_sel > 1 and np.any(selected[1:] <= selected[:-1])):
        return [(0, n_sites, 0, bins.n_bins, 0, n_sel)]

    w_idx = np.asarray(bins.window_index, dtype=np.int64)
    w_starts = np.r_[0, np.flatnonzero(w_idx[1:] != w_idx[:-1]) + 1, bins.n_bins]
    starts = np.asarray(bins.starts, dtype=np.int64)
    stops = np.asarray(bins.stops, dtype=np.int64)
    chunks: list[tuple[int, int, int, int, int, int]] = []
    c0 = 0
    w = 0
    n_win = len(w_starts) - 1
    while w < n_win:
        b0 = int(w_starts[w])
        sel0 = int(starts[b0])
        b_next = int(w_starts[w + 1])
        sel_next = int(stops[b_next - 1])
        # A24-11c: skip empty reference windows (sel_next <= sel0) so c1 == c0 never corrupts bounds.
        if sel_next <= sel0:
            w += 1
            continue
        # A24-11c: split long unselected gaps before ANY window (not just before window 0).
        win_first_col = int(selected[sel0])
        while win_first_col - c0 >= target:
            chunks.append((c0, c0 + target, 0, 0, 0, 0))
            c0 += target
        w_end = w + 1
        b1 = b_next
        sel1 = sel_next
        while w_end < n_win:
            cand_b1 = int(w_starts[w_end + 1])
            cand_sel1 = int(stops[cand_b1 - 1])
            if cand_sel1 <= sel1:
                w_end += 1
                continue
            cand_c1 = int(selected[cand_sel1 - 1]) + 1
            if cand_c1 - c0 > target:
                break
            b1 = cand_b1
            sel1 = cand_sel1
            w_end += 1
        c1 = int(selected[sel1 - 1]) + 1
        if c1 <= c0:
            w = w_end
            continue
        if w_end == n_win and n_sites - c0 <= target:
            c1 = n_sites
        chunks.append((c0, c1, b0, b1, sel0, sel1))
        c0 = c1
        w = w_end
    while c0 < n_sites:
        c1 = min(n_sites, c0 + target)
        chunks.append((c0, c1, 0, 0, 0, 0))
        c0 = c1
    return chunks


def _ungated_bin_carriers(component):
    """(lab0, lab1 int64[N, B], pair_mass float64[N, B]) from the painting's decoded pair path with no 0.9 release
    gate (D08-17): both tracks are singleton anchored classes and the sample is eligible, weighted continuously by
    the pair's posterior mass from ``pair_masses``."""
    if component.paths is None or component.pair_states is None or component.pair_masses is None:
        raise InvariantError("the refit's continuous carriers need the painting's pair path and pair masses")
    carriers = carrier_pairs(component)
    states = component.states
    rows = np.full(states.n_states, -1, dtype=np.int64)
    for state, members in enumerate(states.classes):
        if len(members) == 1:
            rows[state] = members[0]
    both = (carriers[:, :, 0] >= 0) & (carriers[:, :, 1] >= 0)
    lab0 = np.ascontiguousarray(np.where(both, rows[np.maximum(carriers[:, :, 0], 0)], -1), dtype=np.int64)
    lab1 = np.ascontiguousarray(np.where(both, rows[np.maximum(carriers[:, :, 1], 0)], -1), dtype=np.int64)
    masses = _carrier_bin_masses(
        _frozen(component.pair_states, np.uint8),
        _frozen(component.pair_masses, np.float32),
        _frozen(carriers, np.int64),
    )
    pair_mass = np.ascontiguousarray(np.where(both, masses[:, :, 0], 0.0), dtype=np.float64)
    return lab0, lab1, pair_mass


def _artefact_carriers(component, panel):
    """(lab0, lab1 int64[N, B], site_bin int64[L], pair_mass float64[N, B]) of the artefact withholding (M-B16,
    D08-17): ungated decoded singleton founder rows per bin weighted continuously by posterior pair mass."""
    lab0, lab1, pair_mass = _ungated_bin_carriers(component)
    site_bin = (np.searchsorted(component.bins.edges, np.asarray(panel.positions, dtype=np.int64), side="right")
                - 1).astype(np.int64)
    return lab0, lab1, site_bin, pair_mass


def _smoothstep_scalar_f(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _site_miss_skip_weights(site_miss: SiteMiss | None) -> tuple[np.ndarray, np.ndarray]:
    """(sorted ev_sites int64[M], skip_weights float64[M] in [0, 1]) for smooth FR10 attenuation (D08-18, D08-19)."""
    if site_miss is None:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    weights: dict[int, float] = {}
    if len(site_miss.sites):
        for s_ev, rate in zip(
            np.asarray(site_miss.sites, dtype=np.int64).tolist(),
            np.asarray(site_miss.rates, dtype=np.float64).tolist(),
            strict=True,
        ):
            w = _smoothstep_scalar_f(abs(float(rate)) / 0.25)
            if w > 0.0:
                weights[s_ev] = max(weights.get(s_ev, 0.0), w)
    if site_miss.has_classes and site_miss.class_sites is not None:
        cs = np.asarray(site_miss.class_sites, dtype=np.int64)
        cw = getattr(site_miss, "class_weights", None)
        if cw is not None and len(cw) == len(cs):
            ov_w = np.clip(1.0 - np.asarray(cw[:, 0], dtype=np.float64), 0.0, 1.0)
            for s_ev, ov in zip(cs.tolist(), ov_w.tolist(), strict=True):
                w = _smoothstep_scalar_f(float(ov) / 0.5)
                if w > 0.0:
                    weights[s_ev] = max(weights.get(s_ev, 0.0), w)
        else:
            for s_ev in cs.tolist():
                weights[s_ev] = 1.0
    if site_miss.has_overrides and site_miss.override_sites is not None:
        ov_sites = np.asarray(site_miss.override_sites, dtype=np.int64)
        has_cls = site_miss.has_classes and site_miss.class_sites is not None
        cls_set = set(np.asarray(site_miss.class_sites, dtype=np.int64).tolist()) if has_cls else set()
        for s_ev in ov_sites.tolist():
            if s_ev not in cls_set:
                weights[s_ev] = 1.0
    if not weights:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    ev_sorted = np.asarray(sorted(weights.keys()), dtype=np.int64)
    w_sorted = np.asarray([weights[int(k)] for k in ev_sorted.tolist()], dtype=np.float64)
    return ev_sorted, w_sorted


def _prepare_refit_context(
    painting: Painting,
    evidence: ContigEvidence,
    site_miss: SiteMiss | None = None,
    emission_cohort=None,
):
    """Shared panel/cohort/site_miss setup for both _components and _component_streams (A24-19)."""
    if emission_cohort is None:
        emission_cohort = evidence.loo_frequencies
    founder = evidence.founder_view()
    units = []
    for component in painting.components:
        panel = component.panel
        if panel is None:
            raise InvariantError("refit requires the painted component panel")
        units.append((component, panel, panel.site_indices()))
    cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
    rates = None if site_miss is None else site_miss.dense(evidence.n_sites)
    if site_miss is not None and site_miss.has_classes and not site_miss.has_overrides:
        raise InvariantError("site_miss carries gated class sites whose override likelihoods were not materialized")
    override_sites = site_miss.override_sites if site_miss is not None and site_miss.has_overrides else None
    override_gl = site_miss.override_gl if override_sites is not None else None
    has_nan_override = False if override_gl is None else bool(np.isnan(override_gl).any())
    return (
        emission_cohort, founder, units, cohort, rates, override_sites, override_gl, has_nan_override,
    )


def _mix_chunk(
    raw, chunk_sites, evidence, painting, cohort, rates, site_miss, override_sites, override_gl, has_nan_override
):
    """Apply site overrides, allele-loss channel, cohort background and robustness mixture on one site slice."""
    gl = (
        raw
        if override_sites is None
        else apply_site_overrides(
            raw, chunk_sites, evidence.likelihoods.shape[1], override_sites, override_gl, has_nan=has_nan_override,
        )
    )
    if rates is not None:
        gl = miss_likelihoods(gl, rates[chunk_sites], site_miss.homozygote_factor)
    background = background_likelihoods(gl, gather_laws(cohort, chunk_sites))
    likelihoods = mix_likelihoods(gl, background, painting.robustness_epsilon, painting.allele_misread)
    return likelihoods, background


def _weight_by_masses(likelihoods: np.ndarray, background: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """In-place carrier-mass mixture ``w * L + (1 - w) * B`` with a single [N, chunk] temporary."""
    w = masses[:, :, 0]
    wb = np.subtract(1.0, w)
    wb *= background
    likelihoods *= w[:, :, None]
    likelihoods += wb[:, :, None]
    return likelihoods


def _components(painting: Painting, evidence: ContigEvidence, config: RefitParameters, site_miss: SiteMiss | None = None,
                emission_cohort=None):
    """(units, inputs): the painted components with their panels and sites, and the per-component reader of carrier
    labels, mixed likelihoods, observed cells and carrier masses (the painting's outlier rate; with ``site_miss`` the
    observation law's allele-loss channel at the run's site rates, science.refit.miss; ``emission_cohort`` the redraw
    law of the painting's emissions, None: the evidence's cohort law)."""
    del config
    (
        emission_cohort, founder, units, cohort, rates, override_sites, override_gl, has_nan_override,
    ) = _prepare_refit_context(painting, evidence, site_miss, emission_cohort)

    def inputs(component, panel, sites):
        labels = carrier_labels(component, panel.positions)
        raw = gather_likelihoods(founder.likelihoods, sites)
        likelihoods, background = _mix_chunk(
            raw, sites, evidence, painting, cohort, rates, site_miss, override_sites, override_gl, has_nan_override,
        )
        masses = carrier_masses(painting, component, panel, raw, gather_observed(evidence.observed, sites), sites,
                                emission_cohort)
        _weight_by_masses(likelihoods, background, masses)
        del raw, background
        return labels, likelihoods, gather_observed(founder.observed, sites), masses

    return units, inputs


def _component_streams(painting: Painting, evidence: ContigEvidence, config: RefitParameters,
                       site_miss: SiteMiss | None = None, emission_cohort=None):
    """(units, stream): the painted components with their panels and sites, and the chunked streamer of
    (c0, c1, carrier labels, mixed likelihoods, observed cells, carrier masses) per component (B-201)."""
    if carrier_masses is not _NATIVE_CARRIER_MASSES or not hasattr(painting, "parameters"):
        units, inputs = _components(painting, evidence, config, site_miss, emission_cohort)

        def single_chunk(component, panel, sites):
            labels, likelihoods, observed, masses = inputs(component, panel, sites)
            yield 0, len(sites), labels, likelihoods, observed, masses

        return units, single_chunk

    (
        emission_cohort, founder, units, cohort, rates, override_sites, override_gl, has_nan_override,
    ) = _prepare_refit_context(painting, evidence, site_miss, emission_cohort)
    gl_route = painting.parameters.read_classes == 1
    floor_prob = float(math.exp(painting.parameters.emission_log_floor))

    def stream_chunks(component, panel, sites):
        """Yield (c0, c1, labels, likelihoods, observed, masses) across bounded-RAM site chunks of one component."""
        n_sites = len(sites)
        n_samples = len(component.eligible)
        positions = np.asarray(panel.positions, dtype=np.int64)
        bins = component.bins
        full_bin_masses = None
        bin_labels = None
        site_bin = None
        carriers = None
        alt_all = None
        bg_all = None
        selected_all = None
        sel_bin_all = None
        if bins.n_bins > 0:
            if component.pair_masses is None or component.pair_states is None:
                raise InvariantError("the refit's posterior carrier masses need the painting's pair masses")
            carriers = carrier_pairs(component)
            full_bin_masses = _carrier_bin_masses(
                _frozen(component.pair_states, np.uint8),
                _frozen(component.pair_masses, np.float32),
                _frozen(carriers, np.int64),
            )
            # A24-16: compute founder-row bin labels & site_bin once per component instead of per-chunk carrier_labels.
            row_of_state = np.full(component.states.n_states, -1, dtype=np.int64)
            for state, members in enumerate(component.states.classes):
                if len(members) == 1:
                    row_of_state[state] = members[0]
            bin_labels = np.where(carriers >= 0, row_of_state[np.maximum(carriers, 0)], -1).astype(np.int16)
            site_bin = np.searchsorted(bins.edges, positions, side="right") - 1
            if gl_route:
                alt_all = np.vstack((
                    state_alt_probabilities(component.states.named_alleles),
                    np.asarray(component.states.background_frequency)[None, :],
                ))
                bg_all = np.asarray(component.states.background_frequency, dtype=np.float64)
                selected_all = np.asarray(component.states.site_indices, dtype=np.int64)
                sel_bin_all = np.repeat(
                    np.arange(bins.n_bins, dtype=np.int64),
                    np.asarray(bins.stops) - np.asarray(bins.starts),
                )

        plan = _chunk_plan(n_sites, n_samples, component, gl_route, _REFIT_CHUNK_BYTES)
        if not plan:
            empty_labels = np.full((n_samples, 2, 0), -1, dtype=np.int16)
            empty_lik = np.empty((n_samples, 0, 3), dtype=np.float64)
            empty_obs = np.zeros((n_samples, 0), dtype=np.bool_)
            empty_m = np.ones((n_samples, 0, 3), dtype=np.float64)
            yield 0, 0, empty_labels, empty_lik, empty_obs, empty_m
            return

        for c0, c1, b0, b1, sel0, sel1 in plan:
            chunk_sites = sites[c0:c1]
            chunk_len = c1 - c0
            labels = np.full((n_samples, 2, chunk_len), -1, dtype=np.int16)
            masses = np.ones((n_samples, chunk_len, 3), dtype=np.float64)
            if full_bin_masses is not None and bin_labels is not None and site_bin is not None:
                sb = site_bin[c0:c1]
                inside = np.flatnonzero((sb >= 0) & (sb < bins.n_bins))
                if len(inside):
                    sb_in = sb[inside]
                    labels[:, :, inside] = np.transpose(bin_labels[:, sb_in, :], (0, 2, 1))
                    masses[:, inside, :] = full_bin_masses[:, sb_in, :]
            raw = gather_likelihoods(founder.likelihoods, chunk_sites)
            likelihoods, background = _mix_chunk(
                raw, chunk_sites, evidence, painting, cohort, rates, site_miss,
                override_sites, override_gl, has_nan_override,
            )
            if gl_route and b1 > b0 and sel1 > sel0:
                assert selected_all is not None and alt_all is not None and bg_all is not None
                assert sel_bin_all is not None and carriers is not None
                local_sel = selected_all[sel0:sel1] - c0
                ev_sel = sites[selected_all[sel0:sel1]]
                obs_chunk = gather_observed(evidence.observed, chunk_sites)
                local_starts = np.asarray(bins.starts[b0:b1], dtype=np.int64) - sel0
                local_sel_bin = sel_bin_all[sel0:sel1] - b0
                laws_sel = gather_laws(emission_cohort, ev_sel)
                mixed, counts = painting_mixed(
                    raw, local_sel, laws_sel, obs_chunk,
                    painting.robustness_epsilon, painting.allele_misread, local_starts,
                )
                div = _divisors(
                    counts, component.transitions.site_correlation,
                    np.asarray(bins.window_index[b0:b1], dtype=np.int64),
                )
                held = _held_out_kernel(
                    _frozen(mixed, np.float64),
                    _frozen(obs_chunk[:, local_sel], np.bool_),
                    _frozen(alt_all[:, sel0:sel1], np.float64),
                    _frozen(bg_all[sel0:sel1], np.float64),
                    _frozen(local_sel_bin, np.int64),
                    _frozen(div, np.float64),
                    _frozen(component.pair_states[:, b0:b1], np.uint8),
                    _frozen(component.pair_masses[:, b0:b1], np.float32),
                    _frozen(carriers[:, b0:b1], np.int64),
                    floor_prob,
                )
                masses[:, local_sel, :] = held
                del obs_chunk, laws_sel, mixed, counts, div, held
            _weight_by_masses(likelihoods, background, masses)
            del raw, background
            observed = gather_observed(founder.observed, chunk_sites)
            yield c0, c1, labels, likelihoods, observed, masses

    return units, stream_chunks


def chromosome_histogram(painting: Painting, evidence: ContigEvidence, config: RefitParameters,
                         site_miss: SiteMiss | None = None, emission_cohort=None) -> np.ndarray:
    """Pass 1 (ADVICE2 12.2): the contig's start-state single-flip gain histogram by carrier class, int64 counts (a sum
    over contigs is exact in any order). The run's class priors pool every analysed contig's histogram (N0run, the arm
    frozen by gate G7', ADVICE2 16.2: one coefficient per class and run). The gains and classes are the refit's own:
    the posterior carriers with each cell mixed by its pair mass and the classes of the expected carrier counts
    (4.36). ``site_miss``: the run's site allele-loss rates (the refit's observation law); ``emission_cohort``: the
    redraw law of the painting's emissions (the carrier masses; None: the evidence's cohort law)."""
    units, stream_chunks = _component_streams(painting, evidence, config, site_miss, emission_cohort)
    histogram = None
    for component, panel, sites in units:
        for c0, c1, labels, likelihoods, observed, masses in stream_chunks(component, panel, sites):
            part = start_gain_histogram(
                panel.released[:, c0:c1], labels[:, 0], labels[:, 1], likelihoods, observed,
                np.arange(c1 - c0, dtype=np.int64),
                mass_first=masses[:, :, 1], mass_second=masses[:, :, 2],
            )
            histogram = part if histogram is None else histogram + part
            del labels, likelihoods, observed, masses
    return histogram if histogram is not None else np.zeros((len(CARRIER_CLASS_EDGES) + 1, 1), dtype=np.int64)


def run_priors(histograms) -> AcceptancePriors:
    """The run's class priors from the analysed contigs' histograms (summed; pooled run-wide by the 4,096-cell rule)."""
    histograms = [np.asarray(h) for h in histograms]
    if not histograms:
        return class_priors(np.zeros((len(CARRIER_CLASS_EDGES) + 1, 1), dtype=np.int64))
    width = max(h.shape[1] for h in histograms)
    total = np.zeros((histograms[0].shape[0], width), dtype=np.int64)
    for h in histograms:
        total[:, : h.shape[1]] += h.astype(np.int64)
    return class_priors(total)


def refit_chromosome(
    painting: Painting, evidence: ContigEvidence, config: RefitParameters, *, reverse: bool = False,
    priors: AcceptancePriors | None = None, emission_cohort=None, site_miss: SiteMiss | None = None,
    read_model=None, corrected_rows: tuple[int, ...] = (),
    contamination_weights: np.ndarray | None = None,
) -> FounderRefit:
    """Refit every painted component of one chromosome; the painting is unchanged.

    ``painting`` must carry its panels (painting.records.load(..., assembly=assembly));
    ``evidence`` is the contig's evidence (its founder view is used here). ``priors``: the run's class priors
    (run_priors over every analysed contig); without them the contig's own histogram (a one-contig run).
    ``emission_cohort``: the redraw law of the painting's own emissions (the calibration's reference law; None: the
    evidence's cohort law, as a painting without calibration reads). The carriers are the decoded pair path with no
    release gate; every carrier cell is weighted by the held-out probability of its class pair (FR08,
    science.refit.weights; the full-data mass on the read-state route) and every count (carrier classes, supporters)
    counts each carrier by its mass of the row (4.36); the class priors' histogram (chromosome_histogram) scores the
    same cells. ``site_miss``: the run's site allele-loss rates on this contig (FR09, science.refit.miss; None: m = 0
    everywhere). When ``evidence.counts`` and ``read_model`` are both supplied, also runs the per-founder Quasi-Poisson
    read-yield channel and loss-only refit (FR10, science.refit.yield_loss), weighting samples continuously by
    ``1 - contamination_weights`` (and excluding ``evidence.founder_excluded`` and ``corrected_rows``) and smoothly
    attenuating Front-1A ``site_miss`` loss/conversion/misfit sites, followed by artefact withholding (M-B16,
    science.refit.yield_loss.withhold_artefact_alleles). Each component's inference is its published calls at the
    panel's kept sites, -1 elsewhere (M-B12).
    """
    if emission_cohort is None:
        emission_cohort = evidence.loo_frequencies
    units, stream_chunks = _component_streams(painting, evidence, config, site_miss, emission_cohort)
    if priors is None:
        priors = run_priors([chromosome_histogram(painting, evidence, config, site_miss, emission_cohort)])

    use_yield = evidence.counts is not None and read_model is not None
    depth_cache = None
    yield_sample_weights = None
    if use_yield:
        counts_source = evidence.counts
        positions_all = np.asarray(evidence.positions, dtype=np.int64)
        yield_excluded = np.asarray(evidence.founder_excluded, dtype=np.bool_).copy()
        if contamination_weights is None:
            contamination_weights = getattr(evidence.likelihoods, "contamination_weights", None)
        if contamination_weights is not None:
            cw = np.clip(np.asarray(contamination_weights, dtype=np.float64), 0.0, 1.0)
            yield_excluded |= cw >= 1.0
            if np.any((cw > 0.0) & (cw < 1.0)):
                yield_sample_weights = np.where(yield_excluded, 0.0, 1.0 - cw)
        elif corrected_rows:
            yield_excluded[np.asarray(corrected_rows, dtype=np.int64)] = True
        clean = evidence.founder_weights
        if np.any((clean > 0.0) & (clean < 1.0)):
            yield_sample_weights = np.where(yield_excluded, 0.0, clean) if yield_sample_weights is None else (
                yield_sample_weights * clean
            )
        # A24-16: fuse contig_depth_profile + estimate_component_yields counts scan into one pass within RAM cap.
        mu, site_dp, denom, depth_cache = contig_depth_profile(
            counts_source, yield_excluded, return_depth=True, sample_weights=yield_sample_weights
        )
        positive_dp = site_dp[site_dp > 0]
        med_site_dp = float(np.median(positive_dp)) if len(positive_dp) else 1.0
        err_s, het_s = read_model.error_and_heterozygote()
        inv_conc = float(read_model.heterozygote_inverse_concentration)
        yield_cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
        skip_ev_all, skip_w_all = _site_miss_skip_weights(site_miss)
        skip_ev_sites = skip_ev_all[skip_w_all >= 1.0] if len(skip_ev_all) else np.zeros(0, dtype=np.int64)

    classes = len(priors.cells)
    changed_by_class = np.zeros(classes, dtype=np.int64)
    filled_by_class = np.zeros(classes, dtype=np.int64)
    guard_sites = 0
    certificate = np.zeros(3, dtype=np.int64)
    components = []
    for component, panel, sites in units:
        n_rows_p, n_cols_p = panel.released.shape
        n_samples = len(component.eligible)
        active_cols = np.zeros(0, dtype=np.int64)
        active_rho = np.ones((n_rows_p, 0), dtype=np.float64)
        if use_yield:
            if (
                component.paths is not None
                and component.pair_states is not None
                and component.pair_masses is not None
            ):
                y_lab0, y_lab1, y_bin_mass = _ungated_bin_carriers(component)
                if yield_sample_weights is not None:
                    y_bin_w = y_bin_mass * yield_sample_weights[:, None]
                else:
                    y_bin_w = y_bin_mass
            else:
                y_lab0 = component.labels[:, 0, :]
                y_lab1 = component.labels[:, 1, :]
                y_bin_w = (
                    None
                    if yield_sample_weights is None
                    else np.repeat(yield_sample_weights[:, None], y_lab0.shape[1], axis=1)
                )
            y_est = estimate_component_yields(
                counts_source,
                sites,
                positions_all[sites],
                y_lab0,
                y_lab1,
                component.bins.edges,
                yield_excluded,
                n_rows_p,
                mu,
                site_dp,
                denom,
                depth=depth_cache,
                median_site_dp=med_site_dp,
                sample_bin_weights=y_bin_w,
            )
            active_cols = y_est.active_sites
            active_rho = y_est.rho_loss
            if len(active_cols) and len(skip_ev_all):
                ev_act = sites[active_cols]
                pos = np.searchsorted(skip_ev_all, ev_act, side="left")
                in_skip = pos < len(skip_ev_all)
                in_skip[in_skip] = skip_ev_all[pos[in_skip]] == ev_act[in_skip]
                if np.any(in_skip):
                    active_rho = active_rho.copy()
                    sw_hit = skip_w_all[pos[in_skip]]
                    active_rho[:, in_skip] = 1.0 - (1.0 - active_rho[:, in_skip]) * (1.0 - sw_hit[None, :])
                    keep_yield = active_rho.min(axis=0) < 1.0 - 1e-12
                    active_cols = active_cols[keep_yield]
                    active_rho = np.ascontiguousarray(active_rho[:, keep_yield], dtype=np.float64)

        n_active = len(active_cols)
        kept = np.asarray(panel.kept, dtype=np.bool_)
        stream_yield = bool(n_active and n_active * n_samples * 29 > max(0, int(_YIELD_BUFFER_BYTES)))
        corr_mask = yield_excluded if n_active else None
        active_labels = np.empty((n_samples, 2, n_active), dtype=np.int16) if (n_active and not stream_yield) else None
        active_masses = np.empty((n_samples, n_active, 3), dtype=np.float64) if (n_active and not stream_yield) else None
        active_observed = np.empty((n_samples, n_active), dtype=np.bool_) if (n_active and not stream_yield) else None

        refit_calls = np.empty((n_rows_p, n_cols_p), dtype=np.int8)
        cell_class = np.empty((n_rows_p, n_cols_p), dtype=np.int8)
        published = np.empty((n_rows_p, n_cols_p), dtype=np.int8) if stream_yield else None
        inference = np.empty((n_rows_p, n_cols_p), dtype=np.int8) if stream_yield else None
        yield_moved = np.zeros((n_rows_p, n_cols_p), dtype=np.bool_) if stream_yield else None
        # A24-16: avoid dense float64[K, L] gain and dense guard/residual arrays; keep sparse changed-cell gains.
        primary_gains: dict[tuple[int, int], float] = {}
        for c0, c1, labels, likelihoods, observed, masses in stream_chunks(component, panel, sites):
            c_calls, c_gain, c_guard, c_class, c_res = refit_alleles(
                panel.released[:, c0:c1],
                labels[:, 0],
                labels[:, 1],
                likelihoods,
                observed,
                np.arange(c1 - c0, dtype=np.int64),
                thresholds=priors.threshold,
                release_log_odds=RELEASE_LOG_ODDS,
                # A flat fill prior (ADVICE2 section 16): with the cohort allele frequency as the prior, wrong fills
                # exceeded the flat arm's on the development replays, so a fill weighs the carriers' evidence alone.
                cohort_alt=np.full(c1 - c0, 0.5),
                coordinate_sweeps=config.coordinate_sweeps,
                min_supporters=config.min_supporters,
                reverse=reverse,
                mass_first=masses[:, :, 1],
                mass_second=masses[:, :, 2],
                pair_mass=masses[:, :, 0],
            )
            if c1 > c0:
                refit_calls[:, c0:c1] = c_calls
                cell_class[:, c0:c1] = c_class
                guard_sites += int(np.count_nonzero(c_guard))
                certificate += c_res.sum(axis=1)
                mr, mc = np.nonzero(c_calls != panel.released[:, c0:c1])
                if len(mr):
                    for r_m, c_m, g_m in zip(mr.tolist(), mc.tolist(), c_gain[mr, mc].tolist(), strict=True):
                        primary_gains[(r_m, c0 + c_m)] = g_m
                if stream_yield:
                    assert published is not None and inference is not None and yield_moved is not None
                    assert corr_mask is not None
                    pub_c = withhold_unidentified(c_calls, c_class, priors.threshold)
                    inf_c = np.where(kept[None, c0:c1], pub_c, -1).astype(np.int8)
                    a0 = int(np.searchsorted(active_cols, c0, side="left"))
                    a1 = int(np.searchsorted(active_cols, c1, side="left"))
                    if a1 > a0:
                        local_a = active_cols[a0:a1] - c0
                        cc_a = cell_class[:, c0 + local_a]
                        prior_a = np.where(
                            cc_a >= 0, priors.threshold[np.maximum(cc_a, 0)], float(RELEASE_LOG_ODDS)
                        )
                        pub_new, inf_new = refit_yield_loss(
                            pub_c,
                            inf_c,
                            kept[c0:c1],
                            labels,
                            masses[:, :, 0],
                            observed,
                            counts_source,
                            sites[c0:c1],
                            yield_cohort,
                            local_a,
                            active_rho[:, a0:a1],
                            err_s,
                            het_s,
                            inv_conc,
                            float(painting.robustness_epsilon),
                            float(painting.allele_misread),
                            int(config.min_supporters),
                            mass_first=masses[:, :, 1],
                            mass_second=masses[:, :, 2],
                            excluded_rows=yield_excluded,
                            skip_ev_sites=skip_ev_sites,
                            skip_sorted=True,
                            prior_penalties=prior_a,
                            sample_weights=yield_sample_weights,
                        )
                        ym_c = pub_new != pub_c
                        yield_moved[:, c0:c1] = ym_c
                        _update_yield_filled_classes(
                            cell_class[:, c0:c1], ym_c, panel.released[:, c0:c1], pub_new, local_a,
                            labels, masses, observed, corr_mask, packed=False,
                            sample_weights=yield_sample_weights,
                        )
                        published[:, c0:c1] = pub_new
                        inference[:, c0:c1] = inf_new
                    else:
                        published[:, c0:c1] = pub_c
                        inference[:, c0:c1] = inf_c
                elif n_active:
                    a0 = int(np.searchsorted(active_cols, c0, side="left"))
                    a1 = int(np.searchsorted(active_cols, c1, side="left"))
                    if a1 > a0:
                        local_a = active_cols[a0:a1] - c0
                        assert active_labels is not None and active_masses is not None and active_observed is not None
                        active_labels[:, :, a0:a1] = labels[:, :, local_a]
                        active_masses[:, a0:a1, :] = masses[:, local_a, :]
                        active_observed[:, a0:a1] = observed[:, local_a]
            del labels, likelihoods, observed, masses

        # Published calls: a called cell the refit scores but cannot identify (one scoring carrier) is released
        # unknown (withhold_unidentified). The changed cells and class counts below are the refit's moves. The
        # inference is the published calls at the panel's kept sites (M-B12, 4.45: refit fills reach it, withheld
        # cells leave it, so family phase never reads an allele the refit declined to publish).
        primary_moved = refit_calls != panel.released
        yield_sites: np.ndarray | None = active_cols if n_active else None
        yield_rho: np.ndarray | None = active_rho if n_active else None
        if not stream_yield:
            published = withhold_unidentified(refit_calls, cell_class, priors.threshold)
            inference = np.where(kept[None, :], published, -1).astype(np.int8)
            yield_moved = np.zeros(refit_calls.shape, dtype=np.bool_)
            if n_active:
                assert active_labels is not None and active_masses is not None and active_observed is not None
                assert yield_sites is not None and yield_rho is not None and corr_mask is not None
                published_before = published
                cc_act = cell_class[:, yield_sites]
                prior_act = np.where(
                    cc_act >= 0, priors.threshold[np.maximum(cc_act, 0)], float(RELEASE_LOG_ODDS)
                )
                published, inference = refit_yield_loss(
                    published,
                    inference,
                    kept,
                    active_labels,
                    active_masses[:, :, 0],
                    active_observed,
                    counts_source,
                    sites,
                    yield_cohort,
                    yield_sites,
                    yield_rho,
                    err_s,
                    het_s,
                    inv_conc,
                    float(painting.robustness_epsilon),
                    float(painting.allele_misread),
                    int(config.min_supporters),
                    mass_first=active_masses[:, :, 1],
                    mass_second=active_masses[:, :, 2],
                    excluded_rows=yield_excluded,
                    skip_ev_sites=skip_ev_sites,
                    skip_sorted=True,
                    prior_penalties=prior_act,
                    sample_weights=yield_sample_weights,
                )
                yield_moved = published != published_before
                _update_yield_filled_classes(
                    cell_class, yield_moved, panel.released, published, yield_sites,
                    active_labels, active_masses, active_observed, corr_mask, packed=True,
                    sample_weights=yield_sample_weights,
                )
                del active_labels, active_masses, active_observed
        assert published is not None and inference is not None and yield_moved is not None
        withheld = None
        if use_yield and component.bins.n_bins > 0:
            # M-B16 (4.45): founder-conditioned allelic dropout and copy-gain / paralog withholding on every called
            # cell, site-miss classes included (science.refit.yield_loss.withhold_artefact_alleles).
            lab0, lab1, site_bin, bin_masses = _artefact_carriers(component, panel)
            gain_sites = y_est.gain_sites if y_est.gain_sites is not None else np.zeros(0, dtype=np.int64)
            gain_rho = y_est.gain_rho if y_est.gain_rho is not None else np.ones((n_rows_p, 0), dtype=np.float64)
            published, inference, withheld = withhold_artefact_alleles(
                published,
                kept,
                lab0,
                lab1,
                site_bin,
                bin_masses,
                counts_source,
                sites,
                yield_cohort,
                gain_sites,
                gain_rho,
                err_s,
                het_s,
                inv_conc,
                float(painting.robustness_epsilon),
                float(painting.allele_misread),
                int(config.min_supporters),
                excluded_rows=yield_excluded,
                sample_weights=yield_sample_weights,
            )
            del lab0, lab1, site_bin, bin_masses
        final_moved = yield_moved if withheld is None else yield_moved | withheld
        if np.any(final_moved):
            refit_calls = np.array(refit_calls, dtype=np.int8, copy=True)
            refit_calls[final_moved] = published[final_moved]
        inference = np.where(kept[None, :], published, -1).astype(np.int8)
        rows, columns = np.nonzero(refit_calls != panel.released)
        pm_at = primary_moved[rows, columns]
        ym_at = yield_moved[rows, columns]
        move_source = np.where(
            ym_at,
            np.where(pm_at, int(RefitMoveSource.PRIMARY_OVERRIDDEN_BY_YIELD), int(RefitMoveSource.YIELD_ONLY)),
            int(RefitMoveSource.PRIMARY),
        ).astype(np.uint8)
        if withheld is not None:
            move_source[withheld[rows, columns]] = int(RefitMoveSource.ARTEFACT_WITHHELD)
        move_gain = np.asarray(
            [
                np.nan if source != int(RefitMoveSource.PRIMARY) else primary_gains.get((r_m, c_m), 0.0)
                for r_m, c_m, source in zip(rows.tolist(), columns.tolist(), move_source.tolist(), strict=True)
            ],
            dtype=np.float64,
        )
        reversed_by_yield = primary_moved & yield_moved & (refit_calls == panel.released)
        if withheld is not None:
            reversed_by_yield &= ~withheld
        yield_reversed = int(np.count_nonzero(reversed_by_yield))
        filled = panel.released[rows, columns] < 0
        released = refit_calls[rows, columns] >= 0
        index = cell_class[rows, columns].astype(np.int64)
        valid = index >= 0
        np.add.at(changed_by_class, index[valid & ~filled & released], 1)
        np.add.at(filled_by_class, index[valid & filled], 1)
        components.append(
            ComponentRefit(
                released=published,
                inference=inference,
                panel=replace(panel, released=published, inference=inference),
                changed_rows=rows.astype(np.int64),
                changed_sites=columns.astype(np.int64),
                gain_nats=move_gain,
                filled=filled,
                yield_sites=yield_sites,
                yield_rho=yield_rho,
                move_source=move_source,
                yield_reversed_alleles=yield_reversed,
                changed_inference_alleles=int(np.count_nonzero(inference != panel.inference)),
            )
        )
    del depth_cache
    excluded = tuple(
        sample for sample, flag in zip(evidence.sample_ids, evidence.founder_excluded, strict=True) if flag
    )
    return FounderRefit(
        contig=painting.contig,
        sample_ids=tuple(painting.sample_ids),
        components=tuple(components),
        excluded_samples=excluded,
        class_cells=np.asarray(priors.cells, dtype=np.int64),
        class_positive=np.asarray(priors.positive, dtype=np.int64),
        class_discordance=np.asarray(priors.coefficient, dtype=np.float64),
        class_penalty=np.asarray(priors.penalty, dtype=np.float64),
        class_bound=np.asarray(priors.bound, dtype=bool),
        class_changed=changed_by_class,
        class_filled=filled_by_class,
        guard_sites=guard_sites,
        eligible_remaining=int(certificate[0]),
        refused_by_support=int(certificate[1]),
        eligible_after_fills=int(certificate[2]),
    )


@dataclass(frozen=True)
class RefitSummary:
    """Exact per-contig counts and median accepted/ambiguous-cell primary-refit gain."""

    contig: str = record_field("report", dtype="str", units="1")
    components: int = record_field("report", dtype="int64", units="1")
    founder_rows: int = record_field("report", dtype="int64", units="1")
    sites: int = record_field("report", dtype="int64", units="1")
    called_alleles: int = record_field("report", dtype="int64", units="1")
    changed_alleles: int = record_field("report", dtype="int64", units="1")
    ambiguous_alleles: int = record_field("report", dtype="int64", units="1")
    filled_alleles: int = record_field("report", dtype="int64", units="1")
    changed_inference_alleles: int = record_field("report", dtype="int64", units="1")
    changed_sites: int = record_field("report", dtype="int64", units="1")
    median_changed_gain_nats: float | None = record_field("report", dtype="float64", units="nats")
    excluded_samples: tuple[str, ...] = record_field("report", dtype="tuple[str]", units="1")
    guard_sites: int = record_field("report", dtype="int64", units="1", default=0)
    yield_changed_alleles: int = record_field("report", dtype="int64", units="1", default=0)
    yield_reversed_alleles: int = record_field("report", dtype="int64", units="1", default=0)


def summary(refit: FounderRefit) -> RefitSummary:
    """Small per-chromosome summary (log line, stage summary table)."""
    primary_parts = []
    yield_changed = 0
    yield_reversed = 0
    total_changed = 0
    for component in refit.components:
        total_changed += len(component.changed_rows)
        yield_reversed += int(component.yield_reversed_alleles)
        if component.move_source is not None:
            primary_mask = (component.move_source == int(RefitMoveSource.PRIMARY)) & np.isfinite(component.gain_nats)
            if np.any(primary_mask):
                primary_parts.append(component.gain_nats[primary_mask])
            yield_changed += int(np.count_nonzero(
                (component.move_source == int(RefitMoveSource.YIELD_ONLY))
                | (component.move_source == int(RefitMoveSource.PRIMARY_OVERRIDDEN_BY_YIELD))
            ))
        else:
            finite_mask = np.isfinite(component.gain_nats)
            if np.any(finite_mask):
                primary_parts.append(component.gain_nats[finite_mask])
    primary_gains = np.concatenate(primary_parts) if primary_parts else np.zeros(0, dtype=np.float64)
    return RefitSummary(
        contig=refit.contig,
        components=len(refit.components),
        founder_rows=sum(c.released.shape[0] for c in refit.components),
        sites=sum(c.released.shape[1] for c in refit.components),
        called_alleles=sum(int(np.sum(c.released >= 0)) for c in refit.components),
        changed_alleles=total_changed,
        ambiguous_alleles=sum(int(np.sum(c.released[c.changed_rows, c.changed_sites] < 0)) for c in refit.components),
        filled_alleles=sum(int(np.sum(c.filled)) for c in refit.components),
        changed_inference_alleles=sum(c.changed_inference_alleles for c in refit.components),
        changed_sites=sum(len(np.unique(c.changed_sites)) for c in refit.components),
        median_changed_gain_nats=float(np.median(primary_gains)) if len(primary_gains) else None,
        excluded_samples=tuple(refit.excluded_samples),
        guard_sites=int(refit.guard_sites),
        yield_changed_alleles=yield_changed,
        yield_reversed_alleles=yield_reversed,
    )
