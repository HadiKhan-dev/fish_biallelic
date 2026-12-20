"""The site allele-loss rate m_j, estimated after the painting from held-out copying structure (4.34; lab434m M3-M5,
code review rev434a).

The observation law's miss channel (science.shared.observation) needs each site's signed rate m_j: ALT loss (m > 0,
L_m(1) = (1 - m) L(1) + m L(0)) or REF loss (m < 0, the same law with the allele labels exchanged). Before founders
exist it is not identifiable (a site with lost evidence of one allele is an ordinary site of another dosage law), so it
is estimated after the painting, from the copying structure that the painting has found, and read from the founder
refit on. Every class runs in both allele directions with the two directions sharing one prior share and one rate law,
so the estimator is equivariant under swapping the allele labels (REF/ALT counts, likelihoods 0 <-> 2, the cohort law
and the panel alleles): a swapped input swaps every direction and gives the same rates with their signs reversed.

Sites. Only the painting's selected marker columns are rated (the sites the painting reads, where it predicts the
latent dosages the redraw law needs); every other panel column keeps m = 0.

Carriers, held out. A site's carriers are the founder refit's posterior carriers (science.refit.weights, 4.36): each
sample's decoded pair where both tracks are singleton anchored classes, with no release gate, each cell weighted by the
pair's faithful posterior mass at the site's bin WITHOUT the site's evidence (carrier_masses: the held-out mass on the
genotype-likelihood route, the full-data mass on the read-state route). A cell of weight w is scored as
w lambda(g) + (1 - w) B, B = sum_g q(g) lambda(g) the cohort draw of the same class law: a carrier the posterior doubts
explains its reads as a sample that does not carry the pair, so its own reads cannot make it a confident carrier, and
every site's profile, the input of the run's share fit, is held out alike (a cell of weight 0 is not scored). Held out
conditional on the run's fitted inputs: the copying model, the design effects, the tempering corrections, the
calibration's reference law and read setup, the panel and the start alleles were fitted with every site, and that
dependence remains.

Cell laws, the deployed read model. Each carrier cell is scored on its REF/ALT counts (r, a) under the library read
model the evidence stage fitted and from which the genotype likelihoods were made (science.evidence.likelihoods: per
library hom error e, heterozygote ALT mean h and the heterozygote's beta-binomial inverse concentration k), so the
ordinary class's cell likelihood is the deployed L up to a per-cell constant (the binomial coefficient and the
normalisation, common to every class), and the misread d and the outlier redraw eps (latent cohort law q) are the
painting's, as the refit applies them: (1 - eps) (K_d lambda)(g) + eps sum_g' q(g') lambda(g'). The site classes,
each graded class in both allele directions:
    ordinary          lambda = the deployed law;
    allele loss at m  the observation law's channel of lambda (the lost branch is the read model's own law of the
                      surviving allele's homozygote, the lost allele's homozygote at m f, f = 0): ALT loss
                      lambda_m(1) = (1 - m) lambda(1) + m lambda(0), REF loss lambda_m(1) = (1 - m) lambda(1) +
                      m lambda(2);
    conversion at c   one allele's reads read as the other at a site rate c in every genotype: REF -> ALT moves the
                      ALT means e -> e + (1 - e) c, h -> h + (1 - h) c and a hom-ALT cell's REF mean e -> e (1 - c);
                      ALT -> REF the mirror image (a hom-ALT cell's REF mean e -> e + (1 - e) c, h -> h (1 - c), a
                      hom-REF cell's ALT mean e -> e (1 - c));
    site misfit at d' a site-specific redraw against the cohort law: (1 - d') lambda(g) + d' sum_g' q(g') lambda(g')
                      (direction-free);
    balance shift b   the heterozygote's ALT mean is the site's b (an ALT deficit) or 1 - b (a REF deficit) instead of
                      the library's h (k kept).
For every class, direction and rate on its grid the site's founder alleles (all rows, binary) are refitted by
coordinate ascent to convergence (single-row flips strictly raising the profile, guard MISS_ALLELE_SWEEPS, from the
painting panel's alleles, an uncalled one started at the site's majority allele under the latent cohort law:
_start_alleles) on the same cells.

Run (fit_site_classes): a site mixture whose components are the ordinary law, ALT loss and REF loss at one rate m1 of
the loss grid (the two sharing one share), and every rate of the conversion (both directions sharing each rate's
share), misfit and balance (b and 1 - b sharing one share) grids, so a graded class's site likelihood is a marginal
over its rates, never a per-site maximum (a maximum would give the graded classes a per-site bonus the one-rate loss
class lacks). The shares are at their maximum likelihood (the concave share likelihood maximised by a log-barrier Newton
path over the share groups, deterministic, until a plain EM update moves no share by more than MISS_SHARE_TOLERANCE:
_shares) for every m1, and the m1 of the largest total log likelihood is kept. A site is hard in a direction when its
normalized weight of that direction's loss component is at least RELEASE_POSTERIOR (against every component); its rate
is its best rate of that direction on the evaluated grid, signed by the direction. Every other site keeps m = 0.
In 4.38, conversion and misfit sites whose summed class weight reaches RELEASE_POSTERIOR also export sparse normalized
component weights over ordinary plus the gated class (gated_site_classes), materialized on demand into
posterior-marginalized likelihoods (site_class_likelihoods) for the refit and every later stage; the balance class only
keeps balance-shifted sites out of the exported classes. A further class is one more block of the component table
(_component_table).

Method: docs/methods/refit.md#fr09
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import math
from dataclasses import dataclass

import numpy as np
from numba import prange

from ...contracts.likelihoods import readonly
from ...core.errors import InvariantError
from ...core.kernels import bounded_team, kernel, ro_view
from ..shared.cohort import gather_laws, painting_cohort
from ..shared.observation import misread_unordered, miss_unordered
from ..shared.parameters import HOMOZYGOTE_MISS_FACTOR, RELEASE_POSTERIOR
from .parameters import (
    MISS_ALLELE_SWEEPS,
    MISS_BALANCE_GRID,
    MISS_CONVERSION_GRID,
    MISS_COUNT_TABLE_DEPTH,
    MISS_LOG_FLOOR,
    MISS_MISFIT_GRID,
    MISS_RATE_GRID,
    MISS_SHARE_CHUNK,
    MISS_SHARE_ITERATIONS,
    MISS_SHARE_START,
    MISS_SHARE_TOLERANCE,
    MISS_SITE_TILE,
)

__all__ = ["CLASSES", "CountLaw", "iter_posterior_carriers", "posterior_carriers", "site_profiles", "SiteProfiles",
           "SiteClasses", "fit_site_classes", "site_rates", "gated_site_classes", "site_class_likelihoods",
           "class_weights"]

# Target transient working-set cap per streamed posterior-carrier chunk (dimension-only: matches _REFIT_CHUNK_BYTES).
_MISS_CARRIER_CHUNK_BYTES = 256 << 20

CLASSES = ("ordinary", "loss", "conversion", "misfit", "balance")
"""The site classes (each graded class in both allele directions), in the component table's block order
(_component_table)."""


@dataclass(frozen=True)
class SiteProfiles:
    """One contig's profile tables: evidence site indices int64[S] (ascending), scored cells int64[S], and the profile
    log likelihoods of the ordinary class float64[S] and of each graded class and direction float64[S, G]: ALT loss and
    REF loss on ``loss_grid``, REF -> ALT and ALT -> REF conversion on ``conversion_grid``, site misfit on
    ``misfit_grid``, an ALT deficit (heterozygote ALT mean b) and a REF deficit (1 - b) on ``balance_grid``."""

    sites: np.ndarray
    cells: np.ndarray
    ordinary: np.ndarray
    alt_loss: np.ndarray
    ref_loss: np.ndarray
    ref_to_alt: np.ndarray
    alt_to_ref: np.ndarray
    misfit: np.ndarray
    alt_deficit: np.ndarray
    ref_deficit: np.ndarray
    loss_grid: np.ndarray
    conversion_grid: np.ndarray
    misfit_grid: np.ndarray
    balance_grid: np.ndarray


PROFILE_TABLES = ("ordinary", "alt_loss", "ref_loss", "ref_to_alt", "alt_to_ref", "misfit", "alt_deficit",
                  "ref_deficit")
"""SiteProfiles' per-site table fields, in _count_profiles' model order."""


@dataclass(frozen=True)
class SiteClasses:
    """The run's site-class mixture: the loss classes' rate m1 (a value of its grid), the class shares (CLASSES order,
    each the sum of its components' over both directions), the total log likelihood, the eligible sites, the hard
    sites (normalized weight of one direction's loss component >= RELEASE_POSTERIOR), the sites whose normalized weight
    of each class is at least one half (CLASSES order), the share fit's Newton steps, the component shares
    (_component_table order), the hard sites per direction (ALT loss, REF loss), and the chosen fit's simplex KKT gap
    (per site; 0 at the maximum) and whether any m1's fit reached the Newton-step guard (_shares)."""

    hard_rate: float
    shares: tuple[float, ...]
    log_likelihood: float
    eligible_sites: int
    hard_sites: int
    class_sites: tuple[int, ...]
    iterations: int
    component_shares: tuple[float, ...] = ()
    direction_sites: tuple[int, int] = (0, 0)
    kkt_gap: float = 0.0
    capped: bool = False


@dataclass(frozen=True)
class _ComponentCarrierStream:
    """Lazy bounded-RAM carrier producer for one component, yielding (start, stop, first, second, weight) chunks."""

    columns: np.ndarray
    n_samples: int
    iter_chunks: Callable[[], Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]]


def _compact_sorted_bins(site_bin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique_bins, local_index) for a 1D int64 bin-index array (O(len) when non-decreasing)."""
    n = len(site_bin)
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    if n > 1 and bool(np.any(site_bin[1:] < site_bin[:-1])):
        used, inv = np.unique(site_bin, return_inverse=True)
        return np.ascontiguousarray(used, dtype=np.int64), np.ascontiguousarray(inv, dtype=np.int64)
    breaks = np.r_[0, np.flatnonzero(site_bin[1:] != site_bin[:-1]) + 1]
    used = np.ascontiguousarray(site_bin[breaks], dtype=np.int64)
    local = np.repeat(np.arange(len(used), dtype=np.int64), np.diff(np.r_[breaks, n]))
    return used, local


def _slice_rows_bins(array: np.ndarray, row_slice: slice, bin_idx: np.ndarray) -> np.ndarray:
    """Slice ``array[row_slice, bin_idx]``, preferring a contiguous slice when ``bin_idx`` is a unit-step run."""
    if len(bin_idx) and int(bin_idx[-1]) - int(bin_idx[0]) + 1 == len(bin_idx):
        return array[row_slice, int(bin_idx[0]) : int(bin_idx[-1]) + 1]
    return array[row_slice][:, bin_idx]


def _slice_carrier_rows(
    paths: np.ndarray,
    singleton: np.ndarray,
    row_of_state: np.ndarray,
    eligible: np.ndarray,
    row_slice: slice,
    bin_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (carriers int64[n, U, 2], founder_rows int64[n, U, 2]) for ``row_slice`` and ``bin_idx``."""
    if len(bin_idx) and int(bin_idx[-1]) - int(bin_idx[0]) + 1 == len(bin_idx):
        p_sub = np.asarray(paths[row_slice, :, int(bin_idx[0]) : int(bin_idx[-1]) + 1], dtype=np.int64)
    else:
        p_sub = np.asarray(paths[row_slice][:, :, bin_idx], dtype=np.int64)
    named = (p_sub >= 0) & singleton[np.maximum(p_sub, 0)] & eligible[row_slice, None, None]
    both = named[:, 0, :] & named[:, 1, :]
    carriers = np.where(both[:, :, None], np.transpose(p_sub, (0, 2, 1)), -1)
    row_labels = np.where(carriers >= 0, row_of_state[np.maximum(carriers, 0)], -1)
    return carriers, row_labels


def iter_posterior_carriers(
    painting, evidence, emission_cohort, *, chunk_bytes: int | None = None
) -> list[_ComponentCarrierStream]:
    """Stream per-component posterior carriers in bounded site/sample chunks (``<= chunk_bytes``, default
    ``_MISS_CARRIER_CHUNK_BYTES = 256 MiB``) without materializing full ``[N, S]`` label or weight arrays.

    Each returned stream entry holds ``columns`` (int64[S] evidence columns of the component's selected sites) and
    ``iter_chunks()``, yielding ``(start, stop, first, second, weight)`` slices matching ``posterior_carriers``.
    """
    from ...contracts.likelihoods import gather_likelihoods
    from ...contracts.observations import gather_observed
    from ...contracts.painting import state_alt_probabilities
    from ..painting.parameters import INFORMATIVE_SPREAD
    from . import weights as _weights
    from .weights import (
        _bin_informative_counts,
        _carrier_bin_masses,
        _divisors,
        _frozen,
        _held_out_kernel,
        painting_mixed,
    )

    budget = max(1, int(_MISS_CARRIER_CHUNK_BYTES if chunk_bytes is None else chunk_bytes))
    founder = evidence.founder_view()
    native_weights = (
        getattr(_weights.carrier_masses, "__module__", None) == _weights.__name__
        and getattr(_weights.carrier_masses, "__name__", None) == "carrier_masses"
        and getattr(_weights.carrier_labels, "__module__", None) == _weights.__name__
        and getattr(_weights.carrier_labels, "__name__", None) == "carrier_labels"
    )
    use_fast_path = native_weights and hasattr(painting, "parameters")
    gl_route = (painting.parameters.read_classes == 1) if use_fast_path else True
    streams: list[_ComponentCarrierStream] = []

    for component in painting.components:
        selected = np.asarray(component.states.site_indices, dtype=np.int64)
        panel = component.panel
        sites = np.asarray(panel.site_indices(), dtype=np.int64)
        columns = np.ascontiguousarray(sites[selected], dtype=np.int64)
        n_samples = int(component.labels.shape[0])
        n_sel = len(selected)
        if not n_sel:
            streams.append(_ComponentCarrierStream(columns, n_samples, lambda: iter(())))
            continue
        if not use_fast_path:
            def _fallback_iter(
                component=component, panel=panel, sites=sites, selected=selected,
                n_samples=n_samples, n_sel=n_sel,
            ):
                raw = gather_likelihoods(founder.likelihoods, sites)
                obs = gather_observed(evidence.observed, sites)
                weight_full = _weights.carrier_masses(painting, component, panel, raw, obs, sites, emission_cohort)
                del raw, obs
                labels = np.asarray(_weights.carrier_labels(component, np.asarray(component.states.positions)))
                step = max(1, budget // max(1, n_samples * 32))
                for s0 in range(0, n_sel, step):
                    s1 = min(n_sel, s0 + step)
                    l0 = labels[:, 0, s0:s1]
                    l1 = labels[:, 1, s0:s1]
                    both = (l0 >= 0) & (l1 >= 0)
                    yield (
                        s0, s1,
                        np.ascontiguousarray(np.where(both, l0, -1), dtype=np.int64),
                        np.ascontiguousarray(np.where(both, l1, -1), dtype=np.int64),
                        np.ascontiguousarray(np.where(both, weight_full[:, selected[s0:s1], 0], 0.0), dtype=np.float64),
                    )
                del labels, weight_full

            streams.append(_ComponentCarrierStream(columns, n_samples, _fallback_iter))
            continue

        bins = component.bins
        n_bins = int(bins.n_bins)
        if n_bins == 0:
            def _empty_bins_iter(n_samples=n_samples, n_sel=n_sel):
                step = max(1, budget // max(1, n_samples * 24))
                for s0 in range(0, n_sel, step):
                    s1 = min(n_sel, s0 + step)
                    width = s1 - s0
                    yield (
                        s0, s1,
                        np.full((n_samples, width), -1, dtype=np.int64),
                        np.full((n_samples, width), -1, dtype=np.int64),
                        np.zeros((n_samples, width), dtype=np.float64),
                    )

            streams.append(_ComponentCarrierStream(columns, n_samples, _empty_bins_iter))
            continue

        if component.paths is None:
            raise InvariantError("the refit's posterior carriers need the painting's decoded pair path")
        if component.pair_masses is None or component.pair_states is None:
            raise InvariantError("the refit's posterior carrier masses need the painting's pair masses")

        states = component.states
        n_states = int(states.n_states)
        anchored = np.asarray(states.anchored, dtype=bool)
        singleton = np.zeros(n_states, dtype=bool)
        singleton[:-1] = anchored & np.asarray([len(members) == 1 for members in states.classes], dtype=bool)
        row_of_state = np.full(n_states, -1, dtype=np.int64)
        for state, members in enumerate(states.classes):
            if len(members) == 1:
                row_of_state[state] = members[0]
        eligible = np.asarray(component.eligible, dtype=bool)
        paths = np.asarray(component.paths)
        pair_states = np.asarray(component.pair_states)
        pair_masses = np.asarray(component.pair_masses)
        top = int(pair_masses.shape[2])
        positions = np.asarray(states.positions, dtype=np.int64)
        edges = np.asarray(bins.edges, dtype=np.int64)

        if not gl_route:
            def _read_state_iter(
                n_samples=n_samples, n_sel=n_sel, n_bins=n_bins, top=top,
                positions=positions, edges=edges, paths=paths, pair_states=pair_states,
                pair_masses=pair_masses, singleton=singleton, row_of_state=row_of_state, eligible=eligible,
            ):
                # Read-state route uses full-data bin pair masses directly and never materialises raw GLs.
                per_cell = 64 + 6 * top
                chunk_sites = max(1, budget // max(1, n_samples * per_cell))
                sample_block = max(1, min(n_samples, budget // max(1, chunk_sites * per_cell))) if n_samples else 1
                for s0 in range(0, n_sel, chunk_sites):
                    s1 = min(n_sel, s0 + chunk_sites)
                    width = s1 - s0
                    f_ch = np.full((n_samples, width), -1, dtype=np.int64)
                    s_ch = np.full((n_samples, width), -1, dtype=np.int64)
                    w_ch = np.zeros((n_samples, width), dtype=np.float64)
                    if n_samples:
                        pos_bin = np.searchsorted(edges, positions[s0:s1], side="right") - 1
                        inside = np.flatnonzero((pos_bin >= 0) & (pos_bin < n_bins))
                        if len(inside):
                            pos_used, pos_loc = _compact_sorted_bins(pos_bin[inside])
                            for r0 in range(0, n_samples, sample_block):
                                r1 = min(n_samples, r0 + sample_block)
                                r_slice = slice(r0, r1)
                                carriers_sub, labels_sub = _slice_carrier_rows(
                                    paths, singleton, row_of_state, eligible, r_slice, pos_used,
                                )
                                with bounded_team(r1 - r0):
                                    full = _carrier_bin_masses(
                                        _frozen(_slice_rows_bins(pair_states, r_slice, pos_used), np.uint8),
                                        _frozen(_slice_rows_bins(pair_masses, r_slice, pos_used), np.float32),
                                        _frozen(carriers_sub, np.int64),
                                    )
                                f_in = labels_sub[:, pos_loc, 0]
                                s_in = labels_sub[:, pos_loc, 1]
                                both = (f_in >= 0) & (s_in >= 0)
                                f_ch[r0:r1, inside] = np.where(both, f_in, -1)
                                s_ch[r0:r1, inside] = np.where(both, s_in, -1)
                                w_ch[r0:r1, inside] = np.where(both, full[:, pos_loc, 0], 0.0)
                                del carriers_sub, labels_sub, full
                    yield s0, s1, f_ch, s_ch, w_ch

            streams.append(_ComponentCarrierStream(columns, n_samples, _read_state_iter))
            continue

        # GL route: group reference windows up to chunk_bytes (single pass); split oversized windows in 2 passes.
        starts = np.asarray(bins.starts, dtype=np.int64)
        stops = np.asarray(bins.stops, dtype=np.int64)
        w_idx = np.asarray(bins.window_index, dtype=np.int64)
        if w_idx.ndim != 1 or len(w_idx) != n_bins:
            raise ValueError(f"window_index must have shape ({n_bins},); got {w_idx.shape}")
        if n_bins > 1 and bool(np.any(w_idx[1:] < w_idx[:-1])):
            raise ValueError("window_index must be non-decreasing")
        contiguous_bins = (
            int(starts[0]) == 0
            and int(stops[-1]) == n_sel
            and bool(np.all(stops >= starts))
            and (n_bins == 1 or bool(np.array_equal(starts[1:], stops[:-1])))
        )
        if contiguous_bins:
            sel_bin = np.repeat(np.arange(n_bins, dtype=np.int64), stops - starts)
        else:
            sel_bin = np.full(n_sel, -1, dtype=np.int64)
            for b in range(n_bins):
                lo = max(0, int(starts[b]))
                hi = min(n_sel, int(stops[b]))
                if hi > lo:
                    sel_bin[lo:hi] = b
        named_alleles = np.asarray(states.named_alleles)
        bg_freq = np.asarray(states.background_frequency, dtype=np.float64)
        corr = float(component.transitions.site_correlation)
        floor_prob = float(math.exp(painting.parameters.emission_log_floor))
        eps = float(painting.robustness_epsilon)
        mis = float(painting.allele_misread)

        def _gl_iter(
            columns=columns, n_samples=n_samples, n_sel=n_sel, n_bins=n_bins, n_states=n_states, top=top,
            positions=positions, edges=edges, paths=paths, pair_states=pair_states, pair_masses=pair_masses,
            singleton=singleton, row_of_state=row_of_state, eligible=eligible, starts=starts, stops=stops,
            w_idx=w_idx, sel_bin=sel_bin, contiguous_bins=contiguous_bins, named_alleles=named_alleles,
            bg_freq=bg_freq, corr=corr, floor_prob=floor_prob, eps=eps, mis=mis,
        ):
            per_cell = 137 + 6 * top
            chunk_sites = max(1, budget // max(1, n_samples * per_cell + 8 * n_states))
            max_bins = max(1, budget // max(1, n_samples * (24 + 6 * top)))
            sample_block = max(1, min(n_samples, budget // max(1, chunk_sites * per_cell))) if n_samples else 1
            one_bin = np.zeros(1, dtype=np.int64)

            def _emit_slice(
                s0: int, s1: int, sel_used: np.ndarray, loc_sb: np.ndarray,
                local_starts: np.ndarray, win_sub: np.ndarray | None, div_override: np.ndarray | None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                width = s1 - s0
                f_ch = np.full((n_samples, width), -1, dtype=np.int64)
                s_ch = np.full((n_samples, width), -1, dtype=np.int64)
                w_ch = np.zeros((n_samples, width), dtype=np.float64)
                if not n_samples:
                    return f_ch, s_ch, w_ch
                cols_sub = columns[s0:s1]
                local_sel = np.arange(width, dtype=np.int64)
                alt_sub = _frozen(
                    np.vstack((state_alt_probabilities(named_alleles[:, s0:s1]), bg_freq[s0:s1][None, :])),
                    np.float64,
                )
                bg_sub = _frozen(bg_freq[s0:s1], np.float64)
                loc_sb_f = _frozen(loc_sb, np.int64)
                pos_bin = np.searchsorted(edges, positions[s0:s1], side="right") - 1
                valid_loc = loc_sb >= 0
                if len(sel_used) == 0 or not bool(np.any(valid_loc)):
                    return f_ch, s_ch, w_ch
                mapped_sb = np.where(valid_loc, sel_used[np.maximum(loc_sb, 0)], -1)
                same_bins = bool(np.all(valid_loc)) and bool(np.array_equal(pos_bin, mapped_sb))
                inside = np.empty(0, dtype=np.int64)
                pos_used = inside
                pos_loc = inside
                if not same_bins:
                    inside = np.flatnonzero(valid_loc & (pos_bin >= 0) & (pos_bin < n_bins))
                    if not len(inside):
                        return f_ch, s_ch, w_ch
                    pos_used, pos_loc = _compact_sorted_bins(pos_bin[inside])
                for r0 in range(0, n_samples, sample_block):
                    r1 = min(n_samples, r0 + sample_block)
                    r_slice = slice(r0, r1)
                    raw_sel = gather_likelihoods(founder.likelihoods, cols_sub, r_slice)
                    obs_sel = gather_observed(evidence.observed, cols_sub, r_slice)
                    laws = gather_laws(emission_cohort, cols_sub, r_slice)
                    mixed, counts = painting_mixed(raw_sel, local_sel, laws, obs_sel, eps, mis, local_starts)
                    del raw_sel, laws
                    if div_override is None:
                        div = _divisors(counts, corr, win_sub)
                    elif div_override.ndim == 1:
                        div = np.broadcast_to(div_override[r0:r1, None], (r1 - r0, len(sel_used)))
                    else:
                        div = _slice_rows_bins(div_override, r_slice, sel_used)
                    del counts
                    carriers_sub, sel_labels = _slice_carrier_rows(
                        paths, singleton, row_of_state, eligible, r_slice, sel_used,
                    )
                    with bounded_team(r1 - r0):
                        held = _held_out_kernel(
                            _frozen(mixed, np.float64),
                            _frozen(obs_sel, np.bool_),
                            alt_sub,
                            bg_sub,
                            loc_sb_f,
                            _frozen(div, np.float64),
                            _frozen(_slice_rows_bins(pair_states, r_slice, sel_used), np.uint8),
                            _frozen(_slice_rows_bins(pair_masses, r_slice, sel_used), np.float32),
                            _frozen(carriers_sub, np.int64),
                            floor_prob,
                        )
                    del mixed, obs_sel, div, carriers_sub
                    if same_bins:
                        f_in = sel_labels[:, loc_sb, 0]
                        s_in = sel_labels[:, loc_sb, 1]
                        both = (f_in >= 0) & (s_in >= 0)
                        f_ch[r0:r1] = np.where(both, f_in, -1)
                        s_ch[r0:r1] = np.where(both, s_in, -1)
                        w_ch[r0:r1] = np.where(both, held[:, :, 0], 0.0)
                    elif len(inside):
                        _, pos_labels = _slice_carrier_rows(
                            paths, singleton, row_of_state, eligible, r_slice, pos_used,
                        )
                        f_in = pos_labels[:, pos_loc, 0]
                        s_in = pos_labels[:, pos_loc, 1]
                        both = (f_in >= 0) & (s_in >= 0)
                        f_ch[r0:r1, inside] = np.where(both, f_in, -1)
                        s_ch[r0:r1, inside] = np.where(both, s_in, -1)
                        w_ch[r0:r1, inside] = np.where(both, held[:, inside, 0], 0.0)
                        del pos_labels
                    del held, sel_labels
                return f_ch, s_ch, w_ch

            if not contiguous_bins:
                counts_all = np.zeros((n_samples, n_bins), dtype=np.int64)
                for s0 in range(0, n_sel, chunk_sites):
                    s1 = min(n_sel, s0 + chunk_sites)
                    cols_sub = columns[s0:s1]
                    local_sel = np.arange(s1 - s0, dtype=np.int64)
                    lo_b = np.clip(starts, s0, s1) - s0
                    hi_b = np.maximum(np.clip(stops, s0, s1) - s0, lo_b)
                    for r0 in range(0, n_samples, sample_block):
                        r1 = min(n_samples, r0 + sample_block)
                        r_slice = slice(r0, r1)
                        raw_sel = gather_likelihoods(founder.likelihoods, cols_sub, r_slice)
                        obs_sel = gather_observed(evidence.observed, cols_sub, r_slice)
                        laws = gather_laws(emission_cohort, cols_sub, r_slice)
                        mixed, _ = painting_mixed(raw_sel, local_sel, laws, obs_sel, eps, mis, one_bin)
                        spread = mixed.max(axis=2) - mixed.min(axis=2)
                        inf_sub = np.asarray(obs_sel, dtype=bool) & (spread > INFORMATIVE_SPREAD)
                        counts_all[r0:r1] += _bin_informative_counts(inf_sub, lo_b, hi_b)
                        del raw_sel, obs_sel, laws, mixed, spread, inf_sub
                div_all = _divisors(counts_all, corr, w_idx)
                del counts_all
                for s0 in range(0, n_sel, chunk_sites):
                    s1 = min(n_sel, s0 + chunk_sites)
                    sb_sub = sel_bin[s0:s1]
                    valid_sb = sb_sub >= 0
                    if not bool(np.any(valid_sb)):
                        width = s1 - s0
                        yield (
                            s0,
                            s1,
                            np.full((n_samples, width), -1, dtype=np.int64),
                            np.full((n_samples, width), -1, dtype=np.int64),
                            np.zeros((n_samples, width), dtype=np.float64),
                        )
                        continue
                    sel_used, valid_loc = _compact_sorted_bins(sb_sub[valid_sb])
                    loc_sb = np.full(s1 - s0, -1, dtype=np.int64)
                    loc_sb[valid_sb] = valid_loc
                    f_ch, s_ch, w_ch = _emit_slice(s0, s1, sel_used, loc_sb, one_bin, None, div_all)
                    yield s0, s1, f_ch, s_ch, w_ch
                return

            w_starts = np.r_[0, np.flatnonzero(w_idx[1:] != w_idx[:-1]) + 1, n_bins]
            n_win = len(w_starts) - 1
            w = 0
            while w < n_win:
                b0 = int(w_starts[w])
                sel0 = int(starts[b0])
                b1 = int(w_starts[w + 1])
                sel1 = int(stops[b1 - 1])
                w_end = w + 1
                if sel1 <= sel0:
                    w = w_end
                    continue
                if sel1 - sel0 <= chunk_sites and b1 - b0 <= max_bins:
                    while w_end < n_win:
                        cand_b1 = int(w_starts[w_end + 1])
                        cand_sel1 = int(stops[cand_b1 - 1])
                        if cand_sel1 - sel0 > chunk_sites or cand_b1 - b0 > max_bins:
                            break
                        b1, sel1 = cand_b1, cand_sel1
                        w_end += 1
                    sel_used = np.arange(b0, b1, dtype=np.int64)
                    loc_sb = sel_bin[sel0:sel1] - b0
                    local_starts = np.ascontiguousarray(starts[b0:b1] - sel0, dtype=np.int64)
                    f_ch, s_ch, w_ch = _emit_slice(sel0, sel1, sel_used, loc_sb, local_starts, w_idx[b0:b1], None)
                    yield sel0, sel1, f_ch, s_ch, w_ch
                else:
                    # Single reference window exceeds budget: all its bins share one divisor sum.
                    win_total = np.zeros(n_samples, dtype=np.int64)
                    for s0 in range(sel0, sel1, chunk_sites):
                        s1 = min(sel1, s0 + chunk_sites)
                        cols_sub = columns[s0:s1]
                        local_sel = np.arange(s1 - s0, dtype=np.int64)
                        for r0 in range(0, n_samples, sample_block):
                            r1 = min(n_samples, r0 + sample_block)
                            r_slice = slice(r0, r1)
                            raw_sel = gather_likelihoods(founder.likelihoods, cols_sub, r_slice)
                            obs_sel = gather_observed(evidence.observed, cols_sub, r_slice)
                            laws = gather_laws(emission_cohort, cols_sub, r_slice)
                            _, counts = painting_mixed(raw_sel, local_sel, laws, obs_sel, eps, mis, one_bin)
                            win_total[r0:r1] += counts[:, 0]
                            del raw_sel, obs_sel, laws, counts
                    win_div = 1.0 + np.maximum(win_total - 1, 0) * corr
                    del win_total
                    for s0 in range(sel0, sel1, chunk_sites):
                        s1 = min(sel1, s0 + chunk_sites)
                        sel_used, loc_sb = _compact_sorted_bins(sel_bin[s0:s1])
                        f_ch, s_ch, w_ch = _emit_slice(s0, s1, sel_used, loc_sb, one_bin, None, win_div)
                        yield s0, s1, f_ch, s_ch, w_ch
                w = w_end

        streams.append(_ComponentCarrierStream(columns, n_samples, _gl_iter))
    return streams


def posterior_carriers(
    painting, evidence, emission_cohort, *, chunk_bytes: int | None = None
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per component of ``painting`` (the fine painting): (evidence columns int64[S] of its selected sites, first and
    second carrier rows int64[N, S], -1 where none, and each cell's held-out pair mass float64[N, S]), the founder
    refit's posterior carriers at the selected sites (science.refit.weights.carrier_labels and carrier_masses; module
    docstring). ``evidence``: the contig's evidence (its founder view's likelihoods and the observation flags);
    ``emission_cohort``: the redraw law of the painting's emissions (the calibration's reference law).

    Populates the returned ``24 N S`` arrays directly from bounded ``iter_posterior_carriers`` chunks without the
    intermediate ``labels``/``np.where`` copies; streaming callers such as ``site_profiles`` should pass
    ``iter_posterior_carriers`` directly to avoid retaining ``[N, S]`` buffers.
    """
    out = []
    for stream in iter_posterior_carriers(painting, evidence, emission_cohort, chunk_bytes=chunk_bytes):
        n_samples, n_sel = stream.n_samples, len(stream.columns)
        if not n_sel:
            empty = np.empty((n_samples, 0), dtype=np.int64)
            out.append((stream.columns, empty, empty.copy(), np.empty((n_samples, 0), dtype=np.float64)))
            continue
        first = np.empty((n_samples, n_sel), dtype=np.int64)
        second = np.empty((n_samples, n_sel), dtype=np.int64)
        weight = np.empty((n_samples, n_sel), dtype=np.float64)
        for s0, s1, f_ch, s_ch, w_ch in stream.iter_chunks():
            first[:, s0:s1] = f_ch
            second[:, s0:s1] = s_ch
            weight[:, s0:s1] = w_ch
            del f_ch, s_ch, w_ch
        out.append((stream.columns, first, second, weight))
    return out


@kernel(overloads="f64[2], f64, f64[4]", cache=True, parallel=True, nogil=True)
def _het_tables(means, inverse, out):
    """out[t, n, :, j]: the heterozygote beta-binomial prefix sums of science.evidence.read_model.emission.prefix (rows
    log(m + i k), log(1 - m + i k), log1p(i k) summed over i < j) at mean ``means[t, n]``, in its evaluation order."""
    tables, samples = means.shape
    depth = out.shape[3] - 1
    for item in prange(tables * samples):
        t, n = item // samples, item % samples
        mean = means[t, n]
        out[t, n, 0, 0] = 0.0
        out[t, n, 1, 0] = 0.0
        out[t, n, 2, 0] = 0.0
        for j in range(depth):
            shift = j * inverse
            out[t, n, 0, j + 1] = out[t, n, 0, j] + math.log(mean + shift)
            out[t, n, 1, j + 1] = out[t, n, 1, j] + math.log(1.0 - mean + shift)
            out[t, n, 2, j + 1] = out[t, n, 2, j] + math.log1p(shift)


@kernel(overloads="f64[4], i64*4, f64, f64", cache=True, inline="always", nogil=True)
def _prefix_at(tables, t, n, row, count, mean, inverse):
    """Row ``row`` of the prefix table ``tables[t, n]`` at ``count`` (_het_tables), continued past the table's depth
    term by term in the same order."""
    cap = tables.shape[3] - 1
    if count <= cap:
        return tables[t, n, row, count]
    value = tables[t, n, row, cap]
    for i in range(cap, count):
        shift = i * inverse
        if row == 0:
            value += math.log(mean + shift)
        elif row == 1:
            value += math.log(1.0 - mean + shift)
        else:
            value += math.log1p(shift)
    return value


@kernel(overloads="i64, i64, f64", cache=True, inline="always", nogil=True)
def _hom_log(minor, major, p):
    """minor * log(p) + major * log1p(-p), treating 0 * log(0) as 0."""
    if p <= 0.0:
        return -math.inf if minor > 0 else 0.0
    if p >= 1.0:
        return -math.inf if major > 0 else 0.0
    return minor * math.log(p) + major * math.log1p(-p)


@kernel(overloads="f64[4], i64, i64, f64, f64, i64, i64", cache=True, inline="always", nogil=True)
def _het_log(tables, t, n, mean, inverse, alt, ref):
    """The heterozygote's log count likelihood with the binomial coefficient omitted (cell_probabilities' l1)."""
    return (_prefix_at(tables, t, n, 0, alt, mean, inverse) + _prefix_at(tables, t, n, 1, ref, mean, inverse)
            - _prefix_at(tables, t, n, 2, alt + ref, mean, inverse))


@kernel(overloads="i64[1], i64[1], i64, i64", cache=True, inline="always", nogil=True)
def _row_pid_less(adj_pid, row_off, r1, r2):
    """Row-permutation- and allele-swap-invariant tie-break comparing ascending sample-order pair ids."""
    lo1, hi1 = row_off[r1], row_off[r1 + 1]
    lo2, hi2 = row_off[r2], row_off[r2 + 1]
    len1 = hi1 - lo1
    len2 = hi2 - lo2
    shared = len1 if len1 < len2 else len2
    for k in range(shared):
        p1 = adj_pid[lo1 + k]
        p2 = adj_pid[lo2 + k]
        if p1 != p2:
            return p1 < p2
    return len1 < len2


@kernel(
    overloads=(
        "i64, i32[3]:ro, f64[3], b[2], f64[2], i64[2], i64[2], i8[2], i8[2], b[1], f64[1], f64[1], f64[4], f64*4, "
        "f64[1]*4, i64, f64[1], f64[2]*7"
    ),
    cache=True, nogil=True,
)
def _count_profiles_tile(
    tile, counts, laws, scored, weight, first, second, start, alternate, balanced, error, het, tables,
    inverse, epsilon, misread, homozygote_factor, loss_grid, conversion_grid, misfit_grid, balance_grid,
    sweeps, ordinary, alt_loss, ref_loss, ref_to_alt, alt_to_ref, misfit, alt_deficit, ref_deficit,
):
    n_samples, n_sites, _ = counts.shape
    n_rows = start.shape[0]
    g_loss, g_conv, g_mis, g_bal = len(loss_grid), len(conversion_grid), len(misfit_grid), len(balance_grid)
    models = 1 + 2 * g_loss + 2 * g_conv + g_mis + 2 * g_bal
    keep = 1.0 - epsilon
    is_binom = inverse == 0.0
    tile_sz = 64
    max_pairs = min(n_samples, n_rows * (n_rows + 1) // 2)
    index = np.empty(n_samples, dtype=np.int64)
    base = np.empty((n_samples, 3), dtype=np.float64)
    base_y = np.empty((n_samples, 3), dtype=np.float64)
    base_drawn = np.empty(n_samples, dtype=np.float64)
    q0_c = np.empty(n_samples, dtype=np.float64)
    q1_c = np.empty(n_samples, dtype=np.float64)
    q2_c = np.empty(n_samples, dtype=np.float64)
    w_c = np.empty(n_samples, dtype=np.float64)
    converted = np.empty((n_samples, 2 * g_conv, 3), dtype=np.float64)
    shifted = np.empty((n_samples, 2 * g_bal), dtype=np.float64)
    scale = np.empty(n_samples, dtype=np.float64)
    lc = np.empty((2 * g_conv, 3), dtype=np.float64)
    lb = np.empty(2 * g_bal, dtype=np.float64)
    pair_map = np.full(n_rows * n_rows, -1, dtype=np.int64)
    cell_pid = np.empty(n_samples, dtype=np.int64)
    pair_a = np.empty(max_pairs, dtype=np.int64)
    pair_b = np.empty(max_pairs, dtype=np.int64)
    row_deg = np.empty(n_rows, dtype=np.int64)
    row_off = np.empty(n_rows + 1, dtype=np.int64)
    cursor = np.empty(n_rows, dtype=np.int64)
    adj_pid = np.empty(2 * max_pairs, dtype=np.int64)
    adj_other = np.empty(2 * max_pairs, dtype=np.int64)
    pair_ll = np.empty((max_pairs, 3), dtype=np.float64)
    alleles = np.empty(n_rows, dtype=np.int64)
    row_delta = np.empty(n_rows, dtype=np.float64)
    row_touched = np.empty(n_rows, dtype=np.bool_)
    pos_rows = np.empty(n_rows, dtype=np.int64)

    s_end = min(n_sites, (tile + 1) * tile_sz)
    for s in range(tile * tile_sz, s_end):
        cells = 0
        for n in range(n_samples):
            if scored[n, s]:
                index[cells] = n
                cells += 1
        if cells == 0:
            ordinary[s] = 0.0
            for i in range(g_loss):
                alt_loss[s, i] = 0.0
                ref_loss[s, i] = 0.0
            for i in range(g_conv):
                ref_to_alt[s, i] = 0.0
                alt_to_ref[s, i] = 0.0
            for i in range(g_mis):
                misfit[s, i] = 0.0
            for i in range(g_bal):
                alt_deficit[s, i] = 0.0
                ref_deficit[s, i] = 0.0
            continue
        # every cell's unnormalised count likelihoods, on one per-cell scale shared by every class
        for c in range(cells):
            n = index[c]
            ref = np.int64(counts[n, s, 0])
            alt = np.int64(counts[n, s, 1])
            q0 = laws[n, s, 0]
            q2 = laws[n, s, 1]
            q1 = max(0.0, (1.0 - q0) - q2)
            q0_c[c] = q0
            q1_c[c] = q1
            q2_c[c] = q2
            w_c[c] = weight[n, s]
            e = error[n]
            h = het[n]
            l0 = _hom_log(alt, ref, e)
            l1 = _hom_log(alt, ref, h) if is_binom else _het_log(tables, 0, n, h, inverse, alt, ref)
            l2 = _hom_log(ref, alt, e)
            top = max(l0, max(l1, l2))
            for i in range(g_conv):
                rate = conversion_grid[i]
                up = e + (1.0 - e) * rate
                down = e * (1.0 - rate)
                h_up = h + (1.0 - h) * rate
                h_dn = h * (1.0 - rate)
                # REF -> ALT: ALT means rise at hom-REF and het cells, a hom-ALT cell's REF mean falls
                lc[i, 0] = _hom_log(alt, ref, up)
                lc[i, 1] = (
                    _hom_log(alt, ref, h_up) if is_binom else _het_log(tables, 1 + i, n, h_up, inverse, alt, ref)
                )
                lc[i, 2] = _hom_log(ref, alt, down)
                # ALT -> REF: the mirror image
                lc[g_conv + i, 0] = _hom_log(alt, ref, down)
                lc[g_conv + i, 1] = (
                    _hom_log(alt, ref, h_dn)
                    if is_binom
                    else _het_log(tables, 1 + g_conv + i, n, h_dn, inverse, alt, ref)
                )
                lc[g_conv + i, 2] = _hom_log(ref, alt, up)
                top = max(top, max(lc[i, 0], max(lc[i, 1], lc[i, 2])))
                top = max(top, max(lc[g_conv + i, 0], max(lc[g_conv + i, 1], lc[g_conv + i, 2])))
            for i in range(g_bal):
                b_val = balance_grid[i]
                if is_binom:
                    lb[i] = _hom_log(alt, ref, b_val)
                    lb[g_bal + i] = _hom_log(alt, ref, 1.0 - b_val)
                else:
                    lb[i] = _het_log(tables, 1 + 2 * g_conv + i, n, b_val, inverse, alt, ref)
                    lb[g_bal + i] = _het_log(tables, 1 + 2 * g_conv + g_bal + i, n, 1.0 - b_val, inverse, alt, ref)
                top = max(top, max(lb[i], lb[g_bal + i]))
            scale[c] = top
            b0 = math.exp(l0 - top)
            b1 = math.exp(l1 - top)
            b2 = math.exp(l2 - top)
            base[c, 0] = b0
            base[c, 1] = b1
            base[c, 2] = b2
            base_drawn[c] = q0 * b0 + q1 * b1 + q2 * b2
            by0, by1, by2 = misread_unordered(b0, b1, b2, misread)
            base_y[c, 0] = by0
            base_y[c, 1] = by1
            base_y[c, 2] = by2
            for i in range(2 * g_conv):
                for g in range(3):
                    converted[c, i, g] = math.exp(lc[i, g] - top)
            for i in range(2 * g_bal):
                shifted[c, i] = math.exp(lb[i] - top)

        # Build the site's compact active unordered carrier-pair table and per-row CSR adjacency ONCE
        # across all models: pid order follows sample scan order (invariant under founder-row permutation).
        for r in range(n_rows):
            row_deg[r] = 0
        n_act = np.int64(0)
        for c in range(cells):
            n = index[c]
            a = first[n, s]
            b = second[n, s]
            lo_r = a if a <= b else b
            hi_r = b if a <= b else a
            key = lo_r * n_rows + hi_r
            pid = pair_map[key]
            if pid < 0:
                pid = n_act
                pair_map[key] = pid
                pair_a[pid] = lo_r
                pair_b[pid] = hi_r
                row_deg[lo_r] += 1
                if hi_r != lo_r:
                    row_deg[hi_r] += 1
                n_act += 1
            cell_pid[c] = pid
        row_off[0] = 0
        for r in range(n_rows):
            row_off[r + 1] = row_off[r] + row_deg[r]
            cursor[r] = row_off[r]
        for pid in range(n_act):
            a = pair_a[pid]
            b = pair_b[pid]
            pair_map[a * n_rows + b] = -1
            pos = cursor[a]
            adj_pid[pos] = pid
            adj_other[pos] = b
            cursor[a] = pos + 1
            if b != a:
                pos = cursor[b]
                adj_pid[pos] = pid
                adj_other[pos] = a
                cursor[b] = pos + 1

        for t in range(models):
            for pid in range(n_act):
                pair_ll[pid, 0] = 0.0
                pair_ll[pid, 1] = 0.0
                pair_ll[pid, 2] = 0.0
            for c in range(cells):
                w = w_c[c]
                sc = scale[c]
                if t == 0:
                    drawn = base_drawn[c]
                    y0, y1, y2 = base_y[c, 0], base_y[c, 1], base_y[c, 2]
                elif t <= 2 * g_loss:
                    # the observation law's channel at the signed rate: ALT loss, then REF loss
                    signed = loss_grid[t - 1] if t <= g_loss else -loss_grid[t - 1 - g_loss]
                    x0, x1, x2 = miss_unordered(base[c, 0], base[c, 1], base[c, 2], signed, homozygote_factor)
                    drawn = q0_c[c] * x0 + q1_c[c] * x1 + q2_c[c] * x2
                    y0, y1, y2 = misread_unordered(x0, x1, x2, misread)
                elif t <= 2 * g_loss + 2 * g_conv:
                    i = t - 1 - 2 * g_loss
                    x0, x1, x2 = converted[c, i, 0], converted[c, i, 1], converted[c, i, 2]
                    drawn = q0_c[c] * x0 + q1_c[c] * x1 + q2_c[c] * x2
                    y0, y1, y2 = misread_unordered(x0, x1, x2, misread)
                elif t <= 2 * g_loss + 2 * g_conv + g_mis:
                    rate = misfit_grid[t - 1 - 2 * g_loss - 2 * g_conv]
                    drawn = base_drawn[c]
                    dr = rate * drawn
                    mr = 1.0 - rate
                    y0 = mr * base_y[c, 0] + dr
                    y1 = mr * base_y[c, 1] + dr
                    y2 = mr * base_y[c, 2] + dr
                else:
                    x0, x1, x2 = base[c, 0], shifted[c, t - 1 - 2 * g_loss - 2 * g_conv - g_mis], base[c, 2]
                    drawn = q0_c[c] * x0 + q1_c[c] * x1 + q2_c[c] * x2
                    y0, y1, y2 = misread_unordered(x0, x1, x2, misread)
                # a carrier of mass w: its law with w, a cohort draw of the same class law with 1 - w (w = 1: the law)
                wk = w * keep
                rem = (w * epsilon + (1.0 - w)) * drawn
                pid = cell_pid[c]
                pair_ll[pid, 0] += sc + math.log(max(wk * y0 + rem, MISS_LOG_FLOOR))
                pair_ll[pid, 1] += sc + math.log(max(wk * y1 + rem, MISS_LOG_FLOOR))
                pair_ll[pid, 2] += sc + math.log(max(wk * y2 + rem, MISS_LOG_FLOOR))
            best_total = -np.inf
            for attempt in range(2 if balanced[s] else 1):
                for r in range(n_rows):
                    alleles[r] = start[r, s] if attempt == 0 else alternate[r, s]
                for _ in range(sweeps):
                    # Score every active row against the sweep's start state, then flip a non-interacting
                    # steepest-ascent independent set (founder-row permutation and 0/1 swap invariant).
                    n_pos = 0
                    for row in range(n_rows):
                        lo = row_off[row]
                        hi = row_off[row + 1]
                        if lo == hi:
                            continue
                        ar = alleles[row]
                        flip = 1 - 2 * ar                    # +1 REF -> ALT, -1 ALT -> REF
                        delta = 0.0
                        for idx in range(lo, hi):
                            pid = adj_pid[idx]
                            other_r = adj_other[idx]
                            if other_r == row:
                                old = 2 * ar
                                new = 2 - old
                            else:
                                old = ar + alleles[other_r]
                                new = old + flip
                            delta += pair_ll[pid, new] - pair_ll[pid, old]
                        if delta > 1e-12:                    # strictly better (above ULP drift): cannot cycle
                            row_delta[row] = delta
                            row_touched[row] = False
                            pos_rows[n_pos] = row
                            n_pos += 1
                    if n_pos == 0:
                        break
                    while True:
                        max_d = -1.0
                        for i in range(n_pos):
                            r = pos_rows[i]
                            if not row_touched[r] and row_delta[r] > max_d:
                                max_d = row_delta[r]
                        if max_d <= 0.0:
                            break
                        best_r = -1
                        tie_cut = max_d - 1e-12
                        for i in range(n_pos):
                            r = pos_rows[i]
                            if not row_touched[r] and row_delta[r] >= tie_cut:
                                if best_r < 0 or _row_pid_less(adj_pid, row_off, r, best_r):
                                    best_r = r
                        alleles[best_r] = 1 - alleles[best_r]
                        row_touched[best_r] = True
                        for idx in range(row_off[best_r], row_off[best_r + 1]):
                            row_touched[adj_other[idx]] = True
                total = 0.0
                for pid in range(n_act):
                    total += pair_ll[pid, alleles[pair_a[pid]] + alleles[pair_b[pid]]]
                best_total = max(best_total, total)
            total = best_total
            if t == 0:
                ordinary[s] = total
            elif t <= g_loss:
                alt_loss[s, t - 1] = total
            elif t <= 2 * g_loss:
                ref_loss[s, t - 1 - g_loss] = total
            elif t <= 2 * g_loss + g_conv:
                ref_to_alt[s, t - 1 - 2 * g_loss] = total
            elif t <= 2 * g_loss + 2 * g_conv:
                alt_to_ref[s, t - 1 - 2 * g_loss - g_conv] = total
            elif t <= 2 * g_loss + 2 * g_conv + g_mis:
                misfit[s, t - 1 - 2 * g_loss - 2 * g_conv] = total
            elif t <= 2 * g_loss + 2 * g_conv + g_mis + g_bal:
                alt_deficit[s, t - 1 - 2 * g_loss - 2 * g_conv - g_mis] = total
            else:
                ref_deficit[s, t - 1 - 2 * g_loss - 2 * g_conv - g_mis - g_bal] = total

@kernel(
    overloads=(
        "i32[3]:ro, f64[3], b[2], f64[2], i64[2], i64[2], i8[2], i8[2], b[1], f64[1], f64[1], f64[4], f64*4, "
        "f64[1]*4, i64, f64[1], f64[2]*7"
    ),
    cache=True, parallel=True, nogil=True,
)
def _count_profiles_kernel(
    counts, laws, scored, weight, first, second, start, alternate, balanced, error, het, tables,
    inverse, epsilon, misread, homozygote_factor, loss_grid, conversion_grid, misfit_grid, balance_grid,
    sweeps, ordinary, alt_loss, ref_loss, ref_to_alt, alt_to_ref, misfit, alt_deficit, ref_deficit,
):
    n_sites = counts.shape[1]
    tile_sz = 64
    n_tiles = (n_sites + tile_sz - 1) // tile_sz
    for tile in prange(n_tiles):
        _count_profiles_tile(
            np.int64(tile), counts, laws, scored, weight, first, second, start, alternate, balanced, error, het,
            tables, inverse, epsilon, misread, homozygote_factor, loss_grid, conversion_grid, misfit_grid,
            balance_grid, sweeps, ordinary, alt_loss, ref_loss, ref_to_alt, alt_to_ref, misfit, alt_deficit,
            ref_deficit,
        )


def _count_profiles(counts, laws, scored, weight, first, second, start, alternate, balanced, error, het, tables,
                    inverse, epsilon, misread, homozygote_factor, loss_grid, conversion_grid, misfit_grid, balance_grid,
                    sweeps, ordinary, alt_loss, ref_loss, ref_to_alt, alt_to_ref, misfit, alt_deficit, ref_deficit):
    """The profile log likelihoods of every class, direction and rate at every site of a tile (module docstring), in
    parallel over sites. ``counts`` int32[N, T, 2] REF/ALT; ``weight`` float64[N, T] each scored cell's carrier mass w
    (its law w lambda + (1 - w) B, B the class law's cohort draw); ``tables`` the heterozygote prefix tables: [0] the
    library means, [1 + i] REF -> ALT conversion rate i's, [1 + Gc + i] ALT -> REF rate i's, [1 + 2 Gc + i] balance
    value b_i, [1 + 2 Gc + Gb + i] 1 - b_i. Model order: ordinary, ALT loss, REF loss, REF -> ALT, ALT -> REF, misfit,
    ALT deficit, REF deficit. ``start`` int8[K, T] the search's start alleles; at a ``balanced`` site (bool[T]) the
    search also starts from ``alternate`` (the uncalled alleles at the other allele) and the larger of the two profiles
    is kept (_start_alleles: the two starts exchange under swapping REF and ALT)."""
    _count_profiles_kernel(
        ro_view(counts), laws, scored, weight, first, second, start, alternate, balanced, error, het, tables,
        inverse, epsilon, misread, homozygote_factor, loss_grid, conversion_grid, misfit_grid, balance_grid,
        sweeps, ordinary, alt_loss, ref_loss, ref_to_alt, alt_to_ref, misfit, alt_deficit, ref_deficit,
    )


def _max_count_depth(counts, cap: int) -> int:
    """Upper bound on per-cell read depth capped at ``cap``, without materialising a full [N, L, 2] or [N, L] array."""
    from ...contracts.observations import PairArray

    if isinstance(counts, PairArray):
        max_d = 0
        pairs = counts.source.pairs
        if isinstance(pairs, np.ndarray) and pairs.size:
            max_d = int((pairs[:, 0].astype(np.int64) + pairs[:, 1].astype(np.int64)).max(initial=0))
            if max_d >= cap:
                return cap
            dense = counts.dense
            if isinstance(dense, np.ndarray) and dense.size:
                n_sites = dense.shape[1]
                for left in range(0, n_sites, 65536):
                    block = dense[:, left : min(n_sites, left + 65536)]
                    val = int((block[..., 0].astype(np.int64) + block[..., 1].astype(np.int64)).max(initial=0))
                    if val > max_d:
                        max_d = val
                        if max_d >= cap:
                            return cap
            return min(cap, max_d)
        n_sites = counts.shape[1]
        step = max(1, min(65536, (1 << 22) // max(1, counts.shape[0])))
        for left in range(0, n_sites, step):
            block = counts.gather(slice(None), np.arange(left, min(n_sites, left + step), dtype=np.int64))
            val = int((block[..., 0].astype(np.int64) + block[..., 1].astype(np.int64)).max(initial=0))
            if val > max_d:
                max_d = val
                if max_d >= cap:
                    return cap
        return min(cap, max_d)
    arr = np.asarray(counts)
    n_sites = arr.shape[1]
    max_d = 0
    step = max(1, min(65536, (1 << 22) // max(1, arr.shape[0])))
    for left in range(0, n_sites, step):
        block = arr[:, left : min(n_sites, left + step)]
        val = int((block[..., 0].astype(np.int64) + block[..., 1].astype(np.int64)).max(initial=0))
        if val > max_d:
            max_d = val
            if max_d >= cap:
                return cap
    return min(cap, max_d)


class CountLaw:
    """A contig's counts, observation flags, latent cohort law and deployed read law (the heterozygote prefix tables)
    for site_profiles."""

    def __init__(self, painting, evidence, error, heterozygote, inverse, epsilon, misread):
        if evidence.counts is None:
            raise ValueError("the site allele-loss profile requires the evidence's read counts")
        self.counts = evidence.counts
        self.observed = evidence.founder_view().observed
        self.cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
        self.grids = [np.ascontiguousarray(g, dtype=np.float64)
                      for g in (MISS_RATE_GRID, MISS_CONVERSION_GRID, MISS_MISFIT_GRID, MISS_BALANCE_GRID)]
        _, conversion_grid, _, balance_grid = self.grids
        self.epsilon = float(painting.robustness_epsilon if epsilon is None else epsilon)
        self.misread = float(painting.allele_misread if misread is None else misread)
        self.error = np.ascontiguousarray(error, dtype=np.float64)
        self.heterozygote = np.ascontiguousarray(heterozygote, dtype=np.float64)
        self.inverse = float(inverse)
        if self.inverse == 0.0:
            # Binomial heterozygote uses closed-form _hom_log without prefix tables (saves 45 MB - 1.1 GB RAM).
            self.tables = np.zeros((1, 1, 3, 1), dtype=np.float64)
        else:
            h = self.heterozygote
            # heterozygote prefix tables: the library means, each conversion rate's in both directions, each balance
            # value's and its mirror's (_count_profiles)
            means = np.vstack([h[None, :]] + [(h + (1.0 - h) * c)[None, :] for c in conversion_grid]
                              + [(h * (1.0 - c))[None, :] for c in conversion_grid]
                              + [np.full((1, len(h)), b) for b in balance_grid]
                              + [np.full((1, len(h)), 1.0 - b) for b in balance_grid])
            depth = _max_count_depth(self.counts, MISS_COUNT_TABLE_DEPTH)
            self.tables = np.empty((means.shape[0], means.shape[1], 3, depth + 1))
            _het_tables(np.ascontiguousarray(means), self.inverse, self.tables)

    def readable(self, tile):
        """(bool[N, T] the tile's observed cells with reads, int32[N, T, 2] its counts, float64[N, T, 2] its latent
        cohort laws) at the evidence columns ``tile``."""
        from ...contracts.observations import gather_observed

        if isinstance(self.counts, np.ndarray):
            tile_counts = np.ascontiguousarray(self.counts[:, tile], dtype=np.int32)
        else:
            tile_counts = np.ascontiguousarray(self.counts.gather(slice(None), tile), dtype=np.int32)
        obs = gather_observed(self.observed, tile)
        laws = np.ascontiguousarray(gather_laws(self.cohort, tile), dtype=np.float64)
        return obs & ((tile_counts[..., 0] + tile_counts[..., 1]) > 0), tile_counts, laws


def _smoothstep(u: np.ndarray) -> np.ndarray:
    """C^1 cubic Hermite step: 0 for u <= 0, 3u^2 - 2u^3 on (0, 1), 1 for u >= 1."""
    t = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _start_alleles(released: np.ndarray, laws: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(start int8[K, T], alternate int8[K, T], balanced bool[T]): the founder search's dual complementary starts
    whenever any founder is uncalled (-1) at a site (D08-30). Released alleles start as released; uncalled alleles
    start at 0 in ``start`` and at 1 in ``alternate``, and ``balanced`` is True at every site with at least one
    uncalled founder so ``_count_profiles`` always evaluates both complementary starts and keeps the better profile
    (eliminating the ``sum(q2 - q0) == 0`` regime switch while preserving exact REF <-> ALT swap equivariance)."""
    del laws
    uncalled = released < 0
    balanced = np.ascontiguousarray(uncalled.any(axis=0), dtype=np.bool_)
    start = np.ascontiguousarray(np.where(uncalled, 0, released), dtype=np.int8)
    alternate = np.ascontiguousarray(np.where(uncalled, 1, released), dtype=np.int8)
    return start, alternate, balanced


def site_profiles(painting, carriers, evidence, error, heterozygote, inverse, *, epsilon=None, misread=None,
                  sweeps: int = MISS_ALLELE_SWEEPS, homozygote_factor: float = HOMOZYGOTE_MISS_FACTOR,
                  law: CountLaw | None = None) -> SiteProfiles:
    """One contig's profile tables over the sites of ``carriers`` (module docstring): per component of ``painting``
    (evidence columns int64[S] among its selected sites, first and second carrier rows int64[N, S], -1 where none, and
    the cells' carrier masses float64[N, S]; posterior_carriers). ``evidence``: the contig's evidence with its read
    counts (its founder view's observations are read); ``error``, ``heterozygote`` float64[N] and ``inverse``: the
    deployed library read model (ReadModelFit.error_and_heterozygote, heterozygote_inverse_concentration); ``epsilon``
    and ``misread``: the painting's (default)."""
    law = law or CountLaw(painting, evidence, error, heterozygote, inverse, epsilon, misread)
    loss_grid, conversion_grid, misfit_grid, balance_grid = law.grids
    widths = (1, len(loss_grid), len(loss_grid), len(conversion_grid), len(conversion_grid), len(misfit_grid),
              len(balance_grid), len(balance_grid))
    parts = []
    budget = max(1, int(_MISS_CARRIER_CHUNK_BYTES))
    for component, entry in zip(painting.components, carriers, strict=True):
        if isinstance(entry, _ComponentCarrierStream):
            columns = entry.columns
            n_samples = entry.n_samples
        else:
            columns, first, second, weight = entry
            n_samples = int(first.shape[0])
        if not len(columns):
            continue
        selected = np.asarray(component.states.site_indices, dtype=np.int64)
        own = np.asarray(component.panel.site_indices(), dtype=np.int64)[selected]
        rel_cols = selected[np.searchsorted(own, columns)]
        panel_released = np.asarray(component.panel.released)
        out = [np.empty(len(columns)) if w == 1 and i == 0 else np.empty((len(columns), w))
               for i, w in enumerate(widths)]
        cells = np.empty(len(columns), dtype=np.int64)
        # site tiles bound the gathered counts and laws (dimension-only: no value depends on the tile)
        tile_width = max(1, min(MISS_SITE_TILE, budget // max(1, n_samples * 56)))
        chunk_iter = entry.iter_chunks() if isinstance(entry, _ComponentCarrierStream) else (
            (0, len(columns), first, second, weight),
        )
        for s0, s1, ch_first, ch_second, ch_weight in chunk_iter:
            for left in range(s0, s1, tile_width):
                right = min(s1, left + tile_width)
                loc_l, loc_r = left - s0, right - s0
                readable, tile_counts, laws = law.readable(columns[left:right])
                tile_first = np.ascontiguousarray(ch_first[:, loc_l:loc_r], dtype=np.int64)
                tile_second = np.ascontiguousarray(ch_second[:, loc_l:loc_r], dtype=np.int64)
                tile_weight = np.ascontiguousarray(ch_weight[:, loc_l:loc_r], dtype=np.float64)
                scored = np.ascontiguousarray(readable & (tile_first >= 0) & (tile_second >= 0) & (tile_weight > 0.0))
                start, alternate, balanced = _start_alleles(panel_released[:, rel_cols[left:right]], laws)
                _count_profiles(tile_counts, laws, scored, tile_weight, tile_first, tile_second,
                                start, alternate, balanced, law.error, law.heterozygote, law.tables, law.inverse,
                                law.epsilon, law.misread, float(homozygote_factor), *law.grids, int(sweeps),
                                *(array[left:right] for array in out))
                cells[left:right] = scored.sum(axis=0)
            del ch_first, ch_second, ch_weight
        parts.append((columns, cells, *out))
    if not parts:
        empty = [np.zeros(0) if i == 0 else np.zeros((0, w)) for i, w in enumerate(widths)]
        return SiteProfiles(np.zeros(0, np.int64), np.zeros(0, np.int64), *empty, *law.grids)
    sites = np.concatenate([p[0] for p in parts])
    order = np.argsort(sites, kind="stable")
    tables_out = [np.concatenate([p[i] for p in parts])[order] for i in range(1, 2 + len(PROFILE_TABLES))]
    return SiteProfiles(sites[order], *tables_out, *law.grids)


def _component_table(profile: SiteProfiles, eligible: np.ndarray, column: int) -> np.ndarray:
    """float64[S_eligible, C]: legacy single-rate-loss mixture table (kept for compatibility with single-column
    component_shares payloads)."""
    return np.concatenate((profile.ordinary[eligible, None], profile.alt_loss[eligible, column:column + 1],
                           profile.ref_loss[eligible, column:column + 1], profile.ref_to_alt[eligible],
                           profile.alt_to_ref[eligible], profile.misfit[eligible], profile.alt_deficit[eligible],
                           profile.ref_deficit[eligible]), axis=1)


def _component_table_joint(profile: SiteProfiles, eligible: np.ndarray) -> np.ndarray:
    """float64[S_eligible, C_joint]: joint multi-rate site-class table in CLASSES order (D08-08): ordinary;
    every ALT-loss and REF-loss rate on ``loss_grid``; every conversion rate REF -> ALT then ALT -> REF; every
    misfit rate; every balance value as an ALT deficit then as a REF deficit."""
    return np.concatenate((profile.ordinary[eligible, None], profile.alt_loss[eligible], profile.ref_loss[eligible],
                           profile.ref_to_alt[eligible], profile.alt_to_ref[eligible], profile.misfit[eligible],
                           profile.alt_deficit[eligible], profile.ref_deficit[eligible]), axis=1)


def _component_groups(profile: SiteProfiles) -> tuple[np.ndarray, np.ndarray]:
    """(int64[C] each component's class (CLASSES index), int64[C] its share group): legacy single-rate-loss groups."""
    g_conv, g_mis, g_bal = len(profile.conversion_grid), len(profile.misfit_grid), len(profile.balance_grid)
    classes = np.repeat(np.arange(len(CLASSES), dtype=np.int64), [1, 2, 2 * g_conv, g_mis, 2 * g_bal])
    conversion = np.tile(np.arange(g_conv), 2)
    balance = np.tile(np.arange(g_bal), 2)
    groups = np.concatenate(([0, 1, 1], 2 + conversion, 2 + g_conv + np.arange(g_mis),
                             2 + g_conv + g_mis + balance)).astype(np.int64)
    return classes, groups


def _component_groups_joint(profile: SiteProfiles) -> tuple[np.ndarray, np.ndarray]:
    """(int64[C_joint] each component's class, int64[C_joint] its share group): mirror-symmetric share groups across
    all loss, conversion, misfit and balance grid rates simultaneously (D08-08)."""
    g_loss = len(profile.loss_grid)
    g_conv = len(profile.conversion_grid)
    g_mis = len(profile.misfit_grid)
    g_bal = len(profile.balance_grid)
    classes = np.repeat(np.arange(len(CLASSES), dtype=np.int64), [1, 2 * g_loss, 2 * g_conv, g_mis, 2 * g_bal])
    loss = np.tile(np.arange(g_loss), 2)
    conversion = np.tile(np.arange(g_conv), 2)
    balance = np.tile(np.arange(g_bal), 2)
    groups = np.concatenate((
        [0],
        1 + loss,
        1 + g_loss + conversion,
        1 + g_loss + g_conv + np.arange(g_mis),
        1 + g_loss + g_conv + g_mis + balance,
    )).astype(np.int64)
    return classes, groups


@kernel(overloads="f64[2], f64[1], i64, f64[2], f64[1], f64[2]", cache=True, parallel=True, nogil=True)
def _share_block(weights, share, chunk, ratio_out, log_partial, grad_partial):
    """Fill ratio_out[s, g] = W_sg / D_s, Neumaier-compensated chunk log sums and chunk gradients (A24-13).

    Fixed chunks preserve thread-count-invariant Neumaier log summation (A24-04) while letting the caller
    accumulate minus the Hessian via BLAS ``ratio_out.T @ ratio_out`` instead of a scalar O(S * G^2) triple loop.
    """
    n_sites, n = weights.shape
    for b in prange(log_partial.shape[0]):
        for g in range(n):
            grad_partial[b, g] = 0.0
        log_sum = 0.0
        log_comp = 0.0
        s0 = b * chunk
        s1 = min(n_sites, s0 + chunk)
        for s in range(s0, s1):
            mixed = 0.0
            for g in range(n):
                mixed += weights[s, g] * share[g]
            if mixed > 0.0:
                term = math.log(mixed)
                if math.isfinite(log_sum):
                    t = log_sum + term
                    if abs(log_sum) >= abs(term):
                        log_comp += (log_sum - t) + term
                    else:
                        log_comp += (term - t) + log_sum
                    log_sum = t
            else:
                log_sum = -math.inf
                log_comp = 0.0
            inv_m = 1.0 / mixed if mixed != 0.0 else math.inf
            for g in range(n):
                r = weights[s, g] * inv_m if mixed != 0.0 else (weights[s, g] / mixed)
                ratio_out[s, g] = r
                grad_partial[b, g] += r
        log_partial[b] = log_sum + log_comp


@kernel(overloads="f64[2], f64[1], i64, f64[1]", cache=True, parallel=True, nogil=True)
def _share_log_sums(weights, share, chunk, partial):
    """partial[b]: chunk b's Neumaier-compensated sum (in site order) of log D_s, -inf where any D_s <= 0."""
    n_sites, n = weights.shape
    for b in prange(partial.shape[0]):
        total = 0.0
        comp = 0.0
        for s in range(b * chunk, min(n_sites, (b + 1) * chunk)):
            mixed = 0.0
            for g in range(n):
                mixed += weights[s, g] * share[g]
            if mixed > 0.0:
                term = math.log(mixed)
                t = total + term
                if abs(total) >= abs(term):
                    comp += (total - t) + term
                else:
                    comp += (term - t) + total
                total = t
            else:
                total = -math.inf
                comp = 0.0
                break
        partial[b] = total + comp


def _group_weights(table: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(float64[S, G] each site's mean component likelihood per share group, relative to the site's best component;
    the sites' best log likelihoods [S]; the groups' sizes [G]). With x the group shares, a component's share is
    x_g / size_g, so the mixture's site likelihood is exp(top_s) sum_g W_sg x_g: the group form is the same mixture."""
    top = table.max(axis=1)
    finite = np.isfinite(top)
    safe_top = np.where(finite, top, 0.0)
    n_groups = int(groups.max()) + 1
    size = np.bincount(groups, minlength=n_groups).astype(np.float64)
    weights = np.zeros((len(table), n_groups))
    for k in range(table.shape[1]):                     # fixed order: the same sums on every run
        weights[:, groups[k]] += np.where(finite, np.exp(table[:, k] - safe_top), 1.0) / size[groups[k]]
    return weights, top, size


def _shares(table: np.ndarray, groups: np.ndarray | None = None) -> tuple[np.ndarray, float, int, float, bool]:
    """(the component shares float64[K], the total log likelihood, Newton steps, KKT gap, guard reached) of a mixture whose components have the
    per-site log likelihoods ``table`` [S, K] and share groups ``groups`` int64[K] (default: each its own; a group's
    members carry equal shares), at the maximum of the share log likelihood l(x) = sum_s log(sum_g W_sg x_g) over the
    simplex of the group shares x (_group_weights).

    l is concave, so its maximum is a convex problem (the mixture-weight maximum likelihood; Koenker & Mizera 2014);
    a simplex EM crawls where shares are small (on b_bc8 it reached its update guard at 20,000 updates per m1 with
    shares still moving). Solved by a primal log-barrier path: max l(x) + mu sum_g log x_g on the simplex, strictly
    concave, so each barrier maximiser is unique and does not depend on the start; Newton steps on the G group shares
    under sum x = 1 (one pass over the sites per step: D, the gradient and the Hessian, _share_sums), each step's
    length chosen by backtracking on the barrier objective inside the simplex (a step whose increase is below the
    objective's floating-point resolution taken in full), each centre exact (the Newton step moves no share in
    floating point), then mu / 10, from mu = S / G and MISS_SHARE_START (each minority group; the first component's group
    holds the rest). As mu -> 0 the maximisers tend to the maximum of l; where groups cannot be told apart (collinear
    columns, a flat optimal face) to the face's analytic centre (the tie rule: identical groups end with equal
    shares). The barrier is taken down until its duality gap G mu is at the objective's floating-point resolution
    (eps max(1, |l|)), so the result is the maximiser to that resolution with no tolerance of its own. Then the EM's own
    rule is asserted (a plain EM update from the shares moves no component share by more than MISS_SHARE_TOLERANCE),
    and the simplex KKT gap (max_g dl/dx_g - x . grad l, per site) and whether the MISS_SHARE_ITERATIONS Newton-step
    guard was reached are returned with (shares, log likelihood, steps). The line-search constants (sufficient increase 1e-4 of the
    decrement, halving, 0.99 of the step to the simplex's boundary) and the factor 10 shape the path only: the result
    is fixed by the stopping rule."""
    components = table.shape[1]
    groups = np.arange(components, dtype=np.int64) if groups is None else np.asarray(groups, dtype=np.int64)
    weights, top, size = _group_weights(table, groups)
    n_sites, n = weights.shape
    chunks = max(1, -(-n_sites // MISS_SHARE_CHUNK))
    # Bounded 8 MiB ratio scratch (16 chunks = 65,536 sites at G=16) for chunked BLAS ratio.T @ ratio (A24-13).
    block_chunks = min(chunks, 16)
    ratio_buf = np.empty((min(n_sites, block_chunks * MISS_SHARE_CHUNK), n), dtype=np.float64)
    log_partial = np.empty(chunks, dtype=np.float64)
    grad_partial = np.empty((chunks, n), dtype=np.float64)
    logs = np.empty(chunks)

    def sums(x):
        curvature = np.zeros((n, n), dtype=np.float64)
        for b0 in range(0, chunks, block_chunks):
            b1 = min(chunks, b0 + block_chunks)
            s0 = b0 * MISS_SHARE_CHUNK
            s1 = min(n_sites, b1 * MISS_SHARE_CHUNK)
            m = s1 - s0
            ratio_slice = ratio_buf[:m]
            _share_block(
                weights[s0:s1], x, MISS_SHARE_CHUNK, ratio_slice, log_partial[b0:b1], grad_partial[b0:b1]
            )
            curvature += ratio_slice.T @ ratio_slice
        log_val = -math.inf if np.any(np.isinf(log_partial)) else math.fsum(log_partial)
        gradient = grad_partial.sum(axis=0)
        curvature = 0.5 * (curvature + curvature.T)
        return float(log_val), gradient, curvature

    def log_likelihood(x):
        _share_log_sums(weights, x, MISS_SHARE_CHUNK, logs)
        if np.any(np.isinf(logs)):
            return -math.inf
        return float(math.fsum(logs))

    eps = float(np.finfo(np.float64).eps)
    noise_scale = max(64.0, math.sqrt(n_sites)) * eps
    x = np.full(n, MISS_SHARE_START)
    x[groups[0]] = 1.0 - MISS_SHARE_START * (n - 1)
    log_l, gradient, curvature = sums(x)
    mu = n_sites / n
    steps = 0
    while True:
        prev_noise_step = math.inf
        while steps < MISS_SHARE_ITERATIONS:              # centre at mu
            matrix = curvature + np.diag(mu / x ** 2)
            rhs = gradient + mu / x
            try:
                toward = np.linalg.solve(matrix, rhs)
                ones = np.linalg.solve(matrix, np.ones(n))
            except np.linalg.LinAlgError:
                break
            step = toward - (toward.sum() / ones.sum()) * ones   # Newton step under sum x = 1
            max_step = float(np.max(np.abs(step)))
            decrement = float(step @ matrix @ step)
            barrier = log_l + mu * float(np.log(x).sum())
            noise = noise_scale * max(1.0, abs(barrier))
            # every centre exact up to float64 rounding: stop once the Newton step is within 16 ULP of zero
            # (prevents 1-2 ULP ping-pong) or the quadratic decrement is non-positive
            if not decrement > 0.0 or not max_step > 16.0 * eps:
                break
            shrinking = step < 0
            first_length = min(1.0, 0.99 * float(np.min(-x[shrinking] / step[shrinking]))) if np.any(shrinking) else 1.0
            length = first_length
            accepted = None
            while length * decrement > noise:             # an increase still above the site-sum noise floor
                trial = x + length * step
                trial /= trial.sum()
                if np.all(trial > 0.0):
                    value = log_likelihood(trial) + mu * float(np.log(trial).sum())
                    if value >= barrier + 1e-4 * length * decrement:
                        accepted = trial
                        break
                length *= 0.5
            if accepted is None:
                # inside the site-sum floating-point noise floor: take the full Newton step while it keeps
                # contracting (quadratic convergence hits float64 precision in 1-2 steps without oscillating)
                if max_step >= 0.5 * prev_noise_step:
                    break
                trial = x + first_length * step
                trial /= trial.sum()
                if not (np.all(trial > 0.0) and log_likelihood(trial) + mu * float(np.log(trial).sum())
                        >= barrier - noise):
                    break
                prev_noise_step = max_step
                accepted = trial
            else:
                prev_noise_step = math.inf
            x = accepted
            log_l, gradient, curvature = sums(x)
            steps += 1
        # the barrier's duality gap G mu down to the shifted objective's floating-point resolution
        scale_bound = max(1.0, abs(log_l))
        if steps >= MISS_SHARE_ITERATIONS or n * mu <= eps * scale_bound:
            break
        mu /= 10.0
    capped = steps >= MISS_SHARE_ITERATIONS
    updated = x * gradient / n_sites                      # the plain EM update from x: the EM's own rule, asserted
    updated /= updated.sum()
    moved = float(np.max(np.abs((updated - x) / size)))
    if not capped and not moved <= MISS_SHARE_TOLERANCE:
        raise InvariantError(f"share fit ended with an EM move {moved:.3g} above MISS_SHARE_TOLERANCE")
    kkt = float(np.max(gradient) / n_sites - 1.0)         # max_g dl/dx_g - x . grad l, per site: >= 0, 0 at the maximum
    return x[groups] / size[groups], log_l + float(top.sum()), steps, kkt, capped


def class_weights(table: np.ndarray, share: np.ndarray) -> np.ndarray:
    """float64[S, K]: each site's normalized component weights under the shares (the mixture's E-step)."""
    share = np.asarray(share, dtype=np.float64)
    with np.errstate(divide="ignore"):
        log = table + np.log(share)[None, :]
    peak = log.max(axis=1, keepdims=True)
    finite = np.isfinite(peak)
    safe_peak = np.where(finite, peak, 0.0)
    weights = np.where(finite, np.exp(log - safe_peak), share[None, :])
    denom = weights.sum(axis=1, keepdims=True)
    return np.where(denom > 0.0, weights / np.where(denom > 0.0, denom, 1.0), 1.0 / max(1, table.shape[1]))


# Lower posterior floor for C^1 smooth activation ramps in site_rates (D08-18) and gated_site_classes (D08-19).
# Starting at 0.5 guarantees strict pairwise mutual exclusivity among ALT-loss, REF-loss, conversion and misfit
# (their posteriors sum to <= 1.0) while preserving sparse storage on clean contigs and C^1 continuity everywhere.
_CLASS_RAMP_FLOOR = 0.5


def fit_site_classes(profiles: list[SiteProfiles]) -> tuple[SiteClasses, list[np.ndarray]]:
    """The run's joint site mixture over every contig's eligible sites (at least one scored cell) and each contig's
    normalized loss weights float64[S, 2] (total ALT-loss, total REF-loss; 0 at ineligible sites): all rates of
    ``loss_grid``, ``conversion_grid``, ``misfit_grid`` and ``balance_grid`` are fitted jointly in one convex
    ``_shares`` solve with mirror-symmetric share groups (D08-08, eliminating the 5-pt ``loss_grid`` argmax cliff).
    ``hard_rate`` is the continuous share-weighted mean loss rate on ``loss_grid``. Deterministic: contigs in order."""
    empty = SiteClasses(0.0, (1.0,) + (0.0,) * (len(CLASSES) - 1), 0.0, 0, 0, (0,) * len(CLASSES), 0)
    if not profiles:
        return empty, []
    loss_grid = np.asarray(profiles[0].loss_grid, dtype=np.float64)
    g_loss = len(loss_grid)
    eligible = [p.cells >= 1 for p in profiles]
    if not any(np.any(e) for e in eligible):
        return empty, [np.zeros((len(p.sites), 2)) for p in profiles]
    classes, groups = _component_groups_joint(profiles[0])
    starts = np.flatnonzero(np.r_[True, classes[1:] != classes[:-1]])
    table = np.concatenate([_component_table_joint(p, e) for p, e in zip(profiles, eligible, strict=True)])
    share, total, iterations, kkt, capped = _shares(table, groups)
    weights_out = []
    hard = np.zeros(2, dtype=np.int64)
    class_sites = np.zeros(len(CLASSES), dtype=np.int64)
    for p, e in zip(profiles, eligible, strict=True):
        loss = np.zeros((len(p.sites), 2), dtype=np.float64)
        if np.any(e):
            components = class_weights(_component_table_joint(p, e), share)
            if g_loss:
                loss[e, 0] = components[:, 1 : 1 + g_loss].sum(axis=1)
                loss[e, 1] = components[:, 1 + g_loss : 1 + 2 * g_loss].sum(axis=1)
            class_sites += (np.add.reduceat(components, starts, axis=1) >= 0.5).sum(axis=0)
        hard += (loss >= RELEASE_POSTERIOR).sum(axis=0)
        weights_out.append(loss)
    class_shares = np.add.reduceat(share, starts)
    if g_loss:
        loss_pair_shares = share[1 : 1 + g_loss] + share[1 + g_loss : 1 + 2 * g_loss]
        loss_share_sum = float(loss_pair_shares.sum())
        hard_rate = (
            float(np.dot(loss_pair_shares, loss_grid) / loss_share_sum)
            if loss_share_sum > 0.0
            else float(np.mean(loss_grid))
        )
    else:
        hard_rate = 0.0
    fit = SiteClasses(hard_rate, tuple(float(x) for x in class_shares), float(total),
                      int(sum(int(e.sum()) for e in eligible)), int(hard.sum()), tuple(int(x) for x in class_sites),
                      iterations, tuple(float(x) for x in share), (int(hard[0]), int(hard[1])), kkt, bool(capped))
    return fit, weights_out


def site_rates(
    profiles: SiteProfiles, weight: np.ndarray, component_shares: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """(sites int64[M], signed rates float64[M]) of one contig (D08-18): C^1 smooth posterior-mean allele-loss
    rates over ``loss_grid`` ramped smoothly from 0 at weight = 0.5 to full conditional posterior mean at
    ``RELEASE_POSTERIOR`` (0.999), positive for ALT loss and negative for REF loss; zero below 0.5 (preserving
    sparsity on clean contigs and exact mutual exclusivity between directions and with conversion/misfit)."""
    scored = profiles.cells >= 1
    span = max(1e-12, float(RELEASE_POSTERIOR) - _CLASS_RAMP_FLOOR)
    g_alt = np.where(scored, _smoothstep((weight[:, 0] - _CLASS_RAMP_FLOOR) / span), 0.0)
    g_ref = np.where(scored, _smoothstep((weight[:, 1] - _CLASS_RAMP_FLOOR) / span), 0.0)
    active = (g_alt > 0.0) | (g_ref > 0.0)
    if not np.any(active):
        return np.zeros(0, np.int64), np.zeros(0, np.float64)
    grid = np.asarray(profiles.loss_grid, dtype=np.float64)
    if not len(grid):
        return np.zeros(0, np.int64), np.zeros(0, np.float64)
    idx = np.flatnonzero(active)
    # Condition the same fitted mixture on each direction. The normaliser
    # cancels all components outside that direction, preserving the relative
    # fitted masses of the rates within it.
    share = np.asarray(component_shares, dtype=np.float64)
    split = 1 + len(grid)
    m_alt = class_weights(profiles.alt_loss[idx], share[1:split]) @ grid
    m_ref = class_weights(profiles.ref_loss[idx], share[split : split + len(grid)]) @ grid
    rates = g_alt[idx] * m_alt - g_ref[idx] * m_ref
    keep = rates != 0.0
    if not np.any(keep):
        return np.zeros(0, np.int64), np.zeros(0, np.float64)
    return profiles.sites[idx[keep]].astype(np.int64), np.ascontiguousarray(rates[keep], dtype=np.float64)


def gated_site_classes(profile: SiteProfiles, fit: SiteClasses) -> tuple[np.ndarray, np.ndarray]:
    """(class_sites int64[M], class_weights float64[M, 1 + 2*Gc + Gm]) of one contig (D08-19): scored sites with
    conversion or misfit posterior weight above 0.5 receive C^1 smoothly ramped component weights over
    [ordinary, ref_to_alt..., alt_to_ref..., misfit...], approaching pure ordinary [1, 0, ..., 0] smoothly as the
    posterior approaches 0.5 and reaching full mixture weight at ``RELEASE_POSTERIOR``. Supports both joint
    multi-rate ``component_shares`` (D08-08) and legacy single-rate-loss payloads. Strictly REF <-> ALT equivariant."""
    g_loss = len(profile.loss_grid)
    g_conv = len(profile.conversion_grid)
    g_mis = len(profile.misfit_grid)
    g_bal = len(profile.balance_grid)
    width = 1 + 2 * g_conv + g_mis
    if not len(profile.sites) or not fit.component_shares:
        return np.zeros(0, dtype=np.int64), np.zeros((0, width), dtype=np.float64)
    eligible = profile.cells >= 1
    if not np.any(eligible):
        return np.zeros(0, dtype=np.int64), np.zeros((0, width), dtype=np.float64)
    loss_grid = np.asarray(profile.loss_grid, dtype=np.float64)
    if not len(loss_grid):
        raise InvariantError(f"fit hard_rate {fit.hard_rate} is not in profile loss_grid")
    share = np.asarray(fit.component_shares, dtype=np.float64)
    joint_width = 1 + 2 * g_loss + 2 * g_conv + g_mis + 2 * g_bal
    legacy_width = 1 + 2 + 2 * g_conv + g_mis + 2 * g_bal
    W = np.zeros((len(profile.sites), len(share)), dtype=np.float64)
    W[:, 0] = 1.0
    if len(share) == joint_width:
        W[eligible] = class_weights(_component_table_joint(profile, eligible), share)
        idx_r2a = 1 + 2 * g_loss
    elif len(share) == legacy_width:
        column = int(np.argmin(np.abs(loss_grid - float(fit.hard_rate))))
        if abs(float(loss_grid[column]) - float(fit.hard_rate)) > 1e-12:
            raise InvariantError(f"fit hard_rate {fit.hard_rate} is not in profile loss_grid")
        W[eligible] = class_weights(_component_table(profile, eligible, column), share)
        idx_r2a = 3
    else:
        raise InvariantError(
            f"fit component_shares length {len(share)} matches neither joint ({joint_width}) nor legacy ({legacy_width})"
        )
    idx_a2r = idx_r2a + g_conv
    idx_mis = idx_r2a + 2 * g_conv
    w_conv = (W[:, idx_r2a:idx_a2r] + W[:, idx_a2r:idx_mis]).sum(axis=1) if g_conv else np.zeros(len(profile.sites))
    w_mis = W[:, idx_mis : idx_mis + g_mis].sum(axis=1) if g_mis else np.zeros(len(profile.sites))
    span = max(1e-12, float(RELEASE_POSTERIOR) - _CLASS_RAMP_FLOOR)
    g_c = np.where(eligible, _smoothstep((w_conv - _CLASS_RAMP_FLOOR) / span), 0.0)
    g_m = np.where(eligible, _smoothstep((w_mis - _CLASS_RAMP_FLOOR) / span), 0.0)
    active = (g_c > 0.0) | (g_m > 0.0)
    if not np.any(active):
        return np.zeros(0, dtype=np.int64), np.zeros((0, width), dtype=np.float64)
    idx = np.flatnonzero(active)
    out = np.zeros((len(idx), width), dtype=np.float64)
    if g_conv:
        out[:, 1 : 1 + 2 * g_conv] = g_c[idx, None] * W[idx, idx_r2a:idx_mis]
    if g_mis:
        out[:, 1 + 2 * g_conv :] = g_m[idx, None] * W[idx, idx_mis : idx_mis + g_mis]
    # Symmetric summation order preserves exact REF <-> ALT swap equivariance.
    conv_sum = (out[:, 1 : 1 + g_conv] + out[:, 1 + g_conv : 1 + 2 * g_conv]).sum(axis=1) if g_conv else 0.0
    mis_sum = out[:, 1 + 2 * g_conv :].sum(axis=1) if g_mis else 0.0
    non_ord = conv_sum + mis_sum
    out[:, 0] = np.maximum(0.0, 1.0 - non_ord)
    row_sum = out[:, 0] + non_ord
    out /= np.where(row_sum > 0.0, row_sum, 1.0)[:, None]
    return profile.sites[idx].astype(np.int64), np.ascontiguousarray(out, dtype=np.float64)


@kernel(overloads="i64*2, f64*2", cache=True, inline="always", nogil=True)
def _opposite_read_ratio(minor, major, error, donor):
    """Replace one randomly selected own read with the opposite homozygote's read.

    Both probabilities refer to the recipient's non-matching base after
    the same conversion channel. The count likelihood ratio averages over
    the replaced read. At a deterministic channel the two laws coincide.
    """
    if error <= 0.0 or error >= 1.0:
        return 1.0
    return (minor * (donor / error) + major * ((1.0 - donor) / (1.0 - error))) / (minor + major)


@kernel(overloads="i64*2, f64, i64, f64*2, f64[1], f64[2], f64[1]:ro", cache=True, nogil=True)
def _donor_mixture(minor, major, e, genotype, ordinary, redraw, log_wc, lc, grid):
    """Average the one-read replacement ratio given this genotype and the observed counts.

    Normalise each homozygote separately. Even an ordinary depth can
    underflow its likelihood relative to the best of all three genotypes.
    The donor experiences the same site conversion as the replaced base.
    """
    peak = max(ordinary, redraw)
    for j in range(len(log_wc)):
        if math.isfinite(log_wc[j]):
            peak = max(peak, log_wc[j] + lc[j, genotype])
    if not math.isfinite(peak):
        return 1.0
    own = math.exp(ordinary - peak)
    unrelated = math.exp(redraw - peak)
    numerator = unrelated + own * _opposite_read_ratio(minor, major, e, 1.0 - e)
    denominator = unrelated + own
    for j in range(len(log_wc)):
        if not math.isfinite(log_wc[j]):
            continue
        rate = grid[j % len(grid)]
        # The first group converts REF to ALT, the second ALT to REF.
        # Work in the recipient's mismatch direction on both strands.
        increase = (j < len(grid)) == (genotype == 0)
        p = e + (1.0 - e) * rate if increase else e * (1.0 - rate)
        q = 1.0 - e * (1.0 - rate) if increase else (1.0 - e) * (1.0 - rate)
        mass = math.exp(log_wc[j] + lc[j, genotype] - peak)
        numerator += mass * _opposite_read_ratio(minor, major, p, q)
        denominator += mass
    return numerator / denominator


@kernel(
    overloads=(
        "i64, i32[3]:ro, f64[3]:ro, f64[2]:ro, b[1]:ro, f64[1]:ro*2, "
        "f64[4], f64, f64[1]:ro*2, f64[3]"
    ),
    cache=True, nogil=True,
)
def _site_class_likelihoods_site(
    s, counts, laws, weights, excluded, error, het, tables, inverse, conv_grid, mis_grid, out,
):
    n_samples = counts.shape[0]
    donors = out.shape[2] == 5
    g_conv = len(conv_grid)
    g_mis = len(mis_grid)
    idx_r2a = 1
    idx_a2r = 1 + g_conv
    idx_mis = 1 + 2 * g_conv
    is_binom = inverse == 0.0
    w_self = weights[s, 0]
    w_draw = 0.0
    for i in range(g_mis):
        wm = weights[s, idx_mis + i]
        if wm > 0.0:
            rate = mis_grid[i]
            w_self += wm * (1.0 - rate)
            w_draw += wm * rate
    has_base = w_self > 0.0 or w_draw > 0.0
    log_ws = math.log(w_self) if w_self > 0.0 else -math.inf
    log_wd = math.log(w_draw) if w_draw > 0.0 else -math.inf

    has_conv = False
    log_wc = np.empty(2 * g_conv, dtype=np.float64)
    for i in range(2 * g_conv):
        wc = weights[s, idx_r2a + i]
        if wc > 0.0:
            has_conv = True
            log_wc[i] = math.log(wc)
        else:
            log_wc[i] = -math.inf

    lc = np.empty((2 * g_conv, 3), dtype=np.float64)
    for n in range(n_samples):
        if donors:
            out[n, s, 3] = 1.0
            out[n, s, 4] = 1.0
        if excluded[n]:
            out[n, s, 0] = math.nan
            out[n, s, 1] = math.nan
            out[n, s, 2] = math.nan
            continue
        ref = np.int64(counts[n, s, 0])
        alt = np.int64(counts[n, s, 1])
        if ref + alt == 0:
            out[n, s, 0] = 1.0 / 3.0
            out[n, s, 1] = 1.0 / 3.0
            out[n, s, 2] = 1.0 / 3.0
            continue
        e = error[n]
        h = het[n]
        top = -math.inf

        l0 = 0.0
        l1 = 0.0
        l2 = 0.0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        if has_base:
            l0 = _hom_log(alt, ref, e)
            l1 = _hom_log(alt, ref, h) if is_binom else _het_log(tables, 0, n, h, inverse, alt, ref)
            l2 = _hom_log(ref, alt, e)
            if w_draw > 0.0:
                q0 = laws[n, s, 0]
                q2 = laws[n, s, 1]
                q1 = max(0.0, 1.0 - (q0 + q2))
                wb0 = w_self + w_draw * q0
                wb1 = w_self + w_draw * q1
                wb2 = w_self + w_draw * q2
            else:
                wb0 = w_self
                wb1 = w_self
                wb2 = w_self
            tb0 = math.log(wb0) + l0 if wb0 > 0.0 else -math.inf
            tb1 = math.log(wb1) + l1 if wb1 > 0.0 else -math.inf
            tb2 = math.log(wb2) + l2 if wb2 > 0.0 else -math.inf
            top = max(top, max(max(tb0, tb2), tb1))

        if has_conv:
            for i in range(g_conv):
                w1 = weights[s, idx_r2a + i]
                w2 = weights[s, idx_a2r + i]
                if w1 > 0.0 or w2 > 0.0:
                    rate = conv_grid[i]
                    up = e + (1.0 - e) * rate
                    down = e * (1.0 - rate)
                    h_up = h + (1.0 - h) * rate
                    h_dn = h * (1.0 - rate)
                    t1 = -math.inf
                    t2 = -math.inf
                    if w1 > 0.0:
                        lc[i, 0] = _hom_log(alt, ref, up)
                        lc[i, 1] = (
                            _hom_log(alt, ref, h_up)
                            if is_binom
                            else _het_log(tables, 1 + i, n, h_up, inverse, alt, ref)
                        )
                        lc[i, 2] = _hom_log(ref, alt, down)
                        t1 = log_wc[i] + max(max(lc[i, 0], lc[i, 2]), lc[i, 1])
                    if w2 > 0.0:
                        lc[g_conv + i, 0] = _hom_log(alt, ref, down)
                        lc[g_conv + i, 1] = (
                            _hom_log(alt, ref, h_dn)
                            if is_binom
                            else _het_log(tables, 1 + g_conv + i, n, h_dn, inverse, alt, ref)
                        )
                        lc[g_conv + i, 2] = _hom_log(ref, alt, up)
                        t2 = log_wc[g_conv + i] + max(max(lc[g_conv + i, 0], lc[g_conv + i, 2]), lc[g_conv + i, 1])
                    top = max(top, max(t1, t2))

        if math.isinf(top):
            out[n, s, 0] = 1.0 / 3.0
            out[n, s, 1] = 1.0 / 3.0
            out[n, s, 2] = 1.0 / 3.0
            continue

        f0 = 0.0
        f1 = 0.0
        f2 = 0.0
        if w_self > 0.0:
            f0 = math.exp(log_ws + l0 - top)
            f1 = math.exp(log_ws + l1 - top)
            f2 = math.exp(log_ws + l2 - top)

        if w_draw > 0.0:
            d0 = math.exp(log_wd + math.log(q0) + l0 - top) if q0 > 0.0 else 0.0
            d1 = math.exp(log_wd + math.log(q1) + l1 - top) if q1 > 0.0 else 0.0
            d2 = math.exp(log_wd + math.log(q2) + l2 - top) if q2 > 0.0 else 0.0
            mix_d = (d0 + d2) + d1
            f0 += mix_d
            f1 += mix_d
            f2 += mix_d

        if has_conv:
            for i in range(g_conv):
                w1 = weights[s, idx_r2a + i]
                w2 = weights[s, idx_a2r + i]
                if w1 > 0.0 or w2 > 0.0:
                    lw1 = log_wc[i]
                    lw2 = log_wc[g_conv + i]
                    c0 = (math.exp(lw1 + lc[i, 0] - top) if w1 > 0.0 else 0.0) + (
                        math.exp(lw2 + lc[g_conv + i, 0] - top) if w2 > 0.0 else 0.0
                    )
                    c1 = (math.exp(lw1 + lc[i, 1] - top) if w1 > 0.0 else 0.0) + (
                        math.exp(lw2 + lc[g_conv + i, 1] - top) if w2 > 0.0 else 0.0
                    )
                    c2 = (math.exp(lw1 + lc[i, 2] - top) if w1 > 0.0 else 0.0) + (
                        math.exp(lw2 + lc[g_conv + i, 2] - top) if w2 > 0.0 else 0.0
                    )
                    f0 += c0
                    f1 += c1
                    f2 += c2

        if donors:
            # A cohort redraw is unrelated to either the recipient or donor.
            redraw = -math.inf
            if w_draw > 0.0:
                a = math.log(q0) + l0 if q0 > 0.0 else -math.inf
                b = math.log(q2) + l2 if q2 > 0.0 else -math.inf
                c = math.log(q1) + l1 if q1 > 0.0 else -math.inf
                redraw = log_wd + np.logaddexp(np.logaddexp(a, b), c)
            out[n, s, 3] = _donor_mixture(alt, ref, e, np.int64(0), log_ws + l0, redraw, log_wc, lc, conv_grid)
            out[n, s, 4] = _donor_mixture(ref, alt, e, np.int64(2), log_ws + l2, redraw, log_wc, lc, conv_grid)

        sf = (f0 + f2) + f1
        if sf > 0.0:
            out[n, s, 0] = f0 / sf
            out[n, s, 1] = f1 / sf
            out[n, s, 2] = f2 / sf
        else:
            out[n, s, 0] = 1.0 / 3.0
            out[n, s, 1] = 1.0 / 3.0
            out[n, s, 2] = 1.0 / 3.0

@kernel(
    overloads=(
        "i32[3]:ro, f64[3]:ro, f64[2]:ro, b[1]:ro, f64[1]:ro*2, "
        "f64[4], f64, f64[1]:ro*2, f64[3]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _site_class_likelihoods(counts, laws, weights, excluded, error, het, tables, inverse, conv_grid, mis_grid, out):
    """Exact posterior-marginalized likelihoods float64[N, M, 3] for sparse gated conversion/misfit sites on one
    shared log-weighted per-cell log scale over active (nonzero-weight) components only, preventing high-depth
    underflow. Strictly 0/1 (REF/ALT) swap equivariant.
    weights columns: [ordinary, ref_to_alt[0..Gc-1], alt_to_ref[0..Gc-1], misfit[0..Gm-1]].
    Excluded rows (e.g. QC-A corrected libraries) receive NaN so consumers keep their source likelihoods;
    zero-depth cells receive flat (1/3, 1/3, 1/3)."""
    n_sites = counts.shape[1]
    for s in prange(n_sites):
        _site_class_likelihoods_site(
            np.int64(s), counts, laws, weights, excluded, error, het, tables, inverse, conv_grid, mis_grid, out,
        )


def site_class_het_tables(
    heterozygote: np.ndarray,
    conversion_grid: np.ndarray,
    inverse: float,
    depth: int,
) -> np.ndarray:
    """Build C-contiguous float64[1 + 2*Gc, N, 3, cap + 1] heterozygote prefix tables for ``site_class_likelihoods``."""
    het = np.ascontiguousarray(heterozygote, dtype=np.float64)
    conv = np.ascontiguousarray(conversion_grid, dtype=np.float64)
    if het.ndim != 1:
        raise ValueError(f"heterozygote must be 1D, got {het.shape}")
    cap = int(min(MISS_COUNT_TABLE_DEPTH, max(0, int(depth))))
    means = np.ascontiguousarray(
        np.vstack(
            [het[None, :]]
            + [(het + (1.0 - het) * c)[None, :] for c in conv]
            + [(het * (1.0 - c))[None, :] for c in conv]
        ),
        dtype=np.float64,
    )
    out = np.empty((means.shape[0], means.shape[1], 3, cap + 1), dtype=np.float64)
    if means.shape[1] > 0:
        _het_tables(means, float(inverse), out)
    return out


def site_class_likelihoods(
    counts: np.ndarray,
    laws: np.ndarray,
    weights: np.ndarray,
    error: np.ndarray,
    heterozygote: np.ndarray,
    inverse: float,
    conversion_grid: np.ndarray,
    misfit_grid: np.ndarray,
    excluded_rows=(),
    tables: np.ndarray | None = None,
    *,
    donor_ratios: np.ndarray | None = None,
) -> np.ndarray:
    """Exact posterior-marginalized likelihoods float64[N, M, 3] for the ``M`` sparse gated conversion/misfit sites.

    ``counts`` int32[N, M, 2] (REF, ALT); ``laws`` float64[N, M, 2] (latent cohort P(0), P(2));
    ``weights`` float64[M, 1 + 2*Gc + Gm] normalized component weights from ``gated_site_classes``
    ([ordinary, ref_to_alt..., alt_to_ref..., misfit...]); ``error`` and ``heterozygote`` float64[N] and ``inverse``
    from the deployed library read model; ``excluded_rows`` sample indices (or bool[N] mask) whose cells are skipped
    and filled with NaN (e.g. QC-A contamination-corrected rows); optional ``tables`` precomputed by
    ``site_class_het_tables`` reused when ``inverse != 0`` and ``tables.shape[3] > depth``. Zero-depth cells receive
    flat (1/3, 1/3, 1/3). Optional output donor_ratios[N, M, 2] receives the opposite-donor
    replacement likelihood ratio for each REF/REF and ALT/ALT recipient, before read loss or misreading.
    """
    counts = np.ascontiguousarray(counts, dtype=np.int32)
    if counts.ndim != 3 or counts.shape[2] != 2:
        raise ValueError(f"counts must have shape (N, M, 2), got {counts.shape}")
    n_samples, n_sites, _ = counts.shape
    conv = np.ascontiguousarray(conversion_grid, dtype=np.float64)
    mis = np.ascontiguousarray(misfit_grid, dtype=np.float64)
    expected_width = 1 + 2 * len(conv) + len(mis)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if weights.shape != (n_sites, expected_width):
        raise ValueError(f"weights {weights.shape} do not match ({n_sites}, {expected_width})")
    laws = np.ascontiguousarray(laws, dtype=np.float64)
    if laws.shape != (n_samples, n_sites, 2):
        raise ValueError(f"laws {laws.shape} do not match ({n_samples}, {n_sites}, 2)")
    err = np.ascontiguousarray(error, dtype=np.float64)
    het = np.ascontiguousarray(heterozygote, dtype=np.float64)
    if err.shape != (n_samples,) or het.shape != (n_samples,):
        raise ValueError(f"read-model vectors {err.shape}, {het.shape} do not match {n_samples} samples")
    if isinstance(excluded_rows, np.ndarray) and excluded_rows.dtype == np.bool_:
        excluded = np.ascontiguousarray(excluded_rows, dtype=np.bool_)
        if excluded.shape != (n_samples,):
            raise ValueError(f"excluded_rows mask {excluded.shape} does not match ({n_samples},)")
    else:
        excluded = np.zeros(n_samples, dtype=np.bool_)
        if len(excluded_rows):
            excluded[np.asarray(excluded_rows, dtype=np.int64)] = True
    if n_samples == 0 or n_sites == 0:
        return np.empty((n_samples, n_sites, 3), dtype=np.float64)
    if float(inverse) == 0.0:
        het_tables = np.zeros((1, 1, 3, 1), dtype=np.float64)
    else:
        n_tables = 1 + 2 * len(conv)
        if tables is not None and (
            tables.ndim != 4
            or tables.shape[:3] != (n_tables, n_samples, 3)
            or tables.dtype != np.float64
            or not tables.flags.c_contiguous
            or not tables.flags.writeable
        ):
            raise ValueError(
                f"tables must be C-contiguous writable float64 with shape ({n_tables}, {n_samples}, 3, D), "
                f"got shape={tables.shape} dtype={tables.dtype}"
            )
        if tables is not None and tables.shape[3] > MISS_COUNT_TABLE_DEPTH:
            het_tables = tables
        else:
            depth = _max_count_depth(counts, MISS_COUNT_TABLE_DEPTH)
            if tables is not None and tables.shape[3] > depth:
                het_tables = tables
            else:
                het_tables = site_class_het_tables(het, conv, float(inverse), depth)
    out = np.empty((n_samples, n_sites, 3 if donor_ratios is None else 5), dtype=np.float64)
    with bounded_team(n_sites):
        _site_class_likelihoods(
            readonly(counts, np.int32),
            readonly(laws, np.float64),
            readonly(weights, np.float64),
            readonly(excluded, np.bool_),
            readonly(err, np.float64),
            readonly(het, np.float64),
            het_tables,
            float(inverse),
            readonly(conv, np.float64),
            readonly(mis, np.float64),
            out,
        )
    if donor_ratios is not None:
        donor_ratios[:] = out[:, :, 3:]
        return np.ascontiguousarray(out[:, :, :3])
    return out
