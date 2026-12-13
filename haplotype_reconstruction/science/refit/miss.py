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

import math
from dataclasses import dataclass

import numpy as np
from numba import prange, types

from ...contracts.likelihoods import readonly
from ...core.errors import InvariantError
from ...core.kernels import bounded_team, kernel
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

__all__ = ["CLASSES", "CountLaw", "posterior_carriers", "site_profiles", "SiteProfiles",
           "SiteClasses", "fit_site_classes", "site_rates", "gated_site_classes", "site_class_likelihoods",
           "class_weights"]

CLASSES = ("ordinary", "loss", "conversion", "misfit", "balance")
"""The site classes (each graded class in both allele directions), in the component table's block order
(_component_table)."""

_F = types.float64
_I = types.int64
_F1 = types.Array(_F, 1, "C")
_F2 = types.Array(_F, 2, "C")
_F4 = types.Array(_F, 4, "C")
_COUNT_SIGNATURES = tuple(
    (counts, types.Array(_F, 3, "C"), types.Array(types.boolean, 2, "C"), _F2, types.Array(_I, 2, "C"),
     types.Array(_I, 2, "C"), types.Array(types.int8, 2, "C"), types.Array(types.int8, 2, "C"),
     types.Array(types.boolean, 1, "C"), _F1, _F1, _F4, _F, _F, _F, _F,
     _F1, _F1, _F1, _F1, _I, _F1, _F2, _F2, _F2, _F2, _F2, _F2, _F2)
    for counts in (types.Array(types.int32, 3, "C"), types.Array(types.int32, 3, "C", readonly=True)))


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


def posterior_carriers(painting, evidence, emission_cohort) -> list[tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                         np.ndarray]]:
    """Per component of ``painting`` (the fine painting): (evidence columns int64[S] of its selected sites, first and
    second carrier rows int64[N, S], -1 where none, and each cell's held-out pair mass float64[N, S]), the founder
    refit's posterior carriers at the selected sites (science.refit.weights.carrier_labels and carrier_masses; module
    docstring). ``evidence``: the contig's evidence (its founder view's likelihoods and the observation flags);
    ``emission_cohort``: the redraw law of the painting's emissions (the calibration's reference law)."""
    from ...contracts.likelihoods import gather_likelihoods
    from ...contracts.observations import gather_observed
    from . import weights as _weights
    from .parameters import WEIGHT_BLOCK_BYTES
    from .weights import (
        _carrier_bin_masses,
        _divisors,
        _frozen,
        carrier_labels,
        carrier_pairs,
        held_out_masses,
        painting_mixed,
    )

    founder = evidence.founder_view()
    native_weights = (
        getattr(_weights.carrier_masses, "__module__", None) == _weights.__name__
        and getattr(_weights.carrier_masses, "__name__", None) == "carrier_masses"
    )
    use_fast_path = native_weights and hasattr(painting, "parameters")
    gl_route = (painting.parameters.read_classes == 1) if use_fast_path else True
    out = []
    for component in painting.components:
        selected = np.asarray(component.states.site_indices, dtype=np.int64)
        panel = component.panel
        sites = np.asarray(panel.site_indices(), dtype=np.int64)
        columns = sites[selected]
        n_samples = int(component.labels.shape[0])
        if not len(selected):
            empty = np.empty((n_samples, 0), dtype=np.int64)
            out.append((columns, empty, empty.copy(), np.empty((n_samples, 0))))
            continue
        labels = np.asarray(carrier_labels(component, np.asarray(component.states.positions)), dtype=np.int64)
        if not use_fast_path:
            raw = gather_likelihoods(founder.likelihoods, sites)
            obs = gather_observed(evidence.observed, sites)
            weight = _weights.carrier_masses(painting, component, panel, raw, obs, sites, emission_cohort)
            weight = np.ascontiguousarray(weight[:, selected, 0])
            del raw, obs
            both = (labels[:, 0] >= 0) & (labels[:, 1] >= 0)
            out.append((columns, np.where(both, labels[:, 0], -1), np.where(both, labels[:, 1], -1),
                        np.where(both, weight, 0.0)))
            continue
        bins = component.bins
        n_sel = len(selected)
        if bins.n_bins == 0:
            weight = np.ones((n_samples, n_sel), dtype=np.float64)
        else:
            if component.pair_masses is None or component.pair_states is None:
                raise InvariantError("the refit's posterior carrier masses need the painting's pair masses")
            carriers = carrier_pairs(component)
            weight = np.ones((n_samples, n_sel), dtype=np.float64)
            if not gl_route:
                # Read-state route uses full-data bin pair masses directly and never materialises raw GLs.
                positions = np.asarray(component.states.positions, dtype=np.int64)
                site_bin = np.searchsorted(bins.edges, positions, side="right") - 1
                inside = np.flatnonzero((site_bin >= 0) & (site_bin < bins.n_bins))
                inside_bin = site_bin[inside]
                per_sample = 24 * max(1, bins.n_bins)
                block = max(1, int(WEIGHT_BLOCK_BYTES // per_sample))
                for start in range(0, n_samples, block):
                    stop = min(n_samples, start + block)
                    full = _carrier_bin_masses(
                        _frozen(component.pair_states[start:stop], np.uint8),
                        _frozen(component.pair_masses[start:stop], np.float32),
                        _frozen(carriers[start:stop], np.int64),
                    )
                    weight[start:stop, inside] = full[:, inside_bin, 0]
                    del full
            else:
                # GL route gathers only the selected columns per sample block to bound peak RAM.
                local_sel = np.arange(n_sel, dtype=np.int64)
                starts = np.asarray(bins.starts, dtype=np.int64)
                per_sample = 90 * max(1, n_sel) + 24 * max(1, bins.n_bins)
                block = max(1, int(WEIGHT_BLOCK_BYTES // per_sample))
                for start in range(0, n_samples, block):
                    stop = min(n_samples, start + block)
                    raw_sel = gather_likelihoods(founder.likelihoods, columns, slice(start, stop))
                    obs_sel = gather_observed(evidence.observed, columns, slice(start, stop))
                    laws = gather_laws(emission_cohort, columns, slice(start, stop))
                    mixed, counts = painting_mixed(
                        raw_sel, local_sel, laws, obs_sel,
                        painting.robustness_epsilon, painting.allele_misread, starts,
                    )
                    del raw_sel, laws
                    held = held_out_masses(
                        component, component.pair_states[start:stop], component.pair_masses[start:stop],
                        mixed, obs_sel, carriers[start:stop],
                        emission_log_floor=painting.parameters.emission_log_floor,
                        divisor=_divisors(counts, component.transitions.site_correlation, bins.window_index),
                    )
                    weight[start:stop, :] = held[:, :, 0]
                    del mixed, counts, obs_sel, held
        both = (labels[:, 0] >= 0) & (labels[:, 1] >= 0)
        out.append((columns, np.where(both, labels[:, 0], -1), np.where(both, labels[:, 1], -1),
                    np.where(both, weight, 0.0)))
    return out


@kernel(overloads=((_F2, _F, _F4),), cache=True, parallel=True, nogil=True)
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


@kernel(overloads=((_F4, _I, _I, _I, _I, _F, _F),), cache=True, inline="always", nogil=True)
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


@kernel(overloads=((_F4, _I, _I, _F, _F, _I, _I),), cache=True, inline="always", nogil=True)
def _het_log(tables, t, n, mean, inverse, alt, ref):
    """The heterozygote's log count likelihood with the binomial coefficient omitted (cell_probabilities' l1)."""
    return (_prefix_at(tables, t, n, 0, alt, mean, inverse) + _prefix_at(tables, t, n, 1, ref, mean, inverse)
            - _prefix_at(tables, t, n, 2, alt + ref, mean, inverse))


@kernel(overloads=_COUNT_SIGNATURES, cache=True, parallel=True, nogil=True)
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
    n_samples, n_sites, _ = counts.shape
    n_rows = start.shape[0]
    g_loss, g_conv, g_mis, g_bal = len(loss_grid), len(conversion_grid), len(misfit_grid), len(balance_grid)
    models = 1 + 2 * g_loss + 2 * g_conv + g_mis + 2 * g_bal
    keep = 1.0 - epsilon
    for s in prange(n_sites):
        cells = 0
        for n in range(n_samples):
            if scored[n, s]:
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
        index = np.empty(cells, dtype=np.int64)
        k = 0
        for n in range(n_samples):
            if scored[n, s]:
                index[k] = n
                k += 1
        # every cell's unnormalised count likelihoods, on one per-cell scale shared by every class
        base = np.empty((cells, 3))
        converted = np.empty((cells, 2 * g_conv, 3))
        shifted = np.empty((cells, 2 * g_bal))
        scale = np.empty(cells)
        lc = np.empty((2 * g_conv, 3))
        lb = np.empty(2 * g_bal)
        for c in range(cells):
            n = index[c]
            ref = np.int64(counts[n, s, 0])
            alt = np.int64(counts[n, s, 1])
            e = error[n]
            h = het[n]
            l0 = alt * math.log(e) + ref * math.log1p(-e)
            l1 = _het_log(tables, 0, n, h, inverse, alt, ref)
            l2 = ref * math.log(e) + alt * math.log1p(-e)
            top = max(l0, max(l1, l2))
            for i in range(g_conv):
                rate = conversion_grid[i]
                up = e + (1.0 - e) * rate
                down = e * (1.0 - rate)
                # REF -> ALT: ALT means rise at hom-REF and het cells, a hom-ALT cell's REF mean falls
                lc[i, 0] = alt * math.log(up) + ref * math.log1p(-up)
                lc[i, 1] = _het_log(tables, 1 + i, n, h + (1.0 - h) * rate, inverse, alt, ref)
                lc[i, 2] = ref * math.log(down) + alt * math.log1p(-down)
                # ALT -> REF: the mirror image
                lc[g_conv + i, 0] = alt * math.log(down) + ref * math.log1p(-down)
                lc[g_conv + i, 1] = _het_log(tables, 1 + g_conv + i, n, h * (1.0 - rate), inverse, alt, ref)
                lc[g_conv + i, 2] = ref * math.log(up) + alt * math.log1p(-up)
                top = max(top, max(lc[i, 0], max(lc[i, 1], lc[i, 2])))
                top = max(top, max(lc[g_conv + i, 0], max(lc[g_conv + i, 1], lc[g_conv + i, 2])))
            for i in range(g_bal):
                lb[i] = _het_log(tables, 1 + 2 * g_conv + i, n, balance_grid[i], inverse, alt, ref)
                lb[g_bal + i] = _het_log(tables, 1 + 2 * g_conv + g_bal + i, n, 1.0 - balance_grid[i], inverse,
                                         alt, ref)
                top = max(top, max(lb[i], lb[g_bal + i]))
            scale[c] = top
            base[c, 0] = math.exp(l0 - top)
            base[c, 1] = math.exp(l1 - top)
            base[c, 2] = math.exp(l2 - top)
            for i in range(2 * g_conv):
                for g in range(3):
                    converted[c, i, g] = math.exp(lc[i, g] - top)
            for i in range(2 * g_bal):
                shifted[c, i] = math.exp(lb[i] - top)
        # Build the site's compact active unordered carrier-pair table and per-row CSR adjacency ONCE
        # across all 34 models (B-203): inner Gauss-Seidel sweeps run in O(sweeps * E) instead of O(sweeps * K * N).
        max_act = min(cells, n_rows * (n_rows + 1) // 2)
        pair_map = np.full(n_rows * n_rows, -1, dtype=np.int64)
        cell_pid = np.empty(cells, dtype=np.int64)
        pair_a = np.empty(max_act, dtype=np.int64)
        pair_b = np.empty(max_act, dtype=np.int64)
        row_deg = np.zeros(n_rows, dtype=np.int64)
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
        row_off = np.empty(n_rows + 1, dtype=np.int64)
        cursor = np.empty(n_rows, dtype=np.int64)
        row_off[0] = 0
        for r in range(n_rows):
            row_off[r + 1] = row_off[r] + row_deg[r]
            cursor[r] = row_off[r]
        total_adj = row_off[n_rows]
        adj_pid = np.empty(total_adj, dtype=np.int64)
        adj_other = np.empty(total_adj, dtype=np.int64)
        for pid in range(n_act):
            a = pair_a[pid]
            b = pair_b[pid]
            pos = cursor[a]
            adj_pid[pos] = pid
            adj_other[pos] = b
            cursor[a] = pos + 1
            if b != a:
                pos = cursor[b]
                adj_pid[pos] = pid
                adj_other[pos] = a
                cursor[b] = pos + 1

        table = np.empty((cells, 3), dtype=np.float64)
        pair_ll = np.empty((n_act, 3), dtype=np.float64)
        alleles = np.empty(n_rows, dtype=np.int64)
        for t in range(models):
            for pid in range(n_act):
                pair_ll[pid, 0] = 0.0
                pair_ll[pid, 1] = 0.0
                pair_ll[pid, 2] = 0.0
            for c in range(cells):
                n = index[c]
                q0 = laws[n, s, 0]
                q2 = laws[n, s, 1]
                q1 = max(0.0, (1.0 - q0) - q2)
                x0, x1, x2 = base[c, 0], base[c, 1], base[c, 2]
                if t == 0:
                    pass
                elif t <= 2 * g_loss:
                    # the observation law's channel at the signed rate: ALT loss, then REF loss
                    signed = loss_grid[t - 1] if t <= g_loss else -loss_grid[t - 1 - g_loss]
                    x0, x1, x2 = miss_unordered(x0, x1, x2, signed, homozygote_factor)
                elif t <= 2 * g_loss + 2 * g_conv:
                    i = t - 1 - 2 * g_loss
                    x0, x1, x2 = converted[c, i, 0], converted[c, i, 1], converted[c, i, 2]
                elif t <= 2 * g_loss + 2 * g_conv + g_mis:
                    rate = misfit_grid[t - 1 - 2 * g_loss - 2 * g_conv]
                    drawn = rate * (q0 * x0 + q1 * x1 + q2 * x2)
                    x0, x1, x2 = (1.0 - rate) * x0 + drawn, (1.0 - rate) * x1 + drawn, (1.0 - rate) * x2 + drawn
                else:
                    x1 = shifted[c, t - 1 - 2 * g_loss - 2 * g_conv - g_mis]
                drawn = q0 * x0 + q1 * x1 + q2 * x2
                redraw = epsilon * drawn
                y0, y1, y2 = misread_unordered(x0, x1, x2, misread)
                # a carrier of mass w: its law with w, a cohort draw of the same class law with 1 - w (w = 1: the law)
                w = weight[n, s]
                other = (1.0 - w) * drawn
                sc = scale[c]
                v0 = sc + math.log(max(w * (keep * y0 + redraw) + other, MISS_LOG_FLOOR))
                v1 = sc + math.log(max(w * (keep * y1 + redraw) + other, MISS_LOG_FLOOR))
                v2 = sc + math.log(max(w * (keep * y2 + redraw) + other, MISS_LOG_FLOOR))
                table[c, 0] = v0
                table[c, 1] = v1
                table[c, 2] = v2
                pid = cell_pid[c]
                pair_ll[pid, 0] += v0
                pair_ll[pid, 1] += v1
                pair_ll[pid, 2] += v2
            best_total = -np.inf
            for attempt in range(2 if balanced[s] else 1):
                for r in range(n_rows):
                    alleles[r] = start[r, s] if attempt == 0 else alternate[r, s]
                for _ in range(sweeps):
                    changed = False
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
                        if delta > 0.0:                      # strictly better: the ascent cannot cycle
                            alleles[row] = 1 - ar
                            changed = True
                    if not changed:
                        break
                total = 0.0
                for c in range(cells):
                    n = index[c]
                    total += table[c, alleles[first[n, s]] + alleles[second[n, s]]]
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


def _start_alleles(released: np.ndarray, laws: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(start int8[K, T], alternate int8[K, T], balanced bool[T]): the founder search's start alleles, the panel's
    released alleles, an uncalled one (-1) set to the site's majority allele under the latent cohort law ``laws``
    float64[N, T, 2] (P(0), P(2) per sample): the sign of sum_n (P(2) - P(0)), the signed difference of the two
    homozygotes (ALT above zero, REF below). At an exactly balanced site with an uncalled allele both complementary
    starts are searched (``alternate``: the uncalled alleles at ALT) and the better profile kept (_count_profiles). A
    rule of the data, not of the labels: swapping REF and ALT negates the sum term by term, swaps the start and
    exchanges the two balanced starts."""
    q0, q2 = laws[..., 0], laws[..., 1]
    difference = np.sum(q2 - q0, axis=0)
    majority = (difference > 0.0).astype(np.int8)
    uncalled = released < 0
    start = np.ascontiguousarray(np.where(uncalled, majority[None, :], released), dtype=np.int8)
    balanced = np.ascontiguousarray((difference == 0.0) & uncalled.any(axis=0))
    alternate = np.ascontiguousarray(np.where(uncalled & balanced[None, :], 1, start), dtype=np.int8)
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
    for component, (columns, first, second, weight) in zip(painting.components, carriers, strict=True):
        if not len(columns):
            continue
        selected = np.asarray(component.states.site_indices, dtype=np.int64)
        own = np.asarray(component.panel.site_indices(), dtype=np.int64)[selected]
        released = np.asarray(component.panel.released)[:, selected[np.searchsorted(own, columns)]]
        out = [np.empty(len(columns)) if w == 1 and i == 0 else np.empty((len(columns), w))
               for i, w in enumerate(widths)]
        cells = np.empty(len(columns), dtype=np.int64)
        # site tiles bound the gathered counts and laws (dimension-only: no value depends on the tile)
        for left in range(0, len(columns), MISS_SITE_TILE):
            right = min(len(columns), left + MISS_SITE_TILE)
            readable, tile_counts, laws = law.readable(columns[left:right])
            tile_weight = np.ascontiguousarray(weight[:, left:right], dtype=np.float64)
            scored = np.ascontiguousarray(readable & (first[:, left:right] >= 0) & (second[:, left:right] >= 0)
                                          & (tile_weight > 0.0))
            start, alternate, balanced = _start_alleles(released[:, left:right], laws)
            _count_profiles(tile_counts, laws, scored, tile_weight, np.ascontiguousarray(first[:, left:right]),
                            np.ascontiguousarray(second[:, left:right]), start, alternate, balanced,
                            law.error, law.heterozygote, law.tables, law.inverse, law.epsilon, law.misread,
                            float(homozygote_factor), *law.grids, int(sweeps), *(array[left:right] for array in out))
            cells[left:right] = scored.sum(axis=0)
        parts.append((columns, cells, *out))
    if not parts:
        empty = [np.zeros(0) if i == 0 else np.zeros((0, w)) for i, w in enumerate(widths)]
        return SiteProfiles(np.zeros(0, np.int64), np.zeros(0, np.int64), *empty, *law.grids)
    sites = np.concatenate([p[0] for p in parts])
    order = np.argsort(sites, kind="stable")
    tables_out = [np.concatenate([p[i] for p in parts])[order] for i in range(1, 2 + len(PROFILE_TABLES))]
    return SiteProfiles(sites[order], *tables_out, *law.grids)


def _component_table(profile: SiteProfiles, eligible: np.ndarray, column: int) -> np.ndarray:
    """float64[S_eligible, C]: the mixture's components' site log likelihoods, in class order (CLASSES): ordinary; ALT
    loss and REF loss at the loss grid's rate ``column``; every conversion rate REF -> ALT then ALT -> REF; every
    misfit rate; every balance value as an ALT deficit then as a REF deficit. A further class is one more block here
    and in _component_groups."""
    return np.concatenate((profile.ordinary[eligible, None], profile.alt_loss[eligible, column:column + 1],
                           profile.ref_loss[eligible, column:column + 1], profile.ref_to_alt[eligible],
                           profile.alt_to_ref[eligible], profile.misfit[eligible], profile.alt_deficit[eligible],
                           profile.ref_deficit[eligible]), axis=1)


def _component_groups(profile: SiteProfiles) -> tuple[np.ndarray, np.ndarray]:
    """(int64[C] each component's class (CLASSES index), int64[C] its share group): a component's mirror image under
    the allele swap shares its group (the two loss directions; each conversion rate's two directions; each balance
    value's ALT and REF deficits), so the two directions always carry one share between them."""
    g_conv, g_mis, g_bal = len(profile.conversion_grid), len(profile.misfit_grid), len(profile.balance_grid)
    classes = np.repeat(np.arange(len(CLASSES), dtype=np.int64), [1, 2, 2 * g_conv, g_mis, 2 * g_bal])
    conversion = np.tile(np.arange(g_conv), 2)
    balance = np.tile(np.arange(g_bal), 2)
    groups = np.concatenate(([0, 1, 1], 2 + conversion, 2 + g_conv + np.arange(g_mis),
                             2 + g_conv + g_mis + balance)).astype(np.int64)
    return classes, groups


@kernel(overloads=((_F2, _F1, _I, _F2),), cache=True, parallel=True, nogil=True)
def _share_sums(weights, share, chunk, partial):
    """partial[b]: chunk b's sums (in site order) of log D_s, of W_sg / D_s (the gradient of the log likelihood, [G])
    and of W_sg W_sh / D_s^2 (minus its Hessian, upper triangle of [G, G] row-major), D_s = sum_g W_sg x_g; fixed
    chunks make the totals the same on any thread count."""
    n_sites, n = weights.shape
    for b in prange(partial.shape[0]):
        for k in range(partial.shape[1]):
            partial[b, k] = 0.0
        ratio = np.empty(n)
        for s in range(b * chunk, min(n_sites, (b + 1) * chunk)):
            mixed = 0.0
            for g in range(n):
                mixed += weights[s, g] * share[g]
            partial[b, 0] += math.log(mixed)
            for g in range(n):
                ratio[g] = weights[s, g] / mixed
                partial[b, 1 + g] += ratio[g]
            for g in range(n):
                if ratio[g] != 0.0:
                    base = 1 + n + g * n
                    for h in range(g, n):
                        partial[b, base + h] += ratio[g] * ratio[h]


@kernel(overloads=((_F2, _F1, _I, _F1),), cache=True, parallel=True, nogil=True)
def _share_log_sums(weights, share, chunk, partial):
    """partial[b]: chunk b's sum (in site order) of log D_s, minus infinity where a D_s is not positive."""
    n_sites, n = weights.shape
    for b in prange(partial.shape[0]):
        total = 0.0
        for s in range(b * chunk, min(n_sites, (b + 1) * chunk)):
            mixed = 0.0
            for g in range(n):
                mixed += weights[s, g] * share[g]
            if mixed > 0.0:
                total += math.log(mixed)
            else:
                total = -math.inf
        partial[b] = total


def _group_weights(table: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(float64[S, G] each site's mean component likelihood per share group, relative to the site's best component;
    the sites' best log likelihoods [S]; the groups' sizes [G]). With x the group shares, a component's share is
    x_g / size_g, so the mixture's site likelihood is exp(top_s) sum_g W_sg x_g: the group form is the same mixture."""
    top = table.max(axis=1)
    n_groups = int(groups.max()) + 1
    size = np.bincount(groups, minlength=n_groups).astype(np.float64)
    weights = np.zeros((len(table), n_groups))
    for k in range(table.shape[1]):                     # fixed order: the same sums on every run
        weights[:, groups[k]] += np.exp(table[:, k] - top) / size[groups[k]]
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
    partial = np.empty((chunks, 1 + n + n * n))
    logs = np.empty(chunks)
    upper = np.triu(np.ones((n, n), dtype=bool), 1)

    def sums(x):
        _share_sums(weights, x, MISS_SHARE_CHUNK, partial)
        total = partial.sum(axis=0)
        curvature = total[1 + n:].reshape(n, n).copy()
        curvature.T[upper] = curvature[upper]
        return float(total[0]), total[1:1 + n], curvature

    def log_likelihood(x):
        _share_log_sums(weights, x, MISS_SHARE_CHUNK, logs)
        return float(logs.sum())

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
    with np.errstate(divide="ignore"):
        log = table + np.log(share)[None, :]
    log -= log.max(axis=1, keepdims=True)
    weights = np.exp(log)
    return weights / weights.sum(axis=1, keepdims=True)


def fit_site_classes(profiles: list[SiteProfiles]) -> tuple[SiteClasses, list[np.ndarray]]:
    """The run's site mixture over every contig's eligible sites (at least one scored cell) and each contig's
    normalized loss weights float64[S, 2] (ALT loss, REF loss; 0 at ineligible sites): for every rate m1 of the loss
    grid the share groups' shares (_shares over _component_table), and the m1 of the largest total log likelihood. A
    class's weight is the sum of its components'. Deterministic: contigs in the given order."""
    empty = SiteClasses(0.0, (1.0,) + (0.0,) * (len(CLASSES) - 1), 0.0, 0, 0, (0,) * len(CLASSES), 0)
    if not profiles:
        return empty, []
    loss_grid = profiles[0].loss_grid
    eligible = [p.cells >= 1 for p in profiles]
    if not any(np.any(e) for e in eligible):
        return empty, [np.zeros((len(p.sites), 2)) for p in profiles]
    classes, groups = _component_groups(profiles[0])
    starts = np.flatnonzero(np.r_[True, classes[1:] != classes[:-1]])
    best = None
    capped = False
    for column in range(len(loss_grid)):
        table = np.concatenate([_component_table(p, e, column) for p, e in zip(profiles, eligible, strict=True)])
        share, total, iterations, kkt, column_capped = _shares(table, groups)
        capped |= column_capped
        if best is None or total > best[0]:
            best = (total, column, share, iterations, kkt)
    total, column, share, iterations, kkt = best
    weights_out = []
    hard = np.zeros(2, dtype=np.int64)
    class_sites = np.zeros(len(CLASSES), dtype=np.int64)
    for p, e in zip(profiles, eligible, strict=True):
        loss = np.zeros((len(p.sites), 2), dtype=np.float64)
        if np.any(e):
            components = class_weights(_component_table(p, e, column), share)
            loss[e] = components[:, 1:3]                    # the ALT-loss and REF-loss components
            class_sites += (np.add.reduceat(components, starts, axis=1) >= 0.5).sum(axis=0)
        hard += (loss >= RELEASE_POSTERIOR).sum(axis=0)
        weights_out.append(loss)
    class_shares = np.add.reduceat(share, starts)
    fit = SiteClasses(float(loss_grid[column]), tuple(float(x) for x in class_shares), float(total),
                      int(sum(int(e.sum()) for e in eligible)), int(hard.sum()), tuple(int(x) for x in class_sites),
                      iterations, tuple(float(x) for x in share), (int(hard[0]), int(hard[1])), kkt, bool(capped))
    return fit, weights_out


def site_rates(profiles: SiteProfiles, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sites int64[M], signed rates float64[M]) of one contig: the hard sites (a direction's normalized loss weight
    ``weight`` [S, 2] >= RELEASE_POSTERIOR, at least one scored cell) and their best rates of that direction on the
    evaluated grid, positive for ALT loss and negative for REF loss; every other site has m = 0."""
    scored = profiles.cells >= 1
    alt = (weight[:, 0] >= RELEASE_POSTERIOR) & scored
    ref = (weight[:, 1] >= RELEASE_POSTERIOR) & scored
    hard = alt | ref
    if not np.any(hard):
        return np.zeros(0, np.int64), np.zeros(0, np.float64)
    grid = profiles.loss_grid
    rates = np.where(alt, grid[np.argmax(profiles.alt_loss, axis=1)], -grid[np.argmax(profiles.ref_loss, axis=1)])
    return profiles.sites[hard].astype(np.int64), rates[hard].astype(np.float64)


def gated_site_classes(profile: SiteProfiles, fit: SiteClasses) -> tuple[np.ndarray, np.ndarray]:
    """(class_sites int64[M], class_weights float64[M, 1 + 2*Gc + Gm]) of one contig: the scored sites whose
    profile-mixture weight of the conversion class or the misfit class reaches RELEASE_POSTERIOR, and their
    renormalized component weights over [ordinary, ref_to_alt..., alt_to_ref..., misfit...] (keeping only ordinary
    plus whichever of conversion/misfit reached RELEASE_POSTERIOR at each site; allele loss is carried by site_rates
    and balance is excluded). Strictly equivariant under swapping REF and ALT."""
    g_conv = len(profile.conversion_grid)
    g_mis = len(profile.misfit_grid)
    width = 1 + 2 * g_conv + g_mis
    if not len(profile.sites) or not fit.component_shares:
        return np.zeros(0, dtype=np.int64), np.zeros((0, width), dtype=np.float64)
    eligible = profile.cells >= 1
    if not np.any(eligible):
        return np.zeros(0, dtype=np.int64), np.zeros((0, width), dtype=np.float64)
    loss_grid = np.asarray(profile.loss_grid, dtype=np.float64)
    if not len(loss_grid):
        raise InvariantError(f"fit hard_rate {fit.hard_rate} is not in profile loss_grid")
    column = int(np.argmin(np.abs(loss_grid - float(fit.hard_rate))))
    if abs(float(loss_grid[column]) - float(fit.hard_rate)) > 1e-12:
        raise InvariantError(f"fit hard_rate {fit.hard_rate} is not in profile loss_grid")
    share = np.asarray(fit.component_shares, dtype=np.float64)
    W = np.zeros((len(profile.sites), len(share)), dtype=np.float64)
    W[:, 0] = 1.0
    W[eligible] = class_weights(_component_table(profile, eligible, column), share)
    idx_r2a = 3
    idx_a2r = 3 + g_conv
    idx_mis = 3 + 2 * g_conv
    w_conv = (W[:, idx_r2a:idx_a2r] + W[:, idx_a2r:idx_mis]).sum(axis=1) if g_conv else np.zeros(len(profile.sites))
    w_mis = W[:, idx_mis : idx_mis + g_mis].sum(axis=1) if g_mis else np.zeros(len(profile.sites))
    use_conv = (w_conv >= RELEASE_POSTERIOR) & eligible
    use_mis = (w_mis >= RELEASE_POSTERIOR) & eligible
    active = use_conv | use_mis
    if not np.any(active):
        return np.zeros(0, dtype=np.int64), np.zeros((0, width), dtype=np.float64)
    idx = np.flatnonzero(active)
    out = np.zeros((len(idx), width), dtype=np.float64)
    out[:, 0] = W[idx, 0]
    if g_conv:
        conv_rows = use_conv[idx]
        out[conv_rows, 1 : 1 + 2 * g_conv] = W[idx[conv_rows], idx_r2a:idx_mis]
    if g_mis:
        mis_rows = use_mis[idx]
        out[mis_rows, 1 + 2 * g_conv :] = W[idx[mis_rows], idx_mis : idx_mis + g_mis]
    conv_sum = (out[:, 1 : 1 + g_conv] + out[:, 1 + g_conv : 1 + 2 * g_conv]).sum(axis=1) if g_conv else 0.0
    mis_sum = out[:, 1 + 2 * g_conv :].sum(axis=1) if g_mis else 0.0
    row_sum = out[:, 0] + conv_sum + mis_sum
    out /= row_sum[:, None]
    return profile.sites[idx].astype(np.int64), np.ascontiguousarray(out, dtype=np.float64)


_SITE_CLASS_SIGNATURES = ((
    types.Array(types.int32, 3, "C", readonly=True),
    types.Array(_F, 3, "C", readonly=True),
    types.Array(_F, 2, "C", readonly=True),
    types.Array(types.boolean, 1, "C", readonly=True),
    types.Array(_F, 1, "C", readonly=True),
    types.Array(_F, 1, "C", readonly=True),
    _F4,
    _F,
    types.Array(_F, 1, "C", readonly=True),
    types.Array(_F, 1, "C", readonly=True),
    types.Array(_F, 3, "C"),
),)


@kernel(overloads=_SITE_CLASS_SIGNATURES, cache=True, parallel=True, nogil=True)
def _site_class_likelihoods(counts, laws, weights, excluded, error, het, tables, inverse, conv_grid, mis_grid, out):
    """Exact posterior-marginalized likelihoods float64[N, M, 3] for sparse gated conversion/misfit sites on one
    shared log-weighted per-cell log scale over active (nonzero-weight) components only, preventing high-depth
    underflow. Strictly 0/1 (REF/ALT) swap equivariant.
    weights columns: [ordinary, ref_to_alt[0..Gc-1], alt_to_ref[0..Gc-1], misfit[0..Gm-1]].
    Excluded rows (e.g. QC-A corrected libraries) receive NaN so consumers keep their source likelihoods;
    zero-depth cells receive flat (1/3, 1/3, 1/3)."""
    n_samples, n_sites, _ = counts.shape
    g_conv = len(conv_grid)
    g_mis = len(mis_grid)
    idx_r2a = 1
    idx_a2r = 1 + g_conv
    idx_mis = 1 + 2 * g_conv

    for s in prange(n_sites):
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
                log_e = math.log(e)
                log_1me = math.log1p(-e)
                l0 = alt * log_e + ref * log_1me
                l1 = _het_log(tables, 0, n, h, inverse, alt, ref)
                l2 = ref * log_e + alt * log_1me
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
                        log_up = math.log(up)
                        log_1mup = math.log1p(-up)
                        log_down = math.log(down)
                        log_1mdown = math.log1p(-down)
                        t1 = -math.inf
                        t2 = -math.inf
                        if w1 > 0.0:
                            lc[i, 0] = alt * log_up + ref * log_1mup
                            lc[i, 1] = _het_log(tables, 1 + i, n, h + (1.0 - h) * rate, inverse, alt, ref)
                            lc[i, 2] = ref * log_down + alt * log_1mdown
                            t1 = log_wc[i] + max(max(lc[i, 0], lc[i, 2]), lc[i, 1])
                        if w2 > 0.0:
                            lc[g_conv + i, 0] = alt * log_down + ref * log_1mdown
                            lc[g_conv + i, 1] = _het_log(tables, 1 + g_conv + i, n, h * (1.0 - rate), inverse, alt, ref)
                            lc[g_conv + i, 2] = ref * log_up + alt * log_1mup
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

            sf = (f0 + f2) + f1
            if sf > 0.0:
                out[n, s, 0] = f0 / sf
                out[n, s, 1] = f1 / sf
                out[n, s, 2] = f2 / sf
            else:
                out[n, s, 0] = 1.0 / 3.0
                out[n, s, 1] = 1.0 / 3.0
                out[n, s, 2] = 1.0 / 3.0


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
) -> np.ndarray:
    """Exact posterior-marginalized likelihoods float64[N, M, 3] for the ``M`` sparse gated conversion/misfit sites.

    ``counts`` int32[N, M, 2] (REF, ALT); ``laws`` float64[N, M, 2] (latent cohort P(0), P(2));
    ``weights`` float64[M, 1 + 2*Gc + Gm] normalized component weights from ``gated_site_classes``
    ([ordinary, ref_to_alt..., alt_to_ref..., misfit...]); ``error`` and ``heterozygote`` float64[N] and ``inverse``
    from the deployed library read model; ``excluded_rows`` sample indices (or bool[N] mask) whose cells are skipped
    and filled with NaN (e.g. QC-A contamination-corrected rows). Zero-depth cells receive flat (1/3, 1/3, 1/3)."""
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
    means = np.vstack(
        [het[None, :]]
        + [(het + (1.0 - het) * c)[None, :] for c in conv]
        + [(het * (1.0 - c))[None, :] for c in conv]
    )
    depth = int(min(MISS_COUNT_TABLE_DEPTH, int(counts.sum(axis=2).max(initial=0))))
    tables = np.empty((means.shape[0], means.shape[1], 3, depth + 1), dtype=np.float64)
    _het_tables(np.ascontiguousarray(means), float(inverse), tables)
    out = np.empty((n_samples, n_sites, 3), dtype=np.float64)
    with bounded_team(n_sites):
        _site_class_likelihoods(
            readonly(counts, np.int32),
            readonly(laws, np.float64),
            readonly(weights, np.float64),
            readonly(excluded, np.bool_),
            readonly(err, np.float64),
            readonly(het, np.float64),
            tables,
            float(inverse),
            readonly(conv, np.float64),
            readonly(mis, np.float64),
            out,
        )
    return out
