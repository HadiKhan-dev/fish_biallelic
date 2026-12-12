"""One pilot block of the observation pilot: discovery's own strict fit, decoded under discovery's binned switching
model.

A pilot block is fitted by the real discovery block search (science.discovery.run.discover_block) at the strict rate.
Its founders (latent alleles, unknown allele -1) plus one unknown copy (allele unknown, its own latent row) define the
states of a sample: unordered pairs of rows. Under discovery's model a state costs, per observed site,

    -log[(1 - eps0) P + eps0 B] + lambda (number of unknown copies),

P the state's predictive likelihood (science.shared.emissions: an unknown allele is Bernoulli(1/2), two copies of one
row share it), B the cohort likelihood and lambda discovery's unknown-copy cost, and a change of state between
adjacent bins costs discovery's switch cost. decode_units takes each sample's Viterbi path and returns, per sample,
the log likelihood log[(1 - e) P + e B] summed over its cells of known states (no unknown copy) at every rate e of a
grid, and the count of those cells: one (sample, block) unit of the outlier-rate estimate
(science.observation.estimate).

Samples are decoded in parallel; a sample's path and sums do not depend on the others or on the thread count.
"""

from __future__ import annotations

from ..shared.observation import misread_unordered

import hashlib
import math

import numpy as np
from numba import prange, types

from ...core.kernels import kernel
from ..discovery.api import bin_layout, edge_penalties, hmm_bin_layout
from ..shared.emissions import pair_code, predictive_likelihood
from ..shared.parameters import PATH_DIVISOR

__all__ = ["pilot_block_indices", "decode_units"]


def pilot_block_indices(contig: str, n_blocks: int, count: int) -> np.ndarray:
    """int64[count] ascending: the ``count`` blocks of ``contig`` (of ``n_blocks``) with the smallest keyed hashes,
    a choice that depends only on the contig's name and the block indices."""
    count = min(int(count), int(n_blocks))
    keys = [hashlib.sha256(f"observation-pilot/{contig}/{index}".encode()).digest() for index in range(n_blocks)]
    chosen = sorted(range(n_blocks), key=lambda index: keys[index])[:count]
    return np.asarray(sorted(chosen), dtype=np.int64)


_B1 = types.Array(types.boolean, 2, "C", readonly=True)
_F3 = types.Array(types.float64, 3, "C", readonly=True)
_F2 = types.Array(types.float64, 2, "C", readonly=True)
_F1 = types.Array(types.float64, 1, "C", readonly=True)


@kernel(
    overloads=(
        (
            _F3, _F2, _B1, types.Array(types.int8, 2, "C", readonly=True),
            types.Array(types.int64, 1, "C", readonly=True), types.int64,
            types.float64, _F3, types.float64, _F1, types.float64, _F1,
            types.Array(types.float64, 2, "C"), types.Array(types.int64, 1, "C"),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _decode(
    likelihoods, background_likelihoods, observed, alleles, bin_edges, unknown_row,
    decode_rate, cohort, unknown_entry, switch_penalties, allele_misread, grid,
    unit_ll, unit_cells,
):
    n_samples, n_sites, _ = likelihoods.shape
    rows = alleles.shape[0]
    n_states = rows * (rows + 1) // 2
    n_bins = bin_edges.shape[0] - 1
    if n_bins <= 0 or n_sites <= 0:
        return
    first_row = np.empty(n_states, dtype=np.int64)
    second_row = np.empty(n_states, dtype=np.int64)
    unknown = np.empty(n_states, dtype=np.int64)
    state = 0
    for a in range(rows):
        for b in range(a, rows):
            first_row[state] = a
            second_row[state] = b
            unknown[state] = int(a == unknown_row) + int(b == unknown_row)
            state += 1
    for n in prange(n_samples):
        transformed = np.empty((n_sites, 3)) if allele_misread != 0.0 else np.empty((0, 3))
        for site in range(n_sites):
            if observed[n, site]:
                l0, l1, l2 = likelihoods[n, site]
                if allele_misread != 0.0:
                    transformed[site, 0], transformed[site, 1], transformed[site, 2] = misread_unordered(l0, l1, l2, allele_misread)
        retained = transformed if allele_misread != 0.0 else likelihoods[n]
        emission = np.zeros((n_states, n_bins))
        for st in range(n_states):
            a = first_row[st]
            b = second_row[st]
            same = a == b and a != unknown_row
            for k in range(n_bins):
                total = 0.0
                for site in range(bin_edges[k], bin_edges[k + 1]):
                    if not observed[n, site]:
                        continue
                    l0 = retained[site, 0]
                    l1 = retained[site, 1]
                    l2 = retained[site, 2]
                    background = background_likelihoods[n, site]
                    q0 = cohort[n, site, 0]
                    q2 = cohort[n, site, 1]
                    q1 = 1.0 - (q0 + q2)
                    if q1 < 0.0:
                        q1 = 0.0
                    if unknown[st] == 2:
                        # two unexplained copies: the genotype drawn from the cohort genotype law
                        p = (q0 * l0 + q2 * l2) + q1 * l1
                    elif unknown[st] == 1:
                        # one unexplained copy beside a fitted row: its allele drawn from the cohort (ALT with
                        # f = q2 + q1 / 2); an uncalled allele of the row keeps the shared Bernoulli(1/2) of an
                        # unknown founder allele
                        h = alleles[a if b == unknown_row else b, site]
                        half_q1 = 0.5 * q1
                        f_alt = q2 + half_q1
                        f_ref = q0 + half_q1
                        with_ref = f_ref * l0 + f_alt * l1
                        with_alt = f_ref * l1 + f_alt * l2
                        p = with_ref if h == 0 else (with_alt if h == 1 else 0.5 * (with_ref + with_alt))
                    else:
                        p = predictive_likelihood(l0, l1, l2, pair_code(alleles[a, site], alleles[b, site], same))
                    total += math.log((1.0 - decode_rate) * p + decode_rate * background)
                emission[st, k] = total
        # Viterbi with one per-edge switch cost between any two different states (ties keep the earlier state).
        # A state pays the unknown copy's prior odds against a row for each unknown copy it holds where it begins:
        # at the first bin, and at a change for each unknown copy beyond its source's (a continuing unknown copy
        # pays nothing again; sources grouped by their number of unknown copies, the earliest best state of a group).
        score = emission[:, 0].copy()
        for st in range(n_states):
            score[st] -= unknown_entry * unknown[st]
        back = np.zeros((n_bins, n_states), dtype=np.int64)
        group_best = np.empty(3, dtype=np.int64)
        group_score = np.empty(3)
        for k in range(1, n_bins):
            pen = switch_penalties[k - 1]
            group_best[:] = -1
            for st in range(n_states):
                g = unknown[st]
                if group_best[g] < 0 or score[st] > score[group_best[g]]:
                    group_best[g] = st
            for g in range(3):  # read before the scores of this bin overwrite them
                group_score[g] = score[group_best[g]] if group_best[g] >= 0 else -np.inf
            for st in range(n_states):
                enter = -np.inf
                source = 0
                for g in range(3):
                    src = group_best[g]
                    if src < 0:
                        continue
                    extra = unknown[st] - g
                    value = group_score[g] - pen - unknown_entry * (extra if extra > 0 else 0)
                    if value > enter or (value == enter and src < source):
                        enter = value
                        source = src
                if score[st] >= enter:
                    back[k, st] = st
                    score[st] = score[st] + emission[st, k]
                else:
                    back[k, st] = source
                    score[st] = enter + emission[st, k]
        path = np.empty(n_bins, dtype=np.int64)
        last = 0
        for st in range(1, n_states):
            if score[st] > score[last]:
                last = st
        path[n_bins - 1] = last
        for k in range(n_bins - 1, 0, -1):
            path[k - 1] = back[k, path[k]]
        cells = 0
        for k in range(n_bins):
            st = path[k]
            if unknown[st] != 0:
                continue
            a = first_row[st]
            b = second_row[st]
            same = a == b and a != unknown_row
            for site in range(bin_edges[k], bin_edges[k + 1]):
                if not observed[n, site]:
                    continue
                l0 = retained[site, 0]
                l1 = retained[site, 1]
                l2 = retained[site, 2]
                p = predictive_likelihood(l0, l1, l2, pair_code(alleles[a, site], alleles[b, site], same))
                background = background_likelihoods[n, site]
                cells += 1
                for g in range(grid.shape[0]):
                    unit_ll[n, g] += math.log((1.0 - grid[g]) * p + grid[g] * background)
        unit_cells[n] = cells


def decode_units(
    likelihoods: np.ndarray,
    background: np.ndarray,
    observed: np.ndarray,
    latent: np.ndarray,
    *,
    snps_per_bin: int | None = None,
    cohort: np.ndarray,
    switch_penalty: float | None = None,
    intervals: np.ndarray | None = None,
    max_bin_morgans: float = 0.00025,
    unknown_entry: float = 0.0,
    decode_rate: float,
    allele_misread: float = 0.0,
    grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(unit log likelihoods float64[N, G], unit cells int64[N]) of one pilot block (module docstring).
    ``likelihoods`` float64[N, L, 3] normalised genotype likelihoods at the block's kept sites, ``background`` float64[N, L]
    their leave-one-out redraw likelihoods, ``cohort`` float64[N, L, 2] the cells' leave-one-out cohort homozygote
    shares (q0, q2: the unexplained copy's law, science.shared.misfit), ``observed`` bool[N, L] the cells the paths read and score, ``latent``
    int8[K, L] the fitted founders' alleles (-1 unknown).

    When ``intervals`` (float64[max(0, L - 1)] Morgans between adjacent kept sites) is supplied, bins follow
    discovery's Option 4B Morgan HMM layout (``hmm_bin_layout`` at ``max_bin_morgans``) and adjacent bins pay exact
    per-edge copying-process switch costs without discovery's path divisor (``edge_penalties / PATH_DIVISOR``).
    When ``intervals`` is omitted (unit fixtures without a map), falls back to fixed-width ``bin_layout`` bins and
    scalar ``switch_penalty``.
    """
    n = likelihoods.shape[0]
    n_sites = likelihoods.shape[1]
    unit_ll = np.zeros((n, len(grid)), dtype=np.float64)
    unit_cells = np.zeros(n, dtype=np.int64)
    if n_sites == 0:
        return unit_ll, unit_cells
    if intervals is not None:
        iv = np.ascontiguousarray(intervals, dtype=np.float64)
        expected_len = max(0, n_sites - 1)
        if iv.ndim != 1 or len(iv) != expected_len:
            raise ValueError(f"intervals must have shape ({expected_len},); got {iv.shape}")
        morgans = np.zeros(n_sites, dtype=np.float64)
        if n_sites > 1:
            morgans[1:] = np.cumsum(np.maximum(iv, 0.0))
        bin_starts, bin_stops = hmm_bin_layout(morgans, float(max_bin_morgans))
        edges = np.empty(len(bin_starts) + 1, dtype=np.int64)
        edges[0] = 0
        edges[1:] = bin_stops
        penalties = np.ascontiguousarray(
            edge_penalties(morgans, bin_starts, bin_stops, int(latent.shape[0])) / PATH_DIVISOR,
            dtype=np.float64,
        )
    else:
        if snps_per_bin is None or switch_penalty is None:
            raise ValueError("snps_per_bin and switch_penalty are required when intervals is omitted")
        width, n_bins = bin_layout(n_sites, int(snps_per_bin))
        edges = np.minimum(np.arange(n_bins + 1, dtype=np.int64) * width, n_sites)
        penalties = np.full(max(0, n_bins - 1), float(switch_penalty), dtype=np.float64)
    rows = np.full((latent.shape[0] + 1, n_sites), -1, dtype=np.int8)
    rows[:-1] = latent

    def frozen(array, dtype):
        out = np.ascontiguousarray(array, dtype=dtype)
        out = out.copy() if out.flags.writeable else out
        out.flags.writeable = False
        return out

    _decode(
        frozen(likelihoods, np.float64), frozen(background, np.float64), frozen(observed, np.bool_),
        frozen(rows, np.int8), frozen(edges, np.int64), int(latent.shape[0]),
        float(decode_rate), frozen(cohort, np.float64), float(unknown_entry),
        frozen(penalties, np.float64),
        float(allele_misread),
        frozen(grid, np.float64), unit_ll, unit_cells,
    )
    return unit_ll, unit_cells
