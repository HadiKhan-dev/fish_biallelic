"""Painting emissions and design effect reused by family phase.

Parallel loops own independent sample/pair cells; the caller supplies the thread
team through the runtime. Site sums retain ascending order inside whole bins.
"""

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Any, Protocol, cast

import numpy as np
from numba import prange

from ...contracts.likelihoods import gather_likelihoods, readonly
from ...contracts.painting import state_alt_probabilities
from ...core.digest import array_digest
from ...core.kernels import bounded_team, kernel, overload_table, ro_view
from ..shared.cohort import gather_laws
from ..shared.observation import background_likelihoods, mix_likelihoods
from .parameters import (
    EMISSION_RESCALE_BELOW,
    INFORMATIVE_SPREAD,
    NOMINAL_WINDOW_SITES,
    SHORT_READ_CARRY_REF_BP,
    PaintingParameters,
)

# Supported lazy kernel signatures.
_WIN_RW = "f64[3], b[2], f64[2], f64[1]"
_WIN_RO = "f64[3]:ro, b[2]:ro, f64[2]:ro, f64[1]:ro"
_OVERLOADS = overload_table(
    {
        "_informative_sites_kernel": "f64[3]:ro, b[2]:ro",
        "_gather_kernel_impl": "f64[3]:ro, b[2]:ro, i64[1]:ro",
        "_emission_task": (
            f"i64, {_WIN_RO}, i64[1]:ro*2, f64[1], b[1], u8[2], i64[2]*2, i64[1]*3, f64*2, f64[3]"
        ),
        "_emission_kernel_impl": f"{_WIN_RO}, i64[1]:ro*2, f64",
        "pack_emissions": "f64[3]*2, i64*2",
        "_unpack_emissions_kernel": "f64[3]:ro, i64",
        # The score helper is inlined into both emission kernels; RW stays for direct Python reference tests.
        "_pair_bin_score": (
            f"{_WIN_RW}, i64*7, f64*2",
            f"{_WIN_RO}, i64*7, f64*2",
        ),
        "_eval_site_laws": "f64*5, b, f64, f64[1]",
        "_build_bin_reps": "u8[2], b[1], i64*3, i64[1]*2",
        "_code_site_alleles": "f64[2]:ro, i64*2, u8[1]",
        "_init_law_tables": "i64[1]*2",
        "_accumulate_compact_bin": (
            "f64[3]:ro, b[2]:ro, f64[1]:ro, f64[1], b[1], u8[2], i64[1]*4, i64*8, f64*3, f64[3]"
        ),
        "_tempered_task": (
            f"i64, {_WIN_RO}, i64[1]:ro*3, i64*5, f64[2], f64[1], b[1], u8[2], i64[2]*2, i64[1]*3, f64*2, f64[3]"
        ),
        # tempered_into passes every input as a read-only view and the batch's outputs writable.
        "_tempered_into": f"{_WIN_RO}, i64[1]:ro*5, i64*5, f64*2, f64[3], b[2]*2, i64",
        "_window_read_de_symmetric": "i64[1], b[2], i64[1]*3, f64[1]",
    }
)


@kernel(overloads=_OVERLOADS["_informative_sites_kernel"], cache=True, parallel=True, nogil=True)
def _informative_sites_kernel(likelihoods, observed):
    """bool[N, L]: observed and max - min of the normalised GL row > 16 eps."""
    n_samples, n_sites, _ = likelihoods.shape
    result = np.empty((n_samples, n_sites), dtype=np.bool_)
    for row in prange(n_samples * n_sites):
        sample, site = row // n_sites, row % n_sites
        a = likelihoods[sample, site, 0]
        b = likelihoods[sample, site, 1]
        c = likelihoods[sample, site, 2]
        result[sample, site] = observed[sample, site] and max(a, b, c) - min(a, b, c) > INFORMATIVE_SPREAD
    return result


def informative_sites(likelihoods, observed):
    """bool[N, L]: observed and max - min of the normalised GL row > 16 eps."""
    return _informative_sites_kernel(ro_view(likelihoods), ro_view(observed))


@kernel(overloads=_OVERLOADS["_gather_kernel_impl"], cache=True, parallel=True, nogil=True)
def _gather_kernel_impl(likelihoods, observed, sites):
    n_samples = likelihoods.shape[0]
    values = np.empty((n_samples, len(sites), 3), dtype=np.float64)
    flags = np.empty((n_samples, len(sites)), dtype=np.bool_)
    for sample in prange(n_samples):
        for site in range(len(sites)):
            source = sites[site]
            values[sample, site, 0] = likelihoods[sample, source, 0]
            values[sample, site, 1] = likelihoods[sample, source, 1]
            values[sample, site, 2] = likelihoods[sample, source, 2]
            flags[sample, site] = observed[sample, source]
    return values, flags


def _gather_kernel(likelihoods, observed, sites):
    return _gather_kernel_impl(ro_view(likelihoods), ro_view(observed), ro_view(sites))


def window_bin_starts(window_index: np.ndarray) -> np.ndarray:
    """int64[W]: first fine-bin index of each contiguous reference window in ``window_index``."""
    w_idx = np.asarray(window_index, dtype=np.int64)
    if w_idx.ndim != 1:
        raise ValueError(f"window_index must be 1D; got shape {w_idx.shape}")
    if len(w_idx) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(w_idx) > 1 and np.any(w_idx[1:] < w_idx[:-1]):
        raise ValueError("window_index must be non-decreasing")
    return np.r_[0, np.flatnonzero(w_idx[1:] != w_idx[:-1]) + 1].astype(np.int64)


def _window_extra_sites(bin_counts: np.ndarray, window_index: np.ndarray) -> np.ndarray:
    """int64[N, B]: max(n_w - 1, 0) where n_w is the sample's informative-site count summed across each fine bin's
    parent reference window (``window_index`` non-decreasing int64[B])."""
    n_bins = bin_counts.shape[1]
    if n_bins == 0:
        return np.zeros((bin_counts.shape[0], 0), dtype=np.int64)
    w_idx = np.asarray(window_index, dtype=np.int64)
    if w_idx.ndim != 1 or len(w_idx) != n_bins:
        raise ValueError(f"window_index must have shape ({n_bins},); got {w_idx.shape}")
    w_starts = window_bin_starts(w_idx)
    w_counts = np.add.reduceat(bin_counts, w_starts, axis=1)
    lengths = np.diff(np.r_[w_starts, n_bins])
    local_w = np.repeat(np.arange(len(w_starts), dtype=np.int64), lengths)
    return np.maximum(w_counts[:, local_w] - 1, 0)


def window_design_effect(bin_counts: np.ndarray, window_index: np.ndarray, correlation: float) -> np.ndarray:
    """float64[N, B]: 1 + max(n_w - 1, 0) * correlation from per-bin informative counts ``bin_counts`` int64[N, B]
    and parent window indices ``window_index`` int64[B]."""
    if bin_counts.shape[1] == 0:
        return np.ones((bin_counts.shape[0], 0), dtype=np.float64)
    extra = _window_extra_sites(bin_counts, window_index)
    return 1.0 + extra * float(correlation)


@kernel(overloads=_OVERLOADS["_window_read_de_symmetric"], cache=True, parallel=True, nogil=True)
def _window_read_de_symmetric(positions, informative, bin_starts, bin_stops, window_index, carry_bp):
    """Exact O(n_w) read-sharing Kish design effect D_read(s, b) per sample and bin, averaged forward + backward
    for exact floating-point contig-reversal symmetry:
        D_read(s, w) = (1 / n_w) sum_{i,j in w, inf} exp(-|x_i - x_j| / carry_bp).
    Returns float64[N, B] in [1.0, max(n_w, 1)]. Exact 1.0 when carry_bp <= 0, non-finite, or n_w <= 1.
    """
    n_samples = informative.shape[0]
    n_bins = len(bin_starts)
    out = np.ones((n_samples, n_bins), dtype=np.float64)
    if n_samples == 0 or n_bins == 0:
        return out
    n_wins = 1
    for b in range(1, n_bins):
        if window_index[b] != window_index[b - 1]:
            n_wins += 1
    w_b0 = np.empty(n_wins, dtype=np.int64)
    w_b1 = np.empty(n_wins, dtype=np.int64)
    w_b0[0] = 0
    wi = 0
    for b in range(1, n_bins):
        if window_index[b] != window_index[b - 1]:
            w_b1[wi] = b
            wi += 1
            w_b0[wi] = b
    w_b1[n_wins - 1] = n_bins

    for s in prange(n_samples):
        cb = carry_bp[s]
        if not (cb > 0.0) or not math.isfinite(cb):
            continue
        inv_c = 1.0 / cb
        for w in range(n_wins):
            b0 = w_b0[w]
            b1 = w_b1[w]
            cnt = 0
            acc_fwd = 0.0
            sum_fwd = 0.0
            prev_pos = np.int64(0)
            for b in range(b0, b1):
                for t in range(bin_starts[b], bin_stops[b]):
                    if informative[s, t]:
                        pos = positions[t]
                        if cnt > 0:
                            dx = float(pos - prev_pos)
                            if dx < 0.0:
                                dx = -dx
                            decay = math.exp(-dx * inv_c)
                            acc_fwd = decay * (acc_fwd + 1.0)
                            sum_fwd += acc_fwd
                        prev_pos = pos
                        cnt += 1
            if cnt > 1:
                acc_bwd = 0.0
                sum_bwd = 0.0
                seen_any = False
                next_pos = np.int64(0)
                for b in range(b1 - 1, b0 - 1, -1):
                    for t in range(bin_stops[b] - 1, bin_starts[b] - 1, -1):
                        if informative[s, t]:
                            pos = positions[t]
                            if seen_any:
                                dx = float(next_pos - pos)
                                if dx < 0.0:
                                    dx = -dx
                                decay = math.exp(-dx * inv_c)
                                acc_bwd = decay * (acc_bwd + 1.0)
                                sum_bwd += acc_bwd
                            next_pos = pos
                            seen_any = True
                d_read = 1.0 + (sum_fwd + sum_bwd) / float(cnt)
            else:
                d_read = 1.0
            for b in range(b0, b1):
                out[s, b] = d_read
    return out


def window_read_de_symmetric(
    positions: np.ndarray,
    informative: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray,
    window_index: np.ndarray,
    carry_bp: np.ndarray,
) -> np.ndarray:
    """float64[N, B]: exact O(n_w) forward+backward-averaged exponential read-sharing Kish design effect."""
    with bounded_team(informative.shape[0]):
        return _window_read_de_symmetric(
            np.require(positions, dtype=np.int64, requirements=("C", "W")),
            np.require(informative, dtype=np.bool_, requirements=("C", "W")),
            np.require(bin_starts, dtype=np.int64, requirements=("C", "W")),
            np.require(bin_stops, dtype=np.int64, requirements=("C", "W")),
            np.require(window_index, dtype=np.int64, requirements=("C", "W")),
            np.require(carry_bp, dtype=np.float64, requirements=("C", "W")),
        )


def sharing_weight(carry_bp: np.ndarray) -> np.ndarray:
    """Survival across the reference gap, including the zero-carry limit."""
    exponent = np.full(carry_bp.shape, np.inf)
    np.divide(SHORT_READ_CARRY_REF_BP, carry_bp, out=exponent, where=(carry_bp > 0) & np.isfinite(carry_bp))
    return np.exp(-exponent)


@dataclass(frozen=True)
class WindowDesign:
    """Per sample and fine bin, using the observations of the entire parent reference window."""

    size: np.ndarray
    effective: np.ndarray
    weight: np.ndarray

    def divisor(self, correlation: float) -> np.ndarray:
        ordinary = 1.0 + (self.size - 1.0) * correlation
        residual = 1.0 + (self.effective - 1.0) * correlation
        floor = math.sqrt(1.0 + (NOMINAL_WINDOW_SITES - 1) * correlation)
        target = np.minimum(ordinary, np.maximum(residual, floor))
        return ordinary + self.weight[:, None] * (target - ordinary)


def window_design(positions, informative, starts, stops, window_index, carry_bp):
    counts = _bin_informative_counts(informative, starts, stops)
    size = 1.0 + _window_extra_sites(counts, window_index)
    dispersion = window_read_de_symmetric(positions, informative, starts, stops, window_index, carry_bp)
    effective = np.maximum(1.0, size / np.maximum(dispersion, 1.0))
    return WindowDesign(size, effective, sharing_weight(carry_bp))


def read_design_effect(
    positions: np.ndarray,
    informative: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray | None,
    window_index: np.ndarray,
    correlation: float,
    carry_bp: np.ndarray | None,
) -> np.ndarray:
    """Shared residual design effect for painting and family phase, including zero carry."""
    n_samples, n_sites = informative.shape
    starts = np.asarray(bin_starts, dtype=np.int64)
    if n_samples == 0 or len(starts) == 0 or correlation == 0.0:
        return np.ones((n_samples, len(starts)), dtype=np.float64)
    stops = np.r_[starts[1:], n_sites] if bin_stops is None else np.asarray(bin_stops, dtype=np.int64)
    if carry_bp is None:
        return window_design_effect(_bin_informative_counts(informative, starts, stops), window_index, correlation)
    carry = np.asarray(carry_bp, dtype=np.float64)
    if carry.ndim == 0:
        carry = np.broadcast_to(carry, (n_samples,))
    elif carry.shape != (n_samples,):
        raise ValueError(f"carry_bp must have shape ({n_samples},); got {carry.shape}")
    return window_design(positions, informative, starts, stops, window_index, carry).divisor(correlation)


def _bin_informative_counts(
    informative: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray | None = None,
) -> np.ndarray:
    """int64[N, B]: exact informative-site counts per bin via prefix sums (handles empty bins and gaps)."""
    starts = np.asarray(bin_starts, dtype=np.int64)
    n_samples, n_sites = informative.shape
    if len(starts) == 0:
        return np.zeros((n_samples, 0), dtype=np.int64)
    if bin_stops is None:
        stops = np.empty_like(starts)
        if len(starts) > 1:
            stops[:-1] = starts[1:]
        stops[-1] = n_sites
    else:
        stops = np.asarray(bin_stops, dtype=np.int64)
    csum = np.zeros((n_samples, n_sites + 1), dtype=np.int64)
    np.cumsum(informative, axis=1, dtype=np.int64, out=csum[:, 1:])
    return csum[:, stops] - csum[:, starts]


class SharedEmissions:
    """An EmissionBuilder that serves every evidence strength from one build per request.

    The kernel divides each bin's (or part's) summed site logs by its reference window's design effect
    1 + (n - 1) r as its last operation, so a build at r = 0 holds the sums themselves and the emissions at any r are
    those sums divided by the same design effect: the same values, bit for bit, as a direct build at r. Requests are
    matched on the sample range, the label alleles, background frequency, log floor, sites, bin, window and part layout
    and the outlier rate; the evidence source (likelihoods, observed flags) must be the one this instance was made for.
    ``max_bytes`` bounds the combined kept entries (``sums``, ``flags``, ``informative``, ``extra``) and the
    read-only input-array digest memo (``_ro_digest``); ``_ro_digest`` entries are evicted LRU-first when storing into
    ``kept``, a request that does not fit is built directly at its own strength, and nothing is cached when
    ``max_bytes <= 0``.
    """

    def __init__(self, builder: "EmissionBuilder", max_bytes: int) -> None:
        self.builder = builder
        self.max_bytes = int(max_bytes)
        self.remaining = int(max_bytes)
        self.kept: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._ro_digest: OrderedDict[str, tuple[np.ndarray, str]] = OrderedDict()
        self._ro_digest_bytes = 0
        self.builds = 0
        self.served = 0

    def _evict_ro_digest_to(self, limit: int) -> None:
        while self._ro_digest and self._ro_digest_bytes > limit:
            _, (old_arr, _) = self._ro_digest.popitem(last=False)
            self._ro_digest_bytes -= int(old_arr.nbytes)

    def _digest(self, slot: str, arr: np.ndarray) -> str:
        # Memoize only owned read-only arrays (no mutable base view) so in-place mutations can never cause stale hits.
        if not arr.flags.writeable and arr.base is None:
            prev = self._ro_digest.get(slot)
            if prev is not None and prev[0] is arr:
                self._ro_digest.move_to_end(slot)
                return prev[1]
            sig = array_digest(arr)
            if prev is not None:
                self._ro_digest.pop(slot)
                self._ro_digest_bytes -= int(prev[0].nbytes)
            nbytes = int(arr.nbytes)
            budget = self.remaining
            if self.max_bytes > 0 and budget > 0 and nbytes <= budget:
                self._evict_ro_digest_to(budget - nbytes)
                self._ro_digest[slot] = (arr, sig)
                self._ro_digest_bytes += nbytes
            return sig
        return array_digest(arr)

    def __call__(self, likelihoods, observed, sites, samples, alt_probability, background_frequency, bin_starts,
                 bin_stops, config, *, robustness_epsilon, site_correlation, parts=None, columns=None,
                 window_index=None):
        # ``columns``: a resident copy's contig columns (contig_columns), forwarded to the builder; a sample range is
        # always built from the same source, so the range in the key identifies it.
        source_columns = {} if columns is None else {"columns": columns}
        w_idx = (
            np.arange(len(bin_starts), dtype=np.int64)
            if window_index is None
            else np.asarray(window_index, dtype=np.int64)
        )
        key: tuple | None = None
        cached = None
        if self.kept or self.remaining > 0:
            sample_key = (samples.start, samples.stop, samples.step)
            log_floor = float(config.emission_log_floor) + 0.0
            alt_arr = np.asarray(alt_probability, dtype=np.float64)
            bg_arr = np.asarray(background_frequency, dtype=np.float64)
            sites_arr = np.asarray(sites, dtype=np.int64)
            starts_arr = np.asarray(bin_starts, dtype=np.int64)
            stops_arr = np.asarray(bin_stops, dtype=np.int64)
            parts_key = None
            if parts is not None:
                parts_digests = []
                for idx, part in enumerate(parts):
                    p_arr = np.asarray(part)
                    p_canon = (
                        np.asarray(p_arr, dtype=np.int64)
                        if np.issubdtype(p_arr.dtype, np.integer)
                        else np.asarray(p_arr, dtype=np.float64)
                    )
                    parts_digests.append(self._digest(f"part{idx}", p_canon))
                parts_key = tuple(parts_digests)
            key = (
                sample_key,
                float(robustness_epsilon) + 0.0,
                log_floor,
                self._digest("alt", alt_arr),
                self._digest("bg", bg_arr),
                self._digest("sites", sites_arr),
                self._digest("starts", starts_arr),
                self._digest("stops", stops_arr),
                self._digest("widx", w_idx),
                parts_key,
            )
            cached = self.kept.get(key)
        if cached is not None:
            sums, flags, informative, extra = cached
        else:
            sums, flags, informative = self.builder(
                likelihoods, observed, sites, samples, alt_probability, background_frequency, bin_starts, bin_stops,
                config, robustness_epsilon=robustness_epsilon, site_correlation=0.0, parts=parts,
                window_index=w_idx, **source_columns,
            )
            self.builds += 1
            if len(bin_starts):
                counts = _bin_informative_counts(informative, bin_starts, bin_stops)
                extra = _window_extra_sites(counts, w_idx)
            else:
                extra = np.zeros((informative.shape[0], 0), dtype=np.int64)
            if parts is not None:
                extra = extra[:, np.asarray(parts[2], dtype=np.int64)]
            entry_bytes = int(sums.nbytes + flags.nbytes + informative.nbytes + extra.nbytes)
            if key is not None and self.max_bytes > 0 and entry_bytes <= self.remaining:
                new_remaining = self.remaining - entry_bytes
                self._evict_ro_digest_to(new_remaining)
                if new_remaining == 0:
                    self._ro_digest.clear()
                    self._ro_digest_bytes = 0
                self.remaining = new_remaining
                self.kept[key] = (sums, flags, informative, extra)
            elif not self.kept and entry_bytes > self.max_bytes:
                self._ro_digest.clear()
                self._ro_digest_bytes = 0
        self.served += 1
        design = 1.0 + extra * float(site_correlation)
        return sums / design[:, None, :], flags, informative


def confidence_scale(
    informative: np.ndarray,
    bin_starts: np.ndarray,
    path_correlation: float,
    confidence_correlation: float,
    window_index: np.ndarray,
    *,
    bin_stops: np.ndarray | None = None,
) -> np.ndarray:
    """float64[N, B]: (1 + (n - 1) r_path) / (1 + (n - 1) r_confidence), n the sample's informative sites of the
    bin's reference window (``informative`` bool[N, L_s] over the component's selected sites, ``window_index``
    int64[B] assigning each fine bin to its parent reference window). Bin log emissions tempered at the path strength
    times this factor are the emissions tempered at the confidence strength: the site floor is applied before
    tempering, so the ratio is exact up to rounding."""
    starts = np.asarray(bin_starts, dtype=np.int64)
    if len(starts) == 0:
        return np.ones((informative.shape[0], 0), dtype=np.float64)
    counts = _bin_informative_counts(informative, starts, bin_stops)
    extra = _window_extra_sites(counts, window_index)
    return (1.0 + extra * float(path_correlation)) / (1.0 + extra * float(confidence_correlation))


def design_effect(
    likelihoods: np.ndarray,
    observed: np.ndarray,
    bin_starts: np.ndarray,
    correlation: float,
    window_index: np.ndarray,
    *,
    bin_stops: np.ndarray | None = None,
) -> np.ndarray:
    """float64[N, B]: 1 + (n - 1) r for the n informative sites (informative_sites) of each sample in each reference
    window (1 when n <= 1), r = ``correlation``; ``likelihoods``/``observed`` are gathered at the component's selected
    sites, ``bin_starts`` are the bins' first selected sites, and ``window_index`` int64[B] maps each fine bin to its
    parent reference window. The variance inflation of a sum of n equal-variance terms with common correlation r
    (Kish's design effect), used as a tuned working weight of a bin's log emission: under that assumption the bin
    counts as n / (1 + (n - 1) r) variance-equivalent sites. Not an estimated dependence correction; the weight tends
    to 1 as n -> 1, and a bin without informative sites has 1."""
    starts = np.asarray(bin_starts, dtype=np.int64)
    if len(starts) == 0:
        return np.ones((likelihoods.shape[0], 0), dtype=np.float64)
    counts = _bin_informative_counts(informative_sites(likelihoods, observed), starts, bin_stops)
    return window_design_effect(counts, window_index, correlation)


def gather_sites(
    likelihoods: Any, observed: Any, sites: np.ndarray, samples: slice = slice(None)
) -> tuple[np.ndarray, np.ndarray]:
    """C-contiguous float64[n, len(sites), 3] GL rows and bool[n, len(sites)] flags of ``samples``.

    ``sites`` are strictly increasing evidence site indices, gathered in parallel over the samples (a consecutive run
    of another source's layout or type is copied as one slice).
    """
    sites = np.asarray(sites, dtype=np.int64)
    if not isinstance(likelihoods, np.ndarray) or not isinstance(observed, np.ndarray):
        values = gather_likelihoods(likelihoods, sites, samples)
        flags = (
            np.ascontiguousarray(observed[samples][:, sites], dtype=np.bool_)
            if isinstance(observed, np.ndarray)
            else observed.gather(samples, sites)
        )
        return values, flags
    lik_s = likelihoods[samples]
    obs_s = observed[samples]
    gathered = (
        lik_s.dtype == np.float64
        and obs_s.dtype == np.bool_
        and lik_s.flags.c_contiguous
        and obs_s.flags.c_contiguous
    )
    if len(sites) == 0 or not gathered:
        if len(sites) == 0:
            window = slice(0, 0)
            return (
                np.ascontiguousarray(lik_s[:, window], dtype=np.float64),
                np.ascontiguousarray(obs_s[:, window], dtype=np.bool_),
            )
        if int(sites[-1]) - int(sites[0]) + 1 == len(sites) and (
            len(sites) == 1 or bool(np.all(sites[1:] > sites[:-1]))
        ):
            window = slice(int(sites[0]), int(sites[-1]) + 1)
            return (
                np.ascontiguousarray(lik_s[:, window], dtype=np.float64),
                np.ascontiguousarray(obs_s[:, window], dtype=np.bool_),
            )
        return (
            np.ascontiguousarray(lik_s[:, sites], dtype=np.float64),
            np.ascontiguousarray(obs_s[:, sites], dtype=np.bool_),
        )
    # a consecutive run of a C-contiguous float64 source too: the parallel gather copies it over the samples
    return _gather_kernel(lik_s, obs_s, np.require(sites, dtype=np.int64, requirements=("C", "W")))


@kernel(overloads=_OVERLOADS["_pair_bin_score"], cache=True, inline="always", nogil=True)
def _pair_bin_score(
    likelihoods,
    observed,
    alt_probability,
    background_frequency,
    sample,
    first,
    second,
    n_classes,
    start,
    stop,
    site_offset,
    floor_probability,
    uniform_log,
):
    """The binned log emission of states (first, second) for one sample over sites [start, stop) of ``likelihoods`` /
    ``observed`` (site s of these reads ALT probabilities and background frequencies at s + ``site_offset``)."""
    logs = 0.0
    product = 1.0
    count = 0
    for site in range(start, stop):
        if not observed[sample, site]:
            continue
        column = site + site_offset
        first_q = background_frequency[column] if first == n_classes else alt_probability[first, column]
        second_q = background_frequency[column] if second == n_classes else alt_probability[second, column]
        if first == second and first < n_classes:
            # Two homologues of one class share one latent allele.
            p0 = 1.0 - first_q
            p1 = 0.0
            p2 = first_q
        else:
            p0 = (1.0 - first_q) * (1.0 - second_q)
            p2 = first_q * second_q
            p1 = 1.0 - p0 - p2
        likelihood = (
            likelihoods[sample, site, 0] * p0 + likelihoods[sample, site, 1] * p1 + likelihoods[sample, site, 2] * p2
        )
        # The likelihoods are the caller's mixed likelihoods (the run's outlier rate against the cohort law,
        # science.shared.observation): the outlier mixture is already in them.
        probability = likelihood
        if probability < floor_probability:  # also p <= 0; NaN propagates
            probability = floor_probability
        count += 1
        if probability < EMISSION_RESCALE_BELOW:
            logs += math.log(probability)  # only under a floor below log(EMISSION_RESCALE_BELOW)
            continue
        product *= probability
        if product < EMISSION_RESCALE_BELOW:
            logs += math.log(product)
            product = 1.0
    return logs + math.log(product) - count * uniform_log


@kernel(overloads=_OVERLOADS["_eval_site_laws"], cache=True, inline="always", nogil=True)
def _eval_site_laws(l0, l1, l2, bg, fq, has_fill, floor_probability, law_log):
    """Evaluate the 6 (or 11 with a single fractional fill allele) distinct clamped log site laws."""
    if math.isnan(l0) or math.isnan(l1) or math.isnan(l2):
        # Match _pair_bin_score's IEEE-754 dot product (l0*p0 + l1*p1 + l2*p2): any NaN GL propagates to all laws.
        limit = 11 if has_fill else 6
        for idx in range(limit):
            law_log[idx] = math.nan
        return
    p = l0
    if p < floor_probability:
        p = floor_probability
    law_log[0] = math.log(p)
    p = l2
    if p < floor_probability:
        p = floor_probability
    law_log[1] = math.log(p)
    p = l1
    if p < floor_probability:
        p = floor_probability
    law_log[2] = math.log(p)
    om_bg = 1.0 - bg
    p = l0 * om_bg + l1 * (1.0 - om_bg)
    if p < floor_probability:
        p = floor_probability
    law_log[3] = math.log(p)
    p = l1 * om_bg + l2 * bg
    if p < floor_probability:
        p = floor_probability
    law_log[4] = math.log(p)
    p0 = om_bg * om_bg
    p2 = bg * bg
    p1 = 1.0 - p0 - p2
    p = l0 * p0 + l1 * p1 + l2 * p2
    if p < floor_probability:
        p = floor_probability
    law_log[5] = math.log(p)
    if has_fill:
        om_fq = 1.0 - fq
        p = l0 * om_fq + l2 * fq
        if p < floor_probability:
            p = floor_probability
        law_log[6] = math.log(p)
        fp0 = om_fq * om_fq
        fp2 = fq * fq
        fp1 = 1.0 - fp0 - fp2
        p = l0 * fp0 + l1 * fp1 + l2 * fp2
        if p < floor_probability:
            p = floor_probability
        law_log[7] = math.log(p)
        p = l0 * om_fq + l1 * (1.0 - om_fq)
        if p < floor_probability:
            p = floor_probability
        law_log[8] = math.log(p)
        p = l1 * om_fq + l2 * fq
        if p < floor_probability:
            p = floor_probability
        law_log[9] = math.log(p)
        bp0 = om_fq * om_bg
        bp2 = fq * bg
        bp1 = 1.0 - bp0 - bp2
        p = l0 * bp0 + l1 * bp1 + l2 * bp2
        if p < floor_probability:
            p = floor_probability
        law_log[10] = math.log(p)


@kernel(overloads=_OVERLOADS["_build_bin_reps"], cache=True, inline="always", nogil=True)
def _build_bin_reps(codes, site_compact, s_start, s_stop, n_classes, class_rep, rep_class):
    """Verify bin compactness and collapse classes with identical allele codes over [s_start, s_stop).

    Returns n_rep_total (BACKGROUND last), or 0 when any site in the bin has >1 distinct fractional allele or NaN.
    """
    for s in range(s_start, s_stop):
        if not site_compact[s]:
            return np.int64(0)
    n_rep = np.int64(0)
    for c in range(n_classes):
        found = np.int64(-1)
        for r in range(n_rep):
            rc = rep_class[r]
            same = True
            for s in range(s_start, s_stop):
                if codes[s, c] != codes[s, rc]:
                    same = False
                    break
            if same:
                found = r
                break
        if found >= 0:
            class_rep[c] = found
        else:
            class_rep[c] = n_rep
            rep_class[n_rep] = c
            n_rep += 1
    class_rep[n_classes] = n_rep
    rep_class[n_rep] = n_classes
    return n_rep + 1


@kernel(overloads=_OVERLOADS["_code_site_alleles"], cache=True, inline="always", nogil=True)
def _code_site_alleles(alt_probability, col, n_classes, codes_row):
    """Classify one site's named alleles into compact codes (0=REF, 1=ALT, 2=shared fill, 3=BACKGROUND)."""
    has_fill = False
    fq = 0.0
    ok = True
    for c in range(n_classes):
        q = alt_probability[c, col]
        if q == 0.0:
            codes_row[c] = 0
        elif q == 1.0:
            codes_row[c] = 1
        elif math.isnan(q):
            ok = False
            break
        else:
            if not has_fill:
                has_fill = True
                fq = q
                codes_row[c] = 2
            elif q == fq:
                codes_row[c] = 2
            else:
                ok = False
                break
    codes_row[n_classes] = 3
    return fq, has_fill, ok


@kernel(overloads=_OVERLOADS["_init_law_tables"], cache=True, inline="always", nogil=True)
def _init_law_tables(same_law, diff_law):
    """Populate the 4-entry repeated-class and 16-entry distinct-class lookup tables into law_log[11]."""
    same_law[0], same_law[1], same_law[2], same_law[3] = 0, 1, 6, 5
    diff_law[0], diff_law[1], diff_law[2], diff_law[3] = 0, 2, 8, 3
    diff_law[4], diff_law[5], diff_law[6], diff_law[7] = 2, 1, 9, 4
    diff_law[8], diff_law[9], diff_law[10], diff_law[11] = 8, 9, 7, 10
    diff_law[12], diff_law[13], diff_law[14], diff_law[15] = 3, 4, 10, 5


@kernel(overloads=_OVERLOADS["_accumulate_compact_bin"], cache=True, inline="always", nogil=True)
def _accumulate_compact_bin(
    values, seen, background_frequency, fill_q, site_has_fill, codes, rep_class_row, class_rep_row,
    same_law, diff_law, sample, target, bin_out, s_start, s_stop, left, r_cnt, n_states,
    floor_probability, uniform_log, inv_d, out,
):
    """Accumulate compact representative pair log emissions for one (sample, bin/part) and scatter symmetrically."""
    acc_same = np.zeros(r_cnt, dtype=np.float64)
    acc_diff = np.zeros((r_cnt, r_cnt), dtype=np.float64)
    law_log = np.empty(11, dtype=np.float64)
    rc = np.empty(r_cnt, dtype=np.int64)
    obs_count = np.int64(0)
    for site in range(s_start, s_stop):
        if not seen[sample, site]:
            continue
        obs_count += 1
        _eval_site_laws(
            values[sample, site, 0],
            values[sample, site, 1],
            values[sample, site, 2],
            background_frequency[left + site],
            fill_q[site],
            site_has_fill[site],
            floor_probability,
            law_log,
        )
        for r in range(r_cnt):
            c = np.int64(codes[site, rep_class_row[r]])
            rc[r] = c
            acc_same[r] += law_log[same_law[c]]
        for r1 in range(r_cnt):
            row_base = rc[r1] * 4
            for r2 in range(r1, r_cnt):
                acc_diff[r1, r2] += law_log[diff_law[row_base + rc[r2]]]
    offset = obs_count * uniform_log
    if inv_d == 1.0:
        for r in range(r_cnt):
            acc_same[r] -= offset
            for r2 in range(r, r_cnt):
                acc_diff[r, r2] -= offset
    else:
        for r in range(r_cnt):
            acc_same[r] = (acc_same[r] - offset) * inv_d
            for r2 in range(r, r_cnt):
                acc_diff[r, r2] = (acc_diff[r, r2] - offset) * inv_d
    for first in range(n_states):
        r1 = class_rep_row[first]
        out[target, first * n_states + first, bin_out] = acc_same[r1]
        for second in range(first + 1, n_states):
            r2 = class_rep_row[second]
            val = acc_diff[r1, r2] if r1 <= r2 else acc_diff[r2, r1]
            out[target, first * n_states + second, bin_out] = val
            out[target, second * n_states + first, bin_out] = val


@kernel(overloads=_OVERLOADS["_emission_task"], cache=True, nogil=True)
def _emission_task(
    task, likelihoods, observed, alt_probability, background_frequency, bin_starts, bin_stops,
    fill_q, site_has_fill, codes, class_rep, rep_class, bin_n_rep, same_law, diff_law,
    floor_probability, uniform_log, result,
):
    n_classes = alt_probability.shape[0]
    n_states = n_classes + 1
    n_bins = len(bin_starts)
    sample = task // n_bins
    bin_index = task % n_bins
    s_start = bin_starts[bin_index]
    s_stop = bin_stops[bin_index]
    r_cnt = bin_n_rep[bin_index]
    if r_cnt == 0:
        for first in range(n_states):
            for second in range(first, n_states):
                score = _pair_bin_score(
                    likelihoods,
                    observed,
                    alt_probability,
                    background_frequency,
                    sample,
                    first,
                    second,
                    n_classes,
                    s_start,
                    s_stop,
                    0,
                    floor_probability,
                    uniform_log,
                )
                result[sample, first * n_states + second, bin_index] = score
                result[sample, second * n_states + first, bin_index] = score
        return
    _accumulate_compact_bin(
        likelihoods, observed, background_frequency, fill_q, site_has_fill, codes,
        rep_class[bin_index], class_rep[bin_index], same_law, diff_law,
        sample, sample, bin_index, s_start, s_stop, 0, r_cnt, n_states,
        floor_probability, uniform_log, 1.0, result,
    )

@kernel(overloads=_OVERLOADS["_emission_kernel_impl"], cache=True, parallel=True, nogil=True)
def _emission_kernel_impl(likelihoods, observed, alt_probability, background_frequency, bin_starts, bin_stops, log_floor):
    """float64[N, S*S, B] binned log emissions, evaluating <= 11 unique site laws per observed site on compact bins.

    The ordered states (a, b) and (b, a) have equal emissions (the genotype law is symmetric in the two homologues),
    so each unique representative unordered pair is accumulated once and scattered to all matching ordered pairs.
    """
    n_samples = likelihoods.shape[0]
    n_sites = likelihoods.shape[1]
    n_classes = alt_probability.shape[0]
    n_states = n_classes + 1
    n_bins = len(bin_starts)
    result = np.empty((n_samples, n_states * n_states, n_bins), dtype=np.float64)
    if n_samples == 0 or n_bins == 0:
        return result
    uniform_log = max(math.log(1.0 / 3.0), log_floor)
    floor_probability = math.exp(log_floor)

    codes = np.empty((n_sites, n_states), dtype=np.uint8)
    fill_q = np.zeros(n_sites, dtype=np.float64)
    site_has_fill = np.zeros(n_sites, dtype=np.bool_)
    site_compact = np.ones(n_sites, dtype=np.bool_)
    for s in prange(n_sites):
        fq, has_fill, ok = _code_site_alleles(alt_probability, s, n_classes, codes[s])
        fill_q[s] = fq
        site_has_fill[s] = has_fill
        site_compact[s] = ok

    class_rep = np.empty((n_bins, n_states), dtype=np.int64)
    rep_class = np.empty((n_bins, n_states), dtype=np.int64)
    bin_n_rep = np.empty(n_bins, dtype=np.int64)
    for b in prange(n_bins):
        bin_n_rep[b] = _build_bin_reps(
            codes, site_compact, bin_starts[b], bin_stops[b], n_classes, class_rep[b], rep_class[b]
        )

    same_law = np.empty(4, dtype=np.int64)
    diff_law = np.empty(16, dtype=np.int64)
    _init_law_tables(same_law, diff_law)

    for task in prange(n_samples * n_bins):
        _emission_task(
            np.int64(task), likelihoods, observed, alt_probability, background_frequency, bin_starts, bin_stops,
            fill_q, site_has_fill, codes, class_rep, rep_class, bin_n_rep, same_law, diff_law,
            floor_probability, uniform_log, result,
        )
    return result


def _emission_kernel(likelihoods, observed, alt_probability, background_frequency, bin_starts, bin_stops, log_floor):
    """float64[N, S*S, B] binned log emissions, evaluating <= 11 unique site laws per observed site on compact bins."""
    return _emission_kernel_impl(
        ro_view(likelihoods), ro_view(observed), ro_view(alt_probability), ro_view(background_frequency),
        ro_view(bin_starts), ro_view(bin_stops), log_floor,
    )


@kernel(overloads=_OVERLOADS["_tempered_task"], cache=True, nogil=True)
def _tempered_task(
    task, values, seen, alt_probability, background_frequency, part_starts, part_stops, part_bins,
    first_part, first_bin, left, sample_offset, n_parts, design,
    fill_q, site_has_fill, codes, class_rep, rep_class, part_n_rep, same_law, diff_law,
    floor_probability, uniform_log, raw,
):
    n_classes = alt_probability.shape[0]
    n_states = n_classes + 1
    sample = task // n_parts
    p = task % n_parts
    part = first_part + p
    s_start = part_starts[part] - left
    s_stop = part_stops[part] - left
    d_val = design[sample, part_bins[part] - first_bin]
    target = sample_offset + sample
    r_cnt = part_n_rep[p]
    if r_cnt == 0:
        for first in range(n_states):
            for second in range(first, n_states):
                score = _pair_bin_score(
                    values,
                    seen,
                    alt_probability,
                    background_frequency,
                    sample,
                    first,
                    second,
                    n_classes,
                    s_start,
                    s_stop,
                    left,
                    floor_probability,
                    uniform_log,
                )
                value = score / d_val
                raw[target, first * n_states + second, part] = value
                raw[target, second * n_states + first, part] = value
        return
    _accumulate_compact_bin(
        values, seen, background_frequency, fill_q, site_has_fill, codes,
        rep_class[p], class_rep[p], same_law, diff_law,
        sample, target, part, s_start, s_stop, left, r_cnt, n_states,
        floor_probability, uniform_log, 1.0 / d_val, raw,
    )

@kernel(overloads=_OVERLOADS["_tempered_into"], cache=True, parallel=True, nogil=True)
def _tempered_into(
    values,
    seen,
    alt_probability,
    background_frequency,
    part_starts,
    part_stops,
    part_bins,
    bin_starts,
    window_index,
    first_part,
    last_part,
    first_bin,
    last_bin,
    left,
    log_floor,
    correlation,
    raw,
    flags,
    informative,
    sample_offset,
):
    """tempered_window of complete reference windows, written in place.

    ``values``/``seen`` hold the window's GL rows and flags, site s being the batch's selected site ``left`` + s.
    Parts [first_part, last_part) and whole bins [first_bin, last_bin) carry the batch's indices; a part's emission is
    divided by the design effect of its whole reference window (grouped by ``window_index[first_bin:last_bin]``), the
    last whole bin running to the window's end (as np.add.reduceat). Writes raw[sample_offset + n, :, part] and
    flags/informative[sample_offset + n, left + s]. The same values as binned_emissions, design_effect and the
    division in tempered_window."""
    n_samples, n_sites, _ = values.shape
    n_classes = alt_probability.shape[0]
    n_states = n_classes + 1
    n_whole = last_bin - first_bin
    n_parts = last_part - first_part
    design = np.empty((n_samples, n_whole))
    for sample in prange(n_samples):
        target = sample_offset + sample
        for site in range(n_sites):
            a = values[sample, site, 0]
            b = values[sample, site, 1]
            c = values[sample, site, 2]
            flags[target, left + site] = seen[sample, site]
            informative[target, left + site] = seen[sample, site] and max(a, b, c) - min(a, b, c) > INFORMATIVE_SPREAD
        # Storage windows start on a reference-window boundary and contain complete windows.
        first = 0
        while first < n_whole:
            win = window_index[first_bin + first]
            last = first + 1
            while last < n_whole and window_index[first_bin + last] == win:
                last += 1
            low = bin_starts[first_bin + first] - left
            high = bin_starts[first_bin + last] - left if last < n_whole else n_sites
            count = 0
            for site in range(low, high):
                count += informative[target, left + site]
            d_val = 1.0 + max(count - 1, 0) * correlation
            for whole in range(first, last):
                design[sample, whole] = d_val
            first = last
    if n_samples == 0 or n_parts == 0:
        return
    uniform_log = max(math.log(1.0 / 3.0), log_floor)
    floor_probability = math.exp(log_floor)

    codes = np.empty((n_sites, n_states), dtype=np.uint8)
    fill_q = np.zeros(n_sites, dtype=np.float64)
    site_has_fill = np.zeros(n_sites, dtype=np.bool_)
    site_compact = np.ones(n_sites, dtype=np.bool_)
    for s in prange(n_sites):
        fq, has_fill, ok = _code_site_alleles(alt_probability, left + s, n_classes, codes[s])
        fill_q[s] = fq
        site_has_fill[s] = has_fill
        site_compact[s] = ok

    class_rep = np.empty((n_parts, n_states), dtype=np.int64)
    rep_class = np.empty((n_parts, n_states), dtype=np.int64)
    part_n_rep = np.empty(n_parts, dtype=np.int64)
    for p in prange(n_parts):
        part = first_part + p
        part_n_rep[p] = _build_bin_reps(
            codes, site_compact, part_starts[part] - left, part_stops[part] - left, n_classes,
            class_rep[p], rep_class[p],
        )

    same_law = np.empty(4, dtype=np.int64)
    diff_law = np.empty(16, dtype=np.int64)
    _init_law_tables(same_law, diff_law)

    for task in prange(n_samples * n_parts):
        _tempered_task(
            np.int64(task), values, seen, alt_probability, background_frequency, part_starts, part_stops, part_bins,
            first_part, first_bin, left, sample_offset, np.int64(n_parts), design,
            fill_q, site_has_fill, codes, class_rep, rep_class, part_n_rep, same_law, diff_law,
            floor_probability, uniform_log, raw,
        )


def tempered_into(
    values: np.ndarray,
    seen: np.ndarray,
    alt_probability: np.ndarray,
    background_frequency: np.ndarray,
    part_starts: np.ndarray,
    part_stops: np.ndarray,
    part_bins: np.ndarray,
    bin_starts: np.ndarray,
    window_index: np.ndarray,
    parts: tuple[int, int],
    bins: tuple[int, int],
    left: int,
    config: PaintingParameters,
    raw: np.ndarray,
    flags: np.ndarray,
    informative: np.ndarray,
    sample_offset: int,
    *,
    site_correlation: float,
) -> None:
    """Temper one whole-bin window of a batch into ``raw``/``flags``/``informative`` (_tempered_into); ``values`` are
    the window's mixed likelihoods (mix_window)."""
    _tempered_into(
        readonly(values, np.float64),
        readonly(seen, np.bool_),
        readonly(alt_probability, np.float64),
        readonly(background_frequency, np.float64),
        readonly(part_starts, np.int64),
        readonly(part_stops, np.int64),
        readonly(part_bins, np.int64),
        readonly(bin_starts, np.int64),
        readonly(window_index, np.int64),
        int(parts[0]),
        int(parts[1]),
        int(bins[0]),
        int(bins[1]),
        int(left),
        float(config.emission_log_floor),
        float(site_correlation),
        raw,
        flags,
        informative,
        int(sample_offset),
    )


def binned_emissions(
    likelihoods: np.ndarray,
    observed: np.ndarray,
    alt_probability: np.ndarray,
    background_frequency: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray,
    *,
    log_floor: float,
    sample_block: int = 0,
    before_block=None,
) -> np.ndarray:
    """float64[N, S*S, B] log emissions of contiguous site runs [bin_starts, bin_stops).

    ``likelihoods`` float64[N, L, 3] the caller's mixed likelihoods (mix_window: the outlier rate against the cohort
    law) and ``observed``
    bool[N, L] at the component's selected sites; ``alt_probability``
    float64[C, L] and ``background_frequency`` float64[L] from the states.
    O(N S^2 L / 2). ``sample_block`` > 0 evaluates that many samples at a time
    (values are identical) and calls ``before_block()`` before each block,
    e.g. to let a chromosome worker's CPU lease grow.
    """
    arguments = (
        np.ascontiguousarray(alt_probability, dtype=np.float64),
        np.ascontiguousarray(background_frequency, dtype=np.float64),
        np.ascontiguousarray(bin_starts, dtype=np.int64),
        np.ascontiguousarray(bin_stops, dtype=np.int64),
        float(log_floor),
    )
    n_samples = likelihoods.shape[0]
    if sample_block <= 0 or sample_block >= n_samples:
        return _emission_kernel(likelihoods, observed, *arguments)
    n_states = alt_probability.shape[0] + 1
    result = np.empty((n_samples, n_states * n_states, len(bin_starts)), dtype=np.float64)
    for start in range(0, n_samples, sample_block):
        if before_block is not None:
            before_block()
        stop = min(start + sample_block, n_samples)
        result[start:stop] = _emission_kernel(likelihoods[start:stop], observed[start:stop], *arguments)
    return result


@kernel(overloads=_OVERLOADS["pack_emissions"], cache=True, parallel=True, nogil=True)
def pack_emissions(emissions, packed, sample_start, n_states):
    """Store the upper triangle (first <= second) of symmetric ordered-pair emissions
    into ``packed`` [N, S(S+1)/2, B] at rows sample_start + i."""
    for task in prange(emissions.shape[0] * n_states):
        sample, first = task // n_states, task % n_states
        row_start = first * n_states - first * (first - 1) // 2
        for second in range(first, n_states):
            for block in range(emissions.shape[2]):
                packed[sample_start + sample, row_start + second - first, block] = emissions[
                    sample, first * n_states + second, block
                ]


@kernel(overloads=_OVERLOADS["_unpack_emissions_kernel"], cache=True, parallel=True, nogil=True)
def _unpack_emissions_kernel(packed, n_states):
    output = np.empty((packed.shape[0], n_states * n_states, packed.shape[2]))
    for task in prange(packed.shape[0] * n_states):
        sample, first = task // n_states, task % n_states
        row_start = first * n_states - first * (first - 1) // 2
        for second in range(first, n_states):
            for block in range(packed.shape[2]):
                value = packed[sample, row_start + second - first, block]
                output[sample, first * n_states + second, block] = value
                output[sample, second * n_states + first, block] = value
    return output


def unpack_emissions(packed, n_states):
    """float64[N, S*S, B] ordered-pair emissions from their packed upper triangle."""
    return _unpack_emissions_kernel(ro_view(packed), n_states)


__all__ = [
    "informative_sites",
    "design_effect",
    "confidence_scale",
    "window_bin_starts",
    "window_design_effect",
    "window_read_de_symmetric",
    "read_design_effect",
    "gather_sites",
    "binned_emissions",
    "pack_emissions",
    "unpack_emissions",
    "state_alt_probabilities",
    "ArraySource",
    "EmissionBuilder",
    "tempered_window",
    "tempered_into",
    "tempered_emissions",
    "mix_window",
]


class ArraySource(Protocol):
    """Shape of a read-only observation source; a stage owns any physical reader."""

    @property
    def shape(self) -> tuple[int, ...]: ...


class EmissionBuilder(Protocol):
    """Explicit whole-bin emission capability; sample and site axes stay canonical."""

    def __call__(
        self,
        likelihoods: ArraySource,
        observed: ArraySource,
        sites: np.ndarray,
        samples: slice,
        alt_probability: np.ndarray,
        background_frequency: np.ndarray,
        bin_starts: np.ndarray,
        bin_stops: np.ndarray,
        config: PaintingParameters,
        *,
        robustness_epsilon: float,
        site_correlation: float,
        parts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        columns: np.ndarray | None = None,
        window_index: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``robustness_epsilon``: the outlier rate at which the builder mixes each gathered window of likelihoods
        against the cohort genotype frequencies it was built with (mix_window); the kernels score the mixed
        likelihoods as they are. ``columns``: when ``likelihoods`` and ``observed`` are a resident copy, the contig
        column of each of its columns; contig-wide per-site arrays are read at contig_columns(sites, columns).
        ``window_index``: int64[B] parent reference window index per bin (defaults to 0..B-1 when omitted)."""
        ...


def mix_window(values: np.ndarray, background: np.ndarray, epsilon: float, allele_misread: float = 0.0) -> np.ndarray:
    """A gathered window's mixed likelihoods given its per-cell raw background likelihood."""
    return mix_likelihoods(values, background, epsilon, allele_misread)


def tempered_window(
    values: np.ndarray,
    flags: np.ndarray,
    alt_probability: np.ndarray,
    background_frequency: np.ndarray,
    starts: np.ndarray,
    stops: np.ndarray,
    whole_bin_starts: np.ndarray,
    config: PaintingParameters,
    *,
    site_correlation: float,
    part_bins: np.ndarray | None = None,
    window_index: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Temper complete bins or parts by the whole reference window's design effect, in site order. ``values`` are the
    window's mixed likelihoods (mix_window).

    All indices are local to this whole-bin window. Returned emissions and informative
    masks are owned; inputs are unchanged. Cost O(samples * selected sites * S**2).
    """
    n_samples, n_sites = flags.shape
    n_states = alt_probability.shape[0] + 1
    raw = np.empty((n_samples, n_states * n_states, len(starts)), dtype=np.float64)
    informative = np.empty((n_samples, n_sites), dtype=np.bool_)
    w_idx = (
        np.arange(len(whole_bin_starts), dtype=np.int64)
        if window_index is None
        else np.asarray(window_index, dtype=np.int64)
    )
    tempered_into(
        values,
        flags,
        alt_probability,
        background_frequency,
        starts,
        stops,
        np.arange(len(starts), dtype=np.int64) if part_bins is None else part_bins,
        whole_bin_starts,
        w_idx,
        (0, len(starts)),
        (0, len(whole_bin_starts)),
        0,
        config,
        raw,
        np.empty((n_samples, n_sites), dtype=np.bool_),
        informative,
        0,
        site_correlation=site_correlation,
    )
    return raw, informative


def contig_columns(sites: np.ndarray, columns: np.ndarray | None) -> np.ndarray:
    """The contig evidence columns of ``sites``: ``sites`` themselves, or, when they index a resident copy of the
    contig columns ``columns`` (painting's component and label-continuity copies, resident_columns), ``columns[sites]``.
    Contig-wide per-site arrays (the cohort frequencies, read counts, positions) are read at these columns."""
    sites = np.asarray(sites, dtype=np.int64)
    return sites if columns is None else np.asarray(columns, dtype=np.int64)[sites]


def tempered_emissions(
    likelihoods: ArraySource,
    observed: ArraySource,
    sites: np.ndarray,
    samples: slice,
    alt_probability: np.ndarray,
    background_frequency: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray,
    config: PaintingParameters,
    *,
    cohort: np.ndarray,
    allele_misread: float = 0.0,
    robustness_epsilon: float,
    site_correlation: float,
    parts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    columns: np.ndarray | None = None,
    window_index: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resident-array emissions, observed and informative masks for a contiguous sample batch.

    ``cohort`` supplies leave-one-out homozygote probabilities (array [N, L, 2] or a gatherable source).
    Bind it with functools.partial to make
    an EmissionBuilder. The gathered window is mixed at ``robustness_epsilon`` (mix_window). Parts use their whole
    reference window's design effect. No storage or live resource access; a stage can provide an equivalent
    EmissionBuilder over physical windows. ``columns`` (contig_columns): when ``likelihoods`` and ``observed`` are a
    resident copy of some contig columns, the contig column of each of the copy's columns; None when ``sites`` are
    contig columns. ``window_index``: int64[B] parent reference window index per bin (defaults to 0..B-1).
    """
    values, flags = gather_sites(cast(np.ndarray, likelihoods), cast(np.ndarray, observed), sites, samples)
    background = background_likelihoods(values, gather_laws(cohort, contig_columns(sites, columns), samples))
    values = mix_window(values, background, robustness_epsilon, allele_misread)
    starts, stops = (bin_starts, bin_stops) if parts is None else parts[:2]
    raw, informative = tempered_window(
        values,
        flags,
        alt_probability,
        background_frequency,
        starts,
        stops,
        bin_starts,
        config,
        site_correlation=site_correlation,
        part_bins=None if parts is None else parts[2],
        window_index=window_index,
    )
    return raw, flags, informative
