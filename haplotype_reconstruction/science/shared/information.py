"""Observable per-site empirical genotype mutual information (H1/H2).

Owns:
- ``site_information``: exact bitwise 0/1-swap-invariant empirical genotype mutual information
  per active sample (nats) computed strictly from founder-view genotype likelihoods and cohort
  genotype frequencies (zero sample metadata, exact 0 on monomorphs, fixed-het paralogs,
  unobserved/uniform-GL sites and non-discovery sites).

Shared by ``science.evidence`` (which computes and persists ``ContigEvidence.site_information``
map-free) and ``science.discovery`` (which consumes it in ``partition_blocks``).

Must not: read storage, schedule tasks, consult environment variables or clocks, or log.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...contracts.likelihoods import CodedLikelihoods, LikelihoodSlice, gather_likelihoods
from ...contracts.observations import PairArray, gather_observed, observation_counts
from ...core.kernels import kernel

# Sub-1e-12 ULP snap: zeroes float64 entropy-cancellation noise (~1e-15) on monomorphs/fixed-hets
# and prevents 1-ULP boundary flips under 0/1 swap or symmetric coordinates.
_INFO_ZERO_SNAP = 1e-12

__all__ = ["site_information"]


@kernel(overloads="f64*3", cache=True, nogil=True, inline="always")
def _entropy3_sym(p0, p1, p2):
    """Bitwise 0/1-swap-invariant Shannon entropy H(p) = -(p0 ln p0 + p2 ln p2) - p1 ln p1."""
    t0 = p0 * math.log(p0) if p0 > 0.0 else 0.0
    t2 = p2 * math.log(p2) if p2 > 0.0 else 0.0
    t1 = p1 * math.log(p1) if p1 > 0.0 else 0.0
    return -(t0 + t2) - t1


@kernel(overloads="f64[3]:ro, b[2]:ro, f64[2]:ro, b[1]:ro, f64[1]:ro, f64", cache=True, parallel=True, nogil=True)
def _site_info_chunk(gl, obs, cohort_freq, disc, active, n_act):
    """Per-active-sample empirical genotype mutual information (nats) on one site slice.

    Strictly bitwise invariant under 0/1 REF/ALT exchange via symmetric sums ``(a0 + a2) + a1``
    and ``-(p0 ln p0 + p2 ln p2) - p1 ln p1``; exact zero on monomorphs, fixed-het paralogs,
    uniform GLs, non-discovery sites and sites with fewer than two observed active samples.
    """
    n_samples, length, _ = gl.shape
    out = np.zeros(length, dtype=np.float64)
    if n_act <= 0:
        return out
    inv_act = 1.0 / float(n_act)
    for j in prange(length):
        if not disc[j]:
            out[j] = 0.0
            continue
        q0 = cohort_freq[j, 0]
        q1 = cohort_freq[j, 1]
        q2 = cohort_freq[j, 2]
        n_obs = 0.0
        contributors = 0
        sum_p0 = 0.0
        sum_p1 = 0.0
        sum_p2 = 0.0
        sum_h = 0.0
        for s in range(n_samples):
            if not active[s] or not obs[s, j]:
                continue
            a0 = q0 * gl[s, j, 0]
            a1 = q1 * gl[s, j, 1]
            a2 = q2 * gl[s, j, 2]
            z = (a0 + a2) + a1
            if z > 0.0:
                p0 = a0 / z
                p1 = a1 / z
                p2 = a2 / z
            else:
                p0 = q0
                p1 = q1
                p2 = q2
            w = active[s]
            sum_p0 += w * p0
            sum_p1 += w * p1
            sum_p2 += w * p2
            sum_h += w * _entropy3_sym(p0, p1, p2)
            n_obs += w
            contributors += 1
        if contributors < 2:
            out[j] = 0.0
            continue
        inv_obs = 1.0 / float(n_obs)
        pb0 = sum_p0 * inv_obs
        pb1 = sum_p1 * inv_obs
        pb2 = sum_p2 * inv_obs
        h_bar = _entropy3_sym(pb0, pb1, pb2)
        mi = (float(n_obs) * inv_act) * (h_bar - sum_h * inv_obs)
        if mi < _INFO_ZERO_SNAP:
            mi = 0.0
        out[j] = mi
    return out


def _ro_view(array: np.ndarray, dtype) -> np.ndarray:
    """Zero-copy C-contiguous read-only view so _site_info_chunk uses one overload for frozen/writable inputs."""
    out = np.ascontiguousarray(array, dtype=dtype)
    if out.flags.writeable:
        out = out.view()
        out.setflags(write=False)
    return out


def site_information(
    likelihoods: np.ndarray | CodedLikelihoods | LikelihoodSlice,
    observed: np.ndarray | PairArray,
    cohort_frequencies: np.ndarray,
    active_samples: np.ndarray | None = None,
    discovery_sites: np.ndarray | None = None,
    *,
    chunk_sites: int = 8192,
    discovery_weights: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    """float64[L]: empirical genotype mutual information per active sample (nats) at every site.

    ``likelihoods``: float64[N, L, 3] normalised GLs (or CodedLikelihoods/LikelihoodSlice);
    ``observed``: bool[N, L] positive-depth mask (or PairArray);
    ``cohort_frequencies``: float64[L, 3] cohort genotype shares ``(q0, q1, q2)``;
    ``active_samples``: optional bool[N] active founder-view mask (default: samples with any
    observed site across the contig);
    ``discovery_sites``: optional bool[L] discovery-site mask (default: all True; non-discovery
    sites receive exact 0.0);
    ``sample_weights``: clean fraction for each active library.
    ``discovery_weights``: optional float64[L] continuous weights in [0, 1] smoothly ramping low-depth
    discovery sites up from 0 across the discovery depth threshold without a hard jump.
    """
    obs_is_pair = isinstance(observed, PairArray)
    obs_source = observed if obs_is_pair else np.ascontiguousarray(observed, dtype=np.bool_)
    if len(obs_source.shape) != 2:
        raise ValueError(f"observed must be 2D (N, L); got shape {obs_source.shape}")
    n_samples, n_sites = int(obs_source.shape[0]), int(obs_source.shape[1])
    if tuple(likelihoods.shape) != (n_samples, n_sites, 3):
        raise ValueError(f"likelihoods must have shape ({n_samples}, {n_sites}, 3); got {likelihoods.shape}")
    q = np.ascontiguousarray(cohort_frequencies, dtype=np.float64)
    if q.shape != (n_sites, 3):
        raise ValueError(f"cohort_frequencies must have shape ({n_sites}, 3); got {q.shape}")
    if discovery_sites is None:
        disc = np.ones(n_sites, dtype=np.bool_)
    else:
        disc = np.ascontiguousarray(discovery_sites, dtype=np.bool_)
        if disc.shape != (n_sites,):
            raise ValueError(f"discovery_sites must have shape ({n_sites},); got {disc.shape}")
    if discovery_weights is not None:
        dweights = np.ascontiguousarray(discovery_weights, dtype=np.float64)
        if dweights.shape != (n_sites,):
            raise ValueError(f"discovery_weights must have shape ({n_sites},); got {dweights.shape}")
    else:
        dweights = None
    if active_samples is None:
        if obs_is_pair:
            active = _ro_view(observation_counts(obs_source, axis=1) > 0, np.bool_)
        else:
            active = _ro_view(obs_source.any(axis=1), np.bool_)
    else:
        active_arr = np.ascontiguousarray(active_samples, dtype=np.bool_)
        if active_arr.shape != (n_samples,):
            raise ValueError(f"active_samples must have shape ({n_samples},); got {active_arr.shape}")
        active = _ro_view(active_arr, np.bool_)
    if n_sites == 0:
        return np.zeros(0, dtype=np.float64)
    # Weight both the empirical distribution and the mean conditional entropy,
    # with the same fractional exposure in the coverage denominator.
    active = _ro_view(active if sample_weights is None else active * sample_weights, np.float64)
    n_act = float(np.sum(active))
    if n_act == 0:
        return np.zeros(n_sites, dtype=np.float64)

    is_dense = isinstance(likelihoods, np.ndarray)
    step = max(1, int(chunk_sites))
    if is_dense and not obs_is_pair and n_sites <= step:
        out = _site_info_chunk(
            _ro_view(likelihoods, np.float64),
            _ro_view(obs_source, np.bool_),
            _ro_view(q, np.float64),
            _ro_view(disc, np.bool_),
            active,
            n_act,
        )
    else:
        out = np.zeros(n_sites, dtype=np.float64)
        for start in range(0, n_sites, step):
            stop = min(n_sites, start + step)
            if is_dense:
                gl_chunk = _ro_view(likelihoods[:, start:stop], np.float64)
            else:
                gl_chunk = _ro_view(gather_likelihoods(likelihoods, slice(start, stop)), np.float64)
            if obs_is_pair:
                obs_chunk = _ro_view(gather_observed(obs_source, slice(start, stop)), np.bool_)
            else:
                obs_chunk = _ro_view(obs_source[:, start:stop], np.bool_)
            q_chunk = _ro_view(q[start:stop], np.float64)
            d_chunk = _ro_view(disc[start:stop], np.bool_)
            out[start:stop] = _site_info_chunk(gl_chunk, obs_chunk, q_chunk, d_chunk, active, n_act)
    if dweights is not None:
        out = out * dweights
        out[out < _INFO_ZERO_SNAP] = 0.0
    return out
