"""Source populations, local ancestry and the ancestry-aware terms of the family model (rl21).

With two source populations A and B (site frequencies a, b of the ALT allele) every position of an individual's
genome is in one of three ancestry states: both homologues from A, one from each, both from B. A first-generation
hybrid, always in the middle state, is heterozygous at a fixed difference with probability 1; no Hardy-Weinberg law
at one frequency says so. In a cross these states run along the genome in long blocks, so they are read per sample
from its own reads and conditioned on, not scored as thousands of independent sites.

Fit, from the genotype likelihoods alone (no sample name, order or label):

1. shares and frequencies: an EM over each sample's genome-wide state shares z and the sites' source frequencies on
   a subsample of family sites, from deterministic spectral starts (best likelihood kept; no setting seeds them),
   then every family site's frequencies at the fitted shares;
2. local ancestry: per sample and contig, a three-state chain along the working map (stay with probability
   exp(-rate x Morgans), else redraw from z), emissions the state laws at the site's source frequencies; each
   site's state probabilities are taken from the sample's other sites (leave-site-out).

Family terms. A parent's configuration at a site is its state with the alleles on its homologues (CONFIGURATIONS:
A/A and B/B by genotype, A/B by the allele on each homologue). A child's term for a pair of parental
configurations is its reads' probability given which homologues its own local state says it received (an A/A child
received an A homologue from each parent; an A/B child one of each); a transmission its state does not allow gets
the floor ``source_state_error``. Conditioning on the child's state means its ancestry composition is no evidence
about its parents site by site (only infeasibility is), and a fixed difference is exactly neutral for an F2
sibship. What a child's ancestry along the map does say about its parents is counted once, at the scale of its
ancestry blocks: the likelihood of its reads when its two homologues come from parents of given transmitted shares
(two-state source chains along the map) against its own chain (composition). A latent
parent has one of a few ancestry classes, each the state shares of a kind of individual whose two homologues have
types (a share m of source B constant over the genome; A: 0, B: 1, H: 1/2, a homologue transmitted by a
first-generation hybrid): z = ((1 - m1)(1 - m2), m1 (1 - m2) + m2 (1 - m1), m1 m2); the family kernels marginalise
a latent slot over the classes (class_kernels). A sequenced slot's law is its own configuration posterior.

One source population runs none of this.
Method: docs/methods/relatedness.md#rl21.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numba
import numpy as np
from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, LinearOperator, eigsh

from ...core.kernels import bounded_team, kernel
from ..shared.symmetry import symmetric_stride
from . import parameters as _rel_params
from .parameters import FamilyParameters

__all__ = [
    "CONFIGURATIONS",
    "SourceModel",
    "read_depth",
    "source_warnings",
    "class_types",
    "class_shares",
    "state_laws",
    "configuration_laws",
    "local_states",
    "state_logliks",
    "transmission_logliks",
    "composition",
    "child_terms",
    "fit_sources",
    "apply_sources",
]

# A parent's configurations at a site: (ancestry state 0 = A/A, 1 = A/B, 2 = B/B; genotype; the probability that a
# transmitted A homologue carries ALT; the same for a B homologue; None where the state has no such homologue).
# A/A and B/B are listed by genotype (their homologues are exchangeable), A/B by (allele on A, allele on B).
CONFIGURATIONS = (
    (0, 0, 0.0, None), (0, 1, 0.5, None), (0, 2, 1.0, None),
    (1, 0, 0.0, 0.0), (1, 1, 0.0, 1.0), (1, 1, 1.0, 0.0), (1, 2, 1.0, 1.0),
    (2, 0, None, 0.0), (2, 1, None, 0.5), (2, 2, None, 1.0),
)
_STATE = np.asarray([c[0] for c in CONFIGURATIONS], dtype=np.int64)
_GENOTYPE = np.asarray([c[1] for c in CONFIGURATIONS], dtype=np.int64)
_GIVES_A = np.asarray([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0])  # probability of transmitting an A homologue

_TINY = 1e-300
_EM_TILE = 128


def _ro_array(array: np.ndarray, dtype=None) -> np.ndarray:
    out = np.ascontiguousarray(array) if dtype is None else np.ascontiguousarray(array, dtype=dtype)
    if out.flags.writeable:
        out = out.view()
        out.setflags(write=False)
    return out


_STATE_RO = _ro_array(_STATE, np.int64)
_GENOTYPE_RO = _ro_array(_GENOTYPE, np.int64)


@dataclass(frozen=True)
class SourceModel:
    """The fitted two-source model on the family sites.

    shares [T]: the homologue types' shares of source B. classes [K, 2]: each class's two type indices.
    frequencies: one float64 [2, M_c] per contig (ALT frequency in source A, B). sample_shares [N, 3]: each
    sample's shares of the ancestry states (A/A, A/B, B/B). loglik: the kept start's log likelihood on the fit
    sites; start_logliks: every start's; iterations: EM iterations of the kept start; fit_sites: sites of the fit.
    depth: the cohort's estimated reads per family site and sample (the median over samples of -ln(1 - observed
    share), the Poisson estimate from the share of sites with a read)."""

    shares: np.ndarray
    classes: np.ndarray
    frequencies: tuple[np.ndarray, ...]
    sample_shares: np.ndarray
    loglik: float
    start_logliks: tuple[float, ...]
    iterations: int
    fit_sites: int
    depth: float = float("nan")


def read_depth(terms) -> float:
    """The cohort's estimated reads per family site and sample: the median over samples of -ln(1 - observed
    share of family sites) (a Poisson depth from the share of sites with at least one read; capped where every
    site is observed)."""
    if not terms:
        return float("nan")
    n_samples = terms[0].observed.shape[0]
    if n_samples == 0:
        return float("nan")
    observed = np.zeros(n_samples)
    sites = 0
    for t in terms:
        observed += np.asarray(t.observed, dtype=np.float64).sum(axis=1)
        sites += t.observed.shape[1]
    if sites == 0:
        return float("nan")
    share = np.minimum(observed / sites, 1.0 - 0.5 / sites)
    return float(np.median(-np.log1p(-share)))


def class_types(shares) -> np.ndarray:
    """int64 [K, 2]: the unordered pairs of homologue types, in order (0, 0), (0, 1), ..., (T - 1, T - 1)."""
    n = len(shares)
    return np.asarray([(s, t) for s in range(n) for t in range(s, n)], dtype=np.int64)


def class_shares(shares, classes: np.ndarray) -> np.ndarray:
    """float64 [K, 3]: every class's shares of the ancestry states (A/A, A/B, B/B)."""
    m = np.asarray(shares, dtype=np.float64)
    m1, m2 = m[classes[:, 0]], m[classes[:, 1]]
    return np.stack(((1 - m1) * (1 - m2), m1 * (1 - m2) + m2 * (1 - m1), m1 * m2), axis=1)


def state_laws(frequencies: np.ndarray) -> np.ndarray:
    """float64 [3, M, 3]: the genotype law of each ancestry state (A/A, A/B, B/B) at source frequencies [2, M]."""
    a, b = frequencies[0], frequencies[1]
    out = np.empty((3, len(a), 3))
    for s, (f1, f2) in enumerate(((a, a), (a, b), (b, b))):
        out[s, :, 0] = (1 - f1) * (1 - f2)
        out[s, :, 1] = f1 * (1 - f2) + f2 * (1 - f1)
        out[s, :, 2] = f1 * f2
    return out


@kernel(
    overloads="f64[3]:ro, b[2]:ro, f64[2]:ro, f64[1]:ro, f64[1]:ro, f64[2]*3",
    parallel=True, cache=True, nogil=True,
)
def _expectations_kernel(g, observed, z, a, b, mass, alt, ref):
    """Single-pass tile-parallel E step with fixed tile boundaries (thread-count invariant, zero site temporaries)."""
    N, M = g.shape[0], g.shape[1]
    for n in range(N):
        mass[n, 0] = 0.0
        mass[n, 1] = 0.0
        mass[n, 2] = 0.0
    if N == 0 or M == 0:
        for m in range(M):
            alt[0, m] = 0.0
            alt[1, m] = 0.0
            ref[0, m] = 0.0
            ref[1, m] = 0.0
        return 0.0
    n_tiles = (M + _EM_TILE - 1) // _EM_TILE
    tile_ll = np.zeros(n_tiles, dtype=np.float64)
    tile_mass = np.zeros((n_tiles, N, 3), dtype=np.float64)
    for tile in numba.prange(n_tiles):
        lo = tile * _EM_TILE
        hi = lo + _EM_TILE
        if hi > M:
            hi = M
        ll_acc = 0.0
        for m in range(lo, hi):
            am = a[m]
            bm = b[m]
            one_m_a = 1.0 - am
            one_m_b = 1.0 - bm
            f00 = one_m_a * one_m_a
            f01 = am * one_m_a
            f02 = am * am
            f10 = one_m_a * one_m_b
            f1a = am * one_m_b
            f1b = one_m_a * bm
            f12 = am * bm
            f20 = one_m_b * one_m_b
            f21 = bm * one_m_b
            f22 = bm * bm
            alt0 = 0.0
            ref0 = 0.0
            alt1 = 0.0
            ref1 = 0.0
            for n in range(N):
                if not observed[n, m]:
                    continue
                g0 = g[n, m, 0]
                g1 = g[n, m, 1]
                g2 = g[n, m, 2]
                j0_00 = f00 * g0
                j0_10 = f01 * g1
                j0_11 = f02 * g2
                l0 = j0_00 + 2.0 * j0_10 + j0_11
                q0 = z[n, 0] * l0
                j1_00 = f10 * g0
                j1_10 = f1a * g1
                j1_01 = f1b * g1
                j1_11 = f12 * g2
                l1 = j1_00 + j1_10 + j1_01 + j1_11
                q1 = z[n, 1] * l1
                j2_00 = f20 * g0
                j2_10 = f21 * g1
                j2_11 = f22 * g2
                l2 = j2_00 + 2.0 * j2_10 + j2_11
                q2 = z[n, 2] * l2
                tot = q0 + q1 + q2
                if tot < _TINY:
                    tot = _TINY
                ll_acc += math.log(tot)
                inv_tot = 1.0 / tot
                r0 = q0 * inv_tot
                r1 = q1 * inv_tot
                r2 = q2 * inv_tot
                tile_mass[tile, n, 0] += r0
                tile_mass[tile, n, 1] += r1
                tile_mass[tile, n, 2] += r2
                d0 = (j0_10 + j0_11) / (l0 if l0 > _TINY else _TINY)
                d1a = (j1_10 + j1_11) / (l1 if l1 > _TINY else _TINY)
                d1b = (j1_01 + j1_11) / (l1 if l1 > _TINY else _TINY)
                d2 = (j2_10 + j2_11) / (l2 if l2 > _TINY else _TINY)
                alt0 += 2.0 * r0 * d0 + r1 * d1a
                ref0 += 2.0 * r0 * (1.0 - d0) + r1 * (1.0 - d1a)
                alt1 += 2.0 * r2 * d2 + r1 * d1b
                ref1 += 2.0 * r2 * (1.0 - d2) + r1 * (1.0 - d1b)
            alt[0, m] = alt0
            alt[1, m] = alt1
            ref[0, m] = ref0
            ref[1, m] = ref1
        tile_ll[tile] = ll_acc
    loglik = 0.0
    for tile in range(n_tiles):
        loglik += tile_ll[tile]
        for n in range(N):
            mass[n, 0] += tile_mass[tile, n, 0]
            mass[n, 1] += tile_mass[tile, n, 1]
            mass[n, 2] += tile_mass[tile, n, 2]
    return loglik


def _expectations(g, weight, z, a, b):
    """One E step on scaled likelihoods g [N, S, 3] (unobserved cells 1, weight 0): (log likelihood of the observed
    cells, state responsibilities summed over sites [N, 3], expected ALT and REF copies attributed to each source
    [2, S] each)."""
    g_ro = _ro_array(g, np.float64)
    obs_ro = _ro_array(np.asarray(weight) > 0.0, np.bool_)
    z_ro = _ro_array(z, np.float64)
    a_ro = _ro_array(a, np.float64)
    b_ro = _ro_array(b, np.float64)
    n_samples, n_sites = g_ro.shape[0], g_ro.shape[1]
    mass = np.empty((n_samples, 3), dtype=np.float64)
    alt = np.empty((2, n_sites), dtype=np.float64)
    ref = np.empty((2, n_sites), dtype=np.float64)
    n_tiles = max(1, (n_sites + _EM_TILE - 1) // _EM_TILE)
    with bounded_team(n_tiles):
        loglik = float(_expectations_kernel(g_ro, obs_ro, z_ro, a_ro, b_ro, mass, alt, ref))
    return loglik, mass, alt, ref


def _frequencies(alt, ref, clip):
    """Source frequencies [2, S] from attributed copies; a source no observed homologue draws from at a site keeps
    the pooled frequency (0.5 if no sample is observed at the site)."""
    mass = alt + ref
    total = mass.sum(axis=0)
    pooled = np.where(total > 1e-9, alt.sum(axis=0) / np.maximum(total, _TINY), 0.5)
    return np.clip(np.where(mass > 1e-9, alt / np.maximum(mass, _TINY), pooled[None]), clip, 1 - clip)


def _canonical_sign(u: np.ndarray, h: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Symmetry-invariant sign canonicalization via ``(sum(u**3), sum(u*h), u.max()+u.min())``."""
    ua = u[active] if np.any(active) else u
    ha = h[active] if np.any(active) else h
    if ua.size == 0:
        return u
    for stat in (float(np.sum(ua**3)), float(np.sum(ua * ha)), float(ua.max() + ua.min())):
        if abs(stat) > 1e-12:
            return -u if stat < 0.0 else u
    return u


def _unit_coord(u: np.ndarray, active: np.ndarray) -> np.ndarray:
    if not np.any(active):
        return np.full(len(u), 0.5, dtype=np.float64)
    lo, hi = float(u[active].min()), float(u[active].max())
    if hi - lo <= 1e-12:
        return np.full(len(u), 0.5, dtype=np.float64)
    return np.clip((u - lo) / (hi - lo), 0.0, 1.0)


def _zscore(u: np.ndarray, active: np.ndarray) -> np.ndarray:
    if not np.any(active):
        return np.zeros(len(u), dtype=np.float64)
    u0 = u - float(u[active].mean())
    sd = float(np.sqrt(np.mean(u0[active] * u0[active])))
    if sd <= 1e-12:
        return np.zeros(len(u), dtype=np.float64)
    return u0 / sd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _hwe_shares(q: np.ndarray) -> np.ndarray:
    qc = np.clip(q, 0.05, 0.95)
    return np.stack(((1.0 - qc) ** 2, 2.0 * qc * (1.0 - qc), qc * qc), axis=1)


def _het_shares(q: np.ndarray, h_norm: np.ndarray) -> np.ndarray:
    qc = np.clip(q, 0.05, 0.95)
    w1 = np.clip(0.10 + 0.80 * h_norm, 0.05, 0.90)
    rem = 1.0 - w1
    return np.stack((rem * (1.0 - qc), w1, rem * qc), axis=1)


_SPECTRAL_PROBE_SEED = 20260446


def _orthonormalize_cols(basis: np.ndarray, *, rel_tol: float = 1e-13) -> np.ndarray:
    """Thin-SVD orthonormal basis of ``basis`` [N, b] dropping numerically dependent columns."""
    if basis.shape[0] == 0 or basis.shape[1] == 0:
        return np.empty((basis.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(basis, full_matrices=False)
    s_max = float(s[0]) if s.size else 0.0
    if not (s_max > 0.0):
        return np.empty((basis.shape[0], 0), dtype=np.float64)
    return u[:, s > rel_tol * s_max]


def _rayleigh_ritz_top2(c: np.ndarray, scale: float, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-2 ascending Ritz pairs of ``K = (c @ c.T) / scale`` restricted to ``span(basis)`` (small fixed width)."""
    n = c.shape[0]
    q = _orthonormalize_cols(basis)
    if q.shape[1] == 0:
        return np.zeros(2, dtype=np.float64), np.zeros((n, 2), dtype=np.float64)
    w = (c @ (c.T @ q)) / scale
    h = q.T @ w
    h = 0.5 * (h + h.T)
    vals, u = np.linalg.eigh(h)
    vecs = q @ u
    if vals.size >= 2:
        return vals[-2:], vecs[:, -2:]
    return (
        np.array([0.0, float(vals[0])], dtype=np.float64),
        np.column_stack((np.zeros(n, dtype=np.float64), vecs[:, 0])),
    )


def _max_orth_rayleigh(
    c: np.ndarray, scale: float, vecs: np.ndarray, probes: np.ndarray, *, steps: int = 2, min_norm: float = 1e-30
) -> float:
    """Largest Rayleigh quotient of ``probes`` after ``steps`` deflated power iterations orthogonal to ``vecs``."""
    if probes.shape[1] == 0:
        return -1.0
    p_norm = np.linalg.norm(probes, axis=0)
    r = probes - vecs @ (vecs.T @ probes)
    r_norm = np.linalg.norm(r, axis=0)
    keep = (r_norm > 1e-12 * p_norm) & (r_norm > 1e-30)
    if not np.any(keep):
        return -1.0
    r = r[:, keep] / r_norm[keep][None, :]
    best = -1.0
    for step in range(max(1, steps)):
        kr = (c @ (c.T @ r)) / scale
        rq = np.sum(r * kr, axis=0)
        cur = float(np.max(rq, initial=-1.0))
        if cur > best:
            best = cur
        if step + 1 >= steps:
            break
        r_next = kr - vecs @ (vecs.T @ kr)
        rn = np.linalg.norm(r_next, axis=0)
        keep_n = rn > min_norm
        if not np.any(keep_n):
            break
        r = r_next[:, keep_n] / rn[keep_n][None, :]
    return best


def _block_subspace_top2(
    c: np.ndarray,
    scale: float,
    active: np.ndarray,
    het: np.ndarray,
    diag: np.ndarray,
    d_max: float,
    trace: float,
    top_cols: np.ndarray,
    seed_vecs: np.ndarray | None = None,
    *,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic matrix-free thick-restart block-Krylov iteration for top-2 eigenpairs of ``(c @ c.T) / scale``.

    Iterates on Gaussian probes alone (block width 6, Krylov subspace width <= 18 per restart) so exact subdominant
    eigenvectors in ``seed_vecs``, ``top_cols``, or cohort-summary vectors cannot satisfy the residual exit check
    before the probes amplify the dominant modes, then combines the converged probe subspace with those candidates
    once via ``_rayleigh_ritz_top2`` (width <= 18).
    """
    n = c.shape[0]
    rng_block = np.random.default_rng(_SPECTRAL_PROBE_SEED + 1).standard_normal((n, 6))
    rng_block[~active] = 0.0
    q = _orthonormalize_cols(rng_block)
    best_vals = np.zeros(2, dtype=np.float64)
    best_vecs = np.zeros((n, 2), dtype=np.float64)
    probe_vecs = np.empty((n, 0), dtype=np.float64)
    if q.shape[1] > 0:
        res_tol = tol * max(trace, 1e-12)
        keep_k = min(6, q.shape[1])
        aw = (c @ (c.T @ q)) / scale
        max_cycles = max(1, min(int(max_iter), 48))
        for _ in range(max_cycles):
            # Build 3-block Krylov subspace [V0, V1, V2] of total width <= 18 (2 new matmul blocks per cycle).
            v_blocks = [q]
            av_blocks = [aw]
            cur_av = aw
            for _step in range(2):
                # Re-orthogonalize cur_av against all prior blocks (CGS2 for full machine precision).
                col_norms = np.linalg.norm(cur_av, axis=0)
                col_max = float(col_norms.max(initial=0.0))
                if not (col_max > 0.0):
                    break
                rem = cur_av.copy()
                for vb in v_blocks:
                    rem -= vb @ (vb.T @ rem)
                for vb in v_blocks:
                    rem -= vb @ (vb.T @ rem)
                floor = max(1e-12 * max(trace, 1e-30), 1e-12 * col_max)
                keep = np.linalg.norm(rem, axis=0) > np.maximum(1e-12 * col_norms, floor)
                if not np.any(keep):
                    break
                u_r, s_r, _ = np.linalg.svd(rem[:, keep], full_matrices=False)
                q_next = u_r[:, s_r > max(1e-12 * float(s_r[0]), floor)]
                if q_next.shape[1] == 0:
                    break
                for vb in v_blocks:
                    q_next = q_next - vb @ (vb.T @ q_next)
                q_next = q_next[:, np.linalg.norm(q_next, axis=0) > 0.5]
                q_next = _orthonormalize_cols(q_next)
                if q_next.shape[1] == 0:
                    break
                av_next = (c @ (c.T @ q_next)) / scale
                v_blocks.append(q_next)
                av_blocks.append(av_next)
                cur_av = av_next
                if sum(b.shape[1] for b in v_blocks) >= 18:
                    break
            V = np.hstack(v_blocks)
            AV = np.hstack(av_blocks)
            H = V.T @ AV
            H = 0.5 * (H + H.T)
            vals, u = np.linalg.eigh(H)
            k_take = min(keep_k, vals.size)
            u_top = u[:, -k_take:]
            q = V @ u_top
            aw = AV @ u_top
            probe_vecs = q
            if vals.size >= 2:
                best_vals = vals[-2:]
                best_vecs = q[:, -2:]
                res = np.linalg.norm(aw[:, -2:] - best_vecs * best_vals[None, :], axis=0)
            else:
                best_vals = np.array([0.0, float(vals[0])], dtype=np.float64)
                best_vecs = np.column_stack((np.zeros(n, dtype=np.float64), q[:, 0]))
                res = np.linalg.norm(aw - q * vals[None, :], axis=0)
            if float(res.max()) <= res_tol:
                break
            if len(v_blocks) == 1:
                break
    alt = np.where(active, 1.0 - 2.0 * (np.arange(n) & 1), 0.0)
    d_norm = diag / d_max if d_max > 0.0 else np.zeros_like(diag, dtype=np.float64)
    all_active = bool(np.all(active))
    extra_raw = [
        np.where(active, 1.0 + het + d_norm, 0.0)[:, None],
        np.where(active, het, 0.0)[:, None],
        np.where(active, d_norm, 0.0)[:, None],
        alt[:, None],
    ]
    if top_cols.size > 0:
        tc = c[:, top_cols]
        extra_raw.append(tc if all_active else np.where(active[:, None], tc, 0.0))
    if seed_vecs is not None and seed_vecs.size > 0:
        sv = np.asarray(seed_vecs, dtype=np.float64)
        if sv.ndim == 1:
            sv = sv[:, None]
        extra_raw.append(sv if all_active else np.where(active[:, None], sv, 0.0))
    final_parts = [probe_vecs] if probe_vecs.shape[1] > 0 else []
    for block in extra_raw:
        norms = np.linalg.norm(block, axis=0)
        keep = norms > 0.0
        if np.any(keep):
            final_parts.append(block[:, keep] / norms[keep][None, :])
    if final_parts:
        return _rayleigh_ritz_top2(c, scale, np.hstack(final_parts))
    return best_vals, best_vecs


def _spectral_starts(g: np.ndarray, observed: np.ndarray, weight: np.ndarray, calls: np.ndarray,
                     unobserved: np.ndarray, starts: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Deterministic sample-order-, 0/1-swap-, and mirror-invariant initial state shares from the centered
    expected-dosage GRM ``K = (c @ c.T) / max(1, M)``, together with per-sample expected ALT dosage ``d``."""
    n_samples, n_sites = g.shape[0], g.shape[1]
    n_starts = max(1, int(starts))
    g_sum = np.maximum(g.sum(axis=2, keepdims=True), _TINY)
    post = g / g_sum
    d = post[..., 1] + 2.0 * post[..., 2]
    het = np.where(unobserved, 0.0, (weight * post[..., 1]).sum(axis=1) / calls)
    site_obs = weight.sum(axis=0)
    site_mean = np.where(site_obs > 0.0, (weight * d).sum(axis=0) / np.maximum(site_obs, 1.0), 1.0)
    c = np.where(observed, d - site_mean[None, :], 0.0)
    active = ~unobserved
    if n_samples == 0:
        return [np.empty((0, 3), dtype=np.float64) for _ in range(n_starts)], d
    scale = float(max(1, n_sites))
    if n_samples <= 64:
        gram = (c @ c.T) / scale
        gram = 0.5 * (gram + gram.T)
        if np.trace(gram) <= 0.0:
            # No contrast identifies an eigenvector. A coordinate basis would single out a sample.
            eigvals = np.zeros(2, dtype=np.float64)
            eigvecs = np.zeros((n_samples, 2), dtype=np.float64)
        else:
            eigvals, eigvecs = np.linalg.eigh(gram)
    else:
        diag = np.einsum("ij,ij->i", c, c) / scale
        trace = float(diag.sum())
        rank_bound = max(1, min(int(active.sum()), n_sites))
        if trace <= 0.0:
            eigvals = np.zeros(2, dtype=np.float64)
            eigvecs = np.zeros((n_samples, 2), dtype=np.float64)
        else:
            d_max = float(diag.max())
            op = LinearOperator(
                (n_samples, n_samples),
                matvec=lambda v: (c @ (c.T @ v)) / scale,
                dtype=np.float64,
            )
            tol_tr = 1e-9 * max(trace, 1e-12)
            norm_scale = math.sqrt(d_max * scale)

            def _non_null(vec: np.ndarray) -> np.ndarray | None:
                vn = float(np.linalg.norm(vec))
                if vn == 0.0 or float(np.linalg.norm(c.T @ vec)) <= 1e-12 * vn * norm_scale:
                    return None
                return vec

            def _try_eigsh(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
                try:
                    vals, vecs = eigsh(op, k=2, which="LA", v0=vec, tol=1e-10, maxiter=1000)
                except (ArpackNoConvergence, ArpackError, RuntimeError, ValueError):
                    return None
                if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(vecs))):
                    return None
                order = np.argsort(vals)
                return vals[order], vecs[:, order]

            # Try the symmetry-invariant seed first, then a deterministic probe seed to escape invariant subspaces
            # (keeping the invariant seed's result on ties so degenerate spectra remain sample-order invariant).
            v0_inv = _non_null(np.where(active, 1.0 + het + diag / d_max, 0.0))
            if v0_inv is None:
                v0_inv = _non_null(np.where(active, c.sum(axis=1), 0.0))
            v0_rng = np.random.default_rng(_SPECTRAL_PROBE_SEED).standard_normal(n_samples)
            v0_rng[~active] = 0.0
            v0_rng_ok = _non_null(v0_rng)

            eigvals = eigvecs = None
            for seed_v in (v0_inv, v0_rng_ok):
                if seed_v is None:
                    continue
                cand = _try_eigsh(seed_v)
                if cand is None:
                    continue
                c_vals, c_vecs = cand
                if eigvals is None or eigvecs is None:
                    eigvals, eigvecs = c_vals, c_vecs
                elif (
                    float(c_vals[-1]) > float(eigvals[-1]) + tol_tr
                    or float(c_vals[-2]) > float(eigvals[-2]) + tol_tr
                    or _max_orth_rayleigh(c, scale, eigvecs, c_vecs, steps=1) > float(eigvals[-2]) + tol_tr
                ):
                    eigvals, eigvecs = _rayleigh_ritz_top2(c, scale, np.hstack((eigvecs, c_vecs)))

            col_norm2 = np.einsum("ij,ij->j", c, c)
            k_col = min(4, n_sites)
            if k_col == 0:
                top_cols = np.empty(0, dtype=np.int64)
            else:
                raw_top = np.argpartition(-col_norm2, k_col - 1)[:k_col] if n_sites > k_col else np.arange(n_sites)
                raw_top = raw_top[col_norm2[raw_top] > 0.0]
                top_cols = raw_top[np.argsort(-col_norm2[raw_top], kind="stable")].astype(np.int64)

            valid = False
            if eigvals is not None and eigvecs is not None:
                l1_floor = trace / rank_bound
                l2_floor = max(0.0, trace - float(eigvals[-1])) / max(1, rank_bound - 1) if rank_bound >= 2 else 0.0
                if float(eigvals[-1]) >= l1_floor - tol_tr and float(eigvals[-2]) >= l2_floor - tol_tr:
                    alt = np.where(active, 1.0 - 2.0 * (np.arange(n_samples) & 1), 0.0)
                    probe_parts = [alt[:, None], v0_rng[:, None]]
                    if top_cols.size > 0:
                        probe_parts.append(c[:, top_cols])
                    probes = np.hstack(probe_parts)
                    valid = (
                        _max_orth_rayleigh(c, scale, eigvecs, probes, steps=2, min_norm=1e-11 * max(trace, 1e-30))
                        <= float(eigvals[-2]) + tol_tr
                    )
            if not valid:
                eigvals, eigvecs = _block_subspace_top2(
                    c, scale, active, het, diag, d_max, trace, top_cols, seed_vecs=eigvecs
                )
    u1 = _canonical_sign(eigvecs[:, -1], het, active)
    has_u2 = n_samples >= 2 and float(eigvals[-2]) > 1e-12
    u2 = _canonical_sign(eigvecs[:, -2], het, active) if has_u2 else u1
    q1, z1 = _unit_coord(u1, active), _zscore(u1, active)
    q2, z2 = _unit_coord(u2, active), _zscore(u2, active)
    h_norm = _unit_coord(het, active)
    inits: list[np.ndarray] = []
    for idx in range(n_starts):
        if idx == 0:
            z = _hwe_shares(q1)
        elif idx == 1:
            z = _het_shares(_sigmoid(2.0 * z1), h_norm)
        elif idx == 2:
            z = _hwe_shares(q2) if has_u2 else _hwe_shares(_sigmoid(3.5 * z1))
        elif idx == 3:
            z = _het_shares(_sigmoid(1.5 * (z1 + z2)), h_norm) if has_u2 else _het_shares(q1, h_norm)
        elif idx == 4:
            z = _het_shares(_sigmoid(1.5 * (z1 - z2)), h_norm) if has_u2 else _hwe_shares(_sigmoid(1.0 * z1))
        else:
            step = idx - 4
            denom = n_starts - 4
            theta = math.pi * float(step) / float(denom)
            blend = math.cos(theta) * z1 + math.sin(theta) * z2 if has_u2 else (0.5 + 0.5 * step) * z1
            q_b = _sigmoid(2.0 * blend)
            z = _hwe_shares(q_b) if (min(step, denom - step) % 2 == 1) else _het_shares(q_b, h_norm)
        if np.any(unobserved):
            z[unobserved] = 1.0 / 3.0
        inits.append(z)
    return inits, d


def _fit(g, observed, *, starts, iterations, tolerance, clip):
    """(z [N, 3], frequencies [2, S], log likelihood, iterations, every start's log likelihood): the EM over the
    samples' state shares and the sites' source frequencies, best of ``starts`` deterministic spectral starts, each
    until its log likelihood gains less than ``tolerance`` (relative) or for ``iterations``. Initialization is
    sample-order-, 0/1-swap-, and mirror-invariant (A10-S02: retired dead seed parameter)."""
    weight = observed.astype(np.float64)
    raw_calls = weight.sum(axis=1)
    calls = np.maximum(raw_calls, 1.0)
    unobserved = raw_calls <= 0.0
    inits, d = _spectral_starts(g, observed, weight, calls, unobserved, starts)
    p_dose = 0.5 * d
    one_minus_p = 1.0 - p_dose
    g_ro = _ro_array(g, np.float64)
    obs_ro = _ro_array(observed, np.bool_)
    mass_buf = np.empty((g_ro.shape[0], 3), dtype=np.float64)
    alt_buf = np.empty((2, g_ro.shape[1]), dtype=np.float64)
    ref_buf = np.empty((2, g_ro.shape[1]), dtype=np.float64)
    n_tiles = max(1, (g_ro.shape[1] + _EM_TILE - 1) // _EM_TILE)
    best, logliks = None, []
    with bounded_team(n_tiles):
        for z_init in inits:
            z = z_init.copy()
            w_a = z[:, 0] + 0.5 * z[:, 1]
            w_b = z[:, 2] + 0.5 * z[:, 1]
            alt0 = np.stack(
                ((weight * w_a[:, None] * p_dose).sum(axis=0), (weight * w_b[:, None] * p_dose).sum(axis=0)),
                axis=0,
            )
            ref0 = np.stack(
                ((weight * w_a[:, None] * one_minus_p).sum(axis=0), (weight * w_b[:, None] * one_minus_p).sum(axis=0)),
                axis=0,
            )
            f = _frequencies(alt0, ref0, clip)
            previous, used = -np.inf, 0
            for step in range(1, int(iterations) + 1):
                used = step
                loglik = float(
                    _expectations_kernel(
                        g_ro, obs_ro, _ro_array(z, np.float64), _ro_array(f[0], np.float64),
                        _ro_array(f[1], np.float64), mass_buf, alt_buf, ref_buf,
                    )
                )
                z = mass_buf / calls[:, None]
                if np.any(unobserved):
                    z[unobserved] = 1.0 / 3.0
                f = _frequencies(alt_buf, ref_buf, clip)
                if loglik - previous <= tolerance * abs(loglik):
                    break
                previous = loglik
            loglik = float(
                _expectations_kernel(
                    g_ro, obs_ro, _ro_array(z, np.float64), _ro_array(f[0], np.float64),
                    _ro_array(f[1], np.float64), mass_buf, alt_buf, ref_buf,
                )
            )
            logliks.append(loglik)
            if best is None or loglik > best[2] + 1e-12 * max(1.0, abs(best[2])):
                best = (z, f, loglik, used)
    return (*best, tuple(logliks))


@kernel(
    overloads="f32[3]:ro|f64[3]:ro, b[2]:ro, f64[2]:ro, f64[2]:ro, b, i64, f64, f64[2]",
    parallel=True, cache=True, nogil=True,
)
def _site_frequencies_kernel(g, observed, z, start, use_dosage_init, iterations, clip, out):
    """Site-parallel zero-temporary EM for source allele frequencies at fixed sample state shares ``z``."""
    N, M = g.shape[0], g.shape[1]
    hi_clip = 1.0 - clip
    for m in numba.prange(M):
        if use_dosage_init:
            alt0 = 0.0
            ref0 = 0.0
            alt1 = 0.0
            ref1 = 0.0
            for n in range(N):
                if not observed[n, m]:
                    continue
                g0 = float(g[n, m, 0])
                g1 = float(g[n, m, 1])
                g2 = float(g[n, m, 2])
                gs = g0 + g1 + g2
                if gs < _TINY:
                    gs = _TINY
                p_dose = (0.5 * g1 + g2) / gs
                one_m_p = 1.0 - p_dose
                wa = z[n, 0] + 0.5 * z[n, 1]
                wb = z[n, 2] + 0.5 * z[n, 1]
                alt0 += wa * p_dose
                ref0 += wa * one_m_p
                alt1 += wb * p_dose
                ref1 += wb * one_m_p
            m0 = alt0 + ref0
            m1 = alt1 + ref1
            mt = m0 + m1
            pooled = (alt0 + alt1) / (mt if mt > _TINY else _TINY) if mt > 1e-9 else 0.5
            a = alt0 / (m0 if m0 > _TINY else _TINY) if m0 > 1e-9 else pooled
            b = alt1 / (m1 if m1 > _TINY else _TINY) if m1 > 1e-9 else pooled
            if a < clip:
                a = clip
            elif a > hi_clip:
                a = hi_clip
            if b < clip:
                b = clip
            elif b > hi_clip:
                b = hi_clip
        else:
            a = start[0, m]
            b = start[1, m]
        for _ in range(iterations):
            one_m_a = 1.0 - a
            one_m_b = 1.0 - b
            f00 = one_m_a * one_m_a
            f01 = a * one_m_a
            f02 = a * a
            f10 = one_m_a * one_m_b
            f1a = a * one_m_b
            f1b = one_m_a * b
            f12 = a * b
            f20 = one_m_b * one_m_b
            f21 = b * one_m_b
            f22 = b * b
            alt0 = 0.0
            ref0 = 0.0
            alt1 = 0.0
            ref1 = 0.0
            for n in range(N):
                if not observed[n, m]:
                    continue
                g0 = float(g[n, m, 0])
                g1 = float(g[n, m, 1])
                g2 = float(g[n, m, 2])
                j0_00 = f00 * g0
                j0_10 = f01 * g1
                j0_11 = f02 * g2
                l0 = j0_00 + 2.0 * j0_10 + j0_11
                q0 = z[n, 0] * l0
                j1_00 = f10 * g0
                j1_10 = f1a * g1
                j1_01 = f1b * g1
                j1_11 = f12 * g2
                l1 = j1_00 + j1_10 + j1_01 + j1_11
                q1 = z[n, 1] * l1
                j2_00 = f20 * g0
                j2_10 = f21 * g1
                j2_11 = f22 * g2
                l2 = j2_00 + 2.0 * j2_10 + j2_11
                q2 = z[n, 2] * l2
                tot = q0 + q1 + q2
                if tot < _TINY:
                    tot = _TINY
                inv_tot = 1.0 / tot
                r0 = q0 * inv_tot
                r1 = q1 * inv_tot
                r2 = q2 * inv_tot
                d0 = (j0_10 + j0_11) / (l0 if l0 > _TINY else _TINY)
                d1a = (j1_10 + j1_11) / (l1 if l1 > _TINY else _TINY)
                d1b = (j1_01 + j1_11) / (l1 if l1 > _TINY else _TINY)
                d2 = (j2_10 + j2_11) / (l2 if l2 > _TINY else _TINY)
                alt0 += 2.0 * r0 * d0 + r1 * d1a
                ref0 += 2.0 * r0 * (1.0 - d0) + r1 * (1.0 - d1a)
                alt1 += 2.0 * r2 * d2 + r1 * d1b
                ref1 += 2.0 * r2 * (1.0 - d2) + r1 * (1.0 - d1b)
            m0 = alt0 + ref0
            m1 = alt1 + ref1
            mt = m0 + m1
            pooled = (alt0 + alt1) / (mt if mt > _TINY else _TINY) if mt > 1e-9 else 0.5
            a = alt0 / (m0 if m0 > _TINY else _TINY) if m0 > 1e-9 else pooled
            b = alt1 / (m1 if m1 > _TINY else _TINY) if m1 > 1e-9 else pooled
            if a < clip:
                a = clip
            elif a > hi_clip:
                a = hi_clip
            if b < clip:
                b = clip
            elif b > hi_clip:
                b = hi_clip
        out[0, m] = a
        out[1, m] = b


def _site_frequencies(g, observed, z, start, iterations, clip):
    """float64 [2, M]: EM of every site's source frequencies at fixed sample shares z, from ``start`` [2, M]
    (or each site's own z-weighted expected ALT dosage when ``start`` is None)."""
    n_sites = g.shape[1]
    out = np.empty((2, n_sites), dtype=np.float64)
    if n_sites == 0:
        return out
    g_arr = np.asarray(g)
    g_ro = _ro_array(g_arr, np.float32 if g_arr.dtype == np.float32 else np.float64)
    obs_ro = _ro_array(observed, np.bool_)
    z_ro = _ro_array(z, np.float64)
    use_dosage_init = start is None
    start_ro = _ro_array(np.empty((2, 0), dtype=np.float64) if use_dosage_init else start, np.float64)
    with bounded_team(n_sites):
        _site_frequencies_kernel(g_ro, obs_ro, z_ro, start_ro, use_dosage_init, int(iterations), float(clip), out)
    return out


def configuration_laws(frequencies: np.ndarray) -> np.ndarray:
    """float64 [3, M, G]: each ancestry state's law over the configurations at source frequencies [2, M] (zero
    outside the state's own configurations)."""
    a, b = frequencies[0], frequencies[1]
    out = np.zeros((3, len(a), len(CONFIGURATIONS)))
    out[0, :, 0], out[0, :, 1], out[0, :, 2] = (1 - a) ** 2, 2 * a * (1 - a), a * a
    out[1, :, 3], out[1, :, 4], out[1, :, 5], out[1, :, 6] = (1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b
    out[2, :, 7], out[2, :, 8], out[2, :, 9] = (1 - b) ** 2, 2 * b * (1 - b), b * b
    return out


@kernel(overloads="f64[3], f64[2], f64[1], f64, f64[3], f64[3]", parallel=True, cache=True, nogil=True)
def local_states(emission, shares, coordinates, rate, others, smoothed):
    """Per sample n, the three-state ancestry chain along one contig: emission [N, M, 3] (each state's probability of
    the sample's reads at the site), start and redraw law shares[n], coordinates [M] in Morgans (stay with
    probability exp(-rate x distance), else redraw from the shares). others[n, i]: the state probabilities at site
    i given the sample's reads at every other site of the contig; smoothed[n, i]: given all of them."""
    N, M = emission.shape[0], emission.shape[1]
    if M == 0:
        return
    write_smoothed = smoothed.shape[0] == N and smoothed.shape[1] == M
    for n in numba.prange(N):
        z = shares[n]
        predicted = np.empty((M, 3))
        backward = np.empty((M, 3))
        filtered = np.empty(3)
        for i in range(M):
            if i == 0:
                for s in range(3):
                    predicted[i, s] = z[s]
            else:
                stay = np.exp(-rate * (coordinates[i] - coordinates[i - 1]))
                for s in range(3):
                    predicted[i, s] = stay * filtered[s] + (1.0 - stay) * z[s]
            total = 0.0
            for s in range(3):
                filtered[s] = predicted[i, s] * emission[n, i, s]
                total += filtered[s]
            if total <= 0.0:
                for s in range(3):
                    filtered[s] = predicted[i, s]
            else:
                for s in range(3):
                    filtered[s] /= total
        for s in range(3):
            backward[M - 1, s] = 1.0
        for i in range(M - 2, -1, -1):
            stay = np.exp(-rate * (coordinates[i + 1] - coordinates[i]))
            mixed = 0.0
            for s in range(3):
                mixed += z[s] * emission[n, i + 1, s] * backward[i + 1, s]
            top = 0.0
            for s in range(3):
                backward[i, s] = stay * emission[n, i + 1, s] * backward[i + 1, s] + (1.0 - stay) * mixed
                if backward[i, s] > top:
                    top = backward[i, s]
            if top > 0.0:
                for s in range(3):
                    backward[i, s] /= top
            else:
                for s in range(3):
                    backward[i, s] = 1.0
        for i in range(M):
            total = 0.0
            for s in range(3):
                others[n, i, s] = predicted[i, s] * backward[i, s]
                total += others[n, i, s]
            if write_smoothed:
                both = 0.0
                for s in range(3):
                    others[n, i, s] = others[n, i, s] / total if total > 0.0 else z[s]
                    smoothed[n, i, s] = others[n, i, s] * emission[n, i, s]
                    both += smoothed[n, i, s]
                for s in range(3):
                    smoothed[n, i, s] = smoothed[n, i, s] / both if both > 0.0 else others[n, i, s]
            else:
                for s in range(3):
                    others[n, i, s] = others[n, i, s] / total if total > 0.0 else z[s]


@kernel(overloads="f64[3], f64[2], f64[1], f64, i64[2], f64[2]", parallel=True, cache=True, nogil=True)
def state_logliks(emission, shares, gaps, rate, ranges, out):
    """out[r, n] = the log-likelihood of sample n's reads over sites ranges[r] = [lo, hi) under its own ancestry
    chain (local_states' chain: start and redraw law shares[n]; gaps[i] the Morgans from site i - 1, infinite at a
    contig's first site). A range starts from the redraw law."""
    N = emission.shape[0]
    for n in numba.prange(N):
        z = shares[n]
        p = np.zeros(3)  # read at a range's first site as 0 * p: uninitialised memory there gave NaN (4.22 FLAKY-NAN)
        for r in range(ranges.shape[0]):
            total = 0.0
            for i in range(ranges[r, 0], ranges[r, 1]):
                stay = 0.0 if i == ranges[r, 0] else np.exp(-rate * gaps[i])
                norm = 0.0
                for s in range(3):
                    p[s] = (stay * p[s] + (1.0 - stay) * z[s]) * emission[n, i, s]
                    norm += p[s]
                if norm <= 0.0:
                    total += -690.0
                    for s in range(3):
                        p[s] = z[s]
                else:
                    total += np.log(norm)
                    for s in range(3):
                        p[s] /= norm
            out[r, n] = total


@kernel(overloads="f64[3], f64[1], f64[1], f64, i64[2], f64[4]", parallel=True, cache=True, nogil=True)
def transmission_logliks(emission, types, gaps, rate, ranges, out):
    """out[r, n, a, b] = the log-likelihood of sample n's reads over sites ranges[r] when it received one homologue
    from a parent whose transmitted homologues have share types[a] of source B and one from a parent of share
    types[b]. Each received homologue's source is a two-state chain along the map (redrawn at ``rate`` per Morgan
    from (1 - share, share); a first-generation hybrid's gamete switches source at each crossover, a pure parent's
    never), the two chains independent; the sample's ancestry state is their pair. gaps as in state_logliks."""
    N, T = emission.shape[0], types.shape[0]
    for n in numba.prange(N):
        p = np.empty((2, 2))
        q = np.empty((2, 2))
        for r in range(ranges.shape[0]):
            for a in range(T):
                for b in range(a, T):
                    ha, hb = types[a], types[b]
                    total = 0.0
                    for i in range(ranges[r, 0], ranges[r, 1]):
                        stay = 0.0 if i == ranges[r, 0] else np.exp(-rate * gaps[i])
                        if stay > 0.0:
                            all_ = p[0, 0] + p[0, 1] + p[1, 0] + p[1, 1]
                            for x in range(2):
                                wx = ha if x == 1 else 1.0 - ha
                                for y in range(2):
                                    wy = hb if y == 1 else 1.0 - hb
                                    q[x, y] = (
                                        stay * stay * p[x, y]
                                        + stay * (1.0 - stay) * (wx * (p[0, y] + p[1, y]) + wy * (p[x, 0] + p[x, 1]))
                                        + (1.0 - stay) * (1.0 - stay) * wx * wy * all_
                                    )
                        else:
                            for x in range(2):
                                for y in range(2):
                                    q[x, y] = (ha if x == 1 else 1.0 - ha) * (hb if y == 1 else 1.0 - hb)
                        norm = 0.0
                        for x in range(2):
                            for y in range(2):
                                p[x, y] = q[x, y] * emission[n, i, x + y]
                                norm += p[x, y]
                        if norm <= 0.0:
                            total += -690.0
                            for x in range(2):
                                for y in range(2):
                                    p[x, y] = q[x, y]
                        else:
                            total += np.log(norm)
                            for x in range(2):
                                for y in range(2):
                                    p[x, y] /= norm
                    out[r, n, a, b] = total
                    out[r, n, b, a] = total


def _sample_type_weights(sample_shares: np.ndarray, types: np.ndarray) -> np.ndarray:
    """float64 [N, T]: continuous piecewise-linear interpolation weights of each sample's hybrid index
    (``share[1] / 2 + share[2]``) onto the sorted transmitted-share grid ``types`` (D03-27).

    Exact one-hot at every grid knot, Lipschitz continuous across every interval (eliminating the discrete
    ``argmin`` cliff at midpoints like ``0.125`` and ``0.875``), and symmetric under source A <-> B exchange.
    """
    n = int(sample_shares.shape[0])
    t_len = int(len(types))
    out = np.zeros((n, t_len), dtype=np.float64)
    if n == 0 or t_len == 0:
        return out
    if t_len == 1:
        out[:, 0] = 1.0
        return out
    index = np.clip(sample_shares[:, 1] * 0.5 + sample_shares[:, 2], float(types[0]), float(types[-1]))
    hi = np.clip(np.searchsorted(types, index, side="right"), 1, t_len - 1)
    lo = hi - 1
    span = types[hi] - types[lo]
    frac = np.clip(np.where(span > 0.0, (index - types[lo]) / np.maximum(span, _TINY), 0.0), 0.0, 1.0)
    rows = np.arange(n, dtype=np.int64)
    out[rows, lo] = 1.0 - frac
    out[rows, hi] = frac
    return out


def composition(emission, sample_shares, gaps, ranges, shares, classes, rate):
    """(float64 [R, N, T, T], class types int64 [K], sample type weights float64 [N, T], transmitted shares [T]).

    The first array is, for each site range and sample, the log-likelihood ratio of the sample's reads between
    having received homologues of transmitted shares (types[a], types[b]) and its own ancestry chain: what the
    sample's ancestry along the map says about its parents' classes, counted at the scale of its ancestry blocks
    (not per site). A class transmits homologues of share (m1 + m2) / 2; a sequenced sample transmits its own
    continuous hybrid index, linearly interpolated onto ``types``."""
    shares = np.asarray(shares, dtype=np.float64)
    transmitted = (shares[classes[:, 0]] + shares[classes[:, 1]]) / 2.0
    types = np.unique(transmitted)
    class_type = np.searchsorted(types, transmitted).astype(np.int64)
    sample_type = _sample_type_weights(np.asarray(sample_shares, dtype=np.float64), types)
    ranges = np.ascontiguousarray(ranges, dtype=np.int64).reshape(-1, 2)
    out = np.empty((len(ranges), emission.shape[0], len(types), len(types)))
    own = np.empty((len(ranges), emission.shape[0]))
    transmission_logliks(emission, np.ascontiguousarray(types), gaps, rate / 2.0, ranges, out)
    state_logliks(emission, np.ascontiguousarray(sample_shares), gaps, rate, ranges, own)
    return out - own[:, :, None, None], class_type, sample_type, types


class CompositionAccumulator:
    """Stream ``composition`` across contigs and sample chunks without allocating genome-wide ``ancestry_emission``.

    Every contig boundary resets the Markov chain (``gaps[lo] = inf``), so each contig's contribution to every
    overlapping support range ``[r_lo, r_hi)`` is strictly additive over its clamped local sub-range.
    """

    def __init__(self, n_samples: int, ranges, sample_shares, shares, classes, rate: float):
        shares_arr = np.asarray(shares, dtype=np.float64)
        transmitted = (shares_arr[classes[:, 0]] + shares_arr[classes[:, 1]]) / 2.0
        self.types = np.require(np.unique(transmitted), dtype=np.float64, requirements=("C", "W"))
        self.class_type = np.searchsorted(self.types, transmitted).astype(np.int64)
        self.sample_shares = np.ascontiguousarray(sample_shares, dtype=np.float64)
        self.sample_type = _sample_type_weights(self.sample_shares, self.types)
        self.spans = [(int(a), int(b)) for a, b in ranges]
        self.rate = float(rate)
        n_ranges = len(self.spans)
        n_types = len(self.types)
        self.out = np.zeros((n_ranges, int(n_samples), n_types, n_types), dtype=np.float64)
        self.own = np.zeros((n_ranges, int(n_samples)), dtype=np.float64)

    def prepare_contig(self, lo: int, coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(coordinates)
        hi = lo + m
        active: list[int] = []
        local: list[tuple[int, int]] = []
        for r, (r_lo, r_hi) in enumerate(self.spans):
            a = max(r_lo, lo) - lo
            b = min(r_hi, hi) - lo
            if b > a:
                active.append(r)
                local.append((a, b))
        active_arr = np.asarray(active, dtype=np.int64)
        local_spans = (
            np.ascontiguousarray(local, dtype=np.int64).reshape(-1, 2)
            if local
            else np.empty((0, 2), dtype=np.int64)
        )
        local_gaps = np.empty(m, dtype=np.float64)
        if m:
            local_gaps[0] = np.inf
            if m > 1:
                local_gaps[1:] = np.diff(coordinates)
        return active_arr, local_spans, local_gaps

    def add_chunk(
        self,
        prepared: tuple[np.ndarray, np.ndarray, np.ndarray],
        s_lo: int,
        s_hi: int,
        emission: np.ndarray,
    ) -> None:
        active_arr, local_spans, local_gaps = prepared
        ns = s_hi - s_lo
        if not len(active_arr) or ns <= 0 or emission.shape[1] == 0:
            return
        em_w = np.require(emission, dtype=np.float64, requirements=("C", "W"))
        shares_c = np.require(self.sample_shares[s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
        chunk_out = np.empty((len(active_arr), ns, len(self.types), len(self.types)), dtype=np.float64)
        chunk_own = np.empty((len(active_arr), ns), dtype=np.float64)
        with bounded_team(ns):
            transmission_logliks(em_w, self.types, local_gaps, self.rate / 2.0, local_spans, chunk_out)
            state_logliks(em_w, shares_c, local_gaps, self.rate, local_spans, chunk_own)
        self.out[active_arr, s_lo:s_hi] += chunk_out
        self.own[active_arr, s_lo:s_hi] += chunk_own

    def add_contig(self, lo: int, emission: np.ndarray, coordinates: np.ndarray) -> None:
        n, m = int(emission.shape[0]), int(emission.shape[1])
        if n == 0 or m == 0:
            return
        prepared = self.prepare_contig(lo, np.ascontiguousarray(coordinates, dtype=np.float64))
        if not len(prepared[0]):
            return
        step = max(1, int(_rel_params.ANCESTRY_CHUNK_BYTES) // max(1, m * 24))
        for s_lo in range(0, n, step):
            s_hi = min(n, s_lo + step)
            self.add_chunk(prepared, s_lo, s_hi, emission[s_lo:s_hi])

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.out - self.own[:, :, None, None], self.class_type, self.sample_type


def _two_allele_weights(t1: float, t2: float) -> tuple[float, float, float]:
    return (1.0 - t1) * (1.0 - t2), t1 * (1.0 - t2) + t2 * (1.0 - t1), t1 * t2


def _build_child_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact linear coefficients of g=(g0, g1, g2) and error indicator for the 55 symmetric pairs."""
    g_len = len(CONFIGURATIONS)
    n_pairs = (g_len * (g_len + 1)) // 2
    coeff = np.zeros((n_pairs, 3, 3), dtype=np.float64)
    err_flag = np.zeros((n_pairs, 3), dtype=np.float64)
    pair_u = np.empty(n_pairs, dtype=np.int64)
    pair_v = np.empty(n_pairs, dtype=np.int64)
    idx = 0
    for hu, (_, _, ua, ub) in enumerate(CONFIGURATIONS):
        for hv in range(hu, g_len):
            _, _, va, vb = CONFIGURATIONS[hv]
            pair_u[idx] = hu
            pair_v[idx] = hv
            if ua is not None and va is not None:
                coeff[idx, 0] = _two_allele_weights(ua, va)
            else:
                err_flag[idx, 0] = 1.0
            if ub is not None and vb is not None:
                coeff[idx, 2] = _two_allele_weights(ub, vb)
            else:
                err_flag[idx, 2] = 1.0
            w1 = float(_GIVES_A[hu] * (1.0 - _GIVES_A[hv]))
            w2 = float((1.0 - _GIVES_A[hu]) * _GIVES_A[hv])
            w_tot = w1 + w2
            if w_tot > 0.0:
                if w1 > 0.0:
                    assert ua is not None and vb is not None
                    c1 = _two_allele_weights(ua, vb)
                    coeff[idx, 1, 0] += (w1 / w_tot) * c1[0]
                    coeff[idx, 1, 1] += (w1 / w_tot) * c1[1]
                    coeff[idx, 1, 2] += (w1 / w_tot) * c1[2]
                if w2 > 0.0:
                    assert ub is not None and va is not None
                    c2 = _two_allele_weights(ub, va)
                    coeff[idx, 1, 0] += (w2 / w_tot) * c2[0]
                    coeff[idx, 1, 1] += (w2 / w_tot) * c2[1]
                    coeff[idx, 1, 2] += (w2 / w_tot) * c2[2]
            else:
                err_flag[idx, 1] = 1.0
            idx += 1
    for arr in (coeff, err_flag, pair_u, pair_v):
        arr.setflags(write=False)
    return coeff, err_flag, pair_u, pair_v


_CHILD_COEFF, _CHILD_ERR, _CHILD_U, _CHILD_V = _build_child_tables()
PACKED_PAIR_COUNT = len(_CHILD_U)


def _build_child_basis_indices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map each of the 55 symmetric pairs' 3 state rows to one of 8 basis values of (g0, g1, g2, error),
    plus unpacked column (0..99) -> packed pair index (0..54) for O(1) scattered element evaluation."""
    basis_spec = (
        (0.0, 0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.5, 0.5, 0.0, 0.0),
        (0.0, 0.5, 0.5, 0.0),
        (0.5, 0.0, 0.5, 0.0),
        (0.25, 0.5, 0.25, 0.0),
    )
    n_pairs = len(_CHILD_U)
    b0 = np.empty(n_pairs, dtype=np.int64)
    b1 = np.empty(n_pairs, dtype=np.int64)
    b2 = np.empty(n_pairs, dtype=np.int64)
    lookup = {spec: i for i, spec in enumerate(basis_spec)}
    for idx in range(n_pairs):
        for s_idx, dst in ((0, b0), (1, b1), (2, b2)):
            key = (
                float(_CHILD_COEFF[idx, s_idx, 0]),
                float(_CHILD_COEFF[idx, s_idx, 1]),
                float(_CHILD_COEFF[idx, s_idx, 2]),
                float(_CHILD_ERR[idx, s_idx]),
            )
            dst[idx] = lookup[key]
    g_len = len(CONFIGURATIONS)
    col_to_pair = np.empty(g_len * g_len, dtype=np.int64)
    for idx in range(n_pairs):
        u = int(_CHILD_U[idx])
        v = int(_CHILD_V[idx])
        col_to_pair[g_len * u + v] = idx
        col_to_pair[g_len * v + u] = idx
    for arr in (b0, b1, b2, col_to_pair):
        arr.setflags(write=False)
    return b0, b1, b2, col_to_pair


_CHILD_B0, _CHILD_B1, _CHILD_B2, _CHILD_COL_TO_PAIR = _build_child_basis_indices()


@kernel(
    overloads="f64[3]:ro, f64[3]:ro, b[2]:ro, i64[1]:ro*5, f64, f64, i64, b, f64[3]",
    parallel=True, cache=True, nogil=True,
)
def _child_terms_kernel(g, states, observed, b0_idx, b1_idx, b2_idx, pair_u, pair_v, error, floor, col_offset, packed, out):
    """Single-pass sample-parallel child_terms exploiting (hu, hv) symmetry and the 8-basis form."""
    N, M = g.shape[0], g.shape[1]
    G = 10
    n_pairs = len(pair_u)
    width = n_pairs if packed else G * G
    for n in numba.prange(N):
        basis = np.empty(8, dtype=np.float64)
        basis[0] = error
        for m in range(M):
            dest = col_offset + m
            if not observed[n, m]:
                for k in range(width):
                    out[n, dest, k] = 0.0
                continue
            g0 = g[n, m, 0]
            g1 = g[n, m, 1]
            g2 = g[n, m, 2]
            basis[1] = g0
            basis[2] = g1
            basis[3] = g2
            basis[4] = 0.5 * (g0 + g1)
            basis[5] = 0.5 * (g1 + g2)
            basis[6] = 0.5 * (g0 + g2)
            basis[7] = 0.25 * g0 + 0.5 * g1 + 0.25 * g2
            s0 = states[n, m, 0]
            s1 = states[n, m, 1]
            s2 = states[n, m, 2]
            for idx in range(n_pairs):
                term = s0 * basis[b0_idx[idx]] + s1 * basis[b1_idx[idx]] + s2 * basis[b2_idx[idx]]
                val = math.log(term if term > floor else floor)
                if packed:
                    out[n, dest, idx] = val
                else:
                    u = pair_u[idx]
                    v = pair_v[idx]
                    out[n, dest, G * u + v] = val
                    if u != v:
                        out[n, dest, G * v + u] = val


def child_terms(
    g: np.ndarray,
    states: np.ndarray,
    error: float,
    floor: float,
    observed: np.ndarray | None = None,
    *,
    packed: bool = False,
    out: np.ndarray | None = None,
    col_offset: int = 0,
) -> np.ndarray:
    """float64 [N, M, G x G] (or [N, M, G(G+1)/2] when ``packed=True``): each sample's log term for every pair of
    parental configurations (h_u, h_v): the probability of its reads (scaled likelihoods g [N, M, 3]) given the
    configurations and its own local ancestry state, averaged over ``states`` [N, M, 3] (its state probabilities from
    its other sites). Unobserved cells (``observed[n, m] == False``) emit exact 0.0 (neutral, matching 1-source
    ``family_terms``); when ``observed`` is omitted every cell is treated as observed. An A/A child received an A
    homologue from each parent, a B/B child a B homologue from each, an A/B child an A homologue from one and a B
    homologue from the other (both ways weighted by the parents' chances of giving them); a state the configurations
    cannot produce contributes ``error``."""
    G = len(CONFIGURATIONS)
    g_ro = _ro_array(g, np.float64)
    states_ro = _ro_array(states, np.float64)
    obs_ro = _ro_array(np.ones(g_ro.shape[:2], dtype=np.bool_) if observed is None else observed, np.bool_)
    width = PACKED_PAIR_COUNT if packed else G * G
    if out is None:
        out = np.empty(g_ro.shape[:2] + (width,), dtype=np.float64)
    if g_ro.shape[0] and g_ro.shape[1]:
        with bounded_team(g_ro.shape[0]):
            _child_terms_kernel(
                g_ro, states_ro, obs_ro, _CHILD_B0, _CHILD_B1, _CHILD_B2, _CHILD_U, _CHILD_V,
                float(error), float(floor), int(col_offset), bool(packed), out,
            )
    return out


@kernel(
    overloads=(
        "f32[3]:ro|f64[3]:ro, f64[3]:ro, b[2]:ro, i64[1]:ro*5, "
        "f64, f64, i64[1]:ro, i64[1]:ro, i64, i64, b, f64[3]"
    ),
    parallel=True, cache=True, nogil=True,
)
def _fill_family_sums_kernel(
    scaled, states, observed, b0_idx, b1_idx, b2_idx, pair_u, pair_v,
    error, floor, member_off, member_ids, c_lo, c_hi, packed, out,
):
    """Fill ``out[lf, 0 : c_hi - c_lo, width]`` with sums of packed-55 or unpacked-100 child terms.

    Uses the 8-basis linear form and guarded product-domain accumulation across members so each family-site
    takes ~1 math.log per configuration pair instead of 1 per member, and mirrors (u, v)/(v, u) once.
    """
    n_fams = len(member_off) - 1
    w = c_hi - c_lo
    G = 10
    n_pairs = len(pair_u)
    for job in numba.prange(n_fams * w):
        lf = job // w
        dm = job - lf * w
        m = c_lo + dm
        r_lo = member_off[lf]
        r_hi = member_off[lf + 1]
        basis = np.empty(8, dtype=np.float64)
        basis[0] = error
        prod = np.ones(n_pairs, dtype=np.float64)
        acc = np.zeros(n_pairs, dtype=np.float64)
        for r in range(r_lo, r_hi):
            s = member_ids[r]
            if not observed[s, m]:
                continue
            g0 = np.float64(scaled[s, m, 0])
            g1 = np.float64(scaled[s, m, 1])
            g2 = np.float64(scaled[s, m, 2])
            basis[1] = g0
            basis[2] = g1
            basis[3] = g2
            basis[4] = 0.5 * (g0 + g1)
            basis[5] = 0.5 * (g1 + g2)
            basis[6] = 0.5 * (g0 + g2)
            basis[7] = 0.25 * g0 + 0.5 * g1 + 0.25 * g2
            s0 = states[s, m, 0]
            s1 = states[s, m, 1]
            s2 = states[s, m, 2]
            for idx in range(n_pairs):
                term = s0 * basis[b0_idx[idx]] + s1 * basis[b1_idx[idx]] + s2 * basis[b2_idx[idx]]
                if term < floor:
                    term = floor
                if term < 1e-100 or term > 1e100:
                    acc[idx] += math.log(term)
                else:
                    p = prod[idx] * term
                    if p < 1e-150 or p > 1e150:
                        acc[idx] += math.log(p)
                        prod[idx] = 1.0
                    else:
                        prod[idx] = p
        for idx in range(n_pairs):
            pv = prod[idx]
            val = acc[idx] + (math.log(pv) if pv != 1.0 else 0.0)
            if packed:
                out[lf, dm, idx] = val
            else:
                u = pair_u[idx]
                v = pair_v[idx]
                out[lf, dm, G * u + v] = val
                if u != v:
                    out[lf, dm, G * v + u] = val


@kernel(
    overloads=(
        "f32[3]:ro|f64[3]:ro, f64[3]:ro, b[2]:ro, i64[1]:ro*4, "
        "f64, f64, b, i64[1]:ro*3, f64[1]"
    ),
    parallel=True, cache=True, nogil=True,
)
def _scatter_child_terms_kernel(
    scaled, states, observed, b0_idx, b1_idx, b2_idx, col_to_pair,
    error, floor, packed, r0, r1, r2, out,
):
    """Evaluate only the requested scattered (r0[k], r1[k], r2[k]) entries without materializing full rows."""
    n = len(r0)
    for k in numba.prange(n):
        s = r0[k]
        m = r1[k]
        if not observed[s, m]:
            out[k] = 0.0
            continue
        col = r2[k]
        idx = col if packed else col_to_pair[col]
        g0 = np.float64(scaled[s, m, 0])
        g1 = np.float64(scaled[s, m, 1])
        g2 = np.float64(scaled[s, m, 2])
        b0 = b0_idx[idx]
        b1 = b1_idx[idx]
        b2 = b2_idx[idx]
        t0 = error
        if b0 == 1:
            t0 = g0
        elif b0 == 2:
            t0 = g1
        elif b0 == 3:
            t0 = g2
        elif b0 == 4:
            t0 = 0.5 * (g0 + g1)
        elif b0 == 5:
            t0 = 0.5 * (g1 + g2)
        elif b0 == 6:
            t0 = 0.5 * (g0 + g2)
        elif b0 == 7:
            t0 = 0.25 * g0 + 0.5 * g1 + 0.25 * g2
        t1 = error
        if b1 == 1:
            t1 = g0
        elif b1 == 2:
            t1 = g1
        elif b1 == 3:
            t1 = g2
        elif b1 == 4:
            t1 = 0.5 * (g0 + g1)
        elif b1 == 5:
            t1 = 0.5 * (g1 + g2)
        elif b1 == 6:
            t1 = 0.5 * (g0 + g2)
        elif b1 == 7:
            t1 = 0.25 * g0 + 0.5 * g1 + 0.25 * g2
        t2 = error
        if b2 == 1:
            t2 = g0
        elif b2 == 2:
            t2 = g1
        elif b2 == 3:
            t2 = g2
        elif b2 == 4:
            t2 = 0.5 * (g0 + g1)
        elif b2 == 5:
            t2 = 0.5 * (g1 + g2)
        elif b2 == 6:
            t2 = 0.5 * (g0 + g2)
        elif b2 == 7:
            t2 = 0.25 * g0 + 0.5 * g1 + 0.25 * g2
        term = states[s, m, 0] * t0 + states[s, m, 1] * t1 + states[s, m, 2] * t2
        out[k] = math.log(term if term > floor else floor)


@kernel(
    overloads=(
        "f32[3]:ro|f64[3]:ro, f64[3]:ro, f64[2]:ro, i64[1]:ro, i64[1]:ro, f64, i64[1]:ro, i64, i64, f64[3]"
    ),
    parallel=True, cache=True, nogil=True,
)
def _fill_posterior_kernel(scaled, states, conf_diag, state_of, geno_of, floor, samp_ids, c_lo, c_hi, out):
    """Fill ``out[ls, 0 : c_hi - c_lo, G]`` with each sample's log parental configuration posterior."""
    n_s = len(samp_ids)
    w = c_hi - c_lo
    G = len(state_of)
    for job in numba.prange(n_s * w):
        ls = job // w
        dm = job - ls * w
        s = samp_ids[ls]
        m = c_lo + dm
        total = 0.0
        for h in range(G):
            val = states[s, m, state_of[h]] * conf_diag[m, h] * float(scaled[s, m, geno_of[h]])
            out[ls, dm, h] = val
            total += val
        denom = total if total > _TINY else _TINY
        for h in range(G):
            p = out[ls, dm, h] / denom
            out[ls, dm, h] = math.log(p if p > floor else floor)


@kernel(
    overloads="f64[3]:ro, i64[1]:ro, i64[1]:ro, i64, i64, f64[3]",
    parallel=True, cache=True, nogil=True,
)
def _sum_dense_member_slice_kernel(C, member_off, member_ids, c_lo, c_hi, out):
    """Fill ``out[lf, 0 : c_hi - c_lo, width]`` by summing canonical-order rows of dense read-only ``C``."""
    n_fams = len(member_off) - 1
    w = c_hi - c_lo
    width = C.shape[2]
    for job in numba.prange(n_fams * w):
        lf = job // w
        dm = job - lf * w
        m = c_lo + dm
        r_lo = member_off[lf]
        r_hi = member_off[lf + 1]
        for k in range(width):
            acc = 0.0
            for r in range(r_lo, r_hi):
                acc += C[member_ids[r], m, k]
            out[lf, dm, k] = acc


def _split_3d_key(key):
    """Split a 3-D NumPy index into ``(prefix_on_first_two_axes, tail_on_third_axis)`` or ``None`` for full fallback."""
    if not isinstance(key, tuple):
        key = (key,)
    ell = [i for i, item in enumerate(key) if item is Ellipsis]
    if len(ell) > 1:
        raise IndexError("an index can only have a single ellipsis ('...')")
    if ell:
        pos = ell[0]
        n_real = 0
        for item in key:
            if item is Ellipsis or item is None or isinstance(item, (bool, np.bool_)):
                continue
            if isinstance(item, np.ndarray):
                if item.dtype == np.bool_:
                    n_real += item.ndim
                elif np.issubdtype(item.dtype, np.integer):
                    n_real += 1
                else:
                    return None
            elif isinstance(item, (slice, int, np.integer)):
                n_real += 1
            else:
                return None
        if n_real > 3:
            raise IndexError(f"too many indices for array: array is 3-dimensional, but {n_real} were indexed")
        if n_real == 3:
            # In NumPy, a 0-axis Ellipsis (e.g. a[..., 0, 1, 2]) returns a 0-d ndarray instead of a scalar.
            return None
        key = key[:pos] + (slice(None),) * (3 - n_real) + key[pos + 1 :]
    real_seen = 0
    prefix: list = []
    tail: list = []
    has_third = False
    prefix_adv = False
    tail_adv = False
    prefix_int = False
    tail_int = False
    for item in key:
        if item is None:
            (prefix if real_seen < 2 else tail).append(item)
            continue
        if isinstance(item, (bool, np.bool_)):
            if real_seen < 2:
                prefix.append(item)
                prefix_adv = True
            else:
                tail.append(item)
                tail_adv = True
            continue
        if isinstance(item, np.ndarray):
            if item.dtype == np.bool_:
                if item.ndim == 0:
                    if real_seen < 2:
                        prefix.append(item)
                        prefix_adv = True
                    else:
                        tail.append(item)
                        tail_adv = True
                    continue
                if real_seen + item.ndim > 3:
                    return None
                if real_seen < 2 and real_seen + item.ndim > 2:
                    return None
                if real_seen < 2:
                    prefix.append(item)
                    prefix_adv = True
                else:
                    tail.append(item)
                    tail_adv = True
                    has_third = True
                real_seen += item.ndim
                continue
            if not np.issubdtype(item.dtype, np.integer):
                return None
            if real_seen < 2:
                prefix.append(item)
                prefix_adv = True
            elif real_seen == 2:
                tail.append(item)
                tail_adv = True
                has_third = True
            else:
                return None
            real_seen += 1
            continue
        if not isinstance(item, (slice, int, np.integer)):
            return None
        is_int = not isinstance(item, slice)
        if real_seen < 2:
            prefix.append(item)
            prefix_int |= is_int
        elif real_seen == 2:
            tail.append(item)
            tail_int |= is_int
            has_third = True
        else:
            return None
        real_seen += 1
    # In NumPy, once any item triggers advanced indexing, scalar integers also act as 0-d advanced indices
    # and can transpose the broadcast subspace across a separating slice/None.
    if (prefix_adv or tail_adv) and (prefix_adv or prefix_int) and (tail_adv or tail_int):
        return None
    while real_seen < 2:
        prefix.append(slice(None))
        real_seen += 1
    if tail and not has_third:
        tail.append(slice(None))
    return tuple(prefix), tuple(tail)


def _index_3d_coords(
    shape: tuple[int, int, int], key
) -> tuple[bool, tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Resolve any 3-D NumPy index into ``(is_scalar, out_shape, r0, r1, r2)`` without materializing values."""
    n, m, w = shape
    i0 = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None, None], shape)[key]
    i1 = np.broadcast_to(np.arange(m, dtype=np.int64)[None, :, None], shape)[key]
    i2 = np.broadcast_to(np.arange(w, dtype=np.int64)[None, None, :], shape)[key]
    if not isinstance(i0, np.ndarray):
        return (
            True,
            (),
            np.array([int(i0)], dtype=np.int64),
            np.array([int(i1)], dtype=np.int64),
            np.array([int(i2)], dtype=np.int64),
        )
    return (
        False,
        tuple(int(d) for d in i0.shape),
        np.ascontiguousarray(i0, dtype=np.int64).ravel(),
        np.ascontiguousarray(i1, dtype=np.int64).ravel(),
        np.ascontiguousarray(i2, dtype=np.int64).ravel(),
    )


class _LazyFlags:
    writeable = False
    c_contiguous = True


class LazyAncestryChild:
    """Compact read-only view of two-source ``ancestry_child`` [N, M, 55 or 100] computed on demand.

    Borrows read-only views of ``scaled`` (float32/float64 [N, M, 3]), leave-one-out ``states`` (float64 [N, M, 3])
    and ``observed`` (bool [N, M]), replacing the 440–800 B/cell dense array while reproducing exact ``float64``
    entries on slices and canonical-order family sums.
    """

    is_lazy_ancestry: bool = True
    flags = _LazyFlags()

    def __init__(self, scaled: np.ndarray, states: np.ndarray, observed: np.ndarray, error: float, floor: float, *, packed: bool = True):
        sc = _ro_array(scaled)
        if sc.dtype not in (np.float32, np.float64):
            sc = _ro_array(scaled, np.float64)
        self.scaled = sc
        self.states = _ro_array(states, np.float64)
        self.observed = _ro_array(observed, np.bool_)
        if self.observed.ndim != 2 or self.observed.shape != (int(self.scaled.shape[0]), int(self.scaled.shape[1])):
            raise ValueError(
                f"LazyAncestryChild observed must be 2-D matching scaled[:2] {self.scaled.shape[:2]}, "
                f"got shape {self.observed.shape}"
            )
        self.error = float(error)
        self.floor = float(floor)
        self.packed = bool(packed)
        g_len = len(CONFIGURATIONS)
        self.width = PACKED_PAIR_COUNT if self.packed else g_len * g_len
        self.shape = (int(self.scaled.shape[0]), int(self.scaled.shape[1]), int(self.width))
        self.ndim = 3
        self.dtype = np.dtype(np.float64)
        self.size = self.shape[0] * self.shape[1] * self.shape[2]
        self.nbytes = self.size * 8

    def __len__(self) -> int:
        return self.shape[0]

    def fill_family_sums(
        self, member_off: np.ndarray, member_ids: np.ndarray, c_lo: int, c_hi: int, out: np.ndarray
    ) -> None:
        n_fams = len(member_off) - 1
        w = int(c_hi) - int(c_lo)
        if n_fams <= 0 or w <= 0:
            return
        off_ro = _ro_array(member_off, np.int64)
        ids_ro = _ro_array(member_ids, np.int64)
        with bounded_team(n_fams * w):
            _fill_family_sums_kernel(
                self.scaled, self.states, self.observed, _CHILD_B0, _CHILD_B1, _CHILD_B2, _CHILD_U, _CHILD_V,
                self.error, self.floor, off_ro, ids_ro, int(c_lo), int(c_hi), self.packed, out,
            )

    def materialize(self) -> np.ndarray:
        out = np.empty(self.shape, dtype=np.float64)
        n, m, _ = self.shape
        if n == 0 or m == 0:
            return out
        step = max(1, int(_rel_params.ANCESTRY_CHUNK_BYTES) // max(1, m * 48))
        for s_lo in range(0, n, step):
            s_hi = min(n, s_lo + step)
            child_terms(
                self.scaled[s_lo:s_hi], self.states[s_lo:s_hi], self.error, self.floor,
                observed=self.observed[s_lo:s_hi], packed=self.packed, out=out[s_lo:s_hi],
            )
        return out

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self.materialize()
        return arr if dtype is None or arr.dtype == np.dtype(dtype) else arr.astype(dtype)

    def __getitem__(self, key):
        split = _split_3d_key(key)
        if split is None:
            is_scalar, out_shape, f0, f1, f2 = _index_3d_coords(self.shape, key)
            total = int(f0.size)
            out = np.empty(total, dtype=np.float64)
            if total:
                with bounded_team(total):
                    _scatter_child_terms_kernel(
                        self.scaled, self.states, self.observed,
                        _CHILD_B0, _CHILD_B1, _CHILD_B2, _CHILD_COL_TO_PAIR,
                        self.error, self.floor, self.packed,
                        _ro_array(f0, np.int64), _ro_array(f1, np.int64), _ro_array(f2, np.int64), out,
                    )
            return np.float64(out[0]) if is_scalar else out.reshape(out_shape)
        prefix, tail = split
        sub_g = self.scaled[prefix]
        sub_st = self.states[prefix]
        sub_obs = self.observed[prefix]
        lead = sub_g.shape[:-1]
        if 0 in lead:
            res = np.empty((*lead, self.width), dtype=np.float64)
        elif len(lead) == 2:
            res = child_terms(sub_g, sub_st, self.error, self.floor, observed=sub_obs, packed=self.packed)
        else:
            flat_n = int(np.prod(lead)) if lead else 1
            res = child_terms(
                sub_g.reshape(flat_n, 1, 3), sub_st.reshape(flat_n, 1, 3),
                self.error, self.floor, observed=sub_obs.reshape(flat_n, 1), packed=self.packed,
            ).reshape((*lead, self.width))
        if not tail:
            return res
        return res[(slice(None),) * len(lead) + tail]


class LazyAncestryPosterior:
    """Compact read-only view of two-source ``ancestry_posterior`` [N, M, G] computed on demand."""

    is_lazy_ancestry: bool = True
    flags = _LazyFlags()

    def __init__(self, scaled: np.ndarray, states: np.ndarray, conf_diag: np.ndarray, floor: float):
        sc = _ro_array(scaled)
        if sc.dtype not in (np.float32, np.float64):
            sc = _ro_array(scaled, np.float64)
        self.scaled = sc
        self.states = _ro_array(states, np.float64)
        self.conf_diag = _ro_array(conf_diag, np.float64)
        self.floor = float(floor)
        self.shape = (int(self.scaled.shape[0]), int(self.scaled.shape[1]), int(len(CONFIGURATIONS)))
        self.ndim = 3
        self.dtype = np.dtype(np.float64)
        self.size = self.shape[0] * self.shape[1] * self.shape[2]
        self.nbytes = self.size * 8

    def __len__(self) -> int:
        return self.shape[0]

    def fill_samples(self, samp_ids: np.ndarray, c_lo: int, c_hi: int, out: np.ndarray) -> None:
        n_s = len(samp_ids)
        w = int(c_hi) - int(c_lo)
        if n_s <= 0 or w <= 0:
            return
        ids_ro = _ro_array(samp_ids, np.int64)
        with bounded_team(n_s * w):
            _fill_posterior_kernel(
                self.scaled, self.states, self.conf_diag, _STATE_RO, _GENOTYPE_RO,
                self.floor, ids_ro, int(c_lo), int(c_hi), out,
            )

    def materialize(self) -> np.ndarray:
        n, m, g_len = self.shape
        out = np.empty((n, m, g_len), dtype=np.float64)
        if n and m:
            self.fill_samples(np.arange(n, dtype=np.int64), 0, m, out)
        return out

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self.materialize()
        return arr if dtype is None or arr.dtype == np.dtype(dtype) else arr.astype(dtype)

    def __getitem__(self, key):
        split = _split_3d_key(key)
        if split is None:
            is_scalar, out_shape, f0, f1, f2 = _index_3d_coords(self.shape, key)
            total = int(f0.size)
            out = np.empty(total, dtype=np.float64)
            if total:
                m = self.shape[1]
                g_len = len(CONFIGURATIONS)
                step = max(1, int(_rel_params.ANCESTRY_CHUNK_BYTES) // max(1, g_len * 32 + 64))
                for lo in range(0, total, step):
                    hi = min(total, lo + step)
                    r0, r1, r2 = f0[lo:hi], f1[lo:hi], f2[lo:hi]
                    uniq, inv = np.unique(r0 * m + r1, return_inverse=True)
                    u0, u1 = uniq // m, uniq % m
                    g_c = np.asarray(self.scaled[u0, u1], dtype=np.float64)
                    st_c = self.states[u0, u1]
                    joint = st_c[:, _STATE] * self.conf_diag[u1] * g_c[:, _GENOTYPE]
                    joint /= np.maximum(joint.sum(axis=-1, keepdims=True), _TINY)
                    vals = np.log(np.maximum(joint, self.floor))
                    out[lo:hi] = vals[inv, r2]
            return np.float64(out[0]) if is_scalar else out.reshape(out_shape)
        prefix, tail = split
        sub_g = np.asarray(self.scaled[prefix], dtype=np.float64)
        sub_st = self.states[prefix]
        lead = sub_g.shape[:-1]
        if 0 in lead:
            res = np.empty((*lead, len(CONFIGURATIONS)), dtype=np.float64)
        else:
            site_idx = np.broadcast_to(np.arange(self.shape[1], dtype=np.int64)[None, :], self.shape[:2])[prefix]
            joint = sub_st[..., _STATE] * self.conf_diag[site_idx] * sub_g[..., _GENOTYPE]
            joint /= np.maximum(joint.sum(axis=-1, keepdims=True), _TINY)
            res = np.log(np.maximum(joint, self.floor))
        if not tail:
            return res
        return res[(slice(None),) * len(lead) + tail]


class DenseAncestryChild:
    """Zero-copy read-only adapter over a dense ``float64 [N, M, width]`` array for chunked family-sum evaluation."""

    def __init__(self, array: np.ndarray):
        self.array = _ro_array(array, np.float64)
        self.shape = tuple(int(d) for d in self.array.shape)
        self.width = self.shape[2]

    def fill_family_sums(
        self, member_off: np.ndarray, member_ids: np.ndarray, c_lo: int, c_hi: int, out: np.ndarray
    ) -> None:
        n_fams = len(member_off) - 1
        w = int(c_hi) - int(c_lo)
        if n_fams <= 0 or w <= 0:
            return
        off_ro = _ro_array(member_off, np.int64)
        ids_ro = _ro_array(member_ids, np.int64)
        with bounded_team(n_fams * w):
            _sum_dense_member_slice_kernel(self.array, off_ro, ids_ro, int(c_lo), int(c_hi), out)


def _subsample(terms, limit):
    """Per contig, chromosome-mirror-symmetric family-site subsample (at most ``limit`` in all, independent of contig
    order)."""
    total = sum(len(t.coordinates) for t in terms)
    limit = max(1, int(limit))
    if total <= limit:
        return [np.arange(len(t.coordinates), dtype=np.int64) for t in terms]
    picks = []
    for t in terms:
        m = len(t.coordinates)
        if m == 0:
            picks.append(np.empty(0, dtype=np.int64))
            continue
        target = min(m, (m * limit) // total)
        if (m % 2 == 0) and (target % 2 == 1) and target < m:
            target -= 1
        picks.append(symmetric_stride(np.arange(m, dtype=np.int64), target))
    if not any(len(p) for p in picks) and total > 0:
        nonempty = np.asarray([idx for idx, t in enumerate(terms) if len(t.coordinates) > 0], dtype=np.int64)
        if limit < 2:
            chosen = symmetric_stride(nonempty, 1)
            for idx in chosen.tolist():
                m = len(terms[idx].coordinates)
                picks[idx] = symmetric_stride(np.arange(m, dtype=np.int64), 1)
        else:
            needs = [min(len(terms[idx].coordinates), 2 if len(terms[idx].coordinates) % 2 == 0 else 1) for idx in nonempty.tolist()]
            if sum(needs) <= limit:
                chosen = nonempty
            else:
                max_need = max(needs)
                chosen = symmetric_stride(nonempty, max(1, min(len(nonempty), limit // max_need)))
            for idx in chosen.tolist():
                m = len(terms[idx].coordinates)
                target = min(m, 2 if (m % 2 == 0) else 1)
                picks[idx] = symmetric_stride(np.arange(m, dtype=np.int64), target)
    return picks


def fit_sources(terms, parameters: FamilyParameters) -> SourceModel:
    """Fit the two-source model on every contig's family sites (ContigTerms with ``scaled`` and ``observed``)."""
    terms = tuple(terms)
    shares = np.asarray(parameters.source_shares, dtype=np.float64)
    clip = float(parameters.source_clip)
    picks = _subsample(terms, parameters.source_fit_sites)
    g = np.concatenate(
        [np.asarray(t.scaled[:, i], dtype=np.float64) for t, i in zip(terms, picks, strict=True)], axis=1
    )
    observed = np.concatenate(
        [np.asarray(t.observed[:, i], dtype=np.bool_) for t, i in zip(terms, picks, strict=True)], axis=1
    )
    z, _fitted, loglik, used, logliks = _fit(
        g, observed, starts=parameters.source_starts, iterations=parameters.source_iterations,
        tolerance=parameters.source_tolerance, clip=clip,
    )
    del g, observed
    # Initialize every site from its own z-weighted expected ALT dosage (per-site REF/ALT-swap and mirror invariant).
    frequencies = [
        _site_frequencies(t.scaled, t.observed, z, None, parameters.source_site_iterations, clip)
        for t in terms
    ]
    return SourceModel(
        shares, class_types(shares), tuple(frequencies), np.ascontiguousarray(z), float(loglik), logliks, int(used),
        int(sum(len(i) for i in picks)), read_depth(terms),
    )


def apply_contig_into(
    scaled: np.ndarray,
    observed: np.ndarray | None,
    coordinates: np.ndarray,
    frequencies: np.ndarray,
    sample_shares: np.ndarray,
    mix: np.ndarray,
    parameters: FamilyParameters,
    *,
    lo: int,
    log_posterior: np.ndarray,
    class_prior: np.ndarray,
    ancestry_prior: np.ndarray,
    ancestry_child: np.ndarray | None = None,
    ancestry_posterior: np.ndarray | None = None,
    ancestry_emission: np.ndarray | None = None,
    ancestry_states: np.ndarray | None = None,
    conf_diag: np.ndarray | None = None,
    composition_state: CompositionAccumulator | None = None,
    packed: bool = True,
) -> None:
    """Compute one contig's two-source terms into preallocated combined slices ``[:, lo : lo + m]``.

    Streams samples in bounded chunks (``ANCESTRY_CHUNK_BYTES``) so per-contig ``float64`` temporaries
    (``g``, ``emission``, ``others``, ``joint``, ``genotype``) stay bounded at any ``(N, m)``. Any of
    ``ancestry_child``, ``ancestry_posterior``, and ``ancestry_emission`` may be ``None`` when the caller stores
    compact ``ancestry_states`` / ``conf_diag`` and/or accumulates ``composition_state`` directly.
    """
    n, m = int(scaled.shape[0]), int(scaled.shape[1])
    if m == 0:
        return
    hi = lo + m
    term_floor = float(parameters.term_floor)
    state_error = float(parameters.source_state_error)
    switch_rate = float(parameters.source_switch_rate)
    coords_c = np.require(coordinates, dtype=np.float64, requirements=("C", "W"))
    states = state_laws(frequencies)  # [3, M, 3]
    configurations = configuration_laws(frequencies)  # [3, M, G]
    conf_diag_c = np.ascontiguousarray(configurations[_STATE, :, np.arange(len(_STATE))].T, dtype=np.float64)
    class_prior[:, lo:hi] = np.log(np.maximum(np.einsum("ks,smg->kmg", mix, states), term_floor))
    ancestry_prior[:, lo:hi] = np.log(np.maximum(np.einsum("ks,smg->kmg", mix, configurations), term_floor))
    if conf_diag is not None:
        conf_diag[lo:hi] = conf_diag_c
    if n == 0:
        return
    prepared_comp = None if composition_state is None else composition_state.prepare_contig(lo, coords_c)
    # Transient float64 per (sample, site): g (24) + emission (24) + others (24) + joint (80) + genotype (24) = 176 B.
    sample_step = max(1, int(_rel_params.ANCESTRY_CHUNK_BYTES) // max(1, m * 176))
    empty_sm = np.empty((0, 0, 3), dtype=np.float64)
    for s_lo in range(0, n, sample_step):
        s_hi = min(n, s_lo + sample_step)
        ns = s_hi - s_lo
        g = np.ascontiguousarray(scaled[s_lo:s_hi], dtype=np.float64)
        emission = np.require(np.einsum("nmg,smg->nms", g, states), dtype=np.float64, requirements=("C", "W"))
        if ancestry_emission is not None:
            ancestry_emission[s_lo:s_hi, lo:hi] = emission
        if prepared_comp is not None and composition_state is not None:
            composition_state.add_chunk(prepared_comp, s_lo, s_hi, emission)
        others = np.empty((ns, m, 3), dtype=np.float64)
        shares_c = np.require(sample_shares[s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
        with bounded_team(ns):
            local_states(emission, shares_c, coords_c, switch_rate, others, empty_sm)
        del emission
        if ancestry_states is not None:
            ancestry_states[s_lo:s_hi, lo:hi] = others
        joint = others[:, :, _STATE] * conf_diag_c[None] * g[:, :, _GENOTYPE]
        joint /= np.maximum(joint.sum(axis=2, keepdims=True), _TINY)
        genotype = np.zeros((ns, m, 3), dtype=np.float64)
        for h, value in enumerate(_GENOTYPE):
            genotype[..., value] += joint[..., h]
        log_posterior[s_lo:s_hi, lo:hi] = np.log(np.maximum(genotype, term_floor))
        del genotype
        if ancestry_posterior is not None:
            ancestry_posterior[s_lo:s_hi, lo:hi] = np.log(np.maximum(joint, term_floor))
        del joint
        if ancestry_child is not None:
            child_terms(
                g, others, state_error, term_floor, observed=None if observed is None else observed[s_lo:s_hi],
                packed=packed, out=ancestry_child[s_lo:s_hi], col_offset=lo,
            )


def apply_sources(terms, model: SourceModel, parameters: FamilyParameters):
    """The contigs' terms for the family model with two source populations: ``ancestry_child`` [N, M, G x G] (child
    terms over parental configuration pairs, conditional on the child's local state), ``ancestry_prior`` [K, M, G]
    (log; each class's law over the configurations), ``ancestry_posterior`` [N, M, G] (log; each sample's
    configuration posterior, its law as a sequenced slot), ``ancestry_emission`` [N, M, 3] (each ancestry state's
    probability of the sample's reads), ``class_prior`` [K, M, 3] (log; each class's genotype law) and
    ``log_posterior`` [N, M, 3] rebuilt as the genotype marginal of the configuration posterior.

    When the combined dense unpacked ``ancestry_child`` would exceed ``ANCESTRY_CHILD_CACHE_BYTES``, emits compact
    lazy views (``LazyAncestryChild`` / ``LazyAncestryPosterior``) instead of materializing ``float64 [N, M, 100]``.
    """
    terms = tuple(terms)
    mix = class_shares(model.shares, model.classes)
    sample_shares = np.ascontiguousarray(model.sample_shares, dtype=np.float64)
    n_classes = len(mix)
    n_configs = len(_STATE)
    n_samples = int(terms[0].scaled.shape[0]) if terms else 0
    total_sites = sum(int(t.scaled.shape[1]) for t in terms)
    use_lazy = n_samples * total_sites * n_configs * n_configs * 8 > int(_rel_params.ANCESTRY_CHILD_CACHE_BYTES)
    out = []
    for t, f in zip(terms, model.frequencies, strict=True):
        n, m = int(t.scaled.shape[0]), int(t.scaled.shape[1])
        obs = np.ones((n, m), dtype=np.bool_) if t.observed is None else t.observed
        if m == 0:
            if use_lazy:
                empty_states = np.empty((n, 0, 3), dtype=np.float64)
                empty_conf = np.empty((0, n_configs), dtype=np.float64)
                anc_child = LazyAncestryChild(
                    t.scaled, empty_states, obs,
                    float(parameters.source_state_error), float(parameters.term_floor), packed=False,
                )
                anc_post = LazyAncestryPosterior(t.scaled, empty_states, empty_conf, float(parameters.term_floor))
            else:
                anc_child = np.empty((n, 0, n_configs * n_configs), dtype=np.float64)
                anc_post = np.empty((n, 0, n_configs), dtype=np.float64)
            out.append(
                replace(
                    t, class_prior=np.empty((n_classes, 0, 3)), ancestry_prior=np.empty((n_classes, 0, n_configs)),
                    ancestry_child=anc_child, ancestry_posterior=anc_post, ancestry_emission=np.empty((n, 0, 3)),
                )
            )
            continue
        log_post = np.empty((n, m, 3), dtype=np.float64)
        cls_prior = np.empty((n_classes, m, 3), dtype=np.float64)
        anc_prior = np.empty((n_classes, m, n_configs), dtype=np.float64)
        emission = np.empty((n, m, 3), dtype=np.float64)
        if use_lazy:
            states_arr = np.empty((n, m, 3), dtype=np.float64)
            conf_arr = np.empty((m, n_configs), dtype=np.float64)
            apply_contig_into(
                t.scaled, obs, t.coordinates, f, sample_shares, mix, parameters,
                lo=0, log_posterior=log_post, class_prior=cls_prior, ancestry_prior=anc_prior,
                ancestry_emission=emission, ancestry_states=states_arr, conf_diag=conf_arr, packed=False,
            )
            anc_child = LazyAncestryChild(
                t.scaled, states_arr, obs,
                float(parameters.source_state_error), float(parameters.term_floor), packed=False,
            )
            anc_post = LazyAncestryPosterior(t.scaled, states_arr, conf_arr, float(parameters.term_floor))
        else:
            anc_child = np.empty((n, m, n_configs * n_configs), dtype=np.float64)
            anc_post = np.empty((n, m, n_configs), dtype=np.float64)
            apply_contig_into(
                t.scaled, obs, t.coordinates, f, sample_shares, mix, parameters,
                lo=0, log_posterior=log_post, class_prior=cls_prior, ancestry_prior=anc_prior,
                ancestry_child=anc_child, ancestry_posterior=anc_post, ancestry_emission=emission, packed=False,
            )
        out.append(
            replace(
                t,
                log_posterior=log_post,
                class_prior=cls_prior,
                ancestry_prior=anc_prior,
                ancestry_child=anc_child,
                ancestry_posterior=anc_post,
                ancestry_emission=emission,
            )
        )
    return tuple(out)


def source_warnings(strong_fraction: float, depth: float, parameters: FamilyParameters) -> tuple[str, ...]:
    """The warnings of a two-source fit (reported in the run log and relatedness/summary.json; no result depends on
    them): the cohort does not look like a cross between two diverged sources, or its sources are not identified
    (too few strongly differentiated sites); the depth is below what the setting was validated at."""
    out = []
    if not strong_fraction >= parameters.source_minimum_strong:
        out.append(
            f"[input] source_populations = 2, but only {100 * strong_fraction:.2f} % of the family sites differ by "
            f"more than {parameters.source_strong_differentiation:g} in allele frequency between the fitted sources "
            f"(expected at least {100 * parameters.source_minimum_strong:g} %). The cohort does not look like a "
            "cross between two diverged populations, or its sources are not identified at this depth. Declaring two "
            "sources for a one-population cohort splits sibships: use source_populations = 1 unless the cross is "
            "known to be between two diverged sources."
        )
    if not depth >= parameters.source_validated_depth:
        out.append(
            f"[input] source_populations = 2 at an estimated {depth:.1f} reads per family site and sample. The "
            f"setting is validated at about 5 reads; below {parameters.source_validated_depth:g} it is not shown "
            "to be better than one source: in simulations at 1 read, sibships whose parents are sibs merged around "
            "an aunt or uncle in a parent slot. Read families, parent slots and member supports with caution."
        )
    return tuple(out)
