"""Source populations, local ancestry and the ancestry-aware terms of the family model (rl21).

With two source populations A and B (site frequencies a, b of the ALT allele) every position of an individual's
genome is in one of three ancestry states: both homologues from A, one from each, both from B. A first-generation
hybrid, always in the middle state, is heterozygous at a fixed difference with probability 1; no Hardy-Weinberg law
at one frequency says so. In a cross these states run along the genome in long blocks, so they are read per sample
from its own reads and conditioned on, not scored as thousands of independent sites.

Fit, from the genotype likelihoods alone (no sample name, order or label):

1. shares and frequencies: an EM over each sample's genome-wide state shares z and the sites' source frequencies on
   a subsample of family sites, from seeded starts (best likelihood kept), then every family site's frequencies at
   the fitted shares;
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
    observed = np.zeros(terms[0].observed.shape[0])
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
    """Reduced-QR orthonormal basis of ``basis`` [N, b] dropping numerically dependent columns."""
    q, r = np.linalg.qr(basis, mode="reduced")
    diag_r = np.abs(np.diag(r))
    if diag_r.size == 0:
        return np.empty((basis.shape[0], 0), dtype=np.float64)
    r_max = float(diag_r.max())
    if r_max <= 0.0:
        return np.empty((basis.shape[0], 0), dtype=np.float64)
    return q[:, diag_r > rel_tol * r_max]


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
    """Deterministic matrix-free block subspace iteration for top-2 eigenpairs of ``(c @ c.T) / scale`` (O(N M))."""
    n = c.shape[0]
    alt = np.where(active, 1.0 - 2.0 * (np.arange(n) & 1), 0.0)
    rng_block = np.random.default_rng(_SPECTRAL_PROBE_SEED + 1).standard_normal((n, 8))
    rng_block[~active] = 0.0
    parts = [
        np.where(active, 1.0 + het + diag / d_max, 0.0)[:, None],
        np.where(active, het, 0.0)[:, None],
        np.where(active, diag / d_max, 0.0)[:, None],
        alt[:, None],
        rng_block,
    ]
    if top_cols.size > 0:
        parts.append(c[:, top_cols])
    if seed_vecs is not None and seed_vecs.size > 0:
        parts.append(seed_vecs)
    q = _orthonormalize_cols(np.hstack(parts))
    best_vals = np.zeros(2, dtype=np.float64)
    best_vecs = np.zeros((n, 2), dtype=np.float64)
    if q.shape[1] == 0:
        return best_vals, best_vecs
    res_tol = tol * max(trace, 1e-12)
    for _ in range(max_iter):
        w = (c @ (c.T @ q)) / scale
        h = q.T @ w
        h = 0.5 * (h + h.T)
        vals, u = np.linalg.eigh(h)
        vecs = q @ u
        if vals.size >= 2:
            best_vals, best_vecs = vals[-2:], vecs[:, -2:]
            res = np.linalg.norm(w @ u[:, -2:] - best_vecs * best_vals[None, :], axis=0)
        else:
            best_vals = np.array([0.0, float(vals[0])], dtype=np.float64)
            best_vecs = np.column_stack((np.zeros(n, dtype=np.float64), vecs[:, 0]))
            res = np.linalg.norm(w @ u - vecs * vals[None, :], axis=0)
        if float(res.max()) <= res_tol:
            break
        q_next, r_next = np.linalg.qr(w, mode="reduced")
        diag_r = np.abs(np.diag(r_next))
        r_max = float(diag_r.max()) if diag_r.size else 0.0
        if r_max <= 1e-14 * max(1e-30, trace):
            break
        q = q_next[:, diag_r > 1e-15 * r_max]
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


def _site_frequencies(g, observed, z, start, iterations, clip, chunk=0):
    """float64 [2, M]: EM of every site's source frequencies at fixed sample shares z, from ``start`` [2, M]
    (or each site's own z-weighted expected ALT dosage when ``start`` is None)."""
    del chunk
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


def composition(emission, sample_shares, gaps, ranges, shares, classes, rate):
    """(float64 [R, N, T, T], class types int64 [K], sample types int64 [N], transmitted shares [T]).

    The first array is, for each site range and sample, the log-likelihood ratio of the sample's reads between
    having received homologues of transmitted shares (types[a], types[b]) and its own ancestry chain: what the
    sample's ancestry along the map says about its parents' classes, counted at the scale of its ancestry blocks
    (not per site). A class transmits homologues of share (m1 + m2) / 2; a sequenced sample transmits its own
    hybrid index, rounded to the nearest listed share."""
    shares = np.asarray(shares, dtype=np.float64)
    transmitted = (shares[classes[:, 0]] + shares[classes[:, 1]]) / 2.0
    types = np.unique(transmitted)
    class_type = np.searchsorted(types, transmitted).astype(np.int64)
    index = sample_shares[:, 1] / 2.0 + sample_shares[:, 2]
    sample_type = np.abs(index[:, None] - types[None, :]).argmin(axis=1).astype(np.int64)
    ranges = np.ascontiguousarray(ranges, dtype=np.int64).reshape(-1, 2)
    out = np.empty((len(ranges), emission.shape[0], len(types), len(types)))
    own = np.empty((len(ranges), emission.shape[0]))
    transmission_logliks(emission, np.ascontiguousarray(types), gaps, rate / 2.0, ranges, out)
    state_logliks(emission, np.ascontiguousarray(sample_shares), gaps, rate, ranges, own)
    return out - own[:, :, None, None], class_type, sample_type, types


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


@kernel(
    overloads="f64[3]:ro, f64[3]:ro, b[2]:ro, f64[3]:ro, f64[2]:ro, i64[1]:ro, i64[1]:ro, f64, f64, i64, b, f64[3]",
    parallel=True, cache=True, nogil=True,
)
def _child_terms_kernel(g, states, observed, coeff, err_flag, pair_u, pair_v, error, floor, col_offset, packed, out):
    """Single-pass sample-parallel child_terms exploiting (hu, hv) symmetry with zero intermediate arrays.

    Unobserved cells (``not observed[n, m]``) emit exact 0.0, matching 1-source ``family_terms`` neutrality.
    When ``packed`` is True, writes the 55 upper-triangle (u <= v) entries to ``out[n, col_offset + m, idx]``;
    otherwise writes the symmetric 100-entry (G x G) table.
    """
    N, M = g.shape[0], g.shape[1]
    G = 10
    n_pairs = len(pair_u)
    width = n_pairs if packed else G * G
    for n in numba.prange(N):
        for m in range(M):
            dest = col_offset + m
            if not observed[n, m]:
                for k in range(width):
                    out[n, dest, k] = 0.0
                continue
            g0 = g[n, m, 0]
            g1 = g[n, m, 1]
            g2 = g[n, m, 2]
            s0 = states[n, m, 0]
            s1 = states[n, m, 1]
            s2 = states[n, m, 2]
            for idx in range(n_pairs):
                t0 = coeff[idx, 0, 0] * g0 + coeff[idx, 0, 1] * g1 + coeff[idx, 0, 2] * g2 + err_flag[idx, 0] * error
                t1 = coeff[idx, 1, 0] * g0 + coeff[idx, 1, 1] * g1 + coeff[idx, 1, 2] * g2 + err_flag[idx, 1] * error
                t2 = coeff[idx, 2, 0] * g0 + coeff[idx, 2, 1] * g1 + coeff[idx, 2, 2] * g2 + err_flag[idx, 2] * error
                term = s0 * t0 + s1 * t1 + s2 * t2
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
                g_ro, states_ro, obs_ro, _CHILD_COEFF, _CHILD_ERR, _CHILD_U, _CHILD_V,
                float(error), float(floor), int(col_offset), bool(packed), out,
            )
    return out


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
        _site_frequencies(
            t.scaled, t.observed, z, None, parameters.source_site_iterations, clip, int(parameters.source_chunk)
        )
        for t in terms
    ]
    return SourceModel(
        shares, class_types(shares), tuple(frequencies), np.ascontiguousarray(z), float(loglik), logliks, int(used),
        int(sum(len(i) for i in picks)), read_depth(terms),
    )


def apply_contig_into(
    scaled: np.ndarray,
    observed: np.ndarray,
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
    ancestry_child: np.ndarray,
    ancestry_posterior: np.ndarray,
    ancestry_emission: np.ndarray,
    packed: bool = True,
) -> None:
    """Compute one contig's two-source terms directly into preallocated combined slices ``[:, lo : lo + m]``."""
    g = np.asarray(scaled, dtype=np.float64)
    n, m = g.shape[:2]
    if m == 0:
        return
    hi = lo + m
    states = state_laws(frequencies)  # [3, M, 3]
    emission = np.ascontiguousarray(np.einsum("nmg,smg->nms", g, states))
    ancestry_emission[:, lo:hi] = emission
    others = np.empty((n, m, 3), dtype=np.float64)
    local_states(
        emission, sample_shares, np.ascontiguousarray(coordinates, dtype=np.float64),
        float(parameters.source_switch_rate), others, np.empty((0, 0, 3), dtype=np.float64),
    )
    configurations = configuration_laws(frequencies)  # [3, M, G]
    joint = others[:, :, _STATE] * configurations[_STATE, :, np.arange(len(_STATE))].T[None] * g[:, :, _GENOTYPE]
    joint /= np.maximum(joint.sum(axis=2, keepdims=True), _TINY)
    genotype = np.zeros((n, m, 3), dtype=np.float64)
    for h, value in enumerate(_GENOTYPE):
        genotype[..., value] += joint[..., h]
    log_posterior[:, lo:hi] = np.log(np.maximum(genotype, parameters.term_floor))
    class_prior[:, lo:hi] = np.log(np.maximum(np.einsum("ks,smg->kmg", mix, states), parameters.term_floor))
    ancestry_prior[:, lo:hi] = np.log(
        np.maximum(np.einsum("ks,smg->kmg", mix, configurations), parameters.term_floor)
    )
    child_terms(
        g, others, float(parameters.source_state_error), parameters.term_floor, observed=observed,
        packed=packed, out=ancestry_child, col_offset=lo,
    )
    ancestry_posterior[:, lo:hi] = np.log(np.maximum(joint, parameters.term_floor))


def apply_sources(terms, model: SourceModel, parameters: FamilyParameters):
    """The contigs' terms for the family model with two source populations: ``ancestry_child`` [N, M, G x G] (child
    terms over parental configuration pairs, conditional on the child's local state), ``ancestry_prior`` [K, M, G]
    (log; each class's law over the configurations), ``ancestry_posterior`` [N, M, G] (log; each sample's
    configuration posterior, its law as a sequenced slot), ``ancestry_emission`` [N, M, 3] (each ancestry state's
    probability of the sample's reads), ``class_prior`` [K, M, 3] (log; each class's genotype law) and
    ``log_posterior`` [N, M, 3] rebuilt as the genotype marginal of the configuration posterior."""
    mix = class_shares(model.shares, model.classes)
    sample_shares = np.ascontiguousarray(model.sample_shares, dtype=np.float64)
    out = []
    for t, f in zip(terms, model.frequencies, strict=True):
        g = np.asarray(t.scaled, dtype=np.float64)
        n, m = g.shape[:2]
        if m == 0:
            out.append(
                replace(
                    t, class_prior=np.empty((len(mix), 0, 3)), ancestry_prior=np.empty((len(mix), 0, len(_STATE))),
                    ancestry_child=np.empty((n, 0, len(_STATE) ** 2)), ancestry_posterior=np.empty((n, 0, len(_STATE))),
                    ancestry_emission=np.empty((n, 0, 3)),
                )
            )
            continue
        states = state_laws(f)  # [3, M, 3]
        emission = np.ascontiguousarray(np.einsum("nmg,smg->nms", g, states))
        others = np.empty((n, m, 3), dtype=np.float64)
        local_states(
            emission, sample_shares, np.ascontiguousarray(t.coordinates, dtype=np.float64),
            float(parameters.source_switch_rate), others, np.empty((0, 0, 3), dtype=np.float64),
        )
        configurations = configuration_laws(f)  # [3, M, G]
        # a sample's configuration posterior: its state from its other sites, the alleles given the state, its reads
        joint = others[:, :, _STATE] * configurations[_STATE, :, np.arange(len(_STATE))].T[None] * g[:, :, _GENOTYPE]
        joint /= np.maximum(joint.sum(axis=2, keepdims=True), _TINY)
        genotype = np.zeros((n, m, 3))
        for h, value in enumerate(_GENOTYPE):
            genotype[..., value] += joint[..., h]
        out.append(
            replace(
                t,
                log_posterior=np.ascontiguousarray(np.log(np.maximum(genotype, parameters.term_floor))),
                class_prior=np.ascontiguousarray(
                    np.log(np.maximum(np.einsum("ks,smg->kmg", mix, states), parameters.term_floor))
                ),
                ancestry_prior=np.ascontiguousarray(
                    np.log(np.maximum(np.einsum("ks,smg->kmg", mix, configurations), parameters.term_floor))
                ),
                ancestry_child=np.ascontiguousarray(
                    child_terms(
                        g, others, float(parameters.source_state_error), parameters.term_floor, observed=t.observed
                    )
                ),
                ancestry_posterior=np.ascontiguousarray(np.log(np.maximum(joint, parameters.term_floor))),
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
