"""Read counts conditional on depth. Alleles are exchangeable before a sign is known.

Use signed AD[sample, site, (REF, ALT)] with -1 for each missing component.
Genotype is ALT dosage. Return natural log likelihoods, not posterior odds.
A zero triple carries no evidence. Counts, names and ordering stay unchanged.
"""

import math
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from scipy.special import betaln, expit

from ._arrays import DENSE_DEPTH, check_entries, integer_order, marker_positions, real_array

# One nominal wrong-read half count at a 2% rate. The preliminary QC
# classifier and the conditional read fit use the same weak reference.
_ERROR_PRIOR = (.5, 24.5)


@dataclass(frozen=True)
class ReadLaw:
    """One sample vector per parameter. Dispersion is intraclass correlation."""

    name: str
    error: np.ndarray
    balance: np.ndarray
    dispersion: float
    heterozygosity: np.ndarray
    direction: np.ndarray | None = None  # Log odds by held window and unordered nucleotide pair.

    def odds(self, coding, sites):
        if coding is None or self.direction is None:
            return np.zeros(sites)
        return np.sign(coding)*self.direction[np.abs(coding)-1]


@dataclass(frozen=True)
class ReadFit:
    """Mixture of fitted laws. Parameter summaries are means, never a replacement law."""

    models: tuple[ReadLaw, ...]
    weights: np.ndarray
    shared_sign: np.ndarray
    diagnostics: dict
    marker_incidence: float = 0.  # Prevalence of markers with additional read discordance.

    def __post_init__(self):
        # Index only occupied stretches, once per fitted or restored law.
        # A sparse gather can visit any of them in any order.
        d = self.diagnostics
        if "fold_bp" in d:
            windows = {(bp-d["origin_bp"])//d["fold_bp"]: j
                       for j, bp in enumerate(d["held_starts"], 1)}
            object.__setattr__(self, "_held", windows)

    def coding(self, ref, alt, positions_bp=None):
        """Signed nucleotide pair, with the target calibration window removed.

        Omit positions only for new, disjoint observations. Direction is
        unidentified for bare counts lacking physical nucleotide labels.
        """
        code = _base_pairs((ref, alt))
        if positions_bp is not None and self.models[0].direction is not None:
            d = self.diagnostics
            window = (np.asarray(positions_bp) - d["origin_bp"])//d["fold_bp"]
            group = np.fromiter((self._held.get(w, 0) for w in window.flat), np.int64, window.size)
            code = _exclude(code, group.reshape(window.shape))
        return code

    @property
    def error(self):
        return sum(w * fit.error for w, fit in zip(self.weights, self.models, strict=True))

    @property
    def balance(self):
        return sum(w * fit.balance for w, fit in zip(self.weights, self.models, strict=True))

    @property
    def dispersion(self):
        return float(sum(w * fit.dispersion for w, fit in zip(self.weights, self.models, strict=True)))


def _counts(ad):
    check_entries(ad)
    x = np.asarray(ad)
    if x.ndim != 3 or x.shape[-1] != 2 or x.dtype.kind not in "iu":
        raise ValueError("expected integer AD[sample, site, REF/ALT]")
    if x.size and (x.max() > np.iinfo(np.int32).max or x.dtype.kind == "i" and x.min() < -1):
        raise ValueError("AD requires nonnegative int32 counts or -1 for missing")
    return x


def _vector(name, x, n):
    data = real_array(x, name, probability=True)
    if data.shape not in ((), (n,)):
        raise ValueError(f"{name} needs a scalar or one value per sample")
    return np.broadcast_to(data, (n,))


# 3 channels × 2 float64 accumulators × 4097 values fit within
# 193 KiB per evaluating thread. Above that the same sums are computed
# by a log-gamma difference. Neither fitting nor emission filters depth.
_PREFIX = 4096


def _stirling(x):
    """Log-gamma and digamma corrections to their leading terms at x >= 12."""
    inv = 1/x
    u = inv*inv
    return (
        inv*(1/12 + u*(-1/360 + u*(1/1260 + u*(-1/1680 + u/1188)))),
        -.5*inv + u*(-1/12 + u*(1/120 + u*(-1/252 + u*(1/240 - u/132)))),
    )


def _tail(n, p, inv):
    """Sum log(p+j/kappa) and its p-derivative, j=0..n-1, inv=1/kappa."""
    # Move the two gamma arguments into Stirling's range with at most
    # 12 leading terms. The next correction is under 4e-15 at 12.
    shift = min(n, 12) if p < 12*inv else 0
    value = grad = 0.
    for j in range(shift):
        t = p+j*inv
        value += math.log(t)
        grad += 1/t
    if shift < n:
        n -= shift
        p += shift*inv
        start = p/inv
        end = start+n
        low, dl = _stirling(start)
        high, dh = _stirling(end)
        ratio = math.log1p(n/start)
        value += n*math.log(p) + ((end-.5)*ratio-n) + (high-low)
        grad += (ratio + (dh-dl))/inv
    return value, grad


def _component_rows(r, a, ends, e, q, rho, derivatives):
    """Two homozygotes and both signs of a heterozygote. Sites are grouped by person."""
    values = np.empty((8 if derivatives else 4, len(r)))
    # A subnormal intraclass correlation has a nonrepresentable
    # reciprocal concentration. Evaluate its binomial limit.
    inv = 0. if rho <= np.finfo(np.float64).tiny else rho / (1-rho)
    limit = 0
    if inv:
        for j in range(len(r)):
            # Deeper counts use the analytic tail and never index this table.
            depth = r[j]+a[j]
            if depth <= _PREFIX:
                limit = max(limit, depth)
    table = np.zeros((3, limit+1, 2))
    first = 0
    for i in range(len(ends)):
        stop = ends[i]
        le, correct = math.log(e[i]), math.log1p(-e[i])
        b = q[i]
        lq, lref = math.log(b), math.log1p(-b)
        if inv:
            end = 0
            for j in range(first, stop):
                depth = r[j]+a[j]
                if depth <= limit:
                    end = max(end, depth)
            for k in range(3):
                p = b if k == 0 else 1-b if k == 1 else 1.
                for j in range(end):
                    factor = p+j*inv
                    table[k,j+1,0] = table[k,j,0]+math.log(factor)
                    table[k,j+1,1] = table[k,j,1]+1/factor
        for j in range(first, stop):
            x, y = a[j], r[j]
            values[0,j] = x*le+y*correct
            values[3,j] = y*le+x*correct
            if not inv:
                values[1,j] = x*lq+y*lref
                values[2,j] = y*lq+x*lref
                if derivatives:
                    values[4,j] = x/b-y/(1-b)
                    values[5,j] = y/b-x/(1-b)
                    values[6,j] = values[7,j] = 0.
                continue
            if x+y <= limit:
                sx, dx = table[0,x,0], table[0,x,1]
                sy, dy = table[0,y,0], table[0,y,1]
                tx, ex = table[1,x,0], table[1,x,1]
                ty, ey = table[1,y,0], table[1,y,1]
                den, dt = table[2,x+y,0], table[2,x+y,1]
            else:
                sx, dx = _tail(x, b, inv)
                sy, dy = _tail(y, b, inv)
                tx, ex = _tail(x, 1-b, inv)
                ty, ey = _tail(y, 1-b, inv)
                den, dt = _tail(x+y, 1., inv)
            values[1,j], values[2,j] = sx+ty-den, sy+tx-den
            if derivatives:
                values[4,j], values[5,j] = dx-ey, dy-ex
                # d/d log kappa of one rising term is p*d/dp - count.
                # The -count terms cancel against the denominator.
                values[6,j] = b*dx+(1-b)*ey-dt
                values[7,j] = b*dy+(1-b)*ex-dt
        first = stop
    return values


@cache
def _kernel():
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(_stirling)
    register_jitable(_tail)
    return njit(cache=True, nogil=True)(_component_rows)


def _components(r, a, ends, e, q, rho, derivatives):
    inputs = (r.ravel(), a.ravel(), ends, np.require(e, requirements=["C","W"]),
              np.require(q, requirements=["C","W"]))
    return _kernel()(*inputs, float(rho), derivatives)


def _observed(ad):
    first, second = ad[..., 0], ad[..., 1]
    return (first >= 0) & (second >= 0) & ((first > 0) | (second > 0))


def _emit(ad, models, weights, shared_sign, coding=None, skew_out=None, extra_weight=None, count_scale=None,
          precision=None):
    seen = _observed(ad)
    # 64-bit arithmetic before summing the counts. When even one component
    # is unavailable the total depth is unknown. Preserve that in the mask.
    r = np.where(seen, ad[..., 0], 0).astype(np.int64)
    a = np.where(seen, ad[..., 1], 0).astype(np.int64)
    contrast = .5*(r-a)/np.maximum(1, r+a) if skew_out is not None else None
    # Unaffected columns have exactly zero mixture weight. Do not
    # materialize a second likelihood table for the rest of the tile.
    extra = None
    if extra_weight is not None:
        weight = np.asarray(extra_weight, dtype=float)
        if weight.shape != (ad.shape[1],) or not np.all((weight >= 0.) & (weight <= 1.)):
            raise ValueError("one extra-copy weight in [0,1] required per marker")
        ix = np.flatnonzero(weight)
        if len(ix):
            extra = ix, weight[ix]
    result = None
    with np.errstate(under="ignore"):
        for law, w, shared in zip(models, weights, shared_sign, strict=True):
            if not w:
                continue
            if law.error.shape != (len(ad),):
                raise ValueError("read fit and AD sample axes differ")
            prior = law.odds(coding, ad.shape[1])
            h0, folded, common, h2, skew = _sign_laws(r, a, law, shared, prior, contrast, extra, precision)
            het = common if shared == 1 else folded
            if 0 < shared < 1:
                het = np.logaddexp(common + np.log(shared), folded + np.log1p(-shared))
            values = np.stack((h0, het, h2), axis=-1)
            values += np.log(w)
            if skew_out is not None:
                # Mix conditional on the heterozygous count. Both unscaled
                # likelihoods can underflow at high depth.
                if result is not None:
                    fraction = expit(values[..., 1] - result[..., 1])
                    skew = (1-fraction)*skew_out + fraction*skew
                skew_out[:] = skew
            if result is None:
                result = values
            else:
                np.logaddexp(result, values, out=result)
    peak = np.maximum(np.maximum(result[...,0], result[...,2]), result[...,1])
    if count_scale is not None:
        # Unknown ALT fraction with Jeffreys' prior. Both likelihoods
        # omit the same binomial coefficient. Keep their relative scale
        # before centering the three genotype likelihoods.
        count_scale[:] = peak + math.log(math.pi) - betaln(r+.5, a+.5)
    result -= peak[...,None]
    result[~seen] = 0.
    if skew_out is not None:
        skew_out[~seen] = 0.
    return result, seen


def cell_log_likelihood(ad, *, error=.02, balance=.5, dispersion=0.):
    """Maximum-zero log GLs [sample, site, dosage] for a given read law.

    Error and balance may be scalar or sample vectors, 0 < error < 1/2,
    0 < balance < 1. Balance is a heterozygote fraction up to exchange
    of the alleles. Scalar dispersion in [0, 1) gives beta-binomial
    correlation. A complete pair at zero depth and every incomplete
    count pair give three zero log likelihoods.
    """
    ad = _counts(ad)
    e, b = _vector("error", error, len(ad)), _vector("balance", balance, len(ad))
    if not np.all((e > 0) & (e < .5)) or not np.all((b > 0) & (b < 1)):
        raise ValueError("require 0 < error < 0.5 and 0 < balance < 1")
    if not np.isscalar(dispersion) or not 0 <= dispersion < 1:
        raise ValueError("dispersion must lie in [0, 1)")
    law = ReadLaw("supplied", e, np.minimum(b, 1-b), float(dispersion), np.empty(0))
    return _emit(ad, (law,), (1.,), (0.,))[0]


def _fixed(n):
    return ReadLaw("fixed", np.full(n, .02), np.full(n, .5), 0., np.zeros(n))


def emissions(ad, fit=None, *, independent=False, coding=None, skew_out=None, extra_weight=None, count_scale=None,
              precision=None):
    """Return maximum-zero log GLs and the complete positive-depth mask.

    Pass a ReadFit for the same ordered samples. Omit it for the fixed
    0.02-error binomial. Supply all rows at a site. A common latent sign
    gives single-sample likelihoods conditional on other samples. For
    products across samples use independent=True to avoid reusing the
    same observations. Use fit.coding(ref, alt, bp) on labelled sites.
    Without physical allele labels the direction integrates to equal
    probabilities. With independent signs, skew_out can receive the
    representative-read contrast in a float64 array [sample, site].
    extra_weight[site] is a fixed regional sensitivity to reads from a
    third copy. An optional count_scale buffer receives the log ratio
    of the maximum genotype likelihood to a free read fraction, one
    value per cell. The extra allele and its presence are marginalized in the cell
    likelihood. This approximation does not resolve a shared paralog.
    Work and space scale with cells at any depth.
    """
    ad = _counts(ad)
    if skew_out is not None and not independent:
        raise ValueError("ordered founder evidence requires independent signs")
    if fit is None:
        return _emit(ad, (_fixed(len(ad)),), (1.,), (0.,), skew_out=skew_out,
                     extra_weight=extra_weight, count_scale=count_scale)
    shared = np.zeros_like(fit.shared_sign) if independent else fit.shared_sign
    return _emit(ad, fit.models, fit.weights, shared, coding, skew_out, extra_weight, count_scale, precision)


# A row of triangular counts through 32 reads needs 289 int64 counters,
# about 2.3 KiB. All other pairs use the same keyed counts, stored sparsely.
_DENSE_D = np.arange(DENSE_DEPTH+1, dtype=np.int64)
_DENSE_D = np.repeat(_DENSE_D, _DENSE_D//2+1)
_DENSE_A = np.arange(len(_DENSE_D)) - (_DENSE_D+1)**2//4
_DENSE_KEY = (_DENSE_D.astype(np.uint64)<<np.uint64(32)) | _DENSE_A.astype(np.uint64)


def _rare_counts(depth, minor, high):
    """One sparse key per high-depth cell for both sizing and fitting."""
    rows, cols = np.nonzero(high)
    keys = (depth[rows, cols].astype(np.uint64) << np.uint64(32)) | minor[rows, cols].astype(np.uint64)
    return _fold_counts(rows, keys)


def sparse_bound(entries):
    """Bound storage for distinct deep counts in the fitted histogram."""
    # Two input rows per distinct triple at compaction. Allow 48 B
    # for their storage, 48 B for the join, 136 B for radix ordering,
    # run boundaries and weights, and 24 B for the reduced triple.
    # The incoming tile has its own workspace.
    return 256 * entries


def sparse_workspace(ad, passing):
    """Bytes above the dense fit allowance for these full sample rows.

    Count each distinct high-depth training pair at most once per library.
    Passing sites also include the later validation fold and sites that
    might be removed at recount, so this bounds the fitted histogram.
    """
    entries = 0
    for row in ad:
        d = row[:,0].astype(np.int64) + row[:,1]
        minor = np.minimum(row[:,0], row[:,1])
        high = passing & (minor >= 0) & (d > DENSE_DEPTH)
        if high.any():
            entries += len(_rare_counts(d[None], minor[None], high[None])[0])
    return sparse_bound(entries)


def _fold_counts(rows, keys, weights=None):
    """Exact sorted (library, folded genotype counts, multiplicity) runs."""
    order = integer_order(rows, keys)
    rows, keys = rows[order], keys[order]
    first = np.r_[0, 1 + np.flatnonzero((rows[1:] != rows[:-1]) | (keys[1:] != keys[:-1]))]
    if weights is None:
        counts = np.diff(first, append=len(order))
    else:
        counts = np.add.reduceat(weights[order], first)
    return rows[first], keys[first], counts


class _Training:
    """Folded sufficient statistics, one histogram per sample across all tiles."""

    def __init__(self,n):
        self.common = np.zeros((n,len(_DENSE_D)), np.int64)
        self.rare = ()
        self.used = 0

    @staticmethod
    def fold(counts):
        # Entry zero has no likelihood and absorbs neutral cells.
        d = counts.sum(axis=2,dtype=np.int64)
        a = np.minimum(counts[...,0],counts[...,1]).astype(np.int64)
        # A single read contributes exactly log(1/2) to the training
        # objective for every parameter under either dosage class.
        d[(a < 0) | (d == 1)] = 0
        high = d > DENSE_DEPTH
        sparse = None
        if high.any():
            sparse = _rare_counts(d, a, high)
        d[high] = 0
        bins = (d+1)**2//4 + a
        bins[d == 0] = 0
        bins += len(_DENSE_D)*np.arange(len(d))[:,None]
        return bins, sparse

    def add(self, bins, sparse):
        if sparse is not None:
            # Compact only after accepting at least as many incoming
            # runs as the previous distinct set. Total ordering work is
            # linear in all tile entries even when the same pairs recur.
            if not self.rare or self.used + len(sparse[0]) > len(self.rare[0]):
                if self.rare:
                    combined = tuple(np.concatenate((old[:self.used], fresh))
                                     for old, fresh in zip(self.rare, sparse, strict=True))
                    sparse = _fold_counts(*combined)
                self.rare = tuple(np.empty(2*len(a), a.dtype) for a in sparse)
                self.used = 0
            for dest, a in zip(self.rare, sparse, strict=True):
                dest[self.used:self.used+len(a)] = a
            self.used += len(sparse[0])
        self.common += np.bincount(bins.ravel(),minlength=self.common.size).reshape(self.common.shape)

    def histogram(self):
        from hashlib import blake2b

        # A changed coordinate order can send a numerical line search to
        # a different mode. Sort folded sufficient statistics, never IDs.
        # Two fixed-size numeric sort keys allow stable radix sorting.
        self.common[:,0] = 0
        if self.used:
            ids, tail, values = _fold_counts(*(a[:self.used] for a in self.rare))
            end = np.r_[0, np.bincount(ids, minlength=len(self.common)).cumsum()]
        keys, weights = [], []
        tags = np.empty((2,len(self.common)),np.uint64)
        for i,row in enumerate(self.common):
            cols = np.flatnonzero(row)
            key, count = _DENSE_KEY[cols], row[cols]
            if self.used and end[i] < end[i+1]:
                section = slice(end[i], end[i+1])
                key = np.concatenate((key, tail[section]))
                count = np.concatenate((count, values[section]))
            keys.append(key)
            weights.append(count)
            digest = blake2b(key.astype("<u8",copy=False),digest_size=16)
            digest.update(count.astype("<i8",copy=False))
            tags[:,i] = np.frombuffer(digest.digest(),"<u8")
        order = integer_order(*tags)
        sizes = np.fromiter(map(len,keys),np.int64,count=len(keys))[order]
        trained = sizes>0
        order = np.r_[order[trained],order[~trained]]
        active = int(np.count_nonzero(trained))
        sample = np.repeat(np.arange(active), sizes[trained])
        key = np.concatenate([keys[i] for i in order])
        depth = (key >> np.uint64(32)).astype(np.int64)
        a = (key & np.uint64(0xffffffff)).astype(np.int64)
        return order,active,(sample,depth-a,a,np.concatenate([weights[i] for i in order]))


def _split(left, right):
    """Log total and left-hand responsibility in one pass."""
    factor = math.exp(-abs(left - right))
    total = max(left, right) + math.log1p(factor)
    return total, (1. if left >= right else factor) / (1. + factor)


def _square_tail(p, step):
    """Euler–Maclaurin correction for sum 1/(p+j*step)², p/step >= 12."""
    x = step/p
    u = x*x
    return (.5 + x*(1/6 + u*(-1/30 + u*(1/42 + u*(-1/30 + u*(5/66))))))/(p*p)


def _squares(count, step):
    """Finite inverse-square sum at balance, including the binomial limit."""
    if step == 0.:
        return 4.*count
    p = .5
    shift = min(12, count) if p < 12*step else 0
    total = 0.
    for j in range(shift):
        total += 1./(p+j*step)**2
    p += shift*step
    n = count-shift
    end = p+n*step
    return total + n/(p*end) + (_square_tail(p, step)-_square_tail(end, step))


def _gradient(terms, r, a, ends, counts, error, hetero, contrast, rho):
    """Folded log likelihood and score by library.

    Coordinates are logit(h), logit(2e), squared relative imbalance u
    and intraclass correlation rho. Positive and negative signs are
    marginalized before differentiation. At u=0 the folded probability
    is even in sqrt(u). Its slope is half the second derivative with
    respect to sqrt(u), including the square of the first log derivative.
    """
    scores = np.empty((len(ends), 8))
    wrong, right = _ERROR_PRIOR
    step = rho/(1.-rho)
    begin = 0
    for i in range(len(ends)):
        idx = i if len(error)>1 else 0
        e, h, c = error[idx], hetero[i], contrast[idx]
        q = e+(.5-e)*(1.-c)
        log_h, log_hom = math.log(h), math.log1p(-h)
        value = err = bal = prevalence = scale = 0.
        # For x = logit(2e), the two derivatives of a homozygote
        # likelihood use the mean and variance of its oriented errors.
        de = e*(1.-2.*e)
        ratio = (1.-2.*e)/(1.-e)
        dr = -de/(1.-e)**2
        hh, hx = -h*(1.-h), 0.
        xx_fixed = -2.*wrong*de - right*(de*ratio+e*dr)
        for j in range(begin, ends[i]):
            hom, opposite = _split(terms[3,j], terms[0,j])
            het, sign = _split(terms[1,j], terms[2,j])
            log_p, z = _split(het + log_h, hom + log_hom)
            w = counts[j]
            x, y = a[j], r[j]
            value += w*(log_p-math.log(2.))
            centered = x+(y-x)*opposite-(x+y)*e
            mean = centered*ratio
            variance = opposite*(1.-opposite)*((y-x)*ratio)**2
            second = variance-(x+y)*de*ratio+centered*dr
            err += w*(1.-z)*mean
            prevalence += w*(z-h)
            # Curvature of the two mixture logits at fixed heterozygote
            # balance. Account for the posterior response of z as well.
            hh += w*(z*(1.-z)-h*(1.-h))
            hx -= w*z*(1.-z)*mean
            xx_fixed += w*(1.-z)*(second+z*mean*mean)
            if c > 0.:
                bal += w*z*(sign*terms[4,j]+(1.-sign)*terms[5,j])
            else:
                second = terms[4,j]**2 - _squares(x, step) - _squares(y, step)
                bal += w*z*.5*second
            if rho > 0.:
                scale -= w*z*(sign*terms[6,j]+(1.-sign)*terms[7,j])
            else:
                # At rho=0 differentiate the rising products directly.
                # Cast before multiplication for two int32 count channels.
                xx, yy = float(x)*(x-1), float(y)*(y-1)
                xy = float(x+y)*(x+y-1)
                scale += .5*w*z*((sign*xx+(1.-sign)*yy)/q +
                                 (sign*yy+(1.-sign)*xx)/(1.-q) - xy)
        value += wrong*math.log(e) + right*math.log1p(-e) + .5*(log_h+log_hom)
        err += wrong*(1.-2.*e) - right*e*ratio
        scores[i, 0] = value
        scores[i, 1] = prevalence + .5-h
        scores[i, 2] = err + c*bal*de
        scores[i, 3] = -.5*(.5-e)*bal/c if c > 0. else (.5-e)**2*bal
        scores[i, 4] = scale/(rho*(1.-rho)) if rho > 0. else scale
        scores[i, 5] = hh
        scores[i, 6] = hx
        scores[i, 7] = xx_fixed
        begin = ends[i]
    return scores


@cache
def _reducer():
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(_split)
    register_jitable(_square_tail)
    register_jitable(_squares)
    return njit(cache=True,nogil=True)(_gradient)


def _model_name(individual, spread, fair):
    level = "sample" if individual else "shared"
    family = "beta" if spread else "binomial"
    return f"{level}_{family}" + ("_fair" if fair else "")


def _direction_step(score, curvature, local, fixed, damping):
    """Solve the constrained Newton system by eliminating each small local block."""
    # Fixed axes have no step. Scale the diagonal in natural information
    # units with at least one unit for locally flat directions.
    size = score.shape[1]
    index = np.arange(size)
    mat = np.where(fixed[:, :, None] | fixed[:, None, :], 0., curvature)
    rhs = np.where(fixed, 0., score)
    mat[:, index, index] += fixed + damping*np.maximum(1., abs(mat[:, index, index]))
    private = mat[:, :local, :local]
    links = mat[:, :local, local:]
    # Require positive curvature for both halves of the same system.
    np.linalg.cholesky(private)
    parts = np.linalg.solve(private, np.concatenate((rhs[:, :local, None], links), axis=2))
    step = np.empty_like(score)
    step[:, :local] = parts[:, :, 0]
    if local < size:
        cross = links.transpose(0, 2, 1)
        pooled = (mat[:, local:, local:] - cross @ parts[:, :, 1:]).sum(axis=0)
        target = (rhs[:, local:] - np.einsum("nij,ni->nj", links, parts[:, :, 0])).sum(axis=0)
        np.linalg.cholesky(pooled)
        common = np.linalg.solve(pooled, target)
        step[:, local:] = common
        step[:, :local] -= parts[:, :, 1:] @ common
    return step


def _curvature(score_at, point, high, axes, grad, fixed_balance):
    """Exact logit block and at most two finite differences of the score."""
    hessian = np.empty((*grad.shape, len(axes)))
    # A first difference balances truncation against rounding at
    # sqrt(eps). The shape scores divide by the distance to a boundary.
    # There the error can grow as eps/step², giving a cube-root step.
    eps = np.finfo(float).eps
    for j in range(2, len(axes)):
        k = axes[j]
        edge = np.minimum(point[:, k], 1.-point[:, k])
        delta = np.sqrt(eps/np.maximum(np.cbrt(eps), edge))
        delta[point[:, k]+delta > high[k]] *= -1.
        trial = point.copy()
        trial[:, k] += delta
        hessian[:, :, j] = (score_at(trial)[1]-grad)/delta[:, None]
    hh, hx, xx = fixed_balance.T
    if 2 in axes:
        # v = (.5-q)² = (.5-e)²u. Holding v fixed while changing
        # x = logit(2e) differentiates along (1, 4eu) in (x,u).
        # Transform the two known directional derivatives back to x.
        e = .5*expit(point[:, 1])
        du = 4.*e*point[:, 2]
        hx = hx - du*hessian[:, 0, 2]
        xx = xx - du*(2.*hessian[:, 1, 2] + du*hessian[:, 2, 2] + (1.+2.*e)*grad[:, 2])
    hessian[:, 0, 0], hessian[:, 1, 1] = hh, xx
    hessian[:, 0, 1] = hessian[:, 1, 0] = hx
    hessian[:, 2:, :2] = hessian[:, :2, 2:].transpose(0, 2, 1)
    return -.5*(hessian+hessian.transpose(0, 2, 1))


def _maximize(score_at, point, low, high, axes, local, probe):
    """Damped projected Newton steps with a bounded number of score passes.

    A library contributes only to its own parameters and up to three
    shared parameters. Only the two heterozygote shape coordinates
    require extra score passes. This avoids a dense Hessian
    over samples. The acceptance check always uses the original likelihood.
    """
    # Test improvement in total nats, allowing for cancellation when
    # the absolute likelihood is large. Resolve a predictive log weight
    # to 1e-7 unless 64 rounding units at that scale are already larger.
    value, grad, fixed_balance = score_at(point)
    used = 1
    # At the binomial limit every distorted heterozygote can already
    # look homozygous. The local derivative then misses a separate
    # maximum. Pick one start by comparing the same objective at
    # successive doublings of excess count variance. With two int32
    # counts this takes at most 32 probes, charged as ordinary passes.
    while 0. < probe < 1.:
        trial = point.copy()
        trial[:, 3] = probe
        result = score_at(trial)
        used += 1
        if np.sum(result[0]-value) > 0.:
            point = trial
            value, grad, fixed_balance = result
        probe *= 2.
    tol = max(1.e-7, 64*np.finfo(float).eps*abs(value.sum()))
    ridge = np.finfo(float).eps**(1./6.)
    damping = 0.
    iterations = 0
    # Charge both curvature and refused proposals to the same budget.
    probes = len(axes)-2
    while used+probes < 600:
        iterations += 1
        curvature = _curvature(score_at, point, high, axes, grad, fixed_balance)
        used += probes
        # The projected score of a shared parameter belongs to the
        # complete panel, even when individual libraries disagree.
        score = grad.copy()
        score[:, local:] = grad[:, local:].sum(axis=0)
        location = point[:, axes]
        fixed = ((location <= low[axes]) & (score < 0.)) | ((location >= high[axes]) & (score > 0.))
        if not np.isfinite(curvature).all() or not np.isfinite(score).all():
            raise FloatingPointError("nonfinite folded count derivatives")
        # Increase damping geometrically until both information blocks
        # are positive and the projected direction improves the fit.
        while used < 600 and damping < 1./np.finfo(float).eps:
            try:
                step = _direction_step(grad, curvature, local, fixed, damping)
            except np.linalg.LinAlgError:
                damping = max(ridge, 4.*damping)
                continue
            trial = point.copy()
            trial[:, axes] = np.clip(location+step, low[axes], high[axes])
            delta = trial[:, axes]-location
            slope = np.sum(grad*delta)
            if np.isfinite(slope) and slope >= 0.:
                converged = False
                if slope < tol:
                    # A damped step alone can be small far from the optimum.
                    # Check the projected score in the undamped diagonal
                    # metric before subtracting two large log likelihoods.
                    diag = np.diagonal(curvature, axis1=1, axis2=2).copy()
                    diag[:, local:] = diag[:, local:].sum(axis=0)
                    move = np.clip(score/np.maximum(1., abs(diag)),
                                   low[axes]-location, high[axes]-location)
                    converged = np.sum(grad*move) <= tol
                new_value, new_grad, new_block = score_at(trial)
                used += 1
                gain = np.sum(new_value-value)
                if converged:
                    # Stationarity belongs to the current fit. Never
                    # publish an unverified extrapolation on a flat ridge.
                    accept = np.isfinite(gain) and gain >= -tol and np.isfinite(new_grad).all()
                    return (trial if accept else point), iterations
                if gain > 0.:
                    predicted = slope - .5*np.einsum("ni,nij,nj->", delta, curvature, delta)
                    point, value, grad, fixed_balance = trial, new_value, new_grad, new_block
                    if gain > .5*predicted:
                        damping = damping*.25 if damping >= ridge else 0.
                    break
            damping = max(ridge, 4.*damping)
        else:
            break
    raise RuntimeError("folded read likelihood did not converge")


def _candidate(hist, initial, individual, spread, fair, *, evaluate=None):
    """Profile per-library heterozygosity alongside each supported read law.

    With u the squared relative imbalance, q = .5 - (.5-e) sqrt(u).
    This is the same folded model and prior. Zero dispersion is an
    ordinary boundary. The imbalance starts just off balance to keep
    its curvature distinct from that of a common dispersion.
    """
    from scipy.special import logit

    s, r, a, counts = hist
    n = len(initial.error)
    width = n if individual else 1
    e0, q0 = initial.error[:width], initial.balance[:width]
    point = np.zeros((n, 4))
    point[:, 0] = logit(initial.heterozygosity)
    point[:, 1] = logit(2*e0)
    if not fair:
        point[:, 2] = np.maximum(.1, (.5-q0)/(.5-e0))**2
    limit = -np.log(np.finfo(float).eps)
    low = np.array([-limit, -limit, 0., 0.])
    high = np.array([limit, limit, 1., 1.-np.finfo(float).eps])
    axes = [0, 1]
    if not fair:
        axes.append(2)
    local = len(axes) if individual else 1
    if spread:
        axes.append(3)

    per_person = np.bincount(s, minlength=n).cumsum()
    pieces = _parts(n, len(s))
    spans = []
    for j in range(pieces):
        lo, hi = n*j//pieces, n*(j+1)//pieces
        begin = int(per_person[lo-1]) if lo else 0
        spans.append((slice(lo, hi), slice(begin, per_person[hi-1]), per_person[lo:hi]-begin))

    def decode(x):
        h = expit(x[:, 0])
        error = .5*expit(x[:width, 1])
        c = np.sqrt(x[:width, 2])
        return error, error+(.5-error)*(1.-c), c, h, float(x[0, 3])

    def objective(x):
        error, q, c, h, rho = decode(x)
        totals = np.empty((n, 8))

        def score(item):
            rows, cells, ends = item
            groups = rows if individual else slice(None)
            limits = ends if individual else ends[-1:]
            terms = _components(r[cells], a[cells], limits, error[groups], q[groups], rho, True)
            totals[rows] = _reducer()(terms, r[cells], a[cells], ends, counts[cells], error[groups],
                                      h[rows], c[groups], rho)

        if evaluate is None:
            for span in spans:
                score(span)
        else:
            evaluate(score, spans)
        return totals[:, 0], totals[:, 1:5][:, axes].copy(), totals[:, 5:]

    # A depth-d heterozygote has variance inflation 1+(d-1)rho.
    # Start the search at one extra binomial variance at the mean
    # observed depth, or halfway through the feasible range if smaller.
    probe = 1./max(2., np.average(a+r, weights=counts)-1.) if spread else 0.
    optimum, steps = _maximize(objective, point, low, high, axes, local, probe)
    e, q, _, h, rho = decode(optimum)
    model = _model_name(individual, spread, fair)
    return ReadLaw(model, np.broadcast_to(e, (n,)), np.broadcast_to(q, (n,)), rho, h), steps


def _orientation(q, error, plus, minus, prior, contrast):
    """Contrast for a designated read from the first rather than second copy.

    At a given sign with ALT fraction p, conditioning on the identity of
    the target homologue changes its ALT probability by ±(q−error).
    Exchangeability gives P(ALT | count) = a/D even under dispersion.
    Average the two resulting factors over the posterior sign.
    """
    sign = np.tanh(.5*(plus - minus + prior))
    return (q - error)/(q*(1 - q)) * (contrast - (.5 - q)*sign)


def _oriented(plus, minus, odds):
    return np.logaddexp(plus - np.logaddexp(0., -odds), minus - np.logaddexp(0., odds))


def _peer_sign(log_ratio, precision):
    """Weighted sign evidence outside the entire recipient measurement.

    Sum disjoint prefixes and suffixes so a large private term cannot
    swamp a much smaller contribution after subtraction.
    """
    from .dosages import exclusion_groups

    n = len(log_ratio)
    if not n:
        return log_ratio
    labels = None
    if precision is not None:
        log_ratio *= precision.weight[:, None]
        labels = precision.component
    order, cuts = exclusion_groups(n, labels)
    totals = np.add.reduceat(log_ratio[order], cuts[:-1], axis=0)
    other = np.zeros_like(totals)
    other[1:] = np.cumsum(totals[:-1], axis=0)
    other[:-1] += np.cumsum(totals[:0:-1], axis=0)[::-1]
    log_ratio[order] = np.repeat(other, np.diff(cuts), axis=0)
    return log_ratio


def _sign_laws(r, a, law, shared, prior, contrast, extra=None, precision=None):
    """Integrate extra-copy uncertainty before learning orientation from peers."""
    ends = np.arange(1, len(r)+1, dtype=np.int64)*r.shape[1]
    terms = _components(r, a, ends, law.error, law.balance, law.dispersion, False)
    h0, plus, minus, h2 = terms.reshape((4, *r.shape))
    skew = None
    if contrast is not None:
        skew = _orientation(law.balance[:, None], law.error[:, None], plus, minus, prior, contrast)
    if extra is not None:
        # One equally sampled, unassigned copy has a fair allele. The
        # target genotype still has dosage 0, 1 or 2. A singleton ALT
        # among three copies yields q = (1-e+2e)/3. Its ordered shift
        # (1-2e)/3 is q-e, so the designated-read calculation is shared.
        ix, weight = extra
        q = (1. + law.error)/3.
        block = _components(r[:, ix], a[:, ix], np.arange(1, len(r)+1, dtype=np.int64)*len(ix),
                            law.error, q, law.dispersion, False)
        _, low, high, _ = block.reshape((4, len(r), len(ix)))
        mixed = np.logaddexp(low, high) - math.log(2.)
        with np.errstate(divide="ignore"):
            tagged = mixed + np.log(weight)
            keep = np.log1p(-weight)
            if skew is not None:
                own = _oriented(plus[:, ix], minus[:, ix], prior[ix])
                fraction = expit(tagged - keep - own)
                other = _orientation(q[:, None], law.error[:, None], low, high, 0., contrast[:, ix])
                skew[:, ix] += fraction*(other - skew[:, ix])
            for homo, singleton in ((h0, low), (h2, high)):
                homo[:, ix] = np.logaddexp(np.log1p(-.5*weight) + homo[:, ix],
                                            np.log(.5*weight) + singleton)
            for signed in (plus, minus):
                signed[:, ix] = np.logaddexp(keep + signed[:, ix], tagged)
    if np.all(law.balance == .5):
        # Both orientations are identical, so peers supply no sign information.
        return h0, plus, plus, h2, skew
    folded = _oriented(plus, minus, prior)
    if not shared:
        return h0, folded, folded, h2, skew
    # Each person supplies sign odds under the fitted nuisance mixture.
    # No views of the same reads can vote on their own orientation.
    h = law.heterozygosity[:, None]
    hom = np.logaddexp(h0, h2) - np.log(2.) + np.log1p(-h)
    ln_h = np.log(h)
    log_ratio = np.logaddexp(hom, plus+ln_h) - np.logaddexp(hom, minus+ln_h)
    other = _peer_sign(log_ratio, precision)
    return h0, folded, _oriented(plus, minus, prior + other), h2, skew


def _held_pairs(ad):
    """Index complete positive counts once per tile for all candidate laws.

    Reuse each ordinary folded pair within a library. A negative index
    exchanges its two orientations. High counts use their own slots, so
    workspace depends on tile size only, even at maximum int32 depth.
    """
    n, sites = ad.shape[:2]
    index = np.zeros((n, sites), np.int64)
    r, a = np.empty(n*sites, np.int64), np.empty(n*sites, np.int64)
    ends = np.empty(n, np.int64)
    table = np.zeros(len(_DENSE_D), np.int64)
    used = 0
    for i in range(n):
        start = used
        for t in range(sites):
            x, y = ad[i,t,0], ad[i,t,1]
            d = np.int64(x)+y
            if x < 0 or y < 0 or not d:
                continue
            slot = (d+1)**2//4 + min(x,y) if d <= DENSE_DEPTH else 0
            code = table[slot] if slot else 0
            if code <= start:
                r[used], a[used] = max(x,y), min(x,y)
                used += 1
                table[slot] = code = used
            index[i,t] = code if x >= y else -code
        ends[i] = used
    return r[:used], a[:used], ends, index


def _predict(terms, ends, index, h, prior):
    """Held log predictive densities by marker, omitting binomial coefficients.

    Reuse component scratch for the folded and two sign-specific log
    densities after integrating dosage. At each site sum the log sign
    ratios. Removing the focal term from that sum conditions only on peers.
    """
    n, sites = index.shape
    first = 0
    fair = True
    for i in range(n):
        lh, lm = math.log(h[i]), math.log1p(-h[i])-math.log(2.)
        for j in range(first, ends[i]):
            hom = np.logaddexp(terms[0,j], terms[3,j]) + lm
            u = np.logaddexp(hom, terms[1,j] + lh)
            v = np.logaddexp(hom, terms[2,j] + lh)
            if u != v:
                fair = False
            terms[0,j] = u if u == v else np.logaddexp(u,v)-math.log(2.)
            terms[1,j], terms[2,j] = u, v
        first = ends[i]
    out = np.zeros((3, sites))
    for t in range(sites):
        folded = independent = 0.
        # Both sign hypotheses start with the same out-of-stretch evidence.
        ratio = prior[t]
        positive = -np.logaddexp(0., -ratio)
        negative = -np.logaddexp(0., ratio)
        for i in range(n):
            k = index[i,t]
            if k:
                j = abs(k)-1
                folded += terms[0,j]
                u, v = terms[1,j], terms[2,j]
                if k < 0:
                    u, v = v, u
                ratio += u-v
                if prior[t] and not fair:
                    independent += np.logaddexp(u+positive, v+negative)
        out[0,t] = folded
        out[1,t] = independent if prior[t] and not fair else folded
        if fair:
            out[2,t] = folded
            continue
        # In the orientation favoured by the total S, the conditional
        # score is u + log(1+exp(-S)) - log(1+exp(-(S-(u-v)))).
        # Taking S >= 0 avoids subtracting large common terms.
        correction = math.log1p(math.exp(-abs(ratio)))
        total = 0.
        for i in range(n):
            k = index[i,t]
            if k:
                j = abs(k)-1
                u, v = terms[1,j], terms[2,j]
                if u == v:
                    total += u
                else:
                    if (ratio >= 0) != (k > 0):
                        u, v = v, u
                    other = abs(ratio)-(u-v)
                    total += u + correction - np.logaddexp(0., -other)
        out[2,t] = total
    return out


@cache
def _indexer():
    from numba import njit

    return njit(cache=True, nogil=True)(_held_pairs)


@cache
def _predictor():
    from numba import njit

    return njit(cache=True, nogil=True)(_predict)


def _held_scores(pairs, model, coding=None):
    r, a, ends, index = pairs
    terms = _components(r, a, ends, model.error, model.balance, model.dispersion, False)
    return _predictor()(terms, ends, index, model.heterozygosity, model.odds(coding, index.shape[1]))


def _exclude(code, group):
    return code + np.sign(code)*6*group


def _base_pairs(alleles):
    """Six unordered SNP pairs, signed by the current REF to ALT order."""
    first, second = np.searchsorted(np.array(list("ACGT"), "S1"), np.asarray(alleles, "S1"))
    lo, hi = np.minimum(first, second), np.maximum(first, second)
    return np.sign(second-first) * (1 + lo + hi*(hi-1)//2)


def _moments(ad, model, code, index, dest):
    """Factorial contrasts for the sign and the nuisance error of each base pair.

    For latent ALT fraction p, v estimates p(1-p) and fourth its square.
    x and y remove either homozygote at the fitted error, while z cancels
    either heterozygote. Use j, k and c to estimate the contribution
    of a small pair-specific change in homozygote error. The projection
    is approximate since c also counts heterozygous cells.
    """
    r, a = np.moveaxis(ad.astype(float), 2, 0)
    d = r+a
    valid = (d >= 3) & (r >= 0) & (a >= 0)
    four = valid & (d >= 4)
    e = (model.error*(1-model.error))[:, None]
    q, rho = model.balance[:, None], model.dispersion
    pair = q*(1-q)*(1-rho)
    b = pair-e
    m = (1-2*q)*(pair*(1-rho)/(1+rho)-e)
    # Var[p(1-p)] + b² for a beta-binomial heterozygote.
    c = b*b + pair*rho*(1-pair*(4+2*rho))/((1+rho)*(1+2*rho))
    u = np.sign(code)*(r-a)/np.where(valid, d, np.inf)
    v = r*a/np.where(valid, d*(d-1), np.inf)
    fourth = v*(r-1)*(a-1)/np.where(four, (d-2)*(d-3), np.inf)
    j, k = b*b*m*u, b*m*m*valid
    x = j*(v*d/np.where(valid, d-2, np.inf)-e)
    y = k*(v-e)
    z = four*(c*(v-e)-b*(fourth-2*e*v+e*e))
    values = (x, y, z, x*x, x*y, x*z, y*y, y*z, z*z, c*four, j, k, (b*m)**2*valid)
    for field, value in zip(dest, values, strict=True):
        np.add.at(field, (index, np.abs(code)-1), value.sum(axis=0))


def _direction(stats):
    """Cross-fit the log odds of underrepresenting the later nucleotide.

    Use a shared nuisance estimate to reduce sensitivity to error shifts.
    With no fourth moment, orientation and error cannot be separated.
    Standardize the estimating equation at each possible sign probability
    using physical-window variation plus one cell-based degree of freedom.
    """
    def omit(x):
        full = x.sum(axis=0, keepdims=True)
        return np.concatenate((full, full-x), axis=0)

    # Row 0 uses all stretches. Later rows omit exactly one. Never
    # materialize a window-by-window matrix or retain individual cells.
    v = np.moveaxis(stats[:3], 0, -1)
    w = stats[-1]
    total = omit(v)
    weight = omit(w)
    scale = np.where(weight > 0, weight, 1.)
    center = total/scale[..., None]
    weighted = omit(w[..., None]*v)
    cells = np.moveaxis(omit(np.moveaxis(stats[3:9], 0, 1)), 1, -1)
    cross = cells[..., [[0,1,2],[1,3,4],[2,4,5]]]

    def outer(a, b):
        return a[..., :, None]*b[..., None, :]

    cov = omit(outer(v, v)) - outer(center, weighted) - outer(weighted, center)
    cov += (omit(w*w)/scale**2)[..., None, None]*(outer(total, total)+cross)
    c, j, k = (omit(term) for term in stats[9:12])
    x, y, z = np.moveaxis(total, -1, 0)
    x, y = c*x-j*z, c*y-k*z
    # Jeffreys sign prior. Equal-weight quadrature in cos(angle).
    t = np.cos((np.arange(256)+.5)*(np.pi/256))
    odds = np.zeros_like(y)
    for i, h in zip(*np.nonzero((weight > 0) & (c > 0) & (y > 0)), strict=True):
        # A(t) = (c, -t*c, t*k-j). Project the covariance as well as
        # the means so a noisy pair correction cannot act as known truth.
        a = np.stack((np.full_like(t,c[i,h]), -t*c[i,h], t*k[i,h]-j[i,h]))
        var = (a * (cov[i,h] @ a)).sum(axis=0)
        loss = np.divide((x[i,h]-t*y[i,h])**2, var, out=np.zeros_like(t), where=var>0)
        density = np.exp(-.5*(loss-loss.min()))
        odds[i,h] = np.log(density @ (1+t)) - np.log(density @ (1-t))
    return odds.ravel()


def _combine(models, scores, diagnostics):
    """Choose magnitude on unordered count pairs and orient within each law."""
    from scipy.special import softmax

    unordered, matrix = scores[:, 0], scores[:, 1:]
    # Only the unordered likelihood is available for every downstream
    # product. A good prediction given other samples must never select
    # an imbalance that requires those same samples to be used again.
    weights = softmax(unordered.sum(axis=-1))
    signs = softmax(matrix.sum(axis=-1), axis=1)
    gaps = matrix - matrix[weights.argmax(), 0]
    # Independent held stretches would give these paired standard errors.
    # The conditional scores for a common sign form a composite likelihood.
    # This is a predictive blend, not a calibrated model posterior.
    n = matrix.shape[-1]
    se = (np.sqrt(n) * gaps.std(axis=-1, ddof=1)).tolist() if n > 1 else None
    pair = weights[:, None]*signs
    diagnostics.update(status="fitted", models=[m.name for m in models],
                       unordered=unordered.tolist(), scores=matrix.tolist(),
                       gains=gaps.sum(axis=-1).tolist(), gain_se=se, sign_weights=pair.tolist())
    return ReadFit(tuple(models), weights, signs[:, 1], diagnostics)


def _blocks(batches, origin, width):
    """Assign occupied windows once in physical order before scattering AD."""
    previous = last_window = group = -1
    cursor = 0
    for raw, positions in batches():
        if not len(positions):
            yield raw, positions, None, None, cursor
            continue
        bp = marker_positions(positions)
        if bp[0] <= previous or bp[0] < origin:
            raise ValueError("read tiles must increase in genomic order within span")
        windows = (bp-origin)//width
        changes = np.r_[windows[0]!=last_window, windows[1:]!=windows[:-1]]
        groups = group + np.cumsum(changes)
        previous, last_window, group = bp[-1], windows[-1], groups[-1]
        yield raw, bp, groups, changes, cursor
        cursor += len(bp)


def _span(batches):
    first = last = None
    for _,pos in batches():
        if len(pos):
            if first is None:
                first = int(pos[0])
            last = int(pos[-1])
    return (first,last) if first is not None else (1,1)


def _parts(active, cells):
    # About 65k distinct count pairs per job amortized dispatch on the
    # deep-read fits. Quarter-sized jobs were slower on both node types.
    return min(active, max(1, cells // 65536))


def _fit_candidates(hist, active, n, max_depth, report, map_fits):
    """Fit each supported model once, from the closest fitted simpler law."""
    initial = ReadLaw("initial", np.full(active,.02), np.full(active,.45), 0., np.full(active,.5))
    first = None
    starts = {}

    def solve(spec, evaluate=None):
        # A large common dispersion can also explain genuine library
        # imbalance. Initialize both effects from the fit that already
        # allows the same sample variation and balance at zero dispersion.
        individual, _, fair = spec
        start = starts.get((individual, fair), first or initial)
        try:
            return _candidate(hist, start, *spec, evaluate=evaluate)
        except (RuntimeError, FloatingPointError) as exc:
            return None, str(exc)

    def solve_all(specs):
        if map_fits is None:
            return list(map(solve, specs))
        # Histogram and starting values are shared. Each extra fit
        # needs prefix tables, terms, parameters and optimizer storage.
        cells = len(hist[0])
        scratch = (2 << 20) + 96*cells + 4096*n
        return map_fits(solve, specs, scratch, _parts(active, cells))

    names, results = {}, {}
    for spread in (False, True):
        pending = []
        for fair in (True, False):
            for individual in (False, True):
                if individual and active == 1:
                    continue
                spec = individual, spread, fair
                names[spec] = _model_name(*spec)
                if max_depth < 4 + 2*(spread + (not fair)):
                    results[spec] = None, "insufficient folded moments"
                elif first is None:
                    results[spec], = solve_all([spec])
                    first = results[spec][0]
                else:
                    pending.append(spec)
        if pending:
            results.update(zip(pending, solve_all(pending), strict=True))
        if not spread:
            starts = {(i, f): model for (i, _, f), (model, _) in results.items() if model is not None}

    models = []
    for spec, name in names.items():
        model, steps = results[spec]
        if model is None:
            report["failures"][name] = steps
        else:
            models.append(model)
            report["iterations"][name] = steps
    return models


def fit_read_tiles(batches, samples, *, read_calibration=True, fold_bp=1_000_000, span=None, map_fits=None,
                   alleles=None, map_tiles=map):
    """Fit one contig from a callable yielding (AD, positions_bp) in order.

    Each tile must contain all samples in the same order. samples is their
    number. Supply span=(first_bp,last_bp) on the retained axis to avoid
    a preliminary scan. Labelled sites need a direction pass between
    magnitude fitting and predictive scoring. Never store validation cells.
    Keep sufficient statistics for distinct training count pairs and scores
    by physical stretch. Return a ReadFit. No sample names or priors enter
    the input. Report the fixed law if the fit cannot be identified.
    The optional map_fits(fn, specifications, additional_bytes, parts)
    returns fn(spec, evaluate) in specification order. Its evaluator
    runs each person slice under the same caller-managed grant.
    map_tiles applies each scan in order. A reader can substitute site
    selectors for AD in batches if its mapper decodes them under a lease.
    Direct calls use the same fits sequentially.
    """
    if not isinstance(fold_bp,(int,np.integer)) or fold_bp <= 0:
        raise ValueError("fold_bp must be a positive physical length")
    if not isinstance(samples,(int,np.integer)) or samples < 0:
        raise ValueError("samples must be a nonnegative count")
    n = int(samples)
    if span is None:
        span = _span(batches) if read_calibration else (1,1)
    first,last = map(int,span)
    width = min(int(fold_bp),max(1,(last-first+4)//4))
    report = dict(missing=0,partial=0,observed=0,zero=0,failures={},iterations={})
    train = _Training(n) if read_calibration else None
    exposure, starts = [], []
    covered = np.zeros(n, bool)
    sites = 0
    def tiles(operation, *, held_only=False):
        def evaluate(item):
            raw, bp, group, changes, offset = item
            ad = _counts(raw)
            if len(ad) != n or np.shape(bp) != (ad.shape[1],):
                raise ValueError("read tile must match sample and site axes")
            if len(bp):
                return operation(ad, bp, group, changes, offset)
        items = _blocks(batches, first, width)
        if held_only:
            # Select before the mapper reads AD. The grouping and offsets
            # still count every marker, including complete training tiles.
            items = (item for item in items if item[2] is not None and np.any(item[2] % 2))
        return filter(lambda x: x is not None, map_tiles(evaluate, items))

    def collect(ad, bp, group, changes, offset):
        if read_calibration and ((offset == 0 and bp[0] != first) or bp[-1] > last):
            raise ValueError("span must match first and last retained positions")
        valid = _observed(ad)
        both = np.count_nonzero((ad[...,0]<0)&(ad[...,1]<0))
        partial = np.count_nonzero(ad<0)-2*both
        occupied = int(valid.sum())
        stats = both, partial, occupied, valid.size-both-partial-occupied
        counts = added = part = None
        if read_calibration:
            held = group%2 == 1
            counts = _Training.fold(ad[:, ~held])
            added = bp[held & changes].tolist()
            if held.any():
                idx = group[held]//2
                part = int(idx[0]), np.bincount(idx-idx[0], weights=valid[:,held].sum(axis=0))
        return bp, valid.any(axis=1), stats, counts, added, part

    for bp, seen, stats, counts, added, part in tiles(collect):
        sites += len(bp)
        covered |= seen
        for key, value in zip(("missing", "partial", "observed", "zero"), stats, strict=True):
            report[key] += value
        if read_calibration:
            end = bp[-1]
            train.add(*counts)
            starts.extend(added)
            exposure.extend([0]*len(added))
            if part is not None:
                begin, values = part
                for k, x in enumerate(values, begin):
                    exposure[k] += int(x)
        del counts

    # Tile-level evidence needs the total exposure across the retained
    # chromosome. Reuse the count scan even when calibration is disabled.
    report["covered_samples"] = covered.tolist()

    def fixed(reason):
        report.update(status="fixed", reason=reason)
        return ReadFit((_fixed(n),), np.ones(1), np.zeros(1), report)

    if not read_calibration:
        return fixed("calibration disabled")
    if not sites or not n:
        return fixed("no held-out physical stretch")
    if end != last:
        raise ValueError("span must match first and last retained positions")
    report.update(origin_bp=first,fold_bp=width,train=report["observed"]-sum(exposure),held=sum(exposure),
                  exposure=exposure,held_starts=starts)
    if not report["train"] or not report["held"]:
        return fixed("no complete positive cells in one fold")
    order,active,hist = train.histogram()
    del train
    restore = np.empty_like(order)
    restore[order] = np.arange(n)
    report["untrained"] = order[active:].tolist()
    # Both folds have positive support. A one-read pair was omitted from
    # the objective, but contributes to the observed training maximum.
    max_depth = int((hist[1]+hist[2]).max(initial=1))
    report["max_training_depth"] = max_depth
    # Folded binomial counts through d identify at most floor(d/2)
    # moments. Estimating error and h needs two. Freeing balance and
    # dispersion each require another. This is necessary, not sufficient.
    if max_depth < 4:
        return fixed("insufficient folded moments")
    models = _fit_candidates(hist, active, n, max_depth, report, map_fits)
    if not models:
        return fixed("no converged finite candidates")
    if active < n:
        # Rows without informative training pairs cannot set a sample
        # effect or contribute a pseudo-observation. For their predictions
        # use the mean of the fitted population, retaining all raw AD.
        def pooled(x):
            return np.r_[x, np.full(n-active, x.mean())]

        models = [replace(m, error=pooled(m.error), balance=pooled(m.balance),
                          heterozygosity=pooled(m.heterozygosity)) for m in models]

    codes = _base_pairs(alleles) if alleles is not None else None

    def validation(contrast):
        def held_out(ad, bp, group, changes, offset):
            held = group%2 == 1
            idx = group[held]//2
            code = None if codes is None else codes[offset:offset+len(bp)][held]
            counts = np.ascontiguousarray(ad[np.ix_(order,held)], dtype=np.int32)
            window = slice(idx[0], idx[-1]+1)
            return window, contrast(counts, idx, code)
        return tiles(held_out, held_only=True)

    if codes is not None:
        def directions(counts, idx, code):
            # At most half as many occupied test windows as tile markers,
            # rounded up. Never allocate a chromosome-sized table per job.
            out = np.zeros((len(models), 13, idx[-1]-idx[0]+1, 6))
            for model, stats in zip(models, out, strict=True):
                if np.any(model.balance != .5):
                    _moments(counts, model, code, idx-idx[0], stats)
            return out

        moments = np.zeros((len(models), 13, len(starts), 6))
        for window, values in validation(directions):
            moments[:, :, window] += values
            del values
        models = [replace(m, direction=_direction(s)) for m, s in zip(models, moments, strict=True)]
        del moments

    # Cross-fit the orientation before scoring shared versus independent
    # signs. Keep the absolute window index for exclusion, even within a tile.
    def predict(counts, idx, code):
        pairs = _indexer()(counts)
        coding = None if code is None else _exclude(code, idx+1)
        return np.stack([_held_scores(pairs, model, coding) for model in models]), idx-idx[0]

    scores = np.zeros((len(models), 3, len(starts)))
    for window, (values, index) in validation(predict):
        for tally, terms in zip(scores[:, :, window], values, strict=True):
            for row, site_scores in zip(tally, terms, strict=True):
                np.add.at(row, index, site_scores)
        del values
    finite = np.isfinite(scores).all(axis=(1,2))
    restored = []
    for model,ok in zip(models,finite,strict=True):
        if not ok:
            report["failures"][model.name] = "nonfinite held-out density"
        else:
            restored.append(replace(model,error=model.error[restore],balance=model.balance[restore],
                                    heterozygosity=model.heterozygosity[restore]))
    if not restored:
        return fixed("no finite predictive scores")
    return _combine(restored,scores[finite][:,:,np.asarray(exposure)>0],report)


def fit_reads(ad, positions_bp, *, read_calibration=True, fold_bp=1_000_000, alleles=None):
    """Calibrate one contig of kept AD. Positions are increasing one-based int64 bp.

    Alternate occupied physical stretches for training and prediction, using
    quarters on short contigs. A caller may increase the nominal Mb width
    for long supported sharing ranges. No depth ceiling applies to fitting.
    """
    ad = _counts(ad)
    n,length = ad.shape[:2]
    if np.shape(positions_bp) != (length,):
        raise ValueError("positions_bp must match AD sites")
    bp = marker_positions(positions_bp) if length else np.empty(0,np.int64)
    span = (bp[0],bp[-1]) if length else (1,1)

    def batches():
        # Aim for ~2 MiB of input and bounded temporary validation scores.
        step = max(1,(1<<18)//max(1,n))
        for start in range(0,length,step):
            yield ad[:,start:start+step],bp[start:start+step]

    return fit_read_tiles(batches,n,read_calibration=read_calibration,fold_bp=fold_bp,span=span,alleles=alleles)
