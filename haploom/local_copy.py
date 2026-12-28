"""Stationary local copying on a shared, concrete founder dictionary.

The two homologues redraw independently. Their order tracks the origin
of a representative read. Their states include one absent label. Its
allele is drawn afresh at a site, with the joint cohort dosage law when
both are absent. An unresolved founder bit instead belongs to a *shared*
row and must be scored as two whole-panel alternatives across samples.
A withheld call is never a third founder allele in this likelihood.
"""

import math
from dataclasses import dataclass
from functools import partial

import numpy as np
from numba import njit

from .ancestry import _edges
from .local import _linked_marks
from .local_sweep import _LANES, _pass
from .observation_law import UNEXPLAINED, copy_dosage

# Two generations of meiosis from founder to an F2 homologue provide a
# working scale. Redrawing can retain the row. This is not an estimate
# of the crossover rate, nor an assumption about any sample's parents.
REDRAWS_PER_MORGAN = 2.


@dataclass(frozen=True)
class Copying:
    """Fixed-panel results. The frequency and draw vectors omit absent copies.

    sample_log_likelihood [N] and log_likelihood in nats exclude all
    parameter priors. draws [K] counts initial draws and redraws, even
    when the label stays the same. The optional details are posterior
    copies [N,L,K+1] (absent last), per-row carrier probabilities [N,L,K],
    absent count probabilities [N,L,3] and ALT vs REF log likelihood
    ratios [N,L,K] for replacing one shared bit. Sum the latter over
    samples to compare the two alternative panels at fixed frequencies.
    loss [N,L,K] compares deletion of each named row with keeping it.
    With a phase tree, component_gain [N,L,K−1] compares each joint
    reversal to the current assignment. Background stays fixed.

    known and unexplained are joint dosage masses [N,L,3] conditioned
    on all *other* sites with fixed parameters. For an independent pilot
    the caller also withholds the scored data from parameter estimation.
    They use the concrete panel even when training probabilities are
    supplied. soft_known and soft_unexplained integrate bit probabilities
    and each group's joint orientation at the omitted cell. For calibration,
    row_log_likelihood [L,K,2,2] sums the relative log likelihood across
    all validation samples for a shared focal row, sign (keep, flip) and
    final allele (REF, ALT). Other bits use their within-cell joint law.
    """

    frequency: np.ndarray
    log_likelihood: float
    sample_log_likelihood: np.ndarray
    draws: np.ndarray | None  # Edit inspections do not estimate frequencies.
    iterations: int
    converged: bool
    copies: np.ndarray | None = None
    carrier: np.ndarray | None = None
    unknown_probability: np.ndarray | None = None
    log_odds: np.ndarray | None = None
    known: np.ndarray | None = None
    unexplained: np.ndarray | None = None
    loss: np.ndarray | None = None
    soft_known: np.ndarray | None = None
    soft_unexplained: np.ndarray | None = None
    component_gain: np.ndarray | None = None
    row_log_likelihood: np.ndarray | None = None


# Dispatch whole sample vectors, including within the last active block.
_BATCH = _LANES
# Dirichlet(1.5) MAP, matching the Jeffreys posterior mean for known
# draws. The penalty in nats is relative to equal use at fixed K.
PSEUDOCOUNT = .5
# Check the absolute change in each named probability. Keep a visible
# termination flag on weakly identifiable, slowly converging panels.
_TOL = 1.e-7
_STEPS = 128


@njit(cache=True, nogil=True)
def _emissions(gl, seen, bg, skew):
    """Share one absent-partner marginal between nominations and either read order."""
    n, length = seen.shape
    table = np.zeros((n, length, 23))
    active = np.zeros(n, np.bool_)
    for i in range(n):
        for t in range(length):
            cell = table[i, t]
            if not seen[i, t]:
                cell[9:12] = 1.
                continue
            peak = max(gl[i, t, 0], gl[i, t, 1], gl[i, t, 2])
            a, h, b = gl[i, t, 0]-peak, gl[i, t, 1]-peak, gl[i, t, 2]-peak
            cell[0], cell[1], cell[2], cell[7], cell[8] = a, h, b, peak, 1.
            cell[9], cell[10], cell[11] = np.exp(a), np.exp(h), np.exp(b)
            q = bg[i, t]
            r, f = np.log(1.-q[3]), np.log(q[3])
            ref, alt = np.logaddexp(a+r, h+f), np.logaddexp(h+r, b+f)
            # Equal GLs have exactly zero centered log projection.
            if min(a, h, b) < 0.:
                active[i] = True
                cell[3], cell[4], cell[5] = ref, alt, np.logaddexp(a+r, b+f)
                cell[6] = np.logaddexp(np.logaddexp(a+np.log(q[0]), b+np.log(q[2])), h+np.log(q[1]))
            # Directed entries use 3*first + second with 2 denoting absent.
            law = cell[12:]
            law[0], law[4], law[8], law[10] = a, b, cell[6], cell[5]
            s = skew[i, t]
            if s:
                plus, minus = h+np.log1p(s), h+np.log1p(-s)
                law[1], law[3] = plus, minus
                law[2], law[5] = np.logaddexp(a+r, plus+f), np.logaddexp(minus+r, b+f)
                law[6], law[7] = np.logaddexp(a+r, minus+f), np.logaddexp(plus+r, b+f)
            else:
                law[1] = law[3] = h
                law[2] = law[6] = ref
                law[5] = law[7] = alt
    return table, active


def prepare_copying(block):
    """Cache marginal tags for nominations and ordered emissions for every fit.

    The first copy carries one uniformly designated read. A REF/ALT pair
    has likelihood H1*(1+s) and ALT/REF has H1*(1-s), so forgetting the
    order recovers H1. The unassigned label (2) draws from the local
    cohort. Two such labels draw one joint dosage with random order.
    """
    gl = np.asarray(block.log_gl, dtype=float)
    seen = np.asarray(block.observed)
    gaps = np.asarray(block.gaps, dtype=float)
    if (gl.ndim != 3 or gl.shape[-1] != 3 or not gl.size or seen.shape != gl.shape[:2]
            or seen.dtype.kind != "b" or not np.all(gl < math.inf)
            or not np.isfinite(gl.max(axis=2)).all()):
        raise ValueError("expected supported log GLs [N,L,3] and boolean mask [N,L]")
    if gaps.shape != (gl.shape[1] - 1,) or np.any(gaps < 0) or not np.all(np.isfinite(gaps)):
        raise ValueError("expected L−1 finite nonnegative Morgan gaps")
    q = np.broadcast_to(block.background, gl.shape)
    single = copy_dosage(0, UNEXPLAINED, q)
    bg = np.ascontiguousarray(np.concatenate([q, single[..., 1:2]], axis=-1))
    skew = block.heterozygote_skew
    rho = block.persistence
    if skew is not None and (skew.shape != seen.shape or not np.all(np.abs(skew) <= 1.)):
        raise ValueError("expected one signed heterozygote contrast per cell")
    if rho is not None and (rho.shape != seen.shape or not np.all((rho >= 0.) & (rho <= 1.))):
        raise ValueError("expected one incoming persistence probability per cell")
    ordered = np.zeros((len(gl) + _LANES - 1) // _LANES, bool)
    s = np.zeros(seen.shape)
    if skew is not None:
        # An isolated signed emission averages over the two read orders.
        marked = seen & (np.abs(skew) > 0.)
        if rho is not None:
            live = _linked_marks(marked, rho)
            np.copyto(s, skew, where=live)
            ordered[np.flatnonzero(live.any(axis=1)) // _LANES] = True
    table, active = _emissions(np.require(gl, requirements=("C", "W")),
                               np.require(seen, requirements=("C", "W")), bg, s)
    if skew is not None:
        active |= marked.any(axis=1)
    # Keep the incoming edge even for a missing cell.
    table[..., 21] = 0. if rho is None else rho
    bounds, transitions = _edges(gaps, REDRAWS_PER_MORGAN)
    return _pack(table, bg, bounds, transitions, active, ordered)


def _pack(table, bg, bounds, transitions, active, ordered):
    """One transition per marker, with positive or log coordinates per batch.

    A map plateau fixes the labels but the emitting copy may still switch.
    At each distinct map position both labels can redraw to the absent
    pair. Bound support across the *entire* plateau by the product of
    that pair's likelihood divided by each site's peak. Reserve two such
    factors for opposing sweeps and the positive transition and prior
    factors for both sweeps, their product and a deletion contrast.
    """
    n, length = table.shape[:2]
    edges = np.zeros((length-1, 4))
    edges[:, 0], edges[:, 3] = 1., -np.inf
    edges[bounds[1:-1]-1, 2:] = transitions
    edges[bounds[1:-1]-1, :2] = np.exp(transitions)
    charge = np.min(transitions[:, 1], initial=0.)
    base = table[..., 7].sum(axis=1)
    groups = len(ordered)
    log = table[..., 12:]
    peak = np.maximum(0., np.maximum(log[..., 1], log[..., 3]))
    limits = np.add.reduceat(log[..., 8] - peak, bounds[:-1], axis=1)
    support = np.zeros(groups * _LANES)
    support[:n] = limits.min(axis=1)
    room = -math.log(np.finfo(float).tiny) + 6*charge + 2*support.reshape(groups, _LANES).min(axis=1)
    packed = np.zeros((groups, length, 11, _LANES))
    full, tail = divmod(n, _LANES)
    end = full * _LANES
    if full:
        packed[:full] = log[:end].reshape(full, _LANES, length, 11).transpose(0, 2, 3, 1)
    if tail:
        packed[full, :, :, :tail] = log[end:].transpose(1, 2, 0)
    with np.errstate(under="ignore"):
        np.exp(packed[:, :, :9], out=packed[:, :, :9])
        np.exp(packed[:, :, 10], out=packed[:, :, 10])
    return table, bg, edges, packed, base, ordered, active, room


@njit(cache=True, nogil=True)
def _copy_batch(rows, prepared, prior, first, stop, scores, draws, output,
                probability, groups, endpoint):
    """One sample vector using one ordered recurrence in either numeric range."""
    table, bg, edges, single, base, ordered, active, room = prepared
    g = first // _LANES
    length, s = rows.shape
    details = output[0].size > 0 or output[9].size > 0
    pairs = s*s if ordered[g] else s*(s+1)//2
    history = np.empty((length if details else 0, pairs, _LANES))
    roles = 1 + int(ordered[g])
    reset = np.empty((length if draws.size and not endpoint else 0, roles, s, _LANES))
    inverse = np.empty((length, _LANES))
    result = np.zeros((s, _LANES))
    log_prior = np.log(prior)
    linear = room[g] + 8.*np.min(log_prior) > 0.
    evidence = np.zeros(_LANES if linear else stop-first)
    pi = prior if linear else log_prior
    if linear:
        gl = single[g]
    else:
        gl = np.empty((length, 11, _LANES))
        for t in range(length):
            for b in range(stop-first):
                for d in range(11):
                    gl[t, d, b] = table[first+b, t, 12+d]
    for b in range(stop-first):
        evidence[b] = base[first+b]
    data = rows, gl, edges, pi, history, result, reset, inverse, evidence, ordered[g]
    if details:
        weights = np.empty((_LANES, s if groups.size else 0, s))
        partners = np.empty((s, 7, _LANES))
        scans = np.empty((3, s, _LANES))
        sums = np.empty((12, _LANES))
        packed = weights, partners, scans[0], scans[1], scans[2], sums
        work = np.empty((2*s-3 if output[9].size else 0, 7))
        width = s if output[10].size else 0
        matrices = np.empty((3, width, width))
        row_work = np.empty((11, width))
        context = (table, bg, output, first, stop-first, packed, probability, groups,
                   work, matrices, row_work)
        if linear:
            _pass(data, True, True, True, None)
            _pass(data, False, True, True, context)
        else:
            _pass(data, True, False, True, None)
            _pass(data, False, False, True, context)
    elif linear:
        _pass(data, True, True, False, None)
        if not endpoint:
            _pass(data, False, True, False, None)
    else:
        _pass(data, True, False, False, None)
        if not endpoint:
            _pass(data, False, False, False, None)
    for b in range(stop-first):
        n = first+b
        scores[n] = evidence[b]
        if draws.size:
            for i in range(s-1):
                draws[n, i] = result[i, b] if active[n] else 0.


def copy_workspace(length, founders):
    """Numeric workspace per worker for a full sweep and grouped contrasts."""
    s = founders+1
    # Pair history, two reset margins, one inverse and log emissions.
    # Allow both transition buffers, the current cavity and phase weights.
    lanes = length*(s*s + 2*s + 12) + 4*s*s + 17*s + 20
    return 8*(_LANES*lanes + 3*s*s + 32*s + 64)


def _run_slice(rows, prepared, prior, scores, draws, output, probability, groups, endpoint, start):
    _copy_batch(rows, prepared, prior, start, min(len(scores), start+_BATCH),
                scores, draws, output, probability, groups, endpoint)


def _evaluate(block, panel, mass, frequency, details, fit, probability=None, orientation=None,
              groups=None, calibration=False, tree=None, diagnostic=True):
    n, length = block.observed.shape
    panel = np.asarray(panel)
    if (panel.ndim != 2 or not len(panel) or panel.shape[1] != length
            or not np.all((panel == 0) | (panel == 1))):
        raise ValueError("expected concrete binary founder rows [K,L]")
    k = len(panel)
    f = np.asarray(frequency, dtype=float)
    if (not 0 <= mass <= 1 or f.shape != (k,) or not np.all(f > 0)
            or not np.isclose(f.sum(), 1., rtol=0., atol=1.e-10)):
        raise ValueError("expected probabilities for named rows and a valid unexplained mass")
    rows = np.empty((length, k + 1), np.int8)
    rows[:, :k] = panel.T
    rows[:, k] = 2
    labels = np.empty((0, 0), np.int64)
    if tree is not None:
        if not details or probability is not None or np.shape(tree) != (length, k-1, 2):
            raise ValueError("a phase tree needs K−1 ordered merges per marker and a detail pass")
        labels = np.ascontiguousarray(tree, np.int64).reshape(length, 2*(k-1))
    elif probability is not None:
        if not details:
            raise ValueError("group contrasts and predictions need details=True")
        labels = np.empty((length, k+1), np.int64)
        labels[:, k] = k  # The absent label never belongs to a named group.
        if groups is None:
            labels[:, :k] = np.arange(k)
        else:
            g = np.asarray(groups)
            if g.shape != panel.shape or g.dtype.kind not in "iu" or not np.all((0 <= g) & (g < k)):
                raise ValueError("supply group indices in [0,K) on founder axes [K,L]")
            labels[:, :k] = g.T
    if groups is not None and probability is None:
        raise ValueError("prediction groups require allele probabilities")
    p = np.empty((0, 0))
    if orientation is not None and (probability is None or groups is None or np.shape(orientation) != panel.shape):
        raise ValueError("supply orientation probabilities [K,L] with group labels and training probabilities")
    if probability is not None:
        if np.shape(probability) != panel.shape:
            raise ValueError("supply named ALT probabilities [K,L]")
        p = np.empty((length, 5*k))
        alt, keep, ref_mass, alt_mass, flip = np.split(p, 5, axis=1)
        alt[:] = np.asarray(probability).T
        keep[:] = 1. if orientation is None else np.asarray(orientation).T
        if not np.all((0 <= p[:, :2*k]) & (p[:, :2*k] <= 1)):
            raise ValueError("expected prediction probabilities in [0,1]")
        if orientation is not None:
            # Compare copied values only. One probability per group.
            key = np.arange(length)[:, None], labels[:, :k]
            ref_mass[key] = keep
            if not np.array_equal(ref_mass[key], keep):
                raise ValueError("members of the same group need the same orientation probability")
        flip[:] = 1. - keep
        ref_mass[:] = keep*(1. - alt) + flip*alt
        alt_mass[:] = keep*alt + flip*(1. - alt)
    if calibration and not p.size:
        raise ValueError("row calibration requires training probabilities")
    endpoint = not diagnostic and not details
    scores, draws = np.empty(n), np.empty((n if diagnostic or endpoint else 0, k))
    none = (np.empty((0, 0, 0)),) * 11
    prepared = block.copying

    def evaluate(outputs, f_cur):
        prior = np.r_[(1. - mass)*f_cur, mass]
        worker = partial(_run_slice, rows, prepared, prior, scores, draws, outputs, p, labels, endpoint)
        # Disjoint writes. Reduce in the same order for every grant.
        for _ in block.map_work(worker, range(0, n, _BATCH)):
            pass
        return draws.sum(axis=0) if draws.size else None

    if endpoint:
        counts = evaluate(none, f)
        return math.fsum(scores), counts

    converged = True
    iterations = 0
    expected = None
    if fit:
        converged = False
        while iterations < _STEPS:
            d0 = evaluate(none, f)
            f1 = d0 + PSEUDOCOUNT
            f1 /= f1.sum()
            iterations += 1
            if float(np.max(np.abs(f1 - f))) <= _TOL:
                converged = True
                expected = d0
                break
            if iterations >= _STEPS:
                f = f1
                break
            d1 = evaluate(none, f1)
            iterations += 1
            q1 = math.fsum(scores) + PSEUDOCOUNT * float(np.log(f1).sum())
            f2 = d1 + PSEUDOCOUNT
            f2 /= f2.sum()
            if float(np.max(np.abs(f2 - f1))) <= _TOL:
                converged = True
                f = f1
                expected = d1
                break
            if iterations >= _STEPS:
                f = f2
                break
            # Safeguarded Varadhan-Roland SQUAREM (S3) on penalized MAP objective.
            r = f1 - f
            v = (f2 - f1) - r
            rr = float(np.dot(r, r))
            vv = float(np.dot(v, v))
            if vv > 1.e-30 and rr > vv:
                alpha = max(-16., -math.sqrt(rr / vv))
                f_ext = f - 2. * alpha * r + (alpha * alpha) * v
                if np.all(np.isfinite(f_ext)):
                    if not np.all(f_ext > 1.e-12):
                        alpha = .5 * (alpha - 1.)
                        f_ext = f - 2. * alpha * r + (alpha * alpha) * v
                    if not np.all(f_ext > 1.e-12):
                        f_ext = np.maximum(f_ext, 1.e-12)
                    f_ext /= f_ext.sum()
                    d3 = evaluate(none, f_ext)
                    iterations += 1
                    q3 = math.fsum(scores) + PSEUDOCOUNT * float(np.log(f_ext).sum())
                    if q3 >= q1 - 1.e-12:
                        f3 = d3 + PSEUDOCOUNT
                        f3 /= f3.sum()
                        if float(np.max(np.abs(f3 - f_ext))) <= _TOL:
                            converged = True
                            f = f_ext
                            expected = d3
                            break
                        f = f3
                        continue
            f = f2
    size = 3 if p.size else 0
    component = k-1 if tree is not None else 0
    # Pre-fit inspection has no use for dosage or deletion diagnostics.
    dose = 3 if diagnostic else 0
    widths = (k+1, k, dose, k, dose, dose, k if diagnostic else 0, size, size, component)
    # A second pass for nested phase reversals consumes only their gains.
    if tree is not None and not diagnostic:
        widths = (0,)*9 + (component,)
    outputs = none
    if details:
        batches = (n+_BATCH-1)//_BATCH if calibration else 0
        totals = np.zeros((batches, length, 4*k))
        outputs = tuple(np.empty((n, length, m)) for m in widths) + (totals,)
    if details or expected is None:
        expected = evaluate(outputs, f)
    arrays = [a if a.size else None for a in outputs[:10]]
    rows_log = outputs[10].sum(0).reshape(length, k, 2, 2) if calibration else None
    return Copying(f, math.fsum(scores), scores, expected, iterations, bool(converged), *arrays, rows_log)


def _endpoint(block, panel, mass):
    """Exact path evidence and occupancy at the last canonical marker."""
    return _evaluate(block, panel, float(mass), np.full(len(panel), 1./len(panel)),
                     False, False, diagnostic=False)


def _inspect(block, panel, frequency, mass):
    """Fixed-frequency edits need copies, carrier probabilities and allele odds only."""
    return _evaluate(block, panel, float(mass), frequency, True, False, diagnostic=False)


def _component_gains(block, panel, frequency, mass, tree):
    """Rescore joint reversals after the individual bit evidence is known."""
    return _evaluate(block, panel, float(mass), frequency, True, False, tree=tree,
                     diagnostic=False).component_gain


def copying(block, panel, frequency, mass, *, details=False, probability=None, orientation=None,
            groups=None, calibration=False, tree=None):
    """Integrate the paths on one concrete K × L panel, keeping frequencies fixed.

    With details and held-out ALT probabilities [K,L], soft_known and
    soft_unexplained integrate those probabilities at the focal marker.
    The concrete panel conditions the remaining sites in both directions.
    With a binary phase tree [L,K−1,2], return contrasts in merge
    order. Each merge r joins two rows or earlier merges, numbered
    0 to K−1 for leaves and K+r for merges. With probabilities,
    integer group labels [K,L] in [0,K) are local to a site. The optional
    orientation [K,L] gives each group's chance of keeping its sign.
    Different groups have independent signs. The default is certainty
    in the supplied sign. This affects only the training predictions.
    calibration=True also conditions each held likelihood on one focal
    named row and its orientation group for joint scoring across carriers.
    """
    return _evaluate(block, panel, float(mass), frequency, details, False,
                     probability, orientation, groups, calibration, tree)


def fit_frequency(block, panel, mass, *, frequency=None, details=False):
    """Fit conditional row frequencies at a fixed absent mass.

    Each EM iteration maximizes expected complete log likelihood plus
    half a count per named row. A safeguarded SQUAREM proposal can
    reach a different stationary point from plain EM on ambiguous
    diplotypes. No optimum is guaranteed. Flat samples supply no draws.
    """
    if frequency is None:
        frequency = np.full(len(panel), 1. / len(panel))
    return _evaluate(block, panel, float(mass), frequency, details, True)
