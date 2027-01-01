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
from .local_sweep import CHANNELS, LOG, _LANES, _copy_batch
from .observation_law import _copy_background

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
    library_loss [N,L] contrasts one surviving homologue with both.
    These per-marker log ratios describe separate possible events.
    retained_depth [K,N,L] is the fraction of copy exposure left
    after suppressing a row, from the same intact posterior at positive
    and zero depth. A missing measurement has zero yield weight.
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
    Release summaries keep just the absent column of copies.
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
    library_loss: np.ndarray | None = None
    row_loss: np.ndarray | None = None  # [K,L] weighted erasure evidence
    bit_odds: np.ndarray | None = None  # [K,L] ALT log ratios summed across samples
    retained_depth: np.ndarray | None = None
    weighted_loss: np.ndarray | None = None  # [K,N,L] for projecting correlated measurements
    voters: np.ndarray | None = None  # [K,L] release totals instead of a per-sample carrier cube
    carrier_mass: np.ndarray | None = None
    peak_response: np.ndarray | None = None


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
def _emissions(gl, seen, bg, skew, table, active):
    """Share one absent-partner marginal between nominations and either read order."""
    n, length = seen.shape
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
    if (gl.ndim != 3 or gl.shape[-1] != 3 or not gl.size
            or seen.shape != gl.shape[:2] or seen.dtype.kind != "b"):
        raise ValueError("expected supported log GLs [N,L,3] and boolean mask [N,L]")
    n, length = seen.shape
    if gaps.shape != (length-1,) or np.any(gaps < 0) or not np.all(np.isfinite(gaps)):
        raise ValueError("expected L−1 finite nonnegative Morgan gaps")
    q = np.broadcast_to(block.background, gl.shape)
    skew, rho = block.heterozygote_skew, block.persistence
    if skew is not None and skew.shape != seen.shape:
        raise ValueError("expected one signed heterozygote contrast per cell")
    if rho is not None and rho.shape != seen.shape:
        raise ValueError("expected one incoming persistence probability per cell")

    bounds, transitions = _edges(gaps, REDRAWS_PER_MORGAN)
    edges = np.zeros((length-1, 4))
    edges[:, 0], edges[:, 3] = 1., -np.inf
    edges[bounds[1:-1]-1, 2:] = transitions
    edges[bounds[1:-1]-1, :2] = np.exp(transitions)
    charge = np.min(transitions[:, 1], initial=0.)

    # The same vector owns its preparation and all later path passes.
    # Fill disjoint views directly, including the partial last vector.
    groups = (n+_LANES-1)//_LANES
    bg = np.empty((n, length, 4))
    table = np.zeros((n, length, 23))
    packed = np.zeros((groups, length, 11, _LANES))
    ordered = np.zeros(groups, bool)
    active = np.zeros(n, bool)
    base = np.empty(n)
    room = np.empty(groups)

    def prepare(g):
        section = slice(g*_LANES, (g+1)*_LANES)
        count = len(gl[section])
        values = np.require(gl[section], requirements=("C", "W"))
        observed = np.require(seen[section], requirements=("C", "W"))
        if not np.all(values < math.inf) or not np.isfinite(values.max(axis=2)).all():
            raise ValueError("expected supported log GLs [N,L,3] and boolean mask [N,L]")
        law = table[section]
        bg[section, :, :3], bg[section, :, 3] = _copy_background(q[section])
        sign = np.zeros(observed.shape)
        if rho is not None:
            incoming = rho[section]
            if not np.all((incoming >= 0.) & (incoming <= 1.)):
                raise ValueError("expected one incoming persistence probability per cell")
            law[:, :, 21] = incoming
        if skew is not None:
            offset = skew[section]
            if not np.all(np.abs(offset) <= 1.):
                raise ValueError("expected one signed heterozygote contrast per cell")
            # An isolated signed emission cancels between read orders.
            marked = observed & (np.abs(offset) > 0.)
            active[section] = marked.any(axis=1)
            if rho is not None:
                live = _linked_marks(marked, incoming)
                np.copyto(sign, offset, where=live)
                ordered[g] = live.any()
        _emissions(values, observed, bg[section], sign, law, active[section])
        base[section] = law[..., 7].sum(axis=1)
        # Both labels may redraw to the absent pair only at distinct map
        # coordinates. Bound its support over every entire plateau. Allow
        # for the two sweeps, their product and a deletion contrast.
        log = law[..., 12:]
        peak = np.maximum(0., np.maximum(log[..., 1], log[..., 3]))
        limits = np.add.reduceat(log[..., 8] - peak, bounds[:-1], axis=1)
        room[g] = -math.log(np.finfo(float).tiny) + 6*charge + 2*limits.min(initial=0.)
        cells = packed[g]
        cells[:, :, :count] = log.transpose(1, 2, 0)
        with np.errstate(under="ignore"):
            np.exp(cells[:, :9], out=cells[:, :9])
            np.exp(cells[:, 10], out=cells[:, 10])

    # The output arrays belong to the block. Helpers only build the
    # current vector's probabilities, mark positions and range bounds.
    prepare.scratch = 192*_LANES*length + (64 << 10)
    for _ in block.map_work(prepare, range(groups)):
        pass
    precision = np.require(block.weights, dtype=float, requirements=("C", "W"))
    return table, bg, edges, packed, (base, precision), ordered, active, room


def copy_workspace(length, founders):
    """Numeric workspace per worker for a full sweep and grouped contrasts."""
    s = founders+1
    # Pair history, two reset margins, one inverse and log emissions.
    # Allow both transition buffers, the current cavity and phase weights.
    lanes = length*(s*s + 2*s + 12) + 4*s*s + 19*s + 20
    return 8*(_LANES*lanes + 3*s*s + 32*s + 64)


def _stripes(map_work, samples, size, work):
    """Split independent output columns across the current sample lanes."""
    lanes = max(1, (samples + _BATCH-1)//_BATCH)
    width = max(1, (size + lanes-1)//lanes)

    def run(start):
        work(start, min(size, start+width))

    for _ in map_work(run, range(0, size, width)):
        pass


def _run_slice(rows, prepared, prior, scores, draws, output, probability, groups, endpoint, memo, aliases, start):
    _copy_batch(rows, prepared, prior, start, min(len(scores), start+_BATCH),
                scores, draws, output, probability, groups, endpoint, memo, aliases)


def bit_logs(bit, sign):
    """Log masses of ALT, original polarity, reversed polarity and REF."""
    return (-np.logaddexp(0., -bit), -np.logaddexp(0., -sign),
            -np.logaddexp(0., sign), -np.logaddexp(0., bit))


def bit_weights(bit, sign):
    """One cell law for held-out prediction and the assembly transfer.

    The six channels are ALT, keep, marginal REF, marginal ALT, flip
    and REF. Keep both tails in both numerical coordinates. Work is
    independent of sample count and only paid on uncertain input.
    """
    weights = np.empty((*bit.T.shape, CHANNELS))
    log = weights[:, :, LOG:]
    alt, keep, flip, ref = bit_logs(bit.T, sign.T)
    log[:, :, 0], log[:, :, 1] = alt, keep
    log[:, :, 2] = np.logaddexp(keep+ref, flip+alt)
    log[:, :, 3] = np.logaddexp(keep+alt, flip+ref)
    log[:, :, 4], log[:, :, 5] = flip, ref
    np.exp(log, out=weights[:, :, :LOG])
    return weights


def _evaluate(block, panel, mass, frequency, details, fit, bit_log_odds=None, orientation_log_odds=None,
              groups=None, calibration=False, tree=None, diagnostic=True, separation=False, aliases=(),
              ceiling=False):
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
        if not details or bit_log_odds is not None or np.shape(tree) != (length, k-1, 2):
            raise ValueError("a phase tree needs K−1 ordered merges per marker and a detail pass")
        labels = np.ascontiguousarray(tree, np.int64).reshape(length, 2*(k-1))
    elif bit_log_odds is not None:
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
    if groups is not None and bit_log_odds is None:
        raise ValueError("prediction groups require allele evidence")
    p = np.empty((0, 0))
    if orientation_log_odds is not None and (bit_log_odds is None or groups is None):
        raise ValueError("supply sign evidence together with groups and bit evidence")
    if bit_log_odds is not None:
        bit = np.asarray(bit_log_odds, float)
        sign = (np.full_like(bit, np.inf) if orientation_log_odds is None
                else np.asarray(orientation_log_odds, float))
        if bit.shape != panel.shape or sign.shape != panel.shape or np.isnan(bit).any() or np.isnan(sign).any():
            raise ValueError("expected bit and sign log odds on founder axes [K,L]")
        if groups is not None:
            # Compare copies by construction. One orientation per group.
            key = np.arange(length)[:, None], labels[:, :k]
            by_group = np.empty_like(sign.T)
            by_group[key] = sign.T
            if not np.array_equal(by_group[key], sign.T):
                raise ValueError("members of the same group need the same orientation probability")
        p = bit_weights(bit, sign).reshape(length, -1)
    if calibration and not p.size:
        raise ValueError("row calibration requires training probabilities")
    endpoint = not diagnostic and not details
    scores, draws = np.empty(n), np.empty((n if diagnostic or endpoint else 0, k))
    none = (np.empty((0, 0, 0)),) * 14
    prepared = block.copying
    # A library's hypothesis spans the whole block. Weight its marginal
    # likelihood and its posterior draws, never individual emissions.
    precision = prepared[4][1]
    # With no redraw opportunity, the two terminal labels count every
    # initial draw exactly, even when the read order changes en route.
    # Only detailed requests need the backward sweep in that case.
    edges = prepared[2]
    terminal_counts = endpoint or not np.any(np.isfinite(edges[:, 3]))
    # Between two redraws the ordered observation product is independent
    # of the frequencies. When the entire interval is such a stretch,
    # keep its prefix for this fit only. Each sample batch owns one slab.
    slots = (n+_BATCH-1)//_BATCH if fit and terminal_counts and k > 1 and length > 1 else 0
    memo = np.empty((slots, k+1, k+1, _LANES)), np.zeros(slots, np.int8)

    layout = np.empty((k+1, 2), np.int64)
    layout[:, 0] = np.arange(k+1)
    layout[:, 1] = layout[:, 0]
    if len(aliases):
        layout[k-len(aliases):k, 1] = aliases
        layout = layout[layout[:, 1].argsort(kind="stable")]

    def evaluate(outputs, f_cur, count=draws):
        if outputs is not none:
            # Each library fills its own cells. Only the two pooled
            # summaries accumulate into buffers from an earlier pass.
            outputs[10].fill(0.)
            outputs[12].fill(0.)
        prior = np.r_[(1. - mass)*f_cur, mass]
        worker = partial(_run_slice, rows, prepared, prior, scores, count, outputs, p, labels,
                         terminal_counts and outputs is none, memo, layout)
        worker.scratch = copy_workspace(length, k)
        # Disjoint writes. Reduce in the same order for every grant.
        for _ in block.map_work(worker, range(0, n, _BATCH)):
            pass
        return count.sum(axis=0) if count.size else None

    if endpoint:
        # A removal bound replaces every named frequency by its
        # maximum in the same nonnegative forward recurrence. Only
        # this private calculation uses an unnormalized measure.
        counts = evaluate(none, np.ones(k) if ceiling else f)
        return scores, counts

    def update(counts):
        weights = counts + PSEUDOCOUNT
        return weights / weights.sum()

    def objective(point):
        return math.fsum(precision*scores) + PSEUDOCOUNT * float(np.log(point).sum())

    size = 3 if p.size else 0
    component = k-1 if tree is not None else 0
    # Pre-fit inspection has no use for dosage or deletion diagnostics.
    dose = 3 if diagnostic else 0
    widths = (k+1, k, dose, k, dose, dose, k+1 if diagnostic else 0, size, size, component)
    release = details and separation and not diagnostic
    if release:
        # The final copy column and the three unknown-count masses
        # suffice. Only the phase tree still needs individual bit odds.
        widths = (1, 0, 3, k, 0, 0, 0, 0, 0, 0)
    if not diagnostic and p.size:
        # The pilot requests predicted dosages. Calibration needs just
        # the score sums in slot 10. Neither consumes concrete calls.
        widths = (0,)*7 + ((0, 0) if calibration else (3, 3)) + (0,)
    # A second pass for nested phase reversals consumes only their gains.
    if tree is not None and not diagnostic:
        widths = (0,)*9 + (component,)
    outputs = none
    if details:
        batches = (n+_BATCH-1)//_BATCH if calibration else 0
        totals = np.empty((batches, length, 4*k))
        outputs = tuple(np.empty((n, length, m)) for m in widths) + (totals, *none[11:])
    if separation:
        batches = (n+_BATCH-1)//_BATCH
        planes = 5 if release else 1 if details else 2
        sums = np.empty((batches, length, planes*k))
        keep = exposure = none[11]
        if block.depth is not None:
            # Store adjacent slabs for the retained depth and, on
            # correlated observations, the library's weighted contrast.
            weight = block.loss_geometry[-1]
            planes = 2 if weight.size else 1
            keep = np.empty((planes*k, n, length))
            if weight.size:
                exposure = weight[:, :, None]
        outputs = (*outputs[:11], keep, sums, exposure)

    def iterate(point, residual):
        # A final posterior uses exactly the same two sweeps as EM.
        # Schedule it with the draw counts once a further fourfold
        # contraction could finish the fit. This is a cost choice,
        # never a stopping rule. A missed prediction discards only
        # the summaries. Flat maps already reuse their prefix.
        gather = outputs is not none and not terminal_counts and residual <= 4*_TOL
        counts = evaluate(outputs if gather else none, point)
        updated = update(counts)
        return counts, updated, np.max(np.abs(updated-point)), gather

    iterations = 0
    expected = None
    residual = 0. if k == 1 else math.inf
    if fit:
        while iterations < _STEPS:
            d0, f1, residual, gathered = iterate(f, residual)
            iterations += 1
            if residual <= _TOL:
                expected = d0
                break
            if iterations >= _STEPS:
                f = f1
                break
            d1, f2, residual, gathered = iterate(f1, residual)
            iterations += 1
            if residual <= _TOL:
                f, expected = f1, d1
                break
            # SQUAREM S3. At unit step the quadratic returns the
            # strictly positive second EM iterate. Move toward it
            # until the trial lies in the open probability simplex.
            r = f1 - f
            v = (f2-f1) - r
            rr, vv = r @ r, v @ v
            if iterations < _STEPS and rr > vv > np.finfo(float).eps**2:
                step = math.sqrt(rr/vv)
                trial = f + step*(2*r + step*v)
                while np.any(trial <= 0.) and step > 1.:
                    step = .5*(step+1.)
                    trial = f + step*(2*r + step*v)
                if step > 1.:
                    trial /= trial.sum()
                    q1 = objective(f1)
                    d3, f3, change, gathered = iterate(trial, residual)
                    iterations += 1
                    if objective(trial) >= q1 - 1.e-12:
                        f, residual = f3, change
                        if residual <= _TOL:
                            f, expected = trial, d3
                            break
                        continue
            f = f2
    if expected is None:
        expected = evaluate(outputs, f)
    elif outputs is not none and not gathered:
        # The last EM evaluation already counted the draws at this f.
        # The final pass needs the same cavities, without the tally arrays.
        evaluate(outputs, f, draws[:0])
    # At the iteration limit the last update can still have reached
    # its fixed point. Report the residual at the returned frequencies.
    converged = not fit or np.max(np.abs(update(expected)-f)) <= _TOL
    arrays = [a if a.size else None for a in outputs[:10]]
    rows_log = outputs[10].sum(0).reshape(length, k, 2, 2) if calibration else None
    loss = arrays[6]
    library = pooled = odds = voters = support = peak = None
    if loss is not None:
        arrays[6], library = loss[:, :, :k], loss[:, :, k]
    if separation:
        width = 4*k if release else outputs[12].shape[-1]
        sums = np.ascontiguousarray(outputs[12][:, :, :width].sum(0).T)
        pooled = sums[:k]
        if release or not details:
            odds = sums[k:2*k]
        if release:
            voters = sums[2*k:3*k]
            support = sums[3*k:]
            peak = outputs[12][:, :, 4*k:].max(0).T
    keep = outputs[11]
    return Copying(f, math.fsum(precision*scores), scores, expected, iterations, bool(converged),
                   *arrays, rows_log, library, pooled, odds, keep[:k] if keep.size else None,
                   keep[k:] if len(keep) > k else None, voters, support, peak)


def _endpoint(block, panel, mass, frequency=None, *, ceiling=False):
    """Per-sample path evidence and pooled occupancy at the last canonical marker."""
    if frequency is None:
        frequency = np.full(len(panel), 1./len(panel))
    return _evaluate(block, panel, float(mass), frequency, False, False, diagnostic=False, ceiling=ceiling)


def _inspect(block, panel, frequency, mass):
    """Fixed-frequency edits need copies, carrier probabilities and allele odds only."""
    return _evaluate(block, panel, float(mass), frequency, True, False, diagnostic=False)


def _component_gains(block, panel, frequency, mass, tree, aliases=()):
    """Rescore joint reversals after the individual bit evidence is known."""
    return _evaluate(block, panel, float(mass), frequency, True, False, tree=tree,
                     diagnostic=False, aliases=aliases).component_gain


def copying(block, panel, frequency, mass, *, details=False, bit_log_odds=None, orientation_log_odds=None,
            groups=None, calibration=False, tree=None, separation=False, summaries=False, aliases=()):
    """Integrate the paths on one concrete K × L panel, keeping frequencies fixed.

    With details and held-out ALT log odds [K,L], soft_known and
    soft_unexplained integrate those probabilities at the focal marker.
    The concrete panel conditions the remaining sites in both directions.
    With a binary phase tree [L,K−1,2], return contrasts in merge
    order. Each merge r joins two rows or earlier merges, numbered
    0 to K−1 for leaves and K+r for merges. With probabilities,
    integer group labels [K,L] in [0,K) are local to a site. The optional
    orientation_log_odds [K,L] give each group’s evidence for keeping its sign.
    Different groups have independent signs. The default is certainty
    in the supplied sign. This affects only the training predictions.
    calibration=True also conditions each held likelihood on one focal
    named row and its orientation group for joint scoring across carriers.
    Summaries retain only the requested release or prediction evidence.
    For a profiled observation dictionary the last len(aliases) modes
    contribute to the named rows given by aliases at agreeing sites.
    """
    return _evaluate(block, panel, float(mass), frequency, details, False,
                     bit_log_odds, orientation_log_odds, groups, calibration, tree,
                     diagnostic=not summaries, separation=separation, aliases=aliases)


def fit_frequency(block, panel, mass, *, frequency=None, details=False, separation=False):
    """Fit conditional row frequencies at a fixed absent mass.

    Each EM iteration maximizes expected complete log likelihood plus
    half a count per named row. A safeguarded SQUAREM proposal can
    reach a different stationary point from plain EM on ambiguous
    diplotypes. No optimum is guaranteed. Flat samples supply no draws.
    For separation alone, pool conditional bit odds and erasure
    contrasts within each sample batch. A single named row can have
    unobserved alleles even though it has no competing row.
    """
    if frequency is None:
        frequency = np.full(len(panel), 1. / len(panel))
    return _evaluate(block, panel, float(mass), frequency, details, True, separation=separation)
