"""Numerical inputs shared by local founder discovery, pilot fits and selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import blake2b
from operator import call
from typing import TYPE_CHECKING

import numpy as np

from .dosages import cohort
from .observation_law import (
    STRICT_RATE,
    CopySupport,
    estimate_outliers,
    _inputs as _dosage_inputs,
    _mix,
    _probabilities,
    _project,
    pilot_blocks,
    pilot_scores,
    starting_copy_mass,
)

if TYPE_CHECKING:
    from .local_release import Calibration, LocalRelease


# Withholding a local bit costs a tenth of a wrong release. Apply the
# same loss tradeoff when challenging an apparent private allele.
WITHHOLD = .1

# One retained local fit per projected site and squared reservation width.
# The release measures actual use before materializing tied predictions.
ARCHIVE_BYTES = 32


@dataclass(frozen=True)
class LocalBlock:
    """One projected set of discovery sites in the same order on all arrays.

    Cell likelihoods are natural logs in ALT dosage order, with the founder
    weights already applied. Background is a recipient-excluded dosage law
    in the same order. A missing cell contributes no information. Gaps are
    the intervening Morgan distances on the current working map. The
    scheduler may distribute independent sample batches with ordered results.
    The signed heterozygote contrast s multiplies 01 and 10 by 1+s and
    1-s. Persistence on the incoming edge retains the representative
    homologue, otherwise its role is drawn afresh. Column zero has no edge.
    """

    log_gl: np.ndarray       # [sample, site, 3]
    background: np.ndarray   # [sample, site, 3]
    observed: np.ndarray     # [sample, site]
    gaps: np.ndarray         # [site - 1]
    map_work: Callable = map
    row_room: int | None = None  # reserved capacity only, never a search limit
    heterozygote_skew: np.ndarray | None = None  # [sample, site]
    persistence: np.ndarray | None = None       # [sample, site]

    @cached_property
    def copying(self):
        """Common emissions and map terms for every candidate on this block."""
        from .local_copy import prepare_copying

        return prepare_copying(self)


# Reserve a fifth of samples for cross-validation. Use profile groups
# to avoid choosing between otherwise indistinguishable individuals.
_VALIDATION_SHARE = .2


class LargerPanel(MemoryError):
    """Ask the controller for space before fitting a larger local dictionary."""


@dataclass(frozen=True)
class Projected:
    """One retained interval's usable observations in input order."""

    block: LocalBlock
    depth: np.ndarray
    bp: np.ndarray
    swapped: np.ndarray | None
    reach_bp: np.ndarray | None = None
    curve: tuple[np.ndarray, np.ndarray] | None = None  # lag edges (bp), sample × lag weights


@dataclass(frozen=True)
class LocalResult:
    """Both dictionary fits use these retained-column indices."""

    start: int
    stop: int
    indices: np.ndarray
    initial: LocalRelease | None
    selected: LocalRelease | None


@dataclass(frozen=True)
class ContigPanels:
    blocks: tuple[LocalResult, ...]
    unknown: float
    exposure: int
    mass: float
    calibration: Calibration


def kernel_tasks():
    return (
        "local-cuts", "local-emissions", "local-copy",
        "local-birth-cells", "local-birth", "local-flow", "local-swap", "local-phase",
        "dosage-frequencies", "pilot-pairs",
    )


def _holdout(depth, observed):
    """A sample split conditional on coverage, independent of labels and allele counts.

    Randomize the depth profiles. Keep identical and reflected profiles in
    one group. Choose the nearest nonempty split to the validation target.
    One profile alone cannot support this kind of independent check.
    """
    # Missing calls, zero depth and excluded cells all contribute no GL.
    # Use their mask here so every entry point assigns the same folds.
    depth = np.where(observed, np.asarray(depth, dtype="<i8"), -1)
    active = np.flatnonzero(observed.any(axis=1))
    if len(active) < 2:
        return None

    def key(row):
        return blake2b(min(row.tobytes(), row[::-1].tobytes()), digest_size=16).digest()

    ordered = sorted((key(depth[i]), i) for i in active)
    cuts = [i for i in range(1, len(ordered)) if ordered[i-1][0] != ordered[i][0]]
    if not cuts:
        return None
    stop = min(cuts, key=lambda i: abs(i - len(active) * _VALIDATION_SHARE))
    rows = np.array([i for _, i in ordered])
    return rows[stop:], rows[:stop]


def _split(data):
    """Train the panel and nuisance law without the validation rows.

    Refit backgrounds so validation samples cannot enter through other
    samples' leave-one-out laws. Upstream QC axes and read law are fixed.
    """
    raw = data.block
    rows = _holdout(data.depth, raw.observed)
    if rows is None:
        return None
    train, test = rows

    def subset(rows):
        def take(x):
            return None if x is None else x[rows]

        return replace(raw, log_gl=raw.log_gl[rows], observed=raw.observed[rows],
                       heterozygote_skew=take(raw.heterozygote_skew), persistence=take(raw.persistence))

    training = subset(train)
    full, background = cohort(training.log_gl, training.observed, leave_one_out=True)
    return (replace(training, background=background),
            replace(subset(test), background=np.broadcast_to(full, (len(test), *full.shape))), test)


def _redraw(gl, background, rate, skew):
    """One whole-genotype redraw on raw or background-centered logs."""
    rate = np.broadcast_to(_probabilities(rate, "outlier"), gl.shape[:-1])
    mixed = _mix(gl, background, rate[..., None])
    if skew is not None:
        # Only a retained heterozygote has a copy preference. Its
        # posterior weight vanishes for an impossible heterozygote.
        het = mixed[..., 1]
        with np.errstate(divide="ignore", under="ignore"):
            retained = np.log1p(-rate) + gl[..., 1]
            skew = skew * np.exp(retained - np.where(np.isfinite(het), het, 0.))
    return mixed, skew


def _observations(block, rate):
    """The local observation channel has no further loss or allele flips."""
    gl, q = _dosage_inputs(block.log_gl, block.background)
    background = _project(gl, q)[..., None]
    mixed, skew = _redraw(gl, background, rate, block.heterozygote_skew)
    return mixed, skew, background


def _mixed(block, rate):
    mixed, skew, _ = _observations(block, rate)
    return replace(block, log_gl=mixed, heterozygote_skew=skew)


def _fit_panel(block, swapped, rate, mass, *, starts=(), context=None, discovery=None, feedback=False):
    """Search in canonical coordinates and return every candidate in input coding."""
    from .local_blocks import _ROUNDING, prepare_block
    from .local_search import search_panel

    view, axis = prepare_block(block, swapped=swapped)
    n = int(axis.active.sum())
    length = len(axis.site_index)
    if not n:
        return None

    def bits(x):
        # An unresolved start nominates the same physical allele under
        # either REF/ALT encoding. Resolve ties only in canonical order.
        p = x[:, axis.site_index]
        return np.ascontiguousarray(np.where(axis.flipped, p < .5-_ROUNDING, p > .5+_ROUNDING),
                                    dtype=np.int8)

    if context is not None and context.covered:
        idx = axis.site_index
        context = replace(context, templates=context.templates[:, idx],
                          alt_probability=context.alt_probability[:, idx],
                          witness=context.witness[:, idx], _flip=axis.flipped)
    # At most two sampled copies per active individual and one row per
    # distinct binary string. Avoid a giant power on a long block.
    limit = min(2*n, 1 << min(length, (2*n).bit_length()))
    if discovery is not None:
        discovery = tuple(bits(x) for x in _frontier(discovery))
    search = search_panel(_mixed(view, rate), max_founders=limit, mass=mass,
                          starts=tuple(bits(x) for x in starts), context=context,
                          discovery=discovery, feedback=feedback)

    def restore(candidate):
        return replace(candidate, panel=axis.alleles(candidate.panel))

    return replace(search, candidates=tuple(map(restore, search.candidates))), axis.sites(axis.unoriented)


def _release(block, swapped, outlier, mass, *, starts=(), context=None, discovery=None, feedback=False):
    from .local_release import release

    result = _fit_panel(block, swapped, outlier, mass, starts=starts, context=context,
                        discovery=discovery, feedback=feedback)
    if result is None:
        return None
    search, unoriented = result
    return release(_mixed(block, outlier), search, mass, context=context, unoriented=unoriented)


def _discover(data, outlier):
    block = data.block
    return _release(block, data.swapped, outlier, starting_copy_mass(len(block.observed)))


# Keep nearby alternatives within ten nats as well as every count's
# leaders. This width controls exploration, never confidence or release.
_FRONTIER_BAND = 10.0


def _frontier(search):
    """The fitted search has already deduplicated and ordered the panels."""
    from .local_search import _contenders

    return tuple(c.panel for c in _contenders(search.candidates, search.by_count))


def _select(data, initial, outlier, mass, context=None):
    """Challenge discovery's nominations with the independent training leaders.

    Train without any all-sample start. Only after scoring the held-out
    observations can training rows go forward as alternative starts.
    No training score or frequency enters the full-cohort comparison.
    """
    from .local_release import heldout

    if initial is None:
        return None, ()
    terms = starts = ()
    split = _split(data)
    if split is not None:
        train, test, _ = split
        training = _release(train, data.swapped, outlier, mass, context=context)
        terms = (heldout(training, _mixed(test, outlier), mass),)
        starts = tuple(c.panel for c in training.search.candidates[:training.tied])
        del training, train, test, split
    selected = _release(data.block, data.swapped, outlier, mass, starts=starts,
                        discovery=initial.search, context=context)
    return selected, terms


def _linked_marks(marked, rho):
    """A signed read has a partner only in its own physical run.

    Every zero transfer removes the incoming ordering. One remaining
    signed term surrounded by symmetric terms cancels on averaging.
    """
    cuts = rho <= 0.
    cuts[:, :1] = True
    positions = np.flatnonzero(marked)
    run = np.cumsum(cuts)[positions]
    together = run[1:] == run[:-1]
    live = np.zeros_like(marked, order="C")
    live.flat[positions[:-1][together]] = True
    live.flat[positions[1:][together]] = True
    return live


def _linked(block, depth, bp, curve, samples=None):
    """Rebind incoming edges between consecutive observations under this mask.

    A missing site passes the role through. Between observed sites use the
    fitted overlap for their full physical separation times the fraction
    of the deeper read pool that can be paired with the shallower one.
    """
    if curve is None:
        return block
    upper, weights = curve
    seen = block.observed
    rho = np.ones(seen.shape)
    rho[:, :1] = 0.
    rho[seen] = 0.
    row, site = np.nonzero(seen)
    source = row if samples is None else samples[row]
    d = depth[source, site]
    lag = np.searchsorted(upper, np.abs(np.diff(bp[site])))
    valid = (row[:-1] == row[1:]) & (lag < len(upper))
    a, b = d[:-1][valid], d[1:][valid]
    overlap = weights[source[1:][valid], lag[valid]]
    rho[row[1:][valid], site[1:][valid]] = overlap * (np.minimum(a, b) / np.maximum(a, b))
    return replace(block, heterozygote_skew=np.where(seen, block.heterozygote_skew, 0.), persistence=rho)


def _projected(block, depth, bp, swapped, sharing, reach_bp=None):
    """Use one sample and physical axis for managed and direct discovery."""
    curve = None
    if sharing is not None:
        if reach_bp is None:
            reach_bp = sharing.reach_bp
        if block.heterozygote_skew is not None:
            curve = sharing.upper_bp, sharing.weights
    block = _linked(block, depth, bp, curve)
    return Projected(block, depth, bp, swapped, reach_bp, curve)


def _inputs(log_gl, background, observed, gaps, discovery, information, depth, bp, swapped,
            heterozygote_skew=None, sharing=None, reach_bp=None):
    """In-memory numerical interface. The managed reader supplies one tile at a time."""
    from .local_blocks import partition, project

    spans = partition(gaps, discovery, information)

    def load(i):
        start, stop = spans[i]
        at, delta = project(gaps, discovery, start, stop)
        skew = None if heterozygote_skew is None else heterozygote_skew[:, at]
        block = LocalBlock(log_gl[:, at], background[:, at], observed[:, at], delta, heterozygote_skew=skew)
        return at, _projected(block, depth[:, at], bp[at], None if swapped is None else swapped[at],
                              sharing, reach_bp)

    return spans, load


def discover(log_gl, background, observed, gaps, discovery, information, *, outlier,
             depth, bp, swapped=None, contexts=None, map_blocks=map, heterozygote_skew=None,
             sharing=None) -> ContigPanels:
    """Infer one bounded chromosome on fixed upstream evidence, with no truth inputs.

    Axes are QC-retained positions. Contexts, if supplied, are external
    predictions keyed by block number on the projected input coordinates.
    Supply the ordered founder contrast and fitted read sharing together
    with raw per-cell depth. The managed runner reads one bounded tile.
    """
    spans, load = _inputs(log_gl, background, observed, gaps, discovery, information, depth, bp, swapped,
                          heterozygote_skew, sharing)

    return _contig(spans, load, outlier, contexts, map_blocks)


def _contig(spans, load, outlier, contexts, map_blocks, progress=None, execute=call):
    from .local_release import calibrate, fit_calibration

    def first(i):
        at, data = load(i)
        return at, execute(_discover, data, outlier)

    # Resume prefixes belong to the publication owner. Compute new units
    # with the same fit and the same ordered reduction.
    fitted = progress.initial if progress is not None else []
    push = progress.append_initial if progress is not None else fitted.append
    for item in map_blocks(first, range(len(fitted), len(spans))):
        push(item)
    support = CopySupport.pool(fit.exposure for _, fit in fitted if fit is not None)

    def select(i):
        at, initial = fitted[i]
        ctx = None if contexts is None else contexts.get(i)
        selected, terms = execute(_select, load(i)[1], initial, outlier, support.mass, ctx)
        return LocalResult(*spans[i], at, initial, selected), terms

    chosen = progress.selected if progress is not None else []
    push = progress.append_selected if progress is not None else chosen.append
    for item in map_blocks(select, range(len(chosen), len(spans))):
        push(item)
    calibration = fit_calibration(terms for _, terms in chosen)
    blocks = tuple(b if b.selected is None else replace(b, selected=calibrate(b.selected, terms, calibration))
                   for b, terms in chosen)
    return ContigPanels(blocks, support.unexplained, support.copies, support.mass, calibration)


def _pilot_prediction(data):
    """Strict prediction on disjoint individuals and stretches of each chromosome.

    Condition on the chromosome's QC and block layout. A held-out individual's
    AD never enters the dictionary, frequencies or nuisance law of its own fit.
    Score the centre from the two ends, then the ends from the centre. Exclude
    context observations within the estimated physical read reach of the test
    region. These are composite predictions of individual cells.
    """
    from .local_copy import copying
    from .local_release import predictions

    split = _split(data)
    if split is None:
        return None
    train, test, indices = split
    mass = starting_copy_mass(len(train.observed))
    training = _release(train, data.swapped, STRICT_RATE, mass)
    known = np.zeros_like(test.log_gl)
    absent = np.zeros_like(known)
    support = test.observed
    # Hold an exactly symmetric centre so reversing the input cannot move
    # a boundary. An empty flank supplies only the fitted frequency prior.
    width = len(data.bp)
    rank = np.arange(width)
    centre = np.minimum(rank, width-1-rank) >= width//4
    conditioned = _mixed(test, STRICT_RATE)
    ties = tuple(predictions(training))
    for target in (centre, ~centre):
        if not target.any():
            continue
        context = support & ~target
        if data.reach_bp is not None:
            bp = data.bp
            pos = np.sort(bp[target])
            around = np.searchsorted(pos, bp)
            distance = np.minimum(abs(bp - pos[np.maximum(0, around-1)]),
                                  abs(bp - pos[np.minimum(around, len(pos)-1)]))
            context &= distance > data.reach_bp[indices, None]
        block = _linked(replace(conditioned, observed=context), data.depth, data.bp, data.curve, indices)
        for candidate, probability, orientation, groups in ties:
            fit = copying(block, candidate.panel, candidate.frequency, mass, details=True,
                          probability=probability, orientation=orientation, groups=groups)
            known[:, target] += fit.soft_known[:, target] / len(ties)
            absent[:, target] += fit.soft_unexplained[:, target] / len(ties)
    return test, support, known, absent, indices


def _strict_fit(data):
    prediction = _pilot_prediction(data)
    if prediction is None:
        return None
    test, support, known, absent, _ = prediction
    return pilot_scores(test.log_gl, test.background, support, known, absent)


def _pilot_selection(midpoints):
    """Choose the same public blocks regardless of sample count or missingness.

    Keep all blocks in smaller studies. Across larger runs target one
    percent, allowing four per contig inside the 512-block ceiling.
    """
    n = sum(map(len, midpoints.values()))
    minimum = sum(min(4, len(x)) for x in midpoints.values())
    return pilot_blocks(midpoints, budget=min(512, max(256, (n+99)//100, minimum)), minimum=4)


def _layout(spans, discovery, bp=None):
    """Projected widths and physical midpoints on the same retained axis."""
    widths = tuple(np.count_nonzero(discovery[a:b]) for a, b in spans)
    return widths, () if bp is None else _midpoints(spans, bp)


def _midpoints(spans, bp):
    return tuple((int(bp[a])+int(bp[b-1]))//2 for a, b in spans)


def _single_pilot(spans, bp, contig=""):
    return _pilot_selection({contig: _midpoints(spans, bp)})[contig]


def pilot(log_gl, background, observed, gaps, discovery, information, *,
          depth, bp, swapped=None, contig="", reach_bp=None, map_blocks=map,
          heterozygote_skew=None, sharing=None):
    """Use the same contig key and physical read reach as a managed single-contig fit."""
    spans, load = _inputs(log_gl, background, observed, gaps, discovery, information, depth, bp, swapped,
                          heterozygote_skew, sharing, reach_bp)
    selected = _single_pilot(spans, bp, contig)
    results = map_blocks(lambda i: _strict_fit(load(i)[1]), selected)
    return estimate_outliers(x for x in results if x is not None)
