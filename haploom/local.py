"""Numerical inputs shared by local founder discovery, pilot fits and selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import blake2b
from math import isqrt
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
from .scenario import DEFAULT_DISCOVERY_CM, discovery_morgans

if TYPE_CHECKING:
    from .local_release import Calibration, LocalRelease


# Withholding a local bit costs a tenth of a wrong release. Apply the
# same loss tradeoff when challenging an apparent private allele.
WITHHOLD = .1

# Start with space for two one-byte arrays per squared row and site.
# These cover a candidate's binary word and its loss mask. The release
# measures all arrays and asks for more space before materializing ties.
ARCHIVE_BYTES = 2


def archive_rows(size, width):
    """Least row reservation covering the array bytes for a projection."""
    return 1 + isqrt((size-1) // (ARCHIVE_BYTES*width))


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
        "local-cuts", "local-roles", "local-emissions", "local-copy",
        "local-intervals", "local-separation", "local-birth-cells", "local-birth",
        "local-flow", "local-swap", "local-phase", "local-paired-edits", "local-children", "local-mates",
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


def _libraries(block, rows):
    """Keep the full map and reorder every library-indexed observation together."""
    def take(values):
        return None if values is None else values[rows]

    return replace(block, log_gl=block.log_gl[rows], observed=block.observed[rows],
                   background=np.broadcast_to(block.background, block.log_gl.shape)[rows],
                   heterozygote_skew=take(block.heterozygote_skew), persistence=take(block.persistence))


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

    training = _libraries(raw, train)
    full, background = cohort(training.log_gl, training.observed, leave_one_out=True)
    return (replace(training, background=background),
            replace(_libraries(raw, test), background=np.broadcast_to(full, (len(test), *full.shape))), test)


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


def _fit_panel(block, swapped, rate, mass, *, starts, context, initial, feedback):
    """Search in canonical coordinates and return every candidate in input coding."""
    from .local_blocks import _ROUNDING, prepare_block
    from .local_search import search_panel

    view, axis = prepare_block(block, swapped=swapped)
    n, length = view.observed.shape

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
    search = search_panel(_mixed(view, rate), max_founders=limit, mass=mass,
                          starts=tuple(bits(x) for x in starts), context=context,
                          initial=initial, feedback=feedback)

    def restore(candidate):
        return replace(candidate, panel=axis.alleles(candidate.panel))

    return replace(search, candidates=tuple(map(restore, search.candidates))), axis.sites(axis.unoriented)


def _release(block, swapped, outlier, mass, *, starts=(), context=None, initial=False, feedback=False):
    from .local_release import release

    # A library with no observations contributes probability one for
    # every panel. Exclude it before pricing the absent copy, ordering
    # the evidence and nominating rows. Restore only the public axes.
    active = block.observed.any(axis=1)
    n = int(active.sum())
    if not n:
        return None
    if n < len(active):
        block = _libraries(block, active)
    if mass is None:
        mass = starting_copy_mass(n)
    search, unoriented = _fit_panel(block, swapped, outlier, mass, starts=starts, context=context,
                                    initial=initial, feedback=feedback)
    result = release(_mixed(block, outlier), search, mass, context=context, unoriented=unoriented)
    if n == len(active):
        return result
    slots = np.full(len(active), 2, result.unknown_slots.dtype)
    slots[active] = result.unknown_slots
    return replace(result, has_depth=active, unknown_slots=slots)


@dataclass(frozen=True)
class _Validation:
    """A single fit on the training libraries, independent of pooled estimates.

    The pilot learns the outlier rate from strict predictions. Conditional
    on that rate, calibration compares a shared founder error to ordinary
    observation error. Only binary nominations pass into the full search.
    """
    data: Projected

    @cached_property
    def split(self):
        return _split(self.data)

    @cached_property
    def mass(self):
        return starting_copy_mass(len(self.split[0].observed))

    @cached_property
    def training(self):
        return _release(self.split[0], self.data.swapped, STRICT_RATE, self.mass)

    @cached_property
    def conditioned(self):
        return _mixed(self.split[1], STRICT_RATE)

    def nominations(self):
        from .local_release import forecasts

        if self.split is None:
            return (), ()
        return _frontier(self.training.search), forecasts(self.training)

    def validate(self, previous, outlier):
        from .local_release import heldout

        starts, forecast = self.nominations() if previous is None else previous
        if not forecast:
            return starts, ()
        test = _mixed(self.split[1], outlier)
        return starts, (heldout(forecast, test, self.mass),)


def _discover(data, outlier, previous=None):
    """Profile nominations on all libraries before pooling chromosome exposure.

    Without a nonempty validation fold the data themselves must supply
    the first proposals. Such a block contributes no calibration terms.
    """
    starts, terms = _Validation(data).validate(previous, outlier)
    fit = _release(data.block, data.swapped, outlier, None, starts=starts, initial=bool(starts))
    return fit, terms


# Keep nearby alternatives within ten nats as well as every count's
# leaders. This width controls exploration, never confidence or release.
_FRONTIER_BAND = 10.0


def _frontier(search):
    """The fitted search has already deduplicated and ordered the panels."""
    from .local_search import _contenders

    return tuple(c.panel for c in _contenders(search.candidates, search.by_count))


def _select(data, initial, outlier, mass, context=None):
    """Grow and repair under the pooled copy mass with every observed library."""
    if initial is None:
        return None
    return _release(data.block, data.swapped, outlier, mass,
                    starts=_frontier(initial.search), context=context)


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


def _linked(block, depth, bp, curve):
    """Bind the physical edges between successive observations of this projection."""
    from .read_overlap import roles

    if curve is None:
        return block
    rho = roles(block.observed, depth, bp, curve)
    return replace(block, heterozygote_skew=np.where(block.observed, block.heterozygote_skew, 0.), persistence=rho)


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
            heterozygote_skew=None, sharing=None, reach_bp=None, *, target_cm=DEFAULT_DISCOVERY_CM):
    """In-memory numerical interface. The managed reader supplies one tile at a time."""
    from .local_blocks import partition, project

    spans = partition(gaps, discovery, information, target_morgans=discovery_morgans(target_cm))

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
             sharing=None, target_cm=DEFAULT_DISCOVERY_CM) -> ContigPanels:
    """Infer one bounded chromosome on fixed upstream evidence, with no truth inputs.

    Axes are QC-retained positions. Contexts, if supplied, are external
    predictions keyed by block number on the projected input coordinates.
    Supply the ordered founder contrast and fitted read sharing together
    with raw per-cell depth. Use -1 when either AD entry is missing.
    The managed runner reads one bounded tile.
    """
    spans, load = _inputs(log_gl, background, observed, gaps, discovery, information, depth, bp, swapped,
                          heterozygote_skew, sharing, target_cm=target_cm)

    return _contig(spans, load, outlier, contexts, map_blocks)


def _contig(spans, load, outlier, contexts, map_blocks, progress=None, execute=call, previous=None):
    from .local_release import calibrate, fit_calibration

    def collect(work, stage):
        # Completion order decides when the owner can save a block.
        # Genomic order alone determines every reduction and handoff.
        if progress is None:
            return list(map_blocks(work, range(len(spans))))
        saved = getattr(progress, stage)
        missing = [i for i in range(len(spans)) if i not in saved]
        save = getattr(progress, "append_" + stage)
        for _ in map_blocks(work, missing, commit=save):
            pass
        return [saved[i] for i in range(len(spans))]

    def first(i):
        at, data = load(i)
        saved = previous(at, data) if previous is not None else None
        return at, *execute(_discover, data, outlier, saved)

    fitted = collect(first, "initial")
    support = CopySupport.pool(fit.exposure for _, fit, _ in fitted if fit is not None)

    def select(i):
        at, initial, _ = fitted[i]
        ctx = None if contexts is None else contexts.get(i)
        selected = execute(_select, load(i)[1], initial, outlier, support.mass, ctx)
        return LocalResult(*spans[i], at, initial, selected)

    chosen = collect(select, "selected")
    calibration = fit_calibration(terms for _, _, terms in fitted)
    blocks = tuple(b if b.selected is None else replace(b, selected=calibrate(b.selected, terms, calibration))
                   for b, (_, _, terms) in zip(chosen, fitted, strict=True))
    return ContigPanels(blocks, support.unexplained, support.copies, support.mass, calibration)


def _pilot_prediction(fold):
    """Strict prediction on disjoint individuals and stretches of each chromosome.

    Condition on the chromosome's QC and block layout. A held-out individual's
    AD never enters the dictionary, frequencies or nuisance law of its own fit.
    Score the centre from the two ends, then the ends from the centre. Exclude
    context observations within the estimated physical read reach of the test
    region. These are composite predictions of individual cells.
    """
    from .local_copy import copying
    from .local_release import predictions

    if fold.split is None:
        return None
    data = fold.data
    _, test, indices = fold.split
    known = np.zeros_like(test.log_gl)
    absent = np.zeros_like(known)
    eligible = np.zeros_like(test.observed)
    depth = data.depth[indices]
    curve = None if data.curve is None else (data.curve[0], data.curve[1][indices])
    # Hold an exactly symmetric centre so reversing the input cannot move
    # a boundary. A population prior without independent flanks cannot
    # distinguish dictionary absence from systematic observation error.
    width = len(data.bp)
    rank = np.arange(width)
    centre = np.minimum(rank, width-1-rank) >= width//4
    ties = None
    for target in (centre, ~centre):
        if not target.any():
            continue
        allowed = np.broadcast_to(~target, test.observed.shape)
        if data.reach_bp is not None:
            bp = data.bp
            pos = np.sort(bp[target])
            around = np.searchsorted(pos, bp)
            distance = np.minimum(abs(bp - pos[np.maximum(0, around-1)]),
                                  abs(bp - pos[np.minimum(around, len(pos)-1)]))
            allowed = allowed & (distance > data.reach_bp[indices, None])
        context = test.observed & allowed
        eligible[:, target] = context.any(axis=1)[:, None]
        if not (eligible[:, target] & test.observed[:, target]).any():
            # The scored mask is empty. Supply a normalized, uninformative
            # prediction and skip fitting the dictionary until it is needed.
            absent[:, target] = test.background[:, target]
            continue
        if ties is None:
            ties = tuple(predictions(fold.training))
        block = _linked(replace(fold.conditioned, observed=context), depth, data.bp, curve)
        for candidate, probability, orientation, groups in ties:
            fit = copying(block, candidate.panel, candidate.frequency, fold.mass, details=True,
                          probability=probability, orientation=orientation, groups=groups)
            known[:, target] += fit.soft_known[:, target] / len(ties)
            absent[:, target] += fit.soft_unexplained[:, target] / len(ties)
    return test, test.observed & eligible, known, absent, indices


def _strict_fit(fold):
    prediction = _pilot_prediction(fold)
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
          heterozygote_skew=None, sharing=None, target_cm=DEFAULT_DISCOVERY_CM):
    """Use the same contig key and physical read reach as a managed single-contig fit."""
    spans, load = _inputs(log_gl, background, observed, gaps, discovery, information, depth, bp, swapped,
                          heterozygote_skew, sharing, reach_bp, target_cm=target_cm)
    selected = _single_pilot(spans, bp, contig)
    results = map_blocks(lambda i: _strict_fit(_Validation(load(i)[1])), selected)
    return estimate_outliers(x for x in results if x is not None)
