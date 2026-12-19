"""Run calibration statistics: weight-one likelihood, and for every candidate evidence divisor two held-out scores of
the hidden part of every reference window (hidden_part): the posterior predictive density (the confidence objective: how well the chain's
probabilities predict the hidden reads) and the path score (the path objective: how well the decoded label pair
predicts them). No release decision enters either. Each error track emits as BACKGROUND independently, as in the
copying model's own site likelihood.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from math import fsum
import numpy as np
from ...contracts.observations import gather_observed
from ...core.positions import insertion_indices
from ..shared.cohort import gather_laws
from ..shared.observation import _column_indices, background_likelihoods, misread_matrix
from . import emissions, fidelity
from .genotype_laws import dosage_laws, unnormalized_dosage_laws
from .parameters import EMISSION_CACHE_MAX_BYTES, NOMINAL_WINDOW_SITES
from .label_continuity import relabel_component
from .run import component_model, decoding_grid, decoding_model, _raw_batches
from .states import build_calibration_fold_blocks, with_cohort


@dataclass(frozen=True)
class HiddenObserved:
    """Observation view masking ``hidden`` columns to ``False`` without mutating ``source``.

    ``hidden`` is either a boolean mask aligned with ``source``'s column axis or a 1D integer array of
    non-negative column indices (sorted ascending automatically if unsorted; negative indices raise ``ValueError``).
    """

    source: object
    hidden: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.hidden)
        if arr.dtype != np.bool_:
            if arr.ndim != 1:
                raise ValueError("HiddenObserved.hidden integer indices must be a 1D array")
            if arr.size > 0:
                if not np.issubdtype(arr.dtype, np.integer):
                    raise ValueError("HiddenObserved.hidden must be a boolean mask or integer column indices")
                if bool(np.any(arr < 0)):
                    raise ValueError("HiddenObserved.hidden column indices must be non-negative")
                if arr.size > 1 and bool(np.any(arr[1:] < arr[:-1])):
                    arr = np.sort(arr)
            else:
                arr = arr.astype(np.int64, copy=False)
        if arr is not self.hidden:
            object.__setattr__(self, "hidden", arr)

    @property
    def shape(self):
        return self.source.shape

    @cached_property
    def _mask(self):
        # Index only the component's hidden span, never the whole contig per fold/component.
        first = int(self.hidden[0])
        mask = np.zeros(int(self.hidden[-1]) - first + 1, dtype=np.bool_)
        mask[self.hidden - first] = True
        return mask

    def gather(self, samples, columns):
        flags = gather_observed(self.source, columns, samples).copy()
        if self.hidden.dtype == np.bool_:
            flags[:, self.hidden[columns]] = False
            return flags
        if self.hidden.size == 0:
            return flags
        cols = _column_indices(columns, self.source.shape[1])
        if cols.size == 0:
            return flags
        pos = cols - int(self.hidden[0])
        hit = (pos >= 0) & (pos < len(self._mask))
        hit[hit] = self._mask[pos[hit]]
        if np.any(hit):
            flags[:, hit] = False
        return flags


def hidden_part(bins, b, fold, folds):
    """[low, high) of the selected sites of reference window b hidden in ``fold``: the fold-th of ``folds`` contiguous
    near-equal parts of the window. Every window keeps the rest of its own sites, so the posterior that is scored is
    the one the painting uses (a window's state given its own data): the evidence divisor corrects for dependence
    among the sites within a window, which only a prediction of part of a window from the rest of it can test. Over
    the folds every site is hidden exactly once."""
    start = int(bins.starts[b])
    width = int(bins.stops[b]) - start
    return start + fold * width // folds, start + (fold + 1) * width // folds


def correlation(divisor, reference_sites=NOMINAL_WINDOW_SITES):
    """Site correlation r = (divisor - 1) / (NOMINAL_WINDOW_SITES - 1) applied per reference window via
    D = 1 + max(n_w - 1, 0) * r (0.0 when reference_sites <= 1)."""
    denom = int(reference_sites) - 1
    if denom <= 0:
        return 0.0
    return (float(divisor) - 1.0) / denom


def _normalised(values, cohort, allele_misread=0.0):
    """(gl, B): the cells' genotype likelihoods normalised to sum one (1/3 where they sum to zero) and their cohort
    likelihoods B = q . gl, ``cohort`` float64[L, 3] the sites' cohort genotype frequencies (the outlier law)."""
    total = values.sum(axis=2, keepdims=True)
    gl = np.full(values.shape, 1.0 / 3.0)
    np.divide(values, total, out=gl, where=total > 0)
    background = background_likelihoods(gl, cohort)
    if allele_misread != 0.0:
        gl = gl @ misread_matrix(allele_misread).T
    return gl, background


_PREDICTION_FLOOR = float(np.finfo(np.float64).tiny)


def path_score(paths, probabilities, values, observed, epsilon, cohort, allele_misread=0.0):
    """Total held-out log score of the decoded label pair for one hidden bin: the model's weight-one site emission at
    the pair. paths is int[N, 2] (label states of the bin), probabilities [S, L], values [N, L, 3], cohort [L, 3]."""
    gl, background = _normalised(values, cohort, allele_misread)
    first = probabilities[paths[:, 0]]
    second = probabilities[paths[:, 1]]
    repeated = ((paths[:, 0] == paths[:, 1]) & (paths[:, 0] < probabilities.shape[0] - 1))[:, None]
    p2 = np.where(repeated, first, first * second)
    p0 = np.where(repeated, 1.0 - first, (1.0 - first) * (1.0 - second))
    p1 = np.maximum(0.0, 1.0 - p0 - p2)
    prediction = np.maximum(
        (1.0 - epsilon) * (p0 * gl[:, :, 0] + p1 * gl[:, :, 1] + p2 * gl[:, :, 2]) + epsilon * background,
        _PREDICTION_FLOOR,
    )
    return float(np.log(prediction[observed]).sum())


SCORE_CHUNK_BYTES = 64 << 20  # working set of one scoring chunk (the gathered pair masses of its sites)


def hidden_scores(mass, paths, site_bin, probabilities, gl, observed, epsilon, background):
    """(predictive log density [N], path score [N], observed cells) of all hidden sites of one sample batch: one
    score per sample.

    The same quantities as predictive_score and path_score summed over the hidden parts of every window, computed
    over the sites in chunks instead of window by window: mass [N, S*S, B] emission-label pair masses, paths
    int[N, 2, B] decoded label states, site_bin int[H] the bin of each hidden site, probabilities [S, H] ALT
    probabilities of the labels at those sites, gl [N, H, 3] normalised genotype likelihoods, observed bool[N, H],
    background [N, H] their cohort likelihoods B = q . gl (a cell is redrawn from the cohort at rate epsilon).

    A sample's scores are the same floating-point numbers whatever batch it is scored in and however the sites are
    chunked (the batch follows the run's core count, and a run must publish the same record on any core count):
    every cell's label-pair sum is accumulated pair by pair in pair order, and a sample's score is one sum over its
    own row of all hidden sites. The caller adds the samples' scores exactly (fsum)."""
    samples, pairs, _ = mass.shape
    states = probabilities.shape[0]
    sites = len(site_bin)
    if samples == 0 or sites == 0 or pairs == 0:
        return np.zeros(samples, dtype=np.float64), np.zeros(samples, dtype=np.float64), 0
    laws = unnormalized_dosage_laws(mass, site_bin, probabilities)
    p0, p1, p2 = laws[:, :, 0], laws[:, :, 1], laws[:, :, 2]
    g0, g1, g2 = gl[:, :, 0], gl[:, :, 1], gl[:, :, 2]
    redraw = epsilon * background
    predictive = np.zeros((samples, sites), dtype=np.float64)
    prediction = np.maximum((1.0 - epsilon) * (p0 * g0 + p1 * g1 + p2 * g2) + redraw, _PREDICTION_FLOOR)
    np.log(prediction, out=predictive, where=observed)
    path = np.zeros((samples, sites), dtype=np.float64)
    columns = np.arange(sites)[None, :]
    first_label, second_label = paths[:, 0, site_bin], paths[:, 1, site_bin]
    first = probabilities[first_label, columns]
    second = probabilities[second_label, columns]
    repeated = (first_label == second_label) & (first_label < states - 1)
    p2_path = np.where(repeated, first, first * second)
    p0_path = np.where(repeated, 1.0 - first, (1.0 - first) * (1.0 - second))
    p1_path = np.maximum(0.0, 1.0 - p0_path - p2_path)
    prediction = np.maximum((1.0 - epsilon) * (p0_path * g0 + p1_path * g1 + p2_path * g2) + redraw, _PREDICTION_FLOOR)
    np.log(prediction, out=path, where=observed)
    return predictive.sum(axis=1), path.sum(axis=1), int(np.count_nonzero(observed))


_HELD_BYTES_PER_CELL = 33  # gl float64[3] (24) + seen bool (1) + background float64 (8)


class _LazyHeldBatches:
    """On-demand hidden-site ``(gl, seen, background)`` batch view avoiding 33*N*H retention above budget."""

    def __init__(self, evidence, hidden_columns: np.ndarray, n_samples: int, batch_samples: int, allele_misread: float):
        self._evidence = evidence
        self._hidden_columns = hidden_columns
        self._n_samples = int(n_samples)
        self._batch_samples = int(batch_samples)
        self._allele_misread = allele_misread

    def __getitem__(self, start: int):
        lo = int(start)
        hi = min(lo + self._batch_samples, self._n_samples)
        values, seen = emissions.gather_sites(
            self._evidence.likelihoods, self._evidence.observed, self._hidden_columns, slice(lo, hi),
        )
        gl, background = _normalised(
            values, gather_laws(self._evidence.loo_frequencies, self._hidden_columns, slice(lo, hi)),
            self._allele_misread,
        )
        del values
        return gl, seen, background

    def pop(self, start: int):
        return self[start]

    def clear(self) -> None:
        pass


def _fold_view(states, bins, sites, evidence, fold, folds, batch_samples, emission_builder, allele_misread=0.0,
               *, collect_scores=True, fold_blocks=None, cache_held=True, held_budget_bytes=None):
    """One fold's view of a component, read once for every divisor: the observed flags with the fold's hidden sites
    masked, the shared weight-one evidence build, the hidden sites (selected-site indices, in order) with their
    reference bins and evidence columns and, per sample batch, their normalised genotype likelihoods and original
    observed flags.

    When ``fold_blocks`` is supplied (H12 Job B contiguous read-independent blocks), hides every block k with
    ``k % folds == fold``. Otherwise (legacy read_classes = 1 within-window divisor calibration), hides ``hidden_part``
    of every reference window.
    """
    if fold_blocks is not None:
        parts = [blk for k, blk in enumerate(fold_blocks) if (k % folds) == fold]
        if parts:
            hidden_sites = np.concatenate([np.arange(low, high, dtype=np.int64) for low, high in parts])
            site_bin = insertion_indices(bins.stops, hidden_sites, right=True)
        else:
            hidden_sites = np.zeros(0, dtype=np.int64)
            site_bin = np.zeros(0, dtype=np.int64)
    else:
        parts = [hidden_part(bins, b, fold, folds) for b in range(bins.n_bins)]
        hidden_sites = (
            np.concatenate([np.arange(low, high, dtype=np.int64) for low, high in parts])
            if parts
            else np.zeros(0, dtype=np.int64)
        )
        site_bin = np.repeat(np.arange(bins.n_bins, dtype=np.int64), [high - low for low, high in parts])
    hidden_columns = np.asarray(sites[states.site_indices][hidden_sites], dtype=np.int64)
    if hidden_columns.size > 1 and bool(np.any(hidden_columns[1:] < hidden_columns[:-1])):
        hidden = np.sort(hidden_columns)
    else:
        hidden = hidden_columns
    n_samples = evidence.observed.shape[0]
    if collect_scores and len(hidden_columns):
        held_bytes = n_samples * len(hidden_columns) * _HELD_BYTES_PER_CELL
        budget = SCORE_CHUNK_BYTES if held_budget_bytes is None else int(held_budget_bytes)
        if cache_held and held_bytes <= budget:
            held: dict | _LazyHeldBatches = {}
            for start in range(0, n_samples, batch_samples):
                stop = min(start + batch_samples, n_samples)
                values, seen = emissions.gather_sites(
                    evidence.likelihoods, evidence.observed, hidden_columns, slice(start, stop)
                )
                gl, background = _normalised(
                    values, gather_laws(evidence.loo_frequencies, hidden_columns, slice(start, stop)), allele_misread,
                )
                held[start] = (gl, seen, background)
                del values
        else:
            held = _LazyHeldBatches(evidence, hidden_columns, n_samples, batch_samples, allele_misread)
    else:
        held = {}
    return (
        HiddenObserved(evidence.observed, hidden),
        emissions.SharedEmissions(emission_builder, EMISSION_CACHE_MAX_BYTES),
        hidden_sites,
        site_bin,
        hidden_columns,
        held,
    )


def _divisor_unit(panel, evidence, sites, reference, genetic_map, epsilon, batch_samples, reverse, view, divisor,
                  *, copy_mass, law=None, drop_held=False):
    """(predictive log density, path score, observed cells) of one fold view's hidden sites at one divisor: the
    model fit, the label-continuity search, one forward-backward and decode per sample batch, and the scores.
    ``copy_mass``: the contig's discovery estimate of the unexplained copy's mass, used as the initial BACKGROUND
    destination mass for per-component MAP-EM refinement in the model fit.

    ``law`` float32[N, H, 2]: filled with every sample's predicted genotype law at the hidden sites instead of
    scoring."""
    masked, shared, hidden_sites, site_bin, hidden_columns, held = view
    r = correlation(divisor)
    model = component_model(
        panel,
        evidence.likelihoods,
        masked,
        sites,
        reference,
        genetic_map,
        robustness_epsilon=epsilon,
        site_correlation=r,
        batch_samples=batch_samples,
        cache_emissions=False,
        emission_builder=shared,
        copy_mass=copy_mass,
    )
    painted, continuity = relabel_component(
        panel,
        evidence.likelihoods,
        masked,
        sites,
        reference,
        genetic_map,
        model=model,
        robustness_epsilon=epsilon,
        site_correlation=r,
        batch_samples=batch_samples,
        reverse=reverse,
        emission_cache_bytes=EMISSION_CACHE_MAX_BYTES,
        emission_builder=shared,
    )
    # P8-09: match paint_chromosome by refitting the copying model on the relabelled panel when moves are accepted.
    if continuity.accepted:
        model = component_model(
            painted,
            evidence.likelihoods,
            masked,
            sites,
            reference,
            genetic_map,
            robustness_epsilon=epsilon,
            site_correlation=r,
            batch_samples=batch_samples,
            cache_emissions=False,
            emission_builder=shared,
            copy_mass=copy_mass,
        )
    states, bins = decoding_grid(painted, reference, genetic_map)
    capable, _, local_keys, _, selected = decoding_model(states, bins, sites, genetic_map, model)
    if not np.array_equal(selected[hidden_sites], hidden_columns):
        raise ValueError("label continuity changed the selected sites of a calibration component")
    tracks = fidelity.track_states(capable)
    probabilities = np.vstack((states.alt_probability(), states.background_frequency))[:, hidden_sites]
    scores, path_scores, cells = [], [], 0
    for raw, _, start, stop, _, batch_observed in _raw_batches(
        states, bins, evidence.likelihoods, masked, selected, reference, batch_samples, shared, epsilon, r
    )():
        *_, masses = fidelity.chain_statistics(
            raw,
            tracks,
            capable,
            model.transition,
            model.fidelity,
            model.share,
            np.ones(stop - start, dtype=np.bool_),
            model.destination,
            emission_masses=True,
            need_stats=False,
        )
        if law is not None:
            law[start:stop] = dosage_laws(masses, site_bin, probabilities)
            continue
        paths, *_ = fidelity.decode_candidates(
            raw,
            model,
            capable,
            local_keys,
            states.named_alleles,
            batch_observed,
            bins.starts,
            bins.stops,
            states.n_classes,
            reverse=reverse,
            tie=reference.viterbi_tie,
        )
        gl, seen, background = held.pop(start) if drop_held else held[start]
        score, path, count = hidden_scores(masses, paths, site_bin, probabilities, gl, seen, epsilon, background)
        del gl, seen, background
        scores.extend(score.tolist())
        path_scores.extend(path.tolist())
        cells += count
    return fsum(scores), fsum(path_scores), cells


def reference_fold(panels, evidence, config, genetic_map, epsilon, *, fold, folds, batch_samples, reverse,
                   emission_builder, divisor, copy_mass, read_sharing_reach_bp=0):
    """Predict every sample's genotype law at the columns of one read-independent Job B calibration fold:
    (contig columns int64[H], laws float32[N, H, 2])."""
    reference = replace(config, reference_grid=True)
    sites, laws = [], []
    n_samples = evidence.observed.shape[0]
    panels = with_cohort(panels, evidence.loo_frequencies)
    for panel in panels:
        states, bins = decoding_grid(panel, reference, genetic_map)
        if not bins.n_bins:
            continue
        columns = panel.site_indices()
        fold_blocks = build_calibration_fold_blocks(
            states.positions,
            genetic_map,
            config,
            read_sharing_reach_bp=int(read_sharing_reach_bp),
            folds=int(folds),
        )
        view = _fold_view(
            states, bins, columns, evidence, fold, folds, batch_samples, emission_builder,
            collect_scores=False, fold_blocks=fold_blocks,
        )
        held_columns = view[4]
        if not len(held_columns):
            continue
        law = np.empty((n_samples, len(held_columns), 2), dtype=np.float32)
        _divisor_unit(
            panel, evidence, columns, reference, genetic_map, epsilon, batch_samples, reverse, view, divisor,
            copy_mass=copy_mass, law=law,
        )
        del view
        sites.append(held_columns)
        laws.append(law)
    if not sites:
        return np.empty(0, dtype=np.int64), np.empty((n_samples, 0, 2), dtype=np.float32)
    if len(sites) == 1:
        return sites[0], laws[0]
    total_sites = sum(len(part) for part in sites)
    out_sites = np.concatenate(sites)
    out_laws = np.empty((n_samples, total_sites, 2), dtype=np.float32)
    cursor = 0
    for idx in range(len(laws)):
        part = laws[idx]
        laws[idx] = None
        width = part.shape[1]
        out_laws[:, cursor : cursor + width, :] = part
        cursor += width
        del part
    return out_sites, out_laws


def divisor_unit(
    panels, evidence, config, genetic_map, epsilon, fold, divisor, *, batch_samples, reverse, emission_builder, copy_mass,
    allele_misread=0.0
):
    """(predictive log density, observed cells, path score) of one fold at one divisor, summed over components.

    The (fold, divisor) units of a contig are independent of one another. The stage fits one candidate this way (a
    step command's --divisor); a fold's candidates go through divisor_scores, which computes the same units in
    sequence on one shared fold view, with the same values."""
    reference = replace(config, reference_grid=True)
    scores, paths, cells = [], [], 0
    panels = with_cohort(panels, evidence.loo_frequencies)
    for panel in panels:
        states, bins = decoding_grid(panel, reference, genetic_map)
        if not bins.n_bins:
            continue
        sites = panel.site_indices()
        view = _fold_view(
            states, bins, sites, evidence, fold, config.calibration_folds, batch_samples, emission_builder,
            allele_misread, cache_held=False,
        )
        if not len(view[4]):
            continue
        score, path, count = _divisor_unit(
            panel, evidence, sites, reference, genetic_map, epsilon, batch_samples, reverse, view, divisor,
            copy_mass=copy_mass, drop_held=True,
        )
        del view
        scores.append(score)
        paths.append(path)
        cells += count
    return fsum(scores), cells, fsum(paths)


def divisor_scores(panels, evidence, config, genetic_map, epsilon, *, batch_samples, reverse, emission_builder,
                   copy_mass, grid=None, folds=None, allele_misread=0.0):
    """(divisor, fold, predictive log density, observed cells, path score), summed over components: every unit of
    divisor_unit, in sequence in one process.

    For each component and fold the evidence is read once (_fold_view): the emissions are built at weight one and
    served to every candidate divisor (emissions.SharedEmissions: the same values as a build per divisor), and the
    hidden sites' genotype likelihoods are gathered once per sample batch and scored for all windows together
    (hidden_scores). The cost per divisor is then the model fit, the label-continuity search and one
    forward-backward and decode (_divisor_unit)."""
    if grid is None:
        grid = sorted(set(config.divisor_grid))
        if len(grid) == 1:
            return ()
    else:
        grid = tuple(grid)
    reference = replace(config, reference_grid=True)
    folds = range(config.calibration_folds) if folds is None else folds
    totals = {(divisor, fold): [[], [], 0] for divisor in grid for fold in folds}
    panels = with_cohort(panels, evidence.loo_frequencies)
    n_grid = len(grid)
    for panel in panels:
        states, bins = decoding_grid(panel, reference, genetic_map)
        if not bins.n_bins:
            continue
        sites = panel.site_indices()
        for fold in folds:
            view = _fold_view(
                states, bins, sites, evidence, fold, config.calibration_folds, batch_samples, emission_builder,
                allele_misread, cache_held=n_grid > 1,
            )
            if not len(view[4]):
                continue
            for d_idx, divisor in enumerate(grid):
                score, path, count = _divisor_unit(
                    panel, evidence, sites, reference, genetic_map, epsilon, batch_samples, reverse, view, divisor,
                    copy_mass=copy_mass, drop_held=d_idx == n_grid - 1,
                )
                entry = totals[(divisor, fold)]
                entry[0].append(score)
                entry[1].append(path)
                entry[2] += count
            del view
    return tuple(
        (float(divisor), fold, fsum(totals[(divisor, fold)][0]), totals[(divisor, fold)][2],
         fsum(totals[(divisor, fold)][1]))
        for divisor in grid
        for fold in folds
    )
